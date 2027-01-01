# Copyright (c) 2026 Lida
"""カメラと真上の両方から隠れた面を氷越しに調べる。座標は変形後の世界 m。"""
import numpy as np
from .geom import ptr
from .gpu import lack


def _normals(a):
    """陰影用の単位法線を八面体に投影。12bit×2はfloat32の整数で正確に保持できる。"""
    n=a/np.maximum(np.abs(a).sum(1,keepdims=True),1e-12)
    p=n[:,:2].copy()
    back=n[:,2]<0
    v=p[back]
    p[back]=(1-np.abs(v[:,::-1]))*np.where(v>=0,1,-1)
    x,y=np.rint((p*.5+.5)*4095).T
    return x+4096*y


def _material(m):
    """影専用の面、発光、両面、細部を交点で計算する素材を識別。"""
    from .render import REAL
    ro,mt=REAL[m.role][:2]
    if m.solid is not None:
        ro,mt={"cloth":(.78,0.),"leather":(.43,0.),"velvet":(.89,0.),
               "metal":(.32,.96)}.get(m.solid.kind,(ro,mt))
    if m.rough is not None: ro=m.rough
    if m.metal is not None: mt=m.metal
    detail=m.visible and any(t is not None for t in (m.texture,m.normal,m.orm,m.solid,m.noise,m.relief))
    flags=(int(m.visible)+2*int(m.shadow)+4*int(m.role=="flat")+8*int(m.both)
           +16*int(detail)+32*int(m.world or m.role=="world")+64*int(m.double))
    surface=round(min(1,max(0,ro))*4095)+4096*round(min(1,max(0,mt))*4095)
    return flags,surface


class _Detail:
    """三角形の木の後に置く表。参照番号は木の末尾からのfloat4行数。画像は共用する。"""
    def __init__(self):
        self.chunks=[]
        self.size=0
        self.materials={}
        self.images={}

    def add(self,data):
        start=self.size
        self.chunks.append(data)
        self.size+=len(data)
        return start

    def image(self,pixels):
        if pixels is None: return 0
        key=id(pixels)
        if key not in self.images:
            if self.size==0: self.add(np.zeros((1,4),np.float32))  # 0 は画像なし
            rgb=np.asarray(pixels,np.uint8)[:,:,:3]
            header=np.empty((max(rgb.shape[:2]).bit_length(),4),np.float32)
            self.images[key]=(self.add(header),header,rgb)
        return self.images[key][0]

    def material(self,m):
        if id(m) in self.materials: return self.materials[id(m)]
        if m.solid is not None:
            data,a,b=m.solid.constants()
            low,high=m.solid.state()
        else:
            from .render import RELIEF
            kind,pitch,height=m.relief or ("none",1.,0.)
            data=(RELIEF[kind],1/pitch,height)
            low,b,high=m.noise or (0,(0,0,0),0)
            a=[self.image(t) for t in (m.texture,m.normal,m.orm)]
        index=self.add(np.array([[*data,m.emit],[*a,low],[*b,high]],np.float32))
        self.materials[id(m)]=index
        return index

    def attach(self,params,materials,face,vertices,tri):
        mask=(params[:,1].astype(int)&16)!=0
        if not mask.any(): return
        records=np.zeros((int(mask.sum()),3,4),np.float32)
        ids=tri[mask]
        records[:,:,:2]=vertices["uv"][ids]
        records[:,:,2]=vertices["c"][ids,3]
        # 細部のある面だけ、発光量の欄を座標の行番号に置き換える。発光量は材質表に移す。
        for i in np.unique(face[mask]):
            records[face[mask]==i,0,3]=self.material(materials[i])
        params[mask,0]=self.add(records.reshape(-1,4))+3*np.arange(len(records))

    def finish(self,nodes):
        if not self.chunks: return nodes
        from PIL import Image
        # hr_ice_tree の上限内で、全画像に対応する縮小段を残す。必要な場合のみ最大画像から縮小。
        def rows(size):
            h,w=size
            total=0
            while True:
                total+=(h*w+3)//4
                if h==w==1: return total
                h,w=max(h//2,1),max(w//2,1)
        sizes=[p.shape[:2] for _,_,p in self.images.values()]
        budget=8_000_002-len(nodes)-self.size
        cost=list(map(rows,sizes))
        if budget<len(cost): raise ValueError("氷下の材質表が上限を超えました。ice_span を狭めてください")
        while sum(cost)>budget:
            i=int(np.argmax(cost))
            sizes[i]=tuple(max(v//2,1) for v in sizes[i])
            cost[i]=rows(sizes[i])
        for (_,header,rgb),size in zip(self.images.values(),sizes):
            image=Image.fromarray(rgb)
            h,w=size
            last=max(size).bit_length()-1
            header.fill(0)
            for level in range(last+1):
                if (w,h)!=image.size: image=image.resize((w,h),Image.Resampling.BOX)
                q=np.asarray(image).reshape(-1,3)
                packed=np.zeros(((w*h+3)//4,4),np.float32)
                dst=packed.ravel()[:w*h]
                dst[:]=q[:,2]
                dst*=256; dst+=q[:,1]
                dst*=256; dst+=q[:,0]
                header[level]=[w,h,self.add(packed),last]
                h,w=max(h//2,1),max(w//2,1)
        return np.concatenate([nodes,*self.chunks])


def tree(sources, center, span):
    """深さ優先の箱の列。第1行のwは次の兄弟、第2行のwは直後の面数。"""
    xyz,rgba,properties=[],[],[]
    detail=_Detail()
    for part,a in sources:
        v=a["p"]
        if not len(v) or np.any(v[:,:2].min(0)>center+span) or np.any(v[:,:2].max(0)<center-span):
            continue
        materials=part.mats
        valid=np.array([(m.visible or m.shadow) and m.alpha>=1 for m in materials])
        ids=np.flatnonzero(valid[part.mat])
        table=np.asarray([_material(m) for m in materials],np.float32)
        normals=None
        for start in range(0,len(ids),65536):
            subset=ids[start:start+65536]
            tri=part.T[subset]
            pos=v[tri]
            hit=((pos[:,:,:2].min(1)<=center+span)&(pos[:,:,:2].max(1)>=center-span)).all(1)
            if not hit.any(): continue
            face=part.mat[subset[hit]]
            color=np.array([[*m.color[:3],m.emit] for m in materials],np.float32)[face]
            paint=np.repeat(color[:,None],3,axis=1)
            tint=np.array([m.vcol for m in materials])[face].astype(bool)
            if tint.any(): paint[tint,:,:3]*=a["c"][tri[hit][tint],:3]
            if normals is None: normals=_normals(a["n"])
            paint[:,:,3]=normals[tri[hit]]
            params=np.column_stack((color[:,3],table[face]))
            detail.attach(params,materials,face,a,tri[hit])
            properties.append(params)
            xyz.append(pos[hit])
            rgba.append(paint)
    if not xyz: return np.empty((0,4),np.float32)
    v=np.concatenate(xyz)
    colors=np.concatenate(rgba)
    params=np.concatenate(properties)
    n=len(v)
    if n>1_000_000:
        raise ValueError("氷の周辺の不透明物が100万面を超えました。ice_span を狭めてください")
    lo=v.min(1)
    hi=v.max(1)
    centers=(lo+hi)*.5
    # 葉は最大8面。行番号をfloat32で正確に格納できる範囲に収める。
    out=np.zeros((8*n+2,4),np.float32)
    def emit(k,ids):
        low,high=lo[ids].min(0),hi[ids].max(0)
        out[k,:3]=low-.00001
        out[k+1,:3]=high+.00001
        if len(ids)>8:
            mid=len(ids)//2
            order=ids[np.argpartition(centers[ids,np.argmax(high-low)],mid)]
            end=emit(emit(k+2,order[:mid]),order[mid:])
        else:
            end=k+2+6*len(ids)
            out[k+1,3]=len(ids)
            t=out[k+2:end].reshape(-1,6,4)
            t[:,:3,:3]=v[ids]
            t[:,1:3,:3]-=v[ids,:1]
            t[:,:3,3]=params[ids]
            t[:,3:]=colors[ids]
        out[k,3]=end
        return end
    return detail.finish(out[:emit(0,np.arange(n))])


class Geometry:
    def __init__(self):
        self.sources={}
        self.hidden=set()
        self.anchor=None
        self.rows=0

    def update(self,part,a):
        if part.name=="world.ground" or part.W or part.wind is not None: return
        self.sources[part.name]=(part,a)
        self.anchor=None

    def show(self,name,on):
        if name not in self.sources: return
        if on: self.hidden.discard(name)
        else: self.hidden.add(name)
        self.anchor=None

    def bind(self,renderer,frame):
        xy=frame[156:158]
        span=frame[159]
        if span<=0: return
        # 半径を広めに取り、注視点のわずかな移動で毎回作り直さない。
        if self.anchor is None or np.max(abs(xy-self.anchor))>span*.5 or span!=self.span:
            data=tree((item for key,item in self.sources.items() if key not in self.hidden),xy,span)
            if not hasattr(renderer.d,"hr_ice_tree"):
                raise RuntimeError(lack("氷", "氷の裏側の描画にはengine/build.cmdの実行が必要です"))
            if not renderer.d.hr_ice_tree(len(data),ptr(data)): raise RuntimeError(renderer._err())
            # 最初の箱の兄弟番号が木の終端。後続の画像や材質を探索対象に入れない。
            self.rows=int(data[0,3]) if len(data) else 0
            self.anchor=xy.copy()
            self.span=span
        frame[161]=self.rows
