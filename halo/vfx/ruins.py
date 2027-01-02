# Copyright (c) 2026 Lida
"""地面の開口、地下室、破砕の描画。座標は原点からのm、時刻は場面の秒。"""
from copy import copy
import hashlib
import numpy as np
from ..world.mesh import Mesh, Material, box, color
from .fracture import Structure, surround


def cut_ground(original,center,opening):
    """各三角形の外側を4平面で順に取り出す。切断点の頂点色、材質座標も同じ比で補間。"""
    p=copy(original)
    lo,hi=center[:2]-np.array(opening[:2])/2,center[:2]+np.array(opening[:2])/2
    xy=p.V[p.T,:2]
    near=((xy.max(1)>lo)&(xy.min(1)<hi)).all(1)
    if not near.any():
        if p.name=="world.ground": raise ValueError("開口が地面の範囲外です")
        return None
    add,faces,mats=[],[],[]
    for tri,mat in zip(p.T[near],p.mat[near]):
        inside=list(np.eye(3))
        points=p.V[tri]
        for axis,direction,bound in ((0,1,lo[0]),(0,-1,hi[0]),(1,1,lo[1]),(1,-1,hi[1])):
            if not inside: break
            outside,keep=[],[]
            for a,b in zip(inside,inside[1:]+inside[:1]):
                x=direction*(a@points[:,axis]-bound)
                y=direction*(b@points[:,axis]-bound)
                (keep if x>=0 else outside).append(a)
                if (x>=0)!=(y>=0):
                    v=a+(b-a)*(x/(x-y))
                    outside.append(v)
                    keep.append(v)
            inside=keep
            if len(outside)<3: continue
            first=len(p.V)+len(add)
            add.extend((tri,v) for v in outside)
            for j in range(1,len(outside)-1):
                a,b,c=np.array([outside[0],outside[j],outside[j+1]])@points
                if np.linalg.norm(np.cross(b-a,c-a))>1e-12:
                    faces.append([first,first+j,first+j+1])
                    mats.append(mat)
    p.T=np.vstack([p.T[~near],np.array(faces,np.int64).reshape(-1,3)])
    p.mat=np.concatenate([p.mat[~near],np.asarray(mats,p.mat.dtype)])
    if add:
        tri,bary=map(np.array,zip(*add))
        for name in ("V","col","ink","solid_xyz","uv","N","ridge","wind"):
            values=getattr(p,name)
            if values is not None:
                more=np.einsum("ij,ij...->i...",bary,values[tri])
                setattr(p,name,np.concatenate((values,more.astype(values.dtype))))
    p.weld=np.arange(len(p.V))
    p.quads=None
    return p


def material(name,lit=0.):
    return Material(name,(1.,1.,1.),role="world",world=True,vcol=True,rough=.84,
                    ink=.35,emit=lit,shadow=not lit,both=True)


def room_mesh(vault,origin,name):
    a,b,h=vault["opening"]
    w,l,z=vault["room"]
    m=Mesh()
    at=origin+vault["at"]
    def slab(center,size,shade,mat="rock"):
        m.add(*box(size,at+center),mat,shade,orient=False)
    # 天井上面は敷石の下に埋め、厚みのある開口縁だけを地表まで伸ばす。
    for c,size in surround(0,0,-(h+.055)/2,w,l,h-.055,a,b):
        slab(c,size,"#685449")
    for c,size in surround(0,0,-.032,a+.16,b+.16,.082,a,b):
        slab(c,size,"#9A7450")
    slab([0,0,-z-.1],[w,l,.2],"#485465")
    for axis in (0,1):
        for side in (-1,1):
            span,depth=(w,l) if not axis else (l,w)
            def panel(x,d,t,s,u,v,shade,mat="rock"):
                p=[x,side*(depth/2+d),t]
                slab([p[1],x,t] if axis else p,[u,s,v] if axis else [s,u,v],shade,mat)
            panel(0,.12,-(z+h)/2,span,.24,z-h,"#202B3F")
            n,k=max(3,round(span/.66)),max(3,round((z-h)/.4))
            for i in range(n):
                for j in range(k):
                    panel(span*((i+.5)/n-.5),.047,-h-(j+.5)*(z-h)/k,
                          span/n-.012,.10,(z-h)/k-.012,("#455268","#38475F","#414C68")[(i*3+j*5+i*j)%3])
            for level in (-z+.14,-h-.12):
                panel(0,-.006,level,span,.018,.026,"#45CEFF","guide")
    return m.part(name,dict(rock=material("basalt",.42),guide=material("inlay",1.8)))


def blocks(model,name):
    """各部材の外寸を保ちながら12辺と8隅の面取りを作る。頂点は部材ごとの局所位置で保存。"""
    m=Mesh()
    rng=np.random.default_rng(model.q["seed"])
    palette=dict(trim="#C48849",cap="#394B66",stone="#AB9985",tile="#695E56")
    owner=[]
    corners,quads=box((2,2,2))
    for i,kind in enumerate(model.kinds):
        half=model.initial[i,18:21]
        bevel=min(.025,.14*half.min())
        v=np.repeat(corners,3,axis=0)*(half-bevel)+np.tile(np.eye(3),(8,1))*np.repeat(corners,3,axis=0)*bevel
        f=[]
        for face in quads:
            k=np.flatnonzero(np.ptp(corners[face],axis=0)==0)[0]
            f.append([3*j+k for j in face])
        for j in range(8):
            f.append([3*j,3*j+1,3*j+2])
            for axis in range(3):
                k=j^(1<<axis)
                if j<k:
                    x,y=(axis+1)%3,(axis+2)%3
                    f.append([3*j+x,3*k+x,3*k+y,3*j+y])
        shade=color(palette[kind])*rng.uniform(.76,1.22)
        start=m.n
        for face in f:
            a,b,c=v[face[:3]]
            if np.dot(a,np.cross(b-a,c-a))<0: face.reverse()
        m.add(v,f,"masonry",shade,orient=False)
        if kind=="trim":
            # 金帯の象嵌も母材の回転行列で動かす。
            x,y,z=half
            for sign in (-1,1):
                for level in (-.64,.64):
                    m.add(*box([1.76*x,.005,.012],[0,sign*y,level*z]),"masonry","#F1C078",orient=False)
                for k,shade in ((.60,"#283E59"),(.32,"#6AD7D7")):
                    r=k*min(z,x)
                    diamond=np.array([[r,0,0],[0,0,r],[-r,0,0],[0,0,-r]])
                    diamond[:,1]=sign*(y+.005-k*.005)
                    m.add(diamond,[[0,1,2,3]],"masonry",shade,orient=False)
        elif kind=="cap":
            for side in (-1,1):
                m.add(*box([1.74*half[0],.008,.024],[0,side*half[1],0]),
                      "masonry","#BB8B48",orient=False)
        owner.extend([i]*(m.n-start))
    p=m.part(name,dict(masonry=material("masonry")))
    return p,np.array(owner)


class Demolition:
    def __init__(self,stage,items,epoch,*,plan=None):
        from .. import native_rs
        from . import fracture_bake
        self.items=items
        q=next(x for x in items if "demolition" in x)
        self.structure=s=Structure(q["demolition"])
        self.playback=fracture_bake.prepare(s,plan)
        dll,_=native_rs.choose("rust")
        self.transform=dll if hasattr(dll,"hrs_rubble_vertices") else None
        self.start=q.get("t",0)
        self.epoch=epoch
        self.ground=stage.world.ground
        self.base=next(p for p in stage.world.parts if p.name=="world.ground")
        self.origin=np.asarray(q.get("at",[0,0,0]),float)
        self.origin[2]=float(self.ground.height(*self.origin[:2]))
        self.vault=s.q.get("vault")
        self.room=self.cut=self.paving=None
        self.walk=self.ground.walk
        name="world.rubble."+hashlib.sha256(repr((s.q,self.origin.tolist())).encode()).hexdigest()[:16]
        self.rubble,self.owner=blocks(s,name)
        self.local=self.rubble.V.copy()
        if self.vault:
            if (stage.spec["world"].get("surfaces",{}).get("deform_footprints")
                    or getattr(stage.world,"fluid",None) is not None):
                raise ValueError("地下室の開口には浅水・変形する足跡を外した地面が必要です")
            self.center=self.origin+self.vault["at"]
            self.opening=np.array(self.vault["opening"])
            self.size=np.array(self.vault["room"])
            self.cut=cut_ground(self.base,self.center,self.opening)
            paving=next((p for p in stage.world.parts if p.name=="world.paving"),None)
            if paving is not None:
                self.paving=cut_ground(paving,self.center,self.opening)
                if self.paving is not None:
                    self.paving.name=name+".paving"
            self.room=room_mesh(self.vault,self.origin,name+".vault")
        # 衝突用の水平な基礎と、現物の接地位置を確認する。
        spans=s.initial[:s.n,18:20]
        xy=s.initial[:s.n,None,:2]+np.array([[-1,-1],[1,-1],[1,1],[-1,1]])*spans[:,None]
        z=self.ground.height(*(xy.reshape(-1,2)+self.origin[:2]).T)
        if np.max(abs(z-self.origin[2]))>.005:
            raise ValueError("建物の基礎と地下室は平坦な地面に配置してください")
        self.active=bool(self.vault)
        self.drawn=None
        if self.active:
            # 敷石のある広場では上面への押し戻しも開口の範囲だけ解除する。
            self.ground.walk=[lambda x,y,f=f: np.where(
                (abs(x-self.center[0])<self.opening[0]/2)&(abs(y-self.center[1])<self.opening[1]/2),
                -np.inf,f(x,y)) for f in self.walk]
            self.ground.deformation=self

    def update(self,prints):
        if len(prints): raise ValueError("地下室での靴跡変形は未対応です")

    def surface(self,x,y,force=False):
        """上から見た固定床。外れた床板は自由剛体として扱う。"""
        x,y=np.broadcast_arrays(x,y)
        base=self.ground.original_surface(x,y)
        a,b,h=self.opening
        u=(x-self.center[0])/a+.5
        v=(y-self.center[1])/b+.5
        n,m=self.vault["columns"],self.vault["rows"]
        tile=np.clip(np.floor(n*u),0,n-1).astype(int)*m+np.clip(np.floor(m*v),0,m-1).astype(int)
        opened=self.structure.broken[self.structure.kinds=="tile"][tile]
        return np.where((u>0)&(u<1)&(v>0)&(v<1),
                        np.where(opened,self.center[2]-self.size[2],self.center[2]),base)

    def clearance(self,point):
        """世界XYZの点がある空間の床と天井。固定した構造のみ。土の中は None。"""
        x,y,z=point
        top=float(self.ground.height(x,y))
        if self.vault:
            u,v,t=np.abs(x-self.center[0]),np.abs(y-self.center[1]),z-self.center[2]
            floor=self.center[2]-self.size[2]
            if u<self.size[0]/2 and v<self.size[1]/2 and -self.size[2]<=t<=-self.opening[2]:
                return floor,(np.inf if top==floor else self.center[2]-self.opening[2])
        return (top,np.inf) if z>=top else None

    def push(self,p,r):
        """人物の水平移動を、まだ接合されている壁で止める。"""
        s=self.structure
        out=np.array(p,float)-self.origin[:2]
        fixed=s.initial[:s.n]
        near=np.all(abs(fixed[:,:2]-out)<=fixed[:,18:20]+r,axis=1)
        for row in fixed[near & ~s.broken & (s.kinds!="tile")]:
            if row[2]-row[20]>=1.65 or row[2]+row[20]<=0: continue
            c,h=row[:2],row[18:20]
            delta=out-np.clip(out,c-h,c+h)
            length=np.linalg.norm(delta)
            if 0<length<r: out+=delta*(r/length-1.)
            elif length==0:
                k=np.argmin(h-abs(out-c))
                out[k]=c[k]+(h[k]+r)*(1 if out[k]>=c[k] else -1)
        return out+self.origin[:2]

    def restart(self,epoch):
        self.epoch=epoch
        self.structure.reset()
        if self.drawn is not None: self.drawn=-1

    def seek(self,t):
        player=self.playback or self.structure
        player.seek(t-self.epoch-self.start)

    def vertices(self):
        a=self.structure.a
        if self.transform is not None:
            from ..native_rs import rubble_vertices
            return rubble_vertices(self.transform,self.local,self.owner,a,self.origin)
        return (np.einsum("ni,nij->nj",self.local,a[self.owner,9:18].reshape(-1,3,3))
                +a[self.owner,:3]+self.origin)

    def upload(self,renderer):
        name=self.rubble.name
        fresh=name not in renderer.mesh or self.drawn is None
        if fresh and self.room:
            renderer.replace_ground(self.cut,True)
            if self.paving is not None:
                renderer.show("world.paving",False)
                if self.paving.name not in renderer.mesh: renderer.add(self.paving)
                renderer.show(self.paving.name,True)
            if self.room.name not in renderer.mesh: renderer.add(self.room)
            renderer.show(self.room.name,True)
        # 破断前は固定されたまま。巻き戻したときは静止形を一度だけ送り直す。
        pose=self.structure.frame if self.structure.broken.any() else 0
        if fresh or self.drawn!=pose:
            self.rubble.V=self.vertices()
            renderer.add(self.rubble,skip_weld=True)
            if fresh: renderer.show(name,True)
            self.drawn=pose

    def detach(self,stage):
        if stage.R is not None and not stage._cleared:
            stage.R.show(self.rubble.name,False)
            if self.room:
                stage.R.show(self.room.name,False)
                if self.paving is not None:
                    stage.R.show(self.paving.name,False)
                    stage.R.show("world.paving",True)
                stage.R.replace_ground(self.base,True)
        if self.ground.deformation is self:
            self.ground.deformation=None
            self.ground.walk=self.walk
