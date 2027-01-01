# Copyright (c) 2026 Lida
"""間接光を遮る体と葉。骨は描画用の行列、風は描画用の頂点属性を使う。"""
import ctypes as ct
import time
import numpy as np
from ..core.geom import ptr


def _body(rig):
    from ..move.sway import capsules
    from ..move.shape import of
    shape=of(rig)
    segments=[(name,a,b,r) for name,a,b,r,_ in capsules(rig)]
    segments.extend(v for v in shape.trunk if v[0] in ("Pelvis","Spine"))
    for side in "LR":
        for bone,r in (("Hand",shape.limb["Hand"]*1.45),("Foot",shape.half*.82)):
            name=bone+"."+side
            i=rig.i[name]
            segments.append((name,rig.H[i],rig.T[i],r))
    return (np.asarray([rig.i[n] for n,*_ in segments],int),
            np.asarray([[a,b] for _,a,b,_ in segments]),np.asarray([r for _,_,_,r in segments]))


def _surface(p,mat,tri,spacing,indices=None):
    """三角形の面積に合わせてサンプルを増やし、UVの抜けを面上で判定。"""
    from .rain_garment import cutout
    v=p.V[tri]
    area=.5*np.linalg.norm(np.cross(v[:,1]-v[:,0],v[:,2]-v[:,0]),axis=1)
    tex=mat.texture
    mask=(mat.cutout or cutout(mat,p.name)) and tex is not None and tex.ndim==3 and tex.shape[2]==4
    count=np.clip(np.ceil(area/spacing**2),4 if mask else 1,32768 if spacing<.01 else 256).astype(int)
    i=np.repeat(np.arange(len(tri)),count)
    j=np.arange(len(i))-(np.cumsum(count)-count)[i]
    u=np.sqrt((j+.5)/count[i])
    t=np.mod((j+.5)*.61803399+.371*(i if indices is None else indices[i]),1.)
    b=np.stack([1-u,u*(1-t),u*t],1)
    b[count[i]==1]=1/3
    if mask:
        uv=np.einsum('ni,nij->nj',b,p.uv[tri[i]]) if p.uv is not None else np.zeros((len(b),2))
        h,w=tex.shape[:2]
        x,y=(np.mod(uv,1)*[w,h]).astype(int).T
        valid=tex[y%h,x%w,3]*float(mat.alpha)>=127.5
        i,b=i[valid],b[valid]
    a=area[i]*float(mat.alpha)/count[i]
    return tri[i],b,a


def _garment(parts,rig):
    """按分した面積と骨の重みから髪・衣装の細長い遮蔽物を作る。"""
    from .rain_garment import part_kind,HAIR,ORNAMENT
    from ..modeling.weights import output_skin
    from scipy.spatial import cKDTree
    buckets=[[],[]]
    for p in parts:
        if not p.W:continue
        skin=None
        kind=part_kind(p.name)
        for i,mat in enumerate(p.mats):
            if not mat.visible or mat.alpha<=0:continue
            hair=mat.role=="hair" or kind in (HAIR,ORNAMENT)
            if not hair and not kind and mat.role!="cloth":continue
            faces=p.T[p.mat==i] if p.mat is not None else p.T
            if not len(faces):continue
            tri,b,mass=_surface(p,mat,faces,.0035 if mat.cutout or mat.texture is not None else .005)
            if not len(tri) or not mass.sum():continue
            if skin is None:skin=output_skin(p,rig.i)
            j,w=skin
            pts=np.einsum('ni,nij->nj',b,p.V[tri])
            weights=w[tri]*b[:,:,None]
            buckets[int(hair)].append((pts,mass,j[tri],weights,p.V[tri]))
    records=[]
    for hair,group in enumerate(buckets):
        if not group:continue
        pts,mass,j,weights,V=map(np.concatenate,zip(*group))
        # 空間的に離れた房・袖・裾を分け、広い隙間に中心を置かない。
        count=min(len(pts),16 if hair else 24)
        seeds=[mass.argmax()]
        d=np.full(len(pts),np.inf)
        for _ in range(count-1):
            d=np.minimum(d,((pts-pts[seeds[-1]])**2).sum(1))
            seeds.append(d.argmax())
        centers=pts[seeds]
        for _ in range(3):
            ids=cKDTree(centers).query(pts)[1]
            total=np.bincount(ids,mass,minlength=count)
            centers=np.stack([np.bincount(ids,mass*x,minlength=count) for x in pts.T],1)/np.maximum(total[:,None],1e-12)
        for k in range(count):
            if total[k]<1e-6:continue
            sel=ids==k
            r=pts[sel]-centers[k]
            a=mass[sel]/total[k]
            val,axes=np.linalg.eigh(r.T@(r*a[:,None]))
            axis=axes[:,-1]
            # 主軸に沿った16×16の被覆。透明画素と、三角形のない隙間は両方空ける。
            across=axes[:,1]
            xy=r@np.column_stack((axis,across))
            half,radius=np.maximum(.006,abs(xy).max(0)+.001)
            uv=np.clip(((xy/[half,radius]+1)*8).astype(int),0,15)
            area=np.bincount(16*uv[:,1]+uv[:,0],mass[sel],minlength=256)
            bits=np.packbits(area>.12*half*radius/64,bitorder="little").view('<u4')
            # 曲がった房は厚みも残し、平面近似の寄与を下げる。
            flat=np.clip(1.-np.sqrt(max(0,val[0]))/radius*1.65,0.,1.)
            density=1-np.exp(-.75*total[k]/(np.pi*radius**2+4*half*radius))
            # 両端の寄与を別々に事前集計。各頂点の4本の描画用ウェイトを保つ。
            offset=np.clip((r@axis)/max(half,.005),-1,1)
            ends=[]
            for side in (-1,1):
                wt=a*(1+side*offset)
                wt=wt/max(wt.sum(),1e-12) if wt.sum()>0 else a
                l=weights[sel]*wt[:,None,None]
                v=V[sel]
                columns=[np.bincount(j[sel].ravel(),(l*x[:,:,None]).ravel(),minlength=len(rig.H))
                         for x in (*v.transpose(2,0,1),np.ones(v.shape[:2]))]
                cols=np.column_stack(columns)
                # 端点を主軸上へ戻す（局所傾きは骨ごとに残す）。
                cols[:,:3]+=cols[:,3:]*(centers[k]+axis*half*side-cols[:,:3].sum(0))
                ends.append(cols)
            normal=np.cross(axis,across)
            orient=.5*(ends[0][:,3]+ends[1][:,3])[:,None]*normal
            records.append((ends,radius,density,hair,orient,bits,flat))
    if not records:return None
    ends,radius,density,hair,orient,bits,flat=map(np.asarray,zip(*records))
    return ends.astype(np.float32),radius,density,hair,orient.astype(np.float32),bits,flat


def _leaves(parts):
    """三角形ごとの範囲を一度だけ用意する。標本は照り返しの届く範囲だけ作る。"""
    from scipy.spatial import cKDTree
    for p in parts:
        if p.wind is None or p.W:continue
        mats=np.array([m.visible and (m.through>0 or m.cutout or m.name in
                       ("leaf","broadleaf","leafsolid","blade","puff")) for m in p.mats])
        batch=[]
        for i in np.flatnonzero(mats):
            tri=p.T[p.mat==i] if p.mat is not None else p.T
            tri=tri[(p.wind[tri,:2]>0).any(axis=(1,2))]
            if not len(tri):continue
            v=p.V[tri]
            center=v.mean(1)
            r=np.linalg.norm(v-center[:,None],axis=2).max(1)
            batch.append((p.mats[i],tri,cKDTree(center),float(r.max())))
        if batch:yield p,batch


def _near(points,centers,limit):
    """最寄りの集計中心からの距離。照会点が多くても総当たりの配列を作らない。"""
    if len(centers)>5:
        from scipy.spatial import cKDTree
        return cKDTree(centers).query(points,distance_upper_bound=limit)[0]<limit
    keep=np.zeros(len(points),bool)
    for center in centers:
        diff=points-center
        keep |= np.einsum('ij,ij->i',diff,diff)<limit*limit
    return keep


def _clumps(parts,targets=None,leaves=None,previous=None,store=None):
    """各11 cm立方を丸ごと再利用。境界を横切る三角は新しい区画側で再標本化する。"""
    for index,(p,batch) in enumerate(_leaves(parts) if leaves is None else leaves):
        old=previous[1].get(index) if previous is not None else None
        centers=previous[0] if old is not None else None
        samples=[]
        for mat,tri,tree,r in batch:
            indices=None
            if targets is not None:
                hits=tree.query_ball_point(targets,8.20+r,return_sorted=False)
                selected=np.zeros(len(tri),bool)
                for ids in hits:selected[ids]=True
                indices=np.flatnonzero(selected)
                if centers is not None and r<7.90:
                    # 三角外接球＋区画の半対角が旧領域に収まるものだけ省く。
                    indices=indices[~_near(tree.data[indices],centers,7.90-r)]
                if not len(indices):continue
                tri=tri[indices]
            samples.append(_surface(p,mat,tri,.036,indices))
        keys=np.empty(0,np.int64)
        cells=np.empty((0,3),float)
        rows=np.empty((0,12),np.float32)
        if samples:
            tri,b,area=map(np.concatenate,zip(*samples))
            if len(tri):
                keys,cells,rows=_cluster(p,tri,b,area)
                if targets is not None:
                    # 半端に標本が入った外側の区画は次回の再利用対象にしない。
                    valid=_near(cells,targets,8.10)
                    keys,cells,rows=keys[valid],cells[valid],rows[valid]
        if old is not None:
            # 8.20 mの標本範囲の内側8.10 mは、区画の半対角0.096 mを足しても完全。
            use=_near(old[1],targets,8.10)
            fresh=~_near(cells,centers,8.10)
            keys,cells,rows=(np.concatenate((a[use],b[fresh])) for a,b in zip(old,(keys,cells,rows)))
            order=np.argsort(keys)
            keys,cells,rows=keys[order],cells[order],rows[order]
        if store is not None:store[index]=(keys,cells,rows)
        if len(rows):yield rows


def _cluster(p,tri,b,area):
    c=np.einsum('ni,nij->nj',b,p.V[tri])
    key=np.floor(c/.11).astype(np.int64)
    keys,first,idx=np.unique(key[:,0]+(key[:,1]<<20)+(key[:,2]<<40),return_index=True,return_inverse=True)
    idx=idx.ravel()
    mass=np.maximum(np.bincount(idx,area),1e-10)
    center=np.column_stack([np.bincount(idx,area*x)/mass for x in c.T])
    radius=np.zeros(len(center))
    np.maximum.at(radius,idx,np.linalg.norm(c-center[idx],axis=1)+np.sqrt(area/np.pi))
    radius=np.clip(radius,.014,.095)
    density=1-np.exp(-mass*.76/(np.pi*radius**2))
    # 同じ葉の位相を保つ。0と255の位相を平均して逆相にしない。
    largest=np.zeros(len(center))
    np.maximum.at(largest,idx,area)
    chosen=np.full(len(center),len(area),int)
    np.minimum.at(chosen,idx,np.where(area==largest[idx],np.arange(len(area)),len(area)))
    wind=np.rint(255*np.clip(np.einsum('ni,nij->nj',b[chosen],p.wind[tri[chosen]]),0,1))
    rows=np.column_stack((center,radius,center,density,wind))
    keep=density>.035
    return keys[keep],(key[first[keep]]+.5)*.11,rows[keep].astype(np.float32)


class Shade:
    def __init__(self,world,rig,base=None):
        self.base=base
        self.garment=None
        self.world=world
        self.rig=rig
        self.tree=None
        self.ready=False
        self.body=None
        # 操作中は進む先を別スレッドで集計する。範囲が合う結果だけ使うので、絵は同期した計算と同じ。
        self.ahead=False
        self._job=None
        self._last=self._motion=None
        self.waits=[]
        self.records=np.zeros((96,12),np.float32)
        self.masks=np.zeros((96,8),np.uint32)

    def prepare(self):
        from scipy.spatial import cKDTree
        if self.rig is not None:self.body=_body(self.rig)
        if self.base is not None:self.garment=_garment(self.base.parts.values(),self.rig)
        if self.garment is not None:
            ends,_,_,_,orient,*_=self.garment
            # 骨ごとの両端と向きを一括で変換。向きには平行移動を足さない。
            packed=np.zeros((len(ends)*3,*ends.shape[2:]),np.float32)
            packed[:2*len(ends)]=ends.reshape(-1,*ends.shape[2:])
            packed[2*len(ends):,:,:3]=orient
            self._active=np.flatnonzero(packed.any(axis=(0,2)))
            self._project=np.ascontiguousarray(packed[:,self._active]).reshape(len(packed),-1)
        self._leaves=list(_leaves(self.world.parts))
        self._centers=None
        self._zones=[]
        self._home=None
        self._cells={}
        self.rebuilds=0
        self.cloud=np.empty((0,12),np.float32)
        self.ready=True
        # 小場面と単体試験は、従来どおり一度だけ全域を準備する。
        if sum(len(t) for _,batch in self._leaves for _,t,_,_ in batch)<2048:
            self._refresh(None)
            self._leaves=[]

    def _trim_zones(self):
        # 点群・探索木・区画を合わせて履歴は概ね64 MiB以下。
        while len(self._zones)>3 or sum(len(z[1]) for z in self._zones)>320000:
            self._zones.pop()

    def _refresh(self,targets):
        if targets is not None and self._centers is not None:
            delta=targets[:,None]-self._centers
            if (delta*delta).sum(2).min(1).max()<=4.:return
            # 往復や視点の切替に備えて、直近の探索木も再利用する。
            for i,(c,cloud,tree,cells) in enumerate(self._zones):
                delta=targets[:,None]-c
                if (delta*delta).sum(2).min(1).max()<=4.:
                    self._zones.pop(i)
                    self._zones.insert(0,(self._centers,self.cloud,self.tree,self._cells))
                    self._trim_zones()
                    self._centers,self.cloud,self.tree,self._cells=c,cloud,tree,cells
                    return
            if self._take(targets):return
            if self._home is not None and self._covers(targets,self._home[0]):
                # やり直しなどで始めの場所へ戻った。ここだけは履歴から消さずに持っている。
                self._zones.insert(0,(self._centers,self.cloud,self.tree,self._cells))
                self._trim_zones()
                self._centers,self.cloud,self.tree,self._cells=self._home
                return
        if targets is not None and hasattr(self,"route"):
            # 開始地点から到達地点までの短い区間は先に集計する。旋回や迂回時も範囲外なら再取得する。
            a,b=self.route
            span=b-a
            length=float(np.linalg.norm(span))
            if .1<length<=24 and np.linalg.norm(targets[0,:2]-a)<length+2:
                t=np.clip(np.dot(targets[0,:2]-a,span)/length**2,0,1)
                axis=np.linspace(0.,1.,int(np.ceil(length/2.4))+1)-t
                offsets=axis[:,None]*np.r_[span,0.]
                targets=np.vstack((targets,targets[0]+offsets,targets[1]+offsets))
        previous=None
        if self._centers is not None and targets is not None:
            previous=(self._centers,self._cells)
            self._zones.insert(0,(self._centers,self.cloud,self.tree,self._cells))
            self._trim_zones()
        self.rebuilds+=1
        self._centers,self.cloud,self.tree,self._cells=self._build(targets,previous)

    def _build(self,targets,previous):
        """中心の組の集計。自分の状態は読まないので、別スレッドからも呼べる。"""
        from scipy.spatial import cKDTree
        cells={}
        groups=list(_clumps((),targets,self._leaves,previous,cells if targets is not None else None))
        cloud=np.vstack(groups) if groups else np.empty((0,12),np.float32)
        return targets,cloud,cKDTree(cloud[:,:3]) if len(cloud) else None,cells

    @staticmethod
    def _covers(targets,centers):
        delta=targets[:,None]-centers
        return (delta*delta).sum(2).min(1).max()<=4.

    def _prefetch(self,targets):
        """動く向きの1.4 m先が用意した範囲から出るなら、1.8 m先を中心に集計を始める。"""
        import threading
        if self._last is None or self._last.shape!=targets.shape or np.abs(targets-self._last).max()>.5:
            self._motion=np.zeros_like(targets)
        else:
            self._motion=.8*self._motion+.2*(targets-self._last)
        self._last=targets
        if self._job is not None and self._job["thread"].is_alive() or self._centers is None:
            return
        length=np.linalg.norm(self._motion,axis=1,keepdims=True)
        way=np.where(length>.002,self._motion/np.maximum(length,1e-9),0.)
        if not way.any():return
        ready=[self._centers,*(z[0] for z in self._zones)]
        if self._job is not None:ready.append(self._job["centers"])
        if any(self._covers(targets+1.4*way,c) for c in ready):return
        job=dict(centers=targets+1.8*way,out=None)
        previous=(self._centers,self._cells)
        def work():
            job["out"]=self._build(job["centers"],previous)
        job["thread"]=threading.Thread(target=work,daemon=True)
        self._job=job
        job["thread"].start()

    def _take(self,targets):
        """先に集計した範囲へ入ったら差し替える。終わっていなければ残りを待つ。"""
        job=self._job
        if job is None or not self._covers(targets,job["centers"]):return False
        start=time.perf_counter()
        job["thread"].join()
        self.waits.append((time.perf_counter()-start)*1000)
        del self.waits[:-600]
        self._job=None
        if job["out"] is None:return False
        self._zones.insert(0,(self._centers,self.cloud,self.tree,self._cells))
        self._trim_zones()
        self._centers,self.cloud,self.tree,self._cells=job["out"]
        return True

    def warm(self,focus,eye):
        """窓を出す前に、人物の準備と始めの場所の葉を済ませる。注視点と視点はおよそでよい（2 m以内なら使い回す）。"""
        if not self.ready:self.prepare()
        if self._leaves:
            self._refresh(np.array([focus,eye],float))
            # やり直したときの視点の向きは分からないので、まわり8方向を用意する。
            r=eye-focus
            a=np.arctan2(r[1],r[0])+np.arange(8)*np.pi/4
            ring=focus+np.column_stack((np.hypot(r[0],r[1])*np.column_stack((np.cos(a),np.sin(a))),np.full(8,r[2])))
            self._home=self._build(np.vstack((focus,ring)),(self._centers,self._cells))

    def update(self,matrices,focus,eye,sources):
        if not self.ready:self.prepare()
        n=k=0
        if self.body is not None and matrices is not None:
            ids,ends,r=self.body
            M=matrices[ids]
            q=ends@M[:,:,:3].transpose(0,2,1)+M[:,None,:,3]
            n=len(ids)
            self.records[:n,:3]=q[:,0]
            self.records[:n,4:7]=q[:,1]
            self.records[:n,3]=r*np.linalg.norm(M[:,0,:3],axis=1)
            self.records[:n,7]=1
            if self.garment is not None:
                ends,radius,density,_,orient,bits,flat=self.garment
                dst=self.records[n:n+len(radius)]
                fit=self._project@matrices[self._active].transpose(0,2,1).reshape(-1,3)
                q=fit[:len(ends)*2].reshape(len(ends),2,3)
                dst[:,:3],dst[:,4:7]=q[:,0],q[:,1]
                dst[:,3]=radius*np.linalg.norm(M[0,0,:3])
                dst[:,7]=density
                dst[:,8:11]=fit[len(ends)*2:]
                dst[:,11]=flat
                self.masks[n:n+len(dst)]=bits
                n+=len(dst)
        if self._leaves or self.tree is not None:
            targets=np.array([focus,eye,*sources[:,:3]] if len(sources) else [focus,eye],float)
            if self._leaves:
                self._refresh(targets)
                if self.ahead:self._prefetch(targets)
        if self.tree is not None:
            # 複数の反射源を同時に扱う。遠い房は寄与を滑らかに減らす。
            dist,ids=self.tree.query(targets,k=65,distance_upper_bound=6.)
            valid=np.flatnonzero(np.isfinite(dist.ravel()))
            if len(valid):
                ix=valid[np.argsort(dist.ravel()[valid])]
                chosen,first=np.unique(ids.ravel()[ix],return_index=True)
                order=np.argsort(first)
                capacity=min(96-n,64)
                k=min(len(order),capacity)
                dst=self.records[n:n+k]
                dst[:]=self.cloud[chosen[order[:k]]]
                d=dist.ravel()[ix[first[order]]]
                stop=d[k] if len(d)>k else 6.
                dst[:,7]*=np.clip((stop-d[:k])/max(.12,stop*.18),0,1)
        return n,k

    def bind(self,renderer,focus,eye,sources):
        n,k=self.update(getattr(renderer,"_shade_pose",None),focus,eye,sources)
        send=getattr(renderer.d,"hr_bounce_masks",None)
        if send is None:
            send=renderer.d.hr_bounce_shade
            send.argtypes=[ct.c_int,ct.c_int,ct.c_void_p]
            ok=send(n,k,ptr(self.records))
        else:
            send.argtypes=[ct.c_int,ct.c_int,ct.c_void_p,ct.c_void_p]
            ok=send(n,k,ptr(self.records),ptr(self.masks))
        if not ok:raise RuntimeError(renderer._err())
