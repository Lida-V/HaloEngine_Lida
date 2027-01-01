"""複数の誘電体を通った太陽光。単球の回転対称表と同じ転送枠に3次元で格納。"""
import numpy as np

SIZE=32
PLANES=48
HALF=1.5
REACH=6.


def basis(sun):
    u=np.cross(sun,[1,0,0] if abs(sun[0])<.9 else [0,1,0])
    u/=np.linalg.norm(u)
    return np.array([u,np.cross(sun,u),-sun])


def trace(data,rays,origins,owner,centers,require_ball=True):
    """空気に戻るたびに出射枝を返す。全反射と4層を越える枝は集光に含めない。"""
    from .caustic import refract
    sun=np.asarray(data["sun"])
    count=len(origins)
    o=origins
    d=np.broadcast_to(-sun,o.shape)
    power=np.ones_like(o)
    level=np.zeros(count,int)
    media=np.ones((count,5))
    lens=np.full(count,-1,int)
    entries=np.zeros(count,int)
    ids=np.arange(count)
    first=np.empty_like(o)
    for _ in range(16):
        t,f=rays.ray(o,d)
        take=(f>=0)&(data["ior"][f]>0)
        if not take.any():break
        ids,d,f,power=ids[take],d[take],f[take],power[take]
        p=o[take]+d*t[take,None]
        a,b,c=data["V"][data["T"][f]].transpose(1,0,2)
        normal=np.cross(b-a,c-a)
        which=owner[f]
        ball=which>=0
        normal[ball]=p[ball]-centers[which[ball]]
        normal/=np.maximum(1.e-14,np.linalg.norm(normal,axis=1,keepdims=True))
        inward=(d*normal).sum(1)<0
        normal[~inward]*=-1
        lev=level[ids]
        after=lev+np.where(inward,1,-1)
        index=data["ior"][f]
        eta=media[ids,lev]/np.where(inward,index,media[ids,np.maximum(0,lev-1)])
        d,energy=refract(d,normal,eta[:,None])
        power*=energy*np.sqrt(np.clip(data["albedo"][f],0,1))
        valid=(after>=0)&(after<=4)&(power.max(1)>1.e-7)
        first[ids[entries[ids]==0]]=p[entries[ids]==0]
        entries[ids[inward]]+=1
        level[ids]=after
        push=valid&inward
        media[ids[push],after[push]]=index[push]
        lens[ids[ball&inward]]=which[ball&inward]
        emit=valid&(after==0)&(entries[ids]>=2)&(d@sun<-.05)
        if require_ball:emit&=lens[ids]>=0
        if emit.any():
            q=ids[emit]
            yield lens[q],first[q],p[emit],d[emit],power[emit]
        if not valid.any():break
        ids,d,power=ids[valid],d[valid],power[valid]
        o=p[valid]-.00025*normal[valid]


def deposit(table,frame,center,r,first,leave,d,power,area):
    # 局所座標は横・縦・太陽から遠ざかる方向。各断面の単位面積あたりに換算。
    start=(leave-center)@frame.T/r
    ray=d@frame.T
    energy=power*(area/(2*HALF*r/SIZE)**2)/ray[:,2:3]
    for k,plane in enumerate(table):
        t=((k+.5)*REACH/PLANES-start[:,2])/ray[:,2]
        xy=start[:,:2]+t[:,None]*ray[:,:2]
        cell=(xy+HALF)*(SIZE/(2*HALF))
        ok=(t>0)&(cell>=0).all(1)&(cell<SIZE).all(1)
        if not ok.any():continue
        i,j=cell[ok].astype(int).T
        key=j*SIZE+i
        flat=plane.reshape(-1,12)
        for channel in range(3):
            flat[:,channel]+=np.bincount(key,energy[ok,channel],minlength=SIZE*SIZE)
        # 実際に通れた枝を遮蔽の代表にする。球面上の出射位置を平均すると球内に入る。
        flat[key,3:6]=leave[ok]
        flat[key,6:9]=first[ok]
        flat[key,9:12]=-d[ok]


def bundles(data,grids,owner,steps=144):
    from ..lighting.rays import Rays
    sun=np.asarray(data["sun"])
    frame=basis(sun)
    centers=np.array([g[0] for g in grids])
    tables={}
    rays=Rays(data["V"],data["T"],backend="cpu")
    try:
        top=(data["V"]@sun).max()+.01
        # 直前の平板で生じる横ずれを見込み、半径の1.25倍を採光する。
        uv=(np.indices((steps,steps)).reshape(2,-1).T+.5)/steps*2-1
        apertures=[]
        for center,r,_ in sorted(grids,key=lambda g:g[1]):
            width=r*1.25
            xy=center@frame[:2].T
            samples=xy+width*uv
            take=np.ones(len(samples),bool)
            for prev,size in apertures:
                take&=(abs(samples-prev)>size).any(1)
            apertures.append((xy,width))
            if not take.any():continue
            origins=samples[take]@frame[:2]+top*sun
            for lens,first,leave,d,power in trace(data,rays,origins,owner,centers):
                for i in np.unique(lens):
                    if i not in tables:tables[i]=np.zeros((PLANES,SIZE,SIZE,12),np.float32)
                    ok=lens==i
                    deposit(tables[i],frame,*grids[i][:2],first[ok],leave[ok],d[ok],power[ok],(2*width/steps)**2)
    finally:rays.close()
    # 負の半径は直交格子。単球表と同じ 49152 行。
    return [(centers[i],-grids[i][1],t) for i,t in tables.items() if t[...,0:3].any()]


def sample(center,r,table,points,normals,sun,rays):
    out=np.zeros_like(points,dtype=float)
    p=(points-center)@basis(sun).T/r
    grid=(p+[HALF,HALF,0])*[SIZE/(2*HALF),SIZE/(2*HALF),PLANES/REACH]
    ids=np.flatnonzero(((grid>=0)&(grid<[SIZE,SIZE,PLANES])).all(1))
    if not len(ids):return out
    # 光量は8近傍で補間。遮蔽には最大寄与の実経路を使い、位置を混ぜない。
    pos=grid[ids]-.5
    lo=np.floor(pos).astype(int)
    frac=pos-lo
    flux=np.zeros((len(ids),3))
    rows=np.zeros((len(ids),12),np.float32)
    best=np.zeros(len(ids))
    for offset in np.ndindex(2,2,2):
        x,y,z=np.clip(lo+offset,0,[SIZE-1,SIZE-1,PLANES-1]).T
        q=table[z,y,x]
        w=np.where(offset,frac,1-frac).prod(1)
        cosine=np.maximum(0,(normals[ids]*q[:,9:12]).sum(1))
        value=(w*cosine)[:,None]*q[:,:3]
        flux+=value
        weight=value.max(1)
        take=weight>best
        rows[take],best[take]=q[take],weight[take]
    v=rows[:,3:6]-points[ids]
    length=np.linalg.norm(v,axis=1)
    q=(length>.0015)&(best>1.e-7)
    if q.any():
        i=ids[q]
        _,before=rays.ray(rows[q,6:9]+.001*sun,sun)
        _,after=rays.ray(points[i],v[q]/length[q,None],length[q]-.001)
        out[i]=flux[q]*((before<0)&(after<0))[:,None]
    return out
