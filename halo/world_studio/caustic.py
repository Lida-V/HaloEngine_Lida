"""太陽光を球に入射させ、最初の受光面に届いた光束を面積で割る。"""
import numpy as np

SIDE=128


def sphere(center,r):
    # 両極は1点ずつにして縮退面を作らない。
    rows,cols=48,96
    a,b=np.mgrid[1:rows,0:cols]
    a=a*np.pi/rows
    b=b*2*np.pi/cols
    v=np.stack([np.sin(a)*np.cos(b),np.sin(a)*np.sin(b),np.cos(a)],axis=-1)
    v=np.vstack(([0,0,1],v.reshape(-1,3),[0,0,-1]))
    t=[]
    for i in range(cols):
        j=(i+1)%cols
        t.append((0,1+i,1+j))
        for k in range(rows-2):
            x,y=1+k*cols+i,1+k*cols+j
            t.extend(((x,x+cols,y),(y,x+cols,y+cols)))
        t.append((len(v)-1,y+cols,x+cols))
    return np.asarray(center)+r*v,np.array(t)


def refract(d,n,eta):
    c=np.clip(-np.sum(n*d,axis=1,keepdims=True),0,1)
    a=np.sqrt(np.maximum(0,1-eta**2*(1-c*c)))
    transmission=(1-((eta-1)/(eta+1))**2)*(1-(1-np.minimum(c,a))**5)
    return eta*d+(eta*c-a)*n,transmission


def photons(rays,center,r,ior,tint,sun,steps=192):
    # 太陽に正対する円盤を等面積に分割。球の厚さに応じて出射位置も動く。
    u=np.cross(sun,[1,0,0] if abs(sun[0])<.9 else [0,1,0])
    u/=np.linalg.norm(u)
    v=np.cross(sun,u)
    x,y=(np.mgrid[:steps,:steps]+.5)*2/steps-1
    disk=x*x+y*y<1
    x,y=x[disk,None],y[disk,None]
    n=x*u+y*v+np.sqrt(1-x*x-y*y)*sun
    entry=center+r*n
    _,block=rays.ray(entry+.0004*sun,sun)
    ok=block<0
    n,entry=n[ok],entry[ok]
    if not len(n):return
    inner,a=refract(-sun,n,1/ior)
    exit_pt=entry-2*r*np.sum(inner*n,axis=1,keepdims=True)*inner
    direction,b=refract(inner,(center-exit_pt)/r,ior)
    o=exit_pt+.0006*direction
    distance,face=rays.ray(o,direction)
    ok=(face>=0)&(direction[:,2]<0)
    if not ok.any():return
    hit=o[ok]+distance[ok,None]*direction[ok]
    energy=a[ok]*b[ok]*np.asarray(tint)*(2*r/steps)**2
    return hit,face[ok],energy


# 球の半径を単位にした光軸方向の距離と軸からの半径。シェーダーと共通。
DEPTH=192
REACH=6.
WIDTH=2.


def beam(ior,tint):
    """環状の入射束を追い、光軸を横切る前後の枝を分けて角度あたりの光束を求める。"""
    from scipy.ndimage import gaussian_filter1d
    count=2048
    u=(np.arange(count)+.5)/count
    entry=np.column_stack((u,np.zeros(count),-np.sqrt(1-u*u)))
    inside,a=refract(np.array([0.,0.,1.]),entry,1/ior)
    leave=entry-2*np.sum(inside*entry,axis=1,keepdims=True)*inside
    d,b=refract(inside,-leave,ior)
    # 2πu du / (π(r2²-r1²))。最後に受光面の向きによる余弦を掛ける。
    area=(2*np.arange(SIDE)+1)*(WIDTH/SIDE)**2
    power=2*u/count*a[:,0]*b[:,0]/np.maximum(.01,d[:,2])
    table=np.zeros((DEPTH,SIDE,2,7),np.float32)
    for iz in range(DEPTH):
        z=(iz+.5)*REACH/DEPTH
        t=(z-leave[:,2])/np.maximum(.01,d[:,2])
        x=leave[:,0]+t*d[:,0]
        k=np.floor(abs(x)*SIDE/WIDTH).astype(int)
        active=(d[:,2]>.01)&(k<SIDE)&(t>0)
        for branch,sign in enumerate((1,-1)):
            take=active & (x*sign>=0)
            if not take.any():continue
            def sum_ring(value):
                flux=np.bincount(k[take],(value*power)[take],minlength=SIDE)
                return gaussian_filter1d(flux,.92,mode="reflect")
            total=sum_ring(1)
            dst=table[iz,:,branch]
            dst[:,:3]=(total/area)[:,None]*tint
            for j,v in enumerate((sign*u,entry[:,2],sign*leave[:,0],leave[:,2])):
                dst[:,j+3]=sum_ring(v)/np.maximum(total,1.e-20)
    return table


def bake(data,balls):
    if not balls or data["sun"][2]<=0 or not np.any(data["solar"]):return
    glass=np.flatnonzero(data["ior"]>0)
    points=data["V"][data["T"][glass]]
    focus=np.zeros(len(data["T"]),bool)
    owner=np.full(len(focus),-1,np.int32)
    grids=[]
    cache={}
    for center,r,ior,tint in balls:
        if ior==1:continue
        center=np.asarray(center,float)
        ball=np.all(abs(np.linalg.norm(points-center,axis=2)-r)<max(.0001,r*1.e-5),axis=1)
        if not ball.any():continue
        key=(ior,*tint)
        if key not in cache:cache[key]=beam(ior,np.asarray(tint))
        owner[glass[ball]]=len(grids)
        grids.append((center,r,cache[key]))
        focus[glass[ball]]=True
    if grids:
        if len(grids)>1 or not focus[glass].all():
            from .lenses import bundles
            grids.extend(bundles(data,grids,owner))
        data["caustics"]=grids
        data["focus"]=focus


def sample(grids,points,normals,sun,rays):
    """受光点から球の出射位置まで、入射位置から太陽までを現在の形状で照合。"""
    out=np.zeros_like(points,dtype=float)
    for center,r,table in grids:
        if r<0:
            from .lenses import sample as compound
            out+=compound(center,-r,table,points,normals,sun,rays)
            continue
        delta=(points-center)/r
        z=-(delta@sun)
        side=delta+sun*z[:,None]
        radius=np.linalg.norm(side,axis=1)
        ids=np.flatnonzero((z>=0)&(z<REACH)&(radius<WIDTH))
        if not len(ids):continue
        axis=side[ids]/np.maximum(radius[ids,None],1.e-8)
        cells=table[(z[ids]*DEPTH/REACH).astype(int),(radius[ids]*SIDE/WIDTH).astype(int)]
        for branch in (0,1):
            which=cells[:,branch,:3].max(axis=1)>1.e-7
            if not which.any():continue
            q=cells[which,branch]
            i=ids[which]
            h=axis[which]
            enter=center+r*(q[:,3:4]*h-q[:,4:5]*sun)
            leave=center+r*(q[:,5:6]*h-q[:,6:7]*sun)
            v=leave-points[i]
            length=np.linalg.norm(v,axis=1)
            v/=np.maximum(length[:,None],1.e-8)
            cosine=np.maximum(0,np.sum(normals[i]*v,axis=1))
            _,before=rays.ray(enter+.001*sun,sun)
            _,after=rays.ray(points[i],v,np.maximum(0,length-.001))
            ok=(before<0)&(after<0)&(length>.001)
            out[i[ok]]+=q[ok,:3]*cosine[ok,None]
    return out


def pack(grids):
    block=np.zeros((len(grids),1+2*SIDE*DEPTH,12),np.float32)
    for dst,(center,r,values) in zip(block,grids):
        dst[0,:4]=*center,r
        cols=12 if r<0 else 7
        dst[1:,:cols]=values.reshape(-1,cols)
    return block.reshape(-1,12)
