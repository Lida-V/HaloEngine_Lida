# Copyright (c) 2026 Lida
"""浅水の崩れる前縁から水塊を切り離す。空中は世界座標の自由落下、再着水で水量を戻す。"""
from dataclasses import dataclass, field
import ctypes as ct
import numpy as np
from scipy.special import erf
from .fluid import G

LIMIT = 8192


def _boundary(tri,n):
    """1枚だけで使う辺を、三角形の並びのまま返す。"""
    a=tri.ravel()
    b=tri[:,[1,2,0]].ravel()
    keys=np.minimum(a,b)*n+np.maximum(a,b)
    _,idx,count=np.unique(keys,return_index=True,return_counts=True)
    return idx[count==1]


def _round_rim(p,tri):
    # 開放辺を1対2に割る。古い点の両隣に1/8ずつ寄せ、折れ線の角を丸める。
    # 端で2つの膜が点接触するときはその点を固定し、空いている場所には膜を張らない。
    for _ in range(2):
        edges=_boundary(tri,len(p))
        if not len(edges) or len(tri)+len(edges)>10922: break
        a=tri.ravel()[edges]
        b=tri[:,[1,2,0]].ravel()[edges]
        end=np.r_[a,b]
        neighbor=np.r_[b,a]
        regular=np.bincount(end,minlength=len(p))==2
        mid=(p[a]+p[b])*.5
        for j in range(3):
            total=np.bincount(end,weights=p[neighbor,j],minlength=len(p))
            p[regular,j]=.75*p[regular,j]+.125*total[regular]
        marks=np.full(tri.shape,-1,np.int64)
        marks.ravel()[edges]=len(p)+np.arange(len(edges))
        p=np.vstack((p,mid))
        split=marks>=0
        count=split.sum(1)
        # 1辺のときはAB、2辺のときはABとBCが分割されるように回す。
        off=np.where(count==2,(np.argmin(split,axis=1)+1)%3,np.argmax(split,axis=1))
        order=(off[:,None]+np.arange(3))%3
        v=np.take_along_axis(tri,order,axis=1)
        m=np.take_along_axis(marks,order,axis=1)
        a,b,c=v.T
        u,w,x=m.T
        tri=np.vstack((v[count==0],np.c_[a,u,c][(count==1)|(count==2)],
                       np.c_[u,b,c][count==1],np.c_[u,b,w][count>=2],np.c_[u,w,c][count==2],
                       np.c_[a,u,x][count==3],np.c_[x,w,c][count==3],np.c_[u,w,x][count==3]))
    rim=np.zeros(len(p))
    rim[tri.ravel()[_boundary(tri,len(p))]]=1
    return p,tri,rim


@dataclass
class Crest:
    # xyz、体積 m³、速度 xyz、泡の強さ
    parcels: np.ndarray = field(default_factory=lambda: np.empty((0,8)))
    sources: np.ndarray = field(default_factory=lambda: np.empty(0,np.int64))
    # xyz、半径、残り時間
    bubbles: np.ndarray = field(default_factory=lambda: np.empty((0,5)))
    emitted: float = 0.
    landed: float = 0.

    def sheet(self,dx,covered):
        """両方式で同じ接続・平滑化を使う。旧DLLでは配列版に戻る。"""
        if len(self.parcels)<4: return np.empty((0,8),np.float32)
        from ..core.geom import dll
        native=getattr(dll(),"hr_crest_sheet",None)
        if native is None: return self._sheet_numpy(dx,covered)
        if native.argtypes is None:
            native.argtypes=[ct.c_int,ct.c_double]+[ct.c_void_p]*4+[ct.c_int]
            native.restype=ct.c_int
        n=len(self.parcels)
        if (self.parcels.shape!=(n,8) or self.sources.shape!=(n,) or covered.shape!=(n,)
                or covered.dtype!=np.bool_ or not covered.flags.c_contiguous or not covered.flags.writeable):
            raise ValueError("砕波の粒と発生番号が一致しません")
        p=np.ascontiguousarray(self.parcels,np.float64)
        keys=np.ascontiguousarray(self.sources,np.int64)
        out=np.empty((32766,8),np.float32)
        count=native(n,dx,p.ctypes.data,keys.ctypes.data,covered.ctypes.data,out.ctypes.data,len(out))
        if count<0: raise RuntimeError("水膜の三角形を作成できません")
        return out[:count].copy()

    def _sheet_numpy(self,dx,covered):
        """波頭の進行に直交する隣と、1刻み前の水塊を結ぶ。離れすぎた場所では膜を切る。"""
        idx=np.flatnonzero(self.sources>=0)
        if len(idx)<4: return np.empty((0,8),np.float32)
        # 同じ列・時刻に複数の発生点があれば、最大の水塊を採用。
        seq=idx[np.lexsort((-self.parcels[idx,3], self.sources[idx]))]
        key,i=np.unique(self.sources[seq],return_index=True)
        p=self.parcels[seq[i]]
        need=key[:,None]+[0,1,1025,1024]
        loc=np.minimum(np.searchsorted(key,need),len(key)-1)
        cells=loc[np.all(key[loc]==need,axis=1)]
        if not len(cells): return np.empty((0,8),np.float32)
        # 格子をまたいで飛んだ水や、隣り合わない二筋の波をつながない。
        corners=p[cells,:3]
        cells=cells[(np.linalg.norm(corners-np.roll(corners,1,axis=1),axis=2)<dx*3.4).all(1)]
        tri=cells[:,[[0,1,2],[2,3,0]]].reshape(-1,3)[:10922]
        # 時刻ごとの段差だけをならす。運動と水量を持つ元の粒は動かさない。
        ids=tri.ravel()
        degree=np.bincount(ids,minlength=len(p))
        on=degree>0
        for _ in range(2):
            centroids=p[tri,:3].mean(axis=1)
            for k in range(3):
                total=np.bincount(ids,weights=np.repeat(centroids[:,k],3),minlength=len(p))
                p[on,k]=.3*p[on,k]+.7*total[on]/degree[on]
        covered[seq[i[tri.ravel()]]]=True
        p,tri,rim=_round_rim(p,tri)
        a,b,d=p[tri,:3].transpose(1,0,2)
        normal=np.cross(b-a,d-a)
        keep=np.linalg.norm(normal,axis=1)>1e-9
        normal,tri=normal[keep],tri[keep]
        # 面の向きをそろえて隣の法線を平均。裏へ回った部分は両面を描く。
        v=p[tri[:,0],4:7]
        horizontal=np.hypot(v[:,0],v[:,1])
        flip=normal[:,2]*horizontal-(normal[:,:2]*v[:,:2]).sum(1)*v[:,2]/np.maximum(.01,horizontal)
        normal[flip<0]*=-1
        normals=np.zeros_like(p[:,:3])
        for j in range(3): np.add.at(normals,tri[:,j],normal)
        ln=np.linalg.norm(normals,axis=1)
        normals[ln<1e-12]=[0,0,1]
        normals/=np.maximum(np.linalg.norm(normals,axis=1),1e-12)[:,None]
        verts=np.zeros((len(p),8),np.float32)
        verts[:,:3]=p[:,:3]
        verts[:,3]=.08+.36*np.clip(-p[:,6],0,1)+.18*rim
        verts[:,4:7]=normals
        verts[:,7]=rim
        return verts[tri.ravel()]

    def aeration(self,sim):
        """着水して流れに乗る泡の投影面積。4点に配り、セル境界をまたいでも連続にする。"""
        from scipy.ndimage import gaussian_filter
        b=self.bubbles
        n=sim.n
        if not len(b): return np.zeros((n,n),np.float32)
        xy=(b[:,:2]-sim.bounds[:2])/sim.dx-.5
        ij=np.floor(xy).astype(np.intp)
        u,v=(xy-ij).T
        x,y=ij.T
        area=np.pi*(b[:,3]/sim.dx)**2*np.minimum(1.,b[:,4]*4)
        density=np.zeros(n*n)
        for i,wx in ((x,1-u),(x+1,u)):
            for j,wy in ((y,1-v),(y+1,v)):
                k=j.clip(0,n-1)*n+i.clip(0,n-1)
                density+=np.bincount(k,area*wx*wy,minlength=n*n)
        film=gaussian_filter(density.reshape(n,n),.83,truncate=3)
        return -np.expm1(-1.55*film)

    def geometry(self,dx):
        # 膜を張れた水塊は粒として重ね描きしない。
        covered=np.zeros(len(self.parcels),bool)
        sheet=self.sheet(dx,covered)
        p=self.parcels[~covered]
        p[:,3]=np.cbrt(p[:,3]*(.75/np.pi))
        # 着水後は水面上の泡の被覆率で描き、扁平な粒を重ねない。
        return np.ascontiguousarray(p,np.float32),sheet


def _random(sim,keys,lanes):
    """GPUと同じ32ビットのカウンタ。配列を詰める順序が変わってもセルごとの値は同じ。"""
    start=(sim.seed+sim.flow.tick*0x9e3779b9)&0xffffffff
    state=np.uint32(start)+(np.asarray(keys,dtype=np.uint32)<<5)+lanes
    state=state*747796405+2891336453
    word=((state>>((state>>28)+4))^state)*277803737
    return ((word>>22)^word)*(1./4294967296.)


_LANES=np.arange(17,dtype=np.uint32)[:,None]


def advance(sim,dt,steps=1):
    s=sim.flow
    if s.foam is None:
        s.foam=Crest()
    if sim.gpu:
        from .crest_compute import compute
        return compute(sim,dt,steps)
    c=s.foam
    dx=sim.dx
    area=dx*dx
    origin=np.array(sim.bounds[:2])
    def indices(p):
        x,y=np.clip(((p[:,:2]-origin)/dx).astype(int),0,sim.n-1).T
        return y,x

    # 泡は着水済みの水の目印。浅水の速度で運び、寿命とともに消す。
    b=c.bubbles
    p=c.parcels
    if len(b):
        y,x=indices(b)
        r=.5*dt/np.maximum(s.h[y,x],.003)
        b[:,0]+=(s.qx[y,x]+s.qx[y,x+1])*r
        b[:,1]+=(s.qy[y,x]+s.qy[y+1,x])*r
        b[:,:2]=np.clip(b[:,:2],origin,origin+sim.bounds[2]-1e-7)
        y,x=indices(b)
        b[:,2]=s.surface[y,x]+s.h[y,x]+.001
        b[:,4]-=dt
        c.bubbles=b[(b[:,4]>0)&(s.h[y,x]>.0005)]

    if len(p):
        p[:,:3]+=p[:,4:7]*dt
        p[:,2]-=.5*G*dt**2
        p[:,6]-=G*dt
        # 外周は浅水と同じく閉境界。
        for a in (0,1):
            left,right=origin[a],origin[a]+sim.bounds[2]
            out=(p[:,a]<left)|(p[:,a]>=right)
            p[out,4+a]*=-.35
            p[:,a]=np.clip(p[:,a],left,right-1e-7)
        y,x=indices(p)
        z=s.surface[y,x]+s.h[y,x]
        hit=p[:,2]<=z
    if len(p) and hit.any():
        q=p[hit]
        np.add.at(s.h,(y[hit],x[hit]),q[:,3]/area)
        c.landed+=float(q[:,3].sum())
        radius=np.minimum(dx*.52,.60*np.cbrt(q[:,3]))
        b=np.c_[q[:,:2],z[hit]+.001,radius,.16+.52*_random(sim,np.flatnonzero(hit),17)]
        c.bubbles=np.vstack((c.bubbles,b))[-LIMIT//2:]
        if getattr(sim,"audio",None) is not None:
            sim.audio.crest(s.tick*dt,b,q[:,6],s.h[y[hit],x[hit]],q[:,3])
        c.parcels=p[~hit]
        c.sources=c.sources[~hit]

    # 斜面を下る流速と局所波速を比較。静水、登り、乾いた縁では発生しない。
    h=s.h
    cap=(LIMIT-len(c.parcels))//3
    if not cap: return
    gy,gx=np.gradient(s.surface+h,dx)
    slope=np.hypot(gx,gy)
    ux=(s.qx[:,1:]+s.qx[:,:-1])*.5
    uy=(s.qy[1:]+s.qy[:-1])*.5
    speed=-(gx*ux+gy*uy)/np.maximum(.00001,slope*h)
    wave=np.sqrt(G*h)
    energy=(speed-.42*wave)*np.minimum(slope,2.)
    y,x=np.nonzero((energy>.055)&(slope>.18)&(h>.005))
    if not len(x): return
    if len(x)>cap:
        # 1オクターブを16帯に分け、同じ帯の候補はセル番号順に残す。
        band=(energy[y,x].astype(np.float32).view(np.uint32)>>19).clip(1961,2215)
        threshold=np.partition(band,len(x)-cap-1)[len(x)-cap-1]
        ids=np.concatenate((np.flatnonzero(band>threshold),np.flatnonzero(band==threshold)))[:cap]
        y,x=y[ids],x[ids]
    grad_x,grad_y=gx[y,x],gy[y,x]
    amount=h[y,x]*sim.breakers*np.minimum(.12,dt*energy[y,x]*4)
    scale=np.minimum(3.,.6*speed[y,x]+.85*wave[y,x])
    # セルごとの流出を制限。主流と2つの小粒に分けても元の量を保つ。
    z=s.surface[y,x]+h[y,x]
    h[y,x]-=amount
    c.emitted+=float(amount.sum()*area)
    n=len(x)
    jets=np.empty((3,n,8))
    a=np.arctan2(-grad_y,-grad_x)
    variation=np.array([.024,.36,.57])[:,None]
    r=_random(sim,y*sim.n+x,_LANES)
    angle=a+variation*(2*r[:3]-1)
    vel=scale*(1.+variation*(2*r[3:6]-1))
    jets[:,:,0]=sim.x[y,x]+dx*.84*(r[6:9]-.5)
    jets[:,:,1]=sim.y[y,x]+dx*.84*(r[9:12]-.5)
    # 主流の発生点は、波頭に沿ったうねりとセル内の小さな乱れを合わせる。
    # 格子の列から外しつつ、隣の主流と速度・高さのつながりを保つ。
    kx,ky=sim.x[y,x],sim.y[y,x]
    t=s.tick*dt
    phase=sim.seed%71
    eddy=np.sin(13*kx+9*ky-7*t+phase)*np.cos(4*kx-17*ky+5*t)
    cross=np.cos(9*kx-14*ky-6*t+phase)*np.sin(23*kx+6*ky-8*t)
    # 揺らぎの和は中央に偏る。合成した標準偏差を使い、累積確率でセル内に広げる。
    # 一様乱数の分散は幅²/12、直交する2つの正弦波の積は約1/4。
    spread=np.sqrt(2*((.39*.84)**2/12+.32**2/4))
    jets[0,:,0]=kx+.49*dx*erf((.39*(jets[0,:,0]-kx)/dx+.32*eddy)/spread)
    jets[0,:,1]=ky+.49*dx*erf((.39*(jets[0,:,1]-ky)/dx+.32*cross)/spread)
    jets[:,:,2]=z+.002
    # 同じ体積から大小の飛沫を作る。分配の残りを主流に残す。
    mist=.003+.125*r[15:17]**2
    mist[1]*=.43
    jets[1:,:,3]=amount*area*mist
    jets[0,:,3]=amount*area-jets[1:,:,3].sum(0)
    jets[:,:,4]=np.cos(angle)*vel
    jets[:,:,5]=np.sin(angle)*vel
    jets[:,:,6]=np.minimum(2.5,scale*(.57+variation*(r[12:15]*1.8-.2)))
    jets[0,:,6]*=1+.094*eddy+.055*cross
    jets[:,:,7]=np.array([.2,.72,.95])[:,None]
    # 主流だけを発生順に記憶。格子数は192までなので列番号は8ビットに収まる。
    across=np.abs(grad_x)>=np.abs(grad_y)
    direction=np.where(across,(grad_x>0).astype(int),2+(grad_y>0).astype(int))
    key=(s.tick*4+direction)*256+np.where(across,y,x)
    c.sources=np.concatenate((c.sources,key,np.full(n*2,-1,np.int64)))
    c.parcels=np.vstack((c.parcels,jets.reshape(-1,8)))
