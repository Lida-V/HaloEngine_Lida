"""骨で変形した二つの部品の接触。最近点と同じ面上の物質点を前コマへ戻す。"""
import numpy as np
from ..core.geom import Tree


class Skin:
    def __init__(self,stage,name,source):
        p=stage.base.parts.get(name)
        if not p or not p.W or not len(p.T):
            raise ValueError(f"sound.contacts: 骨付きの面が必要です {name}")
        self.faces=p.T
        ids=np.arange(len(p.V))
        if source: ids=np.unique(p.T[np.linspace(0,len(p.T)-1,min(256,len(p.T)),dtype=int)])
        self.n=len(ids)
        keys=list(p.W)
        weights=np.stack([p.W[k][ids] for k in keys],axis=1)
        total=weights.sum(axis=1)
        if min(total)<1e-8: raise ValueError(f"sound.contacts: 重みがありません {name}")
        i,j=np.nonzero(weights)
        self.row=i
        self.bone=np.array([stage.rig.i[k] for k in keys])[j]
        self.w=(weights[i,j]/total[i])[:,None]
        self.offset=p.V[ids[i]]-stage.rig.H[self.bone]

    def pose(self,D,P):
        v=(D[self.bone]@self.offset[:,:,None])[:,:,0]+P[self.bone]
        x=np.zeros((self.n,3))
        np.add.at(x,self.row,v*self.w)
        return x


def dot(a,b):
    return np.einsum("ij,ij->i",a,b)


class Contact:
    def __init__(self,stage,design):
        self.a=Skin(stage,design["a"],True)
        self.b=Skin(stage,design["b"],False)
        self.design=design
        self.scale=stage.scale
        self.reset()

    def reset(self):
        self.prev=None
        self.last=-1.

    def tick(self,t,D,P,root,level):
        x,y=self.a.pose(D,P),self.b.pose(D,P)
        old=self.prev
        self.prev=t,x,y
        if old is None or t<=old[0] or t-self.last<.055: return
        dt=t-old[0]
        cfg=self.design
        gap=cfg["gap"]/self.scale
        tree=Tree(y,self.b.faces)
        p,j=tree.near(x)
        dist=np.linalg.norm(x-p,axis=1)
        mask=(j>=0)&(dist<gap)
        if not mask.any(): return
        faces=self.b.faces[j[mask]]
        a,b,c=y[faces].transpose(1,0,2)
        u,v,r=b-a,c-a,p[mask]-a
        normal=np.cross(u,v)
        square=dot(normal,normal)
        den=np.maximum(square,1e-30)
        h=dot(np.cross(r,v),normal)/den
        k=dot(np.cross(u,r),normal)/den
        normal/=np.sqrt(den)[:,None]
        A,B,C=old[2][faces].transpose(1,0,2)
        before=old[1][mask]-(A+(B-A)*h[:,None]+(C-A)*k[:,None])
        prev_normal=np.cross(B-A,C-A)
        prev_normal/=np.maximum(1.e-15,np.linalg.norm(prev_normal,axis=1,keepdims=True))
        delta=x[mask]-p[mask]
        slip=delta-normal*dot(delta,normal)[:,None]-before+prev_normal*dot(before,prev_normal)[:,None]
        speed=np.linalg.norm(slip,axis=1)*self.scale/dt
        pressure=1-dist[mask]/gap
        if cfg["kind"]=="gear":
            # 進入の瞬間だけ。以前から触れている装備は鳴らさない。
            previous=np.abs(dot(before,prev_normal))
            speed=np.where(previous>=gap,(previous-dist[mask])*self.scale/dt,0.)
        power=np.where(square>1e-24,pressure*speed*cfg["friction"],0.)
        if power.max()<.002: return
        self.last=t
        point=np.average(p[mask],axis=0,weights=power)
        return dict(t=t,kind=cfg["kind"],pair=[cfg["a"],cfg["b"]],
                    pos=(root[:3,:3]@point+root[:3,3]).tolist(),
                    gain=float(level*min(.85,2.5*np.sqrt(np.mean(power**2)))),
                    speed=float(np.average(speed,weights=power)),strain_rate=0.,
                    gap_m=float(dist[mask].min()*self.scale),contacts=int((power>0).sum()))
