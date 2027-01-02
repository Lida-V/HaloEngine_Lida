# Copyright (c) 2027 Lida
"""成人の胸郭前面。左右一対のばねと中央面の非貫通拘束で寄せ量を解く。"""
import numpy as np
from .elastic import transition,HZ
from ..core.geom import Tree,normals


def ramp(x):
    u = np.clip(x,0.,1.)
    return u*u*(3.-2.*u)


class Press:
    def __init__(self,strength,release):
        self.strength,self.release = strength,release
        self.reset()

    def reset(self):
        self.x = self.v = self.time = 0.

    def advance(self,t):
        if t<self.time: self.reset()
        omega = 2*np.pi*4.6
        while self.time<t-1.e-12:
            stop = min(t,self.time+1/HZ)
            on = self.release<0 or self.time<self.release
            if on and self.release>=0: stop = min(stop,self.release)
            a,b,c,d,e,f = transition(omega,.83,stop-self.time)
            force = self.strength*omega**2 if on else 0.
            self.x,self.v = a*self.x+b*self.v+c*force,d*self.x+e*self.v+f*force
            self.time = stop
        return np.clip(self.x,0.,1.)


def envelope(v,scale):
    # UpperChest を原点とした前・横・上。首やみぞおちへ滑らかに減衰。
    x,y,z = (v/scale).T
    return (ramp((x-.060)/.032)*ramp((.105-abs(y))/.061)*
            ramp((z+.047)/.044)*ramp((.078-z)/.044))


def compress(x,weight,strength,scale):
    """中央面で対称に片側拘束。水膜・数値誤差のため厚みを少し残す。"""
    dy = .010*scale*strength*weight
    q = x.copy()
    y = x[:,1]
    free = abs(y)-dy
    limit = .018*abs(y)
    reaction = np.maximum(0.,limit-free)
    q[:,1] = np.sign(y)*np.maximum(limit,free)
    return q,reaction


def sections(x,tri,scale):
    """溝底より4.5 mm前の左右面の幅。欠けた断面を接触と扱わない。"""
    z = np.linspace(-.001,.040,19)*scale
    tree = Tree(x,tri)
    o = np.column_stack([z*0+.23*scale,0*z,z])
    depth,face = tree.ray(o,[-1.,0.,0.])
    o[:,0] -= np.where(face>=0,depth,0.)-.0045*scale
    l,i = tree.ray(o,[0.,-1.,0.],maxd=.040*scale)
    r,j = tree.ray(o,[0.,1.,0.],maxd=.040*scale)
    good = (face>=0)&(i>=0)&(j>=0)
    return np.where(good,l+r,np.inf),face,good


class Patch:
    """把持した部分だけを胸郭座標へ移す。スキニングと補正を元に戻せる形で更新。"""
    def __init__(self,s,part,tri,press,release,shadow):
        self.servo = Press(press,release)
        self.shadow = shadow
        self.joint = s.rig.i["UpperChest"]
        self.anchor = s.rig.H[self.joint]
        self.scale = s.base.height/1.644
        self.part = part
        self.targets = []
        v = part.V-self.anchor
        region = (v[:,0]>.045*self.scale)&(abs(v[:,1])<.125*self.scale)&(abs(v[:,2])<.096*self.scale)
        self.faces = np.flatnonzero(region[tri].all(1))
        self.ids,self.tri = np.unique(tri[self.faces],return_inverse=True)
        self.tri = self.tri.reshape(-1,3)
        self.valid = False
        if not len(self.tri): return
        x = v[self.ids]
        _,_,good = sections(x,self.tri,self.scale)
        self.valid = good.sum()>=4
        if not self.valid: return
        self.targets.append((part,self.ids,envelope(x,self.scale)))
        if press:
            for p in s.base.parts.values():
                if p is part or not p.W or p.name not in s.R.mesh: continue
                if not any(m.role in ("cloth","metal") for m in p.mats): continue
                w = envelope(p.V-self.anchor,self.scale)
                ids = np.flatnonzero(w>0.)
                if len(ids): self.targets.append((p,ids,w[ids]))

    def update(self,s,t,style,restore,emit):
        from ..sweat.contact import pose,local_shift
        from ..shade.cleft import apply,occlusion
        M = s.R._shade_pose
        matrix = M[self.joint].astype(float)
        axes = matrix[:,:3]
        to_local = np.linalg.inv(axes.T)
        level = self.servo.advance(t)
        self.level = level
        for part,ids,w in self.targets:
            if part is not self.part and not level: continue
            a = s.R.mesh[part.name][1]
            v,A = pose(a,M,ids)
            x = (v-matrix[:,3])@to_local-self.anchor
            y,force = compress(x,w,level,self.scale)
            b = a.copy()
            if level:
                b["p"][ids] += local_shift(A,(y-x)@axes.T)
                # 保持していた作画法線の成分を残して、形の変化分だけ直す。
                delta = normals(b["p"].astype(float),part.T)-normals(a["p"].astype(float),part.T)
                b["n"] += delta
                b["sn"] += delta
            if part is self.part:
                self.reaction = force.max()*s.scale
                self.local = y
                self.gap,faces,good = sections(y,self.tri,self.scale)
                self.gap *= s.scale
                self.valid_rows = good
                self.bottom = self.faces[np.maximum(0,faces)]
                self.dark = 0.
                if emit and self.shadow:
                    near = ramp((.056*self.scale-abs(y[:,1]))/(.033*self.scale))*w
                    use = np.flatnonzero(near>0)
                    ao = occlusion(y,self.tri,use,self.scale)
                    darkness = ao*near[use]*self.shadow
                    self.dark = float(darkness.max(initial=0))
                    k = ids[use]
                    b["c"][k,:3] = apply(a["c"][k,:3],darkness,style)
            restore.append((part,a))
            s.R.replace(part,b)
