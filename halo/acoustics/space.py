"""壁の透過・回折と初期反射、残響を分ける。"""
import numpy as np
from scipy.signal import lfilter, fftconvolve
from ..sound import SR
from . import paths
from .tracking import ears,sphere


def crosses(start,end,wall):
    low,high=0.,1.
    for x,y,a,b in zip(start,end,wall["min"],wall["max"]):
        if abs(y-x)<1e-10:
            if not a<=x<=b: return False
        else:
            p,q=(a-x)/(y-x),(b-x)/(y-x)
            low,high=max(low,min(p,q)),min(high,max(p,q))
            if low>=high: return False
    return True


class Space:
    def __init__(self,cfg,world=None):
        self.s=cfg["space"]
        self.walls=cfg["barriers"]
        self.tree=None
        self.moving=[]
        self.facets=None
        self.measured=self.s["hrtf"]=="kemar"
        if self.measured:
            from .kemar import measurements
            measurements()
        if self.s["head_radius"]: sphere(self.s["head_radius"])
        if self.s["geometry"] and world is not None:
            from ..core.geom import Tree
            from ..world.contacts import CameraMeshes
            split=CameraMeshes(world)
            verts,faces,n=[],[],0
            for p in world.parts:
                if p.name.startswith(("world.grass","world.lawn","world.petals","world.flowers")): continue
                use=np.array([m.role not in ("water","flat") and m.alpha>=.8 and m.name not in
                              ("blade","leaf","puff","petal","glow","foam") for m in p.mats],bool)
                if not use.any(): continue
                fixed=split.split(p,p.T[use[p.mat]])
                if not len(fixed): continue
                faces.append(fixed+n)
                verts.append(p.V)
                n+=len(p.V)
            if faces: self.tree=Tree(np.concatenate(verts),np.concatenate(faces))
            if self.tree is not None and self.s.get("surfaces"):
                from .rooms import surfaces
                self.facets=surfaces(self.tree)
            objects={o["key"]:o for o in getattr(world,"tracked",())}
            self.moving=[(objects[key],tree) for key,tree in split.trees]
        if self.s["wet"]:
            rt=self.s["decay"]
            t=np.arange(round(rt*SR))/SR
            noise=np.random.default_rng(cfg["seed"]).normal(size=(len(t),2))
            ir=noise*np.exp(-6.91*t[:,None]/rt)
            ir[t<.024]=0.
            ir/=np.maximum(1.e-8,np.linalg.norm(ir,axis=0))
            for channel in range(2):
                for multiple in (() if self.s["paths"] else (1.,1.8,2.5)):
                    i=round((multiple+.17*channel)*self.s["room"]*SR/343)
                    if i<len(ir): ir[i,channel]+=.65/multiple
            self.ir=ir.astype(np.float32)

    def factors(self,e,listener):
        eye,right,velocity=listener[:3]
        src=np.asarray(e.get("pos",[0.,0.,0.]))
        diff=src-eye
        d=float(np.linalg.norm(diff))
        u=diff/max(1.e-9,d)
        pan=np.clip(u@right,-1.,1.)
        gain=min(1.,self.s["ref"]/max(.001,d))
        ratio=(343+np.clip(velocity@u,-150,150))/(343+np.clip(u@e.get("velocity",[0.,0.,0.]),-150,150))
        ratio=float(np.clip(1.+(ratio-1.)*self.s["doppler"],.5,2.))
        tr=1.
        if self.s.get("zones"):
            from .rooms import transmission
            tr=transmission(self.s,eye,src,e.get("t",0))
        for wall in self.walls:
            if crosses(eye,src,paths.at(wall,e.get("t",0))): tr*=wall["transmission"]
        if paths.blocks(self,eye,src,e.get("t",0)):
            tr*=self.s["transmission"]
        if "range" in e or "directivity" in e:
            from .production import directed
            gain*=directed(e,diff)
        return gain*np.sqrt([.5-.5*pan,.5+.5*pan]),ratio,tr

    def impulse(self,e,listener,gains,tr):
        radius=self.s["head_radius"]
        eye,right=listener[:2]
        source=np.asarray(e.get("pos",[0,0,0]))-eye
        d=np.linalg.norm(source)
        def pair(g,diff):
            if self.measured:
                from .kemar import response
                return response(diff,listener)*np.linalg.norm(g)
            if not radius: return g[None,:]
            pan=(g[1]**2-g[0]**2)/max(1e-12,g@g)
            return ears(radius,pan)*np.linalg.norm(g)
        impulse=pair(gains,source)
        if tr<1:
            a=.08+.45*tr
            filt=a*(1-a)**np.arange(96)*tr
            impulse=np.column_stack([np.convolve(filt,c) for c in impulse.T])
        if self.s["paths"]:
            for p,length,gain,kernel,offset in paths.echoes(self,e,listener):
                if self.s.get("zones"):
                    from .rooms import transmission
                    gain*=transmission(self.s,eye,source+eye,e.get("t",0))
                diff=p-eye
                pan=float(np.clip(diff@right/max(1.e-9,np.linalg.norm(diff)),-1,1))
                gains=np.sqrt([.5-.5*pan,.5+.5*pan])*min(1.,self.s["ref"]/max(.001,length))*gain
                if "range" in e or "directivity" in e:
                    from .production import directed
                    gains*=directed(e,source)
                echo=np.column_stack([np.convolve(kernel,c) for c in pair(gains,diff).T])
                i=round(max(0,length-d)*SR/343)-offset
                if i<0:
                    echo=echo[-i:]
                    i=0
                if i+len(echo)>len(impulse): impulse=np.pad(impulse,((0,i+len(echo)-len(impulse)),(0,0)))
                impulse[i:i+len(echo)]+=echo
        return impulse.astype(np.float32)

    def direct(self,x,e,listener):
        gains,r,tr=self.factors(e,listener)
        if abs(r-1)>1.e-6:
            x=np.interp(np.arange(0,len(x),r),np.arange(len(x)),x)
        if self.s["paths"] or self.s["head_radius"] or self.measured:
            return fftconvolve(x[:,None],self.impulse(e,listener,gains,tr),axes=0).astype(np.float32)
        if tr<1:
            a=.08+.45*tr
            x=lfilter([a],[1,a-1],x)*tr
        return np.asarray(x[:,None]*gains,np.float32)

    def room(self,x,tail=False):
        if not self.s["wet"] or not np.any(x): return x
        y=fftconvolve(x.mean(1,keepdims=True),self.ir,axes=0)*self.s["wet"]
        y[:len(x)]+=x
        return y if tail else y[:len(x)]
