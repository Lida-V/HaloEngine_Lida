"""選んだ布と金具の面を骨の重みで動かし、親に対する速度と辺の伸縮を測る。"""
import numpy as np


class Probe:
    def __init__(self,stage,names,kind):
        self.kind=kind
        rig=stage.rig
        self.scale=stage.scale
        self.rig=rig
        parts=stage.base.parts
        if not names:
            role="metal" if kind=="gear" else "cloth"
            names=[k for k,p in parts.items() if p.W and any(m.role==role for m in p.mats)]
        vertices,rows,anchors=[],[],[]
        self.names=[]
        for name in names:
            part=parts.get(name)
            if part is None or not part.W or not len(part.T):
                raise ValueError(f"sound.{kind}_parts: 骨付きの部品 {name} がありません")
            self.names.append(name)
            ids=part.T[np.linspace(0,len(part.T)-1,min(len(part.T),64),dtype=int)].ravel()
            W=np.zeros((len(ids),len(rig.names)))
            for key,weight in part.W.items():
                W[:,rig.i[key]]=weight[ids]
            total=W.sum(axis=1)
            if np.any(total<1.e-8): raise ValueError(f"sound.{kind}_parts: {name} に重み0の点があります")
            W/=total[:,None]
            anchor=int(W.sum(axis=0).argmax())
            if kind=="gear" and np.count_nonzero(W.sum(axis=0))==1 and rig.p[anchor]>=0:
                anchor=rig.p[anchor]
            anchors.extend([anchor]*len(ids))
            vertices.append(part.V[ids])
            rows.append(W)
        if self.names:
            self.anchor=np.asarray(anchors)
            W=np.vstack(rows)
            self.v,self.b=np.nonzero(W)
            self.weights=W[self.v,self.b,None]
            self.offset=np.vstack(vertices)[self.v]-rig.H[self.b]
        self.reset()

    def reset(self):
        self.prev=None
        self.last=-1.
        self.vel=None

    def sample(self,D,P):
        y=(D[self.b]@self.offset[:,:,None])[:,:,0]+P[self.b]
        x=np.zeros((len(self.anchor),3))
        np.add.at(x,self.v,y*self.weights)
        relative=((x-P[self.anchor])[:,None,:]@D[self.anchor])[:,0]*self.scale
        tri=relative.reshape(-1,3,3)
        edge=np.linalg.norm(tri-np.roll(tri,1,axis=1),axis=2)
        return x,relative,edge

    def tick(self,t,D,P,root,level):
        if not self.names or not level: return
        x,rel,edges=self.sample(D,P)
        old=self.prev
        self.prev=t,rel,edges
        if old is None or old[0]>=t: return
        dt=t-old[0]
        v=(rel-old[1])/dt
        accel=0. if self.vel is None else np.sqrt(np.mean((v-self.vel)**2))/dt
        self.vel=v
        speed=float(np.sqrt(np.mean(v*v)))
        strain=float(np.sqrt(np.mean(((edges-old[2])/np.maximum(old[2],.002))**2))/dt)
        if self.kind=="gear":
            if t-self.last<.145 or accel<1.3: return
            strength=min(.65,float(accel)*.026)
        else:
            if t-self.last<.075 or speed+.04*strain<.025: return
            strength=min(.75,speed*.92+strain*.028)
        self.last=t
        point=np.average(x,axis=0,weights=np.sum(v*v,axis=1)+1e-12)
        return dict(t=t,kind=self.kind,pos=(root[:3,:3]@point+root[:3,3]).tolist(),
                    gain=level*strength,speed=speed,strain_rate=strain,accel=float(accel))


class Wardrobe:
    def __init__(self,st,cfg):
        self.probes=[]
        if cfg["actor"] and cfg["contacts"]:
            from .rubbing import Contact
            self.probes=[(Contact(st,c),c["gain"]) for c in cfg["contacts"]]
            return
        if cfg["actor"] and cfg["cloth_motion"]:
            self.probes.append((Probe(st,cfg["cloth_parts"],"cloth"),cfg["cloth_motion"]))
            if cfg["gear"]:
                self.probes.append((Probe(st,cfg["gear_parts"],"gear"),cfg["gear"]))
            if not self.probes[0][0].names: raise ValueError("sound.cloth_parts: 布に対応する骨付き部品を指定してください")
            if cfg["gear"] and not self.probes[1][0].names: raise ValueError("sound.gear_parts: 装備に対応する骨付き部品を指定してください")

    def tick(self,t,D,P,root):
        for probe,level in self.probes:
            e=probe.tick(t,D,P,root,level)
            if e: yield e

    def events(self,plan):
        for cam in plan.cams:
            for probe,_ in self.probes: probe.reset()
            for i in range(cam.start,cam.start+cam.n):
                yield from self.tick(i/plan.fps,plan.D[:,i],plan.P[:,i],plan.root[i])
