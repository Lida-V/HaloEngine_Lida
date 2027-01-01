"""離散接触と高速反発を同じ物体対・同じ刻みで照合する。"""
import numpy as np
from ..physics import RigidWorld, quat_to_mat


def point_speed(b,p):
    return b.vel + np.cross(b.ang_vel, p-b.pos)


def span(b):
    if b.shape.kind=="box": return float(2*max(b.shape.half_extents))
    return 2*float(getattr(b.shape,"radius",.1))


class Capture:
    def __init__(self,cfg,world=None):
        self.cfg=cfg
        self.world=world if world is not None else RigidWorld.from_spec(cfg["rigid"])
        self.world.contact_listener=self
        # 静止中も重力の1〜2刻み分の速度が検出される。
        self.gravity_step=self.world.dt*float(np.linalg.norm(self.world.gravity))
        self.min_hit=max(.12,2.5*self.gravity_step)
        self.events=[]
        self.last={}
        self.previous=set()

    def begin(self,w,contacts):
        self.hits={}
        self.pose={b.name:(b.pos.copy(),quat_to_mat(b.rot)) for b in w.bodies}
        self.speeds=[]
        for c in contacts:
            a,b=w.bodies[c.a_idx],w.bodies[c.b_idx]
            v=point_speed(a,c.point)-point_speed(b,c.point)
            vn=float(v@c.normal)
            slip=float(np.linalg.norm(v-vn*c.normal))
            roll=max(float(np.linalg.norm(np.cross(k.ang_vel,c.point-k.pos))) for k in (a,b))
            self.speeds.append((vn,slip,roll))

    def bounce(self,t,a,b,pos,speed,j,normal=None,velocity=None):
        # 高速判定は飛行中の衝突。同じ対でも異なる到達時刻は残す。
        if j<=1.e-6 or speed<.015: return
        key=(*sorted((a.name,b.name)),round(t,9))
        if key not in self.hits or self.hits[key][0]<j:
            if velocity is None: velocity=(b if a.is_static else a).vel
            self.hits[key]=(j,t,a,b,pos.copy(),speed,normal,velocity.copy())

    def emit(self,t,a,b,pos,kind,gain,**data):
        if a.is_static: a,b=b,a
        mats=self.cfg["assign"]
        self.events.append(dict(t=float(t),kind=kind,pos=pos.tolist(),velocity=data.pop("velocity",a.vel).tolist(),
                                pair=[a.name,b.name],material=mats.get(a.name,"metal"),
                                other=mats.get(b.name,"stone"),size=span(a),gain=float(gain),**data))

    def end(self,w,contacts):
        rubbing,patches={},{}
        touching=set()
        for c,(speed,slip,roll) in zip(contacts,self.speeds):
            a,b=w.bodies[c.a_idx],w.bodies[c.b_idx]
            key=tuple(sorted((a.name,b.name)))
            touching.add(key)
            if c.jn<=0: continue
            hit=speed>=self.min_hit or (key not in self.previous and speed>self.min_hit*.82)
            if self.cfg.get("weak_hits",False):
                # 初期状態で床と接していても、接触検出までに重力が2刻み加わる場合がある。
                scale=(0 if a.is_static else a.gravity_scale)-(0 if b.is_static else b.gravity_scale)
                drift=abs(float(w.gravity@c.normal)*scale)*w.dt
                hit=speed>max(.015 if key not in self.previous else .12,2.05*drift)
            if hit:
                patches.setdefault(key,[]).append((c,speed))
            power=(slip*np.hypot(c.jt1,c.jt2)+.035*roll*c.jn)/w.dt
            if power>.001 and (key not in rubbing or power>rubbing[key][0]):
                rubbing[key]=(power,a,b,c.point,"slide" if slip>.06 else "roll")
        for key,patch in patches.items():
            j=sum(c.jn for c,_ in patch)
            p=sum(c.jn*c.point for c,_ in patch)/j
            speed=sum(c.jn*v for c,v in patch)/j
            c=patch[0][0]
            a,b=w.bodies[c.a_idx],w.bodies[c.b_idx]
            self.bounce(w.time,a,b,p,speed,j,-c.normal)
        striking=set()
        for key,(j,t,a,b,p,speed,normal,velocity) in sorted(self.hits.items(),key=lambda item:item[0][2]):
            pair=key[:2]
            if abs(t-self.last.get(pair,-1))<1.e-8: continue
            striking.add(pair)
            primary=b if a.is_static else a
            secondary=a if a.is_static else b
            x,R=self.pose[primary.name]
            force=np.asarray(normal if normal is not None else [0,0,1])
            if a.is_static: force=-force
            local=(p-x)@R
            if primary.shape.kind=="sphere": local=-(force@R)*primary.shape.radius
            if primary.shape.kind=="box": local=np.clip(local,-primary.shape.half_extents,primary.shape.half_extents)
            y,Q=self.pose[secondary.name]
            other_local=(p-y)@Q
            if secondary.shape.kind=="sphere": other_local=(force@Q)*secondary.shape.radius
            if secondary.shape.kind=="box": other_local=np.clip(other_local,-secondary.shape.half_extents,secondary.shape.half_extents)
            self.emit(t,a,b,p,"hit",min(1.6,(j*speed/6)**.35),impulse=float(j),speed=float(speed),
                      other_local=other_local.tolist(),other_axis=(-force@Q).tolist(),
                      other_size=span(secondary) if secondary.shape.kind!="plane" else .35,
                      local=local.tolist(),axis=(force@R).tolist(),velocity=velocity)
            self.last[pair]=t
        self.previous=touching
        for key,(power,a,b,p,kind) in rubbing.items():
            if key in striking or w.time-self.last.get(key,-1)<.045: continue
            self.emit(w.time,a,b,p,kind,min(.65,.21*power**.35))
            self.last[key]=w.time

    def until(self,t):
        while self.world.time+1e-10<t: self.world.step()
        result=[e for e in self.events if e["t"]<=t+1e-10]
        self.events=[e for e in self.events if e["t"]>t+1e-10]
        return result
