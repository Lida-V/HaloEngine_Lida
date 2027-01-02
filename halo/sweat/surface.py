# Copyright (c) 2027 Lida
"""変形三角面上の代表滴。演出用の粒径・個数は生理計算の質量に加えない。"""
import numpy as np
from scipy.spatial import cKDTree
from .physics import Physics, water, slide, cap
from .filmflow import Film, area_of


def unit(v):
    return v / np.maximum(1e-12, np.linalg.norm(v, axis=-1, keepdims=True))


def dot(x, y):
    return (x*y).sum(-1)


def neighbors(tri):
    adj = np.full(tri.shape, -1, int)
    edge = {}
    for i, face in enumerate(tri):
        for k in range(3):
            a, b = face[k-2], face[k-1]
            key = min(a,b), max(a,b)
            if key in edge:
                j, l = edge[key]
                adj[i,k], adj[j,l] = j, i
            else:
                edge[key] = i, k
    return adj


def bary(p, tri):
    a, b, c = tri.transpose(1,0,2)
    x, y, z = b-a, c-a, p-a
    n = np.cross(x, y)
    d = np.maximum(1e-25, dot(n,n))
    u, v = dot(np.cross(z,y),n)/d, dot(np.cross(x,z),n)/d
    return np.stack((1-u-v,u,v),1)


def region(name):
    side = 3 if name.endswith(".R") else 0
    bone = name.split(".")[0]
    if bone in ("Head", "Neck", "Pelvis"):
        return {"Head":0, "Neck":1, "Pelvis":4}[bone]
    if bone in ("Shoulder", "UpperArm"): return 5+side
    if bone == "Forearm": return 6+side
    if bone.startswith(("Hand","Index","Middle","Ring","Little","Thumb")): return 7+side
    if bone in ("Thigh", "UpperLeg"): return 11+side
    if bone in ("Shin", "LowerLeg", "Leg"): return 12+side
    if bone.startswith(("Foot", "Toe")): return 13+side
    return 2


class Drops:
    def __init__(self, tri, face, region_ids, seed):
        self.tri, self.adj = tri, neighbors(tri)
        self.film = Film(tri,self.adj,region_ids)
        self.law = Physics()
        self.face = face.copy()
        self.original = face.copy()
        self.region = region_ids[face]
        self.weights = np.full((len(face), 3), 1/3)
        self.home = self.weights.copy()
        rng = np.random.default_rng(seed)
        self.size = .38 + 1.62*rng.random(len(face))**2
        self.delay = rng.uniform(.02,.85,len(face))
        self.mass = np.zeros(len(face))
        self.cool = np.zeros(len(face))
        self.free = np.zeros(len(face))
        self.velocity = np.zeros_like(self.weights)
        self.air = self.velocity.copy()
        self.prev = self.last = None
        self.pendant = self.ground = self.tears = None
        self.couple("legacy")
        self.count = dict(merged=0, detached=0, crossed=0)

    def couple(self,mode):
        if mode not in ("live","bake","legacy"): raise ValueError("濡れの計算方法を確認してください")
        self.mode = self.film.mode = mode
        self.interface = self.line = None
        self.oscillation = np.zeros_like(self.mass)
        self.ringing = np.zeros_like(self.mass)
        if mode!="legacy":
            from ..wetting.contact import Line
            self.line = Line(len(self.mass))

    def clear_interface(self,ids):
        if self.line is not None:
            self.line.clear(ids)
            self.ringing[ids] = self.oscillation[ids] = 0.

    def interface_stats(self):
        q = self.interface
        live = (self.mass>1.e-12)&(self.free<=0)
        if self.pendant: live[self.pendant.j] = False
        return dict(interface_count=int(live.sum()),
                    angle_gap_deg=float(np.max((q.front-q.back)[live],initial=0.)),
                    contact_stretch=float(np.max(q.stretch[live],initial=0.)),
                    oscillation_max=float(np.abs(self.oscillation).max()))

    def mask(self,hidden):
        # 演出で消した部位。別部位から移った膜や離脱済みの滴も、次の出現に持ち越さない。
        film = self.film
        if not np.any(hidden):
            film.hidden_faces = None
            return
        film.hidden_faces = hidden[film.regions]
        off = hidden[self.region]
        self.clear_interface(off)
        film.clear_hidden(self.mass[off].sum())
        self.mass[off],self.cool[off],self.free[off] = 0.,0.,0.
        self.face[off],self.weights[off] = self.original[off],self.home[off]

    def expire(self,idx):
        self.clear_interface(idx)
        self.film.lost += self.mass[idx].sum()
        self.mass[idx],self.cool[idx],self.free[idx] = 0.,.5,0.
        self.face[idx],self.weights[idx] = self.original[idx],self.home[idx]

    def advance(self, vertices, wet, dt, temperature=None, flow=1., *, collisions=False, acceleration=None):
        faces = vertices[self.tri]
        area = area_of(faces)
        props = water(np.full(17,34.) if temperature is None else temperature)
        tri = faces[self.face]
        p = np.einsum("ni,nij->nj", self.weights, tri)
        normal = unit(np.cross(tri[:,1]-tri[:,0], tri[:,2]-tri[:,0]))
        accel = np.zeros_like(p)
        if acceleration is not None or self.prev is not None:
            # 同じ面の同じ点の加速度。流下による動きは含めない。
            acc = acceleration if acceleration is not None else (vertices-2*self.last+self.prev)/dt**2
            accel = np.einsum("ni,nij->nj", self.weights, acc[self.tri[self.face]])
        gravity = np.array([0.,0.,-9.81])
        force = gravity-np.clip(accel,-30,30)
        level = wet[self.region]
        target = (2*np.pi/3)*1e-6*self.size**3 * np.clip((level-self.delay*.36)*1.7,0,1)
        if self.film.fractions is not None:
            region_area = np.bincount(self.film.regions,area,17)
            relative = self.film.fractions[self.original]*region_area[self.region]/area[self.original]
            target *= np.clip(relative,0,2)**.35
        self.cool = np.maximum(0,self.cool-dt)
        air = self.free > 0
        tip = self.pendant
        if tip: target[tip.j] = 0.
        if hasattr(tip,"sat"): target[tip.sat] = 0.
        if self.tears: target[self.tears.ids] = 0.
        self.film.supply(area,wet,self.mass,self.region,target,~air & (self.cool<=0),self.face)
        local = props[:,self.region]
        volume = self.mass/local[0]
        if self.line is None:
            tangent,speed,lift,r,_ = slide(volume,force,normal,local,self.law)
        else:
            from ..wetting.contact import evaluate
            from ..vfx.liquid import oscillate,radius as ball
            self.oscillation,self.ringing = oscillate(self.oscillation,self.ringing,
                ball(self.mass,local[0]),dt,*local[:3],damping=np.where(air,0.,30.))
            # 移動前の予測では履歴を進めない。流下・合流後に一度だけ確定。
            q = evaluate(volume,force,normal,local,self.law,0.,self.line,quality=self.mode)
            tangent,speed,r = q.tangent,q.speed.copy(),q.base

        if self.tears: self.tears.slip(self,volume,force,normal,local,speed,tangent,dt)
        speed *= flow
        speed[air] = 0
        if tip: speed[tip.j] = 0.
        self.stretch = np.clip(speed/.075,0,1)
        start = p.copy()
        aim = p + dt*speed[:,None]*unit(tangent)
        active = np.flatnonzero(speed>0)
        path = [(active,self.face[active])] if self.line is not None else None
        for hop in range(15):
            if not len(active): break
            w = bary(aim[active], faces[self.face[active]])
            self.weights[active] = np.maximum(w,0)/np.maximum(w,0).sum(1,keepdims=True)
            if hop==14: break
            outside = w.min(1) < -1e-6
            active = active[outside]
            nxt = self.adj[self.face[active], w[outside].argmin(1)]
            active = active[nxt>=0]
            self.face[active] = nxt[nxt>=0]
            if path is not None and len(active): path.append((active,self.face[active]))
            self.count["crossed"] += len(active)
        tri = faces[self.face]
        p = np.einsum("ni,nij->nj", self.weights, tri)
        normal = unit(np.cross(tri[:,1]-tri[:,0], tri[:,2]-tri[:,0]))
        distance = np.minimum(speed*dt,np.linalg.norm(p-start,axis=1))
        for i,j in sorted(cKDTree(p).query_pairs(2*r.max())):
            if tip and tip.j in (i,j): continue
            if (air[i] or air[j] or min(self.mass[i], self.mass[j]) <= 0
                    or normal[i]@normal[j] < .7 or np.linalg.norm(p[i]-p[j]) > r[i]+r[j]):
                continue
            if self.mass[j] > self.mass[i]: i,j = j,i
            if self.line is not None:
                # 等体積2滴なら変形は大きく、微小滴の吸収なら小さい。以降は共通の減衰振動。
                fraction = self.mass[j]/(self.mass[i]+self.mass[j])
                self.oscillation[i] = min(.26,self.oscillation[i]+.42*fraction)
                self.clear_interface([j])
                # 接着した合流点を重心から主滴の三角面へ戻す。運動量は接触摩擦で緩和。
                from ..vfx.liquid import merge
                v = unit(tangent[[i,j]])*speed[[i,j],None]
                self.mass[i],center,_ = merge(self.mass[i],p[i],v[0],self.mass[j],p[j],v[1])
                w = np.maximum(0.,bary(center[None],tri[i:i+1])[0])
                self.weights[i] = w/w.sum()
                p[i] = self.weights[i]@tri[i]
            else:
                self.mass[i] += self.mass[j]
            self.mass[j], self.cool[j] = 0., 1.6
            self.face[j], self.weights[j] = self.original[j], self.home[j]
            self.count["merged"] += 1
        # 滑った体積の一部を濡れ筋に戻す。
        trail = self.mass*(-np.expm1(-distance*3.5))
        self.mass -= trail
        if path is None:
            np.add.at(self.film.kg,self.face,trail)
        else:
            # 一刻みにいくつ面を越えても、通過した面へ濡れ筋を残す。
            ids = np.concatenate([idx for idx,_ in path])
            faces_seen = np.concatenate([face for _,face in path])
            counts = np.bincount(ids,minlength=len(trail))
            np.add.at(self.film.kg,faces_seen,trail[ids]/counts[ids])
        self.film.flow(vertices,faces,area,props,dt*flow)
        # 合流・移動した後の体積と面法線で離脱を判定する。
        if self.line is None:
            _,_,lift,_,_ = slide(self.mass/local[0],force,normal,local,self.law)
        else:
            attached = ~air
            if tip: attached[tip.j] = False
            self.interface = evaluate(self.mass/local[0]*attached,force,normal,local,self.law,
                                      dt,self.line,quality=self.mode)
            lift = self.interface.lift
            self.stretch = self.interface.stretch.copy()
        if self.tears: self.tears.detach(self,lift,normal)
        launch = (~air) & lift & (self.mass>0) & (flow>0)
        if tip:
            launch[tip.j] = False
        self.free[launch] = .38
        self.air[launch] = p[launch]
        self.velocity[launch] = .05*normal[launch]
        if self.last is not None:
            self.velocity[launch] += np.einsum("ni,nij->nj",self.weights[launch],
                (vertices-self.last)[self.tri[self.face[launch]]])/dt
        if self.tears:
            ids = self.tears.ids[launch[self.tears.ids]]
            self.air[ids] += normal[ids]*np.cbrt(.75*self.mass[ids,None]/(np.pi*local[0,ids,None]))
            p[ids] = self.air[ids]
        if tip and not air[tip.j]:
            tip.feed(self,p,normal,local,wet[0],dt,flow,launch)
        if self.line is not None:
            self.oscillation[launch] = .17
            self.ringing[launch] = 0.
        if self.ground:
            if self.ground.started: self.ground.tick(dt)
            self.ground.started = True
            vz = self.velocity[launch,2]
            h = np.maximum(0.,self.air[launch,2]-self.ground.z)
            self.free[launch] = np.maximum(.38,(vz+np.sqrt(vz**2+19.62*h))/9.81+dt)
        self.count["detached"] += int(launch.sum())
        self.origin = self.air[air].copy()
        self.inflight = np.flatnonzero(air)
        elapsed = np.minimum(dt,self.free[air,None])
        self.flight_dt = elapsed[:,0]
        self.air[air] += self.velocity[air]*elapsed + .5*gravity*elapsed**2
        self.velocity[air] += gravity*elapsed
        p[air] = self.air[air]
        self.free[air] -= dt
        if not collisions: self.expire(air & (self.free<=0))
        self.force,self.props = force,local
        self.rho = props[0,self.film.regions]
        self.film.sigma = props[2,self.film.regions]
        self.prev,self.last = self.last,vertices.copy()
        self.film.balance(self.mass)
        if self.line is None:
            radius,self.height = cap(self.mass/local[0],(self.law.advancing+self.law.receding)/2)
        else:
            radius,self.height = self.interface.base.copy(),self.interface.height.copy()
        flying = self.free>0
        if tip: flying[tip.j] = True
        radius[flying] = self.height[flying] = np.cbrt(3*self.mass[flying]/(4*np.pi*local[0,flying]))
        return p,normal,radius


def sample(part, seed, marks, tears=False):
    skin = np.array([m.role=="skin" and m.visible for m in part.mats])[part.mat]
    tri = part.T[skin]
    a,b,c = part.V[tri].transpose(1,0,2)
    cross = np.cross(b-a,c-a)
    area = np.linalg.norm(cross,axis=1)
    center = (a+b+c)/3
    bones = np.asarray([region(n) for n in part.W])
    region_ids = bones[np.stack([w[tri].mean(1) for w in part.W.values()]).argmax(0)]
    region_ids[(region_ids==2)&(cross[:,0]<0)] = 3
    # 眼窩・口元は発生と流下の対象外。寸法は個々の顔の目印から取る。
    scale = marks.sizes["face"]
    lateral = abs(center[:,1])/scale
    avoid = ((abs(center[:,2]-marks.eyes[2])<.085*scale)&(lateral<.25)
             | ((center[:,2]<marks.nose[2])&(lateral<.115)))
    if tears:
        # 開口や口腔には入れず、下まぶたから頬へ渡す帯だけを追加。
        avoid &= ~((center[:,2]<marks.eyes[2]-.018*scale)&(lateral>.115)&(center[:,0]>marks.eyes[0]))
    keep = (region_ids!=0) | ~avoid
    tri,area,region_ids,cross = tri[keep],area[keep],region_ids[keep],cross[keep]
    rng = np.random.default_rng(seed)
    picks = []
    for i in range(17):
        mask = (region_ids==i)&(area>1e-10)
        if i==0:
            mask &= (unit(cross)[:,0]>.25)
        ids = np.flatnonzero(mask)
        if not len(ids): continue
        weights = area[ids]
        picks.extend(rng.choice(ids,min(len(ids),[92,18,74,46,20,34,22,15,34,22,15,25,18,10,25,18,10][i]),
                                replace=False,p=weights/weights.sum()))
    if not picks: raise ValueError("肌の三角面がありません")
    return Drops(tri,np.array(picks),region_ids,seed)
