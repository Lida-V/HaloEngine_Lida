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
        rng = np.random.default_rng(seed)
        self.size = .38 + 1.62*rng.random(len(face))**2
        self.delay = rng.uniform(.02,.85,len(face))
        self.mass = np.zeros(len(face))
        self.cool = np.zeros(len(face))
        self.free = np.zeros(len(face))
        self.velocity = np.zeros_like(self.weights)
        self.air = self.velocity.copy()
        self.prev = self.last = None
        self.count = dict(merged=0, detached=0, crossed=0)

    def advance(self, vertices, wet, dt, temperature=None, flow=1.):
        faces = vertices[self.tri]
        area = area_of(faces)
        props = water(np.full(17,34.) if temperature is None else temperature)
        tri = faces[self.face]
        p = np.einsum("ni,nij->nj", self.weights, tri)
        normal = unit(np.cross(tri[:,1]-tri[:,0], tri[:,2]-tri[:,0]))
        accel = np.zeros_like(p)
        if self.prev is not None:
            # 同じ面の同じ点の加速度。流下による動きは含めない。
            acc = (vertices-2*self.last+self.prev)/dt**2
            accel = np.einsum("ni,nij->nj", self.weights, acc[self.tri[self.face]])
        gravity = np.array([0.,0.,-9.81])
        force = gravity-np.clip(accel,-30,30)
        level = wet[self.region]
        target = (2*np.pi/3)*1e-6*self.size**3 * np.clip((level-self.delay*.36)*1.7,0,1)
        self.cool = np.maximum(0,self.cool-dt)
        air = self.free > 0
        self.film.supply(area,wet,self.mass,self.region,target,~air & (self.cool<=0))
        local = props[:,self.region]
        volume = self.mass/local[0]
        tangent,speed,lift,r,_ = slide(volume,force,normal,local,self.law)
        speed *= flow
        speed[air] = 0
        self.stretch = np.clip(speed/.075,0,1)
        aim = p + dt*speed[:,None]*unit(tangent)
        active = np.flatnonzero(speed>0)
        for _ in range(14):
            if not len(active): break
            w = bary(aim[active], faces[self.face[active]])
            self.weights[active] = np.maximum(w,0)/np.maximum(w,0).sum(1,keepdims=True)
            outside = w.min(1) < -1e-6
            active = active[outside]
            nxt = self.adj[self.face[active], w[outside].argmin(1)]
            active = active[nxt>=0]
            self.face[active] = nxt[nxt>=0]
            self.count["crossed"] += len(active)
        tri = faces[self.face]
        p = np.einsum("ni,nij->nj", self.weights, tri)
        normal = unit(np.cross(tri[:,1]-tri[:,0], tri[:,2]-tri[:,0]))
        for i,j in sorted(cKDTree(p).query_pairs(2*r.max())):
            if (air[i] or air[j] or min(self.mass[i], self.mass[j]) <= 0
                    or normal[i]@normal[j] < .7 or np.linalg.norm(p[i]-p[j]) > r[i]+r[j]):
                continue
            if self.mass[j] > self.mass[i]: i,j = j,i
            self.mass[i] += self.mass[j]
            self.mass[j], self.cool[j] = 0., 1.6
            self.face[j], self.weights[j] = self.original[j], 1/3
            self.count["merged"] += 1
        # 滑った体積の一部を濡れ筋に戻す。
        trail = self.mass*(-np.expm1(-speed*dt*3.5))
        self.mass -= trail
        np.add.at(self.film.kg,self.face,trail)
        self.film.flow(vertices,faces,area,props,dt*flow)
        launch = (~air) & lift & (self.mass>0) & (flow>0)
        self.free[launch] = .38
        self.air[launch] = p[launch]
        self.velocity[launch] = .05*normal[launch]
        if self.last is not None:
            self.velocity[launch] += np.einsum("ni,nij->nj",self.weights[launch],
                (vertices-self.last)[self.tri[self.face[launch]]])/dt
        self.count["detached"] += int(launch.sum())
        self.air[air] += self.velocity[air]*dt + .5*gravity*dt**2
        self.velocity[air] += gravity*dt
        p[air] = self.air[air]
        self.free[air] -= dt
        done = air & (self.free<=0)
        self.film.lost += self.mass[done].sum()
        self.mass[done],self.cool[done] = 0.,.5
        self.face[done], self.weights[done] = self.original[done],1/3
        self.prev,self.last = self.last,vertices.copy()
        self.film.balance(self.mass)
        radius,self.height = cap(self.mass/local[0],(self.law.advancing+self.law.receding)/2)
        flying = self.free>0
        radius[flying] = self.height[flying] = np.cbrt(3*self.mass[flying]/(4*np.pi*local[0,flying]))
        return p,normal,radius


def sample(part, seed, marks):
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
