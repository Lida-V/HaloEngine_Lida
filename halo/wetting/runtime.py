# Copyright (c) 2027 Lida
"""三角面上の軽量な濡れ。コマ送りと実時間の両方で同じ固定刻みを使用。"""
import numpy as np
from scipy.spatial import cKDTree
from ..core.geom import Tree
from ..vfx.liquid import merge, radius, oscillate
from .contact import Law, Line, evaluate, cap
from .cache import Frame,geometry

# 実測した個体の値ではなく、滑りやすさを比較する作画用の初期値。
MATERIALS = dict(skin=Law(), glass=Law(56,26,.45,230),
                 wax=Law(116,102,.38,190), metal=Law(83,46,.65,300))


def unit(x):
    return x/np.maximum(np.linalg.norm(x,axis=-1,keepdims=True),1.e-15)


def sides(tri):
    # 分岐辺は隣接面が一意に決まらないため膜流量を遮断。
    edges = np.sort(np.stack((tri,tri[:,[1,2,0]]),axis=2).reshape(-1,2),axis=1)
    key = edges[:,0].astype(np.int64)*(int(tri.max())+1)+edges[:,1]
    order = np.argsort(key,kind="stable")
    k = key[order]
    start = np.flatnonzero(np.r_[True,k[1:]!=k[:-1]])
    start = start[np.diff(np.r_[start,len(k)])==2]
    a,b = order[start],order[start+1]
    return a//3,b//3,edges[a,0],edges[a,1]


class Surface:
    def __init__(self,vertices,tri,centers,kg,*,material="skin",quality="live",
                 properties=(997.,.00089,.072),hz=None):
        self.quality = quality
        self.hz = hz if hz is not None else (60 if quality=="live" else 240)
        if quality not in ("live","bake") or not 24<=self.hz<=2000: raise ValueError("quality / hz")
        self.law = MATERIALS[material] if isinstance(material,str) else material
        self.rho,self.mu,self.sigma = properties
        if not all(np.isfinite(x) and x>0 for x in properties): raise ValueError("水物性")
        v = np.array(vertices,float)
        c = np.array(centers,float)
        m = np.array(kg,float)
        if (v.ndim!=2 or v.shape[1]!=3 or c.ndim!=2 or c.shape[1]!=3 or not len(c)
                or m.shape!=(len(c),) or (m<0).any() or not len(tri)
                or not all(np.isfinite(a).all() for a in (v,c,m))): raise ValueError("面・位置・質量")
        self.tri = geometry(tri,len(v)).copy()
        self.edges = sides(self.tri)
        self._bind(v)
        self.p,self.face = self.tree.near(c)
        self.home = self.p.copy()
        self.home_face = self.face.copy()
        self.owner = np.arange(len(m))
        self.mass = m
        self.initial = m.sum()
        self.feed = self.seconds = self.remainder = 0.
        self.ticks = self.merged = 0
        self.film = np.zeros(len(self.tri))
        self.props = np.broadcast_to(np.array(properties)[:,None],(3,len(self.tri)))
        self.line = Line(len(c))
        self.air = np.zeros(len(c),bool)
        self.vel = np.zeros_like(c)
        self.q,self.u = np.zeros_like(m),np.zeros_like(m)
        self.acceleration = np.array([0.,0.,-9.81])

    def _bind(self,v):
        faces = v[self.tri]
        a,b,c = faces.transpose(1,0,2)
        cross = np.cross(b-a,c-a)
        area = .5*np.linalg.norm(cross,axis=1)
        if not np.isfinite(area).all() or area.min()<1.e-14: raise ValueError("縮退した三角面")
        self.tree = Tree(v,self.tri)
        self.vertices,self.faces,self.area,self.normal = v,faces,area,unit(cross)

    def deform(self,vertices):
        """同じ面の重心座標で追従。アニメーションの慣性は advance の加速度で与える。"""
        v = np.asarray(vertices,float)
        if v.shape!=self.vertices.shape: raise ValueError("頂点数")
        mask = ~self.air
        ids = np.r_[self.face[mask],self.home_face]
        a,b,c = self.faces[ids].transpose(1,0,2)
        d = np.vstack((self.p[mask],self.home))-a
        cross = np.cross(b-a,c-a)
        dual = cross/(cross*cross).sum(1)[:,None]
        x = (np.cross(d,c-a)*dual).sum(1)
        y = (np.cross(b-a,d)*dual).sum(1)
        self._bind(v.copy())
        positions = np.einsum("ij,ijk->ik",np.column_stack((1-x-y,x,y)),self.faces[ids])
        self.p[mask] = positions[:-len(mask)]
        self.home = positions[-len(mask):]

    def _contact(self,dt):
        return evaluate(np.where(self.air,0.,self.mass/self.rho),self.acceleration,
                        self.normal[self.face],(self.rho,self.mu,self.sigma),
                        self.law,dt,self.line,quality=self.quality)

    def _tick(self,dt,source):
        from .film import flow
        # 消えた発生点が同じ親滴の内部なら直接給水し、毎刻みの再合体を避ける。
        inactive = (self.mass==0)&(source>0)
        if inactive.any():
            owner = self.owner
            distance = np.linalg.norm(self.home-self.p[owner],axis=1)
            # 合体直後は新しい接触線の履歴がまだ空なので平衡半径から始める。
            a = cap(self.mass/self.rho,.5*(self.law.advancing+self.law.receding))[0]
            footprint = np.where(self.line.base>0,self.line.base,a)
            inlet = cap(source*dt/self.rho,self.law.receding)[0]
            reset = inactive & ((distance>footprint[owner]+inlet)|self.air[owner]|(self.mass[owner]==0))
            self.p[reset],self.face[reset] = self.home[reset],self.home_face[reset]
            owner[reset] = np.flatnonzero(reset)
        take = np.where(self.air[self.owner],0.,source*dt)
        np.add.at(self.mass,self.owner,take)
        self.feed += take.sum()
        # 先に自由飛行を解き、再接触した滴の全量を薄膜に移す。
        if self.air.any():
            ids = np.flatnonzero(self.air)
            d = dt*(self.vel[ids]+.5*dt*self.acceleration)
            dist,face = self.tree.ray(self.p[ids],unit(d))
            hit = (face>=0)&(dist<=np.linalg.norm(d,axis=1))
            j = ids[hit]
            np.add.at(self.film,face[hit],self.mass[j])
            self.air[j],self.mass[j] = False,0.
            self.p[ids] += d
            self.vel[ids] += self.acceleration*dt
            if len(j):
                self.p[j],self.face[j] = self.tree.near(self.p[j])
        self.q,self.u = oscillate(self.q,self.u,radius(self.mass,self.rho),dt,
            self.rho,self.mu,self.sigma,damping=np.where(self.air,0.,24.))
        line = self._contact(dt)
        self.vel[~self.air] = (unit(line.tangent)*line.speed[:,None])[~self.air]
        release = line.lift & ~self.air
        if release.any():
            self.air[release] = True
            self.p[release] += self.normal[self.face[release]]*line.height[release,None]
            self.q[release] = .16
            self.line.clear(release)
        moving = (~self.air)&(line.speed>0)
        if moving.any():
            target = self.p[moving]+self.vel[moving]*dt
            newpos,face = self.tree.near(target)
            distance = np.linalg.norm(newpos-self.p[moving],axis=1)
            trail = self.mass[moving]*(-np.expm1(-3.5*distance))
            np.add.at(self.film,face,trail)
            self.mass[moving] -= trail
            self.p[moving],self.face[moving] = newpos,face
            # 越えた分が接平面方向に残る場所は開放端。速度を保ったまま離脱する。
            spill = np.linalg.norm(target-newpos,axis=1)>.85*line.speed[moving]*dt
            edge = np.flatnonzero(moving)[spill]
            if len(edge):
                self.air[edge] = True
                self.q[edge] = .16
                self.p[edge] = target[spill]+line.height[edge,None]*self.normal[self.face[edge]]
                self.line.clear(edge)
        ids = np.flatnonzero((~self.air)&(self.mass>0))
        if len(ids)>1:
            pairs = cKDTree(self.p[ids]).query_pairs(2*line.base[ids].max(),output_type="ndarray")
            for i,j in ids[pairs]:
                if not self.mass[i] or not self.mass[j]: continue
                if self.normal[self.face[i]]@self.normal[self.face[j]]<.7: continue
                if np.linalg.norm(self.p[i]-self.p[j])>line.base[i]+line.base[j]: continue
                if self.mass[i]<self.mass[j]: i,j = j,i
                m,p,v = merge(self.mass[i],self.p[i],self.vel[i],self.mass[j],self.p[j],self.vel[j])
                self.q[i] = .45*self.mass[j]/m
                self.vel[i],self.mass[i],self.mass[j] = v,m,0.
                self.p[[i]],self.face[[i]] = self.tree.near(p[None])
                self.owner[self.owner==j] = i
                self.line.clear([i,j])
                self.merged += 1
        if self.film.any():
            flow(self.film,self.vertices,self.faces,self.area,self.props,dt,*self.edges,
                 quality=self.quality,gravity=self.acceleration)
        self.ticks += 1
        self.seconds = self.ticks/self.hz
        error = self.mass.sum()+self.film.sum()-self.initial-self.feed
        if not np.isfinite(error) or abs(error)>1.e-10 or self.film.min() < -1.e-15:
            raise ArithmeticError("濡れ面の収支")

    def advance(self,elapsed,source=0.,acceleration=(0.,0.,-9.81)):
        """経過 s、滴ごとの供給 kg/s、相対加速度 m/s²。余った時間は次回に繰越。"""
        source = np.broadcast_to(source,self.mass.shape)
        a = np.asarray(acceleration,float)
        if (not 0<=elapsed<=60 or a.shape!=(3,) or not np.isfinite(a).all()
                or not np.isfinite(source).all() or (source<0).any()): raise ValueError("時間・供給・加速度")
        self.acceleration = a
        self.remainder += elapsed*self.hz
        steps = int(self.remainder+1.e-9)
        for _ in range(steps): self._tick(1./self.hz,source)
        self.remainder -= steps
        return self.frame()

    def frame(self):
        line = self._contact(0.)
        r = radius(self.mass,self.rho)
        return Frame(self.p.copy(),self.normal[self.face],line.tangent,self.mass.copy(),
                     np.where(self.air,r,line.base),np.where(self.air,r,line.height),
                     line.front,line.back,line.stretch,self.air.copy(),self.q.copy(),
                     self.vertices,self.film.copy())


def panel(material="skin",quality="live",count=48,seed=42):
    """40×60 mm の試験片。下向きは -Y。"""
    rng = np.random.default_rng(seed)
    y,x = np.mgrid[-.030:.030:31j,-.020:.020:21j]
    vertices = np.stack((x,y,x*0),axis=2).reshape(-1,3)
    i = np.arange(len(vertices)).reshape(y.shape)[:-1,:-1].ravel()
    tri = np.vstack([np.stack((i,i+1,i+21),1),np.stack((i+1,i+22,i+21),1)])
    p = rng.uniform([-.018,-.012,0],[.018,.027,0],size=(count,3))
    r = rng.uniform(.22,1.15,count)
    if count>=3:
        p[:3] = [[-.006,.020,0],[-.006,.012,0],[.009,.017,0]]
        r[:3] = [1.76,.79,1.34]
    return Surface(vertices,tri,p,997.*4*np.pi/3*(r*.001)**3,material=material,quality=quality)
