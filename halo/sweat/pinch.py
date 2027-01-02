# Copyright (c) 2027 Lida
"""懸垂滴の離脱と毛管破断。肌側に残る量、主滴と衛星滴を同じ質量台帳で追う。"""
import numpy as np
from .drip import Pendant


class Pinching(Pendant):
    def __init__(self,*args,slow=1.,satellites=True):
        super().__init__(*args)
        d = args[0]
        head = np.flatnonzero(d.region==0)
        if len(head)<2: raise ValueError("衛星滴を追跡するには頭の発生点が2点以上必要です")
        self.sat = head[1]
        self.allow_satellites = satellites
        self.samples = 97 if d.mode=="bake" else 33
        self.slow = slow
        self.satellites = 0
        self.returned = self.satellite_total = self.elapsed = 0.
        self.sections = self.bridge = None

    def feed(self,d,p,n,props,wet,dt,flow,launch):
        j,k = self.j,self.sat
        self.sections = None
        if d.mass[j]<=0:
            self.bridge = None
            self.elapsed = 0.
        if self.bridge is None:
            # 前の衛星が飛行中は同じスロットを使い回さない。
            super().feed(d,p,n,props,wet,dt,0. if d.free[k]>0 else flow,launch)
            if not launch[j]: return
            launch[j] = False
            d.free[j] = 0.
            self.released -= 1
            self.wait = self.elapsed = 0.
        else:
            self.elapsed += dt/self.slow
        from ..vfx.pinch import Bridge
        rho,mu,sigma = props[:3,j]
        # 汗が肌に残す量の仮定。容器の吐出口径の実測ではない。
        if self.bridge is None or self.initial!=d.mass[j]:
            self.initial = d.mass[j]
            self.bridge = Bridge(self.initial,[0,0,-1],rho,mu,sigma,fraction=.06,
                                 quality=d.mode,speed=.5,satellites=self.allow_satellites)
        b = self.bridge
        # 懸垂滴は既につながっているので、衝突直後の橋が育つ段階を除く。
        u = min(1.,.26+self.elapsed/b.duration)
        section = b.profile(np.zeros(3),u,samples=self.samples)
        offset = self.anchor-section[0,:3]
        p[j] = offset
        n[j] = [0,0,-1]
        if u<1.:
            self.sections = section+np.r_[offset,0.]
            return
        # 皮膚は反力を受け持つ。主滴側の下降速度に毛管速度を用いる。
        drift = 2.*np.sqrt(sigma/(rho*radius_of(self.initial,rho)))
        masses,centers,vel = b.children(offset,self.speed-[0.,0.,drift])
        # 付着側のみを鼻・あごに最も近い頭部の膜へ返す。離脱側の2滴は通常の飛行判定へ。
        ids = np.flatnonzero(self.head)
        skin = self.previous[d.tri[ids]].mean(axis=1)
        nearest = ids[np.argmin(np.linalg.norm(skin-self.anchor,axis=1))]
        d.film.kg[nearest] += masses[0]
        self.returned += masses[0]
        for slot,m,x,v in zip((j,k),masses[1:],centers[1:],vel[1:]):
            if m<=0: continue
            launch[slot] = True
            d.mass[slot],d.free[slot] = m,.38
            d.air[slot],d.velocity[slot] = x,v
            p[slot],n[slot] = x,[0.,0.,-1.]
            if slot==k:
                self.satellites += 1
                self.satellite_total += m
        self.bridge = None
        self.elapsed = 0.
        self.released += 1
        self.wait = .10

    def summary(self,d):
        return dict(bridging=int(self.sections is not None),satellites=self.satellites,
                    satellite_g=1000*d.mass[self.sat],satellite_total_g=1000*self.satellite_total,
                    residue_g=1000*self.returned,
                    neck_progress=.26+self.elapsed/self.bridge.duration if self.bridge else 0.,
                    neck_radius_mm=1000*self.bridge.neck(.26+self.elapsed/self.bridge.duration) if self.bridge else 0.)


def radius_of(m,rho):
    return np.cbrt(.75*m/(np.pi*rho))
