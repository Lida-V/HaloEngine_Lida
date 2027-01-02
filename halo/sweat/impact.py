# Copyright (c) 2027 Lida
"""付着滴と毛束・衣服の直接接触、飛翔区間の最初の衝突。"""
import numpy as np
from ..core.geom import Tree


def store(target,cap,idx,mass):
    """三角形に残っている容量の比で分配し、受け取った質量を返す。"""
    room = np.maximum(0,cap[idx]-target[idx])
    total = room.sum()
    if total<=0: return 0.
    amount = min(mass,total)
    np.add.at(target,idx,room*(amount/total))
    return amount


class Impacts:
    def __init__(self,sweep=False):
        self.sweep = sweep
        self.previous = {}
        self.counts = dict(skin_hits=0,cloth_hits=0,hair_hits=0)
        self.hit = self.returned = self.picked = 0.
        self.strikes = 0

    def resolve(self,drops,skin,p,r,objects,dt):
        film = drops.film
        mass = drops.mass
        flying = drops.inflight
        start = drops.origin
        segment = p[flying]-start
        length = np.linalg.norm(segment,axis=1)
        direction = segment/np.maximum(length[:,None],1.e-12)
        first = np.full(len(flying),np.inf)
        hits = [None]*len(flying)

        def trace(tree,item):
            if self.sweep:
                old = self.previous.get(item,tree.V)
                self.previous[item] = tree.V.copy()
            if not len(flying): return
            if self.sweep:
                from .moving import first_hit
                fraction,faces = first_hit(old,tree.V,tree.T,start,p[flying],drops.flight_dt,dt)
            else:
                distance,faces = tree.ray(start+direction*1.e-6,direction)
                fraction = (distance+1.e-6)/np.maximum(length,1.e-12)
            for k in np.flatnonzero((faces>=0)&(fraction<first)&(fraction<=1)):
                first[k] = fraction[k]
                hits[k] = (item,faces[k],tree.T[faces[k]])

        trace(skin,None)
        grounded = (drops.free<=0)&(mass>1.e-12)
        grounded[flying] = False
        attached = np.flatnonzero(grounded)
        for model,pos in objects:
            tree = Tree(pos,model.tri)
            trace(tree,model)
            if not len(attached): continue
            # 接触面は実寸で決める。画面用の拡大率は使わない。
            q,face = tree.near(p[attached])
            gap = np.linalg.norm(q-p[attached],axis=1)
            reach = np.maximum(r[attached],drops.height[attached])
            rate = 4. if model.kg.ndim==1 else 2.5*model.opt.wick
            for k in np.flatnonzero((gap<reach)&(face>=0)):
                j = attached[k]
                fraction = -np.expm1(-rate*dt*(1-gap[k]/reach[k]))
                target = model.kg if model.kg.ndim==1 else model.kg[0]
                take = store(target,model.cap,tree.T[face[k]],mass[j]*fraction)
                mass[j] -= take
                film.exported += take
                self.picked += take

        if getattr(drops,"pool_source",None):
            drops.pool_source.intercept(drops,first,hits)
        if getattr(drops,"ground",None):
            drops.ground.resolve(drops,first,hits)
        for k,hit in enumerate(hits):
            if hit is None: continue
            model,face,idx = hit
            j = flying[k]
            if model is None:
                take = mass[j]
                film.kg[face] += take
                self.returned += take
            else:
                target = model.kg if model.kg.ndim==1 else model.kg[1]
                take = store(target,model.cap,idx,mass[j])
                film.exported += take
                self.hit += take
            self.counts["skin_hits" if model is None else
                        ("hair_hits" if model.kg.ndim==1 else "cloth_hits")] += 1
            self.strikes += 1
            mass[j] -= take
            if mass[j]<=1.e-16: drops.expire([j])
            elif getattr(drops,"ground",None):
                # 同一刻みで、吸い切れなかった分が床も横切った場合。
                first[k] = np.inf
                drops.ground.resolve(drops,first,hits,[k])
        drops.expire(flying[(drops.free[flying]<=0)&(mass[flying]>0)])
        return dict(hits=self.strikes,recontact_g=self.returned*1000,impact_g=self.hit*1000,
                    pickup_g=self.picked*1000,**self.counts)
