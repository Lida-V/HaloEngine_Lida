# Copyright (c) 2026 Lida
"""MP19。描画時刻の足場で靴底の各点を調べる。配置の基準形は play と共通。"""
import numpy as np
from ..world.platforms import Deck, EPS, STEP, MAX_GRADE
from ..world.tracks import sample


class Floors:
    def __init__(self,world):
        self.world = world
        parts = {v.name:v for v in world.parts}
        self.decks = []
        for obj in world.objects:
            if obj.get("platform"):
                deck = Deck(obj,parts)
                corners = deck.origin[:,None,:]+np.linalg.inv(deck.inverse)
                deck.low = np.minimum(deck.origin,corners.min(axis=1))
                deck.high = np.maximum(deck.origin,corners.max(axis=1))
                self.decks.append(deck)

    def below(self,xyz,time):
        x,y = xyz[:,:2].T
        h = np.broadcast_to(self.world.height(x,y),x.shape).astype(float,copy=True)
        if not np.isfinite(h).all():
            raise ValueError("足の下の地形高を取得できません")
        owner = np.full(len(x),-1)
        face = owner.copy()
        # 靴の上端でなく、底から届く段のうち一番高いもの。頭上の橋は除く。
        limit = xyz[:,2].min()+STEP+EPS
        for i,d in enumerate(self.decks):
            pose = sample(d.obj,time)
            xy = d.local(xyz[:,:2],pose)
            lo,hi = xy.min(axis=0)-EPS,xy.max(axis=0)+EPS
            if (lo>d.hi).any() or (hi<d.lo).any():
                continue
            near = ((d.high>=lo)&(d.low<=hi)).all(axis=1)
            for k in np.flatnonzero(near):
                uv = (xy-d.origin[k])@d.inverse[k]
                z = pose[2]+pose[4]*(d.z0[k]+uv@d.dz[k])
                take = ((uv>=-EPS).all(axis=1)&(uv.sum(axis=1)<=1+EPS)&
                        (z<=limit)&((z>h+EPS)|((owner<0)&(z>=h-EPS))))
                h[take],owner[take],face[take] = z[take],i,k
        gap = xyz[:,2]-h
        j = int(gap.argmin())
        info = dict(platform=None,triangle=None,surface_m=[float(x[j]),float(y[j]),float(h[j])])
        local,scale = xyz,1.
        if owner[j]>=0:
            d,k = self.decks[owner[j]],int(face[j])
            pose = sample(d.obj,time)
            scale = pose[4]
            xy = d.local(xyz[:,:2],pose)
            local = np.column_stack((xy,(h-pose[2])/scale))
            uv = (xy[j]-d.origin[k])@d.inverse[k]
            slope = np.linalg.norm(d.inverse[k]@d.dz[k])
            info.update(platform=d.key,triangle=k,weights=[1-uv.sum(),*uv],
                        local_m=local[j].tolist(),slope_deg=float(np.degrees(np.arctan(slope))))
        # 同時に地形と橋を踏んだときは、最小距離を与えた支持先だけを比較する。
        return j,np.where(owner==owner[j],gap,np.inf),info,local,scale


def continuous(old,new):
    """同一配置内でも別の階へ移った頂点は除く。三角形の縁はまたげる。"""
    diff = new-old
    return np.abs(diff[:,2])<=MAX_GRADE*np.linalg.norm(diff[:,:2],axis=1)+EPS
