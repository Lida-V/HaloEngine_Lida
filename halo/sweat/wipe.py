# Copyright (c) 2027 Lida
"""頬の滴と濡れ筋から指へ。皮膚内での再配分だけを行う。長さ m、質量 kg。"""
import numpy as np
from ..core.geom import Tree
from .surface import bary,dot,unit
from .filmflow import area_of
from .wipe_fit import load_profile


def _paint(d,skin,face,amount,direction=None):
    """共有辺を通して広げる。手は全方向、頬は滑りの前方にだけ残す。"""
    neighbors = d.adj[face]
    allowed = (neighbors>=0)&(d.film.regions[neighbors]==d.film.regions[face,None])
    center = skin[d.tri[face]].mean(1)
    delta = skin[d.tri[neighbors]].mean(2)-center[:,None]
    dist = np.linalg.norm(delta,axis=2)
    weight = allowed*np.exp(-dist/.003)
    if direction is not None:
        weight *= np.maximum(0.,dot(unit(delta),unit(direction)[:,None]))
    share = weight/(1.+weight.sum(1,keepdims=True))*amount[:,None]
    np.add.at(d.film.kg,neighbors[allowed],share[allowed])
    np.add.at(d.film.kg,face,amount-share.sum(1))


class Wiper:
    """指の相対変位に沿って液を引き延ばす。接触履歴は片方の人物ごとに持つ。"""
    def __init__(self,strength=1.,gap_mm=.7,*,profile="standard"):
        if not 0<=strength<=10 or not 0<gap_mm<=8:
            raise ValueError("拭く強さは0〜10、接触の許容距離は0超〜8 mm")
        self.strength,self.gap = strength,gap_mm*.001
        self.profile = load_profile(profile)
        self.drop = self.film = self.smear = self.slide = 0.
        self.cut = self.serial = 0
        self._fade = {}
        self._previous = None

    def report(self):
        return dict(tear_wipe_drop_mg=self.drop*1.e6,tear_wipe_film_mg=self.film*1.e6,
                    tear_wipe_smear_mg=self.smear*1.e6,tear_wipe_slide_mm=self.slide*1.e3,
                    tear_wipe_cut=self.cut)

    def fade(self,row):
        # 描画用の筋に水量を加えない。古い行を残すのは id の再利用を防ぐため。
        entry = self._fade.get(id(row))
        return entry[1] if entry is not None else 1.

    def _trim(self,pool,dose):
        # 同じ滴の途中を拭いたら古い側の番号を分ける。滴同士は時系列で混在する。
        history = {}
        end = len(dose)
        for path in reversed(pool.path):
            kept,groups = [],{}
            for row in reversed(path):
                end -= 1
                fade = self.fade(row)*np.exp(-dose[end])
                key = row[3]
                if fade<.16:
                    self.serial -= 1
                    groups[key] = self.serial
                    self.cut += 1
                    continue
                if key in groups: row = (*row[:3],groups[key],row[4])
                kept.append(row)
                if fade<1.: history[id(row)] = row,fade
            path[:] = reversed(kept)
        self._fade = history

    def step(self,pool,d,skin,p,r,dt):
        if not self.strength or not len(pool.hand): return
        prev = d.prev
        if d.last is None:  # 試験片などで Drops.advance を介さない場合
            prev,self._previous = self._previous,skin.copy()
        if prev is None: prev = skin
        if dt<=0: return
        ids = pool.ids[(d.mass[pool.ids]>0)&(d.free[pool.ids]<=0)]
        if len(ids) and hasattr(d,"inflight"):
            ids = ids[~np.isin(ids,d.inflight)]
        ids = ids[d.film.regions[d.face[ids]]==0]
        n = len(ids)
        rows = [(k,row) for k,path in enumerate(pool.path) for row in path]
        if not n and not rows:
            self._fade.clear()
            return
        faces = np.array([*d.face[ids],*(row[1] for _,row in rows)],int)
        # 頬上の同じ物質点を前後の姿勢で追い、頭ごとの平行移動を滑りから外す。
        def samples(v):
            q = np.empty((len(faces),3))
            q[:n] = np.einsum("ni,nij->nj",d.weights[ids],v[d.tri[faces[:n]]])
            for i,(k,(_,f,w,_,_)) in enumerate(rows,n):
                if f>=0: q[i] = w@v[d.tri[f]]
                elif hasattr(pool,"root_point"): q[i] = pool.root_point(k,v)
                else: q[i] = v[pool.roots[k]]
            return q
        start = samples(prev)
        end = samples(skin)
        end[:n] = p[ids]
        reach = np.full(len(faces),self.gap)
        reach[:n] += d.height[ids].clip(0)
        hand = pool.hand
        hidden = d.film.hidden_faces
        if hidden is not None:
            hand = hand[~hidden[hand]]
            if not len(hand) or hidden[pool.faces[0]]: return
        # 動いた三角形の包絡箱で絞る。離れた手に最近点木を作らない。
        tri = d.tri[hand]
        margin = max(reach.max(),np.max(r[ids],initial=0.)+self.gap)
        lo = np.minimum(start,end).min(0)-margin
        hi = np.maximum(start,end).max(0)+margin
        if not hasattr(self,"_hands"):
            self._hands = [np.unique(d.tri[pool.hand[d.film.regions[pool.hand]==region]])
                           for region in (7,10)]
        def overlaps(vertices):
            a,b = prev[vertices],skin[vertices]
            return not np.any((np.maximum(a,b).max(0)<lo)|(np.minimum(a,b).min(0)>hi))
        if not any(len(v) and overlaps(v) for v in self._hands): return
        a,b = prev[tri],skin[tri]
        near = ~(((np.maximum(a,b)<lo).all(1)|(np.minimum(a,b)>hi).all(1)).any(1))
        if not near.any(): return
        hand = hand[near]
        a,b = a[near],b[near]
        delta = end-start
        travel = np.linalg.norm(b-a-delta.mean(0),axis=2).max()
        pieces = min(32 if d.mode=="bake" else 12,
                     max(1,int(np.ceil(max(120*dt-1.e-9,travel/.00065)))))
        dose = np.zeros(len(faces))
        surfaces = skin[d.tri[faces]]
        normals = unit(np.cross(surfaces[:,1]-surfaces[:,0],surfaces[:,2]-surfaces[:,0]))
        normals[faces<0] = pool.forward
        patches = np.arange(a.shape[0]*3,dtype=np.int32).reshape(-1,3)
        # 高速に横切る場合、端点で触れていなくても区間内の接触を積分。
        for i in range(pieces):
            t = (i+.5)/pieces
            xyz = a+t*(b-a)
            centers = start+t*delta
            q,index = Tree(xyz.reshape(-1,3),patches).near(centers)
            diff = q-centers
            dist = np.linalg.norm(diff,axis=1)/reach
            # 扁平な滴では高さと接触半径を分けた半楕円体で判定する。
            if n:
                h = dot(diff[:n],normals[:n])
                side = diff[:n]-h[:,None]*normals[:n]
                dist[:n] = np.hypot(h/reach[:n],np.linalg.norm(side,axis=1)/(r[ids]+self.gap))
            contact = (1.-dist).clip(0,1)
            use = np.flatnonzero((index>=0)&(contact>0))
            if not len(use): continue
            j = index[use]
            w = bary(q[use],xyz[j])
            rel = (np.einsum("ni,nij->nj",w,b[j]-a[j])-delta[use])/pieces
            normal = normals[use]
            slip = rel-normal*dot(rel,normal)[:,None]
            length = np.linalg.norm(slip,axis=1)
            slip[length<1.e-10] = 0.
            self.slide += float(length.max())
            # 接触時間と新しく通過した距離の寄与。液橋を解像しない演出用の緩和モデル。
            x = self.strength*contact[use]*self.profile.dose(dt/pieces,length*1000)
            dose[use] += x
            take = np.zeros(len(use))
            f = faces[use]
            # 筋と現在の滴が同じ面でも一度だけ。見た目の筋が消えても薄膜を残す。
            wet = np.flatnonzero((f>=0)&(d.film.regions[f]==0)&(d.film.kg[f]>0))
            if len(wet):
                order = wet[np.argsort(-x[wet])]
                face,first = np.unique(f[order],return_index=True)
                ix = order[first]
                reserve = 997.*2.e-6*area_of(surfaces[use[ix]])
                amount = (d.film.kg[face]-reserve).clip(0)*self.profile.film_fraction(x[ix])
                d.film.kg[face] -= amount
                take[ix] += amount
                self.film += float(amount.sum())
            beads = use<n
            if beads.any():
                source = ids[use[beads]]
                moved = d.mass[source]*(-np.expm1(-x[beads]))
                d.mass[source] -= moved
                # 滑る指の後に残る膜。静かに押さえる場合は前方への偏りなし。
                share = self.profile.retained(dt/pieces,length[beads]*1000)
                smear = moved*share
                _paint(d,skin,f[beads],smear,slip[beads])
                take[beads] += moved-smear
                self.drop += float((moved-smear).sum())
                self.smear += float(smear.sum())
            _paint(d,skin,hand[j],take)
            pool.hand_kg += float(take.sum())
        # 拭いた後の極小滴は面の膜へ戻す。空いた発生枠は次の涙で使える。
        tiny = ids[(dose[:n]>0)&(d.mass[ids]<1.e-9)]
        if len(tiny):
            np.add.at(d.film.kg,d.face[tiny],d.mass[tiny])
            d.mass[tiny] = 0.
            d.clear_interface(tiny)
        if rows and dose[n:].any(): self._trim(pool,dose[n:])
