# Copyright (c) 2026 Lida
"""MP25。補正の案ごとの、全コマの頂点と、つぶれ・伸びの面の数。

案は元の動きから少しずつしか変わらないので、変わった部品とコマだけを計算し、残りは元の案の配列をそのまま使う。
頂点は float32 で、毎回計算した値と1ビットも違わない。変わらないコマは同じ配列なので、`is` で見分けられる。
交差も同じで、元の案の結果のうち、動いた面が関わる組だけを調べ直す（cross）。
"""
import numpy as np
from ..core.spread import spread
from . import pierce


def join(old,new,live):
    """前の交差 old から、live の面が関わる組を外し、調べ直した組 new を足す。並びは面の番号の順"""
    keep = ~(live[old["i"]]|live[old["j"]])
    if new is None or not len(new["i"]):
        return old if keep.all() else {k:v[keep] for k,v in old.items()}
    out = {k:np.concatenate([v[keep],new[k]]) for k,v in old.items()}
    order = np.lexsort((out["j"],out["i"]))
    return {k:v[order] for k,v in out.items()}


class State:
    """1つの案。src: 計算済みの、似た案"""
    def __init__(self,stage,plan,regions,src=None):
        self.p,self.r,self.scale = plan,regions,stage.scale
        self.track = pierce.Track(stage,plan,regions)
        self.path = [None]*plan.F
        self.count = [None]*plan.F
        self.w = dict(plan.w)       # 戻した案は、後で plan.w から項目が消える
        self.keys = {(q.part.name,k):v for q in regions.surfaces for k,v in q.part.keys.items()}
        self.hit = {}               # (a, b, n) → [交差]。n=0 は全部の関係、間は手足と体だけ
        self.like = None            # 交差を借りる案（lend）
        self.src = self.diff(src) if src is not None else None

    def diff(self,src):
        """変わる所 self.change (部品,F) を求める。比べられない案なら使わない"""
        a,b = src.p,self.p
        if a.F!=b.F or a.shots is not b.shots or a.cams is not b.cams or a.root.shape!=b.root.shape:
            return None
        S = self.r.surfaces
        out = np.zeros((len(S),b.F),bool)
        if a.root is not b.root:
            out |= (a.root!=b.root).any((1,2))
        if a.D is not b.D or a.P is not b.P:
            bone = (a.D!=b.D).any((2,3))|(a.P!=b.P).any(2)
            if any(q.get("foreshorten") for q in b.shots):
                out |= bone.any(0)
            else:
                for k,q in enumerate(S):
                    if q.weights is not None:
                        out[k] |= bone[np.unique(q.weights.indices)].any(0)
        now,old = ({**t.w,**{k:np.broadcast_to(np.ravel(t.w.get(k,0.)),(b.F,))+v for k,v in t.track.driven.items()}} for t in (self,src))
        moved = {}
        for k in set(now)|set(old):
            x,y = now.get(k),old.get(k)
            if x is not y:
                moved[k] = np.broadcast_to(np.ravel(0. if x is None else x),(b.F,))!=np.broadcast_to(np.ravel(0. if y is None else y),(b.F,))
        for k,q in enumerate(S):
            for n in set(q.part.keys)|{n for name,n in src.keys if name==q.part.name}:       # 戻した案の項目は、もう部品に無い
                if n in moved:
                    out[k] |= moved[n]
                if n in now and self.keys.get((q.part.name,n)) is not src.keys.get((q.part.name,n)):      # 同じ名前で作り直した項目
                    out[k] |= np.broadcast_to(np.ravel(now[n]),(b.F,))!=0
        self.change = out
        return src

    def vertices(self,f):
        f = int(f)
        if self.path[f] is None:
            t,S,at = self.track,self.r.surfaces,self.r.offset
            if self.src is None:
                M,w = t.pose(f)
                self.path[f] = np.concatenate([q.vertices(M,w) for q in S])
            else:
                v = self.src.vertices(f)
                ids = np.flatnonzero(self.change[:,f])
                if len(ids):
                    v = v.copy()
                    M,w = t.pose(f)
                    for k in ids:
                        v[at[k]:at[k+1]] = S[k].vertices(M,w)
                self.path[f] = v
        return self.path[f]

    def lend(self,src):
        """src の交差の結果を使えるようにする。rescan の間だけ持つ"""
        self.like = src
        return self

    def settle(self):
        """動かなかったコマの結果を引き継ぎ、借りた案を手放す"""
        old,self.like = self.like,None
        for (a,b,n),h in old.hit.items():
            if (a,b,n) not in self.hit and self.vertices(a) is old.vertices(a) and self.vertices(b) is old.vertices(b):
                self.hit[a,b,n] = h

    def cross(self,path,jobs,relations=pierce.RELATIONS,only=None):
        """Regions.cross_many と同じ答え。覚えていない所だけを計算する"""
        r = self.r
        if any(path[k] is not self.vertices(k) for a,b,_ in jobs for k in (a,b)):
            return r.cross_many(path,jobs,relations,only)
        for wide in (True,False):           # 静止と、コマの間
            ask = [j for j in jobs if (not j[2])==wide and tuple(j) not in self.hit]
            kinds = pierce.RELATIONS if wide else (pierce.LIMB,)
            if not ask:
                continue
            old = self.like.hit if self.like is not None else {}
            fresh = [j for j in ask if tuple(j) not in old]
            again = [j for j in ask if tuple(j) in old]
            if fresh:
                got = r.cross_many(path,fresh,kinds)
                if got is None:
                    return None
                self.hit.update({tuple(j):h for j,h in zip(fresh,got)})
            if again:
                move = np.zeros(len(r.rest_v),bool)
                for k in sorted({k for a,b,_ in again for k in (a,b)}):
                    x,y = self.like.vertices(k),path[k]
                    if x is not y:
                        move |= (x!=y).any(1)
                live = move[r.tri].any(1)
                got = r.cross_many(path,again,kinds,live=live) if live.any() else [[None]*max(1,j[2]-1) for j in again]
                for j,new in zip(again,got):
                    self.hit[tuple(j)] = [join(h,g,live) for h,g in zip(old[tuple(j)],new)]
        use = np.isin(r.relation,tuple(relations))
        if only is not None:
            m = np.isin(np.arange(len(r.names)),list(only))
            use &= m[:,None]|m
        if not use.any():
            return None
        out = []
        for j in jobs:
            row = []
            for h in self.hit[tuple(j)]:
                m = use[r.group[h["i"]],r.group[h["j"]]]
                row.append({k:v[m] for k,v in h.items()})
            out.append(row)
        return out

    def broken(self,f):
        """部品ごとの、つぶれ・伸びの面の数"""
        if self.count[f] is None:
            v,S,at = self.vertices(f),self.r.surfaces,self.r.offset
            ids = range(len(S))
            if self.src is None:
                n = np.zeros(len(S),int)
            else:
                n = self.src.broken(f)
                ids = np.flatnonzero(self.change[:,f])
                n = n.copy() if len(ids) else n
            for k in ids:
                n[k] = S[k].bad(v[at[k]:at[k+1]])
            self.count[f] = n
        return self.count[f]

    def fill(self):
        """全コマを計算し、元の案を手放す"""
        spread(self.broken,[f for f in range(self.p.F) if self.count[f] is None])
        self.src = None
        return self

    def faces(self):
        n = sum(self.count)
        return {q.part.name:int(k) for q,k in zip(self.r.surfaces,n) if k}
