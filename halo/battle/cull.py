# Copyright (c) 2026 Lida
"""武器の近くの面だけを、全身の頂点を計算せずに選び出す。

頂点は「骨ごとに動かした位置」の重み付き平均なので、骨ごとの箱を合わせた中に必ずある。表情や曲げの補正で動く量は、
その最大だけ箱を広げておく。箱がどれも遠いまとまりは、頂点を1つも計算しないで外せる。残った所の頂点は
move/audit.Surface.vertices と1ビットも変わらない。
"""
import numpy as np
from scipy.sparse import csr_matrix
from scipy.spatial import cKDTree

from ..core.geom import Tree

BLOCK = 128            # 面のまとまりの大きさ
ROUND = 1e-5           # 単精度の丸めの余裕 m


class Skin:
    """1つの素体の、全部品をつなげた頂点の動かし方"""
    def __init__(self, regions):
        self.r = regions
        S = regions.surfaces
        nb = len(regions.rig.names)                                      # 最後の1本は「骨の付かない頂点」用の、動かない骨
        self.V = np.concatenate([np.asarray(q.part.V, np.float32) for q in S])
        n = len(self.V)
        self.w, self.j = np.zeros((n, 4), np.float32), np.full((n, 4), nb, np.int32)
        self.w[:, 0] = 1
        self.free = np.ones(n, bool)
        self.off = regions.offset
        for q, a, b in zip(S, self.off, self.off[1:]):
            if q.four is not None:
                bound = ~np.asarray(q.unbound)
                self.w[a:b][bound], self.j[a:b][bound] = q.four[0][bound], q.four[1][bound]
                self.free[a:b] = ~bound
        self.nb = nb
        self.mix = csr_matrix((np.where(self.free[:, None], 0, self.w).ravel(), np.minimum(self.j, nb-1).ravel(), np.arange(0, 4*n+1, 4)), shape=(n, nb))
        self.has = {}                                                    # 補正の名前 → それを持つ部品の番号
        for k, q in enumerate(S):
            for name in q.part.keys:
                self.has.setdefault(name, []).append(k)
        self.size = {}                                                   # 補正の名前 → 頂点ごとの動く量の上限（部品をまたぐ）

    def shifts(self, weights):
        """今かかっている補正の [(名前, 量, 頂点ごとの動く長さ)]"""
        out = []
        for k, v in weights.items():
            if abs(v) <= 1e-4:
                continue
            if self.reach(k) is not None:
                out.append((k, float(v), self.size[k]))
        return out

    def reach(self, k):
        """補正 k で頂点ごとに動く長さ。どの部品にも無ければ None"""
        if k not in self.size:
            x = np.zeros(len(self.V), np.float32)
            hit = False
            for q, a, b in zip(self.r.surfaces, self.off, self.off[1:]):
                d = q.part.keys.get(k)
                if d is not None:
                    x[a:b] = np.sqrt((np.asarray(d, float)**2).sum(1))
                    hit = True
            self.size[k] = x if hit else None
        return self.size[k]

    def points(self, M, weights, ids):
        """頂点 ids（昇順）の、世界の位置"""
        v = self.V[ids].copy()
        cut = np.searchsorted(ids, self.off)
        for key, value in weights.items():                               # 足す順は、1部品ずつ足したときと同じ
            if abs(value) > 1e-4:
                go = self.reach(key)
                if go is None or not (go := go.take(ids)).any():         # ここの頂点を1つも動かさない補正
                    continue
                for k in self.has[key]:
                    a, b = cut[k], cut[k+1]
                    if a < b and go[a:b].any():
                        v[a:b] += self.r.surfaces[k].part.keys[key].take(ids[a:b]-self.off[k], axis=0)*value
        free = self.free[ids]
        t = (self.mix[ids]@M.reshape(len(M), 12)).reshape(-1, 3, 4)
        x = np.einsum("nij,nj->ni", t[:, :, :3], v)+t[:, :, 3]
        x[free] = v[free]
        if not np.isfinite(x).all():
            raise ValueError("変形後の頂点に有限でない値があります")
        return x


class Blocks:
    """近い面どうしのまとまりと、骨ごとの箱"""
    def __init__(self, skin, tri):
        self.skin, self.tri = skin, tri
        at = skin.r.rest_v[tri].mean(1)
        order = np.lexsort(np.floor(at/.04).astype(int).T)
        self.n = -(-len(tri)//BLOCK)
        self.order, self.which = order, np.repeat(np.arange(self.n), BLOCK)[:len(tri)]
        n = len(skin.V)
        pair = np.sort(np.repeat(self.which, 3).astype(np.int64)*n+tri[order].ravel())
        pair = pair[np.r_[True, np.diff(pair) > 0]]
        self.block, self.ids = pair//n, pair % n                         # まとまりごとの頂点
        self.start = np.flatnonzero(np.r_[True, np.diff(self.block) > 0])
        w, j = skin.w[self.ids], skin.j[self.ids]
        k, c = np.nonzero(w > 0)
        code = self.block[k]*(skin.nb+1)+j[k, c]
        s = np.sort(code.astype(np.int64)*len(code)+np.arange(len(code)))                             # 番号を下の桁に入れて並べる（argsort より速い）
        code, s = np.divmod(s, len(code))
        v = skin.V[self.ids[k[s]]].astype(float)
        first = np.flatnonzero(np.r_[True, np.diff(code) > 0])
        low, high = np.minimum.reduceat(v, first), np.maximum.reduceat(v, first)
        self.bone = code[first] % (skin.nb+1)
        owner = code[first]//(skin.nb+1)
        self.first = np.flatnonzero(np.r_[True, np.diff(owner) > 0])
        n, at = len(first), self.bone[:, None]*4+np.arange(4)
        put = lambda q, one: csr_matrix((np.c_[q, np.full(n, one)].ravel(), at.ravel(), np.arange(0, 4*n+1, 4)), shape=(n, 4*(skin.nb+1)))
        self.center, self.half = put((low+high)/2, 1.), put((high-low)/2, 0.)                         # 骨の動きを掛けると、箱の真ん中と幅が出る
        self.most = {}

    def verts(self, use):
        """まとまり use の頂点を続けて並べた物と、それぞれの始まり"""
        a = self.start[use]
        size = np.append(self.start, len(self.ids))[use+1]-a
        first = np.cumsum(size)-size
        return self.ids[np.arange(size.sum())+np.repeat(a-first, size)], first

    def faces(self, use):
        """まとまり use の面（もとの並びのまま）"""
        at = (use[:, None]*BLOCK+np.arange(BLOCK)).ravel()
        return self.order[at[at < len(self.order)]]

    def boxes(self, M, weights):
        """まとまりごとの、必ず中に入る箱 (下, 上)"""
        M = np.concatenate([np.asarray(M, float), np.eye(4)[None, :3]])
        c = self.center@M.transpose(0, 2, 1).reshape(-1, 3)
        h = self.half@np.abs(M).transpose(0, 2, 1).reshape(-1, 3)
        low, high = np.minimum.reduceat(c-h, self.first), np.maximum.reduceat(c+h, self.first)
        pad = np.zeros(self.n)
        for k, v, size in self.skin.shifts(weights):
            if k not in self.most:
                self.most[k] = np.maximum.reduceat(size[self.ids], self.start)
            pad += abs(v)*self.most[k]
        pad = (pad*float(np.linalg.norm(M[:, :, :3], 2, axis=(1, 2)).max())+ROUND)[:, None]
        return low-pad, high+pad


def pick(low, high, pts, far):
    """箱までの距離が、どれかの点から far 以下のまとまり"""
    lo, hi = pts.min(0)-far, pts.max(0)+far
    some = np.flatnonzero(((low <= hi) & (high >= lo)).all(1))
    out = np.maximum(np.maximum(low[some, None]-pts, pts-high[some, None]), 0)
    return some[(out*out).sum(2).min(1) <= (far+ROUND)**2]


def apart(blocks, pose, pts, box=None):
    """点から面までの距離の下限。頂点は計算しない"""
    low, high = box or blocks.boxes(*pose)
    d = np.linalg.norm(high-low, axis=1)/2
    k = np.argsort(cKDTree(pts).query((low+high)/2)[0]-d)
    best = np.inf
    for a in range(0, len(k), 256):                                      # 近そうな順に調べ、もう縮まらなくなったら終わる
        s = k[a:a+256]
        out = np.maximum(np.maximum(low[s, None]-pts, pts-high[s, None]), 0)
        best = min(best, float(np.sqrt((out*out).sum(2).min())))
        if a+256 < len(k) and cKDTree(pts).query((low[k[a+256]]+high[k[a+256]])/2)[0]-d[k[a+256]] > best:
            break
    return best


def near(blocks, poses, u, pts, reach, box=None):
    """点 pts の近くの面 → (面の木, tri の中の面の番号, 確かな距離)。poses は (M, 補正) が1つか2つで、2つなら割合 u の間の姿。
    box は poses ごとの boxes()。
    いちばん近い面と、確かな距離より近い面は、必ず入る"""
    box = box or [blocks.boxes(*p) for p in poses]
    low, high = np.min([b[0] for b in box], 0), np.max([b[1] for b in box], 0)
    # 近そうなまとまりをいくつか計算して、本当の距離の上限を先に知る
    tree = cKDTree(pts)
    guess = tree.query((low+high)/2)[0]-np.linalg.norm(high-low, axis=1)/2
    some = np.argpartition(guess, 7)[:8] if blocks.n > 8 else np.arange(blocks.n)
    ids = np.unique(blocks.verts(some)[0])
    x = [blocks.skin.points(*p, ids) for p in poses]
    far = max(reach, float(tree.query(x[0]+(x[1]-x[0])*u if len(x) > 1 else x[0])[0].min())+1e-6)
    use = pick(low, high, pts, far)
    # 残ったまとまりだけ頂点を計算し、本当の範囲でもう一度絞る
    every, start = blocks.verts(use)
    ids, back = np.unique(every, return_inverse=True)
    x = [blocks.skin.points(*p, ids) for p in poses]
    v = x[0]+(x[1]-x[0])*u if len(x) > 1 else x[0]
    a = v[back]
    good = use[pick(np.minimum.reduceat(a, start), np.maximum.reduceat(a, start), pts, far)]
    faces = blocks.faces(good)
    return Tree(v, np.searchsorted(ids, blocks.tri[faces])), faces, far
