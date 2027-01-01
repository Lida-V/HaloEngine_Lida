# Copyright (c) 2026 Lida
"""ゲームの1コマの形送りを、顔だけの変化で軽くする。

カメラの向きに合わせた顔の補正・表情・まばたきは、動く点が少ない（リダの肌 7.5万点のうち約2万点、髪 15万点のうち約0.2万点）。
ところが形の計算（engine/halo_shape.cpp）は、部品の補正が1つでも変わると、そのとき掛かっている補正の全部を計算し直す。
そこで、顔の項目が届く点と、そのまわりの面だけの小さい部品を別に持ち、顔だけが変わったコマはそれで計算して、その行だけを書き戻す。
同じ C++ に同じ順で渡すので、結果は全部を計算したときと同じ値になる（tests/play_face.py）。

体の補正（Pose.*）は、halo/move/live_shape.py と同じ決まりで、見えない差の間は前の量のまま待つ。"""
import numpy as np

from .core.geom import Part
from .move import live_pose, live_shape

LEAST = 8000      # これより小さい部品は、全部を計算しても軽い
MOST = .5         # 書き戻す点がこの割合を超える部品には使わない
RUNS = 12         # GPUへ送る区間の上限


class Small:
    """部品 q（render.Shape）の、顔の項目が届く所だけの写し"""
    def __init__(self, r, q):
        p = q.part; n = len(p.V); weld = r._mesh_cache[p.name]["weld"]; weld = np.arange(n) if weld is None else np.asarray(weld); T = p.T; hit = np.zeros(n, bool); self.names = set(); turns = p.nkeys or {}
        for k, x in p.keys.items():      # 顔の項目：姿勢の補正でなく、部品の4割より狭い物
            if k.startswith("Pose."): continue
            m = np.abs(x).max(1) > 1e-7
            if k in turns and len(turns[k][0]): m[turns[k][0]] = True
            if m.sum() < n * .4: hit |= m; self.names.add(k)
        self.ok = False; g = np.zeros(int(weld.max()) + 1, bool); g[weld[T[hit[T].any(1)]].ravel()] = True; out = hit | g[weld]; t = np.flatnonzero(g[weld[T]].any(1)); keep = np.zeros(n, bool); keep[T[t].ravel()] = True; keep |= out
        if not self.names or not hit.any() or out.sum() > n * MOST: return
        S = self.S = np.flatnonzero(keep); at = np.full(n, -1); at[S] = np.arange(len(S)); self.out = np.flatnonzero(out); self.row = at[self.out]; self.whole = q; self.at = at
        s = Part(p.name, p.V[S], at[T[t]], p.mats, None if p.mat is None else p.mat[t], N=None if p.N is None else p.N[S], Nk=None if p.Nk is None else p.Nk[S], weld=np.unique(weld[S], return_inverse=True)[1]); s.nform = getattr(p, "nform", False); s.nkeys = {}
        for k, (i, d) in turns.items():
            j = at[i]; m = j >= 0; o = np.argsort(j[m], kind="stable")
            if m.any(): s.nkeys[k] = j[m][o], np.asarray(d)[m][o]
            elif "*" in k: s.nkeys[k] = np.zeros(1, np.int64), np.zeros((1, 3))      # 届かない組も名前は残す。組の掛け方は、ほかの組の有無で決まる
        from .core.render import Shape
        self.part = s; self.shape = Shape(s, {"weld": s.weld}); self.vertices = r.mesh[p.name][1][S].copy(); self.seen = {}; self.extra = set(); self.ok = True
        cut = np.diff(self.out); w = np.sort(np.argsort(-cut, kind="stable")[:RUNS - 1]); w = w[cut[w] > 64]; a = np.r_[0, w + 1]; b = np.r_[w, len(self.out) - 1]; self.runs = [(int(self.out[i]), int(self.out[j]) + 1) for i, j in zip(a, b)]

    def key(self, k):
        """項目 k が、この範囲の点を動かすか。はじめて使うときに切り出す"""
        x = self.whole.part.keys[k]; now = self.seen.get(k)
        if now is None or now[0] is not x:
            v = x[self.S]; on = bool(np.abs(v).max(initial=0) > 1e-7) or k in self.part.nkeys; now = self.seen[k] = x, on
            if on: self.part.keys[k] = v
        return now[1]

    def run(self, r, w):
        """重み w の形を計算し、部品の点の並びへ書き戻して送る。計算できなければ False"""
        q = self.shape; b = live_shape_buffer(r); mesh, a = r.mesh[self.part.name]; use = {k: v for k, v in w.items() if self.key(k)}; q.register(use); normals, base = b.turns(q, w)
        if any(k is None for k, _ in normals): return False
        n = len(use) + len(normals)
        if n > len(b.ids): b.ids.resize(2 * n, refcheck=False); b.weights.resize(2 * n, refcheck=False)
        j = b.jobs[0]; j.shape, j.vertices, j.first, j.count, j.all, j.base, j.turns, j.both = q.h, self.vertices.ctypes.data, 0, len(use), 1, base, len(normals), bool(self.part.nform)
        for i, (k, v) in enumerate([*((q.keys[k][1], v) for k, v in use.items()), *normals]): b.ids[i], b.weights[i] = k, v
        b.apply(1, b.jobs, b.ids.ctypes.data, b.weights.ctypes.data); q.all = False
        for f in ("p", "n", "sn"): a[f][self.out] = self.vertices[f][self.row]
        for lo, hi in self.runs: r._upload(mesh, a, None, lo, hi)
        r.shape[self.part.name] = w; self.extra |= {k for k in w if k in self.names}; return True


def live_shape_buffer(r):
    b = getattr(r, "_live_shapes", None)
    if b is None or b.lib is not r.d: b = r._live_shapes = live_shape.Buffer(r.d)
    return b


def small(r, q):
    """部品 q の写し。使えない部品なら None"""
    o = getattr(q, "_small", None)
    if o is None: o = q._small = Small(r, q) if len(q.part.V) >= LEAST else False
    return o if o and o.ok else None


def ready(r, base):
    """読み込みのうちに写しを作っておく（はじめて表情が変わるコマで止まらないように）"""
    r._bind()
    if hasattr(r.d, "hp_live_shapes") and hasattr(r.d, "hp_normal_key"):
        for p in base.parts.values():
            if p.keys and p.name in r.mesh: small(r, r._shape(p))


def pose(r, base, D, P, root, weights, tolerance):
    """live_shape.pose と同じ。顔だけが変わった大きな部品は、写しで計算する"""
    can = live_pose.enabled and D.shape[1] == 1 and getattr(r, "partial_uploads", None) == "auto" and hasattr(r.d, "hp_live_shapes") and hasattr(r.d, "hp_normal_key") and getattr(r, "_submit_pose", None) is None
    if not can: return live_shape.pose(r, base, D, P, root, weights, tolerance)
    r._bind(); w = {k: float(np.ravel(v)[0]) for k, v in base.drive(D).items()}
    for k, v in (weights or {}).items(): w[k] = w.get(k, 0.) + float(v)
    active = [(k, v) for k, v in w.items() if abs(v) > 1e-4]; changes, whole = [], []
    for p in base.parts.values():
        if not p.keys or p.name not in r.mesh: continue
        now = {k: v for k, v in active if k in p.keys}; prev = r.shape.get(p.name, {})
        if now == prev: continue
        q = r._shape(p)
        if tolerance and prev and now and q.within(prev, now, tolerance): continue
        o = None if q.all else small(r, q)
        if o:
            body = lambda d: {k: v for k, v in d.items() if k not in o.names}; was, new = body(prev), body(now); still = was == new or bool(tolerance and was and new and q.within(was, new, tolerance))
            if still or o.extra - now.keys():      # 写しだけで掛けた項目が消えるコマは、体が動いていても先に写しで外す
                mix = {k: v if k in o.names else was[k] for k, v in now.items() if k in o.names or k in was} | {k: v for k, v in was.items() if k not in now}
                if o.run(r, mix) and still: continue
            o.extra = set()
        changes.append((q, now, *r.mesh[p.name]))
    if not tolerance: return r.pose(base, D, P, 0, root, weights, tolerance=tolerance)      # 寄りは、全部を今までどおりの精度で計算する
    r._posed = base
    if changes: live_shape.batch(r, changes)
    M = base.rig.matrices(D, P, 0, root); r.bones(M); return M
