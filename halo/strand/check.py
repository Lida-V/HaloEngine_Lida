# Copyright (c) 2026 Lida
"""房の検査。どれも 0 が合格。"""
import numpy as np
from ..core.geom import tris, unit


def topology(V, F):
    """面の一覧だけで調べる：開いた辺・3 枚以上の辺・向きの食い違い・つぶれた三角"""
    e = np.r_[F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 3]], F[:, [3, 0]]].astype(np.int64); N = len(V); u, c = np.unique(np.sort(e, 1) @ [N, 1], return_counts=True); d, k = np.unique(e @ [N, 1], return_counts=True); T, _ = tris(F); ar = np.linalg.norm(np.cross(V[T[:, 1]] - V[T[:, 0]], V[T[:, 2]] - V[T[:, 0]]), axis=1) / 2
    return dict(open=int((c == 1).sum()), nonmanifold=int((c > 2).sum()), winding=int((k > 1).sum()), zero=int((ar < 1e-13).sum()), euler=int(N - len(u) + len(F)))


def flipped(q):
    """断面の辺から見た外側と逆を向いた三角の数。断面の回る向き・ふた・体積の符号も見る"""
    T, src = tris(q.F); a, b, c = (q.V[T[:, i]] for i in range(3)); n = np.cross(b - a, c - a); g = q.grid(); e = np.roll(g, -1, 1) - g; o = np.cross(e, q.T[:, None]); area = np.einsum("nmi,ni->n", np.cross(g - q.path[:, None], np.roll(g, -1, 1) - q.path[:, None]), q.T); k = q.m // 2 - 1; side = (o[:-1] + o[1:]).reshape(-1, 3); ref = np.r_[side, np.repeat([-q.T[0], q.T[-1]], k, 0)]
    return int(((n * ref[src]).sum(1) <= 0).sum()) + int((area <= 0).sum()) + (len(T) if (a * np.cross(b, c)).sum() <= 0 else 0)


def crossing(V, T, eps=1e-9):
    """点を共有しない「辺 × 三角」の交差の数（X軸ソートによる枝刈り）"""
    E = np.unique(np.sort(np.r_[T[:, [0, 1]], T[:, [1, 2]], T[:, [2, 0]]], 1), axis=0); a, b = V[E[:, 0]], V[E[:, 1]]; P = V[T]; lo, hi = P.min(1) - eps, P.max(1) + eps; el, eh = np.minimum(a, b) - eps, np.maximum(a, b) + eps
    ot = np.argsort(lo[:, 0]); lo, hi, P, Ts = lo[ot], hi[ot], P[ot], T[ot]; hmax = np.maximum.accumulate(hi[:, 0])
    I, J = [], []
    # 各辺の X 範囲と重なり得る三角形だけ取り出す
    end_idx = np.searchsorted(lo[:, 0], eh[:, 0], side="right")
    beg_idx = np.searchsorted(hmax, el[:, 0], side="left")
    for ei in range(len(E)):
        s0, s1 = beg_idx[ei], end_idx[ei]
        if s0 >= s1: continue
        hh = hi[s0:s1]; ll = lo[s0:s1]
        m = (hh[:, 0] >= el[ei, 0]) & (ll[:, 1] <= eh[ei, 1]) & (hh[:, 1] >= el[ei, 1]) & (ll[:, 2] <= eh[ei, 2]) & (hh[:, 2] >= el[ei, 2])
        if m.any():
            jj = np.flatnonzero(m) + s0
            I.append(np.full(len(jj), ei, np.int32)); J.append(jj.astype(np.int32))
    if not I: return 0
    i, j = np.concatenate(I), np.concatenate(J); k = (Ts[j][:, :, None] != E[i][:, None]).all((1, 2)); i, j = i[k], j[k]
    if not len(i): return 0
    d = b[i] - a[i]; p = P[j]; e1, e2 = p[:, 1] - p[:, 0], p[:, 2] - p[:, 0]; h = np.cross(d, e2); D = (e1 * h).sum(1); ok = np.abs(D) > 1e-20; D = np.where(ok, D, 1); s = a[i] - p[:, 0]; u = (s * h).sum(1) / D; r = np.cross(s, e1); v = (d * r).sum(1) / D; t = (e2 * r).sum(1) / D
    return int((ok & (u >= -eps) & (v >= -eps) & (u + v <= 1 + eps) & (t >= -eps) & (t <= 1 + eps)).sum())


def uv(part):
    """裏返った UV の三角、0〜1 の外の点、房どうしの列の重なり"""
    a, b, c = (part.uv[part.T[:, i]] for i in range(3)); d, e = b - a, c - a; z = d[:, 0] * e[:, 1] - d[:, 1] * e[:, 0]; k = part.own; lo = np.array([part.uv[k == i].min(0) for i in range(k.max() + 1)]); hi = np.array([part.uv[k == i].max(0) for i in range(k.max() + 1)]); o = ((lo[:, None] < hi[None]) & (hi[:, None] > lo[None])).all(2); return dict(flipped=int((z <= 0).sum()), outside=int(((part.uv < 0) | (part.uv > 1)).sum()), overlap=int(np.triu(o, 1).sum()))


def report(st, head=None):
    S = st.doc["settings"]; out = {}
    for q in st.locks:
        r = topology(q.V, q.F); r["flipped"] = flipped(q); r["self"] = crossing(q.V, tris(q.F)[0]); r["quads"] = len(q.F); r["pushed_mm"] = round(q.pushed * 1000, 2)
        if head is not None: d = head.depth(q.grid()).max(1); s = np.linspace(0, q.length, q.n); r["in_head"] = int((d[s >= S["root_free"]] > 1e-4).sum())
        out[q.id] = r
    return out


def ok(rep): return all(r["open"] == r["nonmanifold"] == r["winding"] == r["zero"] == r["flipped"] == r["self"] == r.get("in_head", 0) == 0 and r["euler"] == 2 for r in rep.values())


def steps(q):
    """隣り合う側面の面積比（大きい方 ÷ 小さい方）→ (長さ方向 (輪-2,周), 周の方向 (輪-1,周))"""
    g = q.grid(); h = np.roll(g, -1, 1); a, b, c, d = g[:-1], h[:-1], h[1:], g[1:]; A = (np.linalg.norm(np.cross(b - a, c - a), axis=2) + np.linalg.norm(np.cross(c - a, d - a), axis=2)) / 2; r = lambda x, y: np.maximum(x, y) / np.maximum(np.minimum(x, y), 1e-18); return r(A[1:], A[:-1]), r(A, np.roll(A, -1, 1))
