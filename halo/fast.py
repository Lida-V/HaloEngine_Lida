# Copyright (c) 2026 Lida
"""halo/poly.py の重い計算を、面ごとの繰り返しをやめてまとめて行う。結果は、1面ずつ計算したときと同じ（tests/fast_check.py）。"""
from itertools import chain
import numpy as np


def corners(F):
    """面の一覧 → 角ごとの点、面ごとの始まり、角の数"""
    n = np.fromiter(map(len, F), np.int64, len(F)); return np.fromiter(chain.from_iterable(F), np.int64, int(n.sum())), np.r_[0, np.cumsum(n)[:-1]].astype(np.int64), n


def cross_sum(V, F):
    """面ごとの、三角に分けた外積の合計（長さは面積の2倍）"""
    c, o, n = corners(F); R = np.zeros((len(F), 3))
    for k in np.unique(n):
        if k < 3: continue
        i = np.flatnonzero(n == k); P = V[c[o[i][:, None] + np.arange(k)]]; e = P[:, 1:] - P[:, :1]; a, b = e[:, :-1], e[:, 1:]; x = np.stack([a[..., 1] * b[..., 2] - a[..., 2] * b[..., 1], a[..., 2] * b[..., 0] - a[..., 0] * b[..., 2], a[..., 0] * b[..., 1] - a[..., 1] * b[..., 0]], -1); s = np.zeros((len(i), 3))
        for j in range(k - 2): s += x[:, j]
        R[i] = s
    return R


def length(v): return np.sqrt((v * v).sum(-1))
def normal(V, F): x = cross_sum(V, F) + 1e-30; return x / np.maximum(length(x), 1e-12)[:, None]


def center(V, F):
    c, o, n = corners(F); return np.stack([np.bincount(np.repeat(np.arange(len(F)), n), V[c, k], len(F)) for k in range(3)], 1) / np.maximum(n, 1)[:, None] if len(F) else np.zeros((0, 3))


def split(V, F, smooth):
    """smooth 度より折れた角で点を分ける → 点、面、元の点の番号、点ごとの向き。点の並びは、面を順に見て初めて出た順"""
    X = cross_sum(V, F); N = X + 1e-30; N = N / np.maximum(length(N), 1e-12)[:, None]; area = length(X); lim = np.cos(np.radians(smooth)) - 1e-9; c, o, n = corners(F); own = np.repeat(np.arange(len(F)), n); m = len(c)
    by = np.argsort(c, kind="stable"); cnt = np.bincount(c, minlength=len(V)); at = np.r_[0, np.cumsum(cnt)[:-1]]; S = np.zeros((m, 3)); step = 400000 // max(1, int(cnt.max(initial=1)))
    for a in range(0, m, max(step, 1)):      # 角ごとに、同じ点に集まる面を順に並べる
        q = np.arange(a, min(m, a + max(step, 1))); w = cnt[c[q]]; r = np.repeat(np.arange(len(q)), w); j = own[by[np.repeat(at[c[q]], w) + np.arange(len(r)) - np.repeat(np.r_[0, np.cumsum(w)[:-1]], w)]]; go = (N[j] * N[own[q]][r]).sum(1) >= lim; r, j = r[go], j[go]; y = N[j] * area[j, None]
        for k in range(3): S[q, k] = np.bincount(r, y[:, k], len(q))
    S = S + N[own] * 1e-12; S = S / np.maximum(length(S), 1e-12)[:, None]; key = np.c_[c, np.rint(S * 1000).astype(np.int64)]; order = np.lexsort(key.T[::-1]); z = key[order]; new = np.r_[True, (z[1:] != z[:-1]).any(1)] if m else np.zeros(0, bool); g = np.empty(m, np.int64); g[order] = np.cumsum(new) - 1; first = np.minimum.reduceat(order, np.flatnonzero(new)) if m else np.zeros(0, np.int64); rank = np.empty(len(first), np.int64); rank[np.argsort(first)] = np.arange(len(first)); first = np.sort(first); I = rank[g].tolist(); e = np.r_[o, m].tolist()
    return V[c[first]], [I[a:b] for a, b in zip(e[:-1], e[1:])], c[first], S[first]


def around(c, own, many):
    """角の一覧 c（点の番号）と、角ごとの面 own → 点ごとに、使っている面を角の順に並べた表 (面の並び, 点ごとの始まり, 点ごとの数)"""
    n = np.bincount(c, minlength=many); return own[np.argsort(c, kind="stable")], np.r_[0, np.cumsum(n)[:-1]].astype(np.int64), n


def spread(at, n):
    """始まり at・数 n の並びを、全部つないだ番号にする → (何番目の並びか, 番号)"""
    r = np.repeat(np.arange(len(n)), n); return r, np.asarray(at)[r] + np.arange(len(r)) - np.repeat(np.r_[0, np.cumsum(n)[:-1]].astype(np.int64) if len(n) else np.zeros(0, np.int64), n)


def bent_normals(points, faces, table, N, size, cos):
    """面 faces の角の点 points ごとに、同じ点を使う面のうち向きの差が cos 以上（なだらかにつながる）物の、面積の重みを付けた向き"""
    by, at, n = table; S = np.zeros((len(points), 3)); step = 400000 // max(1, int(n[points].max(initial=1)))
    for a in range(0, len(points), max(step, 1)):
        q = slice(a, a + max(step, 1)); r, j = spread(at[points[q]], n[points[q]]); j = by[j]; m = N[faces[q]][r]; go = N[j, 0] * m[:, 0] + N[j, 1] * m[:, 1] + N[j, 2] * m[:, 2] >= cos - 1e-9; r, j = r[go], j[go]
        for k in range(3): S[q, k] = np.bincount(r, N[j, k] * size[j], len(S[q]))
    S = S + N[faces] * 1e-12; return S / np.maximum(length(S), 1e-12)[:, None]


def first_rows(M):
    """同じ行をまとめる → (行ごとの番号, 番号ごとの最初の行)。番号は、初めて出た順"""
    if not len(M): return np.zeros(0, np.int64), np.zeros(0, np.int64)
    M = np.asarray(M, float) + 0.; o = np.lexsort(M.T[::-1]); z = M[o]; new = np.r_[True, (z[1:] != z[:-1]).any(1)]; g = np.empty(len(M), np.int64); g[o] = np.cumsum(new) - 1; first = np.minimum.reduceat(o, np.flatnonzero(new)); rank = np.empty(len(first), np.int64); rank[np.argsort(first)] = np.arange(len(first)); return rank[g], np.sort(first)


def hosts(F, F0, rows, many, X0, P, mat, mat0):
    """新しい面 F の1つずつに、値を読む元の面を決める：いちばん多くの点を共有し、材質が同じで、近い物。rows は点ごとの「元のどの点から受け継ぐか」(始まり, 番号)。P は点の、元の形の上での位置"""
    indptr, indices = rows; c, o, n = corners(F); own = np.repeat(np.arange(len(F)), n); r, k = spread(indptr[c], np.diff(indptr)[c]); pair = np.unique(own[r] * many + indices[k]); f, p = pair // many, pair % many
    c0, _, n0 = corners(F0); by, at, m = around(c0, np.repeat(np.arange(len(F0)), n0), many); r, j = spread(at[p], m[p]); q, hit = np.unique(f[r] * len(F0) + by[j], return_counts=True); f, j = q // len(F0), q % len(F0); best = np.zeros(len(F), np.int64); np.maximum.at(best, f, hit)
    if (best == 0).any(): raise ValueError("元の面とつながらない面があります")
    k = hit == best[f]; f, j = f[k], j[k]; tie = np.bincount(f, minlength=len(F)) > 1; d = np.zeros(len(f)); k = tie[f]
    if k.any(): C = np.stack([np.bincount(own, P[c, a], len(F)) for a in range(3)], 1) / n[:, None]; Z = center(X0, F0); d[k] = ((Z[j[k]] - C[f[k]]) ** 2).sum(1)
    q = np.lexsort((j, d, mat0[j] != mat[f], f)); f, j = f[q], j[q]; out = np.empty(len(F), np.int64); k = np.r_[True, f[1:] != f[:-1]]; out[f[k]] = j[k]; return out


def rim(F):
    """1枚の面だけが使う辺 → [(面, 角), …]（面を順に見た並び）"""
    c, o, n = corners(F); own = np.repeat(np.arange(len(F)), n); b = c[np.where(np.arange(len(c)) + 1 < np.repeat(o + n, n), np.arange(len(c)) + 1, np.repeat(o, n))] if len(c) else c; k = np.minimum(c, b) * (int(c.max(initial=0)) + 1) + np.maximum(c, b); _, first, m = np.unique(k, return_index=True, return_counts=True); i = np.sort(first[m == 1]); return list(zip(own[i].tolist(), (i - o[own[i]]).tolist()))


def match(F, m, F0, m0):
    """面 F の1枚ずつに、同じ点を同じ向きで使い、材質も同じ面 F0 の番号を割り当てる（無ければ -1）。何枚も重なっている面は、並んでいる順に1枚ずつ"""
    out = np.full(len(F), -1, np.int64); n, n0 = (np.fromiter(map(len, x), np.int64, len(x)) for x in (F, F0))
    for k in np.unique(n):
        i, j = np.flatnonzero(n == k), np.flatnonzero(n0 == k)
        if not k or not len(j): continue
        A = np.array([F[a] for a in i.tolist()] + [F0[a] for a in j.tolist()], np.int64); A = np.take_along_axis(A, (A.argmin(1)[:, None] + np.arange(k)) % k, 1); g, _ = first_rows(np.c_[A, np.r_[np.asarray(m, float)[i], np.asarray(m0, float)[j]]]); o = np.argsort(g, kind="stable"); s = g[o]; at = np.flatnonzero(np.r_[True, s[1:] != s[:-1]])
        new = o < len(i); turn = np.cumsum(new) - 1; turn -= np.repeat(np.r_[0, np.cumsum(new)][at], np.diff(np.r_[at, len(o)])); r = np.cumsum(~new) - 1; r -= np.repeat(np.r_[0, np.cumsum(~new)][at], np.diff(np.r_[at, len(o)]))      # 同じ面の中で、何枚目か
        w = int(max(turn.max(initial=0), r.max(initial=0))) + 1; a, b = s[new] * w + turn[new], s[~new] * w + r[~new]; q = np.minimum(np.searchsorted(b, a), len(b) - 1); hit = b[q] == a; out[i[o[new][hit]]] = j[o[~new][q[hit]] - len(i)]
    return out


def crowded(F):
    """3枚以上の面が集まる辺 → [((小,大), [(面, 角), …]), …]（面を順に見て初めて出た順）"""
    c, o, n = corners(F)
    if not len(c): return []
    own = np.repeat(np.arange(len(F)), n); i = np.arange(len(c)); b = c[np.where(i + 1 < np.repeat(o + n, n), np.minimum(i + 1, len(c) - 1), np.repeat(o, n))]; lo, hi = np.minimum(c, b), np.maximum(c, b); k = lo * (int(c.max()) + 1) + hi; u, g, m = np.unique(k, return_inverse=True, return_counts=True); g = g.ravel(); j = np.flatnonzero(m[g] > 2); d = {}
    for x in j.tolist(): d.setdefault((int(lo[x]), int(hi[x])), []).append((int(own[x]), int(x - o[own[x]])))
    return list(d.items())
