# Copyright (c) 2026 Lida
"""髪と衣装で使う形の部品：厚みのある筒・板、面の切り分け、リボン。"""
import numpy as np
from ..core.geom import *


def frame_normals(P, closed):
    """(行,列,3) の点の並びの法線"""
    a = np.gradient(P, axis=0); b = np.roll(P, -1, 1) - np.roll(P, 1, 1) if closed else np.gradient(P, axis=1); n = np.cross(a, b); d = np.linalg.norm(n, axis=2, keepdims=True); m = d[..., 0] < 1e-14
    if m.any(): n[m] = n[~m].mean(0) if (~m).any() else [0, 0, 1]
    return unit(n)


def shell(P, th, closed=True, center=None, level=False):
    """点の並び → 厚み th の閉じた立体。戻り値 (点, 四角面, 行番号, 列番号, 内側か)。筒は軸 center (行,3) から外を表とする。level は厚みを軸へ向けて付ける（ひだの谷で内側の面が折り重ならない）"""
    n, m = P.shape[:2]; N = frame_normals(P, closed)
    if closed:
        c = P.mean(1, keepdims=True) if center is None else center[:, None]
        if (N * (P - c)).sum() < 0: N = -N
        if level: N = unit(P - c)
    th = np.broadcast_to(np.asarray(th, float), (n, m))[..., None]; Q = P - N * th if closed else P - N * th / 2; O = P if closed else P + N * th / 2
    A = grid_faces(n, m, closed); k = n * m; F = [A, A[:, [0, 3, 2, 1]] + k]       # 裏も表と同じ対角線で三角に割る。逆だと、ねじれた四角では薄い布の裏が表を突き抜ける
    if closed:
        j = np.arange(m); q = (j + 1) % m
        for r, f in ((0, False), (n - 1, True)): e = np.stack([r * m + j, r * m + q, r * m + q + k, r * m + j + k], 1); F.append(e if f else e[:, ::-1])
    else:
        E = np.r_[np.arange(m), np.arange(1, n) * m + m - 1, (n - 1) * m + np.arange(m - 2, -1, -1), np.arange(n - 2, 0, -1) * m]; G = np.roll(E, -1); F.append(np.stack([G, E, E + k, G + k], 1))
    V = np.r_[O.reshape(-1, 3), Q.reshape(-1, 3)]; F = np.concatenate(F); T, _ = tris(F); a, b, c = (V[T[:, i]] for i in range(3))
    if (a * np.cross(b, c)).sum() < 0: F = F[:, ::-1]
    r, c = np.divmod(np.arange(k), m); return V, F, np.r_[r, r], np.r_[c, c], np.r_[np.zeros(k, bool), np.ones(k, bool)]


def solid(P):
    """点の並び (行,列,3) → 両端をふさいだ中身のある立体。戻り値 (点, 三角)"""
    n, m = P.shape[:2]; j = np.arange(m); q = (j + 1) % m; k = n * m; V = np.r_[P.reshape(-1, 3), [P[0].mean(0), P[-1].mean(0)]]; T = np.r_[tris(grid_faces(n, m))[0], np.stack([0 * j + k, q, j], 1), np.stack([0 * j + k + 1, (n - 1) * m + j, (n - 1) * m + q], 1)]; a, b, c = (V[T[:, i]] - V.mean(0) for i in range(3)); return V, T if (a * np.cross(b, c)).sum() > 0 else T[:, ::-1]


def solid_quads(P):
    """solid(P) と同じ立体を、側面は四角面・両端の蓋は三角面（-1 パディングの (k,4)）で返す"""
    n, m = P.shape[:2]; j = np.arange(m); q = (j + 1) % m; k = n * m; V = np.r_[P.reshape(-1, 3), [P[0].mean(0), P[-1].mean(0)]]
    side = grid_faces(n, m).astype(np.int64); cap0 = np.stack([0 * j + k, q, j, -np.ones(m, np.int64)], 1); cap1 = np.stack([0 * j + k + 1, (n - 1) * m + j, (n - 1) * m + q, -np.ones(m, np.int64)], 1)
    F = np.concatenate([side, cap0, cap1]).astype(np.int64); T, _ = tris_mixed(F); a, b, c = (V[T[:, i]] - V.mean(0) for i in range(3))
    if (a * np.cross(b, c)).sum() < 0:
        isq = F[:, 3] >= 0; F[isq] = F[isq][:, [0, 3, 2, 1]]; F[~isq, :3] = F[~isq, :3][:, [0, 2, 1]]
    return V, F


def _pack_quads(F):
    """面配列を -1 パディングの (m,4) int64 配列へそろえる。5頂点以上が含まれれば None"""
    if isinstance(F, np.ndarray) and F.ndim == 2:
        if F.shape[1] == 4: return F.astype(np.int64, copy=True)
        if F.shape[1] == 3: return np.pad(F.astype(np.int64), ((0, 0), (0, 1)), constant_values=-1)
        return None
    F = list(F)
    if not F: return np.zeros((0, 4), np.int64)
    if max(len(f) for f in F) > 4: return None
    Q = np.full((len(F), 4), -1, np.int64)
    for i, f in enumerate(F): Q[i, :len(f)] = f
    return Q


def tris_mixed(F):
    """-1 パディング可の (m,4) 配列または通常配列 → (三角 (t,3), 元面番号 (t,))"""
    Q = _pack_quads(F)
    if Q is None: return tris(F)
    if not len(Q): return np.zeros((0, 3), np.int64), np.zeros(0, np.int64)
    isq = Q[:, 3] >= 0
    if isq.all(): return tris(Q)
    if not isq.any(): return Q[:, :3].astype(np.int64), np.arange(len(Q), dtype=np.int64)
    T, S = [], []
    for i in range(len(Q)):
        q = Q[i]
        if isq[i]: T.append((int(q[0]), int(q[1]), int(q[2]))); S.append(i); T.append((int(q[0]), int(q[2]), int(q[3]))); S.append(i)
        else: T.append((int(q[0]), int(q[1]), int(q[2]))); S.append(i)
    return np.array(T, np.int64).reshape(-1, 3), np.array(S, np.int64)


def keep_quads(Q, keep):
    """tris_mixed(Q) の展開順に対応した boolean マスク keep から、残った四角・三角面配列 (-1 パディング) を復元する"""
    Q = _pack_quads(Q)
    if Q is None or not len(Q): return np.zeros((0, 4), np.int64)
    keep = np.asarray(keep, bool); isq = Q[:, 3] >= 0; out = []; o = 0
    for i in range(len(Q)):
        q = Q[i]
        if isq[i]:
            k0, k1 = bool(keep[o]), bool(keep[o + 1]); o += 2
            if k0 and k1: out.append(q)
            elif k0: out.append(np.array([q[0], q[1], q[2], -1], np.int64))
            elif k1: out.append(np.array([q[0], q[2], q[3], -1], np.int64))
        else:
            if keep[o]: out.append(np.array([q[0], q[1], q[2], -1], np.int64))
            o += 1
    return np.array(out, np.int64).reshape(-1, 4) if out else np.zeros((0, 4), np.int64)


def _flat_mask(V, T, eps=1e-12):
    """面積 eps 超の三角のマスク"""
    a = np.linalg.norm(np.cross(V[T[:, 1]] - V[T[:, 0]], V[T[:, 2]] - V[T[:, 0]]), axis=1); return a > eps


def shell_part(name, P, th, mats, mi=0, closed=True, center=None, level=False, W=None, col=None):
    """shell() から四角面情報 Part.quads を保持した Part を作る共通関数"""
    V, F, r, c, inner = shell(P, th, closed, center, level); n, m = P.shape[:2]
    if np.isscalar(mi): fr = np.full(len(F), int(mi), int)
    else:
        mi = np.asarray(mi)
        if len(mi) == len(F): fr = mi
        elif closed: fr = np.r_[np.repeat(mi, m), np.repeat(mi, m), np.full(m, mi[0]), np.full(m, mi[-1])]
        else: fr = np.repeat(mi, m) if len(mi) == n - 1 else np.full(len(F), int(mi[0]), int)
    T, s = tris(F); keep = _flat_mask(V, T); T, mat = T[keep], fr[s][keep]; Q = keep_quads(F, keep)
    p = Part(name, V, T, list(mats), mat, quads=Q)
    if W is not None:
        k = n * m; p.W = {q: np.r_[w[:k], w[:k]] for q, w in ((q, np.asarray(w)) for q, w in (W(V) if callable(W) else W).items()) if np.max(w[:k]) > 0}
    if col is not None:
        q = np.asarray(col)[r, c] * np.where(inner, .72, 1.); p.col = np.repeat(q[:, None], 3, 1)
    return p


def drop_flat(V, T, *more, eps=1e-12):
    """面積 0 の三角を外す"""
    a = np.linalg.norm(np.cross(V[T[:, 1]] - V[T[:, 0]], V[T[:, 2]] - V[T[:, 0]]), axis=1); k = a > eps; return (T[k], *(x[k] for x in more))


def cut(V, T, A, f):
    """点の値 f が正の側だけを残す。境目は f=0 でまっすぐ切る。A は点に付く値 (n,k)"""
    f = np.where(np.abs(f) < 1e-9, 1e-9, f); s = f[T] > 0; c = s.sum(1); keep = T[c == 3]; new, nv, na, off = [keep], [], [], len(V)
    def edge(i, j):
        nonlocal off
        lo, hi = np.minimum(i, j), np.maximum(i, j); u, inv = np.unique(np.stack([lo, hi], 1), axis=0, return_inverse=True); t = (f[u[:, 0]] / (f[u[:, 0]] - f[u[:, 1]]))[:, None]; t = np.clip(t, 1e-4, 1 - 1e-4); nv.append(V[u[:, 0]] * (1 - t) + V[u[:, 1]] * t); na.append(A[u[:, 0]] * (1 - t) + A[u[:, 1]] * t); r = off + inv.ravel(); off += len(u); return r
    I, J, G = [], [], []
    for n in (1, 2):
        q = T[c == n]; z = s[c == n]
        if not len(q): continue
        k = np.argmax(z if n == 1 else ~z, 1); r = np.arange(len(q)); a, b, d = q[r, k], q[r, (k + 1) % 3], q[r, (k + 2) % 3]; G.append((n, a, b, d)); I += [a, a]; J += [b, d]
    if G:
        e = edge(np.concatenate(I), np.concatenate(J)); o = 0
        for n, a, b, d in G:
            x, y = e[o:o + len(a)], e[o + len(a):o + 2 * len(a)]; o += 2 * len(a)
            new += [np.stack([a, x, y], 1)] if n == 1 else [np.stack([x, b, d], 1), np.stack([x, d, y], 1)]
    V, A, T = np.concatenate([V, *nv]), np.concatenate([A, *na]), np.concatenate(new); use = np.unique(T); re = np.full(len(V), -1); re[use] = np.arange(len(use)); return V[use], re[T], A[use]


def sew(pieces, tol=2e-6):
    """切り分けた (点,三角,値) を1つに縫い合わせる。戻り値 (点, 三角, 値, 三角ごとの元の番号)"""
    V = np.concatenate([p[0] for p in pieces]); A = np.concatenate([p[2] for p in pieces]); o = np.cumsum([0] + [len(p[0]) for p in pieces]); T = np.concatenate([p[1] + a for p, a in zip(pieces, o)]); m = np.concatenate([np.full(len(p[1]), i) for i, p in enumerate(pieces)]); g = weld(V, tol); _, i = np.unique(g, return_index=True); T = g[T]; V, A = V[i], A[i]; k = (T[:, 0] != T[:, 1]) & (T[:, 1] != T[:, 2]) & (T[:, 0] != T[:, 2]); T, m = drop_flat(V, T[k], m[k]); return V, T, A, m


def rim(V, T, A, m, N, depth):
    """開いた縁を内側へ折り込む（布の厚みに見せる）"""
    E = np.concatenate([T[:, [0, 1]], T[:, [1, 2]], T[:, [2, 0]]]); q = np.tile(m, 3); k = E.min(1) * len(V) + E.max(1); u, i, c = np.unique(k, return_index=True, return_counts=True); i = i[c == 1]; E, q = E[i], q[i]; b = np.unique(E); re = np.full(len(V), -1); re[b] = np.arange(len(b)) + len(V); a, d = E[:, 0], E[:, 1]
    return np.r_[V, V[b] - N[b] * depth], np.r_[T, np.stack([d, a, re[a]], 1), np.stack([d, re[a], re[d]], 1)], np.r_[A, A[b]], np.r_[m, q, q], np.r_[N, N[b]]


def join(name, items, mats, W=None):
    """[(点, 面, 材質番号 または 面ごとの番号)] を1部品へ。四角面を含むときは Part.quads に引き継ぐ"""
    V, T, m, Q, o, has_quad = [], [], [], [], 0, False
    for v, f, k in items:
        fa = np.asarray(f) if isinstance(f, np.ndarray) else None
        q = _pack_quads(fa if fa is not None else f)
        if q is not None and (q[:, 3] >= 0).any(): has_quad = True
        t, s = tris_mixed(q if q is not None else f)
        V.append(v); T.append(t + o); m.append(np.full(len(t), k) if np.isscalar(k) else np.asarray(k)[s])
        if q is not None:
            qo = q.copy(); valid = qo >= 0; qo[valid] += o; Q.append(qo)
        else: Q.append(None)
        o += len(v)
    V, T, m = np.concatenate(V), np.concatenate(T), np.concatenate(m); keep = _flat_mask(V, T); T, m = T[keep], m[keep]
    quads = keep_quads(np.concatenate(Q), keep) if (has_quad and all(x is not None for x in Q)) else None
    return Part(name, V, T, list(mats), m, W=W or {}, quads=quads)


def ribbon(name, pos, out, size, color, bone, rest=None, tail=1., wide=1.):
    """蝶結び：左右の輪・結び目から垂れる2本・結び目。rest（Tree）を渡すと、その面の外へ乗せる"""
    x = unit(np.asarray(out, float)); s = unit(np.cross([0, 0, 1.], x)); u = np.cross(x, s); down = unit(np.array([0, 0, -1.]) - x * .0); items = []; t, w = np.linspace(0, 1, 19), np.linspace(-1, 1, 7); pos = np.asarray(pos, float)
    h_ = unit(x * [1, 1, 0])
    def put(P, th, loop=False):
        if rest is not None:   # 行ごとに同じだけ手前へ。ねじれ・しわは保つ
            d, _ = rest.ray(P + h_ * .25, -h_, .32); need = np.where(np.isfinite(d), .25 - d + .004, -1.).max(1); need = np.maximum(need, 0); need = np.maximum(need, need[::-1]) if loop else need; need = np.maximum(need, np.r_[need[1:], need[-1]]); need = np.maximum(need, np.r_[need[0], need[:-1]]); q = np.pad(need, 2, "edge"); need = (q[:-4] + 2 * q[1:-3] + 3 * q[2:-2] + 2 * q[3:-1] + q[4:]) / 9; P = P + h_ * np.minimum(need, .09)[:, None, None]
        items.append((*shell(P, th, False)[:2], 0))
    for sg in (1, -1):
        # 垂れ：結び目の中から始まり、少しひねれて落ちる。先は斜めの切り込み
        side = sg * (.05 + .50 * t ** .8) * size * wide; fall_ = size * 1.55 * tail * t; lift = size * (.05 + .10 * np.sin(np.pi * np.minimum(1, t * 1.6)) * (1 - t))
        C = pos + s * side[:, None] + down * fall_[:, None] + x * lift[:, None]; h = (.07 + .19 * ss(0, .55, t)) * size; tw = sg * .5 * np.sin(t * 2.6); dr = s * np.cos(tw)[:, None] + x * np.sin(tw)[:, None]; P = C[:, None] + dr[:, None] * (h[:, None] * w)[..., None]; P = P + down * (ss(.80, 1, t)[:, None] * (np.abs(w) - .5 + .25 * sg * w) * size * .26)[..., None]; put(P, .0022)
    for sg in (1, -1):
        # 輪：手前へ出て、外で折れて、奥を戻る
        a = t * np.pi; r = np.sin(a); C = pos + s * (sg * size * wide * r ** .60)[:, None] + x * (size * (.10 + .07 * np.cos(a) + .17 * np.cos(a) * r ** .5 + .10 * r))[:, None] + u * (size * (.20 * r - .10 * r ** 3))[:, None]; h = size * (.10 + .30 * r ** .8); pinch = 1 + .10 * np.cos(w * 9)[None] * (1 - r[:, None]); put(C[:, None] + u * (h[:, None] * w * pinch)[..., None] + x * ((1 - np.abs(w))[None] * .05 * size * r[:, None])[..., None], .0024, True)
    a, b = np.linspace(0, 2 * np.pi, 14, endpoint=False), np.linspace(.02, np.pi - .02, 9); K = pos + x * .10 * size + (s * (np.cos(a)[None] * np.sin(b)[:, None])[..., None] * .17 + u * np.cos(b)[:, None, None] * .22 + x * (np.sin(a)[None] * np.sin(b)[:, None])[..., None] * .17) * size; items.append((*solid_quads(K), 0))
    p = join(name, items, [Material("Halo Ribbon", tuple(lin(color)), "cloth", ink=.7, vcol=True)]); p.W = {bone: np.ones(len(p.V))}; d = (p.V - pos) @ x / size; p.col = np.repeat((.72 + .28 * ss(-.10, .14, d))[:, None], 3, 1); return p
