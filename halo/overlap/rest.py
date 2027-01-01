# Copyright (c) 2026 Lida
"""立ち姿の重なりをほどく。S = {名前: [点, 面]} の点を書き換える。still の布は動かさない"""
from concurrent.futures import ThreadPoolExecutor
import numpy as np
from scipy.sparse import coo_matrix
from ..core.geom import Tree
from ..quality.cross import crossing
from .sheet import normal


def cross(A, B=None): return crossing(A[0], A[1], GA=A[1]) if B is None else crossing(A[0], A[1], B[0], B[1])


def pairs(S, still=()):
    """調べる組。動かさない布どうしは直せないので外す"""
    K = list(S); return [(a, c) for i, a in enumerate(K) for c in K[i:] if not (a in still and c in still)]


def left(S, still=()):
    """→ {(布, 布): (交わる面の組, 交線の長さ mm, 深さ mm)}"""
    L = pairs(S, still)
    with ThreadPoolExecutor(3) as e: Q = list(e.map(lambda x: cross(S[x[0]], None if x[0] == x[1] else S[x[1]]), L))
    return {x: (len(q["i"]), float(q["length"].sum() * 1000), float(q["depth"].max() * 1000)) for x, q in zip(L, Q) if len(q["i"])}


def smoother(V, T):
    m = len(V); i, j = np.r_[T[:, 0], T[:, 1], T[:, 2]], np.r_[T[:, 1], T[:, 2], T[:, 0]]; w = 1 / np.maximum(np.linalg.norm(V[i] - V[j], axis=1), 1e-4); A = coo_matrix((np.r_[w, w], (np.r_[i, j], np.r_[j, i])), (m, m)).tocsr(); return A.multiply(1 / np.maximum(np.asarray(A.sum(1)), 1e-20)).tocsr()


def order(S, inner, outer, axis, still=(), gap=.0008, reach=.012, rounds=60, L=None):
    """前後が場所ごとに入れ替わっている2枚を、inner が内・outer が外にそろえる。動かせる側を、なめらかに動かす"""
    L = L or {n: smoother(*S[n]) for n in (inner, outer) if n not in still}; share = {n: 0. if n in still else 1. if still and (inner in still or outer in still) else .5 for n in (inner, outer)}
    for r in range(rounds):
        N = {n: normal(*S[n]) for n in (inner, outer)}; most = 0
        for x, y, g in ((inner, outer, -1.), (outer, inner, 1.)):      # g：x が外なら 1
            c, f = Tree(*S[y]).near(S[x][0])[:2]; n = N[y][S[y][1][f]].mean(1); n /= np.maximum(np.linalg.norm(n, axis=1), 1e-20)[:, None]; n = n * np.sign((n * axis.outward(c)).sum(1))[:, None]
            d = S[x][0] - c; q = (d * n).sum(1) * g; l = np.linalg.norm(d, axis=1); ok = (l < reach) & (abs(q) > .5 * l) & (q < gap)
            if x in still: continue
            most = max(most, int(ok.sum())); D = np.zeros_like(d); D[ok] = (n * (g * (gap - q) * share[x])[:, None])[ok]
            for _ in range(3): D = np.where(ok[:, None], D, L[x] @ D)
            S[x][0] = S[x][0] + D * .7
        if not most: break
    return most


def finish(S, inner, outer, axis, still=(), rounds=40):
    """最後に残った組のまわりだけを、隣の平均へ寄せてから、内外の順へ離す"""
    L = {n: smoother(*S[n]) for n in (inner, outer) if n not in still}
    for r in range(rounds):
        q = cross(S[inner], S[outer]); n0 = len(q["i"])
        for n, k in ((inner, "i"), (outer, "j")):
            if n in still: continue
            V, T = S[n]; e = np.vstack([T[:, [0, 1]], T[:, [1, 2]], T[:, [2, 0]]]); c = cross(S[n]); n0 += len(c["i"]); hot = np.zeros(len(V), bool); hot[T[q[k]].ravel()] = hot[T[c["i"]].ravel()] = hot[T[c["j"]].ravel()] = True
            for _ in range(1 + r // 12): h = hot.copy(); h[e[hot[e[:, 0]], 1]] = True; h[e[hot[e[:, 1]], 0]] = True; hot = h
            a, b = np.r_[e[:, 0], e[:, 1]], np.r_[e[:, 1], e[:, 0]]; m = np.stack([np.bincount(a, V[b, x], len(V)) for x in range(3)], 1) / np.maximum(np.bincount(a, minlength=len(V)), 1)[:, None]; S[n][0] = np.where(hot[:, None], V * .6 + m * .4, V)
        if not n0: return 0
        order(S, inner, outer, axis, still, gap=.0012, rounds=1, L=L)
    return n0


def push(S, still=(), rounds=41):
    """交わった面の組を、はみ出しの小さい側へ少しずつ離す（前後の順が決まっていない組にも効く）"""
    every = pairs(S, still); live = every
    for r in range(rounds):
        D = {n: np.zeros_like(S[n][0]) for n in S}; C = {n: np.zeros(len(S[n][0])) for n in S}; hot = []; n0 = 0
        for a, c in live:
            q = cross(S[a]) if a == c else cross(S[a], S[c])
            if not len(q["i"]): continue
            hot.append((a, c)); n0 += len(q["i"])
            for (x, i), (y, j) in (((a, q["i"]), (c, q["j"])), ((c, q["j"]), (a, q["i"]))):
                P, Q = S[x][0][S[x][1][i]], S[y][0][S[y][1][j]]; n = np.cross(Q[:, 1] - Q[:, 0], Q[:, 2] - Q[:, 0]); n /= np.maximum(np.linalg.norm(n, axis=1), 1e-20)[:, None]; s = np.einsum("fvj,fj->fv", P - Q[:, :1], n); up, dn = s.max(1), -s.min(1); g = np.where(up >= dn, 1., -1.); d = np.minimum(np.minimum(up, dn), .002) * .5 + 1e-4
                for v in range(3): bad = s[:, v] * g < 1e-4; np.add.at(D[x], S[x][1][i][bad, v], (n * (g * d)[:, None])[bad]); np.add.at(C[x], S[x][1][i][bad, v], 1)
        for n in S:
            if n not in still: S[n][0] = S[n][0] + D[n] / np.maximum(C[n], 1)[:, None]
        if not hot and live is every: return 0
        live = every if not hot or r % 10 == 0 else hot
    return n0


def untie(S, order_, axis, still=(), loose=(), rounds=6, far=.04, say=lambda *_: None):
    """→ 残った組 {(布, 布): (組, mm, 深さ mm)}。loose は、動きの計算では動かさない布。その布どうしが残っても解けるので、ほかが無くなれば終える。
    2周続けて減らないか、布が far（m）より動いたら、形が変わる前にやめる"""
    rest = left(S, still); open_ = lambda: sum(v[0] for (a, c), v in rest.items() if not (a in loose and c in loose)); V0 = {n: S[n][0].copy() for n in S}; best, stuck = open_(), 0
    for r in range(rounds):
        if not rest or r and not open_(): break
        for a, c in order_: order(S, a, c, axis, still)
        push(S, still)
        for a, c in order_: finish(S, a, c, axis, still)
        rest = left(S, still); n = open_(); most = max(float(np.linalg.norm(S[k][0] - V0[k], axis=1).max()) for k in S); say(f"ほどく {r + 1} 周目 残り {n} 組、動かさない布どうし {sum(v[0] for v in rest.values()) - n} 組、動き 最大 {most * 1000:.0f} mm")
        stuck = 0 if n < best else stuck + 1; best = min(best, n)
        if n and (stuck > 1 or most > far): break
    return rest
