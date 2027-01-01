# Copyright (c) 2026 Lida
"""足の付け根の線。前は腰骨の下から股へ下りる斜めの線、後ろはお尻と ももの境目の折れ目を、1本の輪でつなぐ。
網目の輪（足を一周する、いちばん上の辺の並び）を面に沿ってこの線へ滑らせ、前には浅いくぼみを付けて、おなかと ももを分ける。
outline.json の groin に書く。試験は tests/bodyfit_check.py groin

  {"groin": {"depth": 4, "line": [[1.4, 0.8], [4, 3.6], [6.4, 6.5], [9.5, 9.3], [12, 11]]}}
    depth   前のくぼみの深さ mm（0〜8。0 なら網目だけを沿わせる）
    line    前の線 [体のまん中からの距離 cm, 股の底からの高さ cm]。内から外へ。省くと、体の大きさに合わせた標準の線"""
from collections import defaultdict
import numpy as np
from scipy.interpolate import PchipInterpolator
from scipy.sparse import coo_matrix, diags
from scipy.sparse.linalg import splu

LINE = [[1.4, .8], [4., 3.6], [6.4, 6.5], [9.5, 9.3], [12., 11.]]      # 太ももの骨の長さ 38cm・付け根の関節の幅 8.5cm の体での値
DEEP = 8.
ss = lambda a, b, x: (lambda t: t * t * (3 - 2 * t))(np.clip((np.asarray(x, float) - a) / (b - a), 0, 1))


def validate(q):
    if not isinstance(q, dict) or set(q) - {"depth", "line"}: raise ValueError("outline の groin に書けるのは depth・line です")
    d = q.get("depth", 4)
    if isinstance(d, bool) or not isinstance(d, (int, float)) or not 0 <= d <= DEEP: raise ValueError(f"outline の groin.depth は 0〜{DEEP:.0f}mm です（今 {d}）")
    if "line" in q:
        try: L = np.asarray(q["line"], float)
        except (TypeError, ValueError): L = np.zeros(0)
        if L.ndim != 2 or L.shape[1] != 2 or len(L) < 3 or not np.isfinite(L).all() or (np.diff(L[:, 0]) <= 0).any() or (np.diff(L[:, 1]) <= 0).any(): raise ValueError("outline の groin.line は、内から外へ、だんだん高くなる [まん中からの距離 cm, 股の底からの高さ cm] を3つ以上です")
    return q


def ring(p, side):
    """足を一周する辺の輪のうち、いちばん上の物（溶接番号の並び）。股の内側から、前 → 外 → 後ろの順。無ければ None"""
    if p.quads is None: return None
    g = p.weld if p.weld is not None else np.arange(len(p.V)); R = np.zeros((g.max() + 1, 3)); R[g] = p.V * [1, side, 1]; w = np.zeros(len(R)); w[g] = sum((np.asarray(v, float) for n, v in p.W.items() if n == "Pelvis" or n.startswith("UpperLeg")), np.zeros(len(p.V)))
    Q = g[np.asarray(p.quads)]; Q = Q[(w[Q] > .3).all(1) & (R[Q, 1] > -.004).all(1)]; nb, fa = defaultdict(set), defaultdict(set); fs = [frozenset(f) for f in Q.tolist()]
    for j, f in enumerate(Q.tolist()):
        for i in range(4): a, c = f[i], f[(i + 1) % 4]; nb[a].add(c); nb[c].add(a); fa[a].add(j)
    x0, y0 = np.median(R[np.unique(Q)][:, :2], 0); best, seen = None, set()
    near = [a for a in nb if R[a, 0] > x0 and abs(R[a, 1] - y0) < .02]
    for a in near:
        for c in nb[a]:
            if R[c, 1] <= R[a, 1] or abs(R[c, 1] - R[a, 1]) < abs(R[c, 2] - R[a, 2]): continue
            o = [a, c]
            while len(o) < 400 and len(nb[o[-1]]) == 4:
                bad = set().union(*(fs[j] for j in fa[o[-1]] if o[-2] in fs[j])); n = [x for x in nb[o[-1]] if x not in bad]
                if len(n) != 1: break
                if n[0] == o[0]:
                    X = R[o]; k = frozenset(o); inner = X[X[:, 1].argmin()]
                    if k not in seen and np.ptp(X[:, 1]) > .06 and X[:, 1].min() < .02 and X[:, 2].min() > inner[2] - .06 and (best is None or X[:, 2].mean() > R[best, 2].mean()) and np.degrees(np.arctan2(np.ptp(X[:, 2]), np.ptp(X[:, 1]))) < 55 and inner[2] < np.median(X[:, 2]): best = o
                    seen.add(k); break
                o.append(n[0])
    if best is None: return None
    i = int(R[best, 1].argmin()); o = best[i:] + best[:i]; return np.array(o if R[o[len(o) // 6], 0] > R[o[-len(o) // 6], 0] else [o[0]] + o[:0:-1])


def crotch(p):
    """股の底の高さ m"""
    w = np.asarray(p.W.get("Pelvis", np.zeros(len(p.V))), float) + sum((np.asarray(v, float) for n, v in p.W.items() if n.startswith("UpperLeg")), np.zeros(len(p.V))); m = (np.abs(p.V[:, 1]) < .003) & (w > .4); return float(p.V[m, 2].min()) if m.any() else None


def folds(tree, Y, z0, s):
    """後ろの折れ目の高さ（左右の位置 Y ごと）。面がいちばん強くくぼむ所。はっきりしなければ nan"""
    Z = np.arange(z0 - .06 * s, z0 + .035 * s, .0015); out = []
    for y in Y:
        x = np.array(tree.ray(np.c_[np.full(len(Z), -.5), np.full(len(Z), y), Z], np.tile([1., 0, 0], (len(Z), 1)), .8)[0], float); n = 6; c = np.full(len(Z), np.nan); c[n:-n] = (x[2 * n:] + x[:-2 * n]) / 2 - x[n:-n]; k = np.nanargmin(c) if np.isfinite(c).any() else 0; out.append(Z[k] if np.isfinite(c[k]) and c[k] < -.0004 else np.nan)
    return np.array(out)


def goal(b, p, side, q, tree):
    """輪の点が行く先（溶接番号, 今の位置, 行き先, 前の線の強さ 0〜1）"""
    o = ring(p, side)
    if o is None: return None
    g = p.weld if p.weld is not None else np.arange(len(p.V)); R = np.zeros((g.max() + 1, 3)); R[g] = p.V; X = R[o] * [1, side, 1]; r = b.rig; h, k = (r.H[r.i[n]] for n in ("UpperLeg.L", "LowerLeg.L")); s = float(np.linalg.norm(h - k)) / .38; w = abs(float(h[1])) / .085; cr = crotch(p)
    if cr is None: return None
    L = np.asarray(q["line"], float) / 100 if "line" in q else np.asarray(LINE) / 100 * [w, s]; out = int(X[:, 1].argmax()); n = len(o); T = X.copy(); y = X[:, 1]
    top = L[-1, 1] + cr; front = np.arange(n) <= out; z = PchipInterpolator(L[:, 0], L[:, 1] + cr)(np.clip(y, L[0, 0], L[-1, 0])); on = front & (y >= L[0, 0] * .5) & (y <= L[-1, 0]) & (X[:, 0] > h[0]); go = ss(L[0, 0] * .5, L[0, 0] * 1.6, y); T[on, 2] = (X[:, 2] + (z - X[:, 2]) * go)[on]
    last = int(np.flatnonzero(on)[-1]) if on.any() else out; back = (np.arange(n) > out) & (y > L[0, 0]) & (X[:, 0] < h[0]); f = np.full(n, np.nan); f[back] = folds(tree, side * y[back], float(np.median(X[back, 2])), s); f[y > .105 * w] = np.nan; ok = np.flatnonzero(np.isfinite(f))
    if len(ok) >= 4:
        c = np.polyfit(y[ok], f[ok], 2); c = np.polyfit(y[ok], f[ok], 2, w=1 / (1 + (np.abs(np.polyval(c, y[ok]) - f[ok]) / .002) ** 2)); f[ok] = np.polyval(c, y[ok]); T[ok, 2] = f[ok]; far = ok[0]; tail = np.arange(ok[-1] + 1, n); T[tail, 2] += (f[ok[-1]] - X[ok[-1], 2]) * (1 - ss(0, len(tail) + 1, np.arange(1, len(tail) + 1)))
    else: far = min(n - 1, out + (n - out) // 2)
    arc = np.r_[0, np.cumsum(np.linalg.norm(np.diff(X, axis=0), axis=1))]; m = np.arange(last + 1, far); t = ss(arc[last], arc[far], arc[m]); T[m, 2] = X[m, 2] + (T[last, 2] - X[last, 2]) * (1 - t) + (T[far, 2] - X[far, 2]) * t
    e = T[:, 2] - X[:, 2]; hold = y < L[0, 0] * .6
    for _ in range(5): e = np.where(hold, e, .5 * e + .25 * (np.roll(e, 1) + np.roll(e, -1)))
    T[:, 2] = X[:, 2] + e
    deep = np.where(on, ss(L[0, 0] * .6, L[0, 0] * 2.2, y) * (1 - ss(L[-1, 0] * .5, L[-1, 0] * .9, y)), 0.); return o, R[o], T * [1, side, 1], deep, s, top


def path(b, p, side, q, tree):
    """輪の無い網目（四角の情報が無い体）で、前の線が通る面の上の点と、くぼみの強さ、体の大きさ。付けられなければ None"""
    r = b.rig; h, k = (r.H[r.i[n]] for n in ("UpperLeg.L", "LowerLeg.L")); s = float(np.linalg.norm(h - k)) / .38; w = abs(float(h[1])) / .085; cr = crotch(p)
    if cr is None: return None
    L = np.asarray(q["line"], float) / 100 if "line" in q else np.asarray(LINE) / 100 * [w, s]; y = np.linspace(L[0, 0], L[-1, 0], 40); z = PchipInterpolator(L[:, 0], L[:, 1] + cr)(y); x = .5 - np.array(tree.ray(np.c_[np.full(40, .5), side * y, z], np.tile([-1., 0, 0], (40, 1)), .8)[0], float); ok = np.isfinite(x) & (x > h[0])
    return (np.c_[x, side * y, z][ok], (ss(L[0, 0] * .6, L[0, 0] * 2.2, y) * (1 - ss(L[-1, 0] * .5, L[-1, 0] * .9, y)))[ok], s) if ok.sum() > 20 else None


def apply(b, q, bodies):
    """面に沿って輪を滑らせ、前にくぼみを付ける。戻り値は {部品名: 滑らせた輪の数}（0 は、輪が無いのでくぼみだけ）"""
    from ..core.geom import Tree
    from .outline import _resettle
    done = {}
    for p in bodies:
        tree = Tree(p.V, p.T); G = [x for x in (goal(b, p, sd, q, tree) for sd in (1, -1)) if x is not None]
        d = float(q.get("depth", 4)) / 1000
        if not G:
            F = [x for x in (path(b, p, sd, q, tree) for sd in (1, -1)) if x is not None]
            if F: done[p.name] = 0; d and groove(p, [x[:2] for x in F], d, F[0][2])
            continue
        g = p.weld if p.weld is not None else np.arange(len(p.V)); N = g.max() + 1; R = np.zeros((N, 3)); R[g] = p.V; s = G[0][4]; mid = float(np.mean([x[1][:, 2].mean() for x in G])); V = np.asarray(p.V, float).copy()
        free = np.zeros(N, bool); w = sum((np.asarray(v, float) for n, v in p.W.items() if n in ("Pelvis", "Spine") or n.startswith("UpperLeg")), np.zeros(len(V))); free[g[(w > .5) & (np.abs(V[:, 2] - mid) < .13 * s)]] = True
        D = np.zeros((N, 3)); fix = ~free
        for o, X, T, *_ in G: D[o] = T - X; fix[o] = True
        E = np.concatenate([p.quads[:, [i, (i + 1) % 4]] for i in range(4)]) if p.quads is not None else np.concatenate([p.T[:, [i, (i + 1) % 3]] for i in range(3)]); E = np.unique(np.sort(g[E], 1), axis=0); E = E[E[:, 0] != E[:, 1]]; A = coo_matrix((np.ones(len(E)), (E[:, 0], E[:, 1])), (N, N)).tocsr(); A = A + A.T; i = np.flatnonzero(~fix); M = (diags(np.asarray(A.sum(1)).ravel()) - A).tocsr(); D[i] = splu(M[i][:, i].tocsc()).solve(-(M[i][:, np.flatnonzero(fix)] @ D[fix])); D[np.abs(R[:, 1]) < 1e-6, 1] = 0
        Y = R + D; go = np.abs(D).max(1) > 1e-6; Y[go] = tree.near(Y[go])[0]; Y = even(Y, A, tree, fix, np.concatenate([x[0] for x in G]), free, mid, s); Y[:, 1] = np.where(np.abs(R[:, 1]) < 1e-6, R[:, 1], Y[:, 1]); V = np.where((np.abs(Y - R).max(1) > 1e-6)[g][:, None], Y[g], V)
        if p.keys: _resettle(p, V)
        p.V = V.astype(p.V.dtype); R[g] = V; done[p.name] = len(G)
        if d: groove(p, [(R[x[0]][x[3] > 0], x[3][x[3] > 0]) for x in G], d, s)
    if not done: raise ValueError("outline の groin を付けられる肌がありません（腰まわりの肌が服に隠れて外されています）")
    return done


def even(Y, A, tree, fix, lines, free, mid, s, times=40):
    """お尻の四角の大きさをそろえる。輪（付け根の線）・まん中の谷・前は動かさず、面の上だけを滑らせる"""
    dg = np.maximum(np.asarray(A.sum(1)).ravel(), 1); hold = np.zeros(len(Y), bool); hold[lines] = True; w = np.where(free & ~hold, ss(.012 * s, .04 * s, np.abs(Y[:, 1])) * (1 - ss(-.02 * s, .03 * s, Y[:, 0])) * (1 - ss(.05 * s, .11 * s, np.abs(Y[:, 2] - mid - .02 * s))), 0.); i = np.flatnonzero(w > .01); Y = Y.copy()
    for _ in range(times): Y[i] = tree.near(Y[i] + .5 * w[i, None] * ((A[i] @ Y) / dg[i, None] - Y[i]))[0]
    return Y


def groove(p, lines, d, s):
    """輪に沿って、浅い谷を付ける。おなか側は広くなだらかに、もも側はやや狭く。谷のすぐ外の ももは、少しだけ丸く出す"""
    from ..core.geom import normals, unit
    g = p.weld if p.weld is not None else np.arange(len(p.V)); V = np.asarray(p.V, float); Nn = unit(normals(V, p.T, g)); O = np.zeros(len(V))
    for P, h in lines:
        if len(P) < 3: continue
        t = np.linspace(0, len(P) - 1, len(P) * 8); P, h = np.stack([np.interp(t, np.arange(len(P)), P[:, j]) for j in range(3)], 1), np.interp(t, np.arange(len(h)), h); i = np.flatnonzero((np.abs(V - (P.max(0) + P.min(0)) / 2) < np.ptp(P, 0) / 2 + .05 * s).all(1)); r = np.linalg.norm(V[i, None] - P[None], axis=2); j = r.argmin(1); r = r[np.arange(len(i)), j]; below = V[i, 2] < P[j, 2]
        a = np.where(below, .010, .016) * s; c = -np.exp(-(r / a) ** 2) + np.where(below, .30 * np.exp(-((r - .024 * s) / (.012 * s)) ** 2), 0); O[i] += c * h[j] * d
    p.V = (V + Nn * O[:, None]).astype(p.V.dtype)
