# Copyright (c) 2026 Lida
"""おへそ。お腹のまん中の4×4マスを輪で囲み、切れ込みへ落とし込む（四角のまま。辺が5本の点は輪の外の角、3本の点は底の角に来る）。
    {"at": 97.8, "size": [3, 12], "depth": 4, "lean": 0}
    at     まん中の床からの高さ cm
    size   切れ込みの [幅, 高さ] mm。幅を高さと同じにすると丸いおへそになる
    depth  深さ mm
    lean   奥へ行くほど上へずらす量 mm（上のふちがかぶさる）。省くと 1
輪で囲むので、体を曲げたり反らせたりしたとき、切れ込みのまわりの面が中心へ向かって均等に詰まる。重みと補正はお腹の面から受け継ぐ。
マスの大きさが 5〜12mm の網目（form.json の split の後）で使う。左右のまん中に点の列が要る。試験は tests/navel_check.py"""
import numpy as np

EDGE = [(0, j) for j in range(4)] + [(i, 4) for i in range(4)] + [(4, j) for j in range(4, 0, -1)] + [(i, 0) for i in range(4, 0, -1)]      # 4×4マスの縁を一周
ROUND = .5      # 囲みの四角を、どれだけ丸へ寄せるか
KEYS = {"at", "size", "depth", "lean"}
# 輪 [外の縁からの割合（1 = 4×4マスの縁、0 = 切れ込みの縁）, 深さの割合]。最後の輪が切れ込みの縁、その内が底
RINGS = ((.70, 0.), (.38, .05), (.12, .25), (0., .72))


def validate(q):
    if not isinstance(q, dict) or set(q) - KEYS or "at" not in q: raise ValueError(f"navel: at（高さ cm）と {'・'.join(sorted(KEYS - {'at'}))} を書いてください")
    w, h = q.get("size", (3, 12)); d = q.get("depth", 4)
    if not (1 <= w <= 14 and 4 <= h <= 25 and w <= h * 1.5): raise ValueError("navel: size は [幅 1〜14, 高さ 4〜25] mm です")
    if not 0 < d <= 12: raise ValueError("navel: depth は 0 より大きく 12mm までです")
    return dict(at=float(q["at"]), size=(float(w), float(h)), depth=float(d), lean=float(q.get("lean", 1)))


def patch(p, at):
    """at m の高さの、お腹のまん中の4×4マス → (面の番号 [段 4, 列 4], 点の番号 [段 5, 列 5])。左右は本人の右から左"""
    Q = np.asarray(p.quads); g = p.weld if p.weld is not None else np.arange(len(p.V)); C = p.V[Q].mean(1); k = np.flatnonzero((np.abs(C[:, 1]) < .05) & (np.abs(C[:, 2] - at) < .06) & (C[:, 0] > np.median(p.V[np.abs(p.V[:, 2] - at) < .03][:, 0])) & (Q >= 0).all(1)); mid = np.unique(Q[k][np.abs(p.V[Q[k], 1]) < 5e-4])
    if len(mid) < 5: raise ValueError("navel: お腹のまん中に縦の点の列がありません（四角の網目の体で使ってください）")
    near = {}
    for i in k:
        for a, c in zip(g[Q[i]], np.roll(g[Q[i]], -1)): near.setdefault(int(a), set()).add(int(c)); near.setdefault(int(c), set()).add(int(a))
    P = {int(g[v]): p.V[v] for v in np.unique(Q[k])}; go = lambda a, d: max(near[a], key=lambda c: (P[c] - P[a]) @ d / (np.linalg.norm(P[c] - P[a]) + 1e-12)); c = int(g[mid[np.abs(p.V[mid, 2] - at).argmin()]]); up, left = np.array([0, 0, 1.]), np.array([0, 1., 0]); row = go(go(c, -up), -up); G = []
    for _ in range(5): L = [row]; [L.append(go(L[-1], left)) for _ in range(2)]; [L.insert(0, go(L[0], -left)) for _ in range(2)]; G.append(L); row = go(row, up)
    G = np.array(G); own = {frozenset(g[Q[i]].tolist()): i for i in k}; F = [[own.get(frozenset(G[[i, i, i + 1, i + 1], [j, j + 1, j, j + 1]].tolist())) for j in range(4)] for i in range(4)]
    if len(set(G.ravel().tolist())) < 25 or any(x is None for r in F for x in r): raise ValueError("navel: まわりの4×4マスが四角の格子になっていません。at を少し動かしてください")
    return np.array(F), G


def rings_of(new, G, near):
    """囲みの角から内へ順に → [輪ごとの点 16]、底の 3×3 点。並びは G の縁と同じ（下の右から、本人の左回り）"""
    L = [[int(G[i, j]) for i, j in EDGE]]; seen = set(G.ravel().tolist())
    for _ in RINGS:
        o = []
        for k, v in enumerate(L[-1]):      # 1つ外の輪の、同じ番目の点から内へ伸びる辺
            c = [x for x in near[v] if x not in seen and (len(L) > 1 or x in new)]
            if len(c) != 1: raise ValueError("navel: 輪の点をたどれませんでした")
            o.append(c[0])
        L.append(o); seen |= set(o)
    r = L[-1]; cap = np.zeros((5, 5), int)
    for (i, j), v in zip(EDGE, r): cap[i, j] = v
    for i in (1, 2, 3):
        for j in (1, 2, 3): cap[i, j] = next(x for x in near[int(cap[i, j - 1])] if x in near[int(cap[i - 1, j])] and x not in set(cap.ravel().tolist()) and x not in L[-2])
    return L, cap


def apply(b, q):
    """b.face のお腹に、おへそを作る。元の点の番号は変えず、新しい点を後ろへ足す"""
    from scipy.interpolate import RBFInterpolator
    from ..carry import Carry
    q = validate(q); p = b.face; F, G = patch(p, q["at"] / 100); g0 = p.weld if p.weld is not None else np.arange(len(p.V)); A = np.array([p.V[np.flatnonzero(g0 == v)[0]] for v in G.ravel()], float).reshape(5, 5, 3); c = Carry(p); X = A.reshape(-1, 3); had = len(c.F)
    c.do("inset", sel={"box": [(X.min(0) - [.004, .001, .001]).tolist(), (X.max(0) + [.012, .001, .001]).tolist()]}, w=.0012)
    if len(c.F) != had + 16: raise ValueError("navel: まわりの4×4マスだけを選べません（四角の網目の体で使ってください）")
    [c.do("inset", w=.0009) for _ in RINGS[1:]]; n = c.close(); g = n.weld; near = {}; new = np.unique(g[len(p.V):]); Q = np.asarray(n.quads); G = np.array([g[np.flatnonzero(g0 == v)[0]] for v in G.ravel()]).reshape(5, 5); fan = Q[(np.isin(g[Q], np.r_[new, G.ravel()]) & (Q >= 0)).any(1)]
    for f in fan:
        f = g[f[f >= 0]]
        for a, d in zip(f, np.roll(f, -1)): near.setdefault(int(a), set()).add(int(d)); near.setdefault(int(d), set()).add(int(a))
    L, cap = rings_of(set(new.tolist()), G, near); mid = np.array([0., q["at"] / 100]); face = RBFInterpolator(X[:, 1:], X[:, 0], kernel="thin_plate_spline", smoothing=1e-9); w, h = q["size"][0] / 2000, q["size"][1] / 2000; D = q["depth"] / 1000; put = {}
    half = np.array([np.abs(X[:, 1]).max(), np.abs(X[:, 2] - mid[1]).max()]); ang = np.array([np.arctan2(*((A_ - mid) / half)[::-1]) for A_ in (np.array([A[i, j, 1:] for i, j in EDGE]))]); U = np.stack([np.cos(ang), np.sin(ang)], 1)
    def lay(v, yz, d): put[v] = np.array([float(face(np.atleast_2d(yz))[0]) - d * D, yz[0], yz[1] + q["lean"] / 1000 * d])
    for v, u, a in zip(L[0], U, [A[i, j, 1:] for i, j in EDGE]): lay(v, a * (1 - ROUND) + (mid + u * half * .93) * ROUND, 0.)
    for ring, (s, d) in zip(L[1:], RINGS):
        for v, u in zip(ring, U): lay(v, mid + u * (np.array([w, h]) * (1 - s) + half * .93 * s), d)
    for i in (1, 2, 3):
        for j in (1, 2, 3): y, z = (j - 2) / 2, (i - 2) / 2; lay(int(cap[i, j]), mid + np.array([w * y * np.sqrt(1 - z * z / 2), h * z * np.sqrt(1 - y * y / 2)]) * .9, 1.)
    n.V = n.V.copy(); at = np.isin(g, list(put)); n.V[at] = np.array([put[int(v)] for v in g[at]]); _blend(p, n, np.flatnonzero(at), mid, half * 2); _turn(n, near); b.parts[n.name] = n
    if b.face is not n: raise ValueError("navel: 体の部品を差し替えられませんでした")
    return n


def _blend(p, n, i, mid, reach):
    """置き直した点の重みと補正を、置いた場所のお腹の面から読み直す（作った時の場所の値のままだと、曲げたとき輪の並びが入れ替わる）"""
    from scipy.interpolate import LinearNDInterpolator
    k = np.flatnonzero((np.abs(p.V[:, 1:] - mid) < reach).all(1) & (p.V[:, 0] > np.median(n.V[i, 0]) - .03)); W = [w for w in p.W if np.asarray(p.W[w])[k].any()]; K = [x for x in p.keys if np.abs(np.asarray(p.keys[x])[k]).max() > 1e-9]; Y = np.concatenate([np.stack([np.asarray(p.W[w])[k] for w in W], 1)] + [np.asarray(p.keys[x])[k] for x in K], 1); at = LinearNDInterpolator(p.V[k, 1:], Y)(n.V[i, 1:])
    if not np.isfinite(at).all(): raise ValueError("navel: お腹の面から重みを読めませんでした")
    s = at[:, :len(W)].sum(1, keepdims=True)
    for j, w in enumerate(W): n.W[w] = np.asarray(n.W[w]).copy(); n.W[w][i] = at[:, j] / s[:, 0]
    for j, x in enumerate(K): n.keys[x] = np.asarray(n.keys[x]).copy(); n.keys[x][i] = at[:, len(W) + 3 * j:len(W) + 3 * j + 3]


def _turn(n, near):
    """動かした点の陰影の向きを、今の面から作り直す"""
    if n.N is None: return
    g = n.weld; T = n.T[np.isin(g[n.T], list(near)).any(1)]; m = np.cross(n.V[T[:, 1]] - n.V[T[:, 0]], n.V[T[:, 2]] - n.V[T[:, 0]]); s = np.zeros((g.max() + 1, 3)); [np.add.at(s, g[T[:, i]], m) for i in range(3)]; ring = [v for v in near if all(x in near for x in near[v])]; k = np.isin(g, ring); n.N = np.asarray(n.N, float).copy(); u = s[g[k]]; n.N[k] = u / (np.linalg.norm(u, axis=1)[:, None] + 1e-12)
