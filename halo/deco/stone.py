# Copyright (c) 2026 Lida
"""面取りした石と玉。石は輪郭（2次元）から切り、面ごとに明るさを変えて塗る。どれも閉じた形"""
import numpy as np
from ..core.geom import unit
from ..core.plane import cross2
from .plume import color
BLUE = ("#2a86d8", "#3f9fec", "#66c2f6", "#a8e4fb", "#e2f9ff")


def _walk(O):
    q = np.r_[O, O[:1]]; s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(q, axis=0), axis=1))]; return (lambda t: np.stack([np.interp(np.asarray(t) % 1 * s[-1], s, q[:, i]) for i in (0, 1)], 1)), s


def corners(O, n, keep=28):
    """輪郭を n 個ほどの辺に分ける。とがった角は必ず残す"""
    f, s = _walk(O); a = unit(O - np.roll(O, 1, 0)); b = unit(np.roll(O, -1, 0) - O); k = np.flatnonzero(np.degrees(np.arccos(np.clip((a * b).sum(1), -1, 1))) > keep); k = k if len(k) else np.array([0]); T = []
    for a, b in zip(k, np.r_[k[1:], k[0] + len(O)]): sa, sb = s[a], s[b % len(O)] + (s[-1] if b >= len(O) else 0); m = max(1, round(n * (sb - sa) / s[-1])); T += [((sa + (sb - sa) * i / m) / s[-1]) % 1 for i in range(m)]
    return np.array(T)


def cut(O, n=16, table=.55, crown=.18, back=.05):
    """輪郭 O（左回り、単位は自由）→ (点 [横, 縦, 高さ], 面の一覧)。角が4つ以下なら4面の山（しずく・ひし形）、ほかは星形の面取り"""
    O = np.asarray(O, float); w = np.ptp(O, 0).min(); f, _ = _walk(O); T = corners(O, n); n = len(T); A = f(T); c = A.mean(0); z = lambda P, h: np.c_[P, np.full(len(P), h * w)]
    if n <= 4: V = np.r_[z(A, .02), z(A, -back), [[*c, crown * 1.5 * w]], [[*c, -back * w]]]; return V, [[i, (i + 1) % n, 2 * n] for i in range(n)] + [[n + (i + 1) % n, n + i, 2 * n + 1] for i in range(n)] + [[i, n + i, n + (i + 1) % n, (i + 1) % n] for i in range(n)]
    d = np.r_[T[1:], T[0] + 1] - T; d = np.where(d < 0, d + 1, d); B = c + (f(T + d / 2) - c) * .82; C = c + (A - c) * table; V = np.r_[z(A, .02), z(B, crown * .62), z(C, crown), z(A, -back), [[*c, -back * w]]]; F = []
    for i in range(n): j, h = (i + 1) % n, (i - 1) % n; F += [[i, j, n + i], [i, n + i, 2 * n + i, n + h], [n + i, 2 * n + j, 2 * n + i], [i, 3 * n + i, 3 * n + j, j], [3 * n + j, 3 * n + i, 4 * n]]
    return V, F + [[2 * n + i for i in range(n)]]


def crack(O, n=22, inner=16, crown=.16, back=.05, seed=3):
    """大きい石：中に不規則な点を散らし、切り口の大きさがばらばらな山にする（ハートなど、くぼみのある輪郭もよい）"""
    from scipy.spatial import Delaunay
    import cv2
    O = np.asarray(O, float); w = np.ptp(O, 0).min(); A = _walk(O)[0](np.sort(corners(O, n))); q = (A * 1e6).astype(np.float32).reshape(-1, 1, 2); dist = lambda p: cv2.pointPolygonTest(q, (float(p[0] * 1e6), float(p[1] * 1e6)), True) / 1e6; r = np.random.default_rng(seed); lo, hi = O.min(0), O.max(0); P = []
    for gap in (.23, .19, .16):
        for _ in range(500):
            p = lo + r.random(2) * (hi - lo)
            if len(P) < inner and dist(p) > .11 * w and all(np.linalg.norm(p - k) > gap * w for k in P): P.append(p)
    B = np.r_[A, np.array(P).reshape(-1, 2)]; e = np.array([max(dist(p), 0) for p in B]); z = crown * w * np.sqrt(np.clip(1 - (1 - np.clip(e / (.34 * w), 0, 1)) ** 2, 0, 1)) * np.r_[np.zeros(len(A)), r.uniform(.86, 1.08, len(P))] + .02 * w; T = Delaunay(B).simplices; g = B[T].mean(1); a = cross2(B[T[:, 1]] - B[T[:, 0]], B[T[:, 2]] - B[T[:, 0]]); k = np.array([dist(p) > 0 for p in g]) & (np.abs(a) > 1e-12); T = np.where(a[k][:, None] < 0, T[k][:, ::-1], T[k]); m = len(B); V = np.r_[np.c_[B, z], np.c_[A, np.full(len(A), -back * w)]]; F = T.tolist(); j = len(A); have = {(x[i], x[(i + 1) % 3]) for x in F for i in range(3)}
    F += [[(i + 1) % j, i, m + i, m + (i + 1) % j] for i in range(j) if (i, (i + 1) % j) in have]; F += [[m + x for x in t[::-1]] for t in _fill(A)]; return V, F


def _fill(A):
    """くぼみのある輪郭（左回り）を三角で埋める（耳切り）"""
    I = list(range(len(A))); T = []; area = lambda a, b, c: cross2(A[b] - A[a], A[c] - A[a])
    while len(I) > 3:
        for i in range(len(I)):
            a, b, c = I[i - 1], I[i], I[(i + 1) % len(I)]
            if area(a, b, c) > 0 and not any(area(a, b, p) >= 0 and area(b, c, p) >= 0 and area(c, a, p) >= 0 for p in I if p not in (a, b, c)): T.append([a, b, c]); I.pop(i); break
        else: break
    return T + [I]


def facets(V, F, pal=BLUE, light=(-.35, .55, .76), seed=4, spread=.2):
    """面ごとに点を分けて平らに塗る → (点, 三角, 向き, 色)。光の向きは [横, 縦, 手前]"""
    r = np.random.default_rng(seed); stops = np.array([color(p) for p in pal]); P, T, N, C, o = [], [], [], [], 0
    for f in F:
        q = V[f]; nn = np.cross(q - np.roll(q, 1, 0), np.roll(q, -1, 0) - q).sum(0); nn = unit(nn) if np.linalg.norm(nn) > 1e-15 else np.array([0, 0, 1.]); k = np.clip(.42 + .55 * (nn @ unit(np.array(light)) - .35) + r.uniform(-spread, spread), 0, 1); m = len(f); P.append(q); N.append(np.tile(nn, (m, 1))); C.append(np.tile([np.interp(k, np.linspace(.08, .95, len(stops)), stops[:, i]) for i in range(3)], (m, 1))); T += [[o, o + i, o + i + 1] for i in range(1, m - 1)]; o += m
    return np.concatenate(P), np.array(T), np.concatenate(N), np.concatenate(C)


def bead(p, axis, r, long=1., n=10, m=6):
    """玉：中心 p、向き axis、半径 r、axis の向きに long 倍 → (点, 三角, 向き)"""
    a = unit(np.asarray(axis, float)); h = np.array([0, 0, 1.]) if abs(a[2]) < .9 else np.array([1., 0, 0]); u = unit(np.cross(h, a)); v = np.cross(a, u); b = np.linspace(0, np.pi, m + 1)[1:-1]; g = np.linspace(0, 2 * np.pi, n, endpoint=False); D = [a] + [a * np.cos(x) + (u * np.cos(y) + v * np.sin(y)) * np.sin(x) for x in b for y in g] + [-a]; D = np.array(D); L = D @ a; X = D + a * (L * (long - 1))[:, None]; T = []
    for i in range(n): j = (i + 1) % n; T.append([0, 1 + i, 1 + j]); T.append([len(D) - 1, len(D) - 1 - n + j, len(D) - 1 - n + i]); [T.extend([[1 + k * n + i, 1 + k * n + n + i, 1 + k * n + n + j], [1 + k * n + i, 1 + k * n + n + j, 1 + k * n + j]]) for k in range(m - 2)]
    return np.asarray(p, float) + X * r, np.array(T), unit(D + a * (L * (1 / long ** 2 - 1))[:, None])
