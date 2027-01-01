# Copyright (c) 2026 Lida
"""花と羽飾り。設定画の寄りの画素で、花びら・羽根を1枚ずつ書く。面は「位置」に置き、「外」を向き、「上」を上にする。

共通   "位置": [前後, 左右, 高さ] mm、"外": [x, y, z]（表が向く先）、"上": [0, 0, 1]、"基準": [横, 縦]（位置に来る画素）、"倍率": 1画素が何 mm か
花     "花びら": 5、"長さ": 画素、"幅": 画素、"向き": 1枚目の角度（0 が上、時計回り）、"反り": 0.2、"芯": [[半径の画素, 個数, 玉の画素], …]
羽飾り "羽根": [[[付け根], [途中], [先], 幅, 段, 先を外へ出す mm（省略可）], …]（画素。段は 0 が奥）"""
import numpy as np
from ..core.geom import Material, make, unit, weld
from . import stone
from .plume import blade, color, paint


def _axes(q):
    n = unit(np.array(q.get("外", [1, 0, 0]), float)); u = np.array(q.get("上", [0, 0, 1]), float); u = unit(u - (u @ n) * n); return np.array(q["位置"], float) / 1000, np.cross(u, n), u, n      # 右（表から見て）・上・手前


def _part(q, name, L, kind="cloth", gloss=.05, ink=.6, tags=None):
    o, V, T, N, C, G = 0, [], [], [], [], []
    for v, t, n, c, g in L: V.append(v); T.append(np.asarray(t) + o); N.append(n); C.append(np.broadcast_to(c, (len(v), 3))); G.append(np.tile(np.array(g, np.uint8), (len(v), 1))); o += len(v)
    p = make(name, np.concatenate(V), np.concatenate([t if t.shape[1] == 3 else np.r_[t[:, [0, 1, 2]], t[:, [0, 2, 3]]] for t in T]), [Material(q["名"], (1, 1, 1), kind, vcol=True, ink=ink, gloss=gloss, through=.2)], orient=False, col=np.concatenate(C)); p.N = unit(np.concatenate(N)); p.weld = weld(p.V, 1e-7); p.tag = np.concatenate(G); p.piece = np.repeat(np.arange(len(L)), [len(x[0]) for x in L]); w = "花びら" if q["種類"] == "花" else "羽根"; n_ = int(q.get("花びら", 5)) if q["種類"] == "花" else len(L); p.pieces = [f"{w} {i + 1}" if i < n_ else "芯" for i in range(len(L))]; return p


def _curve(P, n):
    a, m, b = (np.asarray(x, float) for x in P); c = 2 * m - (a + b) / 2; t = np.linspace(0, 1, n)[:, None]; return (1 - t) ** 2 * a + 2 * t * (1 - t) * c + t * t * b


def flower(q):
    P, r, u, n = _axes(q); s = float(q["倍率"]) / 1000; m = int(q.get("花びら", 5)); L, w, k = q["長さ"] * s, q["幅"] * s, float(q.get("反り", .2)); pal = {k_: color(v) for k_, v in {**dict(先="#fdeef0", 元="#f2b3bd", 線="#d08e9b", 裏="#f6d9de", 芯="#fbe9e4", 中="#f3bcc4"), **q.get("色", {})}.items()}; out = []
    for i in range(m):
        a = np.radians(q.get("向き", 0) + 360 * i / m); d = u * np.cos(a) + r * np.sin(a); t = np.linspace(0, 1, 13)[:, None]; C = P + d * L * (.05 + .95 * t) + n * L * (k * (.9 * t - .9 * t ** 2.2) + .012 * (i % 2)); B = blade(C, np.tile(n, (13, 1)), w, .0011, .20, 1., .16, .54, 0, .10, ridge=-.0008); ax = np.abs(B.a[:, 1:2]); x = np.clip((B.a[:, :1] + .28 * ax - .20) / .42, 0, 1); x = x * x * (3 - 2 * x); c = pal["元"] * (1 - x) + pal["先"] * x; e = np.where(ax > .9, .75, np.where((ax < .01) & (B.a[:, :1] < .55), .35, 0.)); c = np.where(B.a[:, 2:] > 0, c * (1 - e) + pal["線"] * e, pal["裏"] * (1 - e) + pal["線"] * e); out.append((B.V, B.Q, B.N, c, (255, 96, 160)))
    for j, (R, num, z) in enumerate(q.get("芯", [[20, 6, 17], [0, 1, 18]])):
        for i in range(num): a = 2 * np.pi * (i + .5 * (num % 2 == 0)) / max(num, 1); d = u * np.cos(a) + r * np.sin(a); v, t, nn = stone.bead(P + d * R * s + n * (.0022 + .0012 * j), d if R else n, z * s / 2, 1.35 if R else 1., 10, 6); out.append((v, t, nn, pal["中" if R == 0 else "芯"], (255, 0, 0)))
    return out


def spray(q):
    P, r, u, n = _axes(q); s = float(q["倍率"]) / 1000; b = np.array(q["基準"], float); pal = {k: color(v) for k, v in {**dict(表="#fdfdff", 影="#d3d5ee", 境="#aeb0da", 裏="#e6e8f6"), **q.get("色", {})}.items()}; out = []; bow = float(q.get("ふくらみ", .10))
    for i, (p0, p1, p2, w, lay, *lift) in enumerate(q["羽根"]):
        c = _curve([p0, p1, p2], 15) - b; t = np.linspace(0, 1, 15)[:, None]; L = np.linalg.norm(np.subtract(p2, p0)) * s; C = P + (c[:, :1] * r - c[:, 1:] * u) * s + n * (.0035 * lay + .0006 * i + L * bow * 4 * t * (1 - t) * .5 + (lift[0] / 1000 if lift else 0) * t ** 2); B = blade(C, np.tile(n, (15, 1)), w * s, .0010, .14, .62, .5, .42, 0, .15); f = paint(B.a, pal["表"], pal["影"], pal["境"], cover=.30 if lay == 0 else .06, fade=.35, dark=.75, edge=.7, shaft=.3); g = paint(B.a, pal["裏"], pal["影"], pal["境"], cover=.1); out.append((B.V, B.Q, B.N, np.where(B.a[:, 2:] > 0, f, g), (0, 255, 0)))
    return out


def build(q):
    L = flower(q) if q["種類"] == "花" else spray(q); p = _part(q, q["名"] + (".L" if q.get("鏡") else ""), L, tags=1)
    if not q.get("鏡"): return [p]
    m = np.array([1, -1., 1]); T = np.asarray(p.T)[:, ::-1]; o = make(q["名"] + ".R", p.V * m, T, p.mats, orient=False, col=p.col); o.N = p.N * m; o.weld = p.weld; o.tag = p.tag; o.piece, o.pieces = p.piece, p.pieces; return [p, o]
