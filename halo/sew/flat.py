# Copyright (c) 2026 Lida
"""平らな小物。リボン・留め具・ベルトの金具のように、絵の輪郭のまま切り抜いて、服の面に沿わせた物。部品に steps の代わりに flat を書く。

{"name": "リボン", "materials": [表], "ride": ["ブラウス"], "flat": {
  "view": "front"                front か back。見る向き
  "outline": [[[横, 高さ], …], …]   輪郭（cm）。輪がいくつでもよい。別の輪の中にある輪は穴になる
  "on": ["ブラウス"]              載せる服の名前。書かなければ体
  "lift": .4, "bulge": .5         面から浮かせる量と、まん中のふくらみ（cm）
  "soft": 2.0                     下の面の凹凸をならす広さ（cm）
  "step": .35                     網目の大きさ（cm）
  "picture": "ブラウス/リボン.png", "frame": [左, 下, 右, 上]}}   絵と、その絵が受け持つ範囲（cm）

輪郭と絵は、手本の色分けの絵から read で取り出せる（styles の作り方を参照）。"""
import numpy as np
from ..core.geom import Part, Tree, normals, unit, weld
KEYS = {"view", "outline", "on", "lift", "bulge", "soft", "step", "picture", "frame", "thick"}


def inside(X, rings):
    """点 X (n, 2) が輪の中にあるか（偶数・奇数で数える）と、いちばん近い輪までの長さ"""
    c = np.zeros(len(X), bool); d = np.full(len(X), 9.)
    for R in rings:
        A, B = R, np.roll(R, -1, 0); y = X[:, 1:2]; hit = ((A[:, 1] > y) != (B[:, 1] > y)); s = A[:, 0] + (y - A[:, 1]) / np.where(B[:, 1] == A[:, 1], 1e-12, B[:, 1] - A[:, 1]) * (B[:, 0] - A[:, 0]); c ^= (hit & (X[:, :1] < s)).sum(1) % 2 == 1; e = B - A; t = np.clip(((X[:, None] - A) * e).sum(2) / np.maximum((e * e).sum(1), 1e-12), 0, 1); d = np.minimum(d, np.linalg.norm(X[:, None] - A - t[..., None] * e, axis=2).min(1))
    return c, d


def even(R, step):
    """輪の点を等間隔に並べ直す。角は残す"""
    D = np.r_[R, R[:1]]; s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(D, axis=0), axis=1))]; n = max(8, int(round(s[-1] / step))); return np.stack([np.interp(np.arange(n) / n * s[-1], s, D[:, k]) for k in (0, 1)], 1)


def make(d, mats, against, folder="."):
    from scipy.spatial import Delaunay, cKDTree
    q = d["flat"]; bad = set(q) - KEYS; name = d["name"]
    if bad: raise ValueError(f"{name}: flat に知らない項目があります：{'、'.join(sorted(bad))}（使えるのは {'・'.join(sorted(KEYS))}）")
    h = q.get("step", .35) / 100; L = [even(np.array(r, float) / 100, h) for r in q["outline"]]; sg = {"front": 1., "back": -1.}[q.get("view", "front")]
    lo, hi = np.min([r.min(0) for r in L], 0), np.max([r.max(0) for r in L], 0); g = np.stack(np.meshgrid(np.arange(lo[0], hi[0], h), np.arange(lo[1], hi[1], h * .87)), -1); g[1::2, :, 0] += h / 2; X = g.reshape(-1, 2); c, dist = inside(X, L); X = X[c & (dist > h * .55)]; E = np.concatenate(L); X = np.r_[E, X]; T = Delaunay(X).simplices; m = X[T].mean(1); ok, _ = inside(m, L); e = np.linalg.norm(X[T] - X[np.roll(T, 1, 1)], axis=2).max(1); T = T[ok & (e < h * 4)]; used = np.unique(T); im = np.full(len(X), -1); im[used] = np.arange(len(used)); X, T = X[used], im[T]; c, dist = inside(X, L)
    a = np.cross(X[T[:, 1]] - X[T[:, 0]], X[T[:, 2]] - X[T[:, 0]]) if X.shape[1] == 3 else (X[T[:, 1], 0] - X[T[:, 0], 0]) * (X[T[:, 2], 1] - X[T[:, 0], 1]) - (X[T[:, 1], 1] - X[T[:, 0], 1]) * (X[T[:, 2], 0] - X[T[:, 0], 0]); T = np.where((a < 0)[:, None], T[:, [0, 2, 1]], T)
    # 載せる面までの奥行きを読み、まわりとならす
    parts = {**against.get("parts", {}), "体": (against["V"], against["T"])}; V, F, o = [], [], 0
    for n in q.get("on") or ["体"]:
        if n not in parts: raise ValueError(f"{name}: on の部品「{n}」がまだありません")
        v, t = parts[n]; V.append(np.asarray(v, float)); F.append(np.asarray(t) + o); o += len(v)
    tree = Tree(np.concatenate(V), np.concatenate(F)); O = np.c_[np.full(len(X), sg * .6), X[:, 0] * sg * 1., X[:, 1]]; t = tree.ray(O, np.tile([-sg, 0., 0.], (len(X), 1)), 1.2)[0]; x = np.where(np.isfinite(t), .6 - t, np.nan); good = np.isfinite(x)
    if good.sum() < 4: raise ValueError(f"{name}: 輪郭の後ろに、載せる服がありません（on と outline を確かめてください）")
    if not good.all(): x[~good] = x[good][cKDTree(X[good]).query(X[~good])[1]]
    R = q.get("soft", 2.) / 100; K = cKDTree(X); J = K.query(X, min(len(X), 60)); w = np.exp(-(J[0] / R) ** 2 * 2); base = np.maximum((x[J[1]] * w).sum(1) / w.sum(1), x); lim = max(float(np.percentile(dist, 97)), 1e-4); up = q.get("lift", .4) / 100 + q.get("bulge", .5) / 100 * (1 - (1 - np.clip(dist / lim, 0, 1)) ** 2) ** .5; k = len(X); f = np.c_[(base + up) * sg, X[:, 0] * sg, X[:, 1]]; b = np.c_[(base + up - q.get("thick", .22) / 100 - .6 * (up - q.get("lift", .4) / 100)) * sg, X[:, 0] * sg, X[:, 1]]
    # 縁を巻いて閉じる
    ed = np.concatenate([T[:, [0, 1]], T[:, [1, 2]], T[:, [2, 0]]]); key = np.sort(ed, 1); _, i, n = np.unique(key, axis=0, return_index=True, return_counts=True); ed = ed[i[n == 1]]; side = np.concatenate([np.stack([ed[:, 1], ed[:, 0], ed[:, 0] + k], 1), np.stack([ed[:, 1], ed[:, 0] + k, ed[:, 1] + k], 1)]); W = np.r_[f, b]; TT = np.r_[T, T[:, ::-1] + k, side]; P = Part(name, W, TT, mats); P.N = normals(W, TT); l, u, r_, tt = q.get("frame", [lo[0] * 100, lo[1] * 100, hi[0] * 100, hi[1] * 100]); uv = np.c_[(X[:, 0] * 100 - l) / (r_ - l), (tt - X[:, 1] * 100) / (tt - u)]; P.uv = np.r_[uv, uv]
    if q.get("picture"):
        from .shell import picture
        mats[0].texture, mats[0].color = picture(q["picture"], folder), (1, 1, 1)
    return P


def trace(mask, sheet, i, least=60, grow=0.):
    """色分けの絵の、その色の塊 → 輪郭 [[横, 高さ] cm, …] の一覧"""
    import cv2
    m = mask.astype(np.uint8)
    if grow: m = cv2.dilate(m, np.ones((3, 3), np.uint8), iterations=int(grow))
    big = cv2.GaussianBlur(cv2.resize(m * 255, None, fx=4, fy=4, interpolation=cv2.INTER_CUBIC), (0, 0), 3.); C, H = cv2.findContours((big > 127).astype(np.uint8), cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE); c = sheet.cams[i]; k = sheet.n / c["h"]; out = []
    for q in C:
        if cv2.contourArea(q) / 16 < least: continue
        x = (q[:, 0, 0] + .5) / 4 - .5; y = (q[:, 0, 1] + .5) / 4 - .5; out.append(np.round(np.c_[(x - sheet.n / 2 + .5) / k + c["o"] @ c["r"], (sheet.n / 2 - .5 - y) / k + c["o"] @ c["u"]] * 100, 2)[::max(1, len(q) // 160)].tolist())
    return out
