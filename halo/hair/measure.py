# Copyright (c) 2026 Lida
"""手本との差を測る：髪の外形の幅と、溝の濃さ。どの束が原因かも返す。

  {"measure": "hair16", "views": [0, 14, 12, 9], "out": "図.png"}
外形  向きと高さ 2cm ごとに、髪の外の端が設定画より何 mm 外（＋）か内（−）か。端にある束の名前つき
溝    グレースケールの設定画と、同じ光で描いた3Dで、まわりより暗い・明るい差の大きさを、升目ごとに比べる。1 なら同じ、0.5 なら半分の浅さ
流れ  毛の向きの差（度）。絵の筆の跡の向きと、3Dの束の根元→先の向きを、升目ごとに比べる。編み込みと、向きのはっきりしない升は比べない
図は1向きにつき3枚：設定画、3D、溝の比（青 浅い、灰 合っている、赤 濃すぎる）。比べられない升は塗らない。見た目の合否は決めない"""
import numpy as np
from .art import HAIR
CELL, BLUR = 20, .0115                                    # 升目の数（1辺）、細かい差とみなすぼけの幅（コマの高さに対して）


def edges(h, art, sheet, px=1024, step=.01, low=None):
    """髪の外の端の差。h：髪の部品（V・T・あれば piece・pieces）→ ({(コマ, 側 -1/1, 高さ m): mm}, {同じ鍵: (点の番号, 絵の端の位置 m)}, カメラ, 高さ)。絵のいちばん外が髪でない所（飾り・肌）は出さない"""
    cams = art.cams(sheet); Z = np.arange(low, h.V[:, 2].max() + .01, step); E = np.concatenate([h.T[:, [0, 1]], h.T[:, [1, 2]], h.T[:, [2, 0]]]); D = {}; at = {}
    for i, c in enumerate(cams):
        if abs(c["pitch"]) > 1: continue
        lab, bg = art.mask(sheet, i, HAIR, px), art.tile(sheet, i, "parts", px).max(2) < 48; x = h.V @ c["r"]; z = h.V[:, 2]
        for q in Z:
            row = int((.5 - (q - c["o"][2]) / c["h"]) * px); m = (z[E[:, 0]] - q) * (z[E[:, 1]] - q) <= 0
            if not 0 <= row < px or not m.any(): continue
            e = E[m]; t = np.clip((q - z[e[:, 0]]) / np.where(np.abs(z[e[:, 1]] - z[e[:, 0]]) < 1e-9, 1, z[e[:, 1]] - z[e[:, 0]]), 0, 1); X = x[e[:, 0]] * (1 - t) + x[e[:, 1]] * t; on = np.flatnonzero(~bg[row])
            for sd in (-1, 1):
                if not len(on): continue
                k = on[0 if sd < 0 else -1]; inner = lab[row, k:k + 7] if sd < 0 else lab[row, max(k - 6, 0):k + 1]
                if inner.sum() < 4 or not 8 < k < px - 8: continue      # いちばん外が髪でない（飾り・肌・コマの端）
                w = c["o"] @ c["r"] + ((k + .5) / px - .5) * c["h"]; j = int((X * sd).argmax()); key = (i, sd, round(float(q), 3)); D[key] = (X[j] - w) * sd * 1000; at[key] = int(e[j, 0]), w
    return D, at, cams, Z


def groove(ref, mine, A, B, cell=CELL):
    """2枚の灰色の絵（同じ大きさ）と、それぞれの髪の範囲 → 升目ごとの (手本の差の大きさ, 3Dの差の大きさ, 比べられるか)"""
    import cv2
    n = len(ref); s = BLUR * n; both = A & B; m = cv2.erode(both.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(np.float32); out = []
    for im in (ref, mine):
        g = im.astype(np.float32); w = cv2.GaussianBlur(m, (0, 0), s); d = (g - cv2.GaussianBlur(g * m, (0, 0), s) / np.maximum(w, 1e-3)) * m; out.append(d * d)      # 髪の外（背景・顔・飾り）は、ぼけに混ぜない
    k = n // cell; f = lambda a: a[:k * cell, :k * cell].reshape(cell, k, cell, k).sum((1, 3)); c = f(m); a, b = (np.sqrt(f(o) / np.maximum(c, 1)) for o in out); return a, b, c > .45 * k * k


def flow(h, art, sheet, i, px=768, cell=32):
    """毛の向きの差。h：髪の部品（uv の縦が、根元→先） → (差 度（比べられない升は nan）, 升ごとの束の番号, 升のまん中の、髪の上の点 m)"""
    import cv2
    from ..core.geom import Tree, unit
    c = art.cams(sheet)[i]; a = art.tile(sheet, i, "gray" if (art.folder / "design" / f"{sheet}_gray.png").is_file() else None, px).astype(np.float32).mean(2); M = cv2.erode(art.mask(sheet, i, HAIR[:3], px).astype(np.uint8), np.ones((9, 9), np.uint8)).astype(np.float32); at = slice(cell // 2, None, cell)
    a = cv2.GaussianBlur(a, (0, 0), 1.2); x, y = cv2.Sobel(a, cv2.CV_32F, 1, 0), cv2.Sobel(a, cv2.CV_32F, 0, 1); f = lambda v: cv2.GaussianBlur(v * M, (0, 0), cell / 2)[at, at]; A, B, C = f(x * x), f(y * y), f(x * y); one = .5 * np.arctan2(2 * C, A - B) + np.pi / 2; ok = (np.hypot(A - B, 2 * C) > .35 * np.maximum(A + B, 1e-3)) & (f(np.ones_like(M)) > .35)      # 明るさの変わる向きに直角＝筆の跡
    n = px // 4; k = (np.arange(n) + .5) / n; X, Y = np.meshgrid((k - .5) * c["h"], (.5 - k) * c["h"]); O = (c["o"] + X[..., None] * c["r"] + Y[..., None] * c["u"] + c["n"]).reshape(-1, 3); t, j = Tree(h.V, h.T).ray(O, np.broadcast_to(-c["n"], O.shape) + 0., 2.); hit = j >= 0; T = h.T[np.maximum(j, 0)]; P = h.V[T]; v = h.uv[T][..., 1]; e1, e2 = P[:, 1] - P[:, 0], P[:, 2] - P[:, 0]; N = np.cross(e1, e2); G = unit((v[:, 1] - v[:, 0])[:, None] * np.cross(e2, N) + (v[:, 2] - v[:, 0])[:, None] * np.cross(N, e1) + 1e-15); gx, gy = G @ c["r"], -(G @ c["u"])
    who = np.asarray(h.piece)[T[:, 0]]; braid = [q for q, x in enumerate(h.pieces) if "編み込み" in x]; hit &= ~np.isin(who, braid) & (np.hypot(gx, gy) > .3) & (np.abs(unit(N + 1e-15) @ c["n"]) > .35)      # 面を横からのぞく所は、向きが読めない
    w = cell // 4; at = slice(w // 2, None, w); z = np.arctan2(gy, gx); g = lambda v: cv2.GaussianBlur(np.where(hit, v, 0).reshape(n, n).astype(np.float32), (0, 0), w / 2)[at, at]; C, S, m = g(np.cos(2 * z)), g(np.sin(2 * z)), g(np.ones(len(z))); ok &= (m > .5) & (np.hypot(C, S) > .6 * m); d = np.abs((np.degrees(one - .5 * np.arctan2(S, C)) + 90) % 180 - 90)
    mid = lambda v: v.reshape(n, n, *v.shape[1:])[at, at]; return np.where(ok & mid(hit), d, np.nan), mid(np.where(hit, who, -1)), mid(O - c["n"] * np.where(hit, t, 0)[:, None])


def measure(d, sheet, views, px=700):
    """→ (図, 表)。d は HairDesk"""
    import cv2
    from collections import Counter
    from PIL import Image, ImageDraw
    from ..core import fonts
    from .shape import drawn, seen
    from .desk import region
    h = d.hair.part(); D, at, cams, Z = edges(h, d.art_, sheet, low=d.shot.b.landmarks["chin"][2] - .06); name = {}; L = []; r = {"外形mm": {}, "溝の比": {}, "流れの差": {}}; pid = np.asarray(h.piece); zone = {p.id: region(p) for p in d.hair.pieces}
    for i in views:
        rows = {}
        if h.uv is not None: q, w, _ = flow(h, d.art_, sheet, i); far = Counter(h.pieces[k] for k in w[q > 35]); r["流れの差"][f"{i}（{cams[i]['yaw']:.0f}度）"] = dict(まん中の値=round(float(np.nanmedian(q))) if np.isfinite(q).any() else None, 大きくずれた升=int((q > 35).sum()), 束=[a for a, _ in far.most_common(4)])
        for sd, side in ((-1, "左"), (1, "右")):
            q = [(z, D[(i, sd, z)], h.pieces[pid[at[(i, sd, z)][0]]]) for z in (round(float(v), 3) for v in Z[::-2]) if (i, sd, z) in D]
            if q: rows[side] = [f"{z * 100:.0f}cm {v:+.0f} {n}" for z, v, n in q]
        r["外形mm"][f"{i}（{cams[i]['yaw']:.0f}度）"] = rows
        two = d.relief(sheet, i, (px, px), (.5, .5, 1.), "gray")[0]; a, b = two[:, :px, 0], two[:, px:2 * px, 0]; M = drawn(d, sheet, i, px); S, _ = seen(d, sheet, i, px); A, B = ((X >= 0) & (X < 4) for X in (M, S)); x, y, ok = groove(a, b, A, B); q = np.where(ok, y / np.maximum(x, 1.5), np.nan)
        im = np.repeat(b[..., None], 3, 2).astype(np.float32); k = px // CELL; J = np.where(d.shot.id[0] == d.shot.id[0], S, S); per = {}
        for u in range(CELL):
            for v in range(CELL):
                if not ok[u, v]: continue
                w = float(np.clip(np.log2(q[u, v]), -1, 1)); c = np.array([40, 110, 235.] if w < 0 else [230, 60, 45.]); f = .75 * max(abs(w) - .2, 0); s_ = (slice(u * k, u * k + k), slice(v * k, v * k + k)); im[s_] = im[s_] * (1 - f) + c * f; z = Counter(J[s_][J[s_] >= 0].tolist()).most_common(1)[0][0]
                if z < 4: per.setdefault(HAIR[z], []).append((x[u, v], y[u, v]))
        r["溝の比"][f"{i}（{cams[i]['yaw']:.0f}度）"] = {n: dict(比=round(float(np.sqrt(np.mean(np.square([p[1] for p in v])) / np.mean(np.square([p[0] for p in v])))), 2), 升=len(v)) for n, v in per.items() if len(v) >= 3}
        L.append(np.concatenate([np.repeat(a[..., None], 3, 2), np.repeat(b[..., None], 3, 2), im.astype(np.uint8)]))
    return np.concatenate(L, 1).astype(np.uint8), r
