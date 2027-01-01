# Copyright (c) 2026 Lida
"""手本の絵（色分け：前髪 水色・横髪 青・後ろ 緑・留め 黄・肌 橙・目 桃）から、髪のかさと、束1本ずつの輪郭を読む。結果は頭に対する比率（fit.py の az・v・f）なので、頭の形の違う人物へそのまま使える"""
import json
from pathlib import Path
import numpy as np
from .fit import HEAD, V, blend, bulk

DIR = Path(__file__).resolve().parents[2] / "assets/hair/styles"
PAL = dict(front=(0, 255, 255), side=(0, 128, 255), back=(0, 128, 0), tie=(255, 255, 0), skin=(255, 128, 0), eye=(255, 0, 255))
VIEW = dict(front=0, half=1, side=2, back=3)


class Sheet:
    """見本1つの、4方向の色分け。座標は、目を 0・目からあごまでを 1 とした（横または奥行き, 高さ）"""
    def __init__(s, sheet, row):
        from PIL import Image
        Image.MAX_IMAGE_PIXELS = None; m = json.loads((DIR / f"{sheet}.json").read_text("utf8")); s.im = np.asarray(Image.open(DIR / f"{sheet}_parts.png").convert("RGB")).astype(np.int16); s.w = s.im.shape[1] // m["cols"]; s.row, s.sheet = row, sheet; r = m["read"]; s.eye, s.chin = r["eye"], r["chin"]; s.u = (s.chin - s.eye) * s.w; s.x0 = dict(front=.5, back=.5, side=r["nose"] - HEAD["nose"] * (s.chin - s.eye))

    def mask(s, view, *names, clean=0):
        k = (view, names, clean); s.kept = getattr(s, "kept", {}); s.kept[k] = s.kept[k] if k in s.kept else s._mask(view, *names, clean=clean); return s.kept[k].copy()

    def _mask(s, view, *names, clean=0):
        import cv2
        i = VIEW[view]; c = s.im[s.row * s.w:(s.row + 1) * s.w, i * s.w:(i + 1) * s.w]; k = np.zeros((s.w, s.w), bool)
        for n in names: k |= np.abs(c - np.array(PAL[n], np.int16)).sum(-1) < 40
        return cv2.morphologyEx(k.astype(np.uint8), cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (clean, clean))) > 0 if clean else k

    colour = None      # 原寸の色の絵（作る時だけ）

    def cell(s, im, view): i = VIEW[view]; return im[s.row * s.w:(s.row + 1) * s.w, i * s.w:(i + 1) * s.w]

    def xy(s, view, px, py):
        """画素 → (横, 高さ)。front は本人の左が＋、back は本人の左が＋、side は前が＋"""
        x = (np.asarray(px, float) + .5 - s.x0[view] * s.w) / s.u; return (-x if view == "back" else x), (s.eye * s.w - np.asarray(py, float) - .5) / s.u


def skull(az, z):
    """手本の頭の、高さ z での水平の半径"""
    k = np.asarray(HEAD["z"]); g = lambda n: np.interp(z, k, np.asarray(HEAD[n])); a = np.radians(az); c, d = np.abs(np.cos(a)), np.abs(np.sin(a)); f = np.where(-np.cos(a) > 0, g("front"), g("back")); return ((c / np.maximum(f, 1e-6)) ** 2.2 + (d / np.maximum(g("half"), 1e-6)) ** 2.2) ** (-1 / 2.2)


def to_v(z): z = np.asarray(z, float); k = np.asarray(HEAD["knots"], float); return np.interp(z, k[::-1], V[::-1], left=None) + np.where(z < k[-1], (z - k[-1]) / (k[-2] - k[-1]), 0)


def to_z(v): v = np.asarray(v, float); k = np.asarray(HEAD["knots"], float); return np.interp(v, V[::-1], k[::-1]) + np.where(v < V[-1], (v - V[-1]) * (k[-2] - k[-1]), 0)


ZC = float(HEAD["knots"][1]); TOP = float(HEAD["crown"]) - ZC


def _dome(name):
    """手本の頭の輪郭 → 角度 th（0〜90）ごとの (半径, 高さ)"""
    z = np.linspace(ZC, HEAD["crown"], 80); r = np.interp(z, HEAD["z"], HEAD[name]); w = r[0]; th = np.degrees(np.arctan2((z - ZC) / TOP, r / w)); return th, r, z - ZC, w


def ratio(name, x, z):
    """輪郭の点 (外向きの距離 x, 高さ z) → (v, かさ f)"""
    th, r, h, w = _dome(name); x, z = np.asarray(x, float), np.asarray(z, float); t = np.degrees(np.arctan2(np.maximum(z - ZC, 0) / TOP, np.maximum(x, 1e-6) / w)); R = np.hypot(np.interp(t, th, r) / w, np.interp(t, th, h) / TOP); f = np.where(z >= ZC, np.hypot(x / w, (z - ZC) / TOP) / R, x / w); return np.where(z >= ZC, t / 90, to_v(z)), f


def measure(X):
    """手本の頭での位置 → (az, v, 頭の面に対する比 f)。solid の逆"""
    X = np.asarray(X, float); az = np.degrees(np.arctan2(X[..., 1], -X[..., 0])); r, z = np.hypot(X[..., 0], X[..., 1]), X[..., 2]; w = skull(az, ZC); th = np.degrees(np.arctan2(np.maximum(z - ZC, 0) / TOP, np.maximum(r, 1e-6) / w)); D = {n: _dome(n) for n in ("half", "front", "back")}; g = lambda n, i: np.interp(th, D[n][0], D[n][i] / (D[n][3] if i == 1 else 1)); rr, hh = (blend(az, g("half", i), g("front", i), g("back", i)) for i in (1, 2)); return az, np.where(z >= ZC, th / 90, to_v(z)), np.where(z >= ZC, np.hypot(r / w, (z - ZC) / TOP) / np.hypot(rr, hh / TOP), r / w)


KEYS = np.r_[1., .9, .8, .7, .6, .5, .4, .3, .2, .1, 0, -.15, -.3, -.45, -.6, -.8, -1, -1.25, -1.5, -1.75, -2, -2.35, -2.7, -3, -3.5, -4, -4.5]
SLICK = 1.08      # なでつけた髪


def bones(front, side, eye, u, nose):
    """髪なしの絵の輪郭（正面と、右向きの真横。範囲の画像）→ その絵の頭の大きさ {"v", "half", "front", "back", "crown"}（見本の頭に対する比）。髪の厚みは、これとの差で決まる"""
    from scipy.ndimage import gaussian_filter1d
    def read(k, cx, sign, name, lo): y = np.flatnonzero(k.any(1)); px = np.array([np.flatnonzero(k[j]).max() if sign > 0 else np.flatnonzero(k[j]).min() for j in y]); x, z = (px + .5 - cx) / u * sign, (eye - y - .5) / u; ok = (z > lo) & (x > .02); return ratio(name, x[ok], z[ok])
    def table(L):
        v, f = (np.concatenate([q[i] for q in L]) for i in (0, 1)); T = np.array([np.median(f[np.abs(v - k) <= .06]) if (np.abs(v - k) <= .06).sum() > 1 else np.nan for k in KEYS]); T[:3] = np.nanmedian(T[2:5]); ok = np.flatnonzero(np.isfinite(T)); return gaussian_filter1d(np.interp(np.arange(len(T)), ok, T[ok]), 1., mode="nearest")
    c = front.shape[1] / 2; out = dict(half=table([read(front, c, 1, "half", .28), read(front, c, -1, "half", .28)]), front=table([read(side, nose, 1, "front", .38)]), back=table([read(side, nose, -1, "back", .0)])); top = np.mean([q[4] for q in out.values()]); g = np.clip((KEYS - .55) / .4, 0, 1); g = g * g * (3 - 2 * g)      # 耳・目・首は頭の丸みではないので、上だけを読む
    return {"v": KEYS.tolist(), **{k: (q * (1 - g) + top * g).round(3).tolist() for k, q in out.items()}, "crown": round(float((eye - np.flatnonzero(front.any(1)).min()) / u), 3)}


def without_tail(S, k):
    """真横の髪の範囲から、結び目より先（尾・団子）を外す。結び目が1つで、頭の後ろか上にあるときだけ → 範囲か None"""
    import cv2
    t = S.mask("side", "tie", clean=3); n, l, s, c = cv2.connectedComponentsWithStats(t.astype(np.uint8))
    if n < 2: return None
    i = 1 + int(s[1:, 4].argmax()); at = np.array(S.xy("side", *c[i])); d = at - [.05, .55]
    if at[0] > -.1 and at[1] < 1.2: return None
    ys, xs = np.mgrid[:S.w, :S.w]; x, z = S.xy("side", xs, ys); q = k & ~((x - at[0]) * d[0] + (z - at[1]) * d[1] > .02) & ~t; disc = lambda r: cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * int(r * S.u) + 1,) * 2)
    n, l, s, _ = cv2.connectedComponentsWithStats(cv2.erode(q.astype(np.uint8), disc(.06))); j = l[int(np.clip(S.eye * S.w - .7 * S.u, 0, S.w - 1)), int(np.clip(S.x0["side"] * S.w - .3 * S.u, 0, S.w - 1))]      # 結び目のすぐ下で、頭と尾が触れているので、細くつながる所で切る
    return (cv2.dilate((l == j).astype(np.uint8), disc(.075)) > 0) & q if j else None


def tail(S, n=14):
    """真横の絵から、結び目の先の尾を読む。結び目から髪の中をたどった道のりごとに、真ん中と太さを測るので、いったん上へ出てから垂れる尾も読める → tube の C [[前, 0, 高さ, 前後の太さ, 左右の太さ], …] か None"""
    import cv2
    from heapq import heappop, heappush
    from scipy.ndimage import gaussian_filter1d
    k = S.mask("side", "front", "side", "back", clean=3); head = without_tail(S, k)
    if head is None: return None
    c = cv2.connectedComponentsWithStats(S.mask("side", "tie", clean=3).astype(np.uint8)); at = np.array(S.xy("side", *c[3][1 + int(c[2][1:, 4].argmax())])); f = max(1, int(S.u / 26)); m = (cv2.morphologyEx((k & ~head).astype(np.uint8), cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * int(.05 * S.u) + 1,) * 2)) > 0)[::f, ::f]; ys, xs = np.mgrid[:m.shape[0], :m.shape[1]] * f; X, Z = S.xy("side", xs, ys); m &= X < at[0] + .25; g, l = cv2.connectedComponents(m.astype(np.uint8)); near = np.hypot(X - at[0], Z - at[1])
    if g < 2: return None
    a = [np.sum(l == i) * (near[l == i].min() < .35) for i in range(1, g)]; m = l == 1 + int(np.argmax(a))
    if m.sum() * (f / S.u) ** 2 < .3 or max(a) == 0: return None
    D = np.full(m.shape, np.inf); q = [(float(near[j]), *map(int, j)) for j in map(tuple, np.argwhere(m & (near < np.where(m, near, 9).min() + .05)))]; e = f / S.u
    for d, y, x in q: D[y, x] = d
    q.sort()
    while q:      # 髪の中だけを通る道のり
        d, y, x = heappop(q)
        if d > D[y, x]: continue
        for dy, dx in ((0, 1), (1, 0), (0, -1), (-1, 0), (1, 1), (1, -1), (-1, 1), (-1, -1)):
            b, a_ = y + dy, x + dx
            if 0 <= b < m.shape[0] and 0 <= a_ < m.shape[1] and m[b, a_] and d + e * (dy * dy + dx * dx) ** .5 < D[b, a_] - 1e-9: D[b, a_] = d + e * (dy * dy + dx * dx) ** .5; heappush(q, (D[b, a_], b, a_))
    ok = np.isfinite(D); d, x, z = D[ok], X[ok], Z[ok]; end = float(np.percentile(d, 99.7)); t = np.linspace(0, end, 60); w = end / 60; Q = np.array([[np.average(v, weights=np.exp(-((d - s) / w) ** 2) + 1e-12) for v in (x, z)] for s in t])
    if end < 1.2: return None      # 短い物は、尾でなく団子や後れ毛
    Q = gaussian_filter1d(Q, 3.5, axis=0, mode="nearest"); T = np.gradient(Q, axis=0); T /= np.maximum(np.linalg.norm(T, axis=1), 1e-9)[:, None]; r = []
    for s, p, v in zip(t, Q, T): i = np.abs(d - s) < 1.6 * w; o = (x[i] - p[0]) * v[1] - (z[i] - p[1]) * v[0]; r.append((np.percentile(o, 94) - np.percentile(o, 6)) / 2 if i.sum() > 8 else 0.)
    r = gaussian_filter1d(np.array(r), 5., mode="nearest"); r = np.maximum(r, .05); r[-4:] = np.minimum(r[-4:], [.8 * r.max(), .5 * r.max(), .3 * r.max(), .08]); j = np.unique(np.linspace(3, 59, n).round().astype(int)); C = [[*at, .13, .13]] + [[*Q[i], r[i], min(1.05 * r[i], .5)] for i in j]; return [[round(float(v[0]), 3), 0., *(round(float(u), 3) for u in v[1:])] for v in C]


def without_flicks(S, k, r=.2):
    """髪の範囲から、外へはねる細い毛先と、垂れる細い房を外した、本体の外形"""
    import cv2
    e = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * int(r * S.u) + 1,) * 2); return cv2.morphologyEx(k.astype(np.uint8), cv2.MORPH_OPEN, e) > 0


def hull(S, tied=False, clean=9, nape=False):
    """4方向の外形 → かさ hull。tied は結ぶ髪（後ろは、なでつけた厚み）"""
    from scipy.ndimage import gaussian_filter1d
    out = {}
    def edge(view, names, sign, name, lo=-9., body=False):
        k = S.mask(view, *names, clean=clean); k = without_flicks(S, k) if body else k; y = np.flatnonzero(k.any(1)); e = [np.flatnonzero(k[j]) for j in y]; px = np.array([(q.max() if (sign > 0) != (view == "back") else q.min()) for q in e]); x, z = S.xy(view, px, y); x = x * sign; ok = (z > lo) & (x > .02); v, f = ratio(name, x[ok], z[ok]); return v, f
    def table(L, end, alt=None):
        v = np.concatenate([a for a, _ in L]); f = np.concatenate([b for _, b in L]); T = []
        for i, k in enumerate(KEYS): w = max(.05, .5 * abs(KEYS[max(i - 1, 0)] - KEYS[min(i + 1, len(KEYS) - 1)])); q = np.abs(v - k) <= w; T.append(float(np.median(f[q])) if q.sum() > 1 else np.nan)
        T = np.array(T); T = np.where(np.isfinite(T), T, alt) if alt is not None else T; T[:3] = np.nanmedian(T[2:5]); ok = np.flatnonzero(np.isfinite(T)); T = T if end == "raw" else np.interp(np.arange(len(T)), ok, T[ok]); return T if end == "raw" else np.where(KEYS > -.1, gaussian_filter1d(T, 1.5, mode="nearest"), gaussian_filter1d(T, .7, mode="nearest"))
    own = S.sheet.startswith("絵_"); tail = without_tail(S, S.mask("side", "front", "side", "back", clean=clean)) if tied and own else None
    A = ("front", "side", "back"); half = lambda v, n, b=False: [edge(v, n, 1, "half", body=b), edge(v, n, -1, "half", body=b)]
    if tied: out["half"] = table(half("front", ("front", "side"), tail is not None), None)
    else: a, b = table(half("front", A), "raw"), table(half("back", ("back",)), "raw"); a, b = np.where(np.isfinite(a), a, b), np.where(np.isfinite(b), b, a); T = np.maximum(a, b); ok = np.flatnonzero(np.isfinite(T)); T = np.interp(np.arange(len(T)), ok, T[ok]); out["half"] = np.where(KEYS > -.1, gaussian_filter1d(T, 1.5, mode="nearest"), gaussian_filter1d(T, .7, mode="nearest"))      # 正面と真後ろの広い方。正面に見えない襟足や、色分けの欠けた所を補い合う
    v, f = edge("side", ("front",), 1, "front") if S.mask("side", "front").sum() > 200 else edge("side", ("side",), 1, "front"); out["front"] = table([(v, f)], None); out["back"] = np.full(len(KEYS), SLICK) if tied else table([edge("side", ("back",), -1, "back")], None)
    if tail is not None:      # 新しい絵では、なでつけた髪の厚みも、尾を外した外形から読む
        y = np.flatnonzero(tail.any(1)); x, z = S.xy("side", np.array([np.flatnonzero(tail[j]).min() for j in y]), y); x = -x; ok = x > .02; out["back"] = np.clip(table([ratio("back", x[ok], z[ok])], None), np.where(KEYS > -.05, SLICK, .3), 1.75)
    if tied: out["half"] = np.where(KEYS > .35, np.clip(out["half"], SLICK, 1.4 if own else 1.14), np.where(KEYS > -.4, np.maximum(out["half"], SLICK), out["half"]))
    top = np.mean([out[k][4] for k in ("half", "front", "back")]); g = np.clip((KEYS - .55) / .4, 0, 1); g = g * g * (3 - 2 * g); out = {k: q * (1 - g) + top * g for k, q in out.items()}      # 頭頂では、どの向きも同じ高さに
    low = {k: np.where(KEYS > (-.12 if k != "half" else .3), 1.015, .3) for k in out}; low["back"] = low["back"] if tail is None else np.where(KEYS > -.05, 1.015, .3); low["front"] = np.interp(-KEYS, [1., 1.8], [1.05, .3])      # うなじは絞れる。顔の前は、胸へ垂れる束が奥に写っても、顔の面より内へ入れない
    if nape: out["half"] = np.where(KEYS > .35, out["half"], np.minimum(out["half"], np.where(KEYS > -.05, np.maximum(table(half("back", ("back",)), None), SLICK), table(half("back", ("back",)), None)))); low["half"] = np.where(KEYS > .3, 1.015, .3)      # なでつけた髪だけの面。横幅は真後ろの絵から読み、うなじへ向けてすぼめる
    return {"v": KEYS.tolist(), **{k: np.maximum(q, low[k]).round(3).tolist() for k, q in out.items()}}


def solid(h, az, v, up=0.):
    """手本の頭での位置 (…,3)：前・本人の左・高さ（目が 0、あごまでが 1）。up は面から外へ"""
    A, W = np.broadcast_arrays(np.asarray(az, float), np.asarray(v, float)); f = bulk(h, A, W); th = np.clip(W, 0, 1) * 90; w0 = skull(A, ZC); D = {n: _dome(n) for n in ("half", "front", "back")}; g = lambda n, i: np.interp(th, D[n][0], D[n][i] / (D[n][3] if i == 1 else 1)); r = np.where(W >= 0, w0 * blend(A, g("half", 1), g("front", 1), g("back", 1)) * f, w0 * f); dz = blend(A, g("half", 2), g("front", 2), g("back", 2)) * f; a = np.radians(A); e = np.stack([-np.cos(a), np.sin(a)], -1); P = np.concatenate([e * r[..., None], np.where(W >= 0, ZC + dz, to_z(W))[..., None]], -1); n = np.where((W >= 0)[..., None], P - [0, 0, ZC], np.concatenate([e, 0 * e[..., :1]], -1)); return P + n / np.maximum(np.linalg.norm(n, axis=-1, keepdims=True), 1e-9) * np.asarray(up, float)[..., None]


def plane(P, view): return np.stack([{"front": P[..., 1], "back": P[..., 1], "side": P[..., 0]}[view], P[..., 2]], -1)      # その向きの絵の (横, 高さ)


class Chart:
    """絵の (横, 高さ) ⇔ (az, v, up)。その向きから見える側の、髪の面の上。外形より外へはねた毛先は、外形の線の上に置き、はみ出した分を up（外へ）にする"""
    def __init__(s, h, view):
        from scipy.interpolate import LinearNDInterpolator
        import cv2
        s.h, s.view = h, view; rim = dict(front=(90, 270), back=(-90, 90), side=(0, 180))[view]; az = np.linspace(rim[0], rim[1], 91); v = np.r_[np.linspace(1, 0, 41)[:-1], np.linspace(0, -4.6, 116)]; A, W = np.meshgrid(az, v, indexing="ij"); q = plane(solid(h, A, W), view); s.f = LinearNDInterpolator(q.reshape(-1, 2), np.c_[A.ravel(), W.ravel()]); s.edge = [(float(a), v, q[i]) for a, i in ((rim[0], 0), (rim[1], -1))]; s.poly = np.concatenate([q[0], q[-1][::-1]]).astype(np.float32); s.cv = cv2

    def __call__(s, X):
        """(…,2) → (…,3)"""
        X = np.asarray(X, float); sh = X.shape[:-1]; X = X.reshape(-1, 2); o = np.zeros((len(X), 3)); d = np.array([s.cv.pointPolygonTest(s.poly, (float(a), float(b)), True) for a, b in X]); in_ = d >= 0; o[in_, :2] = s.f(X[in_]) if in_.any() else 0; bad = (d < 0) | ~np.isfinite(o[:, 0])
        if bad.any(): i = np.flatnonzero(bad); D = np.stack([np.linalg.norm(q[None] - X[i, None], axis=2) for _, _, q in s.edge]); j = D.min(2).argmin(0); g = D[j, np.arange(len(i))]; k = g.argmin(1); o[i] = np.stack([np.array([a for a, _, _ in s.edge])[j], np.stack([v for _, v, _ in s.edge])[j, k], g.min(1)], 1)
        return o.reshape(*sh, 3)


def corner(C, s=13):
    """閉じた輪郭 C（画素）→ 角の鋭さ（度。凸は＋、へこみは−）と、角の開く向き"""
    a, b = np.roll(C, s, 0) - C, np.roll(C, -s, 0) - C; c = np.degrees(np.arccos(np.clip((a * b).sum(1) / np.maximum(np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1), 1e-9), -1, 1))); z = a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0]; area = (C[:, 0] * np.roll(C[:, 1], -1) - np.roll(C[:, 0], -1) * C[:, 1]).sum(); return c, np.where(z * area < 0, 1, -1), a / np.maximum(np.linalg.norm(a, axis=1, keepdims=True), 1e-9) + b / np.maximum(np.linalg.norm(b, axis=1, keepdims=True), 1e-9)


def _way(P, m, pw=1.35):
    d = np.r_[0, np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))]; g = 1 - (1 - np.linspace(0, 1, m)) ** pw; return np.stack([np.interp(g * d[-1], d, P[:, i]) for i in range(2)], 1)


def claws(mask, top, least=.012, tip=106, m=30, unit=228., lean=9., notch=False):
    """範囲 mask（画素）の輪郭から、毛束の爪を1本ずつ取り出す → [(左の線 (m,2), 右の線 (m,2))]。top は毛の集まる所（画素）。線は top → 毛先。unit は、目からあごまでの画素数"""
    import cv2
    from scipy.ndimage import gaussian_filter1d
    n, lab, st, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8)); w = 4.5 * unit; c_ = max(5, round(.057 * unit)); b_ = max(8, round(.096 * unit))
    if n < 2: return []
    lab = lab == 1 + int(st[1:, 4].argmax()); C = max(cv2.findContours(lab.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0], key=len)[:, 0].astype(float); top = np.asarray(top, float); C = np.roll(C, -int(np.linalg.norm(C - top, axis=1).argmin()), 0); C = C if (C[: len(C) // 3, 0].mean() <= C[-len(C) // 3:, 0].mean()) else np.roll(C[::-1], 1, 0); S = np.stack([gaussian_filter1d(C[:, i], .009 * unit, mode="wrap") for i in range(2)], 1); ang, sg, op = corner(S, c_); L = len(S); gap = int(.022 * w)
    def peaks(ok, score):
        o = []; k = np.flatnonzero(ok)
        for i in k[np.argsort(score[k])]:
            if all(min(abs(i - j), L - abs(i - j)) > gap for j in o): o.append(int(i))
        return sorted(o)
    T = [i for i in peaks((sg > 0) & (ang < tip) & (op[:, 1] < .15), ang) if 8 < i < L - 8]
    if not T: T = [int(S[:, 1].argmax())]
    N = []; keep = [(T[0], T[0])]
    for a, b in zip(T[:-1], T[1:]):      # 隣の先との間の、いちばん奥まった所。浅すぎる切れ込みは、1本にまとめる
        g_, a = keep[-1]; k = np.arange(a, b); s_ = S[k]; e = (S[b] - S[a]) / max(np.linalg.norm(S[b] - S[a]), 1e-6); d = np.abs((s_ - S[a])[:, 0] * e[1] - (s_ - S[a])[:, 1] * e[0]); j = int(d.argmax())
        if d[j] < least * w: q = np.abs(S[b] - S[g_]); keep[-1] = (g_, b) if q[0] > .10 * unit and q[1] < .45 * q[0] else (g_, a) if S[a][1] >= S[b][1] else (b, b); continue
        N.append(int(k[j])); keep.append((b, b))
    T = keep; out = []
    def flow(i, i0, i1):      # 集まる所 → 切れ込み。切れ込みの向きのまま上へ伸びて、top へなめらかに寄る
        p = S[i]; u = lambda q: (p - q) / max(np.linalg.norm(p - q), 1e-6); d = u(S[(i - b_) % L]) + u(S[(i + b_) % L]); d = d / max(np.linalg.norm(d), 1e-6); d = d if d[1] < -.2 else np.array([d[0] * .3, -1.]); d = np.array([np.clip(d[0], lean * d[1], -lean * d[1]), d[1]]); d = d / np.linalg.norm(d); D = np.linalg.norm(p - top); c = p + d * D * .52; g = np.linspace(0, 1, 60)[:, None]; return (1 - g) ** 2 * top + 2 * g * (1 - g) * c + g * g * p
    for j, (t, e) in enumerate(T):
        l = S[: t + 1] if j == 0 else np.concatenate([flow(N[j - 1], 0, 0), S[N[j - 1]: t + 1]]); r = np.concatenate([S[e:], S[:1]])[::-1] if j == len(T) - 1 else np.concatenate([flow(N[j], 0, 0), S[e: N[j] + 1][::-1]]); out.append((_way(l, m), _way(r, m)))
    return (out, [min([S[N[i], 1] for i in (j - 1, j) if 0 <= i < len(N)] or [S[T[j][0], 1]]) for j in range(len(T))]) if notch else out


# ---- 絵の濃さ（作る時だけ使う）
def patches(c, hair, U, far=11.):
    """髪の地の色と違う色の所 0〜1（毛先だけ赤い、内側だけ水色など）と、その場所の地の明るさ。c は LAB、U は目からあごまでの画素"""
    import cv2
    full = hair.shape; k = min(1., 640 / full[0]); c, hair, U = cv2.resize(c, None, fx=k, fy=k, interpolation=cv2.INTER_AREA), cv2.resize(hair.astype(np.uint8), None, fx=k, fy=k, interpolation=cv2.INTER_NEAREST), U * k; up = lambda a: cv2.resize(a, full[::-1], interpolation=cv2.INTER_LINEAR)
    m = cv2.erode(hair.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
    if m.sum() < 50: return np.zeros(full, np.float32), np.zeros(full, bool)
    from scipy.ndimage import distance_transform_edt
    j = distance_transform_edt(~m, return_distances=False, return_indices=True); q = c[j[0], j[1]]; r = min(2 * round(.045 * U) + 1, 61); q = np.stack([cv2.medianBlur(q[..., i].copy(), max(r, 3)) for i in range(3)], -1); return up(q), up(m.astype(np.uint8)) > 0


def make_tone(sheet, colour, parts, zoom=1., soft=False, many=None):
    """手本の絵（原寸の色と色分け）→ <sheet>_tone.png（髪の濃さ 1色）と、髪型ごとの色の並び（暗い線 → つや）。髪でない所と、頭の外形の線は、近い髪の濃さで埋める。soft は、陰影がなだらかな絵のとき、濃い所だけを影とみなす"""
    import cv2
    from PIL import Image
    from scipy.ndimage import distance_transform_edt, gaussian_filter
    Image.MAX_IMAGE_PIXELS = None; load = lambda x: Image.fromarray(x) if isinstance(x, np.ndarray) else Image.open(x).convert("RGB"); c = np.asarray(load(colour)); p = np.asarray(load(parts).resize(c.shape[1::-1], Image.NEAREST)).astype(np.int16); w = c.shape[1] // 4; out = np.zeros([int(v * zoom) for v in c.shape[:2]], np.uint8); ramps = []; names = [*PAL, "cloth", "none"]; col = np.array([*PAL.values(), (255, 255, 255), (0, 0, 0)], np.int16)
    for r in range(c.shape[0] // w):
        S = Sheet(sheet, r); cells = []
        for i in range(4): s = np.s_[r * w:(r + 1) * w, i * w:(i + 1) * w]; k = np.abs(p[s][:, :, None] - col[None, None]).sum(-1).argmin(-1); cells.append((s, cv2.cvtColor(c[s], cv2.COLOR_RGB2LAB)[..., 0].astype(np.float32), k <= 2, k == len(names) - 1))
        odd = [None] * 4
        if many is not None:      # 髪の色が2つ以上ある絵：地と違う色の所は、その色の中での濃淡に直す
            U_ = (S.chin - S.eye) * w; Q = [patches(cv2.cvtColor(c[s], cv2.COLOR_RGB2LAB), h, U_) for s, _, h, _ in cells]; ab = np.concatenate([q[m] for q, m in Q if q.ndim == 3]).astype(float); base_ = np.median(ab[ab[:, 0] > np.percentile(ab[:, 0], 40)], 0)
            for i, (q, m) in enumerate(Q):
                if q.ndim < 3: continue
                d = np.linalg.norm(q[..., 1:].astype(float) - base_[1:], axis=-1); k = np.clip((d - 13) / 8, 0, 1).astype(np.float32); k = cv2.GaussianBlur(k, (0, 0), .02 * U_); odd[i] = k; many.append(float((k[m] > .5).mean())); s, l, h, v = cells[i]; low = cv2.GaussianBlur(q[..., 0].astype(np.float32), (0, 0), .03 * U_); cells[i] = (s, l + k * (base_[0] - low), h, v)
        L = np.concatenate([l[cv2.erode(h.astype(np.uint8), np.ones((5, 5))) > 0] for _, l, h, _ in cells]); H = np.histogram(L, 128, (0, 256))[0]; H = gaussian_filter(H.astype(float), 1.5); base = float(H.argmax() * 2 + 1); lo, hi = np.percentile(L, [.8, 99.6]); lo, hi = min(lo, base * .62), max(hi, base + 14); B = lambda l: np.interp(l, [lo, base - .55 * (base - lo), base, hi], [.04, .42, .80, 1.])
        if soft and (np.median(np.abs(B(L) - .70) < .08) or np.mean((B(L) > .62) & (B(L) < .78)) > .35): t = np.percentile(L, [1.5, 5, 15, 42, 97]); t = np.maximum.accumulate(t + np.arange(5) * .5); B = lambda l: np.interp(l, t, [.10, .40, .62, .80, 1.])
        y = (np.arange(w) + .5) / w; high = (S.eye - y) / (S.chin - S.eye) > -.15; X = []
        for s, l, h, void in cells:
            hair = h.astype(np.uint8); b = B(l).astype(np.float32); U = (S.chin - S.eye) * w; d = lambda r: cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * round(r) + 1,) * 2); near = cv2.dilate((~h).astype(np.uint8), d(.050 * U)) > 0; thin = cv2.morphologyEx(b, cv2.MORPH_CLOSE, d(.030 * U)) - b; ok = (cv2.erode(hair, d(.020 * U)) > 0) & ~(near & (cv2.dilate((thin > .10).astype(np.uint8), d(1)) > 0)); rim = cv2.dilate(void.astype(np.uint8), d(.045 * U)) > 0; ok &= ~(rim & high[:, None]); own_ = ok if odd[len(X)] is None else ok & (odd[len(X)] < .2); X.append((B(l)[own_], c[s][own_]))
            if ok.any(): j = distance_transform_edt(~ok, return_distances=False, return_indices=True); q_ = b[j[0], j[1]]; q_ = np.where(ok, b, cv2.GaussianBlur(q_, (0, 0), .016 * U)); b = q_.astype(np.float32)
            if zoom != 1: b = cv2.resize(b, None, fx=zoom, fy=zoom, interpolation=cv2.INTER_CUBIC)
            out[tuple(slice(int(a.start * zoom), int(a.stop * zoom)) for a in s)] = (b.clip(0, 1) * 255).round().astype(np.uint8)
        b, q = np.concatenate([x[0] for x in X]), np.concatenate([x[1] for x in X]); R = []
        for e in np.linspace(0, 1, 9): k = np.abs(b - e) < .05; R.append(np.median(q[k], 0) if k.sum() > 40 else None)
        g = [i for i, x in enumerate(R) if x is not None]; R = np.stack([np.interp(range(9), g, [R[i][a] for i in g]) for a in range(3)], 1); R[0] = R[1] * .72 if R[0].sum() > R[1].sum() * .8 else R[0]; ramps.append(["#" + "".join(f"{int(round(v)):02x}" for v in x) for x in R])
    Image.fromarray(out).save(DIR / f"{sheet}_tone.png", optimize=True); return ramps


def _clean(S, view, names):
    """範囲の図。眉のような横に細い線は、髪に数えない"""
    import cv2
    k = S.mask(view, *names).astype(np.uint8); w = S.w;  k = cv2.morphologyEx(k, cv2.MORPH_OPEN, np.ones((max(3, round(.016 * w)), 1), np.uint8)); k = cv2.morphologyEx(k, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)))
    if getattr(S, "colour", None) is None: return k > 0
    # 色分けの絵は、細くとがった毛先が欠けている。色の絵で、背景と違う所を先端まで足す（目より下だけ。肌・服・ほかの髪のそばの線は、その輪郭線なので足さない）
    c = S.cell(S.colour, view).astype(np.int16); p = S.cell(S.im, view); bg = np.median(np.concatenate([c[:8].reshape(-1, 3), c[:, :8].reshape(-1, 3), c[:, -8:].reshape(-1, 3)]), 0); ink = np.abs(c - bg).sum(-1) > 60; free = np.abs(p).sum(-1) < 40; r = round(.30 * S.u); low = (S.eye * S.w - np.arange(S.w)) / S.u < .12; ink &= low[:, None]; H_ = c[cv2.erode(k, np.ones((3, 3), np.uint8)) > 0]; H_ = np.unique(H_ // 12, axis=0, return_counts=True) if len(H_) else (np.zeros((0, 3)), np.zeros(0)); H_ = H_[0][H_[1] > .0012 * max(H_[1].sum(), 1)] * 12 + 6; i_ = np.argwhere(ink); ok_ = np.zeros(len(i_), bool)
    for a in range(0, len(i_), 20000): ok_[a:a + 20000] = (np.abs(c[tuple(i_[a:a + 20000].T)][:, None] - H_[None]).max(2) < 16).any(1) if len(H_) else False      # 髪の中にある色だけ（服や肌の輪郭線を拾わない）
    ink[:] = False; ink[tuple(i_[ok_].T)] = True; near = cv2.dilate(k, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1,) * 2)) > 0; other = cv2.dilate((~free & ~(k > 0) & ~S.mask(view, *names)).astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * round(.055 * S.u) + 1,) * 2)) > 0
    m = S.mask(view, *names)
    if "front" in names or view == "side":      # 前髪・横髪と同じ色で塗られた眉は、上にも下にも肌がある細い横線。毛先を足し戻すときに拾わない
        t = m & ~(k > 0); sk = S.mask(view, "skin", "eye"); d = max(4, round(.10 * S.u)); up, dn = (np.stack([np.roll(sk, g * o, 0) for o in range(1, d)]).any(0) for g in (1, -1)); t = cv2.morphologyEx((t & up & dn).astype(np.uint8), cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8)); _, lb, st, _ = cv2.connectedComponentsWithStats(t, connectivity=8); m = m & ~np.isin(lb, [i for i in range(1, len(st)) if st[i, 2] > 1.6 * st[i, 3]])
    q = ((k > 0) | m | (ink & free & near & ~other)).astype(np.uint8); n, lab = cv2.connectedComponents(q, connectivity=8); keep = np.unique(lab[k > 0]); return np.isin(lab, keep[keep > 0])


def outer(S, view, h):
    """外形が、髪の面 h から外へはね出す量 (高さ, 量)。横（front）と後ろ（side）"""
    n = "half" if view == "front" else "back"; o = np.zeros(200); z = np.linspace(1.4, -6, 200)
    for sg in ((1, -1) if view == "front" else (-1,)):
        k = S.mask(view, "front", "side", "back"); y = np.flatnonzero(k.any(1)); e = np.array([np.flatnonzero(k[j]).max() if sg > 0 else np.flatnonzero(k[j]).min() for j in y]); x, zz = S.xy(view, e, y); v, f = ratio(n, np.maximum(x * sg, .05), zz); d = np.maximum((f - np.interp(v, h["v"][::-1], h[n][::-1])) * _dome(n)[3], 0); o = np.maximum(o, np.interp(z, zz[::-1], d[::-1], left=0, right=0))
    return z, o


def trace(sheet, row, tied=False, cut=52., least=(.010, .008, .0065), raw=None, back=True, side=True, under=True, front=True, wide=None, fall=None, part=False):
    """見本1つ → drape の中身 {"hull", "leaves"}。前髪は正面、横髪と耳の後ろは真横（左右に写す）、後ろは真後ろの絵から読む。part は前髪の無い分け目：額のわきへ流れる分を、横髪の色のまま正面の絵から読む"""
    import cv2
    S = Sheet(sheet, row)
    if raw:      # 原寸の色分けから読む
        from PIL import Image
        Image.MAX_IMAGE_PIXELS = None; a = np.asarray(Image.open(raw).convert("RGB")).astype(np.int16); col = np.array([*PAL.values(), (255, 255, 255), (0, 0, 0)], np.int16); w = a.shape[1] // 4; rows = a.shape[0] // w; c = a[row * w:(row + 1) * w]; k = np.abs(c[:, :, None] - col[None, None]).sum(-1).argmin(-1); im = np.zeros((rows * w, 4 * w, 3), np.int16); im[row * w:(row + 1) * w] = col[k]; S.im, S.w = im, w; S.u = (S.chin - S.eye) * w; q = str(raw).replace("_parts", ""); S.colour = np.asarray(Image.open(q).convert("RGB").resize((4 * w, rows * w), Image.LANCZOS)) if q != str(raw) and Path(q).is_file() else None      # 色分けの絵と大きさをそろえる
    h = hull(S, tied, 9 * S.w // 512 | 1); w = S.w; out = []; yy, xx = np.mgrid[:w, :w]; flip = ((np.array([1., -6]), np.zeros(2)),) * 2 if tied else (outer(S, "front", h), outer(S, "side", h))      # 結ぶ髪の外形には尾が入るので、毛先のはねは読まない
    def px(view, q): x = q[..., 0] * (-1 if view == "back" else 1); return np.stack([x * S.u + S.x0[view] * w - .5, S.eye * w - q[..., 1] * S.u - .5], -1)
    def side_of(view, az):      # 向き az の線より後ろの範囲
        v = np.r_[np.linspace(1, 0, 40), np.linspace(-.05, -4.6, 80)]; a = px(view, plane(solid(h, az, v), view)); return np.interp(np.arange(w), a[:, 1], a[:, 0])
    def add(name, view, k, lead, few, zone, **more):
        y, x = np.nonzero(k)
        if len(y) < 60: return
        top = (float(x[y < y.min() + .006 * w].mean()), float(y.min())) if lead is None else lead
        for i, (a, b) in enumerate(claws(k, top, few, unit=S.u)):
            q = [np.stack(S.xy(view, e[:, 0], e[:, 1]), 1) for e in (a, b)]; z = q[0][-1][1]; e = [float(np.interp(z + g, f[0][::-1], f[1][::-1])) for f in flip for g in (0,)]; lift = max(0., e[0]) if view == "side" else max(0., e[1]) if view == "back" else 0.; out.append(dict(id=f"{name} {i + 1}", view=view, zone=zone, L=q[0].round(3).tolist(), R=q[1].round(3).tolist(), **({"flip": round(min(lift, .5), 3)} if lift > .03 else {}), **more))
    crown = lambda view: tuple(px(view, plane(solid(h, 0., .985), view)))
    if fall: out += drape(S, h, fall)
    if not tied and back:
        k = _clean(S, "back", ("back",)); a, b = side_of("back", cut + 3), side_of("back", -cut - 3); k &= (xx > np.minimum(a, b)[:, None]) & (xx < np.maximum(a, b)[:, None]); add("後ろ", "back", k, crown("back"), least[2], "C1")
        k = _clean(S, "side", ("back",)); k &= xx > side_of("side", cut - 3)[:, None]; add("横後ろ", "side", k, crown("side"), least[2], "C1", mirror=True)
    k = _clean(S, "side", ("front",)); hi = np.clip(((S.eye * w - yy) / S.u - .60) / .3, 0, 1); k &= xx < side_of("side", 147.)[:, None] * (1 - hi) + side_of("side", 166.)[:, None] * hi; under and add("前髪の下", "side", k, None, least[0], "A", mirror=True, up=-.02, under=True)
    k = _clean(S, "side", ("side",)); zz = (S.eye * w - yy) / S.u; k = k & ~((zz > -.05) & ((xx - S.x0["side"] * w) / S.u > .84)) if part else k; side and add("横髪", "side", k, None, least[1], "B", mirror=True, up=.025, tuck=4.5 if tied else 1.)
    k = _clean(S, "front", ("front",)); k = _clean(S, "front", ("side",)) & (zz > .06) & (np.abs(xx - S.x0["front"] * w) < .80 * S.u) if part else k; k = k & (np.abs(xx - S.x0["front"] * w) < wide * S.u) if wide else k; front and add("前髪", "front", k, None, least[0], "A", up=.012, tuck=2.); return dict(hull=h, cheek=cheek(S), leaves=out)


CHEEK = np.array([(1.6, 1.2, .9), (1.30, .97, .30), (1.24, .96, .34), (1., .86, .50), (.85, .79, .57), (.7, .755, .62), (.5, .72, .675), (.3, .71, .69), (0, .70, .69), (-.3, .73, .62), (-.55, .80, .53), (-.8, .73, .60), (-1.2, .70, .62)])      # 顔のわきの束の、前の縁 [高さ, 前後, 左右]
OUTER = np.array([(1.6, .9), (1.3, .7), (1., 1.0), (.7, 1.02), (.5, .96), (.3, .95), (0, .92), (-.3, .85), (-.55, .74), (-.8, .74), (-1.2, .74)])      # 同じ束の、耳の側の縁 [高さ, 左右]


def cheek(S):
    """顔のわきの束の前の縁を、正面の絵（左右）と真横の絵（前後）から読む。髪はここで頬に沿って回り込み、外形の丸みより内側を通る"""
    a, b = S.mask("front", "side", clean=5), S.mask("side", "side", clean=5); z = CHEEK[:, 0]; o = np.c_[CHEEK, np.interp(-CHEEK[:, 0], -OUTER[:, 0], OUTER[:, 1])]; lift = round(.03 * S.u)
    for i, h in enumerate(z):
        if h > .75 or h < -.35: continue      # あごの近くは、先の長さの違う束が重なって読めない。上の値から続ける
        j = int(round(S.eye * S.w - h * S.u)); r = np.s_[max(j - lift, 0): j + lift + 1]; y, e = [], []
        for sg in (1, -1): k = [np.abs(S.xy("front", np.flatnonzero(l), 0)[0]) for l in ((a[q] & ((np.arange(S.w) > S.x0["front"] * S.w) == (sg > 0))) for q in range(r.start, r.stop))]; k = [q for q in k if len(q)]; k and (y.append(np.median([q.min() for q in k])), e.append(np.median([q.max() for q in k])))
        x = [S.xy("side", np.flatnonzero(b[q]).max(), 0)[0] for q in range(r.start, r.stop) if b[q].any()]
        if y and abs(np.mean(y) - o[i, 2]) < .12: o[i, 2] = np.mean(y)
        if e and abs(np.mean(e) - o[i, 3]) < .15: o[i, 3] = np.mean(e)
        if x and abs(np.median(x) - o[i, 1]) < .22: o[i, 1] = np.median(x)
    from scipy.ndimage import gaussian_filter1d
    i = int(np.flatnonzero(z <= -.3)[0]); low = z < z[i]; o[low, 1] = o[i, 1] + .01; o[low, 2] = o[i, 2] - .01; o[low, 3] = o[i, 3] - .05; g = np.arange(1.6, -1.61, -.05); o = np.c_[g, gaussian_filter1d(np.stack([np.interp(-g, -z, o[:, k]) for k in (1, 2, 3)], 1), 2.4, axis=0, mode="nearest")][::3]
    return o.round(3).tolist()


def drawn(name, view, root, left, P, right, zone="A", m=30, **more):
    """絵の線を手でなぞった束。root 毛の集まる所、left・right 両わきの線の途中の点（root から順）、P は左から右へ ("n", 横, 高さ) 切れ込み・("t", …) 毛先（続けて2つ書くと、まっすぐな切り口）・("m", …) 途中の点。最初と最後は n"""
    from scipy.interpolate import PchipInterpolator
    xy = lambda p: np.asarray(p[-2:], float); root = np.asarray(root, float); N = [i for i, p in enumerate(P) if p[0] == "n"]; out = []
    def curve(Q, n=80): Q = np.asarray(Q, float); d = np.r_[0, np.cumsum(np.linalg.norm(np.diff(Q, axis=0), axis=1))]; return PchipInterpolator(d, Q)(np.linspace(0, d[-1], n)) if len(Q) > 2 else Q[0] + (Q[1] - Q[0]) * np.linspace(0, 1, n)[:, None]
    def flow(i):      # 集まる所 → 切れ込み。切れ込みの向きのまま上へ伸びる
        p = xy(P[i]); u = lambda q: (p - q) / max(np.linalg.norm(p - q), 1e-6); d = u(xy(P[i - 1])) + u(xy(P[i + 1])); d /= max(np.linalg.norm(d), 1e-6); d = d if d[1] > .2 else np.array([d[0] * .3, 1.]); d /= np.linalg.norm(d); c = p + d * np.linalg.norm(p - root) * .5; g = np.linspace(0, 1, 60)[:, None]; return (1 - g) ** 2 * root + 2 * g * (1 - g) * c + g * g * p
    for j, (a, b) in enumerate(zip(N[:-1], N[1:])):
        t = [i for i in range(a, b) if P[i][0] == "t"]; l, r = [xy(P[i]) for i in range(a, t[0] + 1)], [xy(P[i]) for i in range(b, t[-1] - 1, -1)]; l = curve([root, *left, *l]) if j == 0 else np.concatenate([flow(a), curve(l)[1:]]); r = curve([root, *right, *r]) if j == len(N) - 2 else np.concatenate([flow(b), curve(r)[1:]]); out.append(dict(id=f"{name} {j + 1}", view=view, zone=zone, L=_way(l, m).round(3).tolist(), R=_way(r, m).round(3).tolist(), **more))
    return out


def reach(ops, vt):
    """見本の毛先（いちばん低い束）を、高さ vt（あご -1・肩 -2・胸 -3・腰 -4）へ合わせる、長さの倍率"""
    z = [min(p[-1] for k in ("L", "R", "A", "B") if k in l for p in l[k]) for q in ops if q["op"] == "fit" for l in q["leaves"] if l.get("zone") != "A"] + [min(p[2] for p in q["line"]) for q in ops if "line" in q]
    return float(np.clip((vt + .1) / min(float(to_v(min(z))) + .1, -.05), .05, 8.)) if z else 1.


def _rows(t, z): t = np.asarray(t, float); o = np.argsort(t[:, 0]); return np.interp(z, t[o, 0], t[o, 1])


def curtain(h, spec, cut=.60, m=22, fall=(.45, -.15)):
    """背中へ垂れる長い髪 → 束。spec = {"half": [[高さ, 横幅の半分], …], "back": [[高さ, 後ろの面の前後位置], …], "edge": [[高さ, 横の端の前後位置], …], "n": 本数, "tip": [まん中の毛先の高さ, 端の毛先の高さ], "wave": [量, 1波の長さ, 始まる高さ]}。頭のまわりは髪の面 h に沿い、あごの下から、背中を覆う幕の形へ移る"""
    n = int(spec.get("n", 13)); rng = np.random.default_rng(int(spec.get("seed", 3))); e = np.linspace(-1, 1, n + 1); e = np.sign(e) * np.abs(e) ** .92; A0 = float(spec.get("around", 112)); out = []; w = spec.get("wave")
    def at(s, z, phase=0.):
        P = solid(h, s * A0, np.where(z >= ZC, 0, to_v(z))); y = _rows(spec["half"], z) * np.sin(s * np.pi / 2); b, f = _rows(spec["back"], z), _rows(spec["edge"], z); x = b + (f - b) * (1 - np.cos(s * np.pi / 2)); k = np.clip((fall[0] - z) / (fall[0] - fall[1]), 0, 1); k = (k * k * (3 - 2 * k))[:, None]; Q = P * (1 - k) + np.stack([x, y, z], -1) * k
        if w: a = np.clip((w[2] - z) / 1.2, 0, 1) * w[0]; g = 2 * np.pi * (w[2] - z) / w[1] + phase; Q = Q + np.stack([-.55 * a * np.cos(g), a * np.sin(g) * (np.sign(s) if s else 1), 0 * z], -1)
        return Q
    for i in range(n):
        c = (e[i] + e[i + 1]) / 2; tip = spec["tip"][0] + (spec["tip"][1] - spec["tip"][0]) * abs(c) ** 1.6 + rng.uniform(-1, 1) * float(spec.get("jit", .10)); v = np.linspace(.985, 0, 8)[:-1]; z = np.r_[np.zeros(7), np.linspace(ZC, tip, m - 7)]; ph = i * float(spec.get("step", .35)); L = []
        for q in (e[i], e[i + 1]): X = at(q, np.where(np.arange(m) < 7, ZC, z), ph); X[:7] = solid(h, q * A0, v); L.append(X)
        g = np.clip((np.arange(m) / (m - 1) - (1 - float(spec.get("claw", .16)))) / float(spec.get("claw", .16)), 0, 1); mid = (L[0] + L[1]) / 2 + (L[1] - L[0]) * (.18 * rng.choice([-1, 1]) * g ** 2)[:, None]; k = (1 - g ** 1.7 * (1 - float(spec.get("blunt", .02))))[:, None]; A, B = (mid + (X - mid) * k for X in L); out.append(dict(id=f"後ろ {i + 1}", view="back" if abs(c) < cut else "side", zone="C1", A=A.round(3).tolist(), B=B.round(3).tolist(), clear=-1, rows=70, seam=.2, up=.012 * (i % 2)))
    return out


def _sickle(A, B, g, claw=.4, blunt=.02, bias=.42):
    """毛先を鎌の形に細める。片方の縁はまっすぐ続き、もう片方が寄って、先でとがる（両側から同じだけ細めると、しずくのように丸く見える）。bias の符号で、先がどちらの縁へ流れるか"""
    t = np.clip((g - (1 - claw)) / claw, 0, 1); w = 1 - t ** 1.2 * (1 - blunt); c = np.clip(.5 + bias * t ** .8, w / 2, 1 - w / 2)[:, None]; w = w[:, None]; return A + (B - A) * (c - w / 2), A + (B - A) * (c + w / 2)


def _fall(h, spec, s, z, fall=(.45, -.15)):
    """背中を覆う幕の上の位置。s は横（-1〜1。0 が真後ろ）、z は高さ。頭のまわりは髪の面 h に沿い、あごの下から幕の形へ移る"""
    A0 = float(spec.get("around", 112)); P = solid(h, s * A0, np.where(z >= ZC, 0, to_v(z))); b, f = _rows(spec["back"], z), _rows(spec["edge"], z); k = np.clip((fall[0] - z) / (fall[0] - fall[1]), 0, 1); k = (k * k * (3 - 2 * k))[:, None]; c = np.clip(np.abs(s), 0, 1)
    return P * (1 - k) + np.stack([b + (f - b) * (1 - np.cos(c * np.pi / 2)), _rows(spec["half"], z) * np.sin(np.clip(s, -1, 1) * np.pi / 2), z], -1) * k


def drape(S, h, spec, m=46, least=.0065):
    """背中へ垂れる長い髪を、真後ろの絵の輪郭から束ごとに起こす。束の幅・割れ目・毛先の流れは絵のまま、奥行きは幕の形（curtain と同じ書き方の half・back・edge）から決める"""
    from scipy.ndimage import gaussian_filter1d, maximum_filter1d, minimum_filter1d
    k = _clean(S, "back", ("back",)); y_, x_ = np.nonzero(k); top = (float(x_[y_ < y_.min() + .006 * S.w].mean()), float(y_.min())); A0 = float(spec.get("around", 112)); C, cut_ = claws(k, top, spec.get("least", least), unit=S.u, m=160, lean=.22, notch=True); out = []; low = max(float(a[-1, 1]) for a, _ in C)
    y_ = np.flatnonzero(k.any(1)); e = np.array([[np.flatnonzero(k[j]).min(), np.flatnonzero(k[j]).max()] for j in y_]); e = np.abs(np.stack([S.xy("back", e[:, i], y_)[0] for i in (0, 1)])).min(0); zz = S.xy("back", 0 * y_, y_)[1]; n_ = int(.45 * S.u); e = maximum_filter1d(minimum_filter1d(e, n_), n_); j = int(np.where(zz < 0, e, 0).argmax()); e[j:] = e[j]; e = gaussian_filter1d(e, .16 * S.u, mode="nearest"); spec = {**spec, "half": np.c_[zz, e][:: max(1, int(.1 * S.u))].tolist()}; soft = lambda r: np.arcsin(.96 * np.clip(r, -1, 1)) / np.arcsin(.96)      # 横幅は、絵の外形（はねを除く）
    v = np.linspace(.985, 0, 9)[:-1]
    def across(q):      # 真後ろの絵の (横, 高さ) → 幕の上の横の位置 s
        y, z = q.T; w = solid(h, 90., np.where(z >= ZC, 0, to_v(z)))[..., 1]; a = 90 * soft(y / w) / A0; b = soft(y / _rows(spec["half"], z)); g = np.clip((.45 - z) / .60, 0, 1); g = g * g * (3 - 2 * g); return a * (1 - g) + b * g
    for i, (a, b) in enumerate(C):
        q = []
        for e, last in ((a, i == 0), (b, i == len(C) - 1)):
            e = np.stack(S.xy("back", e[:, 0], e[:, 1]), 1); j = int(np.flatnonzero(e[:, 1] >= ZC)[-1]); t = (ZC - e[j, 1]) / min(e[j + 1, 1] - e[j, 1], -1e-6); q.append((_way(np.concatenate([[e[j] + (e[j + 1] - e[j]) * np.clip(t, 0, 1)], e[j + 1:]]), m, 1.6), last))
        mid = (q[0][0] + q[1][0]) / 2; L = []
        for e, last in (*q, (mid, False)):
            s = gaussian_filter1d(across(e), 1.2, mode="nearest"); sg = np.sign(np.median(s)); t_ = np.clip((np.linspace(0, 1, m) - .45) / .4, 0, 1); t_ = t_ * t_ * (3 - 2 * t_); s = sg * (1 - t_) + s * t_ if last else s; X = _fall(h, spec, s, e[:, 1]); g_ = np.clip((.45 - e[:, 1]) / .60, 0, 1); g_ = g_ * g_ * (3 - 2 * g_) * (t_ if last else 1.); X[:, 1] = X[:, 1] * (1 - g_) + e[:, 0] * g_; L.append(np.concatenate([solid(h, s[0] * A0, v), X]))
        c = abs(float(np.mean(across(mid)))); out.append(dict(id=f"後ろ {i + 1}", view="back" if c < .70 else "side", zone="C1", A=L[0].round(3).tolist(), B=L[1].round(3).tolist(), M=L[2].round(3).tolist(), clear=-1, rows=96, seam=round(float(np.interp((S.eye * S.w - cut_[i]) / S.u, mid[::-1, 1], np.linspace(1, 8 / (7 + m), m))) * .96, 3), up=round(.045 * min((low - float(a[-1, 1])) / S.u / 2.5, 1.) + .004 * (i % 2), 4)))      # 先が短い束ほど、外側に重なる
    return out


def edges(name, A, B, n=1, view="front", tips=None, **more):
    """2本の縁 A・B（手本の頭での位置 [前, 左, 高さ] の並び）の間を n 本の束に分ける。tips は束ごとの長さ 0〜1"""
    from scipy.interpolate import PchipInterpolator
    g = 1 - (1 - np.linspace(0, 1, 44)) ** 1.25; f = lambda P: (lambda P, d: PchipInterpolator(d / d[-1], P)(g))(np.asarray(P, float), np.r_[0, np.cumsum(np.linalg.norm(np.diff(np.asarray(P, float), axis=0), axis=1))]); A, B = f(A), f(B); out = []; tips = tips or [1.] * n; claw = float(more.pop("claw", .3)); blunt = float(more.pop("blunt", .004)); bias = more.pop("bias", .42)
    for i in range(n):
        a, b = A + (B - A) * i / n, A + (B - A) * (i + 1) / n; t = g * tips[i]; a, b = (np.stack([np.interp(t, g, X[:, c]) for c in range(3)], 1) for X in (a, b)); a, b = _sickle(a, b, g, claw, blunt, bias if np.isscalar(bias) else bias[i]); out.append(dict(id=f"{name} {i + 1}", view=view if isinstance(view, str) else view[i], zone=more.get("zone", "B"), A=a.round(3).tolist(), B=b.round(3).tolist(), up=.012 * (i % 2) + float(more.get("up", 0)), **{x: v for x, v in more.items() if x not in ("up", "zone")}))
    return out


ART_BACK = [[1.5, 0], [.45, .90], [.2, .87], [0, .78], [-.2, .64], [-.4, .47], [-.6, .33], [-.8, .27]]; ART_HALF = [[1.5, 0], [.45, .975], [.2, .97], [0, .92], [-.2, .85], [-.4, .72], [-.6, .52], [-.8, .36]]      # 絵の、なでつけた髪の外形（下半分）
NAPE = [[0, -.55], [25, -.64], [45, -.56], [60, -.40], [75, -.16], [86, .10], [105, .16], [118, .26], [180, .8]]      # 絵の生え際の高さ


def nape(S, h):
    """なでつけた髪の下の端を、真後ろと真横の絵から読む → slick の low [[まん中からの向き, 高さ], …]"""
    from scipy.ndimage import median_filter
    G = np.arange(0, 181, 9.); own = np.interp(G, *np.array(NAPE, float).T); out = own.copy(); side = without_tail(S, S.mask("side", "front", "side", "back", clean=5))
    for view, k, lo, hi in (("back", S.mask("back", "back", clean=5), -1, 52), ("side", None if side is None else side & S.mask("side", "back", clean=5), 12, 96)):
        if k is None or k.sum() < 200: continue
        px = np.flatnonzero(k.any(0))[::3]; y = np.array([np.flatnonzero(k[:, i]).max() for i in px]); x, z = S.xy(view, px, y); a = np.abs(Chart(h, view)(np.stack([x, z], -1))[:, 0]); ok = z < .35
        for i, g in enumerate(G):
            q = ok & (np.abs(a - g) < 6)
            if lo < g <= hi and q.sum() > 1: out[i] = max(float(np.median(z[q])), own[i] if g > 60 else -9)      # 耳の後ろは、耳にかぶせない
    out[:2] = np.minimum(out[:2], out[2]); return np.c_[G, median_filter(out, 3, mode="nearest")].round(3).tolist()


def flare(S, h, L, least=.07):
    """真横の絵の束の毛先が、横へどれだけ開くか（真横の絵には写らない）を、正面の絵の外形の、はねた先から読む。はねた先ごとに、高さのいちばん近い束1つへ渡す → {id: 開き}"""
    from scipy.signal import find_peaks
    k = S.mask("front", "front", "side", "back", clean=3); P = solid(h, np.full(120, 90.), np.linspace(1, -3, 120)); out = {x["id"]: [] for x in L}; half = lambda z: np.interp(z, P[::-1, 2], P[::-1, 1])      # 本体の、横幅の半分
    for i in (0, 1):
        y = np.flatnonzero(k.any(1))[::2]; px = np.array([np.flatnonzero(k[j]).min() if i else np.flatnonzero(k[j]).max() for j in y]); x, z = S.xy("front", px, y); up = np.abs(x) - half(z); q, _ = find_peaks(np.r_[0, up, 0], prominence=least * .6)
        for j in q - 1:
            if up[j] < least: continue
            d = [abs(float(l["L"][-1][1] + l["R"][-1][1]) / 2 - z[j]) for l in L]; n = int(np.argmin(d))
            if d[n] < .4: out[L[n]["id"]].append(float(up[j]))
    return {n: round(float(np.clip(max(v), 0, .6)), 3) if v else .02 for n, v in out.items()}


def combed(h, knot, low=NAPE, n=9, ring=.10, name="なでつけ", rag=.05, m=40, blank=("back",), **more):
    """結び目へなでつけた髪：束の1本1本が、生え際から頭の面に沿って結び目へ集まる。根元（lines の始まり）は結び目、先は生え際。左右対称。low は [うなじのまん中からの向き, 下の端の高さ]、rag はうなじの毛先のふぞろい、blank は絵の濃さを読まない向き（真後ろの絵は、うなじの淡い陰りが濃い影に変わって段々に見えるため、既定で読まない）"""
    K = np.asarray(knot, float); c = np.array([0, 0, ZC]); ax = (K - c) / np.linalg.norm(K - c); out = []; g = np.linspace(0, 1, m)
    e = np.linspace(0, 1, n + 1); az = 180 * e ** 1.08; on = lambda X: solid(h, *measure(X)[:2])
    def foot(a, lift=0.): z = _rows(low, a) + lift; return solid(h, np.full(3, float(a)), np.full(3, float(to_v(z) if z < ZC else np.degrees(np.arctan2((z - ZC) / TOP, 1.)) / 90)))[0]
    def path(E):
        d = E - K; d = d - (d @ ax) * ax; d = d / max(np.linalg.norm(d), 1e-6); A = K + ring * d; X = on(A + (E - A) * g[:, None]); w = np.clip(1 - g / .16, 0, 1)[:, None] ** 2; X = X * (1 - w) + (A + (X[0] - A) * .0 + (X - X[0])) * w; s_ = np.r_[0, np.cumsum(np.linalg.norm(np.diff(X, axis=0), axis=1))]; return np.stack([np.interp(np.linspace(0, s_[-1], m), s_, X[:, i]) for i in range(3)], 1)
    for i, (a, b) in enumerate(zip(az[:-1], az[1:])):
        j = rag * (.4 + .6 * (i % 2)) if a < 75 else 0.; A, B, M = path(foot(a)), path(foot(b)), path(foot((a + b) / 2, -j)); view = "back" if b < 52 else "side"
        out.append(dict(id=f"{name} {i + 1}", view=view, zone="C1", A=A.round(3).tolist(), B=B.round(3).tolist(), M=M.round(3).tolist(), comb=1, up=-.02, seam=1., lap=.014, round=0, bulge=0, tuck=0, thick=2.5, relief=.8, rows=48, mirror=True, **({"blank": 1} if view in blank or "back" in blank and b < 76 else {}), **more))
    return out


def slick(h, low=NAPE, cut=50., n=(5, 4), top=118., hand="both", skin=.075, blank=(), name="なでつけ", **more):
    """頭になでつけた髪 → 頭の面に沿う束。low は [向き, 下の端の高さ] の並び。skin は頭の肌からの厚み。blank は絵を写さない側（"left"・"right"）"""
    if skin is None: skin_, skin = None, .075      # 絵のかさ（hull）に沿わせる
    else: skin_ = skin
    out = []; m = 20; E = np.r_[np.linspace(cut, top, n[1] + 1)]; J = [(a, b, "back", 0) for a, b in zip(np.linspace(-cut, cut, n[0] + 1)[:-1], np.linspace(-cut, cut, n[0] + 1)[1:])] + [(a, b, "side", s) for a, b in zip(E[:-1], E[1:]) for s in ((1, -1) if hand == "split" else (0,))]
    for i, (a, b, view, s) in enumerate(J):
        L = []; V_ = []
        for q in (a, b):
            z1 = _rows(low, abs(q)); z = np.r_[np.zeros(9), np.linspace(ZC, min(z1, ZC - .01), 12)[1:]] if z1 < ZC else np.zeros(20); v = np.linspace(.985, float(measure(np.array([-np.cos(np.radians(q)) * skull(q, z1), np.sin(np.radians(q)) * skull(q, z1), z1]))[1]) if z1 >= ZC else 0, 9 if z1 < ZC else 20); X = solid(h, q, v); c, d = np.cos(np.radians(q)), np.sin(np.radians(q))
            if z1 < ZC and skin_ is None: X = np.concatenate([X, solid(h, np.full(11, q), to_v(z[9:]))]); v = np.r_[v, to_v(z[9:])]
            elif z1 < ZC: z = z[9:]; r = ((abs(c) / (_rows(ART_BACK, z) if c > 0 else np.full(len(z), 1.2))) ** 2.2 + (abs(d) / _rows(ART_HALF, z)) ** 2.2) ** (-1 / 2.2); X = np.concatenate([X, np.stack([-c * r, d * r, z], -1)]); v = np.r_[v, to_v(z)]
            d_ = np.r_[0, np.cumsum(np.linalg.norm(np.diff(X, axis=0), axis=1))]; g = lambda M: np.stack([np.interp(np.linspace(0, d_[-1], m), d_, M[:, k]) for k in range(M.shape[1])], 1); L.append(g(X)); V_.append(g(v[:, None])[:, 0])
        side = "left" if s > 0 else "right"; o = dict(id=f"{name} {i + 1}", view=view, zone="C1", A=L[0].round(3).tolist(), B=L[1].round(3).tolist(), v=[x.round(3).tolist() for x in V_], az=[float(a), float(b)], skin=skin, seam=1., lap=.012, bulge=0, tuck=0, thick=2.5, relief=.8, rows=48, **more)
        if skin_ is None: o.pop("skin"); o.update(comb=1, up=-.02)
        if view == "side" and s == 0: o["mirror"] = True
        if s < 0: o["flip_y"] = True
        if s and side in blank: o["blank"] = True
        out.append(o)
    return out


def tuft(name, C, width, body=.6, claw=.55, bias=.4, twist=0., m=40, view="side", mirror=True, **more):
    """はね毛：頭の面に沿って流れてきて、先が反り返る立体の束。C は手本の頭での中心線 [前, 左, 高さ] の並び（正面の絵から左と高さ、真横の絵から前後を読む）。width は幅、body は 厚み÷幅、twist は先でのひねり（度）。付け根は細くとがらせて、下の束の間から出す"""
    from scipy.interpolate import CubicSpline, PchipInterpolator
    C = np.asarray(C, float); d = np.r_[0, np.cumsum(np.linalg.norm(np.diff(C, axis=0), axis=1))]; g = np.linspace(0, 1, m); q = CubicSpline(d / d[-1], C)(g); T = np.gradient(q, axis=0); T /= np.linalg.norm(T, axis=1, keepdims=True); O = np.c_[q[:, 0] - .10, q[:, 1], np.clip(q[:, 2] - .55, 0, None)]; O /= np.linalg.norm(O, axis=1, keepdims=True)
    N = O - (O * T).sum(1)[:, None] * T; N /= np.linalg.norm(N, axis=1, keepdims=True); S = np.cross(T, N); a = np.radians(twist) * g[:, None] ** 2; S, N = S * np.cos(a) + N * np.sin(a), N * np.cos(a) - S * np.sin(a); w = width / 2 * PchipInterpolator([0, .12, .34, .6, 1], [.03, .32, .86, 1., 1.])(g)[:, None]; A, B = _sickle(q - S * w, q + S * w, g, claw, .004, bias)
    return {**dict(id=name, view=view, zone="C1", A=A.round(3).tolist(), B=B.round(3).tolist(), N=N.round(3).tolist(), round=0, body=body, swell=.18, thick=3, bulge=0, tuck=.6, lap=0, seam=.42, soft=.35, rows=60, fin=float(np.sign(bias or 1)) * round(max(.34, .94 - claw * .75), 2), sink=.12, mirror=mirror), **more}


def tube(name, C, n=7, mirror=False, seed=1, jit=.16, claw=.34, spin=.12, front=False, seen="side", **more):
    """結んだ尾。C = [前後, 左右, 高さ, 前後の太さ, 左右の太さ] の並び（手本の頭での位置）→ まわりに並ぶ束"""
    from scipy.interpolate import PchipInterpolator
    C = np.asarray(C, float); d = np.r_[0, np.cumsum(np.linalg.norm(np.diff(C[:, :3], axis=0), axis=1))]; g = 1 - (1 - np.linspace(0, 1, 40)) ** 1.25; C = PchipInterpolator(d / d[-1], C)(g); T = np.gradient(C[:, :3], axis=0); T /= np.linalg.norm(T, axis=1, keepdims=True); s1 = np.array([0, 1., 0]) if abs(C[-1, 1]) < .3 or True else 0; S1 = s1 - (T @ s1)[:, None] * T; S1 /= np.maximum(np.linalg.norm(S1, axis=1, keepdims=True), 1e-6); bad = np.abs(T @ s1) > .85; S2 = np.cross(T, S1); rng = np.random.default_rng(seed); out = []
    if bad.any(): k = int(np.flatnonzero(~bad)[0]) if (~bad).any() else 0; S1[:k], S2[:k] = S1[k], np.cross(T[:k], S1[k]); S2[:k] /= np.maximum(np.linalg.norm(S2[:k], axis=1, keepdims=True), 1e-6)
    dirs = lambda a: np.cos(a)[:, None] * S2 * C[:, 3:4] + np.sin(a)[:, None] * S1 * C[:, 4:5]
    for i in range(n):
        e = 1 - jit * rng.random() * (i % 2 + .35); a0 = 2 * np.pi * i / n; tw = 2 * np.pi * spin * g; f = lambda M: np.stack([np.interp(g * e, g, M[:, k]) for k in range(3)], 1); half = np.pi / n * 1.12; A, B, M_ = (f(C[:, :3] + dirs(a0 + tw + o * half)) for o in (-1, 1, 0)); A, B = _sickle(A, B, g, claw, .004, .42 * rng.choice([-1, 1])); N = M_ - f(C[:, :3]); N /= np.maximum(np.linalg.norm(N, axis=1, keepdims=True), 1e-6); tr, D_ = (np.cos, S2 * C[:, 3:4]) if seen == "side" else (np.sin, S1 * C[:, 4:5]); c_ = float(tr(a0)); w_ = min(2.2 / n, .6) * (1 if tr(a0 - half) > tr(a0 + half) else -1); PL, PR = (plane(f(C[:, :3] + D_ * float(np.clip(c_ + o * w_, -.94, .94))), seen).round(3).tolist() for o in (1, -1)); out.append(dict(id=f"{name} {i + 1}", view=seen, PL=PL, PR=PR, zone="C2", A=A.round(3).tolist(), B=B.round(3).tolist(), N=N.round(2).tolist(), round=float(np.tan(half / 2) / 2 * .9), thick=5, seam=.06, up=.006 * (i % 2), soft=.35, rows=60, **({"mirror": True} if mirror else {}), **more))
    return out


def orb(name, c, r, axis, rings=((2, 62), (62, 118), (118, 165)), n=9, swirl=.0, mirror=False, **more):
    """団子。c 中心、r [前後, 左右, 上下] の半径、axis 頭から離れる向き → 球を包む束。どの束も、いちばん正面に見える向きの絵から写す"""
    c, r, ax = np.asarray(c, float), np.asarray(r, float), np.asarray(axis, float); ax = ax / np.linalg.norm(ax); e1 = np.cross(ax, [0, 0, 1.]); e1 = e1 if np.linalg.norm(e1) > .2 else np.cross(ax, [0, 1., 0]); e1 /= np.linalg.norm(e1); e2 = np.cross(ax, e1); out = []; g = np.linspace(0, 1, 14); k = 0
    at = lambda th, f: np.cos(th)[:, None] * ax + np.sin(th)[:, None] * (np.cos(f)[:, None] * e1 + np.sin(f)[:, None] * e2)
    for a, b in rings:
        for i in range(n):
            th = np.radians(a + (b - a) * g); f0 = 2 * np.pi * i / n + swirl * th; w = np.pi / n; U, W, N = at(th, f0 - w), at(th, f0 + w), at(th, f0); q = N[7]; view = "back" if q[0] < -.55 else "front" if q[0] > .62 else "side"; k += 1; out.append(dict(id=f"{name} {k}", view=view, zone="C1", A=(c + U * r).round(3).tolist(), B=(c + W * r).round(3).tolist(), N=N.round(2).tolist(), round=float(np.tan(w / 2) / 2), lap=.012, thick=4, bulge=0, tuck=0, seam=1., relief=1.6, soft=.2, rows=26, **({"mirror": True} if mirror else {}), **more))
    return out
