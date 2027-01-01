# Copyright (c) 2026 Lida
"""絵から顔の目印を読む。戻り値は元の絵の画素で書いた辞書（JSON にそのまま書ける。手で直して続けられる）。
L・R は本人の左右（正面の絵では L が右側）。
  eye.L.upper / lower : 見えている目の開きの上の縁（まつ毛の下の縁）・下の縁。目頭 → 目尻
  eye.L.iris          : 瞳の [中心x, 中心y, 横半径, 縦半径]（まぶたに隠れた所も含めた楕円）
  eye.L.lash_tip      : 上まつ毛のいちばん外の先
  brow.L              : 眉の中心線。眉頭 → 眉尻 ／ brow_width: 太さ
  nose, mouth（絵の左 → 右）, contour（絵の左の耳の下 → あご先 → 右の耳の下）, chin
  skull（髪のない絵だけ。頭の外形）, ear.L.top/outer/bottom（同）"""
import json
from pathlib import Path
import cv2
import numpy as np
from . import net
D = 480.   # 目の間を D 画素にそろえた写しの上で読む


def load(path):
    from PIL import Image
    im = Image.open(path)
    if im.mode in ("RGBA", "LA", "P"): im = im.convert("RGBA"); bg = Image.new("RGBA", im.size, (255, 255, 255, 255)); im = Image.alpha_composite(bg, im)
    return np.asarray(im.convert("RGB")).copy()


def lab(im): return cv2.cvtColor(im.astype(np.float32) / 255, cv2.COLOR_RGB2LAB)


def path(E, step=2, bend=.02, lo=None, hi=None):
    """列ごとの行を選ぶ。E (列, 行) の合計が大きく、隣との段が小さい道"""
    n, m = E.shape; E = E.copy(); R = np.arange(m)
    if lo is not None: E[R[None] < np.asarray(lo)[:, None]] = -9
    if hi is not None: E[R[None] > np.asarray(hi)[:, None]] = -9
    S = E[0].copy(); B = np.zeros((n, m), int); dl = np.arange(-step, step + 1)
    for i in range(1, n):
        c = np.full((len(dl), m), -1e9)
        for a, d in enumerate(dl):
            j = R - d; ok = (j >= 0) & (j < m); c[a, ok] = S[j[ok]] - bend * abs(d)
        k = c.argmax(0); B[i] = R - dl[k]; S = c[k, R] + E[i]
    p = np.empty(n, int); p[-1] = S.argmax()
    for i in range(n - 1, 0, -1): p[i - 1] = B[i, p[i]]
    return p


def smooth(v, s):
    from scipy.ndimage import gaussian_filter1d
    return gaussian_filter1d(np.asarray(v, float), s, mode="nearest")


def hull(x, v, sg):
    """外側（sg: +1 下・−1 上）へふくらむ線に張り直す"""
    h = []
    for p in zip(np.asarray(x, float), sg * np.asarray(v, float)):
        while len(h) > 1 and (h[-1][0] - h[-2][0]) * (p[1] - h[-2][1]) - (h[-1][1] - h[-2][1]) * (p[0] - h[-2][0]) >= 0: h.pop()
        h.append(p)
    h = np.array(h); return smooth(sg * np.interp(x, h[:, 0], h[:, 1]), 3.)


def background(im):
    """縁から塗りつぶせる背景。無地の背景でなければ None"""
    h, w = im.shape[:2]; g = cv2.GaussianBlur(im, (0, 0), 1); m = np.zeros((h + 2, w + 2), np.uint8)
    for x, y in [(0, 0), (w - 1, 0)] + [(a, 0) for a in range(w // 8, w, w // 8)] + [(a, b) for a in (0, w - 1) for b in range(0, h // 2, h // 8)]:
        if not m[y + 1, x + 1]: cv2.floodFill(g, m, (x, y), 0, (3,) * 3, (3,) * 3, 4 | (1 << 8) | cv2.FLOODFILL_MASK_ONLY)
    b = m[1:-1, 1:-1] > 0
    if b[: h // 6].mean() <= .3: return None
    A = lab(g); e = np.concatenate([A[:8].reshape(-1, 3), A[: h // 2, :8].reshape(-1, 3), A[: h // 2, -8:].reshape(-1, 3)]); c = np.median(e, 0); r = np.percentile(np.linalg.norm(e - c, axis=1), 95)
    if r < 2.5:   # 1色の背景：淡い肌へ流れ込んだ分を、色の差で戻す
        q = (b & (np.linalg.norm(A - c, axis=-1) < r + 2.2)).astype(np.uint8); n, lb, st, _ = cv2.connectedComponentsWithStats(q, connectivity=4); t = np.unique(np.r_[lb[0], lb[: h // 2, 0], lb[: h // 2, -1]]); q = np.isin(lb, t[t > 0]); b = q if (b & ~q).mean() > .1 else b
    return b


def seeds(im, box=None):
    """目印モデルで 28 点。四角を変えて、いちばん確かな物を採る"""
    h, w = im.shape[:2]; best = None
    if box is not None: C = [box]
    else:
        C = []; s0 = min(h, w)
        for s in (1., .75, .55, .4):
            a = s0 * s
            for cx in np.unique(np.clip(np.linspace(a / 2, w - a / 2, 1 + 2 * int(np.ceil(w / a - 1))), 0, w)):
                for cy in np.unique(np.clip(np.linspace(a / 2, h - a / 2, 1 + 2 * int(np.ceil(h / a - 1))), 0, h)): C.append((cx - a / 2, cy - a / 2, cx + a / 2, cy + a / 2))
    P = net.landmarks28(im, C)
    if P is None: return None
    def score(p):   # 左右がそろい、目・鼻・口・あごの並びが顔らしいか
        a, c = p[11:17, :2].mean(0), p[17:23, :2].mean(0); d = np.linalg.norm(c - a) + 1e-6; m = (a + c) / 2; u = (c - a) / d; q = (p[:, :2] - m) @ np.array([[u[0], -u[1]], [u[1], u[0]]]) / d; ok = d > 12 and u[0] > .8 and .2 < q[23, 1] < q[24:28, 1].mean() < q[2, 1] < 2.2 and .08 < np.ptp(q[24:28, 0]) < .8 and np.ptp(q[11:17, 0]) < .75; return p[:, 2].mean() * ok
    for it in range(3):   # 良い候補へ四角を合わせ直す
        o = np.argsort([-score(p) for p in P])[:4]; P = np.concatenate([P[o], net.landmarks28(im, [(lambda c, r: (c[0] - r, c[1] - r, c[0] + r, c[1] + r))((p[:, :2].min(0) + p[:, :2].max(0)) / 2, max(np.ptp(p[:, 0]), np.ptp(p[:, 1])) * k) for p in P[o] for k in (.5, .58)])])
    b = max(P, key=score); return b if score(b) > .25 else None


def _ring(Lc, g, ci, cj, xi, xo):
    """瞳の輪を、縁の暗い線と外側の白目の段で確かめる。灰色の瞳は白目と色みが近く、色の塊だけだと白目まで含めた大きな輪になる。
    左右の縁の段がはっきり強い輪がほかにあれば、そちらを使う。g: (中心 横, 縦, 半径, 縦横比)"""
    f = np.radians(np.r_[np.arange(-25, 56, 5), np.arange(125, 206, 5)]); cs, sn = np.cos(f), np.sin(f); G = cv2.GaussianBlur(Lc, (0, 0), 1.5)
    def score(p):   # p: (…,4) → 左右それぞれの段の平均の、小さい方
        p = np.asarray(p, float); at = lambda k: cv2.remap(G, (p[..., 1:2] + sn * p[..., 2:3] * p[..., 3:4] * k).astype(np.float32), (p[..., :1] + cs * p[..., 2:3] * k).astype(np.float32), cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        o = at(1.10); d = np.clip(o - at(.965), 0, 45) * (o > 72); h = len(f) // 2; return np.minimum(d[..., :h].mean(-1), d[..., h:].mean(-1))
    w = abs(xo - xi); X = np.stack(np.meshgrid(np.arange(min(xi, xo) + .25 * w, min(xi, xo) + .8 * w, 6), np.arange(cj - .10 * D, cj + .12 * D, 8), np.arange(.075 * D, .20 * D, 5), [1.05, 1.2], indexing="ij"), -1).reshape(-1, 4).astype(float); v = np.concatenate([score(q) for q in np.array_split(X, 1 + len(X) // 20000)]); b = X[v.argmax()]
    for st in (4., 3., 2., 2., 1., .5):   # 細かく詰める
        q = b + np.stack(np.meshgrid(*[[-st, 0, st]] * 3, [-.03, 0, .03], indexing="ij"), -1).reshape(-1, 4); b = q[score(q).argmax()]
    return b if score(b) > 1.6 * score(np.array(g)) + 3 else g


def _eye(C, A, c, side, skin, lashL, inner, outer):
    """目ひとつ。side +1 なら絵の右の目（本人の左）。座標は写しの画素。inner・outer は目頭・目尻のおおよその位置"""
    from scipy.optimize import least_squares
    H, W = A.shape[:2]; x = np.arange(int(-.36 * D), int(.42 * D)); X = np.clip((c[0] + side * x).astype(int), 0, W - 1); y0 = int(c[1] - .30 * D); y = np.arange(y0, int(c[1] + .30 * D)); P = A[np.clip(y, 0, H - 1)][:, X].transpose(1, 0, 2); n, m = P.shape[:2]; P = cv2.GaussianBlur(P, (0, 0), 1.2); Lc = P[..., 0]; ci, cj = -x[0], c[1] - y0; thr = lashL + 15; xi, xo = side * (inner[0] - c[0]) - x[0], side * (outer[0] - c[0]) - x[0]
    # 瞳：肌・まつ毛・白目のどれとも違う色みの塊
    k = (abs(x) < .08 * D)[:, None] & (y > c[1] - .03 * D)[None] & (y < c[1] + .07 * D)[None]; q = P[k]; q = q[q[:, 0] > thr] if (q[:, 0] > thr).sum() > 50 else q; ch = np.hypot(*(q[:, 1:] - skin[1:]).T); ref = np.median(q[ch >= np.percentile(ch, 50)], 0); u = ref[1:] - skin[1:]; s = ((P[..., 1:] - skin[1:]) @ u) / (u @ u)
    M = ((s > .40) & (Lc > thr - 4)).astype(np.uint8); M[abs(x) > .19 * D] = 0; M = cv2.morphologyEx(M, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8)); nc, lb, st, ce = cv2.connectedComponentsWithStats(M); t = 1 + np.argmax(st[1:, 4] * np.exp(-((ce[1:, 1] - ci) ** 2 + (ce[1:, 0] - cj) ** 2) / (.08 * D) ** 2)); I = cv2.morphologyEx((lb == t).astype(np.uint8), cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (25, 25))) > 0
    def out(px, dx, dy, reach=.045):   # 瞳の縁の暗い線の外側まで進める
        r = np.arange(-2, reach * D); v = cv2.remap(Lc, np.float32([px[1] + dy * r]), np.float32([px[0] + dx * r]), cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)[0]; g = np.gradient(v); a = g.argmax(); return (px[0] + dx * r[a], px[1] + dy * r[a]) if g[a] > 1.2 else tuple(px)
    r = np.flatnonzero(I.any(0)); wd = I.sum(0); hw = wd.max() / 2; w0 = np.flatnonzero(I[:, wd.argmax()]).mean(); pts = []
    for j in r[int(.25 * len(r)):-max(2, len(r) // 12)]: a = np.flatnonzero(I[:, j]); pts += [out((a[0], j), -1, 0), out((a[-1], j), 1, 0)]
    for i in np.flatnonzero(abs(np.arange(n) - w0) < .6 * hw): a = np.flatnonzero(I[i]); pts += [out((i, a[-1]), 0, 1, .02)] if len(a) else []
    pts = np.array(pts); w1 = np.ptp(pts[:, 0]) / 2; bot = np.percentile(pts[:, 1], 98); f = lambda p: np.concatenate([(np.hypot((pts[:, 0] - p[0]) / p[2], (pts[:, 1] - p[1]) / (p[2] * p[3])) - 1) * p[2], [(p[3] - 1.08) * 3. * len(pts)]]); g = least_squares(f, [pts[:, 0].mean(), bot - w1 * 1.08, w1, 1.08], loss="soft_l1", f_scale=1.5, bounds=([-1e3, -1e3, w1 * .85, 1.], [1e3, 1e3, w1 * 1.2, 1.3])).x; g = _ring(Lc, g, ci, cj, xi, xo); ix, cy, rr, ry = g[0], g[1], g[2], g[2] * g[3]; iris = np.array([c[0] + side * (x[0] + ix), y0 + cy, rr, ry])
    # 上の縁：開きの中ほどから上へ、暗いまつ毛に当たる所
    i = np.arange(n); rel = (i - ix) / rr; mid = np.interp(i, [xi, ix - rr, ix + rr, xo], [inner[1] - y0 + .015 * D, cy + .35 * ry, cy + .35 * ry, outer[1] - y0 + .015 * D]); J = np.arange(m)[None]; k = 3
    hit = np.array([next((j for j in range(int(mid[a]), 0, -1) if Lc[a, j] < thr), mid[a] - .1 * D) for a in i]); from scipy.ndimage import median_filter; hit = median_filter(hit, 15, mode="nearest"); up = np.zeros((n, m)); up[:, k:-k] = np.clip(Lc[:, 2 * k:] - Lc[:, :-2 * k], 0, 35) / 35 * np.clip((lashL + 32 - Lc[:, :-2 * k]) / 22, 0, 1); up -= .35 * np.minimum(((J - hit[:, None]) / (.02 * D)) ** 2, 2); U = smooth(path(up, 2, .04), 2.5)
    # 下の縁：開きの色が続くうち、下が肌になる段
    Q = np.linalg.norm((P - skin) * [1, 1.6, 1.6], axis=-1); non = np.clip((Q - 4) / 5, 0, 1); below = np.minimum(np.roll(Q, -8, 1), np.roll(Q, -13, 1)); lw = np.zeros((n, m)); lw[:, k:-k] = np.clip(np.linalg.norm(P[:, 2 * k:] - P[:, :-2 * k], axis=-1), 0, 24) / 24; lw *= np.exp(-(below / 14) ** 2)
    run = np.ones((n, m))
    for a in i:
        z = cv2.blur(non[a:a + 1], (7, 1))[0]; b = int(np.clip(U[a] + 4, 0, m - 1)); run[a, b:] = np.minimum.accumulate(np.clip(z[b:] * 1.6, 0, 1)); run[a, :b] = 1
    run = np.roll(run, 5, 1); lw = lw * run - .5 * (1 - run); prior = np.interp(i, [xi, ix, xo], [inner[1] - y0 + .03 * D, cy + ry * .97, outer[1] - y0 + .02 * D]); lw -= .08 * np.minimum((abs(J - prior[:, None]) / (.05 * D)) ** 2, 4); B = path(lw, 2, .05, U + 1, None); gap = smooth(B - U, 2.); B = smooth(B, 3.)
    op = (gap > .2 * gap[abs(rel) < .5].mean()) & (i > xi - .02 * D) & (i < xo + .04 * D); a = int(ix); b = a
    while a > 1 and op[a - 1]: a -= 1
    while b < n - 2 and op[b + 1]: b += 1
    v = np.arange(a, b + 1); U[v], B[v] = hull(v, U[v], -1), hull(v, B[v], 1)   # 目の開きは外へふくらんだ形。へこみは読みの乱れ
    # 目頭・目尻の先は、上と下の線を延ばして閉じる
    def close(e, d):
        j = np.clip(np.arange(e - d * 14, e + d, d), 0, n - 1); s1, s2 = np.polyfit(j, U[j], 1), np.polyfit(j, B[j], 1); z = (s2[1] - s1[1]) / (s1[0] - s2[0]) if abs(s1[0] - s2[0]) > 1e-3 else e + d * 30; z = np.clip(d * (z - e), 2, .03 * D) * d + e; return z, (np.polyval(s1, z) + np.polyval(s2, z)) / 2
    za, zb = close(a, -1), close(b, 1); i = np.linspace(a, b, 23); to = lambda i, v: np.stack([c[0] + side * (x[0] + np.asarray(i)), y0 + np.asarray(v)], 1); upper = to(np.r_[za[0], i, zb[0]], np.r_[za[1], np.interp(i, np.arange(n), U), zb[1]]); lower = to(np.r_[za[0], i, zb[0]], np.r_[za[1], np.interp(i, np.arange(n), B), zb[1]])
    # 上まつ毛の外の先：目尻につながる暗い塊のいちばん外
    K = (Lc < lashL + 25).astype(np.uint8); K[:int(ix)] = 0; K[int(xo + .12 * D):] = 0; nc, lb, st, _ = cv2.connectedComponentsWithStats(K); a = int(ix + .4 * rr); v = lb[a:b, :][np.arange(m)[None].repeat(b - a, 0) < cy]; v = v[v > 0]; tip = upper[-1]
    if len(v): z = np.argwhere(lb == np.bincount(v).argmax()); z = z[z[:, 0] >= z[:, 0].max() - 3].mean(0); tip = to([z[0]], [z[1]])[0]
    return dict(upper=upper, lower=lower, iris=iris, lash_tip=tip)


def _white(P, skin, lashL, more=()):
    """白目らしさ。肌より色みが無く、瞳の色へも寄らない、明るい所。戻り値：(はっきりした所, 影の中まで含めた所, まつ毛と見なす明るさ)"""
    L = P[..., 0]; u = skin[1:]; n = np.hypot(*u) + 1e-6; s = (P[..., 1:] @ u) / n; t = np.abs(P[..., 1] * u[1] - P[..., 2] * u[0]) / n; dE = np.min([np.linalg.norm((P - v) * [.6, 1.3, 1.3], axis=-1) for v in (skin, *more)], 0); dark = lashL + .34 * (skin[0] - lashL)
    w = (s < .62 * n) & (s > -7) & (t < 8.5) & (dE > max(3.5, .30 * n)) & (L > .66 * skin[0]); ref = np.percentile(L[w], 85) if w.sum() > 50 else skin[0]
    return w & (L > ref - 15), (s < .85 * n) & (s > -11) & (t < 12) & (dE > 6) & (L > dark + 3), dark


def _open(A, c, side, skin, lashL, inner, outer, old, more=()):
    """目の開きと瞳を、白目の場所から決める。まつ毛や眉の濃い線に引かれない。白目が両側に見つからなければ None。座標・戻り値は _eye と同じ"""
    from scipy.optimize import least_squares
    from scipy.ndimage import median_filter
    H, W = A.shape[:2]; x = np.arange(int(-.44 * D), int(.50 * D)); X = np.clip((c[0] + side * x).astype(int), 0, W - 1); y0 = int(c[1] - .42 * D); y = np.arange(y0, int(c[1] + .28 * D)); P = cv2.GaussianBlur(A[np.clip(y, 0, H - 1)][:, X], (0, 0), 1.3); L = P[..., 0]; h, w = L.shape
    xi, xo = [side * (p[0] - c[0]) - x[0] for p in (inner, outer)]; ec = np.array([-x[0], c[1] - y0]); W1, W2, dark = _white(P, skin, lashL, more); yy, xx = np.indices(L.shape)
    reach = (xx > xi - .09 * D) & (xx < xo + .10 * D) & (abs(yy - ec[1]) < .20 * D); M = cv2.morphologyEx((W1 & reach).astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8)); n, lb, st, ce = cv2.connectedComponentsWithStats(M); ok = np.zeros(n, bool); ok[1:] = st[1:, 4] > .0010 * D * D; S = np.zeros((2, h, w), bool)
    for q, sg in ((0, -1), (1, 1)):   # 目頭側・目尻側の、いちばん大きい塊。瞳の中の白い点は、瞳の色に囲まれているので外す
        best = 0
        for i in np.flatnonzero(ok):
            m = (lb == i) & (sg * (xx - ec[0]) > 0); a = m.sum()
            if a < .0010 * D * D or sg * (np.median(xx[m]) - ec[0]) < .045 * D: continue
            v = a * np.exp(-((np.median(yy[m]) - ec[1]) / (.12 * D)) ** 2)
            if v > best: best, S[q] = v, m
        if not best: return None
    S0 = S.copy()
    for q in (0, 1):   # まぶたの影の中の白目へ、上に延ばす
        m = S[q].copy()
        for _ in range(int(.11 * D)): m |= np.roll(m, -1, 0) & W2
        S[q] = m
    # 瞳：両側の白目にはさまれた所。白目との境の点へ、縦長の楕円を当てる
    rows = np.flatnonzero(S[0].any(1) | S[1].any(1)); pts = []; el = []
    for v in rows:
        a, b = np.flatnonzero(S0[0][v]), np.flatnonzero(S0[1][v]); a = a[-1] if len(a) else None; b = b[0] if len(b) else None
        if a is not None and b is not None and b - a < .05 * D: continue
        el += ([(a + 1, v, -1)] if a is not None else []) + ([(b - 1, v, 1)] if b is not None else [])
    el = np.array(el, float); L_, R_ = el[el[:, 2] < 0], el[el[:, 2] > 0]
    if len(L_) < .03 * D or len(R_) < .03 * D: return None
    xl, xr = np.percentile(L_[:, 0], 25), np.percentile(R_[:, 0], 75); cx, r0 = (xl + xr) / 2, (xr - xl) / 2
    skinny = np.linalg.norm((P - skin) * [.6, 1.3, 1.3], axis=-1) < 7; bot = []   # 瞳の下の端：肌か、下の縁の線まで
    low = max(np.flatnonzero(s_.any(1))[-1] for s_ in S)
    for j in range(int(cx - .55 * r0), int(cx + .55 * r0) + 1, 2):
        k = np.flatnonzero(skinny[int(ec[1]):, j]); e = int(ec[1]) + (k[0] if len(k) else h); z = L[int(ec[1]):e, j]; t = len(z) - 1
        while t > 3 and z[t] < z[t - 3] - 1.5: t -= 1    # 下の縁の濃い線を除く
        bot.append((j, min(int(ec[1]) + t, low + .02 * D)))
    bot = np.array(bot, float); yb = np.median(bot[:, 1]); k = np.r_[np.abs(L_[:, 0] - xl) < .5 * r0, np.abs(R_[:, 0] - xr) < .5 * r0]; E_ = np.vstack([L_, R_])[k]
    f = lambda p: np.concatenate([(np.hypot((E_[:, 0] - p[0]) / p[2], (E_[:, 1] - p[1]) / (p[2] * p[3])) - 1) * p[2], .8 * (np.hypot((bot[:, 0] - p[0]) / p[2], (bot[:, 1] - p[1]) / (p[2] * p[3])) - 1) * p[2] * p[3], [(p[3] - 1.15) * .06 * len(E_) * r0 / 20]])
    g = least_squares(f, [cx, yb - 1.2 * r0, r0, 1.2], loss="soft_l1", f_scale=2., bounds=([cx - .5 * r0, 0, .75 * r0, .95], [cx + .5 * r0, h, 1.45 * r0, 2.1])).x; ix, cy, rr, ry = g[0], g[1], g[2], g[2] * g[3]
    # 上と下の縁：白目の列は白目の端、瞳の列はまつ毛・肌に当たる所
    m = S.any(0); a0, b0 = np.flatnonzero(S[0].any(0))[0], np.flatnonzero(S[1].any(0))[-1]; i = np.arange(a0, b0 + 1); U, B, wt = np.full(len(i), np.nan), np.full(len(i), np.nan), np.zeros(len(i))
    for t, j in enumerate(i):
        v = np.flatnonzero(m[:, j]); mid = abs(j - ix) < rr * .97
        if len(v) and not (mid and np.ptp(v) < .05 * D): U[t], B[t], wt[t] = v[0], v[-1], 1.
        elif mid:
            q = int(np.clip(cy, 2, h - 3)); up = L[:q, j]; e = np.flatnonzero(up[::-1] < dark); e = q - 1 - e[0] if len(e) else None
            if e is not None and e < q - .25 * ry: U[t], wt[t] = e + 1, .25
            B[t] = np.interp(j, bot[:, 0], bot[:, 1]) if bot[0, 0] <= j <= bot[-1, 0] else np.nan
    for sg, V in ((1, U), (-1, B)):   # 白目の端のうち、瞳の丸みに沿って戻っていく所は、まぶたの縁ではない。目頭・目尻から、いちばん高い（低い）所までを使う
        for q in (i < ix, i >= ix):
            k = np.flatnonzero(q & (wt > .5) & np.isfinite(V)); 
            if len(k) < 4: continue
            z = median_filter(V[k], 5, mode="nearest") * sg; m_ = np.flatnonzero(z <= z.min() + .004 * D); t = k[m_[-1] if i[k[0]] < ix else m_[0]]; drop = k[k > t] if i[k[0]] < ix else k[k < t]; V[drop] = np.nan
    wt[~np.isfinite(U)] = 0
    def curve(V, lo, sg):
        k = np.isfinite(V); u = (i - a0) / max(b0 - a0, 1); s_ = k & (wt > .5); z = median_filter(V[k], 9, mode="nearest"); wt_ = np.where(wt[k] > .5, 1., lo); p = np.polyfit(u[k], z, 4, w=wt_)
        for _ in range(4): d = np.abs(np.polyval(p, u[k]) - z); p = np.polyfit(u[k], z, 4, w=wt_ / (1 + (d / (.012 * D)) ** 2))
        o = np.polyval(p, u); q = np.interp(i, i[k], z); near = smooth(s_.astype(float), 4.); near *= np.abs(q - o) < .035 * D; return hull(i, smooth(o * (1 - near) + q * near, 3.), sg)
    if np.isfinite(U).sum() < 12 or np.isfinite(B).sum() < 12: return None
    # 瞳とまつ毛がどちらも暗い絵：まつ毛の上の端から、白目の所で測った厚みだけ下を縁にする
    s_ = wt > .5; K = (L < dark + 4).astype(np.uint8); n, lb, _, _ = cv2.connectedComponentsWithStats(K); hit = np.concatenate([lb[max(0, int(U[t]) - r_), i[t]][None] for t in np.flatnonzero(s_)[::2] for r_ in (4, 8)]); hit = hit[hit > 0]
    if len(hit) > 8:
        q = lb == np.bincount(hit).argmax(); lo_ = np.interp(i, i[s_], U[s_]); T = np.full(len(i), np.nan)
        for t, j in enumerate(i):
            v = np.flatnonzero(q[max(0, int(lo_[t] - .16 * D)):int(lo_[t] + .06 * D), j]); T[t] = max(0, int(lo_[t] - .16 * D)) + v[0] if len(v) else np.nan
        k = np.isfinite(T)
        if (k & s_).sum() > 10 and (k & ~s_).sum() > 5:
            T[k] = median_filter(T[k], int(.07 * D) | 1, mode="nearest"); th = U - T; g_ = k & s_; md = np.median(th[g_])
            if 2 < md < .11 * D: thick = np.interp(i, i[g_], median_filter(np.clip(th[g_], .5 * md, 1.6 * md), 15, mode="nearest")); z = k & ~s_; U[z], wt[z] = (T + thick)[z], .5; o_thick = md
    U, B = curve(U, .5, -1), curve(B, .8, 1)
    top = float(np.interp(ix, i, U)) - .22 * rr   # 瞳の上はまつ毛に隠れて見えない。縁より大きく上へは延ばさない
    if cy - ry < top: bt = cy + ry; ry = max((bt - top) / 2, .95 * rr); cy = bt - ry
    if np.median(B - U) < .02 * D: return None
    def close(e, d):
        n_ = int(min(14, len(i) // 5)); j = np.arange(n_) if d < 0 else np.arange(len(i) - n_, len(i)); s1, s2 = np.polyfit(i[j], U[j], 1), np.polyfit(i[j], B[j], 1); z = (s2[1] - s1[1]) / (s1[0] - s2[0]) if abs(s1[0] - s2[0]) > 1e-3 else e + d * 30; z = np.clip(d * (z - e), 2, .03 * D) * d + e; return z, (np.polyval(s1, z) + np.polyval(s2, z)) / 2
    za, zb = close(a0, -1), close(b0, 1); k = np.linspace(a0, b0, 23); to = lambda i_, v: np.stack([c[0] + side * (x[0] + np.asarray(i_, float)), y0 + np.asarray(v, float)], 1); o = dict(old)
    o["upper"], o["lower"] = [to(np.r_[za[0], k, zb[0]], np.r_[za[1], np.interp(k, i, v), zb[1]]) for v in (U, B)]; o["iris"] = np.array([c[0] + side * (x[0] + ix), y0 + cy, rr, ry])
    K = (L < dark + 6).astype(np.uint8); K[:, :int(ix)] = 0; K[:, int(xo + .14 * D):] = 0; K[: max(0, int(U.min() - .10 * D))] = 0; n, lb, st, _ = cv2.connectedComponentsWithStats(K); k = np.flatnonzero(i > ix + .5 * rr); v = np.array([lb[max(0, int(U[t]) - r_), i[t]] for t in k[::3] for r_ in (4, 8, 12)]); v = v[v > 0]   # 上まつ毛の外の先
    if len(v): z = np.argwhere(lb == np.bincount(v).argmax()); z = z[z[:, 1] >= z[:, 1].max() - 3].mean(0); o["lash_tip"] = to([z[1]], [z[0]])[0]
    else: o["lash_tip"] = o["upper"][-1]
    return o


def _brow(G, b, eye, xm, sg, skin, lashL):
    """眉を、肌と違う色のひとつの塊として取り出す。G: ならした Lab、b: 目印の3点（写しの画素）、eye: その側の目。戻り値 (まん中の線 9点, 太さ, 確かさ)。見つからなければ None"""
    H, W = G.shape[:2]; ux = np.sort(eye["upper"][:, 0]); ex = np.sort(np.abs(np.r_[ux[0], ux[-1], b[:, 0]] - xm)); x = np.arange(int(max(4, ex[0] - .16 * D)), int(ex[-1] + .20 * D)); X = np.clip((xm + sg * x).astype(int), 0, W - 1); u = eye["upper"]; o = np.argsort(np.abs(u[:, 0] - xm)); top = np.interp(x, np.abs(u[o, 0] - xm), u[o, 1]); y = np.arange(int(max(0, u[:, 1].min() - .52 * D)), int(u[:, 1].max())); Z = G[y][:, X]
    ref = np.median(Z.reshape(-1, 3), 0) if skin is None else skin; d = np.clip(ref[0] - Z[..., 0], 0, 99) + .8 * np.linalg.norm(Z[..., 1:] - ref[1:], axis=-1); yy = y[:, None]; dark = Z[..., 0] < lashL + .34 * (ref[0] - lashL); n, lb = cv2.connectedComponents(dark.astype(np.uint8)); v = np.array([lb[int(np.clip(top[k] - y[0] - r_, 0, len(y) - 1)), k] for k in range(0, len(x), 4) for r_ in (3, 7, 11) if np.abs(u[:, 0] - xm).min() < x[k] < np.abs(u[:, 0] - xm).max()]); v = v[v > 0]; lash = lb == np.bincount(v).argmax() if len(v) > 6 else np.zeros_like(dark); lash &= yy > top[None] - .15 * D
    lash = cv2.dilate(lash.astype(np.uint8), np.ones((int(.03 * D), int(.03 * D)), np.uint8)) > 0; free = (yy < top[None] - .035 * D) & ~lash; core = free & (np.abs(x - np.median(np.abs(b[:, 0] - xm)))[None] < .30 * D); best = None
    for f in (.55, .42, .30):
        t = f * np.percentile(d[core], 98.5); m = ((d > max(t, 5)) & free).astype(np.uint8); n, lb, st, ce = cv2.connectedComponentsWithStats(m)
        for i in range(1, n):
            if st[i, 4] < .0012 * D * D or st[i, 2] < .16 * D: continue
            q = lb == i; th = q.sum(0).astype(float); c0 = np.flatnonzero(th > 0); md = np.median(th[(th > 0) & (np.abs(x - np.median(np.abs(b[:, 0] - xm))) < .18 * D)]) if (th > 0).any() else np.nan
            if not np.isfinite(md) or md > .16 * D: continue
            j = int(np.clip(np.searchsorted(x, np.median(np.abs(b[:, 0] - xm))), c0[0], c0[-1])); good = (th > 0) & (th < 2.1 * md + 4) & ((q * yy).sum(0) / np.maximum(th, 1) - np.where(q.any(0), y[np.argmax(q, 0)], 0) < 1.3 * md + 4)   # 髪につながった所は、急に太くなるので切る
            if not good[j]: continue
            a = b_ = j
            while a > 0 and good[a - 1]: a -= 1
            while b_ < len(x) - 1 and good[b_ + 1]: b_ += 1
            if b_ - a < .32 * D: continue   # 短い線は、ふたえや前髪の影
            wd = q * d ** 2; mid = (wd * yy).sum(0)[a:b_ + 1] / wd.sum(0)[a:b_ + 1]
            if np.ptp(mid) > .6 * (b_ - a): continue   # 立った線は、眉ではなく髪の房
            gap = np.median(top[a:b_ + 1] - mid); s = (b_ - a) * np.median(d[q]) * np.exp(-((np.median(mid) - np.median(b[:, 1])) / (.16 * D)) ** 2) * min(1., md / (.012 * D))
            if best is None or s > best[0]: best = (s, a, b_, mid, md)
        if best is not None: break
    if best is None: return None
    _, a, b_, mid, md = best; i = np.linspace(a, b_, 9); return np.stack([xm + sg * (x[0] + i), np.interp(i, np.arange(a, b_ + 1), smooth(mid, 4.))], 1), float(md), float(best[0])


def read(img, box=None, seed=None, side_of=None):
    """正面の絵 → 目印の辞書。seed に {"eye_R":[x,y],"eye_L":[x,y],"chin":[x,y],"mouth":[x,y]} を渡すと目印モデルなしでも読める"""
    im = load(img) if not isinstance(img, np.ndarray) else img; s28 = seeds(im, box) if seed is None else None
    if s28 is None:
        if seed is None and not net.ready(): raise RuntimeError("このPCには、顔の目印を読むモデル（または torch）がありません。python -m halo models で animeface を取得するか、seed に両目・口・あごのおおよその位置を渡してください。seed で読むと、モデルで読んだときより粗くなることがあります")
        if seed is None: raise RuntimeError("顔の場所を決められません。seed に両目・口・あごのおおよその位置を渡してください")
        e = np.array([seed["eye_R"], seed["eye_L"]], float); s28 = np.zeros((28, 3)); d = np.linalg.norm(e[1] - e[0]); ux = (e[1] - e[0]) / d; uy = np.array([-ux[1], ux[0]]); ch, mo = np.array(seed["chin"], float), np.array(seed["mouth"], float); cc = e.mean(0)
        for a, o in ((0, e[0]), (1, e[1])): s28[11 + 6 * a:17 + 6 * a, :2] = o + ux * d * np.array([-.23, 0, .23, .15, 0, -.15])[:, None]; s28[5 + 3 * a:8 + 3 * a, :2] = o - uy * d * .30 + ux * d * np.array([-.25, 0, .25])[:, None]
        s28[0, :2], s28[4, :2] = cc - ux * d * .95 + uy * d * .1, cc + ux * d * .95 + uy * d * .1; s28[2, :2] = ch; s28[1, :2], s28[3, :2] = (cc - ux * d * .72 + uy * d * .75), (cc + ux * d * .72 + uy * d * .75); s28[23, :2] = cc * .35 + mo * .65; s28[24:28, :2] = mo + ux * d * np.array([-.14, 0, .14, 0])[:, None]
    e = np.array([s28[11:17, :2].mean(0), s28[17:23, :2].mean(0)])
    for it in range(1):
        d = np.linalg.norm(e[1] - e[0]); an = np.arctan2(*(e[1] - e[0])[::-1]); k = D / d; R = k * np.array([[np.cos(an), np.sin(an)], [-np.sin(an), np.cos(an)]]); W, H = int(3.6 * D), int(4.4 * D); o = np.array([W / 2, 2.4 * D]); M = np.c_[R, o - R @ e.mean(0)]; C = cv2.warpAffine(im, M, (W, H), flags=cv2.INTER_CUBIC if k > 1 else cv2.INTER_AREA, borderMode=cv2.BORDER_REPLICATE); A = lab(C); to = lambda p: np.asarray(p, float) @ R.T + M[:, 2]; Ri = np.linalg.inv(R); back = lambda p: (np.asarray(p, float) - M[:, 2]) @ Ri.T
        S = to(s28[:, :2]); er, el = [np.array([(S[i + 1, 0] + S[i + 4, 0]) / 2, S[i:i + 6, 1].mean()]) for i in (11, 17)]; mo = S[24:28].mean(0); ch = S[2]
        cheek = np.concatenate([A[int(p[1] + .42 * D):int(p[1] + .52 * D), int(p[0] - .06 * D):int(p[0] + .06 * D)].reshape(-1, 3) for p in (er, el)]); skin = np.median(cheek, 0); z = np.concatenate([A[int(p[1] - .22 * D):int(p[1] + .1 * D), int(p[0] - .25 * D):int(p[0] + .25 * D), 0].ravel() for p in (er, el)]); lashL = np.percentile(z, 4)
        near = lambda p: np.median(A[int(p[1] + .24 * D):int(p[1] + .32 * D), int(p[0] - .1 * D):int(p[0] + .1 * D)].reshape(-1, 3), 0); E = dict(R=_eye(C, A, er, -1, near(er), lashL, S[13], S[11]), L=_eye(C, A, el, 1, near(el), lashL, S[17], S[19]))
        md = (er + el) / 2; at = lambda p, w=.035: np.median(A[int(p[1] - w * D):int(p[1] + w * D), int(p[0] - w * D):int(p[0] + w * D)].reshape(-1, 3), 0); extra = [v for v in (at(md), at(md + [0, .12 * D]), at(md - [0, .16 * D])) if np.linalg.norm((v - skin) * [.6, 1.3, 1.3]) < 14]   # 目の間・鼻筋・額の肌も見本にする（目の下だけだと、ほおの赤みで色がずれる）
        E |= {s: q for s, p, sg, a, b in (("R", er, -1, S[13], S[11]), ("L", el, 1, S[17], S[19])) if (q := _open(A, p, sg, near(p), lashL, a, b, E[s], extra)) is not None}
    ir = [E[s]["iris"][2] for s in "RL"]   # 片方だけ瞳を小さく読んだとき：大きい方を、左右を返し、目尻の位置を合わせて使う
    if max(ir) > 1.13 * min(ir):
        a, z = ("R", "L") if ir[0] > ir[1] else ("L", "R"); q = E[a]; sh = E[z]["upper"][-1] - q["upper"][-1] * [-1, 1]; sh[1] *= .5; fl = lambda p: np.array(p, float) * [-1, 1] + sh; E[z] = dict(q, upper=fl(q["upper"]), lower=fl(q["lower"]), lash_tip=fl(q["lash_tip"]), iris=np.r_[fl(q["iris"][:2]), q["iris"][2:]])
    out = dict(eye={}, brow={}); xm = (E["R"]["iris"][0] + E["L"]["iris"][0]) / 2; ye = (E["R"]["iris"][1] + E["L"]["iris"][1]) / 2
    # 輪郭：口と鼻の間から放射状に見て、暗い線か色の段をたどる
    G = cv2.GaussianBlur(A, (0, 0), 2.); o = np.array([xm, ye + .55 * D]); th = np.radians(np.linspace(-100, 100, 161)); r = np.arange(.18 * D, 1.35 * D, 2.); gx, gy = o[0] + np.sin(th)[:, None] * r, o[1] + np.cos(th)[:, None] * r; smp = lambda a: cv2.remap(a, gx.astype(np.float32), gy.astype(np.float32), cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE); P = smp(G); L = P[..., 0]; w = 5; rid = np.zeros(L.shape); rid[:, w:-w] = np.clip(np.minimum(L[:, 2 * w:], L[:, :-2 * w] * .5 + L[:, 2 * w:] * .5) - L[:, w:-w], 0, 25) / 25; rid[:, w:-w] = np.maximum(rid[:, w:-w], np.clip(L[:, :-2 * w] - L[:, w:-w], 0, 30) / 30 * .8); inn = np.linalg.norm(P - skin, axis=-1); stay = np.minimum.accumulate(np.exp(-(cv2.blur(inn, (5, 5)) / 26) ** 2), 1); rid *= .25 + .75 * np.roll(stay, 8, 1)
    pr = S[[0, 1, 2, 3, 4]] - o; pt, pq = np.arctan2(pr[:, 0], pr[:, 1]), np.hypot(*pr.T); q = np.argsort(pt); prior = np.interp(th, pt[q], pq[q]); rid -= .25 * ((r[None] - prior[:, None]) / (.22 * D)) ** 2; j = path(rid, 4, .02); rr = smooth(r[j], 1.); con = np.stack([o[0] + np.sin(th) * rr, o[1] + np.cos(th) * rr], 1); con = con[con[:, 1] > ye + .28 * D]; ci = np.argmax(con[:, 1]); ci = int(np.round(np.average(np.arange(len(con)), weights=np.exp((con[:, 1] - con[ci, 1]) / 3)))); out["chin"] = con[ci]; out["contour"] = con
    # 眉：左右を別々に読み、食い違うときは確かな方を折り返して使う
    BR = {s: _brow(G, (lambda b: b[np.argsort(abs(b[:, 0] - xm))])(S[k]), E[s], xm, sg, skin, lashL) for s, k, sg in (("R", slice(5, 8), -1), ("L", slice(8, 11), 1))}
    if any(BR.values()):
        a, z = ("R", "L") if BR["L"] is None or BR["R"] is not None and BR["R"][2] > BR["L"][2] else ("L", "R"); p, q = BR[a], BR[z]; w = np.ptp(p[0][:, 0])
        if q is None or np.ptp(q[0][:, 0]) < .75 * w or np.abs(np.interp(np.linspace(0, 1, 9), np.linspace(0, 1, 9), q[0][:, 1]) - p[0][:, 1]).max() > .06 * D: BR[z] = (p[0] * [-1, 1] + [2 * xm, 0], p[1], p[2])
    for s, k in (("R", slice(5, 8)), ("L", slice(8, 11))):
        b = S[k]; b = b[np.argsort(abs(b[:, 0] - xm))]; sg = 1 if s == "L" else -1; q = BR[s]
        if q is not None: out["brow"][s] = q[0]; out.setdefault("brow_width", {})[s] = q[1]; continue
        x = np.arange(int(abs(b[0, 0] - xm) - .08 * D), int(abs(b[-1, 0] - xm) + .12 * D)); X = np.clip((xm + sg * x).astype(int), 0, W - 1); ym = np.interp(x, abs(b[:, 0] - xm), b[:, 1]); y = np.arange(int(b[:, 1].min() - .1 * D), int(max(min(b[:, 1].max() + .1 * D, E[s]["upper"][:, 1].min() - .07 * D), b[:, 1].max() + .02 * D))); Z = G[y][:, X].transpose(1, 0, 2); ref = np.median(Z.reshape(-1, 3), 0); d_ = np.clip(ref[0] - Z[..., 0], 0, 99) + .5 * np.linalg.norm(Z[..., 1:] - ref[1:], axis=-1); t = np.percentile(d_, 99.5); f = np.clip(d_ / max(t, 4), 0, 1); f -= .1 * ((y[None] - ym[:, None]) / (.08 * D)) ** 2; j = path(f, 1, .05); v = d_[np.arange(len(x)), j] > .33 * t; g = np.flatnonzero(cv2.morphologyEx(v.astype(np.uint8)[None], cv2.MORPH_CLOSE, np.ones((1, 25), np.uint8))[0])
        if len(g) < 20: out["brow"][s] = b; continue
        sp = np.split(g, np.flatnonzero(np.diff(g) > 1) + 1); g = max(sp, key=len); w_ = (d_[g] > .45 * t).sum(1); i = np.linspace(g[0], g[-1], 9); out["brow"][s] = np.stack([xm + sg * (x[0] + i), y[0] + np.interp(i, np.arange(len(x)), smooth(j, 3.))], 1); out.setdefault("brow_width", {})[s] = float(np.median(w_))
    # 口：暗い線。両端は濃さが落ちる所
    m = S[24:28]; x = np.arange(int(m[:, 0].min() - .16 * D), int(m[:, 0].max() + .16 * D)); y = np.arange(int(mo[1] - .11 * D), int(mo[1] + .11 * D)); Z = cv2.GaussianBlur(A, (0, 0), 1.5)[y][:, x, 0].T; k = 7; f = np.zeros(Z.shape); f[:, k:-k] = np.clip((Z[:, 2 * k:] + Z[:, :-2 * k]) / 2 - Z[:, k:-k], 0, 40); t = np.percentile(f, 99); j = path(f / max(t, 3) - .12 * ((y[None] - mo[1]) / (.05 * D)) ** 2, 1, .04); v = (f[np.arange(len(x)), j] > .22 * t).astype(np.uint8); g = np.flatnonzero(cv2.morphologyEx(v[None], cv2.MORPH_CLOSE, np.ones((1, 41), np.uint8))[0]); c_ = np.interp(xm, x, np.arange(len(x)))
    if len(g) > 12: sp = np.split(g, np.flatnonzero(np.diff(g) > 1) + 1); g = max(sp, key=lambda a: len(a) - abs(a.mean() - c_)); i = np.linspace(g[0], g[-1], 9); out["mouth"] = np.stack([x[0] + i, y[0] + np.interp(i, np.arange(len(x)), smooth(j, 3.))], 1)
    else: out["mouth"] = np.stack([np.linspace(m[:, 0].min(), m[:, 0].max(), 9), np.full(9, mo[1])], 1)
    # 鼻の先：いちばん暗い小さな点。無ければ目印モデルの位置
    n0 = S[23]; ys, xs = slice(int(n0[1] - .10 * D), int(min(n0[1] + .10 * D, out["mouth"][:, 1].min() - .10 * D))), slice(int(xm - .07 * D), int(xm + .07 * D)); Z = A[ys, xs, 0]; q = cv2.GaussianBlur(Z, (0, 0), 2) - cv2.GaussianBlur(Z, (0, 0), 14); out["nose"] = np.array([xm, n0[1]])
    if q.size and q.min() < -2.5: a = np.unravel_index(q.argmin(), q.shape); out["nose"] = np.array([xs.start + a[1], ys.start + a[0]], float)
    # 髪のない絵：頭の外形と耳
    bg = background(im)
    if bg is not None:
        F = cv2.warpAffine((~bg).astype(np.uint8) * 255, M, (W, H), borderValue=0) > 127; row = lambda y: np.flatnonzero(F[int(y)]); fore = A[int(ye - .75 * D):int(ye - .55 * D), int(xm - .3 * D):int(xm + .3 * D)].reshape(-1, 3); bald = np.linalg.norm(np.median(fore, 0) - skin) < 14 and np.percentile(np.linalg.norm(fore - np.median(fore, 0), axis=1), 90) < 12
        tp = np.flatnonzero(F[:, int(xm)]); up = A[tp[0] + int(.06 * D):max(int(ye - .5 * D), tp[0] + int(.06 * D) + 2), int(xm - .12 * D):int(xm + .12 * D)].reshape(-1, 3); bald = bald and np.mean(np.linalg.norm((up - skin) * [.45, 1, 1], axis=1) < 12) > .85   # 額だけでなく、頭の上まで肌の色か。髪があれば、外形は髪の形なので使わない
        if not bald and len(tp):   # 髪の外形：頭はこの内側にある（大きさの上限にだけ使う）
            yy = np.linspace(tp[0] + .02 * D, ye - .15 * D, 16); q = [[xm, tp[0]]] + [[row(v)[a], v] for a in (0, -1) for v in yy if len(row(v))]; out["hair_line"] = np.array(q, float)
        if bald:
            top = np.flatnonzero(F[:, int(xm)])[0]; ys = np.arange(top + 2, int(ye + .75 * D)); ex = np.array([row(v)[[0, -1]] for v in ys], float); hw = [xm - ex[:, 0], ex[:, 1] - xm]; ears = {}
            for s, h_ in (("R", hw[0]), ("L", hw[1])):
                a = int(np.searchsorted(ys, ye - .55 * D)); dh = smooth(np.gradient(smooth(h_, 2.)), 2.); up_ = np.flatnonzero(dh[a:] > .25); et = a + int(up_[0]) if len(up_) else None
                if et is None: continue
                ot = et + int(np.argmax(h_[et:et + int(.7 * D)])); cs = con[con[:, 0] > xm] if s == "L" else con[con[:, 0] < xm]; ck = np.interp(ys, *(lambda q: (q[:, 1], abs(q[:, 0] - xm)))(cs[np.argsort(cs[:, 1])])); lo_ = np.flatnonzero((h_[ot:] - ck[ot:] < .035 * D)); eb = ot + int(lo_[0]) if len(lo_) else None; g = 1 if s == "L" else -1; ears[s] = dict(top=np.array([xm + g * h_[et], ys[et]]), outer=np.array([xm + g * h_[ot], ys[ot]])); 
                if eb is not None: ears[s]["bottom"] = np.array([xm + g * h_[eb], ys[eb]])
            out["ear"] = ears; et = min([v["top"][1] for v in ears.values()] or [ye]); yy = np.concatenate([[top], np.linspace(top + .02 * D, et - .03 * D, 14)]); q = [[xm, top]] + [[row(v)[0], v] for v in yy[1:]] + [[row(v)[-1], v] for v in yy[1:]]; out["skull"] = np.array(q, float)
            for s in ears:   # 耳の下の端より上の輪郭は、耳に隠れるので使わない
                if "bottom" in ears[s]: g = 1 if s == "L" else -1; out["contour"] = out["contour"][~((g * (out["contour"][:, 0] - xm) > 0) & (out["contour"][:, 1] < ears[s]["bottom"][1] - .02 * D))]
    # 色（sRGB #）
    med = lambda q: np.median(q, 0) if len(q) else skin; hexc = lambda q: "#%02x%02x%02x" % tuple(int(v) for v in np.clip(cv2.cvtColor(np.float32([[q]]), cv2.COLOR_LAB2RGB)[0, 0] * 255 + .5, 0, 255)); col = {}; I = E["L"]["iris"]; yy, xx = np.mgrid[0:H, 0:W]
    cen = A[int(ye + .30 * D):int(ye + .62 * D), int(xm - .12 * D):int(xm + .12 * D)].reshape(-1, 3); base = med(cen[cen[:, 0] > np.percentile(cen[:, 0], 30)]); col["skin"] = hexc(base); bl = np.concatenate([A[int(p[1] + .30 * D):int(p[1] + .42 * D), int(p[0] - .1 * D):int(p[0] + .1 * D)].reshape(-1, 3) for p in (er, el)]); col["blush"] = hexc(med(bl)); q = A[(np.hypot((xx - I[0]) / I[2], (yy - I[1]) / I[3]) < .9) & (yy > I[1] - .3 * I[3])]; q = q[np.argsort(q[:, 0])]; n = len(q); col["iris_dark"], col["iris"], col["iris_light"] = hexc(med(q[n // 20:n // 5])), hexc(med(q[2 * n // 5:3 * n // 5])), hexc(med(q[int(.75 * n):int(.92 * n)])); b = out["brow"]["L"][3:6]; col["brow"] = hexc(med(np.array([A[int(v[1]), int(v[0])] for v in b]))); z = A[int(ye - .2 * D):int(ye), int(el[0] - .2 * D):int(el[0] + .25 * D)].reshape(-1, 3); col["lash"] = hexc(med(z[z[:, 0] < lashL + 6])); mm = out["mouth"][3:6]; col["lip"] = hexc(med(np.concatenate([A[int(v[1] + .03 * D):int(v[1] + .055 * D), int(v[0])] for v in mm]))); f = A[int(max(ye - 1.0 * D, 0)):int(ye - .7 * D), int(xm - .4 * D):int(xm + .4 * D)].reshape(-1, 3); e = E["L"]; up_, lo_ = e["upper"], e["lower"]; z = [A[int(y_), int(x_)] for i in (17, 18, 19, 20) for f_ in (.35, .5, .65) for x_, y_ in [up_[i] * (1 - f_) + lo_[i] * f_]]; col["sclera"] = hexc(med(np.array([v for v in z if v[0] > 60] or [[95, 1, -1]]))); z = A[int(up_[12, 1] - .17 * D):int(up_[12, 1] - .07 * D), int(el[0] - .08 * D):int(el[0] + .08 * D)].reshape(-1, 3); col["fold"] = hexc(z[np.argsort(z[:, 0])[: max(8, len(z) // 40)]].mean(0) * [1, 1, 1] * .5 + base * .5 if np.sort(z[:, 0])[: 8].mean() < base[0] - 14 else base * [.72, 1.5, 1.2]); n_ = out["nose"]; col["nose"] = hexc(med(A[int(n_[1] - .10 * D):int(n_[1] - .02 * D), int(n_[0] - .03 * D):int(n_[0] + .03 * D)].reshape(-1, 3))); col["hair"] = None if bg is not None and "skull" in out else hexc(med(f))
    cv = lambda v: {k: cv(x) for k, x in v.items()} if isinstance(v, dict) else v
    r2 = lambda p: np.round(back(p), 2).tolist(); J = dict(size=[im.shape[1], im.shape[0]], roll=round(float(np.degrees(an)), 2), eye={s: dict(upper=r2(E[s]["upper"]), lower=r2(E[s]["lower"]), iris=r2(E[s]["iris"][:2]) + [round(float(v / k_), 2) for k_ in (np.hypot(*R[0]),) for v in E[s]["iris"][2:]], lash_tip=r2(E[s]["lash_tip"])) for s in "LR"}, brow={s: r2(out["brow"][s]) for s in "LR"}, brow_width={s: round(v / np.hypot(*R[0]), 2) for s, v in out.get("brow_width", {}).items()}, nose=r2(out["nose"]), mouth=r2(out["mouth"]), chin=r2(out["chin"]), contour=r2(out["contour"]), color=col, seed="model" if seed is None else "hand")
    if "hair_line" in out: J["hair_line"] = r2(out["hair_line"])
    if "skull" in out: J["skull"] = r2(out["skull"]); J["ear"] = {s: {k: r2(v) for k, v in q.items()} for s, q in out["ear"].items()}
    c = J["chin"][1]; J["neck"] = neck_rows(im, col["skin"], c, c - (J["eye"]["L"]["iris"][1] + J["eye"]["R"]["iris"][1]) / 2)
    return J


def overlay(img, J, path=None, scale=None):
    """読んだ目印を絵に重ねた図"""
    im = load(img) if not isinstance(img, np.ndarray) else img; P = np.array(J["contour"] + J.get("skull", []) + J["brow"]["L"] + J["brow"]["R"]); a, b = P.min(0), P.max(0); m = .18 * (b - a).max(); a, b = np.maximum(a - m, 0).astype(int), (b + m).astype(int); c = im[a[1]:b[1], a[0]:b[0]]; k = scale or max(1, 1100 / c.shape[0]); c = cv2.resize(c, None, fx=k, fy=k, interpolation=cv2.INTER_CUBIC); q = lambda p: tuple(int(v) for v in (np.asarray(p, float) - a) * k * 8); ln = lambda p, col, w=1: cv2.polylines(c, [np.array([q(v) for v in p])], False, col, w, cv2.LINE_AA, 3); dot = lambda p, col: cv2.circle(c, q(p), 24, col, -1, cv2.LINE_AA, 3)
    ln(J["contour"], (0, 90, 255)); [ln(J["brow"][s], (0, 160, 0)) for s in "LR"]; ln(J["mouth"], (0, 90, 255)); dot(J["nose"], (255, 0, 0)); dot(J["chin"], (255, 0, 0)); [dot(p, (255, 120, 0)) for p in J.get("skull", [])]; [dot(v, (160, 0, 200)) for s in J.get("ear", {}).values() for v in s.values()]
    for s in "LR": e = J["eye"][s]; ln(e["upper"], (255, 40, 0)); ln(e["lower"], (0, 120, 255)); x, y, rx, ry = e["iris"]; ln([[x + rx * np.cos(t), y + ry * np.sin(t)] for t in np.linspace(0, 2 * np.pi, 60)], (0, 200, 0)); dot(e["lash_tip"], (255, 0, 200))
    if path: from PIL import Image; Image.fromarray(c).save(path)
    return c


def neck_rows(im, skin, y0, unit, F=None, nape=None):
    """首の左右の縁。y0: あご先（横顔ならあごの下の端）の高さ、unit: 目〜あごの画素数。→ [[y, 左の x, 右の x, 左の縁が肌か, 右の縁が肌か]]。背景が無地でないとき・首が見えないときは空
    肩へ広がる所は首ではないので、上から見て、それまでのいちばん細い所の 1.15 倍に広がる手前まで（胸像の台座の丸い下端を、細い首と読まない）。nape: 横顔で首の後ろになる側（1 左、2 右）。その側だけ、あごより上の、肌が見えているうなじも読む"""
    if F is None:
        bg = background(im)
        if bg is None: return []
        F = ~bg
    A = lab(cv2.GaussianBlur(im, (0, 0), 2)); sk = np.linalg.norm((A - lab(np.uint8([[[int(skin[i:i + 2], 16) for i in (1, 3, 5)]]]))[0, 0]) * [.3, 1, 1], axis=-1) < 17; W = F.shape[1]; m = max(3, int(.03 * unit)); R = []
    for y in range(int(y0 + (.06 if nape is None else -.40) * unit), F.shape[0] - 3, max(1, int(.02 * unit))):
        x = np.flatnonzero(F[y])
        if not len(x) or x[0] < 2 or x[-1] > W - 3: break
        g = np.split(x, np.flatnonzero(np.diff(x) > 2) + 1); g.sort(key=len)
        if y > y0 + (0 if nape is None else .22 * unit) and len(g) > 1 and len(g[-2]) > .12 * len(g[-1]): break   # 切り口がえぐれて、左右に分かれた所
        g = g[-1]; R.append([y, g[0], g[-1], sk[y, min(g[0] + m, W - 1)], sk[y, max(g[-1] - m, 0)]])
    R = np.array(R, float)
    if nape and len(R): R[R[:, 0] < y0 + .06 * unit, 5 - nape] = 0   # あごより上は、前の縁が顔なので使わない
    if len(R) < 6: return []
    b = R[:, 0] > y0 + (.06 if nape is None else .22) * unit;   # 横顔は、あごの下からのどへ戻る線を切り口と見ない
    st = max(1, int(.02 * unit)); e = np.r_[[False], (np.abs(np.diff(R[:, 1:3], axis=0)) > 2.5 * st).any(1)] & b   # 縁が急に横へ走る所は、首の切り口
    if b.any(): v = R[:, 2] - R[:, 1]; e |= b & (v < .8 * np.median(v[b][:5]))
    if e.any(): R = R[: max(0, int(np.argmax(e)) - 2)]
    if len(R) < 6: return []
    w = smooth(R[:, 2] - R[:, 1], 1.5); wide = np.flatnonzero(w > 1.15 * np.minimum.accumulate(w)); R = R[: int(wide[0]) if len(wide) else len(R)]; return R.round(2).tolist() if len(R) >= 6 else []


def side(img, face=None, skin=None, facing=None):
    """横顔の絵（左右どちら向きでもよい。髪がないか、顔の線が背景に抜けている物）→ 横顔の線。
    line: 額 → 鼻 → あご先 → あごの下 の画素の並び（顔の向きを左にそろえる前の、元の絵の座標）。
    nose（鼻先）・nasion（鼻の付け根）・lip_u・lip_l・stomion（口の合わせ目）・chin（あごのいちばん前）・menton（あごの下の端）も返す。back: 後頭部の線"""
    im = load(img) if not isinstance(img, np.ndarray) else img; bg = background(im)
    if bg is None: raise RuntimeError("横顔の絵は、背景が無地の物を使ってください")
    A = lab(cv2.GaussianBlur(im, (0, 0), 2)); sk = None if skin is None else np.linalg.norm((A - lab(np.uint8([[[int(skin[i:i + 2], 16) for i in (1, 3, 5)]]]))[0, 0]) * [.45, 1, 1], axis=-1) < 12   # 肌の所（明るさの差は弱めに見る）
    F = (~bg).astype(np.uint8); nc, lb, st, _ = cv2.connectedComponentsWithStats(cv2.morphologyEx(F, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))); F = lb == 1 + np.argmax(st[1:, 4]); F = cv2.morphologyEx(F.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8)) > 0; ys = np.flatnonzero(F.any(1)); W = F.shape[1]
    ex = np.array([np.flatnonzero(F[y])[[0, -1]] for y in ys], float); wd = smooth(ex[:, 1] - ex[:, 0], 3.); hd = int(np.argmax(wd[: int(.6 * len(wd))])); nk = hd + int(np.argmin(wd[hd:])) + 1; F_ = F; ys, ex = ys[:nk], ex[:nk]; H = len(ys)   # 首のいちばん細い所より上だけ
    h = H if face is None else face
    if H < .3 * F.shape[0]: raise RuntimeError("横顔の絵から頭を抜き出せません（背景と肌の色が近すぎるか、頭が小さすぎます）")
    # 鼻の側：中ほどの高さで、線のでこぼこが細かい側
    band = slice(int(.35 * H), int(.75 * H)); rough = [np.abs(np.diff(smooth(ex[band, a], H * .004), 2)).sum() for a in (0, 1)]; flip = rough[1] > rough[0]; hair = False; m_ = int(.015 * H) + 3
    if sk is not None:   # 肌が縁まで来ている側が顔。両側とも肌（髪のない頭）なら、でこぼこで決める
        on = np.array([[sk[y, int(np.clip(e[0] + m_, 0, W - 1))], sk[y, int(np.clip(e[1] - m_, 0, W - 1))]] for y, e in zip(ys[band], ex[band])], float).mean(0); hair = bool(abs(on[0] - on[1]) > .25); flip = bool(on[1] > on[0]) if hair else flip
    if facing is not None: flip = facing == "right"
    f = (W - 1 - ex[:, 1]) if flip else ex[:, 0]; b = (W - 1 - ex[:, 0]) if flip else ex[:, 1]; f = smooth(f, H * .0025); X = lambda v: (W - 1 - v) if flip else v
    r_ = int(.07 * H); pro = np.full(H, -1.); pro[r_:-r_] = np.minimum(f[2 * r_:], f[:-2 * r_]) - f[r_:-r_]; pro[: int(.35 * H)] = pro[int(.85 * H):] = -1; a = int(np.argmax(pro)); r_ //= 2; a = a - r_ + int(np.argmin(f[a - r_:a + r_ + 1])); n0 = max(int(.15 * H), a - int(.20 * H)); na = n0 + int(np.argmax(f[n0:a] - .25 * np.abs(np.arange(n0, a) - (a - .10 * H)))); d = np.gradient(f)
    # あごの下：前の縁が後ろへ大きく逃げる所
    e = min(H - 2, a + int(.28 * H)); w_ = max(3, int(.02 * H)); lim = np.flatnonzero(f[a + int(.08 * H) + w_:] - f[a + int(.08 * H):-w_] > .055 * H) + w_ // 2; me = a + int(.08 * H) + int(lim[0]) if len(lim) else e; c = a + int(.3 * (me - a)); ch = c + int(np.argmin(f[c:me] + 0)) if me > c + 3 else me
    # 唇：鼻とあごを結ぶ線からの出っ張りの山と谷
    seg = np.arange(a, me); from scipy.signal import find_peaks; g = f[seg] - np.interp(seg, [a, me], [f[a], f[me]]); lo = int(.12 * len(seg)); val, _ = find_peaks(-g[lo:], prominence=H * .0006); pk, pr = find_peaks(g[lo:], prominence=H * .0006); val, pk = val + lo, pk + lo; pt = lambda i: [float(X(f[i])), float(ys[i])]
    out = dict(flip=bool(flip), nose=pt(a), nasion=pt(na), menton=pt(me), line=[pt(i) for i in range(max(0, int(.02 * H)), me + 1, max(1, H // 220))], back=[[float(X(b[i])), float(ys[i])] for i in range(0, len(ys), max(1, H // 60))], bumps=[pt(seg[i]) for i in val], dips=[pt(seg[i]) for i in pk], top=float(ys[0]), hair=hair)
    if skin is not None: out["neck"] = neck_rows(im, skin, ys[me], ys[me] - ys[na], F_, 1 if flip else 2)
    if hair:   # 髪の生えぎわ：縁が肌でなくなる高さ。これより上の線は髪なので、額の形には使わない
        v = np.array([sk[ys[i], int(np.clip(X(f[i] + m_), 0, W - 1))] for i in range(a)]); v = cv2.blur(v.astype(np.float32)[:, None], (1, 2 * m_ + 1))[:, 0] > .5; n = max(4, int(.07 * H)); q = np.flatnonzero(np.convolve(v, np.ones(n), "valid") > n - .5); out["hairline"] = float(ys[q[0]]) if len(q) else float(ys[na])   # 上から見て、肌が続きはじめる所（眉が縁に掛かる絵がある）
    return out


# ---- 見た目の作り分け：目元・口・頬・耳を、形（輪郭の折れ線）と色（切り抜いた絵）で読む。形と色の付け方は style.py
FINE = 1100.   # 目の幅をこの画素数にそろえた写しの上で読む


def _cut(im, c, an, k, half):
    """中心 c・傾き an・倍率 k・半分の大きさ half（写しの画素）で切り出す"""
    w, h = 2 * half[0], 2 * half[1]; s, t = np.sin(an), np.cos(an); A = np.array([[t / k, -s / k, 0], [s / k, t / k, 0]]); A[:, 2] = np.asarray(c, float) - A[:, :2] @ np.array([w / 2, h / 2])
    a = cv2.warpAffine(im, A, (w, h), flags=(cv2.INTER_CUBIC if k > 1 else cv2.INTER_AREA) | cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_REPLICATE); return a, A


def _loops(m, eps, least):
    """0/255 の面 → 外形の折れ線の一覧。小さい塊は捨てる"""
    cs, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE); return [cv2.approxPolyDP(c, eps, True)[:, 0].astype(float) for c in cs if cv2.contourArea(c) > least]


def _bleed(a, m, r=3):
    """面 m の外へ、中の色を広げる（縁で肌の色が混ざらないように）"""
    from scipy.ndimage import distance_transform_edt as edt
    q = cv2.erode(m, np.ones((2 * r + 1,) * 2, np.uint8)) > 0; q = q if q.any() else m > 0; i = edt(~q, return_distances=False, return_indices=True); return a[i[0], i[1]]


def eye_style(im, J, side="L"):
    """目元の形と色。座標は 目頭 → 目尻 が x の正、上が正、目の幅 1（原点は目頭と目尻の中点）。右目の絵は左右を返して左にそろえる。
      up, low  目の開きの上・下の縁（目頭 → 目尻）  iris [x, y, 横半径, 縦半径]
      lash, under, fold  上まつ毛・下まつ毛・ふたえの線の外形（折れ線の一覧）
      image    色の絵、uv [倍率 x, y, 原点 x, y]（形の座標 → 絵の 0〜1）
      glint    瞳の中の白い点の外形（瞳の中心と半径で 1 にした座標。左右を返さない）"""
    e = J["eye"][side]; U, L = np.array(e["upper"], float), np.array(e["lower"], float); an = np.radians(J["roll"]); a, b = U[0], U[-1]; w = np.linalg.norm(b - a); k = FINE / w; c = (a + b) / 2; half = (int(FINE * .92), int(FINE * .62)); A, M = _cut(im, c, an, k, half)
    if side == "R": A = A[:, ::-1].copy()
    to = lambda p: (np.asarray(p, float) - M[:, 2]) @ np.linalg.inv(M[:, :2]).T   # 絵の画素 → 写しの画素
    def loc(p): q = to(p); q[..., 0] = 2 * half[0] - 1 - q[..., 0] if side == "R" else q[..., 0]; return q
    s = lambda q: np.stack([(q[..., 0] - half[0]) / FINE, (half[1] - q[..., 1]) / FINE], -1)   # 写しの画素 → 目の座標
    u, l = loc(U), loc(L); G = cv2.GaussianBlur(A, (0, 0), 2.2); Q = lab(G); skin = np.median(Q[(np.hypot(*(np.indices(Q.shape[:2]) - np.array([half[1] * 1.75, half[0]])[:, None, None])) < 90)], 0); sk0 = lab(np.uint8([[[int(J["color"]["skin"][v:v + 2], 16) for v in (1, 3, 5)]]]))[0, 0]
    if np.linalg.norm(skin - sk0) > 16: near = np.linalg.norm(Q - sk0, axis=-1) < 14; skin = np.median(Q[near], 0) if near.sum() > 2000 else sk0   # 見本の場所に、まつ毛や影が掛かっていたとき
    D = skin[0] - Q[..., 0]; E = np.linalg.norm(Q - skin, axis=-1)
    ch = np.hypot(Q[..., 1], Q[..., 2]); i = e["iris"]; ic = loc(np.array(i[:2])[None])[0]; r = np.array(i[2:]) * k
    yy, xx = np.indices(D.shape); x0, x1 = min(u[0, 0], u[-1, 0]), max(u[0, 0], u[-1, 0]); tp = loc(np.array(e["lash_tip"], float)[None])[0]; box = (xx > x0 - .24 * FINE) & (xx < x1 + .34 * FINE)
    bl = loc(np.array(J["brow"][side], float)); bw = max((J.get("brow_width", {}).get(side) or 0) * k * .75, .05 * FINE); brow = np.zeros(D.shape, np.uint8); cv2.polylines(brow, [np.round(bl).astype(np.int32)], False, 255, int(2 * bw)); brow = brow > 0
    line = lambda q, x: np.interp(x, q[:, 0], q[:, 1]); up, lw = line(u, xx[0]), line(l, xx[0])
    # 目の開き：白目（色みが肌の半分より薄い）と、上の縁より下の瞳。J の縁は、目頭と目尻の内側を直線で落とすことがある
    old = np.zeros(D.shape, np.uint8); cv2.fillPoly(old, [np.round(np.r_[u, l[::-1]]).astype(np.int32)], 255); iris = (np.hypot((xx - ic[0]) / r[0], (yy - ic[1]) / r[1]) < .985) & (yy > up[None]) & (yy < lw[None] - 4); reach = cv2.dilate(old, np.ones((131, 91), np.uint8)) > 0; sat = np.hypot(*skin[1:])
    white = (ch < .55 * sat) & (Q[..., 0] > 58) & reach & (yy > up[None] - 4) if sat > 7 else (old > 0) & (D < 30)   # 肌が白い絵では、色みで分けられない
    op = cv2.morphologyEx(((white | iris) * 255).astype(np.uint8), cv2.MORPH_OPEN, np.ones((15, 15), np.uint8)); n, lb, st, _ = cv2.connectedComponentsWithStats(op); near = np.unique(lb[cv2.dilate(iris.astype(np.uint8), np.ones((61, 61), np.uint8)) > 0]); op = (np.isin(lb, [j for j in near if j and st[j, 4] > 1500]) * 255).astype(np.uint8)
    t = np.zeros_like(op); cv2.fillPoly(t, [cv2.convexHull(np.argwhere(op)[:, ::-1].astype(np.int32))], 255)
    if not .7 < (t > 0).sum() / (old > 0).sum() < 1.45: t = old   # 髪などで読めないときは J のまま
    op = ((cv2.GaussianBlur(t, (0, 0), 7) > 127) * 255).astype(np.uint8); inner = cv2.erode(op, np.ones((5, 5), np.uint8)) > 0
    rim = (np.hypot((xx - ic[0]) / r[0], (yy - ic[1]) / r[1]) < 1.08) & (yy > up[None] + .05 * FINE) & (yy < lw[None] - .02 * FINE);
    for far in (x1 + .34 * FINE, tp[0] + .015 * FINE):   # 2回目は、まつ毛が髪とつながって捨てられたとき：まつ毛の先より外を見ない
        if far < x1: break
        box = (xx > x0 - .24 * FINE) & (xx < far); dark = (D > 30) & box & ~inner & ~rim & ~(brow & (yy < up[None] - .10 * FINE)); n, lb, st, _ = cv2.connectedComponentsWithStats(dark.astype(np.uint8)); ring = cv2.dilate(op, np.ones((25, 25), np.uint8)) > 0; upper = np.zeros_like(dark); under = np.zeros_like(dark)
        for i in range(1, n):
            m = lb == i; t = m & ring
            if st[i, 4] < 60 or not t.any() or st[i, 0] + st[i, 2] >= box.shape[1] - 2: continue
            ys, xs = np.nonzero(m); above = (ys < line(np.r_[u], xs) + 6).mean() > .4; (upper if above and st[i, 4] > 4000 else under)[m] = True
        if upper.any(): break
    near = yy < lw[None] + .13 * FINE; under &= near & (yy > up[None] + .1 * FINE); f = lambda m, r=1.6: ((cv2.GaussianBlur(m.astype(np.float32), (0, 0), r) > .5) * 255).astype(np.uint8)
    # ふたえの線：上まつ毛の少し上にある、肌より暗い細い線
    top = np.where(upper.any(0), upper.argmax(0), 9999)[None]; ys = (D - cv2.GaussianBlur(D, (0, 0), 30) > 5) & (D > 9) & (yy < up[None] - .06 * FINE) & (yy > up[None] - .42 * FINE) & (xx > x0 + .02 * FINE) & (xx < x1) & ~(cv2.dilate(upper.astype(np.uint8), np.ones((19, 19), np.uint8)) > 0) & ~brow; n, lb, st, _ = cv2.connectedComponentsWithStats(ys.astype(np.uint8)); fold = np.zeros_like(dark)
    if n > 1:
        i = 1 + int(np.argmax(st[1:, 2] * (st[1:, 2] > 2.2 * st[1:, 3])))
        if st[i, 2] > .25 * FINE: fold = lb == i
    if fold.any():   # 眉がまぶたのすぐ上まで来ている絵では、間に見える暗い所は、ふたえの線ではなく眉の影や目の上端
        cx = np.flatnonzero(fold.any(0)); o_ = np.argsort(bl[:, 0])
        if np.median(up[cx] - np.interp(cx, bl[o_, 0], bl[o_, 1]) - bw) < .12 * FINE: fold[:] = False
    U_, N_, F_ = f(upper), f(under), f(fold); im2 = A.copy().astype(np.float32); al = cv2.dilate(U_ | N_ | F_, np.ones((3, 3), np.uint8)); C = np.where((cv2.dilate(U_, np.ones((25, 25), np.uint8)) > 0)[..., None], _bleed(A, U_, 4), _bleed(A, N_ | F_ if (N_ | F_).any() else U_, 1))
    q = max(cv2.findContours(op, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0], key=cv2.contourArea)[:, 0].astype(float); q = np.stack([smooth(np.r_[q[-60:, a], q[:, a], q[:60, a]], 6)[60:-60] for a in (0, 1)], 1)
    out = dict(up=s(u), low=s(l), iris=np.r_[s(ic), r / FINE], lash=[s(q) for q in _loops(U_, 1.1, 2500)], under=[s(q) for q in _loops(N_, .9, 60)], fold=[s(q) for q in _loops(F_, .9, 200)], image=C, uv=np.array([FINE / (2 * half[0]), -FINE / (2 * half[1]), .5, .5]), open=s(q[::4]))
    W = lab(A); wh = ((W[..., 0] > 96) & (np.hypot(W[..., 1], W[..., 2]) < 9) & (np.hypot((xx - ic[0]) / r[0], (yy - ic[1]) / r[1]) < 1.04) & inner).astype(np.uint8) * 255; g = 1 if side == "L" else -1; out["glint"] = [(q - ic) / r * [g, -1] for q in _loops(wh, .8, 90) if (np.hypot(*((q - ic) / r).T) < .97).mean() > .6]; out["debug"] = (A, U_, N_, F_); return out


def skin_paint(im, J, e, n=2048):
    """正面の絵の、肌に塗られた物（頬の赤み・鼻の印・ふたえの桃色・唇の色）だけを、肌の色に対する比（1 が肌のまま）で取り出す。
    戻り値 dict(ratio 絵と同じ大きさの (h,w,3)、at 目印の画素：mid 左右の中心、eye 目の高さと左右の間、nose, mouth, chin の高さ)。輪郭の線・まつ毛・目・眉・口の線は、まわりの色で埋める"""
    h, w = im.shape[:2]; lin = np.where((c := im.astype(np.float32) / 255) <= .04045, c / 12.92, ((c + .055) / 1.055) ** 2.4); C = np.array(J["contour"], float); mid = float((C[0, 0] + C[-1, 0]) / 2); eyes = {s: np.array(J["eye"][s]["iris"][:2]) for s in "LR"}; ez = float(np.mean([v[1] for v in eyes.values()])); half = np.ptp(C[:, 0]) / 2; ch = float(J["chin"][1]); u = ch - ez; Q = lab(cv2.GaussianBlur(im, (0, 0), 1.2))
    # 顔の内側：輪郭より内へ、額は眉の上まで
    top = min(p[1] for s in "LR" for p in J["brow"][s]) - .25 * u; g0, g1 = ((C[k0, 0] - C[k1, 0]) / (C[k0, 1] - C[k1, 1]) * (ez - C[k0, 1]) for k0, k1 in ((0, 8), (-1, -9))); poly = np.vstack([[C[0, 0] + g0, top], [C[0, 0] + g0, ez], C, [C[-1, 0] + g1, ez], [C[-1, 0] + g1, top]]); keep = np.zeros((h, w), np.uint8); cv2.fillPoly(keep, [np.round(poly).astype(np.int32)], 255); r = int(.12 * u); keep = cv2.erode(cv2.copyMakeBorder(keep, r, r, r, r, cv2.BORDER_CONSTANT), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (r, r)))[r:-r, r:-r]   # 目印の輪郭は耳の下からなので、目の高さまで伸ばす
    f = np.zeros((h, w), np.uint8); f[int(top + .10 * u):int(top + .20 * u), int(mid - .3 * half):int(mid + .3 * half)] = 1; S = np.median(lin[f > 0], 0); Sl = np.median(Q[f > 0], 0)
    hole = np.zeros((h, w), np.uint8)
    for s in "LR":
        q = np.array(J["eye"][s]["upper"] + J["eye"][s]["lower"][::-1]); cv2.fillPoly(hole, [np.round(q).astype(np.int32)], 255); b = np.round(np.array(J["brow"][s])).astype(np.int32); cv2.polylines(hole, [b], False, 255, int(2.2 * (J.get("brow_width", {}).get(s) or 10)))
        x = eyes[s]; g = np.zeros_like(hole); a = np.ptp(q, axis=0); cv2.ellipse(g, (int(x[0]), int(x[1])), (int(.95 * a[0]), int(.95 * a[1])), 0, 0, 360, 255, -1); hole |= (g > 0).astype(np.uint8) * 255 * ((Q[..., 0] < Sl[0] - 11) | (np.hypot(Q[..., 1], Q[..., 2]) < .55 * np.hypot(*Sl[1:]))).astype(np.uint8)
        g = np.zeros_like(hole); cv2.fillPoly(g, [np.round(q).astype(np.int32)], 255); hole |= cv2.dilate(g, np.ones((int(.04 * a[0]) * 2 + 1,) * 2, np.uint8))
    m = np.array(J["mouth"]); g = np.zeros_like(hole); cv2.polylines(g, [np.round(m).astype(np.int32)], False, 255, int(.07 * u)); hole |= (g > 0).astype(np.uint8) * 255 * (Q[..., 0] < .90 * Sl[0]).astype(np.uint8); hole = cv2.dilate(hole, np.ones((int(.010 * u) * 2 + 1,) * 2, np.uint8)); hole[keep == 0] = 255
    # 額に掛かる髪：顔の外から続いている、肌と違う色。肌には写さない
    q = ((np.linalg.norm(Q - Sl, axis=2) > 9) & (np.arange(h)[:, None] < ez + .15 * u) & (keep > 0)).astype(np.uint8); q |= (cv2.dilate((keep == 0).astype(np.uint8), np.ones((5, 5), np.uint8)) & (np.arange(h)[:, None] < ez + .15 * u) & (np.arange(h)[:, None] > top - .1 * u)).astype(np.uint8); n, lb = cv2.connectedComponents(q); hair = np.isin(lb, np.setdiff1d(np.unique(lb[(q > 0) & (keep == 0)]), [0])) & (keep > 0); k = int(.035 * u) * 2 + 1; hole[cv2.dilate(hair.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))) > 0] = 255
    hair = cv2.GaussianBlur(cv2.dilate(hair.astype(np.float32), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))), (0, 0), .03 * u)[..., None]
    R = np.clip(lin / S, 0, 1.); ok = (hole == 0).astype(np.float32); near = _bleed(R, (ok * 255).astype(np.uint8), 1); k = int(.02 * u) * 2 + 1; soft = cv2.GaussianBlur(near.astype(np.float32), (k, k), 0); R = np.where(ok[..., None] > 0, R, soft)
    lid = np.zeros((h, w), np.uint8)   # 目の中と上まぶたは、閉じたときに引き伸ばされて見えるので、肌の色のままにする
    for s in "LR": q = np.array(J["eye"][s]["upper"] + J["eye"][s]["lower"][::-1]); b = np.ptp(q, axis=0); c = (q.min(0) + q.max(0)) / 2; cv2.ellipse(lid, (int(c[0]), int(c[1] - .12 * b[1])), (int(.80 * b[0]), int(.62 * b[1])), 0, 0, 360, 255, -1)
    lid = cv2.GaussianBlur(lid.astype(np.float32) / 255, (0, 0), .015 * u)[..., None] * (hole > 0)[..., None]; R = 1 + (R - 1) * (1 - np.clip(cv2.GaussianBlur(lid, (0, 0), .012 * u)[..., None] * 1.4, 0, 1))
    d = np.linalg.norm(Q - Sl, axis=2); a = np.clip((d - 1.2) / 2., 0, 1)[..., None]; R = np.where(ok[..., None] > 0, 1 + (R - 1) * a, R); edge = cv2.GaussianBlur(keep.astype(np.float32) / 255, (0, 0), .022 * u)[..., None]; edge = np.clip(edge * 2 - 1, 0, 1); far = np.abs(np.arange(w) - mid); tip = max(abs(J["eye"][s]["lash_tip"][0] - mid) for s in "LR"); edge = edge * np.clip(1 - (far - tip) / (.07 * u), 0, 1)[None, :, None]; R = 1 + (R - 1) * edge
    R = 1 + (R - 1) * (1 - np.clip(hair * 1.6, 0, 1))
    nx, ny = J["nose"]; near = np.exp(-(((np.arange(w)[None] - nx) / (.10 * u)) ** 2 + ((np.arange(h)[:, None] - ny) / (.10 * u)) ** 2))[..., None]; pale = np.clip((R.min(2, keepdims=True) - .45) / .25, 0, 1); R = 1 + (R - 1) * (1 - .5 * near * pale)   # 鼻の淡い影は、立体の影と重なるので半分に
    return dict(ratio=R.astype(np.float32), mid=mid, eye=[ez, float(np.mean([abs(v[0] - (eyes["L"][0] + eyes["R"][0]) / 2) for v in eyes.values()]))], eyemid=float((eyes["L"][0] + eyes["R"][0]) / 2), nose=float(J["nose"][1]), mouth=float(m[len(m) // 2, 1]), chin=ch)


def ear_paint(im, z0, z1):
    """横顔の絵（髪なし、どちら向きでも）の耳：中の溝の線と影を、肌の色に対する比で。z0, z1: 耳のある高さの範囲（画素、上と下）。戻り値 dict(ratio, front)（前が左になる向きにそろえた、耳の外形ちょうどの切り抜き）か None"""
    h, w = im.shape[:2]; bg = background(im)
    if bg is None: return None
    Q = lab(cv2.GaussianBlur(im, (0, 0), 1.)); z0, z1 = int(z0), int(z1); H = z1 - z0; body = ~bg; row = body[(z0 + z1) // 2]; x0, x1 = np.flatnonzero(row)[[0, -1]]; sk = np.median(Q[z0:z1][body[z0:z1]], 0); dark = (Q[..., 0] < sk[0] - 30).astype(np.uint8)
    box = np.zeros_like(dark); box[max(z0 - int(.25 * H), 0):z1 + int(.02 * H), x0 + int(.25 * (x1 - x0)):x1 - int(.12 * (x1 - x0))] = 1; n, lb, st, ce = cv2.connectedComponentsWithStats(cv2.dilate(dark, np.ones((3, 3), np.uint8)) * box); best = None
    for i in range(1, n):
        if .55 * H < st[i, 3] < 1.6 * H and .3 * H < st[i, 2] < 1.2 * H and (best is None or st[i, 2] * st[i, 3] > st[best, 2] * st[best, 3]): best = i
    if best is None: return None
    X = np.argwhere(lb == best)[:, ::-1].astype(np.int32); hull = cv2.convexHull(X); m = np.zeros_like(dark); cv2.fillPoly(m, [hull], 1); a, b, c, d = st[best, :4]; lw = max(3, int(np.median(cv2.distanceTransform(dark * (lb == best).astype(np.uint8), cv2.DIST_L2, 3)[dark * (lb == best) > 0]) * 5)); m = cv2.erode(m, np.ones((lw * 2 + 1,) * 2, np.uint8)); lin = np.where((q := im.astype(np.float32) / 255) <= .04045, q / 12.92, ((q + .055) / 1.055) ** 2.4)
    hi = Q[..., 0] > np.percentile(Q[..., 0][m > 0], 55); S = np.median(lin[(m > 0) & hi], 0); R = np.clip(lin / S, 0, 1); soft = cv2.GaussianBlur(m.astype(np.float32), (0, 0), lw * .4)[..., None]; R = 1 + (R - 1) * soft; R = R[b:b + d, a:a + c]; left = a + c / 2 > (x0 + x1) / 2; t = np.linspace(0, 1, c), np.linspace(0, 1, d); f = lambda v: np.clip(np.minimum(v, 1 - v) / .11, 0, 1); R = 1 + (R - 1) * (f(t[0])[None] * f(t[1])[:, None])[..., None]; return dict(ratio=(R if left else R[:, ::-1]).astype(np.float32), box=[int(a), int(b), int(c), int(d)], left=bool(left))



def mouth_style(im, J):
    """閉じた口の線の形と色。座標は、口の幅 1（原点は両端の中点）。line: 口の線の中心（左 → 右）、shape: 線の外形、image・uv は eye_style と同じ"""
    m = np.array(J["mouth"], float); a, b = m[0], m[-1]; w = np.linalg.norm(b - a); k = 700. / w; half = (int(700 * .72), int(700 * .30)); A, M = _cut(im, (a + b) / 2, np.arctan2(b[1] - a[1], b[0] - a[0]), k, half); q = (m - M[:, 2]) @ np.linalg.inv(M[:, :2]).T; s = lambda q: np.stack([(q[..., 0] - half[0]) / 700, (half[1] - q[..., 1]) / 700], -1); G = lab(cv2.GaussianBlur(A, (0, 0), 1.5)); sk = np.median(G[:60].reshape(-1, 3), 0); x = np.arange(A.shape[1]); y = np.interp(x, q[:, 0], q[:, 1])
    D = sk[0] - G[..., 0]; near = (np.abs(np.arange(A.shape[0])[:, None] - y) < 34) & (x > q[0, 0] - 45) & (x < q[-1, 0] + 45); d = (D > max(14, .4 * np.percentile(D[near], 98))) & near; n, lb, st, _ = cv2.connectedComponentsWithStats(d.astype(np.uint8)); keep = np.isin(lb, [i for i in range(1, n) if st[i, 4] > 40]); c = np.array([np.average(np.arange(A.shape[0]), weights=np.maximum(D[:, i], 0) * near[:, i] + 1e-6) if near[:, i].any() else np.nan for i in x]); ok = keep.any(0); lo, hi = np.flatnonzero(ok)[[0, -1]] if ok.any() else (int(q[0, 0]), int(q[-1, 0])); xs = x[lo:hi + 1]; ys = smooth(np.where(np.isfinite(c[lo:hi + 1]), c[lo:hi + 1], y[lo:hi + 1]), 9)
    for i, v in zip(xs, ys):   # 途切れた所は、細い線でつなぐ
        if not keep[:, i].any(): keep[int(v) - 1:int(v) + 2, i] = True
    m_ = ((cv2.GaussianBlur(keep.astype(np.float32), (0, 0), 1.6) > .42) * 255).astype(np.uint8); return dict(line=s(np.stack([xs, ys], 1)[::max(1, len(xs) // 60)]), lash=[s(p) for p in _loops(m_, .8, 60)], image=_bleed(A, m_, 1), uv=np.array([700 / (2 * half[0]), -700 / (2 * half[1]), .5, .5]), debug=(A, m_))


def panels(im):
    """無地の背景に並んだ三面図を分ける → {"front": 正面の四角, "profile": 真横の四角か None}。四角は (x0, y0, x1, y1)。1人だけの絵や、背景が無地でない絵は、全体を正面とする"""
    h, w = im.shape[:2]; k = max(1, w // 1400); g = im[::k, ::k]; q = lab(cv2.GaussianBlur(g, (0, 0), 1.)); e = np.concatenate([q[:4].reshape(-1, 3), q[:, :3].reshape(-1, 3), q[:, -3:].reshape(-1, 3)]); m = (np.linalg.norm(q - np.median(e, 0), axis=2) > 7).astype(np.uint8); m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8)); n, lb, st, _ = cv2.connectedComponentsWithStats(m); big = [i for i in range(1, n) if st[i, 3] > .45 * max(st[1:, 3]) and st[i, 4] > .2 * max(st[1:, 4])] if n > 1 else []; big = sorted(big, key=lambda i: st[i, 0]); whole = dict(front=(0, 0, w, h), profile=None)
    if len(big) < 2: return whole
    def sym(i):
        x, y, a, b = st[i, :4]; r = np.zeros((b, a), np.uint8); cv2.drawContours(r, [c - [[x, y]] for c in cv2.findContours((lb == i).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0]], -1, 1, -1); r = r[int(.35 * b):int(.80 * b)]; c = np.flatnonzero(r.any(0)); r = r[:, c[0]:c[-1] + 1]; return (r & r[:, ::-1]).sum() / max((r | r[:, ::-1]).sum(), 1)
    S = [sym(i) for i in big]; f = next(j for j, v in enumerate(S) if v > max(S) - .04)   # 正面と後ろは左右対称。先に並ぶ方が正面
    if S[f] < .85: return whole
    p = [j for j in range(len(S)) if j != f and S[j] < S[f] - .08]; p = min(p, key=lambda j: S[j]) if p else None; pad = int(.06 * max(st[big, 3]))
    def box(j): x, y, a, b = st[big[j], :4]; lo = max([0] + [st[i, 0] + st[i, 2] for i in big if st[i, 0] < x]); hi = min([lb.shape[1]] + [st[i, 0] for i in big if st[i, 0] > x]); return tuple(int(v * k) for v in (max(x - pad, (lo + x) // 2), max(st[big, 1].min() - pad, 0), min(x + a + pad, (hi + x + a) // 2), min((st[big, 1] + st[big, 3]).max() + pad, lb.shape[0])))
    return dict(front=box(f), profile=None if p is None else box(p))


def brow_style(im, J, side="L"):
    """眉の形と色。座標は、眉頭 → 眉尻の長さ 1（原点は両端の中点、外向きが正）。右の眉の絵は左右を返す。形・色の持ち方は eye_style と同じ"""
    b = np.array(J["brow"][side], float); a, z = b[0], b[-1]; w = np.linalg.norm(z - a); k = 600. / w; an = np.radians(J["roll"]); half = (int(600 * .72), int(600 * .34)); A, M = _cut(im, (a + z) / 2, an, k, half)
    if side == "R": A = A[:, ::-1].copy()
    q = (b - M[:, 2]) @ np.linalg.inv(M[:, :2]).T; q[:, 0] = 2 * half[0] - 1 - q[:, 0] if side == "R" else q[:, 0]; G = lab(cv2.GaussianBlur(A, (0, 0), 1.6)); sk = np.median(G[:90].reshape(-1, 3), 0); D = np.linalg.norm(G - sk, axis=2); y = np.interp(np.arange(A.shape[1]), q[:, 0], q[:, 1]); near = np.abs(np.arange(A.shape[0])[:, None] - y) < .11 * 600; near &= (np.arange(A.shape[1]) > q[0, 0] - 60) & (np.arange(A.shape[1]) < q[-1, 0] + 60); cut = near & False
    if J.get("eye", {}).get(side) and J.get("brow_width", {}).get(side):   # 眉とまつ毛が触れている絵：目の上の縁が眉のすぐ下にある所は、眉の太さより下を切り離す
        e = (np.array(J["eye"][side]["upper"], float) - M[:, 2]) @ np.linalg.inv(M[:, :2]).T; e[:, 0] = 2 * half[0] - 1 - e[:, 0] if side == "R" else e[:, 0]; e = e[np.argsort(e[:, 0])]; X = np.arange(A.shape[1]); lid = np.interp(X, e[:, 0], e[:, 1], left=1e9, right=1e9); cut = (lid - y < .15 * 600) & (np.arange(A.shape[0])[:, None] > y + .62 * J["brow_width"][side] * k + 4)
        if (lid - y < .15 * 600).any(): cut |= (X < e[0, 0]) & (X > q[0, 0]) & (np.arange(A.shape[0])[:, None] > y + .62 * J["brow_width"][side] * k + 4)
    m = ((D > max(6., .33 * np.percentile(D[near], 97))) & near & ~cut).astype(np.uint8); m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8)); n, lb, st, _ = cv2.connectedComponentsWithStats(m)
    if n < 2: return None
    m = ((cv2.GaussianBlur((lb == 1 + int(np.argmax(st[1:, 4]))).astype(np.float32), (0, 0), 1.6) > .5) * 255).astype(np.uint8); s = lambda p: np.stack([(p[..., 0] - half[0]) / 600, (half[1] - p[..., 1]) / 600], -1); P = [s(p) for p in _loops(m, .8, 200)]
    size = lambda p: abs(np.sum(p[:, 0] * np.roll(p[:, 1], -1) - np.roll(p[:, 0], -1) * p[:, 1])) / 2; P = P if P and sum(map(size, P)) < .17 else None   # 眉でない広い所を拾ったときは使わない
    return dict(shape=P, line=s(q), image=_bleed(A, m, 2), uv=np.array([600 / (2 * half[0]), -600 / (2 * half[1]), .5, .5]), debug=(A, m)) if P else None
