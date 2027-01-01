# Copyright (c) 2026 Lida
"""プリーツスカート。幅と深さをそろえ、同じ向きに倒したひだ。部品に steps の代わりに pleats を書く（長さは cm。前後は、まん中の線からの位置で、後ろは負）。

{"name": "プリーツ", "materials": [表, 裏], "pleats": {
  "shape": [[高さ, 前, 横, 後ろ], …]   上から下までの外形（絵の目盛りの値）
  "count": 24                         ひだの数
  "under": [.35, .9]                  下に重なる深さ（上の端, すそ）
  "open": [.12, .8]                   ひだの山と谷の差（上の端, すそ）
  "step": .5                          すその段。ひだごとに、すそが斜めに下がる量
  "tones": ["#4a5378", "#3a4263", "#2b3150", "#1d2138"]   色：地・うす陰・陰・線
  "stripe": [[2.6, 1.0, "#e9e2cf"]]   すそからの高さ・幅・色
  "rows": 26, "thick": .14}}

絵は、ひだの上の長さで描く。形と線がずれない。"""
import numpy as np
from .cloth import sheet
KEYS = {"shape", "count", "under", "open", "tones", "stripe", "rows", "thick", "lining", "seed", "step"}
OUT, BACK = 9, 4      # 1つのひだの、表と折り返しの点の数


def room(P, V, gap=.011):
    """腰まわりが絵の人より大きい体：足りない所だけ、ひだごと外へ広げる。P (段, 列, 3)"""
    from scipy.ndimage import gaussian_filter
    c = P[:, :, :2].mean(1); z = P[:, :, 2].mean(1); M = 48; need = np.zeros((len(P), M)); V = V[(V[:, 2] > z.min() - .02) & (V[:, 2] < z.max() + .02) & (np.hypot(V[:, 0], V[:, 1]) < .40)]
    for i in range(len(P)):
        k = np.abs(V[:, 2] - z[i]) < .012; X = V[k, :2] - c[i]
        if len(X): np.maximum.at(need[i], (np.arctan2(X[:, 1], X[:, 0]) / (2 * np.pi) * M).round().astype(int) % M, np.linalg.norm(X, axis=1))
    D = P[:, :, :2] - c[:, None]; R = np.linalg.norm(D, axis=2); a = np.arctan2(D[..., 1], D[..., 0]) / (2 * np.pi) * M; j = np.floor(a).astype(int); low = np.full((len(P), M), np.inf); r_ = np.arange(len(P))[:, None] + 0 * j; np.minimum.at(low, (r_, np.round(a).astype(int) % M), R); low = np.where(np.isfinite(low), low, R.mean(1, keepdims=True))
    grow = np.maximum(need + gap - low, 0) * (need > 0)
    if grow.max() < 5e-4: return P
    g = np.maximum(np.maximum(np.roll(grow, 1, 1), grow), np.roll(grow, -1, 1)); g = np.maximum.accumulate(g, 0) * .8 + g * .2; g = np.maximum(gaussian_filter(g, (1.5, 1.2), mode=("nearest", "wrap")), grow); f = a - j; e = g[r_, j % M] * (1 - f) + g[r_, (j + 1) % M] * f; P = P.copy(); P[..., :2] += D / np.maximum(R, 1e-6)[..., None] * e[..., None]; return P


def make(d, mats, against=None):
    from scipy.interpolate import PchipInterpolator
    from .shell import oval
    q = d["pleats"]; bad = set(q) - KEYS
    if bad: raise ValueError(f"{d['name']}: pleats に知らない項目があります：{'、'.join(sorted(bad))}（使えるのは {'・'.join(sorted(KEYS))}）")
    S = np.array(sorted(q["shape"], reverse=True), float) / 100
    if len(S) < 2 or S.shape[1] != 4: raise ValueError(f"{d['name']}: pleats の shape は [高さ, 前, 横, 後ろ] を2段以上書いてください")
    n, k = int(q.get("rows", 26)), int(q.get("count", 24)); t = np.linspace(0, 1, n); z = S[0, 0] + (S[-1, 0] - S[0, 0]) * t; f, w, b = PchipInterpolator(S[::-1, 0], S[::-1, 1:])(z).T; c = (f + b) / 2; th = np.linspace(0, 2 * np.pi, 1441); P = []
    r = np.random.default_rng(int(q.get("seed", 1))); jit = 1 + r.uniform(-.06, .06, k); at = np.r_[0, np.cumsum(jit)] / jit.sum(); u0, u1 = np.array(q.get("under", [.35, .9])) / 100; o0, o1 = np.array(q.get("open", [.12, .8])) / 100; wob = r.uniform(-.25, .25, (k, 2)); cols = None
    for i in range(n):
        R = oval(th, f[i] - c[i], c[i] - b[i], w[i], w[i], 2.15); X = np.stack([c[i] + R * np.cos(th), R * np.sin(th)], 1); s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(X, axis=0), axis=1))]; L = s[-1]; e = t[i]; un, op = u0 + (u1 - u0) * e ** 1.1, o0 + (o1 - o0) * e ** 1.2; x, y, kind = [], [], []
        for j in range(k):
            a, g = at[j] * L, (at[j + 1] - at[j]) * L; v = np.linspace(0, 1, OUT); h = op * (1 + wob[j, 0] * e); x += [*(a + g * v)]; y += [*(h * (v - .5) + h * .16 * np.sin(np.pi * v))]; v = np.linspace(0, 1, BACK + 2)[1:-1]; x += [*(a + g - un * np.sin(np.pi * v) ** .8)]; y += [*(h * .5 - (h + .0006) * v)]
        x, y = np.array(x), np.array(y); th_ = np.interp(np.mod(x, L), s, th); R_ = np.interp(th_, th, R); T = np.stack([np.interp(th_ + .002, th, X[:, m_], period=2 * np.pi) - np.interp(th_ - .002, th, X[:, m_], period=2 * np.pi) for m_ in (0, 1)], 1); T /= np.linalg.norm(T, axis=1, keepdims=True); Nn = np.stack([T[:, 1], -T[:, 0]], 1); Q = np.stack([c[i] + R_ * np.cos(th_), R_ * np.sin(th_)], 1) + Nn * y[:, None]; P.append(np.c_[Q, z[i] - q.get("step", .5) / 100 * e ** 3 * np.tile(np.r_[np.linspace(0, 1, OUT), np.linspace(1, 0, BACK + 2)[1:-1]], k)])
    P = np.stack(P); P = room(P, np.asarray(against["V"])) if against and "V" in against else P; P = np.concatenate([P, P[:, :1]], 1); p = sheet(d["name"], P, mats, q.get("thick", .14) / 100); m = P.shape[1]; per = OUT + BACK; at_ = np.r_[np.linspace(0, .84, OUT), np.linspace(.84, 1, BACK + 2)[1:-1]]; U = np.r_[(np.arange(k)[:, None] + at_).ravel(), k] / k; uv = np.stack(np.broadcast_arrays(U[None], np.linspace(0, 1, n)[:, None]), -1); length = float(z[0] - z[-1]); im = paint(q, k, length, float(L / k)); h_, w_ = im.shape[:2]; uv = np.stack([.5 / w_ + uv[..., 0] * (1 - 1 / w_), .5 / h_ + uv[..., 1] * (1 - 1 / h_)], -1); p.uv = uv.reshape(-1, 2)[p.index]; mats[0].texture, mats[0].color = im, (1, 1, 1); p.weld = None; p.pleat = dict(P=P, z=z)
    from ..core.geom import weld
    p.weld = weld(p.V, 1e-6); p.ridge = np.full(len(p.V), 26.); return p      # ひだの間の線は絵に描いてあるので、外形の線だけを残す


def paint(q, k, length, width):
    """1ひだずつ、重なりの陰・折り目の線・すその線を描く"""
    from .brush import rgb, step, wobble
    px = .8; W1 = max(40, int(width * 1000 / .84 / px)); H = int(length * 1000 / px); r = np.random.default_rng(int(q.get("seed", 1)) + 5); K = [rgb(c) for c in q.get("tones", ["#4a5378", "#3a4263", "#2b3150", "#1d2138"])]; mix = lambda a, b, w: a * (1 - w[..., None]) + b * w[..., None]; u = (np.arange(W1) + .5) / W1; t = ((np.arange(H) + .5) / H)[:, None]; mm = W1 * px; out = []
    for j in range(k):
        s = r.uniform(0, 1, 5); jx = wobble(r, H, W1, 90, 20, px) * .02; x = u[None] + jx; im = np.broadcast_to(K[0], (H, W1, 3)) + 0.; a = (.16 + .13 * s[0]) * (1 - .42 * t); im = mix(im, K[1], 1 - step(x, a, a + .05)); im = mix(im, K[2], 1 - step(x, a * .42, a * .42 + .035)); b = .84 - (.10 + .08 * s[1]) * np.clip(1 - t / (.45 + .4 * s[2]), 0, 1); im = mix(im, K[1], step(x, b, b + .04) * .8); im = mix(im, K[2], step(np.broadcast_to(u, (H, W1)), .845, .86))
        top = 1 - step(t * length * 1000, 6 + 10 * s[3], 22 + 14 * s[3]); im = mix(im, K[2], np.broadcast_to(top, (H, W1)) * .7)      # ベルトの下の陰
        for y, w, c in q.get("stripe", ()):
            d = (1 - t) * length * 100; on = step(d, y - w / 2 - .05, y - w / 2) * (1 - step(d, y + w / 2, y + w / 2 + .05)); sh = np.clip(1 - step(x, a, a + .05) + step(x, .845, .86), 0, 1); im = mix(im, mix(np.broadcast_to(rgb(c), (H, W1, 3)) + 0., rgb(c) * .74, sh), np.broadcast_to(on, (H, W1)))
        line = 1 - step(np.abs(u[None] - .838) * mm, .5, 1.2) + 0 * t; im = mix(im, K[3], line * .92); im = mix(im, K[3], np.broadcast_to(1 - step((1 - t) * length * 1000, 1.0, 1.9), (H, W1)) * .95); out.append(im)
    return np.ascontiguousarray(np.clip(np.concatenate(out, 1) + .5, 0, 255).astype(np.uint8))
