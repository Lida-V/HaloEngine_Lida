# Copyright (c) 2026 Lida
"""束の面を、メッシュで彫る（束の `carve` mm）。毛の山を盛り上げ、山と山の間を沈める。影は、光と形から出る。

絵のある束は、手本の影の場所を「谷」として読む。絵の無い束・尾のように絵を写せない束（`grain` を書いた束）は、毛の流れに沿うくさび形の谷を式で並べる。
どちらも、使うのは谷の場所だけ。塗りは、できた形の深さから決める（手本の濃淡は写さない）"""
import numpy as np
from scipy.ndimage import gaussian_filter, map_coordinates
CELL = .6                                                # 図の1ます mm
ROUND, FLOOR = 7.5, 3.2                                  # 山・谷の肩の丸み mm


def _clean(m, area, long):
    """小さな点・短い切れ端を除く（どちらも mm）"""
    import cv2
    n, l, s, _ = cv2.connectedComponentsWithStats(m.astype(np.uint8), connectivity=8); ok = (s[:, 4] * CELL ** 2 >= area) & (np.maximum(s[:, 2], s[:, 3]) * CELL >= long); ok[0] = False; return ok[l]


def art(pic, W, H):
    """手本の絵の影の場所 (縦, 横) と、細い線の場所"""
    import cv2
    from .paint import tone
    T, U = np.meshgrid((np.arange(H) + .5) / H, (np.arange(W) + .5) / W, indexing="ij"); b = gaussian_filter(tone(pic, T, U), (3.2 / CELL, .5 / CELL), mode="nearest"); along = lambda m, mm: cv2.morphologyEx(m.astype(np.uint8), cv2.MORPH_OPEN, np.ones((max(3, int(mm / CELL)) | 1, 1), np.uint8)) > 0; mm = float(np.clip(.05 * H * CELL, 11, 18)); dark = _clean(along(b < .62, .6 * mm), 34, 1.4 * mm); e = int(.87 * H); dark[e:] |= dark[e - 3:e].any(0)      # 毛先まで続く影は、先端まで通す（先は細く、絵の背景が混ざって明るく読める）
    return _clean(~dark, 40, 1.4 * mm) == 0, _clean(along(b < .27, .5 * mm), 8, mm)      # 毛の流れに沿って続く影だけを残す


def wedges(W, H, rng, grain):
    """毛の流れに沿う谷。先の細い三角を、根元から・毛先から互い違いに。grain：谷と谷の間隔 mm"""
    w, l = W * CELL, H * CELL; x, t = np.meshgrid((np.arange(W) + .5) * CELL, (np.arange(H) + .5) / H); m = np.zeros((H, W), bool); n = max(1, int(round(w / grain))); s = np.cumsum(rng.uniform(.6, 1.4, n + 1)); at = s[:-1] / s[-1] * w
    for i, c in enumerate(at):
        up = rng.random() < .62; a = rng.uniform(.22, .58) if up else rng.uniform(.55, .95); g = np.clip((t - a) / (1 - a), 0, 1) if up else np.clip((a - t) / a, 0, 1); half = grain * rng.uniform(.20, .38) * g ** (1.15 if up else 1.6); bow = grain * rng.uniform(-.5, .5) * np.sin(np.pi * t) ; m |= (np.abs(x - c - bow) < half) & (g > 0)
    return m, np.zeros_like(m)


def comb(D, to, W, H, rng):
    """結び目 to（向き）へ集まる谷。D：束の点の向き (行, 列, 3)。谷の並びは結び目のまわりの角度で決めるので、隣の束へそのまま続く"""
    import cv2
    if len(to) > 3 and to[3]: D = D * [1, 0, 1] + np.abs(D) * [0, 1, 0]; to = to * np.array([1, np.sign(to[1]) or 1, 1, 1])      # 左右対称
    k = to[:3] / np.linalg.norm(to[:3]); a = np.cross(k, [0, 0, 1.] if abs(k[2]) < .9 else [1., 0, 0]); a /= np.linalg.norm(a); b = np.cross(k, a); big = lambda M: cv2.resize(M.astype(np.float32), (W, H), interpolation=cv2.INTER_LINEAR); r = np.arccos(np.clip(D @ k, -1, 1)); x, y = big(D @ a), big(D @ b); f, r = np.arctan2(y, x), big(r); m = np.zeros((H, W), bool); n = 34; end = np.clip((1.75 - r) / .5, 0, 1) * (np.clip((big(D[..., 1]) - .06) / .22, 0, 1) if len(to) > 3 and to[3] and k[1] > .25 else 1.)      # 額の側と、左右の結び目の境では、細くして消す
    for i in range(n):
        c = 2 * np.pi * (i + rng.uniform(-.38, .38)) / n; far = rng.random() < .55; e = rng.uniform(.5, 1.25) if far else rng.uniform(.3, .75); g = np.clip(1 - r / e, 0, 1) if far else np.clip((r - e) / 1.1, 0, 1); half = end * rng.uniform(1.8, 3.8) * g ** .9 * (1. if far else 1.4); d = np.abs((f - c - .10 * np.sin(2.2 * r + i) + np.pi) % (2 * np.pi) - np.pi) * 95 * np.sin(np.clip(r, .05, 2.6)); m |= (d < half) & (r > .10)
    return m, np.zeros_like(m)


def fin(W, H, rng, side, top=.34):
    """はね毛の谷：片側に広い影ひとつと、流れに沿う細い線が1〜2本。side：影の側（負・正）、top：影が始まる所（束の長さの割合）"""
    x, t = np.meshgrid((np.arange(W) + .5) / W, (np.arange(H) + .5) / H); x = x if side > 0 else 1 - x; s = np.clip((t - top) / (.64 * (1 - top)), 0, 1); s = s * s * (3 - 2 * s); m = x > 1 - (.40 + rng.uniform(-.06, .06)) * s; line = np.zeros_like(m)
    for c, a, e in ((rng.uniform(.26, .38), rng.uniform(.30, .42), rng.uniform(.82, .95)), (rng.uniform(.48, .56), rng.uniform(.10, .2), rng.uniform(.45, .6))): g = np.clip((t - a) / (e - a), 0, 1); line |= np.abs(x - c - .06 * np.sin(3 * t)) * W * CELL < .75 * np.sin(np.pi * g) ** .8
    return m, line


def field(pic, wide, long, deep, rng, grain=0., mask=None):
    """→ 高さ mm (縦, 横)、谷の深さ 0〜1（塗りに使う）"""
    import cv2
    W, H = int(np.clip(wide / CELL, 12, 420)), int(np.clip(long / CELL, 30, 1500)); m, line = mask(W, H) if mask else wedges(W, H, rng, grain) if grain or pic is None else art(pic, W, H)
    def near(a):      # 同じ高さの中で、a が立つ所までの距離 mm。縦の段を作らないよう、横だけで測る
        i = np.arange(W)[None]; l = np.maximum.accumulate(np.where(a, i, -10 ** 6), 1); r = np.minimum.accumulate(np.where(a, i, 10 ** 6)[:, ::-1], 1)[:, ::-1]; return np.minimum(i - l, r - i) * CELL
    dome = lambda d, r: np.sqrt(np.clip(1 - (1 - np.clip(d / r, 0, 1)) ** 2, 0, 1)); h = np.where(m, -.45 * dome(near(~m), FLOOR), .75 * dome(near(m), min(ROUND, .33 * wide))); h = h - h.mean(1, keepdims=True) - .55 * gaussian_filter(line.astype(float), .9 / CELL)      # 高さごとの平均は動かさない（束の外形が波打たないように）
    return deep * gaussian_filter(h, (float(np.clip(.045 * long, 6, 11)) / CELL, .9 / CELL), mode="nearest"), gaussian_filter(np.maximum(m * 1., line * 1.6), (.8 / CELL, .25 / CELL), mode="nearest")


def at(M, T, U):
    """図 M を、束の中の場所 (T 根元〜毛先, U 横) で読む"""
    H, W = M.shape; return map_coordinates(M, [np.asarray(T) * H - .5, np.asarray(U) * W - .5], order=1, mode="nearest")


def paint(p, q, W, H, sh=None):
    """彫った束の塗り。地の色と、谷の底の色と、つやだけ。大きな明暗は、描くときの光に任せる"""
    import cv2
    from .paint import PADX, PX, PY, ramped, rgb, tone
    T, U = np.meshgrid((np.arange(H) + .5) / H, np.clip((np.arange(W) + .5 - PADX) / max(W - 2 * PADX, 1), 0, 1), indexing="ij"); d = at(p.pit, T, U); b = .80 - p.bake * np.clip((np.minimum(d, 1) - .5) / .12 + .5, 0, 1) - .30 * np.clip((d - 1.25) / .2, 0, 1)
    if p.pic: g = tone(p.pic, T, U); b = b + .19 * np.clip((gaussian_filter(g, (1.2 * PY, .2 * PX)) - .895) / .05 + .5, 0, 1) * (d < .4)
    b[:, :PADX - 1] = b[:, W - PADX + 1:] = .44      # 裏側は、影の色
    k = np.clip((T - .04) / .14, 0, 1); b = .8 + (b - .8) * k * k * (3 - 2 * k) * (1 - getattr(p, "calm", 0.))
    if sh is not None: b = b - .10 * q["shadow"] * cv2.resize(sh.astype(np.float32), (W, H), interpolation=cv2.INTER_LINEAR)
    b = np.clip(b * (1 - .42 * getattr(p, "shade", 0.)), 0, 1); R = q["ramp"]
    if getattr(p, "dye", None): from .styles import recolor; return ramped(b, p.dye, lambda c: recolor(R, c))
    c = np.array([rgb(x) for x in R]); s = np.linspace(0, 1, len(c)); return np.stack([np.interp(b, s, c[:, i]) for i in range(3)], -1)


def lit(p, n, out, soft, gain):
    """光を受ける向き。束の大きな面は頭の丸みへ寄せて影の境をまとめ、彫った山と谷の傾きは gain 倍に強める（セル画の影は、急な所だけに出るため）"""
    r, c = p.grid; m = r * c; g = n.reshape(2, r, c, 3); step = p.span[1] / r, p.span[0] / c; base = np.stack([gaussian_filter(a, (16 / step[0], 9 / step[1], 0), mode="nearest") for a in g]).reshape(-1, 3); N = (1 - soft) * base + soft * out + gain * (n - base); N[m:] = n[m:]; return N / np.maximum(np.linalg.norm(N, axis=1, keepdims=True), 1e-9)
