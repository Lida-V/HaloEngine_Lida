# Copyright (c) 2026 Lida
"""髪の画像：毛の流れの線・濃淡・つやの帯を、房ごとの区画に描いて1枚にまとめる。

hair.json の "paint"（無ければ、色だけで塗る）
  {"base": "#ece4e2", "soft": "#d3c7cd", "line": "#8d8090", "shine": "#fdfbf8", "tip": "#e3dde4",
   "lines": 1, "deep": 5, "bands": [[54, 16], [-330, 40]]}
   tones を書くと、base・soft・tip の代わりに、暗い順の [色, 割合 %] で濃淡を塗る。設定画の髪の色を数えて、その割合をそのまま書ける
         [["#796b71", 3], ["#a79a9c", 6], ["#c7bcbd", 10], ["#e0d7d5", 27], ["#eee8e2", 32], ["#f9f6f0", 22]]
   scale 筆の跡の太さの倍率（大きいほど、幅の広いなめらかな塗り）。recess は、束の shade で沈める先の影の色
   style "tones"（既定。濃淡の割合を合わせる）・"form"（形から影と縁を測って塗る。form.py）
   ink 輪郭線の色。書かなければ、明るい髪に合う濃い灰色
   art 設定画から写した画像の場所（bake.py が書く）。写せた所はその色、ほかは tones の塗りになる
   base 地の色、soft 幅の広い淡い影、line 細い線、tip 毛先の色。lines 細い線の量の倍率、deep 面1枚あたりの、根元から先まで通る濃い線の数
   ramp 絵から写す束（leaf）の色。暗い線 → 影 → 地 → つや の順に、等間隔の濃さへ割り当てる色を4つ以上
   bands つやの帯。[高さ mm（頭の中心が 0）, 半分の幅 mm]。縁は毛の流れに沿ってぎざぎざになる。設定画に見える所だけに書く"""
import numpy as np
from scipy.interpolate import griddata
from scipy.ndimage import gaussian_filter, gaussian_filter1d
from scipy.special import ndtr
from ..strand.wire import dice
KEYS = dict(base="#ece4e2", soft="#d3c7cd", line="#8d8090", shine="#fdfbf8", tip="#e3dde4", lines=1., deep=5, bands=[], tones=None, art=None, scale=1., recess="#9c90a6", style="tones", shadow=1., strands=1., silk=1., crisp=0., ink=None, ramp=None)
PX, PY, SIZE, PAD = 4., 2.6, 2048, 4
PADX = 6                                                 # 絵から写す束（leaf）の区画の両わきに空ける、裏側用の暗い帯 px                    # 横・縦の画素/mm、画像の一辺、区画のまわりの余白


def rgb(h): return np.array([int(h[i:i + 2], 16) for i in (1, 3, 5)], float)


def check(p):
    if p is None: return None
    x = set(p) - set(KEYS)
    if x: raise ValueError(f"hair.json の paint に知らない項目があります：{'、'.join(sorted(x))}（{'、'.join(KEYS)}）")
    q = {**KEYS, **p}
    for k in ("base", "soft", "line", "shine", "tip", "recess"):
        try: rgb(q[k])
        except Exception: raise ValueError(f"paint.{k} は \"#rrggbb\" で書いてください（今は {q[k]!r}）") from None
    if q["tones"] is not None:
        try: ok = len(q["tones"]) > 1 and all(len(b) == 2 and b[1] > 0 and len(rgb(b[0])) == 3 for b in q["tones"])
        except Exception: ok = False
        if not ok: raise ValueError('paint.tones は、暗い順に ["#rrggbb", 割合 %] を2つ以上並べてください')
    if q["ramp"] is not None:
        try: ok = len(q["ramp"]) > 3 and all(len(rgb(c)) == 3 for c in q["ramp"])
        except Exception: ok = False
        if not ok: raise ValueError('paint.ramp は、暗い順の "#rrggbb" を4つ以上並べてください')
    if q["ink"] is not None:
        try: rgb(q["ink"])
        except Exception: raise ValueError(f'paint.ink は "#rrggbb" で書いてください（今は {q["ink"]!r}）') from None
    if q["style"] not in ("tones", "form"): raise ValueError('paint.style は "tones" か "form" です')
    if q["style"] == "form" and not q["tones"]: raise ValueError('paint.style "form" には tones が要ります')
    if any(np.shape(b) != (2,) or b[1] <= 0 for b in q["bands"]): raise ValueError("paint.bands は [高さ mm, 半分の幅 mm] を並べてください")
    return q


def size(p):
    """区画の大きさ px (横, 縦)"""
    w, l = p.span; return int(np.clip(w * PX, 24, SIZE - 2 * PAD)), int(np.clip(l * PY, 40, 1300))


def wrap(p):
    """1周する面は、つなぎ目の1列ぶんを区画の右端に空ける → 横の位置に掛ける割合"""
    if not p.closed: return 1.
    from .build import COLS
    n = p.segs * COLS; return n / (n + 1)


_TONE = {}


def tone(pic, T, U):
    """手本の絵の濃さ 0〜1（線 0・影 .5 前後・地 .8・つや 1）。pic は絵の場所、T・U は束の中の場所"""
    import cv2
    from .readart import DIR, Sheet
    k = pic["sheet"], pic["row"], pic["view"]
    if k not in _TONE:
        from PIL import Image
        Image.MAX_IMAGE_PIXELS = None; S = Sheet(*k[:2]); a = np.asarray(Image.open(DIR / f"{k[0]}_tone.png")); w = a.shape[1] // 4; i = dict(front=0, half=1, side=2, back=3)[k[2]]; _TONE[k] = a[k[1] * w:(k[1] + 1) * w, i * w:(i + 1) * w].astype(np.float32) / 255, S, w
    a, S, w = _TONE[k]; L, R = np.asarray(pic["L"], float), np.asarray(pic["R"], float); g = np.linspace(0, 1, len(L)); f = lambda M: np.stack([np.interp(T, g, M[:, i]) for i in range(2)], -1); q = f(L) * (1 - U)[..., None] + f(R) * U[..., None]; u = (S.chin - S.eye) * w; x = q[..., 0] * (-1 if k[2] == "back" else 1) * u + S.x0[k[2]] * w - .5; y = S.eye * w - q[..., 1] * u - .5; return cv2.remap(a, x.astype(np.float32), y.astype(np.float32), cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE).clip(0, 1)


def dyes(dye):
    """束の色 "#rrggbb" か [[根元 0〜毛先 1, "#rrggbb"], …] → (場所, 色) の並び"""
    if isinstance(dye, str): rgb(dye); return [(0., dye)]
    D = [(float(t), c) for t, c in dye]; [rgb(c) for _, c in D]
    if len(D) < 2 or any(b[0] <= a[0] for a, b in zip(D, D[1:])) or D[0][0] < 0 or D[-1][0] > 1: raise ValueError
    return D


def ramped(b, dye, ramp, lo=0.):
    """濃さ b (縦,横) → 色。dye の色ごとに ramp(色) の並びで塗り、根元から毛先へつなぐ"""
    D = dyes(dye); t = (np.arange(len(b)) + .5) / len(b); im = []
    for _, c in D: R = np.array([rgb(x) for x in ramp(c)]); s = np.linspace(lo, 1, len(R)); im.append(np.stack([np.interp(b, s, R[:, i]) for i in range(3)], -1))
    if len(D) == 1: return im[0]
    k = np.clip(np.interp(t, [x for x, _ in D], np.arange(len(D))), 0, len(D) - 1 - 1e-6); j = k.astype(int); g = (k - j)[:, None, None]; A = np.stack(im); r = np.arange(len(b)); return A[j, r] * (1 - g) + A[j + 1, r] * g


LEVEL = np.array([.05, .43, .80, .99]); CUT = (.27, .62, .895)      # 線・影・地・つや と、その境


def snap(b, soft=.22):
    """にじんだ濃さ → セル画のような、はっきりした塗り分け。境は画素の細かさで引き直すので、小さく描かれた絵を大きく写しても、ぎざぎざにならない。soft は元の濃淡を残す割合"""
    g = np.hypot(*np.gradient(b)) + 1e-4; o = np.full(b.shape, LEVEL[0])
    for c, lo, hi in zip(CUT, LEVEL, LEVEL[1:]): o = o + (hi - lo) * np.clip((b - c) / np.maximum(1.1 * g, .012) + .5, 0, 1)
    return o * (1 - soft) + b * soft


def claw(p, q, seed, W, H):
    """平らな塗りの束：地の色に、片側のくっきりした影と、先の細い線を2〜3本。輪郭は描画の線に任せる"""
    if p.kind == "sheet": return np.broadcast_to([np.interp(.79, np.linspace(0, 1, len(q["ramp"])), v) for v in np.array([rgb(x) for x in q["ramp"]]).T], (H, W, 3)).astype(float).copy()      # 下地
    rng = dice(seed, p.of + "/爪"); x, t = np.meshgrid((np.arange(W) + .5) / W, (np.arange(H) + .5) / H); s = 1 if rng.random() < .5 else -1; x = x if s > 0 else 1 - x; w = p.span[0]; b = np.full((H, W), .80); cut = .58 - .12 * t + .5 * np.clip((.55 - t) / .4, 0, 1) + .02 * np.sin(5 * t + rng.uniform(0, 6)); b -= .27 * np.clip((x - cut) * w * PX * .7 + .5, 0, 1)
    for c in rng.uniform(.2, .8, 3): a, e = rng.uniform(.15, .4), rng.uniform(.75, 1.); g = np.clip((t - a) / (e - a), 0, 1); half = .55 * np.sin(np.pi * g) ** .7; b = b - .42 * np.clip((half - np.abs(x - c - .05 * np.sin(3 * g)) * w) * PX + .5, 0, 1) * (half > .06)
    R = q["ramp"]; c = np.array([rgb(v) for v in R]); s = np.linspace(0, 1, len(c)); b = np.clip(b * (1 - .42 * getattr(p, "shade", 0.)), 0, 1)
    if getattr(p, "dye", None): from .styles import recolor; return ramped(b, p.dye, lambda v: recolor(R, v))
    return np.stack([np.interp(b, s, c[:, i]) for i in range(3)], -1)


def leaf(p, q, W, H, sh=None):
    """絵から写す束の区画"""
    import cv2
    T, U = np.meshgrid((np.arange(H) + .5) / H, np.clip((np.arange(W) + .5 - PADX) / max(W - 2 * PADX, 1), 0, 1), indexing="ij"); b = tone(p.pic, T, U); b = gaussian_filter(b, (1.7 * PY, .16 * PX), mode="nearest"); z_ = gaussian_filter(b, (7 * PY, .9 * PX), mode="nearest"); f_ = gaussian_filter(np.abs(b - z_), (5 * PY, .7 * PX), mode="nearest"); f_ = np.clip((f_ - .018) / .03, 0, 1); b = snap(b * f_ + z_ * (1 - f_));      # なだらかに暗くなる毛先で、境がざらつかないように
    b = b if getattr(p, "join", False) else np.concatenate([np.full((H, PADX - 1), .44), b[:, PADX - 1:W - PADX + 1], np.full((H, PADX - 1), .44)], 1); k = np.clip((T - .04) / .14, 0, 1); b = .8 + (b - .8) * k * k * (3 - 2 * k) * (1 - getattr(p, "calm", 0.))      # 集まる根元は、線も影も描かない
    if sh is not None: b = b - .10 * q["shadow"] * cv2.resize(sh.astype(np.float32), (W, H), interpolation=cv2.INTER_LINEAR)
    b = np.clip(b * (1 - .42 * getattr(p, "shade", 0.)), 0, 1); R = q["ramp"]
    if getattr(p, "dye", None): from .styles import recolor; return ramped(b, p.dye, lambda c: recolor(R, c))
    c = np.array([rgb(x) for x in R]); s = np.linspace(0, 1, len(c)); return np.stack([np.interp(b, s, c[:, i]) for i in range(3)], -1)


from .carve import paint as carved      # noqa: E402


def _art(q):
    if not q.get("art"): return {}
    from .bake import load
    return load(q["art"])


def gloss(p, q, rng, C, W, H):
    """つやの帯 (縦, 横) 0〜1。縁は、毛の流れの細かい山でぎざぎざにする"""
    import cv2
    out = np.zeros((H, W)); g = np.random.default_rng(0).choice(len(p.V), min(len(p.V), 1500), replace=False); gy, gx = np.meshgrid(np.linspace(0, 1, 40), np.linspace(0, 1, 40), indexing="ij"); Z = griddata(np.c_[p.u[g], p.t[g]], p.V[g, 2], (gx, gy), "nearest"); Z = (cv2.resize(gaussian_filter(Z, 1.5).astype(np.float32), (W, H), interpolation=cv2.INTER_LINEAR) - C[2]) * 1000
    one = lambda mm: (lambda v: v / (np.abs(v).max() + 1e-9))(gaussian_filter1d(rng.uniform(-1, 1, W), mm * PX)); j, k = .6 * one(.9) + .4 * one(3.), .6 * one(.7) + .4 * one(3.); on = np.clip(gaussian_filter1d(rng.uniform(-1, 1, W), 5 * PX) * 14 + .75, 0, 1)
    for z, h in q["bands"]: up, lo = h * (.6 + .7 * j), h * (.6 + .9 * k); d = Z - z; out = np.maximum(out, np.clip(np.minimum((up - d) / (.3 * h), (d + lo) / (.18 * h)), 0, 1) * on)
    return out


def shades(p, q, rng, C, W, H, X, T):
    """濃淡を1枚の明るさの図として作り、決めた色の割合になるように色へ直す"""
    w, l = p.span; edge = np.minimum(X, w - X)
    f = np.zeros((H, W)); y = T * l; tall = np.clip(l / 260, .6, 3.); big = float(q["scale"]); many = int(np.clip(w * l / 210 / tall / big, 6, 500))      # 先の細い、やわらかい筆の跡を重ねる。幅 1.5〜6 mm、長さ 25〜110 mm
    for _ in range(many):
        c, r, x0, a = rng.uniform(-.1, 1.1) * l, rng.uniform(14, 60) * tall, rng.uniform(-2, w + 2), rng.choice([-.7 if p.kind == "sheet" else -.5, 1.]) * rng.uniform(.35, 1.); b = np.clip((c - r - y[0]) / l * H, 0, H).astype(int), np.clip((c + r) / l * H, 0, H).astype(int)
        if b[1] - b[0] < 2: continue
        e = (y[b[0]:b[1]] - c) / r; k = np.clip(1 - e * e, 0, 1); s = big * (.6 + rng.uniform(.6, 2.2) * k ** .8)[:, None]; mid = x0 + rng.normal() * 1.2 * e + rng.normal() * .8 * e * e; x1, x2 = int(np.clip((mid.min() - 7 * big) * PX, 0, W)), int(np.clip((mid.max() + 7 * big) * PX, 0, W)); f[b[0]:b[1], x1:x2] += a * (k ** .6)[:, None] * np.exp(-((X[None, x1:x2] - mid[:, None]) / s) ** 2) if x2 > x1 else 0
    f = gaussian_filter(f.astype(np.float32), (1.1 * PY, .33 * PX)).astype(float); f = f / max(f.std(), 1e-9) * .95; f = f - .85 * f.mean() * (p.kind != "sheet")      # 小さい束が、乱数の当たりで1枚だけ白くならないように
    if p.kind == "sheet":
        cut = np.linspace(0, 1, p.segs + 1); m = w / p.segs; order = rng.permutation(cut[:-1] if p.closed else cut[1:-1]); near = np.abs(X[:, None] - cut * w).min(1); f = f - .55 * np.exp(-(near / (.13 * m)) ** 2)      # 房の境は、淡く沈める
        for u in order[: int(q["deep"])]: d = np.abs(X - u * w); d = np.minimum(d, w - d) if p.closed else d; f = f - rng.uniform(1., 2.) * np.exp(-(d / rng.uniform(1.5, 3.2)) ** 2) * np.clip(1.25 - np.abs(T - rng.uniform(.2, .9)) * 1.1, 0, 1)[:, None]
        if p.zone != "C1": f = f - 2.4 * np.exp(-(y / 34) ** 2)[:, None]      # 編み込みなどの下から出る所は、影に沈める
    else: s = rng.choice([-1, 1]); side = (X / w - .5) * 2 * s; f = f - 1.1 * np.exp(-(edge / max(.09 * w, .8)) ** 2) - .3 * side - ((1.3 * np.exp(-(T / .10) ** 2) + 1.1 * np.clip((T - .74) / .26, 0, 1) ** 1.6) if p.kind == "lock" else .1 + 1.9 * np.exp(-(T / .2) ** 2) + 1.9 * np.clip((T - .6) / .35, 0, 1))[:, None]      # 編み込みは、下へもぐる両端を暗く
    if getattr(p, "folds", None) is not None:      # 形に刻んだ溝の底は、細い影
        F = np.stack([np.interp(T, np.linspace(0, 1, len(p.folds)), c) for c in p.folds.T], 1) * w; f = f - 1. * np.exp(-(np.abs(X[None, :, None] - F[:, None]).min(2) / 1.1) ** 2) * np.interp(T, [0, .1, .85, 1], [.3, 1, .8, .2])[:, None]
    if p.kind == "braid": f = f * .7 - 3.8 * np.exp(-(edge / (.21 * w)) ** 3) - 1.5 * np.exp(-(T / .27)[:, None] ** 3) - 2. * np.exp(-((1 - T) / .22)[:, None] ** 4) + 1.      # 編み込みの房：重なる縁と、もぐる根元が暗い
    if p.kind == "braid" and p.id.removesuffix(" 鏡").endswith("/0"): f = f - 2.2      # 編み込みの芯は、すき間の影
    if q["bands"]: f = f + 2.4 * gloss(p, q, rng, C, W, H)
    c, k = zip(*q["tones"]); k = np.cumsum(np.r_[0, k]) / sum(k); mid = (k[1:] + k[:-1]) / 2; v = ndtr((f + .25) / 1.6); soft = np.clip(v, 0, 1); a = np.stack([np.interp(soft, np.r_[0, mid, 1], np.r_[A[0], A, A[-1]]) for A in np.array([rgb(x) for x in c]).T], -1)
    # 細い線：暗い色で、両端が細る
    L = np.zeros((H, W)); dark = rgb(q["line"])
    for _ in range(int(w / (5. if p.kind == "braid" else 6) * q["lines"])): t0 = rng.uniform(-.05, .75); t1 = min(t0 + rng.uniform(.18, .6), 1.02); e = np.clip((T - t0) / max(t1 - t0, 1e-6), 0, 1); half = rng.uniform(.2, .6) * np.sin(np.pi * e) ** .8 * ((T >= t0) & (T <= t1)); x = rng.uniform(0, w) + rng.normal() * 1.2 * np.sin(np.pi * e * .9); x1, x2 = int(np.clip((x.min() - 2) * PX, 0, W)), int(np.clip((x.max() + 2) * PX, 0, W)); r = np.flatnonzero(half > .05); r = slice(r[0], r[-1] + 1) if len(r) else slice(0, 0); L[r, x1:x2] = np.maximum(L[r, x1:x2], np.clip((half[r, None] - np.abs(X[None, x1:x2] - x[r, None])) * PX + .5, 0, 1) * rng.uniform(.2, .6))
    return np.clip(a + (dark - a) * L[..., None], 0, 255)


def draw(p, q, seed, C):
    a = _draw(p, q, seed, C); k = getattr(p, "shade", 0.)
    return a * (1 - k) + a * rgb(q["recess"]) / 235 * k if k else a


def _draw(p, q, seed, C):
    """1つの房の絵 (縦, 横, 3) 0〜255。横は房の端から端、縦は根元から毛先"""
    W, H = size(p); rng = dice(seed, (p.id.removesuffix(" 鏡") if p.kind == "braid" else p.of) + "/絵"); w, l = p.span; X = (np.arange(W) + .5) / W * w; T = (np.arange(H) + .5) / H; mix = lambda a, c, k: a + (c - a) * k[..., None]; a = np.broadcast_to(rgb(q["base"]), (H, W, 3)).copy()
    if q["tones"]:
        a = shades(p, q, rng, C, W, H, X, T); b = _art(q).get(p.id)
        if b is not None: import cv2; b = b if b.shape[:2] == (H, W) else cv2.resize(b, (W, H), interpolation=cv2.INTER_AREA); k = b[..., 3:].astype(float) / 255; a = a * (1 - k) + b[..., :3] * k
        return a
    # 幅の広い淡い影：横に細かく、縦に長いむら
    n = lambda sx, sy: (lambda z: z / max(np.abs(z).max(), 1e-9))(gaussian_filter(rng.normal(size=(H, W)), (sy * PY, sx * PX), mode="reflect")); s = np.clip(n(4., 60) * 1.3 - .15, 0, 1) * .55 + np.clip(n(1.6, 45) * 1.4 - .35, 0, 1) * .45; a = mix(a, rgb(q["soft"]), np.clip(s, 0, 1)); a = mix(a, rgb(q["tip"]), np.broadcast_to((np.clip((T - .6) / .4, 0, 1) ** 1.5 * .6)[:, None], (H, W)))
    # つや：帯の縁を、毛の流れの細かい山でぎざぎざにする
    if q["bands"]:
        g = np.random.default_rng(0).choice(len(p.V), min(len(p.V), 1500), replace=False); gy, gx = np.meshgrid(np.linspace(0, 1, 40), np.linspace(0, 1, 40), indexing="ij"); Z = griddata(np.c_[p.u[g], p.t[g]], p.V[g, 2], (gx, gy), "nearest"); import cv2; Z = (cv2.resize(gaussian_filter(Z, 1.5).astype(np.float32), (W, H), interpolation=cv2.INTER_LINEAR) - C[2]) * 1000
        j = gaussian_filter1d(rng.uniform(-1, 1, W), .9 * PX); j /= np.abs(j).max() + 1e-9; k = gaussian_filter1d(rng.uniform(-1, 1, W), .7 * PX); k /= np.abs(k).max() + 1e-9; on = np.clip(gaussian_filter1d(rng.uniform(-1, 1, W), 5 * PX) * 14 + .75, 0, 1)
        for z, h in q["bands"]: up, lo = h * (.55 + .75 * j), h * (.55 + .85 * k); d = Z - z; m = np.clip(np.minimum((up - d) / (.12 * h), (d + lo) / (.12 * h)), 0, 1) * on; a = mix(a, rgb(q["shine"]), m * .9)
    # 細い線：両端が細り、途中で始まって途中で消える
    def stroke(x0, t0, t1, wide, dark, sway):
        e = np.clip((T - t0) / max(t1 - t0, 1e-6), 0, 1); in_ = (T >= t0) & (T <= t1); half = wide * np.sin(np.pi * e) ** .7 * in_; x = x0 + sway * np.sin(np.pi * e * .9); d = np.abs(X[None] - x[:, None]); return np.clip((half[:, None] - d) * PX + .5, 0, 1) * dark * (half[:, None] > .05)
    L = np.zeros((H, W)); c = rgb(q["line"])
    for _ in range(int(w / 5.5 * q["lines"])): t0 = rng.choice([rng.uniform(0, .25), rng.uniform(.2, .75)]); L = np.maximum(L, stroke(rng.uniform(0, w), t0, min(t0 + rng.uniform(.18, .6), 1.02), rng.uniform(.25, .75), rng.uniform(.25, .7), rng.normal() * 1.5))
    if p.kind == "sheet":
        cut = np.linspace(0, 1, p.segs + 1)[:-1] if p.closed else np.linspace(0, 1, p.segs + 1)[1:-1]
        for u in rng.permutation(cut)[: int(q["deep"])]: L = np.maximum(L, stroke(u * w, -.05, 1.05, rng.uniform(.9, 1.5), .85, 0)); a = mix(a, rgb(q["soft"]), np.exp(-((X - u * w) / 5) ** 2)[None] * np.ones((H, 1)) * .8)
    a = mix(a, c, L); edge = np.minimum(X, w - X)
    if not p.closed: a = mix(a, rgb(q["soft"]), np.broadcast_to(np.clip(1 - edge / min(2.2, .2 * w), 0, 1) * .55, (H, W)))      # 端を少し沈める
    return np.clip(a, 0, 255)


def pack(L):
    """区画を棚に並べる → [(x, y)]、画像の高さ"""
    o = sorted(range(len(L)), key=lambda i: -L[i][1]); at = [None] * len(L); x = y = h = 0
    for i in o:
        w, k = L[i][0] + 2 * PAD, L[i][1] + 2 * PAD
        if x + w > SIZE: x, y, h = 0, y + h, 0
        at[i] = (x + PAD, y + PAD); x += w; h = max(h, k)
    return at, y + h


def _form_atlas(rows, grids, q, seed, C):
    from types import SimpleNamespace
    return _atlas([SimpleNamespace(pic=None, flat=0., **row) for row in rows], q, seed, C, {}, grids)


def atlas(pieces, q, seed, C, kept):
    """編集用。描いた区画を kept に残し、次の編集でも使う。"""
    return _atlas(pieces, q, seed, C, kept)


def scene_atlas(pieces, q, seed, C, kept):
    """体が変わっても、房と影の測定面が同じなら塗りを再利用。編集画面の kept とは分ける。"""
    from ..core import stages
    if q["style"] != "form" or q["ramp"] or q.get("art") or not stages.recording():
        return atlas(pieces, q, seed, C, kept)
    from .form import _grid
    # strip は房ごとの関数なので、実際に光線を出す位置・向きで照合する。鏡や子の面も影を落とす。
    grids = {p.id: _grid(p) for p in pieces if not p.share and not p.id.endswith(" 鏡")}
    fields = "id kind V T t u span segs closed of share shade dye dark plait pit bake".split()
    rows = [dict({k: getattr(p, k) for k in fields}, cast=getattr(p, "cast", 1.)) for p in pieces]
    return stages.product("髪の形から塗る絵", _form_atlas, (rows, grids, q, seed, C))


def _atlas(pieces, q, seed, C, kept, grids=None):
    """→ 画像 (高さ, 幅, 3) uint8、束ごとの点の UV。kept：前に描いた区画（束と形が同じなら描き直さない）"""
    own, share = {}, {}                                  # 子の束は、親の区画の同じ所を使う（親も子なら、その親へたどる）
    for p in pieces:
        n = p.id.removesuffix(" 鏡")
        if p.share: a, u, t = p.share; a, U, T = share.get(a, (a, (0., 1.), (0., 1.))); share[n] = a, tuple(U[0] + (U[1] - U[0]) * v for v in u), tuple(T[0] + (T[1] - T[0]) * v for v in t)
        else: own.setdefault(n, p)
    names = list(own); S = [size(own[n]) for n in names]; at, H = pack(S); H = max(256, int(np.ceil(H / 256) * 256)); im = np.full((H, SIZE, 3), rgb(q["base"]), float); key = str(sorted(q.items())) + str(seed) + str(id(_art(q)))
    F = {}
    if q["style"] == "form": from .form import _field, tile; F = _field(pieces, grids)
    ks = {n: (n, key, *(hash(np.round(x, 2).tobytes()) for x in F.get(n, ())), own[n].shade, own[n].bake if own[n].pit is not None else 0, str(getattr(own[n], "dye", None)), getattr(own[n], "cast", 1.), hash(own[n].V.tobytes()) if q["bands"] else s) for n, s in zip(names, S)}; new = [n for n in names if ks[n] not in kept]
    if new:      # 描き直す束だけを、並べて描く（束ごとに乱数の種が決まっているので、順番で絵は変わらない）
        from concurrent.futures import ThreadPoolExecutor
        [kept.pop(o) for o in [o for o in kept if o[0] in new]]
        with ThreadPoolExecutor(6) as E: kept.update(zip([ks[n] for n in new], list(E.map(lambda n: carved(own[n], q, *size(own[n]), F[n][0] if F else None) if own[n].pit is not None and q["ramp"] else leaf(own[n], q, *size(own[n]), F[n][0] if F else None) if own[n].pic and q["ramp"] else claw(own[n], q, seed, *size(own[n])) if own[n].flat and q["ramp"] else tile(own[n], q, seed, C, *F[n], *size(own[n])) if F else draw(own[n], q, seed, C), new))))
    for n, (w, h), (x, y) in zip(names, S, at):
        a = kept[ks[n]]; im[y - PAD:y + h + PAD, x - PAD:x + w + PAD] = np.pad(a, ((PAD, PAD), (PAD, PAD), (0, 0)), "edge")
    I = {n: i for i, n in enumerate(names)}; uv = []
    for p in pieces: n = p.id.removesuffix(" 鏡"); a, U, T = share.get(n, (n, (0., 1.), (0., 1.))); i = I[a]; (x, y), (w, h) = at[i], S[i]; uv.append(np.c_[(x + .5 + (U[0] + (U[1] - U[0]) * p.u * wrap(p)) * (w - 1)) / SIZE, (y + .5 + (T[0] + (T[1] - T[0]) * p.t) * (h - 1)) / H])
    return im.astype(np.uint8), uv
