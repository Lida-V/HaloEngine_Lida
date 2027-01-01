# Copyright (c) 2026 Lida
"""爪のデザイン。爪の板（nail.py）に貼る絵と、上に載せる石・真珠を作る。

  {"nails": {"shape": "oval", "art": "angel"}}                                        用意した組
  {"nails": {"art": {"親指": "feather", "人差し指": "french", "中指": "frost", "薬指": "vine", "小指": "pearl", "stone": "#3f8fd8"}}}    指ごとに選ぶ

指ごとの柄（PATTERNS）：plain 透ける桃色 / frost 先へ白く曇るぼかし＋細かいきらめき / french 先だけ白、境に銀の線 / vine 銀の蔓と青い石 / feather 羽根 / petal 花びら / flower 花と真珠
                     crystal 青い結晶のぼかし / pearl 根元の真珠 / star 十字の星
色（どれも省ける）：base 地の色・tip 先の色・metal 銀・stone 石・petal 花びら。gems（0 で立体を付けない）

絵は、爪の半幅を1とした座標で描く。x は親指の側が＋、y は根元0から先へ。左右の手は鏡になる。
絵の細かさは、爪1枚で横 256 画素（実物で約 0.02mm）。引きの絵では色とぼかしだけ、手もとの寄りで線と石が見えるように、線は細く、色の差は控えめにする。"""
import numpy as np

SETS = {
    "angel": {"親指": "feather", "人差し指": "french", "中指": "frost", "薬指": "vine", "小指": "pearl"},           # 銀の蔓・青い石・羽根。リダの衣装のとおり
    "bloom": {"親指": "flower", "人差し指": "petal", "中指": "pearl", "薬指": "flower", "小指": "petal", "base": "#f2bcc3", "tip": "#fff4f5", "petal": "#f39db4"},     # 髪の花。花は花びら1枚ずつの立体
    "crystal": {"親指": "crystal", "人差し指": "crystal", "中指": "star", "薬指": "vine", "小指": "crystal", "tip": "#a9d4f2"},      # 冠の青い石
}
PATTERNS = ("plain", "frost", "french", "vine", "feather", "petal", "flower", "crystal", "pearl", "star")
COLOR = {"base": "#f4d6d3", "tip": "#ffffff", "metal": "#d9dbe6", "stone": "#3f8fd8", "petal": "#f6c9d3"}
FINGERS = ("親指", "人差し指", "中指", "薬指", "小指")
CW, CH, SS = 256, 480, 2      # 爪1枚の絵の大きさ


def rgb(c): c = c.lstrip("#"); return np.array([int(c[i:i + 2], 16) for i in (0, 2, 4)], float) / 255


def resolve(art):
    """設定 → {指: 柄}, 色, 石の有無"""
    if isinstance(art, str):
        if art not in SETS: raise ValueError(f"nails.art は {'・'.join(SETS)} か、指ごとの柄です: {art}")
        art = dict(SETS[art])
    if not isinstance(art, dict): raise ValueError("nails.art は、組の名前か、指ごとの柄の表です")
    bad = set(art) - set(FINGERS) - set(COLOR) - {"gems", "set"}
    if bad: raise ValueError(f"nails.art: 知らない項目 {'、'.join(sorted(bad))}（指の名前・{'・'.join(COLOR)}・gems・set）")
    q = {**dict(resolve(art["set"])[3] if "set" in art else {f: "plain" for f in FINGERS}), **{k: v for k, v in art.items() if k != "set"}}
    for f in FINGERS:
        if q[f] not in PATTERNS: raise ValueError(f"nails.art.{f}: 知らない柄 {q[f]}（{'・'.join(PATTERNS)}）")
    import re
    for k in COLOR:
        if k in q and not re.fullmatch("#[0-9a-fA-F]{6}", str(q[k])): raise ValueError(f"nails.art.{k}: 色は #rrggbb で書きます")
    return {f: q[f] for f in FINGERS}, {k: rgb(q.get(k, v)) for k, v in COLOR.items()}, bool(q.get("gems", 1)), q


class Sheet:
    """爪1枚の絵。半幅を1とした座標 (x, y) で描く。tall は長さ÷半幅"""
    def __init__(s, tall): s.tall = tall; w, h = CW * SS, CH * SS; s.x, s.y = np.meshgrid((np.arange(w) + .5) / w * 2.2 - 1.1, (np.arange(h) + .5) / h * tall * 1.04 - .02 * tall); s.px = 2.2 / w; s.a = np.zeros((h, w, 3))
    def put(s, m, c, at=(slice(None), slice(None))): m = np.clip(m, 0, 1)[..., None]; s.a[at] = s.a[at] * (1 - m) + np.asarray(c, float) * m
    def box(s, P, r):
        """点の集まりのまわり r の範囲だけを切り出す（絵の全部を計算しない）"""
        P = np.asarray(P, float).reshape(-1, 2); (x0, y0), (x1, y1) = P.min(0) - r, P.max(0) + r; i = slice(*np.searchsorted(s.y[:, 0], (y0, y1))); j = slice(*np.searchsorted(s.x[0], (x0, x1))); return (i, j), s.x[i, j], s.y[i, j]
    def edge(s, d, soft=1.): return np.clip(.5 - d / (s.px * soft), 0, 1)      # d<0 が中
    def line(s, P, w):
        """折れ線までの距離から太さを引いた物。w は点ごとの半分の太さ"""
        P = np.asarray(P, float); w = np.broadcast_to(np.asarray(w, float), len(P)); best = np.full(s.x.shape, 9.); r = w.max() + .12
        for a, b, u, v in zip(P[:-1], P[1:], w[:-1], w[1:]):
            x0, x1, y0, y1 = min(a[0], b[0]) - r, max(a[0], b[0]) + r, min(a[1], b[1]) - r, max(a[1], b[1]) + r; i = slice(*np.searchsorted(s.y[:, 0], (y0, y1))); j = slice(*np.searchsorted(s.x[0], (x0, x1)))
            if i.start >= i.stop or j.start >= j.stop: continue
            X, Y = s.x[i, j], s.y[i, j]; d = b - a; t = np.clip(((X - a[0]) * d[0] + (Y - a[1]) * d[1]) / max(d @ d, 1e-12), 0, 1); best[i, j] = np.minimum(best[i, j], np.hypot(X - a[0] - t * d[0], Y - a[1] - t * d[1]) - (u + (v - u) * t))
        return best
    def silver(s, P, w, c):
        """銀の線：濃いふち・地・上の明るい筋"""
        P = np.asarray(P, float); w = np.broadcast_to(np.asarray(w, float), len(P)); at, X, Y = s.box(P, w.max() + .08); d = s.line(P, w)[at]; s.put(s.edge(d - .030), c * .50 + np.array([.02, .02, .06]), at); s.put(s.edge(d), c * .92, at); s.put(s.edge(s.line(P + [-.018, -.012], np.maximum(w * .38, .004))[at], 2) * (w.max() > .02), np.ones(3), at)
    def leaf(s, at, ang, L, W, c0, c1, rim=None, curl=0.):
        """花びら・葉・羽根の枝。at から ang（度、先の向きが90）へ長さ L"""
        a = np.radians(ang); w, X, Y = s.box([at, (at[0] + L * np.cos(a), at[1] + L * np.sin(a))], W + abs(curl) * L + .06)
        if not X.size: return
        X, Y = X - at[0], Y - at[1]; t = (X * np.cos(a) + Y * np.sin(a)) / L; v = -X * np.sin(a) + Y * np.cos(a) - curl * L * t * t; T = np.clip(t, 0, 1); hw = W * np.sin(np.pi * T ** .72) ** .8; d = np.where((t > 0) & (t < 1), np.abs(v) - hw, 1.)
        if rim is not None: s.put(s.edge(d - .022) * (t > -.02) * (t < 1.02), rim, w)
        s.put(s.edge(d), np.asarray(c0) * (1 - T[..., None]) + np.asarray(c1) * T[..., None], w)
    def dot(s, at, r, c): w, X, Y = s.box([at], r + .03); s.put(s.edge(np.hypot(X - at[0], Y - at[1]) - r), c, w)
    def spark(s, at, r, c, k=1.): w, X, Y = s.box([at], r * 1.3); s.put(k * np.clip(1.15 - (np.sqrt(np.abs(X - at[0]) / r) + np.sqrt(np.abs(Y - at[1]) / r)) ** 2, 0, 1) * 3, c, w)
    def down(s): h, w = s.a.shape[:2]; return s.a.reshape(h // SS, SS, w // SS, SS, 3).mean((1, 3))


def ramp(x, a, b): t = np.clip((x - a) / (b - a), 0, 1); return t * t * (3 - 2 * t)


def spline(P, n=60):
    from scipy.interpolate import CubicSpline
    P = np.asarray(P, float); t = np.r_[0, np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))]; return CubicSpline(t, P)(np.linspace(0, t[-1], n))


def curl(at, r, a0, turns, grow=.32, n=46): t = np.linspace(0, 1, n); a = np.radians(a0) + t * turns * 2 * np.pi; q = r * (1 - t) + r * grow * t; return np.stack([at[0] + q * np.cos(a), at[1] + q * np.sin(a)], 1)


def draw(kind, tall, c, seed=0):
    """柄を1枚描く。戻り値 (絵 sRGB, 載せる物 [(種類, x, y, 大きさ x, 大きさ y)])"""
    s = Sheet(tall); base, tip, metal, stone, pink = (c[k] for k in ("base", "tip", "metal", "stone", "petal")); e = tall; rng = np.random.default_rng(seed); G = []; y = s.y / e; s.a[:] = base; milk = base * .35 + .65; s.put(.42 * ramp(y, .30, .02), base * .90 + np.array([.09, .06, .07]))      # 根元はわずかに明るい
    def fade(a, b, col, k=1.): s.put(k * ramp(y + .035 * s.x ** 2, a, b), col)
    def glitter(n, a, b, k=.9):
        for _ in range(n): yy = a + (b - a) * rng.beta(2.2, 1.4); s.spark((rng.uniform(-.8, .8), yy * e), rng.uniform(.035, .085), np.ones(3), k)
    if kind == "plain": fade(.55, 1.05, tip, .55)
    elif kind == "frost": fade(.18, .92, tip, .95); s.put(.30 * ramp(y, .62, 1.) , c["stone"] * .30 + .70); glitter(16, .42, .96)
    elif kind == "french":
        k = lambda x: e * (.735 - .10 * x ** 2 * 1.0); fade(.0, .7, milk, .5); s.put(s.edge(k(s.x) - s.y, 2) * .97, tip); s.put(.22 * ramp(y, .80, 1.), c["stone"] * .3 + .7); x = np.linspace(-1.1, 1.1, 40); s.silver(np.stack([x, k(x)], 1), .030, metal); G.append(("pearl", 0., .735 * e, .15, .15))
    elif kind == "pearl": fade(.25, .95, tip, .9); G += [("pearl", x, (.135 + .035 * (x / .42) ** 2 * -1) * e + .02, r, r) for x, r in ((-.42, .10), (0., .15), (.42, .10))]; glitter(8, .5, .95, .7)
    elif kind == "vine":
        fade(-.1, .6, milk, .85); fade(.45, 1., tip, .9); s.put(.20 * ramp(y, .70, 1.), c["stone"] * .3 + .7); cy = .46 * e
        for g in (1, -1):
            f = np.array([g, 1.]); w = lambda n: .038 * np.sin(np.pi * np.linspace(.14, 1, n) ** .6) + .012
            for L_ in (spline([(.06, cy + .62), (.34, cy + .92), (.66, cy + .70), (.60, cy + .36), (.36, cy + .42), (.42, cy + .60)]), spline([(.05, cy - .60), (.30, cy - .98), (.66, cy - .92), (.72, cy - .56), (.46, cy - .48), (.44, cy - .68)]), spline([(.30, cy + .05), (.56, cy + .02), (.78, cy - .14), (.88, cy - .34)], 30)): s.silver(L_ * f, w(len(L_)), metal)
            s.leaf((.50 * g, cy + .86), 90 - 38 * g, .40, .085, metal * .86, np.ones(3), metal * .5); s.leaf((.52 * g, cy - .96), -90 + 34 * g, .36, .08, metal * .86, np.ones(3), metal * .5)
        G += [("gem", 0., cy, .27, .50), ("pearl", 0., cy + .84, .075, .075), ("pearl", 0., cy - .84, .075, .075)]
    elif kind == "feather":
        fade(.05, .95, tip, .62); s.put(.30 * ramp(y, .55, 1.), c["stone"] * .28 + .72); stem = spline([(-.52, .13 * e), (-.22, .34 * e), (.10, .58 * e), (.52, .87 * e)], 50); d = np.gradient(stem, axis=0); ang = np.degrees(np.arctan2(d[:, 1], d[:, 0])); shade = c["stone"] * .25 + metal * .62
        for g in (1, -1):
            for i in range(6, 47, 3): u = i / 49; L_ = (.60 if g > 0 else .50) * np.sin(np.pi * (.16 + .80 * u)) ** .8 * (1.12 - .45 * u); s.leaf(stem[i], ang[i] + g * (52 - 26 * u), L_, .085, metal * .5 + .5, np.ones(3), shade, -.10 * g)
        s.silver(stem, np.linspace(.034, .010, 50), metal); G.append(("gem", -.50, .135 * e, .13, .23)); glitter(6, .55, .95, .8)
    elif kind in ("petal", "flower"):
        fade(.02, .80, base * .45 + tip * .55, .8); fade(.45, 1.02, tip, .9); edge = pink * .80 + np.array([.04, .0, .03]); pale = pink * .22 + .78
        fall = lambda *L: [s.leaf((x, y_ * e), a, L_, .27 * L_ / .62, pink * .62 + .38, pale, edge) for x, y_, a, L_ in L]
        if kind == "flower": fall((-.50, .66, 62, .46), (.40, .72, 112, .38), (-.10, .84, 80, .28)); G += [("flower", .02, .36 * e, .86, .86), ("pearl", .52, .575 * e, .06, .06), ("pearl", -.60, .56 * e, .045, .045)]
        else: fall((-.52, .15, 58, .66), (.34, .36, 122, .60), (-.42, .55, 50, .52), (.18, .73, 104, .40)); G += [("pearl", x, y_ * e, r, r) for x, y_, r in ((.46, .20, .075), (-.10, .44, .06), (.40, .62, .05))]
        glitter(9, .45, .95, .9)
    elif kind == "crystal":
        fade(.05, .85, tip, .95); fade(.55, 1.05, stone * .75 + .25, .75)
        for a, b, d_ in ((-.55, .62, .30), (.10, .46, .42), (.62, .66, .26)):      # 先から伸びる結晶の面
            P = np.array([(a - .26, e * 1.02), (a - .20, e * (b + .12)), (a, e * b), (a + .20, e * (b + .12)), (a + .26, e * 1.02)]); X = s.x; k = np.interp(X, P[:, 0], P[:, 1], left=9, right=9); m = s.edge(k - s.y); s.put(m * .42, np.where((X < a)[..., None], np.ones(3), stone * .55 + .35)); s.put(s.edge(s.line(P[1:4], .010)) * .9, np.ones(3)); s.put(s.edge(s.line([P[2], (a, e * 1.02)], .008)) * .7, np.ones(3))
        glitter(12, .25, .8, .9)
    elif kind == "star":
        fade(.1, .95, tip, .9); s.put(.45 * ramp(y, .60, 1.05), stone * .7 + .3); G.append(("gem", 0., .36 * e, .17, .30)); [s.spark(p, r, metal * .75, 1.) or s.spark(p, r * .8, np.ones(3)) for p, r in (((0., .36 * e), .95), ((.52, .66 * e), .34), ((-.50, .72 * e), .26))]; glitter(10, .45, .95, .8)
    return np.clip(s.down(), 0, 1), G


def atlas(art, tall):
    """10枚を1枚の絵へ（横に5本の指、縦に左・右）。tall は {指: 長さ÷半幅}。戻り値 (絵 uint8, {指: 載せる物})"""
    pick, c, gems, _ = resolve(art); row, G = [], {}
    for i, f in enumerate(FINGERS): a, g = draw(pick[f], tall[f], c, 11 + i); row.append(a); G[f] = g if gems else []
    a = np.concatenate(row, 1); return (np.concatenate([a, a]) * 255 + .5).astype(np.uint8), G, c


def where(f, side, x, y, tall):
    """爪の座標 → 絵の uv（v は上が0）"""
    i, j = FINGERS.index(f), "LR".index(side); return np.stack([(i + (np.asarray(x) + 1.1) / 2.2) / 5, (j + (np.asarray(y) / tall + .02) / 1.04) / 2], -1)


def _out(V, T, C, M):
    """面を外向きにそろえる"""
    V, T = np.array(V), np.array(T); n = np.cross(V[T[:, 1]] - V[T[:, 0]], V[T[:, 2]] - V[T[:, 0]]); f = (n * (V[T].mean(1) - [0, 0, .02])).sum(1) < 0; T[f] = T[f][:, ::-1]; return V, T, np.array(C), np.array(M)


def gem(kind, rx, ry, c):
    """石と真珠の立体（底は0の高さ、半幅を1とした大きさ）。戻り値 (点, 三角, 点の色 線形, 材質の番号 0 銀・1 石・2 花びら)"""
    lin = lambda v: np.where(np.asarray(v) <= .04045, np.asarray(v) / 12.92, ((np.asarray(v) + .055) / 1.055) ** 2.4); V, T, C, M = [], [], [], []
    def tri(P, col, m): k = len(V); V.extend(P); T.append((k, k + 1, k + 2)); C.extend([lin(np.clip(col, 0, 1))] * 3); M.append(m)
    light = np.array([-.45, .62, .64])
    if kind == "flower":        # 5枚の花びら（1枚ずつ、なめらかな面）。中央が低く、先が少し反る。まん中に金色がかった粒
        lo, hi = c["petal"], c["petal"] * .10 + .90; nt, nw = 9, 7; tt, ww = np.linspace(0, 1, nt), np.linspace(-1, 1, nw); I = np.arange(nt * nw).reshape(nt, nw); q = np.stack([I[:-1, :-1], I[:-1, 1:], I[1:, 1:], I[1:, :-1]], -1).reshape(-1, 4); F = q[:, [0, 1, 2, 0, 2, 3]].reshape(-1, 3)
        for k in range(5):
            a = np.radians(90 + 72 * k); d, l = np.array([np.cos(a), np.sin(a)]), np.array([-np.sin(a), np.cos(a)]); t, w = np.meshgrid(tt, ww, indexing="ij"); hw = .37 * np.sin(np.pi * (.05 + .80 * t ** .85)) ** .85; far = .10 + .90 * t - .13 * t ** 3 * np.abs(w) ** 2.2 - .035 * t ** 6 * (1 - np.abs(w)) ** 2; xy = (d * far[..., None] + l * (hw * w)[..., None]) * [rx, ry]
            z = rx * (.05 + .10 * np.sin(np.pi * np.minimum(t * .9, 1)) * (1 - .5 * w * w) + .04 * t * np.abs(w)) + .014 * (k % 2) * rx; u = np.clip(t * 1.10 - .05, 0, 1)[..., None]; col = (lo * (1 - u) + hi * u) * (1 - .16 * (np.exp(-(w / .10) ** 2) * (1 - t))[..., None]); rim = np.maximum(np.abs(w) ** 14, t ** 22)[..., None]; col = col * (1 - .75 * rim) + (lo * .80) * .75 * rim
            k0 = len(V); V.extend(np.concatenate([xy, z[..., None]], 2).reshape(-1, 3)); C.extend(lin(np.clip(col, 0, 1)).reshape(-1, 3)); T.extend((F + k0).tolist()); M.extend([2] * len(F))
        for x, y, r in [(0, 0, .085)] + [(.15 * np.cos(t), .15 * np.sin(t), .05) for t in np.radians(54 + 72 * np.arange(5))]:
            v, f, k, m = gem("pearl", r * rx, r * ry, c); v = v + [x * rx, y * ry, .15 * rx]; k0 = len(V); V.extend(v); T.extend((f + k0).tolist()); C.extend(k * [1., .84, .66]); M.extend(m)
        V, T = np.array(V), np.array(T); n = np.cross(V[T[:, 1]] - V[T[:, 0]], V[T[:, 2]] - V[T[:, 0]]); f = n[:, 2] < 0; T[f] = T[f][:, ::-1]; return V, T, np.array(C), np.array(M)
    if kind == "pearl":
        n = 12; R = [(1., 0.), (.92, .38), (.62, .72), (0., .90)]; a = np.arange(n) * 2 * np.pi / n; P = lambda i, k: np.array([rx * R[i][0] * np.cos(a[k % n]), ry * R[i][0] * np.sin(a[k % n]), min(rx, ry) * R[i][1]]); col = lambda q: (lambda w: np.array([.80, .79, .86]) * (1 - w) + np.array([1., .995, .985]) * w)(np.clip(.52 + .62 * float((q / np.maximum(np.linalg.norm(q), 1e-9)) @ light), 0, 1))
        for i in range(3):
            for k in range(n):
                A, B, D, E = P(i, k), P(i, k + 1), P(i + 1, k + 1), P(i + 1, k); q = (A + B + D + E) / 4; tri((A, B, D), col(q), 1)
                if i < 2: tri((A, D, E), col(q), 1)
        return _out(V, T, C, M)
    out = np.array([(0, 1), (-.62, .30), (-1, 0), (-.62, -.30), (0, -1), (.62, -.30), (1, 0), (.62, .30)])[::-1] * 1.; out[[i for i in range(8) if i % 2]] *= 1.06; z = .55 * rx; ring = lambda k, h: np.c_[out * [rx * k, ry * k], np.full(8, h)]; o0, o1, i1, i2 = ring(1.30, 0.), ring(1.22, z * .62), ring(1.0, z * .70), ring(.56, z * 1.35)
    for k in range(8):       # 銀の枠：わき・上。石：斜めの面・平らな面
        n = (k + 1) % 8; m = (out[k] + out[n]) / 2; b = float(np.clip(.5 + .55 * (m / np.linalg.norm(m)) @ light[:2], 0, 1)); S_ = c["metal"] * (.52 + .55 * b)
        for A, B, D, E, col, mt in ((o0[k], o0[n], o1[n], o1[k], c["metal"] * (.42 + .3 * b), 0), (o1[k], o1[n], i1[n], i1[k], S_, 0), (i1[k], i1[n], i2[n], i2[k], c["stone"] * (.45 + .55 * b) * (1 - .55 * b ** 3) + .62 * b ** 3, 1)): tri((A, B, D), col, mt); tri((A, D, E), col, mt)
        up = float(m[1] > 0); tri((i2[k], i2[n], np.array([0, 0, z * 1.42])), c["stone"] * (.70 + .25 * b) * (1 - .5 * up) + np.array([.80, .93, 1.]) * .5 * up, 1)
    return _out(V, T, C, M)


def dress(o, plates, art):
    """爪の部品 o（nail.py が作った Body_Nails）に絵を貼り、石と真珠の部品を作って返す（無ければ None）。
    plates は [(骨の指, 側, 点の始まり, 板の s・u, 長さ, 幅, 親指の側の符号, 面の上の点を返す関数, 曲げの補正)]"""
    from ..core.geom import Material, Part, unit
    from .hand_form import NAMES
    back = {v: k for k, v in NAMES.items()}; tall = {}
    for f, side, k, s, u, L, W, sign, on, keys in plates: tall.setdefault(back[f], 2 * L / W)
    from ..core import stages
    img, things, c = stages.product("爪の絵", atlas, (art, tall)); skin = o.mats[0]; skin.texture, skin.color = img, (1., 1., 1.); V, T, C, M, w, K = [], [], [], [], {}, {}
    for f, side, k, s, u, L, W, sign, on, keys in plates:
        n = back[f]; q = where(n, side, sign * u / (W / 2), s / (W / 2), tall[n]).reshape(-1, 2); o.uv[k:k + 2 * len(q)] = np.concatenate([q, q])
        for kind, x, y, rx, ry in things[n]:
            P, F, col, mat = gem(kind, rx, ry, c); h = W / 2; S_, X_ = (y + P[:, 1]) * h, sign * (x + P[:, 0]) * h; e = .02 * h; A, B, D = on(S_, X_), on(S_ + e, X_), on(S_, X_ + e); N = unit(np.cross(B - A, D - A)); N *= np.sign((N @ on.up)[:, None]); m = unit(N.mean(0)[None]); at = A + N * (P[:, 2] - .02)[:, None] * h if kind == "flower" else A + N * (np.minimum(P[:, 2], .0) - .03)[:, None] * h + m * np.maximum(P[:, 2], 0)[:, None] * h
            F = F[:, ::-1] if sign * on.hand < 0 else F; g = sum(map(len, V)); V.append(at); T.append(F + g); C.append(col); M.append(mat); w.setdefault(f"{f}3.{side}", []).append((g, len(at)))
            for name, fn in keys.items(): K.setdefault(name, []).append((g, fn(at)))
    if not V: return None
    X = np.concatenate(V); Wt = {}
    for n, L_ in w.items():
        Wt[n] = np.zeros(len(X))
        for g, m in L_: Wt[n][g:g + m] = 1.
    ms = [Material("Body_NailGems.metal", (1., 1., 1.), "metal", gloss=.6, ink=.25), Material("Body_NailGems.stone", (1., 1., 1.), "cloth", gloss=.8, emit=.12, ink=.25), Material("Body_NailGems.petal", (1., 1., 1.), "cloth", gloss=.3, emit=.42, ink=.25)]
    for m in ms: m.vcol = True
    p = Part("Body_NailGems", X, np.concatenate(T), ms, uv=np.zeros((len(X), 2)), col=np.concatenate(C), ink=np.full(len(X), .5), W=Wt, mat=np.concatenate(M)); p.weld = np.arange(len(X))
    for n, L_ in K.items():
        a = np.zeros_like(X)
        for g, v in L_: a[g:g + len(v)] = v
        p.keys[n] = a
    return p
