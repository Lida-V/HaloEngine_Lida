# Copyright (c) 2026 Lida
"""布1枚に、ひだの陰と線を筆で描いた絵を貼る。点の色のぼかしでは出せない、先のとがった陰・細い線・裾の線を出す。

布の部品（cloth）の paint に brush を書く。
  "paint": {"brush": {
    "tones": [[高さ m, [明るい所, うす陰, 陰, 濃い陰, 線]], …]   高さごとの5色。間は混ぜる
    "lining": [[高さ m, [地, 陰, 線]], …]                       裏地の3色
    "above": [[角度, 高さ m], …]    上に重なる布の裾の高さ。同じファイルの布は自動で見つけるので、別のファイルの布が上に来る時だけ書く
    "under": 16      上の布の影が、裾から下へ伸びる長さ mm（谷ではその倍まで伸びる）
    "wedge": 1.0     谷のとがった陰の太さ     "crease": 1.0  山の上の細い折り目の数    "line": 1.0  線の太さ（0 で無し）
    "hem": 1.1       裾の線の太さ mm（0 で無し）    "hem_color": "#4b5286"
    "seed": 1, "px": .7}}                                     乱れの種・1画素の大きさ mm

どれも布の面の上の長さで描くので、布の形を変えても筆の太さは変わらない。同じ設計からは同じ絵になる。"""
import numpy as np
from ..core.geom import Tree, unit
KEYS = {"tones", "lining", "above", "under", "wedge", "crease", "line", "hem", "hem_color", "seed", "px"}
rgb = lambda h: np.array([int(h[i:i + 2], 16) for i in (1, 3, 5)], float)


def step(x, a, b):
    width = b - a
    q = np.clip((x - a) / np.where(np.abs(width) < 1e-9, 1e-9, width), 0, 1)
    return q * q * (3 - 2 * q)


def wobble(r, H, W, h, w, px):
    """なめらかな乱れ -1〜1。h・w は1つの大きさ mm"""
    from scipy.ndimage import zoom
    a = max(2, int(np.ceil(H * px / h)) + 1), max(2, int(np.ceil(W * px / w)) + 1); g = r.uniform(-1, 1, a); return np.clip(zoom(g, (H / a[0], W / a[1]), order=3, mode="nearest", grid_mode=True)[:H, :W], -1, 1)


def ramp(z, table, n):
    """高さ z ごとの n 色 → [(…, 3), …]"""
    return _palette(z, table, n)(slice(None))


def _palette(z, table, n):
    t = sorted(table); x = [a[0] for a in t]; C = np.array([[rgb(c) for c in a[1]] for a in t])
    if C.shape[1:] != (n, 3): raise ValueError(f"brush: 色は1つの高さに {n} 色書いてください")
    lo, hi = float(np.min(z)), float(np.max(z)) + 1e-6; g = np.linspace(lo, hi, 256); T = np.stack([np.stack([np.interp(g, x, C[:, i, k]) for k in range(3)], -1) for i in range(n)], 0).astype(np.float32); j = ((z - lo) / (hi - lo) * 255 + .5).astype(np.uint8); return lambda rows: [T[i][j[rows]] for i in range(n)]


def covered(P, N, parts, skip):
    """列ごとの、上の布に隠れている所の下の端（割合 0〜1）。隠れていなければ 0"""
    V, T, o = [], [], 0
    for n, (v, f) in parts.items():
        if n in skip: continue
        V.append(np.asarray(v, float)); T.append(np.asarray(f) + o); o += len(v)
    if not V: return np.zeros(P.shape[1])
    tree = Tree(np.concatenate(V), np.concatenate(T)); d = unit(N * [1, 1, .25]); h = np.isfinite(tree.ray(P + d * .004, d, .14)[0]); n = len(P); k = np.where(h.any(1 - 1), n - 1 - h[::-1].argmax(0), 0); return k / (n - 1)


def picture(C, P, q, parts=None, skip=(), inside=0.):
    """布の格子 P (段, 列, 3) と表 C → (表の絵, 裏の絵, 点ごとの uv)"""
    bad = set(q) - KEYS
    if bad: raise ValueError(f"brush: 知らない項目 {'、'.join(sorted(bad))}（使えるのは {'・'.join(sorted(KEYS))}）")
    from scipy.ndimage import gaussian_filter1d, map_coordinates
    from ..core import stages
    g, F = C["guide"], C["folds"]
    n, m = P.shape[:2]
    # 上の布の裾から下へ、どれだけ離れているか（mm）
    k = 5; J = np.arange(0, m, 1); tt = np.linspace(0, 1, (n - 1) * k + 1); D = np.stack([map_coordinates(P[..., i], np.meshgrid(tt * (n - 1), J, indexing="ij"), order=1) for i in range(3)], -1); Nn = unit(np.stack([map_coordinates(C["N"][..., i], np.meshgrid(tt * (n - 1), J, indexing="ij"), order=1) for i in range(3)], -1)); cov = covered(D, Nn, parts or {}, skip)
    if q.get("above"): a = np.array(sorted(q["above"]), float); ang = np.degrees(np.arctan2(P[..., 1], P[..., 0] - g.c[0])); ang = np.abs(ang) if a[:, 0].min() >= 0 and a[:, 0].max() <= 180 else ang; lim = np.interp(ang, a[:, 0], a[:, 1]); hid = P[..., 2] > lim; cov = np.maximum(cov, np.where(hid.any(0), (n - 1 - hid[::-1].argmax(0)) / (n - 1), 0))
    cov = gaussian_filter1d(cov, 1.2, mode="wrap" if g.closed else "nearest")
    # 遮蔽だけは毎回測る。上の布が動いて影が変わったときも描き直す。
    length = np.linalg.norm(np.diff(P, axis=0), axis=2).sum(0)
    folds = [(f["s0"], f["s1"], f["depth"]) for f in F]
    args = (P[..., 2], length, C["s"][0], g.size, g.closed, folds, cov, inside, q)
    return stages.product("布の筆絵", _paint_cloth, args)


def _paint_cloth(z, length, columns, circumference, ends, folds, cov, inside, q):
    from scipy.ndimage import map_coordinates
    n, m = z.shape
    px = q.get("px", .7)
    r = np.random.default_rng(int(q.get("seed", 1)))
    E, L = circumference * 1000, float(np.mean(length)) * 1000
    col = columns * E
    if ends: col = np.where(np.r_[False, np.diff(col) < -E / 2].cumsum() > 0, col + E, col)
    x0, x1 = col[0], col[-1]
    top = max(0., inside * .8)
    W, H = int(min(4096, np.ceil((x1 - x0) / px))), int(min(1024, np.ceil(L * (1 - top) / px))); X = x0 + (np.arange(W) + .5) / W * (x1 - x0); t = top + (np.arange(H) + .5) / H * (1 - top)
    jc = np.interp(X, col, np.arange(m)); at = lambda A: map_coordinates(A, np.meshgrid(t * (n - 1), jc, indexing="ij"), order=1, mode="nearest"); Z = at(z)
    cx = np.interp(X, col, cov)
    size = np.interp(X, col, length * 1000)
    see = np.maximum((1 - cx) * size, 20)
    # 谷（隣のひだとの境）からの離れ。壁の長さで割る
    s0 = np.array([f[0] for f in folds]) * 1000
    s1 = np.array([f[1] for f in folds]) * 1000
    wall = np.array([np.clip(f[2] * 1.12, 4, (b - a) * .46) for f, a, b in zip(folds, s0, s1)])
    nf = len(folds)
    Xm = (X - s0[0]) % E + s0[0] if ends else X
    fi = np.clip(np.searchsorted(s0, Xm, "right") - 1, 0, nf - 1)
    left, right = Xm - s0[fi], s1[fi] - Xm
    bends = wobble(r, H, W, 60, 45, px) * 3.
    seed = r.uniform(0, 1, (nf + 1, 4))
    losses = wobble(r, H, W, 70, 26, px)
    shadows = wobble(r, H, W, 400, 22, px)
    fat, lw = q.get("wedge", 1.), q.get("line", 1.)
    has = cx > top + .01
    # 山の細い折り目も含め、乱数は元の順で布全体の分を先に引く。
    strokes = []
    num = q.get("crease", 1.)
    for i in range(nf):
        a, b, w = s0[i], s1[i], wall[i]; flat = (b - a) - 2 * w
        for _ in range(int(np.floor(num * max(flat, 0) / 26 + r.uniform(0, .9)))):
            c = a + w + r.uniform(.12, .88) * max(flat, 6); up = r.uniform() < .30; hw = r.uniform(1.8, 5.2); te = r.uniform(.30, .72); tilt = r.uniform(-9, 9); near_ = np.abs(Xm - c); near_ = np.minimum(near_, E - near_) if ends else near_; J_ = np.flatnonzero(near_ < 30)
            if not len(J_): continue
            strokes.append((c, up, hw, te, tilt, J_, not up and r.uniform() < .5))
    outer = _palette(Z, q["tones"], 5)
    inner = _palette(Z, q.get("lining") or [[0, ["#a5a8c9", "#8f93b8", "#6a6f9a"]]], 3)
    front = np.empty((H, W, 3), np.uint8)
    back = np.empty_like(front)
    heights = t

    def paint(rows):
        # 行ごとの独立な演算だけを小分けにして、作業配列を抑える。
        t, bend, lost, j = heights[rows], bends[rows], losses[rows], shadows[rows]
        d = (t[:, None] - cx) * size
        u = np.clip(d / see, -.2, 1)
        positive = np.maximum(u, 0)
        soft = np.where(lost > .1, .10, .10 + .75 * step(lost, .1, -.5))
        lit, mid, deep, ink = (np.zeros_like(d) for _ in range(4))
        for side, x, b in ((0, left, fi), (1, right, (fi + 1) % nf if ends else fi + 1)):
            open_ = (b == 0) | (b == nf) if not ends else np.zeros(W, bool); w = wall[fi]; y = np.maximum(x + bend * step(x, 0, 12), 0) / w; te = .62 + .55 * seed[b, 0]; g_ = fat * (1.15 if side == 0 else .80) * np.clip(1 - positive / te, 0, 1) ** (1.1 + .9 * seed[b, 1]) + .22 * fat * (.5 + .9 * seed[b, 2]); g_ = np.where(open_, g_ * .35, g_)
            mid = np.maximum(mid, 1 - step(y, g_ - soft * .5, g_ + soft * .5)); lit = np.maximum(lit, 1 - step(y, g_ * 1.05, g_ * 1.55 + .22)); h_ = g_ * (.30 + .45 * seed[b, 3]) * np.clip(1.15 - positive * 1.05, 0, 1); deep = np.maximum(deep, 1 - step(y, h_ - .05, h_ + .10)); tl = .45 + .5 * seed[b, 1]; tw = lw * (1.5 * np.clip(1 - positive / tl, 0, 1) ** .6); ink = np.maximum(ink, np.where(open_, 0, (1 - step(x + bend * .25 * step(x, 0, 6), tw * .5, tw * .5 + px * 1.6)) * step(tw, 0, .8 * lw + 1e-6)))
        # 上の布の影
        un = q.get("under", 16) * (1 + .5 * j + 1.1 * np.maximum(mid - .2, 0)); sh = (1 - step(d, un - 3, un + 3)) * has; mid = np.maximum(mid, sh); lit = np.maximum(lit, (1 - step(d, un, un * 1.5 + 4)) * has * .8); deep = np.maximum(deep, (1 - step(d, un * .35, un * .35 + 6)) * has * .8)
        for c, up, hw, te, tilt, J_, draw in strokes:
            v = (1 - u[:, J_]) if up else np.maximum(u[:, J_], 0); te = te * .55 if up else te; cc = c + tilt * v + bend[:, J_] * .5; x = np.abs(Xm[J_] - cc); x = np.minimum(x, E - x) if ends else x; hh = hw * np.clip(1 - v / te, 0, 1) ** .8; on = step(hh, 0, 1.2); k_ = (1 - step(x, hh - 1.2, hh + 1.6)) * on; mid[:, J_] = np.maximum(mid[:, J_], k_ * (.45 if up else .75)); lit[:, J_] = np.maximum(lit[:, J_], (1 - step(x, hh, hh * 2.2 + 3)) * on * .7)
            if draw: tw = lw * .9 * np.clip(1 - v / (te * .8), 0, 1); ink[:, J_] = np.maximum(ink[:, J_], (1 - step(x, tw * .5, tw * .5 + px * 1.5)) * step(tw, 0, .5 * lw + 1e-6) * .7)
        K = outer(rows); f4 = lambda a: np.asarray(a, np.float32)
        def mix(a, b, w): w = f4(w)[..., None]; return a + (f4(b) - a) * w
        img = mix(K[0], K[1], lit * .9); img = mix(img, K[2], mid); img = mix(img, K[3], deep); img = mix(img, K[4], ink * .85); hl = q.get("hem", 1.1); hc = rgb(q.get("hem_color", "#4b5286")); edge = (1 - t)[:, None] * size
        if hl: img = mix(img, hc, 1 - step(edge, hl, hl + px * 1.5))
        # 裏地：山と谷が表と逆
        B = inner(rows); dist = np.minimum(left, right); cen = (s1 - s0)[fi] / 2 - dist; w = (s1 - s0)[fi] / 2; tb = .35 + .6 * seed[fi, 0]; vb = np.clip(1 - t[:, None] ** 2 * tb, .1, 1); hb = w * (.18 + .5 * seed[fi, 2]) * vb; dark = 1 - step(cen + bend, hb - 4, hb + 9); lb = lw * 1.3 * np.clip(1 - t[:, None] ** 2 * (.7 + .6 * seed[fi, 1]), 0, 1); im2 = mix(B[0], B[1], dark * .55); im2 = mix(im2, B[2], (1 - step(np.abs(cen - hb), lb * .5, lb * .5 + px * 1.6)) * step(lb, 0, .6 * lw + 1e-6) * .5)
        if hl: im2 = mix(im2, hc, 1 - step(edge, hl, hl + px * 1.5))
        front[rows] = np.clip(img + .5, 0, 255).astype(np.uint8)
        back[rows] = np.clip(im2 + .5, 0, 255).astype(np.uint8)

    block = max(1, 131072 // W)
    if H <= block:
        paint(slice(None))
    else:
        from concurrent.futures import ThreadPoolExecutor
        with ThreadPoolExecutor(2) as pool:
            list(pool.map(paint, (slice(i, i + block) for i in range(0, H, block))))
    U = (np.broadcast_to(col, (n, m)) - x0) / (x1 - x0); Vv = np.clip((np.linspace(0, 1, n)[:, None] - top) / (1 - top), 0, 1); uv = np.stack([.5 / W + U * (1 - 1 / W), np.broadcast_to(.5 / H + Vv * (1 - 1 / H), (n, m))], -1)
    return front, back, uv


def apply(p, q, parts, over, inside=0.):
    """部品 p（cloth.make の結果）へ絵を貼る"""
    n, m = p.grid; C = p.cloth; k = len(p.V) // (2 if p.both else 1); P = p.V[:n * m].reshape(n, m, 3); a, b, uv = picture(C, P, q, {x: y for x, y in parts.items()}, {p.name, *over}, inside); p.uv = uv.reshape(-1, 2)[p.index]; p.col = np.ones((len(p.V), 3)); tk = C["t"].ravel()[p.index]; p.ridge = 34. * (1 - step(tk, .90, .985))
    for i, M in enumerate(p.mats): M.texture, M.vcol, M.color = (a if i == 0 else b), False, (1, 1, 1)


def leaves(L, q):
    """花びらの一覧 L [(点の格子 (段, 列, 3), 横の位置 us)] → (絵, 花びらごとの uv の関数)。petals の paint に brush を書いたときに使う。
    tones [明るい所, うす陰, 陰, 縁の線, 外形の線]・border [縁から線までの mm, 太さ mm]・root 根元の陰の長さ（割合）・side 片側の陰の幅（割合）・veins 筋の数 0〜3・seed・px"""
    bad = set(q) - {"tones", "border", "root", "side", "veins", "seed", "px"}
    if bad: raise ValueError(f"brush: 知らない項目 {'、'.join(sorted(bad))}（使えるのは tones・border・root・side・veins・seed・px）")
    px = q.get("px", .45); r = np.random.default_rng(int(q.get("seed", 1))); K = [rgb(c) for c in q["tones"]]; b1, bw = q.get("border", [3.2, .7]); mix = lambda a, b, w: a * (1 - w[..., None]) + b * w[..., None]; Z = []
    for G, us in L:
        w = np.linalg.norm(np.diff(G, axis=1), axis=2).sum(1) * 500; ln = float(np.linalg.norm(np.diff(G[:, G.shape[1] // 2], axis=0), axis=1).sum()) * 1000; H, W = max(48, int(ln / px)), max(48, int(2 * w.max() / px)); t = (np.arange(H) + .5) / H; u = np.linspace(-1, 1, W); hw = np.interp(t, np.linspace(0, 1, len(w)), w)[:, None]; T = t[:, None]; de = (1 - np.abs(u)) * hw; x = u * hw; j = wobble(r, H, W, 30, 14, px)
        rt = q.get("root", .42); a = step(T + .10 * j + .10 * np.abs(u), rt * .55, rt * .55 + .05); b = step(T + .08 * j, rt, rt + .30); im = np.broadcast_to(K[0], (H, W, 3)) + 0.; im = mix(im, K[1], (1 - b) * .9); im = mix(im, K[2], 1 - a)
        sd = -1. if r.uniform() < .5 else 1.; sw = hw * q.get("side", .5) * (1 - .95 * T) * (1 + .3 * j); im = mix(im, K[1], (1 - step(hw + x * sd, sw, sw + 1.5 + 5 * step(j, -.3, .6))) * .85)      # 片側の陰
        for c, te, wd in ((0., .66, 1.5), (r.uniform(.2, .4), .48, .9), (-r.uniform(.2, .4), .42, .9))[:int(q.get("veins", 3))]: ww = wd * np.clip(1 - T / te, 0, 1) ** .7; im = mix(im, K[2], (1 - step(np.abs(x - c * hw), ww * .5, ww * .5 + px * 1.8)) * step(ww, 0, .4) * .9)      # 根元から伸びる筋
        bb = np.minimum(b1, hw * .34); on = step(T, .10, .22); im = mix(im, K[0], (de < bb) * on * .85); im = mix(im, K[3], (1 - step(np.abs(de - bb), bw * .5, bw * .5 + px * 1.4)) * on); im = mix(im, K[4], 1 - step(np.minimum(de, (1 - T) * ln), .45, .45 + px * 1.5)); Z.append(im)
    H, g = max(z.shape[0] for z in Z), 6; o, at = 0, []
    for z in Z: at.append((o + g, z.shape[1], z.shape[0])); o += z.shape[1] + 2 * g
    A = np.zeros((H, o, 3))
    for z, (x, w, h) in zip(Z, at): y = np.pad(z, ((0, H - h), (g, g), (0, 0)), mode="edge"); A[:, x - g:x + w + g] = y
    return np.ascontiguousarray(np.clip(A + .5, 0, 255).astype(np.uint8)), lambda i, u, t: np.stack([(at[i][0] + (u * .5 + .5) * at[i][1]) / o, (t * (at[i][2] - 1) + .5) / H], -1)
