# Copyright (c) 2026 Lida
"""ドレス（段フリルの前上がりスカート・胴着・高い襟・腕飾り・長い袖・パンプス）。
寸法は素体の実測から決める。高さは目印（くびれ・胸・肩・股）の間の割合、太さは体の面からの浮きで書くので、頭身の違う素体でも着られる。
build(base, k) → 足した部品の名前"""
import math
import numpy as np
from scipy.interpolate import PchipInterpolator
from scipy.ndimage import gaussian_filter
from scipy.spatial import ConvexHull, cKDTree
from ..core.geom import *
from .wear_parts import shell, solid, join, frame_normals
from .wear_pattern import measure
from ..core.tidy import mend
from .jewel import gem, rope_open, scroll, petal
COLS = 18; TAU = 2 * math.pi


def hull_radius(th, R):
    """1周の半径 → 布を張ったときの半径（へこみをまたぐ）"""
    P = np.c_[R * np.cos(th), R * np.sin(th)]; e = ConvexHull(P).equations; d = np.c_[np.cos(th), np.sin(th)] @ e[:, :2].T; q = np.where(d > 1e-6, -e[:, 2] / np.maximum(d, 1e-6), 9.); return q.min(1)


def around(x, th, v): return np.interp(np.asarray(x) % TAU, np.r_[th, th[0] + TAU], np.r_[v, v[0]])


def tube(name, P, th, mats, mi=0, W=None, center=None, col=None, inner=.8, level=False):
    """(行,列,3) の筒 → 厚みのある部品。col: (行,列,3) の色。inner: 裏の面の色の割合、または色 (3,)"""
    V, F, r, c, ins = shell(P, th, True, center, level); T, _ = tris(F); p = Part(name, V, T, list(mats), None if np.isscalar(mi) else np.asarray(mi)); k = P.shape[0] * P.shape[1]
    if W is not None: w = W(V[:k]) if callable(W) else W; p.W = {q: np.r_[x, x] for q, x in w.items() if np.max(x) > 0}
    if col is not None: q = np.asarray(col, float)[r, c]; p.col = np.where(ins[:, None], q * inner if np.isscalar(inner) else np.broadcast_to(inner, q.shape), q)
    return p


class Fit:
    """体の目印と、布の下地になる胴の半径"""
    def __init__(s, base, b):
        s.base, s.b, s.m = base, b, measure(base); m = s.m; s.u = m["top"] / 1.576; s.x = m["x_bust"] * .4 + m["x_hip"] * .6; s.waist, s.bust, s.hip, s.sh = m["waist"], m["bust"], m["hip"], m["shoulder"]
        s.zs = np.linspace(s.sh - .015 * s.u, s.hip - .10 * s.u, 60); O, X, Y = b.flat(s.x, s.zs); s.th, R = b.radii(b.trunk, O, X, Y, 96); s.raw = R; s.R = np.array([hull_radius(s.th, r) for r in R])
    def r(s, a, z, raw=False):
        """方位 a・高さ z での胴の半径"""
        G = s.raw if raw else s.R; a = np.asarray(a) % TAU; i = a / TAU * len(s.th); i0 = np.floor(i).astype(int) % len(s.th); f = i - np.floor(i); j = np.clip((s.zs[0] - np.asarray(z)) / (s.zs[0] - s.zs[1]), 0, len(s.zs) - 1.001); j0 = j.astype(int); g = j - j0; k = (i0 + 1) % len(s.th); return (G[j0, i0] * (1 - f) + G[j0, k] * f) * (1 - g) + (G[j0 + 1, i0] * (1 - f) + G[j0 + 1, k] * f) * g


def calm(W):
    """胴の布：腕・首の骨に付く分を胸へまとめる"""
    keep = ("Pelvis", "Spine", "Chest", "UpperChest"); o = {k: np.array(W.get(k, 0 * next(iter(W.values())))) for k in keep}; rest = sum((w for k, w in W.items() if k not in keep and not k.startswith(("UpperLeg", "LowerLeg"))), 0 * o["Chest"]); leg = sum((w for k, w in W.items() if k.startswith("UpperLeg")), 0 * o["Chest"]); o["UpperChest"] = o["UpperChest"] + rest; o["Pelvis"] = o["Pelvis"] + leg; t = sum(o.values()); return {k: v / np.maximum(t, 1e-9) for k, v in o.items() if v.max() > 0}


def footless(base):
    """足首から先の肌が無い素体か（エリースは、すねの途中で肌が終わり、足は靴の部品が受け持つ）"""
    f = base.face; return any(sum((w for n, w in f.W.items() if n in (f"Foot.{sd}", f"Toes.{sd}")), np.zeros(len(f.V)))[f.T].max(initial=0.) < .6 for sd in "LR")


def boots(base, C):
    """足の肌が無い素体の靴。パンプスは足の形を写して作るので、代わりに、見本の服の短い靴をドレスの色で履かせる"""
    from . import outfit; from .wear_pattern import Fitting, body_map
    k = {"boots": "short"}; mt = dict(boot_color=Material("Gown Boot", tuple(C["main"]), "cloth", ink=.6), accent=Material("Gown Boot Silver", tuple(C["accent"]), "metal", ink=.55))
    with Fitting(base, body_map(base)) as fit:
        b = outfit.Body(fit); [outfit.boot(fit, b, k, mt, sd, sg) for sd, sg in (("L", 1), ("R", -1))]; f = fit.face; z = f.V[f.T][:, :, 2].mean(1); m = z < outfit.boot_top(k) - .02; f.T, f.mat = f.T[~m], f.mat[~m]
    for sd in "LR": base.parts[f"Halo_Boot{sd}"].mats[1].color = tuple(np.array(C["accent"]) * .6)      # 白い靴に黒い底は浮くので、金具の色へ寄せる


def build(base, k):
    from .outfit import Body
    base.bare = base.face.T.copy(), base.face.mat.copy(); before = set(base.parts); none = footless(base); heels(base, .052 * measure(base)["top"] / 1.576 * k["heel"] / .05 if k["heel"] > 0 and not none else 0.); b = Body(base); f = Fit(base, b); C = {n: lin(k[n]) for n in ("main", "sub", "accent", "gem", "hem")}
    mt = dict(cloth=Material("Gown Cloth", (1, 1, 1), "cloth", vcol=True, ink=.8), metal=Material("Gown Silver", tuple(C["accent"]), "metal", ink=.55, rim=.10, gloss=.45), gem=Material("Gown Gem", (1, 1, 1), "metal", vcol=True, ink=.55, gloss=1., rim=.3))
    top = corset(f, k, C, mt); skirt(f, k, C, mt, top); collar(f, k, C, mt, top)
    for sd, sg in (("L", 1), ("R", -1)):
        sleeve(f, k, C, mt, sd, sg)
        if not none: shoe(f, k, C, mt, sd, sg)
    if none: boots(base, C)
    hide(f, top); new = [n for n in base.parts if n not in before]
    for n in new:
        if base.parts[n].col is None: base.parts[n].col = np.ones((len(base.parts[n].V), 3))
    base.arms_out = 26.       # 広いスカートに腕が入らないように、下げた腕を開く角度 度
    return []       # 体の姿勢の補正は写さない（胴の布は胸と腰の骨だけで動く）


# ---------------------------------------------------------------- 胴着
def edge(a, u):
    """胴着の上の縁の高さの加減（胸の先の高さから）。前の中央がくぼみ、胸の上が高く、背中は低い"""
    c = np.abs(np.angle(np.exp(1j * np.asarray(a)))); return u * PchipInterpolator(np.radians([0, 9, 24, 44, 70, 100, 140, 180]), [.010, .030, .058, .056, .036, .014, -.006, -.010])(c)


def corset(f, k, C, mt):
    u = f.u; N, n = 144, 44; th = np.linspace(0, TAU, N, endpoint=False); z1 = f.bust + edge(th, u); low = f.waist - u * (.074 + .030 * np.exp(-(np.angle(np.exp(1j * th)) / .26) ** 2) + .030 * np.exp(-((np.abs(np.angle(np.exp(1j * th))) - 1.75) / .42) ** 2) + .012 * np.exp(-((np.abs(np.angle(np.exp(1j * th))) - math.pi) / .3) ** 2)); t = np.linspace(0, 1, n)[:, None]; Z = z1 * (1 - t) + low * t; A = np.broadcast_to(th, Z.shape)
    R = f.r(A, Z); w = np.exp(-((Z - f.waist) / (.045 * u)) ** 2); R = R * (1 - .06 * w) + .0055 * u; Lz = f.waist + f.base.sole['drop']; d = (f.waist - Z) / Lz; R = np.where(d > 0, np.maximum(R, spread(k)(np.maximum(d, 0), A) * Lz + (.012 + .020 * ss(0, .08, d)) * u), R); top = (1 - ss(0, .16, t)); R = R + top * .0022 * u      # くびれより下は、スカートの上へ開く
    for _ in range(3): R[1:-1] = (R[:-2] + 2 * R[1:-1] + R[2:]) / 4; R = (np.roll(R, 1, 1) + 2 * R + np.roll(R, -1, 1)) / 4
    P = np.stack([f.x + R * np.cos(A), R * np.sin(A), Z], -1); ang = np.degrees(np.abs(np.angle(np.exp(1j * th)))); seam = sum(np.exp(-((ang - a) / 1.6) ** 2) for a in (34, 78, 128)); side = ss(48, 62, ang) * (1 - ss(150, 165, ang)); q = ss(f.bust - .02 * u, f.waist, -(-Z)) if False else ss(0, 1, (f.bust - Z) / (f.bust - f.waist + .05 * u)); mix = np.clip(.18 * q + .62 * side * ss(.15, .7, q), 0, 1)[..., None]; ice = np.array(lin("#d4dff0")); col = C["main"] * (1 - mix) + ice * mix; low_ = np.clip(ss(.35, .95, q) * .80, 0, 1)[..., None]; col = col * (1 - low_) + ice * low_;      # 腰へ向かって淡い水色
    col = col * (1 - .10 * seam[None, :, None] * ss(.05, .2, t)[..., None])
    W = lambda V: calm(f.b.transfer(V, 24)); f.base.add(tube("Gown_Corset", P, .0026 * u, [mt["cloth"]], W=W, center=np.stack([np.full(n, f.x), 0 * Z[:, 0], Z.mean(1)], 1), col=col)); tree = Tree(P.reshape(-1, 3), tris(grid_faces(n, N))[0]); f.corset = P; f.ctree = tree; f.cth = th; f.czs = Z
    ornament(f, k, C, mt, W); return dict(th=th, z=z1, low=low, R=R, Z=Z, P=P)


def on_corset(f, a, z, off):
    """胴着の面の上の点（方位 a・高さ z）"""
    a, z = np.broadcast_arrays(np.asarray(a, float), np.asarray(z, float)); d = np.stack([np.cos(a), np.sin(a), 0 * a], -1); O = np.stack([0 * a + f.x, 0 * a, z], -1); h, _ = f.ctree.ray(O + d * .5, -d, .5); r = np.where(np.isfinite(h), .5 - h, f.r(a, z)); return O + d * (r + off)[..., None]


def ornament(f, k, C, mt, W):
    """胴着の銀の飾り：上の縁の巻き飾り、わき腹の S 字、腰の渦、下の縁。宝石は胸の中央と腰の左右、背中はリボンの留め具"""
    u = f.u; bz, wz = f.bust, f.waist; S = lambda v: bz + (wz - bz) * v; items = []; D = np.radians; n = len(f.cth)
    def line(P, r, taper=.35): items.append((*rope_open(P, 1.32 * r * u, taper=taper), 0))
    def curve(pts, r, m=40, off=.0022, taper=.35):
        """[(方位 度, 高さ)]。高さは 0 = 胸の先、1 = くびれ"""
        p = np.array(pts, float); s = np.r_[0, np.cumsum(np.hypot(np.diff(p[:, 0]) / 40, np.diff(p[:, 1])))]; q = PchipInterpolator(s, p)(np.linspace(0, s[-1], m))
        for sg in (1, -1): line(on_corset(f, D(q[:, 0] * sg), S(q[:, 1]), off * u), r, taper)
    def curl(a, v, size, turn, start, r=.0019, m=34):
        """渦。a・v: 中心、size: 半径 m、turn: 巻く向きと回数、start: 外の端の向き 度"""
        for sg in (1, -1):
            c = on_corset(f, D(a) * sg, S(v), 0.); e = scroll(size * u, turn, start, m); d = np.array([math.cos(D(a) * sg), math.sin(D(a) * sg), 0]); side = np.array([-d[1], d[0], 0]) * sg; Q = c + side * e[:, :1] + np.array([0, 0, 1.]) * e[:, 1:]; az = np.arctan2(Q[:, 1], Q[:, 0] - f.x); line(on_corset(f, az, Q[:, 2], .0024 * u), r, .5)
    e = f.corset[0]; items.append((*rope_open(np.r_[e, e[:1]], .0024 * u, taper=0), 0)); e = f.corset[-1]; items.append((*rope_open(np.r_[e, e[:1]], .0024 * u, taper=0), 0))
    top = lambda a, dz: (a, -(edge(D(a), 1.) - dz) * u / (bz - wz))
    curve([top(3, .010), top(14, .012), top(26, .016), top(40, .015), top(56, .014)], .0017); curl(17, top(17, .019)[1], .0085, 1.4, 90); curl(33, top(33, .023)[1], .0095, -1.4, 90); curl(50, top(50, .021)[1], .0080, 1.3, 90)
    curve([(66, -.30), (62, .02), (50, .42), (38, .80), (36, 1.02), (44, 1.24), (62, 1.42)], .0030); curve([(60, .10), (44, .50), (30, .84), (28, 1.05), (36, 1.28), (52, 1.50)], .0022); curve([(76, .20), (62, .60), (50, .92), (56, 1.16), (76, 1.32), (98, 1.40)], .0022); curve([(38, .80), (28, .70), (24, .56)], .0019)
    curve([(2, 1.72), (12, 1.52), (24, 1.36), (36, 1.14)], .0026); curl(30, .98, .0125, 1.6, 200, .0021); curl(46, 1.18, .0140, -1.7, 20, .0021); curl(70, 1.22, .0125, 1.6, 180, .0019); curl(88, 1.36, .0110, -1.5, 0, .0018); curl(25, .60, .0070, 1.2, 270, .0016)
    curve([(104, 1.42), (126, 1.30), (146, 1.12), (160, .92)], .0022); curl(118, 1.18, .0130, 1.6, 200, .0019); curl(140, 1.32, .0110, -1.5, 0, .0018); curve([(122, .10), (118, .46), (128, .80), (146, 1.12)], .0022)
    p = join("Gown_CorsetSilver", items, [mt["metal"]]); p.W = W(p.V); f.base.add(p); G = []
    def stone(a, v, w, h, frame=True): P = on_corset(f, D(a), S(v), .0025 * u); d = np.array([math.cos(D(a)), math.sin(D(a)), .12]); G.append(gem(P, d, w * u, h * u, .35 * w * u, C["gem"], frame))
    stone(0, top(0, .012)[1], .013, .026); stone(74, 1.06, .014, .028); stone(-74, 1.06, .014, .028); add_gems(f, "Gown_CorsetGems", G, mt, W)
    # 背中の留め具
    L = []
    for v in np.linspace(.08, 1.02, 6):
        for sg in (1, -1): c = on_corset(f, math.pi + sg * .085, S(v), .003 * u); s = np.linspace(0, 1, 12); L.append((*rope_open(c + np.c_[0 * s, -sg * np.sin(s * TAU) * .008 * u, (np.cos(s * TAU) - 1) * .005 * u + .005 * u], .0016 * u, taper=0), 0))
        a = np.linspace(-.075, .075, 9); L.append((*rope_open(on_corset(f, math.pi + a, S(v), .003 * u), .0019 * u, taper=0), 0))
    p = join("Gown_BackClasps", L, [mt["cloth"]]); p.W = W(p.V); p.col = np.tile(C["main"] * .96, (len(p.V), 1)); f.base.add(p)


def add_gems(f, name, G, mt, W):
    """gem() の戻り値の一覧 → 宝石と枠の1部品"""
    V, T, m, col, o = [], [], [], [], 0
    for g in G:
        for v, t, k, c in g: V.append(v); T.append(t + o); m.append(np.full(len(t), k)); col.append(c); o += len(v)
    p = Part(name, np.concatenate(V), np.concatenate(T), [mt["gem"], Material(mt["metal"].name, (1, 1, 1), "metal", vcol=True, ink=.55, gloss=.45, rim=.1)], np.concatenate(m), col=np.concatenate(col)); q = p.mat[np.argsort(p.mat, kind="stable")]; c = p.col.copy(); silver = np.unique(p.T[p.mat == 1]); c[silver] = np.array(mt["metal"].color); p.col = c; p.W = W(p.V) if callable(W) else {W: np.ones(len(p.V))}; f.base.add(p)


# ---------------------------------------------------------------- スカート
TIERS = 5
# 裾の高さ。くびれ（0）から床（1）までの割合。列は方位 0（前）45 90 135 180 度
HEM = np.array([[.163, .174, .196, .224, .243], [.300, .331, .374, .411, .430], [.300, .477, .520, .570, .589], [.300, .600, .670, .722, .725], [.300, .776, .845, .868, .850]])
# 半径（くびれから床までの長さに対する割合）。行は くびれからの深さ、列は 前・横・後ろ
DEEP, WIDE = np.array([0, .088, .168, .308, .495, .680, .90]), np.array([[.095, .112, .085], [.128, .158, .125], [.160, .222, .172], [.182, .285, .222], [.194, .338, .296], [.200, .362, .365], [.204, .374, .405]])


def spread(k):
    """スカートの半径 (深さの割合, 方位) → くびれから床までの長さに対する割合"""
    prof = [PchipInterpolator(DEEP, WIDE[:, j]) for j in range(3)]; fl = k["skirt_flare"] / .15
    def radius(d, x):
        d = np.clip(d, 0, .95); q = np.abs(np.angle(np.exp(1j * np.asarray(x)))); r0, r1, r2 = (p(d) for p in prof); e = np.where(q < math.pi / 2, r0, r2); c, s = np.cos(q), np.sin(q); return 1 / np.sqrt((c / e) ** 2 + (s / r1) ** 2) * (1 + (fl - 1) * ss(0, .3, d))
    return radius


def skirt(f, k, C, mt, top):
    u = f.u; floor = -f.base.sole["drop"]; Lz = f.waist - floor; z_of = lambda d: f.waist - d * Lz; N = 288; th = np.linspace(0, TAU, N, endpoint=False); a = np.abs(np.angle(np.exp(1j * th))); rng = np.random.default_rng(int(k["seed"])); open_ = ss(math.radians(17), math.radians(47), a)
    hem = np.array([PchipInterpolator(np.radians([0, 45, 90, 135, 180]), h)(a) if i < 2 else (HEM[1][0] - .012) * (1 - open_) + PchipInterpolator(np.radians([0, 45, 90, 135, 180]), np.r_[h[1] - .02, h[1:]])(a) * open_ for i, h in enumerate(HEM)]); shape = spread(k); radius = lambda d, x: shape(d, x) * Lz
    body = lambda d, x: np.where(z_of(d) > f.hip - .09 * u, f.r(x, np.maximum(z_of(d), f.hip - .09 * u)), 0) + .010 * u
    parts, tone = [], np.linspace(0, 1, TIERS) ** 1.5; lining = C["hem"] * np.array([.80, .74, .84]); f.skirt = []
    for i in range(TIERS):
        n = 22; s = np.linspace(0, 1, n)[:, None]; up = np.maximum(.035, (hem[i - 1] - .055 - .03 * i / TIERS) if i else 0 * a + .040); up = np.minimum(up, hem[i] - .02); cnt = 17 + 2 * i; ph = rng.uniform(0, TAU, 4); x = th + .05 * np.sin(3 * th + ph[0]) + .03 * np.sin(5 * th + ph[1]); wave = np.sin(cnt * x) * .75 + .25 * np.sin(cnt * 2 * x + ph[2]) ; wave = wave * (.8 + .2 * np.sin(4 * th + ph[3]))
        pet = np.abs(np.sin(cnt * x / 2 + math.pi / 4)); scallop = (.55 * (pet ** .7) + .45 * np.abs(np.sin(cnt * 1.5 * x)) ** .8) * .020       # 花びら形の裾
        d = up + (hem[i] + (scallop - .010) - up) * s; ln = np.clip((hem[i] - up) / .12, .3, 1.2); amp = (.0035 + .0185 * s ** 1.25) * u * ln; puff = (.004 + .020 * np.sin(np.pi * np.minimum(1, s * 1.05)) ** .8 * .5 + .016 * s) * u - .012 * u * (1 - s) * (i > 0)
        R = np.maximum(radius(d, th), body(d, th)) + puff + amp * wave - .004 * u * (TIERS - i) * 0
        flip = .012 * u * ss(.8, 1, s); R = R + flip; P = np.stack([f.x - .004 * u + R * np.cos(th), R * np.sin(th), z_of(d)], -1); valley = (1 - ss(-1., .25, wave)) * ss(0, .5, s); base_ = C["main"] * (1 - .0 * s)[..., None]; g = np.clip(tone[i] * .75 + .25 * s * (.3 + tone[i]), 0, 1)[..., None]; col = C["main"] * (1 - g) + C["hem"] * g; under = 1 - .16 * np.exp(-(s / .22) ** 2)[..., None] * (i > 0); col = col * under * (1 - valley[..., None] * np.array([.25, .24, .11])); parts.append((P, col)); f.skirt.append(P)
    # 裏地：いちばん長い段の内側。前の開きから見える
    zz = np.zeros((COLS, 4, 3))
    for j in range(COLS):
        q = TAU * j / COLS; h = around(q, th, hem[-1]); dz = np.linspace(.055, max(h * .93, .24), 4); r = np.maximum(radius(dz, np.full(4, q)), body(dz, np.full(4, q))); zz[j] = np.stack([f.x + r * math.cos(q), r * math.sin(q), z_of(dz)], 1)
        for m in range(3): f.base.rig.b[f"HaloSkirt{j}_{m}"] = dict(head=zz[j, m].tolist(), tail=zz[j, m + 1].tolist(), parent="Pelvis" if m == 0 else f"HaloSkirt{j}_{m - 1}")
        f.base.chains.append(dict(bones=[f"HaloSkirt{j}_{m}" for m in range(3)], kind="skirt"))
    f.base.rig.refresh()
    def W(V):
        q = (np.arctan2(V[:, 1], V[:, 0] - f.x) % TAU) / TAU * COLS; j0 = np.floor(q).astype(int) % COLS; w = q - np.floor(q); T = {"Pelvis": np.zeros(len(V))}
        for j in range(COLS):
            s = np.where(j0 == j, 1 - w, 0) + np.where((j0 + 1) % COLS == j, w, 0)
            if not s.any(): continue
            z = zz[j, :, 2]
            for b_, x in chain_weights(["Pelvis"] + [f"HaloSkirt{j}_{m}" for m in range(3)], V[:, 2], [z[0] + .010 * u, (z[0] * 2 + z[1]) / 3, (z[1] + z[2]) / 2, (z[2] + z[3]) / 2]).items(): T[b_] = T.get(b_, 0) + s * x
        return T
    for i, (P, col) in enumerate(parts): f.base.add(tube(f"Gown_Tier{i + 1}", P, .0020 * u, [mt["cloth"]], W=W, center=np.stack([np.full(len(P), f.x), np.zeros(len(P)), P[..., 2].mean(1)], 1), col=col, inner=lining, level=True))


# ---------------------------------------------------------------- 襟
def unfold(P, th, turns=60):
    """輪になった布 (行,列,3) の、折れて自分と交わる所だけをならす。急な折り返しと、厚み th の分だけ内側へ寄せた裏の面が縮みすぎる所を印にする。ほかの所は動かさない"""
    blur = lambda x, a, b: gaussian_filter(x, (a, b), mode=("nearest", "wrap")); area = lambda P: np.cross(np.roll(P, -1, 1)[1:] - P[:-1], np.roll(P, -1, 1)[:-1] - P[1:])
    for _ in range(turns):
        M = frame_normals(P, True); M = M if (M * (P - P.mean(1, keepdims=True))).sum() > 0 else -M; A = area(P); U = unit(A); f = (area(P - M * th) * U).sum(-1) < .35 * np.linalg.norm(A, axis=-1); d = (U * np.roll(U, -1, 1)).sum(-1) < .5; f |= d | np.roll(d, 1, 1); e = (U[1:] * U[:-1]).sum(-1) < .5; f[1:] |= e; f[:-1] |= e
        if not f.any(): break
        w = np.zeros(P.shape[:2]); w[1:] = f; w[:-1] = np.maximum(w[:-1], f); w = np.maximum(w, np.roll(w, 1, 1)); w = np.minimum(blur(w, 1.3, 2.6) * 3, 1)[..., None]; P = P * (1 - w) + np.stack([blur(P[..., i], 1., 2.) for i in range(3)], -1) * w
    return P


def collar(f, k, C, mt, top):
    """立ち襟と、肩へ開くすそが1枚につながった襟。左右の前端を中央で合わせ、宝石と薔薇の飾りで留める。
    波形の上端・下端は、首の軸からの方位（0=前、180=後ろ）ごとの表。上端は あご先からの高さ mm、下端は軸の点から見下ろす角度 度（体の面へ光線で載せる）"""
    u = f.u; b = f.b; zc = f.m["chin"]; x0 = f.m["x_neck"]; N = 288; n = 30; mm = .001 * u; th = np.linspace(0, TAU, N, endpoint=False); q = np.degrees(np.abs(np.angle(np.exp(1j * th))))
    def lobes(peaks, cusps):
        """山と谷の表 → 谷はとがり、山は丸い波形"""
        c = np.array(cusps, float); o = np.interp(q, c[:, 0], c[:, 1]); i = np.clip(np.searchsorted(c[:, 0], q, side="right") - 1, 0, len(c) - 2); w = (q - c[i, 0]) / (c[i + 1, 0] - c[i, 0]); return o + np.array(peaks, float)[i] * np.sqrt(np.clip(1 - (2 * w - 1) ** 2, 0, 1))
    zt = zc + lobes((8, 6.5, 7.5, 6, 6), [(0, -43), (25, -22.5), (66, -11), (103, -3), (146, 3), (190, 4)]) * mm; el = np.radians(lobes((-5, -7, -5, -4, -5), [(0, -10), (42, -18), (79, -5.5), (100, .5), (128, -4), (190, -7)]))
    O = np.array([x0, 0, zc - 41 * mm]); hit = lambda o, d: b.trunk.ray(o, d, .3)[0]; D_ = np.stack([np.cos(th) * np.cos(el), np.sin(th) * np.cos(el), np.sin(el)], 1); d = hit(np.broadcast_to(O, D_.shape), D_); d = np.where(np.isfinite(d) & (d < .16 * u), d, .09 * u); d = np.array([np.median(np.take(d, range(i - 4, i + 5), mode="wrap")) for i in range(N)]); low = O + D_ * (d + 5.5 * mm)[:, None]; rb = np.hypot(low[:, 0] - x0, low[:, 1]); zb = low[:, 2]
    H = np.stack([np.cos(th), np.sin(th), 0 * th], 1); d = hit(np.stack([np.full(N, x0), 0 * th, np.minimum(zt, zc - 8 * mm)], 1), H); d = np.where(np.isfinite(d) & (d < .075 * u), d, .046 * u); d = np.array([np.median(np.take(d, range(i - 9, i + 10), mode="wrap")) for i in range(N)]); rt = d + 6.5 * mm; rt = np.minimum(rt, rb - 1.5 * mm)
    e = np.linspace(0, 1, n); s = (.5 - .5 * np.cos(np.pi * e))[:, None] * .75 + e[:, None] * .25; cz = zt + .62 * (zb - zt); cr = rt + .06 * (rb - rt); r = (1 - s) ** 2 * rt + 2 * s * (1 - s) * cr + s ** 2 * rb; Z = (1 - s) ** 2 * zt + 2 * s * (1 - s) * cz + s ** 2 * zb; P = np.stack([x0 + r * np.cos(th), r * np.sin(th), Z], -1)
    # 体の面より内側の点を、いちばん近い面の外へ出してならす
    V, T = b.trunk.V, b.trunk.T; cc = V[T]; Nf = unit(np.cross(cc[:, 1] - cc[:, 0], cc[:, 2] - cc[:, 0])); near = cKDTree(cc.mean(1)); up = np.sign(np.median((Nf * (cc.mean(1) - [x0, 0, 0]) * [1, 1, 0]).sum(1))) or 1.
    for _ in range(6):
        _, j = near.query(P.reshape(-1, 3)); h = ((P.reshape(-1, 3) - cc[j].mean(1)) * Nf[j] * up).sum(1); m = np.clip(4.2 * mm - h, 0, 9 * mm).reshape(n, N); m = gaussian_filter(m, (1.2, 2), mode=("nearest", "wrap")); P = P + (Nf[j] * up).reshape(n, N, 3) * m[..., None]
    P = unfold(P, 1.8 * mm)
    L = np.cumsum(np.r_[np.zeros((1, N)), np.linalg.norm(np.diff(P, axis=0), axis=2)], 0); a = np.minimum(L, L[-1] - L) / mm; line = np.exp(-((a - 5.5) / .75) ** 2); base_ = C["sub"] * np.array([.97, .92, .93]); fold = 1 - .10 * np.exp(-((s - .45) / .22) ** 2); col = base_ * (fold * np.ones((n, N)))[..., None]; col = col + (np.minimum(col * 1.10, 1) - col) * ss(6.2, 5.2, a)[..., None]; col = col * (1 - .42 * line)[..., None]
    W = lambda V: (lambda t: {"Neck": t, "UpperChest": 1 - t})(ss(zc - 62 * mm, zc - 14 * mm, V[:, 2]) * .85); f.base.add(tube("Gown_Collar", P, 1.8 * mm, [mt["cloth"]], W=W, center=np.stack([np.full(n, x0), 0 * e, P[..., 2].mean(1)], 1), col=col, inner=.80)); trim = []
    # 宝石・薔薇・下げ飾り。front(y, z)：体の前の面の上の点
    def front(y, z, lift): h, _ = b.trunk.ray(np.array([[x0 + .4, y * mm, zc + z * mm]]), np.array([[-1., 0, 0]]), .6); h = float(h[0]); return np.array([(x0 + .4 - h if np.isfinite(h) else x0 + .05 * u) + lift * mm, y * mm, zc + z * mm])
    A, B = front(0, -56, 0), front(0, -112, 0); upv = unit(A - B); side = np.array([0, 1., 0]); nrm = unit(np.cross(side, upv)); c = front(0, -87, 0); c = c + nrm * (max(((P[-4:, [0, 1, 2, -1, -2]].reshape(-1, 3) - c) @ nrm).max(), 0) + 4 * mm); G = [gem(c, nrm, 37 * mm, 67 * mm, 11 * mm, C["gem"], True), gem(c - upv * 42 * mm - nrm * 3 * mm, nrm, 9 * mm, 19 * mm, 4 * mm, C["gem"], True)]
    leaf = lambda o, dr, l, w: G.append([(*petal(o, dr, nrm, l * mm, w * mm, 2.4 * mm)[:2], 1, None)])
    for sg in (1, -1):
        leaf(c + side * sg * 13 * mm - upv * 1 * mm - nrm * 3 * mm, unit(side * sg - upv * .05), 17, 9); leaf(c + side * sg * 9 * mm - upv * 15 * mm - nrm * 3 * mm, unit(side * sg * .55 - upv), 15, 8)
        o = front(sg * 25, -77, 0); o = o + nrm * (max(((P[-6:].reshape(-1, 3) - o) @ nrm)[np.linalg.norm(P[-6:].reshape(-1, 3) - o, axis=1) < 16 * mm].max(initial=0), 0) + 2.5 * mm); t = np.linspace(0, 1, 60); a_ = t * TAU * 2.4 * sg; rr = (9.2 * (1 - t) ** .8 + .6) * mm; trim.append((*rope_open(o + (np.cos(a_) * rr)[:, None] * side + (np.sin(a_) * rr)[:, None] * upv + nrm * (t[:, None] * 4.5 * mm), 1.9 * mm, taper=.2), 0)); dome = [(*petal(o - upv * 9 * mm - nrm * 1 * mm, upv, nrm, 18 * mm, 18 * mm, 5 * mm)[:2], 1, None)]; G.append(dome)
    G = [[(v, t, m_, np.ones((len(v), 3)) if cl is None else cl) for v, t, m_, cl in g] for g in G]; add_gems(f, "Gown_Brooch", G, mt, "UpperChest"); s_ = np.linspace(0, 1, 30)
    for sg in (1, -1):
        A0 = c + side * sg * 13 * mm - upv * 14 * mm - nrm * 5 * mm; a = math.radians(38) * sg; E = np.array([around(a, top["th"], top["P"][0][:, j]) for j in range(3)]); q_ = A0 + (E - A0) * s_[:, None]; h, _ = b.trunk.ray(q_ + nrm * .1 * u, np.broadcast_to(-nrm, q_.shape), .25 * u); q_ = q_ + nrm * np.where(np.isfinite(h), .1 * u - h + 2.0 * mm, 0)[:, None] * np.minimum(1, 6 * s_)[:, None]; trim.append((*rope_open(q_, 1.7 * mm, taper=0), 0))
    p = join("Gown_CollarTrim", trim, [mt["metal"]]); p.W = calm(b.transfer(p.V, 30)); f.base.add(p)


# ---------------------------------------------------------------- 腕
def sleeve(f, k, C, mt, sd, sg):
    """長い袖（手首にレース）と、二の腕の羽根飾り"""
    u, b = f.u, f.b; H = lambda n: b.rig.H[b.rig.i[f"{n}.{sd}"]]; a, e, h = H("UpperArm"), H("Forearm"), H("Hand"); tot = np.linalg.norm(h - a); el = np.linalg.norm(e - a) / tot; N = 48; s = np.linspace(.235, 1.0, 46); n = len(s)
    axis = lambda t: np.where((np.asarray(t) < el)[..., None], a + (e - a) * (np.asarray(t) / el)[..., None], e + (h - e) * ((np.asarray(t) - el) / (1 - el))[..., None])
    def frame(t): O = axis(t); T = unit(np.gradient(O, axis=0)); X = np.tile([0., 0, 1.], (len(O), 1)); X = unit(X - (X * T).sum(1)[:, None] * T); return O, T, X, np.cross(T, X)       # X は腕を下ろしたときの外側
    O, T, X, Y = frame(s); th, R = b.radii(b.arms, O, X, Y, N, .13 * u)
    for _ in range(4): R[1:-1] = (R[:-2] + 2 * R[1:-1] + R[2:]) / 4; R = smooth_ring(R, 1)
    wr = .0011 * u * np.sin(s * 95 + 1.3 * np.sin(s * 20))[:, None] * np.cos(th * 2 + s[:, None] * 5) * np.exp(-((s - el) / .13) ** 2)[:, None]; R = R + .0036 * u + wr + .0030 * u * (1 - ss(.235, .34, s))[:, None]; P = O[:, None] + X[:, None] * (R * np.cos(th))[..., None] + Y[:, None] * (R * np.sin(th))[..., None]; tw = b.transfer(O, 60)
    def arm(V):       # 肌と同じ割合で上腕・ひじ・前腕に付ける
        t = np.clip((V - a) @ unit(h - a) / tot, 0, 1.05); w = {q: np.interp(t, s, x) for q, x in tw.items() if x.max() > .01 and q.endswith(sd)}; z = sum(w.values()); return {q: x / np.maximum(z, 1e-9) for q, x in w.items()}
    sl = C["main"] * np.array([.985, .965, .985]); col = sl * (1 - .06 * np.exp(-((s - el) / .10) ** 2))[:, None, None] * np.ones((n, N, 1)); f.base.add(tube(f"Gown_Sleeve{sd}", P, .0018 * u, [mt["cloth"]], W=arm, center=O, col=col))
    # 手首のレース
    t = np.linspace(.952, 1.012, 8); O2, _, X2, Y2 = frame(np.r_[t]); r = around(th, th, R[-1]) + np.linspace(.0012, .0085, 8)[:, None] * u + .0016 * u * np.linspace(0, 1, 8)[:, None] * np.sin(th * 12); lace = .011 * np.abs(np.sin(th * 6)) ** .7; O3 = O2[:, None] + unit(h - e) * (np.linspace(0, 1, 8)[:, None] ** 2 * lace * u)[..., None]; Q = O3 + X2[:, None] * (r * np.cos(th))[..., None] + Y2[:, None] * (r * np.sin(th))[..., None]; ho = b.transfer(O2[-1:], 30); f.base.add(tube(f"Gown_Lace{sd}", Q, .0014 * u, [mt["cloth"]], W=arm, center=O2, col=C["main"] * np.ones((8, N, 1)) * (1 - .10 * (np.cos(th * 12) > .2))[None, :, None]))
    # 二の腕の飾り：上向きの羽根、下へ開く花びら、交差する銀の帯、宝石
    c = .30; Oc, Tc, Xc, Yc = frame(np.array([c - .01, c, c + .01])); o, ax, x, y = Oc[1], Tc[1], Xc[1], Yc[1]; rad = lambda t, g: float(around(g, th, R[np.argmin(abs(s - t))])); up, dn = [], []; W1 = lambda V: arm(o + 0 * V) if False else {q: np.full(len(V), v[0]) for q, v in arm(o[None]).items()}
    def leaf(g, base_t, L, w, lift, curl, th_=.0020, tip=1.): d = x * math.cos(g) + y * math.sin(g); r = rad(max(base_t, .24), g) + lift[0] * u; p0 = axis(np.array([base_t]))[0] + d * r; dr = unit(ax * tip + d * lift[1]); return petal(p0, dr, d, L * u, w * u, th_ * u, curl=curl)
    for g, L in ((0, .092), (.55, .078), (-.55, .078), (1.15, .066), (-1.15, .066), (1.85, .055), (-1.85, .055), (2.6, .048), (-2.6, .048)): up.append(leaf(g, c + .015, L, .032, (.0050 + .001 * (abs(g) < .3), .26), .10, tip=-1.))
    for g, L, w in ((0, .108, .058), (1.05, .098, .056), (-1.05, .098, .056), (2.1, .088, .054), (-2.1, .088, .054), (math.pi, .082, .054)): dn.append(leaf(g, c - .010, L, w, (.0035 + .0016 * (abs(g) < .3), .34), .16, .0022))
    def put(name, L, colr): V, T_, o_ = [], [], 0; K = []; [(V.append(v), T_.append(t_ + len(np.concatenate(V[:-1])) if len(V) > 1 else t_), K.append(q)) for v, t_, q in L]; p = Part(name, np.concatenate(V), np.concatenate(T_), [mt["cloth"]], col=colr(np.concatenate(K))); p.W = W1(p.V); f.base.add(p)
    put(f"Gown_ArmFeather{sd}", up, lambda q: C["main"] * (1 - .13 * (1 - ss(0, .5, q[:, :1])) - .05 * np.exp(-(q[:, 1:2] / .10) ** 2))); put(f"Gown_ArmPetal{sd}", dn, lambda q: C["main"] * (1 - ss(.35, 1, q[:, :1]) * np.array([.09, .085, .03]) - .05 * np.exp(-(q[:, 1:2] / .06) ** 2)))
    g = np.linspace(0, TAU, 60, endpoint=False); it = []
    for ph, am in ((0, .030), (math.pi, .030), (0, 0.)): t_ = c + am * np.cos(g + ph) - .003; r = around(g, th, R[np.argmin(abs(s - c))]) + .0105 * u; ring = axis(t_) + x * (r * np.cos(g))[:, None] + y * (r * np.sin(g))[:, None]; it.append((*rope_open(np.r_[ring, ring[:1]], (.0028 if am else .0020) * u, taper=0), 0))
    p = join(f"Gown_ArmBand{sd}", it, [mt["metal"]]); p.W = W1(p.V); f.base.add(p); d = unit(x); pos = o + d * (rad(c, 0.) + .0145 * u); add_gems(f, f"Gown_ArmGem{sd}", [gem(pos, d, .026 * u, .058 * u, .010 * u, C["gem"], True, up=ax)], mt, W1)


# ---------------------------------------------------------------- 靴
def heels(base, lift):
    """かかとを上げる。足首から先を下へ傾け、つま先の関節から先は床に沿わせる。lift: かかとの高さ m（素体の単位）"""
    r = base.rig; base.sole = dict(drop=0.); base.heel = lift
    if lift <= 0: return
    F, B = r.H[r.i["Foot.L"]], r.H[r.i["Toes.L"]]; L = math.hypot(B[0] - F[0], F[2] - B[2]); low = float(base.face.V[:, 2].min()); a0 = math.atan2(F[2] - B[2], B[0] - F[0]); ang = math.asin(min(.95, (F[2] - B[2] + lift) / L)) - a0; c, s = math.cos(ang), math.sin(ang)
    def turn(P): d = P - [F[0], 0, F[2]]; return np.stack([F[0] + d[:, 0] * c + d[:, 2] * s, P[:, 1], F[2] - d[:, 0] * s + d[:, 2] * c], 1)
    nb = turn(B[None])[0]; shift = nb - B; cache = {}
    def fn(P, part, b0):
        if part.name not in cache: g = lambda n: np.clip(sum((w for q, w in part.W.items() if q.startswith(n)), np.zeros(len(part.V))), 0, 1)[:, None]; cache[part.name] = g("Foot"), g("Toes")
        f_, t_ = cache[part.name]; return P + f_ * (turn(P) - P) + t_ * (P + shift - P)
    base.warp(fn); drop = -(float(base.face.V[:, 2].min()))
    for sd, sg in (("L", 1), ("R", -1)):
        for n, end in ((f"Foot.{sd}", "tail"), (f"Toes.{sd}", "head")): r.b[n][end] = (nb * [1, sg, 1]).tolist()
        r.b[f"Toes.{sd}"]["tail"] = (np.array(r.b[f"Toes.{sd}"]["tail"]) + shift).tolist()
    r.refresh(); base.sole = dict(drop=drop)


def shoe(f, k, C, mt, sd, sg):
    """パンプス：足の面を写した甲・細いかかと・底。足首に交差するひもと小さい羽"""
    u, b, base = f.u, f.b, f.base; r = base.rig; F, B = (r.H[r.i[f"{n}.{sd}"]] for n in ("Foot", "Toes")); P0 = b.P; foot = sum((b.W[:, i] for i, n in enumerate(b.names) if n in (f"Foot.{sd}", f"Toes.{sd}")), np.zeros(len(P0))); q = P0[foot > .6]; y0 = float((q[:, 1].max() + q[:, 1].min()) / 2); low = float(q[:, 2].min()); x0, x1 = float(q[:, 0].min()), float(q[:, 0].max()); ln = x1 - x0; tb = b.T[(foot[b.T] > .3).all(1)]; tree = Tree(P0, tb); th_ = .0032 * u; n, N = 34, 40
    # 前後の断面ごとに、足を外から測って甲の布を作る。口は、つま先寄りからかかとへ上がる
    xs = x0 - .004 * u + (ln + .016 * u) * (1 - np.cos(np.linspace(.10, math.pi - .06, n))) / 2; a = np.linspace(0, TAU, N, endpoint=False); O = np.zeros((n, 3)); O[:, 0] = xs; O[:, 1] = y0; mid = np.array([[(lambda s_: (s_[:, 2].max() + s_[:, 2].min()) / 2 if len(s_) else np.nan)(q[np.abs(q[:, 0] - x) < .010 * u])] for x in xs])[:, 0]; ok = np.isfinite(mid); mid = np.interp(xs, xs[ok], mid[ok]); O[:, 2] = np.minimum(mid, low + .045 * u + base.heel * np.clip((B[0] - xs) / (B[0] - x0), 0, 1)); Y, Z = np.tile([0, 1., 0], (n, 1)), np.tile([0, 0, 1.], (n, 1)); d = Y[:, None] * np.cos(a)[None, :, None] + Z[:, None] * np.sin(a)[None, :, None]; h, _ = tree.ray(O[:, None] + d * .12 * u, -d, .12 * u); R = np.where(np.isfinite(h), .12 * u - h, np.nan)
    for j in range(N): g = np.isfinite(R[:, j]); R[:, j] = np.interp(xs, xs[g], R[g, j]) if g.any() else .02 * u
    R = np.array([hull_radius(a, v) for v in R])
    for _ in range(3): R[1:-1] = (R[:-2] + 2 * R[1:-1] + R[2:]) / 4
    end = np.clip((x1 + .012 * u - xs) / (.030 * u), 0, 1) ** .5 * np.clip((xs - x0 + .0045 * u) / (.016 * u), 0, 1) ** .5; R = (R + th_) * np.maximum(end, .04)[:, None]; S = O[:, None] + d * R[..., None]; floor = np.interp(xs, [x0, B[0] - .02 * u, x1], [low + base.heel, low, low]) if False else None
    top = np.interp(xs, [x0, x0 + .16 * ln, x0 + .45 * ln, x0 + .66 * ln, x0 + .80 * ln, x1 + .02], [F[2] - .012 * u, F[2] - .020 * u, low + .56 * (F[2] - low), low + .44 * (F[2] - low), 9., 9.]); V, T = S.reshape(-1, 3), tris(grid_faces(n, N))[0]; V = np.r_[V, [S[0].mean(0), S[-1].mean(0)]]; j = np.arange(N); T = np.r_[T, np.stack([0 * j + n * N, (j + 1) % N, j], 1), np.stack([0 * j + n * N + 1, (n - 1) * N + j, (n - 1) * N + (j + 1) % N], 1)]; T = outward(V, T); from .wear_parts import cut, rim; Nn = normals(V, T); v, t, nn = cut(V, T, Nn, np.interp(V[:, 0], xs, top) - V[:, 2]); v, t, nn, _, _ = rim(v, t, nn, np.zeros(len(t), int), unit(nn), .0030 * u); t, = __import__("halo.make.wear_parts", fromlist=["drop_flat"]).drop_flat(v, t)
    W = lambda V: (lambda w: {f"Foot.{sd}": 1 - w, f"Toes.{sd}": w})(ss(B[0] - .012 * u, B[0] + .018 * u, V[:, 0])); wh = C["main"]; p = Part(f"Gown_Shoe{sd}", v, t, [mt["cloth"]], col=np.tile(wh, (len(v), 1))); p.W = W(v); base.add(p)
    s_ = base.face; c = s_.V[s_.T].mean(1); fw = sum((s_.W.get(n, 0) for n in (f"Foot.{sd}", f"Toes.{sd}")), np.zeros(len(s_.V)))[s_.T].min(1); m = (fw > .6) & (c[:, 2] < np.interp(c[:, 0], xs, top) - .011 * u); s_.T, s_.mat = s_.T[~m], s_.mat[~m]      # 靴に隠れる足は描かない（指とかかとが布を抜けて見えていた）。口の内側は 1.1 cm 残す
    # 底とかかと
    bot = np.interp(xs, xs, S[:, :, 2].min(1)); wy = np.ptp(S[:, :, 1], axis=1) / 2 * .86; cy = (S[:, :, 1].max(1) + S[:, :, 1].min(1)) / 2; g = np.linspace(0, TAU, 20, endpoint=False); sole = np.stack([np.stack([0 * g + xs[i], cy[i] + wy[i] * np.cos(g), bot[i] - .0010 * u + .0042 * u * np.sin(g)], 1) for i in range(1, n - 1)]); items = [(*solid(sole), 0)]; hz = np.linspace(0, 1, 12); hx = x0 + .020 * u; ztop = float(np.interp(hx, xs, bot)) + .010 * u; zlow = low - .006 * u; rx = np.interp(hz, [0, .25, .8, 1], [.024, .015, .0090, .0100]) * u; ry = np.interp(hz, [0, .25, .8, 1], [.022, .014, .0085, .0095]) * u; cx = hx + (.004 - .006 * hz) * u; ch = float(np.interp(hx, xs, cy)); items.append((*solid(np.stack([np.stack([cx[i] + rx[i] * np.cos(g), ch + ry[i] * np.sin(g), 0 * g + ztop + (zlow - ztop) * hz[i]], 1) for i in range(12)])), 0)); p = join(f"Gown_Sole{sd}", items, [mt["cloth"]]); p.col = np.tile(C["sub"] * .82, (len(p.V), 1)); p.W = W(p.V); base.add(p); base.sole["drop"] = max(base.sole["drop"], -zlow)
    # 足首のひも：2回交差して、後ろの羽で留める
    leg = Tree(P0, b.T[(P0[b.T][:, :, 2].max(1) < b.rig.H[b.rig.i[f"LowerLeg.{sd}"]][2] - .05 * u) & (P0[b.T][:, :, 1].mean(1) * sg > 0)]); it = []
    def wind(z0_, z1_, g0, g1, m=44): s = np.linspace(0, 1, m); g = g0 + (g1 - g0) * s; z = z0_ + (z1_ - z0_) * s; c = np.stack([F[0] + .010 * u * np.clip((F[2] - z) / (.05 * u), 0, 1) * 2, 0 * z + F[1], z], 1); d = np.stack([np.cos(g), np.sin(g), 0 * g], 1); h, _ = leg.ray(c + d * .14 * u, -d, .16 * u); r = np.where(np.isfinite(h), .14 * u - h, .035 * u); r = np.convolve(np.pad(r, 2, "edge"), np.ones(5) / 5, "valid"); return c + d * (r + .0022 * u)[:, None]
    zt = F[2] + .060 * u; zb = F[2] - .004 * u
    for s_ in (1, -1): it.append((*rope_open(wind(zb, zt, s_ * 1.35, s_ * (1.35 - 4.2)), .0030 * u, taper=0, flat=.45), 0))
    ring = wind(zt, zt, 0, TAU); it.append((*rope_open(ring, .0034 * u, taper=0, flat=.5), 0)); p = join(f"Gown_Strap{sd}", it, [mt["cloth"]]); p.col = np.tile(wh * .97, (len(p.V), 1)); lw = ss(F[2] - .01 * u, F[2] + .03 * u, p.V[:, 2]); p.W = {f"LowerLeg.{sd}": lw, f"Foot.{sd}": 1 - lw}; mend(p, move=.002 * u); base.add(p)
    from .wing import small_wing; o = np.array([F[0] - .010 * u, F[1] + sg * .034 * u, F[2] + .030 * u]); p = small_wing(f"Gown_AnkleWing{sd}", o, unit([-.55, sg * .45, .80]), unit([-.35, sg * .9, -.2]), .085 * u, C["main"], C["hem"]); p.mats = [mt["cloth"]]; p.W = {f"LowerLeg.{sd}": np.full(len(p.V), .8), f"Foot.{sd}": np.full(len(p.V), .2)}; base.add(p)


# ---------------------------------------------------------------- 隠れる肌
def hide(f, top):
    """布の下に完全に隠れる胴と腕の肌を外す。縁の内側は残す"""
    u, p = f.u, f.base.face; c = p.V[p.T].mean(1); a = np.arctan2(c[:, 1], c[:, 0] - f.x); arm = np.asarray(sum((w for n, w in p.W.items() if n.startswith(("UpperArm", "Forearm", "Elbow"))), np.zeros(len(p.V))))[p.T].min(1); z = c[:, 2]; m = (arm < .3) & (z < around(a, top["th"], top["z"]) - .022 * u) & (z > f.waist - .075 * u); b = f.b; rig = b.rig
    for sd, sg in (("L", 1), ("R", -1)): A, H = rig.H[rig.i[f"UpperArm.{sd}"]], rig.H[rig.i[f"Hand.{sd}"]]; t = (c - A) @ (H - A) / ((H - A) @ (H - A)); m |= (c[:, 1] * sg > 0) & (t > .29) & (t < .965) & (arm > .3)
    p.T, p.mat = p.T[~m], p.mat[~m]
    q = Material("Gown Shorts", (1, 1, 1), "cloth", vcol=True, ink=.6); hz = f.hip; s = f.b.copy("Gown_Shorts", [([lambda v: v[:, 2] - (hz - .085 * u), lambda v: f.waist - .02 * u - v[:, 2], lambda v: .20 * u - np.abs(v[:, 1])], 0)], .0030 * u, [q], pose=("Pose.hip", "Pose.knee")); s.col = np.tile(lin("#eceaf6"), (len(s.V), 1)); mend(s, hole=0., move=.006 * f.u); f.base.add(s)
