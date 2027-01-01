# Copyright (c) 2026 Lida
"""頭の飾り：ティアラと額の鎖、左右の花、小さい羽。髪の面を測って、その上へ乗せる。寸法は頭の高さ（あご先〜頭頂）に対する割合。"""
import math
import numpy as np
from scipy.interpolate import PchipInterpolator
from ..core.geom import *
from .jewel import rope_open, scroll, petal, gem, bead
from .wear_pattern import measure
from .wing import small_wing
D = math.radians


class Head:
    """髪（無ければ頭）の外側の面。方位と仰角で点を取る"""
    def __init__(s, base):
        m = measure(base); s.C = np.array(m["head"], float); s.h = m["top"] - m["chin"]; V, T, o = [], [], 0
        for n in (base.face.name, "Halo_Hair"):
            if n in base.parts: p = base.parts[n]; V.append(p.V); T.append(p.T + o); o += len(p.V)
        s.t = Tree(np.concatenate(V), np.concatenate(T))
    def dir(s, a, e): a, e = np.broadcast_arrays(np.asarray(a, float), np.asarray(e, float)); return np.stack([np.cos(e) * np.cos(a), np.cos(e) * np.sin(a), np.sin(e)], -1)
    def r(s, a, e): d = s.dir(a, e); far = 1.2 * s.h; q, _ = s.t.ray(s.C + d * far, -d, far); return np.where(np.isfinite(q), far - q, .45 * s.h)
    def on(s, a, e, off=0., calm=9):
        """線に沿った面の上の点。calm: 房の凹凸をならす幅（外側の面を通す）"""
        a, e = np.broadcast_arrays(np.asarray(a, float), np.asarray(e, float)); r = s.r(a, e)
        if r.ndim and len(r) > calm > 1: k = calm // 2; q = np.pad(r, k, "edge"); q = np.array([q[i:i + calm].max() for i in range(len(r))]); q = np.pad(q, k, "edge"); r = np.array([q[i:i + calm].mean() for i in range(len(r))])
        return s.C + s.dir(a, e) * (r + off * s.h)[..., None]


def build(base, k):
    if not (k["tiara"] or k["flowers"] or k["head_wings"]): return []
    H = Head(base); h = H.h; new = []; silver, stone = lin(k["silver"]), lin(k["gem"]); metal = Material("Crown Silver", (1, 1, 1), "metal", vcol=True, ink=.55, gloss=.5, rim=.12); jewel = Material("Crown Gem", (1, 1, 1), "metal", vcol=True, ink=.55, gloss=1., rim=.3)
    def add(name, items, mats):
        """items: [(点, 三角, 材質番号, 色)]"""
        V, T, m, c, o = [], [], [], [], 0
        for v, t, i, q in items: V.append(v); T.append(t + o); m.append(np.full(len(t), i)); c.append(np.broadcast_to(q, (len(v), 3))); o += len(v)
        p = Part(name, np.concatenate(V), np.concatenate(T), mats, np.concatenate(m), col=np.concatenate(c).copy(), W={"Head": np.ones(o)}); base.add(p); new.append(name)
    if k["tiara"]:
        I = []; rope = lambda P, r, **q: I.append((*rope_open(P, r * h, **q), 1, silver)); stones = lambda G: I.extend((v, t, 1 if m else 0, silver if m else c) for v, t, m, c in G)
        EL = PchipInterpolator([0, 20, 45, 70, 88], [47, 45, 36, 22, 13]); a = np.radians(np.linspace(-86, 86, 90)); e = np.radians(EL(np.abs(np.degrees(a)))); band = H.on(a, e, .014, 13); rope(band, .0135, taper=.10); up = H.on(a, e + D(4.2), .012, 13); s = np.abs(np.degrees(a)) < 60; rope(up[s], .0085, taper=.2); at = lambda q, z, off=.014: H.on(np.array([D(q)]), np.array([D(float(EL(abs(q))) + z)]), off)[0]
        def curve(pts, r, off=.018, m=26, taper=.4):   # [(方位, バンドからの上下 度)] 左右対称
            q = np.array(pts, float); t = np.linspace(0, 1, len(q)); c = PchipInterpolator(t, q)(np.linspace(0, 1, m))
            for sg in (1, -1): x = np.abs(c[:, 0]); rope(H.on(np.radians(c[:, 0] * sg), np.radians(EL(x) + c[:, 1]), off, 7), r, taper=taper)
        curve([(9, 0), (13, 9), (20, 11), (25, 6), (22, 2), (18, 5)], .0085); curve([(24, 3), (31, 12), (38, 9), (38, 3), (33, 4)], .0080); curve([(39, 2), (44, 11), (52, 10), (54, 3), (49, 3)], .0075); curve([(30, 2), (36, 8), (42, 17)], .0070, taper=.6); curve([(48, 2), (54, 9), (57, 22)], .0085, taper=.7); curve([(55, 1), (61, 7), (62, 16)], .0065, taper=.7); curve([(58, 3), (70, 5), (82, 2)], .0070); curve([(60, -1), (72, -4), (84, -1)], .0060)
        n0 = unit(H.dir(0., D(24.))); c = at(0, 7, .036); stones(gem(c, n0, .150 * h, .140 * h, .050 * h, stone, True, shape="heart")); top = at(0, 7, .036) + np.array([0, 0, 1.]) * .128 * h - n0 * .012 * h; stones(gem(top, n0, .062 * h, .125 * h, .026 * h, stone, True))
        for q, z, w in ((19, 7, .040), (34, 6.5, .034), (50, 6, .030)):
            for sg in (1, -1): p = at(q * sg, z, .020); d = unit(H.dir(D(q * sg), D(float(EL(q)) - 14))); stones(gem(p, d, w * h, w * h * 1.15, .016 * h, stone * .9 + .1, True, shape="heart" if q == 19 else "diamond"))
        for sg in (1, -1): p = at(74 * sg, 0, .016); stones(gem(p, unit(H.dir(D(74 * sg), D(10))), .030 * h, .055 * h, .014 * h, stone, True))
        # 額の鎖：バンドから前髪の上へ、たるんで垂れる玉の列。まん中に宝石
        def chain(a0, e_mid, n, r):
            t = np.linspace(-1, 1, n); az = np.radians(a0 * t); e0 = float(EL(a0)) - 1; el = e_mid + (e0 - e_mid) * np.abs(t) ** 2.1; P = H.on(az, np.radians(el), .012, 5)
            for i, p in enumerate(P): I.append((*bead(p, r * h * (1. if i % 2 else .72)), 1, np.array([.93, .92, .96]) if i % 2 else silver))
            return P
        P1 = chain(24, 35.5, 31, .0085); P2 = chain(50, 21, 57, .0062); mid = [H.on(np.zeros(1), np.array([D(x)]), .014)[0] for x in np.linspace(43, 22, 7)]; [I.append((*bead(p, (.0085 if i % 2 else .006) * h), 1, silver)) for i, p in enumerate(mid)]
        stones(gem(H.on(np.zeros(1), np.array([D(35.)]), .020)[0], unit(H.dir(0., D(14.))), .030 * h, .032 * h, .014 * h, stone, True)); stones(gem(H.on(np.zeros(1), np.array([D(14.5)]), .022)[0], unit(H.dir(0., D(4.))), .062 * h, .112 * h, .024 * h, stone, True))
        for sg in (1, -1): i = 28 + sg * 15; p = P2[i] - np.array([0, 0, .030 * h]) + unit(P2[i] - H.C) * .004 * h; stones(gem(p, unit(P2[i] - H.C) * [1, 1, .2], .020 * h, .048 * h, .010 * h, stone, False))
        add("Crown_Tiara", I, [jewel, metal])
    for sd, sg in (("L", 1), ("R", -1)):
        o = H.on(np.array([D(77 * sg)]), np.array([D(9.)]), .035)[0]; out = unit([.42, sg * .90, .10]); side = unit(np.cross([0, 0, 1.], out)); upv = np.cross(out, side)
        if k["head_wings"]: b = H.on(np.array([D(88 * sg)]), np.array([D(12.)]), .020)[0]; p = small_wing(f"Crown_Wing{sd}", b, unit([-.42, sg * .30, 1.]), unit([.20, sg * 1., .05]), .50 * h, lin(k["wing"]), lin(k["wing_tip"]), n=7, spread=88, width=.21); p.W = {"Head": np.ones(len(p.V))}; base.add(p); new.append(p.name)
        if k["flowers"]:
            I = []; fc = lin(k["flower"]); cl = Material("Crown Flower", (1, 1, 1), "cloth", vcol=True, ink=.6); pearl = np.array([.93, .72, .62])
            for i in range(5):
                a = D(90 + 72 * i + 8); d = side * math.cos(a) * sg + upv * math.sin(a); v, t, q = petal(o + d * .012 * h, unit(d + out * .30), out, .165 * h, .125 * h, .008 * h, curl=-.10, belly=.50, tip=1.15, cup=.12); g = ss(0, .45, q[:, :1]); c = fc * (1 - (1 - g) * np.array([.05, .34, .30])); c = c * (1 - .08 * np.exp(-(q[:, 1:2] / .06) ** 2) * (q[:, :1] < .8)); I.append((v, t, 0, c))
            I += [(*bead(o + out * .030 * h, .014 * h), 0, pearl)] + [(*bead(o + (side * math.cos(D(60 * i)) + upv * math.sin(D(60 * i))) * .024 * h + out * .028 * h, .0095 * h), 0, pearl * [1., 1.08, 1.1]) for i in range(6)]; add(f"Crown_Flower{sd}", I, [cl])
    return new
