# Copyright (c) 2026 Lida
"""寸法 → 素体の点の位置。大きな形（断面の表）→ 中くらいの形（盛り・くぼみ）→ 小さな形（指・くるぶし）の順に作る。頭は大きな形だけで、目・鼻・口は位置の目印だけ持つ。
座標は骨格の座標（正面 +X・左 +Y・上 +Z・m）。手足の長さ・太さは身長 H、頭は頭の高さ h に対する比で持つ。"""
from dataclasses import dataclass, asdict
import numpy as np
from scipy.interpolate import PchipInterpolator
from ..core.geom import ss, unit
from . import topo
from .topo import net


@dataclass
class Dims:
    """倍率は 1 が標準。頭身は髪を除いた頭頂〜顎先で数える"""
    height: float = 1.60      # 身長 m
    heads: float = 6.8        # 頭身
    legs: float = .492        # 股下（身長比）
    neck: float = 1.          # 首の長さ
    neck_r: float = 1.        # 首の太さ
    shoulder: float = 1.      # 肩幅
    chest: float = 1.         # 胸郭の幅・厚み
    waist: float = 1.
    hip: float = 1.
    bust: float = .6          # 胸のふくらみ 0〜1.3
    arm_len: float = 1.
    arm_r: float = 1.
    leg_r: float = 1.
    hand: float = 1.
    foot: float = 1.
    muscle: float = .25       # 筋肉の盛り 0〜1
    head_w: float = 1.        # 頭の幅
    jaw: float = 1.           # 顎の幅
    # ここから下は頭の目印だけに効く（形は halo-face が作る）
    eye: float = 1.           # 目の大きさ
    eye_h: float = 1.         # 目の縦の開き
    eye_y: float = 0.         # 目の高さ（頭の高さに対する比のずれ）
    nose: float = 1.          # 鼻先の出
    bridge: float = 1.        # 鼻の付け根のくぼみ。小さいほど鼻筋が高い
    lips: float = 1.          # 口もとの出
    # 横顔の大きな形（頭の形に効く）
    forehead: float = 1.      # 額の出
    chin: float = 1.          # あご先の出
    mouth: float = 1.         # 口の幅
    flow: int = 1             # 面の流れ（topo.Net の種類）。2 は筋肉と曲がり方に沿わせた流れ


PRESETS = {
    "standard": Dims(),
    "small": Dims(height=1.36, heads=5.2, legs=.455, neck=.85, neck_r=.93, shoulder=.86, chest=.95, waist=1.04, hip=.92, bust=.15, arm_len=.95, arm_r=.95, leg_r=.95, hand=.95, foot=.95, muscle=.1, eye=1.08, nose=.88, forehead=1.45, chin=.7),
    "tall": Dims(height=1.82, heads=7.6, legs=.50, neck=1.02, neck_r=1.14, shoulder=1.19, chest=1.17, waist=1.16, hip=.97, bust=0., arm_len=1.05, arm_r=1.2, leg_r=1.06, hand=1.1, foot=1.08, muscle=.9, jaw=1.14, eye=.86, eye_h=.82, nose=1.22, bridge=.6, forehead=.75, chin=1.4),
}


FAIR = (5, .1, 3)   # うなじと耳の下をならす段の数、膜の強さ、顎の下をならす回数
WEB = .70   # 指の股の幅を決める、付け根の横幅の割合


def tab(x, *rows):
    """表（1列目が位置）をなめらかにつなぐ"""
    a = np.array(rows, float); return PchipInterpolator(a[:, 0], a[:, 1:], axis=0)(np.clip(x, a[0, 0], a[-1, 0]))


# 流れ 2 の胴の段：列 0〜10 の高さ（股 0〜肩 1）。0・1 脚の付け根（後ろはお尻の付け根の線）、1〜4 お尻の囲み、4 腸骨の上の縁、
# 5・6 くびれ、7 肋骨の下の縁（中央が高い山形）、7.25 胸の下の線、8 は腕の穴の下
FLOW_Z = {0: (.055, .074, .126, .186, .214, .197, .127, .058, .025, .012, .015),
          1: (.123, .137, .184, .240, .268, .255, .172, .102, .066, .058, .064),
          2: (.206, .215, .250, .296, .317, .309, .232, .166, .133, .122, .124),
          3: (.293, .298, .324, .356, .371, .363, .295, .232, .199, .189, .187),
          4: (.380, .383, .400, .420, .429, .425, .365, .307, .276, .263, .257),
          5: (.467, .469, .476, .488, .496, .494, .463, .427, .407, .396, .390),
          6: (.548, .548, .551, .557, .563, .562, .554, .544, .537, .533, .531),
          7: (.632, .627, .614, .611, .615, .622, .624, .626, .628, .630, .630),
          7.25: (.700, .676, .664, .665, .675, .684, .690, .694, .698, .700, .700),
          7.5: (.758, .742, .731, .732, .739, .746, .751, .755, .758, .760, .760),
          7.75: (.812, .803, .795, .796, .799, .804, .809, .814, .816, .817, .817)}
# 同じ段の、列ごとの向き（度。0 前の中央、90 脇、180 後ろの中央）。胸の列 1 は胸骨の縁、列 4 はわきの中央の線。お尻の列 9 は仙骨の横、列 6 は大転子の後ろ
FLOW_A = {0: (0, 17, 36, 56, 73, 90, 113, 137, 157, 171, 180), 1: (0, 17, 36, 56, 73, 90, 112, 134, 155, 172, 180), 2: (0, 17, 36, 56, 73, 90, 112, 134, 155, 172, 180), 3: (0, 17, 36, 56, 73, 90, 112, 133, 154, 171.5, 180), 4: (0, 17, 36, 56, 73, 90, 111, 131, 152, 170, 180),
          5: (0, 17, 36, 56, 73, 90, 109, 128, 148, 165, 180), 6: (0, 16, 35, 55, 73, 90, 107, 125, 145, 163, 180), 7: (0, 13, 32, 53, 74, 90, 107, 124, 145, 163, 180), 7.25: (0, 9, 26, 49, 77, 92, 107, 124, 145, 163, 180), 7.5: (0, 8, 24, 47, 77, 92, 107, 124, 145, 163, 180), 7.75: (0, 9, 26, 48, 76, 91, 107, 124, 145, 163, 180)}


def pw(c, n): return np.sign(c) * np.abs(c) ** (2 / n)


class Shape:
    def __init__(s, d):
        s.d, s.N = d, net(int(d.flow)); H = s.H = d.height; h = s.h = H / d.heads; s.P = {}
        s.zc = H - h; s.zs = s.zc - .060 * H * d.neck * (.6 + .4 * 6.8 / d.heads); s.zk = d.legs * H; s.TL = s.zs - s.zk; s.cx = .004 * H   # 顎・肩・股の高さ、耳の線の前後
        s.J = {}; s.joints(); s.torso(); s.arms(); s.hands(); s.legs(); s.foot(); s.headform(); s.cage = s.fit()
        s.V = s.N.S @ s.cage; s.muscles(); s.V = s.even(s.V)

    # ---- 骨の位置 -------------------------------------------------------
    def joints(s):
        d, H, J = s.d, s.H, s.J; z = lambda t: s.zk + t * s.TL; r = lambda *p: np.array(p, float)
        J["Pelvis"] = r(-.002 * H, 0, z(.20)); J["Spine"] = r(-.010 * H, 0, z(.38)); J["Chest"] = r(-.012 * H, 0, z(.58)); J["UpperChest"] = r(-.016 * H, 0, z(.80)); J["Neck"] = r(-.016 * H, 0, z(1.10)); J["Head"] = r(s.cx - .10 * s.h, 0, s.zc + .10 * s.h)
        sj = .103 * H * d.shoulder; x = -.010 * H; J["Shoulder"] = r(-.004 * H, .020 * H, z(1.02)); J["UpperArm"] = r(x, sj, s.zs); ua, fa = .158 * H * d.arm_len, .138 * H * d.arm_len
        J["Forearm"] = J["UpperArm"] + r(-.001 * H, ua, 0); J["Hand"] = J["Forearm"] + r(.004 * H, fa, 0)
        hy = .0515 * H * (.5 + .5 * d.hip); J["UpperLeg"] = r(0, hy, z(.12)); J["Foot"] = r(-.014 * H, hy * .80, .046 * H * d.foot); J["LowerLeg"] = r(.003 * H, hy * .90, .046 * H * d.foot + .535 * (s.zk + .02 * H - .046 * H * d.foot))

    # ---- 胴 -------------------------------------------------------------
    def section(s, t):
        """股 0〜肩 1 の高さ t での 半幅・前・後ろ・角ばり（身長比）"""
        d = s.d; a = tab(t, (0, .092, .040, .060, 2.1), (.10, .100, .050, .068, 2.1), (.20, .0990, .055, .066, 2.1), (.32, .0885, .056, .052, 2.1), (.44, .0715, .052, .036, 2.1), (.52, .0675, .050, .034, 2.1), (.60, .0720, .051, .038, 2.1), (.70, .0805, .053, .047, 2.1), (.80, .0885, .0520, .056, 2.15), (.88, .0925, .0455, .061, 2.2), (.95, .092, .0385, .061, 2.2), (1.01, .089, .0290, .059, 2.2), (1.12, .070, .020, .051, 2.2)); k = np.stack([1 - ss(.10, .42, t), np.exp(-((np.asarray(t) - .47) / .11) ** 2), ss(.50, .72, t)], -1); k = k / k.sum(-1, keepdims=True); m = k @ [d.hip, d.waist, d.chest]; return a[..., 0] * m * s.H, a[..., 1] * (.4 + .6 * m) * s.H, a[..., 2] * (.4 + .6 * m) * s.H, a[..., 3]

    def body_point(s, t, a):
        w, f, b, n = s.section(t); c, q = np.cos(a), np.sin(a); return np.stack([np.where(c > 0, f, b) * pw(c, n) - .004 * s.H, w * pw(q, n), s.zk + t * s.TL], -1)

    def torso(s):
        P, H, d = s.P, s.H, s.d; A = np.array([0, 17, 36, 56, 73, 90, 107, 124, 145, 163, 180]) * np.pi / 180; c, q = np.cos(A), np.sin(A); wf, wb = np.maximum(c, 0) ** 2, np.maximum(-c, 0) ** 2; ws = q * q
        rows = [(.050, .285, .015), (.13, .345, .115), (.225, .40, .235), (.33, .46, .36), (.44, .52, .47), (.55, .595, .575), (.665, .68, .68), (.775, .765, .78), (.865, .835, .87)]
        for i, (f, m, b) in enumerate(rows):
            p = s.body_point(wf * f + ws * m + wb * b, A)
            for j in range(11): P["T", i, j] = p[j]
        if d.flow == 2:
            for i, t in FLOW_Z.items():
                p = s.body_point(np.array(t), np.radians(FLOW_A[i]))
                for j in range(11): P["T", i, j] = p[j]
            p = s.body_point(np.array([.862, .862, .866]), np.radians([0, 13, 33])); P.update({("T", 8, j): p[j] for j in range(3)})      # 胸の囲みの上の縁
        # 腕の穴の輪：胸・背中・肩先・脇へまたがる
        r = np.radians(np.arange(12) * 30.); U = s.J["UpperArm"]; rx, rz = .0345 * H * (.35 + .65 * d.arm_r), .0350 * H * (.35 + .65 * d.arm_r); y = U[1] - .012 * H + .003 * H * np.sin(r); y = np.maximum(y, 0)
        for m in range(12): P[topo.arm(0, m)] = np.array([U[0] - .002 * H + rx * np.cos(r[m]) * (1.12 if abs(np.cos(r[m])) > .4 else 1), y[m] - .006 * H * abs(np.cos(r[m])), U[2] - .001 * H + rz * np.sin(r[m]) - .003 * H * (np.sin(r[m]) < -.4)])
        # 首の輪
        lo, hi = s.J["Neck"], s.J["Head"]; nr = .0280 * H * d.neck_r * (.55 + .45 * 6.8 / d.heads); s.nr = nr; zt = lambda t: s.zk + t * s.TL
        def ring(cx, rx, ry, zf, zs, zb): return np.stack([cx + rx * np.where(c > 0, .95, 1.05) * c, ry * q, zf * wf + zs * ws + zb * wb], -1)
        top = ring(s.cx - .075 * s.h, nr * 1.05, nr * 1.0, s.zc + .032 * s.h, s.zc + .085 * s.h, s.zc + .165 * s.h); base = ring(-.013 * H, nr * 1.22, nr * 1.30, zt(1.045), zt(1.115), zt(1.165)); mid = ring((s.cx - .075 * s.h - .013 * H) / 2, nr * 1.04, nr * 1.02, (zt(1.045) + s.zc) / 2 - .004 * H, (zt(1.10) + s.zc) / 2 + .006 * H, (zt(1.165) + s.zc + .165 * s.h) / 2)
        for j in range(11): P["T", 14, j], P["T", 13, j], P["T", 12, j] = top[j], mid[j], base[j]
        # 胸の上・背の上（腕の穴の間）
        for i, tf, tb in ((9, .945, .955), (10, 1.012, 1.045)):
            for j in list(range(3)) + [8, 9, 10]:
                e = P["T", i, 3 if j < 3 else 7]; u = j / 3 if j < 3 else (10 - j) / 3; f = s.body_point(np.array(tf if j < 3 else tb), np.array(0. if j < 3 else np.pi)); k = u ** 2.4; P["T", i, j] = np.array([f[0] * (1 - k) + e[0] * k, e[1] * u * (1.04 - .04 * u), f[2] * (1 - u * u) + e[2] * u * u])
        for j in range(11):
            a, b = P["T", 10, j], P["T", 12, j]; side = q[j] ** 2; p = a * .46 + b * .54; p[2] -= side * .0035 * H; P["T", 11, j] = p + np.array([.004 * H * wf[j] - .002 * H * wb[j], 0, 0])
        # 股の帯
        k0, k4 = P["T", 0, 0], P["T", 0, 10]
        for i, (x, z) in enumerate(((.021, .013), (-.004, .000), (-.034, .007))):
            P["S", 0, i + 1] = np.array([x * H, 0, s.zk + z * H]); P["S", 1, i + 1] = np.array([x * H, .0080 * H, s.zk + (z - .004) * H])

    def blocks(s):
        """囲みの中の点：縁の (高さ, 向き) を段・列の間で補間して、体の面の上に置く。面から外れている縁（腕の穴）のずれは、内へ向けてなだらかに消す"""
        P, A = s.P, FLOW_A
        for R, C in topo.BLOCKS[s.N.kind].values():
            B = np.array([[P["T", r, c] for c in C] for r in R]); t = (B[..., 2] - s.zk) / s.TL; w, f, b, n = s.section(t); a0 = np.arcsin(np.clip(np.abs(B[..., 1]) / w, 0, 1) ** (n / 2)); a = np.where(B[..., 0] + .004 * s.H >= 0, a0, np.pi - a0)
            for i, r in enumerate(R): a[i] = np.radians([A[r][c] for c in C]) if r in A else a[i]
            Q = np.stack([t, a], -1); D = B - s.body_point(t, a)
            for k in range(1, len(topo.INSET)):
                for i in range(4):
                    for j in range(4):
                        key = topo.inset(R, C, k, i, j)
                        if key not in s.N.at: continue
                        u, v = np.interp(key[1], R, range(4)), np.interp(key[2], C, range(4)); i0, j0 = min(int(u), 2), min(int(v), 2); x, y = u - i0, v - j0; mix = lambda X: (X[i0, j0] * (1 - x) + X[i0 + 1, j0] * x) * (1 - y) + (X[i0, j0 + 1] * (1 - x) + X[i0 + 1, j0 + 1] * x) * y
                        q = mix(Q); P[key] = s.body_point(q[0], q[1]) + mix(D) * (1 - 1.6 * (1 - topo.INSET[k]))

    # ---- 腕と手 ---------------------------------------------------------
    def arms(s):
        P, H, J, d = s.P, s.H, s.J, s.d; a, e, w = J["UpperArm"], J["Forearm"], J["Hand"]; q = d.arm_r; L1, L2 = e[1] - a[1], w[1] - e[1]
        # (位置, 前後の半径, 上, 下, 中心の前後, 中心の上下) 身長比
        T = [(0, .10, .0312, .0325, .0310, -.001, 0), (0, .30, .0262, .0282, .0268, -.0004, 0), (0, .55, .0238, .0232, .0262, .0016, 0), (0, .75, .0216, .0206, .0236, .0006, 0), (0, .90, .0203, .0197, .0204, 0, 0), (1, .0, .0204, .0194, .0198, -.0008, 0), (1, .115, .0216, .0200, .0204, .0016, 0), (1, .27, .0220, .0200, .0212, .0004, 0), (1, .52, .0192, .0166, .0176, -.0008, 0), (1, .75, .0164, .0136, .0138, -.0002, 0), (1, .92, .0154, .0120, .0120, 0, 0), (1, 1.0, .0160, .0122, .0122, 0, 0)]
        for k, (g, u, rx, up, dn, cx, cz) in enumerate(T, 1):
            c = (a + (e - a) * u) if g == 0 else (e + (w - e) * u); g2 = .5 + .5 * q if k >= 10 else q; off = np.radians(15 * ss(6, 12, k)); r = np.radians(np.arange(12) * 30.) + off; z = np.sin(r); n = 2 + .25 * ss(9, 12, k); v = np.zeros((12, 3)); v[:, 0] = rx * pw(np.cos(r), n) * g2 * H; v[:, 2] = np.where(z > 0, up, dn) * pw(z, n) * g2 * H; v += c + np.array([cx, 0, cz]) * H; v[:, 1] += (.004 * H * z if k == 1 else 0)
            for m in range(12): P["A", k, m] = v[m]

    def tube(s, key, c, D, up, R, flat=1.):
        """指の輪6点。c 中心の列、D 進む向き、R 半径の列（甲側・横・腹側の比は flat）"""
        for k in range(len(c)):
            x = unit(D[k]); n = unit(up - x * (up @ x)); l = np.cross(n, x)
            for a in range(6): t = np.radians((150, 90, 30, -30, -90, -150)[a]); s.P[key(k, a)] = c[k] + R[k] * (np.cos(t) * l + np.sin(t) * n * flat)

    def hands(s):
        P, J, q = s.P, s.J, .5 + .5 * s.d.arm_r; H = s.H * s.d.hand; w = J["Hand"]; Y = np.array([0, 1., 0]); Z = np.array([0, 0, 1.])
        # 手のひら：u 0=親指側
        for k, y, x0, x1, up, dn in ((1, .0185, .0190, -.0180, .0108, .0125), (2, .0330, .0212, -.0200, .0096, .0108)):
            for u in range(6):
                t = u / 5; x = x0 + (x1 - x0) * t; e = np.sqrt(max(0, 1 - (2 * t - 1) ** 2 * .72))
                for sd in (0, 1): P["H", k, sd, u] = w + H * np.array([x, y + .003 * np.sin(np.pi * t), (up if sd == 0 else -dn) * e])
        # 指：付け根の横の位置・水かきの前後・太さ・長さ・開き
        s.F = [dict(x=.0170, y=.0535, r=.00500, L=.0480, a=4), dict(x=.0054, y=.0560, r=.00515, L=.0525, a=.5), dict(x=-.0062, y=.0535, r=.00490, L=.0490, a=-3), dict(x=-.0172, y=.0480, r=.00435, L=.0400, a=-8)]
        for f, g in enumerate(s.F):
            for a in range(3):
                for sd in (0, 1):
                    th = np.radians((150, 90, 30)[a] if sd == 0 else (-150, -90, -30)[a]); P["H", 4, sd, 3 * f + a] = w + H * np.array([g["x"] + (1 - a) * g["r"] * (1. if (f, a) in ((0, 0), (3, 2)) else WEB), g["y"] + (.0012 if a == 1 else 0) - (.003 if sd == 0 else 0), np.sin(th) * g["r"] * 1.12 - .0008]); P["H", 3, sd, 3 * f + a] = w + H * np.array([g["x"] * .98 + (1 - a) * g["r"] * 1.02, g["y"] - .0075, (.0068 if sd == 0 else -.0073) * (1 - .10 * abs(f - 1.3)) + (.0008 if a == 1 and sd == 0 else 0)])
        for sd in (0, 1):   # 5列→11列の間の点
            for c, t in ((1, 1), (2, 4), (3, 7)):
                for a in (0, 1): A = P["H", 2, sd, c + a]; B = P["H", 3, sd, t + 1 + a]; P["HQ", 3, sd, c, a] = A * .42 + B * .58 + (P["H", 2, sd, c + 1 - a] - A) * .16
        s.JF = {}
        for f, g in enumerate(s.F):
            a = np.radians(g["a"]); D = np.array([np.sin(a), np.cos(a), -.03]); D = unit(D); L, r = g["L"] * H, g["r"] * H; r0 = w + H * np.array([g["x"], g["y"], -.0008]); u = np.array([.19, .375, .46, .545, .665, .730, .800, .945]) * L; R = r * np.array([1.02, .97, .985, .985,   .95, .94, .92, .62]); c = r0 + D * u[:, None]; c[-1] = r0 + D * L * .955 - Z * r * .12; s.tube(lambda k, n: ("F", f, k + 1, n), c, np.repeat(D[None], 8, 0), Z, R)
            k0 = w + H * np.array([g["x"] * .97, g["y"] - .0075, .0002]); s.JF[f] = [k0, r0 + D * L * .46, r0 + D * L * .73, r0 + D * L]
        # 親指：手のひらの横から、前・下へ
        D = unit([.60, .76, -.25]); c0 = w + H * np.array([.0205, .0160, -.0030]); mcp = c0 + D * .0255 * H; ip = mcp + D * .0195 * H; tip = ip + D * .0185 * H; r = .0056 * H; up = unit([-.42, .10, .90]); c = [c0 + D * .0120 * H + up * .0012 * H, c0 + D * .0190 * H, mcp - D * .001 * H, mcp + D * .0065 * H, ip - D * .0045 * H, ip + D * .0010 * H, ip + D * .0060 * H, tip - D * .001 * H]; s.tube(lambda k, n: ("F", 4, k + 1, n), c, np.repeat(D[None], 8, 0), up, r * np.array([1.28, 1.20, 1.10, 1.02, .98, 1.0, .98, .64]))
        for n in range(6): P["F", 4, 1, n] = P["F", 4, 1, n] * .45 + (P[topo.finger(4, 0, n)] * .75 + c0 * .25 + D * .0085 * H) * .55; P["F", 4, 2, n] = P["F", 4, 2, n] * .75 + (P["F", 4, 1, n] + P["F", 4, 3, n]) * .125
        s.JF[4] = [w + H * np.array([.0095, .0085, -.0030]), mcp, ip, tip]; s.up_thumb = up

    # ---- 脚と足 ---------------------------------------------------------
    def legs(s):
        P, H, J, d = s.P, s.H, s.J, s.d; h, k, f = J["UpperLeg"] + [0, 0, .08 * s.TL], J["LowerLeg"], J["Foot"]; q = d.leg_r
        # (区間, 位置, 外, 内, 前, 後ろ, 中心の前後)
        T = [(0, .235, .0530, .0465, .0500, .0560, -.002), (0, .42, .0492, .0418, .0478, .0482, 0), (0, .62, .0438, .0372, .0438, .0418, .001), (0, .80, .0362, .0350, .0378, .0352, .0015), (0, .915, .0318, .0332, .0344, .0312, .001), (1, 0, .0304, .0318, .0328, .0302, .001), (1, .085, .0322, .0308, .0304, .0332, 0), (1, .24, .0342, .0340, .0276, .0408, -.001), (1, .46, .0282, .0312, .0246, .0352, -.001), (1, .72, .0202, .0206, .0204, .0222, 0), (1, .90, .0168, .0170, .0186, .0184, 0)]
        for i, (g, u, ro, ri, rf, rb, cx) in enumerate(T, 1):
            c = (h + (k - h) * u) if g == 0 else (k + (f - k) * u); r = np.radians(np.arange(12) * 30.); a, b = np.cos(r), np.sin(r); hq = (.5 + .5 * d.hip) if i == 1 else 1; m = q * (.65 + .35 * hq) if i < 3 else q; v = np.stack([np.where(b > 0, rf, rb) * b, np.where(a > 0, ro, ri) * a, 0 * a], -1) * H * m + c + np.array([cx * H, 0, 0])
            v[:, 1] = np.maximum(v[:, 1], .0045 * H); v[:, 2] += (.012 * H * a - .010 * H * np.maximum(-b, 0) if i == 1 else 0)
            if d.flow == 2 and i < 4: v[:, 2] -= (.017, .010, .004)[i - 1] * H * np.maximum(-b, 0)      # お尻の付け根の線の下で、輪が詰まらないように後ろを下げる
            for n in range(12): P["L", i, n] = v[n]
        for m in (0, 1, 2, 3, 4, 8, 9, 10, 11): k0 = topo.leg(0, m); a, b = P["T", 1, k0[2]], P["L", 1, m]; u = (P[k0][2] - b[2]) / (a[2] - b[2]); P[k0][:2] = P[k0][:2] * .35 + (b + (a - b) * u)[:2] * .65
        if d.flow == 2:      # 付け根の輪の間に足す輪。外は曲げの線と平行に、下るほど水平へ
            for m in range(12):
                a, b, c = P[topo.leg(0, m)], P["L", 1, m], P["L", 2, m]; up = P["T", 1, topo.leg(0, m)[2]] if topo.leg(0, m)[0] == "T" else a
                P["L", .5, m] = (-up + 9 * a + 9 * b - c) / 16 if up is not a else a * .45 + b * .55; P["L", 1.5, m] = (-a + 9 * b + 9 * c - P["L", 3, m]) / 16
            s.blocks()

    def foot(s):
        P, J = s.P, s.J; H = s.H * s.d.foot; f = J["Foot"]; x0, y0 = f[0], f[1]; toe_out = np.radians(6); R = lambda v: np.array([v[0] * np.cos(toe_out) - v[1] * np.sin(toe_out), v[0] * np.sin(toe_out) + v[1] * np.cos(toe_out), v[2]])
        # 甲の点(x,z)・かかと/裏の点(x,z)・外・内の半幅・15度のずらし・底の平らさ
        T = [(12, .0225, .0500, -.0205, .0450, .0195, .0190, 0, 2.), (13, .0340, .0405, -.0330, .0200, .0195, .0190, 5, 2.2), (14, .0480, .0345, -.0230, .0010, .0205, .0195, 9, 2.5), (15, .0670, .0275, .0180, .0010, .0235, .0220, 13, 2.7), (16, .0860, .0200, .0600, .0000, .0265, .0245, 15, 2.8)]
        for k, ax, az, bx, bz, ro, ri, off, n in T:
            r = np.radians(np.arange(12) * 30. + off); F, B = np.array([ax, 0, az]), np.array([bx, 0, bz]); c, u = (F + B) / 2, (F - B) / 2
            for m in range(12): b = pw(np.sin(r[m]), n if r[m] % (2 * np.pi) > np.pi else 2.); a = pw(np.cos(r[m]), 2 + (n - 2) * .5); v = c + u * b + np.array([0, (ro if a > 0 else ri) * a, 0]); P["L", k, m] = R(v * H) + np.array([x0, y0, 0])
        # 足指：外（小指）→内（親指）
        s.T = [dict(y=.0235, x=.0955, r=.0040, L=.0155), dict(y=.0145, x=.1000, r=.0043, L=.0185), dict(y=.0052, x=.1040, r=.0045, L=.0205), dict(y=-.0045, x=.1065, r=.0047, L=.0225), dict(y=-.0163, x=.1060, r=.0068, L=.0245)]
        for i, g in enumerate(s.T):
            r = g["r"]
            for a in (0, 1):
                y = g["y"] * 1.07 + (1 - 2 * a) * r * .76
                for sd in (0, 1): P["H", 9, sd, 2 * i + a] = R(H * np.array([g["x"] - (.004 if sd else 0), y, r * (1.85 if sd == 0 else .04)])) + [x0, y0, 0]
            for k, (u, up, q) in enumerate(((.35, 1.65, .90), (.72, 1.45, .98), (.97, .98, .72)), 1):
                for n in range(4): sd, a = (0, n) if n < 2 else (1, 3 - n); P["J", i, k, n] = R(H * np.array([g["x"] + g["L"] * u - (.0008 if sd else 0) * (k == 3), g["y"] * 1.07 + (1 - 2 * a) * r * q * .80 - .01 * g["L"] * u, r * (up if sd == 0 else .06 + .25 * (k == 3))])) + [x0, y0, 0]
        for sd in (0, 1):
            for c, t in ((1, 1), (3, 5)):
                for a in (0, 1): A = P["L", 16, (c + a) if sd == 0 else 11 - (c + a)]; B = P["H", 9, sd, t + 1 + a]; o = P["L", 16, (c + 1 - a) if sd == 0 else 11 - (c + 1 - a)]; P["HQ", 9, sd, c, a] = A * .42 + B * .58 + (o - A) * .16
        s.J["Toes"] = R(H * np.array([.088, 0, .008])) + [x0, y0, 0]; s.J["ToesEnd"] = R(H * np.array([.127, 0, .006])) + [x0, y0, 0]

    # ---- 頭 -------------------------------------------------------------
    def skull(s, z):
        """高さ z（顎先 0・頭頂 1）での 半幅・前・後ろ・角ばり（頭の高さ比）"""
        d = s.d; z = np.asarray(z, float); t = tab(z, (-.02, .105, .330, .10, 2.), (.0, .122, .350, .12, 2.), (.05, .162, .378, .15, 2.1), (.12, .210, .393, .21, 2.2), (.20, .254, .399, .31, 2.3), (.28, .292, .397, .40, 2.35), (.36, .317, .396, .46, 2.35), (.46, .334, .404, .490, 2.3), (.56, .340, .408, .500, 2.2)); u = np.maximum(1 - (np.maximum(z - .56, 0) / .44) ** 2.35, 0) ** (1 / 2.35); up = z > .56; j = 1 + (d.jaw - 1) * (1 - ss(.10, .42, z)); w = np.where(up, .340 * u, t[..., 0]) * d.head_w * j; f = np.where(up, -.046 + .454 * u, t[..., 1]); b = np.where(up, .046 + .454 * u, t[..., 2]); return w, f, b, np.where(up, 2 + .2 * u ** 4, t[..., 3])

    def face_point(s, a, z):
        """方位 a（前 0・後ろ π）と高さ z → 位置（頭の高さ比、耳の線が原点）"""
        w, f, b, n = s.skull(z); c, q = np.cos(a), np.sin(a); return np.stack([np.where(c > 0, f, b) * pw(c, n), w * pw(q, n), z], -1)

    def face_x(s, y, z):
        """正面から見た位置 (y,z) の顔の面の前後"""
        w, f, b, n = s.skull(z); return f * np.maximum(1 - np.minimum(np.abs(y) / w, .999) ** n, 1e-4) ** (1 / n)

    def azim(s, y, z): w, f, b, n = s.skull(z); return np.arcsin(np.minimum(np.abs(y) / w, .999) ** (n / 2))

    def eye_curve(s, th, grow=0., up=0., lo=0.):
        """目の縁。th 0=目尻・90=上・180=目頭（度）。戻り値 (y,z) 頭の高さ比"""
        d = s.d; t = np.cos(np.radians(th)); q = np.sin(np.radians(th)); w = .0850 * d.eye; y0, z0 = .1570, .335 + d.eye_y; ht, hb = .0620 * d.eye * d.eye_h, .0450 * d.eye * d.eye_h; tilt = .010 * t; arch = np.maximum(1 - np.abs(t - .08 * (1 - t * t)) ** 2.5, 0) ** .62
        return y0 + (w + grow) * t, z0 + tilt + np.where(q >= 0, (ht + up) * arch, -(hb + lo) * np.maximum(1 - np.abs(t) ** 2.4, 0) ** .75)

    def eyeball(s):
        d = s.d; y0, z0 = .1570, .335 + d.eye_y; p = lambda y, z: np.array([float(s.face_x(np.array(y), np.array(z))), y, z]); c = p(y0, z0); n = unit([1, .27, .02]); R = .150 * d.eye; return c - n * (R + .012), R, n

    def marks(s):
        """halo-face に渡す目印（骨格の座標・m）。形はまだ無いので、目と口の縁は頭の面の上に置く。鼻先だけは面より前"""
        from ..core.geom import Tree, tris
        d, h = s.d, s.h; tr = Tree(s.V, tris(s.N.F)[0]); O = np.array([s.cx, 0, s.zc]); mz, mw = .128, .066 * d.mouth
        def on(y, z): y, z = np.asarray(y, float) * h, np.asarray(z, float) * h + s.zc; p = np.stack([np.full(len(y), .5), y, z], 1); q, _ = tr.ray(p, np.broadcast_to([-1., 0, 0], p.shape)); return np.stack([.5 - q, y, z], 1)
        e = on(*s.eye_curve(np.arange(24) * 15.)); t = np.radians(90 - np.arange(16) * 22.5); c = np.cos(t); m = on(mw * c, mz + .0025 * c ** 2 + .0016 * np.sin(t)); f = lambda y, z: on([y], [z])[0]; mir = lambda a: a * [1, -1, 1]; nose = f(0, .232) + [.052 * d.nose * h, 0, 0]; chin = s.V[s.N.i(topo.head(0, 0))]; R = s.N.neck(); u = f(.157, .335 + d.eye_y); ear = O + np.array([0, .335 * d.head_w, .30]) * h
        return dict(eye_L=u, eye_R=mir(u), eye_rim_L=e, eye_rim_R=mir(e), mouth=f(0, mz), mouth_rim=m, nose=nose, nose_base=f(0, .203), nose_bridge=f(0, .345 + d.eye_y), chin=chin, crown=np.array([s.cx - .046 * h, 0, s.H]), head_center=O + np.array([-.046, 0, .56]) * h, eyeball_L=O + s.eb[0] * h, eyeball_radius=s.eb[1] * h, ear_L=ear, ear_R=mir(ear), neck_ring=s.V[R], neck_height=float(s.V[R][:, 2].mean()), profile=dict(bridge=d.bridge, lips=d.lips))

    def headform(s):
        """頭の大きな形：頭蓋・顔の前の面・顎。目鼻口は作らない"""
        P, h, d = s.P, s.h, s.d; s.eb = s.eyeball(); O = np.array([s.cx, 0, s.zc]); put = lambda k, v: P.__setitem__(k, np.asarray(v, float) * h + O)
        # 中心線 (高さ, 前後)。鼻は含めない
        fo, co = d.forehead - 1, d.chin - 1; cen = {1: (.040, .386 + .02 * co), 2: (.084, .391 + .02 * co), 3: (.126, .402 + .01 * co), 4: (.168, .407), 5: (.212, .408), 6: (.262, .404), 7: (.314, .399), 8: (.370, .405 + .008 * fo), 9: (.434, .416 + .020 * fo), 10: (.505, .423 + .026 * fo), 11: (.605, .421 + .022 * fo), 12: (.730, .393 + .010 * fo)}   # 鼻の付け根を基準に、額は前、あご先はほぼ同じ位置
        side = [None, .115, .150, .180, .205, .225, .250, .315, .385, .455, .520, .605, .725]; back = [None, .215, .255, .29, .32, .345, .37, .42, .47, .52, .575, .65, .735]; ycol = np.array([0, .040, .080, .125, .180, .232, .278]); acol = np.radians([0, 0, 0, 0, 0, 0, 0, 70, 86, 101, 116, 134, 156, 180]); D = {}; jw = d.jaw * d.head_w; jl = [(.340 + .02 * co, 0, .004), (.335 + .019 * co, .036, .006), (.319 + .015 * co, .070, .012), (.292 + .009 * co, .105, .022), (.252 + .003 * co, .140, .037), (.201, .167, .058), (.143, .190, .086), (.076, .199, .125), (.002, .194, .146), (-.064, .180, .160)]; jz = [q[2] for q in jl[7:]] + [(P["T", 14, j][2] - s.zc) / h for j in (7, 8, 9, 10)]   # 顎の線・首の上端の高さ（列 7〜13）
        for r in range(1, 13):
            for c in range(14):
                k = ss(0, 7, c); z = cen[r][0] * (1 - k) + side[r] * k if c <= 7 else side[r] + (back[r] - side[r]) * ss(8.5, 13, c)
                if r < 6 and c >= 7: z6 = side[6] + (back[6] - side[6]) * ss(8.5, 13, c); z = jz[c - 7] + (z6 - jz[c - 7]) * (r / 6) ** 1.05
                w = s.skull(z)[0]; y = ycol[c] * min(1, w / .30) if c < 7 else 0; D[r, c] = np.array([s.azim(y, z) if c < 7 else acol[c], z])
        for c in range(1, 8): x, _, z = jl[c]; z += .036 - .010 * c / 7; D[1, c] = np.array([s.azim_x(x + .014, z), z])
        free = [(r, c) for r in range(2, 12) for c in range(1, 8)]
        for _ in range(40):
            N = {(r, c): (D[r - 1, c] + D[r + 1, c] + D[r, c - 1] + D[r, c + 1]) / 4 for r, c in free}
            for k in free: D[k] = D[k] * .4 + N[k] * .6
        for (r, c), (a, z) in D.items(): v = s.face_point(np.array(a), np.array(z)); v[0] += (cen[r][1] - s.skull(cen[r][0])[1]) * np.exp(-(v[1] / .075) ** 2) if c < 8 else 0; put(("D", r, c), v)
        # 顎の線：顎先 → 角 → 耳の下
        
        for c, (x, y, z) in enumerate(jl): put(("D", 0, c), [x, y * jw, z])
        top = {j: P["T", 14, j] for j in range(11)}
        for c in range(8):
            a, b = P[topo.under(0, c)], top[c]
            for j in (1, 2):
                if ("B", j, c) in s.N.at: u = (.36, .72)[j - 1]; v = a + (b - a) * u; v[2] += (.018 * np.sin(np.pi * u)) * h * max(0, 1 - c / 6); P["B", j, c] = v
        # 頭頂
        q = {(i, j): (P[topo.crown(i, j)] - O) / h for i in range(8) for j in range(4) if topo.crown(i, j)[0] != "C"}; I = [(i, j) for i in range(1, 7) for j in range(3)]; ce = np.array([-.046, 0, .56]); ax = np.array([.454, .340 * d.head_w, .44])
        def dome(v): e = (v - ce) / ax; return ce + (v - ce) * ((e[0] ** 2 + e[1] ** 2) ** 1.175 + max(e[2], 0) ** 2.35) ** (-1 / 2.35)
        for i, j in I: v = q[0, j] * (1 - i / 7) + q[7, j] * i / 7; v[1] = q[i, 3][1] * j / 3; v[2] += .3; q[i, j] = dome(v)
        for _ in range(80):
            for i, j in I: g = q[i, j + 1]; k = q[i, j - 1] if j else g * [1, -1, 1]; q[i, j] = dome((q[i - 1, j] + q[i + 1, j] + g + k) / 4)
        for i, j in I: put(("C", i, j), q[i, j])

    def azim_x(s, x, z): w, f, b, n = s.skull(np.array(z)); r = min(abs(x) / float(f if x > 0 else b), .999); a = np.arccos(r ** (float(n) / 2)); return np.array(a if x > 0 else np.pi - a)

    # ---- 仕上げ ---------------------------------------------------------
    def fit(s):
        """細かくしてなめらかにしたとき、表の寸法を通るように元の点を外へ補う"""
        N = s.N; T = np.array([s.P[k] for k in N.name]); T[N.seam, 1] = 0; T = np.concatenate([T, T[~N.seam] * [1, -1, 1]]); s.relax(T, [("D", r, c) for r in (0, 1) for c in range(2, 7)] + [("D", 2, c) for c in (4, 5, 6)] + [("B", 1, c) for c in range(1, 7)], 2, .35); s.fair(T, [("D", r, c) for r in range(1, FAIR[0]) for c in range(8, 14)] + [("D", 0, c) for c in (7, 8, 9)] + [("D", r, 7) for r in (1, 2, 3)] + [("T", 14, c) for c in range(6, 11)], FAIR[1]); s.relax(T, [("B", j, c) for j in (1, 2) for c in range(8)] + [("T", 14, c) for c in range(3, 7)] + [("D", 0, c) for c in (5, 6, 7, 8)], FAIR[2], .5); s.fair(T, [("T", r, c) for r in (10, 11) for c in (0, 1, 2)])
        s.relax(T, [("A", 1, m) for m in (7, 8, 9, 10, 11)] + [("T", r, c) for r in (7, 8) for c in (3, 4, 5, 6, 7)], 2, .4); A = N.S[:N.n0]; C = T.copy()
        soft = np.where(N.valence0 == 4, 1., .5)[:, None]
        for _ in range(2): C += .8 * soft * (T - A @ C)
        s.target = T; C[np.flatnonzero(N.seam), 1] = 0; return C

    def fair(s, T, keys, mu=0.):
        """元の点のうち keys を、まわりの面と傾きまでなめらかにつながる位置へ解き直す（薄い板のたわみ）。mu を足すほど、張った膜に近づく"""
        from scipy.sparse import coo_matrix, diags
        from scipy.sparse.linalg import spsolve
        N = s.N; i = np.array([N.at[a] for a in keys if a in N.at]); u = np.unique(np.r_[i, N.mirror0[i]]); f = np.setdiff1d(np.arange(N.n0), u); E = np.concatenate([N.E0, N.E0[:, ::-1]]); A = coo_matrix((np.ones(len(E)), E.T), (N.n0,) * 2).tocsr(); L = diags(np.ones(N.n0)) - diags(1 / N.valence0) @ A; K = (L.T @ L + mu * (diags(N.valence0.astype(float)) - A) / 4).tocsr(); T[u] = spsolve(K[u][:, u].tocsc(), -(K[u][:, f] @ T[f]))

    def relax(s, T, keys, n, k):
        """元の点のうち keys だけを、隣の平均へ寄せる"""
        N = s.N; i = np.array([N.at[a] for a in keys if a in N.at]); E = np.concatenate([N.E0, N.E0[:, ::-1]]); on = np.zeros(N.n0, bool); on[i] = on[N.mirror0[i]] = True; E = E[on[E[:, 0]]]
        for _ in range(n): M = np.zeros_like(T); np.add.at(M, E[:, 0], T[E[:, 1]]); T[on] += k * (M[on] / N.valence0[on][:, None] - T[on])

    def even(s, V): M = V[s.N.mirror] * [1, -1, 1]; return (V + M) / 2

    def push(s, c, r, v, sel=None):
        """中心 c・広がり r（3方向）の丸い範囲を v だけ動かす。左右とも"""
        V = s.V; g = np.isin(s.N.group, sel) if sel is not None else None; ok = np.ones(len(V), bool)
        if sel is not None: ok[:] = False; ok[s.N.F[g].ravel()] = True
        for sg in (1, -1):
            k = np.array([1, sg, 1]); q = ((V - np.asarray(c) * k) / np.asarray(r)); w = np.exp(-(q * q).sum(1)) * ok
            if abs(np.asarray(c)[1]) < 1e-9: w = w * .5
            V += w[:, None] * np.asarray(v) * k

    def muscles(s):
        H, d, J = s.H, s.d, s.J; z = lambda t: s.zk + t * s.TL; m = d.muscle; T = ("torso_f", "torso_b"); f = lambda t: s.section(np.array(t))[1]; b = lambda t: -s.section(np.array(t))[2]
        # 胸
        if d.bust > 0: B = d.bust; s.push((f(.76), .046 * H * d.chest, z(.755)), (.05 * H, .034 * H, .036 * H), np.array([.034, .005, -.003]) * H * B, T); s.push((f(.72), .048 * H * d.chest, z(.715)), (.05 * H, .028 * H, .020 * H), np.array([.010, .002, -.002]) * H * B, T); s.push((f(.68), .044 * H * d.chest, z(.660)), (.05 * H, .032 * H, .012 * H), np.array([-.006, 0, .003]) * H * B, T); s.push((f(.76), 0, z(.76)), (.05 * H, .010 * H, .05 * H), np.array([-.007, 0, 0]) * H * B, T)
        s.push((f(.86), .050 * H * d.chest, z(.84)), (.05 * H, .040 * H, .035 * H), np.array([.010, 0, 0]) * H * m, T); s.push((f(.76), .045 * H, z(.725)), (.05 * H, .035 * H, .012 * H), np.array([-.004, 0, 0]) * H * max(m - .3, 0), T)
        # 鎖骨・胸骨の上のくぼみ・肩甲骨・背すじ・腰のくぼみ
        [s.push((f(tz), y * H * d.shoulder, z(tz)), (.03 * H, .014 * H, .0105 * H), np.array([a, 0, a * .35]) * H, T) for y, tz, a in ((.022, 1.036, .0016), (.040, 1.046, .0022), (.058, 1.060, .0024), (.076, 1.076, .0022))]; s.push((f(1.08), .050 * H, z(1.12)), (.03 * H, .024 * H, .010 * H), np.array([-.0040, 0, -.0015]) * H, T); s.push((f(.96), .072 * H * d.shoulder, z(.965)), (.03 * H, .016 * H, .020 * H), np.array([-.0035, 0, 0]) * H, T); s.push((f(1.05), 0, z(1.065)), (.03 * H, .009 * H, .010 * H), np.array([-.005, 0, 0]) * H, T)
        s.push((b(.90), .046 * H, z(.91)), (.04 * H, .018 * H, .034 * H), np.array([-.0050, 0, 0]) * H, T); s.push((b(.84) * .85, .066 * H, z(.815)), (.04 * H, .016 * H, .022 * H), np.array([-.0035, .0015, 0]) * H, T); s.push((-.024 * H, .088 * H * d.chest, z(.80)), (.03 * H, .03 * H, .040 * H), np.array([-.0015, .0045, 0]) * H, T); s.push((b(.95) * .8, .080 * H, z(1.0)), (.03 * H, .018 * H, .014 * H), np.array([.0025, 0, 0]) * H, T); s.push((b(.72), .040 * H, z(.68)), (.04 * H, .018 * H, .030 * H), np.array([.0015, 0, 0]) * H, T); s.push((b(.44), .026 * H, z(.44)), (.04 * H, .014 * H, .060 * H), np.array([-.0025, 0, 0]) * H, T); s.push((b(.6), 0, z(.60)), (.04 * H, .0085 * H, .115 * H), np.array([.0065, 0, 0]) * H, T)
        # 腹：中央の浅い溝・へそ、下腹のふくらみ、腰骨
        s.push((f(.55), 0, z(.56)), (.04 * H, .008 * H, .045 * H), np.array([-.0030, 0, 0]) * H, T); s.push((f(.40), 0, z(.415)), (.03 * H, .0055 * H, .006 * H), np.array([-.007, 0, 0]) * H, T); s.push((f(.25), 0, z(.24)), (.05 * H, .035 * H, .030 * H), np.array([.004, 0, 0]) * H, T); s.push((.036 * H, .066 * H * d.hip, z(.335)), (.03 * H, .018 * H, .016 * H), np.array([.0030, .0015, 0]) * H, T)
        # 尻
        G = T + ("leg_b",); s.push((-.060 * H, .046 * H, z(.085)), (.05 * H, .040 * H, .060 * H), np.array([-.015, .001, 0]) * H * (.6 + .4 * d.hip), G); s.push((-.060 * H, 0, z(.12)), (.05 * H, .0085 * H, .040 * H), np.array([.010, 0, 0]) * H, G); s.push((-.055 * H, .040 * H, z(-.055)), (.04 * H, .032 * H, .020 * H), np.array([.003, 0, 0]) * H, G)
        # 腕：三角筋・上腕・肘先
        A = ("arm_t", "arm_b"); a, e, w = J["UpperArm"], J["Forearm"], J["Hand"]; L = e[1] - a[1]; s.push(a + [0, .16 * L, .030 * H], (.035 * H, .034 * H, .03 * H), np.array([0, .002, .0040 + .005 * m]) * H, A + T); s.push(a + [.022 * H, .55 * L, 0], (.02 * H, .035 * H, .025 * H), np.array([.0015 + .006 * m, 0, 0]) * H, A); s.push(a + [-.022 * H, .42 * L, 0], (.02 * H, .038 * H, .025 * H), np.array([-.0015 - .005 * m, 0, 0]) * H, A); s.push(e + [-.020 * H, 0, 0], (.012 * H, .010 * H, .009 * H), np.array([-.0056, 0, 0]) * H, A); [s.push(e + [-.012 * H, .002 * H, zz * H], (.010 * H, .010 * H, .008 * H), np.array([.0014, 0, -zz * .10]) * H, A) for zz in (-.017, .017)]; s.push(w + [-.012 * H, -.008 * H, .010 * H], (.007 * H, .007 * H, .008 * H), np.array([-.0016, 0, .0032]) * H, A)
        # 脚：膝頭・膝裏・ふくらはぎ・すね・くるぶし
        Lg = ("leg_f", "leg_b", "foot_t"); k, t = J["LowerLeg"], J["Foot"]; r = .034 * H * d.leg_r; s.push(k + [r, -.001 * H, .010 * H], (.02 * H, .014 * H, .015 * H), np.array([.0058, 0, 0]) * H, Lg); [s.push(k + [r * .8, yy * H, .004 * H], (.012 * H, .008 * H, .020 * H), np.array([-.0028, 0, 0]) * H, Lg) for yy in (-.021, .021)]; s.push(k + [r, 0, -.018 * H], (.02 * H, .018 * H, .010 * H), np.array([-.0036, 0, 0]) * H, Lg); s.push(k + [r, 0, -.036 * H], (.02 * H, .010 * H, .010 * H), np.array([.0022, 0, 0]) * H, Lg); s.push(k + [-r, 0, .004 * H], (.02 * H, .012 * H, .022 * H), np.array([.0035, 0, 0]) * H, Lg)
        c = k + (t - k) * .25; s.push(c + [-.035 * H, .012 * H, .008 * H], (.03 * H, .016 * H, .045 * H), np.array([-.002 - .006 * m, .0015, 0]) * H, Lg); s.push(c + [-.035 * H, -.014 * H, -.008 * H], (.03 * H, .016 * H, .045 * H), np.array([-.002 - .006 * m, -.0015, 0]) * H, Lg); hp = J["UpperLeg"] + [0, 0, .08 * s.TL]; u = hp + (k - hp) * .80; s.push(u + [.02 * H, -.030 * H, 0], (.03 * H, .016 * H, .030 * H), np.array([.002, -.003, 0]) * H * (.4 + m), Lg); s.push(hp + (k - hp) * .5 + [.045 * H, .01 * H, 0], (.03 * H, .035 * H, .09 * H), np.array([.003 + .007 * m, 0, 0]) * H, Lg)
        fh = H * d.foot; s.push(t + [0, .020 * fh, .001 * fh], (.014 * fh, .012 * fh, .012 * fh), np.array([0, .0040, 0]) * fh, Lg); s.push(t + [.004 * fh, -.019 * fh, .006 * fh], (.014 * fh, .012 * fh, .012 * fh), np.array([0, -.0042, 0]) * fh, Lg); s.push(t + [-.020 * fh, 0, .012 * fh], (.012 * fh, .009 * fh, .02 * fh), np.array([-.0015, 0, 0]) * fh, Lg)
        s.push(t + [.035 * fh, -.022 * fh, -t[2]], (.026 * fh, .012 * fh, .010 * fh), np.array([0, .003, .0075]) * fh, ("foot_b", "foot_t"))
        # 顔の面：眼のくぼみ・頬骨・こめかみ（浅く）
        h = s.h; O = np.array([s.cx, 0, s.zc]); F_ = lambda y, zz, r, v: s.push(O + np.array([float(s.face_x(np.array(y), np.array(zz))), y, zz]) * h, np.array(r) * h, np.array(v) * h, ("head",)); F_(.150, .335 + d.eye_y, (.10, .085, .050), (-.012, 0, 0)); F_(.215, .235, (.10, .060, .045), (.004, .003, 0)); F_(.265, .43, (.10, .05, .08), (-.003, -.004, 0))
        # 首：前の左右の筋・のど
        n0, n1 = s.J["Neck"], s.J["Head"]; c = (n0 + n1) / 2; s.push((c[0] + s.nr * .85, .018 * H, z(1.085)), (.02 * H, .009 * H, .018 * H), np.array([.0025, 0, 0]) * H, T)

def build(d): return Shape(d)


def dims(name="standard", **kw): return Dims(**{**asdict(PRESETS[name]), **kw})
