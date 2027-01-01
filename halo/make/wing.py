# Copyright (c) 2026 Lida
"""羽。羽軸の線（付け根 → 手首 → 手の先）に、風切羽と雨おおいを1枚ずつ並べる。寸法は身長に対する割合。
build(base, k) → 部品の名前。骨は Wing1〜3.L/R（胸の子）。羽1枚は1本の骨と一緒に動くので、羽の形は崩れない"""
import math
import numpy as np
from scipy.interpolate import PchipInterpolator
from ..core.geom import *
from .jewel import petal
BONES = 3
# 左の羽（本人の左）。素体の高さ 1 に対する [前後 x, 左右 y, 高さ z]。x は背中の面から後ろへ
ARM = np.array([[-.004, .030, .735], [-.030, .085, .765], [-.060, .125, .815], [-.080, .150, .872], [-.100, .176, .893], [-.130, .217, .866], [-.160, .264, .790], [-.180, .312, .690]])
WRIST = 4
# 風切羽の先。付け根の側 → 外の順
TIP = np.array([[-.030, .070, .620], [-.055, .110, .590], [-.080, .150, .555], [-.100, .185, .515], [-.120, .212, .455], [-.135, .232, .380], [-.150, .250, .312], [-.165, .276, .268], [-.178, .302, .312], [-.186, .325, .395], [-.190, .339, .485]])


def _curve(P, n=None):
    s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))]; f = PchipInterpolator(s / s[-1], P); return f, s / s[-1]


def _feather(p, tip, up, w, th, fine, curl, rng):
    d = tip - p; L = np.linalg.norm(d); d = d / L; return petal(p, d, up, L, w, th, curl=curl + rng.uniform(-.006, .006), n=16 if fine else 10, m=9 if fine else 7, belly=.60, tip=2.1, cup=.12)


def build(base, k):
    if not k["on"]: return []
    H = base.height * k["size"]; r = base.rig; ch = r.H[r.i["UpperChest"]]; sh = r.H[r.i["UpperArm.L"]]; f = base.face; q = f.V[(np.abs(f.V[:, 2] - sh[2] + .03 * base.height) < .02 * base.height) & (np.abs(f.V[:, 1]) < .06 * base.height)]; back = float(q[:, 0].min()); dz = sh[2] - .770 * H; go = lambda P: np.asarray(P) * H + [back, 0, dz]
    arm, at = _curve(go(ARM)); tips, _ = _curve(go(TIP)); wr = at[WRIST]; sp = k["spread"]; C1, C2 = lin(k["color"]), lin(k["tip"]); rng = np.random.default_rng(5); V, T, col, seg, o = [], [], [], [], 0
    def nrm(p, tip, s): t = arm(min(1, s + .01)) - arm(max(0, s - .01)); n = np.cross(t, tip - p); return unit(n * (1 if n[0] >= 0 else -1))      # 前（内側）を向く
    def put(p, tip, up, w, th, s, fine, curl, tone, dark=1., tilt=7.):
        nonlocal o
        ax = unit(tip - p); g_ = math.radians(tilt) * (1 if up[0] >= 0 else -1); up = up * math.cos(g_) + np.cross(ax, up) * math.sin(g_)      # うろこのように少し傾けて重ねる（1枚ずつの縁の線が出る）
        v, t, a = _feather(p, tip, up, w, th, fine, curl, rng); g = np.clip(tone * ss(.25, 1, a[:, 0]), 0, 1)[:, None]; c = C1 * (1 - g) + C2 * g; c = c * (1 - np.array([.26, .27, .15]) * (1 - ss(.05, .55, a[:, :1])) - .05 * np.exp(-(a[:, 1:2] / .07) ** 2) - np.array([.24, .25, .13]) * ss(.62, 1, np.abs(a[:, 1:2])) - np.array([.16, .16, .08]) * ss(.93, 1, a[:, :1])) * dark; V.append(v); T.append(t + o); col.append(c); seg.append(np.full(len(v), s)); o += len(v)      # 重なりの下と縁を、薄い藤色に
    main = [];  N = 18
    for i in range(N):   # 風切羽：腕に沿って次列、手首から先に初列
        e = i / (N - 1); s = .10 + .86 * e ** .92; p = arm(s); tip = tips(e) + rng.normal(0, .0025, 3) * H; tip = p + (tip - p) * (1 + .12 * (sp - 1)); main.append((s, p, tip)); up = nrm(p, tip, s); w = (.044 + .010 * math.sin(math.pi * e)) * H; put(p - up * (.0022 * (i % 2)) * H, tip, up, w, .0016 * H, s, True, -.05, .95)
    f_tip = PchipInterpolator([m[0] for m in main], np.array([m[2] for m in main]))
    for side in (1, -1):       # 雨おおい：内側と外側に3列ずつ。外側は明るい
        for row, (n, L, w, lay) in enumerate(((13, .60, .058, .0052), (15, .42, .050, .0092), (18, .27, .040, .0132), (22, .145, .030, .0166))):
            for i in range(n):
                s = .035 + .945 * (i + .5 * (row % 2)) / n; p = arm(s); full = f_tip(np.clip(s, main[0][0], main[-1][0])) - p; up = nrm(p, p + full, s) * side; L_ = L * (1 - .25 * ss(wr, 1, s) * (row == 0)) * (.72 + .28 * ss(0, .25, s)); tip = p + full * L_ * rng.uniform(.94, 1.05) + up * .006 * H; put(p + up * (lay + .0010 * (i % 2)) * H, tip, up, w * H * (.8 + .2 * ss(0, .2, s)), .0015 * H, s, False, .03, .30 - .1 * row, 1. if side < 0 else .955 + .02 * row)
    # 腕：細い羽毛の盛り上がり。付け根と先で細い
    n, m = 40, 14; s = np.linspace(0, 1, n); P = arm(s); from .jewel import frames
    tt, X, Y = frames(P); rad = H * (.0125 + .0060 * np.exp(-((s - wr) / .22) ** 2)) * np.minimum(1, .25 + 6 * s) * (1 - .82 * ss(.72, 1, s)); a = np.linspace(0, 2 * np.pi, m, endpoint=False); from .wear_parts import solid
    v, t = solid(P[:, None] + rad[:, None, None] * (X[:, None] * np.cos(a)[None, :, None] + Y[:, None] * np.sin(a)[None, :, None])); V.append(v); T.append(t + o); col.append(np.tile(C1, (len(v), 1))); seg.append(np.r_[np.repeat(s, m), 0, 1])
    V, T, col, seg = map(np.concatenate, (V, T, col, seg)); new = []; J = [arm(x) for x in (0, wr * .55, wr, 1.)]; mat = Material("Wing", (1, 1, 1), "cloth", vcol=True, ink=.8, rim=.05)
    for sd, sg in (("L", 1), ("R", -1)):
        M = np.array([1, sg, 1]); par = "UpperChest"
        for i in range(BONES): r.b[f"Wing{i + 1}.{sd}"] = dict(head=(J[i] * M).tolist(), tail=(J[i + 1] * M).tolist(), parent=par); par = f"Wing{i + 1}.{sd}"
        w = chain_weights([f"Wing{i + 1}.{sd}" for i in range(BONES)], seg, [wr * .40, wr * .86, wr * 1.22]); p = Part(f"Wing{sd}", V * M, T if sg > 0 else T[:, ::-1], [mat], col=col, W=w); base.add(p); new.append(p.name)
    r.refresh(); return new


def small_wing(name, p, d, out, L, c1, c2, n=6, spread=74, width=.24):
    """小さい飾り羽。p: 付け根、d: いちばん長い羽の向き、out: 表の向き、L: 長さ m。羽は d から後ろへ扇に並ぶ"""
    d = unit(np.asarray(d, float)); out = unit(np.asarray(out, float) - np.dot(out, d) * d); s = np.cross(out, d); V, T, col, o = [], [], [], 0; s = s if s[0] <= 0 else -s; p = np.asarray(p, float)
    for row, (cnt, k, w, lift) in enumerate(((n, 1., width, 0.), (n - 1, .52, width * .85, .030), (n - 2, .30, width * .75, .052))):
        for sg in (1, -1) if row else (1,):
            for i in range(cnt):
                e = i / max(cnt - 1, 1); a = math.radians(spread * e ** .9 - 4 * row); q = d * math.cos(a) + s * math.sin(a); ln = L * k * (1 - .62 * e ** .85); v, t, b = petal(p + s * (.10 * e * L) - d * .02 * L * e + out * sg * (lift + .004 * (i % 2)) * L, q, out * sg, ln, w * L * (1 - .25 * e), .012 * L, curl=.05 * sg, n=10, m=7, belly=.5, tip=1.5, cup=.10, bend=s * .10 * (1 - e)); g = (.55 * ss(.2, 1, b[:, :1]) * (1 - .4 * row)); c = lin("#ffffff") * 0 + np.asarray(c1) * (1 - g) + np.asarray(c2) * g; c = c * (1 - .14 * (1 - ss(0, .4, b[:, :1])) - .05 * np.exp(-(b[:, 1:2] / .08) ** 2)); V.append(v); T.append(t + o); col.append(c); o += len(v)
    return Part(name, np.concatenate(V), np.concatenate(T), [Material("Small Wing", (1, 1, 1), "cloth", vcol=True, ink=.6)], col=np.concatenate(col))


def flap(rig, D, P, fps, amount=1., speed=1., strength=None):
    """待機の羽の動き：ゆっくり開閉し、先ほど遅れる。D・P を書き換えて返す"""
    if "Wing1.L" not in rig.i: return D, P
    F = D.shape[1]; t = np.arange(F) / fps * 2 * math.pi * .28 * speed; amp = np.ones(F) if strength is None else np.asarray(strength)
    for sd, sg in (("L", 1), ("R", -1)):
        i0 = rig.i["Wing1.L".replace("L", sd)]; par = rig.p[i0]
        for j in range(BONES):
            i = rig.i[f"Wing{j + 1}.{sd}"]; q = rig.p[i]; a = np.radians((2.6, 3.4, 4.6)[j]) * amount * amp * np.sin(t - .75 * j) * sg; b = np.radians((1.6, 1.4, 2.0)[j]) * amount * amp * np.sin(t - .75 * j + .5) * sg; c, s = np.cos(a), np.sin(a); z = 0 * a; o = z + 1; Rz = np.stack([np.stack([c, -s, z], -1), np.stack([s, c, z], -1), np.stack([z, z, o], -1)], -2); c, s = np.cos(b), np.sin(b); Rx = np.stack([np.stack([o, z, z], -1), np.stack([z, c, -s], -1), np.stack([z, s, c], -1)], -2)
            D[i] = D[q] @ Rz @ Rx; P[i] = P[q] + np.einsum("fij,j->fi", D[q], rig.H[i] - rig.H[q])
    return D, P
