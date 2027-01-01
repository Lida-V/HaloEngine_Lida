# Copyright (c) 2026 Lida
"""型紙の座標。髪と衣装の寸法は、標準の人台（DUMMY）の上の値として書く。素体の目印を測り、
素体 → 型紙 の写像で体を写し、型紙の上で仕立てて、逆の写像で素体へ戻す。素体の寸法・材質名・部品名には頼らない。
  with Fitting(base, body_map(base)) as b: … b.parts・b.rig・b.face は型紙の座標。b.add() した部品と骨は素体の座標で base に入る"""
import copy
import numpy as np
from scipy.interpolate import PchipInterpolator
from ..core.geom import *
LIMB = ("UpperArm", "Forearm", "Hand", "Elbow", "Thumb", "Index", "Middle", "Ring", "Little")
# 人台の目印 m。高さ z・胴の中心 x・左右 y・靴の x。この表の値の上に、衣装と髪の寸法を書く
DUMMY = dict(knee=0.5373, hip=0.8766, waist=1.0394, bust=1.143, shoulder=1.209, neck=1.2501, chin=1.2946, top=1.4994,
             x_ankle=0.0349, x_knee=0.06, x_hip=0.0662, x_bust=0.0713, x_shoulder=0.0561, x_neck=0.0401, y_shoulder=0.1265, y_elbow=0.3, y_wrist=0.5085,
             half_neck=0.0269, foot=(-.013, .096, .150), y_foot=.0375, head=(.045, 0., 1.395))


def skin_of(base):
    """胴と脚の肌（腕を除く。分かれた腰の部品も含む）→ (点, 三角)"""
    f = base.face; arm = np.asarray(sum((w for n, w in f.W.items() if n.startswith(LIMB)), np.zeros(len(f.V)))); V, T, o = [f.V], [f.T[arm[f.T].max(1) < .5]], len(f.V)
    for p in base.parts.values():
        if p is not f and not p.name.startswith("Halo_") and p.W and "Pelvis" in p.W: V.append(p.V); T.append(p.T + o); o += len(p.V)
    return np.concatenate(V), np.concatenate(T)


def measure(base):
    """素体の目印を、骨と断面から測る。名前は DUMMY と同じ。隠れる肌を外す前に1回だけ測って、base.marks に持つ"""
    if getattr(base, "marks", None) is None: base.marks = _measure(base)
    return base.marks


def _measure(base):
    r = base.rig; H = lambda n: r.H[r.i[n]]; V, T = skin_of(base); t = Tree(V, T); L = base.landmarks; h = float(base.face.V[:, 2].max()); m = dict(knee=H("LowerLeg.L")[2], hip=H("UpperLeg.L")[2], shoulder=H("UpperArm.L")[2], chin=L["chin"][2], top=h)
    def ray(x, z, d, far=.5): z = np.atleast_1d(z); o = np.stack([0 * z + x, 0 * z + 1e-4, z], 1); d = np.asarray(d, float); q, _ = t.ray(o + d * far, -d, far); return np.where(np.isfinite(q), far - q, np.nan)
    x0 = float((H("UpperLeg.L")[0] + H("UpperArm.L")[0]) / 2); z = np.linspace(m["hip"], m["chin"], 90); side = ray(x0, z, [0, 1, 0]); ch, sp = H("Chest")[2], H("Spine")[2]
    k = (z > sp) & (z < ch + .25 * (ch - sp)) & np.isfinite(side); wz = float(z[k][side[k].argmin()]) if k.any() and side[k].argmin() not in (0, k.sum() - 1) else sp + .86 * (ch - sp); m["waist"] = wz       # くびれ。面が無ければ背骨から
    q = V[np.unique(T)]; s = q[(np.abs(q[:, 1]) > .02 * h / 1.5) & (q[:, 2] > wz + .25 * (m["shoulder"] - wz)) & (q[:, 2] < m["shoulder"] - .15 * (m["shoulder"] - wz))]; m["bust"] = float(np.median(s[np.argsort(-s[:, 0])[:9], 2]))
    zn = np.linspace(m["shoulder"], m["chin"], 60); w = ray(H("Neck")[0], zn, [0, 1, 0]); w = np.where(np.isfinite(w), w, 9.); hn = float(np.min(w[zn > m["shoulder"] + .55 * (m["chin"] - m["shoulder"])])); m["half_neck"] = hn; m["neck"] = float(zn[np.flatnonzero(w > 1.55 * hn)[-1]] + .3 * (zn[1] - zn[0])) if (w > 1.55 * hn).any() else float(H("Neck")[2])
    mid = lambda z, x: x + (lambda a, b: (a - b) / 2 if np.isfinite(a) and np.isfinite(b) else 0.)(ray(x, z, [1, 0, 0])[0], ray(x, z, [-1, 0, 0])[0])
    m |= dict(x_ankle=H("Foot.L")[0], x_knee=H("LowerLeg.L")[0], x_hip=mid(m["hip"] + .006 * h, x0), x_bust=mid(m["bust"] - .012 * h, x0), x_shoulder=mid(m["shoulder"] - .006 * h, x0), x_neck=mid(m["neck"] + .3 * (m["chin"] - m["neck"]), H("Neck")[0]), y_shoulder=H("UpperArm.L")[1], y_elbow=H("Forearm.L")[1], y_wrist=H("Hand.L")[1])
    f = q[(q[:, 2] < H("Toes.L")[2] + .012 * h) & (q[:, 1] > 0)]; m["foot"] = (float(f[:, 0].min()), float(H("Toes.L")[0]), float(f[:, 0].max())) if len(f) > 20 else None; m["y_foot"] = float(np.ptp(f[:, 1]) / 2) if len(f) > 20 else None; m["y_foot_mid"] = float(f[:, 1].max() + f[:, 1].min()) / 2 if len(f) > 20 else None
    zc = L["chin"][2] + .49 * (h - L["chin"][2]); m["head"] = (float(L["head_center"][0]), 0., zc); return m


def smooth_line(a, b, out=None):
    """折れ線の目印 a → b の、なめらかで増え続ける写像と、その逆。out は両端の外側の傾き（無ければ端の区間と同じ）"""
    a, b = np.asarray(a, float), np.asarray(b, float); f = PchipInterpolator(a, b); s0, s1 = (b[1] - b[0]) / (a[1] - a[0]), (b[-1] - b[-2]) / (a[-1] - a[-2]); s0, s1 = (out, out) if out else (s0, s1); g = np.linspace(a[0], a[-1], 4001); h = f(g)
    return (lambda x: np.where(x < a[0], b[0] + (x - a[0]) * s0, np.where(x > a[-1], b[-1] + (x - a[-1]) * s1, f(np.clip(x, a[0], a[-1]))))), (lambda y: np.where(y < b[0], a[0] + (y - b[0]) / s0, np.where(y > b[-1], a[-1] + (y - b[-1]) / s1, np.interp(y, h, g))))


class body_map:
    """素体 ⇔ 型紙。高さは目印ごと、前後は体の中心線、左右は肩幅・腕の長さ・首の太さ、靴は足の長さと幅に合わせる"""
    def __init__(s, base):
        m, d = measure(base), DUMMY; s.m = m; s.k = k = m["top"] / d["top"]; Z = ("knee", "hip", "waist", "bust", "shoulder", "neck", "chin", "top"); s.z, s.zi = smooth_line([0, .165 * k] + [m[n] for n in Z], [0, .165] + [d[n] for n in Z])
        zz = [.135, .537, .877, 1.11, 1.20, 1.262]; n = ("ankle", "knee", "hip", "bust", "shoulder", "neck"); s.xc = PchipInterpolator(zz, [m["x_" + a] for a in n]); s.xd = PchipInterpolator(zz, [d["x_" + a] for a in n]); s.y, s.yi = smooth_line([0, m["half_neck"], m["y_shoulder"], m["y_elbow"], m["y_wrist"]], [0, d["half_neck"], d["y_shoulder"], d["y_elbow"], d["y_wrist"]]); s.kn = m["half_neck"] / d["half_neck"]
        s.feet = m["foot"] is not None
        if s.feet: s.fx, s.fxi = smooth_line(m["foot"], d["foot"], 1 / k); s.ky = m["y_foot"] / d["y_foot"]      # 足の外は、靴の厚みの分だけ
    def _mix(s, z):
        """高さ z（型紙）での、足と肩まわりの効き"""
        return 1 - ss(.045, .15, z) if s.feet else 0 * z, ss(1.05, 1.15, z)
    def _y(s, y, a, f): w = a * s.y(y) + (1 - a) * y / s.k; return w * (1 - f) + f * (.060 + (y - s.m["y_foot_mid"]) / s.ky) if s.feet else w
    def _x(s, x, y, z, f):
        """y・z は型紙の値。首のまわりだけ、首の太さの割合にする"""
        q = np.clip(z, .135, 1.262); n = ss(1.225, 1.262, z) * (1 - ss(.055, .11, np.abs(y))); w = s.xd(q) + (x - s.xc(q)) / (s.k * (1 - n) + s.kn * n); return w * (1 - f) + s.fx(x) * f if s.feet else w
    def to(s, V): V = np.asarray(V, float); z = s.z(V[..., 2]); f, a = s._mix(z); y = np.sign(V[..., 1]) * s._y(np.abs(V[..., 1]), a, f); return np.stack([s._x(V[..., 0], y, z, f), y, z], -1)
    def back(s, V):
        V = np.asarray(V, float); z = V[..., 2]; f, a = s._mix(z); sh = z.shape
        def solve(fn, t, lo, hi, it=28):   # 増え続ける写像の逆を二分法で（混合域のみ）
            lo, hi = np.full(t.shape, lo), np.full(t.shape, hi)
            for _ in range(it): c = (lo + hi) * .5; u = fn(c) < t; lo, hi = np.where(u, c, lo), np.where(u, hi, c)
            return (lo + hi) * .5
        # x 逆写像：f==0（足より上）は閉形式、f>0 のみ二分法
        tx, ty, tz, tf, ta = V[..., 0].ravel(), V[..., 1].ravel(), z.ravel(), np.broadcast_to(f, sh).ravel(), np.broadcast_to(a, sh).ravel()
        ay = np.abs(ty)
        q = np.clip(tz, .135, 1.262); nn = ss(1.225, 1.262, tz) * (1 - ss(.055, .11, ay)); ks = s.k * (1 - nn) + s.kn * nn
        rx = s.xc(q) + (tx - s.xd(q)) * ks
        if s.feet:
            mf = tf > 0
            if mf.any():
                if np.all(tf[mf] == 1): rx[mf] = s.fxi(tx[mf])
                else:
                    zf, yf, ff, xtf = tz[mf], ty[mf], tf[mf], tx[mf]
                    rx[mf] = solve(lambda x: s._x(x, yf, zf, ff), xtf, -1.5, 1.5)
        # y 逆写像：純粋領域は閉形式/直接補間、混合域のみ二分法
        ry = np.empty_like(ay)
        m0 = (ta == 0) & (tf == 0)
        m1 = (ta == 1) & (tf == 0)
        if m0.any(): ry[m0] = ay[m0] * s.k
        if m1.any(): ry[m1] = s.yi(ay[m1])
        m2 = ~(m0 | m1)
        if m2.any():
            am, fm, tm = ta[m2], tf[m2], ay[m2]
            ry[m2] = solve(lambda y: s._y(y, am, fm), tm, -.2, 1.5)
        return np.stack([rx.reshape(sh), (np.sign(ty) * ry).reshape(sh), s.zi(z)], -1)


class head_map:
    """頭 ⇔ 型紙。頭の中心と大きさだけの相似（髪の太さ・曲がりがゆがまない）"""
    def __init__(s, base):
        s.m = measure(base); s.C, s.D = np.array(s.m["head"]), np.array(DUMMY["head"]); s.k = (s.m["top"] - s.m["chin"]) / (DUMMY["top"] - DUMMY["chin"])
    def to(s, V): return s.D + (np.asarray(V, float) - s.C) / s.k
    def back(s, V): return s.C + (np.asarray(V, float) - s.D) * s.k


class Fitting:
    """型紙の座標に写した素体。足した部品と骨は、閉じるときに素体の座標へ戻す"""
    def __init__(s, base, map_):
        s.base, s.map, s.new, s.chains, s.info = base, map_, [], base.chains, base.info; s.parts = {}
        for n, p in base.parts.items(): q = copy.copy(p); q.V = map_.to(p.V); s.parts[n] = q
        s.face = s.parts[base.face.name]; s.rig = copy.copy(base.rig); s.rig.b = {n: dict(v, head=map_.to(v["head"]).tolist(), tail=map_.to(v["tail"]).tolist()) for n, v in base.rig.b.items()}; s.rig.refresh(); s.landmarks = {n: map_.to(v) for n, v in base.landmarks.items()}; s.old = set(s.rig.b)
    def add(s, part): s.parts[part.name] = part; s.new.append(part.name); return part
    def squash(s, pos):
        """小物が、体に合わせた伸び縮みでゆがまないための、左右と高さの割合（型紙で先に縮めておく）"""
        q = np.asarray(pos, float); e = .004; f = [np.linalg.norm(s.map.back(q + d) - s.map.back(q - d)) / (2 * e) for d in np.eye(3)[1:] * e]; return np.array([1., s.map.k / f[0], s.map.k / f[1]])
    def __enter__(s): return s
    def __exit__(s, err, *_):
        if err: return False
        B = s.base; seen = {}
        for n in list(B.parts):   # 外した面と部品を写す
            if n not in s.parts: B.parts.pop(n)
            elif s.parts[n].T is not B.parts[n].T: B.parts[n].T, B.parts[n].mat = s.parts[n].T, s.parts[n].mat
        for n in dict.fromkeys(s.new): s.parts[n].V = s.map.back(s.parts[n].V); B.add(s.parts[n])
        add = {n: dict(v, head=s.map.back(v["head"]).tolist(), tail=s.map.back(v["tail"]).tolist()) for n, v in s.rig.b.items() if n not in s.old}
        if add: B.rig.b.update(add); B.rig.refresh()
        return False
