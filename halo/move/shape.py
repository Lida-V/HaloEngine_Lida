# Copyright (c) 2026 Lida
"""体の寸法。靴底・胴と頭の太さ・手足の太さ・体重を、素体の面と骨から測る（骨格の単位）。
面の無い所（服に隠れて作られていない肌など）は、骨の長さと身長の割合で補い、補った項目を guessed に残す。"""
import numpy as np
from .tools import *
CORE = ("Pelvis", "Spine", "Chest", "UpperChest", "Neck", "Head")
# 節ごとの質量の割合（de Leva 1996、女性）と、水に対する重さ
RHO = 1.01


class Shape:
    """heel ball tip half ankle toe_z : 足首から見た靴底（前後・幅の半分）と、足首・指の付け根の高さ。out は前足部の中心が外へ寄る量
    drop pitch                       : かかとの高い靴で、底が休止の床より下がる量と、足が前へ下がっている角度（度）
    leg shin hip chest_w             : 股の高さ、すねの長さ、股関節の左右の半分、肩の半分
    trunk [(骨, 点, 点, 太さ)]        : 胴と頭（横に寝た棒の列。だ円の断面を表す）
    limb {骨: 太さ}                   : 手足の太さ
    volume {節: 体積}・top            : 体重と重心のための値"""
    def caps(s, D, P, rig):
        """胴と頭の棒の、いまの両端 [(名前, p (F,3), q (F,3), 太さ)]"""
        return [(n, P[rig.i[n]] + mv(D[rig.i[n]], a - rig.H[rig.i[n]]), P[rig.i[n]] + mv(D[rig.i[n]], b - rig.H[rig.i[n]]), r) for n, a, b, r in s.trunk]
    def mass(s, scale):
        """体重 kg。胴の面が無い素体では、脚の体積から見積もる（脚は体重の約 42%）"""
        v = sum(s.volume.values()) if not s.no_trunk else sum(x for n, x in s.volume.items() if "Leg" in n or "Foot" in n) / .4176; return RHO * 1000 * v * scale ** 3
    def report(s, scale):
        m = scale * 100; return dict(foot_cm=dict(heel=round(s.heel * m, 1), ball=round(s.ball * m, 1), tip=round(s.tip * m, 1), half_width=round(s.half * m, 1), ankle=round(s.ankle * m, 1), heel_lift_deg=round(s.pitch, 1)), leg_cm=round(s.leg * m, 1), mass_kg=round(s.mass(scale), 1), guessed=s.guessed)


def lost(p):
    """面を減らしたときに抜いた点の記録。その後で点の数が変わった部品では使わない"""
    q = getattr(p, "lost", None); return q if q and q["n"] == len(p.V) else None


def filled(p):
    """部品の点と重み。面を減らした服（sew/thin.py）では、抜いた点も、残した面の上から補う。太さは点の散らばりから測るので、補わないと服の面の数で寸法と動きが変わる"""
    q = lost(p)
    if not q: return p.V, p.W
    return np.concatenate([p.V, np.einsum("ij,ijx->ix", q["w"], p.V[q["at"]]) + q["off"]]), {n: np.concatenate([v, q["W"].get(n, np.zeros(len(q["at"])))]) for n, v in p.W.items()}


def points(base, skin=False):
    """面の点と、いちばん重みの大きい骨。補助の骨は元の骨へまとめ、揺れる骨（スカート）と髪の点は除く。skin: 肌だけ（服と靴を除く）"""
    swing = {b for c in base.chains for b in c["bones"]}; V, N = [], []
    for p in base.parts.values():
        if not p.W or p.name in getattr(base, "helpers", ()) or all(m.role == "hair" for m in p.mats) or skin and not any(m.role == "skin" for m in p.mats): continue
        P, W = filled(p); k = list(W); d = np.array(k, object)[np.argmax([W[n] for n in k], 0)]; far = np.array([n in swing for n in k]); m = ~far[np.argmax([W[n] for n in k], 0)]; V.append(P[m]); N.append(d[m])
    if not V: return np.zeros((0, 3)), np.zeros(0, object)
    N = np.concatenate(N); same = {}
    for n in set(N):
        b, sd = (n.split(".") + [""])[:2]; b = {"Axilla": "UpperChest", "KneeBend": "LowerLeg", "ElbowBend": "Forearm"}.get(b, b.split("Twist")[0]); q = b + ("." + sd if sd and b not in CORE else ""); same[n] = q
    return np.concatenate(V), np.array([same[n] for n in N], object)


def foot(s, rig, V, N, H, height, lift=0.):
    """靴（無ければ素足）の底。床に近い点の前後の端と幅を測る。かかとの高い靴は、底が休止の床（z=0）より下にあるので、その分 drop だけ体を持ち上げる。lift: かかとの高さ"""
    J = H("Toes.L"); A = H("Foot.L"); L = .13 * height; m = np.isin(N, ["Foot.L", "Toes.L"]); v = V[m] - A if m.any() else np.zeros((0, 3)); s.drop = s.pitch = 0.
    if len(v):
        z = v[:, 2] + A[2]; back = z[v[:, 0] < J[0] - A[0] - .3 * L]; fore = z[v[:, 0] > J[0] - A[0] - .3 * L]
        if len(back) and len(fore) and -z.min() > .010 * height / 1.5: s.drop = -float((back.min() + fore.min()) / 2) if back.min() - fore.min() < .008 * height / 1.5 else -float(fore.min())
    s.ankle, s.toe_z, s.ball = float(A[2] + s.drop), float(J[2] + s.drop), float(J[0] - A[0])
    if lift > 0: d = float(np.hypot(J[0] - A[0], A[2] - J[2])); h = float(A[2] - J[2]); s.pitch = float(np.degrees(np.arcsin(h / d) - np.arcsin(np.clip((h - lift) / d, -1, 1))))
    low = v[v[:, 2] < -s.ankle + .012 * height / 1.5] if len(v) else v
    if len(low) >= 12 and np.ptp(low[:, 0]) > .6 * L: x = low[:, 0]; s.heel, s.tip = float(x.min()), float(x.max()); w = low[np.abs(low[:, 0] - s.ball) < .12 * L]; s.half = float(np.ptp(w[:, 1]) / 2) if len(w) > 3 else .215 * L; s.out = float(np.clip((w[:, 1].max() + w[:, 1].min()) / 2, -.1 * L, .15 * L)) if len(w) > 3 else 0.
    else: s.heel = min(s.ball - .61 * L, -.25 * L); s.tip = max(s.heel + L, s.ball + .3 * L); s.half = .215 * L; s.out = 0.; s.guessed.append("足")
    s.ball = float(np.clip(s.ball, s.heel + .5 * (s.tip - s.heel), s.heel + .8 * (s.tip - s.heel))); s.half = float(np.clip(s.half, .15 * L, .32 * L))


def measure(rig, base=None):
    """素体から測る。base が無ければ骨だけから見積もる。当たりの太さと靴底は服・靴を含め、体重は肌だけで決める"""
    if base is None: return _measure(rig)
    s, b = _measure(rig, base), _measure(rig, base, True); s.volume, s.head, s.guessed, s.no_trunk = b.volume, b.head, s.guessed, "胴" in b.guessed
    from ..body.hands import thumbs
    s.thumbs = thumbs(base, rig); return s      # 拳・握りで、親指が指に触れる向き（人物ごと）。保存した動きの鍵にもなる


def _measure(rig, base=None, skin=False):
    s = Shape(); s.guessed = []; s.no_trunk = base is None; H = lambda n: rig.H[rig.i[n]]; V, N = points(base, skin) if base is not None else (np.zeros((0, 3)), np.zeros(0, object)); top = float(base.height) if base is not None else float(rig.T[rig.i["Head"]][2]); s.top = top
    s.hip = float((H("UpperLeg.L")[1] - H("UpperLeg.R")[1]) / 2); s.leg = float(H("UpperLeg.L")[2]); s.shin = float(np.linalg.norm(H("Foot.L") - H("LowerLeg.L"))); s.thigh = float(np.linalg.norm(H("LowerLeg.L") - H("UpperLeg.L"))); s.chest_w = float(H("UpperArm.L")[1]); foot(s, rig, V, N, H, top, float(getattr(base, "heel", 0.) or 0.))
    # 胴と頭：高さごとに、前後 x・左右 y の広がり
    c = V[np.isin(N, CORE)] if len(V) else V; t = top - H("Head")[2]; eye = float(base.landmarks["eye"][2]) if base is not None and "eye" in base.landmarks else H("Head")[2] + .25 * t; nx = lambda a, b, u: H(a) + (H(b) - H(a)) * u
    lv = [("Pelvis", nx("Pelvis", "UpperLeg.L", 1.) * [1, 0, 1], 1.45 * s.hip, 1.15 * s.hip), ("Pelvis", nx("Pelvis", "Spine", .7), 1.15 * s.hip, .95 * s.hip), ("Spine", nx("Spine", "Chest", .6), 1.0 * s.hip, .85 * s.hip), ("Chest", nx("Chest", "UpperChest", .6), .75 * s.chest_w, .60 * s.chest_w), ("UpperChest", nx("UpperChest", "Neck", .35), .88 * s.chest_w, .62 * s.chest_w)]; s.trunk, area, miss = [], {}, 0
    def section(z, wide, band=.010):
        for k in (1, 2, 3):
            v = c[np.abs(c[:, 2] - z) < band * k * top / 1.5] if len(c) else c
            if len(v) >= 16: x0, x1 = np.percentile(v[:, 0], [1, 99]); g = np.clip(((v[:, 0] - x0) / max(x1 - x0, 1e-6) * 8).astype(int), 0, 7); w = [np.abs(v[g == j, 1]).max() for j in range(8) if (g == j).any()]; y = np.percentile(w, 75); return (x0 + x1) / 2, (x1 - x0) / 2, y
        return None
    for n, p, by, bx in lv:
        q = section(p[2], by)
        if q is None or q[2] < .55 * by or q[1] < .5 * bx: q = (p[0], bx, by); miss += 1
        cx, a, b = q; b = min(b, 1.6 * by); r = min(a, b); s.trunk.append((n, np.array([cx - (a - r), -(b - r), p[2]]), np.array([cx + (a - r), b - r, p[2]]), float(r))); area[n] = np.pi * a * b
    if miss: s.guessed.append("胴")
    for z, up in ((eye, 0), (None, 1)):   # 顔の高さと、頭のてっぺんの丸み
        q = section(eye + (top - eye) * (.35 if up else 0), .5 * t); q = q or (H("Head")[0] + .1 * t, .5 * t, .42 * t); cx, a, b = q; b = max(b, .30 * t)
        if a < .95 * b: cx, a = cx + a - 1.1 * b, 1.1 * b   # 後ろの面が無い頭（髪に隠れる所を作っていない）は、前の端から奥行きを補う
        b = min(b, a); r = float(b); z0 = top - r if up else z; s.trunk.append(("Head", np.array([cx - (a - r), 0, z0]), np.array([cx + (a - r), 0, z0]), r)); s.head = (cx, a, b)
    # 手足：骨の軸からの距離
    s.limb = {}; thin = dict(UpperLeg=.088, LowerLeg=.058, UpperArm=.040, Forearm=.032, Hand=.020, Neck=.036); m2 = 0
    for n, e in (("UpperLeg", "LowerLeg"), ("LowerLeg", "Foot"), ("UpperArm", "Forearm"), ("Forearm", "Hand"), ("Neck", "Head")):
        sd = "" if n == "Neck" else ".L"; a, b = H(n + sd), H(e + sd); v = V[N == n + sd] if len(V) else V; L = np.linalg.norm(b - a); d = (b - a) / L; u = (v - a) @ d / L if len(v) else np.zeros(0); r = np.linalg.norm(v - a - ((v - a) @ d)[:, None] * d, axis=1) if len(v) else u; k = (u > .15) & (u < .85); ok = k.sum() >= 20; m2 += not ok; g = thin[n] * top / 1.5; s.limb[n] = float(np.clip(np.percentile(r[k], 60), .5 * g, 1.7 * g)) if ok else g
    s.limb["Hand"] = thin["Hand"] * top / 1.5; kn = V[np.isin(N, ["UpperLeg.L", "LowerLeg.L"])] if len(V) else V; kn = kn[np.abs(kn[:, 2] - H("LowerLeg.L")[2]) < .02 * top / 1.5] if len(kn) else kn; s.knee = float(np.clip(np.percentile(kn[:, 0] - H("LowerLeg.L")[0], 97), .02 * top, .06 * top)) if len(kn) > 6 else .037 * top
    if m2: s.guessed.append("手足")
    # 体積：断面を長さ方向に足す
    ln = lambda a, b: float(np.linalg.norm(H(b) - H(a))); A = [area["Pelvis"], area["Spine"], area["Chest"], area["UpperChest"]]; A2 = lambda n: np.pi * s.limb[n] ** 2; z = lambda n: float(H(n)[2]); hd = 4 / 3 * np.pi * s.head[1] * s.head[2] * (top - (float(base.landmarks["chin"][2]) if base is not None and "chin" in base.landmarks else z("Head"))) / 2
    s.volume = {"Head": hd + A2("Neck") * ln("Neck", "Head"), "UpperChest": A[3] * ln("UpperChest", "Neck") * .82, "Chest": (A[1] + A[2]) / 2 * ln("Chest", "UpperChest") + A[1] * ln("Spine", "Chest") * .5, "Pelvis": A[0] * (z("Spine") - s.leg) + A[1] * ln("Spine", "Chest") * .5}
    for sd in "LR": s.volume |= {f"UpperArm.{sd}": A2("UpperArm") * ln("UpperArm.L", "Forearm.L"), f"Forearm.{sd}": A2("Forearm") * ln("Forearm.L", "Hand.L") + 1.6 * A2("Hand") * .12 * top, f"UpperLeg.{sd}": A2("UpperLeg") * s.thigh, f"LowerLeg.{sd}": A2("LowerLeg") * s.shin, f"Foot.{sd}": (s.tip - s.heel) * 2 * s.half * .45 * min(s.ankle, .06 * top) * 1.1}
    return s


def across(sh, sd, x):
    """靴底の前後 x の所の、左右の中心"""
    return (1 if sd == "L" else -1) * sh.out * np.clip((x - sh.heel) / (sh.ball - sh.heel), 0, 1.3)


def of(rig):
    """この骨格の寸法。solve に素体を渡していれば測った値、無ければ骨からの見積もり"""
    if getattr(rig, "shape", None) is None: rig.shape = measure(rig)
    return rig.shape


def stand(rig):
    """まっすぐ立つときに腰を下げる量（ひざを軽くゆるめる）。かかとの高い靴では、底の厚みの分だけ上がるので負にもなる"""
    H = lambda n: rig.H[rig.i[n]]; a, k, f = H("UpperLeg.L"), H("LowerLeg.L"), H("Foot.L"); L = (np.linalg.norm(k - a) + np.linalg.norm(f - k)) * .9955; return float(max(a[2] - f[2] - np.sqrt(max(L * L - ((f - a)[:2] ** 2).sum(), 1e-9)), 0.) - of(rig).drop)
