# Copyright (c) 2026 Lida
"""体の比率。目印（あご・肩・胸・くびれ・股・ひざ）の高さを、身長に対する割合で指定する。頭身・脚の長さを設定画に合わせるのに使う。
頭は形を保ったまま拡大し、腕は太さと手の大きさを保って長さだけ変える。骨・目印・表情・姿勢の補正も同じ写像で動く。"""
import numpy as np
from scipy.interpolate import PchipInterpolator
from ..core.geom import *
from .wear_pattern import measure, LIMB
MARKS = ("knee", "hip", "waist", "bust", "shoulder", "chin")


def family(rig, roots):
    """roots とその子孫の骨の名前"""
    own = set()
    for i, n in enumerate(rig.names):
        if n in roots or rig.p[i] >= 0 and rig.names[rig.p[i]] in own: own.add(n)
    return own


def needed(k): return any(k.get("at_" + n) is not None for n in MARKS) or any(k[n] != 1 for n in ("shoulder_width", "waist_width", "hip_width", "arm_length", "hand_scale"))


def fit(base, k):
    """k: spec の body。割合を書かなかった目印は、素体の値のまま"""
    m = dict(measure(base)); r = base.rig; top = m["top"]; H = lambda n: r.H[r.i[n]]
    new = {n: (k["at_" + n] * top if k.get("at_" + n) is not None else m[n]) for n in MARKS}; order = [new[n] for n in MARKS]
    if any(b - a < .02 * top for a, b in zip(order, order[1:])): raise ValueError("character.body: 目印の割合 at_ は knee < hip < waist < bust < shoulder < chin の順に、0.02 以上あけてください（" + "、".join(f"{n} {v / top:.3f}" for n, v in zip(MARKS, order)) + "）")
    hp = H("Head"); s = (top - new["chin"]) / (top - m["chin"]); hz = new["chin"] - s * (m["chin"] - hp[2]); ank = H("Foot.L")[2]
    if hz <= new["shoulder"]: raise ValueError(f"character.body: 頭を {s:.2f} 倍にすると、首の入る高さがありません。chin と shoulder の差を広げてください")
    a = [0, ank] + [m[n] for n in MARKS[:-1]] + [hp[2]]; b = [0, ank] + [new[n] for n in MARKS[:-1]] + [hz]; f = PchipInterpolator(a, b); e = float(f(a[-1]) - f(a[-1] - 1e-4)) * 1e4
    zmap = lambda z: np.where(z < 0, z, np.where(z > a[-1], b[-1] + (z - a[-1]) * e, f(np.clip(z, 0, a[-1]))))
    sw = k["shoulder_width"]; wy = PchipInterpolator([m["knee"], m["hip"], m["waist"], m["bust"], m["shoulder"], hp[2]], [1, k["hip_width"], k["waist_width"], (1 + sw) / 2, sw, 1.]); wx = PchipInterpolator([m["knee"], m["hip"], m["waist"], m["bust"], hp[2]], [1, (1 + k["hip_width"]) / 2, (1 + k["waist_width"]) / 2, 1, 1.]); cx = PchipInterpolator([m["knee"], m["hip"], m["bust"], m["shoulder"]], [m["x_knee"], m["x_hip"], m["x_bust"], m["x_shoulder"]])
    def body(P):
        z = np.clip(P[:, 2], m["knee"], hp[2]); c = cx(np.clip(z, m["knee"], m["shoulder"])); return np.stack([c + (P[:, 0] - c) * wx(z), P[:, 1] * wy(z), zmap(P[:, 2])], 1)
    h1 = body(hp[None])[0]; head = lambda P: h1 + s * (P - hp)
    sh, wr = H("UpperArm.L"), H("Hand.L"); s1 = body(sh[None])[0]; al, hs = k["arm_length"], k["hand_scale"]
    def arm(P):
        g = np.where(P[:, 1] >= 0, 1., -1.); Q = P * np.stack([0 * g + 1, g, 0 * g + 1], 1); d = Q - sh; w = ss(wr[1] - .012, wr[1] + .012, Q[:, 1])[:, None]; near = s1 + d * [1, al, 1]; o = s1 + (wr - sh) * [1, al, 1]; far = o + (Q - wr) * hs; R = near * (1 - w) + far * w; R[:, 1] *= g; return R
    HB, AB = family(r, {"Head"}), {n for n in r.names if n.startswith(LIMB)}
    weight = lambda p, names: np.clip(sum((w for n, w in p.W.items() if n in names), np.zeros(len(p.V))), 0, 1)
    cache = {}
    def fn(P, part, b0):
        if part.name not in cache: cache[part.name] = weight(part, HB)[:, None], weight(part, AB)[:, None]
        wh, wa = cache[part.name]; B = body(P); return B + wh * (head(P) - B) + wa * (arm(P) - B)
    base.warp(fn)
    for n, v in r.b.items():
        g = head if n in HB else arm if n in AB else body; v["head"], v["tail"] = (g(np.asarray(v[q], float)[None])[0].tolist() for q in ("head", "tail"))
    for n, c in (("Neck", "Head"),): r.b[n]["tail"] = list(r.b[c]["head"])
    r.refresh(); base.landmarks = {n: head(np.asarray(v, float)[None])[0] for n, v in base.landmarks.items()}; base.marks = None; base.height = float(max(p.V[:, 2].max() for p in base.parts.values()))
    return dict(head_scale=round(s, 3), heads=round(top / (top - new["chin"]), 2))
