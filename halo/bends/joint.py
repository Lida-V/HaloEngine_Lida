# Copyright (c) 2026 Lida
"""関節の痩せ：曲げたときに、ひじ・肩・指などの太さが足りなくなる所を見つけて直す。

点は「2本の骨で動かした位置の平均」に置かれる。骨ごとに向きの違う物を平均すると短くなるので、芯から外への太さが縮む。
直す操作 thick は、芯の通り道は変えずに、芯からの向きだけを縮めずに回した位置へ点を置き直し、その差を曲げの補正（Pose.…）へ足す。
関節を中心に点ごと弧で回す方法は、離れた点まで大きく振られ、ひじの内側に穴の開いたホースの形になる（断面積だけ見ると合格する）。
    {"op": "thick", "part": 肌, "key": "Pose.elbow.L", "at": [関節], "r": 9, "amount": 0〜1}      key はその動きの補正の全部（45・90・120・145度…）を指す。"outer": true で、折れ目の内側は動かさない
曲げの補正を1つも持たない体（取り込んだモデルなど）でも、補正を新しく作り、自動で効くようにする。"""
import copy

import numpy as np
from scipy.spatial.transform import Rotation

from ..quality import pose as Q

HEAD = "Pose."
TIGHT = 2.       # 同じ関節のいちばん細い輪（肌）の、断面積の何倍までを体に沿う物とみなすか。ゆったりした袖は痩せに数えない【仮】
WIDE = 1.6       # 関節の太さ（芯からの距離の中央値）の何倍までを全部動かすか。2倍のこの値で0になる【仮】
NEED = "Forearm", "LowerLeg", "UpperArm", "UpperLeg", "Hand", "Foot", *(f"{f}{k}" for f in ("Thumb", "Index", "Middle", "Ring", "Little") for k in "123")


def rule(b):
    """姿勢 → 補正の量 の決まり。補正をまだ持たない体でも、骨の名前がそろっていれば標準の決まりを使う"""
    r = getattr(b, "rule", None) or getattr(b, "_drive", None)
    if r or not all(f"{n}.{s}" in b.rig.i for n in NEED for s in "LR"): return r
    from ..body import drive
    return drive


def amounts(b, D): r = rule(b); return r(b.rig, D) if r else {}


def limit(p, lim):
    """この姿勢で足りるとみなす断面積（元の形との比）。検査 M22・M23 と同じ。見ない姿勢は None"""
    return lim["area_max"] if p.top else lim["area90"] if p.unit == "度" and 80 <= abs(p.t) <= 95 and not p.twist else None


def rings(look, poses):
    """体に沿う部品の、関節ごとの切り口 [dict(joint, at, part, sec, area, face)]"""
    skin = copy.copy(look.skin); skin.A = {n: v for n, v in skin.A.items() if n in look.tp}      # 全部が物理で揺れる布は調べない
    S = Q.sections(look.tp, skin, look.rig, sorted({j for p in poses for j in p.joints})); thin = {}
    for s in S:
        k = s["joint"], s["at"]; a = s["area"] * (1e-3 if s["part"] == look.face else 1); thin[k] = min(thin.get(k, (np.inf, 0)), (a, s["area"]))      # 肌があれば肌、無ければいちばん細い物を基準にする
    out = []
    for s in S:
        if s["area"] > TIGHT * thin[s["joint"], s["at"]][1]: continue
        t = look.tp[s["part"]]; s["face"] = int(np.flatnonzero((t.G == int(s["sec"][0][0, 0])).any(1))[0]); out.append(s)
    return out


def find(look, pose, V, only=None):
    """曲げた形 V で、断面積が足りない輪 → 見つけた物の列（関節の場所ごと）。大きさは、足りない太さ（直径）mm"""
    lim = limit(pose, look.lim); out = {}
    if lim is None: return []
    from .find import PLACE
    B = {}
    for s in look.rings:
        n = s["part"]
        if s["joint"] not in pose.joints or n not in look.tp or only is not None and n not in only: continue
        if n not in B: t = look.tp[n]; B[n] = np.zeros((t.n, 3)); B[n][t.g] = V[n]
        a, c = Q.loop_area(s["sec"], B[n]); r = a / s["area"]
        if r >= lim: continue
        z = next((p for p, h in PLACE if s["joint"].startswith(h)), "ほか") + ("のひねり" if pose.twist else ""); out.setdefault((n, z), []).append((s["face"], 1128.4 * np.sqrt(s["area"]) * (np.sqrt(lim) - np.sqrt(r)), r, c, s["joint"]))
    return [dict(kind="痩せ", part=n, other=None, place=z, i=np.array([x[0] for x in L]), j=None, size=np.array([x[1] for x in L]), depth=np.array([x[1] for x in L]), x=np.array([x[3] for x in L]), ratio=np.array([x[2] for x in L]), joint=np.array([x[4] for x in L])) for (n, z), L in out.items()]


def motions(look, joint, pose):
    """関節 joint に、この姿勢で効く補正の動きの名前（Pose.elbow など）。ひねりのように、受ける補正が無ければ空"""
    if pose.twist: return []
    from ..body.fix import poses
    P, (bone, _, side) = poses(), joint.partition("."); out = []
    for k, w in pose.fix.items():
        n, _, s = k[len(HEAD):].partition(".")
        if k.startswith(HEAD) and s == side and w > .05 and n in P and P[n]["bone"] == bone and (g := HEAD + P[n]["group"]) not in out: out.append(g)
    return out


def ideas(look, t):
    """痩せた関節を直す案。左右は必ず同じだけ直す"""
    near, wide = [], []
    for i in t["poses"]:
        for q in look.found_now[i]:
            if (q["kind"], q["part"], q["other"], q["place"]) != t["key"]: continue
            for j in dict.fromkeys(q["joint"].tolist()):
                near += [(j.partition(".")[0], g) for g in motions(look, j, look.last[i])]
                b = j.partition(".")[0]
                if b[-1] in "23": wide += [(x, g) for x in (b[:-1] + str(int(b[-1]) - 1), b[:-1] + "3") for s in "LR" for g in motions(look, f"{x}.{s}", look.last[i])]      # 指は、前後の関節も同じ輪に効く
    near = list(dict.fromkeys(near)); wide = list(dict.fromkeys(near + wide)); part = t["key"][1]
    if not near: return []
    outer = False
    def one(n, b, g, s, a): return dict(op="thick", part=n, key=f"{g}.{s}", **(dict(outer=True) if outer else {}), at=[np.round(look.rig.H[look.rig.i[f"{b}.{s}"]], 4).tolist()], r=9., amount=a)
    def ops(J, a, worn=False, out=False):
        nonlocal outer; outer = out
        if not worn: return [one(part, b, g, s, a) | (dict(carry=True) if part == look.face else {}) for b, g in J for s in "LR"]      # 肌に載っている物は、肌と同じだけ動かす
        return [one(n, b, g, s, a) for b, g in J for n in look.tp if n == part or _crosses(look, n, b) for s in "LR"]      # ゆったりした服にも、服の重みで同じ計算をする
    over = any(n != part and _crosses(look, n, b) for b, _ in near for n in look.tp)
    return [(f"{part} の関節の太さを{a:.0%}戻す{w}", ops(J, a, worn, out)) for J, worn, out, w in ((near, False, False, ""), (near, False, True, "（折れ目の内側は動かさない）"), *([(near, True, False, "（着ている物も）")] if over else []), *([(wide, False, False, "（前後の関節も）")] if len(wide) > len(near) else [])) for a in (1., .75, .5, .35)]


def _crosses(look, n, bone):
    """部品 n が、関節 bone をまたいで付いているか（またぐ物だけが痩せる）"""
    if n not in look.skin.A: return False
    I, W = look.skin.A[n]; k = look.rig.i[f"{bone}.L"]; tip = np.zeros(len(look.rig.names), bool); tip[k] = True
    for c in range(k + 1, len(tip)): tip[c] = tip[c] or look.rig.p[c] >= 0 and tip[look.rig.p[c]]
    u = W[tip[I]].sum(0) if tip[I].any() else np.zeros(1); return bool(((u > .02) & (u < .98)).sum() > 8)


def lost(I, W, D, O):
    """芯からの向き O（点）を、骨 I の重み W で回したときに縮んだ分。回すだけなら長さは変わらないが、骨ごとに回した物を平均すると短くなる"""
    q = Rotation.from_matrix(D[I]).as_quat(); s = np.where((q @ q.T)[:, W.argmax(0)] < 0, -1., 1.) * W      # いちばん重い骨と同じ側へそろえる
    return Rotation.from_quat(s.T @ q).apply(O) - np.einsum("bn,bij,nj->ni", W, D[I], O)


def core(rig, bone, X):
    """点 X から、関節の前後の骨（親の付け根 → 関節 → 先）の芯までの向きと、芯のいちばん近い点"""
    q = rig.p[bone]
    while q >= 0 and "Bend" in rig.names[q]: q = rig.p[q]
    J = rig.H[bone]; best, far = None, np.inf
    for a, b in ((rig.H[q] if q >= 0 else J, J), (J, rig.T[bone])):
        d = b - a; t = np.clip(((X - a) @ d) / max(d @ d, 1e-12), 0, 1); c = a + t[:, None] * d; e = np.linalg.norm(X - c, axis=1)
        best = c if best is None else np.where((e < far)[:, None], c, best); far = np.minimum(far, e)
    return X - best


def _unfold(p, i, X, Y, d, Wi, I, D, P, H, times=6):
    """置き直すと裏返る面だけ、その点の動きを弱める。はじめから裏返っている面は見ない"""
    at = np.full(len(p.V), -1); at[i] = np.arange(len(i)); T = at[p.T]; T = T[(T >= 0).all(1)]
    if not len(T): return d
    def flat(V): return np.cross(V[T[:, 1]] - V[T[:, 0]], V[T[:, 2]] - V[T[:, 0]])
    turned = np.einsum("fij,fj->fi", np.einsum("bn,bij->nij", Wi, D[I])[T].mean(1), flat(X)); was = (flat(Y) * turned).sum(1) > 0; k = np.ones(len(i))
    for _ in range(times):
        bad = was & ((flat(Y + d * k[:, None]) * turned).sum(1) <= 0)
        if not bad.any(): break
        k[np.unique(T[bad])] *= .5
    return d * k[:, None]


def bend(b, p, q, w, g):
    """操作 thick を部品 p へ当てる。w は点ごとの効き"""
    from ..body import fix
    group, _, side = q["key"][len(HEAD):].partition("."); K = {n: x for n, x in fix.poses().items() if x["group"] == group and f"{x['bone']}.{side}" in b.rig.i}
    if not K: return
    I, W = Q.Skin({p.name: p}, b.rig).A[p.name]; keys = dict(p.keys); old = p.keys
    for n, x in K.items():
        bone = b.rig.i[f"{x['bone']}.{side}"]; tip = np.zeros(len(b.rig.names), bool); tip[bone] = True
        for c in range(bone + 1, len(tip)): tip[c] = tip[c] or b.rig.p[c] >= 0 and tip[b.rig.p[c]]
        D, P = b.rig.fk(fix.pose_G(b.rig, x, side=side), np.zeros((1, 3))); a = amounts(b, D); D, P = D[:, 0], P[:, 0]; name = f"{HEAD}{n}.{side}"; full = float(np.ravel(a.get(name, 0.))[0]); u = W[np.abs(D[I] - np.eye(3)).max((1, 2)) > 1e-6].sum(0); i = np.flatnonzero((u > 1e-4) & (u < 1 - 1e-4) & (w > 0))      # 動く骨と動かない骨の両方に付く点だけが痩せる
        if full < .2 or not len(i): continue
        X = p.V[i] + sum((np.asarray(old[k], float)[i] * float(np.ravel(v)[0]) for k, v in a.items() if k in old), 0.); Wi = W[:, i]; A = np.einsum("bn,bij->nij", Wi, D[I]); Y = sum(Wi[k][:, None] * ((X - b.rig.H[c]) @ D[c].T + P[c]) for k, c in enumerate(I)); O = core(b.rig, bone, X); r = np.linalg.norm(O, axis=1); mid = (u[i] > .2) & (u[i] < .8); d = lost(I, Wi, D, O) * np.clip(2 - r / (WIDE * np.median(r[mid] if mid.any() else r)), 0, 1)[:, None]      # 胸やお尻のように、芯から遠い所は動かさない
        k = q["amount"] * w[i]
        if q.get("outer"):      # 折れ目の内側（2本の骨にはさまれる側）ほど動かさない
            a0 = b.rig.T[bone] - b.rig.H[bone]; a0 = a0 / np.linalg.norm(a0); m = D[bone] @ a0 - a0; r = Y - P[bone]; z = np.clip((r @ m) / np.maximum(np.linalg.norm(r, axis=1) * np.linalg.norm(m), 1e-9) / .5 + .5, 0, 1); k = k * (1 - z * z * (3 - 2 * z))
        d = _unfold(p, i, X, Y, d * k[:, None], Wi, I, D, P, b.rig.H); d = np.linalg.solve(A, d[:, :, None])[:, :, 0] / full; z = np.array(keys.get(name, np.zeros((len(p.V), 3))), float); z[i] += d; keys[name] = z
    p.keys = keys
