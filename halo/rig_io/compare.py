# Copyright (c) 2026 Lida
"""確かめる姿勢と、元の人物との比べ方。

    P = compare.poses(base)      {名前: 骨の回転}：ひじ・ひざ・手首のひねり・指・腕の上げ下げ・しゃがむ
    r = compare.gap(a, b)      部品ごとの点の差 → 最大・99%・平均 mm、いちばん離れた部品"""
import numpy as np

from ..core.geom import unit
from . import figure as F, standard as S


def poses(base):
    """{名前: {骨: (1,3,3)}}。回転は休止の体の軸（前+X・左+Y・上+Z）で、左右は鏡"""
    from ..body.rig import rot
    rig = base.rig; two = lambda b, ax, d: {f"{b}.{s}": (np.asarray(ax, float) * ([1, 1, 1] if s == "L" else [-1, 1, -1]), d) for s in S.SIDES}; dirs = {s: unit(rig.H[rig.i[f"Hand.{s}"]] - rig.H[rig.i[f"Forearm.{s}"]]) for s in S.SIDES}; thigh = {s: unit(rig.H[rig.i[f"LowerLeg.{s}"]] - rig.H[rig.i[f"UpperLeg.{s}"]]) for s in S.SIDES}; arm = {s: unit(rig.H[rig.i[f"Forearm.{s}"]] - rig.H[rig.i[f"UpperArm.{s}"]]) for s in S.SIDES}
    def fold(steps):
        """[{骨: (軸, 度)}] を、親の回転に重ねて組む"""
        o = {}
        for q in steps:
            for b, (ax, d) in q.items():
                up = b
                while up is not None and up not in o: up = rig.b[up]["parent"]
                o[b] = (o[up] if up else np.eye(3)) @ rot(ax, d)
        return {k: v[None] for k, v in o.items()}
    from ..body.fix import finger_axis
    fist = lambda d: [{f"{f}{k}.{s}": (finger_axis(rig, f, 1 if s == "L" else -1, k), d * (.45 if f == "Thumb" else (.9, 1., .7)[k - 1])) for f in S.FINGER for s in S.SIDES if f"{f}{k}.{s}" in rig.i} for k in (1, 2, 3)]
    down = two("UpperArm", (-1, 0, 0), 65.); elbow = two("Forearm", (0, 0, -1), 90.); twist = {f"Hand.{s}": (dirs[s] * (1 if s == "L" else -1), 70.) for s in S.SIDES}; roll = {f"UpperArm.{s}": (arm[s] * (1 if s == "L" else -1), 60.) for s in S.SIDES}; spin = {f"UpperLeg.{s}": (thigh[s] * (1 if s == "L" else -1), 35.) for s in S.SIDES}
    return {"T字": fold([]), "腕を下げる": fold([down]), "腕を上げる": fold([two("UpperArm", (1, 0, 0), 60.)]), "ひじ90度": fold([elbow]), "手首のひねり70度": fold([twist]), "腕のひねり60度": fold([roll]), "握る": fold(fist(80.)), "ひざ100度": fold([two("LowerLeg", (0, 1, 0), 100.)]), "脚を上げる": fold([{"UpperLeg.L": (np.array([0, -1., 0]), 80.)}, {"LowerLeg.L": (np.array([0, 1., 0]), 80.)}]), "ももを外へ回す": fold([spin]),
            "組み合わせ": fold([{"Spine": (np.array([0, 1., 0]), 12.)}, {"Chest": (np.array([0, 0, 1.]), 14.)}, {"Neck": (np.array([0, 1., 0]), 10.)}, {"Head": (np.array([0, 0, 1.]), -20.)}, down | {"UpperLeg.L": (np.array([0, -1., 0]), 70.), "UpperLeg.R": (np.array([0, -1., 0]), 40.)}, elbow | two("LowerLeg", (0, 1, 0), 75.), {f"Hand.{s}": (dirs[s] * (1 if s == "L" else -1), 40.) for s in S.SIDES}] + fist(45.))}


def solve(f, base, G, fix=True):
    """姿勢 → (D (骨,3,3), P (骨,3) m, 補正の量)"""
    D, P = base.rig.fk(G, np.zeros((1, 3))); return D[:, 0], P[:, 0] * f.scale, {k: float(np.ravel(v)[0]) for k, v in base.drive(D).items()} if fix else {}


def gap(a, b, names=None, scale=1000.):
    """{部品: (V, N)} どうしの差（mm）と、向きの差（度）。scale: 1単位が何 mm か（m なら 1000、cm なら 10）"""
    L, A, worst = [], [], ("", 0.)
    for n in names or a:
        if n not in b: return dict(ok=False, missing=n)
        x, y = a[n][0], b[n][0]
        if x.shape != y.shape: return dict(ok=False, shape=n)
        d = np.linalg.norm(x - y, axis=1) * scale; L.append(d); worst = max(worst, (n, float(d.max())), key=lambda q: q[1])
        if a[n][1] is not None and b[n][1] is not None: A.append(np.degrees(np.arccos(np.clip((a[n][1] * b[n][1]).sum(1), -1, 1))))
    d = np.concatenate(L); o = dict(max_mm=float(d.max()), p99_mm=float(np.percentile(d, 99)), mean_mm=float(d.mean()), over_1mm=float((d > 1).mean() * 100), part=worst[0])
    if A: o["normal_p99_deg"] = float(np.percentile(np.concatenate(A), 99))
    return o


def short(r): return {k: round(v, 4) if isinstance(v, float) else v for k, v in r.items()}


def vrm(v, f, base, P, fix=False):
    """書き出した VRM（vrm_read.Vrm）と、エンジンの形を、姿勢ごとに比べる → {姿勢: gap}。人型の骨の回転と腰の位置だけを渡し、ねじれ・ひじ・ひざの骨はファイルの制約に計算させる。
    fix: 元の側に、曲げたときの形の補正を入れる（VRM に入らない分が、差として出る）"""
    from . import names as K, vrm as W
    q, _ = W.prepare(f, base); back = np.swapaxes(q.rest_pose["D"], 1, 2) if hasattr(q, "rest_pose") else np.tile(np.eye(3), (len(f.bones), 1, 1)); part = K.parts([m.name for m in f.meshes]); up = np.array([0, 0, q.lift]); o = {}
    for n, G in P.items():
        D, X, w = solve(f, base, G, fix); a = {part[k]: ((x + up) @ W.Q.T, y @ W.Q.T) for k, (x, y) in F.pose(f, D, X, w).items()}; R = {K.VRM[b]: W.Q @ D[k] @ back[k] @ W.Q.T for k, b in enumerate(f.bones) if b in K.VRM}; h = f.i["Pelvis"]; o[n] = gap(a, v.pose(R, W.Q @ (X[h] + up)))
    return o


def reel(f, base, P, fps=30., name="poses", fix=True):
    """確かめる姿勢を1コマずつ並べた動き（figure.Clip）。書き出したファイルの動きと照合する"""
    X = [solve(f, base, G, fix) for G in P.values()]; have = [k for k in f.morph_names() if any(abs(x[2].get(k, 0)) > 1e-6 for x in X)]; return F.Clip(name, fps, np.stack([x[0] for x in X], 1), np.stack([x[1] for x in X], 1), {k: np.array([x[2].get(k, 0.) for x in X]) for k in have})


def fbx(v, f, clip, names=None, up="y", number=0, part=None, only=None, lift=0.):
    """書き出した FBX（fbx_read.Fbx）の動きと、Figure の動きを、コマごとに比べる → {コマの名前: gap}。ファイルのキーだけを使う。lift: 靴底を 0 へ持ち上げた量（UE 向け）"""
    from . import fbx as W, names as K
    part = part or K.parts([m.name for m in f.meshes]); lift = np.array([0, 0, lift]); a = v.curves(v.stacks[number]); o = {}; C = W.AXES[up]
    for k in range(clip.D.shape[1]):
        if only is not None and k not in only: continue
        w = {n: float(x[k]) for n, x in clip.w.items()}; o[names[k] if names else k] = gap({part[n]: ((x + lift) @ C.T * 100, y @ C.T) for n, (x, y) in F.pose(f, clip.D[:, k], clip.P[:, k], w).items()}, {n: (x, y) for n, (x, y) in v.pose(time=k / clip.fps, anim=a).items()}, scale=10.)
    return o
