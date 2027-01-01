# Copyright (c) 2026 Lida
"""基準姿勢の付け替え（T字 ⇔ Aポーズ）。見える形は変えずに、書き出し先の決まりに合わせる。

    q = rest.rebase(f, D, P, w)      姿勢 (D, P) と補正 w を、新しい休止にする
    q = rest.arms(f, base, 40)      腕を 40度下げたAポーズ（UE 向け）。姿勢の補正も、新しい休止から測り直す
    a = rest.angles(f)      T字からのずれ（度）

付け替えると、曲げた形は元と完全には一致しない（重みを混ぜた形をさらに混ぜるため）。補正のキーを、キーごとの姿勢で元と一致するように解き直すので、
残る差は、キーとキーの間の角度だけ。何 mm 残るかは compare.py が測る"""
import numpy as np

from ..core.geom import unit
from . import figure as F, standard as S

ARM_T = "Pose.arm_t"      # Aポーズへ付け替えたときに足す補正：腕を水平へ戻したとき、元のT字の形にする
ARM_X = "Pose.arm_x_"      # 同じく、元の補正の角度の間・斜めの向きに残る差だけを持つ補正
# {名前: (腕を回す軸（左、骨格の座標）, 角度の節)}。節は (効き始め, 全部, 効き終わり)。効き終わりが無い物は、そのまま保つ。向きは、となりの向き（45度）で 0 になる
MORE = {"up72": ((1, 0, 0), (45, 72, 100)), "up122": ((1, 0, 0), (100, 122)), "front112": ((0, 0, -1), (95, 112)), "back58": ((0, 0, 1), (40, 58)), "low80": ((-1, 0, -1), (0, 80)), "high60": ((1, 0, -1), (0, 60, 90)), "high90": ((1, 0, -1), (60, 90, 120)), "high120": ((1, 0, -1), (90, 120)), "rear60": ((1, 0, 1), (0, 60)), "tail60": ((-1, 0, 1), (0, 60))}
# 腕の補正（Pose.arm_*）を持たない人物で、その代わりをする角度。先に解く
BARE = {"down65": ((-1, 0, 0), (40, 65, 90)), "down90": ((-1, 0, 0), (65, 90)), "up45": ((1, 0, 0), (0, 45, 72)), "up72": ((1, 0, 0), (45, 72, 97)), "up97": ((1, 0, 0), (72, 97, 122)), "up122": ((1, 0, 0), (97, 122)),
        "front50": ((0, 0, -1), (0, 50, 80)), "front80": ((0, 0, -1), (50, 80, 112)), "front112": ((0, 0, -1), (80, 112)), "back30": ((0, 0, 1), (0, 30, 58)), "back58": ((0, 0, 1), (30, 58))}
_REST = {k: v for k, v in MORE.items() if k not in BARE}


def rebase(f, D, P, w=None):
    """D (骨,3,3)・P (骨,3) を新しい休止にした写し。揺れの当たり・動きも付け替える"""
    q = f.copy(); M = F.matrices(f, D, P); X = F.pose(f, D, P, w); A = M[:, :, :3]
    q.H = np.einsum("bij,bj->bi", A, f.H) + M[:, :, 3]; q.T = np.einsum("bij,bj->bi", A, f.T) + M[:, :, 3]
    for m in q.meshes:
        o = next(x for x in f.meshes if x.name == m.name); m.V, m.N = X[m.name]; B = np.zeros((len(o.V), 3, 3))
        for k in range(o.J.shape[1]): B += A[o.J[:, k]] * o.W[:, k, None, None]
        m.morphs = {k: (i, np.einsum("vij,vj->vi", B[i], d), np.einsum("vij,vj->vi", B[i], n)) for k, (i, d, n) in o.morphs.items()}
    q.colliders = [dict(c, a=A[c["bone"]] @ c["a"] + M[c["bone"], :, 3], b=A[c["bone"]] @ c["b"] + M[c["bone"], :, 3]) for c in f.colliders]
    q.face = {k: A[f.i["Head"]] @ v + M[f.i["Head"], :, 3] for k, v in f.face.items()}
    for c in q.clips: c.D = c.D @ np.swapaxes(A, 1, 2)[:, None]
    return q


def _rot(axis, d): from ..body.rig import rot; return rot(axis, d)


def _swing(rig, D, s):
    """上腕の、肩に対する振り → (向き 度 (F,)（骨格の x–z の面。左へそろえる）, 角度 度)"""
    from ..body.rig import swing_twist
    i, k = rig.i[f"UpperArm.{s}"], 1 if s == "L" else -1; a = unit(rig.T[i] - rig.H[i]); R = np.swapaxes(D[rig.p[i]], -1, -2) @ D[i]; S3, _ = swing_twist(R, a); d = S3 @ a; v = np.cross(np.broadcast_to(a, d.shape), d); return np.degrees(np.arctan2(v[..., 2] * k, v[..., 0] * k)) if k == 1 else np.degrees(np.arctan2(-v[..., 2], -v[..., 0])), np.degrees(np.arctan2(np.linalg.norm(v, axis=-1), d @ a))


def _more(rig, D, s, bare=False):
    """MORE の補正の量 {名前: (F,)}。bare: 腕の補正を持たない人物（BARE も使う）"""
    way, t = _swing(rig, D, s); o = {}
    for n, (ax, k) in ((BARE | _REST) if bare else MORE).items(): off = np.abs((way - np.degrees(np.arctan2(ax[2], ax[0])) + 180) % 360 - 180); o[f"{ARM_X}{n}.{s}"] = np.clip(1 - off / 45, 0, 1) * np.interp(t, k, (0, 1, 0)[:len(k)])
    return o


def arms(f, base, deg=40.):
    """腕を deg 度下げた休止。姿勢の補正のうち、腕の角度で決まる物（Pose.arm_*）は、キーごとの姿勢で元の形と一致するように解き直す。
    ひじ・手首・指・脚の補正は、まわりの骨が一緒に回るだけなので、向きを回せば合う。戻り値の fix(D) は、新しい休止での補正の量（D は元のT字からの回転）"""
    from ..body import fix
    rig = base.rig; zero = np.zeros((1, 3)); turn = lambda s, d: {f"UpperArm.{s}": _rot([-1. if s == "L" else 1., 0, 0], d)[None]}; G = turn("L", deg) | turn("R", deg); D, P = rig.fk(G, zero); have = [k for k in f.morph_names() if k.startswith(F.POSE)]; w0 = {k: float(np.ravel(v)[0]) for k, v in base.drive(D).items() if k in have}; D0, P0 = D[:, 0], P[:, 0] * f.scale; q = rebase(f, D0, P0, w0); back = np.swapaxes(D0, 1, 2); q.rest_pose = dict(G=G, D=D0, P=P0)
    bare = not any(k.startswith("Pose.arm_") for k in have); extra = (BARE | _REST) if bare else MORE
    def amount(D):
        w = {k: np.asarray(v, float) for k, v in base.drive(D).items() if k in have}; n = D.shape[1]
        if deg < 1e-6: return w      # T字のまま：足す補正は要らない
        for s in S.SIDES if bare else ():      # 腕の補正が無い人物：T字へ戻す分は、腕が新しい休止へ下がるほど減らす
            way, t = _swing(rig, D, s); w[f"{ARM_T}.{s}"] = 1 - np.clip(1 - np.abs((way - 180 + 180) % 360 - 180) / 45, 0, 1) * np.clip(t / deg, 0, 1); w |= _more(rig, D, s, True)
        for s in S.SIDES if not bare else (): w[f"{ARM_T}.{s}"] = np.clip(1 - sum((np.broadcast_to(w.get(k, 0.), (n,)) for k in ours if k.endswith("." + s)), np.zeros(n)), 0, 1); w |= _more(rig, D, s)
        return w
    q.fix = amount; table = fix.poses(); old = {m.name: m for m in f.meshes}; solved = {m.name: {} for m in q.meshes}; ours = [k for k in have if k.startswith("Pose.arm_") and k[5:-2] in table]
    for m in q.meshes: m.morphs = {k: v for k, v in m.morphs.items() if k not in ours}
    for s in S.SIDES:
        bones = np.flatnonzero([n.endswith("." + s) and np.abs(D0[k] - np.eye(3)).max() > 1e-9 for k, n in enumerate(f.bones)]); on = np.zeros(len(f.bones), bool); on[bones] = True; side = [k for k in ours if k.endswith("." + s)]; mixed = {n: np.unique(np.concatenate([np.flatnonzero((lambda a: (a > 1e-5) & (a < 1 - 1e-5))((o.W * on[o.J]).sum(1)))] + [o.morphs[k][0] for k in side if k in o.morphs])) for n, o in old.items()}      # 補正だけで動く点も、解き直す相手
        for key in [f"{ARM_T}.{s}"] + sorted(side) + [f"{ARM_X}{n}.{s}" for n in extra]:
            G1 = dict(G)
            if key.startswith(ARM_T): G1.pop(f"UpperArm.{s}")
            elif key.startswith(ARM_X): ax, k = extra[key[len(ARM_X):-2]]; G1[f"UpperArm.{s}"] = _rot(unit(np.asarray(ax, float)) * ([1, 1, 1] if s == "L" else [-1, 1, -1]), k[1])[None]
            else: p = table[key[5:-2]]; G1[f"UpperArm.{s}"] = _rot(np.asarray(p["axis"], float) * ([1, 1, 1] if s == "L" else [-1, 1, -1]), float(p["deg"]))[None]
            D, P = rig.fk(G1, zero); wo = {k: float(np.ravel(v)[0]) for k, v in base.drive(D).items() if k in have}; wn = {k: float(np.ravel(v)[0]) for k, v in amount(D).items()}; mine = wn.pop(key, 0.)
            if mine < 1e-3: continue
            Mo, Mn = F.matrices(f, D[:, 0], P[:, 0] * f.scale), F.matrices(q, D[:, 0] @ back, P[:, 0] * f.scale)
            for m in q.meshes:
                o = old[m.name]; i = mixed[m.name]
                if not len(i): continue
                want, wantn = _part(Mo, o, i, wo); lead, leadn = _part(None, m, i, wn, m.morphs, solved[m.name]); B = _mix(Mn, m, i); L = B[:, :, :3]; d = (np.linalg.solve(L, (want - B[:, :, 3])[..., None])[..., 0] - lead) / mine; n = (unit(np.linalg.solve(L, wantn[..., None])[..., 0]) - leadn) / mine; h = (np.abs(d).max(1) > 2e-6) | (np.abs(n).max(1) > 2e-3)
                if h.any(): solved[m.name][key] = i[h].astype(np.int32), d[h], n[h]
    for m in q.meshes: m.morphs = m.morphs | solved[m.name]
    for c, o in zip(q.clips, f.clips): c.w = {k: v for k, v in o.w.items() if not k.startswith(F.POSE)} | {k: np.broadcast_to(v, (c.D.shape[1],)).astype(float) for k, v in amount(np.ascontiguousarray(o.D)).items() if np.any(np.abs(v) > 1e-4)}
    return q


def _mix(M, m, i):
    B = np.zeros((len(i), 3, 4))
    for k in range(m.J.shape[1]): B += M[m.J[i, k]] * m.W[i, k, None, None]
    return B


def _part(M, m, i, w, *more):
    """点 i だけの、補正を足した形（M があれば、骨で動かした形）"""
    V, N = m.V[i].copy(), m.N[i].copy(); T = {}
    for x in (more or (m.morphs,)): T |= x
    for k, a in w.items():
        if k in T and abs(a) > 1e-9:
            j, d, n = T[k]; at = np.searchsorted(j, i); at[at == len(j)] = 0; hit = j[at] == i; V[hit] += a * d[at[hit]]; N[hit] += a * n[at[hit]]
    if M is None: return V, N
    B = _mix(M, m, i); return np.einsum("vij,vj->vi", B[:, :, :3], V) + B[:, :, 3], unit(np.einsum("vij,vj->vi", B[:, :, :3], N))


def angles(f):
    """VRM の T字（tpose.md）からのずれ {名前: 度} と、足もとの高さ m"""
    H = lambda n: f.H[f.i[n]]; o = {}; a = lambda v, w: float(np.degrees(np.arccos(np.clip(unit(v) @ unit(np.asarray(w, float)), -1, 1))))
    for s, k in (("L", 1.), ("R", -1.)):
        for n, m in (("UpperArm", "Forearm"), ("Forearm", "Hand")): o[f"{n}.{s}"] = a(H(f"{m}.{s}") - H(f"{n}.{s}"), [0, k, 0])
        for g in S.FINGER:
            if f"{g}1.{s}" in f.i and f"{g}3.{s}" in f.i: o[f"{g}.{s}"] = a(H(f"{g}3.{s}") - H(f"{g}1.{s}"), [1, k, 0] if g == "Thumb" else [0, k, 0])
        for n, m in (("UpperLeg", "LowerLeg"), ("LowerLeg", "Foot")): o[f"{n}.{s}"] = a(H(f"{m}.{s}") - H(f"{n}.{s}"), [0, 0, -1])
        v = H(f"Toes.{s}") - H(f"Foot.{s}"); o[f"Foot.{s}"] = a([v[0], v[1], 0], [1, 0, 0])
    return {k: round(v, 1) for k, v in o.items()}, float(min(m.V[:, 2].min() for m in f.meshes))


def straight(f, base):
    """VRM の T字（tpose.md）：腕と前腕を真横へ水平に、手のひらを真下に、親指を斜め前45度で水平に → (Figure, 直した角の最大)"""
    G, big = {}, 0.
    for s, k in (("L", 1.), ("R", -1.)):
        for n, m in (("UpperArm", "Forearm"), ("Forearm", "Hand")):
            v = unit(f.H[f.i[f"{m}.{s}"]] - f.H[f.i[f"{n}.{s}"]]); w = np.array([0, k, 0.]); ax = np.cross(v, w); t = float(np.degrees(np.arctan2(np.linalg.norm(ax), v @ w))); big = max(big, t); G[f"{n}.{s}"] = (_rot(ax, t) if t > 1e-6 else np.eye(3))[None]
    def turn(n, v, w):
        """骨 n を、向き v が w になるように回す。親は G に入っている"""
        ax = np.cross(v, w); t = float(np.degrees(np.arctan2(np.linalg.norm(ax), v @ w))); return t, (_rot(ax, t) if t > 1e-6 else np.eye(3))
    at = dict(zip(f.bones, f.H)); now = S.hands(at)
    for s, k in (("L", 1.), ("R", -1.)):
        if s not in now: continue
        A = G[f"Forearm.{s}"][0]; row = [at[f"{g}1.{s}"] for g in S.FINGER[1:] if f"{g}1.{s}" in at]; palm = unit(np.cross(row[-1] - row[0], np.mean(row, 0) - at[f"Hand.{s}"]) * k); t, R = turn("Hand", A @ palm, np.array([0, 0, -1.])); big = max(big, t); G[f"Hand.{s}"] = (R @ A)[None]
        if now[s]["thumb"] is not None: t, Q = turn("Thumb1", R @ A @ unit(at[f"Thumb3.{s}"] - at[f"Thumb1.{s}"]), unit(np.array([1., k, 0]))); big = max(big, t); G[f"Thumb1.{s}"] = (Q @ R @ A)[None]
    D, P = base.rig.fk(G, np.zeros((1, 3))); w = {k: float(np.ravel(v)[0]) for k, v in base.drive(D).items()}; q = rebase(f, D[:, 0], P[:, 0] * f.scale, {k: v for k, v in w.items() if k in f.morph_names()}); q.rest_pose = dict(G=G, D=D[:, 0], P=P[:, 0] * f.scale); return q, big


def floor(f, z=None):
    """靴底を高さ 0 に置いた写し。原点の骨 Root は足もとの 0 のまま。z: 持ち上げる量（既定は、いちばん低い点から測る）"""
    q = f.copy(); up = np.array([0, 0, -min(float(m.V[:, 2].min()) for m in f.meshes) if z is None else z]); k = np.array([n != S.ROOT for n in f.bones])[:, None] if not any(((m.W > 0) & (m.J == f.i[S.ROOT])).any() for m in f.meshes if S.ROOT in f.i) else np.ones((len(f.bones), 1), bool); q.H, q.T = f.H + k * up, f.T + k * up; q.lift = float(up[2])
    for m in q.meshes: m.V = m.V + up
    q.colliders = [dict(c, a=c["a"] + up, b=c["b"] + up) for c in f.colliders]; q.face = {a: v + up for a, v in f.face.items()}
    for c in q.clips: c.P = c.P + k[:, None] * up
    return q
