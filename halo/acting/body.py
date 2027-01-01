# Copyright (c) 2026 Lida
"""MP32・33。影響量を、足と腰を動かさずに上体・腕・首へ加える。握りはこの後に解き直す。"""
from copy import copy
from types import SimpleNamespace
import numpy as np
from ..move.tools import deg, exp, log, mv, slerp, unit, Z
from ..move.cup_contact import finger_pose

POSTURE = ("胸", "頭", "かしげ", "肩上げ", "肩前", "揺れ", "呼吸", "片肩")
ARMS = ("脇", "ひじ", "振り", "握り", "ほぐし")
SPINE = (("Spine", .3), ("Chest", .65), ("UpperChest", 1.))
FIST = (62., -45., 45., 92., 98., 104., 104.)


def mean_rotation(R):
    M = R[0]
    for _ in range(8):
        M = M@exp(log(M.T@R).mean(0))
    return M


def below(rig, name):
    own = {rig.i[name]}
    for j, p in enumerate(rig.p):
        if p in own:
            own.add(j)
    return sorted(own)


def breathing(fx, state):
    """0〜1 の吸った量。吸う方を長く、吐く方を短くする。"""
    if state is not None:
        phase = state.now["位相"]
    else:
        phase = fx.t*(.25+.1*fx.peak("呼吸"))
    x = phase % 1.
    return np.where(x < .58, .5-.5*np.cos(np.pi*x/.58), .5+.5*np.cos(np.pi*(x-.58)/.42))


def lagged(x, n):
    return np.concatenate([np.repeat(x[:1], n), x[:-n]]) if 0 < n < len(x) else x


def posture(rig, p, fx, cuts, seed=0, state=None, side=None, busy=None):
    """side・busy: 運搬に使う手と、その動作の (始まり, 終わり)。戻り値は新しい Plan。量が無ければ p をそのまま返す。"""
    if not any(k in fx.x for k in POSTURE+ARMS):
        return p
    F = p.F
    pel = p.D[rig.i["Pelvis"]]
    left = pel[:, :, 1].copy()
    left[:, 2] = 0
    left = unit(left)
    fore = np.cross(left, Z)
    air = breathing(fx, state) if "呼吸" in fx.x else np.zeros(F)
    amount = fx("呼吸")
    late = lagged(air, max(1, round(p.fps*.08)))
    bend = -fx("胸")-1.35*amount*(air-.5)
    sway = fx("揺れ")*np.sin(2*np.pi*.42*fx.t+seed % 7)
    Q = {}
    for name, share in SPINE:
        if name in rig.i:
            Q[name] = deg(fore, sway*share)@deg(left, bend*share)
    chest = p.D[rig.i["UpperChest"]]
    # 握りの向きは胸の水平の向きから決まる。倒しても傾けても、その向きは変えない。
    old, new = chest[:, :, 0], mv(Q["UpperChest"], chest[:, :, 0])
    back = np.arctan2(old[:, 1], old[:, 0])-np.arctan2(new[:, 1], new[:, 0])
    Q["UpperChest"] = trunk = deg(Z, np.degrees(back))@Q["UpperChest"]
    Q["Head"] = deg(fore, fx("かしげ")*(1 if seed % 2 else -1))@deg(left, -fx("頭")-.35*amount*(late-.5))
    if "Neck" in rig.i:
        Q["Neck"] = slerp(trunk, Q["Head"], .5)
    fingers = {}
    for sd, sign in (("L", 1.), ("R", -1.)):
        lift = fx("肩上げ")+1.5*amount*(late-.5)
        if sd == side:
            lift = lift+fx("片肩")
        if "Shoulder."+sd in rig.i:
            Q["Shoulder."+sd] = deg(fore, sign*lift)@deg(Z, -sign*fx("肩前"))@trunk
        u = rig.i["UpperArm."+sd]
        swing = np.broadcast_to(np.eye(3), (F, 3, 3))
        if "振り" in fx.x:
            swing = swing.copy()
            for a, n in cuts:
                sl = slice(a, a+n)
                own = chest[sl].swapaxes(1, 2)@p.D[u, sl]
                mid = mean_rotation(own)
                new = chest[sl]@mid@exp(log(mid.T@own)*(1+fx("振り")[sl])[:, None])
                swing[sl] = new@p.D[u, sl].swapaxes(1, 2)
        # 垂れた腕は胴ごと倒さず、重さで下を向くように大半を戻す。
        arm = deg(fore, sign*fx("脇"))@deg(left, bend*.15)@swing
        Q["UpperArm."+sd] = arm
        Q["Forearm."+sd] = deg(left, -fx("ひじ"))@arm
        if sd != side and "握り" in fx.x:
            fingers[sd] = fx("握り")*.85
    D, P = p.D.copy(), p.P.copy()
    first = rig.i["Spine"]
    turn = {}
    for i in below(rig, "Spine"):
        name = rig.names[i]
        turn[i] = Q.get(name, turn.get(rig.p[i]))
        if turn[i] is None:
            continue
        D[i] = turn[i]@p.D[i]
    for sd in "LR":
        k = "ElbowBend."+sd
        if k in rig.i and "ひじ" in fx.x:
            D[rig.i[k]] = slerp(D[rig.i["UpperArm."+sd]], D[rig.i["Forearm."+sd]], .5)
    for sd, w in fingers.items():
        curl(rig, sd, D, w)
    if side and "ほぐし" in fx.x and busy:
        loosen(rig, side, D, fx, p.fps, busy)
    for i in below(rig, "Spine"):
        if i != first:
            j = rig.p[i]
            P[i] = P[j]+mv(D[j], rig.H[i]-rig.H[j])
    still = ~np.any([np.abs(fx(k)) > 0 for k in POSTURE+ARMS], axis=0)
    D[:, still], P[:, still] = p.D[:, still], p.P[:, still]
    out = copy(p)
    out.D, out.P = D, P
    return out


def curl(rig, sd, D, w):
    """空いた手の指を、手首に対して w の割合だけ握る。"""
    pose = finger_pose(SimpleNamespace(rig=rig, side=sd), FIST)
    hand = "Hand."+sd
    old = D.copy()
    for i in below(rig, hand)[1:]:
        name, j = rig.names[i], rig.p[i]
        if name not in pose:
            continue
        rel = old[j].swapaxes(1, 2)@old[i]
        want = pose[name] if rig.names[j] == hand else pose[rig.names[j]].T@pose[name]
        D[i] = D[j]@slerp(rel, np.broadcast_to(want, rel.shape), w)


def loosen(rig, sd, D, fx, fps, busy):
    """道具を離して腕を戻し終えるまでの間に、手首を軽く振って休ませる。握りの区間には掛からない。"""
    from ..move.tools import ss5
    a, b = busy
    t = np.arange(len(fx.t))
    w = ss5(a, a+max(3, round(.2*fps)), t)*(1-ss5(b, b+max(3, round(.35*fps)), t))*fx("ほぐし")
    swing = 26*np.sin(2*np.pi*2.6*(t-a)/fps)
    hand = rig.i["Hand."+sd]
    axis = np.cross(rig.T[hand]-rig.H[hand], Z)
    R = deg(unit(axis), w*swing)
    old = D[hand].copy()
    for i in below(rig, "Hand."+sd):
        D[i] = old@R@old.swapaxes(1, 2)@D[i]


def refloat(rig, D, P, root):
    """root から先の位置を、骨の長さを保って置き直す。"""
    for i in below(rig, root)[1:]:
        j = rig.p[i]
        P[i] = P[j]+mv(D[j], rig.H[i]-rig.H[j])


def reach(rig, p, sd, first, last, k):
    """手を伸ばしてから触れるまでの時間配分だけを替える。通り道・始点・終点は同じ。k: 途中で緩む割合。"""
    if k <= 1e-9 or last-first < 5:
        return p
    out = copy(p)
    out.D, out.P = p.D.copy(), p.P.copy()
    x = np.arange(1, last-first)/(last-first)
    at = first+(last-first)*(x+k*np.sin(2*np.pi*x)/(2*np.pi))
    f = np.arange(first+1, last)
    i0 = np.minimum(np.floor(at).astype(int), last-1)
    part = at-i0
    for i in below(rig, "UpperArm."+sd):
        out.D[i, f] = slerp(p.D[i, i0], p.D[i, i0+1], part)
    for i in below(rig, "UpperArm."+sd)[1:]:
        j = rig.p[i]
        out.P[i, f] = out.P[j, f]+mv(out.D[j, f], rig.H[i]-rig.H[j])
    return out
