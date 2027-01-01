# Copyright (c) 2026 Lida
"""受けからの退避。手首を保つ肘の回転と、接地を保つ荷重の調整。"""
import numpy as np

from ..move import body as force
from ..move.tools import exp, runs, ss5, unit


def receive(q, motion, scale):
    """剣を受けるとき、肩から手首を結ぶ軸の周りで肘を開く。柄と指の向きは保つ。"""
    locks = [a for a in motion["合わせる"].get("剣", ()) if "in" in a]
    if not locks:
        return
    from scipy.ndimage import gaussian_filter1d, maximum_filter1d
    rig = q.body.rig
    if rig.front is None:
        return
    _, P = rig.fk(q.G, q.pel)
    hands = np.linalg.norm(P[rig.i["Hand.L"]]-P[rig.i["Hand.R"]], axis=1)
    # 前腕の太さに対して手首が近づく姿勢だけ。接触の直前に開き、構えへなめらかに戻す。
    close = 1-ss5(1.76, 2.03, hands/rig.front.arm)
    w = np.zeros_like(q.t)
    follow = np.zeros_like(q.t)
    for lock in locks:
        a, b = lock["from"]-lock["in"], lock["to"]
        w = np.maximum(w, close*((q.t >= a-.20) & (q.t <= b+lock["out"]+.25)))
        # 押し返すとき、柄尻を持つ左の前腕が胸へ戻る。刃が触れる前から開き過ぎると柄に当たる。
        follow = np.maximum(follow, ss5(lock["from"], b, q.t)*(1-ss5(b+.25, b+.55, q.t)))
    if not np.any(w):
        return
    w = gaussian_filter1d(maximum_filter1d(w, 2*int(.13*q.rate)+1), .07*q.rate)
    for side, angle in (("L", 0.), ("R", -60)):
        axis = unit(P[rig.i["Hand."+side]]-P[rig.i["UpperArm."+side]])
        turn = exp(axis*np.radians(w*angle)[:, None])
        for bone in ("UpperArm.", "Forearm."):
            q.G[bone+side] = turn @ q.G[bone+side]
    ease(q, motion, scale)
    # 両手を詰める受けで、鍔の張り出しが左前腕に向く。受けの前後で柄の軸まわりに刃を返す。
    # 中心線・切先・握り位置は固定。映像と細かい検査に同じ向きを渡す。
    from . import weapon
    phase = np.zeros_like(q.t)
    for lock in locks:
        enter, leave = lock["from"]-lock["in"], lock["to"]+lock["out"]
        if not np.any((q.t >= enter) & (q.t <= leave) & (close > .5)):
            continue
        phase = np.maximum(phase, ss5(enter-.26, enter+.04, q.t)*(1-ss5(leave+.04, leave+.32, q.t)))
    if q.sword is not None and phase.any():
        roll = exp(q.sword["blade"]*np.radians(55*phase[:, None]))
        q.G[weapon.BONE] = roll@q.G[weapon.BONE]
        q.sword = dict(q.sword, side=np.einsum("fij,fj->fi", roll, q.sword["side"]))


def ease(q, motion, scale):
    """片足で沈み込んでいる間に膝の負荷が続いた場合だけ、浅く沈む候補を測る。"""
    from .body import stand_on
    dt, t, b = 1/q.rate, q.t, q.body
    use = np.ones(len(t), bool)
    use[:3] = use[-3:] = False
    for a, end in motion["衝突"]:
        use &= (t < a) | (t > end)
    for a, end, _ in motion["演出"]:
        use &= (t < a) | (t > end)
    if not use.any():
        return
    st = b.state(q.G, q.pel, dt)
    points, on = force.support(b, st, q.touch)
    cop, acc = force.zmp(st, b, dt)
    tau, _, _, kneel = force.loads(b, st, points, on, cop, acc, dt)
    ok = ~kneel
    ok = ok & np.r_[False, ok[:-1]] & np.r_[ok[1:], False]
    load = np.maximum(*(force.held(np.where(ok, tau["knee."+sd], 0), dt) for sd in "LR"))
    heavy = (load > force.LIMIT["knee"]) & use
    if not heavy.any():
        return
    # 体ごと動かすので、刃を合わせる区間と攻めの当たりはそのままにする。
    weight = np.zeros_like(t)
    for i, j in runs(heavy):
        width = max(force.HOLD, (j-i)*dt*.5)
        mid = (t[i]+t[j-1])*.5
        weight = np.maximum(weight, np.exp(-.5*((t-mid)/width)**2))
    for lock in motion["合わせる"].get("剣", ()):
        a, end = lock["from"]-lock.get("in", 0), lock["to"]+lock.get("out", 0)
        weight *= 1-ss5(a-.12, a, t)*(1-ss5(end, end+.12, t))
    for hit in motion["当たり"]:
        weight *= ss5(.06, .18, np.abs(t-hit["t"]))
    before = force.inspect(b, q.G, q.pel, q.touch, dt, use)
    for height in (.002, .003, .005):
        pose = dict(q.G)
        pel = q.pel.copy()
        pel[:, 2] += weight * height / scale
        for sd in "LR":
            pose.pop("UpperLeg."+sd)
            pose.pop("LowerLeg."+sd)
        stand_on(b.rig, pose, pel, q.feet, q.touch, dt)
        result = force.inspect(b, pose, pel, q.touch, dt, use)
        if result["joint_over_limit"]:
            continue
        if any(result[key] > max(before[key], limit) for key, limit in (
                ("foot_slide_mm_max", 1.), ("foot_under_floor_mm", 1.), ("balance_outside_cm_p95", 1.))):
            continue
        if q.sword is not None:
            q.sword = dict(q.sword, pos=q.sword["pos"]+pel-q.pel)
        q.G, q.pel = pose, pel
        q.info["膝の負荷"] = dict(前=before["joint_force_Nm_per_kg"]["knee"],
                               後=result["joint_force_Nm_per_kg"]["knee"], 腰の上昇mm=height*1000)
        return
