# Copyright (c) 2026 Lida
"""AP11。カット先頭の世界位置を保つ固定と、手首を最も高くするコマ。"""
import numpy as np

from ..core.coords import m_to_mm, mm_to_m
from ..move.tools import between
from . import direct


def edits(spec, cut):
    """通常の手振り編集の後で解く。脚の長さを合わせてから手の位置を決める。"""
    start, count = cut
    span = [start, start+count-1]
    out = []
    for part in sorted(spec.get("lock", [])):
        out.append(dict(part=part, method="goal", constraint=dict(type="lock"),
                        frame=start, range=span, hold=span))
    if "highest" in spec:
        top = spec["highest"]
        c = {k: top[k] for k in ("height_m", "goal") if k in top}
        out.append(dict(part=top["part"], method="goal", constraint=dict(type="highest", **c),
                        frame=top["frame"], range=span, hold=span))
    return out


def validate(e, start, last):
    """保存済みの編集も同じ条件で読む。部分的な固定、相対移動との混在は受けない。"""
    c = e["constraint"]
    if (not isinstance(c, dict) or e["method"] != "goal" or e["part"] not in direct.TIPS
            or e.keys()-{"id","role","part","method","frame","range","hold","basis","constraint"}
            or e["range"] != [start,last] or e["hold"] != [start,last] or start >= last):
        raise ValueError("constraint は1カット全体の手足の編集です")
    if c.get("type") == "lock" and e["frame"] == start and len(c) == 1:
        return
    if (c.get("type") != "highest" or not e["part"].startswith("Hand.")
            or not start < e["frame"] < last or c.keys()-{"type","height_m","goal"}
            or "height_m" in c and "goal" in c):
        raise ValueError("固定する部位、または手の最高点と時刻を確認してください")
    if "height_m" in c:
        direct._number(c["height_m"], -600., 600., "height_m")
    if "goal" in c:
        direct._vector(c["goal"], "goal", 600.)


def _highest(role, e, P0, fs):
    """手振りの横方向の軌道を保ち、山の近くを余弦で滑らかにつなぐ。"""
    first, last = e["range"]
    frames = np.arange(first, last+1)
    xyz = role.world(frames, P0[role.sk.i[e["part"]], frames])
    z = xyz[:,2]
    top = e["constraint"]
    target = top["goal"][2] if "goal" in top else top.get("height_m", float(z.max()))
    if min(target, z.max()) <= z[0]+mm_to_m(1.):
        raise direct.Refused("最高点は構えた手より上にしてください", e["part"], e["frame"], e["id"])
    # 元の最大位置の近辺に余白を設け、指定コマだけが目標に達するようにする。
    ramp = np.clip((z-z[0])/(z.max()-z[0]), 0., 1.)
    rise = min(mm_to_m(20.), .15*(target-z[0]))
    peak = e["frame"]
    half = min(peak-first, max(2., role.p.fps*.32))
    blend = .5+.5*np.cos(np.pi*np.clip((frames-peak)/half, -1., 1.))
    z += ramp*(target-rise-z.max())
    z += (target-z)*blend
    if "goal" in top:
        xy = xyz[:,:2]
        xy += (top["goal"][:2]-xy[peak-first])*blend[:,None]
    return role.skel(fs, xyz[fs-first])


def _length(sk, P, tip):
    a,b,c = (P[sk.i[n]] for n in (*sk.limb(tip),tip))
    return sk.reach_limit(np.linalg.norm(b-a, axis=1), np.linalg.norm(c-b, axis=1),
                          np.linalg.norm(c-a, axis=1))


def _shoulder(sk, D, P, tip, goal):
    """元の鎖骨を保ち、届かないときだけ上腕の付け根を目標へ向ける。"""
    name = "Shoulder."+tip[-1]
    if name not in sk.under:
        return
    pivot = P[sk.i[name]]
    arm = P[sk.i[sk.limb(tip)[0]]]-pivot
    aim = goal-pivot
    r = np.linalg.norm(arm, axis=1)
    d = np.linalg.norm(aim, axis=1)
    axis = aim/np.maximum(d[:,None], 1e-9)
    # 三角形（鎖骨・腕・目標）で必要な最小回転を計算する。
    x = (arm*axis).sum(axis=1)
    along = np.maximum(x, (r*r+d*d-_length(sk,P,tip)**2)/np.maximum(2*d,1e-9))
    side = arm-axis*x[:,None]
    size = np.linalg.norm(side, axis=1)
    side *= (np.sqrt(np.maximum(r*r-along*along,0.))/np.maximum(size,1e-9))[:,None]
    q = between(arm, axis*along[:,None]+side)
    q[along <= x] = np.eye(3)
    sk.turn(D, P, name, q)


def _ankle(role, D, P, tip, goal):
    """脚を伸ばしても届かない微小分だけ腰を下げる。反対の足は元の支持点に残す。"""
    sk = role.sk
    start = P[sk.i[sk.limb(tip)[0]]]
    limit = _length(sk,P,tip)
    if np.all(np.linalg.norm(goal-start, axis=1) <= limit):
        return np.zeros(len(goal))
    other = "Foot."+("L" if tip.endswith("R") else "R")
    j = sk.i[other]
    place = P[j].copy()
    # 下げる距離は足と股関節の水平差も含めて逆算する。
    horizontal = np.sum((start[:,:2]-goal[:,:2])**2, axis=1)
    down = start[:,2]-goal[:,2]-np.sqrt(np.maximum(limit**2-horizontal,0.))
    shift = np.zeros_like(start)
    shift[:,2] = -np.clip(down,0.,mm_to_m(4.)/role.s.scale)
    sk.shift(P, "Pelvis", shift)
    return sk.reach(D,P,other,place,D[j].copy())


def solve(role, e, D0, P0, D, P, fs, strict):
    """既存の2骨IKで解き、骨の長さ、前後の速度、支持点は直接編集と共通の検査へ渡す。"""
    part = e["part"]
    sk = role.sk
    i = sk.i[part]
    first = e["range"][0]
    locked = e["constraint"]["type"] == "lock"
    orient = None
    if locked:
        goal = role.skel(fs, role.tip(P0,part,first))
        rotation = np.swapaxes(role.R[fs],1,2)@role.R[first]
        orient = rotation@D0[i,first]
    else:
        goal = _highest(role, e, P0, fs)
    if part.startswith("Foot."):
        extra = _ankle(role,D,P,part,goal)
    else:
        extra = 0.
        _shoulder(sk,D,P,part,goal)
    short = np.maximum(extra, sk.reach(D,P,part,goal,orient))
    short = np.maximum(short, np.linalg.norm(P[i]-goal, axis=1))
    if strict and short.max()*role.s.scale > direct.TOL:
        j = int(short.argmax())
        gap = float(m_to_mm(short[j]*role.s.scale))
        raise direct.Refused(f"指定位置に {gap:.2f} mm 届きません", part, fs[j], e["id"], short_mm=gap)
    if locked:
        # 指先とつま先も、開始時の姿勢のまま固定する。
        ids = sk.under[part]
        local = P0[ids,first]-P0[i,first]
        P[ids] = P[i]+np.einsum("fij,bj->bfi", rotation, local)
        D[ids] = rotation@D0[ids,first,None]
    sk.rig.helpers(D, role.same(D,D0[:,fs]))
    role.follow(D,P)
    return short
