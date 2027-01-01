# Copyright (c) 2026 Lida
"""HM02〜04。支持周期、進行方向、胸郭から首と左右の肩への相対運動。"""
import numpy as np
from scipy.spatial.transform import Rotation
from ..core.coords import m_to_mm
from .gait import orientation,angles,extrema

BONES = ("UpperChest","Neck","Head","Shoulder.L","Shoulder.R","UpperArm.L","UpperArm.R")


def delay(a,b,fps):
    """逆方向の連動も含める。正は後者の遅れ。一定値・短い区間では求めない。"""
    if len(a)<max(8,fps//2) or None in a or None in b:
        return None
    n = min(round(fps*.2),len(a)//4)
    candidates = []
    for k in range(-n,n+1):
        x,y = (a[:len(a)-k],b[k:]) if k>=0 else (a[-k:],b[:len(b)+k])
        if min(np.std(x),np.std(y))<.05:
            continue
        r = float(np.corrcoef(x,y)[0,1])
        candidates.append((round(abs(r),6),-abs(k),k,r))
    if candidates:
        _,_,k,r = max(candidates)
        return dict(frames=k,seconds=round(k/fps,6),correlation=round(r,5),at_limit=abs(k)==n)


def upper(rig,p,rows):
    missing = [b for b in BONES if b not in rig.i]
    if missing:
        return dict(checked=False,missing=missing)
    sl = slice(rows[0]["frame"],rows[-1]["frame"]+1)
    rot = {b:orientation(p.D[rig.i[b],sl]) for b in BONES}
    rel = lambda a,b: angles(rot[a].transpose(0,2,1)@rot[b])
    series = {b:rel("UpperChest",b) for b in BONES[1:]}
    series["Head/Neck"] = rel("Neck","Head")
    turn = angles(rot["UpperChest"])
    for i,r in enumerate(rows):
        values = {b:t[i] for b,t in series.items()}
        def component(b,j,sign=1):
            return None if values[b] is None else sign*values[b][j]
        arm = np.array(r["UpperArm.L"])-r["UpperArm.R"]
        width = float(np.linalg.norm(arm))
        chest = r["pelvis"]["relative_zxy_deg"].get("UpperChest")
        u = dict(relative_zxy_deg=values,chest_yaw_deg=chest[0] if chest else None,
                 neck_yaw_deg=component("Neck",0),head_yaw_deg=component("Head",0),
                 head_pitch_deg=component("Head",2),head_roll_deg=component("Head",1),
                 shoulder_delta_mm=round(m_to_mm(arm[2]),4),
                 shoulder_line_deg=round(float(np.degrees(np.arctan2(arm[2],np.linalg.norm(arm[:2])))),5) if width>1e-7 else None)
        for side,sign in (("L",1),("R",-1)):
            b = "Shoulder."+side
            u["raise_"+side+"_deg"] = component(b,1,sign)
            u["back_"+side+"_deg"] = component(b,0,sign)
        r["upper"] = u
    lag = delay([r["pelvis"]["yaw_deg"] for r in rows],[q[0] if q else None for q in turn],p.fps)
    return dict(checked=True,chest_delay=lag,**{k:extrema(rows,k,"upper") for k in rows[0]["upper"] if k!="relative_zxy_deg"})


def travel(rig,p,rows):
    xyz = np.array([r["Pelvis"] for r in rows])
    n = max(1,round(.25*p.fps))
    leg = np.mean([sum(np.linalg.norm(rig.H[rig.i[a+"."+sd]]-rig.H[rig.i[b+"."+sd]])
                      for a,b in (("UpperLeg","LowerLeg"),("LowerLeg","Foot"))) for sd in "LR"])
    for j,r in enumerate(rows):
        h = r["pelvis"]
        scale = np.linalg.norm(p.root[r["frame"],:3,0])
        h["offset_leg_ratio"] = [round(h[k+"_mm"] / m_to_mm(leg*scale),6)
                                 for k in ("forward","left","up")] if leg*scale>1e-8 else None
        a,b = max(0,j-n),min(len(rows)-1,j+n)
        v = (xyz[b,:2]-xyz[a,:2])*p.fps/max(1,b-a)
        speed = float(np.linalg.norm(v))
        h["travel_speed_m_s"] = round(speed,6)
        h["travel_yaw_deg"] = None
        if speed<.15 or any(q.get("platform") is not None for q in r.get("sole",{}).values()):
            continue
        forward = Rotation.from_quat(h["world_xyzw"]).as_matrix()[:2,0]
        if np.linalg.norm(forward)>1e-6:
            h["travel_yaw_deg"] = round(float(np.degrees(np.arctan2(
                 v[0]*forward[1]-v[1]*forward[0],v@forward))),5)
    return round(float(leg*np.linalg.norm(p.root[rows[0]["frame"],:3,0])),7)


def cycles(rows,spans,fps):
    """接地から次の接地まで。両端の中心差分速度と台形積分の鉛直力積を照合。"""
    first = rows[0]["frame"]
    out = []
    for side in "LR":
        starts = [s["start"] for s in spans if s["shot"]==rows[0]["shot"] and side in s["land"]]
        for a,b in zip(starts,starts[1:]):
            x,y = a-first,b-first
            item = dict(side=side,start=a,end=b,seconds=round((b-a)/fps,6),checked=False)
            out.append(item)
            v = [r["load_estimate"] for r in rows[x:y+1]]
            if not x or y+1>=len(rows) or not all(t["checked"] for t in v):
                item["reason"] = "周期端の速度または荷重が欠測"
                continue
            impulse = np.array([t["total_bw"]-1 for t in v])*9.80665/fps
            dv = lambda j:(rows[j+1]["com_m"][2]-rows[j-1]["com_m"][2])*fps/2
            integrated = float((impulse[1:]+impulse[:-1]).sum()/2)
            # 鉛直力の保存は体重比で小数6桁。滞空では力を0にするので重心差分とはずれ得る。
            rounding = .5e-6*9.80665*(b-a)/fps+1e-7
            residual = integrated-dv(y)+dv(x)
            # 滞空を自由落下としたとき、重心の差分からどれだけ外れたか。支持力は補わない。
            flight = 0.
            for j in range(x,y+1):
                if not rows[j]["foot_contact"]:
                    dz = rows[j+1]["com_m"][2]-2*rows[j]["com_m"][2]+rows[j-1]["com_m"][2]
                    flight += (-9.80665/fps-dz*fps)*(.5 if j in (x,y) else 1.)
            item.update(checked=True,impulse_m_s=round(integrated,7),delta_v_m_s=round(dv(y)-dv(x),7),
                        flight_residual_m_s=round(flight,7),support_residual_m_s=round(residual-flight,7),
                        residual_m_s=round(residual,7),rounding_m_s=round(rounding,8),
                        within_rounding=abs(residual)<=rounding,
                        airborne=sum(not q["foot_contact"] for q in rows[x:y+1]))
    return out
