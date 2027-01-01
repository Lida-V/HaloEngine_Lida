"""AP08。股関節の曲げを変えず、体の平行移動と足首の小さな回転で接地と加速度を両立する。"""
from copy import copy

import numpy as np
from scipy.spatial.transform import Rotation

from .. import film
from ..move import audit
from . import contact,settle

MAX_MM = 1.5
MAX_RAD = np.deg2rad(.6)
TARGET = 1.92


def project(tracks,rows,fps,height,limits,protect):
    """単位はmm。正面・側面で3点の二階差を上限の円内へ交互に射影。"""
    n = len(rows)
    if n<3 or any(not {"frame","foot_contact","sole"}<=row.keys() for row in rows):
        return None
    if any(np.shape(t)!=(n,3) or not np.isfinite(np.asarray(t,dtype=float)).all() for t in tracks.values()):
        return None
    fixed = np.array([r["frame"] in protect or not r["foot_contact"] for r in rows])
    fixed[[0,-1]] = True
    lo,hi = np.zeros(n),np.zeros(n)
    for i,row in enumerate(rows):
        pair = row["sole"]
        if set(pair)!=set("LR") or any(q["platform"] is not None for q in pair.values()):
            return None
        if fixed[i]:
            continue
        gaps = [q["gap_mm"] for q in pair.values() if q["support"]]
        if not gaps or not np.isfinite(gaps).all():
            return None
        lo[i] = max(0.,-TARGET-min(gaps))
        hi[i] = .95
        if max(gaps)>contact.LIMIT_MM and min(gaps)>-TARGET:
            # 浮きだけのときは他方を沈めない範囲で下げ、残りを足首で補う。
            lo[i] = max(-.95,-TARGET-min(gaps))
            hi[i] = max(lo[i],TARGET-max(gaps))
        if lo[i]>hi[i]:
            return None
    delta = np.zeros((n,3))
    delta[:,2] = np.clip(0.,lo,hi)
    # 幅3の窓が重ならない組に分け、同じ窓の修正は動かせるコマだけに配る。
    ops = []
    for name,points in tracks.items():
        diff = np.diff(np.asarray(points)*1000,n=2,axis=0)
        limit = limits[name]*height*1000/fps**2
        for start in range(3):
            idx = np.arange(start,n-2,3)
            window = idx[:,None]+np.arange(3)
            coeff = np.array([1.,-2.,1.])*(~fixed[window])
            coeff /= np.maximum(1,(coeff**2).sum(axis=1,keepdims=True))
            ops.append((idx,window,coeff,diff[idx],limit))
    for _ in range(48):
        previous = delta.copy()
        for idx,window,coeff,diff,limit in ops:
            a = diff+delta[idx]-2*delta[idx+1]+delta[idx+2]
            for axis in (0,1):
                axes = [axis,2]
                v = a[:,axes]
                length = np.linalg.norm(v,axis=1,keepdims=True)
                excess = v*np.maximum(0,1-limit/np.maximum(length,1e-9))
                delta[window[:,:,None],axes] -= coeff[:,:,None]*excess[:,None,:]
                a[:,axes] -= excess
            delta[:,2] = np.clip(delta[:,2],lo,hi)
        if np.max(abs(delta-previous))<1e-6:
            break
    if np.max(np.linalg.norm(delta,axis=1))>MAX_MM:
        return None
    return delta


def validate(items,protected):
    if not isinstance(items,list) or not items:
        raise ValueError("接地と軌道の同時補正にはコマ別変位が必要です")
    seen = set()
    for item in items:
        if not isinstance(item,dict) or set(item)!={"frame","mm"}:
            raise ValueError("接地と軌道の変位が不正です")
        f = item["frame"]
        if type(f)!=int or f<0 or f in seen or f in protected:
            raise ValueError("補正コマの重複・範囲・保護指定を確認してください")
        seen.add(f)
        v = np.asarray(item["mm"])
        if v.shape!=(3,) or v.dtype.kind not in "fiu" or any(type(x) not in (int,float) for x in item["mm"]) or not np.isfinite(v).all() or np.linalg.norm(v)>MAX_MM:
            raise ValueError("接地と軌道の変位が範囲外です")


def place(s,p,rows,before,items):
    trial = copy(p)
    trial.D,trial.P = p.D.copy(),p.P.copy()
    turns = []
    for item in items:
        f = item["frame"]
        if (not 0<f<p.F-1 or rows[f-1]["shot"]!=rows[f+1]["shot"] or not rows[f]["foot_contact"]
                or set(before[f])!=set("LR") or any(v["platform"] is not None for v in before[f].values())):
            raise ValueError("支持と固定床のあるカット内部が必要です")
        shot = rows[f]["shot"]
        if (p.props[shot] is not None or "grip_gap_cm" in p.report["shots"][shot]
                or any(p.shots[shot].get(k) for k in ("timing","foreshorten"))):
            raise ValueError("道具・時間演出・短縮表現のあるカットは同時補正できません")
        root = p.root[f]
        shift = np.asarray(item["mm"])*.001
        trial.P[:,f] += np.linalg.solve(root[:3,:3],shift)
        for side,q in before[f].items():
            error = q["gap_mm"]+item["mm"][2]-TARGET
            if not q["support"] or error<=0:
                continue
            # 浮く側の接触点と足首の水平距離を腕として、足首の下の骨を一体で回す。
            ankle = s.rig.i["Foot."+side]
            lever = np.asarray(q["point_m"])-(root[:3,:3]@p.P[ankle,f]+root[:3,3])
            axis = np.cross(lever,[0.,0.,-1.])
            length = np.linalg.norm(axis)
            if length<.02 or .001*error/length>MAX_RAD:
                raise ValueError("足首の回転範囲外です")
            angle = .001*error/length
            world = Rotation.from_rotvec(axis*(angle/length)).as_matrix()
            rot = np.linalg.solve(root[:3,:3],world@root[:3,:3])
            group = {ankle}
            for j,parent in enumerate(s.rig.p):
                if parent in group:
                    group.add(j)
            ids = sorted(group)
            trial.D[ids,f] = rot@p.D[ids,f]
            trial.P[ids,f] = trial.P[ankle,f]+(p.P[ids,f]-p.P[ankle,f])@rot.T
            turns.append(dict(frame=f,side=side,angle_deg=float(np.rad2deg(angle))))
    return trial,turns


def peak(feet):
    return max((q["step_mm"] or 0 for pair in feet for q in pair.values()),default=0)


def apply(s,p,d,report,rows,correction):
    items = d["stride_balance"]
    before = contact.trace(s,p,rows)
    trial,turns = place(s,p,rows,before,items)
    steps = {}
    after = contact.trace(s,trial,rows,steps=steps)
    shifts = {x["frame"]:np.array(x["mm"],float) for x in items}
    # 同じ靴底頂点の水平移動から、ピーク直前の余裕を0.07mm確保する。
    limit = peak(before)
    nudges = {}
    for (f,side),motion in steps.items():
        step = after[f][side]["step_mm"]
        if f in shifts and limit>2 and step>limit-.05 and len(motion):
            change = -np.median(motion,axis=0)*1000*(1-(limit-.07)/step)
            nudges.setdefault(f,[]).append(change)
    for f,changes in nudges.items():
        delta = np.r_[np.mean(changes,axis=0),0.]
        shifts[f] += delta
        if np.linalg.norm(shifts[f])>MAX_MM:
            raise ValueError("水平調整で全身の変位が範囲外です")
        trial.P[:,f] += np.linalg.solve(p.root[f,:3,:3],delta*.001)
    if nudges:
        after = contact.trace(s,trial,rows)
    if peak(after)>limit+.01:
        raise ValueError("軌道補正で足滑りが悪化しました")
    changes = []
    for f,pair in enumerate(after):
        for side,q in pair.items():
            old = before[f][side]
            a,b = old["gap_mm"],q["gap_mm"]
            if old["support"]!=q["support"] or not np.isfinite(b):
                raise ValueError("支持の再計測に失敗しました")
            if q["support"]:
                if abs(b)>max(contact.LIMIT_MM,abs(a)+.01):
                    raise ValueError("支持足の高さが悪化しました")
                if abs(a)>contact.LIMIT_MM:
                    changes.append(dict(frame=f,side=side,before_mm=a,trial_mm=b))
            elif b<min(-contact.LIMIT_MM,a-.01):
                raise ValueError("浮かせた足が床に入りました")
    checked = audit.audit(s,trial,protect=d["protect"])[0]
    blocked,rounding = settle.check_changes(s,p,trial,report["after"],checked["after"])
    if blocked:
        raise ValueError("同時補正で変形が悪化 "+str(blocked[0]))
    trial.A = film.anchors(s.rig,trial.D,trial.P,trial.root,s.spec["character"]["body"]["height"],marks=s.marks)
    report.update(after=checked["after"],ok=checked["ok"])
    info = dict(applied=True,turns=turns,rounding=rounding,
                shifts=[dict(frame=f,mm=v.tolist()) for f,v in shifts.items()])
    if correction["applied"]:
        # 先行する接地補正の履歴は残し、表示には最終姿勢での値を使う。
        drops = list(correction["waist_drop_mm"])
        for f,v in shifts.items():
            drops[f] -= float(v[2])
        updated = [dict(x,drop_mm=drops[x["frame"]],trial_mm=after[x["frame"]][x["side"]]["gap_mm"])
                   for x in correction["changes"]]
        correction = dict(correction,waist_drop_mm=drops,changes=updated)
    elif changes and all(abs(x["trial_mm"])<=contact.LIMIT_MM for x in changes):
        info["previous_settle"] = correction
        drops = [0.]*p.F
        for f,v in shifts.items():
            drops[f] = -float(v[2])
        for change in changes:
            change["drop_mm"] = drops[change["frame"]]
        correction = dict(applied=True,method="stride_balance",changes=changes,blocked=[],waist_drop_mm=drops,
                          rounding=rounding)
    return trial,info,after,correction
