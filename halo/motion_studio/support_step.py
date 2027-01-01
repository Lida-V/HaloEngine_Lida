"""AP08。固定床で同じ靴底の点が滑るときだけ、支持脚の二関節を再計算する。"""
from copy import copy

import numpy as np

from .. import film
from ..core.coords import mm_to_m
from ..move import audit
from ..move.tools import knee_angles,knee_keys
from . import contact,settle


def offsets(steps,protected,target=4.75):
    shifts = {}
    for (f,side),vectors in steps.items():
        if f in protected or f-1 in protected or not len(vectors):
            continue
        norms = np.linalg.norm(vectors,axis=1)
        excess = np.median(norms)-mm_to_m(target)
        if excess<=0:
            continue
        mid = vectors[np.argsort(norms)[(len(norms)-1)//2:len(norms)//2+1]].mean(axis=0)
        move = mid/max(np.linalg.norm(mid),1e-10)*min(mm_to_m(.45),excess*.5)
        for i,sign in ((f-1,1),(f,-1)):
            shifts[i,side] = shifts.get((i,side),0.)+sign*move
    return shifts


def peak(feet):
    return max((v["step_mm"] or 0. for row in feet for v in row.values()),default=0.)


def verify(old,new):
    for a,b in zip(old,new,strict=True):
        for side,x in a.items():
            y = b[side]
            if x["support"]!=y["support"] or x["platform"]!=y["platform"]:
                return "足の支持先が変化"
            if abs(x["gap_mm"]-y["gap_mm"])>.01:
                return "足の高さが変化"
            v,w = x["step_mm"],y["step_mm"]
            if v is not None and (w is None or w>max(5.,v)):
                return "支持足の滑りが増えたか追跡不能"
    if peak(new)>=peak(old)-.01:
        return "最大の滑りを改善できません"


def apply(s,p,d,report,rows):
    steps = {}
    before = contact.trace(s,p,rows,steps=steps)
    info = dict(applied=False,before_mm=peak(before),attempts=[])
    if peak(before)<=5 or any(v["platform"] is not None for row in before for v in row.values()):
        info["reason"] = "固定床で5 mm/コマを超える滑りなし、または移動床"
        return p,info,before
    for target in (4.75,4.95,4.5):
        delta = offsets(steps,set(d["protect"]),target)
        if not delta:
            break
        trial = copy(p)
        trial.P,trial.D,trial.w = p.P.copy(),p.D.copy(),p.w.copy()
        frames = sorted({f for f,_ in delta})
        result = dict(target_mm=target,frames=frames)
        info["attempts"].append(result)
        for f in frames:
            lateral = {side:np.linalg.solve(p.root[f,:3,:3],np.r_[move,0.])
                       for (i,side),move in delta.items() if i==f}
            changed = settle.fit(s.rig,p.D[:,f],p.P[:,f],dict.fromkeys(lateral,0.),s.scale,lateral=lateral)
            if changed is None or changed[2]>.001:
                result["reason"] = "腰の高さを保てません"
                break
            trial.D[:,f],trial.P[:,f],_ = changed
        if "reason" in result:
            continue
        for key,values in knee_keys(knee_angles(s.rig,trial.D)).items():
            if key in p.w:
                trial.w[key] = np.where(np.isin(np.arange(p.F),frames),values,p.w[key])
        after = contact.trace(s,trial,rows)
        result["after_mm"] = peak(after)
        reason = verify(before,after)
        if reason:
            result["reason"] = reason
            continue
        checked = audit.audit(s,trial,protect=d["protect"])[0]
        if audit.regressions(report["after"],checked["after"]):
            result["reason"] = "メッシュまたは関節の異常が増加"
            continue
        report.update(after=checked["after"],ok=checked["ok"])
        trial.A = film.anchors(s.rig,trial.D,trial.P,trial.root,s.spec["character"]["body"]["height"],marks=s.marks)
        info.update(applied=True,after_mm=peak(after),frames=frames)
        return trial,info,after
    info["reason"] = "保護・支持・全身の検査を通る変更なし"
    return p,info,before
