# Copyright (c) 2026 Lida
"""MP17。足の向きと水平位置を保ち、二本の骨で届く範囲だけ高さを変える。"""
from copy import copy
import numpy as np

from ..core.coords import mm_to_m,m_to_mm
from ..move import audit
from ..move.tools import between,knee_angles,knee_keys,Z
from . import contact

MAX_GAP_MM = 8.
MAX_DROP_MM = 3.5


def fit(rig,D,P,offsets,scale,minimum=0.,lateral=None):
    """前後に分配した腰の移動を下限に、支持脚が届く範囲を解く。"""
    legs = {}
    drop = minimum
    for sd in "LR":
        u,k,f = [rig.i[key+"."+sd] for key in ("UpperLeg","LowerLeg","Foot")]
        thigh,shin = P[k]-P[u],P[f]-P[k]
        a,b = np.linalg.norm(thigh),np.linalg.norm(shin)
        target = P[f]+offsets.get(sd,0.)*Z
        if lateral and sd in lateral:
            target = target+lateral[sd]
        v = target-P[u]
        limit = (a+b)*.9998
        if v[:2]@v[:2]>=limit**2:
            return None
        if sd in offsets:
            drop = max(drop,-v[2]-np.sqrt(limit**2-v[:2]@v[:2]))
        legs[sd] = u,k,f,thigh,shin,a,b,target
    if m_to_mm(drop*scale)>MAX_DROP_MM:
        return None
    pose = D.copy()
    for sd,(u,k,f,thigh,shin,a,b,target) in legs.items():
        if not drop and sd not in offsets:
            continue
        v = target-P[u]+drop*Z
        length = np.linalg.norm(v)
        if not abs(a-b)<length<a+b:
            return None
        e = v/length
        source = thigh+shin
        pole = thigh-source*(source@thigh)/(source@source)
        pole -= e*(e@pole)
        if np.linalg.norm(pole)<1e-6:
            return None
        x = (a*a-b*b+length*length)/(2*length)
        direction = e*x+pole/np.linalg.norm(pole)*np.sqrt(max(0.,a*a-x*x))
        pose[u] = between(thigh,direction)@D[u]
        pose[k] = between(shin,v-direction)@D[k]
    rig.helpers(pose,{"ElbowBend.L","ElbowBend.R"})
    if audit.angle(pose,D).max()>6.:
        return None
    # 親から子への元の相対位置を保ち、関節以外の補助骨にも伝える。
    pos = P.copy()
    for i,parent in enumerate(rig.p):
        if rig.names[i]=="Pelvis":
            pos[i] -= drop*Z
        elif parent>=0:
            pos[i] += (pos[parent]-P[parent])+(pose[parent]-D[parent])@(rig.H[i]-rig.H[parent])
    if any(np.linalg.norm(pos[leg[2]]-leg[-1])*scale>mm_to_m(.01) for leg in legs.values()):
        return None
    return pose,pos,m_to_mm(drop*scale)


def propose(s,p,rows,before,protect):
    trial = copy(p)
    trial.P,trial.D,trial.w = p.P.copy(),p.D.copy(),p.w.copy()
    changes = []
    mask = np.zeros(p.F,bool)
    targets = {}
    floor = np.zeros(p.F)
    valid = np.zeros(p.F,bool)
    for f,(pair,row) in enumerate(zip(before,rows)):
        shot = row["shot"]
        if f in protect or set(pair)!=set("LR"):
            continue
        if p.props[shot] is not None or "grip_gap_cm" in p.report["shots"][shot]:
            continue
        if any(p.shots[shot].get(k) for k in ("timing","foreshorten")):
            continue
        valid[f] = bool(row["foot_contact"])
        offsets = {}
        for sd,v in pair.items():
            g = v["gap_mm"]
            if v["support"] and contact.LIMIT_MM<abs(g)<=MAX_GAP_MM:
                offsets[sd] = mm_to_m(np.clip(np.copysign(1.75,g)-g,-4.,4.))/s.scale
        if not offsets:
            continue
        fitted = fit(s.rig,p.D[:,f],p.P[:,f],offsets,s.scale)
        if fitted is None or (fitted[2]>0 and row["foot_contact"]!="LR"):
            continue
        targets[f] = offsets
        floor[f] = max(fitted[2],m_to_mm(max(0.,-min(offsets.values()))*s.scale)*.78)
    # 同一カットで支持の続くコマへ腰の移動を分配。足首目標は変えない。
    width = max(2,round(p.fps*.125))
    blend = floor.copy()
    for f in targets:
        for sign in (-1,1):
            for distance in range(1,width):
                j = f+sign*distance
                if not 0<=j<p.F or not valid[j] or rows[f]["shot"]!=rows[j]["shot"]:
                    break
                blend[j] = max(blend[j],floor[f]*.5*(1+np.cos(np.pi*distance/width)))
    for f in sorted(set(targets)|set(np.flatnonzero(blend))):
        offsets = targets.get(f,{})
        fitted = fit(s.rig,p.D[:,f],p.P[:,f],offsets,s.scale,mm_to_m(blend[f])/s.scale)
        if fitted is None:
            return p,[]
        trial.D[:,f],trial.P[:,f],drop = fitted
        mask[f] = True
        for sd in offsets:
            changes.append(dict(frame=f,side=sd,drop_mm=round(drop,5),before_mm=before[f][sd]["gap_mm"]))
    if changes:
        for key,values in knee_keys(knee_angles(s.rig,trial.D)).items():
            if key in p.w:
                trial.w[key] = np.where(mask,values,p.w[key])
    return trial,changes


def refine(s,p,trial,rows,before,changes):
    """脚の回転で靴底も動く。固定床でのみ実際の支持点から微調整し、従来の判定へ戻す。"""
    hip = s.rig.i["Pelvis"]
    drops = p.P[hip,:,2]-trial.P[hip,:,2]
    touched = {(q["frame"],q["side"]) for q in changes}
    moving = {f for f,_ in touched}|set(np.flatnonzero(drops>1e-10))
    if any(v["platform"] is not None for f in moving for v in before[f].values()):
        return False
    offsets,xy = {},{}
    for f in moving:
        for sd in "LR":
            j = s.rig.i["Foot."+sd]
            offsets[f,sd] = trial.P[j,f,2]-p.P[j,f,2]
            xy[f,sd] = np.zeros(2)
    for _ in range(6):
        steps = {}
        after = contact.trace(s,trial,rows,steps=steps)
        if not guard(before,after,changes):
            return True
        for f,sd in offsets:
            if (f,sd) not in touched:
                offsets[f,sd] += mm_to_m(before[f][sd]["gap_mm"]-after[f][sd]["gap_mm"])/s.scale
        # 連続する支持点の中央値を上限とする。前後のコマに分けて小さな平行移動を配る。
        delta = {k:np.zeros(2) for k in xy}
        for _pass in range(6):
            for (f,sd),vec in steps.items():
                limit = before[f][sd]["step_mm"]
                left,right = (f-1,sd),(f,sd)
                count = int(left in xy)+int(right in xy)
                if not count or limit is None:
                    continue
                v = vec+delta.get(right,0.)-delta.get(left,0.)
                norm = np.linalg.norm(v,axis=1)
                diff = np.median(norm)-mm_to_m(limit)
                if diff<=1e-8:
                    continue
                mid = v[np.argsort(norm)[(len(v)-1)//2:len(v)//2+1]].mean(axis=0)
                move = mid/max(np.linalg.norm(mid),1e-10)*diff/count
                if left in delta:
                    delta[left] += move
                if right in delta:
                    delta[right] -= move
        for f in moving:
            dz,shift = {},{}
            for sd in "LR":
                xy[f,sd] += delta[f,sd]
                if np.linalg.norm(xy[f,sd])>mm_to_m(.5):
                    return False
                dz[sd] = offsets[f,sd]
                shift[sd] = np.linalg.solve(p.root[f,:3,:3],np.r_[xy[f,sd],0.])
            fitted = fit(s.rig,p.D[:,f],p.P[:,f],dz,s.scale,drops[f],shift)
            if fitted is None:
                return False
            trial.D[:,f],trial.P[:,f],_ = fitted
        for key,values in knee_keys(knee_angles(s.rig,trial.D)).items():
            if key in p.w:
                trial.w[key] = np.where(np.isin(np.arange(p.F),list(moving)),values,p.w[key])
    return not guard(before,contact.trace(s,trial,rows),changes)


def guard(before,after,changes):
    touched = {(x["frame"],x["side"]) for x in changes}
    for f,(a,b) in enumerate(zip(before,after)):
        for sd,old in a.items():
            new = b[sd]
            if old.get("platform")!=new.get("platform"):
                return "補正で足の支持先が変化"
            old_gap,new_gap = old["gap_mm"],new["gap_mm"]
            if (f,sd) in touched:
                if abs(new_gap)>=abs(old_gap)-.01 or new_gap < min(-contact.LIMIT_MM,old_gap):
                    return "接地の改善なし、または沈みが増加"
            elif abs(new_gap-old_gap)>.01:
                return "補正対象外の足に影響"
            if old["step_mm"] is not None:
                if new["step_mm"] is None or new["step_mm"]>old["step_mm"]+.01:
                    return "支持足の水平移動が増加、または追跡不能"
    return None


def check_changes(s,p,trial,baseline,events):
    """丸め候補だけ、腰の平行移動を除いた同一の座標原点で該当部品の全可視面を再検査。"""
    if not audit.regressions(baseline,events):
        return [],[]
    from .. import film
    fixed = copy(trial)
    pelvis = s.rig.i["Pelvis"]
    fixed.P = trial.P+(p.P[pelvis]-trial.P[pelvis])[None,:,:]
    driven = {k:np.broadcast_to(np.ravel(a),(p.F,)) for k,a in s.base.drive(fixed.D).items()}
    cuts = film.shot_frames(p.shots,p.fps)
    blocked,rounding = [],[]
    surfaces = {}
    for e in events:
        if not audit.regressions(baseline,[e]):
            continue
        f = e["frame"]
        if e["kind"] not in ("collapse","stretch") or np.array_equal(p.P[pelvis,f],trial.P[pelvis,f]):
            blocked.append(e)
            continue
        prior = [v for v in baseline if all(v.get(k)==e[k] for k in ("frame","kind","part","face"))]
        if not prior or e["count"]>prior[0]["count"] or abs(e["ratio"]-prior[0]["ratio"])>.0001:
            blocked.append(e)
            continue
        name = e["part"]
        if name not in surfaces:
            surfaces[name] = audit.Surface(s.base.parts[name],s.rig,s.scale)
        sf = surfaces[name]
        shot = next(q for q,(a,n) in zip(p.shots,cuts) if a<=f<a+n)
        v = sf.vertices(*audit.frame_data(s,fixed,shot,f,driven))
        local = list(sf.events([sf.measure(v)],f))
        if audit.regressions(baseline,local):
            blocked.append(e)
        else:
            rounding.append(dict(event=e,original_ratio=prior[0]["ratio"],rechecked=local))
    return blocked,rounding


def _stance(p,d,before,*,partial=False):
    """静止両足の手振り。膝を曲げず、測定した共通の高さだけ全身を並進する。"""
    if (len(p.shots)!=1 or not isinstance(p.shots[0].get("motion"),dict)
            or p.shots[0]["motion"].get("type")!="idle"):
        return None
    edits = d.get("edits",[])
    if not any(e["method"]=="goal" and e["part"] in ("Hand.L","Hand.R") for e in edits):
        return None
    # 先頭の手を全編で固定する場合、全コマ共通の平行移動なら固定差は変わらない。
    locked = [e for e in edits if "constraint" in e]
    if locked:
        if (len(locked)!=1 or d.get("protect") or locked[0]["constraint"]!={"type":"lock"}
                or locked[0]["part"] not in ("Hand.L","Hand.R")
                or not any(e["method"]=="goal" and e.get("space")=="chest"
                           and e["part"]!=locked[0]["part"] for e in edits)):
            return None
        edits = [e for e in edits if "constraint" not in e]
    # 固定点・床以外の支持先・世界座標で与えた目標・既存の別補正を保つ。
    if (any(e.get("keep") or e["part"] not in ("Head","UpperChest","Hand.L","Hand.R","Forearm.L","Forearm.R")
            or (e["method"]=="goal" and e.get("space")!="chest") for e in edits)
            or any(d.get(k) for k in ("pierce","touch","handoff","pins","surface","joints","weights"))
            or p.props[0] is not None or "grip_gap_cm" in p.report["shots"][0]
            or any(p.shots[0].get(k) for k in ("timing","foreshorten"))):
        return None
    if not before or any(set(pair)!=set("LR") for pair in before):
        return None
    values = [hit for pair in before for hit in pair.values()]
    if any(not x["support"] or x["platform"] is not None or (x["step_mm"] or 0.)>.01 for x in values):
        return None
    if any(x["step_mm"] is None for pair in before[1:] for x in pair.values()):
        return None
    gaps = [x["gap_mm"] for x in values]
    if (not np.isfinite(gaps).all() or np.ptp(gaps)>.01 or min(map(abs,gaps))<=contact.LIMIT_MM
            or max(map(abs,gaps))>contact.LIMIT_MM+.75):
        return None
    # 高さがわずかに異なる場合は最大誤差を最小にする中点。保護コマから1コマ1mm以内でつなぐ。
    lift = -.5*(max(gaps)+min(gaps))
    if partial:
        lift = np.sign(lift)*min(1.,2*(abs(lift)-1.75))
    ramp = max(2,int(np.ceil(abs(lift))))
    protected = set(d["protect"])
    trial = copy(p)
    trial.P = p.P.copy()
    changes = []
    for f,pair in enumerate(before):
        if f in protected:
            continue
        distance = next((i for i in range(1,ramp) if f-i in protected or f+i in protected),ramp)
        dz = lift*distance/ramp
        trial.P[:,f] += np.linalg.solve(p.root[f,:3,:3],mm_to_m(dz)*Z)
        for sd in "LR":
            changes.append(dict(frame=f,side=sd,drop_mm=round(float(-dz),5),before_mm=pair[sd]["gap_mm"]))
    return (trial,changes) if changes else None


def _checked_stance(s,p,d,report,rows,before,*,partial=False):
    alternative = _stance(p,d,before,partial=partial)
    if not alternative:
        return None
    trial,changes = alternative
    soles = contact.trace(s,trial,rows)
    if guard(before,soles,changes):
        return None
    checked = audit.audit(s,trial,protect=d["protect"])[0]
    blocked,rounding = check_changes(s,p,trial,report["after"],checked["after"])
    if blocked:
        return None
    for item in changes:
        item["trial_mm"] = soles[item["frame"]][item["side"]]["gap_mm"]
    result = dict(method="stance",changes=changes,rounding=rounding,partial=partial)
    return trial,soles,checked,result


def _accept(s,p,report,trial,after,checked,result):
    report.update(after=checked["after"],ok=checked["ok"])
    pelvis = s.rig.i["Pelvis"]
    shift = m_to_mm((p.P[pelvis,:,2]-trial.P[pelvis,:,2])*s.scale)
    result.update(applied=True,waist_drop_mm=shift.round(5).tolist())
    from .. import film
    trial.A = film.anchors(s.rig,trial.D,trial.P,trial.root,s.spec["character"]["body"]["height"],marks=s.marks)
    return trial,result,after


def apply(s,p,d,report,rows):
    before = contact.trace(s,p,rows)
    stance = _checked_stance(s,p,d,report,rows,before)
    if stance:
        return _accept(s,p,report,*stance)
    if any("constraint" in e for e in d.get("edits",[])):
        stance = _checked_stance(s,p,d,report,rows,before,partial=True)
        if stance:
            return _accept(s,p,report,*stance)
        return p,dict(applied=False,changes=[],reason="手足の指定を保てる共通の高さ補正なし"),before
    trial,changes = propose(s,p,rows,before,set(d["protect"]))
    result = dict(applied=False,changes=changes)
    if not changes:
        result["reason"] = "対象なし、または保護・道具・時間演出・補正範囲外"
        return p,result,before
    after = contact.trace(s,trial,rows)
    if "gait" in d.get("tools",()) and guard(before,after,changes):
        result["refined"] = refine(s,p,trial,rows,before,changes)
        after = contact.trace(s,trial,rows)
    for item in changes:
        item["trial_mm"] = after[item["frame"]][item["side"]]["gap_mm"]
        if result.get("refined"):
            i,f = s.rig.i["Pelvis"],item["frame"]
            item["drop_mm"] = round(float(m_to_mm((p.P[i,f,2]-trial.P[i,f,2])*s.scale)),5)
    reason = guard(before,after,changes)
    if result.get("refined") is False and not reason:
        reason = "足裏の再補正を完了できませんでした"
    if reason is None:
        checked = audit.audit(s,trial,protect=d["protect"])[0]
        blocked,result["rounding"] = check_changes(s,p,trial,report["after"],checked["after"])
        if blocked:
            result["blocked"] = blocked
            reason = "全身再検査で新規・悪化候補あり"
            alternative = _checked_stance(s,p,d,report,rows,before,partial=True)
            if alternative:
                alternative[-1]["rejected"] = result
                return _accept(s,p,report,*alternative)
    if reason:
        result["reason"] = reason
        return p,result,before
    return _accept(s,p,report,trial,after,checked,result)
