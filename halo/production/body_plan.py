"""AP08 見本なし。既存の型や色は保持し、計測値が目安を超えたところだけを候補にする。"""
from copy import deepcopy

import numpy as np

from .body_view import BANDS,TRACKS,trajectory


def excess(k,v):
    lo,hi = BANDS[k]
    return max(0.,(lo-v)/max(lo,.01),v/hi-1)


def score(view):
    errors = {k:round(excess(k,v),5) for k,v in view["values"].items() if v is not None}
    view["unmet"] = [k for k,v in errors.items() if v>0]
    view["loss"] = round(sum(errors.values()),5)
    return view


def cut(record,f):
    return next((a,a+n-1) for a,n in record["cuts"] if a<=f<a+n)


def longer(edits,record,view,protect):
    """手足の先または重心の急変に関係したキーだけ、前後の移行時間を広げる。"""
    q = deepcopy(edits)
    for e in q:
        if "range" not in e or "frame" not in e or e.get("method")=="finger":
            continue
        part = e["part"]
        if part in ("Pelvis","Spine","Chest","UpperChest"):
            tracks = TRACKS
        elif part.startswith(("Hand","Forearm","UpperArm","Shoulder")):
            tracks = ["Hand."+part[-1]]
        elif part.startswith(("Foot","Toes","UpperLeg","LowerLeg")):
            tracks = ["Foot."+part[-1]]
        else:
            continue
        lo,hi = e["range"]
        if not any(k in view["unmet"] and lo-1<=view["frames"][k]<=hi+1 for k in tracks):
            continue
        start,last = cut(record,e["frame"])
        pad = max(2,round(record["fps"]*.15))
        a,b = max(lo-pad,start),min(hi+pad,last)
        if any(a<=f<=b for f in protect):
            continue
        if part.startswith(("Foot.","Toes.","LowerLeg.","UpperLeg.")):
            if any(row["sole"][part[-1]]["support"] for row in record["timeline"][a:b+1]):
                continue
        e["range"] = [a,b]
    return q


def smooth(record,view,protect):
    """元の動きにある手足や腰の急変。接地中の足を直接移さない。"""
    timeline = record["timeline"]
    for track in TRACKS:
        if track not in view["unmet"]:
            continue
        f = view["frames"][track]
        a,b = cut(record,f)
        lo,hi = max(a,f-3),min(b,f+3)
        if min(f-lo,hi-f)<2 or any(lo<=i<=hi for i in protect):
            continue
        if track.startswith("Foot") and any(row["sole"][track[-1]]["support"] for row in timeline[lo:hi+1]):
            continue
        part = "Pelvis" if track=="com_m" else track
        p = np.array([t[track] for t in timeline[f-1:f+2]])
        move = (p[0]+p[2]-2*p[1])*.33
        limit = .008 if part=="Pelvis" else .025
        move *= min(1,limit/max(1e-9,np.linalg.norm(move)))
        goal = np.array(timeline[f][part])+move
        yield dict(part=part,method="goal",frame=f,range=[lo,hi],goal=goal.round(7).tolist())
    if "balance" in view["unmet"]:
        f = view["frames"]["balance"]
        a,b = cut(record,f)
        if b-a>=4 and not any(a<=i<=b for i in protect):
            r = timeline[f]
            center = np.mean([r[k+"."+s] for k in ("Foot","Toes") for s in "LR"],axis=0)
            move = center[:2]-np.array(r["com_m"][:2])
            goal = np.array(r["Pelvis"])
            goal[:2] += move*min(1,.018/max(1e-9,np.linalg.norm(move)))
            goal[2] -= .002
            yield dict(part="Pelvis",method="goal",frame=f,range=[a,b],hold=[a,b],goal=goal.tolist())


def easing(record,view,protected,height,tracks):
    """隣り合う3点の二階差を抑える最小変位を、動かせるコマだけに分配。"""
    from ..motion_studio.ease_tracks import LIMITS
    protected = set(protected)
    for layer in record.get("surface",{}).get("layers",[]):
        if layer.get("applied"):
            protected.update(layer["attempts"][-1]["frames"])
    # 既に接地補正を戻したコマは同じ脚を再び腰から動かさない。
    blocked = {e["frame"] for e in record.get("settle",{}).get("blocked",[]) if "frame" in e}
    moves = []
    for k in tracks:
        if k not in view["unmet"]:
            continue
        for a,n in record["cuts"]:
            if n<3:
                continue
            v = np.array(view["tracks"][k][a:a+n],float)
            free = np.array([i not in protected and (k=="com_m" or not record["timeline"][i]["sole"][k[-1]]["support"])
                             for i in range(a,a+n)])
            # 脚が伸び切る着地を上下へ押し込まず、直前と直後で速度をつなぐ。
            if k=="com_m":
                for f in blocked:
                    if a<=f<a+n:
                        free[f-a] = False
                for j in range(1,n):
                    if len(record["timeline"][a+j]["foot_contact"])>len(record["timeline"][a+j-1]["foot_contact"]):
                        free[j]=False
            free[0]=free[-1]=False
            change = np.zeros_like(v)
            limit = BANDS[k][1]*.89*height/record["fps"]**2
            for _ in range(12):
                for j in range(n-2):
                    window = slice(j,j+3)
                    w = np.array([1.,-2.,1.])
                    diff = w@(v[window]+change[window])
                    length = np.linalg.norm(diff)
                    w *= free[window]
                    if length<=limit or not w.any():
                        continue
                    step = np.outer(w,diff)*(1-limit/length)/(w@w)
                    change[window] -= step
                    change[window] /= np.maximum(1.,np.linalg.norm(change[window],axis=1,keepdims=True)/LIMITS[k])
            for j in np.flatnonzero(np.linalg.norm(change,axis=1)>.00002):
                moves.append(dict(frame=a+int(j),track=k,move=change[j].round(8).tolist()))
    return moves


def retain_motion(changes,log,old,new):
    """一部のコマが戻された後にピークを増やした三点だけを外す。"""
    if not log or not log.get("skipped"):
        return None
    drop = set(log["skipped"])
    for k in TRACKS:
        threshold = max(old["values"].get(k) or 0,BANDS[k][1])
        for i,v in enumerate(new["curves"][k]):
            if v is not None and v>threshold+.00001:
                drop.update((i-1,i,i+1))
    active = {x["frame"] for x in log["applied"]}
    kept = [x for x in changes["ease_tracks"] if x["frame"] in active-drop]
    if kept and active & drop:
        return dict(ease_tracks=kept)


def proposals(request,locks,model,record,view):
    bad = view["unmet"]
    v = view["values"]
    edits = request.get("edits",[])
    protected = request.get("protect",[])
    plan = record.get("plan",{})
    delayed = None
    keys = ("Foot.L","Foot.R","com_m")
    if ("stride_balance" not in request and plan.get("settle") and {"gait","audit"}<=set(plan.get("tools",[]))
            and not any(plan.get(k) for k in ("pierce","touch","surface","task","dialogue","daily","battle"))
            and any(k in bad for k in ("gap",*keys)) and all(k in view.get("tracks",{}) for k in keys)):
        from ..motion_studio import stride_balance
        limits = {k:BANDS[k][1]-(.18 if k in bad else .05) for k in keys[:2]}
        limits["com_m"] = .975*BANDS["com_m"][1]
        steps = []
        for start,n in record["cuts"]:
            tracks = {k:view["tracks"][k][start:start+n] for k in keys}
            rows = record["timeline"][start:start+n]
            delta = stride_balance.project(tracks,rows,record["fps"],model["body"]["height"],limits,set(protected))
            if delta is not None:
                steps.extend(dict(frame=start+f,mm=q.round(6).tolist()) for f,q in enumerate(delta)
                             if np.linalg.norm(q)>.0001)
        if steps:
            # 平行移動だけで足の急変が残る場合は、先に遊脚を解いてから接地を再計算する。
            offset = np.zeros((len(record["timeline"]),3))
            for item in steps:
                offset[item["frame"]] = np.asarray(item["mm"])*.001
            proposal = "stride_balance",dict(stride_balance=steps)
            if "ease_tracks" not in request and any(
                    k in bad and (trajectory(view["tracks"][k]+offset,record["cuts"],record["fps"],
                                             model["body"]["height"])[0] or 0)>BANDS[k][1] for k in keys[:2]):
                delayed = proposal
            else:
                yield proposal
    if ("step" in bad and plan.get("settle") and "gait" in plan.get("tools",[])
            and not plan.get("pierce") and "support_step" not in request):
        yield "support_step",dict(support_step=True)
    if ("ease_tracks" not in request and "stride_balance" not in request and "gait" in plan.get("tools",[]) and plan.get("settle")
            and not plan.get("pierce") and "tracks" in view):
        for keys in (("Foot.L","Foot.R","com_m"),("Foot.L","Foot.R"),("com_m",)):
            steps = easing(record,view,protected,model["body"]["height"],keys)
            if steps:
                yield "ease_tracks",dict(ease_tracks=steps)
    if delayed:
        yield delayed
    if "outline" in bad and not protected and "outline_mm" not in locks and view["look"]["preset"]=="toon":
        width = view["look"]["outline_mm"]
        for step in (.8,1.6):
            if width<4:
                yield "outline",dict(outline_mm=min(4.,round(width+step,3)))
    # 同じ部品の別の面も候補にする。先行する補正の順番と署名は全身検査で照合する。
    layers = request.get("surface",[])
    fixed = {}
    for layer in record.get("surface",{}).get("layers",[]):
        if layer.get("applied") and layer.get("attempts"):
            fixed.setdefault(layer["part"],set()).add(layer["attempts"][-1]["face"])
    faces = {}
    for event in record["audit"]["after"]:
        if event["kind"] not in ("collapse","stretch") or event["frame"] in protected:
            continue
        name = event["part"]
        if name in layers and (name not in fixed or "face" not in event or event["face"] in fixed[name]):
            continue
        faces.setdefault(name,[]).append(event)
    def clothing(name):
        return any(w in name.lower() for w in ("sleeve","kimono","blouse","shirt","_top","上衣","胴着","袖","長手袋","腕の銀の飾り"))
    for name in sorted(faces,key=lambda k:(not clothing(k),any(x["count"]>1 for x in faces[k]),len(faces[k]),k)):
        upper = clothing(name)
        if layers and not upper:
            continue
        if not layers and name.startswith("Halo_Sleeve") and "sleeve_puff" not in locks.get("outfit",{}):
            continue
        edit = dict(surface=[*layers,name])
        if upper and locks.get("drape_search") is not False:
            edit["drape_search"] = True
        yield "surface",edit
    if plan.get("surface"):
        yield from motion_candidates(record,view,edits,protected)
    shape = {}
    def design(section,key,value):
        if not protected and key not in locks.get(section,{}) and (model[section][key] is None or abs(model[section][key]-value)>.0005):
            shape.setdefault(section,{})[key] = round(float(value),4)
    if "leg" in bad:
        # 股関節の高さは身長比。未指定の素体では足首までの長さに足の高さを足す。
        hip = model["body"]["at_hip"]
        if hip is None:
            hip = v["leg"]+.06
        target = .43 if v["leg"]<.40 else .51
        design("body","at_hip",np.clip(hip+target-v["leg"],.38,.64))
    if "arm" in bad:
        ratio = .27 if v["arm"]<.25 else .33
        design("body","arm_length",np.clip(model["body"]["arm_length"]*ratio/v["arm"],.70,1.30))
    if "shoulder" in bad:
        ratio = .18 if v["shoulder"]<.16 else .23
        design("body","shoulder_width",np.clip(model["body"]["shoulder_width"]*ratio/v["shoulder"],.70,1.30))
    if "hair" in bad and model["hair"]["style"] not in ("chart","none"):
        design("hair","bangs",max(.5,model["hair"]["bangs"]-min(.25,v["hair"]+.04)))
    if "hem" in bad and model["outfit"]["type"]=="dress":
        value = model["outfit"]["skirt_flare"]-(v["hem"]-.53)*model["body"]["height"]*.54
        design("outfit","skirt_flare",max(.05,value))
    if any(e.get("part","").startswith("Halo_Sleeve") and e["kind"]=="collapse" for e in record["audit"]["after"]):
        design("outfit","sleeve_puff",min(.06,model["outfit"]["sleeve_puff"]+.01))
    jobs = {}
    for section,fields in shape.items():
        jobs[section] = {**request.get(section,{}),**fields}
    retimed = longer(edits,record,view,protected)
    if retimed!=edits:
        jobs["edits"] = retimed
    settling = record.get("plan",{}).get("settle",request.get("settle"))
    if not protected and not settling and "settle" not in locks and any(k in bad for k in ("gap","step")):
        jobs["settle"] = True
    if len(jobs)>1:
        yield "combined",jobs
    # 前髪の境界が目の目印にかかる場合がある。弱め・強め・元の髪を保持の順でも試す。
    if "hair" in jobs:
        current = model["hair"]["bangs"]
        diff = jobs["hair"]["bangs"]-current
        for factor in (.6,1.4):
            alt = deepcopy(jobs)
            alt["hair"]["bangs"] = round(max(.5,current+factor*diff),4)
            yield "fringe",alt
        if len(jobs)>1:
            yield "keep_hair",{k:v for k,v in jobs.items() if k!="hair"}
    for k in ("edits","settle","hair","outfit","body"):
        if k in jobs:
            yield k,{k:jobs[k]}
    if not plan.get("surface"):
        yield from motion_candidates(record,view,edits,protected)


def motion_candidates(record,view,edits,protected):
    for e in smooth(record,view,protected):
        # 明示した決めの区間は動かさない。
        if any(e["range"][0]<=x.get("hold",[x["frame"]]*2)[1] and
               x.get("hold",[x["frame"]]*2)[0]<=e["range"][1] for x in edits):
            continue
        yield e["part"],dict(edits=[*edits,e])
