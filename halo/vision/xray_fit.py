# Copyright (c) 2026 Lida
"""XR06。平行移動だけを別案にする。観測法は点番号・正解の頂点を使わない。"""
import numpy as np
from .xray_view import inside, cloud
from ..core.coords import m_to_mm, mm_to_m


def observed(pairs, cams, k, axes, coarse=False):
    """可視面の局所接平面までの距離を多視点で最小化する。"""
    equations,edges,pitches = [],[],[]
    for (a,b),cam in zip(pairs,cams):
        use = inside(a[0]==k)&inside(b[0]==k)
        if not use.any():
            continue
        v,p,w,h = cam
        if p[3,2]==0:
            for axis,(x,y) in enumerate(zip(np.where(a[0]==k)[::-1],np.where(b[0]==k)[::-1])):
                if min(x.min(),y.min())==0 or max(x.max(),y.max())>=(w,h)[axis]-1:
                    continue
                shift = np.array([x.min()-y.min(),x.max()-y.max()])
                if np.ptp(shift)<=1:
                    scale = (w,-h)[axis]*p[axis,axis]/2
                    edges.append(np.r_[v[axis,axes],shift.mean()/scale])
                    pitches.append(1/abs(scale))
        grid = np.zeros((*use.shape,3))
        mask = a[0]==k
        grid[mask] = cloud(a[2],mask,cam)
        y,x = np.where(use)
        n = np.cross(grid[y,x+1]-grid[y,x-1],grid[y+1,x]-grid[y-1,x])
        n /= np.maximum(np.linalg.norm(n,axis=1,keepdims=True),1e-15)
        diff = grid[use]-cloud(b[2],use,cam)
        equations.append(np.c_[n[:,axes],np.sum(n*diff,1)])
    if not equations:
        return None
    # 最初だけ、複数方向で両端の移動が一致すれば大きな横ずれを先に戻す。
    if coarse and len(edges)>=len(axes)+2:
        E = np.array(edges)
        shift,_,rank,_ = np.linalg.lstsq(E[:,:-1],E[:,-1],rcond=.01)
        if (rank==len(axes) and np.max(abs(E[:,:-1]@shift-E[:,-1])/pitches)<=1
                and np.linalg.norm(shift)>2*max(pitches)):
            return shift
    eq = np.vstack(equations)
    A,d = eq[:,:-1],eq[:,-1]
    wt = np.ones(len(d))
    for _ in range(5):
        sol,_,rank,s = np.linalg.lstsq(A*wt[:,None],d*wt,rcond=1e-4)
        if rank<len(axes) or s[-1]<.01*s[0]:
            if not edges:
                return None
            extra = np.array(edges)
            aug = np.vstack([A*wt[:,None],extra[:,:-1]])
            sol,_,rank,_ = np.linalg.lstsq(aug,np.r_[d*wt,extra[:,-1]],rcond=.001)
            if rank<len(axes):
                return None
        residual = np.abs(A@sol-d)
        wt = np.minimum(1.,max(1e-7,2*np.median(residual))/np.maximum(residual,1e-12))**.5
    return sol


def moved(scene,part,delta):
    v,t = scene[part]
    return {**scene,part:(v+delta,t)}


def loss(row,part):
    values = [v["parts"][part] for v in row["views"]]
    return sum(a.get("p95_mm",0)+a["outline_px"]/max(1,a["valid_px"]) for a in values)


def guard(old,new,part):
    if new["hold"] or any(a["parts"][part]["checked"] and not b["parts"][part]["checked"]
                          for a,b in zip(old["views"],new["views"])):
        return "missing"
    def added(a,b):
        return bool(set(map(tuple,b))-set(map(tuple,a)))
    for a,b in zip(old["contacts"],new["contacts"]):
        if added(a["faces"],b["faces"]) or b["length_mm"]>a["length_mm"]+1e-6:
            return "crossing"
        if b["expected"]=="touch" and b["gap_mm"]>a["gap_mm"]+1e-6:
            return "support"
    for a,b in zip(old["views"],new["views"]):
        for x,y in zip(a["exposure"],b["exposure"]):
            if added(x["visible"],y["visible"]):
                return "exposure"
    if loss(new,part)>=loss(old,part)-1e-10:
        return "no_improvement"


def collision_guard(scene,trial,part):
    """指定のない相手とも新たな交差ができないか、移動後の全隣接部品を照合。"""
    from ..quality.cross import crossing
    v = trial[part][0]
    lo,hi = v.min(0),v.max(0)
    for name,(w,u) in scene.items():
        if name==part or (w.max(0)<lo).any() or (w.min(0)>hi).any():
            continue
        def pairs(model):
            raw = crossing(*model[part],w,u)
            return set(zip(raw["i"],raw["j"],raw["flat"]))
        current = pairs(trial)
        if current and current-pairs(scene):
            return name


def fit(spec,reference,scene,names,cams,base,pairs,evaluate,protect):
    if set(spec)!={"part","method","axes","limit_mm"} or type(spec["limit_mm"]) not in (int,float):
        raise ValueError("補正はpart・method・axes・limit_mmを指定")
    part = spec["part"]
    mode = spec["method"]
    axes = spec["axes"]
    limit = mm_to_m(spec["limit_mm"])
    if (not isinstance(axes,list) or not axes or any(type(i)!=int or i not in range(3) for i in axes)
            or len(set(axes))!=len(axes) or mode not in ("points","views") or not np.isfinite(limit)
            or limit<=0 or part not in reference or part not in scene or part not in names):
        raise ValueError("補正対象・軸・上限・方式を確認してください")
    if part in protect or base["hold"]:
        return dict(accepted=False,reason="protected_or_missing")
    v,t = scene[part]
    r,u = reference[part]
    if mode=="points" and (v.shape!=r.shape or not np.array_equal(t,u)):
        return dict(accepted=False,reason="correspondence")
    total = np.zeros(3)
    attempts = []
    stop = "round_limit"
    current = base
    trial = scene
    for _ in range(3):
        step = np.zeros(3)
        if mode=="views":
            estimate = observed(pairs,cams,names.index(part),axes,not attempts)
            if estimate is None:
                stop = "underdetermined"
                break
            step[axes] = estimate
        else:
            step[axes] = np.median(r-trial[part][0],0)[axes]
        if np.linalg.norm(step)<1e-10:
            stop = "converged"
            break
        delta = total+step
        if np.linalg.norm(delta)>limit+1e-12:
            stop = "limit"
            break
        proposal = moved(scene,part,delta)
        row,pics = evaluate(proposal)
        reason = guard(current,row,part)
        if not reason:
            conflict = collision_guard(trial,proposal,part)
            if conflict:
                reason = "intersection:"+conflict
        attempts.append(dict(delta_mm=m_to_mm(delta).tolist(),reason=reason,
                             score=loss(row,part),views=row["views"],contacts=row["contacts"]))
        if reason:
            stop = reason
            break
        current,pairs,trial,total = row,pics,proposal,delta
    return dict(part=part,method=mode,initial=loss(base,part),attempts=attempts,
                delta_mm=m_to_mm(total).tolist(),accepted=bool(np.linalg.norm(total)),reason=stop)
