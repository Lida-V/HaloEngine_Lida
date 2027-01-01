# Copyright (c) 2026 Lida
"""MP15。描画用の4本の重み・表情・遠近補正を含む足の地形距離。"""
import numpy as np
from ..core.coords import m_to_mm,mm_to_m
from ..move.audit import Surface,frame_data
from .decks import Floors,continuous

LIMIT_MM = 2.
METHOD = "surface4-terrain-v1"


def samples(s):
    """可視面上で足の骨が主に動かす頂点を抽出。衣装名や世界の左右には依存しない。"""
    rig = s.rig
    groups = {side:[] for side in "LR"}
    sources = []
    for part in s.base.parts.values():
        if not part.W or part.name in getattr(s.base,"helpers",()):
            continue
        if not any(f"{bone}.{sd}" in part.W for sd in "LR" for bone in ("Foot","Toes","LowerLeg")):
            continue
        sf = Surface(part,rig,s.scale)
        if not len(sf.used) or sf.weights is None:
            continue
        used = sf.used[~sf.unbound[sf.used]]
        if not len(used):
            continue
        main = np.asarray(sf.weights[used].argmax(axis=1)).ravel()
        for side in "LR":
            foot,toe,leg = [rig.i[k+"."+side] for k in ("Foot","Toes","LowerLeg")]
            low = part.V[used,2] <= rig.H[foot,2]
            ids = used[(main==foot)|(main==toe)|((main==leg)&low)]
            if len(ids):
                groups[side].append((len(sources),ids))
        if any(v and v[-1][0]==len(sources) for v in groups.values()):
            sources.append(sf)
    return sources,groups


def displacement(previous,points,gap,scale=1.):
    """2コマとも底に近い同一頂点の水平移動の中央値。接触帯が切り替われば未測定。"""
    band = gap<=gap.min()+mm_to_m(LIMIT_MM)
    value = None
    if previous is not None:
        prev,old = previous
        common = band & old
        if common.any():
            step = np.linalg.norm(points[common,:2]-prev[common,:2],axis=1)
            value = round(m_to_mm(scale*np.median(step)),5)
    return value,(points,band)


def track(floors,xyz,time,support,previous):
    j,gap,info,local,scale = floors.below(xyz,time)
    key = info["platform"]
    info.update(gap_mm=round(m_to_mm(gap[j]),5),support=support,step_mm=None,
                world_step_mm=None,point_m=xyz[j].round(8).tolist())
    if not support:
        return j,info,None
    prev = world = None
    if previous is not None and previous[0]==key:
        _,old,points,band = previous
        if key is not None:
            band = band & continuous(old,local)
        prev,world = (old,band),(points,band)
    info["step_mm"],(_,band) = displacement(prev,local,gap,scale)
    info["world_step_mm"] = (displacement(world,xyz,gap)[0] if key is not None else info["step_mm"])
    return j,info,(key,local,xyz,band)


def trace(s,p,rows,*,regions=False,steps=None,transfers=None):
    sources,groups = samples(s)
    driven = {k:np.broadcast_to(np.ravel(a),(p.F,)) for k,a in s.base.drive(p.D).items()}
    floors = Floors(s.world)
    zones = {}
    if regions:
        for side,parts in groups.items():
            if not parts:
                continue
            x = np.concatenate([sources[k].part.V[ids,0] for k,ids in parts])
            toe = s.rig.H[s.rig.i["Toes."+side],0]
            heel = s.rig.H[s.rig.i["Foot."+side],0]
            zones[side] = np.digitize(x,[(heel+toe)*.5,(toe+x.max())*.5])
    previous = {}
    frames = []
    for row in rows:
        f = row["frame"]
        if not f or rows[f-1]["shot"]!=row["shot"]:
            previous.clear()
        M,w = frame_data(s,p,p.shots[row["shot"]],f,driven)
        vertices = [sf.vertices(M,w) for sf in sources]
        pair = {}
        for side,parts in groups.items():
            if not parts:
                continue
            xyz = np.concatenate([vertices[k][ids] for k,ids in parts])
            old = previous.get(side)
            j,hit,previous[side] = track(floors,xyz,f/p.fps,side in row["foot_contact"],old)
            if transfers is not None and hit["step_mm"] is not None:
                from .handoff import movement
                transfers[f,side] = movement(floors,old,previous[side],f,p.fps)
            if steps is not None and hit["step_mm"] is not None and hit["platform"] is None:
                both = old[3] & previous[side][3]
                steps[f,side] = xyz[both,:2]-old[2][both,:2]
            if regions:
                if hit["support"]:
                    # 同じ支持面の底から2mm以内。凸包は力の分配とは独立して記録。
                    from scipy.spatial import ConvexHull
                    _,gap,_,_,_ = floors.below(xyz,f/p.fps)
                    xy = np.unique(xyz[gap<=gap.min()+mm_to_m(LIMIT_MM),:2].round(7),axis=0)
                    if len(xy)>2:
                        _,sigma,axis = np.linalg.svd(xy-xy[0],full_matrices=False)
                        if sigma[-1]>1e-8:
                            xy = xy[ConvexHull(xy).vertices]
                        else:
                            order = xy@axis[0]
                            xy = xy[[order.argmin(),order.argmax()]]
                    hit["band_xy_m"] = xy.tolist()
                hit["regions"] = {}
                for z,name in enumerate(("heel","forefoot","tip")):
                    subset = xyz[zones[side]==z]
                    if len(subset):
                        t,g,plane,_,_ = floors.below(subset,f/p.fps)
                        hit["regions"][name] = dict(gap_mm=round(m_to_mm(g[t]),5),**plane)
                    else:
                        hit["regions"][name] = None
            index = j
            for k,ids in parts:
                if index < len(ids):
                    break
                index -= len(ids)
            pair[side] = dict(hit,part=sources[k].part.name,vertex=int(ids[index]))
        frames.append(pair)
    return frames


def summarize(frames,rows,metrics,warnings):
    soles = {}
    gaps,steps = [],[]
    for sd in "LR":
        ids = [i for i,pair in enumerate(frames) if sd in pair and pair[sd]["support"]]
        if not ids:
            warnings.append(f"{sd} 支持コマまたは足の頂点なし。接地未測定")
        values = [frames[i][sd]["gap_mm"] for i in ids]
        gaps.extend(map(abs,values))
        worst = max(ids,key=lambda i:abs(frames[i][sd]["gap_mm"]),default=None)
        soles[sd] = dict(frames=len(ids),min_mm=min(values,default=None),
                         max_mm=max(values,default=None),worst=worst)
    for row,pair in zip(rows,frames):
        row["sole"] = pair
        for sd,v in pair.items():
            g = v["gap_mm"]
            if v["support"] and abs(g)>LIMIT_MM:
                row["alerts"].append(("浮き " if g>0 else "沈み ")+sd)
            if v["step_mm"] is not None:
                steps.append(v["step_mm"])
    metrics.update(sole_gap_mm=max(gaps,default=None),sole_step_mm=max(steps,default=None))
    if gaps and max(gaps)>LIMIT_MM:
        warnings.append("支持中の足と床の差が2mm超")
    return soles
