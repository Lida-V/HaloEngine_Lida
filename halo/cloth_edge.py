# Copyright (c) 2026 Lida
"""共有辺を固定したまま、隣の面とつながっていない対頂点だけを寄せる。"""
import numpy as np
from .cloth_patch import Patch, history, recipe
from .core.coords import mm_to_m, m_to_mm
from .modeling.clearance import piercing, tip_offsets
from .modifiers import surface
from .quality.cross import EPS, crossing


def candidates(patch,face,tip,goals):
    """候補を別々の三角形として並べ、固定した周囲との交差をまとめて除く。"""
    key = (1,face)
    rest = patch.frame(-1)
    i = rest.lookup[key]
    corner = int(np.flatnonzero(rest.ix[i]==tip)[0])
    tri = rest.v[i]
    d = tip_offsets(np.delete(tri,corner,axis=0),tri[corner],patch.limit)
    for f in range(-1,patch.frames.plan.F):
        if not len(d):
            return None
        w = patch.frame(f)
        i = w.lookup[key]
        base = w.v[i]
        v = np.broadcast_to(base,(len(d),3,3)).copy()
        v[:,corner] += d@w.R[i,corner].T
        n = np.cross(base[1]-base[0],base[2]-base[0])
        keep = np.cross(v[:,1]-v[:,0],v[:,2]-v[:,0])@n > .2*(n@n)
        lo,hi = v.min((0,1)),v.max((0,1))
        near = np.flatnonzero(((w.v.max(1)>=lo)&(w.v.min(1)<=hi)).all(1))
        forbidden = [k for k in near if k!=i and (w.names[k] in goals or
                     tuple(sorted((key,w.names[k]))) not in w.before)]
        if forbidden:
            h = crossing(w.v.reshape(-1,3),w.faces[forbidden],v.reshape(-1,3),
                         np.arange(3*len(v)).reshape(-1,3))
            keep[h["j"]] = False
        d = d[keep]
    if not len(d):
        return None
    # 休止時に表地との交線の合計が短い案を選ぶ。最終検査は両面を同時に動かす。
    v = np.broadcast_to(tri,(len(d),3,3)).copy()
    v[:,corner] += d
    outer = [rest.lookup[a] for a,b in sorted(rest.before) if a[0]==0 and b==key]
    h = crossing(rest.v.reshape(-1,3),rest.faces[outer],v.reshape(-1,3),
                 np.arange(3*len(v)).reshape(-1,3))
    lengths = np.bincount(h["j"],h["length"],minlength=len(v))
    return d[np.lexsort((np.linalg.norm(d,axis=1),lengths))[0]]


def check(patch,d,result):
    growth = {}
    minimum = {}
    for f in range(-1,patch.frames.plan.F):
        w = patch.frame(f)
        v = w.vertices(d)
        lengths = w.cross_lengths(v)
        after = set(lengths)
        if f<0:
            removed = {p for p in w.before-after if p[0][0]==0 and p[1][0]==1}
        projected = (w.normals(v)*w.normal).sum(1)
        if after-w.before or removed&after or np.any(projected<=0):
            return None
        for i,ratio in zip(w.active,projected/(w.normal*w.normal).sum(1)):
            side,j = w.names[i]
            if side==1 and j in result["faces"]:
                minimum[j] = min(minimum.get(j,np.inf),float(ratio))
        for pair in patch.targets&after:
            old,new = w.lengths[pair],lengths[pair]
            if new-old>max(EPS,growth.get(pair,(0.,))[0]):
                growth[pair] = (new-old,f,old,new)
    result["min_projected_area_ratio"] = minimum
    result["length_growth"] = [dict(triangles=[a[1],b[1]],frame=f,
                                   before_mm=float(m_to_mm(old)),after_mm=float(m_to_mm(new)))
                               for (a,b),(_,f,old,new) in sorted(growth.items())]
    return removed


def suggest(stage,plan,pair,report,limit_mm,edge):
    spec = history(stage,pair)
    name = pair[1]
    part = stage.base.parts[name]
    ids = np.asarray(surface(part).ids)[part.T]
    faces = np.flatnonzero((ids==edge[0]).any(1)&(ids==edge[1]).any(1)).tolist()
    if edge[0]==edge[1] or len(faces)!=2 or any(len(set(ids[i]))!=3 for i in faces):
        raise ValueError("--shared-edge には2面で共有する辺の両端の頂点IDを指定してください")
    targets = [p["triangles"] for g in report["rest_regions"] for p in g["pairs"]
               if p.get("visible") and p["triangles"][1] in faces]
    result = dict(shared_edge=edge,faces=faces,visible=len(targets),piercings=[],attempts=[],
                  steps=[],removed=[],removed_visible=[],max_mm=0.)
    if not targets:
        return result
    patch = Patch(stage,plan,pair,targets,mm_to_m(limit_mm))
    d = patch.initial.copy()
    blocked = set()
    for a,b in sorted(patch.targets):
        corners = [list(ids[b[1]]).index(k) for k in edge]
        hits = []
        for f in range(-1,plan.F):
            w = patch.frame(f)
            line = w.v[w.lookup[b],corners]
            hit = piercing(line,w.v[w.lookup[a]],EPS)
            if hit:
                t,margin = hit
                hits.append(dict(frame=f,fraction=t,margin_mm=float(m_to_mm(margin))))
        if hits:
            blocked.add((a,b))
            result["piercings"].append(dict(triangles=[a[1],b[1]],hits=hits))
    for j in faces:
        goals = {a for a,b in patch.targets-blocked if b==(1,j)}
        if not goals:
            continue
        key = str(next(k for k in ids[j] if k not in edge))
        trial = dict(face=j,tip=key,goals=sorted(i for _,i in goals),accepted=False)
        result["attempts"].append(trial)
        if np.count_nonzero(ids==key)!=1:
            trial["fixed"] = True
            continue
        tip = patch.keys.index((name,key))
        offset = candidates(patch,j,tip,goals)
        if offset is not None:
            d[tip] = offset
            trial["accepted"] = True
    if not d.any():
        return result
    removed = check(patch,d,result)
    if removed is None:
        for row in result["attempts"]:
            row["accepted"] = False
        result["rejected"] = True
        return result
    return recipe(stage,patch,spec,result,d,removed)
