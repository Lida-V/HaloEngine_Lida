# Copyright (c) 2026 Lida
"""休止時の交差領域をまとめて分離し、映像用の移動履歴だけを返す。"""
import numpy as np
from .cloth_patch import Patch, attempt, history, recipe, numbers
from .core.coords import mm_to_m, m_to_mm
from .geo.surface import spread
from .modeling.regions import layer_offsets
from .modifiers import surface
from .quality.cross import EPS


def propose(reference,x,t,ids,pairs,direction,limit,pins=()):
    """入力はm。共有点を1つの変数として扱い、UVごとの頂点数は変えない。"""
    if not np.isfinite(limit) or limit<=0:
        raise ValueError("領域の移動上限は正の有限値です")
    names,first,index = np.unique(ids,return_index=True,return_inverse=True)
    if set(pins)-set(names):
        raise ValueError("固定点のIDが見つかりません")
    v = x[first]
    faces = index.ravel()[t]
    if not np.array_equal(v[index.ravel()],x):
        raise ValueError("同じ頂点IDの位置が異なります")
    # 接触判定の許容差を越えて離す。既に必要幅が上限を超えれば解かない。
    gap = 2*EPS
    locked = np.isin(names,pins)
    delta,result = layer_offsets(reference,v,faces,pairs,direction,gap,limit,locked)
    if "required" in result:
        result["required_mm"] = float(m_to_mm(result.pop("required")))
    if delta is None:
        return None,result
    # 接触面の解を固定し、外側だけへARAPで伝搬する。
    result["contact_vertices"] = int(np.any(delta,axis=1).sum())
    handles = np.zeros(len(v),bool)
    handles[faces[np.asarray(pairs)[:,1]]] = True
    d = spread(v,faces,delta,locked,handles)
    if np.linalg.norm(d,axis=1).max()>limit+1.e-12:
        return None,dict(result,reason="spread_limit")
    return {str(k):offset for k,offset in zip(names,d) if offset.any()},result


def folds(stage,plan,pair,group,spec,limit,pins,partial,result):
    """面の組ごとの分離軸で領域を一括補正。部分案は明示されたときだけ探す。"""
    if set(pins)-set(surface(stage.base.parts[pair[1]]).ids):
        raise ValueError("固定点のIDが見つかりません")
    rows = group["pairs"]
    priority = {((0,i),(1,j)):sum(b-a+1 for a,b in row.get("visible",[]))
                for row in rows for i,j in [row["triangles"]]}
    patch = Patch(stage,plan,pair,[row["triangles"] for row in rows],limit)
    rest = patch.frame(-1)
    length = sum(rest.lengths[t] for t in sorted(patch.targets))
    result.update(mode="folds",pins=list(pins),partial_allowed=partial,complete=False,
                  before_mm=float(m_to_mm(length)),attempts=[])
    def trial(goals,start=None):
        candidate = attempt(patch,goals,[-1],folds=True,pins=pins,start=start,
                            iterations=46 if start is None else 18)
        log = dict(requested=len(goals),accepted=False)
        result["attempts"].append(log)
        if candidate is None:
            return None
        delta,removed = candidate
        lengths = rest.cross_lengths(rest.vertices(delta))
        total = sum(lengths.get(t,0.) for t in sorted(patch.targets))
        log.update(after_mm=float(m_to_mm(total)),cleared=len(removed&patch.targets))
        if not goals<=removed or total>length+EPS:
            return None
        log["accepted"] = True
        return candidate

    best = trial(patch.targets)
    if best is None and partial:
        # 前に解消した組も制約に含める。履歴の移動量を足し合わせず、元形状からの総変位で解く。
        cleared = set()
        start = patch.initial
        for target in sorted(priority,key=lambda t:(-priority[t],t)):
            if target in cleared:
                continue
            candidate = trial(cleared|{target},start)
            result["attempts"][-1]["seed"] = numbers([target])[0]
            if candidate is not None:
                best = candidate
                start,removed = candidate
                cleared = removed&patch.targets
                if cleared==patch.targets:
                    break
    if best is None:
        return dict(result,reason="no_feasible_candidate",remaining=numbers(patch.targets))
    d,removed = best
    recipe(stage,patch,spec,result,d,removed)
    lengths = rest.cross_lengths(rest.vertices(d))
    result.update(complete=patch.targets<=removed,remaining=numbers(patch.targets-removed),
                  removed_visible=numbers({t for t in removed if priority.get(t)}),
                  after_mm=float(m_to_mm(sum(lengths.get(t,0.) for t in sorted(patch.targets)))))
    return result


def suggest(stage,plan,pair,report,limit_mm,seed,direction,pins,*,multi=False,partial=False):
    spec = history(stage,pair)
    group = next((g for g in report["rest_regions"] if any(
        tuple(p["triangles"])==tuple(seed) for p in g["pairs"])),None)
    if group is None:
        raise ValueError("--seed に休止時に交差する面の組を指定してください")
    targets = [p["triangles"] for p in group["pairs"]]
    seen = {tuple(p["triangles"]) for p in group["pairs"] if p.get("visible")}
    a,b = [stage.base.parts[n] for n in pair]
    limit = mm_to_m(limit_mm)
    if not np.isfinite(limit) or limit<=0 or (direction is not None)==multi or (partial and not multi):
        raise ValueError("正の移動上限と、単一方向または複数方向の一方を指定してください")
    result = dict(seed=seed,direction=direction,region_pairs=len(targets),visible=len(seen),
                  steps=[],removed=[],removed_visible=[],max_mm=0.)
    if multi:
        return folds(stage,plan,pair,group,spec,limit,pins,partial,result)
    offsets,stats = propose(a.V[a.T]*stage.scale,b.V*stage.scale,b.T,surface(b).ids,
                            targets,direction,limit,pins)
    result.update(stats)
    if not offsets:
        return result
    patch = Patch(stage,plan,pair,targets,limit,extra=list(offsets))
    d = patch.initial.copy()
    for i,(part,key) in enumerate(patch.keys):
        if part==pair[1] and key in offsets:
            d[i] = offsets[key]
    for f in range(-1,plan.F):
        w = patch.frame(f)
        v = w.vertices(d)
        if np.any((w.normals(v)*w.normal).sum(1)<.5*(w.normal*w.normal).sum(1)):
            return dict(result,reason="area",frame=f)
        after = w.collisions(v)
        if f<0:
            removed = {p for p in w.before-after if p[0][0]==0 and p[1][0]==1}
            if not patch.targets<=removed:
                return dict(result,reason="incomplete",frame=f)
        if after-w.before or after&removed:
            return dict(result,reason="collision",frame=f,added=len(after-w.before),
                        returned=len(after&removed))
        patch.cache.clear()
    recipe(stage,patch,spec,result,d,removed)
    result["removed_visible"] = [p for p in result["removed"] if tuple(p) in seen]
    return result
