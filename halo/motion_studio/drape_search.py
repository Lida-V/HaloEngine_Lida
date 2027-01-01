"""AP08。袖・上衣が交差する場合、面の高さに加えて対辺に沿う方向と法線方向を探す。"""
from copy import copy
from pathlib import Path

import numpy as np

from .. import film
from ..film import output_match as match
from ..move import audit
from . import patch


def variants(sf,v,M,i,ratio):
    """最小限の高さを保った円筒上を探索する。逆変換は溶接点ごとに行う。"""
    tri = sf.tri[i]
    if ratio<1e-7 or sf.weights is None:
        return
    for a,b,c in (np.roll(tri,n) for n in range(3)):
        edge = v[b]-v[c]
        edge /= max(1e-12,np.linalg.norm(edge))
        h = v[a]-v[c]
        h -= edge*(h@edge)
        height = np.linalg.norm(h)
        radius = height*(.1003/ratio-1)
        if not 0<radius<.002:
            continue
        weld = sf.part.weld
        ids = np.flatnonzero(weld==weld[a]) if weld is not None else np.array([a])
        if sf.unbound[ids].any():
            continue
        A = (sf.weights[ids]@M.reshape(len(M),12)).reshape(-1,3,4)[:,:,:3]
        if np.linalg.cond(A).max()>1e4:
            continue
        inverse = np.linalg.inv(A)
        normal = np.cross(edge,h/height)
        for w in (0.,.5,-.5,1.,-1.,2.,-2.,4.,-4.):
            side = min(abs(w)*radius,(height+radius)*.85)*np.sign(w)
            up = np.sqrt((height+radius)**2-side**2)-height
            for u in (0.,1.,-1.,2.,-2.,4.,-4.):
                shift = up*h/height+side*normal+u*radius*edge
                if np.linalg.norm(shift)<=.002:
                    yield ids,inverse@shift


def nearby(others,points):
    """最大変位を含めて他部品を先に絞る。採用時は全体で再検査。"""
    lo,hi = points.min(0)-.0021,points.max(0)+.0021
    for q,y in others:
        if (y.max(0)<lo).any() or (y.min(0)>hi).any():
            continue
        t = y[q.tri]
        mask = (t.max(1)>=lo).all(1)&(t.min(1)<=hi).all(1)
        if mask.any():
            local = copy(q)
            local.tri = q.tri[mask]
            yield local,y


def contact_lengths(sf,mask,points,others):
    """変位した面が作る交線のみ。個別の新規・延長は別途 guard で拒否する。"""
    from ..core.coords import m_to_mm
    from ..quality.cross import crossing
    weld = sf.part.weld
    hit = crossing(points,sf.tri,GA=sf.tri if weld is None else weld[sf.tri],labelA=np.where(mask,-1,0))
    lengths = {"self":float(m_to_mm(np.sum(hit["length"])))}
    for q,y in others:
        hit = crossing(points,sf.tri[mask],y,q.tri)
        if len(hit["length"]):
            lengths[q.part.name] = float(m_to_mm(np.sum(hit["length"])))
    return lengths


def intervals(frames,sf,ids,move,i,f,start,n,clock,protect,extend):
    """同じ面が連続してつぶれる場合、逆変換済みの変位を時刻ごとに調整する。"""
    single = np.zeros(len(clock))
    single[f] = 1.
    if extend:
        strength = single.copy()
        # 試行した1点または溶接点の組だけを動かす。同じコマを参照する区間には入らない。
        tri = sf.tri[i]
        origin = np.flatnonzero(np.isin(tri,ids))
        at = [np.flatnonzero(ids==tri[j])[0] for j in origin]
        def area(a):
            return np.linalg.norm(np.cross(a[1]-a[0],a[2]-a[0]))/sf.area[i]
        radius_limit = 17
        for direction in (-1,1):
            for j in range(f+direction,f+direction*(radius_limit+1),direction):
                if (not start<=j<start+n or j in protect
                        or np.count_nonzero(clock[start:start+n]==clock[j])!=1):
                    break
                M,w = frames.pose(j)
                q = sf.vertices(M,w)[tri]
                if not area(q)<.1:
                    break
                A = (sf.weights[ids]@M.reshape(len(M),12)).reshape(-1,3,4)[:,:,:3]
                step = np.einsum("nij,nj->ni",A,move)
                # 探索は小変位に限る。全身・輪郭・揺れ・再生時の採否は後段で共通に判定。
                for factor in (1.,1.25,1.5,2.,2.5,3.,4.,5.,6.,8.):
                    x = q.copy()
                    x[origin] += factor*step[at]
                    if area(x)>.10015:
                        strength[j] = factor
                        break
                if not strength[j]:
                    break
        distance = np.abs(np.arange(len(clock))-f)
        previous = None
        for radius in (radius_limit,4,2,1):
            a = np.where(distance<=radius,strength,0.)
            size = np.count_nonzero(a)
            if size<=1 or size==previous:
                continue
            previous = size
            scale = a.max()
            yield move*scale,a/scale
    yield move,single


def apply(s,p,d,report,out,name):
    frames = match.Frames(s,p)
    sf = next(item for item in frames.person if item.part.name==name)
    events = report["after"]
    clock = film.clock(p.shots,p.fps)
    result = dict(applied=False,part=name,attempts=[],tested=0,reason="交差と変形を同時に改善する方向なし")
    targets = [e for e in events if e.get("part")==name and e["kind"]=="collapse"]
    for event in sorted(targets,key=lambda x:-x["ratio"]):
        f = event["frame"]
        shot = frames.shot(f)
        start,n = frames.shots[shot]
        if f in d["protect"] or p.props[shot] is not None or p.shots[shot].get("foreshorten"):
            continue
        if np.count_nonzero(clock[start:start+n]==clock[f])!=1:
            continue
        M,w = frames.pose(f)
        v = sf.vertices(M,w)
        _,area,length = sf.measure(v)
        others = [(q,q.vertices(M,w)) for q in frames.person if q.part is not sf.part]
        for i in sorted(np.flatnonzero(area<.1),key=lambda j:-area[j]):
            face = int(sf.faces[i])
            key = f"AP08_drape_{shot}_{face}_{f}"
            if key in p.w or any(key in q.keys for q in s.base.parts.values()):
                continue
            last = None
            for ids,move in variants(sf,v,M,i,area[i]):
                if result["tested"]>=3600:
                    return p,result
                result["tested"] += 1
                if last!=ids[0]:
                    last = ids[0]
                    mask = np.isin(sf.tri,ids).any(1)
                    close = list(nearby(others,v[sf.tri[mask]].reshape(-1,3)))
                    local = copy(sf)
                    local.tri = sf.tri[mask]
                    local.area,local.length = sf.area[mask],sf.length[mask]
                    loc = int(mask[:i].sum())
                    A = (sf.weights[ids]@M.reshape(len(M),12)).reshape(-1,3,4)[:,:,:3]
                x = v.copy()
                x[ids] += np.einsum("nij,nj->ni",A,move)
                _,a,b = local.measure(x)
                if a[loc]<.1 or np.any((a<.1)&(a<area[mask]-1e-5)) or np.any((b>2.5)&(b>length[mask]+1e-5)):
                    continue
                if patch.intersections(sf,mask,v,x,close)[2]:
                    continue
                extend = d["surface"].count(name)>1 and name=="Face.Skin"
                for offset,weights in intervals(frames,sf,ids,move,i,f,start,n,clock,d["protect"],extend):
                    delta = np.zeros_like(sf.part.V)
                    delta[ids] = offset
                    part = copy(sf.part)
                    part.keys = {**part.keys,key:delta}
                    # 高速版の頂点表は作成時の部品とキーを参照する。表を候補間で共有しない。
                    trial = audit.Surface(part,s.rig,s.scale)
                    log = dict(shot=shot,face=face,kind="collapse",vertices=ids.tolist(),frames=np.flatnonzero(weights).tolist())
                    result["attempts"].append(log)
                    log["reason"] = patch.guard(frames,sf,trial,ids,key,weights,(start,n),log)
                    if log["reason"]:
                        continue
                    log["length_before_mm"] = contact_lengths(sf,mask,v,close)
                    log["length_after_mm"] = contact_lengths(sf,mask,trial.vertices(M,{**w,key:weights[f]}),close)
                    q = copy(p)
                    q.w = {**p.w,key:weights}
                    updated = [e for e in audit.scan(s,q,[trial]) if e.get("part")==name]
                    if audit.regressions([e for e in events if e["kind"]=="vertex"],
                                         [e for e in updated if e["kind"]=="vertex"]):
                        log["reason"] = "頂点の急変が増加"
                        continue
                    path = Path(out)/"motion.glb"
                    previous = patch.checked(frames,path)
                    sf.part.keys[key] = delta
                    try:
                        verified = patch.checked(match.Frames(s,q),Path(out)/"new.glb")
                        log["reason"] = patch.replay_guard(previous,verified,name)
                        if log["reason"]:
                            continue
                        result.update(applied=True,key=key,verified=verified,reason=None)
                    finally:
                        if not result["applied"]:
                            del sf.part.keys[key]
                    report["after"] = sorted([e for e in events if e.get("part")!=name]+updated,key=lambda e:e["frame"])
                    if s.R is not None:
                        s._cleared = True
                    return q,result
    return p,result
