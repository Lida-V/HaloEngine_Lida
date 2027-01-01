"""MC22・AP08。表面上の同じ点を追う、取り外せるカット内の補正。"""
from copy import copy
import numpy as np
from ..core.geom import Tree
from ..core.coords import mm_to_m,m_to_mm
from ..film.output_match import Frames
from ..move import audit
from . import patch,shaping,contact


class Hold(Exception):
    """この補正だけを戻す。"""


def validate(items,cuts,protected):
    names = set()
    for item in items:
        required = {"id","part","vertex","target","range"}
        if not isinstance(item,dict) or required-set(item) or set(item)-required-{
                "gap_mm","slide","rings","fade","strength","target_face","enabled"}:
            raise ValueError("pins の項目または必須指定が不正です")
        if any(not isinstance(item[k],str) or not item[k].strip() for k in ("id","part","target")):
            raise ValueError("補正名・部品名を指定してください")
        if item["id"] in names or item["part"]==item["target"]:
            raise ValueError("補正名の重複または同一部品への追従です")
        names.add(item["id"])
        if type(item.get("enabled",True)) is not bool:
            raise ValueError("enabled は真偽値です")
        for k,lo,hi in (("slide",0,1),("strength",0,1),("gap_mm",-30,30)):
            if k in item and (type(item[k]) not in (int,float) or not lo<=item[k]<=hi):
                raise ValueError("pins の範囲外 "+k)
        for k,hi in (("vertex",2**31),("target_face",2**31),("rings",12),("fade",1000)):
            if k in item and (type(item[k]) is not int or not 0<=item[k]<=hi):
                raise ValueError("pins の整数指定が不正 "+k)
        span = item["range"]
        if not isinstance(span,list) or len(span)!=2 or any(type(f) is not int for f in span):
            raise ValueError("range は開始・終了コマの整数2つです")
        a,b = span
        if not any(start<=a<=b<start+n for start,n in cuts):
            raise ValueError("追従区間は1カット内にしてください")
        if item.get("enabled",True) and any(a<=f<=b for f in protected):
            raise ValueError("追従区間に保護コマが含まれています")


def basis(tri):
    e,h = tri[1:]-tri[0]
    n = np.cross(e,h)
    if np.linalg.norm(n)<1e-12:
        raise Hold("追従先の面がつぶれています")
    n /= np.linalg.norm(n)
    u = e/np.linalg.norm(e)
    return np.stack([u,np.cross(n,u),n])


def attach(point,tri,closest):
    uv = np.linalg.lstsq((tri[1:]-tri[0]).T,closest-tri[0],rcond=None)[0]
    return np.r_[1-uv.sum(),uv],basis(tri)@(point-closest)


def displacement(point,tri,anchor,spec):
    bary,offset = anchor
    axes = basis(tri)
    desired = offset.copy()
    if "gap_mm" in spec:
        desired[2] = mm_to_m(spec["gap_mm"])
    diff = desired-axes@(point-bary@tri)
    diff[:2] *= 1-spec.get("slide",1.)
    return diff@axes


def region(sf,vertex,rings):
    """面を共有する輪にだけ広げる。縫い目の両側は同じ量。"""
    if vertex not in sf.used:
        raise ValueError("追従する頂点は表示面に必要です")
    weld = sf.part.weld
    labels = np.arange(len(sf.part.V)) if weld is None else np.asarray(weld)
    w = np.zeros(len(labels))
    active = labels[[vertex]]
    for r in range(rings+1):
        mask = np.isin(labels,active)
        w[mask & (w==0)] = .5+.5*np.cos(np.pi*r/(rings+1))
        if r<rings:
            active = np.unique(labels[sf.tri[mask[sf.tri].any(1)]])
    return w


def envelope(f,a,b,fade):
    t = min(1.,(min(f-a,b-f)+1)/(fade+1))
    return t*t*(3-2*t)


def prepare(frames,sf,target,spec,log):
    a,b = spec["range"]
    vertex = spec["vertex"]
    weights = region(sf,vertex,spec.get("rings",2))
    ids = np.flatnonzero(weights)
    # 区間中は局所の点だけを保持し、圧縮後に部品全体へ戻す。
    rest,goals = [],[]
    for f in range(a,b+1):
        M,w = frames.pose(f)
        point = sf.vertices(M,w)[vertex]
        xyz = target.vertices(M,w)
        if f==a:
            tri = target.tri
            if "target_face" in spec:
                tri = tri[target.faces==spec["target_face"]]
                if not len(tri):
                    raise ValueError("対象面がありません")
            closest,j = Tree(xyz,tri).near(point[None,:])
            if j[0]<0 or np.linalg.norm(point-closest[0])>mm_to_m(50):
                raise Hold("追従先が50 mm以内にありません")
            face = tri[j[0]]
            anchor = attach(point,xyz[face],closest[0])
            log.update(triangle=face.tolist(),barycentric=anchor[0].tolist(),
                       start_mm=float(m_to_mm(anchor[1][2])))
        raw = displacement(point,xyz[face],anchor,spec)
        scale = envelope(f,a,b,spec.get("fade",2))*spec.get("strength",1.)
        delta = raw*scale
        delta /= max(1.,np.linalg.norm(delta)/mm_to_m(1.98))
        diff,lost = shaping.to_rest(sf,M,weights[:,None]*delta)
        if lost[ids].any():
            raise Hold("重みを逆変換できません")
        rest.append(diff[ids])
        goals.append(delta)
    return ids,np.array(rest),np.array(goals)


def inspect(frames,candidate,sf,ids,spec,goal,log):
    a,b=spec["range"]
    vertex = spec["vertex"]
    start,n = frames.shots[frames.shot(a)]
    mask = np.isin(sf.tri,ids).any(1)
    before,after = [],[]
    transit = []
    log.update(peak_mm=0.,samples=0,midpoints=0)
    # 端の外側でも補間されたキーが働く。隣のカットには踏み込まない。
    for half in range(2*max(start,a-1),2*min(start+n-1,b+1)+1):
        f = half*.5
        M,w = frames.pose(f)
        x = sf.vertices(M,w)
        y = sf.vertices(*candidate.pose(f))
        if not half%2 and a<=f<=b:
            before.append(goal[int(f)-a])
            after.append(goal[int(f)-a]-(y[vertex]-x[vertex]))
        transit.append(y[ids]-x[ids])
        if not np.any(transit[-1]):
            continue
        log["samples"] += 1
        log["midpoints"] += half%2
        log["peak_mm"] = max(log["peak_mm"],float(m_to_mm(np.linalg.norm(transit[-1],axis=1).max())))
        if log["peak_mm"]>2.:
            raise Hold("変位が2 mmを超えました")
        _,area,length = sf.measure(x)
        _,area2,length2 = sf.measure(y)
        if (((area2<.1)&(area2<area-1e-5))|((length2>2.5)&(length2>length+1e-5))).any():
            raise Hold(f"{f:g}コマでつぶれ・伸びが悪化")
        if (np.sum(audit.normals(x,sf.tri[mask])*audit.normals(y,sf.tri[mask]),axis=1)<=0).any():
            raise Hold(f"{f:g}コマで面が反転")
        others = ((q,q.vertices(M,w)) for q in frames.person if q.part is not sf.part)
        if patch.intersections(sf,mask,x,y,others)[2]:
            raise Hold(f"{f:g}コマで交差が悪化")
    log.update(before_mm=float(m_to_mm(np.linalg.norm(before))),
               residual_mm=float(m_to_mm(np.linalg.norm(after))))
    if log["residual_mm"]>=log["before_mm"] or not log["samples"]:
        raise Hold("追従誤差の改善なし")
    if len(transit)>2:
        log["jerk_mm"] = float(patch.shake(transit).max())
        if log["jerk_mm"]>1.0:
            raise Hold("追従補正が急変")


def apply(s,p,d,report,rows,progress=None):
    result = []
    for i,spec in enumerate(d["pins"],1):
        log = dict(id=spec["id"],part=spec["part"],applied=False)
        result.append(log)
        if not spec.get("enabled",True):
            log["reason"]="無効"
            continue
        if progress:
            progress(f'布の追従 {i}/{len(d["pins"])}　{spec["id"]}　{spec["range"][0]}〜{spec["range"][1]}コマ')
        frames = Frames(s,p)
        table = {q.part.name:q for q in frames.person}
        sf,target = table.get(spec["part"]),table.get(spec["target"])
        if sf is None or target is None or sf.weights is None:
            raise ValueError("追従には骨で動く表示部品と相手の面が必要です")
        trial = copy(p)
        trial.w = dict(p.w)
        shapes = shaping.Shapes(s,None)
        try:
            ids,rest,goal = prepare(frames,sf,target,spec,log)
            keys,gain,error = shaping.compress(rest,s.scale)
            if not len(keys) or error>shaping.KEEP_MM:
                raise Hold("追従キーが不要または圧縮誤差が上限超過")
            full = np.zeros((len(keys),len(sf.part.V),3))
            full[:,ids] = keys
            a,b = spec["range"]
            names = shapes.put(trial,sf.part.name,np.arange(a,b+1),full,gain,"pin")
            inspect(frames,Frames(s,trial),sf,ids,spec,goal,log)
            checked = audit.audit(s,trial,protect=d["protect"])[0]
            if audit.regressions(report["after"],checked["after"]):
                raise Hold("全身の検査で悪化")
            old = contact.trace(s,p,rows)
            new = contact.trace(s,trial,rows)
            for left,right in zip(old,new):
                for sd,q in left.items():
                    t=right[sd]
                    if (t["platform"]!=q["platform"] or (t["step_mm"] is None)!=(q["step_mm"] is None)
                            or (t["step_mm"] or 0)>(q["step_mm"] or 0)+.001
                            or (q["support"] and abs(t["gap_mm"])>abs(q["gap_mm"])+.001)):
                        raise Hold("足裏の接地が悪化")
            log.update(applied=True,keys=names,compression_mm=error)
            report.update(after=checked["after"],ok=checked["ok"])
            p=trial
            if s.R is not None:
                s._cleared=True
        except Hold as exc:
            log["reason"]=str(exc)
        finally:
            if not log["applied"]:
                shapes.drop(trial)
        if progress:
            progress(spec["id"]+"　"+("採用" if log["applied"] else "見送り　"+log["reason"]))
    return p,result
