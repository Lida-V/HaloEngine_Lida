"""MC23。骨の回転で曲がる頂点の全表示面を、直線上の候補に限らず調べる。"""
import numpy as np
from .core.coords import m_to_mm
from .model_arc import bone_path, motion, shaped
from .model_arc_view import deform
from .geo.bend import inspect


def acceleration(rig,plan,f,surfaces,rest):
    """1コマを単位とした各頂点の2階微分の大きさの上限。"""
    x,initial,delta = motion(rig,plan,f)
    norm = np.linalg.norm
    # 回転の積の微分では各関節の角速度が足される。元の行列の丸めも含める。
    omega = norm(delta,axis=1)
    gain = norm(initial,ord=2,axis=(1,2))
    joint = np.zeros(len(rig.p))
    for i,p in enumerate(rig.p):
        if p<0:
            continue
        if p>=i:
            raise ValueError("骨の親を子より先に並べてください")
        length = norm(x[i],axis=1).max()
        speed = norm(x[i,1]-x[i,0])
        joint[i] = joint[p]+gain[p]*omega[p]*(omega[p]*length+2*speed)
        omega[i] += omega[p]
        gain[i] *= gain[p]
    scale = norm(plan.root[f,:3,:3],ord=2)
    bounds = []
    for surface,v in zip(surfaces,rest,strict=True):
        bound = np.zeros(v.shape[1])
        if surface.weights is not None:
            w = surface.weights.tocoo()
            i,j = w.row,w.col
            length = norm(v[:,i]-rig.H[j],axis=2).max(0)
            speed = norm(v[1,i]-v[0,i],axis=1)
            # R(t) * (v(t)-H) + P(t)。v は両端の形状差分の線形補間。
            local = gain[j]*omega[j]*(omega[j]*length+2*speed)
            np.add.at(bound,i,np.abs(w.data)*scale*(local+joint[j]))
            bound[surface.unbound] = 0.
        bounds.append(bound)
    return np.concatenate(bounds)


class UnsupportedPath(ValueError):
    """端点を維持できず、コマ間の交差を判定できない。"""


def trajectory(rig,plan,shot,f,surfaces,keys,points):
    """MC23とVS07で共用する、実際の変形後の端点に合わせた補間と加速度上限。"""
    if shot.get("foreshorten") or not np.array_equal(plan.root[f],plan.root[f+1]):
        raise UnsupportedPath("遠近の誇張または世界変換の変化")
    rest = [shaped(s.part,keys) for s in surfaces]
    bones = bone_path(rig,plan,f)
    def evaluate(t):
        pose = bones(t)
        return np.vstack([deform(s,v[0]*(1-t)+v[1]*t,plan.root[f],pose)
                          for s,v in zip(surfaces,rest)])
    # 単精度との端点差を線形に戻す。加速度の上限には影響しない。
    u,v = (np.vstack(frame)-evaluate(t) for t,frame in enumerate(points))
    error = float(m_to_mm(np.linalg.norm([u,v],axis=2).max()))
    if not np.isfinite(error) or error>.001:
        raise UnsupportedPath("両端の姿勢を0.001 mm以内で再現できない")
    def anchored(t):
        return evaluate(t)+(1-t)*u+t*v
    bound = acceleration(rig,plan,f,surfaces,rest)
    if not np.isfinite(bound).all():
        raise ValueError("曲線の加速度の上限が有限値ではありません")
    return anchored,bound,error


def interval(rig,plan,shot,f,surfaces,keys,points,depth,extra=0):
    try:
        anchored,bound,error = trajectory(rig,plan,shot,f,surfaces,keys,points)
    except UnsupportedPath as exc:
        return dict(reason=str(exc))
    data = inspect(*surfaces,*points,bound,anchored,depth,extra)
    data.update(endpoint_mm=error,chord_bound_mm=float(m_to_mm(bound.max()/8)))
    for row in data["details"]:
        if "planar" in row:
            timeline = row["planar"]
            values = {v[-1] for k in ("spans","instants") for v in timeline.get(k,[])}
            row.update(change={"separate","overlap"}<=values,chord_clear=values=={"separate"},
                       boundary=bool(values & {"touch","degenerate"}) or "reason" in timeline)
            continue
        if "slide" in row:
            move = row["slide"]
            values = move.get("states",[])
            row.update(change="cross" in values and move["fractions"]!=["0","1"],
                       chord_clear=move["kind"]=="separate",boundary="touch" in values or move["kind"]=="instant")
            continue
        labels = [w[2] for w in row["chord"]]
        states = [s for _,a,b in row["brackets"] for s in (a,b)]
        if row["probe"] is not None:
            states.append(row["probe"]["state"])
        for group in row.get("groups",[]):
            states.extend(group["states"])
        row["change"] = 1 in states and 0 in states
        row["chord_clear"] = labels==[0]
        row["boundary"] = -1 in states
    return data


def summary(rows,depth,extra=0):
    measured = [r for r in rows if "details" in r]
    cases = [d for r in measured for d in r["details"]]
    totals = {k:sum(r[k] for r in measured) for k in ("total","boxes","continuous","separated","evaluations")}
    if extra:
        totals.update(detail_steps=2**(depth+extra),planar=sum("planar" in d for d in cases),
                      refined_clear=sum(d.get("groups")==[] for d in cases),
                      multiple=sum(len(d.get("groups",[]))>1 for d in cases))
    return dict(scope="anchored_bone_path",steps=2**depth,intervals=rows,
                unmeasured=len(rows)-len(measured),pending=len(cases),
                changed=sum(d["change"] for d in cases),
                boundary=sum(d["boundary"] for d in cases),
                chord_clear=sum(d["chord_clear"] for d in cases),
                chord_clear_changed=sum(d["chord_clear"] and d["change"] for d in cases),**totals)
