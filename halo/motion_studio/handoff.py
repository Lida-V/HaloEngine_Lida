"""HM11。足裏の転がりと滑りを区別し、支持点を渡す前後だけを補正する。"""
from copy import copy
import numpy as np
from ..core.coords import mm_to_m,m_to_mm
from ..world.tracks import sample
from ..world.mesh import rotz
from . import contact,settle,aftercare
from ..move import audit
from .. import film


def movement(floors,old,new,f,fps):
    """前後の両方で床に近い頂点を、今の足場に移してから比較する。"""
    key,local,_,band = new
    use = band & old[3]
    transform = np.eye(2)
    if key is not None:
        use &= contact.continuous(old[1],local)
        deck = next(d for d in floors.decks if d.key==key)
        def basis(i):
            pose = sample(deck.obj,i/fps)
            return rotz(pose[3])[:2,:2]*pose[4]
        now = basis(f)
        transform = now@np.linalg.inv(basis(f-1))
    else:
        now = transform
    delta = (local[use,:2]-old[1][use,:2])@now.T
    return m_to_mm(np.median(delta,axis=0)),transform


def windows(feet,rows,fps):
    """同じ支持面での固定点交代、着地・離地の近傍。カット間はつながない。"""
    width = max(1,round(.085*fps))
    events,edge = [],set()
    for sd in "LR":
        last = None
        for f,pair in enumerate(feet):
            q = pair.get(sd)
            if not f or rows[f]["shot"]!=rows[f-1]["shot"]:
                last = None
            current = (q["platform"],q["part"],q["vertex"]) if q and q["support"] else None
            if current!=last:
                kind = ("land" if last is None else "off" if current is None else
                        "deck" if last[0]!=current[0] else "pivot")
                events.append(dict(frame=f,side=sd,kind=kind,step_mm=q.get("step_mm") if q else None,
                                   from_point=last,to_point=current))
                for j in range(max(1,f-width),min(f+width+1,len(feet))):
                    if rows[j-1]["shot"]==rows[j]["shot"]==rows[f]["shot"]:
                        edge.add((j,sd))
            last = current
    return events,edge


def ankles(s,p,rows,feet,events):
    """足場上での足首の位置、隣接速度の差と靴底高を別々に残す。"""
    decks = {d.key:d for d in contact.Floors(s.world).decks}
    result = []
    for event in events:
        f,sd = event["frame"],event["side"]
        key = (event["to_point"] or event["from_point"])[0]
        bone = s.rig.i["Foot."+sd]
        def point(i):
            if not 0<=i<len(rows) or rows[i]["shot"]!=rows[f]["shot"]:
                return None
            q = feet[i].get(sd)
            if not q or (q["support"] and q["platform"]!=key):
                return None
            x = p.root[i,:3,:3]@p.P[bone,i]+p.root[i,:3,3]
            if key is not None:
                deck = decks[key]
                pose = sample(deck.obj,i/p.fps)
                x = np.r_[deck.local(x[:2],pose),(x[2]-pose[2])/pose[4]]
            return m_to_mm(x)
        a,b,c = map(point,(f-1,f,f+1))
        change = None if any(t is None for t in (a,b,c)) else ((c-b)-(b-a))*p.fps
        result.append(dict(frame=f,side=sd,platform=key,gap_mm=feet[f].get(sd,{}).get("gap_mm"),
                           position_mm=None if b is None else b.round(5).tolist(),
                           velocity_change_mm_s=None if change is None else change.round(5).tolist()))
    return result


def shifts(rows,steps,edge,protected):
    """左右の支持条件と加速度の変化を同時に最小化する。単位 mm。"""
    from scipy.sparse import coo_matrix
    from scipy.sparse.linalg import lsqr
    n = len(rows)
    active = {i for key in edge if key in steps for i in (key[0]-1,key[0])}
    # 区間外で支持を続ける頂点があれば、その移動の両端を固定する。
    # 片側だけ動かすと、補正対象の隣へ滑りを移してしまう。
    for f,sd in steps.keys()-edge:
        active.difference_update((f-1,f))
    ids = {f:j for j,f in enumerate(sorted(f for f in active if f not in protected
            and 0<f<n-1 and rows[f-1]["shot"]==rows[f+1]["shot"]))}
    out = np.zeros((n,2))
    if not ids:
        return out
    I=np.eye(2)
    rr,cc,vv,rhs=[],[],[],[]
    def add(terms,target,weight):
        for f,m in terms:
            if f in ids:
                for i,j in zip(*np.nonzero(m)):
                    rr.append(len(rhs)+i)
                    cc.append(2*ids[f]+j)
                    vv.append(m[i,j]*weight)
        rhs.extend(target*weight)
    for key,(delta,basis) in steps.items():
        f = key[0]
        if f in ids or f-1 in ids:
            add([(f,I),(f-1,-basis)],-delta,1. if key in edge else 1.5)
    for f in sorted(ids):
        add([(f-1,I),(f,-2*I),(f+1,I)],np.zeros(2),.65)
    A = coo_matrix((vv,(rr,cc)),shape=(len(rhs),2*len(ids))).tocsr()
    x = lsqr(A,rhs,damp=.32,atol=1e-9,btol=1e-9)[0].reshape(-1,2)
    out[list(ids)] = x/np.maximum(1.,np.linalg.norm(x,axis=1,keepdims=True)/1.5)
    return out


def checks(feet,edge):
    values = [q["step_mm"] for f,pair in enumerate(feet) for sd,q in pair.items()
              if (f,sd) in edge and q["step_mm"] is not None]
    return dict(measured=len(values),peak_mm=max(values,default=None),
                rms_mm=float(np.sqrt(np.mean(np.square(values)))) if values else None)


def safe(before,after,edge):
    for f,(old,new) in enumerate(zip(before,after)):
        for sd,q in old.items():
            t = new[sd]
            a,b = q["step_mm"],t["step_mm"]
            if q["platform"]!=t["platform"] or (a is None)!=(b is None):
                return False
            if b is not None and (f,sd) not in edge and b>a+.01:
                return False
            if q["support"] and abs(t["gap_mm"])>abs(q["gap_mm"])+.01:
                return False
            if t["gap_mm"]<min(-contact.LIMIT_MM,q["gap_mm"]-.01):
                return False
    a,b = checks(before,edge),checks(after,edge)
    return bool(b["measured"] and b["peak_mm"]<=a["peak_mm"]+.001 and b["rms_mm"]<a["rms_mm"]-.001)


def apply(s,p,d,report,rows):
    steps = {}
    before = contact.trace(s,p,rows,transfers=steps)
    events,edge = windows(before,rows,p.fps)
    base = checks(before,edge)
    base["ankles"] = ankles(s,p,rows,before,events)
    info = dict(applied=False,events=events,before=base,after=base,attempts=[])
    delta = shifts(rows,steps,edge,set(d["protect"]))
    active = np.flatnonzero(np.linalg.norm(delta,axis=1)>1.e-6)
    if not len(active):
        info["reason"]="補正できる支持点の移動なし"
        return p,info,before
    for gain in (1.,.5,.25):
        q = copy(p)
        q.P,q.w,q.report = p.P.copy(),dict(p.w),dict(p.report)
        for f in active:
            shift = mm_to_m(np.r_[delta[f]*gain,0.])
            q.P[:,f] += np.linalg.solve(p.root[f,:3,:3],shift)
        trial = dict(gain=gain)
        info["attempts"].append(trial)
        q.A = film.anchors(s.rig,q.D,q.P,q.root,s.spec["character"]["body"]["height"],marks=s.marks)
        accepted = False
        try:
            trial["redo"] = aftercare.redo(s,p,q,np.isin(np.arange(p.F),active))
            after = contact.trace(s,q,rows)
            trial.update(checks(after,edge))
            if not safe(before,after,edge):
                trial["reason"]="接地点の移動・高さを両立できず"
                continue
            checked = audit.audit(s,q,protect=d["protect"])[0]
            blocked,rounding = settle.check_changes(s,p,q,report["after"],checked["after"])
            if blocked:
                trial["reason"]="全身の変形が悪化"
                continue
            accepted = True
            report.update(after=checked["after"],ok=checked["ok"])
            info.update(applied=True,after=checks(after,edge),rounding=rounding,
                        shifts=[dict(frame=int(f),xy_mm=(delta[f]*gain).tolist()) for f in active])
            info["after"]["ankles"] = ankles(s,q,rows,after,events)
            return q,info,after
        finally:
            if not accepted:
                aftercare.use(s,p)
    info["reason"]="支持点の切替を改善できず元の姿勢を維持"
    return p,info,before
