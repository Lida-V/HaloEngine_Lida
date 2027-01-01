# Copyright (c) 2027 Lida
"""支持・運動量・関節を通過する仕事率。端点の差分は判定から外す。"""
import numpy as np
from .dynamics import momentum
from ..move.tools import log


def transfer(x):
    """近位側から遠位側へ渡る仕事率と、関節の相対回転の仕事率（W）。"""
    b = x.body.b
    o = x.fine
    v = np.gradient(o["st"].x,x.h,axis=0)
    w = log(x.R[2:]@x.R[:-2].swapaxes(-1,-2))/(2*x.h)
    w = np.pad(w,((1,1),(0,0),(0,0)),mode="edge")
    wp = w[:,b.up]
    carry = (v*o["force"]+wp*o["tau"]).sum(-1)
    own = ((w-wp)*o["tau"]).sum(-1)
    # 骨盤に親はなく、始点・終点では加速が計れない。
    for a in (carry,own):
        a[:,0] = 0.
        a[[0,-1]] = 0.
    return carry,own


def flight(x):
    """各無支持区間の直前と直後の半刻みまでを含めた回転の勢い。"""
    free = ~x.contact.any(1)
    free[[0,-1]] = False
    edges = np.flatnonzero(np.diff(np.r_[0,free.astype(int),0]))
    L,_ = momentum(x.body.b,x.R,x.p,x.h)
    rows = []
    for i,j in edges.reshape(-1,2):
        delta = np.linalg.norm(L[i-1:j]-L[i-1],axis=1).max()
        rows.append(dict(start_s=float(i*x.h),duration_s=float((j-i)*x.h),
                         initial_kg_m2_s=float(np.linalg.norm(L[i-1])),
                         drift_kg_m2_s=float(delta),floor_N=float(np.abs(x.floor[i:j]).max())))
    return rows


def diagnose(x):
    b = x.body.b
    mid = slice(1,-1)
    feet = x.floor[:,:len(b.pts)]
    load = np.stack([feet[:,np.array(b.side)==side,2].sum(1) for side in "LR"],1)
    dist = np.linalg.norm(x.spots-x.targets,axis=-1)
    height = x.spots[:,:len(b.pts),2]-x.ground[:,:len(b.pts)]
    error = dict(force_bw=float(np.linalg.norm(x.aid[mid,:3],axis=1).max()),
                 moment_bwh=float(np.linalg.norm(x.aid[mid,3:],axis=1).max()/b.tall),
                 deficit_Nm_kg=float(np.abs(x.miss[mid]).max()),
                 range_deg=float(np.degrees(np.abs(x.fine["past"])).max()),
                 support_mm=float(np.max(dist[x.contact],initial=0.)*1000),
                 below_mm=float(max(0.,-height.min())*1000))
    # 制作用の注意値。人の実測の合格線には使わない。
    thresholds = dict(force_bw=.01,moment_bwh=.003,deficit_Nm_kg=.02,range_deg=2.,support_mm=5.,below_mm=5.)
    review = [k for k,v in error.items() if not np.isfinite(v) or v>thresholds[k]]
    if x.why!="収束":
        review.append("solver")
    rel = x.R[:,b.up].swapaxes(-1,-2)@x.R
    rel[:,0] = x.R[:,0]
    velocity = np.linalg.norm(log(rel[1:]@rel[:-1].swapaxes(-1,-2)),axis=-1)/x.h
    events = {}
    for i,name in enumerate(b.names):
        v = velocity[:,i]
        peak = int(v.argmax())
        if v[peak] < np.radians(1.):
            continue
        start = peak
        while start and v[start-1] >= .2*v[peak]:
            start -= 1
        events[name] = dict(start_s=(start+.5)*x.h,peak_s=(peak+.5)*x.h,deg_s=float(np.degrees(v[peak])))
    flights = flight(x)
    if any(f["drift_kg_m2_s"] > max(.02,.05*f["initial_kg_m2_s"]) for f in flights):
        review.append("angular_momentum")
    from ..move import check
    D,P = b.rig.fk(x.G,x.pelvis)
    touch = {side:x.contact[::x.step,:len(b.side)][:,np.array(b.side)==side].any(1) for side in "LR"}
    # 既存の跳び検査は接地の時間窓より短い列を受け取れない。
    # 窓だけを末端の姿勢で補い、追加した区間は集計しない。
    frames = D.shape[1]
    window = 2*max(2,round(2/(24*x.dt)))+1
    use = None
    if frames < window:
        ids = np.minimum(np.arange(window),frames-1)
        D,P = D[:,ids],P[:,ids]
        touch = {k:v[ids] for k,v in touch.items()}
        use = np.arange(window)<frames
    raw = check.frames(b.rig,D,P,touch,1/x.dt,b.k,use)
    checks = {k:raw[k] for k in ("joint_jumps","penetration","knee_backward_frames","knee_deg")}
    for key in ("joint_jumps","knee_backward_frames","penetration"):
        if raw[key]:
            review.append(key)
    # 手に運ばれた距離を指の屈曲と数えない。
    digits = {}
    for side in "LR":
        for digit in ("Thumb","Index","Middle","Ring","Little"):
            for j in range(1,4):
                name = f"{digit}{j}.{side}"
                if name in b.rig.i:
                    i = b.rig.i[name]
                    local = D[b.rig.p[i]].swapaxes(-1,-2)@D[i]
                    digits[name] = float(np.degrees(np.linalg.norm(log(local@local[0].T),axis=-1)).max())
    from .contact import Clearance
    contact = Clearance(b).report(x.fine["st"])
    if (x.reaction or {}).get("calibrated_over_mm",contact["over_mm"]) > 1.:
        review.append("arm_collision")
    caught = getattr(x,"catch",None)
    if caught and caught["review"]:
        review.append("catch")
    carried = getattr(x,"carry",None)
    if carried and carried["review"]:
        review.append("carry")
    between = getattr(x,"between_hands",None)
    if between and between["review"]:
        review.append("between_hands")
    fingers = getattr(x,"finger_contact",{})
    if any(q["review"] for q in fingers.values()):
        review.append("finger_contact")
    if getattr(x,"garment_review",None):
        review.append("garment_contact")
    if getattr(x,"surface_review",None):
        review.append("surface_contact")
    if x.reaction and (x.reaction["deep"] or x.reaction["outside"]):
        review.append("chest_contact")
    return dict(review=review,reaction=x.reaction,arm_contact=contact,checks=checks,errors=error,flight=flights,finger_excursion_deg=digits,peak_vertical_bw=(load[mid].max(0)/b.weight).tolist(),
                free_fingers=x.free_fingers,finger_contact=fingers,between_hands=between,carry=carried,catch=caught,events=events)
