# Copyright (c) 2026 Lida
"""HM01〜04。最終姿勢を入力にし、元の解の力と混ぜない。"""
import warnings
import numpy as np
from scipy.spatial.transform import Rotation
from ..core.coords import m_to_mm


def intervals(rows):
    """半開区間。カット冒頭の状態と、実際に観測した着地を区別する。"""
    spans = []
    for f, row in enumerate(rows):
        shot, state = row["shot"], row["foot_contact"]
        if state not in ("L","R","LR","") or row["frame"] != f:
            raise ValueError("支持または出力コマが不正です")
        if not f or rows[f-1]["shot"] != shot or rows[f-1]["foot_contact"] != state:
            first = not f or rows[f-1]["shot"] != shot
            old = "" if first else rows[f-1]["foot_contact"]
            spans.append(dict(shot=shot,start=f,support=state,initial=first,
                              land="" if first else "".join(s for s in state if s not in old),
                              lift="".join(s for s in old if s not in state)))
        spans[-1]["end"] = f+1
    return spans


def mapping(a,b,mode,*,errors_ms=None,fps_b=None):
    """同じカット内だけで対応付ける。周期が閉じない末尾を延長しない。"""
    if errors_ms is not None and (not fps_b or fps_b<=0 or not np.isfinite(fps_b)):
        raise ValueError("同期の丸め誤差を計測するにはBのfpsが必要です")
    out = [None]*len(a)
    left,right = intervals(a),intervals(b)
    for shot in sorted({s["shot"] for s in left}):
        x,y = ([s for s in spans if s["shot"]==shot] for spans in (left,right))
        if not y:
            continue
        if mode in ("cycle","right"):
            # カット冒頭が接地だったかは不明。指定側の観測済み着地間のみ。
            side = "R" if mode=="right" else "L"
            x,y = ([s for s in spans if side in s["land"]] for spans in (x,y))
            pairs = zip(zip(x,x[1:]),zip(y,y[1:]))
            segments = [(l["start"],r["start"],u["start"],v["start"]) for (l,r),(u,v) in pairs]
        elif mode=="support":
            segments = []
            for l,r in zip(x,y):
                if l["support"]!=r["support"]:
                    break
                segments.append((l["start"],l["end"],r["start"],r["end"]))
        else:
            raise ValueError("同期方法は cycle・right・support")
        for l,h,u,v in segments:
            for i in range(l,h):
                exact = u+(i-l)*(v-u)/(h-l)
                out[i] = min(v-1,u+round(exact-u))
                if errors_ms is not None:
                    errors_ms[i] = round(1000*(out[i]-exact)/fps_b,4)
    return out


def orientation(m):
    """拡縮と微小な丸めを取り除く。鏡像と潰れた軸は扱わない。"""
    if not np.isfinite(m).all() or np.any(np.linalg.det(m)<=1e-10):
        raise ValueError("回転の基底に反転、つぶれ、非有限値があります")
    u,_,v = np.linalg.svd(m)
    return u@v


def angles(m):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore",UserWarning)
        y = Rotation.from_matrix(orientation(m)).as_euler("ZXY")
    invalid = np.abs(np.cos(y[:,1])) < 1e-6
    y = np.degrees(np.unwrap(y,axis=0))
    return [None if bad else v.round(5).tolist() for bad,v in zip(invalid,y)]


def extrema(rows,key,group="pelvis"):
    valid = [(r["frame"],r[group][key]) for r in rows if r[group][key] is not None]
    if not valid:
        return None
    lo,hi = min(valid,key=lambda x:x[1]),max(valid,key=lambda x:x[1])
    return dict(min=lo[1],max=hi[1],range=round(hi[1]-lo[1],6),low=lo[0],high=hi[0])


def kinematics(rig,p,rows):
    summaries = []
    for shot in sorted({r["shot"] for r in rows}):
        batch = [r for r in rows if r["shot"]==shot]
        sl = slice(batch[0]["frame"],batch[-1]["frame"]+1)
        root = orientation(p.root[sl,:3,:3])
        hip = orientation(p.D[rig.i["Pelvis"],sl])
        world = root@hip
        # 正面は配置の前軸。足運びの左右揺れから進行角を逆算しない。
        heading = np.unwrap(np.arctan2(root[:,1,0],root[:,0,0]))
        axis = Rotation.from_euler("Z",heading[:,None]).as_matrix()
        local = angles(axis.transpose(0,2,1)@world)
        relative = {k:angles(hip.transpose(0,2,1)@p.D[rig.i[k],sl])
                    for k in ("UpperChest","UpperLeg.L","UpperLeg.R") if k in rig.i}
        xyz = np.array([r["Pelvis"] for r in batch])
        # カット両端を結ぶ等速の基準線。生の位置も保存する。
        line = np.linspace(xyz[0],xyz[-1],len(batch))
        offset = m_to_mm(np.einsum("fji,fj->fi",axis,xyz-line))
        for j,r in enumerate(batch):
            L,R = (np.array(r["UpperLeg."+sd]) for sd in "LR")
            sole = r.get("sole",{})
            floors = [v["surface_m"][2] for v in sole.values() if v["support"]]
            yaw,roll,pitch = local[j] or [None]*3
            r["seconds"] = round(r["frame"]/p.fps,9)
            r["pelvis"] = dict(yaw_deg=yaw,roll_deg=roll,pitch_deg=pitch,
                world_xyzw=Rotation.from_matrix(world[j]).as_quat().round(9).tolist(),
                root_xyzw=Rotation.from_matrix(root[j]).as_quat().round(9).tolist(),
                forward_mm=round(offset[j,0],4),left_mm=round(offset[j,1],4),
                height_mm=round(m_to_mm(xyz[j,2]-np.mean(floors)),4) if floors else None,
                up_mm=round(m_to_mm(xyz[j,2]-xyz[0,2]),4),
                hip_center_m=((L+R)/2).round(7).tolist(),hip_delta_mm=round(m_to_mm(L[2]-R[2]),4),
                relative_zxy_deg={k:v[j] for k,v in relative.items()})
        summaries.append(dict(shot=shot,**{k:extrema(batch,k) for k in
            ("yaw_deg","roll_deg","pitch_deg","forward_mm","left_mm","up_mm","height_mm","hip_delta_mm")}))
    return summaries


def boundary(point,points):
    """支持点、線分、凸多角形のいずれにも同じ単位で距離を返す。"""
    from scipy.spatial import ConvexHull
    pts = np.unique(points,axis=0)
    if len(pts)==1:
        return np.linalg.norm(point-pts[0])
    if len(pts)>2:
        _,sigma,axis = np.linalg.svd(pts-pts[0],full_matrices=False)
        if sigma[-1]>1e-8:
            hull = ConvexHull(pts)
            if np.max(hull.equations[:,:2]@point+hull.equations[:,2])<=1e-9:
                return 0.
            pts = pts[hull.vertices]
        else:
            order = pts@axis[0]
            pts = pts[[order.argmin(),order.argmax()]]
    edges = np.roll(pts,-1,axis=0)-pts
    along = np.clip(((point-pts)*edges).sum(1)/(edges*edges).sum(1),0,1)
    return np.linalg.norm(point-pts-edges*along[:,None],axis=1).min()


def loads(rows,fps,eligible):
    """水平・静止床でのみ。最終重心から鉛直合力を体重比で推定する。"""
    for r in rows:
        r["load_estimate"] = dict(checked=False,reason="外力・支持面または標本数が対象外")
    if not eligible or len(rows)<3 or any("com_m" not in r for r in rows):
        return
    for r in rows:
        pair = r.get("sole",{})
        if len(pair)!=2 or any(v["platform"] is not None for v in pair.values()):
            return
    h = [v["surface_m"][2] for r in rows for v in r["sole"].values()]
    if np.ptp(h)>1e-5:
        return
    com = np.array([r["com_m"] for r in rows])
    acc = np.diff(com,n=2,axis=0)*fps**2
    for j,r in enumerate(rows):
        feet = r["foot_contact"]
        if not feet:
            r["load_estimate"] = dict(checked=True,total_bw=0.,L=0.,R=0.,cop_m=None,reason="滞空")
            continue
        if not 0<j<len(rows)-1:
            r["load_estimate"]["reason"] = "カット端"
            continue
        force = acc[j-1]/9.80665 + [0,0,1]
        push = force[2]
        if push<1e-6:
            r["load_estimate"]["reason"] = "負の推定荷重"
            continue
        points = np.array([r["sole"][sd]["surface_m"] for sd in feet])
        # 角運動量の時間変化を0と仮定した合力作用線と床の交点。
        cop = com[j]-(com[j,2]-h[0])*force/push
        support = [q for sd in feet for q in r["sole"][sd].get("band_xy_m",[])]
        outside = round(m_to_mm(boundary(cop[:2],support)),4) if support else None
        w = float(feet=="L")
        if feet=="LR":
            d = (points[0]-points[1])[:2]
            if d@d<1e-10:
                r["load_estimate"]["reason"] = "支持点が重複"
                continue
            w = float(np.clip((cop-points[1])[:2]@d/(d@d),0,1))
        center = points[0]*w+points[-1]*(1-w)
        r["load_estimate"] = dict(checked=True,total_bw=round(push,6),L=round(w*push,6),
            R=round((1-w)*push,6),force_bw=force.round(6).tolist(),
            cop_m=cop.round(6).tolist(),outside_mm=outside,proxy_m=center.round(6).tolist(),
            offset_mm=round(m_to_mm(np.linalg.norm((center-cop)[:2])),4))


def analyze(s,p,rows,d):
    from . import gait_chain as chain
    from . import gait_blade
    info = dict(version=1,intervals=intervals(rows),cuts=kinematics(s.rig,p,rows),
                axes="配置の前・左・上。前後左右はカット両端を結ぶ等速線との差。回転はZXY度",
                load="水平固定床。重心の2階差分から合力を体重比で推定。角運動量変化を無視した足圧中心の推定値を左右の代表点に投影。支持域外の距離も残す。")
    info["upper_axes"] = "胸郭に対するZXY度。左右の肩は各々上・後ろが正。高さは上腕付け根の世界Z差。"
    info["travel"] = "前後0.25秒の骨盤変位。0.15 m/s未満、動く床は方向欠測。脚長は大腿と下腿の左右平均。"
    info["scapula_method"] = gait_blade.METHOD
    for cut in info["cuts"]:
        q = cut["shot"]
        m = p.shots[q].get("motion") or {"type":"idle"}
        kind = m if isinstance(m,str) else m.get("type")
        group = [r for r in rows if r["shot"]==q]
        loads(group,p.fps,kind in ("walk","run","idle") and not d["task"] and not d["dialogue"])
        cut["upper"] = chain.upper(s.rig,p,group)
        cut["scapula"] = gait_blade.trace(s.rig,p,group)
        cut["leg_m"] = chain.travel(s.rig,p,group)
        cut["cycles"] = chain.cycles(group,info["intervals"],p.fps)
        cut["load_frames"] = sum(r["load_estimate"]["checked"] for r in group)
        measured = [r["load_estimate"] for r in group[1:-1]]
        if measured and all(v["checked"] for v in measured):
            z = np.array([r["com_m"][2] for r in group])
            expected = (z[-1]-z[-2]-z[1]+z[0])*p.fps
            impulse = sum((v["total_bw"]-1)*9.80665 for v in measured)/p.fps
            cut["vertical_residual_m_s"] = round(impulse-expected,7)
    return info


def doctor(folder):
    from .gait_chain import delay
    from .gait_blade import blade
    ang,pts = blade(np.zeros(3),.28,.22,65)
    if ang!=[31.,32.,-2.] or not pts["bottom"][2]<pts["medial"][2]:
        raise ValueError("肩甲骨の造形用表と目印の不一致")
    mat = Rotation.from_euler("ZXY",[[12,-6,3],[13,-7,2]],degrees=True).as_matrix()
    if not np.allclose(angles(mat*1.7),[[12,-6,3],[13,-7,2]]):
        raise ValueError("骨盤回転の復元差")
    t = np.sin(np.arange(60)*.3)
    lag = delay(t.tolist(),np.roll(-t,2).tolist(),30)
    if not lag or lag["frames"]!=2:
        raise ValueError("逆ひねりの時間差")
    return dict(checked="骨盤の拡縮と3軸の回転を分離、胸郭の逆ひねりの遅れと肩甲骨の目印を確認")
