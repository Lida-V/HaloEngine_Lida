"""AP08。見本の眼幅と両目の軌道から、顔の形と頭の回転を別々に推定。"""
from pathlib import Path

import numpy as np

from ..core.glb import Glb
from ..core.replay import Replay
from ..film.camera import project
from ..motion_studio.direct import weight


def values(rows,key):
    return np.array([x[key] for x in rows],float)


def check(rows):
    for f,row in enumerate(rows):
        if (row["confidence"]<.50 or row["drift"]>.55 or row["gap"]<32 or
            abs(row["offset"])>.4 or not .18<row["width"]/row["gap"]<.85):
            raise ValueError(f"{f}コマで正面寄りの両目と鼻を十分な大きさで照合できません")


def score(rows,target):
    check(rows)
    check(target)
    if len(rows)!=len(target):
        raise ValueError("比較する区間が不一致です")
    gap = values(target,"gap")
    if (np.max(abs(values(rows,"gap")/gap-1))>.18 or
        np.max(abs(values(rows,"y")-values(target,"y"))/gap)>.15):
        raise ValueError("顔の縮尺または高さが大きく違います。同じ構図の見本を指定してください")
    dx = (values(rows,"x")-values(target,"x"))/gap
    nose = values(rows,"offset")-values(target,"offset")
    ratio = values(target,"width")/values(rows,"width")
    # 向きの違うコマは遠近によって目の横幅が違う。造形の倍率には近い向きだけ使う。
    same = (abs(dx)<.06)&(abs(nose)<.05)
    factor = round(float(np.median(ratio[same])),5) if same.any() else None
    mesh = round(float(np.median(abs(1-1/ratio))),5)
    peak = round(float(abs(dx).max()),5)
    speed = round(float(abs(np.diff(dx)).max(initial=0)),5)
    facing = round(float(abs(nose).max()),5)
    motion = max(peak,speed,facing)
    return dict(mesh=mesh,peak=peak,speed=speed,facing=facing,motion=motion,
                scale_factor=factor,frame=int(abs(dx).argmax()),
                dx=dx.round(5).tolist(),width_error=abs(1-1/ratio).round(5).tolist(),
                met=mesh<=.03 and motion<=.05)


def response(studio,record):
    """現姿勢の頭の回転中心から、1度動かしたときの両目の画面移動量を見積もる。"""
    path = Path(studio)/"motion.glb"
    mesh = Replay(path)
    g = Glb(path)
    h = mesh.bones.index("Head")
    bind = g.acc(g.j["skins"][0]["inverseBindMatrices"]).reshape(-1,4,4)[h].T
    center = mesh.matrices[:,h]@np.linalg.inv(bind)[:,3]
    center = center[:,[0,2,1]]*[1,-1,1]
    w,height = record["camera"]["size"]
    a = np.radians(1.)
    turn = np.array([[np.cos(a),-np.sin(a),0],[np.sin(a),np.cos(a),0],[0,0,1.]])
    shift = []
    for f,(view,fov) in enumerate(record["camera"]["views"]):
        v = mesh.vertices(f)
        eyes = np.array([v["L1 | Sclera."+side].mean(0) for side in "RL"])
        moved = (eyes-center[f])@turn.T+center[f]
        pos = project(np.array(view),13.5/np.tan(np.radians(fov)*.5),w/height,np.vstack([eyes,moved]))
        shift.append(w*(pos[2:,0].mean()-pos[:2,0].mean()))
    return np.array(shift)


def gesture(delta,shift,cuts):
    """滑らかな加減速を持つ1回の振り向き。ピークと前後幅を映像から選ぶ。"""
    best = None
    clock = np.arange(len(shift),dtype=float)
    for start,n in cuts:
        last = start+n-1
        if n<5:
            continue
        peak = start+int(np.argmax(abs(delta[start:start+n])))
        for f in range(max(start+2,peak-2),min(last-2,peak+2)+1):
            for left in sorted({start,max(start,2*f-last),max(start,f-n//3)}):
                for right in sorted({last,min(last,2*f-start),min(last,f+n//3)}):
                    if min(f-left,right-f)<2:
                        continue
                    e = dict(part="Head",method="joint",frame=f,range=[left,right],hold=[f,f])
                    curve = weight(e,clock,(start,n))*shift
                    if curve@curve<1e-5:
                        continue
                    angle = round(float(np.clip((curve@delta)/(curve@curve),-18,18)),2)
                    error = float(np.linalg.norm(delta-angle*curve))
                    if abs(angle)>=.25 and (best is None or error<best[0]):
                        best = error,dict(e,turn=[0,0,angle])
    return best[1] if best else None


def proposals(current,target,score,scale,studio,record,allow_mesh):
    if allow_mesh and score["mesh"]>.03 and score["scale_factor"] is not None:
        new = round(float(np.clip(scale*score["scale_factor"],.85,1.15)),4)
        if abs(new-scale)>.001:
            yield "mesh",new
    if score["motion"]>.05:
        delta = values(target,"x")-values(current,"x")
        change = gesture(delta,response(studio,record),record["cuts"])
        if change:
            yield "motion",change
