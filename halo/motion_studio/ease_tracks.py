"""AP08。予測した変位を支持足を固定して二関節で解く。量は世界座標のm。"""
from copy import copy
import numpy as np

from .. import film
from ..move import audit
from ..move.tools import knee_angles,knee_keys
from . import contact,settle

LIMITS = {"Foot.L":.016,"Foot.R":.016,"com_m":.005}


def validate(rows,protected):
    if not isinstance(rows,list) or not rows:
        raise ValueError("ease_tracks はコマごとの変位の配列です")
    seen = set()
    for x in rows:
        if not isinstance(x,dict) or set(x)!={"frame","track","move"}:
            raise ValueError("変位の指定が不正です")
        f,k = x["frame"],x["track"]
        if type(f)!=int or f<0 or f in protected or not isinstance(k,str) or k not in LIMITS or (f,k) in seen:
            raise ValueError("補正するコマ、部位、保護指定を確認してください")
        seen.add((f,k))
        v = np.asarray(x["move"])
        if v.shape!=(3,) or v.dtype.kind not in "fiu" or not np.isfinite(v).all() or np.linalg.norm(v)>LIMITS[k]+1e-7:
            raise ValueError("軌道の補正量が範囲外です")


def apply(s,p,d,report,rows,*,retry=True):
    before = contact.trace(s,p,rows)
    edits = {}
    for x in d["ease_tracks"]:
        f,k = x["frame"],x["track"]
        if not 0<f<p.F-1 or rows[f-1]["shot"]!=rows[f+1]["shot"]:
            raise ValueError("カットの境界は動かせません")
        if k!="com_m" and before[f][k[-1]]["support"]:
            raise ValueError("支持中の足の移動はできません")
        if any(foot["platform"] is not None for foot in before[f].values()):
            raise ValueError("移動床の軌道補正は対象外です")
        edits.setdefault(f,{})[k] = np.linalg.solve(p.root[f,:3,:3],x["move"])
    trial = copy(p)
    trial.P,trial.D,trial.w = p.P.copy(),p.D.copy(),p.w.copy()
    applied,skipped = [],[]
    for f,targets in edits.items():
        hip = targets.get("com_m",np.zeros(3))
        for strength in (1.,.65,.35):
            delta = {sd:(targets.get("Foot."+sd,np.zeros(3))-hip)*strength for sd in "LR"
                     if "com_m" in targets or "Foot."+sd in targets}
            fit = settle.fit(s.rig,p.D[:,f],p.P[:,f]+strength*hip,dict.fromkeys(delta,0.),s.scale,lateral=delta)
            if fit is not None and fit[2]<.001:
                trial.D[:,f],trial.P[:,f],_ = fit
                applied.append(dict(frame=f,strength=strength))
                break
        else:
            skipped.append(f)
    if not applied:
        raise ValueError("脚の長さと接地を両立できません")
    for key,values in knee_keys(knee_angles(s.rig,trial.D)).items():
        if key in p.w:
            trial.w[key] = np.where(np.isin(np.arange(p.F),[q["frame"] for q in applied]),values,p.w[key])
    after = contact.trace(s,trial,rows)
    for f in edits:
        for side in "LR":
            old,new = before[f][side],after[f][side]
            if old["support"]:
                if abs(new["gap_mm"]-old["gap_mm"])>.01 or np.linalg.norm(np.subtract(new["point_m"],old["point_m"]))>.0001:
                    raise ValueError("支持足の位置が変化")
            elif new["gap_mm"]<min(-2.,old["gap_mm"]-.01):
                raise ValueError("浮かせた足が床に入りました")
    checked = audit.audit(s,trial,protect=d["protect"])[0]
    blocked,rounding = settle.check_changes(s,p,trial,report["after"],checked["after"])
    if blocked:
        # 衣装の制約で一部のコマが動かせなくても他のコマを一度だけ解き直す。
        # 姿勢を切り貼りせず、元の姿勢から接地・頂点の急変を含めて再検査する。
        excluded = {event["frame"] for event in blocked if event.get("frame") in edits}
        keep = [x for x in d["ease_tracks"] if x["frame"] not in excluded]
        if retry and excluded and keep:
            safe,log,feet = apply(s,p,dict(d,ease_tracks=keep),report,rows,retry=False)
            log["skipped"] = sorted(excluded.union(log["skipped"]))
            log["rejected"] = blocked
            return safe,log,feet
        raise ValueError("軌道補正で変形が悪化 "+str(blocked[0]))
    report.update(after=checked["after"],ok=checked["ok"])
    trial.A = film.anchors(s.rig,trial.D,trial.P,trial.root,s.spec["character"]["body"]["height"],marks=s.marks)
    return trial,dict(applied=applied,skipped=skipped,rounding=rounding),after
