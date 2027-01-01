# Copyright (c) 2026 Lida
"""同じ最終姿勢から計測する。ソースの力と出力の筋推定は別記。"""
import numpy as np
from .. import film
from ..move import audit


def inspect(s,p,d):
    """面と骨の検査。joints を選んだときは、その後で MP24 の関節・支持の補正をかけ、直した姿勢で面を測り直す。"""
    p,report = survey(s,p,d)
    if d["joints"]:
        from . import restore
        p,info = restore.apply(s,p,d["protect"])
        report["joints"] = info
        if info["applied"]:
            checked = audit.audit(s,p,protect=d["protect"])[0]
            report.update(after=checked["after"],ok=checked["ok"])
    return p,report


def survey(s,p,d):
    if "audit" not in d["tools"]:
        return p,None
    # 運搬は MP06 で既に同じ全表面を走査した。修正を重ねない。
    if d["task"]:
        events = p.report["retake"]["events"]
        return p,dict(before=events,after=events,repaired=[],source="MP06",ok=not events)
    report, candidate = audit.audit(s,p,d["repair"],d["protect"])
    if candidate is not None:
        p = candidate
    names = d["weights"] or []
    layers = []
    for name in ([names] if isinstance(names,str) else names):
        if name not in s.base.parts:
            raise ValueError("部品がありません "+name)
        part,info = audit.weight_trial(s,p,s.base.parts[name],report["after"],d["protect"])
        layers.append(info)
        if part is not None:
            # s はこの試算専用。描画器の古い重みも更新する。
            old = s.base.parts[name]
            s.base.parts[name] = part
            after = audit.audit(s,p,protect=d["protect"])[0]
            if audit.regressions(report["after"],after["after"]):
                s.base.parts[name] = old
                info.update(applied=False,reason="再検査で悪化")
            else:
                info["applied"] = True
                if isinstance(names,list):
                    from hashlib import sha256
                    digest = sha256()
                    for bone,values in sorted(part.W.items()):
                        digest.update(bone.encode())
                        digest.update(values.tobytes())
                    info["signature"] = digest.hexdigest()
                report.update(after=after["after"],ok=after["ok"])
                if s.R is not None:
                    s._cleared = True
                    s._ensure_scene()
        if not info.get("applied"):
            break
    if layers:
        report["weights"] = layers[-1]
        if isinstance(names,list):
            report["weight_layers"] = layers
    return p,report


def timeline(s,p):
    src = film.clock(p.shots,p.fps)
    rows = []
    for shot,(a,n) in enumerate(film.shot_frames(p.shots,p.fps)):
        for f in range(a,a+n):
            k = int(np.clip(np.rint(src[f]),a,a+n-1))
            rows.append(dict(frame=f,shot=shot,source=k,source_time_frame=round(float(src[f]),5),
                             foot_contact="".join(sd for sd in "LR" if p.touch[sd][k]),alerts=[]))
    from ..creature.human import CORE,LIMB
    for name in CORE+[bone+"."+side for side in "LR" for bone in LIMB]:
        if name not in s.rig.i:
            continue
        i = s.rig.i[name]
        pos = np.einsum("fij,fj->fi",p.root[:,:3,:3],p.P[i])+p.root[:,:3,3]
        for row,v in zip(rows,pos):
            row[name] = v.round(6).tolist()
    return rows


def measure(s,p,d,report,out,feet=None):
    from . import contact,episodes
    rows = timeline(s,p)
    metrics = {}
    info = dict(timeline=rows,metrics=metrics)
    warnings = []
    if report is not None:
        episodes.index(report,rows)
        fixed = report.pop("joints",None)
        info["audit"] = report
        metrics["episodes"] = len(report["episodes"])
        layers = report.get("weight_layers",[report.get("weights",{})])
        changed = {(x["part"],i) for x in layers if x.get("applied") for i in x["vertices"]}
        if changed:
            metrics["changed_vertices"] = len(changed)
        metrics.update(before=len(report["before"]),after=len(report["after"]),repaired=len(report["repaired"]))
        if fixed is not None:
            info["joints"] = fixed
            metrics["repaired"] += len(fixed["steps"]) if fixed["applied"] else 0
            for item in fixed["blocked"]:
                rows[item["frame"]]["alerts"].append("関節の補正を保留　"+item["text"])
            if fixed["blocked"] or not fixed["applied"] and fixed["steps"]:
                warnings.append(f"関節・支持の補正　採用 {len(fixed['steps']) if fixed['applied'] else 0} 件・保留 {len(fixed['blocked'])} 件")
        if not report["ok"]:
            if report["after"]:
                warnings.append(f"破綻候補 {len(report['after'])} 件 / {metrics['episodes']} 区間")
            if report.get("short_shots"):
                warnings.append("3コマ未満で往復を検査できないカットあり")
        for event in report["after"]:
            f = event.get("frame")
            if f is not None:
                rows[f]["alerts"].append(event["kind"]+" "+str(event.get("bone",event.get("part",""))))
        for row in rows:
            row["audit_alerts"] = len(row["alerts"])
    if "body" in d["tools"]:
        for row,v in zip(rows,audit.dynamics(s,p)):
            row.update(v)
        metrics.update(source_push_bw=max(r["floor_push_bw"] for r in rows),
                       com_range_mm=round(float(np.ptp([r["com_m"][2] for r in rows]))*1000,3))
    if "contact" in d["tools"]:
        info["sole_method"] = ("surface4-deck-v1" if any(o.get("platform") for o in s.world.objects)
                               else contact.METHOD)
        if "gait" in d["tools"]:
            feet = contact.trace(s,p,rows,regions=True)
        info["soles"] = contact.summarize(feet if feet is not None else contact.trace(s,p,rows),rows,metrics,warnings)
    if "gait" in d["tools"]:
        from . import gait,gait_surface
        info["gait"] = gait.analyze(s,p,rows,d)
        info["gait"]["parts"],info["gait"]["upper_parts"] = gait_surface.inspect(s,p,rows)
    if "ipc" in p.report:
        info["ipc"] = p.report["ipc"]
    if "muscle" in d["tools"]:
        from ..creature import human,view
        rep,fit,raw = human.analyze(s,p,d["mass_kg"])
        info["muscle"] = rep
        if "payload" in rep:
            metrics["grip_peak_N"] = rep["payload"]["peak_N"]
            for shot in rep["shots"]:
                for i,grip in enumerate(shot.pop("payload"),shot["first"]):
                    rows[i].update(grip=grip,grip_N=float(np.linalg.norm(grip["force_N"])))
        metrics["notices"] = rep["notices"]
        if rep["notices"]:
            warnings.append("筋・支持の注意")
        for shot in rep["shots"]:
            for event in shot["notices"]:
                rows[event["worst"]]["alerts"].append(event["kind"]+" "+event["where"])
        names = [v["id"] for v in fit.m.muscles]
        if "gait" in info:
            info["gait"]["muscle_paths"] = dict(names=names,
                rest_m=[float(v["rest_length"]) for v in fit.m.muscles],
                note="MP08の模式経路。長さはm、変化率は休止長あたり毎秒。使用率とは別。")
        for a,_,_,c in raw:
            if "gait" in info:
                length = np.asarray(c["length"],dtype=float)
                rest = np.asarray(info["gait"]["muscle_paths"]["rest_m"])
                if len(rest)!=len(length) or not np.isfinite(length).all() or np.any(rest<=0):
                    raise ValueError("筋の経路または休止長が不正です")
                rate = np.gradient(length,p.fps**-1,axis=1)/rest[:,None] if length.shape[1]>1 else None
                for j,values in enumerate(length.T):
                    rows[a+j]["path_m"] = values.round(7).tolist()
                    rows[a+j]["path_rate_s"] = rate[:,j].round(6).tolist() if rate is not None else None
            for j,use in enumerate(c["held"].T):
                rows[a+j].update(muscle=names[int(use.argmax())],load=round(float(use.max()),4))
        metrics["muscle_peak"] = max(r["load"] for r in rows)
        view.motion(fit,raw,rep,out/"muscle.png")
    if d["task"]:
        r = p.report["retake"]
        info.update(retake=r,performance=p.report["performance"],events=p.report["grasp"]["events"])
        if r["needs_review"] or not info["performance"]["ok"]:
            warnings.append("運搬の拘束・演出を確認")
        metrics["key_frame"] = info["performance"]["key_frame"]
        for row,t in zip(rows,r["support"]):
            row.update(tool_N=t["tool_N"],outside_mm=t["outside_mm"])
        for ev in r["acceleration"]:
            if not ev["allowed"]:
                rows[ev["frame"]]["alerts"].append("道具の加速")
    info["warnings"] = warnings
    return info
