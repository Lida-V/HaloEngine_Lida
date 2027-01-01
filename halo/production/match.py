"""AP08。同じ構図の見本に合わせて、人物の設計と動作を別版で反復する。"""
from copy import deepcopy
from hashlib import sha256
from pathlib import Path

import numpy as np

from .. import spec
from ..core.replay import Replay
from ..motion_studio import design,results
from . import actor,actor_intent,fit,portrait,refine
from .execute import save


def digest(path):
    with path.open("rb") as f:
        h = sha256()
        for block in iter(lambda:f.read(1024*1024),b""):
            h.update(block)
        return h.hexdigest()


def settings(plan,reference):
    d = plan["studio"]
    if not d["video"] or plan["camera"]!="source" or plan.get("visual"):
        raise ValueError("見本合わせには元の構図を使う動画が必要です。カメラの自動調整は併用できません")
    path = Path(reference).resolve()
    if not path.is_file() or path.suffix.lower()!=".mp4":
        raise ValueError("同じ構図と尺のローカルMP4を指定してください")
    return dict(reference=str(path),sha256=digest(path),methods=["eye_scale","Head"],
                limits=dict(width=.03,trajectory=.05),camera="source")


def guard(old,new,before,after):
    if new["camera"]!=old["camera"] or any(old[k]!=new[k] for k in ("fps","frames","cuts")):
        raise ValueError("比較するカメラまたは時間が違います")
    if new["glb"]["main"]["result"]!="合格" or not new.get("direct",{}).get("ok",True):
        raise ValueError("GLBまたは直接編集の検査で保留")
    if refine.worse(old,new,"match",None) or not refine.retained(old,new):
        raise ValueError("変形の悪化、または先に採用した補正の変化")
    if any(x not in before["issues"] for x in after["issues"]) or after["blocked"]!=before["blocked"]:
        raise ValueError("全身の検査で新しい警告または保留が発生")
    for key in ("sole_gap_mm","sole_step_mm"):
        a,b = old["metrics"].get(key),new["metrics"].get(key)
        if a is not None and (b is None or b>a+.00001):
            raise ValueError("支持足の接地が悪化または未測定")
    if old.get("pierce",{}).get("after")!=new.get("pierce",{}).get("after"):
        raise ValueError("貫通の検査結果が変化")


def evidence(previous,selected,method,param):
    a,b = [Replay(p/"studio/motion.glb") for p in (previous,selected)]
    if (a.bones!=b.bones or a.parts.keys()!=b.parts.keys() or not np.array_equal(a.times,b.times)
            or any(not np.array_equal(v.T,b.parts[k].T) for k,v in a.parts.items())):
        raise ValueError("骨、網目または時刻の対応が変化")
    moved = {}
    for k,v in a.parts.items():
        d = np.linalg.norm(v.V-b.parts[k].V,axis=1)
        if np.max(d)>1e-7:
            moved[k] = round(float(np.max(d))*1000,5)
    h = a.bones.index("Head")
    changed = np.flatnonzero(np.max(abs(a.matrices[:,h]-b.matrices[:,h]),axis=(1,2))>1e-6).tolist()
    if method in ("mesh","pair"):
        if (method=="mesh" and changed) or any(k not in moved for k in ("L1 | Sclera.R","L1 | Sclera.L","Face.Skin")):
            raise ValueError("目元の左右の頂点差または頭の動作保持を確認できません")
    if method in ("motion","pair"):
        edit = param["motion"] if method=="pair" else param
        lo,hi = edit["range"]
        if (method=="motion" and moved) or edit["frame"] not in changed or any(not lo<f<hi for f in changed):
            raise ValueError("頭の動作範囲または休止メッシュの保持を確認できません")
    return dict(moved_mm=moved,head_frames=changed)


def accept(old,new,method):
    fields = ("mesh","motion") if method=="pair" else (method,)
    if any(old[k]-new[k]<.001 for k in fields) or new["mesh"]+new["motion"]>=old["mesh"]+old["motion"]-.001:
        return "見本との差が十分に減りません"
    for key,limit in (("mesh",.03),("peak",.05),("speed",.05),("facing",.05)):
        if new[key]>max(limit,old[key]+.015) or old[key]<=limit<new[key]:
            return "別の目標が悪化 "+key
    for key in ("dx","width_error"):
        a,b = abs(np.array(old[key])),abs(np.array(new[key]))
        if np.any(b>np.maximum(.06,a+.04)):
            return "別のコマで見本との差が拡大 "+key


def run(folder,out,reference,*,plan_only=False,max_trials=None):
    base = Path(folder).resolve()
    model,plan,files,record,report = refine.load(base)
    setup = settings(plan,reference)
    if max_trials is not None and (type(max_trials) is not int or max_trials<1):
        raise ValueError("試行数は1以上の整数です")
    if plan_only:
        return dict(scope="actor.match.plan",ok=True,executed=False,checked=False,plan=setup)
    if out is None:
        raise ValueError("別の出力先が必要です")
    dest = Path(out).resolve()
    if dest.is_relative_to(base) and dest!=base/"improvements":
        raise ValueError("初回結果の外を指定してください")
    ref = Path(setup["reference"])
    source = base/"original/project.json"
    inputs = actor.inputs(source)
    def unchanged():
        if actor.inputs(source)!=inputs or actor.inputs(model/"project.json")!=files or digest(ref)!=setup["sha256"]:
            raise ValueError("照合中に原本または見本が変化しました")
    boxes = portrait.regions(base/"studio",record)
    target = portrait.read(ref,record,boxes)
    first = current = portrait.read(base/"studio/preview.mp4",record,boxes)
    initial = score = fit.score(first,target)
    dest.mkdir(parents=True,exist_ok=False)
    save(dest/"plan.json",setup)
    best = base
    request = plan["request"]
    if isinstance(request,str):
        request = actor_intent.parse(request)
    allow_mesh = "eye_scale" not in request.get("face",{}) and not plan["studio"]["protect"]
    scale = spec.normalize(design.read(model/"project.json"))["character"]["face"]["eye_scale"]
    trials = []
    stop = "met"
    while not score["met"]:
        stop = "unavailable"
        queue = list(fit.proposals(current,target,score,scale,best/"studio",record,allow_mesh))
        for method,param in queue:
            if max_trials and len(trials)>=max_trials:
                stop = "budget"
                break
            unchanged()
            q = deepcopy(request)
            q.update(views=True,spin=False)
            if method in ("mesh","pair"):
                q.setdefault("face",{})["eye_scale"] = param["mesh"] if method=="pair" else param
            if method in ("motion","pair"):
                q.setdefault("edits",[]).append(param["motion"] if method=="pair" else param)
            path = dest/f"trial-{len(trials)+1:03}"
            step = dict(method=method,change=param,output=str(path),improved=False,prior=score)
            try:
                candidate = actor.run(source,q,path)
                if not candidate["checked"]:
                    raise ValueError(candidate.get("error","制作未完了"))
                data = results.load(path/"studio")
                guard(record,data,report,candidate)
                step["evidence"] = evidence(best,path,method,param)
                rows = portrait.read(path/"studio/preview.mp4",data,boxes)
                other = step["score"] = fit.score(rows,target)
                reason = accept(score,other,method)
                if reason:
                    # 動き単独で眼幅が外れても、その向きで測り直した倍率を併用して再検査する。
                    # 採否は仮の動作案ではなく、最後の採用案と比較する。
                    if (method=="motion" and allow_mesh and other["motion"]<score["motion"]
                            and other["mesh"]>.03 and other["scale_factor"] is not None):
                        size = round(float(np.clip(scale*other["scale_factor"],.85,1.15)),4)
                        if abs(size-scale)>.001:
                            queue.append(("pair",dict(mesh=size,motion=param)))
                    raise ValueError(reason)
                best,report,record,current,score,request = path,candidate,data,rows,other,q
                if method in ("mesh","pair"):
                    scale = q["face"]["eye_scale"]
                step.update(improved=True,reason="見本との差が減少")
            except (ValueError,RuntimeError,ArithmeticError,OSError,ImportError) as exc:
                step["reason"] = str(exc)
            trials.append(step)
            save(dest/f"{path.name}.json",step)
            if step["improved"]:
                stop = "met" if score["met"] else "continue"
                break
            stop = "stalled"
        if stop!="continue":
            break
    unchanged()
    if any(x["improved"] and x["method"] in ("mesh","pair") for x in trials):
        selected = Path(report["model"])
        actor.rotate(selected.parent,dest,spec.normalize(design.read(selected))["character"]["body"]["height"])
    result = dict(scope="actor.match",executed=True,checked=True,ok=score["met"] and not report["issues"],
                  original=str(base),selected=str(best),model=report["model"],selected_plan=record["plan"],
                  frames=record["frames"],fps=record["fps"],reference=str(ref),goal=setup,
                  initial=initial,final=score,goal_met=score["met"],stop_code=stop,
                  observations=dict(initial=first,selected=current,reference=target),
                  attempts=trials,improved=best!=base,issues=report["issues"],blocked=report["blocked"],
                  video=str(best/"studio/preview.mp4"),glb_file=str(best/"studio/motion.glb"),
                  quality="見本との照合のみ。造形・演技は未判定",review=str(dest/"review.html"))
    save(dest/"result.json",result)
    from .match_review import publish
    publish(dest,result)
    return result
