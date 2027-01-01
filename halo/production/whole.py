"""AP08。全身を見本なしで診断し、別版で造形と動作を反復する。"""
from copy import deepcopy
import json
from itertools import chain
from pathlib import Path
import numpy as np

from .. import spec
from ..core.replay import Replay
from ..motion_studio import design,results
from . import critique,actor,actor_intent,refine,rebuild,outline,body_view,body_plan,visual,framing
from .execute import save


def settings(job,direction=None):
    if direction is not None and (not isinstance(direction,str) or not 1<=len(direction.strip())<=300):
        raise ValueError("演出意図は1〜300文字です")
    if not job["studio"]["video"] or job.get("visual"):
        raise ValueError("全身の評価には動画が必要です。カメラの自動補正は併用できません")
    return dict(method="whole",direction=direction,bands=body_view.BANDS,reference=None,camera="unchanged",
                checks=["render_outline","rebuilt_parts","silhouette","hair","outfit","hands","feet","center_of_mass","glb"]+(["appeal","natural"] if direction else []))


class TrialReplay(Replay):
    """同じ試写の画角・軌道・輪郭・目印の検査で変形後の頂点を共有する。"""
    def __init__(self,path):
        super().__init__(path)
        self.cache = {}
        self.remaining = 128*1024**2

    def vertices(self,frame):
        if frame in self.cache:
            return self.cache[frame]
        v = super().vertices(frame)
        size = sum(x.nbytes for x in v.values())
        if size<=self.remaining:
            self.remaining -= size
            for x in v.values():
                x.flags.writeable = False
            self.cache[frame] = v
        return v


def evaluate(folder,record,model,dest):
    dest.mkdir(parents=True,exist_ok=True)
    studio = folder/"studio"
    if record["glb"]["main"]["result"]!="合格":
        raise ValueError("全コマのGLB照合が必要です")
    mesh = TrialReplay(studio/"motion.glb")
    screen = framing.inspect(studio,record,mesh=mesh)
    if not screen["pixels"]["ok"]:
        raise ValueError("動画の復号、空白、コマ数を確認してください")
    view = body_view.inspect(studio,record,model["body"]["height"],dest/"parts.png",mesh=mesh)
    # 試写から学習済みモデルで読む。全身の小さい顔や横顔は推定できない場合がある。
    view["screen"] = screen
    view["outline"] = outline.inspect(studio,record,view["samples"],dest/"outline.png",mesh=mesh)
    points = view["outline"]["samples"]
    complete = all(row["weak"] is not None for row in points)
    worst = max(points,key=lambda row:row["weak"]) if complete else None
    view["values"]["outline"] = worst["weak"] if worst else None
    view["frames"]["outline"] = worst["frame"] if worst else None
    view["look"] = model["look"]
    face = visual.evaluate(studio,record,dest/"faces",screen,mesh=mesh)
    view["face"] = face
    from .whole_review import deformation
    view["deformation"] = deformation(record["audit"]["after"])
    view["collapse"] = sum(e.get("count",1) for e in record["audit"]["after"])
    view["missing"] = [k for k,v in view["values"].items() if v is None]
    body_plan.score(view)
    save(dest/"metrics.json",view)
    return view


def same_camera(old,new):
    a,b = old["camera"],new["camera"]
    if a==b:
        return True
    # 腰追従の移動は人物の動きに連動する。向き、画角、距離の設定は固定。
    if a["size"]!=b["size"] or len(a["views"])!=len(b["views"]):
        return False
    shots = [shot.get("camera") for shot in old["plan"]["shots"]]
    if not shots or shots!=[shot.get("camera") for shot in new["plan"]["shots"]]:
        return False
    if not all(isinstance(cam,dict) and cam.get("target")=="hips" for cam in shots):
        return False
    return all(f==g and np.allclose(np.asarray(v)[:,:3],np.asarray(w)[:,:3],rtol=0,atol=1e-10)
               for (v,f),(w,g) in zip(a["views"],b["views"]))


def guard(old,new,prior,candidate):
    if not same_camera(old,new) or any(old[k]!=new[k] for k in ("fps","frames","cuts")):
        raise ValueError("カメラまたは時間が変化")
    if not new.get("direct",{}).get("ok",True) or new["glb"]["main"]["result"]!="合格":
        raise ValueError("直接編集またはGLBが未確認")
    if new["plan"].get("stride_balance") and not new.get("stride_balance",{}).get("applied"):
        raise ValueError("接地と両足・重心の同時補正が未確認")
    if new["plan"].get("support_step") and not new.get("support_step",{}).get("applied"):
        raise ValueError(new.get("support_step",{}).get("reason","支持足の補正を確認できません"))
    if new["plan"].get("surface") and not new.get("surface",{}).get("applied"):
        raise ValueError(new.get("surface",{}).get("reason","表面補正を確認できません"))
    method = "surface" if new["plan"].get("surface") else "whole"
    if refine.worse(old,new,method,new.get("surface",{}).get("part")) or not refine.retained(old,new):
        raise ValueError("全身で新しい変形異常、悪化または以前の補正の消失")
    previous = prior["blocked"]
    held = old.get("settle",{}).get("blocked",[])
    stride = new.get("stride_balance",{})
    if (held and stride.get("applied") and stride.get("previous_settle",{}).get("blocked")==held
            and new.get("settle",{}).get("method")=="stride_balance"
            and new["metrics"].get("sole_gap_mm") is not None and new["metrics"]["sole_gap_mm"]<=2.
            and previous[:len(held)]==held):
        previous = previous[len(held):]
    if old.get("pierce",{}).get("after")!=new.get("pierce",{}).get("after") or candidate["blocked"]!=previous:
        raise ValueError("貫通または保留対象が変化")
    if any(x not in old["warnings"] for x in new["warnings"] if not x.startswith(("破綻候補 ","支持中の足と床の差"))):
        raise ValueError("再制作で新しい警告")
    if any(a["foot_contact"]!=b["foot_contact"] for a,b in zip(old["timeline"],new["timeline"],strict=True)):
        raise ValueError("接地する足が変わりました")
    for key in ("sole_gap_mm","sole_step_mm"):
        a,b = old["metrics"].get(key),new["metrics"].get(key)
        if a is not None and (b is None or b>a+.01):
            raise ValueError("接地が悪化または未測定 "+key)
    old_glb,new_glb = [Replay(Path(x["glb_file"])) for x in (prior,candidate)]
    if old_glb.bones!=new_glb.bones or old_glb.parts.keys()!=new_glb.parts.keys():
        raise ValueError("骨または部品の構成が変化")
    rebuilt = []
    for k,v in new_glb.parts.items():
        if not np.isfinite(v.V).all() or not len(v.T) or v.T.min()<0 or v.T.max()>=len(v.V):
            raise ValueError("再生成した部品の頂点または三角形が不正 "+k)
        if not np.array_equal(old_glb.parts[k].T,v.T):
            if not k.startswith("Halo_"):
                raise ValueError("素体の面対応が変化 "+k)
            rebuilt.append(k)
    return rebuilt


def improvement(old,new,visual_gain=False):
    if set(new.get("screen",{}).get("outside",[]))-set(old.get("screen",{}).get("outside",[])):
        return "人物の輪郭が新たに画面から外れました"
    if set(new["missing"])-set(old["missing"]):
        return "測定できなくなった項目あり"
    if set(new["unmet"])-set(old["unmet"]):
        return "達成済みの項目が悪化"
    for k in old["unmet"]:
        if body_plan.excess(k,new["values"][k])>body_plan.excess(k,old["values"][k])+.01:
            return "別の指標が悪化 "+k
    if old["face"].get("samples"):
        a,b = old["face"]["samples"],new["face"].get("samples",[])
        if len(a)!=len(b) or any(x["frame"]!=y["frame"] or (x["ok"] and not y["ok"]) for x,y in zip(a,b)):
            return "試写で顔の見え方が悪化または未測定"
    if visual_gain and new["loss"]<=old["loss"]:
        return None
    if new["loss"]>=old["loss"]-.001 and not (new["loss"]<=old["loss"] and new["collapse"]<old["collapse"]):
        return "全身の改善を確認できません"


def run(folder,out,*,plan_only=False,max_trials=None,direction=None):
    base = Path(folder).resolve()
    model,plan,files,record,report = refine.load(base)
    setup = settings(plan,direction)
    if max_trials is not None and (type(max_trials) is not int or max_trials<1):
        raise ValueError("試行上限は1以上の整数です")
    if plan_only:
        return dict(scope="actor.whole.plan",ok=True,checked=False,executed=False,plan=setup)
    if out is None:
        raise ValueError("別の出力先が必要です")
    dest = Path(out).resolve()
    if dest.is_relative_to(base) and dest!=base/"improvements":
        raise ValueError("初回結果の外を指定してください")
    source = base/"original/project.json"
    inputs = actor.inputs(source)
    def unchanged():
        if actor.inputs(source)!=inputs or actor.inputs(model/"project.json")!=files:
            raise ValueError("処理中に原本または人物が変わりました")
    def character(r):
        data = spec.normalize(design.read(Path(r["model"])))
        return dict(data["character"],look=data["look"])
    dest.mkdir(parents=True,exist_ok=False)
    save(dest/"plan.json",setup)
    original_report = report
    proof = {}
    first = view = evaluate(base,record,character(report),dest/"initial")
    view["acting"] = critique.assess(base,record,dest/"initial",direction)
    q = plan["request"]
    if isinstance(q,str):
        q = actor_intent.parse(q)
    locks = deepcopy(q)
    best,trials,seen = base,[],set()
    stop = "met"
    def pending():
        return view["unmet"] or view["collapse"] or critique.pending(view["acting"])
    while pending():
        stop = "unavailable"
        technical = body_plan.proposals(q,locks,character(report),record,view)
        # 悪化した区間だけを取り除く再試行も通常の試行数と重複検査に含める。
        followup = []
        def proposals():
            for item in chain(critique.actions(q,record,view["acting"]),technical):
                yield item
                while followup:
                    yield followup.pop()
        for method,changes in proposals():
            trial = dict(deepcopy(q),**changes,spin=False,views=True)
            key = json.dumps(trial,sort_keys=True)
            if key in seen:
                continue
            if max_trials is not None and len(trials)>=max_trials:
                stop = "budget"
                break
            seen.add(key)
            unchanged()
            path = dest/f"trial-{len(trials)+1:03}"
            step = dict(method=method,changes=changes,output=str(path),improved=False)
            try:
                candidate = actor.run(source,trial,path)
                if not candidate["checked"]:
                    raise ValueError(candidate.get("error","制作未完了"))
                after = results.load(path/"studio")
                if method=="surface":
                    layers = after.get("surface",{}).get("layers",[])
                    if layers:
                        step["surface"] = layers[-1]
                if method=="ease_tracks":
                    step["easing"] = after.get("ease_tracks",{})
                if method=="stride_balance":
                    step["stride_balance"] = after.get("stride_balance",{})
                step["rebuilt"] = guard(record,after,report,candidate)
                new = evaluate(path,after,character(candidate),path/"analysis")
                step.update(values=new["values"],loss=new["loss"],unmet=new["unmet"])
                new["acting"] = critique.assess(path,after,path/"analysis",direction)
                step["acting"] = new["acting"]
                gain = critique.prefers(view["acting"],new["acting"],direction,step)
                reason = improvement(view,new,gain)
                if reason:
                    if method=="ease_tracks":
                        kept = body_plan.retain_motion(changes,step.get("easing"),view,new)
                        if kept:
                            followup.append((method,kept))
                    raise ValueError(reason)
                checked = rebuild.check(original_report,candidate)
                if checked:
                    step["rebuilt_verified"] = checked
                proof = checked
                best,q,view,record,report = path,trial,new,after,candidate
                step.update(improved=True,reason="全身を再検査して改善を確認")
            except (ValueError,RuntimeError,OSError,ArithmeticError,ImportError) as exc:
                step["reason"] = str(exc)
            trials.append(step)
            save(dest/f"{path.name}.json",step)
            if step["improved"]:
                stop = "continue" if pending() else "met"
                break
            stop = "stalled"
        if stop!="continue":
            break
    unchanged()
    if any(t["improved"] and set(t["changes"])&{"body","hair","outfit"} for t in trials):
        actor.rotate(Path(report["model"]).parent,dest,character(report)["body"]["height"])
    return finish(dest,setup,base,best,record,report,first,view,trials,stop,proof)


def finish(dest,setup,base,best,record,report,first,view,trials,stop,proof):
    direction = setup.get("direction")
    issues = list(dict.fromkeys([*report["issues"],*framing.warnings(view["screen"])]))
    if proof:
        resolved = "面対応の再確認が必要 "+", ".join(sorted(proof))
        issues = [issue for issue in issues if issue!=resolved]
    if "outline" in view["missing"]:
        issues.append("試写の輪郭に未測定のコマがあります")
    if any(k in view["missing"] for k in body_view.TRACKS):
        issues.append("同じカット内で手足と重心の急変を測るには3コマ以上が必要です")
    result = dict(scope="actor.whole",checked=True,executed=True,goal=setup,original=str(base),
                  selected=str(best),model=report["model"],selected_plan=record["plan"],
                  initial=first,final=view,attempts=trials,improved=best!=base,
                  stop_code=stop,goal_met=stop=="met",ok=stop=="met" and not issues,
                  issues=issues,rebuilt_verified=proof,blocked=report["blocked"],frames=record["frames"],fps=record["fps"],
                  video=report["video"],glb_file=report["glb_file"],review=str(dest/"review.html"),
                  quality="演技と魅力は演出意図に対する試写の推定。最終判断は未実施" if direction else "試作用の測定範囲のみ。造形と演技の採否は未判定")
    save(dest/"result.json",result)
    from .whole_review import publish
    publish(dest,result)
    return result
