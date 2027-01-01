"""AP08. 直前の採用案から補正方法を切り替え、別案ごとに全身と出力を照合。"""
from collections import Counter
from pathlib import Path
from copy import deepcopy
from time import perf_counter
from . import framing,quality,visual

from ..motion_studio import design, results, session
from ..move.audit import regressions
from .actor import inputs, inspect, check_cross
from .recovery import _same_record, save


def worse(before,after,method,part):
    old = before["audit"]["after"]
    new = list(after["audit"]["after"])
    if method in ("surface","whole"):
        # 腰の平行移動を取り除いた全可視面の再計測が一致した場合だけ、丸めによる差を除く。
        for stage in ("stride_balance","ease_tracks"):
            for proof in after.get(stage,{}).get("rounding",[]):
                e = proof["event"]
                prior = dict(e,ratio=proof["original_ratio"])
                if e in new and prior in old and prior in proof["rechecked"]:
                    new[new.index(e)] = prior
    if method=="surface":
        # 各面の再計測で同じコマ内の改善を確認できた場合だけ最悪面の交代を許す。
        for proof in after.get("surface",{}).get("face_changes",[]):
            a,b = proof["before"],proof["after"]
            if a in old and b in new and a.get("part")==b.get("part")==part and a["frame"]==b["frame"] and a["kind"]==b["kind"]:
                new[new.index(b)] = dict(b,face=a["face"])
    return regressions(old,new)


def retained(before,after):
    shifts = before.get("plan",{}).get("stride_balance")
    if shifts and (after.get("plan",{}).get("stride_balance")!=shifts or
                   not after.get("stride_balance",{}).get("applied")):
        return False
    for field in ("surface","weights"):
        def layers(record):
            if field=="surface":
                return record.get("surface",{}).get("layers",[])
            return record["audit"].get("weight_layers",[])
        old,new = layers(before),layers(after)
        if len(new)<len(old) or any(not item.get("applied") for item in new):
            return False
        for a,b in zip(old,new):
            if a.get("part")!=b.get("part") or a.get("key")!=b.get("key") or a.get("signature")!=b.get("signature"):
                return False
    return True


def compare(before, after, part, method="weights", old_view=None, new_view=None):
    def count(record):
        return sum(e["count"] for e in record["audit"]["after"]
                   if e.get("part")==part and e["kind"] in quality.FACE)
    reasons = []
    a_count,b_count = count(before),count(after)
    if method in ("surface","weights"):
        trial = after.get("surface",{}) if method=="surface" else after["audit"].get("weights",{})
        if not trial.get("applied"):
            reasons.append(trial.get("reason","補正が保留されました"))
        if b_count>=a_count:
            reasons.append("対象面のつぶれ・伸びが減っていません")
    elif method=="joints":
        trial = after.get("joints",{})
        if not trial.get("applied"):
            reasons.append(trial.get("reason","関節の補正なし"))
        if not any(before["metrics"].get(k) is not None and after["metrics"].get(k) is not None
                   and before["metrics"][k]-after["metrics"][k]>.01 for k in ("sole_gap_mm","sole_step_mm")):
            reasons.append("足の接地が改善していません")
    elif method=="repair":
        if not after["audit"].get("repaired"):
            reasons.append("手首の補正なし")
    elif method not in ("camera",*visual.METHODS):
        raise ValueError("未登録の補正方法")
    if old_view is not None:
        if old_view.get("error") or not new_view or framing.warnings(new_view):
            reasons.append("全身構図または動画の再確認が必要")
        elif method=="camera":
            if new_view["loss"]>=old_view["loss"]-.001:
                reasons.append("全身の構図が改善していません")
            if any(abs(b["peak"]-.84)>abs(a["peak"]-.84)+.001 for a,b in zip(old_view["cuts"],new_view["cuts"])):
                reasons.append("別のカットの構図が悪化")
        elif method in visual.METHODS:
            for a,b in zip(old_view["cuts"],new_view["cuts"],strict=True):
                if not .78<=b["peak"]<=.90 and abs(b["peak"]-.84)>abs(a["peak"]-.84)+.01:
                    reasons.append("全身の構図が悪化")
        elif new_view["loss"]>old_view["loss"]+.01:
            reasons.append("構図の変化が大きすぎます")
        if "visual" in old_view:
            reasons.extend(visual.compare(old_view["visual"],(new_view or {}).get("visual"),method))
    elif method in ("camera",*visual.METHODS):
        reasons.append("比較用の構図が未測定")
    if method in ("camera",*visual.METHODS) and (before["metrics"]!=after["metrics"] or before["audit"]["after"]!=after["audit"]["after"]):
        reasons.append("画角の変更で動作の計測値が変化")
    if before.get("pierce",{}).get("after") is not None:
        if after.get("pierce",{}).get("after")!=before["pierce"]["after"]:
            reasons.append("貫通の結果が変化、または未測定")
    if any(after.get(k,{}).get("blocked") and after[k]["blocked"]!=before.get(k,{}).get("blocked")
           for k in ("settle","audit","pierce","joints")):
        reasons.append("新しい保留または保留対象の変化")
    if any(x not in before.get("warnings",[]) for x in after.get("warnings",[]) if not x.startswith("破綻候補 ")):
        reasons.append("新しい警告あり")
    if not retained(before,after):
        reasons.append("先行する補正を同じ形で保持できません")
    if worse(before,after,method,part):
        reasons.append("前後のコマまたは全身で新しい異常・悪化を検出")
    for key in ("sole_gap_mm","sole_step_mm"):
        a,b = before["metrics"].get(key),after["metrics"].get(key)
        if a is not None and (b is None or b>a):
            reasons.append(key+" が悪化または未測定")
    if any(before[k]!=after[k] for k in ("fps","frames","cuts")):
        reasons.append("比較する区間が変わりました")
    if after.get("glb",{}).get("main",{}).get("result")!="合格":
        reasons.append("人物GLBが不一致または未測定")
    return dict(before=a_count,after=b_count,reasons=reasons,method=method,
                improved=not reasons,part=part)


def load(folder):
    folder = Path(folder).resolve()
    report = design.read(folder/"result.json")
    plan = design.read(folder/"plan.json")
    if plan.get("kind")!="actor" or report.get("checked") is not True:
        raise ValueError("人物の検査が完了した出力フォルダを指定してください")
    actor = folder/Path(report["model"]).parent.name
    if not actor.name.startswith("actor_") or actor.is_symlink():
        raise ValueError("人物の別版を確認してください")
    from .actor import plan as build
    expected,files,model = build(folder/"original/project.json",plan["request"])
    current = inputs(actor/"project.json")
    if (not _same_record(expected,plan) or not _same_record(design.read(actor/"project.json"),model) or
        {k:v for k,v in files.items() if k!="project.json"}!={k:v for k,v in current.items() if k!="project.json"}):
        raise ValueError("人物の入力か工程が変わりました。再計測が必要です")
    before = results.load(folder/"studio")
    saved = design.read(folder/"studio/plan.json")
    if (not _same_record(saved,before["plan"]) or
            any(not _same_record(saved.get(k),v) for k,v in plan["studio"].items())):
        raise ValueError("動作の工程が変わりました")
    if (not _same_record(before.get("studio"),1) or type(before["frames"]) is not int
            or not _same_record(before["frames"],report.get("frames"))
            or not _same_record(design.inputs(actor,saved),design.inputs(actor,plan["studio"]))
            or not _same_record(before["metrics"],report["metrics"])):
        raise ValueError("検査記録と制作した工程が一致しません")
    if plan.get("cross_check"):
        from ..reconsider.history import digest, exclusions
        cross = report.get("full_cross") or {}
        path = folder/"full_cross/cross.json"
        if (not cross.get("checked") or cross.get("frames")!=before["frames"]
                or cross.get("ignored")!=exclusions(folder) or cross.get("file")!=str(path)
                or cross.get("glb_sha256")!=digest(folder/"studio/motion.glb")
                or cross.get("report_sha256")!=digest(path)):
            raise ValueError("採用する動作と整数コマの交差検査が一致しません")
    return actor,plan,current,before,report

def candidates(record,plan,part=None,unmet=None,limits=None,view=None):
    counts = Counter()
    stretch = Counter()
    steps = []
    events = record["audit"]["after"]
    for e in events:
        if e["kind"] in quality.FACE and (unmet is None or e["kind"] in unmet):
            (counts if e["kind"]=="collapse" else stretch)[e["part"]]+=e["count"]
    d = plan["studio"]
    if part is None:
        if unmet and "visual" in unmet and not d["protect"]:
            steps.extend(visual.actions(view))
        if (unmet is None or "framing" in unmet) and d["video"] and plan["camera"]=="follow" and not d["protect"]:
            steps.append(("camera",None))
        if (unmet is None or "technical" in unmet) and any(e["kind"]=="rotation" and
                e.get("bone") in ("Hand.L","Hand.R") for e in events):
            steps.append(("repair",None))
        feet = limits if limits is not None else dict(sole_gap_mm=2,sole_step_mm=5)
        if any(k in feet and (record["metrics"].get(k) or 0)>feet[k] for k in quality.FEET):
            steps.append(("joints",None))
    for name in dict.fromkeys([k for k,_ in counts.most_common()+stretch.most_common()]):
        if part is None or name==part:
            if counts[name] and not d["protect"]:
                steps.append(("weights",name))
            steps.append(("surface",name))
    return steps,dict(counts)


def proposal_for(studio,method,target,view):
    trial = deepcopy(studio)
    if method in visual.METHODS:
        if not visual.adjust(trial,method,target,view):
            return None
    elif method=="camera":
        if not view or view.get("error") or not view["pixels"]["ok"]:
            return None
        if not any(c["factor"]!=1 for c in view["cuts"]):
            return None
        for shot,cut in zip(trial["shots"],view["cuts"],strict=True):
            cam = shot["camera"]
            cam["lens"] = round(max(8.,min(400.,cam["lens"]*cut["factor"])),5)
    elif method in ("weights","surface"):
        if method=="weights" and target in (trial.get("surface") or []):
            # 重みは表面補正の前に解くため、保持した同部品の表面補正を再変形させない。
            return None
        previous = trial.get(method) or []
        if isinstance(previous,str):
            previous = [previous]
        trial[method] = [*previous,target]
    else:
        if trial.get(method):
            return None
        trial[method] = True
    return trial


def evaluate_trial(actor,trial,path,before,method,target,view):
    # 全身で悪化した案は動画を描かずに棄却。数値が改善したものは描画を含めて再確認する。
    if method not in ("camera",*visual.METHODS) and (trial["video"] or trial["views"]):
        probe = path/"numeric"
        session.run(actor,dict(deepcopy(trial),video=False,views=False),probe)
        intermediate = results.load(probe)
        delta = compare(before,intermediate,target,method)
        if not delta["improved"]:
            delta.update(numeric_only=True)
            return intermediate,None,delta
        path = path/"rendered"
    session.run(actor,deepcopy(trial),path)
    after = results.load(path)
    now = framing.evaluate(path,after) if view is not None else None
    if view and "visual" in view:
        now["visual"] = visual.evaluate(path,after,path/"visual",now)
    delta = compare(before,after,target,method,view,now)
    if now and "visual" in now:
        delta["visual"] = now["visual"]
        if method in visual.METHODS:
            delta["cut"] = target
            delta["part"] = None
            delta["camera"] = trial["shots"][target]["camera"]
    delta["output"] = str(path)
    if not (path/"motion.glb").is_file() or any(trial[k] and not (path/file).is_file()
            for k,file in (("video","preview.mp4"),("views","views.png"))):
        delta["reasons"].append("必要な出力がありません")
        delta["improved"]=False
    return after,now,delta


def cross_increase(before,after):
    """延べ組数だけで相殺しないように、整数コマ・部品の組ごとに調べる。"""
    prior = design.read(before["file"])["timeline"]
    current = design.read(after["file"])["timeline"]
    for a,b in zip(prior,current,strict=True):
        old = {(i,j):(total,new) for i,j,total,new in a["pairs"]}
        for i,j,total,new in b["pairs"]:
            n,m = old.get((i,j),(0,0))
            if total>n or new>m:
                return f'整数コマの交差候補が増加（{b["frame"]}コマ、{i} / {j}、合計{n}→{total}組、休止時にない組{m}→{new}組）'


def status(record,view,limits,part,plan,report,cross=None):
    issues = inspect(record,plan,cross)["issues"] + report.get("shape",{}).get("issues",[])
    if view is not None:
        issues.extend(framing.warnings(view))
    return quality.assess(record,view,limits,part,issues)


def run(folder,out=None,plan_only=False,part=None,framing_only=False,*,goal=None,max_trials=None):
    folder = Path(folder).resolve()
    actor,plan,current,before,report = load(folder)
    if goal is None and not framing_only and part is None:
        goal = plan.get("goal")
    limits = quality.targets(plan,goal,part,framing_only)
    if max_trials is not None and (type(max_trials) is not int or max_trials<1):
        raise ValueError("試行数の上限は1以上の整数です")
    steps,counts = candidates(before,plan,part,limits,limits)
    if part and not any(e.get("part")==part for e in before["audit"]["after"]):
        raise ValueError("対象部品の異常が記録されていません")
    if framing_only and (part or ("camera",None) not in steps):
        raise ValueError("構図の補正には保護のない全身追従の動画が必要です。部品指定は併用できません")
    proposal = dict(steps=steps,collapsed_faces_by_frame=counts,goal=limits,max_trials=max_trials,
                    part=part,protected=plan["studio"]["protect"],camera=plan["camera"])
    if plan.get("cross_check"):
        proposal["cross_check"] = True
    if "visual" in limits:
        proposal["visual"] = dict(model="animeface",samples_per_cut=7,
                                  methods=list(visual.METHODS),decision="試写を評価してからカットごとに選択")
    if plan_only:
        return dict(ok=True,executed=False,checked=False,scope="actor.repair.plan",plan=proposal)
    if not out:
        raise ValueError("別案の出力先 --out を指定してください")
    dest = Path(out).resolve()
    if dest.is_relative_to(folder) and dest!=folder/"improvements":
        raise ValueError("元の結果の外に保存してください")
    dest.mkdir(parents=True,exist_ok=False)
    save(dest/"plan.json",proposal,new=True)
    best = folder/"studio"
    studio = plan["studio"]
    view = framing.evaluate(best,before) if studio["video"] and plan["camera"]=="follow" else None
    if "visual" in limits:
        view["visual"] = visual.evaluate(best,before,dest/"initial-visual",view)
    first_view = view
    cross = report["full_cross"] if plan.get("cross_check") else None
    initial = state = status(before,view,limits,part,plan,report,cross)
    attempts,skipped = [],[]
    rounds = 0
    stop = "met"
    while not state["met"]:
        if view and view.get("visual",{}).get("error"):
            stop = "unavailable"
            break
        queue,_ = candidates(before,plan,part,state["unmet"],limits,view)
        if not queue:
            stop = "unavailable"
            break
        rounds += 1
        improved_round = False
        for method,target in queue:
            if state["met"]:
                break
            remaining,_ = candidates(before,plan,part,state["unmet"],limits,view)
            if (method,target) not in remaining:
                continue
            trial = proposal_for(studio,method,target,view)
            if trial is None:
                skipped.append(dict(method=method,part=target,round=rounds,
                                    reason="採用済みの表面補正を保持" if method=="weights" else "測定不足、変更不要、または適用済み"))
                continue
            if max_trials is not None and len(attempts)>=max_trials:
                stop = "budget"
                break
            if inputs(actor/"project.json")!=current:
                raise ValueError("人物が処理中に変わりました")
            path = dest/f"trial-{len(attempts)+1:03}"
            start = perf_counter()
            previous = state
            try:
                after,now,delta = evaluate_trial(actor,trial,path,before,method,target,view)
                if delta["improved"]:
                    output = Path(delta["output"])
                    candidate = None
                    if cross is not None:
                        candidate = check_cross(folder,output,output/"full_cross",after)
                        delta["full_cross"] = candidate
                        reason = cross_increase(cross,candidate)
                        if reason:
                            delta["reasons"].append(reason)
                    proposed = status(after,now,limits,part,plan,report,candidate)
                    if set(proposed["unmet"])-set(state["unmet"]):
                        delta["reasons"].append("達成済みの目標が未達に戻りました")
                    if delta["reasons"]:
                        delta["improved"] = False
                    else:
                        best,before,studio,view,cross = output,after,trial,now,candidate
                        improved_round = True
                        state = proposed
            except (ValueError,RuntimeError,ArithmeticError,ImportError,OSError) as exc:
                delta = dict(part=target,method=method,improved=False,reasons=[str(exc)],error=True)
            delta.update(folder=str(path),seconds=round(perf_counter()-start,3),round=rounds,
                         prior=previous["values"],retained=state["values"],selected=str(best))
            attempts.append(delta)
            save(dest/f"{path.name}.json",delta,new=True)
        if stop=="budget":
            break
        if not improved_round:
            stop = "stalled" if attempts else "unavailable"
            break
    if inputs(actor/"project.json")!=current:
        raise ValueError("人物が処理中に変わりました")
    check = inspect(before,plan,cross)
    check["issues"].extend(report.get("shape",{}).get("issues",[]))
    for key,filename in (("glb_file","motion.glb"),("video","preview.mp4"),("views","views.png")):
        if (best/filename).is_file():
            check[key] = str(best/filename)
        elif key=="glb_file" or studio[key]:
            check["issues"].append("選択した案に出力がありません "+filename)
    if plan["spin"] and not (folder/"spin.mp4").is_file():
        check["issues"].append("立ち姿とT字の動画がありません")
    if view is not None:
        check["issues"].extend(framing.warnings(view))
    if view and view.get("visual",{}).get("error"):
        check["issues"].append("試写の画像評価が未測定 "+view["visual"]["error"])
    state = quality.assess(before,view,limits,part,check["issues"])
    if any(x.startswith(("選択した案に出力","立ち姿とT字の動画")) for x in check["issues"]):
        state["met"] = False
        state["unmet"].append("output")
        stop = "unavailable"
    improved = any(a["improved"] for a in attempts)
    labels = dict(met="指定した技術目標を達成",unavailable="適用可能な補正がありません",
                  stalled="残件に対する候補を一巡して改善なし",budget="指定した試行数の上限に到達")
    result = dict(**check,comparison=attempts[-1] if attempts else None,attempts=attempts,
                  scope="actor.repair",checked=True,executed=bool(attempts),improved=improved,
                  ok=state["met"] and not check["issues"],quality="目視未確認",original=str(folder),selected=str(best),
                  skipped=skipped,selected_plan=studio,initial_view=first_view,framing=view,
                  rounds=rounds,goal=limits,goal_part=part,initial=initial,final=state,
                  goal_met=state["met"],stop_code=stop,stop=labels[stop])
    from .actor_review import comparison
    comparison(dest,result)
    result["review"] = str(dest/"review.html")
    save(dest/"result.json",result,new=True)
    return result

