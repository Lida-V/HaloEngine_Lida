from hashlib import sha256
import json
from pathlib import Path
import os
import shutil
from ..production import critique,recovery,whole
from ..production.execute import save
from ..reconsider.history import read,digest
from . import contacts,performance


def copy_checked(source,dest,expected):
    """動画も一度に読み込まず、先に保存された別版と複製中の変更を検出する。"""
    from ..portable import _write_new,_output_state
    source = Path(source)
    if source.is_symlink() or not source.is_file():
        raise ValueError(f"試写の複製元を確認してください（{source}）")
    def copy(stream):
        with source.open("rb") as src:
            shutil.copyfileobj(src,stream,length=1024**2)
        stream.flush()
        os.fsync(stream.fileno())
    try:
        written = _write_new(dest,copy,source.stat().st_size)
    except FileExistsError as exc:
        raise ValueError(f"試写の保存先に同名のファイルがあります（{dest}）") from exc
    if digest(dest)!=expected or _output_state(dest)!=written:
        raise ValueError(f"試写の複製が記録と一致しません（{dest}）")
    return written


def locate(folder):
    report = read(folder/"result.json")
    if not report.get("checked"):
        raise ValueError("検査済みの人物が必要です")
    if report.get("scope")=="actor":
        studio = folder/"studio"
        record = read(studio/"result.json")
        if Path(report["glb_file"]).resolve()!=(studio/"motion.glb").resolve():
            raise ValueError("制作元とGLBが一致しません")
        return studio,record,report,None
    if report.get("reconsider") is not None:
        from ..reconsider.history import plan
        _,record,arcs = plan(folder)
        return folder,record,report,arcs
    raise ValueError("人物の制作結果またはAP11出力を指定してください")


def _source_version(record,report,arcs):
    """実際に評価に渡した計測・判定・接触区間を照合する。JSONの字下げやキー順は不問。"""
    version = sha256()
    for row in (record,report,arcs):
        version.update(json.dumps(row,sort_keys=True,ensure_ascii=False,allow_nan=False,
                                  separators=(",",":")).encode("utf8"))
        version.update(b"\n")
    return version.hexdigest()


def checked_source(item,*,resume=False):
    source = locate(Path(item["folder"]))
    if resume or "source_sha256" in item:
        current = _source_version(*source[1:])
        # 旧版では再開時の記録を基準にする。初回評価時の版は確かめられない。
        if resume and "source_sha256" not in item:
            item["source_sha256"] = current
        if item["source_sha256"]!=current:
            raise ValueError("制作元の計測・判定・接触区間が変わりました。試写の確認からやり直してください")
    return source


def measure(folder,intent,dest,declared=()):
    studio,record,report,arcs = locate(folder)
    version = _source_version(record,report,arcs)
    glb = studio/"motion.glb"
    video = studio/"preview.mp4"
    start = digest(glb),digest(video)
    perf = performance.evaluate(glb,video,record,intent,dest)
    ignored = contacts.exclusions(report.get("actor_folder",folder))
    rows = contacts.scan(glb,dest/"contacts.json",declared=declared,arcs=arcs,ignored=ignored)
    if start!=(digest(glb),digest(video)):
        raise ValueError("計測中に映像または動作が変わりました")
    item = dict(bundle(folder,dest,perf,rows,report),ignored=ignored,source_sha256=version)
    checked_source(item)
    return item


def bundle(folder,dest,perf,rows,report):
    return dict(folder=str(folder),directory=str(dest),performance=perf,
                contacts=[{k:v for k,v in row.items() if k!="risks"} for row in rows],
                contacts_sha256=digest(dest/"contacts.json"),
                issues=report.get("issues",[]),blocked=report.get("blocked",[]),
                technical_ok=bool(report.get("ok")),remaining=report.get("after"))


def decide(item,request,record,*,allow=False,cue=None):
    scores = item["performance"]["scores"]
    if not scores or any("error" in r for r in scores):
        return "unmeasured",[]
    if not item["contacts"]:
        return "contacts_missing",[]
    if not allow:
        return "review",[]
    if not isinstance(request,dict) or len(record["cuts"])!=1:
        return "scope",[]
    if request.get("protect") or record["plan"].get("protect"):
        return "protected",[]
    if cue=="greeting":
        from .revise import compose
        smile = item["performance"]["cuts"][0]["face"].get("mouthSmile",{})
        if not smile or request.get("edits"):
            return "cue_review",[]
        try:
            job = compose(request,record,dict(smile=True,bow=True,right=True,balance=True),smile)
        except ValueError:
            return "cue_review",[]
        return "retry",[("greeting",{k:v for k,v in job.items() if request.get(k)!=v})]
    if request.get("performance") or record["plan"]["shots"][0].get("expression"):
        return "protected",[]
    row = scores[0]
    if cue=="smile":
        # 演出指示が明示された場合だけ、動きのない表情にも笑顔の別案を作る。
        face = item["performance"]["cuts"][0]["face"]
        if "mouthSmile" not in face or face["mouthSmile"]["span"]>.02:
            return "cue_review",[]
        return "retry",[("smile",dict(performance={"0":{"smile":s}})) for s in (.85,.65,.4)]
    elif min(row["appeal"],row["natural"])>=4:
        return "goal_review",[]
    else:
        method = row["action"]
    if method not in ("smile","gaze","nod","tilt"):
        return "human",[]
    options = list(critique.actions(request,record,scores))
    return ("retry",options) if options else ("protected",[])


def compare(first,trial,intent):
    left,right = first["performance"],trial["performance"]
    reasons = []
    if first.get("contacts")==[] or trial.get("contacts")==[]:
        reasons.append("接触の対象が未設定")
    votes = []
    old,new = left["scores"],right["scores"]
    if len(old)!=len(new) or not old:
        reasons.append("カット数が不一致")
    else:
        for a,b in zip(old,new):
            if "error" in a or "error" in b or (a["cut"],a["frames"])!=(b["cut"],b["frames"]):
                reasons.append("同一時刻の画像評価が不足")
                continue
            if a["appeal"]>b["appeal"] or a["natural"]>b["natural"]:
                reasons.append("魅力または自然さが低下")
    if "opening" in left or "opening" in right:
        from .opening import improved
        if not improved(left.get("opening"),right.get("opening")):
            reasons.append("笑顔の立ち上がり・強さと全身の動き出しを再確認")
    delta = performance.regressions(left["cuts"],right["cuts"])
    if delta:
        reasons.append("手足・頭・重心の加速度に要確認の変化")
    before,after = (checked_source(x) for x in (first,trial))
    try:
        if whole.guard(before[1],after[1],before[2],after[2]):
            reasons.append("面対応を再確認する必要があります")
    except ValueError as exc:
        reasons.append(str(exc))
    # 破綻候補の件数を含む表示文は件数が減っても変わる。面別の悪化は whole.guard が判定する。
    if any(x not in first["issues"] and not x.startswith("破綻候補 ") for x in trial["issues"]):
        reasons.append("技術検査で新しい問題が発生")
    ignored = first.get("ignored",[])
    if ignored!=trial.get("ignored",[]):
        reasons.append("接触の除外設定が異なります")
    change = contacts.worse(*[read(Path(x["directory"])/"contacts.json") for x in (first,trial)],
                            ignored=ignored)
    if change:
        reasons.append("部品間の貫通候補が新規発生または悪化")
    # 数値検査で保留が決まっている場合、費用の高い順序反転の再採点は不要。
    if not reasons:
        for a,b in zip(old,new,strict=True):
            performance.verify_sheet(a)
            performance.verify_sheet(b)
            try:
                results = critique.compare(a,b,intent)
                votes.append(results)
                if [r["winner"] for r in results]!=["B","A"]:
                    reasons.append("比較順を入れ替えると優位が一致しないか同等")
            except ValueError as exc:
                reasons.append(str(exc))
    return dict(preferred=not reasons,reasons=reasons,votes=votes,acceleration=delta,contacts=change)

def make(source,out,*,intent,request=None,allow=False,budget=1,cue=None,declared=()):
    """既存の人物制作を呼び、初稿の試写、演出の別案、保存後の再判定まで進める。"""
    from .. import production
    if not 1<=len(intent.strip())<=300 or budget<1 or (cue and not allow):
        raise ValueError("演出意図・試行上限・別案の許可を確認してください")
    out.mkdir(parents=True,exist_ok=False)
    folder = source
    if request:
        q = read(request)
        if not isinstance(q,dict) or not q.get("video") or not source.is_dir() or not (source/"project.json").is_file():
            raise ValueError("人物の作品フォルダと試写ありの依頼が必要です")
        folder = out/"original"
        production.run(source,q,folder)
    first = measure(folder,intent,out/"initial",declared)
    _,record,report,_ = checked_source(first)
    q = read(folder/"plan.json")["request"] if report["scope"]=="actor" else None
    state,options = decide(first,q,record,allow=allow,cue=cue)
    trials = []
    for n,(method,change) in enumerate(options[:budget],1):
        trial = out/f"trial-{n:03}"
        spec = dict(q,**change)
        spec.update(spin=False,video=True,views=True)
        if method in ("tilt","nod") and q.get("edits"):
            state = "protected"
            break
        if method=="greeting" and not report.get("changes"):
            from .gesture import prepare
            spec,search = prepare(folder/"original"/"project.json",spec,record["frames"])
            if search:
                save(out/f"gesture-{n:03}.json",search)
        production.run(folder/"original",spec,trial)
        after = measure(trial,intent,out/f"check-{n:03}",declared)
        result = compare(first,after,intent)
        trials.append(dict(method=method,changes=change,item=after,**result))
        if result["preferred"]:
            state = "candidate"
            break
        # 採点のゆらぎや計測不足を再試行で押し切らない。
        state = "hold"
        if not result["votes"] or any([x["winner"] for x in pair]!=["B","A"] for pair in result["votes"]):
            break
    return finish(out,first,state,trials)


def finish(out,first,state,trials):
    from .stage_page import publish
    accepted = bool(trials and trials[-1]["preferred"])
    selected = trials[-1]["item"] if accepted else first
    for item in [first]+[step["item"] for step in trials]:
        studio,_,_,_ = checked_source(item)
        perf = item["performance"]
        for score in perf["scores"]:
            performance.verify_sheet(score)
        if (digest(studio/"motion.glb")!=perf["glb"] or digest(studio/"preview.mp4")!=perf["video"]
                or digest(Path(item["directory"])/"contacts.json")!=item["contacts_sha256"]):
            raise ValueError("判定の途中で動作、試写または接触検査が変わりました")
    result = dict(scope="actor.direction",executed=True,checked=True,ok=False,
                  state=state,selected=selected["folder"],human="pending",initial=first,trials=trials,
                  technical_ok=selected["technical_ok"],review=str(out/"index.html"))
    recovery.save(out/"result.json",result,new=True)
    publish(out,result)
    return dict(scope=result["scope"],state=state,review=result["review"],selected=result["selected"],
                technical_ok=result["technical_ok"],human="pending",issues=selected["issues"],ok=False)
