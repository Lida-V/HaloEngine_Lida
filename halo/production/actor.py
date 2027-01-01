"""AP08. モデルの別版を組み、同じ人物をMotion Studioで検査する。"""
from copy import deepcopy
from pathlib import Path
import hashlib
import json
import os
import platform
import time
from uuid import uuid4

import numpy as np

from .. import spec, film
from ..core.coords import m_to_mm
from ..motion_studio import design, session
from . import pictures
from .actor_intent import convert
from .recovery import save


def inputs(source):
    """作品フォルダの形状設定も保護。キャッシュ・動画・実行コードは複製しない。"""
    from . import _unique
    from ..portable import _read_source
    root = source.parent
    home = root.resolve()
    data, seen = {}, {}

    def version(path):
        resolved = path.resolve()
        if not resolved.is_relative_to(home):
            raise ValueError(f"作品の外を参照する設定が含まれます（{path}）")
        info = resolved.stat()
        return resolved, info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns

    def read(path):
        name = path.relative_to(root).as_posix()
        if name not in data:
            seen[path] = version(path)
            data[name] = _read_source(seen[path][0])
        return data[name]

    def settings():
        files = [p for p in root.glob("*.json") if p.is_file()]
        for sub in ("models","face","design"):
            files.extend((root/sub).rglob("*.json"))
        return files

    # form.json の relief・shade は組立時にも法線やカラーのシートを読む。
    def sheets(x):
        if isinstance(x,list):
            for item in x:
                yield from sheets(item)
        elif isinstance(x,dict):
            for key,value in x.items():
                if key in ("sheet","絵") and isinstance(value,str):
                    yield value
                else:
                    yield from sheets(value)
    files = settings()
    missing = set()
    for file in files:
        if file.parent != root or file.name.casefold() not in ("form.json", "deco.json"):
            continue
        # シート選択と保存には同じ版の設定を使う。
        for stem in sorted(set(sheets(json.loads(read(file), object_pairs_hook=_unique)))):
            if not stem or "/" in stem or "\\" in stem or ":" in stem or stem in (".",".."):
                raise ValueError("造形用シートには作品内の名前を指定してください")
            for suffix in ("","_gray","_normal","_depth","_parts"):
                path = root/"design"/(stem+suffix+".png")
                if path.is_file():
                    read(path)
                else:
                    missing.add(path)
    for path in files:
        read(path)
    if set(files) != set(settings()) or any(p.is_file() for p in missing):
        raise ValueError("読み込み中に作品の設定や画像の構成が変わりました")
    for path, before in seen.items():
        if not path.is_file() or version(path) != before:
            raise ValueError(f"読み込み中に作品の設定や画像が変わりました（{path}）")
    return data


def plan(source, request):
    data = inputs(source)
    from . import _unique
    raw = json.loads(data["project.json"],object_pairs_hook=_unique)
    original = None
    if isinstance(request,dict) and "operation" in request:
        from . import direct
        if direct.choice(request).named:
            from ..identity import require_lida
            require_lida(source, data=data)
        original = deepcopy(request)
        model,info,request = direct.actor_input(raw,request)
    else:
        model,info = convert(raw,request)
    # 副ファイルを黙って脱落させない。独立した作品として再開できる形だけを受け付ける。
    for item in (raw.get("world") or {}).get("items",[]):
        if item.get("type")=="asset" and Path(item["file"]).as_posix() not in data:
            raise ValueError("小物は作品内のJSONを相対指定してください "+item["file"])
    studio = info["studio"]
    design.check(source,deepcopy(studio))
    ops = ["character.build"]
    if info["changes"]:
        ops.append("measure.rest")
    ops.append("motion-studio")
    ops.extend(studio["tools"])
    ops.extend(k for k in ("edits","pierce","settle","support_step","ease_tracks","stride_balance","handoff","pins","surface","skin_repair","glb","video","views") if studio.get(k))
    if info.get("cross_check"):
        ops.append("full_cross")
    if info["spin"]:
        ops.append("notes.spin")
    job = dict(version=1, kind="actor", request=request, operations=ops,
               inputs={name:hashlib.sha256(content).hexdigest() for name,content in data.items()},
               **info)
    if original is not None:
        job["direct"] = original
        motion = original["steps"][-1] if original["operation"]=="actor.motion" else original
        if "constraints" in motion["options"]:
            ops.append("verify.hand_foot")
        if {"wave_size","mouth"} & motion["options"].keys():
            ops.append("verify.expression")
        if {"fps","constraints","wave_size","mouth"} & motion["options"].keys():
            from ..film import shot_frames
            fps = model["movie"]["fps"]
            job["timing"] = dict(fps=fps,frames=sum(n for _,n in shot_frames(studio["shots"],fps)))
    return job,data,model


def measure(folder, raw):
    from ..stage import Stage
    stage = Stage(spec.normalize(deepcopy(raw)),folder,world=False,plan_only=True)
    rig,scale = stage.rig,stage.scale
    def point(name):
        return rig.H[rig.i[name]]
    span = np.linalg.norm(point("UpperArm.L")-point("UpperArm.R"))
    length = np.linalg.norm(point("Hand.L")-point("UpperArm.L"))
    parts = {k:p for k,p in stage.base.parts.items() if k not in getattr(stage.base,"helpers",())}
    if not parts or not all(np.isfinite(p.V).all() for p in parts.values()):
        raise ValueError("組立後の頂点が空または非有限値です")
    return dict(height_mm=float(m_to_mm(stage.base.height*scale)),
                shoulder_mm=float(m_to_mm(span*scale)), arm_span_left_mm=float(m_to_mm(length*scale)),
                vertices=sum(len(p.V) for p in parts.values()), parts=len(parts),
                skeleton=list(rig.names)),parts,scale


def compare(original,actor,changes):
    a,old,k = measure(original,design.read(original/"project.json"))
    b,new,h = measure(actor,design.read(actor/"project.json"))
    issues = []
    old_bones,new_bones = a.pop("skeleton"),b.pop("skeleton")
    if old_bones!=new_bones:
        issues.append("骨の構成が変わりました")
    moved = {}
    different = sorted(set(old)^set(new))
    for name in sorted(set(old)&set(new)):
        p,q = old[name],new[name]
        if p.V.shape!=q.V.shape or not np.array_equal(p.T,q.T):
            different.append(name)
            continue
        displacement = m_to_mm(np.linalg.norm(p.V*k-q.V*h,axis=1))
        if displacement.max(initial=0)>1e-5:
            moved[name] = round(float(displacement.max()),5)
    if different:
        issues.append("面対応の再確認が必要 "+", ".join(different[:6]))
    if not moved and any(x["before"]!=x["after"] for key,x in changes.items() if key.startswith(("body.","face."))):
        issues.append("指定を変更しても頂点が動いていません")
    return dict(before=a,after=b,changed_parts_mm=moved,unmatched=different,issues=issues,
                added=sorted(set(new)-set(old)),removed=sorted(set(old)-set(new)),
                added_bones=sorted(set(new_bones)-set(old_bones)),removed_bones=sorted(set(old_bones)-set(new_bones)))


def check_cross(folder,studio,out,record):
    """採用対象のGLBを変更せずに調べる。整数コマの交差候補を延べ組数で返す。"""
    from ..reconsider.history import exclusions, digest
    from . import full_cross
    ignored = exclusions(folder)
    details = full_cross.scan(studio/"motion.glb",out,ignored=ignored,progress=None)
    rows = details["timeline"]
    frames = record["frames"]
    if (frames<=0 or details["frames"]!=frames
            or [r["frame"] for r in rows]!=list(range(frames))):
        raise ValueError("貫通検査のコマ数が制作した動作と一致しません")
    totals = {key:sum(r[key] for r in rows) for key in ("total","new","between","new_between","self_pairs")}
    return dict(file=str(out/"cross.json"),checked=True,frames=frames,ignored=ignored,
                glb_sha256=digest(studio/"motion.glb"),report_sha256=digest(out/"cross.json"),
                method=details["method"],limits=details["limits"],rest=details["rest"],**totals)


def inspect(record, job, cross=None):
    issues = list(record["warnings"])
    metrics = record["metrics"]
    expected = sum(n for _,n in film.shot_frames(job["studio"]["shots"],record["fps"]))
    if expected!=record["frames"]:
        issues.append("指定したコマ数と出力が異なります")
    if record.get("glb",{}).get("main",{}).get("result")!="合格":
        issues.append("人物GLBの再読込が未確認または不一致")
    if not record.get("audit",{}).get("ok"):
        issues.append("全身検査に残件があります")
    if record.get("audit",{}).get("protected",[])!=sorted(set(job["studio"].get("protect",[]))):
        issues.append("保護するコマと全身検査の記録が一致しません")
    if record.get("audit",{}).get("blocked"):
        issues.append("全身検査で保留した補正があります")
    if metrics.get("sole_gap_mm") is None or (metrics["sole_gap_mm"]>2 and not any("2mm超" in w for w in issues)):
        issues.append("支持足の高さが未測定または2 mm超")
    if "gait" in job["studio"]["tools"]:
        if metrics.get("sole_step_mm") is None or metrics["sole_step_mm"]>5:
            issues.append("支持中の水平移動が未測定または5 mm/コマ超")
    correction = record.get("settle",{})
    if correction.get("blocked"):
        issues.append("支持足の補正で悪化候補あり")
    pierce = record.get("pierce",{})
    if job["studio"]["pierce"]:
        if "after" not in pierce:
            issues.append("貫通を測定できませんでした")
        if pierce.get("blocked") or pierce.get("after"):
            issues.append("貫通の検査に残件あり。詳細は studio/result.json の pierce")
    if job.get("cross_check"):
        if not cross or not cross.get("checked") or cross["frames"]!=record["frames"]:
            issues.append("整数コマの交差検査が未確認です")
        elif cross["total"]:
            issues.append(f'整数コマの交差候補は延べ{cross["total"]}組（休止時にない組は{cross["new"]}組）。'
                          "意図的な重なりとの区別は未確認です。詳細は result.json の full_cross.file")
    events = record.get("audit",{}).get("after",[])
    return dict(frames=record["frames"],fps=record["fps"],metrics=metrics,
                audit_samples=events[:6],glb=record.get("glb",{}).get("main"),
                unmeasured=record.get("audit",{}).get("not_tested",[]),
                issues=list(dict.fromkeys(issues)),settled=correction.get("applied",False),
                blocked=correction.get("blocked",[])+pierce.get("blocked",[])+record.get("audit",{}).get("blocked",[]),
                pierce_remaining=len(pierce["after"]) if "after" in pierce else None,
                **({"full_cross":cross} if cross is not None else {}))


def rotate(actor, folder, height):
    from .. import notes,spin
    notes.build(actor)
    scene = notes.Scene(actor)
    try:
        spin.run(scene,actor,at=.5,wide=height*1.32,hidden=(),size=(480,480),out=folder/"spin.mp4")
    finally:
        if scene.R is not None:
            scene.R.clear()


def _progress_log(path):
    """初回は新規作成し、以後はこの実行が書いたログだけに追記する。"""
    from ..graphics import save_state, _state
    version = None

    def reopen(name, flags):
        # 直前に消された場合も再作成しない。パイプへの置換で待たない。
        return os.open(name, (flags & ~os.O_CREAT) | getattr(os, "O_NOFOLLOW", 0)
                       | getattr(os, "O_NONBLOCK", 0))

    def progress(message):
        nonlocal version
        error = f"進捗の保存先が変わりました（{path}）"
        if save_state(path) != version:
            raise ValueError(error)
        data = (str(message) + "\n").replace("\n", os.linesep).encode("utf8")
        with open(path, "xb" if version is None else "ab",
                  opener=None if version is None else reopen) as log:
            info = os.fstat(log.fileno())
            # Windows の lstat と fstat では ctime の意味が違う。パス同士は全項目を再照合する。
            if info.st_nlink != 1:
                raise ValueError(error)
            if version is not None:
                opened = _state(info)
                same = (opened[:4] == version[:4] and opened[5:] == version[5:]
                        if os.name == "nt" else opened == version)
                if not same or save_state(path) != version:
                    raise ValueError(error)
            log.write(data)
            log.flush()
            written = _state(os.fstat(log.fileno()))
        # Windows では閉じた時点で更新日時が確定する。
        after = save_state(path)
        if after is None or after[:3] != written[:3] or after[2] != info.st_size + len(data):
            raise ValueError(error)
        version = after
    return progress


def run(source, request, out=None, *, plan_only=False, resume=None, auto=False,goal=None,max_trials=None,
        match_video=None,whole_body=False,direction=None,checkpoint=None):
    start = time.perf_counter()
    if resume:
        stored = design.read(resume)
        if "interrupted" in stored:
            raise ValueError("途中で変更・中止された旧計画です。新しい依頼で制作してください。")
        request = stored.get("direct",stored["request"])
    if whole_body:
        if match_video is not None or goal is not None:
            raise ValueError("--whole は見本・部分目標と併用できません")
        if not resume:
            from .actor_intent import parse
            q = parse(request) if isinstance(request,str) else request
            if isinstance(q,dict):
                request = {"video":True,**q}
    if match_video is not None and not resume:
        from .actor_intent import parse
        q = parse(request) if isinstance(request,str) else request
        if isinstance(q,dict):
            request = {"camera":"source","video":True,**q}
    job,data,model = plan(source,request)
    auto = auto or job.get("visual",False)
    from .quality import targets
    if max_trials is not None and (type(max_trials) is not int or max_trials<1):
        raise ValueError("試行数の上限は1以上の整数です")
    if whole_body:
        from . import whole
        limits = whole.settings(job,direction)
        auto = True
    elif match_video is not None:
        from . import match
        if goal is not None:
            raise ValueError("--match と --goal は併用できません")
        limits = match.settings(job,match_video)
        auto = True
    else:
        limits = targets(job,goal) if auto else None
    from .tools import readiness, requirements
    keys = requirements(job)
    if whole_body:
        keys.append("productionwhole")
        if direction:
            keys.append("productionacting")
    if match_video is not None:
        keys.append("productionmatch")
    if (limits or {}).get("visual"):
        keys.append("productionvisual")
    environment = readiness(keys)
    unavailable = [k for k,v in environment.items() if not v["ok"]]
    if unavailable and not plan_only:
        raise ValueError("必要な機能を確認してください "+"、".join(k+" "+environment[k].get("reason","") for k in unavailable))
    from .recovery import _same_record
    if resume and not _same_record(stored, job):
        raise ValueError("入力または人物の工程が変わりました。計画を作り直してください")
    if out is None:
        if not plan_only:
            raise ValueError("--out で新規フォルダを指定してください")
        return dict(ok=True,executed=False,checked=False,scope="actor.plan",plan=job,environment=environment,auto=auto,goal=limits,max_trials=max_trials)
    folder = Path(out).resolve()
    if folder.is_relative_to(source.parent.resolve()):
        raise ValueError("出力先は元作品の外に指定してください")
    previous = Path(resume).resolve().parent if resume else None
    if previous and folder.is_relative_to(previous) and (previous/"environment.json").is_file():
        raise ValueError("再開時は前回の出力先の外に保存してください")
    folder.mkdir(parents=True,exist_ok=False)
    save(folder/"plan.json",job,new=True)
    save(folder/"environment.json",environment,new=True)
    if plan_only:
        return dict(ok=True,executed=False,checked=False,scope="actor.plan",plan=job,environment=environment,auto=auto,goal=limits,max_trials=max_trials)
    original = folder/"original"
    # notesの保存単位は作品フォルダの末尾名。実行間の取り違えを防ぐ。
    actor = folder/("actor_"+uuid4().hex[:12])
    report = dict(ok=False,executed=True,checked=False,quality="目視未確認",scope="actor",
                  system=platform.system(),model=str(actor/"project.json"),folder=str(folder),
                  operations=job["operations"],changes=job["changes"],issues=[])
    progress = _progress_log(folder/"steps.txt")
    try:
        for home in (original,actor):
            for name,content in data.items():
                path = home/name
                path.parent.mkdir(exist_ok=True,parents=True)
                if home == actor and name == "project.json":
                    # 編集後の設計を一度だけ新規保存する。原本は original に残す。
                    continue
                pictures.put(path,content)      # 設定画は同じ中身を1つだけ保存する
        pictures.sweep()
        save(actor/"project.json",model,new=True)
        if job["changes"]:
            progress("体型・顔の編集前後を計測")
            report["shape"] = compare(original,actor,job["changes"])
        dest = folder/"studio"
        studio = deepcopy(job["studio"])
        from . import actor_restore
        def solve(steps):
            if checkpoint is not None:
                from .actor_checkpoint import MotionUpdates
                steps = MotionUpdates(steps,checkpoint,job,report,source,data)
            session.run(actor,studio,dest,progress,motion_resume=steps,
                        numpy_surface_audit=studio.get("settle",False) and "gait" in studio["tools"])
        record,report["recovery"] = actor_restore.motion(
            previous,folder,actor/"project.json",job,model,source,data,progress,solve)
        cross = None
        if job.get("cross_check"):
            progress("出力GLBの全整数コマで部品間の交差と自己交差を検査")
            cross = check_cross(folder,dest,folder/"full_cross",record)
        report.update(inspect(record,job,cross))
        if job["studio"].get("skin_repair"):
            surface = record.get("surface",{})
            report["skin_repair"] = {k:surface[k] for k in ("applied","skipped","reason") if k in surface}
            if not surface:
                report["issues"].append("肌の補正結果を確認できません")
        if job.get("direct",{}).get("operation") in ("motion.edit","actor.motion"):
            from . import gesture_support
            report["motion_review"] = gesture_support.review(source,job,record)
            if {"verify.hand_foot","verify.expression"}.intersection(job["operations"]):
                from . import performance
                review = performance.verify(dest/"motion.glb",job,record)
                report["motion_review"]["constraints"] = review
                report["issues"].extend(review["issues"])
        report["issues"].extend(report.get("shape",{}).get("issues",[]))
        if job["spin"]:
            progress("立ち姿とT字を一周")
            rotate(actor,folder,spec.normalize(model)["character"]["body"]["height"])
        for key,path in (("glb_file",dest/"motion.glb"),("views",dest/"views.png"),
                         ("video",dest/"preview.mp4"),("spin",folder/"spin.mp4")):
            if path.is_file() and path.stat().st_size:
                report[key] = str(path)
            elif key=="glb_file" or (job["spin"] if key=="spin" else job["studio"][key]):
                report["issues"].append("出力がありません "+path.name)
        if job["camera"] in ("follow","front") and job["studio"]["video"]:
            from . import framing
            report["framing"] = framing.evaluate(dest,record)
            report["issues"].extend(framing.warnings(report["framing"]))
        if inputs(source)!=data:
            report["issues"].append("元作品が処理中に変わりました")
        report.update(checked=True,ok=not report["issues"])
        from .actor_review import publish
        publish(folder,report,record)
        report["review"] = str(folder/"review.html")
        progress("要確認" if report["issues"] else "技術検査完了")
    except (ValueError,RuntimeError,ImportError,ArithmeticError,OSError) as exc:
        report.update(ok=False,checked=False,error=str(exc))
    report["seconds"] = round(time.perf_counter()-start,3)
    save(folder/"result.json",report,new=True)
    if auto and report["checked"] and inputs(source)==data:
        if whole_body:
            progress("見本なしで全身の輪郭・髪・服・手足と重心を再検査")
            return whole.run(folder,folder/"improvements",max_trials=max_trials,direction=direction)
        if match_video is not None:
            progress("見本の全コマから目の形と頭の回転を再検査")
            if match.digest(Path(match_video))!=limits["sha256"]:
                raise ValueError("制作中に見本動画が変わりました")
            return match.run(folder,folder/"improvements",match_video,max_trials=max_trials)
        from . import refine
        progress("目標と比較しながら補正と全コマ検査を反復")
        result = refine.run(folder,folder/"improvements",goal=goal,max_trials=max_trials)
        return dict(result,executed=True,model=report["model"],baseline=str(folder/"result.json"))
    return report
