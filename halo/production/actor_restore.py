"""AP11。人物の動作計算とGLB照合をひとつの段として保存する。採否は再開時にも判定する。"""
from copy import deepcopy
from hashlib import sha256
import json
import os
from pathlib import Path
import platform
import re
import shutil
import stat
from tempfile import TemporaryDirectory

from .. import film, spec
from ..core.geom import ROOT
from ..file_move import move_new
from ..motion_studio import design, results
from . import recovery


def _hash(data):
    return sha256(json.dumps(data,sort_keys=True,allow_nan=False).encode()).hexdigest()


def dependencies(model,data):
    """作品内の設計とシートは actor.inputs。共有の素体・素材・動作計算と描画の版も記録する。"""
    import numpy, scipy
    from PIL import __version__ as pillow
    # normalize はカット名等を補う。モデルと工程表は shots を共有している。
    c = spec.normalize(deepcopy(model))["character"]
    if c.get("from"):
        return None  # 他作品の参照先まで検査できない場合は解き直す。
    # 検索・確認画面など、再開時に作り直す部分の改訂では動作を解き直さない。
    code = ROOT/"halo"
    # CADのSTEP変換・配布アプリは人物制作から呼ばない。bodyfit と footfit は outline.json だけを読む。
    skip = {"production","film_review","game_review","ui","cad","cad_audit","package",
            "doctor.py","cli.py","bodyfit.py","footfit.py"}
    # 空だけの背景で小物・ゲーム指定のない試写。session.output は Stage.movie の環境音を通さない。
    # 背景や小物を組む場合は、静物の変換も含めて従来どおり照合する。
    if (not model.get("game") and set(model.get("world") or {})<={"sky"}
            and not (model.get("movie") or {}).get("audio")
            and not {"modifiers.json","sound.json"} & data.keys()):
        skip.update(("portable.py","acoustics","play_control.py","control/saves.py"))
    paths = [p for p in code.rglob("*.py")
             if p.relative_to(code).parts[0] not in skip and p.relative_to(code).as_posix() not in skip]
    # person._foot は outline.json の foot がある作品だけに適用する。
    if "foot" not in json.loads(data.get("outline.json",b"{}")):
        paths = [p for p in paths if p not in (code/"body/foot_form.py",code/"body/toe_nail.py")]
    paths.extend((ROOT/"engine").rglob("*.hlsl"))
    paths.extend(p for p in (ROOT/"bin").rglob("*") if p.suffix in (".dll",".so",".dylib",".pyd"))
    for name in ("base/"+c["base"],"motions","hair","sew","vfx","models","audio"):
        paths.extend(p for p in (ROOT/"assets"/name).rglob("*") if p.is_file())
    versions = [platform.system(),platform.machine(),platform.python_version(),numpy.__version__,scipy.__version__,pillow]
    env = {k:os.environ.get(k) for k in ("HALO_RENDER","HALO_COMPUTE","HALO_VIDEO_ENCODER","HALO_PIERCE_NUMPY")}
    files = {p.relative_to(ROOT).as_posix():recovery.digest(p) for p in paths}
    files["runtime"] = _hash([versions,env])
    return files


def _dependencies(model,data,job):
    deps = dependencies(model,data)
    if deps and job["studio"].get("skin_repair"):
        # この補正だけは制作側のコードも Motion Studio の出力に影響する。
        name = "halo/production/skin_support.py"
        deps[name] = recovery.digest(ROOT/name)
    return deps


def _path(root,name):
    path = root/name
    if path.is_symlink() or path.resolve()!=path or not path.is_relative_to(root):
        raise ValueError("復旧対象に別の場所へのリンクがあります")
    return path


def _artifacts(record,studio):
    names = ["plan.json","result.json","motion.glb"]
    if studio["video"]:
        names.append("preview.mp4")
        if record.get("dance"):
            names.append("beat.wav")
    if studio["views"]:
        names.append("views.png")
    if "gait" in record:
        names.append("gait.png")
        if "scapula_image" in record["gait"]:
            names.append("scapula.png")
    return names


def _verify(record,plan,project,studio):
    """全身検査の不合格・保留も記録の一部。動作自体の照合が済んだことだけを確認。"""
    expected = design.inputs(project,studio)
    frames = record["frames"]
    fps = design.read(project)["movie"]["fps"]
    cuts = [list(pair) for pair in film.shot_frames(studio["shots"],fps)]
    glb,audit = record["glb"]["main"],record["audit"]
    same = recovery._same_record
    if (not same(plan, expected) or not same(record["plan"], expected) or record["main"] != "main"
            or type(record["fps"]) not in (int, float) or record["fps"] != fps or not same(record["cuts"], cuts)
            or type(frames) is not int or sum(n for _, n in cuts) != frames
            or len(record["timeline"]) != frames
            or any(type(x["frame"]) is not int or x["frame"] != i for i, x in enumerate(record["timeline"]))
            or glb["result"] != "合格" or not same(glb["frames"], frames) or not same(audit["frames"], frames)
            or not same(audit["protected"], sorted(set(studio["protect"]))) or type(audit["ok"]) is not bool):
        raise ValueError("動作、保護コマ、検査記録またはGLBの照合が不一致です")
    if studio["video"] and (not same(record["video"]["frames"], frames) or len(record["camera"]["views"]) != frames):
        raise ValueError("試写とカメラのコマ数が一致しません")
    if studio["views"] and (type(record["view_frame"]) is not int or not 0 <= record["view_frame"] < frames):
        raise ValueError("確認図のコマが範囲外です")


def checkpoint(folder,project,job,record,deps):
    studio = folder/"studio"

    def version(path):
        info = _path(path.parent, path.name).lstat()
        if not stat.S_ISREG(info.st_mode):
            raise ValueError(f"復旧対象が通常のファイルではありません {path}")
        return info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns

    names = _artifacts(record,job["studio"])
    checked = {studio / name: version(studio / name) for name in names}
    _verify(record,design.read(studio/"plan.json"),project,job["studio"])
    if not recovery._same_record(record, design.read(studio / "result.json")):
        raise ValueError("検査した動作記録と保存された内容が異なります")
    hashes = recovery.files(studio,names)
    keep = folder/"restore"
    keep.mkdir()
    # 出力を削除しても試写と図の本来の絵を維持。上書き破損は両方に及ぶので必ず再照合する。
    for name in names:
        if name not in ("motion.glb","plan.json"):
            try:
                os.link(_path(studio,name),_path(keep,name))
            except FileExistsError:
                raise
            except OSError:
                # ハードリンクを作れない保存先でも試写の欠損から復旧できるようにする。
                with _path(studio,name).open("rb") as source,_path(keep,name).open("xb") as out:
                    shutil.copyfileobj(source,out)
            else:
                # リンク作成で状態変更時刻は変わる。実体・大きさ・更新時刻は同じはず。
                now = version(studio / name)
                if checked[studio / name][:-1] != now[:-1]:
                    raise ValueError("リンク作成中に出力が変わりました " + name)
                checked[studio / name] = now
            checked[keep / name] = version(keep / name)
            if recovery.digest(_path(keep,name))!=hashes[name]:
                raise ValueError("復旧用の控えを保存中に内容が変わりました "+name)
    for path, before in checked.items():
        if version(path) != before:
            raise ValueError(f"復旧記録の確定前に出力または控えが変わりました {path}")
    marker = dict(version=1,plan=_hash(job),dependencies=_hash(deps),actor=project.parent.name,files=hashes)
    recovery.save(_path(keep,"studio.json"),dict(marker,checksum=_hash(marker)),new=True)


def restore(base,folder,project,job,data,deps):
    from .actor import inputs
    if not deps or os.environ.get("HALO_FRESH")=="1":
        raise ValueError("依存の照合対象外または再計算指定")
    receipt = design.read(_path(base,"restore/studio.json"))
    marker = receipt.copy()
    checksum = marker.pop("checksum")
    if (checksum != _hash(marker) or type(marker["version"]) is not int or marker["version"] != 1
            or marker["dependencies"] != _hash(deps)
            or marker["plan"]!=_hash(job) or not re.fullmatch("actor_[0-9a-f]{12}",marker["actor"])):
        raise ValueError("依存、工程または復旧記録が一致しません")
    old = _path(base,marker["actor"]+"/project.json")
    if inputs(_path(base,"original/project.json"))!=data or inputs(old)!=inputs(project):
        raise ValueError("前回の原本または編集後の人物が一致しません")
    dest = folder/"studio"
    missing = []
    with TemporaryDirectory(dir=folder) as temp:
        stage = Path(temp)/"studio"
        stage.mkdir()
        def copy(name):
            path = _path(base,"studio/"+name)
            if not path.exists() and name not in ("motion.glb","plan.json"):
                path = _path(base,"restore/"+name)
                missing.append(name)
            if not path.is_file() or not path.stat().st_size:
                raise ValueError(name+" がありません")
            shutil.copyfile(path,stage/name)
            if recovery.digest(stage/name)!=marker["files"][name]:
                raise ValueError(name+" の内容が前回と異なります")
        copy("result.json")
        copy("plan.json")
        record = results.load(stage)
        names = _artifacts(record,job["studio"])
        if set(names)!=set(marker["files"]) or Path(record["project"])!=old:
            raise ValueError("保存した動作と出力一覧が一致しません")
        _verify(record,design.read(stage/"plan.json"),project,job["studio"])
        for name in names[2:]:
            copy(name)
        # 別の出力先で再び修正・再開できるよう、今回の人物と成果物を参照する。
        record["project"] = str(project)
        record["glb"]["main"]["path"] = str(dest/"motion.glb")
        if job["studio"]["video"]:
            record["video"]["path"] = str(dest/"preview.mp4")
        recovery.save(stage/"result.json",record)
        # 試写などを複製する間に取り下げられた記録で再開しない。
        if not recovery._same_record(receipt, design.read(_path(base, "restore/studio.json"))):
            raise ValueError("複製中に人物の復旧記録が変わりました")
        move_new(stage,dest)
    return missing


def partial(base,folder,project,job,data,deps,info,progress):
    """前回がGLBの確定前に止まっている場合だけ、途中の数値を候補にする。"""
    from .actor import inputs
    from ..motion_studio.motion_resume import Checkpoint
    if not deps:
        return None
    prior = None
    if (base and os.environ.get("HALO_FRESH")!="1" and not (base/"restore").exists()
            and (base/"partial/pose.json").is_file()):
        try:
            candidates = [p for p in base.glob("actor_*") if re.fullmatch("actor_[0-9a-f]{12}",p.name)]
            if (len(candidates)==1 and inputs(_path(base,"original/project.json"))==data
                    and inputs(_path(base,candidates[0].name+"/project.json"))==inputs(project)
                    and recovery._same_record(design.read(_path(base,"studio/plan.json")),
                                              design.inputs(project,job["studio"]))):
                prior = base
        except (OSError,RuntimeError,ValueError,TypeError,KeyError) as exc:
            progress("中断時の設計を照合できません　"+str(exc))
    # 姿勢と揺れの後で必ず作り直す映像・拍音。試写自体の復旧では引き続き照合する。
    output = {"halo/film/video.py","halo/sound.py","halo/dance/sound.py"}
    motion_deps = {k:v for k,v in deps.items() if k not in output}
    return Checkpoint(folder,prior,_hash([job,motion_deps]),info,progress)


def motion(previous,folder,project,job,model,source,data,progress,solve):
    from .actor import inputs
    info = dict(reused=[],restored=[],saved=False)
    try:
        deps = _dependencies(model,data,job)
    except (OSError,ValueError,RuntimeError,TypeError) as exc:
        info["unsaved"] = "依存を照合できません "+str(exc)
        deps = None
    if previous and deps and (previous/"restore/studio.json").is_file():
        try:
            info["restored"] = restore(previous,folder,project,job,data,deps)
            info["reused"].append("motion-studio")
            progress("照合済みの動作とGLBを再利用")
        except (OSError,ValueError,RuntimeError,KeyError,TypeError,AttributeError) as exc:
            info["reason"] = str(exc)
            progress("保存したGLBを再利用できません　"+str(exc))
    steps = None
    if not info["reused"]:
        steps = partial(previous,folder,project,job,data,deps,info,progress)
        solve(steps)
    record = results.load(folder/"studio")
    # 保存できないときも、出力したGLBの交差検査・試写の検査・確認画面作成は続ける。
    try:
        if not deps:
            info.setdefault("unsaved","参照元が別作品のため、動作の再利用は対象外です")
        elif inputs(source)!=data:
            info["unsaved"] = "制作中に元作品が変わりました"
        elif deps!=(now:=_dependencies(model,data,job)):
            info["unsaved"] = "動作計算中に依存が変わりました"
            info["changed"] = sorted(k for k in deps.keys() | now.keys() if deps.get(k)!=now.get(k))
        else:
            checkpoint(folder,project,job,record,deps)
            info["saved"] = True
    except (OSError,ValueError,RuntimeError,KeyError,TypeError,AttributeError) as exc:
        info["unsaved"] = str(exc)
    if not info["saved"]:
        progress("動作の復旧用記録は未保存　"+info["unsaved"])
    if steps:
        try:
            steps.clear()
        except OSError as exc:
            progress("中間ファイルの一部が残りました　"+str(exc))
    return record,info
