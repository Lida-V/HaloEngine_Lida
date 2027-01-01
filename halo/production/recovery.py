"""制作工程ごとに検査済みの出力を確定し、失敗した工程だけを新しい場所でやり直す。"""
import errno
import hashlib
import json
import os
from pathlib import Path
import shutil


def save(path,data,*,new=False,expected=None):
    # 同名の .tmp は中断した別の工程のものかもしれない。今回書いた版だけを確定する。
    from ..graphics import read_saved_bytes,save_json_text,save_state
    before = save_state(path)
    if new and before is not None:
        raise FileExistsError(errno.EEXIST,"同名の復旧記録があります",str(path))
    if expected is not None:
        prior = json.dumps(expected,ensure_ascii=False,indent=2,allow_nan=False)
        if before is None or read_saved_bytes(path,label="復旧記録")!=prior.replace("\n",os.linesep).encode():
            raise ValueError(f"制作中に復旧記録が変更されました。保存先を確認してください {path}")
    text = json.dumps(data,ensure_ascii=False,indent=2,allow_nan=False)
    save_json_text(path,text,before,array=None)


def replace_plan(path,expected,data):
    """今回書いた工程表だけを更新する。応答待ちの編集は中断記録でも上書きしない。"""
    from ..graphics import read_saved_bytes,save_json,save_state
    from .compound import Hold
    before = save_state(path)
    text = json.dumps(expected,ensure_ascii=False,indent=2,allow_nan=False)
    if before is None or read_saved_bytes(path,label="工程表")!=text.replace("\n",os.linesep).encode():
        raise Hold("plan_changed","制作中に工程表が変更されました。変更された版を残しました。")
    save_json(path,data,before,indent=2)


def digest(path):
    with path.open("rb") as source:
        return hashlib.file_digest(source,"sha256").hexdigest()


def files(directory,artifacts):
    if not isinstance(artifacts,list) or not artifacts:
        raise ValueError("検査する成果物がありません")
    hashes = {}
    for name in artifacts:
        p = Path(name)
        if (p.anchor or ".." in p.parts or ":" in name or not p.parts
                or not (directory/p).resolve().is_relative_to(directory.resolve())):
            raise ValueError("成果物が出力先の外を参照しています")
        target = directory/p
        if not target.is_file() or not target.stat().st_size:
            raise ValueError("成果物が欠落しています "+name)
        hashes[name] = digest(target)
    return hashes


def outputs_match(job,artifacts):
    from .scene_tools import artifacts as expected
    if job["kind"]=="sound":
        from . import scene_sound
        return artifacts==scene_sound.artifacts()
    names = expected(job["kind"])
    names[-1:-1] = job.get("effects",{}).get("artifacts",[])
    return artifacts==names


_SAVE = "ap10.save"
_BACKUP = "ap10.save.backup"


def _record(path):
    from . import _unique
    return json.loads(path.read_bytes(),object_pairs_hook=_unique)


def _same_record(left,right):
    """JSONのキー順は問わず、真偽値・整数・小数は区別する。"""
    return json.dumps(left,sort_keys=True,allow_nan=False)==json.dumps(right,sort_keys=True,allow_nan=False)


def _methods(job):
    return job.get("encoders") if job["kind"] in ("film","sound") else ["game"]


def _game_hashes(root,job,step):
    """検査済みの保存だけが欠けた場合に、同じ工程の独立した控えを照合する。"""
    from ..control import saves
    from ..play_control import stamp
    backup = root/_BACKUP
    if backup.is_symlink() or backup.stat().st_nlink!=1:
        return None
    hashes = files(root,[_BACKUP if name==_SAVE else name for name in step["artifacts"]])
    hashes[_SAVE] = hashes.pop(_BACKUP)
    if hashes!=step["hashes"]:
        return None
    # 後続工程で中断した場合、全体の結果はないことがある。完了した工程の記録は必須。
    attempts = root.parent/"attempts.json"
    result = root.parent/"result.json"
    if attempts.is_symlink() or result.is_symlink():
        return None
    rows = _record(attempts)
    if not any(row.get("kind")=="game" and row.get("folder")==step["folder"]
               and row.get("checked") is True and row.get("ok") is True for row in rows):
        return None
    if result.exists():
        previous = _record(result)
        if (not _same_record(previous["attempts"],rows)
                or not any(_same_record(step,s) for s in previous["steps"])):
            return None
    report = _record(root/"measurement.json")
    if (any(not _same_record(report[k],job[k]) for k in ("project_file","frames","size"))
            or report["source_unchanged"] is not True
            or report["play"]["save_resume_checked"] is not True
            or report["play"]["save_resume_ok"] is not True):
        return None
    state = saves.load(backup,stamp(job["project_file"]))
    if not isinstance(state.get("play"),dict) or not state["play"].get("game"):
        return None
    return hashes


def load_step(previous,job,*,restore_save=False):
    """通常の検査は控えがあっても本体が壊れていれば失敗する。復旧時に限り控えを探す。"""
    marker = previous/(job["kind"]+".json")
    if not marker.is_file() or marker.is_symlink():
        return None
    try:
        step = _record(marker)
        if not _same_record(step["job"],job) or not all(step.get(k) is True for k in ("ok","executed","checked")):
            return None
        if step.get("method") not in (_methods(job) or ()) or not isinstance(step.get("issues",[]),list):
            return None
        if not outputs_match(job,step["artifacts"]):
            return None
        root = (previous/step["folder"]).resolve()
        if root.parent!=previous.resolve() or root.name!=step["folder"] or not root.name.startswith(job["kind"]+"-"):
            return None
        if restore_save:
            if job["kind"]!="game" or step.get("issues"):
                return None
            actual = _game_hashes(root,job,step)
        else:
            actual = files(root,step["artifacts"])
        if not actual or actual!=step["hashes"]:
            return None
        return root,step
    except (KeyError,TypeError,ValueError,OSError,RuntimeError,AttributeError):
        return None


def temporary(exc):
    return isinstance(exc,(TimeoutError,BlockingIOError,InterruptedError)) or (
        isinstance(exc,OSError) and (exc.errno in (errno.EAGAIN,errno.EBUSY,errno.EINTR,errno.ETIMEDOUT)
                                    or getattr(exc,"winerror",None) in (32,33)))


def run_step(job,out,prior,attempts,execute,alternative):
    """一時エラーは同じ手段で1回。方式固有の失敗だけ別方式に切り替える。"""
    kind = job["kind"]
    # 再計算の理由を追記する前に、前回ディスクへ保存した範囲を覚えておく。
    recorded = len(attempts)
    verified = load_step(prior,job) if prior else None
    reuse = "reuse"
    if prior and not verified and kind=="game":
        verified = load_step(prior,job,restore_save=True)
        reuse = "restore_save"
    if prior and not verified:
        attempts.append(dict(kind=kind,action="rebuild",reason="完了記録なし、または出力が前回と不一致"))
    methods = _methods(job)
    if not methods:
        raise ValueError("使用できる動画の保存方法がありません")
    for index,method in enumerate(methods):
        for repeat in range(2):
            dest = out/(kind+"-"+str(len(attempts)+1))
            action = reuse if verified else "retry" if repeat else "reselect" if index else "run"
            row = dict(kind=kind,action=action,method=method,folder=dest.name,checked=False)
            attempts.append(row)
            try:
                if verified:
                    source,prior_step = verified
                    dest.mkdir()
                    for name in prior_step["artifacts"]:
                        (dest/name).parent.mkdir(parents=True,exist_ok=True)
                        origin = _BACKUP if action=="restore_save" and name==_SAVE else name
                        # 新しい工程フォルダでも、再開中に同名の別保存が先着することがある。
                        with (source/origin).open("rb") as src, (dest/name).open("xb") as dst:
                            shutil.copyfileobj(src,dst)
                    result = prior_step
                    row["method"] = prior_step["method"]
                else:
                    result = execute(job,dest,method)
                row["checked"] = result.get("checked") is True
                if not (row["checked"] and result.get("ok") is True and result.get("executed") is True):
                    raise ValueError("検査未完了または不合格 "+str(result.get("issues",[])))
                if not outputs_match(job,result.get("artifacts")):
                    raise ValueError("出力したファイルが計画と一致しません")
                hashes = files(dest,result["artifacts"])
                if verified and hashes!=prior_step["hashes"]:
                    raise ValueError("再利用中に出力が変わりました")
                if kind=="game":
                    # 前の版へのリンクにしない。再利用・復元した版も単独で次の復元に使える。
                    from ..control import saves
                    original = saves._slot_info(dest/_SAVE)
                    with (dest/_SAVE).open("rb") as source_file, (dest/_BACKUP).open("xb") as copy:
                        shutil.copyfileobj(source_file,copy)
                    backup = saves._slot_info(dest/_BACKUP)
                    if backup is None or digest(dest/_BACKUP)!=hashes[_SAVE]:
                        raise ValueError("ゲームの保存と控えが一致しません")
                    # 控えだけが検査時の内容でも、出力が変わっていれば完了にしない。
                    if (files(dest,result["artifacts"])!=hashes or saves._slot_info(dest/_SAVE)!=original
                            or saves._slot_info(dest/_BACKUP)!=backup):
                        raise ValueError("控えの作成中にゲームの出力が変更されました")
                step = dict(job=job,folder=dest.name,method=row["method"],hashes=hashes,
                            executed=True,checked=True,ok=True,artifacts=result["artifacts"],
                            issues=result.get("issues",[]))
                if verified:
                    # 複製した出力が同じでも、元の工程で取り消された判定を引き継がない。
                    marker = prior/(kind+".json")
                    if (marker.is_symlink() or not marker.is_file()
                            or not _same_record(_record(marker),prior_step)):
                        raise ValueError(f"再利用中に前回の完了記録が変更されました {marker}")
                save(out/(kind+".json"),step,new=True)
                row["ok"] = True
                return step
            except (OSError,RuntimeError,ArithmeticError,ValueError,ImportError) as exc:
                row.update(ok=False,error=str(exc),error_type=type(exc).__name__)
                if not verified and isinstance(exc,alternative) and index+1<len(methods):
                    break
                if not repeat and temporary(exc):
                    continue
                raise
            finally:
                save(out/"attempts.json",attempts,new=not recorded,
                     expected=attempts[:recorded] if recorded else None)
                recorded = len(attempts)
