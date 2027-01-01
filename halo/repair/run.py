# Copyright (c) 2026 Lida
"""3つの直しを、当てる順（立ち姿の網目 → 曲げ → 表情）にまとめて進める"""
from collections import Counter
from contextlib import ExitStack
import hashlib
import importlib
import json
import os
import stat
import tempfile
import time
from pathlib import Path

from . import review
from ..core.told import lines, told

ORDER = (("mesh", "網目", "立ち姿の網目"), ("bends", "曲げ", "曲げ崩れ"), ("expressions", "表情", "表情の崩れ"))      # (フォルダ, 人物の段の名前, 読む名前)
BACK = "repair_before.json"
LEGACY = "repair_legacy.json"


def home(project):
    """作品 → (人物の設計, 作品のフォルダ, 人物の形を置くフォルダ)"""
    from .. import person
    from ..cli import load
    from ..cli import person as who
    folder, spec = load(project)
    c = who(spec)["character"]
    d = person.home(c, folder)
    check = _check_dir(folder)
    if d.resolve() == check.resolve() or (check.exists() and d.exists() and d.samefile(check)):
        raise ValueError("人物の保存先と点検結果の保存先が同じです")
    return c, Path(folder), d


def _project_path(project, folder):
    path = Path(project)
    return path if path.is_file() else folder / "project.json"


def bare(c, folder):
    """3つの直しを当てる前まで組んだ人物"""
    from .. import person
    q = person.chain(c, folder); late = {x[1] for x in ORDER} | {"体型"}; k = next((i for i, x in enumerate(q.steps) if x[0] in late), len(q.steps)); del q.steps[k:]; return person.unlit(q.run()["b"])


def _paths(d):
    return {k: d / importlib.import_module(f"halo.{k}").FILE for k, *_ in ORDER}


def _regular(path):
    try:
        info = path.lstat()
    except FileNotFoundError:
        return None
    if (not stat.S_ISREG(info.st_mode) or info.st_nlink != 1
            or getattr(info, "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT):
        raise ValueError(f"{path.name} にリンクや通常ファイル以外は使えません")
    return info


def _read(path):
    return path.read_bytes() if _regular(path) is not None else None


def _check_dir(folder):
    check = folder / "check"
    if check.is_symlink() or getattr(check, "is_junction", lambda: False)():
        raise ValueError("check にリンクは使えません")
    return check


def _json(value):
    return json.dumps(value, ensure_ascii=False, allow_nan=False, indent=1).encode("utf8")


def _unique(pairs):
    result = dict(pairs)
    if len(result) != len(pairs):
        raise ValueError("直しの記録に同じ項目が複数あります")
    return result


def _ops(kind, data):
    if data is None:
        return []
    module = "halo.mesh.fix" if kind == "mesh" else f"halo.{kind}.mend"
    ops = json.loads(data.decode("utf8"), object_pairs_hook=_unique)
    try:
        return importlib.import_module(module).validate(ops)
    except (TypeError, KeyError, AttributeError, IndexError, OverflowError) as exc:
        raise ValueError(f"{kind}.json の操作を読み取れません") from exc


def _stage(stack, path, data):
    if data is None:
        return None
    with tempfile.NamedTemporaryFile(dir=path.parent, prefix=".repair-", delete=False) as f:
        temp = Path(f.name)
        stack.callback(temp.unlink, missing_ok=True)
        f.write(data)
        f.flush()
        if path.exists():
            os.chmod(temp, stat.S_IMODE(path.stat().st_mode))
        os.fsync(f.fileno())
    return temp


def _replace(path, expected, staged):
    if _read(path) != expected:
        raise ValueError(f"{path.name} が変更されたため、書き換えを中止しました")
    if staged is None:
        path.unlink()
    elif expected is not None:
        os.replace(staged, path)
    elif os.name == "nt":
        staged.rename(path)
    else:
        path.hardlink_to(staged)
        staged.unlink()


def _commit(before, changes, *, backup=None):
    """計算と書き出しを先に完了し、入れ替えに失敗したら自分の変更だけ戻す。"""
    with ExitStack() as stack:
        staged = {p: _stage(stack, p, data) for p, data in changes.items()}
        original = {p: _stage(stack, p, before[p]) for p in changes}
        for p, data in before.items():
            if _read(p) != data:
                raise ValueError(f"{p.name} が処理中に変更されました")
        done = []
        try:
            for p in changes:
                _replace(p, before[p], staged[p])
                done.append(p)
        except (OSError, ValueError, KeyboardInterrupt) as error:
            failed = []
            for p in reversed(done):
                # 別の編集は巻き戻さない。戻せないときは今回の控えを残す。
                if failed and backup is not None and p in (backup, backup.with_name(LEGACY)):
                    continue
                try:
                    _replace(p, changes[p], original[p])
                except (OSError, ValueError):
                    failed.append(p.name)
            if failed:
                raise ValueError(f"自動で戻せません。控えと照合してください：{'・'.join(failed)}") from error
            raise


def _digest(data):
    return None if data is None else hashlib.sha256(data).hexdigest()


def _target(folder, d):
    # character.from の変更後に別の人物へ戻さない。作品ごとの移動には対応する。
    try:
        name = os.path.relpath(d.resolve(), folder.resolve())
    except ValueError:  # Windowsでドライブが異なる場合
        name = str(d.resolve())
    return _digest(Path(name).as_posix().encode("utf8"))


def _record(target, previous, edits):
    """元の空配列とファイルなしを区別し、空白・改行も復元する。"""
    old = {k: previous[k].decode("utf8") if previous[k] is not None else None for k in edits}
    record = dict(version=2, target=target, before=old,
                  after={k: _digest(data) for k, data in edits.items()})
    return _json(dict(record, checksum=_digest(_json(record))))


class SingleRepair:
    """個別コマンド用。計算前に保存先を記録し、種類ごとに前の直しを1回分残す。"""

    def __init__(self, args, kind):
        self.kind = kind
        self.character, self.folder, self.directory = home(args.project)
        self.target = _target(self.folder, self.directory)
        self.file = _paths(self.directory)[kind]
        check = _check_dir(self.folder)
        self.report = check / self.file.name
        self.backup = check / f"{kind}_before.json"
        project = _project_path(args.project, self.folder)
        self.before = {p: _read(p) for p in (project, self.file)}
        if not args.reset:
            self.before[self.report] = _read(self.report)
            if args.sheet:
                _regular(Path(args.sheet))
                check.mkdir(exist_ok=True)
        if args.reset or (args.mend and not args.dry):
            self.before[self.backup] = _read(self.backup)

    def finish(self, report, added=()):
        """report が None のときだけ全消去。追加なしの点検では控えを更新しない。"""
        changes = {}
        old = self.before[self.file]
        if report is None or added:
            ops = _ops(self.kind, old)
            data = None if report is None else _json(ops + added)
            if data != old:
                _ops(self.kind, data)
                if self.before[self.backup] is not None:
                    _decode_backup(self.before[self.backup], self.kind, self.folder, self.directory)
                changes[self.backup] = _record(self.target, {self.kind: old}, {self.kind: data})
                changes[self.file] = data
        if report is not None:
            changes[self.report] = _json(report)
        if not changes:
            return
        if self.target != _target(self.folder, self.directory):
            raise ValueError("処理中に人物の保存先が変更されました")
        _check_dir(self.folder).mkdir(exist_ok=True)
        _commit(self.before, changes, backup=self.backup)
        if added:
            print(f"{self.file} に {len(added)} 個の直しを書きました（取り消しは --undo）")


def single(args, kind):
    """全体を消す操作と、下見や一部分だけを選ぶ操作を混ぜない。"""
    undoing = getattr(args, "undo", False)
    if args.reset or undoing:
        options = ("dry", "mend", "part", "motion", "mood", "no_skin", "quick", "sheet")
        if (args.reset and undoing) or any(getattr(args, k, None) for k in options):
            raise ValueError("--reset と --undo は、下見・修正・範囲の指定を付けずに単独で使ってください")
    if undoing:
        done = undo(args.project, kind=kind)
        print(f"戻しました：{'・'.join(done)}" if done else "直しは元の状態です")
        return None
    job = SingleRepair(args, kind)
    if args.reset:
        if job.before[job.file] is None:
            print(f"{job.file.name} に消す直しはありません")
            return None
        job.finish(None)
        print(f"{job.file.name} の直しを消しました")
        return None
    return job


def _apply(kind, b, ops):
    if ops: (importlib.import_module("halo.mesh.fix") if kind == "mesh" else importlib.import_module(f"halo.{kind}.mend")).apply(b, ops)


def _event(kind, e):
    """再検査の順を保ち、図や頂点配列は報告に持ち込まない。"""
    result = dict(kind=e["kind"], part=e["part"])
    if kind == "mesh":
        return dict(result, count=int(e["count"]), seen=int(e["seen"]))
    result.update(other=e["other"], place=e["place"], side=e["side"])
    if kind == "bends":
        return dict(result, motion=e["motion"], pose=e["worst"]["pose"])
    return dict(result, mood=e["worst"]["pose"])


def _search(kind, b, workers, minutes, say):
    rep = importlib.import_module(f"halo.{kind}.repair"); q = rep.repair(b, None, workers, minutes, True, say) if kind == "mesh" else rep.repair(b, None, workers, minutes, True, None, say=say) if kind == "bends" else rep.repair(b, workers, minutes, None, None, say=say)
    # 曲げと表情の left は採用できなかった案の記録。未探索の崩れも含む再検査結果を数える。
    if kind == "mesh":
        first, last = q["events"], q["left"]
        totals = dict(before=q["before"], after=q["after"])
    else:
        first, last = q["before"], q["after"]
        totals = dict(before=q["sum_before"], after=q["sum_after"])
    events = [_event(kind, e) for e in last]
    return q["ops"], dict(totals, found=len(first), events=events, rest=len(q.get("late" if kind == "mesh" else "rest", ()))), len(events)


def _told(out, mend):
    """種類ごとの結果 → 残った物・調べていない物"""
    ran = {k: r for k, r in out.items() if "left" in r or "review" in r}
    r = told([f"{r['name']}　再検査で {r['left']} 件残った" for r in ran.values() if r.get("left")], [f"{r['name']}（種類の指定で省いた）" for k, r in out.items() if k not in ran and r.get("skipped")] + ([] if mend else ["記録した直しに含まれない崩れ（--mend で探す）"]),
             [f"{r['name']}　{r['rest']} 件" for r in ran.values() if r.get("rest")])
    return r


def run(project, mend=False, dry=False, only=None, workers=10, minutes=None, say=print, *, confirm=None):
    """点検と直し → 記録。mend=False は点検だけ、dry=True は何も書かない"""
    if confirm is not None and (not mend or dry):
        raise ValueError("保存前の確認は --mend と一緒に使い、--dry は外してください")
    c, folder, d = home(project); names = [k for k, *_ in ORDER]
    if only and (bad := set(only) - set(names)): raise ValueError(f"知らない種類：{'・'.join(sorted(bad))}。使えるのは {'・'.join(names)}")
    t0 = time.time()
    paths = _paths(d)
    check = _check_dir(folder)
    backup, report = check / BACK, check / "repair.json"
    before = {p: _read(p) for p in paths.values()}
    if not dry:
        project_path = _project_path(project, folder)
        before[project_path] = _read(project_path)
        before[report] = _read(report)
        if mend:
            before[backup] = _read(backup)
    had = {k: _ops(k, before[p]) for k, p in paths.items()}
    target = _target(folder, d)
    b = bare(c, folder); say(f"人物を用意した（{time.time() - t0:.0f}秒）"); out = {}; new = {}
    for kind, _, name in ORDER:
        ops = had[kind]; r = out[kind] = dict(name=name, had=len(ops))
        if only and kind not in only: r["skipped"] = True; _apply(kind, b, ops); continue
        t = time.time()
        if ops:
            q = r["review"] = review.review(kind, b, ops, workers, say); n = {s: sum(x["state"] == s for x in q["rows"]) for s in (review.WORKS, review.IDLE, review.HARMS)}; say(f"【{name}】直し{len(ops)}個（{len(q['rows'])}組）　" + "・".join(f"{s} {v}組" for s, v in n.items()) + f"　崩れ（直しが効く{q['poses']}の姿で）：直しなし {q['none']} → 今 {q['whole']}（{time.time() - t:.0f}秒）"); [say(f"　{x['state']}　{x['what']}（外すと {x['effect']:+}）") for x in q["rows"] if x["state"] != review.WORKS]
        else: say(f"【{name}】記録した直しはありません")
        if mend:
            gone = set(r["review"]["drop"]) if ops else set(); ops = [o for i, o in enumerate(ops) if i not in gone]; _apply(kind, b, ops)
            if gone: say(f"　{len(gone)}個を外す（崩れ {r['review']['whole']} → {r['review']['kept']}）")
            more, total, left = _search(kind, b, workers, minutes, lambda x: say(f"　{x}")); _apply(kind, b, more); ops = ops + more; r.update(dropped=len(gone), added=len(more), left=left, **total); new[kind] = ops
            if left:
                counts = Counter(e["kind"] for e in r["events"])
                say("　内訳：" + "・".join(f"{key} {n}件" for key, n in counts.most_common()))
                for e in r["events"][:3]:
                    where = " ".join(str(e[k]) for k in ("part", "other", "place", "side", "motion", "pose", "mood") if e.get(k))
                    say(f"　{e['kind']}　{where}")
            say(f"　外した直し {len(gone)}個・足した直し {len(more)}個・再検査で残った崩れ {left}件（{time.time() - t:.0f}秒）")
        else: _apply(kind, b, ops)
    r = dict(checked=True, scope="repair", mend=bool(mend), dry=bool(dry), kinds=out, seconds=round(time.time() - t0, 1), **_told(out, mend))
    for x in lines(r): say(x)
    if not dry:
        edits = {k: _json(v) if v else None for k, v in new.items() if v != had[k]}
        changes = {}
        if edits:
            for k, data in edits.items():
                _ops(k, data)
            if before[backup] is not None:
                _, after = _decode_backup(before[backup], None, folder, d)
                if after is None:
                    _keep_legacy(backup, before, changes)
            changes[backup] = _record(target, {k: before[paths[k]] for k in edits}, edits)
            changes.update({paths[k]: data for k, data in edits.items()})
        changes[report] = _json(r)
        # 確認後に案を探し直さず、ここで用意した内容だけを保存する。
        if confirm is not None and not confirm():
            return dict(r, ops=new, person=b, cancelled=True)
        if target != _target(folder, d):
            raise ValueError("処理中に人物の保存先が変更されました")
        _check_dir(folder).mkdir(exist_ok=True)
        _commit(before, changes, backup=backup)
    return dict(r, ops=new, person=b)


def _keep_legacy(backup, before, changes):
    """旧形式には人物の情報がない。元の控えを残せる場合だけ新形式に移る。"""
    archive = backup.with_name(LEGACY)
    previous = before[archive] = _read(archive)
    if previous is None:
        changes[archive] = before[backup]
    elif previous != before[backup]:
        raise ValueError(f"{LEGACY} に別の控えがあります。別の場所に保管してください")


def _decode_backup(raw, kind, folder, d):
    paths = _paths(d)
    try:
        record = json.loads(raw.decode("utf8"), object_pairs_hook=_unique)
    except ValueError as error:
        raise ValueError(f"控えを読み取れません：{error}") from error
    if not isinstance(record, dict):
        raise ValueError("控えの形式が不正です")
    legacy = kind is None and record.keys() == paths.keys()
    if legacy:
        # 旧版の控えには全種類の操作だけが入っている。
        old = {k: _json(v) for k, v in record.items()}
    else:
        checksum = record.pop("checksum", None)
        if (record.keys() != {"version", "target", "before", "after"} or record["version"] != 2
                or checksum != _digest(_json(record)) or not isinstance(record["before"], dict)
                or not isinstance(record["after"], dict) or not record["before"]
                or not record["before"].keys() <= paths.keys()
                or (kind is not None and record["before"].keys() != {kind})
                or record["before"].keys() != record["after"].keys()
                or any(v is not None and not isinstance(v, str) for v in record["before"].values())):
            raise ValueError("控えが壊れているか、対応していない形式です")
        if record["target"] != _target(folder, d):
            raise ValueError("控えを作ったときと人物の保存先が違います")
        old = {k: v.encode("utf8") if v is not None else None for k, v in record["before"].items()}
    for k, data in old.items():
        _ops(k, data)
    return old, None if legacy else record["after"]


def undo(project, *, kind=None, restore_legacy=False):
    """一括または指定した種類の直前の変更を取り消す → 戻した種類"""
    _, folder, d = home(project)
    target = _target(folder, d)
    project_path = _project_path(project, folder)
    before = {project_path: _read(project_path)}
    paths = _paths(d)
    if kind is not None and kind not in paths:
        raise ValueError("知らない直しの種類です")
    f = _check_dir(folder) / (BACK if kind is None else f"{kind}_before.json")
    raw = before[f] = _read(f)
    if raw is None:
        raise ValueError("戻せる控えがありません")
    old, after = _decode_backup(raw, kind, folder, d)
    legacy = after is None

    if restore_legacy and not legacy:
        raise ValueError("この控えは新形式です。取り消すには --undo を使ってください")
    changes, done, edits = {}, [], {}
    for k, _, name in ORDER:
        if k not in old:
            continue
        p = paths[k]
        current = before[p] = _read(p)
        if legacy:
            ops = json.loads(old[k])
            if _ops(k, current) == ops:
                continue
            edits[k] = old[k] if ops else None
        elif current == old[k]:
            continue
        elif _digest(current) != after[k]:
            raise ValueError(f"{p.name} は直した後に変更されています。取り消しを中止しました")
        changes[p] = edits[k] if legacy else old[k]
        done.append(name)
    if edits:
        if not restore_legacy:
            raise ValueError("旧形式の控えでは後の編集を判別できません。人物の保存先を確認し、"
                             "現在の直しを退避して復元するには --restore-legacy を使ってください")
        saved = {}
        _keep_legacy(f, before, saved)
        saved[f] = _record(target, {k: before[paths[k]] for k in edits}, edits)
        changes = {**saved, **changes}
    if target != _target(folder, d):
        raise ValueError("処理中に人物の保存先が変更されました")
    _commit(before, changes, backup=f)
    return done
