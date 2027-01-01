# Copyright (c) 2026 Lida
"""AIの編集を、写しで検査してから採用する。取り消し・やり直しもできる（VS07）。

draft = Draft(作品フォルダ, {"edits.json": 新しい中身})   作品の隣に写しを作り、そこだけを変える
draft.check({"動き": fn, ...})                            fn(元の写し, 候補) → {"ok": 真偽, "checked": 真偽, ...}
draft.adopt()                                            全部通り、元が変わっていないときだけ採用する
undo(作品) / redo(作品)                                   採用した版の間を移る

- 不合格・未検査・中断では、作品にも履歴にも触れない。検査の合格は数値の合格で、見た目の採用とは別。
- 元が途中で変わっていたら Conflict。ほかの人の変更を上書きしない。
- 書き換えの途中で止まったら、次に開いたときに採用前へ戻す（recover）。
- 履歴は work/edits/ に置き、作品フォルダへは残さない。

python -m halo.control.edits <作品> [--undo | --redo]     履歴の表示と移動
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import contextlib
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import shutil
import subprocess
import sys
import tempfile
import unicodedata
import uuid

ROOT = Path(__file__).resolve().parents[2]
STORE = ROOT / "work/edits"
DESIGN = {".json", ".py"}
# 写しに入れない生成物。検査の出力もここへ出る。
GENERATED = {"renders", "review", "check", "export", "parts", "motion", "match", "__pycache__"}
PASS, FAIL, UNCHECKED, STOPPED = "合格", "不合格", "未検査", "中断"


class Conflict(RuntimeError):
    """候補を作った後に、作品が別の所で変わった。"""


def digest(data):
    return None if data is None else hashlib.sha256(data).hexdigest()


def _read(path):
    try:
        return path.read_bytes()
    except FileNotFoundError:
        return None


def _write(path, data):
    """同じフォルダの一時ファイルへ書き切ってから、名前を替える。None は削除。"""
    if data is None:
        path.unlink(missing_ok=True)
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    fresh = path.with_name(f".{path.name}.{uuid.uuid4().hex[:8]}.new")
    try:
        with open(fresh, "wb") as f:
            f.write(data)
            f.flush()
            os.fsync(f.fileno())
        os.replace(fresh, path)
    finally:
        fresh.unlink(missing_ok=True)


def _json(value):
    return (json.dumps(value, ensure_ascii=False, indent=1, allow_nan=False)+"\n").encode("utf8")


def _project(folder, *, restoring=False):
    folder = Path(folder).resolve()
    folder = folder.parent if folder.is_file() else folder
    if not (folder / "project.json").is_file() and not (restoring and folder.is_dir()):
        raise ValueError(f"project.json がありません: {folder}")
    return folder


def _spelling(name):
    return unicodedata.normalize("NFC", name).casefold()


def _name(folder, name, existing=None):
    """作品の中の設計ファイルだけを許す。"""
    p = PurePosixPath(str(name).replace("\\", "/"))
    if (p.is_absolute() or ":" in str(p) or p.suffix not in DESIGN
            or any(s.startswith(".") or s in GENERATED for s in p.parts)):
        raise ValueError(f"作品の中の設計ファイルを指定してください: {name}")
    if not (folder / p).resolve().is_relative_to(folder):
        raise ValueError(f"作品の外を指しています: {name}")
    if any((folder / q).is_symlink() for q in (p, *p.parents)):
        raise ValueError(f"設計の変更先にはリンクを使えません: {name}")
    if _spelling(str(p)) == "project.json" and str(p) != "project.json":
        raise ValueError("作品の入口は project.json と指定してください")
    # 大文字と小文字だけが違う名前は、OSによって同じファイルにも別のファイルにもなる。
    if existing is None:
        existing = design_files(folder)
    same = [n for n in existing if _spelling(n) == _spelling(str(p))]
    if same and str(p) not in same:
        raise ValueError(f"既存の {same[0]} と、表記だけが違います: {name}")
    return str(p)


def _project_data(data):
    if data is None or not isinstance(json.loads(data), dict):
        raise ValueError("project.json は削除できません。作品の設計を指定してください")


def design_files(folder):
    return sorted(p.relative_to(folder).as_posix() for p in folder.rglob("*") if p.is_file() and p.suffix in DESIGN
                  and not set(p.relative_to(folder).parts[:-1]) & GENERATED and not p.name.startswith("."))


class Store:
    """作品ごとの履歴。index.json に採用の列と今の位置、blobs に中身を置く。"""
    def __init__(self, folder, *, restoring=False):
        self.folder = _project(folder, restoring=restoring)
        self.path = STORE / f"{self.folder.name}-{digest(str(self.folder).casefold().encode('utf8'))[:10]}"
        if not (self.folder / "project.json").is_file() and not self.path.is_dir():
            raise ValueError(f"project.json と履歴がありません: {self.folder}")
        (self.path / "blobs").mkdir(parents=True, exist_ok=True)

    @contextlib.contextmanager
    def lock(self):
        """同じ作品の採用と取り消しを1つずつにする。処理が落ちればOSが外す。"""
        with open(self.path / "lock", "a+b") as f:
            f.seek(0)
            try:
                if sys.platform == "win32":
                    import msvcrt
                    msvcrt.locking(f.fileno(), msvcrt.LK_NBLCK, 1)
                else:
                    import fcntl
                    fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except OSError as e:
                raise Conflict("この作品は、ほかの処理が採用または取り消しの途中です") from e
            try:
                yield self._recover()
            finally:
                if sys.platform == "win32":
                    f.seek(0)
                    msvcrt.locking(f.fileno(), msvcrt.LK_UNLCK, 1)

    def index(self):
        data = _read(self.path / "index.json")
        if data is None:
            return dict(version=1, cursor=0, entries=[])
        out = json.loads(data)
        if not isinstance(out, dict) or type(out.get("version")) is not int or out["version"] != 1:
            raise ValueError(f"対応しない履歴の版です: {self.path / 'index.json'}")
        if (not isinstance(out.get("entries"), list) or type(out.get("cursor")) is not int
                or not 0 <= out["cursor"] <= len(out["entries"])):
            raise ValueError(f"履歴の位置が不正です: {self.path / 'index.json'}")
        if any(not isinstance(entry, dict) or not isinstance(entry.get("before"), dict)
               or not isinstance(entry.get("after"), dict) for entry in out["entries"]):
            raise ValueError(f"履歴の項目が不正です: {self.path / 'index.json'}")
        return out

    def keep(self, data):
        if data is not None and not (self.path / "blobs" / digest(data)).exists():
            _write(self.path / "blobs" / digest(data), data)
        return digest(data)

    def blob(self, key):
        if key is None:
            return None
        if not isinstance(key, str) or len(key) != 64 or any(c not in "0123456789abcdef" for c in key):
            raise ValueError("履歴の保存名が不正です")
        path = self.path / "blobs" / key
        if path.is_symlink() or not path.is_file():
            raise RuntimeError(f"履歴の中身を確認できません: {key[:12]}")
        data = path.read_bytes()
        if digest(data) != key:
            raise RuntimeError(f"履歴の中身が壊れています: {key[:12]}")
        return data

    def current(self, name):
        return _read(self.folder / name)

    def _paths(self, before, after):
        if not isinstance(before, dict) or not before or not isinstance(after, dict) or before.keys() != after.keys():
            raise ValueError("履歴の変更前後でファイルの一覧が一致しません")
        existing = design_files(self.folder)
        seen = set()
        for name in before:
            if not isinstance(name, str) or _name(self.folder, name, existing) != name or _spelling(name) in seen:
                raise ValueError(f"履歴のファイル名が不正です: {name}")
            seen.add(_spelling(name))

    def switch(self, before, after, index):
        """before（{名前: 版}）を確かめてから after へ替え、履歴を進める。どこで止まっても、片方の版にそろう。"""
        self._paths(before, after)
        # 採用先だけでなく、取り消しに必要な版も全て読めてから書き始める。
        for name, key in before.items():
            self.blob(key)
            dest = self.blob(after[name])
            if name == "project.json":
                _project_data(dest)
            if digest(self.current(name)) != key:
                raise Conflict(f"{name} が、記録した版から変わっています")
        journal = self.path / "journal.json"
        _write(journal, _json(dict(before=before, after=after, index=index)))
        try:
            # 旧版で失った入口を戻すときは、ほかの設計をそろえてから最後に戻す。
            for name in sorted(after, key=lambda n: n == "project.json"):
                key = after[name]
                if digest(self.current(name)) != before[name]:
                    raise Conflict(f"{name} が、採用の途中で変わりました")
                _write(self.folder / name, self.blob(key))
            _write(self.path / "index.json", _json(index))
        except BaseException:
            self._recover()
            raise
        journal.unlink()

    def _recover(self):
        """途中で止まった切り替えを片付ける。履歴まで書けていれば完了、書けていなければ元の版へ戻す。"""
        journal = self.path / "journal.json"
        data = _read(journal)
        if data is None:
            return None
        row = json.loads(data)
        if self.index() != row["index"]:
            before, after = row["before"], row["after"]
            self._paths(before, after)
            if "project.json" in before and before["project.json"] is None and self.current("project.json") is not None:
                # 旧版の削除を取り消し、入口まで戻した直後の停止。入口は消さず、履歴だけを確定する。
                if any(digest(self.current(n)) != key for n, key in after.items()):
                    raise Conflict("復元した作品が変わったため履歴を確定できません")
                _write(self.path / "index.json", _json(row["index"]))
                journal.unlink()
                return row
            restore = {}
            for name, key in before.items():
                now = digest(self.current(name))
                # 自分が書いた版だけを戻す。別の人が直した版は残す。
                if now == after[name] and now != key:
                    restore[name] = self.blob(key)
            for name, original in restore.items():
                if digest(self.current(name)) == after[name]:
                    _write(self.folder / name, original)
        journal.unlink()
        return row


def recover(folder):
    """途中で止まった採用があれば戻す。"""
    store = Store(folder, restoring=True)
    with store.lock():
        _project(store.folder)


class Draft:
    """作品の写しの上の、まだ採用していない変更。with で使うと、終わりに写しを消す。"""
    def __init__(self, folder, changes, note="", attempts=3):
        self.store = Store(folder)
        self.folder = self.store.folder
        with self.store.lock():
            self.base = {name: _read(self.folder / name) for name in design_files(self.folder)}
        if not isinstance(changes, dict) or not changes:
            raise ValueError("変更するファイルを1つ以上指定してください")
        if type(attempts) is not int or not 1 <= attempts <= 20:
            raise ValueError("attempts は1〜20の整数です")
        self.note, self.left = str(note), attempts
        self.changes = {}
        self.results = {}
        self.state = "開始"
        # 隣に置くので、作品から外への相対パスがそのまま使える。
        self.path = self.folder.with_name(f".{self.folder.name}.draft-{uuid.uuid4().hex[:8]}")
        # 比較用の元の写し。検査の出力が作品フォルダに残らず、途中で作品が変わっても比べる相手は同じ。
        self.origin = self.path.with_name(self.path.name+"-base")
        try:
            for place in (self.path, self.origin):
                shutil.copytree(self.folder, place, ignore=lambda at, names: [n for n in names if n in GENERATED or n.startswith(".")])
                for name, data in self.base.items():
                    _write(place / name, data)
            self.revise(changes, count=False)
        except BaseException:
            self.close()
            raise

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()

    def close(self):
        for place in (self.path, self.origin):
            shutil.rmtree(place, ignore_errors=True)

    def revise(self, changes, count=True):
        """候補を直す。前の検査の結果は使えなくなる。回数には上限がある。"""
        if count:
            if self.left <= 1:
                raise RuntimeError("直す回数の上限に達しました。元の作品は変えていません")
            self.left -= 1
        rows = {}
        existing = design_files(self.folder) + list(self.changes)
        for name, value in changes.items():
            name = _name(self.folder, name, existing)
            if name in rows:
                raise ValueError(f"変更先が重複しています: {name}")
            existing.append(name)
            data = value if value is None or isinstance(value, bytes) else (value.encode("utf8") if isinstance(value, str) else _json(value))
            if name == "project.json":
                _project_data(data)
            elif data is not None and name.endswith(".json"):
                json.loads(data)
            rows[name] = data
        for name, data in rows.items():
            _write(self.path / name, data)
        self.changes.update(rows)
        self.results = {}
        self.state = "候補"

    def check(self, checks):
        """検査を順に行う。例外と中断も結果に残す。→ {名前: 記録}"""
        if not checks:
            raise ValueError("検査を1つ以上指定してください")
        self.results = {name: dict(result=UNCHECKED) for name in checks}
        self.state = "検査中"
        self._check_copies()
        try:
            for name, fn in checks.items():
                try:
                    row = fn(self.origin, self.path)
                except Exception as e:
                    self.results[name] = dict(result=FAIL, error=f"{type(e).__name__}: {e}")
                    continue
                if not isinstance(row, dict) or type(row.get("ok")) is not bool or type(row.get("checked")) is not bool:
                    self.results[name] = dict(result=UNCHECKED, error="検査が ok と checked を返していません")
                    continue
                self.results[name] = dict(row, result=PASS if row["ok"] and row["checked"] else FAIL if row["checked"] else UNCHECKED)
        except BaseException:
            for row in self.results.values():
                if row["result"] == UNCHECKED:
                    row["result"] = STOPPED
            self.state = STOPPED
            raise
        self._check_copies()
        self.state = self.verdict
        return self.results

    def _check_copies(self):
        # 変更指定のない設計も検査の入力。比較元や候補を途中で編集したら合格を取り消す。
        for folder, versions in ((self.origin, self.base), (self.path, self.base | self.changes)):
            expected = {n for n, data in versions.items() if data is not None}
            if set(design_files(folder)) != expected or any(_read(folder / n) != versions[n] for n in expected):
                self.results = {}
                self.state = UNCHECKED
                raise RuntimeError("検査のための写しが変わっています。候補を作り直してください")

    @property
    def verdict(self):
        kinds = {r["result"] for r in self.results.values()}
        return next((k for k in (STOPPED, FAIL, UNCHECKED) if k in kinds), PASS) if kinds else UNCHECKED

    def adopt(self):
        """合格した候補だけを作品へ移す。→ 履歴の1行"""
        if self.verdict != PASS:
            raise RuntimeError(f"採用できません: {self.verdict}。元の作品は変えていません")
        self._check_copies()
        with self.store.lock():
            # 触るファイルだけでなく、検査が読んだ設計の全部が元のままかを見る。
            now = {name: _read(self.folder / name) for name in design_files(self.folder)}
            moved = sorted(n for n in now.keys() | self.base.keys() if now.get(n) != self.base.get(n))
            if moved:
                raise Conflict("候補を作った後に作品が変わりました: "+", ".join(moved))
            index = self.store.index()
            names = [n for n, d in self.changes.items() if d != self.base.get(n)]
            if not names:
                raise ValueError("作品との違いがありません")
            before = {n: self.store.keep(self.base.get(n)) for n in names}
            after = {n: self.store.keep(self.changes[n]) for n in names}
            entry = dict(id=uuid.uuid4().hex[:12], note=self.note, before=before, after=after, checks=self.results, appearance="未確認")
            entries = index["entries"][:index["cursor"]]+[json.loads(_json(entry))]
            self.store.switch(before, after, dict(version=1, cursor=len(entries), entries=entries))
        self.state = "採用"
        return entry


def command(*args, timeout=600):
    """halo の命令を画面なしで動かし、最後のJSONを返す。"""
    run = subprocess.run([sys.executable, "-m", "halo", *map(str, args)], cwd=ROOT, stdout=subprocess.PIPE,
                         stderr=subprocess.PIPE, encoding="utf8", errors="replace", timeout=timeout)
    at = run.stdout.find("{")
    if at < 0:
        raise RuntimeError((run.stderr.strip().splitlines() or ["出力がありません"])[-1])
    return json.loads(run.stdout[at:])


def design(origin, candidate):
    """設計の書き方の検査。組み立てはしない。"""
    from .. import spec
    from ..cli import load
    load(candidate)
    for kind in ("modifiers", "faces", "parts", "edits"):
        if (candidate / f"{kind}.json").is_file() and kind in spec._DESIGNS:
            spec.read_design(candidate, kind)
    return dict(ok=True, checked=True)


def motion(origin, candidate):
    """全コマの骨・面・接地・重心。元より悪くなった項目があれば不合格。元からある不合格は記録に残す。"""
    with ThreadPoolExecutor(2) as pool:
        before, after = pool.map(lambda p: command("motion-audit", p), (origin, candidate))
    if not (before.get("checked") and after.get("checked")):
        return dict(ok=False, checked=False, error=after.get("error") or before.get("error"))
    ranks = {"合格": 0, "注意": 1, "不合格": 2}
    def summary(r):
        rows = r["source_physics"]
        return dict(result=max((ranks.get(x["result"], 2) for x in rows), default=0),
                    issues=sum(len(x["issues"]) for x in rows), jumps_and_faces=r["before_count"], collapsed=r["collapsed_before"])
    a, b = summary(before), summary(after)
    worse = [k for k in a if b[k] > a[k]]
    return dict(ok=not worse, checked=True, worse=worse, before=a, after=b, issues=[x["issues"] for x in after["source_physics"]])


def model_check(name, *, backend="python"):
    """静止小物の設計1件。保存した全材質・面・頂点・法線と確認図を調べる。"""
    def check(origin, candidate):
        from ..portable import render_models
        model = candidate / _name(candidate, name)
        if model.suffix != ".json":
            raise ValueError("小物の設計JSONを指定してください")
        with tempfile.TemporaryDirectory() as tmp:
            row, = render_models([model], tmp, backend=backend, verify=True)
        return {k: v for k, v in row.items() if k not in ("glb", "png")}
    return check


def _movie(path, *, shade=None):
    from ..cli import load, person
    from ..drawn import Stage
    folder, spec = load(path)
    movie = person(spec)["movie"]
    if not movie or not movie["shots"]:
        return None
    # 画面検査は鼻の印などの遮蔽もそろえる。従来の数値検査はOS依存を増やさない。
    stage = Stage(spec, folder, plan_only=True, shade=sys.platform == "win32" if shade is None else shade)
    return stage, stage.plan(movie["shots"], movie["fps"], tuple(movie["size"]))


def geometry_check(pairs=(), *, expression=True, intervals=False, exposure=False, exposure_times=(),
                   exposure_steps=None):
    """衣装と顔を照合。exposure=True で各コマの交線の露出も比較。
    コマ間は intervals=True で頂点の直線、"rotation" で骨の回転を調べる。
    "rotation" と exposure=True の併用では各コマを8等分し、途中だけ貫通する組の交差時刻も調べる。
    分割数を省略すると、動く遮蔽物の軌道も1/64コマで調べて検査時刻を追加する。
    exposure_steps は固定の分割数（2〜64の2の累乗）。2は従来の中点検査。標本間の露出は保証しない。
    短い遮蔽の変化は exposure_times に0〜1の間の追加時刻を指定する。
    """
    if type(intervals) is not bool and intervals != "rotation":
        raise ValueError('intervals は True、False、"rotation" から指定してください')
    pairs = tuple(tuple(pair) for pair in pairs)
    if not (pairs or expression) or any(len(pair) != 2 for pair in pairs):
        raise ValueError("部品名の組または表情の検査を指定してください")
    if type(exposure) is not bool or (exposure and not pairs):
        raise ValueError("画面の交差検査は exposure=True と部品の組を指定してください")
    if exposure_steps is not None and (not exposure or intervals != "rotation"
                                       or type(exposure_steps) is not int
                                       or exposure_steps not in (2, 4, 8, 16, 32, 64)):
        raise ValueError("露出の分割数には骨の回転と画面の検査、2〜64の2の累乗が必要です")
    exposure_times = tuple(exposure_times)
    if exposure_times and (not exposure or intervals != "rotation"
                           or any(type(t) not in (int,float) or not 0<t<1 for t in exposure_times)):
        raise ValueError("露出の追加時刻には骨の回転と画面の検査、0より大きく1未満の値が必要です")
    if intervals and (not pairs or any(a == b for a, b in pairs)):
        raise ValueError("コマ間の検査には異なる部品の組が必要です")

    def check(origin, candidate):
        from .geometry_review import compare
        options = {"shade": True} if exposure else {}
        return compare(_movie(origin, **options), _movie(candidate, **options), pairs, expression,
                       intervals=intervals, exposure=exposure, exposure_times=exposure_times,
                       exposure_steps=exposure_steps)
    return check


def expression_check(keys, frames, *, min_pixels, motion_px=1.):
    """指定した各キーとコマで、候補の顔表面が画面上で動いた画素数を検査する。
    min_pixels は作品側で決める。まばたきなどの意図したコマだけを指定する。
    """
    import math
    if isinstance(keys,str):
        keys = (keys,)
    keys, frames = tuple(keys), tuple(frames)
    if not keys or any(not isinstance(k,str) or not k for k in keys) or len(set(keys))!=len(keys):
        raise ValueError("表情キーを重複なく指定してください")
    if not frames or any(type(f) is not int or f<0 for f in frames) or len(set(frames))!=len(frames):
        raise ValueError("0始まりのコマ番号を重複なく指定してください")
    if (type(min_pixels) is not int or min_pixels<1 or type(motion_px) not in (int,float)
            or not math.isfinite(motion_px) or motion_px<=0):
        raise ValueError("必要な画素数と移動量を正の値で指定してください")

    def check(origin, candidate):
        from .expression_review import compare
        return compare(_movie(origin, shade=True), _movie(candidate, shade=True),
                       keys, frames, motion_px, min_pixels)
    return check


def character_glb(origin, candidate):
    """人物の映像用GLB。全コマの骨・表情の重み・変形後の頂点を制作時の値と比べる。"""
    from ..film import output_match
    movie = _movie(candidate)
    if movie is None:
        return dict(ok=False, checked=False, error="movie.shots が必要です")
    stage, plan = movie
    shade = sys.platform == "win32"
    frames = output_match.Frames(stage, plan)
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "character.glb"
        output_match.write_glb(frames, path)
        report, _ = output_match.compare_glb(frames, path)
    status = report["result"]
    return dict(ok=status == PASS, checked=status in (PASS, FAIL), quality="未確認", shade=shade,
                **{k: report[k] for k in ("frames", "bones", "parts", "vertices", "structure",
                                          "counts", "bad_frames", "max", "events")})


def _move(folder, step):
    store = Store(folder, restoring=step < 0)
    with store.lock() as recovered:
        index = store.index()
        # 前回はファイルを戻し終え、履歴の確定だけで止まった。同じ操作を二度進めない。
        if recovered is not None and recovered["index"] == index:
            done = index["cursor"] if step < 0 else index["cursor"] - 1
            if 0 <= done < len(index["entries"]):
                entry = index["entries"][done]
                old, new = ("after", "before") if step < 0 else ("before", "after")
                if entry[old] == recovered["before"] and entry[new] == recovered["after"]:
                    return entry
        at = index["cursor"]+(step if step < 0 else 0)
        if not 0 <= at < len(index["entries"]):
            raise ValueError("取り消せる採用がありません" if step < 0 else "やり直せる採用がありません")
        row = index["entries"][at]
        before, after = (row["after"], row["before"]) if step < 0 else (row["before"], row["after"])
        if not (store.folder / "project.json").is_file() and (
                "project.json" not in before or before["project.json"] is not None):
            raise Conflict("project.json の削除が履歴にありません。ほかの設計は変更していません")
        store.switch(before, after, dict(index, cursor=index["cursor"]+step))
        return row


def undo(folder):
    """最後の採用を取り消す。採用後に別の所で直されていれば Conflict。"""
    return _move(folder, -1)


def redo(folder):
    return _move(folder, 1)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("project", type=Path)
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--undo", action="store_true")
    mode.add_argument("--redo", action="store_true")
    args = p.parse_args()
    try:
        report = dict(ok=True)
        if args.undo or args.redo:
            report["moved"] = (undo if args.undo else redo)(args.project)["id"]
        else:
            recover(args.project)
        index = Store(args.project).index()
        report.update(cursor=index["cursor"], entries=[dict(id=e["id"], note=e["note"], files=sorted(e["after"]), active=i < index["cursor"])
                                                       for i, e in enumerate(index["entries"])])
    except (Conflict, ValueError, RuntimeError, OSError) as e:
        report = dict(ok=False, error=str(e))
    print(json.dumps(report, ensure_ascii=False, indent=1))
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf8")
    raise SystemExit(main())
