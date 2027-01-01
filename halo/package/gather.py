# Copyright (c) 2026 Lida
"""作品・素材・コードから、アプリに要る物を集める（GB01）"""
import ast
import hashlib
import json
import os
from pathlib import Path
import plistlib
import re
import shutil
import stat
import tempfile
import unicodedata
import zipfile
import zlib
from xml.parsers.expat import ExpatError

from ..core.geom import ROOT
from ..file_move import move_new

ASIDE = {"design", "renders", "review", "check", "export", "notes", "motion"}       # 制作の途中の物。JSONに名前があっても入れない
# 制作の道具。遊ぶ時には呼ばれない（関数の中で import している所をたどると混ざる）
TOOLS = set("""cli doctor release release_audit notes notes_auto notes_window production motion_studio vision cad kit ai geo hand part likeness measure orbit sheet
contour maps prompts recipe relief retopo retopo_auto retopo_branch layout_window land_panel land_tools spin watch export scene_glb drawn performance performance_review
acting_pair diagnostic edit_compare flicker inspect_maps line_compare portable rs_glb proportion slope integration arch sew battle daily dance acting creature""".split())
BINARIES = ("bin/halo_core.dll", "bin/halo_audio_mix.dll", "bin/halo_audio_mix.NOTICE.txt", "bin/halo_hearing.dll", "bin/halo_rubble.dll", "bin/halo_pierce.dll", "bin/halo_scan.dll")


class BuildError(ValueError): pass


def read(path):
    return json.loads(Path(path).read_text("utf-8-sig"))


def _record(data):
    """配布判定や入口の重複を、後の値だけで判定しない。"""
    def unique(pairs):
        values = dict(pairs)
        if len(values) != len(pairs):
            raise ValueError("アプリの記録に重複した項目があります")
        return values

    return json.loads(data.decode("utf-8-sig"), object_pairs_hook=unique)


def _scene_digest(path):
    try:
        if not path.is_file():
            raise BuildError(f"場面のファイルがありません（{path}）")
        with path.open("rb") as src:
            return hashlib.file_digest(src, "sha256").digest()
    except OSError as e:
        raise BuildError(f"場面の内容を確認できません（{path}）") from e


def _snapshot(path, directory):
    """巨大なアプリ全体は読み込まず、追加・移動・編集をファイル情報で調べる。"""
    try:
        root = path.lstat()
    except FileNotFoundError:
        return None
    found = {}

    def visit(p, info):
        folder = stat.S_ISDIR(info.st_mode)
        if (getattr(info, "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT
                or not folder and (not stat.S_ISREG(info.st_mode) or info.st_nlink != 1)
                or p == path and folder != directory):
            raise BuildError(f"出力先がリンクまたは想定外のファイルです（{p}）")
        # 改名で変わるのは、移した物自身の ctime。中身の ctime は比較できる。
        found[p.relative_to(path)] = (info.st_dev, info.st_ino, info.st_mode, info.st_size,
                                      info.st_mtime_ns, info.st_ctime_ns if p != path else None)
        if folder:
            with os.scandir(p) as children:
                for child in children:
                    # Windows の DirEntry.stat では st_nlink と st_ino が常に0。
                    visit(p / child.name, os.lstat(child) if os.name == "nt" else child.stat(follow_symlinks=False))
    visit(path, root)
    return found


def _move_new(src, dest):
    """別の保存で埋まった名前は使わない。ZIPはPOSIXのrenameによる上書きも避ける。"""
    if os.path.lexists(dest):
        raise BuildError(f"ビルド中に出力先が作成されました（{dest}）")
    if os.name != "nt" and src.is_file():
        dest.hardlink_to(src)
        src.unlink()
    else:
        move_new(src, dest)


class BuildOutputs:
    """アプリとZIPは両方作り終えてから公開し、追記された物を含む前の版を残す。"""
    def __init__(self, final, title, target, version, pack, inputs, icon=None):
        self.final = final
        self.title, self.target, self.version = title, target, version
        scenes = places(inputs)[0]
        suffix = "" if target == "win32-amd64" else f"-{target}"
        self.archive = final.with_name(f"{final.name}{suffix}-{version}.zip") if pack else None
        self.before = {final: _snapshot(final, True)}
        if self.archive:
            self.before[self.archive] = _snapshot(self.archive, False)
        if icon:
            inputs = [*inputs, Path(icon)]
        for p in inputs:
            p = p.resolve()
            # macOSでは英字の大小や濁点の書き方が違っても、同じフォルダを指すことがある。
            inside = p.is_relative_to(final) or (self.before[final] is not None
                      and any(parent.samefile(final) for parent in p.parents))
            if inside or p == self.archive or (self.before.get(self.archive) is not None and p.samefile(self.archive)):
                raise BuildError(f"作品の入力が出力先に含まれています（{p}）")

        # safe() で記号を置き換えると、別の題名でも同じ名前になる。
        self.data = Path(f"{final.name}.app/Contents/Resources/data" if target == "darwin-arm64" else "data")
        if self.before[final] is not None and not self._matches_app(final):
            raise BuildError(f"同じ名前の別のフォルダがあります（{final}）。--out か --title を変えてください")
        if self.archive and self.before[self.archive] is not None and not self._matches_zip(self.archive):
            raise BuildError(f"同じ名前の別のZIPがあります（{self.archive}）。保存先を変えてください")
        # 場面ごとの計算を始める前の作品を基準にする。アイコンは含めない。
        self.sources = {rel.as_posix(): (src, _scene_digest(src)) for src, rel in scenes.items()}

    def _belongs(self, meta, game):
        return (isinstance(meta, dict) and isinstance(game, dict)
                and meta.get("title") == game.get("title") == self.title
                and meta.get("target", "win32-amd64") == game.get("target", "win32-amd64") == self.target
                and isinstance(meta.get("version"), str) and meta["version"] == game.get("version")
                and re.fullmatch(r"\d{1,5}(\.\d{1,5}){0,2}", meta["version"])
                and isinstance(meta.get("engine"), str) and meta["engine"] == game.get("engine")
                and isinstance(meta.get("assets"), dict) and isinstance(meta.get("share"), bool)
                and isinstance(game.get("project"), str) and isinstance(game.get("baked"), dict)
                and game["project"] in game["baked"])

    def _matches_app(self, path, *, share=None):
        try:
            meta = _record((path / self.data / "build.json").read_bytes())
            game = _record((path / self.data / "app/game.json").read_bytes())
            if not self._belongs(meta, game) or (share is not None and meta["version"] != self.version):
                return False
        except (OSError, ValueError, RecursionError):
            return False
        if share is not None:
            # 禁止素材の一覧が欠けた場合も、空の一覧と区別して止める。
            denied = meta["assets"].get("deny")
            if (share.get("ok") is not meta["share"]
                    or not isinstance(denied, list) or share.get("blocked") != denied
                    or meta["share"] != (not denied)):
                raise BuildError("アプリの配布判定と素材の記録が一致しません")
            self._check_inputs(path, game)
        return True

    def _entrypoints(self, part):
        """起動コードと実行権限が必要な入口。展開前のZIPにも同じ条件を使う。"""
        name = self.final.name
        if self.target == "linux-amd64":
            return "start.py", (part / f"{name}.sh",)
        if self.target == "darwin-arm64":
            folder = part / f"{name}.app/Contents/MacOS"
            if (part / self.data / "app/start.py").is_file():
                return "start.py", (folder / name, part / f"{name}.command")
            return "start.pyc", (folder / "launcher",)
        return "start.pyc", ()

    def _check_inputs(self, part, game):
        """新しい版は、起動と各場面の再生に要る実物も退避前に確かめる。"""
        def require(p, *, empty=False):
            if not p.is_file() or (not empty and p.stat().st_size == 0):
                raise BuildError(f"アプリに必要なファイルがないか、空です（{p}）")

        name = self.final.name
        app = part / self.data / "app"
        start, launchers = self._entrypoints(part)
        if self.target == "darwin-arm64":
            contents = part / f"{name}.app/Contents"
            try:
                info = plistlib.loads((contents / "Info.plist").read_bytes())
            except (OSError, ValueError, plistlib.InvalidFileException, ExpatError) as e:
                raise BuildError(f"起動用のInfo.plistを読めません（{contents}）") from e
            if not isinstance(info, dict) or info.get("CFBundleExecutable") != launchers[0].name:
                raise BuildError(f"起動ファイルとInfo.plistが一致しません（{contents}）")
        elif self.target == "win32-amd64":
            require(part / f"{name}.exe")
        for launcher in launchers:
            require(launcher)
            if os.name != "nt" and not launcher.stat().st_mode & stat.S_IXUSR:
                raise BuildError(f"起動ファイルに実行権限がありません（{launcher}）")
        require(app / start)
        # 記録だけから探すと、門の行き先が一覧ごと消えた場合に気づけない。
        expected = {scene: f"baked/{i}" for i, scene in enumerate(self.sources)}
        if not expected or game["baked"] != expected or game["project"] != next(iter(expected)):
            raise BuildError("アプリの入口か場面の一覧が元の作品と一致しません")
        for scene, folder in expected.items():
            require(app / scene)
            _, digest = self.sources[scene]
            if _scene_digest(app / scene) != digest:
                raise BuildError(f"アプリの場面がビルド開始時と一致しません（{scene}）。保存後に作り直してください")
            for asset in ("clips.pkl", "figure.bin", "bank.bin", "sway.bin"):
                # 揺れを使わない場面では空の sway.bin が正しい。
                require(app / folder / asset, empty=asset == "sway.bin")

    def _matches_zip(self, path, part=None, files=None):
        """旧ZIPは作品の記録、新規ZIPは今回作ったアプリの中身まで照合する。"""
        try:
            with zipfile.ZipFile(path) as z:
                if part is not None:
                    _, launchers = self._entrypoints(part)
                    launch_names = {unicodedata.normalize("NFC", str(p)) for p in launchers}
                    expected = {f"{self.final.name}/{rel.as_posix()}": (part / rel, size)
                                for rel, (_, _, mode, size, _, _) in files.items() if stat.S_ISREG(mode)}
                    if len(expected) != len(z.infolist()):
                        return False
                    for item in z.infolist():
                        source, size = expected.pop(item.filename, (None, None))
                        if size != item.file_size:
                            return False
                        mode = item.external_attr >> 16
                        if stat.S_IFMT(mode) not in (0, stat.S_IFREG):
                            return False
                        if (unicodedata.normalize("NFC", str(source)) in launch_names
                                and (item.create_system != 3 or stat.S_IMODE(mode) != 0o755)):
                            return False
                        # 同じサイズの旧版もあり得る。分割して比較し、読み切ってCRCも検査する。
                        with source.open("rb") as src, z.open(item) as archived:
                            while block := src.read(256 * 1024):
                                if archived.read(len(block)) != block:
                                    return False
                            if archived.read(1):
                                return False
                # macOSでフォルダ名が濁点の分離した表記になっても、同じ記録を見つける。
                prefix = unicodedata.normalize("NFC", (Path(self.final.name) / self.data).as_posix())
                records = {f"{prefix}/build.json": None, f"{prefix}/app/game.json": None}
                for item in z.infolist():
                    name = unicodedata.normalize("NFC", item.filename)
                    if name in records:
                        if records[name] is not None:
                            return False
                        records[name] = item
                if None in records.values():
                    return False
                meta, game = (_record(z.read(item)) for item in records.values())
                return self._belongs(meta, game) and meta["version"] == self.version
        except (OSError, KeyError, ValueError, RuntimeError, EOFError, zlib.error, zipfile.BadZipFile):
            return False

    def cleanup_part(self, part, owner):
        # 公開後に同じ一時名が再利用された場合や、検査中に別保存が入った場合は残す。
        try:
            if not os.path.samestat(owner, part.lstat()):
                return
            if hasattr(self, "_staged") and (
                    self._staged is None or _snapshot(part, True) != self._staged):
                return
        except (OSError, BuildError):
            return
        shutil.rmtree(part, ignore_errors=True)

    def publish(self, part, result, write_zip):
        self._staged = None
        self._staged = _snapshot(part, True)
        ready = {self.final: self._staged}
        if not isinstance(result.get("share"), dict):
            raise BuildError("アプリの配布判定がありません")
        if ready[self.final] is None or not self._matches_app(part, share=result["share"]):
            raise BuildError(f"作成したアプリの記録が読めないか、作品・版が一致しません（{part}）")
        folder = Path(tempfile.mkdtemp(dir=self.final.parent, prefix=".halo_zip_"))
        staged = folder / self.archive.name if self.archive and result["share"]["ok"] else None

        def cleanup():
            # 追加された物や、検査後に保存し直されたZIPを巻き込まない。
            try:
                if staged and ready.get(self.archive) and _snapshot(staged, False) == ready[self.archive]:
                    staged.unlink()
                folder.rmdir()
            except (OSError, BuildError):
                return f"ZIPの作業先にファイルが残っています。確認してください（{folder}）"

        try:
            pending = {self.final: part}
            if staged:
                try:
                    write_zip(staged)
                except FileExistsError:
                    raise  # 排他的な作成の直前に、別の保存が先に入った。
                except OSError:
                    ready[self.archive] = _snapshot(staged, False)
                    raise
                ready[self.archive] = _snapshot(staged, False)
                if ready[self.archive] is None or not self._matches_zip(staged, part, ready[self.final]):
                    raise BuildError(f"作成したZIPが壊れているか、アプリの内容と合いません（{staged}）")
                # 対応しない外付けドライブ等では、旧版を動かす前に止める。
                if os.name != "nt":
                    probe = folder / "link-check"
                    try:
                        probe.hardlink_to(staged)
                        probe.unlink()
                    except OSError as error:
                        raise BuildError("ZIPを安全に置けません。ハードリンクに対応した保存先を指定してください") from error
                if _snapshot(part, True) != ready[self.final]:
                    raise BuildError(f"ZIPの作成中にアプリが変更されました（{part}）")
                if _snapshot(staged, False) != ready[self.archive]:
                    raise BuildError(f"検査中にZIPが変更されました（{staged}）")
                result.update(zip=str(self.archive), zip_mb=round(staged.stat().st_size / 1e6, 1))
                pending[self.archive] = staged
            elif self.archive:
                result["notes"].append("配れない素材を含むので、ZIPは作っていません")
            # ZIPの作成中に保存した変更も含め、旧版の退避前に確認する。
            for src, digest in self.sources.values():
                if _scene_digest(src) != digest:
                    raise BuildError(f"ビルド中に場面が変更されました（{src}）。保存後に作り直してください")
            self._install(pending, ready, result)
            self._staged = None
        except BaseException as error:
            if note := cleanup():
                raise BuildError(f"{error}。{note}") from error
            raise
        if note := cleanup():
            result["notes"].append(note)

    def _install(self, pending, ready, result):
        def unchanged(dest):
            if _snapshot(dest, dest == self.final) != self.before[dest]:
                raise BuildError(f"ビルド中に出力先が変更されました（{dest}）")

        if self.archive in pending:
            unchanged(self.archive)
        backup = None
        moved, installed = {}, set()
        try:
            for dest, src in pending.items():
                unchanged(dest)
                if self.before[dest] is not None:
                    if backup is None:
                        backup = Path(tempfile.mkdtemp(prefix="前の版-", dir=self.final.parent))
                    old = backup / dest.name
                    move_new(dest, old)
                    moved[dest] = old
                    if _snapshot(old, dest == self.final) != self.before[dest]:
                        raise BuildError(f"退避中に出力先が変更されました（{dest}）")
                if dest == self.archive and _snapshot(src, False) != ready[dest]:
                    raise BuildError(f"公開前にZIPが変更されました（{src}）")
                _move_new(src, dest)
                installed.add(dest)
            for dest in installed:
                if _snapshot(dest, dest == self.final) != ready[dest]:
                    raise BuildError(f"公開中に出力先が変更されました（{dest}）")
        except BaseException as error:
            failed = []
            for dest, src in reversed(pending.items()):
                try:
                    if dest in installed:
                        if _snapshot(dest, dest == self.final) != ready[dest]:
                            raise BuildError(f"公開中に出力先が変更されました（{dest}）")
                        _move_new(dest, src)
                    if dest in moved:
                        _move_new(moved[dest], dest)
                except (OSError, BuildError):
                    failed.append(str(dest))
            if backup is not None:
                try:
                    backup.rmdir()
                except OSError:
                    raise BuildError(f"出力を戻せません。前の版を保管しました（{backup}）") from error
            if failed:
                raise BuildError(f"出力を戻せません（{'、'.join(failed)}）") from error
            raise
        if backup is not None:
            result["previous"] = str(backup)
            result["notes"].append(f"前の版を保管しました（{backup}）")


def stages(first):
    """始めの場面から、門（portals）でたどれる場面を全部 → [project.json の場所]"""
    from ..game import _check_portals
    todo, out = [Path(first).resolve()], []
    while todo:
        p = todo.pop(0)
        if p in out:
            continue
        out.append(p)
        for q in _check_portals((read(p).get("game") or {}).get("portals") or []):
            to = Path(q["target"])
            if to.is_absolute():
                raise BuildError(f"{p.parent.name}: 門の行き先が絶対パスです（{to}）。作品どうしの相対パスで書いてください")
            hit = next((c for c in (p.parent / to, p.parent / to / "project.json") if c.is_file()), None)
            if hit is None:
                raise BuildError(f"{p.parent.name}: 門の行き先がありません（{to}）")
            todo.append(hit.resolve())
    return out


def places(paths):
    """場面 → アプリの中の相対パス。エンジンの中の作品は同じ場所に、外の作品は projects の下に置く → (表, 外の作品の親フォルダか None)"""
    if all(p.is_relative_to(ROOT) for p in paths):
        return {p: p.relative_to(ROOT) for p in paths}, None
    if any(p.is_relative_to(ROOT) for p in paths):
        raise BuildError("エンジンの中の作品と外の作品が混ざっています。同じ親フォルダに並べてください")
    top = Path(os.path.commonpath([str(p.parent.parent) for p in paths]))
    return {p: Path("projects") / p.relative_to(top) for p in paths}, top


def spot(p, top):
    """元のファイル → アプリの中の相対パス。入れられない場所なら None"""
    if p.is_relative_to(ROOT):
        return p.relative_to(ROOT)
    if top and p.is_relative_to(top):
        return Path("projects") / p.relative_to(top)
    return None


def _strings(x):
    if isinstance(x, dict):
        for v in x.values():
            yield from _strings(v)
    elif isinstance(x, list):
        for v in x:
            yield from _strings(v)
    elif isinstance(x, str):
        yield x


def refs(path, folder, root):
    """JSONの中の文字のうち、実際にあるファイルを指す物"""
    try:
        q = read(path)
    except (OSError, ValueError):
        return
    for s in set(_strings(q)):
        if not 3 < len(s) < 240 or "\n" in s or "." not in s[-6:] or any(c in s for c in '<>|"?*'):
            continue
        for base in dict.fromkeys((Path(path).parent, Path(folder), Path(root))):
            p = Path(os.path.normpath(base / s))
            if p.is_file():
                yield p
                break


def closure(folder, root, seeds):
    """seeds から、JSONの参照を順にたどる"""
    out, todo = set(), [Path(p) for p in seeds]
    while todo:
        p = todo.pop()
        if p in out:
            continue
        out.add(p)
        if p.suffix.lower() == ".json":
            todo += refs(p, folder, root)
    return out


def rights():
    from .. import release_audit as audit
    manifest = audit.load_manifest()
    match = audit._build_matchers(manifest)
    def of(rel):
        rel = rel.replace("\\", "/")
        if rel.startswith("projects/"):
            return "own"                                # 作った人の作品
        if rel.startswith("assets/motions/") and rel.endswith(".json") and not rel.endswith("index.json") and (ROOT / rel).is_file() and audit._inspect_motion_json(ROOT / rel):
            return "deny"
        return audit.classify_path(rel, manifest, _matchers=match)[0]
    return of


def base_for(raw):
    """素体を書いていない作品が、配れない素体を拾う時に、代わりに使う標準の素体の名前。要らなければ None"""
    from .. import spec
    c = raw.get("character")
    if not isinstance(c, dict) or c.get("base") or "from" in c:
        return None
    return "lida_face" if rights()(f"assets/base/{spec.default_base()}/base.json") == "deny" else None


def modules(seeds):
    """seeds（動かした時に実際に使ったモジュール）から、halo の中の import を関数の中の物も含めてたどる。制作の道具へは入らない
    → ({モジュール名: ファイル}, ほかの部品の名前)"""
    found, other, todo, sure = {}, set(), list(seeds), set(seeds)
    names = {}
    def file(name):
        # Windows は大文字と小文字を区別しないので、クラス名の Head が head.py に当たる。一覧と照らす
        p = ROOT.joinpath(*name.split("."))
        if p.parent not in names:
            names[p.parent] = set(os.listdir(p.parent)) if p.parent.is_dir() else set()
        if p.name in names[p.parent] and (p / "__init__.py").is_file():
            return p / "__init__.py"
        return p.with_name(p.name + ".py") if p.name + ".py" in names[p.parent] else None
    while todo:
        name = todo.pop()
        if name in found or name not in sure and name.split(".")[1:2] and name.split(".")[1] in TOOLS:
            continue
        p = file(name)
        if p is None:
            continue
        found[name] = p
        if "." in name:
            todo.append(name.rpartition(".")[0])
        package = name if p.name == "__init__.py" else name.rpartition(".")[0]
        for n in ast.walk(ast.parse(p.read_text("utf8"))):
            if isinstance(n, ast.Import):
                for a in n.names:
                    (todo.append(a.name) if a.name.split(".")[0] == "halo" else other.add(a.name.split(".")[0]))
            elif isinstance(n, ast.ImportFrom):
                if n.level:
                    up = package.split(".")[:len(package.split(".")) - n.level + 1]
                    start = ".".join([*up, *(n.module or "").split(".")]).rstrip(".")
                elif (n.module or "").split(".")[0] == "halo":
                    start = n.module
                else:
                    other.add((n.module or "").split(".")[0])
                    continue
                todo.append(start)
                todo += [f"{start}.{a.name}" for a in n.names if a.name != "*"]
    return found, other
