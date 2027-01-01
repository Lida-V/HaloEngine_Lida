# Copyright (c) 2026 Lida
"""GB02 Linux（linux-amd64）・macOS（darwin-arm64）向けパッケージビルド。

- Windows ホスト: 既存 ``make._rehearse()``（ベイク4点・trace.json）を再利用してクロスビルド可能。
- Linux / macOS ホスト: Win32 IAT フックを使わない POSIX リハーサル（``sys.addaudithook`` + ``HALO_RENDER=sdl``）。
- Python クロスバージョン互換のため ``data/app/`` には ``.py`` ソースを配置（``.pyc`` 非同梱）。
- macOS（Apple Silicon）の上で macOS 用を作るときは、Python なども入れた単体アプリにして、動かして確かめる（``mac.py``）。
- ZIP 作成時は起動スクリプトへ POSIX 実行権限 ``0o755`` を付与する。
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import pickle
import plistlib
import re
import shutil
import stat
import subprocess
import sys
import tempfile
import time
import unicodedata
import zipfile
import zlib

from .. import play_act
from ..core.geom import ROOT
from . import gather, mac, shell
from .gather import BuildError
from .player import safe

FRAMES = 150
BAKED = ("clips.pkl", "figure.bin", "sway.bin", "bank.bin")
POSIX_TARGETS = ("linux-amd64", "darwin-arm64")

_SKIP_SUFFIXES_COMMON = {
    ".py", ".pyc", ".pyo", ".pyd", ".dll", ".exe", ".cso", ".hlsl",
    ".h", ".hpp", ".c", ".cc", ".cpp", ".inl", ".rs", ".lib", ".exp", ".obj",
    ".so", ".dylib",
}
_SKIP_ROOT_DIRS = {"engine", "docs", "tests", "work", ".git", "bin"}
_EXCLUDED_PKG_MODS = {"make", "rehearse", "cross", "shell", "gather", "build", "mac"}

README_LINUX = """{title}　{version}（linux-amd64）

「{launcher}」を実行すると始まります。フォルダごと移せます。
動作要件：Linux x86_64、Python 3.12+、numpy / scipy / pillow、libpulse0（音声利用時）、Vulkan 対応ドライバ。
起動は HALO_RENDER=sdl を自動設定し、同梱の libSDL3.so.0 を優先利用します。

操作　　W A S D／矢印：移動　Shift：走る　Space：跳ぶ　左ドラッグ：見回す　ホイール：近づく
　　　　E：調べる・会話を進める　Enter：やり直す　1〜6・0：表情　M：音を消す　Esc：終わる
画面　　F5：画質　F6：垂直同期　F7：fps上限　F8：設定を保存　F9：元に戻す　F11：全画面
{save}
設定・保存・記録の置き場：${{XDG_DATA_HOME:-~/.local/share}}/{home}
使っている部品の許諾表示は、data/licenses にあります。
{local}"""

README_MACOS = """{title}　{version}（darwin-arm64・仮実装）

【注意】macOS 向けビルドは仮実装であり、macOS実機未検証です。
「{launcher}」または「{app_name}」を開くと始まります。フォルダごと移せます。
動作要件：Apple Silicon（arm64）、Python 3.12+、numpy / scipy / pillow、brew install sdl3 molten-vk。

操作　　W A S D／矢印：移動　Shift：走る　Space：跳ぶ　左ドラッグ：見回す　ホイール：近づく
　　　　E：調べる・会話を進める　Enter：やり直す　1〜6・0：表情　M：音を消す　Esc：終わる
画面　　F5：画質　F6：垂直同期　F7：fps上限　F8：設定を保存　F9：元に戻す　F11：全画面
{save}
設定・保存・記録の置き場：~/Library/Application Support/{home}
使っている部品の許諾表示は、{app_name}/Contents/Resources/data/licenses にあります。
{local}"""

README_MACOS_FULL = """{title}　{version}

「{app_name}」をダブルクリックすると始まります。好きな場所へ移せます。
動く環境：Apple シリコンの Mac、macOS {least} 以降。ほかに入れる物はありません。

操作　　W A S D／矢印：移動　Shift：走る　Space：跳ぶ　左ドラッグ：見回す　ホイール：近づく
　　　　E：調べる・会話を進める　Enter：やり直す　1〜6・0：表情　M：音を消す　Esc：終わる
画面　　F5：画質　F6：垂直同期　F7：fps上限　F8：設定を保存　F9：元に戻す　F11：全画面
　　　　（F5 などが効かないときは、fn キーを押しながら押すか、⌘1〜⌘0 で F1〜F10 の代わりにしてください。全画面は緑のボタンか ⌃⌘F）
{save}
Appleの公証を受けていないため、受け取ったMacで初めて開くと止められます。
作った人を信頼できるときだけ、「システム設定」の「プライバシーとセキュリティ」で「このまま開く」を選んでください。
設定・保存・記録の置き場：~/Library/Application Support/{home}
使っている部品の許諾表示は、{app_name}/Contents/Resources/data/licenses にあります。
{local}"""

START_PY = """# Copyright (c) 2026 Lida
import sys
from pathlib import Path

APP = Path(__file__).resolve().parent
if str(APP) not in sys.path:
    sys.path.insert(0, str(APP))

from halo.package.player import main

raise SystemExit(main())
"""


def _stamp(path):
    try:
        s = os.stat(path)
        return [s.st_mtime_ns, s.st_size]
    except OSError:
        return None


def _designs(folder: Path) -> list[str]:
    return sorted(
        p.relative_to(folder).as_posix()
        for d in (folder, folder / "models")
        if d.is_dir()
        for p in d.glob("*.json")
    )


def _size(folder: Path) -> int:
    return sum(p.stat().st_size for p in folder.rglob("*") if p.is_file())


def _native_spec(target: str) -> tuple[list[tuple[Path, str]], set[str], list[str]]:
    """ターゲットOS別のネイティブ配置元・必須ファイル・禁止拡張子を返す。"""
    if target == "linux-amd64":
        dirs = [
            (ROOT / "bin/calc/linux-amd64", "bin/calc/linux-amd64"),
            (ROOT / "bin/gpu/linux-amd64", "bin/gpu/linux-amd64"),
            (ROOT / "bin/native/linux-amd64", "bin/native/linux-amd64"),
            (ROOT / "bin/sdl/linux-amd64", "bin/sdl/linux-amd64"),
        ]
        files = [
            "bin/gpu/shaders.bin",
            "bin/gpu/shaders.bin.json",
            "bin/gpu/NOTICE.txt",
        ]
        required = [
            "bin/calc/linux-amd64/libhalo_calc.so",
            "bin/gpu/linux-amd64/libhalo_gpu.so",
            "bin/gpu/shaders.bin",
            "bin/gpu/shaders.bin.json",
            "bin/gpu/NOTICE.txt",
            "bin/native/linux-amd64/libhalo_audio_mix.so",
            "bin/native/linux-amd64/libhalo_contact.so",
            "bin/native/linux-amd64/libhalo_pierce.so",
            "bin/native/linux-amd64/libhalo_rubble.so",
            "bin/native/linux-amd64/libhalo_scan.so",
            "bin/native/linux-amd64/libhalo_sound.so",
            "bin/sdl/linux-amd64/libSDL3.so.0",
        ]
        forbidden_ext = {".dll", ".exe", ".dylib", ".hlsl"}
    elif target == "darwin-arm64":
        dirs = [
            (ROOT / "bin/calc/darwin-arm64", "bin/calc/darwin-arm64"),
            (ROOT / "bin/gpu/darwin-arm64", "bin/gpu/darwin-arm64"),
            (ROOT / "bin/native/darwin-arm64", "bin/native/darwin-arm64"),
        ]
        files = [
            "bin/gpu/shaders.bin",
            "bin/gpu/shaders.bin.json",
            "bin/gpu/NOTICE.txt",
        ]
        required = [
            "bin/calc/darwin-arm64/libhalo_calc.dylib",
            "bin/gpu/darwin-arm64/libhalo_gpu.dylib",
            "bin/gpu/shaders.bin",
            "bin/gpu/shaders.bin.json",
            "bin/gpu/NOTICE.txt",
            "bin/native/darwin-arm64/libhalo_audio_mix.dylib",
            "bin/native/darwin-arm64/libhalo_contact.dylib",
            "bin/native/darwin-arm64/libhalo_pierce.dylib",
            "bin/native/darwin-arm64/libhalo_rubble.dylib",
            "bin/native/darwin-arm64/libhalo_scan.dylib",
            "bin/native/darwin-arm64/libhalo_sound.dylib",
        ]
        forbidden_ext = {".dll", ".exe", ".so", ".hlsl"}
    else:
        raise BuildError(f"未対応の POSIX ターゲットです：{target}")

    missing = [rel for rel in required if not (ROOT / rel).is_file()]
    if missing:
        raise BuildError(f"{target} 用の必須ネイティブ部品が不足しています：{', '.join(missing)}")

    pairs: list[tuple[Path, str]] = []
    for src_dir, rel_dir in dirs:
        if not src_dir.is_dir():
            raise BuildError(f"{target} 用のネイティブフォルダがありません：{rel_dir}")
        for p in sorted(src_dir.iterdir()):
            if p.is_file() and p.suffix.lower() not in forbidden_ext:
                pairs.append((p, f"{rel_dir}/{p.name}"))
    for rel in files:
        p = ROOT / rel
        if not p.is_file():
            raise BuildError(f"{target} 用の必須ファイルがありません：{rel}")
        pairs.append((p, rel))
    return pairs, forbidden_ext, required


def _rehearse_posix_worker(project: str, out: str, frames: int, base: str | None = None) -> None:
    """POSIX 向けリハーサル本体（Win32 IAT フック不使用、sys.addaudithook + HALO_RENDER=sdl）。"""
    os.environ["HALO_RENDER"] = "sdl"
    opened: set[str] = set()
    figure: set[str] = set()
    dlls: set[str] = set()
    making = [False]

    def _note(path: str) -> None:
        ap = os.path.abspath(path)
        if os.path.isfile(ap):
            (figure if making[0] else opened).add(ap)

    def _audit(event, args) -> None:
        if event == "open" and args and isinstance(args[0], (str, bytes, os.PathLike)):
            mode = args[1] if len(args) > 1 else ""
            flags = args[2] if len(args) > 2 else 0
            if not (isinstance(mode, str) and set(mode) & set("wax+")) and not (
                isinstance(flags, int) and flags & (os.O_WRONLY | os.O_RDWR)
            ):
                _note(os.fsdecode(args[0]))
        elif event == "ctypes.dlopen" and args and args[0]:
            dlls.add(str(args[0]))

    sys.addaudithook(_audit)
    from dataclasses import replace
    from .. import graphics, play, stage
    from .figure import Keep

    if base:
        from .. import spec
        spec.default_base = lambda: base

    class Marked(Keep):
        def load(self, folder):
            making[0] = True

        def save(self, folder, made):
            super().save(folder, made)
            making[0] = False

    stage.KEEP = Marked()
    from ..core.render import Renderer
    ready = Renderer.__init__

    def drawing(self, *a, **k):
        was, making[0] = making[0], False
        try:
            ready(self, *a, **k)
        finally:
            making[0] = was

    Renderer.__init__ = drawing
    seen: dict[str, bytes] = {}

    def script(k, i, g):
        if k == 0:
            seen["clips"] = pickle.dumps(g.clips.state(), 5)
            seen["sway"] = zlib.compress(pickle.dumps(g.hang.baked_state(), 5), 1) if g.hang is not None else b""
            seen["bank"] = zlib.compress(pickle.dumps(g.bank.state(), 5), 1)
        if k % 12 == 0:
            level = graphics.LEVELS[(k // 12) % 3]
            g.display = replace(g.display, quality=level)
        if k == frames - 24:
            g.look["preset"] = "real" if g.look["preset"] == "toon" else "toon"
        if k == frames - 12:
            g.look["preset"] = "toon" if g.look["preset"] == "real" else "real"
        i.down[ord("W")] = k % 60 < 45
        i.down[16] = 60 <= k % 180 < 100
        if k % 50 == 30:
            i.hit[32] = 1
        return k < frames

    r = play.run(project, show=False, script=script)
    out_p = Path(out)
    out_p.mkdir(parents=True, exist_ok=True)
    (out_p / "clips.pkl").write_bytes(seen["clips"])
    (out_p / "sway.bin").write_bytes(seen["sway"])
    (out_p / "bank.bin").write_bytes(seen["bank"])
    (out_p / "figure.bin").write_bytes(stage.KEEP.made[Path(project).resolve().parent])
    (out_p / "trace.json").write_text(
        json.dumps(
            dict(
                opened=sorted(opened),
                figure=sorted(figure - opened),
                dlls=sorted(dlls),
                modules={n: getattr(m, "__file__", None) for n, m in sorted(sys.modules.items())},
                run=r,
            ),
            ensure_ascii=False,
            default=str,
        ),
        "utf8",
    )


def _rehearse_posix(project: Path, base: str | None) -> tuple[dict, Path, bool]:
    key = hashlib.sha256(json.dumps(["posix", str(project).lower(), FRAMES, BAKED, base]).encode()).hexdigest()[:20]
    keep = ROOT / "work/cache/package" / key
    try:
        q = json.loads((keep / "trace.json").read_text("utf8"))
        if (
            all((keep / n).is_file() for n in BAKED)
            and q["designs"] == _designs(project.parent)
            and all(_stamp(p) == v for p, v in q["stamps"].items())
        ):
            return q, keep, True
    except (OSError, ValueError, KeyError):
        pass
    shutil.rmtree(keep, ignore_errors=True)
    keep.mkdir(parents=True)
    designs, began = _designs(project.parent), time.time_ns()
    env = {k: v for k, v in os.environ.items() if k not in ("HALO_DEBUG_SHADER", "HALO_NO_CACHE", "HALO_DISK_CACHE")}
    env["HALO_RENDER"] = "sdl"
    cmd = [sys.executable, "-X", "utf8", "-m", "halo.package.cross", "--rehearse", str(project), str(keep), str(FRAMES)]
    if base:
        cmd.append(base)
    r = subprocess.run(cmd, cwd=ROOT, env=env, capture_output=True, text=True, encoding="utf8", errors="replace")
    if r.returncode or not all((keep / n).is_file() for n in BAKED):
        (keep / "error.log").write_text(r.stdout + r.stderr, "utf8")
        last = [x for x in r.stderr.splitlines() if re.match(r"[\w.]+(Error|Exception|Interrupt|Exit)\b", x)][-1:] or [
            f"番号 {r.returncode} で終わりました"
        ]
        raise BuildError(f"{project.parent.name} を動かせません：{last[0]}（全文 {keep / 'error.log'}）")
    q = json.loads((keep / "trace.json").read_text("utf8"))
    watch = [
        p
        for p in q["opened"] + q["figure"]
        if (Path(p).is_relative_to(ROOT) and not Path(p).is_relative_to(ROOT / "work/cache"))
        or Path(p).is_relative_to(project.parent)
    ]
    q["stamps"], q["designs"] = {p: _stamp(p) for p in watch if _stamp(p)}, designs
    if any(v[0] > began for v in q["stamps"].values() if v):
        for k in list(q["stamps"]):
            if q["stamps"][k] and q["stamps"][k][0] > began:
                q["stamps"][k] = None
                break
    (keep / "trace.json").write_text(json.dumps(q, ensure_ascii=False), "utf8")
    return q, keep, False


def _write_lf(path: Path, text: str, executable: bool = False) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as f:
        f.write(text)
    if executable:
        try:
            os.chmod(path, 0o755)
        except OSError:
            pass


def _copy_py_modules(found: dict[str, Path], app: Path) -> None:
    """Python バージョン差異を避けるため .py ソースを data/app/ へ配置。"""
    pkg_dirs: set[Path] = set()
    for name, src in sorted(found.items()):
        parts = name.split(".")
        if len(parts) >= 3 and parts[1] == "package" and parts[2] in _EXCLUDED_PKG_MODS:
            continue
        if parts[0] != "halo":
            continue
        if src.name == "__init__.py":
            dst = app.joinpath(*parts) / "__init__.py"
            pkg_dirs.add(dst.parent)
        else:
            dst = app.joinpath(*parts[:-1]) / f"{parts[-1]}.py"
            if len(parts) > 1:
                pkg_dirs.add(app.joinpath(*parts[:-1]))
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(src, dst)
    # 途中のパッケージディレクトリに __init__.py が欠けていれば補完
    for d in list(pkg_dirs):
        cur = d
        while cur != app and cur.is_relative_to(app):
            init = cur / "__init__.py"
            if not init.is_file():
                src_init = ROOT / cur.relative_to(app) / "__init__.py"
                if src_init.is_file():
                    shutil.copyfile(src_init, init)
                else:
                    init.write_text("", "utf8")
            cur = cur.parent


def _copy_licenses(lic_dir: Path, native_pairs: list[tuple[Path, str]], app: Path) -> None:
    lic_dir.mkdir(parents=True, exist_ok=True)
    for p in sorted((ROOT / "LICENSES").glob("*.txt")):
        if not p.name.startswith("Apache-2.0-kimodo"):
            shutil.copyfile(p, lic_dir / p.name)
    tp = ROOT / "THIRD_PARTY_LICENSES.txt"
    if tp.is_file():
        shutil.copyfile(tp, lic_dir / tp.name)
    gpu_notice = ROOT / "bin/gpu/NOTICE.txt"
    if gpu_notice.is_file():
        shutil.copyfile(gpu_notice, lic_dir / "gpu-NOTICE.txt")
    for src, rel in native_pairs:
        if src.name.endswith("NOTICE.txt") and rel != "bin/gpu/NOTICE.txt":
            shutil.copyfile(src, lic_dir / src.name)
    if (app / "assets/audio/kemar.zip").is_file() and (ROOT / "assets/audio/README.md").is_file():
        shutil.copyfile(ROOT / "assets/audio/README.md", lic_dir / "KEMAR.md")


def _check_bundle_clean(data_root: Path, forbidden_ext: set[str], target: str, allowed_tools: set[str] | None = None, code: str = ".py") -> None:
    bad: list[str] = []
    allowed = allowed_tools or set()
    root_strs = {str(ROOT), str(ROOT).replace("\\", "/")}
    for p in (data_root / "app").rglob("*"):
        if not p.is_file():
            continue
        ext = p.suffix.lower()
        rel = p.relative_to(data_root / "app").as_posix()
        if ext in forbidden_ext or ext in _SKIP_SUFFIXES_COMMON - {code, ".so", ".dylib"} or "__pycache__" in p.parts:
            bad.append(f"forbidden:{rel}")
        # リポジトリ内部ディレクトリ（engine/docs/tests/work/.git）の誤混入禁止
        if rel.split("/", 1)[0] in {"engine", "docs", "tests", "work", ".git"}:
            bad.append(f"forbidden_dir:{rel}")
        # 制作の道具モジュール混入チェック（リハーサルで実際に実行時importされた sew.* 等は許可）
        parts = rel.split("/")
        if len(parts) >= 2 and parts[0] == "halo":
            stem = parts[1].removesuffix(code)
            if stem in gather.TOOLS:
                mod_name = ".".join(parts[:-1] + [parts[-1].removesuffix(code)])
                if mod_name.endswith(".__init__"):
                    mod_name = mod_name[:-9]
                if mod_name not in allowed:
                    bad.append(f"tool:{rel}")
    for meta in (data_root / "app/game.json", data_root / "build.json"):
        if meta.is_file():
            txt = meta.read_text("utf8")
            if any(rs in txt for rs in root_strs):
                bad.append(f"host_path:{meta.name}")
    if bad:
        raise BuildError(f"{target} パッケージに禁止ファイル/パスが混入しました：{', '.join(bad[:10])}")


def _third_party_dirs() -> list[str]:
    """numpy/scipy/PIL の配置先（ROOT 自体は絶対に含めない）を返す。"""
    root_norm = os.path.normpath(str(ROOT)).rstrip("/\\")
    dirs: list[str] = []
    for mod_name in ("numpy", "scipy", "PIL"):
        try:
            m = __import__(mod_name)
            if getattr(m, "__file__", None):
                p = os.path.normpath(str(Path(m.__file__).resolve().parents[1])).rstrip("/\\")
                if p != root_norm and p not in dirs:
                    dirs.append(p)
        except Exception:
            pass
    return dirs


def _check_posix_linux(bundle_dir: Path, launcher: Path, info: dict) -> list[dict]:
    """Linux ホスト上で linux-amd64 ビルドを隔離起動して検証する。"""
    out = []
    dep_dirs = _third_party_dirs()
    dep_prefixes = tuple(p.rstrip("/\\") + os.sep for p in dep_dirs)
    with tempfile.TemporaryDirectory(prefix="halo_posix_") as td:
        d = Path(td)
        spec_p = d / "spec0.json"
        report_p = d / "report0.json"
        stage = next(iter(info["baked"]))
        spec_p.write_text(
            json.dumps(dict(stage=stage, frames=60, report=str(report_p)), ensure_ascii=False),
            "utf8",
        )
        env = {
            "PATH": os.environ.get("PATH", "/usr/bin:/bin"),
            "HOME": str(d / "home_user"),
            "XDG_DATA_HOME": str(d / "home"),
            "HALO_GAME_HOME": str(d / "home"),
            "HALO_GAME_QUIET": "1",
            "HALO_GAME_TEST": str(spec_p),
            "TMPDIR": str(d),
        }
        if dep_dirs:
            env["PYTHONPATH"] = os.pathsep.join(dep_dirs)
        (d / "home_user").mkdir(parents=True, exist_ok=True)
        t0 = time.perf_counter()
        try:
            r = subprocess.run([str(launcher)], env=env, cwd=d, timeout=360, capture_output=True, text=True)
            code = r.returncode
        except subprocess.TimeoutExpired:
            code = "timeout"
        if not report_p.is_file():
            log = d / "home" / safe(info["title"]) / "log.txt"
            tail = log.read_text("utf8", errors="replace")[-600:] if log.is_file() else "no log"
            raise BuildError(f"Linux ビルドが起動しません（{code}）：{tail}")
        q = json.loads(report_p.read_text("utf8"))
        if q.get("error"):
            raise BuildError(f"Linux ビルドが停止しました：{q['error']}\n{q.get('trace', '')[-800:]}")
        root_prefix = os.path.normpath(str(ROOT)).rstrip("/\\") + os.sep
        bundle_prefix = os.path.normpath(str(bundle_dir.resolve())).rstrip("/\\") + os.sep
        stray_so = [
            p for p in q.get("dlls", [])
            if os.path.normpath(p).startswith(root_prefix)
            and not os.path.normpath(p).startswith(bundle_prefix)
            and not os.path.normpath(p).startswith(dep_prefixes)
        ]
        if stray_so:
            raise BuildError(f"リポジトリ内の共有ライブラリを読み込んでいます：{stray_so[:5]}")
        out.append(
            dict(
                stage=stage,
                ready_s=q.get("ready_s"),
                ready_cpu_s=q.get("ready_cpu_s"),
                frames=q.get("frames"),
                draw_ms=q.get("draw_ms"),
                total_s=round(time.perf_counter() - t0, 1),
            )
        )
    return out


def _write_zip(final: Path, name: str, zip_path: Path, exec_rels: set[str]) -> None:
    """ZIP に POSIX 権限ビット（起動スクリプトは 0o755）を保存して書き出す。"""
    # ディスクから読んだ濁点の表記が題名と異なる場合も、ZIP内の名前は変えずに照合する。
    launchers = {unicodedata.normalize("NFC", rel) for rel in exec_rels}
    seen = set()
    with zipfile.ZipFile(zip_path, "x", zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
        for p in sorted(final.rglob("*")):
            if not p.is_file():
                continue
            rel = p.relative_to(final).as_posix()
            arc = f"{name}/{rel}"
            st = p.stat()
            tm = time.localtime(st.st_mtime)
            zi = zipfile.ZipInfo(arc, date_time=(max(1980, tm.tm_year), tm.tm_mon, tm.tm_mday, tm.tm_hour, tm.tm_min, tm.tm_sec))
            zi.create_system = 3  # Unix
            key = unicodedata.normalize("NFC", rel)
            if key in launchers:
                if key in seen:
                    raise BuildError(f"起動ファイルの名前が重複しています（{rel}）")
                seen.add(key)
            mode = 0o755 if key in launchers else 0o644
            zi.external_attr = (stat.S_IFREG | mode) << 16
            zi.file_size = st.st_size
            zi.compress_type = zipfile.ZIP_DEFLATED
            with p.open("rb") as src, zf.open(zi, "w") as dest:
                shutil.copyfileobj(src, dest, length=256 * 1024)


def build_posix(
    project,
    *,
    target: str,
    title=None,
    icon=None,
    version: str = "1.0.0",
    out=None,
    control: str = "legacy",
    local: bool = False,
    pack: bool = False,
    shots=None,
) -> dict:
    """linux-amd64 または darwin-arm64 向けの配布パッケージを作成する。"""
    if target not in POSIX_TARGETS:
        raise BuildError(f"未対応の POSIX ターゲットです：{target}")
    began, steps = time.perf_counter(), {}

    def done(label: str) -> None:
        steps[label] = round(time.perf_counter() - began - sum(steps.values()), 1)
        print(f"{label}　{steps[label]}秒", file=sys.stderr, flush=True)

    if not re.fullmatch(r"\d{1,5}(\.\d{1,5}){0,2}", version):
        raise BuildError("--version は 1.2.3 の形で書いてください")
    first = Path(project).resolve()
    first = first / "project.json" if first.is_dir() else first
    if not first.is_file():
        raise BuildError(f"作品がありません（{project}）")
    raw = gather.read(first)
    if not raw.get("character"):
        raise BuildError("動かす人物（character）の無い作品です。halo play で遊べる作品を指定してください")

    native_pairs, forbidden_ext, _ = _native_spec(target)
    whole = target == mac.TARGET and mac.here()             # Python なども入れた単体アプリにするか
    if icon and not Path(icon).is_file():
        raise BuildError(f"アイコンの絵がありません（{icon}）")
    title = str(title or (raw.get("game") or {}).get("title") or raw.get("name") or first.parent.name).strip()
    name = safe(title)
    out_dir = Path(out or ROOT / "work/build").resolve()
    final = out_dir / name
    paths = gather.stages(first)
    outputs = gather.BuildOutputs(final, title, target, version, pack, paths, icon)
    out_dir.mkdir(parents=True, exist_ok=True)
    part = Path(tempfile.mkdtemp(prefix=".halo_part_", dir=out_dir))
    owner = part.lstat()
    try:
        if target == "darwin-arm64":
            app_bundle = part / f"{name}.app"
            data_root = app_bundle / "Contents/Resources/data"
        else:
            app_bundle = None
            data_root = part / "data"
        app = data_root / "app"
        app.mkdir(parents=True)

        table, top = gather.places(paths)
        bases = {} if local else {p: gather.base_for(gather.read(p)) for p in paths}
        if not local:
            for p in paths:
                body = (gather.read(p).get("character") or {}).get("base")
                if body and gather.rights()(f"assets/base/{body}/base.json") == "deny":
                    raise BuildError(
                        f"配れない素材を使っています：assets/base/{body}（{p.parent.name}）。"
                        "別の素体に替えるか、自分のPCで試すだけなら --local を付けてください"
                    )
        swapped = [
            f"{p.parent.name}: 素体が書かれていないので、配れる標準の素体（{b}）を使います"
            for p, b in bases.items()
            if b
        ]

        # リハーサル（Windows は既存 _rehearse を再利用、POSIX は addaudithook 版）
        runs = {}
        if sys.platform == "win32":
            from .make import _rehearse as win_rehearse
            for p in paths:
                runs[p] = win_rehearse(p, bases.get(p))
        else:
            for p in paths:
                runs[p] = _rehearse_posix(p, bases.get(p))
        done("試し動かし")

        kinds, wanted, used, source = gather.rights(), {}, set(), set()

        def take(p: Path, needed: bool = True) -> None:
            rel = gather.spot(p, top)
            if rel is None:
                if needed:
                    raise BuildError(f"作品の外のファイルを使っています（{p}）。作品のフォルダへ入れてください")
            elif rel.parts and (rel.parts[0] in _SKIP_ROOT_DIRS or "__pycache__" in rel.parts):
                return
            else:
                wanted[app / rel] = p

        # ホストOS固有のシステムパス・Pythonパッケージ配置先（誤混入除外用）
        import site
        sys_roots = [sys.base_prefix, sys.prefix, tempfile.gettempdir(), os.path.realpath(tempfile.gettempdir())]
        if sys.platform.startswith("linux"):
            sys_roots.extend(("/proc", "/sys"))                  # 空きメモリを読む（core/compute.py）
        if sys.platform == "darwin":
            sys_roots.extend((*mac.SYSTEM, "/opt/homebrew", "/usr/local"))
        try:
            sys_roots.extend(site.getsitepackages())
        except Exception:
            pass
        try:
            usp = site.getusersitepackages()
            if isinstance(usp, str):
                sys_roots.append(usp)
        except Exception:
            pass
        for mod_name in ("numpy", "scipy", "PIL"):
            try:
                m = __import__(mod_name)
                if getattr(m, "__file__", None):
                    sys_roots.append(str(Path(m.__file__).resolve().parents[1]))
            except Exception:
                pass
        if sys.platform == "win32" and "SystemRoot" in os.environ:
            sys_roots.append(os.environ["SystemRoot"])
        system_prefixes = tuple(os.path.normpath(str(Path(x))).lower().rstrip("/\\") + os.sep for x in sys_roots if x)

        for src, (q, _, _) in runs.items():
            used |= {
                m
                for m in q["modules"]
                if m.split(".")[0] == "halo" and (not m.startswith("halo.package") or m == "halo.package.player")
            }
            for x in map(Path, q["opened"] + q["figure"]):
                if x.is_relative_to(ROOT / "assets"):
                    source.add(x.relative_to(ROOT).as_posix())
                    if x.name == "base.json":
                        take(x)
            live = [x for x in map(Path, q["opened"]) if x.suffix.lower() not in _SKIP_SUFFIXES_COMMON | forbidden_ext]
            for x in live:
                if x.suffix.lower() in (".so", ".dylib") or ".so." in x.name:
                    continue
                if not x.is_file():
                    continue
                # PYTHONPATH=work/OS01/linux 等に置かれた外部ライブラリ配置先は ROOT 配下でも先に除外
                x_norm = os.path.normpath(str(x)).lower()
                if x_norm.startswith(system_prefixes):
                    continue
                if gather.spot(x, top) is not None or not x_norm.startswith(system_prefixes):
                    take(x)
            for x in gather.closure(
                src.parent,
                ROOT,
                [x for x in live if x.is_file() and x.suffix.lower() == ".json" and x.is_relative_to(src.parent)],
            ):
                if x.is_file() and not (x.is_relative_to(src.parent) and x.relative_to(src.parent).parts[0] in gather.ASIDE):
                    take(x)

        found, _ = gather.modules([*used, "halo.package.player"])
        for d in {src.parent for src in found.values()}:
            if d.is_relative_to(ROOT / "halo"):
                for p in d.iterdir():
                    if p.suffix in (".json", ".npz", ".npy"):
                        take(p)
        for p in (ROOT / "halo/vfx/presets").rglob("*.json"):
            if p.is_file():
                take(p)

        for dst, src_p in wanted.items():
            if not src_p.is_file() or src_p.suffix.lower() in forbidden_ext or src_p.suffix.lower() in (".dll", ".exe", ".hlsl"):
                continue
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(src_p, dst)

        # 対象OSのネイティブ部品を厳密配置
        for src_p, rel in native_pairs:
            dst = app / rel
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(src_p, dst)

        source |= {
            p.relative_to(app).as_posix()
            for p in app.rglob("*")
            if p.is_file() and p.relative_to(app).as_posix().startswith("assets/")
        }
        ranked = {k: sorted(n for n in source if kinds(n) == k) for k in ("deny", "review_required", "unclassified")}
        if ranked["deny"] and not local:
            what = sorted({"/".join(n.split("/")[:3]) for n in ranked["deny"]})
            raise BuildError(
                f"配れない素材を使っています：{'、'.join(what)}。"
                "別の素材に替えるか、自分のPCで試すだけなら --local を付けてください"
            )
        done("要る物を集める")

        if whole:
            shell.code(found, app)
        else:
            _copy_py_modules(found, app)
            _write_lf(app / "start.py", START_PY, executable=False)
        if "halo.vfx.maps" in found:
            pat_cache = sorted((ROOT / "work/cache/package").glob("patterns_*.npy"))
            if pat_cache:
                shutil.copyfile(pat_cache[-1], app / "halo/vfx/patterns.npy")
            else:
                try:
                    from .make import _patterns
                    shutil.copyfile(_patterns(), app / "halo/vfx/patterns.npy")
                except Exception:
                    pass

        baked = {}
        for i, (p, (_, keep, _)) in enumerate(runs.items()):
            (app / f"baked/{i}").mkdir(parents=True, exist_ok=True)
            for n in BAKED:
                shutil.copyfile(keep / n, app / f"baked/{i}" / n)
            baked[table[p].as_posix()] = f"baked/{i}"

        git = subprocess.run(
            ["git", "-c", "safe.directory=*", "-C", str(ROOT), "rev-parse", "--short", "HEAD"],
            capture_output=True,
            text=True,
        )
        info = dict(
            title=title,
            version=version,
            target=target,
            project=table[first].as_posix(),
            control=control,
            baked=baked,
            engine=git.stdout.strip() or "?",
        )
        _write_lf(app / "game.json", json.dumps(info, ensure_ascii=False, indent=1))
        _copy_licenses(data_root / "licenses", native_pairs, app)
        _write_lf(data_root / "title.txt", title + "\n")

        blocked = bool(ranked["deny"])
        save_line = play_act.note(p.parent for p in paths)
        save_line += "保存　　F2：進行を保存　F3：保存から再開\n" if control == "quest" and raw.get("game") else ""
        local_line = "\n【配布できません】配れない素材を含む、自分のPCで試すための物です。\n" if blocked else ""
        exec_rels: set[str] = set()
        launcher_rel = ""

        if target == "linux-amd64":
            launcher_rel = f"{name}.sh"
            script = (
                "#!/bin/sh\n"
                "set -eu\n"
                'HERE=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)\n'
                "export HALO_RENDER=sdl\n"
                "export PYTHONDONTWRITEBYTECODE=1\n"
                'export LD_LIBRARY_PATH="$HERE/data/app/bin/sdl/linux-amd64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"\n'
                'export PYTHONPATH="$HERE/data/app${PYTHONPATH:+:$PYTHONPATH}"\n'
                'exec python3 "$HERE/data/app/start.py" "$@"\n'
            )
            _write_lf(part / launcher_rel, script, executable=True)
            exec_rels.add(launcher_rel)
            _write_lf(
                part / "はじめに.txt",
                README_LINUX.format(title=title, version=version, launcher=launcher_rel, home=name, save=save_line, local=local_line),
            )
            app_entry = final / launcher_rel
        elif whole:
            made = mac.assemble(app_bundle, title, version, icon)
            exec_rels.add(f"{name}.app/Contents/MacOS/{mac.EXE}")
            _write_lf(part / "はじめに.txt", README_MACOS_FULL.format(
                title=title, version=version, app_name=f"{name}.app", home=name, save=save_line, local=local_line, least=mac.least_label(made["least"])))
            app_entry = final / f"{name}.app"
        else:
            assert app_bundle is not None
            plist_data = {
                "CFBundleName": title,
                "CFBundleDisplayName": title,
                "CFBundleIdentifier": f"com.lida.halo.{re.sub(r'[^a-zA-Z0-9]+', '', name.lower()) or 'game'}",
                "CFBundleExecutable": name,
                "CFBundlePackageType": "APPL",
                "CFBundleShortVersionString": version,
                "CFBundleVersion": version,
                "LSArchitecturePriority": ["arm64"],
                "NSHighResolutionCapable": True,
            }
            plist_path = app_bundle / "Contents/Info.plist"
            plist_path.parent.mkdir(parents=True, exist_ok=True)
            with plist_path.open("wb") as f:
                plistlib.dump(plist_data, f)
            mac_exec_rel = f"{name}.app/Contents/MacOS/{name}"
            mac_exec_script = (
                "#!/bin/sh\n"
                "set -eu\n"
                'HERE=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)\n'
                'APP="$HERE/../Resources/data/app"\n'
                "export HALO_RENDER=sdl\n"
                "export PYTHONDONTWRITEBYTECODE=1\n"
                'export PYTHONPATH="$APP${PYTHONPATH:+:$PYTHONPATH}"\n'
                'exec python3 "$APP/start.py" "$@"\n'
            )
            _write_lf(part / mac_exec_rel, mac_exec_script, executable=True)
            exec_rels.add(mac_exec_rel)
            launcher_rel = f"{name}.command"
            cmd_script = (
                "#!/bin/sh\n"
                "set -eu\n"
                'HERE=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)\n'
                f'exec "$HERE/{name}.app/Contents/MacOS/{name}" "$@"\n'
            )
            _write_lf(part / launcher_rel, cmd_script, executable=True)
            exec_rels.add(launcher_rel)
            readme_text = README_MACOS.format(
                title=title,
                version=version,
                launcher=launcher_rel,
                app_name=f"{name}.app",
                home=name,
                save=save_line,
                local=local_line,
            )
            _write_lf(app_bundle / "Contents/Resources/はじめに.txt", readme_text)
            _write_lf(part / "はじめに.txt", readme_text)
            app_entry = final / launcher_rel

        build_meta = dict(
            title=title,
            version=version,
            target=target,
            engine=info["engine"],
            share=not blocked,
            assets=ranked,
        )
        _write_lf(data_root / "build.json", json.dumps(build_meta, ensure_ascii=False, indent=1))
        # リハーサルで実際に import されたランタイム必須の sew 補助のみ例外許可（他制作道具は禁止）
        runtime_sew = {m for m in used if m == "halo.sew" or m.startswith("halo.sew.")}
        _check_bundle_clean(data_root, forbidden_ext, target, allowed_tools=runtime_sew, code=".pyc" if whole else ".py")
        done("包む")

        tested = []
        if target == "linux-amd64" and sys.platform.startswith("linux"):
            tested = _check_posix_linux(part, part / launcher_rel, info)
            done("出来たアプリで確かめる")
        elif whole:
            mac.sign(app_bundle)
            done("署名")
            tested = mac.check(app_bundle, info, shots)
            done("出来たアプリで確かめる")

        result = dict(
            ok=True,
            target=target,
            app=str(app_entry),
            title=title,
            version=version,
            mb=round(_size(part) / 1e6, 1),
            files=sum(p.is_file() for p in part.rglob("*")),
            stages=tested,
            share=dict(ok=not blocked, blocked=ranked["deny"], ask=ranked["review_required"] + ranked["unclassified"]),
            notes=swapped,
            rehearsal_reused=all(x[2] for x in runs.values()),
        )
        outputs.publish(part, result, lambda z: _write_zip(part, name, z, exec_rels))
        done("置く")
        result["seconds"], result["steps"] = round(time.perf_counter() - began, 1), steps
        return result
    finally:
        outputs.cleanup_part(part, owner)


if __name__ == "__main__":
    if len(sys.argv) >= 5 and sys.argv[1] == "--rehearse":
        _rehearse_posix_worker(sys.argv[2], sys.argv[3], int(sys.argv[4]), *sys.argv[5:])
    else:
        raise SystemExit("Usage: python -m halo.package.cross --rehearse <project> <out> <frames> [base]")
