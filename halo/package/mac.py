# Copyright (c) 2026 Lida
"""macOS（Apple Silicon）の単体アプリ（GB02）。Python・計算の部品・SDL3・MoltenVK を中へ入れ、開くMacに何も要らない形にする。

この制作機に入っている物を写すだけで、取得はしない。写した部品は、制作機のパスを消してから、その場の署名（ad hoc）を付け直す。
配布用の署名と公証は付けない（GB03）。出来たアプリは、制作機のファイルを読めない状態で動かして確かめる。

    題名.app/Contents/MacOS/launcher        起動用（engine/launcher_mac.c）
                     Resources/data/runtime  Python    lib  NumPy・SciPy・Pillow    app  作品とエンジン    licenses
"""
import hashlib
import importlib.metadata as meta
import io
import json
import math
import os
from pathlib import Path
import plistlib
import re
import shutil
import stat
import struct
import subprocess
import sys
import tempfile
import time
import zipfile

from ..core.geom import ROOT
from ..file_move import move_new
from . import shell
from .gather import BuildError

TARGET = "darwin-arm64"
LAUNCHER = ROOT / "bin/launcher" / TARGET / "halo_launcher"
FORM = 3                                                # 最低OSを推測した旧キャッシュを使わない
EXE = "launcher"                                        # 濁点を含む名前だと署名の確かめが通らない。画面に出る名前は Info.plist の題名
SDL, VULKAN = f"bin/sdl/{TARGET}/libSDL3.dylib", f"bin/gpu/{TARGET}/libMoltenVK.dylib"      # アプリの中の場所。launcher_mac.c と同じ
SYSTEM = ("/System/", "/usr/lib/", "/usr/share/", "/Library/", "/dev/", "/private/var/", "/private/etc/", "/var/", "/etc/")
MACHO = (0xFEEDFACF, 0xCAFEBABE, 0xBEBAFECA)


def here():
    """このパソコンで、全部入りのアプリを作れるか"""
    return sys.platform == "darwin" and os.uname().machine == "arm64"


def _do(*a):
    r = subprocess.run([str(x) for x in a], capture_output=True, text=True)
    if r.returncode:
        raise BuildError(f"{Path(str(a[0])).name} が失敗しました：{(r.stderr or r.stdout).strip()[-400:]}")
    return r.stdout


def _macho(folder):
    for p in sorted(Path(folder).rglob("*")):
        if p.is_file() and not p.is_symlink():
            with p.open("rb") as f:
                b = f.read(4)
            if len(b) == 4 and struct.unpack("<I", b)[0] in MACHO:
                yield p


def _python():
    v = f"{sys.version_info[0]}.{sys.version_info[1]}"
    home = Path(sys.base_prefix).resolve()
    lib = home / "lib" / f"libpython{v}.dylib"
    if not lib.is_file() or not (home / "lib" / f"python{v}/os.py").is_file():
        raise BuildError(f"単体のアプリを作るには、持ち運べる形の Python が要ります（今の Python：{home}）。uv python install {v} で入る物を使ってください")
    return home, lib, v


def _sources():
    """→ (SDL3, MoltenVK) の実体。描画に使っている物をそのまま入れる"""
    from .. import window
    from ..core import gpu
    out = []
    for name, path, how in (("SDL3", window.library(), "brew install sdl3"), ("MoltenVK", gpu.vulkan(), "brew install molten-vk")):
        p = Path(path).resolve() if path else None
        if not p or not p.is_file():
            raise BuildError(f"{name} がありません。{how}")
        out.append(p)
    if "MoltenVK" not in out[1].name:
        raise BuildError(f"MoltenVK そのものが要ります（今の指定：{out[1]}）。環境変数 HALO_VULKAN に libMoltenVK.dylib の場所を書いてください")
    return out


def _license(p):
    """部品の置き場から上へたどって、許諾文を探す"""
    for d in list(p.parents)[:3]:
        for n in ("LICENSE.txt", "LICENSE"):
            if (d / n).is_file():
                return d / n
    raise BuildError(f"{p.name} の許諾表示が見つかりません（{p.parent}）")


def _own(p, name):
    """制作機のパスを部品から消す（自分の名前と、パスで書かれた頼り先）"""
    ident = _do("otool", "-D", p).splitlines()[1:]
    if ident:
        _do("install_name_tool", "-id", f"@rpath/{name}", p)
    for line in _do("otool", "-L", p).splitlines()[1:]:
        dep = line.strip().split(" (")[0]
        if dep.startswith("/") and not dep.startswith(("/System/", "/usr/lib/")) and dep not in ident:
            raise BuildError(f"{name} が、アプリに入れていない物を使っています（{dep}）")


def _least(p):
    """arm64のmacOS用の最小版だけを読む。配布版には engine の検査スクリプトがない。"""
    t = _do("otool", "-arch", "arm64", "-l", p)
    m = (re.search(r"cmd LC_BUILD_VERSION\s+cmdsize \d+\s+platform (?:1|MACOS)\s+minos (\S+)", t)
         or re.search(r"cmd LC_VERSION_MIN_MACOSX\s+cmdsize \d+\s+version (\S+)", t))
    if not m or not re.fullmatch(r"[0-9]+(?:\.[0-9]+){0,2}", m[1]):
        raise BuildError(f"{Path(p).name} のarm64用macOSの最低版を取得できません")
    return tuple(int(x) for x in (m[1].split(".") + ["0", "0"])[:3])


def least_label(v):
    return ".".join(map(str, v if v[2] else v[:2]))


def runtime():
    """どの作品でも同じ部品（runtime・lib・native・licenses）。1度作れば使い回す → フォルダ"""
    home, pylib, v = _python()
    sdl, vulkan = _sources()
    seen = [(str(p), p.stat().st_size, p.stat().st_mtime_ns) for p in (pylib, sdl, vulkan)]
    h = hashlib.sha256(repr((FORM, sys.version, [(n, meta.version(d)) for n, d in shell.LIBS], seen)).encode()).hexdigest()[:16]
    place = ROOT / "work/cache/build_runtime" / f"mac_{h}"
    if (place / "done.json").is_file():
        return place
    place.parent.mkdir(parents=True, exist_ok=True)
    part = Path(tempfile.mkdtemp(prefix="part_", dir=place.parent))
    try:
        lib, lic, std = part / "lib", part / "licenses", part / "std"
        dyn = part / f"runtime/lib/python{v}/lib-dynload"
        for d in (lib, lic, dyn):
            d.mkdir(parents=True)
        shutil.copyfile(pylib, part / "runtime/lib/libpython.dylib")
        src = home / f"lib/python{v}"
        for p in (src / "lib-dynload").glob("*.so"):
            if not p.name.startswith(shell.PYD_ASIDE):
                shutil.copyfile(p, dyn / p.name)
        aside = shell.STD_ASIDE | {"lib-dynload", f"config-{v}-darwin"}
        shutil.copytree(src, std, ignore=lambda d, names: [n for n in names if n in aside or os.path.isfile(os.path.join(d, n)) and not n.endswith(".py")])
        for p in std.glob("_sysconfigdata_*.py"):           # SciPy が読む。Python を作った時のパスを含む値は除く
            box = {}
            exec(compile(p.read_text("utf8"), p.name, "exec"), box)
            kept = {k: x for k, x in box["build_time_vars"].items() if not (isinstance(x, str) and "/" in x)}
            p.write_text(f"build_time_vars = {kept!r}\n", "utf8")
        shell._compile(std, "python")
        with zipfile.ZipFile(part / f"runtime/lib/python{v.replace('.', '')}.zip", "w", zipfile.ZIP_DEFLATED, compresslevel=6) as z:
            for p in sorted(std.rglob("*.pyc")):
                z.write(p, p.relative_to(std).as_posix())
        shutil.rmtree(std)
        shutil.copyfile(src / "LICENSE.txt", lic / "Python.txt")
        shell.libraries(lib, lic)
        shell._compile(lib, "lib")
        for p, to, name in ((sdl, SDL, "SDL3"), (vulkan, VULKAN, "MoltenVK")):
            q = part / "native" / to
            q.parent.mkdir(parents=True)
            shutil.copyfile(p, q)
            shutil.copyfile(_license(p), lic / f"{name}.txt")
        for p in (part / "runtime/lib/libpython.dylib", part / "native" / SDL, part / "native" / VULKAN):
            p.chmod(0o644)
            _own(p, p.name)
            _do("codesign", "--force", "--sign", "-", p)
        need = {p.relative_to(part).as_posix(): _least(p) for p in _macho(part)}
        top = max(need, key=need.get)
        (part / "done.json").write_text(json.dumps(dict(python=sys.version.split()[0], least=need[top], by=Path(top).name)), "utf8")
        if place.exists():
            shutil.rmtree(place)
        os.replace(part, place)
    finally:
        shutil.rmtree(part, ignore_errors=True)
    return place


def icon(path, title, to):
    """絵（無ければ題名の1文字）→ ICNS"""
    from PIL import Image
    shell.picture(path, title).resize((1024, 1024), Image.LANCZOS).save(to, "ICNS")


def identifier(title):
    """アプリを見分ける名前。日本語の題名どうしが同じにならないよう、題名から作った印を付ける"""
    return f"com.lida.halo.{re.sub(r'[^a-z0-9]+', '', title.lower()) or 'work'}-{hashlib.sha256(title.encode()).hexdigest()[:8]}"


def assemble(bundle, title, version, picture=None):
    """集め終えた bundle（Contents/Resources/data/app まで出来ている）へ、起動に要る物を入れて署名する → 部品の記録"""
    if not LAUNCHER.is_file():
        raise BuildError("起動用のプログラムがありません。sh engine/build_launcher_mac.sh を実行してください")
    parts = runtime()
    made = json.loads((parts / "done.json").read_text("utf8"))
    data = bundle / "Contents/Resources/data"
    for n in ("runtime", "lib", "licenses"):
        shutil.copytree(parts / n, data / n, dirs_exist_ok=True)
    shutil.copytree(parts / "native", data / "app", dirs_exist_ok=True)
    exe = bundle / "Contents/MacOS" / EXE
    exe.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(LAUNCHER, exe)
    exe.chmod(0o755)
    # 共通部品のほか、今回の起動プログラムと作品側のライブラリも対象にする。
    for p in (exe, *_macho(data / "app")):
        required = _least(p)
        if required > tuple(made["least"]):
            made.update(least=list(required), by=p.name)
    icon(picture, title, bundle / "Contents/Resources/app.icns")
    with (bundle / "Contents/Info.plist").open("wb") as f:
        plistlib.dump(dict(
            CFBundleName=title, CFBundleDisplayName=title, CFBundleIdentifier=identifier(title), CFBundleExecutable=EXE, CFBundleIconFile="app",
            CFBundlePackageType="APPL", CFBundleInfoDictionaryVersion="6.0", CFBundleDevelopmentRegion="ja", CFBundleShortVersionString=version,
            CFBundleVersion=version, LSArchitecturePriority=["arm64"], LSMinimumSystemVersion=least_label(made["least"]), NSHighResolutionCapable=True), f)
    return made


def sign(bundle):
    """中身を全部入れ終えてから呼ぶ。この後に1つでも変えると、署名が合わなくなる"""
    _do("codesign", "--force", "--sign", "-", bundle)
    _do("codesign", "--verify", "--strict", bundle)


def leaks(bundle):
    """制作機のパスが残っているファイル"""
    marks = {str(x).encode() for x in (ROOT, Path.home(), Path(sys.base_prefix).resolve())}
    return [p.relative_to(bundle).as_posix() for p in sorted(bundle.rglob("*")) if p.is_file() and any(m in p.read_bytes() for m in marks)]


def walled():
    """制作機のファイルを読めなくする決まり（sandbox-exec）"""
    shut = {str(Path(x).resolve()) for x in (ROOT, sys.base_prefix, sys.prefix, "/opt/homebrew", "/usr/local")}
    quote = lambda s: json.dumps(s, ensure_ascii=False)
    return "(version 1)(allow default)" + "".join(f"(deny file-read* (subpath {quote(s)}))" for s in sorted(shut))


def _check_display():
    """隠した窓でもCocoaの初期化とMetalの描画が必要。"""
    from ..core.mac_tk import desktop_available
    from ..core.gpu import _metal_available
    missing = []
    try:
        if not desktop_available():
            missing.append("macOSの画面")
        if not _metal_available():
            missing.append("Metalの既定GPU")
    except (OSError, AttributeError) as exc:
        raise BuildError(f"単体アプリの描画環境を確認できません（{exc}）") from exc
    if missing:
        raise BuildError(f"このプロセスから{'と'.join(missing)}に接続できません。"
                         "Macのデスクトップから単体アプリの試験をやり直してください")


def launch(bundle, home, spec, timeout=240):
    """制作機のファイルを読めない状態で、アプリを動かす。窓は出さない → 記録"""
    _check_display()
    bundle, d = Path(bundle).resolve(), Path(home).resolve()
    d.mkdir(parents=True, exist_ok=True)
    # F2・F3で共有する保存先は変えず、試験の指示と結果だけを毎回分ける。
    with tempfile.TemporaryDirectory(prefix="halo_test_", dir=d) as tmp:
        return _launch_test(bundle, d, spec, timeout, Path(tmp))


def _launch_test(bundle, d, spec, timeout, exchange):
    ask, report = exchange / "spec.json", exchange / "report.json"
    ask.write_text(json.dumps(dict(spec, report=str(report)), ensure_ascii=False), "utf8")
    exe = bundle / "Contents/MacOS" / EXE
    env = dict(PATH="/usr/bin:/bin", HOME=str(d), TMPDIR=str(d), HALO_GAME_HOME=str(d / "home"), HALO_GAME_TEST=str(ask), HALO_GAME_QUIET="1", SDL_AUDIO_DRIVER="dummy")
    try:
        r = subprocess.run(["/usr/bin/sandbox-exec", "-p", walled(), str(exe)], env=env, cwd=d, timeout=timeout, capture_output=True, text=True, errors="replace")
        code, said = r.returncode, r.stderr
    except subprocess.TimeoutExpired:
        code, said = "時間切れ", ""
    try:
        result = report.lstat()
    except FileNotFoundError:
        logs = sorted((d / "home").glob("*/log.txt"))
        raise BuildError(f"出来たアプリが始まりません（番号 {code}）：{(logs[0].read_text('utf8', errors='replace') if logs else said)[-900:]}") from None
    if not stat.S_ISREG(result.st_mode) or result.st_nlink != 1:
        raise BuildError("単体アプリの試験結果にリンクや通常ファイル以外は使えません")
    try:
        q = json.loads(report.read_text("utf8"))
    except (OSError, ValueError, RecursionError) as exc:
        raise BuildError(f"単体アプリの試験結果を読み取れません（終了 {code}、{exc}）") from exc
    if not isinstance(q, dict):
        raise BuildError(f"単体アプリの試験結果の形式が不正です（終了 {code}）")
    if q.get("error"):
        raise BuildError(f"出来たアプリが止まりました：{q['error']}\n{str(q.get('trace', ''))[-900:]}")
    if code != 0:
        raise BuildError(f"単体アプリが正常に終了しませんでした（{code}）{said[-900:]}")
    if type(q.get("frames")) is not int or q["frames"] != spec["frames"]:
        raise BuildError(f"単体アプリの描画コマ数が一致しません（予定 {spec['frames']}、実績 {q.get('frames')}）")
    for key in ("opened", "dlls"):
        if not isinstance(q.get(key), list) or not all(isinstance(p, str) and p for p in q[key]):
            raise BuildError(f"単体アプリの試験結果の {key} が不正です")
    ok = (str(bundle) + os.sep, str(d) + os.sep, *SYSTEM)
    shot = os.path.realpath(spec["shot"]) if spec.get("shot") else None      # 確認画像はこちらが頼んだ物。一時フォルダを標準（/private/var）以外にした機械では SYSTEM に入らない
    stray = [p for p in q["opened"] + q["dlls"] if not os.path.realpath(p).startswith(ok) and not p.startswith(ok) and os.path.realpath(p) != shot and not os.path.isdir(p)]
    if stray:
        raise BuildError(f"アプリの外のファイルを使っています：{stray[:5]}")
    return q


def _check_shot(path):
    """検査したアプリが今回書いたPNGを、末尾と画素まで読み戻す。"""
    from PIL import Image
    try:
        st = path.lstat()
        if not stat.S_ISREG(st.st_mode) or st.st_nlink != 1:
            raise OSError("リンクや通常ファイル以外は使えません")
        data = path.read_bytes()
        if not data.endswith(b"\0\0\0\0IEND\xaeB\x60\x82"):
            raise OSError("PNGの終端がありません")
        with Image.open(io.BytesIO(data), formats=["PNG"]) as image:
            # play の窓の最小寸法は縦横とも64画素。
            if image.mode not in ("RGB", "RGBA") or min(image.size) < 64:
                raise OSError("画像の色または寸法が不正です")
            image.verify()
        with Image.open(io.BytesIO(data), formats=["PNG"]) as image:
            image.load()
        return data
    except (OSError, ValueError, SyntaxError, Image.DecompressionBombError) as exc:
        raise BuildError(f"単体アプリの確認画像を読み取れません（{path.name}、{exc}）") from exc


def check(bundle, info, shots=None):
    """別の場所（日本語と空白を含む）へ写して、場面ごとに1回動かす"""
    dirty = leaks(bundle)
    if dirty:
        raise BuildError(f"制作機のパスが残っています：{dirty[:5]}")
    out = []
    with tempfile.TemporaryDirectory(prefix="halo_app_") as d:
        d = Path(d).resolve()
        moved = d / "別の 場所" / bundle.name
        moved.parent.mkdir()
        _do("/bin/cp", "-cR", bundle, moved)
        outputs = []
        for i, stage in enumerate(info["baked"]):
            shot = d / f"{i}_{Path(stage).parent.name}.png"
            if shots is not None:
                dest = Path(shots).resolve() / shot.name
                if os.path.lexists(dest):
                    raise BuildError(f"確認画像の保存先に同名の項目があります。別の保存先を指定してください {dest}")
            t = time.perf_counter()
            q = launch(moved, d / f"home{i}", dict(stage=stage, frames=120, shot=str(shot), sound=True))
            if q.get("display_error"):
                raise BuildError(f"単体アプリの画面設定に失敗しました（{stage}、{q['display_error']}）")
            sound = q.get("sound")
            if not isinstance(sound, dict) or type(sound.get("on")) is not bool:
                raise BuildError(f"単体アプリの音の試験結果が不正です（{stage}）")
            if not sound["on"]:
                notes = sound.get("notes")
                reason = "、".join(str(s) for s in notes) if isinstance(notes, list) else ""
                raise BuildError(f"出来たアプリで音をつなげません（{stage}）：{reason or '理由なし'}")
            for key in ("ready_s", "draw_ms", "ready_cpu_s"):
                if key == "ready_cpu_s" and key not in q:  # CPU時間を記録しない旧版
                    continue
                value = q.get(key)
                if (type(value) not in (int, float) or value < 0
                        or isinstance(value, float) and not math.isfinite(value)):
                    raise BuildError(f"単体アプリの計測時間 {key} が不正です（{stage}）")
            out.append(dict(stage=stage, ready_s=q["ready_s"], ready_cpu_s=q.get("ready_cpu_s"), frames=q["frames"], draw_ms=q["draw_ms"], total_s=round(time.perf_counter() - t, 1)))
            image = _check_shot(shot)
            if shots is not None:
                outputs.append((dest, image))
        _do("codesign", "--verify", "--strict", moved)      # 動かしても、アプリの中を書き換えていない
        # 全場面が合格した後、別のディスクにも置けるよう保存先で複製してから確定する。
        for dest, image in outputs:
            try:
                with tempfile.TemporaryDirectory(prefix="halo_shot_", dir=dest.parent) as tmp:
                    part = Path(tmp) / dest.name
                    if part.write_bytes(image) != len(image):
                        raise OSError("確認画像の書き込みが途中で止まりました")
                    move_new(part, dest)
            except OSError as exc:
                raise BuildError(f"確認画像を保存できません（{dest}、{exc}）") from exc
    return out
