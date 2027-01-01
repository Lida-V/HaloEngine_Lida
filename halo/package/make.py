# Copyright (c) 2026 Lida
"""作品 → 単体のアプリ（GB01）。写しの上で一度動かして要る物を決め、包み、出来たexe自身を動かして確かめてから置く。"""
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import time
import zipfile

from .. import play_act
from ..core.geom import ROOT
from . import gather, shell
from .gather import BuildError


def _engine_version():
    """配布版は展開先の親にある別のリポジトリを参照しない。"""
    manifest = ROOT / "release.json"
    if manifest.is_file():
        data = json.loads(manifest.read_text("utf8"))
        return (data.get("commit") or "")[:7] or data["version"]
    if not (ROOT / ".git").exists() or not shutil.which("git"):
        return "?"
    result = subprocess.run(["git", "-C", str(ROOT), "rev-parse", "--short", "HEAD"],
                            capture_output=True, text=True)
    return result.stdout.strip() or "?"
from .player import safe

FRAMES = 150
BAKED = ("clips.pkl", "figure.bin", "sway.bin", "bank.bin")  # 済ませておく計算：動き、組み立て終えた人物、揺れ、音
READY = """{title}　{version}

「{exe}」をダブルクリックすると始まります。フォルダごと移せます（exe だけを移すと動きません）。
動く環境：Windows 10・11（64ビット）、Direct3D 11 のGPU。ほかに入れる物はありません。

操作　　W A S D／矢印：移動　Shift：走る　Space：跳ぶ　左ドラッグ：見回す　ホイール：近づく
　　　　E：調べる・会話を進める　Enter：やり直す　1〜6・0：表情　M：音を消す　Esc：終わる
画面　　F5：画質　F6：垂直同期　F7：fps上限　F8：設定を保存　F9：元に戻す　F11：全画面
{save}
はじめて開く時に「WindowsによってPCが保護されました」と出ることがあります（署名を付けていないため）。
設定・保存・記録の置き場：%LOCALAPPDATA%\\{home}
使っている部品の許諾表示は、data\\licenses にあります。
{local}"""


def _stamp(path):
    try:
        s = os.stat(path)
        return [s.st_mtime_ns, s.st_size]
    except OSError:
        return None


def _designs(folder):
    """作品の設計ファイルの一覧。増えた・減ったを知るため"""
    return sorted(p.relative_to(folder).as_posix() for d in (folder, folder / "models") if d.is_dir() for p in d.glob("*.json"))


def _shader(path):
    # 試し動かし中の一時フォルダは次回起動時には消えていることがある。
    # 描画DLLは同じ入力・設定のバイトコードを同じ名前で制作側にも保存する。
    saved = ROOT / "work/cache/shaders" / path.name
    return saved if saved.is_file() else path


def _rehearse(project, base):
    """元の作品をそのまま一度動かした記録（読むだけ）。前に開いたファイルが全部同じなら、前の記録を使う → (記録, 済ませた計算のフォルダ, 使い回したか)"""
    key = hashlib.sha256(json.dumps([str(project).lower(), FRAMES, BAKED, base]).encode()).hexdigest()[:20]
    keep = ROOT / "work/cache/package" / key
    try:
        q = json.loads((keep / "trace.json").read_text("utf8"))
        shaders_ok = all(_shader(Path(p)).is_file() for p in q["opened"] if p.endswith(".cso"))
        if shaders_ok and all((keep / n).is_file() for n in BAKED) and q["designs"] == _designs(project.parent) and all(_stamp(p) == v for p, v in q["stamps"].items()):
            return q, keep, True
    except (OSError, ValueError, KeyError):
        pass
    shutil.rmtree(keep, ignore_errors=True)
    keep.mkdir(parents=True)
    designs, began = _designs(project.parent), time.time_ns()
    env = {k: v for k, v in os.environ.items() if k not in ("HALO_DEBUG_SHADER", "HALO_RENDER", "HALO_NO_CACHE", "HALO_DISK_CACHE")}
    r = subprocess.run([sys.executable, "-X", "utf8", "-m", "halo.package.rehearse", str(project), str(keep), str(FRAMES), *([base] if base else [])], cwd=ROOT, env=env,
                       capture_output=True, text=True, encoding="utf8", errors="replace")
    if r.returncode or not all((keep / n).is_file() for n in BAKED):
        (keep / "error.log").write_text(r.stdout + r.stderr, "utf8")
        last = [x for x in r.stderr.splitlines() if re.match(r"[\w.]+(Error|Exception|Interrupt|Exit)\b", x)][-1:] or [f"番号 {r.returncode & 0xffffffff:#x} で終わりました"]
        raise BuildError(f"{project.parent.name} を動かせません：{last[0]}（全文 {keep / 'error.log'}）")
    q = json.loads((keep / "trace.json").read_text("utf8"))
    watch = [p for p in q["opened"] + q["figure"] if (Path(p).is_relative_to(ROOT) and not Path(p).is_relative_to(ROOT / "work/cache")) or Path(p).is_relative_to(project.parent)]
    q["stamps"], q["designs"] = {p: _stamp(p) for p in watch if _stamp(p)}, designs
    late = [p for p, v in q["stamps"].items() if v[0] > began]
    if late:                                                # 動かしている間に書き換わった物は、次に使い回さない
        q["stamps"][late[0]] = None
    (keep / "trace.json").write_text(json.dumps(q, ensure_ascii=False), "utf8")
    return q, keep, False


def _patterns():
    import numpy as np
    from ..vfx import maps
    p = ROOT / "work/cache/package" / f"patterns_{maps._stamp()[:16]}.npy"
    if not p.is_file():
        p.parent.mkdir(parents=True, exist_ok=True)
        t = p.with_suffix(f".{os.getpid()}.npy")
        np.save(t, maps.build())
        os.replace(t, p)
    return p


def _check(root, exe, info, app, shots=None):
    """出来たexeを、Pythonの通り道の無い環境で動かす。場面ごとに1回"""
    out = []
    with tempfile.TemporaryDirectory(prefix="halo_game_", ignore_cleanup_errors=True) as d:
        d = Path(d)
        win = os.environ["SystemRoot"]
        env = {k: os.environ[k] for k in ("SystemRoot", "SystemDrive", "WINDIR", "COMSPEC", "NUMBER_OF_PROCESSORS", "PROCESSOR_ARCHITECTURE", "ProgramFiles", "ProgramData", "USERPROFILE", "APPDATA") if k in os.environ}
        env |= dict(PATH=f"{win}\\System32;{win}", LOCALAPPDATA=str(d / "home"), HALO_GAME_HOME=str(d / "home"), TEMP=str(d), TMP=str(d))
        for i, stage in enumerate(info["baked"]):
            spec, report = d / f"spec{i}.json", d / f"report{i}.json"
            shot = Path(shots or d) / f"{i}_{Path(stage).parent.name}.png"
            spec.write_text(json.dumps(dict(stage=stage, frames=120, report=str(report), shot=str(shot)), ensure_ascii=False), "utf8")
            t = time.perf_counter()
            try:
                r = subprocess.run([str(exe)], env=env | dict(HALO_GAME_TEST=str(spec)), cwd=d, timeout=240)
                code = r.returncode
            except subprocess.TimeoutExpired:
                code = "時間切れ"
            log = d / "home" / safe(info["title"]) / "log.txt"
            if not report.is_file():
                raise BuildError(f"出来たアプリが始まりません（{stage}、番号 {code}）：{log.read_text('utf8', errors='replace')[-600:] if log.is_file() else '記録なし'}")
            q = json.loads(report.read_text("utf8"))
            if q.get("error"):
                raise BuildError(f"出来たアプリが止まりました（{stage}）：{q['error']}\n{q['trace'][-900:]}")
            fine = [str(x).lower() for x in (root, d, win)]
            here = [str(x).lower() for x in (ROOT, sys.base_prefix, Path(shell.__file__).parents[2])] + [str(Path(__import__(n).__file__).parents[1]).lower() for n, _ in shell.LIBS]
            stray = [p for p in q["opened"] if not p.lower().startswith(tuple(fine)) and not p.startswith("\\\\.\\")]
            stray += [p for p in q["dlls"] if p.lower().startswith(tuple(here)) and not p.lower().startswith(tuple(fine))]
            if stray:
                raise BuildError(f"アプリの外のファイルを使っています：{stray[:5]}")
            fresh = d / "home" / safe(info["title"]) / "cache/halo_shader_cache"
            for n in q["compiled"]:                         # 変換が足りなかった分も入れて、次は待たせない
                shutil.copyfile(fresh / n, app / "shaders" / n)
            out.append(dict(stage=stage, ready_s=q["ready_s"], ready_cpu_s=q.get("ready_cpu_s"), frames=q["frames"], draw_ms=q["draw_ms"], total_s=round(time.perf_counter() - t, 1), shaders_added=len(q["compiled"])))
    return out


def _size(folder):
    return sum(p.stat().st_size for p in Path(folder).rglob("*") if p.is_file())


def _write_zip(part, name, path):
    with zipfile.ZipFile(path, "x", zipfile.ZIP_DEFLATED, compresslevel=6) as q:
        for p in sorted(part.rglob("*")):
            if p.is_file():
                q.write(p, Path(name) / p.relative_to(part))


def _default_target():
    """実行環境と一致する配布先だけを選ぶ。別のCPU向けに作るには明示指定が必要。"""
    from ..core.calc import target
    host = target()
    if host not in TARGETS:
        raise BuildError(f"この環境（{host}）用の単体アプリは未対応です。"
                         f"別の環境に向けて作る場合は --target で指定してください（{', '.join(TARGETS)}）")
    return host


TARGETS = ("win32-amd64", "linux-amd64", "darwin-arm64")


def build(project, *, title=None, icon=None, version="1.0.0", out=None, target=None, control="legacy", local=False, pack=False, shots=None):
    chosen = _default_target() if target is None else target
    if chosen not in TARGETS:
        raise BuildError(f"未対応のターゲットです：{chosen}（選択可: {', '.join(TARGETS)}）")
    if chosen in ("linux-amd64", "darwin-arm64"):
        from .cross import build_posix
        return build_posix(project, target=chosen, title=title, icon=icon, version=version, out=out, control=control, local=local, pack=pack, shots=shots)
    began, steps = time.perf_counter(), {}
    def done(name):
        steps[name] = round(time.perf_counter() - began - sum(steps.values()), 1)
        print(f"{name}　{steps[name]}秒", file=sys.stderr, flush=True)
    if sys.platform != "win32":
        raise BuildError("win32-amd64 ビルドは Windows 上でのみ実行できます（GB02）")
    if not re.fullmatch(r"\d{1,5}(\.\d{1,5}){0,2}", version):
        raise BuildError("--version は 1.2.3 の形で書いてください")
    if icon and not Path(icon).is_file():
        raise BuildError(f"アイコンの絵がありません（{icon}）")
    first = Path(project).resolve()
    first = first / "project.json" if first.is_dir() else first
    if not first.is_file():
        raise BuildError(f"作品がありません（{project}）")
    raw = gather.read(first)
    if not raw.get("character"):
        raise BuildError("動かす人物（character）の無い作品です。halo play で遊べる作品を指定してください")
    title = str(title or (raw.get("game") or {}).get("title") or raw.get("name") or first.parent.name).strip()
    name = safe(title)
    out = Path(out or ROOT / "work/build").resolve()
    final = out / name
    paths = gather.stages(first)
    outputs = gather.BuildOutputs(final, title, chosen, version, pack, paths, icon)
    out.mkdir(parents=True, exist_ok=True)
    part = Path(tempfile.mkdtemp(prefix=".halo_part_", dir=out))
    owner = part.lstat()
    try:
        app = part / "data/app"
        app.mkdir(parents=True)
        table, top = gather.places(paths)
        bases = {} if local else {p: gather.base_for(gather.read(p)) for p in paths}
        if not local:                                       # 素体で決まる分は、動かす前に止める
            for p in paths:
                body = (gather.read(p).get("character") or {}).get("base")
                if body and gather.rights()(f"assets/base/{body}/base.json") == "deny":
                    raise BuildError(f"配れない素材を使っています：assets/base/{body}（{p.parent.name}）。別の素体に替えるか、自分のPCで試すだけなら --local を付けてください")
        swapped = [f"{p.parent.name}: 素体が書かれていないので、配れる標準の素体（{b}）を使います" for p, b in bases.items() if b]
        with ThreadPoolExecutor(2) as pool:                 # 共通部品と、場面ごとの試し動かしは別々に進む
            parts = pool.submit(shell.runtime)
            runs = dict(zip(paths, pool.map(lambda p: _rehearse(p, bases.get(p)), paths)))
            parts = parts.result()

        done("試し動かしと共通部品")
        # 使った物だけを集める
        kinds, wanted, used, shaders, source = gather.rights(), {}, set(), {}, set()
        def take(p, needed=True):
            rel = gather.spot(p, top)
            if rel is None:
                if needed:
                    raise BuildError(f"作品の外のファイルを使っています（{p}）。作品のフォルダへ入れてください")
            elif rel.parts[:2] != ("work", "cache"):
                wanted[app / rel] = p
        system = tuple(str(Path(x)).lower() for x in (sys.base_prefix, os.environ["SystemRoot"], tempfile.gettempdir(), *{Path(__import__(n).__file__).parents[1] for n, _ in shell.LIBS}))
        for src, (q, _, _) in runs.items():
            used |= {m for m in q["modules"] if m.split(".")[0] == "halo" and not m.startswith("halo.package")}
            for x in map(Path, q["opened"] + q["figure"]):
                if x.is_relative_to(ROOT / "assets"):
                    source.add(x.relative_to(ROOT).as_posix())      # 組み立て済みの人物にも元の形が入る。配れるかは、作るのに使った物で決める
                    if x.name == "base.json":
                        take(x)
            live = [x for x in map(Path, q["opened"]) if x.suffix not in (".py", ".pyc", ".pyo", ".pyd", ".dll")]
            for x in live:
                if x.suffix == ".cso":
                    shaders[x.name] = _shader(x)
                elif gather.spot(x, top) is not None or not str(x).lower().startswith(system):
                    take(x)
            for x in gather.closure(src.parent, ROOT, [x for x in live if x.suffix == ".json" and x.is_relative_to(src.parent)]):
                if not (x.is_relative_to(src.parent) and x.relative_to(src.parent).parts[0] in gather.ASIDE):
                    take(x)
            for x in map(Path, q["dlls"]):
                if x.is_absolute() and x.is_relative_to(ROOT):
                    take(x)
        found, _ = gather.modules([*used, "halo.package.player"])
        for d in {src.parent for src in found.values()}:
            if d.is_relative_to(ROOT / "halo"):
                for p in d.iterdir():
                    if p.suffix in (".json", ".npz", ".npy"):
                        take(p)
        for p in [*(ROOT / "halo/vfx/presets").rglob("*.json"), *(ROOT / n for n in gather.BINARIES), *(ROOT / "engine").glob("*.hlsl"), *(p for p in (ROOT / "engine/fsr1").iterdir() if p.suffix in (".h", ".hlsl"))]:
            if p.is_file():
                take(p)
        for q, p in wanted.items():
            q.parent.mkdir(parents=True, exist_ok=True)
            try:
                shutil.copyfile(p, q)
            except OSError as e:
                raise BuildError(f"集めている間に読めなくなったファイルがあります（{p}）") from e
        source |= {n for n in (p.relative_to(app).as_posix() for p in app.rglob("*") if p.is_file()) if n.startswith("assets/")}
        ranked = {k: sorted(n for n in source if kinds(n) == k) for k in ("deny", "review_required", "unclassified")}
        if ranked["deny"] and not local:
            what = sorted({"/".join(n.split("/")[:3]) for n in ranked["deny"]})
            raise BuildError(f"配れない素材を使っています：{'、'.join(what)}。別の素材に替えるか、自分のPCで試すだけなら --local を付けてください")

        done("要る物を集める")
        shell.code(found, app)
        done("コードの変換")
        (app / "shaders").mkdir()
        for n, p in shaders.items():
            shutil.copyfile(p, app / "shaders" / n)
        if "halo.vfx.maps" in found:                         # 効果の模様は作り終えた物を入れる（作るにはOpenCVが要る）
            shutil.copyfile(_patterns(), app / "halo/vfx/patterns.npy")
        baked = {}
        for i, (p, (_, keep, _)) in enumerate(runs.items()):
            (app / f"baked/{i}").mkdir(parents=True)
            for n in BAKED:
                shutil.copyfile(keep / n, app / f"baked/{i}" / n)
            baked[table[p].as_posix()] = f"baked/{i}"
        info = dict(title=title, version=version, project=table[first].as_posix(), control=control, baked=baked, engine=_engine_version())
        (app / "game.json").write_text(json.dumps(info, ensure_ascii=False, indent=1), "utf8")
        for n in ("runtime", "lib", "licenses"):
            shutil.copytree(parts / n, part / "data" / n)
        for p in [*(ROOT / "LICENSES").glob("*.txt"), ROOT / "THIRD_PARTY_LICENSES.txt"]:
            if not p.name.startswith("Apache-2.0-kimodo"):
                shutil.copyfile(p, part / "data/licenses" / p.name)
        if (app / "assets/audio/kemar.zip").is_file():
            shutil.copyfile(ROOT / "assets/audio/README.md", part / "data/licenses/KEMAR.md")
        for src_rel, dst_name in (
            ("bin/gpu/NOTICE.txt", "FSR1-NOTICE.txt"),
            ("bin/halo_audio_mix.NOTICE.txt", "halo_audio_mix.NOTICE.txt"),
        ):
            notice_src = ROOT / src_rel
            if notice_src.is_file():
                shutil.copyfile(notice_src, part / "data/licenses" / dst_name)
        (part / "data/title.txt").write_text(title, "utf8")
        exe = part / f"{name}.exe"
        shell.executable(exe, title, version, icon)
        blocked = bool(ranked["deny"])
        (part / "はじめに.txt").write_text(READY.format(title=title, version=version, exe=exe.name, home=name, save=play_act.note(p.parent for p in paths) + ("保存　　F2：進行を保存　F3：保存から再開\n" if control == "quest" and raw.get("game") else ""),
                                                       local="\n【配布できません】配れない素材を含む、自分のPCで試すための物です。\n" if blocked else ""), "utf-8-sig", newline="\r\n")
        done("包む")
        tested = _check(part, exe, info, app, shots)
        done("出来たexeで確かめる")
        (part / "data/build.json").write_text(json.dumps(dict(title=title, version=version, engine=info["engine"], share=not blocked, assets=ranked), ensure_ascii=False, indent=1), "utf8")
        r = dict(ok=True, app=str(final / f"{name}.exe"), title=title, version=version, mb=round(_size(part) / 1e6, 1), files=sum(p.is_file() for p in part.rglob("*")),
                 stages=tested, share=dict(ok=not blocked, blocked=ranked["deny"], ask=ranked["review_required"] + ranked["unclassified"]), notes=swapped,
                 rehearsal_reused=all(x[2] for x in runs.values()))
        outputs.publish(part, r, lambda z: _write_zip(part, name, z))
        done("置く")
        r["seconds"], r["steps"] = round(time.perf_counter() - began, 1), steps
        return r
    finally:
        outputs.cleanup_part(part, owner)
