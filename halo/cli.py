# Copyright (c) 2026 Lida
"""LidaHaloEngine の入口。設計値（project.json）を読み、結果を JSON で標準出力に返す。"""
import argparse, contextlib, json, os, shutil, subprocess, sys, time
from pathlib import Path
from . import __version__
from .core.geom import ROOT
from .spec import SpecError, describe, normalize, validate_edits


def _read_project(project):
    p = Path(project).resolve(); p = p / "project.json" if p.is_dir() else p
    if not p.is_file(): raise SpecError(f"{p} がありません。python -m halo new <フォルダ> で作れます")
    data = p.read_bytes()
    return p, data, normalize(json.loads(data.decode("utf8")))


def load(project):
    p, _, spec = _read_project(project)
    return p.parent, spec


def person(spec):
    if not spec["character"]: raise SpecError("project.json に character がありません")
    return spec


def write(p, r): p.parent.mkdir(parents=True, exist_ok=True); p.write_text(json.dumps(r, ensure_ascii=False, indent=1, default=str), "utf8"); return str(p)


def _check_build_tools():
    vsw = Path(os.environ.get("ProgramFiles(x86)", r"C:\Program Files (x86)")) / r"Microsoft Visual Studio\Installer\vswhere.exe"
    if not vsw.is_file(): return dict(ok=False, error="vswhere.exe が見つかりません")
    try:
        out = subprocess.run([str(vsw), "-latest", "-products", "*", "-requires", "Microsoft.VisualStudio.Component.VC.Tools.x86.x64", "-property", "installationPath"], capture_output=True, text=True, timeout=10)
        path = (out.stdout or "").strip()
        if path: return dict(ok=True, path=path)
        return dict(ok=False, error="Visual Studio C++ Build Tools が見つかりません")
    except Exception as e:
        return dict(ok=False, error=str(e))


def _check_py_module(mod_name, dist_name=None):
    import importlib.metadata, importlib.util
    if importlib.util.find_spec(mod_name) is None:
        return dict(ok=False, error=f"{mod_name} が見つかりません")
    try:
        ver = importlib.metadata.version(dist_name or mod_name)
        return dict(ok=True, version=ver)
    except Exception:
        return dict(ok=True)


def _profile_summary(lib_checks, names):
    sub = {k: lib_checks[k] for k in names}
    avail = [k for k in names if sub[k].get("ok")]
    miss = [k for k in names if not sub[k].get("ok")]
    return dict(ok=not miss, ready=not miss, required=list(names), available=avail, missing=miss, checks=sub)


def _i18n():
    try:
        from . import i18n as _m
        return _m
    except Exception:
        return None


def _t(ja, en, zh=None):
    m = _i18n()
    if m is not None and hasattr(m, "t"):
        return m.t(ja, en=en, zh=zh)
    return ja


def _extract_lang_flag(argv):
    """Apply --lang en|ja|zh before building parsers so --help is localized immediately."""
    items = list(sys.argv[1:] if argv is None else argv)
    lang = None
    for i, tok in enumerate(items):
        if tok == "--":
            break
        if tok == "--lang" and i + 1 < len(items):
            lang = items[i + 1]
        elif tok.startswith("--lang="):
            lang = tok.split("=", 1)[1]
    if lang is not None:
        m = _i18n()
        if m is not None:
            norm = m.normalize_lang(lang) if hasattr(m, "normalize_lang") else lang
            if norm in getattr(m, "ACTIVE_LANGS", ("en", "ja", "zh")):
                m.set_lang(norm, persist=False)


def cmd_lang(a):
    """現在の表示言語を表示または切り替える"""
    from . import i18n as _m
    if a.code:
        cur = _m.set_lang(a.code, persist=a.save)
        return dict(
            lang=cur,
            saved=bool(a.save),
            active_langs=list(_m.ACTIVE_LANGS),
            planned_langs=list(_m.PLANNED_LANGS),
            config_path=str(_m.config_path()),
        )
    cur = _m.get_lang()
    return dict(
        lang=cur,
        label=_m.lang_label(cur),
        active_langs=list(_m.ACTIVE_LANGS),
        planned_langs=list(_m.PLANNED_LANGS),
        config_path=str(_m.config_path()),
    )


def cmd_version(a):
    """4桁バージョン情報と運用ルールをJSONで返す"""
    from . import version as _ver
    return _ver.info()


def cmd_license(a):
    """商用ライセンスパッチの適用状態、FANBOX購入案内、Tripo提携案内を返す"""
    from . import license as _lic
    return _lic.status()


def cmd_release_gate(a):
    """初版リリース直前総合ゲート（技術自動検証＋手動ブロッカー検知）をJSONで返す"""
    from . import release_gate
    res = release_gate.evaluate(run_tests=a.run_tests)
    if a.strict and not res["ready_for_public_release"]:
        res["ok"] = False
    return res


def cmd_profile(a):
    """PC環境プロファイルと外部ツール導入案内（14件）をJSONで返す"""
    from .core import profile
    if a.reset:
        return dict(ok=True, reset=profile.reset(), path=str(profile.CACHE_PATH))
    prof = profile.load(
        refresh=a.refresh,
        save=not a.no_save,
        priority=a.priority,
        non_gpl=True if a.non_gpl else None,
    )
    if a.env:
        return profile.env_overrides(prof)
    if a.install_guide:
        return dict(
            tier=prof["tier"],
            recommended_installs=prof.get("recommended_installs", []),
            install_guide=prof.get("install_guide", []),
        )
    return prof


def cmd_sim_policy(a):
    """4層シミュレーション最適化方針とキャラ物理スタイルをJSONで返す"""
    from .core import sim_policy
    if a.list_styles:
        return dict(styles=sim_policy.CHARACTER_STYLES)
    prof = None
    if a.tier:
        prof = dict(tier=a.tier, hardware={}, tools={})
    return sim_policy.resolve(
        mode=a.mode,
        purpose=a.purpose,
        style=a.style,
        distance_m=a.distance,
        visible=not a.hidden,
        profile=prof,
    )


def cmd_test(a):
    """試験をまとめて回す（halo/regress.py）"""
    from . import regress
    if a.list:
        return dict(ok=True, tests=regress.table(first_release=a.first_release))
    return regress.go(a.names, a.area, a.all, a.jobs, first_release=a.first_release)


def cmd_doctor(a):
    from . import doctor
    only, run = getattr(a, "only", None), getattr(a, "run", False)
    survey = doctor.survey(only, run)
    if only:    # 選んだ機能だけの合否
        return dict(ok=all(r["ok"] for r in survey["features"]), engine=__version__, **survey)
    from .geo import installed_files
    from .core.geom import dll
    from .core import gpu
    from .film import video
    checks, errors, missing = {}, {}, []
    windows = sys.platform == "win32"
    try:
        d = dll(); checks["dll"] = dict(ok=True, path=d._name)
    except Exception as e:
        checks["dll"] = dict(ok=False, error=str(e)); errors["dll"] = str(e); missing.append("dll")
    # 起動試験の失敗も反映し、確認済みの描画器をもう一度開かない。
    features = {f["key"]: f for f in survey["features"]}
    render, movie = features["render"], features["movie"]
    try:
        if not render["ok"]:
            raise RuntimeError(render["reason"])
        if windows and not run:
            # Windows の簡易調査は本体DLLだけ。SDL指定時も実際の描画器を確かめる。
            from .core.render import Renderer
            Renderer()
        checks["renderer"] = dict(ok=True, backend="SDL_GPU" if gpu.wanted() else "Direct3D 11",
                                  tested=render["tested"] or windows)
    except Exception as e:
        checks["renderer"] = dict(ok=False, error=str(e)); errors["renderer"] = str(e); missing.append("renderer")
    try:
        ff = video.ffmpeg(); checks["ffmpeg"] = dict(ok=True, path=ff)
    except Exception as e:
        checks["ffmpeg"] = dict(ok=False, error=str(e)); errors["ffmpeg"] = str(e); missing.append("ffmpeg")
    try:
        fp = video.ffprobe() if hasattr(video, "ffprobe") else shutil.which("ffprobe")
        if fp: checks["ffprobe"] = dict(ok=True, path=fp)
        else: checks["ffprobe"] = dict(ok=False, error="ffprobe が見つかりません")
    except Exception as e:
        checks["ffprobe"] = dict(ok=False, error=str(e))
    if not checks["ffprobe"]["ok"]:
        errors["ffprobe"] = checks["ffprobe"]["error"]
        missing.append("ffprobe")
    # ffmpeg が見つかっても、実際の書き出し・読戻しに失敗したら準備済みにはしない。
    if not movie["ok"] and checks["ffmpeg"]["ok"] and checks["ffprobe"]["ok"]:
        errors["movie"] = movie["reason"]
    bases = sorted(p.parent.name for p in (ROOT / "assets/base").glob("*/base.json"))
    motions = len(list((ROOT / "assets/motions").glob("[KMPS][0-9]*.json")))
    checks["build_tools"] = _check_build_tools()
    # DEC-06: 3層依存プロファイル診断（既存トップレベルは後方互換維持）
    lib_checks = dict(
        dll=checks["dll"],
        renderer=checks["renderer"],
        numpy=_check_py_module("numpy"),
        scipy=_check_py_module("scipy"),
        PIL=_check_py_module("PIL", "Pillow"),
        cv2=_check_py_module("cv2", "opencv-python"),
        torch=_check_py_module("torch"),
        ffmpeg=checks["ffmpeg"],
        ffprobe=checks["ffprobe"],
        msvc=checks["build_tools"],
        markdown_it=_check_py_module("markdown_it", "markdown-it-py"),
    )
    profiles = dict(
        runtime_min=_profile_summary(lib_checks, ("dll", "renderer", "numpy", "scipy", "PIL")),
        creation_media=_profile_summary(lib_checks, ("cv2", "torch", "ffmpeg", "ffprobe")),
        dev_wiki=_profile_summary(lib_checks, ("msvc", "markdown_it")),
    )
    render_ready = checks["dll"]["ok"] and checks["renderer"]["ok"]
    movie_ready = render_ready and checks["ffmpeg"]["ok"] and checks["ffprobe"]["ok"] and movie["ok"]
    r = dict(
        ok=not missing and movie["ok"],
        engine=__version__,
        renderer=checks["renderer"].get("backend"),
        ffmpeg=checks["ffmpeg"].get("path"),
        ffprobe=checks["ffprobe"].get("path"),
        bases=bases,
        motions=motions,
        ready=dict(render=render_ready, movie=movie_ready),
        missing=missing,
        checks=checks,
        profiles=profiles,
        optional_geometry_files={k: v and windows for k, v in installed_files().items()},   # 同梱は Windows 用
        **survey,
    )
    if run and (failed := [r["key"] for r in survey["features"] if r["core"] and not r["ok"]]):
        r["ok"] = False; errors["features"] = "・".join(failed) + " が使えません"
    if errors: r["error"] = "; ".join(f"{k}: {v}" for k, v in errors.items())
    return r


def cmd_landscape(a):
    from .core import projects as _projects
    from .world.landscape import KINDS,project
    names=KINDS if a.kind=="all" else (a.kind,)
    plan=None
    if getattr(a,"plan",None):
        if len(names)!=1:raise SpecError("--plan は自然環境を1種類選んで指定してください")
        plan=json.loads(Path(a.plan).read_text("utf-8-sig"))
        if not isinstance(plan,dict):raise SpecError("--plan はオブジェクトで指定してください")
    try:
        out_root=_projects.resolve_new_project_dir(a.out)
    except ValueError as exc:
        raise SpecError(str(exc)) from exc
    jobs={out_root/k/"project.json":project(k,a.seed,a.density,a.time,not a.cpu,a.style,a.playable,plan) for k in names}
    from .acoustics.river import design
    audio={out_root/k/"sound.json":design(a.seed,k) for k in names}
    for path in (*jobs,*audio):
        if path.exists(): raise SpecError(f"{path} はもうあります。別の --out を指定してください")
    result=dict(projects=[write(p,v) for p,v in jobs.items()])
    if audio:result["sounds"]=[write(p,v) for p,v in audio.items()]
    return result


def cmd_new(a):
    from .core import projects as _projects
    try:
        d = _projects.resolve_new_project_dir(a.folder)
    except ValueError as exc:
        raise SpecError(str(exc)) from exc
    f = d / "project.json"
    if f.exists(): raise SpecError(f"{f} はもうあります")
    d.mkdir(parents=True, exist_ok=True); shutil.copyfile(ROOT / "projects/sample/project.json", f)
    from .joints import begin
    return dict(created=str(f), project_dir=str(d), 曲がり方=begin(d))


def cmd_guide(a):
    from . import guide
    return guide.run(a.topic, a.example, a.out)


def cmd_params(a):
    from . import world
    if a.world: print(world.describe()); return None
    print(describe()); print("\nワールドの部品ごとの項目: python -m halo params --world\n場所の名前: " + "、".join(world.PLACES))
    from .film import sakuga
    print(sakuga.describe()); return None


def cmd_review(a):
    folder, spec = load(a.project); from . import stage
    names = a.expression
    if names == ["all"]: names = list(stage.EXPRESSIONS)
    if names and set(names) - stage.EXPRESSIONS.keys():
        raise SpecError("review --expression: " + ", ".join(stage.EXPRESSIONS) + " または all を指定してください")
    out = Path(a.out or folder / "review")
    if a.reference and not a.inspect:
        raise SpecError("--reference は --inspect と一緒に使ってください")
    if a.inspect:
        from .face.compare import references, analyze
        if not names: raise SpecError("--inspect には --expression 表情名 が必要です")
        refs = references(a.reference, names, out)
    t = time.time(); s = stage.Stage(person(spec), folder, world=False)
    images = stage.review(s, out, names)
    extra = {}
    if a.inspect:
        extra["部位照合"] = {name: analyze(folder, images[name + "_toon"], name, refs) for name in dict.fromkeys(names)}
    return dict(images=images, notes=s.base.notes, seconds=round(time.time() - t, 1), **extra)


def cmd_check(a):
    """形・重み・貫通。--fast は動かす前だけ、--images で図も書く（全部で1分前後）"""
    from . import move, person as figure, stage
    from .quality import inspect, simulation
    folder, spec = load(a.project)
    target = getattr(a, "target", "film")
    st = stage.Stage(person(spec), folder, world=False, plan_only=True, model_target=target)
    bindings = simulation.inspect(st, target)
    from .quality.report import intended
    openings = intended(st.actor / "openings.json")
    b = figure.unlit(st.base)
    t = time.time()
    out = folder.resolve() / ("check" if target == "film" else "check_game")
    def correct(rig, D):   # 描くときと同じ補正：素体の補正と、動きの側が持つひざの補正
        w = dict(b.drive(D)); [w.setdefault(k, v) for k, v in move.knee_keys(move.knee_angles(rig, D)).items() if k in b.face.keys]; return w
    scope = "mesh" if a.fast else "full"
    images = a.fast if a.images is None else a.images
    from .regress import busy
    with contextlib.redirect_stdout(sys.stderr): r = inspect(b, out=out, simulation=bindings, openings=openings, level=scope, images=images, workers=10 if busy() < .5 else 6, correct=correct, not_expressions=["AFXF_*", "Hip_*", "Pose.*"], **({} if a.fast else dict(singles=False)))
    names = [q["name"] for q in (r["check"] or {}).get("poses") or []]; pose = lambda v: names[v] if isinstance(v, int) and 0 <= v < len(names) else str(v)
    return dict(ok=r["ok"], checked=True, scope=scope, simulation=bindings, minimum=r["check"]["summary"]["minimum"],
                quality=r["quality"], notes=b.notes, not_broken=r["ok"],
                failed=[{k: x.get(k) for k in ("id", "name", "value", "unit", "limit", "cause")} | dict(parts=sorted({str(w["part"]) for w in x["where"] or [] if w.get("part")}), poses=sorted({pose(w["pose"]) for w in x["where"] or [] if w.get("pose") is not None})) for x in r["failed"]],
                look_at=[x["name"] for x in r["to_see"]], not_tested=[x["name"] for x in r["not_tested"]] + (["姿勢", "表情"] if a.fast else []),
                set_aside=[dict(part=q["part"], why=q["why"]) for i in (r["check"] or {}).get("items") or [] if i["id"] == "X08" for q in i["overlays"]],      # わざと重ねた面として、形の検査から外した部品
                images=r["images"], report=str(out / "result.json"), seconds=round(time.time() - t, 1))


def cmd_compare(a):
    folder, spec = load(a.project); from . import stage; from .sheet import compare
    s = stage.Stage(person(spec), folder, world=False); m, mm, pt = stage.silhouette(s, a.view, a.part); out = folder / "compare"; out.mkdir(exist_ok=True); return compare(m, mm, pt, a.reference, out / f"{a.view}_overlay.png", Path(a.landmarks) if a.landmarks else None)


def cmd_render(a):
    folder, spec = load(a.project); from . import drawn; from .core.render import save
    q = [x for x in spec["stills"] if not a.only or x["name"] == a.only]
    if not q: raise SpecError(f"stills に {a.only or '1枚も'} がありません")
    t = time.time(); s = drawn.Stage(spec, folder); out = folder / "renders"; out.mkdir(exist_ok=True); r = {}
    for x in q: save(out / f"{x['name']}.png", s.still(x)); r[x["name"]] = str(out / f"{x['name']}.png")
    return dict(images=r, notes=s.base.notes if s.base else [], world_notes=s.world.notes, seconds=round(time.time() - t, 1))


MOVES = {"walk": {"speed": 1.1}, "run": {"speed": 2.8}, "turn": {}, "jump": {}, "spin": {}, "idle": {}}


def motion_status(shots):
    if not shots: return {}
    results = {s.get("result") for s in shots}
    result = next((v for v in ("不合格", "注意") if v in results), "合格" if results == {"合格"} else "未確認")
    return dict(ok=result == "合格", checked=True, scope="motion", result=result)


def cmd_motion(a):
    """動きの検証画面。動きを指定しなければ、プロジェクトの動画のカットを使う"""
    from . import stage
    from .move import panel
    d, sp = load(a.project); person(sp); todo = [dict(name=k, motion=dict(type=k, **MOVES[k], **({"speed": a.speed} if a.speed and k in ("walk", "run") else {}))) for k in a.type or []] + [dict(name=k, motion=k) for k in a.clip or []]
    if a.speed and not set(a.type or []) & {"walk", "run"}: raise SpecError("--speed は --type walk か run と一緒に使ってください")
    if not todo: todo = [{k: v for k, v in q.items() if k in ("name", "motion", "seconds", "turn")} for q in (sp["movie"] or {}).get("shots", [])]
    if not todo: raise SpecError("--type か --clip で動きを指定してください（このプロジェクトには動画のカットがありません）")
    out = d / "motion"; out.mkdir(exist_ok=True); R = []
    with contextlib.redirect_stdout(sys.stderr):
        st = stage.Stage(sp, d, world=False)
        for i, q in enumerate(todo):
            q = dict(q, name=q.get("name") or f"{i + 1:02d}", seconds=a.seconds or q.get("seconds", 3.)); r = panel.make(st, st.plan([q], 24, (640, 640)), out / str(q["name"]), movie=not a.no_movie, at=a.at, step=a.step, yaw=a.yaw); R.append(dict(name=q["name"], images=[str(x) for x in r["images"]], movie=r["movie"] and str(r["movie"]), **{"check": r["shots"][0]}))
    return dict(shots=R, **motion_status([x["check"] for x in R]))


@contextlib.contextmanager
def _movie_staging(folder, out):
    """後から増えたファイルや、書き終えてから別保存された版を残す。"""
    from tempfile import mkdtemp
    from .portable import _clean_staging
    staging = Path(mkdtemp(dir=folder, prefix=".halo-movie-"))
    generated = {}
    audio = staging / out.name if out is not None else None

    def clean():
        if staging.is_symlink() or (hasattr(staging, "is_junction") and staging.is_junction()):
            return False
        if audio is not None and os.path.lexists(audio):
            if hasattr(audio, "is_junction") and audio.is_junction():
                return False
            _clean_staging(audio, {p: v for p, v in generated.items() if p.parent == audio})
        return _clean_staging(staging, {p: v for p, v in generated.items() if p.parent == staging})

    try:
        yield staging, generated
    except BaseException as e:
        if not clean():
            raise OSError(f"動画の書き出しを中断しました。作業先に残したファイルを確認してください（{staging}）。{e}") from e
        raise
    if not clean():
        raise OSError(f"動画の書き出しは完了しましたが、作業先にファイルが残っています（{staging}）")


def cmd_movie(a):
    from . import film, drawn
    from .file_move import move_new
    from .portable import _output_state, _path_key, _publish, _write_new
    from .acoustics import BUSES, load as audio_design

    source, raw, spec = _read_project(a.project)
    if not spec.get("movie"): raise SpecError("project.json に movie がありません")
    folder = source.parent
    draft = a.step > 1 or a.scale < 100
    movie = folder / ("movie_draft.mp4" if draft else "movie.mp4")
    board, report = folder / "storyboard.png", folder / "motion.json"
    # 作品・門の行き先は project.json 以外の名前でも開ける。
    sources = {source: raw}
    sound = folder / "sound.json"
    if sound.is_file():
        sources[sound] = sound.read_bytes()
    inputs = {_path_key(p) for p in sources}
    for portal in (spec.get("game") or {}).get("portals", ()):
        if portal["target"]:
            inputs.add(_path_key(folder / portal["target"]))
    audio = spec["movie"].get("audio")
    for track in audio if isinstance(audio, list) else [audio]:
        name = track.get("path") if isinstance(track, dict) else track
        if isinstance(name, str) and name:
            inputs.add(_path_key(folder / name))
            if not isinstance(audio, str):
                inputs.add(_path_key(Path(name)))
    # Stage.movie が音響を書き出す場合だけ、本番・下見に対応する出力を調べる。
    cfg = audio_design(folder)
    out = movie.with_suffix(".audio") if cfg and cfg["movie"] else None
    audio_files = []
    if out is not None:
        audio_files.append(out / "audio.json")
        audio_files.extend(out / (bus + ".wav") for bus in (*BUSES, "mix"))
    files = [*audio_files, board, report, movie]

    def check_inputs():
        # Stage.movie は sound.json を再読込する。途中で追加・有効化された場合も止める。
        if source.read_bytes() != raw or (sound.read_bytes() if sound.is_file() else None) != sources.get(sound):
            raise SpecError("準備中または書き出し中に作品か音響の設計が変更されました。再度書き出してください")
        if out is None:
            return
        if out.is_symlink() or (hasattr(out, "is_junction") and out.is_junction()):
            raise SpecError(f"音響の出力先にリンクは使えません: {out}")

    check_inputs()
    for dest in files:
        if _path_key(dest) in inputs:
            raise SpecError(f"動画の出力先が作品の入力と重複しています: {dest}")
    previous = {dest: _output_state(dest) for dest in files}
    t = time.time()
    film.video.preflight(spec["movie"], a.scale / 100, a.step)
    s = drawn.Stage(spec, folder)
    check_inputs()
    for dest, before in previous.items():
        if _output_state(dest) != before:
            raise SpecError(f"準備中に動画の出力先が変更されました: {dest}")
    # 音響と動画も仮の場所で完成させる。最後のMP4まで置けなければ全体を戻す。
    with _movie_staging(folder, out) as (staging, generated):
        video = staging / movie.name
        # 作成が失敗した場合、同名のファイルが自分の出力とは限らない。
        r, P = s.movie(video, a.scale / 100, a.step)
        generated[video] = _output_state(video)
        r["movie"] = str(movie)
        small = tuple(int(x * 360 / P.size[0] / 2) * 2 for x in P.size)
        m = r.pop("motion")
        if out is not None:
            # _publish はファイル名で探す。音声は報告内の参照も確定後の場所にする。
            audio_dir = staging / out.name
            if audio_dir.is_symlink() or (hasattr(audio_dir, "is_junction") and audio_dir.is_junction()):
                raise SpecError(f"音響の作業先にリンクは使えません: {audio_dir}")
            for dest in audio_files:
                src = audio_dir / dest.name
                generated[src] = _output_state(src)
            for dest in audio_files:
                src, dst = audio_dir / dest.name, staging / dest.name
                move_new(src, dst)
                moved = _output_state(dst)
                if moved is None or generated[src] is None or moved[:-1] != generated[src][:-1]:
                    raise SpecError(f"移動中に音響の出力が変更されました: {dst}")
                generated[dst] = moved
            m["audio"].update(wav=str(out / "mix.wav"), report=str(out / "audio.json"))
        q = [dict(shot=x["shot"], motion=x["motion"], ok=x["ok"], result=x.get("result"),
                  result_note=x.get("result_note"), issues=x["issues"]) for x in m.get("shots", [])]
        preview = staging / board.name
        if _output_state(preview) is not None:
            raise SpecError(f"絵コンテの作業先に別の保存があります: {preview}")
        film.storyboard(preview, P.shots, P.cams, lambda f: s.draw(P, f, small), title=spec["name"])
        generated[preview] = _output_state(preview)
        details = staging / report.name
        text = json.dumps(m, ensure_ascii=False, indent=1, default=str)
        data = text.replace("\n", os.linesep).encode("utf8")
        generated[details] = _write_new(details, lambda stream: stream.write(data), len(data))
        check_inputs()
        created = False
        if out is not None and not out.exists():
            out.mkdir()
            created = True
        try:
            _publish(staging, previous, sources, generated)
        except BaseException:
            if created:
                try:
                    out.rmdir()
                except OSError:
                    pass  # 別の操作で追加されたファイルは残す。
            raise
    r["notes"] = (s.base.notes if s.base else []) + r["notes"]
    return r | motion_status(q) | dict(storyboard=str(board), physics=q, non_commercial=m.get("non_commercial", []),
                                       motion_report=str(report), world_notes=s.world.notes, seconds=round(time.time() - t, 1))


def cmd_window(a):
    from .window import check
    return dict(ok=True, **check(a.seconds, a.shot))


def cmd_play(a):
    """窓に出して歩き回る。操作は halo/play.py の先頭"""
    folder, _ = load(a.project)
    from . import play, graphics
    if bool(a.peer) != bool(a.peers):
        raise ValueError("複数人の操作では --peer と --peers を一緒に指定してください")
    cfg, path = graphics.options(a, folder)
    print(play.__doc__, file=sys.stderr)
    return play.run(a.project, display=cfg, settings_path=path, stats=a.stats, control=a.control, resume=a.resume, window=a.window,
                    save_display=a.save_display or a.reset_display,
                    network=dict(peer=a.peer, peers=a.peers, host=a.host, port=a.port)
                    if a.peer or a.peers else None)


def cmd_shape(a):
    """body.json の寸法から素体を作る"""
    from . import body
    return dict(素体=body.shape_file(a.project, a.rough))


def cmd_maps(a):
    """モデルを組む前に参考シート一式を検査。見た目の採否とは分ける。"""
    from . import maps
    r = maps.check(a.sheet)
    print(maps.text(r), file=sys.stderr)
    ok = not r["missing"] and all(not v["要確認"] for v in r["views"].values())
    return dict(ok=ok, checked=True, scope="REF", result="位置は範囲内" if ok else "要確認", **r)


def cmd_see(a):
    """設定画と3Dを重ねて見る（halo/see.py）"""
    from . import see
    from .sew.desk import Sewing
    see.Board = Sewing      # 重ね見には、いつも直し（edits.json・sew.json）を当てた形を出す
    if a.keep: see.keep(see.Board(a.project, a.part, base=a.base)); return dict(終わり=True)
    num = lambda t, f: [f(x) for x in t.split(",")] if t else None
    if a.stop: return see.ask(a.project, "stop")
    if a.ask: return see.ask(a.project, dict(sheet=a.ask, views=num(a.views, int), mode=a.mode, zoom=num(a.zoom, float), size=a.size, look="clay" if a.clay else None, fix=not a.no_fix, reload=a.reload, person=a.part, base=a.base, out=a.out))
    print(see.__doc__, file=sys.stderr); return see.window(a.project, a.part, tuple(a.size or (1280, 900)), base=a.base)


def cmd_sew(a):
    """布とひだを直して、設定画と並べて見る（halo/sew）"""
    if a.styles is not None:
        from .sew import styles
        return styles.report(a.styles)
    if not a.project: raise ValueError("作品のフォルダを書いてください（例 projects/lida）。服の見本の一覧は --styles です")
    if a.style:
        from .sew import styles
        return dict(着せた服=a.style, 部品=styles.put(a.project, a.style), 次=f"python -m halo notes {a.project} --build で組み直すと、図と動画に出ます")
    from . import see
    from .sew import desk
    if a.sway is not None:
        from .sew import moves
        return moves.report(a.project, a.sway, a.out)
    if a.thin:
        from .sew import thin
        return thin.report(a.project, a.out)
    see.Board = desk.Sewing; num = lambda x, t: [t(v) for v in x.split(",")] if x else None; q = dict(do=[json.loads(t) for t in a.do or []], undo=a.undo, list=a.list, part=a.part, views=num(a.views, int), zoom=num(a.zoom, float), size=a.size, sheet=a.sheet, out=a.out, renew=a.renew, bend=a.bend, check=a.check)
    if a.line:
        if a.inspect: raise ValueError("--line と --inspect は別々に指定してください")
        q["lines"] = a.line
    if a.inspect:
        q["inspect"] = True
    return see.ask(a.project, dict(sew={k: v for k, v in q.items() if v}))


def cmd_hair(a):
    """髪を1本ずつ直して、設定画と並べて見る（halo/hair）"""
    if getattr(a, "ways", False):
        from .hair import ways
        return ways.guide(a.project)
    if a.way:
        from .hair import ways
        a.way = ways.norm(a.way)
        if not a.style and a.way not in ways.GUIDE: raise ValueError(f"--way {a.way} は、--style 名前 と一緒に使います。今の髪を結ぶ・下ろすのは --arrange、方式を替えるのは --way 固定 か --way VHBM です")
    if a.styles is not None:
        from .hair import styles
        return styles.report(a.styles, a.project, a.out)
    if a.learn:
        from .hair import learn
        try: pal = json.loads(a.palette) if a.palette else None
        except ValueError: raise ValueError('--palette は \'{"後ろ髪":["#663300"]}\' のような JSON で書いてください') from None
        num = lambda t, f, n, w: (lambda x: x if len(x) == n else (_ for _ in ()).throw(ValueError(w)))([f(v) for v in t.split(",")]) if t else None
        return learn.run(a.learn, a.art, a.parts, a.color, num(a.views, lambda v: None if v.strip() in ("-", "") else int(v), 4, "--views は 正面,斜め,真横,真後ろ の4つです（斜めが無ければ 0,-,1,2）"), pal, num(a.marks, float, 3, "--marks は 目,あご,鼻 の3つです（コマの中の割合 0〜1）"), cols=a.cols, picture=a.grid, seeds=a.seeds, bald=a.bald)
    if a.grid or a.art: raise ValueError("--art と --grid は、--learn 名前 と一緒に使います")
    if not a.project: raise ValueError("作品のフォルダを書いてください（例 projects/lida）。髪型の見本の一覧は --styles です")
    if a.versions or a.use or a.keep_as or a.compare or a.note is not None or a.build:
        from .hair import versions
        return versions.run(a.project, a.use, a.keep_as, a.note, a.compare, a.out, a.build)
    if a.arrange is not None:
        from .hair import arrange, versions
        if a.arrange in ("", "一覧"): return versions.arranged(a.project, a.out)
        if a.out: return versions.arranged(a.project, a.out, [a.arrange])
        a.do = [json.dumps(dict(op="arrange", style=a.arrange), ensure_ascii=False)] + (a.do or [])
    if a.style:
        from .hair import ways
        r = ways.put(a.project, name=a.style, length=a.length, color=a.color, way=a.way)
        if r: return r
        q = dict(op="style", name=a.style, **({"length": a.length} if a.length else {}), **({"color": a.color} if a.color else {}), **({"way": a.way} if a.way else {})); a.do = [json.dumps(q, ensure_ascii=False)] + (a.do or [])
    elif a.way: a.do = [json.dumps(dict(op="way", to=a.way), ensure_ascii=False)] + (a.do or [])
    if a.sway is not None:
        from .hair import moves
        return moves.report(a.project, a.sway, a.out)
    from . import see
    from .hair import desk
    see.Board, see.PORT = desk.HairDesk, desk.PORT; desk.HairDesk.dress, desk.HairDesk.deco = a.dress, a.deco; num = lambda x, t: [t(v) for v in x.split(",")] if x else None
    if a.keep: see.keep(see.Board(a.project, base=a.base)); return dict(終わり=True)
    if a.stop: return see.ask(a.project, "stop")
    q = dict(do=[json.loads(t) for t in a.do or []], undo=a.undo, list=a.list, pick=a.pick, yaw=a.yaw, pitch=a.pitch, clay=a.clay, see=a.see, views=num(a.views, int), zoom=num(a.zoom, float), size=a.size, check=a.check, around=a.around, whole=a.whole, pair=a.pair, reload="hair" if a.fresh else a.reload, out=a.out)
    if a.inspect:
        if not a.see or a.pick or a.around:
            raise ValueError("--inspect は --see シート名 と使います。--pick・--around は別に指定してください")
        q["inspect"] = True
    return see.ask(a.project, dict(base=a.base, hair={k: v for k, v in q.items() if v}))


def cmd_cloth_action(a):
    """ローカルゲームの定型動作スカートの揺れを事前計算（play.cloth/）"""
    from .overlap import action
    from .play import Game
    action.bake(Game(a.project, (480, 480)), a.motions)
    return {"project": str(a.project), "motions": list(a.motions), "folder": action.FOLDER}


def cmd_cut(a):
    """非破壊カット編集（切り出し・結合・速度・字幕・PiP・MP4書き出し）"""
    from .film import cut_desk
    return cut_desk.run_cli(a)


def cmd_deco(a):
    """羽・冠・宝石・花などの飾り（halo/deco）"""
    from .deco import cmd
    num = lambda x, t: [t(v) for v in x.split(",")] if x else None; return cmd.run(a.project, [json.loads(t) for t in a.do or []], a.undo, a.list, a.see, num(a.views, int), num(a.zoom, float), a.mode, a.size, a.only, a.open, a.worn, num(a.pick, float), a.check, a.one_side, a.out, lines=a.line)


def cmd_edit(a):
    """形を直接直す（halo/edit.py）"""
    from . import edit
    if not (a.do or a.undo or a.clear or a.compare): print(edit.__doc__, file=sys.stderr)
    parsed = [json.loads(t) for t in a.do or []]
    if a.compare:
        from .edit_compare import compare
        return compare(a, parsed)
    if a.preview or a.candidate or a.views or a.zoom or a.out:
        raise SpecError("前後の比較には --compare シート名 を指定してください")
    if parsed:
        validate_edits(parsed, allow_cli=True)
    d = edit.Desk(a.project); done = []
    if a.clear: d.ops.clear(); d._all()
    for _ in range(a.undo): d.undo()
    for q in parsed:
        q = dict(q); op = q.pop("op"); done.append(d.follow(q.pop("views"), **q) if op == "follow" else d.do(op, **q))
    return dict(直した=done, 残した直し=d.save())


def cmd_flow(a):
    """面の流れの参考図（halo/flow.py）"""
    from . import flow
    if not a.project: return dict(絵=flow.standard())
    from .edit import Desk
    d = Desk(a.project); return flow.show(d.shot.b.parts, d.folder / "parts" / "面の流れ.png", a.part or ())


def cmd_model(a):
    """手順の JSON から物を作って描く（halo/poly.py）"""
    from . import flow, poly
    if not a.project or not str(a.project).endswith(".json"): print(poly.__doc__, file=sys.stderr); return dict(操作=sorted([*poly.OPS, "add", "boolean"]))
    L = poly.build(a.project); q = Path(a.project); out = q.parent / f"{q.stem}.png"; r = dict(絵=poly.draw(L, out), 部品=[dict(部品=p.name, 三角=len(p.T)) for p in L])
    if a.flow: r["面の流れ"] = flow.show({p.name: p for p in L}, q.parent / f"{q.stem}_面.png")
    return r


def cmd_measure(a):
    """体の寸法を、設定画・人体の骨格の目安と並べる（halo/measure.py）"""
    from . import measure
    return measure.run(a.project) if a.project else dict(絵=measure.standard())


def cmd_contour(a):
    """体の輪郭のずれを部位と高さごとに出す（halo/contour.py）"""
    from . import contour
    return contour.run(a.project, a.sheet)


def cmd_hand(a):
    """手を、手だけの設定画と同じ向きで並べ、指の長さ・太さの表を返す（halo/hand.py）"""
    if a.move is not None:
        from . import hand_move
        return hand_move.run(a.project, a.move or None, a.figures, a.film)
    from . import hand
    return hand.run(a.project, a.sheet, a.out, a.cells, a.shape, a.nails)


def cmd_skin(a):
    """肌の色を、見本の動画・絵の画面の色と比べる（halo/shade/skin_match.py）"""
    from .shade import skin_match
    return skin_match.run(a.project, a.sources, a.write, a.frames)


def cmd_bodyline(a):
    """服の下の体を、水着の絵の輪郭と比べる（halo/bodyline.py）"""
    from . import bodyline
    return bodyline.run(a.project, a.out)


def cmd_faces(a):
    """表情・口の動き × 向きを並べる。前の版・設定画とも同じ大きさで並べる（halo/face/sheet.py）"""
    from .face import sheet
    if a.outline: return sheet.outline(a.project, (a.base or [None])[0])
    if not a.out: raise SpecError("--out に図の保存先を書いてください（設定画の輪郭を読むだけなら --outline）")
    try: return sheet.run(a.project, a.out, a.mix, a.show, a.yaw, a.pitch, a.wide, a.ring, a.bare, a.base or (), a.before, a.refs)
    except ValueError as e: raise SpecError(str(e)) from None


def cmd_trial(a):
    """値を変えた案を、作品の写しで組んで並べる（halo/trial.py）"""
    from . import trial
    try:
        with contextlib.redirect_stdout(sys.stderr): return trial.run(a.project, a.case, a.out, a.head, a.keep, mix=a.mix or ["なし"], show=a.show, yaw=a.yaw, pitch=a.pitch, wide=a.wide, bare=a.bare, ref=a.refs)
    except ValueError as e: raise SpecError(str(e)) from None


def cmd_tongue(a):
    """舌の形の一覧と、動きの動画（halo/face/tongue.py）"""
    from .face import sheet
    if not (a.out or a.video): raise SpecError("--out（図）か --video（動画）の保存先を書いてください")
    return sheet.tongue(a.project, a.out, a.video, a.base, a.show)


def cmd_overlap(a):
    """布の重なりを計算で解いて、今と比べる（halo/overlap）"""
    from .overlap import cmd
    if a.every < 1: raise ValueError("--every は 1 以上です")
    return cmd.run(a)


def cmd_dressing(a):
    """服を着る・脱ぐ・留める・外す動きを、布の本計算で作る（halo/dressing）"""
    from .dressing import cmd
    return cmd.run(a)


def cmd_zebra(a):
    """面のぼこぼこを、縞の映り込みで見る（halo/zebra.py）"""
    from . import zebra
    return zebra.run(a.project, a.out, a.part, a.z, a.views)


def cmd_figure(a):
    """体つきの比率を設定画と比べる（halo/proportion.py）"""
    from . import proportion
    return proportion.run(a.project, a.out)


def cmd_slope(a):
    """面の傾きを、設定画の法線の絵と高さごとに並べる（halo/slope.py）"""
    from . import slope
    return slope.run(a.project, a.sheet, a.view, a.z, a.at, a.only, a.step, a.out, a.across)


def cmd_relief(a):
    """起伏の見方の参考図（halo/relief.py）"""
    from . import relief
    return dict(絵=relief.lesson())


def cmd_export(a):
    folder, spec = load(a.project); from . import drawn, export      # 場面は動画（render）と同じ drawn.Stage で組む。作画の演出と、歩き・走りの髪と裾の揺れがそろう
    from .dressing import scene as dressing
    worn = bool(a.motion) and dressing.used((spec.get("movie") or {}).get("shots", []))
    if getattr(a, "scene", False):
        if worn: raise SpecError("着脱のカットは、場面の GLB（--scene）には入れられません。--scene を外すと、人物だけの GLB に入ります")
        from . import scene_glb
        s = drawn.Stage(spec, folder, world=True, plan_only=True)
        suffix = "_scene_motion.glb" if a.motion else "_scene.glb"
        info = scene_glb.write(folder / "export" / (spec["name"] + suffix), s, a.motion, a.mode)
        return info | motion_status(info.get("physics", []))
    person(spec)
    if a.motion and not spec.get("movie"): raise SpecError("--motion には movie.shots が必要です")
    if worn:
        from .dressing import glb as dressed
        m = spec["movie"]; s = drawn.Stage(spec, folder, world=False, plan_only=True); plan = s.plan(m["shots"], m["fps"], m["size"]); out = folder / "export"; out.mkdir(exist_ok=True)
        physics = [{k: x.get(k) for k in ("shot", "motion", "result", "issues")} for x in plan.report["shots"]]
        return dressed.write(out / f"{spec['name']}.glb", s, plan, a.mode) | motion_status(physics) | dict(physics=physics, non_commercial=plan.report["non_commercial"])
    s = drawn.Stage(spec, folder, world=False, plan_only=True)
    clips, info = [], dict(non_commercial=[])
    if a.motion:
        m = spec["movie"]
        plan = s.plan(m["shots"], m["fps"], m["size"])
        clips.append(("movie", plan.D, plan.P, m["fps"], plan.w))
        physics = [{k: x.get(k) for k in ("shot", "motion", "result", "issues")} for x in plan.report["shots"]]
        info = motion_status(physics) | dict(physics=physics, non_commercial=plan.report["non_commercial"])
    out = folder / "export"; out.mkdir(exist_ok=True)
    return export.glb(out / f"{spec['name']}.glb", s.base, s.scale, clips, mode=a.mode) | info


def cmd_turn(a):
    from .face import turn
    with contextlib.redirect_stdout(sys.stderr): turn.draw(a.base, a.out, px=a.px, look="clay" if a.clay else "toon", views=turn.RING + turn.TILT if a.tilt else turn.RING)
    f = Path(a.out).resolve(); return dict(ok=True, image=str(f), cameras=str(f.with_suffix(".json")), note="並びと大きさを変えずに清書した絵と、この cameras を fit に渡す")


def cmd_fit(a):
    from .face import turn
    log = []; f = lambda *x: (log.append(x), print(*x, file=sys.stderr))
    if len(a.sheets) % 2: raise SpecError("絵と cameras の json を、組にして並べてください")
    with contextlib.redirect_stdout(sys.stderr): r = turn.refine(a.base, a.name, list(zip(a.sheets[::2], a.sheets[1::2])), log=f)
    return dict(ok=True, base=a.name, views=r["views"], before_mm=r["before"], base_mm=r["base"], fixed_mm=r["fixed"], note="向きごとの輪郭のずれ（二乗平均 mm）。base は素体だけ、fixed は角度の補正あり。見た目は図で確かめる")


def cmd_face(a):
    from . import face
    if Path(a.image).is_dir():
        from .face import craft
        with contextlib.redirect_stdout(sys.stderr): r = craft.craft(a.image, a.name, a.out)
        return dict(ok=True, **r, next=f'project.json の character.base を "{r["base"]}" にすると使えます')
    if not a.name: raise SpecError("絵から作るときは、新しい素体の名前も書いてください")
    with contextlib.redirect_stdout(sys.stderr): r = face.from_image(a.image, a.name, side=a.side, marks=a.marks)
    return dict(base=a.name, report=r, next=f'project.json の character.base を "{a.name}" にすると使えます')


def cmd_build(a):
    from . import recipe
    done, s = recipe.run(a.project, a.only, a.force, log=lambda *x: print(*x, file=sys.stderr)); return dict(steps=done, score={k: dict(平均=v["平均"], 最低=v["最低"]) for k, v in s.items()})


def part_status(report):
    """制作Wiki PART の暫定数値。比較図と目視判定は別途必要。"""
    failures = []
    missing = list(report["無いシート"])
    views = report["views"]
    if not views:
        missing.append("比較する方向")

    def assess(name, value, limit, angle=None):
        if value is None or not (0 <= value <= 100):
            missing.append(f"{name} {angle or ''}".strip())
        elif value < limit:
            failures.append(dict(metric=name, value=value, minimum=limit, view=angle))

    assess("平均", report["平均"], 90)
    regions = set()
    measured = set()
    for v in views:
        for key in ("点", "外形", "線", "色", "面"):
            assess(key, v.get(key), 85 if key == "点" else 80, v["向き"])
        if "顔" in v: assess("顔", v["顔"], 80, v["向き"])      # 目・眉・鼻・口のまわりの線。全体の点とは相殺しない
        for name, overlap in v.get("範囲ごと", {}).items():
            regions.add(name)
            if overlap is not None:  # 小さすぎる領域は他方向で確かめる
                measured.add(name)
                assess("範囲 " + name, overlap, .85, v["向き"])
    missing.extend("範囲 " + name for name in sorted(regions - measured))
    result = "不合格" if failures else "未確認" if missing else "合格"
    return dict(ok=result == "合格", checked=bool(views), scope="part", criterion="PART",
                provisional=True, result=result, failed=failures, missing=missing)


def cmd_orbit(a):
    from . import orbit
    with contextlib.redirect_stdout(sys.stderr): r = orbit.run(a.project, a.out, step=a.step, look=a.look)
    return dict(ok=True, image=str(r), note="上の段が形の補正あり、下の段がなし")


def cmd_part(a):
    from . import part
    r = part.run(a.project, a.name)
    print(part.text(r), file=sys.stderr)
    summary = dict(part=r["part"], 平均=r["平均"], 最低=r["最低"], images=r["images"])
    return summary | part_status(r) if a.judge else summary


def cmd_likeness(a):
    from . import likeness
    with contextlib.redirect_stdout(sys.stderr): r = likeness.run(a.project)
    bad = [f"{c['name']} {n} {v['mm']}mm" for c in r for n, v in c["部位"].items() if v["判定"] == "範囲外"]; st = {c["数値"] for c in r}
    return dict(ok=st == {"範囲内"}, checked=True, scope="likeness", result="不合格" if "範囲外" in st else "未確認" if "未確認" in st else "数値は範囲内・目視は未確認", failed=bad, missing=[f"{c['name']} {n}" for c in r for n in c["判定不能"]], 平均mm={c["name"]: c["平均mm"] for c in r}, images=[str(Path(a.project) / "parts/likeness" / f"{c['name']}.png") for c in r])


def cmd_models(a):
    from .ai import store
    if a.act == "list": return dict(models=store.rows(), home=str(store.home()))
    if not a.id: raise ValueError(f"モデルの名前を書いてください（{', '.join(store.LIST)}）")
    if a.act == "get": return dict(checked=a.accept, scope="model") | store.get(a.id, a.accept, a.src)
    if a.act == "link":
        if not a.folder: raise ValueError("つなぐ先のフォルダを書いてください")
        return dict(checked=False, scope="model") | store.link(a.id, a.folder)
    return dict(checked=a.act == "check", scope="model") | (store.check if a.act == "check" else store.remove)(a.id)


def cmd_act(a):
    from .ai import act
    return act.run(a.recipe, a.pick)


def cmd_join(a):
    from .ai import join
    return join.run(a.recipe)


def cmd_trace(a):
    from .shade import paving
    path = Path(a.out)
    if path.suffix.lower() != ".trace" or path.resolve() == Path(a.image).resolve():
        raise ValueError("入力とは別の .trace を指定してください")
    data, status = paving.trace(a.image,disk=a.cache,use_cache=not a.no_cache,return_status=True)
    path.parent.mkdir(parents=True,exist_ok=True)
    paving.save(path,data)
    return dict(trace=str(path),stones=len(data["stones"]),source=data["source"],bytes=path.stat().st_size,cache=status)


def cmd_bake(a):
    from .shade.bake import export
    options = json.loads(a.options) if a.options else None
    return export(a.source,a.out,a.size,a.seed,a.span,a.plane,a.depth,a.color,options,
                  disk=a.cache,use_cache=not a.no_cache)


def cmd_flicker(a):
    from .flicker import run
    return run(a)


def cmd_estimate(a):
    from .shade.estimate import estimate
    result = estimate(a.image, box=a.box, mask=a.mask, label=a.label, tolerance=a.tolerance, kind=a.kind, separate=a.separate)
    if a.out:
        path = Path(a.out)
        if path.suffix.lower() != ".json" or any(path.resolve() == Path(i).resolve() for i in (a.image, a.mask) if i):
            raise ValueError("--out は入力と別の .json ファイルを指定してください")
        result["report"] = write(path, result)
    return result


def cmd_film_studio(a):
    from .film.studio import open_studio
    open_studio(a.project)
    return dict(ok=True)


def main(argv=None):
    for s in (sys.stdout, sys.stderr): s.reconfigure(encoding="utf8")
    _extract_lang_flag(argv)
    p = argparse.ArgumentParser(
        prog="halo",
        description=_t(
            "LidaHaloEngine — 3Dキャラクター・映像・ワールド統合エンジン",
            "LidaHaloEngine — Standalone 3D Character, Film & World Engine",
            "LidaHaloEngine — 独立 3D 角色・影视・世界一体化引擎",
        ),
    )
    p.add_argument(
        "--lang",
        choices=("en", "ja", "zh"),
        default=None,
        help=_t("表示言語を切り替え（en / ja / zh）", "Override display language (en / ja / zh)", "切换显示语言（en / ja / zh）"),
    )
    q = p.add_subparsers(dest="cmd", required=True)
    commands = {}
    def add(n, f, h, project=True):
        x = q.add_parser(n, help=h); x.set_defaults(f=f)
        commands[n] = (h, x)
        if project: x.add_argument("project")
        return x
    x = add("lang", cmd_lang, _t("表示言語（en / ja / zh）を確認・切替", "Show or switch display language (en / ja / zh)", "查看或切换显示语言（en / ja / zh）"), False)
    x.add_argument("code", nargs="?", choices=("en", "ja", "zh"), help=_t("設定する言語コード（en / ja / zh）", "Language code to set (en / ja / zh)", "要设置的语言代码（en / ja / zh）"))
    x.add_argument("--save", action="store_true", help=_t("ユーザー設定ファイルに保存", "Persist language to user config", "保存到用户配置文件"))
    from . import capabilities as _cap
    _cap.register(add("capabilities", _cap.run, _t("エンジン全13領域の機能・9スタジオ・CLI・収録アセット一覧（AI初回確認用）", "Complete 13-domain capability map, 9 studios, CLI & live inventory (run first)"), False))
    _cap.register(add("features", _cap.run, _t("capabilities の別名", "Alias for capabilities"), False))
    from . import charagen as _charagen
    _charagen.register(add("charagen", _charagen.command, _t("標準素体のみからキャラクターを自動生成（リダ衣装/羽/髪/素体は禁止）", "Procedural character generator (standard bases only; Lida outfit/wings/hair/models blocked)"), False))
    x = add("test", cmd_test, _t("試験をまとめて回す。前の合格から、関わる物が変わった試験だけ。一覧は tests/suite.json", "Run regression tests (changed tests only by default; see tests/suite.json)"), False); x.add_argument("names", nargs="*", help="名前の一部で選ぶ（選んだ物は必ず回す）"); x.add_argument("--area", nargs="+", help="分野で選ぶ"); x.add_argument("--all", action="store_true", help="変わっていない物も回す"); x.add_argument("--jobs", type=int, help="同時に回す数"); x.add_argument("--list", action="store_true", help="一覧と前の結果を見る")
    x.add_argument("--first-release", action="store_true", help="初版の軽量試験を毎回すべて実行。既定は1本ずつ。未実施・既知の不合格も要確認")
    x = add("doctor", cmd_doctor, _t("機能ごとに、このOSで使えるか・理由・直し方を返す", "Check environment, GPU renderer, DLLs, and available features"), False); x.add_argument("--run", action="store_true", help=_t("機能ごとに小さく動かして確かめる（窓は隠し、音は鳴らさない）", "Run lightweight smoke checks for each feature")); x.add_argument("--only", nargs="+", metavar="機能", help="still movie render など。名前は features の key"); add("params", cmd_params, _t("設計値の一覧", "List project specification parameters"), False).add_argument("--world", action="store_true")
    x = add("guide", cmd_guide, "はじめに読む物と、この環境で使える素材・演技の言葉（目安の文書つき）", False); x.add_argument("topic", nargs="?", help="演技 など。省くと一覧"); x.add_argument("--example", help="ガイドの例の名前"); x.add_argument("--out", help="例を書き出すファイル")
    add("new", cmd_new, _t("見本から新しいプロジェクトを作る", "Create a new project from the sample template"), False).add_argument("folder")
    from .lighting import register as register_lighting
    register_lighting(add)
    from .move.humanoid import register as register_humanoid
    register_humanoid(add)
    from .acoustics.command import register as register_audio
    register_audio(add)
    from .modifiers import register as register_modifiers
    register_modifiers(add)
    from .world.landscape import KINDS
    from .world_studio import register as register_world_studio
    register_world_studio(add)
    add("film-studio", cmd_film_studio, _t("映像タイムライン編集スタジオ（カット・のび縮み・スミア・作画演出・字幕・アナログ効果）", "Open Film Studio timeline editor"), False).add_argument("project", nargs="?")
    x=add("landscape",cmd_landscape,"自然環境のプロジェクトをまとめて作る",False)
    x.add_argument("--playable",action="store_true",help="人物と散歩の開始・到着地点を作る")
    x.add_argument("--plan",help="部品、川、視点、散歩経路を加えるJSON")
    x.add_argument("kind",choices=(*KINDS,"all"))
    x.add_argument("--out",required=True)
    x.add_argument("--seed",type=int,default=21)
    x.add_argument("--density",type=float,default=1.)
    x.add_argument("--style",choices=("real","toon"),default="real")
    x.add_argument("--time",choices=("morning","day","evening","night"),default="day")
    x.add_argument("--cpu",action="store_true",help="浅水をCPUで計算")
    add("maps", cmd_maps, "5種の参考シートの有無と位置を検査（カラーのPNGを指定）", False).add_argument("sheet")
    def generation_cache(parser):
        group = parser.add_mutually_exclusive_group()
        group.add_argument("--cache",action="store_true",default=None,help="生成結果をディスクでも再利用")
        group.add_argument("--no-cache",action="store_true",help="生成結果を保存・再利用せず再計算")
    x = add("trace", cmd_trace, "正面からの石畳画像を輪郭・色・粒の .trace に変換", False)
    generation_cache(x)
    x.add_argument("image")
    x.add_argument("--out", required=True)
    x = add("bake", cmd_bake, "材質名・材質JSON・石畳.traceからPBRマップを作る", False)
    generation_cache(x)
    x.add_argument("source")
    x.add_argument("--out", required=True, help="出力フォルダ")
    x.add_argument("--size", type=int, default=1024, help="一辺32〜4096画素")
    x.add_argument("--seed", type=int)
    x.add_argument("--span", type=float, help="断面の一辺 m")
    x.add_argument("--plane", choices=("xy","xz","yz"))
    x.add_argument("--depth", type=float, help="断面に垂直な軸の座標 m")
    x.add_argument("--color", help="#RRGGBB")
    x.add_argument("--options", help="solid の追加設定（JSON）")
    from . import vision
    vision.register(add)
    from . import vfx
    vfx.register(add)
    from . import creature
    creature.register(add)
    from .move import audit
    audit.register(add)
    from .film import output_match
    output_match.register(add)
    from . import motion_studio
    motion_studio.register(add)
    from . import short
    short.register(add)
    x = add("flicker", cmd_flicker, "watch の3コマから一時的な明暗の変化を探す", False)
    x.add_argument("camera", help="python -m halo.watch のカメラJSON")
    x.add_argument("--out", help="候補を示すPNG")
    x = add("estimate", cmd_estimate, "設定画の範囲から色を読み、材質の候補と初期値を返す", False)
    x.add_argument("--separate", action="store_true", help="部品内部の広い明暗差を抑えた材質推定も比較する")
    x.add_argument("image")
    x.add_argument("--box", nargs=4, type=int, metavar=("X", "Y", "幅", "高さ"), help="左上原点の画素。省略時は画像全体")
    x.add_argument("--mask", help="画像と同寸の白黒マスク。白を選択")
    x.add_argument("--label", help="色分けマスクの指定色 #RRGGBB を選択")
    x.add_argument("--tolerance", type=int, default=0, help="指定色の許容差（RGB各成分で±0〜255、既定0）")
    x.add_argument("--kind", help="種類が既知なら指定。cloth leather velvet metal wood rock bark soil terrain snow ice")
    x.add_argument("--out", help="結果を保存する .json のパス")
    x = add("turn", cmd_turn, "素体の頭を16方向に並べた配置図とカメラ（絵を清書してもらう元）", False); x.add_argument("base"); x.add_argument("out"); x.add_argument("--px", type=int, default=1024); x.add_argument("--clay", action="store_true"); x.add_argument("--tilt", action="store_true", help="見上げ・見下ろしも足す")
    x = add("fit", cmd_fit, "清書した絵へ、頭の形と角度の補正を合わせた素体を作る", False); x.add_argument("base"); x.add_argument("name"); x.add_argument("sheets", nargs="+", help="絵 cameras.json の組")
    x = add("face", cmd_face, "作品のフォルダ（回転シートと face/*.json）か、1枚の絵から、新しい素体を作る", False); x.add_argument("image", help="projects/<作品> か 絵.png"); x.add_argument("name", nargs="?", help="フォルダのときの既定は <作品>_face"); x.add_argument("--out", help="フォルダのとき、設定画と並べた図も書く .png"); x.add_argument("--side"); x.add_argument("--marks")
    x = add("orbit", cmd_orbit, "頭のまわりの角度の一覧（形の補正あり・なし）"); x.add_argument("--out"); x.add_argument("--step", type=int, default=15); x.add_argument("--look", default="toon")
    x = add("build", cmd_build, "絵から順に組み立てる（recipe.json。変わった工程だけやり直し、最後に採点）"); x.add_argument("--only", nargs="+", help="この工程だけ（face body fit look hair）"); x.add_argument("--force", action="store_true", help="変わっていなくても作り直す")
    x = add("part", cmd_part, "パーツごとに、シートと同じ向きで比べて採点（どの房が何mmずれているか）")
    x.add_argument("name")
    x.add_argument("--judge", action="store_true", help="制作Wiki PART の暫定数値で検査。未確認・不合格は終了値1")
    add("likeness", cmd_likeness, "元の設定画と3Dの顔を直接比べる（likeness.json。目・鼻・口・あごのずれを mm で返す）")
    x = add("review", cmd_review, "多方向・無地・表情・姿勢の確認図")
    x.add_argument("--expression", nargs="+", help="指定表情の5段階×5方向。例 blink a smile_a_half または all")
    x.add_argument("--inspect", action="store_true", help="表情の目・まゆ・口を同じ向きで照合する")
    x.add_argument("--reference", help="比較元のreviewフォルダ、または表情設定画のJSON")
    x.add_argument("--out", help="確認図の出力フォルダ")
    x = add("check", cmd_check, _t("形・重み・貫通・物理の接続の検査", "Inspect geometry, skin weights, penetration and simulation bindings"))
    x.add_argument("--target", choices=("film", "game"), default="film", help=_t("映像用またはゲーム用の形を検査", "Check the film or game model"))
    x.add_argument("--fast", action="store_true"); x.add_argument("--images", action=argparse.BooleanOptionalAction, help="確認図を出す（--fast は既定で有効）")
    x = add("compare", cmd_compare, "原画との差を測る"); x.add_argument("reference"); x.add_argument("--view", choices=["front", "left", "right", "back"], default="front"); x.add_argument("--part", choices=["all", "head"], default="all"); x.add_argument("--landmarks")
    add("render", cmd_render, _t("静止画", "Render still images from project.json")).add_argument("--only")
    from .layout import register as register_layout
    register_layout(add("layout", None, _t("場面を編集（選択・移動・回転・拡縮・取り消し）", "Edit scene layout (select, move, rotate, scale, undo)")))
    from .notes import register as register_notes
    register_notes(x := add("notes", None, _t("3Dに直接、印とひとことを付ける・AIが指摘を読む", "Open 3D Notes viewer and annotations")))
    from .rehearse.__main__ import main as rehearse
    add("rehearse", lambda a: sys.exit(rehearse(a.rest)), "直した形を動かして、体 → 服の順に確かめ、直す所を返す（全身・限界の姿勢・力と重心。使い方は halo rehearse 作品 -h）", False).add_argument("rest", nargs=argparse.REMAINDER)
    from .expressions import __main__ as expressions
    expressions.register(add("expressions", expressions.command, "表情を動かしたときの崩れを見つけ、直す案を試す（--mend）", False))
    from . import hips
    hips.register(add("hips", hips.command, "股・脚の付け根・お尻を、立ち姿・脚を開いた姿・片脚を上げた姿で測り、図と値の案を出す（--write で outline.json に書く）", False)); x.set_defaults(f=hips.with_marks(x.get_default("f")))
    from .bends import cmd as bends_cmd
    bends_cmd.register(add("bends", bends_cmd.command, "曲げたときの食い込み・伸び・裏返りを、原因つきで一覧にする（--mend で直す案を試す）", False))
    from .mesh import cmd as mesh_cmd
    mesh_cmd.register(add("mesh", mesh_cmd.command, "立ち姿の網目の不具合（重複・穴・裏返り・自己交差など）を一覧にする（--mend で直す案を試す）", False))
    from .body import morph_tool
    morph_tool.register(add("morph", morph_tool.command, _t("体型と胸のつまみ（肉づき・肩幅・くびれ・腰幅・もも・腕・胸など14個）。服と骨も一緒に動く", "Adjust 14 body morph sliders (weight, muscle, hips, waist, bust, etc.) with clothing & bones"), False))
    from . import graphics
    player = add("play", cmd_play, _t("窓に出して歩き回る（保存すると映し直す）", "Open interactive 3D play window"))
    graphics.arguments(player)
    player.add_argument("--control", choices=("legacy","quest"), default="legacy",
                        help="ゲーム進行。従来版 legacy または120Hzの確定イベントを使う試験版 quest")
    player.add_argument("--resume", action="store_true", help="最後の保存（F2）から始める")
    player.add_argument("--peer", help="複数人の3D操作で自分の参加名を指定")
    player.add_argument("--peers", nargs="+", help="ホストと同じ参加者全員の名前")
    player.add_argument("--host", default="127.0.0.1", help="同期ホストのアドレス")
    player.add_argument("--port", type=int, default=47261, help="同期ホストのTCPポート")
    player.add_argument("--window", choices=("native", "sdl"), default="native",
                        help="native は従来の窓。sdl はSDL3の窓（試験版。コントローラーも使える）")
    from . import package
    package.register(add("package", package.command, _t("作品だけを、エンジンもPythonも要らない単体のアプリ（exe）にする", "Package a project into a standalone executable")))
    add("version", cmd_version, _t("4桁バージョン（MAJOR.MINOR.PATCH.BUILD）とルールをJSONで表示", "Show 4-digit version (MAJOR.MINOR.PATCH.BUILD) and rules as JSON"), False)
    add("license", cmd_license, _t("商用ライセンスパッチの適用状態とFANBOX購入案内・Tripo提携案内をJSONで返す", "Show commercial license status, FANBOX purchase link, and Tripo partner offers as JSON"), False)
    x = add("release-gate", cmd_release_gate, "初版リリース直前総合ゲート検査（法的・ライセンス・プロファイル・シム方針・未記入検知）", False)
    x.add_argument("--run-tests", action="store_true", help="主要な回帰試験5本も実行する")
    x.add_argument("--strict", action="store_true", help="未確定の手動ブロッカーが残っていれば不合格扱いにする")
    x = add("profile", cmd_profile, "PC環境プロファイル・推奨ツール選定・外部ツール導入案内（14件）をJSONで返す", False)
    x.add_argument("--tune", "--refresh", dest="refresh", action="store_true", help="キャッシュを無視して再計測・保存する")
    x.add_argument("--priority", choices=("balanced", "speed", "quality"), default="balanced", help="最適化方針")
    x.add_argument("--non-gpl", action="store_true", help="非GPL動画エンコーダのみから選定する")
    x.add_argument("--install-guide", action="store_true", help="外部ツール・任意AIモデルの導入案内14件を返す")
    x.add_argument("--env", action="store_true", help="推奨環境変数の一覧だけを返す")
    x.add_argument("--no-save", action="store_true", help="キャッシュファイルへ保存しない")
    x.add_argument("--reset", action="store_true", help="保存済みPCプロファイルキャッシュを削除する")
    x = add("sim-policy", cmd_sim_policy, "4層シミュレーション最適化方針・キャラ物理スタイル6種をJSONで返す", False)
    x.add_argument("--mode", choices=("auto", "off", "bake", "hybrid", "live"), default="auto", help="シミュレーションモード")
    x.add_argument("--purpose", choices=("modeling", "film", "game"), default="film", help="用途")
    x.add_argument("--style", default="anime_light", help="キャラクター物理スタイル")
    x.add_argument("--tier", choices=("lite", "standard", "high", "ultra"), help="PCティアを明示指定")
    x.add_argument("--distance", type=float, default=0.0, help="カメラ距離 (m)")
    x.add_argument("--hidden", action="store_true", help="画角外として判定")
    x.add_argument("--list-styles", action="store_true", help="キャラ物理スタイル6種の一覧を返す")
    x = add("window", cmd_window, "窓・鍵盤・マウス・コントローラー・文字入力を確かめる画面（SDL3）", False)
    x.add_argument("--seconds", type=float, help="この秒数で閉じる"); x.add_argument("--shot", help="最後の画面をPNGで残す")
    add("shape", cmd_shape, "body.json の寸法から素体を作る（--rough で体だけ、約2秒）").add_argument("--rough", action="store_true")
    x = add("hair", cmd_hair, "髪を1本ずつ直して、設定画と並べて見る", False); x.add_argument("project", nargs="?", help="作品のフォルダ（--styles だけなら省ける）"); x.add_argument("--do", action="append", metavar="JSON", help='例 {"op":"move","id":"前髪 左外","point":4,"by":[4,10,4]}'); x.add_argument("--undo", type=int, default=0, metavar="回数"); x.add_argument("--list", action="store_true", help="束の一覧"); x.add_argument("--pick", metavar="束", help="その束の点の番号と、直す前の形を重ねて見る"); x.add_argument("--yaw", type=float, default=0.); x.add_argument("--pitch", type=float, default=0.); x.add_argument("--clay", action="store_true", help="無地で見る"); x.add_argument("--see", metavar="シート", help="設定画と5種類の絵で並べる"); x.add_argument("--views", help="向き 0,2,…。--learn では、正面,斜め,真横,真後ろ のコマの番号"); x.add_argument("--zoom", metavar="横,縦,広さ"); x.add_argument("--size", type=int, nargs=2); x.add_argument("--around", action="store_true", help="まわりから見る（色と無地）"); x.add_argument("--pair", metavar="シート", help="設定画と3Dだけを大きく並べる（--views・--zoom・--size。速い）"); x.add_argument("--fresh", action="store_true", help="髪のコードと hair.json だけを読み直す（体は組み直さない。速い）"); x.add_argument("--whole", action="store_true", help="全身を4方向から見る"); x.add_argument("--check", action="store_true", help="すき間・根元・突き抜け・面・瞳の隠れ"); x.add_argument("--dress", action="store_true", help="服も出す（組み立てが遅い）"); x.add_argument("--base", metavar="素体", help="作品の素体の代わりに使う（例 elyse_body63）"); x.add_argument("--deco", action="store_true", help="冠・花・羽も出す"); x.add_argument("--styles", nargs="*", metavar="髪型", help="髪型の見本の一覧。--out を付けると、エリースに付けた絵を作る（髪型の名前を書くと、手本の絵と4方向で並べる）"); x.add_argument("--learn", metavar="名前", help="絵から髪型の見本を作る・手順を直して作り直す（書き方は halo/hair/learn.py の先頭）"); x.add_argument("--art", metavar="絵.png", help="--learn の絵。正面・斜め45度・真横・真後ろを横に並べた1枚"); x.add_argument("--seeds", metavar="種.json", help="--learn で、色分けの絵の代わりに、部位の中の点を書いたファイル（halo/hair/seeds.py）"); x.add_argument("--bald", metavar="髪なし.png", help="--learn で、--art と同じ配置の、髪だけを消した絵。髪の厚みを、その人の頭を基準に測る"); x.add_argument("--parts", metavar="色分け.png", help="--learn の色分けの絵（省くと 絵_parts.png）"); x.add_argument("--palette", metavar="JSON", help="--learn の色分けの色が標準と違うとき"); x.add_argument("--cols", type=int, metavar="数", help="--learn の絵の、横に並ぶコマの数（ふつうは自動）"); x.add_argument("--marks", metavar="目,あご,鼻", help="--learn で、目・あごの高さと鼻先を自動で読めないとき"); x.add_argument("--grid", metavar="図.png", help="--learn の絵に、目盛りと、読んだ束の縁を重ねた図"); x.add_argument("--style", metavar="髪型", help="見本から、作品の髪を作る（今の束は全部置き替わる。--undo 1 で戻る）"); x.add_argument("--way", metavar="方式", help="髪の方式。固定（ワイヤーメッシュ方式）か VHBM（結ぶ・ほどくができる）。違いは --ways。--style と一緒に書くと、その方式で見本から作り、--style が無ければ今の髪の方式を替える（見た目は変わらない）。結んだ髪の見本では、結ぶ・下ろす も選べる：固定＝結んだ形をそのまま作る（絵に合わせやすい）、結ぶ＝根元から毛先まで通した束を結ぶ（あとで結び目や尾を変えたり、ほどいたりできる）、下ろす＝同じ束を下ろした形"); x.add_argument("--length", metavar="長さ", help="--style の長さ。目・あご・肩・胸・腰か、頭の中心からの高さ mm（下が負）"); x.add_argument("--color", metavar="#rrggbb", help="--style の髪の色"); x.add_argument("--sway", nargs="*", metavar="動き", help="揺れの骨を付けて動かし、動画と数の表を作る（首振り・うなずき・おじぎ・歩く・走る・振り向く・風・立つ。省くと全部）。保存した人物（halo notes --build）を使う"); x.add_argument("--reload", action="store_true"); x.add_argument("--keep", action="store_true", help="組み立てたまま待つ"); x.add_argument("--stop", action="store_true"); x.add_argument("--out")
    x.add_argument("--inspect", action="store_true", help="5種の設定画と比較し、部品別の確認候補を図とJSONに保存")
    x.add_argument("--ways", action="store_true", help="髪の2つの方式（ワイヤーメッシュ方式・VHBM）のメリット・デメリットと選び方。作品を書くと、今の髪がどちらか・作れる髪型も出す")
    x.add_argument("--arrange", nargs="?", const="", metavar="髪型", help="今の髪を結ぶ・丸める・下ろす（ポニーテール・ツインテール・低い結び・お団子・下ろす）。名前を書かないか「一覧」で作れる髪型。--out 図.png を付けると、作品を変えずに着せ替えた図だけを作る"); x.add_argument("--versions", action="store_true", help="髪の版の一覧。--out 図.png で、全部の版を並べた図"); x.add_argument("--use", metavar="版", help="その版の髪に切り替える（--build で人物も組み直す。数分）"); x.add_argument("--keep-as", metavar="版", help="今の髪を、版として残す"); x.add_argument("--note", metavar="ひとこと", help="--keep-as に付ける説明"); x.add_argument("--compare", nargs=2, metavar=("版", "版"), help="2つの版の形の差を、束のまとまりごとに mm で出す（「今」は今の髪）"); x.add_argument("--build", action="store_true", help="--use の後に、人物を組み直す")
    x = add("deco", cmd_deco, "羽・冠・宝石・花を1つずつ直して、設定画と並べて見る"); x.add_argument("--do", action="append", metavar="JSON", help='例 {"飾り":"背中の羽","羽根":"風切羽 3","長さ":1.1} ／ {"つかむ":[0.4,0.3],"へ":[0.42,0.3]}（書き方は halo/deco/ops.py の先頭）'); x.add_argument("--undo", type=int, default=0, metavar="回数"); x.add_argument("--list", action="store_true", help="飾りと羽根の名前"); x.add_argument("--see", metavar="シート", help="設定画と並べた図（design/ のシート名。例 whole3）"); x.add_argument("--views", help="向き 0,2,…"); x.add_argument("--zoom", metavar="横,縦,広さ"); x.add_argument("--mode", choices=("side", "clay", "kinds", "inspect", "guide", "ruler", "gray", "normal", "depth"), default="side", help="side 絵・3D・重ね／clay 無地／kinds 5種類／inspect 中心線と幅。--worn のときは guide 直す所の矢印／ruler 目盛り／gray・normal・depth も"); x.add_argument("--size", type=int, default=700); x.add_argument("--only", action="append", metavar="飾り"); x.add_argument("--open", type=float, default=0., metavar="開き", help="羽の開き具合 -1 閉じる 〜 0 立ち姿 〜 1 開く"); x.add_argument("--worn", action="store_true", help="人物に付けて見る（約10秒）"); x.add_argument("--pick", metavar="横,縦", help="図のその場所（0〜1）にある羽根・飾りの名前"); x.add_argument("--one-side", action="store_true", help="つかんだ側の羽だけ直す"); x.add_argument("--check", action="store_true", help="穴・壊れた点・羽の刺さりを調べる"); x.add_argument("--out")
    x.add_argument("--line", action="append", metavar="部品名=#RRGGBB", help="指定部品と設定色の中心線と幅を照合する")
    x = add("edit", cmd_edit, "形を直接直す（つかむ・ふくらます・ならす・倍率・回す・矢印に沿わせる）"); x.add_argument("--do", action="append", metavar="JSON", help='例 {"op":"grab","view":["body8",2],"at":[0.6,0.16],"to":[0.59,0.16],"r":40}'); x.add_argument("--undo", type=int, default=0, metavar="回数"); x.add_argument("--clear", action="store_true", help="直しを全部外す")
    x.add_argument("--compare", metavar="シート", help="同じカメラで編集前後を照合する")
    x.add_argument("--preview", action="store_true", help="比較図だけ作り、編集を保存しない")
    x.add_argument("--candidate", nargs=3, metavar=("JSON", "向き", "番号"), help="inspect の候補を拡大し、つかむ部品を確認")
    x.add_argument("--views", help="0,1,2,4")
    x.add_argument("--zoom", help="横,縦,広さ")
    x.add_argument("--out", help="比較図のPNG")
    x = add("sew", cmd_sew, "布とひだを1本ずつ直して、設定画と並べて見る", False); x.add_argument("project", nargs="?", help="作品のフォルダ（--styles だけなら省ける）"); x.add_argument("--styles", nargs="*", metavar="名前", help="服の見本の一覧"); x.add_argument("--style", metavar="名前", help="服の見本を作品に着せる（前の服は work/控え/ へ写す）"); x.add_argument("--do", action="append", metavar="JSON", help='例 {"op":"fold","view":["body8",4],"at":[-10,52],"add":{"drop":20}}'); x.add_argument("--undo", type=int, default=0, metavar="回数"); x.add_argument("--list", action="store_true", help="布とひだの一覧"); x.add_argument("--part", help="この布だけ"); x.add_argument("--check", action="store_true", help="突き抜け・ひだのぶつかり・裏返りを数える"); x.add_argument("--bend", action="store_true", help="体を曲げて、服の縁から出る肌の面積を測る"); x.add_argument("--sway", nargs="*", metavar="動き", help="スカートの揺れを、動画と数の表で確かめる（立つ・脚上げ・足を引く・歩く・走る・回る・しゃがむ・蹴る・風。省くと全部）"); x.add_argument("--thin", action="store_true", help="models/ の thin で減らした面の数。--out 図.png を付けると、前・後・違いを並べた図も作る"); x.add_argument("--renew", action="store_true", help="models/ を読み直して作り直す"); x.add_argument("--views", help="並べて見る向き 0,2,…"); x.add_argument("--sheet", default="body8"); x.add_argument("--zoom", metavar="横,縦,広さ"); x.add_argument("--size", type=int, nargs=2); x.add_argument("--out")
    x.add_argument("--line", action="append", metavar="部品名=#RRGGBB", help="指定部品と設定色の中心線と幅を照合する")
    x.add_argument("--inspect", action="store_true", help="5種の設定画と比較し、部品別の確認候補を図とJSONに保存")
    x = add("model", cmd_model, "手順の JSON から物を作って描く（押し出す・切る・つなぐ・丸める）"); x.add_argument("--flow", action="store_true", help="面の流れも描く")
    x = add("flow", cmd_flow, "面の流れ（トポロジー）の参考図。作品を書くと、その部品の流れ", False); x.add_argument("project", nargs="?"); x.add_argument("--part", action="append", help="部品名の先頭")
    add("measure", cmd_measure, "体の寸法（手・腕・脚・足・頭）を、設定画と骨格の目安に並べる", False).add_argument("project", nargs="?")
    add("contour", cmd_contour, "体の輪郭のずれを、部位と高さごとに mm で出す").add_argument("--sheet", default="body8")
    x = add("hand", cmd_hand, "手を、手だけの設定画と同じ向きで並べて見比べる（指の長さ・太さ・付け根・爪の表つき）"); x.add_argument("--nails", help="指先と爪の寄りの図の書き出し先"); x.add_argument("--move", nargs="*", metavar="動き", help="手と指を動かして、途中の崩れを大きい順に返す（名前を書くと、その動きだけ。一覧は python -m halo.hand_move --list）"); x.add_argument("--figures", help="--move の、6方向の寄りの図のフォルダ"); x.add_argument("--film", help="--move の動画 .mp4"); x.add_argument("--sheet", help="design/ の手のシートの名前（既定は form.json の hand）"); x.add_argument("--cells", type=int, nargs="+", help="シートの何コマ目か（0から。省くと全部）"); x.add_argument("--shape", default="hang", help="手の形（halo/body/hands.py。hang・soft・fist・point など）"); x.add_argument("--out", help="並べた図の保存先")
    x = add("skin", cmd_skin, "肌の色（日なた・影）を、見本の動画・絵の画面の色と部位ごとに比べ、合わせる値を返す"); x.add_argument("--from", dest="sources", nargs="+", required=True, metavar="動画か絵"); x.add_argument("--write", action="store_true", help="合わせる値を face/look.json の skin に書く"); x.add_argument("--frames", type=int, default=16, help="動画から読むコマの数")
    x = add("faces", cmd_faces, "表情・口の動き × 向きを1枚に並べる。前の版・設定画とも、瞳の間隔でそろえて並べる"); x.add_argument("--out", help="図の保存先"); x.add_argument("--mix", nargs="+", help='表情の名前か、名前:項目=量+項目=量（例 "てへ:tehe=.6"）'); x.add_argument("--show", default="顔", help="写す所：口・あご・顔・頭"); x.add_argument("--yaw", nargs="+", type=float, help="横の向き（＋は本人の右から見る）"); x.add_argument("--pitch", type=float, default=0., help="上下の向き（＋は上から）"); x.add_argument("--wide", type=float, help="写す幅 mm"); x.add_argument("--ring", type=float, metavar="度", help="この刻みで一周する"); x.add_argument("--bare", action="store_true", help="髪と飾りを外す"); x.add_argument("--base", nargs="+", help="組み立て前の頭だけの素体で描く。2つ書くと並べて、違う画素を数える"); x.add_argument("--before", help="前に控えた人物 .pkl を上に並べる"); x.add_argument("--refs", action="store_true", help="設定画（face/refs.json）を一番上に並べる"); x.add_argument("--outline", action="store_true", help="設定画の顔の輪郭を読み、高さごとの幅を今の3Dと並べる")
    x = add("trial", cmd_trial, "値を変えた案を、本番に触らず作品の写しで組んで、今の版と並べる"); x.add_argument("--case", nargs="+", required=True, help='"案の名前: form.json:figure.shoulder=-5; …"'); x.add_argument("--out", required=True, help="並べた図の保存先"); x.add_argument("--head", action="store_true", help="顔だけの案（face/*.json）。頭の素体だけを作る"); x.add_argument("--keep", action="store_true", help="写しと素体を残す"); x.add_argument("--mix", nargs="+", help="表情（halo faces と同じ書き方）"); x.add_argument("--show", default="顔", help="写す所：口・あご・顔・頭・上半身・全身"); x.add_argument("--yaw", nargs="+", type=float); x.add_argument("--pitch", type=float, default=0.); x.add_argument("--wide", type=float, help="写す幅 mm"); x.add_argument("--bare", action="store_true", help="髪と飾りを外す"); x.add_argument("--refs", action="store_true", help="設定画も並べる")
    x = add("tongue", cmd_tongue, "舌の形の一覧（図）と、舌を動かした動画を書き出す"); x.add_argument("--out", help="形の一覧 .png"); x.add_argument("--video", help="動きの動画 .mp4"); x.add_argument("--base", help="組み立て前の頭だけの素体で描く"); x.add_argument("--show", default="口", help="写す所：口・あご・顔・頭")
    from .overlap import register as register_overlap
    register_overlap(add("overlap", cmd_overlap, "布の重なりを測る・ほどく・動きを計算で解く。今と計算後を、同じ数え方と図で比べる"))
    from .dressing import register as register_dressing
    register_dressing(add("dressing", cmd_dressing, "服を着る・脱ぐ・留める・外す動きを、布の本計算で作って検査し、図と動画にする"))
    x = add("zebra", cmd_zebra, "面のぼこぼこを、縞の映り込みの図と荒れの数で見る"); x.add_argument("--out", required=True, help="縞の図の保存先"); x.add_argument("--part", help="部品の名前（書かなければ肌）"); x.add_argument("--z", nargs=2, type=float, default=[72, 98], metavar=("下", "上"), help="見る高さ cm"); x.add_argument("--views", nargs="+", type=float, default=[180, 140, 100, 0], help="向き（0 正面・180 真後ろ）")
    from . import bodyfit, joints, loops
    bodyfit.register(add("bodyfit", bodyfit.command, "体の線が見える絵（水着の立ち絵・回転動画）へ、胴と脚の線を自動で合わせる（--write で outline.json に書く）", False))
    joints.register(add("joints", joints.command, "ひざ・ひじの曲がり方を、骨と肉の動きから作り直した案を、今と数・図で比べる（--write で outline.json に書く）", False))
    loops.register(add("loops", loops.command, "胸・おへそ・肩・わきの網目の輪を、測る・作る・整える。輪で囲む案・動いてもつぶれない案を、今と数・図で比べる（--write で loops.json に書く）", False))
    from .physics import show
    show.register(add)
    x = add("bodyline", cmd_bodyline, "服の下の体の厚みと幅を、体の線が見える絵（水着の回転動画など）と高さごとに比べる"); x.add_argument("--out", help="絵に今の輪郭を重ねた画像")
    x = add("figure", cmd_figure, "体つきの比率（頭・肩・首・腕・脚）を設定画と表で比べる。--out で並べた図"); x.add_argument("--out", help="設定画と今の姿を、あご〜靴底の高さをそろえて並べた画像")
    x = add("slope", cmd_slope, "面の傾きを、設定画の法線の絵と高さごとの表で並べる（丸みの回り込みを見る）"); x.add_argument("--sheet", default="body8"); x.add_argument("--view", type=int, default=0, help="シートのコマの番号"); x.add_argument("--z", type=float, nargs=2, default=(100., 122.), metavar=("下", "上"), help="高さ cm"); x.add_argument("--at", type=float, nargs="+", default=(0., 5., 8.5), help="中心からの横の位置 cm"); x.add_argument("--across", type=float, nargs="*", metavar="高さ", help="横の傾きを見る高さ cm。省略すると範囲を5つに分けた4か所"); x.add_argument("--only", nargs="+", help="3Dの部品名の先頭"); x.add_argument("--step", type=float, default=1., help="高さの刻み cm"); x.add_argument("--out", help="設定画のグレースケールと同じ光の3Dを並べた図の保存先")
    add("relief", cmd_relief, "起伏の見方（グレースケール・法線・深度・断面）の参考図", False)
    x = add("see", cmd_see, "設定画と3Dを重ねて見る（補正ガイドの線と矢印つき）"); x.add_argument("--part", help="その部品だけで組み立てる（parts.json の名前）"); x.add_argument("--keep", action="store_true", help="組み立てたまま待つ"); x.add_argument("--stop", action="store_true", help="待っている物を終わらせる"); x.add_argument("--base", help="設計値の素体をこの名前に替えて見る"); x.add_argument("--ask", metavar="シート"); x.add_argument("--views", help="0,2,…"); x.add_argument("--mode", default="guide", choices=("art", "model", "half", "guide", "side", "ruler", "normal", "gray", "depth", "inspect")); x.add_argument("--zoom", metavar="横,縦,広さ", help="0〜1。広さ 1 で全体"); x.add_argument("--size", type=int, nargs=2); x.add_argument("--clay", action="store_true"); x.add_argument("--no-fix", action="store_true", help="角度の補正なし"); x.add_argument("--reload", action="store_true", help="コードと設計値を読み直してから"); x.add_argument("--out")
    x = add("motion", cmd_motion, _t("動きの検証画面（関節の角度・接地・力をキャラクターと並べる）", "Generate motion inspection panels and clips")); x.add_argument("--type", action="append", choices=list(MOVES)); x.add_argument("--clip", action="append", help="素材の名前。M073 など"); x.add_argument("--speed", type=float); x.add_argument("--seconds", type=float); x.add_argument("--at", type=float, help="図にする時刻 秒"); x.add_argument("--yaw", type=float); x.add_argument("--step", type=int, default=1); x.add_argument("--no-movie", action="store_true")
    x = add("movie", cmd_movie, _t("動画と絵コンテ", "Render movie MP4 and storyboard PNG")); x.add_argument("--step", type=int, default=1); x.add_argument("--scale", type=int, default=100)
    x = add("export", cmd_export, _t("GLB を書き出す", "Export character or scene to GLB")); x.add_argument("--motion", action="store_true"); x.add_argument("--mode", choices=("standard", "replay"), default="replay", help="replay=全ターゲット互換 / standard=AFXF_*視点依存モーフ除外")
    x.add_argument("--scene", action="store_true", help="地面・配置物と人物を1つの場面GLBに出力")
    x = add("models", cmd_models, "AIモデルの一覧・取得・照合（無くてもエンジンは動く）", False); x.add_argument("act", nargs="?", choices=("list", "get", "link", "check", "remove"), default="list"); x.add_argument("id", nargs="?"); x.add_argument("folder", nargs="?", help="link のとき：もう作ってある環境のフォルダ"); x.add_argument("--accept", action="store_true", help="本人が利用条件を読んで同意した"); x.add_argument("--from", dest="src", help="もう持っているファイルのフォルダ")
    x = add("act", cmd_act, "英語の文章から動きを作り、素材にする（Kimodo）", False); x.add_argument("recipe", help="手順のJSON（書き方は halo/ai/act.py の先頭）"); x.add_argument("--pick", type=int, help="使う候補の seed。作り直さずに替える")
    add("join", cmd_join, "素材の動きどうしをつないで、1本の素材にする（MotionBricks）", False).add_argument("recipe", help="手順のJSON（書き方は halo/ai/join.py の先頭）")
    from . import watch, pick as _pick, prompts as _prompts
    watch.register(add("watch", watch.cmd_watch, "動き・表情のコマを見本の動画と並べて見る"))
    _pick.register(add("pick", _pick.cmd_pick, "画素から写っている面・部品・骨重みを手前から最大5枚逆引き", False))
    _prompts.register(add)
    from . import cloth_lining
    cloth_lining.register(add)
    x = add(
        "cloth-action",
        cmd_cloth_action,
        _t(
            "ローカルゲームの定型動作スカートの揺れを事前計算（play.cloth/）",
            "Pre-bake waist-local 60 Hz skirt sway for local-game action moves (play.cloth/)",
            "预烘焙本地游戏标准动作的腰部局部 60 Hz 裙摆（play.cloth/）",
        ),
    )
    x.add_argument(
        "motions",
        nargs="*",
        help=_t(
            "事前計算する素材名（省略時は全素材）",
            "Motion clip names to bake (all if omitted)",
            "要预烘焙的动作名（省略则全部）",
        ),
    )
    x_cut = add(
        "cut",
        cmd_cut,
        _t(
            "非破壊カット編集（切り出し・結合・速度・字幕・PiP・MP4書き出し）",
            "Non-destructive cut editor (extract, edit, join, speed, titles, inset, mp4, info)",
            "非破坏片段剪辑（提取、剪辑、拼接、变速、字幕、画中画、MP4 导出、查看）",
        ),
        False,
    )
    try:
        from .film import cut_desk as _cut_desk
        _cut_desk.register_cli(x_cut)
    except ImportError:
        pass
    from .production import register as register_production
    register_production(add, commands)
    a = p.parse_args(argv)
    if a.lang:
        m = _i18n()
        if m is not None:
            m.set_lang(a.lang, persist=False)
    try: r = a.f(a)
    except (ValueError, KeyError, OSError, RuntimeError, ModuleNotFoundError) as e:
        from .doctor import explain
        if isinstance(e, ModuleNotFoundError) and (e.name or "halo").split(".")[0] == "halo": raise        # エンジンの中の書き間違いは隠さない
        print(json.dumps(dict(ok=False, executed=False, checked=False, scope="none", quality="未確認", error=explain(e)), ensure_ascii=False, indent=1)); return 1
    if r is not None:
        r = dict(ok=True, executed=True, checked=False, scope="none", quality="未確認") | r
        print(json.dumps(r, ensure_ascii=False, indent=1, default=str))
        return 0 if r["ok"] else 1
    return 0
