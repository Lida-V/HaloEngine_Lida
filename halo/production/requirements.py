"""共通CLIの簡易診断。作品・利用条件・表示機器・実際の実行結果は判定しない。"""
from importlib.machinery import PathFinder
from importlib.util import find_spec
import sys

from .. import doctor


# doctor のキー、または下で検査する固有の資材。名前の一致では推定しない。
# 例：trace は画像の解析であり、doctor の trace（DXR）とは無関係。
CPU = ("still",)  # NumPy, SciPy, Pillow
CALC = (*CPU, "compute")
DRAW = (*CALC, "render")
CV = (*CPU, "vision")
BASE = {
    "test": ("file:tests/suite.json", "file:halo/regress.py"),
    "doctor": ("file:halo/doctor.py",),
    "sfx": CPU,
    "film-studio": ("file:halo/film/studio.py", "desk", "render"),
    "guide": ("file:halo/guide.py",),
    "license": ("file:halo/license.py",),
    "params": ("file:halo/spec.py", "file:halo/film/sakuga.py"),
    "new": ("file:projects/sample/project.json",),
    "prompt": ("file:halo/prompts.py",),
    "lighting": CPU,
    "landscape": ("file:halo/world/landscape.py", "file:halo/acoustics/river.py"),
    "layout": CPU,
    "render": DRAW,
    "movie": (*DRAW, "movie"),
    "short": CALC,
    "play": DRAW,
    "window": ("sdl",),
    "package": CPU,
    "audio": ("sound",),
    "vfx": CPU,
    "vision": CV,
    "maps": CV,
    "trace": (*CV, "file:halo/shade/paving.py"),
    "bake": (*CPU, "file:halo/shade/bake.py"),
    "estimate": CV,
    "model": CPU,
    "modifiers": CALC,
    "flow": CPU,
    "export": CALC,
    "build": (*CPU, "file:halo/recipe.py"),
    "shape": CALC,
    "face": CV,
    "turn": DRAW,
    "fit": CV,
    "orbit": DRAW,
    "hair": CPU,
    "deco": CALC,
    "sew": CPU,
    "dressing": ("dressing",),
    "lining": CALC,
    "edit": CALC,
    "morph": CPU,
    "mesh": CALC,
    "bends": CALC,
    "joints": CALC,
    "physics": CALC,
    "loops": CALC,
    "hips": CALC,
    "check": CALC,
    "crossings": CALC,
    "part": (*DRAW, "vision"),
    "likeness": (*DRAW, "vision", "torch", "net:animeface"),
    "review": DRAW,
    "compare": DRAW,
    "see": CPU,
    "notes": CPU,
    "measure": CPU,
    "figure": DRAW,
    "bodyline": CV,
    "bodyfit": CV,
    "contour": CV,
    "hand": CALC,
    "skin": (*DRAW, "vision"),
    "zebra": DRAW,
    "slope": CV,
    "relief": CV,
    "humanoid": CPU,
    "creature": CPU,
    "motion": DRAW,
    "motion-studio": ("productionactor",),
    "motion-bodies": CALC,
    "motion-audit": CALC,
    "output-match": CALC,
    "watch": DRAW,
    "pick": DRAW,
    "flicker": (*DRAW, "vision"),
    "models": ("file:halo/ai/models.json", "file:halo/ai/store.py"),
    "act": (*CPU, "model:kimodo"),
    "join": CPU,
    "produce": ("production",),
}

# 追加の条件。例：--list だけで編集画面や動画出力を必須にしない。
EXTRA = {
    "review": (("--inspect", "vision", "torch", "net:animeface"),),
    "face": (("顔の28点を推定（色による代替あり）", "torch", "net:animeface"),),
    "models": (("check kimodo", "model:kimodo"), ("check motionbricks", "model:motionbricks"),
               ("check animeface", "model:animeface")),
    "join": (("MotionBricks を候補に加える（無ければ計算だけでつなぐ）", "model:motionbricks"),),
    "build": (("設定画の解析", "vision"), ("組み立て・確認図", "compute", "render")),
    "notes": (("--ask", "notesask"), ("--spin", "render", "movie"),
              ("--auto / --round の画像解析", "vision"), ("編集画面", "desk", "render")),
    "layout": (("--preview", "render"), ("編集画面", "desk", "render")),
    "motion-studio": (("--gui", "desk", "render"), ("--video", "render", "movie"),
                      ("--views", "render"), ("動作の計算", "compute")),
    "motion-bodies": (("--open", "desk", "render"),),
    "output-match": (("--images（既定、--no-images で省略）", "render"),),
    "motion": (("動画出力時（--no-movie なし）", "movie"),),
    "short": (("動画出力時（--no-video なし）", "render", "movie"),),
    "watch": (("--movie", "movie"), ("顔検出・マスク処理", "vision")),
    "vfx": (("--movie", "movie"), ("--edit", "desk")),
    "hair": (("--learn", "vision"), ("--sway", "movie", "render", "vision"), ("確認図", "render")),
    "sew": (("--sway", "movie", "render"), ("確認図", "render")),
    "see": (("輪郭の抽出", "vision"),),
    "edit": (("確認図", "render"),),
    "deco": (("--see", "render"),),
    "morph": (("--look / --sheet", "render"), ("--glb", "compute")),
    "lighting": (("--exr", "render"), ("--denoise", "denoise"),
                 ("--trace のGPU高速化（CPU代替あり）", "trace")),
    "play": (("--window sdl", "sdl"), ("--peer と --peers", "network")),
    "tongue": (("--video", "movie"),),
    "faces": (("--outline", "vision"),),
    "produce": (("--ai / --ai-stdio の対話処理（推論先は別途）", "productiondialogue"),
                ("街の映像・ゲーム検査の計画", "productionworkflow"), ("人物制作", "productionactor"), ("複数カット", "productionsequence"),
                ("映像出力", "render", "movie"), ("人物映像への足音・風音の追加", "sound", "movie")),
}


# 表情の比較コマンドは、導入された版でだけ登録する。
def _face_commands():
    from .. import cli
    return {name:requirements for name,requirements in {
        "faces":(*CALC,"file:halo/face/sheet.py"),
        "tongue":(*CALC,"file:halo/face/sheet.py","file:halo/face/tongue.py"),
        "trial":(*CALC,"file:halo/trial.py","file:halo/face/sheet.py"),
    }.items() if hasattr(cli,"cmd_"+name)}


FACE_COMMANDS = _face_commands()
BASE.update(FACE_COMMANDS)

# World Studio を収録した版のみ。--catalog や試行では画面・GPUを開かない。
if find_spec("halo.world_studio") is not None:
    BASE["world-studio"] = (*CPU, "file:halo/world_studio/model.py", "file:halo/world/studio_layers.py")
    EXTRA["world-studio"] = (
        ("--ui / 画面を開くとき", "file:halo/world_studio/window.py", "desk", "render"),
        ("--preview", "file:halo/world_studio/render.py", "render"),
        ("--trace", "file:halo/world_studio/render.py", "file:halo/lighting/path_output.py", "compute", "lighting:output"),
        ("--trace --backend dxr", "trace"),
        ("--trace --denoise", "denoise"),
    )


def _window():
    from ..core.gpu import wanted
    return "sdl" if wanted() else "window"


def keys(name):
    base = BASE.get(name, ())
    if name == "play":
        return (*base, _window())
    if name == "package":
        # Linux向けはPythonを別に用意する配布物。doctor packageは単体アプリ用。
        return (*base, "package:linux-amd64" if sys.platform == doctor.LINUX else "package")
    return base


def _local(key):
    kind, value = key.split(":", 1)
    if kind == "file":
        info = doctor.file(value, "同じ版の " + value + " を復元してください")()
    elif key == "lighting:output":
        # lighting.output.tools と同じ探索順。読込や sys.path の変更はしない。
        paths = [str(doctor.ROOT / "work/lighting/python"), *sys.path]
        missing = [mod for mod in ("OpenEXR", "PyOpenColorIO") if PathFinder.find_spec(mod, paths) is None]
        if missing:
            raise doctor.Lack("・".join(missing) + " がありません", "python engine/setup_lighting.py")
        info = {}
    elif key == "net:animeface":
        from ..face import net
        if net.weights() is None:
            raise doctor.Lack("顔の28点を推定する重みがありません",
                              "HALO_FACE_NET の指定か python -m halo models の animeface を確認してください")
        info = dict(model=value)
    elif kind == "model":
        from ..ai import store
        try:
            store.need(value)  # 指定したモデルのファイル、サイズと依存だけ。取得・推論なし。
        except store.Missing as exc:
            raise doctor.Lack(str(exc), "python -m halo models で利用条件と不足物を確認してください") from exc
        info = dict(model=value)
    elif kind == "package":
        from ..package.cross import _native_spec
        try:
            _, _, required = _native_spec(value)
        except ValueError as exc:
            raise doctor.Lack(str(exc), "対象OS用の bin のファイルをそろえてください") from exc
        info = dict(target=value, files=len(required))
    else:
        raise KeyError(key)
    return dict(state="ready", ok=True, **info)


def report(environment):
    """対象作品付きの計画が個別に診断した場合も、根拠と不足の一覧を同期する。"""
    checks = {}
    for key, result in environment.items():
        row = {k: result[k] for k in ("name", "state", "reason", "how", "instead", "path",
                                      "versions", "model", "target", "files") if k in result}
        row["source"] = key if ":" in key else "doctor --only " + key
        row["ok"] = bool(result.get("ok"))
        row.setdefault("state", "ready" if row["ok"] else "missing")
        if not row["ok"] and not row.get("how"):
            row["how"] = row.get("instead") or "前提を確認してください。診断元 " + row["source"]
        checks[key] = row
    missing = [key for key, row in checks.items() if not row["ok"]]
    state = "missing" if missing else "prechecked" if checks else "unknown"
    if any(row["state"] == "unknown" for row in checks.values()):
        state = "unknown"
    return dict(prerequisites=list(checks), missing=missing, state=state, checks=checks)


def diagnose(name, base, cache, readiness):
    """検索1回の範囲で共通の検査結果を再利用。次回はインストールや環境の変更を拾う。"""
    def check(required):
        for key in required:
            if key in cache:
                continue
            try:
                if key in doctor.FEATURES:
                    cache[key] = readiness([key])[key]
                else:
                    cache[key] = _local(key)
            except doctor.Lack as exc:
                cache[key] = dict(ok=False, state="missing", reason=str(exc), how=exc.how)
            except Exception as exc:
                cache[key] = dict(ok=False, state="unknown", reason=doctor.explain(exc),
                                  how="診断キーと対象の実装を確認してください")
        return report({k: cache[k] for k in required})

    main = check(base)
    extra = EXTRA.get(name, ())
    if name in ("see", "vfx"):
        extra += (("編集画面" if name == "see" else "--live", "render", _window()),)
    main.update(system=doctor.os_name(), tested=False,
                conditional=[dict(when=when, **check(more)) for when, *more in extra])
    if not base:
        main.update(reason="前提の診断が未登録です", how="halo " + name + " --help と実装を確認してください")
    return main
