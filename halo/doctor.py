# Copyright (c) 2026 Lida
"""OS02 環境診断。機能ごとに、このOSで使えるか・使えない理由・代わりの手段・直し方を返す。

    python -m halo doctor                      手早い確認（ファイルと版を見る）
    python -m halo doctor --run                機能ごとに別プロセスで小さく動かして確かめる
    python -m halo doctor --only movie --run   選んだ機能だけ

state: ready 使える ／ missing 準備すれば使える ／ unsupported このOSでは未対応 ／ failed あるのに動かない ／ unknown 時間内に終わらず未確認
窓は隠したまま開き、音は鳴らさない。
"""
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
import errno
import importlib.metadata
import importlib.util
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
import tempfile
import time

ROOT = Path(__file__).resolve().parents[1]
WIN, MAC, LINUX = "win32", "darwin", "linux"
ALL = (WIN, MAC, LINUX)
NAMES = {WIN: "Windows", MAC: "macOS", LINUX: "Linux"}
STATES = ("ready", "missing", "unsupported", "failed", "unknown")
STILL = "静止した小物は python -m halo.portable で確認図とGLBを作れます"
PIP = f'"{sys.executable}" -m pip install '


class Lack(Exception):
    """準備が足りない。how は直し方。"""
    def __init__(self, reason, how=None):
        super().__init__(reason)
        self.how = how


def os_name(system=None):
    system = system or sys.platform
    return NAMES.get(system, system)


def explain(error):
    """別のOS用のDLLを読んだときの、読み手に通じないメッセージを言い換える。"""
    text = str(error)
    if isinstance(error, ModuleNotFoundError):
        name = (error.name or "").split(".")[0]
        name = dict(cv2="opencv-python", PIL="pillow").get(name, name)
        return f"この機能には {name} が要ります。{PIP}{name} を実行してください"
    if sys.platform != WIN and isinstance(error, OSError) and ".dll" in text.lower():
        return f"この機能は Windows 用のDLLを使うため、{os_name()} では未対応です。使える機能は python -m halo doctor で確認できます"
    return text


# ---- 手早い確認。足りなければ Lack を投げ、足りていれば分かったことを返す ----

def modules(*names):
    """(読み込み名, 配布名) を調べる。読み込みはしない。"""
    lacking = [dist for mod, dist in names if importlib.util.find_spec(mod) is None]
    if lacking:
        raise Lack("・".join(lacking) + " がありません", PIP + " ".join(lacking))
    found = {}
    for _, dist in names:
        try:
            found[dist] = importlib.metadata.version(dist)
        except importlib.metadata.PackageNotFoundError:
            found[dist] = None
    return dict(versions=found)


def file(path, how):
    def look():
        if not (ROOT / path).is_file():
            raise Lack(f"{path} がありません", how)
        return dict(path=path)
    return look


def look_still():
    return modules(("numpy", "numpy"), ("scipy", "scipy"), ("PIL", "Pillow"))


def look_movie():
    from .film import video
    how = {WIN: "ffmpeg を入れて PATH に通すか、環境変数 HALO_FFMPEG に場所を書いてください",
           MAC: "brew install ffmpeg", LINUX: "sudo apt install ffmpeg"}.get(sys.platform)
    try:
        exe = video.ffmpeg()
    except RuntimeError:
        raise Lack("MP4を書ける ffmpeg がありません", how) from None
    try:
        probe = video.ffprobe()
    except RuntimeError:
        probe = None
    if not probe:
        raise Lack("MP4を読み直す ffprobe がありません", "PATH または HALO_FFPROBE に ffprobe の場所を指定してください")
    return dict(ffmpeg=str(exe), ffprobe=str(probe))


def look_compute():
    if sys.platform == WIN:
        return CORE()
    from .core import calc
    try:
        calc.load()
    except RuntimeError as e:
        raise Lack(str(e), calc.HOW) from None
    return dict(path=f"bin/calc/{calc.target()}")


def _mac_screen(*, sdl=False):
    if sys.platform == MAC:
        from .window import video_session_available
        if not video_session_available(sdl=sdl):
            raise Lack("macOSの画面に接続できません", "Macのデスクトップにログインし、そこから起動してください")


def look_sdl():
    from . import window
    if not window.library():
        raise Lack("SDL3 がありません", {WIN: "python engine/setup_sdl.py", MAC: "brew install sdl3"}.get(sys.platform, "SDL3（libsdl3）を入れるか、環境変数 HALO_SDL に場所を書いてください"))
    _mac_screen(sdl=True)
    return dict(path=window.library())


def look_desk():
    if importlib.util.find_spec("tkinter") is None or importlib.util.find_spec("_tkinter") is None:
        raise Lack("Tk がありません", {LINUX: "sudo apt install python3-tk", MAC: "brew install python-tk"}.get(sys.platform, "Python を Tcl/Tk 付きで入れ直してください"))
    if importlib.util.find_spec("PIL") is None:
        raise Lack("Pillow がありません", PIP + " pillow")
    _mac_screen()


def look_native(name):
    """計算の高速版と音の部品。Windows は DLL の有無、ほかは版と中身も照合する"""
    def look():
        from .core import native
        from .core.calc import Absent
        path = native.path(name)
        if sys.platform == WIN or not path.is_file():
            if not path.is_file():
                raise Lack(f"{path.name} がありません", native.how(name).replace("/", "\\") if sys.platform == WIN else native.how(name))
        else:
            try:
                native.load(name)
            except Absent as e:
                raise Lack(str(e)) from None
        return dict(path=str(path.relative_to(ROOT)))
    return look


def look_render():
    if sys.platform == WIN:
        return CORE()
    from .core import gpu
    from .core.calc import Absent
    try:
        gpu.load()
    except Absent as e:
        raise Lack(str(e), None if gpu.HOW in str(e) else "SDL3 と描画ライブラリ（bin/gpu）を確かめてください") from None
    _mac_screen(sdl=True)
    return dict(path=str((gpu.PLACE / gpu.target() / gpu.FILES[gpu.target()]).relative_to(ROOT)))


def has_gpu():
    from .core import calc, gpu
    return calc.target() in gpu.FILES


def look_rust():
    from . import native_rs
    try:
        native_rs.load()
    except native_rs.Unavailable as e:
        raise Lack(str(e), "python engine/build_rs.py") from None
    return dict(target=native_rs.target())


def look_rapier():
    try:
        from .integration.runtime import bridge
        path = bridge()
    except (ImportError, OSError, RuntimeError, ValueError) as e:
        raise Lack(str(e)) from None
    if not path.is_file():
        raise Lack("Rapier版のライブラリがありません", "python engine/build_rapier.py")
    return dict(path=str(path))


def look_cad_cross():
    info = look_cad()
    for name in ("cell","folded","groove"):
        if not (ROOT/"projects/cad_sample"/(name+".json")).is_file():
            raise Lack(f"CAD試験片 {name} がありません","projects/cad_sample を確認してください")
    return info


def look_cad_shell():
    info = look_cad()
    for name in ("shield","shield_skin","spindle"):
        if not (ROOT/"projects/cad_sample"/(name+".json")).is_file():
            raise Lack(f"CAD試験片 {name} がありません","projects/cad_sample を確認してください")
    return info


def look_cad_form():
    info = look_cad()
    for name in ("angle","band","neck"):
        if not (ROOT/"projects/cad_sample"/(name+".json")).is_file():
            raise Lack(f"CAD試験片 {name} がありません", "projects/cad_sample を確認してください")
    return info


def look_cad():
    target = f"{sys.platform}-{platform.machine().lower()}-cp{sys.version_info.major}{sys.version_info.minor}"
    if not (ROOT / "work/NS02" / target / "OCP/__init__.py").is_file():
        raise Lack(f"制作用のOCPがありません（{target}）", "python engine/setup_cad.py")
    return dict(target=target)


def look_geo():
    from .geo import installed_files
    lacking = [k for k, ok in installed_files().items() if not ok]
    if lacking:
        raise Lack("・".join(lacking) + " がありません", "python engine/setup_geo.py")
    if sys.version_info[:2] != (3, 13):
        raise Lack(f"Python 3.13 用です（今は {platform.python_version()}）", "Python 3.13 で実行してください")


def look_sweep():
    from . import geo
    if not geo.installed_files()["ipctk"]:
        raise Lack("ipctk がありません", {WIN: "python engine/setup_geo.py", LINUX: "python3 engine/setup_linux.py（Python 3.12・x64）"}.get(sys.platform, "python3 engine/setup_geo.py（Apple シリコン・Python 3.13）"))


def run_sweep(folder):
    """面を通り抜ける動きだけを見つけるか"""
    import numpy as np
    from .geo.sweep import Sweep
    v = np.array([[-1, -1, 0], [1, -1, 0], [0, 1, 0], [-.2, -.2, 1], [.2, -.2, 1], [0, .2, 1.]])
    s = Sweep(v, np.array([[0, 1, 2]]), np.array([[3, 4, 5]]))
    through, beside = v.copy(), v.copy()
    through[3:, 2], beside[3:, 0] = -1, 4
    need(not s.check(v, through) and s.check(v, beside), "通り抜けを判定できません")
    return dict(checked="三角形が面を通り抜ける動きと、横へ離れる動きを見分けた")


def look_models():
    from .ai import store
    ready = [r["id"] for r in store.rows() if r["ready"]]
    if not ready:
        raise Lack("取得済みのAIモデルがありません", "python -m halo models で一覧と利用条件を確認できます")
    return dict(models=ready)


def look_build():
    from .cli import _check_build_tools
    r = _check_build_tools()
    if not r["ok"]:
        raise Lack(r["error"], "Visual Studio の C++ Build Tools を入れてください")
    return dict(path=r["path"])


# ---- 起動試験。1つずつ別プロセスで動かす。違いは例外で知らせる ----

def need(ok, reason):
    if not ok:
        raise RuntimeError(reason)


def _still(folder, backend=None):
    from io import BytesIO
    from PIL import Image, ImageDraw, ImageFilter
    import numpy as np
    from . import export, portable
    from .core.geom import lin
    from .core.glb import Glb
    from .release import _valid_base_png
    model = Path(folder).resolve() / "見本.json"
    paint = "#28787a"
    design = dict(parts=[dict(name="台座", material=dict(color=paint), steps=[
        ["box", dict(size=[.4, .8, .2])], ["bevel", dict(angle=35, width=.025)]])])
    model.write_text(json.dumps(design, ensure_ascii=False), "utf8")
    # 利用者と同じ入口から作る。
    out = model.parent / (backend or "python")
    args = [sys.executable, "-m", "halo.portable", str(model), "--verify", "--out", str(out)]
    p = subprocess.run(args + (["--backend", backend] if backend else []), cwd=ROOT, capture_output=True, encoding="utf8", timeout=90)
    need(p.returncode == 0, "静止物を作れません。" + (p.stderr or p.stdout).strip()[-300:])
    r = _diagnostic_json(p.stdout)
    need(isinstance(r, dict) and r.get("ok") is True and r.get("checked") is True
         and isinstance(r.get("readback"), dict)
         and type(r["readback"].get("arrays")) is int and r["readback"]["arrays"] == 3
         and type(r["readback"].get("materials")) is int and r["readback"]["materials"] == 1,
         "静止物のGLBと確認図の照合が完了していません")
    # Rustを選んでも、子プロセスでは読み込み失敗時にPythonで作り直す。
    raster = r.get("raster")
    requested = "Rust版" if backend == "rust" else "Python版"
    need(isinstance(raster, dict), f"確認図に{requested}を使った記録がありません")
    need(raster.get("backend") == (backend or "python"), f"確認図に{requested}を使えませんでした。{raster.get('reason', '')}")
    # 別の試験の正常な出力を読んで合格にしない。2ファイルの照合が終わるまで同じ版を使う。
    path, preview = out / model.with_suffix(".glb").name, out / model.with_suffix(".png").name
    need(r.get("glb") == str(path) and r.get("png") == str(preview) and not out.is_symlink(),
         "静止物のGLBか確認図の出力先が指定と違います")
    versions = {p: portable._output_state(p) for p in (path, preview)}
    need(all(versions.values()), "静止物のGLBか確認図が出力されていません")
    # 子プロセスの照合は配置前。最終ファイルでも設計から面・法線・材質まで照合する。
    with path.open("rb") as stream:
        header = stream.read(12)
        need(len(header) == 12 and int.from_bytes(header[8:], "little") == os.fstat(stream.fileno()).st_size,
             "静止物のGLBの宣言長と実際の長さが違います")
    glb = Glb(path)
    primitive = glb.j["meshes"][0]["primitives"][0]
    points = glb.acc(primitive["attributes"]["POSITION"])
    # GLBのX・Y・Zは設計の左・上・前。並べ替えると上下と奥行きの取り違えを拾えない。
    size = np.ptp(points, axis=0)
    need(np.allclose(size, [.8, .2, .4], atol=1e-5), f"GLBの軸ごとの大きさが設計と合いません {size}")
    parts = portable._assemble(design)
    try:
        portable.check_glb(parts, path)
    except (ValueError, KeyError, IndexError, TypeError) as exc:
        raise RuntimeError(f"静止物のGLBが設計と一致しません（{exc}）") from exc
    # 診断の小さな台座は同じ設計から同じバイト列になる。読み手が無視する余分な区画や
    # 表示範囲の情報も含め、最終配置された出力を手元で組み直した見本と照合する。
    expected_glb = export.glb_bytes(portable._glb_writer(parts))
    need(versions[path][2] == len(expected_glb) and path.read_bytes() == expected_glb,
         "静止物のGLBの区画または記録が見本と違います")
    need(type(r.get("parts")) is int and r["parts"] == len(parts)
         and type(r.get("triangles")) is int and r["triangles"] == sum(len(p.T) for p in parts),
         "静止物の部品数か三角形数の報告が設計と違います")
    # 画素が読めてもCRCや終端が壊れていることがある。配布検査と同じ判定を使う。
    png = preview.read_bytes()
    need(_valid_base_png(png), "確認図のPNGが不正です（長さ・CRC・圧縮データ・終端を確認してください）")
    with Image.open(BytesIO(png)) as image:
        need(image.mode == "RGB" and image.size == (1280, 640), "確認図の寸法か色形式が違います")
        pixels = np.asarray(image)
    # 正面・斜め・横・後ろをそれぞれ色付きと無地で確認する。
    # 前後対称の台座をGLBから投影し直す。色付きと無地が同じ所で欠けても検出する。
    triangles = glb.acc(primitive["indices"]).reshape(-1, 3)
    center = (points.min(0) + points.max(0)) / 2
    scale = .44 * 320 / np.linalg.norm(points - center, axis=1).max()
    # portable.rasterの無地と設計色は、同じ陰影を掛けてからガンマを補正する。
    neutral = np.array([.67, .70, .75]) ** (1 / 2.2)
    tint = lin(paint) ** (1 / 2.2)
    lamp = np.array([-.45, -.75, .72])
    lamp /= np.linalg.norm(lamp)
    views = (("正面", 0, [0, 0, 1]), ("斜め", 40, [0, 0, 1]),
             ("横", 90, [1, 0, 0]), ("後ろ", 180, [0, 0, -1]))
    for (direction, angle, side), pair in zip(views, np.hsplit(pixels, 4)):
        color, plain = np.vsplit(pair, 2)
        mask = (color != 240).any(axis=-1)
        need(mask.mean() > .02, f"{direction}の確認図に物が写っていません")
        yaw = np.radians(angle)
        right = [np.cos(yaw), 0, -np.sin(yaw)]
        down = np.array([.24 * np.sin(yaw), -1, .24 * np.cos(yaw)])
        down /= np.linalg.norm(down)
        xy = (points - center) @ np.stack([right, down]).T * scale + 159.5
        expected = np.ptp(xy[:, 0])
        width = np.ptp(np.flatnonzero(mask.any(axis=0))) + 1
        need(abs(width - expected) <= 2, f"{direction}の確認図の幅がGLBと違います（{width}画素、予想{expected:.1f}）")
        need(np.array_equal(mask, (plain != 240).any(axis=-1)), f"{direction}の色付きと無地の輪郭が違います")
        need(not np.array_equal(color, plain), f"{direction}の色付きと無地が同じ画像です")
        outline = Image.new("L", (320, 320))
        draw = ImageDraw.Draw(outline)
        for face in np.rint(xy[triangles]).astype(int):
            draw.polygon(face.ravel().tolist(), fill=1)
        # 三角形の丸めと2倍からの縮小で輪郭に差が出る。境界の内外2画素は除く。
        inside = np.asarray(outline.filter(ImageFilter.MinFilter(5))) > 0
        outside = np.asarray(outline.filter(ImageFilter.MaxFilter(5))) == 0
        need(inside.any() and mask[inside].all() and not mask[outside].any(),
             f"{direction}の確認図の位置か形がGLBと違います")
        shade = (plain[inside] / neutral).mean(axis=1, keepdims=True)
        need((shade >= 255 * .23 ** (1 / 2.2) - 3).all() and (shade <= 258).all()
             and np.allclose(plain[inside], shade * neutral, atol=3)
             and np.allclose(color[inside], shade * tint, atol=3),
             f"{direction}の確認図の色付きか無地の色が設計と違います")
        # 両段から同時に陰影が消えると、色の比だけは正しい。面取りを避けた中央の
        # 8×8画素で、台座の上面と手前に見える側面の法線から明るさを求める。
        light = np.stack([right, down, np.cross(down, right)], axis=1) @ lamp
        for y, normal in ((128, [0, 1, 0]), (184, side)):
            level = 255 * (.23 + .77 * np.clip(np.dot(normal, light), 0, 1)) ** (1 / 2.2)
            for panel, paint_rgb in ((color, tint), (plain, neutral)):
                need(np.allclose(panel[y-4:y+4, 156:164], level * paint_rgb, atol=3),
                     f"{direction}の確認図の上面か側面の陰影が違います")
    for p, initial in versions.items():
        need(portable._output_state(p) == initial, f"静止物の照合中に出力が変更されました（{p.name}）")
    return r, pixels


def look_production_visual():
    from .face import net
    info = modules(("torch","torch"),("cv2","opencv-python"),("PIL","Pillow"))
    if not net.weights():
        raise Lack("アニメ顔の目印モデルがありません","python -m halo models で animeface の利用条件を確認してください")
    return info


def run_production_visual(folder):
    import numpy as np
    from .face import net
    points = net.landmarks28(np.zeros((128,128,3),np.uint8),[(10,10,118,118)])
    need(points is not None and points.shape==(1,28,3) and np.isfinite(points).all(),"顔の目印推定が未完了です")
    return dict(checked="画像から28点の推定を起動。精度の検査は含まない")


def run_production_acting(folder):
    from .production import critique
    shots = [dict(seconds=1.)]
    critique.apply(shots,{"0":{"smile":.4}})
    need(shots[0]["expression"][0]["smile"]==.4,"演技の指定が反映されません")
    return dict(checked="演出指定の変換のみ。画像推論は未試験",model=critique.MODEL)


def run_take_tools(folder):
    import numpy as np
    from .core.stages import index_lock
    from .hair.multiview import edge
    from .motion_studio import pin_layer,handoff
    from .production.take_diff import difference
    with index_lock(Path(folder)/"index"/"00"):
        a = np.zeros((5,5,3),np.uint8)
        b = a.copy()
        b[1,2] = 20
        need(difference(a,b)["rect"]==[2,1,3,2],"試写の差分位置が不正です")
    _,mask = edge([[0,0],[1,1]],[.5,1.],np.array([0,.5,1]))
    need(mask.tolist()==[False,True,True],"房の部分指定が不正です")
    tri = np.eye(3)
    pt = tri.mean(0)
    anchor = pin_layer.attach(pt,tri,pt)
    shift = pin_layer.displacement(pt,tri+.001,anchor,{"slide":0})
    need(np.allclose(shift,.001),"面に追従しません")
    rows = [{"shot":0}]*4
    key = (2,"L")
    delta = handoff.shifts(rows,{key:(np.array([1.,0]),np.eye(2))},{key},set())
    need(delta[2,0]<0 and not delta[[0,3]].any(),"接地補正の向きまたは端点が不正です")
    return dict(checked="索引ロック、試写差分、毛束の区間、面追従、支持点移動の小試験。実描画は別試験")


def run_production_mesh(folder):
    from .production import relief
    import numpy as np
    tri = np.arange(6).reshape(2,3)
    points = np.array([[-1,-1,0],[1,-1,0],[0,1,0],[0,0,-1],[0,0,1],[.5,0,1]],float)
    moved = points.copy()
    moved[3:,2] += 2
    need(relief.affected_pairs(moved,points,tri)==(0,1,1),"新規の面間交差を検出できません")
    from .production.contact import missing
    from .production import swept_faces
    path = points.copy()
    path[3:,2] -= 2.
    trial = swept_faces.segment(path,path,path,moved,tri,np.array([1]))
    need(trial["transient"]==1 and trial["new"]==1,"短い交差を検出できません")
    need(missing(np.array([2,3,4]),np.array([1,3])).tolist()==[True,False,True],
         "区間の面番号を追跡できません")
    from .production import arc_scan
    try:
        arc_scan.library()
    except FileNotFoundError as err:
        return dict(checked="変更面の交差と区間の面番号を確認",curved=False,reason=str(err))
    arc_scan.check()
    return dict(checked="変更面と曲線軌道の途中交差を確認。全身・描画は別試験",curved=True)


def run_production_whole(folder):
    from .production import body_view,outline
    from .motion_studio import stride_balance
    import numpy as np
    value,f = body_view.trajectory([[0,0,0],[.1,0,0],[0,0,0],[8,0,0]],[(0,3),(3,1)],10,2.)
    need(f==1 and np.isclose(value,10),"カット境界が混入しました")
    mask = np.zeros((80,80),bool)
    mask[20:60,20:60] = True
    rgb = np.zeros((80,80,3),np.uint8)
    rgb[mask] = 210
    need(outline.measure(rgb,mask)[0]["weak"]==0.,"輪郭の前景・背景の識別に失敗")
    pair = {sd:dict(platform=None,support=True,gap_mm=-2.4) for sd in "LR"}
    rows = [dict(frame=i,foot_contact="LR",sole=pair) for i in range(3)]
    delta = stride_balance.project({"com_m":np.zeros((3,3))},rows,24,1.6,{"com_m":1.17},set())
    need(np.allclose(delta[:,2],[0,.48,0]),"固定床の接地補正または端点の保護に失敗")
    return dict(checked="手足と重心の投影軌道、固定床の接地、カット境界、輪郭の識別。人物の実描画は別試験",
                face=look(FEATURES["productionvisual"])["ok"])


def run_production_match(folder):
    from .production import fit
    import numpy as np
    run_production_visual(folder)
    edit = fit.gesture(np.array([0.,1.,2.,1.,0.]),np.ones(5),[(0,5)])
    need(edit and edit["frame"]==2 and edit["turn"]==[0,0,2.],"頭の回転と検査コマの対応が不正です")
    return dict(checked="目印推定の起動と5コマからの頭の回転の推定。実描画は別試験")


def _production_sample(path, field, kind):
    # 診断用の見本が無くても、利用者の作品で行う制作の前提検査は通せるようにする。
    from .motion_studio import design
    how = f"同じ版の配布物から診断用の見本 {path} を別の場所に展開して確認してください"
    try:
        spec = design.read(ROOT / path)
    except OSError as e:
        raise Lack(f"診断用の見本 {path} を読めません", how) from e
    except ValueError as e:
        raise Lack(f"診断用の見本 {path} のJSONを読めません", how) from e
    if not isinstance(spec.get(field), kind):
        raise Lack(f"診断用の見本 {path} の {field} を確認してください", how)
    return spec


def run_production_sequence(folder):
    from .production import run
    from .production.refine import candidates
    spec = _production_sample("projects/production/perform.json", "sequence", list)
    job = run("new-actor",spec,plan_only=True)["plan"]
    need(len(job["studio"]["shots"])==3 and job["camera"]=="follow" and not job["changes"],
         "動作見本のカット数・追従撮影・人物の外見維持を確認してください")
    sample = dict(audit=dict(after=[dict(kind="collapse",part="test",count=1)]),metrics={})
    steps,_ = candidates(sample,job)
    need(steps==[("camera",None),("weights","test"),("surface","test")],"補正候補の不整合")
    return dict(checked="標準素体の3カット計画と補正順。描画・品質の検査は含まない")


def run_production_actor(folder):
    from .production import run
    from .motion_studio import design
    root = Path(folder)
    spec = _production_sample("projects/production/character/project.json", "movie", dict)
    # 見本の人物をそのまま使い、別の髪や衣装を重ねない。
    spec["movie"]["fps"] = 24
    design.save(root/"actor/project.json",spec)
    r = run(root/"actor",dict(body=dict(shoulder_width=1.02),motion="idle",seconds=.25,
            views=False,video=False,spin=False),root/"take")
    need(r["checked"] and (r.get("glb") or {}).get("result")=="合格" and r.get("frames")==6,
         "人物の組立・6コマのGLB照合が未完了です。"+str(r.get("error") or r.get("issues", []))[:300])
    need(r["shape"]["before"]["shoulder_mm"]<r["shape"]["after"]["shoulder_mm"],"肩幅の変化なし")
    return dict(checked="肩幅の編集と6コマの人物GLB照合。描画と作品の品質は対象外",warnings=r["issues"])


def run_production_dialogue(folder):
    """対話の往復と検査を確認する。推論サーバーには接続しない。"""
    from .production import run
    path = Path(folder)/"dialogue.json"
    path.write_text(json.dumps({"parts":[{"name":"箱","steps":[["box",{"size":[.1,.14,.08]}]]}]}),"utf8")
    replies = iter([dict(decision="plan",request=dict(operation="box.edit",
                    options=dict(target_mm=dict(height=65)))),dict(decision="approve")])
    def answer(prompt):
        need("box.edit" in prompt,"対話AIへの操作情報がありません")
        return next(replies)
    result = run(path,"高さを65mmにして",ai=True,ask=answer,plan_only=True)
    need(result["ok"] and not result["executed"] and result["plan"]["goal_mm"]["height"]==65,
         "対話AIからの制作計画を検査できません")
    return dict(checked="模擬応答で操作一覧・対象・計画・再確認を照合。実モデルの起動と応答は別途確認")


def run_production_workflow(folder):
    from .production import routing,workflow
    from .game_review import GAME_STEPS,FILM_STEPS
    intent = routing.identify("街を歩く二秒の映像を作って、ゲームの操作と接地も検査して")
    need(intent and intent.operation=="scene.run","映像とゲームの複合指示を解釈できません")
    job,env = workflow.plan(ROOT/"projects/treasure/project.json",intent)
    need(job["operations"]==FILM_STEPS+GAME_STEPS,"依頼と工程が一致しません")
    need(not routing.identify("街を歩く動画を作らないで"),"禁止した操作を選択しています")
    return dict(checked="指示・共通素材と両工程の計画。描画・ゲームの実行は対象外",
                missing=[k for k,v in env.items() if not v["ok"]])


def run_production(folder):
    from .production import run
    model = Path(folder) / "見本.json"
    model.write_text(json.dumps({"parts":[{"name":"箱", "steps":[["box", {"size":[.1,.14,.08]}]]}]}), "utf8")
    result = run(model, "幅を20cmに", Path(folder) / "trial")
    need(result["ok"] and result["checked"], "寸法変更とGLBの検査が未完了です")
    return dict(checked="箱の幅、材質、確認図、GLB再読込", method=result["method"])


def run_still(folder):
    r, pixels = _still(folder)
    return dict(checked="日本語名の設計からGLBと確認図を読み戻し、寸法・面・法線・材質と4方向の位置・輪郭・配色を照合",
                triangles=r["triangles"], size=list(pixels.shape[1::-1]))


def run_modelkit(folder):
    from .modelkit import doctor
    result = doctor(full=False)
    need(result["ok"], result.get("error"))
    return dict(checked="編集履歴・複数部品・UV・骨・変形・動作・GLBの設計復元と再出力", modelkit=result)


def look_package():
    info = modules(("numpy", "numpy"), ("scipy", "scipy"), ("PIL", "pillow"))
    if sys.platform == MAC:
        from .package import mac
        if not mac.here():
            raise Lack("Apple シリコンの Mac で作ります（この Mac は対象外です）")
        file("bin/launcher/darwin-arm64/halo_launcher", "sh engine/build_launcher_mac.sh")()
        try:
            _, python_lib, _ = mac._python()
            sdl, vulkan = mac._sources()
        except ValueError as e:
            raise Lack(str(e), "brew install sdl3 molten-vk、Python は uv python install 3.13") from None
        try:
            versions = {p.name: mac._least(p) for p in (mac.LAUNCHER, python_lib, sdl, vulkan)}
        except (ValueError, OSError) as e:
            raise Lack(str(e), "otool と各部品の Apple Silicon 対応を確認してください") from None
        limiting = max(versions, key=versions.get)
        return dict(info, least=f"主要4部品は macOS {mac.least_label(versions[limiting])} 以降が必要です（{limiting}）")
    file("bin/launcher/halo_launcher.exe", "engine\\build_launcher.cmd")()
    from .package import shell
    try:
        shell._python()
    except ValueError as e:
        raise Lack(str(e), "https://www.python.org の Python（Windows・64ビット）を入れてください") from None
    return info


def run_package(folder):
    from .package import gather, shell
    if sys.platform == MAC:
        from .package import mac
        app = Path(folder) / "試し.app"
        (app / "Contents/Resources/data/app").mkdir(parents=True)
        made = mac.assemble(app, "試し", "1.0.0")
        mac.sign(app)
        need(not mac.leaks(app), "アプリの部品に、この制作機の場所が残っています")
        r = subprocess.run([str(app / "Contents/MacOS" / mac.EXE)], env=dict(PATH="/usr/bin:/bin"), capture_output=True, timeout=30)
        need(r.returncode and b"start.pyc" in r.stderr, "作品の無い所で、同梱の Python が始まりません")
        return dict(checked="Python・SDL3・MoltenVK を入れたアプリの組み立てと署名、同梱の Python の起動", least=made["least"])
    exe = Path(folder) / "試し.exe"
    shell.executable(exe, "試し", "1.0.0", None)
    need(exe.stat().st_size > (ROOT / "bin/launcher/halo_launcher.exe").stat().st_size, "exe へ題名とアイコンを書き込めません")
    r = subprocess.run([str(exe)], env=dict(SystemRoot=os.environ["SystemRoot"], HALO_GAME_TEST="1"), timeout=30)
    need(r.returncode == 1, "部品の無い所で起動用のexeが止まりません")
    found, _ = gather.modules(["halo.play", "halo.package.player"])
    need("halo.stage" in found and "halo.cli" not in found, "アプリに入れるコードを集められません")
    return dict(checked="起動用exeへ題名・版・アイコンを書き、部品が無い所で止まること、入れるコードの一覧", modules=len(found))


def look_modelcodecs():
    info = modules(("numpy", "numpy"))
    from .kit.compression import FOLDER, LIB
    from importlib.machinery import PathFinder
    if not LIB.is_file() or PathFinder.find_spec("DracoPy", [str(FOLDER)]) is None:
        raise Lack(f"圧縮GLBの追加ファイルが不足しています {FOLDER}",
                   "MC36の制作Wikiに従い対応OS・Python用のcodecsを配置してください")
    return dict(info, path=str(FOLDER))


def run_modelcodecs(folder):
    from .kit.compression import draco, meshopt, unpack_view
    import numpy as np
    mod = draco()
    points = np.eye(3)
    raw = mod.encode(points, np.array([[0,1,2]], dtype="u4"), preserve_order=True)
    need(np.allclose(mod.decode(raw).points, points), "Dracoの頂点が不一致です")
    # vertex codec v0、定数0を1頂点。ヘッダ・4列の制御・末尾の32バイト。
    zero = unpack_view(meshopt(), dict(byteLength=4), dict(count=1, byteStride=4,
                       mode="ATTRIBUTES"), b"\xa0"+bytes(36))
    need(zero == bytes(4), "meshoptimizerの復号結果が不一致です")
    return dict(checked="Dracoの三角形とmeshoptimizerの頂点を復号")


def look_modellive():
    info = modules(("numpy", "numpy"), ("PIL", "Pillow"))
    from .kit.compression import LIB
    path = LIB.with_name("modelkit_live"+LIB.suffix)
    if not path.is_file():
        raise Lack(f"CPU再生器がありません {path}", "単体版の同梱codecsを配置してください")
    return dict(info, path=str(path))


def run_modellive(folder):
    import numpy as np
    from .kit.live import Live
    from .kit.preview import Preview
    from .kit.sample import example
    from .modelkit import produce
    path = Path(folder)/"live.glb"
    produce(example(),path.parent,path)
    view = Preview(path)
    pose = view.pose("風車",.5)
    view.batch = True
    view.live = None
    ref,ids = view.render(pose,28,160)
    view.live = Live(view)
    need(view.live.draw and view.live.opaque, "CPU再生器の版と実行環境を確認してください")
    image,owner = view.render(pose,28,160)
    need((ids>=0).any() and np.array_equal(ids,owner) and np.array_equal(ref,image),
         "CPU再生器とNumPy版の画素・選択面が異なります")
    return dict(checked="画像付き風車の画素と選択面がNumPy版に一致")


def run_modelstudio(folder):
    from .kit.live import accelerators
    from .kit.preview import Preview
    from .kit.sample import example
    from .kit.import_glb import load_glb
    from .modelkit import produce
    from .kit.live import Live
    need(all(accelerators()), "MC37用のCPU再生器を確認してください")
    path = Path(folder)/"scenes.glb"
    spec = example()
    spec["palette"]["帆布"].update(alpha_mode="BLEND",alpha=.7)
    spec.update(scene=1,scenes=[dict(parts=["塔"]),dict(parts=list(spec["parts"]))])
    produce(spec,path.parent,path)
    restored,_ = load_glb(path)
    need(len(restored["scenes"])==2 and list(Preview(path,0).pose())==["塔"],"シーンの復元に失敗しました")
    view = Preview(path)
    view.batch = True
    view.live = Live(view)
    need(view.live.layers,"MC37用の透過描画器を確認してください")
    pose = view.pose("風車",.5,directions=False)
    _,fast = view.render(pose,30,160)
    _,ids = view.render(pose,30,160,quality=True)
    need(view.fine and view.fine.used,"MC37の精密描画器を作り直してください")
    need(((fast>=0)==(ids>=0)).all(),"透過面の範囲を確認してください")
    need((ids>=0).any() and len(view.parts)==5,"精密表示を確認してください")
    from .kit.playback import Stream
    stream = Stream(160)
    try:
        key = (view,"風車",30,12,1,False,True)
        stream.stage(key,[(0,50)],{})
        stream.pending[0][1].result(timeout=15)
        _,pos,(_,owner) = stream.take(0)
        need(pos==50 and (ids==owner).all(),"別スレッドでの精密表示と選択面を確認してください")
    finally:
        stream.close()
    return dict(checked="多関節・透過の関数、シーンの切替、精密表示、非同期再生の選択面")


def run_modelbridge(folder):
    from .modelkit_replay import ModelReplay
    from .kit.sample import example
    from .modelkit import save_design
    import numpy as np
    path = Path(folder)/"風車.json"
    save_design(example(),path)
    movie = ModelReplay(path,fps=20)
    need(movie.frames==81 and len(movie.parts)==5 and
         not np.array_equal(movie.vertices(0)["帆"],movie.vertices(10)["帆"]), "制作机の再生を確認できません")
    return dict(checked="制作机の風車を本体のPartで再生",frames=movie.frames)


def look_modeldesk():
    info = modules(("numpy", "numpy"), ("PIL", "Pillow"))
    if not importlib.util.find_spec("tkinter"):
        raise Lack("制作机に必要なTkがありません", "Tk対応のPythonを使用してください")
    if sys.platform == LINUX and not os.environ.get("DISPLAY"):
        raise Lack("Tkを表示する画面がありません", "デスクトップから起動してください")
    _mac_screen()
    return info


def run_modeldesk(folder):
    import tkinter as tk
    from .kit.sample import example
    from .kit.desk import Desk
    from .modelkit import save_design
    path = Path(folder)/"demo.json"
    save_design(example(), path)
    root = tk.Tk()
    root.withdraw()
    try:
        desk = Desk(root, path)
        root.update()
        need(desk.report["part_count"] == 5 and (desk.pixels >= 0).any(), "風車が表示されません")
        return dict(checked="制作机を非表示で起動し、風車をGLBから再生")
    finally:
        root.destroy()


def run_compute(folder):
    import numpy as np
    from .core.geom import Tree, dll
    V = np.array([[-1, -1, 0], [1, -1, 0], [1, 1, 0], [-1, 1, 0]], float)
    tree = Tree(V, np.array([[0, 1, 2], [0, 2, 3]]))
    O = np.random.default_rng(2).uniform([-.9, -.9, .5], [.9, .9, 2], (500, 3))
    d, tri = tree.ray(O, np.array([0, 0, -1.]))
    error = float(np.abs(d - O[:, 2]).max())
    need((np.asarray(tri) >= 0).all() and error < 1e-9, "光線の答えが計算と合いません")
    near = np.abs(tree.near(O)[0] - O * [1, 1, 0]).max()
    need(near < 1e-9, "最近点の答えが計算と合いません")
    lacking = [n for n in ("hs_sway", "hs_live", "hp_new", "hl_ground") if not hasattr(dll(), n)]
    need(not lacking, "関数がありません: " + "・".join(lacking) + "。" + ("engine\\build.cmd" if sys.platform == WIN else "python engine/build_calc.py") + " を実行してください")
    return dict(checked="光線500本と最近点を式の答えと照合。揺れ・骨は関数の有無だけ", max_error_m=error)


def _renderer():
    # 診断では、最初のシェーダーの準備（最適化に約10分）を待たない。
    os.environ["HALO_DEBUG_SHADER"] = "1"
    from .core.render import Renderer
    return Renderer()


def run_render(folder):
    import numpy as np
    from . import spec
    from .core.geom import Material, make
    from .core.render import look_at, perspective
    s = spec.normalize({})
    R = _renderer()
    V = np.array([[x, y, z] for x in (-.2, .2) for y in (-.2, .2) for z in (.8, 1.2)], float)
    faces = [[0, 1, 3, 2], [4, 6, 7, 5], [0, 4, 5, 1], [2, 3, 7, 6], [0, 2, 6, 4], [1, 5, 7, 3]]
    size = (240, 160)
    def shot():
        return R.frame(look_at([1.6, .5, 1.3], [0, 0, 1.]), perspective(30, size[0] / size[1]), s["world"]["sky"], s["look"], size).astype(int)
    empty = shot()
    R.add(make("赤い箱", V, faces, [Material("赤", (.8, .02, .02), "cloth")]))
    image = shot()
    r, g, b = image[size[1] // 2, size[0] // 2]
    changed = float((np.abs(image - empty).max(2) > 12).mean())
    need(r > g + 40 and r > b + 40, f"中央に赤い箱が写っていません（{r},{g},{b}）")
    need(.03 < changed < .8, f"箱の写る広さが合いません（画面の {changed:.0%}）")
    return dict(checked="赤い箱を1つ描き、中央の色と広さを確認", center=[int(r), int(g), int(b)], coverage=round(changed, 3))


def run_window(folder):
    import ctypes as ct
    from .play import Input
    d = _renderer().d
    d.hw_open.argtypes = [ct.c_int, ct.c_int, ct.c_wchar_p, ct.c_int]
    need(d.hw_open(320, 200, "Halo 診断", 0), "窓を作れません")
    try:
        i = Input()
        need(d.hw_poll(ct.byref(i)), "窓から入力を受け取れません")
    finally:
        d.hw_close()
    return dict(checked="窓を隠したまま開き、入力の受け口を1回読んで閉じた。画面への表示は見ていない")


def run_sdl(folder):
    from . import window as W
    import ctypes as ct
    s, i = W.Sdl(), W.Input()
    s.open(320, 200, "Halo 診断", 0)
    try:
        s.poll(i)
        e = W.Event()
        e.type = W.KEY_DOWN
        e.key.window, e.key.key, e.key.scancode, e.key.down = s.id, ord("w"), 26, True
        s.d.SDL_PushEvent(ct.byref(e))
        s.poll(i)
        need(i.hit[ord("W")] and i.down[ord("W")], "送ったキーを受け取れません")
        need((i.w, i.h) == (320, 200), f"窓の大きさが合いません {i.w}×{i.h}")
        about = s.about()
    finally:
        s.close()
    return dict(checked="窓を隠したまま開き、キーを1つ送って受け取った。画面への表示は python -m halo window で見る", sdl=about["sdl"], system=about["system"], renderer=about["renderer"])


def run_mouthlines(folder):
    import cv2
    import numpy as np
    from .face import trace_mouth as M
    k, c = 6., np.array([200., 200.])
    img = np.full((400, 400, 3), (253, 233, 226), np.uint8)
    cv2.line(img, (140, 200), (272, 200), (52, 32, 38), 5)
    got = M.read(img, c, k)
    need(got is not None, "絵の口の線を読めません")
    e = M.ends(got, 1., k)
    need(abs((e["near"] - 200) / k + 10) < 1 and abs((e["far"] - 200) / k - 12) < 1, "口角の位置が違います")
    return dict(checked="描いた口の線から、左右の口角を読んだ", mm=[round((e[n] - 200) / k, 1) for n in ("near", "far")])


def run_rehearse(folder):
    from .rehearse import limits
    P, V = limits.poses(), limits.moves()
    need(len(P) >= 20 and len(V) >= 5 and all(limits.entry(n)["見る"] for n in [*P, *V]), "検証の姿勢の一覧が欠けています")
    return dict(checked="体を限界まで動かす姿勢と動きの一覧を読んだ", poses=len(P), moves=len(V))


def run_notesask(folder):
    from .notes_ask import page
    html = page().decode("utf8")
    need("--halo:" in html and "/*THEME*/" not in html, "画面の色を読めません")
    need("https://" not in html, "画面が外の部品を使っています")
    return dict(checked="画面の中身を端末の中だけで組んだ", kb=round(len(html) / 1024))


def run_desk(folder):
    import tkinter
    root = tkinter.Tk()
    root.withdraw()
    try:
        root.update()
        return dict(checked="Tkの窓を隠したまま開いて閉じた", tk=str(root.tk.call("info", "patchlevel")))
    finally:
        root.destroy()


def _diagnostic_json(data):
    """重複した判定や表現できない数値を合格結果に混ぜない。"""
    from math import isfinite

    def unique(pairs):
        result = dict(pairs)
        if len(result) != len(pairs):
            raise ValueError("診断結果に重複した項目があります")
        return result

    def finite(token):
        value = float(token)
        if not isfinite(value):
            raise ValueError("診断結果の数値が有限ではありません")
        return value

    result = json.loads(data, object_pairs_hook=unique, parse_float=finite, parse_constant=finite)
    # エスケープされた孤立サロゲートは読めても、診断全体をUTF-8で出力できなくなる。
    json.dumps(result, ensure_ascii=False).encode("utf8")
    return result


def _movie_read(cmd):
    out = subprocess.run(cmd, stdin=subprocess.DEVNULL, capture_output=True, timeout=20)
    # -v error でも一部のコマだけ読めない場合は、終了値が0のままになる。
    if out.returncode or out.stderr.strip():
        reason = out.stderr.decode("utf8", "replace").strip()[-300:]
        raise RuntimeError(f"動画を読み直せません（{Path(cmd[0]).name} 終了値 {out.returncode}）{reason}")
    return out.stdout


def _movie_reader(path, initial, label):
    """時刻・映像・音声を別々に開く。各読み取りの前後で同じ出力か確認する。"""
    from .film import video

    def same_movie():
        need(video._file_state(path) == initial, f"診断中に{label}が変更されました。再度診断してください")

    def read_movie(cmd):
        same_movie()
        data = _movie_read(cmd)
        same_movie()
        return data

    return read_movie, same_movie


def _matches_samples(value, expected):
    """ffprobeの小数6桁の丸めを許し、48 kHzの半標本以上の差を検出する。"""
    return not isinstance(value, bool) and abs(float(value) * 48000 - expected) < .5


def _frame_timing(frame, start, length):
    """ffprobeの推定時刻に加え、格納された表示時刻と再生する長さも照合する。"""
    def matches(key, expected):
        # 新旧の項目が併記された場合、片方だけのずれも見逃さない。
        values = [frame[k] for k in (key, "pkt_" + key) if k in frame]
        return bool(values) and all(_matches_samples(value, expected) for value in values)

    return (_matches_samples(frame["best_effort_timestamp_time"], start)
            and matches("pts_time", start) and matches("duration_time", length))


def _movie_audio_times(info, expected):
    """波形だけに戻すと見えない、再生途中の隙間や重なりを調べる。"""
    def stereo(item):
        return (type(item.get("channels")) is int and item["channels"] == 2
                and item.get("channel_layout", "stereo") in ("stereo", "unknown"))

    try:
        track, = (s for s in info["streams"] if s["codec_type"] == "audio")
        need(str(track["sample_rate"]) == "48000" and stereo(track),
             "動画の音声が48 kHz・ステレオではありません")
        need(_matches_samples(track["start_time"], 0), "動画の音声の開始時刻が合いません")
        need(_matches_samples(track["duration"], expected),
             f"動画の音声の再生時間が合いません（{expected}標本を指定）")
        offset = 0
        for frame in info["frames"]:
            if frame["media_type"] != "audio":
                continue
            need(stereo(frame), f"動画の音声がステレオではありません（{offset}標本の後）")
            count = frame["nb_samples"]
            need(type(count) is int and count > 0, "動画の音声の標本数が不正です")
            # この出力のAACは1ブロック1024標本。末尾だけは復号時に余白が除かれる場合もある。
            need(min(1024, expected - offset) <= count <= 1024,
                 f"動画の音声の再生時刻とブロックの標本数が合いません（{offset}標本の後、{count}標本）")
            # AACの最終ブロックには余白が付く。再生するのは指定した長さまで。
            need(offset < expected and _frame_timing(frame, offset, min(count, expected - offset)),
                 f"動画の音声の再生時刻か長さが合いません（{offset}標本の後）")
            offset += count
    except (ValueError, TypeError, KeyError, OverflowError) as e:
        raise RuntimeError("ffprobeで動画の音声の形式・再生時刻を確認できません") from e
    need(expected <= offset < expected + 1024, "動画の音声の標本数が合いません")


def _movie_tracks(info, audio):
    """試写と診断用MP4のトラック構成と、復号された各コマの所属を確認する。"""
    formats = {"video": ("h264", "mpeg4")}
    if audio:
        formats["audio"] = ("aac",)
    tracks = {}
    for stream in info["streams"]:
        kind = stream["codec_type"]
        need(audio or kind != "audio", "無音の試写に音声があります")
        need(kind in formats and kind not in tracks, "動画のトラックが余分か重複しています")
        need(stream["codec_name"] in formats[kind], f"動画の圧縮形式が違います（{kind}）")
        index = stream["index"]
        need(type(index) is int and index >= 0 and index not in tracks.values(), "動画のトラック番号が不正です")
        tracks[kind] = index
    need(tracks.keys() == formats.keys(), "動画に必要なトラックがありません")
    for frame in info["frames"]:
        index = frame["stream_index"]
        need(type(index) is int and tracks.get(frame["media_type"]) == index,
             "動画のコマとトラック番号が一致しません")


def _movie_orientation(item, label):
    """画素寸法が変わらない反転や回転も、再生時の変換があれば見つける。"""
    entries = item.get("side_data_list", [])
    need(isinstance(entries, list), f"{label}の表示情報を確認できません")
    identity = ((65536, 0, 0), (0, 65536, 0), (0, 0, 1073741824))
    for entry in entries:
        need(isinstance(entry, dict), f"{label}の表示情報を確認できません")
        if entry.get("side_data_type") != "Display Matrix":
            continue
        # ffprobeのrotationは角度だけなので、0度でも鏡像や平行移動があり得る。
        rotation = entry.get("rotation", 0)
        need(type(rotation) in (int, float) and rotation == 0, f"{label}に回転が指定されています")
        matrix = entry.get("displaymatrix")
        need(isinstance(matrix, str), f"{label}の表示行列を確認できません")
        lines = matrix.strip().splitlines()
        need(len(lines) == 3, f"{label}の表示行列を確認できません")
        for i, (line, row) in enumerate(zip(lines, identity)):
            number, _, values = line.partition(":")
            need(number.strip() == f"{i:08d}" and values.split() == list(map(str, row)),
                 f"{label}の表示行列が元の向きや位置と一致しません")


def _movie_geometry(item, expected, label):
    """復号器が出力を一定の寸法に揃える前に、各コマと再生時の縦横比を確かめる。"""
    width, height = item.get("width"), item.get("height")
    _movie_orientation(item, label)
    need(type(width) is int and type(height) is int and (width, height) == expected,
         f"{label}の大きさが違います（{width}×{height}）")
    for key, w, h in (("sample_aspect_ratio", 1, 1), ("display_aspect_ratio", width, height)):
        # 正方画素のH.264などでは比率の指定が省かれる。
        if key not in item or item[key] in ("N/A", "0:1"):
            continue
        a, _, b = str(item[key]).partition(":")
        need(a.isdecimal() and b.isdecimal() and int(a) > 0 and int(a) * h == int(b) * w,
             f"{label}の表示比率が指定と違います（{key}={item[key]}）")


def _movie_colors(item, label):
    """RGBへ戻すと失われる、再生機器向けの色指定も出力設定と照合する。"""
    need(item.get("pix_fmt") == "yuv420p", f"{label}の画素形式がyuv420pではありません")
    # MPEG-4などで省略される色指定は不一致に数えない。
    for key, expected in (("color_range", "tv"), ("color_space", "bt709"),
                          ("color_primaries", "bt709"), ("color_transfer", "iec61966-2-1")):
        if key in item:
            need(item[key] in (expected, "unknown", "unspecified"),
                 f"{label}の色指定が違います（{key}={item[key]}、指定は{expected}）")


def _movie_scan(stream, frames):
    """24 fpsの試写で、時刻に現れないフィールドの交互表示や繰り返しを検出する。"""
    # MPEG-4では全体の走査方式がunknownでも各コマの指定を取得できる。
    need(stream.get("field_order", "unknown") in ("progressive", "unknown"),
         "動画の走査方式がプログレッシブではありません")
    for i, frame in enumerate(frames, 1):
        interlaced = frame.get("interlaced_frame", 0)
        repeat = frame.get("repeat_pict", 0)
        need(type(interlaced) in (int, bool) and not interlaced,
             f"動画の{i}コマ目の走査方式がプログレッシブではありません")
        need(type(repeat) is int and repeat == 0, f"動画の{i}コマ目に繰り返しの指定があります")


def _movie_times(path, read_movie, expected_size, count, *, audio):
    """診断用の24 fpsの動画。復号後の画素や波形だけでは分からない再生時刻も確認する。"""
    from fractions import Fraction
    from .film import video
    colors = "pix_fmt,color_range,color_space,color_primaries,color_transfer"
    raw = read_movie([str(video.ffprobe()), "-v", "error", "-show_entries",
                       f"stream={colors},index,codec_type,codec_name,width,height,sample_aspect_ratio,display_aspect_ratio,"
                       "avg_frame_rate,field_order,sample_rate,channels,channel_layout,start_time,duration:"
                       f"frame={colors},stream_index,media_type,width,height,sample_aspect_ratio,channels,channel_layout,"
                       "interlaced_frame,repeat_pict,best_effort_timestamp_time,pts_time,pkt_pts_time,"
                       "duration_time,pkt_duration_time,nb_samples:"
                       "stream_side_data=side_data_type,rotation,displaymatrix:"
                       "frame_side_data=side_data_type,rotation,displaymatrix", "-of", "json", str(path)])
    try:
        info = _diagnostic_json(raw)
        _movie_tracks(info, audio)
        stream, = (s for s in info["streams"] if s["codec_type"] == "video")
        fps = Fraction(stream["avg_frame_rate"])
        need(_matches_samples(stream["start_time"], 0), "動画の映像の開始時刻が合いません")
        length_ok = _matches_samples(stream["duration"], count * 2000)
        frames = [f for f in info["frames"] if f["media_type"] == "video"]
        _movie_geometry(stream, expected_size, "動画")
        _movie_colors(stream, "動画")
        _movie_scan(stream, frames)
        for i, frame in enumerate(frames, 1):
            _movie_geometry(frame, expected_size, f"動画の{i}コマ目")
            _movie_colors(frame, f"動画の{i}コマ目")
        times_ok = all(_frame_timing(frame, k * 2000, 2000) for k, frame in enumerate(frames))
    except (ValueError, TypeError, KeyError, ZeroDivisionError, OverflowError) as e:
        raise RuntimeError("ffprobeで動画の大きさ・再生速度・再生時間・各コマの時刻を確認できません") from e
    need(len(frames) == count, f"動画のコマ数が合いません（{len(frames)}コマ）")
    need(fps == 24 and times_ok,
         "動画の再生速度かコマの時刻が合いません（毎秒24コマを指定）")
    # コマの開始時刻だけでは、最終コマがいつまで表示されるか分からない。
    need(length_ok, f"動画の映像の再生時間が合いません（{count}コマを指定）")
    if audio:
        _movie_audio_times(info, count * 2000)
    return len(frames), int(fps), expected_size


def _frame_errors(rgb, reference):
    """8×8画素ごとに各色の平均絶対誤差を測る。診断用の寸法は8の倍数。"""
    import numpy as np
    count, height, width, channels = reference.shape
    delta = np.abs(rgb.astype(np.int16) - reference)
    return delta.reshape(count, height // 8, 8, width // 8, 8, channels).mean(axis=(2, 4))


def _check_aac_length(pcm, expected, label):
    """ステレオ16ビット。再生範囲を含む最終AACブロックの末尾まで余白を許す。"""
    limit = (expected + 1023) // 1024 * 1024
    count, tail = divmod(len(pcm), 4)
    need(not tail, f"{label}の音声の長さが合いません（末尾の標本が{tail}バイトで途切れています）")
    need(expected <= count <= limit,
         f"{label}の音声の長さが合いません（{expected}〜{limit}標本に対し{count}標本）")


def _check_audio_peak(delta, label):
    """診断の原音の最大振幅は6000。平均すると隠れる単発の大きなずれを調べる。"""
    import numpy as np
    error = np.abs(delta.reshape(-1, 2))
    index, channel = divmod(int(error.argmax()), 2)
    need(error[index, channel] <= 6000,
         f"{label}の音声に急な波形のずれがあります（{'左右'[channel]}、{index + 1}標本目）")


def run_movie(folder):
    import wave
    import numpy as np
    from .film import video
    frames = np.zeros((12, 64, 96, 3), np.uint8)
    # 無彩色だけでは、白黒化や赤・青の取り違えを検出できない。
    for channel, x in enumerate((16, 40, 64)):
        frames[:, :8, x:x+16, channel] = 216
    for k, f in enumerate(frames):
        f[16:48, 4 * k:4 * k + 24] = 220
    path = Path(folder) / "動画.mp4"
    expected = frames.mean(axis=3) > 110
    # 毎秒24コマ・48 kHz。2コマ目は左、最終コマは右だけに検査音を入れる。
    sound = Path(folder) / "検査音.wav"
    samples = np.zeros((24000, 2), dtype="<i2")
    samples[2000:4000, 0] = samples[22000:, 1] = np.where(np.arange(2000) // 12 % 2, 6000, -6000)
    with wave.open(str(sound), "wb") as wav:
        wav.setparams((2, 2, 48000, 0, "NONE", ""))
        wav.writeframes(samples.tobytes())
    encoder = video.write(path, frames, 24, audio=sound).get("encoder")
    initial = video._file_state(path)
    need(initial is not None and initial[2] > 0, "診断用の動画がないか空です")
    read_movie, same_movie = _movie_reader(path, initial, "動画")
    count, fps, size = _movie_times(path, read_movie, (96, 64), len(frames), audio=True)
    # 時刻の補正でコマが複製・間引きされないよう、そのまま読む。余分な1コマも検出する。
    pixels = read_movie([str(video.ffmpeg()), "-v", "error", "-xerror", "-threads", "1", "-i", str(path),
                          "-map", "0:v:0", "-vsync", "0", "-frames:v", "13", "-pix_fmt", "rgb24", "-f", "rawvideo", "-"])
    need(len(pixels) == frames.size, "動画を12コマ分の画像に戻せません")
    # 圧縮による細かな濃淡の差は許し、四角の位置と面積を全コマで比べる。
    rgb = np.frombuffer(pixels, np.uint8).reshape(frames.shape)
    actual = rgb.mean(axis=3) > 110
    for k, mismatch in enumerate((actual != expected).mean(axis=(1, 2))):
        need(mismatch < .01, f"動画の{k + 1}コマ目が見本と合いません。動きと順序を確認してください")
    # 二値化で消える色かぶりや明暗の崩れは、8×8画素ごとに各色の平均絶対誤差で調べる。
    errors = _frame_errors(rgb, frames)
    # mpeg4では正常な緑の見本でも色変換と圧縮を通すと約34階調の差が出る。
    for k, blocks in enumerate(errors):
        need(blocks.max() <= 48, f"動画の{k + 1}コマ目の明るさか色が見本と合いません")
    pcm = read_movie([str(video.ffmpeg()), "-v", "error", "-xerror", "-threads", "1", "-i", str(path),
                       "-map", "0:a:0", "-t", "0.53", "-f", "s16le", "-"])
    _check_aac_length(pcm, len(samples), "動画")
    audio = np.frombuffer(pcm, "<i2", count=samples.size).reshape(12, 2000, 2).astype(float)
    rms = np.sqrt(np.mean(audio[:, 128:-128] ** 2, axis=1))
    active = samples.reshape(12, 2000, 2)[:, 1000] != 0
    need((rms[active] > 1000).all() and (rms[~active] < 500).all(), "動画の音声の左右か時刻が合いません")
    # 1コマの平均音量だけでは短い欠落や直流への置換を見逃す。100標本ずつ元の波形と照合。
    # AACのにじみを許し、検査音は振幅の半分、無音区間はその半分までの実効誤差を許す。
    reference = samples.reshape(-1, 100, 2)
    delta = audio.reshape(reference.shape) - reference
    error = np.sqrt(np.mean(delta ** 2, axis=1))
    tone = reference[:, 0] != 0
    need((error[-4:, 1] < 3000).all(), "動画の音声の末尾が欠けているか波形が違います")
    need((error[tone] < 3000).all(), "動画の検査音の波形が合いません")
    need((error[~tone] < 1500).all(), "動画の無音区間に余分な音があります")
    _check_audio_peak(delta, "動画")
    same_movie()
    return dict(checked="MP4を読み直し、大きさ・映像の長さ・全12コマの時刻と四角の動き、明るさと色・音声の再生時刻、左右、波形、無音区間、末尾を照合",
                encoder=encoder, frames=count, fps=fps, size=list(size), audio_samples=len(samples))


def run_sound(folder):
    import numpy as np
    from . import sound
    x = np.asarray(sound.step("grass", 1))
    need(np.isfinite(x).all() and np.abs(x).max() > .01, "音の波形が空か壊れています")
    return dict(checked="草の足音の波形を計算", samples=len(x), rate=sound.SR)


def run_speaker(folder):
    from .core.geom import dll
    d = dll()
    try:
        if not d.ha_open():
            how = "再生デバイスをつないでください。" + ("Linux では libpulse0（sudo apt install libpulse0）も要ります。" if sys.platform == LINUX else "")
            raise Lack("音の出る先がありません", how + "無くても音なしで動きます")
    finally:
        d.ha_close()
    return dict(checked="出力先を開いて閉じた。音は鳴らしていない")


def run_monoresume(folder):
    import ctypes as ct
    import numpy as np
    from types import SimpleNamespace
    from .acoustics.device_state import mono, restore_mono
    if sys.platform == WIN:
        from .core.geom import dll
        d = dll()
        if not d.ha_open():
            raise Lack("音声の出力先がありません", "音声機器を接続して再検査してください")
    else:
        from .core.native import load
        d = load("sound")
        need(d.ha_silent(), "SDLの無音検査を開始できません")
    try:
        wave = np.zeros(96000, np.float32)
        bank = SimpleNamespace(d=d, id={"test":[0]}, set={"test":[wave]})
        need(d.ha_load(0, ct.c_void_p(wave.ctypes.data), len(wave)), "無音の登録に失敗しました")
        need(d.ha_play(0, ct.c_float(.25), ct.c_float(-.5), ct.c_float(1.25)), "単発音を開始できません")
        saved = mono(bank)
        need(len(saved)==1, "単発音の保存には音声ライブラリの更新が必要です")
        restore_mono(bank, [])
        need(not mono(bank), "単発音が残っています")
        restore_mono(bank, saved)
        live = mono(bank)
        need(len(live)==1 and live[0][4:]==(.25, -.5, 1.25), "再開後の音量・定位・速度が違います")
    finally:
        d.ha_close()
    return dict(checked="無音を登録し、単発音の保存・消去・再開を照合")


def run_mixer(folder):
    from .acoustics import fast
    d = fast.library()
    need(d is not None, "高速版を読み込めません。engine/build_audio.cmd（Windows以外は python engine/build_native.py）を実行してください")
    # 反射は、入っている中で新しい版を使う。全部無いときだけ作り直しが要る。
    echo = [v for v in range(8, 4, -1) if hasattr(d, f"ha_echo_v{v}")]
    need(echo, "反射の関数がない古いDLLです。engine/build_audio.cmd を実行してください")
    return dict(checked="読み込みと関数の有無だけ", echo_version=echo[0])


def run_hearing(folder):
    """立体音響：高速版と NumPy 版で同じ音になり、左右と距離の向きが合うか。"""
    import numpy as np
    from .acoustics.hearing import resolve
    from .acoustics.hearing.engine import Engine, library
    from .acoustics.hearing.offline import run
    need(library() is not None, "高速版を読み込めません。engine/build_hearing.cmd（Windows以外は python engine/build_native.py hearing）を実行してください")
    x = np.random.default_rng(1).normal(0, .1, 4800).astype(np.float32)
    ear = (np.zeros(3), np.array([1., 0, 0]), np.array([0., 1, 0])), 0
    def play(pos, native=True):
        engine = Engine(resolve("響きなし リアル"), dict(ref=2., doppler=1.), 1, native=native)
        return run(engine, [(x, dict(kind="hit", t=0., pos=pos))], 12000, lambda t: ear)
    a, b, far = play([3., 0, 0]), play([3., 0, 0], False), play([30., 0, 0])
    diff = float(np.abs(a-b).max()/np.abs(b).max())
    level = (a**2).sum(0)
    need(diff < 1e-4 and level[1] > 4*level[0] and (far**2).sum() < .8*(a**2).sum(), "立体音響の計算が合いません")
    return dict(checked="右の音が右で大きく、遠い音が小さく、2つの計算が一致", difference=diff)


def run_expression(folder):
    import numpy as np
    from types import SimpleNamespace
    from .control.expression_review import pixels
    from .core.geom import Tree
    from .core.render import perspective
    v = np.array([[-.4,-.4,-2.],[.4,-.4,-2.],[0.,.4,-2.]])
    tri = np.array([[0,1,2]])
    tree = Tree(v,tri)
    def first(o,d,*bounds):
        depth,owner = tree.ray(o,d)
        return depth,owner,None
    scene = SimpleNamespace(view=np.eye(4),proj=perspective(45.,1.),parts=["顔"],first=first)
    row = pixels(scene,"顔",v,v+[.1,0,0],tri,(64,64),1.)
    need(row["moving"]==row["visible"]>0 and 3<row["max_px"]<4,"顔の移動画素の検査に失敗しました")
    return dict(checked="表情を外した位置と画素中心の距離を確認", pixels=row["moving"])


def run_exposure(folder):
    import numpy as np
    from types import SimpleNamespace
    from .control.exposure_review import observations
    from .core.geom import Tree
    from .core.render import perspective
    tree = Tree(np.array([[-1., -1., -2.], [1., -1., -2.], [0., 1., -2.]]), np.array([[0,1,2]]))
    def first(eye, direction, *args):
        distance, face = tree.ray(eye, direction)
        return distance, face, None
    camera = SimpleNamespace(view=np.eye(4), proj=perspective(45., 1.), parts=["板"], first=first)
    points = np.array([[0., 0., z] for z in (-2., -3., -1., 1.)])
    statuses = [x["status"] for x in observations(camera, points, [640,640])]
    need(statuses == ["visible", "hidden", "unmeasured", "outside"], "交線の遮蔽判定に差があります")
    return dict(checked="各コマの交線の露出・遮蔽・未測定・画面外を確認")


def run_rust(folder):
    import numpy as np
    (a, p), (b, q) = _still(folder), _still(folder, "rust")
    need(np.array_equal(p, q), "Rust版とPython版の確認図が違います")
    need(Path(a["glb"]).read_bytes() == Path(b["glb"]).read_bytes(), "Rust版とPython版のGLBが違います")
    return dict(checked="同じ小物をPython版とRust版で作り、画素とGLBの一致を確認")


def run_clouds(folder):
    import numpy as np
    from . import spec
    from .core.render import look_at, perspective
    from .integration.clouds import check
    d = spec.normalize({})
    r = _renderer()
    view = look_at([0, 0, 1], [0, 1, 2])
    def sky(cover):
        layer = dict(base=50, height=25, density=.2, coverage=cover)
        volume = check(dict(layers=[layer], steps=12))
        air = dict(d["world"]["sky"], volume=volume)
        return r.frame(view, perspective(60, 1.5), air, d["look"], (192,128), ss=1).astype(int)
    a, b, c = sky(0), sky(1), sky(0)
    change = float(np.mean(abs(b-a)))
    need(change > 1 and np.array_equal(a,c), "体積雲の表示または晴天への復帰を確認できません")
    return dict(checked="晴天、体積雲、晴天の順に描画して変化と復帰を照合", mean_change=change)


def run_rapier(folder):
    from .physics import rapier
    with rapier.ShardWorld() as w:
        w.add_plane()
        w.add_box([.1]*3,pos=[0,0,.1])
        for _ in range(4):
            w.step()
        need(len(w.contact_rows)>0 and w.transforms().shape==(2,12),"接触と姿勢を取得できません")
        return dict(checked="版・接触と描画姿勢の一括取得",version=w.lib.ei_version().decode(),workers=w.workers)


def look_shards():
    from .integration.runtime import bridge
    path=bridge(parallel=True)
    if not path.is_file():
        raise Lack("Rapierの並列版がありません","python engine/build_rapier.py --parallel")
    return dict(path=str(path))


def look_wall_view():
    return dict(render=look_render(),physics=look_rapier())


def run_wall_view(folder):
    import numpy as np
    from .integration.instant import Frame60,ImpactWall
    from .integration.shards import wall_design
    from .integration.wall_view import WallView
    design,hit=wall_design(1024,38.)
    hit.pop('t')
    with ImpactWall(design,rest=True) as wall,Frame60(wall) as clock:
        view=WallView(wall)
        start=view.draw(wall.poses())
        need(wall.tick==0,"表示準備中に時刻が進みました")
        _,_,image=clock.step(view.stream(),hit)
        need(wall.tick==2 and image.shape==(540,960,3) and not np.array_equal(start,image),
             "打撃後の画像が更新されません")
        return dict(checked="1,024個、先読み0、1コマを描画してRGB読戻し。速度は別試験",
                    native=bool(view.native))


def run_instant_wall(folder):
    from .integration.instant import ImpactWall
    from .integration.shards import wall_design
    design,hit=wall_design(1024,38.)
    hit.pop('t')
    with ImpactWall(design) as wall:
        need(wall.tick==0,"入力前に進んでいます")
        t,p,c,_=wall.step(hit)
        need(t==0 and p.shape==(1024,12) and len(c)>0 and wall.tick==1,
             "初撃で姿勢と接触を取得できません")
    return dict(checked="1,024個の箱・初撃1刻み、先読みなし。速度と描画は別試験")


def run_shards(folder):
    from .integration.shards import create,ShardStream
    with create("stack",512,4,10.) as world:
        with ShardStream(world,steps=32,count=512) as frames:
            rows=list(frames)
        need(len(rows)==32 and rows[-1][1].shape==(512,12) and any(len(r[2]) for r in rows),
             "破片の姿勢と接触の受け渡しを確認できません")
        return dict(checked="512個・32刻みの先行計算と受け渡し。速度は別に測定",workers=world.workers)


def look_overlap():
    from .overlap import solver
    if not solver.DLL.is_file():
        raise Lack("bin/halo_overlap.dll がありません", "engine\\build_overlap.cmd")
    return {**(CORE() or {}), **modules(("scipy", "scipy"))}


def run_overlap(folder):
    import numpy as np
    from .overlap import rest, solver
    x = np.linspace(-.05, .05, 9); X, Y = (a.ravel() for a in np.meshgrid(x, x, indexing="ij")); i = np.arange(81).reshape(9, 9)
    a, b, c, d = i[:-1, :-1].ravel(), i[1:, :-1].ravel(), i[1:, 1:].ravel(), i[:-1, 1:].ravel(); T = np.r_[np.c_[a, b, c], np.c_[a, c, d]]
    V, U = np.c_[X, Y, 0 * X], np.c_[X, Y, .008 + .003 * np.sin(X * 90)]
    cloth = lambda n, V, G: dict(name=n, V=V, R=V, T=T, X=G, fixed=False, pull=np.full(81, .1), off=np.full(81, .003))
    goal = np.stack([U - [0, 0, .008 * f / 10] for f in range(11)]); body = np.repeat((V - [0, 0, .03])[None], 11, 0)
    Y, note = solver.solve(dict(fps=30, seconds=10 / 30, cloths=[cloth("下", V, np.repeat(V[None], 11, 0)), cloth("上", U, goal)], body=dict(X=body, T=T)), dict(pairs=100000))
    need(rest.left({"下": [V, T], "上": [goal[-1], T]}) and not rest.left({k: [y[-1].astype("f8"), T] for k, y in Y.items()}), "突き抜ける目標で、布が交わりました")
    return dict(checked="突き抜ける目標の布2枚を、交わらせずに解いた", GPU_ms=note["GPU_ms"])


def look_dressing():
    from .dressing import solver
    if not solver.available()["ppf"]:
        raise Lack(f"布の本計算の ppf を使えません（{solver.BACKENDS['ppf']['find']() or '未導入'}）", "docs/着脱.md の「計算器」")
    from .geo import backend
    try:
        backend("igl")
    except (ImportError, OSError, RuntimeError, ValueError) as e:
        raise Lack(f"libigl を読めません（{e}）", "python engine/setup_geo.py")
    return modules(("scipy", "scipy"))


def run_dressing(folder):
    import numpy as np
    from .dressing import mesh, solver
    x = np.linspace(-.06, .06, 9); X, Y = (a.ravel() for a in np.meshgrid(x, x, indexing="ij")); i = np.arange(81).reshape(9, 9)
    a, b, c, d = i[:-1, :-1].ravel(), i[1:, :-1].ravel(), i[1:, 1:].ravel(), i[:-1, 1:].ravel(); T = np.r_[np.c_[a, b, c], np.c_[a, c, d]]
    B = np.array([[-.02, -.02, .05], [.02, -.02, .05], [.02, .02, .05], [-.02, .02, .05], [0, 0, .01]]); F = np.array([[0, 1, 2], [0, 2, 3], [1, 0, 4], [2, 1, 4], [3, 2, 4], [0, 3, 4]])
    s = solver.Scene([solver.Cloth("布", np.c_[X, Y, 0 * X + .07], T, "絹")], [solver.Body("台", F, np.array([0., .3]), np.stack([B, B]))], .3)
    r = solver.solve(s, Path(folder) / "dressing"); Z = r["clothes"]["布"].astype(float)
    need(Z[-1][:, 2].min() < Z[0][:, 2].min() - .005 and not any(mesh.crossing(B, F, z, mesh.edges(T)) for z in Z), "落ちた布が台を通り抜けたか、動きませんでした")
    return dict(checked="落ちた布が、台を通り抜けずに掛かった", 計算_秒=r["report"]["total_seconds"])


def run_rubble(folder):
    from .vfx import fracture
    fracture.library()
    return dict(checked="読み込みと関数の有無だけ")


def run_cad_cross(folder):
    from .cad.design import parse,read
    from .cad.kernel import build
    def sample(name):
        doc = read(ROOT/"projects/cad_sample"/(name+".json"))
        rows,values,_ = parse(doc)
        return build(rows,values,doc["unit"])[name].stats
    cell = sample("cell")["partition"]
    need(cell["cells"]==2 and len(cell["face_sources"])==6,"内部点で選ぶ領域が変わりました")
    wall = sample("folded")
    need(wall["solids"]==1 and wall["self_check"] and len(wall["offset"]["layers"])==2,"三面の角の厚み検査に失敗")
    probe = sample("groove")["wall_probe"]
    need(abs(probe["minimum_mm"]-.12)<1.e-6 and probe["local"]["adjacent_pairs"],"谷の肉厚が不正です")
    return dict(checked="自由曲面の一括交差・端面・拡張探索",cells=cell["cells"],minimum_mm=probe["minimum_mm"])


def run_cad_shell(folder):
    from .cad.design import parse,read
    from .cad.kernel import build
    from .cad.__main__ import build as export_cad
    def sample(name):
        doc = read(ROOT/"projects/cad_sample"/(name+".json"))
        rows,values,outputs = parse(doc)
        return build(rows,values,doc["unit"])[next(iter(outputs))]
    shield = sample("shield").stats
    need(shield["solids"]==1 and shield["offset"]["offsets_mm"]==[.6,-.6],"中心面の両側を結合できません")
    wall = sample("spindle").stats["wall_probe"]
    need(abs(wall["minimum_mm"]-.3)<1.e-6 and wall["local"]["surface_hits"],"くびれが見つかりません")
    # IGESのネイティブ出力が終了時に流れるため、交換は専用プロセスで実行する。
    report = export_cad(ROOT/"projects/cad_sample/shield_skin.json",Path(folder)/"skin",
                        target="game",iges=True)
    transfer = report["outputs"]["plate"]["iges"]
    need(transfer["shared_edges"]==2,"IGESの継ぎ目が変わりました")
    return dict(checked="中心面・くびれ・縫合IGES",minimum_mm=wall["minimum_mm"],iges=transfer)


def run_cad_form(folder):
    from .cad.design import parse,read
    from .cad.kernel import build
    results = {}
    for name in ("angle","band","neck"):
        doc = read(ROOT/"projects/cad_sample"/(name+".json"))
        rows,values,_ = parse(doc)
        stats = build(rows,values,doc["unit"])[name].stats
        need(stats["solids"]==1 and stats["self_check"], "閉立体の検査に失敗 "+name)
        if name=="angle":
            need(abs(stats["volume_mm3"]-1840)<1.e-5,"折れ目の厚みが不正です")
        if name=="band":
            need(stats["stations"]["closed"] and max(stats["stations"]["max_error_mm"])<.01,"閉路の断面が不正です")
        if name=="neck":
            need(abs(stats["wall_probe"]["minimum_mm"]-.3)<1.e-6,"くびれの直径が不正です")
        results[name] = stats["volume_mm3"]
    return dict(checked="折れ目・閉路・同一面の肉厚",volume_mm3=results)


def run_cad(folder):
    from .cad import kernel
    from OCP.BRepPrimAPI import BRepPrimAPI_MakeBox
    from OCP.GProp import GProp_GProps
    from OCP.BRepGProp import BRepGProp
    g = GProp_GProps()
    BRepGProp.VolumeProperties_s(BRepPrimAPI_MakeBox(10., 20., 30.).Shape(), g)
    need(abs(g.Mass() - 6000) < 1e-6, "箱の体積が合いません")
    return dict(checked="箱を作り、体積を照合", ocp=kernel.OCP.__version__)


def run_geo(folder):
    from .geo import _LIBS, backend
    for name in _LIBS:
        backend(name)
    return dict(checked="4つとも読み込み", libraries=list(_LIBS))


def run_contact(folder):
    from .move import layers
    need(layers.native() is not None, "読み込めません。engine/build_contact.cmd を実行してください")
    return dict(checked="読み込みと関数の有無だけ" + ("" if sys.platform == WIN else "。コマの間の検査は sweep で確かめる"))


def run_pierce(folder):
    from .motion_studio import pierce_fast
    need(pierce_fast.native() is not None, "読み込めません。engine/build_pierce.cmd（Windows以外は python engine/build_native.py）を実行してください")
    return dict(checked="読み込みと関数の有無だけ")


def run_scan(folder):
    from .move import audit_fast
    need(audit_fast.native() is not None, "読み込めません。engine/build_scan.cmd（Windows以外は python engine/build_native.py scan）を実行してください")
    return dict(checked="読み込みと関数の有無だけ")


def run_footprint(folder):
    from .world import deformation
    need(deformation._native() is not None, "読み込めません。engine/build.cmd（Windows以外は python engine/build_native.py footprint）を実行してください")
    return dict(checked="読み込みと関数の有無だけ")


def run_trace(folder):
    import numpy as np
    from .lighting.rays import Rays
    Rays(np.array([[-1, -1, 0], [1, -1, 0], [0, 1, 0]], float), np.array([[0, 1, 2]]), backend="dxr")
    return dict(checked="DXRを開き、三角形1枚を登録")


def run_denoise(folder):
    import numpy as np
    from .lighting import denoise
    image = np.ones((32, 32, 3, 3), np.float32) * .5
    image[:, :, 0] += np.random.default_rng(1).normal(0, .1, (32, 32, 3))
    out = np.asarray(denoise.clean(image))
    need(np.isfinite(out).all() and out.std() < image[:, :, 0].std() * .5, "ざらつきが減っていません")
    return dict(checked="ざらついた32×32の絵をならし、ばらつきの減少を確認")


def run_cv(folder):
    import cv2
    import numpy as np
    a = np.zeros((40, 40), np.uint8)
    cv2.rectangle(a, (10, 10), (29, 29), 255, -1)
    contours, _ = cv2.findContours(a, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    need(len(contours) == 1 and cv2.boundingRect(contours[0]) == (10, 10, 20, 20), "四角の輪郭を読めません")
    return dict(checked="四角の輪郭を検出")


async def _listen_local(host):
    """診断で127.0.0.1の待受を許されないときだけ、必要な実行環境を案内する。"""
    try:
        return await host.listen()
    except PermissionError as e:
        if sys.platform != MAC or e.errno not in (errno.EPERM, errno.EACCES):
            raise
        raise Lack(f"この実行環境では端末内の通信を待ち受けられません（{e}）",
                   "127.0.0.1での待受が許可された環境で診断してください") from None


def run_peermotion(folder):
    import asyncio
    import numpy as np
    from .control.network import Client, Host
    from .control.peer_motion import History, pack, decode

    async def trial():
        path = Path(folder)/"start.json"
        game = dict(goal=dict(reach=[5,5]), portals=[dict(at=[0,2], target="end.json")])
        path.write_text(json.dumps(game), "utf8")
        (path.parent/"end.json").write_text(json.dumps(dict(goal=dict(reach=[4,4]))), "utf8")
        host = Host(game, ("a", "b"), project=path, timeout=5)
        clients = [Client(p, game, host.peers, project=path, timeout=5) for p in host.peers]
        history = History()
        try:
            addr = await _listen_local(host)
            await asyncio.gather(*(c.connect(*addr) for c in clients))
            for x in (0., .1):
                pose = pack("a"*64, 0., x, np.eye(3)[None], np.zeros((1,3)), {"smile": x},
                            ("b"*64, np.array([[x,0,0]])))
                await asyncio.gather(clients[0].steps([dict(pos=[x,0])], motion=pose),
                                     clients[1].step([1,0]))
                tick, rows = clients[1].frames[-1]
                history.push(tick, rows[0]["pos"], decode(rows[0]["motion"]))
            pos, pose = history.sample(1/120)
            need(0 < pos[0] < .1 and pos[0] == pose.face["smile"], "位置と表情の補間が一致しません")
            need(pose.cloth and abs(pose.cloth[1][0,0]-pos[0]) < 1e-6, "布の補間が一致しません")
            await asyncio.gather(*(c.step([0,2]) for c in clients))
            need(all(c.stages.path.name == "end.json" and c.node.state_hash() == host.node.state_hash()
                     for c in clients), "移動後の場面が一致しません")
        finally:
            for c in clients:
                c.abort()
            await host.close()
    asyncio.run(trial())
    return dict(checked="端末内で2人の姿勢・表情の送受信、補間と場面移動を照合")


def run_network(folder):
    import asyncio
    from .control.network import Client, Host

    async def trial():
        game = dict(start=[0, 0], goal=dict(collect=1),
                    items=[dict(kind="gem", at=[[2., 0.]])])
        peers = ("a", "b")
        host = Host(game, peers, timeout=4)
        clients = [Client(p, game, peers, timeout=4) for p in peers]
        try:
            address = await _listen_local(host)
            await asyncio.gather(*(c.connect(*address) for c in clients))
            await asyncio.gather(*(c.step([2., 0.]) for c in clients))
            await clients[1].close()
            await clients[0].step([1., 0.])
            await clients[1].connect(*address)
            need(host.node.sim.rules.got == 1 and all(
                c.node.state_hash() == host.node.state_hash() for c in clients),
                "再参加した端末と進行が一致しません")
        finally:
            for c in clients:
                c.abort()
            await host.close()
    asyncio.run(trial())
    return dict(checked="端末内のTCP接続で2人の同時取得と再参加を照合")


def run_torch(folder):
    import torch
    cuda = torch.cuda.is_available()
    device = "cuda" if cuda else "mps" if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available() else "cpu"
    x = torch.arange(6., device=device).reshape(2, 3)
    need(float((x @ x.T).sum()) == 83., "行列の答えが合いません")
    return dict(checked="小さな行列を計算", device=device)


@dataclass(frozen=True)
class Feature:
    key: str
    name: str
    systems: tuple
    look: object
    run: object = None
    why: str = ""       # 未対応のOSに返す理由
    instead: str = ""   # 使えないときの代わり
    core: bool = False  # 映像とゲームの制作に欠かせない


CORE = file("bin/halo_core.dll", "engine\\build.cmd")
NATIVE = "x64 の Windows・Linux と、Apple Silicon の macOS で動きます"
def run_gait(folder):
    from .motion_studio.gait import doctor
    return doctor(folder)


def run_gaitdesk(folder):
    from .modeling import Mesh,Surface,History
    from .modeling.strain import descendants
    from .motion_studio.gait_desk import split_fans
    item = dict(vertices=[[0,0,0],[1,0,0],[0,1,0],[-1,0,0],[0,-1,0]],faces=[[0,1,2],[0,3,4]])
    need(split_fans(item)==1,"表示用の頂点分離が不一致")
    model = Mesh(item["vertices"],item["faces"],materials=[1,0])
    history = History(Surface(model),[dict(id="a",op="subdiv",scheme="linear")])
    need(descendants(history,0)["glb"]==list(range(6,12)),"細分後の材質順が不一致")
    return dict(checked="制作面の分離と細分後のGLB順を照合。実際の画面選択は別試験")


def look_clothfold():
    return {**look_compute(),**modules(("numpy","numpy"),("scipy","scipy"))}


def run_mesh(folder):
    import numpy as np
    from .core.geom import Material, Part
    from .mesh import find, repair
    n = np.arange(12); at = lambda x, y: x * 12 + y % 12; V = np.array([[np.cos(k / 6 * np.pi) * .01, np.sin(k / 6 * np.pi) * .01, z * .005] for z in range(8) for k in n]); T = np.concatenate([np.stack(q, 1) for z in range(7) for q in ([at(z, n), at(z, n + 1), at(z + 1, n + 1)], [at(z, n), at(z + 1, n + 1), at(z + 1, n)])])
    p = Part("管", V, np.delete(np.r_[T, [[0, 1, 1]]], 40, 0), [Material("無地")]); p.W = {"骨": np.ones(len(V))}
    q = repair.thick(p, repair.one(dict(part=p, seconds=10))["after"]); c = {k: v[0] for k, v in find.places(find.topo(q)).items()}
    need(c["つぶれ"] == 0 and len(q.T) == len(T) and np.array_equal(q.V, V), "面積0の面と小さい穴を直せません")
    return dict(checked="面積0の面と小さい穴の補正")


def run_clothfold(folder):
    import numpy as np
    from .modeling.fold import solve
    from .modeling.fold_curve import choose
    from .cloth_fold_motion import LEVELS
    from .cloth_fold import clearance
    from .core.geom import Tree
    tri = np.array([[2,4,3],[4,0,3],[3,1,2]])
    base = np.array([[[0.,0,0],[8,0,0],[0,8,0],[4,0,0],[0,4,0]]]*2)
    others = np.array([[[4.,-.1,-.1],[4,-.1,.1],[4,.1,0]],[[-.1,4,-.1],[-.1,4,.1],[.1,4,0]]])
    answer = solve(base,np.broadcast_to(np.eye(3),(2,3,3,3)),others,tri,.5,False)
    need(answer is not None,"開放辺2本を分離できません")
    d,_ = answer
    base[:,3:] += d[1:]
    gap = min(clearance(v[tri],o) for v,o in zip(base,others))
    tree = Tree(base[0],tri.astype(np.int32))
    hit = tree.ray(np.array([[1.,1.,1.]]),np.array([0.,0.,-1.]))[1]
    need(gap>.003 and hit[0]>=0 and not d[0].any(),"補正した子面の分離または光線の確認に失敗")
    track = choose([[0,1,1,1,1],[0,-1,-1,-1,-1],[0,-1,-1,-1,1]],LEVELS)
    need(track.tolist()==[1,0,4],"ひだの補正が禁止された姿勢に残っています")
    return dict(checked="2辺の同時補正、子面の分離と光線、姿勢別の補正量",gap_mm=float(gap))


def run_skin_press(folder):
    import numpy as np
    from .softbody.press import Patch, graph, step
    x = np.array([[0.,0.,0.],[.01,0.,0.],[0.,.01,0.],[0.,0.,.001]])
    faces = np.array([[0,1,2]])
    p = Patch(x,faces,graph(x,faces),0,.02)
    delta = np.zeros_like(x)
    p.apply(x,delta,.004*step(.25,5))
    need(delta[0,2]<delta[1,2]<0 and not delta[3].any(), "押す点と離れた面の分離に失敗")
    return dict(center_mm=float(-delta[0,2]*1000), vertices=len(p.ids))


def run_actor_physics(folder):
    from .softbody import settings as cfg
    from .production.soft_settings import run
    p = Path(folder)/"actor-physics"
    p.mkdir()
    actor = {"base":"elyse_body63","hair":{"style":"none"},"outfit":{"type":"none"}}
    cfg.store(p/"project.json",dict(character=actor))
    run(p,"頬の接触、太ももの揺れ",apply=True)
    need(cfg.approved(p,actor) is None,"制作操作がゲームを許可しました")
    cfg.authorize(p,["touch.face"])
    _,gate = cfg.approved(p,actor)
    need(gate["allow"]==["touch.face"],"ゲームの採用範囲が違います")
    return dict(allow=gate["allow"],budget_ms=gate["budget_ms"])


def run_livehands(folder):
    from types import SimpleNamespace as Data
    import numpy as np
    from .core.render import VTX
    from .softbody.live import Surface
    v = np.zeros(3,VTX)
    v["p"] = [[.14,.04,-.06],[.16,.04,-.06],[.15,.055,-.06]]
    v["w"][:,0] = 1
    p = Data(name="skin",V=v["p"],T=np.array([[0,1,2]]))
    st = Data(scale=1.,base=Data(height=1.6,face=p),rig=Data(i={"Chest":0},H=np.zeros((1,3))))
    cast = Data(stages={"a":st},offset={"a":0},parts={"a":{"skin":p}},R=Data(mesh={"skin":(0,v)}),weights=lambda name,part:(v["j"],v["w"]))
    skin = Surface(cast,"a","skin","L")
    M = np.eye(4)[None,:3]
    skin.begin(M,0.)
    hit, = skin.hits(M,np.array([[.15,.045,-.063]]),np.array([2]),.015)
    skin.press(M,hit[1],hit[2],hit[3],.025,hit[4])
    need(hit[0]=="Index" and np.isclose(skin.strength.max(),.003),"指先の接触深さが一致しません")
    return dict(peak_mm=float(skin.strength.max()*1000))


def run_studio_glb(folder):
    from .softbody.studio import bake
    folder = Path(folder)
    design = folder/"wall.json"
    design.write_text('{"building":{},"duration":0.1,"hits":[{"t":0,"impulse":850}]}', "utf8")
    result = bake("fracture", design, folder/"wall.glb")
    need(result["released"] and result["frames"] == 13, "破片の動作保存に失敗")
    return dict(frames=result["frames"], released=result["released"])


def run_softbody(folder):
    import numpy as np
    from .softbody import deform
    region = dict(joint="root", center=[0]*3, radii=[.08]*3, preset="skin",
                  plane=dict(normal=[0, 0, 1], height=[0, .004, 0]))
    moved, info = deform(np.zeros((3, 1, 3)), [{"root": np.eye(4)}]*3, [region], fps=60)
    need(info["contact_ok"] and 0 < moved[2, 0, 2] < moved[1, 0, 2], "肌の接触・復元に失敗")
    result = dict(contact_mm=info["peak_mm"], natupy="未導入（胸のみ任意）")
    if importlib.util.find_spec("natupy") is not None:
        region["chest"] = dict(adult=True, side="L", volume_ml=450)
        deform(np.zeros((3, 1, 3)), [{"root": np.eye(4)}]*3, [region], fps=60)
        result["natupy"] = "0.1.0"
    return result


def run_mapedit(folder):
    import numpy as np
    from PIL import Image
    from .core.glb import Writer
    from .shade import map_blend, map_extract, map_grade, map_relief, map_variants, materialx_pack
    root = Path(folder)
    source, output = root / "source.glb", root / "edited.glb"
    w = Writer()
    vertices = np.eye(3, dtype=np.float32)
    attrs = dict(POSITION=w.acc(vertices, "VEC3", 34962, mm=True),
                 TEXCOORD_0=w.acc(vertices[:, :2].copy(), "VEC2", 34962))
    w.j["materials"].append(dict(name="plate"))
    w.j["meshes"].append(dict(primitives=[dict(attributes=attrs, material=0)]))
    w.j["nodes"].append(dict(mesh=0))
    w.j["scenes"][0]["nodes"].append(0)
    w.save(source)
    for name, value in (("a", 0), ("b", 255)):
        d = root / name
        d.mkdir()
        Image.new("RGB", (32, 32), (value,)*3).save(d / "albedo.png")
        Image.new("RGB", (32, 32), (128, 128, 255)).save(d / "normal.png")
        for key in ("metallic", "roughness"):
            Image.new("L", (32, 32), value).save(d / (key + ".png"))
    Image.new("L", (32, 32), 128).save(root / "mask.png")
    map_blend.blend(root / "a", root / "b", root / "mask.png", root / "mix")
    stamp = np.full((32, 32), 128, np.uint8)
    stamp[8:24, 8:24] = 192
    Image.fromarray(stamp).save(root / "stamp.png")
    result = map_relief.relief(root / "mix", root / "stamp.png", root / "raised")
    need(result["changed_height_pixels"] == 256, "浮き彫りの範囲が違います")
    Image.fromarray(np.where(stamp > 128, 255, 0).astype(np.uint8)).save(root / "part.png")
    grade = map_grade.grade(root / "raised", root / "blue", mask=root / "part.png", tint=(.25, .5, 1.))
    need(grade["changed_pixels"] == 256, "色調整の対象が違います")
    materialx_pack.pack(root / "blue", root / "package")
    materialx_pack.unpack(root / "package", root / "restored")
    with Image.open(root / "restored/height.png") as height:
        need(height.getpixel((10, 10)) == 144, "MaterialXの受け渡しで高さが変わりました")
    map_variants.add(source, root / "restored", output, material="plate", variant="mix")
    info = map_extract.extract(output, root / "back", material="plate", variant="mix")
    for name in info["files"]:
        with Image.open(root / "blue" / name) as a, Image.open(root / "back" / name) as b:
            need(np.array_equal(a, b), f"取り出した{name}の画素が違います")
    return dict(maps=len(info["files"]), size=info["size"], raised_pixels=result["changed_height_pixels"],
                graded_pixels=grade["changed_pixels"])


def run_musclecurve(folder):
    from .motion_studio import muscle_envelope
    rows = [dict(shot=0, frame=i, foot_contact=state)
            for i, state in enumerate(("L", "LR", "R", "", "R", "L"))]
    layers = [dict(line=0, side="R", radius=.08, curve=[[0, 0], [.5, .75], [1, 0]])]
    built, report = muscle_envelope.build(dict(timeline=rows), layers)
    dest = Path(folder) / "strength"
    muscle_envelope.save(dest, built, report)
    values = json.loads((dest / "layers.json").read_text("utf8"))[0]["strength"]
    need(values == [0, 0, .5, .5, 0, 0], "着地と筋の強さが一致しません")
    return dict(frames=len(values), active_frames=report["sides"]["R"]["active_frames"])


def run_headpose(folder):
    import numpy as np
    from .motion_studio import head_gaps, head_performance, head_resample, head_smooth
    root = Path(folder)
    marks = dict(a=[0, 0, 0], b=[.1, 0, 0], c=[0, .1, 0])
    seq = dict(anchors=list(marks), frames=[
        dict(time=0, marks=marks), dict(time=.025, marks=dict(b=marks["b"], c=marks["c"])),
        dict(time=.1, marks=dict(marks, a=[.04, 0, 0]))])
    (root / "sequence.json").write_text(json.dumps(seq), "utf8")
    gaps = head_gaps.repair(root / "sequence.json", root / "fixed")
    fixed = json.loads((root / "fixed/sequence.json").read_text("utf8"))
    need(fixed["frames"][1]["marks"]["a"] == [.01, 0, 0], "目印の補間時刻が違います")
    model = root / "template.npz"
    basis = np.zeros((1, 3, 3))
    basis[0, 2, 1] = .01
    np.savez(model, template_vertex_positions=np.eye(3)*.1, expression_basis=basis,
             vertex_identity_basis=np.zeros_like(basis), triangles=np.array([[0, 1, 2]]))
    keys, frames = [], []
    for i in range(2):
        pose = np.eye(4)
        pose[0, 3] = .02*i
        frames.append(dict(time=i, head_transform=pose.tolist()))
        keys.append(dict(time=i, params=dict(identity=[0], expression=[i])))
    report = dict(units="m", frame_count=2, duration=1, frames=frames, model_to_neutral=np.eye(4).tolist())
    (root / "keys.json").write_text(json.dumps(keys), "utf8")
    (root / "report.json").write_text(json.dumps(report), "utf8")
    head_resample.resample(root, root / "resampled", fps=24)
    smoothed = head_smooth.smooth(root / "resampled", root / "smooth")
    need(smoothed["smooth"]["expression_changed_count"] > 0, "表情の平滑化が反映されません")
    info = head_performance.export(model, root / "smooth", root / "head.glb")
    need(info["keys"] == 25, "表情の時刻変換で終点が欠けています")
    need(info["targets"] == 1, "表情のモーフがありません")
    return dict(keys=info["keys"], targets=info["targets"], world_error_mm=info["world_error_mm"],
                repaired_points=gaps["interpolated_point_count"],
                smoothed_keys=smoothed["smooth"]["expression_changed_count"])


def run_noiseloop(folder):
    import numpy as np
    from PIL import Image
    from .shade import noise_loop
    output = Path(folder) / "loop"
    opts = dict(size=32, frames=8, seed=9)
    loop = noise_loop.generate(output, **opts)
    with Image.open(output / loop["files"][0]) as first:
        need(np.array_equal(first, noise_loop.frame(8, **opts)), "ノイズの周期が閉じません")
        need(not np.array_equal(first, noise_loop.frame(4, **opts)), "ノイズが動きません")
    return dict(frames=loop["frames"], size=loop["size"])


def run_raincheck(folder):
    """小さな交差標本と踏み替えの区間。実際の240コマの検査は別に行う。"""
    import numpy as np
    from .film.rain_check import compare
    from .film.rain_turn import envelope
    from .film.review_ranges import ranges
    from .motion_studio.pierce_fast import Faces
    faces = Faces([[0,1,2],[3,4,5]], [0,1], [[False,True],[True,False]])
    hit = faces.run(np.array([[0,0,0],[1,0,0],[0,1,0],[.1,.1,-1],[.5,.1,1],[.1,.4,1]]))
    need(len(hit["depth"]) == 1, "布と肌の交差を検出できません")
    same = np.array([1])
    fresh, delta = compare((same,hit["depth"]), same,hit["depth"])
    need(not fresh.any() and not delta.any(), "静止時からある交差の判定が違います")
    spans = ranges(240,[0,96,180],[95,96])
    need([s["stop"] for s in spans] == [96,99], "再撮影がカットを越えました")
    curve = envelope([1,0,0,1,1,0,1],0,7,2,4)
    need(curve[3] == curve[4] == 1 and curve[0] == curve[-1] == 0, "軸足の移動量が違います")
    return dict(crossings=1, ranges=len(spans), native=bool(faces.h))


def run_weave_motion(folder):
    """剛体移動を含む変形で、表地の伸び縮みと面番号を確認。"""
    import numpy as np
    from .shade.dress_maps import measure
    rest = np.array([[[0.,0,0],[1,0,0],[0,1,0]]])
    row = measure(rest,rest*[.8,1.25,1]+[0,0,2],[23])
    need(abs(row["minimum"]-.8)<1e-8 and abs(row["maximum"]-1.25)<1e-8
         and row["max_face"]==23,"衣装の主伸長比と面番号を確認してください")
    return row


def run_tailor(folder):
    """横長のRGBA画像に裾だけを織り、元の塗りと透明度を照合。"""
    import numpy as np
    from .shade.tailor import decorate,tile
    src = np.full((64,160,4),180,np.uint8)
    src[:,:,3] = np.arange(160,dtype=np.uint8)
    a,n,orm = decorate(src,dict(metallicFactor=0,roughnessFactor=.8),
                       tile("brocade",0,None),edge="bottom",width=.25,fade=.05,
                       repeat=2,strength=.9)
    need(np.array_equal(src[:48],a[:48]) and np.array_equal(src[:,:,3],a[:,:,3]),
         "指定外の塗りか透明度が変わりました")
    need(orm[:,:,2].max()>0 and not (orm[:48,:,2]>0).any() and np.ptp(n[48:,:,0])>0,
         "裾の凹凸か金糸の範囲が不正です")
    return dict(changed=int(np.any(a!=src,axis=2).sum()))


def run_inlay(folder):
    """型押しと象嵌の凹凸、円形飾りに貼った材質の読み戻しを照合。"""
    from .film.inlay_show import prepare
    from .shade.map_extract import extract
    from .shade.inlay import generate
    from PIL import Image
    src = Path(folder)/"inlay"
    part = prepare(src,"malachite",size=128)
    dest = Path(folder)/"readback"
    extract(src/"medallion.glb",dest,material="Inlay")
    with Image.open(src/"maps"/"normal.png") as a,Image.open(dest/"normal.png") as b:
        need(a.tobytes()==b.tobytes(),"飾りの法線が一致しません")
    for key,sign in [("leather",-1),("malachite",1)]:
        maps,_,mask = generate(key,size=128)
        h = maps["height"]
        need((h[mask].mean()-h[~mask].mean())*sign>0,"模様の凹凸が逆です")
    return dict(triangles=len(part.T),material="Inlay")


def run_jacquard(folder):
    """描画なしで織り組織からGLBへ渡った金属度を照合する。"""
    from PIL import Image
    from .film.fabric_show import prepare
    from .shade.map_extract import extract
    src = Path(folder)/"woven"
    info = prepare(src,"brocade",128)
    out = Path(folder)/"unwoven"
    extract(src/"cloth.glb",out,material="Fabric")
    with Image.open(src/"maps"/"metallic.png") as a, Image.open(out/"metallic.png") as b:
        need(a.tobytes()==b.tobytes() and min(a.getextrema())==0<max(a.getextrema()),
             "金糸の金属度が一致しません")
    return dict(count=info["count"],longest=info["longest"])


def run_rainback(folder):
    """羽の三角形と布の境界、カットをまたがない補正量の小さな標本。"""
    import numpy as np
    from .film.rain_back import need as clearance
    from .film.clearance import envelope
    v = np.array([[.001,0,0],[.002,.1,0],[-.003,.1,0]])
    normal = np.array([[-1.,0,0]])
    d = clearance(np.zeros((1,3)),v,np.tile(normal,(3,1)),np.array([[0,1,2]]),normal,.1)
    need(abs(d-.004)<1e-9, "羽の移動量が違います")
    curve = envelope([0,d,0],[0,2],step=.001,limit=.1)
    need(np.allclose(curve,[.003,.004,0]), "カット区間の制限が効いていません")
    return dict(sample_mm=round(d*1000,3),cuts=2)


def run_rainwings(folder):
    """撮影時の左右の移動と取り付けの判定だけを調べる。"""
    import numpy as np
    from .film.rain_wings import CORD, TIES, shift, validate
    delta = shift(np.array([[0,.09,.1],[0,-.09,.1]]))
    need(np.allclose(delta*1000,[[0,2,2],[0,-2,2]]), "左右の羽の移動量が違います")
    row = dict(frame=0,total=0,new=0,candidates=0,visible=0)
    row.update({name:[0,0] for name in TIES})
    row[CORD] = [1,1]
    result = validate([dict(row,total=1)],[row],[0])
    need(len(result["total"]["cleared"]) == 1, "羽の補正を確認できません")
    return dict(outward_mm=float(delta[0,1]*1000), sides=2)


def run_rainwalk(folder):
    """映像の設計と雨音の試験。描画とMP4の試験は render・movie に分ける。"""
    import wave
    from . import spec
    from .film import rain_walk, rain_sound, shot_frames
    movie = spec.normalize(rain_walk.scene((1280,720)))["movie"]
    fps = movie["fps"]
    cuts = shot_frames(movie["shots"], fps)
    need(list(cuts) == [(0,96), (96,84), (180,60)], "歩行・振り返り・微笑みの区間が違います")
    path = rain_sound.write(Path(folder)/"rain.wav", frames=fps, fps=fps, steps=[14])
    with wave.open(str(path), "rb") as w:
        need((w.getnchannels(), w.getframerate(), w.getnframes()) == (2,48000,48000),
             "雨音の形式か長さが違います")
        need(any(w.readframes(48000)), "雨音が無音です")
    return dict(frames=rain_walk.COUNT, fps=fps, audio_test_seconds=1)


def _check_preview_audio(path, cut, seen, samples, read_movie):
    """編集用のWAVは全標本一致、AACは100標本ずつ圧縮誤差を許して比べる。"""
    import numpy as np
    from .film import cut_join, video
    need(cut["channels"] == 2, "小窓のWAVがステレオではありません")
    with cut_join._wav(cut["media"] / "halo.wav", seen) as wav:
        need(wav.readframes(len(samples)) == samples.tobytes(), "小窓のWAVの左右・開始位置・音量が違います")
    pcm = read_movie([str(video.ffmpeg()), "-v", "error", "-xerror", "-threads", "1", "-i", str(path),
                       "-map", "0:a:0", "-t", "0.11", "-f", "s16le", "-"])
    _check_aac_length(pcm, len(samples), "小窓の試写")
    actual = np.frombuffer(pcm, "<i2", count=samples.size).reshape(samples.shape)
    delta = (actual.astype(float) - samples).reshape(-1, 100, 2)
    need(np.sqrt(np.mean(delta ** 2, axis=1)).max() < 2500, "小窓の試写の音声の左右・開始位置・音量が違います")
    _check_audio_peak(delta, "小窓の試写")


def _preview_record(root, seen, fields, subtitle=None):
    """再編集に使う記録と字幕原文も試写の検査が終わるまで同じ版を使う。"""
    from .film import cut_join
    with cut_join._open(root / "cut.json", seen) as stream:
        raw = stream.read(cut_join.MAX_JSON + 1)
    need(len(raw) <= cut_join.MAX_JSON, "試写のcut.jsonが大きすぎます")
    info = _diagnostic_json(raw.decode("utf8"))
    need(isinstance(info, dict), "試写のcut.jsonの形式が違います")
    for key, value in dict(path="preview.mp4", **fields).items():
        # 真偽値をコマ番号の0・1として受け入れない。項目の順番は問わない。
        need(json.dumps(info.get(key), sort_keys=True) == json.dumps(value, sort_keys=True),
             f"{root.name}: cut.jsonの{key}が指定と違います")
    if subtitle is not None:
        with cut_join._open(root / "titles.srt", seen) as stream:
            need(stream.read(len(subtitle) + 1) == subtitle, "再編集用のtitles.srtが字幕原文と違います")


def _check_preview(root, size, count, *, samples=None, fields=None, subtitle=None):
    """再編集用の連番と実際に渡す試写の両方を開き、全コマを照合する。"""
    import numpy as np
    from .film import cut_join, video
    from .film.preview_cut import _rust
    seen = {}
    cut = cut_join._load(root, seen)
    if fields is not None:
        _preview_record(root, seen, fields, subtitle)
    audio = samples is not None
    need((cut["size"], cut["count"], cut["fps"], bool(cut["channels"])) == (size, count, 24, audio),
         f"{root.name}: 試写の設定が指定と合いません")
    # 診断が生成した編集用ソースは実行せず、出力内容と検査中の差し替えを確かめる。
    expected = _rust(*size, 24, count, audio).encode("utf8")
    try:
        with cut_join._open(root / "halo_cut.rs", seen) as source:
            need(source.read(len(expected) + 1) == expected,
                 f"{root.name}: 再編集用のhalo_cut.rsが試写の指定と合いません")
    except (ValueError, OSError) as exc:
        raise RuntimeError(f"{root.name}: 再編集用のhalo_cut.rsを確認できません（{exc}）") from exc
    path = root / "preview.mp4"
    version = video._check_movie(path, "試写の書き出し", audio=audio, frames=count, fps=24, size=size)
    read_movie, same_movie = _movie_reader(path, version, "試写")
    _movie_times(path, read_movie, size, count, audio=audio)
    pixels = read_movie([str(video.ffmpeg()), "-v", "error", "-xerror", "-threads", "1", "-i", str(path),
                          "-map", "0:v:0", "-vsync", "0", "-frames:v", str(count + 1),
                          "-pix_fmt", "rgb24", "-f", "rawvideo", "-"])
    reference = np.stack([cut_join._image(cut["media"] / f"halo_{i:04d}.png", size, seen) for i in range(count)])
    need(len(pixels) == reference.size, f"{root.name}: 試写のコマ数か寸法が違います")
    decoded = np.frombuffer(pixels, np.uint8).reshape(reference.shape)
    for i, blocks in enumerate(_frame_errors(decoded, reference)):
        need(blocks.max() <= 48, f"{root.name}: 試写の{i+1}コマ目が連番画像と合いません")
    if audio:
        _check_preview_audio(path, cut, seen, samples, read_movie)
    cut_join._recheck([cut], seen)
    same_movie()
    return reference


def _title_reference():
    """代替記号だけでも白い画素は出る。見本の2文字を区別してから合成前の指定で作る。"""
    from PIL import Image
    from .film import cut_titles, video
    face = video.font(14)
    first, second, missing = (bytes(face.getmask(c)) for c in "試写\u0378")
    need(any(first) and any(second) and len({first, second, missing}) == 3,
         "「試写」の文字を区別できません。HALO_FONT に日本語フォントを指定してください")
    card, box = cut_titles._card(dict(number=1, text="試写"), (128, 64), face, "bottom")
    reference = Image.new("RGB", (128, 64), "black")
    reference.paste(card, box, card.getchannel("A"))
    return reference, box


def run_cuttitles(folder):
    import numpy as np
    from PIL import Image
    from .film import cut_join, cut_titles
    root = Path(folder)
    for name, color in (("a", "black"), ("b", "white")):
        media = root / name / "media"
        media.mkdir(parents=True)
        for i in range(2):
            Image.new("RGB", (128, 64), color).save(media / f"halo_{i:04d}.png")
        info = dict(size=[128,64], fps=24, frames=2, audio=False, fframes=True)
        (media.parent / "cut.json").write_text(json.dumps(info), "utf8")
    mixed = root / "mix"
    cut_join.join([root / "a", root / "b"], mixed, overlap=1, dissolve_seed=9)
    before = _check_preview(mixed, (128, 64), 3, fields=dict(cuts=2, overlap=1, dissolve_seed=9))
    need(before[0].max() == 0 and before[2].min() == 255, "切り替え前後の黒と白が違います")
    # 黒と白の有無だけでは、別の種や左右で二分した画面も通る。中間時点の混合率から照合する。
    ranks = cut_join._thresholds((128, 64), 9)
    mix = np.clip((.58 - ranks) / .16, 0., 1.)
    expected = np.rint(255 * (mix * mix * (3 - 2 * mix))).astype(np.uint8)
    need(expected.min() == 0 and expected.max() == 255 and ((expected > 0) & (expected < 255)).any()
         and (before[1] == expected[:, :, None]).all(), "ノイズ切替の2コマ目が指定と違います")
    srt = root / "line.srt"
    subtitle = "1\n00:00:00,000 --> 00:00:00,040\n試写\n".encode("utf8")
    srt.write_bytes(subtitle)
    reference, box = _title_reference()
    cue = dict(number=1, start=0, stop=1, start_ms=0, end_ms=40, box=list(box))
    titles = dict(source="titles.srt", size=14, position="bottom", fade=0, cues=[cue])
    result = cut_titles.burn(mixed, srt, root / "out", size=14)
    after = _check_preview(root / "out", (128, 64), 3, fields=dict(titles=titles), subtitle=subtitle)
    need(after[0, :, :, 0].max() > 160, "最初のコマに文字がありません")
    need(np.array_equal(after[0], np.asarray(reference)), "最初のコマの文字・位置・背景が指定と違います")
    need(result["titles"]["cues"][0]["stop"] == 1, "字幕の終了コマが違います")
    for i in (1, 2):
        need((before[i] == after[i]).all(), f"字幕終了後の{i+1}コマ目が元の映像と合いません")
    return dict(frames=result["frames"], cues=len(result["titles"]["cues"]))


def look_cutinset():
    return {**modules(("numpy", "numpy"), ("PIL", "Pillow")), **look_movie()}


def run_cutinset(folder):
    import wave
    import numpy as np
    from PIL import Image
    from .film.cut_inset import inset
    from .film.cut_motion import compose
    root = Path(folder)
    # 左に元映像、右に小窓の検査音。固定窓は2コマ目から、移動窓は1コマかけて音量を上げる。
    index = np.arange(4000)
    base = np.zeros((4000, 2), dtype="<i2")
    small = np.zeros_like(base)
    base[:, 0] = np.rint(5000 * np.sin(2 * np.pi * index / 40))
    small[:, 1] = np.rint(6000 * np.sin(2 * np.pi * index / 25))
    for name, value, sound in (("base", 0, base), ("small", 255, small)):
        d = root / name
        media = d / "media"
        media.mkdir(parents=True)
        for i in range(2):
            Image.new("RGB", (64, 64), (value,)*3).save(media / f"halo_{i:04d}.png")
        with wave.open(str(media / "halo.wav"), "wb") as wav:
            wav.setparams((2, 2, 48000, 4000, "NONE", ""))
            wav.writeframes(sound.tobytes())
        data = dict(frames=2, size=[64, 64], fps=24, audio=True, fframes=True)
        (d / "cut.json").write_text(json.dumps(data), "utf8")
    result = inset(root / "base", root / "small", root / "out", x=8, y=8, width=32, start=1)
    plan = root / "motion.json"
    keys = [dict(frame=i, x=i*16, y=8, width=24, opacity=1, gain=i) for i in range(2)]
    plan.write_text(json.dumps(dict(start=0, keys=keys)), "utf8")
    moved = compose(root / "base", root / "small", plan, root / "moved")
    fixed = base.copy()
    fixed[2000:] += small[:2000]
    ramp = np.minimum(1., index[:, None] / 2000)
    moving = base + np.rint(small * ramp).astype("<i2")
    # 試写と連番が同じ間違いを含む場合も、合成前の指定から全画素を照合する。
    expected = np.zeros((2, 64, 64, 3), np.uint8)
    expected[1, 8:40, 8:40] = 255
    shifted = np.zeros_like(expected)
    shifted[0, 8:32, :24] = 255
    shifted[1, 8:32, 16:40] = 255
    fixed_info = dict(x=8, y=8, width=32, height=32, start=1, frames=1, opacity=1., gain=1.)
    windows = [dict(key, source=i, height=24, opacity=1., gain=float(i)) for i, key in enumerate(keys)]
    moving_info = dict(start=0, frames=2, keys=keys, windows=windows)
    for name, sound, reference, label, settings in (
            ("out", fixed, expected, "固定", dict(inset=fixed_info)),
            ("moved", moving, shifted, "移動", dict(motion=moving_info))):
        frames = _check_preview(root / name, (64, 64), 2, samples=sound,
                                fields=dict(clipped_samples=0, **settings))
        for i in range(2):
            need(np.array_equal(frames[i], reference[i]), f"{label}小窓の{i+1}コマ目が指定した画面と違います")
    return dict(frames=result["frames"], inset_frames=result["inset"]["frames"],
                motion_frames=moved["motion"]["frames"], audio_samples=len(base))


def run_filmstudio(folder):
    import numpy as np
    from . import license as lic
    from .film import effects
    from .film.studio import TimelineModel, default_spec
    root = Path(folder)
    m = TimelineModel(default_spec())
    m.split_shot(1, 0.75)
    saved = m.save(root / "project.json")
    loaded = TimelineModel.load(saved)
    loaded.validate()
    plan_path = loaded.export_edit_plan(root / "edit_plan.json", analog={"style": "vhs", "strength": 0.5, "seed": 7})
    rgb = np.full((32, 48, 3), 120, dtype=np.uint8)
    out_rgb = TimelineModel.apply_analog(rgb, 2, style="vhs", strength=0.6, seed=7)
    need(out_rgb.shape == rgb.shape and out_rgb.dtype == np.uint8, "アナログ効果の出力形が不一致です")
    need(effects.validate_stretch("auto")["mode"] == "auto", "stretch 検証が不一致です")
    need(effects.validate_smear(True)["threshold"] == 2.5, "smear 検証が不一致です")
    st_free = lic.status(root=root, version="0.1.0")
    need(st_free["state"] == "non_commercial" and "FANBOX" in st_free["notice"], "非商用ライセンス案内が不正です")
    (root / lic.PATCH_NAME).write_text(json.dumps({"product": lic.PRODUCT, "major": 1, "plan": "personal"}), encoding="utf-8")
    st_paid = lic.status(root=root, version="1.2.0")
    need(st_paid["commercial"] and st_paid["notice"] == "", "商用パッチ判定が不正です")
    from .film import cut_desk, reframe
    need(hasattr(cut_desk, "CutEditSession"), "CutEditSession が見つかりません")
    need(callable(getattr(reframe, "open_editor", None)) and callable(getattr(reframe, "validate", None)), "reframe の公開 API が見つかりません")
    return dict(cuts=len(loaded.shots), plan=plan_path.name, license_ok=True, cut_desk=True, reframe=True)


def run_adaptive(folder):
    from .core.compute import diagnose
    return diagnose()


def run_profile(folder):
    from .core import profile
    hw = profile.probe_hardware()
    caps = profile.probe_capabilities()
    prof = profile.recommend(hw, caps)
    guide = prof.get("install_guide", [])
    need(len(guide) == 14 and prof["tier"] in profile.TIERS,
         "PC環境プロファイルまたは外部ツール導入案内の構成が不正です")
    return dict(
        checked="PC環境計測・推奨構成・外部ツール自動検知14件（非破壊）",
        tier=prof["tier"],
        ready=sum(1 for x in guide if x["status"] == "ready"),
        recommended=prof.get("recommended_installs", []),
    )


def run_wholebody(folder):
    from .wholebody.muscle import rows
    from .wholebody.solve import Body
    from .wholebody.skeleton import NODE
    data, legs = rows()
    count = 2*(len(data["muscles"])+len(legs))
    need(len(NODE)==24 and count==122, "節と筋の数を確認してください")
    return dict(checked="全身の計算と筋の表を読んだ", segments=len(NODE), muscles=count)


def run_simpolicy(folder):
    import numpy as np
    from .core import sim_policy
    policy = sim_policy.resolve(
        mode="auto",
        purpose="film",
        style="kimono",
        profile=dict(tier="high", hardware={}, tools={}),
    )
    need(policy["effective_mode"] in sim_policy.CONCRETE_MODES and len(sim_policy.CHARACTER_STYLES) == 6,
         "シミュレーション方針の解決に失敗しました")
    key = sim_policy.cut_key(character="doctor", motion="idle", style="kimono", sim_mode=policy["effective_mode"])
    cdir = Path(folder) / "sim_cache"
    sim_policy.save_cut(key, {"pos": np.zeros((2, 3), dtype=np.float32)}, meta={"ok": True}, cache_dir=cdir)
    loaded = sim_policy.load_cut(key, cache_dir=cdir)
    need(loaded is not None and loaded["arrays"]["pos"].shape == (2, 3),
         "CutSimCache の保存・読込に失敗しました")
    return dict(
        checked="4層シム方針・6キャラ物理スタイル・カット物理キャッシュ往復",
        mode=policy["effective_mode"],
        style=policy["style"],
    )


def run_releasegate(folder):
    from . import release_gate
    res = release_gate.evaluate(run_tests=False)
    need(res["ok"], "初版リリース直前ゲートに不合格項目があります: " + ", ".join(
        c["id"] for c in res["auto_checks"] if c["status"] == "fail"
    ))
    return dict(
        checked="初版リリース直前ゲート（法的・ライセンス・マニフェスト・プロファイル・シム方針・未記入検知）",
        auto_pass=res["summary"]["auto_pass"],
        pending_manual=res["pending_manual"],
    )


def run_simulation_check(folder):
    from types import SimpleNamespace
    from .core.rig import Rig
    from .quality.simulation import inspect
    rig = Rig({"root":dict(parent=None, head=[0,0,0], tail=[0,0,1])})
    bones = rig.add_chain("cloth", "root", [[0,0,1],[0,0,.8],[0,0,.6]])
    base = SimpleNamespace(rig=rig, parts={}, chains=[dict(kind="cloth", bones=bones)])
    st = SimpleNamespace(base=base, spec={}, fit_parts=[], trimmed=[])
    result = inspect(st, "film")
    need(not result["errors"] and result["kinds"]=={"cloth":1}, "布の骨列を読めません")
    bones.reverse()
    need(inspect(st, "game")["errors"], "逆順の骨列を検出できません")
    return dict(checked="布の骨の接続と逆順の検出")


def run_capabilities(folder):
    from . import capabilities
    res = capabilities.collect(root=ROOT, check=True)
    need(res["ok"] and len(res["categories"]) >= 13 and not res["missing"], f"欠落があります: {res['missing']}")
    return dict(
        checked="全13領域の機能カタログ・9スタジオ・docs/CAPABILITIES.md の存在を確認",
        categories=len(res["categories"]),
        studios=len(res["studios"]),
    )


FEATURES = {f.key: f for f in (
    Feature("capabilities", "エンジン全機能・CLIカタログ一覧（AI初回確認用）", ALL, lambda: {}, run_capabilities),
    Feature("releasegate", "初版リリース直前ゲート検査（法的・ライセンス・プロファイル・未記入検知）", ALL, lambda: {}, run_releasegate),
    Feature("profile", "PC環境プロファイルと外部ツール自動検知（14件）", ALL, lambda: {}, run_profile),
    Feature("wholebody", "全身の筋骨格計算（制作時）", ALL, lambda: modules(("numpy", "numpy"), ("scipy", "scipy")), run_wholebody),
    Feature("simpolicy", "4層シミュレーション方針・キャラ物理スタイル・カットキャッシュ", ALL, lambda: {}, run_simpolicy),
    Feature("simulation_check", "人物の揺れ・接触の接続検査", ALL, look_still, run_simulation_check),
    Feature("filmstudio", "映像タイムライン・Reframe（構図/特殊レンズ）・非破壊カット編集（Cut Editor）・AnimeFX・ライセンス案内", ALL, look_still, run_filmstudio),
    Feature("weave_motion", "歩行中の衣装の伸び縮み", ALL, look_still, run_weave_motion),
    Feature("tailor", "既存の衣装の裾に織り柄を追加", ALL, look_still, run_tailor),
    Feature("inlay", "型押し・象嵌と円形飾りのGLB照合", ALL, look_still, run_inlay),
    Feature("jacquard", "紋織りの生成・MaterialX保存とGLBの金糸の照合", ALL, look_still, run_jacquard),
    Feature("noiseloop", "ループする材質マスクの連番", ALL, look_still, run_noiseloop),
    Feature("rainwalk", "雨の帰り道のカット設計と雨音・足音", ALL, look_still, run_rainwalk),
    Feature("raincheck", "衣装交差の標本と踏み替え・再撮影区間", ALL, look_still, run_raincheck),
    Feature("rainwings", "雨の帰り道の足首の羽と左右のひもの判定", ALL, look_still, run_rainwings),
    Feature("rainback", "背中の羽とスカートの回避量とカット境界の検査", ALL, look_still, run_rainback),
    Feature("cuttitles", "ノイズ切替と日本語字幕の試写", ALL, look_cutinset, run_cuttitles),
    Feature("mapedit", "GLBの材質の部分編集と再抽出", ALL, look_still, run_mapedit),
    Feature("musclecurve", "着地周期から筋の強さを作成", ALL,
            lambda: modules(("numpy", "numpy")), run_musclecurve),
    Feature("headpose", "表情と頭の姿勢のGLB再生", ALL,
            lambda: modules(("numpy", "numpy")), run_headpose),
    Feature("cutinset", "音声付きカットの小窓合成", ALL, look_cutinset, run_cutinset),
    Feature("softbody", "局所の弾性・接触・復元（胸のNatuPyは任意）", ALL,
            lambda: modules(("numpy","numpy"), ("scipy","scipy")), run_softbody),
    Feature("livehands", "ゲームの手指と衣服の接触計算（描画は別途確認）", ALL, look_clothfold, run_livehands),
    Feature("actorphysics", "人物の物理設定とゲーム許可（画面・推論は別途確認）", ALL,
            lambda: modules(("numpy","numpy"), ("scipy","scipy")), run_actor_physics),
    Feature("skinpress", "肌を押す位置と深さの計算（画面操作は別途Tkと描画環境が必要）", ALL,
            lambda: modules(("numpy","numpy"), ("scipy","scipy")), run_skin_press),
    Feature("adaptive", "CPU・GPUの自動選択とメモリ予算", ALL,
            lambda: modules(("numpy", "numpy"), ("scipy", "scipy")), run_adaptive),
    Feature("taketools", "試写の比較・区間補正・毛束・支持点・保存", ALL,
            lambda: modules(("numpy","numpy"),("scipy","scipy"),("cv2","opencv-python")),run_take_tools),
    Feature("clothfold", "ひだの複数辺・姿勢別補正", ALL, look_clothfold, run_clothfold),
    Feature("mesh", "立ち姿の網目の不具合の発見と補正", ALL,
            lambda: modules(("numpy", "numpy"), ("scipy", "scipy")), run_mesh),
    Feature("gait", "骨盤・首肩・肩甲骨と支持周期の解析（CPU）", ALL,
            lambda: modules(("numpy","numpy"),("scipy","scipy"),("PIL","Pillow")), run_gait),
    Feature("gaitdesk", "人体運動解析から制作机への面の対応", ALL,
            lambda: {**look_modeldesk(),**look_still()}, run_gaitdesk),
    Feature("still", "静止物の確認図とGLB（CPU）", ALL, look_still, run_still, core=True),
    Feature("productiondialogue", "AI制作・対話AIとの操作選択と再確認（推論先の接続は別途）", ALL, look_still, run_production_dialogue),
    Feature("productionworkflow", "AI制作・複合指示と映像・ゲームの計画", ALL, look_still, run_production_workflow),
    Feature("production", "AI制作・小物の寸法変更と再検査", ALL, look_still, run_production),
    Feature("productionacting", "AI制作・演出指定の変換（画像推論は別途LocalLLM）", ALL, look_still, run_production_acting),
    Feature("productionmesh", "AI制作・GLBの面補正、自己交差・縫い目・曲線の反復検査", ALL, look_still, run_production_mesh),
    Feature("productionwhole", "AI制作・見本なしの全身と手足、重心の補正", ALL, look_still, run_production_whole),
    Feature("productionmatch", "AI制作・見本動画から目元のメッシュと頭の回転を補正", ALL, look_production_visual, run_production_match),
    Feature("productionvisual", "AI制作・試写の両目と鼻から構図を再検査", ALL, look_production_visual, run_production_visual),
    Feature("productionsequence", "AI制作・新規人物と複数カットの計画、補正順", ALL, look_still, run_production_sequence),
    Feature("productionactor", "AI制作・人物編集と動作の全コマGLB照合", ALL, look_still, run_production_actor),
    Feature("modelkit", "モデリングコアの編集とGLB", ALL, lambda: modules(("numpy", "numpy")), run_modelkit),
    Feature("modelcodecs", "モデリングコアの圧縮GLB入出力", ALL, look_modelcodecs, run_modelcodecs),
    Feature("modelbridge", "制作机から本体の部品へ", ALL, look_still, run_modelbridge),
    Feature("modellive", "制作机の大規模モデル再生", ALL, look_modellive, run_modellive,
            instead="制作机で通常のNumPy描画を使用"),
    Feature("modelstudio", "制作机の複数シーンと精密表示", ALL, look_modellive, run_modelstudio,
            instead="制作机で通常のNumPy描画を使用"),
    Feature("modeldesk", "モデリングコアの制作机", ALL, look_modeldesk, run_modeldesk),
    Feature("compute", "光線・骨・表情・揺れの計算", ALL, look_compute, run_compute, core=True),
    Feature("exposure", "編集前後の衣装交差の見え方", ALL, look_compute, run_exposure),
    Feature("expression", "表情による顔表面の移動画素", ALL, look_compute, run_expression),
    Feature("render", "人物・場面の描画", ALL, look_render, run_render, "x64 の Windows・Linux と、Apple Silicon の macOS で動きます", STILL, True),
    Feature("window", "ゲームの窓と入力", (WIN,), CORE, run_window, "Win32 の窓を使います", "Linux のゲームは sdl の窓で動きます（python -m halo play）", True),
    Feature("sdl", "窓と入力（SDL3）", ALL, look_sdl, run_sdl),
    Feature("network", "複数人の進行同期（TCP）", ALL, lambda: modules(("numpy", "numpy")), run_network),
    Feature("peermotion", "複数人の場面移動と姿勢補間", ALL, lambda: modules(("numpy", "numpy"), ("scipy", "scipy")), run_peermotion),
    Feature("desk", "制作画面（直接編集・配置・Motion Studio）", ALL, look_desk, run_desk, "画面の中で Direct3D 11 の絵を使います（移植は計画OS08）", "設計ファイルを直接編集できます"),
    Feature("mouthlines", "見本の口と3Dの口の線くらべ", ALL, lambda: modules(("numpy", "numpy"), ("scipy", "scipy"), ("cv2", "opencv-python"), ("PIL", "Pillow")), run_mouthlines),
    Feature("rehearse", "形を動かして確かめる（体 → 服）", ALL, look_still, run_rehearse),
    Feature("notesask", "見た目の確認をアプリの中の画面で頼む", ALL, look_render, run_notesask, instead="確認図を会話へ送り、文字で返事をもらえます"),
    Feature("movie", "動画の書き出し", ALL, look_movie, run_movie, instead="連番PNGとWAVは ffmpeg なしで書けます", core=True),
    Feature("sound", "音の計算", ALL, lambda: modules(("numpy", "numpy"), ("scipy", "scipy")), run_sound, core=True),
    Feature("speaker", "音の再生", ALL, lambda: CORE() if sys.platform == WIN else look_native("sound")(), run_speaker, "", "WAVに書き出して聞けます", True),
    Feature("monoresume", "登録した単発音の途中再開", ALL, lambda: CORE() if sys.platform == WIN else look_native("sound")(), run_monoresume),
    Feature("hearing", "立体音響・空間の響き（sound.json の hearing）", ALL, look_native("hearing"), run_hearing, NATIVE, "NumPy版で同じ計算をします（遅くなります）"),
    Feature("mixer", "音の実時間合成の高速版", ALL, look_native("audio_mix"), run_mixer, NATIVE, "Python版で同じ計算をします"),
    Feature("rust", "確認図のRust版", ALL, look_rust, run_rust, instead="Python版で同じ結果を作ります"),
    Feature("wall-view", "箱形破片の写実表示", (WIN,), look_wall_view, run_wall_view, "Direct3D 11用。LinuxとmacOSは未対応", "CPU版は --preview を使用"),
    Feature("instant-wall", "箱形破片の即時入力", ALL, look_rapier, run_instant_wall, instead="記録済みの姿勢と接触を再生できます"),
    Feature("shards", "破片の並列計算", ALL, look_shards, run_shards, instead="記録済みの姿勢と接触を再生できます"),
    Feature("rapier", "剛体のRapier版", ALL, look_rapier, run_rapier, instead="標準の剛体計算を使います"),
    Feature("dressing", "服を着る・脱ぐ・留める・外す布の本計算", (WIN,), look_dressing, run_dressing, "Windows と NVIDIA の GPU で確かめています"),
    Feature("clouds", "体積雲の描画", (WIN,), CORE, run_clouds, "Direct3D 11 で描きます", "雲の透過率だけならCPUで検算できます"),
    Feature("studioglb", "制作時の物理演算をGLBへ保存（破片の再読込）", ALL, look_native("rubble"), run_studio_glb, NATIVE),
    Feature("rubble", "破砕の計算", ALL, look_native("rubble"), run_rubble, NATIVE),
    Feature("overlap", "布の重なりを計算で解く（halo overlap）", (WIN,), look_overlap, run_overlap, "Direct3D 11 の計算シェーダーを使います", "立ち姿の重なりを測る・ほどくのは使えます（halo overlap <作品> --untie）"),
    Feature("contact", "布の交差計算", ALL, look_native("contact"), run_contact, NATIVE),
    Feature("sweep", "布のコマ間の検査（physics.ipc）", ALL, look_sweep, run_sweep, "", "静止した各コマの交差は調べられます"),
    Feature("pierce", "貫通検査の高速版", ALL, look_native("pierce"), run_pierce, NATIVE, "NumPy版で同じ組を返します"),
    Feature("scan", "動かした面の検査の高速版", ALL, look_native("scan"), run_scan, NATIVE, "NumPy版で同じ候補を返します"),
    Feature("footprint", "足跡で地面を分ける計算の高速版", ALL, lambda: CORE() if sys.platform == WIN else look_native("footprint")(), run_footprint, NATIVE, "NumPy版で同じ地面を作ります"),
    Feature("cadcross", "CADの自由曲面交差・拡張探索", ALL, look_cad_cross, run_cad_cross),
    Feature("cadshell", "CADの両側厚み・局所肉厚・縫合IGES", ALL, look_cad_shell, run_cad_shell),
    Feature("cadform", "CADの折れ目・閉路・薄肉", ALL, look_cad_form, run_cad_form),
    Feature("cad", "曲面とソリッド（CAD）", ALL, look_cad, run_cad),
    Feature("geo", "制作用の形状ライブラリ", (WIN, MAC), look_geo, run_geo, "Windows と macOS の Python 3.13 用です"),
    Feature("trace", "光線追跡のGPU版", (WIN,), file("work/lighting/trace/halo_trace.dll", "engine\\build_trace.cmd"), run_trace, "DirectX Raytracing を使います", "CPUの光線計算に戻ります"),
    Feature("denoise", "ざらつき取り", (WIN,), file("work/lighting/oidn-2.5.1.x64.windows/bin/OpenImageDenoise.dll", "python engine/setup_oidn.py"), run_denoise, "Windows 用を取得しています"),
    Feature("vision", "設定画の照合（OpenCV）", ALL, lambda: modules(("cv2", "opencv-python")), run_cv),
    Feature("torch", "学習モデルの計算（PyTorch）", ALL, lambda: modules(("torch", "torch")), run_torch),
    Feature("models", "AIモデル", ALL, look_models),
    Feature("package", "作品を単体のアプリにする", (WIN, MAC), look_package, run_package, "Linux では、Python などを別に入れて使う形で書き出せます（python -m halo package）"),
    Feature("build", "DLLの作り直し", (WIN,), look_build, None, "engine の *.cmd は Visual Studio を使います", "計算ライブラリは python engine/build_calc.py で作れます"),
)}


def look(f):
    r = dict(key=f.key, name=f.name, core=f.core, state="ready", ok=True, tested=False)
    x64 = platform.machine().lower() in ("amd64", "x86_64")
    if sys.platform not in f.systems or not x64 and (f.systems == (WIN,) or f.key == "render" and not has_gpu()):
        here = os_name() if x64 or sys.platform != WIN else f"Windows（{platform.machine()}）"
        r.update(state="unsupported", reason=f"{here} では未対応です。{f.why}")
    else:
        try:
            r.update(f.look() or {})
        except Lack as e:
            r.update(state="missing", reason=str(e))
            if e.how:
                r["how"] = e.how
        except Exception as e:      # 診断は、1つの不具合で全体を止めない
            r.update(state="failed", reason=f"{type(e).__name__}: {explain(e)}")
    r["ok"] = r["state"] == "ready"
    if not r["ok"] and f.instead:
        r["instead"] = f.instead
    return r


def trial(row, seconds=120):
    """手早い確認を通った機能を、別プロセスで動かす。落ちても診断は続く。"""
    f = FEATURES[row["key"]]
    if not row["ok"] or f.run is None:
        return row
    start = time.perf_counter()
    env = dict(os.environ, PYTHONIOENCODING="utf-8", PYTHONUTF8="1")
    try:
        p = subprocess.run([sys.executable, "-m", "halo.doctor", f.key], cwd=ROOT, env=env, timeout=seconds,
                           stdin=subprocess.DEVNULL, capture_output=True)
    except subprocess.TimeoutExpired:
        r = dict(state="unknown", reason=f"{seconds}秒で終わりませんでした。PCが空いているときに --only {f.key} --run で試してください")
    except OSError as e:
        r = dict(state="unknown", reason=f"起動試験を開始できません（{explain(e)}）",
                 how=f"実行権限と空き容量を確認し、--only {f.key} --run で再試行してください")
    else:
        # 成功を出力した後に終了処理で落ちた場合も、起動試験は不合格。
        try:
            if p.returncode:
                raise ValueError
            # 起動ログは別の文字コードでもよい。結果の行だけを置換なしのUTF-8で読む。
            line = p.stdout.rstrip(b"\r\n \t").rpartition(b"\n")[2]
            r = _diagnostic_json(line.decode("utf8"))
            # 別の試験の出力や、親が判定する項目を含む結果を混ぜない。
            if (not isinstance(r, dict) or r.get("key") != f.key or r.get("state") not in STATES
                    or {"core", "name", "tested", "ok", "seconds", "instead"}.intersection(r)
                    or (r["state"] != "ready" and "reason" not in r)
                    or any(not isinstance(r[k], str) or not r[k].strip() for k in ("reason", "how") if k in r)):
                raise ValueError
        except (IndexError, ValueError, RecursionError):
            tail = (p.stderr.decode("utf8", "replace").strip().splitlines() or ["出力なし"])[-1]
            why = "起動試験が途中で落ちました" if p.returncode else "起動試験の結果を読めません"
            r = dict(state="failed", reason=f"{why}（終了値 {p.returncode}）。{tail[:300]}")
    row.update(r, tested=r["state"] != "unknown", seconds=round(time.perf_counter() - start, 2))
    row["ok"] = row["state"] == "ready"
    if not row["ok"] and f.instead:
        row["instead"] = f.instead
    return row


def child(key):
    try:
        with tempfile.TemporaryDirectory(prefix="halo_doctor_", ignore_cleanup_errors=True) as folder:
            r = dict(state="ready", **FEATURES[key].run(folder))
    except Lack as e:
        r = dict(state="missing", reason=str(e), **(dict(how=e.how) if e.how else {}))
    except Exception as e:
        r = dict(state="failed", reason=f"{type(e).__name__}: {explain(e)}")
    r["key"] = key
    print(json.dumps(r, ensure_ascii=False, default=str), flush=True)


def host():
    r = dict(os=os_name(), version=platform.platform(), machine=platform.machine(), python=platform.python_version())
    if sys.platform == LINUX:
        r["wsl"] = "microsoft" in platform.release().lower()
    return r


def survey(only=None, run=False):
    keys = list(dict.fromkeys(only or FEATURES))
    wrong = [k for k in keys if k not in FEATURES]
    if wrong:
        raise ValueError(f"機能 {'・'.join(wrong)} はありません。使えるのは {', '.join(FEATURES)}")
    rows = [look(FEATURES[k]) for k in keys]
    if run:
        # 同時に3つまで。ほかの制作を止めない。
        with ThreadPoolExecutor(3) as pool:
            rows = list(pool.map(trial, rows))
    return dict(platform=host(), features=rows,
                summary={s: [r["key"] for r in rows if r["state"] == s] for s in STATES if any(r["state"] == s for r in rows)})


if __name__ == "__main__":
    child(sys.argv[1])
