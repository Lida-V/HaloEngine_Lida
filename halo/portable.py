"""Windows / macOS / Linux。静止した小物の設計JSONをCPUで確認し、GLBに保存する。"""
import argparse
from functools import partial
from io import BytesIO
import json
from math import isfinite
import os
from pathlib import Path
import platform
import re
import stat
import sys
import tempfile
import unicodedata
from uuid import uuid4

import numpy as np
from PIL import Image

from . import export, native_rs, poly
from .file_move import move_new as _move_new
from .core.coords import skel_to_glb
from .core.geom import unit


def build(spec):
    """CPU版で扱える設計か確かめ、静止物の部品を組み立てる。"""
    _validate(spec)
    return _assemble(spec)


def _unique_fields(pairs):
    """同名の項目を後勝ちで捨てる前に、入れ子の設計も調べる。"""
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"設計のJSONで項目が重複しています: {key}")
        result[key] = value
    return result


def _check_numbers(value, where):
    if isinstance(value, dict):
        for key, child in value.items():
            _check_numbers(child, f"{where}.{key}")
    elif isinstance(value, list):
        for i, child in enumerate(value):
            _check_numbers(child, f"{where}[{i}]")
    elif type(value) in (int, float):
        try:
            if isfinite(value):
                return
        except OverflowError:
            pass
        raise ValueError(f"{where}: 有限の数値を指定してください")


def _validate(spec):
    """DLL不要の操作を明示する。未対応の材質や操作を黙って捨てない。"""
    ops = {"box", "grid", "cylinder", "sphere", "sheet", "tube", "lathe", "outline",
           "extrude", "bevel", "subdiv", "move", "solidify", "fill", "merge"}
    if not isinstance(spec, dict) or set(spec) != {"parts"} or not isinstance(spec["parts"], list) or not spec["parts"]:
        raise ValueError("静止物の parts 配列を指定してください")
    names = set()
    for item in spec["parts"]:
        if not isinstance(item, dict) or set(item) - {"name", "steps", "smooth", "material", "materials"}:
            raise ValueError("部品は name, steps, smooth, material または materials のみ対応")
        name = item.get("name")
        if not isinstance(name, str) or not name.strip() or name in names:
            raise ValueError("部品名が空か重複しています")
        names.add(name)
        smooth = item.get("smooth", 40.)
        if type(smooth) not in (int, float) or not isfinite(smooth):
            raise ValueError(f"{name}: smooth は角度を数値で指定してください")
        if "material" in item and "materials" in item:
            raise ValueError(f"{name}: material と materials は片方だけ指定してください")
        mats = item.get("materials", [item.get("material", {})])
        if not isinstance(mats, list) or not mats:
            raise ValueError(f"{name}: materials が空です")
        for m in mats:
            if not isinstance(m, dict) or set(m) - {"color", "role", "metal", "rough", "double"}:
                raise ValueError(f"{name}: 材質は不透明な単色のみ対応")
            color = m.get("color", "#c8c8c8")
            if not isinstance(color, str) or not re.fullmatch(r"#[0-9a-fA-F]{6}", color):
                raise ValueError(f"{name}: 色は #RRGGBB で指定してください")
            for key in ("metal", "rough"):
                if key in m and (type(m[key]) not in (int, float) or not 0 <= m[key] <= 1):
                    raise ValueError(f"{name}: {key} は0〜1で指定してください")
            if type(m.get("double", False)) is not bool or not isinstance(m.get("role", ""), str):
                raise ValueError(f"{name}: double は真偽値、role は文字列です")
        steps = item.get("steps")
        if not isinstance(steps, list) or not steps:
            raise ValueError(f"{name}: steps が必要です")
        for step in steps:
            if isinstance(step, str):
                op = step
            elif isinstance(step, list) and (len(step) == 1 or (len(step) == 2 and isinstance(step[1], dict))):
                op = step[0]
            else:
                raise ValueError(f"{name}: 操作の形式が不正です")
            if not isinstance(op, str) or op not in ops:
                raise ValueError(f"{name}: CPU版の対象外です {op}")
            if isinstance(step, list) and len(step) == 2:
                _check_numbers(step[1], f"{name}: {op}")


def _assemble(spec):
    parts = poly.build(spec)
    for p in parts:
        if (not len(p.T) or p.T.min() < 0 or p.T.max() >= len(p.V)
                or p.mat.min() < 0 or p.mat.max() >= len(p.mats)
                or not np.isfinite(p.V).all() or not np.isfinite(p.N).all()
                or (np.linalg.norm(p.N, axis=1) < 1e-8).any()):
            raise ValueError(f"{p.name}: 頂点・面・法線・材質を確認してください")
    return parts


def save_glb(parts, path):
    output = export.GlbOutput(path)
    output.save(_glb_writer(parts))


def _glb_writer(parts):
    writer = export.ExportWriter()
    material = export.materials(writer)
    j = writer.j
    for p in parts:
        export.check_geometry(p)
        if not len(p.T) or p.N is None:
            raise ValueError(f"{p.name}: 静止物のGLBには面と法線が必要です")
        with np.errstate(over="ignore"):
            lengths = np.linalg.norm(np.asarray(p.N, float), axis=1, keepdims=True)
            if not np.isfinite(lengths).all() or (lengths < 1e-8).any():
                raise ValueError(f"{p.name}: 法線の向きを確認してください")
            attr = dict(POSITION=writer.acc(skel_to_glb(p.V).astype("<f4"), "VEC3", 34962, mm=True),
                        NORMAL=writer.acc(skel_to_glb(p.N / lengths).astype("<f4"), "VEC3", 34962))
        primitives = []
        for i in np.unique(p.mat):
            indices = writer.acc(p.T[p.mat == i].astype("<u4").ravel(), "SCALAR", 34963, mm=True)
            primitives.append(dict(attributes=attr, indices=indices, material=material(p.mats[i])))
        j["scenes"][0]["nodes"].append(len(j["nodes"]))
        j["nodes"].append(dict(name=p.name, mesh=len(j["meshes"])))
        j["meshes"].append(dict(name=p.name, primitives=primitives))
    if not j["meshes"]:
        raise ValueError("静止物のGLBに書き出せる部品がありません")
    # 色も頂点と同じ32ビット精度で渡す。OSごとのべき乗の丸め差を残さない。
    for m in j["materials"]:
        pbr = m["pbrMetallicRoughness"]
        pbr["baseColorFactor"] = np.asarray(pbr["baseColorFactor"], np.float32).tolist()
    return writer


def raster(points, normals, tri, mat, colors, light, size):
    """最前面を1方向ぶん決める。奥行きが同じなら番号の若い面を残す。→ (奥行き, 色付きと無地)"""
    depth = np.full((size, size), -np.inf)
    owner = np.full((size, size), -1, np.int64)
    uw = np.zeros((size, size, 2))
    q = points[tri]
    low = np.maximum(0, np.ceil(q[:, :, :2].min(1))).astype(int).tolist()
    high = np.minimum(size, np.floor(q[:, :, :2].max(1)) + 1).astype(int).tolist()
    line = np.arange(size, dtype=float)
    for i, ((x0, y0), (x1, y1), (a, b, c)) in enumerate(zip(low, high, q.tolist())):
        dx, dy, ex, ey = b[0]-a[0], b[1]-a[1], c[0]-a[0], c[1]-a[1]
        det = dx*ey - dy*ex
        if abs(det) < 1e-12 or x1 <= x0 or y1 <= y0:
            continue
        px, py = line[x0:x1] - a[0], line[y0:y1, None] - a[1]
        u = (px*ey - py*ex) / det
        w = (dx*py - dy*px) / det
        v = 1 - u - w
        # 平行な面は定数のまま。重みの丸めで後の面が勝つのを防ぎ、実際の微差は残す。
        z = a[2] if a[2] == b[2] == c[2] else v*a[2] + u*b[2] + w*c[2]
        tile = depth[y0:y1, x0:x1]
        hit = (v >= -1e-9) & (u >= -1e-9) & (w >= -1e-9) & (z > tile)
        np.copyto(tile, z, where=hit)
        owner[y0:y1, x0:x1][hit] = i
        spot = uw[y0:y1, x0:x1]
        np.copyto(spot[..., 0], u, where=hit)
        np.copyto(spot[..., 1], w, where=hit)
    # 色は、最前面が決まった画素だけに1回塗る。
    owner, uw = owner.ravel(), uw.reshape(-1, 2)
    rgb = np.full((2, size*size, 3), 240, dtype=np.uint8)
    at = np.flatnonzero(owner >= 0)
    k = owner[at]
    u, w = uw[at].T
    na, nb, nc = normals[tri[k]].transpose(1, 0, 2)
    n = (1-u-w)[:, None]*na + u[:, None]*nb + w[:, None]*nc
    n /= np.maximum(np.sqrt(n[:, 0]*n[:, 0] + n[:, 1]*n[:, 1] + n[:, 2]*n[:, 2]), 1e-12)[:, None]
    shade = .23 + .77 * np.clip(n[:, 0]*light[0] + n[:, 1]*light[1] + n[:, 2]*light[2], 0, 1)
    for i, paint in enumerate((colors[mat[k]], np.array([[.67, .7, .75]]))):
        rgb[i, at] = np.rint(255*np.clip(shade[:, None]*paint, 0, 1)**(1/2.2))
    return depth, rgb.reshape(2, size, size, 3)


def views(parts, size=320, backend="python", *, frame=None):
    """正投影。各画素の最前面と補間法線を色付き・無地で共有する。"""
    draw = raster
    if backend != "python":
        dll, _ = native_rs.choose(backend)
        if dll is not None:
            draw = partial(native_rs.raster, dll)
    size *= 2
    v = np.concatenate([p.V for p in parts])
    normal = np.concatenate([p.N for p in parts])
    first = np.cumsum([0] + [len(p.V) for p in parts])
    slot = np.cumsum([0] + [len(p.mats) for p in parts])
    tri = np.concatenate([p.T + i for p, i in zip(parts, first)]).astype(np.int64)
    mat = np.concatenate([p.mat + i for p, i in zip(parts, slot)]).astype(np.int64)
    colors = np.array([m.color[:3] for p in parts for m in p.mats], float)
    # 比較図では編集前後で同じ画角と中心を使う。
    bounds = v if frame is None else np.asarray(frame, float)
    centre = (bounds.max(0) + bounds.min(0)) * .5
    scale = .44 * size / max(np.linalg.norm(bounds - centre, axis=1).max(), 1e-12)
    light = unit([-.45, -.75, .72])
    # 2画素単位の縮小は各パネルの境界と一致する。原寸8枚の結合を避ける。
    sheet = Image.new("RGB", (2*size, size))
    for column, yaw in enumerate(np.radians([0, 40, 90, 180])):
        right = np.array([-np.sin(yaw), np.cos(yaw), 0.])
        front = unit([np.cos(yaw), np.sin(yaw), .24])
        basis = np.stack([right, np.cross(right, front), front], axis=1)
        points = (v - centre) @ basis * scale + [(size-1)/2, (size-1)/2, 0.]
        rgb = draw(points, normal @ basis, tri, mat, colors, light, size)[1]
        for row in range(2):
            sheet.paste(Image.fromarray(rgb[row]).reduce(2), (column*size//2, row*size//2))
        del rgb
    return sheet


def check_glb(parts, path, backend="python"):
    """この静止物の出力を読み戻し、描画前の部品と材質ごとに照合する。"""
    from .rs_glb import Reader
    reader = Reader(path, backend=backend)
    j = reader.j
    nodes = [dict(name=p.name, mesh=i) for i, p in enumerate(parts)]
    if (j["scene"] != 0 or j["scenes"] != [dict(nodes=list(range(len(parts))))]
            or j["nodes"] != nodes or len(j["meshes"]) != len(parts)):
        raise ValueError("GLBの配置・部品数が一致しません")
    checked = set()
    used = set()
    for p, mesh in zip(parts, j["meshes"]):
        groups = np.unique(p.mat)
        if mesh["name"] != p.name or len(mesh["primitives"]) != len(groups):
            raise ValueError(f"{p.name}: GLBの部品名・材質区分が一致しません")
        # 座標変換は保存側から独立に、骨格の左・上・前の順で確認する。
        pos = p.V[:, [1, 2, 0]].astype(np.float32)
        normal = unit(p.N)[:, [1, 2, 0]].astype(np.float32)
        for i, prim in zip(groups, mesh["primitives"]):
            attr = prim["attributes"]
            if prim.get("mode", 4) != 4 or set(attr) != {"POSITION", "NORMAL"} or "targets" in prim:
                raise ValueError(f"{p.name}: GLBの描画方法が違います")
            faces = p.T[p.mat == i].astype(np.uint32).reshape(-1, 1)
            for key, index, expected in (("POSITION", attr["POSITION"], pos),
                                         ("NORMAL", attr["NORMAL"], normal), ("indices", prim["indices"], faces)):
                if type(index) is not int:
                    raise ValueError(f"{p.name}: {key} の添字が不正です")
                token = (p.name, key, index)
                if key != "indices" and token in checked:
                    continue
                actual = reader.acc(index)
                if actual.dtype != expected.dtype or not np.array_equal(actual, expected):
                    raise ValueError(f"{p.name}: {key} が一致しません")
                checked.add(token)
            mi, m = prim["material"], p.mats[i]
            if type(mi) is not int or not 0 <= mi < len(j["materials"]):
                raise ValueError(f"{p.name}: GLBの材質番号が不正です")
            used.add(mi)
            rough, metal = export.REAL.get(m.role, (.8, 0.))[:2]
            pbr = dict(baseColorFactor=np.asarray([*m.color[:3], m.alpha], np.float32).tolist(),
                       roughnessFactor=rough if m.rough is None else m.rough,
                       metallicFactor=metal if m.metal is None else m.metal)
            if j["materials"][mi] != dict(name=m.name, doubleSided=bool(m.double), pbrMetallicRoughness=pbr):
                raise ValueError(f"{p.name}: GLBの材質が一致しません")
    if len(used) != len(j["materials"]):
        raise ValueError("GLBに余分な材質があります")
    return dict(backend=reader.backend, reason=reader.reason, arrays=len(checked), materials=len(used))


def _path_key(path):
    # macOSでは「ガ」と「カ」＋濁点が同じファイルを指す。まだない出力も書く前に比べる。
    return unicodedata.normalize("NFC", str(path.resolve()).casefold())


def _output_state(dest, *, restoring=False):
    """大きなGLBを読み直さず、別の保存や削除をファイル情報で検出する。"""
    try:
        s = dest.lstat()
    except FileNotFoundError:
        return None
    if not stat.S_ISREG(s.st_mode) or s.st_nlink > 1:
        raise ValueError(f"出力先がリンクまたは通常のファイル以外です: {dest}")
    # 書き込めるフォルダ内では、保護したファイルも移動によって消えてしまう。
    if not restoring and not s.st_mode & 0o222:
        raise ValueError(f"出力先が読み取り専用です: {dest}")
    return s.st_dev, s.st_ino, s.st_size, s.st_mtime_ns, s.st_ctime_ns


def _read_source(path):
    """設計は通常ファイルだけを読む。確認直後にパイプに替わっても待たない。"""
    before = path.stat()
    if not stat.S_ISREG(before.st_mode):
        raise ValueError(f"設計には通常のファイルを指定してください（{path}）")

    def opener(name, flags):
        return os.open(name, flags | getattr(os, "O_NONBLOCK", 0))

    with open(path, "rb", opener=opener) as stream:
        opened = os.fstat(stream.fileno())
        if not stat.S_ISREG(opened.st_mode) or not os.path.samestat(before, opened):
            raise ValueError(f"読み込む設計ファイルが変わりました（{path}）")
        data = stream.read()
    after = path.stat()
    if (not os.path.samestat(before, after) or len(data) != before.st_size or after.st_size != before.st_size
            or before.st_mtime_ns != after.st_mtime_ns or before.st_ctime_ns != after.st_ctime_ns):
        raise ValueError(f"読み込み中に設計が変更されました（{path}）")
    return data


def render_models(models, out, backend="python", verify=False):
    """同じプロセスで順に処理。書き出す前に全入力と出力の衝突を調べる。"""
    from .diagnostic import image_guard
    models = [Path(m) for m in models]
    out = Path(out)
    if not models:
        raise ValueError("設計ファイルが必要です")
    # 全件が同じ出力フォルダを使う。別作品の設定画を確認図で上書きしない。
    check_destination = image_guard(None, out / (models[0].stem + ".png"))
    occupied = {_path_key(m) for m in models}
    outputs = {}
    jobs = []
    for model in models:
        glb, png = (out / (model.stem + suffix) for suffix in (".glb", ".png"))
        for dest in (glb, png):
            key = _path_key(dest)
            if key in occupied:
                raise ValueError(f"入力または他の出力と重複しています: {dest}")
            outputs[dest] = _output_state(dest)
            occupied.add(key)
        jobs.append((model, glb, png))
    # 後の設計に誤りがあれば、最初の部品を組む前に止める。立体は1件ずつ作る。
    prepared = []
    sources = {}
    for model, glb, png in jobs:
        try:
            sources[model] = _read_source(model)
            spec = json.loads(sources[model].decode("utf-8-sig"), object_pairs_hook=_unique_fields)
            _validate(spec)
        except (ValueError, OverflowError, RecursionError) as e:
            raise ValueError(f"{model}: {e}") from e
        prepared.append((model, spec, glb, png))
    _, used = native_rs.choose(backend)
    check_destination()
    out.mkdir(exist_ok=True, parents=True)
    # 後の設計や画像の保存に失敗しても、先に作った分だけ旧出力を置き換えない。
    staging = Path(tempfile.mkdtemp(dir=out, prefix=".halo-staging-"))
    folder = child_directory(staging)
    generated = {}
    try:
        results = _render(prepared, used, backend, staging, verify, generated)
        _publish(staging, outputs, sources, generated, folder=folder, check_destination=check_destination)
    except BaseException as e:
        if not _clean_staging(staging, generated, folder):
            raise OSError(f"書き出しを中断しました。作業先に残したファイルを確認してください（{staging}）。{e}") from e
        raise
    if not _clean_staging(staging, generated, folder):
        raise OSError(f"書き出しは完了しましたが、作業先にファイルが残っています（{staging}）")
    return results


def _check_folder(folder):
    if folder is None:
        return
    path, dev, ino = folder
    info = path.lstat()
    if not stat.S_ISDIR(info.st_mode) or (info.st_dev, info.st_ino) != (dev, ino):
        raise ValueError(f"保存中にフォルダが変わりました（{folder[0]}）")


def _clean_staging(staging, generated, folder=None):
    """自分が書き終えた版だけを片付ける。検査後の別保存や追加ファイルは残す。"""
    try:
        if staging.is_symlink():
            return False
        for path, expected in generated.items():
            if expected is not None and _output_state(path) == expected:
                _check_folder(folder)
                path.unlink()
        _check_folder(folder)
        staging.rmdir()
    except (OSError, ValueError):
        return False
    return True


def _publish(staging, outputs, sources, generated=None, *, retire=(), keep=(), empty_log=None,
             child=None, folder=None, check_destination=None):
    """出力をまとめて確定する。新しい組に含まれない旧ファイルも、失敗時は一緒に戻す。"""
    if any(outputs.get(dest) is None for dest in retire):
        raise ValueError("取り下げるファイルの元の状態がありません")

    previous = None

    def check_child():
        _check_folder(folder)
        _check_folder(previous)
        if child is not None and child_directory(child[0]) != child:
            raise ValueError(f"保存中に出力フォルダが変わりました（{child[0]}）")

    def check_sources():
        check_child()
        # 同期中や配置中に出力先が作品の入力になった場合も、控えを消す前に戻す。
        if check_destination is not None:
            check_destination()
        # 更新日時と長さが同じ編集もあるので、設計は読み込んだ内容と比べる。
        for model, data in sources.items():
            if not model.is_file() or _read_source(model) != data:
                raise ValueError(f"作成中に設計が変更または削除されました。再度書き出してください（{model}）")

    def unchanged(dest, expected):
        check_child()
        if _output_state(dest) != expected:
            raise ValueError(f"作成中に出力先が変更されています: {dest}")

    # 全件がそろい、設計も出力先も変わっていないことを最初の退避前に確かめる。
    check_sources()
    ready = {}
    for dest, before in outputs.items():
        unchanged(dest, before)
        if dest in retire or dest in keep:
            continue
        src = staging / dest.name
        staged = _output_state(src)
        if staged is None or (staged[2] == 0 and dest != empty_log):  # st_size
            raise ValueError(f"出力ファイルが作成されていないか空です（{dest}）")
        if generated is not None and staged != generated.get(src):
            raise ValueError(f"作成後に一時出力が変更されています: {src}")
        ready[dest] = staged
    # 復旧に失敗した控えは、一時ファイルの自動削除に巻き込まない。
    old = Path(tempfile.mkdtemp(dir=staging.parent, prefix=".halo-previous-"))
    previous = child_directory(old)
    changes = []
    backups = {}
    try:
        for dest, before in outputs.items():
            if dest in keep:
                continue
            unchanged(dest, before)
            backup = old / dest.name if before is not None else None
            if backup is not None:
                try:
                    _move_new(dest, backup)
                except BaseException:
                    # 改名後の時刻復元などで失敗しても、移動済みの原本を復旧に含める。
                    saved = _output_state(backup, restoring=True)
                    if saved is not None and saved[:2] == before[:2]:
                        changes.append((dest, backup, None))
                    raise
            changes.append((dest, backup, None))
            if backup is not None:
                unchanged(dest, None)
                # 移動だけでも ctime は変わる。実体・長さ・更新日時は退避前と比べる。
                saved = _output_state(backup)
                if saved is None or saved[:-1] != before[:-1]:
                    raise ValueError(f"退避中に元のファイルが変更されています: {dest}")
                backups[backup] = saved
            if dest in retire:
                continue
            src = staging / dest.name
            unchanged(src, ready[dest])
            try:
                _move_new(src, dest)
            finally:
                # 例外で戻っても、自分の用意した版だけが取り下げの対象。
                placed = _output_state(dest)
                if placed is not None and placed[:-1] == ready[dest][:-1]:
                    changes[-1] = (dest, backup, placed)
            if changes[-1][2] is None:
                raise ValueError(f"配置中に出力先が変更されています: {dest}")
        # 入れ替え中の編集も、控えを消す前なら一括で戻せる。
        check_sources()
        for dest in keep:
            unchanged(dest, outputs[dest])
        for dest, _, written in changes:
            unchanged(dest, written)
        # 別の画面で開いていた元ファイルへの保存は、移動後の控えに届く。
        for backup, saved in backups.items():
            if _output_state(backup) != saved:
                raise ValueError(f"退避後に元のファイルが変更されています: {backup.name}")
    except BaseException:
        failed = []
        for dest, backup, written in reversed(changes):
            try:
                _check_folder(previous)
                if child is not None and dest.parent == child[0]:
                    if child_directory(child[0]) != child:
                        raise ValueError("保存中に出力フォルダが変わりました")
                # 復旧時も、その間に別の操作で保存されたファイルを消さない。
                if _output_state(dest) != written:
                    if backup is not None:
                        failed.append(dest.name)
                    continue
                if backup is not None:
                    # 退避直前に保護された原本も、保護したまま空いた元の名前に戻す。
                    saved = _output_state(backup, restoring=True)
                    if saved is None or saved[:2] != outputs[dest][:2]:
                        failed.append(dest.name)
                        continue
                if written is not None:
                    # 書いた版だけを取り下げる。移動の直前に差し替わった物は控えと一緒に残す。
                    # 出力名自体が上限に近いときは、取り下げ用の名前だけ短くする。
                    name = dest.name + ".undo"
                    if len(os.fsencode(name)) > 255:
                        name = f"{dest.name[:32]}.{uuid4().hex}.undo"
                    undo = _move_new(dest, old / name)
                    removed = _output_state(undo)
                    if removed is None or removed[:-1] != written[:-1]:
                        failed.append(dest.name)
                        continue
                    undo.unlink()
                if backup is not None:
                    _move_new(backup, dest)
            except (OSError, ValueError):
                failed.append(dest.name)
        if failed:
            raise OSError(f"出力を元に戻せませんでした {failed}。退避先: {old}")
        try:
            _check_folder(previous)
            old.rmdir()
        except (OSError, ValueError) as e:
            raise OSError(f"出力を中断しました。退避先にファイルが残っています。確認してください（{old}）") from e
        raise
    # 確定後は未変更の控えだけを消す。後から追加された作品は残して場所を伝える。
    try:
        for backup, saved in backups.items():
            if _output_state(backup) == saved:
                _check_folder(previous)
                backup.unlink()
        _check_folder(previous)
        old.rmdir()
    except (OSError, ValueError) as e:
        raise OSError(f"書き出しは完了しましたが、退避先にファイルが残っています。確認してください（{old}）") from e


def _write_new(path, write, expected_size=None, *, compare=None):
    """同名の保存を置換せず、必要なら元のバイト列か compare(開始, 終端) と照合する。"""
    with path.open("xb" if compare is None else "x+b") as stream:
        write(stream)
        stream.flush()
        info = os.fstat(stream.fileno())
        size = stream.tell()
        if compare is not None:
            # 画素や面の検査だけではPNGの終端などの破損が分からない。
            if not callable(compare) and size != len(compare):
                raise ValueError(f"一時出力の長さが一致しません: {path}")
            stream.seek(0)
            block = 1024 ** 2
            for offset in range(0, size, block):
                end = min(offset + block, size)
                actual = stream.read(end - offset)
                # 例外のフレームに画像の memoryview の切り出しを残すと BytesIO を閉じられない。
                if len(actual) != end - offset or actual != (compare(offset, end) if callable(compare) else compare[offset:end]):
                    raise ValueError(f"一時出力の内容が一致しません: {path}")
            after = os.fstat(stream.fileno())
            if (after.st_size != size or after.st_mtime_ns != info.st_mtime_ns
                    or after.st_ctime_ns != info.st_ctime_ns):
                raise ValueError(f"読み戻し中に一時出力が変更されています: {path}")
    current = _output_state(path)
    # Windowsは閉じた時に更新時刻が確定する。以後は全OSでlstat同士を比較する。
    if (current is None or current[:3] != (info.st_dev, info.st_ino, size)
            or info.st_size != size or (not size and expected_size != 0)
            or (expected_size is not None and size != expected_size)
            or (os.name != "nt" and current[3:] != (info.st_mtime_ns, info.st_ctime_ns))):
        raise ValueError(f"書き込み中に一時出力が変更されています: {path}")
    return current


def snapshot_output(path):
    """上書き候補が通常のファイルかを確かめ、控えに使う元のバイト列を読む。"""
    state = _output_state(path)
    if state is None:
        return None, None
    def opener(name, flags):
        return os.open(name, flags | getattr(os, "O_NONBLOCK", 0) | getattr(os, "O_NOFOLLOW", 0))
    with open(path, "rb", opener=opener) as stream:
        opened = os.fstat(stream.fileno())
        if not stat.S_ISREG(opened.st_mode) or (opened.st_dev, opened.st_ino) != state[:2]:
            raise ValueError(f"読み込むファイルが変わりました（{path}）")
        raw = stream.read()
    if len(raw) != state[2] or _output_state(path) != state:
        raise ValueError(f"読み込み中にファイルが変わりました（{path}）")
    return state, raw


def child_directory(path):
    """画像などを作品直下の別フォルダへ保存する時の照合用。リンクや別のドライブは使わない。"""
    info = path.lstat()
    if (not stat.S_ISDIR(info.st_mode) or path.name == ".."
            or path.resolve() != path.parent.resolve() / path.name
            or info.st_dev != path.parent.stat().st_dev):
        raise ValueError(f"保存先のフォルダを確認してください（{path}）")
    return path, info.st_dev, info.st_ino


def save_documents(files, before, sources, *, empty_log=None, retire=(), keep=(), child=None,
                   check_destination=None):
    """変更分を保存し、取り下げ分も一緒に復旧する。変更しない組のファイルは前後で照合する。"""
    retire, keep = frozenset(retire), frozenset(keep)
    parents = {p.parent for p in before}
    if child is not None:
        # 一時保存・退避は同じ階層に並べるため、階層をまたぐ同名ファイルも不可。
        if (not files or next(iter(files)).parent != child[0].parent
                or child_directory(child[0]) != child
                or len({p.name.casefold() for p in before}) != len(before)):
            raise ValueError("保存先のフォルダまたはファイル名が不正です")
        parents.discard(child[0])
    if (not files or files.keys() | retire | keep != before.keys()
            or len(files) + len(retire) + len(keep) != len(before)
            or len(parents) != 1):
        raise ValueError("一緒に保存するファイルと保存前の場所を確認してください")
    if empty_log is not None and (empty_log.suffix != ".log" or files.get(empty_log) != b""):
        raise ValueError("空の履歴以外は内容が必要です")
    staging = Path(tempfile.mkdtemp(dir=next(iter(files)).parent, prefix=".halo-save-"))
    folder = child_directory(staging)
    generated = {}
    try:
        for dest, raw in files.items():
            _check_folder(folder)
            sync_error = None
            def emit(stream):
                nonlocal sync_error
                stream.write(raw)
                stream.flush()
                try:
                    os.fsync(stream.fileno())
                except OSError as error:
                    # 同期だけに失敗しても、読み戻しで自分の版と確認できた物は片付ける。
                    sync_error = error
            path = staging / dest.name
            generated[path] = _write_new(path, emit, len(raw), compare=raw)
            if sync_error is not None:
                raise sync_error
        _publish(staging, before, sources, generated, empty_log=empty_log, retire=retire, keep=keep,
                 child=child, folder=folder, check_destination=check_destination)
    except BaseException as error:
        if not _clean_staging(staging, generated, folder):
            error.add_note(f"作業先のファイルを確認してください（{staging}）")
        raise
    if not _clean_staging(staging, generated, folder):
        raise OSError(f"保存後の作業先に別のファイルがあります（{staging}）")


def _render(jobs, used, backend, staging, verify, generated):
    if verify and backend == "rust":
        from .rs_glb import ReadBatch
        backend = ReadBatch(backend)
    results = []
    for model, spec, dest_glb, dest_png in jobs:
        parts = _assemble(spec)
        image = views(parts, backend=used["backend"])
        glb = staging / dest_glb.name
        png = staging / dest_png.name
        data = export.glb_bytes(_glb_writer(parts))
        generated[glb] = _write_new(glb, lambda stream: stream.write(data), compare=data)
        del data
        # 終端が欠けても画素は読めるため、書き込む前にPNGの全長を確定する。
        with BytesIO() as encoded:
            image.save(encoded, format="PNG")
            with encoded.getbuffer() as data:
                generated[png] = _write_new(png, lambda stream: stream.write(data), compare=data)
        row = dict(ok=True, checked=False, quality="未確認", platform=platform.system(),
                   backend="cpu", raster=used, parts=len(parts), triangles=sum(len(p.T) for p in parts),
                   glb=str(dest_glb), png=str(dest_png))
        if verify:
            row["readback"] = check_glb(parts, glb, backend)
            with Image.open(png) as saved:
                ref = views(parts) if used["backend"] == "rust" else image
                if not np.array_equal(saved, ref):
                    raise ValueError(f"{model.name}: 保存した確認図がPython版と一致しません")
            row["checked"] = True
        results.append(row)
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path, nargs="+")
    parser.add_argument("--verify", action="store_true", help="保存したGLBの各部品と確認図の画素を照合")
    parser.add_argument("--out", type=Path, required=True, help="出力フォルダ")
    parser.add_argument("--backend", choices=native_rs.BACKENDS, default="python",
                        help="確認図の計算。rust が使えないときは python に戻して理由を記録")
    args = parser.parse_args()
    try:
        rows = render_models(args.model, args.out, args.backend, args.verify)
        report = rows[0] if len(rows) == 1 else dict(ok=True, checked=args.verify, quality="未確認", models=rows)
    except (ValueError, TypeError, KeyError, IndexError, OSError, RuntimeError, ArithmeticError) as e:
        report = dict(ok=False, checked=False, error=str(e))
    print(json.dumps(report, ensure_ascii=False))
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf8")
    raise SystemExit(main())
