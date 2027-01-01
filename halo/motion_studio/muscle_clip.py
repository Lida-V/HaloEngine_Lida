# Copyright (c) 2026 Lida
"""筋変形後の頂点列と共通の三角形から、再生できる独立した検査用GLBを作る。"""
import argparse
import json
import math
import os
from pathlib import Path
import tempfile
import zipfile

import numpy as np

from halo.core.coords import world_to_glb
from . import head_clip, head_reduce


def _array(stream, size, kinds, limit):
    """配列を確保する前にヘッダーと実データの長さを照合する。"""
    version = np.lib.format.read_magic(stream)
    readers = {(1, 0): np.lib.format.read_array_header_1_0,
               (2, 0): np.lib.format.read_array_header_2_0}
    if version not in readers:
        raise ValueError("未対応のNPY版です")
    shape, fortran, dtype = readers[version](stream)
    if dtype.kind not in kinds or any(type(n) is not int or n < 1 for n in shape):
        raise ValueError("配列の型か寸法が不正です")
    length = math.prod(shape)*dtype.itemsize
    if not 0 < length <= limit or length + stream.tell() != size:
        raise ValueError("配列の長さが不正です")
    raw = stream.read(length+1)
    if len(raw) != length:
        raise ValueError("配列が途中で切れています")
    return np.frombuffer(raw, dtype=dtype).reshape(shape, order="F" if fortran else "C")


def _load(source, triangles):
    with zipfile.ZipFile(source) as z:
        def read(name, kinds, limit):
            if z.namelist().count(name) != 1:
                raise ValueError(f"{name} が一つ必要です")
            info = z.getinfo(name)
            if info.compress_type not in (zipfile.ZIP_STORED, zipfile.ZIP_DEFLATED):
                raise ValueError("未対応の圧縮方式です")
            with z.open(info) as f:
                return _array(f, info.file_size, kinds, limit)
        vertices = read("vertices.npy", "f", 96 << 20)
        text = read("report.npy", "U", 16 << 20)
    if text.ndim != 0:
        raise ValueError("reportはJSON文字列が必要です")
    report = json.loads(text.item())
    if (not isinstance(report, dict) or type(report.get("frames")) is not int or
            vertices.ndim != 3 or vertices.shape[2] != 3 or vertices.shape[0] != report["frames"]
            or not isinstance(report.get("attribution"), list)):
        raise ValueError("筋変形の報告と頂点列が一致しません")
    with open(triangles, "rb") as f:
        faces = _array(f, os.fstat(f.fileno()).st_size, "iu", 8 << 20)
    if (faces.ndim != 2 or faces.shape[1] != 3 or len(faces) > 262144 or
            faces.min() < 0 or faces.max() >= vertices.shape[1] or
            np.any(faces == np.roll(faces, 1, axis=1))):
        raise ValueError("面は異なる頂点3個を0始まりで指定してください")
    if (not 2 <= len(vertices) <= 480 or vertices.shape[1] > 65536 or
            vertices.size > 12000000 or not np.isfinite(vertices).all() or
            np.max(np.abs(vertices)) > 1e4):
        raise ValueError("2〜480コマ、各65536頂点以内、合計400万頂点以内の世界座標(m)が必要です")
    return world_to_glb(vertices.astype(float)), faces, report


def export(source, triangles, output, *, fps, max_targets=16, tolerance_mm=.1):
    """各時刻の頂点位置を圧縮し、読み戻した座標の誤差をmmで返す。"""
    if type(fps) not in (int, float) or not 1 <= fps <= 240:
        raise ValueError("fpsは1〜240で指定してください")
    limit, tolerance = head_reduce._check_options(max_targets, tolerance_mm)
    output = Path(output)
    if os.path.lexists(output):
        raise FileExistsError(output)
    verts, faces, report = _load(source, triangles)
    n = len(verts)
    original = np.arange(n, dtype=float)/fps
    times = original.astype(np.float32)
    rest = verts[0].copy()
    base = rest.astype(np.float32)
    # 各コマを1本の変位基底と見なし、表情と同じ圧縮・時刻検査を通す。
    verts -= rest
    used = np.flatnonzero(np.any(verts != 0, axis=(1, 2)))
    coeff = np.eye(n)
    targets, weights = head_reduce._reduce(verts, used, coeff, limit)
    args = ((rest, verts, used, coeff), original)
    errors = head_reduce._timeline_errors(*args, times, base, targets, weights)*1000
    ok = np.flatnonzero(errors <= tolerance)
    if not len(ok):
        raise ValueError(f"許容誤差を超えます。上限{limit}本で最小{errors.min():.6g} mm")
    k = int(ok[0])
    writer = head_reduce._writer(base, faces, times, targets[:k], weights[:, :k])
    for key in ("meshes", "nodes", "animations"):
        writer.j[key][0]["name"] = "muscle_clip"
    extras = dict(fps=fps, frames=n, attribution=report["attribution"])
    for key in ("shot", "start_frame"):
        if type(report.get(key)) is int:
            extras[key] = report[key]
    json.dumps(extras, allow_nan=False)
    writer.j["asset"]["extras"] = extras
    with tempfile.TemporaryDirectory(dir=output.parent) as folder:
        path = Path(folder)/"clip.glb"
        writer.save(path)
        if path.stat().st_size > head_clip.MAX_OUTPUT_BYTES:
            raise ValueError("GLBが32 MiBを超えます")
        b, tri, stamps, shapes, values = head_reduce._read_back(path, n)
        if not np.array_equal(tri, faces) or not np.array_equal(stamps, times):
            raise ValueError("面または時刻が一致しません")
        error = float(head_reduce._timeline_errors(*args, stamps, b, shapes, values)[-1]*1000)
        if not error <= tolerance:
            raise ValueError("読戻しで許容誤差を超えました")
        head_clip._publish(path, output)
    return dict(frames=n, vertices=len(base), triangles=len(faces), targets=k,
                max_error_mm=error, last_key_seconds=float(times[-1]))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("source", "triangles", "output"):
        p.add_argument(name, type=Path)
    p.add_argument("--fps", type=float, required=True)
    p.add_argument("--max-targets", type=int, default=16)
    p.add_argument("--tolerance-mm", type=float, default=.1)
    try:
        print(json.dumps(export(**vars(p.parse_args())), ensure_ascii=False))
    except (ValueError, OSError, EOFError, zipfile.BadZipFile, np.linalg.LinAlgError) as e:
        p.error(str(e))


if __name__ == "__main__":
    main()
