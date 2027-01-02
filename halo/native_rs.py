# Copyright (c) 2026 Lida
"""任意のRust計算ライブラリ（RS02）の読み込みと切り替え。

既定は常に Python 版。backend="rust" を選んだときだけ使う。
ライブラリの欠落・版違いは Python 版へ戻し、理由を記録する。計算の異常は止める。
"""
import ctypes as ct
from functools import lru_cache
import hashlib
import json
from pathlib import Path
import platform
import sys

import numpy as np

ABI = 1
BACKENDS = ("python", "rust")
_ERRORS = {-1: "入力の長さ・番号・値が不正です", -9: "計算中に異常が起きました"}


class Unavailable(RuntimeError):
    """ライブラリを使えない。形の計算の失敗とは区別する。"""


def target():
    cpu = platform.machine().lower()
    return f"{sys.platform}-{dict(x86_64='amd64', aarch64='arm64').get(cpu, cpu)}"


def library():
    return {"win32": "halo_rs.dll", "darwin": "libhalo_rs.dylib"}.get(sys.platform, "libhalo_rs.so")


def folder():
    return Path(__file__).resolve().parents[1] / "bin/rs" / target()


def source_hash(path):
    # Git の改行変換で版違いと判定しない。
    return hashlib.sha256(Path(path).read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def load(place=None):
    """版と中身を確かめて開く。開けないときは Unavailable。"""
    place = folder() if place is None else Path(place)
    path = place / library()
    try:
        info = json.loads((place / "build.json").read_text("utf8"))
        data = path.read_bytes()
    except (OSError, ValueError) as e:
        raise Unavailable(f"Rust版がありません（python engine/build_rs.py）: {type(e).__name__}") from e
    if not isinstance(info, dict) or type(info.get("abi")) is not int or info["abi"] != ABI:
        raise Unavailable("Rust版の版が違います（python engine/build_rs.py）")
    if info.get("target") != target():
        raise Unavailable("Rust版のOSまたはCPUが違います（python engine/build_rs.py）")
    source = Path(__file__).resolve().parents[1] / "engine/halo_rs.rs"
    try:
        if source.is_file() and info.get("source_sha256") != source_hash(source):
            raise Unavailable("Rust版のソースが変わっています（python engine/build_rs.py）")
    except OSError as e:
        raise Unavailable("Rust版のソースを確認できません") from e
    # Linuxで途中までの共有ライブラリを開くと、例外になる前にプロセスが停止し得る。
    if type(info.get("bytes")) is not int or info["bytes"] != len(data):
        raise Unavailable("Rust版の長さが記録と一致しません（python engine/build_rs.py）")
    if info.get("library_sha256") != hashlib.sha256(data).hexdigest():
        raise Unavailable("Rust版のファイルが記録と一致しません（python engine/build_rs.py）")
    try:
        dll = ct.CDLL(str(path))
        dll.hrs_abi.restype = ct.c_uint32
        if dll.hrs_abi() != ABI:
            raise Unavailable("Rust版の版が違います（python engine/build_rs.py）")
        size, ptr = ct.c_size_t, ct.c_void_p
        dll.hrs_raster.restype = ct.c_int64
        dll.hrs_raster.argtypes = [ptr, ptr, size, ptr, ptr, size, ptr, size, ptr, size, ptr, ptr]
        if hasattr(dll, "hrs_rubble_vertices"):
            dll.hrs_rubble_vertices.restype = ct.c_int64
            dll.hrs_rubble_vertices.argtypes = [ptr, ptr, size, ptr, size, ptr, ptr]
    except (OSError, AttributeError) as e:
        raise Unavailable(f"Rust版を開けません: {type(e).__name__}") from e
    return dll


@lru_cache(maxsize=1)
def _shared():
    return load()


def choose(backend):
    """使う版 → (rust のライブラリまたは None, 記録)。"""
    if backend not in BACKENDS:
        raise ValueError(f"backend は {BACKENDS} のいずれかです")
    if backend == "python":
        return None, dict(backend="python")
    try:
        return _shared(), dict(backend="rust")
    except Unavailable as e:
        return None, dict(backend="python", requested="rust", reason=str(e))


def _array(a, dtype, shape):
    a = np.require(a, dtype=dtype, requirements=["C", "A"])
    if a.ndim != len(shape) or any(want is not None and have != want for have, want in zip(a.shape, shape)):
        raise ValueError(f"配列の形が違います {a.shape}")
    return a


def _result(code):
    if code < 0:
        message = _ERRORS.get(code, f"不明な状態 {code}")
        raise (ValueError if code == -1 else RuntimeError)(f"Rust版: {message}")
    return code


def rubble_vertices(dll, points, owners, states, origin):
    """局所頂点と部材番号から、面の順を保ったまま世界座標を返す。"""
    v = _array(points, np.float64, (None, 3))
    ids = _array(owners, np.int64, (len(v),))
    a = _array(states, np.float64, (None, 27))
    o = _array(origin, np.float64, (3,))
    dst = np.empty_like(v)
    count = _result(dll.hrs_rubble_vertices(v.ctypes.data, ids.ctypes.data, len(v),
                                            a.ctypes.data, len(a), o.ctypes.data, dst.ctypes.data))
    if count != len(v):
        raise RuntimeError("Rust版の破片の頂点数が一致しません")
    return dst


def raster(dll, points, normals, tri, mat, colors, light, size):
    """1方向の最前面 → (奥行き, 色付きと無地)。"""
    q, n = _array(points, np.float64, (None, 3)), _array(normals, np.float64, (len(points), 3))
    t, m = _array(tri, np.int64, (None, 3)), _array(mat, np.int64, (len(tri),))
    c, l = _array(colors, np.float64, (None, 3)), _array(light, np.float64, (3,))
    if type(size) is not int or not 0 < size <= 16384:
        raise ValueError("画像の大きさは1〜16384です")
    depth = np.empty((size, size))
    rgb = np.empty((2, size, size, 3), np.uint8)
    _result(dll.hrs_raster(q.ctypes.data, n.ctypes.data, len(q), t.ctypes.data, m.ctypes.data, len(t),
                           c.ctypes.data, len(c), l.ctypes.data, size, depth.ctypes.data, rgb.ctypes.data))
    return depth, rgb
