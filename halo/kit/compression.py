# Copyright (c) 2026 Lida
"""MC36。任意の復号器を子プロセスで使用し、通常のGLB検査に渡す。"""
import ctypes as ct
import importlib.util
import json
import os
from pathlib import Path
import platform
import struct
import subprocess
import sys
from tempfile import TemporaryDirectory

import numpy as np

from ..core.glb import CT, NC, Glb, Writer

MESH = "EXT_meshopt_compression"
KHR = "KHR_meshopt_compression"
DRACO = "KHR_draco_mesh_compression"
EXTS = {MESH, KHR, DRACO, "KHR_mesh_quantization"}
ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT.parent/"codecs" if ROOT.suffix == ".pyz" else ROOT/"work/MC36/codecs"
FOLDER = BASE/("%s-%s-cp%d%d" % (sys.platform, platform.machine().lower(), *sys.version_info[:2]))
LIB = FOLDER/("meshopt"+{"win32":".dll","darwin":".dylib"}.get(sys.platform, ".so"))
LIMIT = 256*1024**2


if sys.platform == "darwin" and platform.machine().lower() == "arm64" and ROOT.suffix != ".pyz":
    from pathlib import PosixPath

    class _MacCodec(PosixPath):
        """制作机と診断が LIB.with_name で探す再生器だけ、同梱版も探す。"""
        def with_name(self, name):
            local = super().with_name(name)
            if name == "modelkit_live.dylib" and not local.is_file():
                bundled = ROOT/"bin/native/darwin-arm64"/name
                if bundled.is_file():
                    return bundled
            return local

    LIB = _MacCodec(LIB)


def _codec_error(name, folder):
    return ValueError(f"{name} を読み込めません。OS・Pythonに合う圧縮部品を確認してください（{folder}）。"
                      "設計から通常のGLBを書き出すには圧縮を指定せずに再試行してください。")


def draco():
    from importlib.machinery import PathFinder
    spec = PathFinder.find_spec("DracoPy", [str(FOLDER)])
    if spec is None:
        raise _codec_error("DracoPy", FOLDER)
    dll = FOLDER/"dracopy-2.2.0.data/platlib"
    handle = os.add_dll_directory(str(dll)) if sys.platform == "win32" and dll.exists() else None
    try:
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        return mod
    except (ImportError, OSError) as exc:
        raise _codec_error("DracoPy", FOLDER) from exc
    finally:
        if handle:
            handle.close()


def meshopt():
    try:
        lib = ct.CDLL(str(LIB))
    except OSError as exc:
        raise _codec_error(LIB.name, LIB.parent) from exc
    for suffix in ("VertexBuffer", "IndexBuffer", "IndexSequence"):
        fn = getattr(lib, "meshopt_decode"+suffix)
        fn.argtypes = [ct.c_void_p, ct.c_size_t, ct.c_size_t, ct.c_char_p, ct.c_size_t]
        fn.restype = ct.c_int
    for suffix in ("Oct", "Quat", "Exp", "Color"):
        fn = getattr(lib, "meshopt_decodeFilter"+suffix)
        fn.argtypes = [ct.c_void_p, ct.c_size_t, ct.c_size_t]
        fn.restype = None
    return lib


def integer(n, minimum=0):
    if type(n) is not int or n < minimum:
        raise ValueError("圧縮データの長さ・番号が不正です")
    return n


def block(data, ref):
    start = integer(ref.get("byteOffset", 0))
    end = start + integer(ref["byteLength"], 1)
    if integer(ref["buffer"]) or end > len(data):
        raise ValueError("内蔵バッファの範囲外です")
    return data[start:end]


def unpack_view(lib, view, ext, raw, extension=MESH):
    n, stride = integer(ext["count"], 1), integer(ext["byteStride"], 1)
    mode, filt = ext["mode"], ext.get("filter", "NONE")
    size = n*stride
    if (size != integer(view["byteLength"]) or stride != view.get("byteStride", stride)
            or size > LIMIT or mode not in ("ATTRIBUTES", "TRIANGLES", "INDICES")):
        raise ValueError("meshopt の長さ・モードが不正です")
    if mode == "ATTRIBUTES":
        if (stride > 256 or stride % 4 or filt not in ("NONE","OCTAHEDRAL","QUATERNION","EXPONENTIAL","COLOR")
                or filt == "COLOR" and extension != KHR
                or filt in ("OCTAHEDRAL","COLOR") and stride not in (4,8)
                or filt == "QUATERNION" and stride != 8):
            raise ValueError("meshopt の属性幅・フィルターが不正です")
        decode = lib.meshopt_decodeVertexBuffer
    else:
        if stride not in (2,4) or filt != "NONE" or mode == "TRIANGLES" and n % 3:
            raise ValueError("meshopt の索引が不正です")
        decode = lib.meshopt_decodeIndexBuffer if mode == "TRIANGLES" else lib.meshopt_decodeIndexSequence
    out = ct.create_string_buffer(size)
    if decode(out, n, stride, raw, len(raw)):
        raise ValueError("meshopt の復号に失敗しました")
    if filt != "NONE":
        suffix = {"QUATERNION":"Quat","OCTAHEDRAL":"Oct","EXPONENTIAL":"Exp","COLOR":"Color"}[filt]
        getattr(lib, "meshopt_decodeFilter"+suffix)(out, n, stride)
    return out.raw


def unpack_primitive(w, p, ext, mod):
    if p.get("mode", 4) != 4 or "indices" not in p or "POSITION" not in ext["attributes"]:
        raise ValueError("Draco は索引と位置を持つ三角形に対応しています")
    ref = w.j["bufferViews"][integer(ext["bufferView"])]
    raw = block(w.b.getvalue(), ref)
    if not raw.startswith(b"DRACO"):
        raise ValueError("Draco のヘッダーが不正です")
    mesh = mod.decode(raw)
    attrs = {a["unique_id"]:a["data"] for a in mesh.attributes}

    def put(index, data):
        # 通常の属性や別のプリミティブと共有する元の参照は変更しない。
        acc = w.j["accessors"][integer(index)].copy()
        dtype = np.dtype(CT[acc["componentType"]])
        if (data.shape != (integer(acc["count"], 1), NC[acc["type"]]) or "sparse" in acc
                or not np.isfinite(data).all() or data.size*dtype.itemsize > LIMIT):
            raise ValueError("Draco の配列とアクセサが一致しません")
        if dtype.kind in "iu":
            bounds = np.iinfo(dtype)
            if data.dtype.kind not in "iu" or data.min() < bounds.min or data.max() > bounds.max:
                raise ValueError("Draco の整数属性が範囲外です")
        packed = data.astype(dtype).tobytes()
        if index in w.decoded:
            prior, payload = w.decoded[index]
            if packed != payload:
                raise ValueError("Dracoの共有頂点に異なる復号結果があります")
            return prior
        acc.pop("byteOffset", None)
        acc["bufferView"] = w.blob(packed)
        w.j["accessors"].append(acc)
        w.decoded[index] = len(w.j["accessors"])-1, packed
        return len(w.j["accessors"])-1

    p["indices"] = put(p["indices"], mesh.faces.reshape(-1, 1))
    for key, uid in ext["attributes"].items():
        p["attributes"][key] = put(p["attributes"][key], attrs[integer(uid)])


def header(stream):
    magic, version, total, length, kind = struct.unpack("<4sIIII", stream.read(20))
    if (magic != b"glTF" or version != 2 or kind != 0x4E4F534A or total < 20+length
            or total != os.fstat(stream.fileno()).st_size):
        raise ValueError("GLB 2.0の先頭または長さが不正です")
    return json.loads(stream.read(length)), total


def expand(src, dst):
    w = Writer()
    w.decoded = {}
    with open(src, "rb") as f:
        j, total = header(f)
        size, kind = struct.unpack("<II", f.read(8))
        limit = integer(j["buffers"][0]["byteLength"])
        if kind != 0x004E4942 or size < limit or f.tell()+size > total:
            raise ValueError("GLBの内蔵データが不足しています")
        data = f.read(limit)
    from .exchange import SUPPORTED
    if any("uri" in b for b in j["buffers"]) or set(j.get("extensionsRequired", []))-EXTS-SUPPORTED:
        raise ValueError("外部バッファか未対応の必須拡張があります")
    w.j = j
    w.b.write(data)
    libs = {}
    # meshoptの復元用に指定された仮想バッファは、参照をすべて解決してから外す。
    for view in list(j["bufferViews"]):
        extensions = view.get("extensions", {})
        if MESH in extensions and KHR in extensions:
            raise ValueError("同じビューにmeshoptが重複しています")
        codec = KHR if KHR in extensions else MESH
        ext = extensions.pop(codec, None)
        buf = j["buffers"][integer(view["buffer"])]
        if integer(view.get("byteOffset", 0))+integer(view["byteLength"], 1) > integer(buf["byteLength"]):
            raise ValueError("bufferView がバッファの範囲外です")
        if ext is None:
            block(data, view)
            continue
        if codec not in libs:
            libs[codec] = meshopt()
        if w.b.tell()-limit + view["byteLength"] > LIMIT:
            raise ValueError("復元するデータが256 MiBを超えています")
        raw = unpack_view(libs[codec], view, ext, block(data, ext), codec)
        w.blob(raw)
        view.update(j["bufferViews"].pop())
    for mesh in j["meshes"]:
        for p in mesh["primitives"]:
            ext = p.get("extensions", {}).pop(DRACO, None)
            if ext is not None:
                if DRACO not in libs:
                    libs[DRACO] = draco()
                unpack_primitive(w, p, ext, libs[DRACO])
                if w.b.tell()-limit > LIMIT:
                    raise ValueError("復元するデータが256 MiBを超えています")
    if (set(j.get("extensionsRequired", [])) & {MESH, KHR, DRACO})-libs.keys():
        raise ValueError("必須の圧縮データがありません")
    j["buffers"] = [{}]
    for k in ("extensionsRequired","extensionsUsed"):
        j[k] = [e for e in j.get(k, []) if e not in EXTS]
    w.save(dst)


def open_glb(path):
    from .exchange import internalize
    try:
        if Path(path).suffix.lower()==".gltf":
            with TemporaryDirectory() as folder:
                target = Path(folder)/"input.glb"
                internalize(path,target)
                return open_glb(target)
        with open(path, "rb") as f:
            j, _ = header(f)
        if any("uri" in b for b in j.get("buffers",[])):
            with TemporaryDirectory() as folder:
                target = Path(folder)/"input.glb"
                internalize(path,target)
                return open_glb(target)
        if not EXTS.intersection(j.get("extensionsUsed", [])+j.get("extensionsRequired", [])):
            return Glb(path)
    except (struct.error, AttributeError, TypeError, UnicodeError, KeyError, IndexError) as e:
        raise ValueError("GLBの構造が不正です") from e
    # 壊れた圧縮列でネイティブ側が異常終了しても制作机と編集中の設計を残す。
    with TemporaryDirectory() as temp:
        output = Path(temp)/"decoded.glb"
        entry = ("import sys; sys.path.insert(0,sys.argv[1]); "
                 "from halo.kit.compression import expand; expand(*sys.argv[2:])")
        try:
            result = subprocess.run([sys.executable, "-P", "-X", "utf8", "-c", entry,
                                     str(ROOT), str(Path(path).resolve()), str(output)],
                                    capture_output=True, timeout=90)
        except subprocess.TimeoutExpired as e:
            raise ValueError("GLBの復号が90秒を超えました") from e
        if result.returncode:
            detail = result.stderr.decode("utf-8", "replace").strip().splitlines()
            raise ValueError("GLBの復号失敗 " + (detail[-1] if detail else str(result.returncode)))
        return Glb(output)
