# Copyright (c) 2026 Lida
"""Windows 配布用。制作側が指定したコンパイル済みのうち、hr_open が使うものだけを選ぶ。"""
from functools import lru_cache
from pathlib import Path
import struct


ARCHIVE = "bin/gpu/win32-amd64/d3d11.zip"
MODES = "bin/gpu/win32-amd64/d3d11_modes.zip"
SOURCES = ("engine/shaders.hlsl", "engine/lighting_post.hlsl",
           "engine/moving_bounce.hlsl", "engine/wave_surface.hlsl")


def _fnv(data, value=14695981039346656037):
    for byte in data:
        value = ((value ^ byte) * 1099511628211) & 0xffffffffffffffff
    return value


def _entries(files, source_seed=None):
    # engine/halo_core.cpp の hr_open と同じ連結順。改行をそろえた後の配布物を入力にする。
    if source_seed is None:
        source_seed = _fnv(files[SOURCES[0]])
    # 共通の先頭部分を一度だけ走査する。区切りの改行は追加ソースの直前だけ。
    prefix = _fnv(b"\n", source_seed)
    groups = [
        (source_seed, "VSMain VSInk VSShadow0 VSShadow1 VSShadowL VSQuad VSShadowMask VSTuft VSDrop VSFlow "
                 "VSCrest VSSheet VSGrove VSGroveInk VSGrove0 VSGrove1 VSGroveL "
                 "PSMain PSShadowMask PSInk PSSky PSDown PSBright PSFinal PSSoftX PSSoftY PSGiX PSGiY "
                 "PSTuft PSBake PSDrop PSIceDepth"),
        (_fnv(files["engine/lighting_post.hlsl"], prefix),
         "PSIndirect PSOptics PSLinear PSDepthLT PSNearLT PSReflectLT PSComposeLT PSLensLT PSBlurXLT PSBlurYLT"),
        (_fnv(files["engine/moving_bounce.hlsl"], prefix), "PSRelay PSMovingBounce"),
        (_fnv(files["engine/wave_surface.hlsl"].removeprefix(b"\xef\xbb\xbf"), prefix), "PSFlow PSCrest"),
    ]
    for seed, names in groups:
        for name in names.split():
            target = name[:2].lower() + "_5_0"
            # PSMain は最適化済みがあれば通常描画で優先。短時間で作れる方は診断にも必要。
            for flag in ((32768, 4) if name == "PSMain" else (32768,)):
                key = _fnv((name + target).encode("ascii") + struct.pack("<I", flag), seed)
                yield name, key, flag


def _modes(source, source_seed=None):
    # 元のHLSL・描画方式・コンパイル設定のすべてが一致する場合だけ使用。
    seed = _fnv(source) if source_seed is None else source_seed
    for name, mode in (("PSMainToon", 0), ("PSMainNoSolid", 1), ("PSMainClay", 2),
                       ("PSMainNoIce", "no_ice"), ("PSMainIcePlain", "ice_plain")):
        key = _fnv((name+"ps_5_0").encode("ascii")+struct.pack("<I", 4), seed)
        yield name, key, mode


def entries(files):
    for name, key, _ in _entries(files):
        yield name, key


def _checked(raw, name, key):
    size = len(raw) - 24
    if (size < 32 or raw[:20] != struct.pack("<4sIQI", b"HLSC", 1, key, size)
            or raw[24:28] != b"DXBC" or struct.unpack_from("<I", raw, 48)[0] != size):
        raise ValueError(f"{name} の保存内容が不正です。{key:016x}.cso")
    # 構造体末尾の詰め物は配布物に持ち込まない。
    return raw[:20] + bytes(4) + raw[24:]


def pack(files, folder):
    """指定された信頼済みの制作先だけを読む。古い版や一時フォルダの全件収集はしない。"""
    folder = Path(folder)
    packed = {}
    # --commit で過去の DLL を配布するときは従来通り両方必要。
    supports_fast = "HALO_SHADER_O3".encode("utf-16le") in files.get("bin/halo_core.dll", b"")
    for name, key, flag in _entries(files):
        filename = f"{key:016x}.cso"
        path = folder / filename
        if (name == "PSMain" and flag == 32768 and supports_fast
                and not path.is_symlink() and not path.exists()):
            continue
        if path.is_symlink() or not path.is_file():
            raise ValueError(f"{name} の準備が必要です。{filename}")
        packed["work/cache/shaders/" + filename] = _checked(path.read_bytes(), name, key)
    return packed


@lru_cache(maxsize=1)
def prepare(root):
    """D3D11の初期化前に一度だけ、現在のソースと設定に合う不足分を補う。"""
    import zipfile
    count = 0
    cache = root / "work/cache/shaders"
    try:
        for directory in (root / "work", cache.parent, cache):
            if directory.is_symlink() or (hasattr(directory, "is_junction") and directory.is_junction()):
                return 0
        files = {rel: (root / rel).read_bytes() for rel in SOURCES}
    except OSError:
        return 0
    source = files[SOURCES[0]]
    seed = _fnv(source)
    for archive, entries in ((root / ARCHIVE, _entries(files, seed)),
                             (root / MODES, _modes(source, seed))):
        try:
            if not archive.is_file() or archive.is_symlink():
                continue
            with zipfile.ZipFile(archive) as z:
                count += _install(z, entries, cache)
        except (OSError, ValueError, RuntimeError, zipfile.BadZipFile):
            continue  # 専用版がなくても従来版だけで描ける。
    return count


def _install(z, entries, cache):
    import os
    import tempfile
    import zipfile
    import zlib
    count = 0
    for name, key, flag in entries:
        if name == "PSMain" and flag != 4:
            continue  # 最適化済みの優先順位と強制生成の指定はDLL側で決める。
        path = cache / f"{key:016x}.cso"
        if path.exists() or path.is_symlink():
            continue
        try:
            entry = z.getinfo(path.name)
            if entry.file_size > 16*1024*1024:
                continue
            data = _checked(z.read(entry), name, key)
        except (KeyError, ValueError, zipfile.BadZipFile, zlib.error, EOFError):
            continue
        cache.mkdir(parents=True, exist_ok=True)
        # 一度に全体を公開。別プロセスが先に作った場合も上書きしない。
        tmp = tempfile.NamedTemporaryFile(dir=cache, delete=False)
        try:
            with tmp:
                tmp.write(data)
            if os.name == "nt":
                os.rename(tmp.name, path)  # Windowsでは同名ファイルがあると失敗する。
            else:
                os.link(tmp.name, path)
            count += 1
        except FileExistsError:
            pass
        finally:
            Path(tmp.name).unlink(missing_ok=True)
    return count


def _mode_source(source, mode):
    """配布準備だけで使う。本体側で確認した条件以外は共通版と同じ式を残す。"""
    if mode == "ice_plain":
        # 材質表なしでは iceSurface に入らない。呼び出し自体を削ると斜めの
        # 氷の輪郭に差が出たので、関数内の材質番号だけを固定する。
        token = b"int kind=(int)desc.x;"
        if source.count(token) != 1:
            raise ValueError("氷の下の材質の分岐を確認してください")
        return source.replace(token, b"int kind=0;")
    if mode == "no_ice":
        # 氷（22）が未登録の場面。地層・積雪・水たまりを残し、氷底への光路だけを除く。
        token = b"if (groundFX && kind==22 && film.z>0 && layer>0)"
        if source.count(token) != 1:
            raise ValueError("real の氷の屈折の分岐を確認してください")
        return source.replace(token, b"if (false)")
    if mode == 1:
        # p3.x が全材質で12未満の場合のみ使用。凹凸・水面・目の分岐は残す。
        token = b"if (!plain && kind >= 12) solidPBR(i, kind,"
        if source.count(token) != 1:
            raise ValueError("real の立体材質の分岐を確認してください")
        return source.replace(token, b"if (false) solidPBR(i, kind,")
    token = b"int mode = plain ? (lite == 3 ? 0 : 1) : (int)look.x, role = grass ||"
    if source.count(token) != 1 or mode not in (0, 2):
        raise ValueError("surface の描画方式を確認してください")
    return source.replace(token, token.replace(b"(int)look.x", str(mode).encode("ascii")))


def _compile_mode(source, mode):
    import ctypes as ct
    source = _mode_source(source, mode)
    blob, errors = ct.c_void_p(), ct.c_void_p()
    compiler = ct.WinDLL("d3dcompiler_47.dll")

    def method(obj, index, result):
        table = ct.cast(obj, ct.POINTER(ct.POINTER(ct.c_void_p)))[0]
        return ct.WINFUNCTYPE(result, ct.c_void_p)(table[index])(obj)

    def read(obj):
        return ct.string_at(method(obj, 3, ct.c_void_p), method(obj, 4, ct.c_size_t))

    try:
        hr = compiler.D3DCompile(source, ct.c_size_t(len(source)), b"shaders.hlsl", None, None,
                                 b"PSMain", b"ps_5_0", 4, 0, ct.byref(blob), ct.byref(errors))
        if hr < 0:
            raise RuntimeError(read(errors).decode("utf8", "replace") if errors else str(hr))
        return read(blob)
    finally:
        for obj in (blob, errors):
            if obj:
                method(obj, 2, ct.c_ulong)  # IUnknown::Release


def build_modes(root):
    """トゥーン・写実の材質別・無地のPSMain。改行別の鍵を付ける。"""
    raw = (root / SOURCES[0]).read_bytes().replace(b"\r\n", b"\n")
    compiled = {}
    for source in (raw, raw.replace(b"\n", b"\r\n")):
        for name, key, mode in _modes(source):
            code = _compile_mode(source, mode)
            data = struct.pack("<4sIQI4x", b"HLSC", 1, key, len(code)) + code
            compiled[f"{key:016x}.cso"] = _checked(data, name, key)
    _save(root / MODES, compiled)


def build(root):
    """Windowsで python -m halo.win_shaders。各改行の実ファイルからDLL自身で生成。"""
    import os
    import subprocess
    import sys
    import tempfile
    if sys.platform != "win32":
        raise RuntimeError("WindowsのDirect3D 11で実行してください")
    core = root / "bin/halo_core.dll"
    compiled = {}
    for newline in (b"\n", b"\r\n"):
        with tempfile.TemporaryDirectory() as tmp:
            home = Path(tmp)
            (home / "engine").mkdir()
            (home / "work/cache").mkdir(parents=True)
            files = {"bin/halo_core.dll": core.read_bytes()}
            for rel in SOURCES:
                raw = (root / rel).read_bytes().replace(b"\r\n", b"\n")
                files[rel] = raw.replace(b"\n", newline)
                (home / rel).write_bytes(files[rel])
            # hr_open はプロセスで1回。端末の既存キャッシュと生成物を混ぜない。
            code = """import ctypes, sys
d = ctypes.CDLL(sys.argv[1])
d.hr_open.argtypes = [ctypes.c_wchar_p]
d.hc_error.restype = ctypes.c_char_p
if not d.hr_open(sys.argv[2]):
    raise RuntimeError(d.hc_error().decode('utf8', 'replace'))
"""
            subprocess.run([sys.executable, "-I", "-c", code, str(core), str(home / SOURCES[0])],
                           env=dict(os.environ, TEMP=tmp, TMP=tmp, HALO_DEBUG_SHADER="1"), check=True)
            compiled.update(pack(files, home / "work/cache/shaders"))
    _save(root / ARCHIVE, compiled)
    build_modes(root)


def _save(target, compiled):
    import tempfile
    import zipfile
    target.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=target.parent) as tmp:
        path = Path(tmp) / target.name
        with zipfile.ZipFile(path, "w") as z:
            for name, raw in sorted(compiled.items()):
                z.writestr(zipfile.ZipInfo(Path(name).name), raw, compress_type=zipfile.ZIP_DEFLATED)
        path.replace(target)
    print(target.name, len(compiled), target.stat().st_size)


if __name__ == "__main__":
    build(Path(__file__).resolve().parents[1])
