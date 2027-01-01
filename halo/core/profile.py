# Copyright (c) 2026 Lida
"""PC環境プロファイル & 使用ツール最適選定システム。

OS・CPU・RAM・GPUベンダー・VRAM・導入済みSDK/エンコーダを高速・非破壊で計測し、
描画・動画書き出し・計算・光学・VFX・物理・AIの推奨設定をキャッシュ・適用する。

重いライブラリ（torch / cv2 / tkinter）や D3D11/OpenCL デバイス初期化は行わない。

    python -m halo.core.profile                # 現在の推奨構成を表示
    python -m halo.core.profile --tune         # 再計測して保存
    python -m halo.core.profile --priority speed --json
    python -m halo.core.profile --non-gpl --env
    python -m halo.core.profile --reset        # 保存済みキャッシュを削除
"""
import argparse
import ctypes
import ctypes.util
import hashlib
import importlib.machinery
import importlib.util
import json
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys
import time

from .calc import target as _calc_target

ROOT = Path(__file__).resolve().parents[2]
VERSION = 1
CACHE_PATH = ROOT / "work/cache/pc_profile.json"
TTL_SECONDS = 7 * 86400
TIERS = ("lite", "standard", "high", "ultra")
PRIORITIES = ("balanced", "speed", "quality")
MiB = 1024 * 1024
GiB = 1024 * MiB

_VENDOR_IDS = {0x10DE: "nvidia", 0x1002: "amd", 0x8086: "intel", 0x1414: "software"}
_NON_GPL_ENCODERS = ("h264_mf", "h264_videotoolbox", "libopenh264", "h264_nvenc", "h264_qsv", "h264_amf", "mpeg4")
_HW_BY_VENDOR = {
    "nvidia": ("h264_nvenc", "h264_mf"),
    "apple": ("h264_videotoolbox",),
    "intel": ("h264_qsv", "h264_mf"),
    "amd": ("h264_amf", "h264_mf"),
}


def _os_name(plat=None):
    p = sys.platform if plat is None else plat
    if p == "win32":
        return "windows"
    if p == "darwin":
        return "macos"
    return "linux"


def _non_gpl_env(non_gpl=None):
    if non_gpl is not None:
        return bool(non_gpl)
    return os.environ.get("HALO_VIDEO_NON_GPL", "").strip().lower() in ("1", "true", "yes")


def _ram_avail_bytes():
    """空きメモリ（バイト）。numpy 未導入環境でも落ちないよう遅延 import とフォールバックを持つ。"""
    try:
        from . import compute
        return int(compute.ram())
    except Exception:
        pass
    try:
        if sys.platform == "linux":
            meminfo = Path("/proc/meminfo")
            if meminfo.is_file():
                for line in meminfo.read_text("utf8", errors="ignore").splitlines():
                    if line.startswith("MemAvailable:"):
                        return int(line.split()[1]) * 1024
        elif sys.platform == "win32":
            class MEMORYSTATUSEX(ctypes.Structure):
                _fields_ = [
                    ("length", ctypes.c_uint32),
                    ("load", ctypes.c_uint32),
                    ("total_phys", ctypes.c_uint64),
                    ("avail_phys", ctypes.c_uint64),
                    ("total_page", ctypes.c_uint64),
                    ("avail_page", ctypes.c_uint64),
                    ("total_virt", ctypes.c_uint64),
                    ("avail_virt", ctypes.c_uint64),
                    ("avail_ext", ctypes.c_uint64),
                ]
            st = MEMORYSTATUSEX(length=ctypes.sizeof(MEMORYSTATUSEX))
            if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(st)):
                return int(st.avail_phys)
    except (OSError, ValueError, AttributeError):
        pass
    return 4 * GiB


def _ram_total_bytes():
    """物理メモリ総量（バイト）。失敗時は空きメモリで代替。"""
    try:
        if sys.platform == "win32":
            class MEMORYSTATUSEX(ctypes.Structure):
                _fields_ = [
                    ("length", ctypes.c_uint32),
                    ("load", ctypes.c_uint32),
                    ("total_phys", ctypes.c_uint64),
                    ("avail_phys", ctypes.c_uint64),
                    ("total_page", ctypes.c_uint64),
                    ("avail_page", ctypes.c_uint64),
                    ("total_virt", ctypes.c_uint64),
                    ("avail_virt", ctypes.c_uint64),
                    ("avail_ext", ctypes.c_uint64),
                ]
            st = MEMORYSTATUSEX(length=ctypes.sizeof(MEMORYSTATUSEX))
            if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(st)):
                return int(st.total_phys)
        elif sys.platform == "darwin":
            out = subprocess.run(
                ["sysctl", "-n", "hw.memsize"],
                capture_output=True, text=True, timeout=2,
            )
            if out.returncode == 0:
                val = int(out.stdout.strip())
                if val > 0:
                    return val
        else:
            meminfo = Path("/proc/meminfo")
            if meminfo.is_file():
                for line in meminfo.read_text("utf8", errors="ignore").splitlines():
                    if line.startswith("MemTotal:"):
                        return int(line.split()[1]) * 1024
    except (OSError, ValueError, subprocess.SubprocessError, AttributeError):
        pass
    return _ram_avail_bytes()


def _probe_nvidia_smi():
    """nvidia-smi があれば最上位（最大VRAM）の NVIDIA GPU 情報を返す。"""
    exe = shutil.which("nvidia-smi")
    if not exe:
        return None
    try:
        r = subprocess.run(
            [exe, "--query-gpu=name,memory.total,driver_version", "--format=csv,noheader,nounits"],
            capture_output=True, text=True, encoding="utf8", errors="replace", timeout=2.5,
        )
        if r.returncode != 0 or not r.stdout.strip():
            return None
        best = None
        for line in r.stdout.splitlines():
            parts = [p.strip() for p in line.split(",")]
            if len(parts) < 2:
                continue
            name = parts[0]
            try:
                mb = float(parts[1])
            except ValueError:
                mb = 0.0
            driver = parts[2] if len(parts) >= 3 else ""
            row = dict(
                gpu_name=name,
                gpu_vendor="nvidia",
                vram_gb=round(mb / 1024.0, 2),
                unified_memory=False,
                cuda=True,
                rtx=("rtx" in name.lower()),
                driver=driver,
            )
            if best is None or row["vram_gb"] > best["vram_gb"]:
                best = row
        return best
    except (OSError, subprocess.SubprocessError):
        return None


def _probe_windows_dxgi():
    """Windows の dxgi.dll から最上位の非ソフトウェア GPU アダプタを取得する。

    D3D11 デバイスは作成せず、COM vtable で EnumAdapters1 -> GetDesc1 だけ呼ぶ。
    """
    if sys.platform != "win32":
        return None
    try:
        class GUID(ctypes.Structure):
            _fields_ = [
                ("Data1", ctypes.c_uint32),
                ("Data2", ctypes.c_uint16),
                ("Data3", ctypes.c_uint16),
                ("Data4", ctypes.c_ubyte * 8),
            ]

        class LUID(ctypes.Structure):
            _fields_ = [("LowPart", ctypes.c_uint32), ("HighPart", ctypes.c_int32)]

        class DXGI_ADAPTER_DESC1(ctypes.Structure):
            _fields_ = [
                ("Description", ctypes.c_wchar * 128),
                ("VendorId", ctypes.c_uint32),
                ("DeviceId", ctypes.c_uint32),
                ("SubSysId", ctypes.c_uint32),
                ("Revision", ctypes.c_uint32),
                ("DedicatedVideoMemory", ctypes.c_size_t),
                ("DedicatedSystemMemory", ctypes.c_size_t),
                ("SharedSystemMemory", ctypes.c_size_t),
                ("AdapterLuid", LUID),
                ("Flags", ctypes.c_uint32),
            ]

        # IID_IDXGIFactory1: {770aae78-f26f-4dba-a829-253c83d1b387}
        iid = GUID(
            0x770AAE78, 0xF26F, 0x4DBA,
            (ctypes.c_ubyte * 8)(0xA8, 0x29, 0x25, 0x3C, 0x83, 0xD1, 0xB3, 0x87),
        )
        dxgi = ctypes.WinDLL("dxgi.dll")
        create = dxgi.CreateDXGIFactory1
        create.argtypes = [ctypes.POINTER(GUID), ctypes.POINTER(ctypes.c_void_p)]
        create.restype = ctypes.c_int32
        factory = ctypes.c_void_p()
        if create(ctypes.byref(iid), ctypes.byref(factory)) != 0 or not factory.value:
            return None

        release_type = ctypes.WINFUNCTYPE(ctypes.c_uint32, ctypes.c_void_p)
        enum_type = ctypes.WINFUNCTYPE(ctypes.c_int32, ctypes.c_void_p, ctypes.c_uint32, ctypes.POINTER(ctypes.c_void_p))
        desc_type = ctypes.WINFUNCTYPE(ctypes.c_int32, ctypes.c_void_p, ctypes.POINTER(DXGI_ADAPTER_DESC1))

        def vfunc(obj, index, proto):
            vtable = ctypes.cast(obj, ctypes.POINTER(ctypes.POINTER(ctypes.c_void_p))).contents
            return proto(vtable[index])

        best = None
        try:
            enum_adapters1 = vfunc(factory, 12, enum_type)
            for idx in range(16):
                adapter = ctypes.c_void_p()
                hr = enum_adapters1(factory, idx, ctypes.byref(adapter))
                if hr != 0 or not adapter.value:
                    break
                try:
                    desc = DXGI_ADAPTER_DESC1()
                    if vfunc(adapter, 10, desc_type)(adapter, ctypes.byref(desc)) != 0:
                        continue
                    # DXGI_ADAPTER_FLAG_SOFTWARE = 2
                    if desc.Flags & 2:
                        continue
                    vendor = _VENDOR_IDS.get(desc.VendorId, "unknown")
                    if vendor == "software":
                        continue
                    name = desc.Description.strip()
                    vram_bytes = int(desc.DedicatedVideoMemory)
                    unified = (vendor == "intel" and vram_bytes < 512 * MiB)
                    vram_gb = round(vram_bytes / GiB, 2)
                    if unified:
                        vram_gb = round(min(int(desc.SharedSystemMemory), 4 * GiB) / GiB, 2)
                    row = dict(
                        gpu_name=name or "Unknown GPU",
                        gpu_vendor=vendor,
                        vram_gb=vram_gb,
                        unified_memory=unified,
                        cuda=False,
                        rtx=(vendor == "nvidia" and "rtx" in name.lower()),
                        driver="",
                    )
                    if best is None or row["vram_gb"] > best["vram_gb"]:
                        best = row
                finally:
                    vfunc(adapter, 2, release_type)(adapter)
        finally:
            vfunc(factory, 2, release_type)(factory)
        return best
    except (OSError, AttributeError, ValueError):
        return None


def _probe_linux_drm():
    """Linux の /sys/class/drm から GPU ベンダーと VRAM 容量を軽量に取得する。"""
    drm = Path("/sys/class/drm")
    if not drm.is_dir():
        return None
    best = None
    for card in sorted(drm.glob("card[0-9]*")):
        dev = card / "device"
        vendor_file = dev / "vendor"
        if not vendor_file.is_file():
            continue
        try:
            vid = int(vendor_file.read_text("utf8").strip(), 16)
        except (OSError, ValueError):
            continue
        vendor = _VENDOR_IDS.get(vid, "unknown")
        vram_gb = 0.0
        vram_file = dev / "mem_info_vram_total"
        if vram_file.is_file():
            try:
                vram_gb = round(int(vram_file.read_text("utf8").strip()) / GiB, 2)
            except (OSError, ValueError):
                pass
        row = dict(
            gpu_name=f"{vendor.upper()} GPU ({card.name})" if vendor != "unknown" else f"DRM GPU ({card.name})",
            gpu_vendor=vendor,
            vram_gb=vram_gb,
            unified_memory=(vendor == "intel" and vram_gb == 0.0),
            cuda=False,
            rtx=False,
            driver="",
        )
        if best is None or row["vram_gb"] > best["vram_gb"]:
            best = row
    return best


def probe_hardware():
    """OS・CPU・RAM・GPU・VRAM を高速かつ非破壊で検出する。"""
    os_kind = _os_name()
    wsl = (os_kind == "linux" and "microsoft" in platform.release().lower())
    machine = platform.machine()
    cpu_cores = max(1, os.cpu_count() or 1)
    ram_avail_bytes = _ram_avail_bytes()
    ram_total_bytes = max(ram_avail_bytes, _ram_total_bytes())
    ram_total_gb = round(ram_total_bytes / GiB, 2)
    ram_avail_gb = round(ram_avail_bytes / GiB, 2)

    gpu = _probe_nvidia_smi()
    if gpu is None:
        if os_kind == "windows":
            gpu = _probe_windows_dxgi()
        elif os_kind == "macos" and machine.lower() in ("arm64", "aarch64"):
            gpu = dict(
                gpu_name="Apple Silicon GPU",
                gpu_vendor="apple",
                vram_gb=round(ram_total_gb * 0.6, 2),
                unified_memory=True,
                cuda=False,
                rtx=False,
                driver="",
            )
        elif os_kind == "linux":
            gpu = _probe_linux_drm()

    if gpu is None:
        gpu = dict(
            gpu_name="CPU / Unknown GPU",
            gpu_vendor="unknown",
            vram_gb=0.0,
            unified_memory=False,
            cuda=False,
            rtx=False,
            driver="",
        )

    return dict(
        os=os_kind,
        wsl=wsl,
        machine=machine,
        cpu_cores=cpu_cores,
        ram_total_gb=ram_total_gb,
        ram_avail_gb=ram_avail_gb,
        **gpu,
    )


def _has_dll_in(folder):
    p = ROOT / folder
    return p.is_dir() and any(x.is_file() and x.suffix.lower() in (".dll", ".so", ".dylib") for x in p.iterdir())


def _has_opencl_lib():
    try:
        if sys.platform == "win32":
            sys32 = Path(os.environ.get("SystemRoot", r"C:\Windows")) / "System32" / "OpenCL.dll"
            return sys32.is_file()
        if sys.platform == "darwin":
            return Path("/System/Library/Frameworks/OpenCL.framework/OpenCL").exists()
        return ctypes.util.find_library("OpenCL") is not None
    except OSError:
        return False


def _has_sdl3():
    """SDL3 ライブラリをロードせずに検出する。"""
    try:
        from .. import window
        lib = window.library()
        if not lib:
            return False
        if os.environ.get("HALO_SDL"):
            return Path(lib).is_file()
        return True
    except Exception:
        return False


def _has_lighting_exr():
    """work/lighting/python 配下の OpenEXR / PyOpenColorIO をロードせずに検出する。"""
    site = ROOT / "work/lighting/python"
    if not site.is_dir():
        return False
    paths = [str(site)]
    return (
        importlib.machinery.PathFinder.find_spec("OpenEXR", paths) is not None
        and importlib.machinery.PathFinder.find_spec("PyOpenColorIO", paths) is not None
    )


def _has_cad_ocp():
    """現在の Python ABI 向け OCP (OpenCASCADE) をファイル有無のみで検出する。"""
    target = f"{sys.platform}-{platform.machine().lower()}-cp{sys.version_info.major}{sys.version_info.minor}"
    return (ROOT / "work/NS02" / target / "OCP/__init__.py").is_file()


def _has_geo_ipc():
    """ipctk（布のコマ間交差検査）を外部ロードなしで検出する。"""
    try:
        from .. import geo
        return bool(geo.installed_files().get("ipctk", False))
    except Exception:
        return False


def _ai_models_ready():
    """halo.ai.store の登録済みAIモデル準備状態を辞書で返す（重いロードなし）。"""
    try:
        from ..ai import store
        return {r["id"]: bool(r["ready"]) for r in store.rows()}
    except Exception:
        return {}


def _has_rapier():
    try:
        from ..integration.runtime import bridge
        path = bridge()
        return path is not None and Path(path).is_file()
    except Exception:
        return False


def probe_capabilities():
    """導入済みの描画ライブラリ・SDK・動画エンコーダ・任意AIモデルを軽量に検出する。"""
    os_kind = _os_name()
    x64 = platform.machine().lower() in ("amd64", "x86_64")
    d3d11 = (os_kind == "windows" and x64 and (ROOT / "bin/halo_core.dll").is_file())
    tgt = _calc_target()
    gpu_files = {"linux-amd64": "libhalo_gpu.so", "win32-amd64": "halo_gpu.dll", "darwin-arm64": "libhalo_gpu.dylib"}
    sdl3 = _has_sdl3()
    vulkan = None
    if os_kind == "macos":
        from . import gpu
        try:
            vulkan = bool(gpu.vulkan())
        except (gpu.Absent, OSError):
            vulkan = False
    sdl_gpu = (
        sdl3 and vulkan is not False
        and tgt in gpu_files
        and (ROOT / "bin/gpu" / tgt / gpu_files[tgt]).is_file()
        and (ROOT / "bin/gpu/shaders.bin").is_file()
    )
    ffmpeg_ok = ffprobe_ok = False
    encoders = []
    try:
        from ..film import video
        exe = video.ffmpeg()
        ffmpeg_ok = True
        encoders = sorted(video._available_encoders(exe))
        ffprobe_ok = bool(shutil.which(str(video.ffprobe())))
    except Exception:
        pass
    return dict(
        d3d11=d3d11,
        sdl_gpu=sdl_gpu,
        sdl3=sdl3,
        vulkan=vulkan,
        dlss=_has_dll_in("work/sdk/ngx"),
        fsr3=_has_dll_in("work/sdk/ffx"),
        dxr=(os_kind == "windows" and (ROOT / "work/lighting/trace/halo_trace.dll").is_file()),
        oidn=(os_kind == "windows" and (ROOT / "work/lighting/oidn-2.5.1.x64.windows/bin/OpenImageDenoise.dll").is_file()),
        lighting_exr=_has_lighting_exr(),
        geo_ipc=_has_geo_ipc(),
        cad_ocp=_has_cad_ocp(),
        rapier=_has_rapier(),
        ffmpeg=ffmpeg_ok,
        ffprobe=ffprobe_ok,
        video_encoders=encoders,
        torch=(importlib.util.find_spec("torch") is not None),
        onnxruntime=(importlib.util.find_spec("onnxruntime") is not None),
        ai_models_ready=_ai_models_ready(),
        opencl_lib=_has_opencl_lib(),
    )


def classify_tier(hw):
    """ハードウェア情報から性能ティア（lite/standard/high/ultra）を分類する。"""
    vram = float(hw.get("vram_gb", 0.0))
    ram = float(hw.get("ram_total_gb", 0.0))
    cores = int(hw.get("cpu_cores", 1))
    unified = bool(hw.get("unified_memory", False))
    if (vram >= 12 and ram >= 24 and cores >= 8) or (unified and ram >= 32 and cores >= 8):
        return "ultra"
    if (vram >= 8 and ram >= 16) or (unified and ram >= 16):
        return "high"
    if (vram >= 4 and ram >= 12) or (ram >= 16 and cores >= 6):
        return "standard"
    return "lite"


def recommended_video_encoder(available, *, gpu_vendor="unknown", os_name=None, non_gpl=False, priority="balanced"):
    """利用可能なエンコーダ集合から環境・方針・非GPL指定に応じた最適エンコーダを返す。"""
    if priority not in PRIORITIES:
        raise ValueError(f"未対応の優先方針です: {priority}（対応: {', '.join(PRIORITIES)}）")
    avail = set(available or ())
    if not avail:
        return None
    os_kind = _os_name() if os_name is None else os_name
    hw_order = list(_HW_BY_VENDOR.get(gpu_vendor, ()))
    if os_kind == "macos" and "h264_videotoolbox" not in hw_order:
        hw_order.insert(0, "h264_videotoolbox")
    elif os_kind == "windows" and "h264_mf" not in hw_order:
        hw_order.append("h264_mf")

    if non_gpl:
        order = hw_order + [e for e in _NON_GPL_ENCODERS if e not in hw_order]
    elif priority == "quality":
        order = ["libx264"] + hw_order + [e for e in _NON_GPL_ENCODERS if e not in hw_order]
    elif priority == "speed":
        order = hw_order + ["libx264"] + [e for e in _NON_GPL_ENCODERS if e not in hw_order]
    else:
        # balanced: NVIDIA/Apple はHWエンコーダ優先、それ以外は品質と互換のバランスで libx264 優先
        fast_hw = [e for e in hw_order if e in ("h264_nvenc", "h264_videotoolbox")]
        rest_hw = [e for e in hw_order if e not in fast_hw]
        order = fast_hw + ["libx264"] + rest_hw + [e for e in _NON_GPL_ENCODERS if e not in hw_order]

    for enc in order:
        if enc in avail:
            if non_gpl and enc == "libx264":
                continue
            return enc
    return None


def install_guide(hw, caps, tools=None):
    """外部ツール・任意AIモデル（14件）の導入状態とAIエージェント向け固定スキーマ案内を返す。"""
    os_kind = hw.get("os", _os_name())
    ram_total = float(hw.get("ram_total_gb", 0.0))
    cuda = bool(hw.get("cuda", False)) and os_kind != "macos"
    rtx = bool(hw.get("rtx", False))
    ai_ready = caps.get("ai_models_ready") or {}

    ffmpeg_how = {
        "windows": "ffmpeg を導入して PATH に通すか、環境変数 HALO_FFMPEG に実行ファイルの場所を指定",
        "macos": "brew install ffmpeg",
        "linux": "sudo apt install ffmpeg",
    }.get(os_kind, "ffmpeg を導入して PATH に通す")
    sdl_how = {
        "windows": "python engine/setup_sdl.py",
        "macos": "brew install sdl3 molten-vk （HALO_SDL・HALO_VULKAN・SDL_VULKAN_LIBRARY の指定先も確認）",
        "linux": "libsdl3 を導入するか、環境変数 HALO_SDL にライブラリの場所を指定",
    }.get(os_kind, "SDL3 を導入")
    geo_how = (
        "python3 engine/setup_linux.py（Python 3.12・x64）"
        if os_kind == "linux"
        else "python engine/setup_geo.py"
    )

    def _entry(tid, name, category, status, needed_for, why, how, instead, license_note, env_vars=()):
        return dict(
            id=tid,
            name=name,
            category=category,
            status=status,
            required=False,
            needed_for=needed_for,
            why=why,
            how=how,
            instead=instead,
            license_note=license_note,
            env_vars=list(env_vars),
        )

    mb_status = "ready" if ai_ready.get("motionbricks") else ("recommended" if ram_total >= 8 else "optional")
    kimodo_status = (
        "ready"
        if ai_ready.get("kimodo")
        else ("recommended" if (cuda and ram_total >= 24) else ("optional" if ram_total >= 16 else "unsupported"))
    )
    af_status = "ready" if ai_ready.get("animeface") else ("recommended" if caps.get("torch") else "optional")
    sdl_ready = caps.get("sdl3") and (os_kind != "macos" or caps.get("vulkan") is not False)
    sdl_status = "ready" if sdl_ready else ("recommended" if os_kind != "windows" else "optional")
    oidn_status = (
        "ready" if caps.get("oidn") else ("recommended" if (os_kind == "windows" and ram_total >= 8) else "unsupported")
    )
    dlss_status = "ready" if caps.get("dlss") else ("optional" if (os_kind == "windows" and rtx) else "unsupported")
    fsr3_status = "ready" if caps.get("fsr3") else ("optional" if os_kind == "windows" else "unsupported")
    dxr_status = "ready" if caps.get("dxr") else ("optional" if (os_kind == "windows" and rtx) else "unsupported")

    return [
        _entry(
            "ffmpeg", "FFmpeg / ffprobe", "video",
            "ready" if caps.get("ffmpeg") and caps.get("ffprobe", True) else "recommended",
            "MP4 動画の直接書き出し・音声付き試写・再検証",
            "未導入だと連番PNG+WAV出力になり、動画確認やSNS共有用のMP4生成を手作業で行う必要がある",
            ffmpeg_how + " （ffprobe は PATH または HALO_FFPROBE で指定）",
            "連番PNGとWAVは ffmpeg なしで書き出し可能",
            "GPL/LGPLビルド混在に注意（配布物には非同梱・ユーザー環境から利用。非GPLエンコーダは HALO_VIDEO_NON_GPL=1）",
            ("HALO_FFMPEG", "HALO_FFPROBE", "HALO_VIDEO_ENCODER", "HALO_VIDEO_NON_GPL"),
        ),
        _entry(
            "motionbricks", "MotionBricks SOMA（NVIDIA）", "ai_motion",
            mb_status,
            "動きと動きの間を自動補間して自然につなぐ（python -m halo join）",
            "約758MB・CPU約50ms/回でGPU不要のため軽量にモーション遷移を生成できる（onnxruntimeが必要）",
            "python -m halo models get motionbricks（利用条件確認後に --accept）、既存環境は link motionbricks <フォルダ>",
            "手動キーフレーム・既存モーションのブレンドで代替可能",
            "NVIDIA Open Model Agreement（商用利用可の記載あり・導入前に本文確認。配布物には非同梱）",
            ("HALO_MODELS",),
        ),
        _entry(
            "kimodo", "Kimodo SOMA v1.2（NVIDIA）", "ai_motion",
            kimodo_status,
            "英語プロンプトから新規3Dモーションを生成（python -m halo act）",
            "重み約17.5GB＋専用.venv約4.9GB・メモリ約16GB使用。NVIDIA GPU推奨（VRAM約1.2GB、CPU時は5秒動作に約5分）",
            "python -m halo models get kimodo（HF認証・Meta Llama 3同意後に --accept）、既存環境は link kimodo <フォルダ>",
            "MotionBricks・収録済みモーション・Motion Studio直接編集で代替可能",
            "NVIDIA Open Model License ＋ Meta Llama 3 Community License ＋ MIT ＋ Apache-2.0（gated・導入前に本文確認）",
            ("HALO_MODELS", "HF_TOKEN"),
        ),
        _entry(
            "animeface", "AnimeFace 28点検出（hysts/anime-face-detector）", "ai_face",
            af_status,
            "設定画から目・口・あごの28点ランドマークを読み取る（halo face / likeness / fit）",
            "約39MBと軽量でGPU不要（torchが必要）。イラスト顔合わせの精度と手間を削減する",
            "python -m halo models get animeface（利用条件確認後に --accept）、既存環境は link animeface <フォルダ>",
            "手動での目印調整・既定の比率配置で代替可能",
            "MIT License（商用利用可・配布物には非同梱）",
            ("HALO_MODELS",),
        ),
        _entry(
            "sdl3", "SDL3 + MoltenVK" if os_kind == "macos" else "SDL3 ウィンドウ・入力ライブラリ", "window",
            sdl_status,
            "macOS/Linux の窓表示・入力、Windows の SDL_GPU 照合モード",
            "macOS/Linux ではリアルタイム表示・プレイに必要。Windows は標準Direct3D窓があるため任意",
            sdl_how,
            "Windows では標準 Direct3D 窓が利用可能（描画なし計算・静止画確認は不要）",
            "zlib License（各OSで個別導入またはビルド）",
            ("HALO_SDL", "HALO_RENDER", "HALO_VULKAN", "SDL_VULKAN_LIBRARY") if os_kind == "macos" else ("HALO_SDL", "HALO_RENDER"),
        ),
        _entry(
            "oidn", "Intel OpenImageDenoise (OIDN)", "lighting",
            oidn_status,
            "Windows パストレーシング・高品質静止画のノイズ除去",
            "少ないサンプル数で滑らかな照明結果を得られるため描画時間を短縮できる",
            "python engine/setup_oidn.py",
            "デノイズなし（サンプル数を増やして対応）",
            "Apache-2.0（配布物には非同梱・setup_oidn.py で取得）",
        ),
        _entry(
            "lighting_exr", "OpenEXR / PyOpenColorIO", "lighting",
            "ready" if caps.get("lighting_exr") else "optional",
            "線形 HDR（EXR）出力・ACES 2.0 表示変換・.cube LUT 適用",
            "後工程での露出・カラーグレーディングや高品質コンポジットを行う場合に有用",
            "python engine/setup_lighting.py",
            "通常の sRGB PNG / MP4 書き出しで代替可能",
            "BSD-3-Clause（各ライブラリライセンスに従い個別導入）",
        ),
        _entry(
            "geo_ipc", "ipctk / libigl / manifold3d（制作ジオメトリ群）", "geometry",
            "ready" if caps.get("geo_ipc") else "optional",
            "布のコマ間交差・通り抜け検査（physics/sweep）・高度メッシュ処理",
            "静止フレームでは見えない高速動作中の布の貫通を正確に検知できる",
            geo_how,
            "静止した各コマごとの交差チェックは標準機能で動作",
            "MPL-2.0 / MIT 等（任意導入・配布物には非同梱）",
        ),
        _entry(
            "cad_ocp", "OpenCASCADE / OCP（CAD制作環境）", "cad",
            "ready" if caps.get("cad_ocp") else "optional",
            "CAD STUDIO での精密 NURBS / ソリッド演算・STEP入出力",
            "武器・小物・建築パーツの精密ブーリアンやフィレットを使う制作工程で必要",
            "python engine/setup_cad.py",
            "ポリゴンベースの MODEL KIT や既存 GLB 取り込みは不要で動作",
            "LGPL-2.1-only（任意導入・配布物には非同梱）",
        ),
        _entry(
            "dlss_ngx", "NVIDIA DLSS / NGX SDK", "render",
            dlss_status,
            "Windows RTX GPU での超解像アップスケール描画",
            "高解像度出力時の GPU 負荷とレンダリング時間を抑えられる",
            "NVIDIA NGX SDK を取得し work/sdk/ngx へ DLL を配置",
            "等倍描画または FSR 1（標準内蔵）へ自動フォールバック",
            "NVIDIA Proprietary（再配布不可・個別取得が必要）",
        ),
        _entry(
            "fsr3_ffx", "AMD FidelityFX FSR 3 SDK", "render",
            fsr3_status,
            "Windows での時間的アップスケール・速度優先描画",
            "RTX 以外の GPU でも高解像度プレビュー・出力を高速化できる",
            "AMD FidelityFX SDK を取得し work/sdk/ffx へ DLL を配置",
            "等倍描画または FSR 1（標準内蔵）へ自動フォールバック",
            "MIT License（任意配置・配布物には非同梱）",
        ),
        _entry(
            "dxr_trace", "DirectX Raytracing (DXR) 追跡DLL", "lighting",
            dxr_status,
            "Windows RTX GPU でのハードウェア光線追跡",
            "影・間接光・反射の光線照会を GPU で高速化できる",
            "engine\\build_trace.cmd（Windows Visual Studio C++ Build Tools が必要）",
            "CPU 光線追跡へ自動フォールバック",
            "エンジン内蔵ソースからローカルビルド",
        ),
        _entry(
            "rapier", "Rapier 剛体物理ブリッジ", "physics",
            "ready" if caps.get("rapier") else "optional",
            "破壊片・箱形剛体の高速並列シミュレーション",
            "多数の破片・接触計算があるシーンで剛体処理が安定・高速になる",
            "python engine/build_rapier.py（Rust ツールチェーンが必要）",
            "標準内蔵の Halo 剛体計算へ自動フォールバック",
            "Apache-2.0（ローカルビルド）",
        ),
        _entry(
            "local_llm", "ローカルLLMサーバー（OpenAI互換・任意）", "ai_dialogue",
            "optional",
            "halo 内蔵の対話計画（dialogue_model）および画像試写評価（critique）のみで使用",
            "通常のモデリング・描画・動画・ゲーム・GUIや、外部AIエージェントから halo CLI を直接操作する場合は不要",
            "llama.cpp 等をループバック（既定 http://127.0.0.1:18080）で手動起動。エンジンは同梱・自動起動しません",
            "外部AIエージェントが CLI を直接操作すれば完全不要（追加インストール・起動なし）",
            "使用するモデルとサーバーのライセンスに従う（非同梱・外部API自動送信なし・ループバック限定）",
            ("HALO_LLM_URL", "HALO_DIALOGUE_MODEL", "HALO_CRITIQUE_MODEL", "HALO_DIALOGUE_TIMEOUT", "LLAMA_ARG_THREADS", "LLAMA_ARG_THREADS_BATCH"),
        ),
    ]


def recommend(hw, caps, *, priority="balanced", non_gpl=False):
    """ハードウェアと導入状況から全ツール共通の推奨構成と理由を生成する。"""
    if priority not in PRIORITIES:
        raise ValueError(f"未対応の優先方針です: {priority}（対応: {', '.join(PRIORITIES)}）")
    tier = classify_tier(hw)
    os_kind = hw.get("os", _os_name())
    vram = float(hw.get("vram_gb", 0.0))
    ram_total = float(hw.get("ram_total_gb", 0.0))
    ram_avail = float(hw.get("ram_avail_gb", ram_total))
    cores = max(1, int(hw.get("cpu_cores", 1)))
    unified = bool(hw.get("unified_memory", False))
    cuda = bool(hw.get("cuda", False)) and os_kind != "macos"
    rtx = bool(hw.get("rtx", False))
    reasons = {}

    # 描画バックエンド & アップスケール
    if caps.get("d3d11"):
        backend = "d3d11"
    elif caps.get("sdl_gpu") and caps.get("sdl3") and caps.get("vulkan") is not False:
        backend = "sdl_gpu"
    else:
        backend = "cpu_still"

    if priority == "quality" and tier == "ultra":
        upscale, scale, ssaa = "native", 100, 2
        reasons["render"] = "高スペック＋品質優先のため等倍＋2xSSAAを選択"
    elif backend == "d3d11" and caps.get("dlss") and rtx:
        upscale = "dlss"
        scale = 67 if priority == "speed" else 75
        ssaa = 1
        reasons["render"] = f"RTX GPU と NGX SDK を検出したため DLSS（{scale}%）を選択"
    elif backend == "d3d11" and caps.get("fsr3") and (tier in ("lite", "standard") or priority == "speed"):
        upscale, scale, ssaa = "fsr3", 75, 1
        reasons["render"] = "FFX SDK 検出・速度確保のため FSR 3（75%）を選択"
    elif backend in ("d3d11", "sdl_gpu") and (tier in ("lite", "standard") or priority == "speed"):
        upscale = "fsr1"
        scale = 67 if tier == "lite" else 75
        ssaa = 1
        reasons["render"] = f"ティア {tier} / {priority} の負荷軽減として FSR 1（{scale}%）を選択"
    else:
        upscale = "native"
        scale = 100
        ssaa = 2 if tier in ("ultra", "high") else 1
        reasons["render"] = f"描画 {backend} を等倍で実行（SSAA {ssaa}x）"

    preview_map = {"ultra": [640, 360], "high": [640, 360], "standard": [480, 270], "lite": [384, 216]}
    export_map = {"ultra": [1920, 1080], "high": [1280, 720], "standard": [960, 540], "lite": [640, 360]}
    preview_size = list(preview_map[tier])
    export_size = list(export_map[tier])
    if priority == "speed" and tier != "lite":
        prev_tier = TIERS[max(0, TIERS.index(tier) - 1)]
        export_size = list(export_map[prev_tier])

    # 動画エンコーダ
    enc = None
    if caps.get("ffmpeg") and caps.get("ffprobe", True):
        enc = recommended_video_encoder(
            caps.get("video_encoders", ()),
            gpu_vendor=hw.get("gpu_vendor", "unknown"),
            os_name=os_kind,
            non_gpl=non_gpl,
            priority=priority,
        )
    if enc:
        video_mode = "mp4"
        crf = 16 if priority == "quality" else (20 if priority == "speed" else 18)
        preset = "medium" if priority == "quality" else ("veryfast" if priority == "speed" else "fast")
        reasons["video"] = f"利用可能なエンコーダから {enc} を選択（{'非GPL' if non_gpl else priority}）"
    else:
        video_mode = "png_wav"
        crf, preset = 18, "fast"
        reasons["video"] = "対応 ffmpeg エンコーダまたは ffprobe が見つからないため連番PNG+WAVを推奨"

    # 計算デバイス・並列数
    compute_dev = "opencl_auto" if (caps.get("opencl_lib") and vram >= 2 and ram_total >= 8) else "cpu"
    workers = max(1, min(cores - 1 if cores > 2 else 1, max(1, int(ram_total // 2))))
    reasons["compute"] = (
        f"OpenCL 候補あり（実測ベンチマークで採用判定）/ 並列 {workers}"
        if compute_dev == "opencl_auto"
        else f"CPU 並列 {workers} を使用"
    )

    # 光学（DXR / OIDN）
    ray_backend = "dxr" if (os_kind == "windows" and caps.get("dxr") and rtx) else "cpu"
    denoise = "oidn" if (os_kind == "windows" and caps.get("oidn") and ram_total >= 8) else "off"
    reasons["lighting"] = f"光線照会 {ray_backend.upper()} / デノイズ {denoise.upper()}"

    # VFX
    fluid_backend = "cuda" if (cuda and vram >= 6) else "cpu"
    particle_backend = "cuda" if (cuda and vram >= 4) else "cpu"
    cache_mb = min(1024, max(128, int(ram_avail * 64)))
    reasons["vfx"] = (
        f"流体 {fluid_backend.upper()} / 粒子 {particle_backend.upper()} / キャッシュ上限 {cache_mb} MiB"
        + ("（macOSはCPU固定）" if os_kind == "macos" else "")
    )

    # 物理
    rigid_backend = "rapier" if caps.get("rapier") else "halo"
    reasons["physics"] = f"剛体計算バックエンド {rigid_backend}"

    # 4層シミュレーション既定モード（PCティア・優先方針連動）
    if tier in ("ultra", "high"):
        default_film_mode = "hybrid" if priority == "speed" else "live"
        default_game_mode = "hybrid"
        max_sim_mode = "live"
    elif tier == "standard":
        default_film_mode = "hybrid"
        default_game_mode = "bake" if priority == "speed" else "hybrid"
        max_sim_mode = "hybrid"
    else:
        default_film_mode = "bake"
        default_game_mode = "bake"
        max_sim_mode = "bake"
    reasons["sim"] = f"映像既定 {default_film_mode} / ゲーム既定 {default_game_mode}（上限 {max_sim_mode}）"

    # AI（Kimodo / LocalLLM）
    motion_device = "cuda:0" if (cuda and vram >= 6) else "cpu"
    if vram >= 16 or (unified and ram_total >= 32):
        llm_tier, llm_model = "27b", "qwen3.8-27b-local"
    elif vram >= 10 or ram_total >= 24:
        llm_tier, llm_model = "14b", "qwen3-14b-local"
    elif vram >= 6 or ram_total >= 16:
        llm_tier, llm_model = "7b", "qwen3-7b-local"
    else:
        llm_tier, llm_model = "external_or_rule", None
    llm_threads = max(2, min(8, cores // 2))
    llm_batch_threads = max(4, min(12, cores))
    llm_timeout = 180 if tier in ("ultra", "high") else (240 if tier == "standard" else 360)
    reasons["ai"] = f"動作生成 {motion_device} / 対話LLM推奨 {llm_tier}（threads {llm_threads}/{llm_batch_threads}）"

    tools = dict(
        render=dict(
            backend=backend,
            upscale=upscale,
            scale=scale,
            ssaa=ssaa,
            preview_size=preview_size,
            export_size=export_size,
        ),
        video=dict(
            mode=video_mode,
            encoder=enc,
            crf=crf,
            preset=preset,
            non_gpl=bool(non_gpl),
        ),
        compute=dict(device=compute_dev, workers=workers),
        lighting=dict(ray_backend=ray_backend, denoise=denoise),
        vfx=dict(fluid_backend=fluid_backend, particle_backend=particle_backend, cache_mb=cache_mb),
        physics=dict(rigid_backend=rigid_backend),
        sim=dict(
            default_film_mode=default_film_mode,
            default_game_mode=default_game_mode,
            max_sim_mode=max_sim_mode,
        ),
        ai=dict(
            motion_device=motion_device,
            llm_tier=llm_tier,
            llm_model=llm_model,
            llm_threads=llm_threads,
            llm_batch_threads=llm_batch_threads,
            llm_timeout=llm_timeout,
        ),
    )

    guide = install_guide(hw, caps, tools)
    recommended_installs = [item["id"] for item in guide if item["status"] == "recommended"]

    return dict(
        version=VERSION,
        created_at=time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        created_ts=time.time(),
        fingerprint=_fingerprint(hw, caps, priority, non_gpl),
        priority=priority,
        non_gpl=bool(non_gpl),
        tier=tier,
        cached=False,
        hardware=hw,
        capabilities=caps,
        tools=tools,
        reasons=reasons,
        install_guide=guide,
        recommended_installs=recommended_installs,
    )


def _fingerprint(hw, caps, priority, non_gpl):
    stable_hw = {k: v for k, v in hw.items() if k != "ram_avail_gb"}
    payload = dict(version=VERSION, hw=stable_hw, caps=caps, priority=priority, non_gpl=bool(non_gpl))
    raw = json.dumps(payload, sort_keys=True, ensure_ascii=False).encode("utf8")
    return hashlib.sha256(raw).hexdigest()[:24]


def _read_cache(path):
    try:
        data = json.loads(path.read_text("utf8"))
        if isinstance(data, dict) and data.get("version") == VERSION and "tools" in data and "hardware" in data:
            return data
    except (OSError, ValueError):
        pass
    return None


def _write_cache(path, data):
    tmp = path.with_name(f"{path.name}.{os.getpid()}.tmp")
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2), "utf8", newline="\n")
        tmp.replace(path)
        return True
    except OSError:
        try:
            tmp.unlink(missing_ok=True)
        except OSError:
            pass
        return False


def simulation_profile():
    """物理に使う項目だけ検出。保存値からは同じPCで選んだ優先方針だけを継承する。"""
    hw = probe_hardware()
    saved = _read_cache(CACHE_PATH)
    priority = "balanced"
    if isinstance(saved, dict) and isinstance(saved.get("hardware"), dict):
        stable = ("os", "cpu_cores", "ram_total_gb", "gpu_vendor", "vram_gb")
        if (saved.get("version") == VERSION and saved.get("priority") in PRIORITIES
                and all(hw.get(k) == saved["hardware"].get(k) for k in stable)):
            priority = saved["priority"]
    return recommend(hw, {"rapier": _has_rapier()}, priority=priority)


def load(*, refresh=False, save=True, priority="balanced", non_gpl=None, cache_path=None):
    """プロファイルを取得する。指紋一致・期限内ならキャッシュを再利用する。"""
    if priority not in PRIORITIES:
        raise ValueError(f"未対応の優先方針です: {priority}（対応: {', '.join(PRIORITIES)}）")
    only_non_gpl = _non_gpl_env(non_gpl)
    path = CACHE_PATH if cache_path is None else Path(cache_path)
    hw = probe_hardware()
    caps = probe_capabilities()
    fp = _fingerprint(hw, caps, priority, only_non_gpl)
    if not refresh:
        cached = _read_cache(path)
        if (
            cached is not None
            and cached.get("fingerprint") == fp
            and (time.time() - float(cached.get("created_ts", 0.0))) < TTL_SECONDS
        ):
            cached["cached"] = True
            return cached
    prof = recommend(hw, caps, priority=priority, non_gpl=only_non_gpl)
    if save:
        _write_cache(path, prof)
    return prof


def reset(cache_path=None):
    """保存済み PC プロファイルキャッシュを削除する。"""
    path = CACHE_PATH if cache_path is None else Path(cache_path)
    try:
        path.unlink()
        return True
    except FileNotFoundError:
        return False


def env_overrides(prof):
    """プロファイルから非破壊適用向けの環境変数辞書を返す。"""
    tools = prof.get("tools", {})
    video = tools.get("video", {})
    compute_cfg = tools.get("compute", {})
    ai = tools.get("ai", {})
    env = {
        "HALO_COMPUTE": "cpu" if compute_cfg.get("device") == "cpu" else "auto",
        "HALO_DIALOGUE_TIMEOUT": str(ai.get("llm_timeout", 240)),
        "LLAMA_ARG_THREADS": str(ai.get("llm_threads", 4)),
        "LLAMA_ARG_THREADS_BATCH": str(ai.get("llm_batch_threads", 8)),
    }
    if video.get("mode") == "mp4" and video.get("encoder"):
        env["HALO_VIDEO_ENCODER"] = str(video["encoder"])
    if ai.get("llm_model"):
        env["HALO_DIALOGUE_MODEL"] = str(ai["llm_model"])
    return env


def apply_env(prof=None, *, overwrite=False):
    """推奨環境変数を os.environ へ適用する。既定は既存設定を上書きしない。"""
    if prof is None:
        prof = load(save=False)
    applied = {}
    for key, val in env_overrides(prof).items():
        if overwrite or key not in os.environ or not os.environ[key].strip():
            os.environ[key] = val
            applied[key] = val
    return applied


def summary_line(prof):
    """GUI ヘッダー・ステータスバー用の1行要約。"""
    hw = prof.get("hardware", {})
    tools = prof.get("tools", {})
    tier = str(prof.get("tier", "lite")).upper()
    gpu = hw.get("gpu_name") or "CPU"
    vram = hw.get("vram_gb", 0.0)
    vram_txt = f"{vram:.0f}GB" if vram >= 1 else ("RAM共有" if hw.get("unified_memory") else "VRAM不明")
    rb = tools.get("render", {}).get("backend", "cpu").upper()
    enc = tools.get("video", {}).get("encoder") or tools.get("video", {}).get("mode", "png")
    vfx_b = tools.get("vfx", {}).get("fluid_backend", "cpu").upper()
    ai_t = str(tools.get("ai", {}).get("llm_tier", "rule")).upper()
    return f"{tier} │ {gpu} ({vram_txt}) │ {rb} / {enc} / VFX:{vfx_b} / AI:{ai_t}"


def format_report(prof):
    """人が読む日本語の最適化レポートを返す。"""
    hw = prof["hardware"]
    t = prof["tools"]
    r = prof.get("reasons", {})
    lines = [
        f"=== LidaHaloEngine PC環境プロファイル（{prof['tier'].upper()} / {prof['priority']}）===",
        f"OS / CPU / RAM : {hw['os']}{' (WSL)' if hw.get('wsl') else ''} / {hw['machine']} / {hw['cpu_cores']}コア / {hw['ram_total_gb']}GB（空き {hw['ram_avail_gb']}GB）",
        f"GPU / VRAM     : {hw['gpu_name']}（{hw['gpu_vendor']} / {hw['vram_gb']}GB / CUDA={'あり' if hw.get('cuda') else 'なし'} / RTX={'あり' if hw.get('rtx') else 'なし'}）",
        f"キャッシュ     : {'再利用' if prof.get('cached') else '新規計測'}（{CACHE_PATH.relative_to(ROOT).as_posix()}）",
        "",
        "[推奨ツール構成]",
        f"・描画       : {t['render']['backend']} / upscale={t['render']['upscale']} ({t['render']['scale']}%) / SSAA={t['render']['ssaa']}x / 出力 {t['render']['export_size'][0]}×{t['render']['export_size'][1]}（プレビュー {t['render']['preview_size'][0]}×{t['render']['preview_size'][1]}） — {r.get('render', '')}",
        f"・動画       : {t['video']['mode']} / encoder={t['video']['encoder'] or 'none'} / crf={t['video']['crf']} / preset={t['video']['preset']} — {r.get('video', '')}",
        f"・計算       : {t['compute']['device']} / workers={t['compute']['workers']} — {r.get('compute', '')}",
        f"・光学       : ray={t['lighting']['ray_backend']} / denoise={t['lighting']['denoise']} — {r.get('lighting', '')}",
        f"・VFX        : fluid={t['vfx']['fluid_backend']} / particle={t['vfx']['particle_backend']} / cache={t['vfx']['cache_mb']}MiB — {r.get('vfx', '')}",
        f"・物理       : rigid={t['physics']['rigid_backend']} — {r.get('physics', '')}",
        f"・シム方針   : film={t['sim']['default_film_mode']} / game={t['sim']['default_game_mode']} / max={t['sim']['max_sim_mode']} — {r.get('sim', '')}",
        f"・AI         : motion={t['ai']['motion_device']} / llm={t['ai']['llm_tier']} ({t['ai']['llm_model'] or '外部/ルール'}) / threads={t['ai']['llm_threads']},{t['ai']['llm_batch_threads']} / timeout={t['ai']['llm_timeout']}s — {r.get('ai', '')}",
        "",
        f"推奨追加導入 : {', '.join(prof.get('recommended_installs') or ()) or 'なし'}（詳細: python -m halo.core.profile --install-guide）",
    ]
    return "\n".join(lines)


def format_install_guide(prof):
    """外部ツール・任意AIモデルの導入案内を人が読みやすい日本語で整形する。"""
    guide = prof.get("install_guide")
    if guide is None:
        guide = install_guide(prof.get("hardware", {}), prof.get("capabilities", {}), prof.get("tools", {}))
    labels = {
        "recommended": "推奨",
        "optional": "任意",
        "ready": "導入済",
        "unsupported": "非対応",
    }
    order = {"recommended": 0, "optional": 1, "ready": 2, "unsupported": 3}
    items = sorted(guide, key=lambda x: order.get(x["status"], 9))
    rec_cnt = sum(1 for x in items if x["status"] == "recommended")
    ready_cnt = sum(1 for x in items if x["status"] == "ready")
    lines = [
        f"=== LidaHaloEngine 外部ツール・AIモデル導入案内（{len(items)}件 / 導入済 {ready_cnt}・推奨未導入 {rec_cnt}）===",
        "※ すべて任意導入です。通常利用や外部AIエージェントの CLI 直接操作では LocalLLM は不要です。",
        "",
    ]
    for item in items:
        tag = labels.get(item["status"], item["status"])
        lines.append(f"[{tag}] {item['name']} ({item['id']})")
        lines.append(f"  用途   : {item['needed_for']}")
        if item["status"] != "ready":
            lines.append(f"  導入   : {item['how']}")
            lines.append(f"  代替   : {item['instead']}")
        if item.get("env_vars"):
            lines.append(f"  環境変数: {', '.join(item['env_vars'])}")
        lines.append(f"  権利   : {item['license_note']}")
    return "\n".join(lines)


def main(argv=None):
    ap = argparse.ArgumentParser(description="PC環境に応じた使用ツール選定・推奨プロファイルの計測と管理")
    ap.add_argument("--tune", "--refresh", dest="refresh", action="store_true", help="キャッシュを無視して再計測・保存する")
    ap.add_argument("--priority", choices=PRIORITIES, default="balanced", help="最適化方針（balanced / speed / quality）")
    ap.add_argument("--non-gpl", action="store_true", help="非GPLの動画エンコーダのみから選定する")
    ap.add_argument("--install-guide", action="store_true", help="外部ツール・任意AIモデルの導入案内を表示する")
    ap.add_argument("--json", action="store_true", help="JSON形式で出力する")
    ap.add_argument("--env", action="store_true", help="推奨環境変数の一覧だけ出力する")
    ap.add_argument("--no-save", action="store_true", help="キャッシュファイルへ保存しない")
    ap.add_argument("--reset", action="store_true", help="保存済みプロファイルキャッシュを削除する")
    args = ap.parse_args(argv)

    if args.reset:
        removed = reset()
        out = dict(ok=True, reset=removed, path=str(CACHE_PATH))
        print(json.dumps(out, ensure_ascii=False, indent=2) if args.json else f"キャッシュを削除しました: {removed} ({CACHE_PATH})")
        return 0

    prof = load(
        refresh=args.refresh,
        save=not args.no_save,
        priority=args.priority,
        non_gpl=True if args.non_gpl else None,
    )
    if args.install_guide:
        if args.json:
            payload = dict(
                tier=prof["tier"],
                recommended_installs=prof.get("recommended_installs", []),
                install_guide=prof.get("install_guide", []),
            )
            print(json.dumps(payload, ensure_ascii=False, indent=2))
        else:
            print(format_install_guide(prof))
        return 0
    if args.env:
        print(json.dumps(env_overrides(prof), ensure_ascii=False, indent=2))
        return 0
    if args.json:
        print(json.dumps(prof, ensure_ascii=False, indent=2))
        return 0
    print(format_report(prof))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
