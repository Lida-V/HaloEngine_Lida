"""EI16のWindows実時間窓。設定変更はこのスレッドの実行区間に限る。"""
import ctypes as ct
from contextlib import contextmanager
import sys

@contextmanager
def display_required():
    if sys.platform!='win32':raise RuntimeError('Windowsの表示検査専用です')
    state=ct.WinDLL('kernel32',use_last_error=True).SetThreadExecutionState
    state.argtypes=[ct.c_uint32]
    state.restype=ct.c_uint32
    saved=state(0x80000002)  # ES_CONTINUOUS | ES_DISPLAY_REQUIRED
    if not saved:raise ct.WinError(ct.get_last_error())
    try:yield
    finally:
        if not state(saved):raise ct.WinError(ct.get_last_error())

def choose_cores(load,backup=False):
    """同じ物理コアの兄弟を別々の仕事に使わない。複数グループはOSに任せる。"""
    import struct
    if sys.platform!='win32' or len(load)>64:return ()
    k=ct.windll.kernel32
    if not hasattr(k,'GetSystemCpuSetInformation'):return ()
    k.GetCurrentProcess.restype=ct.c_void_p
    allowed,system=ct.c_size_t(),ct.c_size_t()
    if not k.GetProcessAffinityMask(ct.c_void_p(k.GetCurrentProcess()),ct.byref(allowed),ct.byref(system)):return ()
    n=ct.c_uint32()
    buf=ct.create_string_buffer(65536)
    if not k.GetSystemCpuSetInformation(buf,len(buf),ct.byref(n),None,0):return ()
    cores={}
    off=0
    while off<n.value:
        size,kind,_,group,cpu,core,cache,node,perf,flags=struct.unpack_from('<IIIHBBBBBB',buf,off)
        if size<20:return ()
        off+=size
        if group:return ()
        if kind or flags&3 or cpu>=len(load) or not (allowed.value & (1<<cpu)):continue
        cores.setdefault(core,[]).append((load[cpu],cpu))
    if len(cores)<4:return ()
    ordered=sorted(cores.values(),key=lambda siblings:(sum(p for p,c in siblings),min(siblings)))
    cpus=[min(s)[1] for s in ordered]
    if backup:
        return tuple(tuple(cpus[start:6:2]) for start in (0,1))
    return tuple(cpus[:2])

@contextmanager
def pin(cpu):
    if cpu is None:
        yield
        return
    k=ct.WinDLL('kernel32',use_last_error=True)
    k.GetCurrentThread.restype=ct.c_void_p
    mask=k.SetThreadAffinityMask
    mask.argtypes=[ct.c_void_p,ct.c_size_t]
    mask.restype=ct.c_size_t
    thread=k.GetCurrentThread()
    targets=cpu if isinstance(cpu,tuple) else (cpu,)
    saved=mask(thread,sum(1<<i for i in targets))
    if not saved:raise ct.WinError(ct.get_last_error())
    try:yield
    finally:
        if saved and not mask(thread,saved):raise ct.WinError(ct.get_last_error())

def prepare_renderer(root):
    """同じシェーダーの同時コンパイルを避ける。通常のキャッシュの採否はDLLで決める。"""
    import hashlib
    import os
    from time import perf_counter
    from ..core.geom import dll
    if sys.platform!='win32':raise RuntimeError('Windows専用です')
    if 'HALO_DEBUG_SHADER' in os.environ:raise ValueError('速度試験は通常のシェーダーで行ってください')
    shader=root/'engine/shaders.hlsl'
    digest=hashlib.sha256(shader.read_bytes()).hexdigest()
    k=ct.WinDLL('kernel32',use_last_error=True)
    k.CreateMutexW.argtypes=[ct.c_void_p,ct.c_int,ct.c_wchar_p]
    k.CreateMutexW.restype=ct.c_void_p
    k.WaitForSingleObject.argtypes=[ct.c_void_p,ct.c_uint32]
    k.ReleaseMutex.argtypes=k.CloseHandle.argtypes=[ct.c_void_p]
    started=perf_counter()
    lock=k.CreateMutexW(None,False,'Local\\HaloEI16Shader'+digest)
    if not lock:raise ct.WinError(ct.get_last_error())
    try:
        status=k.WaitForSingleObject(lock,0xffffffff)
        if status not in (0,0x80):raise ct.WinError(ct.get_last_error())
        try:
            before=perf_counter()
            d=dll(game=True)
            d.hr_backend(0)
            d.hr_open.argtypes=[ct.c_wchar_p]
            from ..win_shaders import prepare
            prepare(root)
            if not d.hr_open(str(shader)):raise RuntimeError(d.hc_error())
            if hashlib.sha256(shader.read_bytes()).hexdigest()!=digest:
                raise RuntimeError('準備中にシェーダーが更新されました。起動をやり直してください')
            return dict(shader_sha=digest,shader_s=perf_counter()-before,shader_wait_s=before-started)
        finally:k.ReleaseMutex(lock)
    finally:k.CloseHandle(lock)
