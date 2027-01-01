# Copyright (c) 2026 Lida
"""材質の生成結果を不変のバイト列で再利用する。ディスクは任意、内容照合後にだけ使う。"""
from contextlib import contextmanager
import hashlib
import os
from pathlib import Path
import struct
import tempfile
import threading
import time

from ..core import cache
from ..core.geom import ROOT

DIR = ROOT / "work/cache/materials"
_LOCKS = [threading.Lock() for _ in range(32)]
_MEMORY = threading.Lock()
_LOADED = {}
# hr_bake は描画器のシーンと共有の GPU コンテキストを切り替える。
GPU = threading.Lock()
_LIMIT = 192 << 20


def _on_disk(disk):
    return cache.enabled() and (cache.disk_enabled() if disk is None else disk)


def _key(namespace, inputs, sources, pin):
    # 同じファイル名、サイズ、時刻のまま上書きされても区別する。
    try:
        versions = [hashlib.sha256(Path(p).read_bytes()).hexdigest() for p in (__file__, *sources)]
    except OSError:
        return None
    if pin:
        # hr_open は初回だけ DLL とシェーダーを読み込む。更新後に旧描画器で新しい
        # キーの結果を保存せず、プロセスを立ち上げ直すまで再利用を控える。
        with _MEMORY:
            if _LOADED.setdefault(tuple(sources),versions)!=versions:
                return None
    return cache.digest(namespace, inputs, versions)


@contextmanager
def _guard(key, disk):
    """同じ生成と同じ出力先の書込を直列化。プロセス終了時にOSがロックを解放する。"""
    slot = int(key[:8],16) % len(_LOCKS)
    with _LOCKS[slot]:
        handle = None
        if disk:
            try:
                DIR.mkdir(parents=True,exist_ok=True)
                handle = (DIR / f"slot{slot}.lock").open("a+b")
                handle.seek(0)
                if os.name=="nt":
                    import msvcrt
                    # 初回のシェーダー構築は標準の待ち時間 (10秒) を超えることがある。
                    until = time.monotonic()+240
                    while True:
                        try:
                            msvcrt.locking(handle.fileno(),msvcrt.LK_NBLCK,1)
                            break
                        except PermissionError:
                            if time.monotonic()>=until:
                                raise
                            time.sleep(.05)
                else:
                    import fcntl
                    fcntl.flock(handle,fcntl.LOCK_EX)
            except OSError:
                # 書込不可・ロックの時間切れならディスクへの保存を省く。
                if handle is not None:
                    handle.close()
                handle = None
        try:
            yield handle is not None
        finally:
            if handle is not None:
                handle.close()


def atomic(path, chunks):
    """同じドライブの一時ファイルを置換する。失敗しても旧ファイルを残す。"""
    f = tempfile.NamedTemporaryFile(dir=path.parent,delete=False)
    tmp = Path(f.name)
    try:
        with f:
            f.writelines(chunks)
        tmp.replace(path)
    finally:
        tmp.unlink(missing_ok=True)


def publish(folder, names, chunks, disk):
    folder.mkdir(parents=True, exist_ok=True)
    with _guard(cache.digest(os.path.normcase(str(folder.resolve()))), _on_disk(disk)):
        for name, data in zip(names,chunks,strict=True):
            path = folder / name
            # 内容が同じ画像の時刻を変えるとモデルの段階キャッシュまで失効する。
            if path.is_file() and path.stat().st_size==len(data) and path.read_bytes()==data:
                continue
            atomic(path, (data,))


def _checksum(key, parts):
    h = hashlib.sha256(key.encode("ascii"))
    for chunk in parts:
        h.update(chunk)
    return h.digest()


def _read(path, key, count):
    with path.open("rb") as f:
        header = f.read(4*count)
        sizes = struct.unpack(f"<{count}I",header)
        if min(sizes)==0 or sum(sizes)>_LIMIT:
            return None
        chunks = tuple(f.read(size) for size in sizes)
        if tuple(map(len,chunks))!=sizes or f.read(33)!=_checksum(key,(header,*chunks)):
            return None
    os.utime(path)
    return chunks


def _store(path, key, chunks):
    header = struct.pack(f"<{len(chunks)}I",*map(len,chunks))
    parts = (header,*chunks)
    atomic(path, (*parts,_checksum(key,parts)))
    files = [(p.stat(),p) for p in DIR.glob("shade.*.bin")]
    total = 0
    for i,(st,p) in enumerate(sorted(files,key=lambda v:v[0].st_mtime_ns,reverse=True)):
        total += st.st_size
        if i>=96 or total>512<<20:
            p.unlink(missing_ok=True)


def generate(namespace, inputs, sources, count, make, *, disk=None, use_cache=True, pin=False):
    """make() は固定個数の bytes のタプルを返す。状態は各呼び出しに直接返す。"""
    if not use_cache or not cache.enabled():
        return make(), "off"
    key = _key(namespace,inputs,sources,pin)
    if key is None:
        return make(), "off"
    path = DIR / f"{namespace}.{key}.bin"
    with _guard(key,_on_disk(disk)) as persist:
        with _MEMORY:
            data = cache.CACHE.get(namespace,key,copy=False,disk=False)
        state = "memory"
        if data is None and persist:
            try:
                data = _read(path,key,count)
                state = "disk"
            except (OSError,struct.error):
                pass
        if data is None:
            data = make()
            if _key(namespace,inputs,sources,pin)!=key:
                return data, "off"
            state = "miss"
        if persist and (state=="miss" or (state=="memory" and not path.exists())):
            if sum(map(len,data))<=_LIMIT:
                try:
                    _store(path,key,data)
                except OSError:
                    pass
        with _MEMORY:
            if state!="memory" and sum(map(len,data))<=32<<20:
                if isinstance(cache.CACHE.max_mem,dict):
                    cache.CACHE.max_mem.setdefault(namespace,4)
                cache.CACHE.put(namespace,key,data,copy=False,disk=False)
            cache.CACHE.last[namespace] = state
        return data,state
