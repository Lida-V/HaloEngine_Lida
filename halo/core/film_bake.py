# Copyright (c) 2027 Lida
"""映像専用。計算済みの数値列だけを保存し、型と大きさは常に呼び出し側で決める。"""
from functools import lru_cache
from hashlib import sha256
import json
from math import prod
import os
from pathlib import Path
import sys
import tempfile

import numpy as np
from . import cache

DIR = Path(__file__).resolve().parents[2] / "work/cache/film_bake"
LIMIT = 1024**3
MAX_ITEM = 128 * 1024**2


@lru_cache(maxsize=64)
def _digest(path, size, modified):
    return sha256(path.read_bytes()).hexdigest()


def signature(kind, settings, files):
    """計算器の版、実入力、実行環境がそろった場合だけ別プロセスでも使う。"""
    if not cache.enabled() or os.getenv("HALO_DISK_CACHE", "").strip().lower() in ("0","false","no","off"):
        return None
    try:
        import scipy
        versions = []
        for path in map(Path, files):
            st = path.stat()
            versions.append(_digest(path, st.st_size, st.st_mtime_ns))
        data = (1, kind, sys.platform, np.__version__, scipy.__version__, versions, settings)
        return sha256(json.dumps(data, sort_keys=True, allow_nan=False).encode()).hexdigest()
    except (OSError, ValueError, TypeError, ImportError):
        return None


def key(signature, part, layout):
    if not signature:
        return None
    n = sum(np.dtype(dtype).itemsize * prod(shape) for shape, dtype in layout)
    if not 0 < n <= MAX_ITEM:
        return None
    return sha256(repr((signature, part, layout)).encode()).hexdigest()


def load(name, layout):
    if not name:
        return None
    try:
        h = sha256(name.encode())
        arrays = []
        with (DIR / (name + ".bin")).open("rb") as f:
            for shape, dtype in layout:
                a = np.empty(shape, dtype)
                if f.readinto(a) != a.nbytes:
                    return None
                h.update(a)
                arrays.append(a)
            if f.read(33) == h.digest():
                return arrays
    except (MemoryError, OSError, ValueError):
        pass
    return None


def load_bytes(name):
    """頂点数が解いた後で決まる疎な変形。ファイル長を上限で検査してから読む。"""
    if not name:
        return None
    try:
        size = (DIR / (name + ".bin")).stat().st_size - sha256().digest_size
    except OSError:
        return None
    if not 0 < size <= MAX_ITEM:
        return None
    arrays = load(name, [((size,), "u1")])
    return None if arrays is None else arrays[0]


def _trim():
    # この保存先で作る名前だけを対象にする。書き込みのたびに一覧を調べない。
    rows = []
    for path in DIR.glob("*.bin"):
        if len(path.stem) == 64 and all(c in "0123456789abcdef" for c in path.stem):
            st = path.stat()
            rows.append((st.st_mtime_ns, path, st.st_size))
    total = sum(row[2] for row in rows)
    if total > LIMIT or len(rows) > 8192:
        for i, (_, path, size) in enumerate(sorted(rows), 1):
            path.unlink(missing_ok=True)
            total -= size
            if total <= LIMIT * 3 // 4 and len(rows)-i <= 6144:
                break


_written = LIMIT
_items = 0


def save(name, arrays):
    global _written, _items
    if not name:
        return
    tmp = None
    try:
        DIR.mkdir(parents=True, exist_ok=True)
        h = sha256(name.encode())
        with tempfile.NamedTemporaryFile(dir=DIR, delete=False) as f:
            tmp = Path(f.name)
            for a in arrays:
                block = np.ascontiguousarray(a)
                f.write(block)
                h.update(block)
            f.write(h.digest())
            size = f.tell()
        tmp.replace(DIR / (name + ".bin"))
        tmp = None
        _written += size
        _items += 1
        if _written >= LIMIT // 16 or _items >= 512:
            _trim()
            _written = _items = 0
    except (MemoryError, OSError):
        pass
    finally:
        if tmp is not None:
            try:
                tmp.unlink(missing_ok=True)
            except OSError:
                pass
