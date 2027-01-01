# Copyright (c) 2026 Lida
"""組み立て終えた人物を1つのファイルにする（GB01）。髪・服・飾り・直しまで済んだ形なので、アプリでは読むだけで始められる。

表情と姿勢の差は、動く点だけを残す（ほとんどの点は動かないので、10分の1ほどになる）。"""
import importlib
import io
import pickle
from pathlib import Path
import types
from typing import NamedTuple
import zlib

import numpy as np

from ..core.geom import Tree

KEYS = ("keys", "nkeys")


class _Few(NamedTuple):
    """動く点だけの差"""
    shape: tuple
    kind: str
    at: np.ndarray
    rows: np.ndarray


class _Out(pickle.Pickler):
    def persistent_id(self, x):
        if isinstance(x, types.ModuleType):
            return "module", x.__name__
        if isinstance(x, Tree):
            raise pickle.PicklingError("光線用の木は保存できません")
        return None


class _In(pickle.Unpickler):
    def persistent_load(self, q):
        return importlib.import_module(q[1])


def pack(base):
    kept, rows = [], {}
    try:
        for n, p in base.parts.items():
            for k in KEYS:
                d = getattr(p, k, None)
                if isinstance(d, dict) and d:
                    kept.append((p, k, d))
                    out = {}
                    for name, v in d.items():
                        if isinstance(v, np.ndarray) and v.ndim:
                            at = np.flatnonzero(v.reshape(len(v), -1).any(1)).astype(np.int32)
                            if len(at) < .7 * len(v):
                                v = _Few(v.shape, v.dtype.str, at, v[at])
                        out[name] = v
                    rows[n, k] = out
                    setattr(p, k, {})
        b = io.BytesIO()
        _Out(b, 5).dump((base, rows))
    finally:
        for p, k, d in kept:
            setattr(p, k, d)
    return zlib.compress(b.getbuffer(), 1)


def unpack(data):
    base, rows = _In(io.BytesIO(zlib.decompress(data))).load()
    for (n, k), d in rows.items():
        full = {}
        for name, v in d.items():
            if isinstance(v, _Few):
                a = np.zeros(v.shape, v.kind)
                a[v.at] = v.rows
                v = a
            full[name] = v
        setattr(base.parts[n], k, full)
    return base


class Keep:
    """halo/stage.py の KEEP に入れる。files があれば読む側、無ければ作る側"""
    def __init__(self, files=None):
        self.files, self.made = files, {}

    def load(self, folder):
        p = self.files.get(Path(folder).resolve()) if self.files else None
        return unpack(p.read_bytes()) if p else None

    def save(self, folder, base):
        if self.files is None:
            self.made[Path(folder).resolve()] = pack(base)
