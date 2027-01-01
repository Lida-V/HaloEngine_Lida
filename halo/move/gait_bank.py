# Copyright (c) 2026 Lida
"""標準素体の歩行・走行で使う周期係数。再生成は python -m halo.move.gait_bank。"""
from functools import lru_cache
import hashlib
import json
from pathlib import Path
import tempfile
import zipfile
import zlib

import numpy as np

BANK = Path(__file__).with_suffix(".zip")
BASES = ("std_full", "std_full_small", "std_full_tall")


@lru_cache(maxsize=1)
def _version():
    h = hashlib.sha256()
    for name in ("gait.py", "tools.py"):
        h.update(Path(__file__).with_name(name).read_text("utf8").encode("utf8") + b"\0")
    return h.digest()


def _entry(key):
    # gait.solve の全引数。歩幅、接地率、靴底、質量分布、重心の補正も区別する。
    return hashlib.sha256(_version() + repr(key).encode("utf8")).hexdigest() + ".json"


def find(key, count):
    """一致しない、または壊れた項目は通常の求解に戻す。"""
    try:
        with zipfile.ZipFile(BANK) as z:
            entry = z.getinfo(_entry(key))
            if entry.file_size > 16384:
                return None
            data = json.loads(z.read(entry))
        x = np.asarray(data["x"], dtype=float)
        steps = data["steps"]
        if (x.shape == (count,) and np.isfinite(x).all()
                and type(steps) is int and steps > 0):
            return x, steps
    except (OSError, KeyError, ValueError, TypeError, OverflowError, EOFError,
            zipfile.BadZipFile, zlib.error, RuntimeError):
        pass
    return None


def build():
    """配布可能な標準素体だけを、保存済みの解を使わずに生成する。"""
    from unittest.mock import patch
    from .. import play, spec
    from ..stage import Stage
    from . import act, gait, gait_bank, keep
    entries = {}
    for name in BASES:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cfg = spec.normalize(dict(character=dict(base=name)))
            stage = Stage(cfg, root, world=False, plan_only=True, model_target="game", shade=False)
            with (patch.object(gait_bank, "BANK", root/"absent.zip"),
                  patch.object(gait, "ROOT", root), patch.object(gait, "MEMO", {}),
                  patch.object(act, "LEAD", {}), patch.object(keep, "DIR", root/"work/cache")):
                play.Clips(stage)
                if {c.kind for c in gait.MEMO.values()} != {"walk", "run"}:
                    raise RuntimeError(f"{name} の歩行・走行を生成できません")
                for key, cycle in gait.MEMO.items():
                    data = dict(x=cycle.x.tolist(), steps=cycle.report["steps"])
                    entries[_entry(key)] = json.dumps(data, allow_nan=False).encode("ascii")
                print(name, len(gait.MEMO), flush=True)
    with tempfile.TemporaryDirectory(dir=BANK.parent) as temp:
        target = Path(temp)/BANK.name
        with zipfile.ZipFile(target, "w") as out:
            for name, raw in sorted(entries.items()):
                out.writestr(zipfile.ZipInfo(name), raw, compress_type=zipfile.ZIP_DEFLATED)
        target.replace(BANK)


if __name__ == "__main__":
    build()
