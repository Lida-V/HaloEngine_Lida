"""リダのゲームで最後に解いた4動作を1人分だけ保持する。"""
import hashlib
import os
from pathlib import Path
from tempfile import NamedTemporaryFile
from zipfile import BadZipFile

import numpy as np

NAMES = ("idle", "walk", "run", "jump")


def location(signature):
    """体・衣装と計算コードの両方を照合。実行環境が異なる結果は流用しない。"""
    import sys
    import scipy
    from ..move import keep

    root = Path(__file__).resolve().parents[1]
    h = hashlib.sha256(signature)
    h.update(repr((sys.platform, sys.version, np.__version__, scipy.__version__)).encode())
    files = [root / "play.py", Path(__file__)]
    for folder in ("move", "bends", "core"):
        files.extend(sorted((root / folder).glob("*.py")))
    files.extend(sorted((root.parent / "engine").glob("halo_sway*")))
    files.append(root.parent / "engine/live_pose.inl")
    for path in files:
        h.update(path.name.encode())
        h.update(hashlib.sha256(path.read_bytes()).digest())
    return keep.DIR / "lida_play.npz", h.hexdigest()


def read(path, key, bones):
    try:
        with path.open("rb") as f, np.load(f, allow_pickle=False) as z:
            if z["key"].item() != key:
                return
            info = z["info"]
            if info.shape != (6,) or info.dtype != np.float64 or not np.isfinite(info).all():
                return
            if min(info[:4]) <= 0 or not 0 <= info[4] < info[5] <= 1:
                return
            kind = {}
            for n in NAMES:
                d, p = z[n + "_d"], z[n + "_p"]
                if d.ndim != 4 or not d.shape[1] or d.shape != (bones, d.shape[1], 3, 3):
                    return
                if p.shape != d.shape[:-1] or any(
                    a.dtype != np.float64 or not np.isfinite(a).all() for a in (d, p)
                ):
                    return
                kind[n] = d, p
            return kind, dict(zip(NAMES, info[:4].tolist())), float(info[4]), float(info[5])
    except (OSError, EOFError, ValueError, BadZipFile, KeyError, TypeError):
        return


def write(path, key, clips):
    arrays = {}
    for n in NAMES:
        arrays[n + "_d"], arrays[n + "_p"] = clips.kind[n]
    info = [clips.time[n] for n in NAMES] + [clips.lift, clips.off]
    tmp = None
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        with NamedTemporaryFile(dir=path.parent, delete=False) as f:
            tmp = Path(f.name)
            np.savez(f, key=key, info=np.asarray(info, float), **arrays)
        os.replace(tmp, path)
    except OSError:
        if tmp is not None:
            try:
                tmp.unlink(missing_ok=True)
            except OSError:
                pass
