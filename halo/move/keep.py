# Copyright (c) 2026 Lida
"""解いた動きの使い回し。体・動きの指定・計算のコードが同じなら、work/cache から読む。髪型・色・目・カメラを変えただけなら解き直さない"""
import ast, functools, hashlib, inspect, os, pickle
from pathlib import Path
import numpy as np
from ..core.geom import ROOT
from .clips import path
DIR, MOST = ROOT / "work/cache", 300   # 残す数。超えたら、使っていない物から消す


def used(start=("__init__", "whole", "act", "daily")):
    """動きの計算が使う halo/move の中のファイル。import をたどって集める（検査・揺れ・補正だけのファイルは入らない）"""
    here = Path(__file__).parent; seen, todo = {"keep"}, list(start)
    while todo:
        n = todo.pop()
        if n in seen: continue
        seen.add(n)
        if n == "__init__": continue      # 入口は揺れなども読み込む。計算の道すじは、残りの3つからたどる
        for x in ast.walk(ast.parse((here / f"{n}.py").read_text("utf8"))):
            if isinstance(x, ast.ImportFrom) and x.level == 1: todo += [k for k in ([x.module.split(".")[0]] if x.module else [a.name for a in x.names]) if (here / f"{k}.py").is_file()]
    return sorted(seen)


@functools.lru_cache(None)
def _code():
    """計算に関わるコードが変われば、前の結果は使わない"""
    from ..body.fix import finger_axis
    h = hashlib.sha1(); here = Path(__file__).parent; [h.update(p.read_bytes()) for p in [here / f"{n}.py" for n in used()] + [here.parent / "core/rig.py", here.parent / "core/geom.py", here.parent / "body/hands.py"]]; h.update(inspect.getsource(finger_axis).encode()); return h.digest()   # 手の形（拳・握りなど）は body/hands.py にある


def _made(m):
    """別の置き場で作る動き（踊り）のコード"""
    if not isinstance(m, dict) or m.get("type") != "dance": return b""
    return b"".join(p.read_bytes() for p in sorted((Path(__file__).parent.parent / "dance").glob("*.py")))


def _feed(h, x):
    """中身を順に混ぜる（値が1つでも違えば別の物になる）"""
    if isinstance(x, dict): h.update(b"{"); [(_feed(h, k), _feed(h, x[k])) for k in sorted(x, key=str)]
    elif isinstance(x, (list, tuple)): h.update(b"["); [_feed(h, v) for v in x]
    elif isinstance(x, np.ndarray): h.update(f"{x.dtype}{x.shape}".encode()); h.update(np.ascontiguousarray(x).tobytes())
    elif hasattr(x, "__dict__"): _feed(h, vars(x))
    else: h.update(f"|{type(x).__name__}:{x!r}".encode())


def one(solve, rig, swing, shot, F, fps, scale, physics, *, speed_probe=True):
    """solve(rig, shot, F, fps, scale, physics) と同じ値を返す。swing: 揺れる骨の名前（動きの計算には関わらない）"""
    m = shot.get("motion") or {"type": "idle"}; h = hashlib.sha1(_code() + _made(m)); f = path(m) if isinstance(m, str) else None
    _feed(h, [{n: b for n, b in rig.b.items() if n not in swing}, rig.shape, rig.mass, m, shot.get("motion_start", 0), shot.get("speed", 1.), int(F), float(fps), float(scale), bool(physics)]); h.update(f.read_bytes() if f is not None and f.is_file() else b"-"); p = DIR / f"move_{h.hexdigest()[:24]}.pkl"
    # 速度の診断を省いた結果を、後の制作・検査で完全な報告として読まない。
    quick = not speed_probe and isinstance(m, dict) and m.get("type") in ("walk", "run")
    if quick:
        p = p.with_suffix(".play.pkl")
    try: r = pickle.loads(p.read_bytes()); os.utime(p); return r
    except (OSError, EOFError, pickle.UnpicklingError): pass
    r = solve(rig, shot, F, fps, scale, physics, **({"probe": False} if quick else {}))
    try:
        DIR.mkdir(parents=True, exist_ok=True); t = p.with_suffix(f".{os.getpid()}.tmp"); t.write_bytes(pickle.dumps(r, 5)); t.replace(p); old = sorted(DIR.glob("move_*.pkl"), key=lambda q: q.stat().st_mtime)
        for q in old[:max(0, len(old) - MOST)]: q.unlink(missing_ok=True)
    except OSError: pass   # 書けなくても、結果はそのまま返す
    return r
