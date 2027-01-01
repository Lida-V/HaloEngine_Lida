# Copyright (c) 2026 Lida
"""組み立て済みの人物（halo notes --build が作る .pkl）から、着脱に要る物だけを読む。中に着る服は人物 GLB から合わせる"""
import copy, pickle
from pathlib import Path
import numpy as np
from ..core.rig import Rig
from . import spec
ROOT = Path(__file__).resolve().parents[2]


def source(folder, file=None):
    f = Path(file) if file else ROOT / "work/cache/notes" / f"{Path(folder).name}.pkl"
    if not f.is_file(): raise ValueError(f"組み立て済みの人物 {f} がありません。先に python -m halo notes {folder} --build")
    return f


def _slim(p, use):
    """表情など、体の動きで使わない差は持たない（元のままだと1体で1 GB を超える）"""
    q = copy.copy(p); q.keys = {k: v for k, v in p.keys.items() if k in use}; q.nkeys = {}; return q


def take(f, c):
    """→ 服と体の部品、人物を描く部品、骨"""
    with open(f, "rb") as h: d = pickle.load(h)
    b = d["base"]; rig = Rig(b.rig.b); one = np.broadcast_to(np.eye(3), (len(rig.names), 1, 3, 3)); use = set(b._drive(rig, one)); lost = [n for n in spec.parts(c) if n not in b.parts]
    if lost: raise ValueError(f"人物に {'・'.join(lost)} がありません。dressing.json の名前を確かめます")
    return dict(parts={n: _slim(b.parts[n], use) for n in spec.parts(c)}, who={n: _slim(p, use) for n, p in b.parts.items() if not n.startswith(tuple(c.leave))}, bones=b.rig.b, drive=b._drive, chains=[x for x in b.chains if x["kind"] == "hair"], look=d["look"], sky=d["sky"], root=np.asarray(d["root"], float), built=d["built"])


def wear(d, name):
    """中に着る服 → {部品名: Part}（骨格の座標、骨の名前の重み、姿勢の補正つき）。GLB の身長の倍率は戻す"""
    from ..core.replay import Replay
    q = d["c"].inner[name]; f = ROOT / q["glb"]
    if not f.is_file(): raise ValueError(f"中に着る服の {f} がありません。--inner なし で、体を1色の殻で描けます")
    r = Replay(f); out = {}; k = 1 / np.linalg.norm(d["root"][:3, 0]); back = lambda X: np.asarray(X, float)[:, [2, 0, 1]] * k
    for n in q["parts"] + ["Face.Skin"]:
        p = copy.copy(r.parts[n]); p.V = back(p.V); p.keys = {a: back(x) for a, x in p.keys.items() if a.startswith("Pose")}; J, W = r.skin[n]; p.W = {}
        for i in range(J.shape[1]):
            for b in np.unique(J[:, i][W[:, i] > 0]): w = np.where(J[:, i] == b, W[:, i], 0.); p.W[r.bones[b]] = p.W.get(r.bones[b], 0) + w
        p.N = p.Nk = None; p.nkeys = {}; out[n] = p
    out["体の肌"] = out.pop("Face.Skin"); return out


def pack(p):
    """面が使っている点だけに詰める"""
    u = np.unique(p.T); n = len(p.V); m = np.full(n, -1); m[u] = np.arange(len(u)); q = copy.copy(p)
    for a, x in vars(p).items():
        if a in ("T", "mat"): continue
        if isinstance(x, np.ndarray) and x.ndim and len(x) == n: setattr(q, a, x[u].copy())
        elif isinstance(x, dict) and x and all(isinstance(v, np.ndarray) and len(v) == n for v in x.values()): setattr(q, a, {k: v[u] for k, v in x.items()})
    q.T = m[p.T].astype(p.T.dtype); q.weld = np.unique(np.round(q.V / 1e-6).astype(np.int64), axis=0, return_inverse=True)[1].ravel(); return q


class Person:
    """動かせる人物。首から上は作品の肌、下は中に着る服と組になっている GLB の肌（服の下の面が抜けていない）"""
    def __init__(s, d, inner):
        s.rig = Rig(d["bones"]); s.drive = d["drive"]; s.chains = d["chains"]; s.parts = {n: copy.copy(p) for n, p in d["who"].items()}; w = wear(d, inner); p = s.parts["Face.Skin"]; low = w.pop("体の肌"); cut = d["c"].neck; up = (p.V[p.T][..., 2] > cut).any(1); p.T, p.mat = p.T[up], p.mat[up]; k = (low.V[low.T][..., 2] <= cut + .004).all(1); low.T, low.mat = low.T[k], np.asarray(low.mat)[k]; mats = {m.name: m for m in p.mats}; low.mats = [mats.get(m.name, m) for m in low.mats]; s.parts["体の肌"] = pack(low); s.parts["Face.Skin"] = pack(p); s.parts.update(w); s.I = {}
        for n, p in s.parts.items():
            k = [b for b in p.W if b in s.rig.i and np.any(p.W[b])]; M = np.stack([np.asarray(p.W[b], float) for b in k], 1) if k else np.zeros((len(p.V), 0)); t = M.sum(1, keepdims=True); s.I[n] = ([s.rig.i[b] for b in k], M / np.where(t > 0, t, 1))

    def pose(s, D, P):
        """D (骨,F,3,3)・P (骨,F,3) → 1コマの形を返す関数"""
        K = s.drive(s.rig, D)
        def at(f, names=None, normal=None):
            out = {}
            for n, p in s.parts.items():
                if names and n not in names: continue
                V = np.asarray(p.V, float)
                for k, x in p.keys.items():
                    w = K.get(k); w = 0. if w is None else float(np.ravel(w)[f if np.size(w) > 1 else 0])
                    if abs(w) > 1e-4: V = V + w * x
                ix, W = s.I[n]; o = np.zeros_like(V)
                for a, b in enumerate(ix):
                    m = np.flatnonzero(W[:, a] > 1e-5); o[m] += W[m, a, None] * ((V[m] - s.rig.H[b]) @ D[b, f].T + P[b, f])
                out[n] = o
                if p.N is not None and normal is not None:
                    q = np.zeros_like(o)
                    for a, b in enumerate(ix): m = np.flatnonzero(W[:, a] > 1e-5); q[m] += W[m, a, None] * (np.asarray(p.N, float)[m] @ D[b, f].T)
                    normal[n] = q / (np.linalg.norm(q, axis=1, keepdims=True) + 1e-12)
            return out
        return at
