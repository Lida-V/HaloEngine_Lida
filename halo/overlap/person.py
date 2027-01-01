# Copyright (c) 2026 Lida
"""保存した人物（python -m halo notes <作品> --build）と、動きを読む"""
import copy, hashlib, json
from pathlib import Path
import numpy as np
from .. import notes


def path(folder, file=None): return Path(file) if file else notes.snapshot_path(folder)


def stamp(folder, file=None): f = path(folder, file); q = f.stat(); return f"{f.name}:{q.st_size}:{q.st_mtime_ns}"


def load(folder, file=None):
    """揺れの骨を付けた人物。file を渡すと、その保存を読む"""
    from ..sew import moves
    f = path(folder, file)
    if not f.is_file(): raise FileNotFoundError(f"人物がまだ組まれていません（{f}）。先に: python -m halo notes {folder} --build")
    old = notes.snapshot_path
    try: notes.snapshot_path = lambda _: f; return moves.scene(folder)
    finally: notes.snapshot_path = old


class Motion:
    """体の動き。D 骨の向き (骨, コマ, 3, 3)・P 骨の位置 (骨, コマ, 3)"""
    def __init__(s, base, D, P, fps=24):
        if D.shape[0] != len(base.rig.p) or P.shape[:2] != D.shape[:2]: raise ValueError(f"動きの骨の数 {D.shape[0]} が、人物の {len(base.rig.p)} 本と違います。人物を組み直した後は、動きも解き直してください")
        s.base, s.D, s.P, s.fps = base, D, P, fps; s.key = {k: np.broadcast_to(np.ravel(v), (D.shape[1],)) for k, v in base.drive(D).items()}; i = base.rig.i["Pelvis"]; s.root = P[i] - base.rig.H[i]      # 腰の移動。計算はこれを引いた所で行う

    def __len__(s): return s.D.shape[1]

    def at(s, p, frames=None, k=slice(None)):
        """部品 p の点の位置 (コマ, 点, 3)。腰の移動は引いてある"""
        from ..sew.sway import posed
        f = np.arange(len(s)) if frames is None else np.asarray(frames); return posed(p, s.base, s.D[:, f], s.P[:, f], k, {a: v[f] for a, v in s.key.items()}) - s.root[f][:, None]

    def lead(s, m):
        """立ち姿 → 1コマ目 を m コマで、骨の回転でつないだ動き。点をまっすぐ動かすと、腕が縮んで自分にめり込む"""
        from scipy.spatial.transform import Rotation as Q
        r, D, P = s.base.rig, s.D, s.P; n = len(r.p); u = np.linspace(0, 1, m + 1)[:-1]; u = u * u * (3 - 2 * u); A, C = np.zeros((n, m, 3, 3)), np.zeros((n, m, 3))
        for k in range(n):
            a = r.p[k]; l = Q.from_rotvec(u[:, None] * Q.from_matrix(D[k, 0] if a < 0 else D[a, 0].T @ D[k, 0]).as_rotvec()).as_matrix()
            if a < 0: A[k] = l; C[k] = r.H[k] + u[:, None] * (P[k, 0] - r.H[k])
            else: rest = r.H[k] - r.H[a]; off = D[a, 0].T @ (P[k, 0] - P[a, 0]) - rest; A[k] = A[a] @ l; C[k] = C[a] + np.einsum("fij,fj->fi", A[a], rest + u[:, None] * off)
        return Motion(s.base, A, C, s.fps)


def sample(A, t):
    """コマの列 A を、コマの番号 t（小数でよい）で読む"""
    i = np.minimum(np.asarray(t).astype(int), max(len(A) - 2, 0)); f = (t - i)[:, None, None]; j = np.minimum(i + 1, len(A) - 1); return A[i] * (1 - f) + A[j] * f


def solve(s, name, more=()):
    """動きの名前 → (D, P)。名前は halo/sew/moves.py の MOVES か、overlap.json の moves"""
    from ..sew import moves
    table = {**moves.MOVES, **dict(more)}
    if name not in table: raise ValueError(f"知らない動き「{name}」。使えるのは {'・'.join(table)}。ほかの動きは overlap.json の moves に [秒, 素材の名前] で足してください")
    old = dict(moves.MOVES)
    try: moves.MOVES[name] = tuple(table[name]); D, P, _ = moves.solve(s.base, s.scale, name, chains=[c for c in s.base.chains if c["kind"] != "hair"])
    finally: moves.MOVES.clear(); moves.MOVES.update(old)
    return D, P


def key(*what):
    """入力が変わったかを見る印"""
    return hashlib.sha256(json.dumps(what, ensure_ascii=False, sort_keys=True, default=str).encode()).hexdigest()[:16]


def subset(p, use):
    """部品のうち、面 use で使う点だけ → (部品, 面)"""
    k, t = np.unique(p.T[use], return_inverse=True); q = copy.copy(p); q.V = p.V[k].astype("f8"); q.W = {n: np.asarray(v, "f8")[k] for n, v in p.W.items()}; q.keys = {n: np.asarray(v)[k] for n, v in p.keys.items()}; return q, t.reshape(-1, 3)
