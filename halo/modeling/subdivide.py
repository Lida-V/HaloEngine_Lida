# Copyright (c) 2026 Lida
"""四角の面を、四角のまま4つに割る。面の流れ（輪と列）を保ったまま細かくする。

長い辺だけを割る refine.split_edges は、辺ごとに向きが変わるので、流れが崩れて三角になる。体や布のように流れを残したい面は、こちらを使う。
割る範囲の境では、となりの面を三角で受けて、すき間を作らない"""
from dataclasses import dataclass
import numpy as np


@dataclass(frozen=True)
class Quads:
    vertices: np.ndarray
    faces: np.ndarray        # (面, 4)。三角は最後が -1
    triangles: np.ndarray    # faces を halo.core.geom.tris で割った順
    source: np.ndarray       # 三角ごとの、元の面の番号
    blend: object            # (新しい点, 元の点) の疎行列。UV・色・重み・表情の差は blend @ 値
    weld: np.ndarray


def pair_triangles(triangles, materials=None):
    """四角を割って並べた三角 (0,1,2)(0,2,3) を、四角へ戻す。戻り値 (面 (n,4)、面ごとの材質)。戻せない三角は最後が -1"""
    t = np.asarray(triangles, np.int64); m = np.zeros(len(t), int) if materials is None else np.asarray(materials); two = np.zeros(len(t), bool)
    two[:-1] = (t[:-1, 0] == t[1:, 0]) & (t[:-1, 2] == t[1:, 1]) & (m[:-1] == m[1:])
    start = np.zeros(len(t), bool); run = np.flatnonzero(two)
    if len(run): first = np.r_[True, np.diff(run) > 1]; head = run[first][np.cumsum(first) - 1]; start[run[(run - head) % 2 == 0]] = True      # 続けて当たるときは、先頭から2枚ずつ
    second = np.r_[False, start[:-1]]; k = np.flatnonzero(~second); f = np.concatenate([t[k], np.full((len(k), 1), -1)], 1); q = start[k]; f[q, 3] = t[k[q] + 1, 2]; return f, m[k]


def _normals(v, f, g):
    a, b, c = v[f[:, 0]], v[f[:, 1]], v[f[:, 2]]; d = np.where((f[:, 3] >= 0)[:, None], v[f[:, 3]], a); n = np.cross(c - a, d - b); n = np.where((f[:, 3] >= 0)[:, None], n, np.cross(b - a, c - a)); s = np.zeros((g.max() + 1, 3))
    for k in range(4): q = f[:, k] >= 0; np.add.at(s, g[f[q, k]], n[q])
    s = s[g]; return s / np.maximum(np.linalg.norm(s, axis=1, keepdims=True), 1e-15)


def split_quads(vertices, faces, select, weld=None):
    """select が真の四角を4つに割る。点は元の場所に残り、足した点は両端の面の向きに合う丸みに載る。割る面が無ければ None"""
    v, f = np.asarray(vertices, float), np.asarray(faces, np.int64); n = len(v); g = np.arange(n) if weld is None else np.asarray(weld); pick = np.asarray(select, bool) & (f[:, 3] >= 0)
    if not pick.any(): return None
    from scipy.sparse import coo_matrix
    nr = _normals(v, f, g); q = f[pick]; e = np.stack([q, np.roll(q, -1, 1)], 2).reshape(-1, 2); lo = np.sort(e, 1)
    # 縫い目の向こう側の同じ辺も割る（位置だけ同じで番号の違う辺）
    cut = np.unique(np.sort(g[lo], 1), axis=0); key = lambda a: a[:, 0] * (g.max() + 1) + a[:, 1]; cut = np.sort(key(cut)); size = np.where(f[:, 3] >= 0, 4, 3); ends = np.stack([f, np.where(np.arange(4) == (size - 1)[:, None], f[:, :1], np.roll(f, -1, 1))], 2); ok = np.arange(4) < size[:, None]; hit = np.zeros(ok.shape, bool); hit[ok] = np.isin(key(np.sort(g[ends[ok]], 1)), cut)
    E, inv = np.unique(np.sort(ends[hit], 1), axis=0, return_inverse=True); mid = np.full(ok.shape, -1); mid[hit] = n + inv.ravel()
    a, b = E.T; d = v[b] - v[a]; M = (v[a] + v[b]) / 2 + ((d * nr[b]).sum(1)[:, None] * nr[b] - (d * nr[a]).sum(1)[:, None] * nr[a]) / 8
    c0 = n + len(E); m = mid[pick] - n; C = M[m].sum(1) / 2 - v[q].sum(1) / 4; V = np.concatenate([v, M, C]); c = c0 + np.arange(len(q)); m = m + n
    F, S = [], []; own = np.flatnonzero(pick)
    for k in range(4): F.append(np.stack([q[:, k], m[:, k], c, m[:, k - 1]], 1)); S.append(own)
    rest = ~pick & ~hit.any(1); F.append(f[rest]); S.append(np.flatnonzero(rest))
    for i in np.flatnonzero(~pick & hit.any(1)):      # 境の面：足された点から扇に割る
        loop = [x for k in range(size[i]) for x in ((f[i, k], mid[i, k]) if mid[i, k] >= 0 else (f[i, k],))]; k = next(k for k, x in enumerate(loop) if x >= n); loop = loop[k:] + loop[:k]; r = [[loop[0], loop[j], loop[j + 1], -1] for j in range(1, len(loop) - 1)]; F.append(np.array(r)); S.append(np.full(len(r), i))
    F, S = np.concatenate(F), np.concatenate(S); o = np.argsort(S, kind="stable"); F, S = F[o], S[o]; T, w = _tris(F)
    row = np.r_[np.arange(n), np.repeat(n + np.arange(len(E)), 2), np.repeat(c, 4)]; col = np.r_[np.arange(n), E.ravel(), q.ravel()]; val = np.r_[np.ones(n), np.full(2 * len(E), .5), np.full(4 * len(q), .25)]; B = coo_matrix((val, (row, col)), (len(V), n)).tocsr()
    we = np.unique(np.sort(g[E], 1), axis=0, return_inverse=True)[1].ravel(); top = g.max() + 1; return Quads(V, F, T, S[w], B, np.r_[g, top + we, top + we.max() + 1 + np.arange(len(q))])


def _tris(F):
    """tris と同じ順の三角（四角と三角の混ざった一覧をまとめて割る）"""
    q = F[:, 3] >= 0; count = np.where(q, 2, 1); at = np.r_[0, np.cumsum(count)[:-1]]; T = np.zeros((count.sum(), 3), np.int64); T[at] = F[:, :3]; T[at[q] + 1] = F[q][:, [0, 2, 3]]; return T, np.repeat(np.arange(len(F)), count)
