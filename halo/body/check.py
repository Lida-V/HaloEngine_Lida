# Copyright (c) 2026 Lida
"""素体の検査。数は直したあとも同じ物で数える。"""
import numpy as np
from scipy.sparse import coo_matrix
from scipy.spatial import cKDTree
from ..core.geom import *


def mesh(V, F, mirror=None, H=1.6):
    """網目の最低条件（数はどれも 0 が合格。mirror_mm は左右の差の最大 mm）"""
    G = np.stack([F, np.roll(F, -1, 1)], -1).reshape(-1, 2); U, c = np.unique(np.sort(G, 1), axis=0, return_counts=True); D = np.unique(G, axis=0); T = tris(F)[0]; n = np.cross(V[T[:, 1]] - V[T[:, 0]], V[T[:, 2]] - V[T[:, 0]]); A = np.linalg.norm(n, axis=1) / 2; vol = (V[T[:, 0]] * np.cross(V[T[:, 1]], V[T[:, 2]])).sum() / 6
    q = V[F]; m = q - np.roll(q, 1, 1); k = np.cross(m, np.roll(m, -1, 1)); N = np.cross(q[:, 2] - q[:, 0], q[:, 3] - q[:, 1]); bad = (np.einsum("fai,fi->fa", k, N) <= 0).any(1); ar = np.linalg.norm(N, axis=1) / 2; X = np.stack([F, np.roll(F, -1, 1)], -1).reshape(-1, 2); X = np.sort(X, 1); o = np.lexsort(X.T); pr = np.repeat(np.arange(len(F)), 4)[o].reshape(-1, 2) if (c == 2).all() else np.zeros((0, 2), int); r = np.maximum(ar[pr[:, 0]] / ar[pr[:, 1]], ar[pr[:, 1]] / ar[pr[:, 0]]) if len(pr) else np.ones(1); fn = unit(N); fold = (fn[pr[:, 0]] * fn[pr[:, 1]]).sum(1) < -.5
    return dict(points=len(V), quads=len(F), open=int((c == 1).sum()), nonmanifold=int((c > 2).sum()), orient=int(len(G) - len(D)), volume=float(vol), zero=int((A < 1e-9).sum()), same_point=int(len(V) - len(np.unique(np.round(V / 1e-6), axis=0))), concave=int(bad.sum()), fold=int(fold.sum()), ratio_over2=float((r > 2).mean()), mirror_mm=float(np.abs(V[mirror] * [1, -1, 1] - V).max() * 1000) if mirror is not None else None, bad_faces=np.flatnonzero(bad), fold_faces=pr[fold])


def _tri_hit(P, Q):
    """三角形の組どうしが交わるか。P,Q (k,3,3)。辺が相手の面を貫くかで見る"""
    hit = np.zeros(len(P), bool)
    for A, B in ((P, Q), (Q, P)):
        e1, e2 = B[:, 1] - B[:, 0], B[:, 2] - B[:, 0]
        for a in range(3):
            o, d = A[:, a], A[:, (a + 1) % 3] - A[:, a]; h = np.cross(d, e2); det = (e1 * h).sum(1); ok = np.abs(det) > 1e-18; iv = 1 / np.where(ok, det, 1); s = o - B[:, 0]; u = (s * h).sum(1) * iv; q = np.cross(s, e1); v = (d * q).sum(1) * iv; t = (e2 * q).sum(1) * iv; hit |= ok & (u >= 0) & (v >= 0) & (u + v <= 1) & (t >= 0) & (t <= 1)
    return hit


def cross(V, F, only=None, near=None):
    """自分どうしで交わる四角面の組 (k,2)。点を共有する面どうしは除く。only: 調べる面の印"""
    T, src = tris(F)
    if only is not None: k = only[src]; T, src = T[k], src[k]
    P = V[T]; c = P.mean(1); r = np.linalg.norm(P - c[:, None], axis=2).max(1); out = []; lim = np.quantile(r, .9); big = r > lim
    t = cKDTree(c); pr = t.query_pairs(2 * lim, output_type="ndarray")
    if big.any(): b = np.flatnonzero(big); L = t.query_ball_point(c[b], r[b] + r.max()); pr = np.concatenate([pr, np.array([(i, j) for i, l in zip(b, L) for j in l if j != i]).reshape(-1, 2).astype(int)])
    i, j = pr.T; k = (np.linalg.norm(c[i] - c[j], axis=1) < r[i] + r[j]); i, j = i[k], j[k]; k = ~(F[src[i]][:, :, None] == F[src[j]][:, None, :]).any((1, 2)); i, j = i[k], j[k]
    k = _tri_hit(P[i], P[j]); e = np.sort(np.stack([src[i[k]], src[j[k]]], 1), 1); return np.unique(e, axis=0)


def section_area(V, ring): c = V[ring].mean(0); q = V[ring] - c; return np.linalg.norm(np.cross(q, np.roll(q, -1, 0)).sum(0)) / 2


def depth(V, V0, F, pairs, near=.05):
    """交差の組のまわりで、別の部位の中へ入り込んだ点とその深さ（m）。V0 は休止の形。戻り値 (点の番号, 深さ)。
    点を面の外へ 0.05mm 出し、そこがほかの面に囲まれているか（巻き数）で、入り込みを決める"""
    if not len(pairs): return np.zeros(0, int), np.zeros(0)
    T = tris(F)[0]; N = normals(V, T); c = V[F[pairs.ravel()]].mean(1); d, _ = cKDTree(c).query(V); i = np.flatnonzero(d < near); w = np.zeros(len(i))
    for a in range(0, len(i), 64):
        q = V[T][None] - (V[i[a:a + 64]] + N[i[a:a + 64]] * 5e-5)[:, None, None]; l = np.linalg.norm(q, axis=3); A, B, C = q[:, :, 0], q[:, :, 1], q[:, :, 2]; w[a:a + 64] = 2 * np.arctan2((A * np.cross(B, C)).sum(2), l.prod(2) + (A * B).sum(2) * l[:, :, 2] + (B * C).sum(2) * l[:, :, 0] + (C * A).sum(2) * l[:, :, 1]).sum(1) / (4 * np.pi)
    i = i[w > .5]; e = np.linalg.norm(V0[F] - V0[np.roll(F, -1, 1)], axis=2); L = np.zeros(len(V)); L[F] = e; C0 = V0[T].mean(1); o = np.zeros(len(i))
    for k, v in enumerate(i): far = np.linalg.norm(C0 - V0[v], axis=1) > np.clip(4 * L[v], .008, .03); o[k] = np.linalg.norm(Tree(V, T[far]).near(V[v:v + 1])[0] - V[v]) if far.any() else 0
    return i, o


def sort_cross(V, V0, F, pairs, touch=.001):
    """交差の組を「接触」（入り込み touch 以下）と「突き抜け」に分け、外から見える数も返す"""
    from ..quality.cross import visible
    if not len(pairs): return dict(接触=0, 突き抜け=0, 外から見える=0, 最大の深さmm=0.)
    i, d = depth(V, V0, F, pairs); D = np.zeros(len(V)); D[i] = d; m = np.maximum(D[F[pairs[:, 0]]].max(1), D[F[pairs[:, 1]]].max(1)); T = tris(F)[0]; q = V[F]; n = unit(np.cross(q[:, 2] - q[:, 0], q[:, 3] - q[:, 1])); s = visible(Tree(V, T), (q[pairs[:, 0]].mean(1) + q[pairs[:, 1]].mean(1)) / 2, n[pairs[:, 0]] + n[pairs[:, 1]]); return dict(接触=int((m <= touch).sum()), 突き抜け=int((m > touch).sum()), 外から見える=int(np.sum(s)), 見える突き抜け=int((s & (m > touch)).sum()), 最大の深さmm=round(float(m.max() * 1000), 1))
