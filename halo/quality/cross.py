# Copyright (c) 2026 Lida
"""面どうしの交差。自分どうし・部品どうし。numpy だけで、組の候補を絞ってまとめて解く。
限界：接しているだけ（食い込み 0.003mm 未満）は数えない。中にすっぽり入って面が触れない物は inside() で見る。"""
import numpy as np
from scipy.spatial import cKDTree
from ..core.geom import unit
EPS = 3e-6


def _boxes(P, T): a, b, c = P[T[:, 0]], P[T[:, 1]], P[T[:, 2]]; return np.minimum(np.minimum(a, b), c), np.maximum(np.maximum(a, b), c)


def _pairs(la, ha, lb, hb, own):
    """箱が重なる組。面の大きさで組分けして、KD木で近い物だけ拾う"""
    ca, cb = (la + ha) / 2, (lb + hb) / 2; ra, rb = (ha - la).max(1) / 2 + EPS, (hb - lb).max(1) / 2 + EPS; ka, kb = np.ceil(np.log2(ra)).astype(int), np.ceil(np.log2(rb)).astype(int); I, J = [], []
    trees = {k: (np.flatnonzero(kb == k), cKDTree(cb[kb == k])) for k in np.unique(kb)}
    for a in np.unique(ka):
        ia = np.flatnonzero(ka == a); ta = trees[a][1] if own else cKDTree(ca[ia])
        for b, (ib, tb) in trees.items():
            if own and b < a: continue
            r = ra[ia].max() + rb[ib].max()
            if own and a == b: p = ta.query_pairs(r, p=np.inf, output_type="ndarray"); i, j = ia[p[:, 0]], ib[p[:, 1]]
            else: q = ta.sparse_distance_matrix(tb, r, p=np.inf, output_type="ndarray"); i, j = ia[q["i"]], ib[q["j"]]
            
            for c in range(3): k = (la[i, c] <= hb[j, c]) & (lb[j, c] <= ha[i, c]); i, j = i[k], j[k]
            I.append(i); J.append(j)
    return (np.concatenate(I), np.concatenate(J)) if I else (np.zeros(0, int),) * 2


def _span(X, d, L):
    """三角 X(k,3,3) が相手の面を横切る区間を、交線の向き L 上の位置で返す"""
    z = np.abs(d) < EPS; t = np.einsum("kij,kj->ki", X, L); lo, hi = np.full(len(X), np.inf), np.full(len(X), -np.inf)
    for i in range(3): lo = np.where(z[:, i], np.minimum(lo, t[:, i]), lo); hi = np.where(z[:, i], np.maximum(hi, t[:, i]), hi)
    for i, j in ((0, 1), (1, 2), (2, 0)):
        c = ~z[:, i] & ~z[:, j] & (d[:, i] * d[:, j] < 0); u = d[:, i] / np.where(c, d[:, i] - d[:, j], 1); q = t[:, i] + u * (t[:, j] - t[:, i]); lo, hi = np.where(c, np.minimum(lo, q), lo), np.where(c, np.maximum(hi, q), hi)
    return lo, hi


def _flat(A, B, n):
    """同じ平面にある三角どうしが重なるか（縁が触れるだけは除く）"""
    ax = np.abs(n).argmax(1); k = np.array([[1, 2], [2, 0], [0, 1]])[ax]; a = np.take_along_axis(A, k[:, None, :].repeat(3, 1), 2); b = np.take_along_axis(B, k[:, None, :].repeat(3, 1), 2); hit = np.ones(len(A), bool)
    for q in (a, b):
        for i in range(3):
            e = q[:, (i + 1) % 3] - q[:, i]; m = unit(np.stack([-e[:, 1], e[:, 0]], 1)); u, v = np.einsum("kij,kj->ki", a, m), np.einsum("kij,kj->ki", b, m); hit &= (u.max(1) > v.min(1) + EPS) & (v.max(1) > u.min(1) + EPS)
    return hit


def crossing(PA, TA, PB=None, TB=None, GA=None, labelA=None, labelB=None, skipA=None, skipB=None, group=None, boxA=None, boxB=None):
    """交わる面の組。PB を省くと自分どうし。GA: 位置でまとめた三角（隣の面を見分ける）。group: 自分どうしのとき、同じ番号の面の組だけを調べる（髪の束ごと）。boxA・boxB: 面ごとの箱（_boxes の値）。同じ部品を何度も当てるとき、1回だけ作って渡す。
    label: 同じ番号（0以上）の面どうしは一緒に動くので調べない。戻り値 dict(i, j, p0, p1, length, depth, flat)"""
    own = PB is None
    if own: PB, TB, labelB = PA, TA, labelA
    fa = np.arange(len(TA)) if skipA is None else np.flatnonzero(~skipA); fb = fa if own else np.arange(len(TB)) if skipB is None else np.flatnonzero(~skipB); I, J = [], []
    # 動く面だけを相手に当てる。止まった面どうしの組は、候補を作る前に外す
    jobs = [(fa, fb, own)]
    if labelA is not None:
        ua, ub = np.unique(labelA[fa]), np.unique(labelB[fb]); st = np.union1d(ua, ub); st = st[st >= 0]
        if len(st) == 1:
            ma, mb = labelA[fa] < 0, labelB[fb] < 0; jobs = [(fa[ma], fa[ma], True), (fa[ma], fa[~ma], False)] if own else [(fa[ma], fb, False), (fa[~ma], fb[mb], False)]
    for x, y, self_ in jobs:
        if not len(x) or not len(y): continue
        la, ha = _boxes(PA, TA[x]) if boxA is None else (boxA[0][x], boxA[1][x])
        if own: boxB = boxA
        lb, hb = (la, ha) if self_ else _boxes(PB, TB[y]) if boxB is None else (boxB[0][y], boxB[1][y])
        if not self_:   # 箱が重なる所だけ
            ka = ((la <= hb.max(0)) & (ha >= lb.min(0))).all(1)
            if not ka.any(): continue
            x, la, ha = x[ka], la[ka], ha[ka]; kb = ((lb <= ha.max(0)) & (hb >= la.min(0))).all(1)
            if not kb.any(): continue
            y, lb, hb = y[kb], lb[kb], hb[kb]
        if group is not None and own:       # 番号ごとに箱を遠くへ離して、同じ番号の組だけを候補にする。交わりは元の位置で解く
            u = np.unique(group); far = [2 * float(np.ptp(PA, 0).max()) + .01, 0., 0.]; p, q = (np.searchsorted(u, group[f])[:, None] * far for f in (x, y)); la, ha, lb, hb = la + p, ha + p, lb + q, hb + q
        i, j = _pairs(la, ha, lb, hb, self_); I.append(x[i]); J.append(y[j])
    none = dict(i=np.zeros(0, int), j=np.zeros(0, int), p0=np.zeros((0, 3)), p1=np.zeros((0, 3)), length=np.zeros(0), depth=np.zeros(0), flat=np.zeros(0, bool))
    if not I: return none
    i, j = np.concatenate(I), np.concatenate(J)
    if labelA is not None: k = (labelA[i] < 0) | (labelA[i] != labelB[j]); i, j = i[k], j[k]
    sh = np.zeros(len(i), np.int8)
    if own and len(i):
        a0, a1, a2 = GA[i, 0], GA[i, 1], GA[i, 2]; b0, b1, b2 = GA[j, 0], GA[j, 1], GA[j, 2]
        sh = ((a0 == b0) | (a0 == b1) | (a0 == b2)).astype(np.int8) + ((a1 == b0) | (a1 == b1) | (a1 == b2)).astype(np.int8) + ((a2 == b0) | (a2 == b1) | (a2 == b2)).astype(np.int8)
        k = sh < 3; i, j, sh = i[k], j[k], sh[k]
    if not len(i): return none
    # 三角ごとの面法線と頂点を1回だけ計算（ペアごとに cross/unit を繰り返さない）
    def face(P, T, k):       # 候補に残った面だけ
        u, r = np.unique(k, return_inverse=True); return unit(np.cross(P[T[u, 1]] - P[T[u, 0]], P[T[u, 2]] - P[T[u, 0]])), r.ravel()
    NA, ka = face(PA, TA, i); NB, kb = face(PB, TB, j)
    out = []
    for q in range(0, len(i), 400000):
        ii, jj, s = i[q:q + 400000], j[q:q + 400000], sh[q:q + 400000]
        na, nb = NA[ka[q:q + 400000]], NB[kb[q:q + 400000]]
        A, B = PA[TA[ii]], PB[TB[jj]]
        da = np.einsum("kij,kj->ki", A - B[:, :1], nb); db = np.einsum("kij,kj->ki", B - A[:, :1], na)
        fl = (np.abs(da) < EPS).all(1) & (np.abs(db) < EPS).all(1) & (np.abs((na * nb).sum(1)) > .999)
        cr = (da.max(1) > EPS) & (da.min(1) < -EPS) & (db.max(1) > EPS) & (db.min(1) < -EPS) & (s < 2)
        k = np.flatnonzero(cr | fl)
        if not len(k): continue
        ii, jj, A, B, na, nb, da, db, fl = (x[k] for x in (ii, jj, A, B, na, nb, da, db, fl))
        o = A[:, 0]; L = unit(np.cross(na, nb)); a0, a1 = _span(A - o[:, None], da, L); b0, b1 = _span(B - o[:, None], db, L); u, v = np.maximum(a0, b0), np.minimum(a1, b1)
        # 交線の上の1点：2つの面の式を解く
        c = (na * nb).sum(1); h = np.einsum("ki,ki->k", B[:, 0] - o, nb); w = np.maximum(1 - c * c, 1e-12); base = o + ((-c * h / w)[:, None] * na + (h / w)[:, None] * nb)
        hit = np.where(fl, False, v - u > EPS); ff = np.flatnonzero(fl)
        if len(ff): hit[ff] = _flat(A[ff], B[ff], na[ff])
        k = np.flatnonzero(hit)
        if not len(k): continue
        f = fl[k]; m = (A[k].mean(1) + B[k].mean(1)) / 2
        p0, p1 = np.where(f[:, None], m, base[k] + L[k] * np.where(f, 0, u[k])[:, None]), np.where(f[:, None], m, base[k] + L[k] * np.where(f, 0, v[k])[:, None])
        dep = np.minimum(np.minimum(da[k].max(1), -da[k].min(1)), np.minimum(db[k].max(1), -db[k].min(1))); out.append((ii[k], jj[k], p0, p1, np.linalg.norm(p1 - p0, axis=1), np.where(f, 0, dep), f))
    if not out: return none
    return dict(zip(("i", "j", "p0", "p1", "length", "depth", "flat"), (np.concatenate(x) for x in zip(*out))))


def sphere(n=48):
    i = np.arange(n) + .5; z = 1 - 2 * i / n; a = np.pi * (1 + 5 ** .5) * i; r = np.sqrt(1 - z * z); return np.stack([r * np.cos(a), r * np.sin(a), z], 1)


def visible(tree, X, N, lift=2e-4, n=48, need=2):
    """点 X（向き N 側）が外から見えるか。n 方向のうち need 本以上が何にも当たらず抜ける。向きは左右対称（左右同じ形なら同じ答えになる）"""
    if not len(X): return np.zeros(0, bool)
    d = sphere(n // 2); d = np.concatenate([d, d * [1, -1, 1]]); O = (X + unit(N) * lift)[:, None]; h, _ = tree.ray(np.broadcast_to(O, (len(X), n, 3)), np.broadcast_to(d, (len(X), n, 3)), 10.); return (~np.isfinite(h) | (h > 9.9)).sum(1) >= need
