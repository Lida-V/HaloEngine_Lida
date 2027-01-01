# Copyright (c) 2026 Lida
"""足の付け根の V の線と、股の底の丸み。体の線（outline.json）と お尻の輪（seat_rings.py）の後の別の段で当てる。
下腹の面が股の底より早く奥へ回り込むと、正面から見て股が丸い天井（U字）に見え、付け根の線が途中で消える。
その面を股の底の近くまで下ろすと、お腹と ももの丸みが出会う所が、そのまま線になる。線に沿って溝を彫ると、ももがえぐれて見えるので彫らない。
outline.json の crease に書く。試験は tests/crease_check.py、考え方は docs/参考/トポロジー/README.md

  {"crease": {"drop": 22, "groove": 4, "back": 22}}
    drop    下腹の下の面を下ろす量 mm（0〜30）。股の底より下へは出ない
    groove  股の底を左右に丸くする量 mm（0〜8）。付け根の線を、恥骨の下の両わきへ続ける
    back    尾骨の手前の底を上げる量 mm（0〜30）。お尻の間へ、なだらかに上がる

面の並びはそのままで、形 → 四角の大きさ → 骨への付き方 の順に直す。下腹の面が ももの骨に付いたままだと、脚を左右へ開いたとき折れ返る。
四角の並びが無い網目（form.json の split や refine を通していない体）では何もしない"""
import copy
import numpy as np
from scipy.interpolate import PchipInterpolator
from scipy.sparse import coo_matrix
from scipy.spatial import cKDTree
from ..core.geom import Tree, normals, unit
from . import groin
from .seat_rings import untangle

ss = groin.ss
SET = {"drop": (22., 0., 30.), "groove": (4., 0., 8.), "back": (22., 0., 30.)}      # 標準・下限・上限（mm）
LINE = np.array([[1.3, .1], [2., 1.1], [4., 3.6], [6.4, 6.5], [9.5, 9.3], [12., 11.]]) / 100      # 前の線 [まん中から, 股の底から] m。太ももの骨の長さ 38cm の体での値


def validate(q):
    if not isinstance(q, dict) or set(q) - set(SET): raise ValueError("outline の crease に書けるのは drop・groove・back です")
    for k, (_, a, b) in SET.items():
        v = q.get(k, a)
        if isinstance(v, bool) or not isinstance(v, (int, float)) or not a <= v <= b: raise ValueError(f"outline の crease.{k} は {a:g}〜{b:g}mm です（今 {v}）")
    return q


class Lap:
    """腰から ももの面。長さは、太ももの骨が 38cm の体に合わせて割った物（s で割ってある）"""
    def __init__(c, p, V, T, h, s):
        from ..modeling import pair_triangles
        c.p, c.T, c.h, c.V = p, np.asarray(T), np.asarray(h) / s, np.asarray(V, float) / s; c.g = p.weld if p.weld is not None else np.arange(len(c.V)); c.n = c.g.max() + 1
        F = pair_triangles(c.T)[0]; F = F[(F >= 0).all(1)]; C = c.V[F].mean(1); c.Q = F[(C[:, 2] > c.h[2] - .305) & (C[:, 2] < c.h[2] + .205) & (np.abs(C[:, 1]) < .25)]
        q = copy.copy(p); q.quads = c.Q; q.V = c.V; c.rims = [groin.ring(q, sd) for sd in (1, -1)]; c.cr = groin.crotch(q)
        E = np.unique(np.sort(np.concatenate([c.g[c.Q[:, [i, (i + 1) % 4]]] for i in range(4)]), 1), axis=0) if len(c.Q) else np.zeros((0, 2), int); A = coo_matrix((np.ones(len(E)), (E[:, 0], E[:, 1])), (c.n, c.n)).tocsr(); c.A = A + A.T; c.dg = np.asarray(c.A.sum(1)).ravel()

    ok = property(lambda c: c.cr is not None and all(o is not None for o in c.rims))

    def welded(c, X): R = np.zeros((c.n, 3)); R[c.g] = X; return R

    def even(c, D, times):
        """点ごとの動かした量を、隣の点とならす"""
        m = np.stack([np.bincount(c.g, D[:, k], c.n) for k in range(3)], 1) / np.maximum(np.bincount(c.g, minlength=c.n), 1)[:, None]; i = np.flatnonzero(c.dg > 0); A, d = c.A[i], c.dg[i, None]
        for _ in range(times): m[i] += .5 * ((A @ m) / d - m[i])
        return m[c.g]

    def safe(c, D, times=10):
        """面が裏返る所のまわりだけ、動かす量を弱める。裏返りが無ければそのまま"""
        T = c.T[(np.abs(D).max(1) > 1e-7)[c.T].any(1)]; n = np.cross(c.V[T[:, 1]] - c.V[T[:, 0]], c.V[T[:, 2]] - c.V[T[:, 0]]); f = np.ones(c.n)
        for _ in range(times):
            X = c.V + D * f[c.g][:, None]; a = np.cross(X[T[:, 1]] - X[T[:, 0]], X[T[:, 2]] - X[T[:, 0]]); v = normals(X, c.T, c.g); bad = ((a * n).sum(1) < 0) & ((a[:, None] * v[T]).sum(2) < 0).all(1)      # 元の向きとも、まわりの面とも逆の物だけ。面ごと向きが変わる所（天井の前の角）は裏返りでない
            if not bad.any(): break
            w = np.zeros(c.n); w[c.g[T[bad]]] = 1; near = c.A @ w > 0; f *= 1 - np.maximum(.5 * w, np.maximum(.35 * near, .2 * (c.A @ near.astype(float) > 0)))
        return D * f[c.g][:, None]

    def side(c, z): return PchipInterpolator(LINE[:, 1], LINE[:, 0])(np.clip(z, LINE[0, 1], LINE[-1, 1]))      # 股の底からの高さ → 線の、まん中からの距離


def lower(c, drop):
    """下腹の面を下ろした位置。まん中がいちばん大きく、線の外の ももで 0 へ"""
    y, z = np.abs(c.V[:, 1]), c.V[:, 2] - c.cr; L = c.side(z); f = np.where(y < L, 1 - .1 * ss(.35, 1., y / L), .9 * (1 - ss(0, .040, y - L))) * (1 - ss(.022, .052, z)) * ss(-.0127, .0293, c.V[:, 0] - c.h[0])
    D = np.zeros_like(c.V); D[:, 2] = -np.minimum(f * drop / 1000, np.maximum(z - .0015, 0) * .85); D = c.even(D, 24); D[np.abs(c.V[:, 1]) < 1e-6, 1] = 0; return c.V + c.safe(D)


def rounded(c, groove, back):
    """股の底を、前後にも左右にも丸くした位置"""
    V, x, y, z = c.V, c.V[:, 0] - c.h[0], np.abs(c.V[:, 1]), c.V[:, 2] - c.cr; down = ss(.15, .65, -unit(normals(V, c.T, c.g))[:, 2]); R = c.welded(V); dz = np.zeros(len(V))
    for sd, o in zip((1, -1), c.rims):      # 付け根の輪の前側に沿って、両わきだけを持ち上げる。まん中から 2.4cm より内では持ち上げない（細い稜線になる）
        P = R[o]; P = P[(P[:, 0] > c.h[0] - .012) & (P[:, 1] * sd > .004) & (P[:, 1] * sd < .045)]; a, i = np.unique(P[:, 0].round(5), return_index=True)
        if len(a) < 2: continue
        w = np.maximum(np.interp(V[:, 0], a, P[i, 1] * sd), .024); r = np.where(y < w, (w - y) / np.maximum(w * .8, .009), (y - w) / .010); dz = np.maximum(dz, groove / 1000 * ss(-.010, .022, x) * (1 - ss(.052, .070, x)) * np.exp(-r ** 2) * (V[:, 1] * sd > -1e-6) * ss(0, .7, y / w) * (1 - ss(.020, .038, z)))
    dz += .003 * ss(.030, .062, x) * (1 - ss(.016, .034, z)) * down * (y < .05) * (groove > 0)      # 前の角
    dz += back / 1000 * ss(.020, .066, -x) * (1 - ss(.004, .030, y)) * down * (1 - ss(.030, .055, z)); D = np.zeros_like(V); D[:, 2] = dz * ss(-.055, -.015, z); return V + c.safe(c.even(D, 8) * [0, 0, 1])      # 下の限りが無いと、同じ左右・前後の位置にある ももの内側や足先まで持ち上がる


def slide(c, times=240):
    """形を変えた後、付け根の前の点を面の上だけで滑らせて、四角の大きさをそろえた位置。付け根の輪は動かさないので、線の上に辺が残る"""
    R, hx = c.welded(c.V), c.h[0]; rim = np.concatenate(c.rims); hold = np.zeros(c.n, bool); hold[rim] = True; belly = np.zeros(c.n, bool); go = [int(np.argmin(np.abs(R[:, 1]) + np.abs(R[:, 2] - c.cr - .10) + (R[:, 0] < hx) * 9 + (c.dg == 0) * 9))]; belly[go] = True      # 輪より上（お腹側）
    while go:
        a = go.pop()
        for i in c.A.indices[c.A.indptr[a]:c.A.indptr[a + 1]]:
            if not belly[i] and not hold[i]: belly[i] = True; go.append(int(i))
    front = R[rim][R[rim][:, 0] > hx]; front = front[np.argsort(front[:, 2])]; gap = np.interp(R[:, 2], front[:, 2], np.maximum.accumulate(np.abs(front[:, 1])))      # 左右の輪の間の広さ
    w = np.where(belly, 1 - ss(.075, .105, R[:, 2] - c.cr), 1 - ss(.030, .060, cKDTree(R[rim]).query(R)[0])) * ss(hx - .005, hx + .025, R[:, 0]) * (c.dg > 0) * ss(.012, .026, gap)      # 股の底の、輪にはさまれた細い所は動かさない（列が3本ほどしか無く、裏返る）
    i = np.flatnonzero((w > 0) & ~hold); mid = np.abs(R[:, 1]) < 1e-6; up = belly[c.g][c.T].any(1); trees = [(belly[i], Tree(c.V, c.T[up])), (~belly[i], Tree(c.V, c.T[~up]))]; P = R.copy(); A, d, wi = c.A[i], np.maximum(c.dg[i, None], 1), w[i, None]
    for _ in range(times):      # お腹側の点はお腹側の面だけ、もも側の点は もも側の面だけに載せる。分けないと、股の底で輪をまたいで裏返る
        m = (A @ P) / d - P[i]; m[mid[i], 1] = 0; X = P[i] + .6 * (wi * m + (1 - wi) * .06 * (R[i] - P[i]))
        for k, t in trees: X[k] = t.near(X[k])[0]
        P[i] = X; P[mid, 1] = 0
    P = untangle(Tree(c.V, c.T), R, P, c.g[c.T], c.A); P[mid, 1] = 0
    m = (np.linalg.norm(P - R, axis=1) > 1e-6)[c.g]; return np.where(m[:, None], P[c.g], c.V)


def anchor(c, keep=.3):
    """骨への付き方を読み直す場所。線の内側の点は、まん中寄りの面と同じ付き方（骨盤と一緒に動く）にする"""
    y, z = np.abs(c.V[:, 1]), c.V[:, 2] - c.cr; L = c.side(z); f = (1 - ss(.020, .045, z)) * ss(-.0407, -.0157, c.V[:, 0] - c.h[0]) * (z > -.03); S = c.V.copy(); S[:, 1] *= 1 - f * (1 - keep) * (1 - ss(.45 * L, L + .012, y)); i = np.flatnonzero((f > 0) & (np.abs(S[:, 1] - c.V[:, 1]) > 1e-5)); out = c.V.copy(); out[i] = Tree(c.V, c.T).near(S[i])[0]; return out


def apply(b, q, figure=None):
    """人物 b（服を着せる前）の肌へ当てる。figure は form.json の体の比率（後の段で当てる物）。形は、比率まで済んだ仕上がりの体で決める。戻り値は動かした点の数（輪が読めなければ 0）"""
    from . import legline
    from .outline import _resettle
    if b.face.quads is None or not len(b.face.quads): return 0
    validate(q); q = {k: float(q.get(k, a)) for k, (a, *_) in SET.items()}; p, r = b.face, b.rig; T, t = p.T, p.V.dtype; h, k = (r.H[r.i[n]] for n in ("UpperLeg.L", "LowerLeg.L")); s = float(np.linalg.norm(h - k)) / .38; old = p.V; F = V = np.asarray(p.V, float)
    if figure:
        from .figure import Figure
        f = Figure(b, figure); F = np.asarray(f.move(V, f.shares(p)), float)
    c = Lap(p, F, T, h, s)
    if not c.ok: return 0
    if q["drop"]: c.V = lower(c, q["drop"])
    if q["groove"] or q["back"]: d = Lap(p, c.V * s, T, h, s); c.V = rounded(d, q["groove"], q["back"]) if d.ok else c.V
    p.V = (V + c.V * s - F).astype(t); c = Lap(p, p.V, T, h, s)
    if c.ok: v = slide(c) * s; _resettle(p, v); p.V = v.astype(t); c = Lap(p, p.V, T, h, s)
    if c.ok: _resettle(p, anchor(c) * s)
    legline.shade(b, dict(on=[]), {id(p): (p, old)}); r.__dict__.pop("_single_pose", None); return int((np.abs(p.V - old).max(1) > 1e-7).sum())
