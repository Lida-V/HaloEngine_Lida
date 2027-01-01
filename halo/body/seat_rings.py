# Copyright (c) 2026 Lida
"""お尻を囲む網目の輪を、丸みの頂点へ合わせる。立ち姿の形は変えず、点だけを面の上で滑らせる。
体の線で丸みの形を直すと、輪だけが元の場所に残り、折れ目の下に段が詰まって、脚を上げたときよく伸びる折れ目の上が粗くなる。
outline.json の rings に書く。体の線（折れ目・丸み・付け根の線）の後の別の段で当てる。試験は tests/seat_rings_check.py、考え方は docs/参考/トポロジー/README.md

  {"rings": {"across": 0.5, "up": 0.8, "size": 1.1}}
    across・up  内側の輪の中心を、丸みの頂点へ寄せる割合（横・高さ、0〜1）。1 まで寄せると、輪の上の四角が伸びる
    size        輪の大きさ（今が 1、0.8〜1.3）

付け根の輪（前は付け根の線、後ろはお尻の折れ目）は動かさない。輪の無い素体（body.json の flow が 1）では何もしない"""
import copy
from collections import defaultdict
import numpy as np
from scipy.sparse import coo_matrix, diags
from scipy.sparse.linalg import splu
from . import groin

ss = groin.ss
SET = {"across": (.5, 0., 1.), "up": (.8, 0., 1.), "size": (1.1, .8, 1.3)}      # 標準・下限・上限
REACH = (.10, .045, .16, .24)      # 動かす範囲（折れ目の高さから 下へ・上へ m）。前の値までは全部動かし、後の値で 0。上を腰の縁の下で止めると、立ち姿の四角がつぶれる
SIDE = ((.02, .065), (-.03, .035))  # 前との境（股の関節から前へ m）。付け根の輪より上のお尻側・下のもも側
TIMES, LAST, BACK = 300, 120, .04   # ならす回数・最後に輪も一緒になじませる回数・境で元の位置へ引き戻す強さ


def validate(q):
    if not isinstance(q, dict) or set(q) - set(SET): raise ValueError("outline の rings に書けるのは across・up・size です")
    for k, (_, a, b) in SET.items():
        v = q.get(k, a)
        if isinstance(v, bool) or not isinstance(v, (int, float)) or not a <= v <= b: raise ValueError(f"outline の rings.{k} は {a:g}〜{b:g} です（今 {v}）")
    return q


def on(tree, V, T, X):
    """面の上のいちばん近い点 → (位置, 三角の点 (n,3), 混ぜる割合 (n,3))"""
    q, f = tree.near(X)[:2]; k = T[f]; A, B, C = V[k[:, 0]], V[k[:, 1]], V[k[:, 2]]; u, v, x = B - A, C - A, q - A; a, b, c, d, e = (u * u).sum(1), (u * v).sum(1), (v * v).sum(1), (x * u).sum(1), (x * v).sum(1); m = np.maximum(a * c - b * b, 1e-18); s, r = (c * d - b * e) / m, (a * e - b * d) / m; w = np.clip(np.stack([1 - s - r, s, r], 1), 0, 1); return q, k, w / w.sum(1, keepdims=True)


def untangle(tree, R, P, tri, A, times=12):
    """面の上を R から P へ滑らせた点のうち、面が裏返る所のまわりだけ、動きを弱めた位置。裏返りが無ければ P のまま。面の粗い体では、動かない輪のすぐ脇で点が追い越すことがある"""
    n = np.cross(R[tri[:, 1]] - R[tri[:, 0]], R[tri[:, 2]] - R[tri[:, 0]]); n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-15); go = (np.abs(P - R).max(1) > 1e-7)[tri].any(1); own, tri = n[go], tri[go]; f, Q = np.ones(len(R)), P
    for _ in range(times):
        a = np.cross(Q[tri[:, 1]] - Q[tri[:, 0]], Q[tri[:, 2]] - Q[tri[:, 0]]); bad = ((a * own).sum(1) < 0) & ((a * n[tree.near(Q[tri].mean(1))[1]]).sum(1) < 0)      # 元の向きとも、いまいる所の面の向きとも逆の物だけ
        if not bad.any(): break
        w = np.zeros(len(R)); w[tri[bad]] = 1
        for k in (.8, .6, .4): w = np.maximum(w, k * (A @ (w >= .999 if k == .8 else w > 0) > 0))
        f *= 1 - .5 * w; m = np.flatnonzero(f < 1); Q = P.copy(); Q[m] = tree.near(R[m] + f[m, None] * (P[m] - R[m]))[0]
    return Q


def bent(b, p):
    """脚を90度上げた形と、しゃがんだ形（点の位置）"""
    from ..bends.skin import keys_at
    from ..quality.pose import Pose, Skin, Y, rot, world
    out = []
    for h, k in ((90, 0), (120, 130)):
        L = {f"UpperLeg.{s}": rot(Y, -h) for s in "LR"} | ({f"LowerLeg.{s}": rot(Y, k) for s in "LR"} if k else {}); q = Pose("", h, L); D, _ = b.rig.fk(world(b.rig, L), np.zeros((1, 3))); q.fix = keys_at(b, D); S = Skin({p.name: p}, b.rig); D, P = S.solve(q); out.append(np.asarray(S.move(p, D, P, q.all), float))
    return out


def patch(R, nb, sd, f0, s):
    """内側の輪で囲む区画（辺が3本の点4つを角にした四角）→ (点の番号, 中心, 横の向き, 縦の向き)。無ければ None"""
    three = [a for a in nb if len(nb[a]) == 3 and R[a, 0] < 0 and R[a, 1] * sd > .02 * s and f0 + .02 * s < R[a, 2] < f0 + .17 * s]
    if len(three) != 4: return None
    P = R[three]; P = P[np.argsort(P[:, 2])]; lo, hi = (x[np.argsort(x[:, 1] * sd)] for x in (P[:2], P[2:])); c = P.mean(0); n = np.cross(hi[1] - lo[0], hi[0] - lo[1]); n /= np.linalg.norm(n); n = n if n[0] < 0 else -n; u = np.cross([0, 0, 1.], n); u /= np.linalg.norm(u); v = np.cross(n, u); I = np.array(list(nb)); I = I[(np.abs(R[I] - c) < .09 * s).all(1)]
    q, w = (np.stack([(X - c) @ u, (X - c) @ v], 1) for X in (R[I], np.array([lo[0], lo[1], hi[1], hi[0]]))); d = np.roll(w, -1, 0) - w; w, d = (w, d) if (w[:, 0] * np.roll(w[:, 1], -1) - w[:, 1] * np.roll(w[:, 0], -1)).sum() > 0 else (w[::-1], None); d = np.roll(w, -1, 0) - w
    side = np.stack([(d[i, 0] * (q[:, 1] - w[i, 1]) - d[i, 1] * (q[:, 0] - w[i, 0])) / np.linalg.norm(d[i]) for i in range(4)], 1); return I[(side > -.0015).all(1) & (np.abs((R[I] - c) @ n) < .03 * s)], c, u, v


def peak(tree, sd, f0, s):
    """丸みの頂点。いちばん後ろへ出た所から 2mm 以内の範囲のまん中"""
    y, z = (x.ravel() for x in np.meshgrid(np.arange(.02 * s, .12 * s, .002), np.arange(f0 + .02 * s, f0 + .13 * s, .002))); x = -.5 + np.array(tree.ray(np.c_[np.full(len(y), -.5), sd * y, z], np.tile([1., 0, 0], (len(y), 1)), .8)[0], float); k = x < np.nanmin(x) + .002; return tree.near(np.array([[np.nanmin(x), sd * y[k].mean(), z[k].mean()]]))[0][0]


def _read(b, p):
    """お尻まわりの網目を読む → (股の関節, 大きさ, 点, 面, 溶接番号, まとめた点, 四角, 隣の点, 付け根の輪の点か, 後ろの折れ目の高さ)。輪が無ければ None"""
    if p.quads is None or not len(p.quads): return None
    from ..modeling import pair_triangles
    r = b.rig; h, k = (r.H[r.i[n]] for n in ("UpperLeg.L", "LowerLeg.L")); s = float(np.linalg.norm(h - k)) / .38; V, T = np.asarray(p.V, float), np.asarray(p.T); g = p.weld if p.weld is not None else np.arange(len(V)); N = g.max() + 1; R = np.zeros((N, 3)); R[g] = V
    F = pair_triangles(T)[0]; F = F[(F >= 0).all(1)]; C = V[F].mean(1); F = F[(C[:, 2] > h[2] - .33 * s) & (C[:, 2] < h[2] + .25 * s) & (np.abs(C[:, 1]) < .27 * s)]; m = copy.copy(p); m.quads = F; Q = g[F]; nb = defaultdict(set)
    for f in Q.tolist():
        for i in range(4): a, c = f[i], f[(i + 1) % 4]; nb[a].add(c); nb[c].add(a)
    hold = np.zeros(N, bool); fold = []
    for sd in (1, -1):
        o = groin.ring(m, sd)
        if o is None: return None
        X = R[o] * [1, sd, 1]; hold[o] = True; fold += X[(X[:, 0] < h[0] - .012 * s) & (X[:, 1] > .03 * s) & (X[:, 1] < .115 * s), 2].tolist()
    if not fold: return None
    return h, s, V, T, g, R, Q, nb, hold, float(np.mean(fold))


def where(b, p):
    """お尻を囲む輪の中心と、丸みの頂点（左, 右）。輪が無ければ None。測るだけで、何も変えない"""
    from ..core.geom import Tree
    q = _read(b, p)
    if q is None: return None
    h, s, V, T, g, R, Q, nb, hold, f0 = q; tree = Tree(V, T); K = [patch(R, nb, sd, f0, s) for sd in (1, -1)]; return None if None in [k if k is None else 0 for k in K] else [(tree.near(k[1][None])[0][0], peak(tree, sd, f0, s)) for k, sd in zip(K, (1, -1))]


def slide(b, p, q=None, say=None):
    """新しい点の位置（部品の点ごと）。p は書き換えない。輪が無ければ None"""
    from ..core.geom import Tree
    q = {k: float((q or {}).get(k, a)) for k, (a, *_) in SET.items()}
    if (got := _read(b, p)) is None: return None
    h, s, V, T, g, R, Q, nb, hold, f0 = got; N = len(R); thigh = np.zeros(N, bool); go = [a for a in nb if R[a, 2] < f0 - .05 * s and not hold[a]]; thigh[go] = True      # 付け根の輪より下（もも側）
    while go:
        for c in nb[go.pop()]:
            if not thigh[c] and not hold[c]: thigh[c] = True; go.append(c)
    tree = Tree(V, T); goal = R.copy(); pin = np.zeros(N, bool); mid = np.abs(R[:, 1]) < 1e-6; fc, fn = V[T].mean(1), np.cross(V[T[:, 1]] - V[T[:, 0]], V[T[:, 2]] - V[T[:, 0]])
    for sd in (1, -1):      # 内側の区画を、ひとまとまりのまま頂点へ寄せる。中心の数点だけを引くと、まわりの四角がつぶれる
        K = patch(R, nb, sd, f0, s)
        if K is None: return None
        I, c, u, v = K; c0 = tree.near(c[None])[0][0]; c1 = tree.near((c0 + (peak(tree, sd, f0, s) - c0) * [q["up"], q["across"], q["up"]])[None])[0][0]; n = (fn * np.exp(-(np.linalg.norm(fc - c1, axis=1) / (.02 * s)) ** 2)[:, None]).sum(0); n /= np.linalg.norm(n); u1 = np.cross([0, 0, 1.], n); u1 /= np.linalg.norm(u1); v1 = np.cross(n, u1)
        X = c1 + ((R[I] - c0) @ u)[:, None] * q["size"] * u1 + ((R[I] - c0) @ v)[:, None] * q["size"] * v1; d = np.array(tree.ray(X + n * .05 * s, np.tile(-n, (len(X), 1)), .12 * s)[0], float); X = np.where(np.isfinite(d)[:, None], X + n * (.05 * s - d)[:, None], X); goal[I] = tree.near(X)[0]; pin[I] = True
        if say: say(f"お尻の輪の中心 横{c0[1] * 100:.1f}・高さ{c0[2] * 100:.1f} → 横{c1[1] * 100:.1f}・高さ{c1[2] * 100:.1f}cm")
    wt = np.zeros(N); wt[g] = sum((np.asarray(x, float) for n, x in p.W.items() if n in ("Pelvis", "Spine", "LowerLeg.L", "LowerLeg.R") or n.startswith("UpperLeg")), np.zeros(len(V))); lo0, lo1, hi0, hi1 = (x * s for x in REACH)
    w = np.where(thigh, *(1 - ss(h[0] + a * s, h[0] + c * s, R[:, 0]) for a, c in SIDE[::-1])) * ss(f0 - lo0, f0 - lo1, R[:, 2]) * (1 - ss(f0 + hi0, f0 + hi1, R[:, 2])) * (wt > .5)      # 動かしてよい度合い：後ろだけ
    E = np.unique(np.sort(np.concatenate([Q[:, [i, (i + 1) % 4]] for i in range(4)]), 1), axis=0); E = E[(w[E] > 0).any(1)]; A = coo_matrix((np.ones(len(E)), (E[:, 0], E[:, 1])), (N, N)).tocsr(); A = A + A.T; dg = np.asarray(A.sum(1)).ravel(); free = (w > 0) & ~hold & ~pin; i, fix = np.flatnonzero(free), np.flatnonzero(~free & (dg > 0)); D = goal - R
    M = (diags(dg + 1e-9) - A + diags(np.where(w > 0, .15 * (1 / np.maximum(w, .02) - 1), 0))).tocsr(); D[i] = splu(M[i][:, i].tocsc()).solve(-(M[i][:, fix] @ D[fix])); D[mid, 1] = 0; P = R + D; go = np.flatnonzero(np.abs(D).max(1) > 1e-7); P[go] = tree.near(P[go])[0]; P[mid, 1] = 0
    act = np.unique(E); at = np.full(N, -1); at[act] = np.arange(len(act)); e = at[E]; B = bent(b, p)
    for t in range(TIMES + LAST):
        if t == TIMES: i = np.flatnonzero((w > 0) & ~hold)      # 最後に、お尻の区画も一緒になじませる
        if t % 15 == 0:      # 曲げたとき長くなる辺ほど、立ち姿で短くする
            y, kk, bb = on(tree, V, T, P[act]); l0 = np.linalg.norm(y[e[:, 0]] - y[e[:, 1]], axis=1); lb = sum(np.linalg.norm((lambda Z: Z[e[:, 0]] - Z[e[:, 1]])((c[kk] * bb[:, :, None]).sum(1)), axis=1) for c in B) / len(B); G = coo_matrix((np.clip(lb / np.maximum(l0, 1e-6), .5, 3.), (E[:, 0], E[:, 1])), (N, N)).tocsr(); G = G + G.T; dg = np.maximum(np.asarray(G.sum(1)).ravel(), 1e-9)
        d = (G[i] @ P) / dg[i, None] - P[i]; d[mid[i], 1] = 0; P[i] = tree.near(P[i] + .6 * (w[i, None] * d + (1 - w[i, None]) * BACK * (R[i] - P[i])))[0]; P[mid, 1] = 0      # 境では元の位置へ引き戻す。速さだけ弱めると、回数を重ねたとき境の手前まで動ききって段が折れる
    P = untangle(tree, R, P, g[T], A); P[mid, 1] = 0
    out = V.copy(); m = (np.linalg.norm(P - R, axis=1) > 1e-6)[g]; out[m] = P[g][m]; return out


def apply(b, q, say=None):
    """人物 b（服を着せる前）の肌へ当てる。骨への付き方と曲げの補正は、移った先の面から読み直す。戻り値は動かした点の数（輪の無い素体では 0）"""
    from . import legline
    from .outline import _resettle
    validate(q); p = b.face; old = p.V; new = slide(b, p, q, say)
    if new is None: return 0
    _resettle(p, new); p.V = new.astype(old.dtype); legline.shade(b, dict(on=[]), {id(p): (p, old)}); b.rig.__dict__.pop("_single_pose", None); return int((np.abs(new - old).max(1) > 1e-7).sum())
