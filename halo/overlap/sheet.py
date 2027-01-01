# Copyright (c) 2026 Lida
"""表示用の部品 ⇔ 計算用の1枚の布。表示用は 表・裏・縁の閉じた網目で、面を減らしてあることがある（Part.lost）。計算には、減らす前の表の面だけを使う"""
import copy
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree
SEAM = .3         # 同じ場所の点を1つにつなぐ、面の向きの近さ（内積）
JOIN = .8         # 触れ合う点のうち、向きのそろう割合がこれを超えたら、続いた布とみなす
BACK = .0035      # 表からこれ（m）より近い塊は、裏か縁とみなす


def face_normal(V, T): f = np.cross(V[T[:, 1]] - V[T[:, 0]], V[T[:, 2]] - V[T[:, 0]]); return f / np.maximum(np.linalg.norm(f, axis=1), 1e-20)[:, None]


def normal(V, T):
    f = np.cross(V[T[:, 1]] - V[T[:, 0]], V[T[:, 2]] - V[T[:, 0]]); N = np.stack([np.bincount(T.ravel(), np.repeat(f[:, x], 3), len(V)) for x in range(3)], 1)
    return N / np.maximum(np.linalg.norm(N, axis=1), 1e-20)[:, None]


def frames(V, T):
    """点ごとの向き（接線2本と法線）。厚みと飾りを、布の向きに付けて動かすために使う"""
    N = normal(V, T); a = np.zeros(len(V), int)
    for x in range(3): a[T[:, x]] = T[:, (x + 1) % 3]
    t = V[a] - V; t -= N * (t * N).sum(1)[:, None]; t /= np.maximum(np.linalg.norm(t, axis=1), 1e-12)[:, None]; return np.stack([t, np.cross(N, t), N], 2)


def spots(V): return np.unique(np.round(V * 1e6).astype(np.int64), axis=0, return_inverse=True)[1].ravel()      # 同じ場所の点を1つに数えた番号


def borders(V, T):
    """面の縁（隣の面が無い辺）→ 面ごとに、(次の点までの辺が縁, 点が縁)。絵の継ぎ目で分かれた同じ場所の点は、つながっているとみなす"""
    w = spots(V)[T]; e = np.sort(np.stack([w, np.roll(w, -1, 1)], 2), 2).reshape(-1, 2); _, i, n = np.unique(e, axis=0, return_inverse=True, return_counts=True); one = n[i.ravel()] == 1; p = np.zeros(int(w.max()) + 1, bool); p[e[one].ravel()] = True; return one.reshape(-1, 3), p[w]


def outward(X, T, w):
    """点の外向き（コマごと）。同じ場所 w の点は、まわりの全部の面から同じ向きにする。面ごとの重みは、その点での角の大きさ。片側の面だけで決めると、角の外にいる点を裏側と取り違える"""
    o = np.zeros((*np.shape(X)[:2], 3)); n = int(w.max()) + 1; W = w[T]
    for t, V in enumerate(np.asarray(X, "f8")):
        P = V[T]; f = np.cross(P[:, 1] - P[:, 0], P[:, 2] - P[:, 0]); f /= np.maximum(np.linalg.norm(f, axis=1), 1e-20)[:, None]; a = np.zeros((n, 3))
        for k in range(3): u, v = P[:, (k + 1) % 3] - P[:, k], P[:, (k + 2) % 3] - P[:, k]; g = np.arctan2(np.linalg.norm(np.cross(u, v), axis=1), (u * v).sum(1)); a += np.stack([np.bincount(W[:, k], g * f[:, x], n) for x in range(3)], 1)
        o[t] = (a / np.maximum(np.linalg.norm(a, axis=1), 1e-20)[:, None])[w]
    return o


class Body:
    """切り出した肌 V[T]。点が中にいるかを、計算（overlap.hlsl の Body）と同じ決まりで調べる：いちばん近い所の外向きで見て、縁の外は中と数えない"""
    def __init__(s, V, T): s.T = T; s.w = spots(V); s.e, s.p = borders(V, T)

    def inside(s, tree, X, most, skin=5e-4):
        """tree は、今の姿の肌（面の並びは同じ）。most より離れた点は数えない"""
        c, t = tree.near(X); d = X - c; L = np.linalg.norm(d, axis=1); i = np.flatnonzero((L < most) & (L > skin)); o = np.zeros(len(X), bool)
        if not len(i): return o
        N = outward(tree.V[None], s.T, s.w)[0]; q = s.T[t[i]]; a, b, z = (tree.V[q[:, k]] for k in range(3)); area = lambda u, v: np.linalg.norm(np.cross(u, v), axis=1); g = np.stack([area(z - b, c[i] - b), area(a - z, c[i] - z), area(b - a, c[i] - a)], 1); g /= np.maximum(g.sum(1), 1e-20)[:, None]; g[g < 1e-5] = 0; zero = g == 0; e, p = s.e[t[i]], s.p[t[i]]
        rim = np.zeros(len(i), bool)
        for k in range(3): x, y = (k + 1) % 3, (k + 2) % 3; rim |= zero[:, x] & zero[:, y] & p[:, k] | zero[:, y] & ~zero[:, k] & ~zero[:, x] & e[:, k]
        o[i] = ((d[i] * (N[q] * g[:, :, None]).sum(1)).sum(1) < 0) & ~rim; return o


def label(T, n): return connected_components(coo_matrix((np.ones(len(T) * 2), (np.r_[T[:, 0], T[:, 1]], np.r_[T[:, 1], T[:, 2]])), (n, n)), False)[1]


def full(p):
    """面を減らす前の (点, 面, 重み, 今の部品から残っている点の数)"""
    l = getattr(p, "lost", None); V = p.V.astype("f8"); W = {k: np.asarray(v, "f8") for k, v in p.W.items()}
    if l is None: return V, p.T, W, len(V)
    X = np.einsum("ij,ijk->ik", l["w"], V[l["at"]]) + l["off"]
    m = max(int(l["T"].max()) + 1 - len(X), int(l["at"].max()) + 1)      # 面を減らした時の点の数。その後の段が足した点は後ろにあるので使わない。片方の式だけでは、部品によって番号がずれる
    V = V[:m]; W = {k: np.r_[W[k][:m] if k in W else np.zeros(m), np.asarray(l["W"].get(k, np.zeros(len(X))), "f8")] for k in {**W, **l["W"]}}
    return np.r_[V, X], l["T"], W, m


def pieces(V, T):
    """点でつながった塊ごとの面の番号。面の並びの順"""
    c = label(T, len(V))[T[:, 0]]; u, a = np.unique(c, return_index=True); return [np.flatnonzero(c == u[k]) for k in np.argsort(a)]


def sew(V, T):
    """貼る絵の境目や縫い目で分かれた点を1つにつなぐ → つないだ面。塊どうしは、触れ合う点の大半（JOIN）で面の向きがそろうときだけつなぐ。縁の帯は表と向きが違うので、つながらない。
    1つの塊の中では、ひだの付け根で触れているだけの所をつながないよう、面の端どうしで、向きがほぼ同じ点に限る"""
    N = normal(V, T); w = spots(V); c = label(T, len(V)); o = np.lexsort((c, w)); same = np.flatnonzero(w[o][1:] == w[o][:-1]); i, j = o[same], o[same + 1]; dot = (N[i] * N[j]).sum(1); two = c[i] != c[j]; ok = np.zeros(len(i), bool)
    if two.any(): key = c[i[two]].astype(np.int64) * (c.max() + 1) + c[j[two]]; _, r, n = np.unique(key, return_inverse=True, return_counts=True); ok[np.flatnonzero(two)] = (np.bincount(r.ravel(), dot[two] > SEAM) / n > JOIN)[r.ravel()]
    e = np.sort(np.vstack([T[:, [0, 1]], T[:, [1, 2]], T[:, [2, 0]]]), 1); e, n = np.unique(e, axis=0, return_counts=True); rim = np.zeros(len(V), bool); rim[e[n == 1]] = True; ok |= ~two & rim[i] & rim[j] & (dot > .97)
    to = connected_components(coo_matrix((np.ones(ok.sum()), (i[ok], j[ok])), (len(V), len(V))), False)[1]; first = np.full(to.max() + 1, len(V)); np.minimum.at(first, to, np.arange(len(V))); return first[to][T]


def front(p):
    """→ (点の番号, 面)：full(p) のうち、布の表だけ。裏・縁は、表のすぐ近くにあるか、細い帯なので外す"""
    V, T, _, _ = full(p); T = sew(V, T); T = T[(T[:, 0] != T[:, 1]) & (T[:, 1] != T[:, 2]) & (T[:, 2] != T[:, 0])]; L = pieces(V, T); used = np.zeros(len(L), bool); K, F = [], []; n = 0
    area = [np.linalg.norm(np.cross(V[T[f, 1]] - V[T[f, 0]], V[T[f, 2]] - V[T[f, 0]]), axis=1).sum() / 2 for f in L]
    for a, f in enumerate(L):
        if used[a] or area[a] < .02 * max(area): continue
        used[a] = True; k, t = np.unique(T[f], return_inverse=True); tr = cKDTree(V[k])
        for c in range(len(L)):
            if not used[c] and np.quantile(tr.query(V[np.unique(T[L[c]])])[0], .9) < BACK: used[c] = True
        K.append(k); F.append(t.reshape(-1, 3) + n); n += len(k)
    return np.concatenate(K), np.vstack(F)


def cut(p, k):
    """full(p) の点 k だけの部品。骨の重みと、姿勢の補正を持つ（表面の材質は持たない）"""
    V, _, W, n = full(p); q = copy.copy(p); q.V = V[k]; q.W = {a: v[k] for a, v in W.items()}; l = getattr(p, "lost", None); q.keys = {}
    for a, d in p.keys.items():
        d = np.asarray(d, "f8"); q.keys[a] = (d if l is None else np.r_[d[:n], np.einsum("ij,ijk->ik", l["w"], d[l["at"]])])[k]
    return q


def dense(p):
    """面を減らす前の表示用の部品。色・貼る座標などは、残した点から補間し、材質は同じ塊のいちばん近い面から写す"""
    l = getattr(p, "lost", None)
    if l is None: return p
    V, T, W, n = full(p); q = copy.copy(p); heavy = l["at"][np.arange(len(l["w"])), l["w"].argmax(1)]

    def mix(v):
        v = np.asarray(v)[:n]
        return np.concatenate([v, np.einsum("ij,ij...->i...", l["w"], v.astype("f8")[l["at"]]).astype(v.dtype)]) if v.dtype.kind == "f" else np.concatenate([v, v[heavy]])
    for k, v in vars(p).items():
        if isinstance(v, np.ndarray) and len(v) == len(p.V) and k not in ("T", "mat", "V"): setattr(q, k, mix(v))
    q.V = V.astype(p.V.dtype); q.T = T.astype(p.T.dtype); q.W = W; q.keys = {k: mix(v) for k, v in p.keys.items()}; q.nkeys = {}; q.lost = q.quads = q.weld = None
    if q.N is not None: q.N = q.N / np.maximum(np.linalg.norm(q.N, axis=1), 1e-9)[:, None]
    c = label(T, len(V)); old = np.flatnonzero((p.T < n).all(1)); a, b = c[p.T[old, 0]], c[T[:, 0]]; q.mat = np.zeros(len(T), p.mat.dtype)
    for x in np.unique(b):
        j = np.flatnonzero(b == x); i = old[a == x]
        if len(i): q.mat[j] = p.mat[i[cKDTree(p.V[p.T[i]].mean(1)).query(V[T[j]].mean(1))[1]]]
    return q


class Axis:
    """「外」と「軸に沿った位置」を決める線。chains が None なら腰を通る縦の線"""
    def __init__(s, base, chains=None):
        s.lines = None if chains is None else [np.array([base.rig.H[base.rig.i[n]] for n in c], float) for c in chains]; s.hip = np.array(base.rig.H[base.rig.i["Pelvis"]], float)

    def foot(s, X):
        """いちばん近い軸の (線の番号, 軸の上の点, 軸の向き, 線の始まりからの距離 m)"""
        X = np.asarray(X, float)
        if s.lines is None: up = np.array([0., 0., 1.]); return np.zeros(len(X), int), np.c_[np.tile(s.hip[:2], (len(X), 1)), X[:, 2]], np.tile(up, (len(X), 1)), -X[:, 2]
        best = np.full(len(X), np.inf); o = [np.zeros(len(X), int), np.zeros_like(X), np.zeros_like(X), np.zeros(len(X))]
        for i, L in enumerate(s.lines):
            far = 0.
            for j, (a, b) in enumerate(zip(L, L[1:])):
                d = b - a; m = np.linalg.norm(d); d = d / m; t = (X - a) @ d; t = np.clip(t, 0, np.inf if j == len(L) - 2 else m); c = a + t[:, None] * d; r = np.linalg.norm(X - c, axis=1); k = r < best; best = np.where(k, r, best)
                for v, w in zip(o, (np.full(len(X), i), c, np.tile(d, (len(X), 1)), far + t)): v[k] = w[k]
                far += m
        return tuple(o)

    def outward(s, X): _, c, d, _ = s.foot(X); v = X - c; return v - d * (v * d).sum(1)[:, None]
