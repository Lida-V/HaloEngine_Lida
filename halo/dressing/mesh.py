# Copyright (c) 2026 Lida
"""計算用の1枚布と、体の殻を作る網目の道具。座標は骨格の座標（正面 +X・左 +Y・上 +Z・m）"""
import numpy as np
from scipy.ndimage import map_coordinates
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from ..core.geom import Tree
from ..geo import backend
H = .009      # 距離の格子の間隔 m


def at(S, lo, P): return map_coordinates(S, ((P - lo) / H).T, order=1, mode="nearest")


def edges(T): return T if T.shape[1] == 2 else np.unique(np.sort(np.vstack([T[:, [0, 1]], T[:, [1, 2]], T[:, [2, 0]]]), 1), axis=0)


def compact(V, T): u, i = np.unique(T, return_inverse=True); return V[u], i.reshape(T.shape)


def spread(n, T): e = edges(T); A = coo_matrix((np.ones(2 * len(e)), (np.r_[e[:, 0], e[:, 1]], np.r_[e[:, 1], e[:, 0]])), (n, n)).tocsr(); return A.multiply(1 / np.maximum(np.asarray(A.sum(1)), 1)).tocsr()


def surface(S, lo, n, iso, want, fine=1):
    """距離 iso(点) の面を取り出し、粒のそろった三角にする"""
    igl = backend("igl"); h = H / fine; n = (np.asarray(n) - 1) * fine + 1; g = np.stack(np.meshgrid(*[np.arange(k) for k in n], indexing="ij"), -1) * h + lo; F = (S if fine == 1 else at(S, lo, g.reshape(-1, 3)).reshape(n)) - iso(g); O = np.transpose(F, (2, 1, 0)).ravel(); GV = np.transpose(g, (2, 1, 0, 3)).reshape(-1, 3)
    V, T = igl.marching_cubes(O, GV, int(n[0]), int(n[1]), int(n[2]), 0.)[:2]
    V, T = biggest(V, T); D = np.stack(np.gradient(F, h), -1)
    def onto(V, r=3):
        for _ in range(r): A_ = lambda B: map_coordinates(B, ((V - lo) / h).T, order=1, mode='nearest'); q = A_(F); d = np.stack([A_(D[..., k]) for k in range(3)], 1); V = V - d * (q / np.maximum((d * d).sum(1), .1))[:, None]
        return V
    for k in range(2):
        A = spread(len(V), T)
        for _ in range(4): V = onto(V + .6 * (A @ V - V), 1)
        if not k and len(T) > want: V, T = igl.decimate(V, T.astype("i8"), int(want), False)[:2]
    V = onto(V); a = V[T]; vol = np.einsum("ij,ij->i", a[:, 0], np.cross(a[:, 1], a[:, 2])).sum(); return V, T if vol > 0 else T[:, ::-1]


def biggest(V, T):
    c = connected_components(spread(len(V), T))[1]; k = np.bincount(c).argmax(); return compact(V, T[c[T[:, 0]] == k])


def tidy(V, T, least=.0055):
    """短い辺をまとめ、細長い三角をなくす。縁の点は縁の上に残す"""
    from collections import Counter
    for _ in range(12):
        e = edges(T); l = np.linalg.norm(V[e[:, 0]] - V[e[:, 1]], axis=1); c = Counter(map(tuple, np.sort(np.vstack([T[:, [0, 1]], T[:, [1, 2]], T[:, [2, 0]]]), 1))); rim = np.zeros(len(V), bool); one = np.array([k for k, v in c.items() if v == 1]); rim[one.ravel()] = True; onrim = {tuple(k) for k in one}
        N = [set() for _ in V]; [(N[a].add(d), N[d].add(a)) for a, d in e]; used = np.zeros(len(V), bool); to = np.arange(len(V)); V = V.copy(); did = 0
        for k in np.argsort(l):
            if l[k] > least: break
            a, d = e[k]
            if used[a] or used[d] or (rim[a] and rim[d] and (a, d) not in onrim) or len(N[a] & N[d]) != c[(a, d)]: continue
            V[a] = V[a] if rim[a] and not rim[d] else V[d] if rim[d] and not rim[a] else (V[a] + V[d]) / 2; to[d] = a; used[list(N[a] | N[d])] = True; did += 1
        T = to[T]; T = T[(T[:, 0] != T[:, 1]) & (T[:, 1] != T[:, 2]) & (T[:, 2] != T[:, 0])]; V, T = compact(V, T)
        if not did: break
    # 平たい三角は、いちばん長い辺を隣と入れ替える
    for _ in range(4):
        a = V[T]; L = np.stack([np.linalg.norm(a[:, (i + 1) % 3] - a[:, (i + 2) % 3], axis=1) for i in range(3)], 1); A = np.linalg.norm(np.cross(a[:, 1] - a[:, 0], a[:, 2] - a[:, 0]), axis=1) / 2; q = 4 * 3**.5 * A / (L * L).sum(1); E = {}
        for f, t in enumerate(T):
            for i in range(3): E.setdefault(tuple(sorted((t[(i + 1) % 3], t[(i + 2) % 3]))), []).append((f, i))
        done = set(); T = T.copy(); did = 0
        for f in np.argsort(q):
            if q[f] > .35: break
            if f in done: continue
            i = int(L[f].argmax()); h = E[tuple(sorted((T[f][(i + 1) % 3], T[f][(i + 2) % 3])))]
            if len(h) != 2 or any(x in done for x, _ in h): continue
            (o, j) = h[0] if h[0][0] != f else h[1]; p, x, y, r = T[f][i], T[f][(i + 1) % 3], T[f][(i + 2) % 3], T[o][j]; n = [[p, x, r], [p, r, y]]
            if tuple(sorted((p, r))) in E: continue
            m = [np.cross(V[k[1]] - V[k[0]], V[k[2]] - V[k[0]]) for k in n]; w = np.cross(V[x] - V[p], V[y] - V[p]) + np.cross(V[y] - V[r], V[x] - V[r])
            if min(m[0] @ w, m[1] @ w) <= 0: continue
            T[f], T[o] = n; done |= {f, o}; did += 1
        if not did: break
    # 縁の平たい三角（いちばん長い辺が縁）は外す。計算の歩幅が、この1枚に縛られる
    for _ in range(6):
        a = V[T]; L = np.stack([np.linalg.norm(a[:, (i + 1) % 3] - a[:, (i + 2) % 3], axis=1) for i in range(3)], 1); A = np.linalg.norm(np.cross(a[:, 1] - a[:, 0], a[:, 2] - a[:, 0]), axis=1) / 2; q = 4 * 3**.5 * A / (L * L).sum(1)
        E = np.sort(np.stack([T[:, [1, 2]], T[:, [2, 0]], T[:, [0, 1]]], 1), 2); u, inv, n = np.unique(E.reshape(-1, 2), axis=0, return_inverse=True, return_counts=True); lone = (n[inv.ravel()] == 1).reshape(-1, 3); bad = (q < .3) & lone[np.arange(len(T)), L.argmax(1)]
        if not bad.any(): break
        V, T = biggest(V, T[~bad])
    return V, T


def quality(V, T): a = V[T]; l = np.stack([np.linalg.norm(a[:, i] - a[:, i - 1], axis=1) for i in range(3)], 1); A = np.linalg.norm(np.cross(a[:, 1] - a[:, 0], a[:, 2] - a[:, 0]), axis=1) / 2; q = 4 * 3**.5 * A / (l * l).sum(1); return dict(点=len(V), 面=len(T), 辺mm=[round(float(x) * 1e3, 1) for x in np.percentile(l, (0, 50, 100))], 形の最小=round(float(q.min()), 3))


def weld(V, T, tol=5e-5):
    _, f, i = np.unique(np.round(V / tol).astype(int), axis=0, return_index=True, return_inverse=True); T = i.ravel()[T]; T = T[(T[:, 0] != T[:, 1]) & (T[:, 1] != T[:, 2]) & (T[:, 2] != T[:, 0])]; return compact(V[f], T)


def manifold(V, T):
    """3枚以上が集まる辺は、小さい面から外す"""
    for _ in range(8):
        E = np.sort(np.stack([T[:, [0, 1]], T[:, [1, 2]], T[:, [2, 0]]], 1), 2); u, i, c = np.unique(E.reshape(-1, 2), axis=0, return_inverse=True, return_counts=True); bad = (c[i.ravel()] > 2).reshape(-1, 3).any(1)
        if not bad.any(): break
        a = V[T]; A = np.linalg.norm(np.cross(a[:, 1] - a[:, 0], a[:, 2] - a[:, 0]), axis=1); k = np.flatnonzero(bad); T = np.delete(T, k[np.argsort(A[k])[:max(1, len(k) // 3)]], 0)
    return compact(V, T)


def even(V, T, long=.017, short=.007):
    """長い辺を割り、短い辺をまとめて、粒をそろえる。点は元の面の上"""
    for _ in range(60):
        E = np.sort(np.stack([T[:, [1, 2]], T[:, [2, 0]], T[:, [0, 1]]], 1), 2); u, i = np.unique(E.reshape(-1, 2), axis=0, return_inverse=True); i = i.reshape(-1, 3); l = np.linalg.norm(V[u[:, 0]] - V[u[:, 1]], axis=1) + np.arange(len(u)) * 1e-12; b = i[np.arange(len(T)), l[i].argmax(1)]      # 三角ごとの、いちばん長い辺
        n = np.bincount(i.ravel(), minlength=len(u)); top = np.bincount(b, minlength=len(u)); go = (l > long) & (top == n)
        if not go.any(): break
        new = np.full(len(u), -1); new[go] = np.arange(go.sum()) + len(V); V = np.vstack([V, (V[u[go, 0]] + V[u[go, 1]]) / 2]); f = np.flatnonzero(go[b]); j = l[i[f]].argmax(1); p, q, r = T[f, j], T[f, (j + 1) % 3], T[f, (j + 2) % 3]; m = new[b[f]]; T = np.vstack([np.delete(T, f, 0), np.c_[p, q, m], np.c_[p, m, r]])
    return manifold(*tidy(V, T, short))


def bary(V, T, P):
    """点 P のいちばん近い面 → (面の番号, 重み (k,3), 距離)"""
    q, f = Tree(V, T).near(P); a, b, c = (V[T[f, k]] for k in range(3)); u, v, w = b - a, c - a, q - a; uu, uv, vv, wu, wv = ((x * y).sum(1) for x, y in ((u, u), (u, v), (v, v), (w, u), (w, v))); D = np.maximum(uu * vv - uv * uv, 1e-18); s, t = (vv * wu - uv * wv) / D, (uu * wv - uv * wu) / D; B = np.clip(np.c_[1 - s - t, s, t], 0, 1); return f, B / B.sum(1, keepdims=True), np.linalg.norm(P - q, axis=1)


def rim(T): e = np.sort(np.vstack([T[:, [0, 1]], T[:, [1, 2]], T[:, [2, 0]]]), 1); u, c = np.unique(e, axis=0, return_counts=True); return np.unique(u[c == 1])


def outer(p):
    """表と裏のある服から、外を向いた面だけ（肌の面を外した所を、服の表で埋めるため）"""
    V = np.asarray(p.V, float); a = V[p.T]; N = np.cross(a[:, 1] - a[:, 0], a[:, 2] - a[:, 0]); L = np.linalg.norm(N, axis=1); N = N / np.maximum(L, 1e-12)[:, None] + 0.; t, f = Tree(V, p.T).ray(a.mean(1) + N * 2e-4, N); return p.T[(L > 1e-12) & ~(t < .3)]


def chunks(n, T): return connected_components(coo_matrix((np.ones(3 * len(T)), (T.ravel(), np.roll(T, 1, 1).ravel())), shape=(n, n)), False)[1]


def normals_of(V, T): a = V[T]; f = np.cross(a[:, 1] - a[:, 0], a[:, 2] - a[:, 0]); n = np.zeros_like(V); [np.add.at(n, T[:, k], f) for k in range(3)]; return n / (np.linalg.norm(n, axis=1)[:, None] + 1e-15)


def crossing(V,T,P,e,own=False):
    """辺 e が面 T を通る数。自分どうしは、点を共有する面を除く"""
    a,b=P[e[:,0]],P[e[:,1]]; d=b-a; L=np.linalg.norm(d,axis=1); d=d/np.maximum(L,1e-9)[:,None]+0.
    r=Tree(V,T).ray(a+d*1e-6,d); t,f=(r[0],r[1]) if isinstance(r,tuple) else (r["t"],r["f"]); hit=(f>=0)&(t<L-2e-6)
    if own: hit&=~((T[np.maximum(f,0)]==e[:,[0]]).any(1)|(T[np.maximum(f,0)]==e[:,[1]]).any(1))
    return int(hit.sum())
