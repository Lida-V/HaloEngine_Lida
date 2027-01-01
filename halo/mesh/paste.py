# Copyright (c) 2026 Lida
"""画像の貼り違い。小さな面の3つの角が、画像の離れた場所を指していて、広い範囲の絵が縮んで写る所（黒い細かい模様に見える）。

    wrong(p)  → 貼り違いの面（真偽）
    mend(p)   → (点の番号, 新しい画像の位置)。面・点の数・ほかの面の絵は変えない
直し方は、同じ場所にある隣の面の点の位置を借りる → 無ければ、隣の面の絵を辺で折り返す。貼り違いの面だけが使う点を動かし、ほかの面も使う点は動かさない"""
from itertools import product
import numpy as np

TIMES = 8.            # まわりの面の細かさの何倍から貼り違いとみなすか
WIDE = .015           # 画像の幅に対する、面が写す幅の下限。これより小さい面は、ずれても見分けられない
LEAN = 4.             # 面の中で、辺ごとの細かさがこれだけ違う（1つの角だけが遠くを指す）。全体を細かく写した面は、わざとなので数えない
FIT = 3.              # 借りる位置の細かさが、まわりの何倍までなら採るか
MOST = 6              # 1つの角で試す位置の数
OFF = .12             # まわりの面に無い色とみなす差（0〜1、いちばん違う色で見る）
SAME = 1.             # 写している絵が本来ある場所まで、面のいちばん長い辺のこの倍までなら、すぐ隣と同じ絵とみなして数えない
PART = .03            # そういう色が、面のこの割合より多く写れば貼り違い


def _edges(X, T): return np.stack([np.linalg.norm(X[T[:, (k + 1) % 3]] - X[T[:, k]], axis=1) for k in range(3)], 1)


def _spots(p):
    """点ごとの場所の番号（画像の継ぎ目で分かれた点を1つと数える）"""
    return np.unique(np.round(np.asarray(p.V, float) / 1e-5).astype(np.int64), axis=0, return_inverse=True)[1].ravel()


def _around(g, T, d, skip):
    """面ごとの、まわりの面（場所を1つでも共有する面）の細かさの中央値。まわりが無ければ全体の中央値"""
    from scipy.sparse import csr_matrix
    n = len(T); A = csr_matrix((np.ones(3 * n), (np.repeat(np.arange(n), 3), g[T].ravel())), (n, g.max() + 1)); B = (A @ A.T).tocsr(); all_ = np.median(d[~skip]) if (~skip).any() else np.median(d); out = np.full(n, all_)
    for i in range(n):
        j = B.indices[B.indptr[i]:B.indptr[i + 1]]; j = j[(j != i) & ~skip[j]]
        if len(j): out[i] = np.median(d[j])
    return out


def _usable(p):
    u = p.uv
    if u is None or not len(p.T) or np.shape(u) != (len(p.V), 2): return np.zeros(len(p.T), bool)
    pic = np.array([getattr(m, "texture", None) is not None for m in p.mats]); return pic[p.mat]


def _measure(p):
    """→ (貼り違いの面, まわりの細かさ, 場所の番号)。細かさは、面のいちばん長い辺が画像で写す幅 ÷ 実際の長さ m"""
    use = _usable(p); no = np.zeros(len(p.T), bool)
    if not use.any(): return no, None, None
    V, uv = np.asarray(p.V, float), np.asarray(p.uv, float); L, l = _edges(V, p.T), _edges(uv, p.T); a, u = L.max(1), l.max(1); d = u / np.maximum(a, 1e-5)
    r = l / np.maximum(L, 1e-5); lean = r.max(1) > LEAN * r.min(1)
    bad = use & lean & (u > WIDE) & (d > TIMES * np.median(d[use]))
    if not bad.any(): return no, None, None
    g = _spots(p); near = np.flatnonzero(np.isin(g[p.T], g[p.T[bad]]).any(1)); q = _around(g, p.T[near], d[near], bad[near]); w = np.zeros(len(p.T)); w[near] = q; bad &= d > TIMES * w
    seen = np.zeros(len(bad), bool); seen[[f for f in np.flatnonzero(bad) if _strange(p, uv, f, g, near, u)]] = True
    seen[seen] = _apart(p, V, uv, np.flatnonzero(seen), bad, g, a) > SAME
    for f in np.flatnonzero(bad & ~seen):       # 四角の片割れ。片方だけ直すと食い違うので一緒に数える
        if (np.isin(p.T[seen], p.T[f]).sum(1) > 1).any(): seen[f] = True
    return seen, w, g


def _inside(n=400):
    """面の中で色を読む場所。そろった間隔だと、縞の間をすり抜けるので、ばらばらに置く"""
    k = np.arange(1, n + 1); a, b = k * .7548776662 % 1, k * .5698402910 % 1; s = np.sqrt(a); return np.c_[1 - s, s * (1 - b), s * b]


_IN = _inside()


def _colors(p, uv, f):
    x = np.asarray(p.mats[p.mat[f]].texture); h, w = x.shape[:2]; q = _IN @ uv[p.T[f]]; q = q - np.floor(q)
    c = x[np.minimum((q[:, 1] * h).astype(int), h - 1), np.minimum((q[:, 0] * w).astype(int), w - 1)].astype(float); c = c / 255. if x.dtype == np.uint8 else c; return c if c.ndim == 2 else c[:, None]


def _strange(p, uv, f, g, near, u):
    """面 f に、まわりの正しい面には無い色が写るか。無地の所を広く指すだけの面は、見た目が変わらないので数えない"""
    j = near[np.isin(g[p.T[near]], g[p.T[f]]).any(1)]; j = [h for h in j if h != f and p.mat[h] == p.mat[f] and u[h] < u[f] / 3]
    a = _colors(p, uv, f)
    if not j: return bool(np.ptp(a, axis=0).max() > 2 * OFF)
    b = np.concatenate([_colors(p, uv, h)[::8] for h in j[:24]]); return bool((np.abs(a[:, None] - b[None]).max(2).min(1) > OFF).mean() > PART)


def _apart(p, V, uv, F, bad, g, a):
    """面 F ごとに、写している絵が本来ある場所（同じ絵を写す、つながった正しい面の上）までの平均の距離 ÷ 面のいちばん長い辺。
    毛先の裏を1枚でふさいだ面や、薄い布の縁は、狭い所に広い範囲の絵を写すが、すぐ隣の表の面と同じ絵なので 1 より小さい。貼り違いは、離れた場所の絵を写す"""
    from scipy.sparse import csr_matrix
    from scipy.sparse.csgraph import connected_components
    from ..core.geom import Tree
    T, G = p.T, g[p.T]; n = g.max() + 1; own = connected_components(csr_matrix((np.ones(2 * len(G)), (G[:, [0, 1]].ravel("F"), G[:, [1, 2]].ravel("F"))), (n, n)), directed=False)[1][G[:, 0]]
    d = uv[T]; e, f = d[:, 1] - d[:, 0], d[:, 2] - d[:, 0]; fair = ~bad & (np.abs(e[:, 0] * f[:, 1] - e[:, 1] * f[:, 0]) > 1e-10); out = np.full(len(F), np.inf); q = _IN[:60]
    for k in {(own[z], p.mat[z]) for z in F}:
        i = np.flatnonzero((own[F] == k[0]) & (p.mat[F] == k[1])); h = np.flatnonzero((own == k[0]) & (p.mat == k[1]) & fair)
        if not len(h): continue
        M = np.einsum("sk,tkd->tsd", q, uv[T[F[i]]]).reshape(-1, 2); m, j = Tree(np.c_[uv, np.zeros(len(uv))], T[h]).near(np.c_[M, np.zeros(len(M))]); t = T[h[j]]; x, y, w = e[h[j]], f[h[j]], m[:, :2] - uv[t[:, 0]]
        det = x[:, 0] * y[:, 1] - x[:, 1] * y[:, 0]; r, s = (w[:, 0] * y[:, 1] - w[:, 1] * y[:, 0]) / det, (x[:, 0] * w[:, 1] - x[:, 1] * w[:, 0]) / det
        Y = V[t[:, 0]] * (1 - r - s)[:, None] + V[t[:, 1]] * r[:, None] + V[t[:, 2]] * s[:, None]; X = np.einsum("sk,tkd->tsd", q, V[T[F[i]]]).reshape(-1, 3)
        out[i] = np.linalg.norm(X - Y, axis=1).reshape(len(i), -1).mean(1) / a[F[i]]
    return out


def wrong(p): return _measure(p)[0]


def mend(p):
    """→ (点の番号 (n,), 画像の位置 (n,2))。直せない面は、そのまま残す"""
    bad, w, g = _measure(p)
    if not bad.any(): return np.zeros(0, int), np.zeros((0, 2))
    V, T, uv = np.asarray(p.V, float), p.T, np.array(p.uv, float); fixed = np.zeros(len(V), bool); fixed[T[~bad]] = True; moved = np.zeros(len(V), bool); left = set(np.flatnonzero(bad).tolist()); good = ~bad
    at = {}
    for f in np.flatnonzero(np.isin(g[T], g[T[bad]]).any(1)):
        for v in T[f]: at.setdefault(int(g[v]), set()).add(int(f))
    side = lambda f, i, j: next((h for h in at[int(g[T[f, i]])] & at[int(g[T[f, j]])] if h != f and good[h] and p.mat[h] == p.mat[f]), None)
    while left:
        best = None
        for f in sorted(left):
            t = T[f]; L = _edges(V, t[None])[0]; free = ~fixed[t]
            if not free.any(): continue
            own = [[uv[v]] if fixed[v] else _borrow(p, uv, T, at, good, g, v, f) for v in t]
            for c in product(*own):
                c = np.array(c); d = np.array([np.linalg.norm(c[(k + 1) % 3] - c[k]) for k in range(3)]); r = np.log(np.maximum(d, 1e-7) / np.maximum(L * w[f], 1e-7)); e = float(np.abs(r).max())
                if e < np.log(FIT) and (best is None or e < best[0]): best = (e, f, c)
            if best is not None and best[1] == f: continue
            for k in range(3):                      # 隣の面の絵を、共有する辺で折り返す
                h = side(f, k, (k + 1) % 3)
                if h is None: continue
                c = _fold(V, uv, T[h], g, t, k)
                if c is None or any(fixed[v] and np.linalg.norm(uv[v] - c[i]) > 1e-4 for i, v in enumerate(t)): continue
                d = np.array([np.linalg.norm(c[(q + 1) % 3] - c[q]) for q in range(3)]); e = 10 + float(np.abs(np.log(np.maximum(d, 1e-7) / np.maximum(L * w[f], 1e-7))).max())
                if best is None or e < best[0]: best = (e, f, c)
        if best is None: break
        _, f, c = best; t = T[f]; k = ~fixed[t]; uv[t[k]] = c[k]; moved[t[k]] = fixed[t] = True; left.discard(f); good[f] = True
    i = np.flatnonzero(moved & (np.abs(uv - np.asarray(p.uv, float)).max(1) > 1e-7)); return i, uv[i]


def _borrow(p, uv, T, at, good, g, v, f):
    """点 v と同じ場所にある、正しい面の点の画像の位置（同じ材質だけ）"""
    out = []
    for h in sorted(at[int(g[v])]):
        if h == f or not good[h] or p.mat[h] != p.mat[f]: continue
        x = uv[T[h][g[T[h]] == g[v]][0]]
        if not any(np.abs(x - y).max() < 1e-5 for y in out): out.append(x)
    return out[:MOST]


def _fold(V, uv, h, g, t, k):
    """面 t の画像の位置を、辺 k で接する面 h の絵を折り返して決める。写す所は、必ず面 h の三角の中に収まる"""
    a, b, c = t[k], t[(k + 1) % 3], t[(k + 2) % 3]; i, j = (int(np.flatnonzero(g[h] == g[x])[0]) for x in (a, b)); o = 3 - i - j
    if i == j: return None
    A, B, O = uv[h[i]], uv[h[j]], uv[h[o]]; e = V[b] - V[a]; l = e @ e
    if l < 1e-14: return None
    s = ((V[c] - V[a]) @ e) / l; so = ((V[h[o]] - V[a]) @ e) / l; ho = np.linalg.norm(V[h[o]] - V[a] - so * e); r = np.linalg.norm(V[c] - V[a] - s * e) / max(ho, 1e-9)
    y = np.clip(r, 0, .95); x = np.clip(s - y * so, 0, 1 - y); out = np.zeros((3, 2)); out[k], out[(k + 1) % 3], out[(k + 2) % 3] = A, B, A + x * (B - A) + y * (O - A); return out
