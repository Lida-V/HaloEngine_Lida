# Copyright (c) 2026 Lida
"""1つの部品の三角を減らす。残す点は元の点のまま（位置・骨・補正・色・貼り絵は1つも変えない）。

表と裏が向かい合う薄い板（羽根・花びら）は、表だけを減らし、裏は表と同じ割り方を写す。別々に減らすと、反った所で裏が表へ抜けて、裏の色の斑点が出る（2027-01-01、羽で出た）。"""
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree
from ..core.geom import Tree, normals, unit
from ..geo import lod
from .sort import groups, pieces
TURN, COLOR, TEXEL, INK, WEIGHT = 12., .05, 2., .15, .05      # 形のずれの上限と同じ重さで数える、面の向き（度）・色・貼り絵の画素・線の太さ・骨の割合のずれ
HOLD = 12.          # 上の量を守る強さ。減らす道具は面の広さでならして数えるので、1 のままだと細い所の向きと色が消える（冠の向きが中央で 11 度、花の色の濃淡がなくなった）
BODY = "Pose", "AFXF_Design", "AFXF_High", "AFXF_Low"      # 表情ではない動き（姿勢の補正と、向きの補正）
FULL = .06          # この大きさ（m）より小さい塊は、寄って見る物なので、ずれの上限を下げる


def mates(p, c=None, far=.006):
    """点ごとの、板の反対側の点（無ければ -1）。向きが反対で、互いにいちばん近い点"""
    V, T = np.asarray(p.V, float), np.asarray(p.T); n = len(V); g = groups(V); N = facing(p, g); used = np.zeros(n, bool); used[T] = True; i = np.flatnonzero(used); K = cKDTree(V[i]); mate = np.full(n, -1); best = np.full(n, np.inf)
    d, j = K.query(V[i], min(24, len(i)), distance_upper_bound=far, workers=4); ok = np.isfinite(d); j = np.where(ok, i[np.minimum(j, len(i) - 1)], i[:, None]); back = ok & ((N[i][:, None] * N[j]).sum(2) < -.3) & (j != i[:, None]); e = V[j] - V[i][:, None]
    cost = np.where(back, d + .6 * np.linalg.norm(e - (e * N[i][:, None]).sum(2)[..., None] * N[i][:, None], axis=2), np.inf); k = cost.argmin(1); hit = np.isfinite(cost[np.arange(len(i)), k]); mate[i[hit]] = j[np.arange(len(i)), k][hit]
    h = len(i) // 2      # 表の点の次に、同じ数の裏の点が並ぶ作り（羽根・花びら）は、並びの方が確か
    if c is not None:
        o = np.argsort(c[i], kind="stable"); u = i[o]
        for q in np.split(u, np.flatnonzero(np.diff(c[u])) + 1):
            h = len(q) // 2
            if len(q) % 2 == 0 and h > 2 and np.linalg.norm(V[q[:h]] - V[q[h:]], axis=1).max() < far and np.median((N[q[:h]] * N[q[h:]]).sum(1)) < -.5: mate[q] = np.r_[q[h:], q[:h]]
    both = lambda: mate.__setitem__((mate < 0) | (mate[np.maximum(mate, 0)] != np.arange(n)), -1); both(); E = np.concatenate([T[:, [0, 1]], T[:, [1, 2]], T[:, [2, 0]]]); A = coo_matrix((np.ones(2 * len(E), np.float32), (np.r_[E[:, 0], E[:, 1]], np.r_[E[:, 1], E[:, 0]])), shape=(n, n)).tocsr()
    for _ in range(4):      # 縁では面の向きが寝て、近さと向きだけでは決まらない。組の決まった隣どうしの、まだ決まっていない隣を組にする
        k = np.flatnonzero(mate >= 0); lone = used & (mate < 0)
        if not lone.any() or not len(k): break
        q = (A[:, k] @ A[mate[k]]).tocoo(); u, x = q.row, q.col; z = lone[u] & lone[x] & (u != x); u, x = u[z], x[z]; d = np.linalg.norm(V[u] - V[x], axis=1); z = d < far; u, x, d = u[z], x[z], d[z]
        if not len(u): break
        o = np.lexsort((d, u)); u, x = u[o], x[o]; z = np.r_[True, u[1:] != u[:-1]]; mate[u[z]] = x[z]; was = len(k); both()
        if (mate >= 0).sum() == was: break
    return mate


def twins(p, c, mate, skip):
    """縁が丸めてあるなど、全体は板の形でなくても、中が「表と裏で同じ割り方」の布 → 面ごとの (表か, 裏の面の番号)。skip 板として扱う面"""
    T = np.asarray(p.T, np.int64); key = lambda F: np.sort(F, 1) @ np.array([1 << 42, 1 << 21, 1]); no = np.zeros(len(T), bool), np.full(len(T), -1); i = np.flatnonzero((mate[T] >= 0).all(1) & ~skip)
    if len(i) < 20: return no
    mat = np.asarray(p.mat, int); k = key(T); o = np.argsort(k); j = o[np.minimum(np.searchsorted(k[o], z := key(mate[T[i]])), len(T) - 1)]; hit = (k[j] == z) & (j != i) & (mat[i] != mat[j]);      # 表と裏が同じ材質なら、別々に減らしても抜けた裏の色は見えない
    i, j = i[hit], j[hit]
    if len(i) < 20: return no
    twin = no[1]; twin[i] = j; F = T[i]; lab = connected_components(coo_matrix((np.ones(2 * len(F)), (F[:, [0, 1]].ravel(), F[:, [1, 2]].ravel())), shape=(len(p.V),) * 2), False)[1]; a, b = lab[F[:, 0]], lab[T[j][:, 0]]; front = no[0]
    for x in np.unique(a):
        q = a == x; z = np.unique(b[q])
        if len(z) == 1 and x < z[0] and all(len(np.unique(mat[j[q & (mat[i] == m)]])) == 1 for m in np.unique(mat[i[q]])): front[i[q]] = True      # 裏の色が1つに決まる所だけ
    return front, twin


def halves(p, c=None, far=.006, mate=None):
    """表と裏が向かい合う薄い板を見つける → 点ごとの相手（板でなければ -1）と、表の点か。
    相手どうしを結ぶ面（縁）を外したとき、表の縁と裏の縁が同じ並びになる所だけを板とみなす"""
    V, T = np.asarray(p.V, float), np.asarray(p.T); n = len(V); mate = mates(p, c, far) if mate is None else mate
    m = mate[T]; side = ((m[:, :, None] == T[:, None]) & (m[:, :, None] >= 0)).any((1, 2)); rest = np.flatnonzero(~side & (m >= 0).all(1)); front = np.zeros(n, bool); fine = np.zeros(n, bool)
    if not len(rest): return np.full(n, -1), front
    F = T[rest]; lab = connected_components(coo_matrix((np.ones(2 * len(F)), (F[:, [0, 1]].ravel(), F[:, [1, 2]].ravel())), shape=(n, n)), False)[1]; pair = {}
    first = np.unique(lab[F[:, 0]], return_index=True)
    for a, x in zip(*first): pair[int(a)] = int(lab[mate[F[x, 0]]])
    where = {int(a): np.flatnonzero(lab[F[:, 0]] == a) for a in first[0]} if len(first[0]) < 400 else None; order = np.argsort(lab[F[:, 0]], kind="stable"); cuts = np.split(order, np.flatnonzero(np.diff(lab[F[order, 0]])) + 1) if where is None else None
    if where is None: where = {int(lab[F[q[0], 0]]): q for q in cuts}
    bad = np.zeros(n, bool); bad[T[(m < 0).any(1)]] = True; done = set()
    for a, z in pair.items():
        if a in done or z == a or pair.get(z) != a: continue
        done |= {a, z}; A, B = F[where[a]], F[where[z]]; va = np.unique(A); vb = np.unique(B)
        if len(va) != len(vb) or not np.array_equal(np.sort(mate[va]), vb) or bad[va].any() or bad[vb].any(): continue
        ra, rb = rim(A), mate[rim(B)]
        if len(ra) != len(rb) or {tuple(sorted(e)) for e in ra.tolist()} != {tuple(sorted(e)) for e in rb.tolist()}: continue
        fine[va] = fine[vb] = True; front[va] = True
    return np.where(fine, mate, -1), front


def sides(p, c):
    """faces へ渡す、表と裏の調べ → (相手, 表か, 板でない所も含めた相手)"""
    raw = mates(p, c); return (*halves(p, c, mate=raw), raw)


def paired(p, c, mate=None, front=None):
    """元の面。板の裏は、表と同じ割り方に写した物（ずれを比べる相手）"""
    if mate is None: mate, front = halves(p, c)
    T = np.asarray(p.T, np.int64); s = (mate[T] >= 0).all(1); top = front[T].all(1); low = s & ~front[T].any(1); return np.concatenate([T[~low], mate[T[top][:, ::-1]]]) if low.any() else T


def ways(p, tol, soft, most=18):
    """点の動き方（骨の割合・表情・補正）を、少ない数の列にまとめる。列の差が 1 で、許せるずれと同じ"""
    B = [np.asarray(v, float)[:, None] / WEIGHT for v in p.W.values() if np.ptp(np.asarray(v)[soft]) > WEIGHT] + [np.asarray(v, float) / (tol * 2) for v in p.keys.values() if np.abs(np.asarray(v)[soft]).max() > tol]
    if not B: return None
    B = np.concatenate(B, 1); B = B - B[soft].mean(0)
    if B.shape[1] <= most: return B
    e, U = np.linalg.eigh(B[soft].T @ B[soft]); return B @ U[:, ::-1][:, :most]


def rim(T):
    """縁の辺（面の向きのまま）"""
    E = np.concatenate([T[:, [0, 1]], T[:, [1, 2]], T[:, [2, 0]]]).astype(np.int64)
    if not len(E): return E
    k = int(E.max()) + 1; one, back = E[:, 0] * k + E[:, 1], E[:, 1] * k + E[:, 0]; return E[~np.isin(one, back)]


def facing(p, g): return np.asarray(p.N, float) if p.N is not None else normals(np.asarray(p.V, float), p.T, g)


def _call(X, A, w, T, own, tol, size, even=False, least=4, fix=None):
    """meshoptimizer。ずれの上限 tol（m）まで減らす。even 三角の形をそろえる（曲がる物。減る量は半分ほどになる）"""
    fn = lod._function(); O, M = [], []; lock = np.zeros(len(X), bool); seen = lock.copy()
    for k in np.unique(own): i = np.unique(T[own == k]); lock[i] |= seen[i]; seen[i] = True      # 材質の境は動かさない
    if fix is not None: lock |= fix
    lock = np.ascontiguousarray(lock)
    for k in np.unique(own):
        src = np.ascontiguousarray(T[own == k], np.uint32); d = np.empty_like(src)
        n = fn(d.ctypes.data, src.ctypes.data, src.size, X.ctypes.data, len(X), 12, A.ctypes.data, A.shape[1] * 4, w.ctypes.data, len(w), lock.ctypes.data, 3 * max(4, int(least * len(src) / len(T))), tol / size, (64 if even else 0) | (1 if fix is not None else 0), None); O.append(d.reshape(-1)[:n].reshape(-1, 3).astype(np.int64)); M.append(np.full(n // 3, k))
    return np.concatenate(O), np.concatenate(M)


def limits(p, c, tol):
    """塊ごとのずれの上限（m）。小さい塊ほど小さくする"""
    m = int(c.max()) + 1; hi, lo = np.full((m, 3), -9.), np.full((m, 3), 9.); np.maximum.at(hi, c, p.V); np.minimum.at(lo, c, p.V); return tol * np.clip(np.sqrt(np.linalg.norm(hi - lo, axis=1) / FULL), .35, 1.)


def copies(b, far=.0012):
    """ほかの部品の面を、同じ割り方のまま少しずらして写した部品（照れたときに浮き出る赤みなど）→ {部品: (元の部品, 点ごとの元の点)}"""
    out = {}; big = [(n, p) for n, p in b.parts.items() if len(p.T) > 2000 and not n.startswith("影の")]
    for n, p in b.parts.items():
        if len(p.T) < 100 or n.startswith("影の"): continue
        for h, q in big:
            if h == n or len(q.T) < len(p.T) / 8: continue
            u = np.unique(p.T); w = np.unique(q.T); lo, hi = p.V[u].min(0) - far, p.V[u].max(0) + far; w = w[((q.V[w] > lo) & (q.V[w] < hi)).all(1)]
            if len(w) < 50: continue
            e, i = cKDTree(q.V[w]).query(p.V[u], distance_upper_bound=far, workers=4); ok = np.isfinite(e)
            if ok.mean() < .98: continue
            m = np.full(len(p.V), -1); m[u[ok]] = w[i[ok]]; T = m[p.T]; key = lambda F: np.sort(F, 1) @ np.array([1 << 42, 1 << 21, 1])
            if np.isin(key(T[(T >= 0).all(1)].astype(np.int64)), key(np.asarray(q.T, np.int64))).mean() > .95: out[n] = h, m; break
    return out


def follow(p, m, F):
    """写しの部品 p の面を、減らした元の面 F と同じ割り方にする → (T, mat)。m は点ごとの元の点"""
    c = pieces(p); T, mat = [], []
    for k in np.unique(c[p.T[:, 0]]):
        i = np.flatnonzero((c == k) & (m >= 0)); inv = np.full(int(max(m.max(), F.max())) + 1, -1); inv[m[i]] = i; t = inv[F]; t = t[(t >= 0).all(1)]; T.append(t); mat.append(np.full(len(t), np.asarray(p.mat)[np.argmax(c[p.T[:, 0]] == k)]))
    return np.concatenate(T), np.concatenate(mat)


def above(b, far=.002, twin=None):
    """すぐ上とすぐ下（2mm 以内）に重なる、ほかの部品までのすき間（m）→ {部品: 点ごと。無ければ inf}。銀の線の下の布や、肌の下に隠してある物が、減らした後に顔を出さないように使う。twin は copies の結果（一緒に減らすので数えない）"""
    from ..core.geom import Tree
    L = [(n, p) for n, p in b.parts.items() if len(p.T) and not n.startswith("影の")]; o, V, T, who = 0, [], [], []
    for i, (n, p) in enumerate(L): V.append(np.asarray(p.V, float)); T.append(np.asarray(p.T) + o); who.append(np.full(len(p.T), i)); o += len(p.V)
    tree = Tree(np.concatenate(V), np.concatenate(T)); who = np.concatenate(who); out = {}
    name = [n for n, _ in L]; twin = copies(b) if twin is None else twin; pair = {(name.index(n), name.index(h)) for n, (h, _) in twin.items()}; pair |= {(y, x) for x, y in pair}
    for i, (n, p) in enumerate(L):
        N = facing(p, groups(p.V)); out[n] = np.full(len(p.V), np.inf); free = np.array([(i, j) not in pair and i != j for j in range(len(L))])
        for s in (1, -1): d, t = tree.ray(np.asarray(p.V, float) + s * N * 2e-6, s * N); hit = np.isfinite(d) & (d < far) & (t >= 0) & free[who[np.maximum(t, 0)]]; out[n] = np.minimum(out[n], np.where(hit, d, np.inf))
    return out


def faces(p, tol, c=None, ok=None, sheet=None, part=None, least=4, hold=1., gap=None, lock=None):
    """減らした面 → (T, mat)。tol ずれの上限 m、c 塊の番号（点ごと）、ok 塊ごとの、動いても形が変わらないか。変わる塊は、骨の割合と表情・補正の動きも守る。
    sheet は sides の結果、part 減らす面だけを選ぶ（面ごとの真偽）、least これより少なくしない、hold 面の向き・色を守る強さに掛ける数、gap 点ごとの、上に重なる物までのすき間（above）、lock 動かさない点（渡すと、減らす面だけで見たときのふちも動かさず、減らした面だけを返す）"""
    g = groups(p.V); c = pieces(p, g) if c is None else c; first = np.unique(g, return_index=True)[1]; X = np.ascontiguousarray(np.asarray(p.V, float)[first][g], np.float32); ok = np.zeros(int(c.max()) + 1, bool) if ok is None else ok
    T, own = p.T.astype(np.int64), np.asarray(p.mat, int); mate, front, raw = sheet or sides(p, c); part = np.ones(len(T), bool) if part is None else part; hard = ok[c[T[:, 0]]]; sheet = (mate[T] >= 0).all(1); top = front[T].all(1); L = limits(p, c, tol)[c[T[:, 0]]]; keep, km = [T[~part]], [own[~part]]; fold, twin = twins(p, c, raw, sheet | ~part); fix = None; tight = np.zeros(len(T), bool)
    if gap is not None:      # 上に物が重なる所は、すき間の 1/3 まで
        q = np.minimum(np.asarray(gap)[T].min(1), np.where(twin >= 0, np.asarray(gap)[T[np.maximum(twin, 0)]].min(1), np.inf)) * .33; tight = q < L
        for k in np.unique(c[T[tight][:, 0]]) if tight.any() else (): i = tight & (c[T[:, 0]] == k); L = np.where(i, np.minimum(L, max(3e-5, np.percentile(q[i], 20))), L)
        if tight.any(): h = np.isin(np.arange(g.max() + 1), g[T[tight]]) & np.isin(np.arange(g.max() + 1), g[T[~tight]]); fix = h[g]
    if fold.any():      # 布：中は表だけを減らして裏へ写す。残りの縁は、裏が抜けないように厚みの 1/3 まで
        two = fold.copy(); two[twin[fold]] = True; h = np.isin(np.arange(g.max() + 1), g[T[two]]) & np.isin(np.arange(g.max() + 1), g[T[~two]]); fix = h[g] | (fix if fix is not None else False); mate = np.where(np.isin(np.arange(len(mate)), T[two]), raw, mate); thick = np.median(np.linalg.norm(p.V[raw[T[fold]]] - p.V[T[fold]], axis=2)); L = np.where(two | (raw[T] < 0).all(1), L, np.minimum(L, thick * .35)); part = part & ~two
    if lock is not None: fix = lock | (fix if fix is not None else False)
    step = np.maximum(1, np.round(L * 1e5)).astype(int)
    size = float(np.ptp(X, axis=0).max()); base = [facing(p, g)]; w0 = [1 / (2 * np.sin(np.radians(TURN) / 2))] * 3; add = lambda v, *l: (base.append(np.asarray(v, float).reshape(len(X), -1)), w0.extend(1 / x for x in l))
    if p.col is not None: add(np.sqrt(np.maximum(np.asarray(p.col)[:, :3], 0)), *[COLOR] * 3)
    pics = [m.texture.shape[:2] for m in p.mats or [] if isinstance(getattr(m, "texture", None), np.ndarray)]
    if p.uv is not None and pics: s = np.max(pics, axis=0); add(np.asarray(p.uv)[:, :2], TEXEL / s[1], TEXEL / s[0])
    if p.ink is not None and np.ptp(p.ink) > .01: add(p.ink, INK)
    faint = len(base) - 1
    if ((part | fold) & ~hard).any():
        w = ways(p, tol, np.unique(T[(part | fold) & ~hard]), 32 - 3 - sum(x.shape[1] for x in base) * 2 + 3)
        if w is not None: add(w, *[1.] * w.shape[1])
    far = np.where(mate[:, None] >= 0, np.concatenate([x[mate] for x in base[1:1 + faint]], 1), 0.) if faint else np.zeros((len(X), 0)); A = np.concatenate(base, 1); back = [*w0[3:3 + far.shape[1]]]
    A = np.ascontiguousarray(np.c_[A, np.where(mate[:, None] >= 0, X[mate] - X, 0), far], np.float32); W = np.asarray(w0, float); back = np.asarray(back, float)      # 板の厚みの変わり方と、裏の色・貼り絵も守る。表だけを見ると、縁へ薄くなる板の裏や、裾の折り返しに見える裏地の陰がずれる
    for thin, firm in ((0, 0), (0, 1), (1, 0), (1, 1)):
        now = part & (sheet == thin) & (hard == firm)
        for t in np.unique(step[now]):      # 同じ上限の塊をまとめて
            i = now & (step == t); t = t * 1e-5
            if thin: i &= top
            if not i.any(): continue
            F, m = _call(X, A, np.asarray(np.r_[W * t * HOLD * hold, [float(thin)] * 3, back * t * HOLD * hold * thin] / size, np.float32), T[i], own[i], t, size, not firm and not thin, least, None if thin and not tight.any() else fix); keep.append(F); km.append(m)
            if thin:
                R = rim(F); a, b = R.T; keep += [mate[F[:, ::-1]], np.c_[b, a, mate[a]], np.c_[b, mate[a], mate[b]]]; km += [m, np.full(len(R), m[0]), np.full(len(R), m[0])]
    if fold.any(): low = np.zeros(len(X), int); low[T[fold]] = own[twin[fold]][:, None]      # 裏の材質は、布の塊ごとに決まる
    for t in np.unique(step[fold]):
        i = fold & (step == t); t = t * 1e-5; F, m = _call(X, A, np.asarray(np.r_[W * t * HOLD * hold, [1.] * 3, back * t * HOLD * hold] / size, np.float32), T[i], own[i], t, size, False, least, fix); keep += [F, mate[F[:, ::-1]]]; km += [m, low[F[:, 0]]]
    if lock is not None: keep, km = keep[1:] or [T[:0]], km[1:] or [own[:0]]      # 分けて減らすときは、減らした面だけを返す
    F, m = np.concatenate(keep), np.concatenate(km); at = lambda T: c[T[:, 0]] * 3 + np.where(front[T].all(1), 0, np.where(front[T].any(1), 1, 2))      # 半透明の物は並び順に描くので、塊と表・縁・裏の順を元のままにする（花の中心が、花びらの下に描かれた）
    first = np.full(3 * int(c.max()) + 3, len(T)); np.minimum.at(first, at(T), np.arange(len(T))); turn = np.full(len(X), len(T)); np.minimum.at(turn, T.ravel(), np.repeat(np.arange(len(T)), 3)); o = np.lexsort((turn[F].max(1), first[at(F)])); return F[o], m[o]      # 塊の中も、元の面の順に近い並びにする


def stacked(p):
    """同じ三角を何枚も重ねてある部品 → (1枚目の面の番号, 重なりの枚数)。無ければ None。線の向きだけを決める、画面に出ない三角に使われている"""
    T = np.asarray(p.T, np.int64); _, i, w = np.unique(np.sort(T, 1) @ np.array([1 << 42, 1 << 21, 1]), return_index=True, return_counts=True); return (np.sort(i), w[np.argsort(i)]) if (w > 1).any() else None


def single(p):
    """重ねた三角を1枚にする（その場で書き換える）→ 減った数。
    重ねた枚数は、面の広さで平均する線の向きへの重みなので、1枚にするかわりに、その三角だけが使う先の点を、枚数と同じ倍率で根元から離す。広さの合計も向きも同じなので、線は変わらない"""
    q = stacked(p)
    if q is None: return 0
    T, mat = np.asarray(p.T), np.asarray(p.mat); i, w = q; n = len(p.V); V = np.asarray(p.V, float).copy(); g = groups(V); shared = np.zeros(g.max() + 1, bool); shared[np.unique(g[T[i[w == 1]]])] = True; F, c = T[i[w > 1]], w[w > 1]; tip = np.zeros(n, bool); u, k = np.unique(g, return_counts=True); alone = k[np.searchsorted(u, g)] == 1; tip[np.unique(F)] = True; tip &= alone & ~shared[g]
    if (tip[F].sum(1) == 0).any(): raise ValueError(f"{p.name} は、重なった三角の先の点がほかの面と共有されているので、1枚にできません")
    a = np.repeat(F, 3, 1).ravel(); b = np.tile(F, 3).ravel(); m = np.repeat(c, 9); z = tip[a] & ~tip[b]; a, b, m = a[z], b[z], m[z]; d = np.linalg.norm(V[a] - V[b], axis=1); o = np.lexsort((d, a)); a, b, m = a[o], b[o], m[o]; z = np.r_[True, a[1:] != a[:-1]]; a, b, m = a[z], b[z], m[z]
    if len(a) != tip.sum(): raise ValueError(f"{p.name} は、重なった三角の根元が決まらないので、1枚にできません")
    X = V.copy(); X[a] = V[b] + (V[a] - V[b]) * m[:, None]
    if p.N is None: p.N = normals(V, p.T, g)
    p.V, p.T, p.mat, p.quads = X, T[i], mat[i], None; return len(T) - len(i)


def remember(p):
    """減らす前の姿を覚える → 覚えた物。布の直しには、減らす前の点の番号で決めてある物（shade/cloth_live.py）があり、減らした後では当てられないため。配列は写さずに指すだけ"""
    import copy
    if not hasattr(p, "source"): s = copy.copy(p); s.kept = np.arange(len(p.V)); p.source = s
    return p.source


def from_source(p, s):
    """減らす前の部品に直しを当てた s を、いまの（減らした）部品 p へ移す → 新しい部品。p が減らしていない部品なら s をそのまま返す"""
    import copy
    a = getattr(p, "source", None)
    if a is None: return s
    k, q = a.kept, copy.copy(p)
    if s.V is not a.V: q.V = np.asarray(s.V)[k]
    if s.N is not a.N or s.N is None: q.N = np.asarray(s.N if s.N is not None else normals(np.asarray(s.V, float), a.T, groups(a.V)))[k]
    if s.W is not a.W: q.W = {n: np.asarray(w)[k] for n, w in s.W.items()}
    return q


def drop(p, T, mat, points=False):
    """部品を、面 T だけにする（その場で書き換える）。使わなくなった点を外し、体の太さ・当たりの測定が変わらないように、外した点の場所を覚える。
    points: 面だけを外し、点は全部残す。揺れる髪は、束の太さと服に当たる点を、この点の散らばりから選ぶ。点を外すと、しゃがみで髪の先が最大 49cm 違う所へ行った"""
    from ..sew import thin
    if p.N is None: p.N = normals(np.asarray(p.V, float), p.T, groups(p.V))      # 陰影は、減らす前の面の向きのまま
    if points:
        p.T, p.mat, p.quads = np.asarray(T, np.asarray(p.T).dtype), np.asarray(mat), None
        for k in ("grid", "cloth", "petals"):      # 全部の面があるときだけ正しい、布の格子
            if hasattr(p, k): delattr(p, k)
        return p
    old = getattr(p, "lost", None); old = old if old and old["n"] == len(p.V) else None
    if old: extra = np.einsum("ij,ijx->ix", old["w"], p.V[old["at"]]) + old["off"], old["W"], old["T"], len(p.V)
    V0, W0, n = p.V, p.W, len(p.V); use = np.unique(T)
    if hasattr(p, "source"): p.source.kept = p.source.kept[use]
    thin.keep(p, np.c_[T, np.full(len(T), -1)], mat); p.quads = None
    if old:      # 前に外した点も、続けて覚えておく
        gone = np.setdiff1d(np.arange(n), use); new = np.empty(n, int); new[use] = np.arange(len(use)); new[gone] = len(use) + np.arange(len(gone)); X, w, F, k = extra; names = set(W0) | set(w); cat = {q: np.r_[np.asarray(W0[q])[gone] if q in W0 else np.zeros(len(gone)), w[q] if q in w else np.zeros(len(X))] for q in names}
        p.lost = thin.lost(p, np.concatenate([V0[gone], X]), cat, np.where(F < n, new[np.minimum(F, n - 1)], F - n + n))
    return p


def off(V, T0, T1, n=8000, V1=None):
    """2つの面のずれ mm（両方向の、95% と最大）"""
    V1 = V if V1 is None else V1; r = np.random.default_rng(1); D = []
    for A, F, B, G in ((V, T0, V1, T1), (V1, T1, V, T0)):
        a = np.linalg.norm(np.cross(A[F[:, 1]] - A[F[:, 0]], A[F[:, 2]] - A[F[:, 0]]), axis=1); k = r.choice(len(F), n, p=a / a.sum()); t = r.random((n, 2)); t = np.where(t.sum(1, keepdims=True) > 1, 1 - t, t); q = (A[F[k]] * np.c_[1 - t.sum(1), t][:, :, None]).sum(1); D.append(np.linalg.norm(Tree(B, G).near(q)[0] - q, axis=1) * 1000)
    D = np.concatenate(D); return float(np.percentile(D, 95)), float(D.max())


def drift(p, T0, T1, n=6000):
    """減らした面での、陰影の向きのずれ（度）と色のずれ（0〜1、見た目の明るさ）→ それぞれ (中央, 95%)。骨や補正の無い、休止の形で比べる"""
    V = np.asarray(p.V, float); N = facing(p, groups(V)); r = np.random.default_rng(1); a = np.linalg.norm(np.cross(V[T0[:, 1]] - V[T0[:, 0]], V[T0[:, 2]] - V[T0[:, 0]]), axis=1); k = r.choice(len(T0), n, p=a / a.sum()); t = r.random((n, 2)); t = np.where(t.sum(1, keepdims=True) > 1, 1 - t, t); w = np.c_[1 - t.sum(1), t]
    q = (V[T0[k]] * w[:, :, None]).sum(1); m = unit((N[T0[k]] * w[:, :, None]).sum(1)); f = unit(np.cross(V[T1[:, 1]] - V[T1[:, 0]], V[T1[:, 2]] - V[T1[:, 0]])); side = unit(np.cross(V[T0[k, 1]] - V[T0[k, 0]], V[T0[k, 2]] - V[T0[k, 0]])); o, j = Tree(V, T1).near(q + side * 3e-4)      # 面の外側から探し、薄い板の反対の面を拾わない
    A, B, C = (V[T1[j, i]] for i in range(3)); u, v, x = B - A, C - A, o - A; d = lambda a, b: (a * b).sum(1); e = np.maximum(d(u, u) * d(v, v) - d(u, v) ** 2, 1e-24); y, z = (d(v, v) * d(x, u) - d(u, v) * d(x, v)) / e, (d(u, u) * d(x, v) - d(u, v) * d(x, u)) / e; W = np.clip(np.c_[1 - y - z, y, z], 0, 1); W /= W.sum(1, keepdims=True); ok = (f[j] * side).sum(1) > 0
    g = np.degrees(np.arccos(np.clip(d(m, unit((N[T1[j]] * W[:, :, None]).sum(1))), -1, 1)))[ok]; c = np.zeros(1)
    if p.col is not None: h = np.sqrt(np.maximum(np.asarray(p.col, float)[:, :3], 0)); c = np.abs((h[T0[k]] * w[:, :, None]).sum(1) - (h[T1[j]] * W[:, :, None]).sum(1)).max(1)[ok]
    return tuple(np.percentile(g, [50, 95])), tuple(np.percentile(c, [50, 95]))


def bundles(p):
    """点ごとの、つながった束の番号と、束の数。同じ場所の点は1つとみなす"""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    g = groups(np.asarray(p.V, float)); F = g[p.T]; n = int(g.max()) + 1; e = np.r_[F[:, :2], F[:, 1:]]; k, own = connected_components(coo_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), (n, n)), directed=False); return own[g], k


def torn(p, T, least=40, part=None):
    """束ごとの崩れを数える。平均のずれでは、1本だけ潰れた束が埋もれるため → [(束の番号, 何が, 残った割合, 中心 m)]（ひどい順）。least より面の少ない切れ端は見ない"""
    V = np.asarray(p.V, float); own, k = part or bundles(p); a, b = own[p.T[:, 0]], own[T[:, 0]]; num = np.bincount(a, minlength=k)
    mid = np.stack([np.bincount(a, V[p.T].mean(1)[:, i], k) for i in range(3)], 1) / np.maximum(num, 1)[:, None]
    def size(T, o):
        A, B, C = (V[T[:, i]] - mid[o] for i in range(3)); c = np.cross(B - A, C - A); return np.bincount(o, np.linalg.norm(c, axis=1) / 2, k), np.abs(np.bincount(o, (A * c).sum(1) / 6, k))
    def long(T, o):
        d = np.zeros(k); q = T.ravel(); np.maximum.at(d, np.repeat(o, 3), np.linalg.norm(V[q] - mid[np.repeat(o, 3)], axis=1)); return d
    (s0, v0), (s1, v1), l0, l1 = size(p.T, a), size(T, b), long(p.T, a), long(T, b); out = []
    for i in np.flatnonzero(num >= least):
        r = dict(面=s1[i] / max(s0[i], 1e-12), 長さ=l1[i] / max(l0[i], 1e-12), 厚み=v1[i] / v0[i] if v0[i] > s0[i] * 2e-4 else 1.); w = min(r, key=r.get)
        if r["面"] < .8 or r["長さ"] < .93 or r["厚み"] < .8: out.append((int(i), w, round(float(r[w]), 2), mid[i].round(3).tolist()))
    return sorted(out, key=lambda x: x[2])


def lively(p, most=.3):
    """面ごとの、表情でよく伸び縮みする所か（口もと・目のまわり）。ここを体と同じ粗さにすると、大きな三角が唇と頬にまたがり、口を開けたときに唇の色が頬へ伸びる"""
    V, T = np.asarray(p.V, float), p.T; L = [np.linalg.norm(V[T[:, (i + 1) % 3]] - V[T[:, i]], axis=1).clip(1e-5) for i in range(3)]; hot = np.zeros(len(T), bool)
    for n, d in p.keys.items():
        if n.startswith(BODY): continue
        d = np.asarray(d, float)
        for i in range(3): hot |= np.linalg.norm(d[T[:, (i + 1) % 3]] - d[T[:, i]], axis=1) > most * L[i]
    g = groups(V)
    for _ in range(2): h = np.zeros(int(g.max()) + 1, bool); h[g[T[hot]]] = True; hot = h[g[T]].any(1)      # となりの面まで広げて、ふちをなめらかにする
    return hot


def fingers(p, least=.1):
    """面ごとの、手の指の骨で曲がる所か。まっすぐな指は少ない面でも丸く見えるが、握ると関節が角ばり、輪郭線が途切れる"""
    from ..body.hand_form import NAMES
    w = sum((np.asarray(v, float) for k, v in p.W.items() if k.split(".")[0].rstrip("0123456789") in NAMES.values()), np.zeros(len(p.V))); return (w[p.T] > least).any(1)


def split(p, tol, zones, c=None, ok=None, hold=1., gap=None):
    """所ごとに細かさを変えて減らす → (T, mat)。zones は [(面ごとの真偽, 上限, 強さ), …]（先に書いた所が優先）、残りは tol・hold。境の点は動かさない"""
    left = np.ones(len(p.T), bool); jobs = []
    for z, t, h in zones:
        z = z & left; left = left & ~z
        if z.any(): jobs.append((z, t, h))
    if left.any(): jobs.insert(0, (left, tol, hold))
    if len(jobs) < 2: return faces(p, jobs[0][1], c, ok, hold=jobs[0][2], gap=gap)
    edge = np.zeros(len(p.V), bool); return tuple(np.concatenate(x) for x in zip(*(faces(p, t, c, ok, part=z, hold=h, gap=gap, lock=edge) for z, t, h in jobs)))


def closer(p, T, m, who, tol, hold, c=None, ok=None):
    """髪の束 who（番号）だけを、上限 tol・強さ hold で減らした面に替える → (T, mat)"""
    import copy
    own, _ = bundles(p); i, x = np.isin(own[p.T[:, 0]], who), np.isin(own[np.asarray(T)[:, 0]], who)
    if not i.any(): return T, m
    z = copy.copy(p); z.T, z.mat = p.T[i], np.broadcast_to(np.asarray(p.mat), len(p.T))[i]; F, f = faces(z, tol, c, ok, hold=hold); F, f = mend(z, F, f, tol, c, ok)[:2]
    return np.concatenate([np.asarray(T)[~x], F]), np.concatenate([np.asarray(m)[~x], np.asarray(f)])


# 髪型は作品の途中で変わる（結ぶ・丸める・切る・巻く）。決めた上限を使い回すと、髪型ごとに面の数も荒れ方も変わるので、組み上がった髪を毎回測って決める
STEPS = [(.5, 3.), (.8, 2.), (1., 1.5), (1.2, 1.2), (1.4, 1.), (1.7, .9), (2.2, .6), (2.8, .3)]      # 試す段（上限 mm、向きと色を守る強さ）。右ほど軽い
LEVEL = {"寄り": (24., .036, .55), "標準": (40., .058, .90), "引き": (62., .068, 1.30)}      # 許すずれ（どれも 95% の値）：陰影の向き（度）、色（0〜1）、形（mm）


def mend(p, T, m, tol, c=None, ok=None):
    """髪の減らした面のうち、崩れた束（torn）だけを、もっと細かい段（それでも崩れるなら元の面）に替える → (T, mat, 替えた束の数)。tol 減らしたときの上限 m。細い髪ゴム・毛先の留め・細い毛束は、太い束と同じ mm で減らすと、1本だけ痩せるか消える"""
    import copy
    own, _ = part = bundles(p); bad = {i for i, *_ in torn(p, T, part=part)}; was = len(bad)
    for k in (*(k for k in range(len(STEPS) - 1, -1, -1) if STEPS[k][0] / 1000 < tol * .98), None):
        if not bad: break
        z = copy.copy(p); i = np.isin(own[p.T[:, 0]], list(bad)); z.T, z.mat = p.T[i], np.broadcast_to(np.asarray(p.mat), len(p.T))[i]; F, f = (z.T, z.mat) if k is None else faces(z, STEPS[k][0] / 1000, c, ok, hold=STEPS[k][1])
        x = ~np.isin(own[T[:, 0]], list(bad)); T, m = np.concatenate([T[x], F]), np.concatenate([np.asarray(m)[x], np.asarray(f)]); bad &= {i for i, *_ in torn(p, T, part=part)}
    return T, m, was


def auto(p, level, c=None, ok=None, most=None):
    """髪の形を測り、level のずれに収まる、いちばん軽い段を選ぶ → (T, mat, 記録)。most 面の上限。超えるときは、上限に収まる段まで下げて、記録の「不足」に理由を書く"""
    if level not in LEVEL: raise ValueError(f"自動の段は {'・'.join(LEVEL)} のどれかです（今は {level!r}）")
    want, V, seen = LEVEL[level], np.asarray(p.V, float), {}
    def step(k): i = min(int(k), len(STEPS) - 2); f = k - i; return tuple(x ** (1 - f) * y ** f for x, y in zip(STEPS[i], STEPS[i + 1]))      # 段の間も使える
    def at(k):
        if k not in seen: x = step(k); T, m = faces(p, x[0] / 1000, c, ok, hold=x[1]); g, h = drift(p, p.T, T, 8000); seen[k] = T, m, (float(g[1]), float(h[1]), float(off(V, p.T, T, 8000)[0]))
        return seen[k]
    a, b, best = 0, len(STEPS) - 1, None
    while a <= b:
        k = (a + b + 1) // 2
        if all(x <= y for x, y in zip(at(k)[2], want)): best, a = k, k + 1
        else: b = k - 1
    why = None
    if best is None: best, why = 0, f"いちばん細かい段でも「{level}」のずれに収まりません。細かい巻きや細い束が多い髪です。面の上限を [\"{level}\", 50000] のように書くか、束の数を減らしてください"
    if most and len(at(best)[0]) > most:
        while best < len(STEPS) - 1 and len(at(best)[0]) > most: best += 1
        if len(at(best)[0]) <= most:      # 上限まで使い切るように、1つ前の段との間を探す
            for f in (.5, .25): k = best - f; best = k if len(at(k)[0]) <= most else best
        why = f"「{level}」のままでは {most:,} 面に収まらないので、荒い段まで下げました" if len(at(best)[0]) <= most else f"いちばん軽い段でも {len(at(best)[0]):,} 面で、{most:,} 面に収まりません。束の数を減らすか、板の髪へ作り直してください"
    T, m, d = at(best); T, m, was = mend(p, T, m, step(best)[0] / 1000, c, ok)
    if most and len(T) > most and not why: why = f"崩れる束を細かく残したので、{most:,} 面を {len(T) - most:,} 面超えました"
    return T, m, dict(細かく残した束=was, 段=round(best, 2), 上限mm=round(step(best)[0], 2), 強さ=round(step(best)[1], 2), 前=len(p.T), 後=len(T), 向き=round(d[0], 1), 色=round(d[1], 3), 形mm=round(d[2], 2), 不足=why)
