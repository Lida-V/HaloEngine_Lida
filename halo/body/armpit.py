# Copyright (c) 2026 Lida
"""腕を前へ深く回した姿の、わき。胸の前で腕をからめると、わきの底が深い穴のように落ち込み、胸の側では皮膚が3〜4倍に引き伸ばされて、服のふちとの間に切れ端のような面が出る。それを直す。

原因は2つある。骨の重みだけでは、底の点が腕と胴の間で取り残される。それを受けるはずの曲げの補正は、範囲の端で急に0へ戻っていて、数cmの間に数cm分の差がたまる。
ここでは、腕を前へ回した姿で、わきのまわりの皮膚を「元の大きさを保とうとする薄い膜」とみなして解き直し、伸び縮みを広い範囲へ配る。服で隠れている肌は、服と同じ動き（骨の動きだけ）に留めるので、ふちとの間が開かない。
立ち姿・骨・重みは変えない。変わるのは Pose.arm_fwd45・95 だけ。

outline.json に {"armpit": {}} と書く。{"reach": 165} で直す範囲（わきの底から、胸の側へ mm）、{"hem": 16} で服のふちから何 mm かけて服の動きへそろえるかを変えられる。腕に載る飾りも、近くの肌と同じだけ動かす。試験は tests/armpit_check.py"""
import numpy as np

NAMES = "Pose.arm_fwd45", "Pose.arm_fwd95"
MOST = {"reach": (40., 200.), "hem": (0., 60.)}
ROUNDS, SOFT = 40, 12      # 解き直す回数と、向きをまわりとそろえる回数（2 だと、わきの底に鋭い折れ目が立つ）
BACK, UNDER = .075, .022      # 背中側で直す範囲 m（肩甲骨の丸みは変えない）と、肩の関節から下げる量 m（肩の丸みは変えない）
NEAR, TEAR = .03, 1.3          # 飾りが肌の動きを受け取る近さ m と、点ごとに写した飾りの伸びが、骨だけのときの何倍を超えたら、ならして写すか


def validate(q):
    if not isinstance(q, dict) or set(q) - set(MOST): raise ValueError(f"outline の armpit に書けるのは {'・'.join(MOST)} です")
    for k, v in q.items():
        if isinstance(v, bool) or not isinstance(v, (int, float)) or not MOST[k][0] <= v <= MOST[k][1]: raise ValueError(f"outline の armpit.{k} は {MOST[k][0]:g}〜{MOST[k][1]:g} の数です")


def membrane(R, X, E, free, rounds=ROUNDS, soft=SOFT):
    """網目 R（元の形）を X の姿へ置いたとき、free の点だけを動かして、伸び縮みを広く配る。ほかの点は動かさない。戻り値は新しい X
    辺ごとの向きの変化を点のまわりで1つの回転にまとめ、回転をまわりとそろえながら、辺の長さが元に近い形を繰り返し解く"""
    from scipy.sparse import coo_matrix, diags
    from scipy.sparse.linalg import splu
    n = len(R); near = np.zeros(n, bool); near[free] = True; use = near[E].any(1); E = E[use]; ids = np.unique(E); at = np.full(n, -1); at[ids] = np.arange(len(ids)); e = at[E]; m = len(ids); r, x = R[ids], X[ids].copy(); hold = ~near[ids]
    d = r[e[:, 0]] - r[e[:, 1]]; w = 1. / np.maximum(np.linalg.norm(d, axis=1), 1e-4); w /= w.mean(); W = coo_matrix((np.r_[w, w], (np.r_[e[:, 0], e[:, 1]], np.r_[e[:, 1], e[:, 0]])), (m, m)).tocsr(); L = (diags(np.asarray(W.sum(1)).ravel()) - W).tocsr(); f = np.flatnonzero(~hold); h = np.flatnonzero(hold); lu = splu(L[f][:, f].tocsc()); Lh = L[f][:, h]; mean = diags(1 / np.maximum(np.asarray(W.sum(1)).ravel(), 1e-12)) @ W
    k = np.arange(len(e)); inc = coo_matrix((np.ones(2 * len(e)), (np.r_[e[:, 0], e[:, 1]], np.r_[k, k])), (m, len(e))).tocsr(); dif = coo_matrix((np.r_[np.ones(len(e)), -np.ones(len(e))], (np.r_[e[:, 0], e[:, 1]], np.r_[k, k])), (m, len(e))).tocsr()
    for _ in range(rounds):
        y = x[e[:, 0]] - x[e[:, 1]]; S = inc @ (w[:, None, None] * d[:, :, None] * y[:, None, :]).reshape(-1, 9)
        for _ in range(soft): S = .5 * S + .5 * (mean @ S)
        U, _, V = np.linalg.svd(S.reshape(-1, 3, 3)); Q = np.swapaxes(V, 1, 2) @ np.swapaxes(U, 1, 2); s = np.sign(np.linalg.det(Q)); V[:, 2] *= s[:, None]; Q = np.swapaxes(V, 1, 2) @ np.swapaxes(U, 1, 2)
        g = np.einsum("eij,ej->ei", (Q[e[:, 0]] + Q[e[:, 1]]) / 2, d); b = dif @ (w[:, None] * g); x[f] = lu.solve(b[f] - Lh @ x[h])
    out = X.copy(); out[ids] = x; return out


def tidy(R, X, E, T, free, times=30, wide=.025, least=.4):
    """押し合って細い折れ目になった所（面が元の least より縮んだ所）のまわり wide m だけを、なめらかにする。折れ目を残すと、輪郭線の黒い点が肌の上に出る"""
    from scipy.spatial import cKDTree
    from .form import _net, ease
    area = lambda Z: np.linalg.norm(np.cross(Z[T[:, 1]] - Z[T[:, 0]], Z[T[:, 2]] - Z[T[:, 0]]), axis=1); on = np.zeros(len(R), bool); on[free] = True; bad = np.unique(T[(area(X) < least * area(R)) & on[T].all(1)])
    if not len(bad): return X
    d = cKDTree(R[bad]).query(R, distance_upper_bound=wide)[0]; w = np.clip(1 - np.where(np.isfinite(d), d, wide) / wide, 0, 1); return ease(X, w * w * (3 - 2 * w) * on, times, E, .5, -.51, _net(E, len(R)))


def _poses(b, sd):
    """直す2つの姿：腕だけを50度前へ、肩ごと胸の前へ深く回した姿（関節では約95度）→ [(D, P, 効いている補正)]"""
    from ..move import girdle
    from . import drive
    from .rig import rot
    r, sg = b.rig, 1 if sd == "L" else -1; ax = np.array([0, 0, -1.]) * sg; out = []
    for deg, shoulder in ((50., False), (97., True)):
        G = {f"UpperArm.{sd}": rot(ax, deg)[None]}
        if shoulder:
            a = np.radians(deg + 22); i, j = r.i[f"UpperArm.{sd}"], r.i[f"Shoulder.{sd}"]; T = girdle.turn(np.array([[np.sin(a), sg * np.cos(a), 0.]]), sg); G[f"Shoulder.{sd}"] = T
        D, P = r.fk(G, np.zeros((1, 3))); out.append((D[:, 0], P[:, 0], {k: float(np.ravel(v)[0]) for k, v in drive(r, D).items()}))
    return out


def _bend(p, r, D, P, w):
    """部品 p をその姿へ → (曲げた形, 骨の動きだけの形, 点ごとの行列)"""
    V = p.V + sum((p.keys[k] * v for k, v in w.items() if k in p.keys), np.zeros_like(p.V)); M = np.zeros((len(V), 3, 3)); X, Y = np.zeros_like(V), np.zeros_like(V)
    for k, x in p.W.items(): i = r.i[k]; o = np.flatnonzero(x > 0); c = x[o, None]; M[o] += c[..., None] * D[i]; X[o] += c * ((V[o] - r.H[i]) @ D[i].T + P[i]); Y[o] += c * ((p.V[o] - r.H[i]) @ D[i].T + P[i])
    return X, Y, M


def solve(b, q=None):
    """肌の補正を解き直す → {補正の名前: 差}。b は変えない"""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import dijkstra
    from .form import _edges
    q = q or {}; reach, hem = q.get("reach", 165.) / 1000, q.get("hem", 16.) / 1000; p, r = b.face, b.rig; n = len(p.V); g = p.weld if p.weld is not None else np.arange(n); m = g.max() + 1; ct = np.maximum(np.bincount(g, minlength=m), 1)[:, None]; mean = lambda X: np.stack([np.bincount(g, X[:, k], m) for k in range(3)], 1) / ct
    T = getattr(b, "skin_T", None); T = g[np.asarray(p.T if T is None else T)]; E = _edges(T, m); R = mean(p.V); seen = np.zeros(m, bool); seen[g[p.T]] = True; own = np.zeros(m, bool); own[T] = True; l = np.linalg.norm(R[E[:, 0]] - R[E[:, 1]], axis=1); net = coo_matrix((np.r_[l, l] + 1e-9, (np.r_[E[:, 0], E[:, 1]], np.r_[E[:, 1], E[:, 0]])), (m, m)).tocsr(); out = {}
    hidden = np.flatnonzero(own & ~seen); veil = dijkstra(net, indices=hidden, min_only=True, limit=max(hem, 1e-4) * 1.2) if len(hidden) else np.full(m, np.inf)
    for sd in "LR":
        sg = 1 if sd == "L" else -1; H = r.H[r.i[f"UpperArm.{sd}"]]; low = np.flatnonzero(own & (np.abs(R[:, 0] - H[0]) < .015) & (R[:, 1] * sg > H[1] * sg - .06) & (R[:, 1] * sg < H[1] * sg + .02) & (R[:, 2] < H[2])); start = low[R[low, 2].argmax()] if len(low) else None
        if start is None: raise ValueError("わきの底が見つかりません")
        far = dijkstra(net, indices=int(start), limit=reach * 1.6); around = np.isfinite(far); t = np.clip((R[:, 0] - H[0]) / .04, 0, 1); free = np.flatnonzero((far < BACK + (reach - BACK) * t * t * (3 - 2 * t)) & (R[:, 2] < H[2] - UNDER)); D_, W_ = [], []
        for D, P, w in _poses(b, sd):
            X, Y, M = _bend(p, r, D, P, w); X, Y = mean(X), mean(Y); a = np.clip(1 - veil / max(hem, 1e-6), 0, 1); a = (a * a * (3 - 2 * a) * around)[:, None]; Z = X + a * (Y - X)      # 服の下は、服と同じ骨だけの動き
            f = free[veil[free] > 1e-6]; Z = tidy(R, membrane(R, Z, E, f), E, T, f); off = (Z - X)[g]; o = np.flatnonzero(np.abs(off).max(1) > 1e-6); d = np.zeros((n, 3)); d[o] = np.linalg.solve(M[o], off[o][..., None])[..., 0]; D_.append(d); W_.append([w.get(f"{k}.{sd}", 0.) for k in NAMES])
        K = np.linalg.inv(np.array(W_))
        for j, k in enumerate(NAMES): out[f"{k}.{sd}"] = sum(K[j, i] * d for i, d in enumerate(D_))
    return out


def torn(b, c, sd):
    """腕を深く回した姿の、飾り c の崩れ → (裏返った面の数, いちばん伸びた辺の倍率, 骨の動きだけのときの倍率)。骨の動きだけの形と比べる"""
    X, Y, _ = _bend(c, b.rig, *_poses(b, sd)[1]); E = np.unique(np.sort(np.concatenate([c.T[:, [0, 1]], c.T[:, [1, 2]], c.T[:, [2, 0]]]), 1), axis=0); l = lambda V: np.linalg.norm(V[E[:, 0]] - V[E[:, 1]], axis=1); a = l(c.V); k = a > 8e-4
    n = lambda V: np.cross(V[c.T[:, 1]] - V[c.T[:, 0]], V[c.T[:, 2]] - V[c.T[:, 0]]); return int(((n(X) * n(Y)).sum(1) < 0).sum()), *(float((l(V)[k] / a[k]).max(initial=1)) for V in (X, Y))


def carry(b, c, sd, times=60, gap=.0008):
    """肌に載る飾り c の、腕を前へ出した補正を作り直す → {補正の名前: 差の全量}
    近い肌の動きを点ごとに写すと、隣どうしの差で細いひもが 4 倍に伸びる。骨の動きからのずれを、近くの肌から広めに受け取り、飾りの中でならしてから足す"""
    from scipy.sparse import coo_matrix
    from scipy.spatial import cKDTree
    from ..core.geom import normals
    p, r = b.face, b.rig; seen = np.unique(p.T); e, j = cKDTree(p.V[seen]).query(c.V, 24, distance_upper_bound=NEAR); f = np.where(np.isfinite(e), np.exp(-(np.minimum(e, 1.) / (NEAR / 2)) ** 2), 0.); j = seen[np.minimum(j, len(seen) - 1)]; f = f / np.maximum(f.sum(1), 1e-12)[:, None]
    g = np.unique(np.round(c.V / 2e-4).astype(np.int64), axis=0, return_inverse=True)[1].ravel(); m = g.max() + 1; ct = np.bincount(g, minlength=m)[:, None]; mean = lambda X: np.stack([np.bincount(g, X[:, k], m) for k in range(3)], 1) / ct
    T = g[c.T]; E = np.unique(np.sort(np.concatenate([T[:, [0, 1]], T[:, [1, 2]], T[:, [2, 0]]]), 1), axis=0); E = E[E[:, 0] != E[:, 1]]; A = coo_matrix((np.ones(len(E) * 2), (np.r_[E[:, 0], E[:, 1]], np.r_[E[:, 1], E[:, 0]])), (m, m)).tocsr(); deg = np.maximum(np.asarray(A.sum(1)), 1)
    def even(u, n):
        for _ in range(n): u = .5 * u + .5 * (A @ u) / deg
        return u
    def over(X, S):      # 肌の面からの浮き m と、肌の向き
        N = normals(S, p.T); i = seen[cKDTree(S[seen]).query(X)[1]]; return ((X - S[i]) * N[i]).sum(1), N[i]
    rest = np.minimum(over(c.V, p.V)[0], gap); D_, W_ = [], []
    for D, P, w in _poses(b, sd):
        X, Y, _ = _bend(p, r, D, P, w); u = even(mean(((X - Y)[j] * f[..., None]).sum(1)), times); _, Z, M = _bend(c, r, D, P, dict.fromkeys(w, 0.))
        for _ in range(3): h, N = over(Z + u[g], X); u = u + even(mean(N * np.maximum(rest - h, 0)[:, None]), 6)      # 立ち姿より肌へ沈んだ分だけ、ならしながら持ち上げる
        rest_keys = sum((c.keys[k] * v for k, v in w.items() if k in c.keys and k.rsplit(".", 1)[0] not in NAMES), np.zeros_like(c.V))
        D_.append(np.linalg.solve(M, u[g][..., None])[..., 0] - rest_keys); W_.append([w.get(f"{k}.{sd}", 0.) for k in NAMES])
    K = np.linalg.inv(np.array(W_)); return {f"{k}.{sd}": sum(K[a, i] * d for i, d in enumerate(D_)) for a, k in enumerate(NAMES)}


def apply(b, q=None):
    """組み上がった人物へ当てる → {補正の名前: 動かした量の最大 mm}"""
    from scipy.spatial import cKDTree
    from . import turn
    p = b.face
    if any(f"{k}.{sd}" not in p.keys for k in NAMES for sd in "LR"): raise ValueError("わきの直しには、腕を前へ出す補正（form.json の poses）が必要です")
    out = solve(b, q)
    seen = np.unique(p.T); tree = cKDTree(p.V[seen]); moved = [p]; ride = []      # 腕や胸元に載る飾り：もともと肌の補正を受け取っていて、近くの肌が動いた物だけ
    for c in b.parts.values():
        if c is p or c.name == "Halo_Hair" or not any(f"{k}.{sd}" in c.keys for k in NAMES for sd in "LR") or not len(c.V): continue
        e, j = tree.query(c.V, 3, distance_upper_bound=NEAR); j = seen[np.minimum(j, len(seen) - 1)]
        f = np.where(np.isfinite(e), 1 / np.maximum(e, 1e-4), 0); f = f / np.maximum(f.sum(1), 1e-12)[:, None]; add = {k: (d[j] * f[..., None]).sum(1) for k, d in out.items() if k in c.keys}
        if any(np.abs(d).max(initial=0) > 1e-6 for d in add.values()): ride.append((c, add))
    for k, d in out.items(): p.keys[k] = p.keys[k] + d
    for c, add in ride:
        for k, d in add.items(): c.keys[k] = c.keys[k] + d
        for sd in "LR":
            f, x, y = torn(b, c, sd)
            if not f and x <= TEAR * y: continue      # 点ごとに写しても崩れない飾りは、そのまま
            was = {k: c.keys[k] for k in (f"{n}.{sd}" for n in NAMES) if k in c.keys}; c.keys.update({k: d for k, d in carry(b, c, sd).items() if k in was})
            if torn(b, c, sd)[:2] >= (f, x): c.keys.update(was)      # 良くならなければ、戻す
        moved.append(c)
    b.rig.__dict__.pop("_single_pose", None); mine = lambda k: "Pose.arm_fwd" in k
    for c in moved:      # 陰影の向きは、動いた形から作り直す
        was = dict(getattr(c, "nkeys", None) or {})
        if was: new = dict(turn.set(b, part=None if c is p else c)); c.nkeys = {k: v for k, v in was.items() if not mine(k)} | {k: v for k, v in new.items() if mine(k)}
    b.rig.__dict__.pop("_single_pose", None); return {k: round(float(np.linalg.norm(d, axis=1).max()) * 1000, 1) for k, d in out.items()}
