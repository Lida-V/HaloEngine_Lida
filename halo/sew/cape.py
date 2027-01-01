# Copyright (c) 2026 Lida
"""肩から垂れる布（マント・ケープ・フード）。立ち姿の絵から読んだ縦の線を並べて作り、T字の体へ戻す。部品に steps の代わりに cape を書く（長さは cm）。

{"name": "マント", "materials": [表, 裏], "cape": {
  "lines": [[[前後, 左右, 高さ], …], …]   上から下までの線。左の前の端から、背中のまん中まで順に並べる（左右対称。線ごとの点の数は違ってよい）
  "folds": [[列の割合 0〜1（前の端 0・背中 1）, 広さ, 深さ, 始まり 0〜1], …]   縦のひだ。深さが正なら外へふくらむ
  "stand": {"arms": 52, "hands": "relax", "swing": 3}    線を読んだ絵の立ち姿
  "over": ["チュニック"]                    内側の服
  "gap": .5, "cols": 90, "rows": 56, "thick": .2, "smooth": 1.2
  "keep": .6                                 肩の下に隠れる服を描かない範囲。マントの端から何 cm までは残すか
  "arms": .5                                 肩の所が腕の動きに付いて行く割合。小さいほど、腕を上げてもマントが持ち上がらない（腕は揺れの当たりが外へ押す）
  "sway": {"columns": 9, "joints": 4}       揺れの骨の列（halo/sew/hang.py）
  "soft": .10,                               肩に乗る所から揺れの骨へ移る幅（長さに対する割合）。せまいと、腕を下ろしたとき肩の先が角になる
  "hold": .22}}                            ここまで（上からの割合）は、肩と腕に乗る所。その下は揺れの骨に任せる
重みは、立ち姿でいちばん近い体から受け取る。揺れは sway（halo/sew/sway.py）で付ける。"""
import numpy as np
from ..core.geom import Part, Tree, normals, unit, weld
from .cloth import sheet
KEYS = {"lines", "folds", "stand", "over", "gap", "cols", "rows", "thick", "smooth", "hold", "picture", "lining_picture", "round", "sway", "arms", "keep", "soft"}


def lay(q):
    """線 → 布の格子 (段, 列, 3) m。左の前の端 → 背中 → 右の前の端"""
    from scipy.interpolate import CubicSpline, PchipInterpolator
    from scipy.ndimage import gaussian_filter
    L = [np.array(l, float) / 100 for l in q["lines"]]; n, m = int(q.get("rows", 56)), int(q.get("cols", 90)); h = m // 2 + 1; t = np.linspace(0, 1, n); D = []
    for l in L:
        s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(l, axis=0), axis=1))]; D.append(CubicSpline(s / s[-1], l)(t) if len(l) > 2 else l[0] + (l[-1] - l[0]) * t[:, None])
    D = np.stack(D, 1); low = np.linalg.norm(np.diff(D[-1], axis=0), axis=1); s = np.r_[0, np.cumsum(low)]; s /= s[-1]; u = np.linspace(0, 1, h); full = np.concatenate([D, D[:, -2::-1] * [1, -1, 1]], 1); sf = np.r_[s, 2 - s[-2::-1]]; G = PchipInterpolator(sf, full, axis=1)(np.r_[u, 2 - u[-2::-1]]); G = np.stack([gaussian_filter(G[..., k], (q.get("round", 1.), 1.2), mode="nearest") for k in range(3)], -1)
    return G


def wave(G, q):
    """縦のひだを、面の向きへ足す"""
    n, m = G.shape[:2]; N = np.cross(np.gradient(G, axis=1), np.gradient(G, axis=0)); N = unit(N); c = G[..., :2].mean((0, 1)); s = np.sign(((G[..., :2] - c) * N[..., :2]).sum()); N = N * s; u = np.linspace(0, 2, m); u = np.minimum(u, 2 - u); t = np.linspace(0, 1, n)[:, None]; H = np.zeros((n, m))
    for a, w, d, t0 in q.get("folds", ()): H += d / 100 * np.exp(-((u[None] - a) / w) ** 2 * 2) * np.clip((t - t0) / max(1 - t0, .05), 0, 1) ** .9
    return G + N * H[..., None]


def make(d, mats, against, folder="."):
    q = d["cape"]; bad = set(q) - KEYS
    if bad: raise ValueError(f"{d['name']}: cape に知らない項目があります：{'、'.join(sorted(bad))}（使えるのは {'・'.join(sorted(KEYS))}）")
    if len(q.get("lines", ())) < 3: raise ValueError(f"{d['name']}: cape の lines は、前の端から背中まで3本以上書いてください")
    so = q.get("soft", .10)
    if isinstance(so, bool) or not isinstance(so, (int, float)) or not .02 <= so <= 1: raise ValueError(f"{d['name']}: cape の soft は 0.02〜1 の数で書いてください（今は {so!r}）")
    G = wave(lay(q), q); p = sheet(d["name"], G, mats, q.get("thick", .2) / 100); n, m = G.shape[:2]; outward = ((p.V[:n * m] - G.mean((0, 1))) * p.N[:n * m])[:, :2].sum() > 0
    if not outward: p = sheet(d["name"], G[:, ::-1], mats, q.get("thick", .2) / 100)
    uv = np.stack(np.broadcast_arrays(np.linspace(.004, .996, m)[None], np.linspace(.004, .996, n)[:, None]), -1); p.uv = uv.reshape(-1, 2)[p.index]; p.cape = dict(q, flip=not outward)
    from .shell import picture
    for k, i in (("picture", 0), ("lining_picture", min(1, len(mats) - 1))):
        if q.get(k): mats[i].texture, mats[i].color = picture(q[k], folder), (1, 1, 1)
    return p


def matrices(rig, D, P, names):
    """骨ごとの (回転, 移動)"""
    i = [rig.i[k] for k in names]; R = D[i, 0]; return R, P[i, 0] - np.einsum("nij,nj->ni", R, rig.H[i])


def bind(p, b, inner):
    """立ち姿で体と服の外へ出し、重みを受け取ってから、T字の姿へ戻す。inner 内側の服 [部品]"""
    from scipy.spatial import cKDTree
    from scipy.ndimage import gaussian_filter
    from ..see import stand
    from .sway import posed
    q = p.cape; n, m = p.grid; D, P, _ = stand(b.rig, **{**dict(arms=52, hands="relax", swing=3), **q.get("stand", {})}); L = [b.face, *inner]; X = [posed(x, b, D, P)[0] for x in L]; arm = np.asarray(sum((w for k, w in b.face.W.items() if k.startswith(("Hand", "Thumb", "Index", "Middle", "Ring", "Little", "Head", "Jaw"))), np.zeros(len(X[0])))); T = np.asarray(b.face.T); trees = [Tree(X[0], T[(arm[T] <= .4).all(1)])]
    for x, l in zip(X[1:], inner): k = getattr(l, "front", None); k = k if k is not None else np.arange(len(x)) < (l.grid[0] * l.grid[1] if hasattr(l, "grid") else len(x)); trees.append(Tree(x, np.asarray(l.T)[k[np.asarray(l.T)].all(1)]))      # 服は表の面だけを相手にする（裏地の向きに惑わされない）
    G = p.V[:n * m].reshape(n, m, 3); gap = q.get("gap", .5) / 100
    for _ in range(22):      # 内側の物に当たる所を、まわりごとなだらかに外へ
        w, N = np.zeros(n * m), np.zeros((n * m, 3)); Q = G.reshape(-1, 3)
        for tree in trees: Y, t = tree.near(Q)[:2]; N_ = tree.normal(t); e = ((Q - Y) * N_).sum(1); far = np.linalg.norm(Q - Y, axis=1); w_ = np.where(far < np.where(e < 0, .08, .035), np.maximum(gap - e, 0), 0); k = w_ > w; w[k], N[k] = w_[k], N_[k]
        if w.max() < 2e-4: break
        S = (N * w[:, None]).reshape(n, m, 3); S = np.stack([gaussian_filter(S[..., k], q.get("smooth", 1.2) * 1.6, mode="nearest") for k in range(3)], -1) * 1.5; k = w.reshape(n, m); big = np.linalg.norm(S, axis=2); S = np.where((big < k * .5)[..., None], (N * w[:, None]).reshape(n, m, 3) * .7, S); G = G + S
    # 肩に乗っている所の下に隠れる布は描かない。腕を前へ出したとき、下の服の肩が表へ抜けない（垂れる所の下は、めくれると見えるので残す）
    r_ = max(2, int(round(q.get("hold", .22) * (n - 1)))) + 1; i_ = np.arange(n * m).reshape(n, m)[:r_]; a_, b_, c_, d_ = i_[:-1, :-1].ravel(), i_[:-1, 1:].ravel(), i_[1:, :-1].ravel(), i_[1:, 1:].ravel(); top = Tree(G.reshape(-1, 3), np.r_[np.c_[a_, b_, c_], np.c_[b_, d_, c_]]); edge = cKDTree(np.concatenate([G[0], G[:r_, 0], G[:r_, -1]])); p.hides = {}
    for x, l in zip(X[1:], inner):
        nn = normals(x, l.T, l.weld if l.weld is not None else weld(x, 1e-6)); ok = np.isfinite(top.ray(x + nn * 2e-4, nn + 0., .06)[0]) & (edge.query(x)[0] > q.get("keep", .6) / 100); f_, d = getattr(l, "front", None), getattr(l, "node", None)
        if f_ is not None and d is not None: k = np.zeros(int(d.max()) + 1, bool); np.logical_or.at(k, d[f_], ok[f_]); ok = k[d]      # 表と裏を同じ所で外す
        p.hides[l.name] = ok
    j = cKDTree(X[0]).query(G.reshape(-1, 3), 6); w = 1 / (j[0] + .004) ** 2; w /= w.sum(1, keepdims=True); W = {k: (x[j[1]] * w).sum(1) for k, x in b.face.W.items() if not k.startswith(("Hand", "Thumb", "Index", "Middle", "Ring", "Little", "Head", "Jaw", "Neck", "Pelvis", "Upper" + "Leg", "Lower" + "Leg", "Foot", "Toes"))}; names = [k for k in W if W[k].max() > .02]; A = np.stack([gaussian_filter(W[k].reshape(n, m), (2.2, 2.6), mode="nearest") for k in names], -1); t0 = q.get("hold", .22); r = int(round(t0 * (n - 1))); A[r:] = A[r][None]; c = names.index("UpperChest"); A[..., c] += 1e-3; A = np.where(A < .03, 0, A); A /= A.sum(-1, keepdims=True); lb = [i for i, k in enumerate(names) if k.startswith(("UpperArm", "Forearm"))]; cut = A[..., lb].sum(-1) * (1 - q.get("arms", 1.)); A[..., lb] *= q.get("arms", 1.); A[..., c] += cut; chains, CW = [], {}
    if q.get("sway"):      # 揺れの列：付け根の骨は、肩に乗っている所でいちばん効いている骨
        from . import hang
        s = hang.check(q["sway"], p.name, "cape"); cols = np.linspace(.03, .97, s["columns"]) * (m - 1); t = np.arange(n) / (n - 1); stops = np.linspace(t0, 1, s["joints"] + 1); L_ = hang.along(t, stops); so = q.get("soft", .10); share = np.clip((t - t0 + so / 2) / so, 0, 1); share = share * share * (3 - 2 * share); par = [names[int(A[r, int(round(c_))].argmax())] if q.get("arms", 1.) >= 1 else "UpperChest" for c_ in cols]; col = np.stack([np.interp(np.arange(m), cols, np.eye(len(cols))[i]) for i in range(len(cols))]); B = np.zeros_like(A)
        for i, c_ in enumerate(cols):
            bn = [f"{p.name}{i + 1}_{j + 1}" for j in range(s["joints"])]; w_ = share[:, None] * col[i][None]
            for j, b_ in enumerate(bn): CW[b_] = w_ * L_[:, j:j + 1]
            B[..., names.index(par[i])] += w_; at_ = np.stack([[np.interp(x * (n - 1), np.arange(n), G[:, int(round(c_)), k]) for k in range(3)] for x in stops]); chains.append((bn, at_, par[i], "cape", s["feel"]))
        A = A * (1 - share[:, None, None]) + B
    R, M = matrices(b.rig, D, P, names); LR, LM = np.einsum("nmk,kij->nmij", A, R), np.einsum("nmk,ki->nmi", A, M); rest = np.linalg.solve(LR, (G - LM)[..., None])[..., 0]
    q_ = sheet(p.name, rest, p.mats, q.get("thick", .2) / 100); p.V, p.N, p.weld = q_.V, q_.N, q_.weld; p.W = {k: A[..., i].ravel()[p.index] for i, k in enumerate(names) if A[..., i].max() > 1e-3}; p.stood = G
    if chains:
        k_ = {x: i for i, x in enumerate(names)}; p.hang = dict(W={b_: w_.ravel()[p.index] for b_, w_ in CW.items()}, chains=[(bn, (J - M[k_[r_]]) @ R[k_[r_]], r_, kd, fe) for bn, J, r_, kd, fe in chains])
