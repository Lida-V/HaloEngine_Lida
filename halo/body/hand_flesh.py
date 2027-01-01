# Copyright (c) 2026 Lida
"""手の肉の押し合いを解く。骨は動きのまま、皮膚と肉だけを力の釣り合いで落ち着かせる。1つの関節ずつの曲げの補正（body/fix.py）では出ない、
指どうし・指と手のひらが押し合う形と、親指が手のひらを横切るときの股の張りを出す。

力は7つ
  張り    皮膚の面は、となりとの並びを保とうとする（回転は自由）
  厚み    向かい合う皮膚は、元の厚みを保とうとする
  骨      骨のすぐ上（甲・爪のまわり）の皮膚は、骨に付いて動く。腹・手のひら・親指の股の肉は、ゆるく付く
  当たり  ほかの指・手のひらへ入った所は、両方が半分ずつへこむ
  体積    へこんだ分は、同じ節の中でまわりへふくらむ（曲げの補正で既に増えている節は、それ以上ふくらませない）
  骨の芯  手のひらの中の骨（指の付け根から手首まで）の太さより内側へは、皮膚が入れない
  手首    手首より先（前腕の側）は動かさない
結果は「休止の形への差」で返すので、曲げの補正と同じ形の表情キーにできる。確かめ方は halo/hand_move.py の --flesh、試験は tests/hand_move_check.py flesh"""
import numpy as np
from scipy.sparse import coo_matrix, diags
from scipy.sparse.linalg import splu

from ..core.geom import Tree, normals, unit

SOFT = dict(edge=1., strut=.30, bone=.60, pad=.035, web=.012, contact=30., swell=1.)      # 力の強さ【仮】。見た目で決めた
GAP = .00012      # 触れたとみなすすき間 m


class Flesh:
    """片手。bench は halo/hand_move.py の Bench（測る表が要る）"""
    def __init__(s, bench, **soft):
        from ..hand_move import DIGITS, _ready
        from .fix import struts
        s.b = b = bench; hasattr(b, "tp") or _ready(b); s.k = {**SOFT, **soft}; p = b.skin; s.first, s.g = b.first, b.g; s.X = p.V[s.first].astype(float); T = b.G; T = T[(T[:, 0] != T[:, 1]) & (T[:, 1] != T[:, 2]) & (T[:, 2] != T[:, 0])]; s.T, s.region = T, b.v_region[s.first]; s.face = np.where(s.region[T[:, 1]] == s.region[T[:, 2]], s.region[T[:, 1]], s.region[T[:, 0]]); s.names = b.names; n = len(s.X)
        s.N0 = normals(s.X, T); E = np.unique(np.sort(np.concatenate([T[:, [0, 1]], T[:, [1, 2]], T[:, [2, 0]]]), 1), axis=0); S = _across(s.X, T, s.N0); S = S[np.linalg.norm(s.X[S[:, 0]] - s.X[S[:, 1]], axis=1) < .030]; s.E = np.concatenate([E, S]); L = np.linalg.norm(s.X[E[:, 0]] - s.X[E[:, 1]], axis=1); w = np.clip(np.median(L) / np.maximum(L, 1e-6), .3, 3.); s.w = np.concatenate([w * s.k["edge"], np.full(len(S), s.k["strut"])]); s.d0 = s.X[s.E[:, 0]] - s.X[s.E[:, 1]]; i, j = s.E.T; s.deg = np.bincount(i, s.w, n) + np.bincount(j, s.w, n); e = np.concatenate([E, E[:, ::-1]]); M = coo_matrix((np.ones(len(e)), e.T), (n, n)).tocsr(); s.M = diags(1 / np.maximum(np.asarray(M.sum(1)).ravel(), 1)) @ M; s.A = coo_matrix((np.r_[-s.w, -s.w], (np.r_[i, j], np.r_[j, i])), (n, n)).tocsc()
        # 骨へ付く強さ。甲の側と爪のまわりは強く、腹と手のひらは弱い
        r = b.rig; sd = "." + b.side; back = np.zeros(n)
        for q, name in enumerate(s.names):
            m = s.region == q
            if name == "Forearm": back[m] = 1.; continue
            up = b.h_up[name] if hasattr(b, "h_up") else _up(b, name); back[m] = np.clip(.5 + .9 * (s.N0[m] @ up), 0, 1)
        s.back = back; k = s.k; a = k["pad"] + (k["bone"] - k["pad"]) * back ** 1.5; web = _web(s); a = a * (1 - web) + k["web"] * web; s.web = web
        if b.nail is not None: d = np.linalg.norm(Tree(b.nail.V, b.nail.T).near(s.X)[0] - s.X, axis=1); a = np.maximum(a, 6. * np.clip(1.6 - d / .0016, 0, 1))
        wrist = r.H[r.i["Hand" + sd]]; y = unit(r.T[r.i["Middle1" + sd]] - wrist); t = (s.X - wrist) @ y; s.fix = np.clip((.004 - t) / .012, 0, 1); s.a = np.maximum(a, 8. * s.fix) * np.maximum(s.deg, 1e-9) * .5; s.free = s.fix < 1; s.DIG = DIGITS
        # 手のひらの中の骨の芯。太さは、休止の形で骨から甲の皮膚までの遠さ
        H = lambda m: r.H[r.i[m + sd]].astype(float); root = [H("Thumb1") * .55 + wrist * .45 + y * .003] + [wrist + (H(f"{f}1") - H("Middle1")) * .45 for f in ("Middle", "Ring", "Little")]; s.bar = []
        hand = np.isin(s.region, [s.names.index(m) for m in ("Hand", "Index1", "Middle1", "Ring1", "Little1")]) & (s.N0[:, 2] > .7)
        for o, f in zip(root, ("Index", "Middle", "Ring", "Little")): e = H(f"{f}1"); u = np.clip(((s.X[hand] - o) @ (e - o)) / ((e - o) @ (e - o)), 0, 1); m = np.linalg.norm(s.X[hand] - o - u[:, None] * (e - o), axis=1); s.bar.append((o, e, .97 * float(np.quantile(m, .02)) * (1.12 if f == "Index" else 1.)))
        s.palm = np.flatnonzero(np.isin(s.region, [s.names.index(m) for m in ("Hand", "Thumb1", "Index1")]) & s.free)
        s.near = {q: np.flatnonzero(s.region == q) for q in range(len(s.names))}; s.vol = [q for q in range(1, len(s.names) - 1)]

    def start(s, D, P, f):
        """今の曲げの補正を掛けた形 → (点, 点ごとの回転, 骨の行列)"""
        b = s.b; p = b.skin; V, X, w = b.shape(p, D, P, f, rest=True); I, W = b.W[p.name]; M = np.einsum("bn,bij->nij", W[:, s.first], D[I, f]); U, _, Vt = np.linalg.svd(M); return V[s.first], U @ Vt, M

    def pairs(s, C):
        """入り込んだ点 → (点, 行き先, 相手の面の番号)。同じ指の となりの節・手のひらと付け根は、折れ目なので見ない"""
        T = C[s.T]; fn = np.cross(T[:, 1] - T[:, 0], T[:, 2] - T[:, 0]); fn /= np.maximum(np.linalg.norm(fn, axis=1), 1e-15)[:, None]; N = normals(C, s.T); I, Q = [], []; lo, hi = np.stack([C[v].min(0) if len(v) else np.full(3, np.inf) for v in s.near.values()]), np.stack([C[v].max(0) if len(v) else np.full(3, -np.inf) for v in s.near.values()])
        for q, v in s.near.items():
            if not len(v) or s.names[q] == "Forearm": continue
            see = [k for k in range(len(s.names)) if not s.b.touching[q, k] and s.names[k] != "Forearm" and (lo[q] - .001 <= hi[k]).all() and (lo[k] - .001 <= hi[q]).all()]
            if not see: continue
            t = np.flatnonzero(np.isin(s.face, see)); x, i = Tree(C, s.T[t]).near(C[v]); n = fn[t[i]]; d = C[v] - x; h = (d * n).sum(1); m = np.linalg.norm(d, axis=1); k = (h < GAP) & (m < .006) & (np.abs(h) > .8 * m - 1e-5) & ((N[v] * n).sum(1) < .25)
            I.append(v[k]); Q.append(C[v[k]] + n[k] * ((GAP - h[k]) * .5)[:, None])
        return (np.concatenate(I), np.concatenate(Q)) if I else (np.zeros(0, int), np.zeros((0, 3)))

    def core(s, C, R, t):
        """手のひらの骨の芯へ入った点 → (点, 行き先)。R・t は手の骨の回転と位置"""
        I, G = [], []
        for o, e, r in s.bar:
            o, e = R @ o + t, R @ e + t; X = C[s.palm]; u = np.clip(((X - o) @ (e - o)) / ((e - o) @ (e - o)), 0, 1); q = o + u[:, None] * (e - o); r_ = r * np.clip(.35 + 2.6 * u, 0, 1); d = X - q; m = np.linalg.norm(d, axis=1); k = m < r_ - 1e-5
            if k.any(): I.append(s.palm[k]); G.append(q[k] + d[k] / np.maximum(m[k], 1e-6)[:, None] * r_[k, None])
        return (np.concatenate(I), np.concatenate(G)) if I else (np.zeros(0, int), np.zeros((0, 3)))

    def volumes(s, C, at):
        """節ごとの体積（節の骨のまん中を頂点にした錐の和）"""
        T = C[s.T]; o = np.zeros(len(s.names))
        for q in s.vol: m = s.face == q; a = T[m] - at[q]; o[q] = (a[:, 0] * np.cross(a[:, 1], a[:, 2])).sum() / 6
        return o

    def solve(s, D, P, f=0, times=30):
        """1つの姿勢を解く → dict(V 部品の点, d 休止の形への差, 前後の数)"""
        b = s.b; r = b.rig; sd = "." + b.side; Q, R, M = s.start(D, P, f); C = Q.copy(); n = len(C); i, j = s.E.T; w = s.w[:, None]; ids = [r.i.get(m + sd) for m in s.names]; mid0 = np.stack([(r.H[k] + r.T[k]) / 2 for k in ids]); mid = np.stack([D[k, f] @ (m - r.H[k]) + P[k, f] for k, m in zip(ids, mid0)]); v0 = s.volumes(s.X, mid0); push = np.zeros(len(s.names)); con = np.zeros(n); goal = C.copy(); last = None; area = np.array([max(np.linalg.norm(np.cross(*(lambda t: (t[:, 1] - t[:, 0], t[:, 2] - t[:, 0]))(s.X[s.T[s.face == q]])), axis=1).sum() / 2, 1e-9) for q in range(len(s.names))]); hold = s.a[:, None]; h = r.i["Hand" + sd]; hand = D[h, f], P[h, f] - D[h, f] @ r.H[h]
        for t in range(times):
            con *= .7; con[con < .08] = 0
            for I, G in (s.core(C, *hand), s.pairs(C)): con[I] = 1.; goal[I] = G
            keep = con * s.k["contact"] * s.deg * .1
            S = np.zeros((n, 3, 3)); o = np.einsum("e,ei,ej->eij", s.w, C[i] - C[j], s.d0); np.add.at(S, i, o); np.add.at(S, j, o); U, _, Vt = np.linalg.svd(S + 1e-12 * np.eye(3)); U[:, :, 2] *= np.sign(np.linalg.det(U @ Vt))[:, None]; R = U @ Vt
            q = w * np.einsum("eij,ej->ei", (R[i] + R[j]) / 2, s.d0); B = np.stack([np.bincount(i, q[:, c], n) - np.bincount(j, q[:, c], n) for c in range(3)], 1); now = s.volumes(C, mid); lack = np.where(v0 > 0, np.clip((v0 - now) / area, -.0002, .0004), 0); push = np.clip(push + .5 * lack, 0, .0012); N = normals(C, s.T); B += (s.k["swell"] * s.deg * .25 * push[s.region] * (1 - con))[:, None] * N
            d = s.deg + s.a + keep
            if last is None or not np.array_equal(last, d): lu, last = splu((s.A + diags(d)).tocsc()), d
            C = lu.solve(B + hold * Q + keep[:, None] * goal)
        # 骨の芯に押された所と親指の股は、動かした量をとなりとならす（芯の縁で、皮膚に段が付かないように）
        z = np.clip(1.6 * s.web + (con > .3) * np.isin(np.arange(n), s.palm), 0, 1); [z.__setitem__(slice(None), np.maximum(z, .8 * (s.M @ z))) for _ in range(4)]
        for t in range(10):
            I, G = s.core(C, *hand); C[I] += (G - C[I]) * (.9 if t < 9 else .5); m = C - Q
            for _ in range(3): m += (.6 * z)[:, None] * (s.M @ m - m)
            C = Q + m
        # 最後に残った入り込みを、面のすぐ外へ
        for _ in range(3):
            I, G = s.pairs(C)
            if len(I): C[I] = G
        C = np.where((s.fix >= 1)[:, None], Q, C); inv = np.linalg.inv(M); I_, W = b.W[b.skin.name]; W = W[:, s.first]; base = np.einsum("bn,bi->ni", W, np.stack([P[k, f] - D[k, f] @ r.H[k] for k in I_])); X = b.skin.V[s.first] + 0.; w_ = {k: float(v[0]) for k, v in b.full.drive(D[:, f:f + 1]).items()}; fixed = X + sum((b.skin.keys[k][s.first] * v for k, v in w_.items() if k in b.skin.keys), np.zeros_like(X)); d = np.einsum("nij,nj->ni", inv, C - base) - fixed; now = s.volumes(C, mid); was = s.volumes(Q, mid)
        return dict(V=C[s.g], d=d[s.g], 体積前={s.names[q]: was[q] / v0[q] for q in s.vol}, 体積後={s.names[q]: now[q] / v0[q] for q in s.vol}, 動いたmm=float(np.linalg.norm(C - Q, axis=1).max() * 1000))


def _across(V, T, N):
    """各点から内側へ進んで当たる反対側の点"""
    d, t = Tree(V, T).ray(V - N * 2e-4, -N); d, t = np.ravel(d), np.ravel(t).astype(int); ok = np.isfinite(d) & (t >= 0); q = V - N * (2e-4 + np.where(ok, d, 0))[:, None]; c = T[np.maximum(t, 0)]; j = c[np.arange(len(V)), np.linalg.norm(V[c] - q[:, None], axis=2).argmin(1)]; i = np.flatnonzero(ok); return np.stack([i, j[i]], 1)


def _up(b, name):
    """その節の、甲（爪）の向き。休止の座標"""
    if name.startswith("Thumb"):
        from .fix import THUMB_UP
        return THUMB_UP * [1, b.h.k, 1]
    return np.array([0, 0, 1.])


def _web(s):
    """親指の股と、親指の付け根のまわり（0〜1）。親指が横切るとき、皮膚が骨の間に張り渡る所"""
    r = s.b.rig; sd = "." + s.b.side; H = lambda n: r.H[r.i[n + sd]]; a, b, c = H("Thumb1") * .35 + H("Thumb2") * .65, H("Index1"), H("Thumb1"); m = a * .45 + b * .55; near = np.linalg.norm(s.X - m, axis=1); q = np.isin(s.region, [s.names.index(n) for n in ("Hand", "Thumb1", "Index1")]); return np.where(q, np.clip(1.5 - near / .016, 0, 1), 0) * (1 - .0 * s.back) * (np.linalg.norm(s.X - c, axis=1) > .006)
