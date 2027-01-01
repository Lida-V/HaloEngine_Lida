# Copyright (c) 2026 Lida
"""体に密着する所（水着・下着・ヨガウェア・胴着の胸・手袋など）を、布として解かず、すぐ下の肌に付けて動かす。
服の骨の重みは肌と少し違うので、骨だけで動かすと、曲げた所で肌へ沈む・浮く。肌が実際に動いた形（姿勢の補正も入った点）から位置を決めると、すき間が保たれる"""
from concurrent.futures import ThreadPoolExecutor
import numpy as np
from scipy.spatial import cKDTree
from ..core.geom import Tree
from ..quality.cross import crossing
from .rest import smoother
from .sheet import face_normal
WIDE = .006      # 肌のこの広さ（m）の動きを平均して使う。狭いほど細かい形に沿う
MANY = 24        # 平均する肌の点の数
NEAR = .04       # 立ち姿でこれ（m）より離れた肌は、折れて触れていても別の所とみなす
LEAST = .0004   # 立ち姿で肌に触れている・少し埋まっている所は、ここ（m）まで浮かせる
DEEP = .003      # これより深く埋めてある縁などは、わざとなので動かさない
ROUNDS = 10      # 肌から押し戻す回数の上限
UNTIE = 24       # 最後に、肌と交わっている面の組を直接ほどく回数の上限
KEEP = .7        # 立ち姿のすき間の、この割合までは肌へ近づいてよい


def distance(base, V):
    """布の点から肌までの距離 m。服の下で面を外した肌もあるので、点までの距離も見る"""
    f = base.face; c = Tree(f.V.astype("f8"), f.T).near(V)[0]; return np.minimum(np.linalg.norm(c - V, axis=1), cKDTree(f.V).query(V)[0])


def share(base, g, n, V):
    """肌に付いて動く割合 0〜1。mm を省いた服は、全部が付いて動く"""
    q = g["cling"]
    if not q or n not in q["parts"]: return np.zeros(len(V))
    if q["mm"] is None: return np.ones(len(V))
    lo, hi = np.array(q["mm"]) / 1000; x = np.clip((hi - distance(base, V)) / (hi - lo), 0, 1); return x * x * (3 - 2 * x)


class Skin:
    """肌の点と、骨の付き方。左右の太ももが触れる所のように、近くても付く骨が違う肌は混ぜない"""
    def __init__(s, base):
        s.f = base.face; s.V = s.f.V.astype("f8"); W = np.stack([np.asarray(v, "f8") for v in s.f.W.values()], 1); s.W = W / np.maximum(np.linalg.norm(W, axis=1), 1e-9)[:, None]; s.tree = cKDTree(s.V)

    def bind(s, X):
        """布の点 X → (肌の点の番号 (点, MANY), 重み)"""
        d, k = s.tree.query(X, min(MANY, len(s.V))); w = np.exp(-.5 * (d ** 2 - d[:, :1] ** 2) / WIDE ** 2) * np.clip((s.W[k] * s.W[k[:, :1]]).sum(2) * 2 - .6, 0, 1); w[:, :3] += 1e-3; return k, w / w.sum(1)[:, None]


def turn(A, B, w):
    """重み w の点の組 A → B に、いちばん合う回転と中心（点ごと）"""
    a, b = (w[:, :, None] * A).sum(1), (w[:, :, None] * B).sum(1); U, _, V = np.linalg.svd(np.einsum("nk,nki,nkj->nij", w, A - a[:, None], B - b[:, None])); V[:, 2] *= np.sign(np.linalg.det(U @ V))[:, None]; return np.swapaxes(U @ V, 1, 2), a, b


def follow(base, X, T, Y, F, say=lambda *_: None):
    """立ち姿の布 (X, T) を肌に付けて動かす。Y(f) は、コマ f の肌の点。F はコマの数 → (コマ, 点, 3)"""
    s = Skin(base); k, w = s.bind(X); L = smoother(X, T); low = X[T].min((0, 1)) - .05; high = X[T].max((0, 1)) + .05; ft = s.f.T[((s.V[s.f.T] > low) & (s.V[s.f.T] < high)).all((1, 2))]; at = k[:, 0]

    def gaps(P, S):
        """布の点ごとの、肌の面からの高さと向き。別の所の肌が相手なら、見ない"""
        c, t = Tree(S, ft).near(P); n = face_normal(S, ft[t]); return ((P - c) * n).sum(1), n, np.linalg.norm(s.V[ft[t][:, 0]] - s.V[at], axis=1) < NEAR

    def poke(P, S, use):
        """布の面より外へ出た肌の点 → 布の点ごとに、外へ動かす量"""
        c, t = Tree(P, T).near(S[use]); n = face_normal(P, T[t]); h = ((S[use] - c) * n).sum(1); r = np.linalg.norm(S[use] - c, axis=1); ok = (h > -LEAST) & (h < .01) & (r < abs(h) + .001) & (np.linalg.norm(s.V[use] - X[T[t][:, 0]], axis=1) < NEAR); D = np.zeros_like(P); m = np.zeros(len(P))
        for v in range(3): j = T[t[ok], v]; o = np.argsort(h[ok]); m[j[o]] = np.maximum(m[j[o]], h[ok][o] + LEAST + 1e-4); D[j[o]] = n[ok][o]
        return D * m[:, None]
    def untie(P, S):
        """肌と交わった布の面を、肌の面の外へ少しずつ出す。自分との新しい重なりが増えた形は選ばない"""
        best = None
        for r in range(UNTIE + 1):
            q, own = crossing(P, T, S, ft), crossing(P, T, GA=T); bad = float(q["length"].sum() + own["length"].sum())
            if best is None or bad < best[0]: best = bad, P
            if r == UNTIE or not bad or bad > best[0] * 1.5: break
            D = np.zeros_like(P); m = np.zeros(len(P)); u, w_ = q["j"], own["j"]
            for i, V, G, fine, out in ((q["i"], S, ft[u], np.linalg.norm(s.V[ft[u][:, 0]] - X[T[q["i"]][:, 0]], axis=1) < NEAR, LEAST), (own["i"], P, T[w_], True, LEAST / 4), (w_, P, T[own["i"]], True, LEAST / 4)):      # 肌の外へ出す・折れ目の向かい側の布の手前へ戻す
                t = T[i]; n = face_normal(V, G); h = np.einsum("fvj,fj->fv", P[t] - V[G[:, :1]], n)
                for v in range(3): c = (h[:, v] < out) & fine; np.add.at(D, t[c, v], n[c] * np.clip(out - h[c, v], 0, .002)[:, None]); np.add.at(m, t[c, v], 1)
            P = P + D / np.maximum(m, 1)[:, None] * .7
        return best[1]
    h0 = gaps(X, s.V)[0] if len(ft) else None; keep = None if h0 is None else np.where(h0 > -DEEP, np.clip(h0 * KEEP, LEAST, .0015), h0); use = np.unique(ft) if len(ft) else np.zeros(0, int); use = use[cKDTree(X).query(s.V[use])[0] < .03] if len(use) else use
    if len(use): c, t = Tree(X, T).near(s.V[use]); use = use[((s.V[use] - c) * face_normal(X, T[t])).sum(1) < DEEP]      # 立ち姿で、布の内側にある肌だけを相手にする（少しはみ出した肌は、覆い直す）
    done = []

    def one(f):
        S = np.asarray(Y(f), "f8"); R, a, b = turn(s.V[k], S[k], w); P = b + np.einsum("nij,nj->ni", R, X - a)
        for r in range(ROUNDS if len(ft) else 0):
            h, n, ok = gaps(P, S); D = n * (np.clip(keep - h, 0, .006) * ok)[:, None]; hit = np.linalg.norm(D, axis=1) > 2e-5
            if len(use): E = poke(P, S, use); q = np.linalg.norm(E, axis=1) > np.linalg.norm(D, axis=1); D[q] = E[q]; hit |= q
            if not hit.any(): break
            for _ in range(2): D = np.where(hit[:, None], D, L @ D)      # 押した所だけが角にならないよう、まわりへなだらかに広げる
            P = P + D
        P = untie(P, S) if len(ft) else P
        done.append(f)
        if len(done) % 30 == 0: say(f"肌に沿わせる {len(done)}/{F}")
        return P.astype("f4")
    with ThreadPoolExecutor(3) as e: return np.stack(list(e.map(one, range(F))))
