# Copyright (c) 2026 Lida
"""計算した1枚の布 → 表示用の布。裏地は、折れ目や重なりで間が狭い所だけ薄くする（厚みをそのまま戻すと、そこで新しい重なりが生まれる）"""
import copy
from concurrent.futures import ThreadPoolExecutor
import numpy as np
from scipy.ndimage import minimum_filter1d, uniform_filter1d
from scipy.spatial import cKDTree
from ..core.geom import Tree
from ..quality.cross import crossing
from .person import sample
from . import cling
from .sheet import dense, frames, spots
from .spec import cloths
TOUCH = 1.5e-4      # 同じ布の同じ場所の表と裏が、これ（m）より浅く触れる分は数えない
THIN = 5e-5         # 裏地の厚みの下限 m
STRAY = .005        # 計算の布からこれ（m）より離れた表示の点は、上に着た服の下に切れ残った面。計算の布に付けず、今の位置のままにする


class Bind:
    """表示用の部品 parts の点を、計算の布 S に付ける"""
    def __init__(s, g, S, parts):
        s.names = [n for n in cloths(g) if n in parts]; s.th = g["thick_mm"] / 1000; s.m = {}
        for n in s.names:
            p, R, T = parts[n], S[n]["R"], S[n]["T"]; G = frames(R, T); V = p.V.astype("f8"); d, k = cKDTree(np.vstack([R, R - G[:, :, 2] * s.th])).query(V); back = k >= len(R); k %= len(R); i, j = np.r_[T[:, 0], T[:, 1], T[:, 2]], np.r_[T[:, 1], T[:, 2], T[:, 0]]
            s.m[n] = dict(T=T, S=p.T, k=k, loc=np.einsum("nji,nj->ni", G[k], V - R[k]), back=back, stray=np.flatnonzero(d > STRAY), w=spots(p.V)[p.T], g=spots(R), e=(np.r_[i, j], np.r_[j, i]))

    def place(s, X, th, F=None):
        """計算の点 X と裏地の厚み th → 表示の点"""
        o = {}
        for n in s.names: m = s.m[n]; G = F[n] if F else frames(X[n], m["T"]); l = m["loc"].copy(); l[m["back"]] *= (th[n][m["k"][m["back"]]] / s.th)[:, None]; o[n] = X[n][m["k"]] + np.einsum("nij,nj->ni", G[m["k"]], l)
        return o

    def hit(s, Y, a, c, fresh=None):
        """表示の布 a と c の交わり（同じ場所の表裏が触れるだけの分は除く）。fresh {布: 面ごとの印} を渡すと、印の付いた面が関わる組だけを調べる"""
        la, lc = (None, None) if fresh is None else (np.where(fresh[n], -1, 0) for n in (a, c)); q = crossing(Y[a], s.m[a]["S"], GA=s.m[a]["w"], labelA=la) if a == c else crossing(Y[a], s.m[a]["S"], Y[c], s.m[c]["S"], labelA=la, labelB=lc)
        if a == c and len(q["i"]): m = s.m[a]; u, v = (m["g"][m["k"][m["S"][q[x]]]] for x in "ij"); keep = ~((u[:, :, None] == v[:, None, :]).any((1, 2)) & (q["depth"] < TOUCH)); q = {x: v[keep] for x, v in q.items()}
        return q

    def thick(s, X, rounds=4, skin=None, deep=False):
        """→ {布: 点ごとの裏地の厚み}。交わる所だけを薄くしていく。skin (点, 面) を渡すと、肌までの空きにも収める"""
        N = s.names; F = {n: frames(X[n], s.m[n]["T"]) for n in N}; o = np.cumsum([0] + [len(X[n]) for n in N]); W = [(X[n], s.m[n]["T"]) for n in N] + ([skin] if skin else []); tr = Tree(np.vstack([v for v, _ in W]), np.vstack([t + a for (_, t), a in zip(W, np.cumsum([0] + [len(v) for v, _ in W]))])); th = {}
        for n in N:      # 裏の側の空き：まうしろと、斜め4方向
            t, u, z = (F[n][:, :, i] for i in range(3)); room = np.full(len(z), .01)
            for a, c in ((0, 0), (.6, 0), (-.6, 0), (0, .6), (0, -.6)): d = -z + a * t + c * u; d /= np.linalg.norm(d, axis=1)[:, None]; room = np.minimum(room, tr.ray(X[n] + d * 3e-5, d + 0., .01)[0])
            th[n] = np.clip(room * .42, THIN * 3, s.th)
        live = [(a, c) for i, a in enumerate(N) for c in N[i:]]; best = fresh = None; near = list(N) if deep else []
        for _ in range(rounds):
            Y = s.place(X, th, F); left = 0.; hot = {n: np.zeros(len(X[n]), bool) for n in N}; nxt = []
            for a, c in live:
                q = s.hit(Y, a, c, fresh)
                if len(q["i"]): left += float(q["length"].sum()); nxt.append((a, c)); hot[a][s.m[a]["k"][s.m[a]["S"][q["i"]]].ravel()] = True; hot[c][s.m[c]["k"][s.m[c]["S"][q["j"]]].ravel()] = True
            touch = []
            for n in near:      # 空きは点の所でしか測っていない。大きな面の途中で体と交わる裏地も薄くする
                T = s.m[n]["S"]; q = crossing(Y[n], T, *skin); k = s.m[n]["back"][T[q["i"]]].any(1)
                if k.any(): left += float(q["length"][k].sum()); touch.append(n); hot[n][s.m[n]["k"][T[q["i"][k]]].ravel()] = True
            near = touch
            if best is None or left < best[0]: best = left, {n: v.copy() for n, v in th.items()}
            if not nxt and not near: break
            live = nxt; fresh = {n: hot[n][s.m[n]["k"][s.m[n]["S"]]].any(1) for n in N}      # 交わった面の点は、必ず hot に入る。ほかの面どうしは動かないので調べ直さない
            for n in N: h = hot[n]; i, j = s.m[n]["e"]; g = h.copy(); g[j[h[i]]] = True; th[n] = np.maximum(np.where(h, th[n] * .45, np.where(g, th[n] * .75, th[n])), THIN)
        return best[1]


class Ride:
    """布に載っている飾りを、立ち姿でいちばん近い布の点4つに付けて動かす"""
    def __init__(s, g, S, parts):
        s.on = [n for n in cloths(g) if n not in g["still"]]; V = np.vstack([S[n]["R"] for n in s.on]); G = np.concatenate([frames(S[n]["R"], S[n]["T"]) for n in s.on]); s.T = {n: S[n]["T"] for n in s.on}; tr = cKDTree(V); s.m = {}; s.far = {}
        for n in g["ride"]: q = parts[n].V.astype("f8"); d, k = tr.query(q, 4); w = 1 / (d + 1e-4) ** 2; s.m[n] = k, w / w.sum(1)[:, None], np.einsum("nkji,nkj->nki", G[k], q[:, None] - V[k]); s.far[n] = float(np.quantile(d[:, 0], .5))

    def place(s, X): V = np.vstack([X[n] for n in s.on]); G = np.concatenate([frames(X[n], s.T[n]) for n in s.on]); return {n: ((V[k] + np.einsum("nkij,nkj->nki", G[k], l)) * w[:, :, None]).sum(1) for n, (k, w, l) in s.m.items()}


def parts_of(base, g):
    """表示に使う部品 {名前: 部品}。fine の布は、面を減らす前の細かい網目"""
    return {n: dense(base.parts[n]) if n in g["fine"] else base.parts[n] for n in cloths(g) + g["ride"]}


def show(base, g, S, scene, Y, motion, say=lambda *_: None, body=None):
    """body [(部品, 面)] を渡すと、裏地の厚みを体までの空きにも収める。計算の結果 Y {布: (コマ,点,3)} を、動きのコマごとの表示の点にする → ({部品: (コマ,点,3)}, {布: 裏地の厚み (コマ,点)})"""
    P = parts_of(base, g); B = Bind(g, S, P); R = Ride(g, S, P); t = (round(g["lead"] * motion.fps) + np.arange(len(motion))) / motion.fps * scene["fps"]; Z = {n: sample(Y[n], t).astype("f8") for n in B.names}; F = len(motion); at = lambda f: {n: Z[n][f] for n in B.names}
    for c in scene["cloths"]:      # 密着する所は、動きのコマそのものの肌に合わせ直す。計算のコマの間を直線でつなぐと、速く振る脚で数 mm ずれて肌へ沈む
        if c.get("stick") is not None: X, x = c["stick"]; n = c["name"]; E = cling.follow(base, S[n]["V"], S[n]["T"], lambda f: motion.at(base.face, [f])[0], F, say); Z[n] = Z[n] + (E - sample(X, t)) * x[:, None]
    ft = None
    if g["cling"]: V = base.face.V[base.face.T]; Q = np.vstack([S[n]["R"] for n in g["cling"]["parts"]]); ft = base.face.T[((V > Q.min(0) - .05) & (V < Q.max(0) + .05)).all((1, 2))]
    wall = [(base.face, ft)] if ft is not None else list(body or []); WT = np.vstack([t + a for (_, t), a in zip(wall, np.cumsum([0] + [len(p.V) for p, _ in wall]))]) if wall else None; done = []

    def one(f):
        th = B.thick(at(f), skin=(np.concatenate([motion.at(p, [f])[0] for p, _ in wall]), WT) if wall else None, deep=body is not None); done.append(f)
        if len(done) % 12 == 0: say(f"表示用の布 {len(done)}/{F}")
        return th
    with ThreadPoolExecutor(3) as e: L = list(e.map(one, range(F)))
    th = {n: uniform_filter1d(minimum_filter1d(np.stack([a[n] for a in L]), 5, 0, mode="nearest"), 5, 0, mode="nearest") for n in B.names}      # 前後のコマの薄い方へ合わせてからならす（ちらつかせない）
    with ThreadPoolExecutor(3) as e: O = list(e.map(lambda f: {**B.place(at(f), {n: th[n][f] for n in B.names}), **R.place(at(f))}, range(F)))
    O = {n: np.stack([o[n] for o in O]).astype("f4") for n in O[0]}
    for n in B.names:
        if len(k := B.m[n]["stray"]): O[n][:, k] = motion.at(P[n], k=k)
    return O, th
