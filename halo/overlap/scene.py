# Copyright (c) 2026 Lida
"""ほどいた立ち姿と動きから、計算の場面を作る。

場面 = dict(fps, seconds, cloths=[dict(name, V 始めの形, R 元の長さ, T 面, X 目標の動き (コマ,点,3), pull 引く強さ, off 体から空ける m, fixed 全部を目標のまま動かす, pin 点ごとの同じ印（省ける）)], body=dict(X (コマ,点,3), T))
人物が要らない自作の布も、この形で書けば solver.solve へ渡せる"""
import copy
import numpy as np
from scipy.spatial import cKDTree
from ..core.geom import Tree
from . import cling, hard
from .person import sample, subset
from .sheet import cut, face_normal, front, full
from .spec import cloths
FPS = 30      # 目標の動きの細かさ
NEAR = .25    # skin を省いたとき、立ち姿の布からこれ（m）以内の肌を当てる


def source(base, g, n):
    """計算に使う部品。動かさない布は、fine でなければ今の表示の網目をそのまま相手にする"""
    p = base.parts[n]
    if n in g["still"] and n not in g["fine"]: p = copy.copy(p); p.lost = None
    return p


def sheets(base, g):
    """→ {布: dict(k 点の番号, T 面, R 立ち姿の点)}"""
    o = {}
    for n in cloths(g): p = source(base, g, n); k, T = front(p); o[n] = dict(k=k, T=T, R=full(p)[0][k])
    return o


def skin(base, g, S):
    """当てる肌の面と、体に沿った部品 → [(部品, 面)]"""
    f, q = base.face, g["skin"]
    if q is None: d = cKDTree(np.concatenate([S[n]["R"] for n in cloths(g)])).query(f.V, distance_upper_bound=NEAR)[0]; use = np.isfinite(d)[f.T].all(1)
    else: (how, L), = q.items(); w = sum((np.asarray(v, "f8") for n, v in f.W.items() if n.startswith(tuple(L)) == (how == "bones")), np.zeros(len(f.V))); use = (w[f.T] > .4).all(1)
    if not use.any(): raise ValueError(f"組「{g['name']}」: 当てる肌がありません。skin の骨の名前を確かめてください")
    return [subset(f, use), *(subset(base.parts[n], np.arange(len(base.parts[n].T))) for n in g["skin_with"])]


def times(g, motion):
    """→ (立ち姿からの助走, 計算のコマに当たる動きのコマ番号)"""
    m = round(g["lead"] * motion.fps); n = m + len(motion); return motion.lead(m), np.arange(int((n - 1) / motion.fps * FPS + 1e-6) + 1) / FPS * motion.fps


def body(parts, motion, lead, t, cover=True):
    """体の動きと面。cover なら、立ち姿で、ほかの面にすぐ覆われる面は外す"""
    X = np.concatenate([sample(np.concatenate([lead.at(p), motion.at(p)]), t) for p, _ in parts], 1).astype("f4"); T = np.vstack([a + i for (_, a), i in zip(parts, np.cumsum([0] + [len(p.V) for p, _ in parts]))])
    A = X[0].astype("f8"); n = face_normal(A, T); far = Tree(A, T).ray(A[T].mean(1) + n * 1e-4, n + 0., .02)[0]; T = T[~(far < .02)] if cover else T; k, T = np.unique(T, return_inverse=True); return X[:, k], T.reshape(-1, 3)


def near_two(lead, motion, p, t):
    """コマ番号 t（小数）の前後2コマの、部品 p の点。立ち姿からの助走 lead の続きに motion がある"""
    m, n = len(lead), len(lead) + len(motion); i = min(int(t), n - 1); return np.concatenate([lead.at(p, [j]) if j < m else motion.at(p, [j - m]) for j in (i, min(i + 1, n - 1))])


def hold(base, g, V, axis):
    """縫い付けた所の割合 0〜1"""
    h = g["hold"]
    if h is None: return np.zeros(len(V))
    lo, hi = np.array(h.get("edge_cm") or h["cm"]) / 100
    if "near" in h: d = cKDTree(base.parts[h["near"]].V).query(V)[0]
    else:      # 上の縁（軸の始まりに近い端）からの距離を、軸のまわりの向きごとに測る
        line, c, d, u = axis.foot(V); v = V - c; x = np.where(np.abs(d[:, 2:]) > .7, [[1., 0, 0]], [[0., 0, 1.]]); x = x - d * (x * d).sum(1)[:, None]; y = np.cross(d, x); a = np.round(np.degrees(np.arctan2((v * y).sum(1), (v * x).sum(1))) / 5).astype(int) % 72 + 72 * line; top = np.full(a.max() + 1, np.inf); np.minimum.at(top, a, u); d = u - top[a]
    return np.clip((hi - d) / (hi - lo), 0, 1)


def build(base, g, S, axis, motion, say=lambda *_: None):
    """S: ほどいた布 {名前: dict(k, T, R, V)} → (場面, 覚え書き)"""
    lead, t = times(g, motion); note = {}
    BX, BT = body(skin(base, g, S), motion, lead, t); near = Tree(BX[0].astype("f8"), BT); goal = {}
    for c in cloths(g):
        if not (g["hard"] and c in g["hard"]["parts"]): q = cut(source(base, g, c), S[c]["k"]); goal[c] = (sample(np.concatenate([lead.at(q), motion.at(q)]), t) + (S[c]["V"] - S[c]["R"])).astype("f4"); say(f"目標 {c}")
    if g["hard"]:
        h = g["hard"]; walls = [(goal[c], S[c]["T"]) for c in h["avoid"]] + [(BX, BT)]
        for c in h["parts"]:
            X, M = hard.carry(S[h["on"]]["V"], goal[h["on"]], S[c]["V"], axis, np.array(h["band_cm"]) / 100)
            if c in h["dodge"]: X, note[c] = hard.dodge(walls, S[c]["V"], S[c]["T"], X, M, axis, base.parts[h["root"]].V.astype("f8"), h["out_deg"], h["side_deg"]); say(f"曲げ {c}")
            goal[c] = X.astype("f4")
    on = {c: cling.share(base, g, c, S[c]["V"]) for c in g["move"]}; stick = {}
    if any(x.any() for x in on.values()):      # 密着する所は、肌の動きから目標を作り直す
        f = base.face; skin_ = lambda i: sample(near_two(lead, motion, f, t[i]), np.array([t[i] % 1]))[0]
        for c, x in on.items():
            if x.any(): stick[c] = cling.follow(base, S[c]["V"], S[c]["T"], skin_, len(t), say); goal[c] = (goal[c] + (stick[c] - goal[c]) * x[:, None]).astype("f4"); note.setdefault("肌に沿う割合", {})[c] = round(float((x > .999).mean()), 2)
    L = []; lo, hi = g["pull"]
    for c in cloths(g):
        V = S[c]["V"]; free = c in g["move"]; gap = np.linalg.norm(near.near(V)[0] - V, axis=1); s = hold(base, g, V, axis) if free else np.ones(len(V)); x = on[c] if free else np.zeros(len(V)); pin = x > .999
        L.append(dict(name=c, V=V, R=V, T=S[c]["T"], X=goal[c], fixed=not free or bool(pin.all()), pin=pin, pull=np.maximum(lo + (hi - lo) * s, x) if free else s, off=np.where(pin, -1., np.clip(gap * .8, .0005, .005)) if free else np.full(len(V), -1.), **({"stick": (stick[c], x)} if c in stick else {})))
        if free and max(s.max(), x.max()) == 0: note.setdefault("縫い付けた所が無い布", []).append(c)
    return dict(fps=FPS, seconds=(len(t) - 1) / FPS, cloths=L, body=dict(X=BX, T=BT)), note
