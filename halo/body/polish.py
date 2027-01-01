# Copyright (c) 2026 Lida
"""面を磨く：決めた長さより短い凹凸だけを消し、それより大きな形は変えない（form.json の polish）。

平均でならす処理（smooth）は、回数を増やすと丸みまでやせ、少ないと凹凸が残る。ここでは曲がり方の急な変わりを、面の広さを量って一度に解くので、
消える凹凸の長さを mm で書ける。長さ wave の波は半分、その半分の長さの波は 17 分の 1 になる。2 倍の長さの波は 94% 残る。
  {"polish": {"z": [70, 98], "wave": 40, "keep": [{"path": [[-4, 3, 80], [-5, 8, 79.5]], "r": 14, "wave": 12}]}}
    z：高さ cm の帯（腕と手は除く）。on："back"・"front" で、体の後ろ側・前側だけにする。wave：これより短い凹凸を消す（mm）。keep：残したい折れ目の線と、そのまわり r mm での wave
  {"polish": {"z": [66, 104], "wave": 60, "pose": ["hip"]}}
    pose：形は変えず、曲げたときの補正（Pose.hip.* など）の動きの方を磨く。脚を上げたときだけ面や縁が波打つのを直す。raised・even の後に書く
効いたかは halo/zebra.py の縞の図と、荒れの数で見る"""
import numpy as np

KEYS = {"z", "wave", "keep", "feather", "pose", "on"}


def solve(X, F, wave, move, of=None):
    """X（点、m）を磨く。of を書くと、X の形の上に載った量 of（点ごとの動きなど）の方を磨いて返す。wave は点ごとの長さ m、move は点ごとの動かしてよい割合 0〜1（0 の点は動かない）"""
    from scipy.sparse import coo_matrix, diags; from scipy.sparse.linalg import splu
    m = len(X); hot = move > 1e-4; near = hot.copy()
    for _ in range(2): near[F[near[F].any(1)].ravel()] = True      # 2 つ外の点まで、曲がり方を測るのに使う
    T = F[near[F].all(1)]; C, A = [], np.zeros(m)
    for k in range(3):
        i, j, o = T[:, k], T[:, (k + 1) % 3], T[:, (k + 2) % 3]; a, b = X[i] - X[o], X[j] - X[o]; c = np.linalg.norm(np.cross(a, b), axis=1); w = np.clip((a * b).sum(1) / np.maximum(c, 1e-14), .05, 6) / 2; C.append((i, j, w)); np.add.at(A, o, c / 6)
    i, j, w = (np.concatenate(q) for q in zip(*C)); W = coo_matrix((np.r_[w, w], (np.r_[i, j], np.r_[j, i])), (m, m)).tocsr(); L = diags(np.asarray(W.sum(1)).ravel()) - W; A = np.maximum(A, A[A > 0].min() if (A > 0).any() else 1.)
    t = diags((np.asarray(wave) / (2 * np.pi)) ** 2); B = t @ L; M = (diags(A) + B.T @ diags(1 / A) @ B).tocsr(); f = np.flatnonzero(hot); r = np.flatnonzero(near & ~hot); G = X if of is None else of; Y = G.copy(); Y[f] = splu(M[f][:, f].tocsc()).solve(A[f, None] * G[f] - M[f][:, r] @ G[r]); return G + (Y - G) * move[:, None]


def free(X, F):
    """磨いてよい割合。両脚の間の、下を向いた細い所は 0（点が真ん中へ寄って網目が詰まり、脚を上げたとき何倍にも伸びる）"""
    from .form import ramp; from ..zebra import normals
    return 1 - ramp(-normals(X, F)[:, 2], .05, .35) * (1 - ramp(np.abs(X[:, 1]), .03, .05))


def make(b, q):
    """体の肌を磨く → {"最大mm", "平均mm"}"""
    from scipy.spatial import cKDTree; from .form import ramp
    p = b.face; g = p.weld if p.weld is not None else np.arange(len(p.V)); m = g.max() + 1; n = np.maximum(np.bincount(g, minlength=m), 1)[:, None]; mean = lambda X: np.stack([np.bincount(g, X[:, k], m) for k in range(X.shape[1])], 1) / n; X = mean(p.V); F = g[p.T]; F = F[(F[:, 0] != F[:, 1]) & (F[:, 1] != F[:, 2]) & (F[:, 2] != F[:, 0])]
    arm = mean(np.clip(sum((w for k, w in p.W.items() if k.startswith(("UpperArm", "Forearm", "Hand"))), np.zeros(len(p.V))), 0, 1)[:, None])[:, 0]; z = X[:, 2] * 100; lo, hi = q["z"]; e = float(q.get("feather", 4)); w = ramp(z, lo, lo + e) * (1 - ramp(z, hi - e, hi)) * (arm < .02); wave = np.full(m, float(q["wave"]) / 1000)
    if q.get("on"): t = ramp(X[:, 0] * 100, -3, 1); w = w * (1 - t if q["on"] == "back" else t)
    for k in q.get("keep", []):
        P = np.reshape(k["path"], (-1, 3)) / 100; P = np.concatenate([np.linspace(u, v, 24) for u, v in zip(P[:-1], P[1:])]) if len(P) > 1 else P; d = np.min([cKDTree(P * [1, s, 1]).query(X)[0] for s in (1, -1)], 0); r = k["r"] / 1000; t = ramp(d, .4 * r, 2.4 * r); wave = np.minimum(wave, k["wave"] / 1000 * (1 - t) + wave * t)
    w = w * free(X, F)
    if q.get("pose"):
        L = [k for k in p.keys if k.startswith(tuple("Pose." + n for n in q["pose"]))]
        if not L: raise ValueError(f"polish.pose：{'・'.join(q['pose'])} で始まる曲げの補正がありません")
        d = np.concatenate([mean(p.keys[k]) for k in L], 1); e = solve(X, F, wave, w, d) - d
        for i, k in enumerate(L): p.keys[k] = p.keys[k] + e[g, 3 * i:3 * i + 3]
        a = np.linalg.norm(e.reshape(m, -1, 3), axis=2)[w > .5] * 1000; return {"最大mm": round(float(a.max()), 2), "平均mm": round(float(a.mean()), 2)}
    D = solve(X, F, wave, w) - X; p.V = p.V + D[g]; a = np.linalg.norm(D[w > .5], axis=1) * 1000; return {"最大mm": round(float(a.max()), 2), "平均mm": round(float(a.mean()), 2)} if len(a) else {}


def validate(q):
    if set(q) - KEYS: raise ValueError(f"polish に使えない指定です：{'・'.join(sorted(set(q) - KEYS))}")
    if len(q.get("z", [])) != 2 or not q["z"][0] < q["z"][1]: raise ValueError("polish.z は [下, 上]（cm）で書いてください")
    if q.get("on") not in (None, "back", "front"): raise ValueError('polish.on は "back" か "front" で書いてください')
    if not 5 <= float(q.get("wave", 0)) <= 200: raise ValueError("polish.wave（消す凹凸の長さ）は 5〜200 mm で書いてください")
    if "pose" in q and (not isinstance(q["pose"], list) or not q["pose"]): raise ValueError('polish.pose は ["hip"] のように、補正の名前の並びで書いてください')
    for k in q.get("keep", []):
        if set(k) - {"path", "r", "wave"} or not {"path", "r", "wave"} <= set(k): raise ValueError('polish.keep は {"path": [[前後, 左右, 高さ], …], "r": mm, "wave": mm} で書いてください')
