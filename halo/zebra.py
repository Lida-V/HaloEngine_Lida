# Copyright (c) 2026 Lida
"""面のなめらかさを、縞の映り込みで見る。なめらかな面では縞がなめらかに流れ、ぼこぼこ・段・角ばりがあると、縞が波打ち・折れ・途切れる。

無地の図では、浅い凹凸（0.5mm ほど）は影に出にくく、向きを変えたときだけぼこぼこに見える。縞なら1枚で分かる。
  draw(V, T, yaw, at, span) → 画像（V は m、at は見る中心、span は縦の範囲 m）
  rough(V, T, where) → 荒れの数（面の曲がり方が、隣で急に変わる量。度/cm）
  lumpy(V, T, where) → ぼこぼこの広さを見る数（半径 2cm の荒れの平均。布の縁と、向かい合う深い折れ目は除く）
直し方は form.json の polish（halo/body/polish.py）。体にぴったりの布は under の wave"""
import numpy as np


def weld(V, T, tol=1e-6):
    """同じ場所の点をまとめる → (点, 面)"""
    _, g = np.unique(np.round(np.asarray(V, float) / tol).astype(np.int64), axis=0, return_inverse=True); g = g.ravel(); c = np.bincount(g); X = np.stack([np.bincount(g, V[:, k]) for k in range(3)], 1) / c[:, None]; F = g[np.asarray(T)]
    return X, F[(F[:, 0] != F[:, 1]) & (F[:, 1] != F[:, 2]) & (F[:, 2] != F[:, 0])]


def normals(X, F):
    """点の向き。面の角の大きさで重みを付けるので、三角の割り方に左右されにくい"""
    n = np.zeros_like(X); u = lambda a: a / np.maximum(np.linalg.norm(a, axis=1), 1e-12)[:, None]; f = u(np.cross(X[F[:, 1]] - X[F[:, 0]], X[F[:, 2]] - X[F[:, 0]]))
    for k in range(3): a, b = u(X[F[:, (k + 1) % 3]] - X[F[:, k]]), u(X[F[:, (k + 2) % 3]] - X[F[:, k]]); np.add.at(n, F[:, k], f * np.arccos(np.clip((a * b).sum(1), -1, 1))[:, None])
    return u(n)


def _edges(F, m):
    E = np.unique(np.sort(np.concatenate([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]]), 1), axis=0); return E, np.maximum(np.bincount(E.ravel(), minlength=m), 1)[:, None]


def rough(V, T, where=None):
    """荒れ：曲がり方（隣との向きの差 度/cm）を点ごとに出し、まわり2輪の平均からのずれ → (点, 荒れ)。where は点を選ぶ関数"""
    X, F = weld(V, T); n = normals(X, F); E, d = _edges(F, len(X)); L = np.maximum(np.linalg.norm(X[E[:, 0]] - X[E[:, 1]], axis=1), 1e-4); s = ((n[E[:, 1]] - n[E[:, 0]]) * (X[E[:, 1]] - X[E[:, 0]])).sum(1) / (L * np.maximum(L, .003))      # 曲率（1/m）。3mm より短い辺は、点のわずかなずれが大きな曲がりに化けるので、3mm として測る
    c = (np.bincount(E.ravel(), np.repeat(s, 2), len(X))[:, None] / d).ravel(); a = c.copy()
    for _ in range(2): a = np.bincount(np.r_[E[:, 0], E[:, 1]], np.r_[a[E[:, 1]], a[E[:, 0]]], len(X)) / d.ravel()
    r = np.degrees(np.abs(c - a) / 100); open_ = np.zeros(len(X), bool); q, k = np.unique(np.sort(np.concatenate([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]]), 1), axis=0, return_counts=True); open_[q[k == 1].ravel()] = True; open_[E[open_[E].any(1)].ravel()] = True; open_[E[open_[E].any(1)].ravel()] = True; r[open_] = 0
    m = np.ones(len(X), bool) if where is None else where(X); return X[m], r[m]


def lumpy(V, T, where=None, size=.02, rim=.018):
    """半径 size の荒れの平均 → (点, 平均)。折り返した縁から rim 以内、面どうしが 6cm 以内で向かい合う所（谷・わき）、真下を向く所（股の下）、1cm で 60 度より曲がる谷・折れ目は除く"""
    from scipy.spatial import cKDTree; from .core.geom import Tree
    X, F = weld(V, T); P, r = rough(V, T, where); q = X[F]; n = np.cross(q[:, 1] - q[:, 0], q[:, 2] - q[:, 0]); n /= np.maximum(np.linalg.norm(n, axis=1), 1e-15)[:, None]
    E = np.sort(np.concatenate([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]]), 1); a = np.tile(np.arange(len(F)), 3); o = np.lexsort((E[:, 1], E[:, 0])); E, a = E[o], a[o]; j = np.flatnonzero((E[1:] == E[:-1]).all(1)); u = np.unique(E[j[(n[a[j]] * n[a[j + 1]]).sum(1) < .8]]); ok = cKDTree(X[u]).query(P)[0] > rim if len(u) else np.ones(len(P), bool); near = np.zeros(len(X), bool); near[u] = True
    for _ in range(3): near[E[near[E].any(1)].ravel()] = True      # 網目が粗い所では、縁の折れが 2 つ先の点の数にまで入る
    if len(P): k = cKDTree(X).query(P)[1]; N = normals(X, F)[k]; ok &= ~near[k]; hit = Tree(X, F).ray(P + N * .002, N, .06)[0] < .06; ok &= N[:, 2] > -.5; ok &= cKDTree(P[hit]).query(P)[0] > .012 if hit.any() else True      # 谷の底も、向かい合う面のすぐそばなら除く
    if ok.any(): t = cKDTree(P); i = np.flatnonzero(ok); ok[i] = [not (np.abs(N[j] @ N[k_]) < .5).any() for k_, j in zip(i, t.query_ball_point(P[i], .01))]      # 1cm で 60 度より曲がる所は、わざと作った谷や折れ目
    P, r = P[ok], np.minimum(r[ok], 12.); return (P, np.array([r[i].mean() for i in cKDTree(P).query_ball_point(P, size)])) if len(P) else (P, r)


def draw(V, T, yaw=180., at=(0, 0, .85), span=.28, size=(480, 520), bands=11, pitch=0.):
    """縞を映した図。yaw 0 が正面、180 が真後ろ（平行投影）"""
    X, F = weld(V, T); n = normals(X, F); a, b = np.radians(yaw), np.radians(pitch); f = np.array([np.cos(a) * np.cos(b), np.sin(a) * np.cos(b), np.sin(b)]); r = np.array([-np.sin(a), np.cos(a), 0]); u = np.cross(f, r); W, H = size; k = H / span; P = X - np.asarray(at, float); S = np.stack([W / 2 + P @ r * k, H / 2 - P @ u * k], 1); z = P @ f; M = np.stack([n @ r, n @ u, n @ f], 1)
    im = np.full((H, W, 3), 236.); zb = np.full((H, W), -1e9); q = S[F]; ar = (q[:, 1, 0] - q[:, 0, 0]) * (q[:, 2, 1] - q[:, 0, 1]) - (q[:, 2, 0] - q[:, 0, 0]) * (q[:, 1, 1] - q[:, 0, 1]); lo = np.maximum(np.floor(q.min(1)).astype(int), 0); hi = np.minimum(np.ceil(q.max(1)).astype(int) + 1, [W, H])
    for i in np.flatnonzero((np.abs(ar) > 1e-6) & (hi > lo).all(1) & (M[F, 2].mean(1) > 0)):
        x, y = np.meshgrid(np.arange(lo[i, 0], hi[i, 0]) + .5, np.arange(lo[i, 1], hi[i, 1]) + .5); A, B, C = q[i]; v = ((x - A[0]) * (C[1] - A[1]) - (C[0] - A[0]) * (y - A[1])) / ar[i]; w = ((B[0] - A[0]) * (y - A[1]) - (x - A[0]) * (B[1] - A[1])) / ar[i]; t = 1 - v - w; g = (t >= -1e-6) & (v >= -1e-6) & (w >= -1e-6)
        if not g.any(): continue
        j = (y[g] - .5).astype(int), (x[g] - .5).astype(int); wt = np.stack([t[g], v[g], w[g]], 1); d = wt @ z[F[i]]; o = d > zb[j]
        if not o.any(): continue
        j = j[0][o], j[1][o]; zb[j] = d[o]; e = wt[o] @ M[F[i]]; e /= np.maximum(np.linalg.norm(e, axis=1), 1e-9)[:, None]; h = np.arcsin(np.clip(e[:, 1] * .8 + e[:, 0] * .6, -1, 1)) / np.pi * bands * 2; im[j] = (70 + 150 * np.clip(.5 + 3 * np.sin(h * np.pi), 0, 1) * 1.)[:, None] * (.55 + .45 * e[:, 2:3])
    return im.clip(0, 255).astype(np.uint8)


def run(folder, out, part=None, z=(72, 98), views=(180, 140, 100, 0)):
    """作品の人物を、縞の図にする（halo zebra）。part は部品の名前（無ければ肌）、z は見る高さ cm"""
    from pathlib import Path; from PIL import Image; from . import notes
    b = notes.Scene(str(folder)).base; name = part or b.face.name
    if name not in b.parts: raise ValueError(f"部品 {name} がありません（{'、'.join(list(b.parts)[:40])}）")
    p = b.parts[name]; lo, hi = (float(v) / 100 for v in z)
    if not lo < hi: raise ValueError("--z は 下 上（cm）の順で書いてください")
    P, r = lumpy(p.V, p.T, lambda X: (X[:, 2] > lo) & (X[:, 2] < hi)); im = np.concatenate([draw(p.V, p.T, v, (0, 0, (lo + hi) / 2), (hi - lo) * 1.05) for v in views], 1); Path(out).parent.mkdir(parents=True, exist_ok=True); Image.fromarray(im).save(out)
    k = int(r.argmax()) if len(r) else None; return {"部品": name, "図": str(out), "荒れ 度/cm": None if k is None else {"中央": round(float(np.median(r)), 1), "最大": round(float(r[k]), 1), "最大の場所 cm（前後・左右・高さ）": (P[k] * 100).round(1).tolist()}, "目安": "最大 2.7 以下。図では、縞が波打たず、途切れずに流れていればよい"}
