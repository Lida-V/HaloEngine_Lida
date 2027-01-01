# Copyright (c) 2026 Lida
"""標準素体を、生成メッシュの肌へ沿わせる。点の番号・UV・重みはそのまま使える。
肌が無い所（服で隠れた所・欠け）は、見えている所の動きをなめらかに広げて埋める。"""
import numpy as np
from scipy.sparse import coo_matrix, diags
from scipy.sparse.linalg import splu
from ..core.geom import *


def place(b, joints):
    """骨の位置 joints {骨: 点} へ、向きと長さを合わせて大まかに置く。左だけなら右は鏡で作る。戻り値 (点, 新しい骨の付け根)"""
    r = b.rig; J = {k: np.asarray(v, float) for k, v in joints.items()}
    for k in list(J):
        if k.endswith(".L"): J.setdefault(k[:-2] + ".R", J[k] * [1, -1, 1])
    H, A = r.H.copy(), np.repeat(np.eye(3)[None], len(r.names), 0); kid = dict(Shoulder="UpperArm", UpperArm="Forearm", Forearm="Hand", UpperLeg="LowerLeg", LowerLeg="Foot", Neck="Head", UpperChest="Neck")
    for i, n in enumerate(r.names):
        p = r.p[i]; base, sd = n.split(".") if "." in n else (n, None); H[i] = J[n] if n in J else (H[p] + A[p] @ (r.H[i] - r.H[p]) if p >= 0 else r.H[i]); core = base.replace("Twist1", "").replace("Twist2", "").replace("ElbowBend", "Forearm").replace("KneeBend", "LowerLeg"); k = kid.get(core); k = f"{k}.{sd}" if k and sd else k; me = f"{core}.{sd}" if sd else core
        if k and k in J and (me in J): o = r.H[r.i[k]] - r.H[r.i[me]]; t = J[k] - J[me]; a = unit(o); q = unit(t); v = np.cross(a, q); K = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]]); R = np.eye(3) + K + K @ K / (1 + a @ q); A[i] = R @ (np.eye(3) + (np.linalg.norm(t) / np.linalg.norm(o) - 1) * np.outer(a, a))
        elif p >= 0 and base != "Head": U, _, Vt = np.linalg.svd(A[p]); A[i] = U @ Vt
    M = np.einsum("bij,bkj->bki", A, np.broadcast_to(b.V, (len(H),) + b.V.shape) - r.H[:, None]) + H[:, None]; return np.einsum("vb,bvi->vi", b.W, M), H


def wrap(b, V0, TV, TT, marks=None, far=.05, stages=(60, 20, 6, 2, .8, .35, .18), it=4, skip=()):
    """V0 から始めて面 (TV,TT) へ寄せる。marks: {点の番号: 位置}（強く合わせる目印）。skip: 合わせない部位（group の名前）。戻り値 (点, 印：実際の面に合わせた点)"""
    N = b.net; n = len(V0); T = tris(b.F)[0]; e = np.concatenate([N.E, N.E[:, ::-1]]); A = coo_matrix((np.ones(len(e)), e.T), (n, n)).tocsr(); L = diags(np.ones(n)) - diags(1 / np.asarray(A.sum(1)).ravel()) @ A; K = (L.T @ L).tocsc(); tr = Tree(TV, TT); TN = normals(TV, TT); E = np.sort(np.stack([TT, np.roll(TT, -1, 1)], -1).reshape(-1, 2), 1); U, c = np.unique(E, axis=0, return_counts=True); edge = np.zeros(len(TV), bool); edge[U[c == 1].ravel()] = True; use = np.ones(n, bool); use[np.unique(b.F[np.isin(b.group, skip)])] = False
    w0 = use.astype(float); d = np.zeros((n, 3)); mk = np.array(list((marks or {}).keys()), int); mp = np.array(list((marks or {}).values()), float).reshape(-1, 3); hit = use
    for a in stages:
        lim = far * (.35 + .65 * min(1, a / 6))
        for _ in range(it):
            V = V0 + d; NV = normals(V, T); q, t = tr.near(V); bc = q[:, None] - TV[TT[t]]; nn = TN[TT[t][np.arange(n), (bc ** 2).sum(2).argmin(1)]]; D = np.linalg.norm(q - V, axis=1); bad = edge[TT[t]].sum(1) >= 1; hit = use & (D < lim) & ((NV * nn).sum(1) > .55) & ~bad; w = w0 * hit; B = w[:, None] * (q - V0); w = w.copy()
            if len(mk): w[mk] += 8; B[mk] += 8 * (mp - V0[mk])
            d = splu((diags(w + 1e-6) + a * K).tocsc()).solve(B)
    return V0 + d, hit


def report(b, V, TV, TT, hit): d = np.linalg.norm(Tree(TV, TT).near(V[hit])[0] - V[hit], axis=1) * 1000; return dict(合わせた点の割合=round(float(hit.mean()), 3), ずれ中央値mm=round(float(np.median(d)), 3), ずれ95パーセントmm=round(float(np.quantile(d, .95)), 3))
