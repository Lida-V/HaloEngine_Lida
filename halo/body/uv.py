# Copyright (c) 2026 Lida
"""面の角ごとの UV。標準の体型で1回だけ開き、uv.npz に置く（どの寸法でも同じ UV）。
体と頭は別の画像にする前提で、それぞれ 0〜1 に詰める（頭は halo-face の物と差し替わる）。"""
from pathlib import Path
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import splu
from ..core.geom import tris, unit
FILE = Path(__file__).with_name("uv.npz")


def flatten(V, T, it=25):
    """1枚の布を、長さをなるべく保って平らに開く（等角 → 形を保つ繰り返し）"""
    n, m = len(V), len(T); a, b, c = (V[T[:, k]] for k in range(3)); x = unit(b - a); z = unit(np.cross(b - a, c - a)); y = np.cross(z, x); P = np.stack([np.zeros((m, 2)), np.stack([((b - a) * x).sum(1), np.zeros(m)], 1), np.stack([((c - a) * x).sum(1), ((c - a) * y).sum(1)], 1)], 1); A2 = np.abs(P[:, 1, 0] * P[:, 2, 1])
    G = np.stack([P[:, 2] - P[:, 1], P[:, 0] - P[:, 2], P[:, 1] - P[:, 0]], 1) / np.sqrt(np.maximum(A2, 1e-16))[:, None, None]; r = np.arange(m)[:, None] * np.ones((1, 3), int); I = np.concatenate([r, r, r + m, r + m]).ravel(); J = np.concatenate([T, T + n, T + n, T]).ravel(); X = np.concatenate([G[:, :, 0], -G[:, :, 1], G[:, :, 0], G[:, :, 1]]).ravel(); M = coo_matrix((X, (I, J)), (2 * m, 2 * n)).tocsc()
    d = np.linalg.norm(V - V.mean(0), axis=1); p = int(d.argmax()); q = int(np.linalg.norm(V - V[p], axis=1).argmax()); pin = np.array([p, q, p + n, q + n]); val = np.array([0, np.linalg.norm(V[p] - V[q]), 0, 0]); fr = np.setdiff1d(np.arange(2 * n), pin); u = np.zeros(2 * n); u[pin] = val; u[fr] = splu((M[:, fr].T @ M[:, fr]).tocsc()).solve(-(M[:, fr].T @ (M[:, pin] @ val))); U = np.stack([u[:n], u[n:]], 1)
    e = P[:, [2, 0, 1]] - P[:, [1, 2, 0]]; cot = lambda s, t: (s * t).sum(1) / np.maximum(np.abs(s[:, 0] * t[:, 1] - s[:, 1] * t[:, 0]), 1e-12); w = np.stack([cot(P[:, (k + 1) % 3] - P[:, k], P[:, (k + 2) % 3] - P[:, k]) for k in range(3)], 1).clip(.05, 20); i, j = T[:, [1, 2, 0]], T[:, [2, 0, 1]]; L = coo_matrix((np.concatenate([w, w, -w, -w]).ravel(), (np.concatenate([i, j, i, j]).ravel(), np.concatenate([i, j, j, i]).ravel())), (n, n)).tocsc(); L = L + coo_matrix(([1e-6], ([0], [0])), (n, n)); S = splu(L.tocsc())
    for _ in range(it):
        f = U[j] - U[i]; C = np.einsum("tk,tka,tkb->tab", w, f, e); a_, b_ = C[:, 0, 0] + C[:, 1, 1], C[:, 1, 0] - C[:, 0, 1]; l = np.maximum(np.hypot(a_, b_), 1e-15); c_, s_ = a_ / l, b_ / l; R = np.stack([np.stack([c_, -s_], 1), np.stack([s_, c_], 1)], 1); g = w[..., None] * np.einsum("tab,tkb->tka", R, e); B = np.zeros((n, 2)); np.add.at(B, j, g); np.add.at(B, i, -g); U = S.solve(B)
    return U


def compute(V, N):
    """島に分けて開き、1×1 に詰める。戻り値 (面,4,2)"""
    F = N.F; hd = np.isin(N.group, ("neck", "head")); key = np.array(["head" if h else g if g.startswith("torso") else f"{g}{s}" for g, s, h in zip(N.group, N.side, hd)]); out = np.zeros((len(F), 4, 2)); isl = []
    from scipy.sparse.csgraph import connected_components
    for k in np.unique(key):
        f = np.flatnonzero(key == k); vid = F[f].astype(np.int64).copy()
        if k == "head":   # 後ろの中央で、首から頭頂の後ろまで切る
            cut = (np.abs(V[:, 1]) < 1e-9) & (V[:, 0] < V[F[f].ravel(), 0].mean() - .02 * np.ptp(V[F[f].ravel(), 0])); right = N.side[f] == 1; vid = np.where(cut[vid] & right[:, None], vid + len(V), vid)
        ids, q = np.unique(vid, return_inverse=True); q = q.reshape(-1, 4); T = tris(q)[0]; c = connected_components(coo_matrix((np.ones(len(T) * 2), (T[:, [0, 1]].ravel(), T[:, [1, 2]].ravel())), (len(ids),) * 2), False)[1]
        for g in range(c.max() + 1): z = c[q[:, 0]] == g; u, r = np.unique(q[z], return_inverse=True); r = r.reshape(-1, 4); X = V[ids[u] % len(V)]; U = flatten(X, tris(r)[0]); w = np.linalg.svd(U - U.mean(0), full_matrices=False)[2]; U = (U - U.mean(0)) @ w.T; U = U[:, ::-1]; t_ = tris(r)[0]; a_, b_ = U[t_[:, 1]] - U[t_[:, 0]], U[t_[:, 2]] - U[t_[:, 0]]; U = U * [np.sign((a_[:, 0] * b_[:, 1] - a_[:, 1] * b_[:, 0]).sum()), 1]; U -= U.min(0); isl.append([f[z], r, U,  1.15 if k[:4] in ("hand", "fing") else 1.])
    for i in isl: i[2] = i[2] * i[3]
    for h in (False, True): _pack([i for i in isl if hd[i[0][0]] == h], out)
    return out


def _pack(isl, out):
    """島を高さの順に並べて 0〜1 に詰める"""
    isl.sort(key=lambda i: -i[2][:, 1].max()); area = sum(np.prod(i[2].max(0)) for i in isl); best = None
    for W in np.sqrt(area) * np.linspace(.8, 1.7, 40):
        x = y = h = 0; pad = .006 * np.sqrt(area); pos = []
        for i in isl:
            w_, h_ = i[2].max(0) + pad
            if x + w_ > W and x > 0: x, y, h = 0, y + h, 0
            pos.append((x, y)); x += w_; h = max(h, h_)
        s = max(W, y + h)
        if best is None or s < best[0]: best = (s, pos, pad)
    s, pos, pad = best
    for i, p in zip(isl, pos): out[i[0]] = ((i[2] + np.array(p) + pad / 2) / s)[i[1]]


def load(N):
    f = FILE if N.kind == 1 else FILE.with_name(f"uv_flow{N.kind}.npz")
    if not f.is_file():
        from .shape import build, dims
        np.savez_compressed(f, uv=compute(build(dims("standard", flow=N.kind)).V, N).astype(np.float32))
    return np.load(f)["uv"].astype(float)


def report(uv):
    """重なり・裏返りの目安：(符号のそろわない三角, 使用率, 2048 で塗った時に2回以上塗られた画素の割合)"""
    from PIL import Image, ImageDraw
    a = uv[:, 1] - uv[:, 0]; b = uv[:, 2] - uv[:, 0]; c = uv[:, 3] - uv[:, 0]; s1, s2 = a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0], b[:, 0] * c[:, 1] - b[:, 1] * c[:, 0]; n = 2048; H = np.zeros((n, n), np.uint8)
    for q in uv: x0, y0 = np.floor(q.min(0) * n).astype(int); x1, y1 = np.ceil(q.max(0) * n).astype(int) + 1; im = Image.new("L", (x1 - x0, y1 - y0)); k = (q.mean(0) + (q - q.mean(0)) * .97) * n - [x0, y0]; ImageDraw.Draw(im).polygon([tuple(v) for v in k], fill=1); m = np.asarray(im)[:n - y0, :n - x0]; H[y0:y0 + m.shape[0], x0:x0 + m.shape[1]] += m
    return int(min((s1 < 0).sum(), (s1 > 0).sum()) + min((s2 < 0).sum(), (s2 > 0).sum())), float((H > 0).mean()), float((H > 1).sum() / max((H > 0).sum(), 1)), H
