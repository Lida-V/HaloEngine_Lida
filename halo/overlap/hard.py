# Copyright (c) 2026 Lida
"""硬い飾り（花びら・羽根など）を布として解かず、土台の動きで形を保って運び、1枚ずつ付け根から曲げてよける"""
import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.spatial.transform import Rotation as Q
from ..core.geom import Tree
from .sheet import face_normal, normal, label


def rigid(A, B):
    """点 A (n,3) を B (コマ,n,3) へ重ねる回転と移動 → (R, A の中心, B の中心)"""
    a, c = A.mean(0), B.mean(1); U, _, W = np.linalg.svd(np.einsum("ni,fnj->fij", A - a, B.astype("f8") - c[:, None])); W[:, 2] *= np.sign(np.linalg.det(U @ W))[:, None]; return np.swapaxes(U @ W, 1, 2), a, c


def carry(V0, G, V, axis, band):
    """土台の布（休止 V0・動き G）の、軸に沿って band（m）の所の動きで、飾り V を運ぶ → (位置, {軸の線: 動き})"""
    l0, _, _, u0 = axis.foot(V0); l1 = axis.foot(V)[0]; o = np.zeros((len(G), len(V), 3)); M = {}
    for i in np.unique(l1):
        k = (l0 == i) & (u0 > band[0]) & (u0 < band[1])
        if k.sum() < 8: raise ValueError(f"硬い飾りを運ぶ所の点が {int(k.sum())} 個しかありません。hard の band_cm（今は {band[0] * 100:.0f}〜{band[1] * 100:.0f}）を広げてください。土台の布があるのは、軸に沿って {u0[l0 == i].min() * 100:.0f}〜{u0[l0 == i].max() * 100:.0f} cm です" if (l0 == i).any() else "硬い飾りの近くに、土台の布がありません")
        M[i] = R, a, c = rigid(V0[k], G[:, k]); j = l1 == i; o[:, j] = np.einsum("fij,nj->fni", R, V[j] - a) + c[:, None]
    return o, M


def leaves(V, T, axis, root):
    """飾り1枚ごとの (点の番号, 付け根からの割合, 付け根, 先への向き, 外への向き, 軸の線)。付け根は、部品 root に近い端"""
    c = label(T, len(V)); line, _, _, u = axis.foot(V); rl, _, _, ru = axis.foot(root); out = []
    for q in np.unique(c[T[:, 0]]):
        k = np.flatnonzero(c == q); X, y, i = V[k], u[k], line[k[0]]; m = np.median(ru[rl == i]) if (rl == i).any() else np.median(ru); y = y if abs(y.min() - m) < abs(y.max() - m) else -y
        a = X[y < y.min() + .012].mean(0); t = X[y > y.max() - .012].mean(0) - a; L = np.linalg.norm(t); t /= max(L, 1e-9); n = axis.outward(a[None])[0]; n -= t * (n @ t); n /= max(np.linalg.norm(n), 1e-9); out.append((k, np.clip((X - a) @ t / max(L, 1e-9), 0, 1.2), a, t, n, i))
    return out


def bend(X, w, a, t, n, up, side):
    """付け根 a から先へ行くほど大きく、外へ up・横へ side（ラジアン）曲げる"""
    return a + Q.from_rotvec(np.outer(w * side, n)).apply(Q.from_rotvec(np.outer(w * up, np.cross(t, n))).apply(X - a))


def dodge(walls, V, T, G, M, axis, root, out_deg, side_deg):
    """飾りを、相手 walls [(動き, 面), …] からよける向きへ1枚ずつ曲げる。曲げ方は、全部のコマを通して急に変わらない並びを選ぶ → (位置, 1枚ごとの最大の曲げ 度)"""
    lo, hi = out_deg; up = np.unique(np.round(np.r_[lo * np.array([1, .64, .33, 0]), hi * np.array([.32, .66, 1])], 1)); C = np.radians([(a, b) for a in up for b in side_deg * np.array([-1, -.486, 0, .486, 1])])
    TW = np.concatenate([t + i for (_, t), i in zip(walls, np.cumsum([0] + [x.shape[1] for x, _ in walls]))]); L = leaves(V, T, axis, root); J = np.zeros((len(L), len(G), len(C))); B = [np.concatenate([bend(V[k][::3], w[::3], a, t, n, *c) for c in C]) for k, w, a, t, n, _ in L]
    for f in range(len(G)):
        O = np.concatenate([x[f] for x, _ in walls]).astype("f8"); tr = Tree(O, TW); N = np.concatenate([normal(x[f].astype("f8"), t) for x, t in walls])
        for i, (k, w, a, t, n, line) in enumerate(L):
            R, m, c = M[line]; X = (B[i] - m) @ R[f].T + c[f]; p, q = tr.near(X); h = ((X - p) * N[TW[q, 0]]).sum(1); l = np.linalg.norm(X - p, axis=1); h = np.where(h < 0, -l, l)
            z = (a + n * .004 - m) @ R[f].T + c[f]; v = X - z; e = np.linalg.norm(v, axis=1); hit = tr.ray(np.tile(z, (len(X), 1)), v / np.maximum(e, 1e-9)[:, None] + 0., .3)[0] < e - 5e-4
            # 相手の中へ隠れる分は軽く、突き抜けて反対側へ出る分は重く数える（付け根から見て、間に面があるのに外側にいる点）。交線の長さだけで選ぶと、突き抜けた形を良いと判定する
            each = lambda x: x.reshape(len(C), -1); hit &= np.repeat(each(h < -.001).mean(1) > .03, len(w[::3])); J[i, f] = (each(np.where(hit & (h > 0), 3., np.where(h < 0, .5, np.clip(.0025 - h, 0, .0025) / .0025 * .3))) * np.maximum(w[::3], .2)).mean(1)
    O = G.copy(); most = []; step = ((C[:, None] - C[None]) ** 2).sum(2) * 2.4
    for i, (k, w, a, t, n, line) in enumerate(L):
        cost = J[i] + (C ** 2).sum(1) * .14; D = cost[0].copy(); back = np.zeros((len(G), len(C)), int)
        for f in range(1, len(G)): Z = D[:, None] + step; back[f] = Z.argmin(0); D = Z.min(0) + cost[f]
        s = [int(D.argmin())]
        for f in range(len(G) - 1, 0, -1): s.append(back[f][s[-1]])
        th = gaussian_filter1d(C[s[::-1]], 1.6, axis=0, mode="nearest"); th -= th[0] * np.clip(1 - np.arange(len(th)) / 10, 0, 1)[:, None]; R, m, c = M[line]
        for f in range(len(G)): O[f, k] = (bend(V[k], w, a, t, n, *th[f]) - m) @ R[f].T + c[f]
        most.append(np.degrees(abs(th).max(0)).round().astype(int).tolist())
    return O, most
