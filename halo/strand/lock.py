# Copyright (c) 2026 Lida
"""房 1 つ。同じ房のワイヤーを、根元から毛先へ辺が流れる四角面で包む。"""
from dataclasses import dataclass
import math
import numpy as np
from ..core.geom import grid_faces, ss, unit


@dataclass
class Lock:
    id: str; level: str; order: int; chain: object; parent: object
    V: np.ndarray            # (輪×周, 3)。輪 i・周 j の点は i*m+j
    F: np.ndarray            # 四角面（側面 → 根元のふた → 毛先のふた）
    n: int; m: int
    path: np.ndarray; T: np.ndarray; S: np.ndarray; U: np.ndarray    # 中心線と断面の向き（先・横・外）
    half: np.ndarray; thick: np.ndarray                              # 半幅と厚み
    x: np.ndarray; top: np.ndarray; length: float
    pushed: float = 0.       # 頭から離すために房ごと動かした最大の量
    span: tuple = (0., 1.)   # 色に使う範囲（小の束は、親の房のどこからどこまでか）
    @property
    def t(s): return np.repeat(np.linspace(0, 1, s.n), s.m)
    def grid(s): return s.V.reshape(s.n, s.m, 3)


def transport(P, U0):
    """断面の向きを根元から順に引き継ぐ（よけいなねじれを足さない）"""
    T = np.gradient(P, axis=0); T = unit(T); U = np.empty_like(P); U[0] = unit(U0 - (U0 @ T[0]) * T[0])
    for i in range(len(P) - 1):                                     # 二重の鏡映
        a = P[i + 1] - P[i]; c = a @ a; u, t = U[i] - 2 / c * (a @ U[i]) * a, T[i] - 2 / c * (a @ T[i]) * a; b = T[i + 1] - t; c = b @ b; U[i + 1] = u - 2 / c * (b @ u) * b if c > 1e-18 else u
    U = unit(U - (U * T).sum(1)[:, None] * T); return T, np.cross(U, T), U


def facing(P, up):
    """外向きが輪ごとに決まっているとき：引き継いだ断面を、その向きへなめらかに回す。
    線が外向きと平行に近い所は向きが決まらないので、前後の輪から補う"""
    T, S, U = transport(P, up[0] if np.linalg.norm(np.cross(up[0], P[1] - P[0])) > 1e-6 * np.linalg.norm(P[1] - P[0]) else np.array([.31, .57, .76])); a, b = (up * U).sum(1), (up * S).sum(1); w = (a * a + b * b) / np.maximum((up * up).sum(1), 1e-18); w = w ** 2 + 1e-4; h = np.unwrap(np.arctan2(b, a)); n = len(P); D = np.diff(np.eye(n), axis=0); h = np.linalg.solve(np.diag(w) + .6 * D.T @ D, w * h); c, s = np.cos(h)[:, None], np.sin(h)[:, None]; return T, S * c - U * s, U * c + S * s


def blur(a, k=1):
    for _ in range(k): a = a.copy(); a[1:-1] = (a[:-2] + 2 * a[1:-1] + a[2:]) / 4
    return a


def angles(m, flat):
    """断面の点の角度。平たいほど、ふちに点が集まりすぎないよう、長さの等分へ寄せる。上下は対称"""
    a = np.linspace(0, np.pi, 721); s = np.r_[0, np.cumsum(np.hypot(np.diff(np.cos(a)), flat * np.diff(np.sin(a))))]; k = (np.arange(m // 2) + .5) * 2 / m; h = .85 * np.interp(k * s[-1], s, a) + .15 * k * np.pi; h = (h + np.pi - h[::-1]) / 2; return np.r_[h, 2 * np.pi - h[::-1]]


def quads(n, m):
    j = np.arange(m // 2 - 1); c = np.stack([j, m - 1 - j, m - 2 - j, j + 1], 1); return np.r_[grid_faces(n, m), c, c[:, ::-1] + (n - 1) * m]


def make_lock(id, P, R, L, q, m, rng, out0, center=None, level="large", order=0, chain=None, parent=None, thick=None):
    """P (ワイヤー,輪,3)・R (ワイヤー,輪)：同じ割合で刻んだワイヤー。q：SHAPE の値。out0：根元で外を向く向き"""
    k, n, _ = P.shape; t = np.linspace(0, 1, n); w0 = R / R.sum(0); c = (P * w0[..., None]).sum(0)
    g = 1 - (1 - q["clump"] * ss(.2, 1, t)) * (1 - ss(.55, 1, t)); P = P + (c - P) * g[None, :, None]; T, S, U = transport(c, out0) if np.ndim(out0) == 1 else facing(c, out0)
    a, b = ((P - c) * S).sum(-1), ((P - c) * U).sum(-1)
    turn = 0.
    if k > 1:                                                       # 横に並ぶ向きを断面の横にする
        A = np.array([(a * a).sum(), (a * b).sum(), (b * b).sum()])
        if A[0] + A[2] > 1e-10: turn += np.clip(.5 * math.atan2(2 * A[1], A[0] - A[2]), -1.2, 1.2)
    spin = lambda h: (S * np.cos(h)[:, None] + U * np.sin(h)[:, None], U * np.cos(h)[:, None] - S * np.sin(h)[:, None]); S, U = spin(np.full(n, turn)); a, b = ((P - c) * S).sum(-1), ((P - c) * U).sum(-1)
    S, U = spin(math.radians(q["tilt"]) + math.radians(q["twist"]) * ss(0, 1, t))      # 傾き・ねじれは、ワイヤーの並びごと回す
    b0 = 1 - .92 * q["tip"]; taper = 1 - np.clip((t - b0) / (1 - b0), 0, 1) ** 1.7; grow = q["root"] + (1 - q["root"]) * ss(0, .3, t); w = R * grow * taper; e = (2 * q["flat"] * R if thick is None else thick[None]) * (.28 + .72 * ss(0, .32, t)) * taper ** .75
    # 曲がりの内側で輪どうしが重ならない幅まで細くする
    ds = L / (n - 1); K = np.gradient(T, axis=0) / ds; ks, ku = np.abs((K * S).sum(1)), np.abs((K * U).sum(1)); reach = np.max(np.abs(a) + w, 0); f = np.minimum(1, .75 / np.maximum(ks * reach, 1e-9)); deep = (np.abs(b) + e).max(0) + (q["wrap"] * reach ** 2 / .12 if center is not None else 0); f = np.minimum(f, .75 / np.maximum(ku * deep, 1e-9))
    if f.min() < 1: f = np.minimum(f, blur(np.minimum.reduce([np.r_[f[1:], f[-1]], f, np.r_[f[0], f[:-1]]]), 3))
    a0, b0_, w0_, e0 = a, b, w, e; j = q["jitter"]; ph, nr = rng.uniform(0, 2 * np.pi), 1.25 + .5 * j * rng.uniform(-1, 1); M = unit(T[1:] + T[:-1]); step = np.maximum(((c[1:] - c[:-1]) * M).sum(1), 1e-9)
    for _ in range(12):
        a, b, w, e = a0 * f, b0_ * f, np.maximum(w0_ * f, 1.6e-4), np.maximum(e0 * f, 1.2e-4)
        lo, hi = (a - w).min(0), (a + w).max(0); mid, half = (lo + hi) / 2, (hi - lo) / 2; th = angles(m, float(np.median(e.max(0) / half))); cx, sy = np.cos(th), np.sin(th); X = mid[:, None] + half[:, None] * cx
        G = np.exp(-(((X[None] - a[..., None]) / (.8 * w[..., None])) ** 2)) + 1e-9; yc = (G * b[..., None]).sum(0) / G.sum(0)
        each = (e[..., None] * np.sqrt(np.maximum(0, 1 - ((X[None] - a[..., None]) / w[..., None]) ** 2))).max(0); E = e.max(0)[:, None] * np.abs(sy); H = ((.86 * E) ** 8 + each ** 8) ** .125 / (1 + .86 ** 8) ** .125 * np.abs(sy) ** (q["edge"] - 1)
        fade = ss(0, .25, t) * (1 - ss(.8, 1, t)); cut = 1 - q["groove"] * fade[:, None] * (.5 + .5 * np.cos(np.pi * 2 * nr * cx + ph + 1.2 * j * t[:, None])); H = np.where(sy > 0, H * cut, H * .5)
        y = yc + H * np.sign(sy)
        if center is not None: y = y - q["wrap"] * (X - mid[:, None]) ** 2 / (2 * np.maximum(np.linalg.norm(c - center, axis=1), .03))[:, None]
        V = c[:, None] + X[..., None] * S[:, None] + y[..., None] * U[:, None]
        ahead = ((V[1:] - V[:-1]) * M[:, None]).sum(2).min(1) / step; bad = ahead < .2
        if not bad.any(): break
        k = np.ones(n); k[:-1][bad] = .72; k[1:][bad] = np.minimum(k[1:][bad], .72); f = f * np.minimum(k, blur(k, 2))
    return Lock(id, level, order, chain, parent, V.reshape(-1, 3), quads(n, m), n, m, c + mid[:, None] * S, T, S, U, half, e.max(0), np.tile(cx, n), y[:, :m // 2], L)


def clear(make, P, head, gap, free, L, shift=None, turns=5):
    """頭と重なる輪を、断面の形を変えずに輪ごと外へ動かす。動かす量は前後の輪へなだらかに広げる"""
    n = P.shape[1]; s = np.linspace(0, L, n); total = np.zeros(n) if shift is None else shift.copy(); c = P.mean(0); D = unit(c - head.C); lk = None; base = total.copy()
    for _ in range(turns):
        lk = make(P + (D * total[:, None])[None]); need = head.depth(lk.grid()).max(1) + gap; need[s < free] = 0
        if need.max() < 1e-5: break
        x = np.maximum(need, 0) * 1.02; env = (x[None] * np.exp(-((s[:, None] - s[None]) / .022) ** 2)).max(1); total += np.maximum(blur(env, 2), x) * (.4 + .6 * ss(0, max(free, 1e-6), s))
    lk.pushed = float((total - base).max()); return lk
