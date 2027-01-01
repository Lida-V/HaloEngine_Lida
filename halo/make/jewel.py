# Copyright (c) 2026 Lida
"""飾りの部品：ひも・渦・花びら（羽根）・宝石。戻り値は (点, 三角, …)。"""
import math
import numpy as np
from ..core.geom import *
from .wear_parts import solid


def frames(P):
    """中心線に沿う、ねじれない枠 → (接線, 横, 上)"""
    T = unit(np.gradient(P, axis=0)); a = np.array([0, 0, 1.]) if abs(T[0, 2]) < .9 else np.array([1., 0, 0]); X = np.empty_like(P); x = unit(a - (a @ T[0]) * T[0]); X[0] = x
    for i in range(1, len(P)): x = X[i - 1] - (X[i - 1] @ T[i]) * T[i]; X[i] = unit(x) if np.linalg.norm(x) > 1e-9 else X[i - 1]
    return T, X, np.cross(T, X)


def ease(P, r, ring=False, turns=80):
    """太さ r のひもが、急な曲がりで自分を突き抜けない所まで、中心線をならす。ゆるい所は動かさない。r は点ごとでもよい。両端は動かさない"""
    P = np.array(P, float); r = np.broadcast_to(np.asarray(r, float), (len(P),))
    for _ in range(turns):
        a, b = (np.roll(P, 1, 0), np.roll(P, -1, 0)) if ring else (np.r_[P[:1], P[:-1]], np.r_[P[1:], P[-1:]]); u, v = P - a, b - P; lu, lv = np.linalg.norm(u, axis=1), np.linalg.norm(v, axis=1); c = (u * v).sum(1) / np.maximum(lu * lv, 1e-18); bad = np.arccos(np.clip(c, -1, 1)) * r * 1.15 > np.minimum(lu, lv)
        if not ring: bad[[0, -1]] = False
        if not bad.any(): break
        k = bad | np.roll(bad, 1) | np.roll(bad, -1)
        if not ring: k[[0, -1]] = False
        P[k] = (.5 * P + .25 * (a + b))[k]
    return P


def rope_open(P, r, seg=8, taper=.35, flat=1.):
    """中心線 → 丸ひも。taper: 両端で細くする長さの割合。flat: つぶし（横に対する厚み）。端が同じ点なら輪として閉じる"""
    P = np.asarray(P, float); ring = np.linalg.norm(P[0] - P[-1]) < 1e-9; a = np.linspace(0, 2 * np.pi, seg, endpoint=False)
    if ring:
        q = ease(P[:-1], r * max(flat, 1.), True); T = unit(np.roll(q, -1, 0) - np.roll(q, 1, 0)); c = q.mean(0); up = unit(np.cross(q - c, np.roll(q, -1, 0) - c).sum(0)); Y = unit(up - (T @ up)[:, None] * T); X = np.cross(T, Y); V = (q[:, None] + r * flat * X[:, None] * np.cos(a)[None, :, None] + r * Y[:, None] * np.sin(a)[None, :, None]).reshape(-1, 3); n = len(q); i, j = np.meshgrid(np.arange(n), np.arange(seg), indexing="ij"); k, l = (i + 1) % n, (j + 1) % seg; F = tris(np.stack([i * seg + j, k * seg + j, k * seg + l, i * seg + l], -1).reshape(-1, 4))[0]; A, B, C = (V[F[:, m]] for m in range(3)); return V, F if (A * np.cross(B, C)).sum() > 0 else F[:, ::-1]
    s = np.linspace(0, 1, len(P)); w = np.ones(len(P)) if taper <= 0 else np.clip(np.minimum(s, 1 - s) / taper, 0, 1) ** .6 * .92 + .08; P = ease(P, r * w * max(flat, 1.)); T, X, Y = frames(P)
    if flat != 1.: c = P.mean(0); X = P - c; X = unit(X - (X * T).sum(1)[:, None] * T); Y = np.cross(T, X)
    return solid(P[:, None] + (r * w)[:, None, None] * (flat * X[:, None] * np.cos(a)[None, :, None] + Y[:, None] * np.sin(a)[None, :, None]))


def scroll(R, turn, start, n=34):
    """渦の線 (n,2)：外の端は start 度の向き、半径 R から中心へ |turn| 回巻く。turn の符号が向き"""
    s = np.linspace(0, 1, n); a = math.radians(start) + 2 * math.pi * turn * s; r = R * (1 - .86 * s ** .8); return np.c_[r * np.cos(a), r * np.sin(a)]


def _lid(V, T, n, m):
    """花びらの両端のふた。solid は中心の1点から扇にふさぐが、反った薄い断面では扇が折り重なるので、表と裏の点を順につなぐ形に替える"""
    q = 2 * m - 2; side = T[:-2 * q]; flip = T[-2 * q, 0] != n * q; top = np.arange(m); low = np.r_[0, q - np.arange(1, m - 1), m - 1]; a, b, c, d = top[:-1], top[1:], low[1:], low[:-1]
    cap = np.concatenate([np.stack([b, a, d], 1), np.stack([b, d, c], 1)]); cap = cap[(cap[:, 0] != cap[:, 1]) & (cap[:, 1] != cap[:, 2]) & (cap[:, 0] != cap[:, 2])]; cap = np.r_[cap, cap[:, ::-1] + (n - 1) * q]; return V, np.r_[side, cap[:, ::-1] if flip else cap]


def petal(p, d, up, L, w, th, curl=0., n=13, m=9, belly=.42, tip=1.5, cup=.10, bend=None):
    """花びら・羽根：付け根 p から向き d へ長さ L。up が表。curl: 先が表へ反る割合、cup: 幅方向の丸み。戻り値 (点, 三角, [長さの割合, 横 -1〜1])"""
    d = unit(d); up = unit(np.asarray(up, float) - np.dot(up, d) * d); s_ = np.cross(up, d); t = 1 - (1 - np.linspace(0, 1, n)) ** 1.35; x = np.linspace(-1, 1, m); g = np.where(t < belly, .30 + .70 * np.sin(np.pi / 2 * t / belly) ** 1.0, 1 - (np.maximum(t - belly, 0) / (1 - belly)) ** (1.35 * tip)); g = np.maximum(g, 0); g[-1] = .015
    c = p + d * (L * t)[:, None] + up * (curl * L * t ** 2.2)[:, None]
    if bend is not None: c = c + np.asarray(bend) * (L * t ** 2)[:, None]
    e = np.sqrt(np.maximum(0, 1 - x ** 2)); hw = (w / 2 * g)[:, None] * x; z = -cup * w * g[:, None] * x ** 2 + .0 * x; k = np.maximum(.25, np.minimum(1, g * 1.4))[:, None]; P1 = c[:, None] + s_ * hw[..., None] + up * (z + th / 2 * k * (e * .8 + .2 * (np.abs(x) < .999)))[..., None]; P2 = c[:, None] + s_ * hw[:, 1:-1][:, ::-1, None] + up * (z - th / 2 * k * (e * .8 + .2))[:, 1:-1][:, ::-1, None]; Q = np.concatenate([P1, P2], 1); V, T = _lid(*solid(Q), n, m); tt = np.repeat(t, Q.shape[1]); xx = np.tile(np.r_[x, x[1:-1][::-1]], n); return V, T, np.c_[np.r_[tt, 0, 1], np.r_[xx, 0, 0]]


def gem(p, out, w, h, deep, color, frame=True, up=None, shape="diamond"):
    """ひし形（heart ならハート形）の宝石。面ごとに明るさを変えて、切子に見せる。戻り値 [(点, 三角, 0=石 1=枠, 色)]"""
    p = np.asarray(p, float); x = unit(np.asarray(out, float)); u = np.array([0, 0, 1.]) if up is None else np.asarray(up, float); u = unit(u - (u @ x) * x); s = np.cross(u, x); c = np.asarray(color, float)
    if shape == "heart": a = np.linspace(0, 2 * np.pi, 20, endpoint=False); O = np.c_[16 * np.sin(a) ** 3, 13 * np.cos(a) - 5 * np.cos(2 * a) - 2 * np.cos(3 * a) - np.cos(4 * a)]; O = np.c_[O[:, 0] / 32 * w, (O[:, 1] + 2.5) / 29 * h]
    else: O = np.array([[0, .5], [.27, .20], [.5, .02], [.27, -.22], [0, -.5], [-.27, -.22], [-.5, .02], [-.27, .20]]) * [w, h]
    n = len(O); place = lambda q, z: p + s * q[:, :1] + u * q[:, 1:2] + x * np.broadcast_to(z, (len(q),))[:, None]; rim_, mid, back = place(O, .30 * deep), place(O * .50, deep), place(O * .8, -.3 * deep); top = p + x * deep * 1.05; bot = p - x * .3 * deep; tri, tone = [], []; rng = np.random.default_rng(7); lights = [.62, 1.25, .80, 1.55, .55, 1.05, .72, 1.75]
    for i in range(n):
        j = (i + 1) % n; q = lights[i % 8]; tri += [(rim_[i], rim_[j], mid[j]), (rim_[i], mid[j], mid[i]), (mid[i], mid[j], top), (back[j], rim_[j], rim_[i]), (back[i], back[j], rim_[i]), (bot, back[j], back[i])]; tone += [q, lights[(i + 3) % 8], lights[(i + 5) % 8] * .9, .6, .6, .5]
    V = np.array(tri).reshape(-1, 3); T = np.arange(len(V)).reshape(-1, 3); N = np.cross(V[T[:, 1]] - V[T[:, 0]], V[T[:, 2]] - V[T[:, 0]]); f = (N * (V[T].mean(1) - (p + x * .2 * deep))).sum(1) < 0; T[f] = T[f][:, ::-1]; tn = np.repeat(tone, 3)[:, None]; col = np.clip(np.where(tn < 1, c * tn, c + (1 - c) * (tn - 1) * .85), 0, 1); out_ = [(V, T, 0, col)]
    if frame:
        k = O * 1.10
        if shape == "heart": k[0, 1] = k[[1, -1], 1].mean() * .80 + k[0, 1] * .20   # 上のくぼみは、枠の太さより溝が狭くならないように浅くする
        R = place(np.r_[k, k[:1]], .22 * deep); r_ = min(max(.0014, .075 * w), .15 * min(w, h)); L = np.r_[0, np.cumsum(np.linalg.norm(np.diff(R, axis=0), axis=1))]; g_ = np.linspace(0, L[-1], int(np.clip(L[-1] / (.9 * r_), 16, 80)) + 1) if shape == "heart" else L;   # ひし形は角だけを点にして、折り目を立てる
        R = np.stack([np.interp(g_, L, R[:, i]) for i in range(3)], 1); R[-1] = R[0]; v, t = rope_open(R, r_, taper=0); out_.append((v, t, 1, np.ones((len(v), 3))))
    return out_


def bead(p, r, n=8, m=6):
    a, b = np.linspace(0, 2 * np.pi, n, endpoint=False), np.linspace(.15, np.pi - .15, m); return solid(np.asarray(p, float) + r * np.stack([np.sin(b)[:, None] * np.cos(a), np.sin(b)[:, None] * np.sin(a), np.repeat(np.cos(b)[:, None], n, 1)], -1))
