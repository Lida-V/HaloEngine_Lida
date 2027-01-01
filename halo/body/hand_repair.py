# Copyright (c) 2026 Lida
"""取り込んだ体の手を、動かせる手に直す。

よくある崩れは3つ：指の骨が肉の中心を通っていない（親指が肌の外を通ることもある）、重みの切り替わりが指の太さより広い（曲げると細くつぶれる）、
指の輪が8角ほどしかない（輪郭がでこぼこに見える）。
    1 骨    肉の輪切りの中心へ関節を置き直す。節の長さは変えない
    2 網目  指と手のひらの面を4つに割り、指は軸からの太さをなめらかにした面へ置き直す。爪の下と手首は動かさない
    3 重み  関節の前後だけで切り替える
元の点の番号は変えず、新しい点は後ろへ足す（番号で書いた直しや、表情のキーがそのまま使える）。曲げの補正は、この後で body/fit.py の fit で作る。

    python -m halo.body.hand_repair <素体>             測るだけ（骨のずれ・重みの幅・指の輪の数）
    python -m halo.body.hand_repair <素体> --write      直して assets/base/<素体> へ書く（曲げの補正も作る）
    python -m halo.body.hand_repair 元.glb --out 新.glb      GLB の手・爪・指の骨だけを直す"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

from ..core.geom import Tree, normals, unit, weld

FOUR = ("Index", "Middle", "Ring", "Little")
DIGITS = ("Thumb",) + FOUR
FROM = .006, .018      # 手首からこの距離（m）より先を割る・この距離で形の直しが全部効く
CLEAR = (.45, .95), (.42, .62)      # 指が手のひらから離れきる所（付け根の節の長さの割合。親指・4本の指）
ROUND = 8       # 親指の付け根の角をならす回数
HALF = 1.4      # 重みを切り替える幅の半分（指の半径の何倍か）。狭いと、曲げの内側の皮膚が自分と交わる（.85 では普通の握りで63組、1.4 で0組。関節の太さは同じ）


def ss(a, b, x): t = np.clip((np.asarray(x, float) - a) / (b - a), 0, 1); return t * t * (3 - 2 * t)


# ── 輪切り ─────────────────────────────────────────

def four(W):
    """1点に効く骨を、強い順に4本までにする（描画とGLBの上限。5本目からは混ぜた残りで、どれも小さい）"""
    if W.shape[1] <= 4: return W
    W = np.where(W < np.partition(W, -4, 1)[:, -4:-3], 0, W); return W / np.maximum(W.sum(1, keepdims=True), 1e-12)


def cut(X, T, c, n):
    """面 T を、点 c を通り n に直角な平面で切った線分 (k,2,3)"""
    d = (X - c) @ n; q = d[T]; o = []
    for a, b in ((0, 1), (1, 2), (2, 0)):
        k = q[:, a] * q[:, b] < 0; u = np.where(k, q[:, a] / np.where(k, q[:, a] - q[:, b], 1), 0)[:, None]; o.append((k, X[T[:, a]] * (1 - u) + X[T[:, b]] * u))
    K = np.stack([k for k, _ in o], 1); P = np.stack([p for _, p in o], 1); two = K.sum(1) == 2; return P[two][K[two]].reshape(-1, 2, 3)


def ring(X, T, c, n, most=.016):
    """輪切りの (中心, 半径)。c の近くの輪だけを見る。輪が無ければ None"""
    S = cut(X, T, c, n)
    if len(S) < 4: return None
    m = S.mean(1); near = np.linalg.norm(m - c, axis=1) < most; S, m = S[near], m[near]
    if len(S) < 4: return None
    l = np.linalg.norm(S[:, 1] - S[:, 0], axis=1); e = unit(np.cross(n, [0, 0, 1.] if abs(n[2]) < .9 else [1., 0, 0])); f = np.cross(n, e); q = np.stack([(m - c) @ e, (m - c) @ f], 1); lo, hi = q.min(0), q.max(0); mid = .5 * (q * l[:, None]).sum(0) / l.sum() + .25 * (lo + hi); return c + e * mid[0] + f * mid[1], float((np.linalg.norm(m - (c + e * mid[0] + f * mid[1]), axis=1) * l).sum() / l.sum())


def spine(X, T, a, b, steps=9, times=6):
    """a から b まで、肉の中心を通る線 (steps,3) と半径"""
    P = a + (b - a) * np.linspace(0, 1, steps)[:, None]; R = np.full(steps, np.nan)
    for _ in range(times):
        D = np.gradient(P, axis=0); Q = P.copy()
        for k in range(steps):
            r = ring(X, T, P[k], unit(D[k]))
            if r is not None: Q[k] = P[k] + np.clip(r[0] - P[k], -.004, .004); R[k] = r[1]
        P = Q; P[1:-1] = .5 * P[1:-1] + .25 * (P[:-2] + P[2:])
    return P, R


def joints(X, T, W, names, H, tails, side):
    """指ごとの、肉の中心に置いた関節 {指: (4,3)}（付け根・中・先の関節と、肌の先）と半径 {指: (3,)}"""
    i = {n: k for k, n in enumerate(names)}; out, rad = {}, {}
    for f in DIGITS:
        J = np.array([H[i[f"{f}{q}.{side}"]] for q in (1, 2, 3)]); own = sum(W[:, i[f"{f}{q}.{side}"]] for q in (1, 2, 3)); mine = T[(own[T] > .35).all(1)]; tip3 = W[:, i[f"{f}3.{side}"]] > .6; d = unit(X[tip3].mean(0) - J[2]) if f == "Thumb" else unit(tails[i[f"{f}3.{side}"]] - J[2]); far = X[tip3]; end = far[((far - J[2]) @ d).argmax()]
        L = np.linalg.norm(np.diff(J, axis=0), axis=1)
        # 先の関節から指先の手前まで → 中の関節 → 付け根の順に、中心の線をのばす
        a = J[2]; r = None
        for _ in range(8):
            r = ring(X, mine, a, d) or r
            if r is None: break
            a = r[0]; c = ring(X, mine, a + .6 * ((end - a) @ d) * d, d); d = unit(c[0] - a) if c else d
        tip = a + d * ((end - a) @ d); P, R = [a, tip], [r[1]]; down = unit(a - J[1]) if f != "Thumb" else d
        for q, l in ((1, L[1]), (0, L[0])):
            p = P[0] - down * l; r = None
            if q == 1 or f == "Thumb" and False:
                for _ in range(8):
                    c = ring(X, mine, p, unit(P[0] - p)); r = c or r
                    if c: p = P[0] - unit(P[0] - c[0]) * l
            elif f != "Thumb":      # 付け根は手のひらの中。1つ目の節の、先寄りの中心の線をまっすぐのばす
                C = [ring(X, mine, P[0] - down * l * u, down) for u in (.12, .25, .38, .5)]; C = np.array([c[0] for c in C if c]); r = ring(X, mine, P[0] - down * l * .3, down)
                if len(C) > 1: e = unit(P[0] - C[-1]); old = unit(P[0] - J[0]); e = unit(e if e @ old > .985 else old + (e - old) * .7); p = P[0] - e * l
            else: p, r = J[0], None      # 親指のいちばん下は、下でまとめて決める
            P.insert(0, p); R.insert(0, r[1] if r else R[0]); down = unit(P[1] - P[0])
        if f == "Thumb":      # 手首の側の関節：手の厚みのまん中へ寄せる
            hand = T[((W[:, i[f"Hand.{side}"]] + own)[T] > .5).all(1)]; up = unit(np.array([.55, 0, .83])); t = Tree(X, hand); p = J[0].copy()
            for _ in range(3):
                s = [t.ray((p + o * up * .03)[None], (-o * up)[None])[0][0] for o in (1, -1)]
                if np.isfinite(s).all() and max(s) < .06: p = p + up * ((.03 - s[0]) - (.03 - s[1])) / 2
            P[0] = p
        out[f], rad[f] = np.array(P), np.array(R[:3])
    return out, rad


# ── 網目 ─────────────────────────────────────────

def split(T, g, edges):
    """溶接した番号 g で見た辺 edges（{(小, 大)}）を2つに割る。→ (新しい面, 元の面の番号, 新しい点の両端 (m,2))。縫い目の両側は、別々の点になる"""
    new, par, out, more, src = {}, [], [], [], []; n = len(g)      # 割った1枚目は元の番号のまま、残りは後ろへ足す
    def mid(a, b):
        k = (min(a, b), max(a, b))
        if k not in new: new[k] = n + len(par); par.append(k)
        return new[k]
    for t, (a, b, c) in enumerate(T.tolist()):
        v = (a, b, c); m = [mid(x, y) if (min(g[x], g[y]), max(g[x], g[y])) in edges else -1 for x, y in ((a, b), (b, c), (c, a))]; k = sum(x >= 0 for x in m)
        if k == 0: L = [v]
        elif k == 3: L = [(a, m[0], m[2]), (m[0], b, m[1]), (m[2], m[1], c), tuple(m)]
        else:
            while not (m[0] >= 0 and (k == 1 or m[1] >= 0)): v, m = v[1:] + v[:1], m[1:] + m[:1]
            x, y, z = v; L = [(x, m[0], z), (m[0], y, z)] if k == 1 else [(m[0], y, m[1]), (x, m[0], m[1]), (x, m[1], z)]
        out.append(L[0]); more += L[1:]; src += [t] * (len(L) - 1)
    return np.array(out + more), np.concatenate([np.arange(len(T)), np.array(src, int)]), np.array(par, int).reshape(-1, 2)


def loop(X, T, edges, S):
    """割った後の、なめらかな置き場所（Loop の決まり）。→ (元の点, {辺: 新しい点})。S の内側だけを動かす"""
    E = np.sort(np.concatenate([T[:, [0, 1]], T[:, [1, 2]], T[:, [2, 0]]]), 1); O = np.concatenate([T[:, 2], T[:, 0], T[:, 1]]); opp = {}
    for (a, b), o in zip(E.tolist(), O.tolist()): opp.setdefault((a, b), []).append(o)
    N = {}
    for a, b in opp: N.setdefault(a, []).append(b); N.setdefault(b, []).append(a)
    rim = {v for e, o in opp.items() if len(o) != 2 for v in e}; Y = X.copy(); M = {}
    for v in np.flatnonzero(S).tolist():
        if v in rim or v not in N: continue
        k = len(N[v]); be = (5 / 8 - (3 / 8 + np.cos(2 * np.pi / k) / 4) ** 2) / k; Y[v] = X[v] * (1 - k * be) + be * X[N[v]].sum(0)
    for a, b in edges: o = opp.get((a, b), ()); M[a, b] = .375 * (X[a] + X[b]) + .125 * (X[o[0]] + X[o[1]]) if len(o) == 2 else .5 * (X[a] + X[b])
    return Y, M


class Tube:
    """指1本：関節の折れ線からの (先への距離, まわりの角, 太さ)"""
    def __init__(s, P, up):
        s.P = P; s.L = np.linalg.norm(np.diff(P, axis=0), axis=1); s.z0 = np.r_[0, np.cumsum(s.L)]; s.up = up; s.z = np.arange(-.004, s.z0[-1] + .001, .0005); s.a = np.radians(np.arange(0, 360, 7.5)); C, F = zip(*(s.at(z) for z in s.z)); s.C, s.F = np.array(C), np.array(F)

    def at(s, z):
        """z の所の (中心, (外の向き甲, 横, 軸))。関節の前後4mmで、向きをなめらかに替える"""
        d = lambda x: unit(s.P[(k := int(np.clip(np.searchsorted(s.z0, x, "right") - 1, 0, 2))) + 1] - s.P[k]); a = unit(np.mean([d(z + o) for o in np.linspace(-.004, .004, 9)], 0)); c = np.mean([np.array([np.interp(z + o, s.z0, s.P[:, i]) if z + o >= 0 else (s.P[0] + d(0) * (z + o))[i] for i in range(3)]) for o in np.linspace(-.002, .002, 5)], 0); u = unit(s.up - a * (s.up @ a)); return c, np.stack([u, np.cross(a, u), a])

    def of(s, X):
        k = np.argmin(np.abs(np.einsum("nki,ki->nk", X[:, None] - s.C[None], s.F[:, 2])) + 10 * np.maximum(np.linalg.norm(X[:, None] - s.C[None], axis=2) - .02, 0), 1); z = s.z[k]
        for _ in range(3): c, F = s.look(z); z = np.clip(z + ((X - c) * F[:, 2]).sum(1), s.z[0], s.z[-1])
        c, F = s.look(z); q = X - c; x, y = (q * F[:, 0]).sum(1), (q * F[:, 1]).sum(1); return z, np.arctan2(y, x), np.hypot(x, y), (q * F[:, 2]).sum(1)

    def look(s, z): return np.stack([np.interp(z, s.z, s.C[:, i]) for i in range(3)], 1), np.stack([np.stack([np.interp(z, s.z, s.F[:, j, i]) for i in range(3)], 1) for j in range(3)], 1)

    def back(s, z, a, r, h): c, F = s.look(z); return c + F[:, 0] * (r * np.cos(a))[:, None] + F[:, 1] * (r * np.sin(a))[:, None] + F[:, 2] * h[:, None]

    def smooth(s, X, T, along=.0024, around=13.):
        """元の面の太さ r(先への距離, 角) を光線で読み、細かいでこぼこを消した表"""
        from scipy.ndimage import gaussian_filter1d, median_filter
        t = Tree(X, T); R = np.full((len(s.z), len(s.a)), np.nan)
        for j, a in enumerate(s.a):
            d = s.F[:, 0] * np.cos(a) + s.F[:, 1] * np.sin(a); h, k = t.ray(s.C, d); R[:, j] = np.where((k >= 0) & (h < .02), h, np.nan)
        for j in range(R.shape[1]):      # 読めない所は、前後から補う
            ok = np.isfinite(R[:, j]); R[:, j] = np.interp(s.z, s.z[ok], R[ok, j]) if ok.sum() > 3 else np.nanmedian(R)
        R = median_filter(R, (5, 1), mode="nearest"); R = gaussian_filter1d(gaussian_filter1d(R, along / .0005, 0, mode="nearest"), around / 7.5, 1, mode="wrap"); s.R = R; return s

    def read(s, z, a):
        from scipy.ndimage import map_coordinates
        return map_coordinates(np.concatenate([s.R, s.R[:, :1]], 1), [np.interp(z, s.z, np.arange(len(s.z))), (np.degrees(a) % 360) / 7.5], order=1, mode="nearest")


# ── 爪 ─────────────────────────────────────────

class Nail:
    """爪1枚（9列×11段の表と裏）を、同じ大きさ・同じ反りの、縁のなめらかな板に作り直す"""
    COLS, ROWS = 9, 11

    def __init__(s, X, uv, thick=.00025):
        u, v = np.round(uv[:, 0], 4), np.round(uv[:, 1], 4); us, vs = np.unique(u), np.unique(v)
        if (len(us), len(vs), len(X)) != (s.COLS, s.ROWS, 2 * s.COLS * s.ROWS): raise ValueError("爪の網目が 9列×11段×表裏 ではありません")
        s.uv0 = us[0], us[-1], vs[0], vs[-1]; c, r = np.searchsorted(us, u), np.searchsorted(vs, v); A = np.zeros((s.ROWS, s.COLS, 2), int); fill = np.zeros((s.ROWS, s.COLS), int)
        for i, (a, b) in enumerate(zip(r, c)): A[a, b, fill[a, b]] = i; fill[a, b] += 1
        y = unit(X[A[:4]].mean((0, 1, 2)) - X[A[-4:]].mean((0, 1, 2))); x = X[A[:, -3:]].mean((0, 1, 2)) - X[A[:, :3]].mean((0, 1, 2)); x = unit(x - y * (x @ y)); z = np.cross(x, y); q = (X[A] @ z); up = np.sign((X.mean(0) - X[A[:, [0, -1]]].mean((0, 1, 2))) @ z); z = z * up      # 反りの山の側が表
        top = np.where((X[A[..., 0]] @ z > X[A[..., 1]] @ z)[..., None], A, A[..., ::-1]); s.top, s.low = top[..., 0], top[..., 1]; P = X[s.top].reshape(-1, 3); s.o = P.mean(0); s.B = np.stack([x, y, z]); q = (P - s.o) @ s.B.T; wide = np.ptp(q[:, 0].reshape(s.ROWS, s.COLS), axis=1) / 2; s.W = float(np.quantile(wide, .7)); mid = q[:, 0].reshape(s.ROWS, s.COLS)[2:].mean(); s.o = s.o + s.B[0] * mid; q[:, 0] -= mid; s.y0, s.y1 = float(q[:, 1].min()), float(q[:, 1].max()); s.thick = thick
        w = np.ones(len(q))
        for _ in range(6): M = s.terms(q[:, 0], q[:, 1]); s.c = np.linalg.lstsq(M * w[:, None], q[:, 2] * w, rcond=None)[0]; e = np.abs(M @ s.c - q[:, 2]); w = 1 / np.maximum(e / 1e-4, 1) ** .5
        s.side = np.zeros(2)

    def terms(s, x, y): x, y = x / s.W, y / s.W; return np.stack([np.ones_like(x), x, y, x * x, x * y, y * y, x * x * y], 1)

    def height(s, x, y): t = np.clip(np.abs(x) / s.W, 0, 1.6); return s.terms(x, y) @ s.c + np.where(x > 0, s.side[1], s.side[0]) * t * t

    def outline(s):
        """表の点 (段, 列) の (x, y)。根元と先は半だ円、横はわずかに先細り"""
        L = s.y1 - s.y0; j = np.linspace(-1, 1, s.COLS); t = np.linspace(1, 0, s.ROWS)[:, None]; a = np.pi / 2 * j; base = s.y0 + .20 * L * (1 - np.cos(a)); tip = s.y1 - .36 * L * (1 - np.abs(np.cos(a)) ** 1.2); y = base + (tip - base) * t; end = np.maximum(ss(.55, 1, t), ss(.4, 0, t)); x = s.W * (1 - .14 * ss(.3, 1, t)) * (j * (1 - end) + np.sin(a) * end); return x, y

    def snug(s, V, T):
        """横の縁を、肌 (V, T) のすぐ上へ合わせる"""
        x, y = s.outline(); tree = Tree(V, T); r = slice(4, 9); a, b = x[5:10, 2:7].ravel(), y[5:10, 2:7].ravel(); d, t = tree.ray(s.o + np.stack([a, b, np.full(len(a), .004)], 1) @ s.B, np.repeat(-s.B[2:], len(a), 0)); ok = (t >= 0) & (d < .010)
        if ok.any(): s.c[0] += float(np.clip(np.quantile((.004 - d[ok]) + s.thick + .0001 - s.height(a, b)[ok], .8), -.0008, .0010))      # 板の高さを、肌の丸みのすぐ上へ
        for k, c in ((0, 0), (1, -1)):
            P = s.o + np.stack([x[r, c] * .97, y[r, c], np.full(len(y[r, c]), .004)], 1) @ s.B; d, t = tree.ray(P, np.repeat(-s.B[2:], len(P), 0)); ok = (t >= 0) & (d < .010)
            if ok.any(): s.side[k] += float(np.clip(np.median((.004 - d[ok]) + .0002 - s.height(x[r, c], y[r, c])[ok]), -.0012, .0012))
        return s

    def build(s):
        """→ (点, uv)。元と同じ番号"""
        x, y = s.outline(); h = s.height(x.ravel(), y.ravel()).reshape(x.shape); P = np.stack([x, y, h], 2); e = 1e-5; n = np.stack([-(s.height(x.ravel() + e, y.ravel()) - s.height(x.ravel() - e, y.ravel())) / (2 * e), -(s.height(x.ravel(), y.ravel() + e) - s.height(x.ravel(), y.ravel() - e)) / (2 * e), np.ones(x.size)], 1); n = unit(n).reshape(P.shape); V = np.zeros((2 * x.size, 3)); V[s.top] = s.o + P @ s.B; V[s.low] = s.o + (P - n * s.thick) @ s.B; a, b, c, d = s.uv0; uv = np.zeros((2 * x.size, 2)); q = np.stack([(a + b) / 2 + (b - a) / 2 * x / s.W, d - (d - c) * (y - s.y0) / (s.y1 - s.y0)], 2); uv[s.top] = q; uv[s.low] = q; return V, uv

    def bed(s, V, T, gap=.00015, reach=.0006):
        """爪にかかる肌の点を、爪の裏の下へ下げる"""
        q = (V - s.o) @ s.B.T; x, y = q[:, 0], q[:, 1]; inside = (np.abs(x) < s.W + reach) & (y > s.y0 - reach) & (y < s.y1 + reach) & (np.abs(q[:, 2]) < .004); up = normals(V, T) @ s.B[2]; hit = inside & (up > -.2); touch = np.zeros(len(V), bool); touch[T[hit[T].any(1)]] = True; k = touch & (up > -.2) & (np.abs(x) < 1.6 * s.W); top = s.height(x, np.clip(y, s.y0 + .1 * (s.y1 - s.y0), s.y1)) - s.thick - gap; o = V.copy(); down = k & (q[:, 2] > top); o[down] += np.outer(top[down] - q[down, 2], s.B[2]); return o


# ── 直す ─────────────────────────────────────────

def repair(V, T, W, names, H, tails, side, nails=None, J=None):
    """片手を直す。V 点・T 面・W 重み（点, 骨）・names 骨の名前・H 骨の付け根・tails 骨の先。nails: {指: (爪の点, uv)}（9列×11段の板。作り直して肌へ合わせる）。J: 関節を測らずに使う (関節, 半径)
    → dict(V, W, T, src 面の元の番号, par 新しい点の両端, H {骨: 付け根}, tail {骨: 先}, nails {指: (点, uv)}, report)"""
    i = {n: k for k, n in enumerate(names)}; g = weld(V, 1e-5); m = g.max() + 1; first = np.unique(g, return_index=True)[1]; X = V[first].astype(float); cnt = np.bincount(g, minlength=m); WX = np.stack([np.bincount(g, w, m) for w in W.T], 1) / cnt[:, None]; TX = g[T]; TX = TX[(TX[:, 0] != TX[:, 1]) & (TX[:, 1] != TX[:, 2]) & (TX[:, 2] != TX[:, 0])]
    J, rad = J or joints(X, TX, WX, names, H, tails, side); J = {f: q.copy() for f, q in J.items()}; hand = i[f"Hand.{side}"]; own = {f: sum(WX[:, i[f"{f}{q}.{side}"]] for q in (1, 2, 3)) for f in DIGITS}; all_ = WX[:, hand] + sum(own.values()); o = H[hand]; d = unit(H[i[f"Middle1.{side}"]] - o); far = (X - o) @ d
    S = (all_ > .5) & (far > FROM[0]); red = S[TX].all(1); E = np.sort(np.concatenate([TX[red][:, [0, 1]], TX[red][:, [1, 2]], TX[red][:, [2, 0]]]), 1); edges = {tuple(e) for e in np.unique(E, axis=0).tolist()}
    T2, src, par = split(T, g, edges); key, same = np.unique(np.sort(g[par], 1), axis=0, return_inverse=True); same = same.ravel();      # 縫い目の両側に足した点は、形では1つ
    Y, M = loop(X, TX, edges, S); mid = np.array([M[tuple(k)] for k in key.tolist()]); flat = .5 * (X[key[:, 0]] + X[key[:, 1]]); P0, P1 = np.concatenate([X, flat]), np.concatenate([Y, mid]); W1 = np.concatenate([WX, .5 * (WX[key[:, 0]] + WX[key[:, 1]])])
    f1 = (P0 - o) @ d; Q = P0 + (P1 - P0) * ss(*FROM, f1)[:, None]; N = W1.copy(); big = np.concatenate([g, m + same]); T3 = big[T2]
    # 親指のいちばん下（手首の横）の角：肌の角ばりと、重みの急な切り替わりを、まわりへならす
    from scipy.sparse import coo_matrix, diags
    e = np.concatenate([T3[:, [0, 1]], T3[:, [1, 2]], T3[:, [2, 0]]]); e = np.unique(np.sort(np.concatenate([e, e[:, ::-1]]), 1), axis=0); e = np.concatenate([e, e[:, ::-1]]); A_ = coo_matrix((np.ones(len(e)), e.T), (len(Q),) * 2).tocsr(); A_ = diags(1 / np.maximum(np.asarray(A_.sum(1)).ravel(), 1)) @ A_; soft = ((1 - ss(.012, .026, np.linalg.norm(Q - J["Thumb"][0], axis=1))) * ss(.002, .010, f1))[:, None]
    for _ in range(ROUND): Q = Q + .5 * soft * (A_ @ Q - Q)
    for _ in range(ROUND * 2): N = N + .5 * soft * (A_ @ N - N)
    W1 = N.copy()
    tri = TX; own1 = {f: sum(W1[:, i[f"{f}{q}.{side}"]] for q in (1, 2, 3)) for f in DIGITS}
    for f in DIGITS:
        up = np.array([.70, 0, .72]) if f == "Thumb" else np.array([0, 0, 1.]); tube = Tube(J[f], unit(up)); mine = tri[(own[f][tri] > .35).all(1)]; tube.smooth(X, mine); k = np.flatnonzero(own1[f] > .5); z, a, r, h = tube.of(Q[k]); z0, zt = tube.z0, tube.z0[-1]
        web = z0[1] * (.62 if f != "Thumb" else 1.02); on = ss(web, web + .006, z) * (1 - ss(zt - .009, zt - .003, z)) * ss(.9, 1., own1[f][k]); R = tube.read(z, a); Q[k] = tube.back(z, a, r + (R - r) * on, h)
        # 重み：指に残った手のひらの分を、股の手前までに 0 へ。節への分け方は、関節の前後だけで切り替える
        z, *_ = tube.of(Q[k]); s = own1[f][k]; full = 1 - (1 - s) * (1 - ss(*(np.array(CLEAR[f != "Thumb"]) * z0[1]), z)); N[k] *= ((1 - full) / np.maximum(1 - s, 1e-9))[:, None]; s = full; w2 = ss(-HALF * rad[f][1], HALF * rad[f][1], z - z0[1]); w3 = ss(-HALF * rad[f][2], HALF * rad[f][2], z - z0[2])
        for q, w in ((1, 1 - w2), (2, w2 * (1 - w3)), (3, w2 * w3)): N[k, i[f"{f}{q}.{side}"]] = s * w
    plates = {}
    for f, (X_, uv) in (nails or {}).items():
        n = Nail(X_, uv); own3 = T3[(own1[f][T3] > .5).all(1)]; n.snug(Q, own3); Q = np.where((own1[f] > .5)[:, None], n.bed(Q, own3), Q); plates[f] = n.build()
    V2 = np.concatenate([V, .5 * (V[par[:, 0]] + V[par[:, 1]])]).astype(float); W2 = np.concatenate([W, .5 * (W[par[:, 0]] + W[par[:, 1]])]).astype(float); on = np.concatenate([S | (all_ > .5) & (far > 0), np.ones(len(key), bool)])[big]; V2[on] = Q[big][on]; W2[on] = four(N[big][on])
    A, B = {}, {}
    for f in DIGITS:
        if f in plates: u = unit(J[f][3] - J[f][2]); J[f][3] = J[f][2] + u * max(((plates[f][0] - J[f][2]) @ u).max(), np.linalg.norm(J[f][3] - J[f][2]))      # 骨の先は、爪の先まで（握るときに、爪が手のひらへ入る手前で止まる）
        for q in (1, 2, 3): A[f"{f}{q}.{side}"], B[f"{f}{q}.{side}"] = J[f][q - 1], J[f][q]
    off = {f: [round(float(np.linalg.norm(J[f][q - 1] - H[i[f"{f}{q}.{side}"]]) * 1000), 1) for q in (1, 2, 3)] for f in DIGITS}; return dict(V=V2, W=W2, T=T2, src=src, par=par, H=A, tail=B, nails=plates, J=(J, rad), report=dict(骨を動かした量_mm=off, 半径_mm={f: np.round(rad[f] * 1000, 1).tolist() for f in DIGITS}, 足した点=len(par), 面=[len(T), len(T2)]))


def swap(names, side="LR"):
    """左右を入れ替えた骨の並び"""
    i = {n: k for k, n in enumerate(names)}; o = {".L": ".R", ".R": ".L"}; return np.array([i.get(n[:-2] + o[n[-2:]], k) if n[-2:] in o else k for k, n in enumerate(names)])


def both(V, T, W, names, H, tails, nails):
    """両手を直す。左で決めた関節と重みを、右へ鏡で写す（形が鏡のときだけ。右の重みが左と違っていても、そろう）。nails: {側: {指: (点, uv)}} → [左の結果, 右の結果]。点と面は、左を直した後の体に右の直しを続ける"""
    from scipy.spatial import cKDTree
    m = np.array([1, -1, 1.]); k = swap(names); i = {n: a for a, n in enumerate(names)}; w = {s: H[i[f"Hand.{s}"]] for s in "LR"}; L = np.flatnonzero(W[:, [i[f"{f}{q}.L"] for f in DIGITS for q in (1, 2, 3)] + [i["Hand.L"]]].sum(1) > .3); R = np.flatnonzero(W[:, [i[f"{f}{q}.R"] for f in DIGITS for q in (1, 2, 3)] + [i["Hand.R"]]].sum(1) > .3); d, j = cKDTree(V[L]).query(V[R] * m); W = W.copy(); same = d < 1e-4
    if same.mean() > .98: W[R[same]] = W[L[j[same]]][:, k]
    a = repair(V, T, W, names, H, tails, "L", nails["L"]); q = a["V"] * m; mirrored = same.mean() > .98; f = lambda x: {n: v * m for n, v in x.items()}
    b = repair(q, a["T"][:, ::-1], a["W"][:, k], names, H[k] * m, tails[k] * m, "L", {n: (x * m, u) for n, (x, u) in nails["R"].items()}, a["J"] if mirrored else None); turn = lambda x: {n[:-1] + "R": v * m for n, v in x.items()}
    b |= dict(V=b["V"] * m, T=b["T"][:, ::-1], W=b["W"][:, k], H=turn(b["H"]), tail=turn(b["tail"]), nails={n: (x * m, u) for n, (x, u) in b["nails"].items()}); b["report"]["左右"] = "鏡" if mirrored else "別々"; return [a, b]


# ── 素体と GLB へ書く ─────────────────────────────────────────

POWER = .4, 1.      # 曲げの補正を効かせる強さ（甲の側・手のひらの側）。甲の側を強くすると、曲げた関節の外側に陰影の筋が出る。手のひらの側は全部効かせないと、皮膚が自分と交わる


def power(base):
    """顔（肌）の点ごとの、曲げの補正の強さ → (点,1)"""
    p, r = base.face, base.rig; g = np.full(len(p.V), POWER[0])
    for s in "LR":
        for f in DIGITS:
            i = [r.i[f"{f}{q}.{s}"] for q in (1, 2, 3)]; k = np.flatnonzero(sum(np.asarray(p.W[f"{f}{q}.{s}"], float) for q in (1, 2, 3)) > .5); X = p.V[k]; A, B = r.H[i], np.concatenate([r.H[i[1:]], r.T[i[2:]]]); D = B - A
            t = np.clip(((X[:, None] - A) * D).sum(2) / (D * D).sum(1), 0, 1); q = X[:, None] - A - t[..., None] * D; j = np.linalg.norm(q, axis=2).argmin(1); down = np.array([.70, 0, .72]) if f == "Thumb" else np.array([0, 0, 1.]); g[k] = POWER[0] + (POWER[1] - POWER[0]) * ss(-.35, .35, -unit(q[np.arange(len(k)), j]) @ down)
    return g[:, None]


def nails_of(V, uv, W, names):
    """爪の部品 → {側: {指: 点の番号}}"""
    i = {n: k for k, n in enumerate(names)}; return {s: {f: np.flatnonzero(W[:, i[f"{f}3.{s}"]] > .5) for f in DIGITS} for s in "LR"}


def write_base(name, folder=None):
    """assets/base/<name> の手を直して書き戻す（folder: 別の置き場所で試すとき）。曲げの補正も作る。直した体には、もう一度掛けない → 報告"""
    from ..core.base import ROOT, Base, _sig, save_pose
    from ..core.rig import Rig
    from .fit import DIGIT, fit
    d = Path(folder or ROOT / "assets/base" / name); info = json.loads((d / "base.json").read_text("utf8"))
    if info.get("hands"): raise ValueError(f"{name} の手は直してあります（base.json の hands）")
    def load(f):
        with np.load(f) as q: return {k: q[k] for k in q.files}
    z = load(d / "base.npz"); at = {p["name"]: k for k, p in enumerate(info["parts"])}; rig = Rig(info["bones"]); names = list(rig.names); full = lambda k: np.stack([z[f"{k}_W"][:, info["parts"][k]["bones"].index(n)] if n in info["parts"][k]["bones"] else np.zeros(len(z[f"{k}_V"])) for n in names], 1).astype(float)
    a = at[info["face"]] if "face" in info else max(range(len(info["parts"])), key=lambda k: (len(info["parts"][k]["keys"]), len(z[f"{k}_V"]))); b = at["Body_Nails"]; old = d / "pose.npz"; keep = {}
    if old.is_file():      # いまの補正は、足した点を 0 にして引き継ぐ
        q = load(old); sig = {p["name"]: _sig(z, k) for k, p in enumerate(info["parts"])}
        for m, (part, k, h) in enumerate(json.loads(str(q["head"]))):
            if sig[part] != h: raise ValueError(f"{part} の補正（pose.npz）が、いまの形と合っていません")
            keep.setdefault(part, {})[k] = q[f"{m}i"], q[f"{m}d"]
    at_ = nails_of(z[f"{b}_V"], z[f"{b}_uv"], full(b), names); O = both(z[f"{a}_V"].astype(float), z[f"{a}_T"], full(a), names, rig.H, rig.T, {s: {f: (z[f"{b}_V"][i].astype(float), z[f"{b}_uv"][i].astype(float)) for f, i in v.items()} for s, v in at_.items()}); n0 = len(z[f"{a}_V"])
    for s, o in zip("LR", O):
        p, c = o["par"].T
        for k in ("uv", "col"): v = z[f"{a}_{k}"]; z[f"{a}_{k}"] = np.concatenate([v, .5 * (v[p] + v[c])]).astype(np.float32)
        z[f"{a}_mat"] = z[f"{a}_mat"][o["src"]]
        for n in o["H"]: info["bones"][n]["head"], info["bones"][n]["tail"] = o["H"][n].tolist(), o["tail"][n].tolist()
        for f, i in at_[s].items(): z[f"{b}_V"][i], z[f"{b}_uv"][i] = o["nails"][f]
    hand = O[1]["W"][:n0] @ np.array([n.split(".")[0].rstrip("123") in DIGITS + ("Hand",) for n in names]) > .3
    for k, n in enumerate(info["parts"][a]["keys"]):
        if hand[z[f"{a}_k{k}i"]].any(): raise ValueError(f"表情 {n} が手を動かしています")
    use = [k for k, n in enumerate(names) if O[1]["W"][:, k].any()]; info["parts"][a]["bones"] = [names[k] for k in use]; z[f"{a}_V"], z[f"{a}_T"], z[f"{a}_W"] = O[1]["V"].astype(np.float32), O[1]["T"].astype(np.int32), O[1]["W"][:, use].astype(np.float32); info["hands"] = dict(by="halo.body.hand_repair", power=POWER, points=[n0, len(O[1]["V"])]); size = {p["name"]: len(z[f"{k}_V"]) for k, p in enumerate(info["parts"])}
    was = {q: q.read_bytes() for q in (d / "base.npz", d / "base.json", old) if q.is_file()}
    def dense(n, i, v): x = np.zeros((size[n], 3)); x[i] = v; return x
    K = {n: {k: dense(n, *v) for k, v in q.items()} for n, q in keep.items()}
    try:
        np.savez_compressed(d / "base.npz", **z); (d / "base.json").write_text(json.dumps(info, ensure_ascii=False, indent=1), "utf8"); old.unlink(missing_ok=True); base = Base(d.name)
        g = power(base)
        for n, q in fit(base, ("digit",), power=1.).items(): K.setdefault(n, {}).update({k: v * (g if n == base.face.name else POWER[0]) for k, v in q.items()})
        save_pose(d.name, K)
    except BaseException:      # 途中で止まったら、元のファイルへ戻す
        for q, x in was.items(): q.write_bytes(x)
        raise
    return [o["report"] for o in O]


def write_glb(src, out):
    """GLB の手と爪・指の骨だけを直して out へ書く。ほかの部品・材質・動き・表情は、元のバイト列のまま。直した印を asset.extras.hands に残す → 報告"""
    import struct
    raw = Path(src).read_bytes(); n = struct.unpack("<I", raw[12:16])[0]; j = json.loads(raw[20:20 + n]); B = raw[28 + n:28 + n + struct.unpack("<I", raw[20 + n:24 + n])[0]]; A, BV = j["accessors"], j["bufferViews"]; mark = j["asset"].setdefault("extras", {})
    if mark.get("hands"): raise ValueError("この GLB の手は直してあります（asset.extras.hands）")
    mark["hands"] = "halo.body.hand_repair"; TY = {5121: np.uint8, 5123: np.uint16, 5125: np.uint32, 5126: np.float32}; CO = dict(SCALAR=1, VEC2=2, VEC3=3, VEC4=4, MAT4=16); new = {}
    def get(k): a = A[k]; v = BV[a["bufferView"]]; c = CO[a["type"]]; return np.frombuffer(B, TY[a["componentType"]], a["count"] * c, v.get("byteOffset", 0) + a.get("byteOffset", 0)).reshape(-1, c)
    def put(k, X):
        a = A[k]; X = np.asarray(X, TY[a["componentType"]]).reshape(-1, CO[a["type"]]); used = sum(q.get("bufferView") == a["bufferView"] for q in A)
        if used != 1 or BV[a["bufferView"]].get("byteStride"): raise ValueError("1つの領域を分け合う GLB には使えません")
        a["count"] = len(X); a.pop("byteOffset", None); new[a["bufferView"]] = X.tobytes()
        if "min" in a: a["min"], a["max"] = X.min(0).tolist(), X.max(0).tolist()
    sk = j["skins"][0]; N = j["nodes"]; J_ = sk["joints"]; names = [N[k]["name"] for k in J_]; par = {c: k for k, q in enumerate(N) for c in q.get("children", [])}
    def local(q):
        x, y, z, w = q.get("rotation", [0, 0, 0, 1]); M = np.eye(4); M[:3, :3] = np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)], [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)], [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]]) * np.array(q.get("scale", [1, 1, 1])); M[:3, 3] = q.get("translation", [0, 0, 0]); return M
    def world(k): M = local(N[k]); return world(par[k]) @ M if k in par else M
    G = [world(k) for k in J_]; I = get(sk["inverseBindMatrices"]).reshape(-1, 4, 4).transpose(0, 2, 1).astype(float); C = G[0] @ I[0]; go = lambda X: (X @ C[:3, :3].T + C[:3, 3])[:, [2, 0, 1]]; back = lambda X: (X[:, [1, 2, 0]] - C[:3, 3]) @ C[:3, :3]; turn = lambda X: X[:, [1, 2, 0]] @ C[:3, :3]      # エンジンの座標（+X 前・+Y 左・+Z 上）との行き来
    H = np.array([g[:3, 3] for g in G])[:, [2, 0, 1]]; kids = {k: [J_.index(c) for c in N[J_[k]].get("children", []) if c in J_] for k in range(len(J_))}; tails = np.array([H[kids[k][0]] if len(kids[k]) == 1 else H[k] + .022 * g[:3, 1][[2, 0, 1]] for k, g in enumerate(G)]); i = {n: k for k, n in enumerate(names)}; fing = [i[f"{f}{q}.{s}"] for f in DIGITS for q in (1, 2, 3) for s in "LR"]
    def weights(p): w, a = get(p["attributes"]["WEIGHTS_0"]), get(p["attributes"]["JOINTS_0"]); W = np.zeros((len(w), len(names))); np.add.at(W, (np.arange(len(w))[:, None], a), w); return W
    P = [(m["name"], p) for m in j["meshes"] for p in m["primitives"] if "JOINTS_0" in p["attributes"] and weights(p)[:, fing].sum() > 1]; nail = [p for n, p in P if "nail" in n.lower()]; skin_ = [p for n, p in P if "nail" not in n.lower()]
    if len(nail) != 1 or len(skin_) != 1: raise ValueError(f"手の面の組が1つに決まりません：{[n for n, _ in P]}")
    p, q = skin_[0], nail[0]; at = p["attributes"]; na = q["attributes"]; V = go(get(at["POSITION"]).astype(float)); T = get(p["indices"]).reshape(-1, 3).astype(int); W = weights(p); NV, NU = go(get(na["POSITION"]).astype(float)), get(na["TEXCOORD_0"]).astype(float); at_ = nails_of(NV, NU, weights(q), names); O = both(V, T, W, names, H, tails, {s: {f: (NV[k], NU[k]) for f, k in v.items()} for s, v in at_.items()})
    for k in set(a for t in p.get("targets", []) for a in t.values()):
        if "sparse" not in A[k] or "bufferView" in A[k]: raise ValueError("表情のキーが、まばらな持ち方ではありません")
        s = A[k]["sparse"]; v = BV[s["indices"]["bufferView"]]; hit = np.frombuffer(B, TY[s["indices"]["componentType"]], s["count"], v.get("byteOffset", 0) + s["indices"].get("byteOffset", 0)); u = BV[s["values"]["bufferView"]]; X = np.frombuffer(B, np.float32, s["count"] * 3, u.get("byteOffset", 0) + s["values"].get("byteOffset", 0)).reshape(-1, 3)
        if np.abs(X[W[hit][:, fing].sum(1) > 0]).max(initial=0) > 1e-6: raise ValueError("表情のキーが手を動かしています")
        A[k]["count"] = len(O[1]["V"])
    X, F, M = O[1]["V"], O[1]["T"], O[1]["W"]; n0 = len(V); moved = np.ones(len(X), bool); moved[:n0] = np.linalg.norm(X[:n0] - V, axis=1) > 1e-7; near = np.zeros(len(X), bool); near[F[moved[F].any(1)]] = True; g = weld(X, 1e-5); old = get(at["NORMAL"]).astype(float); nn = turn(normals(X, F, g)); extra = {k: get(v).astype(float) for k, v in at.items() if k not in ("POSITION", "NORMAL", "JOINTS_0", "WEIGHTS_0")}
    for o in O:
        a, c = o["par"].T; old = np.concatenate([old, old[a]])
        for k in extra: extra[k] = np.concatenate([extra[k], .5 * (extra[k][a] + extra[k][c])])
    L = np.argsort(-M, 1, kind="stable")[:, :4]; w = np.take_along_axis(M, L, 1); w = w / w.sum(1, keepdims=True); L = np.where(w > 0, L, 0); same = np.zeros(len(X), bool); same[:n0] = np.abs(M[:n0] - W).max(1) < 1e-6; w0, l0 = get(at["WEIGHTS_0"]), get(at["JOINTS_0"]); w[:n0][same[:n0]], L[:n0][same[:n0]] = w0[same[:n0]], l0[same[:n0]]; pos = back(X); pos[:n0][~moved[:n0]] = get(at["POSITION"])[~moved[:n0]]; normal = np.where(near[:, None], nn, old)
    put(at["POSITION"], pos); put(at["NORMAL"], normal); put(at["WEIGHTS_0"], w); put(at["JOINTS_0"], L); put(p["indices"], F.reshape(-1, 1)); [put(at[k], v) for k, v in extra.items()]
    for s, o in zip("LR", O):
        for f, k in at_[s].items(): NV[k], NU[k] = o["nails"][f]
    put(na["POSITION"], back(NV)); put(na["TEXCOORD_0"], NU); put(na["NORMAL"], turn(normals(NV, get(q["indices"]).reshape(-1, 3).astype(int))))
    # 骨：付け根を移し、向き（局所の +Y が次の関節）は、いまの向きからいちばん小さい回転で合わせる
    G2 = [x.copy() for x in G]
    for o in O:
        for n, h in o["H"].items():
            k = i[n]; y = unit(G[k][:3, 1]); t = unit((o["tail"][n] - h)[[1, 2, 0]]); c = np.cross(y, t); K = np.array([[0, -c[2], c[1]], [c[2], 0, -c[0]], [-c[1], c[0], 0]]); G2[k][:3, :3] = (np.eye(3) + K + K @ K / (1 + y @ t)) @ G[k][:3, :3]; G2[k][:3, 3] = h[[1, 2, 0]]
    for k in fing:
        a = np.linalg.inv(G2[J_.index(par[J_[k]])]) @ G2[k]; R = a[:3, :3] / np.linalg.norm(a[:3, :3], axis=0); w = np.sqrt(max(0, 1 + np.trace(R))) / 2; x = np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]]) / (4 * w); node = N[J_[k]]
        if w < .1 or "matrix" in node: raise ValueError(f"{names[k]} の回転を書けません")
        node["rotation"], node["translation"] = np.r_[x, w].tolist(), a[:3, 3].tolist(); I[k] = np.linalg.inv(G2[k]) @ C
    put(sk["inverseBindMatrices"], I.transpose(0, 2, 1).reshape(-1, 16)); D = bytearray()
    for k, v in enumerate(BV):
        b = new.get(k); b = B[v.get("byteOffset", 0):v.get("byteOffset", 0) + v["byteLength"]] if b is None else b; D += b"\0" * (-len(D) % 4); v["byteOffset"], v["byteLength"] = len(D), len(b); D += b
    D += b"\0" * (-len(D) % 4); j["buffers"][0]["byteLength"] = len(D); text = json.dumps(j, ensure_ascii=False, separators=(",", ":")).encode("utf8"); text += b" " * (-len(text) % 4); Path(out).write_bytes(struct.pack("<III", 0x46546C67, 2, 28 + len(text) + len(D)) + struct.pack("<II", len(text), 0x4E4F534A) + text + struct.pack("<II", len(D), 0x004E4942) + bytes(D)); return [o["report"] for o in O]


def look(name):
    """直さずに測る → 報告"""
    from ..core.base import Base
    b = Base(name); p, r = b.face, b.rig; names = list(r.names); W = np.stack([np.asarray(p.W.get(n, np.zeros(len(p.V))), float) for n in names], 1); g = weld(p.V, 1e-5); f = np.unique(g, return_index=True)[1]; J, R = joints(p.V[f], g[p.T], W[f], names, r.H, r.T, "L"); return {k: dict(関節のずれ_mm=[round(float(np.linalg.norm(J[k][q] - r.H[r.i[f"{k}{q + 1}.L"]]) * 1000), 1) for q in range(3)], 半径_mm=np.round(R[k] * 1000, 1).tolist()) for k in DIGITS}


def main(argv=None):
    p = argparse.ArgumentParser(prog="python -m halo.body.hand_repair", description=__doc__.split("\n")[0]); p.add_argument("name", help="素体の名前か、GLB のファイル"); p.add_argument("--write", action="store_true", help="素体を直して書き戻す"); p.add_argument("--out", help="GLB を直して書く先（元のファイルとは別の名前）"); a = p.parse_args(argv)
    if a.name.lower().endswith(".glb"):
        if not a.out or Path(a.out).resolve() == Path(a.name).resolve(): p.error("--out に、元とは別のファイル名を書いてください")
        r = write_glb(a.name, a.out)
    else: r = write_base(a.name) if a.write else look(a.name)
    print(json.dumps(r, ensure_ascii=False, indent=1)); return 0


if __name__ == "__main__": sys.exit(main())
