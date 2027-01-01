# Copyright (c) 2026 Lida
"""作品の服から、着脱の計算に使う服を作る：段を縫う・開き口を入れる・硬い板・腰の帯・ホック。名前と数値は dressing.json（spec.py）"""
import numpy as np
from ..core.geom import Tree
from .mesh import bary, chunks, compact, crossing, edges, even, manifold, normals_of, rim, spread, tidy, weld
from .solver import Cloth


def sheets(d):
    """表示用の服の表の面 → 粒をそろえた1枚布 {名前: (点, 面)}"""
    S = {}; parts = d["parts"]
    for n in d["c"].layers: p = parts[n]; V, T = weld(np.asarray(p.V, float), p.T[p.mat == 0]); S[n] = even(*manifold(V, T))
    return S


def sew(S, c):
    """段どうしを、上の縁で下の段へ縫い付ける → (点, 面, 段の始まりの番号, 縫い目)"""
    off, V, T, I, W = {}, [], [], [], []; n = 0
    for k in c.layers: off[k] = n; V.append(S[k][0]); T.append(S[k][1] + n); n += len(S[k][0])
    for a, b in c.sew:
        A, TA = S[a]; r = rim(TA); ang = np.degrees(np.arctan2(A[r, 1], A[r, 0] + .01)); z = A[r, 2]; top = np.array([z[abs((ang - x + 180) % 360 - 180) < 12].max() for x in ang]); r = r[z > top - .010]; f, B, d = bary(*S[b], A[r]); ok = d < .035; I.append(np.c_[r[ok] + off[a], S[b][1][f[ok]] + off[b]]); W.append(np.c_[np.ones(ok.sum()), B[ok]])
    return np.vstack(V), np.vstack(T), off, (np.vstack(I), np.vstack(W))


def clear(V, T, B, gap=.0025):
    """体の殻に近すぎる・入っている布の点を、外へ出す（体は休止の姿のまま比べる。腕は布に触れない）"""
    BV, BT = B; t = Tree(BV, BT); V = V.copy(); e = edges(T); eb = edges(BT); A = spread(len(V), T)
    for k in range(14):
        q, f = t.near(V); n = t.normal(f); d = ((V - q) * n).sum(1); far = np.linalg.norm(V - q, axis=1); bad = (d < gap) & (far < .03); c = crossing(BV, BT, V, e) + crossing(V, T, BV, eb)
        if not c and not bad.any(): break
        m = np.zeros_like(V); m[bad] = (n * (gap + .0008 - d)[:, None])[bad]
        for _ in range(2): s_ = A @ m; m = np.where((m * m).sum(1, keepdims=True) > (s_ * s_).sum(1, keepdims=True), m, s_)      # まわりごと動かす
        V += m
    return V


def border(d):
    """後ろの板の幅（高さ → 真後ろからの角度）。銀の縁取りのうち、後ろの1本の外側で決める"""
    p = d["parts"][d["c"].plate["border"]]; X, T = weld(np.asarray(p.V, float), p.T); l = chunks(len(X), T); az = lambda q: abs(np.degrees(np.arctan2(q[:, 1], -(q[:, 0] + .01)))); B = np.vstack([X[l == g] for g in range(l.max() + 1) if az(X[l == g]).max() < 60]); z = np.arange(B[:, 2].min(), B[:, 2].max(), .004); w = np.array([az(B[abs(B[:, 2] - h) < .006]).max() for h in z]); return z, w


def which(P, b):
    a = np.degrees(np.arctan2(P[:, 1], -(P[:, 0] + .01))); back_ = abs(a) < np.interp(P[:, 2], b[0], b[1], left=90, right=0); return np.where(back_, 2, np.where(P[:, 1] > 0, 0, 1))


def plates(d, V, T):
    """1枚の面 → 厚みのある閉じた板3枚（板どうしは少し離す）"""
    b = border(d); k = which(V, b); out = []
    for i in range(3):
        F = T[(k[T] == i).all(1)]; q, F = compact(V, F); l = chunks(len(q), F); F = F[l[F[:, 0]] == np.bincount(l).argmax()]; q, F = tidy(*manifold(*compact(q, F)), .006); n = normals_of(q, F)
        if (n[:, :2] * (q[:, :2] + [.01, 0])).sum(1).mean() < 0: F = F[:, ::-1]; n = -n
        e = np.vstack([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]]); s = {tuple(x) for x in e}; r = np.array([x for x in e if (x[1], x[0]) not in s]); m = len(q); out.append((np.vstack([q + n * d["c"].plate["thick_mm"] / 1000, q]), np.vstack([F, F[:, ::-1] + m, np.c_[r[:, 1], r[:, 0], r[:, 0] + m], np.c_[r[:, 1], r[:, 0] + m, r[:, 1] + m]])))
    return out


def side_of(P, a):
    """開き口の面からの左右のずれ m（+ が左の脇の側）と、体の前側かどうか"""
    a = np.radians(a); x, y = P[..., 0] + .01, P[..., 1]; return -np.sin(a) * x + np.cos(a) * y, np.cos(a) * x + np.sin(a) * y > .02


def slit(V, T, low, c, snap=.003):
    """面を割って縦の切り口を入れる → (点, 面, 切り口の点の組 [内, 脇]（上から下）)"""
    V, T = V.copy(), T.copy(); a_ = c.opening["angle"]; m = np.array([-np.sin(np.radians(a_)), np.cos(np.radians(a_)), 0]); s, f = side_of(V, a_); k = f & (abs(s) < snap) & (V[:, 2] > low); V[k] -= s[k, None] * m; s = side_of(V, a_)[0]; s[k] = 0
    E = np.unique(np.sort(np.vstack([T[:, [0, 1]], T[:, [1, 2]], T[:, [2, 0]]]), 1), axis=0); a, b = E.T; w = np.divide(s[a], s[a] - s[b], out=np.zeros(len(E)), where=s[a] != s[b]); P = V[a] + (V[b] - V[a]) * w[:, None]; cut = (s[a] * s[b] < 0) & side_of(P, a_)[1] & (P[:, 2] > low); mid = {tuple(e): len(V) + i for i, e in enumerate(E[cut])}; V = np.vstack([V, P[cut]]); on = np.r_[s == 0, np.ones(cut.sum(), bool)] & (V[:, 2] > low) & side_of(V, a_)[1]; out = []
    for t in T.tolist():
        h = [mid.get(tuple(sorted((t[i], t[(i + 1) % 3])))) for i in range(3)]; n = sum(x is not None for x in h)
        if n == 0: out.append(t)
        elif n == 1: i = next(i for i in range(3) if h[i] is not None); p, q, r = t[i], t[(i + 1) % 3], t[(i + 2) % 3]; out += [[p, h[i], r], [h[i], q, r]]
        else: i = next(i for i in range(3) if h[i] is None); p, q, r = t[i], t[(i + 1) % 3], t[(i + 2) % 3]; x, y = h[(i + 1) % 3], h[(i + 2) % 3]; out += [[x, r, y], [p, q, x], [p, x, y]]
    T = np.array(out); g = side_of(V[T].mean(1), a_)[0] > 0; near = [[] for _ in range(len(V))]
    for i, t in enumerate(T.tolist()):
        for v in t:
            if on[v]: near[v].append(i)
    pairs = []
    for v in np.flatnonzero(on):      # 切り口の線を渡らずに両側がつながっている点（下の端）は、分けない
        F = near[v]; par = {i: i for i in F}
        def root(i):
            while par[i] != i: i = par[i]
            return i
        for i in F:
            for j in F:
                q = (set(T[i].tolist()) & set(T[j].tolist())) - {v}
                if i < j and q and not all(on[x] for x in q): par[root(i)] = root(j)
        if len({root(i) for i in F}) > 1:
            q = len(V); V = np.vstack([V, V[v]])
            for i in F:
                if g[i]: T[i][T[i] == v] = q
            pairs.append((v, q))
    pairs = np.array(sorted(pairs, key=lambda p: -V[p[0], 2])); d = c.opening["gap_mm"] / 2000 * np.clip((V[pairs[:, 0], 2] - V[pairs[:, 0], 2].min()) / .01 + .35, 0, 1)[:, None] * m; V[pairs[:, 0]] -= d; V[pairs[:, 1]] += d; return V, T, pairs


def build(d, S0, V0, off0):
    """離した布 V0 に開き口を入れて縫い直す → 着脱に使う服（段・縫い目・切り口・腰の帯）"""
    c = d["c"]; A_, low, band = c.opening["angle"], c.opening["low"], c.band; S = {}; cut = {}
    for k in c.layers:
        V, T = V0[off0[k]:off0[k] + len(S0[k][0])], S0[k][1]
        if k in low: V, T, cut[k] = slit(V, T, low[k], c)
        S[k] = (V, T)
    V, T, off, (I, W) = sew(S, c); s, f = side_of(V[I[:, 0]], A_); g = side_of(np.einsum("nk,nkj->nj", W[:, 1:], V[I[:, 1:]]), A_)[0]; bad = f & (abs(s) < .03) & (s * g < 0) & (V[I[:, 0], 2] > min(low.values()) + .005); I, W = I[~bad], W[~bad]; pairs = {k: p + off[k] for k, p in cut.items()}      # 切り口をまたぐ縫い目は外す
    # 腰の帯：上の縁を一周する、伸びにくいひも（切り口はまたがない）
    r = rim(S[band][1]); A = S[band][0]; ang = np.degrees(np.arctan2(A[r, 1], A[r, 0] + .01)); top = np.array([A[r, 2][abs((ang - x + 180) % 360 - 180) < 6].max() for x in ang]); r = r[A[r, 2] > top - .008]; c1, c0 = (set(cut[band][:, i].tolist()) for i in (1, 0)); q = (np.degrees(np.arctan2(A[r, 1], A[r, 0] + .01)) - A_) % 360; q[[v in c1 for v in r]] = 0.; q[[v in c0 for v in r]] = 360.; r = r[np.argsort(q)]
    return dict(S=S, V=V, T=T, off=off, stitch=(I, W), pairs=pairs, belt=r + off[band], c=c)


def garment(d, o):
    """→ (計算する服：段ごとに縫った布＋硬い板, 板を布へ留めるひも)"""
    c_ = d["c"]; F_ = c_.fabric; H_ = c_.plate; V, T, off, S = o["V"], o["T"], o["off"], o["S"]; a = off[H_["part"]]; P = plates(d, V[a:], T[T[:, 0] >= a] - a); I, W = o["stitch"]; ok = (I[:, 1:] < a).all(1); c = Cloth(c_.name, V[:a], T[T[:, 0] < a], F_["material"], density=F_["density"], friction=F_["friction"], over=True); c.rest = c.V.copy(); c.stitch = (I[ok], W[ok])
    X = V[off[c_.band]:][: len(S[c_.band][0])]; r = rim(S[c_.band][1]); top = r[S[c_.band][0][r, 2] > c_.top]; clothes, tacks = [c], []
    for n, (q, F) in zip(H_["names"], P): Y = X[top]; f, B, dd = bary(q, F, Y); g = (dd < .03) & (abs(np.degrees(np.arctan2(Y[:, 1], Y[:, 0] + .01))) > 50); p = Cloth(n, q, F, H_["material"], density=H_["density"], friction=H_["friction"], over=True, gap=.003); p.rest = q.copy(); clothes.append(p); i = off[c_.band] + top[g]; tacks.append((c.name, n, np.c_[i, i, i, F[f[g]]], np.c_[np.ones(len(i)), np.zeros((len(i), 2)), B[g]], 20., np.linalg.norm(V[i] - np.einsum("nk,nkj->nj", B[g], q[F[f[g]]]), axis=1)))
    return clothes, tacks


def ring_at(o, deg):
    """腰の輪の、真正面から左へ deg 度の所の点（上の縁のまわり 2.2 cm）"""
    A_ = o["c"].opening["angle"]; V = o["V"]; b = o["belt"]; a = np.degrees(np.arctan2(V[b, 1], V[b, 0] + .01)); s = side_of(V, A_)[0]; j = b[np.argmin(abs((a - deg + 180) % 360 - 180))]; m = o["off"][o["c"].plate["part"]]; near = np.flatnonzero(np.linalg.norm(V[:m] - V[j], axis=1) < .022); f = abs(deg - A_) < 30; return near[(s[near] * np.sign(deg - A_) > 0) | (not f)]


def links(c, o, done, belt=120., hook=120.):
    """帯と、ホックを（done：下から残っている数。負なら、上から留めた数）、短いひもとして足す（強さ, 点の組, 長さ）"""
    n = o["c"].opening["hooks"]; R = c.rest; b = o["belt"]; J = [np.c_[b[:-k], b[k:]] for k in (1, 3)]; p = np.vstack([x for x in o["pairs"].values()]); z = R[p[:, 0], 2]; edge = np.linspace(z.max() + 1e-4, z.min() - 1e-4, n + 1); keep = z <= edge[n - done] if done >= 0 else z >= edge[-done]
    return [(belt, np.vstack(J), .95), (hook, p[keep], 1.)]      # 帯は型より5%短くして、腰に掛ける


def attach(s, o, done, **k):
    """場面へ、帯とホックを加える（同じ服どうしの留め）"""
    c = s.clothes[0]; R = c.rest; s.tacks = [t for t in s.tacks if t[0] != t[1]]
    for w, p, l in links(c, o, done, **k):
        if len(p): i, j = p.T; s.tacks.append((c.name, c.name, np.c_[i, i, i, j, j, j], np.tile([1., 0, 0, 1, 0, 0], (len(p), 1)), w, np.linalg.norm(R[i] - R[j], axis=1) * l))
    return s
