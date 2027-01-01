# Copyright (c) 2026 Lida
"""翼の検査：羽軸の線が、体・服の面を突き抜けている所を、開き具合ごとに数える。髪とは調べない（2026-12-29 Lida の判断。羽は髪の間から出る）。羽根どうしの重なりは数えない（段の重なりは図で見る）"""
import numpy as np
from . import spread


def skin(p, rig, D, P, f=0):
    i = [rig.i[a] for a in p.W]; W = np.stack([p.W[a] for a in p.W], 1); W = W / np.maximum(W.sum(1, keepdims=True), 1e-9); return sum(W[:, a:a + 1] * ((p.V - rig.H[j]) @ D[j, f].T + P[j, f]) for a, j in enumerate(i))


def pierce(b, q, D, P, amounts=(-1, -.5, 0, .5, 1), skip=("影", "Hair")):
    """→ [dict(開き, 相手, 羽根 の一覧, 深さmm)]。根元の8%は体の中に埋めてよい。amounts が None なら、羽の動きまで入った姿勢 D・P の先頭のコマをそのまま調べる"""
    from ..core.geom import Tree
    wings = [n for n in b.parts if n.startswith(q["名"] + ".")]; out = []; still = amounts is None; amounts = [0.] if still else amounts; F = len(amounts); D = np.repeat(D[:, :1], F, 1); P = np.repeat(P[:, :1], F, 1); None if still else spread.apply(b.rig, D, P, q, np.asarray(amounts, float))
    from ..core.geom import tris      # 羽の届く範囲にある面だけを、1つの探し方にまとめる
    names = [n for n in b.parts if n not in wings and not any(k in n for k in skip) and len(b.parts[n].T)]; now = {n: skin(b.parts[n], b.rig, D, P) for n in names}; box = [skin(b.parts[w], b.rig, D, P, f) for w in wings for f in range(F)]; lo, hi = np.min([v.min(0) for v in box], 0) - .02, np.max([v.max(0) for v in box], 0) + .02; o, BV, BT, own = 0, [], [], []
    for k, n in enumerate(names):
        v, q3 = now[n], np.asarray(b.parts[n].T); q3 = q3 if q3.shape[1] == 3 else tris(q3); q3 = q3[((v[q3].max(1) > lo) & (v[q3].min(1) < hi)).all(1)]
        if len(q3): BV.append(v); BT.append(q3 + o); own.append(np.full(len(q3), k)); o += len(v)
    if not BT: return []
    tree, own = Tree(np.concatenate(BV), np.concatenate(BT)), np.concatenate(own)
    for f, a in enumerate(amounts):
        for w in wings:
            p = b.parts[w]; V = skin(p, b.rig, D, P, f)
            S, N = [], []
            for k, (nm, C) in enumerate(zip(p.pieces, p.spines)):
                if nm == "腕": continue
                j = np.flatnonzero(p.piece == k)[0]; r = [b.rig.i[x] for x in p.W]; u = np.array([p.W[x][j] for x in p.W]); X = sum(u[z] * ((C - b.rig.H[i]) @ D[i, f].T + P[i, f]) for z, i in enumerate(r) if u[z] > 0); m = max(1, int(len(C) * .08)); S += list(zip(X[m:-1], X[m + 1:])); N += [nm] * (len(C) - 1 - m)
            A, B = np.array([s[0] for s in S]), np.array([s[1] for s in S]); L = np.linalg.norm(B - A, axis=1); d = (B - A) / np.maximum(L, 1e-9)[:, None] + 0.
            e, i = tree.ray(A, d, 1.); on = e < L
            for n in dict.fromkeys(names[own[k]] for k in i[on]):
                h = on & (own[np.maximum(i, 0)] == names.index(n))
                if h.any(): out.append(dict(開き=float(a), 翼=w[-1], 相手=n, 羽根=sorted({N[i] for i in np.flatnonzero(h)}, key=lambda s: (s.split()[0], int(s.split()[1]))), 所=np.round(A[h].mean(0) * 1000).astype(int).tolist()))
    return out
