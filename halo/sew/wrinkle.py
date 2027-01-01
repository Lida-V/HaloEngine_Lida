# Copyright (c) 2026 Lida
"""張った布の引きじわ。設定画のしわの線を書くと、布を細くへこませ、下側をわずかに盛り、影の色を添える。
部品に "wrinkles": {"strokes": [{"view": "front", "line": [[横 cm, 高さ cm], …], "wide": 6, "deep": 1.2, "tone": 0.6}, …], "mirror": true, "color": "#c5cce4"} と書く（steps の部品だけ）。
view は halo/sew/relief.py と同じ（正面・背面・角度・軸）。wide しわの幅 mm、deep 深さ mm、tone 影の濃さ 0〜1。線の両端は自然に消える。"""
import numpy as np
from ..core.geom import lin, normals, unit, weld
KEYS = {"strokes", "mirror", "color"}
ONE = dict(view="front", wide=6., deep=1.2, tone=.6)


def lines(q, V, T):
    """しわの線 → [(点, 面の向き, 端からの割合, 設定), …]"""
    from .relief import Chart, curve
    charts, out = {}, []
    for i, k in enumerate(q["strokes"]):
        x = set(k) - {"line", *ONE}
        if x or "line" not in k: raise ValueError(f"しわ {i + 1}: 項目を直してください（{'、'.join(sorted(x)) or 'line が要ります'}）")
        k = dict(ONE, **k); key = str(k["view"])
        if key not in charts: charts[key] = Chart(k["view"], ["布"], dict(V=V, T=T, at=q["at"], parts={"布": (V, T)}))
        c = charts[key]; L = curve([[*p[:2], 1.] for p in k["line"]], False, 40, wide=.08 if c.arm and c.deg else 1.); P, N = c(L[:, :2]); t = np.linspace(0, len(P) - 1, 480); P, N = (np.stack([np.interp(t, np.arange(len(P)), q[:, i]) for i in range(3)], 1) for q in (P, N)); N = unit(N); u = np.linspace(-1, 1, len(P)); out.append((P, N, (1 - u * u) ** .7, k))
        if q.get("mirror"): m = np.array([1, -1, 1.]); out.append((P * m, N * m, (1 - u * u) ** .7, k))
    return out


def split(p):
    """四角を、短い方の対角線で割り直す（面の順と数は変えない）。段が斜めに走る布では、長い対角線がしわを斜めにまたいで細かい波になる"""
    Q = getattr(p, "quads", None); T = np.asarray(p.T)
    if Q is None or np.shape(Q)[-1] != 4: return
    Q = np.asarray(Q); four = Q[:, 3] >= 0
    if len(T) != np.where(four, 2, 1).sum(): return
    at = np.cumsum(np.r_[0, np.where(four, 2, 1)])[:-1][four]; q = Q[four]; a, b, c, d = (p.V[q[:, i]] for i in range(4)); ok = (T[at] == q[:, [0, 1, 2]]).all(1) & (T[at + 1] == q[:, [0, 2, 3]]).all(1); k = np.flatnonzero(ok & (np.linalg.norm(b - d, axis=1) < np.linalg.norm(a - c, axis=1) * .995))
    N = lambda x, y, z: np.cross(p.V[y] - p.V[x], p.V[z] - p.V[x]); A, B = N(q[k, 0], q[k, 1], q[k, 3]), N(q[k, 1], q[k, 2], q[k, 3]); k = k[((A * B).sum(1) > 0) & ((A * N(q[k, 0], q[k, 1], q[k, 2])).sum(1) > 0)]
    T = T.copy(); T[at[k]] = q[k][:, [0, 1, 3]]; T[at[k] + 1] = q[k][:, [1, 2, 3]]; p.T = T


def make(p, q, against):
    """できた部品の表と裏を、同じだけ動かす"""
    bad = set(q) - KEYS
    if bad: raise ValueError(f"{p.name}: wrinkles: 知らない項目 {'、'.join(sorted(bad))}（使えるのは {'・'.join(sorted(KEYS))}）")
    from scipy.spatial import cKDTree
    V, T = np.asarray(p.V, float), np.asarray(p.T); g = p.weld if p.weld is not None else weld(V, 1e-6); n = int(g.max()) + 1; X = np.zeros((n, 3)); X[g] = V; F = g[T]; N = unit(sum(np.stack([np.bincount(F[:, i], np.cross(X[F[:, 1]] - X[F[:, 0]], X[F[:, 2]] - X[F[:, 0]])[:, k], n) for k in range(3)], 1) for i in range(3))); D, tone = np.zeros((n, 3)), np.zeros(n)
    for P, M, e, k in lines(dict(q, at=against["at"]), V, T):
        w = k["wide"] / 1000; d, j = cKDTree(P).query(X); i = np.flatnonzero((d < w * 3.2) & (np.abs((N * M[j]).sum(1)) > .25)); j = j[i]; Z = unit(np.gradient(P, axis=0)); S = np.cross(M, Z); S = S * np.sign(S[:, 2:] + 1e-9); r = X[i] - P[j]; off = (r * S[j]).sum(1); deep = r @ np.zeros(3) + np.abs((r * M[j]).sum(1)) < .006; a = np.linalg.norm(r - M[j] * (r * M[j]).sum(1)[:, None] - S[j] * off[:, None], axis=1); f = e[j] * np.exp(-(a / w) ** 2) * deep      # off は線から上への距離
        x = off / w; h = -np.exp(-(x / .55) ** 2) + .55 * np.exp(-((x + 1.35) / .8) ** 2) + .25 * np.exp(-((x - 1.3) / .7) ** 2); D[i] += M[j] * (f * h * k["deep"] / 1000)[:, None]; tone[i] = np.maximum(tone[i], f * k["tone"] * np.where(x > 0, np.exp(-(x / .55) ** 2), np.exp(-(x / 1.1) ** 2)))
    p.V = V + D[g]; split(p); T = p.T; p.N = normals(p.V, T, g)
    if tone.max() > 0:
        c = np.array(p.col if p.col is not None else np.tile(p.mats[0].color, (len(V), 1)), float); t = tone[g][:, None]; p.col = c * (1 - t) + lin(q.get("color", "#c5cce4")) * t
        for m in p.mats: m.vcol, m.color = True, (1, 1, 1)
    return p
