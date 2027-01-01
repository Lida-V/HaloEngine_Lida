# Copyright (c) 2026 Lida
"""束（kind "panel"）：幅のある1枚の面。不規則な谷が根元から走り、その谷から毛先が何本もの爪に割れる。
升目は毛の流れに沿い、谷と割れ目は必ず升目の線の上に来る。厚みがあり、閉じた立体になる。

u は束の横の位置 0〜1、t は根元 0〜毛先 1。
  ribs   谷の数（数1つなら間隔は乱数で不ぞろいに）。または [[u, 深さの割合, 始まり t, 終わり t], …]
  relief 谷の深さ mm
  cuts   割れ目 [[u, t], …]。t から先が割れる。数1つなら、その本数を fork のまわりに置く
  round  0〜1。谷と谷の間を、1本ずつの丸い毛束にする（谷は鋭い V 字）。0 なら、平らな面に細い筋を彫る
  lead   割れ目の手前、どれだけ前から谷を始めるか（t の長さ。0.3）
  fork   cuts を数で書いたときの、割れ始め t
  tips   爪ごとの長さ 0.3〜1（割れ目の数＋1個）。drift 爪ごとの、先の横ずれ mm
  bulge  断面のふくらみ mm、tuck 両端を下へ沈める量 mm、arc 点ごとの、横の丸まり mm（まん中に対して両端が下がる量。書かなければ、頭の丸みに合わせる）、taper いちばん外の縁が細り始める t"""
import numpy as np
from ..core.geom import ss
from .thin import cap, turned, under
XI = np.array([0, .14, .36, .64, .86, 1.])               # 谷と谷の間の、横の分け方
XR = np.array([0, .08, .19, .34, .5, .66, .81, .92, 1.])  # round のとき。丸みの立ち上がる縁を細かく


def plan(q, rng, wide):
    """数で書かれた項目を、1つずつの値にする → 谷 [(u, 深さ, t0, t1)], 割れ目 [(u, t)], 長さ, 横ずれ mm。wide：いちばん広い幅 mm"""
    c = q.get("cuts", 0)
    if isinstance(c, (int, float)):
        k = int(c); s = np.cumsum(rng.uniform(.55, 1.5, k + 1)); c = [[float(u), float(np.clip(q["fork"] + rng.uniform(-.14, .12), .05, .93))] for u in s[:-1] / s[-1]]
    c = sorted([list(x) for x in c]); n = len(c) + 1; tips = q.get("tips") or ([1.] if n == 1 else rng.uniform(.80, 1., n).tolist()); m = q.get("drift")
    if m is None: m = [0.] if n == 1 else (rng.uniform(-.25, .45, n) * wide / n * rng.choice([-1, 1])).tolist()
    elif isinstance(m, (int, float)): m = [float(m)] * n
    r = q.get("ribs", 0)
    if isinstance(r, (int, float)):
        k = int(r); s = np.cumsum(rng.uniform(.5, 1.6, k + 1)); r = [[float(u), float(rng.uniform(.35, 1.)), float(rng.choice([0, rng.uniform(.1, .5)])), float(rng.choice([1, rng.uniform(.6, 1.)]))] for u in s[:-1] / s[-1]]
    near = max(.035, 5. / max(wide, 1)); r = [x for x in r if all(abs(x[0] - y[0]) > near for y in c) and near < x[0] < 1 - near]
    return sorted([tuple(x) for x in r]), [tuple(x) for x in c], tips, m


TIP = 1.6e-4      # 段を抜く束の、毛先の最小の幅 m


def surface(q, rng, rows, p, S, U, w, th, L, arc, place, plain=False):
    """中心線 p・横 S・外 U・半幅 w・厚み th（行ごと、m）→ 点, 四角面, t, x, u, 谷と縁の濃さ 0〜1（塗りに使う）, 上の面の格子, その横の位置。
    place(点 (行,列,3), 厚み, level) → 動かした点：頭や体から離す。level は、動かす量を細い爪の中でそろえる関数。plain：裏の面を、谷と縁の列だけで張る"""
    n = len(p); wide = float(2000 * w.max()); ribs, cuts, tips, drift = plan(q, rng, wide); arc = np.clip(arc, -.9 * w, .9 * w)
    if cuts: c0 = min(t for _, t in cuts); w = np.where(rows > c0, np.maximum(w, .5 * np.interp(c0, rows, w)), w)      # 割れる束は、爪が1点に集まらないよう、全体の幅を残す
    B = sorted([(u, None, (d, a, b)) for u, d, a, b in ribs] + [(u, t, (1., max(0, t - q["lead"]), 1.)) for u, t in cuts]); cu = [0.] + [u for u, _ in cuts] + [1.]; ct = [q["taper"]] + [t for _, t in cuts] + [q["taper"]]; deep = q["relief"] / 1000
    wob = {u: (rng.uniform(0, 6.3), rng.uniform(.6, 1.5), rng.uniform(.10, .26)) for u, *_ in B}; env = {u: d * ss(a, a + .16, rows) * (1 - ss(b - .16, b, rows) * (b < 1)) for u, _, (d, a, b) in B}; gap = min([b - a for a, b in zip([0.] + [x[0] for x in B], [x[0] for x in B] + [1.])]) if B else 1.
    line = lambda u: np.full(n, u) + (np.sin(wob[u][0] + 2 * np.pi * wob[u][1] * rows) - np.sin(wob[u][0])) * wob[u][2] * gap if u in wob else np.full(n, u)      # 谷は、まっすぐでなくゆるく揺れる
    G, H, E, TT, XT, UU, DK, share, ratio = [], [], [], [], [], [], [], [], []; f = lambda A, t: np.stack([np.interp(t, rows, A[:, i]) for i in range(3)], -1)
    for j in range(len(cu) - 1):
        inner = [x[0] for x in B if cu[j] < x[0] < cu[j + 1] and x[1] is None]; e = [cu[j]] + inner + [cu[j + 1]]; lines = [line(x) for x in e]; big = max([c for c, k in ((ct[j], j > 0), (ct[j + 1], j < len(cu) - 2)) if k] or [0.]); end = max(float(tips[j]), big + .06, q["taper"] + .06 if q["taper"] < 1 else 0); end = min(end, 1.)
        t = np.where(rows > big, big + (rows - big) * (end - big) / max(1 - big, 1e-6), rows); X = [lines[0]] + [lines[k] * (1 - g) + lines[k + 1] * g for k in range(len(e) - 1) for g in (XR if q.get("round") else XI)[1:]]; X = np.stack(X, 1); X = np.stack([np.interp(t, rows, X[:, c]) for c in range(X.shape[1])], 1); xi = (X - X[:, :1]) / np.maximum(X[:, -1:] - X[:, :1], 1e-9)
        gl, gr = (np.clip((t - c) / max(end - c, 1e-6), 0, 1) for c in (ct[j], ct[j + 1])); W = np.interp(t, rows, w); tip = (X[:, 0] + X[:, -1]) / 2 + drift[j] / 2000 / np.maximum(W, 1e-4) * np.maximum(gl, gr) ** 2.4; pull = lambda g: .09 * np.minimum(1, .3 + g / .12) * (g > 0) + .895 * g ** 1.9; a = X[:, 0] + (tip - X[:, 0]) * pull(gl); b = X[:, -1] + (tip - X[:, -1]) * pull(gr)
        if plain: mid_, least = (a + b) / 2, np.maximum((b - a) / 2, TIP / 4 / np.maximum(W, TIP / 2)); a, b = mid_ - least, mid_ + least      # 毛先が1点に集まると、高さ 0.001 mm 未満の面が残る
        Y = a[:, None] + (b - a)[:, None] * xi; half = np.maximum(b - a, 0) * W
        x = 2 * X - 1; h = -np.interp(t, rows, arc)[:, None] * (2 * Y - 1) ** 2 + np.minimum(q["bulge"] / 1000, .32 * W)[:, None] * (1 - x ** 2) - np.minimum(q["tuck"] / 1000, .4 * W)[:, None] * np.exp(-(1 - np.abs(x)) * W[:, None] / np.clip(.07 * W, .0015, .0045)[:, None]) * np.interp(t, [0, .8, 1], [1, 1, .3])[:, None]
        dark = np.zeros_like(X)
        rd = float(q.get("round") or 0); slim = 1 - rd
        for u, _, _ in B:      # 谷。いちばん深い所が升目の線の上に来る
            v = np.interp(t, rows, line(u)); d = np.abs(X - v[:, None]) * 2 * W[:, None]; h = h - slim * np.minimum(deep, .22 * half + 1e-4)[:, None] * np.interp(t, rows, env[u])[:, None] * np.exp(-d / .0034); dark = np.maximum(dark, np.interp(t, rows, env[u])[:, None] * np.exp(-(d / .0021) ** 2))
        if rd:      # 谷と谷の間ごとに、丸い山。両わきの谷の深さは、それぞれの谷の強さ（env）で決まる
            En = [np.interp(t, rows, env[u]) if u in env else np.full(len(t), .3 if u in (0., 1.) else 1.) for u in e]; Lw = [np.interp(t, rows, x) for x in lines]; nc = len(XR) - 1; arch = lambda s: (1 - np.clip(s, 0, 1)) ** 2.3; cut_ = np.zeros_like(X)
            for m in range(len(e) - 1):
                R = np.maximum((Lw[m + 1] - Lw[m]) * W, 1e-5); D = np.minimum(deep, .62 * R)[:, None]; a_, b_ = m * nc, (m + 1) * nc + 1; dl = np.abs(X[:, a_:b_] - Lw[m][:, None]) * 2 * W[:, None] / R[:, None]; dr = np.abs(Lw[m + 1][:, None] - X[:, a_:b_]) * 2 * W[:, None] / R[:, None]; cut_[:, a_:b_] = np.maximum(cut_[:, a_:b_], D * (En[m][:, None] * arch(dl) + En[m + 1][:, None] * arch(dr)))
            h = h - rd * cut_
        hc = h.mean(1, keepdims=True); q_ = ((b - a) / np.maximum(X[:, -1] - X[:, 0], 1e-9))[:, None] * np.minimum(1, W / .006)[:, None]; ratio.append(q_); h = hc + (h - hc) * q_      # 細る爪では、起伏も一緒に小さくする
        g = np.minimum(gl, gr); k = ss(0, .3, g); y = 2 * xi - 1; h = h + (np.minimum(.16 * half, .0028) * k)[:, None] * (1 - y ** 2) + (.45 * np.interp(t, rows, th) * k * (1 if j % 2 else -1))[:, None]
        dark = np.maximum(dark, k[:, None] * np.exp(-((1 - np.abs(y)) * half[:, None] / .0012) ** 2)); DK.append(dark)
        thin = np.where(y < 0, np.minimum(1, 6 * gl)[:, None] if j else 1., np.minimum(1, 6 * gr)[:, None] if j < len(cu) - 2 else 1.); body = np.minimum(np.interp(t, rows, th), .5 * half + 1.2e-4)[:, None] * (1 - .8 * thin * np.abs(y) ** 3)
        G.append(f(p, t)[:, None] + f(S, t)[:, None] * ((2 * Y - 1) * W[:, None])[..., None]); H.append(h); E.append(body); TT.append(np.repeat(t[:, None], X.shape[1], 1)); XT.append(y); UU.append(X); share.append(int(np.flatnonzero(rows <= ct[j + 1] + 1e-9)[-1]) if j < len(cu) - 2 else 0)
    Un = [f(U, t[:, 0])[:, None] for t in TT]; k = np.cumsum([0] + [g.shape[1] for g in G]); A = np.concatenate([g + u * h[..., None] for g, u, h in zip(G, Un, H)], 1); level = lambda m: np.concatenate([(lambda x, c: c + (x - c) * r)(m[:, k[j]:k[j + 1]], m[:, k[j]:k[j + 1]].mean(1, keepdims=True)) for j, r in enumerate(ratio)], 1); A = place(A, np.concatenate(E, 1), level); Z = np.concatenate([np.broadcast_to(u, g.shape) for u, g in zip(Un, G)], 1); C = A - Z * np.concatenate(E, 1)[..., None]
    for X in (A, C):
        for j, r in enumerate(share[:-1]): a, b = k[j + 1] - 1, k[j + 1]; m = (X[: r + 1, a] + X[: r + 1, b]) / 2; X[: r + 1, a] = X[: r + 1, b] = m
    m = A.shape[1]; idx = np.arange(2 * n * m).reshape(2, n, m); F = []
    for j, r in enumerate(share[:-1]): idx[:, : r + 1, k[j + 1]] = idx[:, : r + 1, k[j + 1] - 1]
    for j in range(len(G)):
        a, b = idx[0][:, k[j]:k[j + 1]], idx[1][:, k[j]:k[j + 1]]; c = under(a.shape[1], len(XR if q.get("round") else XI) - 1) if plain else np.arange(a.shape[1]); d = b[:, c]; F += [np.stack([a[:-1, :-1], a[:-1, 1:], a[1:, 1:], a[1:, :-1]], -1).reshape(-1, 4), np.stack([d[:-1, :-1], d[1:, :-1], d[1:, 1:], d[:-1, 1:]], -1).reshape(-1, 4)]
        for e, r0 in ((0, share[j - 1] if j else 0), (-1, share[j] if j < len(G) - 1 else 0)): x, y = a[r0:, e], b[r0:, e]; F.append(np.stack([x[:-1], x[1:], y[1:], y[:-1]] if e == 0 else [x[:-1], y[:-1], y[1:], x[1:]], -1))
        F += [turned(cap(a[0], b[0], c)), cap(a[-1], b[-1], c)] if plain else [np.stack([a[0, :-1], b[0, :-1], b[0, 1:], a[0, 1:]], -1), np.stack([a[-1, :-1], a[-1, 1:], b[-1, 1:], b[-1, :-1]], -1)]
    F = np.concatenate(F); use, new = np.unique(F, return_inverse=True); F = new.reshape(-1, 4); V = np.concatenate([A.reshape(-1, 3), C.reshape(-1, 3)])[use]; two = lambda X: np.r_[X.ravel(), X.ravel()][use]; c = V[F]; mid = c.mean(1); nn = np.cross(c[:, 2] - c[:, 0], c[:, 3] - c[:, 1])
    if (mid * nn).sum() < 0: F = turned(F) if plain else F[:, ::-1]
    row = np.repeat(rows[:, None], m, 1); return V, F, two(row), two(np.concatenate(XT, 1)), two(np.concatenate(UU, 1)), np.concatenate(DK, 1), A, np.concatenate(UU, 1), np.arange(len(use))[use < m], (use % (n * m) // m, use // (n * m) * m + use % m, [e for i in range(len(G)) for e in (k[i], k[i + 1] - 1)])
