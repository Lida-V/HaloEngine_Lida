# Copyright (c) 2026 Lida
"""任意の頭（点と三角）へ、区分けした全面四角の網目を張る。耳は張らない（頭の丸みで埋める）。
区分け：目の輪・口の輪・鼻筋・頬の内と外・あご・額・側頭〜後ろ・頭頂・首。
並びは「まん中から後ろへの列 × 上から下への段」の格子で、目と口の所だけ四角く空けて輪で埋める。頭頂は四角い格子のふた。"""
from dataclasses import dataclass
import numpy as np
from ..core.geom import Tree, ss, unit
NAMES = ["目の輪", "口の輪", "鼻筋", "頬の内", "頬の外", "あご", "額", "側頭", "頭頂", "首"]
COLORS = ["#ef5350", "#9575f0", "#ff9d1c", "#17a67c", "#5468e0", "#b08045", "#26c1d8", "#f2a3d2", "#ffd23e", "#9aa0a8"]


@dataclass
class Quad:
    V: np.ndarray      # (n,3)
    F: np.ndarray      # (m,4) 外向き
    patch: np.ndarray  # (m,) NAMES の番号
    mirror: np.ndarray # (n,) 左右の相手
    eye: dict          # {"L": 縁の点の並び, "R": …}
    mouth: np.ndarray  # 口の縁の点の並び
    ring: np.ndarray = None   # 首の下の端の輪。前の中央 → 本人の左 → 後ろ → 右


LOOSE = 12
DENSITY = dict(fine={}, mid=dict(a=4, b=8, c=8, e=4, up=4, cheek=4, chin=3, neck=7, ring=4, cap=7))   # fine: 目30・口30点。mid: 目24・口24・首まわり40点


def layout(a=5, b=10, c=22, e=5, up=5, cheek=5, chin=4, neck=8, ring=4, cap=13, half=None):
    """half: 首の輪の半周の辺の数。列の数 W と違えば、3本を1本へ減らす四角の段を足す。
    半分（本人の左）の格子。戻り値：点の名前 → 番号、面、区分け、決まった場所の点"""
    idx = {}; F, P = [], []
    def p(*k): return idx.setdefault(k, len(idx))
    if half and half != a + b + c:
        if a + b + c < half: c = half - a - b
        c += (a + b + c - half) % 2
        if a + b + c > 3 * half: raise ValueError("首の輪の点が少なすぎます")
    W = a + b + c; rows = [up, e, cheek, e, chin, neck]; R = np.cumsum([0] + rows)
    hole = lambda i, j: (a <= j < a + b and R[1] <= i < R[2]) or (j < a and R[3] <= i < R[4])
    for i in range(R[-1]):
        for j in range(W):
            if hole(i, j): continue
            q = 9 if i >= R[5] else 7 if j >= a + b else 6 if i < R[1] else 2 if j < a and i < R[3] else 5 if i >= R[4] else 3 if j < a + b // 2 else 4; F.append([p("g", i, j), p("g", i, j + 1), p("g", i + 1, j + 1), p("g", i + 1, j)]); P.append(q)
    eo = [("g", R[1], j) for j in range(a, a + b)] + [("g", i, a + b) for i in range(R[1], R[2])] + [("g", R[2], j) for j in range(a + b, a, -1)] + [("g", i, a) for i in range(R[2], R[1], -1)]; n = len(eo)   # 目：目頭の上から外回り
    for r in range(ring):
        for k in range(n): x = lambda r, k: p(*eo[k % n]) if r == 0 else p("e", r, k % n); F.append([x(r, k), x(r + 1, k), x(r + 1, k + 1), x(r, k + 1)][::-1]); P.append(0)
    mo = [("g", R[3], j) for j in range(a + 1)] + [("g", i, a) for i in range(R[3] + 1, R[4])] + [("g", R[4], j) for j in range(a, -1, -1)]; m = len(mo)   # 口：上のまん中から口角を回って下のまん中
    for r in range(ring):
        for k in range(m - 1): x = lambda r, k: p(*mo[k]) if r == 0 else p("m", r, k); F.append([x(r, k), x(r + 1, k), x(r + 1, k + 1), x(r, k + 1)][::-1]); P.append(1)
    # 頭頂のふた：前の辺 cap 列（まん中から）、横の辺 W−2cap 段、後ろの辺 cap 列
    q = W - 2 * cap; top = lambda i, j: p("g", 0, j) if i == 0 else p("g", 0, W - j) if i == q else p("g", 0, cap + i) if j == cap else p("t", i, j)
    for i in range(q):
        for j in range(cap): F.append([top(i, j), top(i + 1, j), top(i + 1, j + 1), top(i, j + 1)]); P.append(8)
    half = half or W; k3 = (W - half) // 2; param = [0.]
    if k3:   # 3本 → 1本を k3 か所、残りはまっすぐ。前から後ろへ均等に散らす
        j = 0; g = lambda x: p("g", R[-1], x)
        for h in range(half):
            t = (h + 1) * k3 // half > h * k3 // half; A, B = p("r", h), p("r", h + 1)
            if t: u, v = p("s", h, 0), p("s", h, 1); F += [[g(j), g(j + 1), u, A], [g(j + 1), g(j + 2), v, u], [g(j + 2), g(j + 3), B, v], [u, v, B, A]]; P += [9] * 4; param += [h + 1 / 3, h + 2 / 3, h + 1.]; j += 3
            else: F.append([g(j), g(j + 1), B, A]); P.append(9); param.append(h + 1.); j += 1
    return idx, np.array(F), np.array(P), dict(half=half, k3=k3, param=np.array(param) / half if k3 else np.arange(W + 1) / W, a=a, b=b, c=c, W=W, R=R, ring=ring, n=n, m=m, cap=cap, q=q, e=e)


def marks_of(base):
    """素体（Base）の目・口の縁などを、retopo に渡す目印にする。単位は素体のまま"""
    from .gaze import kind
    f = base.face; names = [m.name for m in f.mats]; ks = np.array([kind(m) for m in f.mats]); w = f.weld; rep = np.unique(w, return_index=True)[1]
    def ring(A, B):   # 2つの材質の境の点
        g = lambda S: np.unique(w[f.T[np.isin(ks[f.mat], S)]]); return f.V[rep[np.intersect1d(g(A), g(B))]]
    skin = ("skin", "skin_plain"); low = [f.V[f.T[f.mat == i], 2].min() if ks[i] == "skin" and (f.mat == i).any() else np.inf for i in range(len(names))]; body = names[int(np.argmin(low))]; top = f.V[np.unique(f.T[np.isin(ks[f.mat], skin)]), 2].max(); on = lambda m: np.unique(w[f.T[m]]); seam = f.V[rep[np.intersect1d(on(f.mat == names.index(body)), on(np.isin(ks[f.mat], skin) & (f.mat != names.index(body))))], 2].mean()   # 体の肌：いちばん下まである肌の材質。首は、体との境より下では切らない（肩を拾う）
    L = base.landmarks; return dict(marks(ring(skin, ("socket",)), ring(("oral",), skin), L["nose"], L["chin"], max(L["chin"][2] - .159 * (top - L["chin"][2]), seam), L["eye"]), skip=[n for n, k in zip(names, ks) if k not in skin or n == body], body=body)


def marks(eye, mouth, nose, chin, neck, center=None, neck_ring=None):
    """外から来た頭の目印を作る。eye: 目の縁の点、mouth: 口の縁の点（どちらも順不同、本人の左 +Y だけ使う）、nose: 鼻先、chin: あご先、neck: 首を切る高さ、center: 目の中心（無ければ縁の平均）、neck_ring: 体の首の輪（渡すと縁がその点に一致する）"""
    e = np.asarray(eye, float); e = e[e[:, 1] > 0]; c = e.mean(0); e = e[np.argsort(np.arctan2((e[:, 2] - c[2]) * 2, -(e[:, 1] - c[1])))[::-1]]; m = np.asarray(mouth, float); m = m[m[:, 1] > -1e-4]; h = lambda v: m[np.abs(m[:, 1] - v) < max(.0012, np.sort(np.abs(m[:, 1] - v))[1] + 1e-6), 2]
    ys = np.linspace(0, m[:, 1].max(), 9); mz = np.interp(m[:, 1], ys, [(h(v).max() + h(v).min()) / 2 for v in ys]); up, lo = m[m[:, 2] >= mz], m[m[:, 2] < mz]; up, lo = up[np.argsort(up[:, 1])], lo[np.argsort(-lo[:, 1])]
    z = c[2] if center is None else center[2]; return dict(eye=e, mouth_upper=up, mouth_lower=np.vstack([up[-1:], lo]), nose=np.asarray(nose, float), chin=np.asarray(chin, float), center=np.array([.045 if abs(chin[0] - .119) < .02 else chin[0] - .074, 0, z + .012]), neck=neck, neck_ring=neck_ring)


def _res(p, n, closed=False):
    p = np.asarray(p, float); p = np.vstack([p, p[:1]]) if closed else p; s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]; t = np.linspace(0, s[-1], n + 1)[: n if closed else n + 1]; return np.stack([np.interp(t, s, p[:, a]) for a in range(3)], 1)


class Shell:
    """中心 C から見た頭の面。耳の所は、まわりの丸みで埋めた半径を返す"""
    def __init__(s, V, T, C, step=1.5):
        from scipy.ndimage import binary_dilation, label
        s.C, s.V, s.T, s.tr, s.step = C, V, T, Tree(V, T), step; lo, la = np.meshgrid(np.arange(-180, 180, step), np.arange(-60, 90 + step, step), indexing="ij"); s.shape = lo.shape; d = s.dir(lo, la); r, _ = s.tr.ray(np.broadcast_to(C, d.shape), d)
        far, _ = Tree(V, T).ray(C + d * .16, -d); far = np.where(np.isfinite(far), .16 - far, 0)   # 外から見たいちばん外
        box = (np.abs(lo) > 55) & (np.abs(lo) < 130) & (la > -45) & (la < 30); r = np.where(np.isfinite(r) & (r < .15), r, np.nan); r0 = s.fill(r, box | np.isnan(r)); bad = box & (np.isnan(r) | (far > r0 + .0025) | (np.abs(r - r0) > .006)); lb, n = label(bad)
        if n: c = np.bincount(lb.ravel()); c[0] = 0; bad = np.isin(lb, np.flatnonzero(c > .12 * c.max()))
        s.ear = binary_dilation(bad, iterations=max(1, int(4 / step))); s.r = s.fill(r, s.ear | np.isnan(r))
    def dir(s, lo, la): a, b = np.radians(lo), np.radians(la); return np.stack([np.cos(b) * np.cos(a), np.cos(b) * np.sin(a), np.sin(b)], -1)
    def fill(s, r, m):
        from scipy.sparse import coo_matrix, identity
        from scipy.sparse.linalg import spsolve
        n, k = r.shape; i, j = np.meshgrid(np.arange(n), np.arange(k), indexing="ij"); id_ = i * k + j; m = m.ravel(); rows, cols, w = [], [], []
        for di, dj in ((1, 0), (-1, 0), (0, 1), (0, -1)): a, b = (i + di) % n, np.clip(j + dj, 0, k - 1); rows.append(id_.ravel()); cols.append((a * k + b).ravel())
        A = coo_matrix((np.full(4 * n * k, .25), (np.concatenate(rows), np.concatenate(cols))), (n * k, n * k)).tocsr(); L = identity(n * k, format="csr") - A; v = np.where(m, 0, np.nan_to_num(r.ravel())); B = (L @ L).tocsr(); u = np.flatnonzero(m); v[u] = spsolve(B[u][:, u].tocsc(), -(B[u][:, ~m] @ v[~m])); return v.reshape(n, k)
    def __call__(s, X):
        from scipy.ndimage import map_coordinates
        d = X - s.C; u = unit(d); lo = np.degrees(np.arctan2(d[:, 1], d[:, 0])); la = np.degrees(np.arcsin(np.clip(u[:, 2], -1, 1))); c = [((lo + 180) / s.step) % s.shape[0], np.clip((la + 60) / s.step, 0, s.shape[1] - 1)]; P = np.pad(s.r, ((0, 2), (0, 0)), "wrap"); r = map_coordinates(P, c, order=1); e = map_coordinates(np.pad(s.ear.astype(float), ((0, 2), (0, 0)), "wrap"), c, order=1); q, _ = s.tr.ray(np.broadcast_to(s.C, u.shape), u); q = np.where(np.isfinite(q) & (q < .15), q, r); return s.C + u * (q * (1 - e) + r * e)[:, None]


def retopo(V, T, marks, iters=60, neck_points=None, **counts):
    """V (n,3)・T (t,3)：頭の表面（向きは正面 +X・左 +Y・上 +Z。大きさと置き場所は自由）。marks：marks_of・marks が返す辞書
      eye: 本人の左の目の縁、mouth_upper / mouth_lower: 口の縁の左半分、nose, chin: 点、center: 頭の中の中心、neck: 首の下の端の高さ
    counts: 分割の数（layout の引数、または density="mid"）
    marks["neck_ring"] (n,3) があれば、首の下の端をその点に一致させる（前の中央 → 左 → 後ろ → 右、左右対称、偶数）。無ければ首の高さで輪を作り、Quad.ring で返す
    neck_points: 輪の点の数。40（既定）か 44〜120 の4の倍数（halo/body/join.py でつながる数）。c を指定したときの既定は 2×(a+b+c)
    目や口の穴がまだ無い頭でもよい（目印の線で穴を開ける。鼻・まぶた・唇の厚みは blank.head が作る）。戻り値 Quad（元の大きさと場所）"""
    given_ = set(counts); counts = DENSITY[counts.pop("density", "fine")] | counts; nr = marks.get("neck_ring"); nr = None if nr is None else np.asarray(nr, float)
    n = (2 * sum((counts.get(k) or v) for k, v in dict(a=5, b=10, c=22).items()) if "c" in given_ else 40) if nr is None else len(nr); n = neck_points or n
    if n != 40 and (n % 4 or not 44 <= n <= 120): raise ValueError(f"首の縁が {n}点です。体とつなげるのは 40点か、44〜120点の4の倍数です（a+b+c を 20 か 22〜60 の偶数にするか、neck_points で指定してください）")
    if nr is not None and n != len(nr): raise ValueError(f"neck_points={n} と、渡された首の輪 {len(nr)}点が合いません")
    counts["half"] = n // 2
    if nr is not None:
        if len(nr) % 2 or np.abs(nr - np.roll(nr[::-1], 1, 0) * [1, -1, 1]).max() > 1e-4: raise ValueError("首の輪は、前の中央から始まる左右対称・偶数の点にしてください")
    V = np.asarray(V, float); ch = np.asarray(marks["chin"], float); h = (V[np.unique(T), 2].max() - ch[2]) / .178; o = np.array([.119, 0, 1.2946]); f = lambda p: (np.asarray(p, float) - ch) / h + o
    m = {k: f(v) for k, v in marks.items() if k in ("eye", "mouth_upper", "mouth_lower", "nose", "chin", "center", "neck_ring") and v is not None}; m["neck"] = float((marks["neck"] - ch[2]) / h + o[2]); q = _retopo(f(V), np.asarray(T), m, iters, **counts); q.V = (q.V - o) * h + ch
    if nr is not None: q.V[q.ring] = nr
    return q


# 頭（あご先〜頭頂）を 0.178 m に直してから解くので、長さはすべて頭の高さに対する比。余白と段の位置の値は、エリース・標準3体・その2人の絵への変形で確かめた
def _retopo(V, T, marks, iters=60, **counts):
    from scipy.sparse import coo_matrix, diags
    from scipy.sparse.linalg import spsolve
    idx, F, P, L = layout(**counts); n = len(idx); C = np.asarray(marks["center"], float); a, b, W, R, ring = L["a"], L["b"], L["W"], L["R"], L["ring"]; k = V[T].mean(1); given = marks.get("neck_ring")
    own = given is not None   # own: 体の側から渡された輪
    if own: cx = float(np.ptp(np.asarray(given)[:, 0]) / 2 + np.asarray(given)[:, 0].min())   # cx: 首の中心の前後
    else: d, _ = Tree(V, T).ray([[.4, 0, marks["neck"]], [-.4, 0, marks["neck"]]], [[-1., 0, 0], [1., 0, 0]]); cx = float((d[1] - d[0]) / 2) if np.isfinite(d).all() and .8 - d.sum() < .12 else .040
    if not own:   # 首の高さを通る面のうち、切り口がいちばん細い傾きで切る（前に傾いた首では後ろが高くなる）
        t = 2 * np.pi * np.arange(2 * L["half"]) / (2 * L["half"]); tr = Tree(V, T); o = np.array([cx, 0, marks["neck"]]); best = None
        for a_ in np.radians(np.arange(0, 41, 4)):
            u = np.stack([np.cos(t) * np.cos(a_), np.sin(t), -np.cos(t) * np.sin(a_)], 1); d_, _ = tr.ray(np.broadcast_to(o, u.shape), u); d_ = np.where(d_ < .09, d_, .09); d_ = (d_ + np.roll(d_[::-1], 1)) / 2; r = o + u * d_[:, None]; e = np.linalg.norm(r - np.roll(r, 1, 0), axis=1).sum() * (1 + .05 * a_)
            if best is None or e < best[0]: best = (e, r)
        given = best[1]; given[[0, L["half"]], 1] = 0; marks = marks | dict(neck_ring=given)
    if given is None: low = np.array([0, 0, marks["neck"]])
    else: given = np.asarray(given, float); low = np.linalg.lstsq(np.c_[given[:, :2], np.ones(len(given))], given[:, 2], rcond=None)[0]   # 首の輪に合わせた面 z = ax+by+c。これより下（肩）は使わない
    under = lambda q, m=0.: q[..., 2] < q[..., 0] * low[0] + q[..., 1] * low[1] + low[2] + m
    T = T[~under(k, -.004 if own else -.012) & (np.hypot(k[:, 0] - C[0], k[:, 1]) < .13)]; tr = Tree(V, T); shell = Shell(V, T, C); zt = V[:, 2].max()
    # 行き先を向き（中心から見た方向）で決め、間は網目のつながりで均等に割る
    X = np.full((n, 3), np.nan); at = lambda *k: idx[k]
    eye = np.asarray(marks["eye"], float); o = np.argmin(np.hypot(eye[:, 1] - eye[:, 1].min(), (eye[:, 2] - eye[eye[:, 1].argmin(), 2]))); eye = np.roll(eye, -o, 0); eye = eye if eye[len(eye) // 4, 2] > eye[-len(eye) // 4, 2] else np.roll(eye[::-1], 1, 0); s0 = L["e"] // 2 + (L["e"] % 2 > 0); er = _res(eye, L["n"], True); er = np.roll(er, L["e"] - s0 - L["e"] + L["n"] * 0 + 0, 0)
    # 縁の始まりは「目頭の上の角」。目頭から上へ e/2 段ぶん進んだ点
    er = np.roll(_res(eye, L["n"], True), -(L["e"] // 2), 0)
    for k in range(L["n"]): X[at("e", ring, k)] = er[k]
    mu, ml = np.asarray(marks["mouth_upper"], float), np.asarray(marks["mouth_lower"], float); m = L["m"]; h = m // 2; mu, ml = _res(mu, h), _res(ml, m - 1 - h)
    for k in range(m): X[at("m", ring, k)] = mu[k] if k <= h else ml[k - h]
    ez0, ez1 = eye[:, 2].max(), eye[:, 2].min(); ey0, ey1 = eye[:, 1].min(), eye[:, 1].max(); mz = mu[0, 2]; mw = mu[-1, 1]; no, ch = np.asarray(marks["nose"], float), np.asarray(marks["chin"], float); zc = ch[2] + .0012; gap = .012 if L["k3"] else 0; nk = marks["neck"] if given is None else given[0, 2] + gap; nkb = nk if given is None else given[len(given) // 2, 2] + gap; zb5 = max(C[2] - .052, nkb + .012)
    # まん中の線の高さ
    kn = [(0, ez0 + .62 * (zt - ez0)), (R[1], ez0 + .009), (R[2], ez1 - .006), (R[3], (no[2] + mz) / 2 + .0005), (R[4], mz - .0085), (R[5], zc), (R[6], nk)]; zr = np.interp(np.arange(R[-1] + 1), *zip(*kn)); fixed = np.zeros(n, bool)
    def front(y, z): d, _ = tr.ray([.4, y, z], [-1., 0, 0]); return np.array([.4 - d, y, z])
    def back(z): d, _ = tr.ray([-.4, 0, z], [1., 0, 0]); return np.array([-.4 + d, 0, z])
    zb = np.interp(np.arange(R[-1] + 1), [0, R[1], R[4], R[5], R[6]], [ez0 + .60 * (zt - ez0), ez0 + .016, max(C[2] - .035, zb5 + .014), zb5, nkb])
    for i in range(R[-1] + 1):
        if not (R[3] < i < R[4]):
            z = zr[i]
            if i <= R[5]: X[at("g", i, 0)] = front(0, z)
            else: t = (i - R[5]) / (R[6] - R[5]); q = np.array([ch[0] * (1 - t) ** 1.6 + .07 * (1 - (1 - t) ** 1.6), 0, zc + (nk - zc) * t]); d, _ = tr.ray([q[0] + .0, 0, C[2] - .06], unit(q - [q[0], 0, C[2] - .06])); X[at("g", i, 0)] = q
            fixed[at("g", i, 0)] = True
        X[at("g", i, W)] = back(zb[i]); fixed[at("g", i, W)] = True
    for j in range(W + 1):   # 首の下の端
        t = np.pi * j / W; d, _ = tr.ray([cx, 0, nk], [np.cos(t), np.sin(t), 0]); X[at("g", R[6], j)] = np.array([cx, 0, nk]) + min(d, .06) * np.array([np.cos(t), np.sin(t), 0]); fixed[at("g", R[6], j)] = True
    if given is not None:
        half = L["half"]; ring_ = np.asarray(given, float)[:half + 1]; on_ = lambda t: np.stack([np.interp(np.asarray(t) * half, np.arange(half + 1), ring_[:, i]) for i in range(3)], 1); t = np.arange(W + 1) / W
        if L["k3"]:
            q_ = on_((t + L["param"]) / 2) + [0, 0, .012]; q_ = tr.near(q_)[0]; q_[[0, W], 1] = 0
            for j in range(half + 1): X[at("r", j)] = ring_[j]; fixed[at("r", j)] = True
            for k in idx:
                if k[0] == "s": X[idx[k]] = on_([(k[1] + (k[2] + 1) / 3) / half])[0] + [0, 0, .005]; fixed[idx[k]] = True
        else: q_ = ring_
        for j in range(W + 1): X[at("g", R[6], j)] = q_[j]
    for i in range(1, L["q"]): t = i / L["q"]; f0, b0 = X[at("g", 0, 0)], X[at("g", 0, W)]; g = unit((unit(f0 - C) * (1 - t) + unit(b0 - C) * t) + [0, 0, 1.1 * np.sin(np.pi * t)]); X[at("t", i, 0)] = C + g * .1; fixed[at("t", i, 0)] = True
    for r in range(1, ring + 1):   # 口の輪のまん中の列
        for k, s in ((0, 1), (m - 1, -1)): o_ = X[at("g", R[3], 0)] if s > 0 else X[at("g", R[4], 0)]; x = X[at("m", ring, k)]; X[at("m", r, k)] = o_ + (x - o_) * r / ring; fixed[at("m", r, k)] = True
    for k in range(L["n"]): fixed[at("e", ring, k)] = True
    for k in range(m): fixed[at("m", ring, k)] = True
    # 目と口の輪の外の縁：縁を外へふくらませた形
    ce = np.array([0, (ey0 + ey1) / 2, (ez0 + ez1) / 2]); eo = [("g", R[1], j) for j in range(a, a + b)] + [("g", i, a + b) for i in range(R[1], R[2])] + [("g", R[2], j) for j in range(a + b, a, -1)] + [("g", i, a) for i in range(R[2], R[1], -1)]; soft = {}
    for k in range(L["n"]):
        d = er[k] - ce; w = np.array([0, (ey1 - ey0) / 2, (ez0 - ez1) / 2]); u = np.array([0, d[1] / w[1], d[2] / w[2]]); u = u / max(np.hypot(*u[1:]), .5); q = ce + u * (w + [0, .0095, .0115]); q[1] = max(q[1], .0075); soft[at(*eo[k])] = q
    mo = [("g", R[3], j) for j in range(a + 1)] + [("g", i, a) for i in range(R[3] + 1, R[4])] + [("g", R[4], j) for j in range(a, -1, -1)]
    ym = np.linspace(0, mw, 9); zm = (np.interp(ym, *mu[np.argsort(mu[:, 1])][:, 1:].T) + np.interp(ym, *ml[np.argsort(ml[:, 1])][:, 1:].T)) / 2; zm = zm - zm[0]   # 口の線の上がり下がり
    for k in range(1, m - 1): t = np.pi * k / (m - 1); y_ = (mw + .0085) * np.sin(t) ** .8; soft[at(*mo[k])] = np.array([0, y_, mz + float(np.interp(y_, ym, zm)) + .0005 + (.5 * (X[at("g", R[3], 0)][2] - X[at("g", R[4], 0)][2])) * np.cos(t)])
    for k, q in soft.items(): d, _ = tr.ray([.4, q[1], q[2]], [-1., 0, 0]); X[k] = [.4 - d if np.isfinite(d) else .1, q[1], q[2]]
    hard = fixed.copy(); fixed[list(soft)] = True
    E = np.unique(np.sort(np.concatenate([F[:, [i, (i + 1) % 4]] for i in range(4)]), 1), axis=0); A = coo_matrix((np.ones(2 * len(E)), (np.r_[E[:, 0], E[:, 1]], np.r_[E[:, 1], E[:, 0]])), (n, n)).tocsr(); D = np.asarray(A.sum(1)).ravel(); axis = C + [0, 0, 0]
    # 向き（経度・高さの角）で調和に埋める
    def ang(x): d = x - axis; return np.stack([np.arctan2(d[:, 1], d[:, 0]), np.arctan2(d[:, 2], np.hypot(d[:, 0], d[:, 1]))], 1)
    U = np.zeros((n, 3)); U[fixed] = unit(X[fixed] - axis); Lp = (diags(D) - A).tocsr(); fr = ~fixed; U[fr] = np.stack([spsolve(Lp[fr][:, fr], -(Lp[fr][:, fixed] @ U[fixed][:, i])) for i in range(3)], 1); X[fr] = axis + unit(U[fr]) * .09
    kind = np.array([k[0] for k in idx]); hard = np.zeros(n, bool); hard[[at("e", ring, k) for k in range(L["n"])] + [at("m", ring, k) for k in range(m)] + [at("g", R[6], j) for j in range(W + 1)]] = True; hard[at("g", R[5], 0)] = True; hard[kind == "r"] = True; nr = R[2] + int(np.argmin([abs(zr[i] - no[2]) for i in range(R[2], R[3])])); X[at("g", nr, 0)] = front(0, no[2]); hard[at("g", nr, 0)] = True
    kind = np.array([k[0] for k in idx]); tn = np.array([(k[1] - R[5]) / (R[6] - R[5]) if k[0] == "g" and k[1] > R[5] else 0. for k in idx]); neckrow = (tn > 0) | (kind == "s"); ringv = np.isin(kind, ["e", "m"]);
    j_ = np.array([k[2] if k[0] == "g" else 0 for k in idx]); S0, S1 = X[[at("g", R[5], v) for v in range(W + 1)]], X[[at("g", R[6], v) for v in range(W + 1)]]
    b_ = b
    def drop(X, k):   # 面へ下ろす：頭は中心からの向き、首・あごの下・目と口の輪はいちばん近い点
        out = shell(X[k])
        b = ringv[k] | neckrow[k]
        if not gap: b |= (j_[k] > a + b_) & under(X[k], gap + .03)   # うなじは首の輪の近くまで、中心からの向きでなく近い点で
        out[b] = tr.near(X[k][b])[0]; return out
    free = np.flatnonzero(~hard); mid = np.array([(k[0] == "g" and k[2] in (0, W)) or (k[0] == "m" and k[2] in (0, m - 1)) or (k[0] == "t" and k[2] == 0) for k in idx])
    for v in range(W + 1):
        for i in range(R[5] + 1, R[6]): t = tn[at("g", i, v)]; X[at("g", i, v)] = S0[v] * (1 - t) + S1[v] * t
    # あごの線：向きごとの縦の断面で、口の高さと首を結ぶ弦からいちばん張り出した点
    jaw = {}; nj = a + b + 3
    for v in range(1, nj):
        th = np.degrees(np.pi) * .52 * (v / nj) ** .92; up = X[at("g", R[4], v)] - C if v > a else None; th = th if up is None else (1 - .8) * th + .8 * np.degrees(np.arctan2(up[1], up[0])); la = np.arange(-8, -60, -.75); Pm = shell(C + shell.dir(np.full(len(la), th), la) * .1); g = ~under(Pm, .012 + gap); Pm = Pm[g]
        if len(Pm) < 8: continue
        i0 = int(np.argmin(np.abs(Pm[:, 2] - (mz + .004)))); Pm = Pm[i0:]; u = unit(Pm[-1] - Pm[0]); h_ = np.linalg.norm(np.cross(Pm - Pm[0], u), axis=1); q = Pm[int(np.argmax(h_))]; jaw[at("g", R[5], v)] = q
    if jaw:
        ks = list(jaw); Q = np.array([X[at("g", R[5], 0)]] + [jaw[k] for k in ks])
        for _ in range(3): Q[1:-1] = (Q[:-2] + 2 * Q[1:-1] + Q[2:]) / 4
        lim = zc + .5 * (mz - .0085 - zc) - .004; Q[:, 2] = np.where(Q[:, 2] > lim, lim + .004 * (1 - np.exp(-(Q[:, 2] - lim) / .004)), Q[:, 2])   # 口の下の段より上げない（あごの角で面がつぶれる）
        for k, q in zip(ks, Q[1:]): jaw[k] = q; X[k] = q
    S0 = X[[at("g", R[5], v) for v in range(W + 1)]]
    for v in range(W + 1):   # 首の輪が高い所では、あごの線の段もその上に置く
        if v and under(S0[v], gap + .008): S0[v, 2] = S1[v, 2] + .012; X[at("g", R[5], v)] = S0[v]
    for v in range(W + 1):
        # あごの線 → のどの角 → 首の下、と折れる道の上に並べる
        th = np.pi * v / W; k_ = np.clip(1 - th / 1.9, 0, 1); thr = np.array([.040 + .030 * np.cos(th), .030 * np.sin(th), nk + (zc - nk) * .72]); path = np.stack([S0[v], S0[v] * (1 - k_) + (thr + [0, 0, .006]) * k_, S1[v]]) if k_ > .05 else np.stack([S0[v], S1[v]]); pp = _res(path, R[6] - R[5])
        for i in range(R[5] + 1, R[6]): X[at("g", i, v)] = pp[i - R[5]]
    X[free] = drop(X, free)
    for it in range(iters):
        M = (A @ X) / D[:, None]; Y = X.copy(); Y[free] += .7 * (M - X)[free]
        for k, q in soft.items(): Y[k, 1:] = .55 * Y[k, 1:] + .45 * q[1:]
        for k, q in jaw.items(): Y[k] = .4 * Y[k] + .6 * q
        Y[mid & ~hard, 1] = 0; Y[free] = drop(Y, free); Y[mid & ~hard, 1] = 0; X = Y
    # 仕上げ：あごの角・うなじで折り重なった所を、面へ寄せる力を弱めてほどく
    k_ = free[(neckrow | ((kind == "g") & (np.array([k[1] for k in idx]) >= R[4]) & (j_ > a + 1)))[free]]; c_ = mid[k_]
    for it in range(LOOSE):
        Y = X[k_] + .6 * ((A @ X)[k_] / D[k_, None] - X[k_]); Y += .35 * (tr.near(Y)[0] - Y); Y[c_, 1] = 0; Y[:, 1] = np.maximum(Y[:, 1], 0); X[k_] = Y
    # 目の輪は、縁と外周を結ぶ線の上に並べる（ならすだけだと、とがった目頭で内と外の列が入れ替わる）
    oe = np.array([at(*k) for k in eo]); re = np.array([at("e", ring, k) for k in range(L["n"])])
    for it in range(4):   # 外周のうち、縁に近づきすぎた点を外へ戻す
        v = X[oe] - X[re]; v[:, 0] = 0; l_ = np.linalg.norm(v, axis=1); want = np.maximum(l_, .0055); X[oe] += v / np.maximum(l_, 1e-9)[:, None] * (want - l_)[:, None] * .5; X[oe, 1] = np.maximum(X[oe, 1], .004); X[oe] = tr.near(X[oe])[0]
    for r in range(1, ring): i_ = np.array([at("e", r, k) for k in range(L["n"])]); X[i_] = tr.near(X[re] + (X[oe] - X[re]) * (1 - r / ring) ** 1.1)[0]
    for i in range(R[1], R[2] + 1):   # 目のあいだの鼻筋の列も、まん中と目の輪の間へ等分に並べる
        p0, p1 = X[at("g", i, 0)], X[at("g", i, a)]; X[[at("g", i, j) for j in range(1, a)]] = tr.near(p0 + (p1 - p0) * (np.arange(1, a) / a)[:, None])[0]
    # 半分を写して1つにする
    end = [at("r", j) for j in range(L["half"] + 1)] if L["k3"] else [at("g", R[6], j) for j in range(W + 1)]
    on = np.abs(X[:, 1]) < 1e-6; on |= np.array([(k[0] == "g" and k[2] in (0, W)) or (k[0] == "t" and k[2] == 0) or (k[0] == "m" and k[2] in (0, m - 1)) or k in (("r", 0), ("r", L["half"])) for k in idx]); X[on, 1] = 0; mp = np.arange(n); new = np.flatnonzero(~on); mp[new] = n + np.arange(len(new)); VV = np.vstack([X, X[new] * [1, -1, 1]]); FF = np.vstack([F, mp[F][:, [0, 3, 2, 1]]])   # 右は左の鏡。三角に割る線（0-2）も鏡になる並び
    mir = np.r_[mp, new]; nq = np.cross(VV[FF[:, 2]] - VV[FF[:, 0]], VV[FF[:, 3]] - VV[FF[:, 1]]); out = (nq * (VV[FF].mean(1) - axis)).sum(1)
    if np.median(out) < 0: FF = FF[:, [0, 3, 2, 1]]
    el = np.array([at("e", ring, k) for k in range(L["n"])]); ml_ = np.array([at("m", ring, k) for k in range(m)]); return Quad(VV, FF, np.r_[P, P], mir, dict(L=el, R=mp[el]), np.r_[ml_, mp[ml_[::-1]][1:-1]], np.r_[end, mp[end[::-1]][1:-1]])


def quality(q, V=None, T=None):
    """四角の割合・ゆがみ・裏返り・元の面までの距離"""
    P = q.V[q.F]; e = np.roll(P, -1, 1) - P; u = unit(e); a = np.degrees(np.arccos(np.clip(-(u * np.roll(u, 1, 1)).sum(-1), -1, 1))); n = np.cross(P[:, 2] - P[:, 0], P[:, 3] - P[:, 1]); c = np.stack([np.cross(e[:, i], -e[:, i - 1]) for i in range(4)], 1); concave = ((c * n[:, None]).sum(-1) < 0).any(1); l = np.linalg.norm(e, axis=-1); r = dict(面=len(q.F), 点=len(q.V), 四角の割合=1.0, 角度_中央から外れ度=round(float(np.abs(a - 90).mean()), 1), 角度_最小=round(float(a.min()), 1), 角度_最大=round(float(a.max()), 1), へこんだ面=int(concave.sum()), 辺の比_95=round(float(np.percentile(l.max(1) / l.min(1), 95)), 2))
    if V is not None: t = Tree(V, T); X = P.mean(1); d = np.linalg.norm(t.near(X)[0] - X, axis=1) * 1000; r["面までの距離mm_中央"], r["面までの距離mm_95"] = round(float(np.median(d)), 3), round(float(np.percentile(d, 95)), 3)
    return r


def part(q, name="四角の頭", src=None, skip=(), wire=False):
    """描画用の部品。src（元の部品）を渡すと、表情・重みを写す"""
    from ..core.geom import Material, Part, lin
    F = q.F; T = np.stack([F[:, [0, 1, 2]], F[:, [0, 2, 3]]], 1).reshape(-1, 3); p = Part(name, q.V.copy(), T, [Material(f"{name}{i}", tuple(lin(c)), "skin", ink=0.) for i, c in enumerate(COLORS)], np.repeat(q.patch, 2))
    if src is not None:
        names = [m.name for m in src.mats]; keep = ~np.isin(src.mat, [names.index(s) for s in skip if s in names]); S = src.T[keep]; X = q.V.copy(); rim = np.zeros(len(X), bool); rim[q.mouth] = True; E = np.concatenate([F[:, [i, (i + d) % 4]] for i in range(4) for d in (1, 3)]); E = E[rim[E[:, 0]] & ~rim[E[:, 1]]]; X[E[:, 0]] += .4 * (q.V[E[:, 1]] - X[E[:, 0]])   # 閉じた口で上下を取り違えないよう、唇の縁は1つ外の点の側で面を選ぶ
        _, t = Tree(src.V, S).near(X); tri = S[t]; A, B, C = (src.V[tri[:, i]] for i in range(3)); n = np.cross(B - A, C - A); d = np.maximum((n * n).sum(1), 1e-18); w = np.stack([(np.cross(C - B, q.V - B) * n).sum(1) / d, (np.cross(A - C, q.V - C) * n).sum(1) / d], 1); w = np.clip(np.c_[w, 1 - w.sum(1)], 0, 1); w /= w.sum(1, keepdims=True); g = lambda f: (f[tri] * w[..., None]).sum(1) if f.ndim == 2 else (f[tri] * w).sum(1); p.keys = {k: g(v) for k, v in src.keys.items()}; p.W = {k: g(v) for k, v in src.W.items()}
    return p


def wires(q, V=None, w=.00022, off=.0002, name="網目"):
    """四角の辺を、面のすぐ外の細い帯にした部品（網目の図用）"""
    from ..core.geom import Material, Part, normals
    V = q.V if V is None else V; F = q.F; T = np.stack([F[:, [0, 1, 2]], F[:, [0, 2, 3]]], 1).reshape(-1, 3); N = normals(V, T); E = np.unique(np.sort(np.concatenate([F[:, [i, (i + 1) % 4]] for i in range(4)]), 1), axis=0); a, b = V[E[:, 0]], V[E[:, 1]]; n = unit(N[E[:, 0]] + N[E[:, 1]]); s = unit(np.cross(b - a, n)) * w; o = n * off; X = np.stack([a - s + o, a + s + o, b + s + o, b - s + o], 1).reshape(-1, 3); k = np.arange(len(E))[:, None] * 4; T = np.concatenate([k + [0, 1, 2], k + [0, 2, 3]]); return Part(name, X, T, [Material(name, (.05, .04, .07), "flat", ink=0., shadow=False)])
