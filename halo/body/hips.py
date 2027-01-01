# Copyright (c) 2026 Lida
"""股・脚の付け根・お尻を測る。形も設定も変えない。図と値の案は halo/hips.py（python -m halo hips <作品>）、試験は tests/hips_check.py、考え方は docs/参考/トポロジー/README.md

立ち姿だけでなく、脚を左右へ開く（人の開き方。quality/pose.py の apart）・片脚を前へ上げる姿も見る。股とお尻の崩れは、立ち姿では見えない物が多い。
長さは、太ももの骨が 38cm の体に直して比べる（体の大きさが違っても同じ基準で見るため）。LIMIT は、直す前のリダ・見た目の承認を取ったリダ・標準の体3つの前後が分かれる所に置いた目安【仮】"""
import copy

import numpy as np
from scipy.spatial import cKDTree

from ..core.geom import Tree, normals, unit, weld
from . import groin

ss = groin.ss
UP = 45, 67, 75, 85, 100, 110       # 片脚を前へ上げて見る角度
OPEN = 20, 35                       # 左右へ開いて見る角度
DEEP = 90, 110, 130                 # 股を深く曲げて見る角度（ひざを胸へ上げる・前後の開脚の、前の脚）
WIDE = 70, 88                       # 左右の開脚（片脚の角度。88 で、ほぼ180度）
SKEW = {"しゃがむ90度": (90, .15), "しゃがむ125度": (125, .15), "あぐら100度": (100, .5)}      # 曲げながら外へ開く姿（角度, 横の割合）。真ん前と真横だけでは、間の向きの崩れに気づけない
ASIDE = {"横へ66度": (66, 1.), "横へ蹴る70度": (70, .89)}      # 腰の外側の溝を見る姿（角度, 横の割合）。88度まで開けば、深い折れ目があって当たり前なので見ない
VALLEY = .001                       # まん中より これだけ奥なら、谷とみなす m
# 名前: (これより大きいと崩れ, 単位, outline.json の直す項目, 何を見ているか)
LIMIT = {
    "付け根の線の下の端": (14., "mm", "crease", "お腹と ももの間の谷が、股の底から何mmの高さまで下りて来るか。高いと、Vの線が途中で消える"),
    "お尻の輪": (34., "mm", "rings", "お尻を囲む網目の輪の中心と、丸みの頂点の離れ"),
    "内ももの垂れ": (9., "mm", "straddle", "脚を35度開いたとき、股とひざを結ぶ線から内ももがふくらむ量"),
    "腰の縁の段": (4., "mm", "steady", "片脚を上げたとき、腰の後ろが左右で上下にずれる量"),
    "お尻の陰影": (12., "点", "steady", "片脚を上げたとき、描く陰影の向きが面と15度より大きくずれる点の数"),
    "ももの細り": (7.5, "%", "hip", "片脚を深く上げたとき、付け根の下 9〜13cm の太さ（周り）が、立ち姿から減る割合。大きいと、ももの上側がへこんで見える"),
    "お尻の角": (55., "度", "hip", "片脚を深く上げたとき、お尻の輪郭が 4cm の間に折れ曲がる角度。大きいと、丸みでなく角に見える"),
    "しゃがんだお尻の角": (55., "度", "hip", "両ひざを開いて深くしゃがんだとき、お尻の外形が 4cm の間に折れ曲がる角度。大きいと、お尻の横が羽のようにとがって見える"),
    "腰の外側の溝": (120., "mm", "hip", "脚を横へ上げたとき、腰の外側で皮膚や下ばきが内へ鋭く（35度より深く）折れる所の長さ。長いと、つままれたような溝に見える"),
    "開脚の内もも": (27., "mm", "hip", "左右へ70〜88度開いたとき、股とひざを結ぶ線から内ももがふくらむ量"),
    "左右の差": (1.5, "mm", None, "鏡に写したときの、股とお尻の面のずれ（立ち姿と開いた姿の大きい方）"),
}


class Hip:
    """人物 b の股まわり。服で隠して外した肌の面も戻して測る"""
    def __init__(s, b):
        s.b, r = b, b.rig; a, k = (np.asarray(r.H[r.i[n]], float) for n in ("UpperLeg.L", "LowerLeg.L")); s.s = float(np.linalg.norm(a - k)) / .38; s.at = np.array([a[0], 0., a[2]]); s.side = abs(float(a[1])) / s.s
        p = s.p = copy.copy(b.face); T = getattr(b, "skin_T", None); p.T = np.asarray(p.T if T is None else T); s.V, s.T = np.asarray(p.V, float), p.T; s.g = p.weld if p.weld is not None else weld(p.V, 1e-6); s.R = (s.V - s.at) / s.s
        s.leg = sum((np.asarray(w, float) for n, w in p.W.items() if n in ("Pelvis", "Spine") or n.startswith(("UpperLeg", "LowerLeg"))), np.zeros(len(s.V))) > .5; s.near = s.leg & (s.R[:, 2] > -.40) & (s.R[:, 2] < .13); s.F = s.T[s.near[s.T].any(1)]; s.tree = Tree(s.V, s.F); s.cr = groin.crotch(p); s.pose = {}; s.rough = []

    def bend(s, name, local):
        """姿勢 → (骨の回転, 位置, 効く補正)"""
        if name not in s.pose:
            from ..bends.skin import keys_at
            from ..quality.pose import world
            D, P = s.b.rig.fk(world(s.b.rig, local), np.zeros((1, 3))); s.pose[name] = D, P, {k: v for k, v in keys_at(s.b, D).items() if abs(v) > 1e-4}
        return s.pose[name]

    def moved(s, name, local, part=None):
        from .. import joints
        return joints.shape(s.b, part or s.p, s.bend(name, local))[0]

    def up(s, d, side="L"):
        from ..quality.pose import raised
        return f"上げ{side}{d}", raised(d, side)

    def open(s, d):
        from ..quality.pose import apart
        return f"開き{d}", apart(d)


def front(tree, y, z, far=.6):
    """正面から当てた光線が、最初に当たる面の前後の位置（当たらなければ nan）"""
    y, z = np.broadcast_arrays(np.asarray(y, float), np.asarray(z, float)); d = np.array(tree.ray(np.c_[np.full(y.size, far), y.ravel(), z.ravel()], np.tile([-1., 0, 0], (y.size, 1)), 2 * far)[0], float); return np.where(np.isfinite(d) & (d < 2 * far), far - d, np.nan).reshape(y.shape)


def valley(h):
    """正面から見た高さごとの断面で、お腹（まん中）と ももの間に谷がある範囲の、いちばん下の高さ mm（股の底から、左右の高い方）。4.5cm の高さまでに谷が無ければ 45"""
    z = np.arange(.002, .0451, .001) * h.s; y = np.arange(0, .0561, .002) * h.s; out = []
    for sd in (1, -1):
        x = front(h.tree, sd * y[None], h.cr + z[:, None]); far = np.where(np.isfinite(x), x, -9.); deep = far[:, 0] - far[:, 1:].min(1); on = np.isfinite(x[:, 0]) & (deep > VALLEY * h.s); off = np.flatnonzero(~on); k = 0 if not len(off) else off[-1] + 1; out.append(45. if k >= len(z) else z[k] / h.s * 1000)
    return max(out)


def seat(h):
    """お尻の輪の中心と、丸みの頂点の離れ mm → {左右: (離れ, 中心, 頂点)}。輪の読めない網目では None"""
    from . import seat_rings
    q = seat_rings.where(h.b, h.p); return None if q is None else {n: (round(float(np.linalg.norm((a - c)[1:])) / h.s * 1000, 1), a, c) for n, (a, c) in zip("左右", q)}


def thigh(h, d=OPEN[-1]):
    """脚を d 度開いた姿で、内ももが、股の底とひざの内側を結ぶ線から下へふくらむ量 mm（左右の大きい方）"""
    V = h.moved(*h.open(d)); out = []
    for sd in (1, -1):
        R = h.R * [1, sd, 1]; Y = V[:, 1:] * [sd, 1] / h.s; cr = (h.cr - h.at[2]) / h.s; m = h.near & (R[:, 1] > -.003); c = m & (np.abs(R[:, 1]) < .004) & (np.abs(R[:, 2] - cr) < .006) & (R[:, 0] > -.03); k = h.leg & (np.abs(R[:, 2] + .372) < .012) & (R[:, 1] > 0)
        if not c.any() or not k.any(): return None
        a = Y[c].mean(0); e = Y[k][R[k][:, 1].argmin()]; u = e - a; l = np.linalg.norm(u); u /= l; n = np.array([u[1], -u[0]]); n = -n if n[1] > 0 else n; q = Y[m] - a; t = q @ u / l; w = q @ n; z = (t > .06) & (t < .55); out.append(float(w[z].max()) * 1000)
    return max(out)


def _ring(V, T, o, ax, t):
    """軸 ax に直角な、o から t の所の輪切り → 切り口の点"""
    d = (V - o) @ ax - t; e = d[T]; k = (e.min(1) < 0) & (e.max(1) > 0); q, e, P = V[T[k]], e[k], []
    for i, j in ((0, 1), (1, 2), (2, 0)): m = e[:, i] * e[:, j] < 0; P.append(q[m, i] + (q[m, j] - q[m, i]) * (e[m, i] / (e[m, i] - e[m, j]))[:, None])
    return np.concatenate(P)


def _girth(h, at, V):
    from scipy.spatial import ConvexHull
    r = h.b.rig; o, k = (at[1][r.i[n], 0] for n in ("UpperLeg.L", "LowerLeg.L")); ax = unit(k - o); own = h.near & (h.R[:, 1] > .002); T = h.T[own[h.T].all(1)]; u = unit(np.cross(ax, [0, 1., 0])); v = np.cross(ax, u); out = []
    for t in (.09, .11, .13): q = _ring(V, T, o, ax, t * h.s) - o; q = np.c_[q @ u, q @ v]; q = q[np.linalg.norm(q, axis=1) < .13 * h.s]; out.append(ConvexHull(q).area if len(q) > 5 else np.nan)
    return np.array(out)


def thin(h):
    """片脚を深く上げたときの、ももの太さの減り % → {角度: 割合}。お腹と触れて輪切りが読めない高さは飛ばす"""
    first = _girth(h, h.bend("立ち", {}), h.V); out = {}
    for d in DEEP:
        a = h.up(d); g = _girth(h, h.bend(*a), h.moved(*a)); m = np.isfinite(g) & (g < first * 1.08); out[d] = float((1 - g[m] / first[m]).max()) * 100 if m.any() else 0.
    return out


def corner(h, wide=.04):
    """片脚を深く上げたときの、お尻の輪郭（ももの骨を通る前後の断面）の折れ → {角度: 4cm の間に曲がる角度}"""
    from scipy.spatial import ConvexHull
    r = h.b.rig; out = {}
    for d in DEEP:
        a = h.up(d); D, P, _ = h.bend(*a); V = h.moved(*a); o, k = (P[r.i[n], 0] for n in ("UpperLeg.L", "LowerLeg.L")); T = h.T[h.near[h.T].all(1)]; q = (_ring(V, T, o, np.array([0, 1., 0]), 0.) - o)[:, [0, 2]] / h.s; q = q[np.linalg.norm(q, axis=1) < .24]; c = q[ConvexHull(q).vertices]; e = np.roll(c, -1, 0) - c; L = np.linalg.norm(e, axis=1); t = np.arctan2(e[:, 1], e[:, 0]); turn = np.degrees((t - np.roll(t, 1) + np.pi) % (2 * np.pi) - np.pi); s = np.r_[0, np.cumsum(L)[:-1]]; away = unit(np.array([0, 1.]) + unit(((k - o)[[0, 2]])[None])[0]); m = (c @ away < -.02) & (np.linalg.norm(c, axis=1) < .17); full = L.sum(); best = 0.
        for i in np.flatnonzero(m): g = (s - s[i]) % full; best = max(best, float(turn[(g < wide) & m].sum()))
        out[d] = best
    return out


def waist(h, parts=()):
    """片脚を上げたとき、腰の後ろ（下ばきの縁の高さ）が左右で上下にずれる量 mm → {角度: 量}。parts は、一緒に見る肌に沿う布"""
    out = {}
    for d in UP:
        name, L = h.up(d); v = []
        for p in (h.p, *parts):
            R = (np.asarray(p.V, float) - h.at) / h.s; m = (R[:, 0] < -.055) & (R[:, 2] > .068) & (R[:, 2] < .092) & (np.abs(R[:, 1]) > .02) & (np.abs(R[:, 1]) < .06)
            if m.sum() < 8 or not (R[m][:, 1] > 0).any() or not (R[m][:, 1] < 0).any(): continue
            z = (h.moved(name, L, p) - p.V)[m][:, 2]; v.append(abs(float(z[R[m][:, 1] > 0].mean() - z[R[m][:, 1] < 0].mean())) / h.s * 1000)
        out[d] = max(v, default=0.)
    return out


def _low(h, p):
    """部品 p の、左のお尻の点。肌は、服に隠れて面を外した所を除く"""
    R = (np.asarray(p.V, float) - h.at) / h.s; m = (R[:, 0] < -.01) & (R[:, 2] > -.10) & (R[:, 2] < .07) & (R[:, 1] > .015)
    if p is h.p: on = np.zeros(len(m), bool); on[np.unique(h.b.face.T)] = True; m &= on
    return m


def drawn(p, w, A, X):
    """曲げた部品 p の、描く陰影の向き（core/render.py の Shape と同じ決まり。Nk と、途中の角度の直し "甲*乙" も入れる）。w 効く補正、A 点ごとの骨の回転の混ぜ、X 骨で曲げる前の点"""
    from .. import joints
    from ..core.geom import follow_normals
    g, T = joints.seams(p), np.asarray(p.T); n0, n1 = normals(p.V, T, g), normals(X, T, g); N = n1
    if p.N is not None: N0 = unit(np.asarray(p.N, float)); k = 1. if p.Nk is None else np.asarray(p.Nk, float)[:, None]; N = unit(N0 + (follow_normals(N0, n0, n1) - N0) * k)
    keys = p.nkeys or {}; w = {k: v for k, v in w.items() if k in p.keys}; M = N.copy()
    for k, (i, d) in keys.items():
        if "*" in k:
            a, z = k.split("*"); v = 4 * w.get(a, 0.)
            if z: v *= w.get(z, 0.)
            else: v *= 0. if any(m.startswith(k) and w.get(m.split("*")[1], 0.) > 0 for m in keys if not m.endswith("*")) else max(0., 1 - w.get(a, 0.))
        else: v = w.get(k, 0.)
        if v > 1e-4: M[i] += np.asarray(d) * v
    return unit(np.einsum("nij,nj->ni", A, M))


def jagged(h, parts=()):
    """片脚を上げたとき、お尻で、描く陰影の向きが曲がった面の向きから 15 度より外れる点の数 → {角度: 数}"""
    from .. import joints
    out = {}; on = [p for p in parts if (_low(h, p)).any()] or [h.p]      # 布で隠れた肌は見えないので、布があれば布だけを見る
    for d in UP:
        name, L = h.up(d); at = h.bend(name, L); n, more = 0, []
        for p in on:
            if not getattr(p, "nkeys", None): continue
            V, A, X = joints.shape(h.b, p, at); e = np.degrees(np.arccos(np.clip((drawn(p, at[2], A, X) * normals(V, np.asarray(p.T), joints.seams(p))).sum(1), -1, 1))); k = np.flatnonzero(_low(h, p) & (e > 15)); n += len(k); more = [*(more if n > len(k) else ()), (p, k[e[k].argsort()[::-1]])]
        out[d] = n
        if n > max((v for x, v in out.items() if x != d), default=0): h.rough = more      # いちばん乱れた角度の、乱れた点（印を付けるため）
    return out


def mirror(h):
    """鏡に写した点と、面の離れ mm（99%）→ {姿勢: 量}"""
    out = {}; m = h.near & (h.R[:, 2] > -.20) & (h.R[:, 1] > .004); i = np.flatnonzero(m)[::3]
    for name, V in (("立ち姿", h.V), *((f"開く{d}度", h.moved(*h.open(d))) for d in OPEN)): out[name] = float(np.percentile(np.linalg.norm(Tree(V, h.F).near(V[i] * [1, -1, 1])[0] - V[i] * [1, -1, 1], axis=1), 99)) / h.s * 1000
    return out


def flare(h, wide=.04, ways=(0, 30, 60, 90, 120, 150)):
    """曲げながら外へ開いた姿の、お尻の外形を6方向から見た折れ → {姿: 4cm の間に曲がる角度}。見るのは、お尻の丸みの所（立ち姿で、股の関節より後ろ・股の底の少し下から腰の下まで）だけ"""
    from scipy.spatial import ConvexHull
    from ..quality.pose import crouch
    use = np.unique(h.T[h.near[h.T].all(1)]); R = h.R[use]; cr = (h.cr - h.at[2]) / h.s; seat = (R[:, 0] < -.005) & (R[:, 2] > cr - .02) & (R[:, 2] < .07); out = {}
    for n, (t, k) in SKEW.items():
        V = h.moved(n, crouch(t, k))[use]; best = 0.
        for a in np.radians(ways):
            q = np.c_[V @ np.array([-np.sin(a), np.cos(a), 0.]), V[:, 2]] / h.s; i = ConvexHull(q).vertices; c = q[i]; e = np.roll(c, -1, 0) - c; L = np.linalg.norm(e, axis=1); w = np.arctan2(e[:, 1], e[:, 0]); turn = np.degrees((w - np.roll(w, 1) + np.pi) % (2 * np.pi) - np.pi); s = np.r_[0, np.cumsum(L)[:-1]]; m = seat[i]
            for j in np.flatnonzero(m): g = (s - s[j]) % L.sum(); best = max(best, float(turn[(g < wide) & m].sum()))
        out[n] = best
    return out


def pinch(h, cloth=()):
    """脚を横へ上げた姿の、腰の外側の溝 → {姿: 内へ 35度より深く折れる辺の長さ mm（左右の合計。肌と、肌に沿う布の長い方）}"""
    from ..quality.pose import apart, crouch
    mid = -h.at[1] / h.s if abs(h.at[1]) > 1e-9 else 0.; out = {n: 0. for n in ASIDE}
    for p in (h.p, *cloth):
        T = h.T if p is h.p else np.asarray(p.T); g = np.asarray(p.weld if p.weld is not None else weld(p.V, 1e-6)); R = (np.asarray(p.V, float) - h.at) / h.s; T = T[(np.abs(R[T][:, :, 2]) < .16).all(1)]; G = g[T]; ok = (G[:, 0] != G[:, 1]) & (G[:, 1] != G[:, 2]) & (G[:, 2] != G[:, 0]); T, G = T[ok], G[ok]; n = len(T)
        if not n: continue
        k = np.sort(np.concatenate([G[:, [0, 1]], G[:, [1, 2]], G[:, [2, 0]]]), 1); f = np.tile(np.arange(n), 3); op = np.concatenate([T[:, 2], T[:, 0], T[:, 1]]); ends = np.concatenate([T[:, [0, 1]], T[:, [1, 2]], T[:, [2, 0]]]); o = np.lexsort((k[:, 1], k[:, 0])); k, f, op, ends = k[o], f[o], op[o], ends[o]; i = np.flatnonzero((k[1:] == k[:-1]).all(1)); a, b, q, e = f[i], f[i + 1], op[i + 1], ends[i]; m = R[T[a]].mean(1); side = (np.abs(m[:, 1] + mid) > .11) & (m[:, 2] > -.10) & (m[:, 2] < .13); a, b, q, e = a[side], b[side], q[side], e[side]
        def fold(V): N = unit(np.cross(V[T[:, 1]] - V[T[:, 0]], V[T[:, 2]] - V[T[:, 0]])); d = np.degrees(np.arccos(np.clip((N[a] * N[b]).sum(1), -1, 1))); return np.where(((V[q] - V[T[a, 0]]) * N[a]).sum(1) > 0, d, -d)
        rest = fold(np.asarray(p.V, float))
        for nm, (t, s) in ASIDE.items(): V = h.moved(nm, apart(t) if s == 1. else crouch(t, s), p); x = fold(V); hit = (x > 35) & (x > rest + 20); out[nm] = max(out[nm], float(np.linalg.norm(V[e[hit, 0]] - V[e[hit, 1]], axis=1).sum() / h.s * 1000))
    return out


def tight(b):
    """肌に沿って、股の動きの補正まで受け取っている布（下ばき・タイツなど）。スカートのように肌から離れる布は入れない"""
    skin = cKDTree(np.asarray(b.face.V, float)); return [p for n, p in b.parts.items() if p is not b.face and n not in getattr(b, "helpers", ()) and any(k.startswith("Pose.hip") for k in p.keys) and np.quantile(skin.query(np.asarray(p.V, float))[0], .95) < .015]


def measure(b, cloth=True, key=None, h=None):
    """→ {項目: dict(値, 良い, 詳しく)}。key を書くと、その直し（crease など）に関わる項目だけ。読めない項目の値は None。股の面を肌に持たない素体（服と一体の物）では、全部 None"""
    h = h or Hip(b); on = tight(b) if cloth else []; out = {}
    if h.cr is None: return {k: dict(値=None, 良い=True, 詳しく="股の面が、肌の部品にありません") for k in LIMIT}
    peak = lambda d, n=1: (max(d.values()), {f"{k}度" if isinstance(k, int) else k: round(v, n) for k, v in d.items()})
    def seats(): q = seat(h); return (None, "お尻を囲む輪が読めない網目です") if q is None else (max(v[0] for v in q.values()), {n: dict(離れ=v[0], 中心cm=[round(float(x) * 100, 1) for x in v[1][1:]], 頂点cm=[round(float(x) * 100, 1) for x in v[2][1:]]) for n, v in q.items()})
    look = {"付け根の線の下の端": lambda: (valley(h), None), "お尻の輪": seats, "内ももの垂れ": lambda: (thigh(h), None), "腰の縁の段": lambda: peak(waist(h, on)), "お尻の陰影": lambda: peak(jagged(h, on), 0), "ももの細り": lambda: peak(thin(h)), "お尻の角": lambda: peak(corner(h), 0), "しゃがんだお尻の角": lambda: peak(flare(h), 0), "腰の外側の溝": lambda: peak(pinch(h, on), 0), "開脚の内もも": lambda: peak({d: thigh(h, d) for d in WIDE}), "左右の差": lambda: peak(mirror(h), 2)}
    for k, (hi, _, by, _) in LIMIT.items():
        if key is None or by == key: v, more = look[k](); out[k] = dict(値=None if v is None else round(float(v), 1), 良い=bool(v is None or v <= hi), 詳しく=more)
    return out


INNER, BACK, ROOM = 30., 120., (6, 16)      # 内ももの面の折れ・折り返しとみなす、隣の面との角度（度）と、直しで増えてよい数【仮】。片脚を上げれば、付け根は深く折れて当たり前なので、折り返しは多めに許す


def folds(b):
    """股とお尻の面の乱れ → {名前: 数}。直したことで、別の所が折れていないかを見る。内ももは、開いた姿でなめらかなはずなので 30 度から、ほかは折り返した所（120 度から）だけを数える（付け根は、曲げれば深く折れて当たり前）"""
    h = Hip(b); T = h.g[h.F]; T = T[(T[:, 0] != T[:, 1]) & (T[:, 1] != T[:, 2]) & (T[:, 2] != T[:, 0])]; E = np.sort(np.concatenate([T[:, [0, 1]], T[:, [1, 2]], T[:, [2, 0]]]), 1); f = np.tile(np.arange(len(T)), 3); o = np.lexsort((E[:, 1], E[:, 0])); E, f = E[o], f[o]; j = np.flatnonzero((E[1:] == E[:-1]).all(1)); W = np.zeros((h.g.max() + 1, 3)); W[h.g] = h.R; z = W[T].mean(1)[:, 2]; low = ((z < -.09) & (z > -.36))[f[np.r_[j]]] & ((z < -.09) & (z > -.36))[f[j + 1]]; out = {}
    for n, V in (("立ち姿", h.V), *((n, h.moved(n, L)) for n, L in (h.open(35), h.open(45), h.up(85)))):
        R = np.zeros_like(W); R[h.g] = V; m = np.cross(R[T[:, 1]] - R[T[:, 0]], R[T[:, 2]] - R[T[:, 0]]); m /= np.maximum(np.linalg.norm(m, axis=1, keepdims=True), 1e-15); c = (m[f[j]] * m[f[j + 1]]).sum(1); out[f"{n} 折り返し"] = int((c < np.cos(np.radians(BACK))).sum())
        if n.startswith("開き"): out[f"{n} 内もも"] = int((low & (c < np.cos(np.radians(INNER)))).sum())
    return out
