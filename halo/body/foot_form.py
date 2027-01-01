# Copyright (c) 2026 Lida
"""足先の形。甲・足の裏・幅・足首の線を表で動かし、指・くるぶし・爪を整える。かかとを上げる前の素足へ当てるので、靴はこの足に合わせて作られる。
作品の outline.json の foot に書く。値は `python -m halo bodyfit <作品> --only 足 --write` が、裸足の写った回転動画から作る。手で直してもよい。

  {"foot": {"line": {"at": [-12.5, …, 0, …, 21], "top": […], "sole_in": […], "sole_out": […], "in": […], "out": […]},
            "length": -34, "toes": 1, "bones": 1, "nails": true}}
    line    靴下のように、つま先 → 土踏まず → かかと → アキレス腱 → すね、と通した位置 at ごとの、外へ出す量 mm（負で引っ込める）
            at は、足首の前の折れ目の先に置いた中心から測る。負＝中心より前（cm）。0〜14＝中心のまわりを、真下（0）からかかと（約5）、腱（10）、すねの下（14）まで回る。14 より上は、すねに沿って 1cm が 1（22 まで）
            top は甲〜足首の前。sole_in・sole_out は足の裏の内側・外側（土踏まず）〜かかと〜腱。in・out は内・外の幅。すね（最後の点）は 0
    length  中心より前の長さを変える量 mm（つま先で効く）
    toes    指の形を整える強さ 0〜1（太さをそろえて寄り添わせ、付け根のくびれを取る）
    bones   くるぶし（内は前寄りで高く、外は後ろ寄りで低い）・アキレス腱・かかとの底の丸みの強さ 0〜1
    nails   足の爪。true・false、または {"color": "#rrggbb", …}（halo/body/toe_nail.py）
    shape   足首から先を、骨と肉のかたまりの立体から作り直す（halo/body/foot_shape.py）。true、または {"wide": 幅の倍率, "long": 長さの倍率}。
            足首・つま先の関節の位置、脚の長さ、足首より上の形は変わらない。line・toes・bones は、足首より上とのつながりにだけ残る。曲げた形の補正は、かかとの段で foot_bend.settle が作る
断面ごとの端だけを動かし、間は割合で付いて来るので、足首でも面が重ならない。つま先の関節も一緒に動く（足首の関節は動かさない）。試験は tests/foot_check.py"""
import numpy as np
from scipy.ndimage import gaussian_filter1d

LINE = ("top", "sole_in", "sole_out", "in", "out")
MOST = 60.                    # 1か所で動かせる量 mm
ROUND, SHIN = 14., 22.        # 中心のまわりの四半周を何 cm と数えるか。表に書ける、すねの上の端


def ramp(x, a, b): t = np.clip((np.asarray(x, float) - a) / (b - a), 0, 1); return t * t * (3 - 2 * t)


def validate(q):
    if not isinstance(q, dict) or not q or set(q) - {"line", "length", "toes", "bones", "nails", "shape"}: raise ValueError("outline の foot に書けるのは line・length・toes・bones・nails・shape です")
    if "line" in q:
        k = q["line"]
        if not isinstance(k, dict) or set(k) - {"at", *LINE} or "at" not in k or not set(k) & set(LINE): raise ValueError(f"foot の line には、at と {'・'.join(LINE)} のどれかを書いてください")
        a = np.asarray(k["at"], float)
        if a.ndim != 1 or len(a) < 4 or not np.isfinite(a).all() or (np.diff(a) <= 0).any(): raise ValueError("foot の line.at は、小さい順に4つ以上の数です")
        if not 9 <= a[-1] <= SHIN: raise ValueError(f"foot の line.at の最後（すね）は 9〜{SHIN:.0f} です（今 {a[-1]:g}）")
        for n in set(k) & set(LINE):
            v = np.asarray(k[n], float)
            if v.shape != a.shape or not np.isfinite(v).all() or np.abs(v).max() > MOST: raise ValueError(f"foot の line.{n} は、at と同じ数の {-MOST:.0f}〜{MOST:.0f} mm です")
            if abs(v[-1]) > 1e-9: raise ValueError(f"foot の line.{n} は、最後（すね）を 0 にしてください（すねとの間に段が付きます）")
    for k, lo, hi in (("length", -MOST, MOST), ("toes", 0, 1), ("bones", 0, 1)):
        v = q.get(k, 0)
        if isinstance(v, bool) or not isinstance(v, (int, float)) or not lo <= v <= hi: raise ValueError(f"foot の {k} は {lo:g}〜{hi:g} です（今 {v}）")
    if "shape" in q:
        from .foot_shape import validate as shape
        shape(q["shape"])
    if "nails" in q:
        from .toe_nail import validate as nails
        nails(q["nails"])
    return q


def hats(x, k, blur=.5, n=5):
    """表の点ごとの、なめらかな配り方（合計は 1）"""
    k = np.asarray(k, float); d = np.median(np.diff(k)) * blur; h = n // 2; w = [h + 1 - abs(j) for j in range(-h, h + 1)]; I = np.eye(len(k)); return sum(np.stack([np.interp(x + d * j / h, k, r) for r in I], 1) * a for j, a in zip(range(-h, h + 1), w)) / sum(w)


class Foot:
    """片足の測り。P は足とすねの点 cm（右足は左へ写して渡す）、E は辺、joint は足首の関節 cm"""
    def __init__(s, P, E, joint):
        s.u = (joint[2] - P[:, 2].min()) / 6.4; s.o = np.array([joint[0] + 6.5 * s.u, joint[1], P[:, 2].min() + 14 * s.u]); V = np.concatenate([P[E[:, 0]] * (1 - t) + P[E[:, 1]] * t for t in np.arange(0, 1, .125)]); a, d, y = s.sock(V); s.tip = float(V[:, 0].max()) - s.o[0]
        s.g = np.linspace(a.min() + .3 * s.u, SHIN + 1, 72); half = .6
        def ends(v): r = np.array([[f(v[np.abs(a - g) < half]) if (np.abs(a - g) < half).any() else np.nan for f in (np.min, np.max)] for g in s.g]); return [gaussian_filter1d(np.interp(s.g, s.g[np.isfinite(k)], k[np.isfinite(k)]), 1.5, mode="nearest") for k in r.T]
        s.box = [*ends(d), *ends(y)]

    def sock(s, P):
        """点 → 靴下に沿った位置 at、中心からの深さ、左右の位置"""
        x, z = P[:, 0] - s.o[0], s.o[2] - P[:, 2]; r = np.hypot(np.minimum(x, 0), np.maximum(z, 0)); a = np.arctan2(np.maximum(-x, 0), np.maximum(z, 1e-9)) / (np.pi / 2) * ROUND; front, up = x >= 0, z <= 0; return np.where(up, ROUND - z / s.u, np.where(front, -x / s.u, a)), np.where(up, -x, np.where(front, z, r)), P[:, 1]

    def basis(s, P, at):
        """点 P（cm）を動かす、1次の基底 (点, 3, 項目)。項目は 長さ、LINE の5本の順。どれも 1 = 1cm"""
        a, d, y = s.sock(P); b = [np.interp(a, s.g, k) for k in s.box]; t, v = np.clip((d - b[0]) / (b[1] - b[0]), 0, 1), np.clip((y - b[2]) / (b[3] - b[2]), 0, 1); X = np.where(a[:, None] < at[-1], hats(np.minimum(a, at[-1]), at), 0); X[:, -1] = 0
        x, z = P[:, 0] - s.o[0], s.o[2] - P[:, 2]; r = np.maximum(np.hypot(np.minimum(x, 0), np.maximum(z, 0)), 1e-9); n = np.stack([np.where(z <= 0, -1., np.where(x >= 0, 0., x / r)), np.where(z <= 0, 0., np.where(x >= 0, -1., -z / r))], 1); B = [np.stack([np.maximum(x, 0) / s.tip, 0 * x, 0 * x], 1)]
        for w in (t - 1, t * (1 - v), t * v): B += [np.stack([n[:, 0] * w * X[:, i], 0 * x, n[:, 1] * w * X[:, i]], 1) for i in range(len(at))]
        for w in (v - 1, v): B += [np.stack([0 * x, w * X[:, i], 0 * x], 1) for i in range(len(at))]
        return np.stack(B, 2)


def amounts(q):
    """設定 → 表の位置と、基底に掛ける量 cm"""
    k = q.get("line", {}); a = np.asarray(k.get("at", [-12., -6., 0., ROUND]), float); return a, np.concatenate([[q.get("length", 0)], *(np.asarray(k.get(n, np.zeros(len(a))), float) for n in LINE)]) / 10


def _side(b, p, sd, high=.27):
    """その足の点の番号と、辺"""
    sg = 1 if sd == "L" else -1; w = sum((np.asarray(v, float) for n, v in p.W.items() if n.endswith("." + sd) and n.startswith(("LowerLeg", "Foot", "Toes", "KneeBend"))), np.zeros(len(p.V))); r = b.rig; k = r.H[r.i[f"LowerLeg.{sd}"]][2]; i = (w > .5) & (p.V[:, 1] * sg > 0) & (p.V[:, 2] < min(high * k / .475, k * .7)); return i


def _edges(p, i):
    T = p.T[i[p.T].all(1)]; return np.unique(np.sort(np.concatenate([T[:, [0, 1]], T[:, [1, 2]], T[:, [2, 0]]]), 1), axis=0)


def push(b, q):
    """表の分だけ動かす。→ 動く前の点"""
    p = b.face; r = b.rig; old = p.V; V = p.V.astype(float); at, m = amounts(q)
    if not np.abs(m).any(): return old
    for sd, sg in (("L", 1.), ("R", -1.)):
        i = _side(b, p, sd); g = np.array([1, sg, 1.]); P = V * g * 100; f = Foot(P, _edges(p, i), r.H[r.i[f"Foot.{sd}"]] * g * 100); j = np.flatnonzero(i); V[j] += (f.basis(P[j], at) @ m) * g / 100
        J = [(r.H, r.i[f"Toes.{sd}"]), (r.T, r.i[f"Toes.{sd}"]), (r.T, r.i[f"Foot.{sd}"])]; C = np.array([t[k] for t, k in J]) * g * 100; M = f.basis(C, at) @ m; M[:, 2] = 0      # 足首の関節は動かさない（脚の長さと、かかとを上げる角度が変わる）。つま先の関節は、前後と左右だけ付いて行く
        for (t, k), c in zip(J, C + M): t[k] = c * g / 100
    p.V = V.astype(old.dtype); return old


# ── 指

SHARE = (.285, .192, .181, .172, .170)      # 親指〜小指の太さの配り方（足の幅に対する割合）
HEIGHT = (.88, .98, .98, .98, .98)          # 指の太さ（幅）に対する厚み


def _net(p, i):
    """縫い目をまとめた、足の点のつながり → (点ごとのまとめ番号, まとめの代表の点, 辺)"""
    g = p.weld if p.weld is not None else np.arange(len(p.V)); j = np.flatnonzero(i); u, first, back = np.unique(g[j], return_index=True, return_inverse=True); full = np.full(len(p.V), -1); full[j] = back; T = full[p.T[i[p.T].all(1)]]; E = np.unique(np.sort(np.concatenate([T[:, [0, 1]], T[:, [1, 2]], T[:, [2, 0]]]), 1), axis=0); return full, j[first], E[E[:, 0] != E[:, 1]]


def split(P, E, step=.08):
    """つま先から後ろへ切っていき、指ごとの点を分ける → [(点, 股の x)]（内側から）。5本に分かれなければ None"""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    top = P[:, 0].max(); found = []
    for x in np.arange(top - .3, top - .42 * np.ptp(P[P[:, 2] < P[:, 2].min() + 3][:, 0]), -step):
        m = P[:, 0] > x; e = E[m[E].all(1)]; _, l = connected_components(coo_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), shape=(len(P),) * 2), directed=False)
        for k in np.unique(l[m]):
            c = np.flatnonzero(m & (l == k)); own = [f for f in found if np.isin(f[0], c).any()]
            if len(c) < 10 or len(own) > 1: continue
            if own: own[0][0], own[0][1] = c, x
            else: found.append([c, x])
    return sorted(((c, x) for c, x in found if len(c) > 25), key=lambda f: P[f[0]][:, 1].mean()) if len(found) >= 5 else None


def _spread(n, E, known, value):
    """決まった点の動きを、残りの点へなめらかに広げる（曲がりがいちばん小さくなる広げ方）"""
    from scipy.sparse import coo_matrix, diags
    from scipy.sparse.linalg import splu
    A = coo_matrix((np.ones(len(E) * 2), (np.r_[E[:, 0], E[:, 1]], np.r_[E[:, 1], E[:, 0]])), shape=(n, n)).tocsr(); L = diags(np.ones(n)) - diags(1 / np.maximum(np.asarray(A.sum(1)).ravel(), 1)) @ A; M = (L.T @ L + 1e-9 * diags(np.ones(n))).tocsc(); f = np.flatnonzero(~known); k = np.flatnonzero(known); O = np.zeros((n, value.shape[1])); O[k] = value[k]
    if len(f): O[f] = splu(M[f][:, f].tocsc()).solve(-(M[f][:, k] @ value[k]))
    return O


def toes(b, grade=1.):
    """指の太さをそろえ、くびれを取り、隣と寄り添わせる"""
    p = b.face; V = p.V.astype(float); i = {sd: _side(b, p, sd) for sd in "LR"}
    for sd, sg in (("L", 1.), ("R", -1.), ("L", 1.), ("R", -1.)):      # 2回目で、広がりきらなかった付け根の重なりを詰める
        full, rep, E = _net(p, i[sd]); P = V[rep] * [1, sg, 1] * 100; F = split(P, E)
        if not F or len(F) != 5: continue
        D, known = np.zeros_like(P), np.zeros(len(P), bool); base = min(x for _, x in F); known |= P[:, 0] < base - 3.2; R = []
        for c, web in F:
            m = np.zeros(len(P), bool); m[c] = True; e = E[m[E].all(1)]; S = np.concatenate([P[e[:, 0]] * (1 - t) + P[e[:, 1]] * t for t in np.arange(0, 1, .2)]); x = np.linspace(web + .1, S[:, 0].max() - .05, 24); h = .12; lim = np.array([[np.r_[q.min(0)[1:], q.max(0)[1:]] if len(q := S[np.abs(S[:, 0] - v) < h]) else np.full(4, np.nan)] for v in x])[:, 0]; ok = np.isfinite(lim[:, 0]); lim = np.stack([np.interp(x, x[ok], k[ok]) for k in lim.T], 1); lim = gaussian_filter1d(lim, 1.2, axis=0, mode="nearest"); R.append((c, web, x, lim))
        lo, hi = min(r[3][:, 0].min() for r in R), max(r[3][:, 2].max() for r in R); gap = .02; room = hi - lo - 4 * gap; W = np.array(SHARE) / sum(SHARE) * room; at = lo + np.cumsum(np.r_[0, W[:-1] + gap]) + W / 2
        for (c, web, x, lim), w, y1, hk in zip(R, W, at, HEIGHT):
            half, mid, thick, zc = (lim[:, 2] - lim[:, 0]) / 2, (lim[:, 2] + lim[:, 0]) / 2, (lim[:, 3] - lim[:, 1]) / 2, (lim[:, 3] + lim[:, 1]) / 2; env = np.maximum.accumulate(half[::-1])[::-1]; want = np.minimum(env / np.interp(.4, np.linspace(0, 1, len(x)), env), 1) * w / 2; e = x[-1] + .05; want = np.minimum(want, w / 2 * np.maximum(1 - np.clip((x - e + w * .55) / (w * .55), 0, 1) ** 2.2 * .72, .08) ** .5)      # 股で広がる分は数えない。先は丸める
            X = P[c]; f = lambda v: np.interp(X[:, 0], x, v)
            k = float(np.clip(w * hk / 2 / thick[:len(x) * 3 // 4].max(), .82, 1.25)); low = float((zc - thick).min()); y = y1 + (f(mid) - float(mid.mean())) * .15 + np.clip((X[:, 1] - f(mid)) / f(half), -1.01, 1.01) * f(want); z = low + (X[:, 2] - low) * k; s = (X[:, 0] - web) / (x[-1] - web); on = s > .02; j = c[on]; D[j, 1] = (y - X[:, 1])[on]; D[j, 2] = (z - X[:, 2])[on]; known[j] = True
        D = _spread(len(P), E, known, D) * grade; j = np.flatnonzero(full >= 0); V[j] += D[full[j]] * [1, sg, 1] / 100
    p.V = V.astype(p.V.dtype)


# ── くるぶしとアキレス腱

INNER, OUTER = (.4, 8.3, 2.3), (-.7, 7.5, 2.5)      # くるぶしの（足首の関節から前へ cm, 床からの高さ cm, 出る量 mm）。内は前で高く、外は後ろで低い
TENDON = (2.7, 7.4, 12.2, 1.5)                       # 腱の両わきのくぼみ（かかとの後ろから前へ cm, 下の高さ, 上の高さ, 深さ mm）

HEEL = .27                                            # かかとの底を横へ広げる割合。底がV字にすぼまらず、体重の乗った丸い形になる


def bones(b, grade=1.):
    """足首の横の段を消し、内と外で高さの違うくるぶしと、腱の両わきのくぼみを作り、かかとの底を丸く広げる"""
    from .polish import solve
    p = b.face; V = p.V.astype(float); r = b.rig; g = p.weld if p.weld is not None else np.arange(len(V))
    for sd, sg in (("L", 1.), ("R", -1.)):
        i = _side(b, p, sd); full, rep, _ = _net(p, i); P = V[rep] * [1, sg, 1]; F = full[p.T[i[p.T].all(1)]]; F = F[(F[:, 0] != F[:, 1]) & (F[:, 1] != F[:, 2]) & (F[:, 2] != F[:, 0])]
        if sg < 0: F = F[:, ::-1]
        a = r.H[r.i[f"Foot.{sd}"]] * [1, sg, 1]; low = P[:, 2].min(); u = (a[2] - low) / .069; z = (P[:, 2] - low) * 100 / u; x = (P[:, 0] - a[0]) * 100 / u; w = (1 - ramp(z, .3, 3.4)) * (1 - ramp(x, -1., 3.5)); at = np.linspace(x.min(), 4, 24); c = gaussian_filter1d(np.array([(q.max() + q.min()) / 2 if len(q := P[(np.abs(x - v) < .9) & (z < 3)][:, 1]) else np.nan for v in at]), 1.5, mode="nearest"); c = np.interp(x, at[np.isfinite(c)], c[np.isfinite(c)]); P0 = P; P = P + np.stack([0 * w, (P[:, 1] - c) * w * HEEL * grade, 0 * w], 1); w = ramp(z, 4.5, 7) * (1 - ramp(z, 13, 16.5)) * (1 - ramp(x, 4.5, 7.5)); X = solve(P, F, np.full(len(P), .05 * u), w) * 1.; X = P + (X - P) * grade
        n = np.cross(X[F[:, 1]] - X[F[:, 0]], X[F[:, 2]] - X[F[:, 0]]); N = np.stack([sum(np.bincount(F[:, k], n[:, c], len(X)) for k in range(3)) for c in range(3)], 1); N /= np.linalg.norm(N, axis=1)[:, None] + 1e-12; z = (X[:, 2] - low) * 100 / u; x = (X[:, 0] - a[0]) * 100 / u; xs, zs = (np.concatenate([v[F[:, k]] * (1 - s) + v[F[:, (k + 1) % 3]] * s for k in range(3) for s in (0, .2, .4, .6, .8)]) for v in (x, z)); back = np.interp(z, np.arange(5, 14.), [xs[np.abs(zs - h) < .8].min() for h in np.arange(5, 14.)]); amount = np.zeros(len(X))
        for (cx, cz, mm), s in ((INNER, -1), (OUTER, 1)):
            on = np.clip(N[:, 1] * s, 0, 1) ** .7; dz = z - cz; amount += on * mm * np.exp(-((x - cx) / 1.15) ** 2 - (dz / np.where(dz < 0, 1.15, 2.)) ** 2)
            dx, z0, z1, deep = TENDON; amount -= on * deep * np.exp(-((x - back - dx) / .75) ** 2) * ramp(z, z0 - 1.2, z0 + .6) * (1 - ramp(z, z1 - 2.2, z1 + .8))
        X = X + N * (amount * grade * u / 1000)[:, None]; j = np.flatnonzero(full >= 0); V[j] += (X - P0)[full[j]] * [1, sg, 1]
    p.V = V.astype(p.V.dtype)


def apply(b, q):
    """人物 b（かかとを上げる前の素足）へ掛ける"""
    if not q: return None
    from . import hand_form, legline, toe_nail
    validate(q); p = b.face; r = b.rig; F_, T_ = r.H[r.i["Foot.L"]], r.H[r.i["Toes.L"]]
    if F_[2] - T_[2] > 1.1 * np.hypot(*(T_ - F_)[:2]): raise ValueError("foot は、かかとを着けて平らに立った足に使います（この体は、はじめからかかとが上がっています）")
    old = push(b, q); q.get("toes") and toes(b, q["toes"]); q.get("bones") and bones(b, q["bones"]); hand_form.sync(b.rig); legline.shade(b, {}, {id(p): (p, old)})
    if q.get("shape"):
        from .foot_shape import place
        place(b, q["shape"]); b.foot_made["nails"] = q.get("nails", False)      # 爪は、かかとを上げた後の立ち姿に載せる（foot_bend.settle）
    else: toe_nail.apply(b, q.get("nails", False))
    b.rig.__dict__.pop("_single_pose", None); return q
