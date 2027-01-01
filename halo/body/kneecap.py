# Copyright (c) 2026 Lida
"""ひざの曲がり方。立ち姿の形は変えず、関節の位置・骨の重み・曲げの補正 Pose.knee… を作り直す。
  {"joint": 50, "smooth": 60}
    joint   関節を、ひざの前の面から何 % の所に置くか（40〜60）。人のひざの軸は、ももの骨の後ろ側の丸みを通る。前へ寄せると、曲げたひざが丸いホースの形になり、裏の肉がつぶれて消える。
            腰と足首を結ぶ線より後ろへ出すと、立ち姿でひざが反る向きになるので、その手前で止める
    smooth  立ち姿の皿の両わきの溝など、これより短い凹凸を、曲げたときは消す（mm、0 で消さない）。残ったまま曲がると、影の縁がギザギザになる
    auto    true なら、ひざの曲げの補正 Pose.knee… を持たない素体（専用の補正を持つ elyse など）では何もせず、曲げて測って悪くなる服では元のまま残す（halo/joints.py の settle）。`halo new` が書く。書かなければ、使えない素体では止まって知らせる
作り方：曲げた脚の形を、骨・皿・肉の模型（flesh.py）で解く → その形にいちばん近くなるように、ももの骨とすねの骨の配分を決め直す → 残った差を、骨の回転を逆にたどって休止の形へ戻し、補正にする。
右脚は、左脚で解いた形を左右に返して使う。組み上がった体の最後（比率と曲げの直しの後）に当てる（halo/person.py）"""
import re

import numpy as np

KEYS = {"joint", "smooth", "auto"}
JOINT, SMOOTH = 50., 60.
FRONT = 60., 120.             # 溝を消す範囲。真ん前からの角度（度）。ここから効きを弱め、ここで 0
REACH = 16., 19.              # 模型の形を使う範囲（関節から cm）。ここから弱め、ここで骨の動きだけに戻す
ROUND, SIDE = .055, (110., 145.)   # 曲げた面に残る、これより短い凹凸を消す（m）。真ん前からこの角度までの、前と横だけ
FACE = 16., 36.     # 皿の面とみなす、前からの角度（度）。ここから外は、骨の端の丸みへなだらかにつなぐ
FLAT = .9                     # そのとき、皿の面と上下の角は残す度合い
FINE = .016                   # 模型の格子の跡を消す長さ m
SLIDE = 60., 136.             # 皮膚を面の上で滑らせる範囲（真ん前からの角度）。ひざの裏は動かさない
PLATE, EVENLY, SQUARE, CALM = .7, .3, 1., 1.5   # 滑らせる量の釣り合い：皿を伸ばさない・前を均等に伸ばす・四角を斜めにしない・隣とそろえる
GAP = .0006                   # 触れ合う肌の間に残すすき間 m
CAP = .62                     # 皿の半分の長さ（ひざの太さの半分の何倍か）
EVEN = 1.                     # 重みをならす強さ。小さいと配分が跳び、大きいと曲げた形から離れる


def fits(b):
    """この体のひざを作り直せるか（曲げの補正 Pose.knee… があるか）"""
    return any(re.fullmatch(r"Pose\.knee\d+\.[LR]", k) for k in b.face.keys)


def validate(q):
    if not isinstance(q, dict) or set(q) - KEYS: raise ValueError(f"knee に書けるのは {'・'.join(sorted(KEYS))} です")
    try: j, a = float(q.get("joint", JOINT)), float(q.get("smooth", SMOOTH))
    except (TypeError, ValueError): raise ValueError("knee の joint と smooth は数です") from None
    if not 40 <= j <= 60: raise ValueError("knee.joint（関節の前後の位置）は、前の面から 40〜60 % です")
    if not isinstance(q.get("auto", False), bool): raise ValueError("knee.auto は true か false です")
    if a and not 10 <= a <= 90: raise ValueError("knee.smooth（消す凹凸の長さ）は 10〜90 mm か 0 です")
    return j, a


def _ss(a, b, x): t = np.clip((np.asarray(x, float) - a) / (b - a), 0, 1); return t * t * (3 - 2 * t)


def bent(b, p, sd, deg):
    """ひざだけを deg 度曲げた形 → (点, 点ごとの骨の回転の混ぜ)"""
    from . import fix
    r = b.rig; D, P = r.fk(fix.pose_G(r, fix.poses()["knee90"], float(deg), sd), np.zeros((1, 3)))[:2]
    X = p.V + sum((p.keys[k] * float(np.ravel(v)[0]) for k, v in b.drive(D).items() if k in p.keys and abs(float(np.ravel(v)[0])) > 1e-6), np.zeros_like(p.V)); V = np.zeros_like(X); M = np.zeros((len(X), 3, 3))
    for n, w in p.W.items(): j = r.i[n]; w = np.asarray(w, float); q = np.flatnonzero(w > 0); M[q] += w[q, None, None] * D[j, 0]; V[q] += w[q, None] * ((X[q] - r.H[j]) @ D[j, 0].T + P[j, 0])
    return V, M


def _amounts(b, D):
    """骨の回転 D のときの、補正ごとの効き"""
    return {k: float(np.ravel(v)[0]) for k, v in b.drive(D).items()}


def _skin(p, r, at):
    """at の点だけを骨で動かすための下ごしらえ。重みを決め直すまで、どの角度にも使える → (読む点, 骨ごとの表, 重みのない点があるか)
    表は（骨, 読む点の中の番地, そのうち at の点, at の中の番地, 重み）。at に効かない骨は入れない。骨の順は p.W のまま（足す順が変わると、最後の桁が変わる）"""
    n = len(p.V); go = np.zeros(n, bool); go[at] = True; to = np.zeros(n, int); to[at] = np.arange(len(at)); held, use, rows = np.zeros(n, bool), np.zeros(n, bool), []
    for name, w in p.W.items():
        j = r.i[name]; w = np.asarray(w, float); q = np.flatnonzero(w > 0); held[q] = True; k = np.flatnonzero(go[q])
        if len(k): use[q] = True; rows.append((j, q, k, to[q[k]], w[q[k]]))
    read = np.flatnonzero(use); re_ = np.zeros(n, int); re_[read] = np.arange(len(read))
    return read, [(j, re_[q], k, i, w) for j, q, k, i, w in rows], not held.all()


def _bent_at(p, r, D, P, amount, skin, size):
    """bent の点のうち、_skin で選んだ size 個だけ。
    行列の積は、bent と同じ点の並びで骨ごとに丸ごと行う（行を減らすと、BLAS の計算の順が変わり、最後の桁が変わりうる）"""
    read, bones, _ = skin; X = p.V[read]; X = X + sum((p.keys[k][read] * v for k, v in amount.items() if k in p.keys and abs(v) > 1e-6), np.zeros_like(X)); V = np.zeros((size, 3), X.dtype)
    for j, q, k, i, w in bones: V[i] += w[:, None] * (((X[q] - r.H[j]) @ D[j, 0].T)[k] + P[j, 0])
    return V


def frame(b, p, sd, leg=None):
    """(関節, 上向きの軸, 前, 太さの半分, 点ごとの軸の位置, 前からの角度（度）, 脚の点か)。leg に前に求めた「脚の点か」を渡すと、重みを足し直さない"""
    r = b.rig; h = r.H[r.i[f"LowerLeg.{sd}"]]; ax = r.H[r.i[f"UpperLeg.{sd}"]] - r.H[r.i[f"Foot.{sd}"]]; ax = ax / np.linalg.norm(ax); f = np.array([1., 0, 0]); f -= ax * (ax @ f); f /= np.linalg.norm(f); s = np.cross(ax, f)
    if leg is None: leg = sum((np.asarray(w, float) for n, w in p.W.items() if n.endswith(f".{sd}") and n.startswith(("UpperLeg", "LowerLeg"))), np.zeros(len(p.V))) > .5
    d = p.V - h; t = d @ ax; c = np.flatnonzero(leg & (np.abs(t) < .015)); y, x = d[c] @ s, d[c] @ f; o = h + f * (x.max() + x.min()) / 2 + s * (y.max() + y.min()) / 2; R = (np.ptp(x) + np.ptp(y)) / 4; d = p.V - o
    return o, ax, f, R, d @ ax, np.degrees(np.abs(np.arctan2(d @ s, d @ f))), leg


def _rotation(p, r, D):
    M = np.zeros((len(p.V), 3, 3))
    for n, w in p.W.items(): w = np.asarray(w, float); q = np.flatnonzero(w > 0); M[q] += w[q, None, None] * D[r.i[n], 0]
    return M


def _back(p, r, D, P, V):
    """曲げた形 V になる、曲げる前の点"""
    M = _rotation(p, r, D); T = np.zeros_like(V)
    for n, w in p.W.items(): i = r.i[n]; w = np.asarray(w, float); q = np.flatnonzero(w > 0); T[q] += w[q, None] * (P[i, 0] - D[i, 0] @ r.H[i])
    return np.linalg.solve(M, (V - T)[..., None])[..., 0]


def _back_at(r, D, P, V, skin):
    """_back の点のうち、_skin で選んだ点だけ。V もその点だけを渡す"""
    if skin[2]: raise np.linalg.LinAlgError("Singular matrix")      # 重みのない点がある体は、全部の点を解くときと同じく止める
    M, T = np.zeros((len(V), 3, 3)), np.zeros_like(V)
    for j, _, _, i, w in skin[1]: M[i] += w[:, None, None] * D[j, 0]; T[i] += w[:, None] * (P[j, 0] - D[j, 0] @ r.H[j])
    return np.linalg.solve(M, (V - T)[..., None])[..., 0]


PATCH = .021, .004, .046      # 皿の範囲（m、ひざの太さで伸び縮みする）：左右の半分、下の端と上の端の、関節からの高さ


def _grid(Q, g, start):
    """四角面を、start から左右・上下へたどって番地を付ける → {面: (列, 段)}"""
    own = {}
    for i, q in enumerate(g[Q]):
        for a, b in zip(q, np.roll(q, -1)): own.setdefault((min(a, b), max(a, b)), []).append(i)
    at, turn, todo = {start: (0, 0)}, {start: 0}, [start]; step = ((0, -1), (1, 0), (0, 1), (-1, 0))
    while todo:
        i = todo.pop(0); q = np.roll(g[Q[i]], -turn[i])
        for k in range(4):
            a, b = q[k], q[(k + 1) % 4]; o = [j for j in own[min(a, b), max(a, b)] if j != i]
            if len(o) != 1 or o[0] in at: continue
            j = o[0]; w = g[Q[j]].tolist(); m = next((m for m in range(4) if w[m] == b and w[(m + 1) % 4] == a), None)
            if m is not None: at[j] = (at[i][0] + step[k][0], at[i][1] + step[k][1]); turn[j] = (m - (k + 2)) % 4; todo.append(j)
    return at


def ring(b):
    """皿を輪で囲む。皿の前のマス目の長方形を、縁の内側の輪で囲む。元の点は動かさない（四角のまま。辺が5本の点は長方形の角、3本の点はそのすぐ内に来る） → 囲めたか"""
    from scipy.interpolate import RBFInterpolator
    from ..carry import Carry
    p = b.face; box = []
    if p.quads is None or np.shape(p.quads)[-1] != 4: return False
    g = p.weld if p.weld is not None else np.arange(len(p.V)); A = np.asarray(p.quads); A = A[(A >= 0).all(1)]
    for sd in "LR":
        o, ax, f, R, t, a, on = frame(b, p, sd); u = R / .0436; Q = A[(on & (a < 85))[A].all(1)]; c = (p.V[Q].mean(1) - o)[:, 1:] / u; y1, z0, z1 = PATCH; at = _grid(Q, g, int(np.hypot(c[:, 0], c[:, 1] - (z0 + z1) / 2).argmin())); i = np.array(list(at)); ij = np.array([at[k] for k in i]); inn = (np.abs(c[i, 0]) < y1) & (c[i, 1] > z0) & (c[i, 1] < z1); run = lambda k: [v for v in np.unique(ij[:, k]) if (n := (ij[:, k] == v) & (np.abs(ij[:, 1 - k]) <= 1)).any() and inn[n].mean() > .5]; X, Y = run(0), run(1); k = i[np.isin(ij[:, 0], X) & np.isin(ij[:, 1], Y)]
        if min(len(X), len(Y)) < 3 or len(k) != len(X) * len(Y): return False
        v = np.unique(Q[k]); w = p.V[Q[k]]; box.append((p.V[Q[k]].mean(1), v, float(min(np.median(np.linalg.norm(w[:, 0] - w[:, 1], axis=1)), np.median(np.linalg.norm(w[:, 1] - w[:, 2], axis=1))))))
    c = Carry(p); n0 = len(p.V)
    for m, v, w in box: C = np.array([np.mean([c.V[j] for j in f], 0) for f in c.F]); from scipy.spatial import cKDTree; d, i = cKDTree(C).query(m); c.do("inset", sel=[int(j) for j in i], w=w * .45)
    n = c.close(); n.V = n.V.copy(); new = np.arange(n0, len(n.V))
    for _, v, w in box:      # 足した点を、元の点を通るなめらかな面の上へ
        X = p.V[v]; m = X.mean(0); i = np.flatnonzero((np.linalg.norm(p.V - m, axis=1) < .045) & (np.abs(p.V[:, 1] - m[1]) < .034) & (p.V[:, 0] > X[:, 0].min() - .012)); _, j = np.unique(np.round(p.V[i], 6), axis=0, return_index=True); i = i[j]; e = new[np.linalg.norm(n.V[new] - m, axis=1) < .04]; n.V[e, 0] = RBFInterpolator(p.V[i][:, 1:] * 100, p.V[i][:, 0], kernel="thin_plate_spline", smoothing=1e-9)(n.V[e][:, 1:] * 100)
    b.parts[n.name] = n; return True


def whole(b, core):
    """関節のきわ（core 点ごと）に、服で隠して外した肌の面があれば、隠す前の面を返す。計算にだけ使い、見える面は変えない"""
    f = b.face; T = np.asarray(f.T)
    for B in (getattr(b, "skin_T", None), (getattr(b, "bare", None) or [None])[0]):
        if B is not None and np.max(B) < len(f.V) and core[np.asarray(B)].all(1).sum() > core[T].all(1).sum(): return np.asarray(B)
    return T


def leg(b, sd="L", joint=JOINT):
    """b の脚から、肉の模型を作る（cm）"""
    from .flesh import Leg
    p, r = b.face, b.rig; H = lambda n: r.H[r.i[f"{n}.{sd}"]] * 100; W = sum((np.asarray(w, float) for n, w in p.W.items() if n.endswith(f".{sd}") and n.startswith(("UpperLeg", "LowerLeg", "Foot"))), np.zeros(len(p.V))); q = p.V * 100; k = (W > .3) & (np.abs(q[:, 2] - H("LowerLeg")[2]) < 26); T = whole(b, k & (np.abs(q[:, 2] - H("LowerLeg")[2]) < 6)); F = T[k[T].all(1)]
    if len(F) < 200: raise ValueError("knee: ひざの肌が見つかりません（服で隠した肌を外した体には使えません）")
    u = np.unique(F); re_ = np.zeros(len(q), int); re_[u] = np.arange(len(u)); return Leg(q[u], re_[F], H("UpperLeg"), H("LowerLeg"), H("Foot"), back=joint / 100)


def _slide(p, F, Q, X, V, o, ax, R, t, a, w):
    """曲げた面の上で点を滑らせる → 新しい点。X 休止の点、V 曲げた点、Q 四角面（どれも縫い目をまとめた物）、a 真ん前からの角度、w 滑らせてよい度合い。
    皿の上は元の長さのまま、四角は斜めにつぶさない、の2つを同時にいちばんよく満たす量を、点ごとに解く。前だけを滑らせると、伸びは消えても、横の四角が斜めにつぶれる"""
    return _slider(F, Q, X, ax, R, t, a, w)(V)


def _slider(F, Q, X, ax, R, t, a, w):
    """_slide のうち、休止の形だけで決まる所（近い面の木・辺・釣り合い・行列の並び）を先に作る → V を渡すと滑らせた点を返す関数。角度ごとに作り直さない"""
    from scipy.sparse import coo_matrix, csr_matrix; from scipy.sparse.linalg import splu
    from ..core.geom import Tree
    tree = Tree(X, F)
    def spot(q):      # 点 → いちばん近い面の3点と、その重み
        c, i = tree.near(q); f = F[i]; a, b_, c_ = (X[f[:, k]] for k in range(3)); u, v, d = b_ - a, c_ - a, c - a; uu, uv, vv, du, dv = ((x * y).sum(1) for x, y in ((u, u), (u, v), (v, v), (d, u), (d, v))); k = np.maximum(uu * vv - uv * uv, 1e-18); m, n = (vv * du - uv * dv) / k, (uu * dv - uv * du) / k
        return f, (1 - m - n)[:, None], m[:, None], n[:, None]
    def on(V, s): f, l, m, n = s; return V[f[:, 0]] * l + V[f[:, 1]] * m + V[f[:, 2]] * n
    hot = np.flatnonzero(w > 1e-3); n = len(hot); re = np.full(len(X), n); re[hot] = np.arange(n); Q = Q[(re[Q] < n).any(1)]; E = np.unique(np.sort(np.concatenate([Q[:, [0, 1]], Q[:, [1, 2]], Q[:, [2, 3]], Q[:, [3, 0]]]), 1), axis=0); d0 = X[E[:, 1]] - X[E[:, 0]]; L0 = np.linalg.norm(d0, axis=1); up = np.abs(d0 @ ax) > .7 * L0; A = E[up]; La = L0[up]
    up_ = R * sum(PATCH[1:]) / 2 / .0436; plate = lambda i: (1 - _ss(CAP * R, 1.6 * CAP * R, np.abs(t[i] - up_))) * (1 - _ss(35., 65., a[i])); hold = PLATE * plate(A).mean(1) + EVENLY * (1 - _ss(40., 75., a[A])).mean(1); sq = SQUARE * w[Q].mean(1); i, j, k, l = Q.T
    def side(Y): u, v = (Y[j] - Y[i] + Y[k] - Y[l]) / 2, (Y[l] - Y[i] + Y[k] - Y[j]) / 2; nu, nv = np.linalg.norm(u, axis=1), np.linalg.norm(v, axis=1); return u, v, nu, nv, (u * v).sum(1) / (nu * nv)
    rest = side(X)[4]; h = .002; Xh = X[hot]; e0, e1 = re[E[:, 0]], re[E[:, 1]]; calm = CALM / L0; s = .03 / np.maximum(w[hot], .02) / R; first = spot(Xh + ax * h), spot(Xh - ax * h)      # 1回目は、どの角度も滑らせる前の所から測る
    # 行列の並びは、いつも同じ。値だけを入れ替える（order は、値を行・列の順に並べ直す番地）
    blocks = ((len(A), (A[:, 1], A[:, 0])), (len(Q), (i, j, k, l)), (len(E), (E[:, 1], E[:, 0])), (n, (hot,))); row, col, r0 = [], [], 0
    for size, points in blocks:
        for q in points: row.append(r0 + np.arange(size)); col.append(re[q])
        r0 += size
    row, col = np.concatenate(row), np.concatenate(col); ok = np.flatnonzero(col < n); C = coo_matrix((np.arange(len(ok), dtype=float), (row[ok], col[ok])), (r0, n)).tocsr(); order = ok[C.data.astype(int)]; ind, ptr = C.indices, C.indptr
    def run(V):
        x = np.zeros(n); Y = V.copy(); J = np.zeros((len(X), 3))
        for step in range(6):
            if step: Z = Xh + ax * x[:, None]; ahead, behind = spot(Z + ax * h), spot(Z - ax * h)
            else: ahead, behind = first
            J[hot] = (on(V, ahead) - on(V, behind)) / (2 * h); e = Y[A[:, 1]] - Y[A[:, 0]]; L = np.linalg.norm(e, axis=1); e = e / L[:, None]; u, v, nu, nv, c = side(Y); gu, gv = (v / (nu * nv)[:, None] - (c / nu ** 2)[:, None] * u) / 2, (u / (nu * nv)[:, None] - (c / nv ** 2)[:, None] * v) / 2; full = np.r_[x, 0]
            val = np.concatenate([hold / La * (e * J[A[:, 1]]).sum(1), -hold / La * (e * J[A[:, 0]]).sum(1), *(sq * (G * J[q]).sum(1) for q, G in ((i, -gu - gv), (j, gu - gv), (k, gu + gv), (l, gv - gu))), calm, -CALM / L0, s])
            res = np.concatenate([hold * (L / La - 1), sq * (c - rest), CALM * (full[e1] - full[e0]) / L0, s * x]); M = csr_matrix((val[order], ind, ptr), (r0, n)); x = x - splu((M.T @ M).tocsc()).solve(M.T @ res); Y[hot] = on(V, spot(Xh + ax * x[:, None]))
        return Y
    return run


def _part(X, Y, F, H, a, b, back, gap=GAP, soft=0., crease=None):
    """曲げた形 Y の、ももの裏とふくらはぎが重なった所を、間の1枚のなだらかな面へ平らに合わせる。a・b は関節からももへ・すねへの向き、back は裏側の点。ももとふくらはぎは、折り目のいちばん深い所で分ける。soft（m）は、いちばん深い点からこの深さまでの点をならして折り目の場所を読む（輪の細かい服では、隣の輪を行き来して、折り目のきわの点が反対側へ押される）。crease に一覧を渡すと、読んだ折り目の場所（横, 高さ）を入れて返す"""
    from scipy.interpolate import LinearNDInterpolator
    from scipy.ndimage import gaussian_filter
    e = a + b; L = np.linalg.norm(e)
    if L < .3: return Y
    e = e / L; n = a - b; n = n - e * (n @ e); n /= np.linalg.norm(n); c = np.cross(n, e); Y = Y.copy(); i = np.flatnonzero(back & (np.abs(X[:, 2] - H[2]) < .035)); u, x = (Y[i] - H) @ e, X[i, 1]; y0 = np.linspace(x.min(), x.max(), 15); deep = (lambda z, d: z[d.argmin()]) if not soft else (lambda z, d: np.average(z, weights=np.exp(-(d - d.min()) / soft))); z = np.array([deep(X[i[s := np.abs(x - q) < .007], 2], u[s]) if (np.abs(x - q) < .007).any() else np.nan for q in y0]); z = np.interp(y0, y0[np.isfinite(z)], z[np.isfinite(z)]); z = np.convolve(np.pad(z, 1, mode='edge'), [.25, .5, .25], 'valid'); side = X[:, 2] > np.interp(X[:, 1], y0, z) + 1e-4; crease is None or crease.append((y0, z))
    for _ in range(3):
        q = Y - H; u, v, k = q @ e, q @ c, q @ n; m = np.cross(Y[F[:, 1]] - Y[F[:, 0]], Y[F[:, 2]] - Y[F[:, 0]]) @ n; T = side[F].all(1); S = (~side)[F].all(1); hi, lo = np.zeros(len(Y), bool), np.zeros(len(Y), bool); hi[F[T & (m < 0)]] = True; lo[F[S & (m > 0)]] = True; hi &= u > 0; lo &= u > 0      # 向かい合う面だけ
        if min(hi.sum(), lo.sum()) < 9: return Y
        gu, gv = np.meshgrid(np.arange(0, max(u[hi].max(), u[lo].max()) + .004, .002), np.arange(min(v[hi].min(), v[lo].min()), max(v[hi].max(), v[lo].max()) + .002, .002), indexing="ij"); A, B = (LinearNDInterpolator(np.c_[u[s], v[s]], k[s])(gu, gv) for s in (hi, lo)); on = np.isfinite(A) & np.isfinite(B); over = on & (B - A > -gap)
        if not (on & (B - A > -.6 * gap)).any(): break
        w = on.astype(float); M = gaussian_filter(np.where(on, (np.nan_to_num(A) + np.nan_to_num(B)) / 2, 0), 2) / np.maximum(gaussian_filter(w, 2), 1e-6); i, j = np.round(u / .002).astype(int), np.round((v - gv[0, 0]) / .002).astype(int); ok = (i >= 0) & (j >= 0) & (i < gu.shape[0]) & (j < gu.shape[1]); near = gaussian_filter(over.astype(float), 1.5) > .02
        for s, g in ((hi, 1), (lo, -1)): x = np.flatnonzero(s & ok); x = x[near[i[x], j[x]] & on[i[x], j[x]]]; d = M[i[x], j[x]] + g * gap / 2 - k[x]; d = np.maximum(d, 0) if g > 0 else np.minimum(d, 0); Y[x] += n * d[:, None]
    return Y


def _share(p, r, sd, X, K, g, n, goal, poses, hot, bones=("UpperLeg", "LowerLeg", None)):
    """ももとすねの骨の配分を、曲げた目標 goal にいちばん近くなるように決め直す。hot 決め直す点（まとめた点ごと）。bones は 上の骨・下の骨・間の補助の骨（その重みは上下の骨へ配り直す）"""
    from scipy.sparse import coo_matrix, diags; from scipy.sparse.linalg import splu
    m = len(X); up, lo = ([k for k in p.W if k.startswith(a) and k.endswith(f".{sd}")] for a in bones[:2]); mean = lambda x: np.bincount(g, x, m) / n[:, 0]; U, L = (mean(sum(np.asarray(p.W[k], float) for k in c)) for c in (up, lo)); aid = f"{bones[2]}.{sd}"; half = mean(np.asarray(p.W[aid], float)) / 2 if aid in p.W else 0; U, L = U + half, L + half; num, den = np.zeros(m), np.full(m, 1e-9); i, j = r.i[f"{bones[0]}.{sd}"], r.i[f"{bones[1]}.{sd}"]
    for (D, P), Y in zip(poses, goal): A = (X - r.H[i]) @ D[i, 0].T + P[i, 0]; e = (X - r.H[j]) @ D[j, 0].T + P[j, 0] - A; num += ((Y - A) * e).sum(1); den += (e * e).sum(1)
    best = np.clip(num / den, 0, 1); hot = np.flatnonzero(hot); near = np.zeros(m, bool); near[K.ravel()] = True; E = np.unique(np.sort(np.concatenate([K[:, [0, 1]], K[:, [1, 2]], K[:, [2, 0]]]), 1), axis=0); s = np.linalg.norm(X[E[:, 0]] - X[E[:, 1]], axis=1); s = np.minimum((np.median(s) / np.maximum(s, 1e-6)) ** 2, 30.); W = coo_matrix((np.r_[s, s], (np.r_[E[:, 0], E[:, 1]], np.r_[E[:, 1], E[:, 0]])), (m, m)).tocsr(); S = diags(np.asarray(W.sum(1)).ravel()) - W
    was = L / np.maximum(U + L, 1e-9); c = np.clip(den / np.percentile(den[hot], 60), .02, 1); M = (diags(c) + EVEN * S.T @ S).tocsr(); fix = near.copy(); fix[hot] = False; fix = np.flatnonzero(fix); x = was.copy(); M = M[hot]; x[hot] = np.clip(splu(M[:, hot].tocsc()).solve(c[hot] * best[hot] - M[:, fix] @ was[fix]), 0, 1)
    go = np.zeros(m, bool); go[hot] = True; k = np.flatnonzero(go[g]); tot = sum(np.asarray(p.W[c], float)[k] for c in up + lo + ([aid] if aid in p.W else []))
    if aid in p.W: v = np.asarray(p.W[aid], float).copy(); v[k] = 0; p.W[aid] = v
    for names, share in ((up, 1 - x[g[k]]), (lo, x[g[k]])):
        have = sum(np.asarray(p.W[c], float)[k] for c in names); main = f"{bones[0] if names is up else bones[1]}.{sd}"
        for c in names: v = np.asarray(p.W[c], float).copy(); v[k] = tot * share * np.where(have > 1e-4, v[k] / np.maximum(have, 1e-9), float(c == main)); p.W[c] = v


def apply(b, q):
    """組み上がった人物へ当てる → 補正ごとの、曲げた形が動いた量の最大 mm"""
    from . import cover, turn
    validate(q); f = b.face; parts = cover.hug(b); mine = lambda k: re.fullmatch(r"Pose\.knee\d+\.[LR]", k); was = {k: np.array(v) for k, v in f.keys.items() if mine(k)}; out = make(b, q); done = cover.again(b, was); names = sorted({k.rsplit(".", 1)[0] for k in out}, key=lambda k: int(re.findall(r"\d+", k)[0]))
    if parts: out.update(cover.follow(b, parts, [int(re.findall(r"\d+", k)[0]) for k in names], names))
    for p in [f, *{id(p): p for p in [*parts, *done]}.values()]:      # 陰影の向きは、ひざの分だけ作り直す
        old = dict(p.nkeys or {})
        if old or p is f or p.N is None: new = turn.set(b, part=None if p is f else p) or p.nkeys or {}; p.nkeys = {k: v for k, v in old.items() if "Pose.knee" not in k} | {k: v for k, v in new.items() if "Pose.knee" in k}
    b.rig.__dict__.pop("_single_pose", None); return out


def shift(b, x):
    """ひざの関節を、前後の位置 x（m）へ移す。腰と足首は動かさない"""
    from .hand_form import sync
    r = b.rig
    for sd in "LR": i, u = r.i[f"LowerLeg.{sd}"], r.i[f"UpperLeg.{sd}"]; r.H[i, 0] = x; r.T[u] = r.H[i]
    sync(r); r.__dict__.pop("_single_pose", None)


def _squares(Q):
    """面の一覧から、四角だけを取り出す"""
    if isinstance(Q, np.ndarray) and Q.ndim == 2 and Q.shape[1] == 4 and len(k := np.flatnonzero((Q >= 0).all(1))): return Q[k]
    return np.array([x for x in Q if len(x) == 4 and min(x) >= 0])


def _last(f):
    """すぐ前と同じ引数（配列は同じ物、数は同じ値）で呼ばれたら、前の答えをそのまま返す。覚えるのは1回分だけ。答えを書きかえない関数の間で使う"""
    had = []
    def g(*a):
        if had and len(a) == len(had[0]) and all(x is y or np.isscalar(x) and np.isscalar(y) and x == y for x, y in zip(a, had[0])): return had[1]
        had[:] = a, f(*a); return had[1]
    return g


def make(b, q, degs=None):
    from . import fix
    from ..modeling import pair_triangles
    from .polish import solve
    joint, smooth = validate(q); p, r = b.face, b.rig; g = p.weld if p.weld is not None else np.arange(len(p.V)); m = g.max() + 1; n = np.maximum(np.bincount(g, minlength=m), 1)[:, None]; mean = lambda X: np.stack([np.bincount(g, X[:, k], m) for k in range(X.shape[1])], 1) / n
    legs, core = {}, np.zeros(len(p.V), bool)      # 「脚の点か」は、関節を移しても、反対の脚の重みを決め直しても変わらない
    for sd in "LR": x = frame(b, p, sd); legs[sd] = x[6]; core = core + (x[6] & (np.abs(x[4]) < .06))
    F = g[whole(b, core)]; F = F[(F[:, 0] != F[:, 1]) & (F[:, 1] != F[:, 2]) & (F[:, 2] != F[:, 0])]; X = mean(p.V); Q = pair_triangles(p.T)[0] if p.quads is None or np.shape(p.quads)[-1] != 4 else p.quads; Q = _squares(Q); Q = g[Q]; S = np.sort(Q, 1); Q = Q[(S[:, 1:] != S[:, :-1]).all(1)]; names = sorted({k.rsplit(".", 1)[0] for k in p.keys if re.fullmatch(r"Pose\.knee\d+\.[LR]", k)}, key=lambda k: int(re.findall(r"\d+", k)[0])); degs = [int(re.findall(r"\d+", k)[0]) for k in names]
    if not names: raise ValueError("knee: この体には、ひざの曲げの補正（Pose.knee…）がありません")
    # 比べる元の形は、直す範囲の点だけを、関節を移す前に求める
    L = leg(b, "L", joint); posed = lambda d, sd: r.fk(fix.pose_G(r, fix.poses()["knee90"], float(d), sd), np.zeros((1, 3)))[:2]; reach = {sd: legs[sd] & (np.abs(p.V[:, 2] - L.K[2] / 100) < REACH[1] / 100) for sd in "LR"}; hots, spots, old = {}, {}, {}
    for sd in "LR":
        hot = np.zeros(m, bool); hot[g[reach[sd]]] = True; at = np.flatnonzero(hot[g]); hots[sd], spots[sd] = hot, at; skin = _skin(p, r, at)
        for d in degs: D, P = posed(d, sd); old[sd, d] = _bent_at(p, r, D, P, _amounts(b, D), skin, len(at))
    for x in ("touch", "keep", "goals"): setattr(L, x, _last(getattr(L, x)))      # この L の中だけ。solve は同じ形の触れ合い・骨の行き先を、続けて2回以上求める
    shift(b, L.K[0] / 100); sol = L.solve(degs); out = {}
    for sd in "LR":
        o, ax, f, R, t, a, on = frame(b, p, sd, legs[sd]); hot, at = hots[sd], spots[sd]; near = np.zeros(m, bool); near[g[on & (np.abs(p.V[:, 2] - L.K[2] / 100) < REACH[1] / 100 + .05)]] = True; K = F[near[F].all(1)]; am = mean(a[:, None])[:, 0]; tm = (X - o) @ ax; Z = X
        if smooth: w = hot * (1 - _ss(*FRONT, am)) * (1 - _ss(1.7 * R, 3. * R, np.abs(tm))); Z = solve(X, K, np.full(m, smooth / 1000), w)
        sg = np.array([1., 1. if sd == "L" else -1., 1.]); i = np.flatnonzero(hot); goal, poses = [], []; ws = hot * (1 - _ss(*SLIDE, am)) * (1 - _ss(1.7 * R, 3. * R, np.abs(tm)))
        # 下の角度のくり返しまでは、どの角度でも同じ
        h, k, ft = (r.i[f"{x}.{sd}"] for x in ("UpperLeg", "LowerLeg", "Foot")); a_ = r.H[h] - r.H[k]; a_ = a_ / np.linalg.norm(a_); above = (X[:, 2] > r.H[k, 2])[:, None]; back = near & (am > 125)
        e = _ss(*REACH, np.abs(X[i, 2] * 100 - L.K[2]))[:, None]; zq = Z[i] * sg * 100
        v = hot * _ss(FINE, 3 * FINE, L.fold(X * sg * 100) / 100); fine = v.astype(float)
        v = v * (1 - _ss(*SIDE, am)) * (1 - FLAT * (1 - _ss(.034, .054, np.abs(tm / R * .0436 - sum(PATCH[1:]) / 2))) * (1 - _ss(*FACE, am))); rounded = v.astype(float)
        slide = _slider(K, Q[near[Q].all(1)], X, ax, R, tm, am, ws); carry = L.carrier(zq)      # 運ぶ点はどの角度でも同じ
        for d in degs:
            D, P = posed(d, sd); rigid = np.where(above, X, (X - r.H[k]) @ D[k, 0].T + P[k, 0]); Y = rigid.copy(); y = carry(sol[d]) / 100 * sg; Y[i] = y * (1 - e) + rigid[i] * e
            Y = X + solve(X, K, np.full(m, FINE), fine.copy(), Y - X); Y = solve(Y, K, np.full(m, ROUND), rounded.copy()); Y = slide(Y)
            b_ = D[k, 0] @ (r.H[ft] - r.H[k]); Y = _part(X, Y, K, r.H[k], a_, b_ / np.linalg.norm(b_), back); goal.append(Y); poses.append((D, P))
        # 補正は、直す範囲の点だけを解く。ほかの点は 0
        _share(p, r, sd, X, K, g, n, goal, poses, hot); skin = _skin(p, r, at); ga, Va = g[at], p.V[at]; off = Va - X[ga]
        for c, d, (D, P), Y in zip(names, degs, poses, goal):
            amount = _amounts(b, D); me = f"{c}.{sd}"; e = _back_at(r, D, P, Y[ga] + off, skin) - Va; e = e - sum((p.keys[c_][at] * v for c_, v in amount.items() if c_ != me and c_ in p.keys and abs(v) > 1e-6), np.zeros_like(e)); new = np.zeros((len(p.V), 3)); new[at] = e / amount[me]; p.keys[me] = new; out[me] = round(float(np.linalg.norm(_bent_at(p, r, D, P, amount, skin, len(at)) - old[sd, d], axis=1).max()) * 1000, 1)
    return out
