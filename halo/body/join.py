# Copyright (c) 2026 Lida
"""首の輪で、外で作った頭（四角面、首の下の端が開いた物）を体につなぐ。体の点は番号も位置も変えない。
頭の側の縁は 40点（体と同じ）か、44〜120点で4の倍数。多いときは、間に「1マス→3マス」の四角だけの段を1つ入れて数を合わせる。
halo.face.retopo では縁の点は 2×(a+b+c)。a+b+c が 20 なら同じ数、22〜60 の偶数なら段が入る。"""
import numpy as np
from scipy.sparse import coo_matrix, diags
from scipy.sparse.linalg import splu
from ..core.geom import Tree, tris
from . import topo

UNDER = 9   # 顔の区分けで、あごの裏と首の番号（これより小さい番号は、あごの線から上）
STEP = .3   # 数を合わせる段の高さ（体の1段に対する割合）


def rim(V, F):
    """頭のいちばん下の開いた縁を、前の中央 → 本人の左 → 後ろ → 右 の順に並べて返す"""
    G = np.stack([F, np.roll(F, -1, 1)], -1).reshape(-1, 2); U, i, c = np.unique(np.sort(G, 1), axis=0, return_inverse=True, return_counts=True); G = G[c[i.ravel()] == 1]
    if not len(G): raise ValueError("頭の網目に開いた縁がありません。首の下の端は開けたまま渡してください")
    nx = dict(map(tuple, G.tolist())); left = set(nx); L = []
    while left:
        a = k = next(iter(left)); o = []
        while k in left: o.append(k); left.discard(k); k = nx[k]
        if k == a: L.append(np.array(o))
    o = min(L, key=lambda q: V[q, 2].mean()); front = V[o, 0] > V[o, 0].mean(); s = np.argmin(np.where(front, np.abs(V[o, 1]), 9)); o = np.roll(o, -s); return o if V[o[len(o) // 4], 1] > 0 else np.roll(o[::-1], 1)


class Joined:
    """つないだ全身。V・F・uv・W・rig・fixes・group・landmarks・ring・body は Body と同じ意味。head は頭の元の点 → 全身の番号"""
    def part(s, **k): from .io import to_part; return to_part(s.V, s.F, s.uv, s.W, s.rig.names, s.fixes, (~s.body_faces).astype(int), face=s.keys, **k)
    def pose(s, D, P, f=0, fixes=True, face=None):
        from . import fix; from .rig import skin
        V = s.V.copy()
        for n, a in (fix.drive(s.rig, D[:, f:f + 1]).items() if fixes else ()): V += a[0] * s.fixes[n] if n in s.fixes else 0
        for n, a in (face or {}).items(): V += a * s.keys[n]
        return skin(V, s.W, s.rig, D, P, f)[1]


def join(b, V, F, W=None, uv=None, landmarks=None, rows=None, group="head", keys=None, inner=None, settle=0, hold=None):
    """b: Body。V・F: 頭（骨格の座標・m、面は外向き）。W: 頭の重み (点, 骨)（無ければ簡単な頭から写す）。uv: 面の角ごと (面,4,2)。
    rows: 頭の側で、縁を合わせるために動かしてよい段の数（既定は 40点なら 9、多いときは 12）。landmarks: 作り直した顔の目印（eye・mouth・nose・chin・head_center）
    keys: 表情 {名前: 頭の点の動き (点,3)}。inner: 口の中・まぶたの裏の点の印。外側の面から写さず、頭の骨だけに付けて姿勢の補正も掛けない。
    hold: 頭の骨だけに付ける点の印（あごの線から上の顔・後頭部・耳）。残り（あごの裏と首）は、首の輪からあごの線まで、面に沿ってなだらかに渡す。
          無いと、簡単な頭のいちばん近い所から写すので、あごの形が違う顔では、あごと下唇が首の骨にも付き、首を曲げたとき取り残される
    settle: 頭が b の面を張り直した物のとき、輪からこの段数までを元の面へなだらかに戻す（0 で切る）"""
    V, F, N = np.array(V, float), np.asarray(F), b.net; r = rim(V, F); n = len(r); ex = (n - topo.NECK) // 4; rows = rows or (12 if ex else 9)
    if n != topo.NECK and (n % 4 or not 1 <= ex <= 20): raise ValueError(f"頭の首の縁が {n}点です。40点か、44〜120点の4の倍数にしてください（halo.face.retopo なら a+b+c を 20、または 22〜60 の偶数）")
    A = b.V[b.ring]; nb = len(b.body); new = np.full(len(b.V), -1); new[b.body] = np.arange(nb); ra = new[b.ring]
    if ex == 0: goal = A; w = None
    else:   # 体の輪の1段上を頭の側の縁にする
        k = [("T", 13, c) for c in range(11)]; u = [("T", 14, c) for c in range(11)]; up = np.zeros((40, 3))
        for sd, sg in (("L", 1), ("R", -1)):
            p, q = [N.i(a, sd) for a in k], [N.i(a, sd) for a in u]
            for c in range(11):
                up[(sg * 2 * c) % 40] = b.V[N._edge[min(p[c], q[c]), max(p[c], q[c])]]
                if c < 10: up[(sg * (2 * c + 1)) % 40] = b.V[N._cell[frozenset((p[c], p[c + 1], q[c], q[c + 1]))]]
        h = np.zeros(20, int); h[np.floor((np.arange(ex) + .5) * 20 / ex).astype(int)] = 1; w = np.where(np.r_[h, h[::-1]], 3, 1); t = np.concatenate([c + np.arange(m) / m for c, m in enumerate(w)]); i = t.astype(int); up = A + (up - A) * STEP; goal = up[i] + (up[(i + 1) % 40] - up[i]) * (t - i)[:, None]
    # 縁を合わせ、ずれを rows 段の間で消す（膜の釣り合い。行き過ぎて重なることがない）
    m = len(V); E = np.unique(np.sort(np.concatenate([F[:, [a, (a + 1) % 4]] for a in range(4)]), 1), axis=0); G = coo_matrix((np.ones(2 * len(E)), (np.r_[E[:, 0], E[:, 1]], np.r_[E[:, 1], E[:, 0]])), (m, m)).tocsr(); d = np.full(m, 99); d[r] = 0
    for k in range(rows): z = (G @ (d <= k).astype(float) > 0) & (d == 99); d[z] = k + 1
    X = np.zeros((m, 3)); X[r] = goal - V[r]; L = diags(np.asarray(G.sum(1)).ravel()) - G; K = L.tocsr(); f = np.flatnonzero((d > 0) & (d < rows)); fx = np.flatnonzero((d == 0) | (d == 99) | (d == rows)); X[f] = splu(K[f][:, f].tocsc()).solve(-(K[f][:, fx] @ X[fx])); moved = float(np.linalg.norm(X, axis=1).max()); H = V + X; sat = 0.
    if settle:   # 張り直した面は元の面から少し浮く（0.3〜0.8mm）。輪は元の面の上なので、輪の近くだけ元の面へ戻して段を消す
        dz = np.full(m, 99); dz[r] = 0
        for k in range(settle): z = (G @ (dz <= k).astype(float) > 0) & (dz == 99); dz[z] = k + 1
        k = np.flatnonzero((dz > 0) & (dz < settle)); q = Tree(b.V, tris(b.F)[0]).near(H[k])[0] - H[k]; u = np.linalg.norm(q, axis=1) / (b.d.height * 6.5e-4); t = 1 - dz[k] / settle; Xs = np.zeros((m, 3)); Xs[k] = q * (t * t * (3 - 2 * t) * np.clip(2 - u, 0, 1))[:, None]; M_ = diags(1 / np.asarray(G.sum(1)).ravel()) @ G
        for _ in range(2): e = M_ @ Xs; k2 = k[dz[k] > 1]; Xs[k2] = .5 * Xs[k2] + .5 * e[k2]
        H = H + Xs; sat = float(np.linalg.norm(Xs, axis=1).max())
    # 番号を付け直してつなぐ
    if ex == 0: at = np.full(m, -1); at[r] = ra; o = np.flatnonzero(at < 0); at[o] = nb + np.arange(len(o)); extra, Q = np.zeros((0, 3)), np.zeros((0, 4), int); o_ = o
    else:
        at = nb + np.arange(m); o_ = np.arange(m); Q, extra, t = [], [], 0; B = at[r]; x0 = nb + m
        for c, k in enumerate(w):
            a0, a1 = ra[c], ra[(c + 1) % 40]; q = lambda j: B[(t + j) % n]; g = lambda j: goal[(t + j) % n]
            if k == 1: Q.append((a0, a1, q(1), q(0)))
            else:
                e = x0 + len(extra); P0, P1 = A[c], A[(c + 1) % 40]; extra += [P0 * .42 + g(1) * .58 + (P1 - P0) * .10, P1 * .42 + g(2) * .58 + (P0 - P1) * .10]; Q += [(a0, a1, e + 1, e), (a0, e, q(1), q(0)), (e, e + 1, q(2), q(1)), (a1, q(3), q(2), e + 1)]
            t += k
        Q, extra = np.array(Q), np.array(extra).reshape(-1, 3)
    s = Joined(); BF = new[b.F[b.body_faces]]; HF = at[F]; s.V = np.concatenate([b.V[b.body], H[o_], extra]); s.F = np.concatenate([BF, Q, HF]); s.head = at; s.body = np.arange(nb); s.body_faces = np.arange(len(s.F)) < len(BF); s.ring = ra; s.rig, s.d = b.rig, b.d; s.group = np.r_[b.group[b.body_faces], np.full(len(Q) + len(HF), group)]
    # 重みと姿勢の補正は、簡単な頭のいちばん近い所から写す
    T = tris(b.F[~b.body_faces])[0]; Y = s.V[nb:]; p, t = Tree(b.V, T).near(Y); a, e1, e2 = b.V[T[t, 0]], b.V[T[t, 1]] - b.V[T[t, 0]], b.V[T[t, 2]] - b.V[T[t, 0]]; q = p - a; d11, d12, d22, q1, q2 = ((x * y).sum(1) for x, y in ((e1, e1), (e1, e2), (e2, e2), (q, e1), (q, e2))); det = np.maximum(d11 * d22 - d12 ** 2, 1e-20); v1, v2 = np.clip((d22 * q1 - d12 * q2) / det, 0, 1), np.clip((d11 * q2 - d12 * q1) / det, 0, 1); C = np.stack([1 - v1 - v2, v1, v2], 1); M = coo_matrix((C.ravel(), (np.repeat(np.arange(len(Y)), 3), T[t].ravel())), (len(Y), len(b.V))).tocsr(); Wh = np.maximum(M @ b.W, 0)
    if inner is not None: k = np.flatnonzero(np.asarray(inner)[o_]); Wh[k] = 0; Wh[k, b.rig.i["Head"]] = 1; M = diags(np.where(np.isin(np.arange(len(Y)), k), 0., 1.)) @ M
    if W is not None: Wh[:len(o_)] = np.asarray(W, float)[o_]
    if hold is not None:
        ih, nk = b.rig.i["Head"], b.rig.i["Neck"]; row = at - nb; own = row >= 0; now = np.ones(m); now[own] = (Wh[row[own]] / np.maximum(Wh[row[own]].sum(1, keepdims=True), 1e-9))[:, ih]; now[r] = b.W[b.ring][:, ih] if ex == 0 else now[r]
        g = 1 / np.maximum(np.linalg.norm(H[E[:, 0]] - H[E[:, 1]], axis=1), 1e-5); Q_ = coo_matrix((np.r_[g, g], (np.r_[E[:, 0], E[:, 1]], np.r_[E[:, 1], E[:, 0]])), (m, m)).tocsr(); Lp = (diags(np.asarray(Q_.sum(1)).ravel()) - Q_).tocsr(); up = np.asarray(hold, bool) | (np.asarray(inner, bool) if inner is not None else False)
        fx = up.copy(); fx[r] = True; a = np.where(up, 1., now); a[r] = now[r]; k = np.flatnonzero(~fx); kf = np.flatnonzero(fx); a[k] = splu(Lp[k][:, k].tocsc()).solve(-(Lp[k][:, kf] @ a[kf])); j = np.flatnonzero(own); q = row[j]; w_ = Wh[q] / np.maximum(Wh[q].sum(1, keepdims=True), 1e-9); rest = 1 - w_[:, ih]; w_ = np.where((rest > 1e-6)[:, None], w_ * ((1 - a[j]) / np.maximum(rest, 1e-6))[:, None], 0.); w_[:, ih] = a[j]; w_[:, nk] += np.maximum(1 - w_.sum(1), 0); Wh[q] = w_
    th = np.sort(Wh, 1)[:, -5][:, None]; Wh = np.where(Wh > np.maximum(th + 1e-9, 1e-3), Wh, 0); s.W = np.concatenate([b.W[b.body], Wh / Wh.sum(1, keepdims=True)]); s.fixes = {k: np.concatenate([v[b.body], M @ v]) for k, v in b.fixes.items()}
    s.keys = {}
    for n_, q in (keys or {}).items(): s.keys[n_] = np.zeros_like(s.V); s.keys[n_][at] = q
    s.uv = np.concatenate([b.uv[b.body_faces], np.zeros((len(Q), 4, 2)), np.zeros((len(HF), 4, 2)) if uv is None else np.asarray(uv, float)]); s.face_marks = dict(b.face_marks); s.landmarks = b.landmarks | {k: np.asarray(v, float) for k, v in (landmarks or {}).items()}; s.height = float(s.V[:, 2].max()); s.report = dict(首の縁の点=n, 間の段=bool(ex), 縁を動かした最大mm=round(moved * 1000, 2), 元の面へ戻した最大mm=round(sat * 1000, 2)); return s


def join_face(b, h, **k):
    """halo.face.head が返した顔のある頭（blank.Head）を、表情ごとつなぐ"""
    c = np.zeros(len(h.V), bool); c[h.F[h.patch >= 10]] = True; c[h.F[h.patch < 10]] = False; up = np.zeros(len(h.V), bool); up[h.F[h.patch < UNDER]] = True; return join(b, h.V, h.F, keys=h.keys, inner=c, **{"settle": 12, "hold": up} | k)
