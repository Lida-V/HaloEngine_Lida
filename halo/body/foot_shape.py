# Copyright (c) 2026 Lida
"""足の立体。かかとの骨・足首の骨・甲の骨・5本の指の骨（指の骨は14本）に肉を付けた、なめらかな1つのかたまりとして面を決める。
骨を動かせば、かかとは丸いまま動き、腱は張り、指は1本ずつ自分の関節で曲がる。立ち姿も、曲げた姿（halo/body/foot_bend.py）も、同じかたまりから作る。

座標は左足の cm：X かかとの後ろの端から前へ、Y 足の真ん中から外（小指の側）へ、Z 床から上へ。大きさは長さ 22.2cm の足で書き、体に合わせて伸び縮みさせる。
指の長さは人の実測に合わせてある（親指を1として 2番目.73・3番目.58・4番目.50・小指.43。足の裏の付け根のしわから先まで。成人女性の計測 PMC4995814）。
親指の付け根の関節は、かかとから 73%（同 MDPI 2617-8699/9/3/133 の ball length 178/245mm）。小指の付け根 64% は、参考シートからの見積もり【仮】"""
import numpy as np

LONG = 22.2                       # ここに書いた寸法の足の長さ cm
S, F = "shin", "foot"
TOES = ("t1", "t2", "t3", "t4", "t5")
# 指の関節（付け根・第2・第1・指先の球の中心）と、そこの太さ（半径）。親指は関節が1つ少ないので、第2と第1の間に置いた点は曲げない
JOINT = {"t1": [(16.2, -2.50, 1.50), (18.95, -2.76, 1.14), (20.10, -2.76, .93), (21.06, -2.74, .86)],
         "t2": [(16.75, -.64, 1.80), (18.95, -.80, 1.60), (20.25, -.83, 1.06), (21.14, -.83, .68)],
         "t3": [(16.35, .72, 1.64), (18.35, .72, 1.48), (19.52, .71, 1.00), (20.36, .70, .65)],
         "t4": [(15.35, 2.00, 1.44), (17.20, 2.12, 1.34), (18.36, 2.14, .93), (19.20, 2.12, .62)],
         "t5": [(14.15, 3.12, 1.18), (15.90, 3.42, 1.36), (16.92, 3.50, 1.14), (17.82, 3.46, .61)]}
THICK = {"t1": (1.12, .95, 1.03, 1.10), "t2": (.80, .60, .60, .74), "t3": (.78, .57, .57, .70), "t4": (.76, .55, .55, .67), "t5": (.80, .57, .55, .66)}
FLAT = {"t1": .84, "t2": .97, "t3": .97, "t4": .97, "t5": .97}      # 指の厚み ÷ 幅
# かたまり：(端A, 端Aの骨, 半径A, 端B, 端Bの骨, 半径B, 縦の倍率, 横の倍率)。倍率は、その向きの厚みを太さの何倍にするか
SHIN = [((5.30, .28, 15.), S, 2.25, (5.35, .16, 8.6), S, 1.88, 1., 1.),                        # すねの骨と前の肉
        ((3.45, .22, 15.), S, 1.05, (3.20, .10, 9.2), S, .76, 1., 1.05),                      # アキレス腱（すねの側）
        ((5.35, -.90, 10.6), S, .80, (5.20, -2.02, 7.95), S, .72, 1., 1.),                   # 内くるぶし（前寄りで高い）
        ((4.60, 1.10, 11.0), S, .76, (4.25, 2.38, 7.10), S, .66, 1., 1.)]                      # 外くるぶし（後ろ寄りで低い）
TENDON = [((3.20, .10, 9.2), S, .76, (2.70, .02, 5.6), "h", 1.22, 1., 1.),
          ((5.55, .20, 9.3), S, 1.22, (8.20, -.25, 5.85), F, 1.28, 1., 1.12),                      # すねの前から甲へ渡るなだらかな面
          ((5.20, .13, 8.2), S, 1.78, (4.80, .12, 5.2), F, 1.95, 1., 1.06)]                       # くるぶしの間〜下の厚み
FOOT = [((2.72, 0., 2.72), "h", 2.50, (3.65, .05, 4.9), "h", 2.08, 1., 1.),                        # かかとの骨と、下の厚い肉
        ((2.85, 0., 2.62), "h", 2.40, (6.60, .25, 2.80), F, 1.95, 1., 1.02),                     # かかとから足の裏へ
        ((6.60, .25, 2.80), F, 1.95, (11.0, .45, 2.46), "a", 1.58, 1., 1.06),
        ((5.2, .05, 6.2), F, 1.90, (7.7, -.30, 5.30), F, 1.78, 1., 1.05),                      # 足首の前（距骨）
        ((7.7, -.70, 5.20), F, 1.75, (12.2, -1.40, 3.12), F, 1.28, 1., 1.05),                  # 甲：1番目の骨（峰）
        ((12.2, -1.40, 3.12), F, 1.28, (16.2, -2.42, 1.62), F, 1.04, 1., 1.),
        ((7.6, -.1, 4.8), F, 1.72, (16.75, -.64, 1.85), F, .88, 1., 1.),                       # 2番目
        ((7.6, .65, 4.2), F, 1.66, (16.35, .72, 1.68), "m3", .86, 1., 1.),                        # 3番目
        ((6.6, 1.10, 4.4), F, 1.55, (15.35, 2.00, 1.46), "m4", .84, 1., 1.),                      # 4番目
        ((6.0, 1.00, 3.3), F, 1.55, (10.4, 2.20, 2.06), "a", 1.36, 1., 1.),                      # 外の縁（床に着く）
        ((4.4, .62, 2.12), "h", 1.72, (10.2, 2.00, 2.00), "a", 1.34, 1., 1.),                       # 外の縁の底（かかとから小指の付け根まで床に着く）
        ((10.4, 2.20, 2.00), "a", 1.30, (14.15, 2.96, 1.26), "m5", .90, 1., 1.),                   # 5番目
        ((5.0, -.78, 4.6), F, 1.50, (9.4, -1.42, 3.75), F, 1.36, 1., 1.),                      # 内くるぶしの下〜舟状骨
        ((6.2, -.62, 3.25), F, 1.62, (10.8, -1.30, 3.05), "a", 1.40, 1., 1.),                    # 土踏まずの内の縁（床から浮く）
        ((10.8, -1.30, 3.05), "a", 1.40, (14.6, -2.05, 1.68), F, 1.12, 1., 1.),
        ((13.7, -1.88, 1.46), F, 1.12, (15.8, -2.32, 1.32), F, 1.12, .97, 1.),                 # 親指の付け根のふくらみ（母趾球）
        ((13.4, -.10, 1.46), F, 1.12, (16.3, -.30, 1.20), F, .92, .97, 1.),                    # 真ん中のふくらみ
        ((12.8, 1.25, 1.42), F, 1.12, (15.9, 1.18, 1.16), "m3", .88, .97, 1.),
        ((13.6, 2.00, 1.36), "m4", 1.02, (15.30, 2.10, 1.10), "m4", .84, .97, 1.),
        ((11.4, 2.32, 1.62), F, 1.08, (14.3, 2.86, 1.12), "m5", .88, .97, 1.)]                   # 小指の付け根のふくらみ
# 足の裏のふくらみの先：指の付け根のしわまで続く薄い肉。先の端は指の骨に付く
ROOT = [((15.8, -2.32, 1.30), F, 1.06, (17.52, -2.66, .98), "t1.1", .82, .95, 1.),
        ((16.6, -.35, 1.10), F, .88, (18.12, -.74, .78), "t2.1", .62, .95, 1.08),
        ((16.2, 1.15, 1.06), "m3", .84, (18.08, .72, .76), "t3.1", .60, .95, 1.08),
        ((15.60, 2.10, 1.00), "m4", .80, (17.45, 2.10, .74), "t4.1", .56, .95, 1.08),
        ((14.3, 2.86, 1.02), "m5", .86, (16.15, 3.26, .86), "t5.1", .70, .95, 1.)]
K_BODY, K_JOIN, K_TOE, K_WEB, K_GAP = .46, .55, .15, .27, .03      # つなぎ目のやわらかさ cm
RISE = 9.6, 12.1                   # 腱の張り出しを、すねの輪（高さ 12.1cm）へなじませる高さ
FLOOR = .32                       # 床に着く縁の丸み
BACK = 1.1, -.5                    # 後ろの縁とみなす所：指の付け根の線から後ろへ、全部 cm・効き始め cm


def lse(d, g, k, axis=0):
    """なめらかな合併（遠さ d と、その傾き g）。どれか1つの近くではその面、並んだ所は少しふくらんでつながる"""
    m = d.min(axis); w = np.exp(-(d - m) / k); q = w.sum(axis); return m - k * np.log(q), np.einsum("cn,cnk->nk", w / q, g)


def cut(d, g, z, n=(0, 0, 1.), k=FLOOR):
    """平らな面から下を、縁に丸みを付けて切る。z: 面からの高さ、n: 面の上の向き"""
    a = -np.asarray(z); h = np.clip(.5 + .5 * (d - a) / k, 0, 1); return a + (d - a) * h + k * h * (1 - h), g * h[:, None] - np.asarray(n, float) * (1 - h)[:, None]


class Pose:
    """骨の動き。{骨: (回す行列, 動かす量)} で、点 x は R x + t へ動く。書かない骨は動かない（かかと h・土踏まず a・中足骨 m1〜m5 は、書かなければ足の骨と一緒に動く）。
    flat: 足の裏・指の腹をつぶす平らな面 [(骨, 効かせる所, 強さ[, 後ろの縁の丸み cm])]。効かせる所は "heel"（かかと）・"ball"（指の付け根のふくらみ）・"toes"（指）・"all"
    more: この姿勢だけで張る腱や皮膚のかたまり"""
    def __init__(s, move=None, flat=((F, "all", 1.),), more=()): s.m = dict(move or {}); s.flat, s.more = flat, list(more)
    def of(s, bone): return s.m.get(bone) or (s.m.get(F) if bone[0] in "mha" else None) or (np.eye(3), np.zeros(3))
    def point(s, x, bone): R, t = s.of(bone); return np.asarray(x, float) @ np.asarray(R).T + t
    def way(s, v, bone): return np.asarray(v, float) @ np.asarray(s.of(bone)[0]).T
    def height(s, x, bone): R, t = s.of(bone); R = np.asarray(R); return (x - t) @ R[:, 2], R[:, 2]


class Foot:
    """かたまりの面。u は大きさ（足の長さ ÷ LONG）、wide は横幅の倍率。leg は、すねの輪とのつながり（Leg）"""
    def __init__(s, u=1., wide=1., shin=None, more=(), leg=None):
        s.u, s.wide, s.leg = u, wide, leg; s.shin = SHIN if shin is None else shin; s.more = list(more); s.g = np.array([1., wide, 1.])

    def lumps(s, group, pose):
        """かたまりの列 → 測るための配列"""
        A = np.array([pose.point(np.array(q[0]) * s.g, q[1]) for q in group]); B = np.array([pose.point(np.array(q[3]) * s.g, q[4]) for q in group]); ra, rb, hz, hy = (np.array([q[k] for q in group], float) for k in (2, 5, 6, 7)); up, side = (np.array([(pose.way(v, q[1]) + pose.way(v, q[4])) / 2 for q in group]) for v in ([0, 0, 1.], [0, 1., 0])); M = np.eye(3) + (1 / hz - 1)[:, None, None] * up[:, :, None] * up[:, None] + (1 / hy - 1)[:, None, None] * side[:, :, None] * side[:, None]; return A, B - A, ra, rb - ra, M

    @staticmethod
    def far(P, q):
        """点 P (n,3) から、かたまりごとの面までの遠さ (かたまり, n) と傾き。中は負"""
        A, d, ra, dr, M = q; L = np.maximum((d * d).sum(1), 1e-9); v = P[None] - A[:, None]; h0 = np.einsum("cnk,ck->cn", v, d) / L[:, None]; h = np.clip(h0, 0, 1); o = np.einsum("cnk,cjk->cnj", v - h[..., None] * d[:, None], M); n = np.maximum(np.linalg.norm(o, axis=2), 1e-9); e = np.einsum("cnj,cjk->cnk", o / n[..., None], M); on = ((h0 > 0) & (h0 < 1)) / L[:, None]; e = e - (on * (np.einsum("cnk,ck->cn", e, d) + dr[:, None]))[..., None] * d[:, None]; return n - (ra[:, None] + h * dr[:, None]), e

    def toe(s, n):
        """指1本のかたまり（骨の名前は t1.1・t1.2・t1.3）"""
        J, r, f = JOINT[n], THICK[n], FLAT[n]; return [(J[k], f"{n}.{k + 1}", r[k], J[k + 1], f"{n}.{k + 1}", r[k + 1], f, 1.) for k in range(3)]

    def ready(s, pose=None):
        """姿勢を決める。同じ姿勢で何度も測るときの準備"""
        s.at = pose = pose or Pose(); s.q = {"body": s.lumps(FOOT + ROOT + s.more, pose), "leg": s.lumps(s.shin + TENDON, pose), "more": s.lumps(pose.more, pose) if pose.more else None, **{n: s.lumps(s.toe(n), pose) for n in TOES}}; return s

    def webs(s):
        """となりの指との股の前後の位置 cm（4か所）。立ち姿の立体から測る"""
        out = []; q = Foot(1., s.wide, s.shin, s.more).ready()
        for a, b in zip(TOES, TOES[1:]):
            x = np.linspace(14.5, min(JOINT[a][3][0], JOINT[b][3][0]) - .6, 111); A, B = (np.stack([np.interp(x, np.array(JOINT[n])[:, 0], v) for v in (*np.array(JOINT[n]).T[1:], THICK[n])], 1) for n in (a, b)); f = A[:, 2:] / (A[:, 2:] + B[:, 2:]); P = np.c_[x, A[:, :2] * (1 - f) + B[:, :2] * f] * s.g; out.append(x[np.flatnonzero(q(P)[0] < -.06).max()])
        return np.array(out)

    def one(s, P, n): return lse(*s.far(np.asarray(P, float) / s.u, s.q[n]), K_TOE)

    def __call__(s, P, own=None, w=None, floor=None, front=None):
        """面までの遠さ cm（中は負）と、外の向き。own: 点ごとの指の番号（0 は足、1〜5 は指）、w: 隣の指を数えない割合。floor: 点ごとの、床でつぶす割合"""
        X = np.asarray(P, float) / s.u; b = [lse(*s.far(X, s.q[k]), K_BODY) for k in ("body", "leg")]; b = lse(np.stack([b[0][0], b[1][0]]), np.stack([b[0][1], b[1][1]]), K_JOIN); T = []
        if s.q["more"] is not None:      # 張った腱と皮膚。すねの輪に近づくほど、もとの形へ沈める
            m = s.far(X, s.q["more"]); t = np.clip((X[:, 2] - RISE[0]) / (RISE[1] - RISE[0]), 0, 1); m = lse(m[0] + 1.5 * t * t, m[1], K_BODY); b = lse(np.stack([b[0], m[0]]), np.stack([b[1], m[1]]), K_JOIN)
        f = np.arange(len(X)) if front is None else np.flatnonzero(front); Y = X[f]; c = b[0][f], b[1][f]
        for n in TOES: q = lse(*s.far(Y, s.q[n]), K_TOE); T.append(lse(np.stack([c[0], q[0]]), np.stack([c[1], q[1]]), K_WEB))      # 指は足とだけなだらかにつなぎ、指どうしはつながない
        T = np.stack([q[0] for q in T]), np.stack([q[1] for q in T]); d, g = b[0] - K_GAP * np.log(5), b[1].copy(); e, h = lse(*T, K_GAP)
        if own is not None:
            i = np.flatnonzero(own[f] > 0); o, u = own[f][i], w[f][i]; e[i] = e[i] * (1 - u) + T[0][o - 1, i] * u; h[i] = h[i] * (1 - u)[:, None] + T[1][o - 1, i] * u[:, None]
        d[f], g[f] = e, h
        if s.leg is not None: d = d - s.leg(X, s.at)
        if floor is not None:
            for bone, where, much, *soft in s.at.flat:
                on = floor * much
                if where in ("heel", "ball"): R, t = s.at.of(F); q = np.clip(((X - t) @ np.asarray(R)[:, 0] - 7.) / 4, 0, 1); q = q * q * (3 - 2 * q); on = on * (q if where == "ball" else 1 - q) * (1. if own is None else own == 0)
                elif where == "toes" and own is not None: on = on * (own > 0)
                q, e = cut(d, g, *s.at.height(X, bone), k=FLOOR + (soft[0] - FLOOR) * s.behind(X) if soft else FLOOR); d, g = d * (1 - on) + q * on, g * (1 - on)[:, None] + e * on[:, None]
        return d * s.u, g

    def behind(s, X):
        """指の付け根の線（親指から小指へ斜め）より後ろで 1、付け根の広い面と指で 0"""
        R, t = s.at.of(F); q = (X - t) @ np.asarray(R); a, b = (np.array(JOINT[n][0])[:2] for n in ("t1", "t5")); x = q[:, 0] - a[0] - (b[0] - a[0]) / (b[1] - a[1]) * (q[:, 1] / s.g[1] - a[1]); v = np.clip((x + BACK[0]) / (BACK[0] - BACK[1]), 0, 1); return 1 - v * v * (3 - 2 * v)

    def fix(s, P, times=6, step=.9, most=.6, **k):
        """点を面の上へ動かす → (点, 外の向き)"""
        P = np.array(P, float)
        for _ in range(times): d, g = s(P, **k); P -= np.clip(step * d / np.maximum((g * g).sum(1), .05), -most, most)[:, None] * g
        return P, g / np.maximum(np.linalg.norm(g, axis=1), 1e-12)[:, None]


class Leg:
    """すねの輪（体に元からある点）へ、足首のかたまりをなめらかにつなぐ。輪と、そのすぐ上の輪でのずれを角度の表にして、位置と傾きを合わせ、下へ行くほど0にする"""
    def __init__(s, foot, ring, above=None, down=4.2):
        s.c = (ring.max(0) + ring.min(0)) / 2; s.top, s.low = ring[:, 2].mean(), ring[:, 2].mean() - down; a = np.arctan2(ring[:, 1] - s.c[1], ring[:, 0] - s.c[0]); o = np.argsort(a); far = lambda X: foot(X * foot.u)[0] / foot.u; d = far(ring); k = 0 * d if above is None else (far(above) - d) / np.maximum(above[:, 2] - ring[:, 2], .1); s.a = np.r_[a[o] - 2 * np.pi, a[o], a[o] + 2 * np.pi]; s.d, s.k = np.tile(d[o], 3), np.tile(k[o], 3) * down
    def __call__(s, X, pose):
        R, t = pose.m.get(S, (np.eye(3), np.zeros(3))); X = (X - t) @ np.asarray(R); f = np.clip((X[:, 2] - s.low) / (s.top - s.low), 0, 1); a = np.arctan2(X[:, 1] - s.c[1], X[:, 0] - s.c[0]); return np.interp(a, s.a, s.d) * f * f * (3 - 2 * f) + np.interp(a, s.a, s.k) * f * f * (f - 1)


# ── 網目：箱を組んだ形の四角の流れ。すね（48列）→ くるぶし → かかとを囲む輪 → 甲と足の裏（16列）→ 指1本ずつの輪

WIDTH, DEPTH, HIGH = 20, 4, 8                                  # 横・前後（すねの下）・縦の列の数
SPAN = ((0, 4), (5, 8), (9, 12), (13, 16), (17, 20))              # 指ごとの列。間の1列が水かき


def grid_normals(X, F):
    """四角の網目から、点ごとの外の向き"""
    n = np.cross(X[F[:, 2]] - X[F[:, 0]], X[F[:, 3]] - X[F[:, 1]]); N = np.zeros_like(X)
    for k in range(4): np.add.at(N, F[:, k], n)
    return N / np.maximum(np.linalg.norm(N, axis=1), 1e-12)[:, None]


WEB = (0, 4.5, 8.5, 12.5, 16.5, 20), (18.0, 18.35, 18.35, 17.85, 16.75, 16.2)      # 指の股の前後の位置（列ごと）


class Net:
    """rows: すねの下の段の数、fore: 足首の前から指の股までの段の数、toe: 指ごとの段の数"""
    def __init__(s, rows=5, fore=22, toe=(13, 13, 12, 12, 11)):
        s.rows, s.fore, s.toe, s.edge = rows, fore, toe, None; s.key, s.at, s.F, s.kind = {}, [], [], []; D, W, H, A = DEPTH, WIDTH, HIGH, DEPTH + fore; s.A = A
        def quad(p, kind):
            s.F.append([s.v(k) for k in p]); s.kind.append(kind)
        for e in range(H, H + rows):      # すね：前・外・後ろ・内
            for c in range(W): quad([(D, c, e), (D, c + 1, e), (D, c + 1, e + 1), (D, c, e + 1)], 0); quad([(0, c + 1, e), (0, c, e), (0, c, e + 1), (0, c + 1, e + 1)], 0)
            for a in range(D): quad([(a + 1, W, e), (a, W, e), (a, W, e + 1), (a + 1, W, e + 1)], 0); quad([(a, 0, e), (a + 1, 0, e), (a + 1, 0, e + 1), (a, 0, e + 1)], 0)
        for e in range(H):
            for c in range(W): quad([(0, c + 1, e), (0, c, e), (0, c, e + 1), (0, c + 1, e + 1)], 0)      # かかとの後ろ
            for a in range(A): quad([(a + 1, W, e), (a, W, e), (a, W, e + 1), (a + 1, W, e + 1)], 0); quad([(a, 0, e), (a + 1, 0, e), (a + 1, 0, e + 1), (a, 0, e + 1)], 0)      # 足の横
        for a in range(A):
            for c in range(W):
                quad([(a, c, 0), (a, c + 1, 0), (a + 1, c + 1, 0), (a + 1, c, 0)], 0)                      # 足の裏
                if a >= D: quad([(a, c, H), (a + 1, c, H), (a + 1, c + 1, H), (a, c + 1, H)], 0)          # 甲
        for (_, lo), (hi, _) in zip(SPAN, SPAN[1:]):      # 水かき
            for c in range(lo, hi):
                for e in range(H): quad([(A, c, e), (A, c + 1, e), (A, c + 1, e + 1), (A, c, e + 1)], 0)
        for t, ((lo, hi), n) in enumerate(zip(SPAN, toe), 1):
            q = lambda a, c, e: (a, c, e, t) if a > A else (a, c, e)
            for a in range(A, A + n):
                for c in range(lo, hi): quad([q(a, c, 0), q(a, c + 1, 0), q(a + 1, c + 1, 0), q(a + 1, c, 0)], t); quad([q(a, c, H), q(a + 1, c, H), q(a + 1, c + 1, H), q(a, c + 1, H)], t)
                for e in range(H): quad([q(a, lo, e), q(a + 1, lo, e), q(a + 1, lo, e + 1), q(a, lo, e + 1)], t); quad([q(a + 1, hi, e), q(a, hi, e), q(a, hi, e + 1), q(a + 1, hi, e + 1)], t)
            for c in range(lo, hi):
                for e in range(H): quad([q(A + n, c, e), q(A + n, c + 1, e), q(A + n, c + 1, e + 1), q(A + n, c, e + 1)], t)      # 指先のふた
        s.F, s.kind = np.array(s.F), np.array(s.kind); s.K = np.array([(*k, 0)[:4] for k in s.at]); e = np.concatenate([s.F[:, [0, 1]], s.F[:, [1, 2]], s.F[:, [2, 3]], s.F[:, [3, 0]]]); s.E = np.unique(np.sort(e, 1), axis=0)

    def v(s, k):
        if k not in s.key: s.key[k] = len(s.at); s.at.append(k)
        return s.key[k]

    def ring(s):
        """すねの上の端の輪（48点）。前の内側の角から、外・後ろ・内へ回る"""
        D, W, e = DEPTH, WIDTH, HIGH + s.rows; return np.array([s.key[k] for k in [*((D, c, e) for c in range(W)), *((D - a, W, e) for a in range(D)), *((0, W - c, e) for c in range(W)), *((a, 0, e) for a in range(D))]])

    def start(s, foot, top):
        """箱の形を、足のだいたいの形へ置く。top は上の端の輪の点（48,3）cm"""
        a, c, e, t = s.K.T.astype(float); D, W, H, A = DEPTH, WIDTH, HIGH, s.A; w = c / W * 2 - 1; g = foot.u; X = np.zeros((len(s.K), 3)); web = np.interp(c, WEB[0], WEB[1])
        fr = np.clip((a - D) / (A - D), 0, 1); back = np.clip(a / D, 0, 1); hz = np.clip(e / H, 0, 1)
        x = np.where(a <= D, .3 + back * 6.2, 6.5 + (web - 6.5) * fr); mid = np.interp(x, [0, 5, 10, 16, 18], [0, 0, .1, .3, .1]); half = np.interp(x, [0, 1, 3, 7, 11, 14.5, 17, 18.2], [1.6, 2.3, 2.6, 2.9, 3.4, 3.9, 3.7, 3.4]); tall = np.interp(x, [0, 7.5, 10, 12, 14, 16, 18], [6.5, 6.6, 5.2, 4.1, 3.2, 2.7, 2.]); X = np.stack([x, mid + w * half, hz * tall], 1)
        m = e > H; ring = s.ring(); k = {tuple(s.K[i][:2]): j for j, i in enumerate(ring)}; T = np.asarray(top, float) / g
        for i in np.flatnonzero(m | ((e == H) & (a <= D) & ((a == 0) | (a == D) | (c == 0) | (c == W)))):
            j = k[tuple(s.K[i][:2])]; X[i] = X[i] * (1 - (e[i] - H) / s.rows) * [1, 1, 0] + T[j] * [1, 1, 0] * ((e[i] - H) / s.rows) + [0, 0, 6.6 + (T[j, 2] - 6.6) * (e[i] - H) / s.rows]
        for n, (lo, hi), rows in zip(range(1, 6), SPAN, s.toe):
            J = np.array(JOINT[TOES[n - 1]]); r = np.array(THICK[TOES[n - 1]]); i = np.flatnonzero(t == n); f = (a[i] - A) / rows; tip = J[3, 0] + r[3] * .8; x0 = np.interp((lo + hi) / 2, WEB[0], WEB[1]); x = x0 + (tip - x0) * f; y, z, q = (np.interp(x, J[:, 0], v) for v in (J[:, 1], J[:, 2], r)); u, v = (c[i] - (lo + hi) / 2) / ((hi - lo) / 2), e[i] / H * 2 - 1; q = q * (1 - .45 * np.maximum(f - .8, 0) / .2); X[i] = np.stack([x, y + u * q * .85, z + v * q * .85], 1)
        return X * g

    def toes(s, foot):
        """指の輪を、骨の軸から外へ向けて並べる → (点の番号, 位置 cm, 外の向き)。曲げた姿でも同じ輪になる"""
        idx, C, V, own, lim = [], [], [], [], []; g = foot.g; Js = [(np.array(JOINT[n]), np.array(THICK[n])) for n in TOES]
        def mid(k, x): (a, ra), (b, rb) = Js[k], Js[k + 1]; p, q, u, v = np.interp(x, a[:, 0], a[:, 1]), np.interp(x, b[:, 0], b[:, 1]), np.interp(x, a[:, 0], ra), np.interp(x, b[:, 0], rb); return p + (q - p) * u / (u + v)      # 隣の指との真ん中
        for t, ((lo, hi), rows) in enumerate(zip(SPAN, s.toe), 1):
            n = TOES[t - 1]; i = np.flatnonzero((s.K[:, 3] == t) & (s.K[:, 0] > s.A)); J = np.array(JOINT[n]) * g; r3 = THICK[n][3]; a, c, e = s.K[i, :3].T.astype(float); u, v = (c - (lo + hi) / 2) / ((hi - lo) / 2), e / HIGH * 2 - 1; rho = np.maximum(np.abs(u), np.abs(v)); th = np.arctan2(v, u); last = a - s.A - (rows - 2); f = np.minimum((a - s.A) / (rows - 2.), 1.); e_ = e.astype(int); L = s.edge[t - 2][e_] if t > 1 else None; R = s.edge[t - 1][e_] if t < 5 else None; L = R - .35 if L is None else L; R = L - .5 if R is None else R; web = L + (R - L) * (c - lo) / (hi - lo)
            x = web + (J[3, 0] - web) * f; phi = np.radians(np.where(last >= 2, 46 * rho, 90 - 22 * np.clip(last, 0, 1))); k = np.clip(np.searchsorted(J[1:3, 0], x), 0, 2); P = np.stack([x, *(np.interp(x, J[:, 0], J[:, q]) for q in (1, 2))], 1); ax = J[k + 1] - J[k]; ax /= np.linalg.norm(ax, axis=1)[:, None]; side = np.cross([0, 0, 1.], ax); side /= np.linalg.norm(side, axis=1)[:, None]; up = np.cross(ax, side); d = ax * np.cos(phi)[:, None] + (side * np.cos(th)[:, None] + up * np.sin(th)[:, None]) * np.sin(phi)[:, None]
            m = np.zeros((3, len(x))); q = [np.clip((x - J[b, 0]) / .7 + .5, 0, 1) for b in (1, 2)]; m[2] = q[1]; m[1] = q[0] * (1 - q[1]); m[0] = 1 - m[1] - m[2]; idx.append(i); C.append(sum(m[b][:, None] * foot.at.point(P, f"{n}.{b + 1}") for b in range(3))); w = sum(m[b][:, None] * foot.at.way(d, f"{n}.{b + 1}") for b in range(3)); V.append(w / np.linalg.norm(w, axis=1)[:, None]); own.append(np.full(len(i), t)); z = np.full(len(i), 1.35 * max(THICK[n]))
            for k_, sg in ((t - 2, -1.), (t - 1, 1.)):
                if 0 <= k_ < 4: y = d[:, 1] * sg; near = y > .05; z[near] = np.minimum(z[near], np.maximum(((mid(k_, x) * g[1] - P[:, 1]) * sg - .03)[near] / y[near], .15))
            lim.append(z)
        i, C, V, own = np.concatenate(idx), np.concatenate(C) * foot.u, np.concatenate(V), np.concatenate(own); h = np.full(len(i), .5 * foot.u); one = np.ones(len(i))
        top = np.concatenate(lim) * foot.u
        for _ in range(16): d, g = foot(C + h[:, None] * V, own=own, w=one, floor=s.on[i]); h = np.clip(h - np.clip(d / np.maximum((g * V).sum(1), .35), -.25, .25), .15, top)
        d, g = foot(C + h[:, None] * V, own=own, w=one, floor=s.on[i]); ok = (np.abs(d) < .02 * foot.u) & ((g * V).sum(1) > .3) | (h >= top - 1e-6) & (top < 1.1 * np.array([max(r) for _, r in Js])[own - 1] * foot.u); return i, C + h[:, None] * V, ok      # 股の近くで足の面へ流れる点は、あとのならしに任せる

    def webs(s, foot):
        """指の股：となりの指との間の面を、足の裏から甲へ渡る帯として並べる → (点の番号, 位置 cm)"""
        wx, idx, C, V = foot.webs(), [], [], []; E_, W_, X_ = [], [], []; R = lambda v, f, a, b: .4 * f(v, F) + .3 * f(v, a) + .3 * f(v, b)
        for k, (x, a, b) in enumerate(zip(wx, TOES, TOES[1:])):
            lo, hi = SPAN[k][1], SPAN[k + 1][0]; i = np.flatnonzero((s.K[:, 0] == s.A) & (s.K[:, 3] == 0) & ((s.K[:, 1] == lo) | (s.K[:, 1] == hi))); ja, jb = np.array(JOINT[a]), np.array(JOINT[b]); q = [[np.interp(x, j[:, 0], v) for v in (j[:, 1], j[:, 2], THICK[n])] for j, n in ((ja, a), (jb, b))]; f = q[0][2] / (q[0][2] + q[1][2]); y, z = (q[0][m] * (1 - f) + q[1][m] * f for m in (0, 1)); c, e = s.K[i, 1], s.K[i, 2]; ph = np.radians(-78 + 156 * e / HIGH)
            E_.append(e.astype(int)); W_.append(np.full(len(i), k)); X_.append(np.full(len(i), x - .75)); P = np.stack([np.full(len(i), x - .75), np.where(c == lo, y - .045, y + .045), np.full(len(i), z - .12)], 1) * foot.g; d = np.stack([np.cos(ph), 0 * ph, np.sin(ph)], 1); idx.append(i); C.append(R(P, foot.at.point, a + ".1", b + ".1")); V.append(R(d, foot.at.way, a + ".1", b + ".1"))
        i, C, V = np.concatenate(idx), np.concatenate(C) * foot.u, np.concatenate(V); V /= np.linalg.norm(V, axis=1)[:, None]; h = np.zeros(len(i))
        for _ in range(26): h = np.clip(h - .9 * foot(C + h[:, None] * V, floor=s.on[i])[0], -1.3 * foot.u, 2.2 * foot.u)
        e, k, ph = np.concatenate(E_), np.concatenate(W_), np.radians(-78 + 156 * np.concatenate(E_) / HIGH); g = np.zeros((4, HIGH + 1)); np.add.at(g, (k, e), np.minimum(h, 1.15 * foot.u / np.cos(ph)) / 2)      # 指どうしが触れる所では、股の帯は間で止める。両わきと上下をそろえる
        for _ in range(2): g[:, 1:-1] = (g[:, :-2] + 2 * g[:, 1:-1] + g[:, 2:]) / 4
        h = g[k, e]
        if s.edge is None: s.edge = np.zeros((4, HIGH + 1)); s.edge[k, e] = np.concatenate(X_) + h / foot.u * np.cos(ph)      # 立ち姿での股の前後の位置（足の座標）。指の輪は、ここから始める
        return i, C + h[:, None] * V

    def seams(s, foot, X, done):
        """股のすぐ横の段：股の帯と、指の輪の初めの段の間を、順に並べて自分の指の面へ載せる → (点の番号, 位置 cm)。done: もう置いた点の印"""
        I, P, O = [], [], []; rows = 0
        for t, ((lo, hi), n) in enumerate(zip(SPAN, s.toe), 1):
            for c in ([hi] if t < 5 else []) + ([lo] if t > 1 else []):
                for e in range(HIGH + 1):
                    j = [s.key[s.A, c, e]] + [s.key[s.A + r, c, e, t] for r in range(1, n + 1)]; r = next((r for r in range(1, n + 1) if done[j[r]] and (r == n or done[j[r + 1]])), n); f = np.arange(1, r) / r; 
                    if r > 1: I += j[1:r]; P.append(X[j[0]] * (1 - f)[:, None] + X[j[r]] * f[:, None]); O += [t] * (r - 1)
        if not I: return np.zeros(0, int), np.zeros((0, 3))
        I, P, O = np.array(I), np.concatenate(P), np.array(O); return I, foot.fix(P, 5, most=.15, own=O, w=np.ones(len(O)), floor=s.on[I])[0]

    def folded(s, X, least=.15):
        """裏返った・折れ重なった四角の印（面の向きが、角の点の向きと合わない）"""
        n = np.cross(X[s.F[:, 2]] - X[s.F[:, 0]], X[s.F[:, 3]] - X[s.F[:, 1]]); N = grid_normals(X, s.F); return ((n / np.maximum(np.linalg.norm(n, axis=1), 1e-12)[:, None])[:, None] * N[s.F]).sum(2).min(1) < least

    def tidy(s, X, times=60):
        """折れた四角の点だけを、隣の平均へ寄せてほどく。指の股の奥の、狭い所だけが動く"""
        from scipy.sparse import coo_matrix, diags
        n = len(X); i, j = s.E.T; A = coo_matrix((np.ones(2 * len(i)), (np.r_[i, j], np.r_[j, i])), (n, n)).tocsr(); M = diags(1 / np.asarray(A.sum(1)).ravel()) @ A; keep = np.ones(n, bool); keep[s.ring()] = False; X = X.copy()
        for t in range(times):
            b = s.folded(X)
            if not b.any(): break
            on = np.zeros(n); on[s.F[b]] = 1
            if t > 15: on = np.maximum(on, .5 * (A @ on > 0))
            on = (on * keep)[:, None] * .5; X = X + on * (M @ X - X)
        return X

    def solve(s, foot, top, times=160, floor=True, X=None, hold=None, dense=None):
        """網目を面へ載せて、四角の間隔をそろえる → 点 cm。top の輪は動かさない"""
        from scipy.sparse import coo_matrix, diags
        n = len(s.K); ring = s.ring(); X = s.start(foot, top) if X is None else np.array(X); X[ring] = top; fixed = np.zeros(n, bool); fixed[ring] = True; own = s.K[:, 3]; a = s.K[:, 0]; w = (own > 0) * 1.; k = dict(own=own, w=w, front=a > s.A - 9, floor=np.full(n, float(floor)) if np.isscalar(floor) else floor)
        i, j = s.E.T; A = coo_matrix((np.ones(2 * len(i)), (np.r_[i, j], np.r_[j, i])), (n, n)).tocsr(); deg = np.asarray(A.sum(1)).ravel(); near = (s.K[:, 0] <= DEPTH + 1) & (s.K[:, 2] <= HIGH - 2); g = 1 + 1.6 * (near[i] & near[j]) if dense is None else np.array(dense, float)
        def pull(): M = coo_matrix((np.r_[g, g], (np.r_[i, j], np.r_[j, i])), (n, n)).tocsr(); return diags(1 / np.asarray(M.sum(1)).ravel()) @ M
        def even(X):      # まわりより大きい四角の所だけ、強く引き合わせる。重みは、となりどうしでなめらかに変える（急に変えると、線がジグザグになる）
            L = np.linalg.norm(X[i] - X[j], axis=1); l = (np.bincount(i, L, n) + np.bincount(j, L, n)) / deg
            for _ in range(6): l = (l + A @ l / deg) / 2
            q = (l[i] + l[j]) / 2; return np.clip(g * (q / np.median(q)) ** .8, .2, 8.)
        M = pull()
        s.on = k['floor']; wi, wp = s.webs(foot); X[wi] = wp; ti, tp, ok = s.toes(foot); X[ti] = tp; done = np.zeros(n, bool); done[ti[ok]] = True; ti, tp = np.r_[ti[ok], wi], np.r_[tp[ok], wp]; fixed[ti] = True; X, N = foot.fix(X, 8, **k); X[ring] = top; X[ti] = tp; si, sp = s.seams(foot, X, done); new = ~np.isin(si, ti); X[si] = sp; ti, tp = np.r_[ti, si[new]], np.r_[tp, sp[new]]; fixed[ti] = True
        for t in range(times):
            if t and t % 12 == 0 and t < times * .8: g = even(X); M = pull()
            d = M @ X - X; d -= (d * N).sum(1)[:, None] * N; d[fixed] = 0; Y, N = foot.fix(X + .8 * d, 1 if t < times - 1 else 6, **k); Y[ring] = top; Y[ti] = tp; X = Y
        X = s.tidy(X)
        m = np.clip(1 - np.abs(s.K[:, 0] - s.A - .5) / 6, 0, 1)[:, None] * 1.8; m = np.where(s.K[:, 3:] > 0, 1, np.minimum(np.maximum(m, np.clip((s.K[:, 2:3] - HIGH) / 2, 0, 1)), 1)); G = grid_normals(X, s.F); N = N * (1 - m) + G * m      # 指の股は、網目から向きを決める
        s.args, s.N = k, N / np.linalg.norm(N, axis=1)[:, None]; return X


# ── 体への取り付け

class Seat:
    """片足の置き場。体の座標（m）と、足の座標（cm・左足）の行き来"""
    def __init__(s, H, floor, sd, u, wide):
        s.sd, s.sg, s.u, s.wide = sd, 1. if sd == "L" else -1., u, wide; s.o = np.array([H[0] * 100 - 4.53 * u, H[1] * 100 * s.sg, floor * 100])
    def local(s, V): return (np.asarray(V, float) * [1, s.sg, 1] * 100 - s.o) / s.u
    def world(s, X): return (np.asarray(X, float) * s.u + s.o) * [1, s.sg, 1] / 100
    def way(s, N): return np.asarray(N, float) * [1, s.sg, 1]


def _loop(V, T, g, seat, high):
    """すねを水平に切れる輪（溶接した点の番号）。輪より下の三角の印も返す"""
    P = seat.local(V); z = P[:, 2]; best = None
    for h in np.arange(high - 1.6, high + 1.7, .1):
        k = z[T].min(1) > h; e = np.sort(np.concatenate([g[T[k]][:, [0, 1]], g[T[k]][:, [1, 2]], g[T[k]][:, [2, 0]]]), 1); e, c = np.unique(e[e[:, 0] != e[:, 1]], axis=0, return_counts=True); b = e[c == 1]; q, n = np.unique(b, return_counts=True)
        if not len(q): continue
        first = np.zeros(g.max() + 1, int); first[g] = np.arange(len(g)); w = P[first[q]]; m = w[:, 2] < h + 2.5; q, n, w = q[m], n[m], w[m]
        if len(q) not in (24, 48) or (n != 2).any() or np.ptp(w[:, 2]) > .35: continue
        d = abs(w[:, 2].mean() - high)
        if best is None or d < best[0] - 1e-6: best = d, q, first[q], k, b[np.isin(b, q).all(1)]
    if best is None: raise ValueError("足の形を作り直すには、足首の少し上に 24 か 48 点の水平な輪が要ります（この体の網目にはありません）")
    return best[1:]


def _above(V, T, g, ids, seat):
    """輪の48点の、すぐ上の点（足の座標 cm）"""
    P = seat.local(V); on = np.flatnonzero(ids >= 0); gi = {int(g[ids[k]]): k for k in on}; e = np.concatenate([T[:, [0, 1]], T[:, [1, 2]], T[:, [2, 0]]]); e = np.r_[e, e[:, ::-1]]; m = np.isin(g[e[:, 0]], list(gi)) & ~np.isin(g[e[:, 1]], list(gi)) & (P[e[:, 1], 2] > P[e[:, 0], 2] + .2); o = np.full((48, 3), np.nan); best = np.full(48, np.inf)
    for a, c in e[m]:
        k = gi[int(g[a])]; d = np.linalg.norm(P[c, :2] - P[a, :2]) / (P[c, 2] - P[a, 2])
        if d < best[k]: best[k], o[k] = d, P[c]
    for k in np.flatnonzero(~np.isfinite(o[:, 0])): o[k] = (o[k - 1] + o[(k + 1) % 48]) / 2
    return o


def validate(q):
    if isinstance(q, bool): return q
    if not isinstance(q, dict) or set(q) - {"wide", "long"}: raise ValueError("foot の shape に書けるのは true・false か、wide・long です")
    for k, v in q.items():
        if isinstance(v, bool) or not isinstance(v, (int, float)) or not .8 <= v <= 1.25: raise ValueError(f"foot の shape.{k} は 0.8〜1.25 です（今 {v}）")
    return q


def place(b, q=None):
    """人物 b（平らに立った素足）の足首から先を、この立体と網目に差し替える。q: outline.json の foot の shape（True か {"wide": 幅の倍率, "long": 長さの倍率}）。
    足首とつま先の関節・脚の長さ・足首から上の形は変えない。もとの点の番号は、足に使っていた所だけを使い回す"""
    q = {} if q in (True, None) else dict(q); p, r = b.face, b.rig; g = np.asarray(p.weld) if p.weld is not None else np.arange(len(p.V)); g = g.copy(); net = Net(); info = {}; V, T, mat = p.V.astype(float), p.T, p.mat; Q = p.quads if isinstance(p.quads, np.ndarray) and p.quads.ndim == 2 and p.quads.shape[1] == 4 else None
    if Q is not None:
        t, own = tris4(Q)
        if len(t) != len(T) or (np.sort(t, 1) != np.sort(T, 1)).any(): Q = None      # 三角の並びと合わない流れの記録は使わない
    drop, add, cut2, rings = np.zeros(len(T), bool), [], [], {}
    for sd in "LR":
        sg = 1. if sd == "L" else -1.; w = sum((np.asarray(v, float) for n, v in p.W.items() if n.endswith("." + sd) and n.startswith(("LowerLeg", "Foot", "Toes", "KneeBend"))), np.zeros(len(V))); H = r.H[r.i[f"Foot.{sd}"]]; near = (w > .5) & (V[:, 1] * sg > 0) & (V[:, 2] < H[2] + .22 * (H[2] / .065)); floor = V[near, 2].min(); seat = Seat(H, floor, sd, (H[2] - floor) * 100 / 6.55 * q.get("long", 1.), q.get("wide", 1.)); mine = np.flatnonzero(near[T].all(1)); loop, rep, up, edge = _loop(V, T[mine], g, seat, 12.1); drop[mine[~up]] = True; rings[sd] = seat, loop, rep, edge
    P = {}
    for sd in "LR":
        seat, loop, rep, edge = rings[sd]; X = seat.local(V[rep]); c = (X.max(0) + X.min(0)) / 2; a = np.arctan2(X[:, 1] - c[1], X[:, 0] - c[0]); o = np.argsort(a); X, ids = X[o], rep[o]
        if len(o) == 24: X = np.stack([X, (X + np.roll(X, -1, 0)) / 2], 1).reshape(-1, 3); ids = np.stack([ids, np.full(24, -1)], 1).ravel()      # 粗い輪は、辺の真ん中に点を足して 48 点にする
        a = np.arctan2(X[:, 1] - c[1], X[:, 0] - c[0]); k = int(np.abs(a).argmin()); k -= k % 2 if (ids < 0).any() else 0; o = np.roll(np.arange(48), -(k - WIDTH // 2)); P[sd] = X[o], ids[o]
    foot = Foot(1., q.get("wide", 1.)).ready(); top = (P["L"][0] + P["R"][0]) / 2; foot.leg = Leg(foot, top, (_above(V, T[~drop], g, *P["L"][1:], rings["L"][0]) + _above(V, T[~drop], g, *P["R"][1:], rings["R"][0])) / 2); X = net.solve(foot, top); ring = net.ring(); inner = np.ones(len(X), bool); inner[ring] = False; free = np.zeros(len(V), bool); free[np.unique(T[drop])] = True; free[np.unique(T[~drop])] = False; free = np.flatnonzero(free); need = 2 * int(inner.sum()) + sum(int((P[sd][1] < 0).sum()) for sd in "LR"); more = max(need - len(free), 0); slot = np.r_[free, np.arange(len(V), len(V) + more)]; n = len(V) + more; at = 0
    def grow(a, fill=0.):
        a = np.asarray(a); o = np.full((n, *a.shape[1:]), fill, a.dtype); o[:len(a)] = a; return o
    V, g = grow(V), grow(g, -1); old = len(p.V); uv, col = grow(p.uv), grow(p.col, 1); fields = {k: grow(getattr(p, k)) for k in ("ink", "ridge", "Nk") if getattr(p, k) is not None}; N0 = grow(p.N) if p.N is not None else None; W, K = {k: grow(v) for k, v in p.W.items()}, {k: grow(v) for k, v in p.keys.items()}; quads, last = [], g.max() + 1
    for sd in "LR":
        seat, ids = rings[sd][0], P[sd][1]; j = np.zeros(len(X), int); m = int(inner.sum()); j[inner] = slot[at:at + m]; at += m; half = np.flatnonzero(ids < 0); mid = slot[at:at + len(half)]; at += len(half); pair = {}
        for h, v in zip(half, mid):
            a, c = ids[h - 1], ids[(h + 1) % 48]; V[v] = (V[a] + V[c]) / 2; pair[frozenset((g[a], g[c]))] = v
            for f in (uv, col, *fields.values(), *([N0] if N0 is not None else []), *W.values(), *K.values()): f[v] = (f[a] + f[c]) / 2
        full = ids.copy(); full[half] = mid; j[ring] = full; V[j[inner]] = seat.world(X)[inner]; new = np.r_[j[inner], mid]; g[new] = last + np.arange(len(new)); last += len(new); src = full[0]; k = j[inner]
        for f in (uv, col, *fields.values()): f[k] = f[src]
        for f in K.values(): f[k] = 0
        if N0 is not None: N0[k] = seat.way(net.N)[inner]
        # 重み：骨のかたまりの効き具合から。上の端は、輪の点の重みへなじませる
        w = weights(foot, net, X); up = np.clip((X[:, 2] - (top[:, 2].mean() - 2.6)) / 2.6, 0, 1); up = (up * up * (3 - 2 * up))[inner]; near = np.linalg.norm(X[inner][:, None, :2] - top[None, :, :2], axis=2).argmin(1); add_ = {f"LowerLeg.{sd}": w[S], f"Foot.{sd}": w[F], f"Toes.{sd}": w["toes"]}
        for name in set(W) | set(add_): base = W.setdefault(name, np.zeros(n)); base[k] = up * base[full[near]] + (1 - up) * (add_[name][inner] if name in add_ else 0.)
        f = j[across(net.F, X, net.N)]; quads.append(f if sd == "L" else f[:, [0, 3, 2, 1]]); cut2.append(pair); info[sd] = dict(seat=seat, ids=j)
    keep = ~drop; T1, mat1 = p.T[keep], p.mat[keep]; Q1 = Q
    if Q is not None: own_keep = np.zeros(len(Q), bool); own_keep[own[keep]] = True; Q1 = Q[own_keep]
    split = {k: v for c in cut2 for k, v in c.items()}
    if split:      # 辺の真ん中に点を足した所の、上の三角を2つに割る
        out, om = [], []
        for t, m in zip(T1, mat1):
            for a in range(3):
                v = split.get(frozenset((g[t[a]], g[t[(a + 1) % 3]])))
                if v is not None: out += [[t[a], v, t[(a + 2) % 3]], [v, t[(a + 1) % 3], t[(a + 2) % 3]]]; om += [m, m]; break
            else: out.append(t); om.append(m)
        T1, mat1, Q1 = np.array(out), np.array(om), None
    F4 = np.concatenate(quads); skin = int(np.bincount(p.mat[drop]).argmax()); p.V, p.weld, p.uv, p.col = V.astype(p.V.dtype), np.unique(g, return_inverse=True)[1].ravel(), uv, col; p.T = np.concatenate([T1, F4[:, [0, 1, 2, 0, 2, 3]].reshape(-1, 3)]); p.mat = np.concatenate([mat1, np.full(2 * len(F4), skin)]); p.quads = None if Q1 is None else np.concatenate([Q1, F4]); p.W, p.keys = W, K
    for k, v in fields.items(): setattr(p, k, v)
    if N0 is not None: p.N = N0
    p.nkeys = {k: v for k, v in (p.nkeys or {}).items() if "ankle" not in k}; gone = np.zeros(n, bool); gone[slot] = True
    for k, (i, d) in list(p.nkeys.items()): m = ~gone[i]; p.nkeys[k] = (np.asarray(i)[m], np.asarray(d)[m])
    for k in [k for k in p.keys if k.startswith("Pose.ankle")]: del p.keys[k]
    idle = np.ones(n, bool); idle[np.unique(p.T)] = False
    if idle[old:].any(): raise ValueError("足の点の割り当てが合いません")
    r.__dict__.pop("_single_pose", None); b.foot_made = dict(foot=foot, net=net, X=X, top=top, sides=info, joint=rings["L"][0].local(r.H[r.i["Toes.L"]]), bent=0.); return b.foot_made


def across(F, X, N, least=.12):
    """四角 F を割る対角線の選び直し（三角は 0-2 で割る）。へこんだ角の側で割って三角が裏返る四角だけ、もう一方の対角線になるように番号を1つ回す"""
    def worst(Q):      # 2つの三角のうち、向きが悪い方の面積（面の向きから見た符号つき。四角の面積に対する割合）
        n = N[Q].sum(1); n /= np.maximum(np.linalg.norm(n, axis=1), 1e-12)[:, None]; a = np.stack([(np.cross(X[Q[:, i]] - X[Q[:, 0]], X[Q[:, i + 1]] - X[Q[:, 0]]) * n).sum(1) for i in (1, 2)]); return a.min(0) / np.maximum(np.abs(a).sum(0), 1e-12)
    G = np.roll(F, -1, 1); a, b = worst(F), worst(G); return np.where(((a < least) & (b > a))[:, None], G, F)


def tris4(Q):
    """四角・三角（-1 詰め）の列 → (三角, もとの面の番号)。三角の並びは部品の T と同じ"""
    four = Q[:, 3] >= 0; n = 1 + four; at = np.r_[0, np.cumsum(n)]; T = np.zeros((at[-1], 3), int); T[at[:-1]] = Q[:, :3]; T[at[:-1][four] + 1] = Q[four][:, [0, 2, 3]]; return T, np.repeat(np.arange(len(Q)), n)


def weights(foot, net, X):
    """点ごとの、すね・足・つま先の割合"""
    from scipy.sparse import coo_matrix
    P = X / foot.u; d = []; bone = []
    for group, key in ((FOOT + foot.more, "body"), (foot.shin + TENDON, "leg")):
        q = foot.far(P, foot.lumps(group, Pose()))[0]; A, B = np.array([x[0] for x in group]) * foot.g, np.array([x[3] for x in group]) * foot.g; D = B - A; h = np.clip(((P[None] - A[:, None]) * D[:, None]).sum(2) / np.maximum((D * D).sum(1), 1e-9)[:, None], 0, 1); s = np.array([[1. * (x[1] == S), 1. * (x[4] == S)] for x in group]); d.append(q); bone.append(s[:, :1] * (1 - h) + s[:, 1:] * h)
    d, s = np.concatenate(d), np.concatenate(bone); e = np.exp(-(d - d.min(0)) / .8); shin = (e * s).sum(0) / e.sum(0); n = len(X); i, j = net.E.T; A = coo_matrix((np.ones(2 * len(i)), (np.r_[i, j], np.r_[j, i])), (n, n)).tocsr(); deg = np.asarray(A.sum(1)).ravel()
    J = np.array([[JOINT[k][0][1], JOINT[k][0][0]] for k in TOES]); x0 = np.interp(P[:, 1] / foot.g[1], J[:, 0], J[:, 1]); t = np.clip((P[:, 0] - (x0 - .55)) / 1.9, 0, 1); toe = t * t * (3 - 2 * t); toe[(net.K[:, 3] > 0) & (net.K[:, 0] > net.A + 3)] = 1
    for _ in range(10): shin = (shin + A @ shin / deg) / 2
    for _ in range(3): toe = (toe + A @ toe / deg) / 2
    shin = np.where(shin < .004, 0, shin); return {S: shin, F: (1 - shin) * (1 - toe), "toes": (1 - shin) * toe}
