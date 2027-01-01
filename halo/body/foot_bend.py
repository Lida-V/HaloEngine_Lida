# Copyright (c) 2026 Lida
"""足の曲がった形。足首の上下と、つま先の反らし・丸めの角度ごとに、足の立体（foot_shape.py）の骨を動かして形を解き直し、姿勢の補正 Pose.* にする。

骨の重みを混ぜるだけだと、かかとはすねへ引かれてくさびになり、指は1本の線で板のように折れる。ここでは
    かかと        足の骨と一緒に、丸いまま動く。すぐ上の腱の所だけが、くぼむ・張る
    足首の前      足首を反らすと1本の深いしわ、伸ばすと、なだらかな面になる
    つま先立ち    指は、親指の付け根から小指の付け根へ走る斜めの線で、1本ずつ自分の関節で曲がる。外側の3本の中足骨は少し下がり、付け根のふくらみがそろって床に着く
    丸める        付け根より先の2つの関節の方が、大きく曲がる
かかとを上げた立ち姿（ヒールの靴の作品）も、同じ立体から直接作る。立ち姿の形・骨の位置・脚の長さは変えない。

    foot_shape.place(b, q)      # 平らに立った素足。足先の段
    foot_bend.settle(b)         # かかとの段のすぐ後。立ち姿の形と、曲げた形の補正を作る"""
import numpy as np

from .foot_shape import F, FLOOR, JOINT, Leg, Pose, S, THICK, TOES, WIDTH, _above, grid_normals, weights

SHARE = (.62, .72, .40)                      # つま先を丸めるとき、付け根・第2・第1の関節が曲がる割合（つま先の骨の角度に対して）
LOWER = {"m3": 5., "m4": 9., "m5": 13.}      # つま先立ちで、外側の中足骨が下がる量の上限（度）
MID, MIDDLE = .24, np.array([8.2, 0., 4.6])  # 足首を伸ばす動きのうち、足の真ん中の関節が受け持つ割合と、その場所 cm
EDGE = .95                                   # かかとを上げたとき、付け根のふくらみの、床に着く縁の丸み cm（平らに立つときは FLOOR）。小さいと、底が板を切ったように角ばる
BACKS, ABOVE, EVEN, PULL = 7.5, 4.5, 1.12, .6  # 伸びをとなりと分け合う皮膚：足の後ろから何 cm まで・床から何 cm より上、何倍を超えた伸びから、引く強さ
ARCH, BOW = .30, 13.                         # 反らしたとき土踏まずが上がる高さ cm、指が弓なりになる角度
# 足首を伸ばすと張る物：すねの前から甲へ渡る腱と皮膚、アキレス腱からかかとの上へ渡る皮膚
STRING = [((5.50, .14, 12.2), S, 1.55, (9.9, -.70, 4.12), F, 1.64, 1., 1.25), ((3.45, .16, 11.2), S, .95, (1.95, 0., 4.05), "h", 1.40, 1., 1.15)]


def extra():
    """足の補正の追加分 {名前: 設定}。書き方は fix.deep と同じ（start 度から効き始め、deg 度で全部、end 度で 0 に戻る）。角度は立ち姿から測る。
    5.5cm のヒールで立つ姿では、平らに立った足が、足首を反らし・つま先を下げた約31度にあたる。足首の 反らす20度・伸ばす55度 は、もとからある Pose.ankle_up20・ankle_down55 を使い、ここには間の角度と、それより深い角度、つま先の分を足す。作り直した足（rig.foot が印）だけが持つ"""
    y = np.array([0, 1., 0]); q = lambda group, bone, ax, deg, start=0, **k: dict(group=group, bone=bone, axis=ax, deg=deg, start=start, r=3., inner=(1, 0, 0), **k)
    return {"foot_up31": q("foot_up", "Foot", -y, 31, 20), "foot_up62": q("foot_up", "Foot", -y, 62, 20), "foot_mid28": q("foot_mid", "Foot", y, 28, 0, end=55),
            "toe_up30": q("toe_up", "Toes", -y, 30), "toe_up60": q("toe_up", "Toes", -y, 60), "toe_down31": q("toe_down", "Toes", y, 31), "toe_down52": q("toe_down", "Toes", y, 52), "toe_down78": q("toe_down", "Toes", y, 78)}


PAIR = "toe_down31"      # 平らに立つ形（足首とつま先を、上げた角度だけ戻す）で合わせる補正。別々に作って足すと、素足で立つ形が数 mm ずれる
OLD = ("ankle_up20", "ankle_down55")         # もとからある足首の補正（作り直す）


def spin(deg):
    """横の軸のまわりの回転。正で、つま先の側が下がる"""
    a = np.radians(deg); c, s = np.cos(a), np.sin(a); return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])


def about(R, c, to=None):
    """点 c のまわりの回転 → (回す行列, 動かす量)。to: c の行き先"""
    c = np.asarray(c, float); return R, (c if to is None else np.asarray(to, float)) - R @ c


def ease(a, b, x): t = np.clip((x - a) / (b - a), 0, 1); return float(t * t * (3 - 2 * t))


def pose(ankle, wide=1., down=0., back=0.):
    """足首の関節 ankle（足の座標 cm）を、平らに立った足から down 度伸ばし（負で反らす）、つま先を back 度反らした（負で丸める）骨の姿勢"""
    g = np.array([1, wide, 1.]); A = spin(down); foot = about(A, ankle); m = {F: foot}; at = lambda x, q: q[0] @ np.asarray(x, float) + q[1]; up = spin(-back) @ [0, 0, 1.] if back > 0 else np.array([0, 0, 1.])
    # 補正は、足首の分とつま先の分を足して使う。混ざらないように、かかとの側の変化は down だけ、付け根より先の変化は back だけで決める
    # 足首を伸ばすとき、動きの一部は足の真ん中の関節が受け持つ。かかとはその分だけ遅れ、土踏まずが深くなる
    late = MID * max(down, 0); q = about(spin(-late), MIDDLE * g); m["h"] = A @ q[0], A @ q[1] + foot[1]; m["a"] = A, foot[1] + A @ [0, 0, ARCH * ease(5, 50, max(back, 0))]
    low = {n: np.array(JOINT[n][0]) * g @ up - THICK[n][0] * .9 for n in TOES}; ground = min(low["t1"], low["t2"])
    press = 1 - .85 * ease(50, 82, back)      # 床を押すのは、つま先立ちの角度まで。それより深く反らすと、5本がそろって反る
    if back > 0:      # 反らす：平らな床に、付け根のふくらみと指の腹がそろうように、外側の中足骨を下げ、指ごとの角度を合わせる
        for n, b in zip(TOES[2:], ("m3", "m4", "m5")):
            J = np.array(JOINT[n][0]) * g; root = np.array([8.6, J[1] * .55, 2.7]); arm = J - root; lift = max(low[n] - ground, 0); a = min(np.degrees(np.arcsin(min(lift / max(arm @ np.cross([0, 1., 0], up), 1.), .9))), LOWER[b]) * press; q = about(spin(a), root); m[b] = A @ q[0], A @ q[1] + foot[1]; low[n] = at(J, q) @ up - THICK[n][0] * .9
    for n in TOES:
        J = [np.array(j) * g for j in JOINT[n]]; mt = m.get("m" + n[1], foot); big = n == "t1"
        if back >= 0:      # 付け根は少し余分に反り、先の関節が同じだけ戻して、指が弓なりになる
            a = np.degrees(np.arcsin(np.clip((low[n] - ground) / np.linalg.norm(J[3] - J[0]), 0, .5))) * min(back / 15, 1) * press; bow = BOW * ease(5, 50, back) * (1 - .8 * ease(58, 88, back)); R1 = A @ spin(-back + a - bow); q1 = about(R1, J[0], at(J[0], mt)); q2 = about(R1 @ spin(bow * 1.35), J[1], at(J[1], q1)); m[f"{n}.1"], m[f"{n}.2"], m[f"{n}.3"] = q1, q2, q2
        else:
            c = -back; f = (SHARE[0], SHARE[1] * (1.25 if big else 1.), 0. if big else SHARE[2]); R1 = A @ spin(c * f[0]); q1 = about(R1, J[0], at(J[0], mt)); R2 = R1 @ spin(c * f[1]); q2 = about(R2, J[1], at(J[1], q1)); q3 = about(R2 @ spin(c * f[2]), J[2], at(J[2], q2)); m[f"{n}.1"], m[f"{n}.2"], m[f"{n}.3"] = q1, q2, q3
    toe = 1 - ease(0, 30, -back); flat = [(F, "heel", 1 - ease(4, 28, max(down, 0))), (F, "ball", 1 - ease(4, 28, back))] + ([(F, "toes", toe)] if back <= 0 else [("t1.2", "all", 1., FLOOR + (EDGE - FLOOR) * ease(6, 28, back))])
    w = ease(12, 50, down); more = [(q[0], q[1], q[2] * (.25 + .75 * w), *q[3:5], q[5] * (.25 + .75 * w), *q[6:]) for q in STRING] if w > 0 else []
    P = Pose(m, flat=flat, more=more); P.soft = ease(32, 58, back); return P


def shares(made):
    """網目の点ごとの、すね・足・指の骨の割合（形を解き始める位置を作るため。体の骨の重みとは別）"""
    foot, net, X = made["foot"], made["net"], made["X"] / made["foot"].u; w = weights(foot, net, made["X"]); g = foot.g
    from scipy.sparse import coo_matrix
    i, j = net.E.T; n = len(X); A = coo_matrix((np.ones(2 * len(i)), (np.r_[i, j], np.r_[j, i])), (n, n)).tocsr(); deg = np.asarray(A.sum(1)).ravel(); q, ring = w[S].copy(), net.ring(); q[ring] = 1
    for _ in range(45): q = (q + A @ q / deg) / 2; q[ring] = 1      # 足首を深く伸ばしたとき、かかとの上の皮膚が折り重ならないように、広くなだらかに配る
    k = (1 - q) / np.maximum(1 - w[S], 1e-6); w = {S: q, F: np.where(w[S] > .999, 1 - q, w[F] * k), "toes": np.where(w[S] > .999, 0, w["toes"] * k)}; J = {n: np.array(JOINT[n]) * g for n in TOES}; own = net.K[:, 3]; B = {S: w[S], F: w[F]}; y = np.array([J[n][0][1] for n in TOES]); d = np.exp(-((X[:, 1:2] - y) / .55) ** 2); d[own > 0] = 0; d[own > 0, own[own > 0] - 1] = 1; d /= np.maximum(d.sum(1, keepdims=True), 1e-9)
    for k, n in enumerate(TOES):
        q = [np.clip((X[:, 0] - J[n][b][0]) / .7 + .5, 0, 1) * (own == k + 1) for b in (1, 2)]; t = w["toes"] * d[:, k]
        for b, v in enumerate((1 - q[0], q[0] * (1 - q[1]), q[1]), 1): B[f"{n}.{b}"] = t * v
    return B


def solve(made, P, times=36, B=None):
    """骨の姿勢 P のときの形 → (点 cm, 外の向き)。立ち姿の網目を骨と一緒に動かした位置から始めて、面へ載せ、動かした量だけをならす"""
    from scipy.sparse import coo_matrix, diags
    foot, net, X0, top = (made[k] for k in ("foot", "net", "X", "top")); u = foot.u; B = shares(made) if B is None else B; Y = sum(w[:, None] * (P.point(X0 / u, n)) for n, w in B.items()) * u; foot.ready(P); k = net.args; n = len(Y); ring = net.ring(); i, j = net.E.T; A = coo_matrix((np.ones(2 * len(i)), (np.r_[i, j], np.r_[j, i])), (n, n)).tocsr(); M = diags(1 / np.asarray(A.sum(1)).ravel()) @ A
    fixed = np.zeros(n, bool); fixed[ring] = True; X = Y.copy(); net.on = k["floor"]; wi, wp = net.webs(foot); ti, tp, ok = net.toes(foot); done = np.zeros(n, bool); done[ti[ok]] = True; ti, tp = np.r_[ti[ok], wi], np.r_[tp[ok], wp]; fixed[ti] = True; X[ring], X[ti] = top, tp; X, N = foot.fix(X, 8, **k); X[ring], X[ti] = top, tp; si, sp = net.seams(foot, X, done); new = ~np.isin(si, ti); X[si] = sp; ti, tp = np.r_[ti, si[new]], np.r_[tp, sp[new]]; fixed[ti] = True
    a, c = net.E.T; long = np.linalg.norm(X0[a] - X0[c], axis=1); part = ((net.K[a, 3] == 0) & (net.K[c, 3] == 0) & (X0[a, 0] / u < BACKS)) * np.clip((np.minimum(X0[a, 2], X0[c, 2]) / u - ABOVE) / 1.5, 0, 1); many = np.bincount(np.r_[a, c], minlength=n)
    def share(X):      # かかとの上の皮膚：伸びすぎた辺を縮める向き。足首を深く伸ばすと、アキレス腱の真後ろの1列だけが横へ何倍にも伸びるので、余っているとなりの列と分け合う
        v = X[c] - X[a]; L = np.linalg.norm(v, axis=1); f = (np.clip(1 - EVEN * long / np.maximum(L, 1e-9), 0, 1) * part)[:, None] * v; o = np.zeros_like(X); np.add.at(o, a, f); np.add.at(o, c, -f); return o * PULL / many[:, None]
    for t in range(times):
        D = X - Y; d = M @ D - D + share(X); d -= (d * N).sum(1)[:, None] * N; d[fixed] = 0; X, N = foot.fix(X + .85 * d, 1 if t < times - 1 else 6, **k); X[ring], X[ti] = top, tp
    soft = getattr(P, "soft", 0.)
    if soft:      # 指を深く反らすと、付け根の上の皮膚が寄る。くぼみが穴に見えない深さまでならす
        r, e = net.K[:, 0] - net.A, net.K[:, 2]; w = (soft * np.clip(1.5 - np.abs(r - .5) / 2.2, 0, 1) * np.clip((e - 2.5) / 3, 0, 1) * np.clip(np.minimum(net.K[:, 1], WIDTH - net.K[:, 1]) / 2, 0, 1))[:, None]; Y = X.copy()
        for _ in range(8): X = X + .5 * w * (M @ X - X)
        net.touched = np.linalg.norm(X - Y, axis=1) > 1e-4
    X = net.tidy(X); foot.ready()
    if soft: G = grid_normals(X, net.F); N = np.where(net.touched[:, None], G, N)
    return X, N


WAVE, REACH = 5.2, 6.5      # 曲げた形で消す波の長さ cm（足の座標）と、すね側へなじませる高さ


def cuff(p, seat, ids, net):
    """足の網目の上の輪から、すね側 REACH cm までの帯 → (面（足の網目の番号の続き）, 帯の点 cm, 帯の組ごとの体の点 [番号…], 輪の組ごとの体の点)"""
    g = np.asarray(p.weld); ring = net.ring(); Q = seat.local(p.V); inner = np.ones(len(ids), bool); inner[ring] = False; mine = np.zeros(len(p.V), bool); mine[ids[inner]] = True; z0 = Q[ids[ring], 2].mean(); near = np.linalg.norm(Q[:, :2] - Q[ids[ring], :2].mean(0), axis=1) < 9
    T = p.T[(near & ~mine & (Q[:, 2] > z0 - .6) & (Q[:, 2] < z0 + REACH)).__getitem__(p.T).all(1)]; n = len(ids); at = {int(g[ids[k]]): int(k) for k in ring}; U = np.unique(g[T]); new = {int(u): n + i for i, u in enumerate([u for u in U if int(u) not in at])}; look = at | new; F = np.array([[look[int(g[v])] for v in t] for t in T], int).reshape(-1, 3); rows = {}
    for v in np.flatnonzero(np.isin(g, U)): rows.setdefault(look[int(g[v])], []).append(int(v))
    X = np.array([Q[rows[k][0]] for k in range(n, n + len(new))]).reshape(-1, 3); return F, X, [rows[k] for k in range(n, n + len(new))], {int(k): rows.get(int(k), [int(ids[k])]) for k in ring}


def fair(made, X, band, much):
    """曲げた形 X（足の網目 cm）と、すね側の帯から、短い波だけを消す。much 0〜1 → (足の網目, 帯)。指・足の裏・かかとの丸みは変えない。面に沿っては動かさない"""
    from scipy.sparse import coo_matrix, diags
    from scipy.sparse.linalg import splu
    from ..core.geom import normals
    net, X0 = made["net"], made["X"] / made["foot"].u; F, Y = band; n = len(X)
    if much < 1e-3: return X, Y
    V = np.concatenate([X, Y]); T = np.concatenate([net.F[:, [0, 1, 2]], net.F[:, [0, 2, 3]], F]); E = np.concatenate([net.E, np.sort(np.concatenate([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]]), 1)]); E = np.unique(E, axis=0); i, j = E.T; N = len(V); A = coo_matrix((np.ones(2 * len(i)), (np.r_[i, j], np.r_[j, i])), (N, N)).tocsr(); d = np.asarray(A.sum(1)).ravel(); q = ((V[i] - V[j]) ** 2).sum(1); size = np.bincount(np.r_[i, j], np.r_[q, q], N) / d; L = diags(4 / size) @ (diags(1 / d) @ A - diags(np.ones(N)))
    step = lambda a, c, x: (lambda t: t * t * (3 - 2 * t))(np.clip((x - a) / (c - a), 0, 1)); x, z = X0[:, 0], X0[:, 2]; low = 4.6 - 2.6 * step(5, 12, x); m = step(low - .8, low + 1.2, z) * (1 - step(12.2, 14.2, x)) * np.maximum(step(3.0, 5.0, x), step(9.0, 11.6, z)); top = Y[:, 2] - V[net.ring(), 2].mean(); m = np.r_[m, 1 - step(REACH * .45, REACH * .92, top)] * much; edge = np.r_[np.zeros(n), np.where(top > REACH * .9, 1e4, 0)]
    S = splu((diags(1 + 30 * (1 - m) + edge) + (WAVE / 2 / np.pi) ** 4 * L.T @ diags(m) @ L).tocsc()); W = np.stack([S.solve((1 + 30 * (1 - m) + edge) * V[:, k]) for k in range(3)], 1); G = normals(V, T, np.arange(N)); D = ((W - V) * G).sum(1)[:, None] * G; V = V + D; return V[:n], V[n:]


def settle(b):
    """かかとを上げた後の人物 b に当てる。立ち姿の足を、上げた角度の形へ作り直し、曲げた形の補正と、曲げたときの陰影の向きを作る → {補正の名前: 動かす量の最大 mm}"""
    from concurrent.futures import ThreadPoolExecutor
    from copy import copy
    from . import drive, fix
    from .turn import skinned
    made = getattr(b, "foot_made", None)
    if made is None: raise ValueError("足の補正には、foot の shape で作り直した足が要ります")
    p, r = b.face, b.rig; net, sides, wide = made["net"], made["sides"], made["foot"].wide; seat = sides["L"]["seat"]; ankle, toe = (seat.local(r.H[r.i[f"{n}.L"]]) for n in ("Foot", "Toes")); a = lambda q: np.degrees(np.arctan2(ankle[2] - q[2], q[0] - ankle[0])); up = max(float(a(toe) - a(made["joint"])), 0.); made["bent"] = up; r.foot = True; r.__dict__.pop("_single_pose", None); B = shares(made); inner = np.ones(len(made["X"]), bool); inner[net.ring()] = False
    # すねの皮膚は、すねの骨だけで動かす。かかとを上げたときに少し動いた分は、立ち姿の形として残し、足首のかたまりをそこへつなぎ直す
    shin = np.zeros(len(p.V), bool); shin[np.unique(p.T)] = True; shin[np.concatenate([q["ids"][inner] for q in sides.values()])] = False
    for sd in "LR":
        for n in (f"Foot.{sd}", f"Toes.{sd}"): w = p.W[n]; p.W[f"LowerLeg.{sd}"][shin] += w[shin]; w[shin] = 0
    ring = net.ring(); g = np.asarray(p.weld); made["top"] = sum(q["seat"].local(p.V[q["ids"][ring]]) for q in sides.values()) / 2; made["foot"].leg = None; made["foot"].leg = Leg(made["foot"].ready(), made["top"], sum(_above(p.V, p.T, g, q["ids"][ring], q["seat"]) for q in sides.values()) / 2)
    made["top_all"] = {}
    for sd, q in sides.items(): t = np.zeros((len(inner), 3)); t[ring] = made["top"]; made["top_all"][sd] = t
    table = {n: fix.poses()[n] for n in OLD} | extra(); order = ["ankle_up20", "foot_up31", "foot_up62", "ankle_down55", "foot_mid28", "toe_up30", "toe_up60", "toe_down31", "toe_down52", "toe_down78"]
    pair = PAIR if abs(up - table[PAIR]["deg"]) < 6 else None      # ヒールの角度が 31 度から離れた人物・素足の人物では、つま先だけを曲げて作る
    def one(n):
        m = dict(made, foot=copy(made["foot"]), net=copy(net))
        if n is None: return solve(m, pose(ankle, wide, up, up), B=B)
        q = table[n]; d = q["deg"] * np.sign(q["axis"][1])
        if n == pair: return solve(m, pose(ankle, wide, up - d, up - d), B=B)
        return solve(m, pose(ankle, wide, up + d, up) if q["bone"] == "Foot" else pose(ankle, wide, up, up - d), B=B)
    with ThreadPoolExecutor(4) as ex: done = dict(zip([None, *order], ex.map(one, [None, *order])))
    # 曲げた形の短い波を消し、足首の上のすねまでなじませる。立ち姿と、指だけを動かした形は変えない
    bands = {sd: cuff(p, q["seat"], q["ids"], net) for sd, q in sides.items()}; lean = {n: up + table[n]["deg"] * np.sign(table[n]["axis"][1]) if table[n]["bone"] == "Foot" else 0. for n in order}; u = made["foot"].u; smooth = {(n, sd): fair(made, done[n][0], bands[sd][:2], ease(up + 4, up + 26, lean[n]) + .8 * ease(4, 26, -lean[n])) for n in order for sd in sides}
    if up > .5:      # 立ち姿：足首を伸ばし、つま先は床に沿わせる
        X, N = done[None]
        for q in sides.values():
            k = q["ids"][inner]; p.V[k] = q["seat"].world(X)[inner]
            if p.N is not None: p.N[k] = q["seat"].way(N)[inner]
    where = {sd: (np.concatenate([q["ids"][inner], [v for k in bands[sd][3] for v in bands[sd][3][k]], [v for r_ in bands[sd][2] for v in r_]]).astype(int), np.concatenate([np.flatnonzero(inner), [k for k in bands[sd][3] for _ in bands[sd][3][k]], [len(inner) + i for i, r_ in enumerate(bands[sd][2]) for _ in r_]]).astype(int)) for sd, q in sides.items()}      # (体の点, 足の網目と帯の点)
    ids = np.concatenate([w[0] for w in where.values()]); part = _some(p, ids); out = {}; K = {}
    for n in order:
        for sd, q in sides.items():
            k, src = where[sd]; full = np.concatenate(smooth[n, sd]); D, P = r.fk(turned(r, n == pair, table[n], sd), np.zeros((1, 3))); w = {x: float(np.ravel(v)[0]) for x, v in drive(r, D).items()}; name = f"Pose.{n}.{sd}"; have = part.V + sum((v * K[x] for x, v in w.items() if x in K), np.zeros_like(part.V)); V, A = skinned(part, r, D, P, have); on = np.isin(ids, k); at = np.flatnonzero(on); want = np.zeros((len(p.V), 3)); want[k] = q["seat"].world(full[src]); rim = src >= len(inner); rim |= ~np.r_[inner, np.ones(len(bands[sd][1]), bool)][src]; want[k[rim]] += p.V[k[rim]] - q["seat"].world(np.concatenate([made["top_all"][sd], bands[sd][1]])[src[rim]]); d = np.linalg.solve(A[at], (want[ids[at]] - V[at])[..., None])[..., 0] / w[name]; K[name] = np.zeros_like(part.V); K[name][at] = np.where(np.linalg.norm(d, axis=1)[:, None] > 2e-6, d, 0); out[n] = float(np.abs(d).max() * 1000)
    for n, d in K.items(): p.keys[n] = np.zeros((len(p.V), 3)); p.keys[n][ids] = d
    shade(b, table, order); nails(b, made.get("nails", False), [f"Pose.{n}.{sd}" for n in order for sd in "LR"], {sd: [v["ids"][net.K[:, 3] == k] for k in range(1, 6)] for sd, v in sides.items()}); r.__dict__.pop("_single_pose", None); b.foot_made = dict(bent=up, keys=out, sides={sd: dict(seat=q["seat"], ids=q["ids"]) for sd, q in sides.items()}, joint=made["joint"]); return out


def turned(r, both, q, sd):
    """補正 q を作るときの骨の向き。both: 足首も同じ角度だけ戻す（PAIR）"""
    from . import fix
    if not both: return fix.pose_G(r, q, side=sd)
    d = q["deg"] * np.sign(q["axis"][1]); R = spin(-d); return {f"Foot.{sd}": R[None], f"Toes.{sd}": (R @ spin(d))[None]}


def nails(b, q, keys, sets):
    """足の爪を立ち姿に載せ、曲げた形では、指先の皮膚と一緒に固いまま動かす"""
    from . import toe_nail
    if not (o := toe_nail.apply(b, q, sets)): return
    from scipy.spatial import cKDTree
    from ..core.geom import Tree
    p = b.face; size = 2 * toe_nail.NU * toe_nail.NV; tree = cKDTree(p.V)
    def height(V, T, x, n, far=.008): d, _ = Tree(V, T).ray(x + n * far, np.broadcast_to(-n, x.shape) + 0.); return np.where(d < 2 * far, d - far, np.nan)      # 爪の点が、皮膚から何 m 浮いているか
    for k in range(0, len(o.V), size):
        v = o.V[k:k + size]; near = np.unique(tree.query(v[::4], k=3)[1]); x = p.V[near]
        T = p.T[np.isin(p.T, np.flatnonzero(np.linalg.norm(p.V - v.mean(0), axis=1) < .025)).all(1)]; use, T = np.unique(T, return_inverse=True); T = T.reshape(-1, 3); c0 = v - v.mean(0); n0 = np.linalg.svd(c0, full_matrices=False)[2][2]; n0 = n0 * np.sign(n0 @ (v.mean(0) - x.mean(0))); h0 = height(p.V[use], T, v, n0)
        for n in keys:
            y = x + p.keys[n][near]
            if np.abs(y - x).max() < 1e-6: continue
            a, c = x.mean(0), y.mean(0); U, _, W = np.linalg.svd((x - a).T @ (y - c)); R = (U @ np.diag([1, 1, np.sign(np.linalg.det(U @ W))]) @ W).T; w = (v - a) @ R.T + c; n1 = R @ n0
            # 皮膚が爪の下で盛り上がった分だけ、爪を傾けて持ち上げる（沈むと、爪が切れて見える）
            e = h0 - height(p.V[use] + p.keys[n][use], T, w, n1); ok = np.isfinite(e)
            if ok.sum() > 8: L = np.c_[c0 @ np.linalg.svd(c0, full_matrices=False)[2][:2].T, np.ones(len(v))]; z = np.linalg.lstsq(L[ok], e[ok], rcond=None)[0]; f = L @ z; w = w + np.clip(f + max(np.percentile((e - f)[ok], 97), 0), -.0005, .003)[:, None] * n1
            o.keys.setdefault(n, np.zeros_like(o.V))[k:k + size] = w - v


def _some(p, ids):
    """部品 p の、点 ids だけの写し（重みと位置）"""
    from types import SimpleNamespace as NS
    return NS(V=np.asarray(p.V, float)[ids], W={n: np.asarray(w, float)[ids] for n, w in p.W.items() if np.asarray(w)[ids].any()}, keys={})


def shade(b, table, order, least=1.):
    """曲げた足の陰影の向き（turn.py の nkeys）。補正の角度と、その間の角度で合わせる"""
    from . import drive, fix
    from .turn import _joints
    from ..core.geom import normals, weld
    p, r = b.face, b.rig; g = np.asarray(p.weld) if p.weld is not None else weld(p.V, 1e-6); jobs, used, last = [], {}, {}
    def add(k, old, f, D, P, w):
        live = [(a, v) for a, v in w.items() if a in p.keys and v > 1e-4]; used.update({a: p.keys[a] for a, _ in live}); jobs.append((k, old, f, D, P, live, w.get(old, 0.), w.get(k, 0.)))
    for n in order:
        q = table[n]
        if "end" in q or q.get("start"): continue      # 途中と深い角度は、両隣の間の直しとして持つ
        for sd in "LR":
            def at(deg): D, P = r.fk(fix.pose_G(r, q, deg, sd), np.zeros((1, 3))); return D, P, {k: float(np.ravel(v)[0]) for k, v in drive(r, D).items()}
            k = f"Pose.{n}.{sd}"; add(k, None, None, *at(q["deg"])); old, od = last.get((q["group"], sd), (None, 0)); last[q["group"], sd] = k, q["deg"]; D, P, w = at((od + q["deg"]) / 2); f = 4 * w.get(k, 0.) * (w.get(old, 0.) if old else 1 - w.get(k, 0.)); f >= .2 and add(k, old, f, D, P, w)
    new = _joints(p.V, p.T, p.N, list(p.W.items()), used, r.i, r.H, g, normals(p.V, p.T, g), np.zeros((len(p.V), 1)), least, jobs); mine = lambda k: any(x in k for x in ("Pose.ankle_", "Pose.foot_", "Pose.toe_")); p.nkeys = {k: v for k, v in (p.nkeys or {}).items() if not mine(k)} | new
