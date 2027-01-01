# Copyright (c) 2026 Lida
"""全身をつなげて動かす計算。脚や腕の向きを決めると、骨盤・腰・肩甲骨が人と同じように付いて動き、重心が足の上に乗り、関節に掛かる力まで出る。

  rhythm(q)    脚を上げた分だけ、骨盤が傾き・ひねれる角度
  joints(…)    姿勢の角度 → 骨ごとの、親から見た回転（肩は move/girdle.py の連動）
  stand(…)     足を床に着けたまま体を傾けて、重心（動いている間は、床を押す点）を足の上へ乗せる
  forces(…)    足首・ひざ・股・腰・肩に掛かる力（体重1kgあたり Nm）、足の滑り、重心の外れ

骨盤の割合の出典：脚を横へ上げて回すバレエの動きで、骨盤の横の傾きは股を開いた角度の約45〜60%（Wilson ほか、J Dance Med Sci 11(4)、https://journals.sagepub.com/doi/10.1177/1089313X0701100403 ）。
脚を高く上げる動きの骨盤の動きは、グラン・バットマン 42°・デヴェロッペ 50°（舞踊の計測の検索要約）。前・後ろ・ひねりの割合は、この全体の角度に収まるように決めた見積もり【仮】"""
import numpy as np

from ..move.tools import G9, acc, deg, diff, exp, log, unit

X, Y, Z = np.eye(3)
SHARE = np.array([[.40, .50, .15], [.35, .30, .40], [.25, .20, .45]])      # 背骨の曲がりの分け方（段：腰・胸の下・胸の上、列：横へ・前へ・ひねる）【仮】。腰はひねりにくい
ARM = 20.                                                                  # 立ち姿の腕の開き（度）
FLAT, TOE = 24., 3.                                                        # 平らに立った足の、足首から指の付け根までの下がりと、指の下がり（度。標準の素体の実測 23.5 と 3.0）
UPPER = {"腰": 4., "肩": 1.}                                              # 腰・肩の力の目安 Nm/kg【仮】。腰は女性5人の小さい計測（254Nm・62kg）からの見積もり、肩は実測を見つけられていない
LEG = ("上げる", "開く", "外へ回す", "ひざ", "足首", "足首を内へ", "足首をひねる", "つま先")
HAND = ("上げる", "前へ", "ねじる", "ひじ", "手のひら", "手首", "手首を横へ", "肩を上へ", "肩を後ろへ")
KEYS = [("体", k) for k in ("前へ", "横へ", "回す", "つながり")] + [(g, k) for g in ("背骨", "首") for k in ("前へ", "横へ", "ひねる")] + [("脚" + s, k) for s in "LR" for k in LEG] + [("腕" + s, k) for s in "LR" for k in HAND]


def rest(rig, sd="L"):
    """休止の足首・指の角度（平らに立った足を0とした、伸ばす・反らすの度）。ヒールで立つ形に作った足では、足首ははじめから伸びている"""
    H, T = (np.asarray(v, float) for v in (rig.H, rig.T)); f, t = rig.i[f"Foot.{sd}"], rig.i[f"Toes.{sd}"]; down = lambda v: float(np.degrees(np.arctan2(-v[2], np.hypot(v[0], v[1])))); a = down(H[t] - H[f]) - FLAT; return a, a - (down(T[t] - H[t]) - TOE)


def default(rig):
    """書かなかった角度の値。足は、その人物の立ち姿のまま"""
    q = {k: 0. for k in KEYS}
    for s in "LR": q["脚" + s, "足首"], q["脚" + s, "つま先"] = rest(rig, s); q["腕" + s, "上げる"] = ARM
    return q


def rhythm(q):
    """脚の向き → 骨盤が付いて動く角度（前へ・左の腰を上へ・左の腰を後ろへ）。低い間は股だけで上がり、高くなるほど骨盤が受け持つ。両脚を同じだけ上げたときは、左右が打ち消して前後だけ残る"""
    f = side = turn = 0.
    for s, k in (("L", 1), ("R", -1)):
        a, b = q["脚" + s, "上げる"], q["脚" + s, "開く"]; up, back = np.maximum(a - 60, 0), np.maximum(-a - 20, 0); f = f - .35 * up + .75 * back; side = side + k * .42 * np.maximum(b - 35, 0); turn = turn + k * (.25 * back - .12 * up)
    return f, side, turn


def joints(rig, q):
    """{(場所, 角度の名前): (F,)} → {骨: 親から見た回転 (F,3,3)}"""
    from ..move import girdle
    F = len(q["体", "前へ"]); g = lambda a, b: q[a, b]; tr = lambda m: np.swapaxes(m, -1, -2); w = np.clip(g("体", "つながり"), 0, 1); f, side, turn = (w * v for v in rhythm(q)); B = deg(Z, g("体", "回す")) @ deg(X, -g("体", "横へ")) @ deg(Y, g("体", "前へ")); P = deg(Z, turn) @ deg(X, side) @ deg(Y, f); S = np.repeat(np.eye(3)[None], F, 0); out = {"Pelvis": B @ P}
    for a, c, b in SHARE: S = S @ deg(Z, g("背骨", "ひねる") * b) @ deg(X, -g("背骨", "横へ") * a) @ deg(Y, g("背骨", "前へ") * c)
    T = tr(P) @ S; v = log(T); r1, r2 = exp(v * SHARE[0]), exp(v * SHARE[1]); out |= {"Spine": r1, "Chest": r2, "UpperChest": tr(r1 @ r2) @ T}      # 骨盤が動いた分は背骨が戻して、胸を立てておく
    for b in ("Neck", "Head"): out[b] = deg(Z, g("首", "ひねる") / 2) @ deg(X, -g("首", "横へ") / 2) @ deg(Y, g("首", "前へ") / 2)
    for sd, s in (("L", 1), ("R", -1)):
        k = "脚" + sd; a0, t0 = rest(rig, sd); out[f"UpperLeg.{sd}"] = tr(P) @ deg(Y, -g(k, "上げる")) @ deg(X, s * g(k, "開く")) @ deg(Z, s * g(k, "外へ回す")); out[f"LowerLeg.{sd}"] = deg(Y, g(k, "ひざ")); out[f"Foot.{sd}"] = deg(Y, g(k, "足首") - a0) @ deg(X, -s * g(k, "足首を内へ")) @ deg(Z, s * g(k, "足首をひねる")); out[f"Toes.{sd}"] = deg(Y, -(g(k, "つま先") - t0))
        k = "腕" + sd; e, a = np.radians(g(k, "上げる")), np.radians(g(k, "前へ")); d = np.stack([np.sin(e) * np.sin(a), s * np.sin(e) * np.cos(a), -np.cos(e)], -1); C = girdle.turn(d, s, g(k, "肩を後ろへ"), g(k, "肩を上へ"))
        out[f"Shoulder.{sd}"] = C; out[f"UpperArm.{sd}"] = tr(C) @ _aim(np.array([0., s, 0.]), d) @ deg(Y, g(k, "ねじる")); out[f"Forearm.{sd}"] = deg(Z, -s * g(k, "ひじ")); out[f"Hand.{sd}"] = deg(Y, g(k, "手のひら")) @ deg(X, -s * g(k, "手首")) @ deg(Z, -s * g(k, "手首を横へ"))
    return {b: r for b, r in out.items() if b in rig.i}


def _aim(a, d):
    """向き a を d (F,3) へ向ける、最短の回転"""
    d = unit(d); x = np.cross(a[None], d); n = np.linalg.norm(x, axis=1); return exp(np.where(n[:, None] > 1e-9, x / np.maximum(n, 1e-9)[:, None], [1., 0, 0]) * np.arctan2(n, d @ a)[:, None])


def world(rig, local):
    """親から見た回転 → rig.fk に渡す世界の回転"""
    F = len(local["Pelvis"]); I = np.repeat(np.eye(3)[None], F, 0); D, G = [I] * len(rig.names), {}
    for k, n in enumerate(rig.names):
        D[k] = D[rig.p[k]] if rig.p[k] >= 0 else I
        if n in local: G[n] = D[k] = D[k] @ local[n]
    return G


def path(body, st, touch, dt):
    """床を押す点が、着いている足の真ん中に来る重心の道筋（コマ, 2）。重心 c の式 c − (高さ/重力) c'' ＝ 足の真ん中 − 回る勢いの分、を全部のコマで一度に解く"""
    from scipy.linalg import solve_banded

    from ..move import body as B
    from ..move.tools import smooth
    F = len(st["com"]); pts, on = B.support(body, st, touch); mid = (pts * on[..., None]).sum(1) / np.maximum(on.sum(1), 1)[:, None]; c = st["com"][:, :2]; w = np.maximum(smooth(st["com"][:, 2], .08 / dt), .2) / G9; rest_ = smooth(B.zmp(st, body, dt)[0] - (c - w[:, None] * acc(c, dt)), .08 / dt); k = w / dt ** 2; A = np.zeros((3, F)); A[1] = 1 + 2 * k; A[0, 1:] = -k[:-1]; A[2, :-1] = -k[1:]; A[1, 0] = A[1, -1] = 1; A[0, 1] = A[2, -2] = 0
    goal = mid - rest_; goal[[0, -1]] = mid[[0, -1]]; return solve_banded((1, 1), A, goal)


def stand(rig, scale, G, feet, fps, still=False, rounds=3):
    """feet（"L"・"R"・"LR"）の足を床に平らに着け、体を足首のまわりに傾けて、床を押す点を足の真ん中へ乗せる → (G, 腰の位置, 着いている足, 傾けた角度)。
    動いている間は、押す点が足の真ん中に来る重心の道筋を先に解き（倒立した振り子の式）、その道筋へ体を傾ける。1コマずつ直すと、細かい揺れが増幅して発散する"""
    from ..move import body as B
    F = len(G["Pelvis"]); body = B.Body(rig, scale); G = dict(G); dt = 1 / fps; feet = [s for s in feet]; i = [rig.i[f"Foot.{s}"] for s in feet]; keep = {f"{b}.{s}" for s in feet for b in ("Foot", "Toes")}; names = [rig.names[k] for k in i]
    for s in feet:      # 足先は、ももと同じ向き（ひざを曲げた脚は、ももの前後が決まらないときだけ、すねで決める）
        v = G[f"UpperLeg.{s}"][:, :, 0]; v = np.where(np.hypot(v[:, 0], v[:, 1])[:, None] > .35, v, G["Pelvis"][:, :, 0]); R = deg(Z, np.degrees(np.unwrap(np.arctan2(v[:, 1], v[:, 0])))); G[f"Foot.{s}"] = R; G[f"Toes.{s}"] = R.copy()
    touch = {s: np.full(F, s in feet) for s in "LR"}; at = np.mean([rig.H[k] for k in i], 0) * [1, 1, 0] + [0, 0, body.sh.ankle]; axes = (0, 1) if len(feet) == 1 else (1,)
    def go(x):
        L = exp(np.c_[x, np.zeros(F)]); H = {n: (r if n in keep else L @ r) for n, r in G.items()}; P = rig.fk_subset(H, np.zeros((F, 3)), names)[1]; return H, at - np.mean([P[k] for k in i], 0)
    com = lambda x: body.com(*rig.fk(*go(x)))[:, :2] * scale
    def reach(x, goal):      # 重心を goal へ持って行く傾き
        for _ in range(4):
            c = com(x); J = np.zeros((F, 2, 2)); h = .01
            for a in axes: J[:, :, a] = (com(x + h * np.eye(2)[a]) - c) / h
            e = c - goal; st = np.linalg.solve(J, e[..., None])[..., 0] if len(axes) == 2 else np.c_[np.zeros(F), e[:, 0] / np.where(np.abs(J[:, 0, 1]) > .05, J[:, 0, 1], .9)]; x = np.clip(x - np.clip(st, -.2, .2), -.8, .8)
        return x
    H, p = go(np.zeros((F, 2))); pts, on = B.support(body, body.state(H, p, dt), touch); mid = (pts * on[..., None]).sum(1) / np.maximum(on.sum(1), 1)[:, None]; x = reach(np.zeros((F, 2)), mid)
    if not still and F > 6:
        for _ in range(rounds):
            x = reach(x, path(body, body.state(*go(x), dt), touch, dt))
    return *go(x), touch, np.degrees(np.linalg.norm(x, axis=1))


def lift(rig, G, pel, side, dt):
    """床から離れる側の足 side（"L"・"R"）が、上がり始めと着く間際に、伸びたつま先を床へ突っ込まないように、足首を起こす → G"""
    from ..move.shape import of
    from ..move.tools import smooth, sole_points
    G = dict(G); X = sole_points(of(rig)); i, j = rig.i[f"Foot.{side}"], rig.i[f"Toes.{side}"]; more = np.zeros(len(pel))
    for _ in range(4):
        D, P = rig.fk_subset(G, pel, [rig.names[i], rig.names[j]]); q = np.einsum("fij,nj->fni", D[i], X); z = P[i][:, None, 2] + q[..., 2]; k = z.argmin(1); low = z.min(1); arm = q[np.arange(len(k)), k]; run = np.einsum("fi,fi->f", arm, D[i][:, :, 0])
        if low.min() > -.0005: break
        a = np.where(low < 0, np.degrees(low / np.where(np.abs(run) > .03, run, .03)), 0.); a = np.where(np.abs(smooth(a, .04 / dt)) > np.abs(a), smooth(a, .04 / dt), a); R = np.stack([deg(v, t) for v, t in zip(D[i][:, :, 1], a)])
        for n in (f"Foot.{side}", f"Toes.{side}"): G[n] = R @ G[n]
    return G


def plant(rig, G, pel, dt, scale=1., touch=None, rounds=4):
    """両足で立つ動きで、足が床を滑らないよう、いちばん開いたときの足の場所に両足を留めて、脚を解き直す。届かない所は腰を下げる。
    脚を解き直すと重心が動くので、足を留めたまま、床を押す点が足の真ん中へ戻るように腰を水平に寄せる → (G, 腰の位置)"""
    from ..move import body as B
    from ..move.tools import legs, smooth
    G = {k: v.copy() for k, v in G.items()}; pel = pel.copy(); F = len(pel); P = rig.fk(G, pel)[1]; i = {s: rig.i[f"Foot.{s}"] for s in "LR"}; k = int(np.abs(P[i["L"], :, 1] - P[i["R"], :, 1]).argmax()); feet = {}
    for s in "LR":
        feet[s] = np.repeat(P[i[s], k][None], F, 0)
        for b in ("Foot", "Toes"): G[f"{b}.{s}"] = np.repeat(G[f"{b}.{s}"][k][None], F, 0)
    pel[:, 1] += (feet["L"][:, 1] + feet["R"][:, 1] - P[i["L"], :, 1] - P[i["R"], :, 1]) / 2; P = rig.fk(G, pel)[1]; drop = np.zeros(F)
    for s in "LR": H = P[rig.i[f"UpperLeg.{s}"]]; L = sum(np.linalg.norm(rig.H[rig.i[f"{b}.{s}"]] - rig.H[rig.i[f"{a}.{s}"]]) for a, b in (("UpperLeg", "LowerLeg"), ("LowerLeg", "Foot"))) * .997; v = feet[s] - H; drop = np.maximum(drop, -v[:, 2] - np.sqrt(np.maximum(L * L - v[:, 0] ** 2 - v[:, 1] ** 2, 1e-6)))
    pel[:, 2] -= np.maximum(smooth(np.maximum(drop, 0), .05 / dt), np.maximum(drop, 0)); legs(rig, G, pel, feet, dt=dt); body = B.Body(rig, scale)
    for _ in range(rounds if touch else 0):
        st = body.state(G, pel, dt); e = path(body, st, touch, dt) - st["com"][:, :2]
        if np.abs(e).max() < .002: break
        pel[:, :2] += smooth(np.clip(e, -.05, .05), .06 / dt) / scale; legs(rig, G, pel, feet, dt=dt)
    return G, pel


def forces(rig, scale, G, pel, touch, fps):
    """全身の力の計算 → move/body.py の検査の表に、腰と肩の力を足した物"""
    from ..move import body as B
    body = B.Body(rig, scale); dt = 1 / fps; r = B.inspect(body, G, pel, touch, dt); st = body.state(G, pel, dt); names = [s[0] for s in B.SEG]; g = np.array([0, 0, G9]); A = np.stack([acc(st["C"][:, j], dt) for j in range(len(names))], 1); dH = diff(np.einsum("fsij,fsj->fsi", st["Is"], st["w"]), dt); up = {}
    for n, bone, parts in [("腰", "Spine", [n for n in names if n.split(".")[0] in ("Head", "UpperChest", "Chest", "UpperArm", "Forearm", "Hand")])] + [("肩", f"UpperArm.{s}", [f"{b}.{s}" for b in ("UpperArm", "Forearm", "Hand") if f"{b}.{s}" in names]) for s in "LR"]:
        p = st["P"][rig.i[bone]] * body.k; t = sum(np.cross(st["C"][:, names.index(x)] - p, body.m[names.index(x)] * (A[:, names.index(x)] + g)) + dH[:, names.index(x)] for x in parts); v = np.linalg.norm(t, axis=1) / body.mass; v[[0, -1]] = 0; up[n] = max(up.get(n, 0.), round(float(B.held(v, dt).max()), 2))
    r["upper_force_Nm_per_kg"] = up; return r
