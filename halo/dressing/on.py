# Copyright (c) 2026 Lida
"""床の服を両手で引き上げ、手を縁に沿って開き口へ滑らせ、口を合わせ、ホックを上から留めて手を離す"""
import copy
import numpy as np
from ..move.tools import slerp, ss5, unit
from . import act
from .act import FPS, SIDE, lbs, noarms
from ..core.rig import Rig
from .act import GRAB
from .garment import attach, ring_at
from .off import edges_, follow, lane, spots
from .solver import Body, Grip, say
T0 = 5.20                                        # 引き上げ終わり（ここまでは act の動き）
SLIDE = [(50., -30.), (72., -60.), (95., -90.), (115., -115.), (85., -75.), (50., -30.), (26., 10.)]; DS = 2 / 15      # 手が持つ所の角度（左手, 右手）と、1つの持ち替えの秒
# 先に腰の後ろ寄りまで回して、輪の後ろを着た高さへ上げ、すぐ前へ戻して閉じる。後ろが低いまま前の口を閉じると、輪が腰の張った所の下へ押し出される
SLIP, STAY = .10, .45                            # 服と体の摩擦：引き上げる間（手で浮かせている）・腰に当てた後（中に着た布の上で止まる）
MEET = T0 + DS * len(SLIDE); SHUT = MEET + .5
FR = lambda x: int(round(x * FPS))


def times(o):
    """留める時刻（腰のホックから）・手を離す・終わり"""
    on = [SHUT + .12 + .34 * k for k in range(o["c"].opening["hooks"])]; return on, on[-1] + .22, on[-1] + 1.82


def held(o): return [(ring_at(o, l), ring_at(o, r)) for l, r in SLIDE]


def paths(t, X, o):
    """T0 からあとの手の道（左手, 右手）。輪の点の、着た位置を通る"""
    c = o["c"]; ON, DONE, STOP = times(o); V = o["V"]; C = spots(V, o); a = np.radians(c.opening["angle"]); n, m = np.array([np.cos(a), np.sin(a), 0]), np.array([-np.sin(a), np.cos(a), 0]); P = {}
    for i, (s, g) in enumerate((("L", 1), ("R", -1))):
        near = lambda k: C[k] + n * .006 + m * g * .015; mir = np.array([1, g, 1.]); w = [V[h[i]].mean(0) for h in held(o)]; top = lambda p: p + unit(p * [1, 1, 0]) * .006; keys = [(T0, np.array(c.hands["waist"]) * mir)] + [(T0 + DS * (k + 1), top(p)) for k, p in enumerate(w)] + [(SHUT, near(0)), (ON[0], near(0))]
        for k in range(1, len(ON)): keys += [(ON[k - 1] + .06, near(k - 1) + n * .004), (ON[k - 1] + .20, near(k) + n * .003), (ON[k], near(k))]
        keys += [(DONE, near(len(ON) - 1)), (DONE + .35, near(len(ON) - 1) + n * .07 + m * g * .06), (DONE + 1.0, SIDE * mir), (STOP + 1, SIDE * mir)]; P[s] = lane(np.maximum(t, T0), keys)
    return P


def body(t, X, o, rig, d, real=None):
    """→ (G_, pel, D, P, info)。引き上げと、立って留める動きをつなぐ"""
    ON, DONE, _ = times(o); high = np.array(o["c"].hands["waist"]); skin = d["parts"]["Face.Skin"]; P = paths(t, X, o); w = ss5(T0, MEET, t) * (1 - ss5(DONE + .1, DONE + .9, t)); w3 = w[:, None]; st = lambda v: np.tile(np.asarray(v, float), (len(t), 1)); pl = dict(path=P, look=16 * w, grip={}, palm={}, aim={}, pole={}, hold={})
    for s, g in (("L", 1), ("R", -1)):
        pl["palm"][s] = unit(st([0, -g, 0]) * (1 - w3) + st([-.80, -g * .60, -.05]) * w3); pl["aim"][s] = unit(st([.1, 0, -1]) * (1 - w3) + st([-.30, -g * .50, -.80]) * w3); pl["pole"][s] = st([-1, g * .35, -.15]) * (1 - w3) + st([-.45, g * 1., -.05]) * w3; pl["grip"][s] = 1 - ss5(DONE, DONE + .25, t); pl["hold"][s] = 1 - ss5(SHUT, SHUT + .1, t)
    A_ = act.solve(rig, t, skin, high, low=low_(X, o), draw=.115, real=real); B_ = act.solve(rig, t, skin, high, plan=pl, real=real); u = ss5(T0 - .15, T0 + .15, t); G_ = {k: slerp(A_[0][k], B_[0][k], u) if k in B_[0] else A_[0][k] for k in A_[0]}; pel = A_[1] * (1 - u)[:, None] + B_[1] * u[:, None]; D, P_ = rig.fk(G_, pel); info = {**B_[4], **{f"道{s}": A_[4][f"道{s}"] * (1 - u)[:, None] + B_[4][f"道{s}"] * u[:, None] for s in "LR"}}; return G_, pel, D, P_, info


def low_(X, o):
    """床の輪の、手が持つ所（右手の分は、左右を裏返した座標で）"""
    a, b = held(o)[0]; return {"L": X[0][a].mean(0), "R": X[0][b].mean(0) * [1, -1, 1]}


def show(t, X, o):
    """描くための動き。引き上げと持ち替えの間は、つまんでいる布に手を合わせる"""
    start = [x[0] for x in X]; H = held(o); ON = times(o)[0]; w = [FR(T0)] + [FR(T0 + DS * (k + 1)) for k in range(len(H))]

    def move(rig, d):
        path = body(t, start, o, rig, d)[4]; path = {s: path[f"道{s}"] for s in "LR"}; k = FR(GRAB[1]); first = [(k, w[0], H[0], {s: path[s][k] - X[0][k][i].mean(0) for s, i in zip("LR", H[0])})]
        return body(t, start, o, rig, d, real=follow(path, X[0], first + [(w[i], w[i + 1], h, None) for i, h in enumerate(H)] + [(w[-1], FR(ON[1]), edges_(o, len(X[0][0])), None)]))
    return move


def run(d, o, base, B, now, out, solve):
    """now: 床に落ちた服の形 → 服ごとの (コマ, 点, 3) と、計算の報告"""
    ON, _, STOP = times(o); start = now; t = np.arange(0, STOP + 1e-6, 1 / FPS); rig = Rig(d["bones"]); BV, BT, BW = B; _, _, D, _, info = R_ = body(t, start, o, rig, d); P = R_[3]; BN = noarms(rig, BT, BW); H = held(o); V = o["V"]; track = np.stack([lbs(rig, BV, BW, D, P, f) for f in range(len(t))]); L = [[] for _ in now]; R = []; a = 0

    def stage(name, b, done, grips, rub=STAY):
        nonlocal now, a
        s = copy.copy(base); s.clothes = [copy.copy(c) for c in base.clothes]; s.seconds = (b - a) / FPS; s.settle = 1 / 60; tt = np.arange(b - a + 1) / FPS; s.bodies = [Body("体", BN, tt, track[a:b + 1], friction=rub)]
        for c, x in zip(s.clothes, now): c.V = x; c.friction = max(c.friction, rub)
        attach(s, o, done); s.clothes[0].grips = [Grip(n, i, tt[:len(Y)], Y, e / FPS, w) for n, i, Y, e, w in grips]; r = solve(s, out / name); R.append(r["report"]); say("留める", name, "前の結果を使用" if r["report"].get("reused") else f"{r['report']['solve_seconds']} 秒"); X = list(r["clothes"].values()); [L[i].append(x[:-1]) for i, x in enumerate(X)]; now = [x[-1].astype(float) for x in X]; a = b
    b = FR(T0); k1 = FR(GRAB[1]); g = []; w = ss5(*GRAB, t)
    for n, i in zip("LR", H[0]): q, R1, m = info[f"道{n}"], D[rig.i[f"Hand.{n}"]], now[0][i].mean(0); Y = np.stack([(now[0][i] - m) @ (R1[max(f, k1)] @ R1[k1].T).T + (m * (1 - w[f]) + q[k1] * w[f] if f <= k1 else q[f]) for f in range(b + 1)]); g.append((f"手{n}", i, Y, b + 9, 30.))
    stage("on_pull", b, 0, g, SLIP); to = lambda i, b: now[0][i][None] + (V[i] - now[0][i])[None] * ss5(0, 1, np.arange(b - a + 1) / (b - a))[:, None, None]
    for k, h in enumerate(H): b = FR(T0 + DS * (k + 1)); stage(f"on_slide{k}", b, 0, [(f"手{n}", i, to(i, b), b - a + 9, 30.) for n, i in zip("LR", h)])
    e = edges_(o, len(now[0])); b = FR(ON[0]); stage("on_shut", b, 0, [(f"手{n}", i, to(i, b), b - a + 9, 30.) for n, i in zip("LR", e)])
    for k in range(1, len(ON) + 1): b = FR(ON[k]) if k < len(ON) else len(t) - 1; stage(f"on_hook{k}", b, -k, [(f"手{n}", i, to(i, b), b - a + 9, 12.) for n, i in zip("LR", e)] if k < 2 else [])
    return [np.concatenate(x + [y[None]]).astype("f4") for x, y in zip(L, now)], R
