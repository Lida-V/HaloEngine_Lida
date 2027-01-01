# Copyright (c) 2026 Lida
"""立ったまま、開き口のホックを下から外し（腰のホックを最後に、両手で）、口を開き、腰の下まで押し下げて落とす"""
import copy
import numpy as np
from ..move.tools import ss5, unit
from . import act
from .act import FPS, SIDE, lbs, noarms
from ..core.rig import Rig
from .garment import attach, ring_at, side_of
from .solver import Body, Grip, say
ARRIVE, STEP, BACK, OPEN, GO, END = 1.05, .36, .04, .50, .06, 7.0      # 秒：手が着く・1つ外す間・腰へ戻る・口を開く・離す・終わり
SLIDE = [(38., 2.), (58., -18.), (78., -42.), (92., -68.), (95., -95.)]; DS, PUSH = 2 / 15, .90      # 口を開いた後、手を縁に沿って腰の横へ滑らせる（左手, 右手 の角度）・1つの持ち替えの秒・押し下げる秒


def times(o):
    """外す時刻（下のホックから）・腰へ戻る・口が開く・横まで滑らせた・押し下げて離す"""
    off = [ARRIVE + .28 + STEP * k for k in range(o["c"].opening["hooks"])]; top = off[-1] + BACK; wide = round((top + OPEN) * FPS) / FPS; side = wide + DS * len(SLIDE); return off, top, wide, side, side + PUSH


def spots(X, o):
    """ホックごとの場所（上から）と、その所の体の外の向き"""
    p = np.vstack(list(o["pairs"].values())); q = p[np.argsort(-o["V"][p[:, 0], 2])]; z = o["V"][q[:, 0], 2]; e = np.linspace(z.max() - .004, z.min() + .01, o["c"].opening["hooks"] + 1); C = X[q].mean(1); return np.stack([np.interp(e[:-1][::-1], z[::-1], C[::-1, i])[::-1] for i in range(3)], 1)


def lane(t, keys):
    """[(秒, 場所), …] をなめらかにつなぐ"""
    T = np.array([k for k, _ in keys]); P = np.array([p for _, p in keys], float); i = np.clip(np.searchsorted(T, t, side="right") - 1, 0, len(T) - 2); return P[i] + (P[i + 1] - P[i]) * np.stack([ss5(T[j], T[j + 1], np.array([x]))[0] for j, x in zip(i, t)])[:, None]


def plan(t, C, o):
    """C: ホックの場所（上から）"""
    c = o["c"]; n_ = c.opening["hooks"]; OFF, TOP, WIDE, SIDES, LET = times(o); a = np.radians(c.opening["angle"]); n, m = np.array([np.cos(a), np.sin(a), 0]), np.array([-np.sin(a), np.cos(a), 0]); out = C + n * .006; P = {}
    for i, (s, g) in enumerate((("L", 1), ("R", -1))):
        near = lambda k: out[k] + m * g * .015; mir = np.array([1, g, 1.]); k0 = [(0, SIDE * mir), (.15, SIDE * mir), (.70, near(n_ - 1) + n * .09 + m * g * .05), (ARRIVE, near(n_ - 1))]
        for q in range(n_): j = n_ - 1 - q; k0 += [(OFF[q] - .02, near(j))] + ([(OFF[q] + .10, near(j) + n * .004 + m * g * .006), (OFF[q] + .20, near(j - 1) + n * .003)] if j else [])
        wide = near(0) + m * g * (.075 if g > 0 else .055) + n * (.012 if g > 0 else .02); down = np.array(c.hands["down"]) * mir      # down：腰のいちばん張った所の下。横から押し下げないと、後ろの輪が張った所に乗って止まる
        k0 += [(TOP, near(0)), (WIDE, wide)]
        for k, h in enumerate(SLIDE): v = o["V"][ring_at(o, h[i])].mean(0); k0.append((WIDE + DS * (k + 1), v + unit(v * [1, 1, 0]) * .012 - [0, 0, .015 * (k + 1)]))
        k0 += [(LET, down), (LET + GO, down), (LET + .35, down + [0, g * .10, .03]), (LET + 1.0, SIDE * mir), (END + 1, SIDE * mir)]; P[s] = lane(t, k0)
    w = ss5(.2, .9, t) * (1 - ss5(WIDE, SIDES, t)); w3 = w[:, None]; look = ss5(.2, .9, t) * (1 - ss5(LET + .2, LET + .9, t)); st = lambda v: np.tile(np.asarray(v, float), (len(t), 1)); q = dict(path=P, look=16 * look, lean=c.hands["lean"] * ss5(WIDE - .1, LET - .15, t) * (1 - ss5(LET + .3, LET + 1.2, t)), grip={}, palm={}, aim={}, pole={}, hold={})
    for s, g in (("L", 1), ("R", -1)):
        q["palm"][s] = unit(st([0, -g, 0]) * (1 - w3) + st([-.80, -g * .60, -.05]) * w3); q["aim"][s] = unit(st([.1, 0, -1]) * (1 - w3) + st([-.30, -g * .50, -.80]) * w3); q["pole"][s] = st([-1, g * .35, -.15]) * (1 - w3) + st([-.45, g * 1., -.05]) * w3; q["grip"][s] = ss5(.75, ARRIVE, t) * (1 - ss5(LET, LET + .2, t)); q["hold"][s] = ss5(TOP - .05, TOP + .05, t) * (1 - ss5(LET + .5, LET + .6, t))
    return q


def edges_(o, n):
    """手が持つ、開き口の上の縁の点（左手＝脇の側、右手＝内側）"""
    pick = lambda v: np.flatnonzero(np.linalg.norm(o["V"][:n] - o["V"][v], axis=1) < .020); c = o["c"]; s, _ = side_of(o["V"], c.opening["angle"]); a, b = (pick(o["pairs"][c.band][0][k]) for k in (1, 0)); return a[s[a] > 0], b[s[b] < 0]


def follow(path, X, segs):
    """持っている間は、計算で出た布に手を合わせる。segs: [(始めのコマ, 終わりのコマ, (左手の点, 右手の点), 手の布からのずれ {L,R} か None)]"""
    out = {}
    for i, s in enumerate("LR"):
        y = path[s].copy()
        for a, b, h, d in segs: v = X[a:b + 1][:, h[i]].mean(1); y[a:b + 1] = v + (unit(v * [1, 1, 0]) * .006 if d is None else d[s])
        a, b = segs[0][0], segs[-1][1]; z = np.stack([np.convolve(np.pad(y[:, j], 2, "edge"), np.ones(5) / 5, "valid") for j in range(3)], 1); d_ = z[b] - path[s][b]; k = np.arange(len(y)) - b; out[s] = path[s] + d_ * np.where(k > 0, 1 - ss5(0, 15, k.astype(float)), 0)[:, None]; out[s][a:b + 1] = z[a:b + 1]      # 離した後は、0.5秒かけて元の道へ戻す
    return out


def show(t, X, o):
    """描くための手の計画。持っている間は、計算で出た布に付いて行く"""
    p = plan(t, spots(X[0][0], o), o); _, TOP, WIDE, SIDES, LET = times(o); F = [int(round(x * FPS)) for x in (TOP, WIDE)] + [int(round((WIDE + DS * (k + 1)) * FPS)) for k in range(len(SLIDE))]; H = [[ring_at(o, l), ring_at(o, r)] for l, r in SLIDE]; e = int(round(LET * FPS)); b = min(e, len(t) - 1); a = F[0]; up = edges_(o, len(X[0][0])); off_ = {s: p["path"][s][a] - X[0][a][i].mean(0) for s, i in zip("LR", up)}
    real = follow(p["path"], X[0], [(a, F[1], up, off_)] + [(F[k + 1], F[k + 2], h, None) for k, h in enumerate(H)] + [(F[-1], b, H[-1], None)]); return lambda rig, d: act.solve(rig, t, d["parts"]["Face.Skin"], o["c"].hands["waist"], plan=p, real=real)


def run(d, o, base, B, now, out, solve):
    """base: 立った場面。now: 服ごとの、始めの形 → 服ごとの (コマ, 点, 3) と、計算の報告"""
    n_ = o["c"].opening["hooks"]; OFF, TOP, WIDE, SIDES, LET = times(o); t = np.arange(0, END + 1e-6, 1 / FPS); rig = Rig(d["bones"]); BV, BT, BW = B; _, _, D, P, info = act.solve(rig, t, d["parts"]["Face.Skin"], o["c"].hands["waist"], plan=plan(t, spots(now[0], o), o)); BC = noarms(rig, BT, BW); track = np.stack([lbs(rig, BV, BW, D, P, f) for f in range(len(t))]); FR = lambda x: int(round(x * FPS)); a = FR(OFF[0]); L = [[np.repeat(x[None], a, 0)] for x in now]; R = []

    def stage(name, b, left, hold=None, start=None, strength=30., reach=False):
        """a〜b コマを解く。left: 残っているホック。hold: 左右の手が持つ点（手の道に付いて行く）。start: 手が動き始めるコマ。reach: 終わりに、布を手の目標の所まで運ぶ"""
        nonlocal now, a
        s = copy.copy(base); s.clothes = [copy.copy(c) for c in base.clothes]; s.seconds = (b - a) / FPS; tt = np.arange(b - a + 1) / FPS; s.settle = 1 / 60; s.bodies = [Body("体", BC, tt, track[a:b + 1], friction=.1)]
        for c, x in zip(s.clothes, now): c.V = x
        s.clothes[0].grips = []; attach(s, o, left)
        for n, i in zip("LR", hold or ()): q = info[f"道{n}"]; g = max(start or a, a); e = q[b] - unit(q[b] * [1, 1, 0]) * .006 - now[0][i].mean(0) - (q[b] - q[g]) if reach else np.zeros(3); u = ss5(0, 1, np.arange(b - a + 1) / (b - a)); Y = np.stack([now[0][i] + q[max(f, g)] - q[g] + e * u[f - a] for f in range(a, b + 1)]); s.clothes[0].grips.append(Grip(f"手{n}", i, tt, Y, tt[-1] + .3, strength))
        r = solve(s, out / name); R.append(r["report"]); say("外す", name, "前の結果を使用" if r["report"].get("reused") else f"{r['report']['solve_seconds']} 秒"); X = list(r["clothes"].values()); [L[i].append(x[:-1]) for i, x in enumerate(X)]; now = [x[-1].astype(float) for x in X]; a = b
    for k in range(1, n_): stage(f"off_hook{k}", FR(OFF[k]), k - n_)
    stage("off_open", FR(WIDE), 0, edges_(o, len(now[0])), FR(TOP), 12.); H = [[ring_at(o, l), ring_at(o, r)] for l, r in SLIDE]
    for k, h in enumerate(H): stage(f"off_slide{k}", FR(WIDE + DS * (k + 1)), 0, h)
    stage("off_push", FR(LET), 0, H[-1], reach=True); stage("off_fall", len(t) - 1, 0); return [np.concatenate(x + [y[None]]).astype("f4") for x, y in zip(L, now)], R
