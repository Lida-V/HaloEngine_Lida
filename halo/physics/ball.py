# Copyright (c) 2026 Lida
"""1つの球（競技のボール）の飛行・跳ね返り・転がり。世界の座標 m・kg・秒。

重力、速さで変わる空気抵抗、回転による曲がり、地面の種類ごとの跳ね返りと摩擦、転がりの抵抗、斜面、置いてある物の面との衝突を解く。
剛体の世界（world.RigidWorld）には空気・回転と摩擦のつながり・転がりの抵抗・起伏のある地面が無いので、球だけを別に解く。球は中が空（慣性 2/3 m r²）で、固くてつぶれない。

SURFACE と BALLS の値は【仮】。公開されているボールの規格・測定の範囲から選んだ代表値で、特定の製品や芝を測った物ではない"""
import math
from dataclasses import dataclass

import numpy as np

G, AIR, STEP = 9.81, 1.2, 1 / 240      # 重力 m/秒²、空気の密度 kg/m³、計算のきざみの上限 秒
# 地面の種類: (跳ね返り, 摩擦, 転がりの減速 m/秒²)
SURFACE = dict(grass=(.60, .55, .9), dirt=(.62, .55, .6), stone=(.76, .50, .25), wood=(.76, .45, .2), sand=(.20, .60, 3.5), snow=(.22, .35, 2.5))
WALL = (.70, .45)       # 置いてある物の面（跳ね返り, 摩擦）
STILL = .25             # これより遅い当たりは跳ねない m/秒


@dataclass
class Kind:
    mass: float = .43
    radius: float = .11


def turn(n, a):
    """軸 n のまわりに a ラジアン回す行列"""
    x, y, z = n; K = np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]]); return np.eye(3) + math.sin(a) * K + (1 - math.cos(a)) * K @ K


def drag(speed):
    """抗力係数。速いと空気の流れが切り替わって小さくなる"""
    x = min(max((speed - 9.) / 7., 0.), 1.); return .47 - .25 * x * x * (3 - 2 * x)


class Field:
    """ボールが当たる物。height(x, y) は地面の高さ、kind(x, y) は地面の種類、tree は置いてある物の面（geom.Tree）か None"""
    def __init__(s, height=None, kind=None, tree=None): s.height = height or (lambda x, y: 0.); s.kind = kind or (lambda x, y: "grass"); s.tree = tree

    @classmethod
    def of(cls, stage, tree=None):
        w = stage.world
        if w is None: return cls()
        if tree is None:
            from ..world.contacts import solid_tree
            tree = solid_tree(w)[1]
        return cls(lambda x, y: float(stage.height(x, y)), w.underfoot, tree)

    def ground(s, p):
        """真下の地面 → (面までの距離の元になる高さ, 面の向き)"""
        x, y = float(p[0]), float(p[1]); z = s.height(x, y); h = .04; n = np.array([s.height(x - h, y) - s.height(x + h, y), s.height(x, y - h) - s.height(x, y + h), 2 * h]); return z, n / np.linalg.norm(n)


class Ball:
    """p 中心・v 速さ・w 回転（ラジアン/秒）・R 向き。step(field, dt) で進む"""
    def __init__(s, p, v=(0, 0, 0), w=(0, 0, 0), kind=None, R=None):
        s.p, s.v, s.w = (np.array(x, float) for x in (p, v, w)); s.kind = kind or Kind(); s.R = np.eye(3) if R is None else np.array(R, float); s.rest = False; s.hits = []; s.t = 0.

    def _hit(s, n, e, mu):
        """面 n に当たった。摩擦で、面の上の滑りと回転をやりとりする → 当たりの速さ"""
        r = s.kind.radius; vn = float(s.v @ n)
        if vn >= 0: return 0.
        bounce = -vn > STILL; slip = s.v - vn * n + np.cross(s.w, -r * n); u = float(np.linalg.norm(slip)); d = -min(mu * (1 + (e if bounce else 0.)) * -vn / u, .4) * slip if u > 1e-9 else np.zeros(3); s.v = s.v - vn * n * (1 + (e if bounce else 0.)) + d; s.w = s.w + 1.5 * np.cross(-r * n, d) / r ** 2; return -vn if bounce else 0.

    def _touch(s, n, depth, e, mu, pull):
        """面へ入った分を戻す。入った深さの間に重力でついた速さも引くので、跳ねる高さが、きざみの大きさで変わらない"""
        s.p = s.p + n * depth; vn = float(s.v @ n)
        true = -math.sqrt(max(vn * vn - 2 * pull * depth, 0.)) if vn < 0 else vn
        if true < -STILL: s.v = s.v + n * (true - vn)      # 弾まない当たりでは引かない。引くと面を押す力が0になり、摩擦も消える
        q = s._hit(n, e, mu)
        if q: s.hits.append(dict(t=round(s.t, 3), speed=round(q, 2), at=[round(float(x), 3) for x in s.p]))

    def step(s, field, dt):
        r, m = s.kind.radius, s.kind.mass; left = float(dt)
        while left > 1e-9 and not s.rest:
            speed = float(np.linalg.norm(s.v)); h = min(left, STEP, .35 * r / max(speed, 1e-6)); left -= h; s.t += h; k = .5 * AIR * math.pi * r * r / m; a = np.array([0., 0., -G]) - k * drag(speed) * speed * s.v; spin = float(np.linalg.norm(s.w))
            if speed > 1. and spin > .5: a = a + k * min(r * spin / speed, .33) * speed * np.cross(s.w / spin, s.v)      # 回転で曲がる
            old = s.v; s.p = s.p + s.v * h + .5 * a * h * h; s.v = s.v + a * h; angle = spin * h
            if angle > 1e-9: s.R = turn(s.w / spin, angle) @ s.R
            if field.tree is not None:
                y, t = field.tree.near(s.p[None]); d = s.p - y[0]; far = float(np.linalg.norm(d))
                if far < r: n = d / far if far > 1e-6 else field.tree.normal(t)[0]; s._touch(n, r - far, *WALL, max(G * float(n[2]), 0.))
            z = field.height(float(s.p[0]), float(s.p[1]))
            if s.p[2] - z < 1.6 * r:
                z, n = field.ground(s.p); gap = (s.p[2] - z) * n[2] - r
                if gap < 0:
                    e, mu, roll = SURFACE.get(field.kind(float(s.p[0]), float(s.p[1])), SURFACE["grass"]); s._touch(n, -gap, e, mu, G * n[2]); along = s.v - (s.v @ n) * n; u = float(np.linalg.norm(along))
                    if abs(float(s.v @ n)) < STILL:      # 地面の上：転がりの抵抗は、進みと回転を同じ割合で減らす
                        cut = min(roll * h / max(u, 1e-9), 1.); s.v = s.v - along * cut; s.w = s.w * (1 - cut)
                        if u < .04 and G * math.sqrt(max(1 - n[2] ** 2, 0.)) < roll: s.v = np.zeros(3); s.w = np.zeros(3); s.rest = True
        return s

    def push(s, at, vel, radius, height, e=.35):
        """立っている人物（縦の円柱）に当たったら、押し出して跳ねる"""
        d = s.p[:2] - np.asarray(at[:2], float); far = float(np.linalg.norm(d)); need = radius + s.kind.radius
        if far >= need or not at[2] - s.kind.radius < s.p[2] < at[2] + height: return False
        n = np.array([*(d / far if far > 1e-6 else (1., 0.)), 0.]); s.p = s.p + n * (need - far); x = float((s.v - np.array([*vel, 0.])) @ n)
        if x < 0: s.v = s.v - (1 + e) * x * n
        s.rest = False; return True

    def state(s): return dict(p=s.p.tolist(), v=s.v.tolist(), w=s.w.tolist(), R=s.R.tolist(), rest=s.rest, t=s.t, mass=s.kind.mass, radius=s.kind.radius)
    @classmethod
    def back(cls, q): b = cls(q["p"], q["v"], q["w"], Kind(q["mass"], q["radius"]), q["R"]); b.rest, b.t = bool(q["rest"]), float(q["t"]); return b


def fly(ball, field, frames, fps):
    """frames コマ分を進める → (中心 (F,3), 向き (F,3,3))。0コマ目は今の姿"""
    P, R = [ball.p.copy()], [ball.R.copy()]
    for _ in range(frames - 1): ball.step(field, 1 / fps); P.append(ball.p.copy()); R.append(ball.R.copy())
    return np.array(P), np.array(R)


def left(path, radius, held=(), fps=60, up=2):
    """動きの素材の道筋 (F,3) から、最後に手や足が触れたコマを探す。その後が重力だけの放物線か、地面の転がりになる所 → コマ。最後まで触れていれば F"""
    x = np.asarray(path, float); F = len(x); n = 2; g = np.zeros(3); g[up] = -G; free = np.ones(F, bool)
    if F > 2 * n + 1:
        a = (x[2 * n:] - 2 * x[n:-n] + x[:-2 * n]) * (fps / n) ** 2; low = x[n:-n, up] < radius + .03; side = np.delete(a, up, 1); free[n:-n] = np.where(low, np.linalg.norm(side, axis=1) < 4., np.linalg.norm(a - g, axis=1) < 2.5)
    k = np.flatnonzero(~free); k = int(k[-1]) + n + 1 if len(k) else 0; return min(max([k, *(b for _, b in held)]), F)
