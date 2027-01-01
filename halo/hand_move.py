# Copyright (c) 2026 Lida
"""手と指を動かして、途中の形まで確かめる。止まった形の見比べは halo/hand.py。

  python -m halo.hand_move <作品>                       全部の動きを左右で測り、崩れを大きい順に出す（図は描かない）
  python -m halo.hand_move <作品> --only 握る つまむ      名前に合う動きだけ
  python -m halo.hand_move <作品> --sheet 図のフォルダ     動きごとに、途中の6コマ × 6方向（甲・手のひら・親指側・小指側・指先・斜め）の寄り
  python -m halo.hand_move <作品> --film 動画.mp4         同じ6方向を並べた動画
  python -m halo.hand_move <作品> --flesh 図のフォルダ     いちばん閉じた形で、今の補正と、肉の押し合いを解いた形（body/hand_flesh.py）を並べる
  python -m halo.hand_move --list                        動きの一覧

人物は、保存してある本番の人物（work/cache/notes/<作品>.pkl）を読むだけで、変えない。曲げの補正（Pose.*）は、描くときと同じ物を掛ける。
数が良くても見た目が良いとは限らない。必ず寄りの図を見る。試験は tests/hand_move_check.py"""
import argparse
import copy
import json
import sys
from pathlib import Path

import numpy as np

from .core.geom import Tree, normals, unit
from .core.render import orbit

FINGERS = ("Index", "Middle", "Ring", "Little")
DIGITS = ("Thumb",) + FINGERS
JP = dict(Thumb="親指", Index="人差し指", Middle="中指", Ring="薬指", Little="小指", Hand="手のひら")
FPS = 24
SCALE = .961      # 骨の座標 → 場面の大きさ。Shoot が人物の値へ替える
VIEWS = (("甲", 0, 0), ("手のひら", 180, 0), ("親指側", 90, 0), ("小指側", -90, 0), ("指先", 0, 88), ("斜め", 40, 25))      # (名前, 親指側へ回す度, 上から見る度)


def ease(t): t = np.clip(t, 0, 1); return t * t * (3 - 2 * t)


# ── 動き ─────────────────────────────────────────
# 1つの動きは、時刻 t（0〜1 の列）→ {骨（.L .R を除いた名前）: (F,3,3)}。回転は手の骨から見た向きで、手首だけは前腕から見た向き。

class Rigged:
    """片手の骨で、曲げ・開き・手首を回転にする"""
    def __init__(s, rig, side): s.rig, s.side, s.k = rig, side, 1 if side == "L" else -1

    def axis(s, f, q):
        from .body.fix import finger_axis
        return finger_axis(s.rig, f, s.k, q)

    def digit(s, f, bend, spread=0.):
        """bend: 節ごとの曲げ（度、手のひらの側が正。(3,) か (F,3)）、spread: 横の開き（度。中指から離れる側が正、中指は小指の側が正）"""
        from .move.tools import deg
        b = np.atleast_2d(np.asarray(bend, float)); sp = np.broadcast_to(np.asarray(spread, float), (len(b),)); way = s.k * (-1 if f == "Index" else 1); A = deg(np.array([0, 0, 1.]), way * sp) if f != "Thumb" else deg(unit(np.array([.35, 0., 1.])) * -s.k, sp); o = {}
        for q in (1, 2, 3): A = A @ deg(s.axis(f, q), b[:, q - 1]); o[f"{f}{q}"] = A
        return o

    def shape(s, name, amount, skin=None):
        """halo/body/hands.py の形。amount は (F,)"""
        from .body.hands import SHAPES, hand, meet
        skin = s.skin if skin is None else skin; q = SHAPES[name] if isinstance(name, str) else name; q = dict(meet(s.rig, q, s.side, skin), meet=False) if q.get("meet") else q; L = [hand(s.rig, q, s.side, float(a)) for a in amount]; return {n[:-2]: np.stack([g[n] for g in L]) for n in L[0]}

    def table(s, name, amount):
        """動画・ゲーム・踊りの手（move/tools.py の fingers。形は body/hands.py の MOTION）"""
        from .move.tools import fingers
        F = len(amount); G = {f"Hand.{x}": np.repeat(np.eye(3)[None], F, 0) for x in "LR"}; w = {k: amount for k in ("left", "right")}; fingers(s.rig, dict(left=name, right=name, weight=w), G, np.arange(F), F); return {n[:-2]: v for n, v in G.items() if n.endswith(s.side) and not n.startswith("Hand")}

    def wrist(s, bend=0., side=0., twist=0., F=1):
        """手首：bend 手のひら側へ（正）・甲側へ（負）、side 親指側へ（正）、twist 前腕のひねり（正で手のひらが前へ向く側）"""
        from .move.tools import deg
        e = lambda v: np.broadcast_to(np.asarray(v, float), (F,)); return deg([0, 1., 0], s.k * e(twist)) @ deg([-s.k, 0, 0], e(bend)) @ deg([0, 0, -s.k], e(side))


def _there(t): return ease(np.minimum(t, 1 - t) * 2 * 1.15)      # 行って戻る。まん中で少し止まる


def _solo(f, q, d): return lambda h, t: h.digit(f, np.eye(3)[q - 1] * d * _there(t)[:, None])


def _all(f_, h, t): return {k: v for f in FINGERS for k, v in f_(h, f, t).items()}


def _fold(h, t):
    """小指から1本ずつ折り、最後に親指。戻すときは親指から"""
    from .body.hands import SHAPES, closing
    o = {}; q = SHAPES["fist"]; u = np.where(t < .5, t * 2, (1 - t) * 2); n = {"Little": 0, "Ring": 1, "Middle": 2, "Index": 3, "Thumb": 4}
    for f, k in n.items():
        a = ease((u * 5.6 - k * 1.05) / 1.25)
        if f != "Thumb": o |= h.digit(f, np.array(q[f], float) * closing(h.rig, q, f, h.side) * a[:, None])
        else: o |= {n: v for n, v in h.shape("fist", np.where(a < 1, .4 + .6 * a, 1.) * (a > 0)).items() if n.startswith("Thumb")}
    return o


def _wave(h, t):
    """手を振る。指は、手首より少し遅れて付いてくる"""
    from .move.tools import lag
    F = len(t); dt = 2.4 / max(F - 1, 1); s = np.sin(2 * np.pi * 1.7 * t * 2.4) * ease(t * 5) * ease((1 - t) * 5); w = 24 * s; g = np.gradient(lag(w[:, None], dt, 3.2, .6)[:, 0], dt) / 40; o = {"Hand": h.wrist(0, w, 0, F)}
    for f, k in zip(FINGERS, (.8, .9, 1., 1.15)): o |= h.digit(f, np.stack([10 + 3 * np.abs(g) * k, 14 + 4 * np.abs(g) * k, 8 + 2 * np.abs(g) * k], 1), dict(Index=5, Middle=0, Ring=4, Little=9)[f] + (g * k * (-1 if f == "Index" else 1)) * .8)
    return o | {n: v for n, v in h.shape("soft", np.full(F, .8)).items() if n.startswith("Thumb")}


def _spread(d):
    def go(h, t): a = _there(t); return {k: v for f, w in (("Index", 1.), ("Middle", 0.), ("Ring", .8), ("Little", 1.5)) for k, v in h.digit(f, np.zeros((len(t), 3)), d * w * a).items()} | (h.digit("Thumb", np.zeros((len(t), 3)), .9 * d * a) if d > 0 else {})
    return go


def _pair(f):
    """親指とほかの指をつまむ。人差し指の形を、その指の寸法で解き直す"""
    def go(h, t):
        from .body.hands import SHAPES
        from .hand_move import meet_with
        q = meet_with(h.rig, f, h.side, h.skin); return h.shape(q, _there(t))
    return go


def with_wrist(fn, **w):
    def go(h, t): a = ease(t * 3) * ease((1 - t) * 3); return fn(h, np.clip(t, 0, 1)) | {"Hand": h.wrist(**{k: v * a for k, v in w.items()}, F=len(t))}
    return go


def meet_with(rig, f, side, skin=None):
    """親指と、f の指の先を合わせる形。人差し指のつまみ（hands.meet）と同じ解き方。skin があれば、実際の肌が触れる所まで寄せる"""
    from scipy.optimize import least_squares
    from .body.hands import SHAPES, arc, touch
    from .body.fix import finger_axis
    from .move.tools import deg
    memo = rig.__dict__.setdefault("_meet_with", {}); k = (f, side, id(skin))
    if k in memo: return memo[k]
    s = SHAPES["pinch"]; sg = 1 if side == "L" else -1; B = lambda g: np.array([rig.H[rig.i[f"{g}{q}.{side}"]] for q in (1, 2, 3)] + [rig.T[rig.i[f"{g}3.{side}"]]], float); I, M = B(f), B("Thumb"); d = unit(M[3] - M[1]); t0 = [unit(np.array(v) * [1, sg, 1]) for v in s["Thumb"]]; bend = unit(np.cross(t0[0], t0[2])); lean = unit(np.cross(bend, t0[1])); size = np.linalg.norm(I[3] - I[0]); gap = .17 * size
    c0 = dict(Index=(60, 38, 12), Middle=(62, 42, 16), Ring=(66, 48, 20), Little=(70, 50, 22))[f]
    def form(x): R = deg(bend, x[3]) @ deg(lean, x[4]); return np.array(c0) + [x[0], x[1], .4 * x[1]], [R @ deg(bend, x[5] * g) @ v for v, g in zip(t0, (0, .6, 1.))], x[2]
    def tips(x):
        c, t, sp = form(x); A, P = deg(np.array([0, 0, 1.]), sp), I[0]
        for q in (1, 2, 3): A = A @ deg(finger_axis(rig, f, sg, q), c[q - 1]); v = A @ (I[q] - I[q - 1]); a, P = P + v * .70, P + v
        n = A @ np.array([0, 0, -1.]); A, P = np.eye(3), M[0]
        for q in (1, 2, 3): A = arc(A @ d, t[q - 1]) @ A; v = A @ (M[q] - M[q - 1]); b, P = P + v * .60, P + v
        return a, n, b
    def miss(x): a, n, b = tips(x); return np.r_[(a + n * gap - b) / gap * 8, np.asarray(x) * [.03, .05, .12, .04, .04, .04]]
    x = np.zeros(6)
    for _ in range(1 if skin is None else 9):
        x = least_squares(miss, x, bounds=(-60, 60)).x; c, t, sp = form(x); q = {**{g: SHAPES["soft"][g] for g in FINGERS}, f: tuple(c), "Thumb": tuple(tuple(v * [1, sg, 1]) for v in t), "roll": s["roll"]}
        if skin is None or (off := touch(rig, q, side, skin, f)) < .0003: break
        gap -= .8 * off
    memo[k] = {**q, "miss_mm": float(np.linalg.norm((lambda a, n, b: a + n * gap - b)(*tips(x))) * 1000)}; return memo[k]


BEND = {1: 90, 2: 100, 3: 75}; BACK = {1: -20, 2: -8, 3: -12}; THUMB = {1: 35, 2: 50, 3: 70}; NUCKLE = {1: "付け根", 2: "第2関節", 3: "第1関節"}
MOVES = {}
for _f in FINGERS:
    for _q in (1, 2, 3): MOVES[f"{JP[_f]}の{NUCKLE[_q]}を曲げる"] = (1.2, _solo(_f, _q, BEND[_q]))
for _q in (1, 2, 3): MOVES[f"親指の{('付け根', '中の関節', '先の関節')[_q - 1]}を曲げる"] = (1.2, _solo("Thumb", _q, THUMB[_q]))
MOVES["4本の付け根を曲げる"] = (1.2, lambda h, t: _all(lambda h, f, t: h.digit(f, np.array([90., 0, 0]) * _there(t)[:, None]), h, t))
MOVES["4本の先だけを曲げる（かぎ）"] = (1.2, lambda h, t: _all(lambda h, f, t: h.digit(f, np.array([0, 100., 65.]) * _there(t)[:, None]), h, t))
MOVES["反らす"] = (1.2, lambda h, t: _all(lambda h, f, t: h.digit(f, np.array([BACK[1], BACK[2], BACK[3]]) * _there(t)[:, None]), h, t) | h.digit("Thumb", np.array([-10., -8., -20.]) * _there(t)[:, None]))
MOVES["指を開く"] = (1.4, _spread(12.)); MOVES["指を閉じる"] = (1.4, _spread(-3.))
MOVES["握る"] = (1.6, lambda h, t: h.shape("fist", _there(t))); MOVES["固く握る"] = (1.6, lambda h, t: h.shape("clench", _there(t)))
for _f in FINGERS: MOVES["つまむ" if _f == "Index" else f"親指と{JP[_f]}をつまむ"] = (1.4, (lambda h, t: h.shape("pinch", _there(t), h.skin)) if _f == "Index" else _pair(_f))
MOVES["指さし"] = (1.4, lambda h, t: h.shape("point", _there(t))); MOVES["ピース"] = (1.4, lambda h, t: h.shape("peace", _there(t))); MOVES["力を抜く"] = (1.4, lambda h, t: h.shape("hang", _there(t)))
MOVES["順に折る"] = (4., _fold); MOVES["手を振る"] = (2.4, _wave)
for _n, _w in (("手のひら側へ折って", dict(bend=60)), ("甲側へ反らせて", dict(bend=-55)), ("親指側へ傾けて", dict(side=20)), ("小指側へ傾けて", dict(side=-30)), ("ひねって", dict(twist=80))): MOVES[f"手首を{_n}握る"] = (1.6, with_wrist(lambda h, t: h.shape("fist", _there(t)), **_w))
for _n, _j in (("fist", "拳"), ("grip", "握り"), ("peace", "ピース"), ("cat", "ねこの手"), ("soft", "やわらかい手"), ("relax", "力を抜く"), ("open", "開く")): MOVES[f"動画の手：{_j}"] = (1.4, (lambda k: lambda h, t: h.table(k, _there(t)))(_n))


# ── 手だけの人物 ─────────────────────────────────────────

def small(p, keep):
    """部品 p から、面の印 keep の所だけを取り出した小さい部品"""
    g, T = np.unique(p.T[keep], return_inverse=True); o = copy.copy(p); at = np.full(len(p.V), -1); at[g] = np.arange(len(g)); o.V, o.T, o.mat, o.quads = p.V[g], T.reshape(-1, 3), np.asarray(p.mat)[keep], None
    for k in ("uv", "col", "ink", "ridge", "N", "Nk", "wind", "solid_xyz"):
        v = getattr(p, k, None)
        if v is not None and np.ndim(v): setattr(o, k, np.asarray(v)[g])
    if p.weld is not None: o.weld = np.unique(np.asarray(p.weld)[g], return_inverse=True)[1].ravel()
    o.W = {n: np.asarray(w)[g] for n, w in p.W.items() if np.asarray(w)[g].any()}; o.keys = {n: np.asarray(v)[g] for n, v in p.keys.items() if np.abs(np.asarray(v)[g]).max(initial=0) > 1e-8}; o.nkeys = {}
    for n, (i, d) in (p.nkeys or {}).items():
        j = at[np.asarray(i)]; k = j >= 0
        if k.any(): o.nkeys[n] = (j[k], np.asarray(d)[k])
    o.src = g; return o


def hands_of(base, side, reach=.55, clothes=False):
    """片手と前腕の先だけの人物。reach: 前腕のどこから先を残すか（ひじ 0〜手首 1）"""
    r = base.rig; b = copy.copy(base); b.parts = {}; a, w = (r.H[r.i[f"{n}.{side}"]] for n in ("Forearm", "Hand")); d = (w - a) / ((w - a) @ (w - a)); fine = {f"{f}{q}.{side}" for f in DIGITS for q in (1, 2, 3)} | {f"Hand.{side}"}
    for n, p in base.parts.items():
        if not p.W or not len(p.T) or not (p is base.face or n.startswith("Body_Nail") or clothes and n.startswith("袖口")): continue
        q = sum((np.asarray(v, float) for k, v in p.W.items() if k in fine or k.endswith("." + side) and k.startswith(("Forearm", "ElbowBend"))), np.zeros(len(p.V))); t = (q[p.T] > .9).all(1) & ((p.V[p.T] - a) @ d > reach).all(1)
        if t.any(): b.parts[n] = small(p, t)
    return b


class Bench:
    """片手を動かして、形を出し、測る台"""
    def __init__(s, base, side, clothes=False):
        from .body.hands import thumbs
        thumbs(base); s.full, s.side, s.base, s.rig = base, side, hands_of(base, side, clothes=clothes), base.rig; s.h = Rigged(base.rig, side); s.h.skin = base.face; s.h.bench, s.h.scale = s, SCALE; s.skin = s.base.face; s.nail = s.base.parts.get("Body_Nails"); s.W = {n: s._four(p) for n, p in s.base.parts.items()}; s._sides()

    def _four(s, p):
        """描画と同じ、1点4本までの重み"""
        k = [b for b in p.W if b in s.rig.i]; W = np.maximum(np.array([p.W[b] for b in k], float), 0)
        if len(k) > 4: W = np.where(W < np.sort(W, 0)[-4], 0, W)
        return np.array([s.rig.i[b] for b in k]), W / np.maximum(W.sum(0), 1e-12)

    def _sides(s):
        p = s.skin; s.g = p.weld if p.weld is not None else np.arange(len(p.V)); _, s.first = np.unique(s.g, return_index=True); s.G = s.g[p.T]; I, W = s.W[p.name]; name = np.array([s.rig.names[i].split(".")[0].rstrip("0123456789") for i in I]); s.digit = {f: W[name == f].sum(0) for f in DIGITS}; M = np.stack([s.digit[f] for f in DIGITS]); s.own = np.where(M.max(0) > .5, M.argmax(0), -1); s.face_own = np.where((s.own[p.T] == s.own[p.T][:, :1]).all(1), s.own[p.T][:, 0], -1)

    def solve(s, name, F=None):
        """動き → (回転, 位置)（骨, コマ）"""
        sec, fn = MOVES[name]; F = F or max(int(round(sec * FPS)) + 1, 3); t = np.linspace(0, 1, F); q = fn(s.h, t); hand = q.pop("Hand", np.repeat(np.eye(3)[None], F, 0)); G = {f"Hand.{s.side}": hand} | {f"{n}.{s.side}": hand @ (v if len(v) == F else np.repeat(v[:1], F, 0)) for n, v in q.items()}; return s.rig.fk(G, np.zeros((F, 3)))

    def _move(s, p, D, P, f):
        """1本の骨に固く付く部品（持つ物）の点"""
        b = s.rig.i[next(iter(p.W))]; return (p.V - s.rig.H[b]) @ D[b, f].T + P[b, f]

    def shape(s, p, D, P, f, fix=True, rest=False):
        """部品 p の、コマ f の点。rest: 骨で曲げる前の点も返す"""
        w = {k: float(v[0]) for k, v in s.full.drive(D[:, f:f + 1]).items()} if fix else {}; X = p.V + sum((p.keys[k] * v for k, v in w.items() if k in p.keys), np.zeros_like(p.V)); I, W = s.W[p.name]; out = np.zeros_like(X)
        for a, b in enumerate(I):
            i = np.flatnonzero(W[a])
            if len(i): out[i] += W[a, i, None] * ((X[i] - s.rig.H[b]) @ D[b, f].T + P[b, f])
        return (out, X, w) if rest else out


# ── 物を持つ ─────────────────────────────────────────

THINGS = {"運搬のコップ": (.030, .100), "コップ": (.030, .100), "剣の柄": (.0135, .16)}      # (半径, 長さ) m。立ったリダの大きさで。運搬のコップは、運搬・日常動作が今使っている持ち方（親指を横へ寝かせる。2人で渡しても手が重ならない）


def holding(bench, thing, scale):
    """円筒を持つ指の角度を、その手の寸法で解く（move/cup_contact.py。運搬の動きと同じ解き方）→ (握った節ごとの回転, 円筒の部品, すき間, 迎えに行く手の回転)"""
    from .core.geom import Material, Part
    from .move.cup_contact import Hand, finger_pose, fit, open_pose
    s = bench; memo = s.__dict__.setdefault("held", {})
    if thing in memo: return memo[thing]
    q = copy.copy(s.base); q.parts = {s.skin.name: s.skin}; h = Hand(q, scale, s.side); R_, H_ = THINGS[thing]; R, c, x, gap = fit(h, R_, H_, True, thing == "コップ"); r = s.rig; H = lambda n: r.H[r.i[f"{n}.{s.side}"]]; w = H("Hand")
    a = np.linspace(0, 2 * np.pi, 41)[:-1]; ring = np.stack([np.cos(a), np.sin(a)], 1); V = np.concatenate([np.c_[ring * R_, np.full(40, z)] for z in (-H_ / 2, H_ / 2)] + [[[0, 0, -H_ / 2], [0, 0, H_ / 2]]]); i = np.arange(40); j = (i + 1) % 40; T = np.concatenate([np.stack([i, j, j + 40], 1), np.stack([i, j + 40, i + 40], 1), np.stack([j, i, np.full(40, 80)], 1), np.stack([i + 40, j + 40, np.full(40, 81)], 1)])
    if np.linalg.det(R) < 0: T = T[:, ::-1]
    p = Part("持つ物", w + ((V + c) @ R) / scale, T, [Material(name="持つ物", color=(.55, .66, .80) if "コップ" in thing else (.30, .26, .36))], W={f"Hand.{s.side}": np.ones(len(V))}); go = lambda x: {n[:-2]: np.asarray(v)[None] for n, v in finger_pose(h, x).items()}; o = open_pose(x); o[1] -= 7 * (len(x) == 7); memo[thing] = go(x), p, gap, go(o); return memo[thing]      # 本番は手首を少し引いてから寄せる。ここは手首を動かさないので、代わりに親指を7度多く開く


def _hold(thing):
    """迎えに行く手（本番の運搬と同じ形）から握る。平らに開いた手から始めると、親指が物の中を通る"""
    def go(h, t):
        from .move.tools import slerp
        G, _, _, A = holding(h.bench, thing, h.scale); a = _there(t); return {n: slerp(np.repeat(A[n], len(t), 0), np.repeat(v, len(t), 0), a) for n, v in G.items()}
    return go


def touching(bench, thing, V, D, P, f):
    """持った円筒と、節ごとの (すき間 mm)。負は入り込み"""
    from .move.cup_contact import distance
    s = bench; q = holding(s, thing, s.h.scale)[1]; O = s._move(q, D, P, f); a, b = O[80], O[81]; ax = (b - a) / np.linalg.norm(b - a); c = (a + b) / 2; R_, H_ = (x / s.h.scale for x in THINGS[thing]); d = V - c; z = d @ ax; r = np.linalg.norm(d - z[:, None] * ax, axis=1); g = distance(np.stack([r, 0 * r, z], 1), R_, H_) * 1000 * s.h.scale; return {n: float(g[s.v_region == k].min()) for k, n in enumerate(s.names) if n != "Forearm"}


for _n in THINGS: MOVES[f"{_n}を持つ"] = (1.4, _hold(_n))
for _n, _w in (("手のひら側へ折って", dict(bend=45)), ("甲側へ反らせて", dict(bend=-45))): MOVES[f"手首を{_n}剣の柄を持つ"] = (1.6, with_wrist(_hold("剣の柄"), **_w))


# ── 測る ─────────────────────────────────────────
# どれも、曲げの補正を掛けた形で、休止の形と比べる。値の決め方【仮】は、寄りの図で見て気づく大きさから

LIMIT = dict(深さ=.6, 爪=.3, 浮き=.4, 断面=.70, 伸び=2.2, 裏返り=0, 陰影=35., 跳び=22., 親指=.97, 左右=.3, 離れ=.075, つまみ=1.2)      # これを超えたら（断面は下回ったら）崩れとして出す


CLOSE = ("握る", "拳", "握り", "ピース", "つまむ", "指さし", "順に折る")      # 親指が手のひらの前へ来る動き。来なければ、曲げの軸の符号を疑う（物を持つ形は、物の太さで変わるので見ない）


def rests(name):
    """閉じ終わったとき、親指が乗るはずの指。物を持つ・つまむ・指さしは、別の所に触れるので見ない"""
    if "持つ" in name: return ()
    return ("Ring",) if "ピース" in name else ("Index", "Middle") if any(w in name for w in ("握る", "動画の手：拳", "動画の手：握り", "順に折る")) else ()


def measure(bench, name, D=None, P=None, frames=None):
    """1つの動きを、コマごとに測る → {項目: [(コマ, 値, 場所)]}"""
    from .quality import pose as Q
    from .quality.cross import crossing
    s = bench; r = s.rig
    if D is None: D, P = s.solve(name)
    F = range(D.shape[1]) if frames is None else frames; p, g = s.skin, s.g; first = s.first; T, G = p.T, s.G
    if not hasattr(s, "tp"): _ready(s)
    thing = next((t for t in THINGS if t in name), None)      # 持つ物は、握った形だけでなく、閉じる途中の全部のコマで見る
    mate = next((x for x in FINGERS if JP[x] in name), "Index") if "つまむ" in name else None      # つまむ相手の指
    out = {k: [] for k in ("突き抜け", "爪が刺さる", "爪の沈み浮き", "つぶれ", "伸び", "裏返り", "陰影", "跳び")}; I, W = s.W[p.name]; last = None
    for f in F:
        V, X, w = s.shape(p, D, P, f, rest=True); A = np.zeros((len(first), 3)); A[g] = V
        c = crossing(V, T, GA=G, skipA=s.zero if "手首" in name else s.zero | (s.region == len(s.names) - 1)); ra, rb = s.region[c["i"]], s.region[c["j"]]; k = ~s.touching[ra, rb] & (c["length"] > 0); seen = {}
        for a, b in sorted({(min(x, y), max(x, y)) for x, y in zip(ra[k], rb[k])}):
            q = k & ((ra == a) & (rb == b) | (ra == b) & (rb == a)); L = float(c["length"][q].sum() * 1000); d = min(max(s.deep(V, a, b), s.deep(V, b, a)), L / 2); seen[a, b] = d, L      # 深さ d まで入れば、交わる線は 2d より長い。面の裏側を拾った読み違いを抑える
        if seen: (a, b), (d, L) = max(seen.items(), key=lambda x: x[1]); out["突き抜け"].append((f, d, f"{s.say(a)}と{s.say(b)}（交わる長さ {L:.0f}mm、ほか{len(seen) - 1}組）"))
        else: out["突き抜け"].append((f, 0., ""))
        if mate: a, c = (T[s.region == s.names.index(q + "3")] for q in ("Thumb", mate)); a = V[np.unique(a)]; out.setdefault("つまみの離れ", []).append((f, float(np.linalg.norm(Tree(V, c).near(a)[0] - a, axis=1).min() * 1000), f"親指と{JP[mate]}の先が離れている"))
        if s.nail is not None:
            N = s.shape(s.nail, D, P, f); c = crossing(N, s.nail.T, V, T, skipB=s.zero); na, sb = s.nail_of[c["i"]], s.region[c["j"]]; k = np.array([s.digit_of(y) != x or not s.names[y].endswith("3") for x, y in zip(na, sb)], bool); best = (0., "")
            for x, y in {(x, y) for x, y in zip(na[k], sb[k])}: d = min(s.deep(N, None, y, np.unique(s.nail.T[s.nail_of == x]), V), float(c["length"][k & (na == x) & (sb == y)].sum()) * 500); best = max(best, (d, f"{JP[DIGITS[x]]}の爪が{s.say(y)}へ"))
            c2 = crossing(N, s.nail.T, skipA=None, GA=s.nail.weld[s.nail.T] if s.nail.weld is not None else s.nail.T); k = s.nail_of[c2["i"]] != s.nail_of[c2["j"]]
            if k.any(): best = max(best, (float(c2["depth"][k].max() * 1000), "爪どうし"))
            out["爪が刺さる"].append((f, *best)); d = s.beds(V, N, s.bed) - s.bed0; j = int(np.abs(d).argmax()); out["爪の沈み浮き"].append((f, float(abs(d[j]) * 1000), JP[DIGITS[s.nail_v[s.bed[j]]]]))
        if thing: q = touching(s, thing, V, D, P, f); k = min(q, key=q.get); out.setdefault("物へ入る", []).append((f, max(-q[k], 0.), f"{s.say(s.names.index(k))}が{thing}へ"))
        B = np.zeros((s.tp.n, 3)); B[s.tp.g] = V; a = [(Q.loop_area(x["sec"], B)[0] / x["area"], f"{s.word(x['joint'])}の{'手前' if x['at'] < 0 else '先' if x['at'] > 0 else 'まん中'}") for x in s.secs]; m = min(a); out["つぶれ"].append((f, float(m[0]), m[1]))
        e = np.linalg.norm(A[s.E[:, 0]] - A[s.E[:, 1]], axis=1) / s.l0; j = int(e.argmax()); out["伸び"].append((f, float(np.quantile(e, .999)), f"最大{e[j]:.1f}倍 {s.near(s.mid[j])}"))
        M = np.einsum("fab,fb->fa", D[I[W.argmax(0)][T]][:, :, f].mean(1), s.n0); n = np.cross(V[T[:, 1]] - V[T[:, 0]], V[T[:, 2]] - V[T[:, 0]]); l = np.linalg.norm(n, axis=1); bad = ((n * M).sum(1) < -.2 * l) & ~s.zero; out["裏返り"].append((f, int(bad.sum()), s.near(p.V[T[bad]].mean(1).mean(0)) if bad.any() else ""))
        out["陰影"].append((f, *s.shade(D, P, f, V, X, w)))
        R = np.swapaxes(D[s.par, f], -1, -2) @ D[s.bones, f]
        if last is not None and f - last[0] == 1: t = np.degrees(np.arccos(np.clip((np.einsum("nij,nij->n", R, last[1]) - 1) / 2, -1, 1))); j = int(t.argmax()); out["跳び"].append((f, float(t[j]), s.word(r.names[s.bones[j]])))
        last = f, R
        if any(w in name for w in CLOSE):
            q = lambda n: r.i[f"{n}.{s.side}"]; at = lambda n, x: (x - r.H[q(n)]) @ D[q(n), f].T + P[q(n), f]; mid = (r.H[q("Hand")] + r.H[q("Middle1")]) / 2; tip = r.T[q("Thumb3")]; out.setdefault("親指の向き", []).append((f, float(np.linalg.norm(at("Thumb3", tip) - at("Hand", mid)) / np.linalg.norm(tip - mid)), "親指の先から手のひらのまん中まで"))
        if on := rests(name):
            tri = lambda L: T[np.isin(s.region, [s.names.index(x) for x in L])]; a = V[np.unique(tri(("Thumb2", "Thumb3")))]; g_ = float(np.linalg.norm(Tree(V, tri([f"{x}{k}" for x in on for k in (2, 3)])).near(a)[0] - a, axis=1).min()); wide = np.linalg.norm(r.H[r.i[f"Index1.{s.side}"]] - r.H[r.i[f"Little1.{s.side}"]]); out.setdefault("親指の浮き", []).append((f, g_ / wide, f"親指が、閉じた{'と'.join(JP[x] for x in on)}の背から {g_ * 1000:.1f}mm"))
    return out


def _ready(s):
    """測るための、休止の形の表"""
    from .quality import pose as Q
    from .quality.topo import Topo
    r, p, T = s.rig, s.skin, s.skin.T; sd = "." + s.side; s.names = ["Hand"] + [f"{f}{q}" for f in DIGITS for q in (1, 2, 3)] + ["Forearm"]; I, W = s.W[p.name]; top = I[W.argmax(0)]; at = {r.i[n + sd]: k for k, n in enumerate(s.names)}; v = np.array([at.get(int(i), len(s.names) - 1) for i in top]); q = v[T]; s.region = np.where(q[:, 1] == q[:, 2], q[:, 1], q[:, 0]); s.v_region = v
    n = len(s.names); s.touching = np.eye(n, dtype=bool)
    def link(a, b): a, b = s.names.index(a), s.names.index(b); s.touching[a, b] = s.touching[b, a] = True
    [link("Hand", f"{f}1") for f in DIGITS]; [link(f"{f}{q}", f"{f}{q + 1}") for f in DIGITS for q in (1, 2)]; link("Hand", "Forearm"); link("Thumb1", "Forearm"); link("Thumb1", "Index1")
    a = np.cross(p.V[T[:, 1]] - p.V[T[:, 0]], p.V[T[:, 2]] - p.V[T[:, 0]]); l = np.linalg.norm(a, axis=1); s.zero = l < 1e-12; s.n0 = a / np.maximum(l, 1e-15)[:, None]
    X = np.zeros((s.g.max() + 1, 3)); X[s.g] = p.V; E = np.unique(np.sort(np.concatenate([s.G[:, [0, 1]], s.G[:, [1, 2]], s.G[:, [2, 0]]]), 1), axis=0); L = np.linalg.norm(X[E[:, 0]] - X[E[:, 1]], axis=1); k = L > 2e-4; s.E, s.l0, s.mid = E[k], L[k], X[E[k]].mean(1); s.bones = np.array([r.i[n + sd] for n in s.names[:-1]]); s.par = np.array([r.p[i] for i in s.bones])
    s.tp = Topo(p); s.secs = [x for x in Q.sections({p.name: s.tp}, Q.Skin({p.name: p}, r), r, [f"{f}{q}{sd}" for f in FINGERS for q in (1, 2, 3)] + [f"Thumb{q}{sd}" for q in (2, 3)] + ["Hand" + sd]) if x["area"] > 0]
    if s.nail is not None:
        J, Z = s.W[s.nail.name]; o = J[Z.argmax(0)]; s.nail_v = np.array([DIGITS.index(r.names[i].split(".")[0][:-1]) for i in o]); s.nail_of = s.nail_v[s.nail.T[:, 0]]; d = s.beds(p.V, s.nail.V, np.arange(len(s.nail.V))); s.bed = np.flatnonzero(d < 6e-4); s.bed0 = d[s.bed]


def _beds(s, V, N, at):
    """爪の点 at から、その指の肌までの距離。ほかの指の肌は見ない（つまむと、触れている相手の指を拾って、浮いたと読み違える）"""
    d = np.zeros(len(at))
    for k in np.unique(s.nail_v[at]): i = s.nail_v[at] == k; x = N[at[i]]; d[i] = np.linalg.norm(Tree(V, s.skin.T[s.region == s.names.index(DIGITS[k] + "3")]).near(x)[0] - x, axis=1)
    return d


def _deep(s, V, a, b, points=None, W=None):
    """領域 a の点（points を渡すと、その点）が、領域 b の面の内側へ入った深さ mm"""
    X = V[s.v_region == a] if points is None else V[points]; W = V if W is None else W; T = s.skin.T[s.region == b]
    if not len(X) or not len(T): return 0.
    q, t = Tree(W, T).near(X); n = np.cross(W[T[:, 1]] - W[T[:, 0]], W[T[:, 2]] - W[T[:, 0]])[t]; n = n / np.maximum(np.linalg.norm(n, axis=1), 1e-15)[:, None]; d = X - q; m = np.linalg.norm(d, axis=1); h = (d * n).sum(1); k = (h < 0) & (-h > .85 * m) & (m < .008); return float(-h[k].min() * 1000) if k.any() else 0.


def _shade(s, D, P, f, V, X, w):
    """描く陰影の向きと、面の向きのずれ（度。99%の点がこの値まで）"""
    p = s.skin; g = s.g; T = p.T; nr = lambda V: normals(V, T, g); n0 = s.__dict__.setdefault("rest_n", nr(p.V)); N = (p.N if p.N is not None else n0) + nr(X) - n0
    for k, (i, d) in (p.nkeys or {}).items():
        if "*" in k: a, z = k.split("*"); q = w.get(a, 0.); q = 4 * q * w.get(z, 0.) if z else 0.
        else: q = w.get(k, 0.)
        if q > 1e-4: N[i] = N[i] + d * q
    I, W = s.W[p.name]; A = np.einsum("bn,bij->nij", W, D[I, f]); N = np.einsum("nij,nj->ni", A, N); N /= np.maximum(np.linalg.norm(N, axis=1), 1e-9)[:, None]; n = nr(V); o = np.degrees(np.arccos(np.clip((N * n).sum(1) / np.maximum(np.linalg.norm(n, axis=1), 1e-9), -1, 1))); on = s.v_region < len(s.names) - 1; o = np.where(on, o, 0) - s.__dict__.setdefault("rest_off", 0); q = float(np.quantile(o[on], .99)); j = int(o.argmax()); return q, f"最大{o[j]:.0f}度 {s.near(p.V[j])}"


def _near(s, x):
    """休止の点 x が、手のどこか"""
    r = s.rig; best = min(s.names[:-1], key=lambda n: np.linalg.norm(x - r.H[r.i[f"{n}.{s.side}"]])); return s.word(best) + "のまわり"


def _word(s, n):
    n = n.split(".")[0]
    if n == "Hand": return "手首"
    f, q = n[:-1], int(n[-1]); return JP[f] + (("付け根", "中の関節", "先の関節") if f == "Thumb" else ("付け根", "第2関節", "第1関節"))[q - 1].join(("の", ""))


def _say(s, k):
    n = s.names[k]; return dict(Hand="手のひら", Forearm="前腕").get(n) or JP[n[:-1]] + ("の根元の節", "の中の節", "の先の節")[int(n[-1]) - 1]


Bench.deep, Bench.beds, Bench.shade, Bench.near, Bench.word, Bench.say = _deep, _beds, _shade, _near, _word, _say
Bench.digit_of = lambda s, k: DIGITS.index(s.names[k][:-1]) if s.names[k] not in ("Hand", "Forearm") else -1


SOFT = ("陰影",)


def faults(m):
    """測った物 → 崩れ [(重さ, 項目, コマ, 値, 場所)]。重さは、上限の何倍か。陰影は、深く曲げた折れ目の中（外から見えない所）でも大きくなるので、崩れでなく SOFT（図で見る所）として分ける"""
    U = dict(突き抜け=("深さ", "mm"), 物へ入る=("深さ", "mm"), つまみの離れ=("つまみ", "mm"), 爪が刺さる=("爪", "mm"), 爪の沈み浮き=("浮き", "mm"), つぶれ=("断面", "倍"), 伸び=("伸び", "倍"), 陰影=("陰影", "度"), 跳び=("跳び", "度"), 親指の向き=("親指", "倍"), 親指の浮き=("離れ", "")); o = []
    for k, (f, v, at) in worst(m).items():
        if k not in U: continue
        L = LIMIT[U[k][0]]; w = L / max(v, 1e-3) if k == "つぶれ" else v / L
        if w > 1: o.append((w, k, f, v, f"{at}が、開いた手の {v:.2f}倍（{L}倍より近づかない）" if k == "親指の向き" else f"{at} 浮いている（上限は手の幅の {L * 100:.1f}%）" if k == "親指の浮き" else f"{at}　{v:.1f}{U[k][1]}（上限 {L}{U[k][1]}）" if k != "つぶれ" else f"{at}　断面が元の {v * 100:.0f}%（下限 {L * 100:.0f}%）"))
    return sorted(o, reverse=True)


def worst(m):
    """測った物 → {項目: (コマ, 値, 場所)}。つぶれは小さいほど悪い。親指の向きは、いちばん手のひらへ寄ったコマ、親指の浮きは、いちばん近づいたコマ"""
    return {k: (min if k in ("つぶれ", "親指の向き", "親指の浮き", "つまみの離れ") else max)(v, key=lambda q: q[1]) for k, v in m.items() if v}


# ── 図 ─────────────────────────────────────────

class Shoot:
    """片手を、決まった6方向から寄りで写す。halo.notes.Scene を借りる（人物の保存は変えない）"""
    def __init__(s, scene, side, clothes=False):
        from .body import hand_form as HF
        s.s, s.side = scene, side; s.b = Bench(getattr(scene, "whole", None) or scene.base, side, clothes); s.b.h.scale = float(scene.scale); scene.whole = s.b.full; h = HF.Hand(s.b.full, side); up, d = h.z, h.y; s.R = np.eye(4); s.R[:3, :3] = np.stack([up, np.cross(d, up), d]); s.R = s.__dict__.setdefault("root", scene.__dict__.setdefault("root0", scene.root)) @ s.R; s.palm = h.palm * np.linalg.norm(s.root[:3, 0]); s.take()

    def take(s):
        """描く人物を、この手に替える"""
        q = s.s; q.base, q.sent, q.hidden, q.fix, q.on = s.b.base, False, set(), False, s

    def frame(s, D, P, frames=None, views=VIEWS, pad=1.12):
        """その動きの間、手がはみ出さない (向きごとの中心, 写す高さ m)"""
        F = range(0, D.shape[1], max(D.shape[1] // 8, 1)) if frames is None else frames; p = s.b.skin; w = sum(s.b.digit.values()) + np.asarray(p.W.get(f"Hand.{s.side}", 0.)) > .5; X = np.concatenate([s.b.shape(p, D, P, f)[w] for f in F]); X = X @ s.R[:3, :3].T + s.R[:3, 3]; C, H = {}, 0.
        for n, yaw, pitch in views:
            _, v = orbit(np.zeros(3), yaw * (1 if s.side == "L" else -1), pitch, 1.); Q = X @ v[:3, :3].T; lo, hi = Q.min(0), Q.max(0); C[n] = v[:3, :3].T @ ((lo + hi) / 2); H = max(H, float((hi - lo)[:2].max()))
        return C, H * pad

    def shot(s, D, P, f, view, fit, look="toon", px=300, ss=2, zoom=1., move=(0., 0., 0.)):
        from .notes import FOV
        q, (n, yaw, pitch), (C, H) = s.s, view, fit
        if q.on is not s: s.take()
        q.root, q.poses["手"], q.pose_name, q.look_name, q.sun = s.R, (D[:, f:f + 1], P[:, f:f + 1]), "手", look, (-14., None) if look == "toon" else (-50., 38.); q.yaw, q.pitch, q.target, q.dist = float(yaw) * (1 if s.side == "L" else -1), float(pitch), C[n] + np.asarray(move, float), H / zoom / 2 / np.tan(np.radians(FOV / 2)); return np.asarray(q.draw((px, px), ss))[..., :3]


def dress(shoot, name):
    """その動きで持つ物を、手の人物に足す（持たない動きでは外す）"""
    s = shoot; s.b.base.parts.pop("持つ物", None); t = next((t for t in THINGS if t in name), None)
    if t: s.b.base.parts["持つ物"] = holding(s.b, t, s.b.h.scale)[1]
    s.s.sent = False


def text(im, t, size=15, xy=(6, 4), fill=(40, 40, 40)):
    from PIL import Image, ImageDraw
    from .film.video import font
    i = Image.fromarray(np.ascontiguousarray(im)); ImageDraw.Draw(i).text(xy, t, font=font(size), fill=fill); return np.asarray(i)


def sheet(shoot, name, look="toon", frames=5, px=300, views=VIEWS, half=True):
    """動き name の途中の形 × 6方向。half: 行って戻る動きは、行きだけを見せる"""
    dress(shoot, name); D, P = shoot.b.solve(name); F = D.shape[1]; at = np.linspace(0, (F - 1) * (.5 if half else 1.), frames).round().astype(int); fit = shoot.frame(D, P, at, views); return np.concatenate([np.concatenate([text(shoot.shot(D, P, int(f), v, fit, look, px), f"{'左' if shoot.side == 'L' else '右'} {name}  {v[0]}  {f}/{F - 1}" if k == 0 else v[0]) for k, v in enumerate(views)], 1) for f in at])


def film(shoots, names, path, px=360, look="toon", hold=6):
    """動きを続けて見せる動画。上の段は左手、下の段は右手（shoots を2つ渡したとき）。向きは6つ"""
    from .film import video
    def frames():
        for n in names:
            S = []
            for s in shoots: dress(s, n); D, P = s.b.solve(n); S.append((s, D, P, s.frame(D, P)))
            F = S[0][1].shape[1]
            for f in [*range(F), *[F - 1] * hold]:
                rows = [np.concatenate([text(s.shot(D, P, f, v, fit, look, px, ss=1), f"{'左' if s.side == 'L' else '右'}手　{n}" if k == 0 else v[0]) for k, v in enumerate(VIEWS)], 1) for s, D, P, fit in S]
                yield np.concatenate(rows)
    Path(path).parent.mkdir(parents=True, exist_ok=True); L = list(frames()); video.write(str(path), L, FPS); return len(L)


def flesh(shoot, name, look="toon", px=360, views=("甲", "手のひら", "親指側", "指先")):
    """動き name のいちばん閉じた形で、今の補正（上）と、肉の押し合いを解いた形（下）を並べる → (図, 数)。人物は変えない"""
    from .body.hand_flesh import Flesh
    from .quality.cross import crossing
    s, b = shoot, shoot.b; dress(s, name); D, P = b.solve(name); f = D.shape[1] // 2
    if not hasattr(b, "tp"): _ready(b)
    r = Flesh(b).solve(D, P, f); p = b.skin; L = []
    for V in (b.shape(p, D, P, f), r["V"]): c = crossing(V, p.T, GA=b.G, skipA=b.zero | (b.region == len(b.names) - 1)); L.append(float(c["length"][~b.touching[b.region[c["i"]], b.region[c["j"]]]].sum() * 1000))
    q = [v for v in VIEWS if v[0] in views]; fit = s.frame(D, P, [f], q); old = s.s.weights; p.keys["AFXF_flesh"] = r["d"]; s.s.has.add("AFXF_flesh"); s.s.sent = False; rows = []
    try:
        for a in (0., 1.): s.s.weights = lambda fix=None, a=a: {"AFXF_flesh": a} if a else {}; rows.append(np.concatenate([text(s.shot(D, P, f, v, fit, look, px), f"{'肉を解いた形' if a else '今'}　{name}　{v[0]}") for v in q], 1))
    finally: s.s.weights = old; del p.keys["AFXF_flesh"]; s.s.has.discard("AFXF_flesh"); s.s.sent = False
    return np.concatenate(rows), dict(動き=name, 交わる長さmm=[round(x, 1) for x in L], 動いた最大mm=round(float(r["動いたmm"]), 1), 体積の割合=[round(float(min(r[k].values())), 2) for k in ("体積前", "体積後")])


# ── 命令 ─────────────────────────────────────────

def lean(base):
    """両手だけを残した小さい人物（別の処理へ渡すため）"""
    b = copy.copy(base); b.parts = {}; r = base.rig
    for n, p in base.parts.items():
        if not p.W or not len(p.T) or not (p is base.face or n.startswith("Body_Nail")): continue
        q = sum((np.asarray(v, float) for k, v in p.W.items() if k.startswith(("Forearm", "ElbowBend", "Hand") + DIGITS)), np.zeros(len(p.V))); t = (q[p.T] > .9).all(1)
        if t.any(): b.parts[n] = small(p, t)
    return b


def going(name, F, step): return list(range(0, F, step)) if name in ("順に折る", "手を振る") else sorted({*range(0, F // 2 + 1, step), F // 2})      # 行って戻る動きは、行きだけ


def _work(a):
    import pickle
    path, side, names, step, scale = a; b = Bench(pickle.loads(Path(path).read_bytes()), side); b.h.scale = scale; o = []
    for n in names: D, P = b.solve(n); m = measure(b, n, D, P, going(n, D.shape[1], step)); o.append((side, n, worst(m), faults(m)))
    return o


def scan(scene, names, sides="LR", step=3, jobs=4):
    """全部の動きを測る → [(側, 動き, いちばん悪い値, 崩れ)]"""
    import pickle, tempfile
    from concurrent.futures import ProcessPoolExecutor
    with tempfile.TemporaryDirectory() as t:
        f = Path(t) / "hands.pkl"; f.write_bytes(pickle.dumps(lean(getattr(scene, "whole", None) or scene.base), protocol=5)); L = [(sd, n) for sd in sides for n in names]; jobs = max(1, min(jobs, len(L))); q = [(str(f), sd, [n for s_, n in L[k::jobs] if s_ == sd], step, float(scene.scale)) for k in range(jobs) for sd in sides]; q = [a for a in q if a[2]]
        if jobs == 1: R = [x for a in q for x in _work(a)]
        else:
            with ProcessPoolExecutor(jobs) as ex: R = [x for o in ex.map(_work, q) for x in o]
    at = {k: i for i, k in enumerate(L)}; return sorted(R, key=lambda r: at[r[0], r[1]])


def picked(words):
    if not words: return list(MOVES)
    L = [n for n in MOVES if any(w in n for w in words)]
    if not L: raise ValueError(f"{'・'.join(words)} に合う動きがありません。--list で一覧を出してください")
    return L


def gather(L):
    """[(重さ, 側, 動き, 項目, コマ, 場所)] → 文。同じ場所・同じ値の行（左右、同じ形を使う動き）は1行にまとめる"""
    o = {}
    for w, sd, n, k, f, at in L: o.setdefault((k, at), {}).setdefault(n, []).append((sd, f))
    def who(q): a = "".join(sorted({"左" if sd == "L" else "右" for v in q.values() for sd, _ in v}, reverse=True)); n = list(q); return f"{a}手「{n[0]}」{q[n[0]][0][1]}コマ目" + (f"（同じ崩れ：{'、'.join(n[1:])}）" if n[1:] else "")
    return [f"{k}：{at}　← {who(q)}" for (k, at), q in o.items()]


def run(project, only=None, sheets=None, film_to=None, sides="LR", step=3, jobs=4, look="toon", out=None, flesh_to=None):
    from .notes import Scene
    s = Scene(project); names = picked(only); r = dict(ok=True, executed=True, checked=False, 組んだ時刻=s.built, 古い=s.old())
    if sheets or film_to or flesh_to:
        from PIL import Image
        S = [Shoot(s, sd) for sd in sides]
        if sheets:
            Path(sheets).mkdir(parents=True, exist_ok=True); r["図"] = []
            for q in S:
                for n in names: f = Path(sheets) / f"{q.side}_{n.replace('：', '_')}.png"; Image.fromarray(sheet(q, n, look, half=n not in ("順に折る", "手を振る"))).save(f); r["図"].append(str(f))
        if flesh_to:
            Path(flesh_to).mkdir(parents=True, exist_ok=True); r["肉"] = []
            for q in S:
                for n in names: im, v = flesh(q, n, look); f = Path(flesh_to) / f"肉_{q.side}_{n.replace('：', '_')}.png"; Image.fromarray(im).save(f); r["肉"].append(dict(図=str(f), **v))
        if film_to: r["動画"], r["コマ"] = str(film_to), film(S, names, film_to, look=look)
        return r
    R = scan(s, names, sides, step, jobs); L = sorted(((w, sd, n, k, f, at) for sd, n, _, F in R for w, k, f, v, at in F), key=lambda x: -x[0]); r["崩れ"], r["図で見る所"] = (gather([x for x in L if (x[3] in SOFT) == soft]) for soft in (False, True)); r["崩れなし"] = [f"{'左' if sd == 'L' else '右'}手「{n}」" for sd, n, _, F in R if all(q[1] in SOFT for q in F)]; r["ok"] = not r["崩れ"]
    if out: Path(out).parent.mkdir(parents=True, exist_ok=True); Path(out).write_text(json.dumps([dict(側=sd, 動き=n, 値={k: dict(コマ=v[0], 値=round(float(v[1]), 3), 場所=v[2]) for k, v in w.items()}) for sd, n, w, _ in R], ensure_ascii=False, indent=1), "utf8"); r["数"] = str(out)
    return r


def main(argv=None):
    p = argparse.ArgumentParser(prog="python -m halo.hand_move", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter); p.add_argument("project", nargs="?"); p.add_argument("--only", nargs="+", help="名前の一部が合う動きだけ"); p.add_argument("--side", choices=("L", "R", "LR"), default="LR"); p.add_argument("--sheet", help="途中の形の図を書き出すフォルダ"); p.add_argument("--film", help="動画の書き出し先"); p.add_argument("--flesh", help="肉の押し合いを解いた形と並べた図を書き出すフォルダ"); p.add_argument("--look", choices=("toon", "clay"), default="toon"); p.add_argument("--step", type=int, default=3, help="何コマおきに測るか（1 で全部）"); p.add_argument("--jobs", type=int, default=4); p.add_argument("--out", help="測った数の書き出し先（json）"); p.add_argument("--list", action="store_true"); a = p.parse_args(argv)
    if a.list: print("\n".join(MOVES)); return 0
    if not a.project: p.error("作品のフォルダを書いてください")
    r = run(a.project, a.only, a.sheet, a.film, a.side, a.step, a.jobs, a.look, a.out, a.flesh); print(json.dumps(r, ensure_ascii=False, indent=1)); return 0 if r["ok"] else 1


if __name__ == "__main__": sys.exit(main())
