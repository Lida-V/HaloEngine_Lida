# Copyright (c) 2026 Lida
"""確かめる動き。1つの動きを、骨・髪・スカートまで一度に解き、どの検査も同じコマを見る（別々に解くと、髪が布を押した所などを取り違える）。"""
import time
from dataclasses import dataclass

import numpy as np

from ..hair import moves as hair
from ..hair.moves import wave
from ..move.tools import X, deg
from ..sew import moves as sew

FPS = 24
HOLD = 20      # 限界の姿勢で、曲げきってから布が落ち着くまでのコマ
# 名前: (秒, 動き, 何を見る動きか)
MOVES = {"立つ": (2., {"type": "idle"}, "作った形のまま立てるか"), "歩く": (3., {"type": "walk", "speed": 1.1}, "ふだんの動き"), "走る": (2.4, {"type": "run", "speed": 2.6}, "速い揺れ"), "振り向く": (2.6, {"type": "turn", "angle": 180}, "向きを変えたときの遅れ"),
         "しゃがむ": (3., "P002", "深く曲げた脚と布"), "脚上げ": (3.4, {"type": "idle"}, "片脚を上げた布"), "蹴る": (2.4, "K001", "いちばん大きい脚の動き"),
         "首振り": (3.4, {"type": "idle"}, "髪と襟"), "おじぎ": (3.2, {"type": "idle"}, "髪が前へ落ちる"), "腕上げ": (3., {"type": "idle"}, "肩・わき・袖と髪")}
WHOLE = {"立つ", "歩く", "走る", "振り向く", "しゃがむ", "蹴る"}      # 足から頭まで、つり合いを解いた動き。ほかは、立ち姿に頭・脚・腕の回転を足した物なので、力と足もとは見ない
ARM = ("UpperArm", "Elbow", "Forearm", "Hand", "Thumb", "Index", "Middle", "Ring", "Little")


@dataclass
class Take:
    name: str
    D: np.ndarray
    P: np.ndarray
    motion: object
    seconds: float
    fps: int = FPS
    @property
    def F(s): return s.D.shape[1]


def _turn(R, w):
    """回転 R (3,3) を、割合 w (F,) だけ掛けた回転 (F,3,3)"""
    from scipy.spatial.transform import Rotation
    v = Rotation.from_matrix(R).as_rotvec(); return Rotation.from_rotvec(np.asarray(w)[:, None] * v).as_matrix()


def wings(base, D, P):
    """deco.json の翼がある人物は、動画と同じように羽も動かす（待機のゆれは無し）。座る姿で床をよけて開く動きも、ここで入る"""
    from ..deco import scene
    F = D.shape[1]; return scene.move(base, D, P, [{"wings": {"idle": 0}}], [(0, F)], FPS)


def wear(base, scale, t):
    """限界の姿勢の体の動き t に、スカートと髪の揺れ・羽の動きを足す。曲げきってから、布が落ち着くまで HOLD コマ待つ"""
    from .. import move
    from ..sew.sway import posed
    from .limits import entry
    e = entry(t.name) or {}; r = base.rig; k = np.r_[np.arange(t.F), np.full(0 if "流れ" in e else HOLD, t.F - 1)]; D, P = t.D[:, k].copy(), t.P[:, k].copy()
    if not e.get("足場"):      # 床に合わせるのは体と靴。揺らす前の長いすそに合わせると、体が浮く
        key = base.drive(D); L = [p for p in base.parts.values() if p.name == base.face.name or "靴" in p.name]; P[..., 2] -= np.min([posed(p, base, D, P, np.unique(np.asarray(p.T))[::5], key)[..., 2].min(1) for p in L], 0)[None]
    c = {n for q in base.chains for n in q["bones"]}; G = {n: D[i] for n, i in r.i.items() if n not in c}; pel = P[r.i["Pelvis"]] - r.H[r.i["Pelvis"]]; q = move.resway(r, base.chains, move.Motion(D, P, [(0, len(k))], {}, {}, {}, [None], G, pel), D, FPS, scale, None, base=base, floor_z=0.)
    D, P = wings(base, q.D, q.P); return Take(t.name, D, P, t.motion, t.seconds)


def solve(base, scale, name, sway=True):
    """sway を切ると、髪とスカートの揺れ・羽の動きを解かない（体だけを見るとき。約10秒早い）"""
    from .. import move
    from . import limits
    if limits.known(name):      # 人が曲げられる限界の姿勢（limits.json）
        t = limits.solve(base, name, scale); return wear(base, scale, t) if sway else t
    if name not in MOVES: raise ValueError(f"知らない動き {name}（使えるのは {'・'.join(MOVES)}）")
    t0 = time.time(); sec, m, _ = MOVES[name]; rig = base.rig; q = move.solve(rig, base.chains, [dict(seconds=sec, motion=m)], FPS, scale, base=base, do_sway=False); D = q.D; F = D.shape[1]; t = np.arange(F) / FPS; G = dict(q.G)
    if (H := hair.head(name, t)):      # 上体の動きは、腕にも同じだけ掛ける
        low = ("Spine", "Chest", "UpperChest"); legs = ("Pelvis", "UpperLeg", "LowerLeg", "Foot", "Toes")
        for k in G:
            b = k.split(".")[0]; n = b if b in H else "UpperChest" if "UpperChest" in H and not b.startswith(legs) and b not in low else None
            if n: G[k] = H[n] @ G[k]
        for k, r in H.items():
            if k not in G: G[k] = r @ D[rig.i[k]]
    elif (H := sew.legs(name, t)): G.update({n: r @ D[rig.i[n]] for n, r in H.items()})
    elif name == "腕上げ":
        w = wave(t, (0, 0), (.3, 0), (1.2, 1), (1.7, 1), (2.6, 0))
        for sd, s in (("L", 1), ("R", -1)):
            R = deg(X, 72. * s) @ D[rig.i[f"UpperArm.{sd}"], 0].T; T = _turn(R, w)
            for k in rig.names:
                if k.endswith(f".{sd}") and k.startswith(ARM) and k in G: G[k] = T @ G[k]
    if name not in WHOLE: D, _ = rig.fk(G, q.pel); q.G = G
    if not sway: P = rig.fk(q.G if name in WHOLE else G, q.pel)[1]; return Take(name, D, P, q, round(time.time() - t0, 1))
    r = move.resway(rig, base.chains, q, D, FPS, scale, None, base=base); D, P = wings(base, r.D, r.P); return Take(name, D, P, q, round(time.time() - t0, 1))


def posed_parts(base, D, P, off=()):
    """1コマの、部品ごとの動かした点 (部品, (n,3) 骨格の座標)。D・P は (骨,1,…)"""
    from ..sew.sway import posed
    key = base.drive(D); skip = set(off) | set(getattr(base, "helpers", ()) or ())
    for n, p in base.parts.items():
        if n in skip or not len(p.T) or not p.W or not any(getattr(m, "visible", True) for m in p.mats): continue
        yield p, posed(p, base, D, P, key=key)[0]


def deepest(t):
    """その動きで、休止の姿勢からいちばん遠く曲がったコマ。限界の姿勢は、曲げきった最後のコマ"""
    from .limits import entry
    e = entry(t.name)
    if e and "流れ" not in e: return t.F - 1
    D = t.D; R = np.einsum("bfij,bij->bf", D, D[:, 0]); return int(np.arccos(np.clip((R - 1) / 2, -1, 1)).sum(0).argmax())
