# Copyright (c) 2026 Lida
"""関節ごとに出せる力。筋の上限と腕の長さは halo/creature/human.json（OpenSim の公開モデルの最大の力と、身長に対する割合で置いた腕の長さ）。

    速く縮むほど弱くなる（Hill 1938 の形）。伸ばされながらこらえる時は、止まっている時の約1.35倍まで出る
    力は、出そうとしてから遅れて立ち上がる（RISE 秒）
FAST（力が0になる角速度）と、肩まわりの腕の長さは、出典を確かめていない制作用の値。"""
import functools
import json
from pathlib import Path

import numpy as np

RISE = .045                     # 力の立ち上がりの時定数（秒）
HOLD = 1.35                     # 伸ばされながらこらえる力の、静止時に対する倍率
CURVE = .28                     # 速さと力の曲がり
FAST = dict(肘=34., 肩=20., 胴=13., 股=18., 膝=20., 足首=16.)      # 力が0になる角速度 rad/秒
SHOULDER = {"大胸筋": .028, "三角筋（前）": .020}                    # 腕を前へ振る腕の長さ（身長に対する割合）


@functools.lru_cache(None)
def table():
    d = json.loads((Path(__file__).parents[1]/"creature/human.json").read_text("utf8"))
    return {m["id"]: m for m in d["muscles"]}, d["reference_kg"]


def pull(joint, dof, sign):
    """その向きに回す筋の 力×腕の長さ の合計（身長に対する割合のまま）"""
    s = 0.
    for m in table()[0].values():
        for p in m["path"]:
            if isinstance(p, dict) and joint in p:
                s += m["force"]*max(sign*p[joint].get(dof, 0.), 0.)
    return s


class Strength:
    """1人分。height m、mass kg、power: 出す力の割合（1 で上限いっぱい）"""
    def __init__(s, height, mass, power=.9):
        s.height, s.mass, s.power = float(height), float(mass), float(power)
        k = height*(mass/table()[1])**(2/3)*power
        M = table()[0]
        s.torque = dict(
            肘=k*pull("ひじ", "曲げ", -1), 肘戻し=k*pull("ひじ", "曲げ", 1),
            肩=k*sum(M[n]["force"]*a for n, a in SHOULDER.items()),
            肩戻し=k*(M["広背筋"]["force"]*.026+M["三角筋（後ろ）"]["force"]*.020),
            胴=k*(M["外腹斜筋"]["force"]+M["内腹斜筋"]["force"])*.035,
            股=k*pull("股", "後ろ", 1), 股上げ=k*pull("股", "後ろ", -1), 膝戻し=k*pull("ひざ", "曲げ", 1), 膝=k*pull("ひざ", "曲げ", -1), 足首=k*pull("足首", "つま先を下げる", 1))

    def leg(s, bend, thigh, shin, foot, share=1.):
        """両脚で床を押せる力 N。bend: ひざの曲がり（ラジアン、列）。ひざ・足首の弱い方で決まる"""
        bend = np.maximum(np.asarray(bend, float), .12)
        L = np.sqrt(thigh**2+shin**2+2*thigh*shin*np.cos(bend))
        arm = thigh*shin*np.sin(bend)/L                 # ひざから、足と股を結ぶ線までの距離
        return 2*share*np.minimum(s.torque["膝"]/arm, s.torque["足首"]/(.55*foot))


def shorten(w, fast):
    """縮む速さ w での力の割合"""
    u = np.clip(np.asarray(w, float)/fast, 0, 1)
    return (1-u)/(1+u/CURVE)
