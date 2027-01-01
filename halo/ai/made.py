# Copyright (c) 2026 Lida
"""計算で作る動き（歩く・走る・跳ぶ・回る・立つ・踊る）を、素材と同じ形の辞書にする。halo join の手順に、素材と並べて書くために使う。

    made.clip({"type": "walk", "speed": 1.1}, 2.4)          → 素材の辞書（clips.load と同じ形。ファイルは作らない）

素材は体格によらない形で持つので、標準の体で1度だけ解く。使う人物の体では、ほかの素材と同じように重心と足を合わせ直す。
踊りは、手の形・拍で指定した表情・髪と裾を揺らす印も一緒に残す。"""
import json
from functools import lru_cache
import numpy as np
RATE, BODY, TALL = 30, "std_full", 1.6
KINDS = ("walk", "run", "turn", "jump", "spin", "idle", "dance")
LONG = 60.


@lru_cache(1)
def body():
    """動きを解く標準の体 → (骨格, 拡大率)"""
    from ..core.base import Base
    from ..move import shape
    b = Base(BODY)
    b.rig.shape, b.rig.mass = shape.measure(b.rig, b), None
    return b.rig, TALL/b.height


def check(motion, length, where="motion"):
    """書き間違いを、解く前に止める → 秒"""
    if not isinstance(motion, dict) or motion.get("type") not in KINDS:
        raise ValueError(f'{where} の type は {"・".join(KINDS)} です。物に触る動き（daily・戦闘）は、置いた物との位置がずれるのでつなげません')
    if motion["type"] == "dance":
        if "pair" in motion:
            raise ValueError(f"{where}：2人で組む踊りはつなげません")
        from ..dance import Score
        from ..move.shape import of
        s = Score(motion, of(body()[0]))
        length = s.L if length is None and s.loop else s.end+.4 if length is None else length
    if isinstance(length, bool) or not isinstance(length, (int, float)) or not .3 <= length <= LONG:
        raise ValueError(f"{where} には length（0.3〜{LONG:g} 秒）が要ります")
    return float(length)


def clip(motion, length=None):
    return _clip(json.dumps(motion, sort_keys=True, ensure_ascii=False), check(motion, length))


@lru_cache(16)
def _clip(text, length):
    from .. import move
    from ..creature.clip import make
    from ..move import keep
    motion, (rig, k), F = json.loads(text), body(), int(round(length*RATE))
    G, pel, touch, rep = keep.one(move.one, rig, (), dict(motion=motion, seconds=length), F, RATE, k, True, speed_probe=False)      # 最高の速さの診断は、つなぐだけなら要らない
    D, P = rig.fk(dict(G), pel)
    m = make(rig, D, P, touch, RATE, motion["type"], motion["type"], "計算", {"left": "relax", "right": "relax"})
    m["check"] = dict(result=rep["result"], issues=rep["issues"])
    if motion["type"] == "dance":
        from ..dance import Score, build, faces
        from ..move.shape import of
        s = Score(motion, of(rig))
        m["hands"] = dict(mix=build.hands(s, np.arange(F)/RATE))
        m["swing"] = True
        m["beats"] = beats(s, length)
        if s.faces:
            m["expression"] = faces.keys(s, 0., length)[0]
    return m


def beats(s, length):
    """この長さに入る拍の秒"""
    n = range(int(np.ceil(length/s.L))+1) if s.loop else (0,)
    return [round(float(t+c*s.L), 4) for c in n for t in s.t if 0 <= t+c*s.L < length]
