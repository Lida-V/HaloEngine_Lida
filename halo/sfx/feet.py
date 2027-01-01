# Copyright (c) 2026 Lida
"""キャラクターに足音を割り当てる。履いている靴のメッシュを測り、鳴らすときに計算する。音のファイルは作らない。

作品の footstep.json（無くてよい）で、測った値を上書きできる：
    {"shoe": {"heel": "木", "sole": "革"},       材質や寸法。{"like": "下駄"} なら測らずその靴にする
     "style": 0.35,                               0 リアル 〜 1 演出
     "floor": {"stone": "木の床"}}                場面の足元の種類を、別の床の鳴り方に替える
"""
import json
import math
from pathlib import Path
import numpy as np
from . import shoe
from .ground import ALIAS, FLOORS

FILE = "footstep.json"


def settings(folder):
    path = Path(folder)/FILE if folder else None
    d = {}
    if path and path.is_file():
        try:
            d = json.loads(path.read_text(encoding="utf-8"))
        except ValueError as e:
            raise ValueError(f"{path.name}: JSON を読めません（{e}）") from e
    if not isinstance(d, dict) or set(d)-{"shoe", "style", "floor"}:
        raise ValueError(f"{FILE}: 使えるのは shoe、style、floor")
    style = d.get("style", .35)
    if type(style) not in (int, float) or not 0 <= style <= 1:
        raise ValueError(f"{FILE}: style は 0〜1")
    floor = d.get("floor", {})
    if not isinstance(floor, dict) or set(floor)-set(ALIAS) or any(v not in FLOORS for v in floor.values()):
        raise ValueError(f"{FILE}: floor は {'、'.join(ALIAS)} から {'、'.join(FLOORS)} への対応")
    own = d.get("shoe", {})
    if isinstance(own, str):
        own = dict(like=own)
    if not isinstance(own, dict):
        raise ValueError(f"{FILE}: shoe は靴の名前か寸法")
    shoe.settle(own)
    return dict(shoe=own, style=style, floor=floor)


def wear(st):
    """場面の人物の靴 → dict(shoe, style, floor, mass)。1度だけ測る"""
    got = st.__dict__.get("_footsteps")
    if got is None:
        d = settings(getattr(st, "folder", None))
        own = d["shoe"]
        size = own if "like" in own else {**{k: v for k, v in shoe.measure(st.base, st.scale).items() if k != "measured"}, **own}
        got = st._footsteps = dict(d, shoe=shoe.settle(size))
    return got


def tread(st, ground, speed, land=False, slide=0., stay=.5, seed=0):
    """1歩の設計。speed は足が着く速さ m/秒"""
    w = wear(st)
    speed = float(np.clip(speed, .3, 6))
    return dict(kind="着地" if land else "踏み込み" if speed > 2.6 and slide > .04 else "歩く足音", style=w["style"], seed=int(seed), floor=w["floor"].get(ground, ALIAS.get(ground, ground)), shoe=w["shoe"],
                speed=round(speed, 3), slide=round(float(np.clip(slide, 0, .5)), 3), contact=round(float(np.clip(stay, .18, .8)), 3), run=round(float(np.clip((speed-1.4)/2, 0, 1)), 3), seconds=.8)


def measured(st, xs, on, f, fps, ground, land=False, seed=0):
    """足の位置 xs (F,3) と接地 on (F,) の、着いた f コマから1歩を作る"""
    v = np.diff(xs[max(0, f-4):f+1], axis=0)*fps
    down = float(max(0., -v[:, 2].min())) if len(v) else 0.
    along = float(np.linalg.norm(v[-1, :2])) if len(v) else 0.
    rest = np.asarray(on, bool)[f:]
    stay = (len(rest) if rest.all() else int(np.argmin(rest)))/fps
    slip = float(np.linalg.norm(xs[min(len(xs)-1, f+3), :2]-xs[f, :2]))+.018*max(0., along-.6)
    return tread(st, ground, .35+down*.9+along*.35, land, slip, stay, seed)


def takes(st, ground, land=False, n=4):
    """操作中のゲーム用。メモリーの中にだけ作る（ファイルには書かない）"""
    from . import make
    out = []
    for i in range(n):
        q = tread(st, ground, 2.4 if land else 1.35+.12*math.sin(i*2.4), land, stay=.34, seed=11+i)
        out.append(np.ascontiguousarray(make(q).x.mean(1), np.float32))
    return out
