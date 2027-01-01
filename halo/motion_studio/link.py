# Copyright (c) 2026 Lida
"""続けて並ぶ2つのカットを、1本の動きへつなぐ。Motion Studio の「次のカットとつなぐ」と、halo join の橋渡し。

    recipe(plan, i, "歩いて踊る")          → halo join の手順（素材はまだ作らない）
    merged(plan, i, "J_歩いて踊る", 6.4)   → i と i+1 を1カットにまとめた設計

設計は書き換えず、新しい設計を返す。速度は、つなぐ前の設計で試算した時の速さをそのまま持ち込む。"""
from copy import deepcopy
import re

from .. import film
from ..ai import made
from ..move import clips
from . import pace

WAYS = {"おまかせ（使える方法を比べる）": "auto", "MotionBricks": "ai", "足を踏み替える": "step", "姿勢を混ぜる": "blend"}
FIXED = ("edits", "protect", "contacts", "pins", "handoff", "view_frame")        # コマの番号・秒で書いてある指定。つなぐと長さが変わる
OWN = ("task", "dialogue", "daily", "battle")
FIRST_ONLY = ("camera", "expression", "look", "look_at_camera", "reaction", "timing", "caption", "say", "fx", "vfx")


def _actual(plan, fps):
    return pace.apply(plan | dict(protect=[], view_frame=None), fps)[0]


def _clip(shot, where):
    """カット → 手順の1行"""
    m, sec, start = shot.get("motion"), float(shot["seconds"]), float(shot.get("motion_start", 0))
    if shot.get("speed", 1) != 1:
        raise ValueError(f"{where} は再生の速さを変えているので、つなげません。speed を 1 にしてください")
    if (shot.get("timing") or {}):
        raise ValueError(f"{where} は止め・速度の演出（timing）があるので、つなげません。つないだ後のカットに付けてください")
    if isinstance(m, dict):
        made.check(m, start+sec, where)
        return dict(motion=deepcopy(m), length=start+sec) | ({"from": start} if start else {})
    if not isinstance(m, str) or not clips.path(m).is_file():
        raise ValueError(f"{where} の動きを選んでください")
    end = clips.load(m)["frames"]/clips.load(m)["fps"]
    if start >= end:
        raise ValueError(f"{where} の始まりが、素材 {m} の長さ {end:.2f} 秒を越えています")
    return dict(id=m, to=round(min(start+sec, end), 4)) | ({"from": start} if start else {})


def recipe(plan, i, name, how="auto", seconds=None, turn=0., fps=24):
    """書き間違いと、つなげない組を先に止める → 手順"""
    used = [k for k in OWN if plan.get(k)]
    if used:
        raise ValueError("会話・運搬・日常動作・戦闘の設計は、置いた物や相手と位置がずれるので、カットをつなげません")
    if any(plan.get(k) not in (None, False, [], {}) for k in FIXED):
        raise ValueError("3Dで直した内容や保護コマなど、コマで指定した項目があります。つなぐと長さが変わるので、先につないでから直してください")
    if not 0 <= i < len(plan["shots"])-1:
        raise ValueError("後ろに続くカットがありません。つなぐ2つのカットの、前の方を選んでください")
    name = name.strip()
    name = name if name.startswith("J_") else "J_"+name
    if not re.fullmatch(r"J_[\w\-]{1,58}", name):
        raise ValueError("名前は、文字・数字・_・- だけで付けてください")
    if name in clips.names() or name in clips.made():
        raise ValueError(f"{name} はもうあります。別の名前にしてください")
    if how not in WAYS.values():
        raise ValueError("つなぎ方を一覧から選んでください")
    a, b = _actual(plan, fps)["shots"][i:i+2]
    rows = [_clip(a, f"{i+1} 番のカット"), _clip(b, f"{i+2} 番のカット")]
    rows[1]["how"] = how
    if seconds is not None:
        if not .6 <= seconds <= 1.9:
            raise ValueError("つなぎの長さは 0.6〜1.9 秒です。空欄なら自動で決めます")
        rows[1]["seconds"] = seconds
    if turn:
        rows[1]["turn"] = turn
    return dict(name=name, clips=rows)


def dropped(plan, i):
    """つなぐと消える、後ろのカットの指定"""
    a, b = plan["shots"][i:i+2]
    return [k for k in FIRST_ONLY if b.get(k) and b.get(k) != a.get(k)]


def merged(plan, i, name, seconds, fps=24):
    d = deepcopy(_actual(plan, fps))
    a = d["shots"][i]
    a.pop("motion_start", None)
    a.update(motion=name, seconds=max(1, round(seconds*fps))/fps)
    del d["shots"][i+1]
    d.update(pace="source", protect=[], view_frame=None)        # 歩きの速さは、もう秒へ入っている
    film.shot_frames(d["shots"], fps)
    return d
