# Copyright (c) 2026 Lida
"""日常動作の速度基準。入力の時刻を保管し、解き直す設計だけを変える。"""
from copy import deepcopy
from .. import film
from ..move.act import SPEED

RATE = .8
MODES = ("standard","source")


def seconds(value):
    if type(value) not in (float,int):
        raise ValueError("時刻は秒数で指定してください")
    return round(value/RATE,12)


def apply(plan,fps):
    """歩行距離を保ち、作業と発話を同じ時計へ移す。動作開始までの個人差は残す。"""
    def keep(reason):
        return plan,dict(mode=plan["pace"],rate=1.,label="原速　"+reason)

    if plan["pace"]=="source":
        return keep("設計の指定どおり")
    d = deepcopy(plan)
    dialogue = d["dialogue"] or {}
    roles = dialogue.get("配置",{})
    if not isinstance(roles,dict):
        raise ValueError("会話の配置を確認してください")
    walking = False
    for row in [*d["shots"],*roles.values()]:
        if not isinstance(row,dict):
            raise ValueError("会話の配置を確認してください")
        motion = row.get("motion",{"type":"idle"})
        if not isinstance(motion,dict) or motion.get("type") not in ("walk","idle"):
            return keep("素材・走り・跳躍などを含む設計")
        if motion["type"]=="walk":
            speed = motion.get("speed",1.1)
            lo,hi = SPEED["walk"]
            if type(speed) not in (int,float) or not lo<=speed<=hi:
                raise ValueError(f"歩行速度は {lo}〜{hi} m/秒")
            motion["speed"] = round(speed*RATE,12)
            if motion["speed"]<lo:
                return keep("歩行速度の下限を維持")
            walking = True
    if not (walking or dialogue or d["task"]):
        return keep("歩行・会話・運搬なし")
    for shot in d["shots"]:
        if any(shot.get(k) for k in ("timing","say","fx","vfx","motion_start")) or shot.get("speed",1)!=1:
            return keep("演出の時刻指定を優先")
        if seconds(shot["seconds"])>120:
            return keep("カット長の上限を維持")
        shot["seconds"] = seconds(shot["seconds"])
        for key in ("expression","look"):
            for item in shot.get(key) or []:
                if not isinstance(item,dict):
                    raise ValueError("表情・視線の時刻を確認してください")
                for k in ("t","over"):
                    if k in item:
                        item[k] = seconds(item[k])
        to = shot.get("camera",{}).get("to")
        if isinstance(to,list):
            for item in to:
                item["t"] = seconds(item.get("t",1.))
        reaction = shot.get("reaction") or {}
        for k in ("cue","return_s"):
            if reaction.get(k) is not None:
                reaction[k] = seconds(reaction[k])
    if d["task"]:
        times = d["task"].get("時刻秒")
        if not isinstance(times,dict):
            raise ValueError("運搬の時刻秒を指定してください")
        d["task"]["時刻秒"] = {k:seconds(t) for k,t in times.items()}
    if dialogue:
        people = dialogue.get("人物")
        main = dialogue.get("主役")
        if not isinstance(people,dict) or not isinstance(main,str) or not isinstance(people.get(main),dict):
            raise ValueError("会話の主役を確認してください")
        people[main].setdefault("返答秒",.12)
        if not isinstance(dialogue.get("発話"),list):
            raise ValueError("会話の発話を指定してください")
        for cue in dialogue["発話"]:
            if not isinstance(cue,dict):
                raise ValueError("発話の時刻を確認してください")
            for k in ("開始秒","終了秒"):
                cue[k] = seconds(cue.get(k))
    if d["acting"]:
        from ..acting.roles import retime
        d["acting"] = retime(d["acting"],seconds)
    if fps is not None:
        remap_frames(plan,d,fps)
    # 計算済みの秒数を単独で読み直しても再度伸ばさない。
    d["pace"] = "source"
    return d,dict(mode="standard",rate=RATE,label="日常の基準　80%　返答・反応の間は維持")


def remap_frames(plan,d,fps):
    old = film.shot_frames(plan["shots"],fps)
    new = film.shot_frames(d["shots"],fps)
    def mapped(f):
        for (a,n),(b,m) in zip(old,new):
            if a<=f<a+n:
                return b+min(m-1,round((f-a)/RATE))
        raise ValueError("設計のコマが範囲外です")
    d["protect"] = [mapped(f) for f in d["protect"]]
    if d["view_frame"] is not None:
        d["view_frame"] = mapped(d["view_frame"])
