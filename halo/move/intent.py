# Copyright (c) 2026 Lida
"""MP09・10。作者の演技指示をMP04・05の時刻と設定へ変換する。時間は作品先頭から。"""
from copy import deepcopy
from dataclasses import dataclass

from .. import film,grasp
from ..performance import PRESETS,timing


# 演出の初期案。心理測定値ではない。静止の追加分は秒、他はMP05設定への差分。
DIRECTIONS={
    "確かめる":("手元",0.,dict(タメ=.08,ツメ=.16,静止=.08,予備動作=.12,高さ倍率=-.14,振り角度=-2.)),
    "ためらう":("手元",0.,dict(タメ=.38,ツメ=-.06,静止=.04,予備動作=.24,残心=.15,振り角度=4.)),
    "決めて動く":("置き先",.24,dict(ツメ=-.26,静止=.12,残心=.18,高さ倍率=.18,肘の張り=.52,振り角度=6.))
}


@dataclass(frozen=True)
class Direction:
    target: str
    lead: int
    blink: bool
    info: dict


def prepare(q,movie,style,spec,settings=None):
    """入力を保存したまま再配分。手書きのMP05設定を最優先する。"""
    fields={"狙い","強さ","合図秒","反応秒","注目先","先読み秒","決めで瞬きを抑える","相手"}
    if not isinstance(spec,dict) or set(spec)-fields or spec.get("狙い") not in tuple(DIRECTIONS):
        raise ValueError("演技指示の項目と狙いを確認してください。狙いは "+ "・".join(DIRECTIONS))
    original=grasp.validate(q,movie)
    if style not in PRESETS or (settings is not None and not isinstance(settings,dict)):
        raise ValueError("MP05の演技名と設定を確認してください")
    fps=movie["fps"]
    cue=spec.get("合図秒",q["時刻秒"]["見る"])
    delay=spec.get("反応秒",0.)
    amount=spec.get("強さ",1.)
    for k,x,hi in (("合図秒",cue,86400),("反応秒",delay,86400),("強さ",amount,1)):
        grasp._number(x,0,hi,k)
    start=round(cue*fps)
    look=round((cue+delay)*fps)
    if not any(a<=start<=look and original[-1]<a+n for a,n in film.shot_frames(movie["shots"],fps)):
        raise ValueError("合図と動作は同じカットに収めてください")
    if original[1]-look<3:
        raise ValueError("反応から手を伸ばすまでに3コマ以上必要です")
    action=deepcopy(q)
    action["時刻秒"]["見る"]=look/fps
    target,seconds,changes=DIRECTIONS[spec["狙い"]]
    target=spec.get("注目先",target)
    blink=spec.get("決めで瞬きを抑える",False)
    if target not in ("手元","置き先") or type(blink) is not bool:
        raise ValueError("注目先は手元・置き先、瞬きの抑制は真偽値で指定してください")
    if target=="手元" and "先読み秒" in spec:
        raise ValueError("先読み秒は置き先のときだけ指定できます")
    seconds=spec.get("先読み秒",seconds or .18) if target=="置き先" else 0.
    grasp._number(seconds,0,86400,"先読み秒")
    lead=round(seconds*fps)
    opts=PRESETS[style].copy()
    for k,x in changes.items():
        if k in ("予備動作","残心"):
            x=min(x,1.-opts[k])
        opts[k]+=round(x*amount*fps) if k=="静止" else x*amount
    opts.update(settings or {})
    adjusted,opts,intervals=timing(action,movie,style,opts)
    ids=grasp.validate(adjusted,movie)
    if "先読み秒" not in spec:
        lead=min(lead,ids[4]-ids[3])
    if target=="置き先" and not 2<=lead<=ids[4]-ids[3]:
        raise ValueError("先読みは2コマ以上、握る時点から決めまでに収めてください")
    fixed={grasp.EVENTS[i]:original[i] for i in (1,2,3,6,7,8)}
    info=dict(request=deepcopy(spec),fps=fps,style=style,settings=opts,overrides=sorted(settings or {}),
              cue_frame=start,reaction_frame=look,reaction_s=(look-start)/fps,
              target=target,lead_frames=lead,fixed=fixed,key_frame=ids[4],intervals=intervals)
    if "相手" in spec:
        partner=spec["相手"]
        if not isinstance(partner,dict) or set(partner)!={"位置m","開始秒","終了秒"}:
            raise ValueError("相手の位置m・開始秒・終了秒が必要です")
        if not isinstance(partner["位置m"],list) or len(partner["位置m"])!=3:
            raise ValueError("相手の目の位置を世界座標で指定してください")
        for value in partner["位置m"]:
            grasp._number(value,-600,600,"位置m")
        for name in ("開始秒","終了秒"):
            grasp._number(partner[name],0,86400,name)
        a,b=[round(partner[k]*fps) for k in ("開始秒","終了秒")]
        ramp=max(3,round(.22*fps))
        if a<intervals["静止"][1] or b>ids[6] or b-a<2*ramp+1:
            raise ValueError(f"相手を見る区間は決めの静止後から置くまで、移行を含め{2*ramp+1}コマ以上です")
        info["partner"]=dict(point=partner["位置m"].copy(),first=a,last=b,ramp=ramp)
    return action,opts,Direction(target,lead,blink,info)

def glance(s,p,partner):
    """MP12。握りを解いた後、揺れを解く前に、首から先だけを相手へ向ける。"""
    import numpy as np
    from copy import copy
    from ..film.face import turn_head
    from ..film.view import angles
    from .tools import ss5

    a,b,ramp=partner["first"],partner["last"],partner["ramp"]
    t=np.arange(p.F)
    w=ss5(a,a+ramp,t)-ss5(b-ramp,b,t)
    goal=np.broadcast_to(partner["point"],(p.F,3))
    pivot=s.marks.eyes if s.marks is not None else None
    yaw,pitch=angles(s.rig,p.D,p.P,p.root,goal,pivot)
    if np.any((w>0)&((abs(yaw)>75)|(abs(pitch)>70))):
        raise ValueError("相手の目標が正面の範囲外です。体の向きか目標を調整してください")
    # 目は先に動き、作業に戻るときには首よりも長く相手を捉える。
    head=ss5(a,a+ramp+1,t)-ss5(b-ramp-1,b,t)
    y=head*np.clip(yaw*.80,-24,24)
    z=head*np.clip(pitch*.85,-24,24)
    result=copy(p)
    result.D,result.P=turn_head(s.rig,p.D,p.P,y,z)
    fixed=w==0
    result.D[:,fixed]=p.D[:,fixed]
    result.P[:,fixed]=p.P[:,fixed]
    info=dict(partner,head_yaw_deg=y.round(3).tolist(),head_pitch_deg=z.round(3).tolist(),
              blend=w.tolist())
    return result,info
