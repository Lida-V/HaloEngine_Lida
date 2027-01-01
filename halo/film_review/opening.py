"""自動作成した挨拶の笑顔と会釈を、腕・重心の動き出しに合わせる。"""
from copy import deepcopy
import numpy as np


def align(job,record):
    end = record["frames"]-1
    shots = record["plan"]["shots"]
    if (job.get("motion")!="idle" or "sequence" in job or len(shots)!=1
            or job.get("performance")!={"0":{"smile":.85}}
            or job.get("seconds")!=shots[0]["seconds"]):
        raise ValueError("自動で笑顔を付けた立ち演技を指定してください")
    keys = shots[0].get("expression",[])
    if len(keys)!=1 or set(keys[0])!={"t","over","smile","joy"} or keys[0]["t"]<=.001:
        raise ValueError("既存の表情のタイミングを保持します")
    edits = deepcopy(job.get("edits",[]))
    nod = [e for e in edits if e["part"]=="Head"]
    torso = [e for e in edits if e["part"]=="UpperChest"]
    if (len(nod)!=1 or len(torso)!=1 or
        nod[0]!=dict(part="Head",method="joint",turn=[0,6.,0],frame=torso[0]["frame"],range=[1,end-1])
        or torso[0]!=dict(part="UpperChest",method="joint",turn=[0,2.,-2.],
                          frame=nod[0]["frame"],range=[0,end])
        or not any(e["part"]=="Pelvis" and e["method"]=="goal" and "hold" not in e
                   and e["range"]==[0,end] for e in edits)):
        raise ValueError("自動作成の会釈と重心移動を指定してください")
    hands = [e for e in edits if e["part"] in ("Hand.L","Hand.R") and e["method"]=="goal"]
    if len(hands)!=1 or hands[0].get("space")!="chest" or hands[0]["range"]!=[0,end]:
        raise ValueError("胸を基準にした片手の挨拶を指定してください")
    nod[0]["range"][0] = 0
    # 最初のキーが0秒だと初期値扱いになり、笑顔が全コマ最大になる。
    key = keys[0]
    expression = [dict(key,t=.001,over=round(key["t"]+key["over"]-.001,6))]
    out = dict(job,edits=edits)
    out.pop("performance")
    out["sequence"] = [dict(motion=out.pop("motion"),seconds=out.pop("seconds"),expression=expression)]
    return out


def measure(mesh,record):
    """書き出し後の表情と骨の実測。先頭を0とする。"""
    face = [w for k,w in zip(mesh.parts["Face.Skin"].keys,mesh.weights["Face.Skin"].T)
            if k.startswith("mouthSmile")]
    if not face:
        raise ValueError("笑顔を計測できません")
    weights = np.max(face,axis=0)
    def start(values,minimum):
        ids = np.flatnonzero(np.abs(values-values[0])>minimum)
        return int(ids[0]) if len(ids) else None
    motion = {}
    for name in ("Head","Hand.L","Hand.R","Pelvis"):
        xyz = np.asarray([r[name] for r in record["timeline"]])
        motion[name] = start(np.linalg.norm(xyz-xyz[0],axis=1),.0001)
    return dict(mouthSmile=start(weights,.005),peak=int(weights.argmax()),
                strength=float(weights.max()),motion=motion)


def improved(old,new):
    if not old or not new or None in (old["mouthSmile"],new["mouthSmile"]):
        return False
    start = new["mouthSmile"]
    return (start<old["mouthSmile"] and old["peak"]==new["peak"]
            and bool(np.isclose(old["strength"],new["strength"]))
            and all(v is not None and abs(v-start)<=1 for v in new["motion"].values()))
