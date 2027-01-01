# Copyright (c) 2026 Lida
"""布の局所補正を形状キーとして保持。通常はカット単位、adaptive は姿勢別に選ぶ。"""
from copy import copy
import numpy as np
from .modeling.history import checked
from .model_crossings import hits
from .cloth_repair import area


def validate(item,name):
    if (not isinstance(item,dict) or set(item)-{"adaptive"}!={"against","moves"} or
            type(item.get("adaptive",False)) is not bool or
            not isinstance(item["against"],str) or item["against"] in ("",name)):
        raise ValueError("shot_repair には相手部品 against と移動候補 moves が必要です")
    moves = checked(item["moves"])
    if not moves or any(s["op"]!="move" or "ids" not in s or set(s)-{"id","op","ids","delta"}
                        for s in moves):
        raise ValueError("shot_repair の moves は頂点IDを指定した移動に限ります")


def attach(base,name,part,item):
    from .modifiers import surface
    other = item["against"]
    if other not in base.parts:
        raise ValueError(f"shot_repair の相手部品がありません {other}")
    ids = np.asarray(surface(part).ids)
    p = copy(part)
    p.keys = dict(part.keys)
    repairs = []
    if item.get("adaptive"):
        p.fold_curves = repairs
    else:
        p.shot_repairs = repairs
    for step in item["moves"]:
        key = f"Pose.Cloth.{name}.{step['id']}"
        if any(key in q.keys for q in base.parts.values()):
            raise ValueError(f"補正キーが重複しています {key}")
        if not set(step["ids"])<=set(ids):
            raise ValueError(f"{name}: 補正対象の頂点IDが見つかりません")
        d = np.zeros_like(p.V,dtype=float)
        d[np.isin(ids,step["ids"])] = step["delta"]
        p.keys[key] = d
        repairs.append((other,key))
    return p


def apply(st,plan):
    from .move.audit import Surface,frame_data
    from .film.camera import shot_frames
    specs = [(name,other,key) for name,p in st.base.parts.items()
             for other,key in getattr(p,"shot_repairs",())]
    if not specs: return
    driven = {k:np.broadcast_to(np.ravel(v),(plan.F,)) for k,v in st.base.drive(plan.D).items()}
    cuts = shot_frames(plan.shots,plan.fps)
    report = {}
    for name,other,key in specs:
        if key in plan.w or key in driven:
            raise ValueError(f"補正キーの指定が重複しています {key}")
        a,b = [Surface(st.base.parts[n],st.rig,st.scale) for n in (other,name)]
        touched = b.part.keys[key].any(1)
        tri = b.part.T[touched[b.part.T].any(1)]
        if not len(tri):
            raise ValueError(f"{key}: 動かす面がありません")
        rest = set(hits(a,b,a.part.V*st.scale,b.part.V*st.scale)[0])
        curve = np.zeros(plan.F)
        info = []
        for shot,(start,count) in zip(plan.shots,cuts):
            removed = 0
            reason = None
            for f in range(start,start+count):
                mat,w = frame_data(st,plan,shot,f,driven)
                va,vb = a.vertices(mat,w),b.vertices(mat,w)
                after = b.vertices(mat,{**w,key:1.})
                if np.any((area(vb,tri)*area(after,tri)).sum(1)<=0):
                    reason = "orientation"
                    break
                before = set(hits(a,b,va,vb)[0])
                trial = set(hits(a,b,va,after)[0])
                if not trial<=before:
                    reason = "new_pair"
                    break
                if not set(hits(b,b,after,after)[0])<=set(hits(b,b,vb,vb)[0]):
                    reason = "self"
                    break
                removed += len((before-rest)-trial)
            if not reason and not removed:
                reason = "no_gain"
            if not reason:
                curve[start:start+count] = 1.
            info.append(dict(first=int(start),frames=int(count),enabled=reason is None,
                             reason=reason,removed=removed if not reason else 0))
        plan.w[key] = curve
        report[key] = info
    plan.report["shot_repair"] = report
