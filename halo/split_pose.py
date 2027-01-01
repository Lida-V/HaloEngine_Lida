# Copyright (c) 2026 Lida
"""各辺の分割点を両端の中点へ追従させ、局所補正を各姿勢へ写す。"""
from copy import copy
import numpy as np
from .core.coords import mm_to_m,m_to_mm
from .modeling.history import History,TARGETS


def attach(base,source,part,spec):
    from .modifiers import surface
    label = spec["follow_split"]
    steps = [s for s in spec["steps"][:spec.get("cursor")] if "film" in s.get("targets",TARGETS)]
    if not any(s["id"]==label for s in steps):
        return part  # 分割を取り消した履歴
    pos = next(i for i,s in enumerate(steps) if s["id"]==label)
    state = History(surface(source),steps[:pos],"film").evaluate()
    result = copy(part)
    result.keys = dict(part.keys)
    existing = set(part.keys).union(*(p.keys for p in base.parts.values()))
    # 分割前からある異なる辺のみ。生成点を端点にすると曲線どうしに依存が生じる。
    edges = state.edges()
    start = len(state.ids)
    groups = {}
    moving = False
    for step in steps[pos:]:
        ids = step.get("ids",[])
        if step["op"]=="move" and len(ids)==1 and len(groups)==2:
            # 2開放辺の共通端で1面にしか属さない点に限る。両中点は移動後の端点を参照。
            left,right = groups.values()
            common = np.intersect1d(left[1],right[1])
            if len(common)==1 and state.ids[common[0]]==ids[0] and state.ids.count(ids[0])==1 and sum(
                    common[0] in face for face in state.faces)==1:
                # 履歴の move は分割済みの中点を動かさない。追従側の基準だけ半分移る。
                for group in groups.values():
                    group[3][:] -= np.asarray(step["delta"],float)*.5
                moving = True
                continue
        if step["op"]=="move" and len(ids)==1 and ids[0] in groups:
            moving = True
            groups[ids[0]][3][:] += np.asarray(step["delta"],float)
            continue
        if moving or step["op"]!="split_edge" or len(ids)!=1 or ids[0] not in edges:
            raise ValueError("follow_split は元の辺を分割後、追加点と2辺の自由端だけを移動できます")
        key = ids[0]
        # UVの縫い目では同じ曲線を全格納先に適用。追加順は Surface.split_edge と同じ。
        ends = list(dict.fromkeys(tuple(sorted((u,v))) for _,u,v in edges.pop(key)))
        slots = np.arange(start,start+len(ends))
        start += len(ends)
        if not ends or start>len(part.V):
            raise ValueError("follow_split の分割点と元の辺が対応しません")
        names = [f"Pose.Split.{part.name}.{step['id']}.{axis}" for axis in "XYZ"]
        if existing.intersection(names):
            raise ValueError("follow_split の補正キーが重複しています")
        existing.update(names)
        for axis,k in enumerate(names):
            v = np.zeros_like(part.V)
            v[slots,axis] = mm_to_m(1.)
            result.keys[k] = v
        groups[step["id"]+"."+key] = (slots,np.array(ends),names,np.zeros(3))
    if start!=len(part.V):
        raise ValueError("follow_split の分割点と元の辺が対応しません")
    result.split_pose = list(groups.values())
    result.split_shift = result.split_pose[0][3]
    # 追加点を体格計測や腕・裾の当たりの入力に混ぜると、動き自体が変わる。
    if pos==0:
        result.split_source = source
    else:
        from .modifiers import convert
        result.split_source = convert(source,dict(steps=steps[:pos]),"film",{})
    return result


def motion_base(base):
    original = {n:p.split_source for n,p in base.parts.items() if hasattr(p,"split_source")}
    if not original:
        return base
    result = copy(base)
    result.parts = {**base.parts,**original}
    return result


def apply(stage,plan):
    from .move.audit import Surface,frame_data
    from .film.camera import shot_frames
    driven = {k:np.broadcast_to(np.ravel(v),(plan.F,)) for k,v in stage.base.drive(plan.D).items()}
    for name,part in stage.base.parts.items():
        if not hasattr(part,"split_pose"):
            continue
        groups = part.split_pose
        keys = [k for _,_,names,_ in groups for k in names]
        slots = np.concatenate([row[0] for row in groups])
        ends = np.vstack([row[1] for row in groups])
        if any(k in plan.w or k in driven for k in keys):
            raise ValueError("follow_split の補正キーが映像の指定と重複しています")
        obj = Surface(part,stage.rig,stage.scale)
        curves = np.zeros((plan.F,len(keys)))
        peak = np.zeros(2)
        for shot,(start,count) in zip(plan.shots,shot_frames(plan.shots,plan.fps)):
            for f in range(start,start+count):
                m,w = frame_data(stage,plan,shot,f,driven)
                y = obj.vertices(m,w)
                targets = []
                for i,(ids,edge,_,shift) in enumerate(groups):
                    linear = transform(obj,m,ids[0])
                    if np.linalg.cond(linear)>1.e6:
                        raise ValueError(f"{name} {f}コマ目で分割点の変形を逆算できません")
                    center = y[edge].mean(1)+linear@shift
                    targets.append(center)
                    delta = center-y[ids]
                    peak[0] = max(peak[0],np.linalg.norm(delta,axis=1).max())
                    curves[f,3*i:3*i+3] = m_to_mm(np.linalg.solve(linear,delta[0]))
                z = obj.vertices(m,{**w,**dict(zip(keys,curves[f]))})
                err = np.linalg.norm(z[slots]-np.vstack(targets),axis=1).max()
                if err>mm_to_m(.001):
                    raise ValueError(f"{name} {f}コマ目で分割点が補正後の目標と一致しません")
                peak[1] = max(peak[1],err)
        plan.w.update(zip(keys,curves.T))
        plan.report.setdefault("follow_split",{})[name] = dict(
            keys=keys,slots=slots.tolist(),ends=ends.tolist(),frames=plan.F,
            before_mm=float(m_to_mm(peak[0])),after_mm=float(m_to_mm(peak[1])))


def transform(obj,m,slot):
    if obj.weights is None or obj.unbound[slot]:
        return np.eye(3)
    return (obj.weights[slot:slot+1]@m.reshape(len(m),12)).reshape(3,4)[:,:3]
