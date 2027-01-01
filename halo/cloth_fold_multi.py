# Copyright (c) 2026 Lida
"""開放辺2本を持つひだを分割し、複数の映像に共通する補正履歴を探す。"""
import numpy as np
from . import modifiers,split_pose
from .cloth_fold import prepare,preview,verify
from .core.coords import mm_to_m,m_to_mm
from .modeling.history import edge
from .modeling.fold import solve
from .move.audit import Surface


def layout(part,surface,face):
    """各分割順で実際に生成された子面を、共通端・隣2点・追加2点の番号へ戻す。"""
    edges = surface.edges()
    for corner in range(3):
        vertices = np.roll(part.T[face],-corner)
        tip,a,b = [surface.ids[i] for i in vertices]
        keys = [edge(tip,a),edge(tip,b)]
        if not all(len(edges[k])==1 for k in keys):
            continue
        unique = surface.ids.count(tip)==1 and np.count_nonzero(part.T==vertices[0])==1
        for order in ((0,1),(1,0)):
            cuts = [dict(id=f"fold_mid_{i}",op="split_edge",ids=[keys[i]],targets=["film"]) for i in order]
            obj = modifiers.convert(part,dict(steps=cuts),"film",{})
            slots = [len(part.V)+j for j in order]
            ids = [*vertices,*slots]
            if len(obj.V)!=len(part.V)+2 or len(obj.T)!=len(part.T)+2:
                raise ValueError("2辺の分割点と子面の対応が一致しません")
            tri = np.array([[ids.index(i) for i in t] for t in obj.T[face:face+3]])
            yield corner,cuts,tri,obj,[vertices[0],*slots],tip if unique else None


def fit(groups,face,corner,tri,obj,slots,limit,free):
    """実際の4骨で各追加点の移動を写す。姿勢ごとに相手をすべて制約へ入れる。"""
    rest,matrices,other = [],[],[]
    for patch,contacts in groups:
        stage = patch.frames.stage
        skin = Surface(obj,stage.rig,stage.scale)
        for f,targets in contacts.items():
            w = patch.frame(f)
            t,a,b = np.roll(w.v[w.lookup[1,face]].astype(float),-corner,axis=0)
            matrix = [np.eye(3)]*3
            if f>=0:
                m,_ = patch.frames.pose(f)
                matrix = [split_pose.transform(skin,m,i)/stage.scale for i in slots]
            for key in targets:
                rest.append([t,a,b,(t+a)/2,(t+b)/2])
                matrices.append(matrix)
                other.append(w.v[w.lookup[key]])
    return solve(m_to_mm(np.array(rest)),np.array(matrices),m_to_mm(np.array(other,float)),tri,limit,free)


def suggest_multi(stage,plans,pair,face,limit_mm=.5,*,free_tip=False):
    if not plans:
        raise ValueError("検査する映像が必要です")
    name = pair[1]
    groups = []
    for p in plans:
        history,surface,patch,contacts = prepare(stage,p,pair,face,limit_mm)
        groups.append((patch,contacts))
    if not any(contacts for _,contacts in groups):
        return None
    part = stage.base.parts[name]
    layouts = list(layout(part,surface,face))
    for free in ([False,True] if free_tip else [False]):
        options = []
        for corner,cuts,tri,obj,slots,tip in layouts:
            if free and tip is None:
                continue
            fit_result = fit(groups,face,corner,tri,obj,slots,limit_mm,free)
            if fit_result is None:
                continue
            x,cost = fit_result
            # 追従する中点からの差を、分割直後の点からの差に直して記録する。
            x[1:] += .5*x[0]
            added = [s["id"]+"."+s["ids"][0] for s in sorted(cuts,key=lambda s:s["id"])]
            moves = [dict(id=f"fold_shift_{i}",op="move",ids=[key],targets=["film"],
                          delta=mm_to_m(d/stage.scale).tolist())
                     for i,(key,d) in enumerate(zip([tip,*added],x)) if i or free]
            spec = dict(source=modifiers.signature(part),steps=cuts+moves,follow_split=cuts[0]["id"])
            options.append((cost,spec,corner,tri,x))
        for _,spec,corner,tri,x in sorted(options,key=lambda row:row[0]):
            reports = []
            for patch,contacts in groups:
                st,p = preview(stage,patch.frames.plan,name,spec)
                report = verify(patch,face,corner,contacts,st,p,tri=tri)
                if report is None:
                    break
                reports.append(report)
            else:
                history.setdefault("parts",{})[name] = spec
                return history,dict(free_tip=free,move_mm=np.linalg.norm(x,axis=1).tolist(),
                                    edges=[s["ids"][0] for s in spec["steps"][:2]],movies=reports)
    return None
