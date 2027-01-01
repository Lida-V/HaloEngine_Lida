# Copyright (c) 2026 Lida
"""MC20・22。ひだの開放辺に点を足し、既存の頂点を固定して交差を解く。"""
import argparse
from copy import copy
import json
from pathlib import Path
import numpy as np
from . import modifiers, split_pose
from .cloth_camera import directions
from .cloth_patch import Patch
from .core.coords import mm_to_m, m_to_mm
from .film.output_match import Frames, Scene
from .model_crossings import exposure, hits
from .modeling.clearance import separation
from .modeling.fold import distortion
from .move.audit import Surface
from .quality.cross import EPS, crossing


def shape(parent, children):
    """各子面を、移動前の親面の半分と比較する。"""
    a,b,c = np.asarray(parent,float)
    n = np.cross(b-a,c-a)*.5
    if n@n == 0:
        raise ValueError("分割前のひだに面積がありません")
    t = np.asarray(children,float)
    v = np.cross(t[...,1,:]-t[...,0,:],t[...,2,:]-t[...,0,:])
    ratio = (v@n)/(n@n)
    cosine = (v@n)/np.maximum(np.linalg.norm(v,axis=-1)*np.linalg.norm(n),1.e-30)
    turn = np.degrees(np.arccos(np.clip(cosine,-1,1)))
    ok = ((abs(ratio-1)<=.1)&(turn<=12)).all(-1)
    return ok,ratio,turn


def clearance(children, other):
    t = np.concatenate((children,np.broadcast_to(other,children.shape)),axis=-2)
    return separation(t.reshape(-1,6,3))[0].reshape(children.shape[:-2]).min(-1)


def candidates(patch, face, edge, start, contacts):
    """元の面と相手が交わる全姿勢で候補を絞る。追加点にも実際の4骨を使う。"""
    frames = patch.frames
    st = frames.stage
    part = patch.parts[1].part
    cut = dict(id="fold_mid",op="split_edge",ids=[edge],targets=["film"])
    obj = Surface(modifiers.convert(part,dict(steps=[cut]),"film",{}),st.rig,st.scale)
    d = directions(patch.limit)
    worst = np.zeros(len(d))
    for f,others in contacts.items():
        w = patch.frame(f)
        tri = np.roll(w.v[w.lookup[1,face]].astype(float),-start,axis=0)
        if f<0:
            shift = d
        elif obj.weights is None or obj.unbound[-1]:
            shift = d/st.scale
        else:
            m,_ = frames.pose(f)
            r = (obj.weights[-1:]@m.reshape(len(m),12)).reshape(3,4)[:,:3]
            shift = d@r.T/st.scale
        q = np.broadcast_to(tri,(len(d),2,3,3)).copy()
        q[:,0,1] = q[:,1,0] = tri[:2].mean(0)+shift
        keep,ratio,turn = shape(tri,q)
        worst = np.maximum(worst,np.maximum(abs(ratio-1)*10,turn/12).max(1))
        for other in others:
            ix = np.flatnonzero(keep)
            if not len(ix):
                return []
            keep[ix] &= clearance(q[ix],w.v[w.lookup[other]])>EPS
        if not keep.any():
            return []
        d,worst = d[keep],worst[keep]
    rank = np.argsort(worst+np.linalg.norm(d,axis=1)/patch.limit,kind="stable")
    return [(cut,d[i]) for i in rank[:6]]


def preview(stage,plan,name,spec):
    """通常の映像用履歴を複製で評価。元の部品、骨の動き、補正曲線は変えない。"""
    st,p = copy(stage),copy(plan)
    st.base = copy(stage.base)
    st.base.parts = dict(stage.base.parts)
    p.w,p.report = dict(plan.w),{}
    modifiers.character(st.base,{name:spec},"film",{})
    split_pose.apply(st,p)
    return st,p


def nearby(w,face,children,corner,tri=None):
    """子面を、隣接面を含む人物全部と照合。相手の番号は分割前に統一。"""
    i = w.lookup[1,face]
    other = np.delete(np.arange(len(w.v)),i)
    a,b,c = np.roll(w.groups[i],-corner)
    v = np.concatenate((children,w.v[other]))
    local = [[a,-1,c],[-1,b,c]] if tri is None else np.array([a,b,c,-1,-2])[tri]
    groups = np.vstack((local,w.groups[other]))
    count = len(children)
    labels = np.zeros(len(v),int)
    labels[:count] = -1
    h = crossing(v.reshape(-1,3),np.arange(len(v)*3).reshape(-1,3),GA=groups,labelA=labels)
    for j,k in zip(h["i"],h["j"]):
        if max(j,k)<count:
            return False
        name = w.names[other[max(j,k)-count]]
        if name[0]==0 or tuple(sorted(((1,face),name))) not in w.before:
            return False
    return True


def screen(scene,f,pair):
    scene.update(f)
    objects = [scene.f.person[scene.f.names.index(n)] for n in pair]
    vertices = [scene.V[scene.offset[n]:scene.offset[n]+len(o.part.V)] for n,o in zip(pair,objects)]
    pairs,h = hits(*objects,*vertices)
    labels = exposure(scene,h,range(len(pairs)))
    return {pairs[i]:float(m_to_mm(h["length"][i])) for i,v in labels.items() if v=="visible"}


def verify(patch,face,corner,contacts,st,p,*,tri=None):
    new = Frames(st,p)
    b = new.person[new.names.index(patch.pair[1])]
    count = 2 if tri is None else len(tri)
    stats = dict(min_area=1.,max_area=1.,max_turn_deg=0.,min_gap_mm=None)
    for f in dict.fromkeys([*contacts,-1,*range(p.F)]):
        w = patch.frame(f)
        y = b.part.V*st.scale if f<0 else b.vertices(*new.pose(f))
        children = y[b.part.T[face:face+count]]
        parent = w.v[w.lookup[1,face]]
        if tri is None:
            ok,ratio,turn = shape(parent,children)
        else:
            t,a,c = np.roll(parent.astype(float),-corner,axis=0)
            reference = np.array([t,a,c,(t+a)/2,(t+c)/2])[tri]
            ratio,cosine = distortion(reference,children.astype(float))
            turn = np.degrees(np.arccos(cosine))
            ok = np.all((abs(ratio-1)<=.1)&(turn<=12))
        if not ok or not nearby(w,face,children,corner,tri):
            return None
        stats["min_area"] = min(stats["min_area"],float(ratio.min()))
        stats["max_area"] = max(stats["max_area"],float(ratio.max()))
        stats["max_turn_deg"] = max(stats["max_turn_deg"],float(turn.max()))
        for other in contacts.get(f,()):
            gap = clearance(children,w.v[w.lookup[other]])
            if gap<=EPS:
                return None
            stats["min_gap_mm"] = min(stats["min_gap_mm"] or float("inf"),float(m_to_mm(gap)))
    before,after = Scene(patch.frames),Scene(new)
    rows = []
    for f in range(p.F):
        old = screen(before,f,patch.pair)
        current = screen(after,f,patch.pair)
        # 対象面の交差は全消去が条件。子面への付け替えや遮蔽だけでは採用しない。
        if any(face<=j<face+count for i,j in current):
            return None
        visible = {(i,j-(count-1 if j>face else 0)) for i,j in current}
        if visible-old.keys():
            return None
        rows.extend(dict(frame=f,pair=[i,j],mm=v) for (i,j),v in old.items() if j==face)
    return dict(**stats,removed_visible=rows,frames=p.F)


def prepare(stage,plan,pair,face,limit_mm):
    if not np.isfinite(limit_mm) or limit_mm<=0 or len(set(pair))!=2:
        raise ValueError("異なる2部品と正の移動上限を指定してください")
    name = pair[1]
    history = modifiers.read(stage.folder)
    if modifiers.has_history(stage.folder,name) or any(hasattr(q,"split_pose") for q in stage.base.parts.values()):
        raise ValueError("対象に既存の履歴または映像の分割追従があります")
    part = stage.base.parts[name]
    if part.quads is not None or not 0<=face<len(part.T):
        raise ValueError("三角形だけの裏地と、その面番号を指定してください")
    # Patch の探索範囲は裏地の対象面だけに絞る。
    surface = modifiers.surface(part)
    patch = Patch(stage,plan,pair,[],mm_to_m(limit_mm),extra=np.asarray(surface.ids)[part.T[face]])
    if face not in patch.parts[1].faces:
        raise ValueError("裏地の表示面を指定してください")
    patch.moving[1] = patch.parts[1].faces==face
    contacts = {}
    for f in range(-1,plan.F):
        others = sorted(i for i,j in patch.frame(f).before if i[0]==0 and j==(1,face))
        if others:
            contacts[f] = others
    return history,surface,patch,contacts


def suggest(stage,plan,pair,face,limit_mm=.5):
    """指定した裏地の1面を検査し、成立した履歴だけを返す。"""
    history,surface,patch,contacts = prepare(stage,plan,pair,face,limit_mm)
    name = pair[1]
    part = stage.base.parts[name]
    if not contacts:
        return None
    for key,rows in surface.edges().items():
        if len(rows)!=1 or rows[0][0]!=face:
            continue
        corner = list(part.T[face]).index(rows[0][1])
        for cut,d in candidates(patch,face,key,corner,contacts):
            move = dict(id="fold_shift",op="move",ids=[cut["id"]+"."+key],
                        targets=["film"],delta=(d/stage.scale).tolist())
            spec = dict(source=modifiers.signature(part),steps=[cut,move],follow_split=cut["id"])
            result = verify(patch,face,corner,contacts,*preview(stage,plan,name,spec))
            if result is not None:
                history.setdefault("parts",{})[name] = spec
                return history,dict(**result,edge=key,move_mm=float(m_to_mm(np.linalg.norm(d))))
    return None


def main():
    from . import cli,stage
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("project")
    parser.add_argument("--pair",nargs=2,required=True)
    parser.add_argument("--face",type=int,required=True)
    parser.add_argument("--limit-mm",type=float,default=.5)
    parser.add_argument("--multi",action="store_true",help="2本の開放辺を同時に補正")
    parser.add_argument("--free-tip",action="store_true",help="2辺の共通端が1面だけに属す場合にその移動も試す")
    parser.add_argument("--also-movie",action="append",default=[],help="同じ人物・場面で追加検査する作品のmovie")
    parser.add_argument("--out",type=Path,required=True)
    args = parser.parse_args()
    if not args.multi and (args.free_tip or args.also_movie):
        parser.error("--free-tip と --also-movie は --multi と併用してください")
    folder,cfg = cli.load(args.project)
    st = stage.Stage(cfg,folder,plan_only=True,detail="元")
    movie = cfg["movie"]
    p = st.plan(movie["shots"],movie["fps"],movie["size"])
    if args.multi:
        from .cloth_fold_multi import suggest_multi
        plans = [p]
        for path in args.also_movie:
            movie = cli.load(path)[1]["movie"]
            plans.append(st.plan(movie["shots"],movie["fps"],movie["size"]))
        result = suggest_multi(st,plans,args.pair,args.face,args.limit_mm,free_tip=args.free_tip)
    else:
        result = suggest(st,p,args.pair,args.face,args.limit_mm)
    if result is None:
        raise SystemExit("全姿勢で条件を満たす案がありません。履歴は保存しません。")
    history,report = result
    with args.out.open("x",encoding="utf8") as file:
        json.dump(history,file,ensure_ascii=False,indent=2)
    print(json.dumps(report,ensure_ascii=False,indent=2))


if __name__=="__main__":
    main()
