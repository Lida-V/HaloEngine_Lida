# Copyright (c) 2027 Lida
"""本人の腕で胸を押す。表示用の肌と衣装をカットごとに計算し、試写中だけ適用する。"""
from contextlib import contextmanager

import numpy as np

from ..core.coords import skel_to_world
from ..film.output_match import Frames
from ..softbody.actor import Mesh, install, skin_faces
from ..softbody.contact import protect
from ..softbody.follow import field, worn
from ..softbody.hands import Target, options, region, sources


class Arms:
    """両手と指はSB01の区分を使い、肘と前腕は別の接触点を求める。"""
    def __init__(self, stage, skin, fps, *, max_mm=6., release_ms=65.):
        self.cfg = options(dict(areas=["chest"], max_mm=max_mm, release_ms=release_ms))
        self.dt = 1./fps
        rig = stage.rig
        self.arms = sources(skin,rig,"LR")
        weights, joints = skin.s.four
        bone = joints[np.arange(len(weights)),weights.argmax(axis=1)][skin.index]
        mask = region(stage,skin.rest,"chest","L") | region(stage,skin.rest,"chest","R")
        exclude = np.zeros(len(mask),bool)
        for side in "LR":
            tags = np.array([n.partition(".")[0] if n.endswith("."+side) else "" for n in rig.names])
            upper = np.char.startswith(tags,"UpperArm")[bone]
            fore = np.char.startswith(tags,"Forearm")[bone]
            bend = np.char.startswith(tags,"ElbowBend")[bone]
            exclude |= upper|fore|bend
            center = skel_to_world(rig.H[rig.i["Forearm."+side]],stage.scale)
            elbow = bend|((upper|fore)&(np.linalg.norm(skin.rest-center,axis=1)<.045*stage.scale*stage.base.height))
            for part, use in (("Elbow",elbow),("Forearm",fore&~elbow)):
                ids = np.flatnonzero(use)
                # 区分0は掌と同じ広い押し跡。ラベルの先頭だけ後で外す。
                self.arms[part+"."+side] = ids,np.zeros(len(ids),int)
        # 範囲の縁で最近点が面から辺へ飛ぶと、軽く曲げた指先が判定から消える。
        # 隣の三角形まで調べて、手・前腕・上腕は必ず対象から除く。
        mask[exclude] = False
        mask[skin.faces[mask[skin.faces].any(axis=1)]] = True
        for ids,_ in self.arms.values():
            exclude[ids] = True
        mask[exclude] = False
        self.chest = Target(skin.rest,skin.faces,mask,"chest.both")
        self.mask = np.zeros(len(skin.rest))
        self.mask[self.chest.ids] = 1.

    def step(self, x):
        t = self.chest
        hits = t.detect(x,self.arms,self.cfg)
        motion = t.respond(x,hits,self.cfg,self.dt)
        delta = np.zeros_like(x)
        if motion is not None:
            delta[t.ids] = motion
        name = lambda s:s[5:] if s.startswith(("Hand.Forearm.","Hand.Elbow.")) else s
        return delta,{name(key):float(depth*1000) for key,depth,_,_ in hits}


def contacts(stage, plan):
    """変形前の実際の面から simulate(...,touches=...) 用の接触点を採る。"""
    from .reaction import Touch
    frames = Frames(stage,plan)
    if len(frames.shots)!=1:
        raise ValueError("接触の計算には単一カットが必要です")
    surface = next(s for s in frames.person if s.part is stage.base.face)
    skin = Mesh(surface,stage.scale,skin_faces(stage))
    arms = Arms(stage,skin,plan.fps)
    t = arms.chest
    points = []
    for f in range(plan.F):
        x = skin.points(frames.pose(f,video=False))
        for key,depth,face,point in t.detect(x,arms.arms,arms.cfg):
            a,b,c = x[t.ids[t.faces[face]]]
            normal = np.cross(b-a,c-a)
            # root は骨格から世界への回転・拡縮・平行移動を含む。
            m = plan.root[f,:3,:3]
            y = np.linalg.solve(m,point-plan.root[f,:3,3])*stage.scale
            n = m.T@normal
            source = key[5:] if key.startswith(("Hand.Elbow.","Hand.Forearm.")) else key
            points.append(Touch(f,source,y,n/np.linalg.norm(n),depth))
    return points


def solve(stage, plan, *, clothing=None, garment_rules=None, max_mm=6., release_ms=65.):
    """使う直前の plan.D と plan.P を参照。clothing=None は近い衣装を選ぶ。"""
    frames = Frames(stage,plan)
    surfaces = {s.part.name:s for s in frames.person}
    skin = Mesh(surfaces[stage.base.face.name],stage.scale,skin_faces(stage))
    response = Arms(stage,skin,plan.fps,max_mm=max_mm,release_ms=release_ms)
    if clothing is None:
        clothing = [n for n in worn(surfaces,skin,response.mask,stage.scale,Mesh) if "髪" not in n]
    if not isinstance(clothing,(list,tuple)) or any(n not in surfaces or n==skin.name for n in clothing):
        raise ValueError("衣装部品名の一覧を指定してください")
    from . import garments as cloth
    rules = cloth.rules(garment_rules,surfaces,skin.name)
    clothing = [n for n in dict.fromkeys([*clothing,*rules])
                if n not in rules or rules[n]["mode"]!="off"]
    probe = cloth.Arms(skin,response.arms) if any(r["mode"]!="off" for r in rules.values()) else None
    garments = [Mesh(surfaces[n],stage.scale) for n in clothing]
    weights = [field(skin.rest,q.rest)*rules.get(q.name,{}).get("follow",1.) for q in garments]
    data,records = [],[]
    cap = max_mm*.001
    for start,count in frames.shots:
        response.chest.state.fill(0.)
        for i in range(int(start),int(start+count)):
            pose = frames.pose(i)
            x = skin.points(pose)
            delta,hits = response.step(x)
            changes = {q.name:((),None) for q in (skin,*garments)}
            cloth_mm = remaining = 0.
            if delta.any():
                protect(x,skin.faces,delta,cap*response.mask)
                changes[skin.name] = skin.key(pose,delta)
                after = response.chest.detect(x+delta,response.arms,response.cfg)
                remaining = max((d*1000 for _,d,_,_ in after),default=0.)
            checks = {}
            if probe is not None:
                probe.pose(x)
            if delta.any() or probe is not None:
                for q,w in zip(garments,weights):
                    move = w@delta
                    if not move.any() and q.name not in rules:
                        continue
                    pts = q.points(pose)
                    if move.any():
                        protect(pts,q.faces,move,cap*(w@response.mask))
                    if q.name in rules:
                        checks[q.name] = cloth.adjust(probe,pts,q.faces,move,rules[q.name])
                    if move.any():
                        changes[q.name] = q.key(pose,move)
                        cloth_mm = max(cloth_mm,float(np.linalg.norm(move,axis=1).max()*1000))
            # 再検出では面の向き・最近点が変わり、深い接触が候補から消えることがある。
            # 実際に動かした距離を超える押し込みは必ず要確認に残す。
            skin_mm = float(np.linalg.norm(delta,axis=1).max()*1000)
            excess = max(0.,max(hits.values(),default=0.)-skin_mm)
            data.append(changes)
            records.append(dict(frame=i,depth_mm=hits,skin_mm=skin_mm,
                                clothing_mm=cloth_mm,remaining_mm=remaining,excess_mm=excess,
                                garments=checks))
    cloth_review = [r["frame"] for r in records if any(v["over_mm"]>1e-5 for v in r["garments"].values())]
    skin_review = [r["frame"] for r in records if max(r["remaining_mm"],r["excess_mm"])>1.]
    return data,dict(clothing=clothing,garment_rules=rules,frames=records,
                     garment_review=cloth_review,skin_review=skin_review,
                     review=sorted(set(cloth_review+skin_review)))


@contextmanager
def pressed(stage,plan,**options):
    """with pressed(stage,plan) as (preview,report) で preview を描く。"""
    data,report = solve(stage,plan,**options)
    with install(stage,plan,data) as preview:
        yield preview,report


@contextmanager
def coupled(stage,plan,*,keep_touch=False,stiffness=900.,max_mm=6.,release_ms=65.,
            clothing=None,garment_rules=None,rounds=150,**options):
    """単一カットの試写。再計算後に実際の肌でもう一度接触時刻・深さを検査する。"""
    from copy import copy
    from . import simulate, diagnose
    from .. import move
    from ..split_pose import motion_base
    m = plan.solved
    if (len(m.cuts)!=1 or len(plan.shots)!=1 or
            not np.allclose(plan.motion_clock,np.arange(plan.F),atol=1e-6,rtol=0.) or
            any(v is not None for v in (*m.props,*m.balls))):
        raise ValueError("等速で持ち物のない単一カットを指定してください")
    if any(k in plan.shots[0] for k in ("stretch","smear","foreshorten")):
        raise ValueError("画面用の誇張は接触を解いた後に適用してください")
    rig = stage.rig
    hits = contacts(stage,plan)
    base = motion_base(stage.base)
    rig.shape = move.shape.measure(rig,base)
    history = []
    for attempt in range(2):
        x = simulate(rig,stage.scale,plan.D,plan.P,m.touch,plan.fps,touches=hits,
                     stiffness=stiffness,keep_touch=keep_touch,depth_limit=max_mm*.001,
                     rounds=rounds,**options)
        alt = copy(m)
        alt.G,alt.pel = x.G,x.pelvis
        alt.D,alt.P = rig.fk(alt.G,alt.pel)
        keys = move.knees(rig,alt.D,base)
        alt.keys = dict(m.keys,**keys)
        alt.series = []
        alt.report = dict(ok=False,wholebody=diagnose(x))
        alt = move.resway(rig,stage.base.chains,alt,alt.D,plan.fps,stage.scale,base=base)
        view = copy(plan)
        view.solved,view.D,view.P,view.report = alt,alt.D,alt.P,alt.report
        view.motion_series = []
        view.w = dict(plan.w,**keys)
        data,report = solve(stage,view,clothing=clothing,garment_rules=garment_rules,max_mm=max_mm,release_ms=release_ms)
        difference = compare(x.reaction,report["frames"])
        if attempt or not difference or not keep_touch:
            break
        # 接触中に最近面が変わった場合、同じ点の押し込みを実測との差で補正。
        # 離脱・新規接触・上限超過は同じ面とみなさず、診断に残す。
        from dataclasses import replace
        corrections = {(r["frame"],r["source"]):r for r in difference
                       if 0.<r["actual_mm"]<=max_mm and 0.<r["expected_mm"]<=max_mm}
        changed = []
        for i,t in enumerate(hits):
            row = corrections.get((t.frame,t.source))
            if row is not None and t.depth<=max_mm*.001:
                depth = t.depth+.001*(row["actual_mm"]-row["expected_mm"])
                if 0.<depth<=max_mm*.001:
                    hits[i] = replace(t,depth=depth)
                    changed.append(row)
        if not changed:
            break
        history.append(changed)
    report["wholebody"] = alt.report["wholebody"]
    report["refit"] = history
    report["difference"] = difference
    report["review"] = sorted(set(report["review"])|{r["frame"] for r in difference})
    x.surface_review = sorted(set(report["skin_review"])|{r["frame"] for r in difference})
    x.garment_review = report["garment_review"].copy()
    if x.surface_review:
        report["wholebody"]["review"].append("surface_contact")
    if x.garment_review:
        report["wholebody"]["review"].append("garment_contact")
    with install(stage,view,data) as preview:
        yield preview,x,report


def compare(reaction,frames):
    """ずれが1mm超の接触に加え、反力と接触の片方だけがあったコマも記録する。"""
    expected = {(r["frame"],r["source"]):max(0.,r["depth_mm"])
                for r in (reaction or {}).get("contacts",())}
    actual = {(r["frame"],name):v for r in frames for name,v in r["depth_mm"].items()}
    rows = []
    for f,key in sorted(expected.keys()|actual.keys()):
        a = expected.get((f,key),0.)
        b = actual.get((f,key),0.)
        if abs(a-b)>1. or (min(a,b)==0. and max(a,b)>.1):
            rows.append(dict(frame=f,source=key,expected_mm=a,actual_mm=b))
    return rows
