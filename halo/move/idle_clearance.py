"""MP02 待機時の手と腰衣装。近似の警告と表面の交差は別に判定する。"""
from copy import copy
import numpy as np
from ..quality.cross import crossing
from .audit import Surface,frame_data,scan
from .check import penetration
from .tools import rot,Y


def regions(stage, surfaces):
    r=stage.rig
    hands={sd:{r.i["Hand."+sd]} for sd in "LR"}
    for i,p in enumerate(r.p):
        for group in hands.values():
            if p in group:
                group.add(i)
    waist=[r.i[k] for k in ("Pelvis","Spine","UpperLeg.L","UpperLeg.R")]
    parts={}
    for obj in surfaces:
        if obj.weights is None:
            continue
        dominant=np.asarray(obj.weights.argmax(axis=1)).ravel()[obj.tri]
        masks={sd:np.isin(dominant,list(group)).any(1) for sd,group in hands.items()}
        masks["waist"]=np.isin(dominant,waist).any(1)&~(masks["L"]|masks["R"])
        if any(x.any() for x in masks.values()):
            parts[obj]={k:obj.tri[m] for k,m in masks.items() if m.any()}
    if not all(any(key in t for t in parts.values()) for key in ("L","R","waist")):
        raise ValueError("両手、腰、脚の重みがある面を確認してください")
    return parts


def contacts(stage,plan,parts,first=False):
    driven={k:np.broadcast_to(np.ravel(a),(plan.F,)) for k,a in stage.base.drive(plan.D).items()}
    events=[]
    for f in range(plan.F):
        M,w=frame_data(stage,plan,plan.shots[0],f,driven)
        v={surf:surf.vertices(M,w) for surf in parts}
        for sd in "LR":
            for hand,t in parts.items():
                if sd not in t:
                    continue
                for other,m in parts.items():
                    if "waist" not in m:
                        continue
                    hit=crossing(v[hand],t[sd],v[other],m["waist"])
                    if len(hit["i"]):
                        events.append(dict(frame=f,side=sd,hand=hand.part.name,part=other.part.name,
                                           pairs=len(hit["i"])))
                        if first:
                            return events
    return events


def clear(stage,plan,protect,before):
    """単独の待機カットに限定。全コマに同じ最低外転角を与えて肩から指まで連動させる。"""
    from ..stage import open_arms
    shot=plan.shots[0]
    motion=shot.get("motion") or {"type":"idle"}
    if (len(plan.shots)!=1 or not isinstance(motion,dict) or motion.get("type")!="idle"
            or protect or plan.props[0] is not None or shot.get("timing") or shot.get("foreshorten")):
        raise ValueError("--clear-hands は保護・持ち物・時間演出・遠近補正のない単独の idle 用です")
    r=stage.rig
    surfaces=[Surface(p,r,stage.scale) for p in stage.base.parts.values() if len(p.T)]
    surfaces=[s for s in surfaces if len(s.tri)]
    parts=regions(stage,surfaces)
    hits=contacts(stage,plan,parts)
    info=dict(before=hits,after=hits,min_angle=None)
    if not hits:
        return None,info
    # 外側だけに開くと裾の波を越えられない場合に、少し前にも出す。
    trials = [(x,y) for x in range(0,25,4) for y in (0,6,12,18) if x or y]
    for degree,forward in sorted(trials,key=lambda pair:sum(v*v for v in pair)):
        trial=copy(plan)
        trial.D,trial.P=open_arms(r,plan.D,plan.P,degree)
        if forward:
            chest = trial.D[r.i["UpperChest"]]
            q = chest @ rot(Y,-np.radians(forward)) @ chest.swapaxes(-1,-2)
            for side in "LR":
                i = r.i["UpperArm."+side]
                group = {i}
                for j,parent in enumerate(r.p):
                    if parent in group:
                        group.add(j)
                idx = sorted(group)
                pivot = trial.P[i].copy()
                trial.D[idx] = q @ trial.D[idx]
                trial.P[idx] = pivot + np.einsum("fij,bfj->bfi",q,trial.P[idx]-pivot)
        if penetration(r,trial.D,trial.P,stage.scale) or contacts(stage,trial,parts,first=True):
            continue
        # 面積低下は部品ごとの総数と最小値、ほかの異常は元の位置で比較。
        checked=scan(stage,trial,surfaces)
        if worse(before,checked):
            continue
        from . import body,check
        G = {name:trial.D[i] for i,name in enumerate(r.names)}
        pel = trial.P[r.i["Pelvis"]]-r.H[r.i["Pelvis"]]
        num = body.inspect(body.Body(r,stage.scale),G,pel,trial.touch,1/plan.fps)
        num.update(check.frames(r,trial.D,trial.P,trial.touch,plan.fps,stage.scale))
        if check.issues(num):
            continue
        info.update(after=[],min_angle=degree,forward=forward,physics=num)
        return trial,info
    return None,info


def worse(before,checked):
    from .audit import regressions
    def rest(xs):return [x for x in xs if x["kind"]!="collapse"]
    if regressions(rest(before),rest(checked)):
        return True
    by_key={(x["part"],x["frame"]):x for x in before if x["kind"]=="collapse"}
    for x in checked:
        if x["kind"]=="collapse":
            old=by_key.get((x["part"],x["frame"]))
            if not old or x["count"]>old["count"] or x["ratio"]<old["ratio"]:
                return True
    return False
