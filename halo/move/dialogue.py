# Copyright (c) 2026 Lida
"""MP13。全員の元の姿勢をそろえてから、聞き手ごとに視線と返事を解く。"""
from copy import copy
from itertools import groupby
import numpy as np
from .. import film,grasp
from ..core.geom import Tree
from ..film.dims import strength
from ..film.face import look_keys,turn_head
from ..film.view import angles
from .tools import ss5,mv

DEFAULT={"反応秒":.12,"返答秒":.18,"うなずき度":7.,"首の割合":.72,"注目点":"目"}


def schedule(spec,movie):
    if not isinstance(spec,dict) or set(spec)!={"人物","発話"}:
        raise ValueError("人物と発話を指定してください")
    people,cues=spec["人物"],spec["発話"]
    if not isinstance(people,dict) or len(people)<2 or not isinstance(cues,list) or not cues:
        raise ValueError("人物2人以上と発話が必要です")
    profiles={}
    fps=movie["fps"]
    cuts=film.shot_frames(movie["shots"],fps)
    frames=sum(n for _,n in cuts)
    for name,params in people.items():
        if not isinstance(name,str) or not name.strip() or not isinstance(params,dict) or set(params)-DEFAULT.keys():
            raise ValueError("人物IDか応答設定が不正です")
        v=profiles[name]=DEFAULT|params
        for k,hi in zip(("反応秒","返答秒","うなずき度","首の割合"),(10,10,18,1)):
            grasp._number(v[k],0,hi,k)
        if v["注目点"] not in ("目","胸"):
            raise ValueError("注目点は目・胸のどちらかです")
    events=[]
    for i,item in enumerate(cues):
        if not isinstance(item,dict) or set(item)-{"話者","宛先","開始秒","終了秒","優先度"}:
            raise ValueError(f"発話{i} の項目が不正です")
        src,dst=item.get("話者"),item.get("宛先")
        if not all(isinstance(k,str) and k in people for k in (src,dst)) or src==dst:
            raise ValueError(f"発話{i} の話者と宛先を確認してください")
        t,u=item.get("開始秒"),item.get("終了秒")
        priority=item.get("優先度",0)
        for k,x in (("開始秒",t),("終了秒",u)):
            grasp._number(x,0,frames/fps,k)
        grasp._number(priority,0,100,"優先度")
        a,b=round(t*fps),round(u*fps)
        end=next((s+n for s,n in cuts if s<=a<b<=s+n),None)
        if end is None:
            raise ValueError(f"発話{i} は同じカットに1コマ以上必要です")
        v=profiles[dst]
        see=round((t+v["反応秒"])*fps)
        reply=round((u+v["返答秒"])*fps)
        span=max(4,round(.36*fps))
        stop=reply+span+max(3,round(.18*fps))
        if see>=b or stop>end:
            raise ValueError(f"発話{i} の反応か返答が区間を超えます。発話またはカットの長さを調整してください")
        events.append(dict(id=i,speaker=src,listener=dst,start=a,end=b,look=see,reply=reply,
                           nod_frames=span,stop=stop,priority=priority))
    # 発話の開始で割り込む。新しい相手への反応待ちに前の返答を続けない。
    for name in people:
        prior=None
        for e in sorted((q for q in events if q["listener"]==name),
                        key=lambda q:(q["start"],-q["priority"],q["id"])):
            if prior and prior["stop"]>e["start"]:
                if prior["priority"]>e["priority"] or prior["start"]==e["start"]:
                    e.update(stop=e["start"],ignored_by=prior["id"])
                    continue
                prior.update(stop=e["start"],interrupted_by=e["id"])
            prior=e
    return profiles,events


def points(stage,p):
    r=stage.rig
    def point(name,offset):
        i=r.i[name]
        pos=p.P[i]+mv(p.D[i],offset-r.H[i])
        return mv(p.root[:,:3,:3],pos)+p.root[:,:3,3]
    return {"目":point("Head",stage.marks.eyes),"胸":point("UpperChest",r.H[r.i["UpperChest"]]),
            "頭":point("Head",stage.base.landmarks["head_center"])}


def sphere(o,d,center,radius):
    """視線の線分と、第三者の頭・胴を表す球の交差。"""
    t=((center-o)*d).sum(1)/np.maximum((d*d).sum(1),1e-12)
    return (t>0)&(t<1)&(np.linalg.norm(center-o-t[:,None]*d,axis=1)<radius)


def scenery(stage):
    # 動く物は初期位置で遮らない。対象外をレポートに残す。
    if not stage.world:
        return None,[]
    moving=set(stage.world.update(0.))
    vertices,faces=[],[]
    n=0
    for p in stage.world.parts:
        if p.name in moving or not len(p.T): continue
        solid=np.array([m.visible and m.alpha>=.5 for m in p.mats],bool)[p.mat]
        if not solid.any(): continue
        vertices.append(p.V)
        faces.append(p.T[solid]+n)
        n+=len(p.V)
    return (Tree(np.vstack(vertices),np.vstack(faces)) if faces else None),sorted(moving)


def visibility(stage,who,other,point,paths,tree):
    o=paths[who]["目"]
    d=paths[other][point]-o
    dist=np.linalg.norm(d,axis=1)
    reasons=np.full(len(d),"",object)
    if tree is not None:
        depth,_=tree.ray(o,d/np.maximum(dist[:,None],1e-8))
        reasons[depth<dist-.005]="背景"
    for k,path in paths.items():
        if k in (who,other): continue
        hit=sphere(o,d,path["頭"],.104*stage.scale)|sphere(o,d,path["胸"],.155*stage.scale)
        reasons[hit]=k
    reasons[dist<.12*stage.scale]="近すぎる"
    return reasons


def direct(stage,p,who,profile,events,paths,tree):
    f=p.F
    t=np.arange(f)
    blend=np.zeros(f)
    y,z,nod=np.zeros((3,f))
    target=np.full(f,-1,int)
    for e in events:
        if e["listener"]!=who: continue
        source=e["speaker"]
        dest=paths[source][profile["注目点"]]
        yaw,pitch=angles(stage.rig,p.D,p.P,p.root,dest,stage.marks.eyes)
        why=visibility(stage,who,source,profile["注目点"],paths,tree)
        away=(abs(yaw)>85)|(abs(pitch)>70)
        why[(why=="") & away]="範囲外"
        active=(t>=e["look"])&(t<e["stop"])
        e["blocked"]=[dict(frame=int(i),by=why[i]) for i in np.flatnonzero(active&(why!=""))]
        # 可視区間の両端で元の演技に戻す。遮蔽中は相手を追わない。
        e["runs"]=[]
        for _,group in groupby(enumerate(np.flatnonzero(active&(why==""))),lambda pair:pair[1]-pair[0]):
            ids=[int(i) for _,i in group]
            a,b=ids[0],ids[-1]
            if b-a<4: continue
            ramp=min(max(3,round(.20*p.fps)),(b-a)//2)
            w=ss5(a,a+ramp,t)-ss5(b-ramp,b,t)
            e["runs"].append([a,b])
            blend+=w
            target[w>0]=e["id"]
            y+=w*np.clip(yaw*profile["首の割合"],-40,40)
            z+=w*np.clip(pitch*profile["首の割合"],-24,24)
        start=e["reply"]
        end=start+e["nod_frames"]
        e["answered"]=bool(profile["うなずき度"] and any(a<=start and end<=b for a,b in e["runs"]))
        if e["answered"]:
            x=np.clip((t-start)/e["nod_frames"],0.,1.)
            nod-=profile["うなずき度"]*np.sin(np.pi*x)**2
            e["peak"]=int(np.argmin(nod[start:end+1]))+start
    out=copy(p)
    out.D,out.P=turn_head(stage.rig,p.D,p.P,y,z+nod)
    rest=blend==0
    out.D[:,rest]=p.D[:,rest]
    out.P[:,rest]=p.P[:,rest]
    report=dict(yaw=y.round(4).tolist(),pitch=(z+nod).round(4).tolist(),nod=nod.round(4).tolist(),
                target=target.tolist(),blend=blend.tolist())
    return out,report


def solve(stage,plans,spec):
    movie=stage.spec["movie"]
    profiles,events=schedule(spec,movie)
    if plans.keys()!=profiles.keys():
        raise ValueError("人物IDが一致しません")
    paths={k:points(stage,p) for k,p in plans.items()}
    tree,excluded=scenery(stage)
    result,rows={},{}
    for k,p in plans.items():
        result[k],rows[k]=direct(stage,p,k,profiles[k],events,paths,tree)
    # 全員の首を確定させた後で、変わった目の位置へ照準を更新。入力順に依存させない。
    final={k:points(stage,p) for k,p in result.items()}
    lim=strength(stage.marks)
    for k,p in result.items():
        row=rows[k]
        weight=np.asarray(row["blend"])
        active=weight>0
        dest=np.zeros((p.F,3))
        for e in events:
            if e["listener"]==k:
                use=np.array(row["target"])==e["id"]
                dest[use]=final[e["speaker"]][profiles[k]["注目点"]][use]
        y,z=angles(stage.rig,p.D,p.P,p.root,dest,stage.marks.eyes)
        row["limited"]=np.flatnonzero(active&((abs(y)>lim.eye_yaw)|(abs(z)>lim.eye_pitch))).tolist()
        row["eyes_m"]=final[k]["目"].round(6).tolist()
        row["goal_m"]=[v if ok else None for v,ok in zip(dest.round(6).tolist(),active)]
        p.w=p.w.copy()
        keys=look_keys(np.clip(y,-lim.eye_yaw,lim.eye_yaw),np.clip(z,-lim.eye_pitch,lim.eye_pitch),stage.marks)
        for n,v in keys.items():
            p.w[n]=p.w.get(n,0.)*(1-weight)+np.clip(v,0,1)*weight
    return result,dict(fps=movie["fps"],profiles=profiles,events=events,actors=rows,excluded_moving=excluded)
