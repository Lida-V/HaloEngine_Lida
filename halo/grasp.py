# Copyright (c) 2026 Lida
"""MP04 片手で道具を運ぶ。python -m halo.grasp --help"""
import argparse
from copy import deepcopy
import json
import math
from pathlib import Path

import numpy as np

from . import film, scene_glb
from .cli import load, person
from .core.coords import world_to_skel, skel_to_world
from .move.sword import hand, reach
from .move.tools import X, Y, Z, deg, frame, slerp, mv, unit, log, exp, between
from .drawn import Stage
from .world import tracks

EVENTS = ("見る", "手を伸ばす", "触れる", "握る", "持ち上げる", "運び終える", "置く", "離す", "手を戻す")


def template(pattern="移す", side="右", target="cup:0"):
    return {"動作": pattern, "道具": target, "手": side, "質量kg": .3,
            "握り中心m": [0., 0., .055], "握り半径m": .03, "持ち上げm": .115,
            "置き先m": None if pattern=="戻す" else [(-.12 if side=="右" else .12), -.345, 1.055],
            "時刻秒": dict(zip(EVENTS, [.12,.4,1.,1.28,1.84,2.32,2.88,3.16,3.8]))}


def _number(x, lo, hi, key):
    if type(x) not in (int,float) or not math.isfinite(x) or not lo<=x<=hi:
        raise ValueError(f"{key} は {lo}〜{hi} の数値で指定してください")


def validate(q, movie):
    if not isinstance(q,dict) or set(q)-{"指"}!=set(template()):
        raise ValueError("指示の項目を template の形式に合わせてください")
    if q.get("指","従来") not in ("従来","自然"):
        raise ValueError("指は 従来・自然 から指定してください")
    if q["動作"] not in ("移す","戻す") or q["手"] not in ("左","右"):
        raise ValueError("動作は移す・戻す、手は左・右から指定してください")
    if not isinstance(q["道具"],str) or not q["道具"].partition(":")[2].isdecimal():
        raise ValueError("道具は cup:0 のように配置IDと複製番号を指定してください")
    for key,low,high in [("質量kg",.01,3.),("握り半径m",.008,.06),("持ち上げm",.01,.6)]:
        _number(q[key],low,high,key)
    for key in ("握り中心m","置き先m"):
        v=q[key]
        if key=="置き先m" and q["動作"]=="戻す":
            if v is not None: raise ValueError("戻す場合は置き先mをnullにしてください")
            continue
        if not isinstance(v,list) or len(v)!=3: raise ValueError(f"{key} は3座標が必要です")
        for x in v: _number(x,-600,600,key)
    if not movie: raise ValueError("movie.shots が必要です")
    times=q["時刻秒"]
    if not isinstance(times,dict) or set(times)!=set(EVENTS):
        raise ValueError("時刻秒に全9段階を指定してください")
    fps=movie["fps"]
    ids=[]
    for name in EVENTS:
        _number(times[name],0,86400,name)
        i=round(times[name]*fps)
        if ids and i<=ids[-1]: raise ValueError(f"{name} の時刻は前段階より1コマ以上後にしてください")
        ids.append(i)
    if not any(a<=ids[0] and ids[-1]<a+n for a,n in film.shot_frames(movie["shots"],fps)):
        raise ValueError("一連の動作は1カット内に収めてください")
    return ids


def _ease(t, start, end):
    x=np.clip((t-start)/(end-start),0.,1.)
    return x*x*(3-2*x)


def _trajectory(q, obj, ids, t):
    start=tracks.rest(obj)[:3]
    end=start if q["動作"]=="戻す" else np.array(q["置き先m"])
    _,_,_,lock,up,across,down,_,_=ids
    # 同じ演技時刻でも重いほど立ち上がりを遅らせる。物理シミュレーションには使わない。
    weight=q["質量kg"]/(1+q["質量kg"])
    lift=_ease(t,lock,up)**(1+weight)
    move=_ease(t,up,across)
    lower=_ease(t,across,down)
    peak=max(start[2],end[2])+q["持ち上げm"]
    pos=start+move[:,None]*(end-start)
    pos[:,2]=start[2]+lift*(peak-start[2])-lower*(peak-end[2])
    return pos


def _fingers(rig, side, shape, offset, radius, length, close):
    """指の節ごとに円筒の外接方向を求め、親指だけ反対側へ回す。手の座標で解く。"""
    thumb_axis=shape["th"]
    sign=1 if side=="R" else -1
    wrist=rig.H[rig.i[f"Hand.{side}"]]
    result={}
    for digit in ("Index","Middle","Ring","Little","Thumb"):
        thumb=digit=="Thumb"
        direction=-sign if thumb else sign
        bones=[f"{digit}{j}.{side}" for j in range(1,4)]
        for name in bones:
            if name not in rig.i: raise ValueError(f"必要な指の骨がありません {name}")
        point=rig.H[rig.i[bones[0]]]-wrist
        for j,name in enumerate(bones):
            i=rig.i[name]
            v=(rig.H[rig.i[bones[j+1]]] if j<2 else rig.T[i])-rig.H[i]
            size=np.linalg.norm(v)
            if size<1e-6: raise ValueError(f"{name} の長さを確認してください")
            r=point-offset
            r-=thumb_axis*(r@thumb_axis)
            distance=np.linalg.norm(r)
            radial=unit(r)
            tangent=direction*np.cross(thumb_axis,radial)
            # 節の両端だけでなく、途中も円筒の内側に入らないよう接線で制限する。
            pad=length*(.112 if thumb else .093)
            bound=np.arccos(np.clip((radius+pad)/distance,0.,1.))
            angle=np.arcsin(np.clip((distance**2+size**2-(radius+1.35*pad)**2)/(2*distance*size),-.6,1.))
            theta=min(bound,angle)
            curl=tangent*np.cos(theta)-radial*np.sin(theta)
            # 開いた親指をコップの手前に逃がす。
            opened=unit(v)
            if thumb:
                opened=unit(-shape["f"]+.65*thumb_axis) if j==0 else unit(-shape["f"]*.48-sign*np.cross(shape["f"],thumb_axis))
            result[name]=slerp(between(v,opened),between(v,curl),close)
            point=point+size*curl
    return result


def solve(s, p, q, obj):
    """保存済み姿勢から別案を作り、成功後だけ場面に適用する。"""
    ids=validate(q,dict(fps=p.fps,shots=p.shots))
    look,begin,contact,lock,up,across,down,release,finish=ids
    t=np.arange(p.F)
    pos=_trajectory(q,obj,ids,t)
    grip=deg(Z,obj["turn"])@np.asarray(q["握り中心m"])*obj["scale"]
    goal=world_to_skel(pos+grip-p.root[:,:3,3],s.scale)
    rig=s.rig
    side="R" if q["手"]=="右" else "L"
    sign=1 if side=="R" else -1
    def bone(name): return f"{name}.{side}"
    def idx(name): return rig.i[bone(name)]
    shape=hand(rig,side)
    # 手の平の親指側を上、指先を人物の正面へ向ける。
    rest=frame(shape["f"],shape["th"])
    palm=-sign*rest[:,2]
    radius=q["握り半径m"]*obj["scale"]/s.scale
    length=np.linalg.norm(rig.H[idx("Middle1")]-rig.H[idx("Hand")])
    offset=shape["f"]*(.87*length)+palm*(radius+.245*length)
    forward=p.D[rig.i["UpperChest"],:,:,0].copy()
    forward[:,2]=0
    desired=frame(unit(forward),np.broadcast_to(Z,forward.shape))@rest.T
    ready=begin+max(1,round(.56*(contact-begin)))
    withdraw=finish-max(1,round(.56*(finish-release)))
    approach=_ease(t,begin,ready)-_ease(t,withdraw,finish)
    close=_ease(t,contact,lock)-_ease(t,down,release)
    follow=_ease(t,look,begin)-_ease(t,release,finish)
    wrist=goal-mv(desired,offset)
    shoulder=p.P[idx("UpperArm")]
    pole=unit(-Z-sign*.68*Y)
    pole=mv(p.D[rig.i["UpperChest"]],pole)
    # 天板の手前で手を上げ、物を離してから手前に抜く。
    span=slice(contact,release+1)
    active=slice(ready,withdraw+1)
    clearance=np.zeros(p.F)
    if ready<contact: clearance+=1-_ease(t,ready,contact)
    if withdraw>release: clearance+=_ease(t,release,withdraw)
    wrist-=clearance[:,None]*(.15*forward-.055*Z+sign*.075*Y)/s.scale
    delta=wrist[span]-shoulder[span]
    if np.any(np.linalg.norm(delta,axis=1)<.06):
        raise ValueError("握り中心が肩に近すぎます")
    upper,fore,_,_=reach(rig,side,shoulder[active],wrist[active],pole[active])
    def extend(seq): return seq[np.clip(t-ready,0,len(seq)-1)]
    goals={bone("UpperArm"):extend(upper),bone("Forearm"):extend(fore),bone("Hand"):extend(desired[active])}
    # 親の回転が変わった時も、指定していない子の相対姿勢を維持する。
    G={}
    head=rig.i["Head"]
    aim=between(p.D[head,:,:,0],goal-p.P[head])
    v=log(aim)
    limit=np.minimum(1.,np.radians(32)/np.maximum(np.linalg.norm(v,axis=1),1e-9))
    G["Head"]=exp(v*(limit*follow)[:,None])@p.D[head]
    for name,target in goals.items():
        G[name]=slerp(p.D[rig.i[name]],target,approach)
    bends=_fingers(rig,side,shape,offset,radius,length,close)
    for i,name in enumerate(rig.names):
        if name in G: continue
        parent=rig.p[i]
        if parent<0 or rig.names[parent] not in G: continue
        local=p.D[parent].transpose(0,2,1)@p.D[i]
        if name in bends:
            target=bends[name]
            if rig.names[parent] in bends:
                target=bends[rig.names[parent]].transpose(0,2,1)@target
            local=slerp(local,target,approach)
        G[name]=G[rig.names[parent]]@local
    D=p.D.copy()
    P=p.P.copy()
    for i,name in enumerate(rig.names):
        if name in G:
            D[i]=G[name]
            parent=rig.p[i]
            P[i]=P[parent]+mv(D[parent],rig.H[i]-rig.H[parent])
    for h in (bone("ElbowBend"),):
        if h in rig.i:
            D[rig.i[h]]=slerp(D[idx("UpperArm")],D[idx("Forearm")],.5)
    untouched=follow==0
    D[:,untouched]=p.D[:,untouched]
    P[:,untouched]=p.P[:,untouched]
    actual=P[idx("Hand")]+mv(D[idx("Hand")],offset)
    gap=np.linalg.norm(actual-goal,axis=1)*s.scale*1000
    axis=mv(D[idx("Hand")],shape["th"])
    tilt=np.rad2deg(np.arccos(np.clip(axis[:,2],-1,1)))
    worst=contact+int(np.argmax(gap[span]))
    if not np.isfinite(gap[span]).all() or gap[worst]>.5 or tilt[span].max()>.5:
        raise ValueError(f"{worst}コマ目の握りが届きません（差 {gap[worst]:.2f}mm）。道具を近づけるか、高さを調整してください")
    if not np.isfinite(D).all() or not np.isfinite(P).all():
        raise ValueError("姿勢が計算できません")
    # 指の骨の線分と把持円筒との最短距離。皮膚や布の厚みは含めない。
    margin={}
    for name in bends:
        i=rig.i[name]
        a=(P[i,span]-goal[span])[:,:2]
        v=mv(D[i,span],rig.T[i]-rig.H[i])[:,:2]
        u=np.clip(-(v*a).sum(1)/np.maximum((v*v).sum(1),1e-14),0,1)
        margin[name]=float((np.linalg.norm(a+v*u[:,None],axis=1).min()-radius)*s.scale*1000)
    obj["frames"]=np.column_stack([t/p.fps,pos,np.full(p.F,obj["turn"]),np.full(p.F,obj["scale"])])
    p.D,p.P=D,P
    path=skel_to_world(actual,s.scale)+p.root[:,:3,3]
    report=dict(events=dict(zip(EVENTS,ids)),side=side,object=obj["key"],fps=p.fps,
                max_gap_mm=float(gap[span].max()),max_tilt_deg=float(tilt[span].max()),
                attached_frames=down-lock+1,hand_offset=offset.tolist(),finger_clearance_mm=margin,
                warnings=[f"{k} が把持円筒に {-m:.2f}mm 入ります" for k,m in margin.items() if m<-.1],
                frames=[dict(frame=int(i),object_m=pos[i].tolist(),hand_m=path[i].tolist(),
                             close=float(close[i]),attached=bool(lock<=i<=down)) for i in t])
    p.report["grasp"]=report
    return report


class GraspStage(Stage):
    def __init__(self, config, folder, instruction, *, plan_only=True, cast=()):
        config=deepcopy(config)
        validate(instruction,config.get("movie"))
        name,slot=instruction["道具"].split(":")
        item=next((it for it in config["world"]["items"] if it.get("id")==name),None)
        if not item or item["type"]!="asset" or int(slot)>=item.get("count",1):
            raise ValueError("指定の道具が見つかりません。assetのidと複製番号を確認してください")
        pose=item.setdefault("layout",{}).setdefault(slot,{})
        if pose.get("keys"): raise ValueError("既存の配置キーがあるため上書きできません")
        pose["keys"]=[dict(t=0,lift=pose.get("lift",0))]
        super().__init__(person(config),folder,plan_only=plan_only,cast=cast)
        self.instruction=deepcopy(instruction)
        self.tool=next((o for o in self.world.tracked if o["key"]==instruction["道具"]),None)
        if not self.tool or not self.tool["spans"]: raise ValueError("道具の配置と形状を確認してください")

    def plan(self,shots,fps,size):
        p=super().plan(shots,fps,size)
        solve(self,p,self.instruction,self.tool)
        return p


def write_form(config, path):
    """作品中の静止した道具だけを選べる、通信不要の指示書エディタ。"""
    movie=config.get("movie")
    if not movie: raise ValueError("movie.shots が必要です")
    objects=[]
    for item in config["world"].get("items",[]):
        if item["type"]!="asset" or not item.get("id"): continue
        for i in range(item.get("count",1)):
            if not item.get("layout",{}).get(str(i),{}).get("keys"):
                objects.append(f"{item['id']}:{i}")
    if not objects: raise ValueError("idがあり配置キーのないassetを追加してください")
    data=dict(objects=objects,base=template(target=objects[0]),fps=movie["fps"],
              cuts=film.shot_frames(movie["shots"],movie["fps"]))
    page=Path(__file__).with_name("grasp_form.html").read_text("utf8")
    payload=json.dumps(data,ensure_ascii=False,allow_nan=False).replace("<",r"\u003c")
    with Path(path).open("x",encoding="utf8") as f:
        f.write(page.replace("__MP04__",payload))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    commands=parser.add_subparsers(dest="command",required=True)
    create=commands.add_parser("template",help="編集用の指示書を作る")
    create.add_argument("file",type=Path)
    create.add_argument("--pattern",choices=["移す","戻す"],default="移す")
    create.add_argument("--hand",choices=["左","右"],default="右")
    create.add_argument("--object",default="cup:0")
    form=commands.add_parser("form",help="作品用の動作指示フォームを生成")
    form.add_argument("project")
    form.add_argument("output",type=Path)
    run=commands.add_parser("run",help="指示を適用して検査結果、場面GLB、動画を出力")
    run.add_argument("project")
    run.add_argument("file",type=Path)
    run.add_argument("out",type=Path)
    run.add_argument("--glb",action="store_true")
    run.add_argument("--video",action="store_true")
    a=parser.parse_args()
    if a.command=="template":
        with a.file.open("x",encoding="utf8") as f:
            json.dump(template(a.pattern,a.hand,a.object),f,ensure_ascii=False,indent=2)
        return
    folder,c=load(a.project)
    if a.command=="form":
        write_form(person(c),a.output)
        return
    if a.file.resolve()==(a.out/"grasp.json").resolve():
        raise ValueError("指示書の上書きを避けるため別の出力フォルダを指定してください")
    q=json.loads(a.file.read_text("utf-8-sig"))
    s=GraspStage(c,folder,q,plan_only=not a.video)
    m=c["movie"]
    p=s.plan(m["shots"],m["fps"],m["size"])
    a.out.mkdir(parents=True,exist_ok=True)
    r=p.report["grasp"]
    (a.out/"grasp.json").write_text(json.dumps(r,ensure_ascii=False,allow_nan=False,indent=1),"utf8")
    if a.glb: scene_glb.write(a.out/"grasp.glb",s,motion=True)
    if a.video: s.movie(a.out/"grasp.mp4")
    print(json.dumps({k:v for k,v in r.items() if k!="frames"},ensure_ascii=False))


if __name__=="__main__":
    try: main()
    except (ValueError,OSError) as e: raise SystemExit(str(e))
