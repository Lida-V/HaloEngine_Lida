# Copyright (c) 2026 Lida
"""MP05。片手のコップ運びに予備動作・タメ・ツメ・静止・残心を付けて比較する。"""
import argparse
from copy import copy,deepcopy
import json
from pathlib import Path
import numpy as np
from . import grasp,scene_glb
from .cli import load
from .move import audit,cup_contact as cup
from .move.tools import deg,ss5,mv,X,Y,Z,G9
from .drawn import Stage

# 時間は元の各区間に対する割合。静止は決めの後に追加で止めるコマ数。
PRESETS={
    "自然":dict(予備動作=.55,タメ=0.,ツメ=1.,静止=0,残心=.4,振り角度=5.,肘の張り=0.,高さ倍率=1.),
    "慎重":dict(予備動作=1.,タメ=.08,ツメ=1.23,静止=2,残心=.72,振り角度=3.,肘の張り=-.42,高さ倍率=.74),
    "大胆":dict(予備動作=.86,タメ=.23,ツメ=.54,静止=5,残心=.9,振り角度=18.,肘の張り=1.75,高さ倍率=1.40)
}


def timing(q,movie,style,settings=None):
    ids=grasp.validate(q,movie)
    look,start,touch,lock,up,across,down,free,end=ids
    if style not in PRESETS:
        raise ValueError("演技は自然・慎重・大胆から選択")
    opts=PRESETS[style].copy()
    if settings is not None:
        if not isinstance(settings,dict) or set(settings)-opts.keys():
            raise ValueError("演技の設定項目が不正です")
        opts.update(settings)
    for key,lo,hi in [("予備動作",0,1),("タメ",0,.9),("ツメ",.1,3),("静止",0,999),
                      ("残心",0,1),("振り角度",0,30),("肘の張り",-.7,3),("高さ倍率",.2,2)]:
        grasp._number(opts[key],lo,hi,key)
    if type(opts["静止"]) is not int:
        raise ValueError("静止は整数コマで指定")
    begin=lock+round((up-lock)*opts["タメ"])
    key=begin+round((up-lock)*opts["ツメ"])
    resume=key+opts["静止"]
    # 決めが遅い案では、横移動だけが急にならないように降ろす時間と分け合う。
    if resume>up and across-resume<down-across:
        across=(down+resume)//2
    if min(key-begin,across-resume,touch-start,end-free)<3:
        raise ValueError("演技区間が重なります。ツメ、静止、または動作の時刻を調整してください")
    ranges=dict(予備動作=[start-round((start-look)*opts["予備動作"]),start],
                タメ=[lock,begin],ツメ=[begin,key],静止=[key,resume],
                残心=[end-round((end-free)*opts["残心"]),end])
    spec=deepcopy(q)
    spec["持ち上げm"]*=opts["高さ倍率"]
    spec["時刻秒"]["持ち上げる"]=key/movie["fps"]
    spec["時刻秒"]["運び終える"]=across/movie["fps"]
    grasp.validate(spec,movie)
    return spec,opts,ranges


def windup(stage,src,side,opts,ranges):
    """肩を支点にした予備動作と戻し。元の姿勢・反対の手・足を保持。"""
    r=stage.rig
    t=np.arange(src.F)
    a,b=ranges["予備動作"]
    c,d=ranges["残心"]
    w=np.zeros(len(t))
    if b>a:
        w+=ss5(a,b,t)-ss5(b,b+max(1,b-a),t)
    if d>c:
        w+=.55*np.sin(np.pi*np.clip((t-c)/(d-c),0,1))**2
    v=w*opts["振り角度"]
    chest=src.D[r.i["UpperChest"]]
    rot=chest@deg(X,v*(1 if side=="L" else -1))@deg(Y,v*.55)@chest.swapaxes(1,2)
    out=copy(src)
    out.D,out.P=src.D.copy(),src.P.copy()
    root=r.i["UpperArm."+side]
    pivot=src.P[root]
    arm={root}
    active=w>1e-10
    for i,parent in enumerate(r.p):
        if parent in arm:
            arm.add(i)
        if i in arm:
            out.D[i,active]=rot[active]@src.D[i,active]
            out.P[i,active]=(pivot+mv(rot,src.P[i]-pivot))[active]
    return out


class Performance(grasp.GraspStage):
    """比較する全案を同じ原姿勢から作る。出力時は解析した案を再利用。"""
    def __init__(self,config,folder,q,*,plan_only=True,cast=()):
        super().__init__(config,folder,q,plan_only=plan_only,cast=cast)
        m=self.spec["movie"]
        self.source=Stage.plan(self,m["shots"],m["fps"],m["size"])
        self.current=None
        side="R" if q["手"]=="右" else "L"
        self.hand=cup.Hand(self.base,self.scale,side)
        scale=self.tool["scale"]
        self.solution=cup.fit(self.hand,q["握り半径m"]*scale,2*q["握り中心m"][2]*scale,q.get("指")=="自然")

    def plan(self,shots,fps,size):
        if self.current is None:
            raise ValueError("先に perform で演技を選択してください")
        return self.current

    def retake(self,style,settings=None,*,focus=None,accent=()):
        """MP06。演技と道具を組にして再計算。失敗時には前案を維持。"""
        from .motion_studio import aftercare
        from .move import retake
        prev=self.current
        track=self.tool["frames"]
        keys={k:v.keys.copy() for k,v in self.base.parts.items()}
        try:
            p=self.perform(style,settings)
            self.current=aftercare.after(self,self.source,retake.run(self,p,focus,accent))     # 骨が動いたので、足跡・布の重みと補正・雨も合わせる
            return self.current
        except Exception:
            self.current=prev
            self.tool["frames"]=track
            for name,values in keys.items():
                self.base.parts[name].keys=values
            raise

    def perform(self,style,settings=None):
        spec,opts,ranges=timing(self.instruction,self.spec["movie"],style,settings)
        src=windup(self,self.source,self.hand.side,opts,ranges)
        p=copy(src)
        p.report=deepcopy(src.report)
        tool=copy(self.tool)
        g=grasp.solve(self,p,spec,tool)
        # 道具の時刻を先に決め、次に指と腕を解く。置く時刻と終点を動かさない。
        ids=[g["events"][k] for k in grasp.EVENTS]
        lock,up,across=ids[3:6]
        begin,key=ranges["ツメ"]
        resume=ranges["静止"][1]
        t=np.arange(p.F,dtype=float)
        t[lock:key]=np.interp(t[lock:key],[begin,key],[lock,up])
        t[key:across]=np.interp(t[key:across],[resume,across],[up,across])
        path=grasp._trajectory(spec,tool,ids,t)
        tool["frames"][:,1:4]=path
        for row,point in zip(g["frames"],path):
            row["object_m"]=point.tolist()
        trial=copy(self)
        trial.tool=tool
        cup.refine(trial,p,src,spec,self.hand,self.solution,opts["肘の張り"])
        contact=cup.measure(trial,p,self.hand,spec)
        errors=[]
        for shot_start,count in grasp.film.shot_frames(p.shots,p.fps):
            sl=slice(shot_start,shot_start+count)
            errors.extend(audit.bones(self.rig,p.D[:,sl],p.P[:,sl],shot_start,self.scale))
        # 平行移動する道具だけの合力。静止時の基準は質量×重力加速度。
        accel=np.diff(path,n=2,axis=0)*p.fps**2
        force=spec["質量kg"]*(accel[lock-1:ids[6]]+G9*Z)
        report=dict(style=style,settings=opts,intervals=ranges,key_frame=key,key_s=key/p.fps,
                    peak_lift_speed_m_s=float(np.diff(path[lock:key+1,2]).max()*p.fps),
                    peak_load_N=float(np.linalg.norm(force,axis=1).max()),
                    contact=contact,bone_events=errors,grasp=g,
                    ok=contact["ok"] and not errors and g["max_tilt_deg"]<=.5)
        p.report["performance"]=report
        self.tool["frames"]=tool["frames"]
        self.current=p
        return p


def write(path,data):
    path.write_text(json.dumps(data,indent=1,ensure_ascii=False,allow_nan=False),"utf8")


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("project")
    parser.add_argument("instruction",type=Path,help="halo.grasp の指示書")
    parser.add_argument("out",type=Path)
    parser.add_argument("--style",choices=["全案",*PRESETS],default="全案")
    parser.add_argument("--settings",type=Path,help="変更する演技設定のJSON")
    parser.add_argument("--glb",action="store_true")
    parser.add_argument("--video",action="store_true",help="同じ時刻で横に並べた無音の比較動画")
    args=parser.parse_args()
    folder,c=load(args.project)
    q=json.loads(args.instruction.read_text("utf-8-sig"))
    settings=json.loads(args.settings.read_text("utf-8-sig")) if args.settings else None
    styles=list(PRESETS) if args.style=="全案" else [args.style]
    for style in styles:
        timing(q,c["movie"],style,settings)
    s=Performance(c,folder,q,plan_only=not args.video)
    plans=[]
    args.out.mkdir(parents=True,exist_ok=True)
    results=[]
    panels=[]
    for style in styles:
        p=s.perform(style,settings)
        r=p.report["performance"]
        write(args.out/(style+".json"),r)
        if args.glb and r["ok"]:
            scene_glb.write(args.out/(style+".glb"),s,motion=True)
        results.append({k:v for k,v in r.items() if k not in ("grasp","bone_events","contact")})
        panels.append(picture(s,r["key_frame"]))
        plans.append((p,s.tool["frames"]))
    compare(args.out,results,panels)
    if args.video:
        try:
            movie(s,plans,args.out/"comparison.mp4")
        finally:
            s.R.clear()
    if not all(v["ok"] for v in results):
        raise SystemExit("握り、傾き、骨の検査で要確認の案はGLB出力を保留しました")



def picture(stage,f):
    """同一縮尺の正面・作業手側の側面。人物と道具のみを平行投影。"""
    from .core.geom import Tree
    p=stage.current
    driven={k:np.broadcast_to(np.ravel(v),(p.F,)) for k,v in stage.base.drive(p.D).items()}
    M,w=audit.frame_data(stage,p,{},f,driven)
    vertices=[]
    faces=[]
    offset=0
    for part in stage.base.parts.values():
        sf=audit.Surface(part,stage.rig,stage.scale)
        points=sf.vertices(M,w)
        vertices.append(points)
        faces.append(sf.tri+offset)
        offset+=len(points)
    count=sum(map(len,faces))
    delta=stage.tool["frames"][f,1:4]-grasp.tracks.rest(stage.tool)[:3]
    for name,a,b in stage.tool["spans"]:
        part=stage.world.track_parts[name]
        visible=np.array([m.visible for m in part.mats])[part.mat]
        tri=part.T[visible & (part.T>=a).all(1) & (part.T<b).all(1)]
        vertices.append(part.V[a:b]+delta)
        faces.append(tri-a+offset)
        offset+=b-a
    tree=Tree(np.vstack(vertices),np.vstack(faces))
    y,x=np.mgrid[:394,:360]
    def project(forward,right):
        center=p.root[f,:3,3]
        origin=center+((x-180)/204)[...,None]*right+((378-y)/204)[...,None]*Z-3*forward
        _,idx=tree.ray(origin,forward)
        return ((idx>=0).astype(np.uint8)+(idx>=count))
    sign=1 if stage.hand.side=="R" else -1
    return np.vstack([project(Y,X),project(sign*X,-sign*Y)])


def compare(out,results,panels):
    from PIL import Image,ImageDraw
    from .film.video import font
    board=Image.new("RGB",(360*len(results),890),"#142335")
    pen=ImageDraw.Draw(board)
    for i,(r,mask) in enumerate(zip(results,panels)):
        x=360*i
        pixels=np.array([[24,42,60],[224,237,243],[248,171,88]],np.uint8)[mask]
        board.paste(Image.fromarray(pixels),(x,65))
        pen.text((x+18,15),r["style"],font=font(23),fill="#7ee6cd")
        pen.text((x+134,18),f'F{r["key_frame"]:03}    {r["key_s"]:.3f} s',font=font(18),fill="white")
        for j,label in enumerate(("正面","側面")):
            pen.text((x+16,78+j*394),label,font=font(15),fill="#a2bcd4")
        overlap=np.count_nonzero((mask>0)&(panels[0]>0))
        total=np.count_nonzero((mask>0)|(panels[0]>0))
        if not total:
            raise ValueError("比較範囲内に人物がありません")
        r["silhouette_iou_vs_first"]=overlap/total
        pen.text((x+15,860),f'上昇 {r["peak_lift_speed_m_s"]:.2f} m/s    静止 {r["settings"]["静止"]} コマ',
                 font=font(16),fill="white")
        pen.line((x,64,x,851),fill="#38536b")
    board.save(out/"comparison.png")
    write(out/"comparison.json",results)


def movie(s,plans,path):
    from PIL import Image,ImageDraw
    from .film import video
    width=512
    face=video.font(22)
    small=video.font(17)
    def frames():
        for f in range(s.source.F):
            im=Image.new("RGB",(width*len(plans),width+60),"#142335")
            pen=ImageDraw.Draw(im)
            for i,(p,track) in enumerate(plans):
                s.tool["frames"]=track
                x=i*width
                r=p.report["performance"]
                im.paste(Image.fromarray(s.draw(p,f,(width,width))),(x,60))
                pen.text((x+18,12),r["style"],font=face,fill="#7ee6cd")
                label=next((k for k,(a,b) in r["intervals"].items() if a<=f<b),"")
                if f==r["key_frame"]:
                    label="決め"
                pen.text((x+128,16),label,font=small,fill="#ffba72")
                pen.text((x+300,16),f'F{f:03}   /   決め F{r["key_frame"]:03}',font=small,fill="white")
                pen.line((x,56,x+width*(f+1)/p.F,56),fill="#7ee6cd",width=3)
            yield np.asarray(im)
    saved=s.tool["frames"]
    try:
        return video.write(path,frames(),s.source.fps)
    finally:
        s.tool["frames"]=saved


if __name__=="__main__":
    try:
        main()
    except (ValueError,OSError) as e:
        raise SystemExit(str(e))

