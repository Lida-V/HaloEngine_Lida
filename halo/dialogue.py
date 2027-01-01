# Copyright (c) 2026 Lida
"""MP13。python -m halo.dialogue 作品 会話.json 出力先 [--task transfer.json --intent 演技.json]"""
import argparse
from copy import copy,deepcopy
from pathlib import Path
import json
import numpy as np

from .cli import load,person
from . import film,export
from .move import dialogue,audit,retake
from .move.intent import prepare
from .performance import Performance,write
from .drawn import Stage
from .spec import _shot


def read(path):
    return json.loads(Path(path).read_text("utf-8-sig"))


def supported(s,plans,social,main):
    """返事の時刻と注目先を固定。支持が外れたらまずうなずきだけを浅くする。"""
    requested,_=dialogue.schedule(social,s.spec["movie"])
    attempts=[]
    for nod,turn in ((1.,1.),(.8,1.),(.6,1.),(.4,1.),(.4,.8),(.4,.6),(.25,.4)):
        trial=deepcopy(requested)
        trial[main]["うなずき度"]*=nod
        trial[main]["首の割合"]*=turn
        plans2,record=dialogue.solve(s,plans,dict(人物=trial,発話=social["発話"]))
        rows=retake.support(s,plans2[main])
        if any(q["outside_mm"] is None for q in rows):
            raise ValueError("作業役の支持を測定できません")
        worst=max(rows,key=lambda q:q["outside_mm"])
        attempts.append(dict(nod=nod,turn=turn,frame=worst["frame"],outside_mm=worst["outside_mm"]))
        if worst["outside_mm"]<=0:
            break
    record["requested"]=requested
    record["support_trials"]=attempts
    return plans2,record


def make(project,spec,task=None,intent=None,render=False,style="自然",*,config=None,settings=None,
         acting=None,protect=()):
    folder,c=load(project)
    if config is not None:
        c=config
    person(c)
    movie=c.get("movie")
    if not movie or not isinstance(spec,dict) or set(spec)!={"主役","配置","人物","発話"}:
        raise ValueError("movie と主役・配置・人物・発話が必要です")
    main=spec["主役"]
    social={k:spec[k] for k in ("人物","発話")}
    profiles,cues=dialogue.schedule(social,movie)
    places=spec["配置"]
    if (not isinstance(main,str) or main not in profiles or not isinstance(places,dict)
        or set(places)!=set(profiles)-{main}):
        raise ValueError("主役は作品の人物です。ほかの人物全員の配置を指定してください")
    shots={}
    for name,v in places.items():
        if not isinstance(v,dict) or set(v)!={"motion","place","turn"}:
            raise ValueError("配置にはmotion・place・turnが必要です")
        if not isinstance(v["place"],list) or len(v["place"])!=2:
            raise ValueError("placeは世界のxy位置です")
        from .grasp import _number
        for x in v["place"]: _number(x,-600,600,"place")
        _number(v["turn"],-3600,3600,"turn")
        shots[name]=[dict(seconds=q["seconds"],camera=q.get("camera",{}),**deepcopy(v)) for q in movie["shots"]]
        for q in shots[name]:
            _shot(name,q)
    if (task is None)!=(intent is None):
        raise ValueError("--task と --intent は一緒に指定してください")
    if task is not None:
        q,settings,direction=prepare(task,movie,style,intent,settings)
        if "partner" in direction.info:
            raise ValueError("固定の相手と会話の相手は同時に指定できません")
        s=Performance(c,folder,q,plan_only=not render,cast=tuple(profiles))
    else:
        s=Stage(c,folder,plan_only=not render,cast=tuple(profiles))
        s.own_swing=True
    try:
        plans={name:Stage.plan(s,rows,movie["fps"],movie["size"]) for name,rows in shots.items()}
        first=dict(plans)
        cast={}
        if acting:
            # 役・感情・疲労は、相手の位置と視線を解く前に全員の姿勢へ加える。
            from .acting import scene as stagecraft
            cast=stagecraft.cast(s,acting,main,profiles,cues,q if task is not None else None,protect)
            plans={name:stagecraft.plain(s,cast[name],p) for name,p in plans.items()}
        if task is not None:
            first[main]=s.source      # 主役は配置に無いので、場面の計算の結果をここで控える
            if cast:
                p,settings,direction=stagecraft.carry(s,cast[main],style,settings,direction.info["overrides"],direction)
            else:
                p=s.perform(style,settings)
            retake.attention(s,p,direction.target,direction=direction)
        else:
            first[main]=p=s.plan(movie["shots"],movie["fps"],movie["size"])
            if cast:
                p=stagecraft.plain(s,cast[main],p)
        plans[main]=p
        if task is not None:
            result,r=supported(s,plans,social,main)
        else:
            result,r=dialogue.solve(s,plans,social)
        r.update(main=main,checks={})
        if cast:
            result={k:cast[k].head(a,r["actors"][k]["blend"]) if cast[k].active else a for k,a in result.items()}
        if task is not None:
            s.current=result[main]
            result[main]=retake.run(s,s.current)
            r["retake"]=result[main].report["retake"]
            r["task_ok"]=result[main].report["performance"]["ok"]
            r["intent"]=direction.info
        for name,a in result.items():
            before=plans[name]
            if name!=main or task is None:
                if retake.chains(s.base):
                    a,swing=retake.safe_swing(s,a)
                    result[name]=a
                    r["actors"][name]["swing_gain"]=[t["gain"] for t in swing["tips"]]
            locked=[s.rig.i[n] for n in ("Pelvis","Hand.L","Hand.R","Foot.L","Foot.R")]
            stable=all(np.array_equal(getattr(a,k)[locked],getattr(before,k)[locked]) for k in ("P","D"))
            bones=[]
            for start,n in film.shot_frames(a.shots,a.fps):
                sl=slice(start,start+n)
                bones.extend(audit.bones(s.rig,a.D[:,sl],a.P[:,sl],start,s.scale))
            r["checks"][name]=dict(protected=stable,bones=bones)
        if cast:
            result={k:cast[k].finish(a) for k,a in result.items()}
            r["acting"]={k:v.report() for k,v in cast.items()}
        from .motion_studio.aftercare import after
        result={k:after(s,first[k],a) for k,a in result.items()}      # 骨が動いたので、足跡・布の重みと補正・雨も合わせる
        if task is not None:
            s.current=result[main]
        r["ok"]=r.get("task_ok",True) and all(c["protected"] and not c["bones"] for c in r["checks"].values())
        return s,result,r
    except Exception:
        if s.R is not None: s.R.clear()
        raise


class Company:
    """主役以外は描画と同じ4本の重みで世界座標へ変換。全員で深度と影を共有する。"""
    def __init__(self,s,plans,main):
        self.s=s
        self.plans=plans
        self.main=main
        self.others=[]
        self.now=None
        self.smooth={}
        self.faces={}
        self.ready=None
        self.coming=self.pool=None
        s.company=self
        surfaces=[audit.Surface(p,s.rig,s.scale) for p in s.base.parts.values() if len(p.T)]
        for index,(name,p) in enumerate(plans.items()):
            if name==main: continue
            driven={k:np.broadcast_to(np.ravel(v),(p.F,)) for k,v in s.base.drive(p.D).items()}
            parts=[]
            for sf in surfaces:
                part=copy(sf.part)
                part.name=f"actor.{index}."+part.name
                part.W=part.N=None
                part.keys={}
                parts.append((sf,part))
            self.others.append((p,driven,parts))

    def poses(self,f):
        """fコマ目の、主役以外の部品と頂点。同じコマは解き直さない"""
        if self.now is None or self.now[0]!=f:
            if self.coming is not None and self.coming[0]==f:
                self.now=f,*self.coming[1].result()
            else:
                self.now=f,self.solve(f),None
        return self.now[1]

    def solve(self,f):
        from .motion_studio.pierce_state import spread
        rows=[]
        for p,driven,parts in self.others:
            M,w=audit.frame_data(self.s,p,{},f,driven)
            rows.extend(zip((part for _,part in parts),spread(lambda q:q[0].vertices(M,w),parts) if self.ahead else [sf.vertices(M,w) for sf,_ in parts]))
        return rows

    ahead=True          # False なら、先に計算せず、描画への登録の中で1つずつ計算する（試験で、同じ値になることを確かめる）

    def dressed(self,f):
        """登録済みの相手役の f コマ目を、C++で描画の並びへ書く仕事 → 実行する関数。使えないときは None。
        書く先は、いま描いている並びとは別の控えなので、描画と同時に動かせる"""
        from .core.spread import WORKERS
        from .move import audit_fast
        R=self.s.R
        rows=[]
        for p,driven,parts in self.others:
            M,w=audit.frame_data(self.s,p,{},f,driven)
            for sf,part in parts:
                cache=R._mesh_cache.get(part.name) if part.name in R.mesh else None
                if cache is None or cache.get("weld") is None or "tufts" in cache or "grove" in cache or hasattr(part,"model_uv") or part.name.startswith("world."):
                    return None
                now=R.mesh[part.name][1]
                kept=self.faces.get(part.name)
                if kept is None or kept["T"] is not part.T or kept["g"] is not cache["weld"] or not any(now is a for a in kept["pair"]):
                    kept=self.faces[part.name]=dict(T=part.T,g=cache["weld"],tri=np.ascontiguousarray(part.T,np.int32),
                                                    weld=np.ascontiguousarray(cache["weld"],np.int32),pair=(now,now.copy()))
                out=kept["pair"][1 if now is kept["pair"][0] else 0]
                rows.append((sf,M,w,kept["weld"],kept["tri"],out))
        names=[part for *_,parts in self.others for _,part in parts]
        def work():
            return [(part,r[-1]) for part,r in zip(names,rows)] if audit_fast.dress(rows,WORKERS) else None
        return work

    def direct(self,f):
        """C++の道で f コマ目を登録し、次のコマを先に始める → できたか"""
        R=self.s.R
        R._bind()
        done=None
        if self.ready is not None:                  # 始めた分は、使わないときも終わりを待つ。控えへ書いている途中で次を始めない
            at,job=self.ready
            self.ready=None
            got=job.result()
            done=got if at==f else None
        if done is None:
            work=self.dressed(f)
            done=work and work()
        if not done:
            return False
        for part,a in done:
            R.replace(part,a)
        work=self.dressed(f+1) if f+1<min(p.F for p,*_ in self.others) else None
        if work is not None:
            # 映像は順に描くので、主役の準備と描画の間に、次のコマの相手役を計算しておく。順でない呼び方なら捨てる
            if self.pool is None:
                from concurrent.futures import ThreadPoolExecutor
                self.pool=ThreadPoolExecutor(1)
            self.ready=f+1,self.pool.submit(work)
        return True

    def pose(self,f):
        if self.ahead and self.others and self.direct(f):
            return
        rows=self.poses(f)
        N=self.now[2]
        if N is None:
            N=self.normals(rows) if self.ahead else [None]*len(rows)
        for (part,V),n in zip(rows,N):
            self.s.R.add(part,V=V,N=n)
        self.coming=None
        if self.ahead and self.others and f+1<min(p.F for p,*_ in self.others):
            # 映像は順に描くので、主役の準備と描画の間に、次のコマの相手役を計算しておく。順でない呼び方なら使わずに捨てる
            def work(f=f+1):
                rows=self.solve(f)
                return rows,self.normals(rows)
            if self.pool is None:
                from concurrent.futures import ThreadPoolExecutor
                self.pool=ThreadPoolExecutor(1)
            self.coming=f+1,self.pool.submit(work)

    def normals(self,rows):
        """登録済みの部品の向きを、並べて計算しておく。初めて登録する部品は None（登録の中で計算する）"""
        from .core.smooth import Smooth
        from .motion_studio.pierce_state import spread
        def one(row):
            part,V=row
            cache=self.s.R._mesh_cache.get(part.name) if part.name in self.s.R.mesh else None
            if cache is None or cache.get("weld") is None:
                return None
            kept=self.smooth.get(part.name)
            if kept is None or kept.T is not part.T or kept.g is not cache["weld"]:
                kept=self.smooth[part.name]=Smooth(part.T,cache["weld"])
            return kept(V)
        return spread(one,rows)

    def frame(self,f):
        return self.s.draw(self.plans[self.main],f)


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("project")
    ap.add_argument("script")
    ap.add_argument("out",type=Path)
    ap.add_argument("--task")
    ap.add_argument("--intent")
    ap.add_argument("--style",default="自然")
    ap.add_argument("--video",action="store_true")
    ap.add_argument("--glb",action="store_true",help="人物ごとに同じ時間軸で出力")
    args=ap.parse_args()
    out=args.out
    s,plans,r=make(args.project,read(args.script),read(args.task) if args.task else None,
                   read(args.intent) if args.intent else None,args.video,args.style)
    try:
        out.mkdir(exist_ok=True,parents=True)
        if args.glb and r["ok"]:
            for i,(name,p) in enumerate(plans.items()):
                path=out/f"actor{i}.glb"
                export.glb(path,s.base,s.scale,[("movie",p.D,p.P+p.root[None,:,:3,3]/s.scale,p.fps,p.w)],mode="replay")
                r["actors"][name]["file"]=path.name
        write(out/"dialogue.json",r)
        print("MP13",r["ok"],[(e["speaker"],e["listener"],e["runs"],e["answered"]) for e in r["events"]],flush=True)
        if args.video:
            from .film import video
            company=Company(s,plans,r["main"])
            p=plans[r["main"]]
            video.write(out/"preview.mp4",(company.frame(f) for f in range(p.F)),p.fps)
        if not r["ok"]:
            raise SystemExit("接触または骨に確認箇所があります。GLB出力を保留しました")
    finally:
        if s.R is not None: s.R.clear()


if __name__=="__main__":
    try: main()
    except (ValueError,OSError) as err: raise SystemExit(str(err))
