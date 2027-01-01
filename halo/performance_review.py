# Copyright (c) 2026 Lida
"""MP06・07。演技を再計算し、実際に保存した場面の人物・道具・カメラを検査する。"""
import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from scipy.spatial.transform import Rotation

from . import scene_glb
from .cli import load
from .core.coords import R_WORLD_GLB,world_to_glb,m_to_mm
from .core.glb import Glb,Writer
from .film import output_match as match
from .performance import Performance,PRESETS,write,timing


def actor_file(glb,path):
    """場面から再生器用の人物だけを取り出す。数値バッファ・時刻・頂点は再生成しない。"""
    from copy import deepcopy
    w=Writer()
    w.j=j=deepcopy(glb.j)
    w.b.write(glb.bin)
    if len(j["skins"])!=1 or len(j["animations"])!=1:
        raise ValueError("人物1体、動作1本の場面GLBを指定してください")
    ids=set(j["skins"][0]["joints"])
    for i,node in enumerate(j["nodes"]):
        if node.get("skin")==0:
            ids.add(i)
        elif "mesh" in node:
            node.pop("mesh")
    anim=j["animations"][0]
    anim["channels"]=[v for v in anim["channels"] if v["target"]["node"] in ids]
    w.save(path)


def read_transform(glb,node,times):
    """場面ノードの実際の時刻・値を検査し、静止成分はノードから復元する。"""
    graph=glb.j
    n=graph["nodes"][node]
    if "matrix" in n or any(node in k.get("children",()) for k in graph["nodes"]):
        raise ValueError("道具とカメラの座標はシーン直下のTRSが必要です")
    defaults=dict(translation=[0.,0.,0.],rotation=[0.,0.,0.,1.],scale=[1.,1.,1.])
    result={k:np.tile(n.get(k,x),(len(times),1)) for k,x in defaults.items()}
    anim=graph["animations"][0]
    seen=set()
    for c in anim["channels"]:
        if c["target"]["node"]!=node:
            continue
        k=c["target"]["path"]
        sample=anim["samplers"][c["sampler"]]
        t=glb.acc(sample["input"]).ravel()
        data=glb.acc(sample["output"])
        if (k in seen or k not in defaults or sample.get("interpolation","LINEAR")!="LINEAR"
            or len(t)!=len(times) or not np.allclose(t,times,rtol=0,atol=1e-5)
            or data.shape!=result[k].shape):
            raise ValueError(f"{n['name']} の {k} の時刻または列が一致しません")
        seen.add(k)
        result[k]=data
    if any(not np.isfinite(x).all() for x in result.values()):
        raise ValueError("場面の座標に有限でない値があります")
    if not np.allclose(np.linalg.norm(result["rotation"],axis=1),1,atol=1e-5):
        raise ValueError("回転の四元数の長さが不正です")
    return result["translation"],Rotation.from_quat(result["rotation"]).as_matrix(),result["scale"]


def tracks(glb,s,p):
    nodes=glb.j["nodes"]
    times=np.arange(p.F)/p.fps
    refs=s.tool["frames"]
    views=np.concatenate([c.view for c in p.cams])
    angles=np.concatenate([[c.fov(j) for j in range(c.n)] for c in p.cams])
    expected={"tool":(world_to_glb(refs[:,1:4]),Rotation.from_euler("y",refs[:,4:5],degrees=True).as_matrix(),refs[:,5:6]),
              "camera":(world_to_glb(np.concatenate([c.eye for c in p.cams])),
                        R_WORLD_GLB@views[:,:3,:3].transpose(0,2,1),np.ones((p.F,3)))}
    results={}
    for k,(xyz,rot,scale) in expected.items():
        indices=[i for i,n in enumerate(nodes) if ("camera" in n if k=="camera" else
                 n.get("extras",{}).get("layoutId")==s.tool["key"])]
        if len(indices)!=1:
            raise ValueError(f"{k} のノードが1個ではありません")
        i=indices[0]
        pos,R,K=read_transform(glb,i,times)
        dist=m_to_mm(np.linalg.norm(pos-xyz,axis=1))
        degrees=np.degrees(Rotation.from_matrix(R.transpose(0,2,1)@rot).magnitude())
        bad=(dist>.1)|(degrees>.01)|(np.abs(K-scale).max(1)>1e-5)
        report=dict(max_mm=float(dist.max()),max_deg=float(degrees.max()),frames=p.F)
        if k=="camera":
            lens=glb.j["cameras"][nodes[i]["camera"]]["perspective"]
            err=abs(angles-np.degrees(lens["yfov"]))
            bad|=(err>.01)|(abs(lens["aspectRatio"]-p.size[0]/p.size[1])>1e-6)
            report["max_fov_deg"]=float(err.max())
        elif not any("mesh" in nodes[j] for j in nodes[i].get("children",())):
            raise ValueError("道具のメッシュがありません")
        results[k]=dict(report,bad_frames=np.flatnonzero(bad).tolist(),ok=not bad.any())
    return results


def review(s,p,path,out,images):
    glb=Glb(path)
    scene=tracks(glb,s,p)
    g=p.report["grasp"]
    key=p.report["performance"]["key_frame"]
    names=["face","eyes","hand."+g["side"],"prop:"+s.tool["key"]]
    with TemporaryDirectory(dir=out) as scratch:
        actor=Path(scratch)/"actor.glb"
        actor_file(glb,actor)
        report=match.match(s,p,out,names=names,glb=actor,frames=[key],images=images)
    report["glb"]["path"]=str(path)
    report["scene"]=scene
    # 物の受け渡しで重要な時間帯は画面外や未測定も確認候補に残す。
    window={}
    for target in report["visibility"]["targets"]:
        name=target["target"]
        start,end=(g["events"]["触れる"],g["events"]["離す"]) if name in names[2:] else (key,key)
        rows={r["frame"]:r for r in target["frames"]}
        missing=[f for f in range(start,end+1) if rows.get(f,{}).get("state")!="測定"]
        low=[f for f in range(start,end+1) if f not in missing and rows[f]["visible"]<target["minimum"]]
        window[name]=dict(first=start,last=end,missing=missing,low=low,ok=not (low or missing))
    report["important"]=window
    report["output_ok"]=all(t["ok"] for t in scene.values()) and report["glb"]["result"]==match.PASS
    report["important_ok"]=all(t["ok"] for t in window.values())
    report["ok"]=report["ok"] and report["output_ok"] and report["important_ok"]
    if not report["output_ok"]:
        report["result"]=match.FAIL
    elif not report["important_ok"] and report["result"]==match.PASS:
        report["result"]=match.NONE
    return report


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("project")
    parser.add_argument("instruction",type=Path)
    parser.add_argument("out",type=Path)
    parser.add_argument("--style",choices=list(PRESETS),default="自然")
    parser.add_argument("--settings",type=Path)
    gaze=parser.add_mutually_exclusive_group()
    gaze.add_argument("--attention",choices=["手元","置き先"])
    gaze.add_argument("--intent",type=Path,help="心理と演技の指示JSON。手書きの --settings が優先")
    parser.add_argument("--accent",type=int,nargs=2,action="append",default=[],metavar=("開始","終了"))
    parser.add_argument("--images",action="store_true")
    parser.add_argument("--video",action="store_true")
    parser.add_argument("--physics-only",action="store_true")
    parser.add_argument("--check",type=Path,help="既にある場面GLBを照合する")
    args=parser.parse_args()
    if args.physics_only and (args.check or args.images):
        parser.error("--physics-only と --check または --images は同時指定できません")
    folder,c=load(args.project)
    q=json.loads(args.instruction.read_text("utf-8-sig"))
    opts=json.loads(args.settings.read_text("utf-8-sig")) if args.settings else None
    if args.intent:
        from .move.intent import prepare
        spec=json.loads(args.intent.read_text("utf-8-sig"))
        q,opts,args.attention=prepare(q,c["movie"],args.style,spec,opts)
    else:
        timing(q,c["movie"],args.style,opts)
    s=Performance(c,folder,q,plan_only=not (args.images or args.video))
    out=args.out
    out.mkdir(parents=True,exist_ok=True)
    try:
        p=s.retake(args.style,opts,focus=args.attention,accent=args.accent)
        write(out/"physics.json",p.report["retake"])
        write(out/"performance.json",p.report["performance"])
        print("MP06",p.report["retake"]["checks"],flush=True)
        if args.video:
            from .film import video
            video.write(out/"preview.mp4",(s.draw(p,f) for f in range(p.F)),p.fps)
        if not p.report["performance"]["ok"]:
            raise SystemExit("MP06の拘束検査で出力保留。physics.json を確認してください")
        if not args.physics_only:
            path=args.check or out/"scene.glb"
            if not args.check:
                scene_glb.write(path,s,motion=True)
            result=review(s,p,path,out,args.images)
            write(out/"review.json",result)
            print("MP07",result["result"],result["scene"],result["important"])
            if not result["ok"]:
                raise SystemExit("出力照合または画面の見え方に確認箇所があります")
    finally:
        if s.R is not None:
            s.R.clear()


if __name__=="__main__":
    try:
        main()
    except (ValueError,OSError) as error:
        raise SystemExit(str(error))

