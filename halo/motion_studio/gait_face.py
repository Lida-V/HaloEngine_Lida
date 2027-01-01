# Copyright (c) 2026 Lida
"""HM05〜07。部品と制作面から全コマを逆引きし、指定した別部品との交差も調べる。"""
import argparse
from pathlib import Path
import numpy as np
from ..core.coords import m_to_mm
from ..modeling.strain import FaceProbe,Strain,version
from ..move.audit import frame_data, Surface, MIN_EDGE
from . import design,results
from .gait_edit import replay


def episodes(samples,limit):
    spans = []
    for q in samples:
        if q["max"] is None or q["max"]<=limit:
            continue
        f = q["frame"]
        if not spans or spans[-1]["end"]!=f or spans[-1]["shot"]!=q["shot"]:
            spans.append(dict(shot=q["shot"],start=f,peak=f,ratio=q["max"]))
        if q["max"]>spans[-1]["ratio"]:
            spans[-1].update(peak=f,ratio=q["max"])
        spans[-1]["end"] = f+1
    return spans


def history_faces(part,face,trial,cursor=None):
    """試算に保存した版と履歴を照合。元の計測と編集後の番号を別に返す。"""
    from .. import modifiers
    from ..modeling.history import History
    from ..modeling.strain import descendants
    meta = trial.get("selection",{})
    info = trial.get("edit",{}).get("history",{})
    if (meta.get("part")!=part.name or meta.get("version")!=version(part) or
            info.get("source")!=modifiers.signature(part) or not isinstance(info.get("steps"),list)):
        raise ValueError("試算の元部品と現在の版が一致しません")
    h = History(modifiers.surface(part),info["steps"])
    return descendants(h,face,info.get("cursor",h.cursor) if cursor is None else cursor)


def run(folder,name,face,against=None,steps=1,limit=1.,continuous=False,exposure=False,history=None,cursor=None):
    if type(steps) is not int or steps<1 or not np.isfinite(limit) or limit<=0:
        raise ValueError("分割数は正の整数、伸びの基準は正の有限値です")
    if against==name:
        raise ValueError("交差は別の部品を指定してください")
    if (continuous or exposure) and not against:
        raise ValueError("コマ間・露出検査には交差相手を指定してください")
    if cursor is not None and history is None:
        raise ValueError("履歴位置を指定する場合は --history に試算を渡してください")
    r = results.load(folder)
    s,p,_,_ = replay(r,read_only=True)
    if p.F!=r["frames"] or p.fps!=r["fps"]:
        raise ValueError("再計算した動作の長さが一致しません")
    tables = r["gait"]
    parts = []
    for k in ([name,against] if against else [name]):
        meta = tables.get("upper_parts",{}).get(k) or tables["parts"].get(k)
        if not meta or k not in s.base.parts or version(s.base.parts[k])!=meta["version"]:
            raise ValueError("部品の版が違うか計測対象外です "+k)
        parts.append(Surface(s.base.parts[k],s.rig,s.scale))
    a = parts[0]
    probe = FaceProbe(Strain(a.part,a.faces,s.scale,MIN_EDGE),face,s.scale)
    out = dict(selection=probe.info,samples=[],missing=[],steps=steps,against=against,limit=limit,
               quality="未確認",scope="選択面の全輪郭辺と面積。交差の相手は指定した部品の表示三角形のみ。"
               +("標本間は回転軌道の区間検査を併記" if continuous else "標本間は未判定")
               +("" if exposure else "。露出は未判定"))
    if history is not None:
        out["edited_faces"] = history_faces(a.part,face,design.read(history),cursor)
    if against:
        from ..quality.cross import crossing
        if not len(parts[1].tri):
            raise ValueError("交差相手の表示面がありません")
    if continuous:
        from copy import copy
        from .. import model_bend
        selected = copy(a)
        selected.faces,selected.tri = np.array(probe.triangles),probe.tri
        intervals = []
    if exposure:
        from ..control import exposure_review
        camera = exposure_review.scene((s,p))
        out["scope"] += "。整数コマに限り交線上3点と画素中心の露出を追加検査"
    def record(j,t,xyz):
        item = dict(frame=j,shot=r["timeline"][j]["shot"],fraction=t,**probe.sample(xyz[0]))
        if against:
            b = parts[1]
            v = crossing(xyz[0],probe.tri,xyz[1],b.tri)
            item["contacts"] = [dict(triangle=probe.triangles[i],other=int(b.faces[k]),
                                      length_mm=round(m_to_mm(length),5),flat=bool(flat))
                                for i,k,length,flat in zip(v["i"],v["j"],v["length"],v["flat"])]
            if exposure and not t and item["contacts"]:
                camera.update(j)
                pairs = [(q["triangle"],q["other"]) for q in item["contacts"]]
                seen = exposure_review.inspect(camera,(pairs,v),p.size)
                for pair,q in zip(pairs,item["contacts"]):
                    q["exposure"] = seen[pair]
        out["samples"].append(item)
    from .measure import timeline
    actual = timeline(s,p)
    driven = {k:np.broadcast_to(np.ravel(v),(p.F,)) for k,v in s.base.drive(p.D).items()}
    for f,row in enumerate(r["timeline"]):
        if row["shot"]!=actual[f]["shot"] or any(actual[f][k]!=row[k] for k in actual[f] if k not in ("alerts","source_time_frame")):
            raise ValueError(f"{f}コマの姿勢または支持が計測記録と一致しません")
        shot = p.shots[row["shot"]]
        M,w = frame_data(s,p,shot,f,driven)
        xyz = [sf.vertices(M,w) for sf in parts]
        inside = f and row["shot"]==actual[f-1]["shot"]
        if continuous and inside:
            check = model_bend.interval(s.rig,p,shot,f-1,(selected,parts[1]),(previous_w,w),(previous,xyz),6)
            intervals.append(dict(start=f-1,**check))
        if steps>1 and inside:
            from ..model_bend import trajectory,UnsupportedPath
            try:
                at,_,_ = trajectory(s.rig,p,shot,f-1,parts,(previous_w,w),(previous,xyz))
            except UnsupportedPath as error:
                out["missing"].append(dict(start=f-1,reason=str(error)))
            else:
                for i in range(1,steps):
                    record(f-1,i/steps,np.split(at(i/steps),[len(a.part.V)]) if against else [at(i/steps)])
        record(f,0.,xyz)
        previous,previous_w = xyz,w
    out["intervals"] = episodes([q for q in out["samples"] if not q["fraction"]],limit)
    if continuous:
        report = model_bend.summary(intervals,6)
        report["clear"] = bool(intervals and report["separated"]==report["total"]
                               and not report["unmeasured"] and not any(q["contacts"] for q in out["samples"]))
        out["sweep"] = report
    out["peak"] = max((v for v in out["samples"] if v["max"] is not None),key=lambda v:v["max"],default=None)
    return out


if __name__=="__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("folder",type=Path)
    cli.add_argument("--part",required=True)
    cli.add_argument("--face",type=int,required=True)
    cli.add_argument("--against")
    cli.add_argument("--history",type=Path,help="gait_editが保存したtrial.json")
    cli.add_argument("--cursor",type=int,help="対応を調べる履歴の位置")
    cli.add_argument("--continuous",action="store_true",help="回転軌道の加速度上限で標本間を調べる")
    cli.add_argument("--exposure",action="store_true",help="整数コマの交線がカメラから見えるか調べる")
    cli.add_argument("--steps",type=int,default=1)
    cli.add_argument("--limit",type=float,default=1.)
    cli.add_argument("--out",type=Path,required=True)
    args = cli.parse_args()
    data = run(args.folder,args.part,args.face,args.against,args.steps,args.limit,args.continuous,args.exposure,
               args.history,args.cursor)
    design.save(args.out,data)
    print("標本",len(data["samples"]),"未測定区間",len(data["missing"]),"ピーク",data["peak"])
