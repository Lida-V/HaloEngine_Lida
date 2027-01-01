# Copyright (c) 2026 Lida
"""HM06・10。首、上腕、臀部、大腿の断面積と周長を最終姿勢から測る。"""
from pathlib import Path
import argparse
import numpy as np
from . import design,results,measure
from ..film.output_match import Frames
from ..modeling.section_motion import section,trial
from ..modeling.strain import version

SECTIONS = {"Neck":("Head",None)}
for sd in "LR":
    SECTIONS["UpperArm."+sd] = ("Forearm."+sd,"三角筋（中）."+sd)
    SECTIONS["UpperLeg."+sd] = ("LowerLeg."+sd,"大腿直筋."+sd)


def run(folder,part,along,strength,limit):
    r = results.load(folder)
    if not 0<along<1 or not 0<=strength<=1 or not 0<=limit<=1:
        raise ValueError("切断位置は0と1の間、強さと許容変化は0〜1で指定してください")
    from .gait_edit import replay
    s,p,_,_ = replay(r,read_only=True)
    tables = r["gait"]
    meta = tables.get("upper_parts",{}).get(part) or tables["parts"].get(part)
    if not meta or part not in s.base.parts or version(s.base.parts[part])!=meta["version"]:
        raise ValueError("部品が未計測か版が違います")
    frames = Frames(s,p)
    sf = frames.person[frames.names.index(part)]
    rows = measure.timeline(s,p)
    if len(rows)!=r["frames"] or r.get("pelvis_trial")!=p.report.get("pelvis_trial"):
        raise ValueError("動作の条件が変わりました")
    paths = tables.get("muscle_paths",{})
    names = paths.get("names",[])
    data = []
    for i,(row,stored) in enumerate(zip(rows,r["timeline"])):
        if any(row.get(k)!=stored.get(k) for k in row if k!="alerts"):
            raise ValueError(f"{i} コマの姿勢が変わりました")
        v = sf.vertices(*frames.pose(i))
        rings = {}
        for a,(b,muscle) in SECTIONS.items():
            if a not in row or b not in row:
                continue
            axis = np.subtract(row[b],row[a])
            ring = section(v,sf.tri,row[a]+along*axis,axis)
            item = dict(checked=ring is not None,ring=ring)
            if muscle in names:
                j = names.index(muscle)
                item.update(path=muscle,trial=trial(ring,stored["path_m"][j],paths["rest_m"][j],strength,limit))
            rings[a] = item
        if all(k in row for k in ("Pelvis","UpperLeg.L","UpperLeg.R")):
            mid = (np.array(row["UpperLeg.L"])+row["UpperLeg.R"])/2
            axis = np.subtract(row["Pelvis"],mid)
            ring = section(v,sf.tri,mid+along*axis,axis) if np.linalg.norm(axis)>1e-7 else None
            # 左右の筋経路から同じ全周に対する独立した別案を出す。左右の面積として加算しない。
            options = {}
            for name in ("大殿筋.L","大殿筋.R","中殿筋.L","中殿筋.R"):
                if name in names:
                    j = names.index(name)
                    options[name] = trial(ring,stored["path_m"][j],paths["rest_m"][j],strength,limit)
            rings["Pelvis"] = dict(checked=ring is not None,ring=ring,alternatives=options)
        data.append(rings)
    return dict(part=part,version=meta["version"],along=along,strength=strength,limit=limit,
                note="閉曲線の最内周。経路長に応じた断面の試算のみ。形状・衣装・筋力は変更しない。",frames=data)


if __name__=="__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("folder",type=Path)
    cli.add_argument("--part",required=True)
    cli.add_argument("--along",type=float,default=.33)
    cli.add_argument("--strength",type=float,default=0.)
    cli.add_argument("--limit",type=float,default=.1)
    cli.add_argument("--out",type=Path,required=True)
    a = cli.parse_args()
    report = run(a.folder,a.part,a.along,a.strength,a.limit)
    design.save(a.out,report)
    for key in (*SECTIONS,"Pelvis"):
        xs = [r[key] for r in report["frames"] if key in r]
        rejected = sum(v.get("accepted") is False for x in xs
                       for v in [x.get("trial",{}),*x.get("alternatives",{}).values()])
        print(key,"閉断面",sum(x["checked"] for x in xs),"範囲外",rejected)
