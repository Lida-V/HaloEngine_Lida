"""歩行の採用版を基準に、小さな伸びと縮みを再探索する。"""
from pathlib import Path
from tempfile import TemporaryDirectory
import numpy as np
from . import tangent
from ..core.replay import Replay
from ..production import relief,sweep,swept_faces
from ..production.execute import save
from ..reconsider import pipeline,surface,report
from ..reconsider.curves import Curves
from ..reconsider.history import plan,read


def priorities(folder,job,mesh):
    candidates = []
    if "surface" in job["withdraw"]:
        return []
    for row in read(folder/"verified.json"):
        k,f,ids = row["part"],row["frame"],row["faces_after"]
        if not ids or f in job["protect"] or k in job["exclude"]:
            continue
        p = mesh.parts[k]
        if not p.keys:
            continue
        tri = p.T[ids]
        ref = relief.rest(p.V[tri])
        points = swept_faces.subset(mesh,k,tri.ravel()).vertices(f)[k].reshape(-1,3,3)
        _,area,edge = relief.measure(points,ref)
        near = area[(area<.1)&(area>=.09)]
        if len(near):
            candidates.append((float(.1-near.max()),f,k))
        long = edge[(edge>2.5)&(edge<=2.6)]
        if len(long):
            candidates.append((float((long.min()-2.5)/20),f,k))
    # 一つの部品が探索枠を占めないよう、部品ごとに一巡ずつ。
    groups = {}
    for _,f,k in sorted(candidates):
        rows = groups.setdefault(k,[])
        if (f,k) not in rows:
            rows.append((f,k))
    targets = [rows[i] for i in range(max(map(len,groups.values()),default=0))
               for rows in groups.values() if i<len(rows)]
    # 直前の同じ探索で動かせなかった場所より、未試行と周囲が変わった場所を先に試す。
    history = folder/"history.json"
    if history.is_file() and read(history).get("method")=="fine_area":
        tried = {(r["frame"],r["part"]) for r in read(folder/"retry.json")}
        changed = {r["frame"] for r in read(folder/"verified.json") if r["peak_mm"]>0}
        affected = {f+i for f in changed for i in (-1,0,1)}
        targets.sort(key=lambda pair:pair in tried and pair[0] not in affected)
    return targets


def repair(folder,out,budget=11):
    folder,out = Path(folder).resolve(),Path(out).resolve()
    job,record,arcs = plan(folder)
    src = Path(job["source"])
    mesh = Replay(src)
    if type(budget)!=int or budget<1:
        raise ValueError("探索回数は正の整数で指定してください")
    targets = priorities(folder,job,mesh)[:budget]
    job.update(surface=targets,inside=[],wing=[],method="fine_area")
    out.mkdir(parents=True,exist_ok=False)
    save(out/"plan.json",job)
    def stalled():
        result = dict(state="stalled",selected=str(src),executed=True,checked=False,ok=False,
                      reason="対象なし、または前後の再検査まで通過する補正なし",targets=targets)
        save(out/"result.json",result)
        return result
    if not targets:
        return stalled()
    print("targets",targets,flush=True)
    with TemporaryDirectory(dir=out) as temp:
        poses = sweep.Poses(src,mesh,Path(temp))
        surface.retry(poses,src,out,record,targets,Curves(src,mesh,arcs),patch_for=tangent.search)
        if not any(x["changed"] for x in read(out/"proposals.json")):
            return stalled()
        swept_faces.approve(poses,src,out,record)
    selected = Replay(out/"surface.glb")
    frames = set()
    for k,p in mesh.parts.items():
        frames.update(np.flatnonzero(np.any(selected.weights[k][:,len(p.keys):]!=0,axis=1)).tolist())
    if not frames:
        return stalled()
    save(out/"frames.json",sorted(frames))
    save(out/"inside.json",[])
    save(out/"loop.json",dict(selected=None,history=[]))
    (out/"surface.glb").replace(out/"motion.glb")
    try:
        pipeline.validate(out,record,arcs,frames,ignored=job["ignored"])
    except ValueError:
        if not (out/"blocked.json").is_file() or not read(out/"blocked.json"):
            raise
        return stalled()
    report.render(out,job,record)
    result = report.publish(out,job,record)
    return dict(state="review",selected=result["glb_file"],executed=True,checked=True,
                **{k:result[k] for k in ("before","after","distinct_faces","review","ok")})
