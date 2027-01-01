"""採用済みの動作に棄却履歴・交差時刻を適用し、保存後に同じ条件で再検査。"""
from pathlib import Path
from tempfile import TemporaryDirectory
import shutil
import numpy as np
from ..core.replay import Replay
from ..production import arc_scan,arc_loop,local_guard,sweep,relief,swept_faces
from ..production.execute import save
from . import surface,inside,wing
from .curves import Curves
from .history import read,plan,included


def solve(poses,src,out,record,arcs,job):
    mesh = poses.mesh
    curves = Curves(src,mesh,arcs)
    changes = surface.retry(poses,src,out,record,job["surface"],curves)
    tri = np.vstack([p.T+poses.slices[k].start for k,p in mesh.parts.items()])
    occupied = {f for frames in changes.values() for f in frames}
    history = []
    # 小さい部品の代表例から順に試す。追加は1回の実行で1か所まで。
    if len(record["cuts"])==1:
        for k,witness in sorted(job["inside"],key=lambda x:len(mesh.parts[x[0]].T)):
            p = mesh.parts[k]
            if not p.keys or len(p.T)>6000:
                continue
            blocked = set(job["protect"])|{i for f in occupied for i in (f-1,f,f+1)}
            item = dict(part=k,witness=witness,accepted=False)
            history.append(item)
            result = inside.nudge(poses,tri,curves,k,witness,blocked)
            if result:
                f,value,normal,fine = result
                item.update(frame=f,accepted=True,delta=normal,fine=fine,peak_mm=float(np.linalg.norm(value,axis=1).max()*1000))
                changes[k][f] = value
                relief.export(src,out/"proposal.glb",mesh,changes)
                break
    save(out/"inside.json",history)
    swept_faces.approve(poses,src,out,record)
    final = Replay(out/"surface.glb")
    changed = set()
    for k,p in mesh.parts.items():
        changed.update(np.flatnonzero(np.any(final.weights[k][:,len(p.keys):]!=0,axis=1)).tolist())
    for item in history:
        if item["accepted"] and item["frame"] not in changed:
            item.update(accepted=False,reason="rollback")
    save(out/"inside.json",history)
    targets = [(f,k) for f,k in job["wing"] if not changed.intersection(range(f-1,f+3))]
    selected = wing.choose(src,out/"surface.glb",out,mesh,record,arcs,targets)
    motion = out/"motion.glb"
    if selected:
        changed.add(selected["key"])
        (out/"candidate.glb").replace(motion)
    else:
        shutil.copyfile(out/"surface.glb",motion)
    save(out/"frames.json",sorted(changed))
    return changed


def merge(arcs,patch,frames):
    if (patch["summary"]["divisions"]!=arcs["summary"]["divisions"] or
            [x["frame"] for x in patch["intervals"]]!=frames):
        raise ValueError("区間の置換に必要な検査が不足")
    new = {x["frame"]:x for x in patch["intervals"]}
    rows = [new.get(x["frame"],x) for x in arcs["intervals"]]
    summary = dict(arcs["summary"])
    for field in arc_scan.FIELDS:
        summary[field] = sum(x[field] for x in rows)
    summary["self_pairs"] = {field:sum(x["self_pairs"][field] for x in rows)
                             for field in (*arc_scan.FIELDS,"touch_only")}
    summary["max_error_mm"] = max(x["max_error_mm"] for x in rows)
    return dict(intervals=rows,summary=summary)


def regressions(before,after,ignored=()):
    def counts(row):
        return {tuple(p["parts"]):np.array([p["coarse"],p["inner"],p["unresolved"]]) for p in row["pairs"]}
    bad = []
    for a,b in zip(before["intervals"],after["intervals"],strict=True):
        prev,next_ = counts(a),counts(b)
        for pair,values in next_.items():
            if not included(pair,ignored):
                continue
            d = values-prev.get(pair,0)
            # 同じ羽の中では全頂点の剛体移動で相対位置は不変。未確定の増減は別に記録。
            rigid = pair[0]==pair[1] and pair[0] in wing.feathers.WINGS
            if d[:2].sum()>0 or (d.sum()>0 and not rigid):
                bad.append(dict(parts=list(pair),frame=a["frame"],delta=d.tolist()))
    return bad


def validate(out,record,arcs,changed,*,ignored=()):
    frames = [x["frame"] for x in arcs["intervals"] if {x["frame"],x["frame"]+1}&changed]
    arc_scan.scan(out/"motion.glb",out,record["cuts"],n=arcs["summary"]["divisions"],threads=8,
                  frames=frames,self_pairs=True,filename="changed.json")
    merged = merge(arcs,read(out/"changed.json"),frames)
    bad = regressions(arcs,merged,ignored)
    save(out/"blocked.json",bad)
    if bad:
        raise ValueError("全身の再検査で別の交差が悪化。採用を保留しました")
    save(out/"arcs.json",merged)
    save(out/"wing-changes.json",[x for x in local_guard.changes(arcs,merged) if included(x["parts"],ignored)])
    save(out/"hair-all.json",arc_loop.compare_intervals(arcs,merged))


def run(folder,out,**kwargs):
    job,record,arcs = plan(folder,**kwargs)
    if out is None:
        return job
    out = Path(out)
    out.mkdir(parents=True,exist_ok=False)
    src = Path(job["source"])
    save(out/"plan.json",job)
    with TemporaryDirectory(dir=out) as temp:
        poses = sweep.Poses(src,Replay(src),Path(temp))
        changed = solve(poses,src,out,record,arcs,job)
    validate(out,record,arcs,changed,ignored=job["ignored"])
    from .report import render,publish
    render(out,job,record)
    return publish(out,job,record)
