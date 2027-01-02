"""単一カットの外力と水面を交互に解く。承認済みの演技には上書きしない。"""
from copy import copy
import json
from pathlib import Path

import numpy as np

from . import River, bake, prepare
from .actor import Legs
from .contact import Contact


def forces(river, groups):
    v,t = river.body
    velocity = np.gradient(v.astype(float),1/river.hz,axis=0)
    masks = [(t[:,0]>=ix.start)&(t[:,0]<ix.stop) for _,_,ix in groups]
    rows = []
    for i,u in enumerate(v):
        hydro,drag = Contact(river,i/river.hz).loads(u,t,velocity[i])
        rows.append([[field[m].sum(0) for m in masks] for field in (hydro,drag)])
    result = np.asarray(rows)
    if not np.isfinite(result).all():
        raise ValueError("反力に非有限値")
    return result[:,0],result[:,1]


def iterate(stage,plan,motion,base,parts,river,out,*,limit=4,relax=.65,
            mean_N=.75,peak_N=6.,step_mm=1.,consecutive=2):
    """判定は緩和前の再測定値。最大回数に達しても収束扱いしない。"""
    from ..wholebody import variant, diagnose
    if (not 0<relax<=1 or type(limit) is not int or type(consecutive) is not int or
            limit<1 or consecutive<1 or not all(np.isfinite(x) and x>0 for x in (mean_N,peak_N,step_mm))):
        raise ValueError("反復条件")
    if river.hz!=plan.fps or river.last+1!=plan.F or river.body is None:
        raise ValueError("同一時刻の衝突面が必要です")
    legs = Legs(stage,plan,parts)
    v,t = river.body
    if not np.array_equal(t,legs.faces) or not all(
            np.allclose(u,legs.frame(i),rtol=0,atol=1e-5) for i,u in enumerate(v)):
        raise ValueError("元の衝突面と演技が一致しません")
    out = Path(out)
    out.mkdir(parents=True,exist_ok=False)
    dry,baseline = variant(base,stage.scale,motion,plan.fps,rounds=60)
    if diagnose(baseline)["review"]:
        raise ValueError("基準の全身計算を要確認")
    pressure,drag = forces(river,legs.groups)
    measured = pressure+drag
    applied = measured.copy()
    np.savez(out/"initial.npz",pressure=pressure,drag=drag)
    report = dict(converged=False,history=[],mean_N=mean_N,peak_N=peak_N,
                  step_mm=step_mm,consecutive=consecutive,relax=relax,limit=limit)
    passed = 0
    for step in range(1,limit+1):
        wet,result = variant(base,stage.scale,motion,plan.fps,rounds=60,push=legs.pushes(applied))
        review = diagnose(result)["review"]
        if review:
            raise ValueError(f"全身計算を要確認 {review}")
        revised = copy(plan)
        revised.D = (wet.D@dry.D.swapaxes(-1,-2))@plan.D
        revised.P = plan.P+(wet.P-dry.P)
        updated = Legs(stage,revised,parts)
        folder = out/f"pass{step}"
        prepare(folder,river.scene,stage.world.height,updated)
        bake(folder)
        new = River(folder)
        if not np.array_equal(new.body[1],t):
            raise ValueError("衝突面の接続が変化しました")
        if new.info["inputs"]["ground.npz"] != river.info["inputs"]["ground.npz"]:
            with np.load(new.folder/"ground.npz") as g, np.load(river.folder/"ground.npz") as old:
                if not all(np.array_equal(g[k],old[k]) for k in ("H","corner","cell")):
                    raise ValueError("反復中に河床が変化しています")
        motion_mm = float(1000*np.linalg.norm(new.body[0]-river.body[0],axis=-1).max())
        pressure,drag = forces(new,legs.groups)
        measured = pressure+drag
        error = np.linalg.norm(measured-applied,axis=-1)
        ok = bool(error.mean()<=mean_N and error.max()<=peak_N and motion_mm<=step_mm)
        passed = passed+1 if ok else 0
        row = dict(step=step,mean_N=float(error.mean()),peak_N=float(error.max()),
                   motion_mm=motion_mm,passed=ok)
        report["history"].append(row)
        report["converged"] = passed>=consecutive
        np.savez(folder/"reaction.npz",pressure=pressure,drag=drag,applied=applied)
        (out/"report.json").write_text(json.dumps(report,indent=2,allow_nan=False))
        print(row,flush=True)
        river = new
        if report["converged"]:
            break
        applied += relax*(measured-applied)
    return revised,river,report
