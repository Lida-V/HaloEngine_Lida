# Copyright (c) 2026 Lida
"""HM10。片側の臀部に筋経路で駆動する補正キーを試す。元モデルには書き戻さない。"""
from copy import copy
from pathlib import Path
import argparse
import numpy as np
from . import design,results,patch
from .gait_edit import replay
from .gait_section import run as sections
from ..film.output_match import Frames
from ..modeling.section_motion import section
from ..modeling.strain import version
from ..move import audit


def shape(sf,rig,side,along):
    # 骨格座標。左右の股関節の間隔を基準に、片側の後方だけを滑らかに変える。
    v = sf.part.V
    l,r = (rig.H[rig.i["UpperLeg."+sd]] for sd in "LR")
    mid = (l+r)/2
    center = mid+along*(rig.H[rig.i["Pelvis"]]-mid)
    span = np.linalg.norm(l-r)
    if span<1e-6:
        raise ValueError("左右の股関節が同位置です")
    offset = v-center
    x,y,z = offset.T/span
    sign = 1 if side=="L" else -1
    radius = ((x+.65)/.63)**2+((y-sign*.48)/.48)**2+(z/.62)**2
    fall = np.clip(1-radius,0.,1.)**2
    delta = np.column_stack((offset[:,0],offset[:,1],np.zeros(len(v))))*fall[:,None]
    if sf.part.weld is not None:
        _,idx,inv = np.unique(sf.part.weld,return_index=True,return_inverse=True)
        delta = delta[idx][inv.ravel()]
    return delta


def protect(frames,sf,delta):
    """元動作で他部品と交差する三角形の全頂点を全コマ共通で固定。縫い目の両側も保つ。"""
    from ..quality.cross import crossing
    moving = np.linalg.norm(delta,axis=1)>0
    lock = np.zeros(len(moving),bool)
    for f in range(frames.plan.F):
        tri = sf.tri[(moving & ~lock)[sf.tri].any(axis=1)]
        if not len(tri):
            break
        M,w = frames.pose(f)
        v = sf.vertices(M,w)
        points = v[tri.ravel()]
        lo,hi = points.min(0)-1e-5,points.max(0)+1e-5
        for other in frames.person:
            if other is sf or not len(other.tri):
                continue
            x = other.vertices(M,w)
            if (x.max(0)<lo).any() or (x.min(0)>hi).any():
                continue
            h = crossing(v,tri,x,other.tri)
            lock[tri[np.asarray(h["i"],int)].ravel()] = True
    if sf.part.weld is not None:
        weld = np.asarray(sf.part.weld)
        lock = np.isin(weld,weld[lock])
    delta[lock] = 0
    return int((lock & moving).sum())


def run(folder,part,muscle,along,strength,limit,out,keep=False):
    data = sections(folder,part,along,strength,limit)
    r = results.load(folder)
    s,p,_,_ = replay(r,read_only=True)
    frames = Frames(s,p)
    sf = frames.person[frames.names.index(part)]
    if version(sf.part)!=data["version"]:
        raise ValueError("異なる部品の版です")
    key = "AFXF_HM10_"+muscle
    if key in p.w or key in frames.driven or any(key in q.keys for q in s.base.parts.values()):
        raise ValueError("補正キー名が重複します")
    delta = shape(sf,s.rig,muscle[-1],along)
    if not (np.linalg.norm(delta,axis=1)>0)[sf.tri].any():
        raise ValueError("対象の表示面がありません")
    locked = protect(frames,sf,delta) if keep else 0
    mask = (np.linalg.norm(delta,axis=1)>0)[sf.tri].any(axis=1)
    if not mask.any():
        report = dict(key=key,version=data["version"],part=part,muscle=muscle,along=along,
                      keep_contact=keep,locked=locked,vertices=0,strength=strength,limit=limit,
                      frames=[],blocked=[],applied=False,checked=False,quality="未確認",
                      reason="交差した面を固定すると変形できる表示面が残りません")
        out.mkdir(parents=True)
        design.save(out/"check.json",report)
        return report
    candidate = copy(sf.part)
    candidate.keys = {**sf.part.keys,key:delta}
    trial = audit.Surface(candidate,s.rig,s.scale)
    tests,weights = [],[]
    for f,(item,row) in enumerate(zip(data["frames"],r["timeline"])):
        original = item.get("Pelvis",{})
        plan = original.get("alternatives",{}).get(muscle,{})
        rec = dict(frame=f,reason=plan.get("reason"))
        tests.append(rec)
        if not plan.get("accepted"):
            rec["reason"] = rec["reason"] or "経路または断面が欠測"
            weights.append(0.)
            continue
        weight = plan["area_ratio"]**.5-1
        weights.append(weight)
        M,w = frames.pose(f)
        v = sf.vertices(M,w)
        x = trial.vertices(M,{**w,key:weight})
        mid = (np.array(row["UpperLeg.L"])+row["UpperLeg.R"])/2
        axis = row["Pelvis"]-mid
        ring = section(x,sf.tri,mid+along*axis,axis)
        ratio = ring["area_m2"]/original["ring"]["area_m2"] if ring else None
        by_part = {}
        before,after,bad = patch.intersections(sf,mask,v,x,(
            (q,q.vertices(M,w)) for q in frames.person if q is not sf),by_part=by_part)
        _,a,b = sf.measure(v)
        _,c,d = sf.measure(x)
        flip = np.sum(audit.normals(v,sf.tri[mask])*audit.normals(x,sf.tri[mask]),axis=1)<=0
        pixels = patch.outline(frames.camera(f),p.size,sf.tri,mask,v,x)
        peak = float(np.max(np.linalg.norm(x-v,axis=1))*1000)
        rec.update(area_ratio=ratio,reference_ratio=plan["area_ratio"],peak_mm=peak,
                   cross_before=before,cross_after=after,worse=bad,by_part=by_part,outline_px=pixels)
        reasons = []
        if ratio is None or abs(ratio-1)>limit+1e-12:
            reasons.append("閉断面が消失または範囲外")
        if bad:
            reasons.append("交差が発生または延長")
        if peak>2:
            reasons.append("変位2 mm超")
        if pixels is None or pixels:
            reasons.append("輪郭が未測定" if pixels is None else "輪郭が変化")
        if flip.any() or ((c<.1)&(c<a-1e-5)).any() or ((d>2.5)&(d>b+1e-5)).any():
            reasons.append("面の反転・つぶれ・伸び")
        rec["reason"] = "、".join(reasons) or None
    blocked = [v["frame"] for v in tests if v["reason"]]
    varied = any(q.get("peak_mm",0)>1e-5 for q in tests)
    report = dict(key=key,version=data["version"],part=part,muscle=muscle,along=along,
                  keep_contact=keep,locked=locked,vertices=int((np.linalg.norm(delta,axis=1)>0).sum()),
                  strength=strength,limit=limit,frames=tests,blocked=blocked,
                  checked=bool(not blocked and varied),applied=False,quality="未確認",
                  scope="片側の局所変形。整数コマの表示面、自身と他の人物部品、部品輪郭。筋活動や全周面積の再現は保証しない")
    out.mkdir(parents=True)
    if varied:
        np.savez_compressed(out/"trial.npz",delta=delta,weights=weights,version=data["version"],part=part)
    design.save(out/"check.json",report)
    return report


if __name__=="__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("folder",type=Path)
    cli.add_argument("--part",required=True)
    cli.add_argument("--muscle",choices=[k+"."+sd for k in ("大殿筋","中殿筋") for sd in "LR"],required=True)
    cli.add_argument("--along",type=float,default=.33)
    cli.add_argument("--strength",type=float,required=True)
    cli.add_argument("--limit",type=float,default=.1)
    cli.add_argument("--keep-contact",action="store_true",help="元動作で他部品と交差した三角形を固定する")
    cli.add_argument("--out",type=Path,required=True)
    a = cli.parse_args()
    q = run(a.folder,a.part,a.muscle,a.along,a.strength,a.limit,a.out,a.keep_contact)
    if not q["frames"]:
        print(q["reason"],"固定頂点",q["locked"])
    else:
        print("最大変位 mm",max(v.get("peak_mm",0) for v in q["frames"]),"棄却コマ",len(q["blocked"]),"原形を保持")
