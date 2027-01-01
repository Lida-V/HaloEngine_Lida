# Copyright (c) 2026 Lida
"""XR01〜08。カメラ固定で2版の形状・接触・時系列を比較する。"""
import numpy as np
from ..core.coords import m_to_mm,mm_to_m
from .xray_view import camera,raster,difference,panel
from .xray_contact import contact,exposure
from .xray_fit import fit,moved
from .xray_io import Source,snapshot


def compare(before,after,cams,q,out=None,tag=""):
    names = sorted(before.keys()|after.keys())
    focus = q.get("focus",names)
    if not names or not isinstance(focus,list) or not focus or not set(focus)<=set(names):
        raise ValueError("対象部品がありません")
    row = dict(views=[],hold=[],contacts=[],original_contacts=[],vertex_mm={},changes={})
    for n in names:
        if n not in before or n not in after:
            row["hold"].append("unmatched:"+n)
            continue
        a,t = before[n]
        b,u = after[n]
        if a.shape==b.shape and np.array_equal(t,u):
            row["vertex_mm"][n] = m_to_mm(np.linalg.norm(a-b,axis=1).max())
        else:
            row["vertex_mm"][n] = None
        if n in q.get("protect",[]) and row["vertex_mm"][n]!=0:
            row["hold"].append("protected:"+n)
    if not set(q.get("protect",[]))<=set(names):
        raise ValueError("保護部品がありません")
    sets = []
    for scene,key in ((before,"original_contacts"),(after,"contacts")):
        sets.append([])
        for spec in q.get("contacts",[]):
            if set(spec)!={"pair","expected"} or type(spec["pair"])!=list:
                raise ValueError("接触条件はpairとexpectedの組です")
            pair = spec["pair"]
            expected = spec["expected"]
            if len(set(pair))!=2 or len(pair)!=2 or not set(pair)<=scene.keys() or expected not in ("touch","clear"):
                raise ValueError("接触する2部品とtouch/clearを指定")
            record,points = contact(scene,pair)
            record.update(expected=expected,violation=record["state"]=="cross" or
                          (expected=="touch" and record["gap_mm"]>q.get("touch_mm",.1)))
            row[key].append(record)
            sets[-1].append((record,points))
    pairs = []
    for i,cam in enumerate(cams):
        a,b = (raster(s,names,cam) for s in (before,after))
        pairs.append((a,b))
        view,valid = difference(a,b,names)
        for scene,items,key in zip((before,after),sets,("original_exposure","exposure")):
            view[key] = [exposure(scene,cam,*item) for item in items]
        for old,new in zip(view["original_exposure"],view["exposure"]):
            new["newly_visible"] = [f for f in new["visible"] if f not in old["visible"]]
        view["index"] = i
        if out is not None:
            view["image"] = f"{tag}_v{i}.png"
            marks = [pt for e in view["exposure"] for pt in e["pixels"]]
            panel(a,b,valid,q.get("scale_mm",10),f"{tag} / V{i}",marks).save(out/view["image"])
            if q.get("maps"):
                view["map"] = f"{tag}_v{i}.npz"
                np.savez_compressed(out/view["map"],names=names,id0=a[0],id1=b[0],face0=a[1],face1=b[1],
                                    z0=a[2],z1=b[2],valid=valid,view=cam[0],proj=cam[1])
        row["views"].append(view)
    for n in focus:
        parts = [v["parts"][n] for v in row["views"]]
        if not any(p["checked"] for p in parts):
            row["hold"].append("unobserved:"+n)
        mm = max(p.get("max_mm",0.) for p in parts)
        px = max(p["outline_px"] for p in parts)
        if mm>q.get("threshold_mm",.1) or px>q.get("threshold_px",0):
            row["changes"][n] = dict(max_mm=mm,outline_px=px)
    return row,pairs


def highlights(rows,names):
    """カットと欠番をまたいで異常を結合しない。終了は異常の最後、復帰は別に記録。"""
    events = []
    for name in sorted(names):
        event = None
        for row in rows:
            f = row["frame"]
            if event and (event["cut"]!=row["cut"] or event["end"]+1!=f or row["hold"]):
                event = None
            if name not in row.get("changes",{}):
                if event:
                    event["recovery"] = f
                event = None
                continue
            if not event:
                event = dict(part=name,cut=row["cut"],start=f,rank=(),recovery=None)
                events.append(event)
            event["end"] = f
            for view in row["views"]:
                part = view["parts"][name]
                priority = [(c,e) for c,e in zip(row["contacts"],view["exposure"]) if name in c["pair"]]
                rank = (int(any(c["violation"] for c,e in priority)),sum(len(e["newly_visible"]) for c,e in priority),
                        sum(len(e["visible"]) for c,e in priority),part.get("max_mm",0.),part["outline_px"])
                if rank>event["rank"]:
                    event.update(rank=rank,worst=f,view=view["index"])
    return sorted(events,key=lambda e:(e["rank"][:3],e["end"]-e["start"],e["rank"][3:]),reverse=True)


def xray(q,root,out):
    allowed = {"reference","candidate","size","cameras","frames","focus","protect","contacts","fit",
               "scale_mm","touch_mm","threshold_mm","threshold_px","maps","all_images","rename","candidate_cameras"}
    if set(q)-allowed:
        raise ValueError("未知の項目 "+str(sorted(set(q)-allowed)))
    if any(type(q.get(k,1)) not in (int,float) or not np.isfinite(q.get(k,1)) or q.get(k,1)<0
           for k in ("scale_mm","threshold_mm","threshold_px","touch_mm")) or q.get("scale_mm")==0:
        raise ValueError("表示範囲と閾値を確認してください")
    size = q.get("size",[256,256])
    if len(size)!=2 or any(type(n)!=int or not 16<=n<=2048 for n in size):
        raise ValueError("幅と高さは16〜2048px")
    if "candidate" not in q or ("reference" not in q and (not q.get("contacts") or "fit" in q)):
        raise ValueError("基準3Dまたは接触条件が必要")
    for key in ("all_images","maps"):
        if key in q and type(q[key])!=bool:
            raise ValueError(key+" は真偽値")
    for key in ("protect","focus"):
        if key in q and (not isinstance(q[key],list) or not all(isinstance(n,str) for n in q[key])):
            raise ValueError(key+" は部品名の配列")
    cache = {}
    excluded = {}
    def source(path):
        if path not in cache:
            if len(cache)>=6:
                cache.pop(next(iter(cache)))
            cache[path] = Source(root/path)
            if cache[path].excluded:
                excluded[path] = cache[path].excluded
        return cache[path]
    ref = q.get("reference",q["candidate"])
    streams = [source(p) for p in (ref,q["candidate"])]
    length = max([len(s.times) if s.times is not None else 1 for s in streams])
    frames = q.get("frames",[dict(frame=i) for i in range(length)])
    if not isinstance(frames,list) or not frames or ("fit" in q and len(frames)!=1):
        raise ValueError("補正案の作成は1姿勢ずつ指定")
    ids = [f["frame"] for f in frames]
    if any(type(i)!=int or i<0 for i in ids) or ids!=sorted(set(ids)) or ids[-1]-ids[0]>1000000:
        raise ValueError("コマは昇順で重複なく指定")
    missing = [i for a,b in zip(ids,ids[1:]) for i in range(a+1,b)]
    holds = ["missing:"+str(i) for i in missing]
    rows,parts,available = [],set(),{}
    def inputs(item):
        f = item["frame"]
        if set(item)-{"frame","time","cut","reference","candidate","cameras","candidate_cameras","contacts"}:
            raise ValueError("未対応のコマ設定")
        if any(k in item and not (root/item[k]).is_file() for k in ("reference","candidate")):
            return "missing_source"
        sources = [source(item[k]) if k in item else s for k,s in zip(("reference","candidate"),streams)]
        if "reference" not in q:
            sources[0] = sources[1]
        if any(s.times is not None and f>=len(s.times) for s in sources):
            return "out_of_range"
        times = [float(s.times[f]) for s in sources if s.times is not None]
        if "time" in item:
            times.append(float(item["time"]))
        if times and (not np.isfinite(times).all() or max(times)-min(times)>1e-6):
            return "time_mismatch"
        specs = item.get("cameras",q.get("cameras"))
        if not specs or not isinstance(specs,list):
            raise ValueError("カメラが必要")
        if item.get("candidate_cameras",q.get("candidate_cameras",specs))!=specs:
            return "camera_mismatch"
        cams = [camera(s,size) for s in specs]
        before,raw = [s.frame(f) for s in sources]
        rename = q.get("rename",{})
        after = {rename.get(n,n):v for n,v in raw.items()}
        if len(after)!=len(raw) or not set(rename)<=raw.keys() or not all(isinstance(n,str) and n for n in after):
            raise ValueError("部品対応の重複・欠落")
        return before,after,cams,times[0] if times else None

    for item in frames:
        f = item["frame"]
        result = inputs(item)
        row = dict(frame=f,cut=item.get("cut",0))
        rows.append(row)
        if isinstance(result,str):
            row["hold"] = [result]
        else:
            before,after,cams,row["time"] = result
            available[f] = item,row
            save = len(frames)==1 or q.get("all_images")
            settings = dict(q,contacts=item.get("contacts",q.get("contacts",[])))
            measure,pairs = compare(before,after,cams,settings,out if save else None,f"f{f}")
            row.update(measure)
            for j,c in enumerate(row["contacts"]):
                exposed = any(v["exposure"][j]["newly_visible"] for v in row["views"])
                if c["violation"] or exposed:
                    for name in c["pair"]:
                        row["changes"].setdefault(name,dict(contact=True))
            parts.update(row["changes"])
            if "fit" in q:
                spec = q["fit"]
                def evaluate(trial):
                    return compare(before,trial,cams,settings)
                proposal = fit(spec,before,after,sorted(before.keys()|after.keys()),cams,row,pairs,
                               evaluate,q.get("protect",[]))
                row["proposal"] = proposal
                if proposal["accepted"]:
                    trial = moved(after,spec["part"],mm_to_m(proposal["delta_mm"]))
                    snapshot(out/"proposal.npz",trial)
                    proposal["recheck"] = compare(before,trial,cams,settings,out,"proposal")[0]
                    proposal["from_input"] = compare(after,trial,cams,settings)[0]
        holds.extend(f"{f}:{s}" for s in row["hold"])
    events = highlights(rows,parts)
    chosen = set()
    if available:
        chosen.add(min(available))
        for e in events:
            chosen.update([e["start"],e["worst"],e["recovery"]])
        for f in sorted(chosen-{None}):
            item,row = available[f]
            if "image" not in row["views"][0]:
                before,after,cams,_ = inputs(item)
                settings = dict(q,contacts=item.get("contacts",q.get("contacts",[])))
                row["views"] = compare(before,after,cams,settings,out,f"f{f}")[0]["views"]
    return dict(checked=not holds,hold=holds,frames=rows,events=events,missing=missing,excluded=excluded,
                summary=dict(frames=len(rows),measured=len(available),events=len(events),
                             images=sum("image" in v for r in rows for v in r.get("views",[]))))
