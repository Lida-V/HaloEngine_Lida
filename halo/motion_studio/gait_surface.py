# Copyright (c) 2026 Lida
"""HM05・06。最終描画に渡す位置に対し、制作網目の辺を測る。"""
import numpy as np
from ..modeling.strain import Strain,FaceProbe
from ..core.coords import m_to_mm
from ..move.audit import Surface,frame_data,MIN_EDGE


def inspect(s,p,rows):
    driven = {k:np.broadcast_to(np.ravel(v),(p.F,)) for k,v in s.base.drive(p.D).items()}
    parts,upper = {},{}
    for row in rows:
        row["strain"],row["upper_strain"] = {},{}
    for name,part in s.base.parts.items():
        if not part.W or not len(part.T) or name in getattr(s.base,"helpers",()):
            continue
        bones = [b for b in part.W if b.partition(".")[0] in
                 ("Pelvis","UpperLeg","LowerLeg","Foot","Toes")]
        cloth = any(m.role=="cloth" for m in part.mats)
        shoulders = np.zeros(len(part.V),bool)
        for b,v in part.W.items():
            if b.partition(".")[0] in ("Neck","Shoulder","UpperArm","UpperChest"):
                shoulders |= v>.05
        active = np.zeros(len(part.V),bool)
        for b in bones:
            active |= part.W[b]>.05
        if cloth:
            active |= part.V[:,2] <= s.rig.H[s.rig.i["Pelvis"],2]
        models = []
        for mask,table,key in ((active,parts,"strain"),(shoulders,upper,"upper_strain")):
            if not mask.any():
                continue
            if not models:
                sf = Surface(part,s.rig,s.scale)
            model = Strain(part,sf.faces,s.scale,MIN_EDGE,mask)
            if not len(model.edges):
                continue
            table[name] = dict(version=model.version,edges=len(model.edges),
                               drawn=int(model.shown.sum()),targets={})
            models.append((model,table[name]["targets"],key))
        if not models:
            continue
        pins = {}
        for row in rows:
            f = row["frame"]
            M,w = frame_data(s,p,p.shots[row["shot"]],f,driven)
            xyz = sf.vertices(M,w)
            for model,targets,key in models:
                row[key][name] = sample(model,targets,xyz,s.scale)
                if key=="upper_strain" and "scapula" in row:
                    follow(row,model,xyz,s.scale,shoulders,pins,p,s.rig.i["UpperChest"])
    return parts,upper


def follow(row,model,xyz,scale,mask,pins,p,chest):
    """各カット先頭で下角に最も近い表示三角形の中心を選ぶ。以後は制作面を固定。"""
    for sd in "LR":
        side = row["scapula"].get(sd)
        if not side:
            continue
        pos = side["world_m"]["bottom"]
        key = row["shot"],sd
        if key not in pins:
            visible = np.array([m.visible for m in model.part.mats])[model.part.mat]
            ids = np.flatnonzero(visible & mask[model.part.T].any(axis=1))
            if not len(ids):
                continue
            centers = xyz[model.part.T[ids]].mean(axis=1)
            tri = int(ids[np.linalg.norm(centers-pos,axis=1).argmin()])
            face = next(j for j,t in enumerate(model.refs) if tri in t)
            pins[key] = FaceProbe(model,face,scale),tri,row["frame"],float(np.linalg.norm(xyz[model.part.T[tri]].mean(axis=0)-pos))
        probe,tri,start,dist = pins[key]
        if dist>=side.get("surface",{}).get("start_distance_m",np.inf):
            continue
        point = xyz[model.part.T[tri]].mean(axis=0)
        f = row["frame"]
        basis = p.root[f,:3,:3]@p.D[chest,f]
        local = side["local_m"]["bottom"]+np.linalg.solve(basis,point-pos)*scale
        side["surface"] = dict(**probe.info,**probe.sample(xyz),triangle=tri,start=start,start_distance_m=dist,
                               local_m=local.round(8).tolist(),
                               center_m=point.astype(float).round(8).tolist(),
                               distance_mm=round(m_to_mm(np.linalg.norm(point-pos)),4))


def pinned(result,f,sd):
    hit = result["timeline"][f]["scapula"].get(sd,{}).get("surface")
    if hit and hit["max"] is not None:
        edge = hit["edges"][hit["edge_ratios"].index(hit["max"])]
        return dict(hit,edge=edge,frame=f,ratio=hit["max"],upper=True,blade=sd)


def pinned_peak(result,f,sd):
    target = pinned(result,f,sd)
    if not target:
        return f
    samples = (pinned(result,i,sd) for i in range(target["start"],len(result["timeline"])))
    return max((h for h in samples if h and h["start"]==target["start"]),key=lambda h:h["max"])["frame"]


def area(v,faces):
    a,b,c = v[faces].transpose(1,0,2)
    return float(np.linalg.norm(np.cross(b-a,c-a),axis=1).sum()/2)


def sample(model,targets,xyz,scale):
    part = model.part
    hit = model.measure(xyz)
    i = hit.pop("index")
    key = str(i)
    if key not in targets:
        target = model.selection(i)
        target["rest_m"] = (part.V[target["vertices"]]*scale).round(8).tolist()
        target["rest_area_m2"] = area(part.V,part.T[target["triangles"]])*scale**2
        target["weights"] = {str(j):{b:round(float(v[j]),6) for b,v in part.W.items() if v[j]>1e-5}
                             for j in target["edge"]}
        weld = getattr(part,"weld",None)
        target["copies"] = [[j] if weld is None else np.flatnonzero(
            np.asarray(weld)==weld[j]).tolist() for j in target["edge"]]
        targets[key] = target
    t = targets[key]
    rest = t["rest_area_m2"]
    ratio = area(xyz,part.T[t["triangles"]])/rest if rest>1e-12 else None
    return dict(hit,target=key,area_ratio=round(ratio,6) if ratio is not None else None,
                polygon_m=xyz[t["vertices"]].astype(float).round(8).tolist())


def worst(row,upper=False):
    return max(row.get("upper_strain" if upper else "strain",{}).items(),
               key=lambda item:item[1]["max"],default=(None,None))


def selection(result,f,part=None,upper=False):
    row = result["timeline"][f]
    if part is None:
        part,_ = worst(row,upper)
    if part is None:
        return None
    hit = row["upper_strain" if upper else "strain"][part]
    return dict(result["gait"]["upper_parts" if upper else "parts"][part]["targets"][hit["target"]],
                frame=f,ratio=hit["max"],polygon_m=hit["polygon_m"],upper=upper,area_ratio=hit.get("area_ratio"))


def occurrences(result,f,part=None,upper=False):
    """この面が部品内の最大として記録された区間。未記録の時刻を正常とは見なさない。"""
    selected = selection(result,f,part,upper)
    if selected is None:
        return []
    spans = []
    for i,row in enumerate(result["timeline"]):
        t = selection(result,i,selected["part"],upper)
        if t["face"]!=selected["face"]:
            continue
        if not spans or spans[-1]["end"]!=i or spans[-1]["shot"]!=row["shot"]:
            spans.append(dict(start=i,peak=i,ratio=t["ratio"],shot=row["shot"]))
        spans[-1]["end"] = i+1
        if t["ratio"]>spans[-1]["ratio"]:
            spans[-1].update(peak=i,ratio=t["ratio"])
    return spans
