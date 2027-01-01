"""AP08。片側の区間にしわ寄せを作る前に、前後両方の姿勢で局所補正を選び直す。"""
from collections import defaultdict
from pathlib import Path
import numpy as np
from ..core.replay import Replay
from . import contact,relief
from .execute import save


class Poses:
    """生成した順に使い捨てる再生座標。整数と中間を交互に置く。"""
    def __init__(self,source,mesh,path):
        self.mesh = mesh
        self.middle = contact.midpoints(source,mesh) if mesh.frames>1 else None
        self.path = path
        self.slices = {}
        start = 0
        for k,p in mesh.parts.items():
            self.slices[k] = slice(start,start+len(p.V))
            start += len(p.V)
        self.size = start

    def at(self,i):
        return (self.middle if i%2 else self.mesh),i//2

    def xyz(self,i):
        path = self.path/f"{i}.npy"
        if not path.exists():
            m,f = self.at(i)
            data = np.vstack(list(m.vertices(f).values()))
            np.save(path,data)
            return data
        data = np.load(path,mmap_mode="r")
        if data.shape!=(self.size,3):
            raise ValueError("検査用の頂点数が合いません")
        return data

    def scene(self,i):
        a = np.asarray(self.xyz(i)).copy()
        return {k:a[s] for k,s in self.slices.items()}


def alternatives(q,area,edge):
    """面の反転を避けながら、対辺の周りの円弧と辺に沿う方向を組み合わせる。"""
    for i in range(3):
        axis = q[i-2]-q[i-1]
        axis /= max(1e-15,np.linalg.norm(axis))
        h = q[i]-q[i-1]
        h -= axis*(axis@h)
        if 0.<area<.1:
            target = h*(.101/area)
            for angle in (0,22,-22,52,-52,79,-79):
                a = np.radians(angle)
                d = target*np.cos(a)+np.cross(axis,target)*np.sin(a)-h
                for t in (0.,-.7,.7):
                    u = d+axis*(t*np.linalg.norm(d))
                    yield {i:u}
                    if not t:
                        yield {i:u*.5,i-1:-u*.5,i-2:-u*.5}
        side = q[i]-q[i-1]
        length = np.linalg.norm(side)
        if length>2.5*edge[i]:
            d = side*(1-2.49*edge[i]/length)
            normal = np.cross(side,axis)
            normal /= max(1e-15,np.linalg.norm(normal))
            for u in (normal,-normal,np.cross(side/length,normal),-np.cross(side/length,normal)):
                for amount in (.55,1.):
                    offset = u*(np.linalg.norm(d)*amount)
                    yield {i:-d*.5+offset,i-1:d*.5+offset}
            for t in (.125,.375,.625,.875):
                yield {i:-t*d,i-1:(1.-t)*d}


def guard(poses,k,neighbors):
    t = poses.mesh.parts[k].T
    tests = {}
    def check(ids,local,mask):
        for i,scene in neighbors:
            key = i,tuple(ids)
            if key not in tests:
                v = scene[k]
                near = relief.Neighborhood(scene,poses.mesh.parts,k,v[t[mask]].reshape(-1,3))
                selected = np.zeros(len(t),bool)
                selected[mask] = True
                tests[key] = near.prepare(v,t,selected,ids)
            m,f = poses.at(i)
            j,w = m.skin[k]
            mat = np.einsum("ij,ijab->iab",w[ids],m.matrices[f,j[ids],:,:3])
            from ..core.coords import glb_to_world
            delta = glb_to_world(np.einsum("ijk,ik->ij",mat,local*.5))
            if not tests[key](delta):
                return False
        return True
    return check


def propose(poses,source,out,record,*,patch=None):
    mesh = poses.mesh
    groups = defaultdict(set)
    for e in record["audit"]["after"]:
        if e["kind"] in ("stretch","collapse"):
            groups[e["frame"]].add(e["part"])
    refs = {}
    changes = defaultdict(dict)
    rows = []
    starts = {a for a,n in record["cuts"]}
    for f,names in sorted(groups.items()):
        if f in record["plan"].get("protect",[]):
            continue
        scene = poses.scene(2*f)
        neighbors = [(i,poses.scene(i)) for i in (2*f-1,2*f+1)
                     if 0<i<2*mesh.frames-1 and (i+1)//2 not in starts]
        for k in sorted(names):
            p = mesh.parts[k]
            if not p.keys:
                continue
            if k not in refs:
                refs[k] = relief.rest(p.V[p.T])
            got = relief.repair(mesh,scene,k,f,refs[k],extra=alternatives if patch is None else None,guard=guard(poses,k,neighbors),patch=patch)
            if got:
                row,key = got
                rows.append(row)
                if row["changed"]:
                    changes[k][f] = key
        print(f,sum(x["before"]-x["after"] for x in rows),flush=True)
    relief.steady(mesh,changes,record["cuts"])
    save(out/"proposals.json",rows)
    relief.export(source,out/"proposal.glb",mesh,changes)
    return changes


def run(source,out,base,mesh,record,declared,prior):
    from tempfile import TemporaryDirectory
    from . import attachments,feathers,occlusion_check,detail_views,swept_faces,sweep_review
    if mesh.frames!=record["frames"]:
        raise ValueError("動きと検査済み工程の長さが違います")
    from . import arc_scan,arc_fit
    repeat = prior.get("engine_step")=="sweep"
    iterate = repeat and "arcs" in prior
    feedback = None
    if repeat:
        arc_scan.library()
        import hashlib
        with source.open("rb") as fp:
            if hashlib.file_digest(fp,"sha256").hexdigest()!=prior["selected_sha256"]:
                raise ValueError("採用した動きが変更されています")
        if iterate:
            import json
            feedback = json.loads((source.parent/"arcs.json").read_bytes())
            frames = [i for a,n in record["cuts"] for i in range(a,a+n-1)]
            if (feedback["summary"]!=prior["arcs"] or
                [x["frame"] for x in feedback["intervals"]]!=frames):
                raise ValueError("採用版と曲線検査記録が一致しません")
    else:
        relief.verify(Path(prior["source"]),source,record)
    out.mkdir(parents=True,exist_ok=False)
    if declared:
        save(out/"contacts.json",declared)
    with TemporaryDirectory(dir=out) as temp:
        poses = Poses(source,mesh,Path(temp))
        from . import patch_fit,arc_loop
        from . import local_guard,window_fit
        local = iterate and "self_pairs" in prior["arcs"] and (source.parent/"hair-all.json").is_file()
        patch = window_fit.options if local else patch_fit.retry if iterate else arc_fit.options if repeat else None
        propose(poses,source,out,record,patch=patch)
        swept_faces.approve(poses,source,out,record)
        report = selected = None
        turned = any(b.startswith("AP08_turn_") for b in mesh.bones)
        adjust = repeat and turned and all(
            "AP08_turn_"+k+"_UpperChest" in mesh.bones for k in feathers.WINGS)
        if (not record["plan"].get("protect") and mesh.frames>1 and len(record["cuts"])==1 and
            all(k in mesh.parts for k in (feathers.HAIR,*feathers.WINGS)) and "UpperChest" in mesh.bones
            and (not turned or adjust)
            and not any(mesh.parts[k].keys for k in feathers.WINGS)):
            if local and adjust:
                selected = local_guard.adjust(source,poses,out,feedback,record)
            elif adjust and feedback is not None:
                report = arc_loop.adjust(source,poses,out,feedback,record)
            else:
                angle,back,down = (0.,.010,.006) if adjust else (15.,.003,0.)
                rows = feathers.inspect(poses,source,out,angle,back,down)
                report = dict(frames=rows,angle=angle,back_mm=back*1000,down_mm=down*1000)
        if selected is None:
            selected = arc_loop.confirm(source,poses,out,record,report)
    if repeat:
        arc_scan.scan(selected,out,record["cuts"],n=16 if iterate else 4,
                      threads=10 if iterate else 6,self_pairs=iterate)
    if (out/"loop.json").exists():
        if local:
            final = json.loads((out/"arcs.json").read_bytes())
            save(out/"hair-input.json",feedback)
            save(out/"hair-all.json",arc_loop.compare_intervals(feedback,final))
            save(out/"wing-changes.json",local_guard.changes(feedback,final))
        else:
            arc_loop.compare_all(source,out,record)
    attachments.assess(Replay(selected),out,declared)
    feathers.compare_render(source,selected,out,record)
    occlusion_check.render(selected,out)
    detail_views.orbit_check(selected,out,record.get("view_frame",mesh.frames//2))
    detail_views.render(base,out,source=selected)
    return sweep_review.publish(out,source,base,record)
