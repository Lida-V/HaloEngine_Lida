"""曲線の途中で交差が多い時刻を選び、羽の付け根を段階的に調整する。"""
import json
import numpy as np
from scipy.spatial.transform import Rotation,Slerp
from ..core.glb import Glb
from ..core.coords import glb_to_world
from ..motion_studio.pierce_fast import Faces
from .feathers import WINGS,HAIR
from .execute import save


def samples(rows,priority=()):
    # 同じ区間に偏らないよう、途中だけの交差が多い順に離れた時刻を拾う。
    scores = []
    for row in rows:
        group = [x for x in row["pairs"] if HAIR in x["parts"] and any(k in x["parts"] for k in WINGS)
                 and x.get("witness") and x["inner"]]
        if group:
            peak = max(group,key=lambda x:x["inner"])
            scores.append((row["frame"] in priority,sum(x["inner"] for x in group),peak["witness"][2]))
    times = []
    for urgent,_,t in sorted(scores,reverse=True):
        if urgent or all(abs(t-u)>4 for u in times):
            times.append(t)
        if len(times)==4:
            break
    return times


def poses(source,m,times):
    g = Glb(source)
    skin, = g.j["skins"]
    anim, = g.j["animations"]
    nodes,joints = g.j["nodes"],skin["joints"]
    parent = {c:j for j in joints for c in nodes[j].get("children",[])}
    tracks = {(c["target"]["node"],c["target"]["path"]):
              g.acc(anim["samplers"][c["sampler"]]["output"]).reshape(m.frames,-1) for c in anim["channels"]}
    world = {}
    ticks = np.arange(m.frames)
    for j in joints:
        local = np.tile(np.eye(4),(len(times),1,1))
        local[:,:3,:3] = Slerp(ticks,Rotation.from_quat(tracks[j,"rotation"]))(times).as_matrix()
        if (j,"translation") in tracks:
            local[:,:3,3] = np.stack([np.interp(times,ticks,a) for a in tracks[j,"translation"].T],1)
        else:
            local[:,:3,3] = nodes[j]["translation"]
        world[j] = world[parent[j]]@local if j in parent else local
    inv = g.acc(skin["inverseBindMatrices"]).reshape(-1,4,4).transpose(0,2,1)
    return (np.stack([world[j] for j in joints],1)@inv)[:,:,:3]


def points(m,k,t,mat,ids):
    p = m.parts[k]
    f = int(t)
    u = t-f
    v = p.V[ids].astype(float)
    for key,w in zip(p.keys.values(),(1-u)*m.weights[k][f].astype(float)+u*m.weights[k][min(f+1,m.frames-1)]):
        if w:
            v += key[ids].astype(float)*w
    joint,weight = m.skin[k]
    a = (mat[joint[ids]]*weight[ids,:,None,None]).sum(1)
    return glb_to_world(np.einsum("vij,vj->vi",a[:,:,:3],v)+a[:,:,3])


class Probe:
    def __init__(self,source,m,times):
        self.times = times
        names = ["Face.Skin",HAIR,*WINGS]
        matrices = poses(source,m,times)
        self.axes = matrices[:,m.bones.index("UpperChest"),:,:3]
        self.xyz = []
        self.slices = []
        groups,tri = [],[]
        offset = 0
        for i,k in enumerate(names):
            p = m.parts[k]
            tri.append(p.T+offset)
            groups.append(np.full(len(p.T),i,np.int32))
            self.slices.append(slice(offset,offset+len(p.V)))
            offset += len(p.V)
        for t,mat in zip(times,matrices):
            self.xyz.append(np.vstack([points(m,k,t,mat,slice(None)) for k in names]))
        self.g = np.concatenate(groups)
        mask = np.maximum.outer(np.arange(4),np.arange(4))>=2
        self.test = Faces(np.vstack(tri),self.g,mask&~np.eye(4,dtype=bool),threads=5)
        self.cache = {}
        self.roots = []
        for k in WINGS:
            j,w = m.skin[k]
            anchor = m.bones.index("AP08_turn_"+k+"_UpperChest")
            keep = (w*(j==anchor)).sum(1)>.999
            root = m.parts[k].V[keep].mean(0)
            self.roots.append(glb_to_world(matrices[:,anchor,:,:3]@root+matrices[:,anchor,:,3]))

    def measure(self,step):
        if step not in self.cache:
            spread,back,down,tilt = step
            rows = []
            for index,(xyz,rot) in enumerate(zip(self.xyz,self.axes)):
                v = xyz.copy()
                for section,sign,roots in zip(self.slices[-2:],(1,-1),self.roots):
                    axis = glb_to_world(rot[:,0][None])[0]
                    spin = Rotation.from_rotvec(axis*np.deg2rad(tilt))
                    v[section] = roots[index]+spin.apply(xyz[section]-roots[index])
                    v[section] += glb_to_world((rot@np.array([sign*spread,-down,-back]))[None])[0]*.001
                h = self.test.run(v)
                a = np.bincount(self.g[h["i"]]*4+self.g[h["j"]],minlength=16).reshape(4,4)
                rows.append([*a[0,2:].tolist(),*a[1,2:].tolist(),int(a[2,3])])
            self.cache[step] = rows
        return np.array(self.cache[step])


def search(probe):
    # 現在値から小さく動かし、途中交差の多い各時刻で両羽の重なりを再計測する。
    step = (0,0,0,0)
    base = probe.measure(step)
    best = base
    history = []
    for turn in range(5):
        options = [(0,4,5,-5),(6,4,5,-5)] if turn==0 else [
            (step[0],step[1],step[2],step[3]+d) for d in (-5,-2,2)]
        for trial in options:
            if not -15<=trial[-1]<=0 or trial in probe.cache:
                continue
            row = probe.measure(trial)
            accepted = bool((row[:,:2]>0).all() and (row[:,:2].sum(1)<=base[:,:2].sum(1)).all()
                            and (row[:,4]<=base[:,4]).all()
                            and (row[:,2:4].sum(1)<best[:,2:4].sum(1)).all())
            history.append(dict(step=trial,counts=row.tolist(),accepted=accepted))
            if accepted:
                step,best = trial,row
                break
        else:
            break
    return dict(times=probe.times,initial=base.tolist(),history=history,step=step)


def fine_tune(source,poses,out,report):
    """少数の整数コマだけで髪との交差が増えた場合、両側の半コマも含めて微調整。"""
    from . import feathers
    groups = feathers.totals(report)
    bad = groups["frames"].get("hair",{}).get("worse",[])
    if (not 1<=len(bad)<=4 or any(n["detached"] or (n["worse"] and (k!="hair" or key!="frames"))
            for key,data in groups.items() for k,n in data.items())):
        return report
    if any(f==0 or f>=poses.mesh.frames-1 for f in bad):
        return report
    save(out/"pretrim.json",report)
    for mm in (-.05,.05,-.1,.1,-.2,.2):
        pulse = [0.]*poses.mesh.frames
        for f in bad:
            pulse[int(f)] = mm*.001
        feathers.inspect(poses,source,out,report["angle"],report["back_mm"]*.001,report["down_mm"]*.001,
                         spread=report["spread_mm"]*.001,tilt=report["tilt"],pulse=pulse,previous=report)
        revised = json.loads((out/"feathers.json").read_bytes())
        if not any(x["worse"] or x["detached"] for g in feathers.totals(revised).values() for x in g.values()):
            return revised
    save(out/"feathers.json",report)
    return report


def adjust(source,poses,out,arcs,record):
    from . import feathers
    # 前回の修正で悪化した区間は、交差数の多い区間より先に戻って確認する。
    prior = source.parent/"hair-all.json"
    priority = []
    if prior.exists():
        previous = json.loads(prior.read_bytes())
        if [x["frame"] for x in previous["intervals"]]!=[x["frame"] for x in arcs["intervals"]]:
            raise ValueError("羽の比較と曲線の区間が一致しません")
        priority = previous["worse"]
    times = samples(arcs["intervals"],priority)
    if not times:
        return None
    probe = Probe(source,poses.mesh,times)
    result = search(probe)
    result["priority"] = priority
    del probe
    save(out/"loop.json",result)
    # 全身で失敗したら直前の案に戻す。傾きで途中交差が増えたら移動だけの案も試す。
    pending = [x for x in reversed(result["history"]) if x["accepted"]]
    for item in pending+[{"step":step} for step in [(0,4,3,0),(0,6,6,0),(12,4,4,0)]]:
        spread,back,down,tilt = item["step"]
        if "accepted" not in item:
            result["history"].append(item)
            item["accepted"] = False
        feathers.inspect(poses,source,out,0.,back*.001,down*.001,spread=spread*.001,tilt=tilt)
        report = json.loads((out/"feathers.json").read_bytes())
        totals = feathers.totals(report)
        item["whole"] = totals
        save(out/"loop.json",result)
        revised = fine_tune(source,poses,out,report)
        if revised is not report:
            report = revised
            totals = feathers.totals(report)
            item = dict(step=item["step"],whole=totals,accepted=False,pulse=report["pulse"])
            result["history"].append(item)
            save(out/"loop.json",result)
        if (any(x["worse"] or x["detached"] for group in totals.values() for x in group.values())
            or not all("hair" in g and g["hair"]["after"]<g["hair"]["before"] for g in totals.values())):
            continue
        item["audit"] = audit(source,out/"turned.glb",out,record,result)
        save(out/"loop.json",result)
        if item["audit"]["improved"]:
            item["accepted"] = True
            result["step"] = item["step"]
            result["trim_frames"] = np.flatnonzero(report.get("pulse",[])).tolist()
            save(out/"loop.json",result)
            return report
    return None


def audit(source,motion,out,record,result):
    """同じ時刻と同じ分割数で、羽と髪の組を両版の曲線上で数え直す。"""
    from . import arc_scan
    frames = sorted({int(t) for t in result["times"]})
    totals = []
    for k,path in (("prior",source),("trial",motion)):
        file = "curve-"+k+".json"
        arc_scan.scan(path,out,record["cuts"],n=16,frames=frames,filename=file,parts=[HAIR,*WINGS])
        rows = json.loads((out/file).read_bytes())["intervals"]
        counts = {key:sum(p[key] for x in rows for p in x["pairs"] if HAIR in p["parts"])
                  for key in ("coarse","inner","unresolved")}
        totals.append(counts)
    def hits(x):
        return x["inner"]+x["coarse"]
    return dict(frames=frames,before=totals[0],after=totals[1],
                improved=hits(totals[1])<hits(totals[0]) and
                         hits(totals[1])+totals[1]["unresolved"]<hits(totals[0])+totals[0]["unresolved"])


def confirm(source,poses,out,record,report):
    """採用候補のGLBを読み戻し、計画時に交差が多かった時刻で再判定する。"""
    from ..core.replay import Replay
    from . import feathers
    motion = feathers.combine(poses,out,record,report)
    path = out/"loop.json"
    if not path.exists():
        return motion
    result = json.loads(path.read_bytes())
    result["selected"] = None
    if json.loads((out/"combined.json").read_bytes())["accepted"]:
        base = np.asarray(result["initial"])
        test = Probe(motion,Replay(motion),result["times"])
        counts = test.measure((0,0,0,0))
        result["reloaded"] = counts.tolist()
        if ((counts[:,:2]>0).all() and (counts[:,:2].sum(1)<=base[:,:2].sum(1)).all()
                and (counts[:,4]<=base[:,4]).all()
                and (counts[:,2:4].sum(1)<base[:,2:4].sum(1)).all()):
            result["audit"] = audit(source,motion,out,record,result)
            if result["audit"]["improved"]:
                result["selected"] = [report["spread_mm"],report["back_mm"],report["down_mm"],report["tilt"]]
            else:
                motion = feathers.combine(poses,out,record,None)
        else:
            motion = feathers.combine(poses,out,record,None)
    save(path,result)
    return motion


def compare_intervals(before,after):
    def hair(row):
        relevant = [p for p in row["pairs"] if HAIR in p["parts"] and any(k in p["parts"] for k in WINGS)]
        return {key:sum(p[key] for p in relevant) for key in ("coarse","inner","unresolved")}
    def total(rows):
        return {k:sum(row[k] for row in rows) for k in ("coarse","inner","unresolved")}
    if before["summary"]["divisions"]!=after["summary"]["divisions"]:
        raise ValueError("比較する分割数が異なります")
    frames = [x["frame"] for x in before["intervals"]]
    if frames!=[x["frame"] for x in after["intervals"]]:
        raise ValueError("比較する時刻が異なります")
    a,b = ([hair(x) for x in data["intervals"]] for data in (before,after))
    worse = [i for i,x,y in zip(frames,a,b) if x["coarse"]+x["inner"]<y["coarse"]+y["inner"]]
    return dict(before=total(a),after=total(b),worse=worse,
                intervals=[dict(frame=i,before=x,after=y) for i,x,y in zip(frames,a,b)])


def compare_all(source,out,record):
    from . import arc_scan
    after = json.loads((out/"arcs.json").read_bytes())
    arc_scan.scan(source,out,record["cuts"],n=after["summary"]["divisions"],
                  filename="hair-input.json",parts=[HAIR,*WINGS])
    before = json.loads((out/"hair-input.json").read_bytes())
    save(out/"hair-all.json",compare_intervals(before,after))
