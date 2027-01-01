"""前回悪化した側の羽だけを動かす。単位は胸の座標系でmm。"""
import json
import numpy as np
from ..core.glb import Glb,Writer
from ..core.coords import glb_to_world
from ..production import feathers,arc_loop,arc_scan
from ..production.execute import save


def translate(source,dest,mesh,wing,frame,mm):
    g = Glb(source)
    w = Writer()
    w.j = g.j
    w.b.write(g.bin)
    skin, = g.j["skins"]
    anim, = g.j["animations"]
    chest = mesh.bones.index("UpperChest")
    j = skin["joints"][mesh.bones.index("AP08_turn_"+wing+"_UpperChest")]
    if j not in g.j["nodes"][skin["joints"][chest]].get("children",[]):
        raise ValueError("羽の親骨が胸ではありません")
    inv = g.acc(skin["inverseBindMatrices"]).reshape(-1,4,4).transpose(0,2,1)
    ch, = [c for c in anim["channels"] if c["target"]=={"node":j,"path":"translation"}]
    track = anim["samplers"][ch["sampler"]]
    if sum(c["sampler"]==ch["sampler"] for c in anim["channels"])!=1:
        raise ValueError("羽の移動が他のチャンネルと共通です")
    data = g.acc(track["output"]).copy()
    data[frame] += inv[chest,:3,:3]@np.asarray(mm)*.001
    track["output"] = w.acc(data,"VEC3")
    w.save(dest)


def options(source,mesh,wing,f):
    # 区間両端のどちらかにだけキーを置く。両隣の半コマも変位する。
    times = np.arange(f-.5,f+2,.5)
    probe = arc_loop.Probe(source,mesh,times)
    side = feathers.WINGS.index(wing)
    section = probe.slices[2+side]
    cache = {}
    def measure(i,mm):
        key = i,tuple(mm)
        if key not in cache:
            v = probe.xyz[i].copy()
            v[section] += glb_to_world((probe.axes[i]@mm)[None])[0]*.001
            h = probe.test.run(v)
            pairs = probe.g[h["i"]]*4+probe.g[h["j"]]
            counts = np.bincount(pairs,minlength=16).reshape(4,4)
            cache[key] = counts[[0,1],2+side]
        return cache[key]
    baseline = np.array([measure(i,np.zeros(3)) for i in range(5)])
    for d in (.045,.05,.10,.15,.2,.025):
        for axis in ([1,-.25,-.55],[1,0,0],[1,0,-.5],[0,1,0],[0,-1,0],[-1,0,0],[0,0,1],[0,0,-1],
                     [1,1,0],[-1,1,0],[1,-1,0],[-1,-1,0],[1,.5,-.5],[1,0,-.75]):
            mm = np.round(d*np.array(axis),6)
            for k in (f,f+1):
                delta = []
                for i in (2*(k-f)+1,2,4*(k-f)):
                    new = measure(i,mm*(1 if i%2 else .5))
                    if new[0]==0 or (new>baseline[i]).any():
                        break
                    delta.append(int(new[1]-baseline[i,1]))
                else:
                    if delta[0]<0 and sum(delta[1:])<0:
                        yield k,mm.tolist(),delta


def differences(arcs,trial,peer,wing):
    def counts(x):
        return next(((p["coarse"]+p["inner"],p["unresolved"]) for p in x["pairs"]
                     if set(p["parts"])=={wing,peer}),(0,0))
    old = {x["frame"]:counts(x) for x in arcs["intervals"]}
    if trial["summary"]["divisions"]!=arcs["summary"]["divisions"]:
        raise ValueError("曲線の検査条件が不一致")
    changes = []
    for x in trial["intervals"]:
        i = x["frame"]
        u,v = counts(x)
        a,b = old[i]
        changes.append(dict(frame=i,confirmed=u-a,possible=u+v-a-b))
    return changes


def safe(rows):
    return all(max(x["confirmed"],x["possible"])<=0 for x in rows)


def check_pose(source,dest,mesh,wing,k,mm):
    from ..core.replay import Replay
    from ..motion_studio.pierce_fast import Faces
    after = Replay(dest)
    ticks = [k-.5,k,k+.5]
    before_mat = arc_loop.poses(source,mesh,ticks)
    after_mat = arc_loop.poses(dest,after,ticks)
    names = list(mesh.parts)
    i = names.index(wing)
    groups,tri = [],[]
    offset = 0
    for j,p in enumerate(mesh.parts.values()):
        groups.append(np.full(len(p.T),j))
        tri.append(p.T+offset)
        offset += len(p.V)
    g = np.concatenate(groups)
    allow = np.zeros((len(names),len(names)),bool)
    allow[i,:] = allow[:,i] = True
    allow[i,i] = False
    probe = Faces(np.vstack(tri),g,allow,threads=5)
    def counts(v):
        hit = probe.run(np.vstack(v))
        return np.bincount(g[hit["i"]]+g[hit["j"]]-i,minlength=len(names))
    rows = []
    for t,a,b in zip(ticks,before_mat,after_mat):
        v = [arc_loop.points(mesh,k0,t,a,slice(None)) for k0 in names]
        x = counts(v)
        moved = arc_loop.points(after,wing,t,b,slice(None))
        expected = glb_to_world((a[mesh.bones.index("UpperChest"),:,:3]@np.array(mm))[None])[0]
        err = np.linalg.norm((moved-v[i])*1000-expected*(1-abs(t-k)),axis=1).max()
        v[i] = moved
        y = counts(v)
        rows.append(dict(frame=t,error_mm=float(err),pairs=[[names[j],int(x[j]),int(y[j])]
                         for j in np.flatnonzero(x+y)]))
    return rows


def refine(source,dest,out,record,wing,k,target):
    # 16分割で改善した案だけを、同じ条件の入力と候補でさらに細かく比べる。
    fine = {}
    for label,peer in (("skin","Face.Skin"),("hair",feathers.HAIR)):
        scans = []
        for suffix,path in (("before",source),("after",dest)):
            filename = f"{label}-{suffix}.json"
            arc_scan.scan(path,out,record["cuts"],n=32,frames=[k-1,k],
                          parts=[peer,wing],filename=filename)
            scans.append(json.loads((out/filename).read_bytes()))
        rows = differences(*scans,peer,wing)
        fine[label] = rows
        if not safe(rows) or (label=="hair" and not any(x["frame"]==target and x["confirmed"]<0 for x in rows)):
            return fine,False
    return fine,True


def choose(source,surface,out,mesh,record,arcs,targets,limit=12):
    history = []
    for f,wing in targets:
        if not 1<=f<mesh.frames-2 or len(record["cuts"])!=1:
            continue
        for k,mm,delta in options(source,mesh,wing,f):
            if len(history)>=limit:
                break
            test = dict(wing=wing,target=f,key=k,mm=mm,estimate=delta,accepted=False)
            history.append(test)
            dest = out/"candidate.glb"
            translate(surface,dest,mesh,wing,k,mm)
            for label,peer in (("skin","Face.Skin"),("hair",feathers.HAIR)):
                arc_scan.scan(dest,out,record["cuts"],n=arcs["summary"]["divisions"],frames=[k-1,k],
                              parts=[peer,wing],filename="probe.json")
                rows = differences(arcs,json.loads((out/"probe.json").read_bytes()),peer,wing)
                test[label] = rows
                if not safe(rows) or (label=="hair" and not any(x["frame"]==f and x["confirmed"]<0 for x in rows)):
                    test["reason"] = label
                    break
            else:
                current = arc_scan.Replay(surface)
                poses = check_pose(surface,dest,current,wing,k,mm)
                test["poses"] = poses
                if all(row["error_mm"]<.001 and all(v<=u for _,u,v in row["pairs"])
                       and any(name=="Face.Skin" and v for name,u,v in row["pairs"]) for row in poses):
                    test["fine"],ok = refine(source,dest,out,record,wing,k,f)
                    if ok:
                        test.update(accepted=True,reason="improved")
                        save(out/"loop.json",dict(history=history,selected=test))
                        return test
                    test["reason"] = "fine"
                else:
                    test["reason"] = "pose"
            save(out/"loop.json",dict(history=history,selected=None))
    save(out/"loop.json",dict(history=history,selected=None))
    return None
