"""背中の羽の付け根を残し、髪から離す加算キーを比較する。"""
from copy import copy
import numpy as np

from ..core.glb import Glb, Writer
from ..core.replay import Replay
from ..motion_studio.pierce_fast import Faces
from . import relief
from .execute import save

HAIR = "Halo_Hair"
WINGS = ("背中の羽.L","背中の羽.R")


def offsets(mesh,spread,back):
    keys = {}
    chest = mesh.bones.index("UpperChest")
    for k,sign in zip(WINGS,(1,-1)):
        p = mesh.parts[k]
        j,w = mesh.skin[k]
        fixed = (w*(j==chest)).sum(1)>.999
        if not fixed.any() or p.keys:
            raise ValueError("背中の羽の固定位置か既存のモーフを確認してください")
        depth = -p.V[:,2]
        start = depth[fixed].max()+.007
        t = np.clip((depth-start)/.065,0,1)
        keys[k] = np.outer(t,[spread*sign,0.,-back]).astype(np.float32)
    return keys


def export(source,dest,keys):
    g = Glb(source)
    w = Writer()
    w.j = g.j
    w.b.write(g.bin)
    anim, = w.j["animations"]
    time = anim["samplers"][0]["input"]
    n = len(g.acc(time))
    done = set()
    for i,node in enumerate(w.j["nodes"]):
        if "mesh" not in node:
            continue
        part = w.j["meshes"][node["mesh"]]
        k = part["name"]
        if k not in keys:
            continue
        if "weights" in node or any(p.get("targets") for p in part["primitives"]):
            raise ValueError("既存の羽の変形があるため保留")
        seq = keys[k] if keys[k].ndim==3 else keys[k][None]
        names = ["AP08_clearance" if len(seq)==1 else f"AP08_rotate_{i}" for i in range(len(seq))]
        part.setdefault("extras",{})["targetNames"] = names
        part["weights"] = [0.]*len(seq)
        acc = [{"POSITION":w.sparse(key)} for key in seq]
        for p in part["primitives"]:
            p["targets"] = acc
        weights = np.ones((n,1),np.float32) if len(seq)==1 else np.eye(n,dtype=np.float32)
        one = w.acc(weights.ravel(),"SCALAR")
        anim["channels"].append(dict(sampler=len(anim["samplers"]),target=dict(node=i,path="weights")))
        anim["samplers"].append(dict(input=time,output=one,interpolation="LINEAR"))
        done.add(k)
    if done!=set(keys):
        raise ValueError("羽が見つかりません")
    w.save(dest)


def candidates(mesh,frame):
    m = copy(mesh)
    m.parts = {k:mesh.parts[k] for k in (HAIR,*WINGS)}
    tris,groups,offset = [],[],0
    for i,p in enumerate(m.parts.values()):
        tris.append(p.T+offset)
        groups.extend([i>0]*len(p.T))
        offset += len(p.V)
    probe = Faces(np.vstack(tris),groups,[[False,True],[True,False]],threads=4)
    trials = []
    hair = m.vertices(frame)[HAIR]
    for dx,dz in ((0.,0.),(.06,0.),(0.,.06),(.045,.045),(.025,.075)):
        changes = offsets(mesh,dx,dz)
        m.parts = {k:copy(mesh.parts[k]) for k in WINGS}
        for k,p in m.parts.items():
            p.V = p.V+changes[k]
        hit = probe.run(np.vstack([hair,*m.vertices(frame).values()]))
        trials.append(dict(spread=dx,back=dz,contacts=len(hit["i"]),length_m=float(hit["length"].sum())))
    return trials


def trial(source,out,record):
    mesh = Replay(source)
    if not all(k in mesh.parts for k in (HAIR,*WINGS)) or record["plan"].get("protect"):
        return
    if "UpperChest" not in mesh.bones or any(mesh.parts[k].keys for k in WINGS):
        return
    for k in WINGS:
        j,w = mesh.skin[k]
        if not np.any((w*(j==mesh.bones.index("UpperChest"))).sum(1)>.999):
            return
    frame = record.get("view_frame",mesh.frames//2)
    trials = candidates(mesh,frame)
    best = min(trials,key=lambda t:t["length_m"])
    save(out/"directions.json",dict(frame=frame,options=trials,best=best))
    if best is trials[0]:
        return
    keys = offsets(mesh,best["spread"],best["back"])
    dest = out/"wings-trial.glb"
    export(source,dest,keys)
    check = Replay(dest)
    mesh.parts = {k:mesh.parts[k] for k in WINGS}
    check.parts = {k:check.parts[k] for k in WINGS}
    refs = {k:relief.rest(p.V[p.T]) for k,p in mesh.parts.items()}
    for k,p in mesh.parts.items():
        if (not np.array_equal(p.V,check.parts[k].V) or not np.array_equal(p.T,check.parts[k].T)
            or not np.array_equal(keys[k],check.parts[k].keys["AP08_clearance"])
            or not (check.weights[k]==1.).all()):
            raise ValueError("羽のキーの再読込が一致しません")
    history = []
    for f in range(mesh.frames):
        a,b = mesh.vertices(f),check.vertices(f)
        for k,p in mesh.parts.items():
            n,x,y = relief.measure(a[k][p.T],refs[k])
            u,s,t = relief.measure(b[k][p.T],refs[k])
            history.append(dict(frame=f,part=k,before=relief.count(x,y),after=relief.count(s,t),
                                worse=bool(relief.worsening(x,y,s,t)),flipped=int(((n*u).sum(1)<=0).sum())))
    save(out/"wing-shape.json",history)
    return dest


def pivot(source,out,angle=12.):
    """肩の縦軸と平行な軸でスキニング後に回し、各コマで逆変換する。"""
    from scipy.spatial.transform import Rotation
    from ..core.coords import glb_to_world,world_to_glb
    m = Replay(source)
    chest = m.bones.index("UpperChest")
    m.parts = {k:m.parts[k] for k in WINGS}
    keys = {k:np.zeros((m.frames,*p.V.shape),np.float32) for k,p in m.parts.items()}
    pins = {}
    for k in WINGS:
        j,w = m.skin[k]
        pins[k] = (w*(j==chest)).sum(1)>.999
        if not pins[k].any():
            raise ValueError("回転中心を決められません")
    for f in range(m.frames):
        v = m.vertices(f)
        axis = glb_to_world(m.matrices[f,chest,:,1])
        axis /= np.linalg.norm(axis)
        for k,s in zip(WINGS,(1,-1)):
            anchor = v[k][pins[k]].mean(0)
            q = v[k]-anchor
            delta = Rotation.from_rotvec(axis*np.radians(angle)*s).apply(q)-q
            j,w = m.skin[k]
            a = np.einsum("ij,ijab->iab",w,m.matrices[f,j,:,:3])
            keys[k][f] = np.linalg.solve(a,world_to_glb(delta)[...,None])[...,0]
    dest = out/"wings-rotate.glb"
    export(source,dest,keys)
    check = Replay(dest)
    check.parts = {k:check.parts[k] for k in WINGS}
    rows = []
    for f in range(m.frames):
        v,u = m.vertices(f),check.vertices(f)
        for k,p in m.parts.items():
            edge = lambda x: np.linalg.norm(x[p.T]-x[np.roll(p.T,1,axis=1)],axis=2)
            ref = relief.rest(p.V[p.T])
            _,a,b = relief.measure(v[k][p.T],ref)
            _,c,d = relief.measure(u[k][p.T],ref)
            rows.append(dict(frame=f,part=k,edge_error_mm=float(np.max(abs(edge(v[k])-edge(u[k])))*1000),
                             anchor_mm=float(np.linalg.norm((v[k]-u[k])[pins[k]],axis=1).max()*1000),
                             worse=bool(relief.worsening(a,b,c,d))))
    save(out/"rotation.json",dict(degrees=angle,checks=rows))
    return dest


def wing_scan(source,out):
    from .full_cross import Index
    m = Replay(source)
    index = Index(m)
    groups = np.isin(index.part,[index.names.index(k) for k in WINGS])
    probe = Faces(index.tri,groups,[[False,True],[True,True]],threads=4)
    rows = []
    for f in range(m.frames):
        hit = probe.run(np.vstack(list(m.vertices(f).values())))
        row = index.row(hit,np.empty(0,np.int64),f)
        rows.append(dict(frame=f,pairs=[q[:3] for q in row["pairs"]]))
        print(f,row["total"],flush=True)
    save(out/"rotation-scan.json",rows)
    return rows


def views(out,record):
    from PIL import Image,ImageDraw
    from .. import spec
    from ..core.render import Renderer,orbit,perspective
    sky = dict(spec.normalize({})["world"]["sky"],top="#d2dfe9",horizon="#ecf1f6",clouds=0.,stars=0.)
    engine = Renderer()
    look = spec.normalize({})["look"]
    frame = record.get("view_frame",record["frames"]//2)
    sheet = Image.new("RGB",(5*320,3*320),"white")
    for j,(file,label) in enumerate((("motion","Selected"),("wings-trial","Shift"),("wings-rotate","Rotation"))):
        mesh = Replay(out/(file+".glb"))
        v = mesh.vertices(frame)
        engine.clear()
        for k,x in v.items():
            engine.add(mesh.parts[k],V=x)
        head = np.mean([v["L1 | Sclera."+s].mean(0) for s in "RL"],axis=0)
        for i,yaw in enumerate((0,90,135,180,225)):
            _,view = orbit(head-[0.,-.13,.28],yaw,0,2.1)
            im = engine.frame(view,perspective(35,1),sky,dict(look,preset="toon" if i!=4 else "clay"),
                              (320,320),head=head,vignette=0.).copy()
            tile = Image.fromarray(np.asarray(im)[:,:,:3])
            ImageDraw.Draw(tile).text((7,8),f"{label} / {yaw} deg",fill="#142c42")
            sheet.paste(tile,(i*320,j*320))
    sheet.save(out/"wings.png")


def compare(base,trial,checks):
    def counts(row):
        totals = np.zeros(3,dtype=np.int64)
        for a,b,n,*_ in row["pairs"]:
            if a in WINGS or b in WINGS:
                totals[0 if HAIR in (a,b) else 1 if a==b else 2] += n
        return totals
    if not base or len(checks)!=len(base)*len(WINGS):
        raise ValueError("羽の形状検査が不足しています")
    for i,(a,b) in enumerate(zip(base,trial,strict=True)):
        if a["frame"]!=i or b["frame"]!=i:
            raise ValueError("羽を比較する時刻が不一致です")
    old,new = (np.stack([counts(x) for x in rows]) for rows in (base,trial))
    labels = ("hair","self","others")
    worse = [k for i,k in enumerate(labels) if (new[:,i]>old[:,i]).any()]
    if any(q["worse"] or q.get("flipped") for q in checks):
        worse.append("shape")
    return dict(before=dict(zip(labels,old.sum(0).tolist())),after=dict(zip(labels,new.sum(0).tolist())),
                increased_in_frames=dict(zip(labels,(new>old).sum(0).tolist())),
                blocked=worse,selected=False)
