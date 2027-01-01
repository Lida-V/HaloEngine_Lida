"""胸の下に羽専用の回転を挿入し、各羽の全頂点を同じ剛体変換で運ぶ。"""
from copy import deepcopy
import numpy as np
from scipy.spatial.transform import Rotation
from ..core.glb import Glb,Writer
from ..core.replay import Replay
from ..core.coords import glb_to_world,world_to_glb
from ..motion_studio.pierce_fast import Faces
from .contact import midpoints
from .wing_clearance import HAIR,WINGS
from .execute import save


def rotate(source,dest,mesh,angle=15.,back=.003,down=0.,*,spread=0.,tilt=0.,pulse=None):
    """元のジョイントやスキンの重みを保ち、羽だけに同じ親の変換を挟む。"""
    g = Glb(source)
    w = Writer()
    w.j = g.j
    w.b.write(g.bin)
    nodes = w.j["nodes"]
    anim, = w.j["animations"]
    skin, = w.j["skins"]
    joints = skin["joints"]
    inv = g.acc(skin["inverseBindMatrices"]).reshape(-1,4,4).transpose(0,2,1)
    binds = list(inv)
    index = {node:i for i,node in enumerate(joints)}
    parent = {c:i for i in joints for c in nodes[i].get("children",[])}
    chest = mesh.bones.index("UpperChest")
    root = joints[chest]
    channels = list(anim["channels"])
    time = anim["samplers"][0]["input"]
    transforms = {}
    for k,sign in zip(WINGS,(1,-1)):
        p = mesh.parts[k]
        j,weight = mesh.skin[k]
        label = "AP08_turn_"+k+"_UpperChest"
        anchor = mesh.bones.index(label) if label in mesh.bones else chest
        fixed = (weight*(j==anchor)).sum(1)>.999
        if not fixed.any() or p.keys:
            raise ValueError("羽の付け根かモーフを確認してください")
        origin = p.V[fixed].mean(0)
        if anchor!=chest:
            # 既存の親骨に合成してスキンとジョイントの数を維持する。
            old = np.eye(4)
            node = joints[anchor]
            if parent.get(node)!=root:
                raise ValueError("羽の親骨を確認してください")
            tracks = {}
            for ch in channels:
                if ch["target"]["node"]==node:
                    sampler = anim["samplers"][ch["sampler"]]
                    values = g.acc(sampler["output"])
                    if ch['target']['path']!='translation' and not np.all(values==values[0]):
                        raise ValueError("羽の付け根を演技中に動かす場合は別途検査が必要です")
                    tracks[ch["target"]["path"]] = (sampler,values[0],values)
            if not any((angle,tilt,spread,back,down)) and pulse is not None:
                # 無変更区間は元の回転・移動を丸め直さない。
                data = tracks["translation"][2].astype(float).copy()
                data -= np.asarray(pulse)[:,None]*inv[chest,:3,2]
                tracks["translation"][0]["output"] = w.acc(data.astype(np.float32),"VEC3")
                transforms[k] = np.eye(4)
                continue
            old[:3,:3] = Rotation.from_quat(tracks["rotation"][1]).as_matrix()
            old[:3,3] = tracks["translation"][1]
            rest = np.linalg.inv(inv[chest])@old@inv[chest]
            origin = rest[:3,:3]@origin+rest[:3,3]
        change = np.eye(4)
        change[:3,:3] = Rotation.from_euler("yx",[sign*angle,tilt],degrees=True).as_matrix()
        change[:3,3] = origin-change[:3,:3]@origin-[-sign*spread,down,back]
        transforms[k] = change
        local = inv[chest]@change@np.linalg.inv(inv[chest])
        if anchor!=chest:
            drift = (tracks['translation'][2].astype(float)-old[:3,3])@local[:3,:3].T
            local = local@old
            for key,value in (("rotation",Rotation.from_matrix(local[:3,:3]).as_quat()),("translation",local[:3,3])):
                data = np.tile(value,(mesh.frames,1))
                if key=="translation":
                    data += drift
                    if pulse is not None:
                        data -= np.asarray(pulse)[:,None]*inv[chest,:3,2]
                tracks[key][0]["output"] = w.acc(data.astype(np.float32),"VEC"+str(len(value)))
            continue
        branch = {root}
        for ji in np.unique(j[weight>0]):
            node = joints[ji]
            while node not in branch:
                branch.add(node)
                if node not in parent:
                    raise ValueError("羽の骨が胸の子孫ではありません")
                node = parent[node]
        mapping = {}
        for old in sorted(branch,key=index.get):
            node = deepcopy(nodes[old])
            node.pop("children",None)
            node["name"] = "AP08_turn_"+k+"_"+node["name"]
            new = len(nodes)
            nodes.append(node)
            mapping[old] = new
            index[new] = len(joints)
            joints.append(new)
            binds.append(inv[index[old]])
            if old==root:
                nodes[root].setdefault("children",[]).append(new)
                # 既定姿勢は元のまま。クリップ中だけ定数の変換を有効にする。
                node.pop("matrix",None)
                node["translation"] = [0.,0.,0.]
                node["rotation"] = [0.,0.,0.,1.]
                for key,value in (("rotation",Rotation.from_matrix(local[:3,:3]).as_quat()),
                                  ("translation",local[:3,3])):
                    data = np.tile(value.astype(np.float32),(mesh.frames,1))
                    acc = w.acc(data,"VEC"+str(len(value)))
                    anim["channels"].append(dict(sampler=len(anim["samplers"]),target=dict(node=new,path=key)))
                    anim["samplers"].append(dict(input=time,output=acc,interpolation="LINEAR"))
            else:
                nodes[mapping[parent[old]]].setdefault("children",[]).append(new)
                for ch in channels:
                    if ch["target"]["node"]==old:
                        item = deepcopy(ch)
                        item["target"]["node"] = new
                        anim["channels"].append(item)
        reverse = np.full(len(mesh.bones),index[mapping[root]],np.uint16)
        for orig,new in mapping.items():
            reverse[index[orig]] = index[new]
        acc = w.acc(reverse[j],"VEC4",target=34962)
        part, = [p for p in w.j["meshes"] if p["name"]==k]
        for primitive in part["primitives"]:
            primitive["attributes"]["JOINTS_0"] = acc
    skin["inverseBindMatrices"] = w.acc(np.stack(binds).transpose(0,2,1).reshape(-1,16).astype(np.float32),"MAT4")
    w.save(dest)
    return transforms


def inspect(poses,source,out,angle=15.,back=.003,down=0.,*,spread=0.,tilt=0.,pulse=None,previous=None):
    mesh = poses.mesh
    dest = out/"turned.glb"
    transforms = rotate(source,dest,mesh,angle,back,down,spread=spread,tilt=tilt,pulse=pulse)
    after = Replay(dest)
    mid = midpoints(dest,after)
    for a,b in ((mesh,after),(poses.middle,mid)):
        keep = [i for i,k in enumerate(mesh.bones) if not k.startswith("AP08_turn_")]
        if not np.array_equal(a.matrices[:,keep],b.matrices[:,keep]):
            raise ValueError("元の関節が変わりました")
        b.parts = {k:b.parts[k] for k in WINGS}
    groups,tri = [],[]
    order = list(mesh.parts)
    for k,p in mesh.parts.items():
        tri.append(p.T+poses.slices[k].start)
        groups.append(np.full(len(p.T),order.index(k),np.int32))
    g = np.concatenate(groups)
    wing = np.isin(order,WINGS)
    allow = (wing[:,None]|wing[None,:])&~np.eye(len(order),dtype=bool)
    probe = Faces(np.vstack(tri),g,allow,threads=5)
    def hits(x):
        h = probe.run(x)
        code = g[h["i"]]*len(order)+g[h["j"]]
        return np.bincount(code,minlength=len(order)**2).reshape(len(order),-1)
    hist = []
    chest = mesh.bones.index("UpperChest")
    for i in range(mesh.frames*2-1):
        m,f = poses.at(i)
        offset = 0.
        if pulse is not None:
            offset = (pulse[i//2]+pulse[(i+1)//2])*.5
        if previous is not None and not offset:
            hist.append(previous["frames"][i])
            continue
        v = poses.xyz(i)
        u = np.array(v)
        changed = (mid if i%2 else after).vertices(f)
        error = 0.
        H = np.eye(4)
        H[:3] = m.matrices[f,chest]
        for k in WINGS:
            section = poses.slices[k]
            change = transforms[k].copy()
            change[2,3] -= offset
            rigid = H@change@np.linalg.inv(H)
            expected = glb_to_world(world_to_glb(v[section])@rigid[:3,:3].T+rigid[:3,3])
            error = max(error,float(np.linalg.norm(expected-changed[k],axis=1).max()*1000))
            u[section] = changed[k]
        if error>.001:
            raise ValueError(f"羽の剛体変換が不一致 {i} {error}")
        a,b = hits(v),hits(u)
        rows = []
        for x,y in zip(*np.where((a+b)>0)):
            rows.append([order[x],order[y],int(a[x,y]),int(b[x,y])])
        hist.append(dict(frame=i*.5,error_mm=error,pairs=rows))
        if previous is None:
            save(out/"feathers.json",dict(angle=angle,back_mm=back*1000,down_mm=down*1000,spread_mm=spread*1000,tilt=tilt,frames=hist))
        print(i,error,rows,flush=True)
    if pulse is not None:
        save(out/"feathers.json",dict(angle=angle,back_mm=back*1000,down_mm=down*1000,
                                        spread_mm=spread*1000,tilt=tilt,frames=hist,pulse=pulse))
    return hist


def totals(report):
    frames = report["frames"]
    stats = {}
    for name,items in (("frames",frames[::2]),("midpoints",frames[1::2])):
        groups = {}
        for row in items:
            counts = {}
            for a,b,old,new in row["pairs"]:
                label = "hair" if HAIR in (a,b) else "body" if "Face.Skin" in (a,b) else "|".join((a,b))
                n = counts.setdefault(label,[0,0])
                n[0] += old
                n[1] += new
            for label,(before,after) in counts.items():
                total = groups.setdefault(label,dict(before=0,after=0,worse=[],detached=[]))
                total["before"] += before
                total["after"] += after
                if before<after:
                    total["worse"].append(row["frame"])
            for wing in WINGS:
                if not any(wing in (a,b) and "Face.Skin" in (a,b) and q>0 for a,b,p,q in row["pairs"]):
                    groups.setdefault("body",dict(before=0,after=0,worse=[],detached=[]))["detached"].append(row["frame"])
        stats[name] = groups
    return stats


def compatible(poses,combined,record):
    """合成後に羽と補正した面が重ならないことを移動範囲と分離軸で確認。"""
    from ..geo import events
    from .swept_faces import subset
    m = poses.mesh
    obj = Replay(combined)
    mid = midpoints(combined,obj) if m.frames>1 else None
    for k in m.parts:
        if k not in WINGS and any(not np.array_equal(x,y) for x,y in zip(m.skin[k],obj.skin[k])):
            raise ValueError("羽以外のスキンが変化")
    ids,oldtri = [],[]
    for k,p in m.parts.items():
        extra = list(obj.parts[k].keys.values())[len(p.keys):]
        if extra:
            touched = np.logical_or.reduce([np.any(x!=0,1) for x in extra])
            faces = p.T[touched[p.T].any(1)]
            ids.append((k,np.unique(faces)))
            oldtri.append(faces+poses.slices[k].start)
    if not oldtri:
        return True
    t = np.vstack(oldtri)
    small = [(poses.slices[k].start+u,subset(obj,k,u),subset(mid,k,u) if mid else None) for k,u in ids]
    for o in (obj,mid):
        if o:
            o.parts = {k:o.parts[k] for k in WINGS}
    starts = {a*2 for a,n in record["cuts"]}
    for i in range(m.frames*2-1):
        if i%2 and i+1 in starts:
            continue
        v = np.array(poses.xyz(i))
        for g,part,half in small:
            v[g] = next(iter((half if i%2 else part).vertices(i//2).values()))
        x = v[t]
        y = (mid if i%2 else obj).vertices(i//2)
        if i in starts:
            prior,last = x,y
        shift = (x-prior).mean((0,1))
        a,b = events.bounds(prior,x-shift)
        for k in WINGS:
            tri = m.parts[k].T
            lo = np.minimum(last[k],y[k]-shift)
            hi = np.maximum(last[k],y[k]-shift)
            # 長い三角形が箱を横断する場合も含む。
            pick = ((lo[tri].min(1)<=b.max(0))&(hi[tri].max(1)>=a.min(0))).all(1)
            if not pick.any():
                continue
            u,z = last[k][tri[pick]],y[k][tri[pick]]
            l,r = events._pairs(a,b,*events.bounds(u,z-shift),False)
            if len(l):
                p = np.concatenate((prior[l],u[r]),axis=1)
                q = np.concatenate((x[l],z[r]),axis=1)
                test = ~events.separated(p,q)
                if test.any() and (events.windows(p[test],q[test])[-1]!=0).any():
                    return False
        prior,last = x,y
    return True


def combine(poses,out,record,report):
    from shutil import copyfile
    surface = out/"surface.glb"
    motion = out/"motion.glb"
    accepted = False
    if report is not None:
        groups = totals(report)
        if len(report["frames"])!=2*poses.mesh.frames-1:
            raise ValueError("羽の検査コマ数が不足")
        if (not any(v["worse"] or v["detached"] for data in groups.values() for v in data.values())
            and all(data.get("hair",{}).get("after",0)<data.get("hair",{}).get("before",0)
                    for data in groups.values() if data)):
            rotate(surface,motion,poses.mesh,report["angle"],report["back_mm"]*.001,report.get("down_mm",0)*.001,
                   spread=report.get("spread_mm",0)*.001,tilt=report.get("tilt",0.),pulse=report.get("pulse"))
            accepted = compatible(poses,motion,record)
    if not accepted:
        copyfile(surface,motion)
    save(out/"combined.json",dict(accepted=accepted))
    return motion


def compare_render(source,motion,out,record):
    from .. import spec
    from ..core.render import Renderer,orbit,perspective
    from PIL import Image,ImageDraw
    engine = Renderer()
    sky = dict(spec.normalize({})["world"]["sky"],top="#d2dfe9",horizon="#ecf1f6",clouds=0.,stars=0.)
    frame = record.get("view_frame",record["frames"]//2)
    if (out/"combined.json").exists() and (out/"feathers.json").exists():
        import json
        if json.loads((out/"combined.json").read_bytes())["accepted"]:
            pulse = json.loads((out/"feathers.json").read_bytes()).get("pulse")
            if pulse is not None and np.any(pulse):
                frame = int(np.argmax(np.abs(pulse)))
    save(out/"comparison.json",dict(frame=frame))
    sheet = Image.new("RGB",(4*360,2*360))
    for i,path in enumerate((source,motion)):
        mesh = Replay(path)
        engine.clear()
        v = mesh.vertices(frame)
        for k,x in v.items():
            engine.add(mesh.parts[k],V=x)
        focus = (v["L1 | Iris.L"].mean(0)+v["L1 | Iris.R"].mean(0))*.5
        for j,yaw in enumerate((0,90,135,180)):
            _,view = orbit(focus+[0,.12,-.33],yaw,0,2.3)
            image = engine.frame(view,perspective(34,1),sky,dict(spec.normalize({})["look"],preset="toon"),
                                 (360,360),head=focus,vignette=0.)
            tile = Image.fromarray(np.asarray(image)[:,:,:3])
            ImageDraw.Draw(tile).text((8,8),("Input" if i==0 else "Selected")+f" / {yaw} deg",fill="#153545")
            sheet.paste(tile,(j*360,i*360))
    sheet.save(out/"comparison.png")
