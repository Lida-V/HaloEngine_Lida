"""休止時、各コマ、カット内の中間姿勢で同じ三角形の組を追跡する。"""
from copy import copy
import numpy as np
from scipy.spatial.transform import Rotation
from ..core.glb import Glb
from ..core.replay import Replay
from .full_cross import Index
from .execute import save


def midpoints(source,mesh):
    """GLBのローカル回転を短い弧の中点へ。スキニング後の直線補間とは分ける。"""
    g = Glb(source)
    anim, = g.j["animations"]
    skin, = g.j["skins"]
    joints = skin["joints"]
    nodes = g.j["nodes"]
    parent = {c:i for i in joints for c in nodes[i].get("children",[])}
    pose = copy(mesh)
    pose.frames = mesh.frames-1
    pose.times = (mesh.times[1:]+mesh.times[:-1])*.5
    pose.weights = {k:w[:-1] for k,w in mesh.weights.items()}
    tracks = {}
    for ch in anim["channels"]:
        s = anim["samplers"][ch["sampler"]]
        kind = s.get("interpolation","LINEAR")
        if kind not in ("STEP","LINEAR"):
            raise ValueError("中間姿勢はLINEARとSTEPに対応しています")
        i,key = ch["target"]["node"],ch["target"]["path"]
        values = g.acc(s["output"]).reshape(mesh.frames,-1)
        a,b = values[:-1],values[1:]
        if key=="rotation":
            b = np.where((a*b).sum(1,keepdims=True)<0,-b,b)
        value = a if kind=="STEP" else (a+b)*.5
        if key=="weights":
            pose.weights[g.j["meshes"][nodes[i]["mesh"]]["name"]] = value
        else:
            tracks[i,key] = value
    world = {}
    for i in joints:
        local = np.tile(np.eye(4),(pose.frames,1,1))
        local[:,:3,:3] = Rotation.from_quat(tracks[i,"rotation"]).as_matrix()
        local[:,:3,3] = tracks.get((i,"translation"),nodes[i].get("translation",[0.,0.,0.]))
        world[i] = world[parent[i]]@local if i in parent else local
    inv = g.acc(skin["inverseBindMatrices"]).reshape(-1,4,4).transpose(0,2,1)
    pose.matrices = (np.stack([world[i] for i in joints],1)@inv)[:,:,:3]
    return pose


def missing(ids,sorted_ids):
    pos = np.searchsorted(sorted_ids,ids)
    absent = pos==len(sorted_ids)
    absent[~absent] = sorted_ids[pos[~absent]]!=ids[~absent]
    return absent


def classify(index,hit,rest,intent,fixed=None,*,candidates=None):
    # 明示した組も休止時の同一面で交線と深さが許容範囲内のものだけ。
    ref,length,depth = rest
    ids = index.ids(hit)
    new = missing(ids,ref)
    match = np.searchsorted(ref,ids[~new])
    stable = ~new
    stable[stable] = ((hit["length"][~new]<=length[match]+.00005)&
                      (hit["depth"][~new]<=depth[match]+.00005))
    a,b = index.part[hit["i"]],index.part[hit["j"]]
    allowed = stable&intent[a,b]
    predicted = np.zeros(len(ids),bool)
    if candidates is not None:
        predicted = stable&~allowed&~missing(ids,candidates)
    elif fixed is not None:
        from .attachments import likely
        predicted = stable&~allowed&likely(index,fixed,hit)
    return dict(declared=int(allowed.sum()),likely_attachment=int(predicted.sum()),
                unconfirmed=int((stable&~allowed&~predicted).sum()),
                increased=int((~stable&~new).sum()),appeared=int(new.sum()))


def between(index,hit,left,right,f):
    ids = index.ids(hit)
    mask = missing(ids,left)&missing(ids,right)
    sub = {k:v[mask] for k,v in hit.items()}
    row = index.row(sub,np.empty(0,np.int64),f+.5)
    return dict(start=f,end=f+1,only_mid=row["total"],between=row["between"],
                pairs=[x[:3] for x in row["pairs"]],peaks=row["peaks"])


def scan(source,out,record,declared=()):
    mesh = Replay(source)
    from .attachments import fixed_bones,candidate_ids
    fixed = fixed_bones(mesh)
    idx = Index(mesh)
    intent = np.zeros((len(idx.names),len(idx.names)),bool)
    for a,b in declared:
        i,j = idx.names.index(a),idx.names.index(b)
        intent[i,j] = intent[j,i] = True
    path = out/"selected"
    path.mkdir()
    mid = midpoints(source,mesh) if mesh.frames>1 else None
    starts = {a for a,n in record["cuts"]}
    if [i for a,n in record["cuts"] for i in range(a,a+n)]!=list(range(mesh.frames)):
        raise ValueError("カットの範囲がコマ数と一致しません")
    h = idx.faces.run(np.vstack([p.V for p in mesh.parts.values()]))
    candidates = candidate_ids(idx,fixed,h)
    ids = idx.ids(h)
    order = np.argsort(ids)
    rest = ids[order],h["length"][order],h["depth"][order]
    rows,intervals = [],[]
    left = None
    for f in range(mesh.frames):
        hit = idx.faces.run(np.vstack(list(mesh.vertices(f).values())))
        row = idx.row(hit,rest[0],f)
        row["contact"] = classify(idx,hit,rest,intent,candidates=candidates)
        rows.append(row)
        save(path/f"{f:06}.json",row)
        right = np.sort(idx.ids(hit))
        if f not in starts:
            h = idx.faces.run(np.vstack(list(mid.vertices(f-1).values())))
            interval = between(idx,h,left,right,f-1)
            intervals.append(interval)
            save(path/f"{f-1:06}-mid.json",interval)
        left = right
        print(f,row["total"],row["contact"],flush=True)
    result = dict(file=str(source.resolve()),frames=len(rows),parts=len(idx.names),triangles=len(idx.tri),
                  rest=len(rest[0]),timeline=rows,intervals=intervals,declared=declared,
                  method="各コマと同じカットの中点で非共面交差。明示した部品対も同じ面で休止時の交線長・深さ+0.05mm以内に限定。",
                  limits=["中点以外のコマ間","内包","共面","意図の明示がない重なり"])
    save(path/"cross.json",result)
    return result
