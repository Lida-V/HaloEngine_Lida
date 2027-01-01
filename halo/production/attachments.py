"""固定された装飾の交差を推定する。指定済みの意図や無視してよい組とは分ける。"""
import numpy as np
from .full_cross import Index
from ..motion_studio.pierce_fast import Faces
from .execute import save


def fixed_bones(mesh):
    """全頂点が同一骨に完全に固定され、アニメーションで変形しない三角形だけ。"""
    ids = []
    for k,p in mesh.parts.items():
        j,w = mesh.skin[k]
        bone = j[np.arange(len(j)),w.argmax(1)].astype(np.int32)
        bone[(w.max(1)!=1)|(np.count_nonzero(w,axis=1)!=1)] = -1
        for key,weights in zip(p.keys.values(),mesh.weights[k].T):
            if weights.any():
                bone[(key!=0).any(1)] = -1
        b = bone[p.T]
        ids.append(np.where((b==b[:,:1]).all(1),b[:,0],-1))
    return np.concatenate(ids)


def likely(index,fixed,hit):
    i,j = hit["i"],hit["j"]
    return ((index.part[i]!=index.part[j])&(fixed[i]>=0)&(fixed[i]==fixed[j]))


def chains(h,sel):
    """交線の端が接続している区間だけを同じ接合の根拠にする。単位はm。"""
    from scipy.spatial import cKDTree
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    n = len(sel)
    pts = np.vstack([h["p0"][sel],h["p1"][sel]])
    pairs = cKDTree(pts).query_pairs(1.2e-5,output_type="ndarray")
    # 短い交線の両端を自身につながない。分岐で複数の線が集まるときは、
    # 距離だけで別の接合を連結せず、両端から一意に対応する組だけを残す。
    pairs = pairs[pairs[:,0]%n!=pairs[:,1]%n]
    distance = np.linalg.norm(pts[pairs[:,0]]-pts[pairs[:,1]],axis=1)
    best = np.full(2*n,np.inf)
    np.minimum.at(best,pairs.ravel(),np.repeat(distance,2))
    near = distance[:,None]<=best[pairs]+2.e-8
    choices = np.bincount(pairs[near],minlength=2*n)
    pairs = pairs[(near&(choices[pairs]==1)).all(1)]
    a,b = pairs.T % n
    graph = coo_matrix((np.ones(len(a),bool),(a,b)),shape=(n,n))
    _,labels = connected_components(graph,directed=False)
    degree = np.bincount(pairs.ravel(),minlength=2*n)
    connected = ((degree[:n]==1)&(degree[n:]==1))
    groups = np.bincount(labels)
    length = np.bincount(labels,weights=h["length"][sel])
    closed = (groups>=3)&(np.bincount(labels,weights=~connected)==0)
    return labels,groups,length,closed


def evidence(index,fixed,h,declared=()):
    """同骨だけでは髪と頭飾りの食い込みも通る。深い交差、面全体に広がる交差を保留。"""
    valid = likely(index,fixed,h)
    a,b = index.part[h["i"]],index.part[h["j"]]
    bone = fixed[h["i"]]
    sizes = np.diff(np.r_[index.first,len(index.tri)])
    for x,y,z in np.unique(np.column_stack([a,b,bone])[valid],axis=0):
        sel = np.flatnonzero(valid&(a==x)&(b==y)&(bone==z))
        cover = [len(np.unique(h[k][sel]))/int(sizes[t]) for k,t in (("i",x),("j",y))]
        depth = h["depth"][sel]*1000
        reasons = []
        if depth.max()>.5:
            reasons.append("depth")
        if max(cover)>.25:
            reasons.append("spread")
        if len(sel)<3:
            reasons.append("isolated")
        names = [index.names[x],index.names[y]]
        status = "review" if reasons else "likely_attachment"
        if any(set(pair)==set(names) for pair in declared):
            status = "declared"
        row = dict(parts=names,coverage=cover,reasons=reasons,status=status)
        if "p0" not in h or "p1" not in h:
            yield sel,int(z),row
            continue
        labels,groups,length,closed = chains(h,sel)
        reliable = (groups>=3)&(length>=.00005)
        for supported in (True,False):
            part = sel[reliable[labels]==supported]
            if not len(part):
                continue
            use = reliable==supported
            segment = dict(row,chains=int(use.sum()),closed=int((closed&use).sum()),
                           length_mm=float(length[use].sum()*1000))
            if not supported:
                segment["reasons"] = reasons+["fragment"]
                if status!="declared":
                    segment["status"] = "review"
            yield part,int(z),segment


def candidate_ids(index,fixed,h):
    groups = [sel for sel,_,row in evidence(index,fixed,h) if row["status"]=="likely_attachment"]
    return np.sort(index.ids(h)[np.concatenate(groups)]) if groups else np.empty(0,np.int64)


def assess(mesh,out,declared=()):
    idx = Index(mesh)
    fixed = fixed_bones(mesh)
    # 同一部品内や自由に変形する面は、固定された装飾と断定しない。
    use = np.flatnonzero(fixed>=0)
    if not len(use):
        save(out/"attachments.json",[])
        return []
    probe = Faces(idx.tri[use],idx.part[use],~np.eye(len(idx.names),dtype=bool),threads=4)
    h = probe.run(np.vstack([p.V for p in mesh.parts.values()]))
    for k in ("i","j"):
        h[k] = use[h[k]]
    rows = []
    for sel,z,row in evidence(idx,fixed,h,declared):
        peak = sel[np.argmax(h["depth"][sel])]
        ids = [int(h[key][peak]-idx.first[idx.part[h[key][peak]]]) for key in ("i","j")]
        rows.append(dict(**row,joint=mesh.bones[z],count=len(sel),triangles=ids,
                         max_depth_mm=float(h["depth"][peak]*1000),exempt=False))
    save(out/"attachments.json",rows)
    return rows
