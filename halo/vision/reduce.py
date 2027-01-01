# Copyright (c) 2026 Lida
"""CV19 投影前の下地を軽くする。接点を保護し、全方向で原画と照合してから出力する。"""
import json
import numpy as np
from PIL import Image
from scipy.sparse import csr_matrix
from .common import sheet,color_mask
from .compare import mesh,rays,overlap
from .shape import cameras,glb
from .reconstruct import crossings,surface_stats,label_image
from ..core.geom import Tree,normals,components,unit
from ..core.coords import mm_to_m


def compact(v,t,owner,locked,desired):
    # 同じ面を二重に変えないよう、隣り合わない辺をまとめて縮める。
    for _ in range(24):
        left = (len(t)-desired)//2
        if left<=0: break
        n = len(v)
        i,j = t.ravel(),t[:,[1,2,0]].ravel()
        graph = csr_matrix((np.ones(len(i),np.int32),(i,j)),shape=(n,n))
        graph = graph.maximum(graph.T)
        graph.data[:] = 1
        a,b = graph.nonzero()
        eligible = (a<b)&~locked[a]&~locked[b]
        a,b = a[eligible],b[eligible]
        if not len(a): break
        # 現在の面の向きに沿う短い辺を優先。折れの大きい辺は後に回す。
        normal = normals(v,t)
        delta = v[a]-v[b]
        length = np.linalg.norm(delta,axis=1)
        score = length*(.02+1-(normal[a]*normal[b]).sum(1).clip(-1,1))
        common = np.asarray((graph@graph)[a,b]).ravel()
        candidates = np.flatnonzero(common==2)
        blocked = locked.copy()
        picked = []
        for k in candidates[np.argsort(score[candidates],kind="stable")]:
            x,y = a[k],b[k]
            if blocked[x] or blocked[y]: continue
            for z in (x,y):
                blocked[graph.indices[graph.indptr[z]:graph.indptr[z+1]]] = True
            picked.append(k)
            if len(picked)>=left: break
        if not picked: break
        x,y = a[picked],b[picked]
        move = np.arange(n)
        move[y] = x
        trial = v.copy()
        trial[x] = (v[x]+v[y])*.5
        tt = move[t]
        def face_normal(points,faces):
            u,w,z = points[faces].transpose(1,0,2)
            return np.cross(w-u,z-u)
        keep = (tt!=tt[:,[1,2,0]]).all(1)
        old = face_normal(v,t[keep])
        new = face_normal(trial,tt[keep])
        reject = ((unit(old)*unit(new)).sum(1)<.7)|(np.linalg.norm(new,axis=1)<1e-13)
        bad = np.zeros(n,bool)
        bad[tt[keep][reject]] = True
        locked[x[bad[x]]] = True
        x,y = x[~bad[x]],y[~bad[x]]
        move = np.arange(n)
        move[y] = x
        v[x] = trial[x]
        t = move[t]
        keep = (t!=t[:,[1,2,0]]).all(1)
        t,owner = t[keep],owner[keep]
    kept,idx = np.unique(t,return_inverse=True)
    return v[kept],idx.reshape(t.shape),owner


def validate(v,t,owner):
    stats = surface_stats(v,t)
    if stats["bad_edges"] or stats["zero_faces"] or len(np.unique(np.sort(t,1),axis=0))!=len(t):
        raise ValueError("開いた辺・重複・つぶれた面を検出。削減量を下げてください")
    shells = components(len(v),t)
    counts = []
    for k in np.unique(owner):
        faces = t[owner==k]
        others = t[owner!=k]
        if len(others) and crossings(v,faces,Tree(v,others)):
            raise ValueError("別部品と交差しています")
        counts.append(len(np.unique(shells[faces])))
    return counts


def reduce(q,root,out):
    meta,tiles = sheet(q,root)
    if len(tiles)!=len(meta["cams"]): raise ValueError("全方向の照合が必要です")
    original,t0,own0,groups,tol = mesh(root/q["model"])
    v = original.astype(float)
    locked = np.zeros(len(v),bool)
    if groups and "color" in q: raise ValueError("複数部品と単色の指定は併用できません")
    for k in np.unique(own0):
        ids = np.unique(t0[own0==k])
        other = t0[own0!=k]
        if len(other):
            p,_ = Tree(v,other).near(v[ids])
            locked[ids] |= np.linalg.norm(v[ids]-p,axis=1)<mm_to_m(15)
    # 接点が大きな三角の中央でも親の3頂点を保護する。
    for group in groups:
        if group.get("attach"):
            spec = group["attach"]
            for center in spec["centers"]:
                near = np.linalg.norm(v-center,axis=1)<=mm_to_m(spec["radius_mm"]+spec["max_mm"])
                locked[t0[near[t0].any(1)]] = True
    ratio = float(q.get("ratio",.6))
    limit = float(q.get("max_loss",.002))
    if not (0<ratio<1 and 0<=limit<=1): raise ValueError("ratio は0〜1の間、max_loss は0〜1です")
    method = q.get("method","compact")
    if method=="meshoptimizer":
        from ..geo.lod import simplify
        ids,t,owner = simplify(v,t0,own0,locked,ratio)
        v = v[ids]
    elif method=="compact":
        v,t,owner = compact(v,t0.copy(),own0.copy(),locked,int(np.ceil(len(t0)*ratio)))
    else:
        raise ValueError("method は compact または meshoptimizer です")
    v = v.astype("float32").astype(float)
    counts = validate(v,t,owner)
    baseline = components(len(original),t0)
    if counts!=[len(np.unique(baseline[t0[own0==k]])) for k in np.unique(own0)]:
        raise ValueError("部品の塊の数が変わりました")
    if len(t)>=len(t0): raise ValueError("削減できる辺がありません")
    old,new = Tree(original,t0),Tree(v,t)
    rows = []
    for cam in cameras(meta,tiles):
        i = cam[0]
        ray = rays(original,cam)
        _,f = old.ray(*ray)
        _,g = new.ray(*ray)
        parts = tiles[i]["parts"]
        ref = color_mask(parts,q["color"],q.get("tolerance",tol)) if "color" in q else parts.max(2)>18
        if not ref.any() or not (f>=0).any():
            raise ValueError("外形のない方向は照合できません")
        before,after = overlap(f>=0,ref),overlap(g>=0,ref)
        changed = (g>=0)!=(f>=0)
        losses = []
        if groups:
            labels = label_image(parts,groups,tol)
            old_ids,new_ids = np.where(f>=0,own0[f],-1),np.where(g>=0,owner[g],-1)
            changed |= old_ids!=new_ids
            for k in range(len(groups)):
                if (labels==k).any():
                    losses.append(overlap(labels==k,old_ids==k)-overlap(labels==k,new_ids==k))
        worst = max([before-after,*losses])
        rows.append(dict(view=i,before=before,after=after,part_losses=losses,
                         changed=int(changed.sum()),loss=worst,ok=worst<=limit))
        pic = tiles[i][None].copy()
        pic[changed] = [255,42,24]
        Image.fromarray(pic).save(out/f"{i}.png")
    passed = all(row["ok"] for row in rows)
    if passed:
        nodes = [(g["name"],owner==k) for k,g in enumerate(groups)]
        np.savez_compressed(out/"mesh.npz",V=v,T=t,owner=owner,groups=json.dumps(groups),tolerance=tol)
        glb(out/"hull.glb",v,t,groups=nodes,smooth_normals=normals(v,t))
    return dict(views=rows,checked=True,ok=passed,summary=dict(method=method,before=len(t0),after=len(t),shells=counts,
                ratio=len(t)/len(t0),worst_loss=max(r["loss"] for r in rows),exported=passed))
