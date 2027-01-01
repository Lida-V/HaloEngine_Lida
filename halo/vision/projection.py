# Copyright (c) 2026 Lida
"""CV10・14・16 可視面への投影と、同じ部品の表面をたどる距離制限付きの色補完。"""
import json
import cv2
import numpy as np
from PIL import Image
from .common import number, sheet, color_mask
from .shape import cameras, pixels, glb
from ..core.geom import Part, Material, Tree, normals
from ..core.coords import mm_to_m
from .reconstruct import label_image


def load_mesh(q, root):
    from .. import poly, uv
    path = root/q["model"]
    groups = []
    owner = None
    tolerance = 24
    if path.suffix.lower()==".npz":
        with np.load(path,allow_pickle=False) as f:
            v,t = f["V"],f["T"]
            if "groups" in f:
                groups = json.loads(str(f["groups"]))
                owner = f["owner"]
                if "tolerance" in f: tolerance = int(f["tolerance"])
        if (v.ndim!=2 or v.shape[1]!=3 or t.ndim!=2 or t.shape[1]!=3 or not len(t)
            or not np.isfinite(v).all() or t.dtype.kind not in "iu" or t.min()<0 or t.max()>=len(v)):
            raise ValueError("V/T が不正です")
        if groups and (owner.shape!=(len(t),) or owner.dtype.kind not in "iu" or
                       set(np.unique(owner))!=set(range(len(groups)))):
            raise ValueError("三角形と部品番号が対応しません")
        parts = [Part("Hull",v,t,[Material("Hull",(1,1,1))])]
    else:
        parts = poly.build(path)
    chosen = [p for p in parts if "part" not in q or p.name==q["part"]]
    if len(chosen)!=1: raise ValueError("投影先の部品を1つ指定してください")
    source = chosen[0]
    target = uv.unwrap(source,mode=q.get("unwrap","box"),margin=.01)
    if not np.array_equal(source.V[source.T],target.V[target.T]):
        raise ValueError("UV展開前後の面の対応が変わりました")
    v,t = [],[]
    offset = 0
    for p in parts:
        v.append(p.V)
        t.append(p.T+offset)
        offset += len(p.V)
    return source,target,Tree(np.concatenate(v),np.concatenate(t)),groups,owner,tolerance


def surface(part,n):
    uv = part.uv
    if not np.isfinite(uv).all() or uv.min()<-1e-6 or uv.max()>1.000001:
        raise ValueError("UVが0〜1に収まりません")
    v,u = np.indices((n,n))
    start = np.stack([(u+.5)/n,(v+.5)/n,np.ones_like(u)],axis=-1)
    tree = Tree(np.c_[uv,np.zeros(len(uv))],part.T)
    _,ids = tree.ray(start,[0,0,-1])
    hit = ids>=0
    if not hit.any(): raise ValueError("UVに対応する画素なし")
    t = part.T[ids[hit]]
    a,b,c = uv[t].transpose(1,0,2)
    def cross(p,q): return p[:,0]*q[:,1]-p[:,1]*q[:,0]
    point = start[hit][:,:2]
    area = cross(b-a,c-a)
    x = cross(point-a,c-a)/area
    y = cross(b-a,point-a)/area
    pos = np.einsum("ij,ijk->ik",np.stack([1-x-y,x,y],1),part.V[t])
    a,b,c = part.V[t].transpose(1,0,2)
    normal = np.cross(b-a,c-a)
    normal /= np.maximum(1e-12,np.linalg.norm(normal,axis=1,keepdims=True))
    return hit,pos,normal,ids[hit]


def pattern_color(xyz,dist,dot,allowed,color):
    """近い標本が片側に偏る所は、標本どうしの近さも考慮して重みを解く。"""
    usable = allowed&(dot>.5)
    width = np.maximum(np.min(np.where(usable,dist,np.inf),axis=1),1e-6)
    def kernel(d):
        return (1+d)*np.exp(-d)
    sep = np.linalg.norm(xyz[:,:,None]-xyz[:,None,:],axis=-1)
    k = kernel(sep/width[:,None,None])*(usable[:,:,None]&usable[:,None,:])
    k += np.eye(dist.shape[1])[None]*(.05+1-np.clip(dot[:,None,:],0,1))
    # 同じ色の面で明度が変わらないように重みの和を1にする。
    rhs = np.stack([kernel(dist/width[:,None])*usable,usable],axis=2)
    a,b = np.linalg.solve(k,rhs).transpose(2,0,1)
    w = a+b*((1-a.sum(1))/np.maximum(b.sum(1),1e-12))[:,None]
    prediction = np.einsum("ij,ijk->ik",w,color)
    low = np.where(usable[:,:,None],color,1.).min(1)
    high = np.where(usable[:,:,None],color,0.).max(1)
    return np.clip(prediction,low,high),usable.sum(1)>=3


def local_color(pos,colors,face,support,v,seeds,use,radius,edges,mode):
    """面の向きと近い投影画素を使い、網目の経路を確認できた所だけ塗り直す。"""
    from scipy.spatial import cKDTree
    from scipy.sparse import csr_matrix
    if not len(use): return
    t = support[:,:3]
    a,b,c = v[t].transpose(1,0,2)
    normals = np.cross(b-a,c-a)
    normals /= np.maximum(np.linalg.norm(normals,axis=1,keepdims=True),1e-20)
    # 画素から最寄りの頂点へ、辺を最大4本、頂点から画素へ。全6区間を半径内に制限。
    step = radius/6
    i,j = edges[np.linalg.norm(v[edges[:,0]]-v[edges[:,1]],axis=1)<=step].T
    if not len(i): return
    size = int(t.max())+1
    one = csr_matrix((np.ones(len(i),bool),(i,j)),shape=(size,size))
    one = one.maximum(one.T)
    one.setdiag(True)
    near = np.linalg.norm(v[t[face]]-pos[:,None],axis=2)
    anchor = t[face,near.argmin(1)]
    short = near.min(1)<=step
    # 調べる起点に限定し、高密度な網目でも全頂点対の距離表を作らない。
    tree = cKDTree(pos[seeds])
    k = min(8,len(seeds))
    for start in range(0,len(use),4096):
        dst = use[start:start+4096]
        dist,index = tree.query(pos[dst],k=np.arange(1,k+1))
        src = seeds[index]
        first,rows = np.unique(anchor[dst],return_inverse=True)
        reach = one[first]
        for _ in range(3): reach = reach@one
        allowed = np.asarray(reach[np.repeat(rows,k),anchor[src].ravel()]).reshape(src.shape)
        allowed &= short[dst,None]&short[src]
        dot = (normals[face[src]]*normals[face[dst,None]]).sum(2)
        weight = allowed*np.clip(dot,0,1)**2/np.maximum(dist,1e-6)**5
        den = weight.sum(1)
        good = den>0
        sums = np.einsum("ijk,ij->ik",colors[src],weight)
        # 近い1画素の誤りが線状に伸びないよう、表面経路による補完を4割残す。
        colors[dst[good]] = .6*sums[good]/den[good,None]+.4*colors[dst[good]]
        if mode=="pattern":
            pred,valid = pattern_color(pos[src],dist,dot,allowed,colors[src])
            colors[dst[valid]] = .8*pred[valid]+.2*colors[dst[valid]]


def extend(source,face,pos,colors,valid,radius,owner=None,mode="nearest"):
    """元の網目を通る。別々の島のUVが隣り合っても飛び移らない。"""
    from scipy.sparse import csr_matrix
    from scipy.sparse.csgraph import dijkstra
    filled = np.zeros(len(face),bool)
    if not radius or valid.all(): return filled
    v,t = source.V,source.T
    # 同じ頂点を材質・部品の両側で共有していても、境界を越えて補完しない。
    boundaries = [source.mat] if owner is None else [source.mat,owner]
    if any(np.ptp(b) for b in boundaries):
        keys,remap = np.unique(np.stack([t.ravel(),*(np.repeat(b,3) for b in boundaries)],axis=1),
                               axis=0,return_inverse=True)
        v,t = v[keys[:,0]],remap.reshape(t.shape)
    # 頂点だけを経由すると辺の途中で渡れる場所も遠回りになり、補完済みの中に点が残る。
    # 共有辺の中点を1つずつ追加し、三角形の内側も通れるようにする。
    edge_pairs = t[:,[0,1,1,2,2,0]].reshape(-1,2)
    edges,edge_id = np.unique(np.sort(edge_pairs,axis=1),axis=0,return_inverse=True)
    mids = len(v)+edge_id.reshape(t.shape)
    v = np.vstack((v,v[edges].mean(1)))
    support = np.column_stack((t,mids))
    count = len(v)
    # 投影済みの画素から頂点までの最短距離と、その近傍の色。
    seeds = np.flatnonzero(valid)
    best = np.full(count,np.inf)
    total = np.zeros((count,3))
    weights = np.zeros(count)
    for j in range(6):
        k = support[face[seeds],j]
        d = np.linalg.norm(pos[seeds]-v[k],axis=1)
        np.minimum.at(best,k,d)
        w = 1./np.maximum(d,1e-6)**2
        near = d<=radius
        np.add.at(total,k[near],colors[seeds[near]]*w[near,None])
        np.add.at(weights,k[near],w[near])
    anchors = np.flatnonzero(best<=radius)
    if not len(anchors): return filled
    # 1本の辺は1回だけ登録し、両隣の三角形の分だけ距離が倍になるのを防ぐ。
    a = np.r_[edges.ravel(),mids.ravel()]
    b = np.r_[np.repeat(np.arange(count-len(edges),count),2),
              mids[:,[1,2,0]].ravel()]
    dist = np.linalg.norm(v[a]-v[b],axis=1)
    # 始点を1個追加。初期距離に「画素→最初の頂点」の分も含める。
    rows = np.r_[a,b,np.full(len(anchors),count)]
    cols = np.r_[b,a,anchors]
    graph = csr_matrix((np.r_[dist,dist,best[anchors]],(rows,cols)),shape=(count+1,count+1))
    length,parent = dijkstra(graph,indices=count,limit=radius,return_predecessors=True)
    # 根の番号を経路圧縮で求める。到達不能な頂点は自分を指す。
    roots = np.arange(count)
    active = (parent[:-1]>=0)&(parent[:-1]!=count)
    roots[active] = parent[:-1][active]
    for _ in range(count.bit_length()):
        if np.array_equal(roots[roots],roots): break
        roots = roots[roots]
    tint = total/np.maximum(weights[:,None],1e-20)
    missed = np.flatnonzero(~valid)
    tri = support[face[missed]]
    last = np.linalg.norm(pos[missed,None]-v[tri],axis=2)
    cost = length[tri]+last
    w = np.where(cost<=radius,1/np.maximum(cost,1e-6)**2,0.)
    good = w.sum(1)>0
    use = missed[good]
    filled[use] = True
    selected = tri[good]
    samples = tint[roots[selected]]
    colors[use] = np.einsum("ijk,ij->ik",samples,w[good])/w[good].sum(1,keepdims=True)
    if mode in ("detail","pattern"):
        local_color(pos,colors,face,support,v,seeds,use,radius,edges,mode)
    return filled


def project(q,root,out):
    meta,tiles = sheet(q,root)
    source,part,tree,groups,owner,tolerance = load_mesh(q,root)
    n = number(q,"size",512,64,2048)
    hit,pos,normal,face = surface(part,n)
    radius = mm_to_m(float(q.get("fill_mm",0)))
    mode = q.get("fill_mode","nearest")
    if mode not in ("nearest","detail","pattern"): raise ValueError("fill_mode は nearest、detail または pattern です")
    if not np.isfinite(radius) or radius<0: raise ValueError("fill_mm は0以上です")
    if groups and "color" in q: raise ValueError("複数の部品を一色に絞ることはできません")
    sums = np.zeros_like(pos)
    weights = np.zeros(len(pos))
    sources = []
    eps = max(1e-7,np.linalg.norm(np.ptp(part.V,axis=0))*1e-6)
    for cam in cameras(meta,tiles):
        i,axes,_,_,size = cam
        d = axes[2]
        tex = pixels(pos,cam)-.5
        angle = normal@d
        ids = np.flatnonzero((angle>.05)&((tex>=0)&(tex<=size-1)).all(1))
        if len(ids):
            _,blocked = tree.ray(pos[ids]+d*eps,d)
            ids = ids[blocked<0]
        tile = tiles[i]
        label = None
        if groups:
            label = label_image(tile["parts"],groups,number(q,"tolerance",tolerance,0,127))
        elif "color" in q:
            label = color_mask(tile["parts"],q["color"],q.get("tolerance",24)).astype(int)-1
        elif "parts" in tile and q.get("foreground",True):
            label = (tile["parts"].max(2)>18).astype(int)-1
        before = len(ids)
        if label is not None:
            xy = np.rint(tex[ids]).astype(int)
            expected = owner[face[ids]] if groups else 0
            ids = ids[label[xy[:,1],xy[:,0]]==expected]
        image = tile[None]
        for start in range(0,len(ids),30000):
            k = ids[start:start+30000]
            sample = cv2.remap(image,tex[k,None].astype("float32"),None,cv2.INTER_LINEAR)[:,0]
            w = angle[k]**2
            if label is not None:
                # 境界の混色を避ける。4隅の所属が違う時は同じ部品の最近傍だけを弱く採用。
                x,y = np.floor(tex[k]).astype(int).T
                xx,yy = np.minimum(x+1,size[0]-1),np.minimum(y+1,size[1]-1)
                border = (label[y,x]!=label[y,xx])|(label[y,x]!=label[yy,x])|(label[y,x]!=label[yy,xx])
                u,v = np.rint(tex[k[border]]).astype(int).T
                sample[border] = image[v,u]
                w[border] *= .1
            sums[k] += w[:,None]*(sample/255.)**2.2
            weights[k] += w
        sources.append(dict(view=i,visible=len(ids),rejected=before-len(ids)))
    valid = weights>0
    if not valid.any(): raise ValueError("投影可能な画素なし")
    colors = sums/np.maximum(weights[:,None],1e-20)
    filled = extend(source,face,pos,colors,valid,radius,owner,mode)
    painted = valid|filled
    mask = np.zeros((n,n),np.uint8)
    mask[hit] = np.where(valid,255,np.where(filled,180,100))
    img = np.full((n,n,3),175,np.uint8)
    img[mask>=180] = np.rint(255*np.clip(colors[painted],0,1)**(1/2.2)).astype(np.uint8)
    if (mask==0).any():
        from scipy.ndimage import distance_transform_edt
        dist,idx = distance_transform_edt(mask<180,return_indices=True)
        border = (mask==0)&(dist<=3)
        img[border] = img[tuple(idx[:,border])]
    Image.fromarray(mask).save(out/"coverage.png")
    Image.fromarray(img).save(out/"color.png")
    nodes = [(g["name"],owner==k) for k,g in enumerate(groups)]
    shade = None
    if (root/q["model"]).suffix.lower()==".npz":
        shade = np.zeros_like(part.V)
        shade[part.T] = normals(source.V,source.T)[source.T]
    glb(out/"painted.glb",part.V,part.T,part.uv,out/"color.png",groups=nodes,smooth_normals=shade)
    def stats(sel):
        n = int(sel.sum())
        direct = int(valid[sel].sum())
        extra = int(filled[sel].sum())
        return dict(painted=direct,filled=extra,missing=n-direct-extra,
                    coverage=direct/max(1,n),total_coverage=(direct+extra)/max(1,n))
    return dict(sources=sources,parts=[dict(name=name,**stats(selection[face])) for name,selection in nodes],
                summary=stats(np.ones(len(pos),bool)))
