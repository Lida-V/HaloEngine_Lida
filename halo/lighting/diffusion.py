"""LT31。材質ごとに太陽までの光路を測り、辺を共有する面の間で光を拡散する。"""
import numpy as np
from scipy.sparse import coo_matrix, diags
from scipy.sparse.csgraph import connected_components
from scipy.sparse.linalg import spsolve
from ..core.coords import mm_to_m, m_to_mm
from ..core.geom import Tree, unit, weld, ptr


def adjacency(vertices, triangles, centers, normals):
    # UVの切れ目を接続。点だけの接続、三面以上が交わる辺は越えない。
    ids = weld(vertices, 1e-7)[triangles]
    edges = np.sort(ids[:, [[0,1],[1,2],[2,0]]].reshape(-1,2), axis=1)
    order = np.lexsort(edges.T)
    start = np.r_[0, np.flatnonzero(np.any(np.diff(edges[order],axis=0),axis=1))+1, len(edges)]
    pairs = order[start[:-1][np.diff(start)==2,None]+[0,1]]
    i,j = (pairs//3).T
    shape = (len(ids),len(ids))
    _,island = connected_components(coo_matrix((np.ones(len(i)),(i,j)),shape),directed=False)
    # 急な折り返しは厚みの測定には使い、表面の横方向の拡散からは外す。
    line = vertices[triangles[:,[0,1,2]].ravel()[pairs[:,0]]]
    end = vertices[triangles[:,[1,2,0]].ravel()[pairs[:,0]]]
    scale = np.linalg.norm(end-line,axis=1)/np.maximum(1e-9,np.linalg.norm(centers[i]-centers[j],axis=1))
    scale *= np.maximum(0,(normals[i]*normals[j]).sum(1))**2
    graph = coo_matrix((scale,(i,j)),shape).tocsr()
    graph = graph+graph.T
    return island, diags(np.asarray(graph.sum(axis=1)).ravel())-graph


def solve(vertices, triangles, sun, material, blockers=None):
    """入射光1に対する面ごとのRGB、面積、光路長m（裏面なしはinf）。"""
    a,b,c = vertices[triangles].transpose(1,0,2)
    cross = np.cross(b-a,c-a)
    area = np.linalg.norm(cross,axis=1)*.5
    n = unit(cross)
    center = (a+b+c)/3
    island,lap = adjacency(vertices,triangles,center,n)
    direction = unit(np.asarray(sun,float))
    cosine = n@direction
    length = np.full(len(n),np.inf)
    tree = Tree(vertices,triangles)
    back = np.flatnonzero(cosine < -1e-5)
    eps = 1e-6
    if len(back):
        dist,hit = tree.ray(center[back]+direction*eps,direction)
        ok = (hit>=0)&(island[hit]==island[back])&(cosine[hit]>0)
        length[back[ok]] = dist[ok]+eps
    # 裏面まで抜けたら、さらに光源側の遮蔽を調べる。
    active = np.flatnonzero((cosine>0)|np.isfinite(length))
    flux = np.zeros((len(n),3))
    if len(active):
        offset = np.where(cosine[active]>0,0,length[active])
        _,shadow = (blockers or tree).ray(center[active]+(offset+eps)[:,None]*direction,direction)
        flux[active] = (np.abs(cosine[active])*(shadow<0))[:,None]
    shallow = np.asarray(material.get("surface",[.75,.49,.31]))
    deep = np.asarray(material.get("deep",[4.8,2.1,1.1]))
    thickness = material.get("thickness",[.35,1.4])
    path = m_to_mm(length[back,None])
    top = np.minimum(path,thickness[0])
    flux[back] *= np.exp(-top/shallow-(path-top)/deep)
    # 面積を質量とする陰解法。閉じた境界内で積分光量を保存する。
    mass = np.maximum(area,1e-16)
    radius = mm_to_m(material["diffusion_mm"])
    for channel,ratio in enumerate(deep/deep.max()):
        matrix = diags(mass)+(.5*(radius*ratio)**2)*lap
        flux[:,channel] = spsolve(matrix.tocsr(),mass*flux[:,channel])
    return flux.clip(0,1),area,length


def register(part, materials):
    groups = []
    used = set()
    for index,m in enumerate(part.mats):
        profile = materials.get(m.name,{})
        if "diffusion_mm" not in profile: continue
        if m.solid is not None or m.role in ("flat","water") or part.wind is not None:
            raise ValueError(f"{part.name} / {m.name}: 内部散乱には通常の不透明な三角形が必要です")
        faces = part.T[part.mat==index]
        if not len(faces): continue
        ids,local = np.unique(faces.ravel(),return_inverse=True)
        if used.intersection(ids):
            raise ValueError(f"{part.name}: 異なる散乱材質の境界では頂点を分離してください")
        used.update(ids)
        groups.append((m.name,profile,ids,local.reshape(-1,3)))
    return groups


def bind(renderer,sun):
    pose = getattr(renderer,"_shade_pose",None)
    renderer.diffusion_stats = {}
    for name,cache in renderer._mesh_cache.items():
        if not cache.get("diffusion"): continue
        handle,buffer = renderer.mesh[name]
        changed = False
        for label,profile,ids,T in cache["diffusion"]:
            V = buffer["p"][ids].astype(float)
            weights = buffer["w"][ids]
            moving = weights.sum(1)>=.001
            if pose is not None and moving.any():
                w = weights[moving]
                matrices = pose[buffer["j"][ids[moving]]]
                transform = np.einsum("ni,nijk->njk",w/w.sum(1,keepdims=True),matrices)
                V[moving] = np.einsum("nij,nj->ni",transform[:,:,:3],V[moving])+transform[:,:,3]
            key = ("sunlight",label)
            prior = cache.get(key)
            if prior is None or not np.array_equal(prior[0],sun) or not np.array_equal(prior[1],V):
                rgb,area,path = solve(V,T,sun,profile)
                total = np.bincount(T.ravel(),area.repeat(3),minlength=len(V))
                color = np.stack([np.bincount(T.ravel(),(area*c).repeat(3),minlength=len(V))
                                  for c in rgb.T],axis=1)/np.maximum(total[:,None],1e-20)
                packed = np.rint(color*255) @ [1,256,65536]
                finite = path[np.isfinite(path)]
                stats = dict(faces=len(T),paths=len(finite),
                             median_mm=m_to_mm(np.median(finite)) if len(finite) else None)
                cache[key] = sun.copy(),V,packed,stats
            _,_,packed,stats = cache[key]
            renderer.diffusion_stats[name,label] = stats
            if not np.array_equal(buffer["c"][ids,3],packed):
                buffer["c"][ids,3] = packed
                changed = True
        if changed: renderer.d.hr_update(handle,ptr(buffer))
