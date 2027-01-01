"""選択した面の網目で範囲を決め、固定した外周と取っ手の間だけを解く。"""
import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra
from ..core.coords import mm_to_m
from ..modeling.mesh import triangle_edges
from . import backend


def offsets(v, faces, handles, groups=None):
    # 明示された継ぎ目のみをつなぐ。近い別の面を距離だけで溶接しない。
    if groups is None:
        index = np.arange(len(v))
        points = v
    else:
        _, first, index = np.unique(groups, return_index=True, return_inverse=True)
        points = v[first]
        index = index.ravel()
    triangles = index[faces]
    radius = mm_to_m(handles[0]["r"])
    core = mm_to_m(handles[0].get("core", 0))
    centers = np.array([q["at"] for q in handles])
    dist = np.linalg.norm(centers[:, None] - points, axis=2)
    candidates = triangles[(dist.min(0)[triangles] <= radius).any(1)]
    if not len(candidates):
        return np.zeros_like(v)
    a, b, c = points[candidates].transpose(1, 0, 2)
    candidates = candidates[np.linalg.norm(np.cross(b-a, c-a), axis=1) > 1e-14]
    if not len(candidates):
        raise ValueError("ARAP の範囲内に有効な面がありません")
    ids, tri = np.unique(candidates, return_inverse=True)
    tri = tri.reshape(-1, 3)
    vertices = points[ids]
    edges = triangle_edges(tri)
    u, w = edges.T
    graph = csr_matrix((np.linalg.norm(vertices[u]-vertices[w], axis=1), (u, w)),
                       shape=(len(ids), len(ids)))
    anchors = dist[:,ids].argmin(1)
    gaps = dist[np.arange(len(handles)),ids[anchors]]
    lengths = dijkstra(graph, directed=False, indices=anchors, limit=radius) + gaps[:, None]
    nearest = lengths.argmin(0)
    depth = lengths.min(0)
    active = depth < radius
    if not active.any():
        return np.zeros_like(v)
    # 取っ手を必ず1点以上固定。離れた島を連立方程式に入れない。
    held = (depth <= core)
    held[anchors] = True
    local, t = np.unique(tri[active[tri].any(1)], return_inverse=True)
    t = t.reshape(-1, 3)
    x = vertices[local].astype(float)
    pin = held[local] & active[local]
    fixed = np.flatnonzero(pin | ~active[local]).astype(np.int32)
    moves = mm_to_m([q["move"] for q in handles])
    delta = np.zeros_like(x)
    delta[pin] = moves[nearest[local[pin]]]
    delta = constrained(x,t,fixed,delta[fixed])
    result = np.zeros_like(points, dtype=float)
    result[ids[local]] = delta
    return result[index]


def constrained(vertices,triangles,fixed,moves):
    """固定点（移動先を指定した点を含む）から面に沿って変位を伝える。単位m。"""
    x = np.asarray(vertices,float)
    t = np.asarray(triangles)
    ids = np.asarray(fixed)
    moves = np.asarray(moves,float)
    if (x.ndim!=2 or x.shape[1]!=3 or not np.isfinite(x).all()
        or t.ndim!=2 or t.shape[1]!=3 or not len(t) or t.dtype.kind not in "iu"
        or t.min()<0 or t.max()>=len(x) or ids.ndim!=1 or ids.dtype.kind not in "iu"
        or not len(ids) or ids.min()<0 or ids.max()>=len(x) or len(np.unique(ids))!=len(ids)
        or moves.shape!=(len(ids),3) or not np.isfinite(moves).all()):
        raise ValueError("ARAP の頂点・面・固定点・移動量を確認してください")
    a,b,c = x[t].transpose(1,0,2)
    if np.any(np.linalg.norm(np.cross(b-a,c-a),axis=1)<1e-14):
        raise ValueError("ARAP の対象につぶれた面があります")
    from scipy.sparse.csgraph import connected_components
    u,v = triangle_edges(t).T
    graph = csr_matrix((np.ones(len(u)),(u,v)),shape=(len(x),len(x)))
    count,labels = connected_components(graph,directed=False)
    if len(np.unique(labels[ids]))!=count:
        raise ValueError("ARAP は各連結成分に固定点が必要です")
    result = np.zeros_like(x)
    if len(ids)<len(x):
        igl = backend("libigl")
        data = igl.ARAPData()
        data.max_iter = 8
        igl.arap_precomputation(x,t,3,ids.astype(np.int32),data)
        y = igl.arap_solve(x[ids]+moves,data,x.copy())
        if y.shape!=x.shape or not np.isfinite(y).all():
            raise ValueError("ARAP の計算に失敗しました")
        result = y-x
    result[ids] = moves
    return result


def spread(x,t,delta,locked,handles):
    """接触面から1辺先を自由にし、2辺先と指定点を固定。離れた島は解かない。"""
    if np.any(delta[locked]):
        raise ValueError("移動が必要な点が固定されています")
    active = handles.copy()
    active[t[handles[t].any(1)]] = True
    selected = t[active[t].any(1)]
    if not len(selected):
        return delta.copy()
    idx,local = np.unique(selected,return_inverse=True)
    fixed = np.flatnonzero((handles|locked|~active)[idx])
    out = delta.copy()
    out[idx] = constrained(x[idx],local.reshape(-1,3),fixed,delta[idx[fixed]])
    return out
