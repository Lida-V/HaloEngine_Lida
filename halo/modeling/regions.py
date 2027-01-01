# Copyright (c) 2026 Lida
"""両側のどちらかで論理辺を共有する面の組を、連結領域へまとめる。"""
import numpy as np


def contact_regions(left,right,pairs):
    """left, right は三角形ごとの論理頂点ID。UVだけが切れた辺もつなぐ。"""
    from scipy.sparse import csr_matrix
    from scipy.sparse.csgraph import connected_components
    pairs = sorted(pairs)
    if not pairs: return []
    edges = {}
    rows,cols = [],[]
    for side,faces in enumerate((left,right)):
        for pos,pair in enumerate(pairs):
            tri = faces[pair[side]]
            for j in range(3):
                edge = (side,*sorted((tri[j-1],tri[j])))
                rows.append(pos)
                cols.append(edges.setdefault(edge,pos))
    graph = csr_matrix((np.ones(len(rows)),(rows,cols)),shape=(len(pairs),len(pairs)))
    count,labels = connected_components(graph,directed=False)
    groups = [[] for _ in range(count)]
    for pair,label in zip(pairs,labels):
        groups[label].append(pair)
    return sorted(groups,key=lambda r:(len(r),r[0]))


def overlap(a,b,axis):
    """指定方向に投影し、重なる多角形を移動面 b の重心座標で返す。"""
    basis = np.column_stack((a[1]-a[0],a[2]-a[0],axis))
    if abs(np.linalg.det(basis))<=1.e-12*np.prod(np.linalg.norm(basis,axis=0)):
        return None
    u,v,depth = np.linalg.solve(basis,(b-a[0]).T)
    poly = list(np.eye(3))
    # 固定面の三辺で順に切る。深さの差は各面上で線形なので端点だけで足りる。
    for side in (u,v,1-u-v):
        out = []
        for p,q in zip(poly,poly[1:]+poly[:1]):
            x,y = p@side,q@side
            if x>=0:
                out.append(p)
            if (x<0<y) or (y<0<x):
                out.append(p+(q-p)*(x/(x-y)))
        poly = out
    if not poly:
        return None
    weights = np.asarray(poly)
    return weights,weights@depth


def layer_offsets(reference,vertices,faces,pairs,direction,gap,limit,locked):
    """軸方向の移動量の二乗和を最小化。固定点と上限を含め、領域を一括で解く。"""
    from scipy.optimize import minimize
    from scipy.sparse import csr_matrix
    axis = np.asarray(direction,float)
    length = np.linalg.norm(axis)
    if (axis.shape!=(3,) or not np.isfinite(length) or length==0
            or not np.isfinite(gap) or gap<0 or not np.isfinite(limit) or limit<=0):
        raise ValueError("分離方向は有限の非零ベクトル、間隔は0以上、上限は正の値です")
    axis = axis/length
    cols,values,rhs = [],[],[]
    for i,j in pairs:
        ids = faces[j]
        cut = overlap(reference[i],vertices[ids],axis)
        if cut is None:
            return None,dict(reason="projection",triangles=[i,j])
        weights,depth = cut
        for row,distance in zip(weights,depth):
            if distance<gap:
                cols.append(ids)
                values.append(row*~locked[ids])
                rhs.append(gap-distance)
    if not rhs:
        return None,dict(reason="no_contact")
    weights = np.asarray(values)
    totals = weights.sum(1)
    if np.any(totals<=1.e-12):
        return None,dict(reason="pinned")
    # 各係数は非負。全自由点を同じ量だけ動かしたときの必要量が最大変位の下限。
    required = float(np.max(rhs/totals))
    stats = dict(required=required,constraints=len(rhs))
    if required>limit:
        return None,dict(stats,reason="limit")
    active,ix = np.unique(cols,return_inverse=True)
    n = len(rhs)
    a = csr_matrix(((weights/totals[:,None]).ravel(),(np.repeat(np.arange(n),3),ix.ravel())),
                   shape=(n,len(active)))
    b = np.asarray(rhs)/totals/limit
    # 0<=x<=1 と Ax>=b の凸二次計画。双対側は1行あたり最大3係数のまま。
    def objective(lam):
        v = a.T@lam
        x = np.clip(v,0.,1.)
        return (v-.5*x)@x-b@lam,a@x-b
    sol = minimize(objective,np.zeros(n),jac=True,method="L-BFGS-B",bounds=[(0.,None)]*n,
                   options=dict(gtol=1.e-10,ftol=1.e-15,maxiter=500))
    x = np.clip(a.T@sol.x,0.,1.)
    if not sol.success or not np.isfinite(x).all() or (b-a@x).max()*limit>1.e-9:
        return None,dict(stats,reason="solver")
    delta = np.zeros_like(vertices,dtype=float)
    delta[active] = (x*limit)[:,None]*axis
    return delta,stats
