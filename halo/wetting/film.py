# Copyright (c) 2027 Lida
"""三角形の双対グラフにおける集水と潤滑近似の薄膜。SI、境界は閉鎖。"""
import numpy as np


def catchments(vertices,tri,i,j,anchors,radius_mm,groups=None):
    """共有辺経由で半径内の面を最近の集水点に一意に対応付ける。"""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import dijkstra
    if not 0<=radius_mm<np.inf:
        raise ValueError("集水半径を mm で指定してください")
    anchors = np.asarray(anchors,dtype=int)
    if not anchors.size: return np.empty(0,int),np.empty(0,int)
    if np.any((anchors<0)|(anchors>=len(tri))):
        raise ValueError("集水点の面番号が対象外です")
    if groups is not None:
        same = groups[i]==groups[j]
        i,j = i[same],j[same]
    center = vertices[tri].mean(1)
    d = np.maximum(1.e-10,np.linalg.norm(center[i]-center[j],axis=1))
    graph = coo_matrix((d,(i,j)),(len(center),len(center))).tocsr()
    # 同じ面に複数の発生源がある場合は、最初のものだけに割り当てる。
    source,first = np.unique(anchors,return_index=True)
    distance,_,owner = dijkstra(graph,directed=False,indices=source,min_only=True,
                                return_predecessors=True,limit=radius_mm*.001)
    index = np.flatnonzero(np.isfinite(distance)&(owner>=0))
    inverse = np.full(len(center),-1,int)
    inverse[source] = first
    return index,inverse[owner[index]]


def flow(kg,vertices,faces,area,props,dt,i,j,left,right,*,quality="live",
         gravity=(0.,0.,-9.81),conductance=1.,resolution=.0006):
    """kg を直接更新し (移動量の累積 kg, 膜厚 m) を返す。
    faces は (N,3,3) の変形後座標。i,j は隣接面、left,right は共有辺の端の頂点番号。
    conductance はスカラーまたは共有辺別の移動度倍率。0 は遮断。resolution は最小評価長 m。
    """
    if quality not in ("live","bake") or not 0<=dt<np.inf or not 0<resolution<np.inf:
        raise ValueError("quality は live または bake。dt は非負、最小評価長は正値")
    # 入力が float32 の描画用頂点でも、幾何量は両経路とも倍精度で揃える。
    vertices,faces,area = (np.asarray(x,np.float64) for x in (vertices,faces,area))
    rho,mu,sigma = (np.broadcast_to(np.asarray(q,np.float64),kg.shape) for q in props[:3])
    if (kg.dtype!=np.float64 or not np.isfinite(kg+rho+mu+sigma+area).all()
            or ((area<=0)|(kg<0)|(rho<=0)|(mu<=0)|(sigma<=0)).any()):
        raise ValueError("質量は非負の float64。面積・密度・粘度・表面張力は正値")
    density_area = rho*area
    if not dt or not len(i) or not kg.any(): return 0.,kg/density_area
    from .gpu import dispatch
    c = np.broadcast_to(conductance,(len(i),))
    gravity = np.broadcast_to(gravity,(3,))
    if (not np.isfinite(c).all() or (c<0).any() or not np.isfinite(gravity).all()
        or not np.isfinite(vertices).all() or not np.isfinite(faces).all()):
        raise ValueError("頂点座標・重力・移動度倍率を確認してください")
    def cpu():
        return _cpu(kg,vertices,faces,area,rho,mu,sigma,density_area,dt,
                    i,j,left,right,quality,gravity,c,resolution)
    return dispatch(kg,vertices,faces,area,(rho,mu,sigma),dt,(i,j,left,right),
                    quality,gravity,c,resolution,cpu)


def _cpu(kg,vertices,faces,area,rho,mu,sigma,density_area,dt,i,j,left,right,quality,gravity,c,resolution):
    def dot3(a,b):
        p = a*b
        return p[:,0]+p[:,1]+p[:,2]
    center = faces.mean(axis=1)
    delta = center[j]-center[i]
    length = np.linalg.norm(vertices[left]-vertices[right],axis=1)
    width = length/np.maximum(resolution,np.linalg.norm(delta,axis=1))
    if not np.isfinite(width).all(): raise ValueError("辺の幅を確認してください")
    # 密度が面ごとに異なる場合にも、座標の原点に依存する圧力を避ける。
    gravity_jump = .5*(rho[i]+rho[j])*dot3(delta,gravity)
    cross = np.cross(faces[:,1]-faces[:,0],faces[:,2]-faces[:,0])
    normal_load = -rho*dot3(cross,gravity)/np.maximum(2*area,1.e-30)
    width = np.where(c>0,width,0.)
    laplace = sigma/np.maximum(area,resolution**2)
    def net(q):
        return np.bincount(j,q,len(area))-np.bincount(i,q,len(area))
    # 微小面の流量発散を防ぐ。厚い部分は余剰質量を保持し移動度にだけ上限を設ける。
    steps = max(1,int(np.ceil(dt*(240 if quality=="bake" else 60))))
    step = dt/steps
    moved = 0.
    for _ in range(steps):
        h = kg/density_area
        smooth = np.minimum(h,.00015)
        pressure = normal_load*smooth-laplace*net(width*(smooth[i]-smooth[j]))
        diff = pressure[i]-pressure[j]+gravity_jump
        donor = np.where(diff>=0,i,j)
        # pow(h,3) は処理系によって最下位ビットが変わる。GPUと同じ順序で積を作る。
        h = smooth[donor]
        mobility = rho[donor]*(h*h*h)/(3*mu[donor])
        dm = c*width*mobility*diff*step
        out = np.bincount(donor,abs(dm),len(area))
        dm *= np.minimum(1,.45*kg/np.maximum(out,1e-30))[donor]
        kg += net(dm)
        moved += abs(dm).sum()
    return moved,kg/density_area
