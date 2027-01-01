"""NS09　元の面とその三角網の最短距離を両側から標本検査。単位mm。"""
import numpy as np
from ..core.coords import m_to_mm


def nearest(p, tris):
    """三角内部への垂線と3辺への最近点のうち最短のもの。"""
    def dot(a,b):
        return np.einsum("ij,ij->i",a,b)
    a,b,c = tris.transpose(1,0,2)
    n = np.cross(b-a,c-a)
    inside = np.ones(len(tris),bool)
    best = np.inf
    for x,y in ((a,b),(b,c),(c,a)):
        d = y-x
        v = p-x
        inside &= dot(np.cross(d,v),n)>=0
        proj = v - np.clip(dot(v,d)/dot(d,d),0,1)[:,None]*d
        best = min(best,dot(proj,proj).min())
    if inside.any():
        best = min(best,(dot(n,p-a)[inside]**2/dot(n,n)[inside]).min())
    return float(np.sqrt(best))


def distances(body,part,faces):
    from .kernel import explore, BRepAdaptor_Surface
    from OCP.BRepExtrema import BRepExtrema_DistShapeShape
    from OCP.BRepBuilderAPI import BRepBuilderAPI_MakeVertex
    from OCP.gp import gp_Pnt
    vmax = smax = count = 0
    for i,f in enumerate(explore(body.shape)):
        t = part.T[faces==i]
        tri = m_to_mm(part.V[t])
        surface = BRepAdaptor_Surface(f)
        # 最大の三角形と面全体に散らした標本。曲面側の点はトリム内であることを確認。
        a,b,c = tri.transpose(1,0,2)
        largest = np.argmax(np.linalg.norm(np.cross(b-a,c-a),axis=1))
        normals = part.N[t]
        bend = np.argmax(np.linalg.norm(normals-normals.mean(1,keepdims=True),axis=2).max(1))
        def distance(point):
            vertex = BRepBuilderAPI_MakeVertex(gp_Pnt(*point)).Vertex()
            d = BRepExtrema_DistShapeShape(vertex,f)
            if not d.IsDone():
                raise ValueError(f"面{i}の最近点を取得できません")
            return d.Value(),d.PointOnShape2(1).Coord()
        for k in np.unique(np.r_[largest,bend,np.linspace(0,len(t)-1,12,dtype=int)]):
            for w in ([1/3]*3,[.5,.5,0],[.5,0,.5],[0,.5,.5]):
                dst,_ = distance(w @ tri[k])
                vmax = max(vmax,dst)
                uv = w @ part.uv[t[k]]
                _,p = distance(surface.Value(*uv).Coord())
                smax = max(smax,nearest(np.array(p),tri))
                count += 1
    return dict(samples_each=count,mesh_to_face_mm=vmax,face_to_mesh_mm=smax)
