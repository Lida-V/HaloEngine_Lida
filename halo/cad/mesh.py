"""分割と検査。立体の辺は材質・法線で頂点を分ける前の位置で照合する。"""
import numpy as np
from ..core.geom import Part, Material, lin, weld
from ..core.coords import mm_to_m
from .kernel import explore, BRepAdaptor_Surface
from .refine import distances, poles, split
from OCP.TopAbs import TopAbs_REVERSED
from OCP.BRepMesh import BRepMesh_IncrementalMesh
from OCP.BRep import BRep_Tool
from OCP.BRepTools import BRepTools
from OCP.BRepLib import BRepLib_ToolTriangulatedShape
from OCP.TopLoc import TopLoc_Location

LIMITS = {"film":.05, "game":.25, "collision":.5}


def topology(vertices, triangles, closed, backend="numpy"):
    from . import edges
    shared = weld(vertices, 1e-9)
    boundary = edges.boundary(shared[triangles],len(vertices),backend)
    if closed and boundary:
        raise ValueError(f"立体が閉じていません {boundary}辺")
    return shared, boundary


def patch(face, limit):
    loc = TopLoc_Location()
    mesh = BRep_Tool.Triangulation_s(face, loc)
    if mesh is None or not mesh.HasUVNodes() or not mesh.NbTriangles():
        raise ValueError("三角分割に失敗しました")
    BRepLib_ToolTriangulatedShape.ComputeNormals_s(face, mesh)
    tr = loc.Transformation()
    ids = range(1, mesh.NbNodes()+1)
    p = np.array([mesh.Node(i).Transformed(tr).Coord() for i in ids])
    n = np.array([mesh.Normal(i).Transformed(tr).Coord() for i in ids])
    uv = np.array([mesh.UVNode(i).Coord() for i in ids])
    t = np.array([mesh.Triangle(i).Get() for i in range(1,mesh.NbTriangles()+1)]) - 1
    if face.Orientation() == TopAbs_REVERSED:
        n, t = -n, t[:, ::-1]
    # 辺の中点と重心から、曲面までの距離。全域の最大距離を保証しない。
    a = BRepAdaptor_Surface(face)
    if a.GetType().name == "GeomAbs_Plane":
        return p, n, uv, t, 0.
    p, n, uv, t = poles(a, face.Orientation() == TopAbs_REVERSED, p, n, uv, t)
    delta = 0.
    for w in ([.5,.5,0],[.5,0,.5],[0,.5,.5],[1/3]*3):
        ab = np.einsum("i,tij->tj", w, uv[t])
        delta = max(delta, float(distances(a, ab, np.einsum("i,tij->tj", w, p[t]), limit).max()))
    return p, n, uv, t, delta


def tessellate(body, name, color, target, backend="numpy"):
    """偏差と肉厚の両方を満たすまで同じ立体を細かく分割する。"""
    start = 0
    history = []
    refine_edges = False
    while True:
        part,ids,info,attempt = _mesh(body,name,color,target,backend,start,refine_edges)
        if "wall_probe" not in body.stats:
            return part,ids,info
        from .wall_mesh import verify
        spec = body.stats["wall_probe"]
        wall = verify(part,spec,backend)
        history.append(dict(triangles=len(part.T),deflection_mm=info["deflection_mm"],
                            edge_deflection_mm=info["edge_deflection_mm"],**wall))
        if (wall["endpoint_error_mm"]<=info["limit_mm"]+1e-5 and
                wall["minimum_mm"]>=spec["required_mm"]-1e-5):
            info.update(wall=wall,wall_attempts=history)
            return part,ids,info
        # 測線が内周の角をかすめ、弦から外れる場合は境界だけを先に細かくする。
        if wall["endpoint_error_mm"]>info["limit_mm"]:
            refine_edges = True
        start = attempt+1
        if start>=6 or len(part.T)>200000:
            raise ValueError(f"{name}: 分割後の肉厚または端点差が許容外です {wall}")


def parallel_sections(pairs):
    """全ての面が平面か一定方向への押し出しで、途中にノットを含む場合。"""
    found = False
    for _,face in pairs:
        s = BRepAdaptor_Surface(face)
        if s.GetType().name=="GeomAbs_Plane":
            continue
        if s.GetType().name!="GeomAbs_BSplineSurface":
            return False
        spline = s.BSpline()
        if s.NbUPoles()>64 or s.NbVPoles()>64:
            return False
        if s.NbUPoles()==s.NbVPoles()==3:
            # 2次で表した平面も含める。
            a = np.array([spline.Pole(i,j).Coord() for i in range(1,4) for j in range(1,4)])
            if np.linalg.matrix_rank(a-a[0],tol=1.e-10)<=2:
                continue
        if s.NbVPoles()!=2 and s.NbUPoles()!=2:
            return False
        flip = s.NbVPoles()!=2
        count = s.NbVPoles() if flip else s.NbUPoles()
        rows = np.array([[spline.Pole(*( (j,i) if flip else (i,j) )).Coord() for j in (1,2)]
                         for i in range(1,count+1)])
        shifts = rows[:,1]-rows[:,0]
        if np.max(abs(shifts-shifts[0]))>1.e-9 or spline.IsURational() or spline.IsVRational():
            return False
        found |= (spline.NbVKnots() if flip else spline.NbUKnots())>2
    return found


def _mesh(body,name,color,target,backend,start,refine_edges=False):
    limit = LIMITS[target]
    if body.stats["solids"]:
        lo,hi = np.asarray(body.stats["bounds_mm"])
        limit = min(limit,float((hi-lo).min())*.1)
    if "wall_mm" in body.stats:
        limit = min(limit,body.stats["wall_mm"]*.1)
    for cyl in body.stats["cylinders"]:
        limit = min(limit, cyl["radius_mm"]*.2)
    shape, pairs = split(body.shape)
    ruled = parallel_sections(pairs)
    for attempt in range(start,6):
        BRepTools.Clean_s(shape)
        d = limit / (2**attempt)
        angle = min(.55,.16*(d/.05)**.5)
        edge_d = d
        if refine_edges:
            from OCP.IMeshTools import IMeshTools_Parameters
            params = IMeshTools_Parameters()
            edge_d = d/128
            params.Deflection,params.Angle = edge_d,angle/np.sqrt(128)
            params.DeflectionInterior,params.AngleInterior = d,angle*2
            operation = BRepMesh_IncrementalMesh(shape,params)
        elif ruled and attempt==0:
            # まず輪郭の弦で分割。面内の誤差判定は下のpatchで通常どおり実施する。
            from OCP.IMeshTools import IMeshTools_Parameters
            params = IMeshTools_Parameters()
            params.Deflection,params.Angle = d,angle
            params.ControlSurfaceDeflection = False
            params.MinSize = min(.001,d/10)
            operation = BRepMesh_IncrementalMesh(shape,params)
        else:
            operation = BRepMesh_IncrementalMesh(shape,d,False,angle,False)
        if not operation.IsDone():
            raise ValueError("三角分割未完了")
        xyz, normals, coords, triangles, mats, face_ids, labels = [], [], [], [], [], [], []
        colors = [color]
        offset = 0
        max_delta = 0.
        original = list(explore(body.shape))
        for i, f in pairs:
            p, n, uv, t, err = patch(f, limit)
            max_delta = max(max_delta, err)
            label, tint = f"{name}/face{i}", color
            for key, wall, paint in body.walls:
                if wall.IsSame(original[i]):
                    label, tint = key, paint or color
            if tint not in colors:
                colors.append(tint)
            if i == len(labels):
                labels.append(label)
            xyz.append(p)
            normals.append(n)
            coords.append(uv)
            triangles.append(t + offset)
            mats.extend([colors.index(tint)] * len(t))
            face_ids.extend([i] * len(t))
            offset += len(p)
        if max_delta <= limit:
            break
    else:
        raise ValueError(f"{name}: 標本偏差 {max_delta:g} mm が上限 {limit:g} mmを超えます")
    v = mm_to_m(np.concatenate(xyz))
    t = np.concatenate(triangles)
    n = np.concatenate(normals)
    if not np.isfinite(v).all() or not np.isfinite(n).all():
        raise ValueError("非有限の位置または法線です")
    # 球の極で別々のUVが同じ位置に集まる。面積ゼロだけを除いて閉鎖を再検査。
    a, b, c = v[t].transpose(1, 0, 2)
    keep = np.linalg.norm(np.cross(b-a, c-a), axis=1) > 1e-22
    if not keep.any() or len(np.unique(np.asarray(face_ids)[keep])) != len(labels):
        raise ValueError("面全体がつぶれています")
    t, mats, face_ids = t[keep], np.asarray(mats)[keep], np.asarray(face_ids)[keep]
    shared, boundary = topology(v, t, bool(body.stats["solids"]), backend)
    materials = [Material(f"{name}.{i}", lin(c), role="metal", double=True) for i,c in enumerate(colors)]
    part = Part(name, v, t, materials, mats, N=n, uv=np.concatenate(coords), weld=shared)
    info = dict(triangles=len(t), zero_area_removed=int((~keep).sum()), boundary_edges=boundary, sampled_mm=max_delta,
                limit_mm=limit, deflection_mm=d, faces_by_index=labels, colors=colors)
    info["edge_deflection_mm"] = edge_d
    return part, np.array(face_ids, dtype=np.int32), info, attempt
