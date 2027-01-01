"""立体のロフト、任意断面スイープ、縫合と面選択。"""
import numpy as np
from .kernel import (explore, bounds, inspect, TopoDS, gp_Pnt, gp_Dir, BRepBuilderAPI_MakeEdge,
                     BRepBuilderAPI_MakeWire, BRepBuilderAPI_MakeFace,
                     TopAbs_SHELL, TopAbs_EDGE, BRepLib, vector, Array1_double, Array1_int, BRepAdaptor_Surface)
from ..core.coords import m_to_mm, mm_to_m
from .features import sweep_frame, loop_points, spline_loop
from .nurbs import cartesian
from OCP.gp import gp_Circ, gp_Ax2
from OCP.collections import Array1_gp_Pnt
from OCP.Geom import Geom_BSplineCurve
from OCP.BRepBuilderAPI import BRepBuilderAPI_MakeSolid, BRepBuilderAPI_Sewing, BRepBuilderAPI_MakePolygon
from OCP.BRepOffsetAPI import BRepOffsetAPI_ThruSections, BRepOffsetAPI_MakePipe


def circle(p, normal, radius):
    axis = gp_Ax2(gp_Pnt(*p),gp_Dir(*normal))
    return BRepBuilderAPI_MakeWire(BRepBuilderAPI_MakeEdge(gp_Circ(axis,radius)).Edge()).Wire()


def profile(q,at,mm):
    from OCP.GC import GC_MakeArcOfCircle
    planar = q["op"]=="prism"
    def point(xy):
        x,y = mm(xy)
        return gp_Pnt(*(at+([x,y,0] if planar else [x,0,y])))
    wire = BRepBuilderAPI_MakeWire()
    pts = q["profile"]
    for a,b,mid in zip(pts,pts[1:],q.get("arcs",[None]*(len(pts)-1))):
        if mid is None:
            edge = BRepBuilderAPI_MakeEdge(point(a),point(b))
        else:
            arc = GC_MakeArcOfCircle(point(a),point(mid),point(b))
            if not arc.IsDone():
                raise ValueError("3点から円弧を作れません")
            edge = BRepBuilderAPI_MakeEdge(arc.Value())
        wire.Add(edge.Edge())
    outer = BRepBuilderAPI_MakeFace(wire.Wire(),True).Face()
    if not planar and bounds(outer)[0,0]<at[0]-1e-6:
        raise ValueError("断面が回転軸を越えます")
    face = BRepBuilderAPI_MakeFace(outer)
    normal = BRepAdaptor_Surface(outer).Plane().Axis().Direction().Coord()
    for bore in q.get("bores",[]):
        ring = circle(point(bore["center"]).Coord(),normal,mm(bore["radius"]))
        face.Add(TopoDS.Wire(ring.Reversed()))
    f = face.Face()
    inspect(f,False)
    return f


def loft(q, mm):
    tool = BRepOffsetAPI_ThruSections(True,q.get("ruled",False),1.e-6)
    tool.CheckCompatibility(False)
    for section in q["sections"]:
        at = mm(section["at"])
        if "radius" in section:
            wire = circle(at,[0,0,1],mm(section["radius"]))
        else:
            poly = BRepBuilderAPI_MakePolygon()
            for x,y in mm(section["profile"])[:-1]:
                poly.Add(gp_Pnt(*(at+[x,y,0])))
            poly.Close()
            wire = poly.Wire()
            inspect(BRepBuilderAPI_MakeFace(wire,True).Face(),False)
        tool.AddWire(wire)
    tool.Build()
    if not tool.IsDone():
        raise ValueError("断面を接続できません")
    return tool.Shape()


def spline3(c,scale):
    pts, = cartesian(c.h)
    poles = Array1_gp_Pnt(1,len(pts))
    for i,p in enumerate(pts*scale,1):
        poles.SetValue(i,gp_Pnt(*p))
    knots,counts = np.unique(c.knots,return_counts=True)
    spline = Geom_BSplineCurve(poles,vector(c.h[:,3],Array1_double),vector(knots,Array1_double),
                               vector(counts,Array1_int),c.degree,False)
    return spline


def oriented(loop,inner):
    p = loop_points(loop)
    area = np.sum(p[:-1,0]*p[1:,1]-p[:-1,1]*p[1:,0])
    if abs(area)<1e-16:
        raise ValueError("断面または境界の面積が0です")
    return p,(area>0)==inner


def spline_uv(loop,surf,inner):
    from OCP.Geom2d import Geom2d_BSplineCurve
    from OCP.collections import Array1_gp_Pnt2d
    from OCP.gp import gp_Pnt2d
    c = spline_loop(loop)
    pts, = cartesian(c.h)
    poles = Array1_gp_Pnt2d(1,len(pts))
    for i,p in enumerate(pts,1):
        poles.SetValue(i,gp_Pnt2d(*p[:2]))
    t,n = np.unique(c.knots,return_counts=True)
    crv = Geom2d_BSplineCurve(poles,vector(c.h[:,3],Array1_double),vector(t,Array1_double),
                              vector(n,Array1_int),c.degree,False)
    if oriented(loop,inner)[1]:
        crv.Reverse()
    edge = BRepBuilderAPI_MakeEdge(crv,surf,float(t[0]),float(t[-1])).Edge()
    return BRepBuilderAPI_MakeWire(edge).Wire()


def section_face(spec,scale,start,tangent,x):
    from OCP.gp import gp_Trsf, gp_Ax3, gp_Pln
    from OCP.BRepBuilderAPI import BRepBuilderAPI_Transform
    def wire(loop,inner):
        p,flip = oriented(loop,inner)
        if isinstance(loop,dict):
            edge = BRepBuilderAPI_MakeEdge(spline3(spline_loop(loop),scale)).Edge()
            result = BRepBuilderAPI_MakeWire(edge).Wire()
        else:
            poly = BRepBuilderAPI_MakePolygon()
            for a,b in p[:-1]*scale:
                poly.Add(gp_Pnt(a,b,0))
            poly.Close()
            result = poly.Wire()
        return TopoDS.Wire(result.Reversed()) if flip else result
    face = BRepBuilderAPI_MakeFace(gp_Pln(),wire(spec["outer"],False),True)
    for hole in spec.get("holes",[]):
        face.Add(wire(hole,True))
    for bore in spec.get("bores",[]):
        ring = circle(np.r_[bore["center"],0]*scale,[0,0,1],bore["radius"]*scale)
        face.Add(TopoDS.Wire(ring.Reversed()))
    local = face.Face()
    inspect(local,False)
    no_crossings(local)
    tr = gp_Trsf()
    tr.SetDisplacement(gp_Ax3(),gp_Ax3(gp_Pnt(*m_to_mm(start)),gp_Dir(*tangent),gp_Dir(*x)))
    return BRepBuilderAPI_Transform(local,tr,True).Shape()


def no_crossings(shape):
    from OCP.BOPAlgo import BOPAlgo_ArgumentAnalyzer
    check = BOPAlgo_ArgumentAnalyzer()
    check.SetShape1(shape)
    check.SelfInterMode = True
    check.Perform()
    if check.HasErrors() or check.HasFaulty():
        raise ValueError("自己交差を検出したか、自己交差検査が完了しませんでした")


def sweep(c, q, mm):
    from OCP.GeomFill import GeomFill_IsCorrectedFrenet
    start,tangent,x,_ = sweep_frame(q,c,mm_to_m(mm(1.)))
    spline = spline3(c,m_to_mm(1.))
    spine = BRepBuilderAPI_MakeWire(BRepBuilderAPI_MakeEdge(spline).Edge()).Wire()
    if "section" in q:
        face = section_face(q["section"],mm(1.),start,tangent,x)
    else:
        section = BRepBuilderAPI_MakeFace(circle(m_to_mm(start),tangent,mm(q["radius"])),True)
        if "inner" in q:
            ring = circle(m_to_mm(start),tangent,mm(q["inner"]))
            section.Add(TopoDS.Wire(ring.Reversed()))
        face = section.Face()
    pipe = BRepOffsetAPI_MakePipe(spine,face,GeomFill_IsCorrectedFrenet)
    if not pipe.IsDone():
        raise ValueError("経路に沿って断面を運べません")
    return pipe.Shape()


def cylindrical_patch(s,u,U,v,V):
    """平行に押し出した2次の円弧だけを円筒面へ戻す。"""
    from OCP.gp import gp_Ax3,gp_Cylinder
    flip = s.UDegree()==1
    if flip:
        u,U,v,V = v,V,u,U
    def point(a,b):
        return np.array((s.Value(b,a) if flip else s.Value(a,b)).Coord())
    # 円の式は有理2次なら分母を払って4次。5点以上で曲線全体を照合する。
    grid = np.linspace(u,U,9)
    lo,hi = [np.array([point(t,h) for t in grid]) for h in (v,V)]
    axis = hi[0]-lo[0]
    height = np.linalg.norm(axis)
    if height<1.e-7 or np.max(abs(hi-lo-axis))>1.e-9:
        return
    axis /= height
    a = lo-lo[0]
    if np.max(abs(a@axis))>1.e-9:
        return
    matrix = np.vstack((a[4],a[-1],axis))
    if abs(np.linalg.det(matrix))<1.e-9:
        return
    delta = np.linalg.solve(matrix,[a[4]@a[4]/2,a[-1]@a[-1]/2,0.])
    radius = np.linalg.norm(delta)
    if radius<1.e-7 or np.max(abs(np.linalg.norm(a-delta,axis=1)-radius))>1.e-9:
        return
    x = -delta/radius
    theta = np.unwrap(np.arctan2((a-delta)@np.cross(axis,x),(a-delta)@x))
    sign = np.sign(theta[-1])
    if not np.all(sign*np.diff(theta)>0):
        return
    base = gp_Ax3(gp_Pnt(*(lo[0]+delta)),gp_Dir(*axis),gp_Dir(*x))
    face = BRepBuilderAPI_MakeFace(gp_Cylinder(base,radius),min(0.,theta[-1]),
                                  max(0.,theta[-1]),0.,height).Face()
    return face.Reversed() if (sign<0)!=flip else face


def offset_shell(panels):
    """平面・円筒の4辺パッチを解析面に戻す。他の曲面とトリムは維持。"""
    from OCP.TopAbs import TopAbs_REVERSED
    seam = BRepBuilderAPI_Sewing(1.e-6)
    for f in panels:
        s = BRepAdaptor_Surface(f)
        if s.GetType().name=="GeomAbs_BSplineSurface" and sorted([s.NbUPoles(),s.NbVPoles()]) in ([2,2],[2,3]):
            from OCP.BRepTools import BRepTools
            from OCP.TopAbs import TopAbs_WIRE
            from OCP.BRepGProp import BRepGProp
            from OCP.GProp import GProp_GProps
            u,U,v,V = BRepTools.UVBounds_s(f)
            pts = [s.Value(x,y) for x,y in [(u,v),(U,v),(U,V),(u,V)]]
            a,b,c,d = np.array([p.Coord() for p in pts])
            normal = np.cross(b-a,d-a)
            def area(face):
                g = GProp_GProps()
                BRepGProp.SurfaceProperties_s(face,g,1.e-10)
                return g.Mass()
            simple = len(list(explore(f,TopAbs_WIRE)))==1 and len(list(explore(f,TopAbs_EDGE)))==4
            if simple:
                from OCP.BRepAdaptor import BRepAdaptor_Curve2d
                for raw in explore(f,TopAbs_EDGE):
                    edge = BRepAdaptor_Curve2d(TopoDS.Edge(raw),f)
                    uv = np.array([edge.Value(t).Coord() for t in
                                   np.linspace(edge.FirstParameter(),edge.LastParameter(),9)])
                    if not np.any(np.max(abs(uv[:,[0,0,1,1]]-[u,U,v,V]),axis=0)<=1.e-10):
                        simple = False
                        break
            if simple and sorted([s.UDegree(),s.VDegree()])==[1,2]:
                cylinder = cylindrical_patch(s,u,U,v,V)
                if cylinder is not None and np.isclose(area(cylinder),area(f),rtol=1.e-9,atol=1.e-9):
                    f = cylinder.Reversed() if f.Orientation()==TopAbs_REVERSED else cylinder
            elif (simple and s.NbUPoles()==s.NbVPoles()==2 and np.linalg.norm(normal)>1.e-10
                  and abs(normal@(c-a))<=1.e-9*np.linalg.norm(normal)):
                poly = BRepBuilderAPI_MakePolygon()
                for p in pts:
                    poly.Add(p)
                poly.Close()
                flat = BRepBuilderAPI_MakeFace(poly.Wire(),True).Face()
                if abs(area(flat)-area(f))<1.e-8:
                    f = flat.Reversed() if f.Orientation()==TopAbs_REVERSED else flat
        seam.Add(f)
    seam.Perform()
    shells = list(explore(seam.SewedShape(),TopAbs_SHELL))
    if len(shells)!=1 or seam.NbMultipleEdges() or len(list(explore(shells[0])))!=len(panels):
        raise ValueError("折れ目の両側を再接続できません")
    return shells[0]


def thicken(shape,wall,side,join):
    """片側ずつ曲率と閉鎖を検査し、中心面を指定した場合だけ両側を結合する。"""
    from OCP.BRepOffsetAPI import BRepOffsetAPI_MakeThickSolid
    from .kernel import BRepAlgoAPI_Fuse,TopAbs_SOLID
    from .thickness import check_offset,check_seams
    panels = list(explore(shape))
    seams = check_seams(panels,join) if len(panels)>1 else []
    crease = any(s["angle_deg"]>.01 for s in seams)
    source = offset_shell(panels) if crease else shape
    offsets = {"positive":[wall],"negative":[-wall],"both":[wall/2,-wall/2]}[side]
    checks = [check_offset(f,d) for d in offsets for f in panels]
    report = dict(samples=sum(c["samples"] for c in checks),min_scale=min(c["min_scale"] for c in checks),
                  faces=len(panels),by_face=checks,seams=seams,join=join,side=side,offsets_mm=offsets)
    def half(d):
        if crease:
            from OCP.BRepOffset import BRepOffset_MakeOffset
            from OCP.GeomAbs import GeomAbs_Arc, GeomAbs_Intersection
            tool = BRepOffset_MakeOffset()
            style = GeomAbs_Intersection if join=="intersection" else GeomAbs_Arc
            tool.Initialize(source,d,1.e-6,Join=style,Thickening=True)
            tool.MakeOffsetShape()
        else:
            tool = BRepOffsetAPI_MakeThickSolid()
            tool.MakeThickSolidBySimple(source,d)
        if not tool.IsDone():
            raise ValueError(f"{d:g} mm側の厚み付けに失敗しました")
        solid = TopoDS.Solid(tool.Shape())
        if not BRepLib.OrientClosedSolid_s(solid):
            raise ValueError("厚みを付けた面の内外を決められません")
        return solid
    if len(offsets)==1:
        report["offset_mm"] = offsets[0]
        return half(offsets[0]),report
    a,b = map(half,offsets)
    volumes = [inspect(s)["volume_mm3"] for s in (a,b)]
    op = BRepAlgoAPI_Fuse(a,b)
    if not op.IsDone():
        raise ValueError("中心面で両側を結合できません")
    solids = list(explore(op.Shape(),TopAbs_SOLID))
    if len(solids)!=1:
        raise ValueError("厚みの両側が単一の立体になりません")
    result = TopoDS.Solid(solids[0])
    if not np.isclose(inspect(result)["volume_mm3"],sum(volumes),rtol=1.e-6,atol=1.e-9):
        raise ValueError("中心面の両側で体積が重なります")
    report["side_volumes_mm3"] = volumes
    return result,report


def bounded_wall(q,source,bodies,mm):
    """端を止める面を固定し、表裏の交線を別々に求める。"""
    from OCP.BRep import BRep_Tool
    from OCP.Geom import Geom_OffsetSurface
    from OCP.TopAbs import TopAbs_REVERSED,TopAbs_IN
    from OCP.BRepClass import BRepClass_FaceClassifier
    from .kernel import BRepAlgoAPI_Cut,TopAbs_SOLID,gp_Pnt2d
    from .thickness import check_offset,check_seams
    shell = bodies[q["source"]]
    names = shell.stats["partition"]["face_sources"]
    panels = list(explore(shell.shape))
    seams = check_seams(panels,"intersection")
    wall = mm(q["thickness"])
    side = q.get("side","positive")
    offsets = {"positive":[0.,wall],"negative":[-wall,0.],"both":[-wall/2,wall/2]}[side]
    checks = [check_offset(f,d) for d in offsets if d for f in panels]
    ids = source["sources"]+q["limits"]
    select = dict(closed=True,inside=q["inside"],sources=ids,boundary=ids)
    marked = dict(zip(source["sources"],source["keep_uv"],strict=True))
    def layer(d):
        changed = {}
        if d:
            for name,f in zip(names,panels,strict=True):
                base = next(explore(bodies[name].shape))
                shift = -d if f.Orientation()==TopAbs_REVERSED else d
                surface = Geom_OffsetSurface(BRep_Tool.Surface_s(base),shift)
                changed[name] = BRepBuilderAPI_MakeFace(surface,1.e-7).Face()
        shape,history = intersect_panels(select,bodies,mm,changed)
        if len(history["face_sources"])!=len(ids):
            raise ValueError("端を止めた領域で面が複数に分かれました")
        for name,f in zip(history["face_sources"],explore(shape),strict=True):
            if name in marked:
                uv = gp_Pnt2d(*marked[name])
                if BRepClass_FaceClassifier(f,uv,1.e-8).State()!=TopAbs_IN:
                    raise ValueError(f"{name}: 端を止めた後の面にUV指定点がありません")
        return inspect(shape)["volume_mm3"],shape,history
    layers = [layer(d) for d in offsets]
    (small,inside,_),(large,outside,_) = sorted(layers,key=lambda item:item[0])
    cut = BRepAlgoAPI_Cut(outside,inside)
    if not cut.IsDone():
        raise ValueError("内外の差を計算できません")
    cut.SimplifyResult()
    solids = list(explore(cut.Shape(),TopAbs_SOLID))
    if len(solids)!=1:
        raise ValueError("端を止めた厚みが1立体になりません")
    result = TopoDS.Solid(solids[0])
    if not np.isclose(inspect(result)["volume_mm3"],large-small,rtol=1.e-6,atol=1.e-9):
        raise ValueError("内外の面が交差し、厚みが一部失われました")
    return result,dict(side=side,join="intersection",offsets_mm=offsets,faces=len(panels),
                       samples=sum(c["samples"] for c in checks),min_scale=min(c["min_scale"] for c in checks),
                       by_face=checks,seams=seams,limits=q["limits"],layers=[dict(volume_mm3=v,**h) for v,_,h in layers])


def intersect_panels(q,bodies,mm,changed=None):
    """全曲面を一度に分割。立体は内部点、開いた面は元のUVで選択する。"""
    from OCP.BOPAlgo import BOPAlgo_MakerVolume,BOPAlgo_Builder
    from OCP.BRepClass3d import BRepClass3d_SolidClassifier
    from OCP.BRepClass import BRepClass_FaceClassifier
    from OCP.TopAbs import TopAbs_IN,TopAbs_ON
    from .kernel import TopAbs_SOLID,gp_Pnt2d
    closed = q.get("closed",False)
    op = BOPAlgo_MakerVolume() if closed else BOPAlgo_Builder()
    op.SetNonDestructive(True)
    originals = {}
    for name in q["sources"]:
        face, = explore(bodies[name].shape)
        if changed and name in changed:
            face = changed[name]
        originals[name] = face
        op.AddArgument(face)
    op.Perform()
    if op.HasErrors() or op.Shape().IsNull():
        raise ValueError("自由曲面の一括交差に失敗しました")
    pieces = {}
    for name,face in originals.items():
        pieces[name] = [TopoDS.Face(f) for f in op.Modified(face)]
        if not pieces[name] and not op.IsDeleted(face):
            pieces[name] = [face]
    report = dict(pieces={name:len(fs) for name,fs in pieces.items()},warnings=op.HasWarnings())
    if closed:
        point = gp_Pnt(*mm(q["inside"]))
        cells = list(explore(op.Shape(),TopAbs_SOLID))
        selected = []
        for cell in cells:
            state = BRepClass3d_SolidClassifier(cell,point,1.e-6).State()
            if state==TopAbs_ON:
                raise ValueError("内部点が交差領域の境界上にあります")
            if state==TopAbs_IN:
                selected.append(cell)
        if len(selected)!=1:
            raise ValueError(f"閉領域{len(cells)}個のうち内部点を含む立体が{len(selected)}個です")
        shape = TopoDS.Solid(selected[0])
        report.update(cells=len(cells),inside_mm=point.Coord())
    else:
        chosen = []
        for name,uv in zip(q["sources"],q["keep_uv"],strict=True):
            kept = []
            for f in pieces[name]:
                state = BRepClass_FaceClassifier(f,gp_Pnt2d(*uv),1.e-8).State()
                if state==TopAbs_ON:
                    raise ValueError(f"{name}: UV指定点が境界上にあります")
                if state==TopAbs_IN:
                    kept.append(f)
            if len(kept)!=1:
                raise ValueError(f"{name}: UV指定点に対応する面が{len(kept)}枚です")
            chosen.append(kept[0])
        shape = sew_faces(chosen,False)
        report["keep_uv"] = q["keep_uv"]
    names = []
    for face in explore(shape):
        refs = [name for name,fs in pieces.items() if any(face.IsSame(f) for f in fs)]
        if len(refs)!=1:
            raise ValueError(f"交差後の面の由来が{len(refs)}件です")
        names.append(refs[0])
    if "boundary" in q and set(names)!=set(q["boundary"]):
        raise ValueError(f"交差後の境界面が指定と異なります {sorted(set(names))}")
    report["face_sources"] = names
    no_crossings(shape)
    return shape,report


def sew(q,bodies):
    return sew_faces([bodies[ref].shape for ref in q["sources"]],q.get("closed",False))


def sew_faces(faces,closed):
    tool = BRepBuilderAPI_Sewing(1e-6)
    for face in faces:
        tool.Add(face)
    tool.Perform()
    shape = tool.SewedShape()
    shells = list(explore(shape,TopAbs_SHELL))
    if (len(shells)!=1 or tool.NbMultipleEdges() or
            len(list(explore(shells[0])))!=len(faces)):
        raise ValueError("全ての面が1つの殻につながりません")
    if closed != (tool.NbFreeEdges()==0):
        raise ValueError(f"閉鎖指定と異なります。自由辺 {tool.NbFreeEdges()}")
    shell = TopoDS.Shell(shells[0])
    if not closed:
        return shell
    solid = BRepBuilderAPI_MakeSolid(shell).Solid()
    if not BRepLib.OrientClosedSolid_s(solid):
        raise ValueError("殻の向きを決められません")
    return solid


def anchored(faces,point):
    """選択点は平面の内側に限定。境界・穴・異なる高さの面には移さない。"""
    from OCP.BRepClass import BRepClass_FaceClassifier
    from OCP.TopAbs import TopAbs_IN
    p = gp_Pnt(*point)
    result = []
    for face in faces:
        s = BRepAdaptor_Surface(face)
        if s.GetType().name!="GeomAbs_Plane" or s.Plane().Distance(p)>1e-6:
            continue
        check = BRepClass_FaceClassifier()
        check.Perform(face,p,1e-6)
        if check.State()==TopAbs_IN:
            result.append(face)
    return result


def select(shape,q,anchor=None):
    axis = "xyz".index(q["axis"])
    value = bounds(shape)[int(q["end"]=="max"),axis]
    found = [f for f in explore(shape) if BRepAdaptor_Surface(f).GetType().name=="GeomAbs_Plane"
             and np.allclose(bounds(f)[:,axis],value,atol=1e-6,rtol=0)]
    if anchor is not None:
        found = anchored(found,anchor)
    if len(found)!=1:
        raise ValueError(f"選択面が{len(found)}枚です")
    return found[0]
