"""経路上に置いた複数の断面を通るスイープ。各内周は独立に運ぶ。"""
import numpy as np
from .features import station_layout
from ..core.coords import mm_to_m, m_to_mm
from .kernel import (BRepBuilderAPI_MakeWire, BRepBuilderAPI_MakeEdge, BRepAlgoAPI_Cut,
                     TopoDS, explore, inspect, TopAbs_EDGE, BRepLib, TopAbs_SOLID)
from .form import section_face, spline3, no_crossings
from OCP.BRepOffsetAPI import BRepOffsetAPI_MakePipeShell
from OCP.TopAbs import TopAbs_WIRE
from OCP.gp import gp_Dir, gp_Pnt
from OCP.TopExp import TopExp


def pipe(curve,q,scale):
    times, frames = station_layout(q,curve,mm_to_m(scale))
    stations = q["stations"]
    closed = np.array_equal(frames[0][0],frames[-1][0])
    spine = BRepBuilderAPI_MakeWire()
    spline = spline3(curve,m_to_mm(1.))
    for a,b in zip(times,times[1:]):
        spine.Add(BRepBuilderAPI_MakeEdge(spline,a,b).Edge())
    path = spine.Wire()
    edges = [TopoDS.Edge(e) for e in explore(path,TopAbs_EDGE)]
    vertices = [TopExp.FirstVertex_s(e,True) for e in edges]+[TopExp.LastVertex_s(edges[-1],True)]
    profiles = []
    for item,axes in zip(stations,frames,strict=True):
        face = section_face(item["section"],scale,*axes)
        profiles.append([TopoDS.Wire(w) for w in explore(face,TopAbs_WIRE)])

    def solid(rings):
        tool = BRepOffsetAPI_MakePipeShell(path)
        tool.SetMode(False)
        tool.SetTolerance(1.e-6,1.e-6,1.e-5)
        # 閉路の最初と最後は同じ頂点。二重登録すると立体化に失敗する。
        end = -1 if closed else None
        for ring,v in zip(rings[:end],vertices[:end],strict=True):
            tool.Add(ring,v,False,False)
        tool.Build()
        if not tool.IsDone() or not tool.MakeSolid():
            raise ValueError("指定断面を通る管を閉じられません")
        body = TopoDS.Solid(tool.Shape())
        if not BRepLib.OrientClosedSolid_s(body):
            raise ValueError("管の内外を決められません")
        inspect(body)
        no_crossings(body)
        return body

    groups = zip(*profiles,strict=True)
    result = solid(next(groups))
    for rings in groups:
        cutter = solid(rings)
        expected = inspect(result)["volume_mm3"]-inspect(cutter)["volume_mm3"]
        cut = BRepAlgoAPI_Cut(result,cutter)
        if not cut.IsDone():
            raise ValueError("可変断面の穴を作れません")
        result = cut.Shape()
        actual = inspect(result)
        if actual["solids"]!=1 or not np.isclose(actual["volume_mm3"],expected,rtol=1e-6,atol=1e-6):
            raise ValueError("経路途中で穴が外周または別の穴と交差しています")
        result = next(explore(result,TopAbs_SOLID))
    # 指定断面の輪上の点が実際の側面に載るか。両端のふたとの距離では代用しない。
    from OCP.BRepAdaptor import BRepAdaptor_Curve
    from OCP.BRepExtrema import BRepExtrema_DistShapeShape
    from OCP.BRepBuilderAPI import BRepBuilderAPI_MakeVertex
    from OCP.BRep import BRep_Builder
    from OCP.TopoDS import TopoDS_Compound
    from .kernel import BRepAdaptor_Surface
    builder = BRep_Builder()
    sides = TopoDS_Compound()
    builder.MakeCompound(sides)
    for face in explore(result):
        surface = BRepAdaptor_Surface(face)
        if not closed and surface.GetType().name=="GeomAbs_Plane":
            plane = surface.Plane()
            if any(abs(plane.Axis().Direction().XYZ().Dot(gp_Dir(*z).XYZ()))>1-1e-9 and
                   plane.Distance(gp_Pnt(*m_to_mm(p)))<1e-6 for p,z,_ in (frames[0],frames[-1])):
                continue
        builder.Add(sides,face)
    errors = []
    for rings in profiles:
        worst = 0.
        for ring in rings:
            for edge in explore(ring,TopAbs_EDGE):
                a = BRepAdaptor_Curve(TopoDS.Edge(edge))
                for t in np.linspace(a.FirstParameter(),a.LastParameter(),5):
                    point = BRepBuilderAPI_MakeVertex(a.Value(t)).Vertex()
                    distance = BRepExtrema_DistShapeShape(point,sides)
                    if not distance.IsDone():
                        raise ValueError("断面と生成した側面を照合できません")
                    worst = max(worst,distance.Value())
        if worst>.01:
            raise ValueError(f"指定断面からのずれ {worst:.6g} mm が0.01 mmを超えました")
        errors.append(worst)
    return result,dict(closed=closed,t=times,max_error_mm=errors,
                       centers_mm=[m_to_mm(p).tolist() for p,_,_ in frames])
