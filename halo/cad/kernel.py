"""OCCT接続。長さはこのモジュールの中だけmm。作業プロセス内で使う。"""
from dataclasses import dataclass
from pathlib import Path
import platform
import sys
import numpy as np
from ..core.coords import m_to_mm
from .nurbs import Curve, Surface, cartesian

target = f"{sys.platform}-{platform.machine().lower()}-cp{sys.version_info.major}{sys.version_info.minor}"
site = Path(__file__).resolve().parents[2] / "work/NS02" / target
if not (site / "OCP/__init__.py").is_file():
    raise RuntimeError(f"{target}: 制作用OCPがありません。engine/setup_cad.py を確認してください")
sys.path.insert(0, str(site))
try:
    import OCP
finally:
    sys.path.pop(0)
if not Path(OCP.__file__).resolve().is_relative_to(site) or OCP.__version__ != "8.0.1.2":
    raise RuntimeError("OCPの版または読込先が違います")

from OCP.gp import gp_Pnt, gp_Vec, gp_Ax1, gp_Dir, gp_Pnt2d, gp_Dir2d
from OCP.BRepPrimAPI import (BRepPrimAPI_MakeBox, BRepPrimAPI_MakeCylinder,
                             BRepPrimAPI_MakePrism, BRepPrimAPI_MakeRevol)
from OCP.BRepAlgoAPI import BRepAlgoAPI_Cut, BRepAlgoAPI_Fuse, BRepAlgoAPI_Common
from OCP.BRepBuilderAPI import (BRepBuilderAPI_MakeFace,
                                BRepBuilderAPI_MakeEdge, BRepBuilderAPI_MakeWire)
from OCP.BRepFilletAPI import BRepFilletAPI_MakeFillet, BRepFilletAPI_MakeChamfer
from OCP.BRepCheck import BRepCheck_Analyzer
from OCP.BRepGProp import BRepGProp
from OCP.BRepBndLib import BRepBndLib
from OCP.BRepLib import BRepLib
from OCP.Bnd import Bnd_Box
from OCP.GProp import GProp_GProps
from OCP.TopAbs import TopAbs_FACE, TopAbs_EDGE, TopAbs_SOLID, TopAbs_SHELL
from OCP.TopoDS import TopoDS
from OCP.TopExp import TopExp_Explorer
from OCP.Geom import Geom_BSplineSurface
from OCP.Geom2d import Geom2d_Line
from OCP.collections import Array2_gp_Pnt, Array2_double, Array1_double, Array1_int
from OCP.BRepAdaptor import BRepAdaptor_Surface
from OCP.STEPControl import STEPControl_Writer, STEPControl_Reader, STEPControl_AsIs
from OCP.IFSelect import IFSelect_RetDone


def explore(shape, kind=TopAbs_FACE):
    it = TopExp_Explorer(shape, kind)
    while it.More():
        item = it.Current()
        yield TopoDS.Face(item) if kind == TopAbs_FACE else item
        it.Next()


def bounds(shape):
    b = Bnd_Box()
    BRepBndLib.AddOptimal_s(shape, b, False, False)
    return np.array([b.CornerMin().Coord(), b.CornerMax().Coord()])


def inspect(shape, solid=True):
    if shape.IsNull() or not BRepCheck_Analyzer(shape).IsValid():
        raise ValueError("境界表現が不正です")
    solids = list(explore(shape, TopAbs_SOLID))
    faces = list(explore(shape))
    if not faces or (solid and not solids):
        raise ValueError("体積のある共通部がありません" if solid else "面がありません")
    volume = 0.
    for body in solids:
        g = GProp_GProps()
        BRepGProp.VolumeProperties_s(body, g, 1e-9)
        if not np.isfinite(g.Mass()) or g.Mass() <= 0:
            raise ValueError("正の体積を持たない立体です")
        volume += g.Mass()
    cylinders = []
    for face in faces:
        a = BRepAdaptor_Surface(face)
        if a.GetType().name == "GeomAbs_Cylinder":
            c = a.Cylinder()
            props = GProp_GProps()
            BRepGProp.SurfaceProperties_s(face, props, 1e-9)
            center, area = props.CentreOfMass().Coord(), props.Mass()
            if not np.isfinite(center).all() or not np.isfinite(area) or area <= 0:
                raise ValueError("円筒面の重心または面積が不正です")
            cylinders.append(dict(radius_mm=c.Radius(), axis=c.Axis().Direction().Coord(),
                                  origin_mm=c.Location().Coord(), centroid_mm=center, area_mm2=area))
    return dict(solids=len(solids), shells=len(list(explore(shape, TopAbs_SHELL))),
                faces=len(faces), volume_mm3=volume, bounds_mm=bounds(shape).tolist(), cylinders=cylinders)


def exchange(shape, path):
    writer = STEPControl_Writer()
    if writer.Transfer(shape, STEPControl_AsIs) != IFSelect_RetDone or writer.Write(str(path)) != IFSelect_RetDone:
        raise ValueError("STEP出力に失敗しました")
    reader = STEPControl_Reader()
    if reader.ReadFile(str(path)) != IFSelect_RetDone or not reader.TransferRoots():
        raise ValueError("STEP再読込に失敗しました")
    return reader.OneShape()


def vector(values, cls):
    a = cls(1, len(values))
    for i, v in enumerate(values):
        a.SetValue(i+1, v.item())
    return a


def surface(s):
    p, = cartesian(s.h)
    nu, nv = p.shape[:2]
    poles = Array2_gp_Pnt(1, nu, 1, nv)
    weights = Array2_double(1, nu, 1, nv)
    for i, j in np.ndindex(nu, nv):
        poles.SetValue(i+1, j+1, gp_Pnt(*m_to_mm(p[i, j])))
        weights.SetValue(i+1, j+1, s.h[i, j, 3])
    u, mu = np.unique(s.u.t, return_counts=True)
    v, mv = np.unique(s.v.t, return_counts=True)
    return Geom_BSplineSurface(poles, weights, vector(u, Array1_double), vector(v, Array1_double),
                               vector(mu, Array1_int), vector(mv, Array1_int), s.u.k, s.v.k)


def trimmed(s, outer, holes, bores=()):
    surf = surface(s)
    def wire(loop, inner):
        if isinstance(loop,dict):
            from .form import spline_uv
            poles = np.asarray(loop["points"])
            if np.any(poles<[s.u.t[0],s.v.t[0]]) or np.any(poles>[s.u.t[-1],s.v.t[-1]]):
                raise ValueError("トリム制御点が曲面外です")
            return spline_uv(loop,surf,inner)
        pts = np.array(loop, float)
        if np.any(pts < [s.u.t[0], s.v.t[0]]) or np.any(pts > [s.u.t[-1], s.v.t[-1]]):
            raise ValueError("トリム境界が曲面外です")
        area = np.sum(pts[:-1, 0]*pts[1:, 1] - pts[:-1, 1]*pts[1:, 0])
        if (area > 0) == inner:
            pts = pts[::-1]
        w = BRepBuilderAPI_MakeWire()
        for a, b in zip(pts, pts[1:]):
            line = Geom2d_Line(gp_Pnt2d(*a), gp_Dir2d(*(b-a)))
            w.Add(BRepBuilderAPI_MakeEdge(line, surf, 0., np.linalg.norm(b-a)).Edge())
        return w.Wire()
    face = BRepBuilderAPI_MakeFace(surf, wire(outer, False), True)
    for hole in holes:
        face.Add(wire(hole, True))
    for bore in bores:
        from OCP.Geom2d import Geom2d_Circle
        from OCP.gp import gp_Ax2d
        p,r = np.array(bore["center"]),bore["radius"]
        if np.any(p-r<[s.u.t[0],s.v.t[0]]) or np.any(p+r>[s.u.t[-1],s.v.t[-1]]):
            raise ValueError("円形内周が曲面外です")
        circle = Geom2d_Circle(gp_Ax2d(gp_Pnt2d(*p),gp_Dir2d(1.,0.)),r,False)
        edge = BRepBuilderAPI_MakeEdge(circle,surf,0.,2*np.pi).Edge()
        face.Add(BRepBuilderAPI_MakeWire(edge).Wire())
    f = face.Face()
    if not BRepLib.BuildCurves3d_s(f):
        raise ValueError("曲面上の境界を復元できません")
    return f


@dataclass
class Body:
    shape: object
    walls: list
    stats: dict


def _side_gaps(shape, positions, radius, bottom, top):
    """穴をあける前の外周・内周（既存の穴を含む）までの余白。単位はmm。"""
    from OCP.BRep import BRep_Builder
    from OCP.TopoDS import TopoDS_Compound
    from OCP.BRepExtrema import BRepExtrema_DistShapeShape
    sides, builder = TopoDS_Compound(), BRep_Builder()
    builder.MakeCompound(sides)
    for face in explore(shape):
        surface = BRepAdaptor_Surface(face)
        if (surface.GetType().name == "GeomAbs_Plane" and
                abs(surface.Plane().Axis().Direction().Z()) > 1-1e-12):
            continue
        builder.Add(sides, face)
    gaps = []
    for i,xy in enumerate(positions):
        line = BRepBuilderAPI_MakeEdge(gp_Pnt(*xy,bottom-1.), gp_Pnt(*xy,top+1.)).Edge()
        gap = BRepExtrema_DistShapeShape(line, sides)
        if not gap.IsDone() or gap.Value() <= radius+1e-7:
            raise ValueError(f"穴{i}と板の側面の間に隙間を確保できません")
        gaps.append(gap.Value()-radius)
    return gaps


def build(rows, values, unit,backend="numpy"):
    from . import form
    def mm(x):
        return m_to_mm(x) if unit == "m" else np.asarray(x, float) if isinstance(x, list) else x
    bodies = {}
    for name, q in rows.items():
        op = q["op"]
        if isinstance(values[name], Curve):
            continue
        at = mm(q.get("at", [0, 0, 0]))
        parents, tool, cut_walls = [], None, []
        solid = not isinstance(values[name], Surface) and op != "trim" and (op!="sew" or q.get("closed",False))
        try:
            if isinstance(values[name], Surface):
                shape = BRepBuilderAPI_MakeFace(surface(values[name]), 1e-7).Face()
            elif op == "loft":
                shape = form.loft(q,mm)
            elif op=="sweep" and "stations" in q:
                from .variable import pipe
                shape,station_report = pipe(values[q["source"]],q,mm(1.))
            elif op == "sweep":
                shape = form.sweep(values[q["source"]],q,mm)
            elif op == "sew":
                if "inside" in q or "keep_uv" in q:
                    shape,partition = form.intersect_panels(q,bodies,mm)
                else:
                    shape = form.sew(q,bodies)
            elif op in ("paint","wall_check"):
                shape = bodies[q["source"]].shape
            elif op == "trim":
                shape = trimmed(values[q["source"]], q["outer"], q.get("holes", []),q.get("bores",[]))
            elif op == "box":
                shape = BRepPrimAPI_MakeBox(gp_Pnt(*at), *mm(q["size"])).Shape()
            elif op == "extrude_solid":
                face = bodies[q["source"]].shape
                direction = gp_Vec(*mm(q["vector"]))
                shape = BRepPrimAPI_MakePrism(face, direction).Shape()
            elif op=="thicken":
                wall_mm = mm(q["thickness"])
                if "limits" in q:
                    shape,offset_report = form.bounded_wall(q,rows[q["source"]],bodies,mm)
                else:
                    shape,offset_report = form.thicken(bodies[q["source"]].shape,wall_mm,
                                                       q.get("side","positive"),q.get("join","smooth"))
            elif op == "shell":
                from OCP.BRepOffsetAPI import BRepOffsetAPI_MakeThickSolid
                from OCP.collections import List_TopoDS_Shape
                base = bodies[q["source"]]
                parents = [base]
                lo, hi = bounds(base.shape)
                wall_mm = mm(q["thickness"])
                from OCP.GeomAbs import GeomAbs_Arc, GeomAbs_Intersection
                removed = q.get("openings",[dict(axis="z",end="max")])
                remain = np.full(3,2)
                for choice in removed:
                    remain["xyz".index(choice["axis"])] -= 1
                if not remain.any() or np.any(remain*wall_mm >= hi-lo-1e-6):
                    raise ValueError("肉厚が外形に対して大きすぎます")
                opening = List_TopoDS_Shape()
                for choice in removed:
                    opening.Append(form.select(base.shape,choice))
                tool = BRepOffsetAPI_MakeThickSolid()
                join = GeomAbs_Intersection if q.get("join")=="intersection" else GeomAbs_Arc
                tool.MakeThickSolidByJoin(base.shape,opening,-wall_mm,1e-5,Join=join)
            elif op == "cylinder":
                from OCP.gp import gp_Ax2
                shape = BRepPrimAPI_MakeCylinder(gp_Ax2(gp_Pnt(*at), gp_Dir(0,0,1)),
                                                 mm(q["radius"]), mm(q["height"])).Shape()
            elif op in ("prism", "revolve"):
                f = form.profile(q,at,mm)
                if op == "prism":
                    shape = BRepPrimAPI_MakePrism(f, gp_Vec(0,0,mm(q["height"]))).Shape()
                else:
                    axis = gp_Ax1(gp_Pnt(*at), gp_Dir(0,0,1))
                    shape = BRepPrimAPI_MakeRevol(f, axis, np.deg2rad(q["degrees"])).Shape()
            elif op in ("hole","hole_pattern","hole_grid"):
                from OCP.gp import gp_Ax2
                from .hole_pattern import centers
                from .hole_clearance import measure
                base = bodies[q["source"]]
                parents = [base]
                lo, hi = bounds(base.shape)
                positions = mm([q["center"]] if op=="hole" else centers(q))
                r = mm(q["radius"])
                sides = _side_gaps(base.shape, positions, r, lo[2], hi[2])
                clearance = measure(positions, r, sides, mm(q.get("min_clearance",0)))
                if op != "hole":
                    from OCP.BRep import BRep_Builder
                    from OCP.TopoDS import TopoDS_Compound
                    builder, cutter = BRep_Builder(), TopoDS_Compound()
                    builder.MakeCompound(cutter)
                # 1回の差演算で全穴を加工し、入力順の名前を各円筒面に対応させる。
                for i,xy in enumerate(positions):
                    axis = gp_Ax2(gp_Pnt(*xy, lo[2]-1.), gp_Dir(0,0,1))
                    bit = BRepPrimAPI_MakeCylinder(axis, r, hi[2]-lo[2]+2.).Shape()
                    wall = next(f for f in explore(bit) if BRepAdaptor_Surface(f).GetType().name == "GeomAbs_Cylinder")
                    label = name+"/wall"
                    if op != "hole":
                        builder.Add(cutter, bit)
                        if op == "hole_grid":
                            row, col = divmod(i, q["columns"])
                            label += f"/{row}/{col}"
                        else:
                            label += f"/{i}"
                    else:
                        cutter = bit
                    cut_walls.append((label, wall, q.get("color")))
                tool = BRepAlgoAPI_Cut(base.shape, cutter)
            elif op in ("fillet", "chamfer"):
                base = bodies[q["source"]]
                parents = [base]
                tool = (BRepFilletAPI_MakeFillet if op == "fillet" else BRepFilletAPI_MakeChamfer)(base.shape)
                edges = []
                for e in explore(base.shape, TopAbs_EDGE):
                    if not any(e.IsSame(old) for old in edges):
                        edges.append(e)
                        tool.Add(mm(q.get("radius", q.get("width"))), TopoDS.Edge(e))
                tool.Build()
            else:
                a, b = parents = [bodies[q[k]] for k in ("left", "right")]
                factory = {"union":BRepAlgoAPI_Fuse, "difference":BRepAlgoAPI_Cut,
                           "intersection":BRepAlgoAPI_Common}[op]
                tool = factory(a.shape, b.shape)
            walls = []
            if op=="wall_check":
                walls = list(bodies[q["source"]].walls)
            if op == "paint":
                points = q.get("anchors",[q.get("anchor")])
                selected = []
                for i,point in enumerate(points):
                    face = form.select(shape,q,mm(point) if point is not None else None)
                    if any(face.IsSame(other) for other in selected):
                        raise ValueError(f"選択点{i}が選択済みの面に重なります")
                    selected.append(face)
                walls = [w for w in bodies[q["source"]].walls if not any(w[1].IsSame(f) for f in selected)]
                for i,face in enumerate(selected):
                    label = name+"/face"+(f"/{i}" if "anchors" in q else "")
                    walls.append((label,face,q["color"]))
            if tool is not None:
                if not tool.IsDone():
                    raise ValueError("立体演算に失敗しました")
                shape = tool.Shape()
                faces = list(explore(shape))
                inherited = [w for parent in parents for w in parent.walls]
                inherited.extend(cut_walls)
                for label, old, tint in inherited:
                    candidates = [old, *tool.Modified(old)]
                    found = [face for face in faces if any(face.IsSame(x) for x in candidates)]
                    origin = rows[label.split("/")[0]]
                    if "anchor" in origin:
                        found = form.anchored(found,mm(origin["anchor"]))
                    if "anchors" in origin:
                        point = origin["anchors"][int(label.rsplit("/",1)[1])]
                        found = form.anchored(found,mm(point))
                    if len(found) != 1:
                        if op in ("hole_pattern","hole_grid"):
                            raise ValueError(f"{label}: 内壁または選択面が{len(found)}面になりました。穴の位置・外周・既存の穴との重なりを確認してください")
                        raise ValueError(f"{label}: 参照先が{len(found)}面です")
                    if any(found[0].IsSame(w[1]) for w in walls):
                        raise ValueError(f"{label}: 別の選択面と統合されました")
                    walls.append((label, found[0], tint))
            stats = inspect(shape, solid)
            if op=="sew" and ("inside" in q or "keep_uv" in q):
                stats.update(partition=partition,self_check=True)
            if op=="thicken" and "partition" in bodies[q["source"]].stats:
                offset_report["source_partition"] = bodies[q["source"]].stats["partition"]
            if op in ("shell","thicken","wall_check") or (op=="sweep" and ("section" in q or "stations" in q)):
                form.no_crossings(shape)
                stats["self_check"] = True
            if op in ("shell","thicken"):
                stats["wall_mm"] = wall_mm
                if op=="thicken":
                    stats["offset"] = offset_report
            elif op=="sweep" and "stations" in q:
                stats["stations"] = station_report
            elif op=="sweep" and "inner" in q:
                stats["wall_mm"] = mm(q["radius"])-mm(q["inner"])
            elif op=="paint":
                # 色だけを変えても分割時の肉厚検査を維持する。
                source_stats = bodies[q["source"]].stats
                stats.update({k:source_stats[k] for k in ("wall_mm","wall_probe","offset","self_check","stations")
                              if k in source_stats})
            elif op=="wall_check":
                from .thickness import probe
                for key in ("offset","stations","partition"):
                    if key in bodies[q["source"]].stats:
                        stats[key] = bodies[q["source"]].stats[key]
                info = probe(shape,q.get("samples",7),mm(q["minimum"]),q.get("search","standard"),backend)
                stats["wall_probe"] = info
                stats["wall_mm"] = min(bodies[q["source"]].stats.get("wall_mm",np.inf),info["minimum_mm"])
            elif parents:
                limits = [b.stats["wall_mm"] for b in parents if "wall_mm" in b.stats]
                if limits:
                    stats["wall_mm"] = min(limits)
            if op in ("hole","hole_pattern","hole_grid"):
                stats["clearance"] = clearance
                removed = base.stats["volume_mm3"] - stats["volume_mm3"]
                expected = len(positions)*np.pi*r*r*(hi[2]-lo[2])
                if not np.isclose(removed, expected, rtol=1e-6, atol=1e-8):
                    raise ValueError("穴が外周または空洞に重なります。貫通穴は平行な平板用です")
                if op != "hole":
                    # 合計体積では小さな欠けを見落とすので、各穴の側面積も調べる。
                    for label, face, _ in walls[-len(positions):]:
                        props = GProp_GProps()
                        BRepGProp.SurfaceProperties_s(face, props, 1e-9)
                        if not np.isclose(props.Mass(), 2*np.pi*r*(hi[2]-lo[2]), rtol=1e-6, atol=1e-8):
                            raise ValueError(f"{label}: 穴の側面が欠けています")
                    from .hole_grid import gap
                    stats[op] = dict(centers_mm=positions.tolist(),radius_mm=r,removed_mm3=removed,
                                     min_gap_mm=gap(positions,r))
                    if op == "hole_grid":
                        stats[op].update(rows=q["rows"], columns=q["columns"],
                                         stagger=q.get("stagger",0))
                    else:
                        stats[op].update(count=q["count"], pitch_radius_mm=mm(q["pitch_radius"]),
                                         start_deg=q.get("angle",0), sweep_deg=q.get("sweep_deg",360))
            bodies[name] = Body(shape, walls, stats)
        except Exception as exc:
            raise ValueError(f"{name} ({op}): {exc}") from exc
    return bodies
