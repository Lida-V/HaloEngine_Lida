"""NS16　XDEの組立と部品色、開いた面のIGES交換。"""
import numpy as np
from .kernel import IFSelect_RetDone, inspect, Body, explore, bounds, GProp_GProps, BRepGProp
from .cylinder_check import match
from ..core.geom import lin
from OCP.TCollection import TCollection_ExtendedString as Text
from OCP.TDocStd import TDocStd_Document
from OCP.TDF import TDF_Label
from OCP.TDataStd import TDataStd_Name as Name
from OCP.XCAFDoc import (XCAFDoc_DocumentTool as DT, XCAFDoc_ShapeTool as ST,
                        XCAFDoc_ColorTool as CT, XCAFDoc_ColorSurf as SURF, XCAFDoc_ColorGen as GEN)
from OCP.Quantity import Quantity_Color as Color, Quantity_TOC_RGB
from OCP.collections import Sequence_TDF_Label as Seq
from OCP.TopLoc import TopLoc_Location
from OCP.STEPCAFControl import STEPCAFControl_Writer, STEPCAFControl_Reader
from OCP.IGESControl import IGESControl_Writer, IGESControl_Reader


def document():
    doc = TDocStd_Document(Text("XmlXCAF"))
    return doc, DT.ShapeTool_s(doc.Main()), DT.ColorTool_s(doc.Main())


def label_name(label):
    n = Name()
    return n.Get().ToExtString() if label.FindAttribute(Name.GetID_s(),n) else ""


def rgb_hex(color):
    c = np.clip(color,0,1)
    rgb = np.where(c<=.0031308,12.92*c,1.055*c**(1/2.4)-.055)
    return "#"+bytes(np.rint(255*rgb).astype("uint8")).hex()


def read_assembly(path,with_faces=False):
    doc, shapes, colors = document()
    reader = STEPCAFControl_Reader()
    if reader.ReadFile(str(path))!=IFSelect_RetDone or not reader.Transfer(doc):
        raise ValueError("XDE読込に失敗しました")
    roots = Seq()
    shapes.GetFreeShapes(roots)
    leaves = []
    def visit(label, parents, pos):
        if len(parents)>32:
            raise ValueError("部品の階層が深すぎます")
        key = label_name(label)
        if ST.IsAssembly_s(label):
            children = Seq()
            ST.GetComponents_s(label,children)
            for i in range(1,children.Length()+1):
                child = children.Value(i)
                other = TDF_Label()
                if not ST.GetReferredShape_s(child,other):
                    raise ValueError("参照部品がありません")
                visit(other,parents+[key],pos.Multiplied(ST.GetLocation_s(child)))
        else:
            col = Color()
            value = None
            if CT.GetColor_s(label,SURF,col) or CT.GetColor_s(label,GEN,col):
                value = [col.Red(),col.Green(),col.Blue()]
            local = ST.GetShape_s(label)
            walls = []
            if with_faces or value is None:
                faces = list(explore(local))
                for i,face in enumerate(faces):
                    ref = TDF_Label()
                    if shapes.FindSubShape(label,face,ref) and (
                            CT.GetColor_s(ref,SURF,col) or CT.GetColor_s(ref,GEN,col)):
                        tint = rgb_hex([col.Red(),col.Green(),col.Blue()])
                        if value is None or tint!=rgb_hex(value):
                            walls.append((f"xde/face{i}",face.Moved(pos),tint))
                # 単独面はSTEP再読込時に殻で包まれ、色が子面に移ることがある。
                if value is None and len(faces)==len(walls)==1:
                    value = [col.Red(),col.Green(),col.Blue()]
                    walls = []
            leaf = (parents+[key],value,local.Moved(pos))
            if with_faces:
                leaf += (walls,)
            leaves.append(leaf)
    for i in range(1,roots.Length()+1):
        visit(roots.Value(i),[],TopLoc_Location())
    if not leaves:
        raise ValueError("組立に部品がありません")
    return leaves


def assembly(path, bodies, outputs, groups):
    doc, shapes, colors = document()
    root = shapes.NewShape()
    Name.Set_s(root,Text("Halo"))
    folders = {():root}
    expected = {}
    for name, tint in outputs.items():
        if name not in bodies:
            continue
        group = groups.get(name,[])
        group = [group] if isinstance(group,str) and group else list(group)
        prefix = ()
        for entry in group:
            key = prefix+(entry,)
            if key not in folders:
                folders[key] = shapes.NewShape()
                Name.Set_s(folders[key],Text(entry,True))
                shapes.AddComponent(folders[prefix],folders[key],TopLoc_Location())
            prefix = key
        label = shapes.AddShape(bodies[name].shape,False)
        Name.Set_s(label,Text(name,True))
        colors.SetColor(label,Color(*lin(tint),Quantity_TOC_RGB),SURF)
        for _,face,paint in bodies[name].walls:
            if paint and paint.lower()!=tint.lower():
                child = shapes.AddSubShape(label,face)
                if child.IsNull():
                    raise ValueError(f"{name}: 着色面を部品へ登録できません")
                colors.SetColor(child,Color(*lin(paint),Quantity_TOC_RGB),SURF)
        shapes.AddComponent(folders[prefix],label,TopLoc_Location())
        expected[name] = ["Halo",*group,name]
    if not expected:
        raise ValueError("STEP組立には面または立体が必要です")
    shapes.UpdateAssemblies()
    writer = STEPCAFControl_Writer()
    if not writer.Transfer(doc) or writer.Write(str(path))!=IFSelect_RetDone:
        raise ValueError("XDE出力に失敗しました")
    rows = []
    for tree, color, shape, walls in read_assembly(path,True):
        name = tree[-1]
        if expected.pop(name,None)!=tree or color is None:
            raise ValueError(f"STEPの階層または色が変化しました {tree}")
        delta = float(np.abs(lin(outputs[name])-color).max())
        stats = inspect(shape,False)
        b = bodies[name].stats
        err = float(np.abs(np.subtract(stats["bounds_mm"],b["bounds_mm"])).max())
        if (delta>1e-5 or err>.01 or stats["solids"]!=b["solids"] or
                not np.isclose(stats["volume_mm3"],b["volume_mm3"],rtol=1e-5)):
            raise ValueError(f"XDE再読込差 {tree} {delta} {err}")
        face_count = check_colors(bodies[name],outputs[name],walls)
        try:
            pairs = match(b["cylinders"],stats["cylinders"])
        except ValueError as exc:
            raise ValueError(f"STEP往復で円筒面が一致しません {tree}: {exc}") from exc
        rows.append(dict(path=tree,linear_rgb=color,color_error=delta,bounds_error_mm=err,painted_faces=face_count,
                         cylinder_match=pairs,cylinders=stats["cylinders"]))
    if expected:
        raise ValueError("STEP組立から部品が欠落しました")
    return rows


def check_colors(body,base,walls):
    """STEPで面順が変わっても色・外形・重心・面積が一致するものだけ対応付ける。"""
    def signature(face):
        g = GProp_GProps()
        BRepGProp.SurfaceProperties_s(face,g,1.e-9)
        return np.r_[bounds(face).ravel(),g.CentreOfMass().Coord()],g.Mass()
    remaining = [(t,*signature(f)) for _,f,t in walls]
    for key,f,color in body.walls:
        if not color or color.lower()==base.lower():
            continue
        p,area = signature(f)
        candidates = [i for i,(t,q,a) in enumerate(remaining) if t==color.lower()
                      and np.max(abs(p-q))<=.01 and np.isclose(a,area,rtol=1.e-5)]
        if len(candidates)!=1:
            raise ValueError(f"STEP往復で着色面 {key} の対応が{len(candidates)}件です")
        remaining.pop(candidates[0])
    if remaining:
        raise ValueError("STEP往復で着色面が増えました")
    return len(walls)


def open_shell(shape):
    """IGESの面群を縫い直す。独立した面・閉じた箱・多重辺は対象外。"""
    from OCP.BRepBuilderAPI import BRepBuilderAPI_Sewing
    from .kernel import TopAbs_SHELL,TopAbs_SOLID,TopoDS,TopAbs_FACE,TopAbs_EDGE,TopExp_Explorer
    from OCP.TopAbs import TopAbs_VERTEX
    if (TopExp_Explorer(shape,TopAbs_EDGE,TopAbs_FACE).More()
            or TopExp_Explorer(shape,TopAbs_VERTEX,TopAbs_EDGE).More()):
        raise ValueError("IGESに独立した曲線または点が含まれています")
    faces = list(explore(shape))
    if not faces or next(explore(shape,TopAbs_SOLID),None) is not None:
        raise ValueError("IGESには開いた面を指定してください")
    if len(faces)==1:
        return faces[0]
    sew = BRepBuilderAPI_Sewing(1.e-6)
    for face in faces:
        sew.Add(face)
    sew.Perform()
    result = sew.SewedShape()
    shells = list(explore(result,TopAbs_SHELL))
    if (len(shells)!=1 or sew.NbMultipleEdges() or not sew.NbFreeEdges()
            or len(list(explore(shells[0])))!=len(faces)):
        raise ValueError("IGESの全ての面が1つの開いた殻になりません")
    return TopoDS.Shell(shells[0])


def read_iges(path):
    reader = IGESControl_Reader()
    if reader.ReadFile(str(path))!=IFSelect_RetDone or not reader.TransferRoots():
        raise ValueError("IGES読込に失敗しました")
    shape = open_shell(reader.OneShape())
    return Body(shape,[],inspect(shape,False))


def shell_signature(shape):
    from .kernel import TopAbs_EDGE
    from OCP.TopAbs import TopAbs_WIRE
    from OCP.BRep import BRep_Tool
    from .kernel import TopoDS
    # 重心・面積・外形・輪数で対応面を決め、隣り合う面同士の共有辺を照合する。
    rows,shared,edges = [],{},{}
    for i,face in enumerate(explore(shape)):
        props = GProp_GProps()
        BRepGProp.SurfaceProperties_s(face,props,1.e-9)
        rows.append((props.Mass(),len(list(explore(face,TopAbs_WIRE))),
                     np.r_[props.CentreOfMass().Coord(),bounds(face).ravel()]))
        for raw in explore(face,TopAbs_EDGE):
            edge = TopoDS.Edge(raw)
            if BRep_Tool.Degenerated_s(edge):
                continue
            bucket = edges.setdefault(hash(edge),[])
            for previous,j in bucket:
                if i!=j and previous.IsSame(edge):
                    shared[(j,i)] = shared.get((j,i),0)+1
            bucket.append((edge,i))
    return rows,shared


def iges(path, body):
    from scipy.optimize import linear_sum_assignment
    if body.stats["solids"]:
        raise ValueError("IGESには開いた面を指定してください")
    writer = IGESControl_Writer("MM",0)
    if not writer.AddShape(body.shape) or not writer.Write(str(path)):
        raise ValueError("IGES出力に失敗しました")
    again = read_iges(path)
    err = float(np.abs(np.subtract(again.stats["bounds_mm"],body.stats["bounds_mm"])).max())
    a,first = shell_signature(body.shape)
    b,second = shell_signature(again.shape)
    if len(a)!=len(b):
        raise ValueError("IGES再読込で面数が変わりました")
    areas = np.array([r[0] for r in a])
    other = np.array([r[0] for r in b])
    delta = abs(other.sum()-areas.sum())/max(areas.sum(),1.e-12)
    cost = np.empty((len(a),len(b)))
    for i,(area,loops,x) in enumerate(a):
        for j,(after,count,y) in enumerate(b):
            cost[i,j] = max(np.max(abs(x-y))/.01,abs(after-area)/max(area,1.e-12)/1.e-5,
                            2 if count!=loops else 0)
    idx,order = linear_sum_assignment(cost)
    if err>.01 or delta>1.e-5 or cost[idx,order].max()>1:
        raise ValueError(f"IGES再読込で面の位置・面積または輪が変化しました。外形差 {err} mm、面積差率 {delta}")
    if {tuple(sorted((order[i],order[j]))):n for (i,j),n in first.items()}!=second:
        raise ValueError("IGES再読込で面の接続が変わりました")
    return dict(bounds_error_mm=err,faces=len(a),loops=sum(r[1] for r in a),
                shared_edges=sum(first.values()),area_relative=float(delta))
