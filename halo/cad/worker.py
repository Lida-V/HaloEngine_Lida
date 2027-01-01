"""OCCTとSTEPの標準出力はこのプロセスに隔離する。"""
import json
import sys
from pathlib import Path
import numpy as np
from .design import parse, read
from .kernel import (build, exchange, inspect, Body, STEPControl_Reader, IFSelect_RetDone,
                     OCP, target)
from .mesh import tessellate
from .nurbs import Curve
from ..core.coords import m_to_mm


def run(source, dest, purpose, options):
    from . import exchange as io
    report = dict(target=purpose, platform=target, ocp=OCP.__version__, outputs={}, curves={},
                  edges=options["edges"])
    if source.suffix == ".iges":
        if options["assembly"]:
            raise ValueError("IGESには組立階層がありません")
        bodies = {"imported":io.read_iges(source)}
        values, outputs = {}, {"imported":"#a6bac9"}
    elif source.suffix == ".step" and options["assembly"]:
        values, bodies, outputs, report["assembly"] = {}, {}, {}, []
        for i,(tree,color,shape,walls) in enumerate(io.read_assembly(source,True),1):
            name = f"part_{i}"
            bodies[name] = Body(shape,walls,inspect(shape,False))
            outputs[name] = "#a6bac9" if color is None else io.rgb_hex(color)
            report["assembly"].append(dict(id=name,path=tree,linear_rgb=color,painted_faces=len(walls)))
    elif source.suffix == ".step":
        reader = STEPControl_Reader()
        if reader.ReadFile(str(source)) != IFSelect_RetDone or not reader.TransferRoots():
            raise ValueError("STEPを読み込めません")
        shape = reader.OneShape()
        bodies = {"imported":Body(shape, [], inspect(shape, False))}
        values, outputs = {}, {"imported":"#a6bac9"}
    else:
        doc = read(source)
        rows, values, outputs = parse(doc)
        bodies = build(rows, values, doc["unit"],options["edges"])
        if options["assembly"]:
            (dest/"xde").mkdir()
            groups = {r["id"]:r.get("group","") for r in doc["outputs"]}
            report["assembly"] = io.assembly(dest/"xde/assembly.step", bodies, outputs, groups)
        for name,q in rows.items():
            if q["op"]=="join_surface":
                from .continuity import frame, measure, stripes
                left, draft, _ = frame(values[q["left"]], values[q["right"]], q)
                _, result, _ = frame(values[q["left"]], values[name], q)
                images = stripes(left, draft, result, 24 if options["audit"] else 1)
                first = next(images)
                first.save(dest/(name+".stripes.png"))
                if options["audit"]:
                    first.save(dest/(name+".stripes.gif"),save_all=True,append_images=images,duration=60,loop=0)
                report.setdefault("joins",{})[name] = dict(before=measure(left, draft),
                                                           after=measure(left, result))
    for name in outputs:
        if isinstance(values.get(name), Curve):
            c = values[name]
            t = np.unique(np.r_[np.linspace(c.knots[0], c.knots[-1], 257), c.knots])
            p, tangent = c.evaluate(t)
            report["curves"][name] = dict(t=t.tolist(), points_mm=m_to_mm(p).tolist(),
                                          tangent_mm=m_to_mm(tangent).tolist())
            continue
        b = bodies[name]
        if options.get("min_wall_mm") is not None and b.stats["solids"]:
            from .form import no_crossings
            from .thickness import probe
            required = options["min_wall_mm"]
            stats = dict(b.stats)
            if not stats.get("self_check"):
                no_crossings(b.shape)
                stats["self_check"] = True
            previous = stats.get("wall_probe",{})
            search = options.get("wall_search","standard")
            if previous.get("search")=="extended":
                search = "extended"
            if previous.get("required_mm",0)<required or previous.get("search")!=search:
                try:
                    measured = probe(b.shape,7,max(required,previous.get("required_mm",0)),search,options["edges"])
                except ValueError as exc:
                    raise ValueError(f"{name}: {exc}") from exc
                stats.update(wall_probe=measured,wall_mm=min(measured["minimum_mm"],stats.get("wall_mm",np.inf)))
            b = Body(b.shape,b.walls,stats)
        info = dict(b.stats)
        if options["iges"] and not b.stats["solids"]:
            info["iges"] = io.iges(dest/(name+".iges"), b)
        if options["step"]:
            path = dest / (name+".step")
            again = inspect(exchange(b.shape, path), bool(b.stats["solids"]))
            d = float(np.abs(np.array(again["bounds_mm"]) - b.stats["bounds_mm"]).max())
            dv = abs(again["volume_mm3"] - b.stats["volume_mm3"])/max(b.stats["volume_mm3"], 1e-12)
            if d > .01 or dv > 1e-5 or again["solids"] != b.stats["solids"]:
                raise ValueError(f"{name}: STEP往復で形状が変化しました {d:g} mm, 体積差率 {dv:g}")
            from .cylinder_check import match
            try:
                pairs = match(b.stats["cylinders"], again["cylinders"])
            except ValueError as exc:
                raise ValueError(f"{name}: STEP往復で円筒面の照合に失敗しました。{exc}") from exc
            info["step"] = dict(bounds_error_mm=d, volume_relative=dv, result=again, cylinder_match=pairs)
        part, faces, info["mesh"] = tessellate(b, name, outputs[name], purpose, options["edges"])
        if options["audit"]:
            from .audit import distances
            info["distance"] = distances(b,part,faces)
            if max(info["distance"][k] for k in ("mesh_to_face_mm","face_to_mesh_mm"))>info["mesh"]["limit_mm"]:
                raise ValueError(f"{name}: 双方向の距離標本が上限を超えました")
        np.savez_compressed(dest/(name+".npz"), V=part.V, N=part.N, T=part.T, mat=part.mat,
                            uv=part.uv, weld=part.weld, face_ids=faces)
        report["outputs"][name] = info
    if options["iges"] and not any("iges" in r for r in report["outputs"].values()):
        raise ValueError("IGESに出力できる開いた面がありません")
    if options.get("min_wall_mm") is not None and not any(r["solids"] for r in report["outputs"].values()):
        raise ValueError("肉厚検査には閉じた立体が必要です")
    (dest/"report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False), "utf8")


if __name__ == "__main__":
    run(Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3], json.loads(sys.argv[4]))
