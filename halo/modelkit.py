# Copyright (c) 2026 Lida
"""制作コアの環境診断・網目と動作の編集。座標は世界系、単位は m。"""
import argparse
import json
import math
import platform
import sys
from pathlib import Path
from tempfile import TemporaryDirectory


def example():
    """灯台。窓枠を細くし、入口を正面（−Y）に置く。"""
    # 高さ、半径、直前の輪との間の材質
    rings = [(0, .48, 0), (.08, .48, 0), (.12, .44, 0), (.14, .44, 3),
             (.14, .38, 0), (.55, .34, 1), (.82, .31, 2), (1.12, .28, 1),
             (1.35, .25, 2), (1.4, .37, 0), (1.45, .37, 0), (1.47, .37, 3),
             (1.47, .22, 0), (1.52, .22, 0), (1.79, .22, 4), (1.83, .22, 0),
             (1.83, .31, 0), (1.86, .31, 0), (2.04, .045, 2), (2.10, .045, 3)]
    palette = [[.018, .052, .105], [.98, .89, .68], [.85, .055, .027],
               [.9, .45, .065], [1., .74, .16]]
    vertices, faces, materials = [], [], []
    n = 24
    for k, (z, r, color) in enumerate(rings):
        for i in range(n):
            angle = math.radians(-90 + 30*(i//2) + (12 if i % 2 else -12))
            vertices.append([round(r*math.cos(angle), 8), round(r*math.sin(angle), 8), z])
            if k:
                a, b = (k-1)*n+i, (k-1)*n+(i+1)%n
                faces.append([a, b, b+n, a+n])
                dark = (color == 4 and i % 2) or (k == 5 and i == 0)
                materials.append(0 if dark else color)
    faces.extend([list(reversed(range(n))), list(range(len(vertices)-n, len(vertices)))])
    materials.extend([0, 3])
    steps = [dict(id="spire", op="move", ids=[f"f{len(faces)-1}"],
                  delta=[0, 0, .08], targets=["film", "game"]),
             dict(id="detail", op="subdiv", scheme="linear", targets=["film"])]
    return dict(vertices=vertices, faces=faces, palette=palette, materials=materials, steps=steps)


def unique(pairs):
    obj = dict(pairs)
    if len(obj) != len(pairs):
        raise ValueError("JSONのキーが重複しています")
    return obj


def evaluate(spec, target, cursor, **surface_options):
    from .modeling import Mesh, History
    from .kit.batch_mesh import KitSurface

    def triples(rows):
        return isinstance(rows, list) and rows and all(
            isinstance(row, list) and len(row) == 3 and
            all(type(x) in (float, int) and math.isfinite(x) for x in row) for row in rows)

    if not isinstance(spec, dict) or set(spec) - {"vertices", "faces", "palette", "materials", "steps"}:
        raise ValueError("設計は vertices, faces, palette, materials, steps のみ指定できます")
    v, f = spec.get("vertices"), spec.get("faces")
    if not triples(v) or not isinstance(f, list) or not f:
        raise ValueError("vertices に有限の3成分、faces に1面以上を指定してください")
    if any(not isinstance(row, list) or any(type(i) is not int for i in row) for row in f):
        raise ValueError("面の頂点番号は整数の配列です")
    colors = spec.get("palette", [[.7, .7, .7]])
    if not triples(colors) or any(not 0 <= x <= 1 for rgb in colors for x in rgb):
        raise ValueError("palette は0〜1の線形RGBです")
    m = spec.get("materials", [0]*len(f))
    if not isinstance(m, list) or any(type(i) is not int or not 0 <= i < len(colors) for i in m):
        raise ValueError("materials の材質番号を確認してください")
    steps = spec.get("steps", [])
    if not isinstance(steps, list):
        raise ValueError("steps は配列です")
    history = History(KitSurface(Mesh(v, f, m), **surface_options), steps, target)
    shape = history.seek(len(steps) if cursor is None else cursor)
    issues = {k: ids for k, ids in shape.audit().items() if ids}
    if issues:
        raise ValueError(f"編集後の網目に問題があります {issues}")
    applied = [s["id"] for s in steps[:history.cursor] if target in s.get("targets", [target])]
    return shape, colors, dict(target=target, cursor=history.cursor, applied=applied)


def geometry(writer, shape, colors, attributes=None, targets=None):
    """単体・複数部品で同じ単精度検査と面の対応を使う。"""
    import numpy as np
    from .core import coords

    mesh = shape.mesh()
    tri, source = mesh.triangulate()
    xyz = coords.world_to_glb(mesh.vertices)
    with np.errstate(over="raise", invalid="raise"):
        packed = xyz.astype(np.float32)
        restored = packed.astype(float)

        def normals(points):
            a, b, c = points[tri].transpose(1, 0, 2)
            return np.cross(b-a, c-a)

        if not (np.sum(normals(xyz)*normals(restored), axis=1) > 0).all():
            raise ValueError("GLBの単精度化で三角形が潰れるか反転します")

    pos = writer.acc(packed, "VEC3", 34962, mm=True)
    groups, primitives = [], []
    mats = mesh.materials[source]
    batches = {}
    for row, slot in enumerate(mats):
        batches.setdefault(int(slot), []).append(row)
    for i in range(len(colors)):
        if i not in batches:
            continue
        rows = batches[i]
        indices = writer.acc(tri[rows].astype(np.uint32).ravel(), "SCALAR", 34963)
        primitives.append(dict(attributes=dict(POSITION=pos, **(attributes or {})), indices=indices, material=i))
        if targets:
            primitives[-1]["targets"] = targets
        groups.append(dict(material=i, face_ids=[shape.fid[j] for j in source[rows]]))
    error = np.linalg.norm(coords.glb_to_world(restored)-mesh.vertices, axis=1)
    report = dict(vertices=len(xyz), faces=len(mesh.faces), triangles=len(tri),
                  max_error_mm=float(coords.m_to_mm(error.max())), vertex_ids=shape.ids, primitives=groups)
    return primitives, report


def export(shape, colors, path):
    from .kit.scene import CheckedWriter
    writer = CheckedWriter()
    for rgb in colors:
        writer.j["materials"].append(dict(pbrMetallicRoughness=dict(
            baseColorFactor=[*rgb, 1.], metallicFactor=0., roughnessFactor=.7)))
    primitives, report = geometry(writer, shape, colors)
    writer.j["meshes"].append(dict(primitives=primitives))
    writer.j["nodes"].append(dict(mesh=0))
    writer.j["scenes"][0]["nodes"].append(0)
    writer.save_checked(path)
    return dict(report, roundtrip=True)


def doctor(full):
    report = dict(ok=False, system=platform.system(), python=platform.python_version(),
                  full=full, core=False, advanced=False)
    try:
        import numpy as np
        report["numpy"] = np.__version__
        from .modeling import skin_weights
        sample = dict(vertices=[[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0]],
                      faces=[[0, 1, 2, 3]], steps=[dict(id="lift", op="move", delta=[0, 0, .5])])
        shape, colors, _ = evaluate(sample, "film", 1)
        with TemporaryDirectory() as tmp:
            info = export(shape, colors, Path(tmp)/"check.glb")
            from .kit.scene import write
            probe = dict(sample, materials=["mat"], bone="root", morphs={"up": [[0, 0, 1]]*4},
                         uv=[[0, 0], [1, 0], [1, 1], [0, 1]])
            scene = dict(parts={"a": probe, "b": probe}, palette={"mat": {}},
                         bones={"root": dict(position=[0, 0, 0])},
                         clips={"test": dict(times=[0, 1], morphs={"a": {"up": [0, 1]}})})
            checked = write(scene, Path(tmp), Path(tmp)/"scene.glb")
            report["scene"] = checked["part_count"] == 2 and checked["triangles"] == 4
            if not report["scene"]:
                raise ValueError("複数部品の出力結果が不一致")
            from .kit.import_glb import load_glb
            imported, notes = load_glb(Path(tmp)/"scene.glb")
            restored = write(imported, Path(tmp), Path(tmp)/"restored.glb")
            report["import_glb"] = (not notes and restored["triangles"] == checked["triangles"]
                                    and restored["clips"] == ["test"] and restored["bones"] == ["root"])
            if not report["import_glb"]:
                raise ValueError("GLBの編集用読込に失敗しました")
        _, w = skin_weights({"a": [3], "b": [1]}, {"a": 0, "b": 1}, 1)
        if (info["triangles"] != 2 or not np.all(shape.values[:, 2] == .5)
                or not np.allclose(w, [[.75, .25, 0, 0]])):
            raise ValueError("履歴・三角化・骨の重みの結果が不一致")
        report["core"] = True
    except Exception as exc:
        report["error"] = f"制作コア（NumPy必須）: {exc}"
        return report
    try:
        import scipy
        report["scipy"] = scipy.__version__
        from .modeling.fit import fit_midpoint
        from .modeling.regions import contact_regions
        faces = [[0, 1, 2], [0, 2, 3]]
        groups = contact_regions(faces, faces, [(0, 0), (1, 1)])
        weights = fit_midpoint([[[0, 0, 0], [1, 0, 0]]], [[.25, 0, 0]], [.5, .5])
        if len(groups) != 1 or not np.allclose(weights, [.75, .25]):
            raise ValueError("接触領域・中点補正の結果が不一致")
        report["advanced"] = True
    except Exception as exc:
        report["advanced_error"] = f"接触領域と中点補正（SciPy必須）: {exc}"
    report["ok"] = report["advanced"] or not full
    return report


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"), object_pairs_hook=unique)


def open_design(path):
    if path.suffix.lower() in (".glb",".gltf"):
        from .kit.import_glb import load_glb
        return load_glb(path)
    return read(path), []


def produce(spec, folder, path, target="film", cursor=None):
    if isinstance(spec, dict) and "parts" in spec:
        from .kit.scene import write
        return write(spec, folder, path, target, cursor)
    shape, colors, meta = evaluate(spec, target, cursor)
    return dict(meta, **export(shape, colors, path))


def save_design(spec, path):
    text = json.dumps(spec, indent=2, ensure_ascii=False, allow_nan=False)
    with path.open("x", encoding="utf-8") as file:
        file.write(text)


def build(spec, folder, out, target="film", cursor=None, views=False, clip=None, time=0., compression=None, quality=False):
    if out.exists():
        raise FileExistsError(f"新しい出力先を指定してください {out}")
    out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=out.parent) as tmp:
        stage = Path(tmp)
        meta = produce(spec, folder, stage/"model.glb", target, cursor)
        if compression:
            from .kit.encode import compress
            meta["compression"] = compress(stage/"model.glb",compression)
        if views:
            from .kit.preview import sheet
            sheet(stage/"model.glb", clip, time, quality).save(stage/"views.png")
        save_design(meta, stage/"report.json")
        out.mkdir()
        for path in stage.iterdir():
            path.rename(out/path.name)
    return dict(ok=True, out=str(out), **{k: v for k, v in meta.items()
                                         if k not in ("vertex_ids", "primitives", "parts")})


def main():
    try:
        from .license import notify_startup
        notify_startup(sys.argv[1:])
    except ImportError:
        pass
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    check = commands.add_parser("doctor", help="制作コアと追加機能の動作を診断")
    check.add_argument("--full", action="store_true", help="SciPyを使う追加機能も必須とする")
    init = commands.add_parser("init", help="灯台または動く風車の設計を新規作成")
    init.add_argument("design", type=Path)
    init.add_argument("--scene", action="store_true", help="材質・骨・変形付きの風車")
    desk = commands.add_parser("desk", help="設計を制作机で開く")
    desk.add_argument("design", type=Path, nargs="?", help="JSON・GLB・glTF。省略時は風車の見本")
    ingest = commands.add_parser("import-glb", help="GLB・glTFから編集用の設計を新規作成")
    ingest.add_argument("glb", type=Path)
    ingest.add_argument("--save", type=Path, required=True)
    edit = commands.add_parser("edit", help="設計の値を変更し、再生可能な別版を保存")
    edit.add_argument("design", type=Path)
    edit.add_argument("--set", nargs=2, metavar=("JSON_POINTER", "JSON"), action="append", required=True)
    edit.add_argument("--save", type=Path, required=True)
    run = commands.add_parser("build", help="編集を再生し、GLBと面の対応表を新規出力")
    run.add_argument("design", type=Path)
    run.add_argument("--out", required=True, type=Path)
    run.add_argument("--target", choices=("film", "game", "physics"), default="film")
    run.add_argument("--cursor", type=int, help="先頭からの操作数（省略時は全履歴）")
    run.add_argument("--quality", action="store_true", help="精密な材質・透過を確認図に反映")
    run.add_argument("--views", action="store_true", help="4方向と無地の確認図も出力（Pillow）")
    run.add_argument("--clip", help="確認図の動作名")
    run.add_argument("--compress", choices=("meshopt","khr","draco"), help="圧縮したGLBを復号検査して保存")
    run.add_argument("--time", type=float, default=0., help="確認図の秒数")
    args = parser.parse_args()
    try:
        if args.command == "doctor":
            result = doctor(args.full)
        elif args.command == "init":
            if args.scene:
                from .kit.sample import example as windmill
                save_design(windmill(), args.design)
            else:
                save_design(example(), args.design)
            result = dict(ok=True, design=str(args.design))
        elif args.command == "desk":
            from .kit.desk import open_desk
            open_desk(args.design)
            return 0
        elif args.command == "import-glb":
            from .kit.import_glb import load_glb
            if args.save.suffix.lower() != ".json":
                raise ValueError("保存先は新しい.jsonを指定してください")
            spec, notes = load_glb(args.glb)
            with TemporaryDirectory() as tmp:
                report = produce(spec, args.save.parent, Path(tmp)/"check.glb")
            save_design(spec, args.save)
            result = dict(ok=True, design=str(args.save), notes=notes, parts=list(spec["parts"]),
                          triangles=report["triangles"], bones=report["bones"], clips=report["clips"])
        elif args.command == "edit":
            from .kit.edit import revised
            spec = revised(read(args.design), args.set, args.design.parent, args.save.parent)
            save_design(spec, args.save)
            result = dict(ok=True, design=str(args.save))
        else:
            if not args.views and (args.clip is not None or args.time or args.quality):
                raise ValueError("--clip、--time、--quality は --views と一緒に使います")
            result = build(read(args.design), args.design.parent, args.out, args.target, args.cursor,
                           args.views, args.clip, args.time, args.compress, args.quality)
    except (ImportError, ValueError, OSError, TypeError, ArithmeticError, RuntimeError) as exc:
        result = dict(ok=False, error=str(exc))
    print(json.dumps(result, ensure_ascii=not sys.stdout.isatty()))
    return 0 if result["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
