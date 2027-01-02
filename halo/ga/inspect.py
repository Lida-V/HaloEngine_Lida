"""Read-only GLB budget report. No external URI resolution."""
import argparse
import io
import json
from pathlib import Path

import numpy as np
from PIL import Image

from ..core.glb import Glb, NC, CT


def inspect(path, deep=False):
    path = Path(path)
    model = Glb(path)
    model.bin = memoryview(model.bin)
    doc = model.j
    warnings = []
    images = []
    for i, image in enumerate(doc.get("images", [])):
        if "bufferView" not in image:
            warnings.append(f"images[{i}] URI skipped")
            continue
        data = model.image(i)
        with Image.open(io.BytesIO(data)) as pic:
            w, h = pic.size
        images.append(dict(index=i, width=w, height=h, encoded=len(data), rgba8=w*h*4))
    sizes = {}
    duplicates = {}
    unused_vertices = {}
    used = {}
    for i, a in enumerate(doc.get("accessors", [])):
        n = a["count"]
        if type(n) is not int or n < 0:
            raise ValueError("invalid accessor count")
        sizes[i] = n * NC[a["type"]] * np.dtype(CT[a["componentType"]]).itemsize
        if "bufferView" in a:
            model.view(a["bufferView"])
    positions, geometry, morph, animation, materials = set(), set(), set(), set(), set()
    triangles = primitives = targets = 0
    for mesh in doc.get("meshes", []):
        rows = mesh["primitives"]
        targets += max((len(p.get("targets", [])) for p in rows), default=0)
        for p in rows:
            primitives += 1
            pos = p["attributes"]["POSITION"]
            if type(pos) is not int or pos not in sizes or doc["accessors"][pos]["type"] != "VEC3":
                raise ValueError("invalid POSITION")
            if deep and pos not in positions:
                if sizes[pos] > 256 * 1024**2:
                    raise ValueError("POSITION exceeds deep inspection budget")
                points = model.acc(pos)
                if not np.isfinite(points).all():
                    raise ValueError("non-finite POSITION")
                duplicates[pos] = len(points) - len(np.unique(points,axis=0))
                used[pos] = np.zeros(len(points),dtype=bool)
            positions.add(pos)
            geometry.update(p["attributes"].values())
            if "material" in p:
                materials.add(p["material"])
            if "indices" in p:
                geometry.add(p["indices"])
            idx = p.get("indices", pos)
            if type(idx) is not int or idx not in sizes:
                raise ValueError("invalid primitive accessor")
            count = doc["accessors"][idx]["count"]
            if deep and "indices" in p:
                spec = doc["accessors"][idx]
                if (spec["type"] != "SCALAR" or spec["componentType"] not in (5121,5123,5125)
                        or spec.get("normalized") or sizes[idx] > 256 * 1024**2):
                    raise ValueError("invalid or oversized indices")
                ids = model.acc(idx).ravel()
                if len(ids) and ids.max() >= len(used[pos]):
                    raise ValueError("index outside POSITION")
                used[pos][ids] = True
            elif deep:
                used[pos][:] = True
            mode = p.get("mode", 4)
            if mode == 4:
                if count % 3:
                    raise ValueError("incomplete triangle")
                triangles += count // 3
            elif mode in (5, 6):
                triangles += max(0, count-2)
            for target in p.get("targets", []):
                morph.update(target.values())
    for clip in doc.get("animations", []):
        for sampler in clip["samplers"]:
            animation.update((sampler["input"], sampler["output"]))
    def total(ids):
        return sum(sizes[i] for i in ids)
    if deep:
        unused_vertices = {i: int(len(v)-np.count_nonzero(v)) for i,v in used.items()}
    if not materials.issubset(range(len(doc.get("materials", [])))):
        raise ValueError("invalid material")
    unused = sorted(set(range(len(doc.get("materials", [])))) - materials)
    images.sort(key=lambda x: -x["rgba8"])
    return dict(file=str(path), bytes=path.stat().st_size,
                vertices=sum(doc["accessors"][i]["count"] for i in positions),
                deep=deep, coincident_positions=duplicates, unused_vertices=unused_vertices,
                triangles=triangles, primitives=primitives, morph_targets=targets,
                joints=len({j for s in doc.get("skins", []) for j in s["joints"]}),
                geometry_bytes=total(geometry), morph_bytes=total(morph),
                animation_bytes=total(animation), rgba8_bytes=sum(x["rgba8"] for x in images),
                images=images, unused_materials=unused, warnings=warnings,
                review_images=[x["index"] for x in images if max(x["width"], x["height"]) > 2048])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path)
    parser.add_argument("--deep",action="store_true",help="inspect indices and coincident positions")
    args = parser.parse_args()
    files = sorted((args.path / "export").glob("*.glb")) if args.path.is_dir() else [args.path]
    if not files:
        parser.error("export/*.glb がありません")
    try:
        print(json.dumps([inspect(p,args.deep) for p in files], ensure_ascii=False, indent=2))
    except (ValueError, OSError, KeyError, TypeError, IndexError, AttributeError) as error:
        parser.error(str(error))
