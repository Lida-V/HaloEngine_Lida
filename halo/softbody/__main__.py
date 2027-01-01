"""スキニング済みの頂点列に局所の揺れと接触を加え、検査GLB用のNPZに保存する。"""
import argparse
import json
from pathlib import Path
import tempfile
import zipfile

import numpy as np
from halo.motion_studio import head_clip
from halo.motion_studio.muscle_shape import _load_array, _load_json
from . import deform


def bake(source, poses, spec, output, *, weights=None):
    settings = _load_json(spec)
    if not isinstance(settings, dict) or not {"regions", "fps"} <= settings.keys() or (
            settings.keys() - {"regions", "fps", "max_mm", "arm"}):
        raise ValueError("設計はregionsとfps、任意のmax_mmとarmです")
    parent = {}
    if source.suffix.lower() == ".npz":
        with np.load(source, allow_pickle=False) as old:
            vertices = old["vertices"]
            parent = json.loads(old["report"].item())
        if (not isinstance(parent, dict) or not isinstance(parent.get("attribution"), list)
                or parent.get("frames") != len(vertices)
                or parent.get("fps", settings["fps"]) != settings["fps"]):
            raise ValueError("入力の報告と頂点数列、fpsが一致しません")
    else:
        vertices = _load_array(source)
    moved, report = deform(vertices, _load_json(poses),
                           weights=None if weights is None else _load_array(weights), **settings)
    report["attribution"] = parent.get("attribution", []) + report["attribution"]
    for key in ("shot", "start_frame"):
        if key in parent:
            report[key] = parent[key]
    text = json.dumps(report, ensure_ascii=False, allow_nan=False)
    with tempfile.TemporaryDirectory(dir=output.parent) as folder:
        temp = Path(folder)/"result.npz"
        np.savez_compressed(temp, vertices=moved, report=np.array(text))
        with np.load(temp, allow_pickle=False) as data:
            if data["report"].item() != text or not np.array_equal(data["vertices"], moved):
                raise ValueError("保存後の変位が一致しません")
        head_clip._publish(temp, output)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("source", "poses", "spec", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--weights", type=Path)
    try:
        report = bake(**vars(parser.parse_args()))
    except (ValueError, KeyError, TypeError, OSError, EOFError, zipfile.BadZipFile) as exc:
        parser.error(str(exc))
    print(json.dumps(report, allow_nan=False, ensure_ascii=False))
    if not report["contact_ok"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
