# Copyright (c) 2026 Lida
"""Material Maker等のPNGとNoisemaker等のマスクを作品のbaked材質にまとめる。"""
import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from PIL import Image


def _png(path, mode, size=None):
    with Image.open(path, formats=["PNG"]) as im:
        if im.width != im.height or not 32 <= im.width <= 4096 or size not in (None, im.width):
            raise ValueError(f"{path}: 同じ一辺32〜4096画素の正方形でそろえてください")
        if im.mode not in ("L", "RGB", "RGBA") or "transparency" in im.info:
            raise ValueError(f"{path}: 不透明な8ビット画像を指定してください")
        if im.mode == "RGBA" and im.getextrema()[3] != (255, 255):
            raise ValueError(f"{path}: 透過画像は使えません")
        if mode == "RGB" and im.mode == "L":
            raise ValueError(f"{path}: RGB画像が必要です")
        return np.array(im.convert(mode))


def bundle(dest, *, albedo, orm, normal, convention, height=None, mask=None, seed=0):
    """マスクが白い所だけを腐食した鋼に置き換える。RGBはsRGB、物性値は線形。"""
    dest = Path(dest)
    if dest.exists() or dest.is_symlink():
        raise FileExistsError(dest)
    color = _png(albedo, "RGB")
    n = len(color)
    packed = _png(orm, "RGB", n)
    normals = _png(normal, "RGB", n)
    if convention not in ("opengl", "directx", "engine"):
        raise ValueError("法線の規約を指定してください")
    if convention != "engine":
        normals[..., 0] = 255 - normals[..., 0]
    if convention == "opengl":
        normals[..., 1] = 255 - normals[..., 1]
    h = _png(height, "L", n) if height else np.full((n, n), 128, np.uint8)
    if mask is not None:
        from .graph import bake_maps, get_preset
        from ..paint import srgb_to_linear, linear_to_srgb
        weight = _png(mask, "L", n).astype(np.float32) / 255
        q = weight[..., None]
        steel = bake_maps(get_preset("weathered_steel"), size=n, seed=seed)
        def byte(x):
            return np.clip(np.rint(x), 0, 255).astype(np.uint8)
        color = byte(255 * linear_to_srgb(
            (1-q)*srgb_to_linear(color/255.) + q*srgb_to_linear(steel["albedo"]/255.)))
        packed = byte((1-q)*packed + q*steel["orm"])
        h = byte((1-weight)*h + weight*steel["height"]*255)
        mix = (1-q)*normals + q*steel["normal"] - 127.5
        length = np.linalg.norm(mix, axis=2, keepdims=True)
        mixed = byte(127.5 + 127.5*mix/np.maximum(length, 1.e-6))
        normals = np.where(q == 0, normals, np.where(q == 1, steel["normal"], mixed))
    images = dict(albedo=color, normal=normals, ao=packed[..., 0],
                  roughness=packed[..., 1], metallic=packed[..., 2], height=h)
    meta = dict(size=n, normal="LidaHaloEngine UV", albedo="sRGB", height_unit="relative",
                files=[k+".png" for k in images], source_normal=convention, masked=mask is not None)
    with TemporaryDirectory(dir=dest.parent) as tmp:
        out = Path(tmp)/"material"
        out.mkdir()
        for name, a in images.items():
            Image.fromarray(a).save(out/(name+".png"))
        (out/"maps.json").write_text(json.dumps(meta, indent=2), "utf8")
        out.rename(dest)
    return meta


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("dest", type=Path)
    for key in ("albedo", "orm", "normal", "height", "mask"):
        p.add_argument("--"+key, type=Path, required=key not in ("height", "mask"))
    p.add_argument("--convention", required=True, choices=("opengl", "directx", "engine"))
    p.add_argument("--seed", type=int, default=0)
    print(json.dumps(bundle(**vars(p.parse_args()))))
