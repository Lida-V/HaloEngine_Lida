"""2組のエンジン用マップを8ビットの白黒マスクで部分的に塗り替える。

python -m halo.shade.map_blend base paint mask.png result
黒はbase、白はpaint。色は線形光、法線は正規化、各物性値は線形補間。
"""
import argparse
import json
import os
from pathlib import Path
import stat
from tempfile import TemporaryDirectory

import numpy as np
from PIL import Image

from halo.paint import linear_to_srgb, srgb_to_linear
from . import apply_maps as maps


def _read(path, name, n=None):
    if name in ("ao", "height") and not os.path.lexists(path):
        return np.full((n, n), 255 if name == "ao" else 128, np.uint8)
    data = maps._read(path, maps.MAX_PNG_BYTES, path.name)
    fmt = maps._MAPS.get(name, (0, 1, "L"))[:3]
    a = maps._decode_png(data, *fmt, path.name)
    if n is not None and a.shape[:2] != (n, n):
        raise ValueError(f"{path.name}: マスクと同じ寸法が必要です")
    return a


def _mix(a, b, mask, name):
    # 最大4096角でも浮動小数点の作業領域を1枚分より小さく抑える。
    for y in range(0, len(mask), 64):
        rows = slice(y, y + 64)
        if not mask[rows].any():
            continue
        u, v = a[rows].astype(np.float32), b[rows].astype(np.float32)
        w = mask[rows].astype(np.float32) / 255
        if a.ndim == 3:
            w = w[..., None]
        if name == "albedo":
            rgb = (1-w)*srgb_to_linear(u/255) + w*srgb_to_linear(v/255)
            value = 255 * linear_to_srgb(rgb)
        elif name == "normal":
            direction = (1-w)*u + w*v - 127.5
            length = np.linalg.norm(direction, axis=-1, keepdims=True)
            value = 127.5 + 127.5 * direction / np.maximum(length, 1.e-5)
            # ほぼ相殺した方向は量子化雑音を拡大しない。
            value = np.where(length < 1, [128, 128, 255], value)
        else:
            value = (1-w)*u + w*v
        # 正規化が黒白の領域や同一の法線を書き換えないようにする。
        same = np.all(u == v, axis=-1, keepdims=True) if a.ndim == 3 else u == v
        value = np.where((w == 0) | same, u, np.where(w == 1, v, value))
        a[rows] = np.clip(np.rint(value), 0, 255).astype(np.uint8)
    return a


def blend(base, paint, mask, dest):
    base, paint, mask, dest = map(Path, (base, paint, mask, dest))
    if os.path.lexists(dest):
        raise FileExistsError(dest)
    for folder in (base, paint):
        if not stat.S_ISDIR(maps._lstat(folder, "材質").st_mode):
            raise ValueError("材質にはフォルダを指定してください")
        if dest.resolve().is_relative_to(folder.resolve()):
            raise ValueError("入力フォルダ内には保存できません")
    weight = _read(mask, "mask")
    n = len(weight)
    report = dict(size=n, normal="LidaHaloEngine UV", albedo="sRGB", height_unit="relative",
                  files=[], masked=True, painted_pixels=int((weight == 255).sum()),
                  unchanged_pixels=int((weight == 0).sum()))
    with TemporaryDirectory(dir=dest.parent) as folder:
        out = Path(folder) / "material"
        out.mkdir()
        for name in (*maps._MAPS, "height"):
            file = name + ".png"
            a = _read(base / file, name, n)
            b = _read(paint / file, name, n)
            Image.fromarray(_mix(a, b, weight, name)).save(out / file)
            report["files"].append(file)
        (out / "maps.json").write_text(json.dumps(report, indent=2), "utf8")
        if os.path.lexists(dest):
            raise FileExistsError(dest)
        out.rename(dest)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("base", "paint", "mask", "dest"):
        parser.add_argument(arg, type=Path)
    try:
        print(json.dumps(blend(**vars(parser.parse_args()))))
    except (OSError, ValueError) as exc:
        parser.error(getattr(exc, "strerror", None) or str(exc))


if __name__ == "__main__":
    main()
