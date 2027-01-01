"""白黒の高さ画像を、既存のエンジン用マップ一式へ浮き彫り・彫り込みとして合成する。

python -m halo.shade.map_relief source height.png result --strength 1 --depth 0.25 --mask mask.png
画像の128が基準面。depthが正なら白が盛り上がり、負なら白が彫り込まれる。
法線には高さの変化分の傾きだけを足し、色・粗さ・金属度・AOは保つ。
"""
import argparse
import json
from numbers import Real
import os
from pathlib import Path
import stat
from tempfile import TemporaryDirectory

import numpy as np
from PIL import Image

from . import apply_maps as maps
from .map_blend import _read

_ROWS = 64  # 4096角でも浮動小数点の作業領域を小さく抑える行数


def _number(value, low, high, name):
    # 範囲の比較は非数も拒否する。
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, Real) or not low <= value <= high:
        raise ValueError(f"{name}には{low}〜{high}の数値が必要です")
    return float(value)


def _load(path, name, n):
    # 任意マップの欠落時だけ、寸法を渡して既定値を作らせる。
    a = _read(path, name, None if os.path.lexists(path) else n)
    if a.shape[:2] != (n, n):
        raise ValueError(f"{path.name}: 高さ画像と同じ寸法が必要です")
    return a


def _raise_height(base, image, weight, depth):
    """8bitの高さと、丸める前の変化量（0〜1の高さ単位）、上下限に達した画素数を返す。"""
    out, delta, clipped = base.copy(), np.zeros(base.shape, np.float32), 0
    for y in range(0, len(base), _ROWS):
        rows = slice(y, y + _ROWS)
        h = base[rows].astype(np.float32)
        target = h + depth * (image[rows].astype(np.float32) - 128)
        limited = np.clip(target, 0, 255)
        change = limited - h
        over = limited != target
        if weight is not None:
            change *= weight[rows].astype(np.float32) / 255
            over &= weight[rows] != 0
        clipped += int(over.sum())
        out[rows] = np.clip(np.rint(h + change), 0, 255).astype(np.uint8)
        delta[rows] = change / 255
    return out, delta, clipped


def _add_slope(normal, delta, weight, strength):
    """graph._eval_height_to_normal の engine 向きと同じ傾きを、元の法線の傾きへ足す。"""
    n = len(delta)
    if strength == 0:
        return normal
    out = normal.copy()
    scale = strength * (n / 256) * 0.125
    for y in range(0, n, _ROWS):
        rows = slice(y, min(y + _ROWS, n))
        # 上下左右を1画素ずつ反対側から補う周期境界。
        p = np.pad(delta[np.arange(y - 1, rows.stop + 1) % n], ((0, 0), (1, 1)), mode="wrap")
        across = p[:-2] + 2 * p[1:-1] + p[2:]
        down = p[2:] - p[:-2]
        gx = scale * (across[:, 2:] - across[:, :-2])
        gy = scale * (down[:, :-2] + 2 * down[:, 1:-1] + down[:, 2:])
        slope = (gx != 0) | (gy != 0)
        moved = slope | (delta[rows] != 0)
        if weight is not None:
            moved &= weight[rows] != 0
        if not moved.any():
            continue
        v = normal[rows].astype(np.float32) - 127.5
        length = np.linalg.norm(v, axis=-1, keepdims=True)
        # 傾きが増えない画素は、8bitの丸め誤差を超えて長さが崩れている時だけ単位化する。
        change = moved & (slope | (np.abs(length[..., 0] / 127.5 - 1) > .01))
        # 向きのない画素は平面とみなす。
        v = np.where(length < 1, np.float32([0, 0, 1]), v / np.maximum(length, 1))
        # 傾き(x/z, y/z)への加算にzを掛けた形。裏向き(z<=0)の法線は向きを保つ。
        z = np.maximum(v[..., 2], 0)
        v[..., 0] += z * gx
        v[..., 1] -= z * gy
        v /= np.linalg.norm(v, axis=-1, keepdims=True)
        value = np.clip(np.rint(127.5 + 127.5 * v), 0, 255).astype(np.uint8)
        # それ以外の画素は、量子化のやり直しもせず元の値を残す。
        out[rows] = np.where(change[..., None], value, normal[rows])
    return out


def relief(source, height, dest, *, strength=1., depth=.25, mask=None):
    """sourceへ高さ画像を合成し、新規フォルダdestに保存して内容の要約を返す。"""
    strength = _number(strength, 0, 32, "strength")
    depth = _number(depth, -1, 1, "depth")
    source, height, dest = map(Path, (source, height, dest))
    if os.path.lexists(dest):
        raise FileExistsError("出力先が既にあります")
    if not stat.S_ISDIR(maps._lstat(source, "材質").st_mode):
        raise ValueError("材質にはフォルダを指定してください")
    if dest.resolve().is_relative_to(source.resolve()):
        raise ValueError("入力フォルダ内には保存できません")
    # "height"の名で読むと欠落が既定値になるため、必須の白黒画像として読む。
    image = _read(height, "mask")
    n = len(image)
    weight = None if mask is None else _load(Path(mask), "mask", n)
    base = _load(source / "height.png", "height", n)
    raised, delta, clipped = _raise_height(base, image, weight, depth)
    report = dict(size=n, normal="LidaHaloEngine UV", albedo="sRGB", height_unit="relative",
                  files=[], strength=strength, depth=depth, masked=weight is not None,
                  changed_height_pixels=int((raised != base).sum()), clipped_pixels=clipped)
    with TemporaryDirectory(dir=dest.parent) as folder:
        out = Path(folder) / "material"
        out.mkdir()
        for name in (*maps._MAPS, "height"):
            file = name + ".png"
            a = raised if name == "height" else _load(source / file, name, n)
            if name == "normal":
                a = _add_slope(a, delta, weight, strength)
            Image.fromarray(a).save(out / file)
            report["files"].append(file)
        (out / "maps.json").write_text(json.dumps(report, indent=2), "utf8")
        if os.path.lexists(dest):
            raise FileExistsError("出力先が既にあります")
        out.rename(dest)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("source", type=Path, help="元のマップ一式のフォルダ")
    parser.add_argument("height", type=Path, help="合成する高さ画像（8bitグレースケールPNG）")
    parser.add_argument("dest", type=Path, help="新規に作るフォルダ")
    parser.add_argument("--strength", type=float, default=1., help="法線の強さ 0〜32（0なら高さだけ変更）")
    parser.add_argument("--depth", type=float, default=.25, help="高さの変化量 -1〜1（負は彫り込み）")
    parser.add_argument("--mask", type=Path, help="適用範囲（黒は元のまま、白は全量）")
    try:
        print(json.dumps(relief(**vars(parser.parse_args()))))
    except (OSError, ValueError) as exc:
        parser.error(getattr(exc, "strerror", None) or str(exc))


if __name__ == "__main__":
    main()
