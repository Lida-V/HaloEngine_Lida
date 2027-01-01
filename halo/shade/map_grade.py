"""エンジン用マップの色・粗さ・金属度を、白黒マスクの範囲だけ調整する。

python -m halo.shade.map_grade source result --mask mask.png --ev 0.5 --tint 1 0.9 0.8
色は線形光で露光、彩度、RGB乗算の順に計算し、0..1に収めてからマスクで混ぜる。
マスクは白が全適用、黒が無変更、省略時は全面。法線・AO・高さは変えない。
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

from halo.paint import linear_to_srgb, srgb_to_linear
from . import apply_maps as maps

_LUMA = np.array([0.2126, 0.7152, 0.0722])  # 線形Rec.709の輝度
_ROWS = 64


def _number(value, low, high, label):
    # 範囲の比較だけでNaNと無限大も落ちる。
    if isinstance(value, bool) or not isinstance(value, Real) or not low <= value <= high:
        raise ValueError(f"{label}: {low}から{high}までの有限の数値が必要です")
    return float(value)


def _settings(ev, saturation, tint, roughness, metalness):
    if not isinstance(tint, (tuple, list, np.ndarray)) or np.shape(tint) != (3,):
        raise ValueError("tint: RGBの3つの数値が必要です")
    return dict(ev=_number(ev, -4, 4, "ev"),
                saturation=_number(saturation, 0, 2, "saturation"),
                tint=[_number(v, 0, 2, "tint") for v in tint],
                roughness=_number(roughness, -1, 1, "roughness"),
                metalness=_number(metalness, -1, 1, "metalness"))


def _read(path, name, n=None):
    """元のファイル内容と画素を返す。"""
    data = maps._read(path, maps.MAX_PNG_BYTES, path.name)
    fmt = maps._MAPS.get(name, (0, 1, "L"))[:3]
    a = maps._decode_png(data, *fmt, path.name)
    if n is not None and len(a) != n:
        raise ValueError(f"{path.name}: albedo.pngと同じ寸法が必要です")
    return data, a


def _grade_color(u, w, s):
    base = srgb_to_linear(u / 255)
    rgb = base * 2.0 ** s["ev"]
    luma = (rgb @ _LUMA)[..., None]
    rgb = (luma + s["saturation"] * (rgb - luma)) * s["tint"]
    rgb = np.clip(rgb, 0, 1)
    w = w[..., None]
    return 255 * linear_to_srgb((1 - w) * base + w * rgb)


def _add(u, w, offset):
    return (1 - w) * u + w * np.clip(u + 255 * offset, 0, 255)


def _apply(a, weight, function, touched):
    """aを書き換え、変わった画素数を返す。touchedには全マップの和集合を残す。"""
    count = 0
    for y in range(0, len(a), _ROWS):
        rows = slice(y, y + _ROWS)
        active = weight[rows] > 0
        if not active.any():
            continue
        old = a[rows].copy()
        value = function(old.astype(np.float64), weight[rows] / 255)
        new = np.clip(np.rint(value), 0, 255).astype(np.uint8)
        new[~active] = old[~active]
        changed = new != old
        if a.ndim == 3:
            changed = changed.any(axis=-1)
        a[rows] = new
        touched[rows] |= changed
        count += int(changed.sum())
    return count


def grade(source, dest, *, mask=None, ev=0., saturation=1., tint=(1., 1., 1.),
          roughness=0., metalness=0.):
    """sourceのマップを調整し、新規フォルダdestへ書く。戻り値はmaps.jsonの内容。

    入力や値の不正はValueError、destが既にあればFileExistsError。失敗時はdestを残さない。
    """
    s = _settings(ev, saturation, tint, roughness, metalness)
    source, dest = Path(source), Path(dest)
    if os.path.lexists(dest):
        raise FileExistsError("出力先が既にあります")
    if not stat.S_ISDIR(maps._lstat(source, "材質").st_mode):
        raise ValueError("材質にはフォルダを指定してください")
    if dest.resolve().is_relative_to(source.resolve()):
        raise ValueError("入力フォルダ内には保存できません")
    if not dest.parent.is_dir():
        raise ValueError("出力先の親フォルダがありません")

    edits = {}
    if s["ev"] != 0 or s["saturation"] != 1 or s["tint"] != [1, 1, 1]:
        edits["albedo"] = lambda u, w: _grade_color(u, w, s)
    if s["roughness"] != 0:
        edits["roughness"] = lambda u, w: _add(u, w, s["roughness"])
    if s["metalness"] != 0:
        edits["metallic"] = lambda u, w: _add(u, w, s["metalness"])

    n = len(_read(source / "albedo.png", "albedo")[1])
    weight = np.full((n, n), 255, np.uint8) if mask is None else _read(Path(mask), "mask", n)[1]
    touched = np.zeros((n, n), bool)
    counts = dict(albedo=0, roughness=0, metallic=0)
    files, filled = [], []
    with TemporaryDirectory(prefix=".map_grade-", dir=dest.parent) as folder:
        out = Path(folder) / "material"
        out.mkdir()
        for name in (*maps._MAPS, "height"):
            file = name + ".png"
            files.append(file)
            if name in ("ao", "height") and not os.path.lexists(source / file):
                # map_blendと同じ既定値で6枚をそろえる。
                Image.new("L", (n, n), 255 if name == "ao" else 128).save(out / file)
                filled.append(file)
                continue
            data, a = _read(source / file, name, n)
            if name in edits:
                counts[name] = _apply(a, weight, edits[name], touched)
            if counts.get(name):
                Image.fromarray(a).save(out / file)
            else:
                # 変化の無いマップはファイルごと一致させる。
                (out / file).write_bytes(data)
        report = dict(size=n, normal="LidaHaloEngine UV", albedo="sRGB", height_unit="relative",
                      files=files, masked=mask is not None, grade=s,
                      selected_pixels=int((weight > 0).sum()),
                      changed_pixels=int(touched.sum()), changed_by_map=counts,
                      filled_defaults=filled)
        (out / "maps.json").write_text(json.dumps(report, indent=2, allow_nan=False), "utf8")
        if os.path.lexists(dest):
            raise FileExistsError("出力先が既にあります")
        out.rename(dest)
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(prog="python -m halo.shade.map_grade", description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("source", type=Path, help="入力マップのフォルダ")
    parser.add_argument("dest", type=Path, help="新規に作るフォルダ")
    parser.add_argument("--mask", type=Path, help="8ビット白黒PNG（白に適用）")
    parser.add_argument("--ev", type=float, default=0., help="露光 -4..4")
    parser.add_argument("--saturation", type=float, default=1., help="彩度 0..2")
    parser.add_argument("--tint", type=float, nargs=3, default=(1., 1., 1.), metavar=("R", "G", "B"),
                        help="線形RGBへの乗算 0..2")
    parser.add_argument("--roughness", type=float, default=0., help="粗さへの加算 -1..1")
    parser.add_argument("--metalness", type=float, default=0., help="金属度への加算 -1..1")
    try:
        print(json.dumps(grade(**vars(parser.parse_args(argv)))))
    except (OSError, ValueError) as exc:
        # OSErrorの既定表示は絶対パスを含むため理由だけを出す。
        parser.error(getattr(exc, "strerror", None) or str(exc))


if __name__ == "__main__":
    main()
