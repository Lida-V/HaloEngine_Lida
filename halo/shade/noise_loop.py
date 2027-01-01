"""map_gradeやmap_relief向けに、継ぎ目なくループする白黒ノイズマスクの連番を作る。

python -m halo.shade.noise_loop result --size 256 --frames 48 --seed 0 --cells 4 --octaves 3
縦・横・時間の3軸で周期の閉じたvalue noiseを、周波数を倍、振幅を半分にしながら重ねる。
明るさの変換は全コマ共通の固定式で、コマごとの最小・最大による正規化はしない。
"""
import argparse
import json
import math
import operator
import os
from pathlib import Path
import stat
from tempfile import TemporaryDirectory

import numpy as np
from PIL import Image

MIN_SIZE, MAX_SIZE = 16, 4096
MAX_FRAMES = 1024
MAX_SEED = 2 ** 32 - 1
MAX_CELLS = 64
MAX_OCTAVES = 6
MAX_LATTICE = 256  # 最も細かい層の1辺の格子数。格子全体を約40MB以内に抑える。
MAX_TOTAL_PIXELS = 2 ** 30  # 連番全体の画素数
_ROWS = 64
_CONTRAST = 127.5


def _integer(value, low, high, label):
    if isinstance(value, (bool, np.bool_)):
        raise ValueError(f"{label}: 整数が必要です")
    try:
        value = operator.index(value)
    except TypeError:
        raise ValueError(f"{label}: 整数が必要です") from None
    if low is not None and not low <= value <= high:
        raise ValueError(f"{label}: {low}から{high}までの整数が必要です")
    return value


def _settings(size, frames, seed, cells, octaves):
    s = dict(size=_integer(size, MIN_SIZE, MAX_SIZE, "size"),
             frames=_integer(frames, 1, MAX_FRAMES, "frames"),
             seed=_integer(seed, 0, MAX_SEED, "seed"),
             cells=_integer(cells, 2, MAX_CELLS, "cells"),
             octaves=_integer(octaves, 1, MAX_OCTAVES, "octaves"))
    limit = min(s["size"], MAX_LATTICE)
    if s["cells"] << (s["octaves"] - 1) > limit:
        raise ValueError(f"cells×2^(octaves-1)は{limit}以下にしてください")
    return s


def _smooth(f):
    return f * f * (3 - 2 * f)


def _layers(s):
    """各層の (時間方向の格子, 格子点ごとの時間のずれ, 振幅) を作る。"""
    norm = math.sqrt(sum(0.25 ** o for o in range(s["octaves"])))
    layers = []
    for o in range(s["octaves"]):
        n = s["cells"] << o
        nt = min(2 << o, s["frames"])
        # Generatorの分布関数は版で変わり得るため、固定仕様のPCG64の生の値を使う。
        raw = np.random.PCG64([s["seed"], o]).random_raw((nt + 1) * n * n)
        unit = ((raw >> np.uint64(11)) * 2.0 ** -53).reshape(nt + 1, n, n)
        layers.append((unit[:nt] * 2 - 1, unit[nt], 0.5 ** o / norm))
    return layers


def _axis(size, n):
    """画素を周期nの格子へ写す。整数で割るので、画素sizeは画素0と厳密に一致する。"""
    pos = np.arange(size, dtype=np.int64) * n
    low = pos // size
    return low, (low + 1) % n, _smooth((pos % size) / size)


def _slice(values, phase, t, frames):
    """時刻tの2次元格子。"""
    nt = len(values)
    # 格子点ごとに時刻をずらし、全点が同時に止まって動きが脈打つのを防ぐ。
    pos = t * nt / frames + phase
    low = np.floor(pos).astype(np.int64)
    w = _smooth(pos - low)
    a = np.take_along_axis(values, (low % nt)[None], 0)[0]
    b = np.take_along_axis(values, ((low + 1) % nt)[None], 0)[0]
    grid = a * (1 - w) + b * w
    # 平均の揺れだけを除き、画面全体の明滅を防ぐ。振幅はコマごとに変えない。
    return grid - math.fsum(grid.ravel().tolist()) / grid.size


def _render(layers, index, size, frames):
    t = index % frames
    parts = [(_slice(values, phase, t, frames) * amp, _axis(size, values.shape[1]))
             for values, phase, amp in layers]
    out = np.empty((size, size), np.uint8)
    for y in range(0, size, _ROWS):
        rows = slice(y, y + _ROWS)
        total = np.zeros((len(out[rows]), size))
        for grid, (low, high, w) in parts:
            wy = w[rows, None]
            line = grid[low[rows]] * (1 - wy) + grid[high[rows]] * wy
            total += line[:, low] * (1 - w) + line[:, high] * w
        out[rows] = np.clip(np.rint(127.5 + _CONTRAST * total), 0, 255).astype(np.uint8)
    return out


def frame(index, *, size=256, frames=48, seed=0, cells=4, octaves=3):
    """index番目のコマをuint8の正方形配列で返す。indexは負も含めframes周期でループする。

    cellsは最も粗い層の1辺の格子数。不正な値はValueError。
    """
    index = _integer(index, None, None, "index")
    s = _settings(size, frames, seed, cells, octaves)
    return _render(_layers(s), index, s["size"], s["frames"])


def _is_link(info):
    # Windowsのジャンクションはシンボリックリンクと別扱いなので属性でも見る。
    return stat.S_ISLNK(info.st_mode) or bool(getattr(info, "st_file_attributes", 0) & 0x400)


def _check_dest(dest):
    if os.path.lexists(dest):
        raise FileExistsError("出力先が既にあります")
    try:
        info = os.lstat(dest.parent)
    except (FileNotFoundError, NotADirectoryError):
        raise ValueError("出力先の親フォルダがありません") from None
    if _is_link(info):
        raise ValueError("出力先の親フォルダにリンクは使えません")
    if not stat.S_ISDIR(info.st_mode):
        raise ValueError("出力先の親フォルダがありません")


def generate(dest, *, size=256, frames=48, seed=0, cells=4, octaves=3):
    """mask_0000.pngからの連番とloop.jsonを新規フォルダdestへ書く。戻り値はloop.jsonの内容。

    値や親フォルダの不正はValueError、destが既にあればFileExistsError。失敗時はdestを残さない。
    """
    s = _settings(size, frames, seed, cells, octaves)
    if s["size"] ** 2 * s["frames"] > MAX_TOTAL_PIXELS:
        raise ValueError(f"size×size×framesは{MAX_TOTAL_PIXELS}以下にしてください")
    dest = Path(dest)
    _check_dest(dest)
    layers = _layers(s)
    files, means, low, high = [], [], 255, 0
    with TemporaryDirectory(prefix=".noise_loop-", dir=dest.parent) as folder:
        out = Path(folder) / "loop"
        out.mkdir()
        for i in range(s["frames"]):
            a = _render(layers, i, s["size"], s["frames"])
            file = f"mask_{i:04d}.png"
            Image.fromarray(a).save(out / file)
            files.append(file)
            means.append(int(a.sum(dtype=np.uint64)) / a.size)
            low, high = min(low, int(a.min())), max(high, int(a.max()))
        report = dict(**s, mode="L", bits=8, periodic=["x", "y", "time"], files=files,
                      min=low, max=high, frame_mean_min=min(means), frame_mean_max=max(means))
        (out / "loop.json").write_text(json.dumps(report, indent=2, allow_nan=False), "utf8")
        _check_dest(dest)
        out.rename(dest)
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(prog="python -m halo.shade.noise_loop", description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("dest", type=Path, help="新規に作るフォルダ")
    parser.add_argument("--size", type=int, default=256, help=f"1辺の画素数 {MIN_SIZE}..{MAX_SIZE}")
    parser.add_argument("--frames", type=int, default=48, help=f"ループのコマ数 1..{MAX_FRAMES}")
    parser.add_argument("--seed", type=int, default=0, help=f"乱数の種 0..{MAX_SEED}")
    parser.add_argument("--cells", type=int, default=4, help=f"最も粗い層の格子数 2..{MAX_CELLS}")
    parser.add_argument("--octaves", type=int, default=3, help=f"重ねる層の数 1..{MAX_OCTAVES}")
    try:
        print(json.dumps(generate(**vars(parser.parse_args(argv)))))
    except (OSError, ValueError) as exc:
        # OSErrorの既定表示は絶対パスを含むため理由だけを出す。
        parser.error(getattr(exc, "strerror", None) or str(exc))


if __name__ == "__main__":
    main()
