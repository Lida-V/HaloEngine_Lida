# Copyright (c) 2026 Lida
"""cut_inset と同じカット2本を、キーフレームで動く小窓で合成する。元のカットは変更しない。

plan は次の形のJSONファイル。start は overlay の先頭を置く base のコマ番号。
{"start": 2, "keys": [{"frame": 0, "x": 0, "y": 2, "width": 32, "opacity": 0, "gain": 0},
                      {"frame": 6, "x": 10, "y": 4, "width": 64, "opacity": 1, "gain": 0.6}]}
frame は overlay 側のコマ番号で、0から始めて増やす。キーの間は直線で補間し、最後のキーの後は値を保つ。
x・y・width は画素の整数に四捨五入し、高さは overlay の縦横比から決める。音量は標本ごとに補間する。
長さと寸法は base のまま。base の末尾を越える分は切るが、配置の検査は overlay の全コマに行う。
"""
import argparse
import json
from pathlib import Path

import numpy as np

from .cut_inset import MAX_GAIN, _box, _pair, _render
from .cut_join import MAX_JSON, _open, _pos

_KEY = ("frame", "x", "y", "width", "opacity", "gain")


def _unique(pairs):
    made = dict(pairs)
    if len(made) != len(pairs):
        raise ValueError("同じ項目が2回書かれています")
    return made


def _constant(name):
    raise ValueError(f"{name} は使えません")


def _read_plan(path, seen):
    """planの形と型を検査する。画面やコマ数との照合はカットを読んでから行う。"""
    with _open(path, seen) as f:
        raw = f.read(MAX_JSON + 1)
    if len(raw) > MAX_JSON:
        raise ValueError("plan が大きすぎます")
    try:
        plan = json.loads(raw.decode("utf8"), object_pairs_hook=_unique, parse_constant=_constant)
    except (ValueError, RecursionError) as e:
        raise ValueError(f"plan を読めません: {e}") from e
    if type(plan) is not dict or set(plan) != {"start", "keys"}:
        raise ValueError("plan の項目は start と keys の2つです")
    keys = plan["keys"]
    if type(keys) is not list or not keys:
        raise ValueError("keys は1個以上のキーのリストです")
    for i, key in enumerate(keys):
        if type(key) is not dict or set(key) != set(_KEY):
            raise ValueError(f"keys[{i}] の項目は {', '.join(_KEY)} の6つです")
        if any(type(key[name]) is not int for name in _KEY[:4]):
            raise ValueError(f"keys[{i}] の frame・x・y・width は整数です")
        for name, limit in (("opacity", 1), ("gain", MAX_GAIN)):
            if type(key[name]) not in (int, float) or not 0 <= key[name] <= limit:
                raise ValueError(f"keys[{i}] の {name} は0〜{limit}の数値です")
        if (i == 0 and key["frame"] != 0) or (i and key["frame"] <= keys[i - 1]["frame"]):
            raise ValueError("keys の frame は0から始めて、重複なく増やしてください")
    return plan["start"], keys


def _place(keys, k, base, over):
    """overlayのkコマ目の (小窓の矩形, 不透明度)。"""
    i = max(i for i, key in enumerate(keys) if key["frame"] <= k)
    a, b = keys[i], keys[min(i + 1, len(keys) - 1)]
    t, d = (k - a["frame"], b["frame"] - a["frame"]) if a is not b else (0, 1)
    # 整数のまま計算し、端数0.5は常に切り上げる。
    x, y, width = ((2 * (a[n] * (d - t) + b[n] * t) + d) // (2 * d) for n in ("x", "y", "width"))
    try:
        box = _box(x, y, width, base, over)
    except ValueError as e:
        raise ValueError(f"overlayの{k}コマ目（x={x}, y={y}, width={width}）: {e}") from e
    return box, a["opacity"] + (b["opacity"] - a["opacity"]) * t / d


def compose(base, overlay, plan, dest):
    """カット base に、JSONファイル plan のとおり動く小窓で overlay を重ね、新しいフォルダ dest に書く。"""
    if any(not isinstance(p, (str, Path)) for p in (base, overlay, plan, dest)):
        raise ValueError("カット・plan・保存先はパスで指定してください")
    dest = Path(dest)
    seen = {}
    start, keys = _read_plan(Path(plan), seen)
    under, over = _pair(base, overlay, dest, start, seen)
    fps, total = under["fps"], under["count"]
    if keys[-1]["frame"] >= over["count"]:
        raise ValueError(f"keys の frame は overlay のコマ番号 0〜{over['count'] - 1} です")
    places = [_place(keys, k, under, over) for k in range(over["count"])]
    # キーの音量はコマの先頭の標本で一致させる。29fpsでも累積位置から計算する。
    samples = np.array([_pos(start + key["frame"], fps) for key in keys])
    levels = np.array([key["gain"] for key in keys])

    def envelope(first, last):
        return np.interp(np.arange(first, last), samples, levels)[:, None]

    windows = []
    for k, ((x, y, w, h), opacity) in enumerate(places[:total - start]):
        level = np.interp(_pos(start + k, fps), samples, levels)
        windows.append(dict(frame=start + k, source=k, x=x, y=y, width=w, height=h,
                            opacity=opacity, gain=float(level)))
    info = dict(start=start, frames=len(windows), keys=keys, windows=windows)
    return _render(under, over, dest, places, envelope, seen, motion=info)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("base", type=Path, help="下に敷くカットのフォルダ（--fframes付きで書いたもの）")
    p.add_argument("overlay", type=Path, help="小窓にするカットのフォルダ（同じfps）")
    p.add_argument("plan", type=Path, help="小窓の動きを書いたJSONファイル")
    p.add_argument("dest", type=Path, help="新しい保存先フォルダ")
    try:
        result = compose(**vars(p.parse_args()))
    except (ValueError, OSError, RuntimeError) as error:
        p.error(str(error))
    print(json.dumps(result, ensure_ascii=False))


if __name__ == "__main__":
    main()
