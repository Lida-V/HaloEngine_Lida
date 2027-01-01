"""衣装試着の補正候補から、基準より悪化しない最良の候補を選ぶ。"""

import math

DEPTH_SLACK = 0.02  # 最大深度の許容増加量 [mm]
STRETCH_SLACK = 0.005  # 最大伸長比の許容増加量

_COUNTS = ("visible", "active", "total", "flipped")
_REALS = ("stretch", "depth")


def _check(index, row):
    """1候補を検証する。不正ならValueError。"""
    if not isinstance(row, dict):
        raise ValueError(f"rows[{index}]: 辞書ではない")
    for key in _COUNTS + _REALS:
        if key not in row:
            raise ValueError(f"rows[{index}]: {key} がない")
        value = row[key]
        kinds = int if key in _COUNTS else (int, float)
        if isinstance(value, bool) or not isinstance(value, kinds):
            raise ValueError(f"rows[{index}]: {key} の型が不正")
        # 整数は常に有限。巨大整数をfloatへ変換しない。
        if isinstance(value, float) and not math.isfinite(value):
            raise ValueError(f"rows[{index}]: {key} が有限でない")
        if value < 0:
            raise ValueError(f"rows[{index}]: {key} が負")
    if not row["visible"] <= row["active"] <= row["total"]:
        raise ValueError(f"rows[{index}]: visible<=active<=total に反する")


def _allowed(row, base):
    """基準に対する採用条件を満たすか。"""
    return (
        row["flipped"] == 0
        and all(row[k] <= base[k] for k in ("visible", "active", "total"))
        and (row["visible"] < base["visible"] or row["active"] < base["active"])
        and _within(row["depth"], base["depth"], DEPTH_SLACK)
        and _within(row["stretch"], base["stretch"], STRETCH_SLACK)
    )


def _within(value, base, slack):
    # 先の比較で、floatに収まらない巨大整数の加算を避ける。
    if value <= base:
        return True
    try:
        return value <= base + slack
    except OverflowError:
        return False


def choose(rows):
    """採用する候補の添字を返す。rows[0]が基準で、改善候補がなければ0。"""
    if not isinstance(rows, (list, tuple)) or not rows:
        raise ValueError("rows は空でないリストであること")
    for index, row in enumerate(rows):
        _check(index, row)
    base = rows[0]
    keys = [
        (r["visible"], r["active"], r["total"], r["depth"], r["stretch"], i)
        for i, r in enumerate(rows)
        if i and _allowed(r, base)
    ]
    return min(keys)[-1] if keys else 0
