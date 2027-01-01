"""貫通穴どうし、および穴と板側面の余白を判定する。単位はすべてmm。"""

import math
from itertools import combinations

TOLERANCE_MM = 1e-7
MAX_HOLES = 64


def _number(value, name):
    """有限の数値であることを確かめ、組込みのfloatにして返す。"""
    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError) as error:
        raise ValueError(f"{name}は数値で指定してください") from error
    if not math.isfinite(number):
        raise ValueError(f"{name}は有限の値で指定してください: {number}")
    return number


def measure(positions, radius, side_gaps, required):
    """最小の余白を返し、下限未満ならValueErrorにする。

    side_gapsは半径を引いた後の、穴の縁から加工前の板側面までの実測最短距離。
    """
    points = [tuple(_number(v, f"穴{i}の中心座標") for v in point)
              for i, point in enumerate(positions)]
    if not 1 <= len(points) <= MAX_HOLES or any(len(p) != 2 for p in points):
        raise ValueError(f"positionsは1〜{MAX_HOLES}穴のXY列で指定してください")
    radius = _number(radius, "radius")
    required = _number(required, "required")
    sides = [_number(gap, f"穴{i}の側面余白") for i, gap in enumerate(side_gaps)]
    if len(sides) != len(points):
        raise ValueError("side_gapsの数を穴の数と一致させてください")
    if radius <= 0 or required < 0 or min(sides) < 0:
        raise ValueError("radiusは正、requiredとside_gapsは0以上で指定してください")

    gaps = [(gap, "side", [i]) for i, gap in enumerate(sides)]
    for (i, a), (j, b) in combinations(enumerate(points), 2):
        gap = _number(math.dist(a, b) - 2 * radius, f"穴{i}と穴{j}の縁間距離")
        gaps.append((gap, "pair", [i, j]))
    minimum = min(gap for gap, _, _ in gaps)
    # 許容差内の同距離は、側面、組の順で番号の小さいものに固定する。
    _, kind, indices = next(g for g in gaps if g[0] <= minimum + TOLERANCE_MM)
    if minimum < 0 or minimum < required - TOLERANCE_MM:
        target = "板側面（既存穴を含む）" if kind == "side" else f"穴{indices[1]}"
        raise ValueError(f"穴{indices[0]}と{target}の余白が不足しています。"
                         f"実測{minimum:.8f}mm、下限{required:.8f}mm（穴番号は0始まり）")
    return {"required_mm": required, "minimum_mm": minimum,
            "kind": kind, "indices": indices}
