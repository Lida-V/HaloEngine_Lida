"""JSONのロフトの断面を編集する純関数。座標と半径は設計単位。"""

import math
from copy import deepcopy
from fractions import Fraction

from .features import sections


def _lerp(a, b, t):
    return a if a == b else a * (1 - t) + b * t


def _between(low, high, z):
    """隣り合う2断面から、高さzの断面を線形補間で作る。"""
    a, b = low["at"], high["at"]
    # 符号が異なる大きな高さでも、差を取る時点で桁あふれさせない。
    start = Fraction(a[2])
    t = float((Fraction(z) - start) / (Fraction(b[2]) - start))
    row = {"at": [_lerp(a[0], b[0], t), _lerp(a[1], b[1], t), z]}
    if all("radius" in r and "profile" not in r for r in (low, high)):
        row["radius"] = _lerp(low["radius"], high["radius"], t)
    elif all("profile" in r and "radius" not in r for r in (low, high)):
        p, q = low["profile"], high["profile"]
        if len(p) != len(q):
            raise ValueError("前後の断面の点数が一致しません")
        row["profile"] = [
            [_lerp(u[0], v[0], t), _lerp(u[1], v[1], t)] for u, v in zip(p, q)
        ]
    else:
        raise ValueError("前後の断面はどちらもradius、又はどちらもprofileにしてください")
    return row


def insert(rows, z):
    """検査済みのrowsの2段間に高さzの断面を補間して加え、新しいlistを返す。"""
    try:
        valid = (
            isinstance(z, (int, float))
            and not isinstance(z, bool)
            and math.isfinite(z)
        )
    except OverflowError:
        valid = False
    if not valid:
        raise ValueError("高さzは有限の数値にしてください")
    if any(row["at"][2] == z for row in rows):
        raise ValueError("同じ高さの断面が既にあります")
    for i in range(1, len(rows)):
        if rows[i - 1]["at"][2] < z < rows[i]["at"][2]:
            break
    else:
        raise ValueError("高さzは既存の断面の間にしてください")
    result = [deepcopy(row) for row in rows]
    result.insert(i, _between(rows[i - 1], rows[i], z))
    sections(result)
    return result


def remove(rows, index):
    """検査済みのrowsから0始まりのindexの断面を除き、新しいlistを返す。"""
    if not isinstance(index, int) or isinstance(index, bool):
        raise ValueError("断面の番号は整数にしてください")
    if not 0 <= index < len(rows):
        raise ValueError("断面の番号が範囲外です")
    if len(rows) <= 2:
        raise ValueError("断面は2つ以上残してください")
    result = [deepcopy(row) for i, row in enumerate(rows) if i != index]
    sections(result)
    return result
