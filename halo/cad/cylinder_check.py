"""STEP往復前後の円筒面を一対一で照合する。長さはmm、軸は単位ベクトル。

centroid_mm(面の重心)とarea_mm2(面積)は任意。1面でもどちらかを持つ場合は、
前後の全ての面に両方を必須とし、同径・同軸の別の面を区別する。
"""

from numbers import Real

import numpy as np

RADIUS_TOL_MM = 0.005
AXIS_DOT_MIN = 1 - 1e-8
AXIS_ERROR_TOL = 1e-8
OFFSET_TOL_MM = 0.01
CENTROID_TOL_MM = 0.01
AREA_ABS_TOL_MM2 = 1e-8
AREA_REL_TOL = 1e-5

# 軸の長さのずれが内積判定(1e-8)を左右しないための上限
_UNIT_TOL = 1e-9
# 1ブロックで計算する組の数の目安(一時メモリの上限)
_BLOCK_PAIRS = 1_000_000


def _number(value, where):
    """有限の実数だけをfloatにして返す。"""
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, Real):
        raise ValueError(f"{where} は数値で指定してください")
    try:
        result = float(value)
    except OverflowError:
        result = float("inf")
    if not np.isfinite(result):
        raise ValueError(f"{where} が有限値ではありません")
    return result


def _vector(value, where):
    if isinstance(value, np.ndarray):
        value = value.tolist()
    if not isinstance(value, (list, tuple)) or len(value) != 3:
        raise ValueError(f"{where} は3要素の配列で指定してください")
    return [_number(v, f"{where}[{k}]") for k, v in enumerate(value)]


def _has_face_data(items):
    """重心か面積を持つ面が1つでもあるかを返す。型の検証は_loadで行う。"""
    return isinstance(items, (list, tuple)) and any(
        isinstance(item, dict) and ("centroid_mm" in item or "area_mm2" in item)
        for item in items
    )


def _load(items, name, enriched):
    """入力を検証し、半径(n,)・原点(n,3)・軸(n,3)の配列にする。

    enrichedなら重心(n,3)・面積(n,)を続けて返す。
    """
    if not isinstance(items, (list, tuple)):
        raise ValueError(f"{name} は辞書のリストで指定してください")
    keys = ("radius_mm", "origin_mm", "axis")
    if enriched:
        keys += ("centroid_mm", "area_mm2")
    radii, origins, axes, centroids, areas = [], [], [], [], []
    for i, item in enumerate(items):
        where = f"{name}[{i}]"
        if not isinstance(item, dict):
            raise ValueError(f"{where} は辞書で指定してください")
        for key in keys:
            if key not in item:
                raise ValueError(f"{where} に {key} がありません")
        radius = _number(item["radius_mm"], f"{where}.radius_mm")
        if radius <= 0:
            raise ValueError(f"{where}.radius_mm は正の値で指定してください")
        origin = _vector(item["origin_mm"], f"{where}.origin_mm")
        axis = _vector(item["axis"], f"{where}.axis")
        if not abs(np.hypot(np.hypot(axis[0], axis[1]), axis[2]) - 1) <= _UNIT_TOL:
            raise ValueError(f"{where}.axis が単位ベクトルではありません")
        if enriched:
            centroids.append(_vector(item["centroid_mm"], f"{where}.centroid_mm"))
            area = _number(item["area_mm2"], f"{where}.area_mm2")
            if area <= 0:
                raise ValueError(f"{where}.area_mm2 は正の値で指定してください")
            areas.append(area)
        radii.append(radius)
        origins.append(origin)
        axes.append(axis)
    result = (
        np.array(radii, dtype=float),
        np.array(origins, dtype=float).reshape(-1, 3),
        np.array(axes, dtype=float).reshape(-1, 3),
    )
    if enriched:
        result += (
            np.array(centroids, dtype=float).reshape(-1, 3),
            np.array(areas, dtype=float),
        )
    return result


def _errors(before, after):
    """ブロードキャスト可能な組の半径誤差・軸ずれ・軸内積の絶対値を返す。"""
    (r0, o0, a0), (r1, o1, a1) = before[:3], after[:3]
    radius = np.abs(r0 - r1)
    dx, dy, dz = (o1[..., k] - o0[..., k] for k in range(3))
    ax, ay, az = (a0[..., k] for k in range(3))
    # 原点差と「往復前」の軸との外積の長さ
    offset = np.sqrt(
        (dy * az - dz * ay) ** 2
        + (dz * ax - dx * az) ** 2
        + (dx * ay - dy * ax) ** 2
    )
    # 軸の反転は許容する
    dot = np.abs(ax * a1[..., 0] + ay * a1[..., 1] + az * a1[..., 2])
    return radius, offset, dot


def _face_errors(before, after):
    """組の重心間距離・面積差・面積差の許容値を返す。"""
    (c0, s0), (c1, s1) = before[3:], after[3:]
    dx, dy, dz = (c1[..., k] - c0[..., k] for k in range(3))
    distance = np.sqrt(dx**2 + dy**2 + dz**2)
    area_tol = AREA_ABS_TOL_MM2 + AREA_REL_TOL * np.maximum(s0, s1)
    return distance, np.abs(s0 - s1), area_tol


def _cost_matrix(before, after):
    """正規化誤差の和を返す。許容外の組はinfとする。"""
    n = len(before[0])
    cost = np.empty((n, n))
    step = max(1, _BLOCK_PAIRS // n)
    # 極端に大きい有限値の桁あふれはinf/nanとなり、下の比較で許容外になる
    with np.errstate(over="ignore", invalid="ignore"):
        for start in range(0, n, step):
            part = slice(start, start + step)
            block = tuple(values[part, None] for values in before)
            radius, offset, dot = _errors(block, after)
            valid = (
                (radius <= RADIUS_TOL_MM)
                & (dot >= AXIS_DOT_MIN)
                & (offset <= OFFSET_TOL_MM)
            )
            total = (
                radius / RADIUS_TOL_MM
                + offset / OFFSET_TOL_MM
                + np.maximum(1 - dot, 0) / AXIS_ERROR_TOL
            )
            if len(before) > 3:
                distance, area, area_tol = _face_errors(block, after)
                valid &= (distance <= CENTROID_TOL_MM) & (area <= area_tol)
                total += distance / CENTROID_TOL_MM + area / area_tol
            cost[part] = np.where(valid, total, np.inf)
    return cost


def _raise_unmatched(valid):
    """全件を照合できない原因の番号を示す。"""
    from scipy.optimize import linear_sum_assignment
    for name, axis in (("before", 1), ("after", 0)):
        missing = np.flatnonzero(~valid.any(axis=axis))
        if missing.size:
            raise ValueError(
                f"{name}[{missing[0]}] に許容差内で対応する円筒がありません"
                f"(該当 {missing.size} 件)"
            )
    # 候補はあるが取り合いになる場合は、最大照合で余る番号を示す
    rows, cols = linear_sum_assignment(~valid)
    left = np.flatnonzero(~valid[rows, cols])
    raise ValueError(
        f"before[{rows[left[0]]}] の候補が他の円筒と競合し、"
        f"一対一で照合できません(不足 {left.size} 件)"
    )


def match(before, after):
    """許容差内で正規化誤差の総和が最小の一対一照合を返す。"""
    enriched = _has_face_data(before) or _has_face_data(after)
    first = _load(before, "before", enriched)
    second = _load(after, "after", enriched)
    n, m = len(first[0]), len(second[0])
    if n != m:
        raise ValueError(f"円筒の数が一致しません: before={n}, after={m}")
    if n == 0:
        return {
            "indices": [],
            "max_radius_error_mm": 0.0,
            "max_offset_mm": 0.0,
            "max_axis_error": 0.0,
        }

    from scipy.optimize import linear_sum_assignment
    cost = _cost_matrix(first, second)
    try:
        # infの組は選ばれず、完全な照合がなければ例外になる
        _, indices = linear_sum_assignment(cost)
    except ValueError:
        _raise_unmatched(np.isfinite(cost))

    matched = tuple(v[indices] for v in second)
    radius, offset, dot = _errors(first, matched)
    result = {
        "indices": indices.tolist(),
        "max_radius_error_mm": float(radius.max()),
        "max_offset_mm": float(offset.max()),
        "max_axis_error": float(np.maximum(1 - dot, 0).max()),
    }
    if enriched:
        distance, area, _ = _face_errors(first, matched)
        result["max_centroid_error_mm"] = float(distance.max())
        result["max_area_error_mm2"] = float(area.max())
    return result
