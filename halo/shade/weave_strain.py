"""衣装三角形の主伸長比（面内線形写像の特異値）を求める。座標の単位は m。"""

import numpy as np

# 静止面の「最長辺に対する高さの比」がこの値以下なら縮退とみなす。
_REST_FLATNESS = 1e-8
# 変形後の高さが座標の丸め誤差（この係数 x eps x 座標の大きさ）以下なら潰れとみなす。
_ROUNDOFF = 8.0 * np.finfo(np.float64).eps


def _triangles(value, name):
    if not isinstance(value, np.ndarray):
        raise ValueError(f"{name} は ndarray で指定してください")
    if value.dtype.kind not in "iuf":
        raise ValueError(f"{name} は実数配列で指定してください")
    if value.ndim != 3 or value.shape[1:] != (3, 3):
        raise ValueError(f"{name} の形は (N, 3, 3) にしてください")
    with np.errstate(over="ignore"):
        result = np.asarray(value, dtype=np.float64)
    if not np.isfinite(result).all():
        raise ValueError(f"{name} に非有限値があります")
    return result


def _norm(vectors):
    return np.sqrt(np.einsum("...i,...i->...", vectors, vectors))


def _scaled_edges(triangles):
    """辺 01, 12, 20 と面ごとの尺度を返す（辺は尺度で割った値）。"""
    edges = np.roll(triangles, -1, axis=1) - triangles
    scale = np.abs(edges).max(axis=(1, 2))
    safe = np.where(scale > 0.0, scale, 1.0)
    return edges / safe[:, None, None], safe


def stretches(rest, posed):
    """静止面から変形面への主伸長比を float64 (N, 2) で返す。

    rest, posed は形 (N, 3, 3) の実数 ndarray。各行は最小、最大の順。
    静止面が縮退した行は両方 nan、変形後に潰れた方向は 0。
    不正な入力は ValueError。
    """
    rest = _triangles(rest, "rest")
    posed = _triangles(posed, "posed")
    if rest.shape != posed.shape:
        raise ValueError("rest と posed の面数を一致させてください")
    result = np.full((len(rest), 2), np.nan, dtype=np.float64)
    if not len(rest):
        return result

    edges, rest_scale = _scaled_edges(rest)
    lengths = _norm(edges)
    base = lengths.argmax(axis=1)
    rows = np.arange(len(rest))
    # 静止面の最長辺 e1 と、その終点から出る次の辺 e2 を基底にする。
    e1, e2 = edges[rows, base], edges[rows, (base + 1) % 3]
    length = lengths[rows, base]
    area = _norm(np.cross(e1, e2))
    valid = area > _REST_FLATNESS * length * length
    if not valid.any():
        return result

    rows, base = rows[valid], base[valid]
    e1, e2, length, area = e1[valid], e2[valid], length[valid], area[valid]
    deformed, posed_scale = _scaled_edges(posed)
    d1, d2 = deformed[rows, base], deformed[rows, (base + 1) % 3]
    posed_scale = posed_scale[valid]

    # 静止面の正規直交基底に対する 3x2 写像の列ベクトル。
    slope = np.einsum("ij,ij->i", e1, e2) / (length * length)
    first = d1 / length[:, None]
    second = (d2 - slope[:, None] * d1) * (length / area)[:, None]
    aa = np.einsum("ij,ij->i", first, first)
    bb = np.einsum("ij,ij->i", second, second)
    ab = np.einsum("ij,ij->i", first, second)
    largest = np.sqrt(0.5 * (aa + bb + np.hypot(aa - bb, 2.0 * ab)))

    # 最小値は桁落ちを避け、面積比（特異値の積）から求める。
    posed_area = _norm(np.cross(d1, d2))
    smallest = np.divide(posed_area / area, largest,
                         out=np.zeros_like(largest), where=largest > 0.0)
    smallest = np.minimum(smallest, largest)
    posed_length = _norm(deformed[valid]).max(axis=1)
    magnitude = np.abs(posed[valid]).max(axis=(1, 2)) / posed_scale
    smallest[posed_area <= _ROUNDOFF * magnitude * posed_length] = 0.0

    ratio = posed_scale / rest_scale[valid]
    result[valid] = np.column_stack((smallest * ratio, largest * ratio))
    return result
