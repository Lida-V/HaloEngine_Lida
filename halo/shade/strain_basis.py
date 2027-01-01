"""三角形面の主伸長比(変形勾配の最大特異値)に上限を設ける罰則。座標の単位はm。"""

import numpy as np

_EPS = np.finfo(np.float64).eps
_MIN_ASPECT = 1e-12  # 最小の高さ / 最長辺 がこれ以下なら縮退とみなす


def _array(value, tail, name):
    try:
        a = np.asarray(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name}: 配列に変換できません") from exc
    if a.dtype.kind not in "fiu":
        raise ValueError(f"{name}: 実数配列が必要です")
    if a.ndim != 3 or a.shape[1:] != tail:
        raise ValueError(f"{name}: 形は(T,{tail[0]},{tail[1]})が必要です")
    with np.errstate(over="ignore"):
        a = a.astype(np.float64)
    if not np.isfinite(a).all():
        raise ValueError(f"{name}: 非有限値があります")
    return a


def basis(rest):
    """静止時頂点(T,3,3)から、面内直交座標での重心座標の勾配(T,3,2)[1/m]を返す。

    面内座標の第1軸は頂点0→1の向き。縮退面と、座標の丸め誤差に埋もれる面はValueError。
    """
    p = _array(rest, (3, 3), "rest")
    with np.errstate(all="ignore"):
        e = p[:, 1:] - p[:, :1]
        scale = np.abs(e).max(axis=(1, 2))
        if not (np.isfinite(scale).all() and (scale > 0).all()):
            raise ValueError("rest: 縮退した三角形、または範囲外の座標があります")
        e /= scale[:, None, None]
        a = np.linalg.norm(e[:, 0], axis=1)
        longest = np.maximum(
            np.maximum(a, np.linalg.norm(e[:, 1], axis=1)), np.linalg.norm(e[:, 1] - e[:, 0], axis=1)
        )
        area2 = np.linalg.norm(np.cross(e[:, 0], e[:, 1]), axis=1)
        height = area2 / longest
        noise = 8 * _EPS * (np.abs(p).max(axis=(1, 2)) / scale)
        if not ((a > 0) & (height > _MIN_ASPECT * longest) & (height > noise)).all():
            raise ValueError("rest: 縮退した三角形があります")
        # 面内座標は 頂点0=(0,0), 頂点1=(a,0), 頂点2=(b,h)
        b = np.einsum("ti,ti->t", e[:, 0], e[:, 1]) / a
        h = area2 / a
        g = np.zeros((len(p), 3, 2))
        g[:, 1, 0] = 1 / a
        g[:, 1, 1] = -b / area2
        g[:, 2, 1] = 1 / h
        g /= scale[:, None, None]
        g[:, 0] = -(g[:, 1] + g[:, 2])
    if not np.isfinite(g).all():
        raise ValueError("rest: 三角形が小さすぎて勾配を表現できません")
    return g


def penalty(g, posed, limit):
    """(最大特異値(T,), sum(max(s-limit,0)**2), posedに関する勾配(T,3,3))を返す。

    特異値が重複する面では劣勾配の一つを返す。s<=limitの面の勾配は0。
    """
    g = _array(g, (3, 2), "g")
    p = _array(posed, (3, 3), "posed")
    if len(g) != len(p):
        raise ValueError("gとposedの面数が異なります")
    lim = np.asarray(limit)
    if lim.ndim != 0 or lim.dtype.kind not in "fiu" or not np.isfinite(lim) or lim <= 0:
        raise ValueError("limit: 正の有限スカラーが必要です")
    lim = float(lim)

    with np.errstate(all="ignore"):
        # posed^T @ g を頂点0基準で計算し、平行移動による桁落ちを避ける。
        # basis()のgでは、この加算順で残差restsumが厳密に0になる。
        restsum = g[:, 0] + (g[:, 1] + g[:, 2])
        f = (p - p[:, :1]).transpose(0, 2, 1) @ g + p[:, 0, :, None] * restsum[:, None, :]
        scale = np.abs(f).max(axis=(1, 2))
        fn = f / np.where(scale > 0, scale, 1.0)[:, None, None]

        gram = fn.transpose(0, 2, 1) @ fn
        half = 0.5 * (gram[:, 0, 0] + gram[:, 1, 1])
        d = 0.5 * (gram[:, 0, 0] - gram[:, 1, 1])
        off = gram[:, 0, 1]
        r = np.hypot(d, off)
        s = scale * np.sqrt(half + r)

        # 最大固有ベクトル。dの符号で式を分けて桁落ちを避け、重複時(r=0)は(1,0)。
        safe = np.where(r > 0, r, 1.0)
        c, q = np.where(r > 0, d / safe, 1.0), off / safe
        v = np.where((c >= 0)[:, None], np.stack((1 + c, q), 1), np.stack((q, 1 - c), 1))
        v /= np.linalg.norm(v, axis=1)[:, None]
        u = np.einsum("tij,tj->ti", fn, v)
        un = np.linalg.norm(u, axis=1)
        u /= np.where(un > 0, un, 1.0)[:, None]

        excess = np.maximum(s - lim, 0.0)
        energy = float(excess @ excess)
        weight = 2 * excess[:, None] * np.einsum("tkj,tj->tk", g, v)
        grad = weight[:, :, None] * u[:, None, :]
    if not (np.isfinite(s).all() and np.isfinite(energy) and np.isfinite(grad).all()):
        raise ValueError("計算結果が倍精度の範囲を超えました")
    return s, energy, grad
