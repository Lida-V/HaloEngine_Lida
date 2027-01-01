"""既存衣装のUVに刺繍などの帯柄を入れるための適用率マスク。

配列は [行, 列]。行0を画像の上端、列0を左端とする。
距離は画像の一辺を1とするUV比であり、メートルではない。
"""
import numpy as np

_EDGES = ("top", "bottom", "left", "right", "both", "frame", "all")


def _number(value, name):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} は整数か浮動小数で指定してください")
    return value


def trim(size, edge, width, fade):
    """正方画像の柄適用率を (size, size) の float32 (0..1) で返す。

    size: 一辺の画素数 (8〜4096の整数)
    edge: top / bottom / left / right / both(上下) / frame(四辺) / all(全面)
    width: 辺からの帯幅 (0より大きく1以下)
    fade: 帯の内側の端をぼかす幅 (0以上width以下)。0なら境界はぼかさない。
    不正な値は ValueError。all でも width と fade を検査する。
    """
    if isinstance(size, bool) or not isinstance(size, int) or not 8 <= size <= 4096:
        raise ValueError("size は8〜4096の整数で指定してください")
    if not isinstance(edge, str) or edge not in _EDGES:
        raise ValueError("edge は " + ", ".join(_EDGES) + " のいずれかです")
    # NaN・無限大は範囲比較で弾かれる。巨大な整数も変換前に弾く。
    if not 0 < _number(width, "width") <= 1:
        raise ValueError("width は0より大きく1以下の有限値で指定してください")
    if not 0 <= _number(fade, "fade") <= width:
        raise ValueError("fade は0以上width以下の有限値で指定してください")

    if edge == "all":
        return np.ones((size, size), dtype=np.float32)

    # 一次元の距離で適用率を求め、必要な向きへ広げる。
    near = (np.arange(size, dtype=np.float64) + 0.5) / size
    if edge in ("bottom", "right"):
        distance = near[::-1]
    elif edge in ("both", "frame"):
        distance = np.minimum(near, near[::-1])
    else:
        distance = near

    line = (distance < width).astype(np.float32)
    if fade > 0:
        middle = (distance > width - fade) & (distance < width)
        t = np.clip((width - distance[middle]) / fade, 0.0, 1.0)
        line[middle] = t * t * (3.0 - 2.0 * t)

    if edge == "frame":
        # 適用率は距離に対し単調減少なので、最寄り辺の値は最大値に等しい。
        return np.maximum(line[:, None], line[None, :])
    if edge in ("left", "right"):
        return np.tile(line, (size, 1))
    return np.repeat(line[:, None], size, axis=1)
