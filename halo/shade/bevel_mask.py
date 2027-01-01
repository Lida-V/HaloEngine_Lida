"""象嵌・型押し用のベベル（周期境界つき白黒マスクから高さと縁を作る）。

距離の単位は画素。上下左右は反対端へつながるので、結果はタイル状に並べられる。
"""
import numpy as np
from scipy import ndimage

MIN_SIZE, MAX_SIZE = 2, 2048
MIN_WIDTH, MAX_WIDTH = 0.5, 32.0


def _check(mask, width):
    if not isinstance(mask, np.ndarray) or mask.dtype != np.bool_:
        raise ValueError("maskはbool型のnumpy配列にしてください")
    if mask.ndim != 2 or not all(MIN_SIZE <= n <= MAX_SIZE for n in mask.shape):
        raise ValueError("maskは縦横各2〜2048の2次元配列にしてください")
    # np.bool_はnp.integerに含まれないが、Pythonのboolはintに含まれる。
    if isinstance(width, bool) or not isinstance(
        width, (int, float, np.integer, np.floating)
    ):
        raise ValueError("widthは実数にしてください")
    # NaNと無限大もこの比較で弾かれる。
    if not MIN_WIDTH <= width <= MAX_WIDTH:
        raise ValueError("widthは0.5〜32画素の有限値にしてください")
    return np.asarray(mask), float(width)


def bevel(mask, width):
    """(height, edge)を返す。どちらもmaskと同寸のfloat32で、値は0〜1。

    heightは内側(True)で1、外側で0へ向かう滑らかな段差。edgeは境界付近の帯。
    """
    mask, width = _check(mask, width)
    if mask.all() or not mask.any():
        # 反対色が無いので距離は無限大。全面が飽和する。
        return mask.astype(np.float32), np.zeros(mask.shape, np.float32)

    # 距離がwidth+0.5以上なら飽和するので、それより遠い画素は不要。
    # また周期境界での最寄り画素は各軸で寸法の半分以内にあるため、そこでも打ち切れる。
    reach = int(np.ceil(width + 0.5))
    py, px = (min(reach, n // 2) for n in mask.shape)
    tiled = np.pad(mask, ((py, py), (px, px)), mode="wrap")
    core = (slice(py, py + mask.shape[0]), slice(px, px + mask.shape[1]))

    inside = ndimage.distance_transform_edt(tiled)[core] - 0.5
    outside = ndimage.distance_transform_edt(~tiled)[core] - 0.5
    d = np.where(mask, inside, -outside)

    t = np.clip(0.5 + 0.5 * d / width, 0.0, 1.0)
    height = t * t * (3.0 - 2.0 * t)
    edge = 4.0 * height * (1.0 - height)
    return height.astype(np.float32), edge.astype(np.float32)
