"""絵の上へ線・丸・矢印を描く。OpenCV の無い端末で、同じ名前と引数の関数の代わりに使う（色は0〜255、縁は1画素でなめらか）。

    pen = strokes.pen()      OpenCV があればそれ、無ければこのモジュール
"""
import sys
import numpy as np

LINE_AA = 16
WIDER = 1.                          # OpenCV のなめらかな線は、指定より約1画素太い


def pen():
    try:
        import cv2
        return cv2
    except ImportError:
        return sys.modules[__name__]


def _paint(img, lo, hi, near, color):
    """near(x, y)：線の縁までの距離（画素、内側が負）。lo〜hi の中だけを塗る"""
    h, w = img.shape[:2]
    x0, y0 = max(int(np.floor(lo[0])), 0), max(int(np.floor(lo[1])), 0)
    x1, y1 = min(int(np.ceil(hi[0])) + 1, w), min(int(np.ceil(hi[1])) + 1, h)
    if x0 >= x1 or y0 >= y1:
        return
    y, x = np.mgrid[y0:y1, x0:x1].astype(np.float32)
    a = np.clip(.5 - near(x, y), 0, 1)[..., None]
    part = img[y0:y1, x0:x1]
    part[...] = np.rint(part * (1 - a) + np.asarray(color, np.float32) * a)


def _segment(img, a, b, color, width):
    a, b, r = np.asarray(a, float), np.asarray(b, float), (width + WIDER * (width > 1)) / 2
    d = b - a
    n = max(float(d @ d), 1e-9)
    def near(x, y):
        t = np.clip(((x - a[0]) * d[0] + (y - a[1]) * d[1]) / n, 0, 1)
        return np.hypot(x - a[0] - t * d[0], y - a[1] - t * d[1]) - r
    _paint(img, np.minimum(a, b) - r - 1, np.maximum(a, b) + r + 1, near, color)


def polylines(img, lines, closed, color, thickness=1, lineType=LINE_AA, shift=0):
    for q in lines:
        q = np.asarray(q, float).reshape(-1, 2) / (1 << shift)
        for a, b in zip(q, np.roll(q, -1, 0) if closed else q[1:]):
            _segment(img, a, b, color, thickness)
    return img


def circle(img, center, radius, color, thickness=1, lineType=LINE_AA):
    c, half = np.asarray(center, float), (thickness + WIDER * (thickness > 1)) / 2 if thickness > 0 else 0.
    def near(x, y):
        d = np.hypot(x - c[0], y - c[1]) - radius
        return d if thickness < 0 else np.abs(d) - half
    _paint(img, c - radius - half - 1, c + radius + half + 1, near, color)
    return img


def arrowedLine(img, a, b, color, thickness=1, lineType=LINE_AA, tipLength=.1):
    a, b = np.asarray(a, float), np.asarray(b, float)
    _segment(img, a, b, color, thickness)
    back = (a - b) * tipLength
    for k in (1, -1):                       # 矢の先。OpenCV と同じ45度
        _segment(img, b, b + (np.array([[1, -k], [k, 1]]) @ back) * .5 ** .5, color, thickness)
    return img
