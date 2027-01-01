"""制作時だけ立体カーネルを使う。通常の読込・曲面計算はNumPyとSciPy。"""
from .design import parse, read
from .nurbs import Curve, Surface

__all__ = ["Curve", "Surface", "parse", "read"]
