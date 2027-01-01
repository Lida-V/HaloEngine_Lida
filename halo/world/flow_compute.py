# Copyright (c) 2026 Lida
"""初期化済みの描画デバイスで浅水を更新。床と外周の流量は固定し、細分した各ステップをGPU内で進める。"""
import ctypes as ct
import math
import operator
import numpy as np
from ..core.geom import dll, ptr


def advance(h, qx, qy, bed, dx, dt, steps, drag=1.65):
    """fluid._advance を steps 回行う。dt は細分した1回の秒数。h、qx、qy をその場で更新。"""
    from .fluid import G
    steps = operator.index(steps)
    if not 1 <= steps <= 65536 or not (dx > 0 and dt > 0 and math.isfinite(dx) and math.isfinite(dt)):
        raise ValueError("浅水の格子間隔と時間幅には正の有限値、細分数には1〜65536を指定してください")
    if not isinstance(h,np.ndarray) or h.ndim != 2:
        raise ValueError("水深は二次元の配列です")
    rows,cols = h.shape
    if not (1 <= rows <= 256 and 1 <= cols <= 256):
        raise ValueError("GPU格子の各辺は1〜256セルです")
    arrays = h,qx,qy,bed
    for i,(a,shape) in enumerate(zip(arrays,((rows,cols),(rows,cols+1),(rows+1,cols),(rows,cols)))):
        if not isinstance(a,np.ndarray) or a.shape != shape or a.dtype not in (np.float64,np.float32):
            raise ValueError("浅水の格子と面流量の形・型を確認してください")
        if i<3 and not a.flags.writeable: raise ValueError("浅水の更新先が読み取り専用です")
    d = dll()
    solve = getattr(d,"hr_flow_advance",None)
    if solve is None: raise RuntimeError("浅水のGPU計算に対応したDLLが必要です")
    if solve.argtypes is None:
        solve.argtypes = [ct.c_int]*2 + [ct.c_void_p]*4 + [ct.c_double]*3 + [ct.c_int]
        solve.restype = ct.c_int
    buffers = [a if a.dtype==np.float64 and a.flags.c_contiguous and a.flags.aligned
               else np.require(a,np.float64,["C","A"]) for a in arrays]
    ratio = dt/dx
    if not solve(cols,rows,*(ptr(a) for a in buffers),ratio,G*ratio,math.exp(-drag*dt),steps):
        raise RuntimeError(d.hc_error().decode("utf8","replace"))
    for a,b in zip(arrays[:3],buffers):
        if a is not b: a[...] = b
