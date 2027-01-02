# Copyright (c) 2027 Lida
"""衣服部品ごとの保水・厚さ方向の移動と面内異方性。"""
from dataclasses import dataclass, replace
import numpy as np
from scipy.sparse import coo_matrix,diags


@dataclass(frozen=True)
class Weave:
    capacity: float | None = None
    thickness_mm: float = .6
    ratio: float = 3.
    warp: tuple = (0.,0.,1.)

    def __post_init__(self):
        for name,lo,hi in (("capacity",0,600),("thickness_mm",.05,6),("ratio",.1,12)):
            x = getattr(self,name)
            if name=="capacity" and x is None: continue
            if type(x) not in (float,int) or not lo<=x<=hi:
                raise ValueError(f"布の {name} は {lo}〜{hi}")
        w = np.asarray(self.warp,dtype=float)
        if w.shape!=(3,) or not 1.e-8<np.linalg.norm(w)<1.e8:
            raise ValueError("warp は静止形の縦糸方向を表す3成分のベクトルです")


def overrides(detail,settings):
    if not isinstance(settings,dict): raise ValueError("materials は部品名をキーとする辞書です")
    result = {}
    for name,row in settings.items():
        if not isinstance(row,dict): raise ValueError(f"{name} の材質を確認してください")
        common = {k:v for k,v in row.items() if k in
                  ("stain","drying","wick","diffusion","clump","adhesion",
                   "diameter_um","wet_gpa","dry_gpa")}
        weave = {k:v for k,v in row.items() if k in Weave.__annotations__}
        unknown = set(row)-set(common)-set(weave)
        if unknown: raise ValueError(f"{name} の不明な項目 {unknown}")
        weave.setdefault("thickness_mm",detail.thickness_mm)
        weave.setdefault("ratio",detail.ratio)
        result[name] = replace(detail,**common),Weave(**weave)
    return result


def conductance(v,t,capacity,opt,weave):
    """静止面の辺に直交する双対長 / 辺長。負の合計を切り、飽和度の最大値を守る。"""
    warp = np.asarray(weave.warp)/np.linalg.norm(weave.warp)
    i,j,k = np.vstack((t,t[:,[1,2,0]],t[:,[2,0,1]])).T
    a,b = v[i]-v[k],v[j]-v[k]
    twice = np.linalg.norm(np.cross(a,b),axis=1)
    cot = (a*b).sum(1)/np.maximum(1.e-15,twice)
    cot[twice<1.e-14] = 0.
    d = v[i]-v[j]
    factor = (d@warp)**2/np.maximum(1.e-16,(d*d).sum(1))
    D = opt.diffusion*1.5e-5*(1+(weave.ratio-1)*factor)
    g = .5*cot*D*capacity*.0005
    K = coo_matrix((g,(i,j)),(len(v),)*2).tocsr()
    K = K+K.T
    K.data[:] = np.maximum(0,K.data)
    K.eliminate_zeros()
    return diags(np.asarray(K.sum(1)).ravel())-K
