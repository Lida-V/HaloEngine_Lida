# Copyright (c) 2026 Lida
"""複数姿勢で2辺の中点と自由端を同時に調整。計算内の長さは mm。"""
import numpy as np
from .clearance import separation


def normals(faces):
    return np.cross(faces[...,1,:]-faces[...,0,:],faces[...,2,:]-faces[...,0,:])


def distortion(reference,faces):
    n = normals(reference)
    v = normals(faces)
    squared = (n*n).sum(-1)
    if np.any(squared<=1.e-24):
        raise ValueError("分割前のひだに面積がありません")
    projected = (v*n).sum(-1)
    cosine = projected/np.maximum(np.sqrt(squared*(v*v).sum(-1)),1.e-30)
    return projected/squared,np.clip(cosine,-1,1)


def offsets(transform,x):
    # x は共通端の移動と、中点へ追従させた後に加える2点の移動。
    d = np.einsum("nkij,kj->nki",transform,x.reshape(3,3))
    d[:,1:] += d[:,:1]*.5
    return d


def solve(rest,transform,opponents,tri,limit,free_tip):
    """rest は共通端・両隣・中点2つ。相手1面と姿勢の組ごとに1行。"""
    from scipy.optimize import minimize
    before = rest[:,tri]
    def geometry(x):
        points = rest.copy()
        points[:,[0,3,4]] += offsets(transform,x)
        return points[:,tri]

    def score(x):
        ratio,cosine = distortion(before,geometry(x))
        return x@x + 8*np.mean((ratio-1)**2+2*(1-cosine))

    def bounds(x):
        faces = geometry(x)
        ratio,cosine = distortion(before,faces)
        other = np.broadcast_to(opponents[:,None],faces.shape)
        gap = separation(np.concatenate((faces,other),axis=2).reshape(-1,6,3))[0]
        shift = x.reshape(3,3)
        total = shift.copy()
        total[1:] += .5*shift[0]
        # 旋回でコマ間に約0.010 mm縮んだ。丸め分も含めて0.024 mmを目標とする。
        return np.r_[gap-.024,(.098-abs(ratio-1)).ravel(),(cosine-.979).ravel(),
                     limit**2-(shift**2).sum(1),limit**2-(total**2).sum(1)]

    ranges = [(-limit,limit) if free_tip or i>=3 else (0.,0.) for i in range(9)]
    res = minimize(score,np.zeros(9),method="SLSQP",bounds=ranges,
                   constraints=dict(type="ineq",fun=bounds),options=dict(ftol=1.e-10,maxiter=64))
    if not np.isfinite(res.x).all() or np.min(bounds(res.x)) < -1.e-8:
        return None
    return res.x.reshape(3,3),float(res.fun)
