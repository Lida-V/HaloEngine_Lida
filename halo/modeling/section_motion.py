# Copyright (c) 2026 Lida
"""三角網と骨に直交する平面の交線。骨軸を囲む最内の閉曲線を選択。"""
import numpy as np


def section(v,tri,origin,axis):
    n = float(np.linalg.norm(axis))
    if not np.isfinite(n) or n<1e-9:
        return None
    z = axis/n
    x = np.cross(z,np.eye(3)[np.argmin(np.abs(z))])
    x /= np.linalg.norm(x)
    basis = np.stack((x,np.cross(z,x))).T
    local = np.asarray(v,float)-origin
    h = local@z
    faces = tri[(h[tri].min(1)<0)&(h[tri].max(1)>=0)]
    if not len(faces):
        return None
    a,b = faces,np.roll(faces,-1,axis=1)
    mask = (h[a]<0)!=(h[b]<0)
    a,b = a[mask],b[mask]
    t = (h[a]/(h[a]-h[b]))[:,None]
    pts = ((1-t)*local[a]+t*local[b])@basis
    # UVの縫い目を0.001 mm単位で寄せる。分岐・開いた断面は欠測。
    ends,idx = np.unique(np.round(pts,6),axis=0,return_inverse=True)
    adj = {}
    for i,j in idx.reshape(-1,2):
        if i!=j:
            adj.setdefault(i,set()).add(j)
            adj.setdefault(j,set()).add(i)
    loops = []
    seen = set()
    for start in adj:
        if start in seen:
            continue
        path = []
        a,b = None,start
        while b not in seen:
            seen.add(b)
            path.append(b)
            if len(adj[b])!=2:
                break
            a,b = b,min(adj[b]-{a})
        if b!=start or len(path)<3 or len(adj[b])!=2:
            continue
        p = ends[path]
        q = np.roll(p,-1,axis=0)
        cross = p[:,0]*q[:,1]-p[:,1]*q[:,0]
        if abs(np.arctan2(cross,(p*q).sum(1)).sum())<np.pi:
            continue
        area = abs(float(cross.sum()))/2
        if area>1e-10:
            loops.append(dict(area_m2=area,perimeter_m=float(np.linalg.norm(p-q,axis=1).sum()),points=len(p)))
    return min(loops,key=lambda r:r["area_m2"],default=None)


def trial(ring,length,rest,strength,limit):
    """長さと断面積の積を一定とする断面の別案。メッシュや筋力は変えない。"""
    if not np.isfinite([strength,limit]).all() or not 0<=strength<=1 or not 0<=limit<=1:
        raise ValueError("強さ・許容面積変化は0〜1で指定してください")
    if ring is None or not np.isfinite([length,rest]).all() or min(length,rest)<=0:
        return dict(checked=False,reason="閉断面または経路長が欠測")
    ratio = 1+strength*(rest/length-1)
    ok = abs(ratio-1)<=limit+1e-12
    return dict(checked=True,accepted=ok,area_ratio=ratio,
                area_m2=ring["area_m2"]*(ratio if ok else 1.),
                perimeter_m=ring["perimeter_m"]*(ratio**.5 if ok else 1.),
                reason=None if ok else "断面積の変化が指定範囲外")
