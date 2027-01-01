# Copyright (c) 2026 Lida
"""CPU確認図。小さな三角形の画素をまとめ、最前面と面選択を同じ計算で求める。"""
import numpy as np


def fragments(a, b, c, normals, both, size, include=None):
    if len(a)>=2048 and 0<size<=1024:
        from .live import accelerators,samples
        fn = accelerators()[1]
        if fn is not None:
            back = normals[:,2]<0
            normals[back] *= -1
            use = (~back | both)
            if include is not None:
                use &= include
            yield from samples(fn,a,b,c,use,size)
            return
    ab, ac = b-a, c-a
    det = ab[:,0]*ac[:,1]-ab[:,1]*ac[:,0]
    lo = np.maximum(0,np.ceil(np.minimum(np.minimum(a,b),c)[:,:2])).clip(max=size).astype(int)
    hi = np.minimum(size,np.floor(np.maximum(np.maximum(a,b),c)[:,:2])+1).clip(min=0).astype(int)
    dx, dy = (hi-lo).T
    back = normals[:,2] < 0
    valid = (~back | both) & (abs(det)>=1e-12) & (dx>0) & (dy>0)
    keep = np.flatnonzero(valid if include is None else valid & include)
    normals[back] *= -1
    totals = np.cumsum((dx*dy)[keep])
    start = 0
    while start < len(keep):
        base = totals[start-1] if start else 0
        end = max(start+1, np.searchsorted(totals,base+262144,side="right"))
        ids = keep[start:end]
        start = end
        counts = dx[ids]*dy[ids]
        face = np.repeat(ids,counts)
        p = np.arange(len(face))-np.repeat(np.cumsum(counts)-counts,counts)
        x, y = lo[face,0]+p%dx[face], lo[face,1]+p//dx[face]
        u, v = x-a[face,0], y-a[face,1]
        s = (u*ac[face,1]-v*ac[face,0])/det[face]
        t = (ab[face,0]*v-ab[face,1]*u)/det[face]
        z = a[face,2]+s*ab[face,2]+t*ac[face,2]
        valid = (s>=-1e-9)&(t>=-1e-9)&(s+t<=1+1e-9)
        yield x[valid],y[valid],z[valid],face[valid],s[valid],t[valid]


def raster(a, b, c, normals, both, size, pixels, depth, bary, include=None):
    for x,y,z,face,s,t in fragments(a,b,c,normals,both,size,include):
        hit = np.flatnonzero(z>depth[y,x])
        ix = y[hit]*size+x[hit]
        np.maximum.at(depth.ravel(),ix,z[hit])
        # 同じ深度では、従来の順番と同じ最初の面を残す。
        win = hit[z[hit]==depth.ravel()[ix]]
        idx = y[win]*size+x[win]
        pixels.ravel()[idx] = len(a)
        np.minimum.at(pixels.ravel(),idx,face[win])
        win = win[face[win]==pixels.ravel()[idx]]
        bary[y[win],x[win]] = np.stack([1-s[win]-t[win],s[win],t[win]],axis=1)
