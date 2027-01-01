"""周囲の三角形の面積・辺・反転を一括で制約にした頂点の移動方向探索。"""
import numpy as np
from . import relief


def ring(q,i,area,edge):
    axis = q[i-2]-q[i-1]
    axis /= max(np.linalg.norm(axis),1e-20)
    h = q[i]-q[i-1]
    h -= axis*(axis@h)
    normal = np.cross(axis,h)
    if 0.<area<.1:
        # 高さを回し、対辺に沿って位置を変えても目標面積は変わらない。
        a = np.deg2rad(np.arange(-86,87,8))[:,None]
        for target in (.1004,.126,.18):
            u = (h*np.cos(a)+normal*np.sin(a))*target/area-h
            v = axis*np.linalg.norm(u,axis=1,keepdims=True)
            yield np.vstack([u+f*v for f in (0.,-.2,.2,-.5,.5,-1.,1.,-2.,2.)])
    for j in (i-1,i-2):
        side = q[i]-q[j]
        limit = edge[i if j==i-1 else (i+1)%3]
        length = np.linalg.norm(side)
        if length>limit*2.5:
            u = side/length
            n = normal/max(1e-20,np.linalg.norm(normal))
            a = np.deg2rad(np.arange(0,360,15))[:,None]
            v = n*np.cos(a)+np.cross(u,n)*np.sin(a)
            for angle in (.025,.065,.12,.2,.32,.48):
                yield (u*np.cos(angle)+v*np.sin(angle))*(limit*2.49)-side


def options(v,t,face,inv,around,ref):
    """移動量が小さく、周辺を含む異常の減少数が大きい候補を優先。"""
    q = v[t[face]]
    _,a,_ = relief.measure(q[None],(ref[0][face:face+1],ref[1][face:face+1]))
    ranked = []
    for i,point in enumerate(t[face]):
        choices = list(ring(q,i,a[0],ref[1][face]))
        if not choices:
            continue
        d = np.vstack(choices)
        d = d[np.linalg.norm(d,axis=1)<relief.LIMIT]
        if not len(d):
            continue
        mask = around[(inv[t[around]]==inv[point]).any(1)]
        tri = t[mask]
        shape = v[tri]
        mark = inv[tri]==inv[point]
        # 頂点の移動について法線の外積は一次式。辺の長さの二乗は二次式。
        e = shape-np.roll(shape,1,axis=1)
        signs = mark.astype(int)-np.roll(mark,1,axis=1)
        n = np.cross(e[:,1],e[:,2])
        h = signs[:,1,None]*e[:,2]-signs[:,2,None]*e[:,1]
        moved = n+np.cross(d[:,None],h)
        length = np.linalg.norm(moved,axis=2)
        before = np.nan_to_num(np.linalg.norm(n,axis=1)/ref[0][mask],nan=1.)
        after = np.nan_to_num(length/ref[0][mask],nan=1.)
        edges = np.nan_to_num(np.linalg.norm(e,axis=2)/ref[1][mask],nan=1.).max(1)
        sizes = np.linalg.norm(e+d[:,None,None]*signs[:,:,None],axis=3)
        updated = np.nan_to_num(sizes/ref[1][mask],nan=1.).max(2)
        ok = ((moved*n).sum(2)>0).all(1)
        ok &= (after>=np.minimum(before,.1)-1e-7).all(1)
        ok &= (updated<=np.maximum(edges,2.5)+1e-7).all(1)
        benefit = relief.count(before,edges)-(after<.1).sum(1)-(updated>2.5).sum(1)
        ids = np.flatnonzero(ok&(benefit>0))
        norm = np.linalg.norm(d,axis=1)
        # 同じ方向に偏らないよう、短い移動と角度の異なる案を残す。
        seen = set()
        for j in ids[np.lexsort((norm[ids],-benefit[ids]))]:
            bucket = tuple(np.rint(3*d[j]/max(norm[j],1e-12)))
            if bucket in seen:
                continue
            seen.add(bucket)
            ranked.append((-benefit[j],norm[j],i,d[j]))
            if len(seen)==32:
                break
    return [{i:d} for _,_,i,d in sorted(ranked,key=lambda x:x[:3])]
