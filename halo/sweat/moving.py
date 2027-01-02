# Copyright (c) 2027 Lida
"""弾道上の点と、頂点を線形補間する移動三角形の最初の交点。"""
import numpy as np
from numba import njit


@njit(cache=True)
def candidates(before,after,tri,low,high):
    # 二次曲線はベジェ制御点の包囲箱内、三角形は始端と終端の6点の包囲箱内。
    pairs = []
    for f in range(len(tri)):
        a,b,c = tri[f]
        lo = np.empty(3)
        hi = np.empty(3)
        for axis in range(3):
            lo[axis] = min(before[a,axis],before[b,axis],before[c,axis],
                           after[a,axis],after[b,axis],after[c,axis])
            hi[axis] = max(before[a,axis],before[b,axis],before[c,axis],
                           after[a,axis],after[b,axis],after[c,axis])
        for j in range(len(low)):
            for axis in range(3):
                if low[j,axis]>hi[axis] or high[j,axis]<lo[axis]: break
            else:
                pairs.append((j,f))
    return pairs


def roots(coeff):
    scale = np.max(np.abs(coeff))
    if scale==0: return []
    degree = np.flatnonzero(np.abs(coeff)>scale*1.e-14)[-1]
    if not degree: return []
    r = np.roots(coeff[degree::-1]/scale)
    # 0 は前の区間で判定済み。ここを含めると飛び出した直後に元の肌へ戻る。
    hit = r.real[(abs(r.imag)<2.e-7)&(r.real>1.e-8)&(r.real<=1+1.e-9)]
    return np.minimum(hit,1.)


def in_plane(a,b,c,p,v,g):
    # 全区間で同一平面にある場合は、三辺との共線時刻を検査する。
    # 各頂点は [初期位置、移動量]。平面が回転しても直交3方向のうち最大の式を使える。
    times = []
    for start,end in ((a,b),(b,c),(c,a)):
        e,u = end-start
        q,w = p-start[0],v-start[1]
        coeff = np.array([np.cross(e,q),np.cross(e,w)+np.cross(u,q),
                          np.cross(e,g)+np.cross(u,w),np.cross(u,g)])
        times.extend(roots(coeff[:,np.argmax(np.max(abs(coeff),axis=0))]))
    return times


def first_hit(before,after,tri,start,end,elapsed,dt):
    """各飛沫に対して、飛翔区間に対する交差時刻の比と面番号を返す。"""
    time = np.full(len(start),np.inf)
    face = np.full(len(start),-1,int)
    if not len(start): return time,face
    # P(t) = start + (end-start-g)t + g t²、0 < t <= 1。
    # 寿命が刻み途中で終わる滴の相手も、寿命までしか動かさない。
    duration = np.asarray(elapsed,float).reshape(-1)
    g = np.zeros_like(start,dtype=float)
    g[:,2] = -4.905*duration**2
    v = end-start-g
    control = start+.5*v
    low = np.minimum(np.minimum(start,end),control)-1.e-10
    high = np.maximum(np.maximum(start,end),control)+1.e-10
    pairs = candidates(before,after,tri,low,high)
    if not pairs: return time,face
    j,f = np.asarray(pairs).T
    A = before[tri[f]].astype(float)
    B = (after[tri[f]]-A)*(duration[j]/dt)[:,None,None]
    x,y = A[:,1]-A[:,0],A[:,2]-A[:,0]
    u,w = B[:,1]-B[:,0],B[:,2]-B[:,0]
    n0,n1,n2 = np.cross(x,y),np.cross(x,w)+np.cross(u,y),np.cross(u,w)
    q,r,s = start[j]-A[:,0],v[j]-B[:,0],g[j]
    def dot(a,b): return (a*b).sum(1)
    # (P-A)・((B-A)×(C-A)) = 0。二次弾道のため最高四次。
    poly = np.stack([dot(q,n0),dot(q,n1)+dot(r,n0),
                     dot(q,n2)+dot(r,n1)+dot(s,n0),dot(r,n2)+dot(s,n1),dot(s,n2)],1)
    # Bernstein 基底で同符号なら実根なし。端点や重根の候補は残す。
    bern = poly@np.array([[1,1,1,1,1],[0,.25,.5,.75,1],[0,0,1/6,.5,1],
                          [0,0,0,.25,1],[0,0,0,0,1]])
    guard = 1.e-12*np.max(abs(poly),axis=1)
    for k in np.flatnonzero((bern.min(1)<=guard)&(bern.max(1)>=-guard)):
        i = j[k]
        if not poly[k].any():
            a,b,c = np.stack((A[k],B[k]),1)
            times = in_plane(a,b,c,start[i],v[i],g[i])
        else:
            times = roots(poly[k])
        for t in sorted(times):
            if t>=time[i]: break
            normal = n0[k]+t*(n1[k]+t*n2[k])
            den = normal@normal
            if den<1.e-28: continue
            delta = q[k]+t*(r[k]+t*s[k])
            if abs(delta@normal)>1.e-9*np.sqrt(den): continue
            h = np.cross(delta,y[k]+t*w[k])@normal/den
            l = np.cross(x[k]+t*u[k],delta)@normal/den
            if min(h,l,1-h-l)>=-1.e-8:
                time[i],face[i] = t,f[k]
    return time,face
