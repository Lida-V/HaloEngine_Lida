"""面の頂点を連動させ、同じ高さを保つ候補を周辺の制約で絞る。"""
import numpy as np
from . import relief


def splits(q,area,edges):
    if 0<area<.1:
        # 3点を同じ方向の異なる距離だけ動かすと、外積の二次項は消える。
        # 面の法線に垂直な方向への移動と面外への移動を組み合わせる。
        e,f = q[1]-q[0],q[2]-q[0]
        normal = np.cross(e,f)
        target = np.linalg.norm(normal)*.1006/area
        for i in range(3):
            for scale in (.33,.67,1.):
                w = np.full(3,-scale)
                w[i] = 1.
                edge = (w[1]-w[0])*f-(w[2]-w[0])*e
                u = edge/np.linalg.norm(edge)
                n = normal/np.linalg.norm(normal)
                a = np.deg2rad(np.arange(-78,79,9))[:,None]
                goal = target*(np.cos(a)*n+np.sin(a)*np.cross(u,n))
                move = np.cross(edge,goal-normal)/(edge@edge)
                yield move[:,None,:]*w[None,:,None]
    for i in range(3):
        a,b = (i+1)%3,(i+2)%3
        if 0<area<.1:
            axis = q[b]-q[a]
            axis /= max(np.linalg.norm(axis),1e-20)
            h = q[i]-q[a]
            h -= axis*(axis@h)
            j,k = a,b
            t = np.deg2rad(np.arange(-80,81,10))[:,None]
            shift = (h*np.cos(t)+np.cross(axis,h)*np.sin(t))*(.101/area)-h
        elif np.linalg.norm(q[i]-q[b])>2.5*edges[i]:
            j,k = b,a
            side = q[i]-q[b]
            axis = side/np.linalg.norm(side)
            normal = np.cross(side,q[a]-q[b])
            normal /= max(np.linalg.norm(normal),1e-20)
            t = np.deg2rad(np.arange(0,360,30))[:,None]
            turn = normal*np.cos(t)+np.cross(axis,normal)*np.sin(t)
            shift = np.vstack([(axis*np.cos(u)+turn*np.sin(u))*(2.49*edges[i])-side for u in (.02,.1,.22)])
        else:
            continue
        d = np.zeros((len(shift),3,3))
        d[:,i] = shift
        for f in (.2,.4,.6,.8,1.):
            d[:,j] = -f*shift
            d[:,i] = (1-f)*shift
            d[:,k] = d[:,j] if area<.1 else 0.
            yield d.copy()
            if area<.1:
                for l in (j,k):
                    tmp = d.copy()
                    tmp[:,l] = 0.
                    yield tmp
            else:
                d[:,k] = -.5*f*shift
                yield d.copy()


def options(v,t,face,inv,around,ref):
    ids = t[face]
    q = v[ids]
    area = np.linalg.norm(np.cross(q[1]-q[0],q[2]-q[0]))/ref[0][face]
    steps = list(splits(q,area,ref[1][face]))
    if not steps:
        return []
    d = np.vstack(steps)
    size = np.linalg.norm(d,axis=2)
    use = (size.max(1)<relief.LIMIT)&((size>1e-7).sum(1)>1)
    d = d[use]
    if not len(d):
        return []
    mark = inv[t[around]][:,:,None]==inv[ids]
    mask = mark.any((1,2))
    faces = around[mask]
    index = np.where(mark[mask].any(2),mark[mask].argmax(2),3)
    old = v[t[faces]]
    r = ref[0][faces],ref[1][faces]
    n,a,b = relief.measure(old,r)
    shift = np.pad(d,((0,0),(0,1),(0,0)))[:,index]
    normal,length,edges = relief.dimensions((old+shift).reshape(-1,3,3))
    normal = normal.reshape(len(d),-1,3)
    c = np.nan_to_num(length.reshape(len(d),-1)/r[0],nan=1.)
    e = np.nan_to_num(edges.reshape(len(d),-1,3)/r[1],nan=1.).max(2)
    ok = ((normal*n).sum(-1)>0).all(1)
    ok &= (c>=np.minimum(a,.1)-1e-7).all(1)
    ok &= (e<=np.maximum(b,2.5)+1e-7).all(1)
    benefit = relief.count(a,b)-(c<.1).sum(1)-(e>2.5).sum(1)
    found = np.flatnonzero(ok&(benefit>0))
    cost = (d*d).sum((1,2))+np.linalg.norm(d,axis=2).max(1)**2*4
    return [dict(enumerate(d[j])) for j in found[np.lexsort((cost[found],-benefit[found]))][:96]]


def retry(v,t,face,inv,around,ref):
    from . import arc_fit
    choices = options(v,t,face,inv,around,ref)+arc_fit.options(v,t,face,inv,around,ref)
    # 前後との急変で差し戻されにくい移動幅を先に試し、近い案が通らない時は別方向も探す。
    def rank(option):
        length = max(np.linalg.norm(x) for x in option.values())
        return (length>.00079,length)
    return sorted(choices,key=rank)
