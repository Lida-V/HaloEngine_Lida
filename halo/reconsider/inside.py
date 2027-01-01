"""保存済みの途中交差から、同じ部品の2面を分ける小さな加算キーを探索する。"""
import numpy as np
from ..production import relief


def nudge(poses,tri,curves,k,witness,protect,samples=120):
    from .surface import guard
    from collections import Counter
    from copy import copy
    f = int(witness[2])
    m = poses.mesh
    part = m.parts[k]
    fine = copy(curves)
    fine.n = 32
    vertices = np.unique(part.T[witness[:2]])
    for frame in sorted((f,f+1),key=lambda i:abs(i-witness[2])):
        if frame in protect:
            continue
        scene = poses.scene(2*frame)
        v = scene[k]
        check,close = curves.check(k,frame)
        deep,finish = fine.check(k,frame)
        baseline = np.asarray(deep(np.zeros_like(part.V)))
        test = guard(poses,tri,k,frame,0,m.frames-1,Counter())
        near = relief.Neighborhood(scene,m.parts,k,v[vertices])
        rng = np.random.default_rng(219)
        try:
            for j in vertices:
                ids = np.flatnonzero((part.V==part.V[j]).all(1))
                mask = np.isin(part.T,ids).any(1)
                faces = part.T[mask]
                ref = relief.rest(part.V[faces])
                q = v[faces]
                normal,a,b = relief.measure(q,ref)
                match = near.prepare(v,part.T,mask,ids)
                angle = rng.normal(size=(samples,3))
                moves = angle/np.linalg.norm(angle,axis=1)[:,None]*np.geomspace(.000005,.00072,samples)[:,None]
                for d in moves:
                    got = relief.displacement(m,k,frame,ids,np.tile(d,(len(ids),1)))
                    if got is None:
                        continue
                    local,real = got
                    u = q.copy()
                    for idx,shift in zip(ids,real):
                        u[faces==idx] += shift
                    n,c,e = relief.measure(u,ref)
                    if relief.worsening(a,b,c,e) or ((normal*n).sum(1)<=0).any() or not match(real):
                        continue
                    value = np.zeros_like(part.V)
                    value[ids] = local
                    delta = np.asarray(check(value))
                    if not better(delta):
                        continue
                    high = np.asarray(deep(value))-baseline
                    if better(high) and test(ids,local,mask):
                        return frame,value,delta.tolist(),high.tolist()
        finally:
            close()
            finish()


def better(delta):
    return bool((delta[:,:2]<=0).all() and delta[:,1].sum()<0 and
                (delta.sum(1)<=0).all() and delta.sum()<0)
