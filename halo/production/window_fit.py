"""同じ面積を復元できる複数方向の移動を探索。周辺の面の制限を先に調べる。"""
import numpy as np
from . import relief


def directions(q,ref):
    # 面に固有な座標系で方向を生成し、目標面の外積を保ちながら
    # 3点の移動の分け方を変える。反対側に動けない点を固定する候補も含める。
    n,a,e = relief.dimensions(q[None])
    rng = np.random.default_rng(143)
    if a[0]<.1*ref[0] and a[0]>1e-18:
        w = rng.uniform(-1.,1.,(3600,3))
        w[np.arange(1800),np.arange(1800)%3] = 0.
        w[1800:2400] = np.eye(3)[np.arange(600)%3]
        axis = (w[:,1]-w[:,0])[:,None]*(q[2]-q[0])-(w[:,2]-w[:,0])[:,None]*(q[1]-q[0])
        length = np.linalg.norm(axis,axis=1)[:,None]
        u = axis/np.maximum(length,1e-20)
        k = n/a[0]
        theta = rng.uniform(-1.53,1.53,(len(w),1))
        normal = k*np.cos(theta)+np.cross(u,k)*np.sin(theta)
        goal = normal*(ref[0]*rng.uniform(.1007,.119,(len(w),1)))
        d = np.cross(u,goal-n)/np.maximum(length,1e-20)
        offset = w[:,:,None]*d[:,None,:]
        tangent = rng.normal(0.,.45,(len(w),3,1))*np.linalg.norm(d,axis=1)[:,None,None]
        # 各点独立のずれを含めるため、実際の面積・反転は後段で全て再検査する。
        candidates = offset+tangent*u[:,None,:]*(w!=0)[:,:,None]
        # まず単独の点と3点の同時補正を試す。2点で挟む案は次の候補にする。
        yield candidates[1800:],candidates[:1800]
    for i in np.flatnonzero(e[0]>ref[1]*2.5):
        axis = (q[i]-q[i-1])/e[0,i]
        unit = rng.normal(size=(3200,3))
        unit -= (unit@axis)[:,None]*axis
        unit /= np.maximum(1e-20,np.linalg.norm(unit,axis=1)[:,None])
        angle = rng.uniform(0.,.35,(len(unit),1))
        shift = (axis*np.cos(angle)+unit*np.sin(angle))*ref[1][i]*2.49-(q[i]-q[i-1])
        weights = rng.uniform(0.,1.,(len(unit),1))
        d = np.zeros((len(unit),3,3))
        d[:,i] = weights*shift
        d[:,i-1] = (weights-1.)*shift
        extra = unit*rng.uniform(-.6,.6,(len(unit),1))*np.linalg.norm(shift,axis=1)[:,None]
        d[:,i] += extra
        d[:,i-1] += extra
        yield d,None


def options(v,t,face,inv,around,ref):
    ids = t[face]
    q = v[ids]
    steps = list(directions(q,(ref[0][face],ref[1][face])))
    if not steps:
        return []
    # 一度に複数の制約を満たす必要があるため、代替案も同じ周辺検査を通す。
    main,alternatives = zip(*steps)
    primary = rank_options(v,t,face,inv,around,ref,np.vstack(main))
    if primary:
        return primary
    for paired in alternatives:
        if paired is not None:
            return rank_options(v,t,face,inv,around,ref,paired)
    return []


def rank_options(v,t,face,inv,around,ref,d):
    ids = t[face]
    size = np.linalg.norm(d,axis=2)
    # 1コマだけの補正でも隣の半コマで急変しない範囲を優先。
    d = d[size.max(1)<.000795]
    if not len(d):
        return []
    tri = inv[t[around]]
    mark = tri[:,:,None]==inv[ids]
    mask = mark.any((1,2))
    faces = around[mask]
    index = np.where(mark[mask].any(2),mark[mask].argmax(2),3)
    old = v[t[faces]]
    r = ref[0][faces],ref[1][faces]
    n,a,b = relief.measure(old,r)
    marked = np.flatnonzero(faces==face)[0]
    rank = []
    for start in range(0,len(d),400):
        batch = d[start:start+400]
        shift = np.pad(batch,((0,0),(0,1),(0,0)))[:,index]
        normal,length,edges = relief.dimensions((old+shift).reshape(-1,3,3))
        normal = normal.reshape(len(batch),-1,3)
        c = np.nan_to_num(length.reshape(len(batch),-1)/r[0],nan=1.)
        e = np.nan_to_num(edges.reshape(len(batch),-1,3)/r[1],nan=1.).max(2)
        ok = ((normal*n).sum(-1)>0).all(1)
        ok &= (c>=np.minimum(a,.1)-1e-7).all(1)
        ok &= (e<=np.maximum(b,2.5)+1e-7).all(1)
        ok &= (c[:,marked]>.1001)&(e[:,marked]<2.5)
        benefit = relief.count(a,b)-(c<.1).sum(1)-(e>2.5).sum(1)
        cost = np.linalg.norm(batch,axis=2).max(1)
        rank.extend((-benefit[j],cost[j],start+j) for j in np.flatnonzero(ok&(benefit>0)))
    selected = []
    seen = set()
    for _,length,i in sorted(rank):
        group = tuple(np.rint(d[i].ravel()/max(length,1e-10)*2))
        if group in seen:
            continue
        seen.add(group)
        selected.append(dict(enumerate(d[i])))
        if len(selected)>=90:
            break
    return selected
