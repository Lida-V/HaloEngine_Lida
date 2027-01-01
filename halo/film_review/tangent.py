"""接触する面の交線長の変化から、つぶれや伸びを逃がす方向を探す。"""
import numpy as np
from ..production import relief,window_fit
from ..reconsider.surface import offsets,fine_options


def contacts(poses,k,i,ids,mask,basis):
    scene = poses.scene(i)
    v = scene[k]
    t = poses.mesh.parts[k].T
    points = v[t[mask]].reshape(-1,3)
    near = relief.Neighborhood(scene,poses.mesh.parts,k,points)
    lo,hi = points.min(0)-.00001,points.max(0)+.00001
    box = v[t]
    keep = ((box.max(1)>=lo)&(box.min(1)<=hi)).all(1)
    tri = np.vstack([t[keep],near.other])
    active = np.r_[mask[keep],np.zeros(len(near.other),bool)]
    used,idx = np.unique(tri.ravel(),return_inverse=True)
    q = np.vstack([v,near.xyz])[used]
    picker = np.searchsorted(used,ids)
    faces = relief.Faces(idx.reshape(-1,3),active,[[False,True],[True,True]],threads=1)
    pairs = relief.table(faces,q)
    if not pairs:
        return np.zeros((0,9))
    def lengths(delta):
        x = q.copy()
        x[picker] += delta
        table = relief.table(faces,x)
        return np.array([table.get(key,0.) for key in pairs])
    # 半コマでも、整数コマで選んだ方向を各頂点の骨に合わせて測る。
    step = 2.e-7
    cols = []
    for axis in range(9):
        delta = basis[:,:,axis]*step
        cols.append((lengths(delta)-lengths(-delta))/(2*step))
    return np.stack(cols,axis=1)


def propose(q,ref,limits):
    _,area,edge = relief.measure(q[None],ref)
    normal = np.cross(q[1]-q[0],q[2]-q[0])
    if area[0]<.1 and np.linalg.norm(normal)>1.e-17:
        normal /= np.linalg.norm(normal)
        grad = np.cross(np.roll(q,-1,axis=0)-np.roll(q,1,axis=0),normal)
        deficit = (.10032-area[0])*ref[0][0]
    elif edge[0]>2.5:
        side = q-np.roll(q,1,axis=0)
        lengths = np.linalg.norm(side,axis=1)
        i = np.nanargmax(lengths/ref[1][0])
        grad = np.zeros((3,3))
        grad[i-1] = side[i]/lengths[i]
        grad[i] = -grad[i-1]
        deficit = lengths[i]-2.498*ref[1][0,i]
    else:
        return np.empty((0,3,3))
    # 3点のうち一部を固定し、交線が伸びる方向成分を順に取り除く。
    rng = np.random.default_rng(63)
    batches = []
    for pattern in (1,2,4,3,5,6,7):
        free = np.repeat([(pattern>>j)&1 for j in range(3)],3)
        target = grad.ravel()*free
        if np.linalg.norm(target)<1.e-15:
            continue
        rows = limits*free
        norm = np.linalg.norm(rows,axis=1)
        rows = rows[norm>1.e-6]/norm[norm>1.e-6,None]
        vectors = rng.normal(size=(64,9))*free
        vectors[0] = 0.
        vectors += target/np.linalg.norm(target)
        if len(rows):
            for _ in range(48):
                dots = vectors@rows.T
                worst = dots.argmax(axis=1)
                step = dots.max(axis=1)
                if step.max()<=0.:
                    break
                vectors -= 1.2*np.maximum(0.,step[:,None])*rows[worst]
        gain = vectors@target
        ok = gain>1.e-12
        batches.append((vectors[ok]*(deficit/gain[ok,None])).reshape(-1,3,3))
    batch = np.concatenate(batches)
    return np.concatenate([batch,1.08*batch])


def search(poses,k,f,start,stop):
    def patch(v,t,face,inv,around,ref):
        q = v[t[face]]
        r = ref[0][[face]],ref[1][[face]]
        _,area,edge = relief.measure(q[None],r)
        if not (.09<=area[0]<.1 or 2.5<edge[0]<=2.6):
            return
        mark = inv[:,None]==inv[t[face]]
        ids = np.flatnonzero(mark.any(1))
        mask = mark.any(1)[t].any(1)
        groups = mark[ids].argmax(1)
        # 世界座標から元の加算キーへ逆変換する。
        mesh = poses.mesh
        joints,skin = mesh.skin[k]
        A = (mesh.matrices[f][joints[ids],:,:3]*skin[ids,:,None,None]).sum(axis=1)
        if np.linalg.cond(A).max()>1.e4:
            yield from fine_options(v,t,face,inv,around,ref)
            return
        basis = np.eye(9).reshape(3,3,9)[groups]
        local = np.linalg.solve(A,basis[:,[0,2,1]]*np.array([1.,1.,-1.])[None,:,None])
        limits = []
        for i in range(max(2*start,2*f-1),min(2*stop,2*f+1)+1):
            actual = basis if i==2*f else np.stack(
                [offsets(poses,k,ids,h,i,f) for h in local.transpose(2,0,1)],axis=2)
            limits.append(contacts(poses,k,i,ids,mask,actual))
        batch = propose(q,r,np.vstack(limits))
        yield from window_fit.rank_options(v,t,face,inv,around,ref,batch)
        # 交線の微分で予測できない接触や、頂点の動きを制限する場合も従来案を試す。
        yield from fine_options(v,t,face,inv,around,ref)
    return patch
