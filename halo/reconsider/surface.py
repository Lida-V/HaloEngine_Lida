"""棄却履歴のある面では、別の頂点配置を選ぶ前にコマの途中も確認する。"""
from collections import defaultdict,Counter
import numpy as np
from ..core.coords import glb_to_world
from ..production import relief,sweep,swept_faces,window_fit
from ..production.execute import save


def alternatives(v,t,face,inv,around,ref):
    # 3点の一括移動が別の面に触れた場合にも、1点固定の案を残す。
    q = v[t[face]]
    for a,b in window_fit.directions(q,(ref[0][face],ref[1][face])):
        for steps in (b,a):
            if steps is not None:
                yield from window_fit.rank_options(v,t,face,inv,around,ref,steps)


def fine_options(v,t,face,inv,around,ref):
    """閾値に近いつぶれでは高さを最小限だけ戻す。微小な接線方向も試す。"""
    q = v[t[face]]
    _,ratio,edge = relief.measure(q[None],(ref[0][[face]],ref[1][[face]]))
    if 2.5<edge[0]<=2.6:
        # 長い辺を戻すとき、両端を同じ方向にもずらし、隣の面の交線を避ける。
        rng = np.random.default_rng(42)
        for i,delta in enumerate(q-np.roll(q,1,axis=0)):
            length = np.linalg.norm(delta)
            limit = ref[1][face,i]
            if not length>2.5*limit:
                continue
            move = delta*(2.499*limit/length-1.)
            spread = np.linalg.norm(move)
            for width in (.25,.85):
                step = rng.normal(0,width*spread,(800,1,3))
                batch = np.repeat(step,3,axis=1)
                batch[::2,i-2] = 0.
                batch[:,i] += .5*move
                batch[:,i-1] -= .5*move
                yield from window_fit.rank_options(v,t,face,inv,around,ref,batch)
    if not .09<=ratio[0]<.1:
        return
    batch = []
    for i in range(3):
        side = q[i-2]-q[i-1]
        axis = side/max(1e-18,np.linalg.norm(side))
        h = q[i]-q[i-1]
        height = h-axis*(h@axis)
        delta = height*(.1002/ratio[0]-1.)
        across = np.cross(axis,delta)
        for a in (0.,-.35,.35,-1.,1.):
            for b in (0.,-.5,.5,-1.,1.):
                offset = delta+a*across+b*axis*np.linalg.norm(delta)
                for share in (1.,.5,0.):
                    move = np.tile((share-1.)*offset,(3,1))
                    move[i] += offset
                    batch.append(move)
    batch = np.array(batch)
    yield from window_fit.rank_options(v,t,face,inv,around,ref,batch)
    # 共通の並進は復元する面積を変えない。
    rng = np.random.default_rng(125)
    for radius in (.6,1.8):
        size = np.linalg.norm(batch,axis=2).max(axis=1)
        common = rng.normal(size=(len(batch),1,3))*size[:,None,None]*radius
        yield from window_fit.rank_options(v,t,face,inv,around,ref,batch+common)


def offsets(poses,k,ids,local,i,f):
    m,j = poses.at(i)
    bone,w = m.skin[k]
    mat = np.einsum("ij,ijab->iab",w[ids],m.matrices[j,bone[ids],:,:3])
    return glb_to_world(np.einsum("ijk,ik->ij",mat,local))*(1-abs(i*.5-f))


class Segment:
    """同じ頂点組の別案に、周囲の三角形の抽出を使い回す。"""
    def __init__(self,x,y,t,ids):
        moved = np.flatnonzero(np.isin(t,ids).any(1))
        active = t[moved].ravel()
        shift = (y[active]-x[active]).mean(0)
        z = y-shift
        pad = 2*relief.LIMIT+.00001
        lo = np.minimum(x[active],z[active]).min(0)-pad
        hi = np.maximum(x[active],z[active]).max(0)+pad
        keep = np.ones(len(t),bool)
        for axis in range(3):
            low,high = np.minimum(x[:,axis],z[:,axis]),np.maximum(x[:,axis],z[:,axis])
            keep &= ~((low>hi[axis])[t].all(1)|(high<lo[axis])[t].all(1))
        used,tri = np.unique(t[keep].ravel(),return_inverse=True)
        self.idx = np.searchsorted(used,ids)
        self.x,self.y = x[used],y[used]
        self.t = tri.reshape(-1,3)
        self.moved = np.searchsorted(np.flatnonzero(keep),moved)

    def accepts(self,dx,dy):
        u,v = self.x.copy(),self.y.copy()
        u[self.idx] += dx
        v[self.idx] += dy
        return not swept_faces.segment(self.x,self.y,u,v,self.t,self.moved)["worse"]


def guard(poses,tri,k,f,start,stop,stats):
    tests = {}
    times = list(range(max(2*start,2*f-2),min(2*stop,2*f+2)+1))
    neighbors = [(i,poses.scene(i)) for i in times if i%2]
    discrete = sweep.guard(poses,k,neighbors)
    def check(ids,local,mask):
        if not discrete(ids,local,mask):
            return False
        delta = {i:offsets(poses,k,ids,local,i,f) for i in times}
        key = tuple(ids)
        for i in times[:-1]:
            if (key,i) not in tests:
                tests[key,i] = Segment(poses.xyz(i),poses.xyz(i+1),tri,ids+poses.slices[k].start)
            if not tests[key,i].accepts(delta[i],delta[i+1]):
                stats["blocked"] += 1
                return False
        stats["passed_linear"] += 1
        return True
    return check


def retry(poses,src,out,record,targets,curves,*,patch=alternatives,patch_for=None):
    mesh = poses.mesh
    tri = np.vstack([p.T+poses.slices[k].start for k,p in mesh.parts.items()])
    history,refs,rows = [],{},[]
    changes = defaultdict(dict)
    for f,k in sorted(set(targets)):
        p = mesh.parts[k]
        if not p.keys or f in record["plan"].get("protect",[]):
            continue
        start,n = next((a,n) for a,n in record["cuts"] if a<=f<a+n)
        if k not in refs:
            refs[k] = relief.rest(p.V[p.T])
        stats = Counter()
        early = guard(poses,tri,k,f,start,start+n-1,stats)
        compare = close = None
        def check(ids,local,mask):
            nonlocal compare,close
            if not early(ids,local,mask):
                return False
            if compare is None:
                compare,close = curves.check(k,f)
            trial = np.zeros_like(p.V)
            trial[ids] = local
            if any(max(row[:2])>0 or sum(row)>0 for row in compare(trial)):
                stats["curve_rejected"] += 1
                return False
            return True
        try:
            trial_patch = patch_for(poses,k,f,start,start+n-1) if patch_for else patch
            value = relief.repair(mesh,poses.scene(2*f),k,f,refs[k],patch=trial_patch,guard=check)
        finally:
            if close:
                close()
        if value:
            row,key = value
            rows.append(row)
            if row["changed"]:
                changes[k][f] = key
        history.append(dict(frame=f,part=k,**stats))
        print(k,f,stats,sum(x["before"]-x["after"] for x in rows),flush=True)
    relief.steady(mesh,changes,record["cuts"])
    save(out/"retry.json",history)
    save(out/"proposals.json",rows)
    relief.export(src,out/"proposal.glb",mesh,changes)
    return changes
