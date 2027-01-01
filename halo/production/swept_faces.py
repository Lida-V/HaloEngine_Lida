"""変更した面と全身の間で、半コマごとに三角形同士の交差時間帯を比較する。"""
from copy import copy
import numpy as np
from ..geo import events
from ..core.replay import Replay
from . import contact,relief
from .execute import save


def paths(v,w,t,pairs):
    q = t[pairs].reshape(-1,6)
    x,y = v[q],w[q]
    use = np.flatnonzero(~events.separated(x,y))
    duration = np.zeros(len(q))
    transient = np.zeros(len(q),bool)
    uncertain = np.zeros(len(q),bool)
    if not len(use):
        return duration,transient,uncertain
    owners,a,b,k = events.windows(x[use],y[use])
    ids = use[owners]
    np.add.at(duration,ids[k==1],(b-a)[k==1])
    transient[ids[(k==1)&(a>0)&(b<1)]] = True
    uncertain[ids[k<0]] = True
    return duration,transient,uncertain


def candidates(x,y,u,v,tri,moved):
    # 両版の頂点の移動範囲を使う。共通の平行移動を引いて候補の膨張を抑える。
    ids = tri[moved]
    shift = (y[ids]-x[ids]).mean((0,1))
    lo = np.minimum(np.minimum(x,u),np.minimum(y,v)-shift)
    hi = np.maximum(np.maximum(x,u),np.maximum(y,v)-shift)
    low,high = lo[ids].min(1)-events.SPACE,hi[ids].max(1)+events.SPACE
    a,b = low.min(0),high.max(0)
    select = np.ones(len(tri),bool)
    for j in range(3):
        select &= ~((lo[:,j]>b[j])[tri].all(1)|(hi[:,j]<a[j])[tri].all(1))
    near = np.flatnonzero(select)
    faces = tri[near]
    i,j = events._pairs(low,high,lo[faces].min(1)-events.SPACE,hi[faces].max(1)+events.SPACE,False)
    i,j = moved[i],near[j]
    # 共有頂点のある組は本体の非共面交差と同じく対象外。
    keep = ~(tri[i,:,None]==tri[j,None,:]).any((1,2))
    return np.unique(np.sort(np.column_stack((i[keep],j[keep])),axis=1),axis=0)


def segment(x,y,u,v,tri,moved):
    pairs = candidates(x,y,u,v,tri,moved)
    transient,new,longer,unknown,blocked = 0,0,0,0,set()
    examples = []
    for start in range(0,len(pairs),1024):
        ij = pairs[start:start+1024]
        a,_,c = paths(x,y,tri,ij)
        b,t,d = paths(u,v,tri,ij)
        added = (b>0)&(a==0)
        extended = (a>0)&(b>a+events.TIME)
        bad = added|extended|(d&~c)
        transient += int(t.sum())
        new += int(added.sum())
        longer += int(extended.sum())
        unknown += int(d.sum())
        points = np.unique(tri[ij[bad]])
        used = (x[points]!=u[points]).any(1)|(y[points]!=v[points]).any(1)
        blocked.update(points[used].tolist())
        for z in np.flatnonzero(t|bad)[:max(0,4-len(examples))]:
            examples.append(dict(pair=ij[z].tolist(),before=float(a[z]),after=float(b[z]),transient=bool(t[z])))
    return dict(tested=len(pairs),transient=transient,new=new,extended=longer,uncertain=unknown,
                worse=len(blocked),blocked=sorted(blocked),examples=examples)


def subset(mesh,name,ids):
    part = copy(mesh.parts[name])
    part.V = part.V[ids]
    part.keys = {k:d[ids] for k,d in part.keys.items()}
    obj = copy(mesh)
    obj.parts = {name:part}
    obj.skin = {name:tuple(x[ids] for x in mesh.skin[name])}
    return obj


def verify(poses,path,record,progress=None):
    m = poses.mesh
    after = Replay(path)
    mid = contact.midpoints(path,after) if m.frames>1 else None
    tri = np.vstack([p.T+poses.slices[k].start for k,p in m.parts.items()])
    select = []
    for k,p in m.parts.items():
        extra = list(after.parts[k].keys.values())[len(p.keys):]
        if extra:
            ids = np.flatnonzero(np.logical_or.reduce([np.any(x!=0,1) for x in extra]))
            select.append((ids+poses.slices[k].start,subset(after,k,ids),subset(mid,k,ids) if mid else None))
    starts = {f*2 for f,n in record["cuts"]}
    result = []
    for i in range(2*m.frames-1):
        if i%2 and i+1 in starts:
            continue
        x = np.asarray(poses.xyz(i))
        u = x.copy()
        for ids,full,half in select:
            u[ids] = next(iter((half if i%2 else full).vertices(i//2).values()))
        active = (x!=u).any(1)
        blocked = []
        a,b,c = relief.affected_pairs(x,u,tri,blocked) if active.any() else (0,0,0)
        row = dict(frame=i*.5,before=a,after=b,worse=c,blocked=blocked)
        if i not in starts:
            mask = last_active|active
            if mask.any():
                moved = np.flatnonzero(mask[tri].any(1))
                check = segment(last,x,prior,u,tri,moved)
                # 半区間で失敗した場合、加算キーのある前後2コマを特定する。
                result.append(dict(frame=(i-.5)*.5,**check))
            else:
                result.append(dict(frame=(i-.5)*.5,worse=0,tested=0,transient=0,uncertain=0,new=0,extended=0))
        result.append(row)
        if progress:
            progress(i,result)
        last,last_active,prior = x,active,u
    return result


def approve(poses,src,out,record):
    proposal = out/"proposal.glb"
    mesh = poses.mesh
    candidate = Replay(proposal)
    changes = {}
    for k,p in mesh.parts.items():
        values = {}
        for n,key in enumerate(list(candidate.parts[k].keys)[len(p.keys):],len(p.keys)):
            f, = np.flatnonzero(candidate.weights[k][:,n])
            values[int(f)] = candidate.parts[k].keys[key].copy()
        if values:
            changes[k] = values
    del candidate
    history = []
    final = out/"surface.glb"
    while True:
        relief.export(src,final,mesh,changes)
        results = verify(poses,final,record,lambda i,rows:print(i,rows[-1]["worse"],flush=True))
        save(out/f"intervals-{len(history)}.json",results)
        bad = [x for x in results if x["worse"]]
        if not bad:
            break
        removed = relief.prune(mesh,changes,bad,record["cuts"])
        history.append(dict(removed=removed,failures=len(bad)))
        print(history[-1],flush=True)
    save(out/"intervals.json",results)
    save(out/"rollbacks.json",history)
    save(out/"verified.json",relief.verify(src,final,record))
    save(out/"regions.json",relief.regional(mesh,Replay(final)))
    return final
