"""AP08。再生した三角形の異常を局所的に解き、元の造形・骨・表情を保つ加算キーを作る。"""
from collections import defaultdict
from pathlib import Path

import numpy as np

from ..core.glb import Glb,Writer
from ..core.replay import Replay
from ..move.audit import MIN_AREA2,MIN_EDGE,spikes
from ..motion_studio.pierce_fast import Faces

LIMIT = .002


def dimensions(q):
    edges = q-np.roll(q,1,axis=1)
    normals = np.cross(edges[:,1],edges[:,2])
    return normals,np.linalg.norm(normals,axis=1),np.linalg.norm(edges,axis=2)


def ratios(q,ref):
    normal,area,length = dimensions(q)
    return normal,area/ref[0],np.nan_to_num(length/ref[1],nan=1.).max(axis=1)


def rest(q):
    _,area,edges = dimensions(q)
    return np.where(area>=MIN_AREA2,area,np.nan),np.where(edges>=MIN_EDGE,edges,np.nan)


def options(q,area,edge):
    """面積を対辺の高さで、長辺を両端への分配で直す。小さい変位から試す。"""
    if area<.1 and area>1e-8:
        for i in range(3):
            side = q[i-2]-q[i-1]
            h = q[i]-q[i-1]
            h -= side*((side@h)/max(1e-20,side@side))
            d = h*(.104/area-1.)
            yield {i:d}
            yield {i:d*(2/3),i-1:-d/3,i-2:-d/3}
            yield {i-1:-d,i-2:-d}
            # 面の法線方向にも逃がす。高さの向きは反転させない。
            normal = np.cross(side,h)
            normal /= max(1e-20,np.linalg.norm(normal))
            for sign in (-1.,1.):
                u = d*.55+sign*normal*np.sqrt(max(0.,(h+d)@(h+d)-(h+.55*d)@(h+.55*d)))
                yield {i:u}
                yield {i:u/2,i-1:-u/2,i-2:-u/2}
    for i in range(3):
        side = q[i]-q[i-1]
        length = np.linalg.norm(side)
        if length>2.5*edge[i]:
            d = side*(1-2.48*edge[i]/length)
            for t in (.5,.25,.75,0.,1.):
                yield {i:-t*d,i-1:(1-t)*d}
            normal = np.cross(side,q[i-2]-q[i])
            normal /= max(1e-20,np.linalg.norm(normal))
            for sign in (-1.,1.):
                for t in (.5,.25,.75):
                    u = sign*normal*np.linalg.norm(d)*.3
                    yield {i:-t*d+u,i-1:(1-t)*d+u}


def measure(q,ref):
    normal,area,length = ratios(q,ref)
    return normal,np.nan_to_num(area,nan=1.),np.nan_to_num(length,nan=1.)


def count(a,b):
    return int((a<.1).sum()+(b>2.5).sum())


def worsening(a,b,c,d):
    return np.any((c<.1)&((a>=.1)|(c<a-1e-6))) or np.any((d>2.5)&((b<=2.5)|(d>b+1e-6)))


def table(faces,v):
    h = faces.run(v)
    return {(int(i),int(j)):float(x) for i,j,x in zip(h["i"],h["j"],h["length"])}


class Neighborhood:
    """検査する部品とその周囲。他部品の三角形も移動可能な範囲全体から拾う。"""
    def __init__(self,scene,parts,name,points):
        lo,hi = points.min(0)-LIMIT-.00001,points.max(0)+LIMIT+.00001
        tri,xyz = [],[]
        start = len(scene[name])
        for k,v in scene.items():
            if k==name or (v.max(0)<lo).any() or (v.min(0)>hi).any():
                continue
            t = parts[k].T
            # 全頂点が箱の外でも横切り得るので、分離できる軸を持つ面だけ除外する。
            use = np.ones(len(t),bool)
            for axis in range(3):
                u = v[:,axis]
                use &= ~(u<lo[axis])[t].all(1)&~(u>hi[axis])[t].all(1)
            if use.any():
                ids,idx = np.unique(t[use].ravel(),return_inverse=True)
                tri.append(idx.reshape(-1,3)+start)
                xyz.append(v[ids])
                start += len(ids)
        self.other = np.vstack(tri) if tri else np.empty((0,3),int)
        self.xyz = np.vstack(xyz) if xyz else np.empty((0,3))

    def prepare(self,v,tri,mask,ids):
        # 動いた面とその他の組。自分どうしも含む。
        points = v[tri[mask]].reshape(-1,3)
        lo,hi = points.min(0)-LIMIT-.00001,points.max(0)+LIMIT+.00001
        near = np.ones(len(tri),bool)
        for axis in range(3):
            u = v[:,axis]
            near &= ~(u<lo[axis])[tri].all(1)&~(u>hi[axis])[tri].all(1)
        other = self.other-len(v)
        if len(other):
            ot = self.xyz[other]
            keep = ((ot.max(1)>=lo)&(ot.min(1)<=hi)).all(1)
            other = other[keep]
        t = np.vstack((tri[near],other+len(v)))
        group = np.r_[mask[near],np.zeros(len(other),bool)]
        used,idx = np.unique(t.ravel(),return_inverse=True)
        q = np.empty((len(used),3))
        split = np.searchsorted(used,len(v))
        q[:split] = v[used[:split]]
        q[split:] = self.xyz[used[split:]-len(v)]
        faces = Faces(idx.reshape(-1,3),group,[[False,True],[True,True]],threads=1)
        before = table(faces,q)
        indices = np.searchsorted(used,ids)
        def test(delta):
            moved = q.copy()
            moved[indices] += delta
            after = table(faces,moved)
            return all(k in before and x<=before[k]+1e-8 for k,x in after.items())
        return test


def displacement(mesh,name,f,ids,world):
    joints,skin = mesh.skin[name]
    matrices = mesh.matrices[f]
    A = (matrices[joints[ids],:,:3]*skin[ids,:,None,None]).sum(axis=1)
    if np.linalg.cond(A).max()>1e4:
        return None
    local = np.linalg.solve(A,(world[:,[0,2,1]]*[1.,1.,-1.])[...,None])[...,0].astype(np.float32)
    if (np.abs(local).max(1)<=1e-7).any():
        return None
    v = mesh.parts[name].V[ids].copy()
    for key,w in zip(mesh.parts[name].keys.values(),mesh.weights[name][f]):
        if w:
            v += key[ids]*w
    real = np.einsum("ijk,ik->ij",A,(v+local)-v)[:,[0,2,1]]*[1.,-1.,1.]
    return local,real


def repair(mesh,scene,name,f,ref,*,extra=None,guard=None,patch=None):
    p = mesh.parts[name]
    t = p.T
    v = scene[name]
    _,area,edge = measure(v[t],ref)
    bad = np.flatnonzero((area<.1)|(edge>2.5))
    if not len(bad):
        return None
    before = count(area,edge)
    touched = np.zeros(len(v),bool)
    result = np.zeros_like(p.V)
    group = defaultdict(list)
    # 分離したUVの継ぎ目も同じだけ動かす。
    _,inv = np.unique(p.V,axis=0,return_inverse=True)
    inv = inv.ravel()
    for j in np.flatnonzero(np.isin(inv,np.unique(inv[t[bad]]))):
        group[inv[j]].append(j)
    # 同じ頂点を別方向へ動かす案では周囲の面と移動前の交線を再利用する。
    target = np.isin(inv,inv[t[bad]])
    around = np.flatnonzero(target[t].any(1))
    near = None
    for face in bad:
        vertices = t[face]
        if touched[vertices].any():
            continue
        tests = {}
        choices = list(options(v[vertices],area[face],ref[1][face])) if patch is None else patch(v,t,face,inv,around,ref)
        if extra is not None:
            choices.extend(extra(v[vertices],area[face],ref[1][face]))
        if patch is None:
            choices.sort(key=lambda x:max(np.linalg.norm(d) for d in x.values()))
        for option in choices:
            moves = {j:d for i,d in option.items() if np.linalg.norm(d)>1e-8 for j in group[inv[vertices[i]]]}
            ids,shift = np.array(list(moves),int),np.array(list(moves.values()))
            if not len(ids) or touched[ids].any() or np.linalg.norm(shift,axis=1).max()>LIMIT:
                continue
            pick = displacement(mesh,name,f,ids,shift)
            if pick is None:
                continue
            local,real = pick
            if np.linalg.norm(real,axis=1).max()>LIMIT:
                continue
            moving = np.zeros(len(v),bool)
            moving[ids] = True
            mask = around[moving[t[around]].any(1)]
            tri = t[mask]
            if touched[tri].any():
                continue
            r = ref[0][mask],ref[1][mask]
            old,a,b = measure(v[tri],r)
            q = v[tri]
            for i,d in zip(ids,real):
                q[tri==i] += d
            new,c,d = measure(q,r)
            if count(c,d)>=count(a,b) or worsening(a,b,c,d) or ((old*new).sum(1)<=0).any():
                continue
            if near is None:
                near = Neighborhood(scene,mesh.parts,name,v[t[around]].reshape(-1,3))
            key = tuple(ids)
            if key not in tests:
                selected = np.zeros(len(t),bool)
                selected[mask] = True
                tests[key] = near.prepare(v,t,selected,ids)
            if not tests[key](real):
                continue
            if guard is not None and not guard(ids,local,mask):
                continue
            v[ids] += real
            result[ids] = local
            touched[ids] = True
            break
    _,c,d = measure(v[t],ref)
    if worsening(area,edge,c,d):
        raise ValueError("補正による新しい変形 "+name)
    return dict(frame=f,part=name,before=before,after=count(c,d),changed=int(touched.sum())),result

def export(source,dest,mesh,changes):
    """既存のチャンネルを保持し、動かした点だけを疎なモーフで渡す。"""
    g = Glb(source)
    if len(g.j["animations"])!=1:
        raise ValueError("単一のクリップが必要です")
    w = Writer()
    w.j = g.j
    w.b.write(g.bin)
    anim = g.j["animations"][0]
    done = set()
    for ch in anim["channels"]:
        if ch["target"]["path"]!="weights":
            continue
        node = g.j["nodes"][ch["target"]["node"]]
        part = g.j["meshes"][node["mesh"]]
        name = part["name"]
        if name not in changes:
            continue
        sampler = anim["samplers"][ch["sampler"]]
        if sampler.get("interpolation","LINEAR") not in ("LINEAR","STEP") or "weights" in node:
            raise ValueError("未対応の変形チャンネル "+name)
        keys = part["extras"]["targetNames"]
        values = [mesh.weights[name]]
        for f,delta in changes[name].items():
            key = f"AP08_relief_{f}"
            version = 1
            while key in keys:
                version += 1
                key = f"AP08_relief_{f}_{version}"
            keys.append(key)
            part["weights"].append(0.)
            acc = w.sparse(delta)
            for primitive in part["primitives"]:
                primitive["targets"].append({"POSITION":acc})
            values.append((np.arange(mesh.frames)==f)[:,None])
        sampler["output"] = w.acc(np.hstack(values).astype(np.float32).ravel(),"SCALAR")
        done.add(name)
    if done!=set(changes):
        raise ValueError("表情チャンネルのない部品があります")
    w.save(dest)


def propose(mesh,record,progress=print):
    if record["frames"]!=mesh.frames:
        raise ValueError("検査記録のコマ数が違います")
    groups = defaultdict(set)
    for event in record["audit"]["after"]:
        if event["kind"] in ("collapse","stretch"):
            groups[event["frame"]].add(event["part"])
    refs = {}
    changes,rows = defaultdict(dict),[]
    for f,names in sorted(groups.items()):
        if f in record["plan"].get("protect",[]):
            continue
        scene = mesh.vertices(f)
        for name in sorted(names):
            p = mesh.parts[name]
            if name not in refs:
                refs[name] = rest(p.V[p.T])
            if not p.keys:
                continue
            got = repair(mesh,scene,name,f,refs[name])
            if got is None:
                continue
            row,key = got
            if row["changed"]:
                changes[name][f] = key
            rows.append(row)
            progress(row)
    return changes,rows



def steady(mesh,changes,cuts):
    """コマ単位で補正が出入りしたときの跳ねを防ぐ。関係する面だけを元に戻す。"""
    for k,frames in list(changes.items()):
        moved = np.flatnonzero(np.logical_or.reduce([np.any(x!=0,1) for x in frames.values()]))
        x = np.zeros((mesh.frames,len(moved),3))
        for f,d in frames.items():
            x[f] = d[moved]
        for start,n in cuts:
            a = x[start:start+n]
            while len(a)>=3:
                rows,cols = np.where(np.linalg.norm(np.diff(a,n=2,axis=0),axis=2)>.0016)
                if not len(rows):
                    break
                for j in range(3):
                    a[rows+j,cols] = 0
        for f,d in list(frames.items()):
            exclude = moved[(x[f]==0).all(1)&np.any(d[moved]!=0,1)]
            if len(exclude):
                # 同じ三角形の両端を同時に動かした場合はまとめて外す。
                tri = mesh.parts[k].T
                active = np.any(d!=0,1)
                mask = np.zeros(len(active),bool)
                mask[exclude] = True
                while True:
                    near = tri[mask[tri].any(1)].ravel()
                    more = near[active[near]&~mask[near]]
                    if not len(more):
                        break
                    mask[more] = True
                d[mask] = 0
            if not np.any(d):
                del frames[f]
        if not frames:
            del changes[k]

def verify(source,dest,record):
    """出力を再読込。変えた面と骨、元のキー、コマ別の移動、面積・辺の比を照合する。"""
    old,new = Replay(source),Replay(dest)
    if (old.parts.keys()!=new.parts.keys() or old.bones!=new.bones or
            not np.array_equal(old.matrices,new.matrices) or not np.array_equal(old.times,new.times)):
        raise ValueError("骨、時間または部品が変わりました")
    names = {e['part'] for e in record['audit']['after'] if e['kind'] in ("stretch","collapse")}
    refs = {}
    for name,p in old.parts.items():
        q = new.parts[name]
        if (not np.array_equal(p.T,q.T) or not np.array_equal(p.V,q.V)
                or any(not np.array_equal(a,b) for a,b in zip(old.skin[name],new.skin[name]))
                or any(k not in q.keys or not np.array_equal(x,q.keys[k]) for k,x in p.keys.items())
                or not np.array_equal(old.weights[name],new.weights[name][:,:len(p.keys)])):
            raise ValueError("入力の造形・動きが変わりました "+name)
        if name in names:
            refs[name] = rest(p.V[p.T])
        elif len(q.keys)!=len(p.keys):
            raise ValueError("対象外部品が変化 "+name)
    for x in (old,new):
        x.parts = {k:x.parts[k] for k in sorted(names)}
    rows = []
    history = {}
    starts = {a for a,n in record["cuts"]}
    for f in range(old.frames):
        if f in starts:
            history.clear()
        x,y = old.vertices(f),new.vertices(f)
        for name in x:
            t = old.parts[name].T
            v,u = x[name],y[name]
            if not np.isfinite(u).all():
                raise ValueError("頂点が不正です")
            steps = np.linalg.norm(u-v,axis=1)
            peak = float(steps.max())
            if peak>LIMIT+1e-8 or (f in record["plan"].get("protect",[]) and peak):
                raise ValueError("移動量または保護指定を確認 "+name)
            a0,a,b = measure(v[t],refs[name])
            c0,c,d = measure(u[t],refs[name])
            mask = (steps[t]>0).any(1)
            if worsening(a,b,c,d) or ((a0[mask]*c0[mask]).sum(1)<=0).any():
                raise ValueError(f"出力の新規変形・悪化 {f} {name}")
            q = history.setdefault(name,[])
            q.append((v,u))
            if len(q)==3:
                if (spikes(*(p[1] for p in q))>spikes(*(p[0] for p in q))+1e-8).any():
                    raise ValueError("出力の頂点の急変が悪化 "+name)
                q.pop(0)
            if count(a,b) or count(c,d) or peak:
                rows.append(dict(frame=f,part=name,peak_mm=round(peak*1000,6),
                                 faces_before=np.flatnonzero((a<.1)|(b>2.5)).tolist(),
                                 faces_after=np.flatnonzero((c<.1)|(d>2.5)).tolist(),
                                 collapse=[int((a<.1).sum()),int((c<.1).sum())],
                                 stretch=[int((b>2.5).sum()),int((d>2.5).sum())],
                                 before=count(a,b),after=count(c,d)))
    return rows



def affected_pairs(old,new,tri,blocked=None):
    """両版の包囲箱を用い、動いた面を含む全組を同じ番号で比較する。"""
    moved = (old!=new).any(1)[tri].any(1)
    if not moved.any():
        return 0,0,0
    ids = tri[moved].ravel()
    lo = np.minimum(old[ids].min(0),new[ids].min(0))-.00001
    hi = np.maximum(old[ids].max(0),new[ids].max(0))+.00001
    use = np.ones(len(tri),bool)
    for j in range(3):
        for outside in (np.maximum(old[:,j],new[:,j])<lo[j],np.minimum(old[:,j],new[:,j])>hi[j]):
            use &= ~outside[tri].all(1)
    ids,t = np.unique(tri[use].ravel(),return_inverse=True)
    faces = Faces(t.reshape(-1,3),moved[use],[[False,True],[True,True]],threads=3)
    a,b = table(faces,old[ids]),table(faces,new[ids])
    worse = [k for k,x in b.items() if k not in a or x>a[k]+1e-8]
    if blocked is not None and worse:
        bad = np.unique(ids[t.reshape(-1,3)[np.asarray(worse).ravel()]])
        blocked.extend(bad[(old[bad]!=new[bad]).any(1)].tolist())
    return len(a),len(b),len(worse)


def recheck(source,dest,*,intervals=None,only=None):
    old,new = Replay(source),Replay(dest)
    starts = set()
    if intervals is not None:
        from .contact import midpoints
        if old.frames<2:
            return []
        old,new = midpoints(source,old),midpoints(dest,new)
        starts = {a for a,n in intervals}
    offset = 0
    triangles = []
    targets = []
    for name,p in old.parts.items():
        triangles.append(p.T+offset)
        offset += len(p.V)
        if len(new.parts[name].keys)>len(p.keys):
            targets.append(name)
    new.parts = {k:new.parts[k] for k in targets}
    tri = np.vstack(triangles)
    rows = []
    for f in range(old.frames):
        if f+1 in starts or (only is not None and f not in only):
            continue
        if intervals is not None and all(not np.any(new.weights[k][f,len(old.parts[k].keys):]) for k in targets):
            rows.append(dict(frame=f+.5,before=0,after=0,worse=0))
            continue
        orig = old.vertices(f)
        before = np.vstack(list(orig.values()))
        orig.update(new.vertices(f))
        after = np.vstack(list(orig.values()))
        blocked = []
        a,b,c = affected_pairs(before,after,tri,blocked)
        row = dict(frame=f if intervals is None else f+.5,before=a,after=b,worse=c)
        if blocked:
            row["blocked"] = blocked
        rows.append(row)
    return rows

def regional(old,new):
    """Face.Skin 内の変形を最も重みの大きい骨で集計する。"""
    k = "Face.Skin"
    if k not in old.parts:
        return {}
    from copy import copy
    a,b = copy(old),copy(new)
    a.parts,b.parts = {k:old.parts[k]},{k:new.parts[k]}
    joints,weights = old.skin[k]
    t = old.parts[k].T
    ref = rest(old.parts[k].V[t])
    main = np.array(old.bones)[joints[np.arange(len(joints)),weights.argmax(1)]]
    head = np.isin(main[t],["Head","Jaw","Eye.L","Eye.R"]).sum(1)>=2
    groups = {"head":[0,0],"body":[0,0]}
    for f in range(old.frames):
        for i,obj in enumerate((a,b)):
            _,x,y = measure(obj.vertices(f)[k][t],ref)
            for name,ids in (("head",head),("body",~head)):
                groups[name][i] += count(x[ids],y[ids])
    return groups


def prune(mesh,changes,checks,cuts):
    """区間途中に交差を作る頂点の補正を両端から取り除く。縫い目・同時移動も維持。"""
    bad = defaultdict(set)
    for row in checks:
        if not row["worse"]:
            continue
        f = int(row["frame"])
        for i in ((f,) if row["frame"]==f else (f,f+1)):
            bad[i].update(row["blocked"])
    removed = 0
    start = 0
    for name,p in mesh.parts.items():
        stop = start+len(p.V)
        if name in changes:
            for f,ids in bad.items():
                d = changes[name].get(f)
                if d is None:
                    continue
                active = np.any(d!=0,axis=1)
                mask = np.zeros(len(d),bool)
                mask[[i-start for i in ids if start<=i<stop]] = True
                mask &= active
                if not mask.any():
                    continue
                # 同じ面を一緒に直した点、UV境界で二重になった点を分割しない。
                while True:
                    old = int(mask.sum())
                    nearby = p.T[mask[p.T].any(1)].ravel()
                    mask[nearby[active[nearby]]] = True
                    for x in p.V[mask]:
                        mask |= active&(p.V==x).all(1)
                    if mask.sum()==old:
                        break
                removed += int(mask.sum())
                d[mask] = 0
        start = stop
    if not removed:
        raise ValueError("区間の交差を作った頂点を特定できません")
    steady(mesh,changes,cuts)
    return removed


def retained(source,trial,folder,record,checks):
    """中間時刻の悪化に関係する補正だけを戻し、改善が止まるまで照合する。"""
    from .execute import save
    mesh = Replay(source)
    candidate = Replay(trial)
    changes = defaultdict(dict)
    for k,p in mesh.parts.items():
        for key in list(candidate.parts[k].keys)[len(p.keys):]:
            index = list(candidate.parts[k].keys).index(key)
            f, = np.flatnonzero(candidate.weights[k][:,index])
            changes[k][int(f)] = candidate.parts[k].keys[key].copy()
    del candidate
    dest = folder/"retained.glb"
    history = []
    while any(x["worse"] for x in checks):
        removed = prune(mesh,changes,checks,record["cuts"])
        history.append(dict(removed=removed,worse=sum(x["worse"] for x in checks)))
        export(source,dest,mesh,changes)
        print("retained",history[-1],flush=True)
        checks = recheck(source,dest,intervals=record["cuts"])
        save(folder/"retained-mid.json",checks)
        save(folder/"retained-log.json",history)
    endpoints = recheck(source,dest)
    if any(x["worse"] for x in endpoints):
        raise ValueError("区間の再補正後に各コマの交差が悪化")
    save(folder/"retained-pairs.json",endpoints)
    save(folder/"retained-faces.json",verify(source,dest,record))
    save(folder/"retained-regions.json",regional(mesh,Replay(dest)))
    return dest
