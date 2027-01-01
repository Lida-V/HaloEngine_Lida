# Copyright (c) 2026 Lida
"""2部品の局所補正。人体と着衣の周囲の表示面を固定し、映像の各姿勢を検査する。"""
import numpy as np
from .quality.cross import crossing
from .modeling.clearance import separation, step
from .core.coords import mm_to_m, m_to_mm
from .quality.cross import EPS
from .modifiers import surface
from .film.output_match import Frames


class Patch:
    def __init__(self,stage,plan,pair,targets,limit,*,extra=()):
        self.limit = limit
        self.frames = Frames(stage,plan)
        self.pair = pair
        self.targets = {((0,i),(1,j)) for i,j in targets}
        self.parts = [self.frames.person[self.frames.names.index(n)] for n in pair]
        self.parts.extend(q for q in self.frames.person if q.part.name not in pair)
        self.keys = []
        self.idx = []
        self.moving = []
        self.weld = []
        start = 0
        for k,q in enumerate(self.parts):
            p = q.part
            slots = np.full(len(p.V),-1,int)
            if k<2:
                ids = np.asarray(surface(p).ids)
                selected = np.unique(ids[p.T[[row[k] for row in targets]]])
                if k==1 and len(extra):
                    selected = np.union1d(selected,extra)
                for name in selected:
                    slots[ids==name] = len(self.keys)
                    self.keys.append((pair[k],str(name)))
            self.idx.append(slots)
            self.moving.append((slots[q.tri]>=0).any(1))
            weld = np.arange(len(p.V)) if p.weld is None else np.unique(p.weld,return_inverse=True)[1].ravel()
            self.weld.append(weld+start)
            start += len(p.V)
        self.initial = np.zeros((len(self.keys),3))
        self.cache = {}

    def frame(self,f):
        if f not in self.cache:
            self.cache[f] = Window(self,f)
        return self.cache[f]


class Window:
    def __init__(self,patch,f):
        stream = patch.frames
        scale = stream.stage.scale
        if f>=0: m,w = stream.pose(f)
        vertices,ids,transforms,groups,labels,keys = [],[],[],[],[],[]
        def positions(q):
            return q.part.V*scale if f<0 else q.vertices(m,w)

        # 検査領域は対象の頂点につながる全三角形を含める。離れた衣装も各姿勢で絞り直す。
        local = [positions(q) for q in patch.parts[:2]]
        focus = np.concatenate([v[q.tri[mask]] for v,q,mask in
                                zip(local,patch.parts,patch.moving)])
        pad = patch.limit*2.1
        low,high = focus.min((0,1))-pad,focus.max((0,1))+pad
        for k,q in enumerate(patch.parts):
            v = local[k] if k<2 else positions(q)
            g = v[q.tri]
            mask = ((g.max(1)>=low)&(g.min(1)<=high)).all(1)
            if not mask.any(): continue
            t = q.tri[mask]
            vertices.append(g[mask])
            ids.append(patch.idx[k][t])
            if k>=2:
                transforms.append(np.zeros((len(t),3,3,3)))
            elif f>=0 and q.weights is not None:
                r = (q.weights@m.reshape(len(m),12)).reshape(-1,3,4)[:,:,:3]/scale
                r[q.unbound] = np.eye(3)/scale
                transforms.append(r[t])
            else:
                transforms.append(np.broadcast_to(np.eye(3),(len(t),3,3,3)))
            groups.append(patch.weld[k][t])
            labels.append(-patch.moving[k][mask].astype(int))
            keys.extend((k,int(i)) for i in q.faces[mask])
        self.v,self.ix,self.R,self.groups,self.labels = map(np.concatenate,(vertices,ids,transforms,groups,labels))
        self.names = keys
        self.lookup = {name:i for i,name in enumerate(keys)}
        self.faces = np.arange(len(keys)*3).reshape(-1,3)
        self.lengths = self.cross_lengths(self.v)
        self.before = set(self.lengths)
        self.active = np.flatnonzero(self.labels)
        self.normal = self.normals(self.v)

    def normals(self,v):
        t = v[self.active]
        return np.cross(t[:,1]-t[:,0],t[:,2]-t[:,0])

    def vertices(self,d):
        return self.v + (self.R@np.vstack((d,np.zeros(3)))[self.ix,...,None])[...,0]

    def collisions(self,v):
        return set(self.cross_lengths(v))

    def cross_lengths(self,v):
        h = crossing(v.reshape(-1,3),self.faces,GA=self.groups,labelA=self.labels)
        return {tuple(sorted((self.names[i],self.names[j]))):length
                for i,j,length in zip(h["i"],h["j"],h["length"])}

    def constraints(self,rows):
        index = np.array([[self.lookup[x],self.lookup[y]] for x,y in rows],int).reshape(-1,2)
        return [a[index].reshape((len(index),6)+a.shape[2:]) for a in (self.v,self.ix,self.R)]+[
                a[self.active] for a in (self.v,self.ix,self.R)]


def attempt(patch,targets,samples,*,folds=False,pins=(),start=None,iterations=46):
    """全コマで検査。違反した面と姿勢を次の計算に加え、既存の交差の移動も除く。"""
    constraints = {f:set(targets) for f in samples}
    delta = patch.initial if start is None else start
    fixed = [i for i,(part,key) in enumerate(patch.keys) if part==patch.pair[0] or key in pins]
    rest = patch.frame(-1)
    # ひだは投影面積の下限50%に対して少し余裕を持たせる。通常の露出補正は従来値。
    options = dict(area_floor=.53,damping=.0002) if folds else {}
    width = mm_to_m(.015 if folds else .01)
    near = mm_to_m(.006 if folds else .001)
    for _ in range(iterations):
        rows = [patch.frame(f).constraints(sorted(pairs)) for f,pairs in constraints.items()]
        args = [np.concatenate(block) for block in zip(*rows)]
        distance = separation(args[0])[0]
        # 一番目の部品と隣接部品は固定。既に近接している面には大きな隙間を要求しない。
        for ix in (args[1],args[4]):
            ix[np.isin(ix,fixed)] = -1
        old = delta
        margin = np.where(distance < -EPS,width,np.clip(distance*.2,0.,near))
        delta = step(*args,delta,patch.limit,margin,**options)
        if not np.isfinite(delta).all():
            return None
        rest_after = rest.collisions(rest.vertices(delta))
        removed = {p for p in rest.before-rest_after
                   if p[0][0]==0 and p[1][0]==1}
        bad = set()
        area_frame = None
        for f in [*constraints,*(i for i in range(patch.frames.plan.F) if i not in constraints)]:
            if bad and f not in constraints:
                break
            w = patch.frame(f)
            v = w.vertices(delta)
            projected = (w.normals(v)*w.normal).sum(1)
            if folds and np.any(projected<.5*(w.normal*w.normal).sum(1)):
                area_frame = f
            elif np.any(projected<=0):
                return None
            after = rest_after if f<0 else w.collisions(v)
            errors = after-(w.before-targets-removed)
            bad.update((f,p) for p in errors)
            if folds and (bad or area_frame is not None):
                break
        if not bad and area_frame is None:
            return delta,removed
        if np.max(abs(delta-old))<1.e-9 and (folds or all(p in constraints.get(f,()) for f,p in bad)):
            break
        if area_frame is not None:
            constraints.setdefault(area_frame,set())
        for f,p in sorted(bad):
            constraints.setdefault(f,set()).add(p)
    return None


def history(stage,pair):
    from .modifiers import read
    name = pair[1]
    spec = read(stage.folder).get("parts",{}).get(name,{})
    steps = spec.get("steps",[])
    if spec.get("cursor",len(steps))!=len(steps) or any(s["op"]!="move" for s in steps):
        raise ValueError("補正対象の部品には最後まで適用した移動履歴のみ使えます")
    if set(pair).intersection(stage.fit_parts):
        raise ValueError("カット別の fit_skin を外してください")
    return spec


def numbers(pairs):
    return [[a[1],b[1]] for a,b in sorted(pairs)]


def suggest(stage,plan,pair,report,limit_mm):
    """優先する面は本番カメラから見えた休止時の組。履歴の追加分だけを返す。"""
    from .model_crossings import intervals
    spec = history(stage,pair)
    rows = [p for g in report["rest_regions"] for p in g["pairs"] if p.get("visible")]
    result = dict(visible=len(rows),attempts=[],steps=[],removed=[],max_mm=0.)
    if not rows:
        return result
    seen = sorted({f for p in rows for s,e in p["visible"] for f in range(s,e+1)})
    left,right = max(intervals(seen),key=lambda x:x[1]-x[0])
    samples = list(dict.fromkeys([-1,seen[0],(left+right+1)//2,seen[-1]]))
    targets = [p["triangles"] for p in rows]
    patch = Patch(stage,plan,pair,targets,mm_to_m(limit_mm))
    result["samples"] = samples
    def trial(group):
        candidate = attempt(patch,group,samples)
        result["attempts"].append(dict(requested=numbers(group),accepted=candidate is not None))
        return candidate
    successes = {}
    for t in sorted(patch.targets):
        candidate = trial({t})
        if candidate is not None:
            successes[t] = candidate
    if not successes:
        return result
    best = max(successes.values(),key=lambda c:len(c[1]&patch.targets))
    if len(successes)>1:
        together = trial(set(successes))
        if together is not None and len(together[1]&patch.targets)>=len(best[1]&patch.targets):
            best = together
    d,removed = best
    return recipe(stage,patch,spec,result,d,removed)


def recipe(stage,patch,spec,result,d,removed):
    from .modifiers import signature, character_source
    name = patch.pair[1]
    steps = spec.get("steps",[])
    used = {s["id"] for s in steps}
    for (part,key),offset in zip(patch.keys,d):
        if not offset.any(): continue
        label = "separate_"+key
        while label in used:
            label += "_"
        result["steps"].append(dict(id=label,op="move",ids=[key],targets=["film"],
                                    delta=(offset/stage.scale).tolist()))
    result.update(part=name,source=spec.get("source",signature(character_source(stage.base,name))),
                  removed=numbers(removed),removed_visible=numbers(removed&patch.targets),
                  max_mm=float(m_to_mm(np.linalg.norm(d,axis=1).max())))
    return result
