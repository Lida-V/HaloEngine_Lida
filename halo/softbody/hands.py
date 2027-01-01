"""手・指の実頂点と動く肌の三角形から押し込みを求める。世界座標、m。"""
from time import perf_counter

import numpy as np
from scipy.sparse.csgraph import dijkstra

from ..core.coords import mm_to_m, skel_to_world
from ..core.geom import Tree, unit
from .contact import dot, number, scatter
from .press import graph, landmark

AREAS = ("face","upper_arm","thigh","chest","skin","seat")
DIGITS = ("Hand","Thumb","Index","Middle","Ring","Little")


def options(cfg):
    if not isinstance(cfg,dict) or cfg.keys()-{"areas","sides","max_mm","pad_mm","release_ms","radius_scale"}:
        raise ValueError("hands の設定項目が不正です")
    def names(key,allowed):
        items = cfg.get(key,list(allowed))
        if not isinstance(items,list) or not items or not all(k in allowed for k in items) or len(set(items))!=len(items):
            raise ValueError(f"hands.{key} の指定を確認してください")
        return items
    return dict(areas=names("areas",AREAS),sides=names("sides",("L","R")),
        max_mm=number(cfg,"max_mm",7,.1,20),pad_mm=number(cfg,"pad_mm",0,0,3),
        release_ms=number(cfg,"release_ms",55,5,500),radius_scale=number(cfg,"radius_scale",1.,.5,2.))


def sources(skin,rig,sides):
    """掌と各指を最も重い骨で分類する。"""
    weights,joints = skin.s.four
    j = joints[np.arange(len(weights)),weights.argmax(axis=1)][skin.index]
    hands = {}
    for side in sides:
        labels = np.full(len(rig.names),-1)
        for i,name in enumerate(rig.names):
            stem,_,suffix = name.partition(".")
            if suffix==side and stem.rstrip("0123456789") in DIGITS:
                labels[i] = DIGITS.index(stem.rstrip("0123456789"))
        ids = np.flatnonzero(labels[j]>=0)
        if not len(ids):
            raise ValueError(f"肌に手の骨の重みがありません {side}")
        hands[side] = ids, labels[j[ids]]
    return hands


def region(stage,rest,area,side):
    """骨から対象範囲を選ぶ。実際の押し位置と深さは接触時の形状で決める。"""
    h = stage.base.height*stage.scale
    def at(name):
        if name not in stage.rig.i:
            raise ValueError(f"手の接触に必要な骨がありません {name}")
        return skel_to_world(stage.rig.H[stage.rig.i[name]],stage.scale)
    if area in ("upper_arm","thigh"):
        arm = area=="upper_arm"
        start,end = ("UpperArm","Forearm") if arm else ("UpperLeg","LowerLeg")
        a,b = at(start+"."+side),at(end+"."+side)
        t = (rest-a)@(b-a)/np.sum((b-a)**2)
        dist = np.linalg.norm(rest-a-t[:,None]*(b-a),axis=1)
        return (t>.1)&(t<.89)&(dist<h*(.052 if arm else .081))&(rest[:,0]*(1 if side=="L" else -1)>.01)
    o = landmark(stage,area,side)
    if area=="face":
        eye = at("Eye."+side)
        return ((np.linalg.norm(rest-o,axis=1)<.042*h)&(rest[:,2]<eye[2]-.004*h)
                &(rest[:,0]*(1 if side=="L" else -1)>.009*h)&(rest[:,1]<eye[1]+.014*h))
    return (np.linalg.norm(rest-o,axis=1)<h*.078)&(rest[:,0]*(1 if side=="L" else -1)>=0)


class Target:
    """局所の探索用メッシュ。接触後のずれは頂点ごとに保持する。"""
    def __init__(self, rest, triangles, mask, name):
        self.name = name
        self.area,_,self.side = name.partition(".")
        tri = triangles[mask[triangles].all(axis=1)]
        if not len(tri):
            raise ValueError(f"対象に肌の面がありません {name}")
        self.ids,indices = np.unique(tri.ravel(),return_inverse=True)
        self.faces = indices.reshape(-1,3).astype(np.int32)
        self.edges = graph(rest[self.ids],self.faces)
        self.state = np.zeros(len(self.ids))
        self.tree = None

    def detect(self, x, hands, cfg):
        """掌と各指で食い込みが最大の点。探索領域の外縁に沿うすれ違いは除く。"""
        self.tree = None
        pts = x[self.ids]
        margin = .024
        lo,hi = pts.min(0)-margin,pts.max(0)+margin
        hits = []
        for side,(ids,labels) in hands.items():
            if self.area=="upper_arm" and side==self.side:
                continue
            samples = x[ids]
            inside = ((samples>=lo)&(samples<=hi)).all(axis=1)
            if not inside.any():
                continue
            if self.tree is None:
                self.tree = Tree(pts,self.faces)
            y = samples[inside]
            nearest, face = self.tree.near(y)
            n = self.tree.normal(face)
            diff = y-nearest
            signed = dot(n,diff)
            distance = np.linalg.norm(diff,axis=1)
            depth = cfg["pad_mm"]*.001-signed
            good = ((face>=0)&(distance<margin)&(depth>0)&(np.abs(signed)>=.75*distance)
                    &(dot(n,n)>.99))
            if not good.any():
                continue
            groups = labels[inside]
            for group in np.unique(groups[good]):
                eligible = np.flatnonzero(good&(groups==group))
                k = eligible[depth[eligible].argmax()]
                hits.append((DIGITS[group]+"."+side, float(depth[k]),int(face[k]),nearest[k]))
        self.tree = None
        return hits

    def respond(self, x, hits, cfg, dt):
        pts = x[self.ids]
        limit = mm_to_m(cfg["max_mm"])
        desired = np.zeros_like(self.state)
        if hits:
            # 接触面の3頂点から伝える。面の途中で最近頂点が入れ替わっても連続にする。
            seeds = self.faces[[row[2] for row in hits]]
            centers = np.array([row[3] for row in hits])
            offsets = np.linalg.norm(pts[seeds]-centers[:,None,:],axis=2)
            radii = np.array([(.042 if k.startswith("Hand") else .023) for k,*_ in hits])
            radii *= cfg["radius_scale"]*(.78 if self.area=="face" else 1.25)
            ids,inv = np.unique(seeds.ravel(),return_inverse=True)
            paths = dijkstra(self.edges,indices=ids,limit=radii.max()+offsets.max())
            dist = (paths[inv.reshape(-1,3)]+offsets[:,:,None]).min(axis=1)
            # 指が面の途中を押しても、支える3点で深さが不足しないようにする。
            # 辺を越えた場所から滑らかに減衰させる。
            dist = np.maximum(0,dist-offsets.max(axis=1)[:,None])
            profile = np.maximum(0,1-(dist/radii[:,None])**2)**3
            amount = np.minimum(limit,[row[1] for row in hits])
            desired = np.max(profile*amount[:,None],axis=0)
        # 接触時は押された深さに追従。離した後は指数減衰。
        self.state = np.maximum(desired,self.state*np.exp(-dt*1000/cfg["release_ms"]))
        self.state[self.state<1e-7] = 0
        if not self.state.any():
            return None
        a,b,c = pts[self.faces].transpose(1,0,2)
        normal = unit(scatter(self.faces.ravel(),np.repeat(np.cross(b-a,c-a),3,axis=0),len(pts)))
        return -normal*self.state[:,None]


class Hands:
    def __init__(self,stage,skin,cfg,fps):
        self.cfg = options(cfg)
        self.dt = 1./fps
        self.sources = sources(skin,stage.rig,self.cfg["sides"])
        self.masks = {}
        self.targets = []
        self.detect_s = self.response_s = 0.
        for area in self.cfg["areas"]:
            for side in "LR":
                mask = region(stage,skin.rest,area,side)
                for ids,_ in self.sources.values():
                    mask[ids] = False
                target = Target(skin.rest,skin.faces,mask,area+"."+side)
                self.targets.append(target)
                w = np.zeros(len(mask))
                w[target.ids] = 1.
                self.masks["hands."+target.name] = w

    def step(self,x):
        start = perf_counter()
        events = [t.detect(x,self.sources,self.cfg) for t in self.targets]
        mid = perf_counter()
        self.detect_s += mid-start
        out = np.zeros_like(x)
        details = []
        for t,hits in zip(self.targets,events):
            d = t.respond(x,hits,self.cfg,self.dt)
            if d is not None:
                keep = dot(d,d)>dot(out[t.ids],out[t.ids])
                out[t.ids[keep]] = d[keep]
            for label,depth,face,point in hits:
                details.append(dict(target=t.name,source=label,depth_mm=depth*1000,
                                    point_m=point.tolist(),vertices=t.ids[t.faces[face]].tolist()))
        self.response_s += perf_counter()-mid
        return out,details
