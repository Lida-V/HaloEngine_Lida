# Copyright (c) 2026 Lida
"""映像の形状キーを、周囲と交差を増やさない範囲でカットごとに調整。"""
from copy import copy
import numpy as np
from .cloth_patch import Patch, Window
from .cloth_camera import Camera, observed, updated
from .model_crossings import hits
from .modeling.fold import distortion
from .modeling.fold_curve import constrained
from .model_bend import trajectory, UnsupportedPath
from .modifiers import surface
from .quality.cross import crossing


LEVELS = np.linspace(0.,1.,5)


def evaluate(patch,options,f,camera):
    fs = patch.frames
    mat,weights = fs.pose(f)
    other,obj = patch.parts[:2]
    active = patch.moving[1]
    moved = obj.tri[active]
    ref = obj.vertices(mat,weights)
    other_v = other.vertices(mat,weights)
    scores = np.full(len(options),-1,int)
    scores[0] = 0
    if not len(crossing(ref,moved,other_v,other.tri)["i"]):
        scores[1:] = -2
        return scores
    # 実際の再生と同じ単精度のキー合成を行い、動いた全三角形を差し替える。
    w = Window(patch,f)
    faces = obj.part.T[[w.names[i][1] for i in w.active]]
    original = obj.vertices(mat,{**weights,**{k:0. for _,k in obj.part.fold_curves}})[faces]
    before = {pair for pair in w.before if pair[0][0]==0 and pair[1][0]==1}
    if not before:
        return scores
    trial = w.v.copy()
    seen = None
    changed = set(obj.faces[active].tolist())
    view,proj,_ = fs.camera(f)
    def outside(v):
        points = v[moved.ravel()]
        clip = points@(proj@view)[:,:3].T+(proj@view)[:,3]
        return np.r_[(clip[:,:2]>clip[:,3:]).all(0),(-clip[:,:2]>clip[:,3:]).all(0)]
    off = outside(ref)
    for i,choice in enumerate(options[1:],1):
        y = obj.vertices(mat,{**weights,**choice})
        trial[w.active] = y[faces]
        area,cosine = distortion(original,trial[w.active])
        if (np.abs(area-1)>.1).any() or (cosine<np.cos(np.deg2rad(12))).any():
            continue
        after = w.collisions(trial)
        if not after<=w.before:
            continue
        # 同じ画面端の外に収まる場合を除き、離れた交線の遮蔽も確認。
        if not (off&outside(y)).any():
            if seen is None:
                camera.update(f)
                pairs,h = hits(other,obj,other_v,ref)
                seen = observed(camera,ref,pairs,h)
            result = observed(camera,y,*updated(other,obj,other_v,y,changed,pairs,h))
            if result-seen:
                continue
        scores[i] = len(before-after)
    return scores


def select(patch,options,levels,start,scores):
    """骨の回転に沿って、元の区間になかった面の組を作る遷移を除く。"""
    fs = patch.frames
    other,obj = patch.parts[:2]
    local = copy(obj)
    local.tri = obj.tri[patch.moving[1]]
    local.faces = obj.faces[patch.moving[1]]
    base = {}

    def sweep(f,left,right,limit=None):
        keys,ends = [],[]
        for j,amount in enumerate((left,right)):
            m,w = fs.pose(f+j)
            w = {**w,**options[amount]}
            keys.append(w)
            ends.append([o.vertices(m,w) for o in (other,obj)])
        curve,_,_ = trajectory(fs.rig,fs.plan,fs.plan.shots[fs.shot(f)],f,[other,obj],keys,ends)
        pairs = set()
        n = len(other.part.V)
        for t in np.linspace(0.,1.,17):
            positions = curve(t)
            pairs.update(hits(other,local,positions[:n],positions[n:])[0])
            if limit is not None and not pairs<=limit:
                break
        return pairs

    def valid(i,left,right):
        f = start+i
        try:
            if f not in base:
                base[f] = sweep(f,0,0)
            return sweep(f,left,right,base[f])<=base[f]
        except UnsupportedPath:
            return False

    return constrained(scores,levels,valid)


def apply(stage,plan):
    report = {}
    for name,part in stage.base.parts.items():
        repairs = getattr(part,"fold_curves",())
        if not repairs:
            continue
        ids = np.asarray(surface(part).ids)
        groups = {}
        for other,key in repairs:
            slots = tuple(np.flatnonzero(part.keys[key].any(1)))
            groups.setdefault((other,slots),[]).append(key)
        for (other,indices),keys in groups.items():
            key = keys[0]
            mask = part.keys[key].any(1)
            faces = mask[part.T].any(1)
            if not faces.any():
                raise ValueError(f"{key}: 動かす面がありません")
            for slots,ends,_,_ in getattr(part,"split_pose",()):
                if mask[slots].any() or mask[ends].any():
                    raise ValueError(f"{key}: 分割の追従点とその両端を動かせません")
            # 同じ点の別方向は択一。方向が1つのときは移動を4段階に分ける。
            options = [{}]+[{k:1.} for k in keys]
            levels = np.array([[0.,0.,0.]]+[part.keys[k][indices[0]] for k in keys])
            length = np.linalg.norm(levels,axis=1).max()
            limit = length*max(stage.scale,1.)
            levels = levels/length
            if len(keys)==1:
                options = [{key:t} for t in LEVELS]
                levels = LEVELS
            patch = Patch(stage,plan,[other,name],[],limit,extra=np.unique(ids[mask]))
            if any(k in plan.w or k in patch.frames.driven for k in keys) or not patch.moving[1].any():
                raise ValueError(f"{key}: キーが重複しているか対象面がありません")
            camera = Camera(patch)
            scores = np.array([evaluate(patch,options,f,camera) for f in range(plan.F)])
            selected = np.zeros(plan.F,int)
            rejected = 0
            for start,count in patch.frames.shots:
                cut = slice(start,start+count)
                selected[cut],count_rejected = select(patch,options,levels,start,scores[cut])
                rejected += count_rejected
            for k in keys:
                plan.w[k] = np.array([options[i].get(k,0.) for i in selected])
                removed = np.where(plan.w[k]>0,scores[np.arange(plan.F),selected],0)
                report[k] = dict(weights=plan.w[k].tolist(),removed=int(removed.sum()),
                                 rejected_transitions=rejected,
                                 blocked=np.flatnonzero((scores[:,1:]==-1).all(1)).tolist())
    plan.report["fold_curves"] = report
