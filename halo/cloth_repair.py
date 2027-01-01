# Copyright (c) 2026 Lida
"""指定した2部品の間で増えた交差を、後者の休止形を局所的に変えて減らす。"""
from copy import copy
import numpy as np
from .core.coords import mm_to_m,m_to_mm
from .film.camera import shot_frames
from .move.audit import Surface,frame_data
from .model_crossings import hits
from .quality.cross import crossing
from . import modifiers


def area(v,tri):
    a,b,c = v[tri].transpose(1,0,2)
    return np.cross(b-a,c-a)


def proposals(a,b,i,j,limit,ids):
    # 法線方向だけでは、交線が接線方向に隣の三角へ移ることがある。
    axes = [area(p.V,p.T[[k]])[0] for p,k in ((a,i),(b,j))]
    names = list(dict.fromkeys(ids[n] for n in b.T[j]))
    for size in (limit/16,limit/8,limit/4,limit/2,limit):
        for group in [names]+[[key] for key in names]:
            for d in axes+list(np.eye(3)):
                if np.linalg.norm(d)>1e-14:
                    delta = d*(size/np.linalg.norm(d))
                    yield group,delta
                    yield group,-delta


def suggest(st,plan,pair,max_mm,attempts=12,guard=None,*,per_shot=False,rest_mm=None):
    if not np.isfinite(max_mm) or max_mm<=0 or pair[0]==pair[1]:
        raise ValueError("異なる2部品と正の移動上限（mm）が必要です")
    if modifiers.has_history(st.folder,pair[1]):
        raise ValueError("移動する側に既存の履歴があります。元の網目の作品を使ってください")
    a,b = [Surface(st.base.parts[k],st.rig,st.scale) for k in pair]
    initial = modifiers.character_source(st.base,pair[1])
    ids = modifiers.surface(initial).ids
    b.part = copy(initial)
    def frames_of(movie):
        driven = {k:np.broadcast_to(np.ravel(v),(movie.F,)) for k,v in st.base.drive(movie.D).items()}
        return [frame_data(st,movie,shot,f,driven)
            for shot,(start,n) in zip(movie.shots,shot_frames(movie.shots,movie.fps))
            for f in range(start,start+n)]
    poses = [None]+frames_of(plan)
    end = len(poses)
    if guard is not None:
        if set(st.fit_parts).intersection(pair):
            raise ValueError("複数の動きの比較には両部品の fit_skin を外してください")
        poses.extend(frames_of(guard))
    def points(q,pose):
        return q.vertices(*pose) if pose is not None else q.part.V*st.scale
    outer = [points(a,p) for p in poses]
    def measure():
        return [set(hits(a,b,x,points(b,p))[0]) for x,p in zip(outer,poses)]
    original = current = measure()
    rest = original[0]
    targets = sorted(set.union(*original[:end])-rest)
    steps,used = [],set()
    conditional = []
    tested = 0
    jobs = [([(i,j)],False) for i,j in targets[:attempts]]
    if rest_mm is not None:
        if not np.isfinite(rest_mm) or rest_mm<=0:
            raise ValueError("休止時の移動上限は正の有限値を指定してください")
        from .cloth_rest import regions,candidates
        jobs.extend((g,True) for g in regions(a,b,rest) if len(g)<=4)
    for region,from_rest in jobs:
        i,j = region[0]
        frames = [f for f,row in enumerate(current[:end]) if (i,j) in row]
        if not frames: continue
        tested += 1
        old = b.part.V
        previous = [points(b,p) for p in poses]
        previous_self = {}
        pending = None
        limit = mm_to_m(rest_mm if from_rest else max_mm)/st.scale
        choices = (candidates(a.part,b.part,region,ids,limit) if from_rest else
                   proposals(a.part,b.part,i,j,limit,ids))
        for group,delta in choices:
            if used.intersection(group): continue
            ix = np.isin(ids,group)
            b.part.V = old.copy()
            b.part.V[ix] += delta
            f = frames[0]
            # 先に該当の2面で棄却。採用前には全ての面で再検査する。
            if len(crossing(outer[f],a.part.T[[i]],points(b,poses[f]),initial.T[[j]])["i"]):
                continue
            affected = initial.T[ix[initial.T].any(1)]
            accepted = []
            def safe(index,p,x,v,row):
                y = points(b,p)
                if (area(v,affected)*area(y,affected)).sum(1).min()<=0:
                    return False
                trial = set(hits(a,b,x,y)[0])
                if ((from_rest or index<end) and not trial.isdisjoint(region)) or not trial<=row:
                    return False
                # 休止時の組だけが消えて新しい交差として残る場合も除く。
                if accepted and not (trial-accepted[0]) <= (row-current[0]):
                    return False
                if index not in previous_self:
                    previous_self[index] = set(hits(b,b,v,v)[0])
                if not set(hits(b,b,y,y)[0])<=previous_self[index]:
                    return False
                accepted.append(trial)
                return True
            if all(safe(n,*args) for n,args in enumerate(zip(poses,outer,previous,current))):
                current = accepted
                steps.append(dict(id=f"gap_{len(steps)}",op="move",ids=group,
                                  delta=delta.tolist(),targets=["film"]))
                used.update(group)
                break
            if per_shot and not from_rest and pending is None and len(accepted)>=end:
                # 主カットでは通った候補。採否は組立後にカットごとに再判定する。
                pending = dict(id=f"local_{len(conditional)}",op="move",ids=group,delta=delta.tolist())
            b.part.V = old
        else:
            b.part.V = old
            if pending is not None:
                conditional.append(pending)
                used.update(pending["ids"])
    def summary(rows):
        return dict(rest=len(rows[0]),total=[len(r) for r in rows[1:]],
                    added=[len(r-rest) for r in rows[1:]],
                    added_vs_own_rest=[len(r-rows[0]) for r in rows[1:]])
    entry = dict(source=modifiers.signature(initial),steps=steps)
    if conditional:
        entry["shot_repair"] = dict(against=pair[0],moves=conditional)
    return dict(before=summary(original[:end]),after=summary(current[:end]),tested=tested,
                guard=dict(frames=len(poses)-end,
                           introduced=sum(len(y-x) for x,y in zip(original[end:],current[end:])),
                           removed=sum(len(x-y) for x,y in zip(original[end:],current[end:]))),
                candidates=len(targets),rest_candidates=sum(flag for _,flag in jobs),
                removed_rest=sorted(rest-current[0]),max_move_mm=float(m_to_mm(st.scale*np.linalg.norm(
                    b.part.V-initial.V,axis=1).max())),
                modifiers=dict(parts={pair[1]:entry}) if steps or conditional else {})
