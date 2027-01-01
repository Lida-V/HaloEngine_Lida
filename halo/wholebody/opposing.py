# Copyright (c) 2027 Lida
"""左右の指の交差。手首と各節の相対角を保ち、動かせる指の付け根を回す。"""
import numpy as np
from .contact import closest
from .grip import Hand
from ..move.tools import exp,mv,unit


def opposing(rig,G,P,scale,movable,*,padding=None):
    """左右の全指節と反対の掌を検査。movable にない側は物や支持との接触を維持する。"""
    hands = [Hand(rig,scale,s) for s in "LR"]
    origin = np.stack([P[rig.i[h.wrist]]*scale for h in hands],axis=1)
    wrist = np.stack([G[h.wrist]@h.flip for h in hands],axis=1)
    original = np.stack([h.read(G) for h in hands],axis=1)
    roots = np.stack([h.a for h in hands])
    lengths = np.stack([np.linalg.norm(h.v,axis=2).sum(1) for h in hands])
    reach = (np.linalg.norm(roots,axis=2)+lengths).max(1)
    fat = np.stack([np.r_[h.radius.ravel(),np.full(4,.17*np.linalg.norm(h.a[2]))]
                    for h in hands])
    for i,s in enumerate("LR"):
        fat[i] += (padding or {}).get(s,0.)
    candidates = np.flatnonzero(np.linalg.norm(origin[:,0]-origin[:,1],axis=1)
                                < (reach+fat.max(1)).sum())
    i,j = np.indices((19,19)).reshape(2,-1)
    limit = fat[0,i]+fat[1,j]
    editable = [s in movable for s in "LR"]
    before = np.zeros(len(P[0]))
    after = np.zeros_like(before)
    result = original.copy()
    changed = np.zeros(result.shape[:3],bool)

    def measure(r):
        starts,ends = [],[]
        for k,h in enumerate(hands):
            a,b = h.points(r[k:k+1])
            # 掌は手首から4本の指の付け根への棒で近似。
            start = np.vstack((a.reshape(-1,3),.24*h.a[1:]))
            end = np.vstack((b.reshape(-1,3),.97*h.a[1:]))
            starts.append(start@W[k].T+o[k])
            ends.append(end@W[k].T+o[k])
        x,y = closest(starts[0][i],ends[0][i],starts[1][j],ends[1][j])
        dist = np.linalg.norm(x-y,axis=1)
        return limit-dist,x,y

    last = None
    for f in candidates:
        W,o = wrist[f],origin[f]
        r = original[f]
        depth,x,y = measure(r)
        before[f] = max(0.,depth.max())
        if not before[f] or not any(editable):
            after[f] = before[f]
            continue
        # 手が向かい合う場合は、4本一緒に曲げて指の前後関係を保つ。
        # 指の芯を通った瞬間にも、前コマと同じ方向を優先する。
        choices = [(a,b) for a in ([1,-1] if editable[0] else [0])
                   for b in ([1,-1] if editable[1] else [0])]
        gap = o[0]-o[1]
        choices.sort(key=lambda q: -gap@(q[0]*W[0,:,2]-q[1]*W[1,:,2]))
        if last in choices:
            choices.remove(last)
            choices.insert(0,last)
        def grouped(pair,angle):
            twist = np.radians(angle)*np.asarray(pair)[:,None]*[1.,0.,0.]
            trial = original[f].copy()
            trial[:,1:] = exp(twist)[:,None,None]@trial[:,1:]
            return trial
        for pair in choices:
            high = grouped(pair,20.)
            if measure(high)[0].max()>0.:
                continue
            lo,hi = 0.,20.
            for _ in range(12):
                mid = .5*(lo+hi)
                if measure(grouped(pair,mid))[0].max()>0.:
                    lo = mid
                else:
                    hi = mid
            high = grouped(pair,hi)
            for k,h in enumerate(hands):
                if editable[k]:
                    high[k] = h.separate(high[k:k+1])[0][0]
            new,p,q = measure(high)
            if new.max()<=1.e-6:
                last = pair
                r,depth,x,y = high,new,p,q
                break
        # 各指は曲げと開きの2軸。1回6度、元の演技から合計20度まで。
        turn = np.zeros((2,5,2))
        for _ in range(12):
            hit = depth>1.e-6
            if not hit.any():
                break
            normal = unit(x[hit]-y[hit])
            # 芯が重なる場合の逃げ方向を固定。左右で反対向きに使う。
            normal[np.linalg.norm(normal,axis=1)<.5] = W[0,:,2]
            J = np.zeros((hit.sum(),2,5,2))
            for k,(seg,pt,sign) in enumerate(((i,x,1.),(j,y,-1.))):
                if not editable[k]:
                    continue
                ids = seg[hit]//3
                m = np.flatnonzero(ids<5)
                lever = (pt[hit][m]-o[k])@W[k]-roots[k,ids[m]]
                J[m,k,ids[m]] = np.cross(lever,sign*normal[m]@W[k])[:,[0,2]]
            A = J.reshape(len(J),-1)
            delta = np.linalg.solve(A.T@A+np.eye(20)*1.e-6,A.T@(depth[hit]+.00008))
            delta = delta.reshape(2,5,2)
            delta *= np.minimum(1.,np.radians(6.)/np.maximum(np.linalg.norm(delta,axis=2,keepdims=True),1.e-12))
            candidate = turn+delta
            candidate *= np.minimum(1.,np.radians(20.)/np.maximum(np.linalg.norm(candidate,axis=2,keepdims=True),1.e-12))
            angle = np.zeros((2,5,3))
            angle[:,:,[0,2]] = candidate
            trial = exp(angle)[:,:,None]@original[f]
            for k,h in enumerate(hands):
                if editable[k]:
                    trial[k] = h.separate(trial[k:k+1])[0][0]
            new,p,q = measure(trial)
            if np.sum(np.maximum(new,0.)**2)>=np.sum(np.maximum(depth,0.)**2):
                break
            turn,r,depth,x,y = candidate,trial,new,p,q
        after[f] = max(0.,depth.max())
        for k in range(2):
            if editable[k]:
                changed[f,k] = np.max(abs(r[k]-original[f,k]),axis=(1,2,3))>1.e-10
                result[f,k] = r[k]
    out = G
    for k,h in enumerate(hands):
        if changed[:,k].any():
            out = h.write(out,result[:,k],changed[:,k])
    return out,dict(before_mm=float(before.max()*1000),after_mm=float(after.max()*1000),
                    corrected=np.flatnonzero(changed.any((1,2))).tolist(),
                    review=np.flatnonzero(after>1.e-6).tolist())
