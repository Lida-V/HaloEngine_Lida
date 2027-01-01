# Copyright (c) 2026 Lida
"""姿勢列を通じて共通の4本を調整する。制作時の配列には書き込まない。"""
import numpy as np
from .weights import skin_weights, weight_loss


def _solve(offset, original):
    # 全骨での位置を原点とした各骨の寄与。2本の間で重みを交換し、和を1に保つ。
    gram = np.einsum("fnic,fnjc->nij",offset,offset)/len(offset)
    w = original.copy()
    for _ in range(8):
        for a,b in ((0,1),(2,3),(0,2),(1,3),(0,3),(1,2)):
            d = gram[:,a]-gram[:,b]
            step = -np.sum(d*w,axis=1)/np.maximum(d[:,a]-d[:,b],1e-20)
            step = np.clip(step,-w[:,a],w[:,b])
            w[:,a] += step
            w[:,b] -= step

    return w


def _errors(offset,w):
    delta = np.einsum("fnic,ni->fnc",offset,w)
    err = np.sum(delta*delta,axis=2)
    return err.max(0),err.sum(0)


def fit_midpoint(positions,centers,weights):
    """分割点を各骨で動かした位置 (コマ,骨,3) から最大中点誤差を抑える共通重みを試す。"""
    from scipy.optimize import minimize
    x,y,w = (np.asarray(v,float) for v in (positions,centers,weights))
    if (x.ndim!=3 or not len(x) or x.shape[2]!=3 or y.shape!=(len(x),3)
            or not 1<=x.shape[1]<=4 or w.shape!=(x.shape[1],) or (w<0).any()
            or not all(np.isfinite(v).all() for v in (x,y,w)) or not np.isclose(w.sum(),1.)):
        raise ValueError("コマごとの骨位置・中点と正規化した1〜4本の重みを指定してください")
    w = w/w.sum()
    offset = x-y[:,None]
    def errors(v):
        return np.linalg.norm(np.einsum("fkc,k->fc",offset,v),axis=1)
    peak = errors(w).max()
    if peak<=1.e-12 or len(w)==1:
        return w
    # 最大距離の上界を補助変数とし、初期誤差で無次元化する。
    res = minimize(lambda z:z[-1],np.r_[w,1.],method="SLSQP",
                   bounds=[(0.,1.)]*(len(w)+1),options={"ftol":1.e-10},
                   constraints=[dict(type="eq",fun=lambda z:z[:-1].sum()-1.),
                                dict(type="ineq",fun=lambda z:z[-1]-errors(z[:-1])/peak)])
    if res.success:
        trial = res.x[:-1]/res.x[:-1].sum()
        if errors(trial).max()<peak:
            return trial
    return w


def fit_weights(vertices,weights,bones,matrices,keys,curves):
    """matrices は (コマ,骨,3,4)。curves は表情と姿勢補正の合計値。"""
    j,w = skin_weights(weights,bones,len(vertices))
    m = np.asarray(matrices,float)
    if m.ndim!=4 or m.shape[2:]!=(3,4) or not len(m) or not np.isfinite(m).all():
        raise ValueError("姿勢列には各コマ・各骨の有限な3×4行列が必要です")
    if not weights:
        raise ValueError("重みがありません")
    raw = np.column_stack(list(weights.values()))
    # 4本に絞られた点で、重み順の上位8本から1本の入れ替えも試す。
    rows = np.flatnonzero((w[:,3]>0)&(weight_loss(raw)>0))
    active = np.flatnonzero(raw.any(0))
    names = list(weights)
    ids = [bones[names[i]] for i in active]
    before = after = 0.
    changed = 0
    block = max(1,150000//len(m))
    for start in range(0,len(rows),block):
        ix = rows[start:start+block]
        full = raw[ix][:,active]
        full /= full.sum(1,keepdims=True)
        order = np.argsort(-full,axis=1,kind="stable")[:,:8]
        candidates = np.asarray(ids)[order]
        coeff = np.take_along_axis(full,order,axis=1)
        offset = np.empty((len(m),len(ix),order.shape[1],3))
        shapes = [(keys[k][ix],np.broadcast_to(np.ravel(curves[k]),(len(m),)))
                  for k in keys if k in curves]
        for f,matrix in enumerate(m):
            v = np.ones((len(ix),4))
            v[:,:3] = vertices[ix]
            for key,curve in shapes:
                if abs(curve[f])>1e-4:
                    v[:,:3] += key*curve[f]
            ref = (full @ matrix[ids].reshape(len(ids),12)).reshape(-1,3,4)
            offset[f] = np.einsum("nkij,nj->nki",matrix[candidates]-ref[:,None],v)
        peak,total = _errors(offset[:,:,:4],w[ix])
        initial = peak.copy()
        choices = [list(range(4))]
        for extra in range(4,order.shape[1]):
            for slot in range(4):
                choices.append([extra if i==slot else i for i in range(4)])
        for slots in choices:
            pick = np.flatnonzero(coeff[:,max(slots)]>0)
            if not len(pick): continue
            trial = offset[:,pick[:,None],slots]
            seed = coeff[pick[:,None],slots]
            candidate = _solve(trial,seed/seed.sum(1,keepdims=True))
            high,sq = _errors(trial,candidate)
            better = (high<peak[pick]) & (sq<total[pick])
            valid = pick[better]
            peak[valid],total[valid] = high[better],sq[better]
            w[ix[valid]] = candidate[better]
            j[ix[valid]] = candidates[valid[:,None],slots]
        before,after = max(before,initial.max()),max(after,peak.max())
        changed += int((peak<initial).sum())
    # 描画側も先頭の重みで骨の有無を見る。
    order = np.argsort(-w,axis=1,kind="stable")
    j,w = (np.take_along_axis(x,order,axis=1) for x in (j,w))
    return (j,w),dict(candidates=len(rows),adjusted=changed,frames=len(m),
                      before_m=float(np.sqrt(before)),after_m=float(np.sqrt(after)))
