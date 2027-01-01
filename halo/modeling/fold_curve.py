# Copyright (c) 2026 Lida
"""ひだの移動候補から、カット内で変化の小さい補正量を選ぶ。"""
import numpy as np


def choose(gains,levels,allowed=None):
    """負の得点は使用不可。無補正を含め、除いた組数と時間方向の変化を比較。"""
    gains = np.asarray(gains,float)
    levels = np.asarray(levels,float)
    if levels.ndim==1:
        levels = levels[:,None]
    if (gains.ndim!=2 or not len(gains) or levels.ndim!=2 or len(levels)!=gains.shape[1]
            or not len(levels) or not levels.shape[1] or levels[0].any() or np.any(gains[:,0]!=0)
            or not np.isfinite(gains).all() or not np.isfinite(levels).all()):
        raise ValueError("補正候補には各コマの得点と先頭に移動なしが必要です")
    value = np.where(gains<0,-np.inf,gains-.05*np.sum(levels**2,axis=1))
    penalty = .3*np.sum((levels[:,None]-levels[None,:])**2,axis=2)
    best = value[0]
    history = []
    for index,row in enumerate(value[1:]):
        paths = best[:,None]-penalty
        if allowed is not None:
            paths[~allowed[index]] = -np.inf
        history.append(paths.argmax(0))
        best = row+paths.max(0)
    result = [best.argmax()]
    for previous in reversed(history):
        result.append(previous[result[-1]])
    return np.array(result[::-1])


def constrained(gains,levels,valid):
    """選んだ経路上の遷移だけ調べ、成立しない遷移を外して再選択する。"""
    allowed = np.ones((len(gains)-1,len(levels),len(levels)),bool)
    tested = np.zeros_like(allowed)
    tested[:,0,0] = True
    while True:
        path = choose(gains,levels,allowed)
        changed = False
        for i,(a,b) in enumerate(zip(path,path[1:])):
            if tested[i,a,b]:
                continue
            tested[i,a,b] = True
            if not valid(i,a,b):
                allowed[i,a,b] = False
                changed = True
        if not changed:
            return path,int((~allowed).sum())
