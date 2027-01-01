# Copyright (c) 2026 Lida
"""肌の揺れを服へ写す。いちばん近い面だけから写すと、胸の下のように肌が折れ込む所で隣どうしの行き先が分かれ、布が裂ける。
静止時に近い肌の点を距離でなめらかに平均し、肌から離れた布ほど弱める。同じ対応を全コマで使う。"""
import re

import numpy as np
from scipy.sparse import csr_matrix
from scipy.spatial import cKDTree

STILL = ("Head", "Hand", "Foot")          # この骨と先に付く肌は、目・手袋・靴とずれるので動かさない
LOOSE = re.compile(r"hair|eye|face|brow|lash|mouth|羽|wing", re.I)


def ease(x):
    x = np.clip(x, 0, 1)
    return x*x*(3-2*x)


def field(skin, cloth, sigma=.016, count=48, near=.03, far=.09, cell=.006):
    """静止時の肌の点 → 布の点の重み（疎行列）。sigma は平均する広さ、near〜far で弱めて 0 にする（m）。"""
    skin, cloth = np.asarray(skin, float), np.asarray(cloth, float)
    if len(skin) < 3 or not len(cloth) or not 0 <= near < far or sigma <= 0:
        raise ValueError("服の追従に使う点と距離を確認してください")
    # 点の細かい所に引かれないよう、同じ間隔に間引いてから平均する。
    keep = np.unique(np.round(skin/cell).astype(np.int64), axis=0, return_index=True)[1]
    k = min(count, len(keep))
    d, i = cKDTree(skin[keep]).query(cloth, k=k)
    d, i = d.reshape(len(cloth), k), i.reshape(len(cloth), k)
    w = np.exp(-.5*(d*d-d[:, :1]**2)/sigma**2)
    if k < len(keep):
        # 数え始めと終わりで重みが急に変わらないよう、いちばん遠い点を 0 にそろえる。
        last = np.maximum(d[:, -1:], 1e-9)
        w *= np.clip((last-d)/(last*.35), 0, 1)
        flat = w.sum(1) < 1e-9
        w[flat] = 1.
    w /= w.sum(1, keepdims=True)
    w *= 1-ease((d[:, :1]-near)/(far-near))
    return csr_matrix((w.ravel(), (np.repeat(np.arange(len(cloth)), k), keep[i].ravel())), shape=(len(cloth), len(skin)))


def worn(surfaces, skin, mobility, scale, make, limit=.03):
    """動く肌の近くにある服の部品名。髪・顔・羽は自分の動きを持つので選ばない。"""
    tree = cKDTree(skin.rest[mobility > .05])
    names = []
    for name, q in surfaces.items():
        if name != skin.name and q.weights is not None and not LOOSE.search(name):
            if (tree.query(make(q, scale).rest, distance_upper_bound=limit)[0] < limit).mean() > .02:
                names.append(name)
    return names


def edges(faces):
    return np.unique(np.sort(faces[:, [0, 1, 1, 2, 2, 0]].reshape(-1, 2), axis=1), axis=0)


def stretch(rest, pairs, move, short=.0015):
    """辺の伸び（元の長さとの比）の99.9%点。ごく短い辺は除く。"""
    a, b = pairs.T
    size = np.linalg.norm(rest[a]-rest[b], axis=1)
    use = size > short
    if not use.any():
        return 1.
    a, b = a[use], b[use]
    return float(np.percentile(np.linalg.norm(rest[a]+move[a]-rest[b]-move[b], axis=1)/size[use], 99.9))


def movable(rig, weights, names=STILL):
    """顔・手・足の先を 0、ほかを 1 とする肌の点ごとの割合。骨の重みで境をなめらかにする。"""
    up = list(rig.p)
    fixed = set()
    for i in range(len(up)):
        j = i
        while j >= 0:
            if any(rig.names[j].split(".")[0] == n for n in names):
                fixed.add(i)
                break
            j = up[j]
    if not fixed:
        return np.ones(weights.shape[0])
    return 1-np.clip(np.asarray(weights[:, sorted(fixed)].sum(axis=1)).ravel(), 0, 1)
