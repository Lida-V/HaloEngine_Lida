# Copyright (c) 2026 Lida
"""制作時の全ウェイトを読み、出力先の本数に合わせた別配列を作る。"""
import numpy as np

MIN_WEIGHT = 1e-3


def output_skin(part,bones):
    fitted = getattr(part,"fitted_skin",None)
    return fitted if fitted is not None else skin_weights(part.W,bones,len(part.V))


def weight_loss(w, k=4):
    """出力時の正規化の前に落ちる重みの割合。行は頂点、列は骨。"""
    w = np.asarray(w,float)
    if w.ndim!=2 or k<1 or not np.isfinite(w).all() or np.any(w<0):
        raise ValueError("重みは頂点×骨の非負の有限値、本数は1以上です")
    total = w.sum(1)
    # 残す重みと元の差を取らず、捨てる側を直接足す。上限0でも丸めで止まらない。
    removed = np.sort(w,axis=1)
    top = removed[:,-k:]
    top[top>=MIN_WEIGHT] = 0
    return np.divide(removed.sum(1),total,out=np.zeros_like(total),where=total>0)

def _packed(columns, names, bones, count):
    """骨順のまま有効な列を各行の左へ寄せる。重みがほぼ0の大きな行列を並べ替えずに済む。"""
    dtype = np.result_type(*columns)
    active, used = [], np.zeros(count, np.intp)
    for name, col in zip(names, columns):
        w = col.astype(dtype, copy=False).astype(float, copy=False)
        if not np.isfinite(w).all():
            raise ValueError("頂点数と骨の重み、または有限値を確認してください")
        i = np.flatnonzero(w >= MIN_WEIGHT)
        if len(i):
            active.append((name, i, w[i]))
            used[i] += 1
    width = int(used.max())
    w = np.zeros((count, width))
    indices = np.zeros(w.shape, np.int64)
    used.fill(0)
    for name, i, v in active:
        j = used[i]
        w[i, j] = v
        indices[i, j] = bones[name]
        used[i] += 1
    return w, indices


def skin_weights(weights, bones, count, k=4):
    if k < 1:
        raise ValueError("骨の本数は1以上です")
    joints = np.zeros((count, k), np.int64)
    values = np.zeros((count, k), float)
    if not weights:
        return joints, values
    names = list(weights)
    columns = [np.asarray(weights[n]) for n in names]
    if any(x.shape != (count,) for x in columns):
        raise ValueError("頂点数と骨の重み、または有限値を確認してください")
    if len(names) >= 8 and count >= 128:
        w, indices = _packed(columns, names, bones, count)
        if not w.shape[1]: return joints, values
    else:
        w = np.stack(columns, axis=1).astype(float, copy=False)
        if not np.isfinite(w).all():
            raise ValueError("頂点数と骨の重み、または有限値を確認してください")
        w[w < MIN_WEIGHT] = 0
        keep = np.flatnonzero(w.any(axis=0))
        if not len(keep): return joints, values
        w = w[:, keep]
        indices = np.asarray([bones[names[i]] for i in keep], dtype=np.int64)
    # 同率は入力順。選出後に正規化し、同率の5本目以降を合計に含めない。
    order = np.argsort(-w, axis=1, kind="stable")[:, :k]
    cols = order.shape[1]
    values[:, :cols] = np.take_along_axis(w, order, axis=1)
    joints[:, :cols] = indices[order] if indices.ndim == 1 else np.take_along_axis(indices, order, axis=1)
    joints[values == 0] = 0
    total = values.sum(axis=1, keepdims=True)
    np.divide(values, total, out=values, where=total > 0)
    return joints, values
