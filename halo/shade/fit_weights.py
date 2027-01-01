"""衣装スキニング重みの平滑化(numpy / scipyのみ)。"""
import numpy as np
from scipy import sparse

MAX_INFLUENCES = 4


def _integers(values, name):
    array = np.asarray(values)
    if array.dtype.kind not in "iu":
        raise ValueError(f"{name} は整数配列が必要です")
    return array


def _adjacency(tri, count):
    """自己辺と重複を除いた、値が1の対称隣接行列(CSR)。"""
    a = tri.ravel()
    b = tri[:, [1, 2, 0]].ravel()
    keep = a != b
    a, b = a[keep], b[keep]
    graph = sparse.coo_matrix(
        (np.ones(2 * len(a)), (np.r_[a, b], np.r_[b, a])),
        shape=(count, count),
    ).tocsr()  # 重複辺はここで合算される
    graph.data[:] = 1.0
    return graph


def _limit_and_normalize(w):
    """各行の上位4本(同率は小さい列番号)だけを残し、合計を1にする。"""
    order = np.argsort(-w, axis=1, kind="stable")
    np.put_along_axis(w, order[:, MAX_INFLUENCES:], 0.0, axis=1)
    total = w.sum(axis=1, keepdims=True)
    if np.any(total <= 0):
        raise ValueError("合計がゼロの重み行があります")
    return w / total


def smooth(weights, tri, steps=1, amount=0.5, weld=None):
    """重みNxBを三角形Mx3の隣接平均へ平滑化し、新しいfloat64配列を返す。

    各stepで全点を同時に w += amount * (隣の平均 - w) と更新する。
    weldはN個の整数ID。同じIDの点を平均統合して処理し、元の点順に戻す。
    IDは添字ではないため、負値や飛び番も使える。入力は変更しない。
    孤立点は平滑化せず、最後の4本制限と正規化だけを行う。
    不正な入力はValueError。
    """
    source = np.asarray(weights)
    if source.dtype.kind not in "fiu" or source.ndim != 2 or 0 in source.shape:
        raise ValueError("weights は空でない実数のNxB配列が必要です")
    w = np.array(source, dtype=np.float64)
    if not np.isfinite(w).all() or np.any(w < 0):
        raise ValueError("weights は有限かつ0以上が必要です")
    if np.any(w.max(axis=1) == 0):
        raise ValueError("weights にゼロ行があります")
    with np.errstate(over="ignore"):
        if not np.isfinite(w.sum()):
            raise ValueError("weights の合計が大きすぎます")

    count = len(w)
    tri = _integers(tri, "tri")
    if tri.ndim != 2 or tri.shape[1] != 3:
        raise ValueError("tri はMx3が必要です")
    if tri.size and (tri.min() < 0 or tri.max() >= count):
        raise ValueError("tri の添字が範囲外です")
    tri = tri.astype(np.int64)

    if (isinstance(steps, (bool, np.bool_))
            or not isinstance(steps, (int, np.integer)) or steps < 0):
        raise ValueError("steps は0以上の整数が必要です")
    if (not isinstance(amount, (int, float, np.integer, np.floating))
            or not 0 <= amount <= 1):
        raise ValueError("amount は0から1の実数が必要です")
    amount = float(amount)

    inverse = None
    if weld is not None:
        weld = _integers(weld, "weld")
        if weld.shape != (count,):
            raise ValueError("weld は長さNの1次元配列が必要です")
        _, inverse, sizes = np.unique(
            weld, return_inverse=True, return_counts=True)
        merge = sparse.csr_matrix(
            (np.ones(count), (inverse, np.arange(count))),
            shape=(len(sizes), count))
        w = (merge @ w) / sizes[:, None]
        tri = inverse[tri]

    if steps and amount:
        graph = _adjacency(tri, len(w))
        degree = np.diff(graph.indptr)
        linked = degree > 0
        graph = graph[linked]
        degree = degree[linked, None]
        for _ in range(steps if linked.any() else 0):
            mean = (graph @ w) / degree
            w[linked] = (1.0 - amount) * w[linked] + amount * mean

    w = _limit_and_normalize(w)
    return w if inverse is None else w[inverse]
