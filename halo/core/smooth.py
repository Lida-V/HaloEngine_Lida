# Copyright (c) 2026 Lida
"""動く網目の、なめらかな向き（法線）を毎コマ計算する。値は geom.normals と1ビットも違わない。

geom.normals は、面の外積を点ごとに足す所を1つの処理で行う。複数人の映像では、相手役の全部の面をコマごとに
計算し直すので、描画の時間の大半になっていた。ここでは足す順番を最初に1度だけ表にして、部品どうしを並べて計算する。
足す順番が同じなので、丸めの誤差まで同じになる"""
import numpy as np
from scipy.sparse import csr_matrix

from .geom import unit


class Smooth:
    """T 面、g 同じ位置とみなす点の番号（weld）"""
    def __init__(self, T, g):
        self.T = np.asarray(T)
        self.g = np.arange(int(self.T.max(initial=-1))+1) if g is None else np.asarray(g)
        count = int(self.g.max(initial=-1))+1
        at = self.g[self.T.T].ravel()
        start = np.r_[0, np.cumsum(np.bincount(at, minlength=count))]
        face = np.argsort(at, kind="stable") % max(1, len(self.T))          # 点ごとに、もとの足し算と同じ順
        self.sum = csr_matrix((np.ones(len(face)), face, start), shape=(count, len(self.T)))
        self.sum.has_sorted_indices = True                                  # 並べ替えられると足す順が変わるので、印だけ付ける
        self.flat = np.array_equal(self.g, np.arange(count))

    def __call__(self, V):
        a, b, c = (V.take(self.T[:, k], axis=0) for k in range(3))
        b -= a
        c -= a
        n = np.empty_like(a)
        for k in range(3):                                                  # np.cross と同じ順の掛け算と引き算
            i, j = (k+1) % 3, (k+2) % 3
            np.multiply(b[:, i], c[:, j], out=n[:, k])
            n[:, k] -= b[:, j]*c[:, i]
        N = unit(self.sum @ n.astype(np.float64))
        return N if self.flat else N[self.g]
