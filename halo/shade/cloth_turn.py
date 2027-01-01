"""リダの通常操作・通信対戦用。揺れの解を渡す直前に隣り合う列の向きを近づける。"""

import numpy as np
from scipy.spatial.transform import Rotation


def _kernel(steps=38):
    """16列を一周する隣接平均を、起動時に一度だけ合成する。"""
    k = np.eye(16)
    for _ in range(steps):
        k += 0.45 * (0.5 * (np.roll(k, 1, axis=0) + np.roll(k, -1, axis=0)) - k)
    return k


def blend(follow=(0.42,) * 4, steps=38):
    """列の平均と、上から4段それぞれの揺れと腰の配分を用意する。既定は従来と同じ値。"""
    f = np.asarray(follow, float)
    if f.shape != (4,) or not np.all((f >= 0.2) & (f < 1.0)):
        raise ValueError("揺れの配分は4段とも0.2以上1未満にしてください")
    if isinstance(steps, bool) or not isinstance(steps, int) or not 0 <= steps <= 400:
        raise ValueError("列の平均の回数は0から400の整数にしてください")
    f = np.tile(f, 16)
    # 1 - 0.42 の端数を除き、従来の 0.58 と同じ値にする。
    return _kernel(steps), f[:, None], np.round(1.0 - f, 12)


def spatial_blend(common=(0.30,) * 4, local=0.30, level=0.0, steps=105, bend=False):
    """起動時に一度だけ作る配分。返す形は既存の blend と同じ3要素。

    common: 一周16列に共通な回転を残す率（上から4段）。
    local:  列ごとの差に掛ける率。common の最小値以下。steps の平均も重なる。
    level:  4段の平均へ寄せる率。0は段の差をそのまま、1は段の差なし。
    bend:   真なら平均の代わりに直線へ寄せ、裾ほど大きく振れる一様なしなりを残す。
    """
    c = np.asarray(common, float)
    # blend と同じ範囲・回数の検査を使う。
    ring, follow, hip = blend(c, steps)
    if not 0 <= local <= c.min():
        raise ValueError("列の差の率は0以上、共通の率以下にしてください")
    if not 0 <= level <= 1:
        raise ValueError("段をそろえる率は0から1にしてください")
    mean = np.full((16, 16), 1 / 16)
    target = np.full((4, 4), 1 / 4)
    if bend:
        slope = np.arange(4) - 1.5
        target += np.outer(slope, slope) / (slope @ slope)
    vertical = (1 - level) * np.eye(4) + level * target
    kernel = np.kron(mean, vertical)
    # 率を掛ける前に割るので、列の差の最終的な率は全段で local になる。
    kernel += np.kron(ring - mean, (local / c)[:, None] * vertical)
    return kernel, follow, hip


# 一周に共通の振れを36%残し、段ごとのねじれを半分にする。
_CURRENT = spatial_blend((0.36,) * 4, level=0.5)
# 骨格から得る直交行列だけを変換する。旧版のSciPyでも同じ計算を使う。
try:
    Rotation.from_matrix(np.eye(3), assume_valid=True)
except TypeError:
    _OPTIONS = {}
else:
    _OPTIONS = {"assume_valid": True}


def directions(d, pelvis, mix=_CURRENT):
    """腰の向きを基準に、同じ半球にそろえた四元数でスカートだけを補正する。"""
    kernel, follow, hip = mix
    local = d.reshape(64, 3, 3) @ pelvis.T
    q = Rotation.from_matrix(local, **_OPTIONS).as_quat()
    # 180度の境界で軸が反転しても隣へ急な変化を伝えない。
    w = q[:, 3:4]
    q[:, :3] *= np.clip(6 * w, -1.0, 1.0)
    np.abs(w, out=w)
    mixed = (kernel @ q.reshape(len(kernel), -1)).reshape(64, 4) * follow
    mixed[:, 3] += hip
    return (Rotation.from_quat(mixed).as_matrix() @ pelvis).reshape(d.shape)


class Skirt:
    def __init__(self, rig, q):
        index = {int(q.K[i, j]): (i, j) for i, j in zip(*np.nonzero(q.ok))}
        self.hip = rig.i["Pelvis"]
        ids = []
        for row in range(16):
            parent = self.hip
            for joint in range(4):
                bone = rig.i.get(f"Skirt_スカート{row}_{joint}")
                if bone not in index or rig.p[bone] != parent:
                    raise ValueError("リダのスカートの16列と4段が必要です")
                ids.append(index[bone])
                parent = bone
        rows, cols = np.array(ids).T.reshape(2, 16, 4)
        self.indices = (rows, cols)

    def __call__(self, output, pose):
        output[self.indices] = directions(output[self.indices], pose[self.hip])
