"""リダの試着。骨格・揺れの計算後に、折り返しと身頃の重みを動作全体でそろえる。"""

from copy import copy

import numpy as np

from .cloth_relax import affine, relax


def fold(part):
    """第4段の表裏の中点を保って距離を最大1.5倍に広げる。単位は原寸m。"""
    if part.weld is None:
        raise ValueError("第4段の継ぎ目が必要です")
    _, first, inv = np.unique(part.weld, return_index=True, return_inverse=True)
    inv = inv.ravel()
    if not len(first) or len(first) % 2 or not np.array_equal(part.V[first][inv], part.V):
        raise ValueError("第4段の表裏の頂点が対応しません")
    outer, inner = np.split(part.V[first], 2)
    offset = outer - inner
    if np.max(np.linalg.norm(offset, axis=1)) > 0.002:
        raise ValueError("リダの第4段の厚みを確認してください")
    distance = np.linalg.norm(np.abs((outer + inner) * 0.5) - [0.041, 0.207, 0.432], axis=1)
    t = np.clip((0.080 - distance) / 0.025, 0.0, 1.0)
    delta = offset * (0.25 * t * t * (3 - 2 * t))[:, None]
    result = copy(part)
    result.V = np.vstack((outer + delta, inner - delta))[inv]
    result.N = None

    def normals(v):
        p = v[part.T]
        return np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0])

    ref = normals(part.V)
    # 細い面の向きと投影面積を保つ。表裏の対応点と継ぎ目を一緒に元へ戻す。
    for _ in range(10):
        bad = (normals(result.V) * ref).sum(1) < 0.7 * (ref * ref).sum(1)
        if not bad.any():
            return result
        n = len(outer)
        revert = np.isin(inv % n, inv[part.T[bad]] % n)
        result.V[revert] = part.V[revert]
    return part


def fit(items, frames):
    poses = [frames.pose(i) for i in range(frames.plan.F)]
    args = (frames.rig, frames.stage.scale, poses)
    out = dict(items)
    hem = affine(fold(items["段4"]), inner=0.046, outer=0.120, slope=0.0)
    out["段4"] = relax(hem, *args, 1.41, 5000.0, width=0.07, passes=3, quartic=0.0)
    out["前"] = relax(items["前"], *args, 1.50, 2500.0)
    out["段3"] = relax(items["段3"], *args, 1.55, 2500.0)
    return out
