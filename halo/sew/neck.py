# Copyright (c) 2026 Lida
"""首を囲う短い襟。布の表裏と、その上の縁に、同じ空間でならした骨の重みを渡す。"""
import numpy as np


def _field(part, rig):
    if not {"Neck", "Head"} <= rig.i.keys() or not {"Neck", "Head"} <= part.W.keys():
        return
    o, h = (rig.H[rig.i[k]] for k in ("Neck", "Head"))
    length = np.linalg.norm(h - o)
    if length < 1e-6 or not len(part.V): return
    # 胸まで続く胴着、片側の飾り、肩を覆う布には適用しない。
    v = (part.V - o) / length
    if (v[:, 2].min() < -.5 or v[:, 2].max() > 1.1 or v[:, 2].max() < .35
            or np.linalg.norm(v[:, :2], axis=1).max() > 1.2
            or not ((v[:, :2].min(0) < 0) & (v[:, :2].max(0) > 0)).all()):
        return
    # 上腕のひねりにはつられず、肩の持ち上がりにはついて行く。
    weights = dict(part.W)
    if "UpperChest" not in weights: return
    for side in "LR":
        shoulder = "Shoulder." + side
        if shoulder not in weights: continue
        for name in part.W:
            if name.startswith("UpperArm") and name.endswith("." + side):
                weights[shoulder] = weights[shoulder] + weights.pop(name)
        # 平均で肩の山が低くなる分を、胸に残った重みの範囲で補う。
        extra = np.minimum(weights["UpperChest"], .3 * weights[shoulder])
        weights["UpperChest"] = weights["UpperChest"] - extra
        weights[shoulder] = weights[shoulder] + extra
    if weights.keys() - {"Head", "Neck", "UpperChest", "Chest", "Shoulder.L", "Shoulder.R"}: return
    from scipy.spatial import cKDTree
    # 縫い目の重複点や細かい絵柄の頂点数に引かれないよう、小区画ごとに平均。
    # 首の長さに比例させる。広すぎると前屈時に縁が肌に沈む。
    width = .12 * length
    cell = np.floor(v / .04).astype(int)
    _, group, count = np.unique(cell, axis=0, return_inverse=True, return_counts=True)
    data = np.column_stack((part.V, *weights.values()))
    avg = np.zeros((len(count), data.shape[1]))
    np.add.at(avg, group.ravel(), data)
    avg /= count[:, None]
    tree = cKDTree(avg[:, :3])
    def sample(points):
        values = np.empty((len(points), len(weights)))
        for i in range(0, len(points), 512):
            x = points[i:i+512]
            a = cKDTree(x).sparse_distance_matrix(tree, width * 5, output_type="coo_matrix").tocsr()
            a.data = np.exp(-.5 * (a.data / width) ** 2)
            values[i:i+len(x)] = a @ avg[:, 3:]
        total = values.sum(1, keepdims=True)
        if len(values) and np.all(total > 0):
            from ..edit import four
            w = four(dict(zip(weights, values.T)))
            total = sum(w.values())
            return {k: v / total for k, v in w.items()}
    return sample


def bind(base, name, trim):
    if name not in base.parts: return
    parts = [base.parts[n] for n in (name, *trim) if n in base.parts]
    if any(k.startswith("Pose.") for p in parts for k in p.keys): return
    sample = _field(parts[0], base.rig)
    if sample is None: return
    for p in parts:
        weights = sample(p.V)
        if weights is not None: p.W = weights
