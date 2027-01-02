import numpy as np


def join_parts(parts):
    """slabs of surf.skin -> points, triangles, speeds"""
    T, n = [], 0
    for p, t, _ in parts:
        T.append(t + n)
        n += len(p)
    return np.concatenate([p for p, _, _ in parts]), np.concatenate(T).astype(np.int32), np.concatenate([u for _, _, u in parts])
