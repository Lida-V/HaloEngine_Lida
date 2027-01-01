# Copyright (c) 2026 Lida
"""局所的な辺の分割。元の点を先頭に保ち、追加点の両親と面の出所を返す。"""
from dataclasses import dataclass
import numpy as np
from .mesh import Mesh, triangle_edges


@dataclass(frozen=True)
class Split:
    vertices: np.ndarray
    triangles: np.ndarray
    source: np.ndarray
    parents: np.ndarray
    polygons: object

    def interpolate(self, field):
        if field is None:
            return None
        a, b = self.parents.T
        x = np.asarray(field)
        if len(x) + len(a) != len(self.vertices):
            raise ValueError("分割前の頂点数と属性の長さが違います")
        return np.concatenate([x, x[a] * .5 + x[b] * .5])


def split_edges(vertices, triangles, materials, polygons, length, *, weld=None,
                protected=None, bands=None):
    """長さと高さ帯はm。変更がなければNone。帯は辺の中点で判定する。"""
    v, t = np.asarray(vertices, float), np.asarray(triangles, np.int64)
    n = len(v)
    g = np.arange(n) if weld is None else np.asarray(weld)
    unique, inv = triangle_edges(t,inverse=True)
    cut = np.linalg.norm(v[unique[:, 0]] - v[unique[:, 1]], axis=1) > length
    if protected is not None:
        cut &= ~np.asarray(protected, bool)[unique].any(axis=1)
    if bands is not None:
        height = v[unique, 2].mean(axis=1)
        inside = np.zeros(len(cut), bool)
        for low, high in bands:
            inside |= (height > low) & (height < high)
        cut &= inside
    if not cut.any():
        return None

    # 既存の体型編集と同じ丸み。縫い目は位置を共有し、UVは左右別に補間。
    normals = np.zeros((g.max() + 1, 3))
    fn = np.cross(v[t[:, 1]] - v[t[:, 0]], v[t[:, 2]] - v[t[:, 0]])
    for k in range(3):
        np.add.at(normals, g[t[:, k]], fn)
    normals = normals[g]
    normals /= np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1e-15)
    parents = unique[cut]
    a, b = parents.T
    e = v[b] - v[a]
    mid = (v[a] + v[b]) / 2 + ((e * normals[b]).sum(1)[:, None] * normals[b]
                                - (e * normals[a]).sum(1)[:, None] * normals[a]) / 8
    result = np.concatenate([v, mid])
    ids = np.full(len(unique), -1, int)
    ids[cut] = n + np.arange(len(a))
    m = ids[inv.reshape(-1, 3)]
    count = (m >= 0).sum(axis=1)
    untouched = np.flatnonzero(count == 0)
    new, src = [t[untouched]], [untouched]

    def add(i, *rows):
        for row in rows:
            new.append(np.stack(row, 1))
            src.append(i)

    i = np.flatnonzero(count == 3)
    a, b, c = t[i].T
    x, y, z = m[i].T
    add(i, (a, x, z), (x, b, y), (z, y, c), (x, y, z))
    for k in range(3):
        order = [k, (k + 1) % 3, (k + 2) % 3]
        i = np.flatnonzero((count == 1) & (m[:, k] >= 0))
        a, b, c = t[i][:, order].T
        x = m[i, k]
        add(i, (a, x, c), (x, b, c))
        i = np.flatnonzero((count == 2) & (m[:, k] < 0))
        a, b, c = t[i][:, order].T
        y, z = m[i][:, order[1:]].T
        add(i, (z, y, c))
        left = np.linalg.norm(result[a] - result[y], axis=1) <= np.linalg.norm(result[b] - result[z], axis=1)
        add(i[left], (a[left], b[left], y[left]), (a[left], y[left], z[left]))
        right = ~left
        add(i[right], (a[right], b[right], z[right]), (b[right], y[right], z[right]))

    out, source = np.concatenate(new), np.concatenate(src)
    kept = None
    if polygons is not None:
        # 元の三角がすべて残った面だけが復元できる。細分した部分の対角線は推定しない。
        mesh, _ = Mesh.read(result, out, np.asarray(materials)[source], polygons)
        kept = mesh.polygons()
    return Split(result, out, source, parents, kept)
