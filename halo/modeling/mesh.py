# Copyright (c) 2026 Lida
"""面を周回順で持つ。取り込み時に実際の三角形番号を記録し、対角線を辺に数えない。"""
from functools import cached_property
import numpy as np


def triangle_edges(t, *, inverse=False):
    """三角形から向きなしの辺を作る。逆引きは各面の01・12・20順。"""
    sides = t[:,[[0,1],[1,2],[2,0]]].reshape(-1,2)
    return np.unique(np.sort(sides,axis=1),axis=0,return_inverse=inverse)


def _oriented(a, b, c):
    # 開始位置だけをそろえ、裏返しを区別する。
    if b < a and b < c:
        return b, c, a
    if c < a and c < b:
        return c, a, b
    return a, b, c


def _fan(face):
    for i in range(1, len(face) - 1):
        yield face[0], face[i], face[i + 1]


class Mesh:
    """1回の編集の入力。頂点番号は入力のまま、面番号はこの版の中で有効。"""
    def __init__(self, vertices, faces, materials=None):
        self.vertices = np.array(vertices, dtype=float, copy=True).reshape(-1, 3)
        self.faces = tuple(tuple(map(int, f)) for f in faces)
        for f in self.faces:
            if len(f) < 3 or min(f) < 0 or max(f) >= len(self.vertices):
                raise ValueError(f"面の頂点番号が不正です {f}")
        self.materials = (np.zeros(len(self.faces), dtype=np.int64) if materials is None
                          else np.array(materials, dtype=np.int64, copy=True))
        if self.materials.shape != (len(self.faces),):
            raise ValueError("材質番号は面ごとに1個必要です")
        self.materials.flags.writeable = self.vertices.flags.writeable = False

    @cached_property
    def edges(self):
        """向きなしの辺 → (面番号、始点の角番号) の列。境界や三面以上の辺も残す。"""
        edges = {}
        for i, face in enumerate(self.faces):
            for j, a in enumerate(face):
                b = face[(j + 1) % len(face)]
                edges.setdefault((min(a, b), max(a, b)), []).append((i, j))
        return {k: tuple(v) for k, v in edges.items()}

    def adjacent(self, i):
        f = self.faces[i]
        return sorted({j for a, b in zip(f, f[1:] + f[:1])
                       for j, _ in self.edges[min(a, b), max(a, b)] if j != i})

    def triangulate(self):
        """多角形を三角形分割する。凸面は従来の扇形順を維持し、凹面は耳切り法を使う。"""
        from .triangulate import triangulate_polygon
        t = [tri for f in self.faces for tri in triangulate_polygon(self.vertices, f)]
        src = np.repeat(np.arange(len(self.faces)), np.array([len(f) - 2 for f in self.faces], dtype=int))
        return np.asarray(t, dtype=np.int64).reshape(-1, 3), src

    @classmethod
    def read(cls, vertices, triangles, materials, polygons=None):
        """既存網目 → (制作網目、各面を構成する入力三角形の番号)。
        元面の証拠が不十分ならその部分は元の三角形で残す。
        """
        tri = np.asarray(triangles, dtype=np.int64).reshape(-1, 3).tolist()
        mat = np.asarray(materials)
        if len(mat) != len(tri):
            raise ValueError("三角形と材質の個数が違います")
        groups = {}
        used = set()
        if polygons is not None:
            from .triangulate import triangulate_polygon
            verts_arr = None
            lookup = {}
            for i, t in enumerate(tri):
                k = _oriented(*t)
                lookup[k] = i if k not in lookup else None  # 重複していて一意に決まらない
            for row in polygons:
                f = tuple(int(v) for v in row if v >= 0)
                if len(f) < 4 or len(set(f)) != len(f):
                    continue
                if len(f) == 4:
                    # 四角面は対角線が逆の場合もある。開始点の回転だけを許す。
                    candidates = ((h, _fan(h)) for h in (f, f[1:] + f[:1]))
                else:
                    def _ngon_candidates(face):
                        yield face, _fan(face)
                        nonlocal verts_arr
                        if verts_arr is None:
                            verts_arr = np.asarray(vertices, dtype=float)
                        try:
                            yield face, triangulate_polygon(verts_arr, face)
                        except ValueError:
                            return
                    candidates = _ngon_candidates(f)
                for h, tris_iter in candidates:
                    ids = tuple(lookup.get(_oriented(*t)) for t in tris_iter)
                    if None in ids or used.intersection(ids):
                        continue
                    if any(mat[a] != mat[ids[0]] for a in ids[1:]):
                        continue
                    groups[min(ids)] = (h, ids)
                    used.update(ids)
                    break
        faces, refs = [], []
        for i, t in enumerate(tri):
            if i in groups:
                f, indices = groups[i]
            elif i not in used:
                f, indices = t, (i,)
            else:
                continue
            faces.append(f)
            refs.append(indices)
        return cls(vertices, faces, mat[[r[0] for r in refs]]), tuple(refs)

    def polygons(self):
        return pack_faces(self.faces)


def pack_faces(faces):
    """三角・四角混在時の互換表。多角面の角を切り捨てない。"""
    if any(len(f) > 4 for f in faces):
        return [list(f) for f in faces]
    out = np.full((len(faces), 4), -1, np.int64)
    for i, f in enumerate(faces):
        out[i, :len(f)] = f
    return out
