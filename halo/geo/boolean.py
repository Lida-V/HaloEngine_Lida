"""造形の途中の閉じた Poly 同士で使う。入力面の番号で材質と選択名を戻す。"""
import numpy as np
from . import backend
from ..core.geom import tris


def combine(left, right, mode="difference"):
    lib = backend("manifold3d")
    try:
        return _operate(left, right, mode, lib)
    except lib.ManifoldError as e:
        raise ValueError(f"閉じた立体同士の演算に失敗しました（{e}）") from e


def _operate(left, right, mode, lib):
    from ..poly import Poly

    def solid(s, offset):
        if s is None or not s.F or not np.isfinite(s.V).all():
            raise ValueError("両側に有限な頂点と面が必要です")
        t, f = tris(s.F)
        if not len(t) or t.min()<0 or t.max()>=len(s.V):
            raise ValueError("面の頂点番号が不正です")
        obj = lib.Manifold(lib.Mesh64(np.ascontiguousarray(s.V, np.float64),
                         t.astype(np.uint64), face_id=(f+offset).astype(np.uint64)))
        if obj.status()!=lib.Error.NoError or obj.is_empty() or obj.volume()<=0:
            raise ValueError(f"外向きの閉じた立体が必要です（{obj.status()}）")
        return obj

    a, b = solid(left,0), solid(right,len(left.F))
    if mode=="difference":
        result = a-b
    elif mode=="union":
        result = a+b
    elif mode=="intersection":
        result = a^b
    else:
        raise ValueError("mode は difference / union / intersection です")
    if result.status()!=lib.Error.NoError or result.is_empty() or result.volume()<=0:
        raise ValueError(f"演算結果が空または不正です（{result.status()}）")
    mesh = result.to_mesh64()
    ids = mesh.face_id
    out = Poly(mesh.vert_properties[:,:3].copy(), mesh.tri_verts)
    names, mats = left.g+right.g, left.m+right.m
    if len(ids)!=len(out.F) or ids.max()>=len(mats):
        raise ValueError("入力面との対応を復元できません")
    out.g = [names[i] for i in ids]
    out.m = [mats[i] for i in ids]
    return out
