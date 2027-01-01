# Copyright (c) 2026 Lida
"""直接配置 GLB を自作モデル（world.model.*）と同等の独立 Part として配置する。"""
from __future__ import annotations

from copy import copy
from pathlib import Path
import re
import numpy as np
from ..core.geom import Part
from .mesh import rotz

DEFAULT_EMIT = ("glow", "glass", "crystal", "firefly")


def _stem(file_name: str) -> str:
    """部品名末尾に使う安全なファイル stem を返す。"""
    raw = Path(file_name).stem if file_name else "glb"
    cleaned = re.sub(r"[^\w.-]+", "_", raw).strip("._-")
    return cleaned or "glb"


def place_glb(
    mesh,
    index: int,
    xyz,
    turn: float,
    scale: float,
    *,
    file: str = "",
    edits=None,
    tint=None,
    mats=None,
    emit=DEFAULT_EMIT,
) -> Part:
    """_asset() が生成した共有 Mesh から、非破壊で独立した Part を作る。

    - 部品名: ``world.glb.<index>.0.<stem>``
    - UV・テクスチャ・頂点色・法線・材質・weld・ink・wind・solid_xyz を保持する。
    - 元の Mesh および Material オブジェクトは書き換えない。
    """
    from . import shape_edit

    grain_src = getattr(mesh, "grain_coords", None)
    tex_map = dict(getattr(mesh, "tex", {}))
    if mats:
        for k, v in mats.items():
            tex_map.setdefault(k, v)

    mesh.done()
    if edits:
        work = shape_edit.apply_mesh(mesh, edits)
        work.done()
    else:
        work = mesh

    if not len(work.V) or not len(work.T):
        raise ValueError(f"world.glb.{index}: 頂点または面が空です")

    missing = [name for name in work.names if name not in tex_map]
    if missing:
        raise ValueError(f"world.glb.{index}: 材質定義が見つかりません: {', '.join(missing)}")

    # 材質は共有テクスチャ配列を複製せず浅くコピーして独立化する。
    part_mats = [copy(tex_map[name]) for name in work.names]

    local_v = np.asarray(work.V, dtype=float).copy()
    tri = np.asarray(work.T, dtype=np.int64).copy()
    mat_ids = np.asarray(work.m, dtype=np.int64).copy()
    weld = np.asarray(work.G, dtype=np.int64).copy()
    ink = np.asarray(work.K, dtype=float).copy()
    uv = np.asarray(work.U, dtype=float).copy() if len(work.U) and work.U.any() else None
    wind = np.asarray(work.A, dtype=float).copy() if len(work.A) == len(local_v) and work.A.any() else None

    col = np.asarray(work.C, dtype=float).copy()
    if tint is not None:
        tint_arr = np.asarray(tint, dtype=float)
        own = np.array([name in emit for name in work.names], dtype=bool)
        if own.any():
            is_emit = np.zeros(len(local_v), dtype=bool)
            is_emit[tri[own[mat_ids]].ravel()] = True
            col = np.where(is_emit[:, None], col, col * tint_arr)
        else:
            col = col * tint_arr
    col = np.clip(col, 0.0, 6.0)

    # 編集後の局所座標で法線・立体材質座標を求めてから配置変換を適用する。
    local_n = work.normals()
    solid_xyz = None
    if grain_src is not None and len(grain_src) == len(local_v):
        solid_xyz = np.asarray(grain_src, dtype=np.float32).copy()
    elif any(m.solid is not None for m in part_mats):
        solid_xyz = local_v.astype(np.float32)

    rotation = rotz(turn).T
    world_v = (local_v @ rotation) * float(scale) + np.asarray(xyz, dtype=float)
    world_n = local_n @ rotation

    name = f"world.glb.{index}.0.{_stem(file)}"
    return Part(
        name,
        world_v,
        tri,
        part_mats,
        mat_ids,
        uv=uv,
        col=col,
        ink=ink,
        weld=weld,
        N=world_n,
        wind=wind,
        solid_xyz=solid_xyz,
    )
