# Copyright (c) 2026 Lida
"""自作モデルの設計から、骨を持たない背景の部品を作る。"""
from copy import deepcopy
from pathlib import Path
import numpy as np
from ..core.geom import ROOT
from ..spec import SpecError
from .mesh import rotz


ASSET_ALIASES = {
    # English aliases
    "lantern.json": "ランタン.json",
    "treasure_chest.json": "宝箱.json",
    "carved_sword.json": "彫りの剣.json",
    "carved_capital.json": "彫りの柱頭.json",
    "carved_pauldron.json": "彫りの肩当て.json",
    "gear.json": "歯車.json",
    "water_lily.json": "睡蓮.json",
    "stone_pillar.json": "石柱.json",
    "longsword.json": "長剣.json",
    # Simplified Chinese aliases
    "灯笼.json": "ランタン.json",
    "宝箱.json": "宝箱.json",
    "雕纹剑.json": "彫りの剣.json",
    "雕纹柱头.json": "彫りの柱頭.json",
    "雕纹护肩.json": "彫りの肩当て.json",
    "齿轮.json": "歯車.json",
    "睡莲.json": "睡蓮.json",
    "石柱.json": "石柱.json",
    "长剑.json": "長剣.json",
}


def asset_path(name, folder):
    """読み込みとキャッシュで同じファイルを選ぶ。"""
    if not isinstance(name, str) or not name.strip() or "\0" in name:
        raise SpecError(
            "world.items（asset）.file: モデルの JSON または GLB のパスが必要です / "
            "Model JSON or GLB path required / 需要模型 JSON 或 GLB 路径"
        )
    path = Path(name)
    if path.is_absolute():
        if path.is_file():
            return path
        alias = ASSET_ALIASES.get(path.name.lower())
        if alias:
            alt = path.with_name(alias)
            if alt.is_file():
                return alt
        return path
    candidates = [Path(folder or ".") / path, ROOT / path]
    alias = ASSET_ALIASES.get(path.name.lower())
    if alias:
        alt = path.with_name(alias)
        candidates.extend([Path(folder or ".") / alt, ROOT / alt])
    return next((p for p in candidates if p.is_file()), path)


def load(path, height, tint):
    """全部品を一緒に接地し、既存の GLB 配置と同じ基準で大きさを決める。"""
    from .. import poly
    from ..core.render import ROLE
    try:
        parts = poly.build(path)
        if not parts:
            raise ValueError("parts に部品がありません")
        for p in parts:
            if not len(p.T) or not np.isfinite(p.V).all() or not np.isfinite(p.N).all():
                raise ValueError(f"{p.name}: 面・頂点・法線を確認してください")
            if p.mat.min() < 0 or p.mat.max() >= len(p.mats):
                raise ValueError(f"{p.name}: 面の材質番号が範囲外です")
            for m in p.mats:
                if m.role not in ROLE:
                    raise ValueError(f"{p.name}: 材質の役割 {m.role} は使えません")
                m.world = True
                if m.role != "flat" and not m.emit:
                    m.color = np.asarray(m.color) * tint
        V = np.concatenate([p.V for p in parts])
        lo, hi = V.min(0), V.max(0)
        if height and hi[2] - lo[2] < 1e-10:
            raise ValueError("高さのない形に height は指定できません")
        origin = (lo + hi) * .5
        origin[2] = lo[2]
        scale = height / (hi[2] - lo[2]) if height else 1.
        for p in parts:
            p.V = (p.V - origin) * scale
        radius = max(np.hypot(p.V[:, 0], p.V[:, 1]).max() for p in parts)
        return parts, float(radius)
    except (OSError, ValueError, TypeError, KeyError, IndexError, AttributeError, ArithmeticError) as exc:
        raise SpecError(f"world.items（asset）.file: {path.name} の組み立てに失敗しました。{exc}") from exc


def place(parts, index, xyz, turn, scale, edits=None):
    """複製後に位置だけでなく陰影用の法線も回す。面・四角・色・材質は保持する。"""
    from . import shape_edit

    rotation = rotz(turn).T
    placed = deepcopy(parts, {id(a): a for p in parts for m in p.mats for a in (m.texture, m.normal, m.orm) if a is not None})      # 画像は、何個置いても1枚を分け合う
    if edits:
        placed = shape_edit.apply_parts(placed, edits)
    for i, p in enumerate(placed):
        p.name = f"world.model.{index}.{i}.{p.name}"
        if p.solid_xyz is None and any(m.solid for m in p.mats):
            p.solid_xyz = p.V.astype(np.float32)
        p.V = (p.V @ rotation) * scale + xyz
        p.N = p.N @ rotation
        yield p
