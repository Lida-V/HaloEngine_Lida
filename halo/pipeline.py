# Copyright (c) 2026 Lida
"""単一 JSON レシピ統合パイプライン（D20 / ENG-30 拡張）。

1 つの JSON レシピから、以下を一気通貫で検証・実行する:
  1. 形状生成（arch.wall / arch.building / box / sphere / capsule / bowl / plane）
  2. UV 展開（halo.uv.unwrap）
  3. 材質生成・適用（shade.graph / paint / simple Material）
  4. 任意のハイ→ロー転送ベイク（halo.transfer: 遅延 import）
  5. 任意の剛体物理シミュレーション（RigidWorld: 静的 MeshCollider 自動構築＋CCD）
  6. Renderer 描画（正面・斜め・横・後ろ＋無地 clay＋物理連番ストリップ）

すべての不正入力（未知キー・欠損必須キー・負値・NaN/inf・不正参照）は
validate_recipe() で実行前に ValueError として拒否する。
"""
from __future__ import annotations

import copy
import json
import math
from pathlib import Path
import time
import numpy as np
from PIL import Image, ImageDraw

from . import arch
from . import paint as halo_paint
from . import spec as halo_spec
from . import uv as halo_uv
from .core.geom import Material, Part, lin, make
from .physics import (
    Body,
    Box,
    Capsule,
    DistanceJoint,
    MeshCollider,
    Plane,
    RigidWorld,
    Sphere,
    SpringJoint,
    apply_to_part,
    mat_to_quat,
    quat_from_axis_angle,
    quat_identity,
)
from .shade import graph as shade_graph

# ------------------------------------------------------------ 許可キー定義
_TOP_KEYS = {
    "name", "description", "seed", "materials", "parts",
    "uv", "transfer", "physics", "render",
}
_PART_KINDS = ("arch_wall", "building", "box", "sphere", "capsule", "bowl", "plane")
_MAT_KINDS = ("graph", "paint", "simple")
_VALID_ROLES = ("skin", "hair", "cloth", "metal", "world", "water", "flat")
_TRANSFER_MAPS = ("normal", "albedo", "height", "ao", "orm")

_PART_COMMON_KEYS = {"name", "kind", "material", "pos", "yaw", "rot", "uv", "paint", "color", "role"}
_PART_SPECIFIC_KEYS = {
    "arch_wall": {"width", "height", "thick", "openings", "frame", "glass", "arch_segs", "world", "frame_material", "glass_material"},
    "building": {"spec"},
    "box": {"half_extents", "size", "flat"},
    "sphere": {"radius", "seg", "ring"},
    "capsule": {"radius", "half_height", "seg", "ring"},
    "bowl": {"radius", "depth", "thick", "seg", "ring"},
    "plane": {"size", "z", "width", "depth"},
}
_UV_KEYS = {"target", "mode", "angle", "margin", "axis", "scale", "seams"}
_MAT_KEYS = {
    "graph": {"kind", "preset", "graph", "size", "seed", "name", "overrides"},
    "paint": {"kind", "part", "ops", "size", "bg", "rough", "metal", "ao", "role", "name", "dilate_px", "bake_ao_into_color", "seed"},
    "simple": {"kind", "color", "role", "rough", "metal", "alpha", "world", "ink", "name", "double", "shadow"},
}
_TRANSFER_KEYS = {"high", "low", "size", "max_dist", "maps", "ao_samples", "pad", "optional", "weights", "keys"}
_PHYSICS_KEYS = {
    "gravity", "dt", "seconds", "fps", "seed", "ccd", "ccd_ratio", "ccd_max_substeps",
    "velocity_iterations", "position_iterations", "slop", "sleep_enabled",
    "colliders", "bodies", "joints",
}
_COLLIDER_KEYS = {"part", "shape", "thickness", "friction", "restitution", "normal", "offset", "half_extents", "size", "pos", "rot", "name", "include_children"}
_PBODY_KEYS = {
    "name", "shape", "radius", "half_extents", "size", "half_height", "axis",
    "pos", "rot", "vel", "ang_vel", "mass", "restitution", "friction", "static_friction",
    "linear_damping", "angular_damping", "gravity_scale", "part", "material", "color", "role",
}
_JOINT_KEYS = {"type", "body_a", "body_b", "anchor_a", "anchor_b", "length", "rest_length", "stiffness", "damping"}
_RENDER_KEYS = {"preset", "clay_preset", "size", "ss", "yaw_list", "pitch", "dist", "target", "radius", "fov", "outline_mm", "strip_frames"}


# ------------------------------------------------------------ 基本検証ヘルパ
def _is_finite_num(v) -> bool:
    return isinstance(v, (int, float, np.integer, np.floating)) and not isinstance(v, bool) and math.isfinite(float(v))


def _check_num(v, where: str, *, lo: float | None = None, hi: float | None = None, strict_lo: bool = False) -> float:
    if not _is_finite_num(v):
        raise ValueError(f"{where} は有限な数値が必要です: {v!r}")
    f = float(v)
    if lo is not None:
        if (strict_lo and f <= lo) or (not strict_lo and f < lo):
            op = ">" if strict_lo else ">="
            raise ValueError(f"{where} は {op} {lo} が必要です: {f}")
    if hi is not None and f > hi:
        raise ValueError(f"{where} は <= {hi} が必要です: {f}")
    return f


def _check_int(v, where: str, *, lo: int | None = None, hi: int | None = None) -> int:
    if isinstance(v, bool) or not isinstance(v, (int, np.integer)):
        raise ValueError(f"{where} は整数が必要です: {v!r}")
    i = int(v)
    if lo is not None and i < lo:
        raise ValueError(f"{where} は {lo} 以上が必要です: {i}")
    if hi is not None and i > hi:
        raise ValueError(f"{where} は {hi} 以下が必要です: {i}")
    return i


def _check_vec(v, dim: int, where: str) -> np.ndarray:
    if not isinstance(v, (list, tuple, np.ndarray)) or len(v) != dim:
        raise ValueError(f"{where} は長さ {dim} の配列が必要です: {v!r}")
    out = np.empty(dim, dtype=np.float64)
    for k, x in enumerate(v):
        out[k] = _check_num(x, f"{where}[{k}]")
    return out


def _check_color(v, where: str) -> tuple[float, float, float]:
    if isinstance(v, str):
        if len(v) != 7 or not v.startswith("#"):
            raise ValueError(f"{where} は '#RRGGBB' または [r,g,b] が必要です: {v!r}")
        c = lin(v)
        return (float(c[0]), float(c[1]), float(c[2]))
    arr = _check_vec(v, 3, where)
    if np.any(arr < 0.0) or np.any(arr > 1.0):
        raise ValueError(f"{where} の RGB 値は [0, 1] が必要です: {v!r}")
    return (float(arr[0]), float(arr[1]), float(arr[2]))


def _check_unknown(obj: dict, allowed: set[str], where: str):
    unk = set(obj.keys()) - allowed
    if unk:
        raise ValueError(f"{where} に未知のキーがあります: {sorted(unk)}")


def _parse_rot_quat(rot, where: str) -> np.ndarray:
    if rot is None:
        return quat_identity()
    arr = np.asarray(rot, dtype=np.float64)
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"{where} に非有限値があります")
    if arr.shape == (4,):
        n = float(np.linalg.norm(arr))
        if n < 1e-12:
            raise ValueError(f"{where} の四元数ノルムが 0 です")
        return arr / n
    if arr.shape == (3, 3):
        return mat_to_quat(arr)
    raise ValueError(f"{where} は長さ 4 の四元数または (3,3) 行列が必要です: {arr.shape}")


def _load_recipe_dict(recipe) -> dict:
    if isinstance(recipe, (str, Path)):
        p = Path(recipe)
        if not p.is_file():
            raise ValueError(f"レシピファイルが見つかりません: {p}")
        try:
            data = json.loads(p.read_text(encoding="utf-8"))
        except json.JSONDecodeError as ex:
            raise ValueError(f"レシピ JSON の構文が不正です: {ex}") from ex
    elif isinstance(recipe, dict):
        data = copy.deepcopy(recipe)
    else:
        raise ValueError(f"レシピは dict または JSON ファイルパスが必要です: {type(recipe).__name__}")
    if not isinstance(data, dict):
        raise ValueError("レシピのトップレベルは JSON オブジェクトが必要です")
    return data


# ------------------------------------------------------------ 検証: validate_recipe
def validate_recipe(recipe) -> dict:
    """JSON レシピのスキーマ・値域・参照整合性を実行前に厳密検証する。

    不正な場合は明確な日本語メッセージ付きの ValueError を送出する。
    """
    data = _load_recipe_dict(recipe)
    _check_unknown(data, _TOP_KEYS, "recipe")

    if "name" in data and (not isinstance(data["name"], str) or not data["name"]):
        raise ValueError("recipe.name は空でない文字列が必要です")
    if "description" in data and not isinstance(data["description"], str):
        raise ValueError("recipe.description は文字列が必要です")
    if "seed" in data:
        _check_int(data["seed"], "recipe.seed")

    # parts（必須・1件以上）
    if "parts" not in data or not isinstance(data["parts"], list) or len(data["parts"]) == 0:
        raise ValueError("recipe.parts は 1 件以上の部品定義を含むリストが必要です")
    part_names: set[str] = set()
    for i, ps in enumerate(data["parts"]):
        where = f"parts[{i}]"
        if not isinstance(ps, dict):
            raise ValueError(f"{where} は辞書が必要です")
        nm = ps.get("name")
        if not isinstance(nm, str) or not nm:
            raise ValueError(f"{where}.name は空でない文字列が必要です")
        if nm in part_names:
            raise ValueError(f"{where}.name が重複しています: {nm!r}")
        kind = ps.get("kind")
        if kind not in _PART_KINDS:
            raise ValueError(f"{where}.kind が未対応です: {kind!r}（使用可能: {', '.join(_PART_KINDS)}）")
        _check_unknown(ps, _PART_COMMON_KEYS | _PART_SPECIFIC_KEYS[kind], f"{where} ({kind})")
        part_names.add(nm)

        if "pos" in ps:
            _check_vec(ps["pos"], 3, f"{where}.pos")
        if "yaw" in ps:
            _check_num(ps["yaw"], f"{where}.yaw")
        if "rot" in ps:
            _parse_rot_quat(ps["rot"], f"{where}.rot")
        if "color" in ps:
            _check_color(ps["color"], f"{where}.color")
        if "role" in ps and ps["role"] not in _VALID_ROLES:
            raise ValueError(f"{where}.role が不正です: {ps['role']!r}")
        if "uv" in ps:
            _validate_uv_entry(ps["uv"], f"{where}.uv", part_names=None)
        if "paint" in ps:
            halo_paint.validate_ops(ps["paint"])

        if kind == "arch_wall":
            _check_num(ps.get("width"), f"{where}.width", lo=0.0, strict_lo=True)
            _check_num(ps.get("height"), f"{where}.height", lo=0.0, strict_lo=True)
            _check_num(ps.get("thick"), f"{where}.thick", lo=0.0, strict_lo=True)
            if "arch_segs" in ps:
                _check_int(ps["arch_segs"], f"{where}.arch_segs", lo=4, hi=128)
            if "openings" in ps and not isinstance(ps["openings"], list):
                raise ValueError(f"{where}.openings はリストが必要です")
        elif kind == "building":
            if "spec" not in ps or not isinstance(ps["spec"], dict):
                raise ValueError(f"{where}.spec は建物設計辞書が必要です")
        elif kind == "box":
            if "half_extents" in ps:
                he = _check_vec(ps["half_extents"], 3, f"{where}.half_extents")
                if np.any(he <= 0.0):
                    raise ValueError(f"{where}.half_extents は全要素 > 0 が必要です")
            elif "size" in ps:
                sv = _check_vec(ps["size"], 3, f"{where}.size")
                if np.any(sv <= 0.0):
                    raise ValueError(f"{where}.size は全要素 > 0 が必要です")
            else:
                raise ValueError(f"{where} (box) には 'half_extents' または 'size' が必要です")
        elif kind == "sphere":
            _check_num(ps.get("radius"), f"{where}.radius", lo=0.0, strict_lo=True)
            if "seg" in ps:
                _check_int(ps["seg"], f"{where}.seg", lo=6, hi=128)
            if "ring" in ps:
                _check_int(ps["ring"], f"{where}.ring", lo=4, hi=128)
        elif kind == "capsule":
            _check_num(ps.get("radius"), f"{where}.radius", lo=0.0, strict_lo=True)
            _check_num(ps.get("half_height"), f"{where}.half_height", lo=0.0)
            if "seg" in ps:
                _check_int(ps["seg"], f"{where}.seg", lo=6, hi=128)
            if "ring" in ps:
                _check_int(ps["ring"], f"{where}.ring", lo=2, hi=64)
        elif kind == "bowl":
            _check_num(ps.get("radius"), f"{where}.radius", lo=0.0, strict_lo=True)
            _check_num(ps.get("depth"), f"{where}.depth", lo=0.0, strict_lo=True)
            _check_num(ps.get("thick", 0.04), f"{where}.thick", lo=0.0, strict_lo=True)
            if "seg" in ps:
                _check_int(ps["seg"], f"{where}.seg", lo=8, hi=128)
            if "ring" in ps:
                _check_int(ps["ring"], f"{where}.ring", lo=3, hi=64)
        elif kind == "plane":
            if "size" in ps:
                _check_num(ps["size"], f"{where}.size", lo=0.0, strict_lo=True)
            if "width" in ps:
                _check_num(ps["width"], f"{where}.width", lo=0.0, strict_lo=True)
            if "depth" in ps:
                _check_num(ps["depth"], f"{where}.depth", lo=0.0, strict_lo=True)
            if "z" in ps:
                _check_num(ps["z"], f"{where}.z")

    # materials
    mats = data.get("materials", {})
    if not isinstance(mats, dict):
        raise ValueError("recipe.materials は辞書が必要です")
    mat_names = set(mats.keys())
    for mname, ms in mats.items():
        where = f"materials.{mname}"
        if not isinstance(mname, str) or not mname:
            raise ValueError("materials のキーは空でない文字列が必要です")
        if not isinstance(ms, dict):
            raise ValueError(f"{where} は辞書が必要です")
        mk = ms.get("kind")
        if mk not in _MAT_KINDS:
            raise ValueError(f"{where}.kind が未対応です: {mk!r}（使用可能: {', '.join(_MAT_KINDS)}）")
        _check_unknown(ms, _MAT_KEYS[mk], f"{where} ({mk})")
        if mk == "graph":
            has_p = "preset" in ms
            has_g = "graph" in ms
            if has_p == has_g:
                raise ValueError(f"{where}: 'preset' と 'graph' のどちらか一方を指定してください")
            if has_p:
                if ms["preset"] not in shade_graph.PRESETS:
                    raise ValueError(f"{where}.preset が未定義です: {ms['preset']!r}（使用可能: {', '.join(shade_graph.PRESETS)}）")
            else:
                shade_graph.validate(ms["graph"])
            if "size" in ms:
                _check_int(ms["size"], f"{where}.size", lo=16, hi=2048)
            if "seed" in ms:
                _check_int(ms["seed"], f"{where}.seed")
            if "overrides" in ms and not isinstance(ms["overrides"], dict):
                raise ValueError(f"{where}.overrides は辞書が必要です")
        elif mk == "paint":
            if "part" in ms and ms["part"] not in part_names:
                raise ValueError(f"{where}.part が存在しない部品を参照しています: {ms['part']!r}")
            if "ops" not in ms:
                raise ValueError(f"{where}.ops が必要です")
            halo_paint.validate_ops(ms["ops"])
            if "size" in ms:
                _check_int(ms["size"], f"{where}.size", lo=32, hi=2048)
            if "bg" in ms:
                _check_color(ms["bg"], f"{where}.bg")
            if "rough" in ms:
                _check_num(ms["rough"], f"{where}.rough", lo=0.0, hi=1.0)
            if "metal" in ms:
                _check_num(ms["metal"], f"{where}.metal", lo=0.0, hi=1.0)
            if "ao" in ms:
                _check_num(ms["ao"], f"{where}.ao", lo=0.0, hi=1.0)
            if "role" in ms and ms["role"] not in _VALID_ROLES:
                raise ValueError(f"{where}.role が不正です: {ms['role']!r}")
        elif mk == "simple":
            if "color" in ms:
                _check_color(ms["color"], f"{where}.color")
            if "role" in ms and ms["role"] not in _VALID_ROLES:
                raise ValueError(f"{where}.role が不正です: {ms['role']!r}")
            if "rough" in ms and ms["rough"] is not None:
                _check_num(ms["rough"], f"{where}.rough", lo=0.0, hi=1.0)
            if "metal" in ms:
                _check_num(ms["metal"], f"{where}.metal", lo=0.0, hi=1.0)
            if "alpha" in ms:
                _check_num(ms["alpha"], f"{where}.alpha", lo=0.0, hi=1.0)
            if "ink" in ms:
                _check_num(ms["ink"], f"{where}.ink", lo=0.0)

    # parts の material 参照チェック
    for i, ps in enumerate(data["parts"]):
        for key in ("material", "frame_material", "glass_material"):
            if key in ps and ps[key] not in mat_names:
                raise ValueError(f"parts[{i}].{key} が未定義のマテリアルを参照しています: {ps[key]!r}")

    # uv ステップ
    if "uv" in data:
        uv_spec = data["uv"]
        if isinstance(uv_spec, dict):
            _validate_uv_entry(uv_spec, "recipe.uv", part_names=part_names)
        elif isinstance(uv_spec, list):
            for idx, entry in enumerate(uv_spec):
                _validate_uv_entry(entry, f"recipe.uv[{idx}]", part_names=part_names)
        else:
            raise ValueError("recipe.uv は dict または dict のリストが必要です")

    # transfer ステップ
    if "transfer" in data:
        tr_spec = data["transfer"]
        entries = [tr_spec] if isinstance(tr_spec, dict) else tr_spec
        if not isinstance(entries, list):
            raise ValueError("recipe.transfer は dict または list が必要です")
        for idx, te in enumerate(entries):
            where = f"recipe.transfer[{idx}]"
            if not isinstance(te, dict):
                raise ValueError(f"{where} は辞書が必要です")
            _check_unknown(te, _TRANSFER_KEYS, where)
            for key in ("high", "low"):
                if key not in te or te[key] not in part_names:
                    raise ValueError(f"{where}.{key} が存在しない部品を参照しています: {te.get(key)!r}")
            if "size" in te:
                _check_int(te["size"], f"{where}.size", lo=16, hi=2048)
            if "max_dist" in te and te["max_dist"] is not None:
                _check_num(te["max_dist"], f"{where}.max_dist", lo=0.0, strict_lo=True)
            if "ao_samples" in te:
                _check_int(te["ao_samples"], f"{where}.ao_samples", lo=1, hi=256)
            if "pad" in te:
                _check_int(te["pad"], f"{where}.pad", lo=0, hi=64)
            if "maps" in te:
                if not isinstance(te["maps"], list) or not te["maps"]:
                    raise ValueError(f"{where}.maps は空でないリストが必要です")
                for m in te["maps"]:
                    if m not in _TRANSFER_MAPS:
                        raise ValueError(f"{where}.maps に未知のマップ名があります: {m!r}")

    # physics ステップ
    if "physics" in data:
        _validate_physics(data["physics"], part_names, mat_names)

    # render 設定
    if "render" in data:
        rs = data["render"]
        if not isinstance(rs, dict):
            raise ValueError("recipe.render は辞書が必要です")
        _check_unknown(rs, _RENDER_KEYS, "recipe.render")
        if "size" in rs:
            sz = rs["size"]
            if not isinstance(sz, (list, tuple)) or len(sz) != 2:
                raise ValueError("render.size は [w, h] が必要です")
            _check_int(sz[0], "render.size[0]", lo=64, hi=4096)
            _check_int(sz[1], "render.size[1]", lo=64, hi=4096)
        if "ss" in rs:
            _check_int(rs["ss"], "render.ss", lo=1, hi=4)
        if "dist" in rs:
            _check_num(rs["dist"], "render.dist", lo=0.0, strict_lo=True)
        if "radius" in rs:
            _check_num(rs["radius"], "render.radius", lo=0.0, strict_lo=True)
        if "fov" in rs:
            _check_num(rs["fov"], "render.fov", lo=5.0, hi=120.0)
        if "pitch" in rs:
            _check_num(rs["pitch"], "render.pitch", lo=-89.0, hi=89.0)
        if "target" in rs:
            _check_vec(rs["target"], 3, "render.target")
        if "yaw_list" in rs:
            if not isinstance(rs["yaw_list"], list) or not rs["yaw_list"]:
                raise ValueError("render.yaw_list は空でないリストが必要です")
            for k, y in enumerate(rs["yaw_list"]):
                _check_num(y, f"render.yaw_list[{k}]")
        if "strip_frames" in rs:
            _check_int(rs["strip_frames"], "render.strip_frames", lo=2, hi=12)

    return data


def _validate_uv_entry(uv_e, where: str, part_names: set[str] | None):
    if not isinstance(uv_e, dict):
        raise ValueError(f"{where} は辞書が必要です")
    _check_unknown(uv_e, _UV_KEYS, where)
    if "target" in uv_e and part_names is not None:
        tgt = uv_e["target"]
        if tgt != "all" and tgt not in part_names:
            raise ValueError(f"{where}.target が存在しない部品を参照しています: {tgt!r}")
    if "mode" in uv_e and uv_e["mode"] not in halo_uv.MODES:
        raise ValueError(f"{where}.mode が未対応です: {uv_e['mode']!r}")
    if "axis" in uv_e and uv_e["axis"] not in halo_uv.AXES:
        raise ValueError(f"{where}.axis が未対応です: {uv_e['axis']!r}")
    if "angle" in uv_e:
        _check_num(uv_e["angle"], f"{where}.angle", lo=0.0, hi=180.0, strict_lo=True)
    if "margin" in uv_e:
        _check_num(uv_e["margin"], f"{where}.margin", lo=0.0, hi=0.249)
    if "scale" in uv_e and uv_e["scale"] is not None:
        _check_num(uv_e["scale"], f"{where}.scale", lo=0.0, strict_lo=True)


def _validate_physics(phys: dict, part_names: set[str], mat_names: set[str]):
    if not isinstance(phys, dict):
        raise ValueError("recipe.physics は辞書が必要です")
    _check_unknown(phys, _PHYSICS_KEYS, "recipe.physics")
    if "gravity" in phys:
        _check_vec(phys["gravity"], 3, "physics.gravity")
    if "dt" in phys:
        _check_num(phys["dt"], "physics.dt", lo=0.0, strict_lo=True)
    if "seconds" in phys:
        _check_num(phys["seconds"], "physics.seconds", lo=0.0, strict_lo=True)
    if "fps" in phys:
        _check_int(phys["fps"], "physics.fps", lo=1, hi=240)
    if "seed" in phys:
        _check_int(phys["seed"], "physics.seed")
    if "ccd_ratio" in phys:
        _check_num(phys["ccd_ratio"], "physics.ccd_ratio", lo=0.0, strict_lo=True)
    if "ccd_max_substeps" in phys:
        _check_int(phys["ccd_max_substeps"], "physics.ccd_max_substeps", lo=1, hi=128)
    if "velocity_iterations" in phys:
        _check_int(phys["velocity_iterations"], "physics.velocity_iterations", lo=1, hi=128)
    if "position_iterations" in phys:
        _check_int(phys["position_iterations"], "physics.position_iterations", lo=0, hi=64)
    if "slop" in phys:
        _check_num(phys["slop"], "physics.slop", lo=0.0)

    for idx, cs in enumerate(phys.get("colliders", ())):
        where = f"physics.colliders[{idx}]"
        if not isinstance(cs, dict):
            raise ValueError(f"{where} は辞書が必要です")
        _check_unknown(cs, _COLLIDER_KEYS, where)
        has_part = "part" in cs
        has_shape = "shape" in cs
        if has_part == has_shape:
            raise ValueError(f"{where}: 'part' と 'shape' のどちらか一方が必要です")
        if has_part and cs["part"] not in part_names:
            raise ValueError(f"{where}.part が存在しない部品を参照しています: {cs['part']!r}")
        if has_shape:
            sk = cs["shape"]
            if sk == "plane":
                if "normal" in cs:
                    n = _check_vec(cs["normal"], 3, f"{where}.normal")
                    if float(np.linalg.norm(n)) < 1e-12:
                        raise ValueError(f"{where}.normal は非ゼロベクトルが必要です")
                if "offset" in cs:
                    _check_num(cs["offset"], f"{where}.offset")
            elif sk == "box":
                if "half_extents" in cs:
                    he = _check_vec(cs["half_extents"], 3, f"{where}.half_extents")
                    if np.any(he <= 0.0):
                        raise ValueError(f"{where}.half_extents は正が必要です")
                elif "size" in cs:
                    sv = _check_vec(cs["size"], 3, f"{where}.size")
                    if np.any(sv <= 0.0):
                        raise ValueError(f"{where}.size は正が必要です")
                else:
                    raise ValueError(f"{where} (box) には 'half_extents' または 'size' が必要です")
            else:
                raise ValueError(f"{where}.shape が未対応です: {sk!r}（plane/box）")
        if "thickness" in cs:
            _check_num(cs["thickness"], f"{where}.thickness", lo=0.0)
        if "friction" in cs:
            _check_num(cs["friction"], f"{where}.friction", lo=0.0)
        if "restitution" in cs:
            _check_num(cs["restitution"], f"{where}.restitution", lo=0.0, hi=1.0)
        if "pos" in cs:
            _check_vec(cs["pos"], 3, f"{where}.pos")
        if "rot" in cs:
            _parse_rot_quat(cs["rot"], f"{where}.rot")

    body_names: set[str] = set()
    for idx, bs in enumerate(phys.get("bodies", ())):
        where = f"physics.bodies[{idx}]"
        if not isinstance(bs, dict):
            raise ValueError(f"{where} は辞書が必要です")
        _check_unknown(bs, _PBODY_KEYS, where)
        bn = bs.get("name")
        if not isinstance(bn, str) or not bn:
            raise ValueError(f"{where}.name は空でない文字列が必要です")
        if bn in body_names:
            raise ValueError(f"{where}.name が重複しています: {bn!r}")
        body_names.add(bn)
        sk = bs.get("shape")
        if sk == "sphere":
            _check_num(bs.get("radius"), f"{where}.radius", lo=0.0, strict_lo=True)
        elif sk == "box":
            if "half_extents" in bs:
                he = _check_vec(bs["half_extents"], 3, f"{where}.half_extents")
                if np.any(he <= 0.0):
                    raise ValueError(f"{where}.half_extents は正が必要です")
            elif "size" in bs:
                sv = _check_vec(bs["size"], 3, f"{where}.size")
                if np.any(sv <= 0.0):
                    raise ValueError(f"{where}.size は正が必要です")
            else:
                raise ValueError(f"{where} (box) には 'half_extents' または 'size' が必要です")
        elif sk == "capsule":
            _check_num(bs.get("radius"), f"{where}.radius", lo=0.0, strict_lo=True)
            _check_num(bs.get("half_height"), f"{where}.half_height", lo=0.0)
        else:
            raise ValueError(f"{where}.shape が未対応です: {sk!r}（sphere/box/capsule）")
        if "mass" in bs:
            _check_num(bs["mass"], f"{where}.mass", lo=0.0, strict_lo=True)
        if "restitution" in bs:
            _check_num(bs["restitution"], f"{where}.restitution", lo=0.0, hi=1.0)
        if "friction" in bs:
            _check_num(bs["friction"], f"{where}.friction", lo=0.0)
        for vk in ("pos", "vel", "ang_vel", "axis"):
            if vk in bs:
                _check_vec(bs[vk], 3, f"{where}.{vk}")
        if "rot" in bs:
            _parse_rot_quat(bs["rot"], f"{where}.rot")
        if "part" in bs and bs["part"] not in part_names:
            raise ValueError(f"{where}.part が存在しない部品を参照しています: {bs['part']!r}")
        if "material" in bs and bs["material"] not in mat_names:
            raise ValueError(f"{where}.material が未定義のマテリアルを参照しています: {bs['material']!r}")
        if "color" in bs:
            _check_color(bs["color"], f"{where}.color")

    for idx, js in enumerate(phys.get("joints", ())):
        where = f"physics.joints[{idx}]"
        if not isinstance(js, dict):
            raise ValueError(f"{where} は辞書が必要です")
        _check_unknown(js, _JOINT_KEYS, where)
        if js.get("type") not in ("distance", "spring"):
            raise ValueError(f"{where}.type は 'distance' または 'spring' が必要です")
        ba = js.get("body_a")
        bb = js.get("body_b")
        if ba is None and bb is None:
            raise ValueError(f"{where}: body_a と body_b の少なくとも一方が必須です")
        if ba is not None and ba not in body_names:
            raise ValueError(f"{where}.body_a が未定義のボディを参照しています: {ba!r}")
        if bb is not None and bb not in body_names:
            raise ValueError(f"{where}.body_b が未定義のボディを参照しています: {bb!r}")


# ------------------------------------------------------------ 形状ビルダー（軽量・UV・法線付き）
def make_flat_box(name: str, half_extents, mat: Material) -> Part:
    hx, hy, hz = [float(x) for x in half_extents]
    faces = [
        ([[-hx, -hy, -hz], [-hx, hy, -hz], [hx, hy, -hz], [hx, -hy, -hz]], [0, 0, -1]),
        ([[-hx, -hy,  hz], [hx, -hy,  hz], [hx, hy,  hz], [-hx, hy,  hz]], [0, 0,  1]),
        ([[-hx, -hy, -hz], [hx, -hy, -hz], [hx, -hy,  hz], [-hx, -hy,  hz]], [0, -1, 0]),
        ([[ hx,  hy, -hz], [-hx,  hy, -hz], [-hx,  hy,  hz], [ hx,  hy,  hz]], [0,  1, 0]),
        ([[-hx,  hy, -hz], [-hx, -hy, -hz], [-hx, -hy,  hz], [-hx,  hy,  hz]], [-1, 0, 0]),
        ([[ hx, -hy, -hz], [ hx,  hy, -hz], [ hx,  hy,  hz], [ hx, -hy,  hz]], [ 1, 0, 0]),
    ]
    uvs = [[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]]
    V, N, UV, F = [], [], [], []
    for k, (verts, nrm) in enumerate(faces):
        o = k * 4
        V.extend(verts)
        N.extend([nrm] * 4)
        UV.extend(uvs)
        F.append([o, o + 1, o + 2, o + 3])
    p = make(name, np.array(V, float), np.array(F, np.int64), [mat], orient=False)
    p.N = np.array(N, float)
    p.uv = np.array(UV, float)
    return p


def make_sphere(name: str, radius: float, mat: Material, seg: int = 24, ring: int = 16) -> Part:
    V, UV, F = [], [], []
    for i in range(ring + 1):
        v = i / ring
        phi = math.pi * v
        sp, cp = math.sin(phi), math.cos(phi)
        for j in range(seg + 1):
            u = j / seg
            th = 2.0 * math.pi * u
            V.append([radius * sp * math.cos(th), radius * sp * math.sin(th), radius * cp])
            UV.append([u, v])
    stride = seg + 1
    for i in range(ring):
        for j in range(seg):
            a = i * stride + j
            b = a + 1
            c = (i + 1) * stride + j + 1
            d = (i + 1) * stride + j
            F.append([a, d, c, b])
    V_arr = np.array(V, float)
    p = make(name, V_arr, np.array(F, np.int64), [mat], orient=True)
    p.N = V_arr / np.maximum(np.linalg.norm(V_arr, axis=1, keepdims=True), 1e-12)
    p.uv = np.array(UV, float)
    return p


def make_capsule(name: str, radius: float, half_height: float, mat: Material, seg: int = 20, ring: int = 8) -> Part:
    V, UV, F = [], [], []
    rings = []
    for i in range(ring + 1):
        phi = (math.pi * 0.5) * i / ring
        rings.append((radius * math.sin(phi), half_height + radius * math.cos(phi)))
    for i in range(ring + 1):
        phi = (math.pi * 0.5) + (math.pi * 0.5) * i / ring
        rings.append((radius * math.sin(phi), -half_height + radius * math.cos(phi)))
    nr = len(rings)
    for ir, (rr, zz) in enumerate(rings):
        v = ir / max(nr - 1, 1)
        for j in range(seg + 1):
            u = j / seg
            th = 2.0 * math.pi * u
            V.append([rr * math.cos(th), rr * math.sin(th), zz])
            UV.append([u, v])
    stride = seg + 1
    for i in range(nr - 1):
        for j in range(seg):
            a = i * stride + j
            b = a + 1
            c = (i + 1) * stride + j + 1
            d = (i + 1) * stride + j
            F.append([a, d, c, b])
    p = make(name, np.array(V, float), np.array(F, np.int64), [mat], orient=True)
    p.uv = np.array(UV, float)
    return p


def make_bowl(name: str, radius: float, depth: float, thick: float, mat: Material, seg: int = 28, ring: int = 10) -> Part:
    """厚みのある凹メッシュのボウル（閉じた回転体・内面/外面とも正しい向き）。"""
    r_out = float(radius)
    r_in = max(r_out - float(thick), r_out * 0.2)
    h = float(depth)
    t = float(thick)

    # 断面プロファイル（外底中心 -> 外壁 -> 上縁 -> 内壁 -> 内底中心）
    prof = []
    # 外底～外壁（z: 0 -> h）
    for i in range(ring + 1):
        s = i / ring
        ang = s * (math.pi * 0.5)
        rr = r_out * math.sin(ang)
        zz = h * (1.0 - math.cos(ang))
        prof.append((rr, zz))
    # 内壁～内底（z: h -> t）
    for i in range(ring + 1):
        s = 1.0 - i / ring
        ang = s * (math.pi * 0.5)
        rr = r_in * math.sin(ang)
        zz = t + (h - t) * (1.0 - math.cos(ang))
        prof.append((rr, zz))

    V, UV, F = [], [], []
    n_p = len(prof)
    for ip, (rr, zz) in enumerate(prof):
        v = ip / max(n_p - 1, 1)
        for j in range(seg):
            u = j / seg
            th = 2.0 * math.pi * u
            V.append([rr * math.cos(th), rr * math.sin(th), zz])
            UV.append([u, v])
    for i in range(n_p - 1):
        for j in range(seg):
            j2 = (j + 1) % seg
            a = i * seg + j
            b = i * seg + j2
            c = (i + 1) * seg + j2
            d = (i + 1) * seg + j
            # 極点（r==0）の退化四角を三角に落とす
            r0 = prof[i][0]
            r1 = prof[i + 1][0]
            if r0 < 1e-6 and r1 > 1e-6:
                F.append([a, d, c])
            elif r1 < 1e-6 and r0 > 1e-6:
                F.append([a, d, b])
            elif r0 >= 1e-6 and r1 >= 1e-6:
                F.append([a, d, c, b])
    p = make(name, np.array(V, float), F, [mat], orient=True)
    p.uv = np.array(UV, float)
    return p


def _clone_part_transformed(part: Part, new_name: str, pos, rot) -> Part:
    Vw, Nw = apply_to_part(part, pos, rot)
    return Part(
        name=new_name,
        V=Vw,
        T=part.T.copy(),
        mats=list(part.mats),
        mat=part.mat.copy(),
        N=Nw,
        uv=None if part.uv is None else part.uv.copy(),
        quads=None if part.quads is None else (part.quads.copy() if isinstance(part.quads, np.ndarray) else [list(f) for f in part.quads]),
    )


def _label_img(img_arr: np.ndarray, text: str) -> np.ndarray:
    im = Image.fromarray(img_arr)
    dr = ImageDraw.Draw(im)
    dr.rectangle([6, 6, 8 + 7 * len(text) + 12, 28], fill=(18, 22, 28))
    dr.text((12, 10), text, fill=(245, 248, 252))
    return np.asarray(im)


def _apply_material_to_part(part: Part, mat: Material) -> Part:
    return Part(
        name=part.name,
        V=part.V.copy(),
        T=part.T.copy(),
        mats=[mat],
        mat=np.zeros(len(part.T), dtype=np.int64),
        uv=None if part.uv is None else part.uv.copy(),
        col=None if part.col is None else part.col.copy(),
        N=None if part.N is None else part.N.copy(),
        quads=None if part.quads is None else (part.quads.copy() if isinstance(part.quads, np.ndarray) else [list(f) for f in part.quads]),
    )


def _build_simple_material(name: str, spec: dict) -> Material:
    col = _check_color(spec.get("color", "#c8cdd4"), f"materials.{name}.color")
    role = spec.get("role", "world")
    return Material(
        name=spec.get("name", name),
        color=col,
        role=role,
        rough=spec.get("rough"),
        metal=float(spec.get("metal", 0.0)),
        alpha=float(spec.get("alpha", 1.0)),
        world=bool(spec.get("world", role in ("world", "water"))),
        ink=float(spec.get("ink", 0.0)),
        double=bool(spec.get("double", True)),
        shadow=bool(spec.get("shadow", True)),
    )


def _build_graph_material(name: str, spec: dict, global_seed: int) -> Material:
    if "preset" in spec:
        g = shade_graph.get_preset(spec["preset"])
    else:
        g = copy.deepcopy(spec["graph"])
    ov = spec.get("overrides")
    if ov:
        info = shade_graph.validate(g)
        out_id = info["output_id"]
        for node in g["nodes"]:
            if node["id"] == out_id:
                node.update(ov)
                break
    size = int(spec.get("size", 256))
    seed = int(spec.get("seed", global_seed))
    return shade_graph.compile_material(g, size=size, name=spec.get("name", name), seed=seed)


# ------------------------------------------------------------ 実行: run_recipe
def run_recipe(recipe, out_dir=None, *, render: bool = True) -> dict:
    """単一 JSON レシピを検証・実行し、結果レポート辞書を返す。"""
    t_total = time.time()
    data = validate_recipe(recipe)
    name = data.get("name", "pipeline_scene")
    seed = int(data.get("seed", 0))
    timings: dict[str, float] = {}
    warnings: list[str] = []

    out_path = Path(out_dir) if out_dir is not None else None
    if out_path is not None:
        out_path.mkdir(parents=True, exist_ok=True)

    # ---- Step 1: 材質（graph / simple を先行作成、paint は UV 後に作成）
    t0 = time.time()
    mat_specs = data.get("materials", {})
    materials: dict[str, Material] = {}
    paint_mat_specs: dict[str, dict] = {}
    for mname, ms in mat_specs.items():
        if ms["kind"] == "simple":
            materials[mname] = _build_simple_material(mname, ms)
        elif ms["kind"] == "graph":
            materials[mname] = _build_graph_material(mname, ms, seed)
        elif ms["kind"] == "paint":
            paint_mat_specs[mname] = ms
    timings["materials_pre"] = round(time.time() - t0, 4)

    # ---- Step 2: 形状生成
    t0 = time.time()
    groups: dict[str, list[Part]] = {}
    part_defs: dict[str, dict] = {}
    for ps in data["parts"]:
        nm = ps["name"]
        part_defs[nm] = ps
        kind = ps["kind"]
        pos = tuple(float(x) for x in ps.get("pos", (0.0, 0.0, 0.0)))
        yaw = float(ps.get("yaw", 0.0))
        def_mat = materials.get(ps["material"]) if "material" in ps else None
        if def_mat is None:
            col = _check_color(ps.get("color", "#c9c4ba"), f"{nm}.color")
            role = ps.get("role", "world")
            def_mat = Material(name=f"{nm}.mat", color=col, role=role, world=(role in ("world", "water")), ink=0.0)

        if kind == "arch_wall":
            f_mat = materials.get(ps["frame_material"]) if "frame_material" in ps else None
            g_mat = materials.get(ps["glass_material"]) if "glass_material" in ps else None
            plist = arch.wall(
                float(ps["width"]),
                float(ps["height"]),
                float(ps["thick"]),
                openings=ps.get("openings", ()),
                frame=bool(ps.get("frame", True)),
                glass=bool(ps.get("glass", True)),
                mat=def_mat if "material" in ps else None,
                frame_mat=f_mat,
                glass_mat=g_mat,
                name=nm,
                at=pos,
                yaw=yaw,
                arch_segs=int(ps.get("arch_segs", 16)),
                world=bool(ps.get("world", True)),
            )
            groups[nm] = plist
        elif kind == "building":
            bspec = copy.deepcopy(ps["spec"])
            bspec.setdefault("name", nm)
            bspec.setdefault("at", list(pos))
            bspec.setdefault("yaw", yaw)
            plist = arch.building(bspec)
            if "material" in ps:
                # 主壁のみ差し替え
                plist = [_apply_material_to_part(p, def_mat) if p.name.endswith((".front", ".back", ".left", ".right")) else p for p in plist]
            groups[nm] = plist
        elif kind == "box":
            he = np.asarray(ps["half_extents"], float) if "half_extents" in ps else np.asarray(ps["size"], float) * 0.5
            p = make_flat_box(nm, he, def_mat)
            if "rot" in ps or abs(yaw) > 1e-12 or any(abs(v) > 1e-12 for v in pos):
                q = _parse_rot_quat(ps["rot"], f"{nm}.rot") if "rot" in ps else quat_from_axis_angle((0, 0, 1), math.radians(yaw))
                p = _clone_part_transformed(p, nm, pos, q)
            groups[nm] = [p]
        elif kind == "sphere":
            p = make_sphere(nm, float(ps["radius"]), def_mat, seg=int(ps.get("seg", 24)), ring=int(ps.get("ring", 16)))
            p = _clone_part_transformed(p, nm, pos, quat_identity())
            groups[nm] = [p]
        elif kind == "capsule":
            p = make_capsule(nm, float(ps["radius"]), float(ps["half_height"]), def_mat, seg=int(ps.get("seg", 20)), ring=int(ps.get("ring", 8)))
            q = _parse_rot_quat(ps["rot"], f"{nm}.rot") if "rot" in ps else quat_from_axis_angle((0, 0, 1), math.radians(yaw))
            p = _clone_part_transformed(p, nm, pos, q)
            groups[nm] = [p]
        elif kind == "bowl":
            p = make_bowl(nm, float(ps["radius"]), float(ps["depth"]), float(ps.get("thick", 0.04)), def_mat, seg=int(ps.get("seg", 28)), ring=int(ps.get("ring", 10)))
            q = _parse_rot_quat(ps["rot"], f"{nm}.rot") if "rot" in ps else quat_from_axis_angle((0, 0, 1), math.radians(yaw))
            p = _clone_part_transformed(p, nm, pos, q)
            groups[nm] = [p]
        elif kind == "plane":
            sz = float(ps.get("size", 8.0))
            w = float(ps.get("width", sz))
            d = float(ps.get("depth", sz))
            z = float(ps.get("z", pos[2]))
            p = make_flat_box(nm, (w * 0.5, d * 0.5, 0.04), def_mat)
            p = _clone_part_transformed(p, nm, (pos[0], pos[1], z - 0.04), quat_identity())
            groups[nm] = [p]
    timings["geometry"] = round(time.time() - t0, 4)

    # ---- Step 3: UV 展開
    t0 = time.time()
    uv_count = 0
    # 部品ローカル uv 指定
    for nm, ps in part_defs.items():
        if "uv" in ps:
            uc = ps["uv"]
            kw = {k: uc[k] for k in ("angle", "margin", "axis", "scale", "seams") if k in uc}
            mode = uc.get("mode", "auto")
            groups[nm] = [halo_uv.unwrap(p, mode=mode, **kw) for p in groups[nm]]
            uv_count += len(groups[nm])
    # トップレベル uv 指定
    if "uv" in data:
        entries = [data["uv"]] if isinstance(data["uv"], dict) else data["uv"]
        for uc in entries:
            tgt = uc.get("target", "all")
            mode = uc.get("mode", "auto")
            kw = {k: uc[k] for k in ("angle", "margin", "axis", "scale", "seams") if k in uc}
            targets = list(groups.keys()) if tgt == "all" else [tgt]
            for tn in targets:
                groups[tn] = [halo_uv.unwrap(p, mode=mode, **kw) for p in groups[tn]]
                uv_count += len(groups[tn])
    timings["uv"] = round(time.time() - t0, 4)

    # ---- Step 4: ペイント材質（UV 完了後に生成）および材質割り当て
    t0 = time.time()
    for mname, ms in paint_mat_specs.items():
        tgt_name = ms.get("part")
        if tgt_name is None:
            # 最初にこの材質を参照する部品を自動選択
            for nm, ps in part_defs.items():
                if ps.get("material") == mname:
                    tgt_name = nm
                    break
        if tgt_name is None:
            raise ValueError(f"paint 材質 {mname!r} を適用する対象部品がありません")
        tgt_part = groups[tgt_name][0]
        if tgt_part.uv is None:
            tgt_part = halo_uv.unwrap(tgt_part, mode="auto")
            groups[tgt_name][0] = tgt_part
        canvas = halo_paint.apply(
            tgt_part,
            ms["ops"],
            size=int(ms.get("size", 256)),
            bg=ms.get("bg", (0.8, 0.8, 0.8)),
            seed=int(ms.get("seed", seed)),
            rough=float(ms.get("rough", 0.7)),
            metal=float(ms.get("metal", 0.0)),
            ao=float(ms.get("ao", 1.0)),
        )
        mat = canvas.to_material(
            name=ms.get("name", mname),
            role=ms.get("role", "world"),
            dilate_px=int(ms.get("dilate_px", 16)),
            bake_ao_into_color=bool(ms.get("bake_ao_into_color", False)),
        )
        materials[mname] = mat
        groups[tgt_name][0] = _apply_material_to_part(tgt_part, mat)

    # 部品インラインの paint / material 再適用（UV後で graph 材質が確実に反映されるよう）
    for nm, ps in part_defs.items():
        if "material" in ps and ps["material"] in materials:
            cur_p = groups[nm][0]
            tgt_m = materials[ps["material"]]
            if not (len(cur_p.mats) == 1 and cur_p.mats[0] is tgt_m):
                groups[nm][0] = _apply_material_to_part(cur_p, tgt_m)
        if "paint" in ps:
            p0 = groups[nm][0]
            if p0.uv is None:
                p0 = halo_uv.unwrap(p0, mode="auto")
            mat_p = halo_paint.to_material(p0, ps["paint"], name=f"{nm}.paint", role=ps.get("role", "world"), size=256, seed=seed)
            groups[nm][0] = _apply_material_to_part(p0, mat_p)
    timings["materials_apply"] = round(time.time() - t0, 4)

    # ---- Step 5: 任意の transfer ベイク（halo.transfer は並行作成中のため遅延 import）
    t0 = time.time()
    transfer_report = []
    if "transfer" in data:
        entries = [data["transfer"]] if isinstance(data["transfer"], dict) else data["transfer"]
        for te in entries:
            opt = bool(te.get("optional", True))
            try:
                from . import transfer as halo_transfer
            except ImportError as ex:
                msg = f"halo.transfer がまだ利用できないため転送ステップをスキップしました: {ex}"
                if opt:
                    warnings.append(msg)
                    transfer_report.append({"high": te["high"], "low": te["low"], "status": "skipped_missing_module"})
                    continue
                raise RuntimeError(msg) from ex

            high_p = groups[te["high"]][0]
            low_p = groups[te["low"]][0]
            kw_b = {
                "size": int(te.get("size", 256)),
                "maps": tuple(te.get("maps", ("normal", "albedo", "height", "ao", "orm"))),
                "ao_samples": int(te.get("ao_samples", 8)),
                "pad": int(te.get("pad", 4)),
            }
            if te.get("max_dist") is not None:
                kw_b["max_dist"] = float(te["max_dist"])
            baked = halo_transfer.bake_maps(high_p, low_p, **kw_b)
            new_mat = halo_transfer.to_material(low_p.mats[0], baked)
            groups[te["low"]][0] = _apply_material_to_part(low_p, new_mat)
            map_keys = sorted(k for k in baked.keys() if k in _TRANSFER_MAPS)
            entry_rep = {"high": te["high"], "low": te["low"], "status": "ok", "maps": map_keys}
            if isinstance(baked.get("stats"), dict):
                entry_rep["stats"] = baked["stats"]
            if te.get("weights") and hasattr(halo_transfer, "transfer_weights"):
                entry_rep["weights_transferred"] = True
                groups[te["low"]][0] = halo_transfer.transfer_weights(high_p, groups[te["low"]][0])
            if te.get("keys") and hasattr(halo_transfer, "transfer_keys"):
                entry_rep["keys_transferred"] = True
                groups[te["low"]][0] = halo_transfer.transfer_keys(high_p, groups[te["low"]][0])
            transfer_report.append(entry_rep)
    timings["transfer"] = round(time.time() - t0, 4)

    # ---- Step 6: 任意の剛体物理シミュレーション
    t0 = time.time()
    phys_report = None
    phys_templates: dict[str, Part] = {}
    if "physics" in data:
        ps_cfg = data["physics"]
        world = RigidWorld(
            gravity=ps_cfg.get("gravity", (0.0, 0.0, -9.81)),
            dt=float(ps_cfg.get("dt", 1.0 / 120.0)),
            seed=int(ps_cfg.get("seed", seed)),
            velocity_iterations=int(ps_cfg.get("velocity_iterations", 20)),
            position_iterations=int(ps_cfg.get("position_iterations", 6)),
            slop=float(ps_cfg.get("slop", 0.0005)),
            sleep_enabled=bool(ps_cfg.get("sleep_enabled", True)),
            ccd=bool(ps_cfg.get("ccd", True)),
            ccd_ratio=float(ps_cfg.get("ccd_ratio", 0.5)),
            ccd_max_substeps=int(ps_cfg.get("ccd_max_substeps", 16)),
        )
        # 静的コライダー登録
        for idx, cs in enumerate(ps_cfg.get("colliders", ())):
            fr = float(cs.get("friction", 0.5))
            re = float(cs.get("restitution", 0.3))
            if "part" in cs:
                p_list = groups[cs["part"]]
                use_list = p_list if bool(cs.get("include_children", False)) else [p_list[0]]
                for k, p_col in enumerate(use_list):
                    mc = MeshCollider(p_col, thickness=float(cs.get("thickness", 0.005)), name=f"{cs['part']}_{k}")
                    base_name = cs.get("name")
                    if base_name:
                        col_name = f"{base_name}_{k}" if len(use_list) > 1 else base_name
                    else:
                        col_name = f"col_{cs['part']}_{k}"
                    world.add_body(Body(mc, is_static=True, friction=fr, restitution=re, name=col_name))
            elif cs["shape"] == "plane":
                world.add_plane(normal=cs.get("normal", (0.0, 0.0, 1.0)), offset=float(cs.get("offset", 0.0)), friction=fr, restitution=re, name=cs.get("name") or f"plane_{idx}")
            elif cs["shape"] == "box":
                he = np.asarray(cs["half_extents"], float) if "half_extents" in cs else np.asarray(cs["size"], float) * 0.5
                rot = _parse_rot_quat(cs.get("rot"), f"collider.{idx}.rot")
                world.add_body(Body(Box(he), pos=cs.get("pos", (0, 0, 0)), rot=rot, is_static=True, friction=fr, restitution=re, name=cs.get("name") or f"sbox_{idx}"))

        # 動的ボディ登録
        dynamic_part_links: set[str] = set()
        for bs in ps_cfg.get("bodies", ()):
            sk = bs["shape"]
            if sk == "sphere":
                sh = Sphere(float(bs["radius"]))
            elif sk == "box":
                he = np.asarray(bs["half_extents"], float) if "half_extents" in bs else np.asarray(bs["size"], float) * 0.5
                sh = Box(he)
            else:
                sh = Capsule(float(bs["radius"]), float(bs["half_height"]), axis=bs.get("axis", (0.0, 0.0, 1.0)))
            rot = _parse_rot_quat(bs.get("rot"), f"body.{bs['name']}.rot")
            body = Body(
                sh,
                pos=bs.get("pos", (0.0, 0.0, 0.0)),
                rot=rot,
                mass=float(bs.get("mass", 1.0)),
                name=bs["name"],
                vel=bs.get("vel", (0.0, 0.0, 0.0)),
                ang_vel=bs.get("ang_vel", (0.0, 0.0, 0.0)),
                restitution=float(bs.get("restitution", 0.3)),
                friction=float(bs.get("friction", 0.5)),
                static_friction=bs.get("static_friction"),
                linear_damping=float(bs.get("linear_damping", 0.0)),
                angular_damping=float(bs.get("angular_damping", 0.0)),
                gravity_scale=float(bs.get("gravity_scale", 1.0)),
            )
            world.add_body(body)
            # 描画用テンプレート構築
            if "part" in bs:
                phys_templates[bs["name"]] = groups[bs["part"]][0]
                dynamic_part_links.add(bs["part"])
            else:
                mat_b = materials.get(bs["material"]) if "material" in bs else None
                if mat_b is None:
                    col_b = _check_color(bs.get("color", "#e07a5f"), f"body.{bs['name']}.color")
                    role_b = bs.get("role", "metal")
                    mat_b = Material(name=f"{bs['name']}.mat", color=col_b, role=role_b, ink=0.0)
                if sk == "sphere":
                    phys_templates[bs["name"]] = make_sphere(bs["name"], sh.radius, mat_b)
                elif sk == "box":
                    phys_templates[bs["name"]] = make_flat_box(bs["name"], sh.half_extents, mat_b)
                else:
                    phys_templates[bs["name"]] = make_capsule(bs["name"], sh.radius, sh.half_height, mat_b)

        for js in ps_cfg.get("joints", ()):
            ba = None if js.get("body_a") is None else world.get_body(js["body_a"])
            bb = None if js.get("body_b") is None else world.get_body(js["body_b"])
            if js["type"] == "distance":
                world.add_joint(DistanceJoint(ba, bb, anchor_a=js.get("anchor_a"), anchor_b=js.get("anchor_b"), length=js.get("length", js.get("rest_length")), stiffness=float(js.get("stiffness", 1.0)), damping=float(js.get("damping", 0.0))))
            else:
                world.add_joint(SpringJoint(ba, bb, anchor_a=js.get("anchor_a"), anchor_b=js.get("anchor_b"), rest_length=js.get("rest_length", js.get("length")), stiffness=float(js.get("stiffness", 100.0)), damping=float(js.get("damping", 2.0))))

        phys_report = world.simulate(float(ps_cfg.get("seconds", 2.0)), fps=int(ps_cfg.get("fps", 24)))
        phys_report["static_part_names"] = [nm for nm in groups if nm not in dynamic_part_links]
    timings["physics"] = round(time.time() - t0, 4)

    # ---- Step 7: Renderer 描画
    t0 = time.time()
    render_files: dict[str, str] = {}
    if render and out_path is not None:
        from .core.render import Renderer, orbit, perspective, save

        rcfg = data.get("render", {})
        sp_real = halo_spec.normalize({"look": {"preset": rcfg.get("preset", "real")}})
        sp_clay = halo_spec.normalize({"look": {"preset": rcfg.get("clay_preset", "clay")}})
        sky = sp_real["world"]["sky"]
        look_real = dict(sp_real["look"])
        look_real["outline_mm"] = float(rcfg.get("outline_mm", 0.0))
        look_clay = dict(sp_clay["look"])

        w_img, h_img = int(rcfg.get("size", [480, 360])[0]), int(rcfg.get("size", [480, 360])[1])
        ss = int(rcfg.get("ss", 2))
        fov = float(rcfg.get("fov", 36.0))
        pitch = float(rcfg.get("pitch", 18.0))
        yaw_list = [float(y) for y in rcfg.get("yaw_list", [0.0, 45.0, 90.0, 180.0])]
        proj = perspective(fov, w_img / h_img)

        static_names = phys_report["static_part_names"] if phys_report is not None else list(groups.keys())
        static_parts = []
        for nm in static_names:
            pkind = part_defs.get(nm, {}).get("kind", "")
            for p in groups[nm]:
                if pkind in ("arch_wall", "building"):
                    # 描画時のみ折れ角で法線分離し、建築エッジの陰影をくっきり出す（衝突用は閉多様体のまま保持）
                    try:
                        static_parts.append(arch.shade_sharp(p, angle=38.0))
                        continue
                    except Exception:
                        pass
                static_parts.append(p)
        # 自動フレーミング（未指定時）: 静的部品が無い場合に動的テンプレートを static_parts へ混入させない
        frame_parts = static_parts if static_parts else list(phys_templates.values())
        all_v = np.vstack([p.V for p in frame_parts])
        bmin, bmax = all_v.min(axis=0), all_v.max(axis=0)
        auto_center = 0.5 * (bmin + bmax)
        auto_rad = max(float(np.linalg.norm(bmax - bmin)) * 0.5, 0.5)
        target = np.asarray(rcfg.get("target", auto_center), dtype=np.float64)
        radius = float(rcfg.get("radius", auto_rad * 1.4))
        dist = float(rcfg.get("dist", auto_rad * 2.4))

        R = Renderer()

        def load_frame(f_idx: int | None):
            R.clear()
            for p in static_parts:
                R.add(p)
            if phys_report is not None and f_idx is not None:
                for bn, tpl in phys_templates.items():
                    if bn not in phys_report["bodies"]:
                        continue
                    pos_f = phys_report["bodies"][bn]["pos"][f_idx]
                    rot_f = phys_report["bodies"][bn]["rot"][f_idx]
                    R.add(_clone_part_transformed(tpl, bn, pos_f, rot_f))

        # 4方向 real & clay（物理ありなら最終コマ、なしなら静止状態）
        last_fi = (len(phys_report["times"]) - 1) if phys_report is not None else None
        load_frame(last_fi)
        imgs_real, imgs_clay = [], []
        for yaw in yaw_list:
            _, v = orbit(target, yaw=yaw, pitch=pitch, dist=dist)
            im_r = R.frame(v, proj, sky, look_real, size=(w_img, h_img), ss=ss, focus=target, radius=radius)
            im_c = R.frame(v, proj, sky, look_clay, size=(w_img, h_img), ss=ss, focus=target, radius=radius)
            imgs_real.append(_label_img(im_r, f"real yaw={yaw:.0f}"))
            imgs_clay.append(_label_img(im_c, f"clay yaw={yaw:.0f}"))
        p_real = out_path / "views_real.png"
        p_clay = out_path / "views_clay.png"
        save(p_real, np.concatenate(imgs_real, axis=1))
        save(p_clay, np.concatenate(imgs_clay, axis=1))
        render_files["views_real"] = str(p_real)
        render_files["views_clay"] = str(p_clay)

        # 物理連番ストリップ
        if phys_report is not None:
            n_f = len(phys_report["times"])
            n_strip = int(rcfg.get("strip_frames", 6))
            idxs = [int(round(k * (n_f - 1) / max(n_strip - 1, 1))) for k in range(n_strip)]
            _, v_seq = orbit(target, yaw=yaw_list[1] if len(yaw_list) > 1 else yaw_list[0], pitch=pitch, dist=dist)
            strip_imgs = []
            for fi in idxs:
                load_frame(fi)
                im = R.frame(v_seq, proj, sky, look_real, size=(w_img, h_img), ss=ss, focus=target, radius=radius)
                strip_imgs.append(_label_img(im, f"t={phys_report['times'][fi]:.2f}s"))
            if len(strip_imgs) >= 4 and len(strip_imgs) % 2 == 0:
                half = len(strip_imgs) // 2
                sheet = np.concatenate([
                    np.concatenate(strip_imgs[:half], axis=1),
                    np.concatenate(strip_imgs[half:], axis=1),
                ], axis=0)
            else:
                sheet = np.concatenate(strip_imgs, axis=1)
            p_strip = out_path / "physics_strip.png"
            save(p_strip, sheet)
            render_files["physics_strip"] = str(p_strip)
    timings["render"] = round(time.time() - t0, 4)

    timings["total"] = round(time.time() - t_total, 4)

    # レポート集計（NumPy 配列は JSON 化可能な統計値へ整理）
    phys_summary = None
    if phys_report is not None:
        phys_summary = {
            "fps": phys_report["fps"],
            "substeps": phys_report["substeps"],
            "max_penetration_mm": round(phys_report["max_penetration"] * 1000.0, 4),
            "ccd_enabled": phys_report["ccd_enabled"],
            "ccd_hits": phys_report["ccd_hits"],
            "frames": len(phys_report["times"]),
            "bodies": {
                bn: {
                    "start_pos": [round(float(x), 4) for x in bdata["pos"][0]],
                    "end_pos": [round(float(x), 4) for x in bdata["pos"][-1]],
                    "min_z": round(float(bdata["pos"][:, 2].min()), 4),
                    "max_speed": round(float(np.linalg.norm(bdata["vel"], axis=1).max()), 4),
                }
                for bn, bdata in phys_report["bodies"].items()
            },
        }

    report = {
        "name": name,
        "parts": {nm: [len(p.V) for p in plist] for nm, plist in groups.items()},
        "materials": sorted(materials.keys()),
        "uv_unwrapped_parts": uv_count,
        "transfer": transfer_report,
        "physics": phys_summary,
        "renders": render_files,
        "timings_s": timings,
        "warnings": warnings,
    }
    if out_path is not None:
        (out_path / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    return {
        "report": report,
        "groups": groups,
        "materials": materials,
        "physics_raw": phys_report,
    }
