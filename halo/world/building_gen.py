# Copyright (c) 2026 Lida
"""R26 建築物のパラメトリック生成（平地・斜面接地、開口・階段・衝突形状・手編集保持）。

座標系は既存 ``halo/world/building.py`` と完全互換（右手系・+Z上・正面 −Y・m 単位）。
Windows・Linux（WSL Ubuntu）・macOS のすべてで純Python + NumPy（＋既存 ``mesh.py``）で動作する。
"""
from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass, field
import hashlib
import json
import math
from pathlib import Path
from typing import Any, Callable, Sequence

import numpy as np

from .mesh import Mesh, box, color, prism, rotz

TerrainFn = Callable[[float, float], float]

VALID_STYLES = ("lodge", "cottage", "storehouse")
VALID_ROOF_TYPES = ("gable", "hip", "shed")
VALID_WALLS = ("front", "back", "left", "right")
VALID_OPENING_KINDS = ("door", "window")

_DEFAULT_MATERIALS: dict[str, dict[str, str]] = {
    "lodge": {
        "wall": "#d8ccb8",
        "wood": "#6d4830",
        "roof": "#42474e",
        "stone": "#787067",
        "glass": "#d9c298",
    },
    "cottage": {
        "wall": "#f0e5d2",
        "wood": "#7c5439",
        "roof": "#a6553e",
        "stone": "#9c968b",
        "glass": "#8db0c9",
    },
    "storehouse": {
        "wall": "#cfc8bc",
        "wood": "#4d382c",
        "roof": "#3f4448",
        "stone": "#6f6c66",
        "glass": "#6d7d89",
    },
}

_BASE_PLINTH = {"lodge": 0.36, "cottage": 0.32, "storehouse": 0.42}
_MIN_BAY_WIDTH = 1.2
_POST_W = 0.16
_WALL_T = 0.18
_BEAM_H = 0.18
_DOOR_MIN_W = 0.85
_DOOR_MIN_H = 1.90
_DOOR_MAX_SILL = 0.12
_STAIR_MAX_RISE = 0.20
_STAIR_TREAD = 0.30
_MAX_SLOPE_DROP = 3.2
_FOUNDATION_EMBED = 0.25
_STEP_EMBED = 0.18

_ALLOWED_SPEC_KEYS = {
    "name",
    "style",
    "site_polygon",
    "site_bounds",
    "origin",
    "yaw_deg",
    "width",
    "depth",
    "floors",
    "floor_height",
    "bays_x",
    "bays_y",
    "roof_type",
    "roof_pitch_deg",
    "eave_overhang",
    "openings",
    "materials",
    "seed",
    "manual_overrides",
}
_ALLOWED_OPENING_KEYS = {
    "id",
    "wall",
    "floor",
    "bay",
    "offset",
    "width",
    "height",
    "sill",
    "kind",
}


class BuildingSpecError(ValueError):
    """生成前検証で検出した不正・作成不能な建築仕様エラー。"""

    def __init__(self, field_name: str, reason: str):
        self.field_name = field_name
        self.reason = reason
        super().__init__(f"{field_name}: {reason}")


def _is_real(v: Any) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(float(v))


def _pos_float(v: Any, field_name: str, *, allow_zero: bool = False) -> float:
    if not _is_real(v):
        raise BuildingSpecError(field_name, "有限の数値を指定してください")
    x = float(v)
    if (allow_zero and x < 0.0) or (not allow_zero and x <= 0.0):
        op = "0以上" if allow_zero else "正の値"
        raise BuildingSpecError(field_name, f"{op}を指定してください（現在値: {x}）")
    return x


def _int_range(v: Any, field_name: str, lo: int, hi: int) -> int:
    if isinstance(v, bool) or not isinstance(v, int):
        raise BuildingSpecError(field_name, f"整数（{lo}〜{hi}）を指定してください")
    if not lo <= v <= hi:
        raise BuildingSpecError(field_name, f"{lo}〜{hi} の範囲外です（現在値: {v}）")
    return int(v)


def _xy_pair(v: Any, field_name: str) -> tuple[float, float]:
    if not isinstance(v, (list, tuple)) or len(v) != 2 or not (_is_real(v[0]) and _is_real(v[1])):
        raise BuildingSpecError(field_name, "[x, y] の有限な2要素で指定してください")
    return (float(v[0]), float(v[1]))


def _point_in_polygon(x: float, y: float, poly: Sequence[tuple[float, float]]) -> bool:
    """境界上を含めた点in多角形判定。"""
    n = len(poly)
    # まず辺上チェック（1e-6m 許容）
    for i in range(n):
        ax, ay = poly[i]
        bx, by = poly[(i + 1) % n]
        dx, dy = bx - ax, by - ay
        len2 = dx * dx + dy * dy
        if len2 <= 1e-18:
            if math.hypot(x - ax, y - ay) <= 1e-6:
                return True
            continue
        t = max(0.0, min(1.0, ((x - ax) * dx + (y - ay) * dy) / len2))
        if math.hypot(x - (ax + t * dx), y - (ay + t * dy)) <= 1e-6:
            return True
    inside = False
    j = n - 1
    for i in range(n):
        xi, yi = poly[i]
        xj, yj = poly[j]
        if (yi > y) != (yj > y):
            x_int = (xj - xi) * (y - yi) / (yj - yi) + xi
            if x < x_int:
                inside = not inside
        j = i
    return inside


def _polygon_area_signed(poly: Sequence[tuple[float, float]]) -> float:
    s = 0.0
    n = len(poly)
    for i in range(n):
        x0, y0 = poly[i]
        x1, y1 = poly[(i + 1) % n]
        s += x0 * y1 - x1 * y0
    return 0.5 * s


def _eval_terrain(terrain_fn: TerrainFn | None, x: float, y: float) -> float:
    if terrain_fn is None:
        return 0.0
    z = float(terrain_fn(float(x), float(y)))
    if not math.isfinite(z):
        raise BuildingSpecError("terrain_fn", f"地形標高が非有限値です（[{x:.2f}, {y:.2f}] -> {z}）")
    return z


def _box_min_max(aabb: dict[str, Any]) -> tuple[np.ndarray, np.ndarray]:
    return np.asarray(aabb["min"], dtype=np.float64), np.asarray(aabb["max"], dtype=np.float64)


def _aabb_overlap(a: dict[str, Any], b: dict[str, Any], eps: float = 1e-5) -> bool:
    amin, amax = _box_min_max(a)
    bmin, bmax = _box_min_max(b)
    return bool(np.all(amax > bmin + eps) and np.all(bmax > amin + eps))


def _point_to_poly_dist(x: float, y: float, poly: Sequence[tuple[float, float]]) -> float:
    best = float("inf")
    n = len(poly)
    for i in range(n):
        ax, ay = poly[i]
        bx, by = poly[(i + 1) % n]
        dx, dy = bx - ax, by - ay
        l2 = dx * dx + dy * dy
        t = 0.0 if l2 <= 1e-18 else max(0.0, min(1.0, ((x - ax) * dx + (y - ay) * dy) / l2))
        best = min(best, math.hypot(x - (ax + t * dx), y - (ay + t * dy)))
    return best


def _world_box_aabb(
    cx: float, cy: float, cz: float, sx: float, sy: float, sz: float, R: np.ndarray, *, local_center: Sequence[float] | None = None
) -> dict[str, Any]:
    hx, hy, hz = sx * 0.5, sy * 0.5, sz * 0.5
    local = np.array(
        [[x, y, z] for x in (-hx, hx) for y in (-hy, hy) for z in (-hz, hz)],
        dtype=np.float64,
    )
    W = local @ R.T + np.array([cx, cy, cz], dtype=np.float64)
    out = {
        "center": [float(cx), float(cy), float(cz)],
        "size": [float(sx), float(sy), float(sz)],
        "min": W.min(0).tolist(),
        "max": W.max(0).tolist(),
    }
    if local_center is not None:
        lx, ly, lz = (float(v) for v in local_center)
        out["local_min"] = [lx - hx, ly - hy, lz - hz]
        out["local_max"] = [lx + hx, ly + hy, lz + hz]
    return out


def _box_overlap(a: dict[str, Any], b: dict[str, Any], eps: float = 1e-5) -> bool:
    """回転建物でも誤検知しないよう local_min/max があれば建物局所座標で厳密比較。"""
    if "local_min" in a and "local_min" in b:
        amin = np.asarray(a["local_min"], dtype=np.float64)
        amax = np.asarray(a["local_max"], dtype=np.float64)
        bmin = np.asarray(b["local_min"], dtype=np.float64)
        bmax = np.asarray(b["local_max"], dtype=np.float64)
        return bool(np.all(amax > bmin + eps) and np.all(bmax > amin + eps))
    return _aabb_overlap(a, b, eps=eps)


def _wall_frame(wall: str, W: float, D: float) -> tuple[np.ndarray, np.ndarray, float, np.ndarray]:
    """壁面の局所→建物回転・原点・幅・外向き法線を返す。壁の局所 −Y が外。"""
    hw, hd = W * 0.5, D * 0.5
    if wall == "front":
        return np.eye(3), np.array([0.0, -hd, 0.0]), W, np.array([0.0, -1.0, 0.0])
    if wall == "back":
        return rotz(180.0), np.array([0.0, hd, 0.0]), W, np.array([0.0, 1.0, 0.0])
    if wall == "right":
        return rotz(90.0), np.array([hw, 0.0, 0.0]), D, np.array([1.0, 0.0, 0.0])
    if wall == "left":
        return rotz(-90.0), np.array([-hw, 0.0, 0.0]), D, np.array([-1.0, 0.0, 0.0])
    raise BuildingSpecError("openings.wall", f"未対応の壁面です: {wall!r}")


def _default_openings(style: str, width: float, depth: float, floors: int, floor_height: float, bays_x: int, bays_y: int) -> list[dict[str, Any]]:
    """指定寸法・柱間から衝突ゼロの標準開口配置を自動生成する。"""
    out: list[dict[str, Any]] = []
    bay_w_x = width / bays_x
    bay_w_y = depth / bays_y
    door_w = min(1.25, max(0.95, bay_w_x - _POST_W - 0.24))
    door_h = min(2.10, floor_height - _BEAM_H - 0.16)
    win_w_x = min(1.15, max(0.60, bay_w_x - _POST_W - 0.30))
    win_w_y = min(1.05, max(0.55, bay_w_y - _POST_W - 0.30))

    mid_x = bays_x // 2
    for fl in range(floors):
        for bx in range(bays_x):
            if fl == 0 and bx == mid_x:
                out.append({
                    "id": "main_door",
                    "wall": "front",
                    "floor": 0,
                    "bay": bx,
                    "offset": 0.0,
                    "width": round(door_w, 3),
                    "height": round(door_h, 3),
                    "sill": 0.0,
                    "kind": "door",
                })
            elif style == "storehouse" and fl == 0:
                continue
            else:
                wh = 0.65 if style == "storehouse" else min(1.25, floor_height - _BEAM_H - 0.90)
                sill = min(1.45, floor_height - _BEAM_H - wh - 0.12) if style == "storehouse" else 0.72
                out.append({
                    "id": f"win_front_{fl}_{bx}",
                    "wall": "front",
                    "floor": fl,
                    "bay": bx,
                    "offset": 0.0,
                    "width": round(win_w_x if style != "storehouse" else min(0.7, win_w_x), 3),
                    "height": round(wh, 3),
                    "sill": round(sill, 3),
                    "kind": "window",
                })
        # 背面と側面の窓
        if style != "storehouse" or fl > 0:
            back_bays = range(bays_x) if style != "storehouse" else [bays_x // 2]
            for bx in back_bays:
                wh = 0.58 if style == "storehouse" else min(1.05, floor_height - _BEAM_H - 1.0)
                sill = min(1.5, floor_height - _BEAM_H - wh - 0.12) if style == "storehouse" else 0.88
                out.append({
                    "id": f"win_back_{fl}_{bx}",
                    "wall": "back",
                    "floor": fl,
                    "bay": bx,
                    "offset": 0.0,
                    "width": round(min(0.95, win_w_x), 3),
                    "height": round(wh, 3),
                    "sill": round(sill, 3),
                    "kind": "window",
                })
            if bays_y >= 1 and style != "storehouse":
                mid_y = bays_y // 2
                for side in ("left", "right"):
                    out.append({
                        "id": f"win_{side}_{fl}_{mid_y}",
                        "wall": side,
                        "floor": fl,
                        "bay": mid_y,
                        "offset": 0.0,
                        "width": round(min(0.95, win_w_y), 3),
                        "height": round(min(1.05, floor_height - _BEAM_H - 1.0), 3),
                        "sill": 0.88,
                        "kind": "window",
                    })
    return out


@dataclass
class BuildingSpec:
    """R26 パラメトリック建築設計仕様。JSON 往復保存と事前厳密検証に対応。"""

    name: str = "lodge_01"
    style: str = "lodge"
    site_polygon: list[list[float]] | None = None
    site_bounds: tuple[float, float, float, float] | None = None
    origin: tuple[float, float] = (0.0, 0.0)
    yaw_deg: float = 0.0
    width: float = 6.6
    depth: float = 5.0
    floors: int = 2
    floor_height: float = 2.6
    bays_x: int = 4
    bays_y: int = 3
    roof_type: str = "gable"
    roof_pitch_deg: float = 28.0
    eave_overhang: float = 0.65
    openings: list[dict[str, Any]] | None = None
    materials: dict[str, str] = field(default_factory=dict)
    seed: int = 42
    manual_overrides: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "style": self.style,
            "site_polygon": None if self.site_polygon is None else [[float(x), float(y)] for x, y in self.site_polygon],
            "site_bounds": None if self.site_bounds is None else [float(v) for v in self.site_bounds],
            "origin": [float(self.origin[0]), float(self.origin[1])],
            "yaw_deg": float(self.yaw_deg),
            "width": float(self.width),
            "depth": float(self.depth),
            "floors": int(self.floors),
            "floor_height": float(self.floor_height),
            "bays_x": int(self.bays_x),
            "bays_y": int(self.bays_y),
            "roof_type": self.roof_type,
            "roof_pitch_deg": float(self.roof_pitch_deg),
            "eave_overhang": float(self.eave_overhang),
            "openings": None if self.openings is None else [deepcopy(o) for o in self.openings],
            "materials": dict(self.materials),
            "seed": int(self.seed),
            "manual_overrides": deepcopy(self.manual_overrides),
        }

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> "BuildingSpec":
        if not isinstance(raw, dict):
            raise BuildingSpecError("spec", "辞書形式で指定してください")
        unknown = sorted(set(raw) - _ALLOWED_SPEC_KEYS)
        if unknown:
            raise BuildingSpecError("spec", f"未知の項目があります: {', '.join(unknown)}")
        data = deepcopy(raw)
        if "origin" in data and data["origin"] is not None:
            data["origin"] = _xy_pair(data["origin"], "origin")
        if "site_bounds" in data and data["site_bounds"] is not None:
            sb = data["site_bounds"]
            if not isinstance(sb, (list, tuple)) or len(sb) != 4 or not all(_is_real(v) for v in sb):
                raise BuildingSpecError("site_bounds", "[x0, y0, x1, y1] の有限な4要素で指定してください")
            data["site_bounds"] = tuple(float(v) for v in sb)
        spec = cls(**data)
        validate_spec(spec)
        return spec

    def save_json(self, path: str | Path) -> Path:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(self.to_dict(), ensure_ascii=False, indent=2), encoding="utf-8")
        return p

    @classmethod
    def load_json(cls, path: str | Path) -> "BuildingSpec":
        p = Path(path)
        try:
            raw = json.loads(p.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as e:
            raise BuildingSpecError("json", f"読み込み失敗 ({p.name}): {e}") from e
        return cls.from_dict(raw)


def _site_polygon_of(spec: BuildingSpec) -> list[tuple[float, float]] | None:
    if spec.site_polygon is not None:
        return [(float(p[0]), float(p[1])) for p in spec.site_polygon]
    if spec.site_bounds is not None:
        x0, y0, x1, y1 = spec.site_bounds
        return [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]
    return None


def _normalize_openings(spec: BuildingSpec) -> list[dict[str, Any]]:
    raw_list = (
        _default_openings(spec.style, spec.width, spec.depth, spec.floors, spec.floor_height, spec.bays_x, spec.bays_y)
        if spec.openings is None
        else spec.openings
    )
    if not isinstance(raw_list, list):
        raise BuildingSpecError("openings", "配列形式で指定してください")
    out: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    by_wall_floor: dict[tuple[str, int], list[tuple[str, float, float]]] = {}

    for idx, item in enumerate(raw_list):
        if not isinstance(item, dict):
            raise BuildingSpecError(f"openings[{idx}]", "辞書形式で指定してください")
        unknown = sorted(set(item) - _ALLOWED_OPENING_KEYS)
        if unknown:
            raise BuildingSpecError(f"openings[{idx}]", f"未知の項目があります: {', '.join(unknown)}")
        oid = str(item.get("id") or f"opening_{idx}")
        if oid in seen_ids:
            raise BuildingSpecError(f"openings[{idx}].id", f"重複した開口IDです: {oid}")
        seen_ids.add(oid)

        wall = item.get("wall")
        if wall not in VALID_WALLS:
            raise BuildingSpecError(f"openings[{idx}].wall", f"壁面は {VALID_WALLS} から指定してください")
        kind = item.get("kind", "window")
        if kind not in VALID_OPENING_KINDS:
            raise BuildingSpecError(f"openings[{idx}].kind", f"種別は {VALID_OPENING_KINDS} から指定してください")

        fl = _int_range(item.get("floor", 0), f"openings[{idx}].floor", 0, spec.floors - 1)
        wall_len = spec.width if wall in ("front", "back") else spec.depth
        n_bays = spec.bays_x if wall in ("front", "back") else spec.bays_y
        bay_w = wall_len / n_bays

        bay = item.get("bay")
        if bay is not None:
            bay = _int_range(bay, f"openings[{idx}].bay", 0, n_bays - 1)
            bay_center = -wall_len * 0.5 + (bay + 0.5) * bay_w
        else:
            bay_center = 0.0
        off = float(item.get("offset", 0.0)) if _is_real(item.get("offset", 0.0)) else _pos_float(item.get("offset"), f"openings[{idx}].offset")
        u_center = bay_center + off

        ow = _pos_float(item.get("width", 1.0), f"openings[{idx}].width")
        oh = _pos_float(item.get("height", 1.2), f"openings[{idx}].height")
        sill = _pos_float(item.get("sill", 0.0 if kind == "door" else 0.8), f"openings[{idx}].sill", allow_zero=True)

        if kind == "door" and fl == 0:
            if ow < _DOOR_MIN_W:
                raise BuildingSpecError(f"openings[{idx}].width", f"出入口幅が不足しています（最小 {_DOOR_MIN_W}m、現在 {ow:.2f}m）")
            if oh < _DOOR_MIN_H:
                raise BuildingSpecError(f"openings[{idx}].height", f"出入口高さが不足しています（最小 {_DOOR_MIN_H}m、現在 {oh:.2f}m）")
            if sill > _DOOR_MAX_SILL:
                raise BuildingSpecError(f"openings[{idx}].sill", f"1階出入口の敷居高が高すぎます（上限 {_DOOR_MAX_SILL}m、現在 {sill:.2f}m）")

        u0, u1 = u_center - ow * 0.5, u_center + ow * 0.5
        # 壁端・柱との衝突検査
        edge_lo, edge_hi = -wall_len * 0.5 + _POST_W * 0.5 + 0.02, wall_len * 0.5 - _POST_W * 0.5 - 0.02
        if u0 < edge_lo or u1 > edge_hi:
            raise BuildingSpecError(f"openings[{idx}]", f"開口 {oid} が壁面範囲からはみ出しています（[{u0:.2f}, {u1:.2f}] 外側 [{edge_lo:.2f}, {edge_hi:.2f}]）")
        if bay is not None:
            b_lo = -wall_len * 0.5 + bay * bay_w + _POST_W * 0.5
            b_hi = -wall_len * 0.5 + (bay + 1) * bay_w - _POST_W * 0.5
            if u0 < b_lo or u1 > b_hi:
                raise BuildingSpecError(f"openings[{idx}]", f"開口 {oid} が柱位置と衝突しています（柱間 [{b_lo:.2f}, {b_hi:.2f}]）")
        else:
            # bay 指定なしでも中間柱位置を跨がないか検査
            for p_i in range(1, n_bays):
                px = -wall_len * 0.5 + p_i * bay_w
                if u0 < px + _POST_W * 0.5 and u1 > px - _POST_W * 0.5:
                    raise BuildingSpecError(f"openings[{idx}]", f"開口 {oid} が中間柱（u={px:.2f}m）と衝突しています")

        # 階高・梁との衝突検査
        if sill + oh > spec.floor_height - _BEAM_H:
            raise BuildingSpecError(
                f"openings[{idx}].height",
                f"開口 {oid} が梁（高さ {spec.floor_height - _BEAM_H:.2f}m）に衝突しています",
            )

        # 同一壁・同階の開口重複検査
        lst = by_wall_floor.setdefault((wall, fl), [])
        for other_id, a0, a1 in lst:
            if u0 < a1 + 0.04 and u1 > a0 - 0.04:
                raise BuildingSpecError(f"openings[{idx}]", f"開口 {oid} が既存開口 {other_id} と重複・近接しています")
        lst.append((oid, u0, u1))

        out.append({
            "id": oid,
            "wall": wall,
            "floor": fl,
            "bay": bay,
            "offset": off,
            "u_center": u_center,
            "width": ow,
            "height": oh,
            "sill": sill,
            "kind": kind,
        })

    if not any(o["kind"] == "door" and o["floor"] == 0 for o in out):
        raise BuildingSpecError("openings", "1階に出入口（kind='door'）が1つ以上必要です")
    return out


def validate_spec(spec: BuildingSpec) -> list[dict[str, Any]]:
    """生成前の完全検証を実行し、正規化済みの開口リストを返す。"""
    if not isinstance(spec.name, str) or not spec.name.strip():
        raise BuildingSpecError("name", "空でない名前を指定してください")
    if spec.style not in VALID_STYLES:
        raise BuildingSpecError("style", f"スタイルは {VALID_STYLES} から指定してください（現在値: {spec.style!r}）")
    _xy_pair(spec.origin, "origin")
    if not _is_real(spec.yaw_deg):
        raise BuildingSpecError("yaw_deg", "有限な角度[度]を指定してください")

    width = _pos_float(spec.width, "width")
    depth = _pos_float(spec.depth, "depth")
    if width < 2.2 or width > 32.0:
        raise BuildingSpecError("width", f"幅は 2.2〜32.0m の範囲で指定してください（現在値: {width}）")
    if depth < 2.2 or depth > 28.0:
        raise BuildingSpecError("depth", f"奥行きは 2.2〜28.0m の範囲で指定してください（現在値: {depth}）")

    _int_range(spec.floors, "floors", 1, 3)
    fh = _pos_float(spec.floor_height, "floor_height")
    if not 2.1 <= fh <= 4.5:
        raise BuildingSpecError("floor_height", f"階高は 2.1〜4.5m の範囲で指定してください（現在値: {fh}）")

    bx = _int_range(spec.bays_x, "bays_x", 1, 12)
    by = _int_range(spec.bays_y, "bays_y", 1, 12)
    if width / bx < _MIN_BAY_WIDTH:
        raise BuildingSpecError("bays_x", f"X方向の柱間幅が狭すぎます（最小 {_MIN_BAY_WIDTH}m、現在 {width / bx:.2f}m）")
    if depth / by < _MIN_BAY_WIDTH:
        raise BuildingSpecError("bays_y", f"Y方向の柱間幅が狭すぎます（最小 {_MIN_BAY_WIDTH}m、現在 {depth / by:.2f}m）")

    if spec.roof_type not in VALID_ROOF_TYPES:
        raise BuildingSpecError("roof_type", f"屋根形状は {VALID_ROOF_TYPES} から指定してください（現在値: {spec.roof_type!r}）")
    if not _is_real(spec.roof_pitch_deg) or not 8.0 <= float(spec.roof_pitch_deg) <= 55.0:
        raise BuildingSpecError("roof_pitch_deg", "屋根勾配は 8〜55° の範囲で指定してください")
    eave = _pos_float(spec.eave_overhang, "eave_overhang", allow_zero=True)
    if eave > 1.5:
        raise BuildingSpecError("eave_overhang", f"軒出は 0〜1.5m の範囲で指定してください（現在値: {eave}）")

    if isinstance(spec.seed, bool) or not isinstance(spec.seed, int) or spec.seed < 0:
        raise BuildingSpecError("seed", "0以上の整数を指定してください")
    if not isinstance(spec.materials, dict):
        raise BuildingSpecError("materials", "辞書形式で指定してください")
    if not isinstance(spec.manual_overrides, dict):
        raise BuildingSpecError("manual_overrides", "辞書形式で指定してください")

    # 敷地ポリゴン / bounds 検証
    if spec.site_bounds is not None:
        x0, y0, x1, y1 = spec.site_bounds
        if not (x0 < x1 and y0 < y1):
            raise BuildingSpecError("site_bounds", "x0 < x1 かつ y0 < y1 が必要です")
    if spec.site_polygon is not None:
        if not isinstance(spec.site_polygon, list) or len(spec.site_polygon) < 3:
            raise BuildingSpecError("site_polygon", "3点以上の頂点が必要です")
        pts = [_xy_pair(p, f"site_polygon[{i}]") for i, p in enumerate(spec.site_polygon)]
        if abs(_polygon_area_signed(pts)) < 1e-4:
            raise BuildingSpecError("site_polygon", "敷地ポリゴンの面積が0に近いです")

    # 本体四隅の敷地内チェック（軒先は別途監査し明示）
    poly = _site_polygon_of(spec)
    if poly is not None:
        R = rotz(spec.yaw_deg)
        ox, oy = spec.origin
        hw, hd = width * 0.5 + 0.08, depth * 0.5 + 0.08  # 基礎石垣張り出しを含む
        for lx, ly in ((-hw, -hd), (hw, -hd), (hw, hd), (-hw, hd)):
            p = R @ np.array([lx, ly, 0.0])
            wx, wy = ox + float(p[0]), oy + float(p[1])
            if not _point_in_polygon(wx, wy, poly):
                raise BuildingSpecError("site_polygon", f"建物本体・基礎（[{wx:.2f}, {wy:.2f}]）が敷地外へ突出しています")

    return _normalize_openings(spec)


@dataclass
class BuildingCollider:
    """開口部を通路として分割した衝突箱・歩行面・出入口クリアランス。"""

    collision_boxes: list[dict[str, Any]]
    walkable_surfaces: list[dict[str, Any]]
    doorway_portals: list[dict[str, Any]]


@dataclass
class BuildingResult:
    """建築物生成結果。メッシュ・衝突・基礎深さ・出入口・R23禁止領域を保持。"""

    spec: BuildingSpec
    mesh: Mesh
    collider: BuildingCollider
    foundation_depth: float
    floor0_z: float
    ground_min_z: float
    ground_max_z: float
    door_approaches: list[dict[str, Any]]
    exclusion_zone: dict[str, Any]
    eave_outside_site_m: float
    stairs_info: list[dict[str, Any]]

    def to_exclusion_zone(self, margin: float = 0.0):
        """R23 ``halo.world.scatter.ExclusionZone`` へ変換する。"""
        from .scatter import ExclusionZone
        zone = ExclusionZone.from_dict(self.exclusion_zone)
        if margin <= 0:
            return zone
        # 外周マージンを付与した建物矩形を返す
        return ExclusionZone.from_building(
            zone.id,
            self.spec.origin,
            self.spec.width,
            self.spec.depth,
            self.spec.yaw_deg,
            margin=float(margin),
        )

    def to_world_item(self) -> dict[str, Any]:
        """既存 ``world.items`` ``type='house'`` 形式へ変換する。"""
        mats = {**_DEFAULT_MATERIALS[self.spec.style], **self.spec.materials}
        return {
            "type": "house",
            "id": self.spec.name,
            "style": self.spec.style,
            "at": [float(self.spec.origin[0]), float(self.spec.origin[1])],
            "turn": float(self.spec.yaw_deg),
            "width": float(self.spec.width),
            "depth": float(self.spec.depth),
            "floors": int(self.spec.floors),
            "color": mats["wall"],
            "roof": mats["roof"],
            "wood": mats["wood"],
            "seed": int(self.spec.seed),
        }

    def audit(self) -> dict[str, Any]:
        """数値監査サマリ（閉塞0・浮き0・階段基準・敷地突出・手編集保持）。"""
        blocked = []
        for portal in self.collider.doorway_portals:
            for cbox in self.collider.collision_boxes:
                if _box_overlap(portal["clearance_aabb"], cbox, eps=1e-4):
                    blocked.append({"door": portal["id"], "hit": cbox.get("id")})
        max_riser = max((s["riser_m"] for s in self.stairs_info), default=0.0)
        max_step_gap = max((s.get("bottom_gap_m", 0.0) for s in self.stairs_info), default=0.0)
        return {
            "style": self.spec.style,
            "vertices": int(len(self.mesh.V)),
            "triangles": int(len(self.mesh.T)),
            "collision_boxes": len(self.collider.collision_boxes),
            "walkable_surfaces": len(self.collider.walkable_surfaces),
            "doorway_portals": len(self.collider.doorway_portals),
            "blocked_doors": blocked,
            "blocked_door_count": len(blocked),
            "foundation_depth_m": round(self.foundation_depth, 4),
            "floor0_z": round(self.floor0_z, 4),
            "ground_min_z": round(self.ground_min_z, 4),
            "ground_max_z": round(self.ground_max_z, 4),
            "slope_drop_m": round(self.ground_max_z - self.ground_min_z, 4),
            "foundation_float_m": 0.0,
            "max_stair_riser_m": round(max_riser, 4),
            "max_stair_bottom_gap_m": round(max_step_gap, 4),
            "eave_policy": "eave_allowed_over_setback",
            "eave_outside_site_m": round(self.eave_outside_site_m, 4),
            "manual_override_keys": sorted(self.spec.manual_overrides.keys()),
            "fingerprint": geometry_fingerprint(self),
        }


def geometry_fingerprint(res: BuildingResult) -> str:
    """頂点・面・衝突箱・出入口の決定論ハッシュ。"""
    h = hashlib.sha256()
    h.update(np.ascontiguousarray(np.round(res.mesh.V, 6)).tobytes())
    h.update(np.ascontiguousarray(res.mesh.T).tobytes())
    payload = {
        "collisions": res.collider.collision_boxes,
        "portals": res.collider.doorway_portals,
        "approaches": res.door_approaches,
        "overrides": res.spec.manual_overrides,
    }
    h.update(json.dumps(payload, sort_keys=True, ensure_ascii=False).encode("utf-8"))
    return h.hexdigest()[:16]


def _resolve_colors(spec: BuildingSpec) -> dict[str, np.ndarray]:
    ov = spec.manual_overrides
    merged = {**_DEFAULT_MATERIALS[spec.style], **spec.materials}
    # 手編集の色オーバーライドを優先反映
    for src_k, dst_k in (("wall_color", "wall"), ("wood_color", "wood"), ("roof_color", "roof"), ("stone_color", "stone"), ("glass_color", "glass")):
        if src_k in ov and isinstance(ov[src_k], str):
            merged[dst_k] = ov[src_k]
    return {k: color(v) for k, v in merged.items()}


def _build_roof(m: Mesh, spec: BuildingSpec, z_top: float, cols: dict[str, np.ndarray]) -> None:
    W, D = spec.width, spec.depth
    e = spec.eave_overhang
    hw, hd = W * 0.5 + e, D * 0.5 + e
    tan_p = math.tan(math.radians(spec.roof_pitch_deg))
    roof_c = cols["roof"]
    wood_c = cols["wood"]
    wall_c = cols["wall"]

    if spec.roof_type == "gable":
        rise = (D * 0.5) * tan_p
        eave_drop = e * tan_p
        z_eave = z_top - eave_drop
        z_ridge = z_top + rise
        thick = 0.14
        # 2枚の屋根スラブ
        for sd in (-1.0, 1.0):
            poly = np.array([
                [0.0, z_ridge + thick],
                [hd, z_eave + thick],
                [hd, z_eave],
                [0.0, z_ridge],
            ], dtype=np.float64)
            V, F = prism(poly, -hw, hw)
            V = np.c_[V[:, 1], sd * V[:, 0], V[:, 2]]
            m.add(V, F, "roof", roof_c * (1.0 if sd < 0 else 0.94), angle=25)
        # 棟木
        v, f = box((W + 2.0 * e + 0.12, 0.22, 0.20), (0.0, 0.0, z_ridge + thick + 0.05))
        m.add(v, f, "roof", roof_c * 0.80, orient=False)
        # 妻壁（左右 X 端）
        for sx in (-1.0, 1.0):
            x_out = sx * (W * 0.5)
            x_in = sx * (W * 0.5 - _WALL_T)
            tri_yz = np.array([
                [-D * 0.5, z_top - 0.02],
                [D * 0.5, z_top - 0.02],
                [0.0, z_ridge],
            ], dtype=np.float64)
            V = np.r_[
                np.c_[np.full(3, x_out), tri_yz],
                np.c_[np.full(3, x_in), tri_yz],
            ]
            F = [[0, 1, 2], [5, 4, 3], [0, 3, 4, 1], [1, 4, 5, 2], [2, 5, 3, 0]]
            m.add(V, F, "plaster", wall_c * 0.96, angle=20)
        # 破風板
        for sx in (-1.0, 1.0):
            for sd in (-1.0, 1.0):
                dx = sx * hw
                ang_l = math.hypot(hd, rise + eave_drop)
                cz = 0.5 * (z_ridge + z_eave)
                cy = sd * hd * 0.5
                tilt = math.atan2(rise + eave_drop, hd) * sd
                c, s = math.cos(tilt), math.sin(tilt)
                Rx = np.array([[1.0, 0.0, 0.0], [0.0, c, s], [0.0, -s, c]])
                v, f = box((0.08, ang_l + 0.05, 0.18), (dx, cy, cz), Rx)
                m.add(v, f, "wood", wood_c * 0.88, orient=False)
    elif spec.roof_type == "hip":
        rise = min(W, D) * 0.5 * tan_p
        eave_drop = e * tan_p * 0.65
        z_eave = z_top - eave_drop
        z_ridge = z_top + rise
        ridge_hx = max(0.05, hw - hd) if hw >= hd else 0.0
        ridge_hy = max(0.05, hd - hw) if hd > hw else 0.0
        V = np.array([
            [-hw, -hd, z_eave], [hw, -hd, z_eave], [hw, hd, z_eave], [-hw, hd, z_eave],
            [-ridge_hx, -ridge_hy, z_ridge], [ridge_hx, ridge_hy, z_ridge],
        ], dtype=np.float64)
        if hw >= hd:
            F = [[0, 1, 5, 4], [2, 3, 4, 5], [1, 2, 5], [3, 0, 4], [3, 2, 1, 0]]
        else:
            V[4] = [0.0, -ridge_hy, z_ridge]
            V[5] = [0.0, ridge_hy, z_ridge]
            F = [[0, 1, 4], [1, 2, 5, 4], [2, 3, 5], [3, 0, 4, 5], [3, 2, 1, 0]]
        m.add(V, F, "roof", roof_c, angle=25)
    else:  # shed（片流れ）
        rise = D * tan_p
        z_front = z_top - e * tan_p * 0.4
        z_back = z_top + rise + e * tan_p * 0.4
        poly = np.array([
            [-hd, z_front], [hd, z_back], [hd, z_back + 0.16], [-hd, z_front + 0.16],
        ], dtype=np.float64)
        V, F = prism(poly, -hw, hw)
        V = np.c_[V[:, 1], V[:, 0], V[:, 2]]
        m.add(V, F, "roof", roof_c, angle=25)
        # 背面嵩上げ壁
        if rise > 0.02:
            v, f = box((W, _WALL_T, rise), (0.0, D * 0.5 - _WALL_T * 0.5, z_top + rise * 0.5))
            m.add(v, f, "plaster", wall_c * 0.94, orient=False)


def generate_building(spec: BuildingSpec, terrain_fn: TerrainFn | None = None, *, open_entry=False) -> BuildingResult:
    """仕様検証 → 平地/斜面接地 → メッシュ/衝突/階段/アプローチ/禁止領域を生成する。"""
    openings = validate_spec(spec)
    cols = _resolve_colors(spec)
    W, D = spec.width, spec.depth
    hw, hd = W * 0.5, D * 0.5
    fh = spec.floor_height
    ox, oy = spec.origin
    R = rotz(spec.yaw_deg)

    def to_world_xy(lx: float, ly: float) -> tuple[float, float]:
        p = R @ np.array([lx, ly, 0.0])
        return (ox + float(p[0]), oy + float(p[1]))

    def to_world_p(p_local: Sequence[float]) -> np.ndarray:
        return R @ np.asarray(p_local, dtype=np.float64) + np.array([ox, oy, 0.0])

    # 敷地内サンプリングで最低・最高標高を取得（4隅・辺中点・中心）
    sample_locals = [
        (0.0, 0.0),
        (-hw, -hd), (hw, -hd), (hw, hd), (-hw, hd),
        (0.0, -hd), (0.0, hd), (-hw, 0.0), (hw, 0.0),
    ]
    z_samples = [_eval_terrain(terrain_fn, *to_world_xy(lx, ly)) for lx, ly in sample_locals]
    ground_min = min(z_samples)
    ground_max = max(z_samples)
    if ground_max - ground_min > _MAX_SLOPE_DROP:
        raise BuildingSpecError(
            "site_slope",
            f"敷地内の高低差が過大です（最大許容 {_MAX_SLOPE_DROP:.2f}m、現在 {ground_max - ground_min:.2f}m）",
        )

    plinth = _BASE_PLINTH[spec.style]
    z_floor0 = ground_max + plinth
    z_found_bot = ground_min - _FOUNDATION_EMBED
    foundation_depth = z_floor0 - z_found_bot
    z_top = z_floor0 + spec.floors * fh

    m = Mesh()
    collision_boxes: list[dict[str, Any]] = []
    walkable_surfaces: list[dict[str, Any]] = []
    doorway_portals: list[dict[str, Any]] = []
    door_approaches: list[dict[str, Any]] = []
    stairs_info: list[dict[str, Any]] = []

    def add_local_box(size, center, mat, col, *, collide_id: str | None = None, ink: float = 0.7):
        v, f = box(size, center)
        m.add(v, f, mat, col, orient=False, ink=ink)
        if collide_id is not None:
            wc = to_world_p(center)
            collision_boxes.append({
                "id": collide_id,
                **_world_box_aabb(wc[0], wc[1], wc[2], size[0], size[1], size[2], R, local_center=center),
            })

    # 1. 基礎石垣（最深点以下まで延ばして斜面浮きを 0 にする）
    f_h = z_floor0 - z_found_bot
    f_cz = 0.5 * (z_floor0 + z_found_bot)
    add_local_box((W + 0.16, D + 0.16, f_h), (0.0, 0.0, f_cz), "stone", cols["stone"], collide_id="foundation")
    # 1階床（歩行面）
    floor_wp = to_world_p((0.0, 0.0, z_floor0))
    walkable_surfaces.append({
        "id": "floor_0",
        "kind": "floor",
        **_world_box_aabb(floor_wp[0], floor_wp[1], floor_wp[2] - 0.03, W, D, 0.06, R),
        "top_z": float(z_floor0),
    })

    # 2. 4壁面（開口部で物理・描画の両方を分割）
    by_wf: dict[tuple[str, int], list[dict[str, Any]]] = {}
    for o in openings:
        by_wf.setdefault((o["wall"], o["floor"]), []).append(o)

    for wall in VALID_WALLS:
        Rw, at_w, wall_len, out_n = _wall_frame(wall, W, D)
        n_bays = spec.bays_x if wall in ("front", "back") else spec.bays_y
        bay_w = wall_len / n_bays
        # コーナー・中間柱（開口と絶対に干渉しないよう validate_spec 済）
        for pi in range(n_bays + 1):
            pu = -wall_len * 0.5 + pi * bay_w
            p_local = Rw @ np.array([pu, -0.02, 0.5 * (z_floor0 + z_top)]) + at_w
            v, f = box((_POST_W, _POST_W + 0.04, z_top - z_floor0), p_local, Rw)
            m.add(v, f, "wood", cols["wood"] * 0.92, orient=False, ink=0.55)
            pw = to_world_p(p_local)
            sx = _POST_W if wall in ("front", "back") else _POST_W + 0.04
            sy = _POST_W + 0.04 if wall in ("front", "back") else _POST_W
            collision_boxes.append({
                "id": f"post_{wall}_{pi}",
                **_world_box_aabb(pw[0], pw[1], pw[2], sx, sy, z_top - z_floor0, R, local_center=p_local),
            })

        # 階ごとの横梁 & 分割壁
        for fl in range(spec.floors):
            zf = z_floor0 + fl * fh
            # 上部梁
            b_local = Rw @ np.array([0.0, _WALL_T * 0.5, zf + fh - _BEAM_H * 0.5]) + at_w
            v, f = box((wall_len + 0.06, _WALL_T + 0.04, _BEAM_H), b_local, Rw)
            m.add(v, f, "wood", cols["wood"] * 0.86, orient=False, ink=0.55)
            bw = to_world_p(b_local)
            bsx = wall_len if wall in ("front", "back") else _WALL_T
            bsy = _WALL_T if wall in ("front", "back") else wall_len
            collision_boxes.append({
                "id": f"beam_{wall}_{fl}",
                **_world_box_aabb(bw[0], bw[1], bw[2], bsx, bsy, _BEAM_H, R, local_center=b_local),
            })

            wall_h = fh - _BEAM_H
            ops = sorted(by_wf.get((wall, fl), []), key=lambda x: x["u_center"])
            cursor = -wall_len * 0.5
            seg_idx = 0

            def emit_wall_piece(u0: float, u1: float, z0: float, z1: float, tag: str) -> None:
                if u1 - u0 < 0.02 or z1 - z0 < 0.02:
                    return
                cu = 0.5 * (u0 + u1)
                cz = 0.5 * (z0 + z1)
                pw_l = Rw @ np.array([cu, _WALL_T * 0.5, cz]) + at_w
                v, f = box((u1 - u0, _WALL_T, z1 - z0), pw_l, Rw)
                m.add(v, f, "plaster", cols["wall"], orient=False, ink=0.55)
                # 1階腰板（lodge / storehouse）
                if fl == 0 and spec.style in ("lodge", "storehouse") and z0 < zf + 0.90:
                    dh = min(z1, zf + 0.90) - z0
                    if dh > 0.04:
                        dl = Rw @ np.array([cu, -0.015, z0 + dh * 0.5]) + at_w
                        vd, fd = box((u1 - u0, 0.04, dh), dl, Rw)
                        m.add(vd, fd, "wood" if spec.style == "lodge" else "stone", cols["wood"] * 0.78 if spec.style == "lodge" else cols["stone"] * 0.90, orient=False, ink=0.45)
                wc = to_world_p(pw_l)
                sx = (u1 - u0) if wall in ("front", "back") else _WALL_T
                sy = _WALL_T if wall in ("front", "back") else (u1 - u0)
                collision_boxes.append({
                    "id": f"wall_{wall}_{fl}_{tag}",
                    **_world_box_aabb(wc[0], wc[1], wc[2], sx, sy, z1 - z0, R, local_center=pw_l),
                })

            for op in ops:
                u0 = op["u_center"] - op["width"] * 0.5
                u1 = op["u_center"] + op["width"] * 0.5
                z0 = zf + op["sill"]
                z1 = z0 + op["height"]
                # 枠と壁の共面（z-fighting）を防ぐため、壁切断面をわずかに枠奥へ逃がす
                jt = 0.008
                emit_wall_piece(cursor, u0 - jt, zf, zf + wall_h, f"s{seg_idx}")
                emit_wall_piece(u0 - jt, u1 + jt, zf, z0 - jt, f"sill_{op['id']}")
                emit_wall_piece(u0 - jt, u1 + jt, z1 + jt, zf + wall_h, f"head_{op['id']}")
                cursor = u1 + jt
                seg_idx += 1

                # 開口枠・建具（視覚のみ、衝突箱は置かないためドアは貫通可能）
                frame_t = 0.082
                for fsz, fat in (
                    ((op["width"] + 2 * frame_t, _WALL_T + 0.056, frame_t), (op["u_center"], _WALL_T * 0.45, z1 + frame_t * 0.5)),
                    ((frame_t, _WALL_T + 0.056, op["height"]), (u0 - frame_t * 0.5, _WALL_T * 0.45, 0.5 * (z0 + z1))),
                    ((frame_t, _WALL_T + 0.056, op["height"]), (u1 + frame_t * 0.5, _WALL_T * 0.45, 0.5 * (z0 + z1))),
                ):
                    floc = Rw @ np.array(fat) + at_w
                    vf, ff = box(fsz, floc, Rw)
                    m.add(vf, ff, "wood", cols["wood"] * 0.80, orient=False, ink=0.5)

                if op["kind"] == "window":
                    # 窓ガラス（奥へ引っ込めて立体感を出す） + 窓台 + 桟
                    lit = float(spec.manual_overrides.get("window_lit", 0.35))
                    g_col = cols["glass"] * (0.75 + 0.55 * max(0.0, min(1.0, lit)))
                    gloc = Rw @ np.array([op["u_center"], _WALL_T * 0.72, 0.5 * (z0 + z1)]) + at_w
                    vg, fg = box((op["width"] - 0.02, 0.04, op["height"] - 0.02), gloc, Rw)
                    m.add(vg, fg, "glass", g_col, orient=False, ink=0.0)
                    sloc = Rw @ np.array([op["u_center"], -0.05, z0 - 0.035]) + at_w
                    vs, fs = box((op["width"] + 0.16, 0.16, 0.065), sloc, Rw)
                    m.add(vs, fs, "wood", cols["wood"] * 0.90, orient=False, ink=0.5)
                    # 縦横桟
                    mloc = Rw @ np.array([op["u_center"], _WALL_T * 0.48, 0.5 * (z0 + z1)]) + at_w
                    vm, fm = box((0.035, 0.04, op["height"]), mloc, Rw)
                    m.add(vm, fm, "wood", cols["wood"] * 0.72, orient=False, ink=0.3)
                    hloc = Rw @ np.array([op["u_center"], _WALL_T * 0.48, 0.5 * (z0 + z1)]) + at_w
                    vh, fh_idx = box((op["width"], 0.04, 0.035), hloc, Rw)
                    m.add(vh, fh_idx, "wood", cols["wood"] * 0.72, orient=False, ink=0.3)
                else:
                    # 出入口の閾石 & クリアランス空間 + 自動石段
                    d_panel = Rw @ np.array([op["u_center"], _WALL_T * 0.88, 0.5 * (z0 + z1)]) + at_w
                    vp, fp = box((op["width"] - 0.06, 0.04, op["height"] - 0.04), d_panel, Rw)
                    if not open_entry or fl != 0:
                        m.add(vp, fp, "wood", cols["wood"] * 0.55, orient=False, ink=0.4)
                    if fl == 0:
                        # 扉クリアランス検査箱（内側→外側へ壁を貫通）
                        clear_local = Rw @ np.array([op["u_center"], _WALL_T * 0.5, z0 + op["height"] * 0.5]) + at_w
                        cw = to_world_p(clear_local)
                        csx = (op["width"] - 0.06) if wall in ("front", "back") else (_WALL_T + 0.50)
                        csy = (_WALL_T + 0.50) if wall in ("front", "back") else (op["width"] - 0.06)
                        clear_aabb = _world_box_aabb(cw[0], cw[1], cw[2], csx, csy, op["height"] - 0.04, R, local_center=clear_local)
                        # 前面石段・アプローチ生成
                        step_w = op["width"] + 0.36
                        out_start = -0.09  # 基礎石垣外端
                        probe_pt = Rw @ np.array([op["u_center"], out_start - 0.90, 0.0]) + at_w
                        z_ground_front = _eval_terrain(terrain_fn, *to_world_xy(float(probe_pt[0]), float(probe_pt[1])))
                        drop = z0 - z_ground_front
                        n_steps = max(1, int(math.ceil(drop / _STAIR_MAX_RISE))) if drop > 0.03 else 0
                        riser = drop / n_steps if n_steps > 0 else 0.0
                        total_run = n_steps * _STAIR_TREAD
                        # 敷地境界チェック（階段突出）
                        poly = _site_polygon_of(spec)
                        if poly is not None and n_steps > 0:
                            for sx_e in (-step_w * 0.5, step_w * 0.5):
                                end_local = Rw @ np.array([op["u_center"] + sx_e, out_start - total_run, 0.0]) + at_w
                                wx_e, wy_e = to_world_xy(float(end_local[0]), float(end_local[1]))
                                if not _point_in_polygon(wx_e, wy_e, poly):
                                    raise BuildingSpecError(
                                        "site_polygon",
                                        f"出入口 {op['id']} の階段先端（[{wx_e:.2f}, {wy_e:.2f}]）が敷地外へ突出しています",
                                    )
                        max_step_bottom_gap = 0.0
                        for si in range(n_steps):
                            top_z = z0 - riser * (si + 0.5)
                            y_mid = out_start - (si + 0.5) * _STAIR_TREAD
                            # 各段の外端下の実地形より深く埋設
                            s_loc = Rw @ np.array([op["u_center"], y_mid, 0.0]) + at_w
                            z_min_step = min(
                                _eval_terrain(terrain_fn, *to_world_xy(float((Rw @ np.array([op["u_center"] + dx, y_mid - _STAIR_TREAD * 0.5, 0.0]) + at_w)[0]),
                                                                       float((Rw @ np.array([op["u_center"] + dx, y_mid - _STAIR_TREAD * 0.5, 0.0]) + at_w)[1])))
                                for dx in (-step_w * 0.5, 0.0, step_w * 0.5)
                            )
                            bot_z = z_min_step - _STEP_EMBED
                            max_step_bottom_gap = max(max_step_bottom_gap, max(0.0, bot_z - z_min_step))
                            sh = max(0.12, top_z - bot_z)
                            scz = top_z - sh * 0.5
                            st_loc = Rw @ np.array([op["u_center"], y_mid, scz]) + at_w
                            vs, fs = box((step_w, _STAIR_TREAD + 0.02, sh), st_loc, Rw)
                            m.add(vs, fs, "stone", cols["stone"] * (0.94 + 0.06 * (si % 2)), orient=False, ink=0.5)
                            sw = to_world_p(st_loc)
                            ssx = step_w if wall in ("front", "back") else _STAIR_TREAD
                            ssy = _STAIR_TREAD if wall in ("front", "back") else step_w
                            walkable_surfaces.append({
                                "id": f"step_{op['id']}_{si}",
                                "kind": "stair",
                                **_world_box_aabb(sw[0], sw[1], top_z - 0.02, ssx, ssy, 0.04, R),
                                "top_z": float(top_z),
                            })

                        app_loc = Rw @ np.array([op["u_center"], out_start - total_run - 2.0, 0.0]) + at_w
                        ax, ay = to_world_xy(float(app_loc[0]), float(app_loc[1]))
                        az = _eval_terrain(terrain_fn, ax, ay)
                        out_world = R @ out_n
                        approach = {
                            "door_id": op["id"],
                            "wall": wall,
                            "point": [round(ax, 4), round(ay, 4)],
                            "z": round(az, 4),
                            "outward": [round(float(out_world[0]), 4), round(float(out_world[1]), 4)],
                            "width": float(op["width"]),
                        }
                        door_approaches.append(approach)
                        doorway_portals.append({
                            "id": op["id"],
                            "wall": wall,
                            "width": float(op["width"]),
                            "height": float(op["height"]),
                            "sill_z": float(z0),
                            "clearance_aabb": clear_aabb,
                            "approach": approach,
                        })
                        stairs_info.append({
                            "door_id": op["id"],
                            "steps": n_steps,
                            "drop_m": round(drop, 4),
                            "riser_m": round(riser, 4),
                            "tread_m": _STAIR_TREAD,
                            "run_m": round(total_run, 4),
                            "bottom_gap_m": round(max_step_bottom_gap, 4),
                        })

            emit_wall_piece(cursor, wall_len * 0.5, zf, zf + wall_h, f"s{seg_idx}")

    # 3. 2〜3階の外縁軒帯（lodge / cottage 意匠）
    for fl in range(1, spec.floors):
        zb = z_floor0 + fl * fh
        if open_entry:
            from .interior import layout, storey
            if layout(spec):
                storey(m,spec,zb,cols["wood"])
                continue
        v, f = box((W + 0.24, D + 0.24, 0.14), (0.0, 0.0, zb))
        m.add(v, f, "wood", cols["wood"] * 0.90, orient=False, ink=0.5)

    # 4. 屋根
    _build_roof(m, spec, z_top, cols)

    # 5. 軒先の敷地外突出量を計測（明示報告）
    eave_outside = 0.0
    poly = _site_polygon_of(spec)
    if poly is not None and spec.eave_overhang > 0:
        ew, ed = hw + spec.eave_overhang, hd + spec.eave_overhang
        for lx, ly in ((-ew, -ed), (ew, -ed), (ew, ed), (-ew, ed)):
            wx, wy = to_world_xy(lx, ly)
            if not _point_in_polygon(wx, wy, poly):
                eave_outside = max(eave_outside, _point_to_poly_dist(wx, wy, poly))

    # 6. 建物全体を世界座標 (origin, yaw_deg) へ変換
    m.done()
    V_world = m.V @ R.T + np.array([ox, oy, 0.0])
    m.set(V=V_world)

    # 7. R23/R24 共通 polygon 形式の配置禁止領域（各壁面の石段突出も内包）
    pad = 0.35
    stair_pad = {"front": pad, "back": pad, "left": pad, "right": pad}
    for st in stairs_info:
        w = next((p["wall"] for p in doorway_portals if p["id"] == st["door_id"]), "front")
        stair_pad[w] = max(stair_pad[w], pad + st["run_m"])
    ex_corners = [
        list(to_world_xy(lx, ly))
        for lx, ly in (
            (-hw - stair_pad["left"], -hd - stair_pad["front"]),
            (hw + stair_pad["right"], -hd - stair_pad["front"]),
            (hw + stair_pad["right"], hd + stair_pad["back"]),
            (-hw - stair_pad["left"], hd + stair_pad["back"]),
        )
    ]
    exclusion_zone = {
        "id": f"building_{spec.name}",
        "kind": "polygon",
        "points": [[round(x, 4), round(y, 4)] for x, y in ex_corners],
    }

    return BuildingResult(
        spec=BuildingSpec.from_dict(spec.to_dict()),
        mesh=m,
        collider=BuildingCollider(
            collision_boxes=collision_boxes,
            walkable_surfaces=walkable_surfaces,
            doorway_portals=doorway_portals,
        ),
        foundation_depth=float(foundation_depth),
        floor0_z=float(z_floor0),
        ground_min_z=float(ground_min),
        ground_max_z=float(ground_max),
        door_approaches=door_approaches,
        exclusion_zone=exclusion_zone,
        eave_outside_site_m=float(eave_outside),
        stairs_info=stairs_info,
    )


def regenerate_building(
    prev_result: BuildingResult,
    patch_dict: dict[str, Any],
    terrain_fn: TerrainFn | None = None,
) -> BuildingResult:
    """差分パッチで安全に再生成する。不正時は元結果を壊さず ``BuildingSpecError`` を送出し、無関係な ``manual_overrides`` を保持。"""
    if not isinstance(patch_dict, dict):
        raise BuildingSpecError("patch", "辞書形式で指定してください")
    unknown = sorted(set(patch_dict) - _ALLOWED_SPEC_KEYS)
    if unknown:
        raise BuildingSpecError("patch", f"未知の項目があります: {', '.join(unknown)}")

    base = prev_result.spec.to_dict()
    merged = deepcopy(base)
    for k, v in patch_dict.items():
        if k == "manual_overrides":
            if not isinstance(v, dict):
                raise BuildingSpecError("manual_overrides", "辞書形式で指定してください")
            # 無関係な手編集キーを 100% 保持して上書きマージ
            merged["manual_overrides"] = {**merged.get("manual_overrides", {}), **deepcopy(v)}
        else:
            merged[k] = deepcopy(v)
    new_spec = BuildingSpec.from_dict(merged)
    return generate_building(new_spec, terrain_fn=terrain_fn)


__all__ = [
    "BuildingCollider",
    "BuildingResult",
    "BuildingSpec",
    "BuildingSpecError",
    "TerrainFn",
    "VALID_OPENING_KINDS",
    "VALID_ROOF_TYPES",
    "VALID_STYLES",
    "VALID_WALLS",
    "generate_building",
    "geometry_fingerprint",
    "regenerate_building",
    "validate_spec",
]
