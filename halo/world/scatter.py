# Copyright (c) 2026 Lida
"""R23: 植生・岩石ブラシと配置禁止領域（純Python + NumPy、Windows / macOS / Linux 共通）。

共有規約:
- chunk_of(x, y, chunk_size) -> (int(math.floor(x / chunk_size)), int(math.floor(y / chunk_size)))
- 配置禁止領域（R23・R24共通）:
  - {"id": str, "kind": "circle", "center": [x, y], "radius": r}
  - {"id": str, "kind": "polygon", "points": [[x, y], ...]}
  - {"id": str, "kind": "corridor", "points": [[x, y], ...], "half_width": w}
"""
from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass
import hashlib
import math
from typing import Callable, Iterable, Sequence
import zlib

import numpy as np

from ..core.geom import Material, Part, normals, unit

ChunkId = tuple[int, int]
HeightFn = Callable[[float, float], float]
NormalFn = Callable[[float, float], Sequence[float]]


def _is_real(v: object) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(float(v))


def _pos_float(v: object, name: str, *, allow_zero: bool = False) -> float:
    if not _is_real(v):
        raise ValueError(f"{name} は有限の数で指定してください（実際: {v!r}）")
    f = float(v)
    if (allow_zero and f < 0.0) or (not allow_zero and f <= 0.0):
        op = "0 以上" if allow_zero else "正の値"
        raise ValueError(f"{name} は {op} で指定してください（実際: {f}）")
    return f


def _xy(p: Sequence[float], name: str = "座標") -> tuple[float, float]:
    if isinstance(p, (str, bytes)) or not hasattr(p, "__len__") or len(p) != 2:
        raise ValueError(f"{name} は [x, y] の2要素で指定してください（実際: {p!r}）")
    if not (_is_real(p[0]) and _is_real(p[1])):
        raise ValueError(f"{name} の要素は有限の数で指定してください（実際: {p!r}）")
    return (float(p[0]), float(p[1]))


def _polyline(points: Sequence[Sequence[float]], name: str, *, min_len: int = 1) -> tuple[tuple[float, float], ...]:
    if isinstance(points, (str, bytes)) or not hasattr(points, "__len__") or len(points) < min_len:
        raise ValueError(f"{name} は {min_len} 点以上の [x, y] 列で指定してください")
    return tuple(_xy(p, f"{name}[{i}]") for i, p in enumerate(points))


def chunk_of(x: float, y: float, chunk_size: float) -> ChunkId:
    """世界座標 (x, y) が属する区画番号を返す（右手系 +Z 上、m 単位）。"""
    cs = _pos_float(chunk_size, "chunk_size")
    if not (_is_real(x) and _is_real(y)):
        raise ValueError(f"座標 (x, y) は有限の数で指定してください（実際: {(x, y)!r}）")
    return (int(math.floor(float(x) / cs)), int(math.floor(float(y) / cs)))


def _dist_to_segments_xy(px: np.ndarray, py: np.ndarray, pts: np.ndarray) -> np.ndarray:
    """各点 (px, py) から折れ線 pts (M, 2) までの最短距離。M==1 なら点距離。"""
    if len(pts) == 1:
        return np.hypot(px - pts[0, 0], py - pts[0, 1])
    best = np.full(px.shape, np.inf, dtype=np.float64)
    for i in range(len(pts) - 1):
        ax, ay = float(pts[i, 0]), float(pts[i, 1])
        bx, by = float(pts[i + 1, 0]), float(pts[i + 1, 1])
        dx, dy = bx - ax, by - ay
        denom = dx * dx + dy * dy
        if denom <= 1e-24:
            d = np.hypot(px - ax, py - ay)
        else:
            t = np.clip(((px - ax) * dx + (py - ay) * dy) / denom, 0.0, 1.0)
            cx, cy = ax + t * dx, ay + t * dy
            d = np.hypot(px - cx, py - cy)
        best = np.minimum(best, d)
    return best


def _points_in_polygon(px: np.ndarray, py: np.ndarray, poly: np.ndarray) -> np.ndarray:
    """Ray-casting 法による多角形内外判定（境界点は別途距離で判定）。"""
    n = len(poly)
    inside = np.zeros(px.shape, dtype=bool)
    j = n - 1
    for i in range(n):
        xi, yi = float(poly[i, 0]), float(poly[i, 1])
        xj, yj = float(poly[j, 0]), float(poly[j, 1])
        cond = ((yi > py) != (yj > py)) & (
            px < (xj - xi) * (py - yi) / np.where(np.abs(yj - yi) < 1e-24, 1e-24, yj - yi) + xi
        )
        inside ^= cond
        j = i
    return inside


def _estimate_normal(height_fn: HeightFn, x: float, y: float, eps: float = 0.25) -> tuple[float, float, float]:
    hxp = float(height_fn(x + eps, y))
    hxm = float(height_fn(x - eps, y))
    hyp = float(height_fn(x, y + eps))
    hym = float(height_fn(x, y - eps))
    dhdx = (hxp - hxm) / (2.0 * eps)
    dhdy = (hyp - hym) / (2.0 * eps)
    nx, ny, nz = -dhdx, -dhdy, 1.0
    inv = 1.0 / max(math.sqrt(nx * nx + ny * ny + nz * nz), 1e-12)
    return (nx * inv, ny * inv, nz * inv)


@dataclass(frozen=True)
class ExclusionZone:
    """配置禁止領域（circle / polygon / corridor、R23・R24 共通形式）。"""

    id: str
    kind: str
    center: tuple[float, float] | None = None
    radius: float | None = None
    points: tuple[tuple[float, float], ...] | None = None
    half_width: float | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.id, str) or not self.id.strip():
            raise ValueError("ExclusionZone.id は空でない文字列が必要です")
        if self.kind == "circle":
            if self.center is None or self.radius is None:
                raise ValueError(f"{self.id}: circle には center と radius が必要です")
            object.__setattr__(self, "center", _xy(self.center, f"{self.id}.center"))
            object.__setattr__(self, "radius", _pos_float(self.radius, f"{self.id}.radius", allow_zero=True))
            object.__setattr__(self, "points", None)
            object.__setattr__(self, "half_width", None)
        elif self.kind == "polygon":
            if self.points is None:
                raise ValueError(f"{self.id}: polygon には points が必要です")
            object.__setattr__(self, "points", _polyline(self.points, f"{self.id}.points", min_len=3))
            object.__setattr__(self, "center", None)
            object.__setattr__(self, "radius", None)
            object.__setattr__(self, "half_width", None)
        elif self.kind == "corridor":
            if self.points is None or self.half_width is None:
                raise ValueError(f"{self.id}: corridor には points と half_width が必要です")
            object.__setattr__(self, "points", _polyline(self.points, f"{self.id}.points", min_len=2))
            object.__setattr__(
                self, "half_width", _pos_float(self.half_width, f"{self.id}.half_width", allow_zero=True)
            )
            object.__setattr__(self, "center", None)
            object.__setattr__(self, "radius", None)
        else:
            raise ValueError(f"{self.id}: 未対応の禁止領域種別です: {self.kind!r}")

    @classmethod
    def from_circle(cls, zone_id: str, center: Sequence[float], radius: float) -> ExclusionZone:
        return cls(id=zone_id, kind="circle", center=_xy(center), radius=float(radius))

    @classmethod
    def from_polygon(cls, zone_id: str, points: Sequence[Sequence[float]]) -> ExclusionZone:
        return cls(id=zone_id, kind="polygon", points=_polyline(points, f"{zone_id}.points", min_len=3))

    @classmethod
    def from_corridor(cls, zone_id: str, points: Sequence[Sequence[float]], half_width: float) -> ExclusionZone:
        return cls(
            id=zone_id,
            kind="corridor",
            points=_polyline(points, f"{zone_id}.points", min_len=2),
            half_width=float(half_width),
        )

    @classmethod
    def from_road(cls, zone_id: str, points: Sequence[Sequence[float]], width: float, margin: float = 0.0) -> ExclusionZone:
        w = _pos_float(width, f"{zone_id}.width", allow_zero=True)
        m = _pos_float(margin, f"{zone_id}.margin", allow_zero=True)
        return cls.from_corridor(zone_id, points, w * 0.5 + m)

    @classmethod
    def from_bridge(
        cls, zone_id: str, points: Sequence[Sequence[float]], width: float, margin: float = 0.0
    ) -> ExclusionZone:
        w = _pos_float(width, f"{zone_id}.width", allow_zero=True)
        m = _pos_float(margin, f"{zone_id}.margin", allow_zero=True)
        return cls.from_corridor(zone_id, points, w * 0.5 + m)

    @classmethod
    def from_building(
        cls,
        zone_id: str,
        center: Sequence[float],
        width: float,
        depth: float,
        yaw_deg: float = 0.0,
        margin: float = 0.0,
    ) -> ExclusionZone:
        cx, cy = _xy(center, f"{zone_id}.center")
        hw = _pos_float(width, f"{zone_id}.width") * 0.5 + _pos_float(margin, f"{zone_id}.margin", allow_zero=True)
        hd = _pos_float(depth, f"{zone_id}.depth") * 0.5 + float(margin)
        if not _is_real(yaw_deg):
            raise ValueError(f"{zone_id}.yaw_deg は有限の数が必要です")
        rad = math.radians(float(yaw_deg))
        c, s = math.cos(rad), math.sin(rad)
        corners = [
            (cx + c * lx - s * ly, cy + s * lx + c * ly)
            for lx, ly in ((-hw, -hd), (hw, -hd), (hw, hd), (-hw, hd))
        ]
        return cls.from_polygon(zone_id, corners)

    @classmethod
    def from_freehand(
        cls, zone_id: str, points: Sequence[Sequence[float]], half_width: float | None = None
    ) -> ExclusionZone:
        if half_width is not None:
            return cls.from_corridor(zone_id, points, half_width)
        return cls.from_polygon(zone_id, points)

    def contains_xy(self, px: np.ndarray, py: np.ndarray, margin: float = 0.0) -> np.ndarray:
        m = _pos_float(margin, f"{self.id}.margin", allow_zero=True)
        px = np.asarray(px, dtype=np.float64)
        py = np.asarray(py, dtype=np.float64)
        if self.kind == "circle":
            cx, cy = self.center
            return np.hypot(px - cx, py - cy) <= (self.radius + m + 1e-12)
        if self.kind == "corridor":
            pts = np.asarray(self.points, dtype=np.float64)
            return _dist_to_segments_xy(px, py, pts) <= (self.half_width + m + 1e-12)
        # polygon
        pts = np.asarray(self.points, dtype=np.float64)
        inside = _points_in_polygon(px, py, pts)
        if m >= 0.0:
            closed = np.vstack([pts, pts[:1]])
            edge_dist = _dist_to_segments_xy(px, py, closed)
            return inside | (edge_dist <= m + 1e-12)
        return inside

    def contains(self, x: float, y: float, margin: float = 0.0) -> bool:
        if not (_is_real(x) and _is_real(y)):
            raise ValueError(f"座標 (x, y) は有限の数で指定してください（実際: {(x, y)!r}）")
        return bool(self.contains_xy(np.array([float(x)]), np.array([float(y)]), margin=margin)[0])

    def to_dict(self) -> dict:
        if self.kind == "circle":
            return {"id": self.id, "kind": "circle", "center": [self.center[0], self.center[1]], "radius": self.radius}
        if self.kind == "corridor":
            return {
                "id": self.id,
                "kind": "corridor",
                "points": [[p[0], p[1]] for p in self.points],
                "half_width": self.half_width,
            }
        return {"id": self.id, "kind": "polygon", "points": [[p[0], p[1]] for p in self.points]}

    @classmethod
    def from_dict(cls, data: dict) -> ExclusionZone:
        if not isinstance(data, dict):
            raise ValueError("ExclusionZone データは辞書で指定してください")
        kind = data.get("kind")
        zid = data.get("id")
        if kind == "circle":
            if set(data) - {"id", "kind", "center", "radius"}:
                raise ValueError(f"{zid}: circle に未知の項目があります: {sorted(set(data) - {'id', 'kind', 'center', 'radius'})}")
            return cls(id=zid, kind="circle", center=data.get("center"), radius=data.get("radius"))
        if kind == "polygon":
            if set(data) - {"id", "kind", "points"}:
                raise ValueError(f"{zid}: polygon に未知の項目があります: {sorted(set(data) - {'id', 'kind', 'points'})}")
            return cls(id=zid, kind="polygon", points=data.get("points"))
        if kind == "corridor":
            if set(data) - {"id", "kind", "points", "half_width"}:
                raise ValueError(
                    f"{zid}: corridor に未知の項目があります: {sorted(set(data) - {'id', 'kind', 'points', 'half_width'})}"
                )
            return cls(id=zid, kind="corridor", points=data.get("points"), half_width=data.get("half_width"))
        raise ValueError(f"{zid}: 未対応の禁止領域種別です: {kind!r}")


@dataclass(frozen=True)
class ScatterItem:
    """配置された個別の植生・岩石要素。"""

    id: str
    kind: str
    species: str
    x: float
    y: float
    z: float
    yaw_deg: float
    scale: float
    hand_placed: bool
    chunk: ChunkId
    normal: tuple[float, float, float] = (0.0, 0.0, 1.0)

    def to_dict(self) -> dict:
        return {
            "id": self.id,
            "kind": self.kind,
            "species": self.species,
            "x": self.x,
            "y": self.y,
            "z": self.z,
            "yaw_deg": self.yaw_deg,
            "scale": self.scale,
            "hand_placed": self.hand_placed,
            "chunk": [self.chunk[0], self.chunk[1]],
            "normal": [self.normal[0], self.normal[1], self.normal[2]],
        }

    @classmethod
    def from_dict(cls, data: dict) -> ScatterItem:
        ch = data["chunk"]
        nrm = data.get("normal", [0.0, 0.0, 1.0])
        return cls(
            id=str(data["id"]),
            kind=str(data["kind"]),
            species=str(data["species"]),
            x=float(data["x"]),
            y=float(data["y"]),
            z=float(data["z"]),
            yaw_deg=float(data["yaw_deg"]),
            scale=float(data["scale"]),
            hand_placed=bool(data["hand_placed"]),
            chunk=(int(ch[0]), int(ch[1])),
            normal=(float(nrm[0]), float(nrm[1]), float(nrm[2])),
        )


@dataclass(frozen=True)
class ScatterBrush:
    """植生・岩石散布ブラシのパラメータ。"""

    species: str
    kind: str
    density: float
    min_spacing: float
    max_slope_deg: float
    height_range: tuple[float, float]
    radius: float
    seed: int = 0
    scale_range: tuple[float, float] = (0.85, 1.2)
    zone_margin: float = 0.0

    def __post_init__(self) -> None:
        if not isinstance(self.species, str) or not self.species.strip():
            raise ValueError("ScatterBrush.species は空でない文字列が必要です")
        if not isinstance(self.kind, str) or not self.kind.strip():
            raise ValueError("ScatterBrush.kind は空でない文字列が必要です")
        object.__setattr__(self, "density", _pos_float(self.density, "density"))
        object.__setattr__(self, "min_spacing", _pos_float(self.min_spacing, "min_spacing", allow_zero=True))
        ms = _pos_float(self.max_slope_deg, "max_slope_deg", allow_zero=True)
        if ms > 90.0:
            raise ValueError(f"max_slope_deg は 0〜90 の範囲で指定してください（実際: {ms}）")
        object.__setattr__(self, "max_slope_deg", ms)
        if not hasattr(self.height_range, "__len__") or len(self.height_range) != 2:
            raise ValueError("height_range は [最小標高, 最大標高] で指定してください")
        h0, h1 = self.height_range
        if not (_is_real(h0) and _is_real(h1)) or float(h0) > float(h1):
            raise ValueError(f"height_range が不正です: {self.height_range!r}")
        object.__setattr__(self, "height_range", (float(h0), float(h1)))
        object.__setattr__(self, "radius", _pos_float(self.radius, "radius"))
        if isinstance(self.seed, bool) or not isinstance(self.seed, int):
            raise ValueError(f"seed は整数で指定してください（実際: {self.seed!r}）")
        if not hasattr(self.scale_range, "__len__") or len(self.scale_range) != 2:
            raise ValueError("scale_range は [最小倍率, 最大倍率] で指定してください")
        s0, s1 = self.scale_range
        s0f = _pos_float(s0, "scale_range[0]")
        s1f = _pos_float(s1, "scale_range[1]")
        if s0f > s1f:
            raise ValueError(f"scale_range が不正です: {self.scale_range!r}")
        object.__setattr__(self, "scale_range", (s0f, s1f))
        object.__setattr__(self, "zone_margin", _pos_float(self.zone_margin, "zone_margin", allow_zero=True))


def _derive_seed(brush: ScatterBrush, stroke: Sequence[tuple[float, float]], chunk_size: float) -> int:
    h = hashlib.sha256()
    payload = {
        "seed": brush.seed,
        "species": brush.species,
        "kind": brush.kind,
        "density": brush.density,
        "min_spacing": brush.min_spacing,
        "max_slope_deg": brush.max_slope_deg,
        "height_range": list(brush.height_range),
        "radius": brush.radius,
        "scale_range": list(brush.scale_range),
        "zone_margin": brush.zone_margin,
        "chunk_size": chunk_size,
        "stroke": [[round(p[0], 9), round(p[1], 9)] for p in stroke],
    }
    import json

    h.update(json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf8"))
    return int.from_bytes(h.digest()[:8], "little")


class ScatterLayer:
    """Undo/Redo 履歴・禁止領域・手置き保護を備えた決定論的散布レイヤー。"""

    def __init__(
        self,
        chunk_size: float = 16.0,
        exclusions: Sequence[ExclusionZone | dict] = (),
    ) -> None:
        self.chunk_size = _pos_float(chunk_size, "chunk_size")
        self._exclusions: list[ExclusionZone] = []
        self._exclusion_ids: set[str] = set()
        for z in exclusions:
            self.add_exclusion(z)
        self._items: dict[str, ScatterItem] = {}
        self._by_chunk: dict[ChunkId, set[str]] = {}
        self._history: list[dict] = []
        self._redo: list[dict] = []
        self._next_id = 0

    @property
    def exclusions(self) -> tuple[ExclusionZone, ...]:
        return tuple(self._exclusions)

    @property
    def items(self) -> list[ScatterItem]:
        return [self._items[k] for k in sorted(self._items)]

    @property
    def history_depth(self) -> int:
        return len(self._history)

    @property
    def redo_depth(self) -> int:
        return len(self._redo)

    def add_exclusion(self, zone: ExclusionZone | dict) -> ExclusionZone:
        z = zone if isinstance(zone, ExclusionZone) else ExclusionZone.from_dict(zone)
        if z.id in self._exclusion_ids:
            raise ValueError(f"禁止領域 id が重複しています: {z.id!r}")
        self._exclusions.append(z)
        self._exclusion_ids.add(z.id)
        return z

    def remove_exclusion(self, zone_id: str) -> bool:
        for i, z in enumerate(self._exclusions):
            if z.id == zone_id:
                del self._exclusions[i]
                self._exclusion_ids.discard(zone_id)
                return True
        return False

    def is_excluded(self, x: float, y: float, margin: float = 0.0) -> bool:
        return any(z.contains(x, y, margin=margin) for z in self._exclusions)

    def items_in_chunk(self, chunk_id: ChunkId) -> list[ScatterItem]:
        ids = self._by_chunk.get(chunk_id, set())
        return [self._items[k] for k in sorted(ids)]

    def _put_item(self, item: ScatterItem) -> None:
        self._items[item.id] = item
        self._by_chunk.setdefault(item.chunk, set()).add(item.id)

    def _del_item(self, item_id: str) -> ScatterItem | None:
        item = self._items.pop(item_id, None)
        if item is not None:
            bucket = self._by_chunk.get(item.chunk)
            if bucket is not None:
                bucket.discard(item_id)
                if not bucket:
                    del self._by_chunk[item.chunk]
        return item

    def _spacing_ok(self, x: float, y: float, min_spacing: float, occupied: list[tuple[float, float]]) -> bool:
        if min_spacing <= 0.0:
            return True
        min_sq = min_spacing * min_spacing
        for ox, oy in occupied:
            dx, dy = x - ox, y - oy
            if dx * dx + dy * dy < min_sq:
                return False
        return True

    def paint(
        self,
        stroke_points: Sequence[Sequence[float]],
        brush: ScatterBrush,
        height_fn: HeightFn,
        *,
        normal_fn: NormalFn | None = None,
    ) -> list[ScatterItem]:
        """ブラシストローク沿いに決定論的・ブルーノイズ風に要素を散布する。"""
        stroke = _polyline(stroke_points, "stroke_points", min_len=1)
        pts = np.asarray(stroke, dtype=np.float64)
        xmin, ymin = float(pts[:, 0].min() - brush.radius), float(pts[:, 1].min() - brush.radius)
        xmax, ymax = float(pts[:, 0].max() + brush.radius), float(pts[:, 1].max() + brush.radius)
        area_box = max((xmax - xmin) * (ymax - ymin), 1e-9)

        # 過密すぎない候補数：期待本数に対してジッタ付き層化グリッド（規則的並びを排除）＋オーバーサンプリング
        target_step = max(math.sqrt(1.0 / brush.density), brush.min_spacing * 0.65, 0.25)
        nx = max(1, int(math.ceil((xmax - xmin) / target_step)))
        ny = max(1, int(math.ceil((ymax - ymin) / target_step)))
        # density が高いときは同一セルに複数候補を撒き、jitter は完全一様ランダムにして格子感を消す
        expected_total = brush.density * area_box
        oversample = 2 if brush.min_spacing > 0 else 1
        n_candidates = max(int(math.ceil(expected_total * oversample)), nx * ny)
        # 上限ガード（極端な不正密度によるメモリ枯渇を防止）
        if n_candidates > 200_000:
            raise ValueError(f"候補数が上限を超えています（{n_candidates}）。density または radius を調整してください")

        rng = np.random.default_rng(_derive_seed(brush, stroke, self.chunk_size))
        # Stratified jitter inside shuffled cells avoids both grid artifacts and clumping.
        cx = rng.uniform(0.0, 1.0, size=n_candidates)
        cy = rng.uniform(0.0, 1.0, size=n_candidates)
        cell_ids = np.arange(n_candidates) % (nx * ny)
        rng.shuffle(cell_ids)
        ix = cell_ids % nx
        iy = cell_ids // nx
        step_x = (xmax - xmin) / nx
        step_y = (ymax - ymin) / ny
        cand_x = xmin + (ix + cx) * step_x
        cand_y = ymin + (iy + cy) * step_y

        # 1) ストローク距離フィルタ
        dists = _dist_to_segments_xy(cand_x, cand_y, pts)
        mask = dists <= brush.radius + 1e-12
        cand_x, cand_y = cand_x[mask], cand_y[mask]
        if len(cand_x) == 0:
            return []

        # 2) 禁止領域フィルタ（margin 適用）
        excl_mask = np.zeros(len(cand_x), dtype=bool)
        for z in self._exclusions:
            excl_mask |= z.contains_xy(cand_x, cand_y, margin=brush.zone_margin)
        cand_x, cand_y = cand_x[~excl_mask], cand_y[~excl_mask]
        if len(cand_x) == 0:
            return []

        # 期待配置数（ストローク近傍の実面積に対する上限）
        # 候補集合は area_box 全体で一様なので、目標密度に応じた本数を正確に抑える
        max_keep = max(1, int(round(brush.density * area_box * (len(mask.nonzero()[0]) / max(n_candidates, 1)))))

        # 既存要素の近傍座標を集める（手置き・既配置との衝突防止）
        pad = brush.min_spacing + brush.radius
        occ_xmin, occ_xmax = xmin - pad, xmax + pad
        occ_ymin, occ_ymax = ymin - pad, ymax + pad
        occupied: list[tuple[float, float]] = [
            (it.x, it.y)
            for it in self._items.values()
            if occ_xmin <= it.x <= occ_xmax and occ_ymin <= it.y <= occ_ymax
        ]

        # 簡易空間グリッドで min_spacing 判定を O(1) 近傍化
        cell_sp = max(brush.min_spacing, 1.0)
        grid: dict[tuple[int, int], list[tuple[float, float]]] = {}
        for ox, oy in occupied:
            grid.setdefault((int(math.floor(ox / cell_sp)), int(math.floor(oy / cell_sp))), []).append((ox, oy))

        def can_place(x: float, y: float) -> bool:
            if brush.min_spacing <= 0.0:
                return True
            gx, gy = int(math.floor(x / cell_sp)), int(math.floor(y / cell_sp))
            min_sq = brush.min_spacing * brush.min_spacing
            for dx_g in (-1, 0, 1):
                for dy_g in (-1, 0, 1):
                    for ox, oy in grid.get((gx + dx_g, gy + dy_g), ()):
                        dx, dy = x - ox, y - oy
                        if dx * dx + dy * dy < min_sq:
                            return False
            return True

        h_lo, h_hi = brush.height_range
        s_lo, s_hi = brush.scale_range
        cos_limit = math.cos(math.radians(brush.max_slope_deg))
        yaws = rng.uniform(0.0, 360.0, size=len(cand_x))
        scales = rng.uniform(s_lo, s_hi, size=len(cand_x))

        added: list[ScatterItem] = []
        for i in range(len(cand_x)):
            if len(added) >= max_keep:
                break
            x = float(cand_x[i])
            y = float(cand_y[i])
            if not can_place(x, y):
                continue
            z = float(height_fn(x, y))
            if not math.isfinite(z) or not (h_lo <= z <= h_hi):
                continue
            if normal_fn is not None:
                raw_n = normal_fn(x, y)
                nv = np.asarray(raw_n, dtype=np.float64)
                nlen = float(np.linalg.norm(nv))
                if nlen <= 1e-12:
                    continue
                nrm = (float(nv[0] / nlen), float(nv[1] / nlen), float(nv[2] / nlen))
            else:
                nrm = _estimate_normal(height_fn, x, y)
            if nrm[2] < cos_limit - 1e-9:
                continue
            item_id = f"{brush.kind}_{brush.species}_{self._next_id}"
            self._next_id += 1
            item = ScatterItem(
                id=item_id,
                kind=brush.kind,
                species=brush.species,
                x=x,
                y=y,
                z=z,
                yaw_deg=float(yaws[i]),
                scale=float(scales[i]),
                hand_placed=False,
                chunk=chunk_of(x, y, self.chunk_size),
                normal=nrm,
            )
            self._put_item(item)
            gx, gy = int(math.floor(x / cell_sp)), int(math.floor(y / cell_sp))
            grid.setdefault((gx, gy), []).append((x, y))
            added.append(item)

        if added:
            self._history.append({"op": "paint", "added": [it.to_dict() for it in added]})
            self._redo.clear()
        return added

    def erase(
        self,
        stroke_points: Sequence[Sequence[float]],
        radius: float,
        species: str | None = None,
    ) -> list[ScatterItem]:
        """ブラシ範囲内の自動散布要素を消去する（手置き要素は絶対保護）。"""
        stroke = _polyline(stroke_points, "stroke_points", min_len=1)
        r = _pos_float(radius, "radius")
        pts = np.asarray(stroke, dtype=np.float64)
        removed: list[ScatterItem] = []
        candidates = [
            it
            for it in self.items
            if (not it.hand_placed) and (species is None or it.species == species)
        ]
        if not candidates:
            return []
        cx = np.array([it.x for it in candidates], dtype=np.float64)
        cy = np.array([it.y for it in candidates], dtype=np.float64)
        dists = _dist_to_segments_xy(cx, cy, pts)
        for it, d in zip(candidates, dists):
            if d <= r + 1e-12:
                self._del_item(it.id)
                removed.append(it)
        if removed:
            self._history.append({"op": "erase", "removed": [it.to_dict() for it in removed]})
            self._redo.clear()
        return removed

    def add_hand_placed(
        self,
        kind: str,
        species: str,
        x: float,
        y: float,
        *,
        z: float | None = None,
        yaw_deg: float = 0.0,
        scale: float = 1.0,
        height_fn: HeightFn | None = None,
        normal_fn: NormalFn | None = None,
        item_id: str | None = None,
        respect_exclusions: bool = True,
        zone_margin: float = 0.0,
    ) -> ScatterItem:
        """手置き要素を追加する。erase() では消去されない。"""
        if not isinstance(kind, str) or not kind.strip():
            raise ValueError("kind は空でない文字列が必要です")
        if not isinstance(species, str) or not species.strip():
            raise ValueError("species は空でない文字列が必要です")
        if not (_is_real(x) and _is_real(y)):
            raise ValueError(f"座標 (x, y) は有限の数で指定してください: {(x, y)!r}")
        xf, yf = float(x), float(y)
        if respect_exclusions and self.is_excluded(xf, yf, margin=zone_margin):
            raise ValueError(f"手置き位置 [{xf:.2f}, {yf:.2f}] は禁止領域内です")
        if z is None:
            if height_fn is None:
                zf = 0.0
            else:
                zf = float(height_fn(xf, yf))
        else:
            if not _is_real(z):
                raise ValueError(f"z は有限の数で指定してください: {z!r}")
            zf = float(z)
        sc = _pos_float(scale, "scale")
        if not _is_real(yaw_deg):
            raise ValueError(f"yaw_deg は有限の数で指定してください: {yaw_deg!r}")
        if normal_fn is not None:
            nv = np.asarray(normal_fn(xf, yf), dtype=np.float64)
            nlen = float(np.linalg.norm(nv))
            nrm = (0.0, 0.0, 1.0) if nlen <= 1e-12 else (float(nv[0] / nlen), float(nv[1] / nlen), float(nv[2] / nlen))
        elif height_fn is not None:
            nrm = _estimate_normal(height_fn, xf, yf)
        else:
            nrm = (0.0, 0.0, 1.0)
        if item_id is None:
            item_id = f"hand_{kind}_{species}_{self._next_id}"
            self._next_id += 1
        elif item_id in self._items:
            raise ValueError(f"item_id が重複しています: {item_id!r}")
        item = ScatterItem(
            id=item_id,
            kind=kind,
            species=species,
            x=xf,
            y=yf,
            z=zf,
            yaw_deg=float(yaw_deg),
            scale=sc,
            hand_placed=True,
            chunk=chunk_of(xf, yf, self.chunk_size),
            normal=nrm,
        )
        self._put_item(item)
        self._history.append({"op": "hand_add", "added": [item.to_dict()]})
        self._redo.clear()
        return item

    def undo(self) -> bool:
        """直前の操作を取り消す。"""
        if not self._history:
            return False
        cmd = self._history.pop()
        op = cmd["op"]
        if op in ("paint", "hand_add"):
            for raw in cmd["added"]:
                self._del_item(raw["id"])
        elif op == "erase":
            for raw in cmd["removed"]:
                self._put_item(ScatterItem.from_dict(raw))
        self._redo.append(cmd)
        return True

    def redo(self) -> bool:
        """取り消した操作をやり直す。"""
        if not self._redo:
            return False
        cmd = self._redo.pop()
        op = cmd["op"]
        if op in ("paint", "hand_add"):
            for raw in cmd["added"]:
                self._put_item(ScatterItem.from_dict(raw))
        elif op == "erase":
            for raw in cmd["removed"]:
                self._del_item(raw["id"])
        self._history.append(cmd)
        return True

    def to_dict(self) -> dict:
        return {
            "version": 1,
            "chunk_size": self.chunk_size,
            "next_id": self._next_id,
            "exclusions": [z.to_dict() for z in self._exclusions],
            "items": [it.to_dict() for it in self.items],
            "history": deepcopy(self._history),
            "redo": deepcopy(self._redo),
        }

    @classmethod
    def from_dict(cls, data: dict) -> ScatterLayer:
        if not isinstance(data, dict) or data.get("version") != 1:
            raise ValueError("ScatterLayer の形式または version が不正です")
        layer = cls(chunk_size=data["chunk_size"], exclusions=data.get("exclusions", ()))
        layer._next_id = int(data.get("next_id", 0))
        for raw in data.get("items", ()):
            layer._put_item(ScatterItem.from_dict(raw))
        layer._history = deepcopy(data.get("history", []))
        layer._redo = deepcopy(data.get("redo", []))
        return layer

    def to_parts(
        self,
        height_fn: HeightFn | None = None,
        *,
        terrain_bounds: tuple[float, float, float, float] | None = None,
        terrain_step: float = 1.0,
        road_color: tuple[float, float, float] = (0.44, 0.40, 0.34),
        ground_color_fn: Callable[[float, float, float, float], tuple[float, float, float]] | None = None,
    ) -> list[Part]:
        """植生・岩石（＋任意の地形と禁止領域表示）を halo.core.geom.Part 列へ変換する。"""
        parts: list[Part] = []

        if terrain_bounds is not None:
            x0, x1, y0, y1 = terrain_bounds
            step = _pos_float(terrain_step, "terrain_step")
            xs = np.linspace(x0, x1, max(2, int(round((x1 - x0) / step)) + 1))
            ys = np.linspace(y0, y1, max(2, int(round((y1 - y0) / step)) + 1))
            nx, ny = len(xs), len(ys)
            verts = np.zeros((nx * ny, 3), dtype=np.float64)
            for j, y in enumerate(ys):
                for i, x in enumerate(xs):
                    z = float(height_fn(float(x), float(y))) if height_fn is not None else 0.0
                    verts[j * nx + i] = (float(x), float(y), z)
            tris = []
            mats: list[Material] = []
            mat_map: dict[tuple[int, int, int], int] = {}
            t_mat = []

            def color_idx(rgb: tuple[float, float, float], name: str) -> int:
                key = tuple(int(round(c * 20)) for c in rgb)
                if key not in mat_map:
                    mat_map[key] = len(mats)
                    mats.append(Material(f"{name}_{len(mats)}", rgb, role="world", rough=0.9, ink=0.0))
                return mat_map[key]

            for j in range(ny - 1):
                for i in range(nx - 1):
                    a = j * nx + i
                    b = a + 1
                    c = a + nx + 1
                    d = a + nx
                    cx = float((verts[a, 0] + verts[c, 0]) * 0.5)
                    cy = float((verts[a, 1] + verts[c, 1]) * 0.5)
                    cz = float((verts[a, 2] + verts[b, 2] + verts[c, 2] + verts[d, 2]) * 0.25)
                    # Check if face lies in an exclusion corridor/polygon (roads/buildings)
                    if self.is_excluded(cx, cy):
                        mid = color_idx(road_color, "excl")
                    elif ground_color_fn is not None:
                        slp = 0.0
                        if height_fn is not None:
                            nrm = _estimate_normal(height_fn, cx, cy, eps=max(step * 0.5, 0.2))
                            slp = math.degrees(math.acos(max(-1.0, min(1.0, nrm[2]))))
                        mid = color_idx(ground_color_fn(cx, cy, cz, slp), "ground")
                    else:
                        mid = color_idx((0.18, 0.27, 0.12), "ground")
                    tris.append((a, b, c))
                    t_mat.append(mid)
                    tris.append((a, c, d))
                    t_mat.append(mid)
            tri_arr = np.asarray(tris, dtype=np.int64)
            # 単一シートだと低角度から岩や幹の埋め込み底面がはみ出して見えるため、外周に薄い断面スカートを添える
            if len(verts) > 0:
                base_floor = float(verts[:, 2].min()) - 0.8
                ring_top = (
                    [i for i in range(nx)]
                    + [(j + 1) * nx - 1 for j in range(1, ny)]
                    + [(ny - 1) * nx + i for i in range(nx - 2, -1, -1)]
                    + [j * nx for j in range(ny - 2, 0, -1)]
                )
                skirt_v = np.array([[verts[idx, 0], verts[idx, 1], base_floor] for idx in ring_top], dtype=np.float64)
                s_off = len(verts)
                skirt_mid = color_idx((0.26, 0.23, 0.19), "skirt")
                skirt_t = []
                skirt_m = []
                rn = len(ring_top)
                for k in range(rn):
                    kn = (k + 1) % rn
                    a, b = ring_top[k], ring_top[kn]
                    c, d = s_off + kn, s_off + k
                    skirt_t.append((a, d, c))
                    skirt_t.append((a, c, b))
                    skirt_m.extend([skirt_mid, skirt_mid])
                verts = np.vstack([verts, skirt_v])
                tri_arr = np.vstack([tri_arr, np.asarray(skirt_t, dtype=np.int64)])
                t_mat.extend(skirt_m)
            parts.append(
                Part(
                    "world.scatter_terrain",
                    verts,
                    tri_arr,
                    mats,
                    mat=np.asarray(t_mat, dtype=np.int64),
                    N=normals(verts, tri_arr),
                )
            )

        # バッチ単位で種類別に部品構築（高速＆portable.views互換）
        buckets: dict[str, list[ScatterItem]] = {}
        for it in self.items:
            buckets.setdefault(it.kind, []).append(it)

        for kind, group in sorted(buckets.items()):
            vs: list[np.ndarray] = []
            ts: list[np.ndarray] = []
            ms: list[np.ndarray] = []
            offset = 0
            if kind == "tree":
                mats = [
                    Material("bark", (0.18, 0.10, 0.05), role="world", rough=0.9, ink=0.0),
                    Material("foliage_pine", (0.06, 0.20, 0.06), role="world", rough=0.75, ink=0.0),
                    Material("foliage_hand", (0.14, 0.30, 0.07), role="world", rough=0.7, ink=0.0),
                ]
                for it in group:
                    base_z = _contact_z(it, height_fn, radius=0.22 * it.scale, sink=0.06)
                    v_t, t_t = _prism(sides=6, r0=0.18 * it.scale, r1=0.10 * it.scale, h=1.8 * it.scale)
                    v_c1, t_c1 = _cone(sides=7, r=1.05 * it.scale, h=2.0 * it.scale, z0=1.25 * it.scale)
                    v_c2, t_c2 = _cone(sides=7, r=0.78 * it.scale, h=1.7 * it.scale, z0=2.35 * it.scale)
                    v_all = np.vstack([v_t, v_c1, v_c2])
                    t_all = np.vstack([t_t, t_c1 + len(v_t), t_c2 + len(v_t) + len(v_c1)])
                    leaf_mat = 2 if it.hand_placed else 1
                    m_all = np.concatenate(
                        [
                            np.zeros(len(t_t), dtype=np.int64),
                            np.full(len(t_c1) + len(t_c2), leaf_mat, dtype=np.int64),
                        ]
                    )
                    vs.append(_place_local(v_all, it.x, it.y, base_z, it.yaw_deg))
                    ts.append(t_all + offset)
                    ms.append(m_all)
                    offset += len(v_all)
            elif kind == "rock":
                mats = [
                    Material("rock", (0.32, 0.33, 0.35), role="world", rough=0.88, ink=0.0),
                    Material("rock_hand", (0.42, 0.39, 0.34), role="world", rough=0.82, ink=0.0),
                ]
                for it in group:
                    base_z = _contact_z(it, height_fn, radius=0.52 * it.scale, sink=0.08)
                    v_r, t_r = _boulder(
                        rx=0.58 * it.scale,
                        ry=0.46 * it.scale,
                        rz=0.38 * it.scale,
                        seed=zlib.crc32(it.id.encode("utf8")) & 0xFFFF,
                    )
                    vs.append(_place_local(v_r, it.x, it.y, base_z, it.yaw_deg))
                    ts.append(t_r + offset)
                    ms.append(np.full(len(t_r), 1 if it.hand_placed else 0, dtype=np.int64))
                    offset += len(v_r)
            elif kind == "bush":
                mats = [Material("bush", (0.09, 0.26, 0.08), role="world", rough=0.8, ink=0.0)]
                for it in group:
                    base_z = _contact_z(it, height_fn, radius=0.42 * it.scale, sink=0.05)
                    v_b, t_b = _boulder(
                        rx=0.55 * it.scale,
                        ry=0.52 * it.scale,
                        rz=0.42 * it.scale,
                        seed=(zlib.crc32(it.id.encode("utf8")) + 17) & 0xFFFF,
                    )
                    vs.append(_place_local(v_b, it.x, it.y, base_z, it.yaw_deg))
                    ts.append(t_b + offset)
                    ms.append(np.zeros(len(t_b), dtype=np.int64))
                    offset += len(v_b)
            else:  # grass or fallback
                mats = [Material(f"scatter_{kind}", (0.20, 0.36, 0.10), role="world", rough=0.8, double=True, ink=0.0)]
                for it in group:
                    base_z = _contact_z(it, height_fn, radius=0.18 * it.scale, sink=0.02)
                    v_g, t_g = _tuft(r=0.22 * it.scale, h=0.48 * it.scale)
                    vs.append(_place_local(v_g, it.x, it.y, base_z, it.yaw_deg))
                    ts.append(t_g + offset)
                    ms.append(np.zeros(len(t_g), dtype=np.int64))
                    offset += len(v_g)
            V = np.vstack(vs)
            T = np.vstack(ts)
            parts.append(Part(f"world.scatter_{kind}", V, T, mats, mat=np.concatenate(ms), N=normals(V, T)))

        return parts


def _contact_z(item: ScatterItem, height_fn: HeightFn | None, *, radius: float, sink: float) -> float:
    """斜面での浮きを防ぐため、足元半径の最低標高に少し埋め込んで接地させる。"""
    if height_fn is None:
        return item.z - sink * item.scale
    hs = [item.z]
    for ang in range(0, 360, 45):
        rad = math.radians(ang)
        hs.append(float(height_fn(item.x + radius * math.cos(rad), item.y + radius * math.sin(rad))))
    return min(hs) - sink * item.scale


def _place_local(V: np.ndarray, x: float, y: float, z: float, yaw_deg: float) -> np.ndarray:
    rad = math.radians(yaw_deg)
    c, s = math.cos(rad), math.sin(rad)
    out = np.empty_like(V)
    out[:, 0] = c * V[:, 0] - s * V[:, 1] + x
    out[:, 1] = s * V[:, 0] + c * V[:, 1] + y
    out[:, 2] = V[:, 2] + z
    return out


def _prism(sides: int, r0: float, r1: float, h: float) -> tuple[np.ndarray, np.ndarray]:
    ang = np.linspace(0.0, 2.0 * math.pi, sides, endpoint=False)
    bot = np.column_stack([r0 * np.cos(ang), r0 * np.sin(ang), np.zeros(sides)])
    top = np.column_stack([r1 * np.cos(ang), r1 * np.sin(ang), np.full(sides, h)])
    V = np.vstack([bot, top])
    tris = []
    for i in range(sides):
        j = (i + 1) % sides
        tris.append((i, j, sides + j))
        tris.append((i, sides + j, sides + i))
    return V, np.asarray(tris, dtype=np.int64)


def _cone(sides: int, r: float, h: float, z0: float) -> tuple[np.ndarray, np.ndarray]:
    ang = np.linspace(0.0, 2.0 * math.pi, sides, endpoint=False)
    ring = np.column_stack([r * np.cos(ang), r * np.sin(ang), np.full(sides, z0)])
    apex = np.array([[0.0, 0.0, z0 + h]])
    base_c = np.array([[0.0, 0.0, z0]])
    V = np.vstack([ring, apex, base_c])
    ai, bi = sides, sides + 1
    tris = []
    for i in range(sides):
        j = (i + 1) % sides
        tris.append((i, j, ai))
        tris.append((j, i, bi))
    return V, np.asarray(tris, dtype=np.int64)


def _boulder(rx: float, ry: float, rz: float, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """基底が Z=0 でわずかに平たく安定した岩・低木メッシュ。"""
    rng = np.random.default_rng(seed)
    n_lon = 7
    verts = [[0.0, 0.0, 0.0]]  # 底部中心
    for ring_i, (elev, rad_scale) in enumerate(((0.15, 0.96), (0.62, 0.82))):
        ang = np.linspace(0.0, 2.0 * math.pi, n_lon, endpoint=False) + ring_i * 0.4
        jit = rng.uniform(0.84, 1.14, size=n_lon)
        for a, k in zip(ang, jit):
            verts.append([rx * rad_scale * k * math.cos(a), ry * rad_scale * k * math.sin(a), rz * elev])
    verts.append([0.0, 0.0, rz * float(rng.uniform(0.92, 1.12))])
    V = np.asarray(verts, dtype=np.float64)
    top_i = len(V) - 1
    tris = []
    for i in range(n_lon):
        j = (i + 1) % n_lon
        a0, b0 = 1 + i, 1 + j
        a1, b1 = 1 + n_lon + i, 1 + n_lon + j
        tris.append((0, b0, a0))
        tris.append((a0, b0, b1))
        tris.append((a0, b1, a1))
        tris.append((a1, b1, top_i))
    return V, np.asarray(tris, dtype=np.int64)


def _tuft(r: float, h: float) -> tuple[np.ndarray, np.ndarray]:
    verts = []
    tris = []
    for k in range(3):
        a = k * math.pi / 3.0
        dx, dy = r * math.cos(a), r * math.sin(a)
        base = len(verts)
        verts.extend([[-dx, -dy, 0.0], [dx, dy, 0.0], [0.0, 0.0, h]])
        tris.append((base, base + 1, base + 2))
    return np.asarray(verts, dtype=np.float64), np.asarray(tris, dtype=np.int64)
