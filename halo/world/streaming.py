# Copyright (c) 2026 Lida
"""R22 大規模ワールドの分割読み込み・自動LOD・編集差分保持（純Python + NumPy）。

座標系は右手系（正面 +X・左 +Y・上 +Z・m 単位）。
R22〜R24 共通規約として ``chunk_of(x, y, chunk_size)`` を公開する。
Windows・Linux（WSL Ubuntu）・macOS のすべてで追加DLLなしに動作する。
"""
from __future__ import annotations

from dataclasses import dataclass, field
from enum import IntEnum
import hashlib
import math
import time
from typing import Any, Callable, Iterable

import numpy as np

from ..core.geom import Material, Part, lin, unit
from ..graphics import Display

ChunkId = tuple[int, int]
HeightFn = Callable[[np.ndarray, np.ndarray], np.ndarray]

_EPS_NORMAL = 0.05  # 連続法線サンプリング間隔 [m]


class LodLevel(IntEnum):
    """区画の自動LOD段階。"""

    NEAR = 0  # 近景
    MID = 1   # 中景
    FAR = 2   # 遠景


def chunk_of(x: float, y: float, chunk_size: float) -> ChunkId:
    """世界座標 (x, y) [m] から区画ID (cx, cy) を返す（R22〜R24 共通規約）。"""
    if chunk_size <= 0:
        raise ValueError("chunk_size は正の値が必要です")
    return (int(math.floor(float(x) / chunk_size)), int(math.floor(float(y) / chunk_size)))


def _seed_u64(*parts: Any) -> int:
    """プロセス間で安定した 64bit シードを作る（Python hash() 不使用）。"""
    h = hashlib.blake2b(digest_size=8)
    for p in parts:
        h.update(str(p).encode("utf-8"))
        h.update(b"\x00")
    return int.from_bytes(h.digest(), "little")


def _make_profile_height_fn(profile: str, seed: int) -> HeightFn:
    """森・雪山の連続・決定論的な高さ関数を返す（純NumPy、境界完全連続）。"""
    rng = np.random.default_rng(_seed_u64("profile", profile, seed))
    phases = rng.uniform(0.0, 2.0 * math.pi, size=6)
    ang = rng.uniform(0.0, 2.0 * math.pi, size=3)

    if profile == "forest":
        def forest_h(x: np.ndarray, y: np.ndarray) -> np.ndarray:
            x = np.asarray(x, dtype=np.float64)
            y = np.asarray(y, dtype=np.float64)
            h = (
                2.8 * np.sin(x * 0.041 + phases[0]) * np.cos(y * 0.037 + phases[1])
                + 1.6 * np.sin((x * math.cos(ang[0]) + y * math.sin(ang[0])) * 0.073 + phases[2])
                + 0.75 * np.cos((x * math.cos(ang[1]) - y * math.sin(ang[1])) * 0.145 + phases[3])
                + 0.28 * np.sin(x * 0.29 + y * 0.23 + phases[4])
            )
            # 原点付近に緩やかな歩行広場を残す
            r2 = x * x + y * y
            clear = 1.0 - np.exp(-r2 / (18.0 * 18.0))
            return h * (0.28 + 0.72 * clear)

        return forest_h

    if profile == "snow":
        def snow_h(x: np.ndarray, y: np.ndarray) -> np.ndarray:
            x = np.asarray(x, dtype=np.float64)
            y = np.asarray(y, dtype=np.float64)
            # 広い雪渓のうねり + 尾根（ridged noise 風）
            ridge1 = 1.0 - np.abs(np.sin((x * 0.028 + y * 0.014) + phases[0]))
            ridge2 = 1.0 - np.abs(np.sin((x * -0.017 + y * 0.031) + phases[1]))
            broad = 5.4 * np.sin(x * 0.021 + phases[2]) * np.cos(y * 0.019 + phases[3])
            detail = 0.85 * np.sin(x * 0.11 + phases[4]) * np.sin(y * 0.13 + phases[5])
            r = np.hypot(x, y)
            basin = 1.0 - np.exp(-(r / 24.0) ** 2)
            # 遠方ほどわずかに標高が上がる盆地形状
            bowl = 0.0016 * np.minimum(r, 180.0) ** 2
            return (broad + 6.5 * (ridge1 * ridge1) + 4.2 * (ridge2 * ridge2) + detail) * (0.25 + 0.75 * basin) + bowl

        return snow_h

    raise ValueError(f"未対応の地形プロファイルです: {profile!r}（'forest' または 'snow' を指定）")


def _grid_axis(cid: int, chunk_size: float, seg: int) -> np.ndarray:
    """区画端点を bit-exact に共有する 1D 座標配列 (seg + 1,)。"""
    a = float(cid) * chunk_size
    b = float(cid + 1) * chunk_size
    out = np.empty(seg + 1, dtype=np.float64)
    out[0] = a
    out[seg] = b
    if seg > 1:
        t = np.arange(1, seg, dtype=np.float64) / float(seg)
        out[1:seg] = a + t * chunk_size
    return out


def _eval_height_and_normal(
    fn: HeightFn, x: np.ndarray, y: np.ndarray, eps: float = _EPS_NORMAL
) -> tuple[np.ndarray, np.ndarray]:
    """連続高さ関数から標高と法線を一括計算（区画境界で bit-exact 一致）。"""
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    z = np.asarray(fn(x, y), dtype=np.float64)
    inv = 1.0 / (2.0 * eps)
    dzdx = (np.asarray(fn(x + eps, y), dtype=np.float64) - np.asarray(fn(x - eps, y), dtype=np.float64)) * inv
    dzdy = (np.asarray(fn(x, y + eps), dtype=np.float64) - np.asarray(fn(x, y - eps), dtype=np.float64)) * inv
    n = np.stack([-dzdx, -dzdy, np.ones_like(z)], axis=-1)
    n = unit(n)
    return z, n


def _quad_grid_triangles(seg: int) -> np.ndarray:
    """(seg+1)x(seg+1) 格子（行=y, 列=x）の +Z 表向き三角形インデックス (2*seg*seg, 3)。"""
    cols = seg + 1
    iy, ix = np.meshgrid(np.arange(seg, dtype=np.int64), np.arange(seg, dtype=np.int64), indexing="ij")
    i00 = iy * cols + ix
    i10 = i00 + 1
    i01 = i00 + cols
    i11 = i01 + 1
    t0 = np.stack([i00, i10, i11], axis=-1)
    t1 = np.stack([i00, i11, i01], axis=-1)
    return np.concatenate([t0.reshape(-1, 3), t1.reshape(-1, 3)], axis=0)


def _chunk_key(cid: ChunkId) -> str:
    return f"{cid[0]},{cid[1]}"


def _parse_chunk_key(key: str) -> ChunkId:
    a, b = key.split(",")
    return (int(a), int(b))


@dataclass
class ChunkEditLog:
    """区画単位の編集差分ログ（区画解放後も保持し、JSON保存・復元で消失しない）。

    保持項目:
    - ``height_brushes``: 地形ブラシ差分（境界を跨ぐ場合は関連する全区画に登録、IDで二重加算防止）
    - ``cell_offsets``: 区画ごとの離散セル標高オフセット ``{"cx,cy": {"gx,gy": dz}}``
    - ``added``: 区画ごとに追加された配置オブジェクト一覧
    - ``removed``: 区画ごとに削除された配置オブジェクトID集合
    - ``hand_placed``: 区画ごとの手置き物フラグID集合
    """

    height_brushes: dict[str, dict[str, Any]] = field(default_factory=dict)
    chunk_brushes: dict[str, list[str]] = field(default_factory=dict)
    cell_offsets: dict[str, dict[str, float]] = field(default_factory=dict)
    added: dict[str, list[dict[str, Any]]] = field(default_factory=dict)
    removed: dict[str, set[str]] = field(default_factory=dict)
    hand_placed: dict[str, set[str]] = field(default_factory=dict)
    _next_id: int = 1

    def _new_edit_id(self, prefix: str) -> str:
        eid = f"{prefix}_{self._next_id}"
        self._next_id += 1
        return eid

    def add_height_brush(
        self,
        x: float,
        y: float,
        radius: float,
        delta: float,
        chunk_size: float,
        *,
        falloff: str = "smooth",
        edit_id: str | None = None,
    ) -> str:
        """連続地形ブラシ差分を登録し、影響する全区画へ関連付ける。"""
        if radius <= 0:
            raise ValueError("radius は正の値が必要です")
        if falloff not in ("smooth", "linear", "const"):
            raise ValueError(f"未対応の falloff です: {falloff!r}")
        eid = edit_id or self._new_edit_id("hb")
        x, y, radius, delta = float(x), float(y), float(radius), float(delta)
        self.height_brushes[eid] = {
            "id": eid,
            "x": x,
            "y": y,
            "radius": radius,
            "delta": delta,
            "falloff": falloff,
        }
        cx0, cy0 = chunk_of(x - radius, y - radius, chunk_size)
        cx1, cy1 = chunk_of(x + radius, y + radius, chunk_size)
        for cy in range(cy0, cy1 + 1):
            for cx in range(cx0, cx1 + 1):
                ck = _chunk_key((cx, cy))
                lst = self.chunk_brushes.setdefault(ck, [])
                if eid not in lst:
                    lst.append(eid)
        return eid

    def set_cell_offset(self, cid: ChunkId, gx: int, gy: int, delta: float) -> None:
        """区画内の離散格子点オフセットを記録する。"""
        ck = _chunk_key(cid)
        key = f"{int(gx)},{int(gy)}"
        bucket = self.cell_offsets.setdefault(ck, {})
        if abs(float(delta)) == 0.0:
            bucket.pop(key, None)
            if not bucket:
                self.cell_offsets.pop(ck, None)
        else:
            bucket[key] = float(delta)

    def add_placement(self, item: dict[str, Any], chunk_size: float, *, hand_placed: bool = False) -> dict[str, Any]:
        """追加配置を記録し、必要に応じて手置き物フラグを立てる。"""
        rec = dict(item)
        cid = chunk_of(rec["x"], rec["y"], chunk_size)
        rec["chunk"] = [cid[0], cid[1]]
        rec["hand_placed"] = bool(rec.get("hand_placed", False) or hand_placed)
        ck = _chunk_key(cid)
        # 同IDの再追加は置換（重複防止）
        lst = self.added.setdefault(ck, [])
        lst[:] = [old for old in lst if old["id"] != rec["id"]]
        lst.append(rec)
        # 以前削除されていたIDを再追加した場合は削除リストから外す
        rem = self.removed.get(ck)
        if rem:
            rem.discard(rec["id"])
            if not rem:
                self.removed.pop(ck, None)
        if rec["hand_placed"]:
            self.hand_placed.setdefault(ck, set()).add(rec["id"])
        return dict(rec)

    def remove_placement(self, cid: ChunkId, item_id: str, *, allow_hand_placed: bool = False) -> bool:
        """配置IDを削除記録へ追加する。手置き物は既定で保護する。"""
        ck = _chunk_key(cid)
        if not allow_hand_placed and item_id in self.hand_placed.get(ck, set()):
            return False
        self.removed.setdefault(ck, set()).add(item_id)
        if ck in self.added:
            self.added[ck] = [x for x in self.added[ck] if x["id"] != item_id]
            if not self.added[ck]:
                self.added.pop(ck, None)
        if allow_hand_placed and ck in self.hand_placed:
            self.hand_placed[ck].discard(item_id)
            if not self.hand_placed[ck]:
                self.hand_placed.pop(ck, None)
        return True

    def mark_hand_placed(self, cid: ChunkId, item_id: str, flag: bool = True) -> None:
        ck = _chunk_key(cid)
        if flag:
            self.hand_placed.setdefault(ck, set()).add(item_id)
        elif ck in self.hand_placed:
            self.hand_placed[ck].discard(item_id)
            if not self.hand_placed[ck]:
                self.hand_placed.pop(ck, None)

    def height_delta(self, x: np.ndarray, y: np.ndarray) -> np.ndarray:
        """登録済み地形ブラシ差分を (x, y) で評価する（全区画で二重加算0）。"""
        x = np.asarray(x, dtype=np.float64)
        y = np.asarray(y, dtype=np.float64)
        out = np.zeros_like(x, dtype=np.float64)
        if not self.height_brushes:
            return out
        x_min, x_max = float(np.min(x)), float(np.max(x))
        y_min, y_max = float(np.min(y)), float(np.max(y))
        for b in self.height_brushes.values():
            bx, by, br, bd = b["x"], b["y"], b["radius"], b["delta"]
            if bx + br < x_min or bx - br > x_max or by + br < y_min or by - br > y_max:
                continue
            d = np.hypot(x - bx, y - by) / br
            m = d < 1.0
            if not np.any(m):
                continue
            t = 1.0 - d[m]
            fall = b["falloff"]
            if fall == "smooth":
                w = t * t * (3.0 - 2.0 * t)
            elif fall == "linear":
                w = t
            else:
                w = np.ones_like(t)
            out[m] += bd * w
        return out

    def has_edits(self, cid: ChunkId) -> bool:
        ck = _chunk_key(cid)
        return bool(
            self.chunk_brushes.get(ck)
            or self.cell_offsets.get(ck)
            or self.added.get(ck)
            or self.removed.get(ck)
            or self.hand_placed.get(ck)
        )

    def chunk_ids(self) -> list[ChunkId]:
        keys = (
            set(self.chunk_brushes)
            | set(self.cell_offsets)
            | set(self.added)
            | set(self.removed)
            | set(self.hand_placed)
        )
        return sorted(_parse_chunk_key(k) for k in keys)

    def to_dict(self) -> dict[str, Any]:
        return {
            "version": 1,
            "next_id": self._next_id,
            "height_brushes": {k: dict(v) for k, v in sorted(self.height_brushes.items())},
            "chunk_brushes": {k: list(v) for k, v in sorted(self.chunk_brushes.items())},
            "cell_offsets": {k: {ck: float(cv) for ck, cv in sorted(v.items())} for k, v in sorted(self.cell_offsets.items())},
            "added": {k: [dict(x) for x in v] for k, v in sorted(self.added.items())},
            "removed": {k: sorted(v) for k, v in sorted(self.removed.items())},
            "hand_placed": {k: sorted(v) for k, v in sorted(self.hand_placed.items())},
        }

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> "ChunkEditLog":
        log = cls(
            height_brushes={k: dict(v) for k, v in raw.get("height_brushes", {}).items()},
            chunk_brushes={k: list(v) for k, v in raw.get("chunk_brushes", {}).items()},
            cell_offsets={k: {ck: float(cv) for ck, cv in v.items()} for k, v in raw.get("cell_offsets", {}).items()},
            added={k: [dict(x) for x in v] for k, v in raw.get("added", {}).items()},
            removed={k: set(v) for k, v in raw.get("removed", {}).items()},
            hand_placed={k: set(v) for k, v in raw.get("hand_placed", {}).items()},
            _next_id=int(raw.get("next_id", 1)),
        )
        return log


@dataclass
class LoadedChunk:
    """常駐メモリ上の1区画データ。"""

    id: ChunkId
    lod: LodLevel
    seg: int
    V: np.ndarray          # ((seg+1)^2, 3) float64
    N: np.ndarray          # ((seg+1)^2, 3) float64
    T: np.ndarray          # (2*seg*seg, 3) int64
    placements: list[dict[str, Any]]
    collisions: list[dict[str, Any]]
    nbytes: int
    loaded_step: int
    last_used_step: int


# --- 低ポリゴン配置物メッシュ（純NumPy、WSL互換） ---

def _make_prism(
    center: np.ndarray, r_bot: float, r_top: float, height: float, sides: int, yaw_rad: float = 0.0
) -> tuple[np.ndarray, np.ndarray]:
    ang = np.linspace(0.0, 2.0 * math.pi, sides, endpoint=False) + yaw_rad
    ca, sa = np.cos(ang), np.sin(ang)
    bot = np.column_stack([center[0] + r_bot * ca, center[1] + r_bot * sa, np.full(sides, center[2])])
    top = np.column_stack([center[0] + r_top * ca, center[1] + r_top * sa, np.full(sides, center[2] + height)])
    V = np.vstack([bot, top])
    faces = []
    for i in range(sides):
        j = (i + 1) % sides
        faces.append([i, j, sides + j])
        faces.append([i, sides + j, sides + i])
    if r_top > 1e-6:
        c_top = len(V)
        V = np.vstack([V, [[center[0], center[1], center[2] + height]]])
        for i in range(sides):
            faces.append([sides + i, sides + (i + 1) % sides, c_top])
    return V, np.asarray(faces, dtype=np.int64)


def _make_rock(center: np.ndarray, radius: float, yaw_rad: float) -> tuple[np.ndarray, np.ndarray]:
    # 低い位置へ埋設して斜面浮きを防止
    cz = center[2] + radius * 0.22
    pts = np.array([
        [radius, 0.0, 0.0],
        [-radius, 0.0, 0.0],
        [0.0, radius * 0.88, 0.0],
        [0.0, -radius * 0.88, 0.0],
        [0.0, 0.0, radius * 0.72],
        [0.0, 0.0, -radius * 0.52],
    ], dtype=np.float64)
    c, s = math.cos(yaw_rad), math.sin(yaw_rad)
    rot = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])
    V = pts @ rot.T + np.array([center[0], center[1], cz])
    T = np.array([
        [0, 2, 4], [2, 1, 4], [1, 3, 4], [3, 0, 4],
        [2, 0, 5], [1, 2, 5], [3, 1, 5], [0, 3, 5],
    ], dtype=np.int64)
    return V, T


def _make_box(center: np.ndarray, sx: float, sy: float, z_bot: float, z_top: float, yaw_rad: float) -> tuple[np.ndarray, np.ndarray]:
    hx, hy = sx * 0.5, sy * 0.5
    local = np.array([
        [-hx, -hy, z_bot], [hx, -hy, z_bot], [hx, hy, z_bot], [-hx, hy, z_bot],
        [-hx, -hy, z_top], [hx, -hy, z_top], [hx, hy, z_top], [-hx, hy, z_top],
    ], dtype=np.float64)
    c, s = math.cos(yaw_rad), math.sin(yaw_rad)
    rot = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])
    V = local @ rot.T + np.array([center[0], center[1], 0.0])
    T = np.array([
        [0, 1, 5], [0, 5, 4], [1, 2, 6], [1, 6, 5],
        [2, 3, 7], [2, 7, 6], [3, 0, 4], [3, 4, 7],
        [4, 5, 6], [4, 6, 7],
    ], dtype=np.int64)
    return V, T


def _flat_normals(V: np.ndarray, T: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """面単位のくっきりした法線を持つ展開メッシュを返す。"""
    tri_v = V[T]
    fn = unit(np.cross(tri_v[:, 1] - tri_v[:, 0], tri_v[:, 2] - tri_v[:, 0]))
    out_v = tri_v.reshape(-1, 3)
    out_n = np.repeat(fn, 3, axis=0)
    out_t = np.arange(len(out_v), dtype=np.int64).reshape(-1, 3)
    return out_v, out_t, out_n


def _placement_bytes(placements: list[dict[str, Any]], collisions: list[dict[str, Any]]) -> int:
    # 1配置あたりのPython辞書+配列の実用見積もりバイト数
    return len(placements) * 320 + len(collisions) * 160


class WorldStreamer:
    """大規模ワールドを区画単位で分割読み込み・自動LOD・編集保持する管理クラス。

    ``halo.graphics.Display``（GR02）の ``distance``・``leaf_lod``・``occlusion`` と互換。
    """

    def __init__(
        self,
        *,
        profile: str = "forest",
        seed: int = 21,
        chunk_size: float = 24.0,
        base_segments: int = 16,
        view_distance: float = 72.0,
        lod_distances: tuple[float, float] = (30.0, 54.0),
        memory_budget_mb: float = 4.0,
        lookahead_seconds: float = 1.2,
        max_walk_slope_deg: float = 38.0,
        display: Display | None = None,
        height_fn: HeightFn | None = None,
        edit_log: ChunkEditLog | None = None,
        props_per_chunk: int = 5,
    ):
        if chunk_size <= 0:
            raise ValueError("chunk_size は正の値が必要です")
        if base_segments < 4 or base_segments % 4 != 0:
            raise ValueError("base_segments は 4 以上の 4 の倍数にしてください")
        if memory_budget_mb <= 0:
            raise ValueError("memory_budget_mb は正の値が必要です")
        if lod_distances[0] >= lod_distances[1]:
            raise ValueError("lod_distances は (mid, far) で mid < far にしてください")

        self.profile = profile
        self.seed = int(seed)
        self.chunk_size = float(chunk_size)
        self.base_segments = int(base_segments)
        self.display = display or Display()
        self.lookahead_seconds = float(lookahead_seconds)
        self.max_walk_slope_deg = float(max_walk_slope_deg)
        self.props_per_chunk = int(max(0, props_per_chunk))

        # GR02 Display 互換: distance > 0 なら描画距離上限へ反映
        if self.display.distance > 0:
            self.view_distance = float(self.display.distance)
        else:
            self.view_distance = float(view_distance)

        # GR02 Display 互換: leaf_lod > 0 なら近景/中景と葉LODの切替距離へ反映
        if self.display.leaf_lod > 0:
            leaf_d = float(self.display.leaf_lod)
            self.leaf_lod_distance = leaf_d
            mid_d = min(float(lod_distances[0]), leaf_d)
            far_d = max(mid_d + 1.0, min(float(lod_distances[1]), self.view_distance))
            self.lod_distances = (mid_d, far_d)
        else:
            self.leaf_lod_distance = float(lod_distances[1])
            self.lod_distances = (float(lod_distances[0]), float(lod_distances[1]))

        self.memory_budget_bytes = int(round(float(memory_budget_mb) * 1024 * 1024))
        self._base_height_fn: HeightFn = height_fn or _make_profile_height_fn(profile, seed)
        self.edit_log = edit_log if edit_log is not None else ChunkEditLog()

        self.chunks: dict[ChunkId, LoadedChunk] = {}
        self.pos = np.array([0.0, 0.0], dtype=np.float64)
        self.yaw_deg = 0.0
        self.velocity = np.array([0.0, 0.0], dtype=np.float64)
        self.step_count = 0

        # 計測ログ
        self.total_transfer_bytes = 0
        self.per_chunk_transfer_bytes: dict[str, int] = {}
        self.evicted_count = 0
        self.loaded_count = 0
        self.lod_switches = 0
        self.max_resident_bytes = 0
        self.budget_violations = 0
        self.last_stall_ms = 0.0
        self.max_stall_ms = 0.0
        self.stall_history_ms: list[float] = []
        self.prefetch_hits = 0
        self.prefetch_misses = 0
        self.occluded_chunks = 0
        self.distance_skipped_chunks = 0
        self._prefetched_ids: set[ChunkId] = set()
        self._last_chunk: ChunkId | None = None

    # --- 高さ・法線・LOD計算 ---

    def _total_height_fn(self) -> HeightFn:
        base = self._base_height_fn
        log = self.edit_log

        def total(x: np.ndarray, y: np.ndarray) -> np.ndarray:
            return np.asarray(base(x, y), dtype=np.float64) + log.height_delta(x, y)

        return total

    def height(self, x: float | np.ndarray, y: float | np.ndarray) -> float | np.ndarray:
        """連続標高 [m] を返す（全域一括評価と差0）。"""
        xa = np.asarray(x, dtype=np.float64)
        ya = np.asarray(y, dtype=np.float64)
        z = self._total_height_fn()(xa, ya)
        if np.ndim(x) == 0 and np.ndim(y) == 0:
            return float(z)
        return z

    def normal(self, x: float, y: float) -> np.ndarray:
        """連続法線 (3,) を返す。"""
        _, n = _eval_height_and_normal(self._total_height_fn(), np.array([x]), np.array([y]))
        return n[0]

    def seg_of_lod(self, lod: LodLevel) -> int:
        if lod == LodLevel.NEAR:
            return self.base_segments
        if lod == LodLevel.MID:
            return max(2, self.base_segments // 2)
        return max(2, self.base_segments // 4)

    def chunk_center(self, cid: ChunkId) -> np.ndarray:
        return np.array([(cid[0] + 0.5) * self.chunk_size, (cid[1] + 0.5) * self.chunk_size], dtype=np.float64)

    def lod_for_chunk(self, cid: ChunkId, pos: np.ndarray) -> LodLevel:
        d = float(np.linalg.norm(self.chunk_center(cid) - pos[:2]))
        # 自分の足元と最近傍距離は必ず NEAR
        if cid == chunk_of(pos[0], pos[1], self.chunk_size) or d < self.lod_distances[0]:
            return LodLevel.NEAR
        if d < self.lod_distances[1]:
            return LodLevel.MID
        return LodLevel.FAR

    def _chunk_dist_to_point(self, cid: ChunkId, pos: np.ndarray) -> float:
        s = self.chunk_size
        x0, y0 = cid[0] * s, cid[1] * s
        cx = min(max(float(pos[0]), x0), x0 + s)
        cy = min(max(float(pos[1]), y0), y0 + s)
        return math.hypot(float(pos[0]) - cx, float(pos[1]) - cy)

    # --- 決定論的配置生成（重複0・欠落0） ---

    def generate_base_placements(self, cid: ChunkId) -> list[dict[str, Any]]:
        """区画内の基底配置を決定論的に生成する（他区画と重複しない）。"""
        if self.props_per_chunk <= 0:
            return []
        rng = np.random.default_rng(_seed_u64("props", self.profile, self.seed, cid[0], cid[1]))
        items: list[dict[str, Any]] = []
        s = self.chunk_size
        x0, y0 = cid[0] * s, cid[1] * s
        hfn = self._total_height_fn()

        for i in range(self.props_per_chunk):
            # 区画境界の内側に収めて所有区画を一意にする
            margin = 0.06 * s
            px = float(rng.uniform(x0 + margin, x0 + s - margin))
            py = float(rng.uniform(y0 + margin, y0 + s - margin))
            z_arr, n_arr = _eval_height_and_normal(hfn, np.array([px]), np.array([py]))
            pz = float(z_arr[0])
            slope = math.degrees(math.acos(float(np.clip(n_arr[0, 2], -1.0, 1.0))))
            roll = float(rng.random())

            if self.profile == "forest":
                if roll < 0.45:
                    kind, species = "tree", "broadleaf"
                    scale = float(rng.uniform(0.8, 1.35))
                    radius = 0.42 * scale
                    height = 6.2 * scale
                elif roll < 0.80:
                    kind, species = "pine", "cedar"
                    scale = float(rng.uniform(0.85, 1.4))
                    radius = 0.36 * scale
                    height = 8.4 * scale
                elif roll < 0.94:
                    kind, species = "rock", "moss_rock"
                    scale = float(rng.uniform(0.65, 1.3))
                    radius = 0.85 * scale
                    height = 1.1 * scale
                else:
                    kind, species = "building", "hut"
                    scale = float(rng.uniform(0.9, 1.15))
                    radius = 2.0 * scale
                    height = 3.2 * scale
            else:  # snow
                if roll < 0.55:
                    kind, species = "pine", "snow_pine"
                    scale = float(rng.uniform(0.8, 1.35))
                    radius = 0.38 * scale
                    height = 7.6 * scale
                elif roll < 0.90:
                    kind, species = "rock", "granite"
                    scale = float(rng.uniform(0.7, 1.5))
                    radius = 0.95 * scale
                    height = 1.25 * scale
                else:
                    kind, species = "building", "lodge"
                    scale = float(rng.uniform(0.9, 1.15))
                    radius = 2.2 * scale
                    height = 3.4 * scale

            # 急斜面には建物を置かない（岩にフォールバック）
            if kind == "building" and slope > 22.0:
                kind, species = "rock", "boulder"
                radius = 0.9 * scale
                height = 1.2 * scale

            pid = f"{self.profile}_{cid[0]}_{cid[1]}_{i}"
            items.append({
                "id": pid,
                "kind": kind,
                "species": species,
                "x": px,
                "y": py,
                "z": pz,
                "yaw_deg": float(rng.uniform(0.0, 360.0)),
                "scale": scale,
                "radius": radius,
                "height": height,
                "hand_placed": False,
                "chunk": [cid[0], cid[1]],
            })
        return items

    def _effective_placements(self, cid: ChunkId) -> list[dict[str, Any]]:
        """基底配置 + EditLog（追加・削除・手置きフラグ）を適用した配置一覧。"""
        ck = _chunk_key(cid)
        removed = self.edit_log.removed.get(ck, set())
        hand = self.edit_log.hand_placed.get(ck, set())
        hfn = self._total_height_fn()

        out: list[dict[str, Any]] = []
        seen: set[str] = set()
        for item in self.generate_base_placements(cid):
            pid = item["id"]
            if pid in removed:
                continue
            rec = dict(item)
            rec["hand_placed"] = bool(rec.get("hand_placed") or pid in hand)
            out.append(rec)
            seen.add(pid)
        for item in self.edit_log.added.get(ck, []):
            pid = item["id"]
            if pid in removed or pid in seen:
                continue
            rec = dict(item)
            # 地形編集後の地表高に追従（浮き防止）
            rec["z"] = float(hfn(np.array([rec["x"]]), np.array([rec["y"]]))[0])
            rec["hand_placed"] = bool(rec.get("hand_placed") or pid in hand)
            out.append(rec)
            seen.add(pid)
        return out

    def _build_collisions(self, placements: list[dict[str, Any]]) -> list[dict[str, Any]]:
        cols: list[dict[str, Any]] = []
        for it in placements:
            cols.append({
                "id": it["id"],
                "kind": it["kind"],
                "x": float(it["x"]),
                "y": float(it["y"]),
                "z": float(it["z"]),
                "radius": float(it.get("radius", 0.5)),
                "height": float(it.get("height", 2.0)),
            })
        return cols

    # --- 区画生成・解放 ---

    def _build_chunk(self, cid: ChunkId, lod: LodLevel) -> LoadedChunk:
        seg = self.seg_of_lod(lod)
        xs = _grid_axis(cid[0], self.chunk_size, seg)
        ys = _grid_axis(cid[1], self.chunk_size, seg)
        gx, gy = np.meshgrid(xs, ys, indexing="xy")  # (seg+1, seg+1)
        z, n = _eval_height_and_normal(self._total_height_fn(), gx, gy)

        # 離散セル標高オフセット（EditLog）
        ck = _chunk_key(cid)
        offsets = self.edit_log.cell_offsets.get(ck)
        if offsets:
            for k, dz in offsets.items():
                ox_s, oy_s = k.split(",")
                ox, oy = int(ox_s), int(oy_s)
                if 0 <= ox <= seg and 0 <= oy <= seg:
                    z[oy, ox] += float(dz)

        V = np.stack([gx, gy, z], axis=-1).reshape(-1, 3)
        N = n.reshape(-1, 3)
        T = _quad_grid_triangles(seg)
        placements = self._effective_placements(cid)
        collisions = self._build_collisions(placements)
        nbytes = int(V.nbytes + N.nbytes + T.nbytes + _placement_bytes(placements, collisions))
        return LoadedChunk(
            id=cid,
            lod=lod,
            seg=seg,
            V=V,
            N=N,
            T=T,
            placements=placements,
            collisions=collisions,
            nbytes=nbytes,
            loaded_step=self.step_count,
            last_used_step=self.step_count,
        )

    def resident_bytes(self) -> int:
        return sum(c.nbytes for c in self.chunks.values())

    def rebuild_dirty_chunks(self, cids: Iterable[ChunkId] | None = None) -> int:
        """編集済みの常駐区画だけを再構築する。"""
        targets = list(self.chunks) if cids is None else [c for c in cids if c in self.chunks]
        rebuilt = 0
        for cid in targets:
            old = self.chunks[cid]
            new = self._build_chunk(cid, old.lod)
            new.last_used_step = old.last_used_step
            self.chunks[cid] = new
            self.total_transfer_bytes += new.nbytes
            ck = _chunk_key(cid)
            self.per_chunk_transfer_bytes[ck] = self.per_chunk_transfer_bytes.get(ck, 0) + new.nbytes
            rebuilt += 1
        self.max_resident_bytes = max(self.max_resident_bytes, self.resident_bytes())
        return rebuilt

    # --- 編集ラッパー（常駐反映＋解放後も永続保持） ---

    def apply_height_brush(
        self, x: float, y: float, radius: float, delta: float, *, falloff: str = "smooth"
    ) -> str:
        eid = self.edit_log.add_height_brush(x, y, radius, delta, self.chunk_size, falloff=falloff)
        cx0, cy0 = chunk_of(x - radius, y - radius, self.chunk_size)
        cx1, cy1 = chunk_of(x + radius, y + radius, self.chunk_size)
        dirty = [(cx, cy) for cy in range(cy0, cy1 + 1) for cx in range(cx0, cx1 + 1)]
        self.rebuild_dirty_chunks(dirty)
        return eid

    def add_placement(self, item: dict[str, Any], *, hand_placed: bool = False) -> dict[str, Any]:
        rec = self.edit_log.add_placement(item, self.chunk_size, hand_placed=hand_placed)
        cid = (rec["chunk"][0], rec["chunk"][1])
        if cid in self.chunks:
            self.rebuild_dirty_chunks([cid])
        return rec

    def remove_placement(self, cid: ChunkId, item_id: str, *, allow_hand_placed: bool = False) -> bool:
        ok = self.edit_log.remove_placement(cid, item_id, allow_hand_placed=allow_hand_placed)
        if ok and cid in self.chunks:
            self.rebuild_dirty_chunks([cid])
        return ok

    # --- 視錐台・先読み・更新 ---

    def visible_chunks(self, pos: Iterable[float] | None = None, yaw_deg: float | None = None, fov_deg: float = 110.0) -> list[ChunkId]:
        """現在位置と向きから視錐台（距離＋水平FOV）内の常駐区画を返す。"""
        p = self.pos if pos is None else np.asarray(pos, dtype=np.float64)[:2]
        yaw = self.yaw_deg if yaw_deg is None else float(yaw_deg)
        fwd = np.array([math.cos(math.radians(yaw)), math.sin(math.radians(yaw))], dtype=np.float64)
        cos_half = math.cos(math.radians(fov_deg * 0.5))
        half_diag = self.chunk_size * math.sqrt(0.5)
        out: list[ChunkId] = []
        for cid in self.chunks:
            d = self._chunk_dist_to_point(cid, p)
            if d > self.view_distance:
                continue
            vec = self.chunk_center(cid) - p
            dist = float(np.linalg.norm(vec))
            if dist <= half_diag:
                out.append(cid)
                continue
            if float(np.dot(vec / dist, fwd)) >= cos_half - (half_diag / dist):
                out.append(cid)
        return sorted(out)

    def _desired_chunks(self, pos: np.ndarray, velocity: np.ndarray, yaw_deg: float) -> tuple[dict[ChunkId, LodLevel], set[ChunkId]]:
        cur = chunk_of(pos[0], pos[1], self.chunk_size)
        # 1) 現在位置の視界距離内（正方形探索 → 円距離フィルタ）
        r_chunks = int(math.ceil(self.view_distance / self.chunk_size))
        desired: dict[ChunkId, LodLevel] = {}
        skipped = 0
        for cy in range(cur[1] - r_chunks, cur[1] + r_chunks + 1):
            for cx in range(cur[0] - r_chunks, cur[0] + r_chunks + 1):
                cid = (cx, cy)
                d = self._chunk_dist_to_point(cid, pos)
                if d <= self.view_distance or cid == cur:
                    desired[cid] = self.lod_for_chunk(cid, pos)
                else:
                    skipped += 1
        self.distance_skipped_chunks = skipped

        # 2) 足元周辺の即時足場（最低1リングは常に NEAR で確保）
        critical: set[ChunkId] = {cur}
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                nid = (cur[0] + dx, cur[1] + dy)
                if nid in desired or self._chunk_dist_to_point(nid, pos) <= self.chunk_size * 1.5:
                    desired[nid] = LodLevel.NEAR if (dx == 0 and dy == 0) else min(desired.get(nid, LodLevel.MID), LodLevel.MID)
                    if abs(dx) <= 1 and abs(dy) <= 1:
                        critical.add(nid)

        # 3) 進行方向先読み（velocity + yaw 方向）
        speed = float(np.linalg.norm(velocity[:2]))
        if speed > 0.1:
            fwd = velocity[:2] / speed
            lead = max(self.chunk_size * 0.65, speed * self.lookahead_seconds)
        else:
            rad = math.radians(yaw_deg)
            fwd = np.array([math.cos(rad), math.sin(rad)], dtype=np.float64)
            lead = self.chunk_size * 0.75
        for frac in (0.5, 1.0):
            ahead = pos[:2] + fwd * (lead * frac)
            aid = chunk_of(ahead[0], ahead[1], self.chunk_size)
            desired[aid] = LodLevel.NEAR
            critical.add(aid)

        return desired, critical

    def update(
        self,
        pos: Iterable[float],
        velocity: Iterable[float] = (0.0, 0.0),
        yaw_deg: float = 0.0,
    ) -> dict[str, Any]:
        """現在位置・速度・向きから常駐区画とLODを更新し、計測情報を返す。"""
        t0 = time.perf_counter()
        self.step_count += 1
        p = np.asarray(pos, dtype=np.float64)[:2].copy()
        v = np.asarray(velocity, dtype=np.float64)[:2].copy()
        self.pos = p
        self.velocity = v
        self.yaw_deg = float(yaw_deg)

        cur = chunk_of(p[0], p[1], self.chunk_size)
        if self._last_chunk is not None and cur != self._last_chunk:
            if cur in self._prefetched_ids:
                self.prefetch_hits += 1
            else:
                self.prefetch_misses += 1
        self._last_chunk = cur

        desired, critical = self._desired_chunks(p, v, self.yaw_deg)
        visible = set(self._visible_from_ids(desired.keys(), p, self.yaw_deg))
        self.occluded_chunks = max(0, len(desired) - len(visible)) if self.display.occlusion else 0

        loaded_now: list[ChunkId] = []
        lod_changed: list[ChunkId] = []
        evicted_now: list[ChunkId] = []
        transfer_now = 0

        # 対象外を優先解放（メモリ枠を空けてから新規読込）
        for cid in list(self.chunks):
            if cid not in desired:
                del self.chunks[cid]
                evicted_now.append(cid)
                self.evicted_count += 1

        # 距離・優先度順にロード / LOD更新
        order = sorted(
            desired.items(),
            key=lambda kv: (0 if kv[0] in critical else (1 if kv[0] in visible else 2), self._chunk_dist_to_point(kv[0], p)),
        )
        for cid, want_lod in order:
            existing = self.chunks.get(cid)
            if existing is None:
                ch = self._build_chunk(cid, want_lod)
                self.chunks[cid] = ch
                loaded_now.append(cid)
                self.loaded_count += 1
                transfer_now += ch.nbytes
                self.total_transfer_bytes += ch.nbytes
                ck = _chunk_key(cid)
                self.per_chunk_transfer_bytes[ck] = self.per_chunk_transfer_bytes.get(ck, 0) + ch.nbytes
            else:
                existing.last_used_step = self.step_count
                if existing.lod != want_lod:
                    ch = self._build_chunk(cid, want_lod)
                    ch.last_used_step = self.step_count
                    self.chunks[cid] = ch
                    lod_changed.append(cid)
                    self.lod_switches += 1
                    transfer_now += ch.nbytes
                    self.total_transfer_bytes += ch.nbytes
                    ck = _chunk_key(cid)
                    self.per_chunk_transfer_bytes[ck] = self.per_chunk_transfer_bytes.get(ck, 0) + ch.nbytes

        # メモリ上限の厳密順守（現在足元の区画は最後に保護）
        res = self.resident_bytes()
        if res > self.memory_budget_bytes:
            victims = sorted(
                self.chunks.keys(),
                key=lambda cid: (
                    2 if cid == cur else (1 if cid in critical else 0),
                    1 if cid in visible else 0,
                    -self._chunk_dist_to_point(cid, p),
                    self.chunks[cid].last_used_step,
                ),
            )
            for cid in victims:
                if res <= self.memory_budget_bytes:
                    break
                if cid == cur:
                    continue
                res -= self.chunks[cid].nbytes
                del self.chunks[cid]
                evicted_now.append(cid)
                self.evicted_count += 1

        res = self.resident_bytes()
        if res > self.memory_budget_bytes:
            self.budget_violations += 1
        self.max_resident_bytes = max(self.max_resident_bytes, res)

        # 次フレーム以降の先読み判定用に現在常駐している足元外区画を記録
        self._prefetched_ids = set(self.chunks.keys())

        stall_ms = (time.perf_counter() - t0) * 1000.0
        self.last_stall_ms = stall_ms
        self.max_stall_ms = max(self.max_stall_ms, stall_ms)
        self.stall_history_ms.append(stall_ms)

        lod_counts = {0: 0, 1: 0, 2: 0}
        for c in self.chunks.values():
            lod_counts[int(c.lod)] += 1

        return {
            "step": self.step_count,
            "current_chunk": list(cur),
            "resident_chunks": len(self.chunks),
            "loaded": [list(c) for c in loaded_now],
            "evicted": [list(c) for c in evicted_now],
            "lod_changed": [list(c) for c in lod_changed],
            "lod_counts": lod_counts,
            "transfer_bytes": transfer_now,
            "resident_bytes": res,
            "budget_bytes": self.memory_budget_bytes,
            "stall_ms": stall_ms,
            "occluded_chunks": self.occluded_chunks,
            "distance_skipped_chunks": self.distance_skipped_chunks,
        }

    def _visible_from_ids(self, ids: Iterable[ChunkId], pos: np.ndarray, yaw_deg: float, fov_deg: float = 110.0) -> list[ChunkId]:
        fwd = np.array([math.cos(math.radians(yaw_deg)), math.sin(math.radians(yaw_deg))], dtype=np.float64)
        cos_half = math.cos(math.radians(fov_deg * 0.5))
        half_diag = self.chunk_size * math.sqrt(0.5)
        out: list[ChunkId] = []
        for cid in ids:
            vec = self.chunk_center(cid) - pos[:2]
            dist = float(np.linalg.norm(vec))
            if dist <= half_diag or float(np.dot(vec / dist, fwd)) >= cos_half - (half_diag / dist):
                out.append(cid)
        return out

    # --- 歩行面・配置物・境界検証 ---

    def walkable_surface(self, x: float, y: float) -> dict[str, Any]:
        """(x, y) の足場・法線・傾斜・衝突を返す（区画状態に関わらず欠落0）。"""
        cid = chunk_of(x, y, self.chunk_size)
        z = float(self.height(x, y))
        n = self.normal(x, y)
        slope_deg = math.degrees(math.acos(float(np.clip(n[2], -1.0, 1.0))))
        ch = self.chunks.get(cid)
        loaded = ch is not None
        cols = ch.collisions if ch is not None else self._build_collisions(self._effective_placements(cid))
        hits: list[str] = []
        for col in cols:
            if math.hypot(float(x) - col["x"], float(y) - col["y"]) < col["radius"]:
                hits.append(col["id"])
        walkable = (slope_deg <= self.max_walk_slope_deg) and (not hits)
        return {
            "x": float(x),
            "y": float(y),
            "z": z,
            "normal": [float(n[0]), float(n[1]), float(n[2])],
            "slope_deg": float(slope_deg),
            "walkable": bool(walkable),
            "blocked_by": hits[0] if hits else None,
            "collisions": cols,
            "chunk": [cid[0], cid[1]],
            "loaded": loaded,
        }

    def placements(self, cid: ChunkId | None = None) -> list[dict[str, Any]]:
        """指定区画（または全常駐区画）の配置一覧を返す。"""
        if cid is not None:
            ch = self.chunks.get(cid)
            return [dict(x) for x in (ch.placements if ch is not None else self._effective_placements(cid))]
        out: list[dict[str, Any]] = []
        for c in sorted(self.chunks):
            out.extend(dict(x) for x in self.chunks[c].placements)
        return out

    def all_placements_in_bounds(self, x0: float, y0: float, x1: float, y1: float) -> list[dict[str, Any]]:
        """矩形範囲の有効配置を全域参照で返す（重複0・欠落0比較用）。"""
        cx0, cy0 = chunk_of(x0, y0, self.chunk_size)
        cx1, cy1 = chunk_of(x1, y1, self.chunk_size)
        out: list[dict[str, Any]] = []
        for cy in range(cy0, cy1 + 1):
            for cx in range(cx0, cx1 + 1):
                for it in self._effective_placements((cx, cy)):
                    if x0 <= it["x"] <= x1 and y0 <= it["y"] <= y1:
                        out.append(it)
        return out

    def _stitched_vertices(self, ch: LoadedChunk) -> tuple[np.ndarray, np.ndarray]:
        """隣接する粗LOD区画に合わせて境界頂点を線形補間し T-junction 穴を 0 にする。"""
        seg = ch.seg
        cols = seg + 1
        V = ch.V.reshape(cols, cols, 3).copy()
        N = ch.N.reshape(cols, cols, 3).copy()
        cx, cy = ch.id

        def stitch_edge(vals_v: np.ndarray, vals_n: np.ndarray, neighbor_id: ChunkId) -> None:
            nb = self.chunks.get(neighbor_id)
            if nb is None or nb.seg >= seg:
                return
            if seg % nb.seg != 0:
                return
            step = seg // nb.seg
            for k0 in range(0, seg, step):
                k1 = k0 + step
                for k in range(k0 + 1, k1):
                    t = (k - k0) / float(step)
                    vals_v[k, 2] = (1.0 - t) * vals_v[k0, 2] + t * vals_v[k1, 2]
                    nm = (1.0 - t) * vals_n[k0] + t * vals_n[k1]
                    vals_n[k] = unit(nm)

        # W (-X), E (+X), S (-Y), N (+Y)
        stitch_edge(V[:, 0], N[:, 0], (cx - 1, cy))
        stitch_edge(V[:, seg], N[:, seg], (cx + 1, cy))
        stitch_edge(V[0, :], N[0, :], (cx, cy - 1))
        stitch_edge(V[seg, :], N[seg, :], (cx, cy + 1))
        return V.reshape(-1, 3), N.reshape(-1, 3)

    def measure_boundary_gaps(self, *, stitch: bool = True) -> dict[str, float]:
        """常駐中の全隣接区画ペアで境界座標・標高・法線の最大差を計測する。"""
        max_pos_gap = 0.0
        max_z_gap_same = 0.0
        max_z_gap_mixed = 0.0
        max_n_gap_same = 0.0
        pairs_same = 0
        pairs_mixed = 0

        cached: dict[ChunkId, tuple[np.ndarray, np.ndarray]] = {}
        for cid, ch in self.chunks.items():
            cached[cid] = self._stitched_vertices(ch) if stitch else (ch.V, ch.N)

        for cid, ch in self.chunks.items():
            cx, cy = cid
            cols = ch.seg + 1
            Va = cached[cid][0].reshape(cols, cols, 3)
            Na = cached[cid][1].reshape(cols, cols, 3)

            for dx, dy in ((1, 0), (0, 1)):
                nid = (cx + dx, cy + dy)
                nb = self.chunks.get(nid)
                if nb is None:
                    continue
                ncols = nb.seg + 1
                Vb = cached[nid][0].reshape(ncols, ncols, 3)
                Nb = cached[nid][1].reshape(ncols, ncols, 3)

                if dx == 1:
                    ea_v, ea_n = Va[:, ch.seg], Na[:, ch.seg]
                    eb_v, eb_n = Vb[:, 0], Nb[:, 0]
                else:
                    ea_v, ea_n = Va[ch.seg, :], Na[ch.seg, :]
                    eb_v, eb_n = Vb[0, :], Nb[0, :]

                if ch.seg == nb.seg:
                    pairs_same += 1
                    max_pos_gap = max(max_pos_gap, float(np.abs(ea_v - eb_v).max()))
                    max_z_gap_same = max(max_z_gap_same, float(np.abs(ea_v[:, 2] - eb_v[:, 2]).max()))
                    max_n_gap_same = max(max_n_gap_same, float(np.abs(ea_n - eb_n).max()))
                else:
                    pairs_mixed += 1
                    # 細側境界の点を粗側折れ線上へ投影して縦ギャップを厳密計測
                    fine_v, coarse_v = (ea_v, eb_v) if len(ea_v) > len(eb_v) else (eb_v, ea_v)
                    u_axis = 1 if dx == 1 else 0
                    z_interp = np.interp(fine_v[:, u_axis], coarse_v[:, u_axis], coarse_v[:, 2])
                    gap = float(np.abs(fine_v[:, 2] - z_interp).max())
                    max_z_gap_mixed = max(max_z_gap_mixed, gap)
                    max_pos_gap = max(max_pos_gap, gap)

        return {
            "pairs_same_lod": pairs_same,
            "pairs_mixed_lod": pairs_mixed,
            "max_pos_gap_m": max_pos_gap,
            "max_z_gap_same_m": max_z_gap_same,
            "max_z_gap_mixed_m": max_z_gap_mixed,
            "max_normal_gap_same": max_n_gap_same,
        }

    # --- Part 変換（halo.portable.views 互換） ---

    def to_parts(
        self,
        *,
        include_props: bool = True,
        stitch: bool = True,
        only_visible: bool = False,
        lod_colors: bool = False,
    ) -> list[Part]:
        """常駐区画の地形と配置物を ``halo.core.geom.Part`` 一覧として返す。"""
        if self.profile == "snow":
            base_cols = [lin("#dde8f5"), lin("#c6d6ea"), lin("#a8bcd6")]
            lod_tint = [lin("#e2ecf8"), lin("#9cbce2"), lin("#6886b2")]
            trunk_mat = Material("trunk_snow", color=tuple(lin("#4f3e31")), role="world")
            foliage_mat = Material("pine_snow", color=tuple(lin("#355c47")), role="world")
            rock_mat = Material("rock_snow", color=tuple(lin("#7d8591")), role="world")
            wall_mat = Material("lodge_wall", color=tuple(lin("#8a6646")), role="world")
            roof_mat = Material("lodge_roof", color=tuple(lin("#dce6f2")), role="world")
        else:
            base_cols = [lin("#56793b"), lin("#6f8d49"), lin("#8b9f5a")]
            lod_tint = [lin("#4e9a54"), lin("#c8a94a"), lin("#b86452")]
            trunk_mat = Material("trunk", color=tuple(lin("#5d432f")), role="world")
            foliage_mat = Material("foliage", color=tuple(lin("#396830")), role="world")
            rock_mat = Material("rock", color=tuple(lin("#7b7a72")), role="world")
            wall_mat = Material("hut_wall", color=tuple(lin("#a88b67")), role="world")
            roof_mat = Material("hut_roof", color=tuple(lin("#6b4432")), role="world")
        target_ids = self.visible_chunks() if only_visible else sorted(self.chunks)

        parts: list[Part] = []
        prop_v: dict[str, list[np.ndarray]] = {}
        prop_t: dict[str, list[np.ndarray]] = {}
        prop_n: dict[str, list[np.ndarray]] = {}
        prop_m: dict[str, Material] = {
            "trunk": trunk_mat,
            "foliage": foliage_mat,
            "rock": rock_mat,
            "wall": wall_mat,
            "roof": roof_mat,
        }

        def push_prop(key: str, V: np.ndarray, T: np.ndarray) -> None:
            fv, ft, fn = _flat_normals(V, T)
            prop_v.setdefault(key, []).append(fv)
            prop_t.setdefault(key, []).append(ft)
            prop_n.setdefault(key, []).append(fn)

        for cid in target_ids:
            ch = self.chunks.get(cid)
            if ch is None:
                continue
            V, N = self._stitched_vertices(ch) if stitch else (ch.V, ch.N)
            if lod_colors:
                mat_col = tuple(lod_tint[int(ch.lod)])
            else:
                mat_col = tuple(base_cols[int(ch.lod)])
            mats = [Material(f"terrain_lod{int(ch.lod)}", color=mat_col, role="world")]
            parts.append(Part(f"chunk_{cid[0]}_{cid[1]}_lod{int(ch.lod)}", V, ch.T, mats, N=N))

            if not include_props:
                continue
            for it in ch.placements:
                d = math.hypot(it["x"] - float(self.pos[0]), it["y"] - float(self.pos[1]))
                if d > self.view_distance:
                    continue
                center = np.array([it["x"], it["y"], it["z"]], dtype=np.float64)
                sc = float(it.get("scale", 1.0))
                yaw = math.radians(float(it.get("yaw_deg", 0.0)))
                kind = it["kind"]
                # GR02 leaf_lod 互換: 遠景では低ポリ樹冠に簡略化
                sides = 4 if (ch.lod == LodLevel.FAR or d > self.leaf_lod_distance) else (5 if ch.lod == LodLevel.MID else 6)

                if kind in ("tree", "pine"):
                    th = (2.1 if kind == "tree" else 1.8) * sc
                    tr = 0.24 * sc
                    push_prop("trunk", *_make_prism(center + [0, 0, -0.35], tr, tr * 0.72, th + 0.35, max(4, sides)))
                    if kind == "tree":
                        push_prop("foliage", *_make_prism(center + [0, 0, th * 0.75], 1.55 * sc, 0.9 * sc, 2.9 * sc, sides))
                    else:
                        layers = 1 if sides == 4 else (2 if sides == 5 else 3)
                        for lv in range(layers):
                            zb = (1.35 + lv * 1.45) * sc
                            rr = (2.05 - lv * 0.45) * sc
                            hh = (2.7 - lv * 0.35) * sc
                            push_prop("foliage", *_make_prism(center + [0, 0, zb], rr, 0.08 * sc, hh, sides))
                elif kind == "rock":
                    push_prop("rock", *_make_rock(center, 0.85 * sc, yaw))
                elif kind == "building":
                    # 4隅の実標高の最低点に合わせて基礎を接地（斜面での浮き0・過剰な突き抜け防止）
                    sx, sy = 3.2 * sc, 2.6 * sc
                    hx, hy = sx * 0.5, sy * 0.5
                    cy_r, sy_r = math.cos(yaw), math.sin(yaw)
                    corners_xy = np.array([
                        [center[0] + cy_r * dx - sy_r * dy, center[1] + sy_r * dx + cy_r * dy]
                        for dx, dy in ((-hx, -hy), (hx, -hy), (hx, hy), (-hx, hy))
                    ], dtype=np.float64)
                    z_corners = np.asarray(self.height(corners_xy[:, 0], corners_xy[:, 1]), dtype=np.float64)
                    z_bot = float(z_corners.min()) - 0.15
                    z_top = max(float(center[2]), float(z_corners.max())) + 2.1 * sc
                    push_prop("wall", *_make_box(center, sx, sy, z_bot, z_top, yaw))
                    push_prop("roof", *_make_prism(np.array([center[0], center[1], z_top]), 2.5 * sc, 0.1 * sc, 1.35 * sc, 4, yaw + math.pi * 0.25))

        for key in ("trunk", "foliage", "rock", "wall", "roof"):
            if key not in prop_v:
                continue
            off = 0
            ts = []
            for fv, ft in zip(prop_v[key], prop_t[key]):
                ts.append(ft + off)
                off += len(fv)
            V_all = np.concatenate(prop_v[key], axis=0)
            N_all = np.concatenate(prop_n[key], axis=0)
            T_all = np.concatenate(ts, axis=0)
            parts.append(Part(f"props_{key}", V_all, T_all, [prop_m[key]], N=N_all))

        return parts

    # --- スナップショット保存・復元（編集消失0） ---

    def snapshot(self) -> dict[str, Any]:
        return {
            "version": 1,
            "profile": self.profile,
            "seed": self.seed,
            "chunk_size": self.chunk_size,
            "base_segments": self.base_segments,
            "pos": [float(self.pos[0]), float(self.pos[1])],
            "yaw_deg": float(self.yaw_deg),
            "velocity": [float(self.velocity[0]), float(self.velocity[1])],
            "view_distance": self.view_distance,
            "lod_distances": [self.lod_distances[0], self.lod_distances[1]],
            "memory_budget_bytes": self.memory_budget_bytes,
            "edit_log": self.edit_log.to_dict(),
            "loaded_chunks": [list(c) for c in sorted(self.chunks)],
        }

    def restore(self, snap: dict[str, Any]) -> dict[str, Any]:
        self.edit_log = ChunkEditLog.from_dict(snap["edit_log"])
        self.chunks.clear()
        return self.update(snap["pos"], snap.get("velocity", (0.0, 0.0)), snap.get("yaw_deg", 0.0))

    def metrics(self) -> dict[str, Any]:
        """現在の計測サマリをJSON互換辞書で返す。"""
        lod_counts = {0: 0, 1: 0, 2: 0}
        for c in self.chunks.values():
            lod_counts[int(c.lod)] += 1
        return {
            "profile": self.profile,
            "seed": self.seed,
            "chunk_size": self.chunk_size,
            "view_distance": self.view_distance,
            "leaf_lod_distance": self.leaf_lod_distance,
            "lod_distances": list(self.lod_distances),
            "resident_chunks": len(self.chunks),
            "lod_counts": lod_counts,
            "resident_bytes": self.resident_bytes(),
            "max_resident_bytes": self.max_resident_bytes,
            "memory_budget_bytes": self.memory_budget_bytes,
            "budget_ok": self.max_resident_bytes <= self.memory_budget_bytes and self.budget_violations == 0,
            "budget_violations": self.budget_violations,
            "total_transfer_bytes": self.total_transfer_bytes,
            "loaded_count": self.loaded_count,
            "evicted_count": self.evicted_count,
            "lod_switches": self.lod_switches,
            "last_stall_ms": round(self.last_stall_ms, 3),
            "max_stall_ms": round(self.max_stall_ms, 3),
            "mean_stall_ms": round(float(np.mean(self.stall_history_ms)) if self.stall_history_ms else 0.0, 3),
            "prefetch_hits": self.prefetch_hits,
            "prefetch_misses": self.prefetch_misses,
            "occluded_chunks": self.occluded_chunks,
            "distance_skipped_chunks": self.distance_skipped_chunks,
            "edit_chunks": len(self.edit_log.chunk_ids()),
            "per_chunk_transfer_bytes": dict(sorted(self.per_chunk_transfer_bytes.items())),
        }


__all__ = [
    "ChunkEditLog",
    "ChunkId",
    "HeightFn",
    "LoadedChunk",
    "LodLevel",
    "WorldStreamer",
    "chunk_of",
]
