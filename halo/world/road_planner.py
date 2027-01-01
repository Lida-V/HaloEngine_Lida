# Copyright (c) 2026 Lida
"""R24: 地形に沿う道路・護岸・橋梁の計画と生成。

既存の halo/world/routes.py（River・sample）・halo/world/bridges.py（橋桁・欄干・橋台）・
halo/world/scene.py（world.items の path）と直接接続でき、純Python＋NumPy＋SciPyで動作する
（Windows / Linux / macOS 共通）。
"""
from __future__ import annotations

from dataclasses import dataclass, field
import heapq
import math
from typing import Callable, Iterable, Sequence

import numpy as np
from scipy.ndimage import gaussian_filter1d

from ..core.geom import Material, Part, lin, normals as calc_normals, unit
from ..spec import SpecError
from .mesh import box, ss
from .routes import River, points as validate_route_points, sample as sample_route

ROAD_KINDS = ("stone", "dirt", "gravel")
EXCLUSION_KINDS = ("circle", "polygon", "corridor")


def chunk_of(x: float, y: float, chunk_size: float) -> tuple[int, int]:
    """世界座標 (x, y) [m] を区画ID (cx, cy) に変換する（R22〜R24共通規約）。"""
    if chunk_size <= 0 or not math.isfinite(chunk_size):
        raise ValueError(f"chunk_size は正の有限値で指定してください: {chunk_size}")
    return (int(math.floor(float(x) / chunk_size)), int(math.floor(float(y) / chunk_size)))


class RoadPlanError(ValueError):
    """道路・橋梁計画が成立しない場合に具体的な座標 [x, y] と日本語理由を返す例外。"""

    def __init__(self, reason: str, point: Sequence[float] | None = None):
        self.reason = reason
        self.point = [float(point[0]), float(point[1])] if point is not None else None
        if self.point is not None:
            msg = f"{reason} (場所: [{self.point[0]:.2f}, {self.point[1]:.2f}])"
        else:
            msg = reason
        super().__init__(msg)


# ------------------------------------------------------------------ 禁止領域（R23・R24共通形式）

def _normalize_exclusion(zone: dict) -> dict:
    if hasattr(zone, "to_dict") and callable(zone.to_dict):
        zone = zone.to_dict()
    if not isinstance(zone, dict):
        raise RoadPlanError("禁止領域は辞書形式で指定してください")
    kind = zone.get("kind")
    zid = str(zone.get("id", ""))
    if kind == "circle":
        c = zone.get("center")
        r = zone.get("radius")
        if not (isinstance(c, (list, tuple)) and len(c) == 2 and type(r) in (int, float) and r > 0):
            raise RoadPlanError(f"禁止領域 '{zid}' (circle) の center/radius が不正です")
        return {"id": zid, "kind": "circle", "center": [float(c[0]), float(c[1])], "radius": float(r)}
    if kind == "polygon":
        pts = zone.get("points")
        if not (isinstance(pts, (list, tuple)) and len(pts) >= 3):
            raise RoadPlanError(f"禁止領域 '{zid}' (polygon) は3点以上の points が必要です")
        return {"id": zid, "kind": "polygon", "points": [[float(p[0]), float(p[1])] for p in pts]}
    if kind == "corridor":
        pts = zone.get("points")
        hw = zone.get("half_width")
        if not (isinstance(pts, (list, tuple)) and len(pts) >= 2 and type(hw) in (int, float) and hw > 0):
            raise RoadPlanError(f"禁止領域 '{zid}' (corridor) の points/half_width が不正です")
        return {
            "id": zid,
            "kind": "corridor",
            "points": [[float(p[0]), float(p[1])] for p in pts],
            "half_width": float(hw),
        }
    raise RoadPlanError(f"未対応の禁止領域種別です: {kind!r}（対応: {', '.join(EXCLUSION_KINDS)}）")


def _point_to_segment_dist(px: np.ndarray, py: np.ndarray, a: np.ndarray, b: np.ndarray) -> np.ndarray:
    ab = b - a
    denom = float(ab @ ab)
    if denom < 1e-12:
        return np.hypot(px - a[0], py - a[1])
    t = np.clip(((px - a[0]) * ab[0] + (py - a[1]) * ab[1]) / denom, 0.0, 1.0)
    return np.hypot(px - (a[0] + t * ab[0]), py - (a[1] + t * ab[1]))


def _points_in_polygon(px: np.ndarray, py: np.ndarray, poly: np.ndarray) -> np.ndarray:
    n = len(poly)
    inside = np.zeros(px.shape, dtype=bool)
    x0, y0 = poly[:, 0], poly[:, 1]
    x1, y1 = np.roll(x0, -1), np.roll(y0, -1)
    for i in range(n):
        cond = ((y0[i] > py) != (y1[i] > py))
        dy = y1[i] - y0[i]
        if abs(dy) < 1e-12:
            continue
        x_int = x0[i] + (py - y0[i]) * (x1[i] - x0[i]) / dy
        inside ^= cond & (px < x_int)
    return inside


def exclusion_signed_distance(zone: dict, x: np.ndarray | float, y: np.ndarray | float) -> np.ndarray:
    """禁止領域境界までの符号付き距離（内部<=0、外部>0）を返す。"""
    z = _normalize_exclusion(zone)
    px = np.asarray(x, dtype=float)
    py = np.asarray(y, dtype=float)
    px, py = np.broadcast_arrays(px, py)
    kind = z["kind"]
    if kind == "circle":
        cx, cy = z["center"]
        return np.hypot(px - cx, py - cy) - z["radius"]
    if kind == "corridor":
        pts = np.asarray(z["points"], dtype=float)
        dmin = np.full(px.shape, np.inf, dtype=float)
        for i in range(len(pts) - 1):
            dmin = np.minimum(dmin, _point_to_segment_dist(px, py, pts[i], pts[i + 1]))
        return dmin - z["half_width"]
    poly = np.asarray(z["points"], dtype=float)
    dmin = np.full(px.shape, np.inf, dtype=float)
    for i in range(len(poly)):
        dmin = np.minimum(dmin, _point_to_segment_dist(px, py, poly[i], poly[(i + 1) % len(poly)]))
    inside = _points_in_polygon(px, py, poly)
    return np.where(inside, -dmin, dmin)


def exclusion_hit(zones: Sequence[dict], x: float, y: float, margin: float = 0.0) -> str | None:
    """(x, y) がいずれかの禁止領域（margin込み）に侵入していれば領域IDを返す。"""
    for z in zones:
        if float(exclusion_signed_distance(z, x, y)) < margin - 1e-9:
            return z.get("id") or z["kind"]
    return None


def _exclusion_mask(zones: Sequence[dict], x: np.ndarray, y: np.ndarray, margin: float) -> np.ndarray:
    mask = np.zeros(np.broadcast(x, y).shape, dtype=bool)
    for z in zones:
        mask |= exclusion_signed_distance(z, x, y) < margin - 1e-9
    return mask


# ------------------------------------------------------------------ データ型

@dataclass
class RoadSpec:
    start: tuple[float, float] | list[float]
    end: tuple[float, float] | list[float]
    waypoints: list[tuple[float, float] | list[float]] = field(default_factory=list)
    width: float = 1.7
    max_grade: float = 0.25
    exclusions: list[dict] = field(default_factory=list)
    kind: str = "stone"
    chunk_size: float = 16.0
    clearance: float = 0.0


@dataclass
class BridgeSpan:
    start_s: float
    end_s: float
    start_xy: tuple[float, float]
    end_xy: tuple[float, float]
    deck_z: float
    crest_z: float
    river_level: float
    bed_z: float
    water_clearance: float
    bed_clearance: float
    approach_grade_start: float
    approach_grade_end: float
    angle_deg: float
    abutments: list[dict]


@dataclass
class RevetmentSegment:
    side: str
    points: np.ndarray
    height: float


@dataclass
class RoadPlan:
    spec: RoadSpec
    nodes: list[list[float]]
    path: np.ndarray
    arc: np.ndarray
    z: np.ndarray
    grades: np.ndarray
    max_grade_actual: float
    length: float
    bridges: list[BridgeSpan]
    revetments: list[RevetmentSegment]
    chunks: list[tuple[int, int]]
    chunk_crossings: list[dict]
    bounds: tuple[float, float, float, float]
    river_level_under: np.ndarray | None = None

    def to_world_item(self) -> dict:
        """既存 world.items の type='path' 形式へ変換する。"""
        nodes = validate_route_points(self.nodes, "road_planner.to_world_item")
        return {
            "type": "path",
            "points": [[round(float(p[0]), 4), round(float(p[1]), 4)] for p in nodes],
            "width": float(self.spec.width),
            "kind": self.spec.kind,
        }

    def to_dict(self) -> dict:
        return {
            "kind": self.spec.kind,
            "width": float(self.spec.width),
            "max_grade_limit": float(self.spec.max_grade),
            "max_grade_actual": round(float(self.max_grade_actual), 5),
            "length": round(float(self.length), 4),
            "nodes": [[round(float(p[0]), 4), round(float(p[1]), 4)] for p in self.nodes],
            "chunks": [list(c) for c in self.chunks],
            "chunk_crossings": self.chunk_crossings,
            "bridges": [
                {
                    "start_s": round(b.start_s, 4),
                    "end_s": round(b.end_s, 4),
                    "start_xy": [round(b.start_xy[0], 4), round(b.start_xy[1], 4)],
                    "end_xy": [round(b.end_xy[0], 4), round(b.end_xy[1], 4)],
                    "deck_z": round(b.deck_z, 4),
                    "crest_z": round(b.crest_z, 4),
                    "river_level": round(b.river_level, 4),
                    "bed_z": round(b.bed_z, 4),
                    "water_clearance": round(b.water_clearance, 4),
                    "bed_clearance": round(b.bed_clearance, 4),
                    "approach_grade_start": round(b.approach_grade_start, 5),
                    "approach_grade_end": round(b.approach_grade_end, 5),
                    "angle_deg": round(b.angle_deg, 2),
                    "abutments": b.abutments,
                }
                for b in self.bridges
            ],
            "revetment_count": len(self.revetments),
            "bounds": [round(float(v), 3) for v in self.bounds],
        }

    def to_parts(
        self,
        height_fn: Callable,
        *,
        river: River | None = None,
        bounds: tuple[float, float, float, float] | None = None,
        grid_step: float = 0.75,
    ) -> list[Part]:
        """terrain / river / road / revetment / bridge の Part 一覧を生成する（portable.views 対応）。"""
        return build_parts(self, height_fn, river=river, bounds=bounds, grid_step=grid_step)


# ------------------------------------------------------------------ 経路探索・平滑化

def _eval_height(height_fn: Callable, x: np.ndarray, y: np.ndarray) -> np.ndarray:
    h = np.asarray(height_fn(x, y), dtype=float)
    if h.shape != x.shape:
        h = np.broadcast_to(h, x.shape).copy()
    return h


def _astar_segment(
    src_xy: tuple[float, float],
    dst_xy: tuple[float, float],
    xs: np.ndarray,
    ys: np.ndarray,
    hz: np.ndarray,
    blocked: np.ndarray,
    zones: Sequence[dict],
    margin: float,
    max_grade: float,
    river: River | None,
    river_wet: np.ndarray | None,
    river_tangent: np.ndarray | None,
    cell: float,
) -> list[tuple[float, float]]:
    nx, ny = len(xs), len(ys)
    x0, y0 = float(xs[0]), float(ys[0])

    def to_idx(pt: tuple[float, float]) -> tuple[int, int]:
        ix = int(round((pt[0] - x0) / cell))
        iy = int(round((pt[1] - y0) / cell))
        return max(0, min(nx - 1, ix)), max(0, min(ny - 1, iy))

    si, sj = to_idx(src_xy)
    gi, gj = to_idx(dst_xy)
    if blocked[sj, si]:
        hit = exclusion_hit(zones, src_xy[0], src_xy[1], margin)
        raise RoadPlanError(f"始点/通過点が禁止領域 '{hit}' の近傍または内部にあります", src_xy)
    if blocked[gj, gi]:
        hit = exclusion_hit(zones, dst_xy[0], dst_xy[1], margin)
        raise RoadPlanError(f"終点/通過点が禁止領域 '{hit}' の近傍または内部にあります", dst_xy)
    if (si, sj) == (gi, gj):
        return [src_xy, dst_xy]

    # 8近傍
    diag = cell * math.sqrt(2.0)
    nbrs = [
        (-1, 0, cell), (1, 0, cell), (0, -1, cell), (0, 1, cell),
        (-1, -1, diag), (1, -1, diag),
        (-1, 1, diag), (1, 1, diag),
    ]
    start_node = sj * nx + si
    goal_node = gj * nx + gi

    g_score = np.full(nx * ny, np.inf, dtype=float)
    came = np.full(nx * ny, -1, dtype=np.int64)
    closed = np.zeros(nx * ny, dtype=bool)
    g_score[start_node] = 0.0

    best_node = start_node
    best_h = math.hypot((gi - si) * cell, (gj - sj) * cell)
    grade_rejects = 0
    excl_rejects = 0
    steepest_pt: list[float] | None = None
    steepest_grade = 0.0

    heap: list[tuple[float, int]] = [(best_h, start_node)]
    while heap:
        _, cur = heapq.heappop(heap)
        if closed[cur]:
            continue
        if cur == goal_node:
            break
        closed[cur] = True
        ci = cur % nx
        cj = cur // nx
        h_rem = math.hypot((gi - ci) * cell, (gj - cj) * cell)
        if h_rem < best_h:
            best_h = h_rem
            best_node = cur

        cu_z = float(hz[cj, ci])
        cu_wet = bool(river_wet[cj, ci]) if river_wet is not None else False
        cu_x, cu_y = float(xs[ci]), float(ys[cj])
        cu_g = float(g_score[cur])

        for di, dj, ds in nbrs:
            ni, nj = ci + di, cj + dj
            if not (0 <= ni < nx and 0 <= nj < ny):
                continue
            nxt = nj * nx + ni
            if closed[nxt]:
                continue
            if blocked[nj, ni]:
                excl_rejects += 1
                continue
            nx_x, nx_y = float(xs[ni]), float(ys[nj])
            # 対角・細い壁のすり抜け防止: 中点も禁止領域検査
            if zones and exclusion_hit(zones, 0.5 * (cu_x + nx_x), 0.5 * (cu_y + nx_y), margin) is not None:
                excl_rejects += 1
                continue

            nv_wet = bool(river_wet[nj, ni]) if river_wet is not None else False
            nv_z = float(hz[nj, ni])

            if cu_wet or nv_wet:
                # 橋梁区間は河床の起伏を登らず床板で横断。垂直寄りの横断を優遇。
                step_cost = ds * 1.15
                if river_tangent is not None:
                    dvec_x, dvec_y = di / math.hypot(di, dj), dj / math.hypot(di, dj)
                    tx, ty = float(river_tangent[nj, ni, 0]), float(river_tangent[nj, ni, 1])
                    align = abs(dvec_x * tx + dvec_y * ty)
                    step_cost += ds * 2.2 * (align ** 2)
                if cu_wet and nv_wet:
                    step_cost += ds * 0.65
            else:
                grade = abs(nv_z - cu_z) / ds
                if grade > max_grade:
                    grade_rejects += 1
                    if grade > steepest_grade:
                        steepest_grade = grade
                        steepest_pt = [0.5 * (cu_x + nx_x), 0.5 * (cu_y + nx_y)]
                    continue
                ratio = grade / max_grade
                step_cost = ds * (1.0 + 3.5 * ratio * ratio)

            cand = cu_g + step_cost
            if cand < g_score[nxt]:
                g_score[nxt] = cand
                came[nxt] = cur
                heur = math.hypot((gi - ni) * cell, (gj - nj) * cell)
                heapq.heappush(heap, (cand + heur, nxt))

    if came[goal_node] == -1:
        bx, by = float(xs[best_node % nx]), float(ys[best_node // nx])
        if grade_rejects > 0 and excl_rejects == 0:
            raise RoadPlanError(
                f"最大勾配 {max_grade:.1%} を超える急坂のため経路が見つかりません"
                f"（最急勾配 {steepest_grade:.1%}）",
                steepest_pt or [bx, by],
            )
        if excl_rejects > 0 and grade_rejects == 0:
            raise RoadPlanError(
                "禁止領域・障害物により経路が完全に封鎖されています",
                [bx, by],
            )
        raise RoadPlanError(
            f"勾配制限（{max_grade:.1%}）または障害物により経路が見つかりません",
            steepest_pt or [bx, by],
        )

    pts: list[tuple[float, float]] = []
    cur = goal_node
    while cur != -1:
        pts.append((float(xs[cur % nx]), float(ys[cur // nx])))
        cur = int(came[cur])
    pts.reverse()
    pts[0] = (float(src_xy[0]), float(src_xy[1]))
    pts[-1] = (float(dst_xy[0]), float(dst_xy[1]))
    return pts


def _dp_simplify(pts: np.ndarray, tol: float) -> np.ndarray:
    """Douglas-Peucker 折れ線簡略化。"""
    n = len(pts)
    if n <= 2:
        return pts.copy()
    keep = np.zeros(n, dtype=bool)
    keep[0] = keep[-1] = True
    stack = [(0, n - 1)]
    while stack:
        a, b = stack.pop()
        if b - a <= 1:
            continue
        pa, pb = pts[a], pts[b]
        ab = pb - pa
        denom = float(ab @ ab)
        sub = pts[a + 1 : b]
        if denom < 1e-12:
            dists = np.linalg.norm(sub - pa, axis=1)
        else:
            t = np.clip(((sub - pa) @ ab) / denom, 0.0, 1.0)
            proj = pa + t[:, None] * ab
            dists = np.linalg.norm(sub - proj, axis=1)
        idx = int(np.argmax(dists))
        if float(dists[idx]) > tol:
            mid = a + 1 + idx
            keep[mid] = True
            stack.append((a, mid))
            stack.append((mid, b))
    return pts[keep]


def _enforce_node_rules(nodes: np.ndarray, min_spacing: float = 0.6, max_nodes: int = 64) -> np.ndarray:
    """routes.points 規約（0.5m以上間隔・2〜64点）を満たすように間引き/整形する。"""
    if len(nodes) <= 2:
        return nodes.copy()
    out = [nodes[0]]
    for p in nodes[1:-1]:
        if float(np.linalg.norm(p - out[-1])) >= min_spacing:
            out.append(p)
    if float(np.linalg.norm(nodes[-1] - out[-1])) < min_spacing and len(out) > 1:
        out[-1] = nodes[-1]
    else:
        out.append(nodes[-1])
    arr = np.asarray(out, dtype=float)
    if len(arr) > max_nodes:
        idx = np.linspace(0, len(arr) - 1, max_nodes).round().astype(int)
        idx = np.unique(idx)
        arr = arr[idx]
    return arr


def _check_path_exclusions(
    path: np.ndarray, width: float, clearance: float, zones: Sequence[dict]
) -> tuple[list[float], str] | None:
    if not zones:
        return None
    half = width * 0.5 + clearance
    # 中心線だけでなく両肩も確認
    tang = unit(np.gradient(path, axis=0))
    normal = np.c_[tang[:, 1], -tang[:, 0]]
    for offset in (0.0, half, -half):
        q = path + normal * offset
        m = clearance if offset != 0.0 else half
        for z in zones:
            d = exclusion_signed_distance(z, q[:, 0], q[:, 1])
            bad = np.flatnonzero(d < m - 1e-6)
            if len(bad):
                i = int(bad[0])
                return [float(path[i, 0]), float(path[i, 1])], (z.get("id") or z["kind"])
    return None


def _smooth_and_verify(
    raw_poly: np.ndarray,
    spec: RoadSpec,
    zones: Sequence[dict],
) -> tuple[list[list[float]], np.ndarray]:
    """折れ線を自然スプライン化し、禁止領域侵入が無ければ採用。侵入時は節点を増やして再検証。"""
    last_err: str | None = None
    last_pt: list[float] | None = None
    for tol in (1.4, 0.9, 0.55, 0.35, 0.18, 0.05):
        simp = _dp_simplify(raw_poly, tol)
        nodes = _enforce_node_rules(simp, min_spacing=0.6, max_nodes=64)
        if len(nodes) < 2:
            continue
        node_list = [[float(p[0]), float(p[1])] for p in nodes]
        try:
            sampled = sample_route(node_list, 0.32, spec.width, "road_planner")
        except SpecError as e:
            last_err = str(e)
            continue
        hit = _check_path_exclusions(sampled, spec.width, spec.clearance, zones)
        if hit is None:
            return node_list, sampled
        last_pt, zid = hit
        last_err = f"平滑化後に禁止領域 '{zid}' へ侵入しました"

    # 最終フォールバック: A*経路をそのまま等間隔サンプリングして折れ線利用
    arc = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(raw_poly, axis=0), axis=1))]
    total = float(arc[-1])
    if total < 0.5:
        raise RoadPlanError("経路長が短すぎます（0.5 m以上必要）", raw_poly[0].tolist())
    n_pts = max(2, min(64, int(math.ceil(total / 0.8)) + 1))
    u = np.linspace(0.0, total, n_pts)
    nodes = np.column_stack([np.interp(u, arc, raw_poly[:, 0]), np.interp(u, arc, raw_poly[:, 1])])
    nodes = _enforce_node_rules(nodes, min_spacing=0.55, max_nodes=64)
    step = 0.32
    ns = max(4, int(math.ceil(total / step)) + 1)
    us = np.linspace(0.0, total, ns)
    sampled = np.column_stack([np.interp(us, arc, raw_poly[:, 0]), np.interp(us, arc, raw_poly[:, 1])])
    hit = _check_path_exclusions(sampled, spec.width, spec.clearance, zones)
    if hit is not None:
        pt, zid = hit
        raise RoadPlanError(f"経路が禁止領域 '{zid}' を回避できません", pt)
    if last_err and len(nodes) >= 2:
        # 折れ線自体が安全なら nodes/sampled をそのまま返す
        return [[float(p[0]), float(p[1])] for p in nodes], sampled
    raise RoadPlanError(last_err or "平滑化経路を生成できませんでした", last_pt)


# ------------------------------------------------------------------ 橋梁・護岸生成

def _plan_bridges_and_profile(
    path: np.ndarray,
    arc: np.ndarray,
    height_fn: Callable,
    spec: RoadSpec,
    river: River | None,
) -> tuple[np.ndarray, list[BridgeSpan], list[RevetmentSegment], np.ndarray | None]:
    x, y = path[:, 0], path[:, 1]
    raw_z = _eval_height(height_fn, x, y)
    sigma = max(2, int(round(8 * 0.25 / 0.45)))
    z = gaussian_filter1d(raw_z, sigma, mode="nearest")
    T = unit(np.gradient(path, axis=0))
    N = np.c_[T[:, 1], -T[:, 0]]

    if river is None:
        return z, [], [], None

    s_riv, side, wet = river.project(x, y)
    riv_level = river.level(s_riv)
    crest = river.cfg["height"] + 0.16 if river.sides else 0.53

    # bridges.py と整合: 岸沿いや同じ岸への折り返しには架橋しない
    edges = np.flatnonzero(np.diff(np.r_[False, wet <= 0.0, False]))
    spans_idx: list[tuple[int, int]] = []
    left_xy = path + N * spec.width * 0.5
    right_xy = path - N * spec.width * 0.5
    wet_l = river.project(left_xy[:, 0], left_xy[:, 1])[2]
    wet_r = river.project(right_xy[:, 0], right_xy[:, 1])[2]
    margin = np.minimum.reduce((wet, wet_l, wet_r))

    for i, j in edges.reshape(-1, 2):
        if i == 0 or j == len(x) or side[i - 1] * side[j] >= 0:
            continue
        a, b = int(i - 1), int(j)
        while a > 0 and margin[a] < 0.76:
            a -= 1
        while b < len(x) - 1 and margin[b] < 0.76:
            b += 1
        if spans_idx and arc[a] <= arc[spans_idx[-1][1]] + 0.4:
            a = spans_idx.pop()[0]
        spans_idx.append((a, b))

    bridges: list[BridgeSpan] = []
    revetments: list[RevetmentSegment] = []

    for a, b in spans_idx:
        start_s, end_s = float(arc[a]), float(arc[b])
        if end_s <= start_s + 1e-6:
            continue
        high = float(np.max(riv_level[a : b + 1])) + crest
        span_base = max(high, float(raw_z[a]), float(raw_z[b]))
        at = np.clip((arc - start_s) / (end_s - start_s), 0.0, 1.0)
        ramp = ss(0.0, 3.5, np.maximum(start_s - arc, arc - end_s))
        top = span_base + 0.12 * np.sin(np.pi * at)
        z = ramp * z + (1.0 - ramp) * top

    for a, b in spans_idx:
        start_s, end_s = float(arc[a]), float(arc[b])
        mid_i = (a + b) // 2
        bed_z = float(np.min(raw_z[a : b + 1]))
        lvl = float(np.max(riv_level[a : b + 1]))
        deck_z = float(np.min(z[a : b + 1]))
        crest_z = float(np.max(z[a : b + 1]))
        # 取り付け勾配（橋台直近2m）
        a0 = max(0, a - 6)
        b1 = min(len(arc) - 1, b + 6)
        g_start = float(abs(z[a] - z[a0]) / max(arc[a] - arc[a0], 1e-6)) if a > a0 else 0.0
        g_end = float(abs(z[b1] - z[b]) / max(arc[b1] - arc[b], 1e-6)) if b1 > b else 0.0
        # 川の法線に対する交差角（0° = 直角横断）
        rt = np.interp(s_riv[mid_i], river.S, river.T[:, 0]), np.interp(s_riv[mid_i], river.S, river.T[:, 1])
        rt_u = unit(np.array([rt[0], rt[1]]))
        rn_u = np.array([-rt_u[1], rt_u[0]])
        dot = float(np.clip(abs(T[mid_i] @ rn_u), 0.0, 1.0))
        angle_deg = float(math.degrees(math.acos(dot)))
        abutments = [
            {"side": "start", "x": round(float(path[a, 0]), 4), "y": round(float(path[a, 1]), 4), "z": round(float(z[a]), 4)},
            {"side": "end", "x": round(float(path[b, 0]), 4), "y": round(float(path[b, 1]), 4), "z": round(float(z[b]), 4)},
        ]
        bridges.append(
            BridgeSpan(
                start_s=start_s,
                end_s=end_s,
                start_xy=(float(path[a, 0]), float(path[a, 1])),
                end_xy=(float(path[b, 0]), float(path[b, 1])),
                deck_z=deck_z,
                crest_z=crest_z,
                river_level=lvl,
                bed_z=bed_z,
                water_clearance=deck_z - lvl,
                bed_clearance=deck_z - bed_z,
                approach_grade_start=g_start,
                approach_grade_end=g_end,
                angle_deg=angle_deg,
                abutments=abutments,
            )
        )
        # 護岸接続（両岸の橋台前後を河岸沿いに補強）
        wing_half = max(2.2, spec.width * 1.4)
        for idx, sign_label in ((a, "left"), (b, "right")):
            s0 = float(s_riv[idx])
            ss_vals = np.linspace(max(0.0, s0 - wing_half), min(river.L, s0 + wing_half), 11)
            bank_sign = 1.0 if side[idx] >= 0 else -1.0
            off = bank_sign * (river.radius + 0.18)
            xy = river.at(ss_vals, off)
            rz = river.level(ss_vals) + max(0.38, river.cfg["height"])
            revetments.append(
                RevetmentSegment(
                    side=sign_label,
                    points=np.column_stack([xy[:, 0], xy[:, 1], rz]),
                    height=float(max(0.38, river.cfg["height"])),
                )
            )

    return z, bridges, revetments, riv_level


# ------------------------------------------------------------------ 公開API

def plan_road(
    spec: RoadSpec,
    height_fn: Callable,
    *,
    river: River | None = None,
    bounds: tuple[float, float, float, float] | None = None,
    cell: float = 1.0,
) -> RoadPlan:
    """始終点・必須通過点・幅・最大勾配・禁止領域・川から道路/護岸/橋梁計画を組み立てる。"""
    if spec.width <= 0 or not math.isfinite(spec.width):
        raise RoadPlanError(f"道幅 width は正の有限値で指定してください: {spec.width}")
    if spec.max_grade <= 0 or not math.isfinite(spec.max_grade):
        raise RoadPlanError(f"最大勾配 max_grade は正の有限値で指定してください: {spec.max_grade}")
    if spec.kind not in ROAD_KINDS:
        raise RoadPlanError(f"未対応の道路種別です: {spec.kind!r}（対応: {', '.join(ROAD_KINDS)}）")
    if cell <= 0 or not math.isfinite(cell):
        raise RoadPlanError(f"探索格子 cell は正の有限値で指定してください: {cell}")
    chunk_of(0.0, 0.0, spec.chunk_size)

    zones = [_normalize_exclusion(z) for z in spec.exclusions]
    margin = spec.width * 0.5 + max(0.0, spec.clearance)

    chain: list[tuple[float, float]] = [(float(spec.start[0]), float(spec.start[1]))]
    for wp in spec.waypoints:
        chain.append((float(wp[0]), float(wp[1])))
    chain.append((float(spec.end[0]), float(spec.end[1])))

    # 始終点・通過点の禁止領域検査
    for idx, pt in enumerate(chain):
        hit = exclusion_hit(zones, pt[0], pt[1], margin)
        if hit is not None:
            label = "始点" if idx == 0 else ("終点" if idx == len(chain) - 1 else f"通過点#{idx}")
            raise RoadPlanError(f"{label}が禁止領域 '{hit}' の内部または安全幅内にあります", pt)

    # 探索領域
    arr_chain = np.asarray(chain, dtype=float)
    if bounds is None:
        lo = arr_chain.min(axis=0)
        hi = arr_chain.max(axis=0)
        span = float(np.max(hi - lo))
        pad = max(12.0, min(32.0, span * 0.45))
        bounds = (float(lo[0] - pad), float(lo[1] - pad), float(hi[0] + pad), float(hi[1] + pad))
    xmin, ymin, xmax, ymax = (float(v) for v in bounds)
    if xmax <= xmin or ymax <= ymin:
        raise RoadPlanError(f"bounds が不正です: {bounds}")
    for idx, pt in enumerate(chain):
        if not (xmin <= pt[0] <= xmax and ymin <= pt[1] <= ymax):
            label = "始点" if idx == 0 else ("終点" if idx == len(chain) - 1 else f"通過点#{idx}")
            raise RoadPlanError(f"{label}が探索範囲 bounds の外にあります", pt)

    nx = max(2, int(math.floor((xmax - xmin) / cell)) + 1)
    ny = max(2, int(math.floor((ymax - ymin) / cell)) + 1)
    xs = xmin + np.arange(nx, dtype=float) * cell
    ys = ymin + np.arange(ny, dtype=float) * cell
    gx, gy = np.meshgrid(xs, ys)
    hz = _eval_height(height_fn, gx, gy)
    blocked = _exclusion_mask(zones, gx, gy, margin)

    river_wet = None
    river_tangent = None
    if river is not None:
        s_riv, _, b_riv = river.project(gx, gy)
        # 護岸壁（b=0.01〜0.46）および橋台アンカー帯（bridges.py margin=0.76）は橋で跨ぐため壁面勾配を除外
        river_wet = b_riv <= 0.85
        tx = np.interp(s_riv, river.S, river.T[:, 0])
        ty = np.interp(s_riv, river.S, river.T[:, 1])
        river_tangent = np.stack([tx, ty], axis=-1)

    # 必須通過点を順に A* 接続
    merged_pts: list[tuple[float, float]] = []
    for i in range(len(chain) - 1):
        seg = _astar_segment(
            chain[i], chain[i + 1],
            xs, ys, hz, blocked, zones, margin,
            spec.max_grade, river, river_wet, river_tangent, cell,
        )
        if merged_pts:
            merged_pts.extend(seg[1:])
        else:
            merged_pts.extend(seg)

    raw_poly = np.asarray(merged_pts, dtype=float)
    nodes, path = _smooth_and_verify(raw_poly, spec, zones)
    arc = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(path, axis=0), axis=1))]
    length = float(arc[-1])
    if length > 400.0:
        raise RoadPlanError(f"全長が 400 m 上限を超えています（{length:.1f} m）", nodes[-1])

    z, bridges, revetments, riv_level = _plan_bridges_and_profile(path, arc, height_fn, spec, river)

    # 勾配集計（橋梁本体スパン外の陸上勾配で最大勾配超過を検査）
    ds = np.maximum(np.diff(arc), 1e-6)
    grades = np.abs(np.diff(z)) / ds
    in_bridge = np.zeros(len(grades), dtype=bool)
    mid_s = 0.5 * (arc[:-1] + arc[1:])
    for br in bridges:
        in_bridge |= (mid_s >= br.start_s) & (mid_s <= br.end_s)
    dry_grades = grades[~in_bridge]
    max_grade_actual = float(np.max(dry_grades)) if len(dry_grades) else float(np.max(grades) if len(grades) else 0.0)

    # 平滑化後に陸上勾配が上限を大きく超えた場合は拒否（格子刻み丸めの微差 0.04 は許容）
    if len(dry_grades):
        worst_idx = int(np.argmax(np.where(~in_bridge, grades, -1.0)))
        if float(grades[worst_idx]) > spec.max_grade * 1.15 + 0.02:
            raise RoadPlanError(
                f"平滑化後の陸上勾配 {grades[worst_idx]:.1%} が最大勾配 {spec.max_grade:.1%} を超えています",
                path[worst_idx].tolist(),
            )

    # 区画境界（chunk_of）連続性
    chunks: list[tuple[int, int]] = []
    chunk_crossings: list[dict] = []
    prev_c = chunk_of(path[0, 0], path[0, 1], spec.chunk_size)
    chunks.append(prev_c)
    for i in range(1, len(path)):
        cur_c = chunk_of(path[i, 0], path[i, 1], spec.chunk_size)
        if cur_c != prev_c:
            if cur_c not in chunks:
                chunks.append(cur_c)
            chunk_crossings.append({
                "from": list(prev_c),
                "to": list(cur_c),
                "s": round(float(arc[i]), 4),
                "xy": [round(float(path[i, 0]), 4), round(float(path[i, 1]), 4)],
                "z": round(float(z[i]), 4),
                "step_z": round(float(abs(z[i] - z[i - 1])), 5),
                "step_xy": round(float(np.linalg.norm(path[i] - path[i - 1])), 5),
            })
            prev_c = cur_c

    return RoadPlan(
        spec=spec,
        nodes=nodes,
        path=path,
        arc=arc,
        z=z,
        grades=grades,
        max_grade_actual=max_grade_actual,
        length=length,
        bridges=bridges,
        revetments=revetments,
        chunks=chunks,
        chunk_crossings=chunk_crossings,
        bounds=bounds,
        river_level_under=riv_level,
    )


# ------------------------------------------------------------------ 確認図用 Part 構築

def _make_part(name: str, V: np.ndarray, T: np.ndarray, mats: list[Material], mat_idx: np.ndarray) -> Part:
    p = Part(name, V, T, mats, mat_idx)
    p.N = unit(calc_normals(V, T))
    return p


def _ribbon_part(
    name: str,
    xy: np.ndarray,
    z: np.ndarray,
    width: float,
    mat: Material,
    z_offset: float = 0.03,
) -> Part:
    tang = unit(np.gradient(xy, axis=0))
    norm = np.c_[tang[:, 1], -tang[:, 0]]
    half = width * 0.5
    left = np.column_stack([xy[:, 0] + norm[:, 0] * half, xy[:, 1] + norm[:, 1] * half, z + z_offset])
    right = np.column_stack([xy[:, 0] - norm[:, 0] * half, xy[:, 1] - norm[:, 1] * half, z + z_offset])
    n = len(xy)
    V = np.vstack([left, right])
    T = []
    for i in range(n - 1):
        T.append([i, i + 1, n + i + 1])
        T.append([i, n + i + 1, n + i])
    T_arr = np.asarray(T, dtype=np.int64)
    return _make_part(name, V, T_arr, [mat], np.zeros(len(T_arr), dtype=np.int64))


def _append_box(verts: list, faces: list, mats: list, size, at, m_idx: int, rot_mat=None) -> None:
    v, f = box(size, at, rot_mat)
    off = sum(len(x) for x in verts)
    verts.append(v)
    for q in f:
        faces.append([q[0] + off, q[1] + off, q[2] + off])
        mats.append(m_idx)
        faces.append([q[0] + off, q[2] + off, q[3] + off])
        mats.append(m_idx)


def build_parts(
    plan: RoadPlan,
    height_fn: Callable,
    *,
    river: River | None = None,
    bounds: tuple[float, float, float, float] | None = None,
    grid_step: float = 0.75,
) -> list[Part]:
    """確認図（portable.views）用の terrain / river / road / revetment / bridge Part 群を返す。"""
    parts: list[Part] = []
    if bounds is None:
        lo = plan.path.min(axis=0) - 6.0
        hi = plan.path.max(axis=0) + 6.0
        bounds = (float(lo[0]), float(lo[1]), float(hi[0]), float(hi[1]))
    xmin, ymin, xmax, ymax = bounds
    nx = max(8, min(56, int(math.ceil((xmax - xmin) / grid_step)) + 1))
    ny = max(8, min(56, int(math.ceil((ymax - ymin) / grid_step)) + 1))
    xs = np.linspace(xmin, xmax, nx)
    ys = np.linspace(ymin, ymax, ny)
    gx, gy = np.meshgrid(xs, ys)
    gz = _eval_height(height_fn, gx, gy)
    V = np.column_stack([gx.ravel(), gy.ravel(), gz.ravel()])
    T = []
    for j in range(ny - 1):
        for i in range(nx - 1):
            a = j * nx + i
            b = a + 1
            c = a + nx
            d = c + 1
            T.append([a, b, d])
            T.append([a, d, c])
    T_arr = np.asarray(T, dtype=np.int64)
    mat_ground = Material("ground", tuple(lin("#6e9157")), "world", double=True)
    parts.append(_make_part("terrain", V, T_arr, [mat_ground], np.zeros(len(T_arr), dtype=np.int64)))

    # 川面
    if river is not None:
        in_x = (river.P[:, 0] >= xmin - 1.0) & (river.P[:, 0] <= xmax + 1.0)
        in_y = (river.P[:, 1] >= ymin - 1.0) & (river.P[:, 1] <= ymax + 1.0)
        keep = in_x & in_y
        if keep.sum() >= 2:
            rxy = river.P[keep]
            rz = river.level(river.S[keep])
            mat_water = Material("water", tuple(lin("#4f8ec9")), "flat", double=True)
            parts.append(_ribbon_part("river", rxy, rz, river.cfg["width"], mat_water, z_offset=0.0))

    # 路面（bounds内のみ表示して近景トリミング時のはみ出しを防止）
    road_hex = {"stone": "#b5afa3", "dirt": "#9c7b56", "gravel": "#a39d92"}[plan.spec.kind]
    mat_road = Material(f"road_{plan.spec.kind}", tuple(lin(road_hex)), "world", double=True)
    in_r = (
        (plan.path[:, 0] >= xmin) & (plan.path[:, 0] <= xmax)
        & (plan.path[:, 1] >= ymin) & (plan.path[:, 1] <= ymax)
    )
    if in_r.sum() >= 2:
        idx = np.flatnonzero(in_r)
        i0, i1 = int(idx[0]), int(idx[-1]) + 1
        parts.append(_ribbon_part("road", plan.path[i0:i1], plan.z[i0:i1], plan.spec.width, mat_road, z_offset=0.04))
    else:
        parts.append(_ribbon_part("road", plan.path, plan.z, plan.spec.width, mat_road, z_offset=0.04))

    # 禁止領域（障害物マーカー）
    ex_v, ex_f, ex_m = [], [], []
    mat_obs = Material("exclusion", tuple(lin("#9e4f42")), "world")
    for z in plan.spec.exclusions:
        nz = _normalize_exclusion(z)
        if nz["kind"] == "circle":
            cx, cy = nz["center"]
            cz = float(_eval_height(height_fn, np.array([cx]), np.array([cy]))[0])
            r = nz["radius"]
            _append_box(ex_v, ex_f, ex_m, (r * 1.6, r * 1.6, 1.8), (cx, cy, cz + 0.9), 0)
        elif nz["kind"] == "polygon":
            pts = np.asarray(nz["points"], dtype=float)
            cx, cy = float(pts[:, 0].mean()), float(pts[:, 1].mean())
            cz = float(_eval_height(height_fn, np.array([cx]), np.array([cy]))[0])
            sx = max(0.6, float(np.ptp(pts[:, 0])))
            sy = max(0.6, float(np.ptp(pts[:, 1])))
            _append_box(ex_v, ex_f, ex_m, (sx, sy, 1.8), (cx, cy, cz + 0.9), 0)
    if ex_f:
        parts.append(_make_part("exclusions", np.vstack(ex_v), np.asarray(ex_f, np.int64), [mat_obs], np.asarray(ex_m, np.int64)))

    # 護岸
    rv_v, rv_f, rv_m = [], [], []
    mat_stone = Material("revetment_stone", tuple(lin("#756e60")), "world")
    for seg in plan.revetments:
        pts = seg.points
        for i in range(len(pts) - 1):
            a, b = pts[i], pts[i + 1]
            d = b[:2] - a[:2]
            L = float(np.linalg.norm(d))
            if L < 1e-4:
                continue
            tang = d / L
            rot = np.array([[tang[0], -tang[1], 0.0], [tang[1], tang[0], 0.0], [0.0, 0.0, 1.0]])
            mid = 0.5 * (a + b)
            _append_box(rv_v, rv_f, rv_m, (L + 0.05, 0.36, seg.height + 0.5), (mid[0], mid[1], mid[2] - 0.5 * (seg.height + 0.5) + 0.08), 0, rot)
    if rv_f:
        parts.append(_make_part("revetments", np.vstack(rv_v), np.asarray(rv_f, np.int64), [mat_stone], np.asarray(rv_m, np.int64)))

    # 橋（床板・桁・欄干・橋台）
    br_v, br_f, br_m = [], [], []
    mat_wood = Material("bridge_wood", tuple(lin("#8f623d")), "world")
    mat_rail = Material("bridge_rail", tuple(lin("#5d3b26")), "world")
    half = max(0.54, plan.spec.width * 0.5)
    for br in plan.bridges:
        n = max(4, int(math.ceil((br.end_s - br.start_s) / 0.55)))
        ts = np.linspace(br.start_s, br.end_s, n + 1)
        px = np.interp(ts, plan.arc, plan.path[:, 0])
        py = np.interp(ts, plan.arc, plan.path[:, 1])
        pz = np.interp(ts, plan.arc, plan.z)
        for i in range(n):
            dx, dy = px[i + 1] - px[i], py[i + 1] - py[i]
            seg_l = math.hypot(dx, dy)
            if seg_l < 1e-4:
                continue
            tx, ty = dx / seg_l, dy / seg_l
            rot = np.array([[tx, -ty, 0.0], [ty, tx, 0.0], [0.0, 0.0, 1.0]])
            cx, cy, cz = 0.5 * (px[i] + px[i + 1]), 0.5 * (py[i] + py[i + 1]), 0.5 * (pz[i] + pz[i + 1])
            _append_box(br_v, br_f, br_m, (seg_l + 0.04, 2.0 * half, 0.14), (cx, cy, cz - 0.04), 0, rot)
            for sgn in (-1.0, 1.0):
                rx = cx + (-ty) * sgn * (half - 0.08)
                ry = cy + tx * sgn * (half - 0.08)
                _append_box(br_v, br_f, br_m, (seg_l + 0.02, 0.10, 0.08), (rx, ry, cz + 0.88), 1, rot)
                _append_box(br_v, br_f, br_m, (seg_l + 0.02, 0.09, 0.07), (rx, ry, cz + 0.48), 1, rot)
                if i % 2 == 0 or i == n - 1:
                    _append_box(br_v, br_f, br_m, (0.12, 0.12, 0.98), (rx, ry, cz + 0.49), 1, rot)
        # 橋台
        for end_i in (0, -1):
            next_i = 1 if end_i == 0 else -2
            dx, dy = px[next_i] - px[end_i], py[next_i] - py[end_i]
            L = max(math.hypot(dx, dy), 1e-4)
            tx, ty = dx / L, dy / L
            rot = np.array([[tx, -ty, 0.0], [ty, tx, 0.0], [0.0, 0.0, 1.0]])
            _append_box(br_v, br_f, br_m, (0.38, 2.0 * half + 0.18, 0.85), (px[end_i], py[end_i], pz[end_i] - 0.45), 2, rot)
    if br_f:
        parts.append(_make_part("bridges", np.vstack(br_v), np.asarray(br_f, np.int64), [mat_wood, mat_rail, mat_stone], np.asarray(br_m, np.int64)))

    return parts


__all__ = [
    "BridgeSpan",
    "EXCLUSION_KINDS",
    "ROAD_KINDS",
    "RevetmentSegment",
    "RoadPlan",
    "RoadPlanError",
    "RoadSpec",
    "build_parts",
    "chunk_of",
    "exclusion_hit",
    "exclusion_signed_distance",
    "plan_road",
]
