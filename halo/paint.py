# Copyright (c) 2026 Lida
"""汎用テクスチャペイント＆ベイク基盤（ENG-28）。

UV 付き Part に対し、JSON 手順リスト `ops` から決定的に color / rough / metal / ao
テクスチャを生成・更新し、シーム外周ダイレーション（にじみ防止）を自動適用した上で
halo.core.geom.Material（texture / orm 含む）へ変換する。
"""
from __future__ import annotations

import math
from pathlib import Path
import numpy as np
from scipy.ndimage import distance_transform_edt, gaussian_filter

from .core.geom import Material, Part, Tree, lin, normals, unit

CHANNELS = ("color", "rough", "metal", "ao")
BLENDS = ("normal", "multiply", "overlay", "screen", "add")
OPS = ("fill", "brush_uv", "brush_3d", "stripe", "decal", "bake_ao", "bake_edge", "noise", "layer")
DECAL_SHAPES = ("circle", "rect", "diamond", "star", "ring", "cross", "image")


# ---------------------------------------------------------------------------
# 色変換・検証ヘルパ
# ---------------------------------------------------------------------------

def linear_to_srgb(x: np.ndarray) -> np.ndarray:
    x = np.clip(np.asarray(x, dtype=np.float32), 0.0, 1.0)
    return np.where(x <= 0.0031308, x * 12.92, 1.055 * np.power(np.maximum(x, 1e-12), 1.0 / 2.4) - 0.055)


def srgb_to_linear(x: np.ndarray) -> np.ndarray:
    x = np.clip(np.asarray(x, dtype=np.float32), 0.0, 1.0)
    return np.where(x <= 0.04045, x / 12.92, np.power((x + 0.055) / 1.055, 2.4))


def _parse_color(c, name: str = "color") -> np.ndarray:
    if isinstance(c, str):
        if len(c) == 7 and c.startswith("#"):
            try:
                return lin(c).astype(np.float32)
            except ValueError as e:
                raise ValueError(f"{name}: 不正なカラーコードです: {c!r}") from e
        raise ValueError(f"{name}: カラーコードは #RRGGBB 形式で指定してください: {c!r}")
    arr = np.asarray(c, dtype=np.float64)
    if arr.shape != (3,) or not np.isfinite(arr).all():
        raise ValueError(f"{name}: RGB 3要素の数値配列で指定してください: {c!r}")
    if (arr < 0.0).any() or (arr > 1.0).any():
        raise ValueError(f"{name}: RGB の値は 0〜1 の範囲で指定してください: {c!r}")
    return arr.astype(np.float32)


def _parse_scalar(v, name: str = "value", lo: float = 0.0, hi: float = 1.0) -> float:
    if isinstance(v, bool) or not isinstance(v, (int, float, np.number)):
        raise ValueError(f"{name}: 数値で指定してください: {v!r}")
    fv = float(v)
    if not math.isfinite(fv) or fv < lo or fv > hi:
        raise ValueError(f"{name}: {lo}〜{hi} の範囲で指定してください: {v!r}")
    return fv


def _parse_vec(v, dim: int, name: str) -> np.ndarray:
    arr = np.asarray(v, dtype=np.float64)
    if arr.shape != (dim,) or not np.isfinite(arr).all():
        raise ValueError(f"{name}: 長さ {dim} の有限数値配列で指定してください: {v!r}")
    return arr


def _check_keys(op: dict, allowed: set[str]) -> None:
    extra = set(op.keys()) - allowed
    if extra:
        raise ValueError(f"op={op.get('op')!r}: 未知のキーがあります: {sorted(extra)}")


def _blend_values(dst: np.ndarray, src: np.ndarray, alpha: np.ndarray, mode: str) -> np.ndarray:
    if mode == "normal":
        b = src
    elif mode == "multiply":
        b = dst * src
    elif mode == "screen":
        b = 1.0 - (1.0 - dst) * (1.0 - src)
    elif mode == "overlay":
        b = np.where(dst < 0.5, 2.0 * dst * src, 1.0 - 2.0 * (1.0 - dst) * (1.0 - src))
    elif mode == "add":
        b = np.clip(dst + src, 0.0, 1.0)
    else:
        raise ValueError(f"未対応のブレンドモード: {mode!r}（選択可能: {', '.join(BLENDS)}）")
    return np.clip(dst * (1.0 - alpha) + b * alpha, 0.0, 1.0).astype(np.float32)


def _dilate_with_cache(
    img: np.ndarray,
    valid_mask: np.ndarray,
    radius: int | None,
    edt_cache: tuple[np.ndarray, tuple[np.ndarray, np.ndarray]],
) -> np.ndarray:
    dist, indices = edt_cache
    out = img.copy()
    if radius is None:
        fill = ~valid_mask
    else:
        fill = (~valid_mask) & (dist <= float(radius))
    if img.ndim == 2:
        out[fill] = img[indices[0][fill], indices[1][fill]]
    else:
        out[fill] = img[indices[0][fill], indices[1][fill], :]
    return out


def dilate(img: np.ndarray, valid_mask: np.ndarray, radius: int | None = 16) -> np.ndarray:
    """UV アイランド外周へ有効画素の色を押し広げ、ミップマップ/バイリニアのシームにじみを防ぐ。"""
    if valid_mask.all() or not valid_mask.any():
        return img.copy()
    edt_cache = distance_transform_edt(~valid_mask, return_distances=True, return_indices=True)
    return _dilate_with_cache(img, valid_mask, radius, edt_cache)


# ---------------------------------------------------------------------------
# 決定論的 2D/3D バリューノイズ（fBM）
# ---------------------------------------------------------------------------

def _hash3(ix: np.ndarray, iy: np.ndarray, iz: np.ndarray, seed: int) -> np.ndarray:
    h = (ix.astype(np.uint64) * np.uint64(374761393)
         + iy.astype(np.uint64) * np.uint64(668265263)
         + iz.astype(np.uint64) * np.uint64(2147483647)
         + np.uint64(seed & 0xFFFFFFFF) * np.uint64(1442695041))
    h = (h ^ (h >> np.uint64(13))) * np.uint64(1274126177)
    h = h ^ (h >> np.uint64(16))
    return (h & np.uint64(0xFFFFFF)).astype(np.float32) / np.float32(0x1000000)


def _vnoise3(P: np.ndarray, seed: int) -> np.ndarray:
    i0 = np.floor(P).astype(np.int64)
    f = (P - i0).astype(np.float32)
    u = f * f * (3.0 - 2.0 * f)
    ix, iy, iz = i0[:, 0], i0[:, 1], i0[:, 2]
    ux, uy, uz = u[:, 0], u[:, 1], u[:, 2]
    c000 = _hash3(ix, iy, iz, seed)
    c100 = _hash3(ix + 1, iy, iz, seed)
    c010 = _hash3(ix, iy + 1, iz, seed)
    c110 = _hash3(ix + 1, iy + 1, iz, seed)
    c001 = _hash3(ix, iy, iz + 1, seed)
    c101 = _hash3(ix + 1, iy, iz + 1, seed)
    c011 = _hash3(ix, iy + 1, iz + 1, seed)
    c111 = _hash3(ix + 1, iy + 1, iz + 1, seed)
    x00 = c000 + (c100 - c000) * ux
    x10 = c010 + (c110 - c010) * ux
    x01 = c001 + (c101 - c001) * ux
    x11 = c011 + (c111 - c011) * ux
    y0 = x00 + (x10 - x00) * uy
    y1 = x01 + (x11 - x01) * uy
    return y0 + (y1 - y0) * uz


def _fbm3(P: np.ndarray, freq: float, octaves: int, gain: float, lacunarity: float, seed: int) -> np.ndarray:
    acc = np.zeros(len(P), dtype=np.float32)
    amp = 1.0
    norm = 0.0
    f = float(freq)
    for o in range(octaves):
        acc += amp * _vnoise3(P * f, seed + o * 97)
        norm += amp
        amp *= gain
        f *= lacunarity
    return acc / max(norm, 1e-6)


# ---------------------------------------------------------------------------
# UV → 3D 幾何ラスタ化（G-Buffer）
# ---------------------------------------------------------------------------

def _raster_gbuffer(part: Part, size: int):
    uv = np.asarray(part.uv, dtype=np.float64)
    V, T = part.V, part.T
    N_vert = normals(V, T, part.weld) if part.N is None else unit(part.N)
    fn_all = unit(np.cross(V[T[:, 1]] - V[T[:, 0]], V[T[:, 2]] - V[T[:, 0]]))

    pos_map = np.zeros((size, size, 3), dtype=np.float32)
    nrm_map = np.zeros((size, size, 3), dtype=np.float32)
    fn_map = np.zeros((size, size, 3), dtype=np.float32)
    tri_map = np.full((size, size), -1, dtype=np.int32)
    bary_map = np.zeros((size, size, 3), dtype=np.float32)
    valid = np.zeros((size, size), dtype=bool)

    pts = uv[T] * float(size - 1)
    a_all = pts[:, 0]
    b_all = pts[:, 1]
    c_all = pts[:, 2]
    b1c1 = b_all[:, 1] - c_all[:, 1]
    c0b0 = c_all[:, 0] - b_all[:, 0]
    c1a1 = c_all[:, 1] - a_all[:, 1]
    a0c0 = a_all[:, 0] - c_all[:, 0]
    denom_all = b1c1 * a0c0 + c0b0 * (a_all[:, 1] - c_all[:, 1])

    mn = pts.min(axis=1)
    mx = pts.max(axis=1)
    x0_all = np.maximum(0, np.floor(mn[:, 0]).astype(np.int64) - 1)
    x1_all = np.minimum(size - 1, np.ceil(mx[:, 0]).astype(np.int64) + 1)
    y0_all = np.maximum(0, np.floor(mn[:, 1]).astype(np.int64) - 1)
    y1_all = np.minimum(size - 1, np.ceil(mx[:, 1]).astype(np.int64) + 1)

    keep = np.flatnonzero((np.abs(denom_all) >= 1e-9) & (x1_all >= x0_all) & (y1_all >= y0_all))
    coords = np.arange(size, dtype=np.float64)

    for ti in keep.tolist():
        x0 = int(x0_all[ti])
        x1 = int(x1_all[ti])
        y0 = int(y0_all[ti])
        y1 = int(y1_all[ti])
        inv_d = 1.0 / float(denom_all[ti])
        cx = float(c_all[ti, 0])
        cy = float(c_all[ti, 1])
        dx = coords[x0 : x1 + 1] - cx
        dy = coords[y0 : y1 + 1] - cy
        # 1D ブロードキャスト演算で meshgrid 割当を削減
        w0 = (float(b1c1[ti]) * dx[None, :] + float(c0b0[ti]) * dy[:, None]) * inv_d
        w1 = (float(c1a1[ti]) * dx[None, :] + float(a0c0[ti]) * dy[:, None]) * inv_d
        w2 = 1.0 - w0 - w1
        # わずかなマージンで隣接三角間の極細隙間を防ぐ
        inside = (w0 >= -1e-3) & (w1 >= -1e-3) & (w2 >= -1e-3)
        if not inside.any():
            continue
        w0c = np.clip(w0[inside], 0.0, 1.0)
        w1c = np.clip(w1[inside], 0.0, 1.0)
        w2c = np.clip(w2[inside], 0.0, 1.0)
        ws = np.maximum(w0c + w1c + w2c, 1e-8)
        w0c, w1c, w2c = w0c / ws, w1c / ws, w2c / ws

        v0, v1, v2 = V[T[ti, 0]], V[T[ti, 1]], V[T[ti, 2]]
        n0, n1, n2 = N_vert[T[ti, 0]], N_vert[T[ti, 1]], N_vert[T[ti, 2]]

        p = w0c[:, None] * v0 + w1c[:, None] * v1 + w2c[:, None] * v2
        n = unit(w0c[:, None] * n0 + w1c[:, None] * n1 + w2c[:, None] * n2)

        sub_valid = valid[y0 : y1 + 1, x0 : x1 + 1]
        sub_pos = pos_map[y0 : y1 + 1, x0 : x1 + 1]
        sub_nrm = nrm_map[y0 : y1 + 1, x0 : x1 + 1]
        sub_fn = fn_map[y0 : y1 + 1, x0 : x1 + 1]
        sub_tri = tri_map[y0 : y1 + 1, x0 : x1 + 1]
        sub_bary = bary_map[y0 : y1 + 1, x0 : x1 + 1]

        sub_valid[inside] = True
        sub_pos[inside] = p.astype(np.float32)
        sub_nrm[inside] = n.astype(np.float32)
        sub_fn[inside] = fn_all[ti].astype(np.float32)
        sub_tri[inside] = ti
        sub_bary[inside] = np.stack([w0c, w1c, w2c], axis=-1).astype(np.float32)

    return pos_map, nrm_map, fn_map, tri_map, bary_map, valid


def _sharp_points(part: Part, mode: str, min_angle_deg: float, step: float) -> tuple[np.ndarray, np.ndarray]:
    """折れた辺の上に step (m) おきの点と、折れの強さ 0〜1 を並べる。"""
    found: list = []
    _vertex_edge_scores(part, mode, min_angle_deg, found)
    if not found:
        return np.zeros((0, 3)), np.zeros(0)
    a, b, val = found
    n = np.clip(np.ceil(np.linalg.norm(b - a, axis=1) / step).astype(int), 1, 4096) + 1
    i = np.repeat(np.arange(len(a)), n)
    t = (np.arange(len(i)) - np.repeat(np.cumsum(n) - n, n)) / (n[i] - 1)
    return a[i] + (b - a)[i] * t[:, None], val[i]


def _vertex_edge_scores(part: Part, mode: str, min_angle_deg: float, found: list | None = None) -> np.ndarray:
    """共有辺の二面角から凹凸（エッジ摩耗/溝）スコア (n_verts,) を算出。found を渡すと、折れた辺の両端と強さも入れる。"""
    V, T = part.V, part.T
    # UVシームで分割された頂点を空間座標基準で統合して幾何エッジを見る
    from .core.geom import weld as _weld
    g = part.weld if part.weld is not None else _weld(V, 1e-6)
    max_g = int(g.max()) + 1
    score = np.zeros(max_g, dtype=np.float64)
    if len(T) == 0:
        return score[g].astype(np.float32)

    fn = unit(np.cross(V[T[:, 1]] - V[T[:, 0]], V[T[:, 2]] - V[T[:, 0]]))
    ctr = V[T].mean(axis=1)

    gT = g[T]
    u_raw = gT[:, [0, 1, 2]].ravel()
    v_raw = gT[:, [1, 2, 0]].ravel()
    tri_raw = np.repeat(np.arange(len(T), dtype=np.int64), 3)
    valid_e = u_raw != v_raw
    if not valid_e.any():
        return score[g].astype(np.float32)

    u_e = u_raw[valid_e]
    v_e = v_raw[valid_e]
    tri_e = tri_raw[valid_e]
    e0 = np.minimum(u_e, v_e).astype(np.int64, copy=False)
    e1 = np.maximum(u_e, v_e).astype(np.int64, copy=False)

    # 辺キーで安定ソートし、同一辺の最初の2面を一括抽出
    if max_g < (1 << 31):
        keys = e0 * np.int64(max_g) + e1
    else:
        keys = np.empty(len(e0), dtype=[("e0", np.int64), ("e1", np.int64)])
        keys["e0"] = e0
        keys["e1"] = e1
    order = np.argsort(keys, kind="stable")
    keys_s = keys[order]
    tri_s = tri_e[order]
    e0_s = e0[order]
    e1_s = e1[order]

    is_start = np.empty(len(keys_s), dtype=bool)
    is_start[0] = True
    is_start[1:] = keys_s[1:] != keys_s[:-1]
    starts = np.flatnonzero(is_start)
    ends = np.empty_like(starts)
    ends[:-1] = starts[1:]
    ends[-1] = len(keys_s)
    multi = starts[(ends - starts) >= 2]
    if len(multi) == 0:
        return score[g].astype(np.float32)

    t0 = tri_s[multi]
    t1 = tri_s[multi + 1]
    eu = e0_s[multi]
    ev = e1_s[multi]

    d = np.clip((fn[t0] * fn[t1]).sum(axis=1), -1.0, 1.0)
    ang = np.arccos(d)
    min_rad = math.radians(min_angle_deg)
    keep = ang >= min_rad
    if mode in ("convex", "concave"):
        # t1 の重心が t0 の面の裏側なら凸エッジ
        cvx = ((ctr[t1] - ctr[t0]) * fn[t0]).sum(axis=1) < 0.0
        keep = keep & (cvx if mode == "convex" else ~cvx)

    if keep.any():
        denom = max(math.radians(90.0 - min_angle_deg), math.radians(15.0))
        val = np.minimum(1.0, (ang[keep] - min_rad) / denom)
        np.maximum.at(score, eu[keep], val)
        np.maximum.at(score, ev[keep], val)
        if found is not None:
            at = np.zeros((max_g, 3))
            at[g] = V
            found.extend((at[eu[keep]], at[ev[keep]], val))

    return score[g].astype(np.float32)


def _segment_distance_2d(px: np.ndarray, py: np.ndarray, pts: np.ndarray) -> np.ndarray:
    """2D 折れ線 pts (k, 2) への最短距離。"""
    if len(pts) == 1:
        return np.hypot(px - pts[0, 0], py - pts[0, 1])
    best = np.full_like(px, np.inf, dtype=np.float32)
    for i in range(len(pts) - 1):
        ax, ay = float(pts[i, 0]), float(pts[i, 1])
        bx, by = float(pts[i + 1, 0]), float(pts[i + 1, 1])
        vx, vy = bx - ax, by - ay
        l2 = vx * vx + vy * vy
        if l2 < 1e-14:
            d = np.hypot(px - ax, py - ay)
        else:
            t = np.clip(((px - ax) * vx + (py - ay) * vy) / l2, 0.0, 1.0)
            d = np.hypot(px - (ax + t * vx), py - (ay + t * vy))
        best = np.minimum(best, d)
    return best


def _segment_distance_3d(P: np.ndarray, pts: np.ndarray) -> np.ndarray:
    """3D 折れ線 pts (k, 3) への最短距離。"""
    if len(pts) == 1:
        return np.linalg.norm(P - pts[0], axis=1)
    best = np.full(len(P), np.inf, dtype=np.float32)
    for i in range(len(pts) - 1):
        a = pts[i]
        v = pts[i + 1] - a
        l2 = float(np.dot(v, v))
        if l2 < 1e-14:
            d = np.linalg.norm(P - a, axis=1)
        else:
            t = np.clip(((P - a) @ v) / l2, 0.0, 1.0)
            d = np.linalg.norm(P - (a + t[:, None] * v), axis=1)
        best = np.minimum(best, d)
    return best


def _soft_disk(dist: np.ndarray, radius: float, hardness: float) -> np.ndarray:
    inner = radius * float(np.clip(hardness, 0.0, 0.999))
    t = np.clip((dist - inner) / max(radius - inner, 1e-8), 0.0, 1.0)
    return (1.0 - t * t * (3.0 - 2.0 * t)).astype(np.float32)


def _shape_mask(dx: np.ndarray, dy: np.ndarray, shape: str, softness: float) -> np.ndarray:
    """正規化座標 [-0.5, 0.5]^2 上で図形マスク 0..1 を返す。"""
    sf = max(float(softness), 0.005)
    if shape == "circle":
        d = np.hypot(dx, dy) - 0.5
    elif shape == "ring":
        d = np.abs(np.hypot(dx, dy) - 0.37) - 0.11
    elif shape == "rect":
        d = np.maximum(np.abs(dx) - 0.5, np.abs(dy) - 0.5)
    elif shape == "diamond":
        d = (np.abs(dx) + np.abs(dy)) - 0.5
    elif shape == "cross":
        d1 = np.maximum(np.abs(dx) - 0.16, np.abs(dy) - 0.5)
        d2 = np.maximum(np.abs(dx) - 0.5, np.abs(dy) - 0.16)
        d = np.minimum(d1, d2)
    elif shape == "star":
        r = np.hypot(dx, dy)
        th = np.arctan2(dy, dx)
        # 5芒星風
        k = 0.36 + 0.16 * np.cos(5.0 * th - math.pi * 0.5)
        d = r - k
    else:
        raise ValueError(f"未対応の decal 形状: {shape!r}")
    t = np.clip((d + sf) / (2.0 * sf), 0.0, 1.0)
    return (1.0 - t * t * (3.0 - 2.0 * t)).astype(np.float32)


def _masked_blur(arr: np.ndarray, valid: np.ndarray, sigma: float) -> np.ndarray:
    if sigma <= 0.0:
        return arr.copy()
    w = valid.astype(np.float32)
    num = gaussian_filter(arr * w, sigma=sigma, mode="nearest")
    den = gaussian_filter(w, sigma=sigma, mode="nearest")
    out = np.where(den > 1e-5, num / np.maximum(den, 1e-5), arr)
    return out.astype(np.float32)


# ---------------------------------------------------------------------------
# 事前検証（不正操作を実行前に拒否）
# ---------------------------------------------------------------------------

def validate_ops(ops) -> None:
    if not isinstance(ops, (list, tuple)):
        raise ValueError("ops は辞書のリストで指定してください")
    for idx, op in enumerate(ops):
        if not isinstance(op, dict):
            raise ValueError(f"ops[{idx}]: 辞書で指定してください")
        kind = op.get("op")
        if kind not in OPS:
            raise ValueError(f"ops[{idx}]: 未対応の操作 {kind!r}（選択可能: {', '.join(OPS)}）")
        if "channel" in op and op["channel"] not in CHANNELS:
            raise ValueError(f"ops[{idx}]: 未対応のチャンネル {op['channel']!r}")
        if "blend" in op and op["blend"] not in BLENDS:
            raise ValueError(f"ops[{idx}]: 未対応のブレンドモード {op['blend']!r}")
        if "opacity" in op:
            _parse_scalar(op["opacity"], f"ops[{idx}].opacity", 0.0, 1.0)
        ch = op.get("channel", "color")
        if kind in ("fill", "brush_uv", "brush_3d", "stripe", "decal"):
            if "color" in op:
                _parse_color(op["color"], f"ops[{idx}].color")
            if "value" in op:
                _parse_scalar(op["value"], f"ops[{idx}].value", 0.0, 1.0)
            if "color" in op and ch != "color":
                # スカラーチャンネルでは明示 value を優先するか警告なしでエラーにする
                raise ValueError(f"ops[{idx}]: channel={ch!r} には color ではなく value を指定してください")
            if "value" in op and ch == "color":
                raise ValueError(f"ops[{idx}]: channel='color' には value ではなく color を指定してください")

        if kind == "fill":
            _check_keys(op, {"op", "channel", "color", "value", "color2", "value2", "from", "to", "space", "blend", "opacity", "mask"})
            sp = op.get("space", "uv")
            if sp not in ("uv", "3d"):
                raise ValueError(f"ops[{idx}].space: 'uv' または '3d' を指定してください")
            if "color2" in op:
                _parse_color(op["color2"], f"ops[{idx}].color2")
            if "value2" in op:
                _parse_scalar(op["value2"], f"ops[{idx}].value2", 0.0, 1.0)
            dim = 2 if sp == "uv" else 3
            if "from" in op:
                _parse_vec(op["from"], dim, f"ops[{idx}].from")
            if "to" in op:
                _parse_vec(op["to"], dim, f"ops[{idx}].to")

        elif kind == "brush_uv":
            _check_keys(op, {"op", "channel", "color", "value", "points", "radius", "hardness", "blend", "opacity", "mask"})
            if "points" not in op or len(op["points"]) == 0:
                raise ValueError(f"ops[{idx}].points: 1点以上の [u, v] を指定してください")
            for p in op["points"]:
                _parse_vec(p, 2, f"ops[{idx}].points[]")
            _parse_scalar(op.get("radius", 0.05), f"ops[{idx}].radius", 1e-6, 2.0)
            _parse_scalar(op.get("hardness", 0.5), f"ops[{idx}].hardness", 0.0, 1.0)

        elif kind == "brush_3d":
            _check_keys(op, {"op", "channel", "color", "value", "mode", "center", "points", "direction", "radius", "hardness", "normal_falloff", "blend", "opacity", "mask"})
            md = op.get("mode", "sphere")
            if md not in ("sphere", "project"):
                raise ValueError(f"ops[{idx}].mode: 'sphere' または 'project' を指定してください")
            if "center" not in op and "points" not in op:
                raise ValueError(f"ops[{idx}]: center または points を指定してください")
            if "center" in op:
                _parse_vec(op["center"], 3, f"ops[{idx}].center")
            if "points" in op:
                if len(op["points"]) == 0:
                    raise ValueError(f"ops[{idx}].points: 空にできません")
                for p in op["points"]:
                    _parse_vec(p, 3, f"ops[{idx}].points[]")
            if "direction" in op:
                d = _parse_vec(op["direction"], 3, f"ops[{idx}].direction")
                if np.linalg.norm(d) < 1e-9:
                    raise ValueError(f"ops[{idx}].direction: ゼロベクトルは不可です")
            _parse_scalar(op.get("radius", 0.1), f"ops[{idx}].radius", 1e-6, 100.0)
            _parse_scalar(op.get("hardness", 0.5), f"ops[{idx}].hardness", 0.0, 1.0)
            _parse_scalar(op.get("normal_falloff", 0.0), f"ops[{idx}].normal_falloff", 0.0, 1.0)

        elif kind == "stripe":
            _check_keys(op, {"op", "channel", "color", "value", "space", "axis", "direction", "period", "width", "offset", "softness", "blend", "opacity", "mask"})
            sp = op.get("space", "uv")
            if sp not in ("uv", "3d"):
                raise ValueError(f"ops[{idx}].space: 'uv' または '3d' を指定してください")
            if "axis" in op:
                allowed_ax = ("u", "v") if sp == "uv" else ("x", "y", "z")
                if op["axis"] not in allowed_ax:
                    raise ValueError(f"ops[{idx}].axis: {allowed_ax} のいずれかを指定してください")
            if "direction" in op:
                d = _parse_vec(op["direction"], 2 if sp == "uv" else 3, f"ops[{idx}].direction")
                if np.linalg.norm(d) < 1e-9:
                    raise ValueError(f"ops[{idx}].direction: ゼロベクトルは不可です")
            _parse_scalar(op.get("period", 0.2), f"ops[{idx}].period", 1e-5, 1000.0)
            _parse_scalar(op.get("width", 0.5), f"ops[{idx}].width", 1e-4, 1.0)
            _parse_scalar(op.get("offset", 0.0), f"ops[{idx}].offset", -1000.0, 1000.0)
            _parse_scalar(op.get("softness", 0.04), f"ops[{idx}].softness", 0.0, 0.5)

        elif kind == "decal":
            _check_keys(op, {"op", "channel", "color", "value", "shape", "image", "space", "center", "normal", "size", "angle", "softness", "blend", "opacity", "mask"})
            sh = op.get("shape", "circle")
            if sh not in DECAL_SHAPES:
                raise ValueError(f"ops[{idx}].shape: {DECAL_SHAPES} のいずれかを指定してください")
            sp = op.get("space", "uv")
            if sp not in ("uv", "3d"):
                raise ValueError(f"ops[{idx}].space: 'uv' または '3d' を指定してください")
            _parse_vec(op.get("center", [0.5, 0.5] if sp == "uv" else [0, 0, 0]), 2 if sp == "uv" else 3, f"ops[{idx}].center")
            if "normal" in op:
                n = _parse_vec(op["normal"], 3, f"ops[{idx}].normal")
                if np.linalg.norm(n) < 1e-9:
                    raise ValueError(f"ops[{idx}].normal: ゼロベクトルは不可です")
            sz = op.get("size", 0.2)
            if isinstance(sz, (int, float, np.number)):
                _parse_scalar(sz, f"ops[{idx}].size", 1e-5, 100.0)
            else:
                s2 = _parse_vec(sz, 2, f"ops[{idx}].size")
                if (s2 <= 0).any():
                    raise ValueError(f"ops[{idx}].size: 正の値を指定してください")
            _parse_scalar(op.get("angle", 0.0), f"ops[{idx}].angle", -3600.0, 3600.0)
            _parse_scalar(op.get("softness", 0.04), f"ops[{idx}].softness", 0.0, 0.5)
            if sh == "image" and "image" not in op:
                raise ValueError(f"ops[{idx}]: shape='image' には image（配列またはパス）が必要です")

        elif kind == "bake_ao":
            _check_keys(op, {"op", "samples", "radius", "strength", "bias", "seed", "apply_to", "blend", "opacity", "save_mask", "downscale"})
            smp = op.get("samples", 16)
            if isinstance(smp, bool) or not isinstance(smp, (int, np.integer)) or smp < 1 or smp > 256:
                raise ValueError(f"ops[{idx}].samples: 1〜256 の整数で指定してください")
            if "radius" in op:
                _parse_scalar(op["radius"], f"ops[{idx}].radius", 1e-5, 1000.0)
            _parse_scalar(op.get("strength", 1.0), f"ops[{idx}].strength", 0.0, 4.0)
            if "bias" in op:
                _parse_scalar(op["bias"], f"ops[{idx}].bias", 1e-7, 1.0)
            if "apply_to" in op and op["apply_to"] not in ("ao", "color", "both"):
                raise ValueError(f"ops[{idx}].apply_to: 'ao' | 'color' | 'both' を指定してください")
            ds = op.get("downscale", 1)
            if isinstance(ds, bool) or not isinstance(ds, (int, np.integer)) or ds not in (1, 2, 4):
                raise ValueError(f"ops[{idx}].downscale: 1, 2, 4 のいずれかを指定してください")

        elif kind == "bake_edge":
            _check_keys(op, {"op", "mode", "min_angle", "width", "reach", "strength", "save_mask", "channel", "color", "value", "blend", "opacity", "mask"})
            if "reach" in op:
                _parse_scalar(op["reach"], f"ops[{idx}].reach", 1e-5, 100.0)
            md = op.get("mode", "convex")
            if md not in ("convex", "concave", "both"):
                raise ValueError(f"ops[{idx}].mode: 'convex' | 'concave' | 'both' を指定してください")
            _parse_scalar(op.get("min_angle", 25.0), f"ops[{idx}].min_angle", 0.0, 180.0)
            _parse_scalar(op.get("width", 2.0), f"ops[{idx}].width", 0.0, 32.0)
            _parse_scalar(op.get("strength", 1.0), f"ops[{idx}].strength", 0.0, 4.0)
            if "color" in op:
                _parse_color(op["color"], f"ops[{idx}].color")
            if "value" in op:
                _parse_scalar(op["value"], f"ops[{idx}].value", 0.0, 1.0)

        elif kind == "noise":
            _check_keys(op, {"op", "space", "freq", "octaves", "gain", "lacunarity", "contrast", "bias", "seed", "save_mask", "channel", "color", "value", "blend", "opacity", "mask"})
            sp = op.get("space", "3d")
            if sp not in ("3d", "uv"):
                raise ValueError(f"ops[{idx}].space: '3d' または 'uv' を指定してください")
            _parse_scalar(op.get("freq", 8.0), f"ops[{idx}].freq", 1e-3, 1000.0)
            oc = op.get("octaves", 4)
            if isinstance(oc, bool) or not isinstance(oc, (int, np.integer)) or oc < 1 or oc > 8:
                raise ValueError(f"ops[{idx}].octaves: 1〜8 の整数で指定してください")
            _parse_scalar(op.get("gain", 0.5), f"ops[{idx}].gain", 0.01, 0.99)
            _parse_scalar(op.get("lacunarity", 2.0), f"ops[{idx}].lacunarity", 1.01, 8.0)
            _parse_scalar(op.get("contrast", 1.0), f"ops[{idx}].contrast", 0.01, 10.0)
            _parse_scalar(op.get("bias", 0.0), f"ops[{idx}].bias", -1.0, 1.0)
            if "color" in op:
                _parse_color(op["color"], f"ops[{idx}].color")
            if "value" in op:
                _parse_scalar(op["value"], f"ops[{idx}].value", 0.0, 1.0)

        elif kind == "layer":
            _check_keys(op, {"op", "channel", "blend", "opacity", "mask", "ops", "color", "value", "source"})
            has_src = sum(k in op for k in ("ops", "color", "value", "source"))
            if has_src == 0:
                raise ValueError(f"ops[{idx}]: layer には ops / color / value / source のいずれかが必要です")
            if "ops" in op:
                validate_ops(op["ops"])
            if "color" in op:
                _parse_color(op["color"], f"ops[{idx}].color")
            if "value" in op:
                _parse_scalar(op["value"], f"ops[{idx}].value", 0.0, 1.0)


# ---------------------------------------------------------------------------
# Canvas クラス
# ---------------------------------------------------------------------------

class Canvas:
    """UV 付き Part の上に color / rough / metal / ao テクスチャを合成・ベイクするキャンバス。"""

    def __init__(
        self,
        part: Part,
        size: int = 1024,
        bg=(0.8, 0.8, 0.8),
        seed: int = 0,
        *,
        rough: float = 0.7,
        metal: float = 0.0,
        ao: float = 1.0,
    ):
        if not isinstance(part, Part):
            raise ValueError("part には halo.core.geom.Part を指定してください")
        if part.uv is None or np.asarray(part.uv).shape != (len(part.V), 2):
            raise ValueError(f"{part.name}: UV 座標が未設定です。先に halo.uv.unwrap() を実行してください")
        if isinstance(size, bool) or not isinstance(size, (int, np.integer)) or size < 32 or size > 4096:
            raise ValueError(f"size は 32〜4096 の整数で指定してください: {size!r}")

        self.part = part
        self.size = int(size)
        self.seed = int(seed)
        bg_lin = _parse_color(bg, "bg")
        r0 = _parse_scalar(rough, "rough", 0.0, 1.0)
        m0 = _parse_scalar(metal, "metal", 0.0, 1.0)
        a0 = _parse_scalar(ao, "ao", 0.0, 1.0)

        self.color = np.broadcast_to(bg_lin, (self.size, self.size, 3)).astype(np.float32).copy()
        self.rough = np.full((self.size, self.size), r0, dtype=np.float32)
        self.metal = np.full((self.size, self.size), m0, dtype=np.float32)
        self.ao = np.full((self.size, self.size), a0, dtype=np.float32)
        self.masks: dict[str, np.ndarray] = {}

        # UV→3D G-Buffer 構築（シーム跨ぎ 3D ペイント・AO・曲率ベイクの基盤）
        (
            self.pos_map,
            self.nrm_map,
            self.fn_map,
            self.tri_map,
            self.bary_map,
            self.valid,
        ) = _raster_gbuffer(part, self.size)

        u = np.linspace(0.0, 1.0, self.size, dtype=np.float32)
        v = np.linspace(0.0, 1.0, self.size, dtype=np.float32)
        self._uu, self._vv = np.meshgrid(u, v)

        # バウンディングボックス対角長（既定半径などに利用）
        self.bbox_min = part.V.min(0)
        self.bbox_max = part.V.max(0)
        self.bbox_diag = float(max(np.linalg.norm(self.bbox_max - self.bbox_min), 1e-4))
        self._tree = None
        self._edt_cache = None

    def _get_edt_cache(self):
        if self._edt_cache is None:
            self._edt_cache = distance_transform_edt(~self.valid, return_distances=True, return_indices=True)
        return self._edt_cache

    def _dilate(self, img: np.ndarray, radius: int | None = 16) -> np.ndarray:
        if self.valid.all() or not self.valid.any():
            return img.copy()
        return _dilate_with_cache(img, self.valid, radius, self._get_edt_cache())

    def _get_tree(self) -> Tree:
        if self._tree is None:
            self._tree = Tree(self.part.V, self.part.T)
        return self._tree

    def _resolve_mask(self, mask_spec) -> np.ndarray:
        if mask_spec is None:
            return np.ones((self.size, self.size), dtype=np.float32)
        if isinstance(mask_spec, str):
            if mask_spec == "ao":
                return self.ao
            if mask_spec == "inv_ao":
                return 1.0 - self.ao
            if mask_spec in self.masks:
                return self.masks[mask_spec]
            raise ValueError(f"未定義のマスク名です: {mask_spec!r}")
        arr = np.asarray(mask_spec, dtype=np.float32)
        if arr.shape != (self.size, self.size):
            raise ValueError(f"mask の形状がキャンバス ({self.size}, {self.size}) と一致しません: {arr.shape}")
        return np.clip(arr, 0.0, 1.0)

    def _get_channel(self, ch: str) -> np.ndarray:
        return getattr(self, ch)

    def _paint_channel(self, ch: str, src, w: np.ndarray, blend: str, opacity: float, mask_spec=None, target_override=None, alpha_acc=None):
        """重み w (size, size) に対して指定チャンネルをブレンド更新する。"""
        m = self._resolve_mask(mask_spec)
        eff = np.clip(w.astype(np.float32) * float(opacity) * m, 0.0, 1.0)
        if target_override is not None:
            dst = target_override
        else:
            dst = self._get_channel(ch)

        if ch == "color":
            if isinstance(src, np.ndarray) and src.ndim == 3:
                s_arr = src
            else:
                s_arr = np.broadcast_to(np.asarray(src, dtype=np.float32), dst.shape)
            eff_b = eff[..., None]
        else:
            s_arr = src if (isinstance(src, np.ndarray) and src.ndim == 2) else np.float32(src)
            eff_b = eff

        if target_override is not None:
            # レイヤー合成用バッファに書く場合：α合成
            if alpha_acc is None:
                dst[:] = _blend_values(dst, s_arr, eff_b, blend)
            else:
                out_a = eff + alpha_acc * (1.0 - eff)
                a_prev = alpha_acc[..., None] if ch == "color" else alpha_acc
                a_out = np.maximum(out_a, 1e-8)
                a_out_b = a_out[..., None] if ch == "color" else a_out
                num = s_arr * eff_b + dst * a_prev * (1.0 - eff_b)
                dst[:] = np.where(a_out_b > 1e-7, np.clip(num / a_out_b, 0.0, 1.0), 0.0).astype(np.float32)
                alpha_acc[:] = out_a.astype(np.float32)
        else:
            dst[:] = _blend_values(dst, s_arr, eff_b, blend)

    # ------------------------------------------------------------------
    # 個別操作の実行
    # ------------------------------------------------------------------

    def apply(self, ops) -> "Canvas":
        """事前検証を通した上で JSON 手順リスト ops を順番に適用する。"""
        validate_ops(ops)
        for op in ops:
            self._apply_one(op)
        return self

    def _apply_one(self, op: dict, layer_buf=None, layer_alpha=None, layer_ch=None):
        kind = op["op"]
        ch = layer_ch if layer_ch is not None else op.get("channel", "color")
        blend = op.get("blend", "normal")
        opacity = float(op.get("opacity", 1.0))
        mask_spec = op.get("mask", None)

        if kind == "fill":
            if ch == "color":
                c1 = _parse_color(op.get("color", (0.8, 0.8, 0.8)))
                if "color2" in op:
                    c2 = _parse_color(op["color2"])
                    t = self._grad_t(op)
                    src = c1[None, None, :] * (1.0 - t[..., None]) + c2[None, None, :] * t[..., None]
                else:
                    src = c1
            else:
                v1 = float(op.get("value", 0.5))
                if "value2" in op:
                    v2 = float(op["value2"])
                    t = self._grad_t(op)
                    src = (v1 * (1.0 - t) + v2 * t).astype(np.float32)
                else:
                    src = v1
            w = self.valid.astype(np.float32)
            self._paint_channel(ch, src, w, blend, opacity, mask_spec, layer_buf, layer_alpha)

        elif kind == "brush_uv":
            pts = np.asarray(op["points"], dtype=np.float32)
            rad = float(op.get("radius", 0.05))
            hard = float(op.get("hardness", 0.5))
            d = _segment_distance_2d(self._uu, self._vv, pts)
            w = _soft_disk(d, rad, hard) * self.valid
            src = _parse_color(op.get("color", (1.0, 1.0, 1.0))) if ch == "color" else float(op.get("value", 0.5))
            self._paint_channel(ch, src, w, blend, opacity, mask_spec, layer_buf, layer_alpha)

        elif kind == "brush_3d":
            pts = np.asarray(op["points"], dtype=np.float32) if "points" in op else np.asarray([op["center"]], dtype=np.float32)
            rad = float(op.get("radius", 0.1))
            hard = float(op.get("hardness", 0.5))
            md = op.get("mode", "sphere")
            nf = float(op.get("normal_falloff", 0.0))

            w = np.zeros((self.size, self.size), dtype=np.float32)
            P = self.pos_map[self.valid]
            if len(P) > 0:
                if md == "sphere":
                    d = _segment_distance_3d(P, pts)
                    wv = _soft_disk(d, rad, hard)
                else:
                    # 投影ブラシ：方向ベクトルに直交する平面距離＋前面向きフォールオフ
                    dir_v = unit(_parse_vec(op.get("direction", [0.0, -1.0, 0.0]), 3, "direction")).astype(np.float32)
                    c0 = pts[0]
                    rel = P - c0
                    perp = rel - ((rel @ dir_v)[:, None] * dir_v[None, :])
                    d = np.linalg.norm(perp, axis=1)
                    wv = _soft_disk(d, rad, hard)
                    facing = -(self.nrm_map[self.valid] @ dir_v)
                    if nf > 0.0:
                        wv *= np.clip(facing / max(nf, 1e-4), 0.0, 1.0)
                    else:
                        wv *= (facing > 0.0).astype(np.float32)
                w[self.valid] = wv

            src = _parse_color(op.get("color", (1.0, 1.0, 1.0))) if ch == "color" else float(op.get("value", 0.5))
            self._paint_channel(ch, src, w, blend, opacity, mask_spec, layer_buf, layer_alpha)

        elif kind == "stripe":
            sp = op.get("space", "uv")
            period = float(op.get("period", 0.2))
            width = float(op.get("width", 0.5))
            offset = float(op.get("offset", 0.0))
            soft = float(op.get("softness", 0.04))
            if sp == "uv":
                if "direction" in op:
                    dv = unit(_parse_vec(op["direction"], 2, "direction")).astype(np.float32)
                    coord = self._uu * dv[0] + self._vv * dv[1]
                else:
                    ax = op.get("axis", "v")
                    coord = self._uu if ax == "u" else self._vv
            else:
                if "direction" in op:
                    dv = unit(_parse_vec(op["direction"], 3, "direction")).astype(np.float32)
                    coord = (self.pos_map @ dv).astype(np.float32)
                else:
                    ax = op.get("axis", "z")
                    ai = {"x": 0, "y": 1, "z": 2}[ax]
                    coord = self.pos_map[..., ai]
            phase = ((coord - offset) / period) % 1.0
            # [0, width] が 1、[width, 1] が 0
            inside = phase <= width
            sf = max(soft, 1e-4)
            if soft > 0:
                # 周期境界の両端を滑らかにする
                d_in = np.minimum(phase, width - phase)
                d_out = np.minimum(phase - width, 1.0 - phase)
                signed = np.where(inside, d_in, -d_out)
                t = np.clip((signed + sf) / (2.0 * sf), 0.0, 1.0)
                w = (t * t * (3.0 - 2.0 * t)).astype(np.float32) * self.valid
            else:
                w = inside.astype(np.float32) * self.valid
            src = _parse_color(op.get("color", (1.0, 1.0, 1.0))) if ch == "color" else float(op.get("value", 0.5))
            self._paint_channel(ch, src, w, blend, opacity, mask_spec, layer_buf, layer_alpha)

        elif kind == "decal":
            sp = op.get("space", "uv")
            sh = op.get("shape", "circle")
            sz = op.get("size", 0.2)
            sw, sh_h = (float(sz), float(sz)) if isinstance(sz, (int, float, np.number)) else (float(sz[0]), float(sz[1]))
            ang = math.radians(float(op.get("angle", 0.0)))
            soft = float(op.get("softness", 0.04))
            ca, sa = math.cos(ang), math.sin(ang)

            if sp == "uv":
                c0 = _parse_vec(op.get("center", [0.5, 0.5]), 2, "center")
                rx = self._uu - float(c0[0])
                ry = self._vv - float(c0[1])
                lx = (ca * rx + sa * ry) / sw
                ly = (-sa * rx + ca * ry) / sh_h
                front = np.ones_like(lx, dtype=np.float32)
            else:
                c0 = _parse_vec(op.get("center", [0.0, 0.0, 0.0]), 3, "center").astype(np.float32)
                n0 = unit(_parse_vec(op.get("normal", [0.0, -1.0, 0.0]), 3, "normal")).astype(np.float32)
                ref = np.array([0.0, 0.0, 1.0], dtype=np.float32) if abs(n0[2]) < 0.9 else np.array([1.0, 0.0, 0.0], dtype=np.float32)
                tx = unit(np.cross(ref, n0)).astype(np.float32)
                ty = unit(np.cross(n0, tx)).astype(np.float32)
                rel = self.pos_map - c0
                rx = (rel @ tx).astype(np.float32)
                ry = (rel @ ty).astype(np.float32)
                rz = (rel @ n0).astype(np.float32)
                lx = (ca * rx + sa * ry) / sw
                ly = (-sa * rx + ca * ry) / sh_h
                # 表面側かつ奥行が近い範囲のみ貼付
                front = ((self.nrm_map @ n0) > 0.1) & (np.abs(rz) < max(sw, sh_h) * 0.75)
                front = front.astype(np.float32)

            if sh == "image":
                img_in = op["image"]
                if isinstance(img_in, (str, Path)):
                    from PIL import Image
                    arr = np.asarray(Image.open(img_in).convert("RGBA"), dtype=np.float32) / 255.0
                else:
                    raw = np.asarray(img_in)
                    if np.issubdtype(raw.dtype, np.integer):
                        arr = raw.astype(np.float32) / 255.0
                    else:
                        arr = raw.astype(np.float32)
                        if arr.size > 0 and float(arr.max()) > 1.0:
                            arr = arr / 255.0
                if arr.ndim == 2:
                    # グレースケール (H, W) を RGBA へ正規化
                    arr = np.stack([arr, arr, arr, np.ones_like(arr)], axis=-1)
                elif arr.ndim == 3 and arr.shape[2] == 1:
                    g = arr[..., 0]
                    arr = np.stack([g, g, g, np.ones_like(g)], axis=-1)
                elif arr.ndim == 3 and arr.shape[2] == 2:
                    g = arr[..., 0]
                    arr = np.stack([g, g, g, arr[..., 1]], axis=-1)
                elif arr.ndim == 3 and arr.shape[2] == 3:
                    arr = np.concatenate([arr, np.ones(arr.shape[:2] + (1,), dtype=np.float32)], axis=-1)
                elif not (arr.ndim == 3 and arr.shape[2] == 4):
                    raise ValueError(f"decal image の配列形状が不正です: {arr.shape}")
                ih, iw = arr.shape[:2]
                if ih < 1 or iw < 1:
                    raise ValueError(f"decal image が空です: {arr.shape}")
                in_box = (lx >= -0.5) & (lx <= 0.5) & (ly >= -0.5) & (ly <= 0.5)
                u_idx = np.clip(((lx + 0.5) * (iw - 1)).astype(np.int32), 0, iw - 1)
                v_idx = np.clip(((ly + 0.5) * (ih - 1)).astype(np.int32), 0, ih - 1)
                sampled = arr[v_idx, u_idx]
                rgb = srgb_to_linear(sampled[..., :3]) if ch == "color" else sampled[..., 0]
                a_img = sampled[..., 3]
                w = in_box.astype(np.float32) * a_img * front * self.valid
                self._paint_channel(ch, rgb, w, blend, opacity, mask_spec, layer_buf, layer_alpha)
            else:
                w = _shape_mask(lx, ly, sh, soft) * front * self.valid
                src = _parse_color(op.get("color", (1.0, 1.0, 1.0))) if ch == "color" else float(op.get("value", 0.5))
                self._paint_channel(ch, src, w, blend, opacity, mask_spec, layer_buf, layer_alpha)

        elif kind == "bake_ao":
            ao_map = self._bake_ao(
                samples=int(op.get("samples", 16)),
                radius=float(op.get("radius", self.bbox_diag * 0.25)),
                strength=float(op.get("strength", 1.0)),
                bias=float(op.get("bias", self.bbox_diag * 0.002)),
                seed=int(op.get("seed", self.seed)),
                downscale=int(op.get("downscale", 1)),
            )
            self.ao = ao_map
            if "save_mask" in op:
                self.masks[op["save_mask"]] = ao_map.copy()
            apply_to = op.get("apply_to", "ao")
            if apply_to in ("color", "both"):
                self._paint_channel(
                    "color",
                    ao_map[..., None].repeat(3, axis=-1),
                    self.valid.astype(np.float32),
                    op.get("blend", "multiply"),
                    opacity,
                    None,
                    layer_buf,
                    layer_alpha,
                )

        elif kind == "bake_edge":
            edge_map = self._bake_edge(
                mode=op.get("mode", "convex"),
                min_angle=float(op.get("min_angle", 25.0)),
                width=float(op.get("width", 2.0)),
                strength=float(op.get("strength", 1.0)),
                reach=None if op.get("reach") is None else float(op["reach"]),
            )
            save_name = op.get("save_mask", "edge")
            self.masks[save_name] = edge_map.copy()
            if "channel" in op or "color" in op or "value" in op:
                dst_ch = op.get("channel", ch)
                src = _parse_color(op.get("color", (1.0, 1.0, 1.0))) if dst_ch == "color" else float(op.get("value", 0.35))
                self._paint_channel(dst_ch, src, edge_map * self.valid, blend, opacity, mask_spec, layer_buf, layer_alpha)

        elif kind == "noise":
            n_map = self._compute_noise(op)
            if "save_mask" in op:
                self.masks[op["save_mask"]] = n_map.copy()
            if "channel" in op or "color" in op or "value" in op or layer_buf is not None:
                dst_ch = layer_ch if layer_ch is not None else op.get("channel", "color")
                if dst_ch == "color":
                    if "color" in op:
                        src = _parse_color(op["color"])
                        w = n_map * self.valid
                    else:
                        src = n_map[..., None].repeat(3, axis=-1)
                        w = self.valid.astype(np.float32)
                else:
                    if "value" in op:
                        src = float(op["value"])
                        w = n_map * self.valid
                    else:
                        src = n_map
                        w = self.valid.astype(np.float32)
                self._paint_channel(dst_ch, src, w, blend, opacity, mask_spec, layer_buf, layer_alpha)

        elif kind == "layer":
            if "ops" in op:
                if ch == "color":
                    tmp = np.zeros((self.size, self.size, 3), dtype=np.float32)
                else:
                    tmp = np.zeros((self.size, self.size), dtype=np.float32)
                tmp_a = np.zeros((self.size, self.size), dtype=np.float32)
                for sub in op["ops"]:
                    self._apply_one(sub, layer_buf=tmp, layer_alpha=tmp_a, layer_ch=ch)
                self._paint_channel(ch, tmp, tmp_a * self.valid, blend, opacity, mask_spec, layer_buf, layer_alpha)
            elif "source" in op:
                src_m = self._resolve_mask(op["source"])
                src = src_m[..., None].repeat(3, axis=-1) if ch == "color" else src_m
                self._paint_channel(ch, src, self.valid.astype(np.float32), blend, opacity, mask_spec, layer_buf, layer_alpha)
            else:
                src = _parse_color(op["color"]) if ch == "color" else float(op["value"])
                self._paint_channel(ch, src, self.valid.astype(np.float32), blend, opacity, mask_spec, layer_buf, layer_alpha)

    def _grad_t(self, op: dict) -> np.ndarray:
        sp = op.get("space", "uv")
        if sp == "uv":
            p0 = _parse_vec(op.get("from", [0.0, 0.0]), 2, "from")
            p1 = _parse_vec(op.get("to", [0.0, 1.0]), 2, "to")
            d = p1 - p0
            l2 = max(float(np.dot(d, d)), 1e-12)
            t = ((self._uu - p0[0]) * d[0] + (self._vv - p0[1]) * d[1]) / l2
        else:
            p0 = _parse_vec(op.get("from", self.bbox_min), 3, "from")
            p1 = _parse_vec(op.get("to", self.bbox_max), 3, "to")
            d = (p1 - p0).astype(np.float32)
            l2 = max(float(np.dot(d, d)), 1e-12)
            t = ((self.pos_map - p0.astype(np.float32)) @ d) / l2
        return np.clip(t, 0.0, 1.0).astype(np.float32)

    def _compute_noise(self, op: dict) -> np.ndarray:
        sp = op.get("space", "3d")
        freq = float(op.get("freq", 8.0))
        octaves = int(op.get("octaves", 4))
        gain = float(op.get("gain", 0.5))
        lac = float(op.get("lacunarity", 2.0))
        contrast = float(op.get("contrast", 1.0))
        bias = float(op.get("bias", 0.0))
        seed = int(op.get("seed", self.seed))

        out = np.zeros((self.size, self.size), dtype=np.float32)
        if not self.valid.any():
            return out
        if sp == "3d":
            P = self.pos_map[self.valid]
        else:
            P = np.stack([self._uu[self.valid], self._vv[self.valid], np.zeros(int(self.valid.sum()), dtype=np.float32)], axis=-1)
        n = _fbm3(P, freq, octaves, gain, lac, seed)
        n = np.clip((n - 0.5) * contrast + 0.5 + bias, 0.0, 1.0)
        out[self.valid] = n
        return out

    def _bake_ao(self, samples: int, radius: float, strength: float, bias: float, seed: int, downscale: int = 1) -> np.ndarray:
        """Tree.ray によるコサイン重み付き半球アンビエントオクルージョン。"""
        tree = self._get_tree()
        if downscale > 1:
            sub_valid = self.valid[::downscale, ::downscale]
            sub_pos = self.pos_map[::downscale, ::downscale]
            sub_fn = self.fn_map[::downscale, ::downscale]
        else:
            sub_valid = self.valid
            sub_pos = self.pos_map
            sub_fn = self.fn_map

        P = sub_pos[sub_valid].astype(np.float64)
        N = unit(sub_fn[sub_valid].astype(np.float64))
        if len(P) == 0:
            return np.ones((self.size, self.size), dtype=np.float32)

        # 接空間基底
        up_ref = np.where(np.abs(N[:, 2:3]) < 0.9, np.array([[0.0, 0.0, 1.0]]), np.array([[1.0, 0.0, 0.0]]))
        T = unit(np.cross(up_ref, N))
        B = np.cross(N, T)

        # 決定的コサイン重み付き半球サンプル（黄金角＋ピクセル別回転角）
        rng = np.random.default_rng(seed)
        idx = np.arange(samples, dtype=np.float64)
        u1 = (idx + 0.5) / samples
        u2 = (idx * 0.618033988749895) % 1.0
        r = np.sqrt(u1)
        phi = 2.0 * math.pi * u2
        local_dirs = np.stack([r * np.cos(phi), r * np.sin(phi), np.sqrt(np.maximum(1.0 - u1, 0.0))], axis=-1)

        # 各ピクセルに決定的ランダム回転を付与してバンディング低減
        rot = rng.uniform(0.0, 2.0 * math.pi, size=len(P))
        cr, sr = np.cos(rot), np.sin(rot)
        O = P + N * bias
        occ = np.zeros(len(P), dtype=np.float64)

        # チャンク単位でレイ方向を生成し、ピークメモリ削減とキャッシュ効率を向上
        chunk = 65536
        for start in range(0, len(P), chunk):
            end = min(start + chunk, len(P))
            O_c = O[start:end]
            T_c = T[start:end]
            B_c = B[start:end]
            N_c = N[start:end]
            cr_c = cr[start:end]
            sr_c = sr[start:end]
            occ_c = occ[start:end]
            for s_idx in range(samples):
                lx, ly, lz = local_dirs[s_idx]
                rx = lx * cr_c - ly * sr_c
                ry = lx * sr_c + ly * cr_c
                D_c = rx[:, None] * T_c + ry[:, None] * B_c + lz * N_c
                d_hit, t_hit = tree.ray(O_c, D_c, maxd=radius)
                hit = (t_hit >= 0) & (d_hit < radius)
                if hit.any():
                    occ_c[hit] += 1.0 - np.clip(d_hit[hit] / radius, 0.0, 1.0)

        ao_vals = np.clip(1.0 - (occ / samples) * strength, 0.0, 1.0).astype(np.float32)
        if downscale > 1:
            ao_small = np.ones(sub_valid.shape, dtype=np.float32)
            ao_small[sub_valid] = ao_vals
            ao_small = _masked_blur(ao_small, sub_valid, sigma=0.75)
            ao_small = dilate(ao_small, sub_valid, radius=8)
            from PIL import Image
            up = Image.fromarray(np.clip(ao_small * 255.0, 0, 255).astype(np.uint8)).resize((self.size, self.size), resample=Image.BILINEAR)
            ao_full = np.asarray(up, dtype=np.float32) / 255.0
            return np.where(self.valid, ao_full, 1.0).astype(np.float32)
        else:
            ao_full = np.ones((self.size, self.size), dtype=np.float32)
            ao_full[sub_valid] = ao_vals
            ao_full = _masked_blur(ao_full, self.valid, sigma=0.6)
            return np.where(self.valid, ao_full, 1.0).astype(np.float32)

    def _bake_edge(self, mode: str, min_angle: float, width: float, strength: float, reach: float | None = None) -> np.ndarray:
        """ジオメトリ二面角から曲率・エッジ摩耗マスクを生成する。

        reach (m) を指定すると、折れた辺からの実際の距離で決める（面の細かさに左右されない）。"""
        if reach is not None:
            from scipy.spatial import cKDTree
            out = np.zeros((self.size, self.size), dtype=np.float32)
            P, val = _sharp_points(self.part, mode, min_angle, reach / 4)
            if len(P) and self.valid.any():
                d, i = cKDTree(P).query(self.pos_map[self.valid], distance_upper_bound=reach)
                hit = np.isfinite(d)
                near = np.zeros(len(d))
                near[hit] = (1.0 - d[hit] / reach) * np.maximum(val[i[hit]], 0.5)
                out[self.valid] = np.clip(near * strength, 0.0, 1.0)
            return out
        v_score = _vertex_edge_scores(self.part, mode, min_angle)
        out = np.zeros((self.size, self.size), dtype=np.float32)
        if not self.valid.any():
            return out
        tri_idx = self.tri_map[self.valid]
        bary = self.bary_map[self.valid]
        tv = v_score[self.part.T[tri_idx]]
        out[self.valid] = np.clip((tv * bary).sum(axis=1) * strength, 0.0, 1.0)
        if width > 0.0:
            # 膨張寄りのブラーでエッジを視認しやすい幅にする
            b = _masked_blur(out, self.valid, sigma=float(width) * 0.65)
            out = np.where(self.valid, np.clip(np.maximum(out * 0.85, b * 1.45), 0.0, 1.0), 0.0).astype(np.float32)
        return out

    # ------------------------------------------------------------------
    # 出力・ダイレーション・Material 変換
    # ------------------------------------------------------------------

    def color_image(self, dilate_px: int | None = 16, bake_ao_into_color: bool = False) -> np.ndarray:
        """sRGB uint8 (H, W, 3) を返す（自動ダイレーション適用）。"""
        arr = self.color * self.ao[..., None] if bake_ao_into_color else self.color
        arr_d = self._dilate(arr, radius=dilate_px)
        return np.clip(np.round(linear_to_srgb(arr_d) * 255.0), 0, 255).astype(np.uint8)

    def orm_image(self, dilate_px: int | None = 16) -> np.ndarray:
        """glTF / HaloEngine 標準の ORM 線形 uint8 (R=AO, G=Rough, B=Metal) を返す。"""
        orm = np.stack([self.ao, self.rough, self.metal], axis=-1)
        orm_d = self._dilate(orm, radius=dilate_px)
        return np.clip(np.round(np.clip(orm_d, 0.0, 1.0) * 255.0), 0, 255).astype(np.uint8)

    def ao_image(self, dilate_px: int | None = 16) -> np.ndarray:
        a = self._dilate(self.ao, radius=dilate_px)
        return np.clip(np.round(np.clip(a, 0.0, 1.0) * 255.0), 0, 255).astype(np.uint8)

    def rough_image(self, dilate_px: int | None = 16) -> np.ndarray:
        r = self._dilate(self.rough, radius=dilate_px)
        return np.clip(np.round(np.clip(r, 0.0, 1.0) * 255.0), 0, 255).astype(np.uint8)

    def metal_image(self, dilate_px: int | None = 16) -> np.ndarray:
        m = self._dilate(self.metal, radius=dilate_px)
        return np.clip(np.round(np.clip(m, 0.0, 1.0) * 255.0), 0, 255).astype(np.uint8)

    def to_material(
        self,
        name: str | None = None,
        *,
        role: str = "cloth",
        dilate_px: int | None = 16,
        bake_ao_into_color: bool = False,
        apply_to_part: bool = False,
        **mat_kw,
    ) -> Material:
        """texture / orm を備えた Material を生成して返す。

        shaders.hlsl は rough *= orm.g, metal *= orm.b のため rough=1.0, metal=1.0 を設定する。
        """
        mname = name or f"{self.part.name}.Painted"
        tex = self.color_image(dilate_px=dilate_px, bake_ao_into_color=bake_ao_into_color)
        orm = self.orm_image(dilate_px=dilate_px)
        kw = dict(mat_kw)
        kw.setdefault("rough", 1.0)
        kw.setdefault("metal", 1.0)
        kw.setdefault("color", (1.0, 1.0, 1.0))
        mat = Material(name=mname, role=role, texture=tex, orm=orm, **kw)
        if apply_to_part:
            self.part.mats = [mat]
            self.part.mat = np.zeros(len(self.part.T), dtype=int)
        return mat


# ---------------------------------------------------------------------------
# 公開関数 API: apply / to_material
# ---------------------------------------------------------------------------

def apply(
    part: Part,
    ops,
    *,
    size: int = 1024,
    bg=(0.8, 0.8, 0.8),
    seed: int = 0,
    rough: float = 0.7,
    metal: float = 0.0,
    ao: float = 1.0,
) -> Canvas:
    """UV 付き Part に JSON 手順リスト ops を適用し、Canvas を返す。"""
    validate_ops(ops)
    c = Canvas(part, size=size, bg=bg, seed=seed, rough=rough, metal=metal, ao=ao)
    c.apply(ops)
    return c


def to_material(
    src,
    ops=None,
    *,
    name: str | None = None,
    role: str = "cloth",
    size: int = 1024,
    bg=(0.8, 0.8, 0.8),
    seed: int = 0,
    dilate_px: int | None = 16,
    bake_ao_into_color: bool = False,
    apply_to_part: bool = False,
    **mat_kw,
) -> Material:
    """Canvas または Part（＋ops）を Material へ直接変換する。"""
    if isinstance(src, Canvas):
        c = src
        if ops:
            c.apply(ops)
    elif isinstance(src, Part):
        c = apply(src, ops or [], size=size, bg=bg, seed=seed)
    else:
        raise ValueError("src には Canvas または Part を指定してください")
    return c.to_material(
        name=name,
        role=role,
        dilate_px=dilate_px,
        bake_ao_into_color=bake_ao_into_color,
        apply_to_part=apply_to_part,
        **mat_kw,
    )
