# Copyright (c) 2026 Lida
"""ハイポリ → ローポリ メッシュのマップベイク＆スキニングウェイト／表情モーフ転送（ENG-32）。

主な API:
  - bake_maps(high, low, size=512, max_dist=None, maps=..., ao_samples=16, pad=4, ...)
  - to_material(low_mat, baked, ...)
  - transfer_weights(high, low, max_dist=None, limit_k=4, ...)
  - transfer_keys(high, low, max_dist=None, ...)
  - transfer_all(high, low, ...)

規約:
  - 座標・単位はエンジン標準（m）。
  - タンジェント空間法線マップは `engine/shaders.hlsl` の `mapped()` に厳密準拠:
      N_out = normalize(T * m * t.x - B * m * t.y + N * t.z)
      T = cross(N, q_v), B = cross(q_u, N), m = 1 / max(|T|, |B|, eps)
  - ORM マップは glTF / HaloEngine 標準: R=AO, G=Roughness, B=Metallic（線形 uint8）。
  - Albedo マップは sRGB uint8。
  - 外部3Dソフト・bpy は一切使用せず、numpy / scipy / halo.core のみで動作する。
"""
from __future__ import annotations

import math
import time
import numpy as np
from scipy.ndimage import distance_transform_edt, gaussian_filter

from .core.geom import Material, Part, Tree, normals, unit
from .core.render import REAL

VALID_MAPS = ("normal", "albedo", "height", "ao", "orm")
_UV_MODES = ("clip", "clamp", "repeat")
_MISS_WEIGHT_MODES = ("fallback", "raise", "zero")
_MISS_KEY_MODES = ("zero", "fallback", "raise")


# ---------------------------------------------------------------------------
# 色空間・数値ヘルパ
# ---------------------------------------------------------------------------

def _linear_to_srgb_u8(x: np.ndarray) -> np.ndarray:
    c = np.clip(np.asarray(x, dtype=np.float32), 0.0, 1.0)
    s = np.where(c <= 0.0031308, c * 12.92, 1.055 * np.power(np.maximum(c, 1e-12), 1.0 / 2.4) - 0.055)
    return np.clip(np.rint(s * 255.0), 0, 255).astype(np.uint8)


def _srgb_u8_to_linear(x: np.ndarray) -> np.ndarray:
    v = np.asarray(x, dtype=np.float32) / 255.0
    return np.where(v <= 0.04045, v / 12.92, np.power((v + 0.055) / 1.055, 2.4)).astype(np.float32)


def _validate_part(part, name: str, *, require_uv: bool = False) -> None:
    if not isinstance(part, Part):
        raise ValueError(f"{name}: halo.core.geom.Part を指定してください")
    if part.V.ndim != 2 or part.V.shape[1] != 3 or len(part.V) == 0:
        raise ValueError(f"{name} ({part.name}): 頂点配列が空または不正形状です")
    if not np.isfinite(part.V).all():
        raise ValueError(f"{name} ({part.name}): 頂点座標に NaN/Inf が含まれています")
    if part.T.ndim != 2 or part.T.shape[1] != 3 or len(part.T) == 0:
        raise ValueError(f"{name} ({part.name}): 面配列 T が空または不正形状です")
    if int(part.T.min()) < 0 or int(part.T.max()) >= len(part.V):
        raise ValueError(f"{name} ({part.name}): 面配列 T に範囲外の頂点番号があります")
    if require_uv:
        if part.uv is None:
            raise ValueError(f"{name} ({part.name}): UV 座標が欠落しています。先に halo.uv.unwrap() 等で設定してください")
        uv = np.asarray(part.uv, dtype=np.float64)
        if uv.shape != (len(part.V), 2) or not np.isfinite(uv).all():
            raise ValueError(f"{name} ({part.name}): UV 配列の形状が ({len(part.V)}, 2) と一致しないか NaN/Inf を含みます")


def _validate_positive_dist(max_dist, name: str = "max_dist") -> float | None:
    if max_dist is None:
        return None
    if isinstance(max_dist, bool) or not isinstance(max_dist, (int, float, np.number)):
        raise ValueError(f"{name}: 数値または None を指定してください: {max_dist!r}")
    val = float(max_dist)
    if not math.isfinite(val) or val <= 0.0:
        raise ValueError(f"{name}: 正の有限値を指定してください: {max_dist!r}")
    return val


def _auto_max_dist(high: Part, low: Part) -> float:
    lo = np.minimum(high.V.min(axis=0), low.V.min(axis=0))
    hi = np.maximum(high.V.max(axis=0), low.V.max(axis=0))
    diag = float(np.linalg.norm(hi - lo))
    return max(diag * 0.08, 1e-3)


def _part_normals(part: Part, *, smooth: bool = True) -> np.ndarray:
    if part.N is not None and len(part.N) == len(part.V) and smooth:
        return unit(np.asarray(part.N, dtype=np.float64))
    return normals(part.V, part.T, part.weld)


def _barycentric(P: np.ndarray, A: np.ndarray, B: np.ndarray, C: np.ndarray) -> np.ndarray:
    """点 P (n, 3) の三角形 (A, B, C) 上での重心座標 (n, 3) を厳密に計算し [0,1] 正規化する。"""
    v0 = B - A
    v1 = C - A
    v2 = P - A
    d00 = (v0 * v0).sum(axis=1)
    d01 = (v0 * v1).sum(axis=1)
    d11 = (v1 * v1).sum(axis=1)
    d20 = (v2 * v0).sum(axis=1)
    d21 = (v2 * v1).sum(axis=1)
    denom = d00 * d11 - d01 * d01
    safe = np.where(np.abs(denom) > 1e-24, denom, 1.0)
    v = (d11 * d20 - d01 * d21) / safe
    w = (d00 * d21 - d01 * d20) / safe
    u = 1.0 - v - w
    deg = np.abs(denom) <= 1e-24
    if deg.any():
        # 退化三角は最寄り頂点に寄せる
        da = ((P[deg] - A[deg]) ** 2).sum(axis=1)
        db = ((P[deg] - B[deg]) ** 2).sum(axis=1)
        dc = ((P[deg] - C[deg]) ** 2).sum(axis=1)
        idx = np.argmin(np.stack([da, db, dc], axis=1), axis=1)
        u[deg], v[deg], w[deg] = (idx == 0), (idx == 1), (idx == 2)
    b = np.clip(np.stack([u, v, w], axis=1), 0.0, 1.0)
    s = b.sum(axis=1, keepdims=True)
    return np.where(s > 1e-12, b / np.maximum(s, 1e-12), np.array([[1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0]]))


def _dilate_cache(valid_mask: np.ndarray, pad: int):
    """UV アイランド境界ダイレーション用の EDT キャッシュを1回だけ事前計算する。"""
    if pad <= 0 or valid_mask.all() or not valid_mask.any():
        return None
    dist, idx = distance_transform_edt(~valid_mask, return_distances=True, return_indices=True)
    fill = (~valid_mask) & (dist <= float(pad))
    if not fill.any():
        return None
    return fill, idx[0][fill], idx[1][fill]


def _dilate_with_cache(img: np.ndarray, valid_mask: np.ndarray, cache, bg_value=None) -> np.ndarray:
    """事前計算済み EDT キャッシュを用いてダイレーションを実行する。"""
    out = img.copy()
    if bg_value is not None and not valid_mask.all():
        out[~valid_mask] = bg_value
    if cache is None:
        return out
    fill, sy, sx = cache
    if img.ndim == 2:
        out[fill] = img[sy, sx]
    else:
        out[fill] = img[sy, sx, :]
    return out


def _dilate(img: np.ndarray, valid_mask: np.ndarray, pad: int, bg_value=None) -> np.ndarray:
    """UV アイランド境界の滲み防止ダイレーション（scipy EDT）。"""
    return _dilate_with_cache(img, valid_mask, _dilate_cache(valid_mask, pad), bg_value=bg_value)


def _masked_blur(arr: np.ndarray, valid: np.ndarray, sigma: float) -> np.ndarray:
    if sigma <= 0.0 or not valid.any():
        return arr.copy()
    w = valid.astype(np.float32)
    num = gaussian_filter(arr * w, sigma=sigma, mode="nearest")
    den = gaussian_filter(w, sigma=sigma, mode="nearest")
    return np.where(den > 1e-5, num / np.maximum(den, 1e-5), arr).astype(np.float32)


def _sample_bilinear(img: np.ndarray, uv: np.ndarray) -> np.ndarray:
    """画像 (H, W[, C]) を UV (n, 2)（repeat ラップ・テクセル中心基準）でバイリニア取得する。"""
    h, w = img.shape[:2]
    u = np.mod(uv[:, 0], 1.0) * w - 0.5
    v = np.mod(uv[:, 1], 1.0) * h - 0.5
    x0 = np.floor(u).astype(np.int64)
    y0 = np.floor(v).astype(np.int64)
    fx = (u - x0).astype(np.float32)
    fy = (v - y0).astype(np.float32)
    x1 = (x0 + 1) % w
    y1 = (y0 + 1) % h
    x0 = x0 % w
    y0 = y0 % h
    c00 = img[y0, x0]
    c10 = img[y0, x1]
    c01 = img[y1, x0]
    c11 = img[y1, x1]
    if img.ndim == 3:
        fx = fx[:, None]
        fy = fy[:, None]
    top = c00 * (1.0 - fx) + c10 * fx
    bot = c01 * (1.0 - fx) + c11 * fx
    return (top * (1.0 - fy) + bot * fy).astype(np.float32)


# ---------------------------------------------------------------------------
# ロー側 UV ラスタライズ（G-Buffer + mapped() 用接ベクトル偏微分 q_u, q_v）
# ---------------------------------------------------------------------------

def _raster_low_gbuffer(low: Part, size: int, uv_mode: str):
    """ローポリの UV 三角形をテクセル中心基準でラスタライズし、投影用 G-Buffer を構築する。"""
    uv = np.asarray(low.uv, dtype=np.float64)
    V, T = low.V, low.T
    N_vert = _part_normals(low, smooth=True)

    pos_map = np.zeros((size, size, 3), dtype=np.float64)
    nrm_map = np.zeros((size, size, 3), dtype=np.float64)
    qu_map = np.zeros((size, size, 3), dtype=np.float64)
    qv_map = np.zeros((size, size, 3), dtype=np.float64)
    tri_map = np.full((size, size), -1, dtype=np.int32)
    valid = np.zeros((size, size), dtype=bool)
    overlap = np.zeros((size, size), dtype=bool)

    outside_uv_tris = 0
    degenerate_uv_tris = 0

    # 三角単位で UV 範囲外判定・偏微分 (q_u, q_v)・denom・ピクセル bbox を事前ベクトル計算
    tuv_all = uv[T]  # (nt, 3, 2)
    in_unit = ((tuv_all >= -1e-6) & (tuv_all <= 1.0 + 1e-6)).all(axis=(1, 2))
    outside_uv_tris = int((~in_unit).sum())
    if outside_uv_tris > 0:
        out_m = ~in_unit
        if uv_mode == "clamp":
            tuv_all = tuv_all.copy()
            tuv_all[out_m] = np.clip(tuv_all[out_m], 0.0, 1.0)
        elif uv_mode == "repeat":
            # 三角単位の移動（折り返し破綻防止）
            tuv_all = tuv_all.copy()
            shift = np.floor(tuv_all[out_m].mean(axis=1, keepdims=True))
            tuv_all[out_m] = tuv_all[out_m] - shift
        # "clip" の場合は三角自体はそのままにして画像境界 [0, size-1] で切り抜く

    i0_all, i1_all, i2_all = T[:, 0], T[:, 1], T[:, 2]
    e1_all = V[i1_all] - V[i0_all]
    e2_all = V[i2_all] - V[i0_all]
    du1 = tuv_all[:, 1, 0] - tuv_all[:, 0, 0]
    dv1 = tuv_all[:, 1, 1] - tuv_all[:, 0, 1]
    du2 = tuv_all[:, 2, 0] - tuv_all[:, 0, 0]
    dv2 = tuv_all[:, 2, 1] - tuv_all[:, 0, 1]
    det_uv = du1 * dv2 - du2 * dv1
    deg_det = np.abs(det_uv) < 1e-14

    # テクセル中心 (col + 0.5) / size 座標系へ変換
    px_all = tuv_all[:, :, 0] * size - 0.5
    py_all = tuv_all[:, :, 1] * size - 0.5
    ax_all, bx_all, cx_all = px_all[:, 0], px_all[:, 1], px_all[:, 2]
    ay_all, by_all, cy_all = py_all[:, 0], py_all[:, 1], py_all[:, 2]
    denom_all = (by_all - cy_all) * (ax_all - cx_all) + (cx_all - bx_all) * (ay_all - cy_all)
    deg_denom = np.abs(denom_all) < 1e-10
    degenerate_uv_tris = int((deg_det | deg_denom).sum())

    x0_all = np.maximum(0, np.floor(px_all.min(axis=1)).astype(np.int64) - 1)
    x1_all = np.minimum(size - 1, np.ceil(px_all.max(axis=1)).astype(np.int64) + 1)
    y0_all = np.maximum(0, np.floor(py_all.min(axis=1)).astype(np.int64) - 1)
    y1_all = np.minimum(size - 1, np.ceil(py_all.max(axis=1)).astype(np.int64) + 1)

    active = np.flatnonzero((~deg_det) & (~deg_denom) & (x1_all >= x0_all) & (y1_all >= y0_all))
    if len(active):
        # shaders.hlsl mapped() と厳密整合する位置偏微分 (det * dp/du, det * dp/dv)
        qu_all = dv2[active, None] * e1_all[active] - dv1[active, None] * e2_all[active]
        qv_all = -du2[active, None] * e1_all[active] + du1[active, None] * e2_all[active]
        ax_l = ax_all[active].tolist()
        ay_l = ay_all[active].tolist()
        bx_l = bx_all[active].tolist()
        by_l = by_all[active].tolist()
        cx_l = cx_all[active].tolist()
        cy_l = cy_all[active].tolist()
        inv_d_l = (1.0 / denom_all[active]).tolist()
        x0_l = x0_all[active].tolist()
        x1_l = x1_all[active].tolist()
        y0_l = y0_all[active].tolist()
        y1_l = y1_all[active].tolist()
        i0_l = i0_all[active].tolist()
        i1_l = i1_all[active].tolist()
        i2_l = i2_all[active].tolist()
        ti_l = active.tolist()

        for k in range(len(ti_l)):
            ax, ay = ax_l[k], ay_l[k]
            bx, by = bx_l[k], by_l[k]
            cx, cy = cx_l[k], cy_l[k]
            inv_denom = inv_d_l[k]
            x0, x1 = x0_l[k], x1_l[k]
            y0, y1 = y0_l[k], y1_l[k]

            # np.meshgrid 割当を避け 1D ブロードキャスト演算で重心座標を求める
            dx = np.arange(x0, x1 + 1, dtype=np.float64) - cx
            dy = np.arange(y0, y1 + 1, dtype=np.float64) - cy
            w0 = ((by - cy) * dx[None, :] + (cx - bx) * dy[:, None]) * inv_denom
            w1 = ((cy - ay) * dx[None, :] + (ax - cx) * dy[:, None]) * inv_denom
            w2 = 1.0 - w0 - w1

            inside = (w0 >= -1e-4) & (w1 >= -1e-4) & (w2 >= -1e-4)
            if not inside.any():
                continue

            # 正規化重心座標
            wc0 = np.clip(w0[inside], 0.0, 1.0)
            wc1 = np.clip(w1[inside], 0.0, 1.0)
            wc2 = np.clip(w2[inside], 0.0, 1.0)
            ws = np.maximum(wc0 + wc1 + wc2, 1e-12)
            inv_ws = 1.0 / ws
            wc0 *= inv_ws
            wc1 *= inv_ws
            wc2 *= inv_ws

            i0, i1, i2 = i0_l[k], i1_l[k], i2_l[k]
            p = wc0[:, None] * V[i0] + wc1[:, None] * V[i1] + wc2[:, None] * V[i2]
            n_raw = wc0[:, None] * N_vert[i0] + wc1[:, None] * N_vert[i1] + wc2[:, None] * N_vert[i2]
            n = n_raw / np.maximum(np.linalg.norm(n_raw, axis=1, keepdims=True), 1e-12)

            sl_y = slice(y0, y1 + 1)
            sl_x = slice(x0, x1 + 1)
            sub_valid = valid[sl_y, sl_x]
            sub_ov = overlap[sl_y, sl_x]
            # 厳密内部の重複のみカウント（共有辺の微小オーバーラップによる誤検出を防止）
            strict_in = (w0 > 1e-2) & (w1 > 1e-2) & (w2 > 1e-2)
            sub_ov[strict_in & sub_valid] = True

            sub_valid[inside] = True
            pos_map[sl_y, sl_x][inside] = p
            nrm_map[sl_y, sl_x][inside] = n
            qu_map[sl_y, sl_x][inside] = qu_all[k]
            qv_map[sl_y, sl_x][inside] = qv_all[k]
            tri_map[sl_y, sl_x][inside] = ti_l[k]

    info = {
        "outside_uv_tris": int(outside_uv_tris),
        "degenerate_uv_tris": int(degenerate_uv_tris),
        "overlap_px": int(overlap.sum()),
        "valid_px": int(valid.sum()),
    }
    return pos_map, nrm_map, qu_map, qv_map, tri_map, valid, info


# ---------------------------------------------------------------------------
# shaders.hlsl mapped() 規約への厳密エンコード
# ---------------------------------------------------------------------------

def _world_to_tangent_mapped(
    N_high: np.ndarray,
    N_low: np.ndarray,
    q_u: np.ndarray,
    q_v: np.ndarray,
) -> np.ndarray:
    """ハイポリ世界空間法線を shaders.hlsl mapped() のタンジェント空間ベクトル [-1, 1] へ厳密変換する。

    shaders.hlsl:
        float3 mapped(float3 p, float3 N, float2 uv, float3 t) {
            float3 x = ddx(p), y = ddy(p), a = cross(y, N), b = cross(N, x);
            float2 u = ddx(uv), v = ddy(uv);
            float3 T = a * u.x + b * v.x, B = a * u.y + b * v.y;
            float m = rsqrt(max(max(dot(T, T), dot(B, B)), 1e-20));
            return normalize(T * m * t.x - B * m * t.y + N * t.z);
        }

    表向き三角形で det(J_uv) * dot(cross(p_u, p_v), N) < 0 が常に成り立つため、
    共通の正定数倍を除いて:
        T_shader =  cross(N_low, q_v)
        B_shader =  cross(q_u, N_low)
        m = 1 / max(|T_shader|, |B_shader|, 1e-12)
        T_eff =  T_shader * m
        B_eff = -B_shader * m     (mapped() 内の `- B * m * t.y` を吸収)
    これにより `T_eff * t.x + B_eff * t.y + N_low * t.z == N_high` を
    斜め・回転・反転・異方性 UV を含め誤差なく解ける。
    """
    n = unit(N_low)
    nh = unit(N_high)
    t_sh = np.cross(n, q_v)
    b_sh = np.cross(q_u, n)
    lt = np.linalg.norm(t_sh, axis=1)
    lb = np.linalg.norm(b_sh, axis=1)
    denom = np.maximum(np.maximum(lt, lb), 1e-12)
    t_eff = t_sh / denom[:, None]
    b_eff = -b_sh / denom[:, None]

    # 3x3 基底行列 M = [t_eff | b_eff | n] の連立方程式 M @ t = nh をベクトル化で解く
    # (直交基底では t = [dot(nh, t_eff), dot(nh, b_eff), dot(nh, n)] に一致)
    c0 = np.cross(b_eff, n)
    c1 = np.cross(n, t_eff)
    c2 = np.cross(t_eff, b_eff)
    det = (t_eff * c0).sum(axis=1)

    t_out = np.zeros_like(nh)
    good = np.abs(det) > 1e-8
    if good.any():
        inv_d = 1.0 / det[good]
        tx = (nh[good] * c0[good]).sum(axis=1) * inv_d
        ty = (nh[good] * c1[good]).sum(axis=1) * inv_d
        tz = (nh[good] * c2[good]).sum(axis=1) * inv_d
        t_out[good] = np.stack([tx, ty, tz], axis=1)
    if (~good).any():
        # 退化 UV テクセルは中立タンジェント法線 (0, 0, 1)
        t_out[~good] = np.array([0.0, 0.0, 1.0])

    # mapped() は t.z が正である前提なので、裏向きは z 下限を掛けて正規化
    neg_z = t_out[:, 2] < 1e-4
    if neg_z.any():
        t_out[neg_z, 2] = 1e-4
    return unit(t_out)


# ---------------------------------------------------------------------------
# ハイポリの材質属性（Albedo / ORM）抽出
# ---------------------------------------------------------------------------

def _eval_high_attributes(
    high: Part,
    tri_idx: np.ndarray,
    bary: np.ndarray,
    *,
    want_albedo: bool,
    want_orm: bool,
):
    """ハイポリのヒット三角・重心座標から線形 Albedo (n,3)・Rough (n,)・Metal (n,)・AO (n,) を取得。"""
    n = len(tri_idx)
    albedo = np.full((n, 3), 0.8, dtype=np.float32) if want_albedo else None
    rough = np.full(n, 0.5, dtype=np.float32) if want_orm else None
    metal = np.full(n, 0.0, dtype=np.float32) if want_orm else None
    ao_tex = np.ones(n, dtype=np.float32) if want_orm else None

    if n == 0 or not high.mats:
        return albedo, rough, metal, ao_tex

    m_ids = high.mat[tri_idx]
    has_uv = high.uv is not None and len(high.uv) == len(high.V)
    has_col = high.col is not None and len(high.col) == len(high.V)

    hit_uv = None
    hit_col = None
    if has_uv or (has_col and want_albedo):
        hv = high.T[tri_idx]
        if has_uv:
            hit_uv = (
                high.uv[hv[:, 0]] * bary[:, 0:1]
                + high.uv[hv[:, 1]] * bary[:, 1:2]
                + high.uv[hv[:, 2]] * bary[:, 2:3]
            )
        if has_col and want_albedo:
            hit_col = (
                high.col[hv[:, 0]] * bary[:, 0:1]
                + high.col[hv[:, 1]] * bary[:, 1:2]
                + high.col[hv[:, 2]] * bary[:, 2:3]
            ).astype(np.float32)

    tex_lin_cache: dict[int, np.ndarray] = {}
    orm_f_cache: dict[int, np.ndarray] = {}

    for mi in np.unique(m_ids):
        mask = m_ids == mi
        mat = high.mats[int(mi)]
        if want_albedo:
            col = np.asarray(mat.color[:3], dtype=np.float32)[None, :]
            if mat.texture is not None and hit_uv is not None:
                tid = id(mat.texture)
                if tid not in tex_lin_cache:
                    arr = np.asarray(mat.texture)
                    tex_lin_cache[tid] = _srgb_u8_to_linear(arr[..., :3]) if arr.dtype == np.uint8 else np.clip(arr[..., :3].astype(np.float32), 0.0, 1.0)
                col = _sample_bilinear(tex_lin_cache[tid], hit_uv[mask]) * col
            if mat.vcol and hit_col is not None:
                col = col * np.clip(hit_col[mask], 0.0, 1.0)
            albedo[mask] = np.clip(col, 0.0, 1.0)

        if want_orm:
            r_def, m_def, _, _ = REAL.get(mat.role, (0.5, 0.0, 0.0, None))
            r_val = float(r_def if mat.rough is None else mat.rough)
            m_val = float(m_def if mat.metal is None else mat.metal)
            if mat.orm is not None and hit_uv is not None:
                oid = id(mat.orm)
                if oid not in orm_f_cache:
                    arr = np.asarray(mat.orm)
                    orm_f_cache[oid] = (arr[..., :3].astype(np.float32) / 255.0) if arr.dtype == np.uint8 else np.clip(arr[..., :3].astype(np.float32), 0.0, 1.0)
                samp = _sample_bilinear(orm_f_cache[oid], hit_uv[mask])
                ao_tex[mask] = np.clip(samp[:, 0], 0.0, 1.0)
                rough[mask] = np.clip(samp[:, 1] * r_val, 0.0, 1.0)
                metal[mask] = np.clip(samp[:, 2] * m_val, 0.0, 1.0)
            else:
                rough[mask] = np.clip(r_val, 0.0, 1.0)
                metal[mask] = np.clip(m_val, 0.0, 1.0)

    return albedo, rough, metal, ao_tex


# ---------------------------------------------------------------------------
# AO ベイク（Tree.ray 半球レイキャスト）
# ---------------------------------------------------------------------------

def _bake_ao_rays(
    tree: Tree,
    P: np.ndarray,
    N: np.ndarray,
    *,
    samples: int,
    radius: float,
    bias: float,
    strength: float,
    seed: int,
) -> np.ndarray:
    """ハイポリのヒット点 (P, N) からコサイン重み付き半球レイを撃って AO [0,1] を求める。"""
    if len(P) == 0:
        return np.empty(0, dtype=np.float32)
    n = unit(N)
    ref = np.where(np.abs(n[:, 2:3]) < 0.9, np.array([[0.0, 0.0, 1.0]]), np.array([[1.0, 0.0, 0.0]]))
    T = unit(np.cross(ref, n))
    B = np.cross(n, T)

    idx = np.arange(samples, dtype=np.float64)
    u1 = (idx + 0.5) / float(samples)
    u2 = (idx * 0.618033988749895) % 1.0
    r = np.sqrt(u1)
    phi = 2.0 * math.pi * u2
    local_dirs = np.stack([r * np.cos(phi), r * np.sin(phi), np.sqrt(np.maximum(1.0 - u1, 0.0))], axis=1)

    rng = np.random.default_rng(seed)
    rot = rng.uniform(0.0, 2.0 * math.pi, size=len(P))
    cr, sr = np.cos(rot), np.sin(rot)
    O = P + n * bias
    occ = np.zeros(len(P), dtype=np.float64)

    # 全サンプル一括チャンク化（1回の tree.ray を約 16,384 本に抑えピークメモリ削減＆キャッシュ効率化）
    lx = local_dirs[:, 0]
    ly = local_dirs[:, 1]
    lz = local_dirs[:, 2]
    p_chunk = max(1, 16384 // samples)
    for start in range(0, len(P), p_chunk):
        end = min(start + p_chunk, len(P))
        m = end - start
        Oc = np.repeat(O[start:end], samples, axis=0)
        crc = cr[start:end, None]
        src = sr[start:end, None]
        rx = crc * lx[None, :] - src * ly[None, :]
        ry = src * lx[None, :] + crc * ly[None, :]
        Dc = (
            rx[:, :, None] * T[start:end, None, :]
            + ry[:, :, None] * B[start:end, None, :]
            + lz[None, :, None] * n[start:end, None, :]
        ).reshape(m * samples, 3)
        d_hit, t_hit = tree.ray(Oc, Dc, maxd=radius)
        hit = (t_hit >= 0) & (d_hit < radius)
        if hit.any():
            # 線形距離減衰（halo.paint._bake_ao と統一）で溝の遮蔽感を明確に出す
            w = np.zeros(m * samples, dtype=np.float64)
            w[hit] = 1.0 - np.clip(d_hit[hit] / radius, 0.0, 1.0)
            occ[start:end] = w.reshape(m, samples).sum(axis=1)

    return np.clip(1.0 - (occ / float(samples)) * float(strength), 0.0, 1.0).astype(np.float32)


# ---------------------------------------------------------------------------
# 公開 API: bake_maps
# ---------------------------------------------------------------------------

def bake_maps(
    high: Part,
    low: Part,
    size: int = 512,
    max_dist: float | None = None,
    maps: tuple[str, ...] | list[str] = VALID_MAPS,
    *,
    ao_samples: int = 16,
    ao_radius: float | None = None,
    ao_strength: float = 1.25,
    pad: int = 4,
    uv_mode: str = "clip",
    ray_bias: float | None = None,
    smooth_high: bool = True,
    back_face: bool = True,
    near_fallback: bool = True,
    seed: int = 0,
    high_tree: Tree | None = None,
) -> dict:
    """ハイポリの凹凸・色・材質・AO をローポリの UV マップへベイクする。

    戻り値辞書:
      要求された maps のキーに加え、以下を含む:
        - "normal": (size, size, 3) uint8（shaders.hlsl mapped() 規約）
        - "albedo": (size, size, 3) uint8（sRGB）
        - "height": (size, size)    float32 [0, 1]（0.5=面位置, >0.5=突出, <0.5=窪み）
        - "ao"    : (size, size)    float32 [0, 1]
        - "orm"   : (size, size, 3) uint8（R=AO, G=Roughness, B=Metallic）
        - "mask"  : (size, size)    bool（ロー UV 有効画素）
        - "hit_mask": (size, size)  bool（ハイ投影ヒット画素）
        - "stats" : dict（ヒット率・重複UV・範囲外UV・処理時間など）
    """
    t0 = time.perf_counter()
    _validate_part(high, "high", require_uv=False)
    _validate_part(low, "low", require_uv=True)
    if isinstance(size, bool) or not isinstance(size, (int, np.integer)) or size <= 0 or size > 4096:
        raise ValueError(f"size は 1〜4096 の整数で指定してください: {size!r}")
    size = int(size)
    md = _validate_positive_dist(max_dist, "max_dist")
    if md is None:
        md = _auto_max_dist(high, low)
    if isinstance(ao_samples, bool) or not isinstance(ao_samples, (int, np.integer)) or ao_samples < 1 or ao_samples > 256:
        raise ValueError(f"ao_samples は 1〜256 の整数で指定してください: {ao_samples!r}")
    ao_samples = int(ao_samples)
    if isinstance(pad, bool) or not isinstance(pad, (int, np.integer)) or pad < 0:
        raise ValueError(f"pad は 0 以上の整数で指定してください: {pad!r}")
    pad = int(pad)
    if uv_mode not in _UV_MODES:
        raise ValueError(f"uv_mode は {_UV_MODES} のいずれかを指定してください: {uv_mode!r}")
    if not maps:
        raise ValueError("maps は 1 種類以上指定してください")
    req_maps = tuple(maps)
    unknown = [m for m in req_maps if m not in VALID_MAPS]
    if unknown:
        raise ValueError(f"未知のマップ名が指定されています: {unknown}（使用可能: {VALID_MAPS}）")
    ar = _validate_positive_dist(ao_radius, "ao_radius")
    if ar is None:
        ar = max(md * 2.5, 1e-3)
    rb = _validate_positive_dist(ray_bias, "ray_bias")
    if rb is None:
        rb = max(md * 0.004, 1e-5)

    # 1. ロー側 UV ラスタライズ
    pos_map, nrm_map, qu_map, qv_map, _tri_map, valid, rast_info = _raster_low_gbuffer(low, size, uv_mode)
    if not valid.any():
        raise ValueError(f"{low.name}: UV ラスタライズ結果が空です（UV が [0,1] 範囲外か退化しています）")

    P_low = pos_map[valid]
    N_low = nrm_map[valid]
    qu_v = qu_map[valid]
    qv_v = qv_map[valid]
    n_valid = len(P_low)

    # 2. ハイポリの Tree と法線準備
    tree = high_tree if high_tree is not None else Tree(high.V, high.T)
    N_high_v = _part_normals(high, smooth=smooth_high)
    high_face_n = unit(np.cross(high.V[high.T[:, 1]] - high.V[high.T[:, 0]], high.V[high.T[:, 2]] - high.V[high.T[:, 0]]))

    def interp_high_n(t_idx: np.ndarray, bary: np.ndarray) -> np.ndarray:
        if smooth_high:
            hv = high.T[t_idx]
            return unit(
                N_high_v[hv[:, 0]] * bary[:, 0:1]
                + N_high_v[hv[:, 1]] * bary[:, 1:2]
                + N_high_v[hv[:, 2]] * bary[:, 2:3]
            )
        return high_face_n[t_idx]

    # 3. 双方向レイキャスト（+N / -N）で同向きヒットを優先選択
    eps_o = min(rb, md * 0.02)
    chunk = 65536
    best_t = np.full(n_valid, -1, dtype=np.int32)
    best_d = np.full(n_valid, np.inf, dtype=np.float64)
    best_sd = np.zeros(n_valid, dtype=np.float64)  # 符号付き距離 (+突出 / -窪み)
    best_p = P_low.copy()
    best_same = np.zeros(n_valid, dtype=bool)

    for sign, origin_shift in ((+1.0, -eps_o), (-1.0, +eps_o)):
        O = P_low + N_low * origin_shift
        D = N_low * sign
        for start in range(0, n_valid, chunk):
            end = min(start + chunk, n_valid)
            d_hit, t_hit = tree.ray(O[start:end], D[start:end], maxd=md + abs(origin_shift))
            ok = (t_hit >= 0) & (d_hit <= md + abs(origin_shift))
            if not ok.any():
                continue
            ii = np.flatnonzero(ok)
            gi = start + ii
            ti = t_hit[ii]
            # 原点の微小シフト分、符号付き距離を正確に復元
            p_hit = O[gi] + D[gi] * d_hit[ii, None]
            sd = ((p_hit - P_low[gi]) * N_low[gi]).sum(axis=1)
            abs_sd = np.abs(sd)
            dot_n = (high_face_n[ti] * N_low[gi]).sum(axis=1)
            same = dot_n > 0.0
            if not back_face:
                keep = same
            else:
                # 同向きヒットを常に優先し、同条件なら距離が近い方を採用
                keep = (same & ~best_same[gi]) | ((same == best_same[gi]) & (abs_sd < best_d[gi]))
            # 範囲外ガード
            keep &= abs_sd <= md
            if keep.any():
                upd = gi[keep]
                best_t[upd] = ti[keep]
                best_d[upd] = abs_sd[keep]
                best_sd[upd] = sd[keep]
                best_p[upd] = p_hit[keep]
                best_same[upd] = same[keep]

    # 4. 未ヒット画素の Tree.near フォールバック（エッジ・シーム際）
    if near_fallback:
        miss = best_t < 0
        if miss.any():
            mi = np.flatnonzero(miss)
            for start in range(0, len(mi), chunk):
                sl = mi[start : start + chunk]
                p_near, t_near = tree.near(P_low[sl])
                ok = t_near >= 0
                if not ok.any():
                    continue
                sl = sl[ok]
                p_near = p_near[ok]
                t_near = t_near[ok]
                vec = p_near - P_low[sl]
                dist = np.linalg.norm(vec, axis=1)
                in_r = dist <= md
                if not back_face:
                    in_r &= (high_face_n[t_near] * N_low[sl]).sum(axis=1) > 0.0
                if in_r.any():
                    upd = sl[in_r]
                    best_t[upd] = t_near[in_r]
                    best_d[upd] = dist[in_r]
                    best_sd[upd] = (vec[in_r] * N_low[upd]).sum(axis=1)
                    best_p[upd] = p_near[in_r]
                    best_same[upd] = (high_face_n[t_near[in_r]] * N_low[upd]).sum(axis=1) > 0.0

    hit = best_t >= 0
    hit_mask = np.zeros((size, size), dtype=bool)
    hit_mask[valid] = hit
    out: dict = {}

    hit_idx = np.flatnonzero(hit)
    hit_t = best_t[hit_idx]
    hv = high.T[hit_t]
    bary_hit = _barycentric(best_p[hit_idx], high.V[hv[:, 0]], high.V[hv[:, 1]], high.V[hv[:, 2]]) if len(hit_idx) else np.empty((0, 3))

    want_normal = "normal" in req_maps
    want_albedo = "albedo" in req_maps
    want_height = "height" in req_maps
    want_ao = "ao" in req_maps or "orm" in req_maps
    want_orm = "orm" in req_maps

    # 共通の座標添字・ハイポリ補間法線・ダイレーション EDT キャッシュを1回だけ事前計算
    hy = hx = None
    nh_hit = None
    if len(hit_idx):
        ys, xs = np.nonzero(valid)
        hy = ys[hit_idx]
        hx = xs[hit_idx]
        if want_normal or want_ao:
            nh_hit = interp_high_n(hit_t, bary_hit)
            # 裏向きヒット時に back_face=True なら両面薄板を考慮して low 側と同半球に揃える
            if back_face:
                flip = (nh_hit * N_low[hit_idx]).sum(axis=1) < 0.0
                if flip.any():
                    nh_hit[flip] = -nh_hit[flip]
    dil_cache = _dilate_cache(hit_mask, pad)

    # 5. 法線マップ（shaders.hlsl mapped() 規約）
    if want_normal:
        nrm_f = np.zeros((size, size, 3), dtype=np.float32)
        nrm_f[..., 2] = 1.0
        if len(hit_idx):
            t_vec = _world_to_tangent_mapped(nh_hit, N_low[hit_idx], qu_v[hit_idx], qv_v[hit_idx])
            nrm_f[hy, hx] = t_vec.astype(np.float32)
        nrm_d = _dilate_with_cache(nrm_f, hit_mask, dil_cache, bg_value=np.array([0.0, 0.0, 1.0], dtype=np.float32))
        nrm_d = nrm_d / np.maximum(np.linalg.norm(nrm_d, axis=-1, keepdims=True), 1e-8)
        out["normal"] = np.clip(np.rint((nrm_d * 0.5 + 0.5) * 255.0), 0, 255).astype(np.uint8)

    # 6. ハイトマップ（0.5=基準面, >0.5=突出, <0.5=窪み）
    if want_height:
        h_map = np.full((size, size), 0.5, dtype=np.float32)
        if len(hit_idx):
            h_norm = np.clip(0.5 + 0.5 * (best_sd[hit_idx] / md), 0.0, 1.0).astype(np.float32)
            h_map[hy, hx] = h_norm
        out["height"] = np.clip(_dilate_with_cache(h_map, hit_mask, dil_cache, bg_value=0.5), 0.0, 1.0).astype(np.float32)

    # 7. ハイポリの Albedo / ORM 属性サンプリング
    alb_hit, rough_hit, metal_hit, ao_tex_hit = _eval_high_attributes(
        high, hit_t, bary_hit, want_albedo=want_albedo, want_orm=want_orm
    )
    if want_albedo:
        alb_f = np.full((size, size, 3), 0.8, dtype=np.float32)
        if len(hit_idx):
            alb_f[hy, hx] = alb_hit
        alb_d = _dilate_with_cache(alb_f, hit_mask, dil_cache, bg_value=np.array([0.8, 0.8, 0.8], dtype=np.float32))
        out["albedo"] = _linear_to_srgb_u8(alb_d)

    # 8. AO ベイク（Tree.ray 半球レイキャスト）
    ao_f = None
    if want_ao:
        ao_f = np.ones((size, size), dtype=np.float32)
        if len(hit_idx):
            # ジオメトリ法線の極性に合わせて自己交差を回避
            ao_vals = _bake_ao_rays(
                tree,
                best_p[hit_idx],
                nh_hit,
                samples=ao_samples,
                radius=ar,
                bias=rb,
                strength=ao_strength,
                seed=seed,
            )
            ao_f[hy, hx] = ao_vals
            ao_f = _masked_blur(ao_f, hit_mask, sigma=0.55)
            ao_f = np.where(hit_mask, np.clip(ao_f, 0.0, 1.0), 1.0).astype(np.float32)
        ao_d = _dilate_with_cache(ao_f, hit_mask, dil_cache, bg_value=1.0).astype(np.float32)
        if "ao" in req_maps:
            out["ao"] = np.clip(ao_d, 0.0, 1.0).astype(np.float32)

    # 9. ORM マップ（R=AO, G=Roughness, B=Metallic）
    if want_orm:
        rough_f = np.full((size, size), 0.5, dtype=np.float32)
        metal_f = np.zeros((size, size), dtype=np.float32)
        ao_orm = ao_f.copy() if ao_f is not None else np.ones((size, size), dtype=np.float32)
        if len(hit_idx):
            rough_f[hy, hx] = rough_hit
            metal_f[hy, hx] = metal_hit
            ao_orm[hy, hx] = np.clip(ao_orm[hy, hx] * ao_tex_hit, 0.0, 1.0)
        orm_f = np.stack([ao_orm, rough_f, metal_f], axis=-1)
        orm_d = _dilate_with_cache(orm_f, hit_mask, dil_cache, bg_value=np.array([1.0, 0.5, 0.0], dtype=np.float32))
        out["orm"] = np.clip(np.rint(np.clip(orm_d, 0.0, 1.0) * 255.0), 0, 255).astype(np.uint8)

    out["mask"] = valid
    out["hit_mask"] = hit_mask
    out["stats"] = {
        **rast_info,
        "size": size,
        "max_dist_m": float(md),
        "ao_radius_m": float(ar),
        "ao_samples": ao_samples,
        "hit_px": int(hit.sum()),
        "hit_rate": float(hit.sum() / max(n_valid, 1)),
        "height_min_m": float(best_sd[hit_idx].min()) if len(hit_idx) else 0.0,
        "height_max_m": float(best_sd[hit_idx].max()) if len(hit_idx) else 0.0,
        "elapsed_s": float(time.perf_counter() - t0),
    }
    return out


# ---------------------------------------------------------------------------
# 公開 API: to_material
# ---------------------------------------------------------------------------

def to_material(
    low_mat: Material,
    baked: dict,
    *,
    name: str | None = None,
    use_albedo: bool = True,
    use_normal: bool = True,
    use_orm: bool = True,
) -> Material:
    """ベイク済みマップ群をエンジン標準の Material に反映した新しい Material を返す。

    shaders.hlsl の real() 規約に合わせ、texture 使用時は color=(1,1,1)、
    orm 使用時は rough=1.0, metal=1.0（二重掛け防止）を設定する。
    """
    if not isinstance(low_mat, Material):
        raise ValueError("low_mat には halo.core.geom.Material を指定してください")
    if not isinstance(baked, dict):
        raise ValueError("baked には bake_maps() の戻り値辞書を指定してください")

    tex = baked.get("albedo") if use_albedo else low_mat.texture
    nrm = baked.get("normal") if use_normal else low_mat.normal
    orm = baked.get("orm") if use_orm else low_mat.orm
    has_baked_tex = use_albedo and baked.get("albedo") is not None
    has_baked_orm = use_orm and baked.get("orm") is not None
    has_baked_nrm = use_normal and baked.get("normal") is not None

    return Material(
        name=name if name is not None else f"{low_mat.name}.Baked",
        color=(1.0, 1.0, 1.0) if has_baked_tex else low_mat.color,
        role=low_mat.role,
        texture=tex if tex is not None else low_mat.texture,
        vcol=False if has_baked_tex else low_mat.vcol,
        visible=low_mat.visible,
        iris=low_mat.iris,
        sphere=low_mat.sphere,
        gloss=low_mat.gloss,
        rim=low_mat.rim,
        emit=low_mat.emit,
        noise=low_mat.noise,
        alpha=low_mat.alpha,
        double=low_mat.double,
        ink=low_mat.ink,
        shadow=low_mat.shadow,
        receive=low_mat.receive,
        world=low_mat.world,
        rough=1.0 if has_baked_orm else low_mat.rough,
        metal=1.0 if has_baked_orm else low_mat.metal,
        fuzz=low_mat.fuzz,
        through=low_mat.through,
        relief=("none", 1.0, 0.0) if has_baked_nrm else low_mat.relief,
        normal=nrm if nrm is not None else low_mat.normal,
        both=low_mat.both,
        orm=orm if orm is not None else low_mat.orm,
        solid=None if (has_baked_tex or has_baked_nrm or has_baked_orm) else low_mat.solid,
    )


# ---------------------------------------------------------------------------
# 内部共有ヘルパ: 最近点＋重心座標
# ---------------------------------------------------------------------------

def _nearest_bary(high: Part, low: Part, tree: Tree):
    """low.V の最近ハイポリ三角・距離・頂点番号・重心座標を1回で算出する。"""
    p_near, t_near = tree.near(low.V)
    dists = np.linalg.norm(p_near - low.V, axis=1)
    hv = high.T[t_near]
    bary = _barycentric(p_near, high.V[hv[:, 0]], high.V[hv[:, 1]], high.V[hv[:, 2]])
    return p_near, t_near, dists, hv, bary


# ---------------------------------------------------------------------------
# 公開 API: transfer_weights
# ---------------------------------------------------------------------------

def _transfer_weights_impl(
    high: Part,
    low: Part,
    max_dist: float | None = None,
    *,
    limit_k: int = 4,
    min_weight: float = 1e-3,
    on_miss: str = "fallback",
    high_tree: Tree | None = None,
    stats_out: dict | None = None,
    near_cache=None,
) -> dict[str, np.ndarray]:
    _validate_part(high, "high", require_uv=False)
    _validate_part(low, "low", require_uv=False)
    md = _validate_positive_dist(max_dist, "max_dist")
    if isinstance(limit_k, bool) or not isinstance(limit_k, (int, np.integer)) or limit_k < 1 or limit_k > 16:
        raise ValueError(f"limit_k は 1〜16 の整数で指定してください: {limit_k!r}")
    limit_k = int(limit_k)
    if not np.isfinite(min_weight) or min_weight < 0.0 or min_weight >= 1.0:
        raise ValueError(f"min_weight は 0.0 以上 1.0 未満で指定してください: {min_weight!r}")
    if on_miss not in _MISS_WEIGHT_MODES:
        raise ValueError(f"on_miss は {_MISS_WEIGHT_MODES} のいずれかを指定してください: {on_miss!r}")
    if not high.W:
        if stats_out is not None:
            stats_out.update({"bones": 0, "miss_verts": 0, "max_dist_seen_m": 0.0, "sum_err_max": 0.0})
        return {}

    # np.stack 前に各骨ウェイトの 1D 形状・長さを検証し、明確な日本語 ValueError を送出
    bone_names = list(high.W.keys())
    n_hi = len(high.V)
    w_list: list[np.ndarray] = []
    for b in bone_names:
        w = np.asarray(high.W[b], dtype=np.float64)
        if w.ndim != 1 or w.shape[0] != n_hi:
            raise ValueError(
                f"high ({high.name}).W[{b!r}]: スキニングウェイトは長さ {n_hi} の1次元配列である必要があります（実際: shape={w.shape}）"
            )
        w_list.append(w)
    W_hi = np.maximum(np.stack(w_list, axis=0), 0.0)  # (B, n_hi)

    if near_cache is not None:
        _p_near, _t_near, dists, hv, bary = near_cache
    else:
        tree = high_tree if high_tree is not None else Tree(high.V, high.T)
        _p_near, _t_near, dists, hv, bary = _nearest_bary(high, low, tree)
    miss = (dists > md) if md is not None else np.zeros(len(low.V), dtype=bool)
    n_miss = int(miss.sum())
    if n_miss > 0 and on_miss == "raise":
        raise ValueError(
            f"{low.name}: {n_miss} 頂点が max_dist={md:.5f}m を超過しています（最大 {float(dists.max()):.5f}m）"
        )

    # 全骨をまとめて重心座標補間: (B, n_lo)
    W_lo = (
        W_hi[:, hv[:, 0]] * bary[:, 0][None, :]
        + W_hi[:, hv[:, 1]] * bary[:, 1][None, :]
        + W_hi[:, hv[:, 2]] * bary[:, 2][None, :]
    )

    if n_miss > 0 and on_miss == "zero":
        W_lo[:, miss] = 0.0

    # 上位 limit_k 制限（M06/M07 準拠）
    n_bones = len(bone_names)
    if n_bones > limit_k:
        idx_keep = np.argpartition(-W_lo, limit_k - 1, axis=0)[:limit_k]
        mask_k = np.zeros_like(W_lo, dtype=bool)
        mask_k[idx_keep, np.arange(len(low.V))[None, :]] = True
        W_lo = np.where(mask_k, W_lo, 0.0)

    # 微小重み除去（全滅しないように最大骨は残す）
    argmax_b = np.argmax(W_lo, axis=0)
    raw_sum = W_lo.sum(axis=0)
    W_lo = np.where(W_lo >= min_weight, W_lo, 0.0)
    s_after = W_lo.sum(axis=0)
    rescue = (s_after <= 1e-12) & (raw_sum > 1e-12)
    if rescue.any():
        W_lo[argmax_b[rescue], rescue] = 1.0
        s_after = W_lo.sum(axis=0)

    # 合計 1.0 へ厳密正規化
    valid_v = s_after > 1e-12
    W_lo[:, valid_v] /= s_after[None, valid_v]

    # もし valid_v が False の頂点が on_miss != "zero" で残っていたら最近頂点からコピー
    zero_v = ~valid_v
    if zero_v.any() and on_miss != "zero":
        # high の全頂点中、重み合計 > 0 の最近頂点を使う
        hi_valid = np.flatnonzero(W_hi.sum(axis=0) > 1e-12)
        if len(hi_valid):
            from scipy.spatial import cKDTree
            kd = cKDTree(high.V[hi_valid])
            _, nn = kd.query(low.V[zero_v])
            src = hi_valid[nn]
            w_fb = W_hi[:, src].copy()
            s_fb = np.maximum(w_fb.sum(axis=0), 1e-12)
            W_lo[:, zero_v] = w_fb / s_fb[None, :]
            valid_v[zero_v] = True

    out = {name: W_lo[i].copy() for i, name in enumerate(bone_names) if W_lo[i].any()}
    if stats_out is not None:
        final_sum = W_lo.sum(axis=0)
        err = float(np.abs(final_sum[valid_v] - 1.0).max()) if valid_v.any() else 0.0
        max_inf = int((W_lo > 0.0).sum(axis=0).max()) if len(low.V) else 0
        stats_out.update({
            "bones": len(out),
            "miss_verts": n_miss,
            "max_dist_seen_m": float(dists.max()) if len(dists) else 0.0,
            "mean_dist_m": float(dists.mean()) if len(dists) else 0.0,
            "max_influences": max_inf,
            "sum_err_max": err,
        })
    return out


def transfer_weights(
    high: Part,
    low: Part,
    max_dist: float | None = None,
    *,
    limit_k: int = 4,
    min_weight: float = 1e-3,
    on_miss: str = "fallback",
    high_tree: Tree | None = None,
    stats_out: dict | None = None,
) -> dict[str, np.ndarray]:
    """Tree.near による重心座標補間でスキニングウェイト（Part.W 形式）を転送する。

    - 影響骨数を上位 limit_k 本（既定 4：M06/M07・GPU 準拠）に制限し、
      min_weight 未満の微小値を削除した上で各頂点の合計を 1.0 に厳密正規化する。
    - on_miss:
        "fallback": max_dist 超過頂点も最近点ウェイトを安全に使用（GPU破綻防止）
        "raise"   : max_dist 超過頂点が 1 つでもあれば ValueError を送出
        "zero"    : max_dist 超過頂点は重み 0 とする
    """
    return _transfer_weights_impl(
        high,
        low,
        max_dist=max_dist,
        limit_k=limit_k,
        min_weight=min_weight,
        on_miss=on_miss,
        high_tree=high_tree,
        stats_out=stats_out,
        near_cache=None,
    )


# ---------------------------------------------------------------------------
# 公開 API: transfer_keys
# ---------------------------------------------------------------------------

def _transfer_keys_impl(
    high: Part,
    low: Part,
    max_dist: float | None = None,
    *,
    on_miss: str = "zero",
    high_tree: Tree | None = None,
    stats_out: dict | None = None,
    near_cache=None,
) -> dict[str, np.ndarray]:
    _validate_part(high, "high", require_uv=False)
    _validate_part(low, "low", require_uv=False)
    md = _validate_positive_dist(max_dist, "max_dist")
    if on_miss not in _MISS_KEY_MODES:
        raise ValueError(f"on_miss は {_MISS_KEY_MODES} のいずれかを指定してください: {on_miss!r}")
    if not high.keys:
        if stats_out is not None:
            stats_out.update({"keys": 0, "miss_verts": 0, "max_dist_seen_m": 0.0})
        return {}

    if near_cache is not None:
        _p_near, _t_near, dists, hv, bary = near_cache
    else:
        tree = high_tree if high_tree is not None else Tree(high.V, high.T)
        _p_near, _t_near, dists, hv, bary = _nearest_bary(high, low, tree)
    miss = (dists > md) if md is not None else np.zeros(len(low.V), dtype=bool)
    n_miss = int(miss.sum())
    if n_miss > 0 and on_miss == "raise":
        raise ValueError(
            f"{low.name}: {n_miss} 頂点が max_dist={md:.5f}m を超過しています（最大 {float(dists.max()):.5f}m）"
        )

    b0, b1, b2 = bary[:, 0:1], bary[:, 1:2], bary[:, 2:3]

    out: dict[str, np.ndarray] = {}
    for kname, delta in high.keys.items():
        d_hi = np.asarray(delta, dtype=np.float64)
        if d_hi.shape != (len(high.V), 3):
            raise ValueError(f"high ({high.name}).keys[{kname!r}]: 形状が ({len(high.V)}, 3) と一致しません")
        d_lo = d_hi[hv[:, 0]] * b0 + d_hi[hv[:, 1]] * b1 + d_hi[hv[:, 2]] * b2
        if n_miss > 0 and on_miss == "zero":
            d_lo[miss] = 0.0
        out[kname] = d_lo

    if stats_out is not None:
        stats_out.update({
            "keys": len(out),
            "miss_verts": n_miss,
            "max_dist_seen_m": float(dists.max()) if len(dists) else 0.0,
            "mean_dist_m": float(dists.mean()) if len(dists) else 0.0,
        })
    return out


def transfer_keys(
    high: Part,
    low: Part,
    max_dist: float | None = None,
    *,
    on_miss: str = "zero",
    high_tree: Tree | None = None,
    stats_out: dict | None = None,
) -> dict[str, np.ndarray]:
    """Tree.near による重心座標補間で表情モーフ／シェイプキー（デルタ配列）を転送する。

    - on_miss:
        "zero"    : max_dist 超過頂点のデルタを 0 とする（既定・誤変形防止）
        "fallback": max_dist 超過頂点も最近点補間値をそのまま使う
        "raise"   : max_dist 超過頂点が 1 つでもあれば ValueError を送出
    """
    return _transfer_keys_impl(
        high,
        low,
        max_dist=max_dist,
        on_miss=on_miss,
        high_tree=high_tree,
        stats_out=stats_out,
        near_cache=None,
    )


# ---------------------------------------------------------------------------
# 公開 API: transfer_all
# ---------------------------------------------------------------------------

def transfer_all(
    high: Part,
    low: Part,
    *,
    size: int = 512,
    max_dist: float | None = None,
    maps: tuple[str, ...] | list[str] = VALID_MAPS,
    ao_samples: int = 16,
    ao_radius: float | None = None,
    pad: int = 4,
    transfer_w: bool = True,
    transfer_k: bool = True,
    limit_k: int = 4,
    on_miss_weights: str = "fallback",
    on_miss_keys: str = "zero",
    **bake_kw,
) -> dict:
    """マップベイク・Material 変換・スキニングウェイト転送・表情キー転送を一括実行する。

    元オブジェクト `low` は変更せず、新しい `Part` を戻り値の `"part"` に格納して返す。
    """
    _validate_part(high, "high", require_uv=False)
    _validate_part(low, "low", require_uv=True)
    md = _validate_positive_dist(max_dist, "max_dist")
    tree = Tree(high.V, high.T)

    baked = bake_maps(
        high,
        low,
        size=size,
        max_dist=md,
        maps=maps,
        ao_samples=ao_samples,
        ao_radius=ao_radius,
        pad=pad,
        high_tree=tree,
        **bake_kw,
    )

    low_base_mat = low.mats[0] if low.mats else Material(f"{low.name}.Mat", role="world")
    new_mat = to_material(low_base_mat, baked)

    w_stats: dict = {}
    k_stats: dict = {}
    need_near = (transfer_w and bool(high.W)) or (transfer_k and bool(high.keys))
    near_cache = _nearest_bary(high, low, tree) if need_near else None
    weights = _transfer_weights_impl(
        high,
        low,
        max_dist=md,
        limit_k=limit_k,
        on_miss=on_miss_weights,
        high_tree=tree,
        stats_out=w_stats,
        near_cache=near_cache,
    ) if transfer_w else {}
    keys = _transfer_keys_impl(
        high,
        low,
        max_dist=md,
        on_miss=on_miss_keys,
        high_tree=tree,
        stats_out=k_stats,
        near_cache=near_cache,
    ) if transfer_k else {}

    new_part = Part(
        name=f"{low.name}_baked",
        V=low.V.copy(),
        T=low.T.copy(),
        mats=[new_mat],
        mat=np.zeros(len(low.T), dtype=int),
        uv=low.uv.copy() if low.uv is not None else None,
        col=None if "albedo" in baked else (low.col.copy() if low.col is not None else None),
        ink=low.ink.copy() if low.ink is not None else None,
        ridge=low.ridge.copy() if low.ridge is not None else None,
        W=weights if transfer_w else {k: v.copy() for k, v in low.W.items()},
        keys=keys if transfer_k else {k: v.copy() for k, v in low.keys.items()},
        weld=low.weld.copy() if low.weld is not None else None,
        N=low.N.copy() if low.N is not None else None,
        wind=low.wind.copy() if low.wind is not None else None,
        Nk=low.Nk.copy() if low.Nk is not None else None,
        quads=None if low.quads is None else (low.quads.copy() if isinstance(low.quads, np.ndarray) else [list(f) for f in low.quads]),
        solid_xyz=low.solid_xyz.copy() if low.solid_xyz is not None else None,
    )

    return {
        "part": new_part,
        "material": new_mat,
        "maps": baked,
        "weights": weights,
        "keys": keys,
        "stats": {
            "bake": baked["stats"],
            "weights": w_stats,
            "keys": k_stats,
        },
    }
