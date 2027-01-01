# Copyright (c) 2026 Lida
"""画素から、写っている面・部品・骨重みを手前から最大5枚逆引きするツール（D26）。

使い方:
    python -m halo.pick projects/sample --shot 跳ぶ --t 1.2 --yaw 65 --follow head --at 0.52,0.61
    python -m halo.pick 図.json --at 0.52,0.61

Python API:
    from halo.pick import pick, pick_from_json, cmd_pick, clear_cache

機能:
- 表情・base.drive(D) 姿勢補正・骨スキニング・揺れを掛けた後の世界座標メッシュで Tree.ray を実行
- halo/core/render.py の view/proj と厳密一致する光線（透視・平行両対応）
- 手前から最大5枚を貫通取得（各ヒットで t_hit + eps へ進める／同面再ヒット除外／片面裏カリング対応）
- 返却項目: part, material, role(m.kind), face, side("表"/"裏"), distance(m), rest_pos, weights, color, is_ink
- 輪郭線検出: 描画画素が線色かつ外形/部品境界近傍なら "線"（source_part 添え）
- 背景判定: 何にも当たらなければ "背景" と最寄り外形までの画素数 nearest_edge_px
- D25 共通カメラJSON（<out>.json）からのパネル自動特定 pick_from_json(json_path, at)
"""
from __future__ import annotations

import argparse
from collections import OrderedDict
import copy
import json
import math
from pathlib import Path
import sys
import time
import numpy as np
from scipy.ndimage import distance_transform_edt

from . import film, spec as S
from .core.geom import ROOT, Material, Part, Tree, lin, unit
from .core.render import Renderer, look_at, orbit, perspective

EPS_ADVANCE = 1e-6      # 次光線を前へ進める距離（m）。1µm で重ね布（>=0.1mm）を飛ばさない
DEFAULT_MAX_HITS = 5
MAX_RAY_SKIPS = 96      # 片面カリングや同面再ヒット除外を含む最大ループ回数
INK_BASE_LIN = np.array([0.035, 0.018, 0.030], dtype=np.float64)

_STAGE_CACHE: OrderedDict = OrderedDict()
_PLAN_CACHE: OrderedDict = OrderedDict()
_FRAME_CACHE: OrderedDict = OrderedDict()
_VIEW_CACHE: OrderedDict = OrderedDict()
_IMAGE_CACHE: OrderedDict = OrderedDict()
_ID_RENDERER: Renderer | None = None

_MAX_STAGE_CACHE = 4
_MAX_PLAN_CACHE = 8
_MAX_FRAME_CACHE = 16
_MAX_VIEW_CACHE = 24
_MAX_IMAGE_CACHE = 8


def clear_cache():
    """キャッシュを空にする（メモリ解放・テスト時の再構築用）。"""
    global _ID_RENDERER
    _STAGE_CACHE.clear()
    _PLAN_CACHE.clear()
    _FRAME_CACHE.clear()
    _VIEW_CACHE.clear()
    _IMAGE_CACHE.clear()
    _ID_RENDERER = None


def _lru_put(cache: OrderedDict, key, value, max_items: int):
    cache[key] = value
    cache.move_to_end(key)
    while len(cache) > max_items:
        cache.popitem(last=False)


def _get_id_renderer() -> Renderer:
    """部品ID・外形補助描画用の専用 Renderer（Stage.R のシーンを汚さない）。"""
    global _ID_RENDERER
    if _ID_RENDERER is None:
        _ID_RENDERER = Renderer()
    return _ID_RENDERER


# ------------------------------------------------------------ 色・座標ユーティリティ
def _lin_to_srgb01(c):
    c = np.clip(np.asarray(c, dtype=np.float64), 0.0, 1.0)
    return np.where(c <= 0.0031308, c * 12.92, 1.055 * np.power(np.maximum(c, 0.0), 1.0 / 2.4) - 0.055)


def _srgb_to_lin01(c):
    c = np.clip(np.asarray(c, dtype=np.float64), 0.0, 1.0)
    return np.where(c <= 0.04045, c / 12.92, np.power((c + 0.055) / 1.055, 2.4))


def _lin_to_rgb8(c):
    return np.clip(np.round(_lin_to_srgb01(c) * 255.0), 0, 255).astype(np.uint8)


def _rgb8_to_hex(rgb):
    r, g, b = int(rgb[0]), int(rgb[1]), int(rgb[2])
    return f"#{r:02x}{g:02x}{b:02x}"


def _iris_lin(lum, iris_a, iris_b):
    """shaders.hlsl の iris() と同一の色計算。"""
    a = np.asarray(iris_a, dtype=np.float64)
    b = np.asarray(iris_b, dtype=np.float64)
    if lum < 0.12:
        t = np.clip((lum - 0.015) / 0.105, 0.0, 1.0)
        return a * 0.06 * (1.0 - t) + a * 0.45 * t
    if lum < 0.34:
        t = (lum - 0.12) / 0.22
        return a * 0.45 * (1.0 - t) + a * t
    if lum < 0.66:
        t = (lum - 0.34) / 0.32
        return a * (1.0 - t) + b * t
    t = np.clip((lum - 0.66) / 0.29, 0.0, 1.0)
    return b * (1.0 - t) + 1.0 * t


def _sample_tex_bilinear(tex: np.ndarray, uv):
    """D3D11 サンプラ s0（WRAP・線形補間）相当の画像サンプリング（線形RGBを返す）。"""
    h, w = tex.shape[:2]
    u = float(uv[0]) % 1.0
    v = float(uv[1]) % 1.0
    x = u * w - 0.5
    y = v * h - 0.5
    x0 = int(math.floor(x))
    y0 = int(math.floor(y))
    fx = x - x0
    fy = y - y0
    ix0, ix1 = x0 % w, (x0 + 1) % w
    iy0, iy1 = y0 % h, (y0 + 1) % h
    c00 = _srgb_to_lin01(tex[iy0, ix0, :3].astype(np.float64) / 255.0)
    c10 = _srgb_to_lin01(tex[iy0, ix1, :3].astype(np.float64) / 255.0)
    c01 = _srgb_to_lin01(tex[iy1, ix0, :3].astype(np.float64) / 255.0)
    c11 = _srgb_to_lin01(tex[iy1, ix1, :3].astype(np.float64) / 255.0)
    c0 = c00 * (1.0 - fx) + c10 * fx
    c1 = c01 * (1.0 - fx) + c11 * fx
    return c0 * (1.0 - fy) + c1 * fy


def _sample_color(mat: Material, uv, vcol):
    """材質色・テクスチャ・瞳・頂点色から線形RGBとsRGBを返す。"""
    base = np.asarray(mat.color[:3], dtype=np.float64)
    source = "material"
    c_lin = base.copy()
    if mat.texture is not None:
        tex_lin = _sample_tex_bilinear(np.asarray(mat.texture), uv)
        if mat.iris is not None:
            lum = float(tex_lin @ np.array([0.2126, 0.7152, 0.0722]))
            c_lin = _iris_lin(lum, mat.iris[0], mat.iris[1])
            source = "iris"
        else:
            c_lin = tex_lin * base
            source = "texture"
    if mat.vcol and vcol is not None:
        c_lin = c_lin * np.asarray(vcol, dtype=np.float64)
        source = f"{source}+vcol" if source != "material" else "vcol"
    rgb8 = _lin_to_rgb8(c_lin)
    return {
        "rgb": [int(rgb8[0]), int(rgb8[1]), int(rgb8[2])],
        "hex": _rgb8_to_hex(rgb8),
        "linear": [round(float(x), 5) for x in c_lin],
        "material_rgb": [int(x) for x in _lin_to_rgb8(base)],
        "source": source,
    }


def _expected_ink_rgb8(mat: Material, vcol=None, sky_horizon=None, dist=0.0, haze=0.0):
    """shaders.hlsl の PSInk() と同じ線色（sRGB uint8）。"""
    c = INK_BASE_LIN.copy()
    if mat.vcol and vcol is not None:
        c = c * 0.3 + np.asarray(vcol, dtype=np.float64) * 0.10 * 0.7
    else:
        c = c * 0.4 + np.asarray(mat.color[:3], dtype=np.float64) * 0.10 * 0.6
    if getattr(mat, "world", False) and sky_horizon is not None and haze > 0.0:
        z = math.exp(-dist * haze / 110.0)
        hz = lin(sky_horizon) if isinstance(sky_horizon, str) else np.asarray(sky_horizon, dtype=np.float64)
        c = hz * (1.0 - z) + c * z
    return _lin_to_rgb8(c)


def _part_role(mat: Material) -> str:
    return str(getattr(mat, "kind", None) or mat.role)


def _match_only(part_name: str, only) -> bool:
    """D25 --only フィルタ。完全一致または部分一致。"""
    if not only:
        return True
    if isinstance(only, str):
        only = [s.strip() for s in only.split(",") if s.strip()]
    if not only:
        return True
    return any(part_name == tok or tok in part_name for tok in only)


def _parse_at(at):
    """'0.52,0.61' / (u, v) / [px, py] を (float, float) へ変換。"""
    if isinstance(at, str):
        parts = [p.strip() for p in at.split(",") if p.strip()]
        if len(parts) != 2:
            raise ValueError(f"--at は 'u,v' の2値で指定してください: {at!r}")
        return float(parts[0]), float(parts[1])
    if len(at) != 2:
        raise ValueError(f"at は長さ2の座標が必要です: {at!r}")
    return float(at[0]), float(at[1])


def _resolve_pixel(at, width: int, height: int, coord: str = "auto"):
    """(u, v) または画素座標を (ix, iy, fx, fy, u, v) に変換。
    coord='auto': 0<=x<=1 かつ 0<=y<=1 なら正規化座標、それ以外は画素座標。"""
    ax, ay = _parse_at(at)
    if coord == "auto":
        is_norm = (0.0 <= ax <= 1.0) and (0.0 <= ay <= 1.0)
    elif coord == "norm":
        is_norm = True
    elif coord == "px":
        is_norm = False
    else:
        raise ValueError(f"coord は 'auto'|'norm'|'px' のいずれかです: {coord!r}")

    if is_norm:
        u, v = ax, ay
        fx = float(np.clip(u * width, 0.0, width - 1e-6))
        fy = float(np.clip(v * height, 0.0, height - 1e-6))
    else:
        fx = float(np.clip(ax, 0.0, width - 1e-6))
        fy = float(np.clip(ay, 0.0, height - 1e-6))
        u = (int(fx) + 0.5) / width
        v = (int(fy) + 0.5) / height
    ix = int(np.clip(math.floor(fx), 0, width - 1))
    iy = int(np.clip(math.floor(fy), 0, height - 1))
    return ix, iy, fx, fy, float(u), float(v)


def _pixel_ray(view: np.ndarray, proj: np.ndarray, width: int, height: int, ix: int, iy: int):
    """halo/core/render.py の view/proj と厳密一致する光線 (origin, direction, eye, is_ortho)。
    D3D11 の画素中心 (ix + 0.5, iy + 0.5) を逆投影する。"""
    view = np.asarray(view, dtype=np.float64)
    proj = np.asarray(proj, dtype=np.float64)
    VP = proj @ view
    IVP = np.linalg.inv(VP)
    ndc_x = (ix + 0.5) / float(width) * 2.0 - 1.0
    ndc_y = 1.0 - (iy + 0.5) / float(height) * 2.0
    p0 = IVP @ np.array([ndc_x, ndc_y, 0.0, 1.0], dtype=np.float64)
    p1 = IVP @ np.array([ndc_x, ndc_y, 1.0, 1.0], dtype=np.float64)
    p0 = p0[:3] / p0[3]
    p1 = p1[:3] / p1[3]
    direction = unit(p1 - p0)
    eye = -view[:3, :3].T @ view[:3, 3]
    is_ortho = abs(float(proj[3, 2])) < 1e-12
    return p0, direction, eye, is_ortho


def _barycentric(p, a, b, c):
    """三角形 (a, b, c) 上の点 p の重心座標 (b0, b1, b2)。"""
    v0 = b - a
    v1 = c - a
    v2 = p - a
    d00 = float(np.dot(v0, v0))
    d01 = float(np.dot(v0, v1))
    d11 = float(np.dot(v1, v1))
    d20 = float(np.dot(v2, v0))
    d21 = float(np.dot(v2, v1))
    denom = d00 * d11 - d01 * d01
    if abs(denom) < 1e-20:
        return 1.0, 0.0, 0.0
    v = (d11 * d20 - d01 * d21) / denom
    w = (d00 * d21 - d01 * d20) / denom
    u = 1.0 - v - w
    u = max(0.0, u)
    v = max(0.0, v)
    w = max(0.0, w)
    s = u + v + w
    if s <= 1e-20:
        return 1.0, 0.0, 0.0
    return u / s, v / s, w / s


def _skin_part_vertices(part: Part, V_rest: np.ndarray, bones_map: dict, bone_M: np.ndarray | None):
    """shaders.hlsl の skin() および Renderer.add() と一致する頂点スキニング。
    戻り値: (world_V float64, top4_names, top4_w float64, top4_j int32)"""
    n = len(V_rest)
    if not part.W or bone_M is None or not bones_map:
        return V_rest.astype(np.float64, copy=True), [], None, None

    from .modeling.weights import output_skin
    j4,w4 = output_skin(part,bones_map)
    j4 = j4.astype(np.int32,copy=False)
    used = set(j4[w4>0])
    if not used:
        return V_rest.astype(np.float64, copy=True), [], None, None
    names = [k for k in part.W if bones_map.get(k) in used]

    M = np.asarray(bone_M, dtype=np.float32)
    p32 = V_rest.astype(np.float32)
    w_sum = w4.sum(axis=1)
    active = w_sum >= 0.001
    out = p32.astype(np.float64, copy=True)
    if active.any():
        pa = p32[active]
        wa = w4[active].astype(np.float32)
        ja = j4[active]
        # float32 で GPU skin() と同精度に合わせる
        Ma = M[ja]  # (na, 4, 3, 4)
        q = np.einsum("vkij,vj->vki", Ma[:, :, :, :3], pa) + Ma[:, :, :, 3]
        blended = (q * wa[:, :, None]).sum(axis=1) / w_sum[active, None].astype(np.float32)
        out[active] = blended.astype(np.float64)
    return out, names, w4, j4


def _encode_part_id_lin(idx: int):
    """部品番号 (0..510) を 8段階 RGB（sRGB 間隔約36/255）に符号化。0番は (0,0,1) 以降を使用。"""
    code = idx + 1  # 0=(0,0,0) は未使用・予約、(7,7,7)=白は背景
    if code >= 511:
        raise ValueError(f"部品数が ID 符号化上限 (510) を超えました: {idx}")
    r = code % 8
    g = (code // 8) % 8
    b = (code // 64) % 8
    srgb = np.array([r, g, b], dtype=np.float64) / 7.0
    return tuple(float(x) for x in _srgb_to_lin01(srgb))


def _part_id_palette_rgb8(num_parts: int) -> np.ndarray:
    """部品番号 0..num_parts-1 に対応する sRGB uint8 パレット (num_parts, 3)。"""
    codes = np.arange(1, num_parts + 1, dtype=np.int32)
    r = codes % 8
    g = (codes // 8) % 8
    b = (codes // 64) % 8
    return np.rint(np.stack([r, g, b], axis=-1) * (255.0 / 7.0)).astype(np.uint8)


def _decode_part_id_img(img: np.ndarray, num_parts: int) -> np.ndarray:
    """ID色分け描画 (H, W, 3) uint8 → part_idx (H, W) int32（背景・MSAA混色縁は -1）。"""
    q = np.rint(img.astype(np.float32) * (7.0 / 255.0)).astype(np.int32)
    q = np.clip(q, 0, 7)
    code = q[..., 0] + q[..., 1] * 8 + q[..., 2] * 64
    idx = code - 1
    valid = (code >= 1) & (idx < num_parts)
    # MSAA/dither による混色を弾く（符号化 RGB から各成分 ±6 以内のみ受理）
    if num_parts > 0 and valid.any():
        pal = _part_id_palette_rgb8(num_parts).astype(np.int16)
        safe_idx = np.clip(idx, 0, num_parts - 1)
        expected = pal[safe_idx]
        diff = np.abs(img.astype(np.int16) - expected).max(axis=-1)
        valid &= (diff <= 6)
    return np.where(valid, idx, -1).astype(np.int32)


# ------------------------------------------------------------ 組み立て済みフレーム
class PickFrame:
    """1フレーム分の世界座標メッシュ・BVH Tree・部品メタ情報・外形キャッシュ。"""

    def __init__(self, *, base=None, world=None, bone_M=None, shape_weights=None,
                 only=None, sky=None, look=None, t=0.0, lamps=(), dim=(1, 1, 1),
                 world_dim=(1, 1, 1), ground=None, head=(0, 0, 1.5), focus=(0, 0, 0.8),
                 radius=1.6, frame_key=None):
        self.key = frame_key
        self.base = base
        self.world = world
        self.bone_M = bone_M
        self.shape_weights = dict(shape_weights or {})
        self.only = list(only) if only else None
        self.sky = sky or S.normalize({})["world"]["sky"]
        self.look = look or S.normalize({})["look"]
        self.t = float(t)
        self.lamps = lamps
        self.dim = dim
        self.world_dim = world_dim
        self.ground = ground
        self.head = head
        self.focus = focus
        self.radius = radius

        # 結合メッシュ配列
        world_Vs, rest_Vs, uvs, cols = [], [], [], []
        Ts, tri_parts, tri_locals, tri_mats = [], [], [], []
        self.parts: list[Part] = []
        self.part_names: list[str] = []
        self.part_mats: list[list[Material]] = []
        self.part_voffset: list[int] = []
        self.part_weights: list[tuple[list[str], np.ndarray | None, np.ndarray | None]] = []
        self.part_bones_inv: list[dict[int, str]] = []
        self.part_rest_V: list[np.ndarray] = []

        # world.update(t) による動的座標の事前取得
        world_updates = {}
        if world is not None:
            world_updates = world.update(self.t) or {}

        bones_map = base.rig.i if base is not None else {}
        inv_bones = {v: k for k, v in bones_map.items()}

        sources: list[tuple[Part, bool]] = []
        if base is not None:
            for p in base.parts.values():
                if _match_only(p.name, self.only):
                    sources.append((p, True))
        if world is not None:
            for p in world.parts:
                if _match_only(p.name, self.only):
                    sources.append((p, False))

        v_off = 0
        for p, is_char in sources:
            if len(p.T) == 0 or len(p.V) == 0:
                continue
            vis_mask = np.array([bool(p.mats[int(mi)].visible) for mi in p.mat], dtype=bool)
            if not vis_mask.any():
                continue

            V_rest = np.asarray(p.V, dtype=np.float64)
            if is_char:
                V_shaped = V_rest.copy()
                if p.keys and self.shape_weights:
                    for k, val in self.shape_weights.items():
                        if k in p.keys and abs(val) > 1e-4:
                            V_shaped += np.asarray(p.keys[k], dtype=np.float64) * float(val)
                V_world, w_names, w4, j4 = _skin_part_vertices(p, V_shaped, bones_map, bone_M)
            else:
                V_dyn = world_updates.get(p.name)
                V_world = np.asarray(V_dyn if V_dyn is not None else p.V, dtype=np.float64)
                w_names, w4, j4 = [], None, None

            vis_idx = np.flatnonzero(vis_mask).astype(np.int32)
            T_vis = np.asarray(p.T[vis_idx], dtype=np.int32) + v_off
            mat_vis = np.asarray(p.mat[vis_idx], dtype=np.int32)

            p_idx = len(self.parts)
            self.parts.append(p)
            self.part_names.append(p.name)
            self.part_mats.append(p.mats)
            self.part_voffset.append(v_off)
            self.part_weights.append((w_names, w4, j4))
            self.part_bones_inv.append(inv_bones)
            self.part_rest_V.append(V_rest)

            nv = len(V_world)
            world_Vs.append(V_world)
            rest_Vs.append(V_rest)
            uvs.append(np.asarray(p.uv, dtype=np.float64) if p.uv is not None else np.zeros((nv, 2), dtype=np.float64))
            cols.append(np.asarray(p.col[:, :3], dtype=np.float64) if p.col is not None else np.ones((nv, 3), dtype=np.float64))

            Ts.append(T_vis)
            tri_parts.append(np.full(len(vis_idx), p_idx, dtype=np.int32))
            tri_locals.append(vis_idx)
            tri_mats.append(mat_vis)
            v_off += nv

        if Ts:
            self.world_V = np.concatenate(world_Vs, axis=0)
            self.rest_V = np.concatenate(rest_Vs, axis=0)
            self.uv = np.concatenate(uvs, axis=0)
            self.col = np.concatenate(cols, axis=0)
            self.T = np.concatenate(Ts, axis=0)
            self.tri_part = np.concatenate(tri_parts, axis=0)
            self.tri_local = np.concatenate(tri_locals, axis=0)
            self.tri_mat = np.concatenate(tri_mats, axis=0)
            self.tree = Tree(self.world_V, self.T)
        else:
            self.world_V = np.zeros((0, 3), dtype=np.float64)
            self.rest_V = np.zeros((0, 3), dtype=np.float64)
            self.uv = np.zeros((0, 2), dtype=np.float64)
            self.col = np.ones((0, 3), dtype=np.float64)
            self.T = np.zeros((0, 3), dtype=np.int32)
            self.tri_part = np.zeros((0,), dtype=np.int32)
            self.tri_local = np.zeros((0,), dtype=np.int32)
            self.tri_mat = np.zeros((0,), dtype=np.int32)
            self.tree = None

        self._id_uploaded = False
        self._id_scene_key = None

    def _ensure_id_scene(self, R: Renderer):
        """ID描画用 Renderer に現在の世界座標メッシュを登録する。"""
        R.clear()
        for p_idx, p in enumerate(self.parts):
            v0 = self.part_voffset[p_idx]
            nv = len(self.part_rest_V[p_idx])
            V_w = self.world_V[v0:v0 + nv].astype(np.float32)
            # 材質の片面/両面・表示有無を保持し、flat + ink=0 + shadow=False で符号化色を描画
            enc_col = _encode_part_id_lin(p_idx)
            id_mats = [
                Material(
                    f"__id_{p_idx}_{mi}", enc_col, "flat",
                    visible=m.visible, double=m.double, ink=0.0, shadow=False, alpha=1.0
                )
                for mi, m in enumerate(p.mats)
            ]
            qp = Part(f"__id_{p_idx}", V_w, p.T, id_mats, p.mat, ink=np.zeros(nv, np.float32))
            R.add(qp, skip_weld=True)

    def _view_data(self, view: np.ndarray, proj: np.ndarray, size: tuple[int, int],
                   look: dict | None = None, render_color: bool = False, ext_image: np.ndarray | None = None):
        """指定カメラに対する IDマップ・外形距離場・（必要なら）カラー画像を取得・キャッシュ。"""
        W, H = int(size[0]), int(size[1])
        lk = dict(self.look if look is None else look)
        v_arr = np.ascontiguousarray(view, dtype=np.float32)
        p_arr = np.ascontiguousarray(proj, dtype=np.float32)
        lk_key = (lk.get("preset", "toon"), round(float(lk.get("outline_mm", 0.0)), 4),
                  round(float(lk.get("shade_depth", 0.55)), 4), round(float(lk.get("shade_soft", 0.03)), 4))
        key = (id(self), self.key, v_arr.tobytes(), p_arr.tobytes(), (W, H), lk_key)
        cached = _VIEW_CACHE.get(key)
        if cached is not None:
            _VIEW_CACHE.move_to_end(key)
            if ext_image is not None or not render_color or cached["rgb"] is not None:
                return cached

        # 部品 ID マップと外形距離場
        if not self.parts:
            id_map = np.full((H, W), -1, dtype=np.int32)
            dist_to_fg = np.full((H, W), np.inf, dtype=np.float64)
            nearest_fg_yx = None
            dist_to_bg = np.zeros((H, W), dtype=np.float64)
            part_edge = np.zeros((H, W), dtype=bool)
        else:
            R = _get_id_renderer()
            self._ensure_id_scene(R)
            sky_id = dict(self.sky, clouds=0.0, stars=0.0, haze=0.0, sun_power=0.0, top="#ffffff", horizon="#ffffff")
            lk_id = dict(S.normalize({})["look"], preset="toon", bloom=0.0, outline_mm=0.0, saturation=1.0)
            id_img = R.frame(v_arr.astype(float), p_arr.astype(float), sky_id, lk_id, (W, H), ss=1, vignette=0.0)
            id_map = _decode_part_id_img(id_img, len(self.part_names))
            fg = id_map >= 0
            if fg.any():
                dist_to_fg, nearest_fg_yx = distance_transform_edt(~fg, return_indices=True)
                dist_to_bg = distance_transform_edt(fg)
                # 部品境界マスク（4近傍で別部品または背景）
                part_edge = np.zeros((H, W), dtype=bool)
                part_edge[:-1, :] |= (id_map[:-1, :] != id_map[1:, :])
                part_edge[1:, :] |= (id_map[:-1, :] != id_map[1:, :])
                part_edge[:, :-1] |= (id_map[:, :-1] != id_map[:, 1:])
                part_edge[:, 1:] |= (id_map[:, :-1] != id_map[:, 1:])
            else:
                dist_to_fg = np.full((H, W), np.inf, dtype=np.float64)
                nearest_fg_yx = None
                dist_to_bg = np.zeros((H, W), dtype=np.float64)
                part_edge = np.zeros((H, W), dtype=bool)

        rgb = None
        if cached is not None and cached["rgb"] is not None:
            rgb = cached["rgb"]
        elif render_color and ext_image is None and self.parts:
            rgb = self.render_rgb(v_arr.astype(float), p_arr.astype(float), (W, H), lk)

        data = {
            "id_map": id_map,
            "dist_to_fg": dist_to_fg,
            "nearest_fg_yx": nearest_fg_yx,
            "dist_to_bg": dist_to_bg,
            "part_edge": part_edge,
            "rgb": rgb,
        }
        _lru_put(_VIEW_CACHE, key, data, _MAX_VIEW_CACHE)
        return data

    def render_rgb(self, view: np.ndarray, proj: np.ndarray, size: tuple[int, int], look: dict | None = None) -> np.ndarray:
        """現在の組み立て済みフレームを指定カメラで通常描画する（確認図・線判定用）。"""
        R = _get_id_renderer()
        R.clear()
        for p_idx, p in enumerate(self.parts):
            v0 = self.part_voffset[p_idx]
            nv = len(self.part_rest_V[p_idx])
            V_w = self.world_V[v0:v0 + nv].astype(np.float32)
            # 世界座標へ変換済みなので W は空で登録
            qp = Part(
                f"__rgb_{p_idx}", V_w, p.T, p.mats, p.mat,
                uv=p.uv, col=p.col, ink=p.ink, ridge=p.ridge, N=None,
            )
            R.add(qp, skip_weld=False)
        lk = self.look if look is None else look
        return R.frame(
            np.asarray(view, float), np.asarray(proj, float), self.sky, lk,
            (int(size[0]), int(size[1])), head=self.head, focus=self.focus,
            radius=self.radius, time=self.t, lamps=self.lamps,
            dim=self.dim, world_dim=self.world_dim, ground=self.ground,
        )

    def _interpolate_weights(self, p_idx: int, v0_l: int, v1_l: int, v2_l: int, b0: float, b1: float, b2: float) -> dict[str, float]:
        names, w4, j4 = self.part_weights[p_idx]
        if w4 is None or j4 is None or not names:
            return {}
        inv = self.part_bones_inv[p_idx]
        acc: dict[str, float] = {}
        for vi, bw in ((v0_l, b0), (v1_l, b1), (v2_l, b2)):
            if bw <= 0.0:
                continue
            for slot in range(4):
                wv = float(w4[vi, slot])
                if wv <= 1e-6:
                    continue
                bname = inv.get(int(j4[vi, slot]))
                if bname is not None:
                    acc[bname] = acc.get(bname, 0.0) + wv * bw
        pruned = {k: round(v, 5) for k, v in acc.items() if v > 1e-4}
        return dict(sorted(pruned.items(), key=lambda kv: -kv[1]))

    def trace_layers(self, origin: np.ndarray, direction: np.ndarray, eye: np.ndarray,
                     is_ortho: bool, max_hits: int = DEFAULT_MAX_HITS,
                     include_culled: bool = False, maxd: float = 1e6) -> list[dict]:
        """光線に沿って手前から最大 max_hits 枚を貫通取得する。"""
        if self.tree is None or max_hits <= 0:
            return []
        hits: list[dict] = []
        seen_faces: set[int] = set()
        cur_o = np.asarray(origin, dtype=np.float64).copy()
        D = unit(np.asarray(direction, dtype=np.float64))
        t_acc = 0.0
        sky_hz = self.sky.get("horizon")
        haze = float(self.sky.get("haze", 0.0))

        for _ in range(MAX_RAY_SKIPS):
            if len(hits) >= max_hits:
                break
            rem = maxd - t_acc
            if rem <= EPS_ADVANCE:
                break
            d_hit, tri_g = self.tree.ray(cur_o[None], D[None], maxd=rem)
            th = float(d_hit[0])
            tg = int(tri_g[0])
            if tg < 0 or not math.isfinite(th):
                break

            t_world = t_acc + th
            step = max(EPS_ADVANCE, 1e-6 * max(t_world, 1.0))
            cur_o = cur_o + D * (th + step)
            t_acc += th + step

            if tg in seen_faces:
                continue
            seen_faces.add(tg)

            p_idx = int(self.tri_part[tg])
            f_local = int(self.tri_local[tg])
            m_idx = int(self.tri_mat[tg])
            mat = self.part_mats[p_idx][m_idx]

            i0, i1, i2 = int(self.T[tg, 0]), int(self.T[tg, 1]), int(self.T[tg, 2])
            a, b, c = self.world_V[i0], self.world_V[i1], self.world_V[i2]
            n_w = np.cross(b - a, c - a)
            # D3D11 FrontCounterClockwise=TRUE（右手座標）: dot(n, D) < 0 が表
            front = float(np.dot(n_w, D)) < 0.0
            if not front and not mat.double and not include_culled:
                continue

            hit_pos = origin + D * t_world
            b0, b1, b2 = _barycentric(hit_pos, a, b, c)
            rest_pos = self.rest_V[i0] * b0 + self.rest_V[i1] * b1 + self.rest_V[i2] * b2
            uv = self.uv[i0] * b0 + self.uv[i1] * b1 + self.uv[i2] * b2
            vcol = self.col[i0] * b0 + self.col[i1] * b1 + self.col[i2] * b2

            v_off = self.part_voffset[p_idx]
            weights = self._interpolate_weights(p_idx, i0 - v_off, i1 - v_off, i2 - v_off, b0, b1, b2)
            color = _sample_color(mat, uv, vcol)
            dist = float(t_world) if is_ortho else float(np.linalg.norm(hit_pos - eye))
            ink_rgb = _expected_ink_rgb8(mat, vcol, sky_hz, dist, haze)

            hits.append({
                "part": self.part_names[p_idx],
                "material": mat.name,
                "role": _part_role(mat),
                "face": f_local,
                "side": "表" if front else "裏",
                "distance": round(dist, 6),
                "world_pos": [round(float(x), 6) for x in hit_pos],
                "rest_pos": [round(float(x), 6) for x in rest_pos],
                "bary": [round(float(b0), 5), round(float(b1), 5), round(float(b2), 5)],
                "weights": weights,
                "color": color,
                "is_ink": False,
                "alpha": round(float(mat.alpha), 4),
                "_ink_rgb": [int(ink_rgb[0]), int(ink_rgb[1]), int(ink_rgb[2])],
                "_part_idx": p_idx,
                "_mat_ink": float(mat.ink),
            })

        return hits

    def _is_ink_pixel(self, px_rgb, expected_ink_rgb, tol=48.0, max_luma=115.0) -> bool:
        """描画画素が PSInk() の線色に近いか判定。"""
        p = np.asarray(px_rgb[:3], dtype=np.float64)
        e = np.asarray(expected_ink_rgb[:3], dtype=np.float64)
        luma = float(p @ np.array([0.2126, 0.7152, 0.0722]))
        if luma > max_luma:
            return False
        return float(np.linalg.norm(p - e)) <= tol

    def _is_blended_ink_pixel(self, px_rgb, expected_ink_rgb, bg_rgb,
                              min_t=0.25, max_perp=38.0) -> bool:
        """サブピクセルの輪郭線が背景・隣接色と AA ブレンドされた画素も含めて判定。
        px ≈ t * ink + (1 - t) * bg かつ t >= min_t（背景より明確に線色へ寄っている）。"""
        p = np.asarray(px_rgb[:3], dtype=np.float64)
        ink = np.asarray(expected_ink_rgb[:3], dtype=np.float64)
        bg = np.asarray(bg_rgb[:3], dtype=np.float64)
        d = ink - bg
        dd = float(np.dot(d, d))
        if dd < 400.0:
            return self._is_ink_pixel(p, ink)
        t = float(np.dot(p - bg, d) / dd)
        if t < min_t or t > 1.25:
            return False
        proj = bg + np.clip(t, 0.0, 1.0) * d
        perp = float(np.linalg.norm(p - proj))
        return perp <= max_perp

    def _local_bg_rgb(self, img: np.ndarray, vd: dict, ix: int, iy: int):
        """外形から少し離れた背景画素（距離 4〜10px）の中央値 RGB を推定。"""
        H, W = img.shape[:2]
        y0, y1 = max(0, iy - 10), min(H, iy + 11)
        x0, x1 = max(0, ix - 10), min(W, ix + 11)
        d_sub = vd["dist_to_fg"][y0:y1, x0:x1]
        bg_mask = d_sub >= 4.0
        if not bg_mask.any():
            return None
        return np.median(img[y0:y1, x0:x1][bg_mask, :3].astype(np.float64), axis=0)

    def pick_ray(self, view: np.ndarray, proj: np.ndarray, size: tuple[int, int],
                 at, *, coord: str = "auto", max_hits: int = DEFAULT_MAX_HITS,
                 look: dict | None = None, image: np.ndarray | None = None,
                 use_id_map: bool = True, detect_ink: bool = True,
                 include_culled: bool = False) -> dict:
        """組み立て済みフレーム上で指定画素を逆引きする。"""
        t0 = time.perf_counter()
        W, H = int(size[0]), int(size[1])
        ix, iy, fx, fy, u, v = _resolve_pixel(at, W, H, coord=coord)
        origin, direction, eye, is_ortho = _pixel_ray(view, proj, W, H, ix, iy)
        lk = dict(self.look if look is None else look)
        outline_mm = float(lk.get("outline_mm", 0.0))
        outline_enabled = detect_ink and (lk.get("preset", "toon") == "toon") and (outline_mm > 0.0)

        hits = self.trace_layers(
            origin, direction, eye, is_ortho,
            max_hits=max_hits, include_culled=include_culled,
        )

        # 外形距離・輪郭線補助データ
        nearest_edge_px = None
        nearest_part = None
        edge_dist_px = None
        part_edge_near = False
        pixel_rgb = None
        vd = None
        if use_id_map or outline_enabled:
            need_render = outline_enabled and (image is None)
            vd = self._view_data(view, proj, (W, H), lk, render_color=need_render, ext_image=image)
            id_map = vd["id_map"]
            if image is not None and iy < image.shape[0] and ix < image.shape[1]:
                pixel_rgb = image[iy, ix, :3]
            elif vd["rgb"] is not None:
                pixel_rgb = vd["rgb"][iy, ix, :3]

            # 最寄り外形までの距離
            d_fg = float(vd["dist_to_fg"][iy, ix])
            if math.isfinite(d_fg) and vd["nearest_fg_yx"] is not None:
                ny, nx = int(vd["nearest_fg_yx"][0, iy, ix]), int(vd["nearest_fg_yx"][1, iy, ix])
                np_idx = int(id_map[ny, nx])
                if 0 <= np_idx < len(self.part_names):
                    nearest_part = self.part_names[np_idx]
            nearest_edge_px = round(d_fg, 3) if math.isfinite(d_fg) else None
            edge_dist_px = round(float(vd["dist_to_bg"][iy, ix]), 3)

            # 近傍 5x5 に部品境界または背景があるか
            y0, y1 = max(0, iy - 2), min(H, iy + 3)
            x0, x1 = max(0, ix - 2), min(W, ix + 3)
            part_edge_near = bool(vd["part_edge"][y0:y1, x0:x1].any())

        # 輪郭線の画素幅目安（shaders.hlsl の VSInk 同様）
        if is_ortho:
            px_m = 2.0 / max(abs(float(proj[1, 1])) * H, 1e-6)
        else:
            ref_d = hits[0]["distance"] if hits else 2.0
            px_m = (2.0 / max(abs(float(proj[1, 1])) * H, 1e-6)) * ref_d
        outline_px = min(outline_mm * 1e-3 / max(px_m, 1e-6), 3.5) if outline_enabled else 0.0
        outer_margin_px = max(3.5, outline_px * 1.6)

        is_ink = False
        source_part = None
        label = "背景"

        if hits:
            top = hits[0]
            label = top["part"]
            source_part = top["part"]
            if outline_enabled and pixel_rgb is not None:
                ink_rgb = top["_ink_rgb"]
                near_silhouette = (edge_dist_px is not None and edge_dist_px <= 3.0)
                if (near_silhouette or part_edge_near) and self._is_ink_pixel(pixel_rgb, ink_rgb):
                    # 部品自体の色が元から線色に近い場合（瞳の黒目など）は誤判定を避ける
                    base_rgb = np.asarray(top["color"]["rgb"], dtype=np.float64)
                    px_f = np.asarray(pixel_rgb, dtype=np.float64)
                    ink_f = np.asarray(ink_rgb, dtype=np.float64)
                    closer_to_ink = float(np.linalg.norm(px_f - ink_f)) + 8.0 < float(np.linalg.norm(px_f - base_rgb))
                    if top["_mat_ink"] > 0.0 and closer_to_ink:
                        is_ink = True
                        top["is_ink"] = True
                        label = "線"
                    elif not closer_to_ink and vd is not None:
                        # 隣部品の輪郭線が前面にかぶっている場合も検出
                        y0, y1 = max(0, iy - 2), min(H, iy + 3)
                        x0, x1 = max(0, ix - 2), min(W, ix + 3)
                        nb_ids = np.unique(vd["id_map"][y0:y1, x0:x1])
                        for nbid in nb_ids:
                            nbid = int(nbid)
                            if nbid < 0 or nbid == top["_part_idx"] or nbid >= len(self.parts):
                                continue
                            nb_mats = self.part_mats[nbid]
                            if not any(m.ink > 0.0 for m in nb_mats):
                                continue
                            nb_ink = _expected_ink_rgb8(nb_mats[0])
                            if self._is_ink_pixel(pixel_rgb, nb_ink, tol=42.0):
                                is_ink = True
                                label = "線"
                                source_part = self.part_names[nbid]
                                break
        else:
            # 背景に抜けた光線。外形直外に押し出された輪郭線（AAブレンド含む）を判定
            if outline_enabled and pixel_rgb is not None and nearest_part is not None and nearest_edge_px is not None:
                if nearest_edge_px <= outer_margin_px:
                    # 最寄り部品の想定線色と比較
                    p_idx = self.part_names.index(nearest_part)
                    nb_mats = self.part_mats[p_idx]
                    if any(m.ink > 0.0 for m in nb_mats):
                        nb_ink = _expected_ink_rgb8(nb_mats[0])
                        hit_ink = self._is_ink_pixel(pixel_rgb, nb_ink, tol=58.0, max_luma=125.0)
                        if not hit_ink and vd is not None:
                            ref_img = image if image is not None else vd.get("rgb")
                            if ref_img is not None:
                                bg_est = self._local_bg_rgb(ref_img, vd, ix, iy)
                                if bg_est is not None:
                                    hit_ink = self._is_blended_ink_pixel(pixel_rgb, nb_ink, bg_est)
                        if hit_ink:
                            is_ink = True
                            label = "線"
                            source_part = nearest_part

        # 内部キーを除去してクリーンな出力にする
        clean_hits = []
        for h in hits:
            clean_hits.append({k: v for k, v in h.items() if not k.startswith("_")})

        result = {
            "ok": True,
            "part": label,
            "source_part": source_part,
            "is_ink": bool(is_ink),
            "hit_count": len(clean_hits),
            "hits": clean_hits,
            "nearest_edge_px": 0.0 if (hits and not is_ink) else nearest_edge_px,
            "nearest_part": nearest_part if not hits else None,
            "pixel": [ix, iy],
            "uv": [round(u, 6), round(v, 6)],
            "size": [W, H],
            "ray_origin": [round(float(x), 6) for x in origin],
            "ray_dir": [round(float(x), 6) for x in direction],
            "seconds": round(time.perf_counter() - t0, 6),
        }
        if pixel_rgb is not None:
            result["rendered_rgb"] = [int(pixel_rgb[0]), int(pixel_rgb[1]), int(pixel_rgb[2])]
        return result


# ------------------------------------------------------------ Stage / Plan キャッシュ
def _load_stage(project, world: bool = False):
    from . import stage
    p = Path(project).resolve()
    p = p / "project.json" if p.is_dir() else p
    if not p.is_file():
        raise FileNotFoundError(f"{p} がありません")
    key = (str(p), bool(world), p.stat().st_mtime_ns)
    hit = _STAGE_CACHE.get(key)
    if hit is not None:
        _STAGE_CACHE.move_to_end(key)
        return hit
    folder = p.parent
    spec = S.normalize(json.loads(p.read_text("utf8")))
    st = stage.Stage(spec, folder, world=world)
    val = (st, folder, spec)
    _lru_put(_STAGE_CACHE, key, val, _MAX_STAGE_CACHE)
    return val


def _find_shot_spec(spec: dict, shot_name):
    """project.json から shot 仕様を取得。None/'rest' は待機姿勢。"""
    if shot_name is None or shot_name == "" or shot_name == "rest":
        return {"name": "rest", "seconds": 2.4, "motion": {"type": "idle"}}
    if isinstance(shot_name, dict):
        return dict(shot_name)
    for sh in (spec.get("movie") or {}).get("shots", ()):
        if sh.get("name") == shot_name:
            return dict(sh)
    for st in spec.get("stills", ()):
        if st.get("name") == shot_name:
            return {k: v for k, v in st.items() if k not in ("t", "size")}
    raise ValueError(f"shot {shot_name!r} が project.json に見つかりません")


def _get_plan(st, project_key: str, shot_spec: dict, fps: int, size: tuple[int, int]):
    shot_key = json.dumps(shot_spec, ensure_ascii=False, sort_keys=True, default=str)
    key = (project_key, shot_key, int(fps), (int(size[0]), int(size[1])))
    hit = _PLAN_CACHE.get(key)
    if hit is not None:
        _PLAN_CACHE.move_to_end(key)
        return hit
    sh = dict(shot_spec)
    sh.setdefault("seconds", 2.4)
    P = st.plan([sh], int(fps), (int(size[0]), int(size[1])))
    _lru_put(_PLAN_CACHE, key, P, _MAX_PLAN_CACHE)
    return P


def build_frame_from_stage(st, P, f: int, *, only=None, look=None,
                           shot_spec: dict | None = None, cache_tag: str = "") -> PickFrame:
    """Stage と Plan の f コマ目から PickFrame を構築（キャッシュ付き）。"""
    f = int(np.clip(f, 0, P.F - 1))
    only_key = tuple(only) if only else None
    lk = dict(st.look if look is None else look)
    key = ("stage", cache_tag, id(st), id(P), f, only_key, lk.get("preset"), float(lk.get("outline_mm", 0.0)))
    hit = _FRAME_CACHE.get(key)
    if hit is not None:
        _FRAME_CACHE.move_to_end(key)
        return hit

    # Renderer.pose() と全く同じ表情 + base.drive(D) 結合
    w_expr = film.frame_of(P.w, f)
    drive = st.base.drive(P.D) if st.base is not None else {}
    w_total = {k: float(np.broadcast_to(np.ravel(a), (P.D.shape[1],))[f]) for k, a in drive.items()}
    for k, a in (w_expr or {}).items():
        w_total[k] = w_total.get(k, 0.0) + float(a)

    bone_M = None
    head = (0.0, 0.0, 1.5)
    focus = (0.0, 0.0, 0.8)
    if st.base is not None:
        bone_M = st.rig.matrices(P.D, P.P, f, P.root[f])
        q = shot_spec or (P.shots[0] if P.shots else {})
        limb = q.get("foreshorten")
        if limb and P.cams:
            c = next((c for c in P.cams if c.start <= f < c.start + c.n), P.cams[0])
            bone_M = film.foreshorten(bone_M, st.rig, limb, c.eye[f - c.start])
        head = st.point(P, f, "head_center")
        focus = P.A["body"][f] if P.A is not None else (0.0, 0.0, 0.8)

    pf = PickFrame(
        base=st.base,
        world=st.world,
        bone_M=bone_M,
        shape_weights=w_total,
        only=only,
        sky=st.sky,
        look=lk,
        t=f / float(P.fps),
        lamps=st.world.lights if st.world else (),
        dim=getattr(st, "dim", (1, 1, 1)),
        world_dim=st.world.tint if st.world else (1, 1, 1),
        ground=st.ground,
        head=head,
        focus=focus,
        frame_key=key,
    )
    _lru_put(_FRAME_CACHE, key, pf, _MAX_FRAME_CACHE)
    return pf


def build_frame_from_base(base, D=None, P=None, f: int = 0, root=None, *,
                          weights=None, only=None, sky=None, look=None,
                          cache_tag: str = "") -> PickFrame:
    """Base（単体テスト・直接呼び出し向け）から PickFrame を構築。"""
    if D is None or P is None:
        D, P = base.rig.fk({}, np.zeros((1, 3)))
    if root is None:
        root = np.eye(4)
    f = int(np.clip(f, 0, D.shape[1] - 1))
    drive = base.drive(D)
    w_total = {k: float(np.broadcast_to(np.ravel(a), (D.shape[1],))[f]) for k, a in drive.items()}
    for k, a in (weights or {}).items():
        w_total[k] = w_total.get(k, 0.0) + float(a)
    bone_M = base.rig.matrices(D, P, f, root)
    return PickFrame(
        base=base,
        bone_M=bone_M,
        shape_weights=w_total,
        only=only,
        sky=sky or S.normalize({})["world"]["sky"],
        look=look or S.normalize({})["look"],
        frame_key=("base", cache_tag, id(base), f),
    )


def _compute_camera(st, P, f: int, size: tuple[int, int], *,
                    yaw: float = 0.0, pitch: float = 0.0, fov: float | None = None,
                    dist: float | None = None, follow: str | None = None,
                    view=None, proj=None):
    """view/proj を明示指定するか、yaw/pitch/fov/follow からカメラ行列を生成。"""
    W, H = int(size[0]), int(size[1])
    if view is not None and proj is not None:
        return np.asarray(view, dtype=np.float64), np.asarray(proj, dtype=np.float64)
    aspect = W / float(H)
    if follow == "head" and st.base is not None:
        target = st.point(P, f, "head_center") - np.array([0.0, 0.0, 0.03 * st.scale])
        d = float(dist if dist is not None else 1.25 * st.scale)
        fv = float(fov if fov is not None else 22.0)
        _, v = orbit(target, yaw, pitch, d)
        return v, perspective(fv, aspect)
    if P.A is not None:
        H_m = float(st.spec["character"]["body"]["height"]) if st.spec.get("character") else 1.58
        target = P.A["hips"][f] * np.array([1.0, 1.0, 0.0]) + np.array([0.0, 0.0, H_m * 0.52])
        d = float(dist if dist is not None else 4.3 * st.scale * H_m / 1.58)
        fv = float(fov if fov is not None else 28.0)
    else:
        target = np.array([0.0, 0.0, 0.8])
        d = float(dist if dist is not None else 4.0)
        fv = float(fov if fov is not None else 28.0)
    _, v = orbit(target, yaw, pitch, d)
    return v, perspective(fv, aspect)


def _resolve_project_path(project_ref: str, base_dir: Path | None = None) -> Path:
    p = Path(project_ref)
    candidates = [p]
    if not p.is_absolute():
        if base_dir is not None:
            candidates.append(base_dir / p)
        candidates.append(ROOT / p)
    for c in candidates:
        c = c.resolve()
        if c.is_file() or (c.is_dir() and (c / "project.json").is_file()):
            return c
    raise FileNotFoundError(f"プロジェクトが見つかりません: {project_ref!r}")


def _load_image_cached(path: Path) -> np.ndarray | None:
    key = (str(path), path.stat().st_mtime_ns) if path.is_file() else None
    if key is None:
        return None
    hit = _IMAGE_CACHE.get(key)
    if hit is not None:
        _IMAGE_CACHE.move_to_end(key)
        return hit
    from PIL import Image
    arr = np.asarray(Image.open(path).convert("RGB"))
    _lru_put(_IMAGE_CACHE, key, arr, _MAX_IMAGE_CACHE)
    return arr


# ------------------------------------------------------------ 公開 API
def pick(project, at, *, shot=None, t: float = 0.0, frame: int | None = None,
         fps: int = 24, yaw: float = 0.0, pitch: float = 0.0, fov: float | None = None,
         dist: float | None = None, follow: str | None = None, only=None,
         look: str | dict | None = None, size: tuple[int, int] = (640, 640),
         view=None, proj=None, world: bool = False, max_hits: int = DEFAULT_MAX_HITS,
         coord: str = "auto", image: np.ndarray | None = None,
         detect_ink: bool = True, include_culled: bool = False) -> dict:
    """プロジェクト・カット・時刻・カメラを指定して、画素 at の面を最大5枚逆引きする。"""
    st, folder, spec = _load_stage(project, world=world)
    shot_spec = _find_shot_spec(spec, shot)
    if t is not None and float(t) + 1.0 / max(fps, 1) > float(shot_spec.get("seconds", 2.4)):
        shot_spec["seconds"] = float(t) + 1.0 / max(fps, 1)
    P = _get_plan(st, str(folder), shot_spec, fps, size)
    if frame is None:
        f = min(int(round(float(t) * fps)), P.F - 1)
    else:
        f = int(np.clip(int(frame), 0, P.F - 1))

    if isinstance(look, str):
        lk = dict(st.look, preset=look)
    elif isinstance(look, dict):
        lk = dict(st.look, **look)
    else:
        lk = dict(st.look)

    pf = build_frame_from_stage(st, P, f, only=only, look=lk, shot_spec=shot_spec, cache_tag=str(folder))
    V, Pr = _compute_camera(st, P, f, size, yaw=yaw, pitch=pitch, fov=fov, dist=dist, follow=follow, view=view, proj=proj)
    res = pf.pick_ray(
        V, Pr, size, at, coord=coord, max_hits=max_hits,
        look=lk, image=image, detect_ink=detect_ink, include_culled=include_culled,
    )
    res["project"] = str(folder)
    res["shot"] = shot_spec.get("name")
    res["frame"] = f
    res["t"] = round(f / float(fps), 6)
    return res


def pick_from_json(json_path, at, *, coord: str = "auto", max_hits: int = DEFAULT_MAX_HITS,
                   world: bool | None = None, detect_ink: bool = True,
                   include_culled: bool = False) -> dict:
    """D25 共通カメラJSON（<out>.json）を読み、全体座標 at から該当パネルを自動特定して pick する。"""
    jp = Path(json_path).resolve()
    if not jp.is_file():
        raise FileNotFoundError(f"カメラJSONが見つかりません: {jp}")
    data = json.loads(jp.read_text("utf8"))
    size = data.get("size")
    if not size or len(size) != 2:
        raise ValueError(f"{jp.name}: size [W, H] がありません")
    W, H = int(size[0]), int(size[1])
    gx, gy, _, _, gu, gv = _resolve_pixel(at, W, H, coord=coord)

    panels = data.get("panels") or []
    hit_panel = None
    for panel in panels:
        rect = panel.get("rect")
        if not rect or len(rect) != 4:
            continue
        x0, y0, x1, y1 = rect
        if x0 <= gx < x1 and y0 <= gy < y1:
            hit_panel = panel
            break
    if hit_panel is None:
        # 右端/下端境界の救済
        for panel in panels:
            x0, y0, x1, y1 = panel["rect"]
            if x0 <= gx <= x1 and y0 <= gy <= y1:
                hit_panel = panel
                break
    if hit_panel is None:
        return {
            "ok": False,
            "error": f"座標 ({gx}, {gy}) に該当するパネルがありません",
            "global_pixel": [gx, gy],
            "global_uv": [round(gu, 6), round(gv, 6)],
            "size": [W, H],
        }

    x0, y0, x1, y1 = [int(v) for v in hit_panel["rect"]]
    pw, ph = x1 - x0, y1 - y0
    lx = int(np.clip(gx - x0, 0, pw - 1))
    ly = int(np.clip(gy - y0, 0, ph - 1))
    panel_meta = {
        "row": hit_panel.get("row"),
        "col": hit_panel.get("col"),
        "kind": hit_panel.get("kind", "model"),
        "t": hit_panel.get("t"),
        "frame": hit_panel.get("frame"),
        "yaw": hit_panel.get("yaw"),
        "pitch": hit_panel.get("pitch"),
        "fov": hit_panel.get("fov"),
        "rect": [x0, y0, x1, y1],
        "follow": hit_panel.get("follow"),
        "only": hit_panel.get("only"),
        "look": hit_panel.get("look"),
    }

    if hit_panel.get("kind", "model") != "model":
        return {
            "ok": False,
            "kind": hit_panel.get("kind"),
            "error": "見本動画パネル（ref）は3D面を逆引きできません",
            "panel": panel_meta,
            "global_pixel": [gx, gy],
            "panel_pixel": [lx, ly],
        }

    project_path = _resolve_project_path(data["project"], jp.parent)
    fps = int(data.get("fps", 24))
    t_val = float(hit_panel.get("t", 0.0))
    f_val = hit_panel.get("frame")
    shot_name = hit_panel.get("shot", data.get("shot"))
    use_world = bool(data.get("world", False)) if world is None else bool(world)

    # JSON に image が併記されていればパネル切り出し画像をそのまま線判定に流用
    panel_img = None
    img_ref = data.get("image")
    if img_ref:
        ip = Path(img_ref)
        if not ip.is_absolute():
            cand = jp.parent / ip
            ip = cand if cand.is_file() else (ROOT / ip)
        full_img = _load_image_cached(ip)
        if full_img is not None and full_img.shape[0] >= y1 and full_img.shape[1] >= x1:
            panel_img = full_img[y0:y1, x0:x1]

    view = np.asarray(hit_panel["view"], dtype=np.float64) if hit_panel.get("view") is not None else None
    proj = np.asarray(hit_panel["proj"], dtype=np.float64) if hit_panel.get("proj") is not None else None

    res = pick(
        project_path,
        (lx + 0.5, ly + 0.5),
        shot=shot_name,
        t=t_val,
        frame=f_val,
        fps=fps,
        yaw=float(hit_panel.get("yaw", 0.0)),
        pitch=float(hit_panel.get("pitch", 0.0)),
        fov=hit_panel.get("fov"),
        follow=hit_panel.get("follow"),
        only=hit_panel.get("only"),
        look=hit_panel.get("look"),
        size=(pw, ph),
        view=view,
        proj=proj,
        world=use_world,
        max_hits=max_hits,
        coord="px",
        image=panel_img,
        detect_ink=detect_ink,
        include_culled=include_culled,
    )
    res["panel"] = panel_meta
    res["global_pixel"] = [gx, gy]
    res["global_uv"] = [round(gu, 6), round(gv, 6)]
    res["panel_pixel"] = [lx, ly]
    res["panel_uv"] = [round((lx + 0.5) / pw, 6), round((ly + 0.5) / ph, 6)]
    res["camera_json"] = str(jp)
    return res


# ------------------------------------------------------------ CLI
def cmd_pick(args) -> dict:
    """halo/cli.py の subcommand 接続にも対応する入口。"""
    target = Path(args.target)
    if target.suffix.lower() == ".json" and target.is_file():
        return pick_from_json(
            target, args.at,
            coord=args.coord,
            max_hits=args.max_hits,
            world=True if args.world else None,
            detect_ink=not args.no_ink,
            include_culled=args.include_culled,
        )
    only = [s.strip() for s in args.only.split(",") if s.strip()] if args.only else None
    size = tuple(args.size) if args.size else (640, 640)
    return pick(
        args.target, args.at,
        shot=args.shot,
        t=args.t,
        frame=args.frame,
        fps=args.fps,
        yaw=args.yaw,
        pitch=args.pitch,
        fov=args.fov,
        dist=args.dist,
        follow=args.follow,
        only=only,
        look=args.look,
        size=size,
        world=args.world,
        max_hits=args.max_hits,
        coord=args.coord,
        detect_ink=not args.no_ink,
        include_culled=args.include_culled,
    )


def register(parser):
    """argparse サブパーサに pick の全引数を登録する（halo/cli.py 接続用）。"""
    parser.add_argument("target", help="プロジェクトフォルダ または D25 カメラJSON")
    parser.add_argument("--at", required=True, help="u,v（0〜1 または画素座標）")
    parser.add_argument("--coord", choices=("auto", "norm", "px"), default="auto", help="at の座標種別")
    parser.add_argument("--shot", help="カット名（movie.shots / stills の name）")
    parser.add_argument("--t", type=float, default=0.0, help="時刻（秒）")
    parser.add_argument("--frame", type=int, help="コマ番号（指定時は --t より優先）")
    parser.add_argument("--fps", type=int, default=24)
    parser.add_argument("--yaw", type=float, default=0.0)
    parser.add_argument("--pitch", type=float, default=0.0)
    parser.add_argument("--fov", type=float)
    parser.add_argument("--dist", type=float)
    parser.add_argument("--follow", choices=("head",))
    parser.add_argument("--only", help="部品名フィルタ（カンマ区切り）")
    parser.add_argument("--look", choices=("toon", "real", "clay"))
    parser.add_argument("--size", type=int, nargs=2, metavar=("W", "H"))
    parser.add_argument("--world", action="store_true", help="背景も含める")
    parser.add_argument("--max-hits", type=int, default=DEFAULT_MAX_HITS)
    parser.add_argument("--no-ink", action="store_true", help="輪郭線判定を行わない")
    parser.add_argument("--include-culled", action="store_true", help="片面材質の裏面も含める")
    return parser


def main(argv=None):
    for s in (sys.stdout, sys.stderr):
        try:
            s.reconfigure(encoding="utf8")
        except Exception:
            pass
    p = argparse.ArgumentParser(prog="halo.pick", description="画素から写っている面・部品・骨重みを手前から最大5枚逆引き（D26）")
    p.add_argument("target", help="プロジェクトフォルダ または D25 カメラJSON")
    p.add_argument("--at", required=True, help="u,v（0〜1 または画素座標）")
    p.add_argument("--coord", choices=("auto", "norm", "px"), default="auto", help="at の座標種別")
    p.add_argument("--shot", help="カット名（movie.shots / stills の name）")
    p.add_argument("--t", type=float, default=0.0, help="時刻（秒）")
    p.add_argument("--frame", type=int, help="コマ番号（指定時は --t より優先）")
    p.add_argument("--fps", type=int, default=24)
    p.add_argument("--yaw", type=float, default=0.0)
    p.add_argument("--pitch", type=float, default=0.0)
    p.add_argument("--fov", type=float)
    p.add_argument("--dist", type=float)
    p.add_argument("--follow", choices=("head",))
    p.add_argument("--only", help="部品名フィルタ（カンマ区切り）")
    p.add_argument("--look", choices=("toon", "real", "clay"))
    p.add_argument("--size", type=int, nargs=2, metavar=("W", "H"))
    p.add_argument("--world", action="store_true", help="背景も含める")
    p.add_argument("--max-hits", type=int, default=DEFAULT_MAX_HITS)
    p.add_argument("--no-ink", action="store_true", help="輪郭線判定を行わない")
    p.add_argument("--include-culled", action="store_true", help="片面材質の裏面も含める")
    args = p.parse_args(argv)
    try:
        res = cmd_pick(args)
    except Exception as e:
        print(json.dumps({"ok": False, "error": str(e)}, ensure_ascii=False, indent=1))
        return 1
    print(json.dumps(res, ensure_ascii=False, indent=1, default=str))
    return 0 if res.get("ok") else 1


if __name__ == "__main__":
    raise SystemExit(main())
