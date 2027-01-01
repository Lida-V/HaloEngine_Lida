# Copyright (c) 2026 Lida
"""JSON宣言型プロシージャル材質グラフ／ノード合成基盤（ENG-29）。

AIが JSON で自由にノードを組み合わせて `Material` および PBR マップ群を生成する。
外部3Dソフト不要（numpy / scipy のみ）。UV [0,1)^2 上で周期的に接続（シームレス）。

主なAPI:
    validate(graph)                                        -> 検証済み正規化構造（不正時は ValueError）
    bake_maps(graph, *, size=512, seed=0)                  -> dict(albedo, normal, orm, height, roughness, metallic, ao, emission, alpha)
    compile_material(graph, *, size=512, name=None, seed=0)-> halo.core.geom.Material（決定論的キャッシュ付）
    PRESETS                                                -> 標準プリセット辞書（そのまま JSON 化・改変可能）

ノード参照の書き方:
    {"ref": "ノードID"}                # 既定出力ポート（通常は最初の出力）
    {"ref": "ノードID", "port": "edge"} # 名前付き出力ポート（"out" も同義）
"""
from __future__ import annotations

import copy
import json
import math
import re
from collections import OrderedDict
import numpy as np
from scipy.ndimage import gaussian_filter

from ..core.geom import Material
from . import weathering

# ---------------------------------------------------------------------------
# 定数・型定義
# ---------------------------------------------------------------------------

_HEX_RE = re.compile(r"^#[0-9a-fA-F]{6}$")
_VALID_ROLES = ("skin", "hair", "cloth", "metal", "world", "water", "flat")
_MATH_OPS = (
    "add", "sub", "mul", "div", "pow",
    "smoothstep", "clamp", "abs", "sin", "cos",
    "min", "max", "mod", "floor", "sqrt", "step", "remap",
)
_MIX_MODES = ("lerp", "mix", "add", "sub", "mul", "screen", "overlay", "min", "max", "diff")
_GRAD_MODES = ("linear_u", "linear_v", "radial", "diagonal", "mirror_u", "mirror_v", "angle")
_WEAVE_STYLES = ("plain", "twill", "satin")
_RAMP_INTERP = ("linear", "smooth", "step")
_NORMAL_CONVENTIONS = ("engine", "opengl", "directx")

# 出力ポート定義（ノード種別 → {ポート名: 型}、先頭が既定ポート）
# 型: "scalar" | "color" | "vec2" | "normal" | "any"
_NODE_SPECS = {
    "const": {
        "outputs": {"value": "any"},
        "params": {"value"},
        "required": ("value",),
    },
    "uv": {
        "outputs": {"uv": "vec2", "u": "scalar", "v": "scalar"},
        "params": {"scale", "offset", "rotate"},
        "required": (),
    },
    "checker": {
        "outputs": {"color": "color", "mask": "scalar"},
        "params": {"uv", "scale", "color_a", "color_b", "duty"},
        "required": (),
    },
    "corrosion": {
        "outputs": dict.fromkeys(("mask", "height", "roughness", "metallic"), "scalar"),
        "params": {"uv", "scale", "seed", "amount"},
        "required": (),
    },
    "noise": {
        "outputs": {"value": "scalar"},
        "params": {"uv", "scale", "seed"},
        "required": (),
    },
    "fbm": {
        "outputs": {"value": "scalar"},
        "params": {"uv", "scale", "octaves", "lacunarity", "gain", "seed", "ridge"},
        "required": (),
    },
    "voronoi": {
        "outputs": {"dist": "scalar", "f2": "scalar", "edge": "scalar", "id": "scalar", "cell": "color"},
        "params": {"uv", "scale", "jitter", "seed"},
        "required": (),
    },
    "stripe": {
        "outputs": {"value": "scalar"},
        "params": {"uv", "scale", "angle", "softness", "duty", "warp", "warp_strength"},
        "required": (),
    },
    "gradient": {
        "outputs": {"value": "scalar"},
        "params": {"uv", "mode"},
        "required": (),
    },
    "wood": {
        "outputs": {"value": "scalar", "rings": "scalar"},
        "params": {"uv", "scale", "ring_freq", "warp", "seed", "axis"},
        "required": (),
    },
    "brick": {
        "outputs": {"height": "scalar", "mask": "scalar", "id": "scalar"},
        "params": {"uv", "cols", "rows", "mortar", "bevel", "offset", "jitter", "seed"},
        "required": (),
    },
    "weave": {
        "outputs": {"height": "scalar", "warp": "scalar", "weft": "scalar", "id": "scalar"},
        "params": {"uv", "scale", "style", "width", "depth"},
        "required": (),
    },
    "math": {
        "outputs": {"value": "any"},
        "params": {"op", "a", "b", "c"},
        "required": ("op", "a"),
    },
    "mix": {
        "outputs": {"value": "any"},
        "params": {"a", "b", "factor", "mode"},
        "required": ("a", "b"),
    },
    "ramp": {
        "outputs": {"color": "color"},
        "params": {"input", "stops", "interpolation"},
        "required": ("input", "stops"),
    },
    "invert": {
        "outputs": {"value": "any"},
        "params": {"input"},
        "required": ("input",),
    },
    "hsv": {
        "outputs": {"color": "color"},
        "params": {"input", "hue", "sat", "val"},
        "required": ("input",),
    },
    "level": {
        "outputs": {"value": "any"},
        "params": {"input", "in_low", "in_high", "gamma", "out_low", "out_high"},
        "required": ("input",),
    },
    "height_to_normal": {
        "outputs": {"normal": "normal"},
        "params": {"height", "strength", "convention"},
        "required": ("height",),
    },
    "ao_from_height": {
        "outputs": {"ao": "scalar"},
        "params": {"height", "strength", "radius", "bias"},
        "required": ("height",),
    },
    "surface": {
        "outputs": {"surface": "any"},
        "params": {
            "name", "base_color", "roughness", "metallic", "ao", "height",
            "normal", "normal_strength", "emission", "emission_strength",
            "alpha", "role", "ink", "fuzz", "through", "double", "shadow",
            "receive", "world", "gloss", "rim",
        },
        "required": (),
    },
}

_CACHE_LIMIT = 64
_MATERIAL_CACHE: OrderedDict[str, dict] = OrderedDict()

# 各ノード種別でノード参照（{"ref": ...}）を許可するパラメータ集合。
# ここ以外のパラメータはリテラル専用（validate で明確な ValueError を送出）。
_REF_ALLOWED_PARAMS: dict[str, frozenset[str]] = {
    "const": frozenset(),
    "uv": frozenset(),
    "checker": frozenset({"uv", "color_a", "color_b"}),
    "noise": frozenset({"uv"}),
    "corrosion": frozenset({"uv"}),
    "fbm": frozenset({"uv"}),
    "voronoi": frozenset({"uv"}),
    "stripe": frozenset({"uv", "warp"}),
    "gradient": frozenset({"uv"}),
    "wood": frozenset({"uv"}),
    "brick": frozenset({"uv"}),
    "weave": frozenset({"uv"}),
    "math": frozenset({"a", "b", "c"}),
    "mix": frozenset({"a", "b", "factor"}),
    "ramp": frozenset({"input"}),
    "invert": frozenset({"input"}),
    "hsv": frozenset({"input"}),
    "level": frozenset({"input"}),
    "height_to_normal": frozenset({"height"}),
    "ao_from_height": frozenset({"height"}),
    "surface": frozenset({"base_color", "roughness", "metallic", "ao", "height", "normal", "emission", "alpha"}),
}

# ---------------------------------------------------------------------------
# 色空間・数値ユーティリティ
# ---------------------------------------------------------------------------

def _hex_to_lin(h: str) -> np.ndarray:
    v = np.array([int(h[i:i + 2], 16) / 255.0 for i in (1, 3, 5)], dtype=np.float32)
    return np.where(v <= 0.04045, v / 12.92, ((v + 0.055) / 1.055) ** 2.4).astype(np.float32)


def _lin_to_srgb_u8(x: np.ndarray) -> np.ndarray:
    c = np.clip(x, 0.0, 1.0)
    s = np.where(c <= 0.0031308, c * 12.92, 1.055 * np.power(c, 1.0 / 2.4) - 0.055)
    return np.clip(np.rint(s * 255.0), 0, 255).astype(np.uint8)


def _is_num(v) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(float(v))


def _is_ref(v) -> bool:
    return isinstance(v, dict) and "ref" in v


def _parse_ref(v, where: str) -> tuple[str, str | None]:
    if not isinstance(v, dict):
        raise ValueError(f"{where}: 参照は {{'ref': 'ノードID'}} 形式で指定してください")
    extra = set(v.keys()) - {"ref", "port", "out"}
    if extra:
        raise ValueError(f"{where}: 参照に未知のキー {sorted(extra)} があります")
    rid = v.get("ref")
    if not isinstance(rid, str) or not rid:
        raise ValueError(f"{where}: 参照先ノードIDは空でない文字列が必要です")
    if "port" in v and "out" in v:
        raise ValueError(f"{where}: 参照で 'port' と 'out' は同時に指定できません")
    port = v.get("port", v.get("out"))
    if port is not None and (not isinstance(port, str) or not port):
        raise ValueError(f"{where}: 参照ポート名は空でない文字列が必要です")
    return rid, port


def _parse_color_literal(v, where: str) -> np.ndarray:
    if _is_num(v):
        f = float(v)
        return np.array([f, f, f], dtype=np.float32)
    if isinstance(v, str) and _HEX_RE.match(v):
        return _hex_to_lin(v)
    if isinstance(v, (list, tuple)) and len(v) == 3 and all(_is_num(c) for c in v):
        return np.array([float(c) for c in v], dtype=np.float32)
    raise ValueError(f"{where}: 色は '#RRGGBB'・数値・または [r,g,b] 配列で指定してください（値={v!r}）")


def _to_scalar(val, shape) -> np.ndarray:
    if isinstance(val, tuple) and len(val) == 2 and val[0] == "uv":
        raise ValueError("UV座標をスカラー入力へ接続できません")
    arr = np.asarray(val, dtype=np.float32)
    if arr.ndim == 0:
        return np.full(shape, float(arr), dtype=np.float32)
    if arr.ndim == 1 and arr.shape[0] == 3:
        lum = float(0.2126 * arr[0] + 0.7152 * arr[1] + 0.0722 * arr[2])
        return np.full(shape, lum, dtype=np.float32)
    if arr.ndim == 2 and arr.shape == shape:
        return arr
    if arr.ndim == 3 and arr.shape == (*shape, 3):
        return (0.2126 * arr[..., 0] + 0.7152 * arr[..., 1] + 0.0722 * arr[..., 2]).astype(np.float32)
    raise ValueError(f"スカラーへ変換できない配列形状です: {arr.shape}")


def _to_color(val, shape) -> np.ndarray:
    if isinstance(val, tuple) and len(val) == 2 and val[0] == "uv":
        raise ValueError("UV座標を色入力へ接続できません")
    arr = np.asarray(val, dtype=np.float32)
    if arr.ndim == 0:
        return np.full((*shape, 3), float(arr), dtype=np.float32)
    if arr.ndim == 1 and arr.shape[0] == 3:
        return np.broadcast_to(arr.reshape(1, 1, 3), (*shape, 3)).copy()
    if arr.ndim == 2 and arr.shape == shape:
        return np.repeat(arr[..., None], 3, axis=2)
    if arr.ndim == 3 and arr.shape == (*shape, 3):
        return arr
    raise ValueError(f"色へ変換できない配列形状です: {arr.shape}")


def _is_color_like(val) -> bool:
    arr = np.asarray(val)
    return (arr.ndim == 1 and arr.shape[0] == 3) or (arr.ndim == 3 and arr.shape[2] == 3)


def _match_shape(a, b, shape):
    if _is_color_like(a) or _is_color_like(b):
        return _to_color(a, shape), _to_color(b, shape)
    return _to_scalar(a, shape), _to_scalar(b, shape)


def _default_uv(size: int) -> tuple[np.ndarray, np.ndarray]:
    # テクセル中心 (i+0.5)/size を使うと周期境界で半画素ずれず均質になる
    t = (np.arange(size, dtype=np.float32) + 0.5) / float(size)
    v, u = np.meshgrid(t, t, indexing="ij")
    return u, v


def _wrap_hash2(ix: np.ndarray, iy: np.ndarray, seed: int) -> np.ndarray:
    """周期セル座標 (int32) → 決定論的 [0,1) 疑似乱数 float32。"""
    with np.errstate(over="ignore"):
        x = ix.astype(np.uint32)
        y = iy.astype(np.uint32)
        s = np.uint32(int(seed) & 0xFFFFFFFF)
        h = x * np.uint32(374761393) + y * np.uint32(668265263) + s * np.uint32(1442695041)
        h = (h ^ (h >> np.uint32(13))) * np.uint32(1274126177)
        h = h ^ (h >> np.uint32(16))
    return (h.astype(np.float64) * (1.0 / 4294967296.0)).astype(np.float32)


def _smoothstep_t(t: np.ndarray) -> np.ndarray:
    t = np.clip(t, 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def _periodic_value_noise(u: np.ndarray, v: np.ndarray, px: int, py: int, seed: int) -> np.ndarray:
    """整数周期 (px, py) で完全シームレスな値ノイズ [0,1]。"""
    px = max(1, int(px))
    py = max(1, int(py))
    x = np.mod(u, 1.0) * px
    y = np.mod(v, 1.0) * py
    ix0 = np.floor(x).astype(np.int32)
    iy0 = np.floor(y).astype(np.int32)
    fx = _smoothstep_t(x - ix0)
    fy = _smoothstep_t(y - iy0)
    ix0m = np.mod(ix0, px)
    iy0m = np.mod(iy0, py)
    ix1m = np.mod(ix0 + 1, px)
    iy1m = np.mod(iy0 + 1, py)
    if px * py <= u.size:
        # 周期セル数が画素数以下なら格子 LUT を1回だけ計算（ビット完全一致）
        gx = np.arange(px, dtype=np.int32)[None, :]
        gy = np.arange(py, dtype=np.int32)[:, None]
        lut = _wrap_hash2(gx, gy, seed)
        n00 = lut[iy0m, ix0m]
        n10 = lut[iy0m, ix1m]
        n01 = lut[iy1m, ix0m]
        n11 = lut[iy1m, ix1m]
    else:
        n00 = _wrap_hash2(ix0m, iy0m, seed)
        n10 = _wrap_hash2(ix1m, iy0m, seed)
        n01 = _wrap_hash2(ix0m, iy1m, seed)
        n11 = _wrap_hash2(ix1m, iy1m, seed)
    nx0 = n00 + (n10 - n00) * fx
    nx1 = n01 + (n11 - n01) * fx
    return (nx0 + (nx1 - nx0) * fy).astype(np.float32)


def _scale2(v, where: str, default=(4.0, 4.0)) -> tuple[float, float]:
    if v is None:
        return default
    if _is_num(v):
        f = float(v)
        if f <= 0.0:
            raise ValueError(f"{where}: scale は正の値が必要です（値={v!r}）")
        return f, f
    if isinstance(v, (list, tuple)) and len(v) == 2 and all(_is_num(x) for x in v):
        sx, sy = float(v[0]), float(v[1])
        if sx <= 0.0 or sy <= 0.0:
            raise ValueError(f"{where}: scale の各成分は正の値が必要です（値={v!r}）")
        return sx, sy
    raise ValueError(f"{where}: scale は正の数または [sx, sy] で指定してください（値={v!r}）")


# ---------------------------------------------------------------------------
# グラフ検証（validate）
# ---------------------------------------------------------------------------

def _check_type_compat(src_type: str, dst_kind: str, where: str) -> None:
    if src_type == "any":
        return
    if dst_kind == "uv":
        if src_type != "vec2":
            raise ValueError(f"{where}: 'uv' 入力には vec2 型が必要ですが、{src_type} 型が接続されています")
    elif dst_kind == "normal":
        if src_type != "normal":
            raise ValueError(f"{where}: 'normal' 入力には normal 型（height_to_normal 出力）が必要ですが、{src_type} 型が接続されています")
    elif dst_kind == "scalar":
        if src_type == "vec2":
            raise ValueError(f"{where}: スカラー入力に UV（vec2 型）は接続できません")
    elif dst_kind == "color":
        if src_type == "vec2":
            raise ValueError(f"{where}: 色入力に UV（vec2 型）は接続できません")
    elif dst_kind == "any":
        if src_type == "vec2":
            raise ValueError(f"{where}: 値入力に UV（vec2 型）は接続できません")


def _validate_literal_param(ntype: str, key: str, val, where: str) -> None:
    if key == "uv":
        raise ValueError(f"{where}: 'uv' は uv ノードへの参照でのみ指定できます")
    if key == "normal":
        raise ValueError(f"{where}: 'normal' は height_to_normal ノードへの参照でのみ指定できます")
    if ntype == "corrosion" and key == "scale":
        if type(val) is not int or not 1 <= val <= 256:
            raise ValueError(f"{where}: 腐食の scale は1〜256の整数で指定してください")
        return
    if key == "amount":
        if not _is_num(val) or not 0 <= val <= 1:
            raise ValueError(f"{where}: amount は0〜1の数値で指定してください")
        return
    if key in ("scale",):
        _scale2(val, where)
        return
    if key == "offset" and ntype == "uv":
        if not (isinstance(val, (list, tuple)) and len(val) == 2 and all(_is_num(x) for x in val)):
            raise ValueError(f"{where}: offset は [ox, oy] の数値配列が必要です")
        return
    if key in ("rotate", "angle", "warp_strength", "hue", "bias", "in_low", "in_high", "out_low", "out_high", "emission_strength", "warp"):
        if not _is_num(val):
            raise ValueError(f"{where}: 数値が必要です（値={val!r}）")
        if key == "emission_strength" and float(val) < 0.0:
            raise ValueError(f"{where}: emission_strength は 0 以上が必要です")
        return
    if key in ("seed",):
        if not (isinstance(val, int) and not isinstance(val, bool)):
            raise ValueError(f"{where}: seed は整数が必要です（値={val!r}）")
        return
    if key == "octaves":
        if not (isinstance(val, int) and not isinstance(val, bool)) or not (1 <= val <= 10):
            raise ValueError(f"{where}: octaves は 1〜10 の整数が必要です（値={val!r}）")
        return
    if key in ("cols", "rows"):
        if not _is_num(val) or float(val) < 1.0 or float(val) > 256.0:
            raise ValueError(f"{where}: {key} は 1〜256 の数値が必要です（値={val!r}）")
        return
    if key == "lacunarity":
        if not _is_num(val) or float(val) < 1.0 or float(val) > 8.0:
            raise ValueError(f"{where}: lacunarity は 1.0〜8.0 の数値が必要です")
        return
    if key in ("gain", "jitter", "softness", "duty", "roughness", "metallic", "ao", "height", "alpha", "receive", "through", "mortar", "bevel", "factor"):
        if not _is_num(val) or not (0.0 <= float(val) <= 1.0):
            raise ValueError(f"{where}: 0.0〜1.0 の数値が必要です（値={val!r}）")
        return
    if key == "width" and ntype == "weave":
        if not _is_num(val) or not (0.05 <= float(val) <= 0.98):
            raise ValueError(f"{where}: weave.width は 0.05〜0.98 の数値が必要です")
        return
    if key in ("depth", "strength", "normal_strength", "ring_freq", "gloss", "rim", "ink"):
        if not _is_num(val) or float(val) < 0.0:
            raise ValueError(f"{where}: 0 以上の数値が必要です（値={val!r}）")
        if key == "ring_freq" and float(val) <= 0.0:
            raise ValueError(f"{where}: ring_freq は正の値が必要です")
        return
    if key == "radius" and ntype == "ao_from_height":
        if not _is_num(val) or not (0.001 <= float(val) <= 0.25):
            raise ValueError(f"{where}: ao_from_height.radius は 0.001〜0.25 が必要です")
        return
    if key == "fuzz":
        if not _is_num(val) or not (0.0 <= float(val) <= 2.0):
            raise ValueError(f"{where}: fuzz は 0.0〜2.0 の数値が必要です")
        return
    if key == "gamma":
        if not _is_num(val) or float(val) <= 0.0:
            raise ValueError(f"{where}: gamma は正の値が必要です")
        return
    if key == "sat" or key == "val":
        if not _is_num(val) or float(val) < 0.0:
            raise ValueError(f"{where}: {key} は 0 以上が必要です")
        return
    if key == "offset" and ntype == "brick":
        if not _is_num(val) or not (0.0 <= float(val) <= 1.0):
            raise ValueError(f"{where}: brick.offset は 0.0〜1.0 の数値が必要です")
        return
    if key in ("ridge", "double", "shadow", "world"):
        if not isinstance(val, bool):
            raise ValueError(f"{where}: true または false が必要です（値={val!r}）")
        return
    if key == "op":
        if val not in _MATH_OPS:
            raise ValueError(f"{where}: 未知の演算 {val!r}。使用可能: {', '.join(_MATH_OPS)}")
        return
    if key == "mode":
        if ntype == "mix" and val not in _MIX_MODES:
            raise ValueError(f"{where}: 未知の合成モード {val!r}。使用可能: {', '.join(_MIX_MODES)}")
        if ntype == "gradient" and val not in _GRAD_MODES:
            raise ValueError(f"{where}: 未知のグラデーションモード {val!r}。使用可能: {', '.join(_GRAD_MODES)}")
        return
    if key == "style":
        if val not in _WEAVE_STYLES:
            raise ValueError(f"{where}: 未知の織り方 {val!r}。使用可能: {', '.join(_WEAVE_STYLES)}")
        return
    if key == "axis":
        if val not in ("u", "v"):
            raise ValueError(f"{where}: wood.axis は 'u' または 'v' を指定してください")
        return
    if key == "convention":
        if val not in _NORMAL_CONVENTIONS:
            raise ValueError(f"{where}: 未知の法線規約 {val!r}。使用可能: {', '.join(_NORMAL_CONVENTIONS)}")
        return
    if key == "interpolation":
        if val not in _RAMP_INTERP:
            raise ValueError(f"{where}: 未知の補間 {val!r}。使用可能: {', '.join(_RAMP_INTERP)}")
        return
    if key == "role":
        if val not in _VALID_ROLES:
            raise ValueError(f"{where}: 未知の role {val!r}。使用可能: {', '.join(_VALID_ROLES)}")
        return
    if key == "name":
        if not isinstance(val, str) or not val:
            raise ValueError(f"{where}: name は空でない文字列が必要です")
        return
    if key == "stops":
        if not isinstance(val, (list, tuple)) or len(val) < 2:
            raise ValueError(f"{where}: stops は 2 個以上の [位置, 色] ペアが必要です")
        prev = -1.0
        for idx, st in enumerate(val):
            if not isinstance(st, (list, tuple)) or len(st) != 2:
                raise ValueError(f"{where}[{idx}]: [位置, 色] の2要素配列が必要です")
            pos, col = st
            if not _is_num(pos) or not (0.0 <= float(pos) <= 1.0):
                raise ValueError(f"{where}[{idx}]: 位置は 0.0〜1.0 の数値が必要です（値={pos!r}）")
            if float(pos) < prev:
                raise ValueError(f"{where}[{idx}]: stops の位置は昇順にしてください（{pos} < {prev}）")
            prev = float(pos)
            _parse_color_literal(col, f"{where}[{idx}][1]")
        return
    if key in ("color_a", "color_b", "base_color", "emission"):
        _parse_color_literal(val, where)
        return
    if key in ("value", "a", "b", "c", "input"):
        if _is_num(val):
            return
        if isinstance(val, str) and _HEX_RE.match(val):
            return
        if isinstance(val, (list, tuple)) and len(val) == 3 and all(_is_num(c) for c in val):
            return
        raise ValueError(f"{where}: 数値・'#RRGGBB'・または [r,g,b] が必要です（値={val!r}）")


def _input_expected_kind(ntype: str, key: str) -> str:
    if key == "uv":
        return "uv"
    if key == "normal":
        return "normal"
    if key in ("color_a", "color_b", "base_color", "emission"):
        return "color"
    if key in ("height", "roughness", "metallic", "ao", "alpha", "factor", "input", "warp"):
        return "scalar" if key != "input" or ntype == "ramp" else "any"
    return "any"


def validate(graph: dict) -> dict:
    """材質グラフ JSON を事前検証し、正規化情報（nodes_map, order, output_id）を返す。

    不正な構成（ノードID重複・未定義参照・循環グラフ・未知ノード/パラメータ・型/範囲不正）
    の場合は明確な日本語メッセージ付きの ValueError を送出する。
    """
    if not isinstance(graph, dict):
        raise ValueError("材質グラフは JSON オブジェクト（dict）である必要があります")
    extra_top = set(graph.keys()) - {"name", "nodes", "output", "description", "version"}
    if extra_top:
        raise ValueError(f"材質グラフに未知のトップレベルキー {sorted(extra_top)} があります")
    if "name" in graph and (not isinstance(graph["name"], str) or not graph["name"]):
        raise ValueError("材質グラフの name は空でない文字列が必要です")

    raw_nodes = graph.get("nodes")
    if not isinstance(raw_nodes, list) or len(raw_nodes) == 0:
        raise ValueError("材質グラフの 'nodes' は 1 個以上のノードを含む配列である必要があります")

    nodes_map: dict[str, dict] = {}
    deps: dict[str, list[tuple[str, str, str, str | None]]] = {}

    for idx, node in enumerate(raw_nodes):
        if not isinstance(node, dict):
            raise ValueError(f"nodes[{idx}]: ノードはオブジェクトである必要があります")
        nid = node.get("id")
        if not isinstance(nid, str) or not nid:
            raise ValueError(f"nodes[{idx}]: 'id' は空でない文字列が必要です")
        if nid in nodes_map:
            raise ValueError(f"nodes[{idx}]: ノードID {nid!r} が重複しています")
        ntype = node.get("type")
        if not isinstance(ntype, str) or ntype not in _NODE_SPECS:
            raise ValueError(f"ノード {nid!r}: 未知のノード種別 {ntype!r}。使用可能: {', '.join(_NODE_SPECS)}")
        spec = _NODE_SPECS[ntype]
        allowed = spec["params"] | {"id", "type"}
        extra = set(node.keys()) - allowed
        if extra:
            raise ValueError(f"ノード {nid!r} ({ntype}): 未知のパラメータ {sorted(extra)} があります。使用可能: {', '.join(sorted(spec['params']))}")
        for req in spec["required"]:
            if req not in node:
                raise ValueError(f"ノード {nid!r} ({ntype}): 必須パラメータ {req!r} がありません")
        nodes_map[nid] = node
        deps[nid] = []

    # 参照整合性とリテラル検証
    for nid, node in nodes_map.items():
        ntype = node["type"]
        spec = _NODE_SPECS[ntype]
        for key, val in node.items():
            if key in ("id", "type"):
                continue
            where = f"ノード {nid!r} ({ntype}).{key}"
            if _is_ref(val):
                allowed_refs = _REF_ALLOWED_PARAMS.get(ntype, frozenset())
                if key not in allowed_refs:
                    raise ValueError(f"{where}: このパラメータにはノード参照を使えません（リテラル値で指定してください）")
                ref_id, port = _parse_ref(val, where)
                if ref_id not in nodes_map:
                    raise ValueError(f"{where}: 未定義のノード {ref_id!r} を参照しています")
                src_type = nodes_map[ref_id]["type"]
                src_outs = _NODE_SPECS[src_type]["outputs"]
                if port is None:
                    port = next(iter(src_outs.keys()))
                elif port not in src_outs:
                    raise ValueError(f"{where}: ノード {ref_id!r} ({src_type}) に出力ポート {port!r} はありません。使用可能: {', '.join(src_outs)}")
                _check_type_compat(src_outs[port], _input_expected_kind(ntype, key), where)
                deps[nid].append((key, ref_id, port, src_outs[port]))
            else:
                _validate_literal_param(ntype, key, val, where)

        # ノード固有の追加制約
        if ntype == "level":
            lo = node.get("in_low", 0.0)
            hi = node.get("in_high", 1.0)
            if not _is_ref(lo) and not _is_ref(hi) and float(hi) <= float(lo):
                raise ValueError(f"ノード {nid!r} (level): in_high ({hi}) は in_low ({lo}) より大きい必要があります")
        if ntype == "math":
            op = node["op"]
            if op in ("add", "sub", "mul", "div", "pow", "min", "max", "mod", "step") and "b" not in node:
                raise ValueError(f"ノード {nid!r} (math.{op}): パラメータ 'b' が必要です")
            if op in ("smoothstep", "clamp", "remap") and ("b" not in node or "c" not in node):
                raise ValueError(f"ノード {nid!r} (math.{op}): パラメータ 'b' と 'c' が必要です")

    # 循環グラフ検出（3色 DFS + トポロジカル順）
    color: dict[str, int] = {}  # 0=未訪問, 1=探索中, 2=完了
    stack: list[str] = []
    order: list[str] = []

    def dfs(u: str) -> None:
        st = color.get(u, 0)
        if st == 2:
            return
        if st == 1:
            idx = stack.index(u)
            cycle = " -> ".join(stack[idx:] + [u])
            raise ValueError(f"循環グラフ（サイクル）を検出しました: {cycle}")
        color[u] = 1
        stack.append(u)
        for _key, v, _port, _t in deps[u]:
            dfs(v)
        stack.pop()
        color[u] = 2
        order.append(u)

    for nid in nodes_map:
        dfs(nid)

    # 出力 surface ノード決定
    surface_ids = [nid for nid, n in nodes_map.items() if n["type"] == "surface"]
    out_id = graph.get("output")
    if out_id is not None:
        if not isinstance(out_id, str) or out_id not in nodes_map:
            raise ValueError(f"出力ノード {out_id!r} が未定義です")
        if nodes_map[out_id]["type"] != "surface":
            raise ValueError(f"出力ノード {out_id!r} は 'surface' 型である必要があります（実際: {nodes_map[out_id]['type']!r}）")
    else:
        if len(surface_ids) == 0:
            raise ValueError("グラフに 'surface' 出力ノードがありません")
        if len(surface_ids) > 1:
            raise ValueError(f"'surface' ノードが複数あります（{surface_ids}）。トップレベル 'output' で指定してください")
        out_id = surface_ids[0]

    return {"nodes_map": nodes_map, "order": order, "output_id": out_id}


# ---------------------------------------------------------------------------
# ノード評価実装
# ---------------------------------------------------------------------------

def _eval_voronoi(u: np.ndarray, v: np.ndarray, sx: float, sy: float, jitter: float, seed: int):
    px = max(1, int(round(sx)))
    py = max(1, int(round(sy)))
    x = np.mod(u, 1.0) * px
    y = np.mod(v, 1.0) * py
    ix = np.floor(x).astype(np.int32)
    iy = np.floor(y).astype(np.int32)
    fx = x - ix
    fy = y - iy

    f1 = np.full(u.shape, 1e9, dtype=np.float32)
    f2 = np.full(u.shape, 1e9, dtype=np.float32)
    best_nx = np.zeros(u.shape, dtype=np.int32)
    best_ny = np.zeros(u.shape, dtype=np.int32)

    use_lut = (px * py) <= u.size
    if use_lut:
        # 周期セル数が画素数以下なら格子 LUT を1回だけ計算（ビット完全一致）
        gx = np.arange(px, dtype=np.int32)[None, :]
        gy = np.arange(py, dtype=np.int32)[:, None]
        lut_ox = 0.5 + (_wrap_hash2(gx, gy, seed + 17) - 0.5) * jitter
        lut_oy = 0.5 + (_wrap_hash2(gx, gy, seed + 53) - 0.5) * jitter

    for dy in (-1, 0, 1):
        ny = np.mod(iy + dy, py)
        for dx in (-1, 0, 1):
            nx = np.mod(ix + dx, px)
            if use_lut:
                ox = lut_ox[ny, nx]
                oy = lut_oy[ny, nx]
            else:
                ox = 0.5 + (_wrap_hash2(nx, ny, seed + 17) - 0.5) * jitter
                oy = 0.5 + (_wrap_hash2(nx, ny, seed + 53) - 0.5) * jitter
            rx = (dx + ox) - fx
            ry = (dy + oy) - fy
            d = np.sqrt(rx * rx + ry * ry)

            m1 = d < f1
            f2 = np.where(m1, f1, np.minimum(f2, d))
            f1 = np.where(m1, d, f1)
            best_nx = np.where(m1, nx, best_nx)
            best_ny = np.where(m1, ny, best_ny)

    # 勝者セル座標に対してのみハッシュを1回計算（ループ内36回→ループ後4回、LUT時はセル格子のみ）
    if use_lut:
        best_id = _wrap_hash2(gx, gy, seed + 101)[best_ny, best_nx]
        best_r = _wrap_hash2(gx, gy, seed + 211)[best_ny, best_nx]
        best_g = _wrap_hash2(gx, gy, seed + 307)[best_ny, best_nx]
        best_b = _wrap_hash2(gx, gy, seed + 401)[best_ny, best_nx]
    else:
        best_id = _wrap_hash2(best_nx, best_ny, seed + 101)
        best_r = _wrap_hash2(best_nx, best_ny, seed + 211)
        best_g = _wrap_hash2(best_nx, best_ny, seed + 307)
        best_b = _wrap_hash2(best_nx, best_ny, seed + 401)

    f1c = np.clip(f1, 0.0, 1.5).astype(np.float32)
    f2c = np.clip(f2, 0.0, 2.0).astype(np.float32)
    edge = np.clip(f2 - f1, 0.0, 1.0).astype(np.float32)
    cell = np.stack([best_r, best_g, best_b], axis=-1).astype(np.float32)
    return {"dist": f1c, "f2": f2c, "edge": edge, "id": best_id, "cell": cell}


def _eval_height_to_normal(h: np.ndarray, strength: float, convention: str) -> np.ndarray:
    """周期境界 Sobel 勾配からタンジェント法線マップ (H, W, 3) float32 [-1, 1] を生成。"""
    h = np.asarray(h, dtype=np.float32)
    # 周期パディング1回＋スライスビューでシームレスな Sobel 微分（中央差分）
    p = np.pad(h, 1, mode="wrap")
    tl = p[:-2, :-2]
    tc = p[:-2, 1:-1]
    tr = p[:-2, 2:]
    ml = p[1:-1, :-2]
    mr = p[1:-1, 2:]
    bl = p[2:, :-2]
    bc = p[2:, 1:-1]
    br = p[2:, 2:]

    dx = ((tr + 2.0 * mr + br) - (tl + 2.0 * ml + bl)) * 0.125
    dy = ((bl + 2.0 * bc + br) - (tl + 2.0 * tc + tr)) * 0.125

    # 解像度依存を抑えるためサイズで正規化（基準 256px）
    scale = float(strength) * (h.shape[0] / 256.0)
    gx = dx * scale
    gy = dy * scale

    if convention == "engine":
        # shaders.hlsl mapped() は normalize(T*t.x - B*t.y + N*t.z)。
        # 画像 UV (v=0 上, v=1 下) では bump() と符号整合するため (gx, -gy, 1)。
        nx, ny = gx, -gy
    elif convention == "opengl":
        # OpenGL (+X 右, +Y 上): 右が高いと法線は左(-X)、下が低い(+Y方向が高い)と下
        nx, ny = -gx, gy
    else:
        # DirectX (+X 右, +Y 下)
        nx, ny = -gx, -gy

    nz = np.ones_like(nx)
    inv_len = 1.0 / np.maximum(np.sqrt(nx * nx + ny * ny + nz * nz), 1e-8)
    return np.stack([nx * inv_len, ny * inv_len, nz * inv_len], axis=-1).astype(np.float32)


def _eval_ao_from_height(h: np.ndarray, strength: float, radius: float, bias: float) -> np.ndarray:
    """高さマップから周期ぼかし差分でくぼみ AO [0,1] を生成。"""
    h = np.asarray(h, dtype=np.float32)
    sigma_px = max(1.0, float(radius) * h.shape[0])
    # 多半径で微細なくぼみと大きな遮蔽の両方を捉える
    blur1 = gaussian_filter(h, sigma=sigma_px * 0.5, mode="wrap")
    blur2 = gaussian_filter(h, sigma=sigma_px * 1.5, mode="wrap")
    occ = np.maximum(0.0, (blur1 - h) * 0.65 + (blur2 - h) * 0.35 - float(bias))
    ao = 1.0 - np.clip(occ * float(strength) * 2.8, 0.0, 0.78)
    return ao.astype(np.float32)


def _hsv_adjust(rgb: np.ndarray, hue: float, sat: float, val: float) -> np.ndarray:
    """線形 RGB (H,W,3) に HSV 調整を適用（負値は 0 に丸める）。"""
    c = np.clip(rgb, 0.0, None)
    r, g, b = c[..., 0], c[..., 1], c[..., 2]
    mx = np.maximum(np.maximum(r, g), b)
    mn = np.minimum(np.minimum(r, g), b)
    df = mx - mn

    h = np.zeros_like(mx)
    nz = df > 1e-7
    mr = nz & (mx == r)
    mg = nz & (mx == g) & ~mr
    mb = nz & ~mr & ~mg
    h[mr] = np.mod((g[mr] - b[mr]) / df[mr], 6.0)
    h[mg] = (b[mg] - r[mg]) / df[mg] + 2.0
    h[mb] = (r[mb] - g[mb]) / df[mb] + 4.0
    h = np.mod(h / 6.0 + float(hue), 1.0)

    s = np.where(mx > 1e-7, df / np.maximum(mx, 1e-7), 0.0)
    s = np.clip(s * float(sat), 0.0, 1.0)
    v = np.clip(mx * float(val), 0.0, 10.0)

    h6 = h * 6.0
    hi = np.floor(h6).astype(np.int32) % 6
    f = h6 - np.floor(h6)
    p = v * (1.0 - s)
    q = v * (1.0 - f * s)
    t = v * (1.0 - (1.0 - f) * s)

    out = np.empty_like(c)
    for k, (rr, gg, bb) in enumerate(((v, t, p), (q, v, p), (p, v, t), (p, q, v), (t, p, v), (v, p, q))):
        m = hi == k
        out[..., 0] = np.where(m, rr, out[..., 0])
        out[..., 1] = np.where(m, gg, out[..., 1])
        out[..., 2] = np.where(m, bb, out[..., 2])
    return out.astype(np.float32)


def _eval_graph_internal(graph: dict, size: int, seed: int) -> tuple[dict, dict]:
    if not isinstance(size, int) or isinstance(size, bool) or size < 4 or size > 4096:
        raise ValueError(f"size は 4〜4096 の整数が必要です（値={size!r}）")
    if not isinstance(seed, int) or isinstance(seed, bool):
        raise ValueError(f"seed は整数が必要です（値={seed!r}）")

    info = validate(graph)
    nodes_map = info["nodes_map"]
    order = info["order"]
    out_id = info["output_id"]
    shape = (size, size)
    base_u, base_v = _default_uv(size)

    results: dict[str, dict] = {}

    def resolve(val, default=None):
        if val is None:
            return default
        if _is_ref(val):
            rid, port = _parse_ref(val, "eval")
            res = results[rid]
            if port is None:
                return next(iter(res.values()))
            return res[port]
        return val

    def get_uv(node) -> tuple[np.ndarray, np.ndarray]:
        if "uv" in node:
            tag, (uu, vv) = resolve(node["uv"])
            return uu, vv
        return base_u, base_v

    # output_id から逆到達可能なノードのみ評価する（validate は全ノード検証済み）
    reachable: set[str] = set()
    stack = [out_id]
    while stack:
        cur = stack.pop()
        if cur in reachable:
            continue
        reachable.add(cur)
        for key, val in nodes_map[cur].items():
            if key in ("id", "type"):
                continue
            if _is_ref(val):
                stack.append(val["ref"])

    for nid in order:
        if nid not in reachable:
            continue
        node = nodes_map[nid]
        nt = node["type"]

        if nt == "const":
            v = node["value"]
            if _is_num(v):
                out = np.float32(float(v))
            else:
                out = _parse_color_literal(v, f"{nid}.value")
            results[nid] = {"value": out}

        elif nt == "uv":
            sx, sy = _scale2(node.get("scale", 1.0), f"{nid}.scale", default=(1.0, 1.0))
            ox, oy = node.get("offset", (0.0, 0.0))
            rot = math.radians(float(node.get("rotate", 0.0)))
            u = base_u - 0.5
            v = base_v - 0.5
            if rot != 0.0:
                ca, sa = math.cos(rot), math.sin(rot)
                u, v = u * ca - v * sa, u * sa + v * ca
            u = np.mod((u + 0.5) * sx + float(ox), 1.0).astype(np.float32)
            v = np.mod((v + 0.5) * sy + float(oy), 1.0).astype(np.float32)
            results[nid] = {"uv": ("uv", (u, v)), "u": u, "v": v}

        elif nt == "checker":
            u, v = get_uv(node)
            sx, sy = _scale2(node.get("scale", 4.0), f"{nid}.scale")
            duty = float(node.get("duty", 0.5))
            fu = (np.mod(u * sx, 1.0) < duty).astype(np.int32)
            fv = (np.mod(v * sy, 1.0) < duty).astype(np.int32)
            mask = (fu ^ fv).astype(np.float32)
            ca = _to_color(resolve(node.get("color_a", "#1e1e1e")) if _is_ref(node.get("color_a")) else _parse_color_literal(node.get("color_a", "#1e1e1e"), "color_a"), shape)
            cb = _to_color(resolve(node.get("color_b", "#e8e8e8")) if _is_ref(node.get("color_b")) else _parse_color_literal(node.get("color_b", "#e8e8e8"), "color_b"), shape)
            col = ca + (cb - ca) * mask[..., None]
            results[nid] = {"color": col.astype(np.float32), "mask": mask}

        elif nt == "corrosion":
            results[nid] = weathering.corrosion(*get_uv(node), node.get("scale", 5),
                                               seed + node.get("seed", 0), node.get("amount", 0.5))
        elif nt == "noise":
            u, v = get_uv(node)
            sx, sy = _scale2(node.get("scale", 8.0), f"{nid}.scale")
            ns = seed + int(node.get("seed", 0))
            val = _periodic_value_noise(u, v, max(1, int(round(sx))), max(1, int(round(sy))), ns)
            results[nid] = {"value": val}

        elif nt == "fbm":
            u, v = get_uv(node)
            sx, sy = _scale2(node.get("scale", 4.0), f"{nid}.scale")
            octaves = int(node.get("octaves", 5))
            lac = max(1, int(round(float(node.get("lacunarity", 2.0)))))
            gain = float(node.get("gain", 0.5))
            ns = seed + int(node.get("seed", 0))
            ridge = bool(node.get("ridge", False))
            acc = np.zeros(shape, dtype=np.float32)
            amp = 1.0
            norm = 0.0
            px = max(1, int(round(sx)))
            py = max(1, int(round(sy)))
            for i in range(octaves):
                n = _periodic_value_noise(u, v, px, py, ns + i * 97)
                if ridge:
                    n = 1.0 - np.abs(n * 2.0 - 1.0)
                    n = n * n
                acc += n * amp
                norm += amp
                amp *= gain
                px = min(px * lac, 4096)
                py = min(py * lac, 4096)
            results[nid] = {"value": (acc / max(norm, 1e-6)).astype(np.float32)}

        elif nt == "voronoi":
            u, v = get_uv(node)
            sx, sy = _scale2(node.get("scale", 6.0), f"{nid}.scale")
            jitter = float(node.get("jitter", 1.0))
            ns = seed + int(node.get("seed", 0))
            results[nid] = _eval_voronoi(u, v, sx, sy, jitter, ns)

        elif nt == "stripe":
            u, v = get_uv(node)
            sx, _sy = _scale2(node.get("scale", 8.0), f"{nid}.scale")
            ang = math.radians(float(node.get("angle", 0.0)))
            soft = float(node.get("softness", 0.25))
            duty = float(node.get("duty", 0.5))
            # シームレス性を保つため周波数ベクトルを整数に丸める
            fx = round(math.cos(ang) * sx)
            fy = round(math.sin(ang) * sx)
            if fx == 0 and fy == 0:
                fx = max(1, int(round(sx)))
            phase = u * fx + v * fy
            if "warp" in node:
                w = _to_scalar(resolve(node["warp"]), shape)
                phase = phase + w * float(node.get("warp_strength", 0.2))
            t = np.mod(phase, 1.0)
            if soft <= 1e-4:
                val = (t < duty).astype(np.float32)
            else:
                half_s = soft * 0.5
                rise = _smoothstep_t(t / max(half_s, 1e-4))
                fall = 1.0 - _smoothstep_t((t - (duty - half_s)) / max(soft, 1e-4))
                val = np.where(t < duty - half_s, rise, fall).astype(np.float32)
                # duty == 1 近傍や 0 近傍での安定化
                val = np.clip(0.5 + 0.5 * np.cos(2.0 * math.pi * (t - duty * 0.5)), 0.0, 1.0) if soft >= 0.99 else np.clip(val, 0.0, 1.0)
            results[nid] = {"value": val.astype(np.float32)}

        elif nt == "gradient":
            u, v = get_uv(node)
            mode = node.get("mode", "linear_u")
            if mode == "linear_u":
                val = u
            elif mode == "linear_v":
                val = v
            elif mode == "diagonal":
                val = np.mod(u + v, 1.0)
            elif mode == "mirror_u":
                val = 1.0 - np.abs(u * 2.0 - 1.0)
            elif mode == "mirror_v":
                val = 1.0 - np.abs(v * 2.0 - 1.0)
            elif mode == "radial":
                val = np.clip(np.sqrt((u - 0.5) ** 2 + (v - 0.5) ** 2) * 2.0, 0.0, 1.0)
            else:  # angle
                val = np.mod(np.arctan2(v - 0.5, u - 0.5) / (2.0 * math.pi) + 1.0, 1.0)
            results[nid] = {"value": val.astype(np.float32)}

        elif nt == "wood":
            u, v = get_uv(node)
            sx, sy = _scale2(node.get("scale", 2.0), f"{nid}.scale")
            ring_freq = float(node.get("ring_freq", 10.0))
            warp_amt = float(node.get("warp", 0.35))
            ns = seed + int(node.get("seed", 0))
            axis = node.get("axis", "u")
            # 繊維方向は低周波、横方向は高周波で周期ノイズを作る
            if axis == "u":
                base = _periodic_value_noise(u, v, max(1, int(round(sx))), max(1, int(round(sy * 6))), ns)
                fine = _periodic_value_noise(u, v, max(1, int(round(sx * 2))), max(1, int(round(sy * 48))), ns + 31)
                across = v
            else:
                base = _periodic_value_noise(u, v, max(1, int(round(sx * 6))), max(1, int(round(sy))), ns)
                fine = _periodic_value_noise(u, v, max(1, int(round(sx * 48))), max(1, int(round(sy * 2))), ns + 31)
                across = u
            phase = across * max(1, int(round(ring_freq))) + (base - 0.5) * warp_amt * 4.0
            rings = (0.5 + 0.5 * np.sin(2.0 * math.pi * phase)).astype(np.float32)
            # 早材・晩材の非対称なコントラスト
            rings = np.power(np.clip(rings, 0.0, 1.0), 0.75).astype(np.float32)
            val = np.clip(rings * 0.72 + fine * 0.28, 0.0, 1.0).astype(np.float32)
            results[nid] = {"value": val, "rings": rings}

        elif nt == "brick":
            u, v = get_uv(node)
            cols = max(1, int(round(float(node.get("cols", 4)))))
            rows = max(1, int(round(float(node.get("rows", 8)))))
            mortar = float(node.get("mortar", 0.06))
            bevel = float(node.get("bevel", 0.08))
            row_off = float(node.get("offset", 0.5))
            jitter = float(node.get("jitter", 0.15))
            ns = seed + int(node.get("seed", 0))

            yv = np.mod(v, 1.0) * rows
            ri = np.floor(yv).astype(np.int32)
            fy = yv - ri

            xv = np.mod(u, 1.0) * cols + (ri % 2) * row_off
            ci = np.mod(np.floor(xv).astype(np.int32), cols)
            fx = xv - np.floor(xv)

            mu = mortar * 0.5 * (cols / max(rows, 1)) if cols < rows else mortar * 0.5
            mv = mortar * 0.5 * (rows / max(cols, 1)) if rows < cols else mortar * 0.5
            du = np.minimum(fx, 1.0 - fx)
            dv = np.minimum(fy, 1.0 - fy)
            mu = min(mu, 0.4)
            mv = min(mv, 0.4)

            eu = (du - mu) / max(bevel, 1e-4)
            ev = (dv - mv) / max(bevel, 1e-4)
            e = np.minimum(eu, ev)
            mask = ((du >= mu) & (dv >= mv)).astype(np.float32)
            bid = _wrap_hash2(ci, np.mod(ri, rows), ns)
            h = np.clip(e, 0.0, 1.0)
            h = _smoothstep_t(h) * mask * (1.0 - jitter * 0.5 + bid * jitter)
            results[nid] = {"height": np.clip(h, 0.0, 1.0).astype(np.float32), "mask": mask, "id": bid}

        elif nt == "weave":
            u, v = get_uv(node)
            sx, sy = _scale2(node.get("scale", 16.0), f"{nid}.scale")
            px = max(1, int(round(sx)))
            py = max(1, int(round(sy)))
            style = node.get("style", "plain")
            width = float(node.get("width", 0.78))
            depth = float(node.get("depth", 1.0))

            xu = np.mod(u, 1.0) * px
            yv = np.mod(v, 1.0) * py
            ci = np.floor(xu).astype(np.int32)
            ri = np.floor(yv).astype(np.int32)
            fx = xu - ci
            fy = yv - ri

            if style == "plain":
                over_warp = ((ci + ri) % 2) == 0
            elif style == "twill":
                over_warp = ((ci + ri) % 4) < 2
            else:  # satin
                over_warp = ((ci + 2 * ri) % 5) == 0

            # 各糸の断面（かまぼこ型）
            wu = np.clip(1.0 - np.abs(fx * 2.0 - 1.0) / max(width, 1e-4), 0.0, 1.0)
            wv = np.clip(1.0 - np.abs(fy * 2.0 - 1.0) / max(width, 1e-4), 0.0, 1.0)
            prof_warp = np.sqrt(wu)
            prof_weft = np.sqrt(wv)

            # 交差方向のうねり
            wave_warp = np.where(over_warp, 0.5 + 0.5 * np.sin(math.pi * fy), 0.5 - 0.5 * np.sin(math.pi * fy))
            wave_weft = np.where(~over_warp, 0.5 + 0.5 * np.sin(math.pi * fx), 0.5 - 0.5 * np.sin(math.pi * fx))

            h_warp = prof_warp * (0.45 + 0.55 * wave_warp)
            h_weft = prof_weft * (0.45 + 0.55 * wave_weft)
            height = np.clip(np.maximum(h_warp, h_weft) * depth, 0.0, 1.0).astype(np.float32)
            warp_m = (over_warp & (wu > 0.0)).astype(np.float32)
            weft_m = ((~over_warp) & (wv > 0.0)).astype(np.float32)
            tid = over_warp.astype(np.float32)
            results[nid] = {"height": height, "warp": warp_m, "weft": weft_m, "id": tid}

        elif nt == "math":
            op = node["op"]
            a = resolve(node["a"])
            if isinstance(a, str):
                a = _parse_color_literal(a, f"{nid}.a")
            b = resolve(node.get("b"))
            if isinstance(b, str):
                b = _parse_color_literal(b, f"{nid}.b")
            c = resolve(node.get("c"))
            if isinstance(c, str):
                c = _parse_color_literal(c, f"{nid}.c")

            if op == "abs":
                out = np.abs(a)
            elif op == "sin":
                out = np.sin(a)
            elif op == "cos":
                out = np.cos(a)
            elif op == "floor":
                out = np.floor(a)
            elif op == "sqrt":
                out = np.sqrt(np.maximum(a, 0.0))
            elif op == "add":
                a2, b2 = _match_shape(a, b, shape); out = a2 + b2
            elif op == "sub":
                a2, b2 = _match_shape(a, b, shape); out = a2 - b2
            elif op == "mul":
                a2, b2 = _match_shape(a, b, shape); out = a2 * b2
            elif op == "div":
                a2, b2 = _match_shape(a, b, shape)
                out = a2 / np.where(np.abs(b2) < 1e-6, np.where(b2 < 0, -1e-6, 1e-6), b2)
            elif op == "pow":
                a2, b2 = _match_shape(a, b, shape)
                out = np.power(np.maximum(a2, 0.0), b2)
            elif op == "min":
                a2, b2 = _match_shape(a, b, shape); out = np.minimum(a2, b2)
            elif op == "max":
                a2, b2 = _match_shape(a, b, shape); out = np.maximum(a2, b2)
            elif op == "mod":
                a2, b2 = _match_shape(a, b, shape)
                out = np.mod(a2, np.where(np.abs(b2) < 1e-6, 1e-6, b2))
            elif op == "step":
                a2, b2 = _match_shape(a, b, shape); out = (a2 >= b2).astype(np.float32)
            elif op == "clamp":
                out = np.clip(a, b, c)
            elif op == "smoothstep":
                denom = np.where(np.abs(c - b) < 1e-6, 1e-6, c - b)
                out = _smoothstep_t((a - b) / denom)
            else:  # remap (a from [b,c] to [0,1] -> clamped)
                denom = np.where(np.abs(c - b) < 1e-6, 1e-6, c - b)
                out = np.clip((a - b) / denom, 0.0, 1.0)
            results[nid] = {"value": np.asarray(out, dtype=np.float32)}

        elif nt == "mix":
            a = resolve(node["a"])
            if isinstance(a, str):
                a = _parse_color_literal(a, f"{nid}.a")
            b = resolve(node["b"])
            if isinstance(b, str):
                b = _parse_color_literal(b, f"{nid}.b")
            fac_raw = resolve(node.get("factor", 0.5))
            fac = _to_scalar(fac_raw, shape)
            fac = np.clip(fac, 0.0, 1.0)
            a2, b2 = _match_shape(a, b, shape)
            if a2.ndim == 3:
                f = fac[..., None]
            else:
                f = fac
            mode = node.get("mode", "lerp")
            if mode in ("lerp", "mix"):
                out = a2 + (b2 - a2) * f
            elif mode == "add":
                out = a2 + b2 * f
            elif mode == "sub":
                out = a2 - b2 * f
            elif mode == "mul":
                out = a2 + (a2 * b2 - a2) * f
            elif mode == "screen":
                scr = 1.0 - (1.0 - np.clip(a2, 0.0, 1.0)) * (1.0 - np.clip(b2, 0.0, 1.0))
                out = a2 + (scr - a2) * f
            elif mode == "overlay":
                ac, bc = np.clip(a2, 0.0, 1.0), np.clip(b2, 0.0, 1.0)
                ov = np.where(ac < 0.5, 2.0 * ac * bc, 1.0 - 2.0 * (1.0 - ac) * (1.0 - bc))
                out = a2 + (ov - a2) * f
            elif mode == "min":
                out = a2 + (np.minimum(a2, b2) - a2) * f
            elif mode == "max":
                out = a2 + (np.maximum(a2, b2) - a2) * f
            else:  # diff
                out = a2 + (np.abs(a2 - b2) - a2) * f
            results[nid] = {"value": out.astype(np.float32)}

        elif nt == "ramp":
            inp = np.clip(_to_scalar(resolve(node["input"]), shape), 0.0, 1.0)
            stops = node["stops"]
            interp = node.get("interpolation", "linear")
            positions = np.array([float(s[0]) for s in stops], dtype=np.float32)
            colors = np.stack([_parse_color_literal(s[1], f"{nid}.stops") for s in stops], axis=0)
            out = np.zeros((*shape, 3), dtype=np.float32)
            out[:] = colors[0]
            for i in range(len(stops) - 1):
                p0, p1 = positions[i], positions[i + 1]
                c0, c1 = colors[i], colors[i + 1]
                if interp == "step":
                    m = inp >= p1
                    out[m] = c1
                else:
                    span = max(float(p1 - p0), 1e-6)
                    t = np.clip((inp - p0) / span, 0.0, 1.0)
                    if interp == "smooth":
                        t = _smoothstep_t(t)
                    m = inp >= p0
                    blended = c0 + (c1 - c0) * t[..., None]
                    out = np.where(m[..., None], blended, out)
            results[nid] = {"color": out.astype(np.float32)}

        elif nt == "invert":
            x = resolve(node["input"])
            if isinstance(x, str):
                x = _parse_color_literal(x, f"{nid}.input")
            results[nid] = {"value": (1.0 - np.asarray(x, dtype=np.float32)).astype(np.float32)}

        elif nt == "hsv":
            x = resolve(node["input"])
            if isinstance(x, str):
                x = _parse_color_literal(x, f"{nid}.input")
            rgb = _to_color(x, shape)
            hue = float(node.get("hue", 0.0))
            sat = float(node.get("sat", 1.0))
            val = float(node.get("val", 1.0))
            results[nid] = {"color": _hsv_adjust(rgb, hue, sat, val)}

        elif nt == "level":
            x = resolve(node["input"])
            if isinstance(x, str):
                x = _parse_color_literal(x, f"{nid}.input")
            arr = np.asarray(x, dtype=np.float32)
            lo = float(node.get("in_low", 0.0))
            hi = float(node.get("in_high", 1.0))
            gam = float(node.get("gamma", 1.0))
            olo = float(node.get("out_low", 0.0))
            ohi = float(node.get("out_high", 1.0))
            t = np.clip((arr - lo) / max(hi - lo, 1e-6), 0.0, 1.0)
            t = np.power(t, 1.0 / max(gam, 1e-6))
            results[nid] = {"value": (olo + t * (ohi - olo)).astype(np.float32)}

        elif nt == "height_to_normal":
            h = _to_scalar(resolve(node["height"]), shape)
            strength = float(node.get("strength", 2.0))
            conv = node.get("convention", "engine")
            results[nid] = {"normal": _eval_height_to_normal(h, strength, conv)}

        elif nt == "ao_from_height":
            h = _to_scalar(resolve(node["height"]), shape)
            strength = float(node.get("strength", 1.0))
            radius = float(node.get("radius", 0.02))
            bias = float(node.get("bias", 0.0))
            results[nid] = {"ao": _eval_ao_from_height(h, strength, radius, bias)}

        elif nt == "surface":
            def col_field(key, default_hex):
                raw = node.get(key, default_hex)
                if _is_ref(raw):
                    return _to_color(resolve(raw), shape)
                return _to_color(_parse_color_literal(raw, f"{nid}.{key}"), shape)

            def scal_field(key, default_val):
                raw = node.get(key, default_val)
                if _is_ref(raw):
                    return _to_scalar(resolve(raw), shape)
                return np.full(shape, float(raw), dtype=np.float32)

            albedo_lin = np.clip(col_field("base_color", "#cccccc"), 0.0, 1.0)
            rough = np.clip(scal_field("roughness", 0.5), 0.0, 1.0)
            metal = np.clip(scal_field("metallic", 0.0), 0.0, 1.0)
            ao = np.clip(scal_field("ao", 1.0), 0.0, 1.0)
            height = np.clip(scal_field("height", 0.5), 0.0, 1.0)
            emit_lin = np.clip(col_field("emission", "#000000"), 0.0, None) * float(node.get("emission_strength", 1.0))
            alpha = np.clip(scal_field("alpha", 1.0), 0.0, 1.0)

            if "normal" in node:
                nrm_f = np.asarray(resolve(node["normal"]), dtype=np.float32)
            elif float(node.get("normal_strength", 0.0)) > 0.0:
                nrm_f = _eval_height_to_normal(height, float(node["normal_strength"]), "engine")
            else:
                nrm_f = np.zeros((*shape, 3), dtype=np.float32)
                nrm_f[..., 2] = 1.0

            nrm_u8 = np.clip(np.rint((nrm_f * 0.5 + 0.5) * 255.0), 0, 255).astype(np.uint8)
            orm_u8 = np.stack([
                np.clip(np.rint(ao * 255.0), 0, 255),
                np.clip(np.rint(rough * 255.0), 0, 255),
                np.clip(np.rint(metal * 255.0), 0, 255),
            ], axis=-1).astype(np.uint8)

            maps = {
                "albedo": _lin_to_srgb_u8(albedo_lin),
                "normal": nrm_u8,
                "orm": orm_u8,
                "height": height.astype(np.float32),
                "roughness": rough.astype(np.float32),
                "metallic": metal.astype(np.float32),
                "ao": ao.astype(np.float32),
                "emission": _lin_to_srgb_u8(emit_lin),
                "alpha": alpha.astype(np.float32),
            }
            role = node.get("role", "world")
            meta = {
                "name": node.get("name") or graph.get("name") or nid,
                "role": role,
                "ink": float(node.get("ink", 1.0)),
                "fuzz": float(node["fuzz"]) if "fuzz" in node else 0.0,
                "through": float(node.get("through", 0.0)),
                "double": bool(node.get("double", True)),
                "shadow": bool(node.get("shadow", True)),
                "receive": float(node.get("receive", 1.0)),
                "world": bool(node.get("world", role in ("world", "water"))),
                "gloss": float(node.get("gloss", 0.0)),
                "rim": float(node["rim"]) if "rim" in node else None,
                "emit": float(np.clip(np.mean(0.2126 * emit_lin[..., 0] + 0.7152 * emit_lin[..., 1] + 0.0722 * emit_lin[..., 2]), 0.0, 10.0)),
                "alpha": float(np.clip(np.mean(alpha), 0.0, 1.0)),
            }
            results[nid] = {"surface": (maps, meta)}

    return results[out_id]["surface"]


def _cache_key(graph: dict, size: int, seed: int) -> str:
    return json.dumps({"graph": graph, "size": size, "seed": seed}, sort_keys=True, ensure_ascii=False, separators=(",", ":"))


def _get_cached(graph: dict, size: int, seed: int) -> tuple[dict, dict]:
    key = _cache_key(graph, size, seed)
    if key in _MATERIAL_CACHE:
        _MATERIAL_CACHE.move_to_end(key)
        entry = _MATERIAL_CACHE[key]
        return entry["maps"], entry["meta"]
    maps, meta = _eval_graph_internal(graph, size, seed)
    for arr in maps.values():
        arr.setflags(write=False)
    _MATERIAL_CACHE[key] = {"maps": maps, "meta": meta}
    while len(_MATERIAL_CACHE) > _CACHE_LIMIT:
        _MATERIAL_CACHE.popitem(last=False)
    return maps, meta


# ---------------------------------------------------------------------------
# 公開 API
# ---------------------------------------------------------------------------

def bake_maps(graph: dict, *, size: int = 512, seed: int = 0) -> dict:
    """グラフを評価して PBR マップ辞書を返す（可視化・GLB連携用）。

    戻り値キー:
        albedo    : (size, size, 3) uint8  sRGB
        normal    : (size, size, 3) uint8  タンジェント法線
        orm       : (size, size, 3) uint8  R=AO, G=Roughness, B=Metallic
        height    : (size, size)    float32 [0,1]
        roughness : (size, size)    float32 [0,1]
        metallic  : (size, size)    float32 [0,1]
        ao        : (size, size)    float32 [0,1]
        emission  : (size, size, 3) uint8  sRGB
        alpha     : (size, size)    float32 [0,1]
    """
    maps, _meta = _get_cached(graph, size, seed)
    return {k: v.copy() for k, v in maps.items()}


def compile_material(graph: dict, *, size: int = 512, name: str | None = None, seed: int = 0) -> Material:
    """グラフを評価し、既存の halo.core.geom.Material を生成する（決定論的キャッシュ付）。"""
    maps, meta = _get_cached(graph, size, seed)
    return Material(
        name=name if name is not None else meta["name"],
        color=(1.0, 1.0, 1.0),
        role=meta["role"],
        texture=maps["albedo"],
        normal=maps["normal"],
        orm=maps["orm"],
        # shaders.hlsl の real() は rough *= orm.g, metal *= orm.b のため 1.0 で素通し
        rough=1.0,
        metal=1.0,
        fuzz=meta["fuzz"],
        through=meta["through"],
        relief=("none", 1.0, 0.0),
        emit=meta["emit"],
        alpha=meta["alpha"],
        double=meta["double"],
        ink=meta["ink"],
        shadow=meta["shadow"],
        receive=meta["receive"],
        world=meta["world"],
        gloss=meta["gloss"],
        rim=meta["rim"],
    )


def clear_cache() -> None:
    """材質グラフの決定論的キャッシュを空にする。"""
    _MATERIAL_CACHE.clear()


# ---------------------------------------------------------------------------
# 標準プリセット辞書（7種：そのまま JSON 化・改変可能）
# ---------------------------------------------------------------------------

PRESETS: dict[str, dict] = {
    "brushed_metal": {
        "name": "brushed_metal",
        "nodes": [
            {"id": "uv_brush", "type": "uv", "scale": [1, 1]},
            {"id": "streak", "type": "noise", "uv": {"ref": "uv_brush"}, "scale": [4, 160], "seed": 11},
            {"id": "streak2", "type": "noise", "uv": {"ref": "uv_brush"}, "scale": [8, 280], "seed": 17},
            {"id": "fine", "type": "mix", "a": {"ref": "streak"}, "b": {"ref": "streak2"}, "factor": 0.4},
            {"id": "macro", "type": "fbm", "scale": 4, "octaves": 3, "gain": 0.5, "seed": 23},
            {"id": "h", "type": "mix", "a": {"ref": "fine"}, "b": {"ref": "macro"}, "factor": 0.18},
            {"id": "albedo", "type": "ramp", "input": {"ref": "h"}, "stops": [[0.0, "#9aa2ad"], [0.5, "#c2c9d4"], [1.0, "#e3e8f0"]]},
            {"id": "rough", "type": "level", "input": {"ref": "h"}, "in_low": 0.1, "in_high": 0.9, "out_low": 0.18, "out_high": 0.34},
            {"id": "nrm", "type": "height_to_normal", "height": {"ref": "h"}, "strength": 0.55},
            {"id": "ao", "type": "ao_from_height", "height": {"ref": "h"}, "strength": 0.4, "radius": 0.015},
            {
                "id": "out", "type": "surface", "role": "metal",
                "base_color": {"ref": "albedo"}, "roughness": {"ref": "rough"},
                "metallic": 0.95, "ao": {"ref": "ao"}, "height": {"ref": "h"},
                "normal": {"ref": "nrm"}, "ink": 0.9,
            },
        ],
    },
    "painted_wood": {
        "name": "painted_wood",
        "nodes": [
            {"id": "planks", "type": "brick", "cols": 2, "rows": 5, "mortar": 0.025, "bevel": 0.03, "offset": 0.5, "jitter": 0.12, "seed": 7},
            {"id": "grain", "type": "wood", "scale": 2, "ring_freq": 12, "warp": 0.42, "seed": 3, "axis": "u"},
            {"id": "wear_n", "type": "fbm", "scale": 5, "octaves": 5, "gain": 0.58, "seed": 41},
            {"id": "wear_m", "type": "math", "op": "smoothstep", "a": {"ref": "wear_n"}, "b": 0.56, "c": 0.66},
            {"id": "raw_col", "type": "ramp", "input": {"ref": "grain", "port": "value"}, "stops": [[0.0, "#6e472b"], [0.55, "#9c6a44"], [1.0, "#bd8a60"]]},
            {"id": "paint_col", "type": "ramp", "input": {"ref": "planks", "port": "id"}, "stops": [[0.0, "#3b6273"], [0.5, "#4c788a"], [1.0, "#638d9e"]]},
            {"id": "mix_col", "type": "mix", "a": {"ref": "paint_col"}, "b": {"ref": "raw_col"}, "factor": {"ref": "wear_m"}},
            {"id": "col_final", "type": "mix", "a": "#2a2019", "b": {"ref": "mix_col"}, "factor": {"ref": "planks", "port": "mask"}},
            {"id": "h_wood", "type": "math", "op": "mul", "a": {"ref": "grain", "port": "value"}, "b": 0.52},
            {"id": "h_chip", "type": "math", "op": "mul", "a": {"ref": "wear_m"}, "b": 0.10},
            {"id": "h_sum", "type": "math", "op": "sub", "a": {"ref": "planks", "port": "height"}, "b": {"ref": "h_chip"}},
            {"id": "h", "type": "math", "op": "add", "a": {"ref": "h_sum"}, "b": {"ref": "h_wood"}},
            {"id": "h_cl", "type": "math", "op": "clamp", "a": {"ref": "h"}, "b": 0.0, "c": 1.0},
            {"id": "rough", "type": "mix", "a": 0.34, "b": 0.78, "factor": {"ref": "wear_m"}},
            {"id": "nrm", "type": "height_to_normal", "height": {"ref": "h_cl"}, "strength": 3.4},
            {"id": "ao", "type": "ao_from_height", "height": {"ref": "h_cl"}, "strength": 0.9, "radius": 0.02},
            {
                "id": "out", "type": "surface", "role": "world",
                "base_color": {"ref": "col_final"}, "roughness": {"ref": "rough"},
                "metallic": 0.0, "ao": {"ref": "ao"}, "height": {"ref": "h_cl"},
                "normal": {"ref": "nrm"}, "ink": 1.0,
            },
        ],
    },
    "worn_brick": {
        "name": "worn_brick",
        "nodes": [
            {"id": "br", "type": "brick", "cols": 4, "rows": 8, "mortar": 0.06, "bevel": 0.09, "offset": 0.5, "jitter": 0.25, "seed": 5},
            {"id": "grit", "type": "fbm", "scale": 10, "octaves": 5, "gain": 0.6, "seed": 19},
            {"id": "chip", "type": "voronoi", "scale": 14, "jitter": 0.9, "seed": 31},
            {"id": "b_hue", "type": "ramp", "input": {"ref": "br", "port": "id"}, "stops": [[0.0, "#6f3325"], [0.45, "#9c4732"], [0.85, "#b35b3d"], [1.0, "#874331"]]},
            {"id": "b_var", "type": "mix", "mode": "mul", "a": {"ref": "b_hue"}, "b": {"ref": "grit"}, "factor": 0.45},
            {"id": "col", "type": "mix", "a": "#7d776e", "b": {"ref": "b_var"}, "factor": {"ref": "br", "port": "mask"}},
            {"id": "h1", "type": "math", "op": "mul", "a": {"ref": "br", "port": "height"}, "b": 0.72},
            {"id": "h2", "type": "math", "op": "mul", "a": {"ref": "grit"}, "b": 0.20},
            {"id": "h3", "type": "math", "op": "mul", "a": {"ref": "chip", "port": "edge"}, "b": 0.08},
            {"id": "h_a", "type": "math", "op": "add", "a": {"ref": "h1"}, "b": {"ref": "h2"}},
            {"id": "h", "type": "math", "op": "add", "a": {"ref": "h_a"}, "b": {"ref": "h3"}},
            {"id": "h_cl", "type": "math", "op": "clamp", "a": {"ref": "h"}, "b": 0.0, "c": 1.0},
            {"id": "rough", "type": "level", "input": {"ref": "h_cl"}, "in_low": 0.0, "in_high": 1.0, "out_low": 0.94, "out_high": 0.76},
            {"id": "nrm", "type": "height_to_normal", "height": {"ref": "h_cl"}, "strength": 5.5},
            {"id": "ao", "type": "ao_from_height", "height": {"ref": "h_cl"}, "strength": 1.35, "radius": 0.025},
            {
                "id": "out", "type": "surface", "role": "world",
                "base_color": {"ref": "col"}, "roughness": {"ref": "rough"},
                "metallic": 0.0, "ao": {"ref": "ao"}, "height": {"ref": "h_cl"},
                "normal": {"ref": "nrm"}, "ink": 1.0,
            },
        ],
    },
    "woven_cloth": {
        "name": "woven_cloth",
        "nodes": [
            {"id": "wv", "type": "weave", "scale": 20, "style": "twill", "width": 0.80, "depth": 1.0},
            {"id": "dye", "type": "fbm", "scale": 6, "octaves": 4, "gain": 0.5, "seed": 17},
            {"id": "c_base", "type": "mix", "a": "#2c3f6e", "b": "#4b6296", "factor": {"ref": "wv", "port": "id"}},
            {"id": "c_dye", "type": "mix", "mode": "mul", "a": {"ref": "c_base"}, "b": {"ref": "dye"}, "factor": 0.28},
            {"id": "col", "type": "mix", "a": "#1e2740", "b": {"ref": "c_dye"}, "factor": {"ref": "wv", "port": "height"}},
            {"id": "rough", "type": "level", "input": {"ref": "wv", "port": "height"}, "in_low": 0.0, "in_high": 1.0, "out_low": 0.96, "out_high": 0.82},
            {"id": "nrm", "type": "height_to_normal", "height": {"ref": "wv", "port": "height"}, "strength": 4.2},
            {"id": "ao", "type": "ao_from_height", "height": {"ref": "wv", "port": "height"}, "strength": 1.2, "radius": 0.015},
            {
                "id": "out", "type": "surface", "role": "cloth",
                "base_color": {"ref": "col"}, "roughness": {"ref": "rough"},
                "metallic": 0.0, "ao": {"ref": "ao"}, "height": {"ref": "wv", "port": "height"},
                "normal": {"ref": "nrm"}, "fuzz": 0.35, "ink": 1.0,
            },
        ],
    },
    "glazed_ceramic": {
        "name": "glazed_ceramic",
        "nodes": [
            {"id": "tile", "type": "brick", "cols": 4, "rows": 4, "mortar": 0.05, "bevel": 0.12, "offset": 0.0, "jitter": 0.06, "seed": 13},
            {"id": "crackle", "type": "voronoi", "scale": 12, "jitter": 0.85, "seed": 29},
            {"id": "cr_line", "type": "math", "op": "smoothstep", "a": {"ref": "crackle", "port": "edge"}, "b": 0.0, "c": 0.06},
            {"id": "pool", "type": "fbm", "scale": 5, "octaves": 3, "gain": 0.45, "seed": 37},
            {"id": "glaze", "type": "ramp", "input": {"ref": "pool"}, "stops": [[0.0, "#1f5a78"], [0.55, "#3284a3"], [1.0, "#7ab8cc"]]},
            {"id": "glaze_cr", "type": "mix", "a": "#183647", "b": {"ref": "glaze"}, "factor": {"ref": "cr_line"}},
            {"id": "col", "type": "mix", "a": "#c7c0b2", "b": {"ref": "glaze_cr"}, "factor": {"ref": "tile", "port": "mask"}},
            {"id": "h_cr", "type": "math", "op": "mul", "a": {"ref": "cr_line"}, "b": 0.08},
            {"id": "h", "type": "mix", "a": 0.1, "b": {"ref": "tile", "port": "height"}, "factor": {"ref": "tile", "port": "mask"}},
            {"id": "h_all", "type": "math", "op": "sub", "a": {"ref": "h"}, "b": {"ref": "h_cr"}},
            {"id": "h_cl", "type": "math", "op": "clamp", "a": {"ref": "h_all"}, "b": 0.0, "c": 1.0},
            {"id": "rough", "type": "mix", "a": 0.86, "b": 0.13, "factor": {"ref": "tile", "port": "mask"}},
            {"id": "nrm", "type": "height_to_normal", "height": {"ref": "h_cl"}, "strength": 4.2},
            {"id": "ao", "type": "ao_from_height", "height": {"ref": "h_cl"}, "strength": 1.0, "radius": 0.02},
            {
                "id": "out", "type": "surface", "role": "world",
                "base_color": {"ref": "col"}, "roughness": {"ref": "rough"},
                "metallic": 0.0, "ao": {"ref": "ao"}, "height": {"ref": "h_cl"},
                "normal": {"ref": "nrm"}, "ink": 0.9,
            },
        ],
    },
    "wet_cobble": {
        "name": "wet_cobble",
        "nodes": [
            {"id": "cell", "type": "voronoi", "scale": 6, "jitter": 0.88, "seed": 43},
            {"id": "grain", "type": "fbm", "scale": 10, "octaves": 5, "gain": 0.55, "seed": 59},
            {"id": "dome", "type": "math", "op": "smoothstep", "a": {"ref": "cell", "port": "edge"}, "b": 0.02, "c": 0.24},
            {"id": "h_g", "type": "math", "op": "mul", "a": {"ref": "grain"}, "b": 0.22},
            {"id": "h", "type": "math", "op": "add", "a": {"ref": "dome"}, "b": {"ref": "h_g"}},
            {"id": "h_cl", "type": "math", "op": "clamp", "a": {"ref": "h"}, "b": 0.0, "c": 1.0},
            {"id": "wet", "type": "math", "op": "smoothstep", "a": {"ref": "h_cl"}, "b": 0.18, "c": 0.42},
            {"id": "stone_c", "type": "ramp", "input": {"ref": "cell", "port": "id"}, "stops": [[0.0, "#474c54"], [0.5, "#636a73"], [1.0, "#7c828a"]]},
            {"id": "stone_g", "type": "mix", "mode": "mul", "a": {"ref": "stone_c"}, "b": {"ref": "grain"}, "factor": 0.4},
            {"id": "col", "type": "mix", "a": "#1e2228", "b": {"ref": "stone_g"}, "factor": {"ref": "wet"}},
            {"id": "rough", "type": "mix", "a": 0.08, "b": 0.52, "factor": {"ref": "wet"}},
            {"id": "nrm", "type": "height_to_normal", "height": {"ref": "h_cl"}, "strength": 6.0},
            {"id": "ao", "type": "ao_from_height", "height": {"ref": "h_cl"}, "strength": 1.4, "radius": 0.025},
            {
                "id": "out", "type": "surface", "role": "world",
                "base_color": {"ref": "col"}, "roughness": {"ref": "rough"},
                "metallic": 0.0, "ao": {"ref": "ao"}, "height": {"ref": "h_cl"},
                "normal": {"ref": "nrm"}, "ink": 1.0,
            },
        ],
    },
    "crystal_gem": {
        "name": "crystal_gem",
        "nodes": [
            {"id": "fac", "type": "voronoi", "scale": 7, "jitter": 0.95, "seed": 71},
            {"id": "shim", "type": "fbm", "scale": 8, "octaves": 4, "gain": 0.5, "ridge": True, "seed": 83},
            {"id": "edge_m", "type": "math", "op": "smoothstep", "a": {"ref": "fac", "port": "edge"}, "b": 0.0, "c": 0.08},
            {"id": "gem_c", "type": "ramp", "input": {"ref": "fac", "port": "id"}, "stops": [[0.0, "#1d5fa8"], [0.45, "#3a9be8"], [0.8, "#7fd6ff"], [1.0, "#b8efff"]]},
            {"id": "col", "type": "mix", "a": "#e8fbff", "b": {"ref": "gem_c"}, "factor": {"ref": "edge_m"}},
            {"id": "h", "type": "mix", "a": 0.92, "b": {"ref": "fac", "port": "id"}, "factor": {"ref": "edge_m"}},
            {"id": "rough", "type": "level", "input": {"ref": "shim"}, "in_low": 0.0, "in_high": 1.0, "out_low": 0.05, "out_high": 0.16},
            {"id": "emit_m", "type": "math", "op": "mul", "a": {"ref": "shim"}, "b": 0.45},
            {"id": "emit_c", "type": "mix", "a": "#0d2f5e", "b": "#6ee2ff", "factor": {"ref": "emit_m"}},
            {"id": "nrm", "type": "height_to_normal", "height": {"ref": "h"}, "strength": 5.2},
            {"id": "ao", "type": "ao_from_height", "height": {"ref": "h"}, "strength": 0.5, "radius": 0.015},
            {
                "id": "out", "type": "surface", "role": "metal",
                "base_color": {"ref": "col"}, "roughness": {"ref": "rough"},
                "metallic": 0.15, "ao": {"ref": "ao"}, "height": {"ref": "h"},
                "normal": {"ref": "nrm"}, "emission": {"ref": "emit_c"},
                "emission_strength": 0.35, "alpha": 0.86, "through": 0.45, "ink": 0.7,
            },
        ],
    },
}


PRESETS.update(weathering.PRESETS)


def get_preset(name: str) -> dict:
    """標準プリセットの独立コピー（JSON 改変用）を返す。"""
    if name not in PRESETS:
        raise ValueError(f"未知のプリセット {name!r}。使用可能: {', '.join(PRESETS)}")
    return copy.deepcopy(PRESETS[name])
