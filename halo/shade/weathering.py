# Copyright (c) 2026 Lida
"""腐食（錆・孔食）の手続き型マップと、塗装鋼板プリセット。

依存は numpy のみ。graph.py から一方向に import される（ここから graph.py は参照しない）。

    corrosion(u, v, scale=5, seed=0, amount=0.5) -> dict(mask, height, roughness, metallic)
    PRESETS["weathered_steel"]                   -> 'corrosion' ノードを使う材質グラフ

UV は 1 を周期として完全に接続する。各マップは入力と同じ形状の float32 [0,1]。
"""
from __future__ import annotations

import math
from numbers import Integral, Real

import numpy as np

SCALE_MAX = 256          # 1タイルあたりの基本周波数の上限
_PERIOD_MAX = 1024       # 高オクターブの格子周期の上限（格子表のメモリ抑制）
_EDGE = 0.14             # 錆の境界の幅（正規化した腐食しやすさの単位）


def _lattice(period: int, seed: int, salt: int) -> np.ndarray:
    """周期格子 (period, period) の決定論的な乱数 [0,1)。"""
    key = np.uint32((seed * 0x9E3779B1 + salt * 0x85EBCA77) & 0xFFFFFFFF)
    axis = np.arange(period, dtype=np.uint32)
    h = (axis[None, :] * np.uint32(0x27D4EB2F)) ^ (axis[:, None] * np.uint32(0x165667B1)) ^ key
    for shift, factor in ((15, 0x2C1B3C6D), (12, 0x297A2D39)):
        h = (h ^ (h >> np.uint32(shift))) * np.uint32(factor)
    h ^= h >> np.uint32(15)
    return (h >> np.uint32(8)).astype(np.float32) * np.float32(2.0 ** -24)


def _cells(u: np.ndarray, v: np.ndarray, period: int):
    """UV → 格子番号とセル内座標。"""
    x, y = u * period, v * period
    fx, fy = np.floor(x), np.floor(y)
    return fx.astype(np.int32), fy.astype(np.int32), x - fx, y - fy


def _gradient_noise(u, v, period: int, seed: int, salt: int) -> np.ndarray:
    """周期勾配ノイズ（平均はほぼ 0、範囲はおよそ ±0.7）。"""
    ix, iy, x, y = _cells(u, v, period)
    angle = _lattice(period, seed, salt) * np.float32(2.0 * math.pi)
    gx, gy = np.cos(angle), np.sin(angle)
    x0, x1 = ix % period, (ix + 1) % period
    y0, y1 = iy % period, (iy + 1) % period

    def corner(cy, cx, dx, dy):
        return gx[cy, cx] * dx + gy[cy, cx] * dy

    sx = x * x * x * (x * (x * 6.0 - 15.0) + 10.0)
    sy = y * y * y * (y * (y * 6.0 - 15.0) + 10.0)
    top = corner(y0, x0, x, y)
    top += (corner(y0, x1, x - 1.0, y) - top) * sx
    low = corner(y1, x0, x, y - 1.0)
    low += (corner(y1, x1, x - 1.0, y - 1.0) - low) * sx
    return top + (low - top) * sy


def _fractal(u, v, period: int, seed: int, salt: int, octaves: int, gain: float) -> np.ndarray:
    """オクターブ合成。二乗和で正規化し、段数によらず振れ幅を揃える。"""
    total = np.zeros(u.shape, dtype=np.float32)
    amp, power = 1.0, 0.0
    for i in range(octaves):
        total += amp * _gradient_noise(u, v, min(period << i, _PERIOD_MAX), seed, salt + i)
        power += amp * amp
        amp *= gain
    return total / math.sqrt(power)


def _pits(u, v, period: int, seed: int, salt: int, density: float) -> np.ndarray:
    """半径と深さがばらつく孔食 [0,1]（1 が最深）。半径は 1 セル未満なので 3x3 探索で足りる。"""
    period = min(period, _PERIOD_MAX)
    ix, iy, x, y = _cells(u, v, period)
    cx, cy, size, depth, chance = (_lattice(period, seed, salt + i) for i in range(5))
    inv_r2 = 1.0 / np.square(0.14 + 0.38 * size * size)
    depth = np.where(chance < density, 0.35 + 0.65 * depth, 0.0).astype(np.float32)
    out = np.zeros(u.shape, dtype=np.float32)
    for oy in (-1, 0, 1):
        jy = (iy + oy) % period
        for ox in (-1, 0, 1):
            jx = (ix + ox) % period
            dx, dy = cx[jy, jx] + ox - x, cy[jy, jx] + oy - y
            bowl = np.maximum(1.0 - (dx * dx + dy * dy) * inv_r2[jy, jx], 0.0)
            np.maximum(out, depth[jy, jx] * np.sqrt(bowl) * bowl, out=out)
    return out


def _check_uv(value, label: str) -> np.ndarray:
    try:
        arr = np.asarray(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"corrosion.{label}: 数値配列が必要です") from exc
    if arr.dtype.kind not in "fiu":
        raise ValueError(f"corrosion.{label}: 実数の数値配列が必要です")
    if not np.isfinite(arr).all():
        raise ValueError(f"corrosion.{label}: 有限の値が必要です（NaN・無限大は不可）")
    # 倍精度で折り返してから単精度へ落とし、周期境界の両側を同じ値にする
    return np.mod(arr.astype(np.float64), 1.0).astype(np.float32)


def corrosion(u, v, scale: int = 5, seed: int = 0, amount: float = 0.5) -> dict[str, np.ndarray]:
    """UV 配列から腐食マップを作る。不正な値には ValueError を送出する。

    scale  : 1タイルあたりの錆斑の基本周波数（1〜256 の整数）
    seed   : 乱数の種（整数、負値も可）
    amount : 腐食の進行度 [0,1]。0 は無錆、1 は全面錆。mask は amount に対し単調に増える。

    戻り値（素地は裸の鋼を想定）:
        mask      : 錆の被覆率
        height    : 素地の面を 0.5 とする相対高さ（錆の盛り上がりは上、孔食は下）
        roughness : 無錆 0.30 → 錆 0.72〜0.98
        metallic  : 無錆 1 → 錆 0
    """
    uu, vv = _check_uv(u, "u"), _check_uv(v, "v")
    if uu.shape != vv.shape:
        raise ValueError(f"corrosion: u と v の形状が一致しません（{uu.shape} と {vv.shape}）")
    if isinstance(scale, bool) or not isinstance(scale, Integral) or not 1 <= scale <= SCALE_MAX:
        raise ValueError(f"corrosion.scale: 1〜{SCALE_MAX} の整数が必要です（値={scale!r}）")
    if isinstance(seed, bool) or not isinstance(seed, Integral):
        raise ValueError(f"corrosion.seed: 整数が必要です（値={seed!r}）")
    if isinstance(amount, bool) or not isinstance(amount, Real) or not 0.0 <= amount <= 1.0:
        raise ValueError(f"corrosion.amount: 0.0〜1.0 の数値が必要です（値={amount!r}）")
    scale, seed, amount = int(scale), int(seed), float(amount)

    # 座標を周期ノイズで歪ませ、斑の輪郭を不規則にする（変位も周期的なので継ぎ目は出ない）
    # 孔食と粒は弱い歪みに留め、流れたような引き伸ばしを避ける
    bend_u = _fractal(uu, vv, scale, seed, 10, 4, 0.5) / scale
    bend_v = _fractal(uu, vv, scale, seed, 20, 4, 0.5) / scale
    wu, wv = np.mod(uu + 0.24 * bend_u, 1.0), np.mod(vv + 0.24 * bend_v, 1.0)
    pu, pv = np.mod(uu + 0.07 * bend_u, 1.0), np.mod(vv + 0.07 * bend_v, 1.0)

    patches = _fractal(wu, wv, scale, seed, 30, 6, 0.66)
    grain = _fractal(pu, pv, scale * 10, seed, 50, 4, 0.8)
    pits = np.maximum(_pits(pu, pv, scale * 5, seed, 70, 0.5),
                      0.7 * _pits(pu, pv, scale * 13, seed, 80, 0.65))

    # 腐食しやすさ (0,1)。amount に依存しないので、しきい値の移動だけで単調性が保てる。
    # tanh で分布をほぼ一様にし、amount と平均被覆率を近づける。
    raw = patches.astype(np.float64) + 0.22 * pits
    tendency = 0.5 + 0.5 * np.tanh((raw - 0.03) * 3.6)
    t = np.clip((tendency - 1.0 + amount * (1.0 + _EDGE)) / _EDGE, 0.0, 1.0)
    mask = t * t * (3.0 - 2.0 * t)

    crust = np.clip(0.5 + 0.6 * patches + 0.35 * grain, 0.0, 1.0)
    height = 0.5 + mask * (0.06 + 0.26 * crust - 0.48 * pits)
    rust_rough = np.clip(0.86 + 0.16 * grain + 0.08 * pits, 0.72, 0.98)
    maps = {
        "mask": mask,
        "height": height,
        "roughness": 0.30 + (rust_rough - 0.30) * mask,
        "metallic": 1.0 - mask,
    }
    return {k: np.clip(m, 0.0, 1.0).astype(np.float32) for k, m in maps.items()}


def _r(node: str, port: str | None = None) -> dict:
    return {"ref": node} if port is None else {"ref": node, "port": port}


# 塗膜 → 下塗り → 露出した鋼 → 錆 の層を、腐食 mask の値で切り替える。
# stain は rust と同じ scale/seed で amount だけ大きいため、必ず錆を囲む「にじみ」になる。
PRESETS: dict[str, dict] = {
    "weathered_steel": {
        "name": "weathered_steel",
        "nodes": [
            {"id": "rust", "type": "corrosion", "scale": 5, "amount": 0.36, "seed": 27},
            {"id": "stain", "type": "corrosion", "scale": 5, "amount": 0.52, "seed": 27},
            {"id": "tone", "type": "fbm", "scale": 3, "octaves": 5, "gain": 0.55, "seed": 61},
            {"id": "speck", "type": "fbm", "scale": 24, "octaves": 4, "gain": 0.65, "seed": 73},
            {"id": "peel", "type": "noise", "scale": 90, "seed": 89},
            {"id": "chip", "type": "math", "op": "smoothstep", "a": _r("rust"), "b": 0.04, "c": 0.22},
            # 色
            {"id": "paint", "type": "ramp", "input": _r("tone"), "stops": [[0.2, "#285d63"], [0.5, "#34747a"], [0.8, "#4b8a8c"]]},
            {"id": "stain_f", "type": "math", "op": "mul", "a": _r("stain"), "b": 0.42},
            {"id": "paint_st", "type": "mix", "a": _r("paint"), "b": "#6d4a2c", "factor": _r("stain_f")},
            {"id": "rust_mix", "type": "mix", "a": _r("speck"), "b": _r("rust", "height"), "factor": 0.45},
            {"id": "rust_c", "type": "ramp", "input": _r("rust_mix"), "stops": [[0.3, "#2a1712"], [0.45, "#552b1b"], [0.57, "#804426"], [0.72, "#a56634"]]},
            {"id": "metal_c", "type": "ramp", "input": _r("rust"), "stops": [[0.0, "#a39c8e"], [0.25, "#858482"], [0.45, "#77726c"]]},
            {"id": "rust_f", "type": "math", "op": "smoothstep", "a": _r("rust"), "b": 0.3, "c": 0.7},
            {"id": "under", "type": "mix", "a": _r("metal_c"), "b": _r("rust_c"), "factor": _r("rust_f")},
            {"id": "col", "type": "mix", "a": _r("paint_st"), "b": _r("under"), "factor": _r("chip")},
            # 粗さ・金属度（塗膜は非金属、金属が見えるのは剥がれた縁だけ）
            {"id": "paint_r0", "type": "level", "input": _r("tone"), "in_low": 0.2, "in_high": 0.8, "out_low": 0.34, "out_high": 0.48},
            {"id": "paint_r", "type": "mix", "a": _r("paint_r0"), "b": 0.68, "factor": _r("stain_f")},
            {"id": "rough", "type": "mix", "a": _r("paint_r"), "b": _r("rust", "roughness"), "factor": _r("chip")},
            {"id": "metal", "type": "math", "op": "mul", "a": _r("chip"), "b": _r("rust", "metallic")},
            # 高さ（塗膜の厚み + 錆の凹凸 + ごく弱いゆず肌）
            {"id": "paint_h", "type": "level", "input": _r("peel"), "out_low": 0.19, "out_high": 0.21},
            {"id": "film", "type": "mix", "a": _r("paint_h"), "b": 0.0, "factor": _r("chip")},
            {"id": "base_h", "type": "math", "op": "mul", "a": _r("rust", "height"), "b": 0.8},
            {"id": "h", "type": "math", "op": "add", "a": _r("base_h"), "b": _r("film")},
            {"id": "nrm", "type": "height_to_normal", "height": _r("h"), "strength": 5.0},
            {"id": "ao", "type": "ao_from_height", "height": _r("h"), "strength": 1.3, "radius": 0.012},
            {
                "id": "out", "type": "surface", "role": "world",
                "base_color": _r("col"), "roughness": _r("rough"),
                "metallic": _r("metal"), "ao": _r("ao"), "height": _r("h"),
                "normal": _r("nrm"), "ink": 0.95,
            },
        ],
    },
}
