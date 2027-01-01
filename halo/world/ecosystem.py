# Copyright (c) 2026 Lida
"""R27: 経年変化と生態系シミュレーション（純Python + NumPy、Windows / macOS / Linux 共通）。

R25（halo.world.climate.Climate）の環境状態を入力に、区画（chunk_of）ごとの
  - 日照・水分・落葉堆積・石/木の風化
  - 植生個体の成長・老化・枯死・実生（新規配置）
を決定論的かつ処理順非依存で更新する。

R22（streaming.chunk_of / ChunkEditLog）・R23（scatter.ExclusionZone）と直接連携し、
二重更新 0・負の堆積量 0・禁止領域への新規配置 0・アンロード→再読込での突然若返り 0 を保証する。
"""
from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass, field
import json
import math
from pathlib import Path
from typing import Any, Callable

import numpy as np

from .scatter import ExclusionZone
from .streaming import ChunkEditLog, ChunkId, chunk_of

ECO_SCHEMA_VERSION = 1

# 種別ごとの生理パラメータ（日単位・基準値）
SPECIES_PARAMS: dict[str, dict[str, float]] = {
    "tree": {
        "sun_opt": 0.78,
        "sun_tol": 0.55,
        "moist_opt": 0.62,
        "moist_tol": 0.52,
        "growth_rate": 0.0022,
        "max_age_days": 1800.0,
        "litter_rate": 0.012,
        "seed_prob": 0.045,
        "regrow_vigor_min": 0.48,
    },
    "bush": {
        "sun_opt": 0.65,
        "sun_tol": 0.55,
        "moist_opt": 0.58,
        "moist_tol": 0.50,
        "growth_rate": 0.0040,
        "max_age_days": 900.0,
        "litter_rate": 0.008,
        "seed_prob": 0.075,
        "regrow_vigor_min": 0.45,
    },
    "grass": {
        "sun_opt": 0.72,
        "sun_tol": 0.58,
        "moist_opt": 0.55,
        "moist_tol": 0.48,
        "growth_rate": 0.0100,
        "max_age_days": 420.0,
        "litter_rate": 0.005,
        "seed_prob": 0.140,
        "regrow_vigor_min": 0.42,
    },
    "moss": {
        "sun_opt": 0.25,
        "sun_tol": 0.45,
        "moist_opt": 0.85,
        "moist_tol": 0.45,
        "growth_rate": 0.0055,
        "max_age_days": 1200.0,
        "litter_rate": 0.001,
        "seed_prob": 0.090,
        "regrow_vigor_min": 0.40,
    },
}

_SEASON_TEMP = {"spring": 16.0, "summer": 27.0, "autumn": 14.0, "winter": 2.0}


class EcosystemError(ValueError):
    """R27 生態系・経年変化の入力・状態検証エラー。"""


def _is_num(v: Any) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(float(v))


def _check_float(v: Any, name: str, *, lo: float | None = None, hi: float | None = None, strict_lo: bool = False) -> float:
    if not _is_num(v):
        raise EcosystemError(f"{name} は有限な数値が必要です: {v!r}")
    f = float(v)
    if lo is not None:
        if (strict_lo and f <= lo) or (not strict_lo and f < lo):
            op = ">" if strict_lo else ">="
            raise EcosystemError(f"{name} は {op} {lo} が必要です: {f}")
    if hi is not None and f > hi:
        raise EcosystemError(f"{name} は <= {hi} が必要です: {f}")
    return f


def _check_int(v: Any, name: str, *, lo: int | None = None, hi: int | None = None) -> int:
    if isinstance(v, bool) or not isinstance(v, int):
        raise EcosystemError(f"{name} は整数が必要です: {v!r}")
    if lo is not None and v < lo:
        raise EcosystemError(f"{name} は {lo} 以上が必要です: {v}")
    if hi is not None and v > hi:
        raise EcosystemError(f"{name} は {hi} 以下が必要です: {v}")
    return v


def _check_keys(raw: Any, allowed: set[str], required: set[str], where: str) -> dict[str, Any]:
    if not isinstance(raw, dict):
        raise EcosystemError(f"{where} は dict が必要です: {type(raw).__name__}")
    extra = set(raw.keys()) - allowed
    if extra:
        raise EcosystemError(f"{where} に未知のキーがあります: {sorted(extra)}")
    missing = required - set(raw.keys())
    if missing:
        raise EcosystemError(f"{where} に必須キーが不足しています: {sorted(missing)}")
    return raw


def _zigzag_u32(v: int) -> int:
    """符号付き整数を SeedSequence 用の非負整数へ全単射変換する。"""
    return (v << 1) if v >= 0 else ((-v << 1) - 1)


def _clamp01(x: float) -> float:
    return 0.0 if x < 0.0 else (1.0 if x > 1.0 else x)


def _eco_item_id(cid: ChunkId) -> str:
    return f"__eco__:{cid[0]},{cid[1]}"


@dataclass
class EcoConfig:
    """生態系・経年変化シミュレーションの設定（JSON 往復対応）。"""

    chunk_size: float = 20.0
    grid_res: int = 8
    time_scale: float = 1.0
    seed: int = 2701
    max_litter: float = 10.0
    max_plants_per_chunk: int = 64
    bounds: tuple[float, float, float, float] | None = None

    def __post_init__(self) -> None:
        self.chunk_size = _check_float(self.chunk_size, "EcoConfig.chunk_size", lo=0.0, strict_lo=True)
        self.grid_res = _check_int(self.grid_res, "EcoConfig.grid_res", lo=2, hi=128)
        self.time_scale = _check_float(self.time_scale, "EcoConfig.time_scale", lo=0.0, strict_lo=True)
        self.seed = _check_int(self.seed, "EcoConfig.seed", lo=0)
        self.max_litter = _check_float(self.max_litter, "EcoConfig.max_litter", lo=0.0)
        self.max_plants_per_chunk = _check_int(self.max_plants_per_chunk, "EcoConfig.max_plants_per_chunk", lo=0, hi=4096)
        if self.bounds is not None:
            if not isinstance(self.bounds, (list, tuple)) or len(self.bounds) != 4:
                raise EcosystemError(f"EcoConfig.bounds は (xmin, ymin, xmax, ymax) が必要です: {self.bounds!r}")
            x0, y0, x1, y1 = (_check_float(v, f"EcoConfig.bounds[{i}]") for i, v in enumerate(self.bounds))
            if x1 <= x0 or y1 <= y0:
                raise EcosystemError(f"EcoConfig.bounds は xmax>xmin かつ ymax>ymin が必要です: {self.bounds!r}")
            self.bounds = (x0, y0, x1, y1)

    def to_dict(self) -> dict[str, Any]:
        return {
            "chunk_size": float(self.chunk_size),
            "grid_res": int(self.grid_res),
            "time_scale": float(self.time_scale),
            "seed": int(self.seed),
            "max_litter": float(self.max_litter),
            "max_plants_per_chunk": int(self.max_plants_per_chunk),
            "bounds": None if self.bounds is None else [float(v) for v in self.bounds],
        }

    @classmethod
    def from_dict(cls, raw: Any) -> "EcoConfig":
        allowed = {"chunk_size", "grid_res", "time_scale", "seed", "max_litter", "max_plants_per_chunk", "bounds"}
        d = _check_keys(raw, allowed, {"chunk_size", "grid_res", "time_scale", "seed"}, "EcoConfig")
        return cls(
            chunk_size=d["chunk_size"],
            grid_res=d["grid_res"],
            time_scale=d["time_scale"],
            seed=d["seed"],
            max_litter=d.get("max_litter", 10.0),
            max_plants_per_chunk=d.get("max_plants_per_chunk", 64),
            bounds=d.get("bounds"),
        )


@dataclass
class Plant:
    """単一の植生個体。"""

    id: str
    x: float
    y: float
    z: float
    species: str
    age_days: float = 0.0
    growth: float = 0.1
    vigor: float = 0.8
    alive: bool = True
    source: str = "initial"

    def __post_init__(self) -> None:
        if not isinstance(self.id, str) or not self.id.strip():
            raise EcosystemError(f"Plant.id は空でない文字列が必要です: {self.id!r}")
        if self.species not in SPECIES_PARAMS:
            raise EcosystemError(f"Plant.species が未対応です: {self.species!r}")
        if self.source not in ("initial", "regrown"):
            raise EcosystemError(f"Plant.source は 'initial' または 'regrown' が必要です: {self.source!r}")
        if not isinstance(self.alive, bool):
            raise EcosystemError(f"Plant.alive は bool が必要です: {self.alive!r}")
        self.x = _check_float(self.x, "Plant.x")
        self.y = _check_float(self.y, "Plant.y")
        self.z = _check_float(self.z, "Plant.z")
        self.age_days = _check_float(self.age_days, "Plant.age_days", lo=0.0)
        self.growth = _check_float(self.growth, "Plant.growth", lo=0.0, hi=1.0)
        self.vigor = _check_float(self.vigor, "Plant.vigor", lo=0.0, hi=1.0)

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "x": float(self.x),
            "y": float(self.y),
            "z": float(self.z),
            "species": self.species,
            "age_days": float(self.age_days),
            "growth": float(self.growth),
            "vigor": float(self.vigor),
            "alive": bool(self.alive),
            "source": self.source,
        }

    @classmethod
    def from_dict(cls, raw: Any) -> "Plant":
        allowed = {"id", "x", "y", "z", "species", "age_days", "growth", "vigor", "alive", "source"}
        required = {"id", "x", "y", "z", "species"}
        d = _check_keys(raw, allowed, required, "Plant")
        return cls(
            id=d["id"],
            x=d["x"],
            y=d["y"],
            z=d["z"],
            species=d["species"],
            age_days=d.get("age_days", 0.0),
            growth=d.get("growth", 0.1),
            vigor=d.get("vigor", 0.8),
            alive=d.get("alive", True),
            source=d.get("source", "initial"),
        )


def _validate_grid(arr_raw: Any, grid_res: int, name: str, lo: float, hi: float) -> np.ndarray:
    arr = np.asarray(arr_raw, dtype=np.float64)
    if arr.shape != (grid_res, grid_res) or not np.all(np.isfinite(arr)):
        raise EcosystemError(f"{name} は有限な ({grid_res}, {grid_res}) 配列が必要です: {arr.shape}")
    return np.clip(arr, lo, hi)


@dataclass
class ChunkEcoState:
    """区画 (cx, cy) の環境格子・風化度・植生個体一覧。"""

    cx: int
    cy: int
    grid_res: int
    sunlight: np.ndarray
    moisture: np.ndarray
    litter: np.ndarray
    weathering_stone: np.ndarray
    weathering_wood: np.ndarray
    plants: list[Plant] = field(default_factory=list)

    def __post_init__(self) -> None:
        self.cx = _check_int(self.cx, "ChunkEcoState.cx")
        self.cy = _check_int(self.cy, "ChunkEcoState.cy")
        self.grid_res = _check_int(self.grid_res, "ChunkEcoState.grid_res", lo=2, hi=128)
        self.sunlight = _validate_grid(self.sunlight, self.grid_res, "sunlight", 0.0, 1.0)
        self.moisture = _validate_grid(self.moisture, self.grid_res, "moisture", 0.0, 1.0)
        self.litter = np.maximum(_validate_grid(self.litter, self.grid_res, "litter", 0.0, 1e9), 0.0)
        self.weathering_stone = _validate_grid(self.weathering_stone, self.grid_res, "weathering_stone", 0.0, 1.0)
        self.weathering_wood = _validate_grid(self.weathering_wood, self.grid_res, "weathering_wood", 0.0, 1.0)

    @property
    def cid(self) -> ChunkId:
        return (self.cx, self.cy)

    def cell_of(self, x: float, y: float, chunk_size: float) -> tuple[int, int]:
        fx = (float(x) - self.cx * chunk_size) / chunk_size
        fy = (float(y) - self.cy * chunk_size) / chunk_size
        ix = min(max(int(math.floor(fx * self.grid_res)), 0), self.grid_res - 1)
        iy = min(max(int(math.floor(fy * self.grid_res)), 0), self.grid_res - 1)
        return ix, iy

    def to_dict(self) -> dict[str, Any]:
        sorted_plants = sorted(self.plants, key=lambda p: p.id)
        return {
            "cx": int(self.cx),
            "cy": int(self.cy),
            "grid_res": int(self.grid_res),
            "sunlight": self.sunlight.tolist(),
            "moisture": self.moisture.tolist(),
            "litter": self.litter.tolist(),
            "weathering_stone": self.weathering_stone.tolist(),
            "weathering_wood": self.weathering_wood.tolist(),
            "plants": [p.to_dict() for p in sorted_plants],
        }

    @classmethod
    def from_dict(cls, raw: Any, *, max_litter: float | None = None) -> "ChunkEcoState":
        allowed = {
            "cx", "cy", "grid_res", "sunlight", "moisture",
            "litter", "weathering_stone", "weathering_wood", "plants",
        }
        d = _check_keys(raw, allowed, allowed, "ChunkEcoState")
        if not isinstance(d["plants"], list):
            raise EcosystemError("ChunkEcoState.plants は list が必要です")
        litter_hi = 1e9 if max_litter is None else float(max_litter)
        state = cls(
            cx=d["cx"],
            cy=d["cy"],
            grid_res=d["grid_res"],
            sunlight=np.asarray(d["sunlight"], dtype=np.float64),
            moisture=np.asarray(d["moisture"], dtype=np.float64),
            litter=np.clip(np.asarray(d["litter"], dtype=np.float64), 0.0, litter_hi),
            weathering_stone=np.asarray(d["weathering_stone"], dtype=np.float64),
            weathering_wood=np.asarray(d["weathering_wood"], dtype=np.float64),
            plants=[Plant.from_dict(p) for p in d["plants"]],
        )
        return state


def normalize_climate_state(climate_state: dict[str, Any] | None) -> dict[str, float]:
    """R25 Climate.at(seconds) の戻り値または同等の環境辞書を正規化する。"""
    if climate_state is None:
        return {"rain": 0.0, "wet": 0.25, "snow": 0.0, "sun_power": 1.0, "temp": 18.0}
    if not isinstance(climate_state, dict):
        raise EcosystemError(f"climate_state は dict が必要です: {type(climate_state).__name__}")

    rain = _check_float(climate_state.get("rain", 0.0), "climate.rain", lo=0.0, hi=1.0)
    wet = _check_float(climate_state.get("wet", 0.0), "climate.wet", lo=0.0, hi=1.0)
    snow = _check_float(climate_state.get("snow", 0.0), "climate.snow", lo=0.0, hi=1.0)

    sky = climate_state.get("sky")
    if "sun_power" in climate_state:
        sun_power = _check_float(climate_state["sun_power"], "climate.sun_power", lo=0.0)
    elif isinstance(sky, dict) and "sun_power" in sky:
        sun_power = _check_float(sky["sun_power"], "climate.sky.sun_power", lo=0.0)
    else:
        sun_power = 2.4

    if "temp" in climate_state:
        temp = _check_float(climate_state["temp"], "climate.temp", lo=-60.0, hi=60.0)
    else:
        season = climate_state.get("season", "spring")
        temp = _SEASON_TEMP.get(str(season), 16.0)
        # 日差しで日中は少し暖かく、降雪時は低温側へ寄せる
        if snow > 0.0:
            temp = min(temp, 0.0)

    return {
        "rain": rain,
        "wet": wet,
        "snow": snow,
        "sun_power": sun_power,
        "temp": temp,
    }


def _habitat_suitability(species: str, sun_eff: float, moisture: float, temp: float) -> float:
    """日照・水分・気温から生育適合度 [0, 1] を返す。"""
    p = SPECIES_PARAMS[species]
    d_sun = abs(sun_eff - p["sun_opt"]) / max(p["sun_tol"], 1e-6)
    d_moist = abs(moisture - p["moist_opt"]) / max(p["moist_tol"], 1e-6)
    s_sun = max(0.0, 1.0 - d_sun * d_sun)
    s_moist = max(0.0, 1.0 - d_moist * d_moist)
    # 気温は 0℃〜35℃ で活性、厳冬・酷暑で低下
    if temp < 0.0:
        s_temp = 0.08
    elif temp < 12.0:
        s_temp = 0.25 + 0.75 * (temp / 12.0)
    elif temp <= 30.0:
        s_temp = 1.0
    else:
        s_temp = max(0.15, 1.0 - (temp - 30.0) / 20.0)
    return _clamp01(s_sun * s_moist * s_temp)


class EcosystemWorld:
    """区画単位の経年変化・生態系シミュレーションワールド。"""

    def __init__(
        self,
        config: EcoConfig | None = None,
        *,
        height_fn: Callable[[float, float], float] | None = None,
        exclusions: list[ExclusionZone | dict[str, Any]] | None = None,
        chunk_edit_log: ChunkEditLog | None = None,
    ) -> None:
        self.config = EcoConfig() if config is None else config
        if not isinstance(self.config, EcoConfig):
            raise EcosystemError("config は EcoConfig が必要です")
        self.height_fn = height_fn
        self.exclusions: list[ExclusionZone] = []
        self.chunk_edit_log = ChunkEditLog() if chunk_edit_log is None else chunk_edit_log
        self.chunks: dict[ChunkId, ChunkEcoState] = {}
        self.sim_days: float = 0.0
        self.step_index: int = 0
        self.applied_step_ids: list[str] = []
        self._applied_step_set: set[str] = set()

        for z in exclusions or ():
            self.add_exclusion(z)

    def _eval_height(self, x: float, y: float) -> float:
        if self.height_fn is None:
            return 0.0
        val = float(self.height_fn(float(x), float(y)))
        if not math.isfinite(val):
            raise EcosystemError(f"height_fn({x}, {y}) が非有限値を返しました: {val!r}")
        return val

    def add_exclusion(self, zone: ExclusionZone | dict[str, Any]) -> ExclusionZone:
        z = zone if isinstance(zone, ExclusionZone) else ExclusionZone.from_dict(zone)
        if any(old.id == z.id for old in self.exclusions):
            raise EcosystemError(f"禁止領域IDが重複しています: {z.id!r}")
        self.exclusions.append(z)
        return z

    def is_excluded(self, x: float, y: float, margin: float = 0.0) -> bool:
        for z in self.exclusions:
            if z.contains(x, y, margin=margin):
                return True
        return False

    def create_chunk(
        self,
        cx: int,
        cy: int,
        *,
        sunlight: float | np.ndarray = 0.75,
        moisture: float | np.ndarray = 0.55,
        litter: float | np.ndarray = 0.0,
        weathering_stone: float | np.ndarray = 0.0,
        weathering_wood: float | np.ndarray = 0.0,
        plants: list[Plant] | None = None,
    ) -> ChunkEcoState:
        """新規区画を作成してワールドへ登録する。"""
        r = self.config.grid_res
        to_arr = lambda v: np.full((r, r), float(v), dtype=np.float64) if _is_num(v) else np.asarray(v, dtype=np.float64).copy()
        st = ChunkEcoState(
            cx=cx,
            cy=cy,
            grid_res=r,
            sunlight=to_arr(sunlight),
            moisture=to_arr(moisture),
            litter=np.clip(to_arr(litter), 0.0, self.config.max_litter),
            weathering_stone=to_arr(weathering_stone),
            weathering_wood=to_arr(weathering_wood),
            plants=list(plants or ()),
        )
        self.add_chunk(st)
        return st

    def add_chunk(self, state: ChunkEcoState) -> ChunkEcoState:
        if not isinstance(state, ChunkEcoState):
            raise EcosystemError("state は ChunkEcoState が必要です")
        if state.grid_res != self.config.grid_res:
            raise EcosystemError(f"区画 grid_res ({state.grid_res}) が設定 ({self.config.grid_res}) と一致しません")
        self.chunks[state.cid] = state
        return state

    def add_plant(self, plant: Plant) -> Plant:
        if not isinstance(plant, Plant):
            raise EcosystemError("plant は Plant が必要です")
        cid = chunk_of(plant.x, plant.y, self.config.chunk_size)
        if cid not in self.chunks:
            raise EcosystemError(f"植物 {plant.id} の属する区画 {cid} が読み込まれていません")
        st = self.chunks[cid]
        if any(p.id == plant.id for p in st.plants):
            raise EcosystemError(f"植物IDが重複しています: {plant.id!r}")
        st.plants.append(plant)
        return plant

    def _in_bounds(self, x: float, y: float) -> bool:
        b = self.config.bounds
        if b is None:
            return True
        return b[0] <= x <= b[2] and b[1] <= y <= b[3]

    def step(self, dt_days: float, climate_state: dict[str, Any] | None, *, step_id: str | None = None) -> dict[str, Any]:
        """全読込区画を dt_days 日分進める（決定論・処理順非依存・step_id 重複抑止）。"""
        dt_raw = _check_float(dt_days, "dt_days", lo=0.0)
        clim = normalize_climate_state(climate_state)

        if step_id is not None:
            if not isinstance(step_id, str) or not step_id.strip():
                raise EcosystemError(f"step_id は空でない文字列が必要です: {step_id!r}")
            if step_id in self._applied_step_set:
                return {
                    "skipped_duplicate": True,
                    "step_id": step_id,
                    "sim_days": float(self.sim_days),
                    "step_index": int(self.step_index),
                    "spawned": 0,
                    "died": 0,
                }

        eff_dt = dt_raw * self.config.time_scale
        if eff_dt == 0.0:
            if step_id is not None:
                self.applied_step_ids.append(step_id)
                self._applied_step_set.add(step_id)
            return {
                "skipped_duplicate": False,
                "step_id": step_id,
                "sim_days": float(self.sim_days),
                "step_index": int(self.step_index),
                "spawned": 0,
                "died": 0,
            }

        self.step_index += 1
        self.sim_days += eff_dt
        cs = self.config.chunk_size
        max_lit = self.config.max_litter
        max_plants = self.config.max_plants_per_chunk

        # 気候由来係数
        rain = clim["rain"]
        wet = clim["wet"]
        snow = clim["snow"]
        sun_scale = min(max(clim["sun_power"] / 2.8, 0.15), 1.35)
        temp = clim["temp"]
        frost_factor = 1.6 if temp <= 1.0 or snow > 0.1 else 1.0

        total_spawned = 0
        total_died = 0

        # 区画更新順を (cx, cy) 昇順に固定して完全決定論・処理順独立を保証
        for cx, cy in sorted(self.chunks.keys()):
            st = self.chunks[(cx, cy)]
            r = st.grid_res
            rng = np.random.default_rng(
                np.random.SeedSequence([
                    self.config.seed,
                    _zigzag_u32(cx),
                    _zigzag_u32(cy),
                    self.step_index,
                ])
            )

            # 1. 水分更新（雨・濡れ流入 - 日照蒸発 - 排水）。日向ほど乾きやすく、日陰ほど湿りやすい
            inflow = (0.045 * rain + 0.020 * wet) * eff_dt
            evap_rate = (0.014 + 0.026 * st.sunlight * sun_scale) * (0.5 + 0.5 * max(temp, 0.0) / 25.0)
            drain_rate = 0.004
            rate = evap_rate + drain_rate
            st.moisture = np.clip(st.moisture * np.exp(-rate * eff_dt) + inflow, 0.0, 1.0)

            # 2. 落葉分解（水分・気温で分解速度が変化、負の堆積量 0 を保証）
            decomp_rate = 0.0018 * (0.35 + 1.15 * st.moisture) * (0.3 + 0.7 * max(temp, 0.0) / 22.0)
            st.litter = np.clip(st.litter * np.exp(-decomp_rate * eff_dt), 0.0, max_lit)

            # 3. 風化更新（単調増加・石は遅く木は速い・湿潤と日照/凍結の影響を受ける）
            stone_rate = 0.00042 * (0.25 + 1.25 * st.moisture + 0.4 * wet) * frost_factor
            wood_rate = 0.00095 * (0.20 + 1.10 * st.moisture + 0.65 * st.sunlight * sun_scale + 0.35 * wet)
            st.weathering_stone = np.clip(st.weathering_stone + (1.0 - st.weathering_stone) * (1.0 - np.exp(-stone_rate * eff_dt)), 0.0, 1.0)
            st.weathering_wood = np.clip(st.weathering_wood + (1.0 - st.weathering_wood) * (1.0 - np.exp(-wood_rate * eff_dt)), 0.0, 1.0)

            # 4. 植生個体の更新（ID昇順固定）
            litter_add = np.zeros((r, r), dtype=np.float64)
            plants_sorted = sorted(st.plants, key=lambda p: p.id)
            vigorous_parents: list[Plant] = []

            for p in plants_sorted:
                sp = SPECIES_PARAMS[p.species]
                ix, iy = st.cell_of(p.x, p.y, cs)
                sun_eff = float(st.sunlight[iy, ix]) * sun_scale
                moist = float(st.moisture[iy, ix])
                suit = _habitat_suitability(p.species, sun_eff, moist, temp)

                p.age_days += eff_dt
                if p.alive:
                    # 生育適合度に応じて活性度が追従（急変を緩和）
                    alpha = 1.0 - math.exp(-0.045 * eff_dt)
                    p.vigor = _clamp01(p.vigor + (suit - p.vigor) * alpha)
                    # 成長は適合度と活性度が高いほど速い
                    d_growth = sp["growth_rate"] * (0.15 + 0.85 * suit) * (0.2 + 0.8 * p.vigor) * eff_dt
                    p.growth = _clamp01(p.growth + d_growth)
                    # 落葉堆積
                    litter_add[iy, ix] += max(0.0, p.growth * sp["litter_rate"] * eff_dt)
                    # 枯死判定（老化寿命・深刻な乾燥/日照不足）
                    if p.age_days >= sp["max_age_days"] or p.vigor <= 0.04:
                        p.alive = False
                        p.vigor = 0.0
                        litter_add[iy, ix] += max(0.0, 0.12 * p.growth)
                        total_died += 1
                    elif p.growth >= 0.25 and p.vigor >= sp["regrow_vigor_min"]:
                        vigorous_parents.append(p)
                else:
                    # 枯死後もわずかに分解・落葉を返す（growth 下限は維持）
                    p.vigor = 0.0
                    litter_add[iy, ix] += max(0.0, 0.002 * p.growth * eff_dt)

            st.litter = np.clip(st.litter + litter_add, 0.0, max_lit)

            # 5. 実生（新規配置）: R23 ExclusionZone への侵入 0 を厳密保証
            room = max(0, max_plants - len(plants_sorted))
            if room > 0 and vigorous_parents:
                spawn_budget = min(room, 3)
                new_plants: list[Plant] = []
                slot = 0
                for parent in vigorous_parents:
                    if len(new_plants) >= spawn_budget:
                        break
                    sp = SPECIES_PARAMS[parent.species]
                    prob = 1.0 - math.exp(-sp["seed_prob"] * max(eff_dt, 0.0) / 30.0)
                    if float(rng.random()) >= prob:
                        continue
                    ang = float(rng.uniform(0.0, 2.0 * math.pi))
                    dist = float(rng.uniform(0.9, 4.2))
                    sx = parent.x + math.cos(ang) * dist
                    sy = parent.y + math.sin(ang) * dist
                    # 区画外へはみ出させない（処理順独立のため自区画内に限定）
                    if chunk_of(sx, sy, cs) != (cx, cy):
                        continue
                    if not self._in_bounds(sx, sy):
                        continue
                    # 禁止領域侵入 0 保証
                    if self.is_excluded(sx, sy):
                        continue
                    ix, iy = st.cell_of(sx, sy, cs)
                    s_suit = _habitat_suitability(parent.species, float(st.sunlight[iy, ix]) * sun_scale, float(st.moisture[iy, ix]), temp)
                    if s_suit < 0.30:
                        continue
                    sz = self._eval_height(sx, sy)
                    pid = f"p_{cx}_{cy}_{self.step_index}_{slot}"
                    slot += 1
                    new_plants.append(Plant(
                        id=pid,
                        x=sx,
                        y=sy,
                        z=sz,
                        species=parent.species,
                        age_days=0.0,
                        growth=0.08,
                        vigor=_clamp01(s_suit),
                        alive=True,
                        source="regrown",
                    ))
                plants_sorted.extend(new_plants)
                total_spawned += len(new_plants)

            st.plants = sorted(plants_sorted, key=lambda p: p.id)

        if step_id is not None:
            self.applied_step_ids.append(step_id)
            self._applied_step_set.add(step_id)

        return {
            "skipped_duplicate": False,
            "step_id": step_id,
            "sim_days": float(self.sim_days),
            "step_index": int(self.step_index),
            "spawned": total_spawned,
            "died": total_died,
        }

    def to_chunk_log_payload(self, cx: int, cy: int) -> dict[str, Any]:
        """区画状態を R22 ChunkEditLog 互換形式で保存して返す。"""
        cid = (int(cx), int(cy))
        if cid not in self.chunks:
            raise EcosystemError(f"区画 {cid} は読み込まれていません")
        st = self.chunks[cid]
        eco_dict = st.to_dict()
        item = {
            "id": _eco_item_id(cid),
            "kind": "eco_state",
            "x": (cid[0] + 0.5) * self.config.chunk_size,
            "y": (cid[1] + 0.5) * self.config.chunk_size,
            "eco": eco_dict,
        }
        self.chunk_edit_log.add_placement(item, self.config.chunk_size, hand_placed=True)
        return eco_dict

    def unload_chunk(self, cx: int, cy: int) -> dict[str, Any]:
        """区画状態を ChunkEditLog へ永続化してメモリから解放する。"""
        cid = (int(cx), int(cy))
        payload = self.to_chunk_log_payload(cid[0], cid[1])
        del self.chunks[cid]
        return payload

    def reload_chunk(self, cx: int, cy: int, *, payload: dict[str, Any] | None = None) -> ChunkEcoState:
        """ChunkEditLog または明示 payload から区画状態を復元する（突然若返り 0）。"""
        cid = (int(cx), int(cy))
        if payload is None:
            ck = f"{cid[0]},{cid[1]}"
            eid = _eco_item_id(cid)
            bucket = self.chunk_edit_log.added.get(ck, [])
            found = next((x.get("eco") for x in bucket if x.get("id") == eid), None)
            if found is None:
                raise EcosystemError(f"ChunkEditLog に区画 {cid} の生態系記録がありません")
            payload = found
        st = ChunkEcoState.from_dict(payload, max_litter=self.config.max_litter)
        if st.cid != cid:
            raise EcosystemError(f"復元 payload の区画 {st.cid} が指定 {cid} と一致しません")
        self.chunks[cid] = st
        return st

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": ECO_SCHEMA_VERSION,
            "config": self.config.to_dict(),
            "sim_days": float(self.sim_days),
            "step_index": int(self.step_index),
            "applied_step_ids": list(self.applied_step_ids),
            "exclusions": [z.to_dict() for z in self.exclusions],
            "chunk_edit_log": self.chunk_edit_log.to_dict(),
            "chunks": [self.chunks[cid].to_dict() for cid in sorted(self.chunks.keys())],
        }

    @classmethod
    def from_dict(
        cls,
        raw: Any,
        *,
        height_fn: Callable[[float, float], float] | None = None,
    ) -> "EcosystemWorld":
        allowed = {
            "schema_version", "config", "sim_days", "step_index",
            "applied_step_ids", "exclusions", "chunk_edit_log", "chunks",
        }
        d = _check_keys(raw, allowed, allowed, "EcosystemWorld")
        ver = _check_int(d["schema_version"], "schema_version", lo=1)
        if ver != ECO_SCHEMA_VERSION:
            raise EcosystemError(f"未対応の schema_version です: {ver}")
        cfg = EcoConfig.from_dict(d["config"])
        sim_days = _check_float(d["sim_days"], "sim_days", lo=0.0)
        step_index = _check_int(d["step_index"], "step_index", lo=0)
        if not isinstance(d["applied_step_ids"], list) or not all(isinstance(s, str) for s in d["applied_step_ids"]):
            raise EcosystemError("applied_step_ids は文字列リストが必要です")
        if not isinstance(d["exclusions"], list):
            raise EcosystemError("exclusions は list が必要です")
        if not isinstance(d["chunks"], list):
            raise EcosystemError("chunks は list が必要です")
        try:
            edit_log = ChunkEditLog.from_dict(d["chunk_edit_log"])
        except Exception as exc:
            raise EcosystemError(f"chunk_edit_log を復元できません: {exc}") from exc

        world = cls(config=cfg, height_fn=height_fn, exclusions=d["exclusions"], chunk_edit_log=edit_log)
        world.sim_days = sim_days
        world.step_index = step_index
        world.applied_step_ids = list(d["applied_step_ids"])
        world._applied_step_set = set(world.applied_step_ids)
        for craw in d["chunks"]:
            world.add_chunk(ChunkEcoState.from_dict(craw, max_litter=cfg.max_litter))
        return world

    def save_json(self, path: str | Path) -> Path:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(self.to_dict(), ensure_ascii=False, indent=2), encoding="utf-8")
        return p

    @classmethod
    def load_json(
        cls,
        path: str | Path,
        *,
        height_fn: Callable[[float, float], float] | None = None,
    ) -> "EcosystemWorld":
        p = Path(path)
        if not p.is_file():
            raise EcosystemError(f"ファイルが見つかりません: {p}")
        try:
            raw = json.loads(p.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise EcosystemError(f"JSON を読み込めません ({p}): {exc}") from exc
        return cls.from_dict(raw, height_fn=height_fn)
