# Copyright (c) 2026 Lida
"""複数段LOD（3段以上を含む任意段数）の検証・距離選択・補間・管理ロジック。

Python標準ライブラリと NumPy のみで構成し、描画器・作品・DLLには依存しない。
"""
import math
import numpy as np

VALID_TARGETS = ("film", "game", "physics")
_LEGACY_ERROR = "lod は 0 < near < far の距離（m）を指定してください"
DEFAULT_VERTEX_BYTES = 84  # render.VTX.itemsize（p/n/sn/uv/c/ink/w/j）
DEFAULT_INDEX_BYTES = 4    # int32 / uint32 1要素あたり


def _is_number(value):
    return type(value) in (int, float)


def _is_finite_number(value):
    return _is_number(value) and math.isfinite(value)


def _rotz(deg):
    a = math.radians(float(deg))
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=float)


def mesh_gpu_bytes(part, vertex_bytes=DEFAULT_VERTEX_BYTES, index_bytes=DEFAULT_INDEX_BYTES):
    """部品の頂点バッファ＋インデックスバッファの概算GPUバイト数を返す。"""
    v_count = len(part.V)
    t = getattr(part, "T", None)
    i_count = int(np.asarray(t).size) if t is not None else 0
    return int(v_count) * int(vertex_bytes) + i_count * int(index_bytes)


def validate_lod_spec(lod, step_count=0):
    """LOD指定を検証し、検証済みの設定辞書（コピー）を返す。

    - 既存2段形式: {"near": float, "far": float, "blend"?: bool}
    - 複数段形式: {
          "levels": [
              {"max_distance": float, "cursor"?: int, "target"?: str},
              ...,
              {"cursor"?: int, "target"?: str},
          ],
          "hysteresis"?: float,
          "blend"?: bool,
          "lazy"?: bool,
      }
    """
    if type(step_count) is not int or step_count < 0:
        raise ValueError("step_count は0以上の整数を指定してください")
    if not isinstance(lod, dict):
        raise ValueError(_LEGACY_ERROR)

    # 既存2段形式（完全互換維持）
    if "levels" not in lod:
        if (
            set(lod) - {"blend"} != {"near", "far"}
            or type(lod.get("blend", False)) is not bool
            or any(not _is_finite_number(lod[k]) for k in ("near", "far"))
            or not 0 < lod["near"] < lod["far"]
        ):
            raise ValueError(_LEGACY_ERROR)
        return dict(lod)

    # 新形式（複数段LOD）
    allowed_top = {"levels", "hysteresis", "blend", "lazy"}
    unknown_top = set(lod) - allowed_top
    if unknown_top:
        raise ValueError(f"lod: 未知のキーがあります: {sorted(unknown_top)}")

    for flag in ("blend", "lazy"):
        if flag in lod and type(lod[flag]) is not bool:
            raise ValueError(f"lod.{flag} は真偽値で指定してください")

    hysteresis = lod.get("hysteresis", 0.0)
    if not _is_finite_number(hysteresis) or hysteresis < 0:
        raise ValueError("lod.hysteresis は0以上の有限な距離（m）で指定してください")
    hysteresis = float(hysteresis)

    raw_levels = lod["levels"]
    if not isinstance(raw_levels, (list, tuple)) or len(raw_levels) < 2:
        raise ValueError("lod.levels は2段以上の配列で指定してください")

    allowed_level = {"max_distance", "cursor", "target"}
    normalized_levels = []
    thresholds = []
    last_index = len(raw_levels) - 1
    prev_dist = 0.0

    for i, item in enumerate(raw_levels):
        label = f"lod.levels[{i}]"
        if not isinstance(item, dict):
            raise ValueError(f"{label} は辞書で指定してください")
        unknown = set(item) - allowed_level
        if unknown:
            raise ValueError(f"{label}: 未知のキーがあります: {sorted(unknown)}")

        entry = {}
        if i < last_index:
            if "max_distance" not in item or item["max_distance"] is None:
                raise ValueError(f"{label}.max_distance は末尾以外の段で必須です")
            dist = item["max_distance"]
            if not _is_finite_number(dist) or dist <= 0:
                raise ValueError(f"{label}.max_distance は正の有限な距離（m）で指定してください")
            dist = float(dist)
            if dist <= prev_dist:
                raise ValueError(f"{label}.max_distance は前段より大きく厳密単調増加にしてください")
            prev_dist = dist
            thresholds.append(dist)
            entry["max_distance"] = dist
        else:
            if "max_distance" in item and item["max_distance"] is not None:
                raise ValueError(f"{label}.max_distance は末尾の段では省略または null にしてください")

        if "cursor" in item:
            cursor = item["cursor"]
            if type(cursor) is not int or not 0 <= cursor <= step_count:
                raise ValueError(f"{label}.cursor は 0〜{step_count} の整数で指定してください")
            entry["cursor"] = cursor

        if "target" in item:
            target = item["target"]
            if type(target) is not str or target not in VALID_TARGETS:
                raise ValueError(f"{label}.target は {VALID_TARGETS} のいずれかで指定してください")
            entry["target"] = target

        normalized_levels.append(entry)

    # 隣接区間幅の半分未満であることを検査（遷移帯の重なり・0未満侵入を防ぐ）
    min_width = thresholds[0]
    for a, b in zip(thresholds, thresholds[1:]):
        min_width = min(min_width, b - a)
    if hysteresis >= min_width * 0.5:
        raise ValueError(
            f"lod.hysteresis ({hysteresis}) は最小区間幅の半分 ({min_width * 0.5}) 未満にしてください"
        )

    return {
        "levels": normalized_levels,
        "hysteresis": hysteresis,
        "blend": lod.get("blend", False),
        "lazy": lod.get("lazy", False),
    }


def _validate_thresholds(thresholds, hysteresis):
    if not isinstance(thresholds, (list, tuple, np.ndarray)) or len(thresholds) < 1:
        raise ValueError("thresholds は1つ以上のしきい値配列で指定してください")
    vals = []
    prev = 0.0
    for i, raw in enumerate(thresholds):
        val = float(raw) if isinstance(raw, (np.integer, np.floating)) else raw
        if not _is_finite_number(val) or val <= 0:
            raise ValueError(f"thresholds[{i}] は正の有限値で指定してください")
        val = float(val)
        if val <= prev:
            raise ValueError("thresholds は厳密単調増加にしてください")
        prev = val
        vals.append(val)
    h = float(hysteresis) if isinstance(hysteresis, (np.integer, np.floating)) else hysteresis
    if not _is_finite_number(h) or h < 0:
        raise ValueError("hysteresis は0以上の有限値で指定してください")
    h = float(h)
    min_width = vals[0]
    for a, b in zip(vals, vals[1:]):
        min_width = min(min_width, b - a)
    if h >= min_width * 0.5:
        raise ValueError(
            f"hysteresis ({h}) は最小区間幅の半分 ({min_width * 0.5}) 未満にしてください"
        )
    return tuple(vals), h


def select_lod_level(distance, current_level, thresholds, hysteresis=0.0):
    """ヒステリシス付きで複数段LODレベル番号（0=最近景 .. K-1=最遠景）を選ぶ純粋関数。

    - hysteresis == 0 の境界 d == threshold は近い段（k）側に決定論的に帰属させる。
    - hysteresis > 0 では、遠景側への移行は d >= th_k + h、近景側への移行は d <= th_{k-1} - h。
    """
    dist = float(distance) if isinstance(distance, (np.integer, np.floating)) else distance
    if not _is_finite_number(dist):
        raise ValueError("distance は有限な数値で指定してください")
    dist = float(dist)
    ths, h = _validate_thresholds(thresholds, hysteresis)
    last = len(ths)

    if current_level is None:
        for k, th in enumerate(ths):
            if dist <= th:
                return k
        return last

    if type(current_level) is not int or not 0 <= current_level <= last:
        raise ValueError(f"current_level は 0〜{last} の整数または None を指定してください")

    level = current_level
    if h == 0.0:
        while level < last and dist > ths[level]:
            level += 1
        while level > 0 and dist <= ths[level - 1]:
            level -= 1
    else:
        while level < last and dist >= ths[level] + h:
            level += 1
        while level > 0 and dist <= ths[level - 1] - h:
            level -= 1
    return level


def blend_factor(distance, threshold, hysteresis):
    """遷移帯 [threshold - hysteresis, threshold + hysteresis] の三次エルミート補間係数。

    近景側（<= threshold - hysteresis）で 1.0、遠景側（>= threshold + hysteresis）で 0.0 を返す。
    """
    dist = float(distance) if isinstance(distance, (np.integer, np.floating)) else distance
    th = float(threshold) if isinstance(threshold, (np.integer, np.floating)) else threshold
    h = float(hysteresis) if isinstance(hysteresis, (np.integer, np.floating)) else hysteresis
    if not _is_finite_number(dist):
        raise ValueError("distance は有限な数値で指定してください")
    if not _is_finite_number(th):
        raise ValueError("threshold は有限な数値で指定してください")
    if not _is_finite_number(h) or h < 0:
        raise ValueError("hysteresis は0以上の有限な数値で指定してください")
    dist, th, h = float(dist), float(th), float(h)
    if h == 0.0:
        return 1.0 if dist <= th else 0.0
    t = ((th + h) - dist) / (2.0 * h)
    if t <= 0.0:
        return 0.0
    if t >= 1.0:
        return 1.0
    return t * t * (3.0 - 2.0 * t)


def _default_rest_pose(obj):
    if isinstance(obj, dict):
        return np.array(
            [
                float(obj.get("x", 0.0)),
                float(obj.get("y", 0.0)),
                float(obj.get("z", 0.0)),
                float(obj.get("turn", 0.0)),
                float(obj.get("scale", 1.0)),
            ],
            dtype=float,
        )
    return np.array([0.0, 0.0, 0.0, 0.0, 1.0], dtype=float)


class LODController:
    """任意 K >= 2 段のLODメッシュ群を管理するコントローラ。

    levels は最近景（index 0）から最遠景（index K-1）の順に並べる。
    通常時は register() で全段を描画器へ登録し、lazy=True 時は初期段（最遠景）のみ登録して
    他段は初回到達時にオンデマンドで renderer.add() 登録する。
    """

    def __init__(
        self,
        obj,
        levels,
        thresholds,
        *,
        hysteresis=0.0,
        blend=False,
        lazy=False,
        coarse=None,
        pose_sampler=None,
        rest_pose=None,
        initial_level=None,
        vertex_bytes=DEFAULT_VERTEX_BYTES,
        index_bytes=DEFAULT_INDEX_BYTES,
    ):
        if not isinstance(levels, (list, tuple)) or len(levels) < 2:
            raise ValueError("levels は2段以上の部品列で指定してください")
        ths, h = _validate_thresholds(thresholds, hysteresis)
        if len(ths) != len(levels) - 1:
            raise ValueError("thresholds の個数は len(levels) - 1 と一致させてください")
        if type(blend) is not bool:
            raise ValueError("blend は真偽値で指定してください")
        if type(lazy) is not bool:
            raise ValueError("lazy は真偽値で指定してください")
        if initial_level is None:
            initial_level = len(levels) - 1
        elif type(initial_level) is not int or not 0 <= initial_level < len(levels):
            raise ValueError(f"initial_level は 0〜{len(levels) - 1} の整数で指定してください")

        self.obj = obj
        self.levels = tuple(levels)
        self.thresholds = ths
        self.hysteresis = h
        self.blend = blend
        self.lazy = lazy
        self.coarse = self._normalize_coarse(coarse, len(self.levels))
        self._pose_sampler = pose_sampler
        self._rest_pose = None if rest_pose is None else np.asarray(rest_pose, dtype=float).copy()
        self.initial_level = initial_level
        self.vertex_bytes = int(vertex_bytes)
        self.index_bytes = int(index_bytes)

        self.level = initial_level
        self.factor = 1.0
        self.switches = 0
        self._registered = set()
        self.registered_bytes = 0
        self.uploaded_bytes = 0
        self._last_renderer_bytes = None
        self._level_upload_keys = {}

    @staticmethod
    def _normalize_coarse(coarse, num_levels):
        if coarse is None:
            return {}
        out = {}
        if isinstance(coarse, dict):
            for k, arr in coarse.items():
                if arr is not None:
                    out[int(k)] = np.asarray(arr, dtype=float)
        elif isinstance(coarse, (list, tuple)):
            for k, arr in enumerate(coarse):
                if k < num_levels - 1 and arr is not None:
                    out[k] = np.asarray(arr, dtype=float)
        else:
            raise ValueError("coarse は辞書または配列で指定してください")
        return out

    @property
    def registered_levels(self):
        """描画器に登録済みのLOD段数。"""
        return len(self._registered)

    @property
    def registered_indices(self):
        """描画器に登録済みのLOD段インデックス（昇順タプル）。"""
        return tuple(sorted(self._registered))

    @property
    def active(self):
        return self.levels[self.level]

    @property
    def near(self):
        return self.levels[0]

    @property
    def far(self):
        return self.levels[-1]

    @property
    def close(self):
        """最遠景より近い段を表示中か（2段互換参照用）。"""
        return self.level < len(self.levels) - 1

    def _read_upload_bytes(self, renderer):
        stats = getattr(renderer, "upload_stats", None)
        if isinstance(stats, dict) and "bytes" in stats:
            return int(stats["bytes"])
        return None

    def _sync_upload_bytes(self, renderer, before_bytes, fallback_bytes):
        after_bytes = self._read_upload_bytes(renderer)
        if before_bytes is not None and after_bytes is not None:
            self.uploaded_bytes += max(0, after_bytes - before_bytes)
            self._last_renderer_bytes = after_bytes
        else:
            self.uploaded_bytes += int(fallback_bytes)

    def _register_level(self, renderer, idx, *, vertices=None, force_add=False):
        part = self.levels[idx]
        already_in_renderer = False
        mesh_map = getattr(renderer, "mesh", None)
        if isinstance(mesh_map, dict) and part.name in mesh_map:
            already_in_renderer = True
        buf_bytes = mesh_gpu_bytes(part, self.vertex_bytes, self.index_bytes)
        if not already_in_renderer or force_add:
            before = self._read_upload_bytes(renderer)
            if vertices is None:
                renderer.add(part)
            else:
                renderer.add(part, V=vertices)
            # 初回登録は頂点バッファ＋インデックスバッファ分を見積もる（renderer統計がある場合は優先）
            fallback = buf_bytes if not already_in_renderer else len(part.V) * self.vertex_bytes
            self._sync_upload_bytes(renderer, before, fallback)
        if idx not in self._registered:
            self._registered.add(idx)
            self.registered_bytes += buf_bytes

    def register(self, renderer):
        """描画器へLODメッシュ群を登録する。再初期化（R.clear後）にも安全に対応する。"""
        self._registered.clear()
        self.registered_bytes = 0
        self.level = self.initial_level
        self.factor = 1.0
        self._level_upload_keys.clear()
        self._last_renderer_bytes = self._read_upload_bytes(renderer)

        indices = (self.initial_level,) if self.lazy else range(len(self.levels))
        for idx in indices:
            part = self.levels[idx]
            self._register_level(renderer, idx)
            self._level_upload_keys[idx] = ("raw", 1.0, None)
            if idx != self.initial_level:
                renderer.show(part.name, False)
        renderer.show(self.levels[self.initial_level].name, True)

    def _has_keys(self):
        return isinstance(self.obj, dict) and bool(self.obj.get("keys"))

    def _get_rest_pose(self):
        if self._rest_pose is not None:
            return self._rest_pose
        return _default_rest_pose(self.obj)

    def _compute_blend(self, distance, selected):
        """補間係数と表示段を決定する。"""
        if not self.blend:
            return selected, 1.0
        if self.hysteresis == 0.0:
            return selected, 1.0

        # 遷移帯 [th_k - h, th_k + h] 内なら近い段 k と遠い段 k+1 の間で補間
        for k, th in enumerate(self.thresholds):
            low = th - self.hysteresis
            high = th + self.hysteresis
            if low < distance < high:
                f = blend_factor(distance, th, self.hysteresis)
                if k in self.coarse and f > 0.0:
                    return k, f
                return selected, f
        return selected, 1.0

    def update_state(self, eye, pose, renderer, rest_pose=None):
        """視点座標と配置姿勢からLOD段を更新し、必要なら登録・頂点更新・表示切替を行う。

        pose: [x, y, z, turn_deg, scale] 相当の配列（または [x, y, z]）。
        """
        eye_arr = np.asarray(eye, dtype=float)
        pose_arr = np.asarray(pose, dtype=float)
        if pose_arr.size < 3:
            raise ValueError("pose は少なくとも [x, y, z] の3要素が必要です")
        distance = float(np.linalg.norm(eye_arr - pose_arr[:3]))

        selected = select_lod_level(distance, self.level, self.thresholds, self.hysteresis)
        target_level, factor = self._compute_blend(distance, selected)

        active = self.levels[target_level]
        v = active.V
        morphed = False
        if self.blend and target_level in self.coarse and 0.0 < factor < 1.0:
            coarse_v = self.coarse[target_level]
            if coarse_v.shape == v.shape:
                v = coarse_v + (v - coarse_v) * factor
                morphed = True

        transformed = False
        if self._has_keys() and pose_arr.size >= 5:
            base = self._get_rest_pose() if rest_pose is None else np.asarray(rest_pose, dtype=float)
            ratio = pose_arr[4] / base[4]
            rotation = _rotz(pose_arr[3] - base[3]).T * ratio
            v = (v - base[:3]) @ rotation + pose_arr[:3]
            transformed = True

        is_new_level = target_level not in self._registered
        desired_key = (
            "morph" if morphed else "raw",
            factor if morphed else 1.0,
            pose_arr.tobytes() if transformed else None,
        )
        if is_new_level:
            # lazy=True 時の初回到達オンデマンド登録（変換済み頂点をそのまま渡す）
            self._register_level(renderer, target_level, vertices=v if (morphed or transformed) else None)
            self._level_upload_keys[target_level] = desired_key
        elif self._level_upload_keys.get(target_level) != desired_key:
            before = self._read_upload_bytes(renderer)
            renderer.add(active, V=v)
            self._sync_upload_bytes(renderer, before, len(v) * self.vertex_bytes)
            self._level_upload_keys[target_level] = desired_key

        if target_level != self.level:
            prev_part = self.levels[self.level]
            renderer.show(prev_part.name, False)
            renderer.show(active.name, True)
            renderer.reset_history()
            self.switches += 1
            self.level = target_level

        self.factor = factor
        return active

    def draw(self, renderer, eye, time=0.0):
        """pose_sampler を用いて時刻 time の姿勢を取得し、update_state() を呼び出す。"""
        if self._pose_sampler is not None:
            pose = self._pose_sampler(self.obj, time)
        else:
            pose = self._get_rest_pose()
        return self.update_state(eye, pose, renderer)

    def stats(self):
        """現在のLOD状態・登録数・切替回数・転送量の要約辞書を返す。"""
        active = self.active
        return {
            "level": self.level,
            "level_count": len(self.levels),
            "active_name": active.name,
            "active_triangles": int(len(active.T)),
            "active_vertices": int(len(active.V)),
            "factor": float(self.factor),
            "switches": int(self.switches),
            "lazy": self.lazy,
            "registered_levels": self.registered_levels,
            "registered_indices": list(self.registered_indices),
            "registered_bytes": int(self.registered_bytes),
            "uploaded_bytes": int(self.uploaded_bytes),
        }


MultiDistanceLOD = LODController
