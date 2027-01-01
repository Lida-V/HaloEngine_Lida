# Copyright (c) 2026 Lida
"""領域指定（円柱・箱）による頂点・面の選択と減衰付き平行移動。
Python標準ライブラリと NumPy のみに依存する純粋計算モジュール。単位は m。
"""
import math
import numpy as np

REGION_KEYS = frozenset({"shape", "center", "radius", "size", "falloff"})
REGION_SHAPES = ("cylinder", "box")
FACE_MODES = ("center", "any", "all")


def _is_finite_number(value):
    return type(value) in (int, float) and math.isfinite(value)


def _as_vertices(vertices):
    v = np.asarray(vertices, dtype=float)
    if v.ndim != 2 or v.shape[1] != 3:
        raise ValueError("vertices は (N, 3) の配列である必要があります")
    if len(v) and not np.all(np.isfinite(v)):
        raise ValueError("vertices に非有限値が含まれています")
    return v


def validate_region_spec(region):
    """領域指定辞書を検証し、正規化した辞書を返す。

    許容形式:
      {"shape": "cylinder", "center": [x, y] or [x, y, z], "radius": r, "falloff"?: f}
      {"shape": "box", "center": [x, y] or [x, y, z], "size": [sx, sy, sz], "falloff"?: f}
    """
    if not isinstance(region, dict):
        raise ValueError("region は辞書で指定してください")
    unknown = set(region) - REGION_KEYS
    if unknown:
        raise ValueError(f"region に未知のキーがあります: {sorted(unknown)}")
    shape = region.get("shape")
    if shape not in REGION_SHAPES:
        raise ValueError(f"region.shape は {REGION_SHAPES} のいずれかで指定してください")

    center_raw = region.get("center")
    if not isinstance(center_raw, (list, tuple)) or len(center_raw) not in (2, 3):
        raise ValueError("region.center は [x, y] または [x, y, z] で指定してください")
    if not all(_is_finite_number(x) for x in center_raw):
        raise ValueError("region.center の各成分は有限の数値である必要があります")
    cx = float(center_raw[0])
    cy = float(center_raw[1])
    cz = float(center_raw[2]) if len(center_raw) == 3 else 0.0

    falloff = region.get("falloff", 0.0)
    if not _is_finite_number(falloff) or falloff < 0.0:
        raise ValueError("region.falloff は0以上の有限の数値である必要があります")
    falloff = float(falloff)

    if shape == "cylinder":
        if "size" in region:
            raise ValueError("region.shape='cylinder' では size は指定できません（radius を使ってください）")
        if "radius" not in region:
            raise ValueError("region.shape='cylinder' には radius が必要です")
        radius = region["radius"]
        if not _is_finite_number(radius) or radius <= 0.0:
            raise ValueError("region.radius は正の有限の数値である必要があります")
        return {
            "shape": "cylinder",
            "center": (cx, cy, cz),
            "radius": float(radius),
            "falloff": falloff,
        }

    if "radius" in region:
        raise ValueError("region.shape='box' では radius は指定できません（size を使ってください）")
    if "size" not in region:
        raise ValueError("region.shape='box' には size が必要です")
    size_raw = region["size"]
    if not isinstance(size_raw, (list, tuple)) or len(size_raw) != 3:
        raise ValueError("region.size は [sx, sy, sz] で指定してください")
    if not all(_is_finite_number(x) and x > 0.0 for x in size_raw):
        raise ValueError("region.size の各成分は正の有限の数値である必要があります")
    return {
        "shape": "box",
        "center": (cx, cy, cz),
        "size": (float(size_raw[0]), float(size_raw[1]), float(size_raw[2])),
        "falloff": falloff,
    }


def _inside_mask(points, spec):
    cx, cy, cz = spec["center"]
    if spec["shape"] == "cylinder":
        d = np.hypot(points[:, 0] - cx, points[:, 1] - cy)
        return d <= spec["radius"]
    half = np.asarray(spec["size"], dtype=float) * 0.5
    center = np.array([cx, cy, cz], dtype=float)
    return np.all(np.abs(points - center) <= half, axis=1)


def region_weights(vertices, region):
    """各頂点の減衰重み (N,) を 0..1 で返す。範囲外は厳密に 0.0。"""
    v = _as_vertices(vertices)
    spec = validate_region_spec(region)
    if not len(v):
        return np.zeros(0, dtype=float)

    cx, cy, cz = spec["center"]
    falloff = spec["falloff"]
    if spec["shape"] == "cylinder":
        r = spec["radius"]
        d = np.hypot(v[:, 0] - cx, v[:, 1] - cy)
        if falloff == 0.0:
            return (d <= r).astype(float)
        inner = max(0.0, r - falloff)
        t = np.clip((d - inner) / (r - inner), 0.0, 1.0)
        return np.where(d < r, 1.0 - t * t * (3.0 - 2.0 * t), 0.0)

    half = np.asarray(spec["size"], dtype=float) * 0.5
    center = np.array([cx, cy, cz], dtype=float)
    rel = np.abs(v - center)
    if falloff == 0.0:
        return np.all(rel <= half, axis=1).astype(float)
    edge_dist = np.min(half - rel, axis=1)
    eff_f = min(falloff, float(np.min(half)))
    t = np.clip(1.0 - edge_dist / eff_f, 0.0, 1.0)
    return np.where(edge_dist > 0.0, 1.0 - t * t * (3.0 - 2.0 * t), 0.0)


def select_region_vertices(vertices, ids, region):
    """範囲内（重み > 0）の論理頂点ID一覧と対応する減衰重み配列 (0..1) を返す。"""
    v = _as_vertices(vertices)
    if len(ids) != len(v):
        raise ValueError("vertices と ids の長さが一致しません")
    weights = region_weights(v, region)
    hit = np.flatnonzero(weights > 0.0)
    if not len(hit):
        return [], np.zeros(0, dtype=float)

    index_by_id = {}
    out_ids = []
    out_w = []
    for i in hit:
        vid = ids[int(i)]
        w = float(weights[int(i)])
        pos = index_by_id.get(vid)
        if pos is None:
            index_by_id[vid] = len(out_ids)
            out_ids.append(vid)
            out_w.append(w)
        elif w > out_w[pos]:
            out_w[pos] = w
    return out_ids, np.asarray(out_w, dtype=float)


def select_region_faces(vertices, faces, fid, region, *, mode="center"):
    """指定モード（center / any / all）で範囲内の面ID一覧を返す。"""
    if mode not in FACE_MODES:
        raise ValueError(f"mode は {FACE_MODES} のいずれかで指定してください")
    v = _as_vertices(vertices)
    spec = validate_region_spec(region)
    if len(faces) != len(fid):
        raise ValueError("faces と fid の長さが一致しません")
    if not len(faces):
        return []

    if isinstance(faces, np.ndarray) and faces.ndim == 2 and faces.dtype.kind in ("i", "u"):
        f_arr = faces
        if mode == "center":
            centers = v[f_arr].mean(axis=1)
            mask = _inside_mask(centers, spec)
        else:
            v_in = _inside_mask(v, spec)
            f_in = v_in[f_arr]
            mask = np.any(f_in, axis=1) if mode == "any" else np.all(f_in, axis=1)
        return [fid[int(i)] for i in np.flatnonzero(mask)]

    # 可変長ポリゴン列
    if mode == "center":
        centers = np.empty((len(faces), 3), dtype=float)
        for i, f in enumerate(faces):
            if not len(f):
                raise ValueError(f"面 {fid[i]} に頂点がありません")
            centers[i] = v[list(f)].mean(axis=0)
        mask = _inside_mask(centers, spec)
        return [fid[int(i)] for i in np.flatnonzero(mask)]

    v_in = _inside_mask(v, spec)
    selected = []
    if mode == "any":
        for i, f in enumerate(faces):
            if any(v_in[int(idx)] for idx in f):
                selected.append(fid[i])
    else:
        for i, f in enumerate(faces):
            if len(f) and all(v_in[int(idx)] for idx in f):
                selected.append(fid[i])
    return selected


def apply_region_move(vertices, region, delta):
    """範囲内頂点へ三次エルミート減衰付きの平行移動を適用した新配列を返す（非破壊）。"""
    v = _as_vertices(vertices)
    if not isinstance(delta, (list, tuple, np.ndarray)) or len(delta) != 3:
        raise ValueError("delta は有限の3成分ベクトル [dx, dy, dz] で指定してください")
    d = np.asarray(delta, dtype=float)
    if d.shape != (3,) or not np.all(np.isfinite(d)):
        raise ValueError("delta は有限の3成分ベクトル [dx, dy, dz] で指定してください")
    weights = region_weights(v, region)
    out = v.copy()
    mask = weights > 0.0
    if mask.any():
        out[mask] += weights[mask, None] * d
    return out
