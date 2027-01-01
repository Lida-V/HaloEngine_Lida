# Copyright (c) 2026 Lida
"""地形・草木など世界部品の非破壊領域編集と、編集後地面の高さ照会ラッパー。"""
from copy import copy
import re
import numpy as np

from ..core import cache
from ..core.geom import normals, follow_normals, Tree
from ..modeling import Mesh, Surface, History
from ..modeling.history import TARGETS
from ..modeling.region_select import (
    FACE_MODES,
    apply_region_move,
    select_region_faces,
    select_region_vertices,
    validate_region_spec,
)
from ..modeling.weights import weight_loss

EDITABLE_WORLD_PARTS = (
    "world.ground",
    "world.lawn",
    "world.woods",
    "world.grass",
    "world.flowers",
    "world.tree",
    "world.cherry",
    "world.pine",
    "world.fern",
)

_MODEL_PREFIXES = ("world.model.", "world.glb.")


def is_editable_world_part(name):
    """非破壊編集（modifiers.json world）の対象にできる部品名かを判定する。"""
    return isinstance(name, str) and (
        name in EDITABLE_WORLD_PARTS or name.startswith(_MODEL_PREFIXES)
    )


def _part_signature(p):
    """halo.modifiers.signature と同じ署名式。"""
    return cache.digest(p.name, len(p.V), p.T, p.mat, p.quads, p.weld)


def _part_attributes(p):
    return {
        k: a for k, a in vars(p).items()
        if k not in {"V", "T", "N", "quads", "faces", "mat", "weld"}
        and isinstance(a, np.ndarray) and a.ndim and len(a) == len(p.V)
    }


def _part_surface(p):
    mesh, _ = Mesh.read(p.V, p.T, p.mat, p.quads)
    blocks = [*p.W.values(), *p.keys.values()]
    return Surface(
        mesh,
        weld=p.weld,
        deformation=np.column_stack(blocks) if blocks else None,
        attributes=_part_attributes(p),
    )


def _check_weights(p, spec, label):
    if "max_weight_loss" in spec and p.W:
        used = np.unique(p.T)
        lost = weight_loss(np.column_stack(list(p.W.values()))[used])
        if len(lost) and lost.max() > spec["max_weight_loss"]:
            raise ValueError(
                f"modifiers.json {label}: 頂点{used[lost.argmax()]} の重みの損失 "
                f"{lost.max():.6%} が max_weight_loss を超えます。--audit で確認してください"
            )
    return p


def _validate_region_step(step, label):
    op = step.get("op")
    if op not in ("move", "delete"):
        raise ValueError(f"{label}: region 指定は move または delete のみ対応しています（受け取った op: {op}）")
    if "ids" in step:
        raise ValueError(f"{label}: region と ids は同時に指定できません")
    if "all_children" in step:
        raise ValueError(f"{label}: region と all_children は同時に指定できません")
    allowed = {"id", "op", "targets", "region"} | ({"delta"} if op == "move" else {"mode"})
    unknown = set(step) - allowed
    if unknown:
        raise ValueError(f"{label}: 未知のキー {sorted(unknown)}")
    if op == "move":
        if "delta" not in step:
            raise ValueError(f"{label}: move には delta が必要です")
        delta = step.get("delta")
        if (not isinstance(delta, list) or len(delta) != 3
                or not all(type(d) in (int, float) and np.isfinite(d) for d in delta)):
            raise ValueError(f"{label}: delta は有限の3成分（m）です")
    if "mode" in step:
        if op != "delete":
            raise ValueError(f"{label}: mode は delete でのみ指定できます")
        if step["mode"] not in FACE_MODES:
            raise ValueError(f"{label}: mode は {FACE_MODES} のいずれかで指定してください")
    if "targets" in step and (
        not isinstance(step["targets"], list)
        or not step["targets"]
        or any(t not in TARGETS for t in step["targets"])
    ):
        raise ValueError(f"{label}: targets は {TARGETS} の配列です")
    validate_region_spec(step["region"])


def has_region_fields(steps):
    """操作列に region または mode フィールドが含まれるかを返す。"""
    return isinstance(steps, list) and any(
        isinstance(s, dict) and ("region" in s or "mode" in s) for s in steps
    )


def checked_world_steps(steps, base_checked):
    """world 用 steps を検証する。region を含まない操作は base_checked へ委譲する。"""
    if not isinstance(steps, list):
        raise ValueError("操作は配列で指定してください")
    seen = set()
    for i, s in enumerate(steps):
        if (not isinstance(s, dict) or not isinstance(s.get("id"), str)
                or not re.fullmatch(r"[A-Za-z_][A-Za-z_0-9]*", s["id"])
                or s["id"] in seen):
            raise ValueError(f"操作{i+1}: 重複しない英数字と下線のidが必要です（先頭は数字以外）")
        seen.add(s["id"])
        if "region" in s:
            _validate_region_step(s, s["id"])
        else:
            if "mode" in s:
                raise ValueError(f"{s['id']}: mode は region 付きの delete でのみ指定できます")
            base_checked([s])
    return steps


def _flat_mask(v, t):
    if not len(t):
        return np.zeros(0, dtype=bool)
    a, b, c = v[t].transpose(1, 0, 2)
    return np.linalg.norm(np.cross(b - a, c - a), axis=1) < 1e-15


def _eval_fast_region_steps(part, steps, label):
    """move / delete（region 含む）のみで構成された操作列を NumPy ベクトル化で評価する。"""
    v = np.array(part.V, dtype=float, copy=True)
    t = np.array(part.T, dtype=np.int64, copy=True)
    mat = np.array(part.mat, dtype=int, copy=True)
    quads = part.quads
    weld = part.weld
    moved = False
    deleted = False
    orig_flat = _flat_mask(part.V, part.T)

    for step in steps:
        op = step["op"]
        if "region" in step:
            if op == "move":
                v_next = apply_region_move(v, step["region"], step["delta"])
                if not np.array_equal(v_next, v):
                    v = v_next
                    moved = True
            else:
                mode = step.get("mode", "center")
                fids = [str(i) for i in range(len(t))]
                chosen = select_region_faces(v, t, fids, step["region"], mode=mode)
                if chosen:
                    if len(chosen) >= len(t):
                        raise ValueError(f"{step['id']}: delete は面を指定し、1枚以上残してください")
                    drop = np.zeros(len(t), dtype=bool)
                    drop[[int(k) for k in chosen]] = True
                    keep = ~drop
                    t = t[keep]
                    mat = mat[keep]
                    orig_flat = orig_flat[keep]
                    if quads is not None and len(quads) == len(keep):
                        quads = np.asarray(quads)[keep]
                    deleted = True
        else:
            if op == "move":
                delta = np.asarray(step["delta"], dtype=float)
                if "ids" not in step:
                    v += delta
                    moved = True
                else:
                    # 単純な vN / fN / e(...) 指定を高速展開できない場合はフォールバックへ回す
                    return None
            elif op == "delete":
                return None
            else:
                return None

    if not len(t) or not np.all(np.isfinite(v)):
        raise ValueError("結果が空または非有限です")

    if moved:
        cur_flat = _flat_mask(v, t)
        if np.any(cur_flat & ~orig_flat):
            raise ValueError("頂点の移動で面がつぶれました")

    g = part.N
    if moved or deleted:
        if part.N is not None:
            g = follow_normals(part.N, normals(part.V, part.T, weld), normals(v, t, weld))

    return dict(
        V=v,
        T=t,
        mat=mat,
        N=g,
        quads=quads,
        weld=weld,
        W={k: a.copy() for k, a in part.W.items()},
        keys={k: a.copy() for k, a in part.keys.items()},
    )


def _expand_region_steps_for_convert(part, steps, target):
    """region 指定ステップを Surface/History の ID ベース操作列に展開する。"""
    state = _part_surface(part)
    expanded = []
    for step in steps:
        if "region" not in step:
            s_copy = dict(step)
            expanded.append(s_copy)
            state.apply(s_copy)
            continue

        sid = step["id"]
        op = step["op"]
        region = validate_region_spec(step["region"])
        targets = step.get("targets", list(TARGETS))
        if op == "delete":
            mode = step.get("mode", "center")
            chosen = select_region_faces(
                state.values[:, :3], state.faces, state.fid, region, mode=mode
            )
            if not chosen:
                continue
            if len(chosen) >= len(state.faces):
                raise ValueError(f"{sid}: delete は面を指定し、1枚以上残してください")
            new_step = {"id": sid, "op": "delete", "ids": chosen, "targets": targets}
            expanded.append(new_step)
            state.apply(new_step)
            continue

        # move
        sel_ids, weights = select_region_vertices(state.values[:, :3], state.ids, region)
        if not sel_ids:
            continue
        delta = np.asarray(step["delta"], dtype=float)
        if region["falloff"] == 0.0:
            new_step = {"id": sid, "op": "move", "ids": sel_ids, "delta": delta.tolist(), "targets": targets}
            expanded.append(new_step)
            state.apply(new_step)
        else:
            # 重みが完全に同じ頂点同士をまとめて展開（小数点以下12桁で丸めて同値をまとめる）
            groups = {}
            for vid, w in zip(sel_ids, weights):
                key = round(float(w), 12)
                groups.setdefault(key, []).append(vid)
            for idx, (wk, group_ids) in enumerate(groups.items()):
                sub_id = sid if len(groups) == 1 else f"{sid}_{idx}"
                new_step = {
                    "id": sub_id,
                    "op": "move",
                    "ids": group_ids,
                    "delta": (delta * wk).tolist(),
                    "targets": targets,
                }
                expanded.append(new_step)
                state.apply(new_step)
    return expanded


def apply_world_part_steps(part, spec, target, report, *, convert_fn):
    """world 部品に modifiers ステップを非破壊適用する。

    ステップに "region" が含まれない場合、または cursor=0（対象ステップなし）の場合は
    そのまま convert_fn(part, spec, target, report) に委譲する。
    "region" が含まれる場合は展開済み Part が空でないことを確認し、
    region_select による選択・減衰変位を非破壊・キャッシュ対応で適用する。
    """
    if target not in TARGETS:
        raise ValueError(f"用途が不明です {target}")

    all_steps = spec.get("steps", [])
    cursor = spec.get("cursor", len(all_steps))
    active = [s for s in all_steps[:cursor] if target in s.get("targets", TARGETS)]
    has_region = any(isinstance(s, dict) and "region" in s for s in active)

    if not active or not has_region:
        return convert_fn(part, spec, target, report)

    label = f"{target}/{part.name}"
    if not len(part.V) or not len(part.T):
        raise ValueError(
            f"modifiers.json {label}: インスタンス描画などで展開済みメッシュが空のため、領域編集を適用できません"
        )

    source = _part_signature(part)
    if spec.get("source", source) != source:
        raise ValueError(f"{part.name}: 元の網目が変わりました。source と選択IDを確認してください")

    for s in active:
        if "region" in s:
            _validate_region_step(s, f"{label} ({s.get('id', '?')})")

    normal_mode = spec.get("normals", "geometry")
    key = cache.digest(
        source,
        part.V,
        part.N,
        list(part.W.items()),
        list(part.keys.items()),
        _part_attributes(part),
        normal_mode,
        [{k: v for k, v in s.items() if k != "targets"} for s in active],
    )
    use_disk = cache.disk_enabled()
    cached = cache.CACHE.get("modifiers", key, disk=use_disk)
    if cached is not None:
        report[label] = "hit"
        result = copy(part)
        vars(result).update(cached)
        if hasattr(result, "faces"):
            result.faces = result.quads
        if getattr(result, "tufts", None) is not None:
            result.tufts = None
        if getattr(result, "grove", None) is not None:
            result.grove = None
        return _check_weights(result, spec, label)

    only_move_delete = all(s.get("op") in ("move", "delete") for s in active)
    has_poly_quads = (
        part.quads is not None
        and (
            (isinstance(part.quads, np.ndarray) and part.quads.ndim == 2 and part.quads.shape[1] > 3)
            or (not isinstance(part.quads, np.ndarray) and len(part.quads) != len(part.T))
        )
    )
    data = None
    if only_move_delete and not has_poly_quads:
        try:
            data = _eval_fast_region_steps(part, active, label)
        except ValueError as e:
            raise ValueError(f"modifiers.json {label}: {e}") from e

    if data is not None:
        cache.CACHE.put("modifiers", key, data, disk=use_disk)
        report[label] = "built"
        result = copy(part)
        vars(result).update(data)
        if hasattr(result, "faces"):
            result.faces = result.quads
        if getattr(result, "tufts", None) is not None:
            result.tufts = None
        if getattr(result, "grove", None) is not None:
            result.grove = None
        return _check_weights(result, spec, label)

    # トポロジ変更や ID 混在を含む場合は標準 convert_fn に展開して委譲
    expanded_steps = _expand_region_steps_for_convert(part, active, target)
    expanded_spec = {k: v for k, v in spec.items() if k not in ("steps", "cursor")}
    expanded_spec["steps"] = expanded_steps
    expanded_spec["cursor"] = len(expanded_steps)
    result = convert_fn(part, expanded_spec, target, report)
    if result is not part:
        if getattr(result, "tufts", None) is not None:
            result.tufts = None
        if getattr(result, "grove", None) is not None:
            result.grove = None
    return result


class GroundHeightOverlay:
    """編集後の world.ground 三角形メッシュから任意の (x, y) の高さを照会する非破壊ラッパー。

    base_ground は一切変更しない。編集が無い場合は base_ground をそのまま返す。
    同一トポロジの局所移動では、変更三角形の 2D BBox＋倍精度重心補間だけで高速評価する。
    """

    def __init__(self, base_ground, edited_part):
        self._base = base_ground
        self._part = edited_part
        self._active = False
        self._tree_mode = False
        self._tree = None
        self._changed_count = 0
        self._union_bbox = None
        self._horizontal_moved = False

        if edited_part is None or not len(edited_part.T) or not len(edited_part.V):
            return

        v_new = np.asarray(edited_part.V, dtype=np.float64)
        t_new = np.asarray(edited_part.T, dtype=np.int64)
        base_tri = getattr(base_ground, "tri", None)

        if base_tri is not None:
            v_old = np.asarray(base_tri.V, dtype=np.float64)
            t_old = np.asarray(base_tri.T, dtype=np.int64)
            same_topo = (t_new.shape == t_old.shape) and np.array_equal(t_new, t_old)
            same_pos = (v_new.shape == v_old.shape) and np.array_equal(v_new, v_old)
            if same_topo and same_pos:
                return
            if same_topo and v_new.shape == v_old.shape:
                changed_v = np.any(v_new != v_old, axis=1)
                if not changed_v.any():
                    return
                changed_t = np.any(changed_v[t_new], axis=1)
                tri_idx = np.flatnonzero(changed_t)
                self._changed_count = int(len(tri_idx))
                self._horizontal_moved = bool(np.any(v_new[changed_v, :2] != v_old[changed_v, :2]))
                if self._horizontal_moved or len(tri_idx) > 8192:
                    self._tree_mode = True
                    self._tree = Tree(v_new, t_new)
                    self._active = True
                    return
                self._init_triangles(v_new[t_new[tri_idx]])
                self._active = True
                return

        # トポロジが変わった場合（細分・分割・削除など）は編集後メッシュの BVH を使う
        self._changed_count = int(len(t_new))
        self._tree_mode = True
        self._tree = Tree(v_new, t_new)
        self._active = True

    def _init_triangles(self, tris):
        """(K, 3, 3) の変更三角形配列から 2D BBox と重心座標係数を事前計算する。"""
        v0 = tris[:, 0]
        v1 = tris[:, 1]
        v2 = tris[:, 2]
        e1x = v1[:, 0] - v0[:, 0]
        e1y = v1[:, 1] - v0[:, 1]
        e2x = v2[:, 0] - v0[:, 0]
        e2y = v2[:, 1] - v0[:, 1]
        det = e1x * e2y - e2x * e1y
        valid = np.abs(det) > 1e-18
        if not valid.any():
            self._tx0 = np.zeros(0, dtype=np.float64)
            self._union_bbox = None
            return
        tris = tris[valid]
        v0, v1, v2 = tris[:, 0], tris[:, 1], tris[:, 2]
        self._e1x = e1x[valid]
        self._e1y = e1y[valid]
        self._e2x = e2x[valid]
        self._e2y = e2y[valid]
        self._inv_det = 1.0 / det[valid]
        self._x0 = v0[:, 0]
        self._y0 = v0[:, 1]
        self._z0 = v0[:, 2]
        self._dz1 = v1[:, 2] - v0[:, 2]
        self._dz2 = v2[:, 2] - v0[:, 2]
        eps = 1e-9
        self._tx0 = np.min(tris[:, :, 0], axis=1) - eps
        self._ty0 = np.min(tris[:, :, 1], axis=1) - eps
        self._tx1 = np.max(tris[:, :, 0], axis=1) + eps
        self._ty1 = np.max(tris[:, :, 1], axis=1) + eps
        self._union_bbox = (
            float(self._tx0.min()),
            float(self._ty0.min()),
            float(self._tx1.max()),
            float(self._ty1.max()),
        )

    @property
    def base_ground(self):
        return self._base

    @property
    def edited_part(self):
        return self._part

    @property
    def is_edited(self):
        return self._active

    @property
    def changed_triangle_count(self):
        return self._changed_count

    def __getattr__(self, name):
        return getattr(self._base, name)

    def _query_tris(self, px, py):
        """変更三角形集合に対する鉛直 2D BBox＋倍精度重心補間。未ヒットは -inf。"""
        n_pts = len(px)
        out = np.full(n_pts, -np.inf, dtype=np.float64)
        n_tri = len(self._tx0)
        if not n_pts or not n_tri:
            return out

        eps = 1e-10
        chunk = max(1, 2_000_000 // n_tri)
        for start in range(0, n_pts, chunk):
            stop = min(start + chunk, n_pts)
            x = px[start:stop, None]
            y = py[start:stop, None]
            cand = (
                (x >= self._tx0[None, :])
                & (x <= self._tx1[None, :])
                & (y >= self._ty0[None, :])
                & (y <= self._ty1[None, :])
            )
            if not cand.any():
                continue
            rx = x - self._x0[None, :]
            ry = y - self._y0[None, :]
            u = (rx * self._e2y[None, :] - self._e2x[None, :] * ry) * self._inv_det[None, :]
            v = (self._e1x[None, :] * ry - rx * self._e1y[None, :]) * self._inv_det[None, :]
            hit = cand & (u >= -eps) & (v >= -eps) & (u + v <= 1.0 + eps)
            if not hit.any():
                continue
            z = self._z0[None, :] + u * self._dz1[None, :] + v * self._dz2[None, :]
            out[start:stop] = np.max(np.where(hit, z, -np.inf), axis=1)
        return out

    def original_surface(self, x, y):
        if not self._active:
            return self._base.original_surface(x, y)

        xa, ya = np.broadcast_arrays(np.asarray(x, dtype=np.float64), np.asarray(y, dtype=np.float64))
        shape = xa.shape
        px = xa.ravel()
        py = ya.ravel()

        if self._tree_mode:
            z_top = float(self._part.V[:, 2].max()) + 10.0
            q = np.stack([px, py, np.full(px.size, z_top, dtype=np.float64)], axis=-1)
            d, _ = self._tree.ray(q, [0.0, 0.0, -1.0])
            z = z_top - d
            bad = ~np.isfinite(z)
            if bad.any():
                z[bad] = self._base.original_surface(px[bad], py[bad])
            return z.reshape(shape)

        z = np.asarray(self._base.original_surface(xa, ya), dtype=np.float64).ravel().copy()
        if self._union_bbox is not None and len(px):
            ux0, uy0, ux1, uy1 = self._union_bbox
            in_box = (px >= ux0) & (px <= ux1) & (py >= uy0) & (py <= uy1)
            if in_box.any():
                idx = np.flatnonzero(in_box)
                hz = self._query_tris(px[idx], py[idx])
                ok = np.isfinite(hz)
                if ok.any():
                    z[idx[ok]] = hz[ok]
        return z.reshape(shape)

    def surface(self, x, y):
        base = self._base
        if base.deformation is not None and base.deformation.active and hasattr(base.deformation, "surface"):
            return base.deformation.surface(x, y)
        z = self.original_surface(x, y)
        if base.deformation is not None and base.deformation.active:
            z = z - base.deformation.offset(x, y)
        return z

    def height(self, x, y):
        return self._base.walk_height(x, y, self.surface(x, y))


def sync_ground_fluid(fluid, ground):
    """編集後の地面高さを浅水シミュレーションの水底（base）と初期面へ同期する。"""
    if fluid is None:
        return
    base = np.asarray(ground.original_surface(fluid.x, fluid.y), dtype=np.float64)
    floor = getattr(fluid, "floor", None)
    if floor is not None:
        base = np.maximum(base, floor)
    fluid.base = base
    if hasattr(fluid, "_reset"):
        fluid._reset()
