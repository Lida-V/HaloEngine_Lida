# Copyright (c) 2026 Lida
"""閉じた上下唇・歯・舌など座標が一致・近接する部位を混入させずに管理する領域指定モジュール。

Python 標準ライブラリと NumPy のみに依存し、描画器・Stage・外部DLLへは依存しない。
"""
from copy import deepcopy
import math
import numpy as np

_ZONE_COND_KEYS = frozenset({"ids", "materials", "key_motion"})
_KEY_MOTION_KEYS = frozenset({"key", "min_mm", "max_mm"})
_ZONE_STEP_KEYS = frozenset({"zone", "zones", "protect_zones"})
_VALID_KINDS = frozenset({"faces", "vertices", "both"})
_MM_PER_M = 1000.0


def _is_nonempty_str(value):
    return isinstance(value, str) and bool(value.strip())


def _is_finite_number(value):
    return type(value) in (int, float) and math.isfinite(value)


def _edge_ends(edge_key):
    """'e(v0,v1)' 形式の辺IDから両端頂点IDのタプルを返す。"""
    if not (isinstance(edge_key, str) and edge_key.startswith("e(") and edge_key.endswith(")")):
        return None
    inner = edge_key[2:-1]
    parts = inner.split(",")
    if len(parts) != 2 or not parts[0] or not parts[1]:
        return None
    return parts[0], parts[1]


def validate_zones_spec(zones):
    """名前付き領域仕様辞書を検証し、正規化したコピーを返す。

    書式:
        {
            "zone_name": {
                "ids": ["v0", "f0", ...],             # 任意: 明示頂点/面ID（非空配列）
                "materials": [0, 1, ...],             # 任意: 非負整数の材質番号配列
                "key_motion": {                       # 任意: 表情キー変位量（mm）
                    "key": "jawOpen",
                    "min_mm": 1.0,                    # 任意（0以上・有限）
                    "max_mm": 10.0,                   # 任意（0以上・有限）
                },
            }
        }
    複数条件を同時指定した場合は積集合（AND）で要素を抽出する。
    """
    if not isinstance(zones, dict) or not zones:
        raise ValueError("zones は空でない名前付き領域辞書で指定してください")
    out = {}
    for name, spec in zones.items():
        if not _is_nonempty_str(name) or name != name.strip():
            raise ValueError(f"領域名が不正です: {name!r}（前後に空白のない空でない文字列）")
        if not isinstance(spec, dict):
            raise ValueError(f"領域 '{name}' の定義は辞書である必要があります")
        unknown = set(spec) - _ZONE_COND_KEYS
        if unknown:
            raise ValueError(f"領域 '{name}' に未知のキーがあります: {sorted(unknown)}")
        if not spec:
            raise ValueError(f"領域 '{name}' の条件が空です（ids / materials / key_motion のいずれかが必要）")

        entry = {}
        if "ids" in spec:
            ids = spec["ids"]
            if (not isinstance(ids, list) or not ids
                    or not all(_is_nonempty_str(x) and x == x.strip() for x in ids)):
                raise ValueError(f"領域 '{name}': ids は空でない要素ID文字列の配列である必要があります")
            entry["ids"] = list(dict.fromkeys(ids))

        if "materials" in spec:
            mats = spec["materials"]
            if (not isinstance(mats, list) or not mats
                    or not all(type(m) is int and m >= 0 for m in mats)):
                raise ValueError(f"領域 '{name}': materials は空でない非負整数の配列である必要があります")
            entry["materials"] = list(dict.fromkeys(mats))

        if "key_motion" in spec:
            km = spec["key_motion"]
            if not isinstance(km, dict):
                raise ValueError(f"領域 '{name}': key_motion は辞書である必要があります")
            km_unknown = set(km) - _KEY_MOTION_KEYS
            if km_unknown:
                raise ValueError(f"領域 '{name}': key_motion に未知のキーがあります: {sorted(km_unknown)}")
            key_name = km.get("key")
            if not _is_nonempty_str(key_name) or key_name != key_name.strip():
                raise ValueError(f"領域 '{name}': key_motion.key は空でない表情キー名が必要です")
            has_min = "min_mm" in km
            has_max = "max_mm" in km
            if not has_min and not has_max:
                raise ValueError(f"領域 '{name}': key_motion には min_mm または max_mm の少なくとも一方が必要です")
            km_entry = {"key": key_name}
            if has_min:
                min_mm = km["min_mm"]
                if not _is_finite_number(min_mm) or min_mm < 0.0:
                    raise ValueError(f"領域 '{name}': key_motion.min_mm は0以上の有限数値が必要です")
                km_entry["min_mm"] = float(min_mm)
            if has_max:
                max_mm = km["max_mm"]
                if not _is_finite_number(max_mm) or max_mm < 0.0:
                    raise ValueError(f"領域 '{name}': key_motion.max_mm は0以上の有限数値が必要です")
                km_entry["max_mm"] = float(max_mm)
            if has_min and has_max and km_entry["min_mm"] > km_entry["max_mm"]:
                raise ValueError(
                    f"領域 '{name}': key_motion.min_mm ({km_entry['min_mm']}) が "
                    f"max_mm ({km_entry['max_mm']}) を超えています"
                )
            entry["key_motion"] = km_entry

        out[name] = entry
    return out


def _key_displacements_mm(surface, key_name, keys):
    """論理頂点IDごとの表情キー変位量（mm）を返す。"""
    if keys is None or not isinstance(keys, dict):
        raise ValueError(f"表情キー '{key_name}' の変位データ（keys）が指定されていません")
    if key_name not in keys:
        raise ValueError(f"表情キー '{key_name}' が keys に存在しません")
    arr = np.asarray(keys[key_name], dtype=float)
    n_slots = len(surface.values)
    if arr.shape != (n_slots, 3):
        raise ValueError(f"表情キー '{key_name}' の形状 {arr.shape} が頂点数 ({n_slots}, 3) と一致しません")
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"表情キー '{key_name}' に非有限値が含まれています")
    norms_mm = np.linalg.norm(arr, axis=1) * _MM_PER_M
    disp = {}
    for vid, d in zip(surface.ids, norms_mm):
        val = float(d)
        prev = disp.get(vid)
        if prev is None or val > prev:
            disp[vid] = val
    return disp


def build_zones(surface, zones_spec, *, keys=None):
    """初期 Surface 上で各領域の論理頂点ID集合・面ID集合を構築する。

    戻り値: {zone_name: {"vertices": set[str], "faces": set[str]}}
    複数条件を同時指定した場合は積集合（AND）で抽出する。
    """
    validated = validate_zones_spec(zones_spec)
    n_faces = len(surface.faces)
    if n_faces != len(surface.fid) or n_faces != len(surface.mat):
        raise ValueError("Surface の面・面ID・材質配列の長さが一致しません")

    active_faces = set(surface.fid)
    active_verts = {surface.ids[a] for f in surface.faces for a in f}
    face_verts_map = {
        fid: {surface.ids[a] for a in f}
        for fid, f in zip(surface.fid, surface.faces)
    }
    disp_cache = {}
    result = {}

    for name, spec in validated.items():
        v_sets = []
        f_sets = []

        if "ids" in spec:
            id_verts = set()
            id_faces = set()
            for item in spec["ids"]:
                if item in active_faces:
                    id_faces.add(item)
                    id_verts.update(face_verts_map[item])
                elif item in active_verts:
                    id_verts.add(item)
                else:
                    raise ValueError(f"領域 '{name}': 指定ID '{item}' が現在の Surface に存在しません")
            # 頂点IDで指定された場合、全頂点が集合に含まれる面も領域面として含める。
            for fid, fv in face_verts_map.items():
                if fv and fv.issubset(id_verts):
                    id_faces.add(fid)
            v_sets.append(id_verts)
            f_sets.append(id_faces)

        if "materials" in spec:
            mat_set = set(spec["materials"])
            mat_faces = {
                fid for fid, m in zip(surface.fid, surface.mat)
                if int(m) in mat_set
            }
            mat_verts = set()
            for fid in mat_faces:
                mat_verts.update(face_verts_map[fid])
            v_sets.append(mat_verts)
            f_sets.append(mat_faces)

        if "key_motion" in spec:
            km = spec["key_motion"]
            key_name = km["key"]
            if key_name not in disp_cache:
                disp_cache[key_name] = _key_displacements_mm(surface, key_name, keys)
            disp_map = disp_cache[key_name]
            lo = km.get("min_mm", 0.0)
            hi = km.get("max_mm", math.inf)
            km_verts = {
                vid for vid in active_verts
                if lo <= disp_map.get(vid, 0.0) <= hi
            }
            # 境界の誤混入を防ぐため、構成頂点のすべてが条件を満たす面だけを含める。
            km_faces = {
                fid for fid, fv in face_verts_map.items()
                if fv and fv.issubset(km_verts)
            }
            v_sets.append(km_verts)
            f_sets.append(km_faces)

        verts = set.intersection(*v_sets) if v_sets else set()
        faces = set.intersection(*f_sets) if f_sets else set()
        if not verts and not faces:
            raise ValueError(f"領域 '{name}': 条件に一致する頂点・面がありません")
        # 残った面が使う頂点が別条件で欠けた場合は、明示的かつ整合した集合のみを残す。
        if faces:
            faces = {fid for fid in faces if face_verts_map[fid].issubset(verts)}
        result[name] = {"vertices": verts, "faces": faces}

    return result


def _trace_lineage(key, active_set, children, visited):
    """系譜（children）をたどり、現在有効な要素IDをすべて返す。"""
    if key in active_set:
        return [key]
    if key in visited:
        return []
    visited.add(key)
    out = []
    for child in children.get(key, ()):
        out.extend(_trace_lineage(child, active_set, children, visited))
    return out


def _validate_zone_record(zone_record):
    if not isinstance(zone_record, dict) or not {"vertices", "faces"}.issubset(zone_record):
        raise ValueError("zone_record は 'vertices' と 'faces' を持つ辞書である必要があります")
    verts = zone_record["vertices"]
    faces = zone_record["faces"]
    if not isinstance(verts, (set, frozenset, list, tuple)):
        raise ValueError("zone_record.vertices は文字列IDの集合または配列である必要があります")
    if not isinstance(faces, (set, frozenset, list, tuple)):
        raise ValueError("zone_record.faces は文字列IDの集合または配列である必要があります")
    return verts, faces


def resolve_zone(surface, zone_record, *, kind="faces"):
    """細分・分割・面取り・結合・削除後の Surface 上で、領域の現在有効IDを返す。

    kind: "faces" | "vertices" | "both"
    """
    if kind not in _VALID_KINDS:
        raise ValueError(f"kind は {sorted(_VALID_KINDS)} のいずれかで指定してください: {kind!r}")
    raw_verts, raw_faces = _validate_zone_record(zone_record)
    children = surface.children

    active_faces = set(surface.fid)
    cur_faces = set()
    if raw_faces:
        visited_f = set()
        for fid in raw_faces:
            cur_faces.update(_trace_lineage(fid, active_faces, children, visited_f))

    if kind == "faces":
        return cur_faces

    active_verts = {surface.ids[a] for f in surface.faces for a in f}
    cur_verts = set()
    if raw_verts:
        visited_v = set()
        for vid in raw_verts:
            cur_verts.update(_trace_lineage(vid, active_verts, children, visited_v))
    # subdiv / split_edge が生成する辺の中点・面中心は元頂点の children に入らないため、
    # 系譜をたどった子面の構成頂点から継承する。
    if cur_faces:
        for fid, f in zip(surface.fid, surface.faces):
            if fid in cur_faces:
                cur_verts.update(surface.ids[a] for a in f)

    if kind == "vertices":
        return cur_verts
    return {"vertices": cur_verts, "faces": cur_faces}


def _validate_name_list(value, field_name, label, known_zones=None):
    if (not isinstance(value, list) or not value
            or not all(_is_nonempty_str(x) and x == x.strip() for x in value)):
        raise ValueError(f"{label}: {field_name} は空でない領域名の配列である必要があります")
    names = list(dict.fromkeys(value))
    if known_zones is not None:
        missing = [n for n in names if n not in known_zones]
        if missing:
            raise ValueError(f"{label}: 未定義の領域名があります {missing}")
    return names


def has_zone_fields(steps):
    """steps のいずれかに zone / zones / protect_zones が含まれるか判定する。"""
    if not isinstance(steps, list):
        return False
    return any(isinstance(s, dict) and bool(_ZONE_STEP_KEYS.intersection(s)) for s in steps)


def checked_zone_steps(steps, zones_spec, checked_fn):
    """zones 定義と zone 付き steps を検証し、既存の checked_fn と組み合わせて構文検査する。

    戻り値は zone / zones / protect_zones を保持したままの steps。
    """
    validate_zone_steps(steps, zones_spec)
    # history.checked() を変更せず再利用するため、検証コピーのみ zone 指定を一時置換する。
    probe = []
    for step in steps:
        has_target = ("zone" in step) or ("zones" in step)
        clean = _strip_zone_fields(step)
        if has_target and clean.get("op") in ("merge", "bevel", "delete") and "ids" not in clean:
            clean["ids"] = ["__zone__"]
        probe.append(clean)
    checked_fn(probe)
    return steps


def validate_zone_steps(steps, zones_spec=None):
    """zones_spec と steps 内の zone / zones / protect_zones の構文・排他ルールを検証する。"""
    if not isinstance(steps, list):
        raise ValueError("操作は配列で指定してください")
    known = None
    if zones_spec is not None:
        known = validate_zones_spec(zones_spec)

    for i, step in enumerate(steps):
        if not isinstance(step, dict):
            raise ValueError(f"操作{i + 1}: 操作は辞書で指定してください")
        label = step.get("id", f"操作{i + 1}")
        has_zone = "zone" in step
        has_zones = "zones" in step
        has_protect = "protect_zones" in step
        if (has_zone or has_zones or has_protect) and known is None:
            raise ValueError(f"{label}: zone / zones / protect_zones を使うには部品に zones 定義が必要です")
        if has_zone and has_zones:
            raise ValueError(f"{label}: zone と zones は同時に指定できません")
        if "ids" in step and (has_zone or has_zones):
            raise ValueError(f"{label}: ids と zone / zones は併用できません。どちらか一方を指定してください")

        target_names = []
        if has_zone:
            z = step["zone"]
            if not _is_nonempty_str(z) or z != z.strip():
                raise ValueError(f"{label}: zone は空でない領域名文字列である必要があります")
            if known is not None and z not in known:
                raise ValueError(f"{label}: 未定義の領域名 '{z}' が指定されています")
            target_names = [z]
        elif has_zones:
            target_names = _validate_name_list(step["zones"], "zones", label, known)

        protect_names = []
        if has_protect:
            protect_names = _validate_name_list(step["protect_zones"], "protect_zones", label, known)

        overlap = set(target_names).intersection(protect_names)
        if overlap:
            raise ValueError(f"{label}: 対象領域と protect_zones が重複しています {sorted(overlap)}")

    return steps


def _strip_zone_fields(step):
    return {k: deepcopy(v) for k, v in step.items() if k not in _ZONE_STEP_KEYS}


def _step_affected_elements(sim, clean_step):
    """直接 ids 指定ステップが影響を与える (論理頂点集合, 面集合, 選択IDリスト) を返す。"""
    if "ids" not in clean_step:
        all_faces = set(sim.fid)
        all_verts = {sim.ids[a] for f in sim.faces for a in f}
        return all_verts, all_faces, None

    selected, op_edges = sim._select_with_edges(
        clean_step["ids"], clean_step.get("all_children", False)
    )
    face_set = set(sim.fid)
    sel_faces = {k for k in selected if k in face_set}
    sel_verts = set()
    for k in selected:
        if k in face_set:
            continue
        ends = _edge_ends(k)
        if ends is not None:
            sel_verts.update(ends)
        else:
            sel_verts.add(k)
    if sel_faces:
        for fid, f in zip(sim.fid, sim.faces):
            if fid in sel_faces:
                sel_verts.update(sim.ids[a] for a in f)
    # 辺選択が edge 辞書にのみ存在するケースにも対応
    if any(k.startswith("e(") for k in selected):
        edges = sim.edges() if op_edges is None else op_edges
        for k in selected:
            if k in edges:
                _, a, b = edges[k][0]
                sel_verts.add(sim.ids[a])
                sel_verts.add(sim.ids[b])
    return sel_verts, sel_faces, selected


def _zones_of_vertex(vid, resolved):
    return {name for name, rec in resolved.items() if vid in rec["vertices"]}


def _check_merge_cross_zone(label, verts, resolved, protected_verts):
    """merge 対象2頂点が保護領域・異領域間にまたがっていないか検証する。"""
    v_list = sorted(verts)
    if len(v_list) != 2:
        return
    u, v = v_list
    if u in protected_verts or v in protected_verts:
        hit = sorted({u, v}.intersection(protected_verts))
        raise ValueError(f"{label}: protect_zones の頂点を merge できません {hit}")
    zu = _zones_of_vertex(u, resolved)
    zv = _zones_of_vertex(v, resolved)
    if zu != zv and (zu or zv):
        raise ValueError(
            f"{label}: 異領域間の merge は禁止されています "
            f"({u}: {sorted(zu)}, {v}: {sorted(zv)})"
        )


def expand_zone_steps(surface, steps, zones_spec, *, keys=None, target=None):
    """steps 内の zone / zones / protect_zones を検証・展開し、通常の History 用ステップ列を返す。

    - 細分（subdiv）・split_edge・bevel・merge・delete の履歴を仮評価しながら
      各段階の resolve_zone() 結果を用いてIDを展開する。
    - 保護領域への干渉、異領域間の誤結合（merge）・誤移動・誤削除を検出したら
      日本語 ValueError で停止する。
    - 既存の history.checked() を変更せずにそのまま渡せるステップ列を返す。
    """
    validated_zones = validate_zones_spec(zones_spec)
    validate_zone_steps(steps, validated_zones)
    zone_records = build_zones(surface, validated_zones, keys=keys)

    sim = deepcopy(surface)
    expanded = []

    for step in steps:
        label = step.get("id", "?")
        op = step.get("op")
        targets = step.get("targets", ("film", "game", "physics"))
        if target is not None and target not in targets:
            # 対象外のターゲットでは系譜を進めず、zone フィールドのみ除去せず/検証済みとしてスキップ。
            expanded.append(_strip_zone_fields(step))
            continue

        resolved = {
            name: resolve_zone(sim, rec, kind="both")
            for name, rec in zone_records.items()
        }

        has_target_zone = ("zone" in step) or ("zones" in step)
        target_names = (
            [step["zone"]] if "zone" in step
            else list(dict.fromkeys(step["zones"])) if "zones" in step
            else []
        )
        protect_names = list(dict.fromkeys(step.get("protect_zones", [])))
        protected_verts = set().union(*(resolved[n]["vertices"] for n in protect_names)) if protect_names else set()
        protected_faces = set().union(*(resolved[n]["faces"] for n in protect_names)) if protect_names else set()

        clean = _strip_zone_fields(step)

        if has_target_zone:
            if op == "subdiv":
                raise ValueError(
                    f"{label}: subdiv は網目全体を対象とするため zone / zones は指定できません"
                    "（既存頂点を固定する場合は scheme='linear' を使用してください）"
                )
            target_verts = set().union(*(resolved[n]["vertices"] for n in target_names))
            target_faces = set().union(*(resolved[n]["faces"] for n in target_names))
            other_names = [n for n in resolved if n not in target_names]
            other_verts = set().union(*(resolved[n]["vertices"] for n in other_names)) if other_names else set()
            other_faces = set().union(*(resolved[n]["faces"] for n in other_names)) if other_names else set()

            if op == "move":
                if not target_verts:
                    raise ValueError(f"{label}: 対象領域 {target_names} に移動できる有効頂点がありません")
                hit_prot = target_verts.intersection(protected_verts)
                if hit_prot:
                    raise ValueError(
                        f"{label}: protect_zones と頂点を共有しているため移動できません "
                        f"(例: {sorted(hit_prot)[:6]})"
                    )
                hit_other = target_verts.intersection(other_verts)
                if hit_other:
                    hit_zones = sorted({n for n in other_names if resolved[n]["vertices"].intersection(hit_other)})
                    raise ValueError(
                        f"{label}: 異領域 {hit_zones} と頂点を共有しているため誤移動になります "
                        f"(例: {sorted(hit_other)[:6]})"
                    )
                clean["ids"] = sorted(target_verts)
                clean.pop("all_children", None)

            elif op == "delete":
                if not target_faces:
                    raise ValueError(f"{label}: 対象領域 {target_names} に削除できる有効面がありません")
                hit_prot = target_faces.intersection(protected_faces)
                if hit_prot:
                    raise ValueError(
                        f"{label}: protect_zones の面が含まれているため削除できません "
                        f"(例: {sorted(hit_prot)[:6]})"
                    )
                hit_other = target_faces.intersection(other_faces)
                if hit_other:
                    hit_zones = sorted({n for n in other_names if resolved[n]["faces"].intersection(hit_other)})
                    raise ValueError(
                        f"{label}: 異領域 {hit_zones} と面を共有しているため誤削除になります "
                        f"(例: {sorted(hit_other)[:6]})"
                    )
                clean["ids"] = sorted(target_faces)
                clean.pop("all_children", None)

            elif op == "merge":
                if len(target_verts) != 2:
                    raise ValueError(
                        f"{label}: merge の zone 指定は頂点数が2個の場合のみ対応します（現在 {len(target_verts)} 個）"
                    )
                _check_merge_cross_zone(label, target_verts, resolved, protected_verts)
                clean["ids"] = sorted(target_verts)

            elif op == "bevel":
                if len(target_verts) != 1:
                    raise ValueError(
                        f"{label}: bevel の zone 指定は頂点数が1個の場合のみ対応します（現在 {len(target_verts)} 個）"
                    )
                hit_prot = target_verts.intersection(protected_verts)
                if hit_prot:
                    raise ValueError(f"{label}: protect_zones の頂点は bevel できません {sorted(hit_prot)}")
                clean["ids"] = sorted(target_verts)

            elif op == "split_edge":
                raise ValueError(
                    f"{label}: split_edge は1辺IDを明示指定する必要があります（zone / zones は使用できません）"
                )
            else:
                raise ValueError(f"{label}: zone / zones に対応していない操作です: {op!r}")

        else:
            # zone / zones 指定なし: protect_zones と異領域間 merge の安全検証を行う。
            if op == "subdiv":
                scheme = clean.get("scheme", "catmull_clark")
                if protect_names and scheme != "linear":
                    raise ValueError(
                        f"{label}: protect_zones が指定されている場合、既存頂点を動かす "
                        f"scheme='{scheme}' の subdiv は使用できません（scheme='linear' を指定してください）"
                    )
            elif op == "move" and (protect_names):
                sel_verts, _, _ = _step_affected_elements(sim, clean)
                hit_prot = sel_verts.intersection(protected_verts)
                if hit_prot:
                    raise ValueError(
                        f"{label}: protect_zones の頂点を移動しようとしました "
                        f"(例: {sorted(hit_prot)[:6]})"
                    )
            elif op == "delete" and protect_names:
                _, sel_faces, _ = _step_affected_elements(sim, clean)
                hit_prot = sel_faces.intersection(protected_faces)
                if hit_prot:
                    raise ValueError(
                        f"{label}: protect_zones の面を削除しようとしました "
                        f"(例: {sorted(hit_prot)[:6]})"
                    )
            elif op == "merge":
                sel_verts, _, _ = _step_affected_elements(sim, clean)
                _check_merge_cross_zone(label, sel_verts, resolved, protected_verts)
            elif op == "bevel" and protect_names:
                sel_verts, _, _ = _step_affected_elements(sim, clean)
                hit_prot = sel_verts.intersection(protected_verts)
                if hit_prot:
                    raise ValueError(f"{label}: protect_zones の頂点を bevel しようとしました {sorted(hit_prot)}")
            elif op == "split_edge" and protect_names:
                sel_verts, _, _ = _step_affected_elements(sim, clean)
                hit_prot = sel_verts.intersection(protected_verts)
                if hit_prot:
                    raise ValueError(f"{label}: protect_zones の境界辺を分割しようとしました {sorted(hit_prot)}")

        try:
            sim.apply(clean)
        except ValueError as e:
            raise ValueError(f"{label}: {e}") from e
        expanded.append(clean)

    return expanded


def _vertex_positions_map(surface):
    pos = {}
    for vid, xyz in zip(surface.ids, surface.values[:, :3]):
        pos.setdefault(vid, []).append(xyz)
    return pos


def check_zone_isolation(before_surface, after_surface, zones_before, edited_zones):
    """編集対象外の領域の頂点座標変位が 0.0 mm・面数が不変であることを検証する。

    戻り値:
        {
            "ok": bool,
            "edited_zones": list[str],
            "unmodified_zones": list[str],
            "max_unmodified_disp_mm": float,
            "zones": {name: {...}},
            "violations": list[str],
        }
    """
    if isinstance(edited_zones, str):
        edited_set = {edited_zones}
    else:
        edited_set = set(edited_zones)
    unknown = edited_set - set(zones_before)
    if unknown:
        raise ValueError(f"edited_zones に未定義の領域名があります: {sorted(unknown)}")

    before_pos = _vertex_positions_map(before_surface)
    after_pos = _vertex_positions_map(after_surface)
    after_active_verts = {after_surface.ids[a] for f in after_surface.faces for a in f}

    zone_reports = {}
    violations = []
    max_unmodified_disp_mm = 0.0
    unmodified = []

    for name, rec in zones_before.items():
        is_edited = name in edited_set
        b_faces = resolve_zone(before_surface, rec, kind="faces")
        a_faces = resolve_zone(after_surface, rec, kind="faces")
        b_verts = resolve_zone(before_surface, rec, kind="vertices")

        max_disp_mm = 0.0
        missing = []
        for vid in sorted(b_verts):
            if vid not in before_pos:
                continue
            targets = _trace_lineage(vid, after_active_verts, after_surface.children, set())
            if not targets:
                missing.append(vid)
                continue
            b_slots = before_pos[vid]
            for tid in targets:
                a_slots = after_pos.get(tid, ())
                if not a_slots:
                    continue
                if len(b_slots) == len(a_slots):
                    for bp, ap in zip(b_slots, a_slots):
                        d = float(np.linalg.norm(ap - bp) * _MM_PER_M)
                        if d > max_disp_mm:
                            max_disp_mm = d
                else:
                    bp = b_slots[0]
                    for ap in a_slots:
                        d = float(np.linalg.norm(ap - bp) * _MM_PER_M)
                        if d > max_disp_mm:
                            max_disp_mm = d

        face_unchanged = (len(b_faces) == len(a_faces))
        isolated = (max_disp_mm == 0.0) and face_unchanged and (not missing)
        zone_reports[name] = {
            "edited": is_edited,
            "max_disp_mm": max_disp_mm,
            "face_count_before": len(b_faces),
            "face_count_after": len(a_faces),
            "face_count_unchanged": face_unchanged,
            "missing_vertices": missing,
            "isolated": isolated,
        }
        if not is_edited:
            unmodified.append(name)
            if max_disp_mm > max_unmodified_disp_mm:
                max_unmodified_disp_mm = max_disp_mm
            if max_disp_mm != 0.0:
                violations.append(
                    f"非編集領域 '{name}' の頂点が {max_disp_mm:.6f} mm 移動しています"
                )
            if not face_unchanged:
                violations.append(
                    f"非編集領域 '{name}' の面数が変化しました ({len(b_faces)} -> {len(a_faces)})"
                )
            if missing:
                violations.append(
                    f"非編集領域 '{name}' の頂点が消失しました ({len(missing)} 点: {missing[:6]})"
                )

    return {
        "ok": len(violations) == 0,
        "edited_zones": sorted(edited_set),
        "unmodified_zones": sorted(unmodified),
        "max_unmodified_disp_mm": max_unmodified_disp_mm,
        "zones": zone_reports,
        "violations": violations,
    }


__all__ = [
    "validate_zones_spec",
    "build_zones",
    "resolve_zone",
    "has_zone_fields",
    "validate_zone_steps",
    "checked_zone_steps",
    "expand_zone_steps",
    "check_zone_isolation",
]
