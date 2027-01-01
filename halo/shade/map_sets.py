# Copyright (c) 2026 Lida
"""複数の部品（材質）を同時に着替えられる KHR_materials_variants を、計画 JSON から GLB へ足す。

    python -m halo.shade.map_sets source.glb sets.json out.glb

計画の形式:
    {"variants": [{"name": "雨", "materials": {"布": "wet", "革": "wet"}},
                  {"name": "乾", "materials": {"布": "dry"}}]}

materials は「材質名: マップフォルダ名」。フォルダは計画 JSON と同じ場所の直下に置く。
選択肢に書かない材質は、その選択肢では標準材質のままになる。標準材質と既存の選択肢は変えない。
画像はフォルダごとに 1 組、複製する材質は「元材質とフォルダの組」ごとに 1 つだけ作る。
マップの規格は apply_maps、選択肢の一覧と固定は map_variants と同じ。
"""
import argparse, copy, json, sys
from pathlib import Path

from halo.shade import apply_maps as _am, map_variants as _mv

MAX_VARIANTS, MAX_ASSIGNMENTS = 16, 64
MAX_PLAN_BYTES = 1 << 20
_LABEL = "計画 JSON"


# ---- 計画 ------------------------------------------------------------------

def _keys(v, want, label):
    if not isinstance(v, dict) or set(v) != set(want):
        raise ValueError(f"{_LABEL}: {label}には {', '.join(want)} だけを書いてください")


def _text(v, label):
    _mv._check_name(v, f"{_LABEL}: {label}")
    try:
        v.encode("utf-8")
    except UnicodeEncodeError:
        raise ValueError(f"{_LABEL}: {label}に使えない文字があります") from None


def _check_folder_name(name):
    """どの OS でも、計画と同じ場所の直下 1 階層だけを指す名前に限る。"""
    _text(name, "フォルダ名")
    # 末尾の点と空白は Windows で無視されるため、別名や親を指す名前になりうる
    if any(c in '/\\:' or ord(c) < 32 for c in name) or name[-1] in ". ":
        raise ValueError(f"{_LABEL}: フォルダ名は直下の 1 階層だけを指定してください")


def _read_plan(path):
    """計画を確かめ、[(選択肢名, {材質名: フォルダ名})] を返す。"""
    data = _am._read(path, MAX_PLAN_BYTES, _LABEL)
    try:
        plan = json.loads(data.decode("utf-8"), object_pairs_hook=_am._unique_object, parse_constant=_am._bad_constant)
    except RecursionError:
        raise ValueError(f"{_LABEL}: 入れ子が深すぎます") from None
    except (UnicodeDecodeError, json.JSONDecodeError):
        raise ValueError(f"{_LABEL}: UTF-8（BOM なし）の JSON として読めません") from None
    except ValueError as e:
        raise ValueError(f"{_LABEL}: {e}") from None
    _keys(plan, ("variants",), "全体")
    rows = plan["variants"]
    if not isinstance(rows, list) or not 1 <= len(rows) <= MAX_VARIANTS:
        raise ValueError(f"{_LABEL}: variants は 1〜{MAX_VARIANTS} 個の配列が必要です")
    out, names, total = [], set(), 0
    for row in rows:
        _keys(row, ("name", "materials"), "選択肢")
        name, parts = row["name"], row["materials"]
        _text(name, "選択肢名")
        if name in names:
            raise ValueError(f"{_LABEL}: 選択肢の名前が重複しています")
        names.add(name)
        if not isinstance(parts, dict) or not parts:
            raise ValueError(f"{_LABEL}: materials は空でないオブジェクトが必要です")
        total += len(parts)
        if total > MAX_ASSIGNMENTS:
            raise ValueError(f"{_LABEL}: 割当は合計 {MAX_ASSIGNMENTS} 個までです")
        for material, folder in parts.items():
            _text(material, "材質名")
            _check_folder_name(folder)
        out.append((name, parts))
    return out


# ---- 組立て ----------------------------------------------------------------

def _find_targets(g, plan):
    """計画に出る材質を全て確かめ、({材質名: 添字}, 注意事項) を返す。"""
    placed = {n["mesh"] for n in g.j.get("nodes", []) if "mesh" in n}
    defaults = {p.get("material") for mi, p in _mv._primitives(g.j) if mi in placed}
    targets, notes = {}, []
    for material in dict.fromkeys(m for _, parts in plan for m in parts):
        try:
            index, found = _am._find_target(g, material)
            if index not in defaults:
                raise ValueError("対象材質は配置された形状の標準材質として使われていません")
        except ValueError as e:
            raise ValueError(f"材質「{material}」: {e}") from e
        targets[material] = index
        notes += [f"材質「{material}」: {n}" for n in found]
    notes += _mv._link_notes(g.j, set(targets.values()))
    if "materialProperties" in _am._dict(_am._dict(g.j, "extensions"), "VRM"):
        notes.append("VRM 0.x の materialProperties には、追加した材質の項目がありません")
    return targets, notes


def _load_sets(root, plan, used):
    """使うフォルダを 1 度ずつ読み、({フォルダ名: 組の番号}, 組の一覧) を返す。used は既存 BIN の長さ。"""
    slots, ids, sets = {}, {}, []
    for folder in dict.fromkeys(f for _, parts in plan for f in parts.values()):
        path = root / folder
        try:
            st = _am._lstat(path, "マップフォルダ")
            # 大文字小文字を区別しない環境では、違う綴りが同じフォルダを指す
            key = (st.st_dev, st.st_ino) if st.st_ino else folder
            if key not in ids:
                size, has_ao, images = _am._load_maps(path)
                used += sum(len(data) for _, data in images)
                if used > _am.MAX_GLB_BYTES:
                    raise ValueError("画像の合計が GLB の上限を超えます")
                ids[key] = len(sets)
                sets.append({"folder": folder, "size": size, "ao": has_ao, "images": images})
        except ValueError as e:
            raise ValueError(f"フォルダ「{folder}」: {e}") from e
        slots[folder] = ids[key]
    return slots, sets


def build(source, plan, output):
    """source へ計画 JSON（パス plan）の選択肢を全て足し、新規ファイル output に書く。

    検査に落ちた場合は ValueError、output が既にある場合は FileExistsError。
    どちらの場合も output には何も残さず、既存ファイルにも触れない。
    """
    source, plan_path, output = Path(source), Path(plan), Path(output)
    plan = _read_plan(plan_path)
    g, names = _mv._open(source, output)
    for name, _ in plan:
        if name in names:
            raise ValueError(f"同じ名前の選択肢が既にあります: {name}")
    targets, notes = _find_targets(g, plan)
    slots, sets = _load_sets(plan_path.parent, plan, len(g.bin))

    # 材質は「元材質と組」ごとに 1 つ。uses はそれを使う選択肢の番号
    j, blob = g.j, bytearray(g.bin)
    mats = j["materials"]
    textures = [_am._append_maps(j, blob, item["images"]) for item in sets]
    taken, made, uses = {m.get("name") for m in mats}, {}, {}
    for vi, (_, parts) in enumerate(plan, len(names)):
        for material, folder in parts.items():
            target, slot = targets[material], slots[folder]
            key = (target, slot)
            if key not in made:
                stem = name = f"{material} ({sets[slot]['folder']})"
                n = 2
                while name in taken:
                    name, n = f"{stem} {n}", n + 1
                taken.add(name)
                mat = copy.deepcopy(mats[target])
                mat["name"] = name
                _am._apply_textures(mat, textures[slot])
                made[key] = len(mats)
                mats.append(mat)
            uses.setdefault(key, []).append(vi)

    root = j.setdefault("extensions", {}).setdefault(_mv.EXT, {})
    root.setdefault("variants", []).extend({"name": name} for name, _ in plan)
    if _mv.EXT not in j.setdefault("extensionsUsed", []):
        j["extensionsUsed"].append(_mv.EXT)
    changed = dict.fromkeys(targets.values(), 0)
    for _, prim in _mv._primitives(j):
        target = prim.get("material")
        if target in changed:
            ext = prim.setdefault("extensions", {}).setdefault(_mv.EXT, {})
            ext.setdefault("mappings", []).extend(
                {"material": made[key], "variants": list(refs)} for key, refs in uses.items() if key[0] == target)
            changed[target] += 1
    _mv._check_variants(j)
    _am._publish(output, j, bytes(blob))
    return {"variants": [{"name": name, "index": vi,
                          "materials": [{"material": m, "folder": f, "material_index": targets[m],
                                         "variant_material_index": made[targets[m], slots[f]],
                                         "primitives": changed[targets[m]]} for m, f in parts.items()]}
                         for vi, (name, parts) in enumerate(plan, len(names))],
            "sets": [{k: s[k] for k in ("folder", "size", "ao")} for s in sets],
            "added_materials": len(made), "added_images": sum(len(s["images"]) for s in sets), "notes": notes}


def main(argv=None):
    p = argparse.ArgumentParser(prog="python -m halo.shade.map_sets",
                                description="複数の材質を同時に替える選択肢を、計画 JSON から GLB へ足す")
    p.add_argument("source", help="入力 GLB")
    p.add_argument("plan", help="計画 JSON（マップフォルダは同じ場所の直下）")
    p.add_argument("output", help="新規に作る GLB")
    a = p.parse_args(argv)
    try:
        result = build(a.source, a.plan, a.output)
    except (ValueError, OSError) as e:
        # OSError の既定表示は絶対パスを含むため理由だけを出す
        print(f"失敗: {getattr(e, 'strerror', None) or e}", file=sys.stderr)
        return 1
    print(json.dumps(result, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
