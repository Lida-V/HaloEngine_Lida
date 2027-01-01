# Copyright (c) 2026 Lida
"""PNG マップ一式を、標準材質を変えずに KHR_materials_variants の選択肢として GLB へ足す。

    python -m halo.shade.map_variants source.glb folder out.glb --material 材質名 --variant 選択肢名
    python -m halo.shade.map_variants source.glb out.glb --select 選択肢名

前者は対象材質の複製へマップを埋め込み、対象材質を標準とする全 primitive に対応を足す。
後者は選択肢を標準材質へ反映し、拡張を取り除いた非対応ビューア向けの GLB を作る。
どちらも既存の配列は並びを保ち、既存 BIN は先頭にそのまま残す。マップの規格は apply_maps と同じ。
"""
import argparse, copy, json, os, sys
from pathlib import Path

from halo.shade import apply_maps as _am

EXT = "KHR_materials_variants"


# ---- 検査 ------------------------------------------------------------------

def _open(source, output):
    """出力先を確かめてから入力を読み、(Glb, 選択肢名の一覧) を返す。"""
    if os.path.lexists(output):
        raise FileExistsError("出力先が既にあります")
    if not output.parent.is_dir():
        raise ValueError("出力先のフォルダがありません")
    g = _am._load_glb(source)
    _am._check_container(g)
    return g, _check_variants(g.j)


def _check_name(name, label):
    if not isinstance(name, str) or not name.strip():
        raise ValueError(f"{label}が必要です")


def _primitives(j):
    for mi, mesh in enumerate(j.get("meshes", [])):
        for prim in _am._list(mesh, "primitives"):
            yield mi, prim


def _mappings(prim):
    return _am._dict(_am._dict(prim, "extensions"), EXT).get("mappings", [])


def _check_variants(j):
    """選択肢と全 primitive の対応を確かめ、選択肢名を順に返す。拡張が無ければ空。"""
    for key in ("extensionsUsed", "extensionsRequired"):
        v = j.get(key, [])
        if not isinstance(v, list) or not all(isinstance(x, str) for x in v):
            raise ValueError(f"入力 GLB: {key} は文字列の配列が必要です")
    names = []
    if EXT in _am._dict(j, "extensions"):
        names = [v.get("name") for v in _am._list(_am._dict(j["extensions"], EXT), "variants")]
        if not names or not all(isinstance(n, str) for n in names):
            raise ValueError("入力 GLB: variants が空か、名前の無い選択肢があります")
        if len(set(names)) != len(names):
            raise ValueError("入力 GLB: 選択肢の名前が重複しています")
    count = len(j.get("materials", []))
    for _, prim in _primitives(j):
        if "material" in prim:
            _am._index(prim["material"], count, "primitive.material")
        if EXT not in _am._dict(prim, "extensions"):
            continue
        mappings = _am._list(_am._dict(prim["extensions"], EXT), "mappings")
        if not mappings:
            raise ValueError("入力 GLB: mappings が空です")
        seen = set()
        for m in mappings:
            _am._index(m.get("material"), count, "mappings.material")
            refs = m.get("variants")
            if not isinstance(refs, list) or not refs:
                raise ValueError("入力 GLB: mappings.variants は空でない配列が必要です")
            for r in refs:
                if _am._index(r, len(names), "mappings.variants") in seen:
                    raise ValueError("入力 GLB: 同じ primitive に同じ選択肢が複数回指定されています")
                seen.add(r)
    return names


def _link_notes(j, materials):
    """材質を添字で指すため、別の材質へ替わると効かなくなる動きを知らせる。"""
    notes = []
    prefixes = tuple(f"/materials/{i}/" for i in materials)
    for anim in _am._list(j, "animations"):
        for ch in _am._list(anim, "channels"):
            ext = _am._dict(_am._dict(ch, "target"), "extensions")
            p = _am._dict(ext, "KHR_animation_pointer").get("pointer")
            if isinstance(p, str) and p.startswith(prefixes) and not notes:
                notes.append("元の材質を動かすアニメーションがあり、選択肢の材質には効きません")
    stack = [v for k, v in _am._dict(j, "extensions").items() if k != EXT]
    while stack:
        v = stack.pop()
        if isinstance(v, dict):
            if type(v.get("material")) is int and v["material"] in materials:
                notes.append("元の材質を添字で指す拡張（表情など）があり、選択肢の材質には効きません")
                break
            stack.extend(v.values())
        elif isinstance(v, list):
            stack.extend(v)
    return notes


# ---- 追加 ------------------------------------------------------------------

def add(source, folder, output, *, material, variant):
    """材質 material の選択肢 variant として folder のマップを足し、新規ファイル output に書く。

    標準材質は変えない。variant は source にまだ無い名前に限る。
    検査に落ちた場合は ValueError、output が既にある場合は FileExistsError。
    どちらの場合も output には何も残さず、既存ファイルにも触れない。
    """
    source, folder, output = Path(source), Path(folder), Path(output)
    _check_name(material, "材質名")
    _check_name(variant, "選択肢名")
    g, names = _open(source, output)
    if variant in names:
        raise ValueError("同じ名前の選択肢が既にあります")
    target, notes = _am._find_target(g, material)
    placed = {n["mesh"] for n in g.j.get("nodes", []) if "mesh" in n}
    if not any(prim.get("material") == target and mi in placed for mi, prim in _primitives(g.j)):
        raise ValueError("対象材質は配置された形状の標準材質として使われていません")
    notes += _link_notes(g.j, {target})
    if "materialProperties" in _am._dict(_am._dict(g.j, "extensions"), "VRM"):
        notes.append("VRM 0.x の materialProperties には、追加した材質の項目がありません")
    size, has_ao, images = _am._load_maps(folder)

    # 同名にすると、次に材質名で指定したとき一意に決まらない
    mats = g.j["materials"]
    used = {m.get("name") for m in mats}
    base = name = f"{material} ({variant})"
    n = 2
    while name in used:
        name, n = f"{base} {n}", n + 1
    new = len(mats)
    mats.append({**copy.deepcopy(mats[target]), "name": name})
    j, blob = _am._embed(g, new, images)

    j.setdefault("extensions", {}).setdefault(EXT, {}).setdefault("variants", []).append({"name": variant})
    if EXT not in j.setdefault("extensionsUsed", []):
        j["extensionsUsed"].append(EXT)
    changed = 0
    for _, prim in _primitives(j):
        if prim.get("material") == target:
            ext = prim.setdefault("extensions", {}).setdefault(EXT, {})
            ext.setdefault("mappings", []).append({"material": new, "variants": [len(names)]})
            changed += 1
    _check_variants(j)
    _am._publish(output, j, blob)
    return {"material": material, "material_index": target, "variant": variant, "variant_index": len(names),
            "variant_material": name, "variant_material_index": new, "primitives": changed,
            "size": size, "ao": has_ao, "notes": notes}


# ---- 選択 ------------------------------------------------------------------

def _drop(owner, key):
    """owner[key] から拡張を除く。それで空になった入れ物は glTF で許されないので消す。"""
    box = owner.get(key)
    if box is not None and EXT in box:
        if isinstance(box, dict):
            del box[EXT]
        else:
            box[:] = [x for x in box if x != EXT]
        if not box:
            del owner[key]


def select(source, output, *, variant):
    """選択肢 variant を標準材質へ反映し、拡張を除いた新規ファイル output を書く。

    対応の無い primitive は標準材質のまま。使われなくなった材質と画像は添字を保つため残す。
    例外と出力の扱いは add と同じ。
    """
    source, output = Path(source), Path(output)
    _check_name(variant, "選択肢名")
    g, names = _open(source, output)
    if variant not in names:
        raise ValueError("指定名の選択肢がありません")
    index, j = names.index(variant), copy.deepcopy(g.j)
    changed, replaced = 0, set()
    for _, prim in _primitives(j):
        for m in _mappings(prim):
            if index in m["variants"] and prim.get("material") != m["material"]:
                if "material" in prim:
                    replaced.add(prim["material"])
                prim["material"] = m["material"]
                changed += 1
        _drop(prim, "extensions")
    notes = _link_notes(j, replaced)
    if not changed:
        notes.append("この選択肢で標準材質から替わる形状はありません")
    for key in ("extensions", "extensionsUsed", "extensionsRequired"):
        _drop(j, key)
    _am._publish(output, j, g.bin)
    return {"variant": variant, "variant_index": index, "primitives": changed, "notes": notes}


def inventory(source):
    """標準材質と、選択肢ごとにどの材質へ替わるかを添字付きで示す。"""
    g = _am._load_glb(Path(source))
    _am._check_container(g)
    names = _check_variants(g.j)
    materials = g.j.get("materials", [])
    choices = [dict(name=name, mappings=[]) for name in names]
    defaults = {}
    for mesh, prim in _primitives(g.j):
        index = prim.get("material")
        if index is not None:
            row = defaults.setdefault(index, dict(index=index, name=materials[index].get("name"),
                                                  primitives=0, uv0=True))
            row["primitives"] += 1
            row["uv0"] &= "TEXCOORD_0" in _am._dict(prim, "attributes")
        for mapping in _mappings(prim):
            other = mapping["material"]
            for variant in mapping["variants"]:
                choices[variant]["mappings"].append(dict(mesh=mesh, original=index, material=other,
                                                         name=materials[other].get("name")))
    return dict(defaults=list(defaults.values()), variants=choices)


def main(argv=None):
    p = argparse.ArgumentParser(
        prog="python -m halo.shade.map_variants", description="GLB へ材質の選択肢を足す、または選択肢を標準材質にする",
        usage="%(prog)s source.glb --list\n       %(prog)s source.glb folder out.glb --material 名 --variant 名\n       %(prog)s source.glb out.glb --select 名")
    p.add_argument("paths", nargs="+", metavar="path", help="追加: 入力 GLB、マップフォルダ、出力 GLB ／ 選択: 入力 GLB、出力 GLB")
    p.add_argument("--material", help="追加: 対象の材質名（完全一致・一意）")
    p.add_argument("--variant", help="追加: 新しい選択肢の名前")
    p.add_argument("--select", help="選択: 標準材質にする選択肢の名前")
    p.add_argument("--list", action="store_true", help="入力GLBの標準材質と選択肢だけを表示する")
    a = p.parse_intermixed_args(argv)
    if a.list:
        if len(a.paths) != 1 or any(x is not None for x in (a.material, a.variant, a.select)):
            p.error("--list には入力GLBだけを指定してください")
    elif a.select is not None:
        if len(a.paths) != 2 or a.material is not None or a.variant is not None:
            p.error("--select には入力 GLB と出力 GLB だけを指定してください")
    elif len(a.paths) != 3 or a.material is None or a.variant is None:
        p.error("追加には入力 GLB、マップフォルダ、出力 GLB と --material、--variant が必要です")
    try:
        if a.list:
            result = inventory(a.paths[0])
        elif a.select is not None:
            result = select(*a.paths, variant=a.select)
        else:
            result = add(*a.paths, material=a.material, variant=a.variant)
    except (ValueError, OSError) as e:
        # OSError の既定表示は絶対パスを含むため理由だけを出す
        print(f"失敗: {getattr(e, 'strerror', None) or e}", file=sys.stderr)
        return 1
    print(json.dumps(result, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
