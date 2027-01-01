# Copyright (c) 2026 Lida
"""自己完結 GLB の材質 1 つから、再編集できる PNG マップ 5 枚を新規フォルダへ取り出す。

    python -m halo.shade.map_extract source.glb dest --material 標準材質名 [--variant 選択肢名]

apply_maps / map_variants が書く形（埋込 RGB8 PNG、UV0、標準係数、ORM 共用）だけに対応する。
albedo はそのまま、normal は R と G を反転して戻し、ORM は ao / roughness / metallic に分ける。
出力はそのまま apply_maps の folder に使える。extract.json は最後に書くので完了の印になる。
取り出しても、元のメッシュと画像の権利は変わらない。
"""
import argparse, copy, json, os, sys
from pathlib import Path

import numpy as np

from halo.shade import apply_maps as _am, map_variants as _mv

REPORT = "extract.json"
_RIGHTS = "取り出しても、元のメッシュと画像の権利・利用条件は変わりません"


# ---- 材質 ------------------------------------------------------------------

def _resolve(j, names, material, variant):
    """標準材質、対象 primitive 数、選択肢を反映した実効材質を添字で返す。"""
    hits = [i for i, m in enumerate(j.get("materials", [])) if m.get("name") == material]
    if len(hits) != 1:
        raise ValueError("指定名の材質が" + ("ありません" if not hits else "重複しています"))
    if variant is not None and variant not in names:
        raise ValueError("指定名の選択肢がありません")
    target = hits[0]
    index = None if variant is None else names.index(variant)
    meshes = j.get("meshes", [])
    placed = {_am._index(n["mesh"], len(meshes), "node.mesh") for n in j.get("nodes", []) if "mesh" in n}
    found, count, used = set(), 0, False
    for mi, prim in _mv._primitives(j):
        if prim.get("material") != target:
            continue
        count += 1
        used |= mi in placed
        found.add(next((m["material"] for m in _mv._mappings(prim) if index in m["variants"]), target))
    if not used:
        raise ValueError("対象材質は配置された形状の標準材質として使われていません")
    if len(found) != 1:
        raise ValueError("選択肢の材質が形状ごとに異なり、一意に決まりません")
    return target, count, found.pop()


def _check_effective(g, index):
    """apply_maps の検査（競合拡張・UV0・アニメ）を実効材質へ通し、注意事項を返す。

    実効材質は無名や同名のことがあるため、検査用の写しだけ名前を添字に替える。
    透過の注意は貼り付け時のものなので、写しでは出ないようにする。
    """
    probe = copy.copy(g)
    probe.j = {**g.j, "materials": [{**m, "name": i, "alphaMode": "OPAQUE"} for i, m in enumerate(g.j["materials"])]}
    return _am._find_target(probe, index)[1]


# ---- 画像 ------------------------------------------------------------------

def _no_extensions(owner, label):
    if _am._dict(owner, "extensions"):
        raise ValueError(f"{label}: 拡張（UV 変形や別形式の画像など）には対応しません")


def _is_one(v):
    return type(v) in (int, float) and v == 1


def _source(j, owner, key, factor=None):
    """textureInfo を確かめ、(画像の添字, 繰り返し表示か) を返す。"""
    info = _am._dict(owner, key)
    if not info:
        raise ValueError(f"対象材質に {key} がありません")
    _no_extensions(info, key)
    uv = info.get("texCoord", 0)
    if type(uv) is not int or uv != 0:
        raise ValueError(f"{key}: UV0 だけに対応します")
    if factor and not _is_one(info.get(factor, 1)):
        raise ValueError(f"{key}: {factor} は 1 だけに対応します")
    texs, samplers = j.get("textures", []), j.get("samplers", [])
    tex = texs[_am._index(info.get("index"), len(texs), f"{key}.index")]
    _no_extensions(tex, key)
    sampler = samplers[_am._index(tex["sampler"], len(samplers), "texture.sampler")] if "sampler" in tex else {}
    repeat = all(sampler.get(k, 10497) == 10497 for k in ("wrapS", "wrapT"))
    return _am._index(tex.get("source"), len(j.get("images", [])), "texture.source"), repeat


def _pixels(g, index, label):
    if g.j["images"][index].get("mimeType") != "image/png":
        raise ValueError(f"{label}: 埋込 PNG（image/png）だけに対応します")
    data = g.image(index)
    if len(data) > _am.MAX_PNG_BYTES:
        raise ValueError(f"{label}: 大きすぎます（上限 {_am.MAX_PNG_BYTES} バイト）")
    return _am._decode_png(data, 2, 3, "RGB", label)


def _read_maps(g, mat):
    """実効材質の画像を 5 枚の画素配列へ戻し、(配列, 注意事項) を返す。"""
    pbr = _am._dict(mat, "pbrMetallicRoughness")
    _no_extensions(pbr, "pbrMetallicRoughness")
    color = pbr.get("baseColorFactor", [1, 1, 1, 1])
    if (not isinstance(color, list) or len(color) != 4 or not all(map(_is_one, color[:3]))
            or type(color[3]) not in (int, float) or not 0 <= color[3] <= 1):
        raise ValueError("baseColorFactor の RGB は 1、alpha は 0〜1 だけに対応します")
    for key in ("metallicFactor", "roughnessFactor"):
        if not _is_one(pbr.get(key, 1)):
            raise ValueError(f"{key} は 1 だけに対応します")
    found = [_source(g.j, pbr, "baseColorTexture"), _source(g.j, mat, "normalTexture", "scale"),
             _source(g.j, pbr, "metallicRoughnessTexture"), _source(g.j, mat, "occlusionTexture", "strength")]
    (base, _), (norm, _), (orm, _), (occ, _) = found
    if occ != orm:
        raise ValueError("occlusionTexture と metallicRoughnessTexture が同じ画像の組だけに対応します")
    albedo, normal, packed = (_pixels(g, i, label) for i, label in ((base, "色画像"), (norm, "法線画像"), (orm, "ORM 画像")))
    if not albedo.shape == normal.shape == packed.shape:
        raise ValueError("色・法線・ORM の画像の大きさが違います")
    normal[..., :2] = 255 - normal[..., :2]
    maps = {"albedo": albedo, "normal": normal, "ao": packed[..., 0], "metallic": packed[..., 2], "roughness": packed[..., 1]}
    notes = []
    if color[3] != 1:
        notes.append("材質の透明度（baseColorFactor の alpha）は PNG に含まれません")
    if not all(repeat for _, repeat in found):
        notes.append("元の画像は繰り返し以外の端処理です。apply_maps で貼ると繰り返しになります")
    if "emissiveTexture" in mat or _am._dict(mat, "extensions"):
        notes.append("発光画像や材質の拡張は取り出しません")
    return maps, notes


# ---- 出力 ------------------------------------------------------------------

def _publish(dest, maps, report):
    """排他的に作ったフォルダへ書き、読戻しを確かめる。失敗時は自分が作った物だけを消す。"""
    text = (json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n").encode("utf-8")
    os.mkdir(dest)
    made = []
    try:
        for name, pixels in maps.items():
            path, (color, channels, mode, _) = dest / f"{name}.png", _am._MAPS[name]
            _am._write_new(path, _am._encode_png(np.ascontiguousarray(pixels)))
            made.append(path)
            back = _am._decode_png(_am._read(path, _am.MAX_PNG_BYTES, path.name), color, channels, mode, path.name)
            if not np.array_equal(back, pixels):
                raise ValueError(f"{path.name}: 出力の読戻しが一致しません")
        _am._write_new(dest / REPORT, text)
    except BaseException:
        # 後始末の失敗で元の原因を隠さない
        for remove, path in [(os.unlink, p) for p in made] + [(os.rmdir, dest)]:
            try:
                remove(path)
            except OSError:
                pass
        raise


def extract(source, dest, *, material, variant=None):
    """標準材質 material（variant 指定時はその選択肢の材質）のマップを新規フォルダ dest へ書く。

    対象の primitive に対応の無い選択肢では、glTF の規則どおり標準材質を使う。
    検査に落ちた場合は ValueError、dest が既にある場合は FileExistsError。
    どちらの場合も dest を残さず、入力と既存のファイルには触れない。
    """
    source, dest = Path(source), Path(dest)
    _mv._check_name(material, "材質名")
    if variant is not None:
        _mv._check_name(variant, "選択肢名")
    g, names = _mv._open(source, dest)
    target, count, index = _resolve(g.j, names, material, variant)
    notes = _check_effective(g, index)
    maps, more = _read_maps(g, g.j["materials"][index])
    notes += more
    if variant is not None and index == target:
        notes.append("この選択肢でも対象の形状は標準材質のままです")
    report = {"material": material, "material_index": target, "variant": variant,
              "effective_material": g.j["materials"][index].get("name"), "effective_material_index": index,
              "primitives": count, "size": maps["albedo"].shape[0],
              "files": [f"{name}.png" for name in maps], "rights": _RIGHTS, "notes": notes}
    _publish(dest, maps, report)
    return report


def main(argv=None):
    p = argparse.ArgumentParser(prog="python -m halo.shade.map_extract", description="GLB の材質から PNG マップ 5 枚を取り出す")
    p.add_argument("source", help="入力 GLB")
    p.add_argument("dest", help="新規に作るフォルダ")
    p.add_argument("--material", required=True, help="標準材質の名前（完全一致・一意）")
    p.add_argument("--variant", help="選択肢の名前（省略時は標準材質）")
    a = p.parse_args(argv)
    try:
        result = extract(a.source, a.dest, material=a.material, variant=a.variant)
    except (ValueError, OSError) as e:
        # OSError の既定表示は絶対パスを含むため理由だけを出す
        print(f"失敗: {getattr(e, 'strerror', None) or e}", file=sys.stderr)
        return 1
    print(json.dumps(result, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
