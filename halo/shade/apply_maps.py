# Copyright (c) 2026 Lida
"""自己完結 GLB の指定材質 1 つへ、固定名の PNG マップ一式を埋め込む。

    python -m halo.shade.apply_maps source.glb folder out.glb --material 材質名

folder には albedo.png / normal.png（8bit RGB）、roughness.png / metallic.png（8bit L）、
任意で ao.png（8bit L、無ければ全面 255）を置く。全て同一の正方形（32〜4096）に限る。
normal は R と G を 255 から反転して glTF へ渡す。ORM は R=AO、G=粗さ、B=金属の 1 画像。
既存の配列は末尾への追加だけ、既存 BIN は先頭にそのまま残すので、添字と位置は変わらない。
"""
import argparse, copy, io, json, os, secrets, stat, struct, sys, zlib
from pathlib import Path

import numpy as np
from PIL import Image

from halo.core.glb import Glb

MIN_SIZE, MAX_SIZE = 32, 4096
MAX_GLB_BYTES = 1 << 30
MAX_JSON_BYTES = 64 << 20
MAX_PNG_BYTES = 64 << 20
_JSON, _BIN = 0x4E4F534A, 0x004E4942
_PNG_SIG = b"\x89PNG\r\n\x1a\n"
# 名前: (PNG の色種別, チャンネル数, Pillow のモード, 必須か)
_MAPS = {
    "albedo": (2, 3, "RGB", True),
    "normal": (2, 3, "RGB", True),
    "roughness": (0, 1, "L", True),
    "metallic": (0, 1, "L", True),
    "ao": (0, 1, "L", False),
}
# 残すと貼ったマップが表示に使われなくなる拡張
_CONFLICTS = ("KHR_materials_unlit", "KHR_materials_pbrSpecularGlossiness", "VRMC_materials_mtoon")
_ADAM7 = ((0, 0, 8, 8), (4, 0, 8, 8), (0, 4, 4, 8), (2, 0, 4, 4), (0, 2, 2, 4), (1, 0, 2, 2), (0, 1, 1, 2))


# ---- 入力ファイル ----------------------------------------------------------

def _lstat(path, label):
    try:
        st = os.lstat(path)
    except FileNotFoundError:
        raise ValueError(f"{label}: 見つかりません") from None
    # Windows のシンボリックリンクとジャンクションも拒否する
    if stat.S_ISLNK(st.st_mode) or getattr(st, "st_reparse_tag", 0) in (0xA000000C, 0xA0000003):
        raise ValueError(f"{label}: リンクは使えません")
    return st


def _read(path, limit, label):
    st = _lstat(path, label)
    if not stat.S_ISREG(st.st_mode):
        raise ValueError(f"{label}: 通常ファイルではありません")
    fd = os.open(path, os.O_RDONLY | getattr(os, "O_BINARY", 0) | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0))
    with os.fdopen(fd, "rb") as f:
        if not os.path.samestat(st, os.fstat(f.fileno())):
            raise ValueError(f"{label}: 読み込み中に差し替えられました")
        data = f.read(limit + 1)
    if len(data) > limit:
        raise ValueError(f"{label}: 大きすぎます（上限 {limit} バイト）")
    return data


# ---- PNG -------------------------------------------------------------------

def _raw_size(w, h, channels, interlace):
    if not interlace:
        return h * (1 + w * channels)
    total = 0
    for x, y, dx, dy in _ADAM7:
        pw, ph = (w - x + dx - 1) // dx, (h - y + dy - 1) // dy
        if pw > 0 and ph > 0:
            total += ph * (1 + pw * channels)
    return total


def _decode_png(data, color, channels, mode, label):
    """構造・CRC・展開長まで確かめ、画素を uint8 配列で返す。補助チャンクは使わない。"""
    if not data.startswith(_PNG_SIG):
        raise ValueError(f"{label}: PNG ではありません")
    o, ihdr, idat, ended = 8, None, [], False
    while o < len(data):
        if ended or o + 12 > len(data):
            raise ValueError(f"{label}: PNG の構造が不正です")
        n, kind = struct.unpack_from(">I4s", data, o)
        if o + 12 + n > len(data):
            raise ValueError(f"{label}: PNG が途中で切れています")
        body = data[o + 8:o + 8 + n]
        if zlib.crc32(body, zlib.crc32(kind)) != struct.unpack_from(">I", data, o + 8 + n)[0]:
            raise ValueError(f"{label}: PNG の CRC が一致しません")
        o += 12 + n
        if (ihdr is None) != (kind == b"IHDR"):
            raise ValueError(f"{label}: PNG の IHDR が不正です")
        if kind == b"IHDR":
            if n != 13:
                raise ValueError(f"{label}: PNG の IHDR が不正です")
            ihdr = struct.unpack(">IIBBBBB", body)
            w, h, depth, ctype, comp, filt, lace = ihdr
            if depth != 8 or ctype != color:
                raise ValueError(f"{label}: 8bit の {mode} PNG が必要です")
            if w != h or not MIN_SIZE <= w <= MAX_SIZE:
                raise ValueError(f"{label}: {MIN_SIZE}〜{MAX_SIZE} の正方形が必要です（実際: {w}x{h}）")
            if comp or filt or lace > 1:
                raise ValueError(f"{label}: PNG の IHDR が不正です")
        elif kind == b"IDAT":
            idat.append(body)
        elif kind == b"IEND":
            ended = True
        elif kind in (b"tRNS", b"acTL"):
            raise ValueError(f"{label}: 透過やアニメーションを持つ PNG は使えません")
        elif kind != b"PLTE" and not kind[0] & 0x20:
            raise ValueError(f"{label}: 未対応の PNG チャンクがあります")
    if not ended or not idat:
        raise ValueError(f"{label}: PNG が途中で切れています")
    packed, want = b"".join(idat), _raw_size(w, h, channels, lace)
    try:
        z = zlib.decompressobj()
        size = len(z.decompress(packed, want + 1))
        # 上限付き展開では終端の確定が次の呼び出しになることがある
        if size == want and not z.eof:
            size += len(z.decompress(z.unconsumed_tail, 1))
    except zlib.error as e:
        raise ValueError(f"{label}: PNG の圧縮データが壊れています") from e
    if size != want or not z.eof:
        raise ValueError(f"{label}: PNG の画素データ長が不正です")

    def chunk(kind, body):
        return struct.pack(">I", len(body)) + kind + body + struct.pack(">I", zlib.crc32(body, zlib.crc32(kind)))
    clean = _PNG_SIG + chunk(b"IHDR", struct.pack(">IIBBBBB", *ihdr)) + chunk(b"IDAT", packed) + chunk(b"IEND", b"")
    try:
        with Image.open(io.BytesIO(clean), formats=["PNG"]) as im:
            im.load()
            if im.mode != mode or im.size != (w, h):
                raise ValueError("形式の不一致")
            return np.array(im, dtype=np.uint8)
    except (OSError, SyntaxError, ValueError) as e:
        raise ValueError(f"{label}: PNG を展開できません") from e


def _encode_png(pixels):
    f = io.BytesIO()
    Image.fromarray(pixels).save(f, "PNG")
    return f.getvalue()


def _load_maps(folder):
    if not stat.S_ISDIR(_lstat(folder, "マップフォルダ").st_mode):
        raise ValueError("マップフォルダ: フォルダではありません")
    maps, size = {}, None
    for name, (color, channels, mode, required) in _MAPS.items():
        label, path = f"{name}.png", folder / f"{name}.png"
        if not required and not os.path.lexists(path):
            continue
        a = _decode_png(_read(path, MAX_PNG_BYTES, label), color, channels, mode, label)
        if size is None:
            size = a.shape[0]
        elif a.shape[0] != size:
            raise ValueError(f"{label}: 他のマップと大きさが違います（{a.shape[0]} と {size}）")
        maps[name] = a
    normal = maps["normal"].copy()
    normal[..., :2] = 255 - normal[..., :2]
    ao = maps.get("ao")
    if ao is None:
        ao = np.full((size, size), 255, np.uint8)
    orm = np.dstack([ao, maps["roughness"], maps["metallic"]])
    return size, "ao" in maps, [("albedo", _encode_png(maps["albedo"])), ("normal", _encode_png(normal)), ("orm", _encode_png(orm))]


# ---- GLB -------------------------------------------------------------------

def _unique_object(pairs):
    d = dict(pairs)
    if len(d) != len(pairs):
        raise ValueError("JSON に重複したキーがあります")
    return d


def _bad_constant(v):
    raise ValueError(f"JSON に使えない数値があります: {v}")


def _load_glb(path):
    """JSON と BIN が 1 つずつの厳密な GLB 2.0 だけを読む。"""
    d = _read(path, MAX_GLB_BYTES, "入力 GLB")
    if len(d) < 20:
        raise ValueError("入力 GLB: 短すぎます")
    magic, version, total = struct.unpack_from("<4sII", d)
    if magic != b"glTF" or version != 2 or total != len(d):
        raise ValueError("入力 GLB: GLB 2.0 のヘッダまたは宣言長が不正です")
    o, chunks = 12, []
    while o < total:
        if o + 8 > total:
            raise ValueError("入力 GLB: チャンクが途中で切れています")
        n, kind = struct.unpack_from("<II", d, o)
        if n % 4 or o + 8 + n > total:
            raise ValueError("入力 GLB: チャンク長が不正です")
        chunks.append((kind, o + 8, n))
        o += 8 + n
    if [c[0] for c in chunks] != [_JSON, _BIN]:
        raise ValueError("入力 GLB: JSON と BIN が 1 つずつの構成だけに対応します")
    if chunks[0][2] > MAX_JSON_BYTES:
        raise ValueError("入力 GLB: JSON が大きすぎます")
    (_, jo, jn), (_, bo, bn) = chunks
    try:
        j = json.loads(d[jo:jo + jn].decode("utf-8"), object_pairs_hook=_unique_object, parse_constant=_bad_constant)
        # Glb は配列の中身の型を見ずに集合化するため、先に確かめる
        required = j.get("extensionsRequired", []) if isinstance(j, dict) else []
        if not isinstance(required, list) or not all(isinstance(x, str) for x in required):
            raise ValueError("extensionsRequired は文字列の配列が必要です")
        g = Glb(path)
    except RecursionError:
        raise ValueError("入力 GLB: JSON の入れ子が深すぎます") from None
    except ValueError as e:
        raise ValueError("入力 GLB: " + str(e).replace(str(path), path.name)) from e
    if g.j != j or g.bin != d[bo:bo + bn]:
        raise ValueError("入力 GLB: 読み込み中に内容が変わりました")
    return g


def _list(owner, key, label=None):
    v = owner.get(key, [])
    if not isinstance(v, list) or not all(isinstance(x, dict) for x in v):
        raise ValueError(f"入力 GLB: {label or key} はオブジェクトの配列が必要です")
    return v


def _dict(owner, key):
    v = owner.get(key, {})
    if not isinstance(v, dict):
        raise ValueError(f"入力 GLB: {key} はオブジェクトが必要です")
    return v


def _index(v, count, label):
    if type(v) is not int or not 0 <= v < count:
        raise ValueError(f"入力 GLB: {label} の参照が不正です")
    return v


def _check_container(g):
    j = g.j
    if _dict(j, "asset").get("version") != "2.0":
        raise ValueError("入力 GLB: asset.version は 2.0 が必要です")
    buffers = _list(j, "buffers")
    if len(buffers) != 1:
        raise ValueError("入力 GLB: buffer はちょうど 1 つ必要です")
    # extras は利用者の自由欄なので参照とみなさない
    stack = [j]
    while stack:
        v = stack.pop()
        if isinstance(v, dict):
            if "uri" in v:
                raise ValueError("入力 GLB: uri 参照（data URI を含む）は使えません")
            stack.extend(x for k, x in v.items() if k != "extras")
        elif isinstance(v, list):
            stack.extend(v)
    length = buffers[0].get("byteLength")
    if type(length) is not int or not 0 < length <= len(g.bin) or len(g.bin) - length > 3:
        raise ValueError("入力 GLB: buffer の byteLength が BIN と合いません")
    for i in range(len(_list(j, "bufferViews"))):
        g.view(i)
    for i in range(len(_list(j, "images"))):
        g.image(i)
    for key in ("textures", "samplers", "accessors", "materials", "meshes", "nodes"):
        _list(j, key)


def _check_uv0(g, prim):
    attrs, accs = _dict(prim, "attributes"), g.j.get("accessors", [])
    if "TEXCOORD_0" not in attrs or "POSITION" not in attrs:
        raise ValueError("対象材質を使う形状に UV0（TEXCOORD_0）または POSITION がありません")
    uv = _index(attrs["TEXCOORD_0"], len(accs), "TEXCOORD_0")
    pos = _index(attrs["POSITION"], len(accs), "POSITION")
    a = accs[uv]
    ct = a.get("componentType")
    if a.get("type") != "VEC2" or not (ct == 5126 or ct in (5121, 5123) and a.get("normalized") is True):
        raise ValueError("対象材質を使う形状の UV0 の型が不正です")
    if "bufferView" not in a and "sparse" not in a:
        raise ValueError("対象材質を使う形状の UV0 に実データがありません")
    if not a.get("count") or a["count"] != accs[pos].get("count"):
        raise ValueError("対象材質を使う形状の UV0 と頂点の数が合いません")
    if not np.isfinite(g.acc(uv)).all():
        raise ValueError("対象材質を使う形状の UV0 に有限でない値があります")


def _find_target(g, name):
    """材質の添字と注意事項を返す。使えない対象はここで止める。"""
    j = g.j
    mats = j.get("materials", [])
    hits = [i for i, m in enumerate(mats) if m.get("name") == name]
    if len(hits) != 1:
        raise ValueError("指定名の材質が" + ("ありません" if not hits else "重複しています"))
    target, mat = hits[0], mats[hits[0]]
    bad = [x for x in _CONFLICTS if x in _dict(mat, "extensions")]
    if bad:
        raise ValueError(f"対象材質の拡張 {', '.join(bad)} はマップと両立しません")
    meshes = j.get("meshes", [])
    placed = {_index(n["mesh"], len(meshes), "node.mesh") for n in j.get("nodes", []) if "mesh" in n}
    used, colored, checked = False, False, set()
    for mi, mesh in enumerate(meshes):
        for prim in _list(mesh, "primitives"):
            refs = [prim["material"]] if "material" in prim else []
            variants = _dict(_dict(prim, "extensions"), "KHR_materials_variants")
            refs += [m.get("material") for m in _list(variants, "mappings")]
            refs = [_index(r, len(mats), "primitive.material") for r in refs]
            if target not in refs:
                continue
            attrs = _dict(prim, "attributes")
            key = (repr(attrs.get("TEXCOORD_0")), repr(attrs.get("POSITION")))
            if key not in checked:
                _check_uv0(g, prim)
                checked.add(key)
            used |= mi in placed
            colored |= "COLOR_0" in attrs
    if not used:
        raise ValueError("対象材質は配置された形状で使われていません")
    prefix = f"/materials/{target}/"
    for anim in _list(j, "animations"):
        for ch in _list(anim, "channels"):
            p = _dict(_dict(_dict(ch, "target"), "extensions"), "KHR_animation_pointer").get("pointer")
            if isinstance(p, str) and p.startswith(prefix) and p[len(prefix):].startswith(("pbrMetallicRoughness", "normalTexture", "occlusionTexture")):
                raise ValueError("対象材質の差し替える項目がアニメーションで動かされています")
    notes = []
    if mat.get("alphaMode", "OPAQUE") != "OPAQUE" and "baseColorTexture" in _dict(mat, "pbrMetallicRoughness"):
        notes.append("元の色画像が持つ画素単位の透過は引き継がれません（albedo は RGB。係数の alpha は維持）")
    if colored:
        notes.append("対象形状に頂点色があり、表示時に albedo へ乗算されます")
    return target, notes


def _append_maps(j, blob, images):
    """1組の画像を追加して、用途別のテクスチャ番号を返す。"""
    views, imgs, texs, samplers = (j.setdefault(k, []) for k in ("bufferViews", "images", "textures", "samplers"))
    samplers.append({"magFilter": 9729, "minFilter": 9987, "wrapS": 10497, "wrapT": 10497})
    ids = {}
    for name, data in images:
        views.append({"buffer": 0, "byteOffset": len(blob), "byteLength": len(data)})
        blob += data + b"\0" * (-len(data) % 4)
        imgs.append({"name": name, "mimeType": "image/png", "bufferView": len(views) - 1})
        texs.append({"sampler": len(samplers) - 1, "source": len(imgs) - 1})
        ids[name] = len(texs) - 1
    j["buffers"][0]["byteLength"] = len(blob)
    return ids


def _apply_textures(mat, ids):
    """元の透明度を保ち、貼り付ける画像と係数をそろえる。"""
    pbr = mat.setdefault("pbrMetallicRoughness", {})
    color = pbr.get("baseColorFactor", [1, 1, 1, 1])
    if not isinstance(color, list) or len(color) != 4 or type(color[3]) not in (int, float) or not 0 <= color[3] <= 1:
        raise ValueError("対象材質の baseColorFactor が不正です")
    pbr.update(baseColorFactor=[1, 1, 1, color[3]], baseColorTexture={"index": ids["albedo"]},
               metallicFactor=1, roughnessFactor=1, metallicRoughnessTexture={"index": ids["orm"]})
    mat["normalTexture"] = {"index": ids["normal"]}
    mat["occlusionTexture"] = {"index": ids["orm"]}


def _embed(g, target, images):
    """追加後の JSON と BIN を返す。既存要素は対象材質と buffer 長だけを変える。"""
    j, blob = copy.deepcopy(g.j), bytearray(g.bin)
    ids = _append_maps(j, blob, images)
    _apply_textures(j["materials"][target], ids)
    return j, bytes(blob)


# ---- 出力 ------------------------------------------------------------------

def _write_new(path, data):
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_BINARY", 0), 0o666)
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(data)
            f.flush()
            os.fsync(f.fileno())
    except BaseException:
        os.unlink(path)
        raise


def _publish(output, j, blob):
    """同じフォルダの一時ファイルで読戻し確認し、既存を上書きせずに公開する。"""
    text = json.dumps(j, ensure_ascii=False, separators=(",", ":"), allow_nan=False).encode("utf-8")
    text += b" " * (-len(text) % 4)
    total = 28 + len(text) + len(blob)
    if total > 0xFFFFFFFF:
        raise ValueError("出力が GLB の上限を超えます")
    data = b"".join((struct.pack("<4sIIII", b"glTF", 2, total, len(text), _JSON), text, struct.pack("<II", len(blob), _BIN), blob))
    tmp = output.with_name(f".apply_maps-{secrets.token_hex(8)}.tmp")
    _write_new(tmp, data)
    try:
        back = Glb(tmp)
        if back.j != j or back.bin != blob:
            raise ValueError("出力の読戻しが一致しません")
        try:
            os.link(tmp, output)
        except FileExistsError:
            raise
        except (OSError, NotImplementedError, AttributeError):
            # ハードリンクの無いファイルシステム。排他作成なので既存は上書きしない
            _write_new(output, data)
    finally:
        os.unlink(tmp)


def apply(source, folder, output, *, material):
    """source の材質 material へ folder のマップを適用し、新規ファイル output に書く。

    検査に落ちた場合は ValueError、output が既にある場合は FileExistsError。
    どちらの場合も output には何も残さず、既存ファイルにも触れない。
    """
    source, folder, output = Path(source), Path(folder), Path(output)
    if not isinstance(material, str) or not material:
        raise ValueError("材質名が必要です")
    if os.path.lexists(output):
        raise FileExistsError("出力先が既にあります")
    if not output.parent.is_dir():
        raise ValueError("出力先のフォルダがありません")
    g = _load_glb(source)
    _check_container(g)
    target, notes = _find_target(g, material)
    size, has_ao, images = _load_maps(folder)
    j, blob = _embed(g, target, images)
    _publish(output, j, blob)
    return {"material": material, "material_index": target, "size": size, "ao": has_ao, "notes": notes}


def main(argv=None):
    p = argparse.ArgumentParser(prog="python -m halo.shade.apply_maps", description="GLB の指定材質へ PNG マップ一式を埋め込む")
    p.add_argument("source", help="入力 GLB")
    p.add_argument("folder", help="albedo/normal/roughness/metallic(/ao).png のフォルダ")
    p.add_argument("output", help="新規に作る GLB")
    p.add_argument("--material", required=True, help="対象の材質名（完全一致・一意）")
    a = p.parse_args(argv)
    try:
        result = apply(a.source, a.folder, a.output, material=a.material)
    except (ValueError, OSError) as e:
        # OSError の既定表示は絶対パスを含むため理由だけを出す
        print(f"失敗: {getattr(e, 'strerror', None) or e}", file=sys.stderr)
        return 1
    print(json.dumps(result, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
