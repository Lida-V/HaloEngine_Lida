"""限定プロファイルの MaterialX 1.38 文書を、エンジン用のマップ一式へ取り込む。

対象は halo.shade.materialx.export_graph が出力する構成（画像4枚、normalmap、
standard_surface、surfacematerial）と、色・粗さ・金属度への定数乗算。ノードの順序と名前は問わず、参照で
対応付ける。解釈できない要素や属性は、無視せず拒否する。

使い方: python -m halo.shade.materialx_maps INPUT.mtlx NEW_DIR
"""
from __future__ import annotations

import argparse
import io
import json
import os
import re
import secrets
import shutil
import stat
import struct
import sys
from pathlib import Path

import numpy as np
from PIL import Image

from .materialx import MAX_XML_ELEMENTS, _parse_xml

MAX_XML = 64 * 1024
MAX_PNG = 64 * 1024 * 1024
MIN_SIZE, MAX_SIZE = 32, 4096
HEIGHT = 128

# standard_surface の入力名: (型, 画像の色空間)
_CHANNELS = {
    "base_color": ("color3", "srgb_texture"),
    "metalness": ("float", "lin_rec709"),
    "specular_roughness": ("float", "lin_rec709"),
    "normal": ("vector3", "lin_rec709"),
}
_NAME = re.compile(r"[\w:]+")
# 区切り、ドライブ、UDIM等の置換トークンを含まない単独のファイル名
_FILE = re.compile(r'[^\x00-\x1f\x7f/\\:<>\[\]{}|"?*]+\.png', re.IGNORECASE)
_NUMBER = re.compile(r"[+-]?(\d+(\.\d*)?|\.\d+)([eE][+-]?\d+)?", re.ASCII)

_LOST = [
    "height: 入力に高さがないため一定値128で代替",
    "ambient_occlusion: 入力にAOがないため出力せず、既定の白を使用",
    "procedural_graph: 元の手続きグラフ、パラメータ、シードは復元不可",
    "document_metadata: ノード名、マテリアル名、doc属性は破棄",
    "png_metadata: 入力PNGのICC、gAMA、文字情報などの補助情報は破棄",
]


class MaterialXImportError(ValueError):
    """対応範囲外、または不正な入力。"""


def _need(condition, message):
    if not condition:
        raise MaterialXImportError(message)


def _read(path, limit):
    """リンクではない通常ファイルを、上限付きで一度だけ読む。"""
    before = os.lstat(path)
    reparse = getattr(before, "st_file_attributes", 0) & 0x400
    _need(stat.S_ISREG(before.st_mode) and not reparse and before.st_nlink <= 1,
          "入力はリンクではない通常ファイルに限ります")
    flags = os.O_RDONLY
    for name in ("O_BINARY", "O_NOFOLLOW", "O_NONBLOCK", "O_CLOEXEC"):
        flags |= getattr(os, name, 0)
    with os.fdopen(os.open(path, flags), "rb") as stream:
        after = os.fstat(stream.fileno())
        _need(stat.S_ISREG(after.st_mode) and os.path.samestat(before, after),
              "読み込み中に入力ファイルが差し替えられました")
        data = stream.read(limit + 1)
    _need(len(data) <= limit, "入力ファイルが大きすぎます")
    return data


def _attrs(element, required, optional=()):
    keys = set(element.attrib)
    _need(set(required) <= keys <= set(required) | set(optional),
          f"{element.tag}: 属性の過不足があります")


def _blank(element):
    _need(not (element.text or "").strip() and not (element.tail or "").strip(),
          "要素の外に余分な文字列があります")


def _inputs(node, spec):
    """spec = {入力名: (型, 必須属性名)} と完全一致する入力だけを受理する。"""
    result = {}
    for item in node:
        _need(item.tag == "input" and len(item) == 0,
              f"{node.tag}: 未対応の子要素があります")
        _blank(item)
        name = item.get("name")
        _need(name in spec and name not in result,
              f"{node.tag}: 未対応または重複した入力があります")
        kind, extra = spec[name]
        _attrs(item, ("name", "type", *extra))
        _need(item.get("type") == kind, f"{node.tag}.{name}: 型が違います")
        result[name] = item
    _need(result.keys() == spec.keys(), f"{node.tag}: 入力が不足しています")
    return result


def _one(item):
    text = item.get("value")
    _need(_NUMBER.fullmatch(text) and float(text) == 1.0,
          f"{item.get('name')}: 1以外の値には対応していません")


def _factor(node, kind):
    """同型どうし、または color3 × float。in1 は画像、in2 は定数。"""
    scalar = node.find("input[@name='in2'][@type='float']") is not None
    factor_type = "float" if scalar else kind
    args = _inputs(node, {"in1": (kind, ("nodename",)), "in2": (factor_type, ("value",))})
    tokens = [x.strip() for x in args["in2"].get("value").split(",")]
    _need(len(tokens) == (3 if factor_type == "color3" else 1)
          and all(_NUMBER.fullmatch(x) for x in tokens), "multiply.in2 の成分が不正です")
    values = [float(x) for x in tokens]
    _need(all(0 <= x <= 16 for x in values), "乗数は0〜16です")
    return args["in1"], values


def _multiply(image, factors):
    # 8ビットの全入力を先に変換する。大きな画像の浮動小数点コピーを避ける。
    x = np.arange(256, dtype=np.float64) / 255
    if image.ndim == 2:
        return np.rint(np.minimum(x * factors[0], 1) * 255).astype(np.uint8)[image]
    linear = np.where(x <= .04045, x / 12.92, ((x + .055) / 1.055)**2.4)
    scaled = np.minimum(linear[:, None] * np.broadcast_to(factors, (3,)), 1)
    srgb = np.where(scaled <= .0031308, 12.92 * scaled, 1.055 * scaled**(1/2.4) - .055)
    return np.rint(srgb * 255).astype(np.uint8)[image, np.arange(3)]


def _resolve(root):
    """文書全体を検証し、チャンネルごとの画像の参照と乗数を返す。"""
    _need(root.tag == "materialx", "ルート要素が materialx ではありません")
    _attrs(root, ("version", "colorspace"))
    _need(root.get("version") == "1.38" and root.get("colorspace") == "lin_rec709",
          "MaterialX 1.38 / lin_rec709 だけに対応します")
    _blank(root)
    nodes, groups = {}, {}
    for node in root:
        _need(node.tag in ("image", "normalmap", "standard_surface", "surfacematerial", "multiply"),
              "未対応のノードがあります")
        _attrs(node, ("name", "type"), ("doc",) if node.tag == "surfacematerial" else ())
        _blank(node)
        name = node.get("name")
        _need(_NAME.fullmatch(name) and name not in nodes, "ノード名が不正または重複です")
        nodes[name] = node
        groups.setdefault(node.tag, []).append(node)
    products = groups.pop("multiply", [])
    _need({tag: len(items) for tag, items in groups.items()} == {
        "image": 4, "normalmap": 1, "standard_surface": 1, "surfacematerial": 1},
        "ノード構成が対応範囲と異なります")

    def link(item, tag, kind):
        target = nodes.get(item.get("nodename"))
        _need(target is not None and target.tag == tag and target.get("type") == kind,
              f"{item.get('name')}: 参照先がないか、種類または型が違います")
        return target

    ref, value = ("nodename",), ("value",)
    material, = groups["surfacematerial"]
    _need(material.get("type") == "material", "surfacematerial の型が違います")
    item = _inputs(material, {"surfaceshader": ("surfaceshader", ref)})["surfaceshader"]
    shader = link(item, "standard_surface", "surfaceshader")
    links = _inputs(shader, {"base": ("float", value), **{
        name: (kind, ref) for name, (kind, _) in _CHANNELS.items()}})
    _one(links["base"])
    normal = _inputs(link(links["normal"], "normalmap", "vector3"), {
        "in": ("vector3", ref), "space": ("string", value), "scale": ("float", value)})
    _need(normal["space"].get("value") == "tangent", "接線空間の法線だけに対応します")
    _one(normal["scale"])
    links["normal"] = normal["in"]

    files, images, factors = {}, set(), {}
    for channel, (kind, colorspace) in _CHANNELS.items():
        source = links[channel]
        target = nodes.get(source.get("nodename"))
        if channel != "normal" and target is not None and target.tag == "multiply":
            source, factors[channel] = _factor(link(source, "multiply", kind), kind)
        node = link(source, "image", kind)
        images.add(node.get("name"))
        values = _inputs(node, {
            "file": ("filename", ("value", "colorspace")),
            "uaddressmode": ("string", value), "vaddressmode": ("string", value)})
        _need(values["file"].get("colorspace") == colorspace, f"{channel}: 色空間が違います")
        _need(all(values[axis].get("value") == "periodic"
                  for axis in ("uaddressmode", "vaddressmode")),
              f"{channel}: periodic 以外の繰り返しには対応していません")
        filename = values["file"].get("value")
        _need(_FILE.fullmatch(filename) and filename == filename.strip(),
              f"{channel}: 同じフォルダーにあるPNGのファイル名だけを指定できます")
        files[channel] = filename
    _need(len(images) == 4 and len({name.casefold() for name in files.values()}) == 4,
          "画像の割り当てが重複しています")
    _need(len(factors) == len(products), "未使用の乗算があります")
    return files, factors


def _decode(data, mode, channel):
    """展開前に寸法と形式を確認し、8bitのRGBまたはLとして読む。"""
    bad = f"{channel}: PNGが壊れています"
    _need(len(data) >= 33 and data[:8] == b"\x89PNG\r\n\x1a\n" and data[8:16] == b"\0\0\0\rIHDR",
          bad)
    width, height, depth, color = struct.unpack(">IIBB", data[16:26])
    _need(width == height and MIN_SIZE <= width <= MAX_SIZE,
          f"{channel}: 一辺{MIN_SIZE}〜{MAX_SIZE}の正方形に限ります")
    _need(depth == 8 and color == {"RGB": 2, "L": 0}[mode],
          f"{channel}: 8bitの{mode}形式ではありません")
    offset, kind = 8, b""
    while kind != b"IEND":
        _need(offset + 12 <= len(data), bad)
        length, kind = struct.unpack(">I4s", data[offset:offset + 8])
        _need(kind not in (b"tRNS", b"acTL"), f"{channel}: 透過とアニメーションは未対応です")
        offset += length + 12
    _need(offset == len(data), bad)
    try:
        with Image.open(io.BytesIO(data), formats=("PNG",)) as image:
            image.load()
            _need(image.mode == mode, f"{channel}: 画像形式が違います")
            return np.array(image, dtype=np.uint8)
    except MaterialXImportError:
        raise
    except (OSError, SyntaxError, ValueError, Image.DecompressionBombError) as error:
        raise MaterialXImportError(bad) from error


def import_maps(path, dest):
    """MaterialX文書を新規フォルダー dest へ変換し、その Path を返す。

    dest の親は既存であること。dest が既にあれば FileExistsError。失敗時に
    dest は作られない。
    """
    path, dest = Path(path), Path(dest)
    if os.path.lexists(dest):
        raise FileExistsError("出力先が既に存在します")
    _need(dest.parent.is_dir(), "出力先の親フォルダーがありません")
    data = _read(path, MAX_XML)
    try:
        # 3系統でそれぞれ乗算1個と入力2個。ほかの文書の上限は変えない。
        root = _parse_xml(data, max_elements=MAX_XML_ELEMENTS + 3 * 3)
    except Exception as error:  # 解析器側の例外型に依存せず、入力不正として統一する
        raise MaterialXImportError("MaterialX文書を解析できません") from error
    files, factors = _resolve(root)
    pixels = {
        channel: _decode(_read(path.parent / name, MAX_PNG),
                         "L" if _CHANNELS[channel][0] == "float" else "RGB", channel)
        for channel, name in files.items()}
    sizes = {array.shape[0] for array in pixels.values()}
    _need(len(sizes) == 1, "4枚の画像の寸法が一致していません")
    size, = sizes
    for channel, values in factors.items():
        pixels[channel] = _multiply(pixels[channel], values)

    normal = pixels["normal"]
    normal[..., :2] = 255 - normal[..., :2]  # OpenGL -> エンジン規約（R,Gを反転）
    maps = {
        "albedo": pixels["base_color"],
        "normal": normal,
        "metallic": pixels["metalness"],
        "roughness": pixels["specular_roughness"],
        "height": np.full((size, size), HEIGHT, np.uint8),
    }
    info = {
        "format": "halo.materialx_maps",
        "version": 1,
        "source": "MaterialX 1.38 standard_surface",
        "size": size,
        "maps": {name: {
            "file": f"{name}.png",
            "mode": "RGB" if array.ndim == 3 else "L",
            "colorspace": "srgb" if name == "albedo" else "linear",
        } for name, array in maps.items()},
        "normal_conversion": "OpenGL -> engine (R,G = 255 - R,G)",
        "defaults": {"height": HEIGHT, "ambient_occlusion": 255},
        "lost_features": _LOST,
    }

    if factors:
        info["baked_multiply"] = factors
    stage = dest.parent / f".materialx-maps-{secrets.token_hex(8)}"
    stage.mkdir()
    try:
        for name, array in maps.items():
            Image.fromarray(array).save(stage / f"{name}.png")
        with open(stage / "maps.json", "x", encoding="utf-8", newline="\n") as stream:
            json.dump(info, stream, ensure_ascii=False, indent=2)
            stream.write("\n")
        if os.path.lexists(dest):
            raise FileExistsError("出力先が既に存在します")
        # 直前に作成された場合も、中身のあるフォルダーやファイルは置換されない
        os.rename(stage, dest)
    except BaseException:
        shutil.rmtree(stage, ignore_errors=True)
        raise
    return dest


def main(argv=None):
    parser = argparse.ArgumentParser(
        prog="python -m halo.shade.materialx_maps",
        description="MaterialX文書をエンジン用マップへ変換します")
    parser.add_argument("input", metavar="INPUT.mtlx")
    parser.add_argument("dest", metavar="NEW_DIR")
    args = parser.parse_args(argv)
    try:
        import_maps(args.input, args.dest)
    except MaterialXImportError as error:
        print(f"エラー: {error}", file=sys.stderr)
        return 1
    except OSError as error:  # 個人名を含み得る絶対パスは表示しない
        print(f"エラー: 入出力に失敗しました（{error.strerror or error}）", file=sys.stderr)
        return 1
    print("取り込みが完了しました")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
