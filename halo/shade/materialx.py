# Copyright (c) 2026 Lida
"""Halo材質グラフとMaterialXの限定変換。

方向ごとの範囲（両方向とも可逆ではない）:
  Halo → MaterialX 1.38: bake_maps の結果をPNGへ焼き、テクスチャ接続で書き出す。
      対象は base_color / metalness / specular_roughness / normal。
      surface の他の指定は書き出さず、戻り値 omitted・材質の doc・CLIのstderrへ示す。
  MaterialX 1.38 / 1.39 / 2.0 → Halo: 定数だけの standard_surface 1個を読む。
      対応外の要素・属性・入力・接続は ValueError。書き出したファイルも
      テクスチャ接続を含むため読み戻せない。XMLコメントだけは無視する。

法線の向き: 出力PNGは接空間のOpenGL形式（R=+U/画像右、G=+V/画像上、B=表）。
  Haloの各規約は同じ高さに対し、engine=(+,-)、opengl=(-,+)、directx=(-,-) の
  XY符号を持つので、engineはRとG、directxはGだけを反転する。
画像の向き: 画素の並びは変えない。Haloのv=0は画像上端、MaterialXのv=0は画像下端。
  Haloのメッシュを渡す側はUVを v' = 1 - v に変換する。

使い方:
  python -m halo.shade.materialx export PRESET OUT.mtlx --size 256 --seed 0
  python -m halo.shade.materialx import IN.mtlx OUT.json
"""
from __future__ import annotations

import argparse
import io
import json
import re
import sys
import xml.etree.ElementTree as ET
from pathlib import Path
from xml.parsers import expat

import numpy as np
from PIL import Image

from .graph import PRESETS, bake_maps, get_preset, validate

MAX_XML_BYTES = 64 * 1024
MAX_XML_ELEMENTS = 32
MAX_SIZE = 4096
VERSIONS = ("1.38", "1.39", "2.0")

_LINEAR = "lin_rec709"
_NAME = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
_NUMBER = re.compile(r"[+-]?(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)(?:[eE][+-]?[0-9]+)?")
_EXPORTED = {"id", "type", "name", "base_color", "roughness", "metallic", "normal", "normal_strength"}
_FLIP = {"engine": (0, 1), "opengl": (), "directx": (1,)}
# 入力名: (型, 省略時の値)。standard_surface 1.0.1 の既定値。
_INPUTS = {
    "base": ("float", (1.0,)),
    "base_color": ("color3", (0.8, 0.8, 0.8)),
    "specular_roughness": ("float", (0.2,)),
    "metalness": ("float", (0.0,)),
}


# ---------------------------------------------------------------------------
# 書き出し
# ---------------------------------------------------------------------------

def _check_int(value, label: str, low: int, high: int) -> None:
    if isinstance(value, bool) or not isinstance(value, int) or not low <= value <= high:
        raise ValueError(f"{label} は {low}〜{high} の整数が必要です（値={value!r}）")


def _normal_convention(nodes: dict, surface: dict) -> str:
    """bake_maps が返す法線の規約。平坦な法線は反転不要なので opengl とする。"""
    if "normal" in surface:
        source = nodes[surface["normal"]["ref"]]
        if source["type"] != "height_to_normal":
            raise ValueError("normal は height_to_normal へ直接接続してください（他の経路は法線規約を特定できません）")
        return source.get("convention", "engine")
    return "engine" if surface.get("normal_strength", 0.0) > 0.0 else "opengl"


def _unit_u8(values: np.ndarray, label: str) -> np.ndarray:
    if not np.isfinite(values).all():
        raise ValueError(f"{label} マップに有限でない値があります")
    return np.rint(np.clip(values, 0.0, 1.0) * 255.0).astype(np.uint8)


def _png(pixels: np.ndarray) -> bytes:
    buffer = io.BytesIO()
    Image.fromarray(pixels).save(buffer, format="PNG")  # 2次元は単一チャンネル（L）
    return buffer.getvalue()


def _document(material: str, textures: dict[str, str], omitted: list[str]) -> bytes:
    root = ET.Element("materialx", version="1.38", colorspace=_LINEAR)

    def node(tag: str, name: str, kind: str) -> ET.Element:
        return ET.SubElement(root, tag, name=name, type=kind)

    def put(parent: ET.Element, name: str, kind: str, **attrs: str) -> None:
        ET.SubElement(parent, "input", {"name": name, "type": kind, **attrs})

    kinds = {"base_color": "color3", "metalness": "float", "specular_roughness": "float", "normal": "vector3"}
    for key, kind in kinds.items():
        image = node("image", f"image_{key}", kind)
        put(image, "file", "filename", value=textures[key],
            colorspace="srgb_texture" if key == "base_color" else _LINEAR)
        put(image, "uaddressmode", "string", value="periodic")
        put(image, "vaddressmode", "string", value="periodic")

    normal = node("normalmap", "normal_map", "vector3")
    put(normal, "in", "vector3", nodename="image_normal")
    put(normal, "space", "string", value="tangent")
    put(normal, "scale", "float", value="1")

    shader = node("standard_surface", "halo_surface", "surfaceshader")
    put(shader, "base", "float", value="1")
    for key, kind in kinds.items():
        put(shader, key, kind, nodename="normal_map" if key == "normal" else f"image_{key}")

    output = node("surfacematerial", material, "material")
    if omitted:
        output.set("doc", "Haloから書き出していない指定: " + ", ".join(omitted))
    put(output, "surfaceshader", "surfaceshader", nodename="halo_surface")
    ET.indent(root)
    return ET.tostring(root, encoding="utf-8", xml_declaration=True) + b"\n"


def _write_new(files: dict[Path, bytes]) -> None:
    """既存ファイルを上書きせず全件を書く。失敗時は今回作成した分だけ取り除く。"""
    created: list[Path] = []
    try:
        for path, data in files.items():
            with open(path, "xb") as stream:
                created.append(path)
                stream.write(data)
    except BaseException:
        for path in created:
            path.unlink(missing_ok=True)
        raise


def export_graph(graph: dict, path, *, size: int = 256, seed: int = 0) -> dict:
    """グラフを path と同じ場所のPNG 4枚とMaterialX 1.38へ書き出す。

    PNGは「拡張子を除いた名前_入力名.png」。どれか1つでも既存なら FileExistsError。
    戻り値は files（作成したパス）と omitted（書き出していないsurfaceの指定）。
    """
    path = Path(path)
    if path.suffix != ".mtlx" or not re.fullmatch(r"[\w .-]+", path.stem):
        raise ValueError("出力名は英数字・日本語・空白・_ . - だけを使い、拡張子を .mtlx にしてください")
    _check_int(size, "size", 4, MAX_SIZE)  # bake_maps と同じ範囲
    _check_int(seed, "seed", -(2**31), 2**31 - 1)

    checked = validate(graph)
    surface = checked["nodes_map"][checked["output_id"]]
    convention = _normal_convention(checked["nodes_map"], surface)
    maps = bake_maps(graph, size=size, seed=seed)
    normal = maps["normal"].copy()
    for channel in _FLIP[convention]:
        normal[..., channel] = 255 - normal[..., channel]

    pixels = {
        "base_color": maps["albedo"],
        "metalness": _unit_u8(maps["metallic"], "metallic"),
        "specular_roughness": _unit_u8(maps["roughness"], "roughness"),
        "normal": normal,
    }
    textures = {key: f"{path.stem}_{key}.png" for key in pixels}
    omitted = sorted(set(surface) - _EXPORTED)
    name = surface.get("name") or graph.get("name") or checked["output_id"]
    material = "M_" + re.sub(r"[^A-Za-z0-9_]", "_", name)

    files = {path.with_name(textures[key]): _png(data) for key, data in pixels.items()}
    files[path] = _document(material, textures, omitted)  # 参照先が揃ってから最後に書く
    _write_new(files)
    return {"files": [str(item) for item in files], "omitted": omitted}


# ---------------------------------------------------------------------------
# 読み込み
# ---------------------------------------------------------------------------

def _parse_xml(data: bytes, *, max_elements=MAX_XML_ELEMENTS) -> ET.Element:
    if len(data) > MAX_XML_BYTES:
        raise ValueError(f"XMLが上限 {MAX_XML_BYTES} バイトを超えています")
    try:
        text = data.decode("utf-8")
    except UnicodeDecodeError as error:
        raise ValueError("XMLはUTF-8が必要です") from error
    if "&" in text:
        raise ValueError("XMLの実体参照・文字参照には対応していません")

    builder = ET.TreeBuilder()
    count = 0

    def reject(*_args) -> None:
        raise ValueError("XMLのDTD・処理命令には対応していません")

    def declaration(version, encoding, _standalone) -> None:
        if version != "1.0" or (encoding or "utf-8").lower() != "utf-8":
            raise ValueError("XML宣言は version 1.0 と UTF-8 が必要です")

    def start(tag, attrs) -> None:
        nonlocal count
        count += 1
        if count > max_elements:
            raise ValueError(f"XML要素が上限 {max_elements} 個を超えています")
        builder.start(tag, attrs)

    def characters(value) -> None:
        if value.strip():
            raise ValueError("XML要素内の文字列には対応していません")

    parser = expat.ParserCreate("utf-8")
    parser.XmlDeclHandler = declaration
    parser.StartDoctypeDeclHandler = reject
    parser.ProcessingInstructionHandler = reject
    parser.StartElementHandler = start
    parser.EndElementHandler = builder.end
    parser.CharacterDataHandler = characters
    try:
        parser.Parse(data, True)
    except expat.ExpatError as error:
        raise ValueError(f"XMLの構文が不正です: {error}") from error
    return builder.close()


def _attributes(element: ET.Element, required: set[str], optional: set[str] = frozenset()) -> None:
    present = set(element.attrib)
    if extra := present - required - optional:
        raise ValueError(f"<{element.tag}>: 対応していない属性または接続 {sorted(extra)} があります")
    if missing := required - present:
        raise ValueError(f"<{element.tag}>: 属性 {sorted(missing)} が必要です")


def _node(element: ET.Element, kind: str, optional: set[str] = frozenset()) -> str:
    _attributes(element, {"name", "type"}, optional)
    if element.get("type") != kind:
        raise ValueError(f"<{element.tag}>: type は {kind!r} が必要です")
    if not _NAME.fullmatch(element.get("name")):
        raise ValueError(f"<{element.tag}>: name が不正です")
    return element.get("name")


def _linear_only(element: ET.Element) -> None:
    if element.get("colorspace", _LINEAR) != _LINEAR:
        raise ValueError(f"<{element.tag}>: colorspace は {_LINEAR} だけに対応しています")


def _values(text: str, count: int, label: str) -> tuple[float, ...]:
    parts = [part.strip() for part in text.split(",")]
    if len(parts) != count or not all(_NUMBER.fullmatch(part) for part in parts):
        raise ValueError(f"{label}: 有限の数値 {count} 個が必要です")
    values = tuple(float(part) for part in parts)
    if not all(0.0 <= value <= 1.0 for value in values):
        raise ValueError(f"{label}: 値は 0〜1 が必要です")
    return values


def _read_shader(shader: ET.Element) -> tuple[str, dict[str, tuple[float, ...]]]:
    name = _node(shader, "surfaceshader", {"version"})
    if shader.get("version", "1.0.1") != "1.0.1":
        raise ValueError("standard_surface の version は 1.0.1 だけに対応しています")
    values = {key: default for key, (_kind, default) in _INPUTS.items()}
    seen = set()
    for item in shader:
        if item.tag != "input" or len(item):
            raise ValueError(f"standard_surface: 対応していない要素 <{item.tag}> があります")
        key = item.get("name")
        if key not in _INPUTS:
            raise ValueError(f"standard_surface: 対応していない入力 {key!r} があります")
        if key in seen:
            raise ValueError(f"standard_surface: 入力 {key!r} が重複しています")
        seen.add(key)
        kind, default = _INPUTS[key]
        _attributes(item, {"name", "type", "value"}, {"colorspace"} if kind == "color3" else frozenset())
        if item.get("type") != kind:
            raise ValueError(f"standard_surface.{key}: type は {kind!r} が必要です")
        _linear_only(item)
        values[key] = _values(item.get("value"), len(default), f"standard_surface.{key}")
    return name, values


def _read_material(material: ET.Element, shader_name: str) -> str:
    """surfacematerial からシェーダーへの構造上の接続だけを認める。"""
    name = _node(material, "material")
    if len(material) != 1 or material[0].tag != "input" or len(material[0]):
        raise ValueError("surfacematerial には surfaceshader 入力1個だけが必要です")
    link = material[0]
    _attributes(link, {"name", "type", "nodename"})
    if link.attrib != {"name": "surfaceshader", "type": "surfaceshader", "nodename": shader_name}:
        raise ValueError("surfacematerial は文書内の standard_surface へ接続してください")
    if name == shader_name:
        raise ValueError(f"ノード名 {name!r} が重複しています")
    return name


def import_graph(path) -> dict:
    """定数だけのstandard_surfaceを、検証済みのHaloグラフにして返す。

    base × base_color を線形RGBのbase_colorにまとめる。省略した入力は
    standard_surface 1.0.1 の既定値で補う。surfacematerial は省略でき、
    あればその名前をグラフ名、シェーダー名をノードIDにする。
    """
    path = Path(path)
    if not path.is_file():
        raise ValueError("入力は通常のファイルが必要です")
    with path.open("rb") as stream:
        root = _parse_xml(stream.read(MAX_XML_BYTES + 1))
    if root.tag != "materialx":
        raise ValueError("ルート要素は <materialx> が必要です")
    _attributes(root, {"version"}, {"colorspace"})
    if root.get("version") not in VERSIONS:
        raise ValueError(f"MaterialXの版は {', '.join(VERSIONS)} だけに対応しています")
    _linear_only(root)

    found: dict[str, ET.Element] = {}
    for element in root:
        if element.tag not in ("standard_surface", "surfacematerial"):
            raise ValueError(f"対応していない要素 <{element.tag}> があります")
        if element.tag in found:
            raise ValueError(f"<{element.tag}> は1個だけに対応しています")
        found[element.tag] = element
    if "standard_surface" not in found:
        raise ValueError("<standard_surface> がありません")

    node_id, values = _read_shader(found["standard_surface"])
    name = node_id
    if "surfacematerial" in found:
        name = _read_material(found["surfacematerial"], node_id)
    base = values["base"][0]
    graph = {
        "name": name,
        "nodes": [{
            "id": node_id,
            "type": "surface",
            "base_color": [base * channel for channel in values["base_color"]],
            "roughness": values["specular_roughness"][0],
            "metallic": values["metalness"][0],
        }],
        "output": node_id,
    }
    validate(graph)
    return graph


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m halo.shade.materialx", description="Halo材質とMaterialXの限定変換")
    commands = parser.add_subparsers(dest="command", required=True)
    export = commands.add_parser("export", help="標準プリセットをMaterialX 1.38とPNGへ書き出す")
    export.add_argument("preset", metavar="PRESET", choices=sorted(PRESETS), help=", ".join(sorted(PRESETS)))
    export.add_argument("output", metavar="OUT.mtlx")
    export.add_argument("--size", type=int, default=256)
    export.add_argument("--seed", type=int, default=0)
    load = commands.add_parser("import", help="定数のstandard_surfaceをHaloグラフJSONへ変換する")
    load.add_argument("input", metavar="IN.mtlx")
    load.add_argument("output", metavar="OUT.json")
    images = commands.add_parser("import-maps", help="画像付きの標準材質をbaked用の新規フォルダへ取り込む")
    images.add_argument("input", metavar="IN.mtlx")
    images.add_argument("output", metavar="NEW_DIR")
    for name, help_text in (("pack", "焼いた材質をMaterialXと高さ・AOの画像にまとめる"),
                            ("unpack", "編集後のMaterialXと高さ・AOを材質へ戻す")):
        command = commands.add_parser(name, help=help_text)
        command.add_argument("input", metavar="SOURCE_DIR")
        command.add_argument("output", metavar="NEW_DIR")
    args = parser.parse_args(argv)
    try:
        if args.command == "export":
            result = export_graph(get_preset(args.preset), args.output, size=args.size, seed=args.seed)
            if result["omitted"]:
                print("警告: 書き出していない指定: " + ", ".join(result["omitted"]), file=sys.stderr)
        elif args.command in ("pack", "unpack"):
            from .materialx_pack import pack, unpack
            action = pack if args.command == "pack" else unpack
            print(json.dumps(action(args.input, args.output), ensure_ascii=False))
        elif args.command == "import-maps":
            from .materialx_maps import import_maps
            import_maps(args.input, args.output)
            print("画像4枚を取り込みました。高さは128、AOは白です。", file=sys.stderr)
        else:
            text = json.dumps(import_graph(args.input), ensure_ascii=False, indent=2, allow_nan=False)
            _write_new({Path(args.output): (text + "\n").encode("utf-8")})
    except (OSError, ValueError) as error:
        print(f"エラー: {error}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
