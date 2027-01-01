# Copyright (c) 2026 Lida
"""診断用の図と測定値を対で保存する。"""
import hashlib
from io import BytesIO
import json
import unicodedata
from pathlib import Path, PureWindowsPath

import numpy as np
from PIL import Image


_RECORD_KEY = "LidaHalo.RecordSHA256"


def _record_digest(record):
    # 保存場所・区切り文字・JSONの整形は変わってもよい。絵の照合値はPNGを作った後に決まる。
    fields = {k: v for k, v in record.items() if k not in ("絵", "記録", "png_sha256")}
    text = json.dumps(fields, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(text.encode("ascii")).hexdigest()


def png_bytes(original, *, record_digest=None):
    """確認図のPNGを圧縮し、保存前に形式と画素を確認する。"""
    with BytesIO() as stream:
        options = {}
        if record_digest is not None:
            from PIL.PngImagePlugin import PngInfo
            info = PngInfo()
            info.add_text(_RECORD_KEY, record_digest)
            options["pnginfo"] = info
        original.save(stream, format="PNG", **options)
        # 画素だけなら終端の欠けたPNGでも読める。終端と各区画の検査も通す。
        if not stream.getvalue().endswith(b"\0\0\0\0IEND\xaeB\x60\x82"):
            raise ValueError("診断のPNGの終端が不正です")
        stream.seek(0)
        with Image.open(stream, formats=["PNG"]) as saved:
            if record_digest is not None and saved.info.get(_RECORD_KEY) != record_digest:
                raise ValueError("診断のPNGに測定値の照合情報を保存できません")
            saved.verify()
        stream.seek(0)
        with Image.open(stream, formats=["PNG"]) as saved:
            if saved.size != original.size or not np.array_equal(np.asarray(saved), np.asarray(original)):
                raise ValueError("診断のPNGの画素が元の図と一致しません")
        return stream.getvalue()


def _same_name(recorded, path):
    # Windows と Mac の間で移した記録は、区切りと濁点の表現が異なる。
    if not isinstance(recorded, str):
        return False
    name = PureWindowsPath(recorded).name
    return unicodedata.normalize("NFC", name) == unicodedata.normalize("NFC", path.name)


_PROJECT_RECORDS = {
    "body", "parts", "edits", "morph", "notes", "faces", "form", "outline",
    "shoes", "sew", "hair", "hair_undo", "deco", "mesh", "bends", "expressions",
    "measure", "likeness", "luster", "play.display",
    "lighting", "sound", "play.fx", "play.cues", "play.actions", "play.physics",
    "cues", "project.cues", "hair_marks",
    "softbody", "actor.physics", "modifiers", "openings", "climate",
    ".world-history", "project.layout-history",
}


def image_guard(folder, path, *, record=None):
    """描画前の出力先を覚え、保存直前にも作品の入力と重ならないか調べる。"""
    from .file_move import parent_guard
    check_parent = parent_guard(path, "確認図", ValueError)

    def check():
        check_parent()
        _check_image_path(folder, path)
        if record is not None:
            _check_record_path(folder, record)

    check()
    return check


def _check_image_path(folder, path):
    """元の作品だけでなく、書き出し先の作品の設定画も保護する。"""
    from .portable import _path_key
    parent = path.parent.resolve()
    if folder is not None and Path(_path_key(parent)).is_relative_to(_path_key(Path(folder) / "design")):
        raise ValueError("確認図は設定画のフォルダの外に保存してください")
    # リンク経由の出力と、design 自体がリンクの場合の両方を調べる。
    for directory in (parent, path.parent.absolute()):
        for ancestor in (directory, *directory.parents):
            if ancestor.name.casefold() == "design" and (ancestor.parent / "project.json").is_file():
                raise ValueError(f"作品の設定画と重なります。別の出力先を指定してください（{path}）")


def _check_record_path(folder, data):
    """診断に付く同名のJSONが、次に開くとき作品の入力として読まれる場所を避ける。"""
    from .portable import _path_key
    here = data.parent.resolve()
    # project.json 自体を作ると、通常の出力フォルダも次回から作品と判定される。
    name = data.stem.casefold()
    if name == "project" or (name in _PROJECT_RECORDS and (here / "project.json").is_file()):
        raise ValueError(f"診断記録が作品の設定と重なります。別の名前を指定してください（{data}）")
    # 配置編集では project.json 以外の場面も開ける。対応する場面がある履歴を保護する。
    suffix = ".layout-history"
    if name.endswith(suffix) and data.with_name(data.stem[:-len(suffix)] + ".json").is_file():
        raise ValueError(f"診断記録が配置履歴と重なります。別の名前を指定してください（{data}）")

    def in_project(subdir):
        # 別作品の入力先にリンクを通して出す場合は、解決前の名前も調べる。
        for directory in (here, data.parent.absolute()):
            if directory.name.casefold() == subdir and (directory.parent / "project.json").is_file():
                return True
        return ((Path(folder) / "project.json").is_file()
                and _path_key(here) == _path_key(Path(folder) / subdir))

    if name in {"shape", "look", "camera"} and in_project("face"):
        raise ValueError(f"診断記録が顔の設定と重なります。別の名前を指定してください（{data}）")
    # 人物の組み立ては models 直下の全JSONを服として読む。
    if in_project("models"):
        raise ValueError(f"診断記録は服の設計フォルダの外に保存してください（{data}）")


_RECORD_FIELDS = {
    "診断", "絵", "記録", "png_sha256", "checked", "quality", "sheet", "zoom", "向き",
    "直した", "頂点変位", "操作数", "試行", "表情", "基準", "測定", "入力", "比較", "回", "誤差",
}


def write(folder, path, kind, image, **values):
    from .graphics import read_for_save, read_saved_bytes, read_saved_json
    from .portable import _output_state, save_documents
    path = Path(path)
    data = path.with_suffix(".json")
    if path.suffix.lower() != ".png":
        raise ValueError("設定画の外のPNGファイルを指定してください")
    check_destination = image_guard(folder, path, record=data)
    outputs = {p: _output_state(p) for p in (path, data)}
    if any(outputs.values()):
        old = read_saved_json(data, label="診断記録") if outputs[data] else None
        if not isinstance(old, dict) or old.get("診断") != kind or any(
            not _same_name(old.get(k), p)
            for k, p in (("絵", path), ("記録", data))
        ):
            raise ValueError(f"ほかのファイルと重なります {path}")
        # 絵の照合値が一致しても、記録に設計や判定を追記してあることがある。
        # checked と quality を書かなかった旧版は従来通り更新できる。
        if (old.get("checked", False) is not False or old.get("quality", "未確認") != "未確認"
                or not old.keys() <= _RECORD_FIELDS):
            raise ValueError(f"診断記録に判定または追加の項目があります。別の保存先を指定してください {data}")
        if not outputs[path]:
            raise ValueError(f"診断の絵がなく記録を照合できません。別の保存先を指定してください {data}")
        previous = read_saved_bytes(path, label="診断の絵")
        if "png_sha256" in old and old["png_sha256"] != hashlib.sha256(previous).hexdigest():
            raise ValueError(f"診断後に絵が変更されています。別の保存先を指定してください {path}")
        # 旧版には記録の照合値がない。新しい組は測定値の手直しや項目の削除も保護する。
        with Image.open(BytesIO(previous), formats=["PNG"]) as saved:
            expected = saved.info.get(_RECORD_KEY)
        del previous
        if expected is not None and ("png_sha256" not in old or expected != _record_digest(old)):
            raise ValueError(f"診断後に記録が変更されています。別の保存先を指定してください {data}")
    result = dict(診断=kind, checked=False, quality="未確認", 絵=str(path), 記録=str(data), **values)
    # JSONを読み戻してから照合する。タプルや整数キーを含む測定値も保存後と同じ型になる。
    record = read_for_save(json.dumps(result, ensure_ascii=False, allow_nan=False))
    png = png_bytes(Image.fromarray(image), record_digest=_record_digest(record))
    result["png_sha256"] = hashlib.sha256(png).hexdigest()
    raw = json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False)
    read_for_save(raw)
    check_destination()
    path.parent.mkdir(parents=True, exist_ok=True)
    save_documents({path: png, data: raw.encode("utf8")}, outputs, {}, check_destination=check_destination)
    return result


def strip(title, columns, images, note):
    from .flow import text
    canvas = np.concatenate([im[..., :3] for im in images], axis=1)
    w = images[0].shape[1]
    panel = np.pad(canvas, ((55, 29), (0, 0), (0, 0)), constant_values=247)
    panel[:29] = (34, 49, 70)
    ink = "#223146"
    tags = [(9, 3, 15, title, "white"), (9, len(panel)-25, 14, note, ink)]
    for j, label in enumerate(columns):
        tags.append((j*w+9, 31, 14, label, ink))
        if j: panel[55:-29, j*w-1:j*w+1] = 247
    return text(panel, tags)

