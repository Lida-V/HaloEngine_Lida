# Copyright (c) 2026 Lida
"""JSON Pointerで既存値を置き換える。配列の末尾の - は追記。"""
from .maps import data_uri
from copy import deepcopy
import json
from pathlib import Path
import re
from tempfile import TemporaryDirectory

from ..modeling.history import TARGETS
from ..modelkit import unique, produce
from .scene import texture


def replace(spec, pointer, value):
    if not pointer.startswith("/") or re.search(r"~(?![01])", pointer):
        raise ValueError(f"JSON Pointerを確認してください {pointer}")
    obj = spec
    keys = [k.replace("~1", "/").replace("~0", "~") for k in pointer[1:].split("/")]
    for i, k in enumerate(keys):
        final = i == len(keys)-1
        if isinstance(obj, list):
            if final and k == "-":
                obj.append(value)
                return
            if not re.fullmatch("0|[1-9][0-9]*", k) or int(k) >= len(obj):
                raise ValueError(f"配列の範囲外です {pointer}")
            k = int(k)
        elif not isinstance(obj, dict) or (k not in obj and not final):
            raise ValueError(f"編集先がありません {pointer}")
        if final:
            obj[k] = value
        else:
            obj = obj[k]


def revised(original, changes, folder, destination):
    spec = deepcopy(original)
    for pointer, text in changes:
        replace(spec, pointer, json.loads(text, object_pairs_hook=unique))
    # 別フォルダへ移しても画像参照が切れないようにする。
    with TemporaryDirectory() as tmp:
        for target in TARGETS:
            produce(spec, folder, Path(tmp)/"check.glb", target)
    if folder.resolve() != destination.resolve() and "parts" in spec:
        for m in spec["palette"].values():
            if "texture" in m and not m["texture"].startswith("data:"):
                m["texture"] = data_uri(*texture(m["texture"], folder))
            for ref in m.get("maps",{}).values():
                if not ref["image"].startswith("data:"):
                    ref["image"] = data_uri(*texture(ref["image"], folder))
    return spec
