"""焼いた材質を MaterialX 1.38 と補助画像で受け渡す。

surface.mtlx は既存の4チャンネル形式。AOと高さは同じフォルダに
独立したグレースケールPNGとして保存し、unpack時に両方を必ず検査する。
"""
from contextlib import contextmanager
import json
import os
from pathlib import Path
import stat
from tempfile import TemporaryDirectory

import numpy as np

from . import apply_maps as maps
from . import materialx as mx
from .materialx_maps import import_maps

CHANNELS = {"albedo": "base_color", "normal": "normal",
            "metallic": "metalness", "roughness": "specular_roughness"}
EXTRAS = {"ao": 255, "height": 128}


@contextmanager
def _stage(source, dest):
    if os.path.lexists(dest):
        raise FileExistsError("保存先は新規フォルダを指定してください")
    if not stat.S_ISDIR(maps._lstat(source, "入力フォルダ").st_mode):
        raise ValueError("入力フォルダを指定してください")
    if dest.resolve().is_relative_to(source.resolve()):
        raise ValueError("入力フォルダの中には保存できません")
    with TemporaryDirectory(dir=dest.parent) as tmp:
        out = Path(tmp) / "result"
        yield out
        if os.path.lexists(dest):
            raise FileExistsError("保存先が作成されました")
        out.rename(dest)


def _read(folder, name, size, *, defaults=None):
    path = folder / (name + ".png")
    if defaults is not None and name in EXTRAS and not os.path.lexists(path):
        defaults[name] = EXTRAS[name]
        return np.full((size, size), EXTRAS[name], np.uint8)
    raw = maps._read(path, maps.MAX_PNG_BYTES, path.name)
    image = maps._decode_png(raw, *maps._MAPS.get(name, (0, 1, "L"))[:3], path.name)
    if size is not None and image.shape[:2] != (size, size):
        raise ValueError(f"{path.name} の寸法が {size} 角ではありません")
    return image


def pack(source, dest):
    """エンジン用のPNGをまとめる。省略されたAOと高さは既定値の画像にする。"""
    source, dest = Path(source), Path(dest)
    size, defaults, textures = None, {}, {}
    with _stage(source, dest) as out:
        out.mkdir()
        for name in (*CHANNELS, *EXTRAS):
            a = _read(source, name, size, defaults=defaults)
            size = len(a)
            if name == "normal":
                a[..., :2] = 255 - a[..., :2]
            filename = CHANNELS.get(name, name) + ".png"
            if name in CHANNELS:
                textures[CHANNELS[name]] = filename
            (out / filename).write_bytes(mx._png(a))
        (out / "surface.mtlx").write_bytes(mx._document("HaloMaterial", textures, []))
        info = dict(size=size, defaults=defaults, document="surface.mtlx",
                    separate=["ao.png", "height.png"], normal="OpenGL")
        (out / "pack.json").write_text(json.dumps(info, indent=2), "utf8")
    return info


def unpack(source, dest):
    """編集済みのフォルダを読む。画像の内容は再検査し、pack.jsonには依存しない。"""
    source, dest = Path(source), Path(dest)
    with _stage(source, dest) as out:
        import_maps(source / "surface.mtlx", out)
        meta = out / "maps.json"
        info = json.loads(meta.read_text("utf8"))
        for name in EXTRAS:
            data = _read(source, name, info["size"])
            filename = name + ".png"
            (out / filename).write_bytes(mx._png(data))
            info["maps"][name] = dict(file=filename, mode="L", colorspace="linear")
        info.update(source="MaterialX 1.38 standard_surface + ao.png + height.png",
                    defaults={}, lost_features=[item for item in info["lost_features"]
                                                if not item.startswith(("height:", "ambient_occlusion:"))])
        meta.write_text(json.dumps(info, ensure_ascii=False, indent=2) + "\n", "utf8")
    return info
