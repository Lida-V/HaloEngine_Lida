# Copyright (c) 2026 Lida
"""座標は画像左上から。3D はエンジンの骨格座標 m。"""
from pathlib import Path
import json
import cv2
import numpy as np
from PIL import Image


def read(path):
    return json.loads(Path(path).read_text("utf-8-sig"))


def save(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False,
                    default=lambda x: np.asarray(x).tolist()), "utf8")


def rgb(path):
    with Image.open(path) as im:
        return np.asarray(im.convert("RGB")).copy()


def number(q, key, default, lo, hi):
    n = q.get(key, default)
    if type(n) is not int or not lo <= n <= hi:
        raise ValueError(f"{key} は {lo}〜{hi} の整数です")
    return n


def array(value, cols, minimum=1):
    x = np.asarray(value, dtype=float)
    if x.ndim != 2 or len(x) < minimum or x.shape[1] != cols or not np.isfinite(x).all():
        raise ValueError(f"{cols} 列、{minimum} 行以上の有限な座標が必要です")
    return x


def color_mask(pic, color, tolerance=24):
    if not isinstance(color, str) or len(color)!=7 or not color.startswith("#"):
        raise ValueError("色は #RRGGBB です")
    a = np.array(list(bytes.fromhex(color[1:])))
    if a.size != 3 or not 0 <= tolerance < 128:
        raise ValueError("色か許容幅が不正です")
    return cv2.inRange(pic, np.maximum(a-tolerance,0).astype('uint8'),
                       np.minimum(a+tolerance,255).astype('uint8')) > 0


def regions(mask, minimum=1, limit=24):
    _, labels, stats, _ = cv2.connectedComponentsWithStats(mask.astype('uint8'))
    for i in (np.argsort(-stats[1:,4])[:limit]+1):
        x,y,w,h,n = stats[i].tolist()
        if n < minimum:
            break
        piece = (labels[y:y+h, x:x+w] == i).astype('uint8')
        distance = cv2.distanceTransform(np.pad(piece,1),cv2.DIST_L2,5)
        v,u = np.unravel_index(distance.argmax(), distance.shape)
        yield dict(xywh=[x,y,w,h], area=n, at=[int(x+u-1),int(y+v-1)])


def mark(pic, mask):
    out = pic.copy()
    out[mask] = (255,58,26)
    for r in regions(mask,3):
        x,y,w,h = r["xywh"]
        cv2.rectangle(out,(x-2,y-2),(x+w+1,y+h+1),(255,177,0),1)
    return out


def sheet(q, root):
    from .. import maps
    path = root / q["sheet"]
    meta = read(path.with_suffix(".json"))
    if "camera_patch" in q:
        patch = read(root/q["camera_patch"])
        if (not isinstance(patch,dict) or patch.get("sheet")!=path.name or
            not isinstance(patch.get("views"),dict)):
            raise ValueError("シートに対応するカメラ候補を指定してください")
        for key,item in patch["views"].items():
            if (not key.isdecimal() or int(key)>=len(meta["cams"]) or
                item["before"]!=meta["cams"][int(key)]):
                raise ValueError("カメラ候補の作成時と元のカメラが異なります")
            origin = np.asarray(item["o"],float)
            if origin.shape!=(3,) or not np.isfinite(origin).all():
                raise ValueError("カメラ候補の原点が不正です")
            meta["cams"][int(key)] = dict(item["before"],o=origin.tolist())
    views = q.get("views", list(range(len(meta["cams"]))))
    if not views or any(type(i)!=int or not 0<=i<len(meta["cams"]) for i in views) or len(set(views))!=len(views):
        raise ValueError("コマ番号を確認してください")
    return meta, maps.panels(path, meta, views, number(q,"height",384,64,2048))
