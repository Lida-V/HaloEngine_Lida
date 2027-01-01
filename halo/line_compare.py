# Copyright (c) 2026 Lida
"""色分けと可視部品の中心線を双方向で照合する。幅は画面に投影した幅。"""
from pathlib import Path
import json

import cv2
import numpy as np

from . import diagnostic, maps
from .core.coords import m_to_mm


def parse(lines):
    pairs = {}
    for line in lines or []:
        name, sep, color = line.rpartition("=")
        if not name or not sep or not color.startswith("#") or len(color) != 7:
            raise ValueError("--line は 部品名=#RRGGBB で指定してください")
        rgb = tuple(bytes.fromhex(color[1:]))
        if len(rgb) != 3 or max(rgb) <= 32 or name in pairs:
            raise ValueError("黒背景に近い色、無効な色、同じ部品の重複は指定できません")
        pairs[name] = rgb
    return pairs


def mask(image, rgb):
    x = np.array(rgb, int)
    return cv2.inRange(image, np.maximum(x-32, 0).astype(np.uint8),
                       np.minimum(x+32, 255).astype(np.uint8)) > 0


def _thin(mask):
    """Guo–Hall の2方向の細線化。0/1の8近傍を1バイトにまとめて判定する。"""
    # 北から時計回りに隣接画素を並べ、中心を残す条件を全256通りについて作る。
    n, ne, e, se, s, sw, w, nw = [(np.arange(256) & (1 << i)) != 0 for i in range(8)]
    transitions = sum((~n & (ne | e), ~e & (se | s), ~s & (sw | w), ~w & (nw | n)))
    pairs = np.minimum(sum((nw | n, ne | e, se | s, sw | w)), sum((n | ne, e | se, s | sw, w | nw)))
    border = (transitions == 1) & (pairs >= 2) & (pairs <= 3)
    keep = [(~border | side).astype(np.uint8) for side in ((s | sw | ~nw) & w, (n | ne | ~se) & e)]
    kernel = np.array([[128, 1, 2], [64, 0, 4], [32, 16, 8]], np.float32)
    line = (mask != 0).astype(np.uint8)
    count = cv2.countNonZero(line)
    while True:
        for rule in keep:
            pattern = cv2.filter2D(line, -1, kernel, borderType=cv2.BORDER_CONSTANT)
            line &= cv2.LUT(pattern, rule)
        left = cv2.countNonZero(line)
        if left == count:
            return line.astype(bool)
        count = left


def _skeletonizer():
    try:
        from skimage.morphology import skeletonize
    except ModuleNotFoundError as exc:
        if exc.name not in ("skimage", "skimage.morphology"):
            raise
        return _thin
    return skeletonize


def center(m, *, skeletonize=None):
    """幅1、2、3画素を区別するため倍密度で距離変換。輪郭の外に1画素余白を取る。"""
    if not m.any(): return np.empty((0, 2)), np.empty(0)
    if skeletonize is None:
        skeletonize = _skeletonizer()
    x, y, w, h = cv2.boundingRect(m.astype(np.uint8))
    a = np.pad(m[y:y+h, x:x+w].astype(np.uint8), 1)
    big = cv2.resize(a, None, fx=2, fy=2, interpolation=cv2.INTER_NEAREST)
    ordered = skeletonize(big)
    distance = cv2.distanceTransform(big, cv2.DIST_L2, cv2.DIST_MASK_PRECISE)
    xy = (np.argwhere(ordered)[:, ::-1] + .5) / 2 + [x-1, y-1]
    return xy, distance[ordered]


def compare(art, model, mm, overlay):
    from scipy.spatial import cKDTree
    skeletonize = _skeletonizer()
    a, wa = center(art, skeletonize=skeletonize)
    b, wb = center(model, skeletonize=skeletonize)
    for points, color in ((a, (227, 64, 57)), (b, (25, 103, 232))):
        if len(points):
            x, y = points.astype(int).T
            overlay[y, x] = color
    row = dict(絵px=int(art.sum()), 立体px=int(model.sum()))
    if skeletonize is _thin:
        # 分岐や端の位置が異なり得るので、別方式の測定と区別する。
        row["中心線方式"] = "Guo-Hall"
    if min(len(a), len(b)) < 4:
        row["保留"] = "絵の線が不足" if len(a) < 4 else "立体の線が不足"
        return row
    da, _ = cKDTree(b).query(a)
    db, near = cKDTree(a).query(b)
    # 離れた線どうしは太さの比較に使わない。向きごとの分布を残す。
    good = db <= np.maximum(3., .5*(wb + wa[near]))
    if np.median(da) > 3 * max(3., np.median(db)) or np.median(db) > 3 * max(3., np.median(da)):
        row["対応注意"] = "片方向の距離が大きい。凡例、表示範囲、重なりを確認"
    median = lambda v: round(float(np.median(v) * mm), 3)
    row.update(絵から立体mm=median(da), 立体から絵mm=median(db),
               中心線差90百分位mm=round(float(max(np.percentile(d, 90) for d in (da, db))) * mm, 3),
               絵の幅mm=median(wa), 立体の幅mm=median(wb), 幅比較点=int(good.sum()))
    if good.sum() >= 4:
        row["幅差mm"] = median(wb[good] - wa[near[good]])
    else: row["保留"] = "対応する近い線が不足"
    if np.median(wa) < 2 or np.median(wb) < 2: row["注意"] = "2px未満。拡大して幅を確認"
    return row


def line_row(i, sheet, c, zoom, ref, model, clay, groups, aligned):
    overlay = (clay[..., :3] * .5 + 120).astype(np.uint8)
    mm = m_to_mm(c["h"] * zoom[2]) / len(overlay)
    measurements = {}
    for name, (a, b) in groups.items():
        na, nb = int(a.sum()), int(b.sum())
        if name.startswith("#") and max(na, nb) > 4 * max(1, min(na, nb)):
            measurements[name] = dict(絵px=na, 立体px=nb, 保留="面積比が4倍超。色の対応や遮蔽を確認")
            continue
        measurements[name] = compare(a, b, mm, overlay)
    missing = [label for k, label in maps.KINDS.items() if k not in aligned or not aligned[k]["aligned"]]
    record = dict(view=i, yaw=c["yaw"], mm毎画素=mm, REF=aligned, 位置要確認=missing, 部品=measurements)
    note = "位置要確認・参考値    " + "、".join(missing) if missing else "位置は範囲内。部品の対応と面の重なりは目視で確認"
    note += f"     保留 {sum('保留' in r for r in measurements.values())} 件"
    pic = diagnostic.strip(f"{sheet}   #{i}   {c['yaw']:g}°    中心線   赤  設定画    青  3D",
                           ["設定画・色分け", "3D・可視部品", "無地と中心線"], [ref, model, overlay], note)
    return record, pic


def deco(folder, parts, sheet, views, zoom, px, lines, out):
    from .deco.view import Look
    if not parts: raise ValueError("対象の飾りがありません")
    if px < 160 or len(zoom) != 3 or not np.isfinite(zoom).all() or zoom[2] <= 0:
        raise ValueError("サイズは160以上、拡大は横,縦,正の広さで指定してください")
    path = folder / "design" / f"{sheet}.png"
    meta = json.loads(path.with_suffix(".json").read_text("utf8"))
    if not maps.path(path, "parts").exists(): raise ValueError("色分けの設定画がありません")
    tags = {}
    for part in parts:
        if not hasattr(part, "tag"): continue
        for rgb in np.unique(part.tag, axis=0):
            tags.setdefault(tuple(map(int, rgb)), []).append(part.name)
    if not tags: raise ValueError("3Dの飾りに色分けがありません")
    if lines:
        for name in lines:
            if not any(n.startswith(name) for names in tags.values() for n in names) and name.lower() not in {"#%02x%02x%02x" % rgb for rgb in tags}:
                raise ValueError(f"部品が見つかりません {name}")
    look = Look(folder, parts)
    rows, charts = [], []
    for i in views:
        if not 0 <= i < len(meta["cams"]): raise ValueError("向きが範囲外です")
        c = meta["cams"][i]
        if not all(k in c for k in "orunh"): raise ValueError("飾り単体の比較には固定カメラが必要です")
        tiles = {k: look.art(sheet, i, k, 512, nearest=k == "parts")[0]
                 for k in (None, *maps.KINDS) if k is None or maps.path(path, k).exists()}
        ref = look.art(sheet, i, "parts", px, zoom, nearest=True)[0]
        raw = look.solid(c, px, zoom, owners=True)
        model = raw["parts"]
        if lines:
            groups = {}
            for name, rgb in lines.items():
                if name.startswith("#"):
                    visible = (model == tuple(bytes.fromhex(name[1:]))).all(2)
                else:
                    visible = np.isin(raw["owner"], [j for j, p in enumerate(parts) if p.name.startswith(name)])
                groups[name] = (mask(ref, rgb), visible)
        else:
            groups = {"#%02x%02x%02x" % rgb + " " + "・".join(names):
                      (mask(ref, rgb), (model == rgb).all(2)) for rgb, names in tags.items()}
        row, pic = line_row(i, sheet, c, zoom, ref, model, look.draw(c, px, zoom, "clay"),
                            groups, maps.alignment(tiles))
        if "box" in c and any(j != i and "box" in other and
                abs(c["box"][0]-other["box"][0]) < c["box"][2] and
                abs(c["box"][1]-other["box"][1]) < c["box"][3]
                for j, other in enumerate(meta["cams"])):
            row["枠注意"] = "カメラ枠が別の枠に重なっています。隣の絵の混入を確認"
        rows.append(row)
        charts.append(pic)
    return diagnostic.write(folder, out, "deco", np.concatenate(charts), sheet=sheet, zoom=zoom, 向き=rows)


def cloth(board, q):
    """刺しゅうは細いので、512pxの検査画像を拡大せず元画像から切り出す。"""
    from .inspect_maps import crop
    sheet = q.get("sheet", "body8")
    meta = board.cams(sheet)
    views = q.get("views") or [0]
    lines = parse(q["lines"])
    size = tuple(q.get("size") or (620, 620))
    z = tuple(q.get("zoom") or (.5, .5, 1.))
    if min(size) < 160 or len(z) != 3 or not np.isfinite(z).all() or z[2] <= 0:
        raise ValueError("サイズは160以上、拡大は横,縦,正の広さで指定してください")
    file = board.sheets[sheet].with_suffix(".png")
    if not maps.path(file, "parts").exists(): raise ValueError("色分けの設定画がありません")
    if any(i < 0 or i >= len(meta["cams"]) for i in views): raise ValueError("向きが範囲外です")
    tiles = maps.panels(file, meta, views, 512)
    colors = maps.load(file, "parts")
    rows, charts = [], []
    for i in views:
        a, c = board.panel(sheet, i)
        x, y, right, bottom = maps.box(meta, i, colors.shape[1], len(colors))
        # 色分けの原寸を使い、NNで切る。枠外を測定しない。
        tile = colors[y:bottom, x:right]
        ref, _, field = crop({None: tile, "parts": tile}, size, z)
        ref = ref["parts"]
        o = c["o"] + c["h"] * ((z[0]-.5)*a.shape[1]/len(a)*c["r"] + (.5-z[1])*c["u"])
        ids = board.shot.surface(dict(c, o=o, h=c["h"]*z[2]), size, board.fix)[0]
        model = np.zeros_like(ref)
        model[ids >= 0] = (88, 96, 111)
        groups = {}
        for key, rgb in lines.items():
            indexes = [j for j, (name, _) in enumerate(board.shot.names) if name in board.made and name.startswith(key)]
            if not indexes: raise ValueError(f"衣装部品がありません {key}")
            visible = np.isin(ids, indexes) & field
            groups[key] = (mask(ref, rgb) & field, visible)
            model[visible] = rgb
        row, pic = line_row(i, sheet, c, z, ref, model, board.draw(sheet, i, size, z, "clay"),
                            groups, maps.alignment(tiles[i]))
        rows.append(row)
        charts.append(pic)
    out = q.get("out") or board.folder / "parts" / f"{sheet}_lines.png"
    return diagnostic.write(board.folder, out, "sew-lines", np.concatenate(charts), sheet=sheet, zoom=z, 向き=rows)

