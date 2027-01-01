# Copyright (c) 2026 Lida
"""5種の設定画との比較。数値は見直す場所の手掛かりに限り、形や採点は変更しない。"""
import json
import time
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from . import maps, relief
from .core.coords import m_to_mm
from .core.geom import unit

# 表示上の目安。REF・PART の合格ラインには加えない。
ANGLE, GRAY = 25., 32.
RED, BLUE, GOLD = (232, 71, 68), (40, 125, 225), (255, 177, 20)


def crop(tile, size, zoom):
    """Board.art と同じ画素中心。画面外を部品や余分な面として数えない。"""
    w, h = size
    rows, cols = tile[None].shape[:2]
    scale = rows * zoom[2] / h
    x, y = zoom[0] * cols - w * scale / 2, zoom[1] * rows - h * scale / 2
    mat = np.array([[scale, 0, x + scale / 2 - .5], [0, scale, y + scale / 2 - .5]])

    def warp(a, nearest):
        mode = cv2.INTER_NEAREST if nearest else cv2.INTER_LINEAR
        return cv2.warpAffine(a, mat, size, flags=mode | cv2.WARP_INVERSE_MAP)

    pics = {k: warp(a, k == "parts") for k, a in tile.items()}
    masks = {k: warp(maps.solid(a, k).astype(np.uint8), True) > 0 for k, a in tile.items()}
    field = warp(np.ones((rows, cols), np.uint8), True) > 0
    return pics, masks, field


def depth_error(level, z, mask):
    """深度絵の濃さを可視面に合わせる。定数・逆順・弱い相関は mm に変換しない。"""
    use = mask & np.isfinite(z)
    for _ in range(3):
        a, b = level[use].astype(float), z[use]
        if len(a) < 64 or a.std() < 3 or b.std() < 1e-6:
            return None
        if np.corrcoef(a, b)[0, 1] < .45:
            return None
        k, base = np.polyfit(a, b, 1)
        residual = z - (level * k + base)
        med = np.median(residual[use])
        limit = max(4 * np.median(np.abs(residual[use] - med)), .0005)
        use = use & (np.abs(residual - med) <= limit)
    return m_to_mm(residual)


def name(pair):
    return str(pair[0]) if pair[0] in (pair[1], "髪 " + str(pair[1])) else " / ".join(map(str, pair))


def matching_gray(board, tile, normals, hit):
    """Desk と同じ照明モデルをコマ全体で推定する。拡大しても係数を変えない。"""
    if "gray" not in tile or "normal" not in tile:
        return None
    gray = tile["gray"].mean(2)
    normal = tile["normal"].astype(float) / 127.5 - 1
    on = maps.solid(tile["gray"]) & maps.solid(tile["normal"]) & (np.linalg.norm(normal, axis=2) > .75)
    if on.sum() < 64 or gray[on].std() < 2:
        return None
    X = board._tone(unit(normal[on]))
    y = gray[on]
    weights = np.ones_like(y)
    for _ in range(4):
        coeff, _, rank, _ = np.linalg.lstsq(X * weights[:, None], y * weights, rcond=1e-4)
        if rank < X.shape[1]:
            return None
        residual = np.minimum(y - X @ coeff, 0)
        weights = 1 / (1 + (residual / 12) ** 2)
    gray3d = np.full(hit.shape, np.median(gray[:4]))
    gray3d[hit] = board._tone(normals[hit]) @ coeff
    return np.repeat(np.clip(gray3d, 0, 255).astype(np.uint8)[..., None], 3, 2)


def regions(board, sheet, i, mode):
    """既存の3通りの凡例を、参考色・3D部品番号・骨・高さの組にする。"""
    if mode == "hair" and sheet in board.art_.marks:
        from .hair.desk import region
        legend = board.art_.ref(sheet).get("legend", {})
        start = len(board.bald["names"])
        groups = {}
        for j, piece in enumerate(board.hair.pieces, start):
            key = region(piece)
            if key in legend:
                groups.setdefault(key, dict(color=[legend[key]], ids=[]))["ids"].append(j)
        return groups
    meta = board.cams(sheet)
    groups = meta.get("inspect_regions", {}).get(mode, meta.get("regions", {}) if mode != "sew" else {})
    path = board.folder / "parts.json"
    if not groups and path.exists() and mode != "sew":
        from .spec import read_design
        for spec in read_design(board.folder, "parts").values():
            if Path(spec.get("sheet", "")).stem == sheet:
                groups = spec.get("regions") or {}
                break
    return {k: v for k, v in groups.items() if "views" not in v or i in v["views"]}


def compare_regions(board, groups, ids, faces, colors, valid, height):
    """色だけ・部品だけの所は外形差に残し、両方が一致した内部で起伏を測る。"""
    image = np.zeros_like(colors)
    image[ids >= 0] = (88, 96, 111)
    common = np.zeros_like(valid)
    rows = {}
    for key, spec in groups.items():
        prefix = tuple(spec.get("parts", spec.get("part", [])))
        indexes = spec.get("ids", [j for j, pair in enumerate(board.shot.names)
                                  if any(str(s).startswith(prefix) for s in pair)])
        model = np.isin(ids, indexes)
        if spec.get("bones"):
            bones = tuple(spec["bones"])
            picked = np.zeros(len(board.shot.V), bool)
            offset = 0
            for n, p in board.parts:
                if n == "Face.Skin":
                    weights = sum((w for k, w in p.W.items() if k.startswith(bones)), np.zeros(len(p.V)))
                    picked[offset:offset + len(p.V)] = weights > .5
                offset += len(p.V)
            chosen = picked[board.shot.T].all(1)
            model[faces >= 0] |= chosen[faces[faces >= 0]]
        area = valid.copy()
        if "z" in spec:
            lo, hi = spec["z"]
            area &= (height >= lo) & (height <= hi)
        palette = [list(bytes.fromhex(c.lstrip("#"))) for c in spec["color"]]
        art = np.zeros_like(valid)
        for col in palette:
            values = np.array(col)
            art |= cv2.inRange(colors, np.maximum(values - 47, 0).astype(np.uint8),
                              np.minimum(values + 47, 255).astype(np.uint8)) > 0
        art &= area
        model &= area
        image[model] = palette[0]
        common |= art & model
        union = int((art | model).sum())
        rows[key] = dict(iou=round(float((art & model).sum()) / union, 3) if union > 80 else None,
                         絵だけpx=int((art & ~model).sum()), 立体だけpx=int((model & ~art).sum()))
    return image, common, rows


def candidates(ids, faces, names, mask, angle, dz, tone, cut, zoom, aspect):
    """同じ部品内でつながった領域を抽出。重心が穴に落ちないよう最寄りの実画素を返す。"""
    out = []
    h, w = ids.shape
    hot = mask & (angle >= ANGLE) & ((np.abs(dz) >= cut) | (tone >= GRAY))
    minimum = max(10, round(w * h * .00015))
    labels, counts = np.unique(ids[hot], return_counts=True)
    for j in labels[counts >= minimum]:
        yy, xx = np.where(hot & (ids == j))
        x0, y0 = xx.min(), yy.min()
        piece = np.zeros((yy.max() - y0 + 1, xx.max() - x0 + 1), np.uint8)
        piece[yy - y0, xx - x0] = 1
        _, cc, stats, centers = cv2.connectedComponentsWithStats(piece)
        for k in 1 + np.flatnonzero(stats[1:, 4] >= minimum):
            u, v = np.where(cc == k)
            idx = np.argmin((u - centers[k, 1]) ** 2 + (v - centers[k, 0]) ** 2)
            Y, X = u + y0, v + x0
            x, y = int(X[idx]), int(Y[idx])
            at = [zoom[0] + (x + .5 - w / 2) / h * zoom[2] / aspect,
                  zoom[1] + ((y + .5) / h - .5) * zoom[2]]
            mid = lambda a: round(float(np.median(a[Y, X])), 1)
            out.append(dict(部品=name(names[j]), at=np.round(at, 5).tolist(), xy=[x, y],
                            面積px=len(Y), 法線差度=mid(angle), 相対深度差mm=mid(dz), 明暗差=mid(tone),
                            _faces=set(map(int, faces[Y, X]))))
    return sorted(out, key=lambda r: -r["面積px"])[:6]


def link_views(rows):
    """同じ三角形がほかの方向の候補にも含まれるときだけ関連付ける。"""
    for a in rows:
        for r in a["候補"]:
            r["同じ面の向き"] = [b["view"] for b in rows if b is not a and
                               (a["yaw"], a["pitch"]) != (b["yaw"], b["pitch"]) and
                               any(r["_faces"] & s["_faces"] for s in b["候補"])]
    for a in rows:
        for r in a["候補"]:
            del r["_faces"]


def paint(base, value, mask, scale):
    a = np.clip(np.abs(value) / scale, 0, 1)[..., None] * mask[..., None]
    color = np.where((value < 0)[..., None], BLUE, RED)
    return ((base * .45 + 132) * (1 - a) + a * color).astype(np.uint8)


def inspect(board, sheet, i, tile, size, zoom, mode, part):
    a, c = board.panel(sheet, i)
    aspect = a.shape[1] / a.shape[0]
    w, h = size
    span = c["h"] * zoom[2]
    center = (c["o"] + c["r"] * (zoom[0] - .5) * c["h"] * aspect
              + c["u"] * (.5 - zoom[1]) * c["h"])
    ids, normals, z, faces = board.shot.surface(dict(c, o=center, h=span), size, board.fix)
    hit = ids >= 0
    aligned = maps.alignment(tile)
    hold = [v + "なし" if k not in tile else v + "の位置" for k, v in maps.KINDS.items()
            if k not in tile or not aligned[k]["aligned"]]
    blank = np.zeros_like(normals, np.uint8)
    pics, masks, field = crop(tile, size, zoom)
    ref = [pics.get(k, blank) for k in (None, *maps.KINDS)]
    _, gray, normal, depth, parts = ref
    common = hit & field
    for k in (None, *maps.KINDS):
        common &= masks.get(k, False)
    # 部品境界・色分けの境界で隣の面を拾わない。
    kernel = np.ones((3, 3), np.uint8)
    inner = cv2.erode(common.astype(np.uint8), kernel) > 0
    inner &= cv2.morphologyEx(ids.astype(np.float32), cv2.MORPH_GRADIENT, kernel) == 0
    inner &= cv2.morphologyEx(parts, cv2.MORPH_GRADIENT, kernel).max(2) < 48
    smooth = lambda x: cv2.GaussianBlur(x.astype(np.float32), (0, 0), 1.)
    N = unit(smooth(normals))
    target = unit(smooth(normal.astype(float) / 127.5 - 1))
    angle = np.degrees(np.arccos(np.clip((N * target).sum(2), -1, 1)))
    dz = depth_error(depth.mean(2), z, inner)
    if dz is None:
        if "depth" in tile: hold.append("深度の対応不足")
        dz = np.zeros_like(z)
    clay = board.draw(sheet, i, size, zoom, "clay")
    toon = board.draw(sheet, i, size, zoom, "toon")
    lit = matching_gray(board, tile, N, hit)
    if lit is None:
        if "gray" in tile and "normal" in tile: hold.append("照明の推定不足")
        lit = clay
    tone = np.abs(smooth(gray.mean(2)) - smooth(lit.mean(2)))
    groups = regions(board, sheet, i, mode) if "parts" in tile else {}
    # 胴・肩などの高さ指定は水平カメラでのスクリーン高さ。
    rows = (.5 - (np.arange(h) + .5) / h)[:, None]
    height = center[2] + rows * span * c["u"][2] + z * c["n"][2]
    seg, paired, measured = compare_regions(board, groups, ids, faces, parts, field, height)
    scope = inner.copy()
    if mode == "sew":
        selected = [j for j, (n, _) in enumerate(board.shot.names)
                    if n in board.made and (not part or n == part)]
        scope &= np.isin(ids, selected)
    elif mode == "hair":
        scope &= ids >= len(board.bald["names"])
    if groups:
        scope &= paired
    else:
        for j in np.unique(ids[scope]):
            seg[ids == j] = (np.array([71, 107, 137]) * (int(j) + 1) % 180 + 60)
    if not scope.any(): hold.append("照合できる部品内部なし")
    cut = max(2., m_to_mm(span) * .012)
    todo = [] if hold else candidates(ids, faces, board.shot.names, scope, angle, dz, tone, cut, zoom, aspect)
    union = (masks[None] | hit) & field
    outer = float((masks[None] & hit & field).sum() / max(union.sum(), 1))
    row = dict(view=i, yaw=c["yaw"], pitch=c.get("pitch", 0), REF=aligned, 保留=hold,
               部品対応="凡例" if groups else "3Dの可視部品のみ・対応は要目視",
               外形IoU=round(outer, 4), 部位=measured, 内部px=int(scope.sum()), 深度目安mm=round(cut, 2), 候補=todo)
    if scope.any():
        row.update(法線差中央値度=round(float(np.median(angle[scope])), 1),
                   明暗差中央値=round(float(np.median(tone[scope])), 1))
    models = [toon, lit, relief.normal(hit, N),
              relief.depth(hit, z) if hit.any() else blank, seg]
    outline = (toon * .55 + 108).astype(np.uint8)
    outline[masks[None] & ~hit & field] = BLUE
    outline[~masks[None] & hit & field] = RED
    marked = clay.copy()
    used = []
    for j, r in enumerate(todo, 1):
        point = tuple(r["xy"])
        options = ((point[0]+dx, point[1]+dy) for radius in (0, 19, 38, 57)
                   for dx, dy in ((radius, 0), (-radius, 0), (0, radius), (0, -radius),
                                  (radius, radius), (-radius, radius), (radius, -radius), (-radius, -radius)))
        x, y = next(((x, y) for x, y in options if 9 <= x < w-9 and 9 <= y < h-9
                     and all((x-u)**2 + (y-v)**2 >= 18**2 for u, v in used)), point)
        used.append((x, y))
        cv2.line(marked, point, (x, y), GOLD, 2, cv2.LINE_AA)
        cv2.circle(marked, (x, y), 8, GOLD, -1, cv2.LINE_AA)
        cv2.putText(marked, str(j), (x - 4, y + 4), cv2.FONT_HERSHEY_SIMPLEX, .35, (24, 31, 45), 1, cv2.LINE_AA)
    diff = [outline, paint(clay, tone, inner, 64), paint(clay, angle, inner, 50),
            paint(clay, dz, inner, 2 * cut), marked]
    return row, [ref, models, diff]


def chart(row, grid, size):
    from .flow import text
    w, h = size
    width = 62 + 5 * (w + 4)
    sheet = np.full((3 * (h + 4) + 88, width, 3), 247, np.uint8)
    sheet[:36] = (32, 45, 66)
    title = f"#{row['view']}    {row['yaw']:g}°   /   {row['pitch']:g}°"
    status = "保留   " + "・".join(row["保留"]) if row["保留"] else f"確認候補  {len(row['候補'])} 件    {row['部品対応']}"
    labels = [(12, 6, 16, title, "white"), (190, 7, 14, status, "#ffd18d" if row["保留"] else "white")]
    ink = "#263b57"
    for k, title in enumerate(("カラー", "無地・明暗", "法線", "相対深度", "部品・確認箇所")):
        labels.append((62 + (w + 4) * k, 40, 14, title, ink))
    for j, title in enumerate(("設定画", "3D", "差")):
        y = 64 + j * (h + 4)
        labels.append((7, y + h // 2 - 10, 14, title, ink))
        for k, pic in enumerate(grid[j]):
            x = 62 + k * (w + 4)
            sheet[y:y+h, x:x+w] = pic
    labels.append((62, len(sheet) - 24, 13, "外形・深度    赤  3Dが余る／手前    青  足りない／奥       明暗・法線    赤ほど差が大きい       番号はJSONの候補順", ink))
    return text(sheet, labels)


def report(board, sheet, q, mode="see"):
    start = time.perf_counter()
    if sheet not in board.sheets: raise ValueError(f"シートがありません {sheet}")
    meta = board.cams(sheet)
    n = len(meta["cams"])
    views = list(dict.fromkeys(q.get("views") or range(n)))
    if not views or any(i < 0 or i >= n for i in views):
        raise ValueError(f"向きは0から{n - 1}で指定してください")
    size = tuple(q.get("size") or (320, 320))
    zoom = tuple(q.get("zoom") or (.5, .5, 1.))
    if len(zoom) != 3 or not np.isfinite(zoom).all() or zoom[2] <= 0 or min(size) < 144:
        raise ValueError("拡大は横,縦,正の広さ、各枠の幅と高さは144px以上で指定してください")
    out = Path(q.get("out") or board.folder / "parts" / f"{sheet}_{mode}_inspect.png")
    if out.suffix.lower() != ".png": raise ValueError("--out は .png で指定してください")
    file = board.sheets[sheet].with_suffix(".png")
    if out.resolve().is_relative_to((board.folder / "design").resolve()):
        raise ValueError("参考シートは上書きできません")
    data = out.with_suffix(".json")
    if data.exists():
        old = json.loads(data.read_text("utf8"))
        if not isinstance(old, dict) or not {"向き", "記録", "絵"} <= old.keys():
            raise ValueError(f"別のJSONがあります。--out の名前を変更してください {data}")
    tiles = maps.panels(file, meta, views, 512)
    rows, charts = [], []
    for i in views:
        row, grid = inspect(board, sheet, i, tiles.pop(i), size, zoom, mode, q.get("part"))
        rows.append(row)
        charts.append(chart(row, grid, size))
    link_views(rows)
    out.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(np.concatenate(charts)).save(out)
    result = dict(sheet=sheet, mode=mode, size=size, zoom=zoom, checked=False, quality="未確認",
                  絵=str(out), 記録=str(data), 向き=rows, 秒=round(time.perf_counter() - start, 2))
    data.write_text(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False), "utf8")
    return result

