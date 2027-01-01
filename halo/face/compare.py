# Copyright (c) 2026 Lida
"""review の5方向×5段階。画面内の28点の部位差を測り、読みが曖昧なら保留する。"""
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from .. import diagnostic, likeness
from . import net

ANGLES = (0, 45, -45, 90, -90)
LEVELS = (0, 25, 50, 75, 100)
GROUPS = {k: list(likeness.G[k]) for k in ("右目", "左目", "右まゆ", "左まゆ", "口")}
PX = 360


def references(path, names, out):
    if net.weights() is None:
        raise ValueError("表情の照合には既存の顔目印モデルが必要です。通常の review は --inspect を外して実行できます")
    if not path: return None
    source = Path(path)
    if source.is_dir():
        if out.resolve() == source.resolve():
            raise ValueError("比較元と別の --out フォルダを指定してください")
        for n in names:
            f = source / f"{n}_toon.png"
            if not f.is_file(): raise ValueError(f"比較元がありません {f}")
        return source
    config = json.loads(source.read_text("utf8"))
    if not isinstance(config, list): raise ValueError("表情設定画は配列で指定してください")
    result = {}
    for row in config:
        key = row["expression"], row["yaw"], row["percent"]
        path = source.parent / row["image"]
        box = row["face"]
        if key[1] not in ANGLES or key[2] not in LEVELS or key in result:
            raise ValueError(f"向き・強さが無効か重複しています {key}")
        if len(box) != 4 or box[0] >= box[2] or box[1] >= box[3] or not path.is_file():
            raise ValueError(f"顔の枠か画像を確認してください {path}")
        if path.resolve() in {(out / f"{n}_{s}.png").resolve() for n in names for s in ("clay", "toon", "inspect")}:
            raise ValueError("設定画と別の --out を指定してください")
        result[key] = path, box
    if not set(names) <= {k[0] for k in result}: raise ValueError("比較する表情の設定画がありません")
    return result


def read_grid(path):
    """顔枠をずらした3回の読みを一括処理。真横は奥の目の誤検出を避けて作図のみ。"""
    with Image.open(path) as source:
        if source.width != source.height or source.width % 5:
            raise ValueError(f"5×5の表情図を指定してください {path}")
        image = np.asarray(source.convert("RGB").resize((PX*5, PX*5)))
    boxes, origins = [], []
    for iy in range(3):
        for ix in range(5):
            x, y = ix*PX, iy*PX
            origins.append([x, y])
            for dx, dy in ((-9, 5), (0, 0), (9, -5)):
                boxes.append([x+65+dx, y+40+dy, x+295+dx, y+305+dy])
    pts = net.landmarks28(image, boxes)
    if pts is None: raise ValueError("顔目印の測定に必要なtorchまたは重みがありません")
    pts = pts.reshape(15, 3, 28, 3)
    p = pts[..., :2] - np.array(origins)[:, None, None]
    mid = np.median(p, axis=1)
    noise = np.sqrt(((p-mid[:, None])**2).sum(3).mean(1))
    return image, list(zip(mid, noise, pts[..., 2].mean(1)))


def align_art(path, box, model):
    """同じ向きの設定画を目と鼻で合わせる。表情を比べる口は位置合わせに使わない。"""
    with Image.open(path) as src: image = np.asarray(src.convert("RGB"))
    points, noise, confidence = likeness.read(image, box)
    anchors = np.arange(11, 24)
    weights = np.zeros(28)
    weights[anchors] = np.minimum(confidence[anchors], model[2][anchors])
    if weights.sum() < 5 or np.ptp(points[anchors, 0]) < 3: return None
    aligned, scale = likeness.fit(model[0], points, weights)
    if not np.isfinite(scale) or scale <= 0: return None
    return aligned, noise * scale, confidence


def measure(base, target):
    """座標・幅・縦幅は360pxのコマに換算。まゆの縦幅は傾きを含む。"""
    result = {}
    for key, idx in GROUPS.items():
        a, b = base[0][idx], target[0][idx]
        noise = max(float(x[1][idx].mean()) for x in (base, target))
        confidence = min(float(x[2][idx].min()) for x in (base, target))
        if confidence < .4 or noise > 4 or np.any(np.vstack((a,b)) < 0) or np.any(np.vstack((a,b)) >= PX):
            result[key] = dict(保留="低信頼・ばらつき・画面外")
            continue
        shift = b.mean(0) - a.mean(0)
        lengths = lambda p: np.round(np.ptp(p, axis=0), 2).tolist()
        result[key] = dict(基準幅高さpx=lengths(a), 対象幅高さpx=lengths(b),
                           右下移動px=np.round(shift, 2).tolist(),
                           形状差px=round(float(np.linalg.norm(b-a-shift, axis=1).mean()), 2),
                           読みのばらつきpx=round(noise, 2), 最低確信度=round(confidence, 2))
    return result


def analyze(folder, path, expression, refs=None):
    path = Path(path)
    img, current = read_grid(path)
    old = read_grid(refs / path.name)[1] if isinstance(refs, Path) else None
    rows, charts = [], []
    source = "中立" if refs is None else "前の出力" if old is not None else "設定画"
    for iy, yaw in enumerate(ANGLES):
        cells = []
        for ix, level in enumerate(LEVELS):
            j = iy * 5 + ix
            row = dict(yaw=yaw, percent=level)
            rows.append(row)
            cell = img[iy*PX:(iy+1)*PX, ix*PX:(ix+1)*PX].copy()
            cells.append(cell)
            if abs(yaw) == 90:
                row["保留"] = "真横は目視のみ"
                continue
            target = current[j]
            if isinstance(refs, dict):
                ref = refs.get((expression, yaw, level))
                if ref is None:
                    row["保留"] = "設定画なし"
                    continue
                row["設定画"] = str(ref[0])
                base = align_art(*ref, target)
                if base is None:
                    row["保留"] = "位置合わせ不能"
                    continue
            else:
                base = old[j] if old is not None else current[iy*5]
            row["部位"] = measure(base, target)
            for key, idx in GROUPS.items():
                if "保留" in row["部位"][key]: continue
                for index in idx:
                    p, q = (tuple(np.round(r[0][index]).astype(int)) for r in (base, target))
                    cv2.line(cell, p, q, (236, 160, 42), 1, cv2.LINE_AA)
                    cv2.circle(cell, p, 4, (230, 68, 42), 1, cv2.LINE_AA)
                    cv2.circle(cell, q, 2, (28, 128, 238), -1, cv2.LINE_AA)
        subtitle = "真横は奥の目を誤認しやすいため目視のみ" if abs(yaw) == 90 else "赤い輪は基準、青い点は今回。測れない部位には点を付けない。"
        charts.append(diagnostic.strip(f"{expression}    {yaw:+d}°    基準  {source}",
                      [f"{v}%" for v in LEVELS], cells, subtitle))
    result = diagnostic.write(folder, path.with_name(expression+"_inspect.png"), "expression",
                              np.concatenate(charts), 表情=expression, 基準=source, 測定=rows)
    return dict(絵=result["絵"], 記録=result["記録"], 測定部位数=sum(
        "保留" not in info for row in rows for info in row.get("部位", {}).values()))

