# Copyright (c) 2026 Lida
"""watch の同一方向の3コマで移動を補償し、中間だけに出る局所的な明暗変化を探す。"""
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from .diagnostic import write


def match(mid, side, mask):
    """中間の画素を前後へ追跡する。画面外、往復1.5px超、マスク外は除く。"""
    flow = lambda a, b: cv2.calcOpticalFlowFarneback(a, b, None, .5, 4, 19, 4, 5, 1.2, 0)
    f, back = flow(mid, side), flow(side, mid)
    h, w = mid.shape
    y, x = np.indices(mid.shape, dtype=np.float32)
    u, v = x + f[..., 0], y + f[..., 1]
    def remap(a): return cv2.remap(a, u, v, cv2.INTER_LINEAR)
    valid = (u >= 1) & (u < w-2) & (v >= 1) & (v < h-2)
    valid &= np.linalg.norm(f + remap(back), axis=2) <= 1.5
    if mask: valid &= remap((side > 0).astype(np.float32)) > .99
    return remap(side).astype(float), valid


def transient(images, masked=False):
    a, b, c = [cv2.cvtColor(im, cv2.COLOR_RGB2GRAY) for im in images]
    p, vp = match(b, a, masked)
    q, vq = match(b, c, masked)
    # 前後とも静止した無地では、中央だけに現れる点がフローを引っ張る。
    # 周囲も含めて前後が一致した所だけ、同じ座標を基準に戻す。
    still = cv2.dilate(cv2.absdiff(a, c), np.ones((11, 11), np.uint8)) <= 1
    if masked: still &= (a > 0) & (c > 0)
    p[still], q[still] = a[still], c[still]
    vp |= still
    vq |= still
    good = vp & vq
    if masked: good &= b > 0
    good = cv2.erode(good.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
    d = b - (p + q)*.5
    if good.sum() < 64: return np.zeros_like(good), dict(保留="追える画素が不足", 有効px=int(good.sum()))
    global_change = float(np.median(d[good]))
    hot = good & (np.abs(p-q) < 16) & (np.abs(d-global_change) >= 24)
    _, labels, boxes, _ = cv2.connectedComponentsWithStats(hot.astype(np.uint8))
    selected = [int(k) for k in np.argsort(-boxes[:, 4]) if k and boxes[k, 4] >= 6]
    hit = np.isin(labels, selected)
    return hit, dict(有効px=int(good.sum()), 候補px=int(hit.sum()), 全体明暗差=round(global_change, 2),
                     領域xywh=[boxes[k, :4].tolist() for k in selected[:12]])


def run(a):
    source = Path(a.camera)
    data = json.loads(source.read_text("utf8"))
    image = Path(data["image"])
    if not image.is_file(): image = source.with_suffix(".png")
    with Image.open(image) as im: canvas = np.asarray(im.convert("RGB")).copy()
    if list(canvas.shape[1::-1]) != data["size"]: raise ValueError("watchの図とカメラ記録の寸法が異なります")
    rows = {}
    for p in data["panels"]:
        if p["kind"] == "model": rows.setdefault(p["row"], []).append(p)
    reports = []
    marked = canvas.copy()
    for row in rows.values():
        row.sort(key=lambda p: p["col"])
        row = [p for j, p in enumerate(row) if not j or p["frame"] != row[j-1]["frame"]]
        for left, mid, right in zip(row, row[1:], row[2:]):
            group = (left, mid, right)
            f = [p["frame"] for p in group]
            record = dict(frames=f, yaw=mid["yaw"], pitch=mid["pitch"], only=mid.get("only"))
            reports.append(record)
            if f != [f[1]-1, f[1], f[1]+1]:
                record["保留"] = "連続3コマを指定してください"
                continue
            if any(p.get(k) != mid.get(k) for p in group for k in ("yaw","pitch","only","look")):
                record["保留"] = "対象または撮影条件の変更"
                continue
            pics = []
            for p in group:
                x0, y0, x1, y1 = p["rect"]
                pics.append(canvas[y0:y1, x0:x1])
            if not all(pic.shape == pics[0].shape and pic.size for pic in pics):
                raise ValueError("watchのパネル範囲を確認してください")
            hit, result = transient(pics, bool(mid.get("only")))
            record.update(result)
            x0, y0, x1, y1 = mid["rect"]
            part = marked[y0:y1, x0:x1]
            part[hit] = (250, 62, 30)
            for x, y, w, h in result.get("領域xywh", []):
                cv2.rectangle(part, (x-2,y-2), (x+w+1,y+h+1), (255,175,25), 1)
    if not reports: raise ValueError("同じ向きで3コマ以上のwatch図が必要です")
    out = a.out or source.with_name(source.stem+"_flicker.png")
    return write(source.parent, out, "flicker", marked, 入力=str(source), 比較=reports)

