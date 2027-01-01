# Copyright (c) 2026 Lida
"""参考シートの5種類（カラー・グレースケール・法線・深度・色分け）。モデリング用の絵を作るときは、必ず同じ配置で全部そろえる（2026-12-26 Lida の指示）。
ファイル名：カラー <名前>.png、ほかは <名前>_gray.png・_normal.png・_depth.png・_parts.png。
prompts(…) が、カラーのシートを参照に付けて頼むときの文を返す。check(…) が、そろっているか・カラーと位置が合っているかを数える。"""
import json
from pathlib import Path
import numpy as np

KINDS = dict(gray="グレースケール", normal="法線", depth="深度", parts="色分け")
KEEP = "Keep the exact same panels, same positions, same scale, same silhouettes and same details pixel for pixel. Do not move, add or remove anything."
TAIL = "No text, no labels, no borders."
SAY = dict(
    gray="Convert this multi-angle sheet of the same subject into a GRAYSCALE CLAY sheet. {keep} Remove all color, texture, line art and drawn highlights: every surface is matte neutral gray clay sculpture (albedo 60% gray), lit by one soft light from the upper front, so that every volume is clearly readable by smooth shading and ambient occlusion in the gaps. Plain flat dark gray background. {tail}",
    normal="Convert this multi-angle sheet of the same subject into a CAMERA-SPACE NORMAL MAP sheet. {keep} Standard OpenGL tangent colors: surface facing the camera = RGB(128,128,255) light blue-violet, facing screen right = red/pink, facing screen left = teal/cyan, facing up = green, facing down = purple/magenta. Smooth continuous gradients over each rounded form. No line art, no shading, no lighting, no original colors. Flat RGB(128,128,255) background. {tail}",
    depth="Convert this multi-angle sheet of the same subject into a DEPTH MAP sheet. {keep} Pure grayscale linear depth in each panel: the point nearest to the camera is white, farther surfaces are progressively darker gray, background is pure black. Same depth scale in all panels. Smooth gradients, clear depth steps between overlapping parts. No line art, no lighting, no shading, no colors. {tail}",
    parts="Convert this multi-angle sheet of the same subject into a FLAT PART-COLOR SEGMENTATION sheet. {keep} Fill every part with one perfectly flat solid color, hard edges, no line art, no shading, no gradients. Use the same color for the same part in all panels: {legend}; background = black #000000. {tail}")


def prompts(legend, preset=None, **extra):
    """legend: {部品の英語名: "#RRGGBB"}。戻り値 {種類: 文}。
    preset や extra を指定すると assets/prompts/sheet_5maps.json のプリセットで柔軟に切り替える。"""
    if preset is None and not extra:
        say = "; ".join(f"{k} = {v}" for k, v in legend.items()); return {k: v.format(keep=KEEP, tail=TAIL, legend=say) for k, v in SAY.items()}
    from .prompts import render
    return render("sheet_5maps", preset=preset or "character_toon", vars={"legend": legend, **extra})["outputs"]


def path(sheet, kind): p = Path(sheet); return p.with_name(f"{p.stem}_{kind}.png")


def load(sheet, kind=None, px=None):
    from PIL import Image
    Image.MAX_IMAGE_PIXELS = None; im = Image.open(path(sheet, kind) if kind else sheet).convert("RGB"); return np.asarray(im if px is None else im.resize((px, px), Image.LANCZOS if kind != "parts" else Image.NEAREST))


def solid(a, kind=None):
    """人物の範囲。深度と色分けは黒、法線と粘土は角の色が背景"""
    import cv2
    a = a.astype(int)
    if kind in ("depth", "parts"): return cv2.morphologyEx((a.max(2) > 18).astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8)) > 0
    from .part import ground
    return ground(a.astype(np.uint8))


def box(meta, i, width, height):
    """Board.panel と同じ枠。固定カメラは正方形、自動合わせは行数で割る。"""
    n = meta["cols"]
    w = width / n
    h = w if "o" in meta["cams"][i] else height / -(-len(meta["cams"]) // n)
    x, y = i % n * w, i // n * h
    return int(x), int(y), int(x + w), int(y + h)


def panels(sheet, meta, views, px):
    """5枚を各1回だけ開き、選択枠を高さpxにそろえる。部品の色は混ぜない。"""
    from PIL import Image
    if not isinstance(meta.get("cols"), int) or meta["cols"] < 1 or not meta.get("cams"):
        raise ValueError("シートに列数 cols と各方向のカメラ cams が必要です")
    result = {i: {} for i in views}
    for kind in (None, *KINDS):
        f = path(sheet, kind) if kind else sheet
        if kind and not f.exists():
            continue
        with Image.open(f) as im:
            ratio = im.width / im.height
            if kind is None:
                base_ratio = ratio
            elif abs(ratio / base_ratio - 1) > .003:
                raise ValueError(f"{f} の縦横比がカラーと異なります")
            for i, tile in result.items():
                camera = meta["cams"][i]
                if "yaw" not in camera or ("o" in camera and not all(k in camera for k in "runh")):
                    raise ValueError(f"向き {i} のカメラ情報が不足しています")
                rect = box(meta, i, *im.size)
                if rect[3] > im.height or rect[3] <= rect[1] or rect[2] <= rect[0]:
                    raise ValueError(f"{f} の枠 {i} が画像の外です")
                crop = im.crop(rect).convert("RGB")
                width = tile[None].shape[1] if kind else round(px * crop.width / crop.height)
                tile[kind] = np.asarray(crop.resize((width, px), Image.NEAREST if kind == "parts" else Image.LANCZOS))
    return result


def alignment(tile):
    """REF 暫定条件。拡大した範囲ではなく元の枠全体で判定する。"""
    import cv2
    base = solid(tile[None])
    result = {}
    for kind in KINDS:
        if kind not in tile:
            continue
        b = solid(tile[kind], kind)
        iou = float((b & base).sum() / max((b | base).sum(), 1))
        shift = None
        if b.any() and base.any() and not b.all() and not base.all():
            delta, response = cv2.phaseCorrelate(base.astype(np.float32), b.astype(np.float32))
            if response > 0 and np.isfinite(delta).all():
                shift = float(np.hypot(*delta) / len(b))
        result[kind] = dict(iou=round(iou, 5), shift=shift,
                            aligned=iou >= .95 and shift is not None and shift <= .01)
    return result


def check(sheet, px=512):
    """各方向のカラーとの外形IoU・位置差。ずれ_mm は比較不能なら None。"""
    from .core.coords import m_to_mm
    m = json.loads(Path(sheet).with_suffix(".json").read_text("utf8"))
    tiles = panels(sheet, m, range(len(m.get("cams", []))), px)
    rows = [alignment(t) for t in tiles.values()]
    out = dict(sheet=Path(sheet).name, missing=[v for k, v in KINDS.items() if k not in rows[0]], views={})
    for q in rows[0]:
        sh = [round(m_to_mm(r[q]["shift"] * c["h"]), 1) if r[q]["shift"] is not None and c.get("h") else None
              for r, c in zip(rows, m["cams"])]
        out["views"][q] = {"重なり": [r[q]["iou"] for r in rows], "ずれ_mm": sh,
                           "ずれ_枠高比": [r[q]["shift"] for r in rows],
                           "要確認": [i for i, r in enumerate(rows) if not r[q]["aligned"]]}
    return out


def text(r):
    s = [f"{r['sheet']}：" + ("5種類そろっています" if not r["missing"] else "無い種類 " + "・".join(r["missing"]) + "（モデリングの前に、必ず全部作る）")]
    for q, v in r["views"].items():
        peak = max((x for x in v["ずれ_mm"] if x is not None), default=None)
        s.append(f"  {KINDS[q]}  外形の重なり 平均 {np.mean(v['重なり']):.3f} 最低 {min(v['重なり']):.3f}  ずれ最大 {str(peak)+'mm' if peak is not None else '未測定'}  要確認 {v.get('要確認', [])}")
    return "\n".join(s)
