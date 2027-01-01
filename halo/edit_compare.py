# Copyright (c) 2026 Lida
"""同じカメラと参考画で編集の効果を確かめる。保存は診断が終わってから。"""
import json
from pathlib import Path

import numpy as np

from . import diagnostic, inspect_maps as cv, maps
from .core.coords import m_to_mm
from .spec import validate_edits


def candidate(args):
    file, idx, num = args.candidate
    data = json.loads(Path(file).read_text("utf8"))
    i, j = int(idx), int(num)
    if data.get("sheet") != args.compare or data.get("mode") not in ("see", "sew"):
        raise ValueError("同じシートの see または sew の検査結果を指定してください。髪の束は hair で編集します")
    row = next((r for r in data["向き"] if r["view"] == i), None)
    if not row or row.get("保留") or not 1 <= j <= len(row["候補"]):
        raise ValueError("指定した向きにその番号の候補がありません")
    return i, row["候補"][j-1]


def verify(board, sheet, i, item):
    """候補が古くなっていないか、今のカメラで正確に1本だけ当てる。"""
    a, c = board.panel(sheet, i)
    x, y = item["at"]
    o = c["o"] + c["h"] * ((x-.5) * a.shape[1]/len(a) * c["r"] + (.5-y) * c["u"])
    j = board.shot.surface(dict(c, o=o), (1, 1), board.fix)[0][0, 0]
    visible = board.shot.names[j] if j >= 0 else None
    v, picked, _ = board.spot(sheet, i, item["at"])
    if not visible or cv.name(visible) != item["部品"] or visible[0] != picked:
        raise ValueError(f"候補 {item['部品']} と現在の可視面 {visible} またはつかむ部品 {picked} が違います。再検査してください")
    return picked


def compare(a, ops):
    from .edit import Desk
    from .sew.desk import Sewing
    sheet = a.compare
    focus = candidate(a) if a.candidate else None
    if focus:
        i, item = focus
        if a.clear or a.undo or len(ops) > 1 or any("at" in op or "view" in op or op.get("op") == "follow" for op in ops):
            raise ValueError("候補は位置指定なしの操作1つに使えます")
        ops = [dict(op, at=item["at"], view=[sheet, i]) for op in ops]
    validate_edits(ops, allow_cli=True)
    board = Sewing(a.project)
    if sheet not in board.sheets: raise ValueError(f"シートがありません {sheet}")
    meta = board.cams(sheet)
    count = len(meta["cams"])
    views = list(dict.fromkeys(map(int, a.views.split(",")))) if a.views else ([focus[0]] if focus else list(range(count)))
    if not views or min(views) < 0 or max(views) >= count:
        raise ValueError("比較する向きが範囲外です")
    zoom = tuple(map(float, a.zoom.split(","))) if a.zoom else (.5, .5, 1.)
    if len(zoom) != 3 or not np.isfinite(zoom).all() or zoom[2] <= 0:
        raise ValueError("拡大は横,縦,正の広さを指定してください")
    if focus:
        picked = verify(board, sheet, *focus)
        if focus[0] not in views: views.insert(0, focus[0])
        for op in ops:
            if op.get("parts") and op["parts"] != [picked]:
                raise ValueError("候補と操作の部品指定が違います")
            op["parts"] = [picked]
    tiles = maps.panels(board.sheets[sheet].with_suffix(".png"), meta, views, 512)
    size = (320, 320)
    def snap(i):
        z = (*focus[1]["at"], .28) if focus and i == focus[0] and not a.zoom else zoom
        _, cam = board.panel(sheet, i)
        row, (ref, model, diff) = cv.inspect(board, sheet, i, tiles[i], size, z, "see", None)
        row.pop("候補")
        row.update(zoom=z, 中心=cam["o"].tolist(), 高さm=cam["h"])
        return row, ref[0], model[0], board.draw(sheet, i, size, z, "clay"), diff[0]

    before = {i: snap(i) for i in views}
    vertices = {n: p.V.copy() for n, p in board.parts}
    done = []
    if a.clear:
        board.ops.clear()
        board._all()
    for _ in range(a.undo): board.undo()
    for op in ops:
        q = dict(op)
        kind = q.pop("op")
        # Sewing.do は布専用で座標がcm。edit の入力はコマの割合なので Desk で解釈する。
        done.append(board.follow(q.pop("views"), **q) if kind == "follow" else Desk.do(board, kind, **q))
    charts, rows = [], []
    moved = {}
    for n, p in board.parts:
        distance = m_to_mm(np.linalg.norm(p.V - vertices[n], axis=1))
        mask = distance > .0001
        if mask.any():
            moved[n] = dict(点数=int(mask.sum()), 最大mm=round(float(distance.max()), 4),
                            範囲m=np.round([p.V[mask].min(0), p.V[mask].max(0)], 5).tolist())
    for i in views:
        first, art, old, clay, outline = before[i]
        last, _, new, clay2, outline2 = snap(i)
        if first["中心"] != last["中心"] or first["高さm"] != last["高さm"]:
            raise RuntimeError("カメラが変わったため比較を中止しました")
        delta = np.max(np.abs(new.astype(np.int16) - old), 2)
        changed = int((delta > 1).sum())
        diff = (old * .35 + 145).astype(np.uint8)
        diff[delta > 1] = [230, 77, 52]
        rows.append(dict(view=i, 前=first, 後=last, 変化px=changed))
        hold = "・".join(dict.fromkeys(first["保留"] + last["保留"]))
        note = f"外形IoU  {first['外形IoU']:.4f} → {last['外形IoU']:.4f}     画素差 {changed} px     動いた頂点 {sum(v['点数'] for v in moved.values())} 点"
        if hold: note += "      参考値・保留    " + hold
        charts.append(diagnostic.strip(f"{sheet}   #{i}   {first['yaw']:g}°    同一カメラ",
                      ["設定画", "編集前", "編集後", "変化した画素"],
                      [art, old, new, diff], note))
        charts.append(diagnostic.strip("無地と外形", ["無地・前", "無地・後", "外形・前", "外形・後"],
                      [clay, clay2, outline, outline2], "赤は3Dの余り、青は不足。上段の画素差は陰影の変化も含む。実際に動いた点の範囲はJSONに記録。"))
    path = a.out or board.folder / "parts" / f"{sheet}_edit.png"
    save = not a.preview and bool(ops or a.clear or a.undo)
    result = diagnostic.write(board.folder, path, "edit", np.concatenate(charts), sheet=sheet,
                              向き=rows, 直した=done, 頂点変位=moved, 操作数=len(board.ops), 試行=bool(a.preview))
    if save: board.save()
    return dict(result, 保存=save)

