# Copyright (c) 2026 Lida
"""python -m halo deco <作品> の中身"""
import copy
import json
from pathlib import Path
import numpy as np
from . import data, make, ops, spread, view

WORN = ("guide", "ruler", "gray", "normal", "depth")      # 人物に付けたときだけの見え方（see.Board・edit.Desk の show）


def table(doc):
    out = []
    for q in doc["飾り"]:
        r = dict(名=q["名"], 種類=q["種類"], 付く所=q.get("付ける", {}).get("骨"))
        if q["種類"] == "翼": from .wing import feathers; F = feathers(q); G = {}; [G.setdefault(f["名"].rsplit(" ", 1)[0], []).append(f["名"]) for f in F]; r.update(羽根={k: f"1〜{len(v)}" for k, v in G.items()}, 直し=len(q.get("直し", ())), 開き={z.get("名", z["値"]): z["値"] for z in q.get("開閉", ())}, 見本の所=[m["所"] for m in q["見本"]])
        if q["種類"] == "羽飾り": r["羽根"] = f"1〜{len(q['羽根'])}"
        if q["種類"] == "金具": r["鎖"] = len(q.get("鎖", ()))
        out.append(r)
    return out


def solid(p):
    """部品1つの検査 → 不具合の一覧"""
    w = np.asarray(p.weld) if getattr(p, "weld", None) is not None else np.arange(len(p.V)); T = w[np.asarray(p.T)]; T = T[(T[:, 0] != T[:, 1]) & (T[:, 1] != T[:, 2]) & (T[:, 2] != T[:, 0])]; _, n = np.unique(np.sort(np.r_[T[:, [0, 1]], T[:, [1, 2]], T[:, [2, 0]]], 1), axis=0, return_counts=True); bad = []
    if (n % 2).any(): bad.append(f"開いた辺 {int((n % 2).sum())}")
    if not (np.isfinite(p.V).all() and np.isfinite(p.N).all()): bad.append("値が壊れた点")
    return bad


def _parts(doc, folder, only=None): return [p for q in doc["飾り"] if not q.get("隠す") and (not only or q["名"] in only) for p in make.parts(q, folder=folder)]


def _opened(doc, P, a):
    if not a: return P
    for q in doc["飾り"]:
        if q["種類"] != "翼": continue
        J = spread.joints(q)
        for i, p in enumerate(P):
            if not p.name.startswith(q["名"] + "."): continue
            W = spread.weights(q, p.at, p.arm, J["names"]); s = "左" if p.name[-1] == "L" else "右"; o = copy.copy(p); o.V = spread.moved(q, p.V, W, a, s); o.N = (spread.moved(q, p.V + p.N * 1e-3, W, a, s) - o.V) / 1e-3; P[i] = o
    return P


def run(folder, do=(), undo=0, list=False, see=None, views=None, zoom=None, mode="side", size=700, only=None, open=0., worn=False, pick=None, check=False, one_side=False, out=None, lines=None):
    if str(folder).endswith(".json") and Path(folder).name != "deco.json" and Path(folder).name != "project.json":      # 物に載せた彫り飾り
        from . import prop
        return prop.run(folder, do, undo, list, views, mode, min(size, 900), only, check, out)
    path = data.edit_path(folder)
    folder = path.parent
    r = {}
    if lines and mode != "inspect": raise ValueError("--line には --mode inspect を指定してください")
    if mode == "inspect":
        from .. import line_compare
        if not see or worn: raise ValueError("飾り単体の --mode inspect には --see を指定し、--worn を外してください")
        groups = line_compare.parse(lines)
    elif see:
        preview = view.Preview(folder, out or folder / "check" / "deco.png")
    edit = data.Edit(path, undo) if do or undo else None
    if undo: r["戻した"] = edit.count
    doc = edit.doc if edit else data.load(folder)
    sheet = see or "whole3"; v = views or [0]; z = tuple(zoom or (.5, .5, 1.)); done = []
    for op in do:
        if "つかむ" in op: L = view.Look(folder, _parts(doc, folder, only)); c = json.loads((folder / "design" / f"{sheet}.json").read_text("utf8"))["cams"][v[0]]; op = ops.drag(doc, L, c, op, z, one_side)
        doc, said = ops.apply(doc, op); done.append(dict(した=said, 命令=op))
    if done:
        data.validate(doc)
        for old, q in zip(edit.doc["飾り"], doc["飾り"]):
            if q != old:
                make.parts(q, folder=folder)
        r["直した"] = done
    if list: r["飾り"] = table(doc)
    if pick: L = view.Look(folder, _parts(doc, folder, only)); c = json.loads((folder / "design" / f"{sheet}.json").read_text("utf8"))["cams"][v[0]]; g = L.pick(c, *pick, z); r["そこにある物"] = g and dict(部品=g["部品"], 羽根=g["羽根"], 点mm=np.round(g["点"]).astype(int).tolist())
    if mode in WORN and not worn: raise ValueError(f"--mode {mode} は --worn と一緒に使います")
    if see and mode in WORN[2:] and not (folder / "design" / f"{see}_{mode}.png").exists(): raise ValueError(f"シート {see} には {mode} の絵がありません（{see}_{mode}.png）。ある物：" + "、".join(sorted(x.stem[:-len(mode) - 1] for x in (folder / "design").glob(f"*_{mode}.png"))))
    if worn and mode == "kinds": raise ValueError("--worn では、kinds の代わりに gray・normal・depth を1つずつ選びます")
    if edit:
        edit.commit(doc if done else None)
    if mode == "inspect":
        parts = _opened(doc, _parts(doc, folder, only), open)
        o = Path(out or folder / "check" / f"{sheet}_lines.png")
        r.update(line_compare.deco(folder, parts, sheet, v, z, size, groups, o))
    elif see:
        if worn:
            from PIL import Image; from .desk import DecoDesk
            d = DecoDesk(folder); d.open(sheet, open); R = []; q2 = (size, size)
            for i in v:
                if mode in ("side", "clay"): a = d.art(sheet, i, q2, z)[..., :3]; m = d.draw(sheet, i, q2, z, "clay" if mode == "clay" else "toon")[..., :3]; R.append(np.concatenate([a, m, (a * .5 + m * .5).astype(np.uint8)], 1))
                else: R.append(np.asarray(d.show(sheet, i, mode, q2, z))[..., :3])
            r["図"] = preview.save(Image.fromarray(np.concatenate(R, 0)))
        else:
            parts = _opened(doc, _parts(doc, folder, only), open)
            r["図"] = view.sheet(folder, parts, sheet, v, preview, mode, size, z)
    if check:
        from .desk import DecoDesk; from .check import pierce
        bad = {p.name: b for p in _parts(doc, folder, only) if (b := solid(p))}; DecoDesk.hair = False; d = DecoDesk(folder); d.ready("body8" if "body8" in d.sheets else sheet); D, P, _ = d.shot.pose; hit = [x for q in doc["飾り"] if q["種類"] == "翼" for x in pierce(d.shot.b, q, D, P)]; r["検査"] = dict(形の不具合=bad, 羽の刺さり=hit, 合格=not bad and not hit, 見ていない所="羽根どうしの重なり・髪との当たり・腕を動かした姿勢。図で確かめる")
    return r or dict(飾り=table(doc))
