# Copyright (c) 2026 Lida
"""検査の図をまとめて書く。"""
import numpy as np
from ..core.geom import Tree
from .mesh import NG, EYE
from .pose import Skin, MIX
from .view import Camera, label, grid, save, standard_sheet, pair_sheet, frames, world, look_at, ortho, unit


def _tree(tp, V): o = np.cumsum([0] + [len(V[n]) for n in V]); return Tree(world(np.concatenate(list(V.values()))), np.concatenate([tp[n].part.T + k for n, k in zip(V, o)]))


def spots_sheet(cam, tp, items, state, each=2, total=54):
    """不合格と目で確認の場所の寄り。state(場所) → (点, 木, 書き添え)"""
    tiles = []
    for it in sorted(items, key=lambda i: i["result"] != NG):
        if it["result"] not in (NG, EYE): continue
        done = 0; n = 6 if it["id"] in ("M20", "M21", "M24") else each; L = it["where"]
        if it["id"] in ("M20", "M21"): K = {}; [K.setdefault(w["note"], []).append(w) for w in L]; L = [w for q in K.values() for w in q[:6 // len(K)]]       # 見える所・隠れた所・接触を、どれも必ず出す
        for w in L:
            if done >= n or len(tiles) >= total or w.get("part") not in tp: continue
            V, tree, note = state(w); im, hid, r = cam.closeup(tp, V, w, tree); w["picture"] = len(tiles); done += 1; tiles.append(label(label(im, f"{w['part']}  {w.get('note', '')} {note} 幅{r * 2000:.0f}mm" + ("  （隠れた所：手前を切って表示）" if hid else ""), 20, 12), f"{len(tiles)} [{it['result']}] {it['id']} {it['name']}"))
    return tiles


def pose_sheet(cam, tp, rig, skin, poses, px=250):
    """姿勢ごとに、曲げた関節（左側）を同じ向き・同じ大きさで"""
    rows = []
    for p in poses:
        j = next((q for q in p.joints if q.endswith(".L")), p.joints[0]); k = rig.i[j]; D, P = skin.solve(p); L = np.linalg.norm(rig.T[k] - rig.H[k]); c = world(P[k]); r = max(.8 * L, .03) if "2." in j else max(1.0 * L, .12); d = unit([.75, -.6, .25]); ms = []
        for n, t in tp.items(): ms.append((world(skin.move(t.part, D, P, p.all)), t.part.T, cam.gray, t.g))
        rows.append(label(cam.draw(ms, look_at(c + d * 2, c), ortho(2 * r, 1, .5, 4), (px, px), c, r * 2), f"{p.name} {j}"))
    return grid(rows, 8)


def face_sheet(cam, tp, rig, jobs, px=230):
    """組み合わせの表情を 50・100% で、正面・左45度・左真横から"""
    c, h = frames({n: t.part for n, t in tp.items()}, rig).get("頭", (None, None)); rows = []
    if c is None: return None
    c = c - np.array([0, 0, .3 * h]); h = h * .72
    for id, name, w, s in jobs:
        if id == "E00" or min(abs(s - .5), abs(s - 1)) > .01: continue
        V = {n: t.part.V + sum((np.asarray(t.part.keys[k]) * v * s for k, v in w.items() if k in t.part.keys), 0.) for n, t in tp.items()}; rows += [label(a, f"{id} {name} {s * 100:g}% {q[0]}", 20, 12) for a, q in zip(cam.views(tp, V, c, h, (("正面", 0, 0), ("左45度", 45, 0), ("左真横", 90, 0)), (px, px)), (("正面",), ("左45度",), ("左真横",)))]
    return grid(rows, 6) if rows else None


def check_pictures(d, tp, rig, items, tree, poses, PR, jobs, fov=18.):
    cam = Camera(fov); rest = {n: t.V for n, t in tp.items()}; memo = {}; skin = Skin({n: t.part for n, t in tp.items()}, rig) if rig is not None else None; rt = _tree(tp, rest); out = {}
    def state(w):
        k = ("p", w["pose"]) if "pose" in w else ("f", w["face"]) if "face" in w else None
        if k is None: return rest, rt, ""
        if k not in memo:
            if k[0] == "p": p = poses[k[1]]; D, P = skin.solve(p); V = {n: skin.move(t.part, D, P, p.all) for n, t in tp.items()}; nt = p.name
            else: _, nm, q, s = jobs[k[1]]; V = {n: t.part.V + sum((np.asarray(t.part.keys[a]) * v * s for a, v in q.items() if a in t.part.keys), 0.) for n, t in tp.items()}; nt = f"{nm} {s * 100:g}%"
            memo[k] = (V, _tree(tp, V), nt)
        return memo[k]
    tiles = spots_sheet(cam, tp, items, state)
    if tiles: save(d / "場所.png", grid(tiles, 3)); out["spots"] = "場所.png"
    save(d / "7方向.png", standard_sheet(cam, tp, rig)); out["views"] = "7方向.png"
    if poses and skin and skin.A: save(d / "姿勢.png", pose_sheet(cam, tp, rig, skin, poses)); out["poses"] = "姿勢.png"
    if jobs:
        f = face_sheet(cam, tp, rig, jobs)
        if f is not None: save(d / "表情.png", f); out["expressions"] = "表情.png"
    return out


def compare_pictures(d, ta, tb, rig, paint, items):
    cam = Camera(); save(d / "前後.png", pair_sheet(cam, ta, tb, rig, paint)); out = dict(views="前後.png"); V = {n: t.V for n, t in tb.items()}; t0 = _tree(tb, V); keep = {n: t for n, t in tb.items() if n in ta}; tiles = spots_sheet(cam, keep, items, lambda w: ({n: V[n] for n in keep}, t0, ""))
    if tiles: save(d / "場所.png", grid(tiles, 3)); out["spots"] = "場所.png"
    return out
