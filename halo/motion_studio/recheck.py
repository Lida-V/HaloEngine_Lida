# Copyright (c) 2026 Lida
"""MP28。変えたコマと、その前後だけを検査し直す。残りは編集前の結果を使い、全編を検査した結果と一致させる。"""
from collections import deque
from copy import deepcopy

import numpy as np

from .. import film
from ..move import audit
from . import contact
from .derive import runs


def affected(surfaces, rig, before, after, mask, drives):
    """骨の行列か形の項目が変わった部品だけ。drives: 編集前後の、姿勢で働く補正"""
    ids = np.flatnonzero(mask)
    same = np.array([np.array_equal(before.D[i, ids], after.D[i, ids]) and np.array_equal(before.P[i, ids], after.P[i, ids])
                     for i in range(len(rig.names))])
    keys = {k for k in after.w if k not in before.w or not np.array_equal(
        np.broadcast_to(np.ravel(before.w[k]), (before.F,))[ids], np.broadcast_to(np.ravel(after.w[k]), (after.F,))[ids])}
    zero = np.zeros(after.F)
    keys |= {k for k in drives[0].keys() | drives[1].keys()
             if not np.array_equal(*(d.get(k, zero)[ids] for d in drives))}
    out = []
    for sf in surfaces:
        used = sf.weights is not None and np.diff(sf.weights.tocsc().indptr)[~same].any()
        if used or keys & sf.part.keys.keys():
            out.append(sf)
    return out


def windows(mask, cuts, margin=1):
    """変わり得る判定の中心コマ（カット内）"""
    wide = np.zeros(len(mask), bool)
    for a, n in cuts:
        m = mask[a:a+n]
        for x, y in runs(m):
            wide[a+max(0, x-margin):a+min(n, y+margin)] = True
    return wide


def scan(*args):
    """steps を最後まで進めた結果"""
    return drain(steps(*args))


def steps(stage, before, after, mask, events, surfaces):
    """編集前の events と、変えた所だけの再検査を合わせる。audit.scan(after) と同じ並びになる。
    1コマごとに番号を返す generator で、最後に一覧を返す。before が None なら全部の部品を調べる"""
    rig = stage.rig
    cuts = film.shot_frames(after.shots, after.fps)
    wide = windows(mask, cuts)
    def drive(p):
        return {k: np.broadcast_to(np.ravel(a), (after.F,)) for k, a in stage.base.drive(p.D).items()}
    driven = drive(after)
    use = surfaces if before is None else affected(surfaces, rig, before, after, mask, (drive(before), driven))
    names = {sf.part.name for sf in use}
    order = {sf.part.name: i for i, sf in enumerate(surfaces)}
    fresh = []
    for shot, (start, n) in zip(after.shots, cuts):
        for x, y in runs(wide[start:start+n]):
            lo, hi = start+max(0, x-1), start+min(n, y+1)       # 中心の前後1コマまで読む
            fresh += [e for e in audit.bones(rig, after.D[:, lo:hi], after.P[:, lo:hi], lo, stage.scale) if wide[e["frame"]]]
            history = [deque(maxlen=3) for _ in use]
            for f in range(lo, hi):
                M, w = audit.frame_data(stage, after, shot, f, driven)
                for sf, h in zip(use, history):
                    h.append(sf.measure(sf.vertices(M, w)))
                    fresh += [e for e in sf.events(h, f) if wide[e["frame"]]]
                yield f
    kept = [e for e in events if not wide[e["frame"]] or ("part" in e and e["part"] not in names)]
    kinds = {"collapse": 1, "stretch": 1, "vertex": 2}
    bone = {n: i for i, n in enumerate(rig.names)}
    rank = {"invalid_rotation": 0, "rotation": 1, "position": 2}
    def place(e):
        if "bone" in e:
            return e["frame"], 0, rank[e["kind"]], bone[e["bone"]]
        return e["frame"], kinds[e["kind"]], order[e["part"]], 0 if e["kind"] == "collapse" else 1
    return sorted(kept+fresh, key=place)


class Rows(list):
    """全コマの行を持ったまま、変えた所だけを順に渡す（contact.trace は前のコマを番号で引く）"""
    def __init__(self, rows, ids):
        super().__init__(rows)
        self.ids = ids

    def __iter__(self):
        return (self[i] for i in self.ids)


def soles(stage, before, after, mask, rows, old):
    """靴底と地形の距離。滑りは前のコマとの差なので、変えた区間の次のコマまで測る"""
    out = list(old)
    for a, b in runs(mask):
        lo, hi = max(0, a-1), min(after.F, b+1)
        part = contact.trace(stage, after, Rows(rows, range(lo, hi)))
        for f, pair in zip(range(lo, hi), part):
            if f > lo or lo == 0 or mask[f]:
                out[f] = pair
    return out


def task(stage, before, after, mask, events=None):
    """運搬の握り・支持・表面を、編集後の姿勢で測り直して報告を差し替える"""
    from ..move import cup_contact, retake
    p = after
    p.report = deepcopy(after.report)
    r, perf = p.report["retake"], p.report["performance"]
    held = cup_contact.measure(stage, p, stage.hand, stage.instruction)
    r["contact"] = perf["contact"] = held
    r["support"] = retake.support(stage, p)
    r["feet"] = retake.feet(stage, p, r["support"])
    if events is None:
        surfaces = [audit.Surface(v, stage.rig, stage.scale) for v in stage.base.parts.values() if len(v.T)]
        events = scan(stage, before, p, mask, before.report["retake"]["events"], surfaces)
    r["events"] = events
    bones = [e for e in r["events"] if e.get("bone")]
    c = r["checks"]
    c.update(grip=held["ok"], bones=not bones,
             support=all(x["outside_mm"] is not None and x["outside_mm"] <= 0 for x in r["support"]),
             floor=any(q["frames"] for q in r["feet"].values()) and all(
                 q["frames"] == 0 or max(abs(q["min_mm"]), abs(q["max_mm"])) <= 2 for q in r["feet"].values()))
    perf["bone_events"] = bones
    perf["ok"] = held["ok"] and not bones and all(v is not False for v in c.values())
    r["needs_review"] = bool(r["needs_review"] or r["events"] or not all(c.values()))
    return p


class Things:
    """置き物（机・道具など）の、時刻ごとの面。地面・敷石・木立は、靴底の検査と担当が違うので入れない"""
    def __init__(self, world):
        self.world, self.items = world, []
        if world is None:
            return
        parts = {p.name: p for p in world.parts}
        for o in world.objects:
            for name, a, b in o["spans"]:
                p = parts[name]
                T = p.T[(p.T >= a).all(1) & (p.T < b).all(1)]
                if len(T):
                    self.items.append((o["key"], name, T, bool(o.get("keys"))))
        self.parts = parts

    def at(self, t):
        moved = self.world.update(t) if any(m for *_, m in self.items) else {}
        for key, name, T, _ in self.items:
            yield key, np.asarray(moved.get(name, self.parts[name].V), float), T


def objects(stage, before, after, mask, surfaces):
    """編集した部品と置き物の、新しい交差。1コマごとに番号を返す generator で、最後に一覧を返す。
    元からある交差と同じ面の組は数えない"""
    from ..quality.cross import crossing
    things = Things(stage.world)
    if not things.items or not mask.any():
        return []
    def drive(p):
        return {k: np.broadcast_to(np.ravel(a), (p.F,)) for k, a in stage.base.drive(p.D).items()}
    old, new = drive(before), drive(after)
    use = affected(surfaces, stage.rig, before, after, mask, (old, new))
    cuts = film.shot_frames(after.shots, after.fps)
    found = []
    for shot, (a, n) in zip(after.shots, cuts):
        for f in np.flatnonzero(mask[a:a+n])+a:
            pose = [audit.frame_data(stage, p, {}, f, d) for p, d in ((after, new), (before, old))]
            rows = list(things.at(f/after.fps))
            for sf in use:
                v = sf.vertices(*pose[0])
                box = v[sf.tri]
                lo, hi = box.min(1), box.max(1)
                past = None
                for key, V, T in rows:
                    x = V[T].reshape(-1, 3)
                    near = np.flatnonzero((hi >= x.min(0)).all(1) & (lo <= x.max(0)).all(1))
                    if not len(near):
                        continue
                    h = crossing(v, sf.tri[near], V, T)
                    if not len(h["i"]):
                        continue
                    if past is None:
                        past = sf.vertices(*pose[1])
                    g = crossing(past, sf.tri[near], V, T)
                    fresh = set(zip(h["i"].tolist(), h["j"].tolist()))-set(zip(g["i"].tolist(), g["j"].tolist()))
                    if fresh:
                        found.append(dict(kind="object", frame=int(f), part=sf.part.name, object=key, count=len(fresh),
                                          length_mm=round(float(sum(h["length"]))*1000, 2)))
            yield int(f)
    return found


def drain(run):
    while True:
        try:
            next(run)
        except StopIteration as end:
            return end.value


def summary(found):
    """部品と置き物ごとに、始まり・終わり・最悪のコマへまとめる"""
    groups = {}
    for e in found:
        groups.setdefault((e["part"], e["object"]), []).append(e)
    return [dict(part=k[0], object=k[1], first=v[0]["frame"], last=v[-1]["frame"], frames=len(v),
                 worst=max(v, key=lambda e: e["length_mm"])["frame"]) for k, v in groups.items()]
