"""雨の帰り道の衣装。変形後の面を全コマで調べ、休止時からある接触と区別する。"""
import numpy as np

from ..motion_studio.pierce_fast import Faces


class Mesh:
    """表示する布と肌の面。縫い合わせた頂点を共有する面は自己交差から外す。"""
    def __init__(self, surfaces):
        self.parts, tri, groups, welded, owner, local = [], [], [], [], [], []
        offset = 0
        for surface in surfaces:
            part = surface.part
            roles = np.array([m.role for m in part.mats])[part.mat[surface.faces]]
            keep = np.isin(roles, ["skin", "cloth"])
            if not keep.any():
                continue
            groups.append((roles[keep] == "cloth").astype(int))
            tri.append(surface.tri[keep] + offset)
            owner.append(np.full(keep.sum(), len(self.parts)))
            local.append(surface.faces[keep])
            ids = np.arange(len(part.V)) if part.weld is None else np.unique(part.weld, return_inverse=True)[1].ravel()
            welded.append(ids + offset)
            offset += len(part.V)
            self.parts.append(surface)
        if not groups or not any(g.any() for g in groups) or not any((g == 0).any() for g in groups):
            raise ValueError("表示する布と肌の両方が必要です")
        self.names = [q.part.name for q in self.parts]
        self.owner = np.concatenate(owner)
        self.local = np.concatenate(local)
        self.faces = Faces(np.vstack(tri), np.concatenate(groups),
                           [[False, True], [True, True]], weld=np.concatenate(welded), threads=4)

    def scan(self, vertices):
        hit = self.faces.run(np.vstack(vertices))
        ids = hit["i"].astype(np.int64)*len(self.owner) + hit["j"]
        return hit, ids

    def rest(self, scale):
        hit, ids = self.scan([q.part.V*scale for q in self.parts])
        order = np.argsort(ids)
        return ids[order], hit["depth"][order]*1000

    def posed(self, matrix, keys):
        return self.scan([q.vertices(matrix, keys) for q in self.parts])


def compare(rest, ids, depth_mm):
    """同じ2面の休止時の深さを引く。新規の面は休止時の深さを0として扱う。"""
    base, depth = rest
    pos = np.searchsorted(base, ids)
    found = pos < len(base)
    found[found] = base[pos[found]] == ids[found]
    growth = np.array(depth_mm, dtype=float, copy=True)
    growth[found] -= depth[pos[found]]
    return ~found, growth


def measure(mesh, rest, view, frame, pose):
    from ..model_crossings import exposure
    h, ids = mesh.posed(*pose)
    mm = h["depth"]*1000
    new, growth = compare(rest, ids, mm)
    active = np.flatnonzero((growth > .1) & (mm > .5))
    labels = {}
    if len(active):
        view.update(frame)
        labels = exposure(view, dict(h, flat=np.zeros(len(ids),bool)), active)
    rows = {}
    for i in active:
        a, b = int(h["i"][i]), int(h["j"][i])
        pair = tuple(mesh.names[mesh.owner[k]] for k in (a,b))
        label = labels[i]
        row = rows.setdefault((pair,label), dict(parts=pair, camera=label, count=0, peak_mm=0.))
        row["count"] += 1
        if mm[i] > row["peak_mm"]:
            row.update(peak_mm=float(mm[i]), growth_mm=float(growth[i]), new=bool(new[i]),
                       faces=[int(mesh.local[k]) for k in (a,b)],
                       point_m=((h["p0"][i]+h["p1"][i])*.5).tolist())
    return dict(frame=frame, total=len(ids), new=int(new.sum()), candidates=len(active),
                visible=sum(label=="visible" for label in labels.values()), pairs=list(rows.values()))


def summarize(rows, cuts, pad):
    """按分せず、部品の組ごとに実際に見える候補の区間を残す。"""
    from .review_ranges import ranges
    pairs = {}
    for frame in rows:
        for item in frame["pairs"]:
            if item["camera"] != "visible":
                continue
            pair = tuple(item["parts"])
            entry = pairs.setdefault(pair, dict(parts=list(pair), count=0, frames=[], peak_mm=0.))
            entry["count"] += item["count"]
            entry["frames"].append(frame["frame"])
            if item["peak_mm"] > entry["peak_mm"]:
                entry.update(peak_mm=item["peak_mm"], peak_frame=frame["frame"], faces=item["faces"])
    for entry in pairs.values():
        entry["ranges"] = ranges(len(rows), cuts, entry["frames"], pad=pad)
    return sorted(pairs.values(), key=lambda x: (-x["count"], x["parts"]))


def inspect(stage, plan, pad=2):
    from .output_match import Frames, Scene
    from .review_ranges import ranges
    frames = Frames(stage,plan)
    view = Scene(frames)
    mesh = Mesh(frames.person)
    rest = mesh.rest(stage.scale)
    rows = []
    for f in range(plan.F):
        rows.append(measure(mesh, rest, view, f, frames.pose(f)))
        if f % 24 == 23:
            print("衣装", f+1, "/", plan.F, flush=True)
    cuts = [int(a) for a,_ in frames.shots]
    flagged = [r["frame"] for r in rows if r["visible"]]
    return dict(frames=plan.F, cuts=cuts, parts=mesh.names, faces=len(mesh.owner),
                visible_pairs=summarize(rows,cuts,pad),
                rest=len(rest[0]), depth_mm=.5, growth_mm=.1, samples=rows,
                candidates=sum(bool(r["candidates"]) for r in rows), flagged=flagged,
                ranges=ranges(plan.F,cuts,flagged,pad=pad), pad=pad)
