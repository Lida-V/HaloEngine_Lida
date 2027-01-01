"""VS07　MC23の骨補間で両案を同じ時刻に調べ、候補だけの貫通を探す。"""
import numpy as np

from ..geo.bend import boxes, classify, probe
from ..geo.events import SPACE, state
from ..model_arc import shaped
from ..model_bend import trajectory, UnsupportedPath
from ..quality.cross import _pairs

DEPTH = 6


class Path:
    def __init__(self, movie, surfaces, pair, f, previous, current):
        stage, plan = movie
        rig = stage.rig
        self.surfaces = tuple(surfaces[k] for k in pair)
        self.keys = (previous[1], current[1])
        first, last = [tuple(frame[0][k] for k in pair) for frame in (previous, current)]
        self.at, self.bound, self.error = trajectory(rig, plan, current[2], f, self.surfaces,
                                                      self.keys, (first, last))
        self.start, self.end = np.vstack(first).astype(float), np.vstack(last).astype(float)
        self.inputs = (self.start, self.end, rig.p, rig.H, plan.D[:,f:f+2], plan.P[:,f:f+2], plan.root[f])

    def same(self, other):
        # 両端だけでは骨が違う軌道を通る場合を除外できない。補間の入力を全部照合。
        if not all(np.array_equal(a, b) for a, b in zip(self.inputs, other.inputs)):
            return False
        for a, b in zip(self.surfaces, other.surfaces):
            if not np.array_equal(shaped(a.part, self.keys), shaped(b.part, other.keys)):
                return False
            x, y = a.weights, b.weights
            if x is None or y is None:
                if x is not y:
                    return False
            elif not (np.array_equal(a.unbound, b.unbound) and x.shape == y.shape
                      and np.array_equal(x.indptr, y.indptr) and np.array_equal(x.indices, y.indices)
                      and np.array_equal(x.data, y.data)):
                return False
        return True


def _candidates(path):
    a, b = path.surfaces
    x, y = a.tri, b.tri+len(a.part.V)
    r = path.bound/8 + SPACE
    def bounds(tri):
        return boxes(path.start[tri], path.end[tri], r[tri])
    i, j = _pairs(*bounds(x), *bounds(y), False)
    return np.column_stack((x[i], y[j])), np.column_stack((a.faces[i], b.faces[j]))


def inspect(old, new):
    """候補の全時間での分離、または元の全時間での交差が確認できた範囲は除く。"""
    ids, faces = _candidates(new)
    found, pending = {}, {}
    # old=None は露出検査用。両端で離れていて途中だけ貫通する面を、
    # 元と候補が同じ軌道でも探す（遮る物やカメラだけが変わる場合がある）。
    paths = (new,) if old is None else (old, new)

    def visit(indices, left, right, depth, tick):
        if not len(indices):
            return
        vertices = ids[indices]
        bounds = [classify(x[vertices], y[vertices], p.bound[vertices]/(8*4**depth)+SPACE)
                  for p, x, y in zip(paths, left, right)]
        keep = bounds[-1] != 0
        if old is not None:
            keep &= bounds[0] != 1
        indices = indices[keep]
        if not len(indices):
            return
        t = (tick+.5)/2**depth
        mid = tuple(p.at(t) for p in paths)
        hit = state(mid[-1][ids[indices]]) == 1
        if old is not None:
            hit &= state(mid[0][ids[indices]]) == 0
        for i in indices[hit]:
            found[i] = t
        keep = indices[~hit]
        if not len(keep):
            return
        if depth == DEPTH:
            for i, a, b in zip(keep, state(left[-1][ids[keep]]), state(right[-1][ids[keep]])):
                pending.setdefault(i, []).append((tick, int(a), int(b)))
            return
        visit(keep, left, mid, depth+1, tick*2)
        visit(np.array([i for i in keep if i not in found], dtype=int), mid, right, depth+1, tick*2+1)

    indices = np.arange(len(ids))
    if old is None and len(indices):
        indices = indices[(state(new.start[ids]) == 0) & (state(new.end[ids]) == 0)]
    visit(indices, tuple(p.start for p in paths), tuple(p.end for p in paths), 0, 0)
    # 1/64コマより短い通過は極値も調べる。極値だけから分離は断定しない。
    for i in pending.keys() - found.keys():
        peak = probe(new.at, ids[i], pending[i], 2**DEPTH)
        if peak and peak["state"] == 1 and (
                old is None or state(old.at(peak["time"])[ids[i]][None])[0] == 0):
            found[i] = peak["time"]
    return faces, found, pending.keys() - found.keys()


def record(row, f, pair, original, candidate, schedule=None):
    row["intervals"] += 1
    try:
        a, b = (Path(movie, surfaces, pair, f, first, last) for movie, surfaces, first, last
                in (original, candidate))
    except UnsupportedPath as exc:
        row["unmeasured"] += 1
        if len(row["samples"]) < 12:
            row["samples"].append(dict(start=f, reason=str(exc)))
        return
    if schedule is not None:
        from .exposure_review import enqueue
        enqueue(schedule, row["exposure"], f, (a.surfaces, b.surfaces), *inspect(None, b))
    if a.same(b):
        row["unchanged"] += 1
        return
    faces, hits, pending = inspect(a, b)
    row["added"] += len(hits)
    row["uncertain"] += len(pending)
    for keys, reason in ((hits, "added"), (pending, "uncertain")):
        for i in sorted(keys):
            if len(row["samples"]) >= 12:
                return
            row["samples"].append(dict(start=f, end=f+1, faces=faces[i].tolist(), reason=reason,
                                       fraction=hits.get(i)))
