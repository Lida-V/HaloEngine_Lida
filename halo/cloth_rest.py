# Copyright (c) 2026 Lida
"""休止時から交差する面を、どちらか一方で辺を共有するまとまりに分ける。"""
import numpy as np
from .core.coords import m_to_mm


def regions(a,b,pairs):
    if not pairs:
        return []
    from .modifiers import surface
    from .modeling.regions import contact_regions
    faces = [np.asarray(surface(q.part).ids)[q.part.T] for q in (a,b)]
    return contact_regions(*faces,pairs)


class Ledger:
    def __init__(self,a,b,base):
        pairs,h = base
        self.camera_checked = False
        self.groups = regions(a,b,pairs)
        self.records = {pair:dict(triangles=pair,flat=bool(h["flat"][i]),
                                  length_mm=float(m_to_mm(h["length"][i])),frames=[])
                        for i,pair in enumerate(pairs)}

    def record(self,f,pairs,h,camera):
        self.camera_checked |= camera is not None
        for i,pair in enumerate(pairs):
            if pair not in self.records: continue
            rec = self.records[pair]
            rec["frames"].append(f)
            if camera is not None:
                rec.setdefault(camera.get(i,"flat_frames"),[]).append(f)

    def finish(self):
        from .model_crossings import intervals
        result = []
        for group in self.groups:
            rows = [self.records[p] for p in group]
            for row in rows:
                for k in ("frames","visible","hidden","outside","flat_frames"):
                    if k in row: row[k] = intervals(row[k])
            result.append(dict(count=len(rows),rest_length_mm=sum(r["length_mm"] for r in rows),
                               visible_pairs=sum(bool(r.get("visible")) for r in rows) if self.camera_checked else None,
                               seen_in_motion=sum(bool(r["frames"]) for r in rows),pairs=rows))
        return result


def candidates(a,b,group,ids,limit):
    """小さなまとまり全体を動かせる共有頂点を探す。単位はモデルのm。"""
    names = [set(ids[n] for n in b.T[j]) for _,j in group]
    common = sorted(set.intersection(*names))
    if not common: return
    normals = []
    for i,j in group:
        v = a.V[a.T[i]]
        axis = np.cross(v[1]-v[0],v[2]-v[0])
        if np.linalg.norm(axis)>1e-14:
            normals.append(axis/np.linalg.norm(axis))
    for size in (limit/32,limit/16,limit/8,limit/4,limit/2,limit):
        for name in common:
            for d in normals+list(np.eye(3)):
                yield [name],size*d
                yield [name],-size*d
