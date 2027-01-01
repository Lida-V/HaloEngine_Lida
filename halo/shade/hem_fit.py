"""リダの歩行・走行・ダンス用の裾の補正。長さは原寸m、交差の深さはmm。"""

from copy import copy
import numpy as np
from . import dress_fit
from .dress_maps import slots
from .weave_strain import stretches
from .fit_choice import choose, DEPTH_SLACK, STRETCH_SLACK

PAIRS = {"hem": ("段4",), "seam": ("前", "段3")}


def separate(part, millimeters):
    """段3の前端を両側で少し後ろへ引き、外側のひだに向けて滑らかに戻す。"""
    x, y, z = part.V.T
    radius = np.sqrt(
        ((x - 0.046) / 0.132) ** 2 + ((np.abs(y) - 0.14) / 0.13) ** 2 + ((z - 0.68) / 0.19) ** 2
    )
    w = np.clip((1 - radius) / 0.55, 0, 1)
    q = copy(part)
    q.V = part.V.copy()
    q.V[:, 0] -= 0.001 * millimeters * w * w * (3 - 2 * w)
    q.N = None
    return q


def trial(parts, initial):
    return {
        "前": initial["前"],
        "前垂れの刺しゅう": initial["前垂れの刺しゅう"],
        "段3": separate(initial["段3"], 11.0),
        "段4": dress_fit.ease(parts["段4"], 3, 0.30),
    }


class Crossing:
    """同じ面と頂点の並びのまま、指定した部品の組だけを検査する。"""

    def __init__(self, surfaces, scale):
        from ..motion_studio.pierce_fast import Faces

        self.surfaces = surfaces
        triangles = []
        weld = []
        groups = []
        start = 0
        for i, s in enumerate(surfaces):
            p = s.part
            triangles.append(s.tri + start)
            groups.append(np.full(len(s.tri), i))
            ids = (
                np.arange(len(p.V)) if p.weld is None else np.unique(p.weld, return_inverse=True)[1].ravel()
            )
            weld.append(ids + start)
            start += len(p.V)
        allow = [[True]] if len(surfaces) == 1 else [[False, True], [True, False]]
        self.tri = np.vstack(triangles)
        self.mesh = Faces(self.tri, np.concatenate(groups), allow, weld=np.concatenate(weld), threads=2)
        _, ids, mm = self.scan([s.part.V * scale for s in surfaces])
        order = np.argsort(ids)
        self.rest = ids[order], mm[order]

    def scan(self, vertices):
        hit = self.mesh.run(np.vstack(vertices))
        ids = hit["i"].astype(np.int64) * len(self.tri) + hit["j"]
        return hit, ids, hit["depth"] * 1000

    def measure(self, vertices):
        from ..film.rain_check import compare

        hit, ids, mm = self.scan(vertices)
        _, growth = compare(self.rest, ids, mm)
        active = np.flatnonzero((mm > 0.5) & (growth > 0.1))
        stats = dict(total=len(ids), active=len(active), depth=float(mm.max(initial=0)), visible=0)
        return stats, hit, active


def metrics(rows, flipped=0):
    result = {k: sum(r[k] for r in rows) for k in ("visible", "active", "total")}
    result.update({k: max(r[k] for r in rows) for k in ("stretch", "depth")})
    result["flipped"] = flipped
    result["visible_frames"] = [i for i, r in enumerate(rows) if r["visible"]]
    return result


def assess(frames, reference, *, camera=True):
    """対象は段4の自己交差と前・段3の交差。遮蔽は全身・背景で判定。"""
    from ..film.output_match import Scene
    from ..model_crossings import exposure

    scale = frames.stage.scale
    names = {n for pair in PAIRS.values() for n in pair}
    selected = {s.part.name: s for s in frames.person if s.part.name in names}
    parts = {n: s.part for n, s in selected.items()}
    stages = {k: Crossing([selected[n] for n in pair], scale) for k, pair in PAIRS.items()}
    outer = slots(parts, list(names))
    cloth = {n: s.part.T[s.faces[s.part.mat[s.faces] == outer[n]]] for n, s in selected.items()}
    rest = {n: t.V[cloth[n]] * scale for n, t in parts.items()}
    view = Scene(frames) if camera else None
    rows = {k: [] for k in PAIRS}
    peaks = {n: 0.0 for n in names}
    for f in range(frames.plan.F):
        pose = frames.pose(f)
        world = {n: s.vertices(*pose) for n, s in selected.items()}
        updated = False
        for k, pair in PAIRS.items():
            row, hit, ids = stages[k].measure([world[n] for n in pair])
            if camera and len(ids):
                if not updated:
                    view.update(f)
                    updated = True
                labels = exposure(view, dict(hit, flat=np.zeros(len(hit["i"]), bool)), ids)
                row["visible"] = sum(label == "visible" for label in labels.values())
            row["stretch"] = 0.0
            for n in pair:
                ratios = stretches(rest[n], world[n][cloth[n]])
                if not np.isfinite(ratios).all() or np.any(ratios[:, 0] <= 0):
                    raise ValueError(f"{n} の {f} コマに潰れた面があります")
                value = float(ratios[:, 1].max())
                row["stretch"] = max(value, row["stretch"])
                peaks[n] = max(value, peaks[n])
            rows[k].append(row)
        if (f + 1) % 24 == 0:
            print("検査", f + 1, "/", frames.plan.F, flush=True)
    result = {"peaks": peaks, "samples": rows}
    for k, pair in PAIRS.items():
        for n in pair:
            dress_fit.change_report(reference[n], parts[n], scale)
        result[k] = metrics(rows[k])
    return result


def decisions(before, after, *, relax=False):
    """境目と裾を独立に判定。片方の悪化をもう片方の改善で相殺しない。"""
    selected = {k: choose([before[k], after[k]]) for k in PAIRS}
    if relax:
        for k, names in PAIRS.items():
            a, b = before[k], after[k]
            # 交差数が同じでも、伸びが明確に減れば採用できる。
            improved = (
                b["stretch"] < a["stretch"] - STRETCH_SLACK
                and b["flipped"] == 0
                and b["depth"] <= a["depth"] + DEPTH_SLACK
                and all(b[key] <= a[key] for key in ("visible", "active", "total"))
            )
            safe = all(after["peaks"][n] <= before["peaks"][n] + STRETCH_SLACK for n in names)
            selected[k] = int(safe and (selected[k] or improved))
    return selected
