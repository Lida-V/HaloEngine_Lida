# Copyright (c) 2026 Lida
"""VS07　編集前後で元の面番号をそろえ、静止コマとカット内の動きを照合する。"""
import numpy as np

from ..core.base import INNER
from ..core.coords import m_to_mm
from ..film.camera import shot_frames
from ..model_crossings import hits
from ..move.audit import Surface, frame_data
from ..quality.cross import EPS


def _contacts(ids, h):
    return {key: dict(length_mm=float(m_to_mm(length)), depth_mm=float(m_to_mm(depth)), flat=bool(flat))
            for key, length, depth, flat in zip(ids, h["length"], h["depth"], h["flat"])}


def _expression(q, v, neutral):
    # 面積と辺長は動作検査と同じ基準。向きは同じ骨姿勢で表情を抜いた面と比べる。
    _, area, stretch = q.measure(v)
    i, j, k = q.tri.T
    def normals(vertices):
        return np.cross(vertices[j] - vertices[i], vertices[k] - vertices[i])
    a, b = normals(v), normals(neutral)
    size, rest = np.linalg.norm(a, axis=1), np.linalg.norm(b, axis=1)
    denom = size * rest
    dot = np.einsum("ij,ij->i", a, b)
    cosine = np.divide(dot, denom, out=np.ones_like(dot), where=denom > 0)
    issues = {}
    for kind, values, mask in (("collapse", area, area < .1), ("stretch", stretch, stretch > 2.5),
                               ("reverse", cosine, (cosine < 0) & np.isfinite(q.area))):
        for n in np.flatnonzero(mask):
            issues[kind, int(q.faces[n])] = dict(value=float(values[n]))
    # 小面も含め、同じ骨姿勢で面積のあった面が完全につぶれたら内部でも止める。
    for n in np.flatnonzero((size == 0) & (rest > 0)):
        issues["collapse", int(q.faces[n])] = dict(value=0.)
    return issues


def _worse(key, before, after):
    if "flat" in after:
        return (after["flat"] != before["flat"] or
                any(after[k] > before[k] + m_to_mm(EPS) for k in ("length_mm", "depth_mm")))
    change = after["value"] - before["value"]
    return (change if key[0] == "stretch" else -change) > 1e-5


def _record(row, f, before, after):
    row["before"] += len(before)
    row["after"] += len(after)
    row["removed"] += len(before.keys() - after.keys())
    for key, value in after.items():
        old = before.get(key)
        if old is not None and not _worse(key, old, value):
            continue
        reason = "added" if old is None else "worse"
        row[reason] += 1
        if len(row["samples"]) < 12:
            row["samples"].append(dict(frame=f, key=list(key), reason=reason, before=old, after=value))


def _inside(q):
    inner = np.array([m.name.startswith(INNER) for m in q.part.mats], bool)
    return inner[q.part.mat[q.faces]]


def _frames(stage, plan, cuts, surfaces, pairs, face, inside, camera):
    if camera is not None:
        from .exposure_review import inspect
    driven = {k: np.broadcast_to(np.ravel(v), (plan.F,)) for k, v in stage.base.drive(plan.D).items()}
    for shot, (start, n) in zip(plan.shots, cuts):
        for f in range(start, start+n):
            matrix, keys = frame_data(stage, plan, shot, f, driven)
            v = {k: q.vertices(matrix, keys) for k, q in surfaces.items()}
            contacts = [hits(surfaces[x], surfaces[y], v[x], v[y]) for x, y in pairs]
            values = [_contacts(*item) for item in contacts]
            visible = []
            if camera is not None and any(ids for ids, _ in contacts):
                camera.update(f)
                visible = [inspect(camera, item, plan.size) for item in contacts]
            if face:
                q = surfaces[face]
                issues = _expression(q, v[face], q.vertices(matrix, {}))
                # まばたきや開口で眼窩・口内の面は大きく動く。内側の変形は別に記録。
                outer, inner = {}, {}
                for key, info in issues.items():
                    target = inner if key[1] in inside and not (key[0] == "collapse" and info["value"] == 0) else outer
                    target[key] = info
                values.extend((outer, inner))
            yield f, values, (v, keys, shot), visible


def _events(surfaces, pair, start, end):
    from ..geo.events import interval
    x, y = pair
    # 端点で既に交差する面も、進入が早まったり再交差したりするので除かない。
    data = interval(surfaces[x], surfaces[y], (start[x], start[y]), (end[x], end[y]), set())
    return {d["triangles"]: d for d in data["details"]}


def _spans(event):
    return [(lo, hi) for lo, hi, state in event["windows"] if state == 1] if event else []


def _record_interval(row, f, before, after):
    from ..geo.events import TIME
    row["intervals"] += 1
    for key in sorted(before.keys() | after.keys()):
        old, new = before.get(key), after.get(key)
        a, b = _spans(old), _spans(new)
        row["before"] += len(a)
        row["after"] += len(b)
        if any(d and d["kind"] == "uncertain" for d in (old, new)):
            reason = "uncertain"
        elif not a:
            reason = "added"
        elif not b:
            row["removed"] += 1
            continue
        elif len(b) > len(a):
            reason = "reentry"
        elif any(not any(x-TIME <= lo and hi <= y+TIME for x, y in a) for lo, hi in b):
            reason = "extended"
        else:
            continue
        row[reason] += 1
        if len(row["samples"]) < 12:
            row["samples"].append(dict(start=f-1, end=f, faces=list(key), reason=reason, before=old, after=new))


def compare(origin, candidate, pairs, expression, *, intervals=False, exposure=False, exposure_times=(),
            exposure_steps=None):
    def missing(error):
        return dict(ok=False, checked=False, quality="未確認", error=error)

    if origin is None or candidate is None:
        return missing("元と候補の両方に movie.shots が必要です")
    (s, p), (t, r) = origin, candidate
    cuts = shot_frames(p.shots, p.fps)
    if (p.F < 1 or p.F != r.F or p.fps != r.fps or cuts != shot_frames(r.shots, r.fps)
            or sum(n for _, n in cuts) != p.F):
        return missing("元と候補でコマを対応付けられません")
    names = set(k for pair in pairs for k in pair)
    rows = [dict(parts=list(pair)) for pair in pairs]
    face = None
    if expression:
        if any(stage.base.face is None or not stage.base.face.keys for stage in (s, t)):
            return missing("表情のある顔が必要です")
        face = s.base.face.name
        if face != t.base.face.name:
            return missing("顔の部品名が異なります")
        names.add(face)
        rows.extend((dict(expression=face), dict(expression=face, advisory=True)))
    left, right = {}, {}
    for name in sorted(names):
        for stage, surfaces in ((s, left), (t, right)):
            part = stage.base.parts.get(name)
            if part is None:
                return missing(f"部品がありません {name}")
            surfaces[name] = Surface(part, stage.rig, stage.scale)
        a, b = left[name], right[name]
        if (not len(a.tri) or len(a.part.V) != len(b.part.V) or
                not np.array_equal(a.faces, b.faces) or not np.array_equal(a.tri, b.tri) or
                ((name, name) in pairs and not np.array_equal(a.part.weld, b.part.weld))):
            return missing(f"元と候補で表示面を対応付けられません {name}")
    inside = None
    if face:
        inside = set(left[face].faces[_inside(left[face]) & _inside(right[face])])
    for row in rows:
        row.update(before=0, after=0, removed=0, added=0, worse=0, samples=[])
    sweeps = []
    if intervals:
        if not any(n > 1 for _, n in cuts):
            return missing("カット内に連続する2コマが必要です")
        if intervals == "rotation":
            from . import curve_review
            sweeps = [dict(parts=list(pair), intervals=0, unchanged=0, added=0,
                           unmeasured=0, uncertain=0, samples=[]) for pair in pairs]
        else:
            sweeps = [dict(parts=list(pair), intervals=0, before=0, after=0, added=0, removed=0,
                           reentry=0, extended=0, uncertain=0, samples=[]) for pair in pairs]
    starts = {start for start, _ in cuts}
    previous = None
    cam_a = cam_b = None
    if exposure:
        from . import exposure_review
        if not p.cams or not r.cams:
            return missing("元と候補の両方に本番カメラが必要です")
        cam_a, cam_b = exposure_review.scene(origin), exposure_review.scene(candidate)
        screen = [exposure_review.summary(pair) for pair in pairs]
        if intervals == "rotation":
            steps = 8 if exposure_steps is None else exposure_steps
            fractions = sorted({i/steps for i in range(1, steps)}.union(exposure_times))
            for row, pair in zip(sweeps, pairs):
                row["exposure"] = dict(exposure_review.summary(pair), instants=0, transient=0, uncertain=0,
                                       steps=steps, fractions=fractions)
    before = _frames(s, p, cuts, left, pairs, face, inside, cam_a)
    after = _frames(t, r, cuts, right, pairs, face, inside, cam_b)
    for f, ((i, old, va, sa), (j, new, vb, sb)) in enumerate(zip(before, after, strict=True)):
        if i != f or j != f:
            return missing("コマの重複または欠落があります")
        for row, a, b in zip(rows, old, new, strict=True):
            _record(row, f, a, b)
        if exposure:
            for k, row in enumerate(screen):
                exposure_review.record(row, f, sa[k] if sa else {}, sb[k] if sb else {})
        if intervals:
            if f not in starts:
                schedule = {} if exposure and intervals == "rotation" else None
                for pair, row in zip(pairs, sweeps, strict=True):
                    if intervals == "rotation":
                        curve_review.record(row, f-1, pair, (origin, left, previous[0], va),
                                            (candidate, right, previous[1], vb),
                                            schedule)
                    else:
                        _record_interval(row, f, _events(left, pair, previous[0][0], va[0]),
                                         _events(right, pair, previous[1][0], vb[0]))
                if schedule:
                    if exposure_steps is None:
                        for t in exposure_review.moving_times((cam_a, cam_b), f-1):
                            jobs = schedule.setdefault(t, [])
                            existing = {id(row) for row, _, _ in jobs}
                            for row, surfaces, _ in schedule[.5]:
                                if id(row) not in existing:
                                    row.setdefault("motion_times", []).append(dict(frame=f-1, fraction=t))
                                    jobs.append((row, surfaces, set()))
                    exposure_review.between(schedule, (cam_a, cam_b), f-1)
            previous = va, vb
    failed = any(row["added"] or row["worse"] for row in rows if not row.get("advisory"))
    report = dict(frames=int(p.F), quality="未確認", checks=rows)
    if exposure:
        report["exposure"] = screen
        failed |= any(row["added"] for row in screen)
    if intervals:
        report["sweeps"] = sweeps
        if intervals == "rotation":
            report.update(interpolation="anchored_bone_path", depth=curve_review.DEPTH)
            failed |= any(row["added"] for row in sweeps)
            if exposure:
                subframes = [row["exposure"] for row in sweeps]
                failed |= any(row["added"] for row in subframes)
                if not failed and any(row["unmeasured"] or row["uncertain"] for row in subframes):
                    return dict(**report, ok=False, checked=False, error="コマ間の露出を確定できない面があります")
        else:
            report["interpolation"] = "linear_vertices"
            failed |= any(row["added"] or row["extended"] or row["reentry"] for row in sweeps)
        if not failed and any(row["uncertain"] or row.get("unmeasured") for row in sweeps):
            return dict(**report, ok=False, checked=False, error="コマ間の交差を確定できない面があります")
    if exposure and not failed and any(row["unmeasured"] for row in screen):
        return dict(**report, ok=False, checked=False, error="交線の見え方を測れない面があります")
    return dict(**report, ok=not failed, checked=True)
