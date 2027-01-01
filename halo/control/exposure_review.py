"""VS07　同じコマ・面番号で交線の見え方を照合する。映像の画質判定は行わない。"""
import numpy as np

from ..core.coords import m_to_mm, mm_to_m
from ..film.output_match import Frames, Scene, rays


def scene(movie):
    return Scene(Frames(*movie))


def observations(camera, points, size):
    """交線の標本を一括で投影。最前面が交線より奥なら光線が抜けたため未測定。"""
    h = np.c_[points, np.ones(len(points))] @ (np.asarray(camera.proj, float) @ camera.view).T
    w = h[:, 3]
    valid = np.isfinite(h).all(axis=1)
    inside = (valid & (w > 0) & (h[:, 2] >= 0) & (h[:, 2] <= w)
              & (np.abs(h[:, :2]) <= w[:, None]).all(axis=1))
    out = [dict(status="outside" if ok else "unmeasured") for ok in valid]
    if not inside.any():
        return out
    xy = h[inside, :2] / w[inside, None]
    origins, directions = rays(camera.view, camera.proj, xy)
    depth = np.linalg.norm(points[inside]-origins, axis=1)
    eps = mm_to_m(.01)
    first, owner, _ = camera.first(origins, directions, xy.min(0)-1e-6, xy.max(0)+1e-6,
                                   w[inside].max()+eps)
    pixels = (xy*[.5, -.5]+.5)*size
    for i, px, part, delta in zip(np.flatnonzero(inside), pixels, owner, depth-first, strict=True):
        info = dict(pixel=px.tolist())
        if part < 0 or not np.isfinite(delta) or delta < -eps:
            info.update(status="unmeasured")
        else:
            info.update(status="hidden" if delta > eps else "visible",
                        first_part=camera.parts[part], front_mm=float(m_to_mm(delta)))
        out[i] = info
    return out


def inspect(camera, contacts, size):
    ids, h = contacts
    if not ids:
        return {}
    result = {k: dict(status="unmeasured", reason="同一平面") for k, flat in zip(ids, h["flat"]) if flat}
    choose = np.flatnonzero(~h["flat"])
    if not len(choose):
        return result
    weights = np.array([.2, .5, .8])[None, :, None]
    pts = h["p0"][choose, None]*(1-weights) + h["p1"][choose, None]*weights
    probes = observations(camera, pts.reshape(-1, 3), size)
    order = ("visible", "unmeasured", "hidden", "outside")
    for i, j in enumerate(choose):
        sample = probes[3*i:3*i+3]
        best = min(sample, key=lambda s: order.index(s["status"]))
        result[ids[j]] = dict(best, fraction=float(weights[0, sample.index(best), 0]))
    # 交線上の点は画素の中心とは限らない。同じ画素に複数の交線が入る場合もある。
    seen = [item for item in result.values() if item["status"] == "visible"]
    if seen:
        pixels = np.floor([q["pixel"] for q in seen]).astype(int)
        pixels = np.clip(pixels, 0, np.asarray(size)-1)
        unique, indices = np.unique(pixels, axis=0, return_inverse=True)
        xy = ((unique+.5)/size-.5)*[2., -2.]
        origins, directions = rays(camera.view, camera.proj, xy)
        depth, owners, _ = camera.first(origins, directions, xy.min(0)-1e-6, xy.max(0)+1e-6, np.inf)
        for item, index in zip(seen, indices.ravel(), strict=True):
            owner = owners[index]
            item["pixel_xy"] = unique[index].tolist()
            item["pixel_part"] = camera.parts[owner] if owner >= 0 and np.isfinite(depth[index]) else None
    return result


def summary(pair):
    return dict(parts=list(pair), before=0, after=0, added=0, removed=0, unmeasured=0,
                added_pixels=0, pixel_parts={}, samples=[])


def record(row, frame, old, new, *, time=None):
    pixels = {}
    for key in sorted(old.keys() | new.keys()):
        a = old.get(key, dict(status="absent"))
        b = new.get(key, dict(status="absent"))
        x, y = a["status"], b["status"]
        row["before"] += int(x == "visible")
        row["after"] += int(y == "visible")
        if "unmeasured" in (x, y):
            reason = "unmeasured"
        elif x != "visible" and y == "visible":
            reason = "added"
        elif x == "visible" and y != "visible":
            reason = "removed"
        else:
            continue
        row[reason] += 1
        if reason == "added":
            pixels[tuple(b["pixel_xy"])] = b["pixel_part"] or "未測定"
        if reason != "removed" and sum(s["reason"] == reason for s in row["samples"]) < 12:
            item = dict(frame=frame, faces=list(key), reason=reason, before=a, after=b)
            if time is not None:
                item.update(end=frame+1, fraction=time)
            row["samples"].append(item)
    row["added_pixels"] += len(pixels)
    counts = row["pixel_parts"]
    for part in pixels.values():
        counts[part] = counts.get(part, 0)+1


def _subframe(view, surfaces):
    """画面と交線を同じ姿勢で作る。短い交線を静止画の長さ基準で落とさない。"""
    from ..model_crossings import hits
    vertices = []
    for surface in surfaces:
        start = view.offset[surface.part.name]
        vertices.append(view.V[start:start+len(surface.part.V)] * 1.e5)
    ids, data = hits(*surfaces, *vertices)
    for key in ("p0", "p1"):
        data[key] /= 1.e5
    return inspect(view, (ids, data), view.f.plan.size)


def enqueue(schedule, row, frame, surfaces, faces, times, unknown):
    """等分点・指定時刻・各組の一時的な交差時刻を重複なく予約する。"""
    checks = {t: set() for t in row["fractions"]}
    for i,t in times.items():
        checks.setdefault(t,set()).add(tuple(map(int,faces[i])))
    row["transient"] += len(times)
    row["uncertain"] += len(unknown)
    for i in sorted(unknown)[:12]:
        if len(row["samples"]) >= 12:
            break
        row["samples"].append(dict(frame=frame, end=frame+1, faces=faces[i].tolist(),
                                   reason="uncertain", fraction=None))
    for t, required in checks.items():
        schedule.setdefault(t, []).append((row, surfaces, required))


def moving_times(cameras, frame):
    """遮蔽物の軌道だけを1/64コマで先読み。各1/8区間で直線から最も離れた時刻を拾う。"""
    times = set()
    for camera in cameras:
        frames = camera.f
        if not frames.moving:
            continue

        def positions(i):
            moved = frames.stage.world.update((frame+i/64)/frames.plan.fps)
            return [np.array(moved.get(p.name, p.V), dtype=float, copy=True) for p in frames.moving]

        left = positions(0)
        for start in range(0, 64, 8):
            right = positions(start+8)
            best = np.zeros(len(left))
            when = np.zeros(len(left), int)
            for j in range(1, 8):
                for k, (a, b, p) in enumerate(zip(left, right, positions(start+j), strict=True)):
                    delta = np.max(np.abs((p-a)-(b-a)*(j/8)))
                    if not np.isfinite(delta):
                        raise ValueError("遮蔽物の軌道に有限でない値があります")
                    if delta > best[k]:
                        best[k], when[k] = delta, j
            for k, (a, b) in enumerate(zip(left, right, strict=True)):
                if best[k] > mm_to_m(.01):
                    times.add((start+int(when[k]))/64)
                elif np.max(np.abs(b-a)) > mm_to_m(.01):
                    times.add((start+4)/64)
            left = right
    return sorted(times)


def between(schedule, cameras, frame):
    """全身・カメラ・動く遮蔽物の再計算を同じ時刻の全部品で共有する。"""
    from ..model_arc_view import subframe
    for t, jobs in sorted(schedule.items()):
        views = [subframe(cam, frame, t, anchored=True) for cam in cameras]
        for row, surfaces, required in jobs:
            old, new = [_subframe(view, parts) for view, parts in zip(views, surfaces, strict=True)]
            # 確定した交差の交線を再現できないときは、画面外とみなさない。
            for key in required - new.keys():
                new[key] = dict(status="unmeasured", reason="交線を再現できません")
            row["instants"] += 1
            record(row, frame, old, new, time=t)
