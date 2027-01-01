# Copyright (c) 2026 Lida
"""個別のキー時刻を持つGLB動作。三次補間の各組は入接線、値、出接線。"""
import numpy as np

from ..core.coords import R_WORLD_GLB, R_GLB_WORLD
from .scene import array, fields


def layout(mode, count):
    if mode == "CUBICSPLINE" and count >= 2:
        return 3*count, slice(1,None,3)
    if mode in ("LINEAR", "STEP") and count > 0:
        return count, slice(None)
    raise ValueError("補間方式かキー数が不正です")


def convert(rows, path, values, node, importing):
    """平行移動だけ休止位置からの差にする。接線には位置の加減を行わない。"""
    basis = R_GLB_WORLD if importing else R_WORLD_GLB
    if path == "translation":
        offset = node.get("translation", [0,0,0])
        if importing:
            rows[values] -= offset
        rows = rows @ basis.T
        if not importing:
            rows[values] += offset
    elif path == "scale":
        rows = rows @ abs(basis).T
    elif path == "rotation":
        rows[:,:3] = rows[:,:3] @ basis.T
        lengths = np.linalg.norm(rows[values], axis=1, keepdims=True)
        if np.any(lengths < 1e-12) or not np.isfinite(lengths).all():
            raise ValueError("回転キーの長さが不正です")
        rows[values] /= lengths
    else:
        raise ValueError(f"未対応の動作 {path}")
    return rows


def read_tracks(g, tracks, mapping, meshes):
    result = []
    for (i, path), (t, rows, mode) in tracks.items():
        size, values = layout(mode, len(t))
        track = dict(path=path, times=t.tolist(), interpolation=mode)
        if path == "weights":
            for part, (keys, base) in meshes[i].items():
                if not keys or rows.shape != (size*len(keys), 1):
                    raise ValueError("動作の変形係数の数が不正です")
                v = rows.reshape(size, len(keys)).copy()
                v[values] -= base
                result.append(dict(track, part=part, keys=keys, values=v.tolist()))
        else:
            if rows.shape != (size, 4 if path == "rotation" else 3):
                raise ValueError("動作のキー配列が不正です")
            v = convert(rows, path, values, g.j["nodes"][i], True)
            result.append(dict(track, bone=mapping[i], values=v.tolist()))
    return dict(tracks=result)


def write_tracks(w, name, clip, bones, parts):
    fields(clip, "tracks", name)
    if not isinstance(clip["tracks"], list) or not clip["tracks"]:
        raise ValueError("tracks に動作が必要です")
    channels, samplers, used = [], [], set()
    for track in clip["tracks"]:
        fields(track, "bone part path keys times interpolation values", name)
        path = track.get("path")
        mode = track.get("interpolation", "LINEAR")
        times = track.get("times")
        if not isinstance(times, list):
            raise ValueError("動作の時刻が必要です")
        count, values = layout(mode, len(times))
        t = array(times, (len(times),), name).astype("f4")
        if t[0] < 0 or np.any(np.diff(t) <= 0):
            raise ValueError("時刻は単精度で非負の昇順にしてください")
        if path == "weights":
            if track.get("part") not in parts or "bone" in track:
                raise ValueError("変形の対象部品が不正です")
            node, keys = parts[track["part"]]
            order = track.get("keys")
            if not keys or not isinstance(order, list) or len(keys) != len(order) or set(keys) != set(order):
                raise ValueError("変形キーの名前が一致しません")
            v = array(track.get("values"), (count,len(keys)), name)
            v = v[:,[order.index(k) for k in keys]].ravel()
            kind = "SCALAR"
        else:
            if track.get("bone") not in bones or "part" in track or "keys" in track:
                raise ValueError("動作の対象骨が不正です")
            node = bones[track["bone"]]
            dim = 4 if path == "rotation" else 3
            rows = array(track.get("values"), (count, dim), name)
            v = convert(rows, path, values, w.j["nodes"][node], False)
            kind = f"VEC{dim}"
        if (node,path) in used:
            raise ValueError("動作が重複しています")
        used.add((node,path))
        channels.append(dict(sampler=len(samplers), target=dict(node=node, path=path)))
        samplers.append(dict(input=w.acc(t, "SCALAR", mm=True),
                             output=w.acc(v.astype("f4"), kind), interpolation=mode))
    w.j.setdefault("animations", []).append(dict(name=name, channels=channels, samplers=samplers))
