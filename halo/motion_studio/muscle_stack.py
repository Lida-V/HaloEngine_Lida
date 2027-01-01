# Copyright (c) 2026 Lida
"""同じ姿勢から直線筋ごとの変位を求め、重ねた後にコマ別の上限を適用する。"""
import argparse
import json
from pathlib import Path

import numpy as np

from . import muscle_shape as shape


def _unit(values, name, dims):
    a = shape._array(values, name, dims)
    if np.any((a < 0) | (a > 1)):
        raise ValueError(f"{name} は0〜1で指定してください")
    return a


def deform(vertices, metadata, poses, layers, *, max_mm=6., weights=None, shot=None):
    """weights の行は layers の入力順、列は頂点順。強さはコマごとにも指定できる。"""
    source = shape._array(vertices, "vertices", (None, None, 3))
    frames, count, _ = source.shape
    cap = shape._positive(max_mm, "max_mm", 100.)
    if not isinstance(layers, list) or not 1 <= len(layers) <= 32:
        raise ValueError("layers は1〜32本の配列です")
    masks = None if weights is None else _unit(weights, "weights", (len(layers), count))
    if isinstance(poses, dict):
        move, options = shape.deform_timeline, {"shot": shot}
    elif shot is not None:
        raise ValueError("カット指定は制作机の記録にのみ使えます")
    else:
        move, options = shape.deform, {}

    selected = {}
    for i, layer in enumerate(layers):
        if not isinstance(layer, dict) or not {"line", "radius"} <= layer.keys() or (
                layer.keys() - {"line", "radius", "strength"}):
            raise ValueError(f"layers[{i}] には line、radius と任意の strength を指定します")
        line = layer["line"]
        if type(line) is not int or line < 0 or line in selected:
            raise ValueError(f"layers[{i}].line は重複しない0以上の整数です")
        gain = layer.get("strength", 1.)
        if isinstance(gain, (tuple, list, np.ndarray)):
            gain = _unit(gain, "strength", (frames,))[:, None, None]
        else:
            gain = _unit(gain, "strength", ())
        selected[line] = (layer["radius"], gain, None if masks is None else masks[i])

    # 先に動かした頂点を次の筋の入力にすると、指定順で影響半径内の点が変わる。
    delta = np.zeros_like(source)
    details = []
    for line, (radius, gain, mask) in sorted(selected.items()):
        moved, report = move(source, metadata, poses, line=line, radius=radius,
                             weights=mask, max_mm=cap, **options)
        moved -= source
        moved *= gain
        delta += moved
        details.append(dict(line=line, muscle=report["muscle"], status=report["status"],
                            limited=report["limited"], missing_joints=report["missing_joints"],
                            peak_mm=(np.linalg.norm(moved, axis=2).max(axis=1)*1000).tolist()))
        del moved

    # 一部の頂点だけを切り詰めず、コマ内の全変位に同じ倍率を掛ける。
    peak = np.linalg.norm(delta, axis=2).max(axis=1)*1000
    scale = np.ones(frames)
    limited = peak > cap
    scale[limited] = (cap/peak[limited]) * (1-1e-10)
    delta *= scale[:, None, None]
    result = source + delta
    final = np.linalg.norm(result-source, axis=2).max(axis=1)*1000
    if not np.isfinite(final).all() or np.any(final > cap+1e-8):
        raise ValueError("合成変位を上限内で表せません。座標と単位を確認してください")
    info = dict(frames=frames, max_mm=cap, layers=details, scale=scale.tolist(),
                peak_mm=final.tolist(), raw_peak_mm=peak.tolist(),
                attribution=report["attribution"], anatomically_validated=False)
    if "shot" in report:
        info.update(shot=report["shot"], start_frame=report["start_frame"])
    return result, info


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("vertices", "metadata", "poses", "layers", "output"):
        p.add_argument(name, type=Path)
    p.add_argument("--weights", type=Path)
    p.add_argument("--max-mm", type=float, default=6.)
    p.add_argument("--shot", type=int)
    args = vars(p.parse_args())
    output = args.pop("output")
    try:
        if output.suffix.lower() != ".npz":
            raise ValueError("出力先は新規.npzです")
        for key in ("metadata", "poses", "layers"):
            args[key] = shape._load_json(args[key])
        for key in ("vertices", "weights"):
            if args[key] is not None:
                args[key] = shape._load_array(args[key])
        result, info = deform(**args)
        text = json.dumps(info, ensure_ascii=False, allow_nan=False)
        with output.open("xb") as out:
            try:
                np.savez_compressed(out, vertices=result, report=np.array(text))
            except Exception:
                out.close()
                output.unlink()
                raise
    except (OSError, TypeError, ValueError, EOFError) as exc:
        p.error(str(exc))
    print(text)


if __name__ == "__main__":
    main()
