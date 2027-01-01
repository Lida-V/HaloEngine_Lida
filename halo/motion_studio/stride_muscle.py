# Copyright (c) 2026 Lida
"""制作机の同じ足の着地間で、筋の変位・支持・荷重を照合する。"""
import argparse
import json
from pathlib import Path

from . import anatomy, muscle_shape


def analyze(result, vertices, metadata, *, side, line, radius, shot=None, weights=None,
            max_mm=6., clip=None):
    """比較用クリップは指定側の着地から始まる1周期。末尾の着地は含めない。"""
    if side not in ("L", "R"):
        raise ValueError("基準の足は L または R")
    rows = anatomy.timeline(result, shot)
    states, loads = anatomy._read_halo(rows)
    starts = [i for i in range(1, len(rows))
              if states[i-1] is not None and states[i] is not None
              and side not in states[i-1] and side in states[i]]
    if len(starts) < 2:
        raise ValueError("指定した足の着地がカット内に2回必要です")
    if clip is not None:
        _, contacts, _, _ = anatomy._read_clip(clip)
        if (None in contacts or side not in contacts[0] or side in contacts[-1]
                or any(side not in a and side in b for a, b in zip(contacts, contacts[1:]))):
            raise ValueError("比較用クリップは指定した足の着地から次の着地直前までの1周期です")

    # 周期の途中で基準長を取り直すと、同じ姿勢でも変位が変わる。
    _, report = muscle_shape.deform_timeline(
        vertices, metadata, result, shot=shot, line=line, radius=radius,
        max_mm=max_mm, weights=weights)
    cycles, skipped = [], []
    for a, b in zip(starts, starts[1:]):
        window = dict(start=rows[a]["frame"], stop=rows[b]["frame"], frames=b-a)
        if None in states[a:b]:
            skipped.append(dict(window, reason="接地記録の欠損"))
            continue
        peak = report["peak_mm"]
        valid = [i for i in range(a, b) if report["status"][i] in
                 ("reference", "not_shortened", "bulged")]
        if not valid:
            skipped.append(dict(window, reason="筋の経路長を計算できません"))
            continue
        i = max(valid, key=peak.__getitem__)
        window.update(measured=len(valid), support_frames=sum(side in s for s in states[a:b]),
                      peak_mm=peak[i], peak_frame=None, peak_phase=None,
                      peak_support=None, peak_load_bw=None)
        if peak[i] > 0:
            window.update(peak_frame=rows[i]["frame"], peak_phase=(i-a)/(b-a),
                          peak_support=states[i], peak_load_bw=loads[i])
        if clip is not None:
            comparison = anatomy.compare_gait(clip, rows[a:b])
            window.update(support=comparison["support"], load=comparison["load"])
        cycles.append(window)
    return dict(shot=report["shot"], side=side, muscle=report["muscle"],
                reference_frame=rows[0]["frame"], attribution=report["attribution"],
                cycles=cycles, skipped=skipped)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("result", "vertices", "metadata", "output"):
        parser.add_argument(key, type=Path)
    parser.add_argument("--side", required=True, choices=("L", "R"))
    parser.add_argument("--line", required=True, type=int)
    parser.add_argument("--radius", required=True, type=float)
    parser.add_argument("--max-mm", type=float, default=6.)
    parser.add_argument("--clip", type=Path)
    parser.add_argument("--weights", type=Path)
    parser.add_argument("--shot", type=int)
    args = vars(parser.parse_args())
    output = args.pop("output")
    try:
        for key in ("result", "metadata", "clip"):
            if args[key] is not None:
                args[key] = anatomy._load(args[key])
        for key in ("vertices", "weights"):
            if args[key] is not None:
                args[key] = muscle_shape._load_array(args[key])
        report = analyze(**args)
        text = json.dumps(report, ensure_ascii=False, allow_nan=False, indent=2)
        with output.open("x", encoding="utf8") as stream:
            stream.write(text+"\n")
    except (OSError, ValueError, TypeError, EOFError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
