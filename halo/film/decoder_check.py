# Copyright (c) 2026 Lida
"""区間試写で使う復号器を同じ素材・時刻で交互に実測する。"""
import argparse
import hashlib
import json
import math
from pathlib import Path
import statistics
import time

from .preview_cut import _frames
from .video import ffmpeg


def _run(source, exe, start, fps, count, width):
    t = time.perf_counter()
    images = []
    for rgb in _frames(source, exe, start, fps, count, width):
        images.append((rgb.shape, hashlib.sha256(rgb).digest()))
    return (time.perf_counter() - t)*1000, images


def compare(source, candidate, *, starts=(0.,), fps=24, count=4, width=640, repeat=3):
    """計測は起動、シーク、縮小、PNGを経てRGB照合まで。自動で復号器を切り替えない。"""
    source, a, b = Path(source), Path(ffmpeg()).resolve(), Path(candidate).resolve()
    if not b.is_file():
        raise ValueError("比較する復号器の実行ファイルを指定してください")
    for v, low, high in ((fps,1,120), (count,1,48), (width,16,1920), (repeat,1,10)):
        if type(v) is not int or not low <= v <= high:
            raise ValueError("fps 1〜120、コマ数1〜48、長辺16〜1920、反復1〜10で指定してください")
    if not starts or len(starts) > 12 or any(type(s) not in (int,float) or
            not math.isfinite(s) or not 0 <= s <= 86400 for s in starts):
        raise ValueError("開始秒を0〜86400の範囲で1〜12個指定してください")
    same = a.samefile(b)
    rows = []
    for j, start in enumerate(starts):
        runs = [[], []]
        expected = None
        mismatch = set()
        for r in range(repeat):
            first = (r+j) % 2
            for side in (first, 1-first):
                ms, frames = _run(source, (a,b)[side], start, fps, count, width)
                runs[side].append(round(ms, 3))
                if expected is None:
                    expected = frames
                mismatch.update(i for i, (x,y) in enumerate(zip(expected, frames, strict=True)) if x != y)
        base, other = map(statistics.median, runs)
        rows.append(dict(start=start, baseline_ms=runs[0], candidate_ms=runs[1],
                         median_ms=[base,other], different_frames=sorted(mismatch),
                         speedup=round(base/other,3) if other and not same and not mismatch else None))
    return dict(baseline=a.name,candidate=b.name,same_executable=same,
                match=all(not r["different_frames"] for r in rows),
                fps=fps, count=count, width=width, runs=rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source")
    parser.add_argument("candidate",help="信頼できるffmpeg互換の実行ファイル")
    parser.add_argument("--starts",type=float,nargs="+",default=[0.])
    for key, default in (("fps",24), ("count",4), ("width",640), ("repeat",3)):
        parser.add_argument("--"+key,type=int,default=default)
    report = compare(**vars(parser.parse_args()))
    print(json.dumps(report, ensure_ascii=False, indent=2))
    raise SystemExit(0 if report["match"] else 1)
