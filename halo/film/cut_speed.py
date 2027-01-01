# Copyright (c) 2026 Lida
"""preview_cut --fframes や cut_join・cut_edit が書いたカット1本を、区間ごとの速度変更・逆再生・静止で組み直す。
元のカットは変更しない。

編集表の例（start は含み stop は含まない。frames は出力コマ数で、start・stop・frames は必須）:
{"segments": [{"start": 0, "stop": 24, "frames": 48},
              {"start": 4, "stop": 14, "frames": 10, "reverse": true},
              {"start": 12, "stop": 13, "frames": 5, "hold": true}]}
音声は速度に応じて音の高さも変わる。hold の間は無音。
"""
import argparse
import json
from pathlib import Path
import wave

import numpy as np
from PIL import Image

from . import cut_audio
from .cut_edit import _unique
from .cut_join import MAX_FRAMES, MAX_JSON, RATE, _image, _int, _load, _open, _pos, _recheck, _wav
from .preview_cut import _rust

NEEDED = {"start", "stop", "frames"}
FLAGS = {"reverse", "hold"}
BLOCK = 1 << 16  # 一度に処理する音声の標本数の目安


def _plan(path, seen):
    with _open(path, seen) as f:
        raw = f.read(MAX_JSON + 1)
    if len(raw) > MAX_JSON:
        raise ValueError("編集表が大きすぎます")
    try:
        table = json.loads(raw.decode("utf-8-sig"), object_pairs_hook=_unique)
    except (ValueError, RecursionError) as e:
        raise ValueError(f"編集表をJSONとして読めません: {e}") from e
    if type(table) is not dict or set(table) != {"segments"} or type(table["segments"]) is not list:
        raise ValueError('編集表は {"segments": [...]} の形にしてください')
    return table["segments"]


def _arrange(rows, count):
    """区間を検査し、出力側のコマ範囲 [out_start, out_stop) を割り当てる。"""
    if not 1 <= len(rows) <= MAX_FRAMES:
        raise ValueError("区間は1〜720個です")
    segments, total = [], 0
    for i, row in enumerate(rows):
        where = f"{i+1}番目"
        if type(row) is not dict or not NEEDED <= set(row) <= NEEDED | FLAGS:
            raise ValueError(f"{where}: 使える項目はstart・stop・frames（必須）とreverse・holdです")
        start, stop, frames = row["start"], row["stop"], row["frames"]
        if not _int(start, 0, count - 1) or not _int(stop, start + 1, count):
            raise ValueError(f"{where}: 0 <= start < stop <= {count} の整数コマ数にしてください")
        if not _int(frames, 1, MAX_FRAMES):
            raise ValueError(f"{where}: framesは1〜720の整数コマ数です")
        reverse, hold = row.get("reverse", False), row.get("hold", False)
        if type(reverse) is not bool or type(hold) is not bool:
            raise ValueError(f"{where}: reverseとholdは真偽値です")
        if hold and stop - start != 1:
            raise ValueError(f"{where}: holdは元の1コマだけを指定してください")
        segments.append(dict(start=start, stop=stop, frames=frames, reverse=reverse, hold=hold,
                             out_start=total, out_stop=total + frames))
        total += frames
        if total > MAX_FRAMES:
            raise ValueError("出力の合計は720コマまでです")
    return segments, total


def _sources(segment):
    """各出力コマの中心に最も近い元コマの番号。逆再生は順再生の並びをそのまま裏返す。"""
    length, n = segment["stop"] - segment["start"], segment["frames"]
    picks = [segment["start"] + (2 * i + 1) * length // (2 * n) for i in range(n)]
    return picks[::-1] if segment["reverse"] else picks


def _blocks(w, segment, fps):
    """区間の音声を [out_start, out_stop) の累積標本境界に合わせ、小分けに返す。"""
    channels = w.getnchannels()
    base = _pos(segment["start"], fps)
    size = _pos(segment["stop"], fps) - base
    need = _pos(segment["out_stop"], fps) - _pos(segment["out_start"], fps)
    same = segment["stop"] - segment["start"] == segment["frames"]
    # 早送りでも一度に読む元の標本数を抑える。
    step = max(1, min(BLOCK, 4 * BLOCK * need // size))
    for first in range(0, need, step):
        j = np.arange(first, min(first + step, need), dtype=np.int64)
        if segment["hold"]:
            yield np.zeros((len(j), channels), "<i2")
            continue
        if same:
            # 等倍は補間しない。累積丸めによる最大1標本の差は、末尾の値で補うか末尾を省く。
            low, rest = np.minimum(j, size - 1), np.zeros_like(j)
        else:
            # 標本の中央を対応させる。整数で計算するため小分けの境目でも誤差が出ない。
            at = np.clip((2 * j + 1) * size - need, 0, 2 * need * (size - 1))
            low, rest = np.divmod(at, 2 * need)
        high = np.minimum(low + 1, size - 1)
        if segment["reverse"]:
            low, high = size - 1 - low, size - 1 - high
        left = int(min(low.min(), high.min()))
        take = int(max(low.max(), high.max())) + 1 - left
        w.setpos(base + left)
        raw = w.readframes(take)
        if len(raw) != take * channels * 2:
            raise ValueError("halo.wav が途中で切れています")
        data = np.frombuffer(raw, "<i2").reshape(take, channels).astype(np.int64)
        rest = rest[:, None]
        mixed = data[low - left] * (2 * need - rest) + data[high - left] * rest
        yield ((mixed + need) // (2 * need)).astype("<i2")


def _write_audio(work, path, cut, segments, total, seen):
    fps = cut["fps"]
    with _wav(cut["media"] / "halo.wav", seen) as r, work.create(path) as stream, wave.open(stream, "wb") as w:
        w.setparams((cut["channels"], 2, RATE, _pos(total, fps), "NONE", "not compressed"))
        for segment in segments:
            for data in _blocks(r, segment, fps):
                w.writeframes(data.tobytes())


def retime(source, plan, dest):
    """カット source を編集表 plan（JSONファイルのパス）どおりに組み直し、新しいフォルダ dest に書く。"""
    if any(not isinstance(p, (str, Path)) for p in (source, plan, dest)):
        raise ValueError("カット・編集表・保存先はパスで指定してください")
    source, plan, dest = Path(source), Path(plan), Path(dest)
    if dest.exists() or dest.is_symlink():
        raise FileExistsError("保存先がすでにあります")
    if not dest.parent.is_dir():
        raise FileNotFoundError("保存先の親フォルダがありません")
    seen = {}
    rows = _plan(plan, seen)
    cut = _load(source, seen)
    if dest.parent.resolve().is_relative_to(source.resolve()):
        raise ValueError("保存先を元のカットの中に作ることはできません")
    segments, total = _arrange(rows, cut["count"])
    picks = [k for segment in segments for k in _sources(segment)]
    fps, size, audio = cut["fps"], cut["size"], bool(cut["channels"])

    with cut_audio._workspace(dest.parent) as work:
        out = work.mkdir(work.folder / "cut")
        media = work.mkdir(out / "media")
        sound = media / "halo.wav" if audio else None
        if sound:
            _write_audio(work, sound, cut, segments, total, seen)
        written = 0

        def stream():
            nonlocal written
            for i, k in enumerate(picks):
                rgb = _image(cut["media"] / f"halo_{k:04d}.png", size, seen)
                work.png(media / f"halo_{i:04d}.png", Image.fromarray(rgb))
                written += 1
                yield rgb

        made = cut_audio._write_preview(out / "preview.mp4", stream(), fps, audio=sound)
        work.remember(out / "preview.mp4")
        if written != total or not (out / "preview.mp4").is_file():
            raise RuntimeError("動画を最後まで書き出せませんでした")
        if isinstance(made, dict) and (made.get("frames", total) != total
                                       or tuple(made.get("size", size)) != size):
            raise RuntimeError("書き出した動画のコマ数か寸法が一致しません")
        # source_frames[i] は出力コマ i に使った元のコマ番号。
        result = dict(path="preview.mp4", frames=total, fps=fps, size=list(size), audio=audio,
                      fframes=True, segments=segments, source_frames=picks)
        work.write(out / "halo_cut.rs", _rust(*size, fps, total, audio))
        work.write(out / "cut.json", json.dumps(result, ensure_ascii=False, indent=2))
        _recheck([cut], seen)
        if dest.exists() or dest.is_symlink():
            raise FileExistsError("保存先がすでにあります")
        work.publish(out, dest)
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("source", type=Path, help="--fframes付きで書いたカットのフォルダ")
    p.add_argument("plan", type=Path, help="編集表のJSONファイル")
    p.add_argument("dest", type=Path, help="新しい保存先フォルダ")
    args = p.parse_args()
    try:
        result = retime(args.source, args.plan, args.dest)
    except (ValueError, OSError, RuntimeError) as error:
        p.error(str(error))
    print(json.dumps(result, ensure_ascii=False))


if __name__ == "__main__":
    main()
