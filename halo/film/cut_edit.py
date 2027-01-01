# Copyright (c) 2026 Lida
"""preview_cut --fframes や cut_join・cut_edit が書いたカットを、JSONの編集表どおりに切り出してつなぎ直す。
元のカットは変更しない。

編集表の例（start は含み stop は含まない。source は編集表と同じ場所にあるフォルダ名）:
{"cuts": [{"source": "a", "start": 0, "stop": 24, "gain": 1},
          {"source": "b", "start": 2, "stop": 21, "overlap": 4, "gain": 0.8}]}
"""
import argparse
import json
from pathlib import Path
import wave

import numpy as np
from PIL import Image

from . import cut_audio
from .cut_join import (MAX_CUTS, MAX_FRAMES, MAX_JSON, RATE, _active, _image, _int, _load, _open,
                       _pos, _recheck, _unique, _wav)
from .preview_cut import _rust

KEYS = {"source", "start", "stop", "gain", "overlap"}


def _name(value):
    """どのOSでも、編集表と同じ場所の1階層だけを指す名前か。"""
    return (type(value) is str and value != "" and value[-1] not in ". "
            and not any(c in '/\\:' or ord(c) < 32 or 0xD800 <= ord(c) <= 0xDFFF for c in value))


def _plan(path, seen):
    with _open(path, seen) as f:
        raw = f.read(MAX_JSON + 1)
    if len(raw) > MAX_JSON:
        raise ValueError("編集表が大きすぎます")
    try:
        table = json.loads(raw.decode("utf-8-sig"), object_pairs_hook=_unique)
    except (ValueError, RecursionError) as e:
        raise ValueError(f"編集表をJSONとして読めません: {e}") from e
    if type(table) is not dict or set(table) != {"cuts"} or type(table["cuts"]) is not list:
        raise ValueError('編集表は {"cuts": [...]} の形にしてください')
    rows = table["cuts"]
    if not 1 <= len(rows) <= MAX_CUTS:
        raise ValueError("編集する区間は1〜12個です")
    for i, row in enumerate(rows):
        where = f"{i+1}番目"
        if type(row) is not dict or "source" not in row or not set(row) <= KEYS:
            raise ValueError(f"{where}: 使える項目はsource（必須）・start・stop・gain・overlapです")
        if not _name(row["source"]):
            raise ValueError(f"{where}: sourceは編集表と同じ場所にあるフォルダ名だけを指定してください")
        if any(not _int(row.get(k, 0), 0, MAX_FRAMES) for k in ("start", "stop", "overlap")):
            raise ValueError(f"{where}: start・stop・overlapは0〜720の整数コマ数です")
        gain = row.get("gain", 1)
        if type(gain) not in (int, float) or not 0 <= gain <= 2:
            raise ValueError(f"{where}: gainは0〜2の数値です")
    if rows[0].get("overlap", 0):
        raise ValueError("1番目: 前のカットがないためoverlapは0にしてください")
    return rows


def _arrange(rows, folder, seen):
    """素材を検査し、各区間に出力上の開始コマ start と素材側の開始コマ skip を割り当てる。"""
    sources, cuts, used, end = {}, [], 0, 0
    for i, row in enumerate(rows):
        where, name = f"{i+1}番目", row["source"]
        if name not in sources:
            try:
                sources[name] = _load(folder / name, seen)
            except ValueError as e:
                raise ValueError(f"{where}: {e}") from e
        source = sources[name]
        skip, stop = row.get("start", 0), row.get("stop", source["count"])
        if not skip < stop <= source["count"]:
            raise ValueError(f"{where}: 0 <= start < stop <= {source['count']} にしてください")
        overlap, count = row.get("overlap", 0), stop - skip
        used += count
        if used > MAX_FRAMES:
            raise ValueError("切り出す区間の合計は720コマまでです")
        cut = dict(source, source=name, skip=skip, count=count, overlap=overlap,
                   gain=row.get("gain", 1), start=end - overlap)
        end = cut["start"] + count
        cuts.append(cut)
    if any((c["fps"], c["size"]) != (cuts[0]["fps"], cuts[0]["size"]) for c in cuts):
        raise ValueError("全てのカットのfpsと解像度をそろえてください")
    for i, cut in enumerate(cuts):
        # 前後の重なりの和が長さ以内なら、どのコマも同時に使うカットは2本まで。
        after = cuts[i+1]["overlap"] if i + 1 < len(cuts) else 0
        if cut["overlap"] + after > cut["count"]:
            raise ValueError(f"{i+1}番目: 前後の重なりの合計が区間の長さを超えています")
    return cuts, end


def _picture(cuts, frame, seen):
    active = _active(cuts, frame)
    pics = [_image(c["media"] / f"halo_{c['skip'] + frame - c['start']:04d}.png", c["size"], seen)
            for c in active]
    if len(pics) == 1:
        return pics[0]
    # cut_join と同じく、比率は1/(重なり+1)から始める。
    k, n = frame - active[1]["start"] + 1, active[1]["overlap"] + 1
    mixed = pics[0].astype(np.uint32) * (n - k) + pics[1].astype(np.uint32) * k
    return ((mixed + n // 2) // n).astype(np.uint8)


def _samples(cut, first, last, channels, seen):
    """出力の標本位置 [first, last) に当たる、音量を掛けた音声を返す。無音のカットはゼロ。"""
    n, fps = last - first, cut["fps"]
    if not cut["channels"]:
        return np.zeros((n, channels))
    # 素材側も先頭からの累積コマ数で丸め、区間内は標本を連続して読む。
    at = _pos(cut["skip"], fps) + first - _pos(cut["start"], fps)
    take = min(n, _pos(cut["skip"] + cut["count"], fps) - at)
    with _wav(cut["media"] / "halo.wav", seen) as w:
        w.setpos(at)
        raw = w.readframes(take)
    if len(raw) != take * cut["channels"] * 2:
        raise ValueError("halo.wav が途中で切れています")
    data = np.frombuffer(raw, "<i2").reshape(take, cut["channels"]).astype(np.float64)
    if take < n:
        # 丸めによる最大1標本の不足は末尾の値で補い、stop以降の音は使わない。
        data = np.concatenate([data, np.repeat(data[-1:], n - take, axis=0)])
    if cut["channels"] < channels:
        data = np.repeat(data, channels, axis=1)
    return data * cut["gain"]


def _write_audio(work, path, cuts, total, channels, seen):
    fps = cuts[0]["fps"]
    clipped = 0
    with work.create(path) as stream, wave.open(stream, "wb") as w:
        w.setparams((channels, 2, RATE, _pos(total, fps), "NONE", "not compressed"))
        for frame in range(total):
            first, last = _pos(frame, fps), _pos(frame + 1, fps)
            active = _active(cuts, frame)
            parts = [_samples(c, first, last, channels, seen) for c in active]
            data = parts[0]
            if len(parts) == 2:
                begin = active[1]["start"]
                left, right = _pos(begin, fps), _pos(begin + active[1]["overlap"], fps)
                n = 2 * (right - left)
                # 標本の中央で測る線形の比率。
                k = (2 * (np.arange(first, last) - left) + 1)[:, None]
                data = (parts[0] * (n - k) + parts[1] * k) / n
            # 丸めとクリップは、混ぜた後に1回だけ行う。
            rounded = np.floor(data + .5)
            clipped += int(np.count_nonzero((rounded < -32768) | (rounded > 32767)))
            w.writeframes(np.clip(rounded, -32768, 32767).astype("<i2").tobytes())
    return clipped


def _edits(cuts):
    # out_start は含み out_stop は含まない、出力側のコマ番号。
    return [dict(source=c["source"], start=c["skip"], stop=c["skip"] + c["count"],
                  gain=c["gain"], overlap=c["overlap"], out_start=c["start"],
                  out_stop=c["start"] + c["count"]) for c in cuts]


def check(plan):
    """素材のヘッダー、区間、接続、コマ数を調べる。符号化や全画素の復号はしない。"""
    path = Path(plan)
    seen = {}
    cuts, count = _arrange(_plan(path, seen), path.parent, seen)
    _recheck(cuts, seen)
    fps = cuts[0]["fps"]
    channels = max(c["channels"] for c in cuts)
    return dict(frames=count, fps=fps, size=list(cuts[0]["size"]), channels=channels,
                samples_per_channel=_pos(count, fps) if channels else 0, edits=_edits(cuts))


def edit(plan, dest):
    """編集表 plan（JSONファイルのパス）どおりにつないだカットを、新しいフォルダ dest に書く。"""
    if any(not isinstance(p, (str, Path)) for p in (plan, dest)):
        raise ValueError("編集表と保存先はパスで指定してください")
    plan, dest = Path(plan), Path(dest)
    if dest.exists() or dest.is_symlink():
        raise FileExistsError("保存先がすでにあります")
    if not dest.parent.is_dir():
        raise FileNotFoundError("保存先の親フォルダがありません")
    seen = {}
    cuts, total = _arrange(_plan(plan, seen), plan.parent, seen)
    if any(dest.parent.resolve().is_relative_to(c["media"].parent.resolve()) for c in cuts):
        raise ValueError("保存先を元のカットの中に作ることはできません")
    fps, size = cuts[0]["fps"], cuts[0]["size"]
    channels = max(c["channels"] for c in cuts)

    with cut_audio._workspace(dest.parent) as work:
        out = work.mkdir(work.folder / "cut")
        media = work.mkdir(out / "media")
        sound = media / "halo.wav" if channels else None
        clipped = _write_audio(work, sound, cuts, total, channels, seen) if sound else 0
        written = 0

        def stream():
            nonlocal written
            for i in range(total):
                rgb = _picture(cuts, i, seen)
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
        edits = _edits(cuts)
        result = dict(path="preview.mp4", frames=total, fps=fps, size=list(size),
                      audio=bool(channels), fframes=True, cuts=len(cuts), edits=edits, clipped_samples=clipped)
        work.write(out / "halo_cut.rs", _rust(*size, fps, total, bool(channels)))
        work.write(out / "cut.json", json.dumps(result, ensure_ascii=False, indent=2))
        _recheck(cuts, seen)
        if dest.exists() or dest.is_symlink():
            raise FileExistsError("保存先がすでにあります")
        work.publish(out, dest)
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("plan", type=Path, help="編集表のJSONファイル")
    p.add_argument("dest", nargs="?", type=Path, help="新しい保存先フォルダ")
    p.add_argument("--check", action="store_true", help="出力を作らず編集表と素材を確認する")
    args = p.parse_args()
    if args.check != (args.dest is None):
        p.error("出力先または --check のどちらかを指定してください")
    try:
        result = check(args.plan) if args.check else edit(args.plan, args.dest)
    except (ValueError, OSError, RuntimeError) as error:
        p.error(str(error))
    print(json.dumps(result, ensure_ascii=False))


if __name__ == "__main__":
    main()
