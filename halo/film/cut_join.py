# Copyright (c) 2026 Lida
"""preview_cut --fframes が書いた複数の試写カットを、音声付きで順に連結する。元のカットは変更しない。"""
import argparse
from contextlib import contextmanager
import json
import os
from pathlib import Path
import stat
import struct
import wave

import numpy as np
from PIL import Image

from . import cut_audio
from .video import _stat_key

RATE = 48000
MAX_CUTS = 12
MAX_FRAMES = 720
MAX_JSON = 1 << 20
PNG_END = b"\0\0\0\0IEND\xaeB\x60\x82"  # 長さ0の終端チャンクとそのCRC


def _pos(frame, fps):
    # 常に先頭からの累積コマ数で丸める。preview_cut の標本数と同じ式。
    return round(frame * RATE / fps)


def _folder(path, label):
    try:
        mode = path.lstat().st_mode
    except OSError as e:
        raise ValueError(f"{label}がありません") from e
    # is_junction は Python 3.12 以降のみ。
    junction = getattr(path, "is_junction", lambda: False)()
    if not stat.S_ISDIR(mode) or junction:
        raise ValueError(f"{label}はリンクではないフォルダにしてください")


@contextmanager
def _open(path, seen):
    """リンクでない通常ファイルだけを開き、最初に見た内容から変わっていないか確かめる。"""
    try:
        before = path.lstat()
    except OSError as e:
        raise ValueError(f"{path.name} がありません") from e
    if not stat.S_ISREG(before.st_mode):
        raise ValueError(f"{path.name} はリンクではない通常のファイルにしてください")
    flags = os.O_RDONLY
    for name in ("O_BINARY", "O_NOFOLLOW", "O_NONBLOCK"):
        flags |= getattr(os, name, 0)
    with os.fdopen(os.open(path, flags), "rb") as f:
        opened = os.fstat(f.fileno())
        if (_stat_key(opened, mixed=True) != _stat_key(before, mixed=True)
                or seen.setdefault(path, _stat_key(before)) != _stat_key(before)):
            raise RuntimeError(f"読み取り前に {path.name} が変更されました")
        yield f
        if _stat_key(os.fstat(f.fileno())) != _stat_key(opened) or _stat_key(path.lstat()) != seen[path]:
            raise RuntimeError(f"読み取り中に {path.name} が変更されました")


def _recheck(cuts, seen):
    """先に確認した素材の変更や、無音のカットへの音声追加も結果の確定前に拾う。"""
    for media in {cut["media"] for cut in cuts}:
        _folder(media.parent, "カット")
        _folder(media, "media")
        for path in media.glob("halo_*.png"):
            if path not in seen:
                raise RuntimeError(f"検査中に連番画像が追加されました: {path.name}")
        sound = media / "halo.wav"
        if sound not in seen and os.path.lexists(sound):
            raise RuntimeError("検査中に無音のカットに halo.wav が追加されました")
    for path in seen:
        with _open(path, seen):
            pass


def _image(path, size, seen, load=True):
    with _open(path, seen) as f:
        try:
            with Image.open(f, formats=("PNG",)) as im:
                if im.mode != "RGB" or im.size != size or getattr(im, "is_animated", False):
                    raise ValueError("RGBの静止画で、寸法が cut.json と一致する必要があります")
                if load:
                    return np.array(im)
                # 画素を展開せず、切り出さないコマも圧縮データのCRCを調べる。
                # Pillowのverifyは終端チャンクのCRCを検査しないため末尾も別に確認する。
                im.verify()
                f.seek(-len(PNG_END), os.SEEK_END)
                if f.read(len(PNG_END)) != PNG_END:
                    raise ValueError("PNGの末尾がありません")
        except (OSError, ValueError, SyntaxError, struct.error, Image.DecompressionBombError) as e:
            raise ValueError(f"{path.name} を読めません: {e}") from e


def _check_pcm(f):
    """wave はビット数をバイトに切り上げ、最初の data 以降を調べない。"""
    end = os.fstat(f.fileno()).st_size
    header = f.read(12)
    if (len(header) != 12 or header[:4] != b"RIFF" or header[8:] != b"WAVE"
            or int.from_bytes(header[4:8], "little") != end - 8):
        raise ValueError("halo.wav のRIFFの形式または長さが違います")
    align = None
    audio = False
    while f.tell() < end:
        chunk = f.read(8)
        if len(chunk) != 8:
            raise ValueError("halo.wav の区切りが途中で切れています")
        name, length = struct.unpack("<4sI", chunk)
        after = f.tell() + length + (length & 1)
        if after > end:
            raise ValueError("halo.wav の区切りが末尾を超えています")
        if name == b"fmt ":
            raw = f.read(min(length, 16))
            if align is not None or len(raw) != 16:
                raise ValueError("halo.wav の形式情報が重複または不足しています")
            _, channels, rate, per_second, align, bits = struct.unpack("<HHIIHH", raw)
            if (bits != 16 or channels not in (1, 2) or rate != RATE
                    or align != channels * 2 or per_second != rate * align):
                raise ValueError("halo.wav の48kHz・16bit PCMの指定と標本の長さが合いません")
        elif name == b"data":
            if audio or not align or length % align:
                raise ValueError("halo.wav の音声区間が重複または不正です")
            audio = True
        f.seek(after)
    if not audio:
        raise ValueError("halo.wav に音声区間がありません")
    f.seek(0)


@contextmanager
def _wav(path, seen, *, check=False):
    with _open(path, seen) as f:
        if check:
            _check_pcm(f)
        try:
            with wave.open(f, "rb") as w:
                yield w
        except (wave.Error, EOFError) as e:
            raise ValueError(f"{path.name} はPCMのWAVとして読めません") from e


def _int(value, low, high):
    return type(value) is int and low <= value <= high


def _unique(pairs):
    # 同じキーが2回あると黙って後の値だけが残り、素材や編集表の指定が変わってしまう。
    table = dict(pairs)
    if len(table) != len(pairs):
        raise ValueError("同じ項目が重複しています")
    return table


def _load(root, seen):
    """1本分の構成を、画素や音声を溜めずに検査する。"""
    _folder(root, "カット")
    media = root / "media"
    _folder(media, "media")
    with _open(root / "cut.json", seen) as f:
        raw = f.read(MAX_JSON + 1)
    if len(raw) > MAX_JSON:
        raise ValueError("cut.json が大きすぎます")
    try:
        info = json.loads(raw.decode("utf8"), object_pairs_hook=_unique)
    except (ValueError, RecursionError) as e:
        raise ValueError("cut.json を読めません") from e
    if type(info) is not dict:
        raise ValueError("cut.json の形式が違います")
    count, fps, size = (info.get(k) for k in ("frames", "fps", "size"))
    if not _int(count, 1, MAX_FRAMES) or not _int(fps, 1, 120):
        raise ValueError("cut.json のframesは1〜720、fpsは1〜120の整数です")
    if type(size) is not list or len(size) != 2 or any(not _int(v, 2, 1920) or v % 2 for v in size):
        raise ValueError("cut.json のsizeは2〜1920の偶数2個です")
    if type(info.get("audio")) is not bool or info.get("fframes") is not True:
        raise ValueError("audioが真偽値で、--fframes付きで書いたカットを指定してください")
    size = tuple(size)
    names = {p.name for p in media.glob("halo_*.png")}
    if names != {f"halo_{i:04d}.png" for i in range(count)}:
        raise ValueError("連番PNGに欠損または余分なコマがあります")
    for i in range(count):
        _image(media / f"halo_{i:04d}.png", size, seen, load=False)
    channels = 0
    sound = media / "halo.wav"
    if info["audio"]:
        with _wav(sound, seen, check=True) as w:
            channels = w.getnchannels()
            if (w.getframerate() != RATE or w.getsampwidth() != 2 or channels not in (1, 2)
                    or w.getnframes() != _pos(count, fps)):
                raise ValueError("halo.wav は48kHz・16bit・1か2chで、コマ数に合う長さが必要です")
            # getnframes はヘッダー上の長さ。編集で使わない区間も、全音声を読まず末尾だけ確かめる。
            try:
                w.setpos(w.getnframes() - 1)
                tail = w.readframes(2)  # 余った半端な標本も見逃さない。
            except RuntimeError as e:  # RIFF の範囲が data より短いと末尾へ移動できない。
                raise ValueError("halo.wav の末尾を読み取れません") from e
            if len(tail) != 2 * channels:
                raise ValueError("halo.wav が途中で切れています")
    elif sound.exists() or sound.is_symlink():
        raise ValueError("cut.json は無音ですが halo.wav があります")
    return dict(media=media, count=count, fps=fps, size=size, channels=channels)


def _active(cuts, frame):
    return [c for c in cuts if c["start"] <= frame < c["start"] + c["count"]]


def _thresholds(size, seed):
    """切替時刻の分布が均等になるよう、明るさを累積画素数の中央順位に写す。"""
    from ..shade.noise_loop import frame
    w, h = size
    side = max(32, w, h)
    mask = frame(0, size=side, frames=1, cells=6, seed=seed)
    x, y = (side-w)//2, (side-h)//2
    mask = mask[y:y+h, x:x+w]
    bins = np.bincount(mask.ravel(), minlength=256)
    rank = (np.cumsum(bins) - bins * .5) / (w*h)
    return rank.astype(np.float32)[mask]


def _picture(cuts, frame, overlap, seen, thresholds=None):
    active = _active(cuts, frame)
    pics = [_image(c["media"] / f"halo_{frame - c['start']:04d}.png", c["size"], seen) for c in active]
    if len(pics) == 1:
        return pics[0]
    # 両端に元のコマの重複を作らないよう、比率は1/(重なり+1)から始める。
    k, n = frame - active[1]["start"] + 1, overlap + 1
    if thresholds is not None:
        # 境界だけを柔らかくする。時刻の順序を全コマで固定して逆戻りを防ぐ。
        alpha = np.clip((k/n * 1.16 - thresholds) / .16, 0., 1.)
        alpha = (alpha * alpha * (3 - 2 * alpha))[..., None]
        return np.rint(pics[0] * (1-alpha) + pics[1] * alpha).astype(np.uint8)
    mixed = pics[0].astype(np.uint32) * (n - k) + pics[1].astype(np.uint32) * k
    return ((mixed + n // 2) // n).astype(np.uint8)


def _samples(cut, first, last, channels, seen):
    """出力の標本位置 [first, last) に当たる音声を返す。無音のカットはゼロ。"""
    n = last - first
    if not cut["channels"]:
        return np.zeros((n, channels), np.int64)
    at = first - _pos(cut["start"], cut["fps"])
    take = min(n, _pos(cut["count"], cut["fps"]) - at)
    with _wav(cut["media"] / "halo.wav", seen) as w:
        w.setpos(at)
        raw = w.readframes(take)
    if len(raw) != take * cut["channels"] * 2:
        raise ValueError("halo.wav が途中で切れています")
    data = np.frombuffer(raw, np.int16).reshape(take, cut["channels"]).astype(np.int64)
    if take < n:
        # 累積丸めで生じる最大1標本の不足は、段差を作らないよう末尾の値で補う。
        data = np.concatenate([data, np.repeat(data[-1:], n - take, axis=0)])
    return np.repeat(data, channels, axis=1) if cut["channels"] < channels else data


def _write_audio(work, path, cuts, total, overlap, channels, seen):
    fps = cuts[0]["fps"]
    with work.create(path) as stream, wave.open(stream, "wb") as w:
        w.setparams((channels, 2, RATE, _pos(total, fps), "NONE", "not compressed"))
        for frame in range(total):
            first, last = _pos(frame, fps), _pos(frame + 1, fps)
            active = _active(cuts, frame)
            parts = [_samples(c, first, last, channels, seen) for c in active]
            data = parts[0]
            if len(parts) == 2:
                begin = active[1]["start"]
                left, right = _pos(begin, fps), _pos(begin + overlap, fps)
                n = 2 * (right - left)
                # 標本の中央で測る線形の比率。整数で混ぜ、和は16bitを超えない。
                k = (2 * (np.arange(first, last) - left) + 1)[:, None]
                data = (parts[0] * (n - k) + parts[1] * k + n // 2) // n
            w.writeframes(data.astype(np.int16).tobytes())


def join(cuts, dest, *, overlap=0, dissolve_seed=None):
    """2〜12本を順に連結する。overlap は隣り合うカットを重ねる共通のコマ数。"""
    from .preview_cut import _rust

    if type(cuts) not in (list, tuple) or not 2 <= len(cuts) <= MAX_CUTS:
        raise ValueError("カットは2〜12本をリストで指定してください")
    if any(not isinstance(p, (str, Path)) for p in (*cuts, dest)):
        raise ValueError("カットと保存先はパスで指定してください")
    if not _int(overlap, 0, MAX_FRAMES):
        raise ValueError("重なりは0以上の整数コマ数で指定してください")
    if dissolve_seed is not None and (not _int(dissolve_seed, 0, 2**32-1) or not overlap):
        raise ValueError("ノイズ切替には0〜4294967295の整数の種と1コマ以上の重なりが必要です")
    dest = Path(dest)
    if dest.exists() or dest.is_symlink():
        raise FileExistsError("保存先がすでにあります")
    if not dest.parent.is_dir():
        raise FileNotFoundError("保存先の親フォルダがありません")
    seen, loaded, before = {}, [], 0
    for i, root in enumerate(map(Path, cuts)):
        try:
            cut = _load(root, seen)
        except ValueError as e:
            raise ValueError(f"{i+1}本目: {e}") from e
        if dest.parent.resolve().is_relative_to(root.resolve()):
            raise ValueError("保存先を元のカットの中に作ることはできません")
        before += cut["count"]
        if before > MAX_FRAMES:
            raise ValueError("連結前の合計は720コマまでです")
        cut["start"] = before - cut["count"] - i * overlap
        loaded.append(cut)
    fps, size = loaded[0]["fps"], loaded[0]["size"]
    if any((c["fps"], c["size"]) != (fps, size) for c in loaded):
        raise ValueError("全てのカットのfpsと解像度をそろえてください")
    for i, cut in enumerate(loaded):
        # 中間のカットは前後の両方で重なるため、3本が同時に重ならない長さが要る。
        if cut["count"] < overlap * (1 if i in (0, len(loaded) - 1) else 2):
            raise ValueError(f"{i+1}本目: 重なりに対してカットが短すぎます")
    total = before - (len(loaded) - 1) * overlap
    channels = max(c["channels"] for c in loaded)
    thresholds = None if dissolve_seed is None else _thresholds(size, dissolve_seed)

    with cut_audio._workspace(dest.parent) as work:
        out = work.mkdir(work.folder / "cut")
        media = work.mkdir(out / "media")
        sound = media / "halo.wav" if channels else None
        if sound:
            _write_audio(work, sound, loaded, total, overlap, channels, seen)
        written = 0

        def stream():
            nonlocal written
            for i in range(total):
                rgb = _picture(loaded, i, overlap, seen, thresholds)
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
        result = dict(path="preview.mp4", frames=total, fps=fps, size=list(size),
                      audio=bool(channels), fframes=True, cuts=len(loaded), overlap=overlap)
        if dissolve_seed is not None:
            result["dissolve_seed"] = dissolve_seed
        work.write(out / "halo_cut.rs", _rust(*size, fps, total, bool(channels)))
        work.write(out / "cut.json", json.dumps(result, ensure_ascii=False, indent=2))
        _recheck(loaded, seen)
        if dest.exists() or dest.is_symlink():
            raise FileExistsError("保存先がすでにあります")
        work.publish(out, dest)
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("dest", type=Path, help="新しい保存先フォルダ")
    p.add_argument("cuts", type=Path, nargs="+", help="--fframes付きで書いたカット（2〜12本、順番どおり）")
    p.add_argument("--overlap", type=int, default=0, help="クロスフェードのコマ数")
    p.add_argument("--dissolve-seed", type=int, help="ノイズで画面を切り替える種。音声は通常のクロスフェード")
    print(json.dumps(join(**vars(p.parse_args())), ensure_ascii=False))


if __name__ == "__main__":
    main()
