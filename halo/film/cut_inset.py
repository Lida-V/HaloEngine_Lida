# Copyright (c) 2026 Lida
"""preview_cut --fframes や cut_join・cut_edit が書いたカットに、別のカットを小窓として重ねる。
元のカットは変更しない。

長さと寸法は base のまま。overlay の先頭を base の start コマ目に合わせ、base の末尾を越える分は切る。
x・y は小窓の左上の画素位置。高さは overlay の縦横比から決め、画面からはみ出す配置は受け付けない。
"""
import argparse
import json
from pathlib import Path
import wave

import numpy as np
from PIL import Image

from . import cut_audio
from .cut_join import RATE, _image, _int, _load, _pos, _recheck, _samples
from .preview_cut import _rust

MAX_GAIN = 16
_CODE = np.arange(256) / 255
# sRGBの符号値から線形の光量への表。
LINEAR = np.where(_CODE <= 0.04045, _CODE / 12.92, ((_CODE + 0.055) / 1.055) ** 2.4).astype(np.float32)


def _encode(light):
    light = np.clip(light, 0, 1)
    code = np.where(light <= 0.0031308, light * 12.92, 1.055 * light ** (1 / 2.4) - 0.055)
    return np.rint(code * 255).astype(np.uint8)


def _resize(light, size):
    """線形の光量を拡大縮小する。負の重みを持たない三角フィルターで、縮小時は元の画素を広く平均する。"""
    if light.shape[1::-1] == size:
        return light
    return np.stack([np.asarray(Image.fromarray(light[..., c]).resize(size, Image.Resampling.BILINEAR))
                     for c in range(3)], axis=-1)


def _picture(base, over, frame, box, opacity, seen):
    rgb = _image(base["media"] / f"halo_{frame:04d}.png", base["size"], seen)
    k = frame - over["start"]
    if 0 <= k < over["count"]:
        x, y, w, h = box
        small = _resize(LINEAR[_image(over["media"] / f"halo_{k:04d}.png", over["size"], seen)], (w, h))
        area = rgb[y:y + h, x:x + w]
        # 小窓の外は元の画素値を1つも変えない。
        area[:] = _encode(LINEAR[area] * (1 - opacity) + small * opacity)
    return rgb


def _write_audio(work, path, base, over, gain, channels, seen):
    """元の音声にgainを掛けた小窓の音声を足し、16bitを超えて切り詰めた標本値の数を返す。"""
    fps, total, clipped = base["fps"], base["count"], 0
    with work.create(path) as stream, wave.open(stream, "wb") as w:
        w.setparams((channels, 2, RATE, _pos(total, fps), "NONE", "not compressed"))
        for frame in range(total):
            first, last = _pos(frame, fps), _pos(frame + 1, fps)
            data = _samples(base, first, last, channels, seen)
            if over["channels"] and over["start"] <= frame < over["start"] + over["count"]:
                data = data + np.rint(_samples(over, first, last, channels, seen) * gain(first, last)).astype(np.int64)
            clipped += int(np.count_nonzero((data < -32768) | (data > 32767)))
            w.writeframes(np.clip(data, -32768, 32767).astype("<i2").tobytes())
    return clipped


def _box(x, y, width, base, over):
    """小窓の左上と寸法。高さは縦横比から四捨五入で決める。"""
    (bw, bh), (ow, oh) = base["size"], over["size"]
    if not _int(width, 1, bw):
        raise ValueError(f"小窓の幅は1〜{bw}の整数です")
    height = max(1, (2 * width * oh + ow) // (2 * ow))
    if not _int(x, 0, bw - width) or not _int(y, 0, bh - height):
        raise ValueError(f"x・yは0以上の整数で、{width}x{height}の小窓が{bw}x{bh}の画面に収まるようにしてください")
    return x, y, width, height


def inset(base, overlay, dest, *, x, y, width, start=0, opacity=1., gain=1.):
    """カット base の (x, y) に幅 width の小窓で overlay を重ね、新しいフォルダ dest に書く。"""
    if any(not isinstance(p, (str, Path)) for p in (base, overlay, dest)):
        raise ValueError("カットと保存先はパスで指定してください")
    for v, limit, label in ((opacity, 1, "opacity"), (gain, MAX_GAIN, "gain")):
        if type(v) not in (int, float) or not 0 <= v <= limit:
            raise ValueError(f"{label}は0〜{limit}の数値です")
    seen, dest = {}, Path(dest)
    under, over = _pair(base, overlay, dest, start, seen)
    box = _box(x, y, width, under, over)
    info = dict(x=box[0], y=box[1], width=box[2], height=box[3], start=start,
                frames=min(over["count"], under["count"] - start), opacity=opacity, gain=gain)
    return _render(under, over, dest, [(box, opacity)] * over["count"],
                   lambda first, last: gain, seen, inset=info)


def _pair(base, overlay, dest, start, seen):
    if dest.exists() or dest.is_symlink():
        raise FileExistsError("保存先がすでにあります")
    if not dest.parent.is_dir():
        raise FileNotFoundError("保存先の親フォルダがありません")
    loaded = []
    for label, root in (("base", Path(base)), ("overlay", Path(overlay))):
        try:
            loaded.append(_load(root, seen))
        except ValueError as e:
            raise ValueError(f"{label}: {e}") from e
        if dest.parent.resolve().is_relative_to(root.resolve()):
            raise ValueError("保存先を元のカットの中に作ることはできません")
    under, over = loaded
    fps, total = under["fps"], under["count"]
    if over["fps"] != fps:
        raise ValueError("2本のカットのfpsをそろえてください")
    if not _int(start, 0, total - 1):
        raise ValueError(f"startは0〜{total - 1}の整数コマ数です")
    under["start"], over["start"] = 0, start
    return under, over


def _render(under, over, dest, placements, gain, seen, **metadata):
    """固定・移動どちらも画素の補間、音声の丸め、出力検査を共通にする。"""
    fps, size, total = under["fps"], under["size"], under["count"]
    channels = max(under["channels"], over["channels"])

    with cut_audio._workspace(dest.parent) as work:
        out = work.mkdir(work.folder / "cut")
        media = work.mkdir(out / "media")
        sound = media / "halo.wav" if channels else None
        clipped = _write_audio(work, sound, under, over, gain, channels, seen) if sound else 0
        written = 0

        def stream():
            nonlocal written
            for i in range(total):
                k = i - over["start"]
                box, opacity = placements[k] if 0 <= k < len(placements) else (None, 0)
                rgb = _picture(under, over, i, box, opacity, seen)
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
                      audio=bool(channels), fframes=True, clipped_samples=clipped, **metadata)
        work.write(out / "halo_cut.rs", _rust(*size, fps, total, bool(channels)))
        work.write(out / "cut.json", json.dumps(result, ensure_ascii=False, indent=2))
        _recheck([under, over], seen)
        if dest.exists() or dest.is_symlink():
            raise FileExistsError("保存先がすでにあります")
        work.publish(out, dest)
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("base", type=Path, help="下に敷くカットのフォルダ（--fframes付きで書いたもの）")
    p.add_argument("overlay", type=Path, help="小窓にするカットのフォルダ（同じfps）")
    p.add_argument("dest", type=Path, help="新しい保存先フォルダ")
    p.add_argument("--x", type=int, required=True, help="小窓の左端（画素）")
    p.add_argument("--y", type=int, required=True, help="小窓の上端（画素）")
    p.add_argument("--width", type=int, required=True, help="小窓の幅（画素）")
    p.add_argument("--start", type=int, default=0, help="小窓を出し始めるbaseのコマ番号")
    p.add_argument("--opacity", type=float, default=1., help="小窓の不透明度 0〜1")
    p.add_argument("--gain", type=float, default=1., help=f"小窓の音声に掛ける倍率 0〜{MAX_GAIN}")
    try:
        result = inset(**vars(p.parse_args()))
    except (ValueError, OSError, RuntimeError) as error:
        p.error(str(error))
    print(json.dumps(result, ensure_ascii=False))


if __name__ == "__main__":
    main()
