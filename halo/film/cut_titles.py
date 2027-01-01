# Copyright (c) 2026 Lida
"""編集済みの試写にUTF-8のSRTを重ね、新しい編集用カットを作る。

python -m halo.film.cut_titles work/moving titles.srt work/subtitled --size 26 --fade 3
時刻はコマ先頭で判定する。開始を含み終了を含まない。行の折り返しや省略はしない。
"""
import argparse
import json
import os
from pathlib import Path
import re

import numpy as np
from PIL import Image, ImageDraw

from . import cut_audio, video
from .cut_join import MAX_JSON, _folder, _image, _int, _load, _open, _pos, _recheck
from .preview_cut import _rust

_TIME = r"([0-9]{2}):([0-5][0-9]):([0-5][0-9]),([0-9]{3})"
_RANGE = re.compile(_TIME + r"[ \t]+-->[ \t]+" + _TIME)


def _ms(h, m, s, ms):
    return ((int(h) * 60 + int(m)) * 60 + int(s)) * 1000 + int(ms)


def parse(data, fps, frames):
    """時刻を整数で扱い、各字幕の [start, stop) と原文を返す。"""
    if not _int(fps, 1, 120) or not _int(frames, 1, 720):
        raise ValueError("fpsまたはコマ数が不正です")
    if not isinstance(data, bytes) or not 0 < len(data) <= MAX_JSON:
        raise ValueError("SRTは空でない1 MiB以内のファイルです")
    text = data.decode("utf-8-sig").replace("\r\n", "\n").replace("\r", "\n")
    if any(ord(c) < 32 and c not in "\n\t" for c in text):
        raise ValueError("字幕に制御文字があります")
    cues = []
    previous = 0
    for block in re.split(r"\n(?:[ \t]*\n)+", text.strip("\n")):
        lines = block.split("\n")
        if not 3 <= len(lines) <= 6 or not re.fullmatch("[0-9]{1,9}", lines[0]):
            raise ValueError("字幕は番号、時刻、本文1〜4行の順です")
        number = int(lines[0])
        if number <= previous:
            raise ValueError("字幕番号は正の整数で昇順にしてください")
        previous = number
        match = _RANGE.fullmatch(lines[1])
        if not match:
            raise ValueError(f"字幕{number}: 時刻は HH:MM:SS,mmm --> HH:MM:SS,mmm です")
        parts = match.groups()
        a, b = _ms(*parts[:4]), _ms(*parts[4:])
        if a >= b or (cues and a < cues[-1]["end_ms"]):
            raise ValueError(f"字幕{number}: 時刻が逆か重複しています")
        # フレーム境界をミリ秒へ四捨五入した末尾だけは許容する。
        if b * fps > frames * 1000 + fps // 2:
            raise ValueError(f"字幕{number}: 映像の終点を越えています")
        start, stop = (a * fps + 999) // 1000, min(frames, (b * fps + 999) // 1000)
        if start >= stop:
            raise ValueError(f"字幕{number}: 表示できるコマがありません")
        if any(not line.strip() or len(line) > 256 or "\t" in line for line in lines[2:]):
            raise ValueError(f"字幕{number}: 空行、タブ、256文字超の行は使えません")
        cues.append(dict(number=number, start=start, stop=stop, start_ms=a, end_ms=b,
                         text="\n".join(lines[2:])))
    return cues


def _card(cue, canvas, font, position):
    """文字の実際の外接枠を測ってから、絵に収まる大きさの帯だけを作る。"""
    width, height = canvas
    pad = max(3, font.size // 3)
    gap = max(2, font.size // 5)
    opts = dict(font=font, spacing=gap, align="center")
    box = ImageDraw.Draw(Image.new("L", (1, 1))).multiline_textbbox((0, 0), cue["text"], **opts)
    w, h = box[2]-box[0]+4*pad, box[3]-box[1]+2*pad
    margin = max(pad, height // 18)
    if w > width-2*pad or h > height-2*margin:
        raise ValueError(f"字幕{cue['number']}: 画面に収まりません。改行か文字サイズを調整してください")
    x = (width-w)//2
    y = margin if position == "top" else height-margin-h
    card = Image.new("RGBA", (w, h))
    draw = ImageDraw.Draw(card)
    draw.rounded_rectangle((0, 0, w-1, h-1), radius=pad, fill=(8, 14, 24, 202))
    draw.multiline_text((2*pad-box[0], pad-box[1]), cue["text"], fill="white", **opts)
    return card, (x, y, x+w, y+h)


def burn(source, srt, dest, *, size=28, position="bottom", fade=0, font=None):
    """SRTとWAVを元のバイト列のまま控え、字幕付きPNGと試写をまとめて保存する。"""
    source, srt, dest = map(Path, (source, srt, dest))
    if not _int(size, 8, 256) or position not in ("top", "bottom") or not _int(fade, 0, 120):
        raise ValueError("文字サイズは8〜256、位置はtopかbottom、フェードは0〜120コマです")
    if os.path.lexists(dest):
        raise FileExistsError("出力先が既にあります")
    _folder(dest.parent, "出力先の親")
    if dest.resolve().is_relative_to(source.resolve()):
        raise ValueError("元のカット内には保存できません")
    seen = {}
    cut = _load(source, seen)
    fps, total, canvas = cut["fps"], cut["count"], cut["size"]
    with _open(srt, seen) as f:
        raw = f.read(MAX_JSON+1)
    cues = parse(raw, fps, total)
    face = video.font(size, font)
    for cue in cues:
        _, bounds = _card(cue, canvas, face, position)
        cue["box"] = list(bounds)
    with cut_audio._workspace(dest.parent) as work:
        out = work.mkdir(work.folder / "titles")
        media = work.mkdir(out / "media")
        work.write(out / "titles.srt", raw)
        sound = None
        if cut["channels"]:
            sound = media / "halo.wav"
            limit = 2 * cut["channels"] * _pos(total, fps) + MAX_JSON
            with _open(cut["media"] / "halo.wav", seen) as f:
                if os.fstat(f.fileno()).st_size > limit:
                    raise ValueError("WAVの付加情報が大きすぎます")
                work.write(sound, f.read(limit))
        written = 0

        def stream():
            nonlocal written
            pending = iter(cues)
            cue = next(pending)
            for i in range(total):
                if cue and i == cue["stop"]:
                    cue = next(pending, None)
                name = f"halo_{i:04d}.png"
                picture = Image.fromarray(_image(cut["media"] / name, canvas, seen))
                if cue and i >= cue["start"]:
                    if i == cue["start"]:
                        card, box = _card(cue, canvas, face, position)
                    duration = cue["stop"] - cue["start"]
                    ramp = min(fade, (duration-1)//2) + 1
                    k = min(ramp, i+1-cue["start"], cue["stop"]-i)
                    alpha = card.getchannel("A")
                    if k < ramp:
                        alpha = alpha.point(lambda a: a*k/ramp)
                    picture.paste(card, box, alpha)
                work.png(media / name, picture)
                written += 1
                yield np.asarray(picture)

        made = cut_audio._write_preview(out / "preview.mp4", stream(), fps, audio=sound)
        work.remember(out / "preview.mp4")
        if (written != total or not (out / "preview.mp4").is_file() or
                made["frames"] != total or tuple(made["size"]) != canvas):
            raise RuntimeError("字幕付きの試写が指定コマ数・寸法で完成していません")
        info = dict(path="preview.mp4", size=list(canvas), fps=fps, frames=total,
                    audio=bool(sound), fframes=True, titles=dict(source="titles.srt", size=size,
                    position=position, fade=fade, cues=[{k:v for k,v in c.items() if k != "text"}
                                                       for c in cues]))
        work.write(out / "halo_cut.rs", _rust(*canvas, fps, total, bool(sound)))
        work.write(out / "cut.json", json.dumps(info, indent=2))
        _recheck([cut], seen)
        if os.path.lexists(dest):
            raise FileExistsError("出力先が既にあります")
        work.publish(out, dest)
    return info


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("source", "srt", "dest"):
        p.add_argument(name, type=Path)
    p.add_argument("--font", type=Path)
    p.add_argument("--size", type=int, default=28)
    p.add_argument("--fade", type=int, default=0)
    p.add_argument("--position", choices=("top", "bottom"), default="bottom")
    try:
        print(json.dumps(burn(**vars(p.parse_args(argv)))))
    except (OSError, ValueError, RuntimeError) as exc:
        p.error(getattr(exc, "strerror", None) or str(exc))


if __name__ == "__main__":
    main()
