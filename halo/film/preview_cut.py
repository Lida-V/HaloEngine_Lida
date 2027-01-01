# Copyright (c) 2026 Lida
"""動画の指定時刻から試写用カットを作る。既定は無音。元の動画と編集データは変更しない。"""
import argparse
import json
from pathlib import Path
import subprocess
import tempfile

import numpy as np
from PIL import Image

from . import video
from .analog import analog
from .cut_audio import _snapshot, _workspace
from .cut_join import _load as _check_edit_media


def _frames(source, decoder, start, fps, count, width):
    # 入力側でシーク。短い試写だけを読み、動画全体を展開しない。
    formats = {".mp4": "mov", ".mov": "mov", ".m4v": "mov", ".mkv": "matroska",
               ".webm": "matroska", ".avi": "avi"}
    fmt = formats.get(source.suffix.lower())
    if not source.is_file() or not fmt:
        raise ValueError("mp4・mov・m4v・mkv・webm・aviの動画ファイルを指定してください")
    with tempfile.TemporaryDirectory() as temp:
        cmd = [decoder, "-nostdin", "-v", "error", "-xerror", "-protocol_whitelist", "file",
               "-ss", str(start), "-f", fmt, "-i", str(source.resolve()), "-map", "0:v:0",
               "-an", "-sn", "-vf", f"fps={fps},scale={width}:{width}:force_original_aspect_ratio=decrease:force_divisible_by=2,setsar=1",
               "-frames:v", str(count), "-pix_fmt", "rgb24", "-threads", "1", str(Path(temp)/"%06d.png")]
        run = subprocess.run(cmd, stderr=subprocess.PIPE, timeout=120)
        if run.returncode:
            raise RuntimeError(run.stderr.decode("utf8", "replace")[-600:])
        for i in range(count):
            file = Path(temp) / f"{i+1:06d}.png"
            if not file.exists():
                raise ValueError(f"指定区間に必要なコマがありません（要求{count}、取得{i}）")
            with Image.open(file) as im:
                yield np.array(im.convert("RGB"))


def _rust(w, h, fps, count, sound=False):
    # 素材名とサイズだけを埋め込み、プロジェクト名やローカルパスを含めない。
    audio = ('fframes::AudioMap::from([("halo.wav", fframes::AudioTimestamp::Second(0.)'
             f'..fframes::AudioTimestamp::Second({count}.0 / {fps}.0))])'
             if sound else 'fframes::AudioMap::none()')
    return f'''#[derive(Debug)]
pub struct HaloCut;

impl fframes::Video for HaloCut {{
    const FPS: usize = {fps};
    const WIDTH: usize = {w};
    const HEIGHT: usize = {h};

    fn duration(&self) -> fframes::Duration<'_> {{
        fframes::Duration::Seconds({count}.0 / {fps}.0)
    }}

    fn audio(&self) -> fframes::AudioMap<'_> {{ {audio} }}

    fn render_frame(&self, frame: fframes::Frame, ctx: &fframes::FFramesContext) -> fframes::Svgr<'_> {{
        let name = format!("halo_{{:04}}.png", frame.index.min({count-1}));
        let image = ctx.get_image(&name).expect("missing Halo frame");
        fframes::svgr!(
            <svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}"
                 width={{ctx.current_video_size.width}} height={{ctx.current_video_size.height}}>
                <image href={{image.href()}} width="{w}" height="{h}" />
            </svg>
        )
    }}
}}
'''


def preview(source, dest, *, style="vhs", start=0., fps=24, count=12, width=640,
            strength=1., end=None, seed=0, decoder=None, rust=False, audio=False):
    """長辺をwidthにそろえ、効果の強さを指定した両端の間で線形補間する。"""
    end = strength if end is None else end
    for v, minimum, maximum in ((fps, 1, 120), (count, 1, 240), (width, 16, 1920)):
        if type(v) is not int or not minimum <= v <= maximum:
            raise ValueError("fpsは1〜120、コマ数は1〜240、長辺は16〜1920")
    for v, limit in ((start, 86400), (strength, 1), (end, 1)):
        if type(v) not in (int, float) or not 0 <= v <= limit:
            raise ValueError("開始秒は0〜86400、強さは0〜1")
    if style not in ("vhs", "crt", "film") or type(seed) is not int:
        raise ValueError("効果と乱数の種を確認してください")
    if decoder is not None and not Path(decoder).is_file():
        raise ValueError("指定された復号用のffmpegがありません")
    if type(audio) is not bool:
        raise ValueError("audio は真偽値で指定してください")
    exe = str(Path(decoder).resolve()) if decoder else video.ffmpeg()
    source = Path(source)
    before = _snapshot(source)

    def check_source():
        if _snapshot(source) != before:
            raise RuntimeError("試写中に元の動画が変更されました")

    dest = Path(dest)
    if dest.exists() or dest.is_symlink():
        raise FileExistsError(dest)
    with _workspace(dest.parent) as work:
        out = work.mkdir(work.folder / "cut")
        if rust:
            work.mkdir(out / "media")
        def stream():
            for i, rgb in enumerate(_frames(source, exe, start, fps, count, width)):
                t = i / max(count-1, 1)
                frame = analog(rgb, round(start*fps) + i, style=style,
                               strength=(1-t)*strength+t*end, seed=seed)
                if i == 0:
                    work.png(out/"compare.png", Image.fromarray(np.concatenate([rgb, frame], axis=1)))
                if rust:
                    work.png(out/"media"/f"halo_{i:04d}.png", Image.fromarray(frame))
                yield frame
        result = video.write(out/"preview.mp4", stream(), fps)
        check_source()
        work.remember(out / "preview.mp4")
        result.update(path="preview.mp4", start=start, fps=fps, style=style, strength=strength,
                      end=end, seed=seed, audio=False, decoder=Path(exe).name, fframes=rust)
        if audio:
            from .cut_audio import attach
            check_source()
            info = attach(source, out/"preview.mp4", start=start, fps=fps, count=count)
            work.remember(out / "preview.mp4")
            result.update(audio=info["audio"], audio_info=info)
        if rust:
            if result["audio"]:
                # AACの末尾パディングを連番の長さで切る。
                samples = round(count * 48000 / fps)
                subprocess.run([video.ffmpeg(), "-v", "error", "-xerror", "-nostdin", "-n",
                                "-i", str(out/"preview.mp4"), "-map", "0:a:0", "-map_metadata", "-1",
                                "-af", f"apad=whole_len={samples},atrim=end_sample={samples}",
                                "-c:a", "pcm_s16le", str(out/"media"/"halo.wav")],
                               check=True, timeout=120)
                work.remember(out / "media" / "halo.wav")
            work.write(out/"halo_cut.rs", _rust(*result["size"], fps, count, result["audio"]))
        work.write(out/"cut.json", json.dumps(result, ensure_ascii=False, indent=2))
        if rust:
            # 連結と同じ条件で、連番の終端とWAVの最後の標本まで確かめる。
            _check_edit_media(out, {})
        check_source()
        work.publish(out, dest)
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", type=Path)
    p.add_argument("dest", type=Path, help="新しい保存先フォルダ")
    p.add_argument("--style", choices=("vhs", "crt", "film"), default="vhs")
    p.add_argument("--decoder", type=Path, help="信頼できる外部のffmpeg実行ファイル（復号専用）")
    p.add_argument("--fframes", dest="rust", action="store_true", help="RustのVideo実装とPNG連番も保存")
    p.add_argument("--audio", action="store_true", help="同じ区間の先頭の音声トラックを付ける")
    for k, typ, default in (("start", float, 0.), ("fps", int, 24), ("count", int, 12),
                            ("width", int, 640), ("strength", float, 1.), ("end", float, None),
                            ("seed", int, 0)):
        p.add_argument("--"+k, type=typ, default=default)
    print(json.dumps(preview(**vars(p.parse_args())), ensure_ascii=False))


if __name__ == "__main__":
    main()
