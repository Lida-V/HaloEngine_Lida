"""切り出し済みの無音mp4へ、元動画の同じ区間または編集済みWAVの音声を付ける。

公開関数は attach() だけ。映像は再エンコードせずコピーし、検査に通った
場合だけ無音mp4を置き換える。競合時は保存先と退避先を確認する。
"""
from __future__ import annotations

from contextlib import contextmanager
import json
import math
import numbers
import os
import stat
import subprocess
import sys
import tempfile
from pathlib import Path

from ..file_move import move_new
from . import video
from .video import ffmpeg, ffprobe

SOURCE_SUFFIXES = frozenset({".mov", ".mp4", ".m4v", ".avi", ".mkv", ".webm"})
SAMPLE_RATE = 48000
AAC_PACKET = 1024 / SAMPLE_RATE  # AACの1パケット (秒)
_EPS = 0.001  # コンテナの時刻の丸め (秒)
# 拡張子を偽ったプレイリスト等から、別ファイルや通信先を開かせない。
_INPUT_GUARD = [
    "-protocol_whitelist", "file",
    "-format_whitelist", "mov,mp4,matroska,webm,avi",
]


class CutAudioError(RuntimeError):
    """音声の付加または検査に失敗した。"""


class _ChangedMovie(CutAudioError):
    """作業先に別の保存があるので、呼び出し側でも削除しない。"""


class _CheckedOutput:
    """WAVの長さの書き直しも含め、書いた範囲を同じファイルから読み戻す。"""
    def __init__(self, stream, path):
        self.stream = stream
        self.path = path
        self.size = 0

    def tell(self):
        return self.stream.tell()

    def seek(self, *args):
        return self.stream.seek(*args)

    def flush(self):
        self.stream.flush()

    def write(self, data):
        raw = memoryview(data).cast("B")
        start = self.tell()
        if self.stream.write(raw) != len(raw) or self.tell() != start + len(raw):
            raise _ChangedMovie(f"試写のデータを最後まで書き込めませんでした（{self.path}）")
        self.seek(start)
        for i in range(0, len(raw), 65536):
            part = raw[i:i+65536]
            if self.stream.read(len(part)) != part:
                raise _ChangedMovie(f"試写の書き込み内容が一致しません（{self.path}）")
        self.size = max(self.size, start + len(raw))
        return len(raw)


class _CutWork:
    """中断時に取り消せるよう、自分で書き終えた出力とフォルダだけを記録する。"""
    def __init__(self, folder):
        self.folder = folder
        self.dirs = {folder: folder.lstat()}
        self.files = {}

    def mkdir(self, path):
        path.mkdir()
        self.dirs[path] = path.lstat()
        return path

    def remember(self, path):
        state = video._file_state(path, writing=True)
        if state is None:
            raise RuntimeError(f"試写の出力がありません（{path}）")
        self.files[path] = state

    @contextmanager
    def create(self, path):
        # 連番・音声・編集表の作成中に同名の別保存が入っても上書きしない。
        with path.open("x+b") as f:
            output = _CheckedOutput(f, path)
            yield output
            f.flush()
            written = os.fstat(f.fileno())
            if written.st_size != output.size:
                raise _ChangedMovie(f"試写の書き込み後に長さが変わりました（{path}）")
        current = path.lstat()
        if (not os.path.samestat(written, current) or current.st_size != written.st_size
                or not stat.S_ISREG(current.st_mode) or current.st_nlink != 1
                or (os.name != "nt" and video._stat_key(written) != video._stat_key(current))):
            raise _ChangedMovie(f"試写の書き出し中に変更されました（{path}）")
        self.files[path] = video._stat_key(current)

    def png(self, path, image):
        # MP4は元の画素から直接作るので、正常な動画でも連番の破損は分からない。
        from ..diagnostic import png_bytes
        try:
            raw = png_bytes(image)
        except (OSError, SyntaxError, ValueError) as error:
            raise CutAudioError(f"試写のPNGを確認できません（{path}、{error}）") from error
        self.write(path, raw)

    def write(self, path, data):
        with self.create(path) as output:
            output.write(data.encode("utf8") if isinstance(data, str) else data)

    def _same_dirs(self):
        return all(os.path.samestat(initial, path.lstat()) for path, initial in self.dirs.items())

    @staticmethod
    def _check_tree(dirs, files):
        # 親から順に実体を確かめ、後から入ったファイルも検出する。
        for folder, initial in dirs.items():
            if not os.path.samestat(initial, folder.lstat()):
                raise _ChangedMovie(f"試写のフォルダが変わりました（{folder}）")
            for path in folder.iterdir():
                if path not in dirs and path not in files:
                    raise _ChangedMovie(f"試写のフォルダに別の保存があります（{path}）")
        for path, initial in files.items():
            _unchanged(path, initial, writing=True)

    def publish(self, out, dest):
        self._check_tree(self.dirs, self.files)
        # 検査を終えてから改名する間にも、開いたままの素材に保存が届く。
        dirs = {dest / p.relative_to(out): s for p, s in self.dirs.items() if p != self.folder}
        files = {dest / p.relative_to(out): s for p, s in self.files.items()}
        try:
            move_new(out, dest)
        except OSError as error:
            if not os.path.lexists(out):
                raise _ChangedMovie(f"試写の移動結果を確認してください（{dest}、{error}）") from error
            raise
        try:
            self._check_tree(dirs, files)
        except (OSError, ValueError, _ChangedMovie) as error:
            # 移動先が既に別の作品かもしれない。消したり元へ戻したりしない。
            raise _ChangedMovie(f"移動後の試写を確認してください（{dest}、{error}）") from error

    def clean(self, *, empty_only=False):
        try:
            if empty_only:
                if not os.path.samestat(self.dirs[self.folder], self.folder.lstat()):
                    return False
                self.folder.rmdir()
                return True
            if not self._same_dirs():
                return False
            for path, initial in self.files.items():
                if video._file_state(path, writing=True) == initial:
                    path.unlink()
            for folder in reversed(self.dirs):
                folder.rmdir()
            return True
        except (OSError, ValueError):
            return False


@contextmanager
def _workspace(parent):
    """試写・編集に共通の作業場所。別の保存があれば元の場所に残す。"""
    folder = Path(tempfile.mkdtemp(dir=parent, prefix=".cut_work_"))
    work = _CutWork(folder)
    try:
        yield work
    except BaseException as error:
        if not work.clean(empty_only=isinstance(error, _ChangedMovie)):
            error.add_note(f"別の保存がないか確認してください（{folder}）")
        raise
    else:
        # 完成したフォルダは移動済み。後から入った物は消さない。
        if not work.clean(empty_only=True):
            raise _ChangedMovie(f"試写を移動しました。残った作業場所を確認してください（{folder}）")


def _number(name, value):
    if isinstance(value, bool) or not isinstance(value, numbers.Real):
        raise ValueError(f"{name} は数値で指定してください")
    try:
        value = float(value)
    except OverflowError:
        value = math.inf
    if not math.isfinite(value):
        raise ValueError(f"{name} は有限の数値で指定してください")
    return value


def _local_file(name, value, suffixes):
    """ローカルの通常ファイルだけを絶対パスにして返す。"""
    try:
        raw = os.fspath(value)
    except TypeError:
        raise ValueError(f"{name} はパスで指定してください") from None
    if not isinstance(raw, str) or not raw or "\0" in raw:
        raise ValueError(f"{name} のパスが不正です")
    if "://" in raw or raw.replace("\\", "/").startswith("//"):
        raise ValueError(f"{name} はローカルファイルで指定してください")
    try:
        path = Path(raw).resolve(strict=True)
        regular = stat.S_ISREG(path.stat().st_mode)
    except (OSError, RuntimeError):
        raise ValueError(f"{name} を開けません") from None
    # リンクやドライブの解決先がネットワーク共有の場合も拒否する。
    if str(path).replace("\\", "/").startswith("//"):
        raise ValueError(f"{name} はローカルファイルで指定してください")
    if not regular:
        raise ValueError(f"{name} は通常ファイルで指定してください")
    if path.suffix.lower() not in suffixes:
        raise ValueError(f"{name} の拡張子に対応していません")
    return path


def _snapshot(path):
    info = os.stat(path)
    return info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns


def _url(path):
    return "file:" + str(path)


def _run(command, label, timeout):
    # 標準エラーにはパス (個人名を含み得る) が出るため、例外へ転記しない。
    try:
        done = subprocess.run(
            command,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            timeout=timeout,
            check=False,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
    except subprocess.TimeoutExpired:
        raise CutAudioError(f"{label}が時間切れになりました") from None
    except OSError:
        raise CutAudioError(f"{label}を起動できません") from None
    if done.returncode != 0:
        raise CutAudioError(f"{label}に失敗しました (終了コード {done.returncode})")
    return done.stdout


def _probe(path, label, timeout, packets=False):
    entries = (
        "format=start_time,duration"
        ":stream=index,codec_type,codec_name,width,height,"
        "sample_rate,channels,start_time,duration"
    )
    command = [ffprobe(), "-v", "error", *_INPUT_GUARD]
    if packets:
        entries += ":packet=stream_index,pts_time,flags,data_hash"
        command += ["-show_packets", "-show_data_hash", "md5"]
    command += ["-show_entries", entries, "-of", "json", "-i", _url(path)]
    try:
        data = json.loads(_run(command, label, timeout))
    except ValueError:
        raise CutAudioError(f"{label}の結果を読めません") from None
    if not isinstance(data, dict) or not data.get("streams"):
        raise CutAudioError(f"{label}でストリームが見つかりません")
    return data


def _seconds(value, label):
    try:
        result = float(value)
    except (TypeError, ValueError):
        result = math.nan
    if not math.isfinite(result):
        raise CutAudioError(f"{label}を確認できません")
    return result


def _video_packets(info, stream, label):
    """(PTS, フラグ, 内容ハッシュ) をファイル内の順で返す。"""
    result = []
    for packet in info.get("packets", []):
        if packet.get("stream_index") == stream["index"]:
            digest = packet.get("data_hash")
            if not digest:
                raise CutAudioError(f"{label}の内容を確認できません")
            result.append((_seconds(packet.get("pts_time"), f"{label}の時刻"),
                           packet.get("flags"), digest))
    return result


def _check_silent(info, fps, count):
    streams = info["streams"]
    if len(streams) != 1 or streams[0].get("codec_type") != "video":
        raise CutAudioError("無音mp4は映像1本だけである必要があります")
    packets = _video_packets(info, streams[0], "無音mp4")
    if len(packets) != count:
        raise CutAudioError(
            f"無音mp4のフレーム数が違います (期待 {count}、実際 {len(packets)})")
    # Bフレームの格納順と表示順は異なる。比較用だけ時刻順にし、原順は合成後の照合に残す。
    times = sorted(packet[0] for packet in packets)
    for i, t in enumerate(times[1:], 1):
        if t == times[i - 1] or abs((t - times[0]) - i / fps) > 0.5 / fps:
            raise CutAudioError(f"無音mp4の{i + 1}コマ目の時刻が指定のfpsと一致しません")
    return streams[0], packets


def _check_output(info, before_stream, before, duration, fps):
    """合成結果を検査し、音声ストリームの情報と長さを返す。"""
    streams = info["streams"]
    if [s.get("codec_type") for s in streams] != ["video", "audio"]:
        raise CutAudioError("合成結果のストリーム構成が不正です")
    video, audio = streams
    if any(video.get(k) != before_stream.get(k)
           for k in ("codec_name", "width", "height")):
        raise CutAudioError("合成結果の映像形式が変わっています")

    after = _video_packets(info, video, "合成結果")
    if len(after) != len(before):
        raise CutAudioError("合成結果のフレーム数が変わっています")
    zero_before = min(p[0] for p in before)
    zero_after = min(p[0] for p in after)
    if abs(zero_after) > 0.5 / fps:
        raise CutAudioError("合成結果の映像の開始時刻がずれています")
    for old, new in zip(before, after):
        if old[1:] != new[1:]:
            raise CutAudioError("合成結果の映像データが変わっています")
        if abs((old[0] - zero_before) - (new[0] - zero_after)) > _EPS:
            raise CutAudioError("合成結果の映像の時刻が変わっています")

    if audio.get("codec_name") != "aac" or str(
            audio.get("sample_rate")) != str(SAMPLE_RATE):
        raise CutAudioError("合成結果の音声形式が不正です")
    tolerance = AAC_PACKET + _EPS
    if abs(_seconds(audio.get("start_time"), "音声の開始時刻")) > tolerance:
        raise CutAudioError("合成結果の音声の開始時刻がずれています")
    audio_duration = _seconds(audio.get("duration"), "音声の長さ")
    if abs(audio_duration - duration) > tolerance:
        raise CutAudioError("合成結果の音声の長さが一致しません")
    total = _seconds(info.get("format", {}).get("duration"), "合成結果の長さ")
    if abs(total - duration) > tolerance:
        raise CutAudioError("合成結果の長さが一致しません")
    return audio, audio_duration


def _check_samples(track, seconds, samples):
    if (round(seconds * SAMPLE_RATE) != samples
            or abs(_seconds(track.get("start_time"), "音声の開始時刻")) > 1 / SAMPLE_RATE):
        raise CutAudioError("試写の音声の開始位置または標本数が映像と一致しません")


def _remember(files, path):
    state = video._file_state(path)
    if state is None or not state[2]:
        raise CutAudioError(f"音声合成の作業ファイルがありません、または空です（{path}）")
    files[path] = state
    return state


def _check_mux(files, path, count):
    # ffprobeが音声の末尾欠損を見逃す場合も、MP4の各標本が収まるか照合する。
    state = _remember(files, path)
    try:
        checked = video._check_movie(path, "試写の音声合成", audio=True, frames=count)
        if checked != state:
            raise _ChangedMovie(f"音声合成中に動画が変更されました（{path}）")
        video._sync_output(path, checked, "音声を付けた試写")
    except _ChangedMovie:
        raise
    except RuntimeError as exc:
        raise CutAudioError(str(exc)) from exc
    return state


def _unchanged(path, expected, *, moved=False, writing=False):
    # 検査前後は変更時刻も照合し、改名で変わるctimeだけは移動後の比較から外す。
    try:
        now = video._file_state(path, writing=writing)
    except PermissionError as error:
        raise _ChangedMovie(str(error)) from error
    except (OSError, ValueError) as error:
        raise _ChangedMovie(f"処理中にファイルを確認できなくなりました（{path}）") from error
    if now is None or (now[:-1] != expected[:-1] if moved else now != expected):
        raise _ChangedMovie(f"処理中にファイルが変更されました（{path}）")


def _write_preview(path, frames, fps, *, audio):
    """編集用の一時フォルダ内で、完成済みの48 kHz WAVを最後まで使って試写を作る。"""
    if path.exists() or path.is_symlink():
        raise FileExistsError(path)
    if audio is None:
        return video.write(path, frames, fps)

    # 映像と音声を同時に -shortest で止めると、末尾のAACパケットが欠ける。
    # WAVは編集側で必要な標本数にそろえてある。リミッターの遅延も末尾まで回収する。
    wav = _local_file("halo.wav", audio, {".wav"})
    state = _snapshot(wav)
    with video._video_staging(path.parent, "試写", prefix=".cut_mux_", changed=_ChangedMovie) as work:
        folder, files, check_folder = work
        silent = folder / "silent.mp4"
        output = folder / "preview.mp4"
        made = video.write(silent, frames, fps)
        check_folder()
        before = _remember(files, silent)
        count = made["frames"]
        duration = count / fps
        timeout = 120 + 4 * duration
        stream, packets = _check_silent(
            _probe(silent, "試写映像の確認", timeout, packets=True), fps, count)
        check_folder()
        _run([
            ffmpeg(), "-v", "error", "-nostdin", "-n",
            *_INPUT_GUARD, "-i", _url(silent),
            "-protocol_whitelist", "file", "-f", "wav", "-i", _url(wav),
            "-map", "0:v:0", "-map", "1:a:0", "-map_metadata", "-1",
            "-c:v", "copy", "-af", "aformat=sample_fmts=fltp:channel_layouts=stereo,"
            "alimiter=limit=0.95:level=false:latency=1",
            "-c:a", "aac", "-b:a", "192k", "-ar", str(SAMPLE_RATE),
            "-movie_timescale", str(SAMPLE_RATE), "-movflags", "+faststart", _url(output),
        ], "試写の音声合成", timeout)
        check_folder()
        checked = _check_mux(files, output, count)
        track, seconds = _check_output(
            _probe(output, "試写の確認", timeout, packets=True),
            stream, packets, duration, fps)
        _check_samples(track, seconds, round(count * SAMPLE_RATE / fps))
        if _snapshot(wav) != state:
            raise CutAudioError("合成中に編集済みの音声が変更されました")
        if path.exists() or path.is_symlink():
            raise FileExistsError(path)
        _unchanged(silent, before)
        check_folder()
        _unchanged(output, checked)
        move_new(output, path)
        _unchanged(path, checked, moved=True)
    return dict(made, path=str(path))


def attach(source, silent, *, start, fps, count):
    """source の start 秒からの音声を silent に付け、JSON化できる辞書を返す。

    start は、映像を切る ffmpeg の「入力側 -ss」と同じ、コンテナ先頭からの
    秒数。音声の遅れや途中の欠落は無音で補い、長さを count / fps に揃える。
    音声がなければ silent に触れず {"audio": False, ...} を返す。
    引数の誤りは ValueError、処理と検査の失敗は CutAudioError。
    保存後の競合や片付けの失敗では、保存先と表示された作業先を確認する。
    """
    start = _number("start", start)
    fps = _number("fps", fps)
    if start < 0:
        raise ValueError("start は0以上で指定してください")
    if not 0 < fps <= 1000:
        raise ValueError("fps は0より大きく1000以下で指定してください")
    if (isinstance(count, bool) or not isinstance(count, numbers.Integral)
            or count <= 0):
        raise ValueError("count は1以上の整数で指定してください")
    count = int(count)
    try:
        duration = count / fps
    except OverflowError:
        duration = math.inf
    if start > 1e8 or duration > 86400:
        raise ValueError("start または区間の長さが大きすぎます")

    source_path = _local_file("source", source, SOURCE_SUFFIXES)
    silent_path = _local_file("silent", silent, {".mp4"})
    if os.path.islink(silent):
        raise ValueError("silent にリンクは指定できません")
    if os.path.samefile(source_path, silent_path):
        raise ValueError("source と silent に同じファイルは指定できません")

    source_before = _snapshot(source_path)
    silent_before = _snapshot(silent_path)
    timeout = 120 + 4 * duration
    result = {
        "audio": False,
        "reason": None,
        "start": start,
        "fps": fps,
        "count": count,
        "duration": duration,
    }

    info = _probe(source_path, "元動画の確認", timeout)
    kinds = [s.get("codec_type") for s in info["streams"]]
    if "video" not in kinds:
        raise CutAudioError("元動画に映像がありません")
    if "audio" not in kinds:
        result["reason"] = "元動画に音声がありません"
        return result
    _unchanged(silent_path, silent_before, writing=True)
    # 長さを記録しないコンテナもあるため、分かる場合だけ範囲外を拒否する。
    length = info.get("format", {}).get("duration")
    if length is not None and start >= _seconds(length, "元動画の長さ"):
        raise ValueError("start が元動画の長さを超えています")

    silent_stream, silent_packets = _check_silent(
        _probe(silent_path, "無音mp4の確認", timeout, packets=True), fps, count)

    samples = max(1, round(count * SAMPLE_RATE / fps))
    # first_pts=0 で先頭の遅れを、async=1 で途中の欠落を無音に置き換える。
    audio_filter = (
        f"aresample={SAMPLE_RATE}:async=1:min_hard_comp=0.02:first_pts=0,"
        f"aformat=sample_rates={SAMPLE_RATE}:channel_layouts=mono|stereo,"
        f"apad=whole_len={samples},atrim=end_sample={samples},"
        "asetpts=N/SR/TB"
    )
    with video._video_staging(silent_path.parent, "音声の合成", prefix=".cut_audio_", changed=_ChangedMovie) as work:
        folder, files, check_folder = work
        output = folder / "muxed.mp4"
        _run([
            ffmpeg(), "-v", "error", "-nostdin", "-n",
            *_INPUT_GUARD, "-i", _url(silent_path),
            *_INPUT_GUARD, "-ss", f"{start:.6f}", "-i", _url(source_path),
            "-map", "0:v:0", "-map", "1:a:0",
            # 元動画のタグ (撮影者・位置など) は持ち込まない。
            "-map_metadata", "0", "-map_metadata:s:v:0", "0:s:v:0",
            "-map_chapters", "-1",
            "-c:v", "copy",
            "-af", audio_filter,
            "-c:a", "aac", "-b:a", "192k", "-ar", str(SAMPLE_RATE),
            # ミリ秒に丸めると1コマの試写でも末尾が最大47標本欠ける。
            "-movie_timescale", str(SAMPLE_RATE), "-movflags", "+faststart", "-f", "mp4", _url(output),
        ], "音声の合成", timeout)
        check_folder()
        checked = _check_mux(files, output, count)
        audio, audio_duration = _check_output(
            _probe(output, "合成結果の確認", timeout, packets=True),
            silent_stream, silent_packets, duration, fps)
        _check_samples(audio, audio_duration, samples)
        if _snapshot(source_path) != source_before:
            raise CutAudioError("処理中に元動画が変更されました")
        _unchanged(silent_path, silent_before, writing=True)
        check_folder()
        _unchanged(output, checked)
        if sys.platform == "darwin":
            try:
                video._replace_movie_mac(output, silent_path, checked, silent_before)
            except RuntimeError as error:
                raise _ChangedMovie(str(error)) from error
        else:
            os.replace(output, silent_path)
        _unchanged(silent_path, checked, moved=True)

    result.update({
        "audio": True,
        "codec": "aac",
        "sample_rate": SAMPLE_RATE,
        "channels": int(audio["channels"]),
        "audio_duration": audio_duration,
    })
    return result
