# Copyright (c) 2026 Lida
"""動画の書き出し（ffmpeg へ直接流す。コマを画像ファイルにしない）、場面の切り替え、字幕、音。絵コンテ。"""
import functools, os, re, shutil, stat, subprocess, sys, tempfile, threading
import heapq
import struct
from contextlib import contextmanager, nullcontext
from math import isfinite
from numbers import Integral, Real
from pathlib import Path
import numpy as np
from .. import audio_spec
from ..file_move import parent_guard as _parent_guard
from ..core.geom import ss
from .camera import shot_frames
FFMPEG_CANDIDATES = (
    r"C:\AI\FFmpeg\ffmpeg-master-latest-win64-gpl-shared\bin\ffmpeg.exe",
    r"C:\ffmpeg\bin\ffmpeg.exe",
    r"C:\Program Files\ffmpeg\bin\ffmpeg.exe",
    r"D:\Program Files\ffmpeg.exe",
)
if os.name != "nt":        # 端末へ入れずに使う ffmpeg（engine/setup_linux.py の説明）
    FFMPEG_CANDIDATES = (str(Path(__file__).resolve().parents[2] / "work/OS09/ffmpeg/ffmpeg"),)
if sys.platform == "darwin":   # Finderから起動するとHomebrewの場所がPATHにないことがある
    FFMPEG_CANDIDATES += ("/opt/homebrew/bin/ffmpeg", "/usr/local/bin/ffmpeg")
NON_GPL_ENCODERS = ("h264_mf", "h264_videotoolbox", "libopenh264", "h264_nvenc", "h264_qsv", "h264_amf", "mpeg4")
VIDEO_ENCODERS = ("libx264",) + NON_GPL_ENCODERS
DEVICE_ENCODERS = ("h264_videotoolbox", "h264_mf", "h264_nvenc", "h264_qsv", "h264_amf")
DEFAULT_CRF, DEFAULT_PRESET = 16, "medium"
PREVIEW_CRF, PREVIEW_PRESET = 24, "veryfast"
_ENC_LINE = re.compile(r"^\s*[A-Z\.]{6}\s+([^\s]+)\b")


def _non_gpl_mode(non_gpl=None):
    if non_gpl is not None:
        return bool(non_gpl)
    return os.environ.get("HALO_VIDEO_NON_GPL", "").strip().lower() in ("1", "true", "yes")


def _available_encoders(exe):
    """ffmpeg が持つ対応動画エンコーダの集合を返す。"""
    try:
        r = subprocess.run([str(exe), "-hide_banner", "-encoders"], capture_output=True, text=True, errors="replace", timeout=8)
        if r.returncode != 0:
            return frozenset()
    except (OSError, subprocess.SubprocessError):
        return frozenset()
    found = set()
    wanted = set(VIDEO_ENCODERS)
    for line in r.stdout.splitlines():
        m = _ENC_LINE.match(line)
        if m and m.group(1) in wanted:
            found.add(m.group(1))
    return frozenset(found)


def _has_libx264(exe):
    return "libx264" in _available_encoders(exe)


def _preferred(encoder):
    return os.environ.get("HALO_VIDEO_ENCODER", "").strip() if encoder is None else encoder


def pick_encoder(exe, preferred=None, *, non_gpl=None, probe=None):
    """利用可能な動画エンコーダを1つ選ぶ。既定は libx264 優先、無ければ非GPL/OS標準へフォールバック。"""
    preferred = _preferred(preferred)
    only_non_gpl = _non_gpl_mode(non_gpl)
    avail = _available_encoders(exe)
    order = NON_GPL_ENCODERS if only_non_gpl else VIDEO_ENCODERS
    if preferred:
        if only_non_gpl and preferred == "libx264":
            raise RuntimeError("HALO_VIDEO_NON_GPL が有効なため libx264 は選択できません。")
        if preferred not in VIDEO_ENCODERS:
            raise RuntimeError(f"未対応の動画エンコーダです: {preferred}（対応: {', '.join(order)}）")
        if preferred not in avail:
            listed = ", ".join(e for e in order if e in avail) or "なし"
            raise RuntimeError(f"動画エンコーダ {preferred} はこの ffmpeg に含まれません（利用可能: {listed}）")
        return preferred
    failed = []
    candidates = list(order)
    if os.environ.get("HALO_AUTO_TUNE", "").strip().lower() in ("1", "true", "yes"):
        try:
            from ..core import profile
            prof = profile.load(save=False)
            rec = profile.recommended_video_encoder(
                avail,
                gpu_vendor=prof.get("hardware", {}).get("gpu_vendor", "unknown"),
                os_name=prof.get("hardware", {}).get("os"),
                non_gpl=only_non_gpl,
                priority=prof.get("priority", "balanced"),
            )
            if rec and rec in candidates:
                candidates.remove(rec)
                candidates.insert(0, rec)
        except Exception:
            pass
    for enc in candidates:
        if enc not in avail:
            continue
        if probe is not None and not probe(enc):
            failed.append(enc)
            continue
        return enc
    if failed:
        raise RuntimeError(f"動画エンコーダを起動できません（{', '.join(failed)}）。利用できる代替もありません。")
    raise RuntimeError(
        f"利用可能な動画エンコーダが見つかりません（確認対象: {', '.join(order)}）。"
        "連番PNGとWAV出力は ffmpeg 不要です。"
    )


def _encoder_args(encoder, crf=16, preset="medium"):
    q_100 = str(max(1, min(100, int(round(100 - float(crf) * 2)))))
    if encoder == "libx264":
        return ["-c:v", "libx264", "-preset", preset, "-crf", str(crf)]
    if encoder == "h264_mf":
        return ["-c:v", "h264_mf", "-rate_control", "quality", "-quality", q_100]
    if encoder == "h264_videotoolbox":
        return ["-c:v", "h264_videotoolbox", "-q:v", q_100]
    if encoder == "libopenh264":
        return ["-c:v", "libopenh264", "-b:v", "6M"]
    if encoder == "h264_nvenc":
        return ["-c:v", "h264_nvenc", "-cq", str(crf)]
    if encoder == "h264_qsv":
        return ["-c:v", "h264_qsv", "-global_quality", str(crf)]
    if encoder == "h264_amf":
        return ["-c:v", "h264_amf", "-rc", "cqp", "-qp_i", str(crf), "-qp_p", str(crf)]
    if encoder == "mpeg4":
        return ["-c:v", "mpeg4", "-qscale:v", str(max(2, min(31, int(round(float(crf) / 2)))))]
    raise RuntimeError(f"未対応の動画エンコーダです: {encoder}")


def _stat_key(info, *, mixed=False):
    # Windowsではlstatとfstatでctimeの意味が異なる。両者の照合だけ作成時刻を使う。
    stamp = info.st_ctime_ns
    if mixed and os.name == "nt":
        stamp = getattr(info, "st_birthtime_ns", stamp)
    return info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, stamp


def ffmpeg():
    """設定・実行ファイル・非GPL指定が同じ間だけ、機能の検出結果を使い回す。"""
    candidates = {}
    for name in (os.environ.get("HALO_FFMPEG"), shutil.which("ffmpeg"), *FFMPEG_CANDIDATES):
        if not name:
            continue
        path = Path(name).absolute()
        if path in candidates:
            continue
        try:
            info = path.stat()
        except OSError:
            candidates[path] = None
            continue
        candidates[path] = _stat_key(info) if stat.S_ISREG(info.st_mode) else None
    return _find_ffmpeg(tuple(candidates.items()), _non_gpl_mode())


@functools.lru_cache(1)
def _find_ffmpeg(candidates, non_gpl):
    tried, no_enc = [], []
    order = NON_GPL_ENCODERS if non_gpl else VIDEO_ENCODERS
    for path, state in candidates:
        p = str(path)
        tried.append(p)
        if state is None: continue
        avail = _available_encoders(p)
        if any(enc in avail for enc in order): return p
        no_enc.append(p)
    msg = (
        "対応エンコーダを持つ ffmpeg が見つかりません。"
        "連番PNG/WAV出力は ffmpeg 不要です。MP4書き出しには PATH または環境変数 HALO_FFMPEG を設定してください。"
    )
    if no_enc: msg += f"（対応エンコーダ非対応で除外: {', '.join(no_enc)}）"
    msg += f"（確認先: {', '.join(tried)}）"
    raise RuntimeError(msg)


ffmpeg.cache_clear = _find_ffmpeg.cache_clear


def ffprobe():
    """設定または現在のffmpegに対応するffprobeを探す。"""
    env = os.environ.get("HALO_FFPROBE")
    if env and Path(env).is_file(): return str(Path(env).absolute())
    try:
        sib = Path(ffmpeg()).with_name("ffprobe.exe" if os.name == "nt" else "ffprobe")
        if sib.is_file(): return str(sib)
    except RuntimeError:
        pass
    w = shutil.which("ffprobe")
    if w: return w
    raise RuntimeError("ffprobe が見つかりません。PATH または環境変数 HALO_FFPROBE に指定してください。")


def font(size, path=None):
    from PIL import ImageFont
    from ..core import fonts
    if not path: return fonts.font(size)
    if Path(path).is_file(): return ImageFont.truetype(str(path), size)
    raise RuntimeError(f"フォントがありません：{path}")


def _check_audio_source(path, start=0):
    """素材の欠落を描画前に検出し、標本数を検査できたWAVは周波数を返す。"""
    if not path.stat().st_size:
        raise ValueError(f"音声素材が空です: {path}")
    if path.suffix.lower() != ".wav":
        return
    with path.open("rb") as stream:
        return audio_spec.wave_rate(stream, os.fstat(stream.fileno()).st_size, path, start)


def audio_tracks(audio, folder=None):
    """指定を1本ずつ展開。作品の相対パスだけを組み立て、元の設計は変更しない。"""
    if audio is None:
        return
    if isinstance(audio, (str, Path, dict)):
        audio = [audio]
    try:
        tracks = iter(audio)
    except TypeError:
        raise ValueError("audio に音声素材かその一覧を指定してください") from None
    sources = {}
    for i, track in enumerate(tracks):
        a = audio_spec.track_settings(track, i, bool_types=(bool, np.bool_))
        a["path"] = Path(a["path"]) if folder is None else folder / a["path"]
        if not a["path"].is_file():
            raise FileNotFoundError(f"音のファイルがありません: {a['path']}")
        path = a["path"]
        if path not in sources:
            sources[path] = _file_state(path, follow=True)
        rate = _check_audio_source(path, a.get("start", 0))
        audio_spec.check_length(a, i, rate, path)
        _check_source(path, sources[path])
        yield a
    # 場面の準備は一覧を読み終えてから始まる。後続の素材を調べる間の変更も拾う。
    for path, before in sources.items():
        _check_source(path, before)


def _audio(audio, k0=1, *, output=None, files=None):
    """→ (入力の引数, 混ぜる式)。時間は秒、gain は倍率。空の列なら音声なし。"""
    if output is not None:
        files = MovieFiles(output)
    arg, f = [], []
    for i, a in enumerate(audio_tracks(audio)):
        path = a["path"]
        if files is not None:
            files.add(path)
        # file: などで始まる相対名も、検査済みのローカルファイルとして開く。
        arg += ["-protocol_whitelist", "file", "-i", "file:" + str(path.absolute())]
        q = [f"atrim=start={a.get('start', 0):.6f}", "asetpts=PTS-STARTPTS"]
        if "seconds" in a:
            # duration=0 は無制限。復号まで周波数が分からない素材でも、0標本で残り全部を流さない。
            q.append(f"atrim=end={a['seconds']:.6f}")
        q += ["aresample=48000", "aformat=sample_fmts=fltp:channel_layouts=stereo",
              f"volume={a.get('gain', 1):.4f}"]
        if a.get("fade_in"): q.append(f"afade=t=in:d={a['fade_in']:.6f}")
        if a.get("fade_out"): q.append(f"areverse,afade=t=in:d={a['fade_out']:.6f},areverse")
        # 48 kHz にそろえた後なので、ミリ秒への丸めでコマ境界をずらさない。
        if a.get("t"): q.append(f"adelay={round(a['t'] * 48000)}S:all=1")
        f.append(f"[{i + k0}:a]" + ",".join(q) + f"[s{i}]")
    if not f:
        return None
    count = len(f)
    f.append("".join(f"[s{i}]" for i in range(count)) +
             f"amix=inputs={count}:duration=longest:normalize=0,alimiter=limit=0.95:level=false:latency=1,apad[a]")
    return arg, ";".join(f)


def _file_state(path, *, follow=False, writing=False):
    """出力は置換する名前自体、素材は実際に読むリンク先の変更を見分ける。"""
    try:
        s = path.stat() if follow else path.lstat()
    except FileNotFoundError:
        if not follow:
            return None
        raise
    if not follow and (not stat.S_ISREG(s.st_mode) or
                       getattr(s, "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT):
        raise ValueError(f"動画の出力先にはリンクや特殊ファイルを指定できません（{path}）")
    if writing and s.st_nlink > 1:
        raise ValueError(f"動画の出力先にハードリンクで別名が付いています（{path}）")
    if writing and not s.st_mode & 0o222:
        raise PermissionError(f"動画の出力先が読み取り専用です（{path}）")
    return _stat_key(s)


def _check_source(path, before):
    try:
        current = _file_state(path, follow=True)
    except OSError as e:
        raise RuntimeError(f"動画の書き出し中に音声素材を確認できなくなりました（{path}）") from e
    if current != before:
        raise RuntimeError(f"動画の書き出し中に音声素材が変更されたため、保存を中止しました（{path}）")


class MovieFiles:
    """場面の準備や符号化の間に別の保存があれば、元の動画を残す。"""
    def __init__(self, path):
        # Path は未作成のフォルダ名の末尾にある区切りを落とすため、変換前にも確認。
        self.path = Path(path)
        if os.path.basename(path) in ("", ".", "..") or self.path.is_dir():
            raise IsADirectoryError(f"動画の出力先にはファイル名を指定してください（{path}）")
        self.check_parent = _parent_guard(self.path, "動画", RuntimeError)
        self.before = _file_state(self.path, writing=True)
        if self.path.suffix.lower() == ".json":
            raise ValueError(f"作品の設定ファイル名に動画を保存できません。.mp4 を指定してください（{path}）")
        # 一時出力は常にMP4。誤って指定された作品の設計や素材を改名で置き換えない。
        if self.before is not None and self.path.suffix.lower() != ".mp4":
            raise ValueError(f"動画で作品や音声素材を上書きできません。既存の出力先は .mp4 を指定してください（{path}）")
        self.sources = {}

    def add(self, path):
        if path in self.sources:
            return
        if self.path.exists() and self.path.samefile(path):
            raise ValueError(f"動画の出力先と音声素材が同じファイルです: {path}")
        self.sources[path] = _file_state(path, follow=True)

    def check(self):
        self.check_parent()
        for path, before in self.sources.items():
            _check_source(path, before)
        if _file_state(self.path, writing=True) != self.before:
            raise RuntimeError(f"動画の書き出し中に出力先が変更されたため、保存を中止しました（{self.path}）")


def _swap_mac(a, b):
    """途中で片方が消えた場合は交換しない。exFAT・FAT32では、隣へよけて順に移す。"""
    from ..file_move import swap
    swap(a, b)


def _folder_guard(folder, label, changed):
    initial = folder.lstat()

    def check_folder():
        try:
            current = folder.lstat()
        except OSError as exc:
            raise changed(f"{label}の作業フォルダを確認できません（{folder}）") from exc
        if (not stat.S_ISDIR(current.st_mode) or not os.path.samestat(initial, current)
                or getattr(current, "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT):
            raise changed(f"{label}の作業フォルダが変更されました（{folder}）")
        return folder, initial.st_dev, initial.st_ino

    return check_folder


@contextmanager
def _watch_movie_mac(path, expected):
    """改名だけでもctimeが変わるため、交換中の同じ長さ・更新日時の上書きを別に調べる。"""
    import select
    from contextlib import closing

    fd = os.open(path, os.O_EVTONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    try:
        with closing(select.kqueue()) as queue:
            event = select.kevent(fd, filter=select.KQ_FILTER_VNODE, flags=select.KQ_EV_ADD,
                                  fflags=select.KQ_NOTE_WRITE | select.KQ_NOTE_EXTEND)
            queue.control([event], 0, 0)
            if _stat_key(os.fstat(fd)) != expected:
                raise RuntimeError(f"保存直前に動画が変更されました（{path}）")
            yield lambda: bool(queue.control(None, 1, 0))
    finally:
        os.close(fd)


def _replace_movie_mac(tmp, path, checked, before):
    with _watch_movie_mac(path, before) as edited, _watch_movie_mac(tmp, checked) as rewritten:
        _exchange_movie_mac(tmp, path, checked, before, edited, rewritten)


def _exchange_movie_mac(tmp, path, checked, before, edited, rewritten):
    """交換後の両方を確認し、直前に別の保存が入っていたら元へ戻す。"""
    from ..portable import _move_new
    # 巻き戻せなかった旧動画は作業先とは別に保管する。
    folder = Path(tempfile.mkdtemp(dir=path.parent, prefix=".halo-previous-"))
    backup = folder / path.name
    check_folder = _folder_guard(folder, f"動画の退避先（{path}）", RuntimeError)
    try:
        _move_new(tmp, backup)
        check_folder()
        ready = _file_state(backup, writing=True)
        # 改名だけでもctimeは変わる。実体・長さ・更新日時で移動前後を比べる。
        if ready is None or ready[:-1] != checked[:-1] or rewritten():
            raise RuntimeError(f"検査済みの動画が変更されました（{backup}）")
        try:
            if _file_state(path, writing=True) != before:
                raise RuntimeError(f"保存直前に出力先が変更されました（{path}）")
            check_folder()
            if _file_state(backup, writing=True) != ready or rewritten():
                raise RuntimeError(f"保存直前に退避先が変更されました（{backup}）")
            _swap_mac(backup, path)
        except (OSError, ValueError, RuntimeError):
            check_folder()
            if _file_state(backup, writing=True) == ready and not rewritten():
                backup.unlink()
            raise
        check_folder()
        placed = _file_state(path, writing=True)
        if placed is None or placed[:-1] != checked[:-1] or rewritten():
            raise RuntimeError(f"交換後の出力先が変更されました（{path}）")
        # 交換直前の保護や別名の追加は、ctimeを除く照合だけでは気づけない。
        old = backup.lstat()
        previous = _stat_key(old)
        if previous[:-1] != before[:-1] or old.st_nlink > 1 or not old.st_mode & 0o222 or edited():
            if _file_state(path) == placed:
                check_folder()
                if _stat_key(backup.lstat()) != previous:
                    raise RuntimeError(f"復旧直前に退避先が変更されました（{backup}）")
                _swap_mac(backup, path)
                check_folder()
                returned = _file_state(backup, writing=True)
                if returned is not None and returned[:-1] == checked[:-1] and not rewritten():
                    backup.unlink()
            raise RuntimeError(f"交換直前に出力先が変更されました（{path}）")
        if _file_state(path) != placed:
            raise RuntimeError(f"交換中に動画が変更されました（{path}）")
        check_folder()
        # 出力先を確認する間の別保存を消さないよう、片付ける側を最後に照合する。
        if _file_state(backup, writing=True) != previous or edited() or rewritten():
            raise RuntimeError(f"削除直前に退避先が変更されました（{backup}）")
        backup.unlink()
    finally:
        check_folder()
        try:
            folder.rmdir()
        except OSError as e:
            raise RuntimeError(f"退避先に動画が残っています。出力先と退避先を確認してください（{path}、{folder}）") from e


def _mp4_boxes(stream, offset, end):
    """親の範囲内で種類、本文の先頭、末尾を返す。再生データは読み飛ばす。"""
    while offset < end:
        stream.seek(offset)
        header = stream.read(8)
        if len(header) != 8:
            raise ValueError
        size = int.from_bytes(header[:4], "big")
        kind = header[4:]
        minimum = 8
        if size == 1:  # 4 GiBを超える場合などの64ビット長
            extra = stream.read(8)
            if len(extra) != 8:
                raise ValueError
            size = int.from_bytes(extra, "big")
            minimum = 16
        # この書き出しはシーク可能な通常ファイル。長さ未確定のままなら止める。
        if size < minimum or offset + size > end:
            raise ValueError
        yield kind, offset + minimum, offset + size
        offset += size


def _avc_parameters(stream, start, end):
    """avc1 の復号に必要な SPS と PPS を、本文を展開せずにたどる。"""
    stream.seek(start)
    version, lengths, count = struct.unpack(">B3xBB", stream.read(6))
    if version != 1 or lengths not in (0xfc, 0xfd, 0xff) or count & 0xe0 != 0xe0:
        raise ValueError
    count &= 31
    for kind in (7, 8):  # SPS は先頭の個数欄、PPS は SPS 列の直後の個数欄
        if kind == 8:
            if stream.tell() >= end:
                raise ValueError
            count, = struct.unpack(">B", stream.read(1))
        if not count:
            raise ValueError
        for _ in range(count):
            if end - stream.tell() < 3:
                raise ValueError
            length, nal = struct.unpack(">HB", stream.read(3))
            if length < (5 if kind == 7 else 2) or nal & 0x9f != kind or length - 1 > end - stream.tell():
                raise ValueError
            stream.seek(length - 1, 1)
    return (lengths & 3) + 1


def _decoder_descriptor(stream, start, end, codec):
    """この書き出しの esds。各記述子の可変長の欄は、親の末尾を越えない。"""
    stream.seek(start)
    if stream.read(4) != bytes(4):
        raise ValueError

    def descriptor(tag, limit, minimum):
        if stream.tell() >= limit or stream.read(1) != bytes([tag]):
            raise ValueError
        length = 0
        for _ in range(4):
            if stream.tell() >= limit:
                raise ValueError
            value, = struct.unpack(">B", stream.read(1))
            length = (length << 7) | (value & 127)
            if not value & 128:
                stop = stream.tell() + length
                if length < minimum or stop > limit:
                    raise ValueError
                return stop
        raise ValueError

    es = descriptor(3, end, 3)
    # FFmpegで作る単独ファイル。外部URLや別トラックに依存しない。
    if es != end or struct.unpack(">2xB", stream.read(3))[0] & 0xe0:
        raise ValueError
    config = descriptor(4, es, 13)
    if stream.read(2) != (b"\x40\x15" if codec == b"mp4a" else b"\x20\x11"):
        raise ValueError
    stream.seek(11, 1)  # バッファの大きさ・最大と平均のビットレート
    if codec == b"mp4a":
        descriptor(5, config, 2)
        # AudioSpecificConfig は AAC-LC、48 kHz、ステレオ。
        bits, = struct.unpack(">H", stream.read(2))
        if (bits >> 11, (bits >> 7) & 15, (bits >> 3) & 15) != (2, 3, 2):
            raise ValueError
    else:
        descriptor(5, config, 4)
        if stream.read(3) != b"\0\0\1":
            raise ValueError


def _sample_kind(stream, pos, limit, *, size=None):
    """この書き出しでは1トラック1形式。FFmpegが付ける復号用の設定も確かめる。"""
    stream.seek(pos + 4)
    if stream.read(4) != b"\0\0\0\1":
        raise ValueError
    (codec, begin, end), = _mp4_boxes(stream, pos + 8, limit)
    if codec in (b"avc1", b"mp4v"):
        handler, header = b"vide", 78
    elif codec == b"mp4a":
        handler, header = b"soun", 28
    else:
        raise ValueError
    if end - begin < header:
        raise ValueError
    stream.seek(begin + 6)
    if stream.read(2) != b"\0\1":  # 同じファイルのデータを参照
        raise ValueError
    if size is not None:
        # write の本番と下見はコマ数やfpsが同じでも、出力寸法が違う場合がある。
        if handler == b"vide":
            stream.seek(begin + 24)
            if struct.unpack(">HH", stream.read(4)) != size:
                raise ValueError
        else:
            # mp4a のチャンネル数と16.16固定小数の標本化周波数。
            stream.seek(begin + 16)
            if struct.unpack(">H6xI", stream.read(12)) != (2, 48000 << 16):
                raise ValueError
    # avcCの固定部と個数欄、またはesdsの版・フラグと記述子の見出し。
    config, minimum = (b"avcC", 7) if codec == b"avc1" else (b"esds", 6)
    prefix = None
    found = False
    aspect = False
    color = False
    for tag, start, stop in _mp4_boxes(stream, begin + header, end):
        if tag == b"colr" and size is not None and handler == b"vide":
            # FFmpeg は色指定を省くこともある。明記された場合は _video_options と照合する。
            if color or stop - start not in (10, 11):
                raise ValueError
            stream.seek(start)
            mode, primaries, transfer, matrix = struct.unpack(">4sHHH", stream.read(10))
            if (mode, stop - start) not in ((b"nclc", 10), (b"nclx", 11)):
                raise ValueError
            # 原色と行列は BT.709、明るさの曲線は sRGB（13）で書く。曲線が BT.709 の旧版と、指定なしも通す。
            if any(code not in (1, 2) for code in (primaries, matrix)) or transfer not in (1, 2, 13):
                raise ValueError
            if mode == b"nclx" and stream.read(1) != b"\0":  # 限定レンジ
                raise ValueError
            color = True
        if tag == b"pasp" and size is not None and handler == b"vide":
            # 書き出し元の画像は正方画素。指定があれば横と縦の間隔が正で等しいこと。
            if aspect or stop - start != 8:
                raise ValueError
            stream.seek(start)
            horizontal, vertical = struct.unpack(">II", stream.read(8))
            if not horizontal or horizontal != vertical:
                raise ValueError
            aspect = True
        if tag == config:
            if found or stop - start < minimum:
                raise ValueError
            if size is not None and tag == b"avcC":
                prefix = _avc_parameters(stream, start, stop)
            elif size is not None and tag == b"esds":
                _decoder_descriptor(stream, start, stop, codec)
            found = True
    if not found:
        raise ValueError
    return handler, (codec, prefix) if size is not None else None


def _reordered(stream, table, frames, interval):
    """一定間隔の映像の表示順を調べる。同じずれが続く区間はまとめて扱う。"""
    decoded = shown = 0
    pending = {}
    changed = False
    for count, offset in _table_rows(stream, *table):
        if decoded == 0:
            origin = offset
        advance, remainder = divmod(offset - origin, interval)
        first = decoded + advance
        if (not count or remainder or first < shown or first + count > frames
                or first in pending or decoded + count > frames):
            raise ValueError
        changed |= advance != 0
        pending[first] = first + count
        while shown in pending:
            shown = pending.pop(shown)
        decoded += count
    if decoded != frames or shown != frames or pending:
        raise ValueError
    return changed, origin


def _check_data_reference(stream, start, end):
    """この書き出しの参照先は1件だけで、映像も音声も同じMP4内に置く。"""
    (tag, pos, limit), = _mp4_boxes(stream, start, end)
    if tag != b"dref" or limit - pos < 8:
        raise ValueError
    stream.seek(pos)
    if struct.unpack(">II", stream.read(8)) != (0, 1):
        raise ValueError
    (kind, begin, stop), = _mp4_boxes(stream, pos + 8, limit)
    if kind != b"url " or stop - begin != 4:
        raise ValueError
    stream.seek(begin)
    if stream.read(4) != b"\0\0\0\1":  # 自己完結。外部の場所を含まない。
        raise ValueError


def _sample_sizes(stream, start, end, *, fixed_rate=False, size=None):
    """同じstblの標本サイズ・時間・チャンクの各表を照合する。"""
    samples = offsets = mapping = timing = composition = handler = sync = None
    referenced = False
    media = None
    for kind, begin, stop in _mp4_boxes(stream, start, end):
        if size is not None and kind in (b"vmhd", b"smhd"):
            # 映像は通常表示、音声の左右バランスは中央。予約欄も含めて確認する。
            expected = b"\0\0\0\1" + bytes(8) if kind == b"vmhd" else bytes(8)
            stream.seek(begin)
            if media is not None or stop - begin != len(expected) or stream.read(len(expected)) != expected:
                raise ValueError
            media = b"vide" if kind == b"vmhd" else b"soun"
        if kind == b"dinf" and size is not None:
            if referenced:
                raise ValueError
            _check_data_reference(stream, begin, stop)
            referenced = True
        if kind != b"stbl":
            continue
        if samples is not None:
            raise ValueError
        for tag, pos, limit in _mp4_boxes(stream, begin, stop):
            if tag not in (b"stco", b"co64", b"stsc", b"stsz", b"stts", b"stsd", b"ctts", b"stss"):
                continue
            stream.seek(pos)
            if tag == b"ctts":
                if composition is not None or limit - pos < 8:
                    raise ValueError
                version, flags, entries = struct.unpack(">B3sI", stream.read(8))
                if version > 1 or flags != bytes(3) or not entries or limit - pos != 8 + entries * 8:
                    raise ValueError
                composition = pos + 8, entries, ">Ii" if version else ">II"
                continue
            if limit - pos < 8 or stream.read(4) != bytes(4):
                raise ValueError
            if tag == b"stsd":
                if handler is not None:
                    raise ValueError
                handler, layout = _sample_kind(stream, pos, limit, size=size)
                continue
            if tag == b"stsz":
                if samples is not None or limit - pos < 12:
                    raise ValueError
                fixed, count = struct.unpack(">II", stream.read(8))
                if not count or limit - pos != 12 + (0 if fixed else 4 * count):
                    raise ValueError
                samples = count, fixed, pos + 12
                continue
            fmt = {b"stco": ">I", b"co64": ">Q", b"stsc": ">III", b"stts": ">II", b"stss": ">I"}[tag]
            entries, = struct.unpack(">I", stream.read(4))
            if not entries or limit - pos != 8 + struct.calcsize(fmt) * entries:
                raise ValueError
            if tag == b"stss":
                if sync is not None:
                    raise ValueError
                sync = pos + 8, entries, fmt
            elif tag == b"stts":
                if timing is not None:
                    raise ValueError
                timing = pos + 8, entries, fmt
            elif tag == b"stsc":
                if mapping is not None:
                    raise ValueError
                mapping = pos + 8, entries, fmt
            else:
                if offsets is not None:
                    raise ValueError
                offsets = pos + 8, entries, fmt
        if samples is None or offsets is None or mapping is None or not mapping[1] <= offsets[1] <= samples[0]:
            raise ValueError
        # stss が無い場合は全コマから再生できる。ある場合、先頭は1で昇順。
        if sync is not None:
            if sync[1] > samples[0]:
                raise ValueError
            previous = 0
            for (number,) in _table_rows(stream, *sync):
                if not previous < number <= samples[0] or (previous == 0 and number != 1):
                    raise ValueError
                previous = number
        # 音声の末尾などで間隔が変わっても、各標本に時間が一つずつ必要。
        if timing is None or timing[1] > samples[0]:
            raise ValueError
        remaining = samples[0]
        duration = 0
        interval = None
        uniform = True
        for count, delta in _table_rows(stream, *timing):
            if not 0 < count <= remaining or not delta:
                raise ValueError
            if handler == b"vide":
                if interval is not None and delta != interval:
                    uniform = False
                interval = delta
                if fixed_rate and not uniform:
                    raise ValueError
            elif fixed_rate and delta != 1024 and (remaining != 1 or delta > 1024):
                # write の48 kHz AACは最後の1パケットだけ短くなり得る。
                raise ValueError
            remaining -= count
            duration += count * delta
        if remaining:
            raise ValueError
    if handler is None or (size is not None and (not referenced or media != handler)):
        raise ValueError
    extra = origin = 0
    if composition and handler == b"vide" and uniform:
        # FFmpegがBフレームのある下見でmdhdに1コマ分の余白を含める場合がある。
        reordered, origin = _reordered(stream, composition, samples[0], interval)
        if reordered:
            extra = interval
    elif composition and fixed_rate and handler == b"soun":
        raise ValueError  # 書き出したAACに表示順の並べ替えはない。
    return (handler, samples, offsets, mapping, layout), duration, extra, origin


def _table_rows(stream, pos, count, fmt):
    """表を交互に読む。長尺でも1回に読むのは64 KiBまで。"""
    width = struct.calcsize(fmt)
    while count:
        n = min(count, 65536 // width)
        stream.seek(pos)
        block = stream.read(n * width)
        if len(block) != n * width:
            raise ValueError
        yield from struct.iter_unpack(fmt, block)
        pos += len(block)
        count -= n


def _chunk_ranges(stream, samples, offsets, mapping, layout, probes):
    """stscの切り替え位置は1始まり。各チャンクが実際に使う範囲を順に返す。"""
    count, fixed, pos = samples
    # AACは遅延分の先頭パケットに加え、実際に聴こえる先頭も調べる。
    selected = ()
    if layout is not None:
        selected = range(count) if count <= 12 else (0, count // 2, count - 1)
        if count > 12 and layout[0] == b"mp4a":
            selected = (0, 1, count // 2, count - 1)
    sizes = _table_rows(stream, pos, count, ">I")
    rows = _table_rows(stream, *mapping)
    change = next(rows)
    per_chunk = 0
    for i, (begin,) in enumerate(_table_rows(stream, *offsets), 1):
        if change and change[0] == i:
            _, per_chunk, description = change
            if description != 1:
                raise ValueError
            change = next(rows, None)
        if not 0 < per_chunk <= count:
            raise ValueError
        index = samples[0] - count
        count -= per_chunk
        length = fixed * per_chunk
        if fixed:
            for k in selected:
                if index <= k < index + per_chunk:
                    probes.append((begin + (k - index) * fixed, fixed, layout))
        else:
            for k in range(index, index + per_chunk):
                size, = next(sizes)
                if not size:
                    raise ValueError
                if k in selected:
                    probes.append((begin + length, size, layout))
                length += size
        yield begin, begin + length
    if count or change:
        raise ValueError


def _check_sample(stream, pos, length, layout):
    """表が正しくても、映像や音声の本文が欠けていれば旧動画を置き換えない。"""
    codec, prefix = layout
    stream.seek(pos)
    if codec == b"mp4a":
        # AACは無音でも終端の印がある。PCMの無音と違い、全バイト0は欠落。
        while length:
            block = stream.read(min(length, 65536))
            if not block:
                raise ValueError
            if any(block):
                return
            length -= len(block)
        raise ValueError
    if codec == b"mp4v":
        # MPEG-4 Part 2 は先頭のグループ見出しに続いて画面の開始符号が来ることがある。
        block = stream.read(min(length, 256))
        if not block.startswith(b"\0\0\1") or b"\0\0\1\xb6" not in block[:-1]:
            raise ValueError
        return
    # AVC は各NALの長さで次の見出しへ進む。補助情報だけでは画面を復号できない。
    end = pos + length
    picture = False
    while pos < end:
        if end - pos <= prefix:
            raise ValueError
        header = stream.read(prefix + 1)
        n = int.from_bytes(header[:prefix], "big")
        pos += prefix + n
        if len(header) != prefix + 1 or not n or pos > end or header[-1] & 0x80:
            raise ValueError
        if header[-1] & 31 in (1, 5):
            if n < 2:
                raise ValueError
            picture = True
        stream.seek(pos)
    if not picture:
        raise ValueError


def _playback_header(stream, pos, end, *, track):
    """mvhd は時刻の単位、tkhd はトラック番号。長さはどちらも動画全体の単位。"""
    stream.seek(pos)
    version, flags = struct.unpack(">B3s", stream.read(4))
    if version > 1 or end - pos != (84 if track else 100) + version * 12:
        raise ValueError
    stream.seek(pos + 12 + version * 8)
    key, = struct.unpack(">I", stream.read(4))
    if track:
        if flags[-1] & 3 != 3:  # 有効かつ本編で再生するトラック
            raise ValueError
        stream.seek(4, 1)
    duration, = struct.unpack(">Q" if version else ">I", stream.read(8 if version else 4))
    if not key or not duration:
        raise ValueError
    # 全体の速度（16.16）と音量（8.8）はともに等倍。
    if not track and (flags != bytes(3) or stream.read(6) != b"\0\1\0\0\1\0"):
        raise ValueError
    return key, duration


def _check_display(stream, end, size=None):
    """本番・試写では画素をそのまま表示する。回転・伸縮・移動の指定は付けない。"""
    # 行列の後は mvhd が予約領域と次のID、tkhd が表示幅・高さ。時刻の版に依存しない。
    stream.seek(end - (64 if size is None else 44))
    if struct.unpack(">9i", stream.read(36)) != (1 << 16, 0, 0, 0, 1 << 16, 0, 0, 0, 1 << 30):
        raise ValueError
    if size is not None and struct.unpack(">II", stream.read(8)) != (size[0] << 16, size[1] << 16):
        raise ValueError


def _playback_edit(stream, start, end):
    """この書き出しは等速の一区間。長さは動画単位、開始位置は各メディアの単位。"""
    (kind, pos, limit), = _mp4_boxes(stream, start, end)
    stream.seek(pos)
    version, flags, count = struct.unpack(">B3sI", stream.read(8))
    if (kind != b"elst" or version > 1 or flags != bytes(3) or count != 1
            or limit - pos != 20 + 8 * version):
        raise ValueError
    length, origin, rate = struct.unpack(">QqI" if version else ">IiI", stream.read(12 + 8 * version))
    if not length or origin < 0 or rate != 65536:
        raise ValueError
    return length, origin


def _track_info(stream, start, end, *, fps=None, size=None):
    """映像・音声ごとに、編集前の長さ（mdhd）と標本の時間表（stts）を照合する。"""
    found = samples = duration = header = edit = None
    for kind, begin, stop in _mp4_boxes(stream, start, end):
        if kind == b"edts" and fps is not None and size is not None:
            if edit is not None:
                raise ValueError
            edit = _playback_edit(stream, begin, stop)
        if kind == b"tkhd":
            if header is not None:
                raise ValueError
            header = _playback_header(stream, begin, stop, track=True)
            header_end = stop
        if kind != b"mdia":
            continue
        if duration is not None:
            raise ValueError
        for tag, pos, limit in _mp4_boxes(stream, begin, stop):
            if tag == b"mdhd":
                if duration is not None or limit - pos not in (24, 36):
                    raise ValueError
                stream.seek(pos)
                version, flags = struct.unpack(">B3s", stream.read(4))
                if flags != bytes(3) or limit - pos != 24 + 12 * version:
                    raise ValueError
                stream.seek(pos + (20 if version else 12))
                scale, duration = struct.unpack(">IQ" if version else ">II", stream.read(12 if version else 8))
                if not scale or not duration:
                    raise ValueError
            elif tag == b"hdlr":
                if found is not None or limit - pos < 12:
                    raise ValueError
                stream.seek(pos + 8)  # version/flags と pre_defined の次が handler_type
                found = stream.read(4)
            elif tag == b"minf":
                if samples is not None:
                    raise ValueError
                samples, ticks, extra, first = _sample_sizes(stream, pos, limit, fixed_rate=fps is not None, size=size)
        if samples is None or found != samples[0] or duration not in (ticks, ticks + extra):
            raise ValueError
        if fps is not None:
            if found == b"soun" and scale != 48000:
                raise ValueError
            # 小数のfpsを整数の時刻に直した際の丸めは許す。
            if found == b"vide" and abs(ticks / samples[1][0] - scale / float(fps)) > 0.5:
                raise ValueError
    if samples is None:
        raise ValueError
    if fps is not None and size is not None:
        if edit is None or header is None:
            raise ValueError
        length, origin = edit
        if found == b"vide":
            _check_display(stream, header_end, size)
        if found == b"soun":
            # 音声データが正常でも、トラック側の音量指定で無音になることがある。
            stream.seek(header_end - 48)
            if stream.read(2) != b"\1\0":
                raise ValueError
            # FFmpeg の AAC は先頭の遅延1パケットを除いて指定した標本数にそろえる。
            if origin != 1024 or ticks != length + origin or header[1] != length:
                raise ValueError
        elif origin != first:
            raise ValueError  # 並べ替えた先頭のコマから再生する。
    return samples, header, ticks, scale, edit


def _mp4_frames(stream, length, *, audio=False, fps=None, size=None):
    """FFmpegの単一MP4から復号せずに映像のコマ数を返す。構造に問題があれば0。"""
    required = {b"ftyp", b"moov", b"mdat"}
    tracks = {b"vide", b"soun"} if audio else {b"vide"}
    frames = 0
    bounds, tables, probes = [], [], []
    movie = None
    playback = {}
    try:
        for kind, start, end in _mp4_boxes(stream, 0, length):
            if kind == b"ftyp":
                if kind not in required or end - start < 8 or (end - start) % 4:
                    return 0
            elif kind == b"mdat":
                bounds.append((start, end))
            elif kind == b"moov":
                if kind not in required or b"ftyp" in required or start == end:
                    return 0
                for tag, pos, limit in _mp4_boxes(stream, start, end):
                    if tag == b"mvhd":
                        if movie is not None:
                            return 0
                        movie = _playback_header(stream, pos, limit, track=False)
                        if fps is not None and size is not None:
                            _check_display(stream, limit)
                    if tag == b"trak":
                        table, header, ticks, scale, edit = _track_info(stream, pos, limit, fps=fps, size=size)
                        handler, samples, offsets, mapping, layout = table
                        playback[handler] = header, ticks, scale, edit
                        tables.append(_chunk_ranges(stream, samples, offsets, mapping, layout, probes))
                        if handler not in tracks:
                            return 0
                        if handler == b"vide":
                            frames = samples[0]
                        tracks.remove(handler)
            if end > start:
                required.discard(kind)
        if required or tracks:
            return 0
        if fps is not None and size is not None:
            # 書き出し直後の再生時間も照合する。FFmpeg は映像の端数を切り上げる。
            if movie is None:
                return 0
            unit, duration = movie
            (video_id, length), ticks, scale, edit = playback[b"vide"]
            if not 0 <= length * scale - ticks * unit < scale:
                return 0
            # Bフレームを使う短い動画では、編集区間だけ切り捨てになる場合がある。
            if abs(edit[0] * scale - ticks * unit) >= scale:
                return 0
            if audio:
                (sound_id, sound_length), _, _, _ = playback[b"soun"]
                if sound_id == video_id or unit != 48000 or sound_length != round(frames * unit / float(fps)):
                    return 0
                length = max(length, sound_length)
            if duration != length:
                return 0
        # 映像と音声を格納位置順に合わせる。余白は許すが、重複や領域をまたぐチャンクは断る。
        area = previous_end = 0
        for begin, end in heapq.merge(*tables):
            while area < len(bounds) and begin >= bounds[area][1]:
                area += 1
            if (area == len(bounds) or begin < previous_end
                    or begin < bounds[area][0] or end > bounds[area][1]):
                return 0
            previous_end = end
        for sample in probes:
            _check_sample(stream, *sample)
    except (ValueError, struct.error):
        return 0
    return frames


def _check_movie(path, step, *, audio=False, frames=None, fps=None, size=None):
    """終了コードだけで成功とせず、次の工程に渡す前に書き出し結果を確かめる。"""
    try:
        info = path.lstat()
        if not stat.S_ISREG(info.st_mode) or not info.st_size:
            raise RuntimeError(f"{step}後の動画が空か通常のファイルではないため、保存を中止しました")
        version = _stat_key(info)
        with path.open("rb") as stream:
            opened = os.fstat(stream.fileno())
            if _stat_key(opened, mixed=True) != _stat_key(info, mixed=True):
                raise RuntimeError(f"{step}後の動画が検査中に変更されたため、保存を中止しました")
            actual = _mp4_frames(stream, info.st_size, audio=audio, fps=fps, size=size)
            if not actual:
                raise RuntimeError(f"{step}後のMP4が不完全なため、保存を中止しました")
            if frames is not None and actual != frames:
                raise RuntimeError(f"{step}後のMP4は入力{frames}コマに対して出力{actual}コマのため、保存を中止しました")
            if _stat_key(os.fstat(stream.fileno())) != _stat_key(opened) or _file_state(path) != version:
                raise RuntimeError(f"{step}後の動画が検査中に変更されたため、保存を中止しました")
        return version
    except OSError as e:
        raise RuntimeError(f"{step}後の動画を確認できません（{e}）") from e


def _sync_output(path, checked, label="動画"):
    """完成した一時出力を同期してから、保存先や素材を最後に照合する。"""
    changed = f"検査済みの{label}が変更されたため、保存を中止しました（{path}）"
    try:
        info = path.lstat()
        if _stat_key(info) != checked or not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
            raise RuntimeError(changed)
        # WindowsのFlushFileBuffersにも書き込み可能なハンドルが必要。
        flags = getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0)
        with open(path, "r+b", opener=lambda p, f: os.open(p, f | flags)) as stream:
            opened = os.fstat(stream.fileno())
            if _stat_key(opened, mixed=True) != _stat_key(info, mixed=True):
                raise RuntimeError(changed)
            os.fsync(stream.fileno())
            if _stat_key(os.fstat(stream.fileno())) != _stat_key(opened):
                raise RuntimeError(changed)
        if _file_state(path, writing=True) != checked:
            raise RuntimeError(changed)
    except OSError as error:
        raise RuntimeError(f"{label}の書き込みを同期できないため、保存を中止しました（{error}）") from error


def _ffmpeg_reason(stderr, fallback):
    why = (stderr or b"").decode("utf8", "replace").strip() or str(fallback)
    return why if len(why) <= 800 else why[:550] + "\n…\n" + why[-240:]


def _positive(value, label):
    if isinstance(value, Real) and not isinstance(value, bool) and value > 0:
        try:
            if isfinite(value):
                return value
        except OverflowError:
            pass
    raise ValueError(f"{label} は正の有限な数値で指定してください")


def _output_fps(fps, step):
    if isinstance(step, bool) or not isinstance(step, Integral) or step < 1:
        raise ValueError("--step は1以上の整数にしてください")
    _positive(fps, "fps")
    try:
        rate = fps / int(step) if step > 1 else fps
    except OverflowError:
        raise ValueError("--step が大きすぎます") from None
    return _positive(rate, "間引き後のfps")


def movie_size(movie, scale):
    """映像の縦横を、機器の起動確認と実際の描画で同じ偶数へ丸める。"""
    _positive(scale, "動画の倍率")
    try:
        w, h = movie["size"]
        size = tuple(round(float(_positive(x, "動画の幅と高さ")) * float(scale) / 2) * 2 for x in (w, h))
    except (KeyError, TypeError, ValueError, OverflowError):
        raise ValueError("動画の幅と高さ、倍率は正の有限な数値で指定してください") from None
    if min(size) <= 0:
        raise ValueError("縮小後の動画の幅と高さは2画素以上にしてください")
    return size


def _video_input(exe, w, h, fps):
    return [exe, "-n", "-v", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{w}x{h}", "-r", str(fps), "-i", "-"]


def _video_options(enc, crf, preset):
    # 絵は sRGB の画面の値。印が無い、または bt709 だと、macOS の再生では平均で約9.5段階（255中）明るく白っぽくなる。
    # 新しい FFmpeg は、絵の側の「不明」を出力の指定より優先するので、コマ自体に印を付ける。
    return ["-vf", "scale=out_color_matrix=bt709:out_range=tv,"
            "setparams=range=tv:colorspace=bt709:color_primaries=bt709:color_trc=iec61966-2-1",
            *_encoder_args(enc, crf, preset), "-pix_fmt", "yuv420p", "-color_range", "tv",
            "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "iec61966-2-1"]


def _probe_device(cmd, enc, crf, preset, frame, *, required):
    """一覧に載っていても機器を起動できないことがある。出力ファイルを作らず1コマ試す。"""
    if enc not in DEVICE_ENCODERS:
        return True
    try:
        trial = subprocess.run([*cmd, *_video_options(enc, crf, preset), "-frames:v", "1", "-f", "null", "-"],
                               input=np.ascontiguousarray(frame).data.cast("B"), stdout=subprocess.DEVNULL,
                               stderr=subprocess.PIPE, timeout=8)
        if trial.returncode == 0:
            return True
        why = _ffmpeg_reason(trial.stderr, trial.returncode)
    except (OSError, subprocess.TimeoutExpired) as e:
        why = str(e)
    if required:
        source = "環境変数 HALO_VIDEO_ENCODER の指定" if _preferred(None) == enc else "エンコーダの指定"
        size = cmd[cmd.index("-s") + 1]
        rate = cmd[cmd.index("-r") + 1]
        raise RuntimeError(f"指定した動画エンコーダ {enc} を起動できません（{size}、{rate} fps）。"
                           f"自動選択には{source}を解除してください。{why}")
    return False


def preflight(movie, scale, step):
    """場面や音響を作る前にffmpegを探し、明示された機器だけ実際の出力条件で試す。"""
    fps = _output_fps(movie.get("fps"), step)
    w, h = movie_size(movie, scale)
    if "shots" in movie:
        # 下見でもカットの時刻は間引き前のコマ数で決める。
        transitions(movie["shots"], movie["fps"])
        Captions(movie["shots"], movie["fps"], (w, h))
    exe = ffmpeg()
    preferred = _preferred(None)
    if not preferred:
        return
    enc = pick_encoder(exe, preferred=preferred)
    if enc not in DEVICE_ENCODERS:
        return
    # 規格上限を超える拡大指定では試験用の巨大な画像を確保せず、実コマで確認する。
    if w * h > 4096 ** 2:
        return
    crf, preset = (PREVIEW_CRF, PREVIEW_PRESET) if step > 1 else (DEFAULT_CRF, DEFAULT_PRESET)
    _probe_device(_video_input(exe, w, h, fps), enc, crf, preset, np.zeros((h, w, 3), np.uint8), required=True)


@contextmanager
def _video_staging(parent, label="動画", *, prefix=".halo-video-", changed=RuntimeError):
    """動画や絵コンテの出力後、検査時から変わっていない版だけを片付ける。"""
    from ..portable import _clean_staging
    folder = Path(tempfile.mkdtemp(dir=parent, prefix=prefix))
    check_folder = _folder_guard(folder, label, changed)
    checked = {}

    def clean():
        try:
            identity = check_folder()
        except changed:
            return False
        # 最初の確認後に同名のフォルダが作られても、削除の直前に再確認する。
        return _clean_staging(folder, checked, identity)

    try:
        yield folder, checked, check_folder
    except BaseException as e:
        if not clean():
            note = f"{label}の作業先にファイルを残しました。確認してください（{folder}）"
            if type(e) in (RuntimeError, ValueError):
                raise type(e)(f"{e}。{note}") from e
            e.add_note(note)
        raise
    if not clean():
        raise RuntimeError(f"{label}の書き出しは完了しましたが、作業先にファイルが残っています（{folder}）")


def _rgb_frame(frame, index, shape=None, *, label=None):
    """合成前と転送前で同じ寸法・画素型の判定を使う。"""
    a = np.asarray(frame)
    if a.ndim != 3 or a.shape[2] != 3 or (shape is not None and a.shape != shape):
        where = label or f"{index} コマ目"
        raise ValueError(f"{where}の大きさが違います: {a.shape}")
    if a.dtype != np.uint8:
        if a.dtype.kind not in "iub":
            where = label or f"{index} コマ目"
            raise ValueError(f"{where}の dtype は uint8（0〜255）が必要です（現在 {a.dtype}）")
        a = np.clip(a, 0, 255).astype(np.uint8)
    return a


def _fixed_output(path, check):
    # 親リンクが切り替わっても作業・退避・配置先を一緒に保つ。末尾のリンクはたどらない。
    check()
    path.parent.mkdir(parents=True, exist_ok=True)
    dest = path.parent.resolve(strict=True) / path.name
    check()
    return dest


def _check_saved(requested, dest, placed, check, state, label, error):
    """片付け中の別保存は改名後のctimeも含めて照合。元の指定が無効なら配置先を知らせる。"""
    try:
        check()
        current = state(requested)
    except (OSError, ValueError, RuntimeError) as exc:
        raise error(f"保存後に{label}の出力先を確認できません（{dest}）") from exc
    if current != placed:
        raise error(f"保存後に{label}の出力先が変更されました（{dest}）")


def write(path, frames, fps, audio=None, crf=DEFAULT_CRF, preset=DEFAULT_PRESET, encoder=None, *, new=False):
    """frames: (高さ,幅,3) uint8 の列（作りながら渡せる）。→ {"path","frames","seconds","size","encoder"}"""
    _positive(fps, "fps")
    # 素材の別名やリンクも調べ、描画を始める前に止める。
    files = MovieFiles(path)
    path = files.path
    if new and files.before is not None:
        raise FileExistsError(f"同名の動画があります（{path}）")
    if files.before is None:
        from ..portable import _move_new
    sound = _audio(audio, files=files)
    path = _fixed_output(path, files.check_parent)
    # 最初のコマを作る前に保存場所を確保し、完成後に同じボリューム内で置換。
    with _video_staging(path.parent) as (folder, generated, check_folder):
        exe = ffmpeg()
        it = iter(frames)
        try: first = _rgb_frame(next(it), 0)
        except StopIteration: raise ValueError("動画のコマがありません") from None
        h, w = first.shape[:2]
        if not w or not h or w % 2 or h % 2: raise ValueError(f"動画の大きさは正の偶数にしてください: {w}×{h}")
        cmd = _video_input(exe, w, h, fps)
        def probe(enc):
            return _probe_device(cmd, enc, crf, preset, first, required=False)
        preferred = _preferred(encoder)
        enc = pick_encoder(exe, preferred=preferred, probe=probe)
        if preferred:
            # 準備中に機器の状態が変わっても、明示指定を別方式に切り替えない。
            _probe_device(cmd, enc, crf, preset, first, required=True)
        tmp = folder / "video.mp4"
        cmd += [*_video_options(enc, crf, preset), "-movflags", "+faststart", str(tmp)]
        files.check()
        check_folder()
        if os.path.lexists(tmp):
            raise RuntimeError(f"映像の作業先に同名の保存があります（{tmp}）")
        n = _pipe(cmd, _chain(first, it), h, w)
        check_folder()
        generated[tmp] = checked = _check_movie(tmp, "映像の書き出し", frames=n, fps=fps, size=(w, h))
        seconds = round(n / float(fps), 3)
        if sound:
            # -shortest では末尾のAACパケットが欠ける。実際のコマ数が確定してから
            # 48 kHzの標本数で音をそろえる。映像の再描画・再圧縮はしない。
            files.check()
            arg, mix = sound
            samples = round(n * 48000 / float(fps))
            cut = tmp.with_name("cut.mp4")
            check_folder()
            if os.path.lexists(cut):
                raise RuntimeError(f"音声合成の作業先に同名の保存があります（{cut}）")
            try:
                # 破損パケットを読み飛ばすと、無音で埋めた動画で旧版を置換してしまう。
                subprocess.run([exe, "-n", "-v", "error", "-xerror", "-nostdin", "-i", str(tmp), *arg,
                                "-filter_complex", f"{mix};[a]atrim=end_sample={samples}[out]",
                                "-map", "0:v:0", "-map", "[out]", "-c:v", "copy",
                                # 音声素材の章名や録音時のタグを作品に持ち込まない。
                                "-map_chapters", "-1", "-map_metadata", "-1", "-map_metadata:s", "-1",
                                "-c:a", "aac", "-b:a", "192k", "-ar", "48000",
                                "-movie_timescale", "48000", "-movflags", "+faststart", str(cut)],
                               check=True, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
            except subprocess.CalledProcessError as e:
                why = _ffmpeg_reason(e.stderr, f"終了コード {e.returncode}")
                raise RuntimeError(f"音声の末尾調整に失敗しました（{why}）") from e
            check_folder()
            if _file_state(tmp) != checked:
                raise RuntimeError("音声の末尾調整中に映像が変更されたため、保存を中止しました")
            generated[cut] = checked = _check_movie(cut, "音声の末尾調整", audio=True, frames=n, fps=fps, size=(w, h))
            tmp = cut
        _sync_output(tmp, checked)
        files.check()
        check_folder()
        if _file_state(tmp) != checked:
            raise RuntimeError("検査済みの動画が変更されたため、保存を中止しました")
        if files.before is None:
            # 確認直後に同名で保存されても、新規出力でそのファイルを置き換えない。
            try:
                watch = _watch_movie_mac(tmp, checked) if sys.platform == "darwin" else nullcontext()
                with watch as rewritten:
                    _move_new(tmp, path)
                    if rewritten and rewritten():
                        raise RuntimeError(f"保存直後に動画の内容が変更されました（{path}）")
            except FileExistsError as e:
                raise RuntimeError(f"動画の書き出し中に出力先が作成されたため、保存を中止しました（{path}）") from e
        elif sys.platform == "darwin":
            _replace_movie_mac(tmp, path, checked, files.before)
        else:
            os.replace(tmp, path)
        # 改名で変わるctimeを除き、検査したMP4と保存先の実体を照合する。
        placed = _file_state(path)
        if placed is None or placed[:-1] != checked[:-1]:
            raise RuntimeError(f"保存直後に動画の出力先が変更されました（{path}）")
    _check_saved(files.path, path, placed, files.check_parent, _file_state, "動画", RuntimeError)
    return dict(path=str(files.path), frames=n, seconds=seconds, size=[w, h], encoder=enc)


def _pipe(cmd, frames, h, w):
    p = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE); err = []; th = threading.Thread(target=lambda: err.append(p.stderr.read())); th.start(); n = 0; bad = None
    try:
        for a in frames:
            a = np.ascontiguousarray(_rgb_frame(a, n, (h, w, 3)))
            sent = p.stdin.write(a.data)
            if sent != a.nbytes:
                raise RuntimeError(f"{n} コマ目の動画転送が途中で止まりました（{sent} / {a.nbytes} バイト）")
            n += 1
    except (BrokenPipeError, OSError) as e: bad = e
    except BaseException:
        p.kill()
        raise
    finally:
        try: p.stdin.close()
        except OSError as e: bad = e
        p.wait()
        th.join()
        p.stderr.close()
    if p.returncode or bad:
        why = _ffmpeg_reason(err[0] if err else None, bad or p.returncode)
        raise RuntimeError("動画を書けませんでした: " + why)
    return n


def _chain(a, it): yield a; yield from it


CUTS = ("cut", "cross", "black", "white")


def transitions(shots, fps):
    """カットの transition（前のカットからのつなぎ）と out（終わり）→ [(種類, 始まり, 真ん中, 終わり)]"""
    if not shots:
        raise ValueError("動画のカットがありません")
    out = []; fr = shot_frames(shots, fps)
    for i, ((start, count), (after, _)) in enumerate(zip(fr, fr[1:]), 1):
        if start + count > after:
            raise ValueError(f"{i}番目のカットが次のカットと同じコマに重なります。秒数を長くしてください")
    def one(v, a, lo, hi):
        v = dict(type=v) if isinstance(v, str) else {} if v is None else v
        if not isinstance(v, dict):
            raise ValueError("カットの切り替えは種類名か設定で指定してください")
        k = v.get("type", "cut")
        if k not in CUTS: raise ValueError(f"transition.type: {k!r} は使えません。使えるのは {', '.join(CUTS)}")
        if k != "cut":
            seconds = _positive(v.get("seconds", .5), "transition.seconds")
            half = _positive(float(seconds) * fps / 2, "transition.seconds から求めたコマ数")
            h = max(1, round(half))
            out.append((k, a - min(h, lo), a, a + min(h, hi)))
    for i, s in enumerate(shots):
        a, n = fr[i]; p = fr[i - 1][1] // 2 if i else 0; v = s.get("transition")
        if not i and isinstance(v, (str, dict)) and (v if isinstance(v, str) else v.get("type")) == "cross": raise ValueError("最初のカットに cross は使えません")
        one(v, a, p, n // 2)
    end = shots[-1].get("out")
    if (end.get("type") if isinstance(end, dict) else end) == "cross":
        raise ValueError("最後のカットの out は重ねる次のカットがないため cross は使えません")
    a, n = fr[-1]; one(end, a + n, n // 2, 0); return out


def _blend_lut(w, target):
    """uint8 配列に対して (x*(1-w) + target*w) を高速に掛ける 256 要素 LUT。"""
    v = np.arange(256, dtype=np.float32)
    return np.clip(v * (1.0 - w) + target * w + 0.5, 0, 255).astype(np.uint8)


def _blend_pair(a, b, w):
    """uint8 画像2枚を固定小数点（整数8bit重み）で高速ブレンド。"""
    wi = int(round(w * 256))
    if wi <= 0: return a
    if wi >= 256: return b
    inv = 256 - wi
    return ((a.astype(np.uint16) * inv + b.astype(np.uint16) * wi + 128) >> 8).astype(np.uint8)


def edit(frames, shots, fps):
    """順に来るコマへ、つなぎを掛けて返す。クロスは、前後のカットのコマを半分の速さで重ねる（長さは変わらず、余分に描かない）"""
    tr = transitions(shots, fps); it = iter(frames); buf = {}; got = 0; fr = shot_frames(shots, fps); N = fr[-1][0] + fr[-1][1]
    shape = None
    def get(i, *, keep=False):
        nonlocal got, shape
        while got <= i:
            # クロスの先読み中は、次の描画で同じ配列に書かれても前のコマを残す。
            frame = next(it)
            if tr:
                # 合成後には行・列・色の不足が自動拡張で見えなくなる。
                frame = _rgb_frame(frame, got, shape)
                shape = frame.shape
            buf[got] = frame.copy() if keep else frame
            got += 1
        return buf[i]
    for o in range(N):
        t = next((q for q in tr if q[1] <= o < q[3]), None)
        try:
            if t is None: img = get(o)
            elif t[0] == "cross":
                _, a, c, b = t
                u = (o - a + .5) / (b - a)
                i = a + int((o - a) * (c - a) / (b - a))
                j = c + int((o - a) * (b - c) / (b - a))
                img = _blend_pair(get(i, keep=True), get(j, keep=True), float(ss(0, 1, u)))
            else:
                k, a, c, b = t; w = (o - a + 1) / (c - a) if o < c else (b - o - 1) / max(b - c, 1); w = float(ss(0, 1, w)); w = 1. if o == c and c > a else w
                img = _blend_lut(w, 255.0 if k == "white" else 0.0)[get(o)]
        except StopIteration:
            # ここで正常終了すると、短い映像でも書き出し側は全コマ受け取ったと判断する。
            raise ValueError(f"動画の編集に必要なコマが不足しています（{got} / {N} コマ）") from None
        yield img
        oldest = i if t and t[0] == "cross" else o + 1
        for k in [k for k in buf if k < oldest]: del buf[k]


def _caption_style(item, label):
    """色配列は描画前に固定し、設定の誤りをカットと字幕の番号で報告する。"""
    if isinstance(item, str):
        item = dict(text=item)
    if not isinstance(item, dict) or not isinstance(item.get("text"), str) or "\0" in item["text"]:
        raise ValueError(f"{label}の本文は文字列で指定してください")
    if not item["text"].strip():
        return None
    c = item.copy()
    for key in ("size", "y"):
        if key in c and _positive(c[key], f"{label}の{key}") > 1:
            raise ValueError(f"{label}の{key}は画面の高さに対する割合で指定してください（0より大きく1以下）")
    if "color" in c:
        color = c["color"]
        if isinstance(color, str):
            from PIL import ImageColor
            try:
                color = ImageColor.getcolor(color, "RGBA")
            except (ValueError, OverflowError):
                raise ValueError(f"{label}の色を読み取れません") from None
        if (not isinstance(color, (tuple, list)) or len(color) not in (3, 4)
                or any(type(v) is not int or not 0 <= v <= 255 for v in color)):
            raise ValueError(f"{label}の色はRGBまたはRGBAの各値を0〜255の整数で指定してください")
        c["color"] = tuple(color)
    return c


def _caption_range(c, fps, count, label):
    """カット内の先頭と終端（含まない）。省略時の0.1秒待ちで短い字幕を消さない。"""
    t = c.get("t", .1)
    if isinstance(t, bool) or not isinstance(t, Real) or t < 0:
        raise ValueError(f"{label}の開始時刻は0以上の数値で指定してください")
    try:
        start = round(float(t) * fps)
        if "t" not in c and start >= count:
            t = start = 0
        end = count
        if "seconds" in c:
            seconds = _positive(c["seconds"], f"{label}の表示秒数")
            end = min(count, round((float(t) + float(seconds)) * fps))
    except (ValueError, OverflowError):
        raise ValueError(f"{label}の開始時刻または表示秒数が不正です") from None
    if start >= end:
        raise ValueError(f"{label}を表示できるコマがありません。開始時刻と表示秒数を確認してください")
    return start, end


class Captions:
    """字幕。カットの caption（文字、または {"text", "t", "seconds", "size", "color", "y"}、その列）を、時刻に合わせて重ねる"""
    def __init__(s, shots, fps, size, path=None):
        s.fps, (s.w, s.h), s.path, s.cache, s.items = fps, size, path, {}, []
        s.layouts = {}
        for i, (q, (a, n)) in enumerate(zip(shots, shot_frames(shots, fps)), 1):
            v = q.get("caption")
            v = [] if v is None else v if isinstance(v, list) else [v]
            for j, item in enumerate(v, 1):
                label = f"カット{i}の字幕{j}"
                c = _caption_style(item, label)
                if c is None:
                    continue
                start, end = _caption_range(c, fps, n, label)
                key = s._key(c)
                if key not in s.layouts:
                    try:
                        s.layouts[key] = s._layout(c)
                    except ValueError as error:
                        raise ValueError(f"{a + start} コマ目の{label}。{error}") from error
                s.items.append((a + start, a + end, c))

    @staticmethod
    def _key(c):
        return c["text"], c.get("size"), c.get("color"), c.get("y")

    def _layout(s, c):
        """動画の変換を始める前に、画面大の画像を作らず折り返しと各行の位置を確認する。"""
        from PIL import Image, ImageDraw
        px = max(10, int(round(float(c.get("size", .052)) * s.h)))
        F = font(px, s.path)
        d = ImageDraw.Draw(Image.new("RGBA", (1, 1)))
        lines, positions, edge = [], [], max(2, px // 9)
        for row in c["text"].split("\n"):
            cur = ""
            for ch in row:
                if cur and d.textlength(cur + ch, font=F) > s.w * .86 and ch not in "、。！？」』ー…": lines.append(cur); cur = ""
                cur += ch
            lines.append(cur)
        lh = int(px * 1.38); y = int(float(c.get("y", .93)) * s.h) - lh * len(lines)
        for i, r in enumerate(lines):
            if not r.strip():
                continue
            pos = (s.w / 2, y + lh * i + lh / 2)
            # 画像全体の外接枠では、下の行だけが見える場合に上の行の欠落を検出できない。
            left, top, right, bottom = d.textbbox(pos, r, font=F, anchor="mm", stroke_width=edge)
            if bottom <= 0 or top >= s.h or right <= 0 or left >= s.w:
                raise ValueError(f"字幕の{i + 1}行目が画面外です。位置か文字の大きさを調整してください")
            positions.append((pos, r))
        return px, edge, positions

    def _image(s, c):
        from PIL import Image, ImageDraw
        k = s._key(c)
        if k in s.cache: return s.cache[k]
        px, edge, positions = s.layouts[k]
        F = font(px, s.path)
        im = Image.new("RGBA", (s.w, s.h))
        d = ImageDraw.Draw(im)
        for pos, r in positions:
            d.text(pos, r, font=F, anchor="mm", fill=c.get("color", "#ffffff"),
                   stroke_width=edge, stroke_fill=(22, 20, 38, 255))
        bbox = im.getbbox()
        if bbox is None:
            raise ValueError("字幕の文字が表示されません。位置とフォントを確認してください")
        x0, y0, x1, y1 = bbox
        a = np.asarray(im.crop(bbox), dtype=np.float32)
        s.cache[k] = (slice(y0, y1), slice(x0, x1), a[..., :3], a[..., 3:] / 255.0)
        return s.cache[k]
    def draw(s, img, f):
        copied = False
        for a, b, c in s.items:
            if a <= f < b:
                try:
                    cached = s._image(c)
                except ValueError as error:
                    raise ValueError(f"{f} コマ目の{error}") from error
                ys, xs, rgb, m = cached
                e = max(2, s.fps // 10); k = min(1., (f - a + 1) / e, (b - f) / e)
                if not copied: img = img.copy(); copied = True
                mk = m if k >= 1.0 else m * k
                sub = img[ys, xs]
                img[ys, xs] = (sub * (1.0 - mk) + rgb * mk + 0.5).astype(np.uint8)
        return img


def _board_bytes(image, fmt):
    """一時ファイルとの照合に使う前に、画像に変換した結果を確認する。"""
    from io import BytesIO
    from PIL import Image
    from ..diagnostic import png_bytes

    if fmt == "PNG":
        try:
            return png_bytes(image)
        except (ValueError, OSError, SyntaxError) as e:
            raise ValueError("絵コンテのPNGが元の図と一致しません") from e
    with BytesIO() as encoded:
        image.save(encoded, format=fmt)
        data = encoded.getvalue()
        if fmt == "JPEG":
            if not data.endswith(b"\xff\xd9"):
                raise ValueError("絵コンテのJPEGの終端が不正です")
            encoded.seek(0)
            try:
                with Image.open(encoded, formats=["JPEG"]) as saved:
                    if saved.size != image.size:
                        raise ValueError("絵コンテのJPEGの大きさが一致しません")
                    saved.load()
            except OSError as e:
                raise ValueError("絵コンテのJPEGを読み直せませんでした") from e
        return data


def board(path, rows, width=360, title=""):
    """絵コンテ。rows: [{"name", "text", "images": [絵, …]}] カットごとに代表のコマを横に並べた1枚"""
    from PIL import Image, ImageDraw
    from ..diagnostic import image_guard
    from ..portable import _output_state, _publish, _write_new
    dest = Path(path)
    check_destination = image_guard(None, dest)
    before = _output_state(dest)
    fmt = Image.registered_extensions().get(dest.suffix.lower())
    if not fmt or fmt not in Image.SAVE:
        raise ValueError(f"絵コンテの画像形式が不明です（{dest}）")
    # 保存先を記録した後に描画し、次のコマで配列が再利用される前に縮小しておく。
    tiles = []
    shape = None
    for i, row in enumerate(rows, 1):
        images = []
        for j, frame in enumerate(row["images"], 1):
            label = f"絵コンテの{i}行目・{j}枚目"
            frame = _rgb_frame(frame, j, shape, label=label)
            if shape is None:
                shape = frame.shape
                h0, w0 = shape[:2]
                if not w0 or not h0:
                    raise ValueError(f"{label}の幅と高さは1画素以上にしてください")
                h = max(1, round(width * h0 / w0))
            images.append(Image.fromarray(frame).resize((width, h), Image.LANCZOS))
        if not images:
            raise ValueError("絵コンテに必要なコマがありません")
        tiles.append(dict(row, images=images))
    if not tiles:
        raise ValueError("絵コンテに必要なコマがありません")
    k = max(len(r["images"]) for r in tiles)
    g, side = 10, 250
    head = 44 if title else 0
    W, H = side + k * (width + g) + g, head + len(tiles) * (h + g) + g
    im = Image.new("RGB", (W, H), "#f3f1ee"); d = ImageDraw.Draw(im); A, B = font(20), font(14)
    if title: d.text((g + 4, 10), title, font=A, fill="#2a2636")
    for i, r in enumerate(tiles):
        y = head + g + i * (h + g); d.text((g + 4, y + 4), r["name"], font=A, fill="#2a2636")
        for j, t in enumerate(str(r.get("text", "")).split("\n")): d.text((g + 4, y + 36 + j * 20), t, font=B, fill="#5b5666")
        for j, a in enumerate(r["images"]): im.paste(a, (side + j * (width + g), y))
    dest = _fixed_output(dest, check_destination)
    with _video_staging(dest.parent, "絵コンテ") as (folder, generated, check_folder):
        tmp = folder / dest.name
        data = _board_bytes(im, fmt)
        check_folder()
        generated[tmp] = _write_new(tmp, lambda stream: stream.write(data), compare=data)
        del data
        _sync_output(tmp, generated[tmp], "絵コンテ")
        check_destination()
        identity = check_folder()
        _publish(folder, {dest: before}, {}, generated, folder=identity, check_destination=check_destination)
        placed = _output_state(dest)
        if placed is None or placed[:-1] != generated[tmp][:-1]:
            raise ValueError(f"保存直後に絵コンテの出力先が変更されました（{dest}）")
    _check_saved(Path(path), dest, placed, check_destination, _output_state, "絵コンテ", ValueError)
    return str(path)


def _line(s):
    for v in (s.get("caption"), s.get("say")):
        v = v[0] if isinstance(v, list) and v else v; v = (v.get("text") or v.get("kana")) if isinstance(v, dict) else v
        if v: return f"「{v[:14]}{'…' if len(v) > 14 else ''}」"
    return ""


def storyboard(path, shots, cams, draw, per=3, width=360, title=""):
    """draw(f) → 絵（通しのコマ番号 f）。カットの頭・途中・終わりを並べる"""
    def rows():
        for s, c in zip(shots, cams, strict=True):
            ids = sorted({c.start + int(round(u * (c.n - 1))) for u in np.linspace(.02, .98, per)})
            lens = c.lens
            change = f"→{lens[-1]:.0f}" if abs(lens[-1] - lens[0]) > .5 else ""
            text = (f"{c.n / c.fps:.1f}秒（{c.start}〜{c.start + c.n - 1}コマ）\n"
                    f"レンズ {lens[0]:.0f}{change}mm\n" + _line(s))
            if c.notes:
                text += "\n注意 " + c.notes[0][:14]
            yield dict(name=c.name or f"{c.start}", images=(draw(f) for f in ids), text=text)
    return board(path, rows(), width, title)


def preview(path, draw, n, fps, step=3, audio=None):
    """軽い下見。step コマおきに描いて、同じ長さの動画にする（draw は小さい大きさで描く）"""
    def frames():
        for f in range(0, n, step):
            yield draw(f)
    return preview_frames(path, frames(), fps, step, audio)


def preview_frames(path, frames, fps, step, audio=None):
    """間引き済みの列を下見の設定で保存する。"""
    return write(path, frames, _output_fps(fps, step), audio, crf=PREVIEW_CRF, preset=PREVIEW_PRESET)
