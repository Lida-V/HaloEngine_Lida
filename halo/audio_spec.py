# Copyright (c) 2026 Lida
"""配布前に動画の音声指定とWAVの内容を標準ライブラリだけで検査する。"""
import os
import struct
from math import isfinite
from pathlib import Path


def track_settings(track, index, *, bool_types=bool):
    """コマを描く前に音声ごとの指定を確認する。元の設計値は書き換えない。"""
    label = f"audio[{index}]"
    if isinstance(track, (str, Path)):
        track = {"path": track}
    if not isinstance(track, dict) or not isinstance(track.get("path"), (str, Path)) or not track["path"]:
        raise ValueError(f"{label}.path に音のファイルを指定してください")
    a = dict(track)
    for key, value in track.items():
        if key == "path":
            continue
        if key not in ("t", "gain", "fade_in", "fade_out", "start", "seconds"):
            raise ValueError(f"{label}: 知らない項目 {key}")
        try:
            number = float(value)
        except (TypeError, ValueError, OverflowError):
            raise ValueError(f"{label}.{key} は有限な数値で指定してください") from None
        if isinstance(value, bool_types) or not isfinite(number):
            raise ValueError(f"{label}.{key} は有限な数値で指定してください")
        if key == "seconds" and round(number, 6) <= 0:
            raise ValueError(f"{label}.seconds は正の長さを秒で指定してください")
        if key != "gain" and number < 0:
            raise ValueError(f"{label}.{key} に負の時間は使えません")
        if key == "t" and number * 48000 >= 2**63:
            raise ValueError(f"{label}.t が大きすぎます")
        a[key] = number
    return a


def _wave_samples(stream, end, path):
    """PCMと浮動小数点WAVの標本数と周波数を返す。圧縮音声の長さは復号時に調べる。"""
    seen_format = False
    while stream.tell() + 8 <= end:
        header = stream.read(8)
        if len(header) != 8:
            break
        kind, length = struct.unpack("<4sI", header)
        if stream.tell() + length > end:
            break
        if kind == b"fmt ":
            fmt = stream.read(min(length, 40))
            if len(fmt) < 16 or seen_format:
                break
            codec, channels, rate, _, stride, bits = struct.unpack_from("<HHIIHH", fmt)
            if not channels or not rate or not stride:
                break
            if codec == 0xfffe:  # WAVE_FORMAT_EXTENSIBLE の SubFormat（GUID）
                if len(fmt) < 40 or not 22 <= int.from_bytes(fmt[16:18], "little") <= length - 18:
                    break
                if fmt[28:40] == bytes.fromhex("00001000800000aa00389b71"):
                    codec = int.from_bytes(fmt[24:28], "little")
            if codec in (1, 3) and (not bits or stride != channels * ((bits + 7) // 8)):
                break
            if codec == 3 and bits not in (32, 64):
                break
            seen_format = True
            length -= len(fmt)
        elif kind == b"data":
            if not seen_format or not length:
                break
            if codec not in (1, 3):
                return None
            count, rest = divmod(length, stride)
            if not count or rest:
                break
            stream.seek(length - stride, os.SEEK_CUR)
            if len(stream.read(stride)) != stride:
                break
            return count, rate
        stream.seek(length + length % 2, os.SEEK_CUR)
    raise ValueError(f"音声素材のWAVの形式かデータの長さが不正です: {path}")


def _trim_samples(seconds, rate):
    """atrim と同じく秒を小数点以下6桁にし、半標本は大きい側に丸める。"""
    micros = int(f"{seconds:.6f}".replace(".", ""))
    return (micros * rate + 500000) // 1000000


def wave_info(stream, size, path, *, cue=False):
    """音声本体を読み込まず、対応するWAVの標本数と周波数を返す。"""
    header = stream.read(12)
    if len(header) < 12:
        raise ValueError(f"音声素材のWAVの先頭が欠けています: {path}")
    if cue:  # 効果音は sound.read でWAVとして読む。動画素材は別形式もFFmpegへ渡せる。
        if header[:4] not in (b"RIFF", b"RIFX", b"RF64") or header[8:] != b"WAVE":
            raise ValueError(f"効果音のWAVの形式が不正です: {path}")
        if header[:4] == b"RIFF" and 8 + int.from_bytes(header[4:8], "little") > size:
            raise ValueError(f"効果音のWAVが途中で切れています: {path}")
    # 長さ未確定のストリームや別形式、標準ライブラリ非対応の圧縮方式はFFmpegで検査。
    if header[:4] != b"RIFF" or header[8:] != b"WAVE" or header[4:8] == b"\xff" * 4:
        return
    end = min(8 + int.from_bytes(header[4:8], "little"), size)
    return _wave_samples(stream, end, path)


def wave_rate(stream, size, path, start=0):
    """確認できたWAVの周波数を返し、開始位置に標本が残るか調べる。"""
    samples = wave_info(stream, size, path)
    if samples is not None:
        count, rate = samples
        if _trim_samples(start, rate) >= count:
            raise ValueError(f"音声素材の開始位置（start）に音がありません: {path}（全{count / rate:.6f}秒）")
        return rate


def check_length(a, i, rate, path):
    if rate and "seconds" in a and not _trim_samples(a["seconds"], rate):
        raise ValueError(f"audio[{i}].seconds が短すぎます。1標本以上の長さを指定してください（{rate} Hz、{path}）")
