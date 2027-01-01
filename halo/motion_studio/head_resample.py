# Copyright (c) 2026 Lida
"""head_trackの結果(表情と頭の姿勢)を、一定のfpsのキーへ変換する。

使い方:
    python -m halo.motion_studio.head_resample tracked dest --fps 30

trackedはhead_trackの出力フォルダー。destは新規フォルダーで、同じ形の
keys.jsonとreport.jsonを保存し、そのままhead_performanceへ渡せる。座標の単位はm。

時刻は0から1/fps秒刻み。長さが割り切れないときは元の終点を最後に足すので、
最後の間隔だけ短くなる。姿勢はhead_performanceの再生と同じく、
head_transform @ model_to_neutral の移動と拡大を線形、回転を最短経路の
球面線形で補間する。元のキーと同じ時刻では元の値をそのまま使う。

補間値は観測ではないので、元の目印の誤差や点数は引き継がない。report.jsonの
source.timesと各コマのsource_keys・fractionから、元の時刻と補間の根拠をたどれる。
fpsを下げて捨てた元のキーの値は戻せないので、元のフォルダーは残しておく。
"""
import argparse
import json
import math
import os
from pathlib import Path
import sys

import numpy as np

from . import head_clip, head_performance
from .head_basis import MAX_MODES

MIN_FPS, MAX_FPS = 1, 120
_FILES = ("keys.json", "report.json")


def _is_link(path):
    # os.path.isjunctionはPython 3.12以降のWindows用。
    return path.is_symlink() or getattr(os.path, "isjunction", lambda _: False)(path)


def _check_keys(keys):
    """係数の数を先頭キーに合わせて全キーを検証し、float32の時刻を返す。"""
    params = keys[0].get("params")
    params = params if isinstance(params, dict) else {}
    counts = [len(value) if isinstance(value, list) else 0
              for value in (params.get("identity"), params.get("expression"))]
    if max(counts) > MAX_MODES:
        raise ValueError(f"基底の数は{MAX_MODES}個までです")
    return head_clip._read_keys(keys, *counts)[0]


def _output_times(end, fps):
    """0から1/fps刻みの時刻に終点を足す。float32で終点と重なる刻みは省く。"""
    limit = np.float32(end)
    # 上限を1つ超えるまでしか作らないので、極端に長い入力でも止まる。
    times = [n / fps for n in range(head_clip.MAX_KEYS)]
    times = [time for time in times if np.float32(time) < limit] + [end]
    if len(times) > head_clip.MAX_KEYS:
        raise ValueError(
            f"変換後のキーが上限の{head_clip.MAX_KEYS}個を超えます。fpsを下げてください")
    return times


def _angles(q):
    """隣り合う単位クォータニオン間の回転角(rad)。微小角でも桁落ちしない。"""
    return 4 * np.arctan2(np.linalg.norm(q[1:] - q[:-1], axis=1),
                          np.linalg.norm(q[1:] + q[:-1], axis=1))


def _slerp(a, b, u):
    """単位クォータニオンの球面線形補間。a・bは_decomposeで同じ側にそろえてある。"""
    half = 2 * math.atan2(np.linalg.norm(b - a), np.linalg.norm(b + a))
    # sin(x)/xの比で表すと、角度0でも場合分けなしで計算できる。
    near, far, whole = (np.sinc(x * half / math.pi) for x in (1 - u, u, 1))
    q = a * ((1 - u) * near / whole) + b * (u * far / whole)
    return q / np.linalg.norm(q)


def _convert(tracked, fps):
    """trackedを検証して補間し、(keys, report, 期待する合成変換) を返す。"""
    source_keys, source, matrices = head_performance._load_record(tracked)
    _check_keys(source_keys)
    fit = np.array(source["model_to_neutral"], dtype=float)
    heads = np.array([f["head_transform"] for f in source["frames"]], dtype=float)
    pose = {name: value.astype(np.float64)
            for name, value in head_performance._decompose(matrices).items()}
    pose["rotation"] /= np.linalg.norm(pose["rotation"], axis=1, keepdims=True)
    # 0を足して-0.0を0.0へそろえる。
    source_times = [float(key["time"]) + 0.0 for key in source_keys]
    expressions = np.array([k["params"]["expression"] for k in source_keys], float)
    identity = source_keys[0]["params"]["identity"]
    times = _output_times(source_times[-1], fps)

    spans, expression = [], []
    mixed = {name: [] for name in pose}
    for time in times:
        i = int(np.searchsorted(source_times, time, side="right")) - 1
        j = i if source_times[i] == time else i + 1
        a, b = source_times[i], source_times[j]
        u = (time - a) / (b - a) if j > i else 0.0
        spans.append((i, j, u))
        expression.append(expressions[i] + (expressions[j] - expressions[i]) * u)
        for name in ("translation", "scale"):
            mixed[name].append(pose[name][i] + (pose[name][j] - pose[name][i]) * u)
        mixed["rotation"].append(
            _slerp(pose["rotation"][i], pose["rotation"][j], u))
    mixed = {name: np.array(value) for name, value in mixed.items()}
    expected = head_performance._compose(mixed)
    try:
        inverse = np.linalg.inv(fit)
    except np.linalg.LinAlgError:
        raise ValueError("model_to_neutral: 逆変換を求められません") from None
    with np.errstate(over="ignore", invalid="ignore"):
        head = expected @ inverse
    head[:, 3] = [0, 0, 0, 1]
    for index, (i, j, _) in enumerate(spans):
        # キー上と静止区間は、分解の丸めを加えず元の姿勢を使う。
        if np.array_equal(heads[i], heads[j]):
            head[index], expected[index] = heads[i], matrices[i]
    if not np.isfinite(head).all():
        raise ValueError("頭の変換が有限値に収まりません")

    keys = [dict(time=time, params=dict(identity=identity, expression=row.tolist()))
            for time, row in zip(times, expression)]
    # 最短経路の補間なので、1間隔で180度を超えて回ると再生時に逆回りになりうる。
    turned = np.concatenate([[0], np.cumsum(_angles(pose["rotation"]))])
    turns = np.diff(np.interp(times, source_times, turned))
    report = dict(
        units="m", frame_count=len(keys), duration=times[-1],
        model_to_neutral=source["model_to_neutral"],
        resample=dict(
            fps=fps, end_key_added=times[-1] != (len(times) - 1) / fps,
            last_step=times[-1] - times[-2],
            translation="linear", scale="linear", expression="linear",
            rotation="slerp_shortest",
            interpolated_count=sum(j > i for i, j, _ in spans),
            max_step_deg=math.degrees(_angles(mixed["rotation"]).max()),
            over_180deg_intervals=np.flatnonzero(turns > math.pi).tolist(),
            note="interpolatedがtrueの値は補間の計算値で、観測値ではない。"
                 "観測の誤差は元のreport.jsonのsource_keysの番号を参照する。"),
        source=dict(
            frame_count=len(source_keys), duration=source_times[-1],
            step_range=[float(np.diff(source_times).min()),
                        float(np.diff(source_times).max())],
            already_resampled="resample" in source, times=source_times),
        frames=[dict(time=time, head_transform=matrix.tolist(),
                     interpolated=j > i, source_keys=[i, j],
                     source_times=[source_times[i], source_times[j]], fraction=u)
                for time, matrix, (i, j, u) in zip(times, head, spans)])
    _check_keys(keys)
    return keys, report, expected


def _verify(dest, keys, report, expected):
    """保存した2ファイルを読み戻し、値と合成変換を照合する。"""
    saved, again, matrices = head_performance._load_record(dest)
    if saved != keys or again != report:
        raise ValueError("保存した内容が一致しません")
    _check_keys(saved)
    head_performance._decompose(matrices)
    # 中立が原点から極端に遠いと、逆変換で桁落ちする。float32の丸め程度まで許す。
    for part in (np.s_[:, :3, :3], np.s_[:, :3, 3]):
        size = np.abs(expected[part]).max()
        if part[2] == 3:
            size = max(size, 1.0)
        if not np.abs(matrices[part] - expected[part]).max() <= 2.0**-23 * size:
            raise ValueError("頭の変換を中立の変換と整合させる精度が足りません")


def _save(dest, keys, report, expected):
    """新規フォルダーへ保存して照合する。失敗時は自分が作ったものだけ片付ける。"""
    payloads = [(json.dumps(value, ensure_ascii=False, allow_nan=False) + "\n")
                .encode("utf-8") for value in (keys, report)]
    dest.mkdir()
    created = []
    try:
        for name, payload in zip(_FILES, payloads):
            with (dest / name).open("xb") as stream:
                created.append(dest / name)
                stream.write(payload)
        _verify(dest, keys, report, expected)
    except BaseException:
        try:
            for path in created:
                path.unlink()
            dest.rmdir()
        except OSError:
            pass
        raise


def resample(tracked, dest, *, fps):
    """trackedをfpsのキーへ変換して新規のdestへ保存し、reportの辞書を返す。

    不正な入力はValueError、既存の出力先はFileExistsErrorで、何も残さない。
    入力フォルダーと中の2ファイル、出力先がリンクなら拒否する。
    親フォルダーは作らない。
    """
    if type(fps) is not int or not MIN_FPS <= fps <= MAX_FPS:
        raise ValueError(f"fpsは{MIN_FPS}～{MAX_FPS}の整数にしてください")
    tracked, dest = Path(tracked), Path(dest)
    if os.path.lexists(dest):
        raise FileExistsError("出力先が既に存在します。上書きはしません")
    if any(_is_link(path) for path in (tracked, *(tracked / n for n in _FILES))):
        raise ValueError("入力にリンクは使えません")
    keys, report, expected = _convert(tracked, fps)
    _save(dest, keys, report, expected)
    return report


def main(argv=None):
    """CLI入口。成功は0、入力・入出力の誤りは2を返す。"""
    parser = argparse.ArgumentParser(
        prog="python -m halo.motion_studio.head_resample",
        description="head_trackの表情と頭の姿勢を、一定のfpsのキーへ変換する")
    parser.add_argument("tracked", type=Path, help="head_trackの出力フォルダー")
    parser.add_argument("dest", type=Path, help="新規の出力フォルダー。上書き不可")
    parser.add_argument("--fps", type=int, required=True,
                        help=f"変換後のfps({MIN_FPS}～{MAX_FPS}の整数)")
    args = parser.parse_args(argv)
    try:
        report = resample(args.tracked, args.dest, fps=args.fps)
    except ValueError as exc:
        print(f"エラー: {exc}", file=sys.stderr)
        return 2
    except (OSError, MemoryError) as exc:
        # 利用者名を含みうる絶対パスは表示しない。
        if isinstance(exc, FileExistsError):
            detail = "出力先が既に存在します。上書きはしません"
        else:
            detail = getattr(exc, "strerror", None) or type(exc).__name__
        print(f"エラー: 処理できません({detail})", file=sys.stderr)
        return 2
    info = report["resample"]
    print(f"{report['source']['frame_count']}キーを{report['frame_count']}キー"
          f"({info['fps']} fps、{report['duration']:g}秒、"
          f"補間 {info['interpolated_count']}キー)へ変換しました")
    if info["over_180deg_intervals"]:
        print(f"注意: 180度を超えて回る間隔が{len(info['over_180deg_intervals'])}個"
              "あり、再生時に逆回りになりえます。fpsを上げてください", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
