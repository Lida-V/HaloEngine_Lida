# Copyright (c) 2026 Lida
"""head_trackの結果から、表情の変形と頭の姿勢の両方が動くGLB 2.0を作る。

表情はhead_reduceで圧縮したモーフをそのまま使い、頭の姿勢は各キーの
head_transform @ model_to_neutral(モデル座標→観測座標)を移動・回転・拡大に
分けて同じノードで再生する。軸の変換はせず、観測座標の軸をそのまま保つ。

使い方:
    python -m halo.motion_studio.head_performance model.npz tracked out.glb \
        --max-targets 16 --tolerance-mm 0.1

trackedはhead_trackの出力フォルダー(keys.jsonとreport.json)。座標の単位はm。
許容値(mm)はモデル座標と観測座標の両方で守る。姿勢の誤差は各キーで評価する。
キー間は移動・拡大の線形補間と回転の球面線形補間で、観測値との差は測れない。
"""

import argparse
import io
import itertools
import json
import math
import os
import sys
import tempfile

import numpy as np

from halo.core.glb import Glb, Writer
from halo.motion_studio import head_reduce
from halo.motion_studio.head_basis import _unique_object
from halo.motion_studio.head_clip import (
    _FLOAT32_MAX, MAX_KEYS, MAX_KEYS_BYTES, MAX_OUTPUT_BYTES, MIN_KEYS,
    _float32, _publish,
)

MAX_REPORT_BYTES = 64 * 1024 * 1024
SIMILARITY_TOLERANCE = 1e-6  # せん断・非一様スケールとみなす相対差
_PATHS = {"translation": "VEC3", "rotation": "VEC4", "scale": "VEC3"}


def _finite_float(text):
    value = float(text)
    if not math.isfinite(value):
        raise ValueError("非有限値")
    return value


def _reject_constant(text):
    raise ValueError("非有限値")


def _load_json(folder, name, limit):
    """項目名の重複と非有限値を拒否してJSONを読む。"""
    path = os.path.join(folder, name)
    if not os.path.isfile(path):
        raise ValueError(f"{name}: 通常ファイルが見つかりません")
    with open(path, "rb") as stream:
        data = stream.read(limit + 1)
    if len(data) > limit:
        raise ValueError(f"{name}: ファイルが大きすぎます")
    try:
        return json.loads(
            data.decode("utf-8-sig"), object_pairs_hook=_unique_object,
            parse_float=_finite_float, parse_constant=_reject_constant,
        )
    except (ValueError, RecursionError):
        raise ValueError(
            f"{name}: 項目名の重複と非有限値がないUTF-8のJSONが必要です"
        ) from None


def _number(value, label):
    if type(value) not in (int, float):
        raise ValueError(f"{label}: 数値が必要です")
    try:
        number = float(value)
    except OverflowError:
        number = math.inf
    if not math.isfinite(number):
        raise ValueError(f"{label}: 有限値が必要です")
    return number


def _split(matrix, label):
    """一様スケールの相似変換だけを受け、(回転行列, 倍率) を返す。"""
    linear = matrix[:3, :3]
    peak = float(np.abs(linear).max())
    if not (np.isfinite(matrix).all() and peak > 0):
        raise ValueError(f"{label}: 有限で潰れていない変換が必要です")
    unit = linear / peak  # 桁あふれを避けて判定する
    determinant = float(np.linalg.det(unit))
    if determinant < 0:
        raise ValueError(f"{label}: 鏡映を含む変換は使えません")
    if determinant == 0:
        raise ValueError(f"{label}: 潰れた変換は使えません")
    scale = float(np.cbrt(determinant))
    shape = unit / scale
    if not np.abs(shape.T @ shape - np.eye(3)).max() <= SIMILARITY_TOLERANCE:
        raise ValueError(f"{label}: せん断・非一様スケールは使えません")
    u, _, vt = np.linalg.svd(shape)
    return u @ vt, scale * peak


def _matrix(value, label):
    if not isinstance(value, list) or len(value) != 4 or any(
        not isinstance(row, list) or len(row) != 4 for row in value
    ):
        raise ValueError(f"{label}: 4×4の配列が必要です")
    matrix = np.array([[_number(v, label) for v in row] for row in value])
    if not np.array_equal(matrix[3], [0, 0, 0, 1]):
        raise ValueError(f"{label}: 最終行は[0, 0, 0, 1]が必要です")
    _split(matrix, label)
    return matrix


def _load_tracked(tracked):
    """照合済みの (keys, モデル座標→観測座標の行列 (K,4,4)) を返す。"""
    keys, _, matrices = _load_record(tracked)
    return keys, matrices


def _load_record(tracked):
    """検証した報告と同じ読込結果を、姿勢の再計算にも使う。"""
    keys = _load_json(tracked, "keys.json", MAX_KEYS_BYTES)
    report = _load_json(tracked, "report.json", MAX_REPORT_BYTES)
    if not isinstance(keys, list) or not MIN_KEYS <= len(keys) <= MAX_KEYS:
        raise ValueError(f"keys.json: {MIN_KEYS}～{MAX_KEYS}個の配列が必要です")
    times = []
    for index, key in enumerate(keys):
        label = f"keys[{index}]"
        if not isinstance(key, dict):
            raise ValueError(f"{label}: オブジェクトが必要です")
        times.append(_number(key.get("time"), f"{label}.time"))
        if index and times[-1] <= times[-2]:
            raise ValueError(f"{label}: timeが重複しているか、逆行しています")
    if not isinstance(report, dict):
        raise ValueError("report.json: オブジェクトが必要です")
    if report.get("units") != "m":
        raise ValueError("report.json: unitsはmが必要です")
    frames = report.get("frames")
    if not isinstance(frames, list) or len(frames) != len(keys):
        raise ValueError("report.json: framesの数がkeys.jsonと一致しません")
    if _number(report.get("frame_count"), "frame_count") != len(keys):
        raise ValueError("report.json: frame_countがkeys.jsonと一致しません")
    if _number(report.get("duration"), "duration") != times[-1]:
        raise ValueError("report.json: durationがkeys.jsonと一致しません")
    fit = _matrix(report.get("model_to_neutral"), "model_to_neutral")
    matrices = []
    for index, (frame, time) in enumerate(zip(frames, times)):
        label = f"frames[{index}]"
        if not isinstance(frame, dict):
            raise ValueError(f"{label}: オブジェクトが必要です")
        if _number(frame.get("time"), f"{label}.time") != time:
            raise ValueError(f"{label}: timeがkeys.jsonと一致しません")
        head = _matrix(frame.get("head_transform"), f"{label}.head_transform")
        with np.errstate(over="ignore", invalid="ignore"):
            matrices.append(head @ fit)
    return keys, report, np.array(matrices)


def _quaternion(r):
    """回転行列を単位クォータニオン(xyzw)にする。180度付近でも桁落ちしない。"""
    squares = np.array([
        1 + r[0, 0] - r[1, 1] - r[2, 2], 1 - r[0, 0] + r[1, 1] - r[2, 2],
        1 - r[0, 0] - r[1, 1] + r[2, 2], 1 + r[0, 0] + r[1, 1] + r[2, 2],
    ])
    xy, xz, yz = r[1, 0] + r[0, 1], r[2, 0] + r[0, 2], r[2, 1] + r[1, 2]
    wx, wy, wz = r[2, 1] - r[1, 2], r[0, 2] - r[2, 0], r[1, 0] - r[0, 1]
    table = np.array([
        [squares[0], xy, xz, wx], [xy, squares[1], yz, wy],
        [xz, yz, squares[2], wz], [wx, wy, wz, squares[3]],
    ])
    row = table[squares.argmax()]  # 最大成分で割る行を選ぶ
    return row / np.linalg.norm(row)


def _decompose(matrices):
    """行列列をfloat32の移動・回転(xyzw)・拡大に分ける。"""
    rotations, scales = [], []
    for index, matrix in enumerate(matrices):
        rotation, scale = _split(matrix, f"frames[{index}]の合成変換")
        rotations.append(_quaternion(rotation))
        scales.append([scale] * 3)
    translation = _float32(matrices[:, :3, 3], "移動")
    scale = _float32(scales, "拡大")
    if not (scale >= np.finfo(np.float32).tiny).all():
        raise ValueError("拡大: float32で表すには小さすぎます")
    rotation = _float32(rotations, "回転")
    # 丸めた後の値で隣と同じ側の符号を選び、補間が遠回りしないようにする。
    for index in range(1, len(rotation)):
        if rotation[index].astype(float) @ rotation[index - 1].astype(float) < 0:
            rotation[index] *= -1
    return {"translation": translation, "rotation": rotation, "scale": scale}


def _compose(pose):
    """移動・回転・拡大から、再生される (K,4,4) を組み立てる。"""
    q = pose["rotation"].astype(np.float64)
    q /= np.linalg.norm(q, axis=1, keepdims=True)
    x, y, z, w = q.T
    result = np.zeros((len(q), 4, 4))
    result[:, :3, :3] = np.array([
        [1 - 2 * (y*y + z*z), 2 * (x*y - z*w), 2 * (x*z + y*w)],
        [2 * (x*y + z*w), 1 - 2 * (x*x + z*z), 2 * (y*z - x*w)],
        [2 * (x*z - y*w), 2 * (y*z + x*w), 1 - 2 * (x*x + y*y)],
    ]).transpose(2, 0, 1) * pose["scale"].astype(np.float64)[:, None, :]
    result[:, :3, 3] = pose["translation"]
    result[:, 3, 3] = 1
    return result


def _corners(shape):
    """各キーの変形後の全頂点を必ず含む箱の8隅 (K,8,3) を返す。"""
    base, _, _, targets, weights = shape
    low = np.repeat(base.min(axis=0)[None].astype(float), len(weights), axis=0)
    high = np.repeat(base.max(axis=0)[None].astype(float), len(weights), axis=0)
    for target, weight in zip(targets, weights.T.astype(float)):
        a = np.multiply.outer(weight, target.min(axis=0).astype(float))
        b = np.multiply.outer(weight, target.max(axis=0).astype(float))
        low += np.minimum(a, b)
        high += np.maximum(a, b)
    box = np.stack([low, high])
    return np.stack([
        np.stack([box[side, :, axis] for axis, side in enumerate(corner)], axis=1)
        for corner in itertools.product((0, 1), repeat=3)
    ], axis=1)


def _pose_error(matrices, pose, corners):
    """姿勢の分解と丸めによる、各キーの頂点のずれの上限(mm)を返す。

    ずれの長さは位置の凸関数なので、箱の隅での最大が全頂点の上限になる。
    """
    with np.errstate(over="ignore", invalid="ignore"):
        played = _compose(pose)
        gap = played - matrices
        moved = np.einsum("kij,knj->kni", gap[:, :3, :3], corners)
        moved += gap[:, None, :3, 3]
        world = np.einsum("kij,knj->kni", np.abs(played[:, :3, :3]),
                          np.abs(corners)) + np.abs(played[:, None, :3, 3])
        if not (world <= _FLOAT32_MAX).all():
            raise ValueError("再生時の頂点がfloat32の範囲を超えるおそれがあります")
        error = float(np.linalg.norm(moved, axis=2).max() * 1000)
    if not math.isfinite(error):
        raise ValueError("姿勢の誤差を評価できません")
    return error


def _write(source, pose, path):
    """圧縮済みGLBへ姿勢を足す。形状・モーフ・既存の添字は変えない。"""
    glb = Glb(source)
    writer = Writer()
    writer.j.update(glb.j)
    data = glb.bin[:glb.j["buffers"][0]["byteLength"]]
    animation = writer.j["animations"][0]
    channel, sampler = animation["channels"][0], animation["samplers"][0]
    if channel["target"]["path"] != "weights":
        # 静止表情の仮の移動は末尾にある。取り除いて実際の姿勢に入れ替える。
        accessors, views = writer.j["accessors"], writer.j["bufferViews"]
        last = accessors[-1]
        if (sampler["output"] != len(accessors) - 1
                or last["bufferView"] != len(views) - 1):
            raise ValueError("仮チャンネルの配置が想定と異なります")
        accessors.pop()
        data = data[:views.pop()["byteOffset"]]
        animation["channels"], animation["samplers"] = [], []
    writer.b = io.BytesIO()
    writer.b.write(data)
    node = writer.j["nodes"][0]
    for name, kind in _PATHS.items():
        animation["samplers"].append({
            "input": sampler["input"],
            "output": writer.acc(pose[name], kind, mm=True),
            "interpolation": "LINEAR",
        })
        animation["channels"].append({
            "sampler": len(animation["samplers"]) - 1,
            "target": {"node": 0, "path": name},
        })
        node[name] = pose[name][0].tolist()  # アニメ停止時は先頭キーの姿勢
    animation["name"] = "head_performance"
    writer.save(path)


def _read_back(source, path, times, pose):
    """保存した値を照合し、読み戻した (形状, 姿勢) を返す。"""
    before, after = Glb(source), Glb(path)
    shape = head_reduce._read_back(source, len(times))
    # 静止表情では先頭が移動チャンネルになるが、重みは参照されない。
    saved = head_reduce._read_back(path, len(times))
    same = before.j["meshes"] == after.j["meshes"] and all(
        np.array_equal(a, b) for a, b in zip(shape, saved)
    )
    if not same or not np.array_equal(saved[2], times):
        raise ValueError("書き出した形状・モーフ・時刻が一致しません")
    animation = after.j["animations"][0]
    found = {}
    for channel in animation["channels"]:
        name = channel["target"]["path"]
        sampler = animation["samplers"][channel["sampler"]]
        if (name in found or channel["target"]["node"] != 0
                or sampler["interpolation"] != "LINEAR"
                or not np.array_equal(after.acc(sampler["input"])[:, 0], times)):
            raise ValueError("書き出したアニメの構成が一致しません")
        found[name] = after.acc(sampler["output"])
    expected = set(_PATHS) | ({"weights"} if len(saved[3]) else set())
    if set(found) != expected or any(
        not np.array_equal(found[name], pose[name])
        or not np.array_equal(
            np.float32(after.j["nodes"][0][name]), pose[name][0])
        for name in _PATHS
    ):
        raise ValueError("書き出した姿勢が一致しません")
    return saved, {name: found[name] for name in _PATHS}


def export(model, tracked, output, *, max_targets=16, tolerance_mm=0.1):
    """trackedを新規のoutputへGLBとして書き、概要の辞書を返す。

    不正な入力や許容値超過はValueError、既存の出力先はFileExistsErrorで、
    何も残さない。親フォルダーは作らない。概要はhead_reduceの項目に加え、
    pose_error_mm(姿勢の丸めの上限)、world_error_mm(観測座標での合計の上限)、
    scale_range、max_step_deg(隣接キー間の最大回転角)を持つ。
    """
    limit, tolerance = head_reduce._check_options(max_targets, tolerance_mm)
    if os.path.lexists(output):
        raise FileExistsError("出力先が既に存在します。上書きはしません")
    keys, matrices = _load_tracked(tracked)
    pose = _decompose(matrices)
    times = _float32([key["time"] for key in keys], "time")
    largest = float(pose["scale"].max())

    parent = os.path.dirname(os.path.abspath(output))
    with tempfile.TemporaryDirectory(
        prefix=".head_performance_", dir=parent
    ) as work:
        final = os.path.join(work, "performance.glb")
        budget = tolerance / max(1.0, largest)
        for attempt in range(2):
            reduced = os.path.join(work, f"reduced_{attempt}.glb")
            try:
                summary = head_reduce.export(
                    model, keys, reduced, max_targets=limit, tolerance_mm=budget
                )
            except ValueError as exc:
                raise ValueError(f"表情の圧縮(モデル座標): {exc}") from exc
            shape = head_reduce._read_back(reduced, len(keys))
            rounding = _pose_error(matrices, pose, _corners(shape))
            if summary["max_error_mm"] * largest + rounding <= tolerance:
                break
            # 姿勢の丸め分を先に取り、残りを表情の圧縮へ割り当て直す。
            budget = min(budget, (tolerance - rounding) / largest * 0.99)
            if budget <= 0:
                break
        _write(reduced, pose, final)
        size = os.path.getsize(final)
        if size > MAX_OUTPUT_BYTES:
            raise ValueError("出力が大きすぎます")
        saved, played = _read_back(reduced, final, times, pose)
        rounding = _pose_error(matrices, played, _corners(saved))
        total = summary["max_error_mm"] * largest + rounding
        if not total <= tolerance:
            raise ValueError(
                f"観測座標での誤差の上限 {total:.6g} mm"
                f"(うち姿勢の丸め {rounding:.6g} mm)が"
                f"許容誤差 {tolerance:g} mm を超えています"
            )
        _publish(final, output)
    q = pose["rotation"].astype(np.float64)
    # 差と和の長さで求めると、小さな角度も桁落ちしない。
    steps = 4 * np.arctan2(np.linalg.norm(q[1:] - q[:-1], axis=1),
                           np.linalg.norm(q[1:] + q[:-1], axis=1))
    summary.update(
        tolerance_mm=tolerance, bytes=size, pose_error_mm=rounding,
        world_error_mm=total, max_step_deg=math.degrees(float(steps.max())),
        scale_range=[float(pose["scale"].min()), largest],
    )
    return summary


def main(argv=None):
    """CLI入口。成功は0、入力・入出力の誤りは2を返す。"""
    parser = argparse.ArgumentParser(
        prog="python -m halo.motion_studio.head_performance",
        description="head_trackの結果から、表情と頭の姿勢が動くGLBを生成する",
    )
    parser.add_argument("model", help="入力モデル(.npz)")
    parser.add_argument("tracked", help="head_trackの出力フォルダー")
    parser.add_argument("output", help="新規出力(.glb)。上書き不可")
    parser.add_argument("--max-targets", type=int, default=16,
                        help="モーフの上限本数(1～32、既定16)")
    parser.add_argument("--tolerance-mm", type=float, default=0.1,
                        help="頂点の最大距離の許容値(mm、既定0.1)")
    args = parser.parse_args(argv)
    try:
        summary = export(
            args.model, args.tracked, args.output,
            max_targets=args.max_targets, tolerance_mm=args.tolerance_mm,
        )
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
    print(
        f"頂点 {summary['vertices']}、キー {summary['keys']}、"
        f"モーフ {summary['targets']} 本、"
        f"観測座標での誤差の上限 {summary['world_error_mm']:.6g} mm、"
        f"キー間の最大回転 {summary['max_step_deg']:.3g} 度で出力しました"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
