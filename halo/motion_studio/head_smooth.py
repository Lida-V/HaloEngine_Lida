# Copyright (c) 2026 Lida
"""head_trackの結果(表情と頭の姿勢)から、キーごとの小さな揺れを減らす。

使い方:
    python -m halo.motion_studio.head_smooth tracked dest \
        --radius 0.10 --pose 0.6 --expression 0.35

trackedはhead_track(またはhead_resample)の出力フォルダー。destは新規フォルダーで、
同じ形のkeys.jsonとreport.jsonを保存し、そのままhead_performanceへ渡せる。
座標の単位はm、radiusは秒。

各キーの前後radius秒未満のキーを、時刻差dtの重み 1 - |dt| / radius で平均し、
元の値から平均へpose・expression(0～1)の割合だけ近づける。0ならその値を変えない。
姿勢はhead_transform @ model_to_neutral の移動・回転・拡大に分けて平均する。
回転は中心のキーと同じ半球に符号をそろえた単位クォータニオンの平均を使う。

両端のキー・全キーの時刻・identityは変えない。重みは時刻差だけで決まり、キーの密度は
補正しないので、両端の近くや不均等な時刻では、キーの多い側へ平均が寄る。
速い動きの山も小さくなる。元の値は戻せないので、元のフォルダーは残しておく。
"""
import argparse
import math
import os
from pathlib import Path
import sys

import numpy as np

from . import head_performance, head_resample

_MIN_WEIGHT = 1e-9  # 時刻差がradiusと等しいときの丸め誤差を、近傍に数えない


def _check_options(radius, pose, expression):
    radius = head_performance._number(radius, "radius")
    if radius <= 0:
        raise ValueError("radiusは0より大きい秒数にしてください")
    strengths = []
    for name, value in (("pose", pose), ("expression", expression)):
        value = head_performance._number(value, name)
        if not 0 <= value <= 1:
            raise ValueError(f"{name}は0～1にしてください")
        strengths.append(value)
    return radius, *strengths


def _windows(times, radius):
    """各キーの (近傍の番号, 合計1の重み) を返す。両端は自分だけにする。"""
    result = []
    for index, center in enumerate(times):
        gap = np.abs(times - center)
        near = np.flatnonzero(gap < radius)
        weight = 1 - gap[near] / radius
        near, weight = near[weight > _MIN_WEIGHT], weight[weight > _MIN_WEIGHT]
        if index in (0, len(times) - 1):
            near, weight = np.array([index]), np.ones(1)
        result.append((near, weight / weight.sum()))
    return result


def _blend(values, index, near, weight, strength):
    """中心との差を平均するので、近傍が同じ値なら丸めなしで元の値になる。"""
    center = values[index]
    return center + strength * (weight @ (values[near] - center))


def _blend_rotation(rotation, index, near, weight, strength):
    center = rotation[index]
    aligned = rotation[near] * np.where(rotation[near] @ center < 0, -1, 1)[:, None]
    # 全て中心と同じ半球にあり、中心の重みは正なので、和は0にならない。
    mean = weight @ aligned
    return head_resample._slerp(center, mean / np.linalg.norm(mean), strength)


def _angles_deg(a, b):
    """対応する単位クォータニオン間の最短の回転角(度)。符号の違いは無視する。"""
    minus, plus = np.linalg.norm(a - b, axis=1), np.linalg.norm(a + b, axis=1)
    return np.degrees(4 * np.arctan2(np.minimum(minus, plus), np.maximum(minus, plus)))


def _convert(tracked, radius, pose, expression):
    """trackedを検証して平滑化し、(keys, report, 期待する合成変換) を返す。"""
    source_keys, source, matrices = head_performance._load_record(tracked)
    head_resample._check_keys(source_keys)
    parts = {name: value.astype(np.float64)
             for name, value in head_performance._decompose(matrices).items()}
    parts["rotation"] /= np.linalg.norm(parts["rotation"], axis=1, keepdims=True)
    heads = np.array([f["head_transform"] for f in source["frames"]], dtype=float)
    before = np.array([k["params"]["expression"] for k in source_keys], dtype=float)
    windows = _windows(np.array([k["time"] for k in source_keys], float), radius)

    after = before.copy()
    mixed = {name: value.copy() for name, value in parts.items()}
    moved = np.zeros(len(heads), dtype=bool)
    for index, (near, weight) in enumerate(windows):
        if expression > 0:
            after[index] = _blend(before, index, near, weight, expression)
        # 近傍の姿勢が全て同じなら、分解の丸めを加えず元の姿勢を使う。
        if pose > 0 and (heads[near] != heads[index]).any():
            moved[index] = True
            for name in ("translation", "scale"):
                mixed[name][index] = _blend(parts[name], index, near, weight, pose)
            mixed["rotation"][index] = _blend_rotation(
                parts["rotation"], index, near, weight, pose)

    head, expected = heads.copy(), matrices.copy()
    if moved.any():
        expected[moved] = head_performance._compose(
            {name: value[moved] for name, value in mixed.items()})
        try:
            inverse = np.linalg.inv(np.array(source["model_to_neutral"], dtype=float))
        except np.linalg.LinAlgError:
            raise ValueError("model_to_neutral: 逆変換を求められません") from None
        with np.errstate(over="ignore", invalid="ignore"):
            head[moved] = expected[moved] @ inverse
        head[moved, 3] = [0, 0, 0, 1]
        if not np.isfinite(head).all():
            raise ValueError("頭の変換が有限値に収まりません")

    changed = (after != before).any(axis=1)
    keys = [{**key, "params": {**key["params"], "expression": row.tolist()}}
            if edited else key
            for key, row, edited in zip(source_keys, after, changed)]
    correction = dict(
        translation_mm=1000 * np.linalg.norm(
            expected[:, :3, 3] - matrices[:, :3, 3], axis=1),
        rotation_deg=_angles_deg(mixed["rotation"], parts["rotation"]),
        scale_ratio=np.abs(mixed["scale"][:, 0] / parts["scale"][:, 0] - 1),
        expression_max=np.abs(after - before).max(axis=1, initial=0))
    report = dict(
        units="m", frame_count=len(keys), duration=source["duration"],
        model_to_neutral=source["model_to_neutral"],
        smooth=dict(
            radius=radius, pose=pose, expression=expression,
            weight="1 - |dt| / radius",
            rotation="center_hemisphere_quaternion_mean",
            endpoints="unchanged",
            pose_changed_count=int(moved.sum()),
            expression_changed_count=int(changed.sum()),
            correction={name: dict(max=float(value.max()),
                                   rms=math.hypot(*value) / math.sqrt(len(value)))
                        for name, value in correction.items()},
            max_step_deg={
                name: float(_angles_deg(q[1:], q[:-1]).max())
                for name, q in (("before", parts["rotation"]),
                                ("after", mixed["rotation"]))},
            note="平滑化した値は計算値で、観測値ではない。補正量は元の値との差で、"
                 "精度の実測ではない。移動はモデル原点の観測座標での差。"
                 "観測の誤差は元のreport.jsonの同じ番号を参照する。"),
        source=dict(frame_count=len(source_keys), duration=source["duration"],
                    already_resampled="resample" in source,
                    already_smoothed="smooth" in source),
        frames=[dict(time=key["time"], head_transform=matrix.tolist(),
                     smoothed=dict(pose=bool(moved[i]), expression=bool(changed[i])),
                     correction={name: float(value[i])
                                 for name, value in correction.items()})
                for i, (key, matrix) in enumerate(zip(keys, head))])
    head_resample._check_keys(keys)
    return keys, report, expected


def smooth(tracked, dest, *, radius=0.10, pose=0.6, expression=0.35):
    """trackedを平滑化して新規のdestへ保存し、reportの辞書を返す。

    radiusは平均する範囲(片側の秒数)、poseとexpressionは強さ(0～1、0は変更なし)。
    不正な入力はValueError、既存の出力先はFileExistsErrorで、何も残さない。
    入力フォルダーと中の2ファイル、出力先がリンクなら拒否する。
    親フォルダーは作らない。
    """
    options = _check_options(radius, pose, expression)
    tracked, dest = Path(tracked), Path(dest)
    if os.path.lexists(dest):
        raise FileExistsError("出力先が既に存在します。上書きはしません")
    if any(head_resample._is_link(path) for path in (
            tracked, *(tracked / name for name in head_resample._FILES))):
        raise ValueError("入力にリンクは使えません")
    keys, report, expected = _convert(tracked, *options)
    head_resample._save(dest, keys, report, expected)
    return report


def main(argv=None):
    """CLI入口。成功は0、入力・入出力の誤りは2を返す。"""
    parser = argparse.ArgumentParser(
        prog="python -m halo.motion_studio.head_smooth",
        description="head_trackの表情と頭の姿勢の小さな揺れを減らす")
    parser.add_argument("tracked", type=Path, help="head_trackの出力フォルダー")
    parser.add_argument("dest", type=Path, help="新規の出力フォルダー。上書き不可")
    parser.add_argument("--radius", type=float, default=0.10,
                        help="平均する範囲(片側の秒数、既定0.10)")
    parser.add_argument("--pose", type=float, default=0.6,
                        help="姿勢の強さ(0～1、0は変更なし、既定0.6)")
    parser.add_argument("--expression", type=float, default=0.35,
                        help="表情の強さ(0～1、0は変更なし、既定0.35)")
    args = parser.parse_args(argv)
    try:
        report = smooth(args.tracked, args.dest, radius=args.radius,
                        pose=args.pose, expression=args.expression)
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
    info = report["smooth"]
    peak = {name: value["max"] for name, value in info["correction"].items()}
    print(f"{report['frame_count']}キーのうち姿勢 {info['pose_changed_count']}、"
          f"表情 {info['expression_changed_count']} キーを平滑化しました"
          f"(最大の補正: 移動 {peak['translation_mm']:.3g} mm、"
          f"回転 {peak['rotation_deg']:.3g} 度、"
          f"表情の係数 {peak['expression_max']:.3g})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
