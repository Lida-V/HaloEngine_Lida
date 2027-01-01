"""皮膚変形済み頂点に、筋の短縮に応じた膨らみを加える。

座標・offset・radius は m、max_mm と報告値は mm。姿勢は列ベクトル規約の
剛体4x4行列 (world = R @ offset + t)。対象は2点を結ぶ直線の筋だけ。

基準(フレーム0)の長さを L0、現在長を L とし、断面倍率 1 + a*sin^2(pi*t) の
二乗平均が L0/L になる a を求める(体積一定の近似)。変位は軸から外向きに
d*a*sin^2(pi*t)*(1-(d/radius)^2)^2*weight。radius は筋の太さではなく影響半径で、
皮膚面を含む大きさが必要。径方向の減衰と上限のため厳密な体積保存ではない。
生体の実測に合わせた値ではなく、見た目用の幾何モデルである。
"""
from __future__ import annotations

import argparse
import copy
import io
import json
import math
from pathlib import Path

import numpy as np

_PEAK = 0.64 / math.sqrt(5.0)  # u*(1-u^2)^2 の最大値 (u=1/sqrt(5))
_FOLD_LIMIT = 1.2  # a<1.25 なら径方向の写像は単調で、面が裏返らない
_EPS = 1e-6  # m。これ以下の短縮は数値誤差とみなす


def _has_bool(value):
    if isinstance(value, np.ndarray):
        return value.dtype.kind == "b"
    if isinstance(value, (list, tuple)):
        return any(_has_bool(item) for item in value)
    return isinstance(value, (bool, np.bool_))


def _array(value, name, shape):
    """有限の実数配列をfloat64の複製で返す。shapeのNoneは任意長。"""
    if _has_bool(value):
        raise ValueError(f"{name}: 真偽値は使えません")
    try:
        raw = np.asarray(value)
    except ValueError as exc:
        raise ValueError(f"{name}: 配列の形が不正です") from exc
    if raw.dtype.kind not in "iuf":
        raise ValueError(f"{name}: 実数の配列が必要です")
    if raw.ndim != len(shape) or any(
        want is not None and got != want for got, want in zip(raw.shape, shape)
    ):
        raise ValueError(f"{name}: 形 {raw.shape} は不正です (必要: {shape})")
    result = np.array(raw, dtype=np.float64)
    if not np.isfinite(result).all():
        raise ValueError(f"{name}: NaNまたは無限大があります")
    return result


def _positive(value, name, upper):
    number = float(_array(value, name, ()))
    if not 0.0 < number <= upper:
        raise ValueError(f"{name}: 0より大きく{upper:g}以下が必要です(単位を確認)")
    return number


def _poses(poses, frames):
    if not isinstance(poses, (list, tuple)) or len(poses) != frames:
        raise ValueError("poses: 頂点のフレーム数と同じ長さのリストが必要です")
    result = []
    for index, pose in enumerate(poses):
        if not isinstance(pose, dict):
            raise ValueError(f"poses[{index}]: 関節名から行列への辞書が必要です")
        checked = {}
        for joint, value in pose.items():
            if value is None:
                continue
            name = f"poses[{index}][{joint!r}]"
            matrix = _array(value, name, (4, 4))
            rotation = matrix[:3, :3]
            if (
                not np.allclose(matrix[3], (0, 0, 0, 1), rtol=0, atol=1e-6)
                or not np.allclose(rotation.T @ rotation, np.eye(3), rtol=0, atol=1e-4)
                or np.linalg.det(rotation) <= 0
            ):
                raise ValueError(f"{name}: 剛体変換ではありません")
            checked[joint] = matrix
        result.append(checked)
    return result


def _anchors(metadata, line):
    """選択した筋の[(関節名, offset), ...]を返す。直線2点以外は拒否する。"""
    if isinstance(line, (bool, np.bool_)) or not isinstance(line, (int, np.integer)):
        raise ValueError("line: 0始まりの整数が必要です")
    try:
        lines = metadata["muscles"]["lines"]
    except (KeyError, TypeError) as exc:
        raise ValueError("metadata: muscles.lines がありません") from exc
    if not isinstance(lines, list) or not 0 <= line < len(lines):
        raise ValueError(f"line {line}: muscles.lines の範囲外です")
    item = lines[line]
    path = item.get("path") if isinstance(item, dict) else None
    if not isinstance(path, list) or len(path) < 2:
        raise ValueError(f"line {line}: 2点のpathが必要です")
    if len(path) != 2:
        raise ValueError(f"line {line}: wrapped_path は未対応です(直線2点のみ)")
    result = []
    for index, point in enumerate(path):
        if not isinstance(point, dict) or not isinstance(point.get("joint"), str):
            raise ValueError(f"line {line} path[{index}]: jointが不正です")
        offset = _array(point.get("offset"), f"line {line} path[{index}].offset", (3,))
        if np.linalg.norm(offset) > 10:
            raise ValueError(f"line {line} path[{index}].offset: 10mを超えています(単位を確認)")
        result.append((point["joint"], offset))
    return result


def _evaluate(metadata, poses, line, frames):
    """評価器を呼び、契約を確かめて (報告全体, 選択行) を返す。"""
    from .anatomy import evaluate_muscles

    # 計測側はJSONと同じ配列型を検査する。変形側は行列演算用の配列を保持する。
    rows = [{joint: matrix.tolist() for joint, matrix in pose.items()} for pose in poses]
    report = evaluate_muscles(metadata, rows)
    if not isinstance(report, dict) or any(
        key not in report for key in ("frames", "attribution", "evaluated", "skipped")
    ):
        raise ValueError("evaluate_muscles: 報告に必要な項目がありません")
    if report["frames"] != frames:
        raise ValueError("evaluate_muscles: フレーム数が一致しません")
    for item in report["skipped"]:
        if item["line"] == line:
            raise ValueError(f"line {line}: 評価対象外です ({item['reason']})")
    rows = [item for item in report["evaluated"] if item["line"] == line]
    if len(rows) != 1 or len(rows[0]["lengths_mm"]) != frames:
        raise ValueError(f"line {line}: 評価結果がないか、長さが不正です")
    return report, rows[0]


def _segment(anchors, pose):
    if any(joint not in pose for joint, _ in anchors):
        return None
    return [pose[joint][:3, :3] @ offset + pose[joint][:3, 3] for joint, offset in anchors]


def deform(vertices, metadata, poses, *, line, radius, weights=None, max_mm=6.0):
    """変形済み頂点(F,N,3)に膨らみを加え、(float64の新配列, 報告)を返す。

    入力は変更しない。フレーム0、伸長時、関節欠落時、筋の両端と影響半径外は
    元の座標のまま。フレーム0の関節が欠ければ基準長がないため全体を変えない。
    未対応の筋・不正な入力はValueErrorにする。weightsは(N,)の0から1。
    上限は頂点ごとの切り捨てではなく、フレーム全体の振幅を下げて守る。
    """
    source = _array(vertices, "vertices", (None, None, 3))
    frames, count, _ = source.shape
    if not frames or not count:
        raise ValueError("vertices: フレームと頂点が1つ以上必要です")
    if np.ptp(source, axis=1).max() > 50:
        raise ValueError("vertices: 1フレームの広がりが50mを超えています(単位を確認)")
    radius = _positive(radius, "radius", 1.0)
    max_mm = _positive(max_mm, "max_mm", 100.0)
    mask = np.ones(count) if weights is None else _array(weights, "weights", (count,))
    if mask.min() < 0 or mask.max() > 1:
        raise ValueError("weights: 0から1の範囲が必要です")
    anchors = _anchors(metadata, line)
    line = int(line)
    checked = _poses(poses, frames)
    evaluation, row = _evaluate(metadata, checked, line, frames)

    segments = [_segment(anchors, pose) for pose in checked]
    lengths = [None if s is None else float(np.linalg.norm(s[1] - s[0])) for s in segments]
    for index, (own, given) in enumerate(zip(lengths, row["lengths_mm"])):
        # 評価器側の丸めを許し、座標規約や単位の食い違いは検出する。
        if (own is None) != (given is None) or (
            own is not None and not abs(own * 1000 - _array(given, "lengths_mm", ())) <= 0.51
        ):
            raise ValueError(f"evaluate_muscles: フレーム{index}の長さが付着点と一致しません")

    result = source.copy()
    cap = max_mm / 1000 / (radius * _PEAK) * (1 - 1e-9)  # 座標加算の丸め用の余裕
    base = lengths[0]
    peaks, states, limited = [], [], []
    for index, (segment, length) in enumerate(zip(segments, lengths)):
        was_limited = False
        if length is None:
            state = "missing_joints"
        elif base is None:
            state = "missing_reference"
        elif index == 0:
            state = "reference"
        elif base <= _EPS or length <= _EPS:
            state = "degenerate"
        elif base - length <= _EPS:
            state = "not_shortened"
        else:
            state = "bulged"
            # 1 + a + 3/8*a^2 = L0/L の正の解 (sin^2の平均1/2、二乗平均3/8)
            amplitude = (math.sqrt(1 + 1.5 * (base / length - 1)) - 1) / 0.75
            allowed = min(cap, _FOLD_LIMIT)
            was_limited = amplitude > allowed
            amplitude = min(amplitude, allowed)
            axis = (segment[1] - segment[0]) / length
            relative = source[index] - segment[0]
            along = relative @ axis
            radial = relative - along[:, None] * axis
            t = along / length
            u2 = np.einsum("ij,ij->i", radial, radial) / radius**2
            active = (t > 0) & (t < 1) & (u2 < 1) & (mask > 0)
            gain = amplitude * np.sin(np.pi * t[active]) ** 2
            gain *= (1 - u2[active]) ** 2 * mask[active]
            result[index, active] += radial[active] * gain[:, None]
        states.append(state)
        limited.append(was_limited)
        peaks.append(float(np.linalg.norm(result[index] - source[index], axis=1).max() * 1000))

    report = {
        "frames": frames,
        "attribution": copy.deepcopy(evaluation["attribution"]),
        "line": line,
        "muscle": row["muscle"],
        "radius_m": radius,
        "max_mm": max_mm,
        "lengths_mm": [None if value is None else value * 1000 for value in lengths],
        "peak_mm": peaks,
        "status": states,
        "limited": limited,
        "missing_joints": copy.deepcopy(row["missing_joints"]),
        "skipped": copy.deepcopy(evaluation["skipped"]),
        "model": "approximate_volume_conservation",
        "anatomically_validated": False,
    }
    return result, report


def deform_timeline(vertices, metadata, result, *, line, shot=None, **options):
    """制作机の関節位置だけで決まる2点経路用。回転を伴う付着点は行列入力を使う。"""
    from .anatomy import timeline
    anchors = _anchors(metadata, line)
    if any(np.any(offset) for _, offset in anchors):
        raise ValueError("timelineからは回転を復元できません。offsetがある場合は姿勢行列を指定してください")
    rows = timeline(result, shot)
    poses = []
    for row in rows:
        pose = {}
        for joint, _ in anchors:
            if row.get(joint) is not None:
                matrix = np.eye(4)
                matrix[:3, 3] = _array(row[joint], joint, (3,))
                pose[joint] = matrix
        poses.append(pose)
    if any(not any(joint in p for p in poses) for joint, _ in anchors):
        raise ValueError("指定した経路の関節がカット内にありません")
    moved, report = deform(vertices, metadata, poses, line=line, **options)
    report.update(shot=rows[0]["shot"], start_frame=rows[0]["frame"])
    return moved, report


def _load_array(path):
    with open(path, "rb") as stream:
        value = np.load(stream, allow_pickle=False)
        if not isinstance(value, np.ndarray):
            raise ValueError(f"{path}: 単一配列の.npyが必要です")
        return value


def _load_json(path):
    def reject(value):
        raise ValueError(f"{path}: 非有限値 {value} は使えません")

    return json.loads(Path(path).read_text(encoding="utf-8"), parse_constant=reject)


def main(argv=None):
    """CLI。npzのverticesに頂点、reportにJSON文字列を保存し、報告も表示する。"""
    parser = argparse.ArgumentParser(description="直線筋の短縮による膨らみを頂点へ加える")
    parser.add_argument("vertices", help="変形済み頂点(F,N,3)、m、.npy")
    parser.add_argument("metadata", help="muscles.linesを含むJSON")
    parser.add_argument("poses", help="関節行列のJSONリスト、または制作机のresult.json")
    parser.add_argument("--shot", type=int, help="result.json内のカット番号")
    parser.add_argument("out", help="新規の.npz(上書きしない)")
    parser.add_argument("--line", type=int, required=True, help="筋の番号(0始まり)")
    parser.add_argument("--radius", type=float, required=True, help="影響半径(m)")
    parser.add_argument("--weights", help="頂点の重み(N,)、.npy")
    parser.add_argument("--max-mm", type=float, default=6.0, help="最大変位(mm)")
    args = parser.parse_args(argv)
    out = Path(args.out)
    try:
        if out.suffix.lower() != ".npz":
            raise ValueError("out: 拡張子は.npzにしてください")
        if out.exists():
            raise FileExistsError(f"{out}: 既にあるため上書きしません")
        poses = _load_json(args.poses)
        options = dict(line=args.line, radius=args.radius, max_mm=args.max_mm,
                       weights=None if args.weights is None else _load_array(args.weights))
        transform = deform
        if isinstance(poses, dict):
            transform = deform_timeline
            options["shot"] = args.shot
        elif args.shot is not None:
            raise ValueError("--shot は制作机のresult.json用です")
        moved, report = transform(_load_array(args.vertices), _load_json(args.metadata), poses, **options)
        text = json.dumps(report, ensure_ascii=False, allow_nan=False)
        buffer = io.BytesIO()
        np.savez_compressed(buffer, vertices=moved, report=np.array(text))
        with open(out, "xb") as stream:  # 確認後に作られたファイルも上書きしない
            stream.write(buffer.getvalue())
    except (OSError, EOFError, ValueError, TypeError, KeyError, ImportError) as exc:
        parser.error(str(exc))
    print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
