"""多数の表情基底を使う頭部の時系列を、少数のモーフへ近似圧縮してGLB 2.0へ書き出す。

入力はhead_clipと同じNPZとkeys。使用基底や表情の種類が32を超えても、
変位の時系列を特異値分解で少数の変形基底と重みに分け、LINEAR補間で再生する。
無変形の形状(template + identity)は変えず、変位だけを近似する。

書き出したGLBを読み戻し、全キー・全頂点で元の合成形状との距離を測る。
最大距離が許容値を超える場合は保存しない。元も近似もキー間は頂点位置の
線形補間なので、元の時刻と保存した時刻の両方を区切りとして比較する。

使い方:
    python -m halo.motion_studio.head_reduce model.npz keys.json out.glb \
        --max-targets 16 --tolerance-mm 0.1

座標の単位はm、許容値の単位はmm。
"""

import argparse
import math
import numbers
import os
import sys
import tempfile

import numpy as np

from halo.core.glb import Glb, Writer
from halo.motion_studio.head_basis import _coefficients, _load_model
from halo.motion_studio.head_clip import (
    _ARRAY_BUFFER, _ELEMENT_ARRAY_BUFFER, _FLOAT32_MAX, MAX_OUTPUT_BYTES,
    MAX_TARGETS, _float32, _load_keys, _publish, _read_keys,
)

BLOCK_VERTICES = 2_048  # 全時刻の変位を一度に展開する頂点数


def _check_options(max_targets, tolerance_mm):
    if isinstance(max_targets, bool) or not isinstance(
        max_targets, numbers.Integral
    ):
        raise ValueError("max_targetsは整数で指定してください")
    if not 1 <= max_targets <= MAX_TARGETS:
        raise ValueError(f"max_targetsは1～{MAX_TARGETS}が必要です")
    if isinstance(tolerance_mm, bool) or not isinstance(
        tolerance_mm, numbers.Real
    ):
        raise ValueError("tolerance_mmは数値で指定してください")
    try:
        tolerance = float(tolerance_mm)
    except OverflowError:
        tolerance = math.inf
    if not (math.isfinite(tolerance) and tolerance > 0):
        raise ValueError("tolerance_mmは正の有限値が必要です")
    return int(max_targets), tolerance


def _blocks(basis, used, coefficients):
    """頂点範囲ごとに (範囲, 変位float64 (行数, 頂点数*3)) を返す。"""
    active = coefficients[:, used]
    for start in range(0, basis.shape[1], BLOCK_VERTICES):
        part = slice(start, min(start + BLOCK_VERTICES, basis.shape[1]))
        block = basis[used, part].astype(np.float64)
        with np.errstate(over="ignore", invalid="ignore"):
            moved = active @ block.reshape(len(used), block.shape[1] * 3)
        # float32の範囲内に限れば、以降の二乗和もfloat64であふれない。
        if not (np.abs(moved) <= _FLOAT32_MAX).all():
            raise ValueError("表情の変位がfloat32の範囲を超えています")
        yield part, moved


def _reduce(basis, used, expressions, limit):
    """寄与の大きい順の (変形基底float32 (R,V,3), 重みfloat32 (K,R)) を返す。"""
    count = basis.shape[1]
    if not len(used):
        return (
            np.empty((0, count, 3), np.float32),
            np.empty((len(expressions), 0), np.float32),
        )
    # 同じ表情を長く保つ区間へ近似が偏らないよう、異なる表情だけで分解する。
    # 0.0の加算は、-0.0と0.0を別の表情と数えないため。
    poses, inverse = np.unique(
        expressions + 0.0, axis=0, return_inverse=True
    )
    # 変位行列そのものを持たず、小さい(表情数)²の内積行列から左特異ベクトルを得る。
    gram = np.zeros((len(poses), len(poses)))
    for _, moved in _blocks(basis, used, poses):
        gram += moved @ moved.T
    _, vectors = np.linalg.eigh(gram)
    rank = min(limit, len(poses), len(used))
    vectors = vectors[:, ::-1][:, :rank]
    # 重みは絶対値の最大が+1になるよう、大きさと符号を変形基底側へ移す。
    peaks = vectors[np.abs(vectors).argmax(axis=0), np.arange(rank)]
    targets = np.empty((rank, count, 3), np.float32)
    for part, moved in _blocks(basis, used, poses):
        block = (vectors * peaks).T @ moved
        targets[:, part] = _float32(block, "変形基底").reshape(rank, -1, 3)
    weights = _float32(vectors / peaks, "重み")
    return targets, weights[inverse.reshape(-1)]


def _errors(rest, basis, used, expressions, base, targets, weights):
    """先頭r本(r=0～全数)だけを使った場合の、全キー・全頂点の最大距離(m)。

    rest・basisは元の値、base・targets・weightsは書き出すfloat32の値。
    """
    worst = np.zeros(len(targets) + 1)
    for part, moved in _blocks(basis, used, expressions):
        shift = rest[part] - base[part].astype(np.float64)
        residual = moved.reshape(len(expressions), -1, 3) + shift
        for r in range(len(worst)):
            if r:
                residual -= np.multiply.outer(
                    weights[:, r - 1].astype(np.float64),
                    targets[r - 1, part].astype(np.float64),
                )
            squared = np.einsum("kvc,kvc->kv", residual, residual)
            worst[r] = max(worst[r], float(squared.max()))
    return np.sqrt(worst)


def _timeline_errors(source, original, times, base, targets, weights):
    """入力とGLBの折れ点を合わせ、同じ秒数での最大誤差を求める。"""
    if np.array_equal(original, times):
        return _errors(*source, base, targets, weights)
    grid = np.union1d(original, times.astype(float))

    def interpolate(t, values):
        # 末尾時刻が丸めでずれた区間は最後の姿勢を保つ。
        t = t.astype(float)
        at = np.minimum(grid, t[-1])
        hi = np.searchsorted(t, at, side="right").clip(1, len(t)-1)
        fraction = ((at-t[hi-1])/(t[hi]-t[hi-1]))[:,None]
        return (1-fraction)*values[hi-1] + fraction*values[hi]

    rest, basis, used, expressions = source
    return _errors(rest, basis, used, interpolate(original, expressions),
                   base, targets, interpolate(times, weights))


def _writer(base, triangles, times, targets, weights):
    index_type = np.uint16 if len(base) <= 65_535 else np.uint32
    writer = Writer()
    primitive = {
        "attributes": {
            "POSITION": writer.acc(base, "VEC3", _ARRAY_BUFFER, mm=True)
        },
        "indices": writer.acc(
            triangles.astype(index_type).reshape(-1),
            "SCALAR", _ELEMENT_ARRAY_BUFFER, mm=True,
        ),
        "mode": 4,
    }
    mesh = {"name": "head", "primitives": [primitive]}
    if len(targets):
        primitive["targets"] = [
            {"POSITION": writer.acc(t, "VEC3", _ARRAY_BUFFER, mm=True)}
            for t in targets
        ]
        mesh["weights"] = weights[0].tolist()
        mesh["extras"] = {
            "targetNames": [f"reduced_{i}" for i in range(len(targets))]
        }
        path, kind, values = "weights", "SCALAR", weights.reshape(-1)
    else:
        # head_clipと同じく、動かない移動チャンネルで再生時間だけを残す。
        path, kind = "translation", "VEC3"
        values = np.zeros((len(times), 3), dtype=np.float32)
    writer.j["meshes"].append(mesh)
    writer.j["nodes"].append({"name": "head", "mesh": 0})
    writer.j["scenes"][0]["nodes"].append(0)
    writer.j["animations"] = [{
        "name": "head_reduce",
        "samplers": [{
            "input": writer.acc(times, "SCALAR", mm=True),
            "output": writer.acc(values, kind, mm=True),
            "interpolation": "LINEAR",
        }],
        "channels": [{"sampler": 0, "target": {"node": 0, "path": path}}],
    }]
    return writer


def _read_back(path, key_count):
    """保存したGLBから (静止形状, 面, 時刻, 変形基底, 重み) を読み戻す。"""
    glb = Glb(path)
    primitive = glb.j["meshes"][0]["primitives"][0]
    base = glb.acc(primitive["attributes"]["POSITION"])
    targets = np.empty((len(primitive.get("targets", ())), *base.shape), np.float32)
    for i in range(len(targets)):
        targets[i] = glb.acc(primitive["targets"][i]["POSITION"])
    sampler = glb.j["animations"][0]["samplers"][0]
    if len(targets):
        weights = glb.acc(sampler["output"]).reshape(key_count, len(targets))
    else:
        weights = np.empty((key_count, 0), np.float32)
    triangles = glb.acc(primitive["indices"]).reshape(-1, 3)
    return base, triangles, glb.acc(sampler["input"])[:, 0], targets, weights


def export(model, keys, output, *, max_targets=16, tolerance_mm=0.1):
    """keysを近似圧縮したアニメ付きGLBを新規のoutputへ書き、概要の辞書を返す。

    max_targets(1～32)以下で許容値を満たす最少の本数を使う。満たせなければ
    ValueErrorで、何も残さない。既存の出力先はFileExistsError。親フォルダーは
    作らない。概要のmax_error_mmは、保存したfloat32値から測った最大距離。
    """
    limit, tolerance = _check_options(max_targets, tolerance_mm)
    if os.path.lexists(output):
        raise FileExistsError(f"出力先が既に存在します: {output}")
    template, identity_basis, basis, triangles = _load_model(model)
    times, identity, _ = _read_keys(keys, len(identity_basis), len(basis))
    # 誤差の基準には、float32へ丸める前の係数を使う。
    expressions = np.array([
        _coefficients(key["params"], "expression", len(basis)) for key in keys
    ])
    used = np.flatnonzero((expressions != 0).any(axis=0))

    rest = template.astype(np.float64)
    with np.errstate(over="ignore", invalid="ignore"):
        for index in np.flatnonzero(identity):
            rest += identity[index] * identity_basis[index].astype(np.float64)
    base = _float32(rest, "静止形状")
    targets, weights = _reduce(basis, used, expressions, limit)

    source = (rest, basis, used, expressions)
    original = np.array([float(key["time"]) for key in keys])
    errors = _timeline_errors(source, original, times, base, targets, weights) * 1000
    passed = np.flatnonzero(errors <= tolerance)
    if not len(passed):
        best = int(errors.argmin())
        raise ValueError(
            f"許容誤差 {tolerance:g} mm を満たせません"
            f"(上限 {limit} 本、最良でも {best} 本で {errors[best]:.6g} mm)"
        )
    chosen = int(passed[0])
    targets, weights = targets[:chosen], weights[:, :chosen]
    # 再生側の加算途中も含めてfloat32に収まることを、絶対値の和で保証する。
    peaks = np.abs(targets).max(axis=(1, 2)).astype(np.float64)
    reach = float(np.abs(base).max()) + float(
        (np.abs(weights).astype(np.float64) @ peaks).max()
    )
    if not reach <= _FLOAT32_MAX:
        raise ValueError("変形結果がfloat32の範囲を超えるおそれがあります")

    parent = os.path.dirname(os.path.abspath(output))
    # 同じフォルダー内の一時領域で完成・検証する。失敗時は一時領域ごと消える。
    with tempfile.TemporaryDirectory(prefix=".head_reduce_", dir=parent) as work:
        temporary = os.path.join(work, "clip.glb")
        _writer(base, triangles, times, targets, weights).save(temporary)
        size = os.path.getsize(temporary)
        if size > MAX_OUTPUT_BYTES:
            raise ValueError("出力が大きすぎます")
        saved = _read_back(temporary, len(times))
        if not (
            np.array_equal(saved[1], triangles)
            and np.array_equal(saved[2], times)
        ):
            raise ValueError("書き出した面または時刻が入力と一致しません")
        error = float(_timeline_errors(source, original, saved[2], saved[0],
                                       saved[3], saved[4])[-1] * 1000)
        if not error <= tolerance:
            raise ValueError(
                f"書き出した値の最大誤差 {error:.6g} mm が"
                f"許容誤差 {tolerance:g} mm を超えています"
            )
        _publish(temporary, output)
    return {
        "vertices": len(base),
        "triangles": len(triangles),
        "keys": len(times),
        "source_expressions": len(used),
        "targets": chosen,
        "max_targets": limit,
        "max_error_mm": error,
        "tolerance_mm": tolerance,
        "bytes": size,
    }


def main(argv=None):
    """CLI入口。成功は0、入力・入出力の誤りは2を返す。"""
    parser = argparse.ArgumentParser(
        prog="python -m halo.motion_studio.head_reduce",
        description="頭部係数の時系列を少数のモーフへ近似圧縮してGLBを生成する",
    )
    parser.add_argument("model", help="入力モデル(.npz)")
    parser.add_argument("keys", help="係数の時系列(.json)")
    parser.add_argument("output", help="新規出力(.glb)。上書き不可")
    parser.add_argument(
        "--max-targets", type=int, default=16,
        help=f"モーフの上限本数(1～{MAX_TARGETS}、既定16)",
    )
    parser.add_argument(
        "--tolerance-mm", type=float, default=0.1,
        help="全キー・全頂点の最大距離の許容値(mm、既定0.1)",
    )
    args = parser.parse_args(argv)
    try:
        summary = export(
            args.model, _load_keys(args.keys), args.output,
            max_targets=args.max_targets, tolerance_mm=args.tolerance_mm,
        )
    except (OSError, ValueError) as exc:
        print(f"エラー: {exc}", file=sys.stderr)
        return 2
    print(
        f"頂点 {summary['vertices']}、キー {summary['keys']}、"
        f"基底 {summary['source_expressions']} 本を {summary['targets']} 本へ圧縮、"
        f"最大誤差 {summary['max_error_mm']:.6g} mm "
        f"(許容 {summary['tolerance_mm']:g} mm)で出力しました"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
