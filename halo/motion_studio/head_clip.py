"""頭部係数の時系列を、表情モーフのアニメ付きGLB 2.0へ書き出す。

モデルの座標(m)・軸・頂点順・面順は変えない。identityは静止形状へ焼き込み、
使用した表情基底だけをPOSITIONのmorph targetにして、weightsをLINEAR補間する。
頂点は係数に対して線形なので、キー間の形状も係数の線形補間と一致する。

使い方:
    python -m halo.motion_studio.head_clip model.npz keys.json out.glb

keys.json は [{"time": 0, "params": {"identity": [...], "expression": [...]}}, ...]。
timeは秒で、0から厳密増加の2～480点。identityは全点で同じ値にする。
"""

import argparse
import json
import os
import shutil
import sys
import tempfile

import numpy as np

from halo.core.glb import Writer
from halo.motion_studio.head_basis import (
    _coefficients, _load_model, _unique_object,
)

MIN_KEYS = 2
MAX_KEYS = 480
MAX_TARGETS = 32
MAX_KEYS_BYTES = 32 * 1024 * 1024  # keys.jsonのサイズ
MAX_OUTPUT_BYTES = 32 * 1024 * 1024  # GLBのサイズ
_JSON_RESERVE = 64 * 1024  # 事前見積もりでJSON部とヘッダーに見込む量
_FLOAT32_MAX = float(np.finfo(np.float32).max)
_ARRAY_BUFFER = 34962
_ELEMENT_ARRAY_BUFFER = 34963


def _float32(values, label):
    """float32へ丸める。範囲を超える値は無限大にせず拒否する。"""
    with np.errstate(over="ignore", invalid="ignore", under="ignore"):
        result = np.asarray(values).astype(np.float32)
    if not np.isfinite(result).all():
        raise ValueError(f"{label}: float32の範囲を超えています")
    return result


def _read_keys(keys, identity_count, expression_count):
    """全キーを検証し、(時刻float32, identity, 表情係数float32)を返す。"""
    if not isinstance(keys, (list, tuple)):
        raise ValueError("keysは配列で指定してください")
    if not MIN_KEYS <= len(keys) <= MAX_KEYS:
        raise ValueError(
            f"キー数は{MIN_KEYS}～{MAX_KEYS}が必要です({len(keys)}個)"
        )
    raw_times, identity = [], None
    expressions = np.empty((len(keys), expression_count))
    for index, key in enumerate(keys):
        label = f"keys[{index}]"
        if not isinstance(key, dict) or set(key) != {"time", "params"}:
            raise ValueError(f"{label}: 項目はtimeとparamsの2つが必要です")
        params = key["params"]
        # 時系列での書き忘れを0と解釈しないよう、省略は認めない。
        if not isinstance(params, dict) or set(params) != {
            "identity", "expression"
        }:
            raise ValueError(
                f"{label}.params: 項目はidentityとexpressionの2つが必要です"
            )
        try:
            current = _coefficients(params, "identity", identity_count)
            expressions[index] = _coefficients(
                params, "expression", expression_count
            )
        except ValueError as exc:
            raise ValueError(f"{label}.params.{exc}") from exc
        if identity is None:
            identity = current
        elif not np.array_equal(identity, current):
            raise ValueError(f"{label}: identityが先頭のキーと異なります")
        raw_times.append(key["time"])

    times = _coefficients({"time": raw_times}, "time", len(raw_times))
    if times[0] != 0:
        raise ValueError("先頭のtimeは0が必要です")
    if not (times[1:] > times[:-1]).all():
        raise ValueError("timeは厳密に増加する必要があります")
    times32 = _float32(times, "time")
    if not (times32[1:] > times32[:-1]).all():
        raise ValueError("timeの間隔が小さすぎ、float32で同じ時刻になります")
    times32[0] = 0.0  # 入力の-0.0を0.0へそろえる
    return times32, identity, _float32(expressions, "expression")


def _build(model_path, keys, bake):
    """入力を全て検証し、保存直前のWriterと概要を返す。"""
    template, identity_basis, expression_basis, triangles = _load_model(
        model_path
    )
    times, identity, expressions = _read_keys(
        keys, len(identity_basis), len(expression_basis)
    )
    # 実際に書くfloat32の値で、一度でも0以外になる基底だけを使う。
    used = np.flatnonzero((expressions != 0).any(axis=0))
    if type(bake) is not bool:
        raise ValueError("bakeは真偽値で指定してください")
    if bake:
        # 目印から推定するとごく小さい係数も含めて全基底が動く。
        # 係数を間引かず、同じ表情を1つの変位に合成して再利用する。
        poses = {}
        for i, row in enumerate(expressions):
            if np.any(row):
                poses.setdefault(tuple(row), i)
    n_targets = len(poses) if bake else len(used)
    if n_targets > MAX_TARGETS:
        raise ValueError(
            f"出力する表情は{MAX_TARGETS}本までです({n_targets}本)"
        )
    count = len(template)
    # 最大値がプリミティブリスタートの予約値に当たらない型を選ぶ。
    index_type = np.uint16 if count <= 65_535 else np.uint32
    estimate = (
        _JSON_RESERVE
        + count * 12 * (1 + n_targets)
        + triangles.size * np.dtype(index_type).itemsize
        + len(times) * 4 * (1 + max(n_targets, 3))
    )
    if estimate > MAX_OUTPUT_BYTES:
        raise ValueError(f"出力が大きすぎます(見積もり {estimate} バイト)")

    base = template.astype(np.float64)
    with np.errstate(over="ignore", invalid="ignore"):
        for index in np.flatnonzero(identity):
            base += identity[index] * identity_basis[index].astype(np.float64)
    base = _float32(base, "静止形状")
    if bake:
        targets, names = [], []
        weights = np.zeros((len(times), n_targets), np.float32)
        for j, index in enumerate(poses.values()):
            row = expressions[index]
            weights[np.all(expressions == row, axis=1), j] = 1
            delta = np.zeros_like(base, dtype=np.float64)
            with np.errstate(over="ignore", invalid="ignore"):
                for i in np.flatnonzero(row):
                    delta += float(row[i]) * expression_basis[i].astype(np.float64)
            targets.append(_float32(delta, f"key_{index}"))
            names.append(f"key_{index}")
    else:
        targets = [_float32(expression_basis[i], f"expression_basis[{i}]") for i in used]
        names = [f"expression_{i}" for i in used]
        weights = expressions[:, used]
    # 再生側の加算途中も含めてfloat32に収まることを、絶対値の和で保証する。
    peaks = np.array([np.abs(t).max() for t in targets], dtype=np.float64)
    reach = float(np.abs(base).max()) + float(
        (np.abs(weights).astype(np.float64) @ peaks).max()
    )
    if not reach <= _FLOAT32_MAX:
        raise ValueError("変形結果がfloat32の範囲を超えるおそれがあります")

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
    if targets:
        primitive["targets"] = [
            {"POSITION": writer.acc(t, "VEC3", _ARRAY_BUFFER, mm=True)}
            for t in targets
        ]
        mesh["weights"] = weights[0].tolist()
        mesh["extras"] = {"targetNames": names}
        path, kind, values = "weights", "SCALAR", weights.reshape(-1)
    else:
        # targetsもweightsも空配列は不正。無表情の区間も長さを保てるよう、
        # 動かない移動チャンネルで代用する(未使用の基底は足さない)。
        path, kind = "translation", "VEC3"
        values = np.zeros((len(times), 3), dtype=np.float32)
    writer.j["meshes"].append(mesh)
    writer.j["nodes"].append({"name": "head", "mesh": 0})
    writer.j["scenes"][0]["nodes"].append(0)
    writer.j["animations"] = [{
        "name": "head_clip",
        "samplers": [{
            "input": writer.acc(times, "SCALAR", mm=True),
            "output": writer.acc(values, kind, mm=True),
            "interpolation": "LINEAR",
        }],
        "channels": [{"sampler": 0, "target": {"node": 0, "path": path}}],
    }]
    return writer, {
        "vertices": count,
        "triangles": len(triangles),
        "keys": len(times),
        "expressions": used.tolist(),
    }


def _publish(source, output):
    """完成済みのsourceを、既存を上書きせずoutputとして公開する。"""
    try:
        os.link(source, output)  # 排他的かつ、書きかけが見えない
        return
    except FileExistsError:
        raise
    except OSError:
        pass  # ハードリンク非対応のファイルシステム。下の複製を使う
    with open(source, "rb") as reader:
        writer = open(output, "xb")
        try:
            with writer:
                shutil.copyfileobj(reader, writer)
        except BaseException:
            os.unlink(output)
            raise


def export(model, keys, output, *, bake=False):
    """keysをアニメ付きGLBとして新規のoutputへ書き、概要の辞書を返す。

    不正な入力はValueError、既存の出力先はFileExistsError。親フォルダーは
    作らない。概要のexpressionsは、morph targetの順に並べた元の基底番号。
    """
    if os.path.lexists(output):
        raise FileExistsError(f"出力先が既に存在します: {output}")
    writer, summary = _build(model, keys, bake)
    parent = os.path.dirname(os.path.abspath(output))
    # 同じフォルダー内の一時領域で完成させる。失敗時は一時領域ごと消える。
    with tempfile.TemporaryDirectory(prefix=".head_clip_", dir=parent) as work:
        temporary = os.path.join(work, "clip.glb")
        writer.save(temporary)
        if os.path.getsize(temporary) > MAX_OUTPUT_BYTES:
            raise ValueError("出力が大きすぎます")
        _publish(temporary, output)
    return summary


def _load_keys(path):
    # head_basisの係数用上限(1MiB)では480点分が入らないため、別に読む。
    with open(path, "rb") as stream:
        data = stream.read(MAX_KEYS_BYTES + 1)
    if len(data) > MAX_KEYS_BYTES:
        raise ValueError("keys.jsonが大きすぎます")
    try:
        return json.loads(
            data.decode("utf-8-sig"), object_pairs_hook=_unique_object
        )
    except RecursionError as exc:
        raise ValueError("JSONの入れ子が深すぎます") from exc


def main(argv=None):
    """CLI入口。成功は0、入力・入出力の誤りは2を返す。"""
    parser = argparse.ArgumentParser(
        prog="python -m halo.motion_studio.head_clip",
        description="頭部係数の時系列からアニメ付きGLBを生成する",
    )
    parser.add_argument("model", help="入力モデル(.npz)")
    parser.add_argument("keys", help="係数の時系列(.json)")
    parser.add_argument("output", help="新規出力(.glb)。上書き不可")
    parser.add_argument("--bake", action="store_true", help="表情ごとに合成して格納する")
    args = parser.parse_args(argv)
    try:
        summary = export(args.model, _load_keys(args.keys), args.output, bake=args.bake)
    except (OSError, ValueError) as exc:
        print(f"エラー: {exc}", file=sys.stderr)
        return 2
    print(
        f"頂点 {summary['vertices']}、キー {summary['keys']}、"
        f"使用基底 {len(summary['expressions'])} 本を出力しました"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
