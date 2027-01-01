"""GNM Head 形式NPZの静止姿勢を、CPUの線形和だけで生成する。

頂点 = template + Σ identity[i]・identity基底[i] + Σ expression[e]・expression基底[e]

関節・スキニングは扱わない。座標軸・頂点順・面順は入力のまま保ち、
単位換算もしない(入力をmとみなす)。必要なのはnumpyと標準ライブラリだけ。

使い方:
    python -m halo.motion_studio.head_basis model.npz params.json head.obj

params.json は {"identity": [...], "expression": [...]}。各配列の長さは
モデルの基底数と一致させる。省略した項目は全て0として扱う。
"""

import argparse
import json
import math
import numbers
import os
import stat
import sys
import tokenize
import zipfile
import zlib
from decimal import Decimal

import numpy as np

# 想定規模(17821頂点・identity 253・expression 約200)に余裕を持たせた上限。
MAX_VERTICES = 65_536
MAX_MODES = 1_024
MAX_TRIANGLES = 262_144
MAX_MEMBER_BYTES = 512 * 1024 * 1024  # 1配列の展開後サイズ
MAX_MODEL_BYTES = 2 * 1024 * 1024 * 1024  # NPZファイル自体のサイズ
MAX_PARAMS_BYTES = 1024 * 1024

# 配列名: (dtype.kindの許可, 形状。Noneは可変)
_FIELDS = {
    "template_vertex_positions": ("f", (None, 3)),
    "vertex_identity_basis": ("f", (None, None, 3)),
    "expression_basis": ("f", (None, None, 3)),
    "triangles": ("iu", (None, 3)),
}


def _read_member(archive, name):
    """NPYヘッダーを検証してから本体を読む。pickleは一切解釈しない。"""
    infos = [i for i in archive.infolist() if i.filename == name + ".npy"]
    if len(infos) != 1:
        raise ValueError(f"{name}: 配列がないか、重複しています")
    if infos[0].file_size > MAX_MEMBER_BYTES:
        raise ValueError(f"{name}: 配列が大きすぎます")
    if infos[0].compress_type not in (zipfile.ZIP_STORED, zipfile.ZIP_DEFLATED):
        raise ValueError(f"{name}: 未対応の圧縮形式です")
    kinds, pattern = _FIELDS[name]
    with archive.open(infos[0]) as stream:
        version = np.lib.format.read_magic(stream)
        if version == (1, 0):
            header = np.lib.format.read_array_header_1_0(stream)
        elif version == (2, 0):
            header = np.lib.format.read_array_header_2_0(stream)
        else:
            raise ValueError(f"{name}: 未対応のNPY版です")
        shape, fortran, dtype = header
        if dtype.kind not in kinds or dtype.itemsize > 8:
            raise ValueError(f"{name}: 型 {dtype} は使えません")
        if len(shape) != len(pattern) or any(
            type(n) is not int or n < 0 or (want is not None and n != want)
            for n, want in zip(shape, pattern)
        ):
            raise ValueError(f"{name}: 形状 {shape} が不正です")
        size = math.prod(shape) * dtype.itemsize
        if size > MAX_MEMBER_BYTES:
            raise ValueError(f"{name}: 配列が大きすぎます")
        # 1バイト多く要求し、余剰データの検出とCRC検査を兼ねる。
        data = stream.read(size + 1)
    if len(data) != size:
        raise ValueError(f"{name}: データ長が形状と一致しません")
    array = np.frombuffer(data, dtype=dtype)
    return array.reshape(shape, order="F" if fortran else "C")


def _load_model(model_path):
    """必要な4配列だけを読み、相互の整合を検証する。"""
    info = os.stat(model_path)
    if not stat.S_ISREG(info.st_mode):
        raise ValueError("モデルは通常ファイルで指定してください")
    if info.st_size > MAX_MODEL_BYTES:
        raise ValueError("モデルファイルが大きすぎます")
    try:
        with zipfile.ZipFile(model_path) as archive:
            arrays = {name: _read_member(archive, name) for name in _FIELDS}
    except (
        zipfile.BadZipFile, zlib.error, EOFError, RuntimeError,
        SyntaxError, tokenize.TokenError,
    ) as exc:
        # RuntimeErrorは暗号化など。最後の2つは壊れたNPYヘッダーで起こる。
        raise ValueError(f"NPZを読めません: {exc}") from exc

    template, identity, expression, triangles = arrays.values()
    count = len(template)
    if not 1 <= count <= MAX_VERTICES:
        raise ValueError(f"頂点数 {count} が範囲外です")
    if not 1 <= len(triangles) <= MAX_TRIANGLES:
        raise ValueError(f"面数 {len(triangles)} が範囲外です")
    for name in ("vertex_identity_basis", "expression_basis"):
        modes, vertices, _ = arrays[name].shape
        if modes > MAX_MODES:
            raise ValueError(f"{name}: 基底数 {modes} が多すぎます")
        if vertices != count:
            raise ValueError(f"{name}: 頂点数がtemplateと一致しません")
    for name, array in arrays.items():
        if array.dtype.kind == "f" and not np.isfinite(array).all():
            raise ValueError(f"{name}: 非有限値があります")
    # 整数型の変換で桁あふれする前に、元の型のまま範囲を調べる。
    if int(triangles.min()) < 0 or int(triangles.max()) >= count:
        raise ValueError("triangles: 頂点番号が範囲外です(0始まり)")
    return template, identity, expression, triangles


def _coefficients(controls, name, count):
    """係数を長さcountのfloat64配列にする。省略時は0。"""
    if name not in controls:
        return np.zeros(count)
    values = controls[name]
    if isinstance(values, np.ndarray):
        if values.ndim != 1:
            raise ValueError(f"{name}: 1次元配列で指定してください")
    elif not isinstance(values, (list, tuple)):
        raise ValueError(f"{name}: 数値の配列で指定してください")
    if len(values) != count:
        raise ValueError(f"{name}: 要素数は{count}が必要です({len(values)}個)")
    result = np.empty(count)
    for index, value in enumerate(values):
        # boolはRealに含まれるので明示的に除く(numpy.bool_はRealではない)。
        if isinstance(value, bool) or not isinstance(value, numbers.Real):
            raise ValueError(f"{name}[{index}]: 数値ではありません")
        try:
            number = float(value)
        except OverflowError:
            number = math.inf
        if not math.isfinite(number):
            raise ValueError(f"{name}[{index}]: 有限値ではありません")
        result[index] = number
    return result


def generate(model_path, controls):
    """変形後の (vertices: float64 (V,3), triangles: int64 (T,3)) を返す。

    trianglesは0始まり。不正なモデル・係数はValueErrorにする。
    """
    if not isinstance(controls, dict):
        raise ValueError("controlsは辞書(JSONオブジェクト)で指定してください")
    if set(controls) - {"identity", "expression"}:
        raise ValueError("controlsに使える項目はidentityとexpressionだけです")
    template, identity, expression, triangles = _load_model(model_path)
    # 重い計算の前に、両方の係数を検証しておく。
    pairs = (
        (_coefficients(controls, "identity", len(identity)), identity),
        (_coefficients(controls, "expression", len(expression)), expression),
    )
    vertices = template.astype(np.float64)
    with np.errstate(over="ignore", invalid="ignore"):
        for weights, basis in pairs:
            # 1基底ずつ足し、基底全体をfloat64へ複製するのを避ける。
            for index in np.flatnonzero(weights):
                vertices += weights[index] * basis[index].astype(np.float64)
    if not np.isfinite(vertices).all():
        raise ValueError("変形結果が有限値に収まりません")
    return vertices, triangles.astype(np.int64)


def export(model_path, controls, out_obj):
    """生成結果を新規OBJへ書く。既存パスは上書きせずFileExistsError。

    v行はfloat64へ正確に戻せる桁数の固定小数、f行は1始まり。
    親フォルダーは作らない。戻り値は generate と同じ。
    """
    if os.path.lexists(out_obj):
        raise FileExistsError(f"出力先が既に存在します: {out_obj}")
    vertices, triangles = generate(model_path, controls)
    lines = [
        "v " + " ".join(format(Decimal(repr(x)), "f") for x in row)
        for row in vertices.tolist()
    ]
    lines += ["f %d %d %d" % tuple(row) for row in (triangles + 1).tolist()]
    # 計算中に作られたファイルも、排他的作成("x")で上書きを防ぐ。
    with open(out_obj, "x", encoding="ascii", newline="\n") as stream:
        stream.write("\n".join(lines) + "\n")
    return vertices, triangles


def _unique_object(pairs):
    result = dict(pairs)
    if len(result) != len(pairs):
        raise ValueError("JSONの項目名が重複しています")
    return result


def _load_params(path):
    with open(path, "rb") as stream:
        data = stream.read(MAX_PARAMS_BYTES + 1)
    if len(data) > MAX_PARAMS_BYTES:
        raise ValueError("params.jsonが大きすぎます")
    try:
        return json.loads(
            data.decode("utf-8-sig"), object_pairs_hook=_unique_object
        )
    except RecursionError as exc:
        raise ValueError("JSONの入れ子が深すぎます") from exc


def main(argv=None):
    """CLI入口。成功は0、入力・入出力の誤りは2を返す。"""
    parser = argparse.ArgumentParser(
        prog="python -m halo.motion_studio.head_basis",
        description="GNM Head NPZから静止姿勢の頭部OBJを生成する",
    )
    parser.add_argument("model", help="入力モデル(.npz)")
    parser.add_argument("params", help="係数(.json)")
    parser.add_argument("output", help="新規出力(.obj)。上書き不可")
    args = parser.parse_args(argv)
    try:
        vertices, triangles = export(
            args.model, _load_params(args.params), args.output
        )
    except (OSError, ValueError) as exc:
        print(f"エラー: {exc}", file=sys.stderr)
        return 2
    print(f"頂点 {len(vertices)}、面 {len(triangles)} を出力しました")
    return 0


if __name__ == "__main__":
    sys.exit(main())
