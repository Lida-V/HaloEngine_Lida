"""頭部OBJの頂点座標を Halo の頭部マークへ位置合わせする。

Google GNM Head などから利用者が書き出した OBJ を読み、共通する名前の点だけで
一様スケール・回転・平行移動を最小二乗推定する。鏡映は使わない。

使い方:
    python -m halo.motion_studio.reference_fit head.obj indices.json marks.json out.json
        [--npz vertices.npz]

入力:
    indices.json  {"オブジェクト名": 頂点番号}  0始まり(OBJの面番号は1始まりなので注意)
    marks.json    {"オブジェクト名": [x, y, z]}  単位 m、+Z が上
出力:
    out.json      transform は列ベクトル用の4x4行列(target = transform @ [x,y,z,1])。
                  aligned_marks は indices にある全名称、error_mm は共通点のみ。
    --npz         全頂点 vertices (N,3) と transform。手元での検証用。

既存ファイルは上書きしない。失敗時は終了コード2を返し、作りかけの出力を消す。
"""

import argparse
from array import array
import json
import math
import os
import sys

import numpy as np

MAX_OBJ_BYTES = 512 * 1024 * 1024
MAX_JSON_BYTES = 4 * 1024 * 1024
MAX_VERTICES = 5_000_000
MAX_NAMES = 10_000
MAX_ABS_COORD = 1.0e6
MIN_SPAN = 1.0e-9
# 第2主軸の広がりが第1主軸のこの割合以下なら、ほぼ一直線とみなす。
MIN_PLANARITY = 1.0e-3


class FitError(ValueError):
    """入力または位置合わせ条件の不備。"""


def _check_file(path, limit, label):
    if not os.path.isfile(path):
        raise FitError(f"{label}: 通常ファイルが見つかりません")
    if os.path.getsize(path) > limit:
        raise FitError(f"{label}: ファイルが大きすぎます(上限 {limit} バイト)")


def _number(value, label):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise FitError(f"{label}: 数値ではありません")
    # 比較を先に行い、巨大整数の float 変換による例外を避ける。
    if not abs(value) <= MAX_ABS_COORD:
        raise FitError(f"{label}: 非有限、または絶対値が {MAX_ABS_COORD:g} を超えています")
    return float(value)


def load_obj(path):
    """OBJ の v 行だけを出現順に読み、(N,3) の float64 配列を返す。"""
    _check_file(path, MAX_OBJ_BYTES, "OBJ")
    values = array("d")
    with open(path, "rb") as stream:
        for line_no, line in enumerate(stream, 1):
            fields = line.split(b"#", 1)[0].split()
            if not fields or fields[0] != b"v":
                continue
            label = f"OBJ {line_no}行目"
            # xyz、xyz+w、xyz+頂点色(RGB) を受け付ける。
            if len(fields) not in (4, 5, 7):
                raise FitError(f"{label}: v 行の要素数が不正です")
            try:
                if any(b"_" in field for field in fields[1:]):
                    raise ValueError
                numbers = [float(field) for field in fields[1:]]
            except ValueError:
                raise FitError(f"{label}: 頂点を数値として読めません") from None
            if not all(map(math.isfinite, numbers)):
                raise FitError(f"{label}: 非有限の値があります")
            if len(numbers) == 4 and numbers[3] != 1.0:
                raise FitError(f"{label}: w が1以外の頂点には対応していません")
            if len(values) // 3 >= MAX_VERTICES:
                raise FitError(f"OBJ: 頂点数が上限 {MAX_VERTICES} を超えています")
            values.extend(_number(value, label) for value in numbers[:3])
    if not values:
        raise FitError("OBJ: 頂点がありません")
    return np.array(values, dtype=np.float64).reshape(-1, 3)


def _load_object(path, label):
    _check_file(path, MAX_JSON_BYTES, label)

    def unique(pairs):
        result = dict(pairs)
        if len(result) != len(pairs):
            raise FitError(f"{label}: 名前が重複しています")
        return result

    try:
        with open(path, encoding="utf-8-sig") as stream:
            data = json.load(stream, object_pairs_hook=unique)
    except FitError:
        raise
    except (ValueError, RecursionError):
        raise FitError(f"{label}: UTF-8 の JSON として読めません") from None
    if not isinstance(data, dict) or not data:
        raise FitError(f"{label}: 空でない JSON オブジェクトが必要です")
    if len(data) > MAX_NAMES:
        raise FitError(f"{label}: 項目数が上限 {MAX_NAMES} を超えています")
    if any(not name.strip() for name in data):
        raise FitError(f"{label}: 空の名前があります")
    return data


def load_indices(path, vertex_count):
    """名前→0始まり頂点番号を読み、整数型と範囲を確かめる。"""
    data = _load_object(path, "indices")
    for name, index in data.items():
        if type(index) is not int:
            raise FitError(f"indices {name!r}: 頂点番号は整数が必要です")
        if not 0 <= index < vertex_count:
            raise FitError(f"indices {name!r}: 頂点番号は 0〜{vertex_count - 1} が必要です")
    return data


def load_marks(path):
    """名前→[x,y,z] (m) を読む。"""
    result = {}
    for name, xyz in _load_object(path, "marks").items():
        if not isinstance(xyz, list) or len(xyz) != 3:
            raise FitError(f"marks {name!r}: 3要素の配列が必要です")
        result[name] = [_number(value, f"marks {name!r}") for value in xyz]
    return result


def fit_similarity(source, target):
    """source→target の4x4相似変換と、鏡映を抑止したかを返す。

    中心化した点の相互共分散を SVD し、行列式が負なら最小特異値側の軸を反転して
    常に正の回転 (det=+1) にする。同一平面の3点でも向きは一意に決まる。
    """
    source = np.asarray(source, dtype=np.float64)
    target = np.asarray(target, dtype=np.float64)
    if source.ndim != 2 or source.shape[1:] != (3,) or source.shape != target.shape:
        raise FitError("対応点は同じ (N,3) 形状が必要です")
    if len(source) < 3:
        raise FitError("共通する点が3点以上必要です")
    if not (np.isfinite(source).all() and np.isfinite(target).all()):
        raise FitError("対応点に非有限の値があります")
    source_center, target_center = source.mean(axis=0), target.mean(axis=0)
    a, b = source - source_center, target - target_center
    for points, label in ((a, "OBJ"), (b, "marks")):
        spread = np.linalg.svd(points, compute_uv=False)
        if spread[0] <= MIN_SPAN or spread[1] <= MIN_PLANARITY * spread[0]:
            raise FitError(f"{label} 側の対応点が一点または一直線に集まっています")
    u, singular, vt = np.linalg.svd(b.T @ a)
    signs = np.ones(3)
    if np.linalg.det(u) * np.linalg.det(vt) < 0:
        signs[2] = -1.0
    # この和が0なら最適な回転が複数あり、結果を信用できない。
    if singular[1] + signs[2] * singular[2] <= 1.0e-8 * singular[0]:
        raise FitError("対応点から回転を一意に決められません")
    rotation = (u * signs) @ vt
    scale = float(singular @ signs / np.sum(a * a))
    transform = np.eye(4)
    transform[:3, :3] = scale * rotation
    transform[:3, 3] = target_center - transform[:3, :3] @ source_center
    if not np.isfinite(transform).all() or scale <= 0:
        raise FitError("有効な変換を計算できません")
    # 同一平面の点では符号が任意なので、厚みがある場合だけ鏡映と報告する。
    mirrored = bool(signs[2] < 0 and singular[2] > 1.0e-6 * singular[0])
    return transform, mirrored


def fit_reference(vertices, indices, marks):
    """検証済みの入力を合わせ、(JSON用辞書, 変換後の全頂点) を返す。"""
    shared = [name for name in indices if name in marks]
    if len(shared) < 3:
        raise FitError(f"共通する名前が3点以上必要です(現在 {len(shared)} 点)")
    target = np.array([marks[name] for name in shared])
    transform, mirrored = fit_similarity(vertices[[indices[n] for n in shared]], target)
    moved = vertices @ transform[:3, :3].T + transform[:3, 3]
    if not np.isfinite(moved).all():
        raise FitError("変換後の頂点に非有限の値があります")
    errors = np.linalg.norm(moved[[indices[n] for n in shared]] - target, axis=1) * 1000.0
    result = {
        "units": "m",
        "up_axis": "+Z",
        "vertex_count": len(vertices),
        "shared_count": len(shared),
        "scale": float(np.cbrt(np.linalg.det(transform[:3, :3]))),
        "transform": transform.tolist(),
        "aligned_marks": {name: moved[index].tolist() for name, index in indices.items()},
        "error_mm": dict(zip(shared, errors.tolist())),
        "rms_mm": float(np.sqrt(np.mean(errors * errors))),
        "reflection_suppressed": mirrored,
        "unindexed_marks": [name for name in marks if name not in indices],
    }
    return result, moved


def _write_outputs(jobs):
    """新規作成だけで書く。途中で失敗したら、自分が作ったものだけ消す。"""
    created = []
    try:
        for path, writer in jobs:
            with open(path, "xb") as stream:
                created.append(path)
                writer(stream)
    except BaseException:
        for path in created:
            try:
                os.unlink(path)
            except OSError:
                pass
        raise


def run(obj_path, indices_path, marks_path, out_path, npz_path=None):
    """ファイル入力から出力までを行い、結果の辞書を返す。"""
    outputs = [out_path] + ([] if npz_path is None else [npz_path])
    if any(os.path.lexists(path) for path in outputs):
        raise FitError("出力先が既に存在します。上書きはしません")
    if len({os.path.realpath(path) for path in outputs}) != len(outputs):
        raise FitError("JSON と NPZ の出力先は別にしてください")
    vertices = load_obj(obj_path)
    indices = load_indices(indices_path, len(vertices))
    result, moved = fit_reference(vertices, indices, load_marks(marks_path))
    try:
        payload = json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False)
        payload = (payload + "\n").encode("utf-8")
    except ValueError:
        raise FitError("結果を UTF-8 の JSON にできません") from None
    jobs = [(out_path, lambda stream: stream.write(payload))]
    if npz_path is not None:
        transform = np.array(result["transform"])
        jobs.insert(0, (npz_path, lambda stream: np.savez_compressed(
            stream, vertices=moved, transform=transform)))
    _write_outputs(jobs)
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(
        prog="python -m halo.motion_studio.reference_fit",
        description="頭部OBJをHaloの頭部マークへ位置合わせする")
    parser.add_argument("obj", help="頭部OBJ")
    parser.add_argument("indices", help="名前→0始まり頂点番号のJSON")
    parser.add_argument("marks", help="名前→xyz(m)のJSON")
    parser.add_argument("out", help="新規に作る結果JSON")
    parser.add_argument("--npz", help="変換後の全頂点を新規NPZに保存する")
    args = parser.parse_args(argv)
    try:
        result = run(args.obj, args.indices, args.marks, args.out, args.npz)
    except FitError as error:
        print(f"エラー: {error}", file=sys.stderr)
        return 2
    except (OSError, MemoryError, np.linalg.LinAlgError) as error:
        # 利用者名を含みうる絶対パスは表示しない。
        detail = getattr(error, "strerror", None) or type(error).__name__
        print(f"エラー: 処理できません({detail})", file=sys.stderr)
        return 2
    if result["reflection_suppressed"]:
        print("警告: 左右反転の疑いがあります。頂点番号と軸を確認してください", file=sys.stderr)
    print(f"共通 {result['shared_count']} 点、RMS {result['rms_mm']:.3f} mm")
    return 0


if __name__ == "__main__":
    sys.exit(main())
