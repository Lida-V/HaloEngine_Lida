# Copyright (c) 2026 Lida
"""時系列の3D目印から頭の移動・回転を除き、全コマの表情係数を推定する。

使い方:
    python -m halo.motion_studio.head_track model.npz indices.json neutral.json
        sequence.json dest [--identity path] [--penalty-mm 1]

sequence.json は {"anchors": ["a","b","c"], "frames": [{"time": 0,
"marks": {"a": [x,y,z], ...}}, ...]}。座標は m、時刻は0から始まる秒。
anchors は表情で動かない目印で、中立と全コマに必要。表情の目印は欠けてよく、
その名前を marks から省く。dest は新規フォルダーで、次の2つを保存する。
    keys.json    [{"time": 秒, "params": {"identity": [...], "expression": [...]}}, ...]
    report.json  各コマの誤差・点数・頭の変換

アンカーが同一平面(3点の場合を含む)だと、アンカーだけでは鏡映と回転を
区別できない。その場合は、中立にもある表情点の奥行きが足りるときだけ鏡映を検出する。
"""
import argparse
import json
import math
from pathlib import Path
import sys

import numpy as np

from . import head_basis, head_clip, reference_fit

MAX_SEQUENCE_BYTES = 64 * 1024 * 1024
MIN_FRAMES, MAX_FRAMES = head_clip.MIN_KEYS, head_clip.MAX_KEYS
MAX_MARKS = 512
# 欠損の組み合わせごとの分解を保持する数。1件が最大で十数MBになるため絞る。
MAX_CACHE = 8


def _load_sequence(path):
    """型・上限・時刻を確かめ、(アンカー名, [(時刻, 目印)]) を返す。"""
    if not Path(path).is_file():
        raise ValueError("sequence: 通常ファイルが見つかりません")
    with open(path, "rb") as stream:
        raw = stream.read(MAX_SEQUENCE_BYTES + 1)
    if len(raw) > MAX_SEQUENCE_BYTES:
        raise ValueError("sequence: ファイルが大きすぎます")
    try:
        data = json.loads(raw.decode("utf-8-sig"),
                          object_pairs_hook=head_basis._unique_object)
    except (ValueError, RecursionError):
        raise ValueError("sequence: 名前の重複がないUTF-8のJSONが必要です") from None
    if not isinstance(data, dict) or data.keys() != {"anchors", "frames"}:
        raise ValueError("sequence: 項目はanchorsとframesの2つだけです")
    anchors, items = data["anchors"], data["frames"]
    if (not isinstance(anchors, list) or not 3 <= len(anchors) <= MAX_MARKS
            or any(not isinstance(n, str) or not n.strip() for n in anchors)
            or len(set(anchors)) != len(anchors)):
        raise ValueError("anchors: 重複しない名前が3〜512個必要です")
    if not isinstance(items, list) or not MIN_FRAMES <= len(items) <= MAX_FRAMES:
        raise ValueError("frames: 2〜480コマの配列が必要です")
    frames = []
    for number, item in enumerate(items):
        label = f"frames[{number}]"
        if not isinstance(item, dict) or item.keys() != {"time", "marks"}:
            raise ValueError(f"{label}: 項目はtimeとmarksの2つだけです")
        time = item["time"]
        # 比較を先に行い、巨大整数のfloat変換とNaNを避ける。
        if type(time) not in (int, float) or not 0 <= time <= sys.float_info.max:
            raise ValueError(f"{label}: timeは0以上の有限の数値が必要です")
        time = abs(float(time))
        if not frames and time != 0:
            raise ValueError(f"{label}: 最初のtimeは0が必要です")
        if frames and time <= frames[-1][0]:
            raise ValueError(f"{label}: timeは直前のコマより大きくしてください")
        source = item["marks"]
        if not isinstance(source, dict) or not 1 <= len(source) <= MAX_MARKS:
            raise ValueError(f"{label}: marksは1〜512点のオブジェクトが必要です")
        marks = {}
        for name, xyz in source.items():
            where = f"{label} marks {name!r}"
            if not name.strip() or not isinstance(xyz, list) or len(xyz) != 3:
                raise ValueError(f"{where}: 空でない名前と3要素の配列が必要です")
            marks[name] = [reference_fit._number(v, where) for v in xyz]
        missing = [name for name in anchors if name not in marks]
        if missing:
            raise ValueError(f"{label}: アンカーが欠けています: {missing}")
        frames.append((time, marks))
    return anchors, frames


def _mirrored_by_marks(rest, marks, anchors):
    """平面的なアンカーを補い、奥行きのある共通点で左右反転を調べる。"""
    names = [name for name in marks if name in rest]
    if len(set(names) - set(anchors)) < 3:
        return False
    a = np.array([rest[n] for n in names])
    b = np.array([marks[n] for n in names])
    a, b = a - a.mean(axis=0), b - b.mean(axis=0)
    spread = np.linalg.svd(a, compute_uv=False)
    # 薄い配置では表情の変位だけで符号が変わりうるため判定しない。
    return bool(spread[2] >= .1 * spread[0] and np.linalg.det(b.T @ a) < 0)


def _remove_head(rest, marks, anchors):
    """コマの全目印を中立の座標へ戻し、(目印の辞書, 頭の報告) を返す。"""
    source = np.array([marks[n] for n in anchors])
    target = np.array([rest[n] for n in anchors])
    try:
        back, mirrored = reference_fit.fit_similarity(source, target)
    except reference_fit.FitError as exc:
        raise ValueError(f"アンカーを中立へ合わせられません({exc})") from None
    if mirrored or _mirrored_by_marks(rest, marks, anchors):
        raise ValueError("目印が中立に対して左右反転しています")
    linear, shift = back[:3, :3], back[:3, 3]
    scale = float(np.cbrt(np.linalg.det(linear)))
    # 頭の姿勢は中立→コマ。回転行列の逆は転置で求める。
    rotation = linear.T / scale
    head = np.eye(4)
    head[:3, :3] = rotation / scale
    head[:3, 3] = -head[:3, :3] @ shift
    if not np.isfinite(head).all():
        raise ValueError("頭の変換が有限値に収まりません")
    skew = rotation - rotation.T
    sine = math.hypot(skew[2, 1], skew[0, 2], skew[1, 0])
    errors = np.linalg.norm(source @ linear.T + shift - target, axis=1) * 1000
    moved = np.array(list(marks.values())) @ linear.T + shift
    report = dict(
        head_transform=head.tolist(), to_neutral=back.tolist(), head_scale=1 / scale,
        head_rotation_deg=math.degrees(math.atan2(sine, np.trace(rotation) - 1)),
        anchor_shift_mm=((source.mean(axis=0) - target.mean(axis=0)) * 1000).tolist(),
        anchor_rms_mm=float(np.sqrt(np.mean(errors**2))),
        anchor_error_mm=dict(zip(anchors, errors.tolist())))
    return dict(zip(marks, moved)), report


def track(model, indices, neutral, sequence, *, identity=None, penalty_mm=1.):
    """全コマの (keys, report) を返す。入力は全てローカルファイルのパス。

    モデルの読込と中立への位置合わせは1度だけ。罰則の意味はhead_solve.solveと同じ。
    アンカーも頂点番号が分かれば表情の計算に使う。不正な入力はValueError。
    """
    if type(penalty_mm) not in (int, float) or not 1.e-9 <= penalty_mm <= 1000:
        raise ValueError("penalty_mm は1e-9〜1000の範囲にしてください")
    anchors, frames = _load_sequence(sequence)
    rest = reference_fit.load_marks(neutral)
    missing = [name for name in anchors if name not in rest]
    if missing:
        raise ValueError(f"中立の目印にアンカーがありません: {missing}")
    template, identities, expressions, _ = head_basis._load_model(model)
    ids = reference_fit.load_indices(indices, len(template))
    if len(set(ids.values())) != len(ids):
        raise ValueError("同じ頂点に複数の目印があります")
    if not len(expressions):
        raise ValueError("表情の基底がありません")
    controls = head_basis._load_params(identity) if identity is not None else {}
    if not isinstance(controls, dict) or set(controls) - {"identity"}:
        raise ValueError("固定する形状の指定にはidentityだけを使います")
    coeff = head_basis._coefficients(controls, "identity", len(identities))
    baseline = template.astype(np.float64)
    with np.errstate(over="ignore", invalid="ignore"):
        for i in np.flatnonzero(coeff):
            baseline += identities[i].astype(np.float64) * coeff[i]
    if not np.isfinite(baseline).all():
        raise ValueError("中立形状の座標が範囲外です")
    fit, aligned = reference_fit.fit_reference(baseline, ids, rest)
    if fit["reflection_suppressed"]:
        raise ValueError("中立の目印が左右反転しています")
    linear = np.asarray(fit["transform"])[:3, :3]

    fixed = set(anchors)
    observed = {name for _, marks in frames for name in marks}
    unknown = sorted(observed - ids.keys() - fixed)
    if unknown:
        raise ValueError(f"頂点番号が分からない表情の目印があります: {unknown[:10]}")
    names = [name for name in ids if name in observed]

    def decompose(used):
        select = [ids[n] for n in used]
        columns = (expressions[:, select, :].astype(np.float64) @ linear.T) * 1000
        design = columns.reshape(len(expressions), -1).T
        if not np.isfinite(design).all() or not np.any(design):
            raise ValueError("指定した目印で測れる表情の変位がありません")
        u, sigma, vt = np.linalg.svd(design, full_matrices=False)
        # 小さい特異値を抑え、見えない成分はゼロに寄せる。
        factor = sigma / (sigma**2 + penalty_mm**2)
        rank = int(np.sum(sigma > sigma[0] * max(design.shape) * np.finfo(float).eps))
        return aligned[select], design, u, factor, vt, rank

    cache, keys, details = {}, [], []
    for number, (time, marks) in enumerate(frames):
        try:
            local, head = _remove_head(rest, marks, anchors)
            used = tuple(n for n in names if n in local)
            if not set(used) - fixed:
                raise ValueError("アンカー以外の表情の目印がありません")
            if used not in cache:
                if len(cache) >= MAX_CACHE:
                    cache.pop(next(iter(cache)))
                cache[used] = decompose(used)
            base, design, u, factor, vt, rank = cache[used]
            delta = (np.array([local[n] for n in used]) - base) * 1000
            expression = vt.T @ (factor * (u.T @ delta.ravel()))
            residual = (design @ expression).reshape(-1, 3) - delta
            errors = np.linalg.norm(residual, axis=1)
            if not np.isfinite(expression).all() or not np.isfinite(errors).all():
                raise ValueError("表情係数を求められません")
        except ValueError as exc:
            raise ValueError(f"frames[{number}]: {exc}") from None
        params = dict(identity=coeff.tolist(), expression=expression.tolist())
        keys.append(dict(time=time, params=params))
        details.append(dict(
            time=time, mark_count=len(marks), used_count=len(used),
            expression_mark_count=len(set(used) - fixed),
            missing_marks=[n for n in names if n not in local], rank=rank,
            before_rms_mm=float(np.linalg.norm(delta) / math.sqrt(len(used))),
            after_rms_mm=float(np.linalg.norm(errors) / math.sqrt(len(used))),
            max_error_mm=float(errors.max()),
            error_mm=dict(zip(used, errors.tolist())), **head))
    rms = [d["after_rms_mm"] for d in details]
    report = dict(
        units="m", frame_count=len(keys), duration=keys[-1]["time"], anchors=anchors,
        penalty_mm=penalty_mm, neutral_rms_mm=fit["rms_mm"],
        model_to_neutral=fit["transform"],
        worst_frame=int(np.argmax(rms)), worst_rms_mm=max(rms),
        worst_anchor_rms_mm=max(d["anchor_rms_mm"] for d in details),
        head_scale_range=[min(d["head_scale"] for d in details),
                          max(d["head_scale"] for d in details)],
        frames=details)
    # GLBで表せない時刻・係数は保存前に検出する。
    head_clip._read_keys(keys, len(identities), len(expressions))
    return keys, report


def _save(dest, keys, report):
    """新規フォルダーへ保存する。失敗時は自分が作ったものだけ片付ける。"""
    texts = {"keys.json": json.dumps(keys, allow_nan=False),
             "report.json": json.dumps(report, ensure_ascii=False, allow_nan=False)}
    payloads = {name: (text + "\n").encode("utf-8") for name, text in texts.items()}
    dest.mkdir()
    created = []
    try:
        for name, payload in payloads.items():
            with (dest / name).open("xb") as stream:
                created.append(dest / name)
                stream.write(payload)
    except BaseException:
        try:
            for path in created:
                path.unlink()
            dest.rmdir()
        except OSError:
            pass
        raise


def main(argv=None):
    """CLI入口。成功は0、入力・入出力の誤りは2を返す。"""
    parser = argparse.ArgumentParser(
        prog="python -m halo.motion_studio.head_track",
        description="時系列の3D目印から頭の動きを除き、表情係数を推定する")
    for name in ("model", "indices", "neutral", "sequence", "dest"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--identity", type=Path)
    parser.add_argument("--penalty-mm", type=float, default=1.)
    args = vars(parser.parse_args(argv))
    dest = args.pop("dest")
    try:
        if dest.exists() or dest.is_symlink():
            raise ValueError("出力先が既に存在します。上書きはしません")
        keys, report = track(**args)
        _save(dest, keys, report)
    except (OSError, MemoryError, np.linalg.LinAlgError) as exc:
        # 利用者名を含みうる絶対パスは表示しない。
        detail = getattr(exc, "strerror", None) or type(exc).__name__
        print(f"エラー: 処理できません({detail})", file=sys.stderr)
        return 2
    except ValueError as exc:
        print(f"エラー: {exc}", file=sys.stderr)
        return 2
    print(f"{report['frame_count']}コマ、最大RMS {report['worst_rms_mm']:.3f} mm")
    return 0


if __name__ == "__main__":
    sys.exit(main())
