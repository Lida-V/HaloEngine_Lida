"""歩行クリップとHaloの接地比較、および筋の直線経路長の評価(独立実装)。

使い方(結果は標準出力へJSON、入力エラーは標準エラーへ出して終了コード2):
    python -m halo.motion_studio.anatomy gait clip.json halo.json [--align left]
    python -m halo.motion_studio.anatomy muscles metadata.json poses.json

座標の単位はm、長さの出力はmm、荷重は体重比(BW)、膝角は度。
筋力・関節モーメントは計算しない。結果は入力データ同士の比較であり、実測による検証ではない。
"""
import argparse
import json
import math
import sys

STATES = ("L", "R", "LR", "")
CREDIT_KEYS = ("attribution", "license", "licence", "source", "citation",
               "credit", "credits", "copyright", "notice", "url")
RIGID_TOL = 1e-4


# ---- 入力検査 ----
def _num(value, where):
    """有限の実数をfloatで返す。真偽値・文字列・NaN・無限大は拒否する。"""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{where}: 数値ではありません")
    try:
        value = float(value)
    except OverflowError:
        value = math.inf
    if not math.isfinite(value):
        raise ValueError(f"{where}: 有限値ではありません")
    return value


def _dict(value, where):
    if not isinstance(value, dict):
        raise ValueError(f"{where}: オブジェクトではありません")
    return value


def _list(value, where, minimum=0):
    if not isinstance(value, list) or len(value) < minimum:
        raise ValueError(f"{where}: 要素{minimum}個以上の配列ではありません")
    return value


def _text(value, where):
    if not isinstance(value, str) or not value:
        raise ValueError(f"{where}: 空でない文字列ではありません")
    return value


def _section(row, key, where):
    """省略可能な子オブジェクトを返す。欠損は空の辞書とする。"""
    value = row.get(key)
    return {} if value is None else _dict(value, f"{where}.{key}")


def _optional(row, key, where):
    """省略可能な数値を返す。欠損とnullはNone。"""
    return None if row.get(key) is None else _num(row[key], f"{where}.{key}")


# ---- 歩行の比較 ----
def _read_clip(clip):
    """クリップを検査し、fps・接地状態・荷重・左右の膝角を返す。"""
    fps = _num(_dict(clip, "clip").get("fps"), "clip.fps")
    if fps <= 0:
        raise ValueError("clip.fps: 正の値が必要です")
    states, loads, knees = [], [], {"L": [], "R": []}
    for i, row in enumerate(_list(clip.get("frames"), "clip.frames", 2)):
        where = f"clip.frames[{i}]"
        d = _section(_dict(row, where), "d", where)
        a = _section(row, "a", where)
        feet = [_optional(d, f"{side}_contact", f"{where}.d") for side in "LR"]
        if any(f not in (None, 0, 1) for f in feet):
            raise ValueError(f"{where}.d: 接地は0か1が必要です")
        states.append(None if None in feet else
                      "".join(side for side, f in zip("LR", feet) if f))
        loads.append(_optional(d, "vertical_BW", f"{where}.d"))
        for side in "LR":
            knees[side].append(_optional(a, f"{side}_knee", f"{where}.a"))
    return fps, states, loads, knees


def timeline(result, shot=None):
    """制作机の出力から連続した1カットだけを選ぶ。コマ順は変更しない。"""
    rows = _list(_dict(result, "result").get("timeline"), "timeline", 1)
    if shot is not None and (type(shot) is not int or shot < 0):
        raise ValueError("shot は0以上の整数で指定してください")
    selected = []
    for i, row in enumerate(rows):
        number = _dict(row, f"timeline[{i}]").get("shot")
        if type(number) is not int or number < 0:
            raise ValueError(f"timeline[{i}].shot が不正です")
        if shot is None and number != rows[0]["shot"]:
            raise ValueError("複数カットのため --shot で1カットを指定してください")
        if shot is None or number == shot:
            frame = row.get("frame")
            if type(frame) is not int or frame < 0 or (selected and frame != selected[-1]["frame"] + 1):
                raise ValueError("選択したカットのコマ番号が連続していません")
            selected.append(row)
    if not selected:
        raise ValueError(f"カット {shot} がありません")
    return selected


def _read_halo(rows):
    """Haloの行を検査し、接地状態と検査済み荷重を返す。未検査の荷重はNone。"""
    states, loads = [], []
    for i, row in enumerate(_list(rows, "halo", 2)):
        where = f"halo[{i}]"
        state = _dict(row, where).get("foot_contact")
        if state is not None and state not in STATES:
            raise ValueError(f"{where}.foot_contact: L/R/LR/空文字が必要です")
        load = _section(row, "load_estimate", where)
        checked = load.get("checked")
        if checked is not None and not isinstance(checked, bool):
            raise ValueError(f"{where}.load_estimate.checked: 真偽値が必要です")
        value = _optional(load, "total_bw", f"{where}.load_estimate")
        states.append(state)
        loads.append(value if checked else None)
    return states, loads


def _cycle(states, align, where):
    """比較する1周期の行番号を返す。

    startは全行を1周期とみなす。leftは左足の接地開始から次の開始の直前まで。
    接地開始が1回だけなら、全行を循環する1周期とみなして先頭を回す。
    """
    n = len(states)
    if align == "start":
        return list(range(n))
    onsets = [i for i in range(n)
              if states[i] is not None and "L" in states[i]
              and states[i - 1] is not None and "L" not in states[i - 1]]
    inside = [i for i in onsets if i > 0]  # 0番は末尾とのつなぎ目での判定
    if len(inside) >= 2:
        if inside[1] - inside[0] < 2:
            raise ValueError(f"{where}: 左足の周期が短すぎます")
        return list(range(inside[0], inside[1]))
    if not onsets:
        raise ValueError(f"{where}: 左足の接地開始が見つかりません")
    start = (inside or onsets)[0]
    return [(start + k) % n for k in range(n)]


def _nearest(values, k, samples):
    """位相k/samplesに最も近い行の値を返す(循環)。"""
    n = len(values)
    return values[(2 * k * n + samples) // (2 * samples) % n]


def _linear(values, k, samples):
    """位相k/samplesの線形補間値(循環)。必要な行が欠損ならNone。"""
    n = len(values)
    i, rest = divmod(k * n, samples)
    a, b = values[i], values[(i + 1) % n]
    if rest == 0 or a is None:
        return a
    return None if b is None else a + (b - a) * (rest / samples)


def _ratio(flags):
    return sum(flags) / len(flags) if flags else None


def _range(values):
    known = [v for v in values if v is not None]
    if not known:
        return {"frames": 0, "min_deg": None, "max_deg": None, "range_deg": None}
    return {"frames": len(known), "min_deg": min(known), "max_deg": max(known),
            "range_deg": max(known) - min(known)}


def compare_gait(clip, halo_rows, samples=100, align="start", *, shot=None):
    """1歩行周期を位相0以上1未満にそろえ、接地と荷重を比較する。

    行iの位相はi/行数。末尾に先頭と同じ行を重ねない周期を前提とする。
    接地は最近傍、荷重は線形補間。欠損は推定せず除き、使った標本数を返す。
    割合は0から1で、両方の接地が分かる標本だけを分母にする。
    """
    if isinstance(samples, bool) or not isinstance(samples, int) or samples < 2:
        raise ValueError("samples: 2以上の整数が必要です")
    if align not in ("start", "left"):
        raise ValueError("align: startかleftが必要です")
    origin = 0
    if isinstance(halo_rows, dict):
        halo_rows = timeline(halo_rows, shot)
        origin = halo_rows[0]["frame"]
    elif shot is not None:
        raise ValueError("--shot は制作机のresult.json用です")
    fps, clip_states, clip_loads, knees = _read_clip(clip)
    halo_states, halo_loads = _read_halo(halo_rows)
    ci = _cycle(clip_states, align, "clip")
    hi = _cycle(halo_states, align, "halo")

    def resample(method, values, indices):
        chosen = [values[i] for i in indices]
        return [method(chosen, k, samples) for k in range(samples)]

    pairs = [(c, h) for c, h in zip(resample(_nearest, clip_states, ci),
                                    resample(_nearest, halo_states, hi))
             if c is not None and h is not None]
    errors = [h - c for c, h in zip(resample(_linear, clip_loads, ci),
                                    resample(_linear, halo_loads, hi))
              if c is not None and h is not None]

    def share(state):
        c, h = (_ratio([p[j] == state for p in pairs]) for j in (0, 1))
        return {"clip": c, "halo": h, "halo_minus_clip": h - c if pairs else None}

    rmse = math.hypot(*errors) / math.sqrt(len(errors)) if errors else None
    if rmse is not None and not math.isfinite(rmse):
        raise ValueError("荷重の差が計算範囲を超えています")
    return {
        "kind": "gait_comparison",
        "samples": samples,
        "align": align,
        "clip_cycle": {"start_frame": ci[0], "frames": len(ci),
                       "seconds": len(ci) / fps},
        "halo_cycle": {"start_frame": origin + hi[0], "frames": len(hi)},
        "support": {
            "compared_samples": len(pairs),
            "skipped_samples": samples - len(pairs),
            "mismatch": _ratio([c != h for c, h in pairs]),
            "left_mismatch": _ratio([("L" in c) != ("L" in h) for c, h in pairs]),
            "right_mismatch": _ratio([("R" in c) != ("R" in h) for c, h in pairs]),
            "air": share(""),
            "double": share("LR"),
        },
        "load": {"compared_samples": len(errors),
                 "skipped_samples": samples - len(errors),
                 "rmse_bw": rmse},
        "clip_knee": {side: _range([knees[side][i] for i in ci]) for side in "LR"},
        "note": "入力同士の比較であり、実測による検証ではない。"
                "荷重はHaloのcheckedがtrueの行だけを使う。",
    }


# ---- 筋の経路長 ----
def _matrix(value, where):
    """列ベクトル用の4x4剛体行列を検査して返す(並進は最終列)。"""
    rows = _list(value, where)
    if len(rows) != 4 or any(not isinstance(r, list) or len(r) != 4 for r in rows):
        raise ValueError(f"{where}: 4x4行列ではありません")
    m = [[_num(v, where) for v in r] for r in rows]
    r = [row[:3] for row in m[:3]]
    det = sum(r[0][i] * (r[1][(i + 1) % 3] * r[2][(i + 2) % 3]
                         - r[1][(i + 2) % 3] * r[2][(i + 1) % 3]) for i in range(3))
    orthogonal = all(
        abs(sum(r[k][i] * r[k][j] for k in range(3)) - (i == j)) <= RIGID_TOL
        for i in range(3) for j in range(3))
    bottom = all(abs(v - e) <= RIGID_TOL for v, e in zip(m[3], (0, 0, 0, 1)))
    if not (orthogonal and det > 0 and bottom):
        raise ValueError(f"{where}: 剛体変換ではありません")
    return m


def _read_line(line, where):
    """筋の1経路を検査し、名前・点列・巻き付きの有無を返す。"""
    name = _text(_dict(line, where).get("muscle"), f"{where}.muscle")
    newtons = _optional(line, "newtons", where)  # 検査だけに使い、出力しない
    if newtons is not None and newtons < 0:
        raise ValueError(f"{where}.newtons: 0以上が必要です")
    points, wrapped = [], False
    for i, point in enumerate(_list(line.get("path"), f"{where}.path", 2)):
        at = f"{where}.path[{i}]"
        joint = _text(_dict(point, at).get("joint"), f"{at}.joint")
        offset = _list(point.get("offset"), f"{at}.offset")
        if len(offset) != 3:
            raise ValueError(f"{at}.offset: 3要素が必要です")
        points.append((joint, [_num(v, f"{at}.offset") for v in offset]))
        if point.get("winds") is not None:
            wrapped |= bool(_list(point["winds"], f"{at}.winds"))
    return name, points, wrapped


def _credits(metadata):
    """出典・利用条件の項目を、書かれていた場所とともにそのまま集める。"""
    muscles = metadata["muscles"]
    places = [("metadata", metadata), ("muscles", muscles)]
    places += [(f"muscles.lines[{i}]", x) for i, x in enumerate(muscles["lines"])]
    return [{"where": where, "key": key, "value": item[key]}
            for where, item in places for key in item
            if key.lower() in CREDIT_KEYS and item[key] is not None]


def _length_mm(points, pose):
    """1姿勢での折れ線の長さ(mm)を返す。"""
    world = [[sum(row[j] * p[j] for j in range(3)) + row[3] for row in pose[joint][:3]]
             for joint, p in points]
    length = 1000 * sum(math.dist(a, b) for a, b in zip(world, world[1:]))
    if not math.isfinite(length):
        raise ValueError("経路長が計算範囲を超えています")
    return length


def evaluate_muscles(metadata, poses):
    """巻き付きのない筋経路の長さと、先頭姿勢からの変化をmmで返す。

    行列はcalibration済みで、関節の基準offset(m)を同じ軸の世界座標(m)へ移すもの。
    windsが空でない経路は近似せず除外する。関節がない姿勢の長さはnullとし、
    先頭姿勢の長さがnullなら変化もすべてnullにする(基準を別の姿勢へ移さない)。
    """
    muscles = _dict(_dict(metadata, "metadata").get("muscles"), "metadata.muscles")
    raw = _list(muscles.get("lines"), "metadata.muscles.lines")
    lines = [_read_line(x, f"metadata.muscles.lines[{i}]") for i, x in enumerate(raw)]
    frames = [{joint: _matrix(m, f"poses[{i}].{joint}")
               for joint, m in _dict(pose, f"poses[{i}]").items() if m is not None}
              for i, pose in enumerate(_list(poses, "poses", 1))]
    evaluated, skipped, all_missing = [], [], {}
    for index, (name, points, wrapped) in enumerate(lines):
        if wrapped:
            skipped.append({"line": index, "muscle": name, "reason": "wrapped_path"})
            continue
        missing = {}
        for joint in dict.fromkeys(joint for joint, _ in points):
            absent = [i for i, pose in enumerate(frames) if joint not in pose]
            if absent:
                missing[joint] = all_missing[joint] = absent
        lengths = [_length_mm(points, pose) if all(j in pose for j, _ in points)
                   else None for pose in frames]
        first = lengths[0]
        evaluated.append({
            "line": index, "muscle": name, "lengths_mm": lengths,
            "change_mm": [None if first is None or v is None else v - first
                          for v in lengths],
            "missing_joints": missing,
        })
    return {
        "kind": "muscle_path_lengths",
        "frames": len(frames),
        "attribution": _credits(metadata),
        "evaluated": evaluated,
        "skipped": skipped,
        "missing_joints": all_missing,
        "note": "直線経路の幾何計算だけで、筋力は計算しない。実測による検証ではない。"
                "missing_jointsの値は関節がない姿勢の番号(0始まり)。",
    }


# ---- CLI ----
def _load(path):
    def reject(token):
        raise ValueError(f"有限値でないJSON数値です: {token}")
    with open(path, encoding="utf-8-sig") as f:
        return json.load(f, parse_constant=reject)


def main(argv=None):
    """CLIの入口。成功は0、入力エラーは2を返す。"""
    parser = argparse.ArgumentParser(description="歩行の接地比較と筋の直線経路長")
    commands = parser.add_subparsers(dest="command", required=True)
    gait = commands.add_parser("gait", help="1歩行周期の接地・荷重を比較")
    gait.add_argument("clip")
    gait.add_argument("halo")
    gait.add_argument("--shot", type=int, help="制作机のresult.json内のカット番号")
    gait.add_argument("--samples", type=int, default=100, help="1周期の標本数")
    gait.add_argument("--align", choices=("start", "left"), default="start",
                      help="start=全行を1周期とする、left=左足の接地開始でそろえる")
    muscles = commands.add_parser("muscles", help="筋の直線経路長を評価")
    muscles.add_argument("metadata")
    muscles.add_argument("poses")
    args = parser.parse_args(argv)
    try:
        if args.command == "gait":
            result = compare_gait(_load(args.clip), _load(args.halo),
                                  args.samples, args.align, shot=args.shot)
        else:
            result = evaluate_muscles(_load(args.metadata), _load(args.poses))
        text = json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False)
    except (OSError, ValueError) as error:
        print(f"エラー: {error}", file=sys.stderr)
        return 2
    print(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
