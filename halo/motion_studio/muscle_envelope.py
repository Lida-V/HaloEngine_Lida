# Copyright (c) 2026 Lida
"""同じ足の着地から次の着地までの位相で、筋ごとの強さをコマ配列にする。

使い方(出力フォルダは新規。layers.json は muscle_stack の layers にそのまま渡せる):
    python -m halo.motion_studio.muscle_envelope result.json layers.json 出力フォルダ [--shot N]

入力の層は line、radius(m)、side(L/R)、curve([[位相, 強さ], ...]) の4項目。
曲線は利用者の指定値であり、筋活動の実測や推定ではない。
"""
import argparse
import json
import math
import os
import secrets
import stat
from bisect import bisect_right
from pathlib import Path

from . import anatomy

MAX_LAYERS = 32  # muscle_stack.deform と同じ上限
MAX_POINTS = 256
MAX_FRAMES = 100_000
MAX_RESULT_BYTES = 256 * 1024 * 1024
MAX_LAYERS_BYTES = 1024 * 1024
KEYS = {"line", "radius", "side", "curve"}


# ---- 層と周期 ----
def _read_curve(value, where):
    """位相0と1を含み、位相が増え続け、両端の強さが等しい折れ線を返す。"""
    if not isinstance(value, (list, tuple)) or not 2 <= len(value) <= MAX_POINTS:
        raise ValueError(f"{where}: 2〜{MAX_POINTS}点の配列です")
    phases, levels = [], []
    for i, point in enumerate(value):
        at = f"{where}[{i}]"
        if not isinstance(point, (list, tuple)) or len(point) != 2:
            raise ValueError(f"{at}: [位相, 強さ] の2要素です")
        phase, level = (anatomy._num(v, at) for v in point)
        if not (0 <= phase <= 1 and 0 <= level <= 1):
            raise ValueError(f"{at}: 位相と強さは0〜1です")
        if phases and phase <= phases[-1]:
            raise ValueError(f"{at}: 位相は重複なしの昇順です")
        phases.append(phase)
        levels.append(level)
    if phases[0] != 0 or phases[-1] != 1:
        raise ValueError(f"{where}: 位相は0で始まり1で終わる必要があります")
    if levels[0] != levels[-1]:
        raise ValueError(f"{where}: 位相0と1の強さが一致していません")
    return phases, levels


def _read_layers(layers):
    if not isinstance(layers, list) or not 1 <= len(layers) <= MAX_LAYERS:
        raise ValueError(f"layers は1〜{MAX_LAYERS}本の配列です")
    used, checked = set(), []
    for i, layer in enumerate(layers):
        where = f"layers[{i}]"
        if not isinstance(layer, dict) or layer.keys() != KEYS:
            raise ValueError(f"{where} には line、radius、side、curve だけを指定します")
        line, side = layer["line"], layer["side"]
        if type(line) is not int or line < 0 or line in used:
            raise ValueError(f"{where}.line は重複しない0以上の整数です")
        used.add(line)
        radius = anatomy._num(layer["radius"], f"{where}.radius")
        if not 0 < radius <= 1:
            raise ValueError(f"{where}.radius: 影響半径は0より大きく1 m以下です")
        if side not in ("L", "R"):
            raise ValueError(f"{where}.side は L または R です")
        checked.append((line, radius, side, _read_curve(layer["curve"], f"{where}.curve")))
    return checked


def _cycles(states, side):
    """着地の組を、完全な周期と接地欠損を含む区間に分ける。終端は次の着地で含めない。"""
    starts = [i for i in range(1, len(states))
              if states[i-1] is not None and states[i] is not None
              and side not in states[i-1] and side in states[i]]
    complete, broken = [], []
    for a, b in zip(starts, starts[1:]):
        # 欠損中に別の着地があった可能性があるので、周期全体を使わない。
        (broken if None in states[a:b] else complete).append((a, b))
    return complete, broken


def _sample(curve, phase):
    """位相0以上1未満での強さを直線補間する。"""
    phases, levels = curve
    i = bisect_right(phases, phase) - 1
    low, high = levels[i], levels[i+1]
    value = low + (high-low) * ((phase-phases[i]) / (phases[i+1]-phases[i]))
    return min(max(value, min(low, high)), max(low, high))


def build(result, layers, *, shot=None):
    """(muscle_stack.deform 用の layers, report) を返す。入力は変更しない。

    強さの配列は選んだカットの先頭コマから始まる。周期の途中や接地欠損の区間は0。
    層が指定した足に完全な周期が1つもなければ ValueError。
    """
    specs = _read_layers(layers)
    raw = result.get("timeline") if isinstance(result, dict) else None
    if isinstance(raw, list) and len(raw) > MAX_FRAMES:
        raise ValueError(f"timeline は{MAX_FRAMES}コマ以下です")
    rows = anatomy.timeline(result, shot)
    states, _ = anatomy._read_halo(rows)
    origin = rows[0]["frame"]

    def window(a, b):
        return dict(start=origin+a, stop=origin+b, frames=b-a)

    cycles, sides = {}, {}
    for side in "LR":
        if not any(spec[2] == side for spec in specs):
            continue
        complete, broken = _cycles(states, side)
        if not complete:
            raise ValueError(f"{side}足の着地から次の着地まで、欠損のない周期がありません")
        cycles[side] = complete
        active = sum(b-a for a, b in complete)
        sides[side] = dict(cycles=[window(*c) for c in complete],
                           skipped=[dict(window(*c), reason="接地記録の欠損") for c in broken],
                           active_frames=active, zero_frames=len(rows)-active)

    output, details = [], []
    for line, radius, side, curve in specs:
        strength = [0.] * len(rows)
        for a, b in cycles[side]:
            strength[a:b] = [_sample(curve, k/(b-a)) for k in range(b-a)]
        output.append(dict(line=line, radius=radius, strength=strength))
        details.append(dict(line=line, side=side, peak_strength=max(strength),
                            edge_strength=curve[1][0]))
    report = dict(kind="muscle_envelope", shot=rows[0]["shot"], start_frame=origin,
                  frames=len(rows), missing_contact_frames=states.count(None),
                  sides=sides, layers=details, anatomically_validated=False,
                  note="stopは次の着地コマで、その周期に含めない。強さは指定曲線の補間で、"
                       "筋活動の実測ではない。edge_strengthが0でない層は、"
                       "有効な周期と強さ0の区間の境で値が飛ぶ。")
    return output, report


# ---- 入出力 ----
def _pairs(pairs):
    value = dict(pairs)
    if len(value) != len(pairs):
        raise ValueError("JSONに重複したキーがあります")
    return value


def _constant(_):
    raise ValueError("JSONに有限値でない数値があります")


def _float(text):
    value = float(text)
    return value if math.isfinite(value) else _constant(text)


def _load(path, limit, label):
    """リンクでない通常ファイルだけを、上限付きで読む。"""
    before = os.lstat(path)
    if not stat.S_ISREG(before.st_mode):
        raise ValueError(f"{label}: リンクではない通常ファイルが必要です")
    flags = os.O_RDONLY
    for name in ("O_NOFOLLOW", "O_NONBLOCK", "O_BINARY", "O_CLOEXEC"):
        flags |= getattr(os, name, 0)
    with os.fdopen(os.open(path, flags), "rb") as stream:
        # 検査と読み込みの間に別のファイルへ差し替わっていないことを確かめる。
        if not os.path.samestat(before, os.fstat(stream.fileno())):
            raise ValueError(f"{label}: 読み込み中にファイルが変わりました")
        data = stream.read(limit+1)
    if len(data) > limit:
        raise ValueError(f"{label}: {limit}バイト以下のファイルが必要です")
    try:
        return json.loads(data.decode("utf-8-sig"), object_pairs_hook=_pairs,
                          parse_constant=_constant, parse_float=_float)
    except RecursionError:
        raise ValueError(f"{label}: JSONの入れ子が深すぎます") from None
    except ValueError as exc:
        raise ValueError(f"{label}: JSONを読めません ({exc})") from None


def _check_new(output):
    if os.path.lexists(output):
        raise ValueError("出力先は存在しない新規フォルダです")


def save(output, layers, report):
    """2ファイルを隣の一時フォルダに書き終えてから、改名で同時に公開する。"""
    output = Path(output)
    texts = {name: json.dumps(value, ensure_ascii=False, allow_nan=False) + "\n"
             for name, value in (("layers.json", layers), ("report.json", report))}
    _check_new(output)
    work = output.parent / f".muscle_envelope-{secrets.token_hex(8)}.tmp"
    work.mkdir()
    try:
        for name, text in texts.items():
            with (work/name).open("x", encoding="utf-8", newline="\n") as stream:
                stream.write(text)
                stream.flush()
                os.fsync(stream.fileno())
        _check_new(output)
        os.rename(work, output)
    except BaseException:
        for name in texts:
            (work/name).unlink(missing_ok=True)
        work.rmdir()
        raise


def main(argv=None):
    parser = argparse.ArgumentParser(description="着地周期に合わせた筋ごとの強さを作る")
    for name in ("result", "layers", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--shot", type=int)
    args = parser.parse_args(argv)
    try:
        _check_new(args.output)
        layers = _load(args.layers, MAX_LAYERS_BYTES, "layers.json")
        result = _load(args.result, MAX_RESULT_BYTES, "result.json")
        built, report = build(result, layers, shot=args.shot)
        save(args.output, built, report)
    except OSError as exc:
        # 例外の全文にはパスが入り、利用者名が出ることがある。
        parser.error(f"ファイルを処理できません: {exc.strerror or type(exc).__name__}")
    except ValueError as exc:
        parser.error(str(exc))
    print(json.dumps(report, ensure_ascii=False, allow_nan=False))


if __name__ == "__main__":
    main()
