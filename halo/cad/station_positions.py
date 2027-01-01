"""可変断面スイープの断面位置を、曲線のパラメータtへ変換する。"""
import math
import numpy as np

MODES = ("t", "distance", "fraction")


def _number(value, label):
    if isinstance(value, bool) or not isinstance(value, (int, float, np.integer, np.floating)):
        raise ValueError(f"{label}は数値で指定してください")
    try:
        x = float(value)
    except OverflowError:
        x = math.inf
    if not math.isfinite(x):
        raise ValueError(f"{label}は有限の数値で指定してください")
    return x


def resolve(rows, curve, scale):
    """各断面のtをfloatのリストで返す。入力は変更しない。

    位置はt（ノットの生の値）、distance（始点からの設計単位の距離。scale倍でm）、
    fraction（全長に対する弧長の比）のどれか1つ。混在できる。
    エラーの番号は0始まり。sectionとrollの中身は呼び出し側で検査する。
    """
    if not isinstance(rows, list) or not 2 <= len(rows) <= 64:
        raise ValueError("stationsは2〜64個の断面のリストで指定してください")
    scale = _number(scale, "scale")
    if scale <= 0:
        raise ValueError("scaleは正の数で指定してください")
    start, end = float(curve.knots[0]), float(curve.knots[-1])

    # 重い弧長計算の前に、全行の形式と範囲を検査する。
    positions = []
    for i, row in enumerate(rows):
        name = f"stations[{i}]"
        if not isinstance(row, dict):
            raise ValueError(f"{name}は辞書で指定してください")
        unknown = [key for key in row if key not in ("section", "roll", *MODES)]
        if unknown:
            raise ValueError(f"{name}に不明な項目があります: {', '.join(map(repr, unknown))}")
        if "section" not in row:
            raise ValueError(f"{name}にsectionが必要です")
        modes = [mode for mode in MODES if mode in row]
        if len(modes) != 1:
            raise ValueError(f"{name}の位置はt・distance・fractionのどれか1つだけ指定してください")
        mode = modes[0]
        label = f"{name}の{mode}"
        x = _number(row[mode], label)
        if mode == "t" and not start <= x <= end:
            raise ValueError(f"{label}は{start}から{end}までの昇順で指定してください")
        if mode == "fraction" and not 0 <= x <= 1:
            raise ValueError(f"{label}は0以上1以下で指定してください")
        if mode == "distance":
            if x < 0:
                raise ValueError(f"{label}は0以上で指定してください")
            x = _number(x*scale, f"{label}をmに換算した値")
        positions.append((mode, x))

    arc = None
    result = []
    for i, (mode, x) in enumerate(positions):
        if mode != "t":
            try:
                if arc is None:
                    from .arclength import ArcLength
                    arc = ArcLength(curve)
                x = arc.parameter(x*arc.total if mode == "fraction" else x)
            except ValueError as error:
                raise ValueError(f"stations[{i}]の{mode}をtに変換できません: {error}") from error
        if i == 0 and x != start:
            raise ValueError("stations[0]は曲線の始点に置き、昇順で指定してください（fractionなら0）")
        if result and x <= result[-1]:
            raise ValueError(f"stations[{i}]の位置は変換後に昇順となるよう、断面{i-1}より後ろにしてください")
        result.append(x)
    if result[-1] != end:
        raise ValueError(f"断面は昇順で指定し、stations[{len(rows)-1}]は曲線の終点に置いてください（fractionなら1）")
    return result
