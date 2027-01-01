"""布のライブ採用判定。補正前後の計測値を比べ、悪化のない改善だけを採用する。

エンジン本体には依存せず、Python標準ライブラリだけで動く。
"""

from fractions import Fraction
import math
import numbers

REGIONS = ("hem", "seam")
FIELDS = ("active", "total", "depth", "stretch")

# ピーク値の許容増加量。ちょうどこの値までの増加は許容する。
DEPTH_TOLERANCE = Fraction(1, 1000)
STRETCH_TOLERANCE = Fraction(2, 1000)


def _check_keys(value, keys, where):
    if not isinstance(value, dict) or set(value) != set(keys):
        raise ValueError(f"{where}: キーが {', '.join(keys)} だけの辞書が必要です")


def _count(value, where):
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"{where}: 0以上の整数が必要です")
    return value


def _measure(value, where):
    """有限な非負の実数をFractionにする。floatは10進表記どおりに扱う。"""
    if isinstance(value, bool) or not isinstance(value, numbers.Real):
        raise ValueError(f"{where}: 0以上の有限な実数が必要です")
    if isinstance(value, numbers.Rational):
        result = Fraction(value)
    else:
        number = float(value)
        if not math.isfinite(number):
            raise ValueError(f"{where}: 0以上の有限な実数が必要です")
        # 0.1 -> 0.101 のような境界値を2進誤差で誤判定しないため。
        result = Fraction(float.__repr__(number))
    if result < 0:
        raise ValueError(f"{where}: 0以上の有限な実数が必要です")
    return result


def _summarize(frames, name):
    """全フレームを検証し、領域別の (active合計, total合計, depth最大, stretch最大) を返す。"""
    rows = {region: [] for region in REGIONS}
    for index, frame in enumerate(frames):
        _check_keys(frame, REGIONS, f"{name}[{index}]")
        for region in REGIONS:
            where = f"{name}[{index}].{region}"
            data = frame[region]
            _check_keys(data, FIELDS, where)
            active = _count(data["active"], f"{where}.active")
            total = _count(data["total"], f"{where}.total")
            if active > total:
                raise ValueError(f"{where}: activeがtotalを超えています")
            rows[region].append((
                active,
                total,
                _measure(data["depth"], f"{where}.depth"),
                _measure(data["stretch"], f"{where}.stretch"),
            ))
    summary = {}
    for region in REGIONS:
        active, total, depth, stretch = zip(*rows[region])
        summary[region] = (sum(active), sum(total), max(depth), max(stretch))
    return summary


def choose_live(before, after):
    """補正後(after)をライブに採用してよければTrue、そうでなければFalseを返す。

    before, after は同じ長さの空でないフレームのリスト。各フレームは
    hem と seam だけを持つ辞書で、それぞれ次の4項目だけを持つ。
        active, total: 0以上の整数(active <= total)
        depth, stretch: 0以上の有限な実数

    次をすべて満たすときだけ採用する。
        - 各領域で、activeの全フレーム合計とtotalの全フレーム合計がどちらも増えない
        - 各領域で、depthの最大値の増加が0.001以下
        - 各領域で、stretchの最大値の増加が0.002以下
        - 少なくとも1領域で、activeの合計が減る

    ピークはフレームごとではなく全フレームの最大値どうしで比べる。
    boolを含む不正な値、空の入力、長さの不一致はValueErrorとする。
    入力は変更しない。
    """
    if not isinstance(before, list) or not isinstance(after, list):
        raise ValueError("before, after: リストが必要です")
    if not before or not after:
        raise ValueError("before, after: 1フレーム以上が必要です")
    if len(before) != len(after):
        raise ValueError("before, after: フレーム数が一致しません")

    old = _summarize(before, "before")
    new = _summarize(after, "after")
    improved = False
    for region in REGIONS:
        old_active, old_total, old_depth, old_stretch = old[region]
        new_active, new_total, new_depth, new_stretch = new[region]
        if new_active > old_active or new_total > old_total:
            return False
        if new_depth - old_depth > DEPTH_TOLERANCE:
            return False
        if new_stretch - old_stretch > STRETCH_TOLERANCE:
            return False
        improved = improved or new_active < old_active
    return improved
