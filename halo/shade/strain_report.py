"""部品ごとの最大伸長比をコマ単位で集計する（標準ライブラリのみ）。"""
import math
from numbers import Real


def _positive(value, label):
    """正の有限な実数だけをfloatで返す。"""
    if isinstance(value, bool) or not isinstance(value, Real):
        raise ValueError(f"{label}は正の実数が必要です")
    try:
        number = float(value)
    except (OverflowError, TypeError, ValueError) as exc:
        raise ValueError(f"{label}をfloatに変換できません") from exc
    if not math.isfinite(number) or number <= 0:
        raise ValueError(f"{label}は正の有限値が必要です")
    return number


def summarize(peaks, limit=1.8):
    """伸長比を集計する。limitちょうどは超過に含めない。

    count: 超過コマ数（部品間の重複なし）、longest: 最長連続超過コマ数、
    peak: 全体最大、frame: 最初のピークの0始まり番号、
    part: そのコマでピークとなる部品（同時なら名前昇順の先頭）。
    """
    limit = _positive(limit, "limit")
    if not isinstance(peaks, dict) or not peaks:
        raise ValueError("peaksは空でないdictが必要です")
    rows = {}
    length = None
    for name, values in peaks.items():
        if not isinstance(name, str) or not name:
            raise ValueError("部品名は空でない文字列が必要です")
        if not isinstance(values, list) or not values:
            raise ValueError(f"{name}: 空でないlistが必要です")
        if length is None:
            length = len(values)
        elif len(values) != length:
            raise ValueError("部品間でコマ数が一致しません")
        rows[name] = [_positive(v, f"{name}[{i}]") for i, v in enumerate(values)]

    maxima = [max(frame) for frame in zip(*rows.values())]
    count = longest = run = 0
    for value in maxima:
        run = run + 1 if value > limit else 0
        count += run > 0
        longest = max(longest, run)
    peak = max(maxima)
    frame = maxima.index(peak)
    part = min(name for name, values in rows.items() if values[frame] == peak)
    return {"count": count, "longest": longest, "peak": peak,
            "frame": frame, "part": part}
