"""羽の修正前後で、肌と交差する候補コマを比較する。"""
from halo.film.review_ranges import MAX_FRAMES, ranges


def _check_counts(name, values):
    if not isinstance(values, list):
        raise ValueError(f"{name}は整数のリストで指定してください")
    if not 1 <= len(values) <= MAX_FRAMES:
        raise ValueError(f"{name}の長さは1以上{MAX_FRAMES}以下にしてください")
    for value in values:
        # bool は int の派生型なので、型の完全一致で除外する。
        if type(value) is not int or value < 0:
            raise ValueError(f"{name}の要素は0以上の整数で指定してください")


def _summary(counts):
    peak = max(counts)
    return {
        "total": sum(counts),
        "frames": sum(value > 0 for value in counts),
        "peak": peak,
        "first_peak": counts.index(peak) if peak else None,
    }


def compare(before, after, cuts):
    """コマごとの候補交線数を修正前後で比べ、集計と該当区間を返す。

    before, afterは同じ長さのリスト。cutsは各カットの先頭番号で、先頭は0。
    区間はreview_ranges.rangesの形式で、startを含みstopを含まない。
    clearedは正から0、addedは0から正、worseは正からさらに増加、
    remainingは修正後が正の全コマ(addedとworseを含む)。
    """
    _check_counts("before", before)
    _check_counts("after", after)
    if len(before) != len(after):
        raise ValueError("beforeとafterは同じ長さにしてください")

    pairs = list(enumerate(zip(before, after)))
    flagged = {
        "cleared": [i for i, (old, new) in pairs if old > 0 and new == 0],
        "added": [i for i, (old, new) in pairs if old == 0 and new > 0],
        "worse": [i for i, (old, new) in pairs if 0 < old < new],
        "remaining": [i for i, (_, new) in pairs if new > 0],
    }
    result = {"before": _summary(before), "after": _summary(after)}
    for key, frames in flagged.items():
        result[key] = ranges(len(before), cuts, frames, pad=0)
    return result
