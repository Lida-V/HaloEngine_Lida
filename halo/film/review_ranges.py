"""映像検査の問題コマから再撮影区間を作る。"""
from bisect import bisect_right

MAX_FRAMES = 720


def _integer(name, value, low, high):
    # bool は int の派生型なので、型の完全一致で除外する。
    if type(value) is not int or not low <= value <= high:
        raise ValueError(f"{name}は{low}以上{high}以下の整数で指定してください")


def _integers(name, values, high):
    if not isinstance(values, list):
        raise ValueError(f"{name}は整数のリストで指定してください")
    for value in values:
        _integer(f"{name}の要素", value, 0, high)


def ranges(frames, cuts, flagged, *, pad=2):
    """問題コマを前後padだけ伸ばし、カットごとに併合した区間を時間順で返す。

    cutsは各カットの先頭番号。区間はstartを含みstopを含まない。
    同じカットで重なるか隣接する区間は併合し、カットの境界は越えない。
    """
    _integer("frames", frames, 1, MAX_FRAMES)
    _integer("pad", pad, 0, MAX_FRAMES)
    _integers("cuts", cuts, frames - 1)
    _integers("flagged", flagged, frames - 1)
    if not cuts or cuts[0] != 0:
        raise ValueError("cutsの先頭は0にしてください")
    if any(a >= b for a, b in zip(cuts, cuts[1:])):
        raise ValueError("cutsは重複のない昇順にしてください")

    edges = [*cuts, frames]
    result = []
    for frame in sorted(set(flagged)):
        shot = bisect_right(cuts, frame) - 1
        start = max(edges[shot], frame - pad)
        stop = min(edges[shot + 1], frame + pad + 1)
        last = result[-1] if result else None
        if last and last["shot"] == shot and start <= last["stop"]:
            last["stop"] = stop
            last["flagged"].append(frame)
        else:
            result.append(
                {"shot": shot, "start": start, "stop": stop, "flagged": [frame]}
            )
    return result
