"""映像で衣装を避けるための、羽の動作補正量(変位、単位 m)を算出する。

各コマに必要な最小変位を下回らず、コマ間の変化量を抑えた最小の包絡を求める。
衣装との距離の計測や、必要変位そのものの算出は扱わない。
"""

import math

__all__ = ["envelope"]


def _number(value, name, *, round_up=False):
    """有限の int / float を float にする。丸めは制約を緩めない側に寄せる。"""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} は数値で指定してください(bool は不可)")
    try:
        result = float(value)
    except OverflowError:
        raise ValueError(f"{name} が float の範囲を超えています") from None
    if not math.isfinite(result):
        raise ValueError(f"{name} は有限の数値で指定してください")
    # float で表せない巨大な整数だけがここで補正される。
    if round_up and result < value:
        result = math.nextafter(result, math.inf)
        if not math.isfinite(result):
            raise ValueError(f"{name} が float の範囲を超えています")
    elif not round_up and result > value:
        result = math.nextafter(result, -math.inf)
    return result


def _check_cuts(cuts, count):
    """カット開始コマの並びを検査する。"""
    if not isinstance(cuts, (list, tuple)) or not cuts:
        raise ValueError("cuts は空でないリストで指定してください")
    if any(isinstance(c, bool) or not isinstance(c, int) for c in cuts):
        raise ValueError("cuts の要素は整数で指定してください(bool は不可)")
    if cuts[0] != 0:
        raise ValueError("cuts は 0 から始めてください")
    if any(a >= b for a, b in zip(cuts, cuts[1:])):
        raise ValueError("cuts は重複のない昇順で指定してください")
    if cuts[-1] >= count:
        raise ValueError("cuts が最終コマを超えています")


def _lower(value, step):
    """隣が value のときに許される最小の非負 float を返す。"""
    if value <= step:
        return 0.0
    result = value - step
    # value > step > 0 では value - result に丸め誤差が出ないため、
    # この比較で隣接差の超過を正確に判定できる。
    if value - result > step:
        result = math.nextafter(result, math.inf)
    return result


def envelope(required, cuts, *, step, limit):
    """制約を満たす成分ごとに最小の変位を、float のリストで返す。

    required: 各コマに必要な最小変位(m)。非負・有限の数値のリスト。
    cuts: 各カットの開始コマ番号。0 から始まる厳密昇順の整数リスト。
    step: 同じカット内の隣接コマ間で許す変化量の上限(m)。正の数値。
    limit: 変位の上限(m)。非負の数値。

    結果は required 以上、limit 以下で、同じカット内の隣接差は丸め誤差を
    含めず厳密に step 以下となる。カットの境界を越える伝播はしない。
    入力は変更しない。計算量はコマ数に対して線形。
    入力が不正、または required が limit を超える場合は ValueError。
    """
    if not isinstance(required, (list, tuple)) or not required:
        raise ValueError("required は空でないリストで指定してください")
    step = _number(step, "step")
    limit = _number(limit, "limit")
    if step <= 0:
        raise ValueError("step は正の数値で指定してください")
    if limit < 0:
        raise ValueError("limit は非負の数値で指定してください")

    result = []
    for index, raw in enumerate(required):
        value = _number(raw, f"required[{index}]", round_up=True)
        if value < 0:
            raise ValueError(f"required[{index}] は非負で指定してください")
        if value > limit:
            raise ValueError(f"required[{index}] が limit を超えています")
        result.append(value + 0.0)  # -0.0 を 0.0 にそろえる。
    _check_cuts(cuts, len(result))

    for start, end in zip(cuts, [*cuts[1:], len(result)]):
        for i in range(start + 1, end):
            result[i] = max(result[i], _lower(result[i - 1], step))
        for i in range(end - 2, start - 1, -1):
            result[i] = max(result[i], _lower(result[i + 1], step))
    return result
