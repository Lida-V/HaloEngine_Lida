"""円周配列の穴どうしに必要なすき間を確保する、配置半径と個数の計算。

すき間は穴の縁から縁までの距離(中心間距離 - 穴の直径)で、単位は入力と同じ。
"""
import math
from fractions import Fraction

from .hole_pattern import DRIFT, TOUCH, _half_chord, _number, centers


def _inputs(q, requested):
    """入力を確かめ、(穴半径, 必要すき間)を返す。"""
    if isinstance(q, dict) and q.get("op") == "hole_grid":
        raise ValueError("格子配列は対象外です。円周配列を指定してください")
    requested = _number(requested, "必要すき間")
    if requested <= 0:
        raise ValueError("必要すき間は正の数値で指定してください")
    centers(q)
    return float(q["radius"]), requested


def _ratio(q, count):
    """最も近い2穴の中心間距離の半分を、配置半径1あたりで返す。"""
    sweep = abs(float(q.get("sweep_deg", 360)))
    if sweep == 360:
        return _half_chord(1, sweep / count)
    # 全周に近い円弧では、最後と最初の穴の間が最も狭くなりうる
    return min(_half_chord(1, sweep / (count - 1)), _half_chord(1, sweep))


def _wide_enough(points, radius, requested, slack=0.0):
    """実座標で必要すき間があるか。桁あふれと丸めを避け、有理数で比べる。"""
    need = 2 * Fraction(radius) + Fraction(requested)
    # ごく小さいすき間を穴の直径に対する誤差で相殺しない。
    need -= min(Fraction(slack), Fraction(requested) * Fraction(DRIFT))
    exact = [(Fraction(x), Fraction(y)) for x, y in points]
    squared = need ** 2
    return all((bx - ax) ** 2 + (by - ay) ** 2 >= squared
               for (ax, ay), (bx, by) in zip(exact, exact[1:] + exact[:1]))


def pitch_radius(q, requested):
    """個数・角度・穴径を保ち、必要すき間となる最小の配置半径を返す。

    丸め後の実座標でも不足しないよう、必要なら丸め誤差の分だけ広げる。
    centersが接触とみなす微小なすき間では、接触とみなされない最小値になる。
    """
    radius, requested = _inputs(q, requested)
    half = max(radius + requested / 2, radius * (1 + TOUCH))
    ratio = _ratio(q, q["count"])
    if not ratio:
        raise ValueError("円弧の角度が小さすぎ、配置半径を計算できません")
    first = half / ratio
    if not math.isfinite(first):
        raise ValueError("必要すき間を満たす配置半径が有限の範囲を超えます")

    pitch, step = first, math.ulp(first)
    reason = "丸め後の座標で必要すき間を確保できません"
    while pitch - first <= DRIFT * first:
        try:
            if _wide_enough(centers({**q, "pitch_radius": pitch}), radius, requested):
                return pitch
        except ValueError as error:
            reason = str(error)
        pitch = first + step
        step *= 2
    raise ValueError(f"必要すき間を満たす配置半径を求められません: {reason}")


def max_count(q, requested):
    """配置半径・角度・穴径を保ち、必要すき間以上となる最大個数(2〜64)を返す。

    ちょうど境界の個数を丸めで落とさないよう、浮動小数点の誤差分だけ許容する。
    """
    radius, requested = _inputs(q, requested)
    pitch = float(q["pitch_radius"])
    half = (radius + requested / 2) * (1 - 8 * math.ulp(1.0))
    reason = "2個でもすき間が不足します"
    for count in range(64, 1, -1):
        if pitch * _ratio(q, count) < half:
            continue
        try:
            points = centers({**q, "count": count})
        except ValueError as error:
            reason = str(error)
            continue
        # 角度の丸めは配置半径に、座標の丸めは座標の大きさに比例する
        size = max(abs(v) for point in points for v in point)
        slack = 32 * math.ulp(pitch) + 4 * math.ulp(size)
        if _wide_enough(points, radius, requested, slack):
            return count
    raise ValueError(f"この配置半径では必要すき間を確保できません: {reason}")
