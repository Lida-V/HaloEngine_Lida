"""穴の格子で、指定したすき間を確保する最小の行間隔を求める。"""
import math

from .hole_grid import EPS, centers, gap
from .hole_pattern import DRIFT, _number


def row_pitch(q, requested):
    """全ての穴のすき間がrequested以上になる最小のpitch_yを、qと同じ単位で返す。

    qは変更しない。今のpitch_yより短くも長くもなる。
    板の縁や別工程の穴は対象外。座標の丸めによる不足は、requestedに対する
    比でDRIFTまで許し、それを超えるときと、答えがないときはValueErrorにする。
    """
    requested = _number(requested, "必要なすき間")
    if requested <= 0:
        raise ValueError("必要なすき間は正の数値で指定してください")
    centers(q)  # 計算に使う前に、元の設計が正しいことを確かめる
    if q["rows"] == 1:
        raise ValueError("1行の格子には行間隔がないため、計算できません")

    need = 2 * float(q["radius"]) + requested  # 必要な中心間距離
    if not math.isfinite(need):
        raise ValueError("必要なすき間が大きすぎ、計算できません")
    enough = need * (1 - 4 * EPS)  # 0.1+0.2と0.3のような丸めの差は等しいとみなす
    pitch_x = float(q["pitch_x"])
    if q["columns"] > 1 and pitch_x < enough:
        raise ValueError("同じ行の穴のすき間が足りず、行間隔を変えても確保できません")

    # 隣の行とは横にshiftだけずれるので、縦は三平方の定理の残りでよい
    shift = abs(q.get("stagger", 0)) * pitch_x
    if q["rows"] == 2 and shift >= enough:
        raise ValueError("横ずれだけですき間を確保でき、正の最小の行間隔がありません")
    ratio = min(shift / need, 1)
    pitch_y = need * math.sqrt((1 - ratio) * (1 + ratio))
    if q["rows"] > 2:
        pitch_y = max(pitch_y, need / 2)  # 2行先は横ずれがなく、距離は2*pitch_y

    try:
        actual = gap(centers({**q, "pitch_y": pitch_y}), float(q["radius"]))
    except ValueError as error:
        raise ValueError(f"求めた行間隔では穴を配置できません: {error}") from error
    if actual < requested * (1 - DRIFT):
        raise ValueError("座標の丸めが大きすぎ、必要なすき間を確保できません")
    return pitch_y
