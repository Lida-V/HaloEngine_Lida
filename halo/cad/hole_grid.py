"""矩形格子に並ぶ丸穴の中心。座標は入力と同じ単位で返す。"""
import math

from .hole_pattern import DRIFT, TOUCH, _direction, _number

EPS = 2.0 ** -52  # 倍精度の丸めの相対幅


def gap(points, radius):
    """この格子の穴どうしの最小すき間。外周や別工程の穴は含めない。"""
    return min(math.dist(p, q) for i, p in enumerate(points) for q in points[i+1:]) - 2*radius


def centers(q):
    """格子の重心をcenterに置き、+Xから反時計回りにangle度回した穴の中心を返す。

    順序は回転前の左から右、次に下から上。qは変更しない。
    stagger(省略時0)はpitch_xに対する割合(-0.5〜0.5)で、0始まりの奇数行を
    回転前の+X方向へずらす。ずらした後も全穴の重心はcenterに保つ。
    """
    if not isinstance(q, dict):
        raise ValueError("穴の格子はオブジェクトで指定してください")
    keys = ("center", "radius", "columns", "rows", "pitch_x", "pitch_y")
    missing = [k for k in keys if k not in q]
    if missing:
        raise ValueError(f"穴の格子に必要な項目がありません {missing}")
    center = q["center"]
    if not isinstance(center, list) or len(center) != 2:
        raise ValueError("centerは[x, y]で指定してください")
    cx, cy = (_number(v, "centerの座標") for v in center)
    radius, pitch_x, pitch_y = (_number(q[k], k) for k in ("radius", "pitch_x", "pitch_y"))
    if min(radius, pitch_x, pitch_y) <= 0:
        raise ValueError("radiusとpitch_xとpitch_yは正の数値で指定してください")
    columns, rows = q["columns"], q["rows"]
    if type(columns) is not int or type(rows) is not int or min(columns, rows) < 1:
        raise ValueError("columnsとrowsは1以上の整数で指定してください")
    if not 2 <= columns * rows <= 64:
        raise ValueError("穴の総数(columns×rows)は2〜64にしてください")
    c, s = _direction(math.fmod(_number(q.get("angle", 0), "angle"), 360))

    stagger = _number(q.get("stagger", 0), "stagger")
    if not -0.5 <= stagger <= 0.5:
        raise ValueError("staggerは-0.5〜0.5で指定してください")
    if stagger and rows == 1:
        raise ValueError("1行の格子ではstaggerに0以外を指定できません")

    # 中心間距離の半分の最小値。1列・1行の方向には隣の穴がないので判定に使わない
    halves = []
    if columns > 1:
        halves.append(pitch_x / 2)  # 同じ行の隣
    if rows > 1:
        # 隣接行の最近接。|stagger|は0.5以下なので、横のずれは常に|stagger|*pitch_xが最小
        halves.append(math.hypot(stagger * pitch_x / 2, pitch_y / 2) if stagger else pitch_y / 2)
    if rows > 2:
        halves.append(pitch_y)  # 2行先は横のずれがなく、距離は2*pitch_y
    half = min(halves)
    limit = radius * (1 + TOUCH)
    if half <= limit:
        raise ValueError("隣り合う穴が接触または重複しています")
    drift = DRIFT * half
    if drift == 0:
        raise ValueError("穴の間隔が小さすぎ、位置を正しく計算できません")

    points = []
    for row in range(rows):
        # 奇数行はrows//2行あるので、ずれの平均を全行から引いて重心を保つ
        offset = stagger * (row % 2 - (rows // 2) / rows)
        for column in range(columns):
            u = (column - (columns - 1) / 2 + offset) * pitch_x
            v = (row - (rows - 1) / 2) * pitch_y
            dx, dy = u * c - v * s, u * s + v * c
            x, y = cx + dx, cy + dy
            if not all(map(math.isfinite, (dx, dy, x, y))):
                raise ValueError("穴の中心座標が有限の範囲を超えます")
            # 斜めの回転では、長い方向の丸めが短い方向の間隔に混ざる
            # 千鳥では回転がなくても、横の丸めが隣接行との間隔に影響する
            mixed = EPS * math.hypot(u, v) if c and s else 0
            if stagger:
                mixed = max(mixed, EPS * abs(u))
            shift = math.hypot(math.fsum((x, -dx, -cx)), math.fsum((y, -dy, -cy)))
            if max(mixed, shift) > drift:
                raise ValueError("座標の丸めが大きすぎ、穴の位置を区別できません")
            points.append((x, y))
    # 丸め後の座標でも、全対(最大2016組)の隙間を確かめる
    for i, (ax, ay) in enumerate(points):
        for bx, by in points[i + 1:]:
            if math.hypot(bx / 2 - ax / 2, by / 2 - ay / 2) <= limit:
                raise ValueError("丸め後の座標で隣り合う穴が接触または重複しています")
    return points
