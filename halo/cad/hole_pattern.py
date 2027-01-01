"""円周上に等間隔で並ぶ丸穴の中心。座標は入力と同じ単位で返す。"""
import math

# どちらも寸法に対する比なので、mでもmmでも同じ判定になる
TOUCH = 1e-9  # 穴径に対する隙間がこの比以下なら接触とみなす
DRIFT = 1e-6  # 穴の間隔に対して許す、中心座標の丸めによるずれ


def _number(value, name):
    if type(value) not in (int, float):
        raise ValueError(f"{name}は数値で指定してください")
    try:
        value = float(value)
    except OverflowError:
        raise ValueError(f"{name}が大きすぎます") from None
    if not math.isfinite(value):
        raise ValueError(f"{name}は有限の数値で指定してください")
    return value


def _direction(degrees):
    """単位ベクトル。90度の倍数では誤差を出さない。"""
    turn = round(degrees / 90)
    rest = math.radians(degrees - 90 * turn)
    c, s = math.cos(rest), math.sin(rest)
    return ((c, s), (-s, c), (-c, -s), (s, -c))[turn % 4]


def _half_chord(pitch, degrees):
    """0〜360度離れた2点間の距離の半分。360度の近くでも桁落ちさせない。"""
    return pitch * math.sin(math.radians(min(degrees, 360 - degrees)) / 2)


def _check_arc(points, start, sweep, pitch, half):
    """角度や座標の丸めで、円弧上の穴どうしの位置関係が崩れていないか確かめる。"""
    steps = len(points) - 1
    turn = math.copysign(90, sweep)
    pairs = [(points[i], points[i + 1], sweep * (i + 0.5) / steps,
              abs(sweep) / steps) for i in range(steps)]
    pairs.append((points[0], points[-1], sweep / 2, abs(sweep)))
    for (ax, ay), (bx, by), middle, angle in pairs:
        c, s = _direction(start + middle + turn)
        size = _half_chord(pitch, angle)
        if math.hypot(bx / 2 - ax / 2 - size * c,
                      by / 2 - ay / 2 - size * s) > DRIFT * half:
            raise ValueError("穴の間隔が小さすぎ、丸め後の位置を区別できません")


def centers(q):
    """格子は行順、円周は開始角からsweep_degの向きの順に、穴の中心を返す。

    sweep_degは省略時+360度で、正は反時計回り、負は時計回り。
    ±360度は全周の等分で終点を重複させず、それ未満は両端を含めて等分する。
    """
    if not isinstance(q, dict):
        raise ValueError("穴の配列はオブジェクトで指定してください")
    if q.get("op") == "hole_grid":
        from .hole_grid import centers as grid
        return grid(q)
    missing = [k for k in ("center", "radius", "pitch_radius", "count") if k not in q]
    if missing:
        raise ValueError(f"穴の配列に必要な項目がありません {missing}")
    center = q["center"]
    if not isinstance(center, list) or len(center) != 2:
        raise ValueError("centerは[x, y]で指定してください")
    cx, cy = (_number(v, "centerの座標") for v in center)
    radius = _number(q["radius"], "radius")
    pitch = _number(q["pitch_radius"], "pitch_radius")
    if radius <= 0 or pitch <= 0:
        raise ValueError("radiusとpitch_radiusは正の数値で指定してください")
    count = q["count"]
    if type(count) is not int or not 2 <= count <= 64:
        raise ValueError("countは2〜64の整数で指定してください")
    start = math.fmod(_number(q.get("angle", 0), "angle"), 360)
    sweep = _number(q.get("sweep_deg", 360), "sweep_deg")
    if sweep == 0 or abs(sweep) > 360:
        raise ValueError("sweep_degは0を除く-360〜360の数値で指定してください")
    closed = abs(sweep) == 360
    steps = count if closed else count - 1

    # 桁あふれを避けるため、中心間距離は半分の値で比べる
    if closed:
        half = pitch * math.sin(math.pi / count)
    else:
        # 全周に近い円弧では、最後と最初の穴の間が最も狭くなりうる
        half = min(_half_chord(pitch, abs(sweep) / steps),
                   _half_chord(pitch, abs(sweep)))
    limit = radius * (1 + TOUCH)
    if half <= limit:
        raise ValueError("隣り合う穴が接触または重複しています")

    points = []
    for i in range(count):
        # 終点の角度は割り算の丸めを入れず、指定値をそのまま使う
        offset = sweep if i == steps else sweep * i / steps
        c, s = _direction(start + offset)
        dx, dy = pitch * c, pitch * s
        x, y = cx + dx, cy + dy
        if not (math.isfinite(x) and math.isfinite(y)):
            raise ValueError("穴の中心座標が有限の範囲を超えます")
        if math.hypot((x - cx) - dx, (y - cy) - dy) > DRIFT * half:
            raise ValueError("centerに対して配列が小さすぎ、穴の位置を区別できません")
        points.append((x, y))
    # 丸め後の座標でも、最後と最初の組を含めて隙間を確かめる
    for (ax, ay), (bx, by) in zip(points, points[1:] + points[:1]):
        if math.hypot(bx / 2 - ax / 2, by / 2 - ay / 2) <= limit:
            raise ValueError("丸め後の座標で隣り合う穴が接触または重複しています")
    if not closed:
        _check_arc(points, start, sweep, pitch, half)
    return points
