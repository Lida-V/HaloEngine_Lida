"""隣り合う経路断面の間の形状補間（座標と半径は設計単位）。"""


def interpolate(left, right, ratio):
    """検査済みの2断面を線形補間し、sectionと必要ならrollを持つ新しい辞書を返す。

    輪・穴・円の穴は並び順で対応させる。位置情報は返さない。
    rollは正規化しないので、360度を超える意図的な回転も保たれる。
    """
    if (isinstance(ratio, bool) or not isinstance(ratio, (int, float))
            or not 0 < ratio < 1):  # NaNと無限大もここで除外される
        raise ValueError("補間比率は0より大きく1より小さい有限の数値にしてください")

    a, b = left["section"], right["section"]
    section = {"outer": _ring(a["outer"], b["outer"], ratio, "外周")}
    for key, label, blend in (("holes", "穴", _ring), ("bores", "円の穴", _bore)):
        if key in a or key in b:
            pairs = _pairs(a.get(key, ()), b.get(key, ()), label + "の数")
            section[key] = [blend(p, q, ratio, f"{label}{i}")
                            for i, (p, q) in enumerate(pairs, 1)]

    result = {"section": section}
    if "roll" in left or "roll" in right:
        result["roll"] = _lerp(left.get("roll", 0), right.get("roll", 0), ratio)
    return result


def _lerp(a, b, t):
    return a if a == b else a * (1 - t) + b * t


def _point(p, q, t):
    return [_lerp(p[0], q[0], t), _lerp(p[1], q[1], t)]


def _pairs(a, b, label):
    if len(a) != len(b):
        raise ValueError(f"{label}が前後の断面で一致しません（{len(a)}と{len(b)}）")
    return list(zip(a, b))


def _bore(a, b, t, _label):
    return {"center": _point(a["center"], b["center"], t),
            "radius": _lerp(a["radius"], b["radius"], t)}


def _ring(a, b, t, label):
    if isinstance(a, dict) != isinstance(b, dict):
        raise ValueError(f"{label}の種類（点列とNURBS）が前後の断面で一致しません")
    if isinstance(a, dict):
        return _nurbs(a, b, t, label)
    pairs = _pairs(a, b, label + "の点数")
    # 終点を重ねた輪と重ねない輪では、点数が同じでも点が対応しない。
    if pairs and (list(a[0]) == list(a[-1])) != (list(b[0]) == list(b[-1])):
        raise ValueError(f"{label}の終点の閉じ方が前後の断面で一致しません")
    return [_point(p, q, t) for p, q in pairs]


def _nurbs(a, b, t, label):
    knots = list(a["knots"])
    periodic = a.get("periodic", False)
    for name, same in (("次数", a["degree"] == b["degree"]),
                       ("ノット", knots == list(b["knots"])),
                       ("周期指定", periodic == b.get("periodic", False))):
        if not same:
            raise ValueError(f"{label}のNURBSの{name}が前後の断面で一致しません")
    pairs = _pairs(a["points"], b["points"], label + "の制御点数")
    curve = {"degree": a["degree"], "knots": knots}
    if "periodic" in a or "periodic" in b:
        curve["periodic"] = periodic
    if "weights" not in a and "weights" not in b:
        curve["points"] = [_point(p, q, t) for p, q in pairs]
        return curve

    ones = [1.0] * len(pairs)
    weights_a, weights_b = a.get("weights", ones), b.get("weights", ones)
    if not len(weights_a) == len(weights_b) == len(pairs):
        raise ValueError(f"{label}のNURBSの重みの数が制御点数と一致しません")
    curve["weights"] = [_lerp(u, v, t) for u, v in zip(weights_a, weights_b)]
    # 同次座標(wx, wy, w)の線形補間は、比率t*v/wでの点の補間と等しい。
    curve["points"] = [_point(p, q, (t * v) / w) for (p, q), v, w
                       in zip(pairs, weights_b, curve["weights"])]
    return curve
