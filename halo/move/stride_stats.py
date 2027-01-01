"""歩幅の統計。入力は m、距離の出力は cm。標準ライブラリのみ。"""

import math

SUPPORT_BAND_M = 0.006  # 靴底の最低高さからの許容幅
MIN_SUPPORT_FRAMES = 2
_EPS_M = 1e-9  # 境界ちょうどの浮動小数誤差を吸収する


def _values(name, seq):
    if not isinstance(seq, (list, tuple)):
        raise ValueError(f"{name} は list で渡す")
    out = []
    for v in seq:
        if isinstance(v, bool) or not isinstance(v, (int, float)):
            raise ValueError(f"{name} に実数以外がある")
        try:
            f = float(v)
        except OverflowError:
            raise ValueError(f"{name} の値が大きすぎる") from None
        if not math.isfinite(f):
            raise ValueError(f"{name} に有限でない値がある")
        out.append(f)
    return out


def _support_runs(sole):
    """支持候補の (先頭, 終端の次) を返す。"""
    limit = min(sole) + SUPPORT_BAND_M + _EPS_M
    runs, start = [], None
    for i, z in enumerate(sole + [math.inf]):
        if z <= limit:
            if start is None:
                start = i
        elif start is not None:
            if i - start >= MIN_SUPPORT_FRAMES:
                runs.append((start, i))
            start = None
    return runs


def summarize(ankle, hip, sole, chest):
    """片足の支持候補と前後位置を集計する。

    land_cm: 各区間の先頭の 足首-腰
    catch_frames: 区間先頭から 足首<=腰 までのコマ数 (先頭で成立なら0、
        区間内で未到達なら None)
    chest_cm: 全コマの 胸-腰 の平均
    peak_cm: 全コマの 足首-腰 の最大
    空・長さ違い・不正値は ValueError。
    """
    ankle, hip, sole, chest = (
        _values(n, s) for n, s in (("ankle", ankle), ("hip", hip), ("sole", sole), ("chest", chest))
    )
    if not ankle:
        raise ValueError("入力が空")
    if not len(ankle) == len(hip) == len(sole) == len(chest):
        raise ValueError("入力の長さが違う")

    reach = [(a - h) * 100.0 for a, h in zip(ankle, hip)]
    lean = [(c - h) * 100.0 for c, h in zip(chest, hip)]
    n = len(lean)
    chest_cm = sum(v / n for v in lean)
    if not all(map(math.isfinite, reach + [chest_cm])):
        raise ValueError("値が大きすぎて計算できない")

    runs = _support_runs(sole)
    return {
        "land_cm": [reach[s] for s, _ in runs],
        "catch_frames": [next((i - s for i in range(s, e) if ankle[i] <= hip[i]), None) for s, e in runs],
        "chest_cm": chest_cm,
        "peak_cm": max(reach),
    }
