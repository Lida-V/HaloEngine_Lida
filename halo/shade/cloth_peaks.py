"""布の面ごとの値から最大値と超過数を集計する。"""
import math


def _valid(value):
    """boolを除く有限の正数かを返す。"""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return False
    # intは常に有限。巨大なintをisfiniteに渡すと桁あふれになる。
    return value > 0 and (isinstance(value, int) or math.isfinite(value))


def peaks(rows, limit=1.8):
    """rows[frame][face]の最大位置と、limitを超えた面数・件数を返す。"""
    if not _valid(limit):
        raise ValueError("limitは有限の正数が必要")
    if not isinstance(rows, list) or not rows:
        raise ValueError("rowsは空でないlistが必要")
    if not all(isinstance(row, list) and row for row in rows):
        raise ValueError("各行は空でないlistが必要")
    width = len(rows[0])
    best = None
    over = set()
    hits = 0
    for frame, row in enumerate(rows):
        if len(row) != width:
            raise ValueError("各行の長さが不一致")
        for face, value in enumerate(row):
            if not _valid(value):
                raise ValueError("値は有限の正数が必要")
            if best is None or value > best[2]:
                best = (frame, face, value)
            if value > limit:
                over.add(face)
                hits += 1
    return {"frame": best[0], "face": best[1], "peak": best[2],
            "faces": len(over), "hits": hits}
