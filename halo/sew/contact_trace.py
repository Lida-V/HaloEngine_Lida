"""交差ペアごとの増加をコマ順に追跡する(depth・growthの単位はmm)。

growth>GROWTHのコマを「発生」とし、depth<=DEEPを浅い、超過を深いと数える。
浅い・深いの間を移っても連続とみなす。原因は判定しない。
"""
from math import isfinite
from numbers import Integral, Real

GROWTH = 0.1
DEEP = 0.5


def _whole(value, name):
    if isinstance(value, bool) or not isinstance(value, Integral):
        raise ValueError(f"{name}は整数が必要")
    return int(value)


def _finite(value, name):
    if isinstance(value, bool) or not isinstance(value, Real) or not isfinite(value):
        raise ValueError(f"{name}は有限実数が必要")
    return float(value)


def _column(values, name):
    if getattr(values, "ndim", 1) != 1 or isinstance(values, (str, bytes)):
        raise ValueError(f"{name}は1次元が必要")
    try:
        return list(values)
    except TypeError:
        raise ValueError(f"{name}は1次元が必要") from None


class ContactTrace:
    """コマを番号の昇順に加え、発生をペアidごとに集める。番号の欠けは連続を切る。"""

    def __init__(self):
        self._last = None
        self._frames = 0
        self._pairs = {}

    def add(self, frame, ids, depth, growth):
        """1コマ分を加える。不正入力はValueErrorとし、それまでの集計を変えない。"""
        frame = _whole(frame, "frame")
        if frame < 0 or (self._last is not None and frame <= self._last):
            raise ValueError("frameは非負の昇順が必要")
        ids, depth, growth = (_column(v, n) for v, n in
                              ((ids, "ids"), (depth, "depth"), (growth, "growth")))
        if not len(ids) == len(depth) == len(growth):
            raise ValueError("ids・depth・growthの長さが不一致")
        seen, hits = set(), []
        for key, d, g in zip(ids, depth, growth):
            key = _whole(key, "ids")
            if key in seen:
                raise ValueError("同じコマのidsが重複")
            seen.add(key)
            mm, grown = _finite(d, "depth"), _finite(g, "growth")
            if mm < 0:
                raise ValueError("depthは非負が必要")
            # float32の境界をnumpy配列の比較と揃えるため、変換前の値で比べる。
            if g > GROWTH:
                hits.append((key, mm, grown, bool(d > DEEP)))
        self._last = frame
        self._frames += 1
        for hit in hits:
            self._mark(frame, *hit)

    def _mark(self, frame, key, depth, growth, deep):
        p = self._pairs.get(key)
        if p is None:
            p = self._pairs[key] = dict(
                id=key, first=frame, last=None, first_deep=None, shallow=0, deep=0, runs=0,
                run=0, longest=0, longest_start=frame, worst=None)
        if p["last"] == frame - 1:
            p["run"] += 1
        else:
            p["runs"] += 1
            p["run"] = 1
        p["last"] = frame
        if p["run"] > p["longest"]:
            p["longest"] = p["run"]
            p["longest_start"] = frame - p["run"] + 1
        p["deep" if deep else "shallow"] += 1
        if deep and p["first_deep"] is None:
            p["first_deep"] = frame
        if p["worst"] is None or growth > p["worst"]["growth"]:
            p["worst"] = dict(frame=frame, growth=growth, depth=depth)

    def report(self, limit=10):
        """JSONにできる件数と上位を返す。順位は深い発生の有無、最大growth、idの順。"""
        limit = _whole(limit, "limit")
        if limit < 0:
            raise ValueError("limitは非負が必要")
        pairs = self._pairs.values()
        order = sorted(pairs, key=lambda p: (not p["deep"], -p["worst"]["growth"], p["id"]))
        top = [dict({k: v for k, v in p.items() if k != "run"},
                    recurrences=p["runs"] - 1, worst=dict(p["worst"])) for p in order[:limit]]
        return dict(
            frames=self._frames,
            counts=dict(pairs=len(pairs),
                        shallow_pairs=sum(p["shallow"] > 0 for p in pairs),
                        deep_pairs=sum(p["deep"] > 0 for p in pairs),
                        continuous_pairs=sum(p["longest"] > 1 for p in pairs),
                        recurring_pairs=sum(p["runs"] > 1 for p in pairs),
                        shallow_events=sum(p["shallow"] for p in pairs),
                        deep_events=sum(p["deep"] for p in pairs)),
            top=top)


def peak(values):
    """コマ順の値から最大値と最初の該当コマを返す。空ならNone。"""
    values = [_finite(v, "values") for v in _column(values, "values")]
    if not values:
        return None
    frame = max(range(len(values)), key=values.__getitem__)
    return dict(frame=frame, value=values[frame])
