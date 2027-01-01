"""NS15　接続前の元形状で16通りの辺の組を測り、近い順に並べる。"""
import numpy as np
from . import continuity
from .nurbs import Surface

EDGES = ("u0", "u1", "v0", "v1")


def rank_edges(left, right, order=1):
    """最大隙間mm、最大法線角度、辺名の順。使える組がなければ空リスト。"""
    # 派生型のトリムを黙って無視しないよう、Surfaceそのものに限る。
    if type(left) is not Surface or type(right) is not Surface:
        raise ValueError("トリムのないSurfaceを2面指定してください")
    if type(order) is not int or not 0 <= order <= 2:
        raise ValueError("order は0、1、2のいずれかです")
    rows = []
    for left_edge in EDGES:
        for right_edge in EDGES:
            op = dict(left_edge=left_edge, right_edge=right_edge, align=True)
            try:
                with np.errstate(all="ignore"):
                    a, b, _ = continuity.frame(left, right, op)
                    # frame後は両面ともUが境界を横切る方向になる。
                    if min(a.u.k, b.u.k) < order:
                        continue
                    m = continuity.measure(a, b)
            except (ValueError, np.linalg.LinAlgError):
                # 特異点、非有限値、範囲を合わせられない組は候補にしない。
                continue
            values = [m["gap_mm"], m["normal_deg"]]
            if m["curvature_per_mm"] is not None:
                values.append(m["curvature_per_mm"])
            if not np.isfinite(values).all():
                continue
            rows.append(dict(left_edge=left_edge, right_edge=right_edge,
                             gap_mm=m["gap_mm"], normal_deg=m["normal_deg"],
                             samples=m["samples"]))
    return sorted(rows, key=lambda r: (r["gap_mm"], r["normal_deg"],
                                       r["left_edge"], r["right_edge"]))
