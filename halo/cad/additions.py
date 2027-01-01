"""NS15　設計へ操作を足す・外す。設計（辞書）を受け取り、新しい設計を返すだけで、画面にもOCCTにも依存しない。

足す物が入力と同じ種類（立体→立体など）なら、その部品のすぐ後ろへ差し込む。元を使っていた操作と
出力は、新しい操作につなぎ直す。外すと、つなぎ方も元へ戻る。
"""
from copy import deepcopy
import unicodedata

import numpy as np
from .design import OPS
from ..core.coords import m_to_mm, mm_to_m

NEW = ("box", "cylinder", "prism", "revolve", "loft", "curve", "surface")
COLORS = ("#b8c9dc", "#d99554", "#4f9d92", "#c9b458", "#8f86c9", "#c77b84")
BUILT = {"c": ("curve", "edit", "insert", "split"), "s": ("trim",)}
PAIRS = {"union", "difference", "intersection", "join_surface", "sew"}
AFTER = tuple(op for op, (_, _, deps) in OPS.items() if set(deps) == {"source"})


def kind(q):
    """曲線 c・面 s・開いた殻 shell・立体 b。design.parse の分類と同じ。"""
    op = q["op"]
    if op in BUILT["c"]:
        return "c"
    if op == "sew" and not q.get("closed"):
        return "shell"
    return "s" if op.endswith("surface") or op in BUILT["s"] else "b"


def takes(op):
    """元に取れる種類。None は元が要らない。"""
    if op == "sew":
        return "s"
    deps = OPS[op][2]
    return next(iter(deps.values())) if deps else None


def refs(q):
    """この操作が使う操作のID。"""
    return [q[k] for k in OPS[q["op"]][2] if k in q]+list(q.get("sources", []))+list(q.get("limits", []))


def upstream(rows, name):
    found, wait = set(), [name]
    while wait:
        k = wait.pop()
        if k not in found:
            found.add(k)
            wait += refs(rows[k])
    return found


def users(doc, name):
    return [q["id"] for q in doc["operations"] if name in refs(q)]


def _relink(q, old, new):
    for k in OPS[q["op"]][2]:
        if q.get(k) == old:
            q[k] = new
    for key in ("sources","boundary","limits"):
        if key in q:
            q[key] = [new if x == old else x for x in q[key]]


def _key(name):
    return unicodedata.normalize("NFKC", name).casefold()


def fresh(doc, op):
    used = {_key(q["id"]) for q in doc["operations"]}
    n = 1
    while _key(f"{op}{n}") in used:
        n += 1
    return f"{op}{n}"


def nice(x):
    """1・2・5 刻みの切りのよい値（x 以下）。"""
    x = max(float(x), 1e-3)
    base = 10.**np.floor(np.log10(x)+1e-12)
    v = base*max(k for k in (1, 2, 5) if k*base <= x*(1+1e-9))
    return round(float(v), 6)


def _scene(doc, bounds):
    """出力の外形 mm。形がまだ無ければ None。"""
    boxes = [bounds[o["id"]] for o in doc["outputs"] if bounds and o["id"] in bounds]
    if not boxes:
        return None
    b = np.array(boxes, float)
    return np.array([b[:, 0].min(0), b[:, 1].max(0)])


def _flat_axis(points):
    """点の並びがいちばん薄い向き。曲線・曲面を押し出す初期の向きに使う。"""
    return int(np.argmin(np.ptp(np.reshape(points, (-1, 3)), axis=0)))


def _free_spot(doc, rows, source, lo, hi, r):
    """平板の上で、前にあけた穴から離れた場所。中央に近い方を選ぶ。"""
    from .hole_pattern import centers
    known = []
    for k in upstream(rows,source):
        q = rows[k]
        if q["op"] == "hole":
            known.append((q["center"],q["radius"]))
        elif q["op"] in ("hole_pattern", "hole_grid"):
            known.extend((xy,q["radius"]) for xy in centers(q))
    scale = 1 if doc["unit"] == "mm" else 1000
    mid = (lo+hi)[:2]/2
    grid = [mid+np.array([x, y])*(hi-lo)[:2] for x in (0, -.25, .25, -.35, .35) for y in (0, -.25, .25)]
    def room(p):
        return min((np.hypot(*(p-np.array(xy)*scale))-radius*scale for xy,radius in known), default=np.inf)
    good = [p for p in grid if room(p) > 1.5*r]
    return min(good, key=lambda p: np.hypot(*(p-mid))) if good else max(grid, key=room)


def knot_midpoint(knots):
    """最も広い区間の内点。ノットは設計の長さの丸めから除く。"""
    spans = np.unique(knots)
    k = int(np.diff(spans).argmax())
    return float(spans[k:k+2].mean())


def _values(doc, op, source, bounds, values):
    """初めの寸法 mm。今ある形の大きさに合わせる。"""
    rows = {q["id"]: q for q in doc["operations"]}
    scene = _scene(doc, bounds)
    lo, hi = scene if scene is not None else (np.zeros(3), np.zeros(3))
    u = nice((hi-lo).max()*.25) if scene is not None else 20.
    if op in NEW:
        # 今ある形と重ならない、+X の隣へ置く。
        at = np.array([hi[0]+u*.5, (lo[1]+hi[1])/2, lo[2]]) if scene is not None else np.zeros(3)
        side = at+[0, -u/2, 0]
        if op == "box":
            return dict(size=[u, u, u/2], at=side)
        if op == "cylinder":
            return dict(radius=u/2, height=u, at=at+[u/2, 0, 0])
        if op == "prism":
            return dict(profile=[[0, 0], [u, 0], [u, u], [0, u], [0, 0]], height=u/2, at=side)
        if op == "revolve":
            return dict(profile=[[0, 0], [u/2, 0], [u*.4, u], [0, u], [0, 0]], degrees=360, at=at+[u/2, 0, 0])
        if op == "loft":
            c = at+[u/2, 0, 0]
            return dict(sections=[dict(at=c, radius=u*.5), dict(at=c+[0, 0, u*.6], radius=u*.3),
                                  dict(at=c+[0, 0, u*1.2], radius=u*.35)])
        arch = np.array([[0, 0, 0], [u/2, 0, u], [u, 0, 0]])+side
        if op == "curve":
            return dict(points=arch, degree=2, knots=[0, 0, 0, 1, 1, 1])
        return dict(points=np.stack([arch, arch+[0, u, 0]], 1), degree_u=2, degree_v=1, knots_u=[0, 0, 0, 1, 1, 1],
                    knots_v=[0, 0, 1, 1])
    if bounds and source in bounds:
        lo, hi = np.array(bounds[source], float)
    thin = nice(max((hi-lo).min(), 0)*.1) if (hi-lo).min() > 0 else nice(u*.1)
    base = source
    while rows[base]["op"] == "trim":               # トリムした面の形は、元の曲面が持っている
        base = rows[base]["source"]
    s = values.get(base)
    if op == "fillet":
        return dict(radius=thin)
    if op == "chamfer":
        return dict(width=thin)
    if op == "shell":
        return dict(thickness=thin)
    if op == "wall_check":
        return dict(minimum=thin)
    if op == "thicken":
        return dict(thickness=nice(u*.1))
    if op == "hole":
        r = nice((hi-lo)[:2].min()*.1)
        return dict(center=_free_spot(doc, rows, source, lo, hi, r), radius=r, color="#dd944c")
    if op == "hole_pattern":
        width = (hi-lo)[:2].min() if bounds and source in bounds else u
        return dict(center=(lo+hi)[:2]/2, radius=nice(width*.05), pitch_radius=round(width*.35,6),
                    count=6, angle=0, color="#dd944c")
    if op == "hole_grid":
        dx, dy = (hi-lo)[:2] if bounds and source in bounds else (u,u)
        return dict(center=(lo+hi)[:2]/2, radius=nice(min(dx,dy)*.05), columns=3, rows=2,
                    pitch_x=dx*.25, pitch_y=dy*.36, angle=0, color="#dd944c")
    if op == "paint":
        return dict(axis="z", end="max", color="#dd944c")
    if op == "trim":
        (a, b), (c, d) = ((t[0]+(t[-1]-t[0])*k for k in (.1, .9)) for t in (s.u.t, s.v.t))
        return dict(outer=[[a, c], [b, c], [b, d], [a, d], [a, c]])
    points = m_to_mm(s.h[..., :3]/s.h[..., 3:]) if s is not None else np.zeros((1, 3))
    if op in ("extrude_solid", "extrude_surface"):
        push = np.zeros(3)
        k = _flat_axis(points)
        push[k] = nice(u*.2) if op == "extrude_solid" else u
        if op == "extrude_solid":                       # 面の向きと逆へ押し出すと、体積が負になる
            a, b = ((t[0]+t[-1])/2 for t in (s.u.t, s.v.t))
            _, du, dv = s.evaluate(a, b)
            if np.cross(du, dv)[k] < 0:
                push = -push
        return dict(vector=push)
    if op == "revolve_surface":
        return dict(degrees=360)
    if op == "sweep":
        return dict(radius=nice(max(np.ptp(points, axis=0).max(), 1e-3)*.08))
    if op == "edit":
        i = len(points)//2
        return dict(index=i, point=points[i], weight=float(s.h[i, 3]))
    if op == "edit_surface":
        i, j = (n//2 for n in points.shape[:2])
        return dict(index=[i, j], point=points[i, j], weight=float(s.h[i, j, 3]))
    if op in ("insert", "split", "insert_surface", "split_surface"):
        face = op.endswith("_surface")
        initial = dict(axis="u") if face else {}
        initial["t"] = knot_midpoint(s.u.t if face else s.knots)
        if op.startswith("split"):
            initial["side"] = "left"
        return initial
    return {}


LENGTH = {"minimum", "size", "at", "radius", "pitch_radius", "pitch_x", "pitch_y", "height", "thickness", "width", "center", "vector", "point", "points", "profile"}


def _plain(x, unit, length=False):
    """mm の配列 → 設計の単位のJSON値。"""
    if isinstance(x, dict):
        return {k: v if k == "t" else _plain(v, unit, k in LENGTH) for k, v in x.items()}
    if isinstance(x, list) and any(isinstance(v, dict) for v in x):
        return [_plain(v, unit) for v in x]
    if isinstance(x, (str, bool)) or x is None:
        return x
    a = np.asarray(x, float)
    a = np.round(mm_to_m(a) if length and unit == "m" else a, 9)+0.
    whole = lambda v: [whole(k) for k in v] if isinstance(v, list) else int(v) if v == int(v) else v
    return whole(a.tolist())


def choices(doc, name):
    """選んだ操作へ足せる物。後ろへ足す物と、2つを合わせる物（相手の候補つき）。"""
    rows = {q["id"]: q for q in doc["operations"]}
    if name not in rows:
        return [], {}
    k = kind(rows[name])
    single = [op for op in AFTER if (takes(op) == k or (op=="thicken" and k=="shell")) and
              not (rows[name]["op"] == "trim" and op in (
                  "trim", "edit_surface", "insert_surface", "split_surface"))]
    pairs = {}
    shown = {o["id"] for o in doc["outputs"]}
    for op in ("union", "difference", "intersection", "join_surface", "sew"):
        if takes(op) != k:
            continue
        # 同じ系列（元と、それを加工した物）どうしは合わせない
        able = [n for n, q in rows.items() if kind(q) == k and name not in upstream(rows, n)
                and n not in upstream(rows, name)
                and not (op == "join_surface" and "trim" in (q["op"], rows[name]["op"]))]
        # 画面に出ている部品を先に
        able.sort(key=lambda n: n not in shown)
        if able:
            pairs[op] = able
    return single, pairs


def add(doc, op, source=None, other=None, name=None, bounds=None, values=None):
    """操作を足した設計と、付けたIDを返す。bounds は操作ごとの外形 mm。"""
    if op not in OPS:
        raise ValueError(f"未知の操作です {op}")
    if op not in NEW and op not in AFTER and op not in PAIRS:
        raise ValueError(f"{op} は初めの値を決められません。JSONで足してください")
    doc = deepcopy(doc)
    rows = {q["id"]: q for q in doc["operations"]}
    name = name or fresh(doc, op)
    if _key(name) in {_key(k) for k in rows}:
        raise ValueError(f"同じIDがあります {name}")
    q = dict(id=name, op=op)
    if op in NEW:
        q.update(_plain(_values(doc, op, None, bounds, values or {}), doc["unit"]))
        doc["operations"].append(q)
        doc["outputs"].append(dict(id=name, color=COLORS[len(doc["outputs"]) % len(COLORS)]))
        return doc, name
    if source not in rows:
        raise ValueError(f"元の操作を選んでください {source}")
    if kind(rows[source]) != takes(op) and not (op=="thicken" and kind(rows[source])=="shell"):
        raise ValueError(f"{source} には {op} を足せません")
    pair = op in PAIRS
    if pair:
        if other not in rows or kind(rows[other]) != takes(op):
            raise ValueError(f"合わせる相手を選んでください {other}")
        if source in upstream(rows, other) or other in upstream(rows, source):
            raise ValueError(f"{source} と {other} は同じ部品の途中の形です。別の部品を選んでください")
        q.update(dict(sources=[source, other]) if op == "sew" else dict(left=source, right=other))
        if op == "join_surface":
            q.update(order=1, left_edge="u1", right_edge="u0", align=True)
    else:
        q["source"] = source
        q.update(_plain(_values(doc, op, source, bounds, values or {}), doc["unit"]))
    rows[name] = q
    before = upstream(rows, name)
    # 接続した面は「右の面」を作り直した物。左は形が変わらない。
    host = other if op == "join_surface" else source
    if kind(q) == kind(rows[host]):
        for k, p in rows.items():
            if k not in before:
                _relink(p, host, name)
    order = [p["id"] for p in doc["operations"]]
    doc["operations"].insert(max(order.index(r) for r in refs(q))+1, q)
    # 出力。元の部品の名札（色・グループ）を引き継ぐ。曲線だけは元も残す
    shown = [o["id"] for o in doc["outputs"]]
    if host in shown and kind(rows[host]) != "c":
        doc["outputs"][shown.index(host)]["id"] = name
    elif kind(q) != "c" and not users(doc, name):
        doc["outputs"].append(dict(id=name, color=COLORS[len(shown) % len(COLORS)]))
    if pair and op != "join_surface":
        doc["outputs"] = [o for o in doc["outputs"] if o["id"] != other]
    return doc, name


def remove(doc, name):
    """操作を外し、使っていた所を元の操作へつなぎ直す。"""
    doc = deepcopy(doc)
    rows = {q["id"]: q for q in doc["operations"]}
    if name not in rows:
        raise ValueError(f"操作がありません {name}")
    q = rows[name]
    inputs = refs(q)
    used = users(doc, name)
    host = (q["right"] if q["op"] == "join_surface" else inputs[0]) if inputs else None
    if used:
        if host is None or kind(rows[host]) != kind(q):
            raise ValueError(f"{name} は {'・'.join(used)} が使っています。先にそちらを外してください")
        for k in used:
            _relink(rows[k], name, host)
            now = refs(rows[k])
            if len(set(now)) != len(now):
                raise ValueError(f"{name} を外すと、{k} が同じ物どうしの計算になります")
    doc["operations"] = [p for p in doc["operations"] if p["id"] != name]
    shown = [o["id"] for o in doc["outputs"]]
    if name in shown:
        i = shown.index(name)
        back = host and (kind(rows[host]) == kind(q) or not users(doc, host))
        if back and host not in shown and kind(rows[host]) != "c":
            doc["outputs"][i]["id"] = host
        else:
            doc["outputs"].pop(i)
    for other in inputs:
        # 相手だった部品が、どこにも使われず消えたままにならないようにする
        if other != host and kind(rows[other]) != "c" and not users(doc, other) and \
                other not in [o["id"] for o in doc["outputs"]]:
            doc["outputs"].append(dict(id=other, color=COLORS[len(doc["outputs"]) % len(COLORS)]))
    if not doc["outputs"]:
        if not doc["operations"]:
            raise ValueError("最後の1つは外せません")
        doc["outputs"].append(dict(id=host if host else doc["operations"][-1]["id"]))
    return doc


def rename(doc, old, new):
    if old == new:
        return doc
    doc = deepcopy(doc)
    names = [q["id"] for q in doc["operations"]]
    if old not in names:
        raise ValueError(f"操作がありません {old}")
    if _key(new) in {_key(k) for k in names if k != old}:
        raise ValueError(f"同じIDがあります {new}")
    for q in doc["operations"]:
        _relink(q, old, new)
        if q["id"] == old:
            q["id"] = new
    for o in doc["outputs"]:
        if o["id"] == old:
            o["id"] = new
    return doc


def show(doc, name, on, color=None):
    """出力に入れる・外す。色を渡すと部品の色も変える。"""
    doc = deepcopy(doc)
    if name not in [q["id"] for q in doc["operations"]]:
        raise ValueError(f"操作がありません {name}")
    row = next((o for o in doc["outputs"] if o["id"] == name), None)
    if on and row is None:
        row = dict(id=name, color=COLORS[len(doc["outputs"]) % len(COLORS)])
        doc["outputs"].append(row)
    elif not on and row is not None:
        if len(doc["outputs"]) == 1:
            raise ValueError("出力は1つ以上要ります")
        doc["outputs"].remove(row)
    if color is not None:
        if row is None:
            raise ValueError(f"{name} は出力ではありません")
        row["color"] = color
    return doc


def softer(doc, name):
    """足したばかりの寸法が大きすぎたときに、半分にした設計。半分にできない操作は None。"""
    doc = deepcopy(doc)
    q = next(q for q in doc["operations"] if q["id"] == name)
    key = next((k for k in ("radius", "width", "thickness", "minimum") if k in q), None)
    if key is None or q["op"] not in ("fillet", "chamfer", "shell", "thicken", "hole", "hole_pattern", "hole_grid", "sweep", "wall_check"):
        return None
    q[key] = round(q[key]/2, 9)
    return doc


def starter():
    """新しい設計。箱が1つ。"""
    return dict(version=1, unit="mm", operations=[dict(id="body", op="box", size=[40, 30, 10], at=[-20, -15, 0])],
                outputs=[dict(id="body", color=COLORS[0])])
