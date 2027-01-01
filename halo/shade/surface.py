# Copyright (c) 2026 Lida
"""材質グラフ（shade/graph.py）と塗り（paint.py）を、部品の JSON から使う（MT01）。

作品の models/*.json と、背景に置く asset の JSON に書く。書かない部品には何もしない。

    {"name": "樽", "steps": […],
     "materials": [{"graph": "painted_wood", "tile": 0.6, "size": 512, "seed": 3, "set": {"wear_m": {"b": 0.5}}, "ink": 0.6}],
     "paint": {"size": 1024, "ops": [{"op": "bake_edge", "color": "#d8c7a8", "width": 2}, {"op": "decal", "space": "3d", …}]},
     "uv": {"mode": "cylinder"}}

材質の項目
  graph    見本の名前（graph.PRESETS）、.json のファイル（この JSON のある場所から）、またはノードの辞書
  tile     模様1枚の大きさ m（既定 0.5）。3軸の向きから貼るので、部品の大きさが違っても模様の大きさは同じ
  turn     模様を回す角度（度）
  project  "box"（既定）か "uv"。"uv" は部品を展開した面に貼り、repeat [横, 縦] で繰り返す（樽の胴など、ぐるりと続く形）
  size     画像の一辺 64・128・256・512（既定）・1024・2048。512 より小さい画像は、512 で作ってから縮める（細い目地が消えない）。seed は乱数の種
  set      ノードの値の差し替え {"ノードID": {"項目": 値}}
  ほかの Material の項目（color は掛ける色、role・ink・alpha・emit・fuzz・through など）も書ける
塗り paint    操作の一覧か、{"ops", "size"（既定 1024）, "seed"}。単色・graph・布の絵・baked の上へ重ねる。操作は halo/paint.py。
  3D の位置と長さは、この部品の設計の座標（m）。画像 image は、この JSON のある場所から
展開 uv       {"mode": auto|planar|box|cylinder|sphere, "angle", "margin", "axis"}。塗りと project "uv" で使う

粗さ・金属・法線は写実（look.preset "real"）だけに効く。トゥーンに出るのは色だけ。"""
from copy import deepcopy
from dataclasses import fields, replace
import json
from pathlib import Path
import numpy as np
from ..core.geom import Material, Part, lin
from ..core.plane import cross2

OWN = ("graph", "tile", "turn", "project", "repeat", "size", "seed", "set")
FIXED = ("name", "texture", "normal", "orm", "solid", "iris", "vcol", "relief")      # グラフが決める項目
UV = ("mode", "angle", "margin", "axis")
SIZES = (64, 128, 256, 512, 1024, 2048)
FULL = 512                # これより小さい画像は、この大きさで作ってから縮める
_FIELDS = {f.name for f in fields(Part)}
_small = {}               # 縮めた画像。同じ材質を使う部品どうしで1枚を分け合う


# ---- 設計を読む ----------------------------------------------------------------
def _number(q, key, default, lo, hi, where, whole=False):
    v = q.get(key, default)
    if isinstance(v, bool) or not isinstance(v, int if whole else (int, float)) or not lo <= v <= hi:
        raise ValueError(f"{where}: {key} は {lo}〜{hi} の{'整数' if whole else '数'}で書いてください（{v!r}）")
    return v


def _path(folder, name, where):
    if not isinstance(name, str) or not name.strip() or "\0" in name: raise ValueError(f"{where}: ファイルの名前を書いてください（{name!r}）")
    return Path(folder) / name


def _graph(q, folder, where):
    from . import graph as G
    g = q["graph"]
    if isinstance(g, str):
        if g in G.PRESETS: g = G.get_preset(g)
        elif g.lower().endswith(".json"):
            path = _path(folder, g, where)
            try: g = json.loads(path.read_text("utf-8-sig"))
            except (OSError, ValueError) as e: raise ValueError(f"{where}: 材質グラフ {path} を読めません。{e}") from e
        else: raise ValueError(f"{where}: graph {g!r} はありません。使える見本は {'、'.join(G.PRESETS)}。自作は .json のファイルか、ノードの辞書で書いてください")
    if not isinstance(g, dict): raise ValueError(f"{where}: graph は、見本の名前・.json・ノードの辞書のどれかです")
    g, put = deepcopy(g), q.get("set", {})
    if not isinstance(put, dict) or not all(isinstance(v, dict) for v in put.values()): raise ValueError(f"{where}: set は {{\"ノードID\": {{\"項目\": 値}}}} の形で書いてください")
    nodes = {n.get("id"): n for n in g.get("nodes", ()) if isinstance(n, dict)}
    for k, v in put.items():
        if k not in nodes: raise ValueError(f"{where}: set のノード {k} がありません（あるのは {'、'.join(map(str, nodes))}）")
        nodes[k].update(deepcopy(v))
    return g


def _fit(m, size):
    """size より大きい画像を、平均して縮める。色は光の量で平均し、法線は長さをそろえ直す"""
    from ..paint import linear_to_srgb, srgb_to_linear
    if m.texture.shape[0] == size: return m
    key = id(m.texture), size
    if key not in _small:
        byte = lambda x: np.clip(np.rint(x * 255), 0, 255).astype(np.uint8); r = m.texture.shape[0] / size
        t, n, o = (np.asarray(x, np.float32) / 255 for x in (m.texture, m.normal, m.orm)); n = _shrink(n, r) * 2 - 1
        while len(_small) >= 32: _small.pop(next(iter(_small)))
        _small[key] = m.texture, byte(linear_to_srgb(_shrink(srgb_to_linear(t), r))), byte(n / np.maximum(np.linalg.norm(n, axis=2, keepdims=True), 1e-9) * .5 + .5), byte(_shrink(o, r))
    _, m.texture, m.normal, m.orm = _small[key]
    return m


def material(name, q, folder=".", person=False):
    """{"graph": …} の材質。貼り方は _graph に控え、部品ができた後に finish が貼る"""
    from . import graph as G
    where = f"材質 {name}"; own = {k: q[k] for k in OWN if k in q}; rest = {k: v for k, v in q.items() if k not in OWN}
    known = {f.name for f in fields(Material)} - set(FIXED); bad = set(rest) - known
    if bad: raise ValueError(f"{where}: graph と一緒には書けない項目 {'、'.join(sorted(bad))}（使えるのは {'、'.join([*OWN, *sorted(known)])}）")
    project = own.get("project", "box")
    if project not in ("box", "uv"): raise ValueError(f"{where}: project は box か uv です（{project!r}）")
    wrong = {"box": ("repeat",), "uv": ("tile",)}[project]
    if any(k in own for k in wrong): raise ValueError(f"{where}: project \"{project}\" では {wrong[0]} を使いません（{'tile' if project == 'box' else 'repeat'} で書いてください）")
    n = own.get("repeat", [1, 1])
    if not isinstance(n, (list, tuple)) or len(n) != 2: raise ValueError(f"{where}: repeat は [横, 縦] です")
    n = [_number({"repeat": v}, "repeat", 1, .01, 1000, where) for v in n]
    how = dict(project=project, tile=_number(own, "tile", .5, .001, 1000, where), turn=_number(own, "turn", 0, -360, 360, where), repeat=n)
    size, seed = own.get("size", FULL), _number(own, "seed", 0, 0, 999999, where, True)
    if type(size) is not int or size not in SIZES: raise ValueError(f"{where}: size は {'・'.join(map(str, SIZES))} のどれかです（{size!r}）")
    g = _graph(own, folder, where)
    try: m = _fit(G.compile_material(g, size=max(size, FULL), name=name, seed=seed), size)
    except (ValueError, KeyError, TypeError) as e: raise ValueError(f"{where}: {e}") from e
    if person and "role" not in rest and m.role == "world": m.role = "cloth"; m.world = False      # 服や小物に、背景の霞を掛けない
    for k, v in rest.items(): setattr(m, k, lin(v) if k == "color" and isinstance(v, str) else v)
    m._graph = dict(how, image=m.texture)
    return m


def _images(ops):
    for o in ops if isinstance(ops, (list, tuple)) else ():
        if isinstance(o, dict):
            if isinstance(o.get("image"), str): yield o
            yield from _images(o.get("ops"))


def _ops(p, folder):
    """塗りの指定 → (操作の一覧, 画像の一辺, 種)"""
    from .. import paint
    q = p["paint"]; q = {"ops": q} if isinstance(q, list) else q; where = f"{p['name']}: paint"
    if not isinstance(q, dict) or set(q) - {"ops", "size", "seed"} or not q.get("ops"): raise ValueError(f"{where} は、操作の一覧か {{\"ops\": […], \"size\", \"seed\"}} で書いてください")
    ops = deepcopy(q["ops"])
    for o in _images(ops): o["image"] = str(_path(folder, o["image"], where))
    try: paint.validate_ops(ops)
    except ValueError as e: raise ValueError(f"{where}: {e}") from e
    return ops, _number(q, "size", 1024, 32, 4096, where, True), _number(q, "seed", 0, 0, 999999, where, True)


def files(model, folder):
    """この設計が読むファイル。差し替えたときに、保存してある場面を組み直すため。書き方の誤りは組むときに知らせる"""
    here = Path(__file__).parent; out = []; used = False
    for p in model["parts"]:
        L = p.get("materials") or [p.get("material", {})]
        for m in L:
            if "graph" in m:
                used = True
                if isinstance(m["graph"], str) and m["graph"].lower().endswith(".json"): out.append(Path(folder) / m["graph"])
        if "paint" in p:
            used = True; q = p["paint"]
            out.extend(Path(folder) / o["image"] for o in _images(q.get("ops") if isinstance(q, dict) else q))
    return [here / "surface.py", here / "graph.py", here / "weathering.py",
            here.parent / "paint.py", here.parent / "uv.py", *out] if used else []


# ---- 貼る ----------------------------------------------------------------------
def _split(part, corner, island):
    """面の角ごとの UV で点を分ける。uv.py が知らない部品の持ち物（nkeys など）も引き継ぐ"""
    from ..uv import _split_part_by_corner_uv
    n = len(part.V); mark = np.repeat(np.arange(n, dtype=float)[:, None], 3, 1)
    o = _split_part_by_corner_uv(replace(part, keys={**part.keys, "#src": mark}), corner, island)
    src = np.rint(o.keys.pop("#src")[:, 0]).astype(int)
    if part.nkeys:
        for k, (i, d) in part.nkeys.items(): full = np.zeros((n, 3)); full[i] = d; at = np.flatnonzero(np.isin(src, i)); o.nkeys[k] = (at, full[src[at]])
    for k, v in vars(part).items():
        if k not in _FIELDS: setattr(o, k, v[src] if isinstance(v, np.ndarray) and len(v) == n and n != len(part.T) else v)
    return o


def _box(part, tri, how):
    """3軸のうち、面がいちばん向いている向きから貼る。1枚が tile m"""
    a, b, c = part.V[part.T[tri]].transpose(1, 0, 2); n = np.cross(b - a, c - a); axis = np.abs(n).argmax(1); back = n[np.arange(len(n)), axis] < 0
    X = part.V[part.T[tri]]; uv = np.empty((len(X), 3, 2))
    for k, (u, up) in enumerate(((1, 2), (0, 2), (0, 1))):
        q = axis == k; s = np.where(back[q] ^ (k == 1), -1., 1.); uv[q] = np.stack([X[q][:, :, u] * s[:, None], -X[q][:, :, up]], 2)
    return uv / how["tile"], 2 * axis + back


def _corners(part, sheet):
    """面の角ごとの UV と、貼る向きの組。グラフの面だけ決め、ほかは今の UV のまま"""
    uv = np.zeros((len(part.T), 3, 2)) if part.uv is None else np.asarray(part.uv, float)[part.T]; island = np.full(len(part.T), -1)
    for i, m in enumerate(part.mats):
        how = getattr(m, "_graph", None); tri = part.mat == i
        if how is None or not tri.any(): continue
        if how["project"] == "box": q, k = _box(part, tri, how)
        else: o = sheet(); q, k = o.uv[o.T[tri]] * how["repeat"], np.zeros(tri.sum(), int)
        if how["turn"]: t = np.radians(how["turn"]); q = q @ np.array([[np.cos(t), np.sin(t)], [-np.sin(t), np.cos(t)]])
        uv[tri] = q; island[tri] = 6 * i + k
    return uv, island


def _look_up(img, uv):
    """繰り返す画像を、なめらかに読む（uv は左上が 0,0）"""
    h, w = img.shape[:2]; x, y = uv[:, 0] * w - .5, uv[:, 1] * h - .5; i, j = np.floor(x).astype(int), np.floor(y).astype(int); a, b = (x - i)[:, None], (y - j)[:, None]
    g = lambda p, q: img[q % h, p % w]
    return (g(i, j) * (1 - a) + g(i + 1, j) * a) * (1 - b) + (g(i, j + 1) * (1 - a) + g(i + 1, j + 1) * a) * b


def _shrink(img, ratio):
    """塗りの画像より細かい模様は、先に平均して縮める（そのまま拾うと、ざらつく）"""
    while ratio >= 1.5 and min(img.shape[:2]) >= 4 and not any(s % 2 for s in img.shape[:2]): img = (img[::2, ::2] + img[1::2, ::2] + img[::2, 1::2] + img[1::2, 1::2]) / 4; ratio /= 2
    return img


def _slopes(X, uv):
    """面ごとの、UV の2方向への傾き（面の中の2軸で）。描画の mapped と同じく、大きい方で長さをそろえる"""
    a, b = X[:, 1] - X[:, 0], X[:, 2] - X[:, 0]; e = a / np.maximum(np.linalg.norm(a, axis=1, keepdims=True), 1e-20); f = b - e * (b * e).sum(1, keepdims=True); f /= np.maximum(np.linalg.norm(f, axis=1, keepdims=True), 1e-20)
    E = np.stack([np.stack([(a * e).sum(1), (a * f).sum(1)], 1), np.stack([(b * e).sum(1), (b * f).sum(1)], 1)], 1)      # 辺 → 面の中の座標
    d = np.linalg.det(E); ok = np.abs(d) > 1e-20; E[~ok] = np.eye(2)
    g = np.linalg.solve(E, np.stack([uv[:, 1] - uv[:, 0], uv[:, 2] - uv[:, 0]], 1)); g[~ok] = np.eye(2)      # g[:, :, 0] が u の傾き
    return g / np.maximum(np.linalg.norm(g, axis=1).max(1), 1e-20)[:, None, None]


def _painted(part, corner, sheet, ops, size, seed, name):
    """今の見た目（単色・グラフ・布の絵）を1枚の画像へ写し、その上へ塗る"""
    from .. import paint
    from ..core.render import REAL
    o = sheet(); c = paint.Canvas(o, size=size, seed=seed); at = np.nonzero(c.valid); tri = c.tri_map[at]; bary = c.bary_map[at].astype(float)
    uv = (corner[tri] * bary[:, :, None]).sum(1); bump = np.zeros((size, size, 3), np.float32); bump[:, :, 2] = 1; clear = np.ones((size, size), np.float32); rough = {}
    area = lambda q: np.abs(cross2(q[:, 1] - q[:, 0], q[:, 2] - q[:, 0])); sheet_uv = o.uv[o.T]
    for i, m in enumerate(part.mats):
        s = part.mat[tri] == i
        if not s.any(): continue
        if m.solid is not None or m.iris is not None: raise ValueError(f"{name}: paint は、solid・iris の材質（{m.name}）の上には塗れません。graph か単色にしてください")
        put = tuple(x[s] for x in at); T = part.mat == i; r, k = area(corner[T]).sum(), area(sheet_uv[T]).sum(); ratio = lambda img: np.sqrt(r / max(k, 1e-20)) * img.shape[0] / size
        read = lambda img, f=lambda x: x: _look_up(_shrink(f(np.asarray(img, np.float32) / 255), ratio(img)), uv[s])
        col = np.ones(3) if m.texture is None else read(m.texture[:, :, :3], paint.srgb_to_linear); c.color[put] = col * np.asarray(m.color[:3], float)
        if m.texture is not None and m.texture.shape[2] == 4: clear[put] = read(m.texture[:, :, 3:])[:, 0]
        ro, mt = (REAL[m.role][k] if v is None else v for k, v in enumerate((m.rough, m.metal))); orm = np.ones(3) if m.orm is None else read(m.orm)
        orm = np.broadcast_to(orm, (s.sum(), 3)); c.ao[put], c.rough[put], c.metal[put] = orm[:, 0], np.clip(orm[:, 1] * ro, 0, 1), np.clip(orm[:, 2] * mt, 0, 1)
        if m.normal is not None:      # 模様の向きと、塗りの画像の向きは違うので、面ごとに回して写す
            t = read(m.normal[:, :, :3]) * 2 - 1; X = part.V[part.T[T]]; J = np.zeros((len(part.T), 2, 2)); J[T] = np.linalg.pinv(_slopes(X, sheet_uv[T])) @ _slopes(X, corner[T])
            xy = np.einsum("nij,nj->ni", J[tri[s]], t[:, :2] * [1, -1]) * [1, -1]; t = np.concatenate([xy, t[:, 2:]], 1); bump[put] = t / np.maximum(np.linalg.norm(t, axis=1, keepdims=True), 1e-9)
    try: c.apply(ops)
    except (ValueError, OSError) as e: raise ValueError(f"{name}: paint: {e}") from e
    col, orm = c.color_image(), c.orm_image(); byte = lambda x: np.clip(np.rint(x * 255), 0, 255).astype(np.uint8); nrm = byte(c._dilate(bump) * .5 + .5); a = byte(c._dilate(clear))
    o.mats = [replace(m, color=(1., 1., 1.), texture=np.dstack([col, a]) if m.texture is not None and m.texture.shape[2] == 4 else col, orm=orm, normal=None if m.normal is None else nrm, rough=1., metal=1.) for m in o.mats]
    return o


def finish(part, p, folder="."):
    """組み上がった部品へ、材質グラフと塗りを貼る。どちらも書いていなければ、受け取った部品をそのまま返す"""
    L = p.get("materials") or [p.get("material", {})]; want = any("graph" in m for m in L); name = p["name"]
    if not want and "paint" not in p:
        if "uv" in p: raise ValueError(f"{name}: uv は、graph か paint と一緒に書いてください")
        return part
    used = np.unique(part.mat); mats = []
    for i, m in enumerate(part.mats):      # 布の絵などで画像が替わった材質には貼らない
        how = getattr(m, "_graph", None)
        if how is not None and m.texture is not how["image"]:
            if i in used: raise ValueError(f"{name}: この部品は自分の絵を持つので、graph を使えません（{m.name}）。塗りの paint は使えます")
            m = replace(m)
        mats.append(m)
    part.mats = mats
    if want and not any(hasattr(m, "_graph") for m in mats): raise ValueError(f"{name}: この種類の部品では graph を使えません")
    q = p.get("uv", {})
    if not isinstance(q, dict) or set(q) - set(UV): raise ValueError(f"{name}: uv に書けるのは {'、'.join(UV)} です")
    from ..uv import unwrap
    kept = []

    def sheet():
        if not kept:
            clean = replace(part, uv=None); at = unwrap(clean, **q)
            kept.append(_split(part, at.uv[at.T], np.zeros(len(part.T), int)))
        return kept[0]
    corner, island = _corners(part, sheet)
    if "paint" in p: o = _painted(part, corner, sheet, *_ops(p, folder), name)
    else: o = _split(part, corner, island)
    for m in o.mats: m.__dict__.pop("_graph", None)
    return o
