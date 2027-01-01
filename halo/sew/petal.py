# Copyright (c) 2026 Lida
"""花びらの布。腕・脚・首など、軸のまわりに置く布片を1枚ずつ持つ。作品の models/*.json の部品に steps の代わりに petals を書く。

{"name": "腕の花びら", "materials": [表, 裏], "petals": {
  "axis": ["UpperArm.L", "Hand.L"]     軸の始まりと終わりの骨（または点2つ）
  "on": ["体"]                          この面からの浮きで置く
  "arm_fold": 35                       上腕を上げるとき、軸からこの半径（mm）を超えた外側の布をたわませる。省略で無効
  "list": [{"at": 45, "from": 0.145, "to": [45, 0.290], "half": 52, "out": 60, …}, …]
  "line": {"color": "#c2c5e4", "at": 0.82, "width": 0.05}    縁の内側の線（半分の幅に対する割合）
  "both": true, "thick": 1.8, "paint": {"tip": "#ffffff", "root": "#d5d7ec", "lining": "#c3c6e6", "crease": "#dfe0f0"}}}      paint に {"brush": {…}, "lining": 色} と書くと、筆で描いた絵を貼る（brush.py の leaves）

花びら（角度は度、from・to の位置は軸の始まりからの m、ほかは mm）
  at       根元の真ん中の角度。0 前・90 上（下ろした腕の外側）・180 後ろ・-90 下（内側）
  from・to 根元の位置と、先の [角度, 位置]。先が手前なら上向きの花びらになる
  half     半分の幅（度）。広い花びらは、根元が筒のように腕を包む
  shape    lotus 蓮（ふくらんで、先がとがる）・leaf 葉（根元が広く、すっと細る）・drop 根元からすぐ細る。または [[割合, 幅], …]
  tip      先の太さ（幅に対する割合。小さいほど鋭い）
  gap      面からの浮き    out 先の張り出し    when 張り出しの始まる速さ（大きいほど先だけ反る）    cup 真ん中のふくらみ    fold 真ん中の筋の高さ
直し（sew.json）は {"part", "op": "petal", "at": 番号, "set": {…}, "add": {…}}。番号は 1 から。"""
import numpy as np
from ..core.geom import lin, unit
SHAPES = dict(lotus=[[0, .62], [.22, .90], [.45, 1.], [.70, .80], [.88, .40], [1, 0]], leaf=[[0, 1.], [.25, .98], [.5, .84], [.75, .50], [.9, .22], [1, 0]], drop=[[0, 1.], [.3, .80], [.6, .46], [.85, .17], [1, 0]])
ONE = dict(tip=.035, half=30., shape="lotus", gap=6., out=10., when=1.7, cup=4., fold=0., skew=0.)
KEYS = {"axis", "on", "list", "line", "both", "thick", "rows", "cols", "paint", "arm_fold"}


class Around:
    """軸のまわりの面の座標。(角度, 軸の上の位置 m, 浮き m) → 点"""
    def __init__(s, axis, on, against):
        from ..poly import _surface
        at = lambda x: np.asarray(against["at"][x] if isinstance(x, str) else x, float); s.a, b = at(axis[0]), at(axis[1]); s.x = unit(b - s.a); s.f = unit(np.array([1., 0, 0]) - s.x * s.x[0]); s.u = np.cross(s.x, s.f); s.u = s.u if s.u[2] > 0 else -s.u
        y = min(abs(s.a[1]), abs(b[1])) * .95; s.far = min(.16, y) if y > .03 else .16      # 脚のように反対側が近い所は、向かいの脚を拾わない
        t = _surface(against, on); s.A, s.Z = np.linspace(-180, 180, 73), np.linspace(-.05, float(np.linalg.norm(b - s.a)) + .1, 121); A, Z = np.meshgrid(s.A, s.Z); D = s.dir(A); h = t.ray((s.a + s.x * Z[..., None] + D * s.far).reshape(-1, 3), -D.reshape(-1, 3), s.far)[0].reshape(A.shape); r = np.where(np.isfinite(h), s.far - h, np.nan)
        from scipy.ndimage import gaussian_filter
        ok = np.isfinite(r); w = gaussian_filter(ok.astype(float), (1.2, 1.5), mode=("nearest", "wrap")); s.R = np.where(w > .05, gaussian_filter(np.where(ok, r, 0), (1.2, 1.5), mode=("nearest", "wrap")) / np.maximum(w, 1e-6), .045)

    def dir(s, a): a = np.radians(a)[..., None]; return np.cos(a) * s.f + np.sin(a) * s.u

    def __call__(s, a, z, h):
        from scipy.ndimage import map_coordinates
        a, z, h = np.broadcast_arrays(a, z, h); r = map_coordinates(s.R, [(z - s.Z[0]) / (s.Z[1] - s.Z[0]), ((a + 180) % 360) / 5], order=1, mode="nearest"); return s.a + s.x * z[..., None] + s.dir(a) * (r + h)[..., None]


def blade(g, f, rows, us):
    """花びら1枚の点の格子 (段, 列, 3)"""
    from scipy.interpolate import PchipInterpolator
    K = np.array(SHAPES[f["shape"]] if isinstance(f["shape"], str) else f["shape"], float); t = np.linspace(0, 1, rows + 1) ** .9; w = PchipInterpolator(*K.T)(t); w[-1] = f["tip"]; t = t[:, None]; u = us[None]; a1, z1 = f["to"]; z0 = f["from"]; w = w[:, None]
    z = z0 + (z1 - z0) * t; a = f["at"] + (a1 - f["at"]) * t + f["half"] * w * (u + f["skew"] * t * (1 - u * u)); side = 1 - (np.abs(u) * w) ** 2 * .35; h = f["gap"] + f["out"] * t ** f["when"] * side + f["cup"] * (1 - u * u) * np.sin(np.pi * np.clip(t * 1.05, 0, 1)) + f["fold"] * np.exp(-(u / .16) ** 2) * np.sin(np.pi * t); return g(a, z, h / 1000)


def make(d, mats, against, ops=()):
    from . import cloth
    name, q = d["name"], d["petals"]; bad = set(q) - KEYS
    if bad: raise ValueError(f"{name}: petals: 知らない項目 {'、'.join(sorted(bad))}（使えるのは {'・'.join(sorted(KEYS))}）")
    L = [dict(ONE, **f) for f in q["list"]]
    for o in ops:
        if o["op"] != "petal": raise ValueError(f"sew.json {name}: 花びらに使えるのは petal だけです（{o['op']}）")
        if not 1 <= o["at"] <= len(L): raise ValueError(f"sew.json {name}: 花びら {o['at']} がありません（1〜{len(L)}）")
        f = L[o["at"] - 1]; f.update(o.get("set", {})); [f.__setitem__(k, f[k] + v) for k, v in o.get("add", {}).items()]
    for i, f in enumerate(L):
        e = {"at", "from", "to", *ONE}; x = set(f) - e
        if x or not {"at", "from", "to"} <= set(f): raise ValueError(f"{name}: 花びら {i + 1}: 項目を直してください（{'、'.join(sorted(x)) or 'at・from・to が要ります'}。使えるのは {'・'.join(sorted(e))}）")
        if isinstance(f["shape"], str) and f["shape"] not in SHAPES: raise ValueError(f"{name}: 花びら {i + 1}: shape {f['shape']!r} はありません（使えるのは {'・'.join(SHAPES)}）")
    g = Around(q["axis"], q["on"], against); us = np.linspace(-1, 1, int(q.get("cols", 12)) + 1); l = q.get("line")
    if l: c, w = l.get("at", .82), l.get("width", .05); k = np.array([c - .04, c, c + w, c + w + .04]); us = np.unique(np.r_[us[(np.abs(np.abs(us) - c - w / 2) > w / 2 + .07)], k, -k].round(5))      # 色の変わり目の面を細くしすぎると、遠くから見たとき色の補間が行き過ぎて濃い点になる
    rows = int(q.get("rows", 16)); P, own, U, Ts, Gs = [], [], [], [], []
    for i, f in enumerate(L):
        G = blade(g, f, rows, us); Gs.append((G, us)); up = f["to"][1] < f["from"]; flip = np.linalg.det(np.array([g.x, g.f, g.u])) > 0; G = G[:, ::-1] if up != flip else G; p = cloth.sheet(name, G, mats, q.get("thick", 1.8) / 1000); P.append(p); own.append(np.full(len(p.V), i)); u = us[::-1] if up != flip else us; U.append(np.tile(u, rows + 1)[p.index]); Ts.append(np.repeat(np.linspace(0, 1, rows + 1), len(us))[p.index])
    p = join(name, P, mats); own, U, t = np.concatenate(own), np.concatenate(U), np.concatenate(Ts); k = q.get("paint", {}); c = lin(k.get("root", "#d5d7ec")) + (lin(k.get("tip", "#ffffff")) - lin(k.get("root", "#d5d7ec"))) * (np.clip(t * 1.7, 0, 1) ** .8)[:, None]
    if k.get("crease"): w = np.exp(-(U / .10) ** 2) * np.clip(np.sin(np.pi * t), 0, 1) * .8; c = c * (1 - w[:, None]) + lin(k["crease"]) * w[:, None]
    c = np.where(p.back[:, None], lin(k.get("lining", "#c3c6e6")), c)
    if l: x = np.abs(U); on = (x > l.get("at", .82) - .002) & (x < l.get("at", .82) + l.get("width", .05) + .002) & (t > .04); c = np.where(on[:, None], lin(l["color"]), c)
    if k.get("brush"):
        from . import brush
        a, uv = brush.leaves(Gs, k["brush"]); p.uv = np.zeros((len(p.V), 2)); c = np.where(p.back[:, None], c, 1.)
        for i in range(len(L)): m = own == i; p.uv[m] = uv(i, U[m], t[m])
        uvs = p.uv
    p.col = c; p.petals = L; p.own = own; both = q.get("both")
    for m in p.mats: m.vcol, m.color = True, (1, 1, 1)
    if k.get("brush"): p.mats[0].texture = a
    if both: o = cloth.twin(p); o.col, o.petals, o.own = np.r_[c, c], L, np.r_[own, own]; p = o
    p.both = bool(both); p.grid = None
    if "arm_fold" in q:
        radius = q["arm_fold"]
        if (q["axis"][0] not in ("UpperArm.L", "UpperArm.R") or isinstance(radius, bool)
                or not isinstance(radius, (int, float)) or not np.isfinite(radius) or radius <= 0):
            raise ValueError(f"{name}: arm_fold は上腕用です。軸の始まりを UpperArm.L か UpperArm.R にし、半径を正の mm で指定してください")
        p.arm_fold = radius / 1000
    if k.get("brush"): p.uv = np.tile(uvs, (2, 1)) if both else uvs
    return p


def trim_weights(part, radius):
    """複数の花びらをまたぐ飾り。最近面が切り替わる所で腕のひねりが急変しないようにする。"""
    from scipy.spatial import cKDTree
    # 同じ飾りの厚み程度でならす。密な細工でも近傍の点数を制限する。
    width = radius / 16
    distance, index = cKDTree(part.V).query(part.V, min(48, len(part.V)))
    weight = np.exp(-.5 * (distance / width) ** 2)
    weight[distance > 3 * width] = 0
    weight /= weight.sum(axis=1, keepdims=True)
    return {bone: (values[index] * weight).sum(axis=1) for bone, values in part.W.items()}


def fold_arm(base, part, radius):
    """腕を上げたときだけ、張り出す布とその上の飾りを同じ場所で同じだけ押す。"""
    from ..body import turn
    rig = base.rig
    changed = False
    for side, sign in (("L", 1), ("R", -1)):
        mask = sign * part.V[:, 1] > 0
        if not mask.any(): continue
        a, b = (rig.H[rig.i[f"{bone}.{side}"]] for bone in ("UpperArm", "Forearm"))
        axis = unit(b - a)
        x = part.V[mask] - a
        radial = x - (x @ axis)[:, None] * axis
        r = np.linalg.norm(radial, axis=1)
        excess = np.maximum(0., r - radius)
        # 腕の内側を避け、根元で変位と傾きを0にする。張り出しの大きな花冠でも
        # 先端の表裏がつぶれないよう、移動量を半径より小さく抑える。
        t = np.clip(radial[:, 2] / radius + 1 / 7, 0., 1.)
        push = .88 * excess ** 2 / (excess + radius / 4)
        push /= (1 + (excess / radius) ** 4) ** .25
        push *= t * t * (3 - 2 * t)
        if not push.any(): continue
        delta = np.zeros_like(part.V, dtype=np.float32)
        delta[mask] = -unit(radial) * push[:, None]
        for pose, scale in (("arm_up45", 1.), ("arm_up100", 1.), ("arm_fwd95", .55)):
            key = f"Pose.{pose}.{side}"
            part.keys[key] = part.keys.get(key, 0.) + delta * scale
        changed = True
    if changed: turn.set(base, part=part)


def join(name, L, mats):
    from ..core.geom import Part
    n = np.cumsum([0] + [len(p.V) for p in L]); w = np.cumsum([0] + [p.weld.max() + 1 for p in L]); o = Part(name, np.concatenate([p.V for p in L]), np.concatenate([p.T + k for p, k in zip(L, n)]), mats, np.concatenate([p.mat for p in L]), quads=np.concatenate([p.quads + k for p, k in zip(L, n)])); o.N = np.concatenate([p.N for p in L]); o.weld = np.concatenate([p.weld + k for p, k in zip(L, w)]); o.back = np.concatenate([p.back for p in L]); o.index = np.concatenate([p.index for p in L]); o.grid = None; return o
