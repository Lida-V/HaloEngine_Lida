# Copyright (c) 2026 Lida
"""寸法から組む標準素体：首から下の形・面・重み・補助骨・姿勢の補正と、簡単な頭の形。目・鼻・口は halo-face が張る。

    from halo import body
    b = body.build("standard", heads=6.2, waist=.95)   # 寸法は shape.Dims
    body.save(b, "std_body")                           # assets/base/std_body/（core/base.py の Base が読む形）
    base = body.load("std_body")                       # Base と同じ物。ねじれの補助骨つき（BodyRig）
    D, P = base.rig.fk(G, pelvis); body.drive(base.rig, D)   # 姿勢の補正のキー {名前: (コマ,) 量}
    n = body.join_face(b, face.head(b.V, tris(b.F)[0], b.face_marks))   # 顔のある頭を表情ごとつなぐ。body.save(n, 名前) で保存
    keys = body.fit(Base("elyse"))                     # よその素体に、ひじ・肩の補正を作る（fit.py）
"""
import numpy as np
from ..core.base import Base
from . import check, fix, shape, topo, uv as _uv
from .fit import fit
from .graft import graft
from .io import load, save, to_part
from .join import join, join_face
from .rig import BodyRig, bones, skin, weights
from .shape import Dims, PRESETS, dims
from .topo import net


class StdBase(Base):
    """保存せずに Base と同じ使い方をする入れ物"""
    def __init__(s, b): p = b.part(); s.info, s.rig, s.parts, s.chains, s.landmarks, s.height, s.body = {}, b.rig, {p.name: p}, [], b.landmarks, float(b.V[:, 2].max()), b


class Body:
    """V 点、F 四角面、uv 面の角ごとの UV (面,4,2)、rig 骨格、W 重み (点,骨)、fixes 姿勢の補正 {名前: (点,3)}、group 面の部位名、
    marks 目印（点の番号）、landmarks 目印（位置）、face_marks halo-face へ渡す目印、
    body 体の点の番号（頭の作りによらず同じ並び）、body_faces 体の面の印、ring 首の輪 40点の番号"""
    def __init__(s, d, fixes=True):
        s.shape = S = shape.build(d); s.d, s.net, s.V, s.F = d, S.N, S.V, S.N.F; s.uv = _uv.load(S.N); s.rig = BodyRig(bones(S)); s.W = weights(S, s.rig); s.group = S.N.group; s.fixes = fix.build(S, s.rig, s.W) if fixes else {}; s.height = d.height; s.marks = marks(S.N); s.ring = S.N.neck(); s.body, s.body_faces = S.N.split(); s.face_marks = S.marks()
        s.landmarks = {k: np.asarray(s.face_marks[a]) for k, a in dict(eye="eye_L", mouth="mouth", nose="nose", chin="chin", head_center="head_center").items()}

    def drive(s, D): return fix.drive(s.rig, D)

    def shaped(s, D=None, f=0):
        """休止の形＋姿勢の補正（まだ曲げていない点）"""
        V = s.V.copy()
        if D is not None:
            for n, a in s.drive(D[:, f:f + 1]).items():
                if n in s.fixes and a[0] > 1e-4: V += a[0] * s.fixes[n]
        return V

    def pose(s, D, P, f=0, fixes=True): return skin(s.shaped(D if fixes else None, f), s.W, s.rig, D, P, f)[1]
    def part(s, **k): return to_part(s.V, s.F, s.uv, s.W, s.rig.names, s.fixes, np.isin(s.group, ("neck", "head")).astype(int), **k)
    def as_base(s): return StdBase(s)


def shape_file(folder, rough=False):
    """projects/<作品>/body.json（name と shape.Dims の寸法）から素体を作り、assets/base/ へ保存する → 名前
    rough=True は体の形だけ（約2秒、名前に _rough が付く）。設定画に重ねて見ながら寸法を決めるとき用。決まったら顔まで作る"""
    from ..spec import read_design
    from ..core.geom import tris
    d = read_design(folder, "body")
    n = d.pop("name"); preset = d.pop("preset", "standard")
    b = build(preset, fixes=not rough, **d)
    if rough: save(b, n + "_rough"); return n + "_rough"
    from .. import face; face.save(b, face.head(b.V, tris(b.F)[0], b.face_marks, density="mid"), n); return n


def drive(rig, D): return {f"{fix.PREFIX}{n}": w for n, w in fix.drive(rig, D).items()}


def marks(N):
    """名前 → 点の番号。輪は並び順つき"""
    L = lambda k, sd="L", c=True: N.loop(k, sd, c); h = topo.head; o = dict(chin=N.i(h(0, 0)), forehead=N.i(h(10, 0)), crown=N.i(topo.crown(4, 0)), ring_neck=N.neck())
    for sd in "LR":
        o[f"jaw_{sd}"] = L([h(0, c) for c in range(9)], sd, False)
        for n, k in (("shoulder", 0), ("elbow", 6), ("wrist", 12)): o[f"ring_{n}_{sd}"] = L([topo.arm(k, m) for m in range(12)], sd)
        for n, k in (("thigh", 0), ("knee", 6), ("ankle", 12)): o[f"ring_{n}_{sd}"] = L([topo.leg(k, m) for m in range(12)], sd)
    return o


def build(name="standard", fixes=True, **kw):
    """name: standard / small / tall（または Dims）。kw で寸法を上書き"""
    return Body(name if isinstance(name, Dims) else dims(name, **kw), fixes)
