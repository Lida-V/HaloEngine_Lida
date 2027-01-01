# Copyright (c) 2026 Lida
"""作品の hair.json の髪を、静止画・動画・GLB・窓の人物へつなぐ。使う所は halo/stage.py。

hair.json が無い、または束が1つも無い作品では何もしない。hair.json を直せば、次に描くときから変わる。
髪の点は頭の面からの差で持っているので、頭の形が変わっても、組むたびに今の頭へ合わせ直す"""
from pathlib import Path


def _locks(V, T, landmarks, H, indices, doc):
    """静止形で房と絵を作る。姿勢のキーと揺れの骨は入力に含めない。"""
    from types import SimpleNamespace
    from . import Hair
    base = SimpleNamespace(face=SimpleNamespace(V=V, T=T), landmarks=landmarks,
                           rig=SimpleNamespace(H=H, i=indices))
    h = Hair(base, doc)
    from .paint import scene_atlas
    return h._part(scene_atlas), h.doc.get("sway"), h.C


def attach(b, folder, partial=False):
    """組み上がった人物へ髪を付ける → 部品の名前。partial（髪や服を外した組み立て）には付けない"""
    f = Path(folder) / "hair.json"
    if partial or not f.is_file(): return []
    from . import load
    from ..core import stages
    d = load(f)
    if not d["locks"]: return []
    if "Halo_Hair" in b.parts: raise ValueError('project.json の character.hair と hair.json の髪は一緒に使えません。hair.json を使うときは、character.hair.style を "none" にしてください')
    args = (b.face.V, b.face.T, b.landmarks, b.rig.H, b.rig.i, d)
    p, rows, center = stages.product("髪の房と絵", _locks, args, folder)
    b.parts[p.name] = p
    if rows: from . import sway; sway.attach(b, p, rows, center)
    from . import lift
    lift.attach(b, p)
    return [p.name]
