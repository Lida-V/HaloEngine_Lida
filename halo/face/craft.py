# Copyright (c) 2026 Lida
"""設定画と設計値から、作品の顔を1回で作る。

    python -m halo face projects/<作品> [素体の名前] [--out 図.png]      名前の既定は <作品>_face。形だけの素体は <作品>_head

要る物（どれも作品のフォルダの中）
  body.json            体の寸法（首の輪と頭の置き場所に使う）
  design/<シート>       頭を16方向から見た絵。カラーと、色分け（_parts）の2枚と、向きの json
  face/shape.json      シートの上で読んだ線（目・口・横顔・あご）。書き方は cage.py の先頭
  face/look.json       瞳・まつ毛・眉・頬・首の影と、角度の補正の量。書き方は makeup.py の各関数
同じ入力からは、同じファイルができる（tests/face_craft.py）。図には、絵・補正なし・補正ありを、同じ縮尺と場所で並べる"""
import json
from pathlib import Path
import numpy as np
from ..core.base import ROOT
MOUTHS = [("閉じ", {}), ("あ 半分", {"jawOpen": .5}), ("あ", {"jawOpen": 1.}), ("お", {"jawOpen": .55, "mouthPucker": .6}), ("笑顔", {"mouthSmileLeft": 1., "mouthSmileRight": 1., "jawOpen": .45}), ("い", {"mouthStretchLeft": .55, "mouthStretchRight": .55, "jawOpen": .16, "mouthLowerDownLeft": .3, "mouthLowerDownRight": .3})]
TILTS = [("上から", 0, 25), ("斜め上から", 40, 25), ("下から", 0, -25), ("斜め下から", 40, -25)]


def _solve(project):
    from .. import body
    from . import cage
    P = Path(project); q = {k: v for k, v in json.loads((P / "body.json").read_text("utf8")).items() if k != "name"}; b = body.build("standard", fixes=False, **q); return b, cage.Cage(P, b)


def missing(project):
    """足りない入力の一覧"""
    P = Path(project); need = ["body.json", "project.json", "face/shape.json", "face/look.json"]; f = P / "face/shape.json"
    if f.is_file(): s = json.loads(f.read_text("utf8"))["sheet"]; need += [f"design/{s}.json", f"design/{s}.png", f"design/{s}_parts.png"]
    return [n for n in need if not (P / n).is_file()]


def craft(project, name=None, out=None):
    """戻り値 dict（素体の名前・図・測った値）"""
    from ..spec import SpecError
    from . import blank, makeup, parts
    from .style import patient
    lack = missing(project)
    if lack: raise SpecError(f"顔を作る入力が足りません：{'、'.join(lack)}（書き方は halo/face/craft.py の先頭）")
    P = Path(project); name = name or f"{P.name}_face"; base = f"{name[:-5] if name.endswith('_face') else name}_head"; b, C = _solve(P); h = C.solve(); h.oral_set = C.q.get("oral"); chk = blank.check(h); b.face_marks.update(C.marks)
    with patient(): parts.save(b, h, base, C.marks); C.surf.save(ROOT / "assets/base" / base / "surface.npz", C.sh); _, rep = makeup.dress(P, base, name)
    r = dict(base=name, shape_only=base, folded_faces={k: list(v.values())[0] for k, v in chk.items()}, look=rep)
    if out: r["sheet"] = str(sheet(P, name, out, C))
    return r


def sheet(project, name, out, C=None, px=900, w=300):
    """絵と今の3Dを並べた図。C は craft の途中の Cage（無ければ作る）"""
    from PIL import Image, ImageDraw
    from ..core import fonts
    from ..core.base import Base
    from ..film.view import weights
    from . import turn
    P = Path(project); C = C or _solve(P)[1]; q = C.q; have = set(Base(name).face.keys); ax = np.array([C.x0 + C.sh[0], 0, 0]); mid = ax + [.060, 0, 0]; top, bot, wide = C.ze + .068, C.zc - .012, .190; H = int(w * (top - bot) / wide); near = lambda a: int(np.argmin([abs((y - a + 180) % 360 - 180) for y in C.yaw])); ang = [0, 30, 45, 60, 90, -45]; pick = [near(a) for a in ang]; yaw = [C.yaw[i] for i in pick]
    V, K, on = [], [], []
    def shot(y, p, k, fix): V.append((y, p)); K.append(k); on.append(fix); return len(V) - 1
    rows = [("補正なし", [shot(y, 0, {}, False) for y in yaw]), ("補正あり", [shot(y, 0, {}, True) for y in yaw])] + [(f"口\n{t}", [shot(y, 0, k, True) for _, k in MOUTHS]) for t, y in (("正面", 0), ("45度", 45), ("真横", 90))] + [(f"上下\n{t}", [shot(y, p, {}, f) for _, y, p in TILTS]) for t, f in (("補正なし", False), ("補正あり", True))]
    n = iter(range(len(V)))
    def keys(c): i = next(n); return K[i] | ({k: float(x[0]) for k, x in weights(-c["yaw"], c["pitch"]).items() if k in have} if on[i] else {})
    raw = Path(out).with_name(Path(out).stem + "_raw.png"); raw.parent.mkdir(parents=True, exist_ok=True); I, cams = turn.draw(name, raw, V, 1, px, "toon", keys, tall=2.6, scene=json.loads((P / "project.json").read_text("utf8"))); raw.unlink(); raw.with_suffix(".json").unlink()
    def cut(i):
        c = cams[i]; k = px / c["h"]; z = (top + bot) / 2; p = np.array([mid[0], 0, z]) - c["o"]; u, v = px / 2 + p @ c["r"] * k, px / 2 - p @ c["u"] * k; a = np.asarray(I[i]); a = (a.clip(0, 1) * 255).astype(np.uint8) if a.dtype.kind == "f" else a; return Image.fromarray(a[..., :3]).crop((int(u - wide / 2 * k), int(v - (top - bot) / 2 * k), int(u + wide / 2 * k), int(v + (top - bot) / 2 * k))).resize((w, H), 1)
    def art(i): u = q["axis"] + (mid - ax)[0] * np.sin(np.radians(C.yaw[i])) / C.k; v = lambda z: C.cy - (z - C.zc) / C.k; return Image.fromarray(C.V.panel(q["sheet"], i)).crop((int(u - wide / 2 / C.k), int(v(top)), int(u + wide / 2 / C.k), int(v(bot)))).resize((w, H), 1)
    f = fonts.font(20, False); L, T = 110, 34; heads = {0: [f"{round(y)}度" for y in yaw], 3: [n for n, _ in MOUTHS], 6: [n for n, _, _ in TILTS]}; rows = [("設定画", None)] + rows; O = Image.new("RGB", (L + 6 * w, len(rows) * H + len(heads) * T), (245, 246, 250)); d = ImageDraw.Draw(O); y = 0
    for r, (t, ids) in enumerate(rows):
        if r in heads: [d.text((L + (i + .5) * w, y + T / 2), s, (30, 32, 42), f, anchor="mm") for i, s in enumerate(heads[r])]; y += T
        d.multiline_text((L / 2, y + H / 2), t, (30, 32, 42), f, anchor="mm", align="center"); [O.paste(art(i) if ids is None else cut(i), (L + j * w, y)) for j, i in enumerate(pick if ids is None else ids)]; y += H
    O.save(out); return Path(out)
