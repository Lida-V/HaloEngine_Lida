# Copyright (c) 2026 Lida
"""角度の一覧：頭のまわりを左右90度・見下ろし90度・見上げ45度まで、step 度おきに描いて1枚に並べる。形の補正の「あり」と「なし」を上下に並べて比べる。
run(project.json のフォルダ, 出力) → 絵のパス"""
import json
from pathlib import Path
import numpy as np


def run(folder, out=None, step=15, px=300, pitch=(0,), look="toon", expression=None, both=True):
    from PIL import Image, ImageDraw
    from . import film, spec as S, stage
    from .core.render import orbit, perspective
    f = Path(folder); d = json.loads((f / "project.json").read_text("utf8")); st = stage.Stage(S.normalize({k: v for k, v in d.items() if k in ("character", "look")}), str(f), world=False); P = st.plan([dict(name="r", seconds=2.4, motion={"type": "idle"}, expression=[dict(expression, t=0)] if expression else [])], 24, (px, px)); t = 20; L = stage.with_look(look, st.look); sky = dict(st.sky, clouds=0., stars=0., top="#e4e7ec", horizon="#eceef2", sun_color="#ffffff", **{})
    hc, ch = st.point(P, t, "head_center"), st.point(P, t, "chin"); mid = hc * .55 + ch * .45; rows = []; yaws = list(range(-90, 91, step)); tilt = [p for p in range(-45, 91, step)]; keep = st.look.get("angle_fix", 1.)      # 見上げは45度まで（服の下を写さない）
    def one(y, p):
        k = film.frame_of(P.w, t) | st.angle(P, t, y, np.clip(p, -89, 89), "face"); st.R.pose(st.base, P.D, P.P, t, P.root[t], k); e, v = orbit(mid, y, float(np.clip(p, -88, 88)), 3.4); return st.R.frame(v, perspective(9.6, 1), dict(sky, sun_yaw=float((-y * .75 - 20 + 180) % 360 - 180)), L, (px, px), head=hc, focus=mid, vignette=0.)
    for on in ((keep, 0.) if both else (keep,)):
        st.look["angle_fix"] = on
        for p in pitch: rows.append((f"左右 {p}度 補正{'あり' if on else 'なし'}", [one(y, p) for y in yaws]))
        rows.append((f"上下 補正{'あり' if on else 'なし'}", [one(0, p) for p in tilt]))
    st.look["angle_fix"] = keep; w = max(len(r) for _, r in rows); im = Image.fromarray(np.concatenate([np.concatenate(r + [np.full((px, px, 3), 255, np.uint8)] * (w - len(r)), 1) for _, r in rows])); g = ImageDraw.Draw(im)
    for j, (n, r) in enumerate(rows):
        for i, y in enumerate(tilt if n.startswith('上下') else yaws): g.text((i * px + 6, j * px + 4), f"{'pitch' if n.startswith('上下') else 'yaw'} {y}  {'fix' if 'あり' in n else 'raw'}", fill=(150, 40, 40))
    out = Path(out or f / "parts" / "角度の一覧.png"); out.parent.mkdir(parents=True, exist_ok=True); im.save(out); return out
