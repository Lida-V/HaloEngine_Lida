# Copyright (c) 2026 Lida
"""見つけた所を、その動きのそのコマで、寄って描く。数だけで決めないための図"""
import numpy as np

from ..sew.sway import posed


def picture(s, found, frames, path, most=12, cols=4, size=(460, 460)):
    from PIL import Image, ImageDraw
    from ..core.fonts import font
    L = []; seen = set()
    for q in found:
        k = (q["check"], q["what"], q["part"])
        if q["state"] not in ("要修正", "注意") or not q["at"] or k in seen: continue
        if (q["motion"], q["frame"]) in frames or q["check"] == "構造": seen.add(k); L.append(q)
    L = L[:most]
    if not L: return None
    W, H = size; n = min(cols, len(L)); im = Image.new("RGB", (n * W, (H + 58) * -(-len(L) // n)), "white"); d = ImageDraw.Draw(im); b = s.base; was = s.pose_name
    for i, q in enumerate(L):
        D, P = frames.get((q["motion"], q["frame"]), (None, None)); p = b.parts.get(q["part"]) or b.face; r = np.asarray(q["at"], float); near = min((x for x in (p, b.face) if len(x.V)), key=lambda x: np.linalg.norm(x.V[:, None][:, 0] - r[0], axis=1).min()); v = np.array([int(((near.V - a) ** 2).sum(1).argmin()) for a in r])
        if D is None: s.pose_name = "立ち"; X = r
        else: s.poses["検証"] = D[:, None].astype(float), P[:, None].astype(float); s.pose_name = "検証"; X = posed(near, b, D[:, None].astype(float), P[:, None].astype(float), v)[0]
        c = X.mean(0); o = (P if D is not None else b.rig.H)[b.rig.i["Pelvis"]]; e = c - o; s.yaw, s.pitch, s.dist = float(np.degrees(np.arctan2(e[1], e[0]))), 6., 1.5; s.target = (s.root @ np.r_[c, 1])[:3]; a = np.asarray(s.draw((W, H))); x, y = i % n * W, i // n * (H + 58); im.paste(Image.fromarray(a[..., :3]), (x, y + 58)); g = W // 2, H // 2; d.ellipse((x + g[0] - 46, y + 58 + g[1] - 46, x + g[0] + 46, y + 58 + g[1] + 46), outline=(214, 30, 60), width=3)
        d.text((x + 8, y + 5), f"{q['state']}　{q['what']}　{q['value']:g}{q['unit']}", font=font(18, True), fill=(200, 24, 50) if q["state"] == "要修正" else (150, 96, 0)); d.text((x + 8, y + 30), f"{q['motion']} {q['frame']}コマ　{q['part']}" + (f" と {q['other']}" if q["other"] else ""), font=font(16), fill=(40, 44, 60))
    s.pose_name = was; im.save(path); return str(path)
