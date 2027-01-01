# Copyright (c) 2026 Lida
"""手を、手だけの設定画と見比べる。python -m halo hand <作品> [--sheet hand8] [--out 図.png]

寸法の表（指の長さ・太さ。どちらも手のひらの幅に対する割合）、人の手の目安との比（参考。絵柄で外れてよい）、設定画と同じ向きから描いた並べ図を出す。
図は1コマにつき 設定画・今（通常の見た目）・設定画の明暗・今（無地）。向きはシートの json の cams[].yaw（0=親指の側、90=甲、-90=手のひら）。絵が反対の手で描かれているコマは "flip": true で左右を返して並べる"""
import copy, json
from pathlib import Path
import numpy as np
from .body import hand_form as HF


def rows(ref, now):
    """[(部位, 何, 設定画, 今)]。割合は %。指の長さより奥の太さは、手のひらの中なので比べない"""
    o = []
    for n in HF.NAMES:
        a, b = ref["指"][n], now[n]
        if b["length"] is not None: o.append((n, "長さ", a["length"], b["length"]))
        if a.get("taper") and b.get("root"): o.append((n, "付け根の太さ", float(np.interp(HF.ROOT, HF.TAPER, a["taper"]).mean()), b["root"]))
        for k, d in enumerate(HF.FAR):
            if d in (.05, .14, .28, .50, .80) and d < .9 * a["length"] and a["width"][k] is not None and np.isfinite(b["width"][k]): o.append((n, f"指先から{d * 100:.0f}%の太さ", a["width"][k], b["width"][k]))
    return o


def picture(scene, folder, name, cells=None, px=460, shape="hang"):
    """設定画と同じ向きの並べ図。左手だけを、指先を下にして写す"""
    from PIL import Image, ImageDraw, ImageOps
    from .body.hands import hand, thumbs
    from .film.video import font
    from .notes import FOV
    f = Path(folder) / "design" / name; meta = json.loads(f.with_suffix(".json").read_text("utf8")); n = meta["cols"]; cells = list(range(len(meta["cams"]))) if cells is None else cells; art = Image.open(f.with_suffix(".png")).convert("RGB"); g = f.with_name(name + "_gray.png"); gray = Image.open(g).convert("RGB").resize(art.size) if g.is_file() else None; W, H = art.width // n, art.height // -(-len(meta["cams"]) // n); ft = font(18)
    s = scene; whole = s.base; rig = whole.rig; thumbs(whole); s.base = copy.copy(whole); s.base.parts = {}      # 手と前腕だけにする（体の影が手に落ちない）
    for k, p in whole.parts.items():
        if k in set().union(*s.groups.values()): continue
        w = sum((np.asarray(v) for t, v in p.W.items() if t.endswith(".L") and t.startswith(("Forearm", "Hand") + tuple(HF.NAMES.values()))), np.zeros(len(p.V))); t = (w[p.T] > .9).all(1)
        if t.any(): o = copy.copy(p); o.T, o.mat, o.quads = p.T[t], np.asarray(p.mat)[t], None; s.base.parts[k] = o
    s.sent = False; s.poses["手"] = rig.fk({k: np.asarray(v)[None] for k, v in hand(rig, shape, "L", skin=whole.face).items()}, np.zeros((1, 3))); h = HF.Hand(s.base, "L"); keep = s.root, s.pose_name, set(s.hidden)
    down = np.array([[1, 0, 0, 0], [0, 0, 1, 0], [0, -1, 0, 0], [0, 0, 0, 1.]]); s.root = s.root @ down; s.hidden = set(s.groups); high = 3.25 * h.palm; mid = h.ax["Middle"][0] + h.ax["Middle"][1] * h.tip["Middle"] - h.y * .36 * high; c = (s.root @ np.r_[mid, 1])[:3]; high *= np.linalg.norm(s.root[:3, 0]); out = []
    try:
        for i in cells:
            box = (i % n * W + (W - H) // 2, i // n * H, i % n * W + (W + H) // 2, i // n * H + H); flip = (lambda x: ImageOps.mirror(x)) if meta["cams"][i].get("flip") else (lambda x: x); a = flip(art.crop(box).resize((px, px), 1)); col = [a]; y = meta["cams"][i]["yaw"]
            for look in ("toon", "clay"):
                s.sun = (-14., None) if look == "toon" else (-58., 38.)      # 無地は、設定画の明暗と同じく左上からの光
                s.yaw, s.pitch, s.target, s.dist, s.pose_name, s.look_name = float(y), 0., c, high / 2 / np.tan(np.radians(FOV / 2)), "手", look; im = Image.fromarray(np.ascontiguousarray(np.asarray(s.draw((px * 2, px * 2)))[..., :3])).resize((px, px), 1); col.append(im)
            if gray is not None: col.insert(2, flip(gray.crop(box).resize((px, px), 1)))
            for im, t in zip(col, ("設定画", "今", "設定画（明暗）", "今（無地）") if gray is not None else ("設定画", "今", "今（無地）")): ImageDraw.Draw(im).text((8, 6), f"{t} {y:.0f}度", font=ft, fill=(200, 40, 40))
            out.append(np.concatenate([np.asarray(im) for im in col], 0))
    finally: s.root, s.pose_name, s.hidden = keep; s.base, s.sent, s.sun = whole, False, (-14., None)
    return np.concatenate(out, 1)


def tips(scene, px=420, side="L"):
    """指先の寄り。爪の正面から5本と、親指・人差し指の斜め。上が通常の見た目、下が無地"""
    from PIL import Image
    from .body.hands import hand
    from .notes import FOV
    s = scene; r = s.base.rig; h = HF.Hand(s.base, side); keep = s.root, s.pose_name, set(s.hidden), s.look_name; s.poses["手"] = r.fk({k: np.asarray(v)[None] for k, v in hand(r, "open", side).items()}, np.zeros((1, 3))); s.hidden, s.pose_name, s.pitch, out = set(s.groups), "手", 0., []
    try:
        for look in ("toon", "clay"):
            s.look_name, L = look, []
            for f, yaw in [(f, 0) for f in ("Thumb", "Index", "Middle", "Ring", "Little")] + [("Thumb", 55), ("Index", 55)]:
                a, d, up, _ = h.ax[f]; M = np.eye(4); M[:3, :3] = np.stack([up, np.cross(-d, up), -d]); s.root = keep[0] @ M; s.target = (s.root @ np.r_[a + d * (h.tip[f] - .10 * h.palm), 1])[:3]; s.dist, s.yaw = .46 * h.palm * np.linalg.norm(keep[0][:3, 0]) / 2 / np.tan(np.radians(FOV / 2)), float(yaw); L.append(np.asarray(Image.fromarray(np.ascontiguousarray(np.asarray(s.draw((px * 2, px * 2)))[..., :3])).resize((px, px), 1)))
            out.append(np.concatenate(L, 1))
    finally: s.root, s.pose_name, s.hidden, s.look_name = keep
    return np.concatenate(out)


def run(project, sheet=None, out=None, cells=None, shape="hang", nails=None):
    from . import notes as N
    from .body import nail
    s = N.Scene(project); q = next((x["hand"] for x in json.loads((s.folder / "form.json").read_text("utf8")) if "hand" in x), {}) if (s.folder / "form.json").is_file() else {}; name = sheet or q.get("sheet") or "hand8"
    if not (s.folder / "design" / f"{name}.json").is_file(): raise FileNotFoundError(f"手のシートがありません：{s.folder / 'design' / name}.json（書き方は halo/body/hand_form.py の先頭）")
    ref = HF.read(s.folder, name); h = HF.Hand(s.base, "L"); T = [dict(部位=a, 項目=b, 設定画=round(x * 100, 1), 今=round(y * 100, 1), 差=round((y - x) * 100, 1)) for a, b, x, y in rows(ref, h.report(ref["指"]["親指"]["yaws"]))]; r = dict(ok=True, executed=True, checked=False, 手のひらの幅mm=round(h.palm * 1000, 1), 人の手の目安=[dict(比=n, 今=round(v, 2), 目安=w) for n, v, w in h.ratios()], 表=T, ずれの中央値=round(float(np.median([abs(t["差"]) for t in T])), 1), 爪の具合=[{k: round(v, 2) if isinstance(v, float) else v for k, v in q.items()} for q in nail.check(s.base) if q["側"] == "L"], 爪の直す所=[q["text"] for q in nail.faults(s.base, ref)], 爪="Body_Nails" in s.base.parts, 古い=s.old())
    if nails:
        from PIL import Image
        Path(nails).parent.mkdir(parents=True, exist_ok=True); Image.fromarray(tips(s)).save(nails); r["爪の絵"] = str(nails)
    if out:
        from PIL import Image
        Path(out).parent.mkdir(parents=True, exist_ok=True); Image.fromarray(picture(s, s.folder, name, cells, shape=shape)).save(out); r["絵"] = str(out)
    return r
