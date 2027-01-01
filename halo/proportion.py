# Copyright (c) 2026 Lida
"""体つきの比率を、設定画と比べる（python -m halo figure <作品>）。

顔に対して体がたくましく見える・子どもっぽく見える、のような「全体の釣り合い」は、部位を1つずつ測っても気づきにくい。
あご〜靴底の高さを100として、頭・目・肩・首・腕・脚の割合を並べ、設定画のどれよりも外れている所を出す。直すのは form.json の figure（halo/body/figure.py）。

  手本は <作品>/design/figure.json。{"読み": {"肩幅": [絵ごとの割合…]}, "絵": [{"名前", "file", "chin": [x, y], "sole": y, "box"}]}
  絵が2枚以上あれば、いちばん小さい値〜いちばん大きい値の間を合格とする（絵どうしも食い違うため）
  --out 図.png で、絵と今の姿を、あご〜靴底の高さをそろえて並べる"""
import json
from pathlib import Path
import numpy as np

FIX = {"頭の高さ": "head", "目からあご": "head", "目の間": "head", "肩幅": "shoulder", "上腕の太さ": "arm", "首の太さ": "neck", "太ももの太さ": "leg", "ひざ上の太さ": "leg", "足首の太さ": "leg"}
AT = {"太ももの太さ": .469, "ひざ上の太さ": .435, "足首の太さ": .186}        # 靴底からの高さ（あご〜靴底に対する割合）
SLACK = .05       # 絵の範囲から外れてよい割合


FLARE = 1.17
HAIR = {"三つ編みの高さの髪の幅": .09, "あごの高さの髪の幅": 0., "背中の髪の幅": -.20}      # あごから上下へ（あご〜靴底=1）


def _points(s, f, n): k = f.part_names.index(n); return (f.world_V[f.part_voffset[k]:][:len(s.base.parts[n].V)] - s.root[:3, 3]) / s.scale


def _cut(V, T, e, c, own):
    """値 e が c になる平面で切った、面の辺の上の点"""
    E = np.concatenate([T[:, [0, 1]], T[:, [1, 2]], T[:, [2, 0]]]); E = E[own[E].all(1)]; x, y = e[E[:, 0]], e[E[:, 1]]; k = (x - c) * (y - c) < 0; E, x, y = E[k], x[k], y[k]; f = ((c - x) / (y - x))[:, None]; return V[E[:, 0]] * (1 - f) + V[E[:, 1]] * f


def measure(s):
    """いまの比率。{項目: (割合, 印を置く骨)}"""
    b = s.base; keep = s.pose_name, set(s.hidden); s.pose_name, s.hidden = "立ち", set(); f = s.frame(); skin = b.face.name; P = {n: _points(s, f, n) for n in f.part_names if n in b.parts and b.parts[n].W}; F = P[skin]; W = b.face.W; w = lambda *k: np.clip(sum((np.asarray(v) for n, v in W.items() if n.startswith(k)), np.zeros(len(F))), 0, 1)
    foot = {n: sum((np.asarray(v) for m, v in b.parts[n].W.items() if m.startswith(("Foot", "Toe"))), np.zeros(len(b.parts[n].V))) for n in P}; sole = min(P[n][foot[n] > .5][:, 2].min() for n in P if (foot[n] > .5).any()); m = (w("Head", "Jaw") > .5) & (np.abs(F[:, 0]) < .012); chin = float(np.asarray(b.landmarks["chin"])[2]); H = chin - sole; o = {}
    hair = [P[n] for n in P if "hair" in n.lower() or n.startswith("髪")]; top = max([F[m][:, 2].max()] + [h[np.abs(h[:, 0]) < .03][:, 2].max() for h in hair if (np.abs(h[:, 0]) < .03).any()]); o["頭の高さ"] = (top - chin, "Head")
    iris = [P[n] for n in P if "Iris" in n]
    if iris: q = np.concatenate(iris); o["目からあご"] = ((q[:, 2].min() + q[:, 2].max()) / 2 - chin, "Head"); o["目の間"] = (2 * np.abs(q[:, 0]).mean(), "Head")
    k = (F[:, 2] < chin - .06 * H) & (F[:, 2] > chin - .115 * H); arm = w("UpperArm", "Shoulder", "UpperChest", "Chest") > .5; o["肩幅"] = (float(np.ptp(F[k & arm][:, 0])), "UpperArm.L")
    r = b.rig; a, t = r.H[r.i["UpperArm.L"]], r.H[r.i["Forearm.L"]]; d = (t - a) / np.linalg.norm(t - a); e = (b.face.V.astype(float) - a) @ d / np.linalg.norm(t - a); own = np.clip(sum(np.asarray(v) for n, v in W.items() if n.startswith("UpperArm") and n.endswith(".L")), 0, 1) > .3      # ねじれの骨も合わせる
    for c in (.36, .32, .28, .24, .20):       # 布に隠れて肌が無ければ、肩の側へずらす
        q = _cut(b.face.V.astype(float), b.face.T, e, c, own)
        if len(q) > 20 and np.ptp(q[:, 2]) > .03: o["上腕の太さ"] = (float(np.ptp(q[:, 2])), "UpperArm.L"); break
    col = np.concatenate([P[n][sum((np.asarray(v) for m, v in b.parts[n].W.items() if m in ("Neck", "Head", "UpperChest")), np.zeros(len(P[n]))) > .5] for n in P if "hair" not in n.lower() and not any(m.startswith(("Wing", "Hair")) for m in b.parts[n].W) and np.isfinite(P[n]).all()]); col = col[(np.abs(col[:, 0]) < .09) & (np.abs(col[:, 1] - np.median(F[w("Neck") > .8][:, 1])) < .06)]; v = [float(np.ptp(col[np.abs(col[:, 2] - z) < .004][:, 0])) for z in np.linspace(chin - .012 * H, chin - .030 * H, 6) if (np.abs(col[:, 2] - z) < .004).sum() > 8]
    if v: o["首の太さ"] = (min(v), "Neck")
    for n, c in AT.items():
        q = _cut(F, b.face.T, F[:, 2], sole + c * H, w("UpperLeg.L", "LowerLeg.L", "Foot.L") > .3)
        if len(q) > 12: o[n] = (float(np.ptp(q[:, 0])), "UpperLeg.L" if c > .3 else "Foot.L")
    for n, c in HAIR.items():      # 髪の、いちばん外の左右の幅（後ろ姿の頭の大きさは、髪の幅で決まって見える）
        q = [_cut(P[m], b.parts[m].T, P[m][:, 2], chin + c * H, np.ones(len(P[m]), bool)) for m in P if m == "Halo_Hair" or m.startswith("髪")]; q = [x[:, 0] for x in q if len(x) > 12]
        if q: q = np.concatenate(q); o[n] = (float(np.ptp(q)), "Head")
    s.pose_name, s.hidden = keep; return {n: (v / H * 100, k) for n, (v, k) in o.items() if np.isfinite(v)}, H


def neckline(s):
    """首の横から肩へ続く線。首の芯から横へ 3.5%・6.3%（あご〜靴底を100として）の所で、肌の上の面がどれだけ下がるか（%）。
    1 より小さいと、筒が平らな肩に刺さったように見える（首の太さ・長さが合っていても崩れる）。人の首は 1.2〜2.2 ほど"""
    b = s.base; keep = s.pose_name, set(s.hidden); s.pose_name, s.hidden = "立ち", set(); F = _points(s, s.frame(), b.face.name); s.pose_name, s.hidden = keep; w = sum((np.asarray(v) for n, v in b.face.W.items() if n in ("Head", "Jaw")), np.zeros(len(F))); chin = float(np.asarray(b.landmarks["chin"])[2]); H = measure(s)[1]
    top = lambda c: np.mean([F[k][:, 2].max() for g in (1, -1) for k in [(w < .5) & (np.abs(g * F[:, 0] - c * H / 100) < .005) & (F[:, 2] < chin + .02)]]); return float((top(3.5) - top(6.3)) / H * 100)


def where(q): return "髪（hair.json。髪のかさ・後ろ髪の広がり）" if q["項目"] in HAIR else f"form.json の {q['直す所']}" if "section" in q["直す所"] else f"form.json の figure の {q['直す所']}"


def flare(b):
    """首の頭側の太り。あごの裏（あごの 2cm ほど上）の首の幅 ÷ その下でいちばん細い所の幅。休止の形で測る。
    設定画の首は、あごの裏までほぼ同じ太さで続く（1.0〜1.1）。1.17 を超えると、まん中がくびれて、顔との境が太く見える"""
    p = b.face; V = p.V.astype(float); r = b.rig; chin = float(np.asarray(b.landmarks["chin"])[2]); H = chin - min(r.H[r.i[f"Foot.{d}"]][2] for d in "LR"); ax = (r.H[r.i["Neck"]][0] + r.H[r.i["Head"]][0]) / 2; own = np.clip(sum(np.asarray(v, float) for n, v in p.W.items() if n in ("Head", "Neck", "Jaw", "UpperChest")), 0, 1) > .5
    wide = lambda c: (lambda q: float(np.ptp(q[:, 1])) if len(q) > 12 else np.nan)((lambda q: q[(q[:, 0] < ax + .010 * H) & (np.abs(q[:, 1]) < .055 * H)])(_cut(V, p.T, V[:, 2], chin + c * H, own)))
    return wide(.0155) / np.nanmin([wide(c) for c in np.linspace(-.016, .002, 7)])


def table(folder, s):
    """[{項目, 今, 絵: [...], 差（範囲からの外れ ％。負は小さい）, 骨, 直す所}]。手本が無ければ空"""
    p = Path(folder) / "design/figure.json"
    if not p.is_file(): return []
    ref = json.loads(p.read_text("utf8"))["読み"]; now, _ = measure(s); o = []
    for n, L in ref.items():
        if n not in now: continue
        v, bone = now[n]; lo, hi = min(L), max(L); o.append(dict(項目=n, 今=round(v, 2), 絵=L, 差=round((v / hi - 1 if v > hi else v / lo - 1 if v < lo else 0.) * 100, 1), 骨=bone, 直す所=FIX.get(n, "figure")))
    from . import bodyline
    return o + bodyline.rows(folder, s.base)


def picture(folder, s, out, extra=()):
    """絵と今の姿を、あご〜靴底の高さをそろえて横に並べる。extra は [(名前, 画像)]"""
    from PIL import Image, ImageDraw
    from . import notes as N
    from .core.fonts import font
    q = json.loads((Path(folder) / "design/figure.json").read_text("utf8")); h, body, w = 1240, 960, 620; top = 236; L = []; Image.MAX_IMAGE_PIXELS = None
    for e in q.get("絵", []):
        a = Image.open(Path(folder) / "design" / e["file"]).convert("RGB")
        if "box" in e: b = e["box"]; a = a.crop((int(b[0] * a.width), int(b[1] * a.height), int(b[2] * a.width), int(b[3] * a.height)))
        (x, y), z = e["chin"], e["sole"]
        if e.get("割合"): x, y, z = x * a.width, y * a.height, z * a.height
        k = (z - y) / body; L.append((e["名前"], a.crop((int(x - w / 2 * k), int(y - top * k), int(x + w / 2 * k), int(y + (h - top) * k))).resize((w, h), 3)))
    keep = s.pose_name, s.look_name; s.pose_name, s.look_name = "立ち", "toon"; _, H = measure(s); chin = float(np.asarray(s.base.landmarks["chin"])[2]); tall = H * h / body; s.target = (s.root @ np.array([0, 0, chin + tall * (top / h - .5), 1.]))[:3]; s.yaw = s.pitch = 0.; s.dist = tall * s.scale / 2 / np.tan(np.radians(N.FOV / 2)); a = Image.fromarray(np.ascontiguousarray(np.asarray(s.draw((h, h)))[..., :3])); s.pose_name, s.look_name = keep
    L += [*extra, ("今", a.crop(((h - w) // 2, 0, (h + w) // 2, h)))]; im = Image.new("RGB", (len(L) * (w + 8), h + 36), "white"); d = ImageDraw.Draw(im)
    for i, (n, a) in enumerate(L): im.paste(a, (i * (w + 8), 36)); d.text((i * (w + 8) + 8, 3), n, font=font(22, True), fill=(40, 40, 60)); [d.line([(i * (w + 8), 36 + y), (i * (w + 8) + w, 36 + y)], fill=(255, 150, 150)) for y in (top, top + body)]
    im.save(out); return L[-1]


def run(project, out=None):
    from . import notes as N
    folder = Path(project); folder = folder if folder.is_dir() else folder.parent; s = N.Scene(str(folder)); T = table(folder, s)
    if not T: print("手本がありません。design/figure.json に、設定画から読んだ割合を書いてください（halo/proportion.py の先頭）"); return dict(ok=False)
    print("あご〜靴底の高さを100とした割合"); print(f"{'項目':<10}{'今':>8}   絵                 外れ")
    for q in T: print(f"{q['項目']:<10}{q['今']:>8.2f}   {'・'.join(f'{v:.2f}' for v in q['絵']):<18} {q['差']:+.1f}%" + (f"  ← {where(q)}" if abs(q["差"]) > SLACK * 100 else ""))
    print(f"首から肩への傾き {neckline(s):.2f}（1 より小さいと、筒が平らな肩に刺さって見える）"); print(f"首の頭側の太り {flare(s.base):.2f}（{FLARE} を超えると、顔との境が太く見える。figure の neck の top で細くする）")
    if out: picture(folder, s, out); print(out)
    return dict(ok=True, 外れ=[q["項目"] for q in T if abs(q["差"]) > SLACK * 100])
