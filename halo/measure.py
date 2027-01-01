# Copyright (c) 2026 Lida
"""体の寸法を測り、設定画・人体の骨格の目安と並べる。

    python -m halo measure projects/<名前>          表と、寸法を書き込んだ図（parts/寸法.png）
    python -m halo measure                          骨格の目安の図を docs/参考/骨格/ に作り直す

どちらも、骨と筋肉の目印（halo/body/anatomy.py）を体に重ねた図も出し、作品では「骨が皮膚から出ていないか」も返す。

設定画の寸法は projects/<名前>/measure.json に書く：{"手の長さ": {"sheet": "body8", "view": 2, "from": [横 cm, 高さ cm], "to": [横, 高さ]}}。
位置は `halo see … --mode ruler` の目盛りで読む。
優先するのは設定画。人体の目安は、設定画に描かれていない所を決めるときと、不自然な所を見つけるときに使う（絵柄で変えてある所を、人体に合わせて直さない）。

人体の目安（身長に対する割合）は Drillis & Contini (1966) として広く引用される値。原典の表とは未照合。
頭の大きい絵柄では身長で割ると手足が長く出るので、肩の高さから「頭が普通の人だった場合の身長」を出して掛ける。"""
import json
from pathlib import Path
import numpy as np
SHOULDER = .818      # 肩の高さ／身長
HUMAN = {"上腕": .186, "前腕": .146, "手の長さ": .108, "太もも": .245, "すね": .246, "足首の高さ": .039, "足の長さ": .152, "足の幅": .055}
FINGERS = ("Thumb", "Index", "Middle", "Ring", "Little")
PATHS = {"上腕": ("UpperArm.L", "Forearm.L"), "前腕": ("Forearm.L", "Hand.L"), "太もも": ("UpperLeg.L", "LowerLeg.L"), "すね": ("LowerLeg.L", "Foot.L")}


def body(b):
    """{名前: mm}。b は Base（T字の休止）"""
    r, f = b.rig, b.face; H = lambda n: r.H[r.i[n]]; l = lambda a, c: float(np.linalg.norm(np.asarray(a) - c)) * 1000; own = lambda *k: f.V[sum((f.W[n] for n in f.W if n.endswith(".L") and n.startswith(k)), np.zeros(len(f.V))) > .5]; top = float(f.V[:, 2].max()); hand = own("Hand", *FINGERS); w = H("Hand.L"); d = H("Middle1.L") - w; L = np.linalg.norm(d); d = d / L; tip = lambda k: (lambda q: q[(q @ d).argmax()])(own(k)); t = tip("Middle"); s = (hand - w) @ d; side = np.cross(d, [0, 0, 1.]); far = sum((f.W[n] for n in f.W if n.startswith("Thumb") and n.endswith(".L")), np.zeros(len(f.V))); four = f.V[(far < .05) & (sum((f.W[n] for n in f.W if n.endswith(".L") and n.startswith(("Hand", *FINGERS[1:]))), np.zeros(len(f.V))) > .5)]; q = (four - w) @ d; palm = four[(q > .92 * L) & (q < 1.06 * L)]; toes = own("Foot", "Toe"); q = own("Foot", "Toe", "LowerLeg"); q = q[q[:, 2] < H("Foot.L")[2]]
    o = {"身長": top * 1000, "頭（あご先〜頭頂）": (top - b.landmarks["chin"][2]) * 1000}; o["頭身"] = o["身長"] / o["頭（あご先〜頭頂）"]; o["肩の高さ"] = H("UpperArm.L")[2] * 1000; o.update({k: l(H(a), H(c)) for k, (a, c) in PATHS.items()}); o["手の長さ"] = l(w, t); o["手のひらの幅"] = float(np.ptp(palm @ side)) * 1000 if len(palm) else 0.; o["中指"] = l(H("Middle1.L"), t); o["足首の高さ"] = H("Foot.L")[2] * 1000; o["足の長さ"] = float(np.ptp(q[:, 0])) * 1000; o["足の幅"] = float(np.ptp(toes[:, 1])) * 1000; o["肩の関節の間"] = 2000 * H("UpperArm.L")[1]; o["股の関節の間"] = 2000 * H("UpperLeg.L")[1]; return o


def human(o):
    """同じ肩の高さの人なら何 mm か"""
    h = o["肩の高さ"] / SHOULDER; q = {k: v * h for k, v in HUMAN.items()}; q["手のひらの幅"] = q["手の長さ"] * .433; return q


def art(folder):
    """measure.json の、設定画で読んだ寸法 {名前: mm}"""
    f = Path(folder) / "measure.json"; return {k: float(np.hypot(*(np.asarray(q["to"], float) - q["from"]))) * 10 for k, q in json.loads(f.read_text("utf8")).items()} if f.exists() else {}


def relations(o):
    """体の中どうしの関係の目安。[(名前, 今の値, 目安の範囲, 意味)]"""
    arm = o["上腕"] + o["前腕"]; s = o["肩の高さ"]; hip = o["太もも"] + o["すね"] + o["足首の高さ"]
    return [("手／頭", o["手の長さ"] / o["頭（あご先〜頭頂）"], (.40, .80), "人は約 0.75。頭の大きい絵柄ほど小さく、0.45 前後も使われる"), ("足／前腕", o["足の長さ"] / o["前腕"], (.85, 1.15), "足の長さは、ひじから手首までとほぼ同じ"), ("前腕／上腕", o["前腕"] / o["上腕"], (.72, .95), "前腕は上腕より少し短い"), ("すね／太もも", o["すね"] / o["太もも"], (.90, 1.15), "ひざは、脚のほぼ中央"), ("手のひらの幅／手の長さ", o["手のひらの幅"] / o["手の長さ"], (.36, .48), "細い手で 0.38、がっしりした手で 0.46 ほど"), ("中指／手の長さ", o["中指"] / o["手の長さ"], (.42, .60), "付け根の関節から測る。手のひら側の見た目では約半分"),
            ("下ろした手首の高さ／股の高さ", (s - arm) / hip, (.88, 1.08), "腕を下ろすと、手首が股の高さに来る"), ("下ろした指先の位置（股0・ひざ1）", (hip - (s - arm - o["手の長さ"])) / o["太もも"], (.22, .62), "指先は太ももの中ほど"), ("肩の関節の間／股の関節の間", o["肩の関節の間"] / o["股の関節の間"], (1.0, 1.75), "女性の細身で小さく、男性で大きい")]


def compare(b, folder=None):
    """部位ごとの [名前, 3D, 設定画, 人体の目安] と、直す所の言葉"""
    o, a = body(b), art(folder) if folder else {}; h = human(o); rows, say = [], []
    for k, v in o.items():
        rows.append(dict(部位=k, 今=round(v, 2 if k == "頭身" else 0), 設定画=round(a[k]) if k in a else None, 人体の目安=round(h[k]) if k in h else None))
        if k in a and abs(v / a[k] - 1) > .06: say.append(f"{k}：設定画より {abs(v / a[k] - 1):.0%} {'大きい' if v > a[k] else '小さい'}（{v:.0f} → {a[k]:.0f}mm、今の {a[k] / v:.2f} 倍）")
        elif k not in a and k in h and abs(v / h[k] - 1) > .20: say.append(f"{k}：設定画の値が無く、人体の目安と {v / h[k] - 1:+.0%} 違う（{v:.0f}mm、目安 {h[k]:.0f}mm）。絵柄どおりか確かめる")
    for n, v, (x, y), t in relations(o):
        if not x <= v <= y: say.append(f"{n}：{v:.2f}（目安 {x}〜{y}）。{t}")
    return rows, say


def figure(b, rows=None, title="骨格と寸法"):
    """骨格の線・関節・寸法を書き込んだ図（正面と真横）"""
    import cv2
    from .flow import BLUE, GREEN, INK, RED, text
    from .flow import wire, polys
    V, F = polys(b.face); r = b.rig; o = body(b); h = human(o); S = (1240, 900); sp = 1.90; c = np.array([0, 0, o["身長"] / 2000 - .01]); T = np.full((len(F), 3), 244); im = wire(V, F, size=S, at=c, span=sp, tint=T, poles=False, line=.35); k = S[1] / sp; P = lambda p: (int(S[0] / 2 + p[1] * k), int(S[1] / 2 - (p[2] - c[2]) * k)); H = lambda n: r.H[r.i[n]]; L = [(18, 14, 30, title, (30, 34, 44))]; at = {q["部位"]: q for q in rows or ()}
    f = b.face; own = f.V[sum((f.W[n] for n in f.W if n in ("Middle3.L",)), np.zeros(len(f.V))) > .5]; tip = own[own[:, 1].argmax()]; bones = [("上腕", H("UpperArm.L"), H("Forearm.L"), RED), ("前腕", H("Forearm.L"), H("Hand.L"), BLUE), ("手の長さ", H("Hand.L"), tip, GREEN), ("太もも", H("UpperLeg.L"), H("LowerLeg.L"), RED), ("すね", H("LowerLeg.L"), H("Foot.L"), BLUE), ("足首の高さ", H("Foot.L"), H("Foot.L") * [1, 1, 0], GREEN)]
    for sg in (1, -1):
        for n, x, y, col in bones: x, y = x * [1, sg, 1], y * [1, sg, 1]; cv2.line(im, P(x), P(y), col, 5, cv2.LINE_AA); [cv2.circle(im, P(p), 7, (30, 34, 44), -1, cv2.LINE_AA) for p in (x, y)]
    for n in ("UpperArm", "UpperLeg"): cv2.line(im, P(H(n + ".L")), P(H(n + ".R")), INK, 3, cv2.LINE_AA)
    cv2.line(im, P(H("Pelvis")), P(b.landmarks["chin"] * [0, 0, 1]), INK, 3, cv2.LINE_AA); g = lambda n: f"{n} {o[n]:.0f}mm" + (f"\n設定画 {at[n]['設定画']}" if at.get(n, {}).get("設定画") else "") + (f"\n人体の目安 {h[n]:.0f}" if n in h else "")
    for n, x, y, col in bones[:3]: m = P((x + y) / 2); L.append((m[0] - 48, m[1] + 24 if n == "前腕" else m[1] - 88, 16, g(n), col))
    for n, x, y, col in bones[3:]: m = P((x + y) / 2); L.append((m[0] + 62, m[1] - 30, 16, g(n), col))
    L += [(24, 640, 16, f"身長 {o['身長']:.0f}mm　{o['頭身']:.1f}頭身\n頭 {o['頭（あご先〜頭頂）']:.0f}mm", (60, 66, 78)), (24, 710, 16, "\n".join(g(n).replace("\n", "　") for n in ("手のひらの幅", "足の長さ", "足の幅", "肩の関節の間", "股の関節の間")), (60, 66, 78)), (24, 862, 14, "人体の目安は、肩の高さが同じ人の値。絵柄で変えてある所は、設定画を優先する", (120, 126, 138))]; return text(im, L)


def standard(out=None):
    """目安の図：標準の3体型"""
    from PIL import Image
    from .core.base import Base
    from .core.geom import ROOT
    out = Path(out or ROOT / "docs/参考/骨格"); out.mkdir(parents=True, exist_ok=True); A = [figure(Base(n), title=f"骨格と寸法：{t}") for n, t in (("std_full", "標準"), ("std_full_small", "小柄"), ("std_full_tall", "長身"))]; Image.fromarray(np.concatenate(A)).save(out / "体型ごとの骨格.png")
    from .body.anatomy import figure as bones
    Image.fromarray(np.concatenate([bones(Base("std_full"), "骨と筋肉の目印：腕を横に上げた T字", 90.), bones(Base("std_full"), "肩甲骨の位置：腕を下ろしたとき（腕の骨は T字のまま）", 15., names=False)])).save(out / "骨と筋肉.png"); return [str(out / n) for n in ("体型ごとの骨格.png", "骨と筋肉.png")]


def run(project):
    from PIL import Image
    from .edit import Desk
    d = Desk(project); rows, say = compare(d.shot.b, d.folder); out = d.folder / "parts" / "寸法.png"; out.parent.mkdir(exist_ok=True); Image.fromarray(figure(d.shot.b, rows, f"骨格と寸法：{d.folder.name}")).save(out)
    from .body import anatomy as A
    o2 = out.with_name("骨と筋肉.png"); Image.fromarray(A.figure(d.shot.b, f"骨と筋肉の目印：{d.folder.name}")).save(o2); return dict(絵=[str(out), str(o2)], 肩とわき=A.shoulders(d.shot.b), 骨の深さ=A.check(d.shot.b), 直す所=say, 寸法=rows, 関係=[dict(関係=n, 今=round(v, 2), 目安=list(q), 意味=t) for n, v, q, t in relations(body(d.shot.b))])
