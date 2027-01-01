# Copyright (c) 2026 Lida
"""歯・舌・口の中の作り方の参考図を、実際の素体から描く。寸法も図も今の oral.py の結果なので、作りを変えたら描き直す。
   python -m halo.face.oral_sheet [素体] [出力.png]      既定 std_full → docs/参考/顔ツール/歯の作り方.png"""
import sys
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw
from ..core import fonts
from ..core.base import Base
from ..core.geom import ROOT
from . import expr as E, oral, oral_view as W
INK, SUB, BLUE, GREEN, RED, PAPER = (30, 36, 52), (92, 100, 120), (44, 92, 170), (16, 128, 104), (190, 62, 66), (255, 255, 255)
font = lambda n, b=False: fonts.font(n, b, "meiryob.ttc" if b else None)


def _cut(V, T, ax, at):
    """部品を ax = at の面で切った線分 (n,2,3)"""
    A = V[T]; o = []
    for i, j, k in ((0, 1, 2), (1, 2, 0), (2, 0, 1)):      # 1点だけ反対側にある三角
        s = A[:, :, ax] > at; q = (s[:, i] != s[:, j]) & (s[:, i] != s[:, k]); a = A[q]; u = lambda m: a[:, i] + ((at - a[:, i, ax]) / (a[:, m, ax] - a[:, i, ax]))[:, None] * (a[:, m] - a[:, i]); o.append(np.stack([u(j), u(k)], 1))
    return np.concatenate(o)


def _loops(S):
    """線分をつないで、閉じた輪の一覧にする"""
    k = lambda p: tuple(np.round(p * 1e6).astype(int)); G = {}
    for a, b in S: G.setdefault(k(a), []).append((k(b), b)); G.setdefault(k(b), []).append((k(a), a))
    R, seen = [], set()
    for s in G:
        if s in seen: continue
        c, L = s, []
        while True:
            seen.add(c); n = [(q, p) for q, p in G[c] if q not in seen]
            if not n: break
            c = n[0][0]; L.append(n[0][1])
        if len(L) > 4: R.append(np.array(L))
    return R


def sheet(name="std_full", out=None):
    b = Base(name); q = np.load(ROOT / "assets/base" / name / "head.npz"); H = float(q["h"]); m = q["V"][q["mouth"]]; M = float(np.abs(m[:, 1]).max()); o = np.array([m[:, 0].max(), 0, m[:, 2].mean()]); U, D, G = (b.parts[n] for n in ("Teeth.Upper", "Teeth.Lower", "Tongue")); f = b.face; ear = np.asarray(__import__("json").loads(str(q["marks"]))["ear_L"], float); mm = lambda v: f"{v * 1000:.1f}mm"
    I = Image.new("RGB", (1680, 2060), (236, 240, 246)); d = ImageDraw.Draw(I); d.text((40, 26), "歯・舌・口の中の作り方", INK, font(36, True)); d.text((42, 78), f"素体 {name} の実際の形から描いた図。H＝頭の高さ {mm(H)}、M＝口の幅の半分 {mm(M)}。値は halo/face/oral.py、検査は tests/face_teeth.py", SUB, font(18))
    def box(x, y, w, h, t): d.rounded_rectangle((x, y, x + w, y + h), 14, PAPER); d.text((x + 20, y + 14), t, BLUE, font(23, True)); return x, y
    def text(x, y, L, c=INK, n=18): [d.text((x, y + i * int(n * 1.6)), t, c, font(n)) for i, t in enumerate(L)]
    def arrow(a, b_, c): d.line((*a, *b_), c, 3); v = np.subtract(b_, a) / max(np.hypot(*np.subtract(b_, a)), 1e-6); [d.line((*b_, *(np.array(b_) - 12 * v + s * 6 * np.array([-v[1], v[0]]))), c, 3) for s in (1, -1)]
    # 1 上から
    X, Y = box(30, 120, 800, 560, "1　上から見た歯列：前歯から奥歯まで続くU字"); s = 9200; at = lambda p: (X + 280 + p[1] * s, Y + 150 - (p[0] - o[0]) * s)
    for p, z, c, e in ((U, o[2] + .016 * H, (222, 232, 252), BLUE), (D, o[2] - .016 * H, (212, 242, 232), GREEN)):
        for r in _loops(_cut(p.V, p.T, 2, z)): d.polygon([at(v) for v in r], c, e, 2)
    for r in _loops(_cut(f.V, f.T, 2, o[2] + .004)):
        r = r[(np.abs(r[:, 1]) < .030) & (r[:, 0] > o[0] - .045)]
        if len(r) > 12: d.line([at(v) for v in r[np.argsort(r[:, 1])] if v[0] > o[0] - .02 and abs(v[1]) < 1.32 * M], (214, 150, 130), 3)
    w, l = np.abs(U.V[:, 1]).max(), np.ptp(U.V[:, 0]); a, c = at((U.V[:, 0].min() - .002, -w)), at((U.V[:, 0].min() - .002, w)); d.line((*a, *c), INK, 2); d.text(((a[0] + c[0]) / 2, a[1] + 16), f"幅 {mm(2 * w)}（口の幅の {w / M:.2f} 倍）", INK, font(17), anchor="mm")
    text(X + 520, Y + 80, ["青：上の歯　緑：下の歯", "", "・1本ずつ区切らない、", "　なめらかな帯（標準）", "・下の歯は奥ほど細い", f"・奥行き {mm(l)}", f"　（M の {l / M:.2f} 倍）", "・口角の外まで続ける。", "　列の端を、開いた口から", "　見せない", "・前歯は、唇の裏のすぐ後ろ", "・下の歯は、上の歯の内側"])
    # 2 横から
    X, Y = box(850, 120, 800, 560, "2　横から見た断面：上の歯は固定、下の歯と舌は顎関節で回る"); s = min(3700, 560 / (o[0] - ear[0])); at = lambda p: (X + 660 + (p[0] - o[0]) * s, Y + 285 - (p[2] - o[2]) * s); ax = None
    J = D.keys["jawOpen"]; P = D.V[:, [0, 2]]; Q = P + J[:, [0, 2]]; u, _, v = np.linalg.svd((P - P.mean(0)).T @ (Q - Q.mean(0))); R = (u @ v).T; ax = np.linalg.solve(np.eye(2) - R, Q.mean(0) - R @ P.mean(0)); th = np.degrees(np.arctan2(R[1, 0], R[0, 0]))
    for p, k, c, e in ((D, 0, None, (170, 205, 194)), (G, 0, None, (232, 190, 186)), (D, 1, (212, 242, 232), GREEN), (G, 1, (250, 206, 200), RED), (U, 0, (222, 232, 252), BLUE)):
        for r in _loops(_cut(p.V + k * p.keys.get("jawOpen", 0 * p.V), p.T, 1, .0005)): d.polygon([at(v) for v in r], c, e, 2)
    V = f.V + f.keys["jawOpen"]
    for k, c in ((f.V, (228, 200, 188)), (V, (170, 96, 80))): [d.line((*at(a), *at(b_)), c, 2) for a, b_ in _cut(k, f.T, 1, .0005) if min(a[0], b_[0]) > o[0] - .055 and -.040 < (a[2] + b_[2]) / 2 - o[2] < .036]
    for p, t, c in ((ear, "耳の穴", SUB), (np.array([ax[0], 0, ax[1]]), "回る中心", RED)): e = at(p); d.ellipse((e[0] - 7, e[1] - 7, e[0] + 7, e[1] + 7), c); d.text((e[0] + 14, e[1]), t, c, font(17), anchor="lm")
    e = at((o[0] - .012, 0, o[2] - .008)); arrow((e[0] + 80, e[1] + 6), (e[0] + 58, e[1] + 72), GREEN); text(X + 22, Y + 452, [f"・上の歯は頭に付け、どの表情でも動かさない　・下の歯と舌は同じ中心のまわりに {abs(th):.0f}度 回る", "・中心は顎関節（耳の穴の前）の少し下。人のあごが、回りながら前へ滑るのに合わせる", "・薄い線：閉じた口　濃い線：「あ」。唇の線の下へ、上の歯の先が少し出る"], n=16)
    # 3 正面の寸法
    X, Y = box(30, 700, 800, 480, "3　「あ」の見え方の寸法"); n = 380; sz = .044; A = W.shot(b, {"jawOpen": 1.}, size=sz, n=n); I.paste(Image.fromarray(A), (X + 20, Y + 70)); r = W.measure(b, {"jawOpen": 1.}); g = lambda z: Y + 70 + n / 2 - (z - (o[2] - .008)) / sz * n; top = float((m[:, 2].mean() + 0)); hi = b.landmarks["mouth"][2] + float(f.keys["jawOpen"][:, 2].max()); lo = hi - r["open_mm"] / 1000; k = X + 20 + n + 24
    for z0, z1, t, c in ((hi, lo, f"開き {r['open_mm']:.1f}mm", INK), (hi, hi - r["upper"] * r["open_mm"] / 1000, f"上の歯 {r['upper']:.0%}", BLUE), (lo + r["lower"] * r["open_mm"] / 1000, lo, f"下の歯 {r['lower']:.0%}", GREEN)): d.line((k, g(z0), k, g(z1)), c, 4); [d.line((k - 7, g(z), k + 7, g(z)), c, 3) for z in (z0, z1)]; d.text((k + 14, (g(z0) + g(z1)) / 2 + (14 if c == INK else 0)), t, c, font(17), anchor="lm"); k += 0 if c == INK else 0
    text(X + 560, Y + 80, ["・上の歯は一部が見える程度", "・下の歯は、下唇に沿った", "　細い弧。端は丸く下がる", "・舌は下の歯の内側いっぱい", "　まん中に浅い溝", "・歯ぐきは見せない"], n=17)
    # 4 笑顔
    X, Y = box(850, 700, 800, 480, "4　笑顔：上の歯は、まん中が見え、両端は唇に隠れる"); n = 240; S1 = W.MOUTHS["笑顔"]
    for i, (t, y, p) in enumerate((("正面", 0, 0), ("45度", 45, 0), ("下から", 0, -25))): I.paste(Image.fromarray(W.shot(b, S1, y, p, n=n)), (X + 20 + i * 256, Y + 70)); d.text((X + 140 + i * 256, Y + 330), t, INK, font(17), anchor="mm")
    r = W.measure(b, S1); text(X + 22, Y + 356, [f"・上の歯の幅は、開きの幅の {r['span']:.0%}。まん中だけの白い塊や、離れた切れ端にしない", "・歯の形を表情ごとに変えない。見える量は、唇の動きで決まる", "・口角を上げ、唇のまん中はあまり上げない（上げると歯が出すぎる）"], n=17)
    # 5 口の形
    X, Y = box(30, 1200, 1620, 560, "5　口の形ごとの見え方（途中の形も必ず見る）"); I.paste(W.grid(b, {k: v for k, v in W.MOUTHS.items()}, views=[v for v in W.VIEWS if v[0] in ("正面", "45度")], n=186), (X + 20, Y + 60)); text(X + 22, Y + 478, ["・閉じた口では何も見えない　・確認は、正面・左右45度・75度・上下から、0・25・50・75・100% で。口だけを画面いっぱいに拡大して見る"], n=17)
    # 6 色
    X, Y = box(30, 1780, 1620, 250, "6　口の中の色（5つから選ぶ。oral の tone）"); n = 150
    from ..core.geom import lin
    keep = [(x, x.color) for p in (f, G) for x in p.mats if x.kind in ("oral", "tongue")]
    for i, (t, (c0, c1)) in enumerate(oral.TONES.items()):
        for x, _ in keep: x.color = tuple(lin(c0 if x.kind == "oral" else c1))
        I.paste(Image.fromarray(W.shot(b, {"jawOpen": 1.}, size=.036, n=n)), (X + 20 + i * 316, Y + 60)); w_ = t.replace("明るい", "\n明るい", 1) if t.startswith("とても") else t; d.multiline_text((X + 182 + i * 316, Y + 90), w_, INK, font(17), spacing=8); d.text((X + 182 + i * 316, Y + 124), "標準" if t == oral.SET["tone"] else "", BLUE, font(17, True))
    for x, c in keep: x.color = c
    out = Path(out or ROOT / "docs/参考/顔ツール/歯の作り方.png"); out.parent.mkdir(parents=True, exist_ok=True); I.save(out); return out


if __name__ == "__main__": print(sheet(*sys.argv[1:3]))
