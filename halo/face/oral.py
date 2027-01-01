# Copyright (c) 2026 Lida
"""口の中（歯列・舌・口の袋の色）を、口の大きさから作る。何も書かなくても、どの顔にも同じ作り方が効く。
手順と寸法の図は docs/参考/顔ツール/歯の作り方.png（python -m halo.face.oral_sheet で作り直す）。検査は tests/face_teeth.py。

  P = oral.shapes(h)      h: blank.Head（表情 h.keys と、あごの回転 h.jaw を作った後） → {部品名: (V, T, col, keys)}
  c = oral.bag_color(h)   口の袋の点の色 (len(h.V), 3)。材質 Oral.Inner の色に掛ける
  C = oral.colors(h)      {"Oral.Inner": 色, "Mouth.Tongue": 色}

1. 上下の歯は、前歯から奥歯まで続くU字の歯列。標準は、1本ずつ区切らないなめらかな帯（split=0）。split を上げると、まん中の前歯の板と、犬歯・小臼歯2本・大臼歯2本の区切りが出る。口角より外まで続けるので、開いた口のどこからも列の端が見えない
2. 上の歯は頭に固定する（どの表情でも動かない）。下の歯と舌は、顎関節のまわりに回る（expr.JAW）。見える量は、唇の開き方だけで決まる
3. 上の歯の先は、閉じた唇の線より少し下。下の歯の先は、前歯で線より下、奥へ少し上がり、列の端で丸く下がる（端が四角く見えない）。上の歯は一部が見える程度にする：「あ」で開きの約1割、半分開いた口と大きい笑顔で約15%。奥へ行くほど短くして、口角の近くでは唇に隠す（参考：動画 Q2HcjqRwqIvqKuNK）。下の歯は下唇に沿った細い弧に見える
4. 舌は、下の歯の内側いっぱいの幅で、中ほどが盛り上がり、まん中に浅い溝
5. 口の中の色は TONES の5つから選ぶ
長さは、頭の高さ H と、口の幅の半分 M に対する比。h.oral_set に SET と同じ名前で書いた値だけ替わる。"""
import numpy as np
from ..core.geom import ss
from . import expr as E

TONES = {"暗い色": ("#431517", "#dc6b6f"), "中間": ("#6d3131", "#d0736e"), "明るいピンク": ("#c6625f", "#f99892"), "とても明るいピンク": ("#e1958a", "#fcb7aa"), "濃い赤": ("#ab3b3c", "#e6726e"), "葡萄色": ("#6a2b38", "#de7c84")}      # (口の中, 舌)
SET = dict(
    upper=1.,    # 上の歯が見える量の倍率。0 で、上唇の裏へ隠す
    lower=1.,    # 下の歯が見える量の倍率。0 で、下唇の裏へ隠す
    split=0.,    # 歯の1本ずつの区切り。0 で区切りのないなめらかな帯（標準）、1 で1本ずつ分かれて見える
    tongue=1.,   # 舌の盛り上がりの倍率。0 で平ら
    depth=1.,    # 奥の暗さ。0 で1色、1 が標準
    drawn=0.,    # 1 で、アニメの絵の口：上の歯は上唇の裏の薄い白い帯、下の歯は食いしばるときだけ見える、舌は手前の明るい丘と奥の暗い丘の2色、口の中は1色。光を受けない
    tone="明るいピンク")      # 口の中の色（TONES の名前）
ARCH = dict(half=1.12, deep=1.85, most=.103, gap=.0015)            # 歯列を上から見た形。half 幅の半分÷M、deep 奥行き÷M（most×H まで。口の袋の奥の壁を抜けない）、gap 前歯の外側と唇の裏のすき間÷H
UPPER = dict(out=0., tip=.0070, side=-.0110, root=.0280, thick=(.0085, .0150))      # out 上の歯の外側から内への距離、tip まん中の先が唇の線を越える量、side 奥歯の先が越える量（負は手前で止まる）、root 歯ぐきまでの高さ、thick 厚み（前歯, 奥歯）。どれも÷H
LOWER = dict(out=.0140, tip=-.0030, side=.0060, root=.0290, thick=(.0080, .0045))      # 下の歯は薄い帯。奥へ行くほど高く、細くなり、端は丸く下がる（四角い端を見せない）
TEETH = (0., .235, .345, .465, .595, .795, 1.)          # 歯の境目。まん中 0 から奥の端 1 までの、列に沿った長さの割合。最初の1つは左右でつながった板
DARK = (1., .97, .90, .80, .72, .68)                    # 口の袋の、手前から奥への明るさ
FLOOR = .25                                             # いちばん暗い所の下限


def setting(h):
    own = getattr(h, "oral_set", None) or {}; bad = [k for k in own if k not in SET]
    if bad: raise ValueError(f"口の中の設定 {'、'.join(bad)} はありません。使えるのは {'、'.join(SET)}")
    for k, v in own.items():
        if k == "tone":
            if v not in TONES: raise ValueError(f"口の中の色 {v!r} はありません。使えるのは {'、'.join(TONES)}")
        elif not isinstance(v, (int, float)) or isinstance(v, bool) or not np.isfinite(v) or not 0 <= v <= 2: raise ValueError(f"口の中の設定 {k} は 0〜2 の数で書いてください（{v!r}）")
    return SET | own


def colors(h):
    q = setting(h); a, b = TONES[q["tone"]]; return {"Oral.Inner": a, "Mouth.Tongue": b} | ({"Teeth.Upper": "#fcfafc", "Teeth.Lower": "#fcfafc"} if q["drawn"] else {})


BAND = dict(tip=(.0085, .0062), root=.045, span=1., low=(-.016, -.030), grit=(.0040, .0046), wide=1.28, crack=(.46, .43, .50))      # 絵の歯。tip 上の歯の先が唇の線より上にある量（まん中, 端で足す量）、root 歯の根元、span 上の歯の列の広がり、low 下の歯の先と根元、grit 食いしばったときの上下の先の高さ、wide 食いしばったときの列の広がり、crack かみ合わせの線の色。長さは÷H
HILL = dict(t=(0., .06, .12, .22, .36, .499, .501, .62, .74, .85, .93, 1.), x=(.022, .030, .058, .080), top=(-.009, -.0060, -.0005, .019, .012), wide=(.40, .66, .80, .80, .55), spread=.46, base=-.003, low=-.013, back=(.755, .612, .651))      # 絵の舌。t 手前 0 → 奥 1（.5 で色が替わる）、x 唇からの奥行き、top 盛り上がりの高さ、wide 幅の半分÷M、spread あごが開いたときに広がる割合、base 丘のすそ、low 底、back 奥の丘の色（手前の色に掛ける、画面の色で）


def _band(h, sign, tip, root, wide=1., bend=0., deep=.35):
    """絵の歯の列1つ。区切りのない白い帯。deep は列の奥行きの割合（浅いほど、斜めから見ても列の端が細く消える）。(点, 三角, 点の色)"""
    H, M, x0, mz = frame(h); C, N, t = arch(h); C = C.copy(); f_ = C[:, 0].max(); r_ = (f_ - C[:, 0]) * deep; w_ = h.V[h.bag[1]]; o_ = np.argsort(np.abs(w_[:, 1])); g_ = np.linspace(0, 1.4 * M, 60); back = np.interp(g_, np.abs(w_[o_, 1]), np.maximum.accumulate(w_[:, 0].max() - w_[o_, 0])); need = np.maximum(np.interp(g_, C[len(C) // 2:, 1], r_[len(C) // 2:]), back + (.0015 * H if deep < 1 else 0.)); curve = np.polyfit(np.r_[-g_[::-1], g_], np.r_[need[::-1], need], 6); fit = np.polyval(curve, np.abs(C[:, 1])); C[:, 0] = f_ - fit - max(float((need - np.polyval(curve, g_)).max()), 0.); s = np.linspace(-1, 1, 57); c = np.stack([np.interp(s, t, C[:, k]) for k in range(2)], 1); nn = np.stack([np.interp(s, t, N[:, k]) for k in range(2)], 1); nn /= np.linalg.norm(nn, axis=1, keepdims=True); y = c[:, 1] * wide; out = (UPPER if sign > 0 else LOWER)["out"]
    e = mz + (tip + bend * np.minimum(np.abs(y) / M, 1.2) ** 3) * H; g = np.full(len(s), mz + root * H); P = []
    for d, v in ((.0, .0), (.0, .045), (.0, .3), (.0, .7), (.001, .97), (.004, 1.), (.0085, 1.), (.0085, .5), (.0085, .0)): w = (out + d + (.0035 if sign > 0 and deep < 1 else 0.)) * H; P.append(np.stack([c[:, 0] - nn[:, 0] * w - .022 * v * H, y - nn[:, 1] * w, e + (g - e) * v], 1))
    V, T = _tube(np.stack(P, 1)); col = np.ones((len(s), 9, 3)); a = np.abs(s); k = ss(.30, .42, a) * (1 - ss(.70, .82, a)); col[:, 0] = 1 - (k[:, None] if sign > 0 else 0 * k[:, None]) * (1 - np.array(BAND["crack"])); return V, T, col.reshape(-1, 3)


def _hill(h):
    """絵の舌。奥へ行くほど高い丘で、正面から見ると、手前の明るい丘の上に、奥の暗い丘がのぞく。あごが開くと、すそだけが下がる"""
    from scipy.interpolate import PchipInterpolator as Pc
    q = HILL; H, M, x0, mz = frame(h); t = np.array(q["t"]); m = 44; a = np.linspace(0, 2 * np.pi, m, endpoint=False); at = (0., .12, .5, .85, 1.); X = x0 - H * Pc((0., .5, .85, 1.), q["x"])(t); top = mz + H * Pc(at, q["top"])(t); w = M * Pc(at, q["wide"])(t); base = np.minimum(mz + q["base"] * H, top - .001 * H); low = np.full(len(t), mz + q["low"] * H); low[:3] += np.array((.002, .001, 0.)) * H
    cy, cz = np.cos(a), np.sin(a); up = cz > 0; r = np.abs(cz) ** .9; y = w[:, None] * cy * np.where(up, 1., .55 + .45 * np.abs(cy)); z = np.where(up, base[:, None] + (top - base)[:, None] * r, base[:, None] + (low - base)[:, None] * r); V, T = _tube(np.stack([np.broadcast_to(X[:, None], y.shape), y, z], -1))
    V[:, 0] -= .014 * H * np.minimum(np.abs(V[:, 1]) / M, 1.3) ** 2      # 横ほど奥へ：口角のくぼみで、唇の外へ出ない
    J = E.turn(h, V); lift = np.broadcast_to(np.where(up, 1 - .88 * r, 1.), y.shape).ravel(); K = _jaw_keys(h, V); K["jawOpen"] = J * np.c_[np.ones(len(V)), np.ones(len(V)), lift] + np.c_[0 * lift, V[:, 1] * q["spread"], 0 * lift]; K["mouthGrit"] = np.zeros_like(V) - [.050 * H, 0, .004 * H]
    for k, g in (("mouthFrownLeft", 1), ("mouthFrownRight", -1)): K[k] = np.c_[0 * lift, -.26 * V[:, 1] * (V[:, 1] * g > 0), 0 * lift]      # 口角が下がると、口の横の肌が舌の前へ来る
    for k in ("mouthPucker", "mouthFunnel"): K[k] = np.c_[0 * lift, -.55 * V[:, 1], 0 * lift]      # すぼめた口では、舌も細くする（細くしないと、口の横の肌から出る）
    o = np.sqrt(np.maximum(1 - (2 * np.clip(t, .02, .98) - 1) ** 2, 0)) ** .7; f = 1 - t[:, None]; A = np.stack([np.broadcast_to((x0 - (.048 + .058 * t) * H)[:, None], y.shape), .45 * M * o[:, None] * cy, mz - .0135 * H + .0075 * H * o[:, None] * cz], -1).reshape(-1, 3); g = np.broadcast_to(f, y.shape).ravel()      # 舌を出す動きは、標準の舌と同じ
    K["tongueOut"] = A + E.turn(h, A) * .92 * E.TONGUE + np.c_[.075 * H * g, 0 * g, (.022 * g ** 2 + .026 * np.sin(np.pi * g)) * H] - V
    from ..core.geom import lin
    b = np.array([lin("#%02x%02x%02x" % tuple(int(round(v * 255)) for v in q["back"]))]).reshape(3); C = np.ones((len(t), m, 3)); C[t > .5] = b; return V, T, C.reshape(-1, 3), K


def _drawn(h, q):
    b = BAND; U = _band(h, 1, b["tip"][0], b["root"], b["span"], b["tip"][1]); D = _band(h, -1, *b["low"]); g = [_band(h, 1, b["grit"][0], b["root"], b["wide"], deep=1.)[0] - U[0], _band(h, -1, b["grit"][1], b["low"][1], b["wide"], deep=1.)[0] - D[0]]; return {"Teeth.Upper": (*U, {"mouthGrit": g[0]}), "Teeth.Lower": (*D, _jaw_keys(h, D[0]) | {"mouthGrit": g[1]}), "Tongue": _hill(h)}


def _tint(v, deep):
    """明るさ v（1 が材質の色のまま）→ 点の色。暗い所ほど deep の色みへ寄せる"""
    v = np.asarray(v, float)[..., None]; return np.clip(v * (1 - (1 - v) * (1 - np.asarray(deep, float)) * 2), 0, 1)


def _tube(P):
    """(列, 断面の点, 3) の、両端を閉じた管"""
    from .parts import tube
    return tube(P)


def frame(h):
    """口の中の寸法の元。(H, M, 唇のいちばん前 x, 唇の線の高さ z)"""
    p = h.V[h.mouth]; return h.h, float(np.abs(p[:, 1]).max()), float(p[:, 0].max()), float(p[:, 2].mean())


def arch(h, n=161):
    """歯列の外側の線（上から見たU字）。(n,2) の (前後, 左右) と、外向き (n,2)、まん中 0 → 端 ±1 の、長さの割合。唇の裏の壁より前へ出さない"""
    H, M, x0, _ = frame(h); a = np.linspace(-np.pi / 2, np.pi / 2, 1201); y = ARCH["half"] * M * np.sign(a) * np.abs(np.sin(a)) ** .85; x = -min(ARCH["deep"] * M, ARCH["most"] * H) * (1 - np.cos(a) ** .85)
    w = h.V[h.bag[1]]; k = np.abs(w[:, 1]) < .95 * M; q = np.abs(y); g = np.linspace(0, M, 9); near = np.array([w[k & (np.abs(np.abs(w[:, 1]) - v) < M / 6), 0].min() for v in g[:-1]]); wall = np.interp(q, g[:-1], np.minimum.accumulate(near))      # 唇の裏の、いちばん奥まった所
    x = x + float((wall - ARCH["gap"] * H - x)[q < .15 * M].min()); room = np.where(q < .9 * M, wall - ARCH["gap"] * H, np.inf); x = np.minimum(x, room); i_ = np.argsort(q, kind="stable"); x[i_] = np.minimum.accumulate(x[i_])      # まん中は唇の裏のすぐ後ろ。横は唇の裏の丸みに沿って下げる
    from scipy.ndimage import gaussian_filter1d
    need = 1.25 * (LOWER["out"] + LOWER["thick"][0]) * H      # 歯の内側の面が折れ重ならない、曲がりの半径の下限（内側の深さより大きく）
    for sig in (14, 20, 28, 40, 56, 80, 112):
        g_ = gaussian_filter1d(x, sig); X = g_ - max(float((g_ - room).max()), 0.); L = np.r_[0, np.cumsum(np.hypot(np.diff(X), np.diff(y)))]; s = L / L[-1] * 2 - 1; t = np.linspace(-1, 1, n); C = np.stack([np.interp(t, s, X), np.interp(t, s, y)], 1); d = np.gradient(C, axis=0); N = np.stack([d[:, 1], -d[:, 0]], 1); N /= np.linalg.norm(N, axis=1, keepdims=True); k = np.abs(np.diff(np.unwrap(np.arctan2(N[:, 1], N[:, 0])))) / np.linalg.norm(np.diff(C, axis=0), axis=1)
        if k[2:-2].max() * need <= 1: break
    return C, N, t


def _columns(m=(12, 6, 6, 6, 8, 8)):
    """歯1本ごとに列を割り当てた、列に沿った位置（-1〜1）"""
    s = [0.]
    for a, b, k in zip(TEETH, TEETH[1:], m): s += list(np.linspace(a, b, k + 1)[1:])
    s = np.array(s); return np.r_[-s[:0:-1], s]


def _tooth(s):
    """列に沿った位置 → (歯の番号, 歯の丸み 0 境目〜1 まん中)"""
    l = np.abs(s); i = np.clip(np.searchsorted(TEETH, l, "right") - 1, 0, len(TEETH) - 2); a, b = np.take(TEETH, i), np.take(TEETH, i + 1); u = np.where(i == 0, (s + b) / (2 * b), (l - a) / (b - a)); return i, 1 - np.abs(2 * u - 1) ** np.where(i == 0, 8., 3.)


def _teeth(h, sign, spec, amount, split=1.):
    """歯列1つ → (点, 三角, 点の色)。sign: 1 上の歯・-1 下の歯。断面は、先の外側から歯ぐきを回って先の内側まで"""
    H, M, x0, mz = frame(h); C, N, t = arch(h); s = _columns(); l = np.abs(s); c = np.stack([np.interp(s, t, C[:, k]) for k in range(2)], 1); nn = np.stack([np.interp(s, t, N[:, k]) for k in range(2)], 1); nn /= np.linalg.norm(nn, axis=1, keepdims=True); i, b = _tooth(s)
    hide = .006 if sign > 0 else .018; tip, side = [-hide + (spec[k] + hide) * amount for k in ("tip", "side")]; f = ss(.22, .92, l) if sign > 0 else np.clip((l - .12) / .88, 0, 1) ** 1.5; reach = tip + (side - tip) * f + np.where(i == 1, .0004, 0.) * b - (0. if sign > 0 else .0110) * ss(.62, 1., l) ** 1.5      # 先が唇の線を越える量（犬歯は少し長い）
    cut = (1 - b) * np.where(i == 0, .0008, .0005 if sign > 0 else .0028) + np.where(i == 0, .0005 * (np.abs(np.sin(np.pi * 2 * s / TEETH[1])) < .25), 0.); cut = cut * split      # 歯の境目の、先の切れ込み。上の歯は浅く（深いと、口角の近くで先だけが離れた粒に見える）
    e = mz - sign * (reach - cut) * H; g = mz + sign * spec["root"] * H * (1 - .40 * f); th = spec["thick"][0] + (spec["thick"][1] - spec["thick"][0]) * ss(.22, .60, l); dent = (1 - b) * np.where(i == 0, .0010, .0024) * split      # 先・歯ぐきの高さ、厚み、境目の溝
    ring = ((.0012, .00), (.0, .10), (.0, .45), (.0006, .82), (.0022, .92), (.0022, 1.), (None, 1.), (None, .45), (None, .04))      # (外側の線から内への距離、先 0 → 歯ぐき 1)。None は内側
    P = []
    end = np.clip((1 - l) / .02, 0, 1)      # 列の端の断面は、くぼみの無い、少しふくらんだ形にして、ふたが折り重ならないようにする
    lean = .010 if sign > 0 else .016      # 歯の根元は、まっすぐ後ろへ寝かせる（まっすぐだと、上は唇の裏の壁に触れ、下は口を開けたとき、あごの前へ突き抜ける）
    for d, v in ring: w = (spec["out"] + (th + (1 - end) * .0006 * (1 - (2 * v - 1) ** 2) if d is None else (d + dent * (v < .75)) * end + (1 - end) * .0006 * (2 * v - 1) ** 2)) * H; P.append(np.stack([c[:, 0] - nn[:, 0] * w - lean * v * H, c[:, 1] - nn[:, 1] * w, e + (g - e) * v], 1))
    V, T = _tube(np.stack(P, 1))
    shade = np.array([1., 1., .99, .95, .0, .0, .0, .80, .88])[None] * (1 - .20 * f[:, None]) * (1 - np.where(i == 0, .06, .20)[:, None] * min(split, 1.) * (1 - b[:, None]) ** 2); base = (.90, .90, .97) if sign > 0 else (.86, .88, .98); col = _tint(shade, base); gum = np.broadcast_to((.88, .46, .48), col.shape); k = np.isin(np.arange(len(ring)), (4, 5, 6)); col[:, k] = gum[:, k]
    if sign < 0: col[:, ~k] *= (.93, .94, .97)
    return V, T, col.reshape(-1, 3)


def _jaw_keys(h, V, k=1.):
    """下あごに固く付いた物の動き"""
    t = (getattr(h, "jaw_set", None) or {}).get("teeth", E.JAW["teeth"]); O = np.zeros_like(V); H = h.h; r = E.turn(h, V) * k
    return {"jawOpen": r * t, "tongueOut": r * E.TONGUE, "jawLeft": O + [0, .016 * H * k, 0], "jawRight": O - [0, .016 * H * k, 0], "jawForward": O + [.012 * H * k, 0, 0]}


def _tongue(h, q, n=27, m=44):
    """舌。先は下の前歯のすぐ裏、幅は下の歯の内側いっぱい。中ほどがなだらかに盛り上がり、上の面のまん中に浅い溝"""
    H, M, x0, mz = frame(h); C, N, s = arch(h); inn = C - N * ((LOWER["out"] + LOWER["thick"][0] + .004) * H); front = inn[len(inn) // 2, 0]; back = C[0, 0] - .10 * M; t = np.linspace(0, 1, n); a = np.linspace(0, 2 * np.pi, m, endpoint=False); X = front + (back - front) * t      # t: 先 0 → 根元 1
    o = np.argsort(inn[len(inn) // 2:, 0]); r = np.interp(X, inn[len(inn) // 2:, 0][o], np.abs(inn[len(inn) // 2:, 1])[o]); w = np.clip(r, .22 * M, .92 * M) * np.sqrt(np.clip(1 - (1 - np.clip(t / .30, .06, 1)) ** 2, 0, 1)) * (1 - .35 * ss(.8, 1., t) ** 2)
    cy, cz = np.cos(a), np.sin(a); top = cz > 0; y = w[:, None] * np.sign(cy) * np.abs(cy) ** .8; hill = -.0060 + (.0195 * ss(0., .50, t) - .0100 * ss(.70, 1., t)) * q["tongue"]; groove = np.exp(-(y / (.13 * M)) ** 2) * top * ss(.03, .25, t)[:, None]
    z = mz + np.where(top, (hill[:, None] + .0140) * np.abs(cz) ** .75 - .0140, -.0140 - .0080 * np.abs(cz)) * H - groove * .0026 * H * min(q["tongue"], 1.); V, T = _tube(np.stack([np.broadcast_to(X[:, None], y.shape), y, z], -1)); K = _jaw_keys(h, V)
    # 舌を出す動きは、細く平らな形で唇の間を通す
    o = np.sqrt(np.maximum(1 - (2 * np.clip(t, .02, .98) - 1) ** 2, 0)) ** .7; f = 1 - t[:, None]; A = np.stack([np.broadcast_to((x0 - (.048 + .058 * t) * H)[:, None], y.shape), .45 * M * o[:, None] * cy, mz - .0135 * H + .0075 * H * o[:, None] * cz], -1).reshape(-1, 3); g = np.broadcast_to(f, y.shape).ravel()
    K["tongueOut"] = A + E.turn(h, A) * .92 * E.TONGUE + np.c_[.075 * H * g, 0 * g, (.022 * g ** 2 + .026 * np.sin(np.pi * g)) * H] - V
    v = np.where(top, .86 + .14 * np.abs(cz) ** .7, .70)[None] * (1 - .25 * ss(.55, 1., t))[:, None] * (1 - .12 * groove); return V, T, _tint(v.ravel(), (1., .84, .86)), K


STEP = .12      # 歯列の先の高さが、隣の列でここまで変わったら欠けとみなす（歯の高さに対する比）。正しい形は .05 以下、欠けた見本は .2 以上


def step(V, up, n=36):
    """歯列に沿って、先の高さが隣の列でどれだけ変わるかの最大（歯の高さに対する比）。口の見え方によらず、欠けた歯・浮いた歯・抜けた歯が分かる"""
    y = V[:, 1] / np.abs(V[:, 1]).max(); k = np.abs(y) < .3; lean = np.linalg.lstsq(np.stack([np.ones(k.sum()), V[k, 2] - V[k, 2].mean(), y[k] ** 2], 1), V[k, 0], rcond=None)[0][1]; x = V[:, 0] - lean * V[:, 2]      # 根元を後ろへ寝かせた分を戻す（戻さないと、列の端で根元だけの組ができ、先と数え違える）
    a = np.arctan2(y, (x - x.min()) / np.ptp(x) + .02) if np.ptp(x) > np.abs(V[:, 1]).max() else y;      # 奥行きの浅い列（絵の歯）は、左右の位置で組に分ける
    e = np.quantile(a, np.linspace(0, 1, n + 1)); e[-1] += 1e-9; g = np.digitize(a, e) - 1; t = np.array([((-V[g == i, 2]) if up else V[g == i, 2]).max() for i in range(n) if (g == i).any()]); return float(np.abs(np.diff(t)).max() / np.ptp(V[:, 2]))


def bag_color(h):
    """口の袋の色。唇のすぐ内側は材質の色のまま、奥へ行くほど暗い。上の壁は、上唇の影で少し暗い"""
    q = setting(h); c = np.ones(len(h.V))
    if q["drawn"]: return np.ones((len(h.V), 3))
    r = [np.asarray(b) for b in h.bag]; back = np.setdiff1d(np.unique(h.F[h.patch == 11]), np.concatenate(r)); c[back] = DARK[-1]
    for a, b in enumerate(r[1:]): n = len(b); up = np.maximum(np.cos(2 * np.pi * np.arange(n) / n), 0); c[b] = DARK[a + 1] * (1 - (.12 if a < 2 else .05) * up)
    c = np.where(c < 1, np.maximum(c ** q["depth"], FLOOR), 1.); return _tint(c, (.96, .84, .88))


def _grit(h, V, sign):
    """食いしばるときの歯の動き（標準の歯）。口角まで届くよう横へ広がり、奥の歯の先を、かみ合わせの高さへ寄せる"""
    H, M, x0, mz = frame(h); a = np.minimum(np.abs(V[:, 1]) / M, 1.15) ** 2; return np.c_[0 * a, .26 * V[:, 1], -.0085 * H * a if sign > 0 else .0010 * H + .0040 * H * a]


def shapes(h):
    q = setting(h)
    if q["drawn"]: return {n: (V, T, c, {k: v for k, v in K.items() if np.abs(v).max() > 1e-7}) for n, (V, T, c, K) in _drawn(h, q).items()}
    U = _teeth(h, 1, UPPER, q["upper"], q["split"]); D = _teeth(h, -1, LOWER, q["lower"], q["split"]); g = [_grit(h, V, s) for V, s in ((U[0], 1), (D[0], -1))]; o = {"Teeth.Upper": (*U, {"mouthGrit": g[0]}), "Teeth.Lower": (*D, _jaw_keys(h, D[0]) | {"mouthGrit": g[1]}), "Tongue": _tongue(h, q)}
    return {n: (V, T, c, {k: v for k, v in K.items() if np.abs(v).max() > 1e-7}) for n, (V, T, c, K) in o.items()}


FOLLOW = dict(gap=.0140, hide=.0300, arc=.0300, power=4., span=.985, root=.105, lean=.055)      # 絵の上の歯を、上唇の縁のすぐ裏へ沿わせる寸法（目からあご先までの長さに対する比）。gap 唇の縁から奥への距離、hide 閉じた口で歯の先が唇の線より上にある量、arc 口角へ向けて足す量（power 乗。先の線が、まん中で太く口角で細い弧になる）、span 口の幅に対する列の長さ、root 歯の先から根元までの高さ、lean 根元を奥へ寝かせる量


def _along(X, s):
    """唇の縁の点の並び X の、長さの割合 s（-1 右の口角〜1 左の口角）の所を読む関数。休止の形で決めた割合を、どの表情の動きにも同じに使う（動きは足し算のまま）"""
    t = np.r_[0, np.cumsum(np.linalg.norm(np.diff(X, axis=0), axis=1))]; t = 2 * t / t[-1] - 1; i = np.clip(np.searchsorted(t, s, "right") - 1, 0, len(t) - 2); w = ((s - t[i]) / (t[i + 1] - t[i]))[:, None]; return lambda K: K[i] * (1 - w) + K[i + 1] * w


def follow(b, **own):
    """絵の上の歯を、上唇の縁のすぐ裏へ置き、唇が前後・左右へ動く分だけ一緒に動かす。b: style.Body。唇の形を全部決めた後、clench の前に使う。返り値は、唇の縁から歯の前面までの奥行き mm
    頭に固定したままだと、笑うほど唇だけが前と横へ出て、歯が奥に取り残される。正面では気づかず、斜めから見ると、歯が奥の口角の手前で切れて、暗いすき間が開く（リダの笑顔で5〜8mm）。
    高さは頭に固定する（唇が上がった分だけ歯が見える）。向きの補正（AFXF_）には、唇と同じだけ動く"""
    from .lipline import rims
    n = "Teeth.Upper"
    if n not in b.names or len(b.V(n)) != 57 * 9: return None
    q = FOLLOW | own; f, u = b.face, b.unit; up = rims(b)[0]; X = b.V(f)[up]; s = np.linspace(-q["span"], q["span"], 57); at = _along(X, s)
    L = at(X); d = np.gradient(L[:, :2], axis=0); k = np.ones(9) / 9; d = np.stack([np.convolve(np.pad(d[:, a], 4, "edge"), k, "valid") for a in (0, 1)], 1); N = np.stack([d[:, 1], -d[:, 0]], 1); N /= np.linalg.norm(N, axis=1, keepdims=True); N = N if N[28, 0] > 0 else -N
    v = np.array([0, .045, .3, .7, .97, 1., 1., .5, 0]); e = np.array([0, 0, 0, 0, .001, .004, .0085, .0085, .0085]); P = np.repeat(L[:, None], 9, 1); P[..., :2] -= N[:, None] * ((q["gap"] + q["lean"] * v + e) * u)[None, :, None]; P[..., 2] += ((q["hide"] + q["arc"] * np.abs(s) ** q["power"])[:, None] + q["root"] * v) * u; keys = {}
    for a in b.keys(f):
        K = b.key(f, a)[up]
        if a == "mouthGrit" or np.abs(K).max() < 1e-6: continue
        D = at(K)
        if not a.startswith("AFXF_"): D = D * [1, 1, 0]      # 高さは頭に固定する。唇と一緒に下げると、「あ」で歯が山なりに曲がり、斜めから鉤の形に見える
        keys[a] = np.repeat(D[:, None], 9, 1).reshape(-1, 3)
    b.put(n, P.reshape(-1, 3), {a: np.zeros((57 * 9, 3)) for a in b.keys(n)} | keys); return round(q["gap"] * u * 1000, 2)


def clench(b, span=.97, gap=.0016, root=.003, back=.0065):
    """絵の歯を、食いしばった唇（mouthGrit）の内側へ沿わせる。b: style.Body。口もとの形（唇の起伏・横顔・口の線）を全部決めた後に使う。
    歯の列は顎の丸みに沿うが、食いしばった唇は横へ大きく開いて、歯より外を回る。そのままだと、斜めから見て奥の口角の手前で歯が切れ、暗いすき間が開く。
    span 口の幅に対する歯の列の長さ（残りは口角の暗い所）／gap 唇の裏からのすき間 m／root 唇の線の裏へ隠す量 m（下の歯は口角へ向けて 0）／back 下の歯の、隠れる所を奥へ引く量 m（引かないと、下唇の下のくぼみから歯の根元が出る）。返り値は、書き換えた部品の名前"""
    from .lipline import rims
    f = b.face; up, lo = rims(b); X = b.V(f) + b.key(f, "mouthGrit"); done = []; s = np.linspace(-span, span, 57); v = np.array([0, .045, .3, .7, .97, 1., 1., .5, 0]); d = np.array([0, 0, 0, 0, .001, .004, .0085, .0085, .0085]) * b.unit
    line = lambda k: _along(b.V(f)[k], s)      # 休止の唇の割合で読む。食いしばった形の割合で読むと、向きの補正が別の点の動きになり、斜めで奥の端が唇からずれる
    hu, hl = line(up), line(lo); U, L = hu(X[up]), hl(X[lo]); M = (U + L) / 2; t = np.gradient(M[:, :2], axis=0); n = np.stack([t[:, 1], -t[:, 0]], 1); n /= np.linalg.norm(n, axis=1, keepdims=True); n = n if n[28, 0] > 0 else -n
    for name, R, g in (("Teeth.Upper", U, 1), ("Teeth.Lower", L, -1)):
        if name not in b.names or len(b.V(name)) != 57 * 9: continue
        V = b.V(name); a = np.clip(1.25 * v, 0, 1)[None, :, None]; P = M[:, None] * (1 - a) + R[:, None] * a; P[..., 2] += g * root * (1 - (g < 0) * ss(.3, .9, np.abs(s)))[:, None] * np.clip((v - .3) / .7, 0, 1); P[..., :2] -= n[:, None] * (gap + d + (back if g < 0 else 0.) * ss(.3, 1, v))[None, :, None]; h, k_ = (hu, up) if g > 0 else (hl, lo); b.put(name, keys={"mouthGrit": P.reshape(-1, 3) - V} | {a_: np.repeat(h(b.key(f, a_)[k_])[:, None], 9, 1).reshape(-1, 3) for a_ in b.keys(name) if a_.startswith("AFXF_") and a_ in b.keys(f)}); done.append(name)
    return done


def finish(h, info):
    """口の中の材質の色と、光を受けるかどうかを、素体の情報 info へ書く"""
    from ..core.geom import lin
    for n, c in colors(h).items(): info["materials"][n]["color"][:3] = [float(v) for v in lin(c)]
    for n in ("Oral.Inner", "Teeth.Upper", "Teeth.Lower", "Mouth.Tongue"): info["materials"][n].pop("flat", None); info["materials"][n].update({"flat": True} if setting(h)["drawn"] else {})


def refit(name, settings=None, out=None, root=None):
    """保存済みの素体（規則から作った頭）の、歯・舌・口の袋の色だけを作り直す。肌・目・骨・重み・ほかの表情は1つも変えない。
    settings: SET と同じ名前の値。書かなければ、前に素体へ記録した値か標準。out: 別の名前で書く（省くと同じ素体へ）。戻り値 書いたフォルダ"""
    import json, os, shutil
    from pathlib import Path
    from types import SimpleNamespace
    from ..core.geom import ROOT, lin
    from . import blank as B, parts as P
    root = Path(root or ROOT / "assets/base"); d = root / name; need = [d / f for f in ("base.json", "base.npz", "head.npz", "quads.npz")]; lost = [f.name for f in need if not f.is_file()]
    if lost: raise FileNotFoundError(f"素体 {name} に {'、'.join(lost)} がありません。口の中だけの作り直しは、halo.face で作った頭（head.npz のある素体）だけでできます")
    info = json.loads(need[0].read_text("utf8")); z = dict(np.load(need[1])); q = np.load(need[2]); split = np.load(need[3])["split"]; own = (settings if settings is not None else info.get("oral")) or {}; own = {k: v for k, v in setting(SimpleNamespace(oral_set=own)).items() if v != SET[k]}
    at = q["at"]; X = np.zeros((max(split.max(), at.max()) + 1, 3)); X[split] = z["0_V"]; h = B.Head(X[at], q["F"], q["patch"], q["ring"], {k: q[f"eye_{k}"] for k in "LR"}, q["mouth"], None, float(q["h"])); h.n0 = int(q["n0"]); h.bag = [q[f"bag_{a}"] for a in range(sum(k.startswith("bag_") for k in q.files))]; h.oral_set = own
    names = [p["name"] for p in info["parts"]]; K = {}
    for a, k in enumerate(info["parts"][0]["keys"]):
        if k in E.NAMES or k in E.MOOD or k == E.SEAL: Y = np.zeros((len(split), 3)); Y[z[f"0_k{a}i"]] = z[f"0_k{a}d"]; W = np.zeros_like(X); W[split] = Y; K[k] = W[at]
    miss = [k for k in (*E.NAMES, E.SEAL) if k not in K]; K |= {k: np.zeros((len(at), 3)) for k in miss}; h.keys = K
    h.jaw = _jaw(h, z, names.index("Teeth.Lower"), info)
    for n, (V, T, c, k) in shapes(h).items():
        i = names.index(n)
        for x in [x for x in z if x.startswith(f"{i}_")]: del z[x]
        info["parts"][i]["keys"] = list(k); z |= {f"{i}_V": V.astype(np.float32), f"{i}_T": T.astype(np.int32), f"{i}_uv": np.zeros((len(V), 2), np.float32), f"{i}_col": c.astype(np.float32), f"{i}_mat": np.zeros(len(T), np.uint8), f"{i}_W": np.ones((len(V), 1), np.float32)}
        for a, v in enumerate(k.values()): j = np.flatnonzero(np.abs(v).max(1) > 1e-7); z[f"{i}_k{a}i"], z[f"{i}_k{a}d"] = j.astype(np.int32), v[j].astype(np.float32)
    m = info["parts"][0]["mats"].index("Oral.Inner"); w = np.unique(z["0_T"][z["0_mat"] == m]); C = np.ones((len(X), 3)); C[at] = bag_color(h); z["0_col"] = z["0_col"].copy(); z["0_col"][w] = C[split[w]]
    for n in ("Oral.Inner", "Teeth.Upper", "Teeth.Lower", "Mouth.Tongue"): info["materials"][n]["vcol"] = True
    finish(h, info)
    info.pop("oral", None); info |= {"oral": own} if own else {}; o = root / (out or name)
    if o != d:
        if o.exists(): raise FileExistsError(f"{o} は既にあります。別の名前にしてください")
        shutil.copytree(d, o); info["name"] = out
    np.savez_compressed(o / "_base.tmp.npz", **z); os.replace(o / "_base.tmp.npz", o / "base.npz"); (o / "_base.tmp.json").write_text(json.dumps(info, ensure_ascii=False, indent=1), "utf8"); os.replace(o / "_base.tmp.json", o / "base.json"); return o


def _jaw(h, z, i, info):
    """あごの回転 (中心, 角度)。保存してある下の歯の、休止と jawOpen の位置から読む（どの設定で作った頭でも、同じ動きになる）"""
    k = info["parts"][i]["keys"].index("jawOpen"); P = z[f"{i}_V"].astype(float); D = np.zeros_like(P); D[z[f"{i}_k{k}i"]] = z[f"{i}_k{k}d"]; a = P[:, [0, 2]]; b = a + D[:, [0, 2]] / E.JAW["teeth"]; A, Q = a - a.mean(0), b - b.mean(0)
    t = np.arctan2((A[:, 1] * Q[:, 0] - A[:, 0] * Q[:, 1]).sum(), (A * Q).sum()); c, s = np.cos(t), np.sin(t); R_ = np.array([[c, s], [-s, c]]); ax = np.linalg.solve(np.eye(2) - R_, b.mean(0) - R_ @ a.mean(0)); return np.array([ax[0], 0, ax[1]]), float(t)


def main(a=None):
    import argparse
    p = argparse.ArgumentParser(prog="python -m halo.face.oral", description="保存済みの素体の、歯・舌・口の奥の色だけを作り直す"); p.add_argument("base", help="素体の名前"); p.add_argument("--out", help="別の名前の素体として書く")
    for k, v in SET.items(): p.add_argument(f"--{k}", **(dict(choices=list(TONES), help=f"口の中の色。標準 {v}") if k == "tone" else dict(type=float, help=f"標準 {v:g}（0〜2）")))
    a = p.parse_args(a); s = {k: getattr(a, k) for k in SET if getattr(a, k) is not None}; print(f"書きました: {refit(a.base, s or None, a.out)}")


if __name__ == "__main__": main()
