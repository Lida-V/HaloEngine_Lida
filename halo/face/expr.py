# Copyright (c) 2026 Lida
"""表情の動き（ARKit 52項目＋AFXF_Seal）を、目印と寸法から作る。長さは頭の高さ h に対する比。
動きは2種類だけ。どちらも、勾配を抑えて面が裏返らないようにする。
  bump    ある場所を中心にしたなめらかな山（口角・頬・眉・小鼻）。口の上下で同じ動きになるので、閉じた口は閉じたまま
  spread  縁（まぶた・唇）の点の行き先を、縁からの距離でまわりへ広げる"""
import numpy as np
from ..core.geom import ss
LR = ("Left", 1, "L"), ("Right", -1, "R")
NAMES = [f"{n}{s}" for n in ("browDown", "browOuterUp", "cheekSquint", "eyeBlink", "eyeLookDown", "eyeLookIn", "eyeLookOut", "eyeLookUp", "eyeSquint", "eyeWide", "mouthDimple", "mouthFrown", "mouthLowerDown", "mouthPress", "mouthSmile", "mouthStretch", "mouthUpperUp", "noseSneer") for s in ("Left", "Right")] + \
    ["browInnerUp", "cheekPuff", "jawForward", "jawLeft", "jawOpen", "jawRight", "mouthClose", "mouthFunnel", "mouthLeft", "mouthPucker", "mouthRight", "mouthRollLower", "mouthRollUpper", "mouthShrugLower", "mouthShrugUpper", "tongueOut"]
# 【エリース由来】F9 名前だけ。エリースのキーに合わせた
MOOD = [f"{n}{s}" for n in ("eyeBlinkSmile", "eyeLidAngry", "eyeLidSad") for s in ("Left", "Right")] + ["mouthGrit"]      # ARKit に無い目の動き：笑って閉じた目（上へふくらむ弧）、怒り（目頭の側を閉じる）、悲しみ（目尻の側を閉じる）。mouthGrit は、歯を食いしばって唇だけを開く口
SEAL = "AFXF_Seal"   # あごが開いたまま唇を閉じる動き。jawOpen×mouthClose の量で足す
# あごの開き方の標準（どの顔にも、何も書かなくても効く）。長さは頭の高さ h に対する比
#   drop  回転の中心を、顎関節（耳の穴の前）から下げる量。人のあごは、関節で回りながら関節ごと前へ滑るので、動き全体の中心は関節より下に来る
#   open  唇のすき間。reach: ただし、口からあご先までの長さのこの割合まで（あごの短い顔で開きすぎない）
#   ratio あご先が下がる量 ÷ 唇の開き。残りは、下唇があごに沿って滑る。1 に近いほど面長になる
#   teeth 下の歯と舌が受ける、あごの回転の割合
JAW = dict(drop=.092, open=.0707, reach=.527, ratio=.33, teeth=.97)


TONGUE = .58         # 舌を出す動きに含める、あごの開き（口を閉じたまま出すと、唇を突き抜けるため）


def bump(P, c, ry, rz=None):
    """中心 c (y,z) で 1、半径の外で 0 の山"""
    q = ((P[:, 1] - c[0]) / ry) ** 2 + ((P[:, 2] - c[1]) / (rz or ry)) ** 2; return np.maximum(1 - q, 0) ** 2


def spread(P, rim, D, up, down, near=None, side=None, p=4):
    """縁の動き D を点 P へ。近い縁ほど強く、縁から up（上側）・down（下側）離れると 0。near は縁の点ごとの、届く距離の割合、side は (点, 縁の点) ごとの重み"""
    O = np.zeros((len(P), D.shape[1])); seg = np.linalg.norm(rim - np.roll(rim, 1, 0), axis=1) + np.linalg.norm(rim - np.roll(rim, -1, 0), axis=1); d2 = ((P[:, None, 1:] - rim[None, :, 1:]) ** 2).sum(-1); d = np.sqrt(d2.min(1)); R = np.where(P[:, 2] > rim[:, 2].mean(), up, down)
    seg = np.broadcast_to(seg, d2.shape) if side is None else seg * side
    if near is not None: q = seg / np.maximum(d2, 1e-14) ** (p / 2); R = R * (q @ near) / q.sum(1)
    k = np.flatnonzero(d < R)
    w = seg[k] / np.maximum(d2[k], 1e-14) ** (p / 2); O[k] = (w @ D) / w.sum(1, keepdims=True) * ((1 - (d[k] / R[k]) ** 2) ** 2)[:, None]; return O


SAD = dict(corner=.20, top=.30, bow=2.2, most=.80)      # 悲しみのたれ目。corner 目尻が下がる量÷目の開き、top 下がり始める所（目頭 0 → 目尻 1）、bow 弧のふくらみ（1 で直線）、most まぶたが閉じる割合の上限


def sad(io, z, shut, up, op):
    """縁の点ごとの、上下の動き。上まぶたは、上がりきった所から目尻まで、一度も上がり直さない1つの弧で下ろす（目尻を留めたまま外側だけ閉じると、目尻の手前がへこんでS字に折れる）。目尻は、下まぶたの外側ごと下げる。目尻には上下2つの点があるので、低い方を基準にする（先に見つかった点を使うと、左右で違う目になる）"""
    q = SAD; far = io > io.max() - .02; end = z[far].min() - q["corner"] * op; k = np.argsort(io[up]); top = np.interp(q["top"], io[up][k], z[up][k]); u = np.clip((io - q["top"]) / (1 - q["top"]), 0, 1); line = top - (top - end) * u ** q["bow"]
    fall = -q["corner"] * op * ss(.45, 1., io) ** 1.5; e = .04 * op; low = lambda a, b: .5 * (a + b - np.sqrt((a - b) ** 2 + e * e)) + .5 * e; d = low(line, z) - z      # 元の弧と、下ろした弧の、低い方（つなぎ目はなめらかに）
    return np.where(up, np.maximum(d + .06 * shut * (1 - u), q["most"] * shut + fall), fall)


ANGRY = dict(top=.06, inner=.44, end=1.05, low=.10, most=.80, least=.46)      # 怒りの目。top 上まぶたの線の全体が下がる量÷目の開き、inner 上まぶたの線が目頭側で下がる量÷目の開き、end 下がらなくなる所（目頭 0 → 目尻 1）、low 下まぶたが上がる量、most・least 閉じる割合の上限と、目頭側で少なくとも閉じる割合（目頭が低い目では、線だけだと何も切れない）


def angry(io, z, shut, up, op, arc):
    """縁の点ごとの、上下の動き。上まぶたは、目頭側が低いまっすぐな線で切る（目頭の側だけを閉じると、内側がS字に折れる）。下まぶたは、少し上がる"""
    q = ANGRY; line = z[up].max() - op * (q["top"] + q["inner"] * np.maximum(1 - io / q["end"], 0)); e = .05 * op; a, b = line, z; d = .5 * (a + b - np.sqrt((a - b) ** 2 + e * e)) + .5 * e - z; a, b = d, q["least"] * shut * (1 - ss(.10, .85, io)); d = .5 * (a + b - np.sqrt((a - b) ** 2 + e * e)) + .5 * e; return np.where(up, np.maximum(np.minimum(d, 0), q["most"] * shut), q["low"] * op * arc)


GRIT = dict(wide=(1.19, 1.24), up=((.0070, .0080, .0098), (.0070, .0128, .0172)), low=((.0072, .0082, .0098), (.0072, .0080, .0100)), mid=.0035, end=(-.0005, .0030), round=2.7)
# 食いしばる口。まん中がくびれ、両端が丸く開いた形で、本人の左の端を大きく開く。(右, 左) の順。wide 幅÷口の半分の幅、up・low まん中・中ほど・端の近くの、上下へ開く量÷h、mid 口ごと上がる量、end 口角の高さ、round 端の丸み（2 で楕円、大きいほど四角い）


def grit(y, up, mw, h):
    """口の縁の点（左右の位置 y、上の縁か）→ 食いしばった口の縁の (左右, 高さ)。高さは休止の口の線の高さから"""
    from scipy.interpolate import CubicSpline
    q = GRIT; c = np.minimum(np.abs(y) / mw, 1.); a = (1 - c) * np.pi / 2; X = np.cos(a) ** (2 / q["round"]); Z = np.sin(a) ** (2 / q["round"]); left = y > 0; at = lambda v: CubicSpline((0, .55, .85, 1.), (*v, v[-1]), bc_type=((1, 0.), (2, 0.)))(X); pick = lambda k: np.where(left, at(k[1]), at(k[0])); e = np.where(left, q["end"][1], q["end"][0]) * ss(.5, 1., X)
    return np.sign(y) * mw * X * np.where(left, q["wide"][1], q["wide"][0]), h * (q["mid"] + e + np.where(up, pick(q["up"]), -pick(q["low"])) * Z)


def build(s, g):
    """s: blank.Head、g: 目印を返す関数 → s.keys"""
    from . import blank as B
    V, h, n = s.V, s.h, len(s.V); A = B._nb(s.F, n); used = lambda *k: np.isin(np.arange(n), s.F[np.isin(s.patch, k)]); K = s.keys = {}; skin = used(*range(10)); skin[s.ring] = False; front = skin & (V[:, 0] > g("eyeball_L")[0] - .10 * h); Z = np.zeros((n, 3))
    # 顔の面に沿って滑らせるための、ならした向き
    N = np.zeros((n, 3)); f = s.F[s.patch < 10]; c = np.cross(V[f[:, 2]] - V[f[:, 0]], V[f[:, 3]] - V[f[:, 1]])
    for i in range(4): np.add.at(N, f[:, i], c)
    for _ in range(6): N = N + A @ N
    N /= np.maximum(np.linalg.norm(N, axis=1, keepdims=True), 1e-12); nx = np.maximum(N[:, 0], .35)
    clear = np.ones(n)   # まぶたの縁では 0：頬や眉の動きが、まぶたを眼球から離さない
    for sd in "LR": clear *= ss(1.05, 1.75, B._oval(s, sd, V))
    high = np.ones(n)      # 眉を下げる動きは、まつ毛のある所へ届かせない（肌だけが動くと、まつ毛が沈む）
    for sd in "LR": high *= ss(1.20, 1.90, B._oval(s, sd, V))
    def slide(w, dy, dz, dx=0.): v = np.stack([-(N[:, 1] * dy + N[:, 2] * dz) / nx + dx, dy + 0 * w, dz + 0 * w], 1) * (w * front)[:, None]; return v

    # ---- 目
    for name, sg, sd in LR:
        r = s.eye[sd]; i, j = s.back[sd]; ball = s.ball[sd]; p = V[r]; C = B._closed(s, sd); mine = front & (sg * V[:, 1] > 0); t = B.RIM_ * h; y0, y1 = p[:, 1].min(), p[:, 1].max(); op = np.ptp(p[:, 2]); a, e = B._ends(p); q = (np.arange(len(p)) - a) % len(p) < (e - a) % len(p); up = q if p[q, 2].mean() > p[~q, 2].mean() else ~q; up[[a, e]] = False; arc0, arc = [np.maximum(1 - ((v - (y0 + y1) / 2) / ((y1 - y0) / 2)) ** 2, 0) for v in (p[:, 1], C[0][:, 1])]
        def lid(D, back=None, at=None, low=.085):   # D: 縁の動き (y,z)。眼球の丸みに沿って動かす。at を渡すと、その位置（閉じた縁）での丸みを使う
            w = np.zeros((n, 3)); k = np.flatnonzero(mine); w[k, 1:] = spread(V[k], p, D, .105 * h, low * h, .33 + .67 * arc0 ** .5); w[r, 1:] = D; X = V + w; m = np.abs(w).max(1) > 1e-8; u = np.zeros(n); u[k] = np.sqrt(((V[k][:, None, 1:] - p[None, :, 1:]) ** 2).sum(-1).min(1)); w[m, 0] = ((B._on(ball, X[:, 1], X[:, 2], t) - B._on(ball, V[:, 1], V[:, 2], t)) * np.exp(-(u / (.035 * h)) ** 2))[m]; X = V + w; m[r] = False; w[m, 0] += (np.maximum(B._on(ball, X[:, 1], X[:, 2], t) - X[:, 0], 0) * (1 - ss(B.CAP + .05, B.CAP + .3, B._oval(s, sd, X))))[m]
            for e, (a, u) in enumerate(((r, B.RIM_), (i, B.EDGE), (j, B.BACK))):
                if back: w[a] = back[e] - V[a]
                else: q = V[a] if at is None else at[e]; w[a, 1:] = D; w[a, 0] = B._on(ball, q[:, 1] + D[:, 0], q[:, 2] + D[:, 1], u * h) - B._on(ball, q[:, 1], q[:, 2], u * h)
            return w
        shut = C[0][:, 1:] - p[:, 1:]; K[f"eyeBlink{name}"] = lid(shut, C)
        end = np.isin(np.arange(len(p)), (a, e)); J = B._closed(s, sd, joy=True); K[f"eyeBlinkSmile{name}"] = lid(J[0][:, 1:] - p[:, 1:], J, low=.15)
        io = np.clip((sg * p[:, 1] - np.abs(p[:, 1]).min()) / np.ptp(p[:, 1]), 0, 1); K[f"eyeLidAngry{name}"] = lid(np.c_[0 * io, np.where(end, 0., angry(io, p[:, 2], shut[:, 1], up, op, arc0))]);      # io 目頭 0 → 目尻 1
        K[f"eyeLidSad{name}"] = lid(np.c_[0 * io, sad(io, p[:, 2], shut[:, 1], up, op)])
        z = lambda v: np.c_[0 * v, v]
        K[f"eyeSquint{name}"] = lid(z(op * arc * np.where(up, -.10, .20))); K[f"eyeWide{name}"] = lid(z(op * arc * np.where(up, .13, -.05)))
        K[f"eyeLookDown{name}"], K[f"eyeLookUp{name}"] = lid(z(-.06 * op * arc ** 2), at=C), lid(z(.05 * op * arc ** 1.5), at=C); K[f"eyeLookIn{name}"], K[f"eyeLookOut{name}"] = Z.copy(), Z.copy()
        # ---- 眉・頬・小鼻
        top = p[:, 2].max(); by = lambda v: (sg * v * h, top + .065 * h)
        K[f"browDown{name}"] = slide(bump(V, by(.080), .17 * h, .115 * h) * high, -sg * .012 * h, -.036 * h); K[f"browOuterUp{name}"] = slide(bump(V, by(.22), .14 * h, .11 * h) * clear, 0., .020 * h)
        K[f"cheekSquint{name}"] = slide(bump(V, (sg * .17 * h, p[:, 2].min() - .06 * h), .13 * h, .10 * h) * clear, 0., .012 * h); nb = g("nose_base"); K[f"noseSneer{name}"] = slide(bump(V, (sg * .035 * h, nb[2] + .02 * h), .07 * h, .09 * h) * clear, sg * .002 * h, .009 * h)
    K["browInnerUp"] = slide((bump(V, (.06 * h, V[s.eye["L"], 2].max() + .065 * h), .12 * h, .11 * h) + bump(V, (-.06 * h, V[s.eye["L"], 2].max() + .065 * h), .12 * h, .11 * h)).clip(0, 1.2) * clear, 0., .036 * h) + sum(slide(bump(V, (q * .24 * h, V[s.eye["L"], 2].max() + .065 * h), .11 * h, .10 * h) * high, 0., -.012 * h) for q in (1, -1))      # 困り眉：目頭側を上げ、目尻側を少し下げる

    # ---- 口
    r = s.mouth; p = V[r]; mw = np.abs(p[:, 1]).max(); nr = len(r); k = np.arange(nr); low = (k > nr / 4) & (k < 3 * nr / 4); c = np.abs(p[:, 1]) / mw; mz = p[:, 2].mean(); lens = np.maximum(1 - c ** 2, 0); ear = g("ear_L"); lip = front & (V[:, 2] < g("nose_base")[2] + .02 * h)
    near = used(3, 4, 5, 2) & ~used(1, 11) & (np.abs(V[:, 2] - mz) < .13 * h) & (V[:, 0] > p[:, 0].min() - .16 * h); T_ = lambda y, z: np.stack([np.ones_like(y), y ** 2, y ** 4 / h ** 2, z, z ** 2, z ** 3 / h, y ** 2 * z / h], -1); cf = np.linalg.lstsq(T_(V[near, 1], V[near, 2] - mz), V[near, 0], rcond=None)[0]; face = lambda P: T_(P[:, 1], P[:, 2] - mz) @ cf   # 口のまわりの、唇の無いなめらかな面
    def bag(v, dec=(1, .6, .25, 0)):   # 口の袋は唇に付いて動く
        for a, b in enumerate(s.bag[1:]): v[b] = v[r] * dec[a]
        return v
    def area(w, dy, dz, dx=0.):   # 上下の唇が一緒に動く。顔の丸みに沿って滑る
        v = np.stack([0 * w + dx, 0 * w + dy, 0 * w + dz], 1) * (w * (front | inner))[:, None]; m = np.abs(v[:, 1:]).max(1) > 0; v[m, 0] += (face(V[m] + v[m]) - face(V[m])); return v * deep[:, None]
    a = .002 * h + .5 * np.maximum(np.abs(V[:, 1]) - mw, 0); u = ss(-a, a, V[:, 2] - mz)[:, None]; tip = np.abs(p[:, 1]) > .999 * mw; apart = np.where(tip, 1., np.where(low, 1 - u, u)) + 1e-6   # 閉じた口では上下の縁が重なっているので、上の皮膚は上の縁だけに付ける
    o = np.argsort(np.abs(p[:, 1])); own = ss(-a, a, V[:, 2] - np.interp(np.abs(V[:, 1]), np.abs(p[o, 1]), p[o, 2]))[:, None]; own = np.where(tip, 1., np.where(low, 1 - own, own)) + 1e-6      # 上下の境を、その場所の口の線の高さで決める。口角の上がった口では、口角のすぐ下の皮膚を上の唇へ付けると、大きく開いたとき開きの中へ垂れる
    def lips(D, up=.075, down=.11, side=apart):   # 上下の唇が別々に動く
        v = np.zeros((n, 3)); q = np.flatnonzero(front); v[q] = spread(V[q], p, D, up * h, down * h, side=side[q]); v[r] = D; return bag(v)
    inner = np.zeros(n, bool); inner[np.concatenate(s.bag[1:3])] = True; deep = np.ones(n); deep[s.bag[2]] = .8
    xyz = lambda x, y, z: np.c_[0 * c + x, 0 * c + y, 0 * c + z]
    pull = .25 + .75 * ss(0., 1., np.abs(V[:, 1]) / mw)      # 笑い・への字は、口角を中心に動かす。まん中まで同じだけ動かすと、歯が見えすぎたり、切れ端になったりする
    o = np.argsort(np.abs(p[:, 1])); arch = np.interp(np.abs(V[:, 1]), np.abs(p[o, 1]), p[o, 2]) - p[np.abs(p[:, 1]).argmin(), 2]; wave = lambda r: (1 - np.cos(np.pi * np.clip(np.abs(V[:, 1]) / mw / r, 0, 1))) / 2; arch = max(float(arch.max()), 0.) * (wave(1.3) / ((1 - np.cos(np.pi / 1.3)) / 2)) ** 1.5; bow = wave(1.6)      # への字：休止の反りを打ち消してから、まん中から口角まで1つの弧で下げる（口角の手前で止まると、線の先が跳ねる。口角で急に止めると、細かい網目で肌が交わる）
    for name, sg, sd in LR:
        half = ss(-1.2 * mw, 1.2 * mw, sg * V[:, 1]); corner = bump(V, (sg * mw, mz), .13 * h, .12 * h) * half; e = ss(-.5, .5, sg * p[:, 1] / mw)
        K[f"mouthSmile{name}"] = area(corner, sg * .016 * h, .017 * h * pull);
        K[f"mouthFrown{name}"] = area(corner, -sg * .006 * h, -.022 * h * bow - 1.7 * arch);
        K[f"mouthDimple{name}"] = area(corner, sg * .010 * h, .003 * h, -.004 * h); K[f"mouthStretch{name}"] = area(corner, sg * .015 * h, -.004 * h)
        K[f"mouthPress{name}"] = area(bump(V, (sg * .5 * mw, mz), .09 * h, .05 * h) * half, sg * .002 * h, 0., -.004 * h)
        K[f"mouthUpperUp{name}"] = lips(xyz(.001 * h, 0, np.where(low, 0, .013 * h * lens * e))); K[f"mouthLowerDown{name}"] = lips(xyz(.001 * h, 0, np.where(low, -.014 * h * lens * e, 0)))
        K[f"mouth{name}"] = area(bump(V, (0, mz), .17 * h, .12 * h), sg * .016 * h, 0.)
        K[f"jaw{name}"] = Z.copy()
    W = bump(V, (0, mz), .15 * h, .11 * h); y = V[:, 1]; o = np.argsort(np.abs(p[:, 1])); curl = np.interp(np.abs(y), np.abs(p[o, 1]), p[o, 2] - p[np.abs(p[:, 1]).argmin(), 2])      # 休止の口の線の反り。すぼめる口は、これを平らに戻してから、口角も一緒に下げ、上下へ楕円に開く（戻さないと、口角の上がったV字になる）
    Wf = 1 - ss(mw / (.15 * h), 1.05, np.hypot(y / (.15 * h), (V[:, 2] - mz) / (.11 * h)))      # 口の幅の中は、同じ量だけ動かす（山形だと、まん中だけ下がって上唇が垂れ、下がとがる）
    hole = lambda zc, up, dn: lips(xyz(0, 0, np.where(low, -dn * lens ** .5, up * (.65 * lens ** .5 + .6 * lens ** 2)) * h)) + area(Wf, 0., -curl + zc * h)      # zc 口角、up・dn そこから上唇を上げる量・下唇を下げる量
    K["mouthPucker"] = area(Wf, -.58 * y, 0., .016 * h) + hole(-.0075, .0050, .0030);      # 上唇も少し下げて、歯を隠す。開きはあごで作る（唇だけを開くと、下の歯が見える）
    K["mouthFunnel"] = area(Wf, -.52 * y, 0., .014 * h) + hole(-.0050, .0048, .0010)      # 「お」の開きはあごで作る。唇だけを引くと、歯が大きく見える
    K["mouthShrugLower"] = area(bump(V, (0, mz - .035 * h), .12 * h, .075 * h), 0., .009 * h, .002 * h); K["mouthShrugUpper"] = area(bump(V, (0, mz + .02 * h), .12 * h, .065 * h), 0., .007 * h, .002 * h)
    K["mouthRollLower"] = lips(xyz(np.where(low, -.006 * h * lens, 0), 0, 0), .05, .05); K["mouthRollUpper"] = lips(xyz(np.where(low, 0, -.004 * h * lens), 0, 0), .05, .05)
    gy, gz = grit(p[:, 1], ~low, mw, h); q = np.c_[0 * gy, gy - p[:, 1], mz + gz - p[:, 2]]; q[:, 0] = face(p + q) - face(p) + .001 * h; K["mouthGrit"] = lips(q, .085, .11, own)
    ck = lambda q: bump(V, (q * .17 * h, mz + .03 * h), .13 * h, .11 * h) * front; w = ck(1) + ck(-1); K["cheekPuff"] = N * (w * .018 * h)[:, None] * (1 - .7 * bump(V, (0, mz), .09 * h, .06 * h))[:, None]; K["mouthClose"] = area(W, 0., 0., .001 * h); K["tongueOut"] = Z.copy()

    # ---- あご：下唇とあご先は付け根のまわりに回り、上あごと首の輪は動かない。間はなめらかに
    # 標準は JAW。s.jaw_set に同じ名前で書いた値だけ替わる（drop・open は m）
    js = getattr(s, "jaw_set", None) or {}; zc = g("chin")[2]; gap_ = js.get("open", min(JAW["open"] * h, JAW["reach"] * (mz - zc))); s.hinge = np.array([ear[0] + .02 * h, 0, ear[2]]); ax = s.hinge - [0, 0, js.get("drop", JAW["drop"] * h)]; s.jaw = (ax, gap_ / np.hypot(p[0, 0] - ax[0], p[0, 2] - ax[2])); m_ = np.abs(p[:, 1]) < .2 * mw; lo_, up_ = [turn(s, p[m_ & q]).mean(0)[2] for q in (low, ~low)]; wc = float(np.clip(js.get("ratio", JAW["ratio"]) * (-lo_ - .04 * up_) / -turn(s, np.asarray(g("chin"), float)[None])[0, 2], .1, 1.)); still = used(0, 2, 6, 7, 8); still[s.ring] = True; still[r] = False; w = np.zeros(n); fx = still.copy(); fx[r] = True; ov = lens ** .6; lv = np.where(low, .45 + .55 * ov, .45 - .49 * ov); w[r] = lv; chin = used(5) & (np.abs(V[:, 1]) < .09 * h); w[chin] = wc; fx |= chin
    w[chin] += (1 - wc) * ss(zc + .03 * h, mz - .01 * h, V[chin, 2])      # 下唇からあご先まで、動く量をなめらかに減らす（段があると、下唇のすぐ下の皮膚が唇の手前へ折り重なる）
    for a, b in enumerate(s.bag[1:]): w[b] = np.where(low, lv + (1 - lv) * .0, lv * (1 - .1 * a)); fx[b] = True
    w = B._solve(A, fx, w); K["jawOpen"] = turn(s, V) * w[:, None]
    # 下唇の下の皮膚は縮んで寝るので、口の中の壁を奥と上へ逃がす。逃がさないと、壁が皮膚の手前へ突き抜ける
    room = np.where(low, .35 + .65 * lens, 0) * gap_
    for a, b in enumerate(s.bag[1:]): K["jawOpen"][b] += np.c_[-(.06 if a == 0 else .15) * room, 0 * room, (0. if a == 0 else .15) * room]
    edge = ss(.75, 1., c) * gap_      # 口角では、壁の端が皮膚の外へ点になって出やすいので、内と奥へ寄せる
    for b in s.bag[1:]: K["jawOpen"][b] += np.c_[-.10 * edge, -np.sign(p[:, 1]) * .12 * edge, 0 * edge]
    q = K["jawOpen"]; opp = (nr - k + nr // 2) % nr; gap = (p + q[r])[opp] - (p + q[r]); D = gap * np.where(low, .70, .28)[:, None]; D[:, 1] = 0; K[SEAL] = lips(D, .07, .12)
    for b in s.bag[1:]: K[SEAL][b, 0] = -.012 * h * lens
    K["tongueOut"] = K["jawOpen"] * TONGUE + lips(xyz(0, 0, np.where(low, -.015 * h * lens, 0)))   # 下唇も少し下げて、途中でも舌の通り道を空ける
    # 横・前へのずれは、下あごだけ。口は上下の唇が一緒に、少し付いて来る
    m = np.where(used(1) | (np.arange(n) >= s.n0), .45, 0.); side = np.where(w > 0, np.minimum(w, 1), 0); side[used(1) | used(11)] = .45; side = B._solve(A, still | used(1) | used(11) | chin, np.where(chin, 1., side)) * (V[:, 2] < g("nose_base")[2] + .05 * h)
    for a, b in enumerate(s.bag[1:]): side[b] = side[r] * (1, .8, .6, .5)[a]
    side[used(10)] = 0
    K["jawLeft"], K["jawRight"], K["jawForward"] = side[:, None] * [0, .016 * h, 0], side[:, None] * [0, -.016 * h, 0], side[:, None] * [.016 * h, 0, 0]
    s.keys = {k: K[k] for k in NAMES + MOOD + [SEAL]}


def turn(s, P, a=1.):
    """下あごと一緒に回る点の動き。a=1 で jawOpen"""
    ax, th = s.jaw; th = th * a; d = P - ax; c, q = np.cos(th), np.sin(th); return d @ np.array([[c, 0, -q], [0, 1, 0], [q, 0, c]]) - d
