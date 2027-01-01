# Copyright (c) 2026 Lida
"""お尻の丸みと、ももとの境の線（付け根の線）を作る。form.json の {"seat": {...}} が使う。
左右それぞれに頂点のある2つの丸みにする。頂点は、横は内側から3分の1ほど、高さはお尻の中ほどより少し上。そこから下へ丸く回り込み、付け根の線でももへ折れ込む。線はまん中寄りがいちばん深く、外へ向かって上がりながら消える。
どれだけ出すかは、そのキャラクターの体の絵で決める（横と後ろの輪郭を、股の高さと縮尺をそろえて重ねる）。report の ratio は、大転子の横の軸から、後ろのいちばん出た所までと、下腹までの比。
人の体では 2 前後の資料があるが、細身のリダの体の絵では 1.55 だった。資料の 2 に合わせた版は、絵より 4cm 以上出ていた。土台の厚み（section の back_at）を先に絵へ合わせ、seat は丸みだけを足す。
断面の表（section）と帯の張り直し（blend）だけで作ると、いちばん出た所が角になり、そこから斜めにまっすぐももへ落ちて、境が無くなる。
場所は骨から決める（股関節の高さと、ももの長さ）。脚を上げると線は伸びて消えるので、後ろに {"raised": {"pose": "hip", ...}} を書いて、上げた姿勢の面を張り直す"""
import numpy as np
from .figure import ramp

KEYS = {"part", "center", "rise", "peak", "fold", "full", "dip", "ham", "arc", "width", "end", "side", "wave"}


def where(b):
    """骨から決めた標準の場所（cm）と、体の大きさの比 s（ももの長さ 38cm が 1）"""
    r = b.rig; h, k = (r.H[r.i[n]] * 100 for n in ("UpperLeg.L", "LowerLeg.L")); t = float(np.linalg.norm(h - k)); s = t / 38.
    return dict(peak=h[2] + .02 * t, fold=h[2] - .19 * t, x=float(h[0]), y=float(h[1]), s=s)


def validate(q):
    bad = set(q) - KEYS
    if bad: raise ValueError(f"seat に使えない項目があります: {', '.join(sorted(bad))}（使えるのは {', '.join(sorted(KEYS))}）")
    for n, lo, hi in (("full", -10, 30), ("part", 0, 100), ("center", 3, 9), ("rise", 4, 14), ("dip", 0, 12), ("ham", -5, 12), ("arc", 0, 3), ("width", .4, 4), ("side", 0, 10), ("wave", 10, 120)):
        if n in q and not lo <= float(q[n]) <= hi: raise ValueError(f"seat.{n} は {lo}〜{hi} で書いてください（今 {q[n]}）")
    if "peak" in q and "fold" in q and not float(q["peak"]) > float(q["fold"]) + 1: raise ValueError("seat.peak（いちばん出る高さ）は、fold（付け根の線の高さ）より 1cm 以上高くしてください")


def hold(a, h, low, s, u):
    """動かしてよい割合。股の近くの低い所（まん中寄り a cm、高さ h cm）は 0"""
    return 1 - (1 - ramp(a, 2.6 * u, 4.8 * u)) * (1 - ramp(h, low + 1.5 * s, low + 4 * s))


def table(b, q):
    """今の後ろの面を測り、丸みと付け根の線を足した断面の表 → (高さ cm, 横の位置 cm, 後ろへの出っ張り mm)"""
    from ..core.geom import Tree
    w = where(b); s = w["s"]; g = lambda n, v: float(q.get(n, v)); peak, low = g("peak", w["peak"]), g("fold", w["fold"]); full, part, dip, ham = (g(n, v) * s for n, v in (("full", 10), ("part", 72), ("dip", 4), ("ham", 0))); wide, arc, rise = (g(n, v) * s for n, v in (("width", 1.2), ("arc", 1.2), ("rise", 9)))
    f = b.face; u = w["y"] / 8.5; mid = g("center", 6.3) * u; Z = np.arange(low - 9.5 * s, peak + (rise + 1) * s, .5 * s); Y = np.arange(0, 13.01, 1.) * u      # u：横の比（股関節の幅）
    P = np.stack([np.full(Z.size * Y.size, -.5), np.tile(Y, Z.size) / 100, np.repeat(Z, Y.size) / 100], 1); H = -(Tree(f.V, f.T).ray(P, np.tile([1., 0., 0.], (len(P), 1)), .8)[0] - .5) * 1000; H = H.reshape(Z.size, Y.size); H[~np.isfinite(H) | (H < -60)] = np.nan; G = H.copy(); e0, e1 = q.get("end", [7.5, 12.5])
    for j, y in enumerate(Y):
        k = 1 - ramp(y, e0 * u, e1 * u); c = H[:, j]; ok = np.isfinite(c)
        if ok.sum() < 20: continue
        c = np.interp(Z, Z[ok], c[ok]); zf = np.interp(y / u, [2, 4, 7, 10, 12.5], [low + .8 * s, low + .2 * s, low, low + .5 * s + arc, low + 1.6 * s + 2 * arc]); at = lambda h: float(np.interp(h, Z, c)); out = (y - mid) / ((13 * u - mid) if y > mid else 1e9)
        puff = full * max(1 - out ** 2, 0) ** 1.5; cut = part * (1 - np.sqrt(max(1 - ((mid - y) / (1.07 * mid)) ** 2, 0))) if y < mid else 0.      # 外へは0へ、まん中へは円弧で落とす
        thigh = np.interp(Z, [low - 9.4 * s, low - 7.4 * s, low - 3.4 * s, low - .4 * s], [at(low - 9.4 * s), at(low - 7.4 * s) + .4 * ham, at(low - 3.4 * s) + ham, at(low - 1.4 * s) + .3 * ham])      # 線の下は、もも裏のゆるいふくらみへ続ける。flat は、頂点で上と下の面の傾きを0にそろえる分（そろえないと頂点の高さに横筋が出る）
        up = np.clip(1 - ((Z - peak) / (rise * s)) ** 2, 0, 1) ** 1.5 * (Z >= peak); top, bot = at(peak) + puff, float(np.interp(zf, Z, thigh)) - dip; r = np.clip((peak - Z) / (peak - zf), 0, 1); round_ = bot + (top - bot) * (1 - r ** 2.4) ** .6; under = thigh - dip * np.exp(-((zf - Z) / wide) ** 2)
        flat = -(at(peak + .5 * s) - at(peak - .5 * s)) / s * np.maximum(Z - peak, 0) * np.exp(-np.maximum(Z - peak, 0) / (3 * s)); t = np.where(Z >= peak, c + puff * up + flat, np.where(Z >= zf, round_, under)); t = c + (t - c) * np.where(Z >= zf + 2.5 * s, 1, k) - cut * ramp(Z, low + 1 * s, low + 3.5 * s) * (1 - ramp(Z, peak - 4 * s, peak + 5.5 * s))
        if y < 3.6 * u: m = np.flatnonzero(ok & (Z > low - 1 * s) & (Z < peak)); n = hold(y, Z[m], low, s, u); step = 3 * np.minimum(Z[m], low + 3 * s); F = np.maximum.accumulate(c[m] + n * (t[m] - c[m]) - step) + step; t[m] = c[m] + (F - c[m]) / np.maximum(n, .15)      # 谷の底は、下ほど前へ入る（上を深く掘りすぎると、底に棚ができて面が裏返る）
        G[:, j] = np.where(ok, t, np.nan)
    for r in G:      # 面の無い所（股のすき間）は、隣の値
        g = np.flatnonzero(np.isfinite(r)); r[:] = r[g[np.abs(g[None] - np.arange(len(r))[:, None]).argmin(1)]] if len(g) else 0.
    return Z, Y, G, dict(w, low=low, top=peak, arc=arc, u=u)


def report(b):
    """前後の比と、いちばん出た所 → {"ratio", "y", "z", "back", "front"}（cm）"""
    from ..core.geom import Tree
    w = where(b); s = w["s"]; f = b.face; t = Tree(f.V, f.T); hs = np.arange(w["fold"] + 1.5 * s, w["peak"] + 6 * s, .5); ys = np.arange(1., 13., .5) * w["y"] / 8.5; d = lambda P, sg: -(t.ray(P, np.tile([sg, 0., 0.], (len(P), 1)), .8)[0] - .5) * 100
    X = d(np.array([[-.5, y / 100, h / 100] for h in hs for y in ys]), 1.).reshape(len(hs), len(ys)); X[~np.isfinite(X)] = -99; i = np.unravel_index(X.argmax(), X.shape); fz = np.linspace(w["peak"] - 4 * s, w["peak"] + 1 * s, 9); F = d(np.c_[np.full(9, .5), np.zeros(9), fz / 100], -1.); F = float(F[np.isfinite(F)].max())
    return dict(ratio=round(float((X[i] + w["x"]) / (F - w["x"])), 2), y=float(ys[i[1]]), z=float(hs[i[0]]), back=round(float(X[i]), 1), front=round(F, 1))


def make(b, q):
    """b の体にお尻の丸みと付け根の線を作る。戻り値は、付け根の線の点 [前後, 左右, 高さ] cm（raised の at に書ける）"""
    from . import form
    from ..core.geom import Tree
    validate(q); Z, Y, G, w = table(b, q); s, u, low, arc = w["s"], w["u"], w["low"], w["arc"]; form.profile(b, Z, Y, G, "back", (-14, 14), 1.5 * s, at=True, fine=True, near=lambda a, h: hold(a, h, low, s, u))      # 股の近くの低い所は動かさない
    f = b.face; hz, hy = np.arange(low - 1 * s, low + 7 * s, .25), np.arange(0, 3.3, .4) * u; B = -(Tree(f.V, f.T).ray(np.array([[-.5, y / 100, h / 100] for h in hz for y in hy]), np.tile([1., 0., 0.], (hz.size * hy.size, 1)), .8)[0] - .5).reshape(hz.size, hy.size) * 100; B[~np.isfinite(B)] = 99.
    Q = f.V * 100; k = np.flatnonzero((np.abs(Q[:, 1]) < 2.8 * u) & (Q[:, 2] > low - 1 * s) & (Q[:, 2] < low + 5 * s) & (Q[:, 0] < -6 * s)); pull = 0.; B[B < 5 * s] = 99.      # 股の底が平らな体は、底の縁が谷より後ろに残って棚になる。すぐ上の面より前へ引く
    if len(k): j = np.abs(hy[None] - np.abs(Q[k, 1:2])).argmin(1); up = (hz[None] > Q[k, 2:3] + .2) & (hz[None] < Q[k, 2:3] + 2.2 * s); x = np.maximum(f.V[k, 0], -np.where(up, B[:, j].T, 99.).min(1) / 100); pull = float((x - f.V[k, 0]).max()) * 1000; f.V[k, 0] = x
    C = np.array([[3.4 * u, low + 1.4 * s], [5 * u, low + 1. * s], [8 * u, low + 1. * s], [11.5 * u, low + 1.6 * s + arc]]); d = Tree(f.V, f.T).ray(np.c_[np.full(4, -.5), C / 100], np.tile([1., 0., 0.], (4, 1)), .8)[0]; L = np.c_[(d - .5) * 100, C].round(2).tolist()
    S = [{"name": "付け根の線をならす", "path": L, "r": 13 * s, "smooth": 25, "ends": 0}]; side = float(q.get("side", 0))
    h = w["peak"]; S.append({"name": "丸みの外の縁をならす", "path": [[-3.5, 12.8 * u, h + 5 * s], [-5, 12.6 * u, h + 2 * s], [-5.5, 12.6 * u, h - 1.5 * s]], "r": 26 * s, "smooth": 60, "ends": 0})
    if pull > 1.5: S.append({"name": "谷の底の縁をならす", "path": [[-float(np.interp(low + 2.5 * s, hz, B[:, 1])) if B[:, 1].min() < 99 else -9 * s, .3 * u, low + 2.5 * s], [-10 * s, 1.8 * u, low + 2.7 * s]], "r": 20 * s, "smooth": 30, "ends": 0})
    if side:      # 大転子の後ろのくぼみ。盛った後にならすので、書いた深さの半分ほどになる
        p = [[-1.5, 14.8 * u, h + 3.5 * s], [-3, 14.6 * u, h + 1 * s], [-3, 14.8 * u, h - 1.5 * s]]; S += [{"name": "腰の横のくぼみ", "path": p, "r": 30 * s, "mm": -side * s, "ends": 0}, {"name": "腰の横のくぼみをならす", "path": p, "r": 38 * s, "smooth": 60, "ends": 0}]
    form.strokes(b, S); form.slide(b, [low - 4.4 * s, low + 3.6 * s], 40, y=[3 * u, 15 * u], x=[-20, -2])
    from . import polish      # 断面の表を当てた跡（表の刻みごとの細かい折れ）を消す。付け根の線だけは弱く磨いて残す
    wave = float(q.get("wave", 55)) * s; polish.make(b, {"z": [low - 10 * s, h + 12 * s], "wave": wave, "on": "back", "feather": 4 * s, "keep": [{"path": L, "r": 15 * s, "wave": min(wave, 32 * s)}]}); return L
