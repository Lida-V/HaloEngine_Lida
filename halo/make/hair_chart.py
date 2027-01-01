# Copyright (c) 2026 Lida
"""髪の設計図（assets/hair/<名前>.json）から髪を組む。
設計図は、頭と位置の合った絵（face/turn.py の配置図へ髪だけを描かせた物）の目盛りから読んだ mm。
  hull  正面・真横・後ろの外形から作る、髪の面。高さごとの前・半幅・後ろ
  front 前髪の房。正面の絵での左右の縁   side 横髪の房。真横の絵での前後の縁（左右は鏡）
  fall  後ろ髪。高さごとの半幅と奥行き   braid 後頭部を回る編み込みの通り道
房は、2本の縁の間に張ったレンズ形の閉じた立体。縁が絵の線と一致するので、形の癖がそのまま残る。"""
import json, math
import numpy as np
from scipy.interpolate import PchipInterpolator
from scipy.ndimage import gaussian_filter, gaussian_filter1d
from ..core.geom import *
from .wear_pattern import Fitting, head_map


def _curve(p, n):
    p = np.asarray(p, float); d = np.r_[0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]; return PchipInterpolator(d / d[-1], p)(np.linspace(0, 1, n))


class Hull:
    """髪の面。x 前、y 本人の左、z 上（mm）"""
    def __init__(s, c, skin=None):
        s.settle = float(c.get("settle", 26)); h = c["hull"]; z = np.array(h["z"], float); s.z, s.top = z, z[-1]; f = lambda k: PchipInterpolator(z, h[k], extrapolate=False); s.f = {k: f(k) for k in ("front", "half", "back", "back_half", "side_front") if k in h}; g = np.array(c["shape"], float); s.g = PchipInterpolator(g[:, 0], g[:, 1]); s.side = {k: PchipInterpolator(c["side_y"]["z"], c["side_y"][k]) for k in ("inner", "outer")}; s.lo = c["side_y"]["z"][0]; q = c["fall"]; s.fall = {k: PchipInterpolator(q["z"][::-1], q[k][::-1]) for k in ("half", "back", "edge")}; s.fz = (q["z"][-1], q["z"][0]); s.skin = skin
    def at(s, k, z): return s.f[k](np.clip(z, s.z[0], s.z[-1]))
    def _mix(s, z): return np.clip((np.asarray(z, float) - 1480) / 90, 0, 1)      # 上へ行くほど丸い断面へ
    def ratio(s, u, z): u = np.clip(np.abs(u), 0, 1); m = s._mix(z); return (1 - m) * s.g(u) + m * np.sqrt(1 - u ** 2)
    def front(s, y, z):
        """正面の絵の点 → 面の上の点"""
        x = s.at("front", z) * s.ratio(y / s.at("half", z), z)
        if s.skin is not None:
            k = s.skin(y, z); x = np.maximum(x, k + 3.5)
            if s.settle: x = x - np.clip(x - k - 5.5, 0, s.settle) * (1 - ss(1424, 1482, z))      # 前髪は目へ近づくほど、正面の視線に沿って肌のすぐ手前まで下げる。正面の絵は変わらず、斜めで奥の目が隠れない
        return np.stack([x, y, z], -1)
    def profile(s, x, z, u, ys=None):
        """真横の絵の点 → 本人の左の面の上の点。u: 房の前(0)〜後ろ(1)"""
        t = np.linspace(0, 1, 200); W, X = s.at("half", z), s.at("front", z); m = s._mix(z)[..., None]; r = (1 - m) * s.g(t) + m * np.sqrt(1 - t ** 2); q = np.clip(x / X, 0, 1); i = (r > q[..., None]).sum(-1).clip(1, 199); a, b = np.take_along_axis(r, (i - 1)[..., None], -1)[..., 0], np.take_along_axis(r, i[..., None], -1)[..., 0]; k = np.where(a > b, (a - q) / np.maximum(a - b, 1e-9), 0); hi = W * (t[i - 1] + np.clip(k, 0, 1) / 199)
        zz = np.clip(z, s.lo, 1420)
        if ys is not None: q_ = np.array(ys, float)[::-1]; a_, b_ = (PchipInterpolator(q_[:, 0], q_[:, i], extrapolate=False)(np.clip(z, q_[0, 0], q_[-1, 0])) for i in (1, 2)); lo = a_ + (b_ - a_) * np.clip(u * 2.2, 0, 1) ** .7      # 房ごとの、正面の絵での内と外の縁
        else: lo = s.side["inner"](zz) + (s.side["outer"](zz) - s.side["inner"](zz)) * np.sqrt(np.clip((56 - x) / 56, 0, 1)) ** 1.0
        b = s.at('back', z)
        if 'side_front' in s.f: hi = W * (1 - .13 * ss(1414, 1480, z)) * np.sqrt(1 - np.clip(x / s.at('side_front', z), 0, 1) ** 3)      # 横髪の断面：外の面が前まで続いてから、内へ折れる
        hi = np.where(x < 0, s.at('back_half', z) * .5 * (1 + np.sqrt(1 - np.clip(-x / b, 0, 1) ** 2)) * np.sqrt(1 - np.clip(-x / b, 0, 1) ** 2) + (W - s.at('back_half', z)) * np.clip(1 + x / 18, 0, 1), hi); k = np.clip((z - 1405) / 45, 0, 1); k = k * k * (3 - 2 * k); return np.stack([x, hi * k + lo * (1 - k), z], -1)
    def behind(s, a, z, off=0.):
        """後ろ。a: 真後ろを0とする方位（ラジアン、±π/2 が脇）"""
        up = z > s.fz[1]; W = np.where(up, s.at("back_half", z), s.fall["half"](np.clip(z, *s.fz))); B = np.where(up, s.at("back", z), s.fall["back"](np.clip(z, *s.fz))); e = np.where(up, 0., s.fall["edge"](np.clip(z, *s.fz))); return np.stack([e - (B + e + off) * np.cos(a), (W + off) * np.sin(a), np.broadcast_to(z, np.shape(a))], -1)


def lens(G, thick, under=.35):
    """面の上の格子 G (n, m, 3)（根元→毛先、縁→縁）→ レンズ形の閉じた房 (点, 面, 長さの割合, 横の位置)"""
    n, m = G.shape[:2]; T = unit(np.gradient(G, axis=0)); S = np.gradient(G, axis=1); N = np.cross(S, T); l = np.linalg.norm(N, axis=2, keepdims=True); N = N / np.maximum(l, 1e-12); c = N.sum(1, keepdims=True); c = np.where(np.linalg.norm(c, axis=2, keepdims=True) > 1e-9, c, c[len(c) // 2]); N = np.where(l > 1e-9, N, unit(c)); u = np.linspace(-1, 1, m); wd = np.linalg.norm(G[:, -1] - G[:, 0], axis=1); th = np.minimum(thick, .42 * wd) * np.minimum(1, .55 + 3 * np.linspace(0, 1, n)); b = (1 - u ** 2)[None, :, None] * th[:, None, None]
    return G + N * b, G - N * b * under, N


def _solid(G, thick, out):
    """out(P): 外向きの目安。戻り値 (点, 面, t, x)"""
    A, B, N = lens(G, thick)
    if (N * out(G)).sum(2).mean() < 0: A, B, _ = lens(G[:, ::-1], thick)
    n, m = A.shape[:2]; k = m - 1; V = np.concatenate([A, B[:, 1:-1][:, ::-1]], 1); w = V.shape[1]; F = tris(grid_faces(n, w))[0]; P = V.reshape(-1, 3); j = np.arange(w); q = (j + 1) % w; a, b = len(P), len(P) + 1; P = np.r_[P, V[0].mean(0)[None], V[-1].mean(0)[None]]; g = (n - 1) * w; F = np.r_[F, np.stack([0 * j + a, q, j], 1), np.stack([0 * j + b, g + j, g + q], 1)]; c = P[F]; vol = (np.cross(c[:, 0], c[:, 1]) * c[:, 2]).sum(); F = F if vol > 0 else F[:, ::-1]; u = np.linspace(-1, 1, m); x = np.r_[np.tile(np.r_[u, u[1:-1][::-1]], n), 0, 0]; t = np.r_[np.repeat(np.linspace(0, 1, n), w), 0, 1]; return P, F, t, x


def load(chart):
    path = ROOT / "assets/hair" / f"{chart}.json"
    if not path.is_file(): raise FileNotFoundError(f"髪の設計図がありません: {path}")
    return json.loads(path.read_text("utf8"))


def build(base, k, k_outfit, chart):
    from . import hair as H
    c = load(chart); y0 = float(base.landmarks["chin"][1]) * 1000; f = base.face; own = np.clip(sum((f.W[n] for n in f.W if n in ("Head", "Jaw")), np.zeros(len(f.V))), 0, 1); tr = Tree(f.V, f.T[(own[f.T] > .9).all(1)])
    def skin(y, z): y, z = np.broadcast_arrays(y, z); d, _ = tr.ray(np.stack([np.full(y.shape, .4), (y + y0) / 1000, z / 1000], -1).reshape(-1, 3), np.tile([-1., 0, 0], (y.size, 1)), .4); return np.where(np.isfinite(d) & (d < .4), 400 - d * 1000, -999).reshape(y.shape)
    from scipy.interpolate import RegularGridInterpolator
    HC = np.array([-15., 0, 1465.]); fc = f.V[f.T].mean(1) * 1000 - [0, y0, 0]; ear = (np.abs(fc[:, 1]) > 92) & (fc[:, 0] < 12) & (fc[:, 0] > -45) & (fc[:, 2] < 1448) & (fc[:, 2] > 1350); tr2 = Tree(f.V, f.T[(own[f.T] > .9).all(1) & ~ear]); az, el = np.linspace(-np.pi, np.pi, 121), np.linspace(-.9, np.pi / 2, 61); a_, e_ = np.meshgrid(az, el, indexing="ij"); dr = np.stack([np.cos(e_) * np.cos(a_), np.cos(e_) * np.sin(a_), np.sin(e_)], -1); o_ = (HC + [0, y0, 0]) / 1000; d_, _ = tr2.ray((o_ + dr * .3).reshape(-1, 3), -dr.reshape(-1, 3), .3); R_ = np.where(np.isfinite(d_) & (d_ < .3), 300 - d_ * 1000, 0).reshape(a_.shape); look_ = RegularGridInterpolator((az, el), R_, bounds_error=False, fill_value=0.)
    def outside(G, gap):
        """頭の中へ入った所を、中心から外へ gap まで出す（房の厚みを付ける前の面に掛ける）"""
        d = G - HC; r = np.linalg.norm(d, axis=-1); need = look_(np.stack([np.arctan2(d[..., 1], d[..., 0]), np.arcsin(np.clip(d[..., 2] / np.maximum(r, 1e-6), -1, 1))], -1)) + gap; k_ = 1 + (np.maximum(1, need / np.maximum(r, 1e-6)) - 1) * ss(1372, 1425, G[..., 2]); return HC + d * k_[..., None]
    h = Hull(c, skin); rng = np.random.default_rng(int(k["seed"])); parts = []; ax = np.array([0, 0, 1470.])
    def put(G, th, chain=None, tone=None, off=0., cut=None, name=None, ink=None, sink=0.):
        """sink: 根元を、まわりの髪の下へ沈める量 mm。見える所に根元の切り口を残さない"""
        o = unit((G - ax) * [1, 1, .5]) if chain is None else unit(G * [1, 1, 0] - [0, 0, 0]); r_ = 1 - ss(0, .16, np.linspace(0, 1, len(G)))[:, None, None]; G = G + o * (off * (1 - r_) - sink * r_); G = G + gaussian_filter(outside(G, 2.2 + max(off, 0)) - G, (2.2, 2.2, 0), mode="nearest"); V, F, t, x = _solid(G, th, lambda Q: Q * [1, 1, 0] if chain else Q - ax); p = G.mean(1); cut = 0 if chain is None else int(np.argmin(np.abs(p[:, 2] - 1405))) if cut is None else cut; parts.append(dict(ink=np.ones(len(V)) if ink is None else ink(t) * np.ones(len(V)), name=name or chain, V=(V + [0, y0, 0]) / 1000, F=F, t=t, x=x, chain=chain, path=(p + [0, y0, 0]) / 1000, cut=min(cut, len(p) - 3), tone=rng.uniform(.95, 1.03) if tone is None else tone))
    def between(L, R, n, m): a, b = _curve(L, n), _curve(R, n); u = np.linspace(0, 1, m)[None, :, None]; return a[:, None] * (1 - u) + b[:, None] * u, u[0, :, 0]
    for q in c["front"]: E, _ = between(q["L"], q["R"], 24, 15); put(h.front(E[..., 0], E[..., 1]), q["th"], off=q["off"], name="前髪 " + q["n"], ink=lambda t: ss(.03, .22, t), sink=4. if q["off"] > 1 else 0.)
    for q in c["side"]:
        E, u = between(q["L"], q["R"], 36, 15); G = h.profile(E[..., 0], E[..., 1], u, q.get("y"))
        for sg in (1, -1): put(G * [1, sg, 1], q["th"], chain=q["chain"] and q["chain"] + ("L" if sg > 0 else "R"), off=q["off"], name=f"横髪 {q['n']} {'左' if sg > 0 else '右'}", ink=lambda t: ss(.02, .16, t), sink=4. if q["off"] > 1 else 0.)
    # 分け目：前髪の根元から、つむじまで。中心から左右へ下る面
    if "part" in c:
        q = np.array(c["part"]["top"], float); f_ = PchipInterpolator(q[::-1, 0], q[::-1, 1]); X = np.linspace(q[0, 0], q[-1, 0], 9); Y = np.linspace(.5, c["part"]["half"], 14); y_, x_ = np.meshgrid(Y, X, indexing="ij"); z_ = f_(x_) + c["part"]["lift"] - c["part"]["drop"] * (y_ / 50) ** 2 - 2.2 * np.exp(-(y_ / 5) ** 2)
        for sg in (1, -1): put(np.stack([x_ + .18 * y_, y_ * sg, z_], -1), 1.6, name="分け目 " + ("左" if sg > 0 else "右"), ink=lambda t: 0)
    # 後頭部：つむじから編み込みへ流れる面
    def crown(a, z, off): P = h.behind(a, z, off); s = np.clip((z - 1500) / (h.top - 1500), 0, 1); P[..., 0] += 8 * s ** 2; return P
    zc = 1468 + 113 * np.sin(np.linspace(np.pi / 2, -.90, 26))
    def cap(a0, a1, off, th, tone=None):
        u = np.linspace(0, 1, 15); a = (a0 + (a1 - a0) * u)[None] * np.ones((26, 1)); end = 1386 + 64 * ss(np.radians(35), np.radians(100), np.abs(a[0])); z = h.top - (h.top - end)[None] * ((h.top - zc) / (h.top - zc[-1]))[:, None]      # 下端は編み込みの線に沿わせる
        put(crown(a, z, off), th, tone=tone, off=0, name=f"後頭部 {np.degrees(a0 + a1) / 2:.0f}度", ink=lambda t: .4)
    E = np.radians([-99, -74, -50, -24, 2, 26, 51, 75, 99])
    for a, b in zip(E, E[1:]): cap(a - .05, b + .05, -2.5 + rng.uniform(-.6, .6), 4.)
    # 後ろ髪：分かれ目の線の間を、1枚ずつのなめらかな面で張る。下に地の面、縁に細い房
    hi = 1398.; lo = min(q["end"] for q in c["back"]); wd = lambda z: np.where(z > h.fz[1], h.at("back_half", z), h.fall["half"](np.clip(z, *h.fz)))
    def line(q): p = np.array(q["x"], float)[::-1]; return PchipInterpolator(p[:, 0], p[:, 1])
    LN = [(line(q), q["end"]) for q in c["back"]]; n = 44
    def sheet(la, lb, end, off, th, name, grow=.0, tone=None, round_=.45, label=None, split=0.):
        s = np.linspace(0, 1, n); z = hi - (hi - end) * s; zz = np.clip(z, lo, hi); rise = ss(.22, 0., s)[:, None]; A_, B_ = la(zz), lb(zz); mid, half = (A_ + B_) / 2, (B_ - A_) / 2 + grow; half = (half - split * ss(1215, 1080, z)) * np.sqrt(np.clip(1 - np.clip((s - (1 - round_)) / round_, 0, 1) ** 2, 0, 1)); half = np.maximum(half, 0); u = np.linspace(-1, 1, 21); y = mid[:, None] + half[:, None] * u; Z_ = z[:, None] + (root(np.abs(y[0])) - hi)[None] * rise; Q = h.behind(np.arcsin(np.clip(y / wd(z)[:, None], -1, 1)), Z_, off - 7 * ss(1335, 1396, z)[:, None] - 9 * rise * (root(np.abs(y[0])) > hi + 1));      # 根元は、後頭部の面と編み込みの下へ入れる
        Q[..., 1] += np.sign(y) * np.maximum(0, np.abs(y) - wd(z)[:, None]); put(Q, th, chain=name, tone=tone, name="後ろ髪 " + (label or name))
    if k.get("braid") and "braid" in c: q_ = np.array(c["braid"]["path"], float)[::-1]; q_ = q_[np.r_[True, np.diff(q_[:, 1]) > 0]]; root = lambda y: np.maximum(hi, np.interp(y, q_[:, 1], q_[:, 2]) + 6)      # 根元は編み込みの線の下へ。水平に切ると、耳の後ろに四角い切り口が出る
    else: root = lambda y: np.full(np.shape(y), hi)
    zone = lambda y: f"Back{int(np.clip((y / 190 + 1) * 3, 0, 5))}"
    for i in range(len(LN) - 1):
        (la, ea), (lb, eb) = LN[i], LN[i + 1]; m = float(la(1200.) + lb(1200.)) / 2; sheet(la, lb, max(ea, eb) + 26, -11, 5., zone(m), 14, .84, label=f"内 {i}"); sheet(la, lb, min(ea, eb) + rng.uniform(0, 12), -1.5 + 1.2 * abs(i - (len(LN) - 2) / 2), 5., zone(m), -.8, label=f"面 {i}", split=6.)      # 縁を重ねると、薄い縁どうしが食い込んで波線になる。1.6mm の溝を空け、下の「内」の面を見せる
    for i, q in enumerate(c.get("wisps", ())):      # 外へ流れる細い房
        p = _curve(np.r_[[[q["p"][0][0] + 14, q["p"][0][1] - 9, q["p"][0][2] + 42]], q["p"]], n); T = unit(np.gradient(p, axis=0)); O = unit(p * [1, 1, 0]); X = unit(np.cross(O, T)); s_ = np.linspace(0, 1, n); w_ = q["w"] * (.6 + .4 * np.clip(s_ / .2, 0, 1)) * (1 - np.clip((s_ - .5) / .5, 0, 1) ** 2.2); G = p[:, None] + X[:, None] * (w_[:, None] * np.linspace(-1, 1, 5))[..., None]
        for sg in (1, -1): put(G * [1, sg, 1], 3.5, chain=zone(sg * 170), name=f"外へ流れる房 {i} " + ("左" if sg > 0 else "右"))
    # 編み込み
    if k.get("braid") and "braid" in c:
        b = c["braid"]; P = np.array(b["path"], float); n = 120; t = np.linspace(0, 1, n); p = _curve(P, n); w = b["width"] / 2; T = unit(np.gradient(p, axis=0)); O = unit(p * [1, 1, 0]); U = unit(np.cross(T, O)); U = U * np.sign(U[:, 2:3])
        for sg in (1, -1):
            M = np.array([1, sg, 1.])
            for j in range(3):
                ph = 2 * np.pi * (b["turns"] / 3 * t + j / 3 + .1 * sg); thin = np.minimum(1, .45 + 4 * t); q = p + U * (w * .66 * np.sin(ph) * thin)[:, None] + O * (5.5 * np.sin(2 * ph) * thin + 7)[:, None]; tt = unit(np.gradient(q, axis=0)); s_ = unit(np.cross(tt, O)); r = w * .50 * thin; a = np.linspace(0, 2 * np.pi, 10, endpoint=False); V = q[:, None] + s_[:, None] * (np.cos(a) * r[:, None])[..., None] + np.cross(s_, tt)[:, None] * (np.sin(a) * r[:, None] * .85)[..., None]; V = V.reshape(-1, 3) * M; F = tris(grid_faces(n, 10))[0]; e = np.arange(10); V = np.r_[V, V[:10].mean(0)[None], V[-10:].mean(0)[None]]; m = n * 10; F = np.r_[F, np.stack([0 * e + m, (e + 1) % 10, e], 1), np.stack([0 * e + m + 1, m - 10 + e, m - 10 + (e + 1) % 10], 1)]; cc = V[F]; F = F if (np.cross(cc[:, 0], cc[:, 1]) * cc[:, 2]).sum() > 0 else F[:, ::-1]; parts.append(dict(V=(V + [0, y0, 0]) / 1000, F=F, t=np.r_[np.repeat(t, 10), 0, 1], x=np.r_[np.tile(np.cos(a), n), 0, 0], chain=None, path=None, cut=0, tone=1.0 - .03 * j, name="編み込み " + ("左" if sg > 0 else "右")))
    with Fitting(base, head_map(base)) as fit:
        sk = H.Skull(fit)
        for i, q in enumerate(parts):      # 毛筋の位置（横 -1〜1、濃さ、始まり、終わり）。部品ごとに変える
            r_ = np.random.default_rng(1000 + i); q["streak"] = [(float(r_.uniform(-.8, .8)), float(r_.uniform(.05, .13)), float(r_.uniform(0, .45)), float(r_.uniform(.55, 1.))) for _ in range(3)] if q["path"] is not None else []
        for q in parts: q["V"] = fit.map.to(q["V"]); q["path"] = None if q["path"] is None else fit.map.to(q["path"])
        for q in parts:
            if not q["chain"]: continue
            if q["name"].startswith("外へ"): q["clear"] = False; continue
            V = q["V"]; az = np.arctan2(V[:, 1], V[:, 0] - H.C[0]); r = np.hypot(V[:, 0] - H.C[0], V[:, 1]); need = np.where(V[:, 2] < 1.29, sk.body(az, V[:, 2]) + .006 - r, 0) * (ss(np.radians(112), np.radians(140), np.abs(az)) if q['chain'].startswith('Back') else 1.); row = np.round(q["t"] * (len(np.unique(q["t"])) - 1)).astype(int); m = np.zeros(row.max() + 1); np.maximum.at(m, row, need); m = np.maximum(m, 0)
            zr = np.array([V[row == i, 2].mean() for i in range(len(m))]); up = zr[:, None] - zr[None]; m = np.where(up >= -1e-9, m[None] * (1 - ss(0, .17, up)), 0).max(1); m = np.maximum(m, gaussian_filter1d(m, 2.5, mode='nearest'))      # 押し出す量は、上へ17cmかけてなめらかに消す
            d = m[row]; V[:, 0] += np.cos(az) * d; V[:, 1] += np.sin(az) * d; q["clear"] = False
            P = q["path"]; j = np.linspace(0, len(m) - 1, len(P)); az = np.arctan2(P[:, 1], P[:, 0] - H.C[0]); d = np.interp(j, np.arange(len(m)), m); P[:, 0] += np.cos(az) * d; P[:, 1] += np.sin(az) * d
        # 頭の地：房のすき間から肌が見えないように
        na, ne = 72, 20; az = np.linspace(-math.pi, math.pi, na, endpoint=False); hl = H.hairline(az) + np.radians(np.where(np.abs(az) < 1.2, 5, 0)); G = np.stack([sk.on(az, np.radians(89.5) + (hl - np.radians(89.5)) * i / (ne - 1), .0025) for i in range(ne)] + [sk.on(az, hl - np.radians(1), -.004)]); V = np.r_[G.reshape(-1, 3), sk.on(0., np.radians(90), .0025)[None]]; j = np.arange(na); F = np.r_[tris(grid_faces(ne + 1, na))[0], np.stack([0 * j + len(V) - 1, (j + 1) % na, j], 1)]; F = F if ((V[F[0]].mean(0) - H.C) @ np.cross(V[F[0, 1]] - V[F[0, 0]], V[F[0, 2]] - V[F[0, 0]])) > 0 else F[:, ::-1]; parts.append(dict(V=V, F=F, t=np.r_[np.repeat(np.linspace(0, .4, ne + 1), na), 0], x=np.zeros(len(V)), chain=None, path=None, cut=0, tone=.9, name="頭の地"))
        part = H.finish(fit, k, sk, parts, lin(k["color"]), lin(k["tip"]), .6, "long")
    tidy(part)
    if c.get("view"): view_keys(base, part, c["view"], y0)
    return part


def tidy(p):
    """毛先などで1か所に集まった点を1つにまとめ、つぶれた面を捨てる。房をまたいではまとめない"""
    q = np.c_[np.round(p.V / 2e-6).astype(np.int64), p.piece]; _, first, to = np.unique(q, axis=0, return_index=True, return_inverse=True); to = to.ravel(); n = len(first); cnt = np.bincount(to, minlength=n); mean = lambda A: np.stack([np.bincount(to, x, n) for x in np.asarray(A, float).reshape(len(to), -1).T], 1).reshape((n,) + np.shape(A)[1:]) / cnt.reshape((n,) + (1,) * (np.ndim(A) - 1))
    T = to[p.T]; V = p.V[first]; c = V[T]; ok = (T[:, 0] != T[:, 1]) & (T[:, 1] != T[:, 2]) & (T[:, 2] != T[:, 0]) & (np.linalg.norm(np.cross(c[:, 1] - c[:, 0], c[:, 2] - c[:, 0]), axis=1) > 2e-9)
    p.mat = p.mat[ok] if p.mat is not None else None; p.col, p.ink, p.W, p.piece = mean(p.col), mean(p.ink), {k: mean(w) for k, w in p.W.items()}, np.asarray(p.piece)[first]; p.V, p.T = V, T[ok]
    if getattr(p, "uv", None) is not None and len(p.uv) == len(to): p.uv = p.uv[first]


def view_keys(base, part, view, y0):
    """カメラの角度に合わせた髪の外形の補正。正面と真横の両方に合う立体でも、斜めの絵では奥の髪が大きく描かれる。
    view: {"45": {"z": [高さ], "l": [画面の左の縁を外へ mm], "r": [右の縁]}, …}（part.angles が絵から測る）。項目は顔と同じ AFXF_Design*"""
    KEYS = {30: {22.5: 2 / 3, 45.: 1 / 3}, 45: {45.: 1.}, 60: {45.: 1 / 3, 67.5: 2 / 3}, 90: {90.: 1.}}      # 項目の角度 ← 絵の角度の割合
    V = part.V * 1000 - [0, y0, 0]; D = {}
    pc = getattr(part, "piece", None); tip = None if pc is None else np.isin(pc, [i for i, n in enumerate(part.pieces) if str(n).startswith("前髪")])
    for a, q in view.items():
        a = float(a); t = np.radians(a); r = np.array([np.sin(t), np.cos(t), 0.]); u = V @ r; z = V[:, 2]; Z = np.array(q["z"], float); zb = np.round((z - z.min()) / 10).astype(int); n = zb.max() + 1; lo, hi = np.full(n, 0.), np.full(n, 0.); np.minimum.at(lo, zb, u); np.maximum.at(hi, zb, u); lo, hi = gaussian_filter1d(lo, 3), gaussian_filter1d(hi, 3); W = ss(Z[0], Z[0] + 60, z) if a < 100 else ss(840, 960, z)
        if tip is not None: W = W * ~tip      # 前髪は動かさない。外へ引くと、斜めで奥の目が隠れ、途中まで引くと、こめかみで折れてつぶれる
        D[a] = r * ((np.interp(z, Z, q["r"]) * ss(.45, .95, u / np.maximum(hi[zb], 1)) - np.interp(z, Z, q["l"]) * ss(.45, .95, u / np.minimum(lo[zb], -1))) * W)[:, None] / 1000
    mir = np.array([1, -1, 1.]); from scipy.spatial import cKDTree
    for k, mix in (KEYS | {135: {135.: 1.}, 180: {180.: 1.}}).items():
        if not all(a in D for a in mix): continue
        d = sum(m * D[a] for a, m in mix.items()); part.keys[f"AFXF_Design{k}" + ("_R" if k < 180 else "")] = d; e, j = cKDTree(part.V).query((V * mir + [0, y0, 0]) / 1000, k=4); w = 1 / (e + 1e-4); o = (d[j] * (w / w.sum(1, keepdims=True))[..., None]).sum(1) * mir      # 左右は鏡
        if k < 180: part.keys[f"AFXF_Design{k}_L"] = o
        else: part.keys[f"AFXF_Design{k}"] = (d + o) / 2
