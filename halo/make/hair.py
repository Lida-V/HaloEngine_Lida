# Copyright (c) 2026 Lida
"""髪。房ごとに閉じた立体で作り、頭から離れた所へ揺れの骨を通す。
build(base, k_hair, k_outfit) → 髪の部品（style が none なら None）
寸法は型紙の座標（頭の中心 C のまわり。wear_pattern.py の head_map で、素体の頭の大きさへ合わせる）"""
import math
import numpy as np
from ..core.base import INNER
from ..core.geom import *
from .wear_parts import ribbon, drop_flat
from .wear_pattern import DUMMY, Fitting, head_map
C = np.array(DUMMY["head"]); D = math.radians
ARM_SKIN, FOLD = .65, 40.      # 房がよける時に、腕とみなす重み。房の曲がりの上限（度）
FILM, EASE = 20, 6            # 服の外側に張る膜を、ならす回数と、最後に角を取る回数
TAIL = .034                    # 二つ結びの中心線を、服から離す量
SIDE = dict(az=52, gap=.024, joint=.07)      # 横髪：胸の前へ寄る向き 度、服から離す量、関節の間隔
ARM = ("UpperArm", "Forearm", "Hand", "Elbow", "Thumb", "Index", "Middle", "Ring", "Little")


def direction(az, el): return np.stack([np.cos(el) * np.cos(az), np.cos(el) * np.sin(az), np.sin(el)], -1)
def wrap(a): return (np.asarray(a) + math.pi) % (2 * math.pi) - math.pi


class Skull:
    """頭の面までの距離の表（耳・目・口を除く）と、体の外側の半径の表"""
    def __init__(s, base):
        """base: 型紙の座標に写した素体（Fitting）、または素体（Base）"""
        if hasattr(base, "map"):
            s.neck, s.foot = (float(base.map.to([0, 0, z])[2]) for z in (base.map.m["neck"], 0.))
        else:
            s.neck = float(base.rig.H[base.rig.i["Neck"]][2]) if "Neck" in base.rig.i else 1.25; s.foot = float(base.face.V[:, 2].min())
        L = base.landmarks; u = L["eye"][2] - L["chin"][2]; f = base.face; P = f.V; T, mat = getattr(getattr(base, "base", base), "bare", None) or (f.T, f.mat); names = [m.name for m in f.mats]; arm = sum((w for n, w in f.W.items() if n.startswith(ARM)), np.zeros(len(P))); c = P[T].mean(1); skip = np.array([n.startswith(INNER) for n in names])[mat]
        ear = (np.abs(c[:, 1]) > .93 * u) & (c[:, 2] < L["eye"][2] + .66 * u); H = Tree(P, T[~skip & (c[:, 2] > L["chin"][2] - .37 * u) & ~ear]); s.B = Tree(P, T[~skip & (c[:, 2] < 1.33) & (arm[T].max(1) < .5)])
        s.over = [(P, T[~skip], arm)]                    # 肌と服の面（腕の重みつき）。lift が使う
        s.az, s.el = np.linspace(-math.pi, math.pi, 97), np.linspace(-math.pi / 2, math.pi / 2, 73); d = direction(*np.meshgrid(s.az, s.el, indexing="ij")); h, _ = H.ray(C + d * .3, -d, .3); R = .3 - h
        for i in range(len(R)):
            k = np.isfinite(R[i])
            if k.any(): R[i] = np.interp(s.el, s.el[k], R[i][k])
            else: R[i] = 0.
        for _ in range(3): q = R[:-1]; q = (np.roll(q, 1, 0) + 2 * q + np.roll(q, -1, 0)) / 4; R = np.r_[q, q[:1]]; R[:, 1:-1] = (R[:, :-2] + 2 * R[:, 1:-1] + R[:, 2:]) / 4
        s.R = R; s.bz = np.linspace(s.foot + .1, 1.32, 123); a, z = np.meshgrid(s.az, s.bz, indexing="ij"); d = direction(a, 0 * a); h, _ = s.B.ray(np.stack([0 * z + C[0], 0 * z, z], -1) + d * .4, -d, .4); s.bR = np.where(np.isfinite(h), np.minimum(.19, .4 - h), 0)
        q = [base.parts[n] for n in ("Halo_Skirt", "Halo_Belt", "Halo_Bodice", "Halo_Blouse", "Halo_Suit", "Halo_CollarFlap", "Halo_ChestRibbon", "Gown_Corset", "Gown_Collar", "Gown_CollarFlap", "Gown_Tier1", "Gown_Tier2") if n in base.parts]                         # 服の上へ垂らす
        s.over += [(p.V, p.T, sum((w for n, w in p.W.items() if n.startswith(ARM)), np.zeros(len(p.V)))) for p in q]
        for p in q: h, _ = Tree(p.V, p.T).ray(np.stack([0 * z + C[0], 0 * z, z], -1) + d * .9, -d, .9); s.bR = np.maximum(s.bR, np.where(np.isfinite(h), .9 - h, 0))
    def _look(s, T, gy, az, y):
        i = np.clip((wrap(az) + math.pi) / (2 * math.pi) * (len(s.az) - 1), 0, len(s.az) - 1.001); j = np.clip(np.interp(y, gy, np.arange(len(gy))), 0, len(gy) - 1.001); a, b = i.astype(int), j.astype(int); u, v = i - a, j - b
        return (T[a, b] * (1 - v) + T[a, b + 1] * v) * (1 - u) + (T[a + 1, b] * (1 - v) + T[a + 1, b + 1] * v) * u
    def on(s, az, el, off=0.): az, el = np.broadcast_arrays(np.asarray(az, float), np.asarray(el, float)); return C + direction(az, el) * (s._look(s.R, s.el, az, el) + off)[..., None]
    def body(s, az, z): return s._look(s.bR, s.bz, az, z)
    def film(s):
        """服の外側の半径の表を、服より内へ入らない範囲でなめらかにした物。角があると、乗せた髪もそこで折れる"""
        if not hasattr(s, "_film"):
            near = lambda f, G: f(np.stack([(H := np.pad(np.r_[G[-1:], G, G[:1]], ((0, 0), (1, 1)), "edge"))[1 + i:len(H) - 1 + i, 1 + j:H.shape[1] - 1 + j] for i in (-1, 0, 1) for j in (-1, 0, 1)]), 0); B = s.bR[:-1]; G = near(np.max, B)
            for _ in range(FILM): G = np.maximum(near(np.mean, G), B)
            for _ in range(EASE): G = near(np.mean, G)
            s._film = np.r_[G, G[:1]]
        return s._film
    def clear(s, p, gap):
        """中心線を服の外 gap まで水平に押し出す"""
        p = p.copy(); az = np.arctan2(p[:, 1], p[:, 0] - C[0]); r = np.hypot(p[:, 0] - C[0], p[:, 1]); need = np.where(p[:, 2] < 1.29, s._look(s.film(), s.bz, az, p[:, 2]) + gap, 0); f = np.maximum(1, need / np.maximum(r, 1e-3)); p[:, 0] = C[0] + (p[:, 0] - C[0]) * f; p[:, 1] *= f; return p
    def settle(s, V, t, gap=.0025, layer=.006, soft=.003):
        """房を服の上へ乗せる。体の中へ入った所は、服のすぐ上に layer の厚みで敷く。外側の髪は動かさない。
        断面（t が同じ点）の中の内外の順はそのまま残す。面から面へ点ごとに押すと房が自分を突き抜け、断面を丸ごと動かすと角が後ろ髪から飛び出す"""
        q = V[:, :2] - C[:2]; r = np.maximum(np.linalg.norm(q, axis=1), 1e-6); n = s._look(s.film(), s.bz, np.arctan2(q[:, 1], q[:, 0]), V[:, 2]) * (1 - ss(1.262, 1.300, V[:, 2])); _, i = np.unique(t, return_inverse=True); a, b = np.full(i.max() + 1, 9.), np.zeros(i.max() + 1); np.minimum.at(a, i, r); np.maximum.at(b, i, r); f = (r - a[i]) / np.maximum(b - a, 1e-5)[i]
        m = n + gap + np.minimum(layer, (b - a)[i]) * f; R = soft * np.logaddexp(r / soft, m / soft); R = np.where(m > r - 8 * soft, R, r); W = V.copy(); W[:, :2] = C[:2] + q * (R / r)[:, None]; return W
    def _walls(s):
        """房がよける面 [(面, 数える面の印)]。肌と服は別々に調べる（服の裏のすぐ下の肌を見落とさない）。
        腕と袖の面は残したまま、当たった時に無視する。切り取ると、開いた縁の先を「中」と読み違える。布の裏側は、逆向きに押すので使わない"""
        if not hasattr(s, "_wall"):
            v, f, a = s.over[0]; skin = Tree(v, f); s._wall = [(skin, a[f].max(1) < ARM_SKIN)]; q = s.over[1:]
            if q:
                n = np.cumsum([0] + [len(v) for v, *_ in q]); T = Tree(np.concatenate([v for v, *_ in q]), np.concatenate([f + k for (_, f, _), k in zip(q, n)])); a = np.concatenate([a for *_, a in q])
                _, k = skin.near(T.V[T.T].mean(1)); s._wall.append((T, (a[T.T].max(1) < ARM_SKIN) & ((T.normal(np.arange(len(T.T))) * skin.normal(k)).sum(1) > 0)))
        return s._wall

    def lift(s, V, t, gap=.002, times=60, most=.06):
        """肩の上の房を、肌と服の面の外へ逃がす。水平の半径の表（settle）は、なだらかな肩の上を拾えない。
        断面（t が同じ点）を丸ごと、いちばん深い点の面の向きへ動かし、動かす量は毛の流れに沿ってならす。
        断面ごとに動かしたままだと、腕を下ろして歩いた時に、房が肩で折れ紙のように角張った。ならす幅は、折れない（FOLD 度まで）いちばん狭い物"""
        _, i = np.unique(t, return_inverse=True); i = i.ravel(); m = i.max() + 1; n = np.bincount(i, minlength=m); c = np.stack([np.bincount(i, V[:, a], m) / n for a in range(3)], 1)
        go = np.flatnonzero((V[:, 2] < s.neck + .05) & (c[i, 2] < s.neck + .03))      # 首より上は、当たっても動かさない
        if not len(go): return V
        L = np.r_[0, np.cumsum(np.linalg.norm(np.diff(c, axis=0), axis=1))]; best = None
        for wide in (.05, .10, .20, .40):
            K = np.exp(-.5 * ((L[:, None] - L) / wide) ** 2); K /= K.sum(1, keepdims=True); low = (1 - ss(s.neck + .01, s.neck + .02 + .6 * wide, c[:, 2]))[:, None]; O = np.zeros((m, 3)); past = []; walls = s._walls(); free = np.zeros((len(walls), len(go))); at = np.zeros((len(walls), len(go), 3))      # free: 前に調べた時の、面までの余裕
            for k in range(times):
                U = O[i[go]]; D, size = np.zeros((m, 3)), np.zeros(m)
                for w, (T, use) in enumerate(walls):
                    g = np.flatnonzero(np.linalg.norm(U - at[w], axis=1) >= free[w])       # 余裕より大きく動いた点だけ調べ直す（腕の中など、数えない点は 1 mm 動くごと）
                    if not len(g): continue
                    X = V[go[g]] + U[g]; y, f = T.near(X); d = X - y; q = T.normal(f); need = gap - (d * q).sum(1); far = np.linalg.norm(d, axis=1); free[w, g] = np.where(need <= 0, far - gap, np.where(use[f] & (far < .05), 0, .001)); at[w, g] = U[g]
                    hit = np.flatnonzero((need > 0) & (far < .05) & use[f]); hit = hit[np.argsort(need[hit])]; a = i[go[g[hit]]]
                    N = np.zeros(m); N[a] = need[hit]; P = np.zeros((m, 3)); P[a] = q[hit] * need[hit, None]; b = N > size; D[b], size[b] = P[b], N[b]      # 断面ごとに、いちばん深い点が残る
                past.append(size.max())
                if past[-1] < gap or k > 9 and past[-1] > .95 * past[-7]: break      # 面の外まで抜けたか、6回で5%も進まなくなったら終わり
                W = K @ D; O += W * min(size.max() / max(np.linalg.norm(W, axis=1).max(), 1e-9), 3.) * low; O *= np.minimum(1, most / np.maximum(np.linalg.norm(O, axis=1), 1e-9))[:, None]
            if not O.any(): return V
            over = max(0., fold(c + O) - max(FOLD, fold(c) + 5)); f = over + max(0., past[-1] - gap) * 1000      # 曲がりすぎ 1度と、面の中に残る 1 mm を同じ重さで比べる
            if best is None or f < best[0]: best = (f, O)
            if f <= 0: break
        return V + best[1][i]


def fold(c, step=.025):
    """中心線 c の、step m ごとに見た、いちばん急な曲がり（度）"""
    L = np.r_[0, np.cumsum(np.linalg.norm(np.diff(c, axis=0), axis=1))]; s = np.linspace(0, L[-1], max(3, int(L[-1] / step))); d = unit(np.diff(np.stack([np.interp(s, L, c[:, k]) for k in range(3)], 1), axis=0))
    return float(np.degrees(np.arccos(np.clip((d[1:] * d[:-1]).sum(1), -1, 1))).max(initial=0))


def hairline(az):
    a = np.abs(np.degrees(wrap(az))); return np.radians(np.interp(a, [0, 35, 60, 74, 84, 100, 120, 150, 180], [32, 30, 20, 4, -2, -6, -34, -44, -46]))


def tuft(path, width, thick, up, head=0., tip=1.6, root=.45, seg=10, step=.028, belly=.35, twist=0., pinch=None):
    """中心線 → 先のとがった閉じた房。head は細かく刻む長さ m。戻り値 (点, 面, 長さの割合, 横の位置 -1〜1)"""
    p = np.asarray(path, float); d = np.r_[0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]; L = d[-1]; h = min(head, L); a = np.linspace(0, h, max(2, int(h / .0095))) if h > .02 else np.zeros(1); b = np.linspace(a[-1], L, max(7 if h < .02 else 4, int((L - a[-1]) / step)))[1:] if L - a[-1] > .004 else np.zeros(0); t = np.r_[a, b]; t[-1] = L; n = len(t)
    q = np.stack([np.interp(t, d, p[:, i]) for i in range(3)], 1); U = np.stack([np.interp(t, d, up[:, i]) for i in range(3)], 1)
    for _ in range(2): q[1:-1] = (q[:-2] + 2 * q[1:-1] + q[2:]) / 4
    T = unit(np.gradient(q, axis=0)); U = unit(U - (U * T).sum(1)[:, None] * T); S = np.cross(T, U); t = t / L
    if twist: c, s = np.cos(twist * t ** 1.5)[:, None], np.sin(twist * t ** 1.5)[:, None]; U, S = U * c + S * s, S * c - U * s
    w = width * (root + (1 - root) * ss(0, .22, t)) * (1 - np.clip((t - belly) / (1 - belly), 0, 1) ** tip); e = thick * (.5 + .5 * ss(0, .2, t)) * (1 - np.clip((t - .5) / .5, 0, 1) ** 2)
    if pinch is not None: pm = np.interp(t * L, d, pinch); w = w * pm; e = e * (.45 + .55 * pm)
    a = np.linspace(0, 2 * np.pi, seg, endpoint=False); cx, sy = np.cos(a), np.sin(a); cy = sy * np.where(sy > 0, 1., .55) - .35 * cx ** 2
    V = q[:-1, None] + S[:-1, None] * (w[:-1, None] * cx)[..., None] / 2 + U[:-1, None] * (e[:-1, None] * cy)[..., None]; V = V.reshape(-1, 3); m = len(V); V = np.r_[V, q[:1], q[-1:]]; j = np.arange(seg); k = (j + 1) % seg; g = (n - 2) * seg
    F = np.r_[tris(grid_faces(n - 1, seg))[0], np.stack([0 * j + m, k, j], 1), np.stack([0 * j + m + 1, g + j, g + k], 1)]; return V, F[:, ::-1], np.r_[np.repeat(t[:-1], seg), 0, 1], np.r_[np.tile(cx, n - 1), 0, 0]


def fall(sk, az, start, off, length, rng, lean=0., wave=0., leave=D(-12), gap=.016, inward=0., swing=None):
    """頭に沿って下り、外へ出た所から垂れる中心線。戻り値 (点, 外向き, 離れる位置の番号)"""
    e = np.linspace(start, leave, 18); p = sk.on(np.full(18, az), e, off * ss(0, 1, np.linspace(.25, 1.1, 18))); up = direction(np.full(18, az), e); cut = 17
    if length > .01:
        m = max(6, int(length / .022)); q = p[-1]; dz = length / m; v = p[-1] - p[-2]; vr = (v[0] * math.cos(az) + v[1] * math.sin(az)) / max(1e-6, -v[2]); prev = np.hypot(q[0] - C[0], q[1]); z = q[2] - dz * np.arange(1, m + 1); s = np.arange(1, m + 1) / m; aim = np.full(m, float(az)) if swing is None else az + (swing - az) * ss(1.345, sk.neck, z); keep = np.maximum(0, sk.body(aim, z) + gap + off * .6); keep[z > 1.29] = 0
        k2 = keep.copy()                                              # 肩へ乗る前から、ゆるく外へ
        for i in range(m - 2, -1, -1): k2[i] = max(keep[i], k2[i + 1] - .55 * dz)
        R = []
        for i in range(m): vr *= .72; r = max(prev + (vr + lean) * dz - inward * dz * s[i], k2[i]); r = prev + np.clip(r - prev, -.35 * dz, .9 * dz); R.append(r); prev = r
        ph = rng.uniform(0, 6.28); a = aim + wave * .11 * np.sin(ph + s * 7) * s; R = np.array(R) + wave * .022 * np.sin(ph * 1.7 + s * 8) * s ** 1.3 + wave * .012 * s; out = np.stack([C[0] + np.cos(a) * R, np.sin(a) * R, z], 1); p = np.r_[p, out]; up = np.r_[up, direction(a, 0 * a)]
    return p, up, cut


def arc(sk, v0, u0, off, n=18):
    """頭の面に沿って、向き v0 から u0 へ渡る線"""
    om = math.acos(np.clip(v0 @ u0, -1, 1)); s = np.linspace(0, 1, n); q = (np.sin((1 - s) * om)[:, None] * v0 + np.sin(s * om)[:, None] * u0) / max(math.sin(om), 1e-6); q = unit(q); return sk.on(np.arctan2(q[:, 1], q[:, 0]), np.arcsin(np.clip(q[:, 2], -1, 1)), off(s) if callable(off) else off), q


def build(base, k, k_outfit=None, strand=None):
    """strand: {"前髪": "lines" か "guide", "横髪": "lines"}。その房だけ halo/strand で作る（比較用。既定は使わない）"""
    if k["style"] == "none": return None
    if k["style"] == "chart":
        from . import hair_chart
        if not k.get("chart"): raise ValueError("髪型 chart には、設計図の名前 hair.chart が必要です")
        part = hair_chart.build(base, k, k_outfit, k["chart"]); c = hair_chart.load(k["chart"])
        if c.get("lines"): from . import hair_lines; hair_lines.build(base, part, c["lines"]["list"], base.landmarks["head_center"][2] / c["lines"]["head"])
        return part
    with Fitting(base, head_map(base)) as f: z = base.face.V[:, 2].max() / DUMMY["top"] / f.map.k; return grow(f, dict(k, length=k["length"] * z, side=k["side"] * z), k_outfit, strand)     # 長さは身長に対する割合のまま


def grow(base, k, k_outfit, strand):
    """型紙の座標に写した素体の上で髪を作る"""
    style = k["style"]
    rng = np.random.default_rng(int(k["seed"])); sk = Skull(base); vol = k["volume"]; wave = k["wave"]; A, B = lin(k["color"]), lin(k["tip"]); parts = []; tied = style in ("twintail", "ponytail"); L = min(k["length"], .10) if style == "bob" else k["length"]; tv = .55 + .45 * vol
    def add(path, up, cut, w, th, chain=None, tone=None, kind="", **o):
        path = np.asarray(path); q_ = unit(path - C); o.setdefault('pinch', np.where(q_[:, 2] > .3, np.clip(np.sqrt(np.maximum(0, 1 - q_[:, 2] ** 2)) * 1.12 + .10, .2, 1), 1) if cut else None); hd = np.linalg.norm(np.diff(path[:cut + 1], axis=0), axis=1).sum(); tone = rng.uniform(.90, 1.06) if tone is None else tone
        if strand and any(kind.startswith(x) for x in strand): pm = o["pinch"] if o["pinch"] is not None else np.ones(len(path)); parts.append(dict(line=dict(path=path, up=np.asarray(up), cut=cut, width=w * pm, thick=1.55 * th * (.45 + .55 * pm), chain=chain, tone=tone, kind=kind, name=chain))); return
        V, F, t, x = tuft(path, w, th, up, head=hd, **o); parts.append(dict(V=V, F=F, t=t, x=x, chain=chain, path=path, cut=cut, tone=tone))
    # 頭を覆う面。生え際は肌の中へ折り込む
    na, ne = 64, 18; az = np.linspace(-math.pi, math.pi, na, endpoint=False); hl = hairline(az) if not tied else hairline(az) + D(3); G = np.stack([sk.on(az, D(89.5) + (hl - D(89.5)) * i / (ne - 1), .0035) for i in range(ne)] + [sk.on(az, hl - D(1), -.004)]); V = np.r_[G.reshape(-1, 3), sk.on(0., D(90), .0035)[None]]; j = np.arange(na); F = np.r_[tris(grid_faces(ne + 1, na))[0], np.stack([0 * j + len(V) - 1, (j + 1) % na, j], 1)]; F = F if ((V[F[0]].mean(0) - C) @ np.cross(V[F[0, 1]] - V[F[0, 0]], V[F[0, 2]] - V[F[0, 0]])) > 0 else F[:, ::-1]
    parts.append(dict(V=V, F=F, t=np.r_[np.repeat(np.linspace(0, .4, ne + 1), na), 0], x=np.zeros(len(V)), chain=None, path=None, cut=0, tone=.86))
    if not tied: loose(sk, k, style, L, vol, tv, wave, rng, add)
    else: ties = tie_up(sk, k, style, L, vol, tv, wave, rng, add)
    # 横髪：太い房の内側と前に細い房
    for sg in (1, -1):
        for i, (da, ln_, w, o_) in enumerate(((60, .78, .017, .012), (66, 1., .034, .014), (75, .80, .032, .018), (84, .58, .026, .020))):
            ln = min(k["side"], .115) if style == "bob" else k["side"]; ln = max(.04, ln * ln_ * rng.uniform(.93, 1.05)); p, up, cut = fall(sk, sg * D(da), D(80 - 2 * i), o_ * vol, ln, rng, lean=-.02, wave=wave * .6, leave=D(-6), inward=.5 if style == "bob" else 0., swing=sg * D(SIDE["az"] + 5 * i), gap=SIDE["gap"]); add(p, up, cut, w, .0085 * tv, f"Side{'L' if sg > 0 else 'R'}", kind="横髪", tip=1.5, belly=.45)
    bangs(sk, k, vol, tv, rng, add)
    if k.get("braid"): braid(sk, vol, add)
    if k["ahoge"]:
        s = np.linspace(0, 1, 18)
        for a0, sz, w in ((20, 1., .012), (-30, .62, .008)): p = sk.on(D(a0), D(84), .006 * vol) + np.c_[-.030 * np.sin(s * 2.6), math.copysign(.024, a0) * s ** 1.5, .062 * np.sin(s * 2.0)] * sz; add(p, np.repeat([[-1., 0, .2]], 18, 0), 0, w, .0035, tone=1.02, tip=1.3, step=.007)
    if strand: from .wear_strand import swap; parts = swap(base, parts, strand, int(k["seed"]))
    part = finish(base, k, sk, parts, A, B, L, style)
    if tied:
        col = (k_outfit or {}).get("ribbon", "#b8405e")
        for i, t in enumerate(ties): o = t - C; o = unit(o); base.add(ribbon(f"Halo_HairRibbon{i}", t + o * (.010 + .004 * vol) + [0, 0, .010], o + [0, 0, .15], .050 if style == "twintail" else .058, col, "Head", tail=1.1, rest=Tree(part.V, part.T)))
    return part


def loose(sk, k, style, L, vol, tv, wave, rng, add):
    """下ろした後ろ髪：内側の広い房 → 主な房 → 細い房"""
    N = int(k["strands"]); lo, hi = 80, 280; bob = style == "bob"
    def lay(cnt, off, scale, el0, w, th, jit, tip, wv=1.):
        for i in range(cnt):
            f = (i + .5 + rng.uniform(-.28, .28) * jit) / cnt; a = float(wrap(D(lo + f * (hi - lo)))); edge = min(1, abs(abs(math.degrees(a)) - 72) / 45); big = rng.uniform(.72, 1.28) if jit else 1.; ln = L * scale * (1 + .15 * jit * rng.uniform(-1, 1)) * (.74 + .26 * edge if not bob else 1 - .05 * edge)
            p, up, cut = fall(sk, a, D(el0 + rng.uniform(-6, 4)), (off + rng.uniform(0, .004)) * vol, ln, rng, lean=.05 * vol if not bob else .10 * vol, wave=wave * wv * (1 if L > .15 else .35), inward=1.1 if bob else 0., swing=None if bob else math.copysign(max(abs(a), D(118 + 8 * rng.uniform())), a)); add(p, up, cut, (hi - lo) / 180 * math.pi * .092 / cnt * w * big, th * tv, f"Back{int(np.clip(f * 6, 0, 5))}", tip=tip + (.7 if bob else 0), belly=.66 if bob else .42, twist=rng.uniform(-.25, .25) * jit * wave)
    lay(max(10, N // 2), .006, .90, 60, 2.3, .009, 0, 2.2, .5); lay(N, .013, 1., 84, 2.15, .011, 1, 1.7); lay(max(8, int(N * .55)), .020, .92, 86, 1.9, .010, 1, 1.4); lay(max(6, N // 3), .023, 1.04, 82, .75, .007, 1, 1.2, 1.4)


def tie_up(sk, k, style, L, vol, tv, wave, rng, add):
    """生え際から結び目へ集め、結び目から束を垂らす"""
    two = style == "twintail"; ties = [np.array([.010, sg * .096, 1.432]) for sg in (1, -1)] if two else [np.array([-.066, 0., 1.452])]; out = []
    for ti, tie in enumerate(ties):
        sg = 1 - 2 * ti; u0 = unit(tie - C); r0 = np.linalg.norm(sk.on(math.atan2(u0[1], u0[0]), math.asin(u0[2])) - C); tie = C + u0 * (r0 + .012 * vol + .004); out.append(tie); lift = lambda s, j: -.003 + .006 * ss(0, .12, s) + (.0025 + .0085 * s ** 1.5 + j) * vol
        def pull(v0, w, j): p, q = arc(sk, v0, u0, lambda s: lift(s, j)); p[-1] = tie; add(p, q, 17, w, .0078 * tv, tip=6, root=.6, belly=.5, pinch=None)
        n = 24 if two else 46
        for i in range(n): a = sg * D(4 + 172 * (i + .5) / n) if two else D(-180 + 360 * (i + .5) / n); pull(direction(a, float(hairline(a)) - D(1.5)), .031 * rng.uniform(.8, 1.2), rng.uniform(0, .0022))
        if two:   # 頭の中央の分け目から
            for i, th in enumerate(np.linspace(42, 212, 24)): v = np.array([math.cos(D(th)), sg * .030, math.sin(D(th))]); pull(unit(v), .030, rng.uniform(0, .0025))
        side = unit(u0 * [1, 1, 0]); perp = np.array([-side[1], side[0], 0]); m = 20; rows = [(math.sqrt((i + .5) / m), 2.39996 * i, 1.) for i in range(m)] + [(1.12, 2.1 * i + .5, .45) for i in range(6)]
        for i, (r, g, thin) in enumerate(rows):   # 結び目から垂れる束：中で太く、先でまとまる
            o = side * math.cos(g) * r + perp * math.sin(g) * r; n = max(16, int(L / .022)); s = np.linspace(0, 1, n); ln = max(.05, L * rng.uniform(.80, 1.04) * (1 - .10 * r)); ph = rng.uniform(0, 6.28); body = min(1., .45 + L / .45); fat = .010 + .043 * vol * body * np.sin(np.pi * np.clip(s * .98 + .03, 0, 1) ** .62) ** .8
            hop = np.minimum(.030, L * .12); reach = (.050 if two else .058) * vol ** .5 * (1 - np.exp(-s * max(4, L / .05))) + (.045 if two else .020) * s; p = tie + side * reach[:, None] + o * fat[:, None]; p[:, 2] += hop * np.sin(np.clip(s * L / .10, 0, np.pi)) - ln * s ** 1.12 - o[2]; p += (side * .5 + perp * sg)[None] * (wave * .034 * np.sin(.9 * math.sin(ph) + s * (5 + 5 * L)) * s)[:, None]; p = sk.clear(p, TAIL); up = np.repeat([unit(o + side * .25)], n, 0)
            add(p, up, 1, .046 * thin ** .6 * (.6 + .4 * vol), .015 * tv * thin ** .5, f"Tail{ti}", tip=1.7, root=.5, belly=.35, twist=rng.uniform(-.5, .5))
    return out


def braid(sk, vol, add):
    """耳の上から後頭部を回る三つ編み。左右から来て、後ろの中央で合わさる"""
    w, r = .0125, .0098      # 編み目の半幅、1本の太さの半分
    for sg in (1, -1):
        n = 90; t = np.linspace(0, 1, n); az = sg * np.radians(76 + 107 * t); el = np.radians(-1 - 15 * np.sin(np.pi / 2 * t)); d = direction(az, el); c = sk.on(az, el, .024 * vol + .010); T = unit(np.gradient(c, axis=0)); up = unit(np.cross(d, T)) * sg; L = np.linalg.norm(np.diff(c, axis=0), axis=1).sum(); turns = L / .050
        for j in range(3):
            ph = 2 * np.pi * (turns * t + j / 3); thin = np.minimum(1, .35 + 5 * t) * (1 - .25 * ss(.85, 1, t)); p = c + up * (w * np.sin(ph) * thin)[:, None] + d * (.0052 * np.sin(2 * ph) * thin)[:, None]; add(p, d, n - 1, 2.5 * r, 1.15 * r, tone=1.04 - .05 * j, kind="編み込み", tip=9., root=.5, belly=.92, step=.006, pinch=thin)


def bangs(sk, k, vol, tv, rng, add):
    """前髪：分け目から左右へ流れる太い房と、間を埋める細い房。目の上は短く、外へ長く"""
    part = D(7 if int(k["seed"]) % 2 else -7); b = k["bangs"]
    # (中心の方位, 幅, 長さの加減 度, 流れ 度)
    main = [(-61, .030, -21, -4), (-47, .034, -12, -5), (-32, .037, -4, -6), (-17, .036, 1, -6), (-4, .028, -5, -4), (6, .026, 0, 5), (18, .037, -3, 6), (33, .036, 1, 6), (48, .034, -10, 5), (61, .030, -20, 4)]
    def one(a, w, dl, sw, off, tip, th=.0085, kind="前髪"):
        end = D(-7 - 38 * (b - 1) + dl + rng.uniform(-2.5, 2.5)); n = 20; e = np.linspace(D(87), end, n); s = np.linspace(0, 1, n); q = part * (1 - s) ** 2 * .6 + D(a) * (.80 + .20 * ss(0, .6, s)) + D(sw) * s ** 2.2; add(sk.on(q, e, (off + .009 * np.sin(s * np.pi * .8)) * vol + .002), direction(q, e), n - 1, w, th * tv, tip=tip, root=.6, belly=.38, kind=kind)
    for i, (a, w, dl, sw) in enumerate(main): one(a + rng.uniform(-1.5, 1.5), w * rng.uniform(.92, 1.08), dl, sw, .010 + .0028 * (i % 2), 1.8, kind="前髪/主")
    for a, dl, sw in ((-54, -17, -9), (-39, -10, 2), (-24, -7, -8), (-10, -8, 3), (12, -9, 9), (26, -6, 3), (41, -9, 9), (55, -18, 2)): one(a, .013, dl, sw, .0145, 1.3, .006)
    for a in (-55, -40, -25, -10, 5, 20, 35, 50): one(a + 2, .034, 7, 0, .006, 2.4, .006)


def finish(base, k, sk, parts, A, B, L, style):
    """1つの部品へ。色は根元→毛先、房の縁と内側を暗く、頭のまわりに天使の輪"""
    V, T, col, ids, n = [], [], [], [], 0; lo = max(.45, 1.36 - max(L, .12)); hi_c = np.minimum(1, A * .35 + .74)
    for i, q in enumerate(parts):
        v, x = sk.lift(sk.settle(q["V"], q["t"]), q["t"]) if q["chain"] and q.get("clear", True) else q["V"], q["x"]; T.append(q["F"] + n); n += len(v); V.append(v); ids.append(np.full(len(v), i)); g = ss(1.36, lo, v[:, 2]) if L > .12 or style != "bob" else ss(.45, 1, q["t"]); g = g if q["chain"] else .35 * ss(.5, 1, q["t"]); c = (A * (1 - g[:, None]) + B * g[:, None]) * q["tone"] * (1 - .14 * np.abs(x) ** 3)[:, None]
        for sx, sd, s0, s1 in q.get("streak", ()): c = c * (1 - sd * np.exp(-((x - sx) / .07) ** 2) * ss(s0, s0 + .12, q["t"]) * (1 - ss(s1 - .12, s1, q["t"])))[:, None] ** np.array([1., 1.12, .75])      # 毛筋は少し紫へ
        d = v - C; el = np.degrees(np.arcsin(np.clip(d[:, 2] / np.linalg.norm(d, axis=1), -1, 1)))
        if q["path"] is not None and not str(q["chain"]).startswith("Tail"): j = 1.6 * math.sin(i * 2.7); ring = np.exp(-(((el - 38 - j + 4.5 * np.abs(x) ** 1.5) / (3.6 + .9 * math.sin(i * 5.1))) ** 4)) * .75 * (1 - .75 * np.abs(x) ** 2); c = c + (hi_c - c) * np.minimum(1, ring * 1.15)[:, None]
        elif q["path"] is not None: ring = np.exp(-(((q["t"] - .20 - .02 * math.sin(i * 2.7)) / .035) ** 4)) * .5 * (1 - np.abs(x)); c = c + (hi_c - c) * ring[:, None]
        col.append(np.clip(c, 0, 1))
    V, T, col, ids = np.concatenate(V), np.concatenate(T), np.concatenate(col), np.concatenate(ids); T, = drop_flat(V, T); chains = {}
    for name in sorted({q["chain"] for q in parts if q["chain"]}):   # 鎖の関節＝束の中心線の平均
        P = [q for q in parts if q["chain"] == name]; top = np.mean([q["path"][q["cut"]] for q in P], 0); zc = [np.minimum.accumulate(q["path"][q["cut"]:, 2]) for q in P]; ln = max(.03, float(np.percentile([top[2] - z[-1] for z in zc], 75))); m = int(np.clip(round(ln / (SIDE["joint"] if name.startswith("Side") else .10)), 2, 6)); J = [top]
        for i in range(1, m + 1): z = top[2] - ln * i / m; r = [[np.interp(-z, -y, q["path"][q["cut"]:, j]) for j in (0, 1)] for q, y in zip(P, zc) if y[-1] <= z + .02]; J.append(np.array([*(np.mean(r, 0) if r else J[-1][:2]), z]))
        chains[name] = np.array(J)
    W = {"Head": np.ones(len(V))}
    for name, J in chains.items(): b = base.rig.add_chain(f"HaloHair_{name}", "Head", J); base.chains.append(dict(bones=b, kind="hair"))
    for i, q in enumerate(parts):
        if not q["chain"]: continue
        J = chains[q["chain"]]; m = len(J) - 1; bn = [f"HaloHair_{q['chain']}_{a}" for a in range(m)]; h = np.flatnonzero(ids == i); st = [J[0][2] + .012] + [(J[a][2] + J[a + 1][2]) / 2 for a in range(m)]
        z = V[h, 2]; _, inv = np.unique(q["t"], return_inverse=True); z = (np.bincount(inv, z) / np.bincount(inv))[inv]   # 1周の平均Zで重みをそろえる（休止位置Vは不変）
        for a, w in chain_weights(["Head"] + bn, z, st).items(): W.setdefault(a, np.zeros(len(V)))[h] = w
    part = base.add(Part("Halo_Hair", V, T, [Material("Halo Hair", (1., 1., 1.), "hair", vcol=True, sphere=.30, ink=.8)], col=col, W=W, ink=np.concatenate([q.get("ink", np.ones(len(q["V"]))) for q in parts]) if any("ink" in q for q in parts) else None))
    part.piece, part.pieces = ids, [q.get("name") or f"房{i}" for i, q in enumerate(parts)]; return part      # どの点がどの房か（採点で、ずれた房の名前を出すため）
