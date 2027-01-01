# Copyright (c) 2026 Lida
"""立体のできた頭へ、設定画の目・まつ毛・眉・口・耳・頬を付ける。
  makeup.dress("projects/lida", "lida_head", "lida_face")      projects/<作品>/face/look.json の値で付け、assets/base/<新しい名前>/ に書く
絵の読み取りと部品づくりは style（絵から見た目を写す道具）。ここでは、写しただけでは合わない所を値で決める：瞳は描き起こす、眉と口の場所は多方向シートに合わせる、耳の溝は真横のコマから取る"""
import json
from pathlib import Path

import numpy as np

from ..core.geom import Tree, lin, ss


def _hex(c): return np.array([int(c[i:i + 2], 16) for i in (1, 3, 5)], float)


def iris(q, n=1024):
    """瞳を描く。q: 色と形の値（座標は瞳の半径 1、右 u・上 v）。戻り値 (n,n,3) uint8"""
    m = n * 2; a = (np.arange(m) + .5) / m * 2.08 - 1.04; u, v = np.meshgrid(a, -a); r = np.hypot(u, v); e = 2.08 / m; C = {k: _hex(c) for k, c in q["color"].items()}
    on = lambda d, soft=1.5: np.clip(.5 - d / (soft * e), 0, 1)[..., None]      # 符号つき距離（中が負）→ 塗る割合
    oval = lambda c, h, t=0.: (lambda x, y: (np.hypot(x / h[0], y / h[1]) - 1) * min(h))(np.cos(np.radians(t)) * (u - c[0]) + np.sin(np.radians(t)) * (v - c[1]), -np.sin(np.radians(t)) * (u - c[0]) + np.cos(np.radians(t)) * (v - c[1]))
    mix = lambda I, c, w: I + (c - I) * w
    I = C["light"] + (C["low"] - C["light"]) * np.clip((q["arch"][0] - v) / 1.1, 0, 1)[..., None]      # 下の明るい所
    I = mix(I, C["rimlight"], on(-(r - .80), 60) * .55 * (v < q["arch"][0])[..., None])
    I = mix(I, C["glow"], on(oval(*q["glow"]), 3))
    for s in (-1, 1): I = mix(I, C["arc"], on(np.abs(np.hypot((u - s * .06) / .56, (v + .02) / .74) - 1) * .56 - .010 * ss(-.62, .1, v), 2) * ((u * s > .2) & (v < .42) & (v > -.60))[..., None] * .8)
    top, side, power = q["arch"]; edge = top - (top - side) * np.abs(u / .9) ** power; d = edge - v; up = C["dark"] + (C["top"] - C["dark"]) * ss(.25, 1., v)[..., None]
    I = mix(I, C["mid"], on(d - .055, 3)); I = mix(I, up, on(d, 3))      # 上の濃い所（下の縁に中間の色を1段）
    for k in q.get("facet", []): I = mix(I, C["facet"], on(np.max([(u - x) * nx + (v - y) * ny for x, y, nx, ny in k["cut"]], 0), 4) * on(d + .06, 3) * k["a"])
    pu, pt, pb = q["pupil"]; p = np.where(v > pt, np.abs(u) - pu, oval((0, pt), (pu, pt - pb))); fade = 1 - ss(top - .10, top + .16, v)[..., None]; I = mix(I, C["pupil_edge"], on(p, 2) * fade); I = mix(I, C["pupil"], on(p + .035, 14) * fade)
    I = mix(I, C["spark"], on(oval((0, pt - .16), (.045, .05)), 3))
    w = q["ring"]; I = mix(I, C["ring"], on(-(r - 1 + w), 4)); I = mix(I, C["ring"], on(-(r - .995), 2))
    for c, h, t in q["white"]: I = mix(I, np.full(3, 255.), on(oval(c, h, t), 3))
    return np.clip(I.reshape(n, 2, n, 2, 3).mean((1, 3)), 0, 255).round().astype(np.uint8)


def _grow(p, d):
    """閉じた折れ線を、外へ d だけふくらませる"""
    a, b = np.roll(p, 1, 0), np.roll(p, -1, 0); t = b - a; n = np.c_[t[:, 1], -t[:, 0]] / np.maximum(np.linalg.norm(t, axis=1), 1e-9)[:, None]; area = np.sum(p[:, 0] * b[:, 1] - b[:, 0] * p[:, 1]); return p + n * d * np.sign(area)


def blush(S, q):
    """頬の赤みを、ぼかした楕円で置く。絵から写した赤みは、斜線の跡だけを薄く残す。値は、目からあごまでの長さに対する比"""
    R = S["ratio"]; h, w = R.shape[:2]; ez, eh = S["eye"]; u = S["chin"] - ez; Y, X = np.mgrid[:h, :w].astype(np.float32); keep = np.ones((h, w), np.float32); add = np.zeros((h, w), np.float32)
    for s in (-1, 1): x, y = (X - S["eyemid"] - s * eh * q["at"][0]) / u, (Y - ez) / u - q["at"][1]; d = np.hypot(x / q["size"][0], y / q["size"][1]); add = np.maximum(add, np.exp(-1.6 * d ** 2)); keep = np.minimum(keep, q["keep"] + (1 - q["keep"]) * ss(1.2, 2.2, np.hypot(x / .30, y / .20)))
    S["ratio"] = ((1 + (R - 1) * keep[..., None]) * (1 - add[..., None] * (1 - np.array(q["color"], np.float32)))).astype(np.float32)


def nose(S, q):
    """鼻の印：絵から写した跡を消し、中心に短い線を1本置く。値は、目からあごまでの長さに対する比"""
    R = S["ratio"]; h, w = R.shape[:2]; ez, _ = S["eye"]; u = S["chin"] - ez; Y, X = np.mgrid[:h, :w].astype(np.float32); x, y = (X - S["eyemid"]) / u, (Y - S["nose"]) / u; clear = ss(.10, .15, np.hypot(x, y / 1.6)); a, b = np.array(q["from"]), np.array(q["to"]); t = np.clip(((x - a[0]) * (b - a)[0] + (y - a[1]) * (b - a)[1]) / np.sum((b - a) ** 2), 0, 1); d = np.hypot(x - a[0] - t * (b - a)[0], y - a[1] - t * (b - a)[1]); k = np.clip(.5 - (d - q["wide"] * (.35 + .65 * t)) * u, 0, 1)
    S["ratio"] = ((1 + (R - 1) * clear[..., None]) * (1 - k[..., None] * (1 - np.array(q["color"], np.float32)))).astype(np.float32)


def _taper(p, q, n=24):
    """二重や眉（閉じた折れ線、内側が x の小さい方）→ 同じ中心線の、太さの決まった帯。q["wide"]: 内側から外側へ等間隔の太さ。q["span"]: 残す範囲（内側からの割合）。arch: 弧のふくらみの倍率、tilt: 外側の端を上げる量÷長さ"""
    x0, x1 = p[:, 0].min(), p[:, 0].max(); x = np.linspace(x0, x1, n); w = np.roll(p, -1, 0); c = []
    for v in x:
        k = (p[:, 0] - v) * (w[:, 0] - v) <= 0; k &= p[:, 0] != w[:, 0]; t = (v - p[k, 0]) / (w[k, 0] - p[k, 0]); y = p[k, 1] + t * (w[k, 1] - p[k, 1]); c.append((y.min() + y.max()) / 2 if len(y) else np.nan)
    c = np.array(c); ok = np.isfinite(c); c = np.polyval(np.polyfit(x[ok], c[ok], 3), x); a = np.linspace(q["span"][0], q["span"][1], n); X = x0 + a * (x1 - x0); C = np.interp(X, x, c) + q.get("up", 0); t = np.linspace(0, 1, n); C = (L := C[0] + (C[-1] - C[0]) * t) + (C - L) * q.get("arch", 1.) + q.get("tilt", 0.) * (t - .5) * (X[-1] - X[0]); h = np.interp(t, np.linspace(0, 1, len(q["wide"])), q["wide"]) / 2; return np.r_[np.c_[X, C + h], np.c_[X, C - h][::-1]]


def far_eye(b, q):
    """斜めから見たときの奥の目を、絵の描き方へ寄せる。向きごとの項目 AFXF_Design<角度>_<L|R> に入れるので、項目を 0 にすれば元の形のまま。
    1. 目のまわりを、顔の丸みに沿って手前へ回す（目と輪郭のあいだに肌が残る。離れるほど弱める）
    2. それでも裏へ回るまつ毛の先を、輪郭の手前へ起こす
    正の向き（_R）で奥になるのは本人の左目。右目には、その鏡を入れる"""
    L = b.info["landmarks"]; f = b.face; F = b.V(f); out = {}; ez = L["eye"][2]; key = lambda a, tag: f"AFXF_Design{a}_{tag}"; new = {n: {} for n in b.names}
    k = (np.abs(F[:, 2] - ez) < .008) & (F[:, 1] > .022) & (F[:, 1] < .085) & (F[:, 0] > L["eye"][0] - .06); A = np.c_[2 * F[k, 0], 2 * F[k, 1], np.ones(k.sum())]; c = np.linalg.lstsq(A, (F[k, :2] ** 2).sum(1), rcond=None)[0][:2]; ey, (ry, rz), (w0, w1) = q["center"] / 1000, np.array(q["size"]) / 1000, q["fall"]
    eye = lambda sd: {n for r in ("sclera", "iris", "cornea", "glint", "lid_shade", "lash", "line", "socket") for n in b.find(r, sd) if not n.startswith("Mouth")}
    for sd, g, tag in (("L", 1, "R"), ("R", -1, "L")):
        own, other = eye(sd), eye("R" if sd == "L" else "L"); yc = 0.
        for a, deg in zip(q["angles"], q["turn"]):
            t = np.radians(deg)      # 正面（+X）の側へ回す
            for n in b.names:
                if n in other or n.startswith(("Mouth", "Teeth", "Tongue", "Ear")): continue
                V = b.V(n); y = g * V[:, 1]; w = np.ones(len(V)) if n in own else (1 - ss(w0, w1, np.hypot((y - ey) / ry, (V[:, 2] - ez) / rz))) * (y > 0) * (V[:, 0] > c[0])
                if not w.any(): continue
                h = -t * w; dx, dy = V[:, 0] - c[0], y - c[1]; P = np.c_[c[0] + dx * np.cos(h) - dy * np.sin(h), g * (c[1] + dx * np.sin(h) + dy * np.cos(h)), V[:, 2]]; new[n][key(a, tag)] = P - V
        for n in sorted([n for n in own if n.startswith("Lash")], reverse=True):
            V0 = b.V(n); K = new[n]
            for a in q["angles"]:
                V = V0 + K[key(a, tag)]; y, x = g * V[:, 1], V[:, 0]; fit = np.polyfit(y, x, 3); low = V[:, 2] < np.percentile(V[:, 2], 6)
                if n.startswith("Lash.Upper"): yc = float(np.median(y[low & (y > np.median(y))]))
                ys = np.linspace(y.min(), y.max() + .004, 400); th = np.radians(a); r = np.polyval(fit, ys) * np.sin(th) + ys * np.cos(th); Y = ys[int(r.argmax())] - q["early"] / 1000; o = np.maximum(y - Y, 0); X = np.polyval(fit, Y); oc = max(yc - Y, 0); r1 = np.minimum(o, oc) * q["band"] + np.maximum(o - oc, 0) * q["out"]; d1 = -o * q["back"]
                nx, ny = X + r1 * np.sin(th) + d1 * np.cos(th), Y + r1 * np.cos(th) - d1 * np.sin(th); w = ss(0, .004, o); u = ss(-.004, .004, y - Y) * q["lift"] / 1000; D = np.zeros_like(V); D[:, 0] = np.where(o > 0, nx + x - np.polyval(fit, y) - x, 0) * w + u * np.cos(th); D[:, 1] = g * (np.where(o > 0, ny - y, 0) * w - u * np.sin(th)); K[key(a, tag)] = V + D - V0; out[f"{n} {a}"] = round(float(np.abs(D).max() * 1000), 1)
    for n, K in new.items():
        if K: b.put(n, None, K)
    return out | {"丸みの中心 mm": np.round(c * 1000, 1).tolist()}


def near_eye(b, q):
    """横から見るほど、手前の目を前へ寄せる（真横の絵は、目を実際より前へ描く。立体は頬と段差が出ない位置に置いてある）。向きごとの項目 AFXF_Design<角度>_<L|R> に足す。mm: 角度ごとの量。stretch: 目頭の側だけを前へ伸ばす量 mm（真横の絵は、目の横幅を立体より広く描く）。look: 瞳を前へ向ける割合。slide: 瞳だけを前へずらす量 mm（真横の絵は、瞳の前に白目を残さない）。tail: 目じりの跳ねを縮める割合（絵は、横ほど短く描く）"""
    ss_ = lambda V, g: (1 - ss(1., 2.1, np.hypot((g * V[:, 1] - q["center"] / 1000) / (q["size"][0] / 1000), (V[:, 2] - ez) / (q["size"][1] / 1000)))) * (g * V[:, 1] > 0) * ss(L["eye"][0] - .055, L["eye"][0] - .035, V[:, 0])
    f = b.face; L = b.info["landmarks"]; ez = L["eye"][2]
    for sd, g, tag in (("R", -1, "R"), ("L", 1, "L")):      # 正の向き（_R）で手前になるのは本人の右目
        own = {n for r in ("sclera", "iris", "cornea", "glint", "lid_shade", "lash", "line", "socket") for n in b.find(r, sd) if not n.startswith("Mouth")}
        for n in b.names:
            if n not in own and n != f and n not in b.find("brow", sd): continue
            V = b.V(n); w = np.ones(len(V)) if n in own else ss_(V, g); K = {}; T = np.zeros_like(V); y_ = np.concatenate([g * b.V(m)[:, 1] for m in b.find("sclera", sd)]); wide = 1 - ss(y_.min() + .15 * np.ptp(y_), y_.max(), g * V[:, 1]); wide = wide if n in own else wide * ss(.008, .016, g * V[:, 1]); look = f"eyeLookIn{'Left' if g > 0 else 'Right'}"; turn_ = b.key(n, look) if n in own and look in b.keys(n) else 0 * V; lens = float(n in {m for r in ("iris", "cornea", "glint") for m in b.find(r, sd)})
            if n.startswith("Lash.Upper"): W = np.concatenate([b.V(m) for m in b.find("socket", sd)]); e = W[(g * W[:, 1]).argmax()]; o = g * V[:, 1] - g * e[1]; t = ss(0, .004, o); mid = np.array([np.interp(v, np.sort(g * V[:, 1])[::12], V[np.argsort(g * V[:, 1])][::12, 0]) for v in g * V[:, 1]]); y1 = g * e[1] + o * (1 - t * q.get("tail", 0)); x1 = np.interp(y1, np.sort(g * V[:, 1])[::12], V[np.argsort(g * V[:, 1])][::12, 0]); T = np.c_[(x1 - mid) * t, g * (y1 - g * V[:, 1]), 0 * o]
            for a, mm, far, eye, on in zip(q["angles"], q["mm"], q.get("stretch", [0] * 9), q.get("look", [0] * 9), q.get("slide", [0] * 9)): name = f"AFXF_Design{a}_{tag}"; K[name] = (b.key(n, name) if name in b.keys(n) else 0) + np.c_[w * (mm + far * wide + on * lens) / 1000, 0 * w, 0 * w] + T * min(1., a / 45) + eye * turn_
            b.put(n, None, K)


def near_mouth(b, q):
    """斜めから見たとき、口を手前の頬の側へ回す（絵は、斜めほど口を手前へずらして描く）。向きごとの項目 AFXF_Design<角度>_<L|R> に足す"""
    f = b.face; F = b.V(f); M = b.V("Mouth.Line"); mz = float(np.median(M[:, 2])); mx = float(M[:, 0].max()); k = (np.abs(F[:, 2] - mz) < .010) & (np.abs(F[:, 1]) < .045) & (F[:, 0] > mx - .035); c = np.linalg.lstsq(np.c_[2 * F[k, 0], np.ones(k.sum())], (F[k, :2] ** 2).sum(1), rcond=None)[0][0]; (ry, rz), (w0, w1) = np.array(q["size"]) / 1000, q["fall"]
    lay = q.get("flat"); half = float(np.abs(M[:, 1]).max())      # flat: 口角を下げる量 mm（手前, 奥）。絵は、斜めほど口の線をまっすぐ寝かせて描く
    for n in b.names:
        V = b.V(n); e = np.hypot(V[:, 1] / ry, (V[:, 2] - mz) / rz); w = (1 - ss(w0, w1, e)) * (V[:, 0] > c - .01)
        if n.startswith(("Mouth", "Teeth", "Tongue")): w = np.ones(len(V))
        elif n != f or not w.any(): continue
        K = {}
        for i_, (a, deg, thin) in enumerate(zip(q["angles"], q["turn"], q["narrow"])):      # narrow: 奥側の半分を縮める割合
            for tag, g in (("R", -1), ("L", 1)): h = g * np.radians(deg) * w; name = f"AFXF_Design{a}_{tag}"; old = b.key(n, name) if name in b.keys(n) else 0; dx, dy = V[:, 0] - c, V[:, 1] * (1 - thin * w * (V[:, 1] * g < 0)); K[name] = old + np.c_[c + dx * np.cos(h) - dy * np.sin(h) - V[:, 0], dx * np.sin(h) + dy * np.cos(h) - V[:, 1], 0 * h if not lay else -np.where(V[:, 1] * g > 0, lay["near"][i_], lay["far"][i_]) / 1000 * np.minimum(np.abs(V[:, 1]) / half, 1.) ** 1.6 * w]
        b.put(n, None, K)
    return round(float(c * 1000), 1)


def far_cheek(b, q):
    """斜めから見たときの奥の頬の線を、絵の丸みに合わせる。向きごとの項目 AFXF_Design<角度>_<L|R> に足す。"in" は角度ごとに内へ入れる量 mm（マイナスで外へ）、"at" はいちばん効く高さ（瞳 0〜あご先 1）、"tall" は効く高さの幅、"wide" は横の効き始めと全部効く所（顔の半幅に対する割合。頬の外側だけを動かし、口と鼻は動かさない）。
    "line" は、続けて足す直し：{角度: [[高さ（瞳 0〜あご先 1）, 内へ入れる量 mm], …]}。頬は外へ・あごは内へ、のように高さで向きが変わる直しに使う。間はなめらかにつなぎ、表の外は 0"""
    f = b.face; V = b.V(f); L = b.info["landmarks"]; ez, cz = L["eye"][2], L["chin"][2]; t = (ez - V[:, 2]) / (ez - cz); up, lo = q["tall"]; h = np.where(t < q["at"], ss(q["at"] - up, q["at"], t), 1 - ss(q["at"], q["at"] + lo, t)); front = ss(L["chin"][0] - .075, L["chin"][0] - .030, V[:, 0]); g_ = np.arange(-.2, 1.2, .02); k = V[:, 0] > L["chin"][0] - .06; half = np.array([np.abs(V[k & (np.abs(t - v) < .02), 1]).max(initial=.01) for v in g_]); y = V[:, 1] / np.interp(t, g_, half); K = {}
    for a, mm in zip(q["angles"], q["in"]):
        for tag, s in (("R", 1), ("L", -1)):      # _R で奥になるのは、本人の左（+Y）の頬
            r = np.radians(a); w = h * front * ss(*q["wide"], s * y); name = f"AFXF_Design{a}_{tag}"; K[name] = (b.key(f, name) if name in b.keys(f) else 0) + w[:, None] * np.array([-np.sin(r), -s * np.cos(r), 0]) * mm / 1000      # 画面の横の向き。x の符号を逆にすると、45度では奥行きの向きに動いて、線が変わらない
    if q.get("line"):
        from scipy.interpolate import PchipInterpolator as Pc
        for a, P in q["line"].items():
            P = np.array(sorted(map(tuple, P)), float); P = np.r_[[[P[0, 0] - .12, 0]], P, [[P[-1, 0] + .08, 0]]]; mm = np.where((t > P[0, 0]) & (t < P[-1, 0]), Pc(P[:, 0], P[:, 1])(np.clip(t, P[0, 0], P[-1, 0])), 0.); r = np.radians(float(a))
            for tag, s in (("R", 1), ("L", -1)): w = mm * front * ss(*q.get("line_wide", q["wide"]), s * y); name = f"AFXF_Design{a}_{tag}"; K[name] = K.get(name, b.key(f, name) if name in b.keys(f) else 0) + w[:, None] * np.array([-np.sin(r), -s * np.cos(r), 0]) / 1000
    b.put(f, None, K); return int((np.abs(K[name]).max(1) > 1e-5).sum())


def above_neck(b, V):
    """上下から見る補正を、首の途中で 0 にする割合（あご先の 4cm 下で 1、6cm 下で 0）。顔の下半分を伸ばす式は、あごより下の点にも同じ量を返すので、これを掛けないと、胸もとから脚の付け根までの真ん中の点が、カメラの上下で最大 5mm 動く（2027-01-01）"""
    z = float(b.info["landmarks"]["chin"][2]); return ss(z - .060, z - .040, np.asarray(V)[:, 2])


def tilt(b, q):
    """上下から見たときの形を、絵の描き方へ寄せる。項目 AFXF_High25（上から25度）・AFXF_Low25（下から25度）に入れる。長さは mm
    down: 顔の下半分を画面の下へ伸ばす量 [鼻先, 口, あご先]（中央だけ。横は side の範囲で 0 へ。下から見てもあごがV字に残る）
    wide: 頬とあごを横へ広げる量。brow: 眉を画面の上へ上げる量 [内側の端, 外側の端]（目じりへ向けて傾いて見えるのを戻す）"""
    L = {k: np.asarray(v, float) for k, v in b.info["landmarks"].items()}; f = b.face; F = b.V(f); tr = Tree(F, b.T(f)); zs = np.array([L["chin"][2], L["mouth"][2], L["nose"][2], L["eye"][2] - .004]); cx = L["nose"][0] - .131
    # あごの裏と首：あごの線から奥へ離れるほど動かさない（動かすと、下から見たとき、裏の面が線より下へ出る）
    tri = np.load(b.dir / "head.npz")["tri"]; t9 = tri == 9; T = b.T(f); un = np.zeros(len(F), bool); un[T[t9]] = True; on = np.zeros(len(F), bool); on[T[(tri >= 0) & (tri < 9)]] = True; pos = {}; [pos.setdefault(tuple(np.round(F[i] * 1e5).astype(int)), i) for i in np.flatnonzero(on)]; edge = np.array([i for i in np.flatnonzero(un) if on[i] or tuple(np.round(F[i] * 1e5).astype(int)) in pos]); az = lambda P: np.arctan2(np.abs(P[:, 1]), P[:, 0] - cx); rad = lambda P: np.hypot(P[:, 0] - cx, P[:, 1]); o = edge[np.argsort(az(F[edge]))]; under = un & ~np.isin(np.arange(len(F)), edge); deep = np.interp(az(F), az(F[o]), rad(F[o])) - rad(F); keep = np.where(under, 1 - ss(-.004, .026, deep), 1.)
    for name, sg, r in (("AFXF_High25", 1, q["high"]), ("AFXF_Low25", -1, q["low"])):
        a = np.radians(25) * sg; up = np.array([-np.sin(a), 0, np.cos(a)]); y0, y1 = np.array(r["side"]) / 1000
        for n in b.names:
            V = b.V(n); y = np.abs(V[:, 1]); K = np.zeros_like(V)
            if n.startswith("Brow"):
                t = (y - y.min()) / max(np.ptp(y), 1e-9); d = (r["brow"][0] + (r["brow"][1] - r["brow"][0]) * t) / 1000; z = V[:, 2] + d / np.cos(a); old, _ = tr.ray(np.c_[np.full(len(V), .5), V[:, 1:]], np.broadcast_to([-1., 0, 0], V.shape)); new, _ = tr.ray(np.c_[np.full(len(V), .5), V[:, 1], z], np.broadcast_to([-1., 0, 0], V.shape)); g = old - new; K = np.c_[np.where(np.isfinite(g), g, 0), 0 * y, z - V[:, 2]]
            elif n == f or n.startswith(("Mouth", "Teeth", "Tongue")):
                neck = ss(.044, .060, np.hypot(V[:, 0] - cx, y)) * (keep * above_neck(b, V) if n == f else 1.); amt = np.interp(V[:, 2], zs, [r["down"][2], r["down"][1], r["down"][0], 0]) / 1000 * (1 - ss(y0, y1, y)) * neck * (V[:, 0] > cx); K = -amt[:, None] * up
                w = r["wide"] / 1000 * ss(.012, .045, y) * ss(zs[0] - .012, zs[0] + .008, V[:, 2]) * (1 - ss(zs[1] + .008, zs[1] + .042, V[:, 2])) * neck * ss(cx + .004, cx + .034, V[:, 0]); K[:, 1] += np.sign(V[:, 1]) * w
            if np.abs(K).max() > 1e-6: b.put(n, None, {name: K})


def smile_side(b, q):
    """斜めから見た笑顔の口を、絵の位置へ寄せる。項目 AFXF_SmileOblique45_<L|R>（笑いの強さ × 斜め。重みは film/view.py）
    笑うと口角は横と前へ出る。斜めから見ると、前へ出た分がそのまま奥の頬の側へのずれになり、口が奥の輪郭へ寄って、奥の口角が下がって見える。通常の口で合わせた補正（near_mouth）だけでは、笑った口の位置は合わない。
    "side": 手前の頬の側へ mm、"wide": 左右へ広げる mm、"up": 上へ [手前の口角, まん中, 奥の口角] mm、"size"・"fall": 一緒に動かす肌の広さ（near_mouth と同じ書き方。広げてあごの肌まで動かすと、あごの線に段ができる）"""
    f = b.face; mo = np.asarray(b.info["landmarks"]["mouth"], float); half = float(np.abs(b.V("Mouth.Line")[:, 1]).max()); ry, rz = np.array(q.get("size", (23, 13))) / 1000; w0, w1 = q.get("fall", (.9, 1.7)); r = np.radians(45); near, mid, far = np.array(q["up"], float) / 1000; y = _across(b)[1]
    for tag, s in (("R", 1), ("L", -1)):      # _R で奥になるのは、本人の左（+Y）の頬
        for n in b.names:
            V = b.V(n)
            if n.startswith(("Mouth", "Teeth", "Tongue")): w = np.ones(len(V))
            elif n == f: w = (1 - ss(w0, w1, np.hypot(V[:, 1] / ry, (V[:, 2] - mo[2]) / rz))) * (V[:, 0] > mo[0] - .035) * (1 - ss(.5, .8, s * y))      # 奥の頬の輪郭は動かさない（動かすと段ができる）
            else: continue
            u = np.clip(s * V[:, 1] / half, -1.4, 1.4); b.put(n, None, {f"AFXF_SmileOblique45_{tag}": w[:, None] * ((q["side"] - q.get("wide", 0.) * u)[:, None] / 1000 * np.array([-np.sin(r), -s * np.cos(r), 0]) + np.c_[0 * u, 0 * u, mid + np.where(u > 0, far - mid, near - mid) * u ** 2])})


LIP = {"angles": [30, 45, 60, 90], "in": [2., 3.3, 3., 1.6], "smile": 1.4, "whole": [1.2, 2.4, 2.6, 0], "dot": [.15, .4, .5, 0], "tall": [4, 16], "low": [[-1, 0], [-.5, .3], [0, .78], [.4, .95], [.7, .72], [1, .3], [1.35, 0]], "up": [[.55, 0], [1, .3], [1.35, 0]]}      # under_lip の決まった値。look.json に "under_lip": {} と書けばこの値。変える項目だけ書いてもよい


def under_lip(b, q):
    """斜めから見たとき、下唇を画面の内側（顔の奥）へ寄せる。絵は、斜めほど下唇を奥へ引いて描き、開いた口の奥側の下の縁を、口角からまっすぐ内へ切れ込ませる。3Dのままだと、口を開くほどあごが引っ込むのに下唇が残り、前へ突き出て見える。
    画面の横の向きだけに動かすので、その向きから見た高さと、正面の形は変わらない。口全体を寄せる分は、向きごとの項目 AFXF_Design<角度>_<L|R>（笑った口は AFXF_SmileOblique45）に足す。下唇だけの分は、口の開きに比例して効く項目 AFXF_LowerLip<角度>_<L|R>（笑った口は AFXF_LowerLipSmile45）に作る。閉じた口で下唇だけを寄せると、合わせ目に口の中がのぞく（悲しみの口で 11mm²）。長さは mm
    "in": 向きごとの、下唇を寄せる量。"smile": 笑った口で足す量。"low"・"up": 下唇・上唇の [横の位置（手前の口角 −1〜奥の口角 1）, 寄せる割合]。上唇は奥の口角だけを下唇とそろえる
    "whole": 向きごとの、口全体を手前へ寄せる量（閉じた口も動く。笑った口は smile_side で合わせてあるので、同じだけ戻す）。"above": その肌が、口から上へ [弱まり始め, 終わり]（鼻の下より上まで動かすと、鼻の線とつやまでずれる）。"dot": 奥の口角の丸を引っ込める量。"tall": 下唇から下へ、効きが弱まる [始まり, 終わり]。頬の輪郭は動かさない"""
    from scipy.interpolate import PchipInterpolator as Pc
    from scipy.spatial import cKDTree
    from . import lipline
    q = LIP | dict(q or {}); f = b.face; V = b.V(f); mo = np.asarray(b.info["landmarks"]["mouth"], float); M = b.V("Mouth.Line"); own = lipline.rows(b); half = float(np.abs(M[:, 1]).max()); up, lo = lipline.rims(b)
    if own is None: raise ValueError("under_lip は、絵の口（look.json の mouth の style: drawn）だけに使えます")
    wide = lambda n: b.V(n) + sum(b.key(n, k) * v for k, v in (("jawOpen", 1.), ("mouthLowerDownLeft", .4), ("mouthLowerDownRight", .4)) if k in b.keys(n)); O = wide(f); du, dl = (cKDTree(O[i]).query(O)[0] for i in (up, lo)); low = ss(.35, .65, du / np.maximum(du + dl, 1e-6))      # 上下の唇は、口を開いた形で見分ける
    y = _across(b)[1]; dz = (mo[2] - V[:, 2]) * 1000; front = V[:, 0] > mo[0] - .045; wl = low * (1 - ss(*q["tall"], dz)) * (1 - ss(3, 9, -dz)) * front; wu = (1 - low) * (1 - ss(3, 9, np.abs(dz))) * front; (ry, rz), (w0, w1) = np.array(q.get("size", (22, 8))) / 1000, q.get("fall", (.9, 2.4)); body = (1 - ss(w0, w1, np.hypot(V[:, 1] / ry, (V[:, 2] - mo[2]) / rz))) * (V[:, 0] > mo[0] - .035) * (1 - ss(*q.get("above", (4, 12)), -dz))
    def curve(t): t = np.array(t, float); c = Pc(*t.T); return lambda P, g: np.where((P[:, 1] * g / half > t[0, 0]) & (P[:, 1] * g / half < t[-1, 0]), c(np.clip(P[:, 1] * g / half, t[0, 0], t[-1, 0])), 0.)
    A, B = curve(q["low"]), curve(q["up"]); mid = float(A(np.zeros((1, 3)), 1)[0]); more = [n for n in ("Lip.Light",) if n in b.names]; src = {n: cKDTree(np.c_[V, O]).query(np.c_[b.V(n), wide(n)])[1] for n in more}; whole = q.get("whole", [0.] * len(q["angles"])); dot = q.get("dot", [0.] * len(q["angles"]))
    for a, mm, m, c, stem in [x for a, i, m, c in zip(q["angles"], q["in"], whole, dot) for x in ((a, 0., m, 0., f"AFXF_Design{a}"), (a, i, 0., c, f"AFXF_LowerLip{a}"))] + [(45, 0., -float(np.interp(45, q["angles"], whole)), 0., "AFXF_SmileOblique45"), (45, q.get("smile", 0.), 0., 0., "AFXF_LowerLipSmile45")]:
        r = np.radians(a)
        for tag, g in (("R", 1), ("L", -1)):      # _R で奥になるのは、本人の左（+Y）
            d = np.array([-np.sin(r), -g * np.cos(r), 0]) / 1000; name = f"{stem}_{tag}"; skin = mm * (wl * A(V, g) + wu * B(V, g)) * (1 - ss(.5, .85, g * y)) + m * body * (1 - ss(*q.get("far", (.30, .62)), g * y))
            for n in b.names:
                P = b.V(n)
                if n == f: k = skin
                elif n in more: k = skin[src[n]]
                elif n == "Mouth.Line": k = mm * np.where(own[0], A(P, g), B(P, g)) + m; k[own[2 if g > 0 else 1]] += c
                elif n.startswith(("Teeth.Lower", "Tongue")): k = np.full(len(P), mm * mid + m)
                elif n.startswith("Teeth"): k = np.full(len(P), float(m))
                else: continue
                b.put(n, None, {name: (b.key(n, name) if name in b.keys(n) else 0.) + k[:, None] * d})
    return {"下唇の点": int((wl > .01).sum())}


MOOD = {"Frown": {"at": .75, "ahead": .5, "views": {
            25: {"span": [-12.0, 11.3], "peak": 0.53, "line": [[0, -1.5, 0.8], [0.03, -1.26, 0.9], [0.08, -0.9, 0.82], [0.16, -0.35, 0.6], [0.25, 0.14, 0.42], [0.35, 0.53, 0.28], [0.45, 0.72, 0.2], [0.55, 0.75, 0.15], [0.65, 0.64, 0.15], [0.75, 0.44, 0.2], [0.84, 0.07, 0.38], [0.92, -0.61, 0.72], [0.97, -1.17, 0.95], [1, -1.55, 0.85]]},
            45: {"span": [-11.2, 7.4], "peak": 0.6, "line": [[0, -1, 0.8], [0.03, -0.8, 0.9], [0.08, -0.49, 0.8], [0.15, -0.13, 0.6], [0.25, 0.27, 0.4], [0.35, 0.53, 0.28], [0.45, 0.71, 0.2], [0.55, 0.8, 0.15], [0.65, 0.73, 0.15], [0.75, 0.49, 0.22], [0.85, 0.03, 0.45], [0.92, -0.48, 0.75], [0.97, -0.96, 0.95], [1, -1.25, 0.85]]},
            60: {"span": [-11.2, 3.0], "peak": 0.7, "line": [[0, -0.78, 0.8], [0.05, -0.47, 0.9], [0.12, -0.11, 0.7], [0.22, 0.21, 0.48], [0.37, 0.55, 0.3], [0.5, 0.65, 0.2], [0.66, 0.62, 0.15], [0.8, 0.3, 0.22], [0.9, -0.22, 0.4], [0.96, -0.69, 0.7], [1, -0.95, 0.7]]},
            75: {"span": [-11.0, -1.4], "peak": 0.85, "line": [[0, -0.55, 0.8], [0.06, -0.21, 0.9], [0.15, 0.11, 0.7], [0.3, 0.4, 0.45], [0.5, 0.5, 0.3], [0.7, 0.33, 0.22], [0.85, -0.01, 0.2], [1, -0.62, 0.25]]}}, "profile": .72},
        "Grit": {"at": 1., "upper": [[-1, 4.8, .6], [-.75, 4.6, 1.], [-.5, 4.3, 2.], [-.25, 3.8, 2.2], [0, 3., 2.], [.25, 2.6, 2.3], [.5, 2.6, 2.5], [.75, 2.5, 2.3], [1, 1.9, 1.7]],
                 "lower": [[-1, 4.8, .6], [-.75, 4.6, -.7], [-.5, 4.3, -.8], [-.25, 3.8, -.3], [0, 3., .2], [.25, 2.3, .1], [.5, 1.9, .5], [.75, 2.4, 1.1], [1, 1.9, 1.7]], "teeth": [1.6, 2.], "even": [.5, .8, 3.]}}      # mood_side の決まった値。見本のコマ（悲しみ 24・39・51度、怒り 20・34・49度）の口の線との差から決めた


def _as_drawn(b, stem, k, low):
    """閉じた口の線を、斜め45度の絵の線と同じ形にする（mood_side の "views"）。views は、合わせる横の向き → 線の形（span: 手前と奥の口角の横の位置 mm、peak: 口のまん中が来る割合、line: [手前からの割合, 高さ mm, 太さ mm]）。表情を組んだ形の上で行き先を決め、唇の肌・つや・歯・舌も同じだけ動かす。
    口角の位置だけを合わせると、線の曲がり方が絵と左右逆になっても数に出ない（手前の端が下へ巻き、口がへこんで見えた）。線の形そのものを書いて合わせる"""
    from scipy.interpolate import PchipInterpolator as Pc
    from scipy.ndimage import maximum_filter1d
    from scipy.spatial import cKDTree
    from ..core.geom import Tree
    from . import lipline
    from .fair import posed
    n, f, L, at = 65, b.face, "Mouth.Line", k["at"]; V = b.V(f); rest = b.V(L); half = float(np.abs(rest[:, 1]).max()); own = lipline.rows(b)
    (ry, rz), (w0, w1) = np.array(k.get("size", (24, 11))) / 1000, k.get("fall", (.9, 2.2)); mo = np.asarray(b.info["landmarks"]["mouth"], float); dz = (V[:, 2] - mo[2]) * 1000; body = (1 - ss(w0, w1, np.hypot(V[:, 1] / ry, (V[:, 2] - mo[2]) / rz))) * (V[:, 0] > mo[0] - .035) * (1 - ss(*k.get("above", (3, 13)), dz))
    kind = b.kind(f); inside = np.zeros(len(V), bool); inside[b.T(f)[kind == "oral"]] = True; inside[b.T(f)[np.isin(kind, ("skin", "skin_plain"))]] = False; more = [x for x in ("Lip.Light", "Cheek.Blush") if x in b.names]; src = {x: cKDTree(V).query(b.V(x))[1] for x in more}; mood = {"mouthFrownLeft": at, "mouthFrownRight": at, "mouthShrugLower": .25}
    if sorted(int(x) for x in k["views"]) != [25, 45, 60, 75]: raise ValueError(f"mood_side の {stem} の views は、25・45・60・75度の4つを全部書いてください（いまは {sorted(k['views'])}）")      # 重みは film/view.py が、この4つの角度で持つ
    for angle, tag, g in ((x, *y) for x in sorted(k["views"]) for y in (("R", 1), ("L", -1))):      # _R で奥になるのは、本人の左（+Y）
        q = k["views"][angle]; S, r = np.array(q["line"], float), np.radians(float(angle)); up, wide, (a, c), p = Pc(S[:, 0], S[:, 1]), Pc(S[:, 0], S[:, 2]), q["span"], q["peak"]; view = (-float(angle) * g, 0, 0); far, eye = np.array([np.sin(r), g * np.cos(r), 0]), np.array([np.cos(r), -g * np.sin(r), 0]); P = posed(b, L, view, mood); o = posed(b, L, view)[n + n // 2]; y = rest[n:2 * n, 1] * g / half; t = np.clip(p + .5 * y + (.5 - p) * y * y, 0, 1)
        want = np.stack([o @ far + (a + (c - a) * t) / 1000, o[2] + up(t) / 1000], 1); i = np.argsort(y); i = i[np.r_[True, np.diff(y[i]) > 1e-6]]; now = posed(b, f, view, mood); seam = []
        for e in lipline.rims(b): h, q = np.unique(V[e, 1] * g / half, return_index=True); seam.append(Pc(h, np.stack([now[e[q]] @ far, now[e[q], 2]], 1)))
        inner = np.clip(y[i], max(e.x[0] for e in seam), min(e.x[-1] for e in seam)); field = Pc(y[i], want[i] + np.c_[k.get("tuck", .4) / 1000 * (ss(.12, 0, t[i]) - ss(.88, 1, t[i])), 0 * t[i]] - (seam[0](inner) + seam[1](inner)) / 2); lift = lambda Q: field(np.clip(Q[:, 1] * g / half, y[i[0]], y[i[-1]]))      # 唇の合わせ目そのものを、線の真下へ運ぶ（線の点を基準にすると、合わせ目の色が線の下からのぞく）
        whole = lambda d: d[:, :1] * far + d[:, 1:] * [0, 0, 1.]
        skin = whole(lift(V) * (body * (1 - ss(.55, .9, g * _across(b)[1])))[:, None]); skin[inside, 0] = np.minimum(skin[inside, 0], 0); tree = Tree(now + skin, b.T(f)); X = np.zeros((len(rest), 3)); th = wide(t) / 2000
        def on(q, back=0.):      # 絵の上の点（奥へ, 上）→ 肌のすぐ手前の点
            G = q[:, :1] * far + q[:, 1:] * [0, 0, 1.] + eye * .25; h = np.stack([tree.ray(G + [0, 0, e], np.broadcast_to(-eye, G.shape))[0] for e in (-.0006, 0, .0006)]); h = np.where(np.isfinite(h), .25 - h, -9.).max(0); return h
        rows = np.stack([want + np.c_[0 * th, th * e] for e in (1, 0, -1)]); deep = maximum_filter1d(np.max([on(q) for q in rows], 0), 5, mode="nearest"); put = lambda q, d: q[:, :1] * far + q[:, 1:] * [0, 0, 1.] + d[:, None] * eye; lead = (k["ahead"] + k.get("ahead_far", .6) * ss(.6, .95, t)) / 1000
        for j, q in enumerate(rows): X[j * n:(j + 1) * n], X[(5 + j) * n:(6 + j) * n] = put(q, deep + lead), put(q, deep + lead - .0001)
        hide = put(want, deep - .0015); X[3 * n:4 * n] = X[4 * n:5 * n] = hide; X[-2 * n:-n] = X[-n:] = hide      # 唇の裏へ折り返す面は、閉じた口では肌の中へしまう
        for s_, e in ((own[1], -g), (own[2], g)): z = int(np.argmin(y) if e < 0 else np.argmax(y)); q = rest[s_] - rest[s_][0]; q = np.c_[q[:, 1] * g, q[:, 2]]; q = q / np.maximum(np.linalg.norm(q, axis=1), 1e-9)[:, None]; X[s_] = put(want[z] + q * th[z], np.full(len(q), deep[z] + lead[z] - .00005))      # 口角の丸は、線の端と同じ太さの丸
        for x in b.names:
            if x == f: d = skin
            elif x == L: d = X - P
            elif x in more: d = skin[src[x]]; d = np.tile(d.mean(0), (len(d), 1)) if x == "Lip.Light" else d
            elif x.startswith(("Teeth", "Tongue", "Mouth.Tongue")): d = whole(lift(b.V(x))); d = np.tile(d.mean(0), (len(d), 1)) if "Tongue" in x else d; d[:, 0] = np.minimum(d[:, 0], 0)
            else: continue
            b.put(x, None, {f"AFXF_{stem}Oblique{angle}_{tag}": d / at})
    for x in b.names:      # 真横では、口角が頬の丸みの上を下がって、口が急に傾いて見える。表情が動かした分を戻して、斜めと同じ水平に近い線のままにする
        down = [b.key(x, m) for m in ("mouthFrownLeft", "mouthFrownRight") if m in b.keys(x)]
        if down: b.put(x, None, {f"AFXF_{stem}Oblique90_{tag}": -k.get("profile", 0.) * sum(down) for tag in "LR"})


def _even_end(b, D, mood, g, skin, own, lead, thin, soft, fill, end=1, span=(.45, .8)):
    """斜め45度で、開いた口の線の端（end: 1 奥、−1 手前）を、曲がりに沿って敷き直す。span: 効き始めと全部効く所（まん中 0〜口角 1）。D は口の線を動かす量 m（表情 mood のとき）、skin はそのときの顔の点 → 直した量。
    線の帯は高さの向きへ幅を持つので、線が縦に回る奥の口角では帯がつぶれてよじれ、輪郭がギザギザになる。thin: 帯の細い所の下限 mm、soft: ならす広さ mm、fill: 奥の端の内側を、口の中の色で埋める幅 mm（絵の、暗いくさび形。歯の縁との間に、唇の肌がのぞくのも防ぐ）"""
    from scipy.ndimage import gaussian_filter1d, maximum_filter1d
    from ..core.geom import Tree
    from .fair import posed
    n, L, f = 65, "Mouth.Line", b.face; r = np.radians(45); view = (-45. * g, 0, 0); far, eye = np.array([np.sin(r), g * np.cos(r), 0]), np.array([np.cos(r), -g * np.sin(r), 0]); P = posed(b, L, view, mood) + D; rest = b.V(L); half = float(np.abs(rest[:, 1]).max()); flat = lambda p: np.stack([p @ far, p[..., 2]], -1)
    o = np.argsort(rest[:n, 1] * g * end); row = lambda j: P[j * n:(j + 1) * n][o]; C = np.concatenate([(flat(row(0)) + flat(row(2))) / 2, ((flat(row(5)) + flat(row(7))) / 2)[::-1]]); w = np.concatenate([np.linalg.norm(flat(row(0)) - flat(row(2)), axis=1), np.linalg.norm(flat(row(5)) - flat(row(7)), axis=1)[::-1]]); u = rest[:n, 1][o] * g * end / half; m = np.r_[ss(*span, u), ss(*span, u)[::-1]][:, None]      # 上の線を端へ、下の線をまん中へ、1本につなぐ
    a = np.r_[0, np.cumsum(np.maximum(np.linalg.norm(np.diff(C, axis=0), axis=1), 1e-7))]; grid = np.arange(0, a[-1] + 1e-4, 1e-4); even = lambda v, d=1.: np.stack([np.interp(a, grid, gaussian_filter1d(np.interp(grid, a, c), soft * 10 * d, mode="nearest")) for c in np.reshape(v, (2 * n, -1)).T], 1)      # 点の間隔がまちまちなので、長さに沿ってならす
    C = C + m * (even(C) - C); w = even(np.maximum(w, thin / 1000))[:, 0]; C[n - 1:n + 1], w[n - 1:n + 1] = C[n - 1:n + 1].mean(0), w[n - 1:n + 1].mean(); t = even(np.gradient(C, a, axis=0), .5); t[n - 1:n + 1] = t[n - 1:n + 1].mean(0); t /= np.maximum(np.linalg.norm(t, axis=1), 1e-9)[:, None]; out = np.stack([-t[:, 1], t[:, 0]], 1) * end      # out: 口の外の向き
    tree = Tree(skin, b.T(f)); lay = [C + out * (w * e / 2)[:, None] for e in (1, 0, -1)]
    back = C - out * (w / 2 + fill / 1000 * m[:, 0])[:, None]
    def on(q): G = q[:, :1] * far + q[:, 1:] * [0, 0, 1.] + eye * .25; h, _ = tree.ray(G, np.broadcast_to(-eye, G.shape)); return np.where(np.isfinite(h), .25 - h, -9.)
    need = np.max([on(q) for q in (*lay, (lay[2] + back) / 2, back)], 0); deep = even(maximum_filter1d(need, 9, mode="nearest"), 1.5)[:, 0]; deep += even(maximum_filter1d(np.maximum(need - deep, 0), 9, mode="nearest"), 1.)[:, 0] + lead; put = lambda q: q[:, :1] * far + q[:, 1:] * [0, 0, 1.] + deep[:, None] * eye; X = P.copy(); lay = [put(q) for q in lay]; back = put(back) - .0002 * eye
    for side, (rows, last) in enumerate((((0, 1, 2), 3), ((7, 6, 5), 4))):
        cut = (lambda q: q[:n]) if side == 0 else (lambda q: q[n:][::-1]); k = cut(m)
        for j, q in zip(rows, lay): X[j * n + o] = row(j) * (1 - k) + cut(q) * k
        X[last * n + o] = row(last) * (1 - ss(0, .35, k)) + cut(back) * ss(0, .35, k) if fill else row(last) + X[rows[2] * n + o] - row(rows[2]); X[len(X) - (2 - side) * n + o] = X[rows[2] * n + o]      # 裏へ折り返す面も、内側の縁に付けて動かす
    s_ = own[2] if g * end > 0 else own[1]; a = rest[s_] - rest[s_][0]; a = np.c_[a[:, 1] * g, a[:, 2]]; a /= np.maximum(np.linalg.norm(a, axis=1), 1e-9)[:, None]; c = (C[n - 1] + C[n]) / 2; X[s_] = (c + a * w[n] / 2) @ np.stack([far, [0, 0, 1.]]) + (max(deep[n - 1], deep[n]) - .0001) * eye      # 口角の丸は、線の端と同じ太さ
    return D + X - P


def mood_side(b, q):
    """斜めから見た、への字の口（Frown）と、食いしばった口（Grit）を、見本の口の線へ合わせる項目 AFXF_FrownOblique25・45・60・75・90_<L|R>・AFXF_GritOblique45_<L|R>。
    への字の口角は、3Dのまま回すと、奥の口角が頬の丸みで縮んで、急な坂で下へ折れて見える。絵は、斜めでも浅い弧のまま描く。食いしばった口は、奥へずれて見えるので、手前へ寄せて上の縁を上げ、奥の口角を切れ込ませる。
    q: {"Frown": {...}, "Grit": {...}}（{} なら MOOD の値。変える項目だけ書いてもよい）。への字は "views" に線の形を書く（_as_drawn）。見本の絵は、角度ごとに口の高さと傾きが少しずつ食い違う（高さ 約2.4mm、傾き 約7度）。そのまま写すと、顔を回したときに口が傾いたり戻ったりして見えるので、曲がり方だけを絵から取り、高さと傾きは、正面から真横まで同じ向きに少しずつ変わる並びにする（trace_mouth.turn で数える）。"profile": 真横で、口角が下がる分を戻す割合。以下は食いしばった口の項目。"at": その値を決めたときの表情の量（重みは表情の量に比例する）。"upper"・"lower": 上・下の唇の [横の位置（手前の口角 −1〜奥の口角 1）, 手前へ寄せる mm, 上へ mm]。lower を書かなければ upper と同じ（閉じた口は、ほぼ同じにする。奥の側だけ下唇を少し多く上げて、合わせ目から口の中が見えないようにする）。
    "dot": 口角の丸だけを上げる [手前, 奥] mm。"ahead": 口の線を、見ている側へ出す mm（肌に沈んで、線が欠けるのを防ぐ）。"teeth": 歯だけを手前へ寄せる mm [手前の端（口角まで歯で埋める）, 奥の端（口角に暗い所を残す）]。"size"・"fall"・"above": 一緒に動かす肌の広さ（under_lip と同じ）"""
    from scipy.interpolate import PchipInterpolator as Pc
    from scipy.spatial import cKDTree
    from . import lipline
    from .fair import posed
    f = b.face; V = b.V(f); mo = np.asarray(b.info["landmarks"]["mouth"], float); own = lipline.rows(b); half = float(np.abs(b.V("Mouth.Line")[:, 1]).max()); up, lo = lipline.rims(b); y = _across(b)[1]; r = np.radians(45); done = []
    if own is None: raise ValueError("mood_side は、絵の口（look.json の mouth の style: drawn）だけに使えます")
    wide = lambda x: b.V(x) + sum(b.key(x, k) * v for k, v in (("jawOpen", 1.), ("mouthLowerDownLeft", .4), ("mouthLowerDownRight", .4)) if k in b.keys(x)); O = wide(f); du, dl = (cKDTree(O[i]).query(O)[0] for i in (up, lo)); low = ss(.35, .65, du / np.maximum(du + dl, 1e-6))      # 上下の唇は、口を開いた形で見分ける
    more = [x for x in ("Lip.Light", "Cheek.Blush") if x in b.names]; src = {x: cKDTree(np.c_[V, O]).query(np.c_[b.V(x), wide(x)])[1] for x in more}      # 照れの赤みの面は、口のすぐ上まで肌に重なっている
    kind = b.kind(f); inside = np.zeros(len(V), bool); inside[b.T(f)[kind == "oral"]] = True; inside[b.T(f)[np.isin(kind, ("skin", "skin_plain"))]] = False
    bite = max([float(np.abs(b.V(x)[:, 1]).max()) for x in b.names if x.startswith("Teeth")] or [1.])      # 横の動きは、上下の歯で同じにする（別々だと、奥の端で歯の縁が段になる）
    for stem, fixed in MOOD.items():
        if stem == "Grit" and "mouthGrit" not in b.keys(f): continue
        k = fixed | dict(q.get(stem) or {})
        if "views" in k: _as_drawn(b, stem, k, low); done.append(stem); continue
        (ry, rz), (w0, w1) = np.array(k.get("size", (24, 11))) / 1000, k.get("fall", (.9, 2.2)); dz = (V[:, 2] - mo[2]) * 1000
        body = (1 - ss(w0, w1, np.hypot(V[:, 1] / ry, (V[:, 2] - mo[2]) / rz))) * (V[:, 0] > mo[0] - .035) * (1 - ss(*k.get("above", (3, 13)), dz)); A, B = (np.array(k.get(x) or k["upper"], float) for x in ("upper", "lower")); fa, fb = Pc(A[:, 0], A[:, 1:]), Pc(B[:, 0], B[:, 1:])
        for tag, g in (("R", 1), ("L", -1)):      # _R で奥になるのは、本人の左（+Y）
            def go(P, w, at=None): u = np.clip((P[:, 1] if at is None else at) * g / half / .94, -1, 1); w = np.asarray(w, float).reshape(-1, 1); return (1 - w) * fa(u) + w * fb(u)
            E = np.array([[-np.sin(r), -g * np.cos(r), 0], [0, 0, 1.]]) / 1000 / k["at"]; skin = go(V, low) * (body * (1 - ss(.55, .9, g * y)))[:, None]; moved = posed(b, f, (-45. * g, 0, 0), {"mouthGrit": k["at"]}) + skin @ E * k["at"] if k.get("even") else None      # 肌の項目を足す前に作る（足した後だと、動きが二重になる）
            for x in b.names:
                P = b.V(x)
                if x == f: D = skin
                elif x in more: D = skin[src[x]]; D = np.tile(D.mean(0), (len(P), 1)) if x == "Lip.Light" else D      # つやの点は、形を変えずに運ぶ
                elif x == "Mouth.Line":
                    n = 65; c = P[:, 1].copy(); m = P[:8 * n, 1].reshape(2, 4, n).mean(1); c[:8 * n], c[-2 * n:] = np.repeat(m, 4, 0).ravel(), m.ravel(); D = go(P, own[0] if stem == "Grit" else 0., c)      # 線の帯は、断面ごとに同じだけ運ぶ（点ごとに変えると、口角で帯がよじれる）
                    for i, e in ((1, -g), (2, g)): D[own[i]] = (fa(e) + fb(e)) / 2 + [0, k.get("dot", [0, 0])[int(e > 0)]]      # 口角の丸は、形を変えずに運ぶ
                elif x.startswith("Teeth"):
                    m = np.clip(1.25 * np.array([0, .045, .3, .7, .97, 1., 1., .5, 0]), 0, 1); w = np.tile(m, 57) if len(P) == 57 * 9 else np.ones(len(P)); w = .5 + (.5 if x.startswith("Teeth.Lower") else -.5) * w; D = go(P, w); D[:, 0] = go(P, .5 + 0 * w)[:, 0]; e = P[:, 1] * g / bite; t0, t1 = k.get("teeth", (0., 0.)); D[:, 0] += t0 * ss(.5, 1., -e) + t1 * ss(.45, 1., e)      # 噛み合わせは上下のまん中、根元は唇と一緒に動く
                elif x.startswith("Tongue") or x.startswith("Mouth.Tongue"): D = np.tile(go(np.zeros((1, 3)), 1.), (len(P), 1))
                else: continue
                D = D @ E; D += ((np.arange(len(P)) // 65 != 3) & (np.arange(len(P)) // 65 != 4))[:, None] * k.get("ahead", 1.) / 1000 / k["at"] * np.array([np.cos(r), -g * np.sin(r), 0]) if x == "Mouth.Line" else 0.      # 唇の裏へ折り返した縁（4・5列め）は出さない（歯との間に肌がのぞく）
                if x == "Mouth.Line" and k.get("even"): 
                    thin, soft, fill = k["even"]; D, a = D * k["at"], ({"mouthGrit": k["at"]}, g, moved, own, k.get("ahead", 1.) / 1000, thin); D = _even_end(b, _even_end(b, D, *a, soft, fill), *a, soft / 2, 0., -1, (.8, .96)) / k["at"]
                deep = inside if x == f else np.full(len(P), x.startswith(("Teeth", "Tongue"))); D[deep, 0] = np.minimum(D[deep, 0], 0)      # 口の中の物は、手前へ出さない（唇の上の肌を突き抜けて、細い線に見える）
                b.put(x, None, {f"AFXF_{stem}Oblique45_{tag}": D})
        done.append(stem)
    return {"表情ごとの斜めの口": done}


def _across(b):
    """顔の点ごとの (高さ 瞳 0〜あご先 1, その高さの顔の幅に対する横の位置 −1〜1)"""
    V = b.V(b.face); L = b.info["landmarks"]; ez, cz, cx = L["eye"][2], L["chin"][2], L["chin"][0]; t = (ez - V[:, 2]) / (ez - cz); g = np.arange(-.2, 1.2, .02); k = V[:, 0] > cx - .06
    return t, V[:, 1] / np.interp(t, g, [np.abs(V[k & (np.abs(t - v) < .02), 1]).max(initial=.01) for v in g])


def cheek_shift(b, q, s):
    """high_side の頬の動き。頬の表を渡すと、顔の点の動き (n,3) を返す関数。s: 奥になる側（+1 本人の左、−1 右）。"wide" は横の効き始めと全部効く所、"lips" は動かさない唇のまわりの広さ [横, 縦] mm（動かすと、口の線と歯が唇から離れる）"""
    from scipy.interpolate import PchipInterpolator as Pc
    V = b.V(b.face); L = b.info["landmarks"]; cx, mo = L["chin"][0], np.asarray(L["mouth"], float); t, y = _across(b); w0, w1 = q.get("wide", (.1, .6)); ry, rz = np.array(q.get("lips", (24, 11))) / 1000; r0, r1 = np.array(q.get("back", (100, 55))) / 1000; r = np.radians(q.get("angle", 40))
    w = ss(cx - r0, cx - r1, V[:, 0]) * ss(w0, w1, s * y) * ss(1., 1.9, np.hypot(V[:, 1] / ry, (V[:, 2] - mo[2]) / rz)); k = np.flatnonzero(w > 0); M = np.array([[np.sin(r), s * np.cos(r), 0], [0, 0, -1 / np.cos(np.radians(q.get("pitch", 22)))]]) / 1000
    def move(table):
        P = np.array(sorted(map(tuple, table)), float); P = np.r_[[[P[0, 0] - .15, 0, 0]], P, [[P[-1, 0] + .10, 0, 0]]]; T = t[k]; D = np.where(((T > P[0, 0]) & (T < P[-1, 0]))[:, None], Pc(P[:, 0], P[:, 1:])(np.clip(T, P[0, 0], P[-1, 0])), 0.); K = np.zeros_like(V, float); K[k] = w[k, None] * (D @ M); return K
    return move


def high_side(b, q):
    """上から斜めに見たときの奥の頬を、絵のように丸く残す。項目 AFXF_HighOblique25_<L|R>（斜め40度・上から22度でいちばん効く。重みは film/view.py）
    上から見ると、カメラに近い口とあごは画面の下へ、遠い奥の頬は上へずれ、口の高さの輪郭があごの細い所に当たって、頬がこけて口の端が輪郭に付く。
    "cheek": "auto"（正面の高さから見た輪郭と同じ形になるように解く。above.py）か、[[高さ（瞳 0〜あご先 1）, 画面の外へ mm, 画面の下へ mm], …]。"mouth": [奥から手前へ mm, 上へ mm]、"size": 口と一緒に動かす肌の広さ [横, 縦] mm → 使った頬の表"""
    from . import above
    if q.get("cheek", "auto") == "auto": q = dict(q, cheek=above.solve(b, q))
    f = b.face; mo = np.asarray(b.info["landmarks"]["mouth"], float); side, up = np.array(q.get("mouth", (0, 0))) / 1000; ry, rz = np.array(q.get("size", (22, 10))) / 1000; r = np.radians(q.get("angle", 40)); cp = np.cos(np.radians(q.get("pitch", 22)))
    for tag, s in (("R", 1), ("L", -1)):      # _R で奥になるのは、本人の左（+Y）の頬
        go = -side * np.array([np.sin(r), s * np.cos(r), 0]) + [0, 0, up / cp]
        for n in b.names:
            X = b.V(n)
            if n.startswith(("Mouth", "Teeth", "Tongue")): b.put(n, None, {f"AFXF_HighOblique25_{tag}": np.ones((len(X), 1)) * go})
            elif n == f: m = (1 - ss(1., 2.3, np.hypot(X[:, 1] / ry, (X[:, 2] - mo[2]) / rz))) * (X[:, 0] > mo[0] - .035); b.put(n, None, {f"AFXF_HighOblique25_{tag}": m[:, None] * go + cheek_shift(b, q, s)(q["cheek"])})
    return q["cheek"]


def neck_shade(b, q, png):
    """首の上の方（あごの下）に落ちる影を、肌の画像に入れる。あごの線の所で色がはっきり変わり、下へ向けて消える"""
    from PIL import Image
    from .style import split
    n = b.face; T = b.T(n); tri = np.load(b.dir / "head.npz")["tri"]; assert len(tri) == len(T); own = split(b, n, (tri == 9).astype(int)); V = b.V(n); k = np.flatnonzero(own == 1); i = b.i(n); L = b.info["landmarks"]; z, x = V[k, 2], V[k, 0]; low = z.min(); c = L["head_center"][0]
    a = ss(low + .004, L["chin"][2] - q["reach"] / 1000, z) * ss(c - q["back"][1] / 1000, c - q["back"][0] / 1000, x)
    I = np.asarray(Image.open(png).convert("RGB")).copy(); N = len(I); x0, x1, y0, y1 = 1000, 1512, 1660, 1720; t = np.clip((np.arange(x1 - x0) - 8) / (x1 - x0 - 16), 0, 1)[:, None]; r = 1 - t * (1 - np.array(q["color"])); I[y0:y1, x0:x1] = np.clip((1.055 * r ** (1 / 2.4) - .055) * 255, 0, 255).round().astype(np.uint8)[None]; uv = b.z[f"{i}_uv"]; uv[k] = np.stack([(x0 + 8 + a * (x1 - x0 - 16)) / N, np.full(len(k), (y0 + y1) / 2 / N)], 1); b.z[f"{i}_uv"] = uv; Image.fromarray(I).save(png); return int(len(k))


def fine(name, edge):
    """頭と首の肌の、edge mm より長い辺を割って、輪郭の角ばりを消す。目と唇の縁は、もとから細かいので割られない"""
    from ..body.form import refine
    from ..core.base import Base
    from .style import DIR
    b = Base(name); f = b.face; m = len(f.V); (DIR / name / "quads.npz").unlink(missing_ok=True); refine(f, edge, tuple(k for k in f.W if not k.startswith(("Head", "Jaw", "Neck", "Eye", "Lid", "Brow"))), 2); b.store(name, name); return [m, len(f.V)]


def resurface(name, file):
    """細かくした肌の点を、頭を作ったときに解いた面（surface.npz）へ載せ直す。粗い網目の丸みから足した点は、頬と目じりに細かいしわを残す。
    目と口の縁のそば、面から離して作った所（あご先・首・耳の付け根）は動かさない。戻り値 [動かした点の数, 最大 mm]"""
    from scipy.spatial import cKDTree
    from ..core.base import Base
    import scipy.sparse as sp
    from .skin import Skin
    if not Path(file).is_file(): return [0, 0.]
    b = Base(name); f = b.face; q = Skin.load(file); V = f.V.astype(float); skin = np.unique(f.T[np.isin(f.mat, [i for i, m in enumerate(f.mats) if m.kind == "skin"])]); X = q.at(V); d = np.linalg.norm(X - V, axis=1); L = b.landmarks
    from . import lipline, style
    body = style.Body(name); ear = float(b.parts["Ear.L"].V[:, 0].mean()); far = lambda P, a, z: ss(a, z, cKDTree(P).query(V)[0]); ring = lambda P: np.concatenate([P[:-1] + (P[1:] - P[:-1]) * t for t in np.arange(0, 1, .1)] + [P[-1:]]); eyes = np.concatenate([ring(V[[*k, k[0]]]) for k in (style.loop(body, "L"), style.loop(body, "R"))]); mouth = np.concatenate([ring(V[k]) for k in lipline.rims(body)])      # 縁は、点と点の間も線として扱う（間の点が動くと、閉じた口が開く）
    gp = np.unique(np.round(V * 1e6).astype(np.int64), axis=0, return_inverse=True)[1].ravel(); ink = np.zeros(gp.max() + 1, bool); ink[gp[np.unique(f.T[np.isin(f.mat, [i for i, m in enumerate(f.mats) if m.kind != "skin"])])]] = True; seam = np.array([v for v in skin if ink[gp[v]] and np.linalg.norm(V[v] - mouth, axis=1).min() < .006]); mouth = np.concatenate([mouth, V[seam]]) if len(seam) else mouth      # 口の中の面と点を共有する所も、口の縁に数える
    w = far(eyes, .009, .020) * ss(ear - .010, ear + .015, V[:, 0]) * far(mouth, .0012, .0045) * (1 - ss(.0022, .0040, d)) * ss(L["chin"][2] - .002, L["chin"][2] + .012, V[:, 2]); on = np.zeros(len(V)); on[skin] = 1; V1 = V + (X - V) * (w * on)[:, None]
    # 目のまわりは、面に目の形が混ざっていて載せられない。足した点のでこぼこを、まわりの平均でならす
    g = np.unique(np.round(V * 1e6).astype(np.int64), axis=0, return_inverse=True)[1].ravel(); T = g[f.T]; m = g.max() + 1; e = np.concatenate([T[:, [0, 1]], T[:, [1, 2]], T[:, [2, 0]]]); A = sp.csr_matrix((np.ones(2 * len(e)), (np.r_[e[:, 0], e[:, 1]], np.r_[e[:, 1], e[:, 0]])), (m, m)); A.data[:] = 1; M = sp.diags(1 / np.maximum(np.asarray(A.sum(1)).ravel(), 1)) @ A; P = np.zeros((m, 3)); P[g] = V1; r = np.zeros(m); r[g] = on * np.maximum(far(eyes, .0012, .004) * (1 - far(eyes, .020, .030)), far(mouth, .0003, .0012) * (1 - far(mouth, .004, .008))) * ss(ear, ear + .02, V[:, 0])
    from ..core.compute import relax
    P = relax(M, P, (.55 * r[:, None], -.50 * r[:, None]), 10)
    P = relax(M, P, (.5 * r[:, None],) * 2, 4)
    # あご先の横：絵の線へ戻したあごの列と、解いた面のつなぎ目に角が残るので、ならす（まん中の線は動かさない）
    c0 = L["chin"][2]; r2 = np.zeros(m); r2[g] = on * ss(c0 - .001, c0 + .004, V[:, 2]) * (1 - ss(c0 + .026, c0 + .042, V[:, 2])) * ss(ear + .02, ear + .04, V[:, 0]) * ss(.002, .007, np.abs(V[:, 1])) * far(mouth, .006, .012)
    P = relax(M, P, (.55 * r2[:, None], -.53 * r2[:, None]), 48)
    # 目の下：まぶたの縁と頬のあいだを、両側へなめらかにつながる面で張る（縁を眼球へ寄せた分が、ふくらみとして残るため）
    from scipy.sparse.linalg import splu
    zc = np.median(eyes[:, 2]); low = np.zeros(m, bool); low[g[(on > 0) & (far(eyes, 0, 1) > 0) & (V[:, 2] < zc - .001) & (cKDTree(eyes).query(V)[0] > .0012) & (cKDTree(eyes).query(V)[0] < .019) & (V[:, 0] > ear + .02)]] = True; inner = np.zeros(m, bool); inner[g[on == 0]] = True; low &= ~inner; E = sp.coo_matrix(sp.triu(A)); wl = 1 / np.maximum(np.linalg.norm(P[E.row] - P[E.col], axis=1), 2e-4); Lw = sp.csr_matrix((np.r_[wl, wl], (np.r_[E.row, E.col], np.r_[E.col, E.row])), (m, m)); Lw = sp.eye(m) - sp.diags(1 / np.maximum(np.asarray(Lw.sum(1)).ravel(), 1e-9)) @ Lw; K = (Lw.T @ Lw).tocsr(); a_, o_ = np.flatnonzero(low), np.flatnonzero(~low); P[a_] = splu((K[a_][:, a_] + sp.eye(len(a_)) * 1e-9).tocsc()).solve(-(K[a_][:, o_] @ P[o_]))
    V1 = P[g]; D = V1 - V; f.V = V1.astype(f.V.dtype)
    # 肌の上に載る部品（まつ毛・二重の線・眉・口の線）を、すぐ下の肌と同じだけ前後に動かす（上まつ毛は縁から張り出した立体なので、そのまま）。動かさないと、肌に沈んで消える。左右と高さも動かすと、細い線が波打つ
    Ts = f.T[np.isin(f.mat, [i for i, m in enumerate(f.mats) if m.kind == "skin"])].astype(np.int32); t0, t1 = Tree(V, Ts), Tree(V1, Ts); hit = lambda t, P: .5 - t.ray(np.c_[np.full(len(P), .5), P[:, 1:]], np.broadcast_to([-1., 0, 0], P.shape))[0]
    for n_, p_ in b.parts.items():
        if n_.startswith(("Lash.Lower", "Lash.Fold", "Brow", "Mouth.Line")): P0 = p_.V.astype(float); a0, a1 = hit(t0, P0), hit(t1, P0); d_ = np.where(np.isfinite(a0) & np.isfinite(a1), a1 - a0, 0.); d_ = np.where(np.abs(d_) < .008, d_, 0.); P0[:, 0] += d_; k_ = np.isfinite(a1) & (a1 + .0004 > P0[:, 0]) & (a1 - P0[:, 0] < .003); P0[k_, 0] = a1[k_] + .0004; p_.V = P0.astype(p_.V.dtype)
    # 肌の絵は正面から貼ってあるので、左右と高さに動いた分だけ、貼る場所も動かす
    uv = f.uv.astype(float); c = np.flatnonzero((on > 0) & (np.hypot(V[:, 1], V[:, 2] - L["eye"][2]) < .05) & (V[:, 0] > ear + .05)); Q = np.c_[V[c, 1:], np.ones(len(c))]; o = np.ones(len(c))
    for _ in range(40): X2 = np.linalg.lstsq(Q * o[:, None], uv[c] * o[:, None], rcond=None)[0]; o = 1 / (1e-3 + np.linalg.norm(Q @ X2 - uv[c], axis=1)) ** .5
    front = np.linalg.norm(np.c_[V[:, 1:], np.ones(len(V))] @ X2 - uv, axis=1) < .002; uv[front] += D[front, 1:] @ X2[:2]; f.uv = uv.astype(f.uv.dtype)
    b.store(name, name); return [int((np.abs(D).max(1) > 1e-5).sum()), round(float(np.linalg.norm(D, axis=1).max() * 1000), 2)]


JAW_AT = .30      # あごの線を見る中心の高さ（瞳→あご先を 1 として、あご先から）


def jaw_edge(V, T, chin, h, ang):
    """正面から見たあご〜頬の線：あご先の上の1点から、向き ang（真横が 0・真下が −π/2）へ見て、首より手前の面のいちばん遠い所 → (半径 m, その前後 x m)。左右の遠い方"""
    P = V[T]; zo = chin[2] + JAW_AT * h; P = P[(P[:, :, 2].min(1) < zo + .4 * h) & (P[:, :, 2].max(1) > chin[2] - .010) & (P[:, :, 0].max(1) > chin[0] - .090)]; o = np.zeros((len(ang), 2))
    for g in (1, -1):
        Y, Z = g * (P[:, :, 1] - chin[1]), P[:, :, 2] - zo
        for k, a in enumerate(ang):
            c, s = np.cos(a), np.sin(a); d = Z * c - Y * s
            for i, j in ((0, 1), (1, 2), (2, 0)):
                m = d[:, i] * d[:, j] < 0
                if m.any():
                    t = (d[m, i] / (d[m, i] - d[m, j])); y, z, x = [A[m, i] + t * (A[m, j] - A[m, i]) for A in (Y, Z, P[:, :, 0])]; r = y * c + z * s; r = np.where((x > chin[0] + np.interp(y, *JAW_BACK)) & (z > -JAW_AT * h - .008), r, 0); q = r.argmax()
                    if r[q] > o[k, 0]: o[k] = r[q], x[q]
    return o.T


JAW_BACK = [0, .020, .036, .042], [-.036, -.036, -.045, -.060]      # 横 y m ごとの、首と見なす前後の境（あご先から m）


def jaw_goal(q, h, ang):
    """設計値 "jaw_line": [[瞳からあご先までの割合, 半分の幅 ÷ 瞳→あご先], …] の線を、同じ中心から見た半径 m で返す。点の間は、左右をつないだ1本のなめらかな曲線で結ぶ（半径を直線で結ぶと、点ごとに 0.1mm ほど波打つ）"""
    from scipy.interpolate import CubicSpline
    from scipy.ndimage import gaussian_filter1d
    W = np.array(q, float); W = W[np.argsort(-W[:, 0])]; P = np.c_[W[:, 1], 1 - W[:, 0] - JAW_AT] * h; P = np.r_[P[::-1] * [-1, 1], P]; t = np.r_[0, np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))]; g = np.arange(0, t[-1], .0002); C = gaussian_filter1d(CubicSpline(t, P)(g), 7., axis=0, mode="nearest"); a = np.arctan2(C[:, 1], C[:, 0]); k = np.flatnonzero((a >= -np.pi / 2) & (a < 1.) & (C[:, 0] >= 0)); return np.interp(ang, a[k], np.hypot(*C[k].T))


def jaw_line(name, q):
    """あごの底から頬までの線を、仕上がりの線 q（shape.json の "jaw_line"）へ合わせる。面を解いて細かく割った後の線は、あご先の両脇で下へふくらみ、その外で上へ、頬では内へ 2mm ほど寄るので、まっすぐなはずのあごの線が S 字に曲がる。
    線の外向きに、まわりごとなだらかに動かすだけで、前後は動かさない。線の上の端では動きを 0 にして、頬の上へつなぐ。仕上げのいちばん後ろ（唇と横顔のあと）に使う。戻り値 直す前後の、線からのずれの最大 mm"""
    from scipy.ndimage import gaussian_filter1d
    from ..core.base import Base
    b = Base(name); f = b.face; c, h = np.asarray(b.landmarks["chin"], float), float(b.landmarks["eye"][2] - b.landmarks["chin"][2]); T = f.T[np.isin(f.mat, [i for i, m in enumerate(f.mats) if m.kind == "skin"])]; V = f.V.astype(float); W = np.array(q, float); top = W[W[:, 0].argmin()]; hi = np.arctan2((1 - top[0] - JAW_AT) * h, top[1] * h); ang = np.radians(np.arange(-89.75, np.degrees(hi), .5)); goal = jaw_goal(q, h, ang); on = 1 - ss(hi - .22, hi - .02, ang); zo = c[2] + JAW_AT * h; rep = []
    for k in range(5):
        r0, x0 = jaw_edge(V, T, c, h, ang); d = (goal - r0) * on; rep.append(round(float(np.abs(d).max()) * 1000, 2))
        if k == 4: break
        d = gaussian_filter1d(np.r_[d[::-1], d], 3.)[len(d):]; y, z = np.abs(V[:, 1] - c[1]), V[:, 2] - zo; a, r = np.arctan2(z, y), np.hypot(y, z); inn = np.interp(a, ang, r0) - r; bk = c[0] + np.interp(y, *JAW_BACK) - V[:, 0]
        m = np.interp(a, ang, d, right=0) * np.exp(-(np.maximum(inn, 0) / .009) ** 2) * (1 - ss(0, .022, bk)) * (1 - ss(.010, .020, -inn)); V[:, 1] += np.sign(V[:, 1] - c[1]) * m * np.cos(a) * ss(0, .002, y); V[:, 2] += m * np.sin(a)
    f.V = V.astype(f.V.dtype); b.store(name, name); return dict(前=rep[0], 後=rep[-1])


def fold_follow(b):
    """二重の線に、まぶた以外の動き（眉・頬・小鼻）も写す。肌だけが動くと、線が肌に沈んで途切れるため。左右と高さは線に沿ったなめらかな曲線（2次）で動かし、奥行きは動いた肌のすぐ手前へ置く"""
    from scipy.spatial import cKDTree
    f = b.face; V = b.V(f); T = b.T(f)[b.kind(f) == "skin"]; i = np.unique(T); t = cKDTree(V[i])
    for sd in "LR":
        for n in [n for n in b.find("line", sd) if not n.startswith("Mouth")]:
            P = b.V(n); c = P.mean(0); near = T[np.linalg.norm(V[T].mean(1) - c, axis=1) < 1.2 * np.ptp(P[:, 1]) + .012]; d, j = t.query(P, k=6); w = 1 / np.maximum(d, .0008) ** 2; w /= w.sum(1, keepdims=True); q = np.vander((P[:, 1] - c[1]) / np.ptp(P[:, 1]), 3); K = {}
            front = lambda X, Y: (lambda r: np.where(np.isfinite(r), c[0] + .05 - r, np.nan))(Tree(X, near).ray(np.c_[np.full(len(Y), c[0] + .05), Y[:, 1:]], np.broadcast_to([-1., 0., 0.], Y.shape))[0]); lift = P[:, 0] - front(V, P)
            for k in b.keys(f):
                if k in b.keys(n) or k.startswith(("AFXF_", "Pose.", "eye")): continue
                D0 = b.key(f, k); D = (D0[i][j] * w[..., None]).sum(1)
                if np.abs(D).max() < 2e-5: continue
                D = q @ np.linalg.lstsq(q, D, rcond=None)[0]; x = front(V + D0, P + D) + np.nanmax([np.nanmedian(lift), .0004]) - P[:, 0]; D[:, 0] = np.where(np.isfinite(x), np.maximum(x, D[:, 0]), D[:, 0]); K[k] = D
            b.put(n, None, K)


def lash_tail(b):
    """閉じた目（まばたき・笑った目）で、まつ毛の目尻のはねの下側が、縮んでかたまりに見えるのを直す。閉じ線より下へ出た分を、外へ細くなる薄い縁にそろえる。下まつ毛は、閉じ線の中へしまう"""
    from .style import loop
    f = b.face; V = b.V(f)
    for sd, g, side in (("L", 1, "Left"), ("R", -1, "Right")):
        i = loop(b, sd)
        for key in (f"eyeBlink{side}", f"eyeBlinkSmile{side}"):
            if key not in b.keys(f): continue
            R = V[i] + b.key(f, key)[i]; o = np.argsort(g * R[:, 1]); y, z = g * R[o, 1], R[o, 2]; w = y[-1] - y[0]; q = np.linspace(y[0], y[-1], 25); c = np.interp(q, y, z); c = np.convolve(np.pad(c, 2, "edge"), np.ones(5) / 5, "valid"); m = float(np.clip((c[-1] - c[-5]) / (q[-1] - q[-5]), -.25, .25)); line = lambda u: np.interp(u, q, c) + m * np.maximum(u - q[-1], 0)
            for n in b.find("lash", sd):
                P = b.V(n)
                if key not in b.keys(n): continue
                D = b.key(n, key); X = P + D; u = g * X[:, 1]; far = np.clip((u - q[-1]) / max(u.max() - q[-1], 1e-6), 0, 1); e = (.012 + .010 * ss(0, .25, far)) * w * (1 - far) ** .8; h = X[:, 2] - line(u); D[:, 2] += (np.clip(h, .5 * e, 1.6 * e) if n.startswith("Lash.Lower") else np.maximum(h, -e)) - h; b.put(n, None, {key: D})


def settle(base):
    """組み立てた人物（core.base.Base）の照れの赤みの面を、すぐ下の肌と同じ陰影にする。肌の陰影の向きは、組み立ての最後に決まるので、その後に呼ぶ。赤みの無い素体では何もしない"""
    f = base.face; shade_match(base)
    p = base.parts.get("Cheek.Blush")
    if p is None or f.N is None: return
    from scipy.spatial import cKDTree
    k = np.flatnonzero(np.isin(f.mat, [i for i, m in enumerate(f.mats) if m.kind == "skin"])); i = np.unique(f.T[k]); j = i[cKDTree(f.V[i]).query(p.V)[1]]; p.N = f.N[j].copy(); p.Nk = None if f.Nk is None else np.asarray(f.Nk)[j].copy()
    for m in p.mats: m.shadow = False


def shade_match(base):
    """あごの影の面（Jaw.Shade）を、すぐ下の首の影と同じ色・同じ陰影にする。首の影は、体つきを整えた最後に塗り直される（body/tone.py の neck）"""
    p = base.parts.get("Jaw.Shade"); f = base.face
    if p is None or f.N is None: return
    from scipy.spatial import cKDTree
    j = next((k for k, m in enumerate(f.mats) if m.name == "Skin.Head"), None); t = None if j is None else f.mats[j].texture
    if t is not None:
        n = t.shape[0]; uv = np.asarray(f.uv, float) * n; i = np.unique(f.T[f.mat == j]); i = i[(np.abs(uv[i, 1] - 1690) < 2) & (uv[i, 0] > 1000) & (uv[i, 0] < 1512)]
        if len(i): k = i[cKDTree(f.V[i]).query(p.V)[1]]; p.uv = np.asarray(f.uv)[k].copy(); p.N = f.N[k].copy(); p.Nk = None if f.Nk is None else np.asarray(f.Nk)[k].copy()
    for m in p.mats: m.shadow = False; m.texture = t if t is not None else m.texture


BLUSH = dict(cheek=(.27, .15), nose=(.34, .075), down=.31, amount=(.46, .30), color=(1., .56, .56), hatch=.35)      # 照れの赤み。cheek・nose 広がり（横, 縦）、down 目からの下がり、どれも目からあごまでの長さに対する比。amount 頬と鼻の濃さ、hatch 斜めの線の濃さ


def flush(b, q):
    """照れたときの頬の赤み（項目 cheekBlush）。頬から鼻までの肌と同じ面を、濃さの違う4枚で持ち、休止では肌の下へ沈めておく。項目を上げると、薄い物から順に、全体が同時に手前へ出る（途中でも、縁の見える円にならない）。戻り値 (画像, 点の数)"""
    from PIL import Image
    from .style import loop
    q = BLUSH | dict(q or {}); f = b.face; i = b.i(f); V, T = b.V(f), b.T(f); L = b.info["landmarks"]; u = L["eye"][2] - L["chin"][2]; ey = np.mean([abs(b.V(n)[:, 1].mean() - b.mid) for sd in "LR" for n in b.find("iris", sd)]); ez = L["eye"][2]
    g = lambda y, z: np.maximum(q["amount"][0] / max(q["amount"]) * np.exp(-1.6 * (((np.abs(y - b.mid) - 1.02 * ey) / (q["cheek"][0] * u)) ** 2 + ((z - ez + q["down"] * u) / (q["cheek"][1] * u)) ** 2)), q["amount"][1] / max(q["amount"]) * np.exp(-1.6 * (((y - b.mid) / (q["nose"][0] * u)) ** 2 + ((z - ez + q["down"] * u) / (q["nose"][1] * u)) ** 2)))
    mats = b.p(f)["mats"]; mt = b.z[f"{i}_mat"].astype(int); s = g(V[:, 1], V[:, 2]) * (V[:, 0] > L["eye"][0] - .9 * u); N = np.zeros_like(V); c = np.cross(V[T[:, 1]] - V[T[:, 0]], V[T[:, 2]] - V[T[:, 0]]); [np.add.at(N, T[:, k], c) for k in range(3)]; N /= np.maximum(np.linalg.norm(N, axis=1, keepdims=True), 1e-12)
    t = np.flatnonzero((s[T] > .012).any(1) & np.isin(mt, [k for k, m in enumerate(mats) if b.roles[m] == "skin" and b.info["materials"][m]["image"] == "skin"]) & (N[T][:, :, 0].min(1) > .05)); uv = b.z[f"{i}_uv"].astype(float); p = np.unique(T[t]); A = np.c_[V[p, 1:], np.ones(len(p))]
    o = np.ones(len(p))      # 正面から貼った所だけを使う（鼻の下など、別の場所に貼った点は外す）
    for _ in range(40): X = np.linalg.lstsq(A * o[:, None], uv[p] * o[:, None], rcond=None)[0]; o = 1 / (1e-3 + np.linalg.norm(A @ X - uv[p], axis=1)) ** .5
    t = t[~np.isin(T[t], p[np.linalg.norm(A @ X - uv[p], axis=1) > .002]).any(1)]; p = np.unique(T[t])
    rim = np.concatenate([V[loop(b, sd)] for sd in "LR"]); lid = np.min(np.linalg.norm(V[p][:, None] - rim[None], axis=2), 1); c_ = ss(.012, .06, s[p]) * ss(.06, .25, N[p, 0]) * ss(.002, .008, lid)      # 端（頬の輪郭・まぶたの縁のそば）では、項目を上げても肌の下のまま
    I = np.asarray(Image.open(b.dir / "skin.png").convert("RGB")).astype(float) / 255; n = len(I); v, h = np.mgrid[:n, :n]; W = np.linalg.inv(X[:2].T) @ (np.stack([(h.ravel() + .5) / n, (v.ravel() + .5) / n]) - X[2][:, None]); y, z = W; a = g(y, z); d = (np.abs(y - b.mid) - 1.02 * ey) / u; e = (z - ez + q["down"] * u) / u; hx = d - .35 * e; r = np.abs((hx / .062 + .5) % 1 - .5) * .062; hatch = np.clip((.0042 - r) / .0016, 0, 1) * (np.abs(hx) < .155) * (np.abs(e) < .058 + .018 * np.cos(hx * 40)) * q["hatch"]
    if "stroke" in q: o_ = q["stroke"]; hx = ((y - b.mid) - np.sign(y - b.mid) * 1.02 * ey) / u - o_["slant"] * e; r = np.abs((hx / o_["step"] + .5) % 1 - .5) * o_["step"]; hatch = np.clip((o_["thin"] - r) / .0014 + .5, 0, 1) * (np.abs(hx) < o_["reach"]) * (np.abs(e) < o_["tall"] * (1 + .15 * np.cos(np.round(hx / o_["step"]) * 2.1))) * q["hatch"]      # stroke: 左右とも同じ向きに傾いた、細い斜線（step 間隔、thin 太さの半分、reach 横の範囲、tall 高さの半分、slant 傾き。÷u）
    k = np.clip(a * max(q["amount"]) + hatch * a, 0, 1).reshape(n, n, 1); lo, hi = np.floor(uv[p].min(0) * n).astype(int) - 3, np.ceil(uv[p].max(0) * n).astype(int) + 3; cut = slice(lo[1], hi[1]), slice(lo[0], hi[0]); w, h_ = hi - lo; sheet = np.concatenate([I[cut] * (1 - k[cut] * j / 4 * (1 - np.array(q["color"]))) for j in (1, 2, 3, 4)])
    re = np.full(len(V), -1); re[p] = np.arange(len(p)); m = len(p); keys = {k_: np.tile(D[p], (4, 1)) for k_ in b.keys(f) if np.abs((D := b.key(f, k_))[p]).max() > 1e-6}; at, rise = (.20, .40, .62, .84), (.0006, .0010, .0014, .0018); z0 = []; top = 0.      # at 前の層を追い越す所（項目の値）、rise 項目 1 で浮く量 m。濃い層ほど深くから速く上がる。休止ではいちばん上の層も肌の 0.12mm 下に置く（0.02mm だと、離れたカメラでは肌との前後が決まらず、まだらに透けて出る）。層ごとの差が小さいと、途中の強さで隣の層がまだらに混ざる
    for j, (x, r_) in enumerate(zip(at, rise)): top += rise[j - 1] * (x - at[j - 1]) if j else 0.; z0.append(top - r_ * x)
    keys["cheekBlush"] = np.concatenate([N[p] * (r_ * c_)[:, None] for r_ in rise]); X_ = np.concatenate([V[p] + N[p] * (d_ * c_ - .0003 * (1 - c_))[:, None] for d_ in z0]); U = np.concatenate([np.stack([(uv[p, 0] * n - lo[0]) / w, (uv[p, 1] * n - lo[1] + j * h_) / (4 * h_)], 1) for j in range(4)]); F = np.concatenate([re[T[t]] + j * m for j in range(4)])
    m0 = b.info["materials"][mats[mt[t[0]]]]; b.material("Skin.Blush", "skin_plain", "blush", m0["color"], False); b.info["images"]["blush"] = "blush.png"; b.add("Cheek.Blush", X_, F, "Skin.Blush", U, keys); return Image.fromarray(np.clip(sheet * 255, 0, 255).round().astype(np.uint8)), m


def brow_moves(b, q):
    """眉そのものの動き。q: {項目（左右の別なし）: [内側の端, 中央のふくらみ, 外側の端] の上がる量 mm。ふくらみは両端を結ぶ線からの差}。眉は絵に描いた線なので、額の肌より大きく動かし、いつも肌の手前に置く"""
    from .style import Skin
    f = b.face; rest = Skin(b)
    for sd, g, side in (("L", 1, "Left"), ("R", -1, "Right")):
        for n in b.find("brow", sd):
            V = b.V(n); a = g * (V[:, 1] - b.mid); t = (a - a.min()) / np.ptp(a); up = V[:, 0] - rest.x_at(V[:, 1], V[:, 2])
            for k, (i, c, o) in q.items():
                name = k if k in b.keys(f) else k + side
                if name not in b.keys(f): continue
                D = np.zeros_like(V); D[:, 2] = (i + (o - i) * t + 4 * c * t * (1 - t)) / 1000; at = lambda w: (lambda x: np.where(x > 0, x + np.maximum(up, .0006) + .0004 - V[:, 0], -9.) / w)(Skin(b, {name: w}).x_at(V[:, 1], V[:, 2] + w * D[:, 2])); x = np.max([at(w) for w in (.25, .5, .75, 1.)], 0); D[:, 0] = np.where(x > -1, x, 0); b.put(n, None, {name: D})      # 奥行きは、途中の強さでも肌より手前になる量


def _order(b):
    """表情の項目を、肌の並びにそろえる。並びが毎回変わると、同じ形でもファイルが一致しない"""
    first = {k: i for i, k in enumerate(sorted(b.keys(b.face)))}
    for i, n in enumerate(b.names):
        old = list(b.keys(n)); new = sorted(old, key=lambda k: (first.get(k, len(first)), k)); z = {(k, e): b.z.pop(f"{i}_k{a}{e}") for a, k in enumerate(old) for e in "id"}; b.p(n)["keys"] = new; b.z |= {f"{i}_k{a}{e}": z[k, e] for a, k in enumerate(new) for e in "id"}


def skin_tone(b, q, project=None):
    """肌の色・影・線を、見本の画面の色から決める。q: lit 日なたの肌、shadow 影の肌、line 輪郭線（どれも #rrggbb、静止画・動画の画面に出る色）、depth その影の色になる look.shade_depth。作品の character.body.skin は組み立てのときに掛かるので、その分を割っておく"""
    f = Path(project or ".") / "project.json"; own = (json.loads(f.read_text("utf8")).get("character") or {}).get("body", {}).get("skin") if f.is_file() else None; tint = np.array(lin(own or "#ffe9de")) / np.array(lin("#ffe9de"))
    a, c, l = (np.array(lin(q[k])) for k in ("lit", "shadow", "line")); base = a / 1.038 / tint; ratio = c / a * 1.038; shade = 1 - (1 - ratio) / (.8 * q.get("depth", .3))      # 1.038：静止画・動画で、光のにじみ（look.bloom の既定 .25）の分だけ、日なたが材質の色より明るく出る割合。にじみを0にして描く指摘の画面では、この分だけ暗く見える。.8：shaders.hlsl の、肌に掛かる影の濃さの割合
    for n, m in b.info["materials"].items():
        r = b.roles.get(n)
        if r in ("skin", "skin_plain"): m["color"] = [*(float(v) for v in base), 1.]
        if r in ("skin", "skin_plain", "oral", "socket") and n in b.p(b.face)["mats"]: m["ink_color"] = [float(v) for v in l]
        if r in ("skin", "skin_plain"): m["shade"] = [float(v) for v in shade]
        if n == "Skin.Head" and "rim" in q: m["rim"] = float(q["rim"])      # 縁に足す光の強さ。0 にすると、斜めの頬に出る明るい筋が消える


def dress(project, base, out):
    """戻り値 (フォルダ, 測った値)。別の場所で最後まで作ってから out へ差し替える（途中の顔を、ほかの処理に読ませないため）"""
    import shutil, time
    from .style import DIR
    for k in range(3):
        try: d, rep = _dress(project, base, f"{out}_making"); break
        except BaseException as e:
            shutil.rmtree(DIR / f"{out}_making", ignore_errors=True)      # 途中で止まった物を残さない
            if k == 2 or not isinstance(e, OSError) or isinstance(e, FileNotFoundError): raise
            time.sleep(1.)      # 書いた直後のファイルを、ほかの処理（ウイルス対策など）がつかんでいて書けないことがある
    to = DIR / out; to.mkdir(parents=True, exist_ok=True); info = json.loads((d / "base.json").read_text("utf8")); info["name"] = out; (d / "base.json").write_text(json.dumps(info, ensure_ascii=False, indent=1), "utf8"); names = {f.name for f in d.iterdir()}
    for f in sorted(d.iterdir(), key=lambda f: f.name == "base.json"):
        for k in range(40):
            try: shutil.copyfile(f, to / f.name); break
            except OSError:
                if k == 39: raise
                time.sleep(.5)      # ほかの処理が読んでいる間は待つ
    [f.unlink() for f in to.iterdir() if f.is_file() and f.name not in names]; shutil.rmtree(d); return to, rep


def _down(q):
    """look.json の "light"。down うつむいた顔（上から見た顔）を明るく保つために、顔の前の面の向きを起こす角度（body/turn.py の lit）"""
    if set(q) - {"down"} or not 0 <= float(q.get("down", 0)) <= 45: raise ValueError('light に書けるのは {"down": 0〜45（度）} だけです')
    return dict(down=float(q.get("down", 0)))


def _dress(project, base, out):
    from PIL import Image
    from . import calib, eye_art, fair, jawline, lipline, lips, look, nose_line, oral, style, tongue
    P = Path(project); q = json.loads((P / "face/look.json").read_text("utf8")); sh = json.loads((P / "face/shape.json").read_text("utf8"))
    im = look.load(P / q["front"]); st = style.read(im); Vw = calib.Views(P); side = np.asarray(Vw.panel(sh["sheet"], sh["side"])); lab = Vw.label(sh["sheet"], sh["side"]); ear_id = list(calib.COLORS).index("ear"); y = np.nonzero(lab == ear_id)[0]; st["ear"] = look.ear_paint(side, y.min(), y.max())
    deep = q["iris"].get("style") == "deep"; st["image"]["iris"] = (eye_art.iris if deep else iris)(q["iris"]); st["eye"]["glint"] = [] if deep else st["eye"]["glint"]
    M = st["mouth"]; M["line"] = M["line"] * [1, q["mouth"]["curve"]]; M["lash"] = [_grow(p * [q["mouth"]["width"], q["mouth"]["curve"]], q["mouth"]["wide"]) for p in M["lash"]]; M["uv"] = np.array([M["uv"][0] / q["mouth"]["width"], *M["uv"][1:]]); x_ = np.abs((np.arange(M["image"].shape[1]) + .5) / M["image"].shape[1] - M["uv"][2]) / abs(M["uv"][0]) * 2 / q["mouth"]["width"]; t_ = ss(q["mouth"]["ends"][0], q["mouth"]["ends"][1], x_)[None, :, None]; M["image"] = np.clip(_hex(q["mouth"]["middle"]) * (1 - t_) + _hex(q["mouth"]["end"]) * t_ + 0 * M["image"], 0, 255).astype(np.uint8); M["uv"] = np.array([M["uv"][0], M["uv"][1] / q["mouth"]["curve"], *M["uv"][2:]])
    E = st["eye"]; E["iris"] = E["iris"] * [1, 1, q["iris"]["size"], 1]; L = st["image"]["lash"].astype(float); g = L.mean(2, keepdims=True); L = (g + (L - g) * q["lash"]["color"]) * q["lash"]["dark"] * (_hex(q["lash"]["tint"]) / 255); L = eye_art.lash(E, q["lash"], L) if "shape" in q["lash"] else L
    if E["fold"]:      # 二重の線：太さを足し、赤みのある色に塗り替える
        import cv2
        E["fold"] = [_taper(p, q["fold"]) for p in E["fold"]]; m = np.zeros(L.shape[:2], np.uint8); [cv2.fillPoly(m, [np.round((_grow(p, .02) * E["uv"][:2] + E["uv"][2:]) * [L.shape[1], L.shape[0]]).astype(np.int32)], 1) for p in E["fold"]]; L[m > 0] = _hex(q["fold"]["color"])
    st["image"]["lash"] = E["image"] = np.clip(L, 0, 255).astype(np.uint8); w = q["brow"]["amount"]; st["brow"]["shape"] = [_taper(p, q["brow"]) for p in st["brow"]["shape"]]; st["brow"]["image"] = np.clip(st["brow"]["image"] * (1 - w) + _hex(q["brow"]["color"]) * w, 0, 255).astype(np.uint8)
    if st["ear"]: st["ear"]["ratio"] = np.clip(st["ear"]["ratio"], 1e-3, 1) ** q["ear"]
    blush(st["skin"], q["blush"]); nose(st["skin"], q["nose"]); lipline.paint(st["skin"], q["mouth"]); lips.paint(st["skin"], P, q["lips"]) if "lips" in q else None
    # 眉：正面のコマの眉の範囲へ（左右の平均）
    b = style.Body(base); lf = Vw.label(sh["sheet"], sh["front"]); r, c = np.nonzero(lf == list(calib.COLORS).index("brow")); k = q["mm_per_px"] / 1000; yy = (c - sh["axis"]) * k; e = np.array([[yy[yy > 0].min(), yy[yy > 0].max()], [-yy[yy < 0].max(), -yy[yy < 0].min()]]).mean(0); e = e + np.array(q["brow"].get("reach", (0, 0))) / 1000; z = q["chin_z"] / 1000 + (q["chin_row"] - np.array([r.max(), r.min()])) * k + q["brow"].get("up_mm", 0) / 1000; z = z.mean() + (z - z.mean()) * q["brow"].get("flat", 1.)
    tr = Tree(b.V(b.face), b.T(b.face))
    for sd, s in (("L", 1), ("R", -1)):
        for n in b.find("brow", sd):
            V = b.V(n); a = s * V[:, 1]; a = e[0] + (a - a.min()) / np.ptp(a) * np.ptp(e); h = z[0] + (V[:, 2] - V[:, 2].min()) / np.ptp(V[:, 2]) * np.ptp(z); d, _ = tr.ray(np.c_[np.full(len(V), .5), s * a, h], np.broadcast_to([-1., 0, 0], V.shape)); W = np.c_[.5 - d + .0006, s * a, h]; W = np.where(np.isfinite(W), W, V); b.put(n, W, {x: b.key(n, x) for x in b.keys(n)})
    tmp = b.save(f"{out}_tmp")
    try: d, rep = style.wear(f"{out}_tmp", st, out)
    finally:
        import shutil; shutil.rmtree(tmp)
    b = style.Body(out); eye_art.mirror(b) if deep else None; [m.update(color=[float(v) for v in q["lid_shade"]]) for n, m in b.info["materials"].items() if "lid_shade" in q and b.roles.get(n) == "lid_shade"]; lash_tail(b); fold_follow(b); rep["奥の目 mm"] = far_eye(b, q["far_eye"]); near_eye(b, q["near_eye"]) if "near_eye" in q else None; rep["口の丸みの中心 mm"] = near_mouth(b, q["near_mouth"]); rep["奥の頬の点"] = far_cheek(b, q["far_cheek"]) if "far_cheek" in q else None; tilt(b, q["tilt"]); smile_side(b, q["smile_side"]) if "smile_side" in q else None; rep["上から斜めの頬 [高さ, 外, 下]"] = high_side(b, q["high_side"]) if "high_side" in q else None; line = lipline.wear(b, q["mouth"]); rep["首の影の点"] = neck_shade(b, q["neck"], b.dir / "skin.png"); _order(b); b.save(out); Image.fromarray(line).save(b.dir / "mouth.png"); rep["肌の点（細分の前後）"] = fine(out, q["fine_mm"]); rep["面へ載せ直した点"] = resurface(out, style.DIR / base / "surface.npz")
    if "lips" in q: rep["唇"] = lips.sculpt(out, P, q["lips"])      # 唇の形を起こしたら、口の線も新しい縁の上に作り直す
    if "side" in q.get("lips", {}): rep["横顔の口もと"] = lips.side(out, q["lips"])
    if sh.get("jaw_line"): rep["あごの線のずれ mm"] = jaw_line(out, sh["jaw_line"])
    b = style.Body(out); lipline.wear(b, q["mouth"]) if "lips" in q else None; im_, rep["照れの赤みの点"] = flush(b, q.get("flush")); eye_art.light(b, q["nose"]["light"]) if "light" in q["nose"] else None; lipline.shine(b, q["mouth"]); (rep.update({"上の歯の奥まり mm": oral.follow(b), "唇に沿わせた歯": oral.clench(b)}) if q["mouth"].get("style") == "drawn" else None); skin_tone(b, q["skin"], P) if "skin" in q else None; brow_moves(b, q["brow_move"]) if "brow_move" in q else None; (eye_art.clear(b), eye_art.bow(b, q["lash"]["bow"]) if "bow" in q["lash"] else None, eye_art.lids(b, *((q["lash"]["shut"], eye_art.SHUT) if "shut" in q["lash"] else ()), **({"q": q["lash"]} if "closed" in q["lash"] else {})), rep.update({"奥の目尻のすき間をふさいだ量 mm": eye_art.hold(b), "下まつ毛の線の太さ（休みに対する割合）[直す前, 後]": eye_art.lower(b)}) if "closed" in q["lash"] else None) if "shape" in q["lash"] else None; eye_art.fill(b) if deep else None; lipline.ahead(b, q["mouth"].get("ahead")) if "lips" in q else None; rep.update(under_lip(b, q["under_lip"])) if "under_lip" in q else None; rep.update(mood_side(b, q["mood_side"])) if "mood_side" in q else None; rep.update({"鼻の下を直した量 mm": nose_line.under(b, q["nose"]["line"])}) if "line" in q["nose"] else None; (rep.update({"下から見たあご mm": jawline.chin(b, base, q["jaw"]), **({"奥の目じりのふくらみ mm [前, 後]": fair.eye(b, base, q["fair"]), "斜めの輪郭 [直す前のへこみ mm, 後, 動かした量]": fair.solve(b, base, q["fair"]), "下を向いた輪郭 [細かい波 mm 前, 後]": fair.bow(b, base, q["fair"]), "開いた口の輪郭 [角のきつさ 度 前, 後]": fair.jaw(b, base, q["fair"])} if "fair" in q else {}), "奥の口角": jawline.far_corner(b, q["jaw"]), "口の端": jawline.thin(b), "奥の影": jawline.shade(b, base, q["jaw"]), "あごの線": jawline.ink(b, base, q["jaw"], **({"color": q["skin"]["line"]} if "line" in q.get("skin", {}) else {}))}) if "jaw" in q else None); (nose_line.soften(b), nose_line.draw(b, q["nose"]["line"], **({"color": q["skin"]["line"]} if "line" in q.get("skin", {}) else {}))) if "line" in q["nose"] else None; b.info.update(face_light=_down(q["light"])) if "light" in q else b.info.pop("face_light", None); rep["閉じかけの目頭にのぞいた幅 mm [前, 後]"] = eye_art.half(b) if "closed" in q.get("lash", {}) else None; rep["舌"] = tongue.wear(b, q.get("tongue")); _order(b); b.save(out); im_.save(b.dir / "blush.png")
    rep["眉の範囲 mm"] = np.round(np.r_[e, z] * 1000, 1).tolist(); return d, rep
