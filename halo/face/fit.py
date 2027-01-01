# Copyright (c) 2026 Lida
"""素体の頭を、目印に合わせて変形する。単位は mm。ただし、どの素体も「あご先〜頭頂 = HEAD」にそろえた座標（build.Raw）で解くので、下の長さはすべて頭の高さに対する比になる。
目・口・耳・首の場所は、use(raw) が素体から測る。
変形はすべて「場所 → 場所」の滑らかな写像なので、閉じたまぶた・合わさった唇・歯と口の壁の前後が、写したあとも保たれる。
  1. 頭ぜんたい（3D）：輪郭・頭・耳・眉の高さ・鼻・口・横顔の線
  2. 目のまわり（正面から見た 2D）：開きの上下の縁。奥行きは眼球の面からの浮きを保つ
  3. 眼球：場所を移す。瞳は大きさも変える"""
import numpy as np
from scipy.spatial.distance import cdist
from ..core.geom import Tree, ss, unit
HEAD, CHIN = 204.80240383148197, np.array([119., 0, 1294.6])   # そろえた座標での、あご先〜頭頂の長さと、あご先の場所
BALL = RAD = IRIS = OPEN = NECK = None   # 左の眼球の中心・半径（軸のそろった楕円体）、瞳 [y, z, 半径 y, 半径 z]、目の縁 [中心 y, z, 半分の幅 y, z]、首の体との境の点（左右の半分、前から後ろへ）
O1, O2 = np.array([0, 1332.]), np.array([0, 1405.])   # 輪郭・頭の外形を測る中心（y, z）
M_ = np.array([1., -1, 1])


def use(raw):
    """素体 raw（build.Raw）の目・口・首を測って、このファイルの基準にする"""
    global BALL, RAD, IRIS, OPEN, NECK
    X = raw.V(raw.find("iris", "L")); a, b = X.min(0), X.max(0); IRIS = np.array([(a[1] + b[1]) / 2, (a[2] + b[2]) / 2, (b[1] - a[1]) / 2, (b[2] - a[2]) / 2])
    X = raw.V(raw.find("sclera", "L")); o = X.mean(0); s = np.linalg.lstsq(np.c_[(X - o) ** 2, X - o], np.ones(len(X)), rcond=None)[0]; q = -s[3:] / (2 * s[:3]); BALL, RAD = q + o, np.sqrt((1 + (s[:3] * q ** 2).sum()) / s[:3])
    if not np.isfinite(RAD).all() or np.abs(np.sqrt((((X - BALL) / RAD) ** 2).sum(1)) - 1).max() > .03: raise ValueError(f"{raw.dir.name}: 白目の部品が楕円体ではありません。眼球の中心と半径を測れません")
    e = raw.edge(("skin", "skin_plain"), ("socket",)); e = e[e[:, 1] > 0]; a, b = e.min(0), e.max(0); OPEN = np.r_[(a + b)[1:] / 2, (b - a)[1:] / 2]
    r = raw.neck; r = r[r[:, 1] > -.5]; c = (r[:, 0].max() + r[:, 0].min()) / 2; NECK = r[np.argsort(np.arctan2(r[:, 1], r[:, 0] - c))]; RIM.clear(); RIM["mouth"] = raw.rim


class Rbf:
    """点での行き先を通る、滑らかな写像（一次式＋なめらかな山）"""
    def __init__(s, X, U, c, lam=1e-3, kind="mq"):
        X, U = np.asarray(X, float), np.asarray(U, float); s.X, s.c, s.kind = X, c, kind; n, d = X.shape; s.o = X.mean(0); P = np.c_[np.ones(n), (X - s.o) / 100]; K = s.k(X); K[np.arange(n), np.arange(n)] += lam * (-1 if kind == "mq" else 1) * n ** .5; A = np.block([[K, P], [P.T, np.zeros((d + 1,) * 2)]]); s.w = np.linalg.lstsq(A, np.r_[U, np.zeros((d + 1, U.shape[1]))], rcond=1e-12)[0]
    def k(s, Y): r2 = cdist(Y, s.X, "sqeuclidean") / 1e4; c2 = (s.c / 100) ** 2; return np.sqrt(r2 + c2) if s.kind == "mq" else .5 * r2 * np.log(r2 + 1e-12)
    def __call__(s, Y): Y = np.asarray(Y, float); return np.concatenate([np.c_[s.k(y), np.ones(len(y)), (y - s.o) / 100] @ s.w for y in np.array_split(Y, max(1, len(Y) // 4000 + 1))]) if len(Y) else np.zeros((0, s.w.shape[1]))


def ball(y, z, t=(0, 0, 0), k=1.):
    """眼球の前の面の x。t: 移した量、k: 横の倍率"""
    r = 1 - ((np.abs(y) - BALL[1] - t[1]) / (RAD[1] * k)) ** 2 - ((z - BALL[2] - t[2]) / RAD[2]) ** 2; e = .36; r = np.where(r > e, r, e * np.exp(np.minimum(r / e - 1, 0))); return BALL[0] + t[0] + RAD[0] * np.sqrt(r)


# ---------------------------------------------------------------- 測る
def hits(tr, y, z):
    y, z = np.broadcast_arrays(np.asarray(y, float), np.asarray(z, float)); d, t = tr.ray(np.stack([np.full(y.shape, 400.), y, z], -1), [-1., 0, 0]); return np.where(np.isfinite(d), 400 - d, np.nan), t


def resample(p, n):
    p = np.asarray(p, float); s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]; return np.stack([np.interp(np.linspace(0, s[-1], n), s, p[:, a]) for a in range(p.shape[1])], 1)


def polar(p, o, th):
    """折れ線 p（y≥0 側）を中心 o から見た角度 th での半径。角度は真下（輪郭）・真上（頭）が 0"""
    q = np.asarray(p, float) - o; a = np.arctan2(np.abs(q[:, 0]), np.abs(q[:, 1]) * np.sign(q[:, 1]) * np.sign(q[np.argmin(np.abs(q[:, 0])), 1])); r = np.hypot(*q.T); i = np.argsort(a); a, r = a[i], r[i]; v = np.interp(th, a, r); v[(th > a[-1] + .02) | (th < a[0] - .1)] = np.nan; return v


TH1, TH2 = np.radians(np.linspace(0, 84, 29)), np.radians(np.linspace(0, 100, 26))


def measure(parts, side="L"):
    """いまの形の目印（絵と同じ見え方で）。parts: build.Raw.view の戻り値"""
    g = 1. if side == "L" else -1.; V, T, kind = parts["face"]; tr = Tree(V, T); out = {}; q = parts[f"iris.{side}"][0]; ez = np.round((q[:, 2].min() + q[:, 2].max()) / 2)
    r = np.arange(20, 150, .4)
    y, z = g * np.sin(TH1)[:, None] * r, O1[1] - np.cos(TH1)[:, None] * r; x, _ = hits(tr, y, z); c = []
    for i in range(len(TH1)): v = x[i]; j = np.flatnonzero(np.isnan(v[1:]) | (v[:-1] - v[1:] > 6)); j = j[r[j] > 28]; k = j[0] if len(j) else len(r) - 1; c.append((r[k] + .2, v[max(k - 1, 0)]))
    out["contour"], out["contour_x"] = np.array(c).T
    y, z = g * np.sin(TH2)[:, None] * r, O2[1] + np.cos(TH2)[:, None] * r; x, _ = hits(tr, y, z); ok = ~np.isnan(x); k = np.array([np.flatnonzero(~o)[0] if (~o).any() else len(r) for o in ok]); out["skull"] = r[np.minimum(k, len(r) - 1)] - .2; out["skull_x"] = np.array([x[i, max(a - 2, 0)] for i, a in enumerate(k)])
    # 見えている目の開き：正面からの光線が最初に当たる物
    M = [(n, *parts[n][:2]) for n in (f"sclera.{side}", f"iris.{side}", f"upper.{side}", f"lower.{side}")]; yy, zz = np.arange(8, 76, .4), np.arange(ez - 33, ez + 30, .2); Y, Z = np.meshgrid(yy * g, zz, indexing="ij"); D = [hits(tr, Y, Z)[0]] + [hits(Tree(v, t), Y, Z)[0] for _, v, t in M]; D = np.nan_to_num(np.array(D), nan=-1e3); f = D.argmax(0); sock = (kind[tr.ray(np.stack([np.full(Y.shape, 400.), Y, Z], -1), [-1., 0, 0])[1]] == "socket") & (f == 0); op = (f == 1) | (f == 2) | sock
    from scipy.ndimage import label; lb, n = label(op); op = lb == 1 + np.argmax(np.bincount(lb.ravel())[1:]); w = np.flatnonzero(op.sum(1) > 1); up = np.array([[yy[i], zz[np.flatnonzero(op[i])[-1]]] for i in w]); lo = np.array([[yy[i], zz[np.flatnonzero(op[i])[0]]] for i in w]); ends = [(up[0] + lo[0]) / 2, (up[-1] + lo[-1]) / 2]; out["upper"], out["lower"] = np.vstack([ends[0], up, ends[1]]), np.vstack([ends[0], lo, ends[1]])
    a, b = q.min(0), q.max(0); out["iris"] = np.array([abs(a[1] + b[1]) / 2, (a[2] + b[2]) / 2, (b[1] - a[1]) / 2, (b[2] - a[2]) / 2]); q = parts[f"upper.{side}"][0]; out["lash_tip"] = np.abs(q[np.argmax(g * q[:, 1])][1:])
    q = parts[f"brow.{side}"][0]; o = np.argsort(np.abs(q[:, 1])); q = np.abs(q[o]); e = np.linspace(q[0, 1], q[-1, 1], 10); out["brow"] = np.array([[(e[i] + e[i + 1]) / 2, (lambda v: (v.min() + v.max()) / 2)(q[(q[:, 1] >= e[i] - .8) & (q[:, 1] <= e[i + 1] + .8), 2])] for i in range(9)]); out["brow_width"] = np.median([np.ptp(q[(q[:, 1] >= e[i]) & (q[:, 1] <= e[i + 1]), 2]) for i in range(2, 7)])
    q = V[RIM["mouth"]]; o = np.argsort(q[:, 1]); q = q[o]; e = np.linspace(q[0, 1], q[-1, 1], 9); m = np.array([[v, q[k, 2].mean() if (k := np.abs(q[:, 1] - v) < 1.6).any() else np.interp(v, q[:, 1], q[:, 2])] for v in e]); m[0], m[-1] = q[0, 1:], q[-1, 1:]; out["mouth"] = m; out["mouth_x"] = np.interp(m[:, 0], q[:, 1], q[:, 0])   # 唇の奥行きは縁の点から（光線は、閉じた唇のすき間を抜けることがある）
    zc = np.arange(1290, 1480, .5); x, _ = hits(tr, 0 * zc, zc); k = np.abs(zc - m[4, 1]) < 2.5; x[k] = np.fmax(x[k], np.interp(zc[k], zc[~k], x[~k]) - 1.); out["mid"] = np.c_[x, zc]; k = (zc > m[4, 1] + 8) & (zc < out["iris"][1]); i = np.flatnonzero(k)[np.nanargmax(x[k])]; out["nose"] = np.array([0, zc[i]]); out["chin"] = np.array([0, O1[1] - out["contour"][0]])
    b, _ = Tree(V * [-1, 1, 1], T[:, ::-1]).ray(np.stack([np.full(len(zc), 400.), 0 * zc, zc], -1), [-1., 0, 0]); out["back"] = np.c_[b - 400, zc]
    # 耳：正面から見た外形
    z = np.arange(1300, 1420, .5); yy = np.arange(110, 30, -.4); x, _ = hits(tr, g * yy[None], z[:, None]); k = [np.flatnonzero(~np.isnan(v)) for v in x]; h = np.array([yy[i[0]] if len(i) else 0 for i in k]); d = np.array([v[i[0]] if len(i) else np.nan for v, i in zip(x, k)]); out["ear"], i = ear(z, h, out["iris"][1]); out["ear_x"] = np.nan_to_num(np.nanmedian(d[max(i - 4, 0):i + 5]), nan=39.) + np.array([13., 6, 23]); return out   # 奥行きは、外の点から


def ear(z, h, eye):
    """横幅 h(z) の出っ張りから、耳の上（頭とのつなぎ）・外・下（あごの線とのつなぎ）と、外の点の番号。eye: 目の高さ"""
    k = lambda v: int(np.clip(np.searchsorted(z, v), 6, len(z) - 7)); t = k(eye + 34)
    while t > k(eye - 25) and h[t] - h[t + 6] < 1.2: t -= 1
    b = k(eye - 48)
    while b < t - 8 and h[b + 3] - h[b] < 2.2: b += 1
    o = b + int(round(np.flatnonzero(h[b:t + 1] > h[b:t + 1].max() - .6).mean()));   # 外側はほぼ縦の線なので、最大に近い範囲の中央
    return np.array([[h[t + 3], z[t + 3]], [h[o], z[o]], [h[b], z[b]]]), o


RIM = {}
HAIR = 6.   # 髪の外形から頭の面までの、いちばん薄い所の厚み mm

# ---------------------------------------------------------------- 絵 → mm
def to_mm(J, base, use="both", size=1., side=None):
    """目印の画素を、素体の座標（正面から見た y, z の mm）へ。あご先を素体のあご先に置き、大きさは頭の高さ（髪のない絵）か、目からあごまでと頬の幅でそろえる"""
    e = {s: np.array(J["eye"][s]["iris"][:2]) for s in "LR"}; an = np.radians(J["roll"]); R = np.array([[np.cos(an), np.sin(an)], [-np.sin(an), np.cos(an)]]); f = lambda p: np.asarray(p, float) @ R.T; el, er = f(e["L"]), f(e["R"]); xm = (el[0] + er[0]) / 2; chin = f(J["chin"]); con = f(J["contour"]); xc = .5 * xm + .5 * chin[0]; H = base["chin"]
    dy = lambda: abs((el[1] + er[1]) / 2 - chin[1]); hw = lambda q, z: np.ptp(q[np.abs(q[:, 1] - z) < .06 * dy() + 1, 0]) / 2
    if "skull" in J: top = f(J["skull"])[:, 1].min(); k = (O2[1] + base["skull"][0] - H[1]) / (chin[1] - top)
    else: k = (base["iris"][1] - H[1]) / dy()
    k *= size; mm = lambda p, c=xc: np.stack([(f(p)[..., 0] - c) * k, H[1] + (chin[1] - f(p)[..., 1]) * k], -1); t = {}; ab = lambda p, s, c=xc: (lambda q: np.stack([q[..., 0] * (1 if s == "L" else -1), q[..., 1]], -1))(mm(p, c)); S = "LR" if use == "both" else use; av = lambda fn: np.mean([fn(s) for s in S], 0)
    # 顔が少し横を向いた絵でも左右を平均すれば打ち消える
    for n in ("upper", "lower"): t[n] = av(lambda s: resample(ab(J["eye"][s][n], s, xm), 41))
    t["iris"] = av(lambda s: np.r_[ab(J["eye"][s]["iris"][:2], s, xm), np.array(J["eye"][s]["iris"][2:]) * k]); t["lash_tip"] = av(lambda s: ab(J["eye"][s]["lash_tip"], s, xm)) if "skull" in J or J.get("seed") == "hand" else t["upper"][-1] + base["lash_tip"] - base["upper"][-1];   # 髪が目尻に掛かる絵では、まつ毛の先は素体の形のまま
    t["brow"] = av(lambda s: resample(ab(J["brow"][s], s, xm), 9)); w = [J.get("brow_width", {}).get(s) for s in S]
    for a in (0, 1): t["brow"][:, a] = np.polyval(np.polyfit(np.arange(9), t["brow"][:, a], 3), np.arange(9))
    t["brow_width"] = np.mean([v for v in w if v] or [0]) * k
    m = mm(J["mouth"]); m = m - [m[:, 0].mean(), 0]; m = resample(m, 9); t["mouth"] = np.c_[(m[:, 0] - m[::-1, 0]) / 2, (m[:, 1] + m[::-1, 1]) / 2]; t["nose"] = np.array([0, mm(J["nose"])[1]]); t["chin"] = H.copy()
    q = mm(J["contour"]); c = [polar(np.abs(v) * [1, 1] if 0 else np.c_[np.abs(v[:, 0]), v[:, 1]], O1, TH1) for v in (q[q[:, 0] >= -1], q[q[:, 0] <= 1])]
    with np.errstate(all="ignore"): t["contour"] = np.nanmean(c, 0); t["contour"][0] = O1[1] - H[1]
    if "hair_line" in J and "skull" not in J:   # 髪のある絵：土台の頭が髪の外形からはみ出す分だけ、内側へ縮める
        q = mm(J["hair_line"], xm); i = np.argmax(q[:, 1]); c = np.array([polar(np.vstack([[0, q[i, 1]], np.c_[np.abs(v[:, 0]), v[:, 1]]]), O2, TH2) for v in (q[q[:, 0] > 2], q[q[:, 0] < -2])])
        with np.errstate(all="ignore"): r = (np.nanmin(c, 0) - HAIR) / base["skull"]
        f_ = lambda a, b_: float(np.nanpercentile(r[(TH2 >= a) & (TH2 <= b_)], 20)) if np.isfinite(r[(TH2 >= a) & (TH2 <= b_)]).any() else 1.
        t["crown"] = (min(1., f_(.9, 1.6)), min(1., f_(0., .35)))   # 横幅と高さの縮め方
    if "skull" in J:
        q = mm(J["skull"], xm); i = np.argmax(q[:, 1]); c = [polar(np.vstack([[0, q[i, 1]], np.c_[np.abs(v[:, 0]), v[:, 1]]]), O2, TH2) for v in (q[q[:, 0] > 2], q[q[:, 0] < -2])]; c = np.array(c); t["skull"] = np.where(np.isnan(c).any(0), np.nan, c.mean(0))
        if len(J.get("ear", {})) and all("bottom" in v for v in J["ear"].values()): t["ear"] = np.mean([[ab(J["ear"][s][n], s) for n in ("top", "outer", "bottom")] for s in J["ear"]], 0)
    if J.get("neck"):   # 首の半分の幅（高さ z, 幅）。左右の縁とも肌の段だけ（髪が掛かる段は使わない）
        q = np.array(J["neck"], float); q = q[(q[:, 3] > 0) & (q[:, 4] > 0)]
        if len(q) >= 6: a, b_ = mm(q[:, [1, 0]]), mm(q[:, [2, 0]]); t["neck"] = np.c_[(a[:, 1] + b_[:, 1]) / 2, np.abs(b_[:, 0] - a[:, 0]) / 2]
    t["scale"] = k; t["center"] = (xc, xm, chin[1]); t["R"] = R; t["H"] = H; return t


def side_mm(P, t, base):
    """横顔の線を mm へ。高さは、頭の上の端（髪のない絵）か鼻先 → あごの下の端で合わせる"""
    g = -1. if not P["flip"] else 1.; L = np.array(P["line"]); me = np.array(P["menton"]); no = np.array(P["nose"]); H = t["H"][1]
    if "skull" in t: k = (O2[1] + t["skull"][0] - H) / (me[1] - P["top"])
    else: k = (t["nose"][1] + 2 - H) / (me[1] - no[1])
    f = lambda p: np.stack([(np.asarray(p, float)[..., 0]) * g * k, H + (me[1] - np.asarray(p, float)[..., 1]) * k], -1); q = np.array(P.get("neck") or np.zeros((0, 5)), float); ends = [f(q[:, [i, 0]]) for i in (1, 2)]; fr, bk = ends if g < 0 else ends[::-1]; on = (q[:, 3:5] > 0) if g < 0 else (q[:, 4:2:-1] > 0)
    if len(q) and abs(me[1] - t["center"][2]) < .15 * (t["iris"][1] - H) / t["scale"]:   # 正面と同じ配置の絵：鼻の高さから決めた縮尺と正面の縮尺は1割ほど食い違う。首の厚みは、間の縮尺がいちばん合った（同じ絵から作った立体4体と比べて）
        o = f(me); fr, bk = (o + (v - o) * (t["scale"] / k) ** .5 for v in (fr, bk))
    neck = dict(front=fr[on[:, 0]], back=bk[on[:, 1]]) if len(q) else None
    return dict(neck=neck, line=f(L), nose=f(no), menton=f(me), nasion=f(P["nasion"]), back=f(P["back"]), k=k, hair=P.get("hair", False), cut=float(f([0, P["hairline"]])[1]) - 3. if "hairline" in P else 1e9)


# ---------------------------------------------------------------- 変形
class Warp:
    """場所の写像。skin(P)：肌・まつ毛・口の中、eye(P)：眼球と瞳"""
    def __init__(s): s.steps = []; s.neck = None; s.t = np.zeros(3); s.ky = 1.; s.iris = IRIS.copy()
    def side(s, fn): s.steps.append(fn); return s
    def fade(s, P): return ss(min(NECK[0, 2], 1275), 1290, P[:, 2] + .35 * np.clip(P[:, 0] - NECK[0, 0], -60, 60))   # 首の境（前の面）から下は動かさない
    def skin(s, P):
        P = P.copy()
        for f in s.steps: P = P + f(P) * s.fade(P)[:, None]
        return P if s.neck is None else P + s.neck(P)
    def depth(s, P0, P):
        """目のまわりは、眼球の面からの浮きを元のまま保つ"""
        y, z = np.abs(P0[:, 1]), P0[:, 2]; fx = BALL[0] + RAD[0] - 68; w = s.near(y, z) * ss(fx, fx + 20, P0[:, 0]); a = P0[:, 0] - ball(y, z); P = P.copy(); P[:, 0] = P[:, 0] * (1 - w) + w * (ball(np.abs(P[:, 1]), P[:, 2], s.t, s.ky) + a); return P
    def near(s, y, z): q = np.hypot((y - OPEN[0]) / (OPEN[2] * 1.137), (z - OPEN[1]) / (OPEN[3] * 1.33)); return 1 - ss(.95, 1.45, q)
    def full(s, P): return s.depth(P, s.skin(P))
    def eye(s, P, iris):
        g = np.where(P[:, 1].mean() >= 0, 1., -1.); Q = P * [1, g, 1]
        if iris: d = Q[:, 0] - ball(Q[:, 1], Q[:, 2]); y = s.iris[0] + (Q[:, 1] - IRIS[0]) * s.iris[2] / IRIS[2]; z = s.iris[1] + (Q[:, 2] - IRIS[1]) * s.iris[3] / IRIS[3]; Q = np.c_[ball(y, z, s.t, s.ky) + d, y, z]
        else: Q = BALL + s.t + (Q - BALL) * [1, s.ky, 1]
        return Q * [1, g, 1]


def cuts(V, T, zs, wide=95.):
    """高さごとの首の断面 [z, 半分の幅, 前の端 x, 後ろの端 x]。腕や肩が入る高さは返さない"""
    out = []
    for z in zs:
        a = V[T]; e = []
        for i, j in ((0, 1), (1, 2), (2, 0)): s = (a[:, i, 2] - z) * (a[:, j, 2] - z) < 0; w = ((z - a[s, i, 2]) / (a[s, j, 2] - a[s, i, 2]))[:, None]; e.append(a[s, i] * (1 - w) + a[s, j] * w)
        e = np.vstack(e)
        if len(e) > 8 and np.abs(e[:, 1]).max() < wide: out.append([z, np.abs(e[:, 1]).max(), e[:, 0].max(), e[:, 0].min()])
    return np.array(out)


def neck_step(V, T, t, P=None):
    """首を絵の太さと前後の位置へ。V・T: 頭の変形を済ませた、頭と体の肌。首は体との境をまたぐので、頭の変形（境で止まる）とは別に動かす。
    下は胸と肩へ長めに、上はうなじへ、なだらかに消える。あごの下の面は、のどの付け根が動いた分を、あご先まで少しずつ分けて受け持つ"""
    from scipy.ndimage import gaussian_filter1d as G
    zc = t["H"][1]; q = t["neck"]; q = q[np.argsort(q[:, 0])]; hi = zc - 14; N = (P or {}).get("neck"); L = [N[k][np.argsort(N[k][:, 1])] if N and len(N[k]) >= 6 else None for k in ("front", "back")]; lo = min([q[0, 0]] + [max(v[0, 1], zc - 60) for v in L if v is not None]); c = cuts(V, T, np.linspace(lo, hi, max(4, int((hi - lo) / 4))))
    if len(c) < 3 or q[0, 0] > hi: return None
    zs, hw, xf, xb = c.T; n1 = lambda v: G(v, 1.5, mode="nearest"); base = np.interp(q[0, 0], zs, hw); ky = n1(np.where(zs >= q[0, 0], np.interp(zs, q[:, 0], q[:, 1]) / hw, q[0, 1] / base))   # 正面の絵が尽きた下は、同じ割合のまま
    if ky.min() < .6 or ky.max() > 1.8: return None   # 首ではない物を読んでいる。土台の首のまま
    tip = V[(np.abs(V[:, 1]) < 5) & (np.abs(V[:, 2] - zc) < 6)][:, 0].max(); m = (xf + xb) / 2; f1, b1 = m + (xf - m) * ky, m + (xb - m) * ky
    if L[0] is not None:   # 前後は、あご先からの距離で合わせる
        ln = P["line"]; off = tip - ln[np.abs(ln[:, 1] - P["menton"][1]) < 6][:, 0].max(); f1 = np.interp(zs, L[0][:, 1], L[0][:, 0]) + off; b1 = np.interp(zs, L[1][:, 1], L[1][:, 0]) + off if L[1] is not None else f1 - (xf - xb) * ky   # 後ろが髪で見えないときは、幅と同じ割合の厚み
    df, db = n1(f1 - xf), n1(b1 - xb); zb, top = zs, zs[-1]
    if L[0] is not None and L[1] is not None and L[1][-1, 0 + 1] > zs[-1] + 4:   # うなじ：あごより上でも、絵に肌が見えている高さまで
        e = cuts(V, T, np.arange(zs[-1] + 4, min(L[1][-1, 1] - 6, zc + 24), 4.), 200.)
        if len(e): zb = np.r_[zs, e[:, 0]]; top = zb[-1]; db = G(np.r_[b1 - xb, np.interp(e[:, 0], L[1][:, 1], L[1][:, 0]) + off - e[:, 3]], 3., mode="nearest")
    down = 60. + 2. * max(np.abs(df[0]), np.abs(db[0])); far = max(1.6, 1 + .95 * (tip - xf[-1]) / (xf[-1] - xb[-1]))
    def f(X):
        z = X[:, 2]; I = lambda v: np.interp(z, zs, v); F_, B_ = I(xf), I(xb); u = (X[:, 0] - B_) / (F_ - B_); r = np.clip(1 - u, 0, 1); up = ss(zc - 12, zc + 4, z); y = np.abs(X[:, 1]) / I(hw)   # r: 前 0 → 後ろ 1
        side = 1 - ss(1.25 - .2 * up, 2.4 - .8 * up, y); w = ss(zs[0] - down, zs[0], z) * side; front = 1 - up * ss(1., far, u); hi_ = max(zc + 16, top); wx = w * front * (1 - ss(zc + 6 + (hi_ - zc - 6) * r, zc + 36 + (hi_ + 34 - zc) * r, z)); wy = w * (1 - ss(zc - 12 + 12 * r, zc + 8 + 50 * r, z)); Db = np.interp(z, zb, db); return np.stack([(Db + (I(df) - Db) * np.clip(u, 0, 1)) * wx, X[:, 1] * (I(ky) - 1) * wy, 0 * z], 1)
    return f


def mirror(X, U):
    X, U = np.asarray(X, float), np.asarray(U, float); k = np.abs(X[:, -2]) > .5; m = M_[-X.shape[1]:]; Un = U.copy(); Un[~k, -2] = 0; return np.vstack([X, X[k] * m]), np.vstack([Un, U[k] * m])


def profile(b, t, P):
    """横顔の線のまん中の点：いまの高さ zs → 行き先の高さ zt と、前後に動かす量"""
    mid = b["mid"]; mz = b["mouth"][4, 1]; L = P["line"]; o = np.argsort(L[:, 1]); xt = lambda z: np.interp(z, L[o, 1], L[o, 0]); xb = lambda z: np.interp(z, mid[:, 1], np.nan_to_num(mid[:, 0], nan=80)); zc = b["chin"][1]; low = lambda f, a, c: (lambda z: z[np.argmin(f(z))])(np.linspace(a, c, 60)); bn, tn = b["nose"][1], P["nose"][1]; na, ta = low(xb, bn + 6, bn + 40), low(xt, tn + 6, tn + 40); a = np.array([zc, mz, bn, na, 1440, 1480]); q = np.array([zc, t["mouth"][4, 1], tn, ta, 1440, 1480]); zs = np.r_[np.linspace(zc + 5, mz - 3, 5), mz, np.linspace(mz + 2, bn - 3, 5), bn, np.linspace(bn + 3, na, 5), np.linspace(na + 6, 1470, 9)]; zt = np.interp(zs, a, q); k = (zt > ta + 14) & (zt < P.get("cut", 1e9)); k = k if k.any() else np.abs(zt - ta) < 12
    if P.get("off") is None: P["off"] = float(np.median(xb(zs[k]) - xt(zt[k])))
    from scipy.ndimage import gaussian_filter1d as G
    d = xt(zt) + P["off"] - xb(zs); c = P.get("cut", 1e9); u = zt > c
    if u.any() and (~u).any(): d[u] = d[~u][-1] * (1 - ss(c, c + 60, zt[u]))   # 生えぎわより上は髪に隠れて分からない。土台の頭へなだらかに戻す
    return zs, zt, d


def head_step(b, t, P=None, gain=1.):
    """頭ぜんたいの写像を作る。b: いまの目印、t: 行き先"""
    X, U = [], []; add = lambda x, u: (X.append(np.asarray(x, float)), U.append(np.asarray(u, float) * gain)); pf = profile(b, t, P) if P is not None else None; dx = (lambda z: float(np.interp(z, pf[0], pf[2]))) if pf else (lambda z: 0.)
    # 輪郭
    n = len(TH1); d = t["contour"] - b["contour"]; k = np.isfinite(d); last = np.flatnonzero(k)[-1]; ths = TH1
    for i in range(n):
        dr = d[i] if k[i] else (d[last] * max(0, 1 - (ths[i] - ths[last]) / .5) if i > last else np.nan)
        if np.isfinite(dr): u = np.array([np.sin(ths[i]), -np.cos(ths[i])]); add([b["contour_x"][i], u[0] * b["contour"][i], O1[1] + u[1] * b["contour"][i]], [dx(O1[1] + u[1] * b["contour"][i]) * np.exp(-(u[0] * b["contour"][i] / 34) ** 2), *(u * dr)])
    if "skull" in t:
        d = t["skull"] - b["skull"]; et = b["ear"][0, 1] + 4
        for i in range(0, len(TH2)):
            u = np.array([np.sin(TH2[i]), np.cos(TH2[i])]); z = O2[1] + u[1] * b["skull"][i]
            if np.isfinite(d[i]) and z > et: add([b["skull_x"][i], u[0] * b["skull"][i], z], [0, *(u * d[i])])
    if "ear" in t:
        for q, r, x in zip(b["ear"], t["ear"], b["ear_x"]): add([x, *q], [0, *(r - q)])
    # 目の場所・眉の高さ・鼻・口
    x = lambda y, z: float(np.nan_to_num(hits(b["tree"], y, z)[0], nan=100.)); q = b["iris"]; c = t["iris"][:2] - q[:2]; add([ball(q[0], q[1]) + 3, *q[:2]], [0, *c])
    e0, e1 = (np.vstack([v["upper"], v["lower"]]) for v in (b, t)); o0, o1 = ((e.min(0) + e.max(0)) / 2 for e in (e0, e1)); k = np.ptp(e1, axis=0) / np.ptp(e0, axis=0)   # 目の縁：開きの幅と高さの比で、傾けずに運ぶ
    for a in np.arange(8 if gain == 1 else 0) * np.pi / 4: p = o0 + np.ptp(e0, axis=0) / 2 * [np.cos(a), np.sin(a)]; add([ball(p[0], p[1]) + 2, *p], [0, *(o1 + (p - o0) * k - p)])
    m = (b["upper"][0] + b["lower"][0]) / 2, (t["upper"][0] + t["lower"][0]) / 2
    for i in (0, 4, 8): add([x(*b["brow"][i]), *b["brow"][i]], [0, *(np.array([1, .8]) * (t["brow"][i] - b["brow"][i]))])
    for i in range(9): p, r = b["mouth"][i], t["mouth"][i]; add([b["mouth_x"][i], *p], [dx(p[1]) * (1 - .35 * (p[0] / 14) ** 2 * .5), *(r - p)])
    dz = (t["mouth"][4, 1] - b["mouth"][4, 1]); kw = (t["mouth"][8, 0] / b["mouth"][8, 0] - 1) * .5
    for d in (12, 24, 38):   # 歯・舌・口の壁も唇と一緒に
        for y in (0, 14):
            for z in (-7, 6): add([b["mouth_x"][4] - d, y, b["mouth"][4, 1] + z], [dx(b["mouth"][4, 1] + 1.4 * z) if z < 0 else dx(b["mouth"][4, 1]), y * kw * (1 - d / 60), dz * (1 - max(0, d - 24) / 40)])
    if P is None:
        p = b["nose"]; dz = np.clip((t["nose"][1] + 2.0) - p[1], -8, 8); add([x(0, p[1]), *p], [0, 0, dz])
        for z in (1475, 1440, 1410): add([x(0, z), 0, z], [0, 0, 0]) if "skull" not in t else None
    else:
        # 横顔の線。まん中だけ動かすと鼻筋やあごが尾根になるので、左右へもなだらかに伝える
        zs, zt, dd = pf; bn = b["nose"][1]
        for z, w, d in zip(zs, zt, dd):
            x0 = x(0, z); add([x0, 0, z], [d, 0, w - z]); near = np.exp(-((z - bn) / 9) ** 2)   # 鼻は細く、ほかは広く
            for y, k in ((12, .85 - .6 * near), (25, .5 - .35 * near)):
                if b["chin"][1] + 14 + .5 * y < z: x1 = x(y, z); add([x1, y, z], [d * k, 0, (w - z) * k])
        B, T_ = b["back"], P["back"]; o = np.argsort(T_[:, 1])
        for z in () if P.get("hair") else (1330, 1345, 1360, 1375, 1395, 1415, 1435, 1455, 1475): z0 = np.interp(z, B[:, 1], np.nan_to_num(B[:, 0], nan=0)); add([z0, 0, z], [np.clip(np.interp(z, T_[o, 1], T_[o, 0]) + P["off"] - z0, -25, 25) * ss(1318, 1378, z), 0, 0])
    if P is None and "skull" in t:
        for z in (1475, 1440, 1410): add([x(0, z), 0, z], [0, 0, 0])
    # 後頭部〜うなじ：横の絵が無ければ元のまま。首へなめらかにつなぐ
    up = .8 * float(np.mean((t["ear"] - b["ear"])[:, 1])) if "ear" in t else 0.
    B = b["back"]; B = B[np.isfinite(B[:, 0]) & (B[:, 1] < (1326 if P is not None else 1466))]
    for q in resample(B, max(5, int(np.ptp(B[:, 1]) / 14))): dz = up * ss(1300, 1372, q[1]) * (1 - ss(1385, 1460, q[1])); add([q[0], 0, q[1]], [0, 0, dz]); add([q[0] + 9, 26, q[1]], [0, 0, dz])
    for q in resample(NECK, 7): add(q + [0, 0, 15], [0, 0, 0])
    X, U = mirror(np.array(X), np.array(U)); f = Rbf(X, U, 14., 2e-4); return f


def crown_step(b, t):
    """髪のある絵：眉より上の頭を、髪の外形に収まる大きさへ、丸ごと縮める。額の前の面は残す"""
    ky, kz = t["crown"]; z0 = max(v["brow"][:, 1].max() for v in (b, t)) - 4; kx = (ky + kz) / 2; xf = float(np.nan_to_num(hits(b["tree"], 0, z0 + 25)[0], nan=100.)); top = O2[1] + b["skull"][0]; low = O2[1]
    def f(P):
        w = ss(low - 30, z0 + 20, P[:, 2]); wx = np.clip((P[:, 2] - (low - 105)) / 85, 0, 1); wx = wx * wx * (3 - 2 * wx); g = np.clip((P[:, 2] - z0) / (top - z0), 0, 1); d = (O2[1] + b["skull"][0] * kz - top); return np.stack([(P[:, 0] - xf) * (kx - 1) * wx, P[:, 1] * (ky - 1) * w, d * g ** 1.3], 1)
    return f


def eye_step(b, t):
    """目の開きの縁を行き先へ動かす 2D の写像"""
    n = 25; X, U = [], []
    for k in ("upper", "lower"):
        p, q = resample(b[k], n), resample(t[k], n)
        for i in range(n):
            if k == "lower" and i in (0, n - 1): continue
            X.append(p[i]); U.append(q[i] - p[i])
    c = b["iris"][:2] * 0 + (b["upper"][n // 2 if len(b["upper"]) == n else len(b["upper"]) // 2] + b["lower"][len(b["lower"]) // 2]) / 2; hw = np.ptp(b["upper"][:, 0]) / 2; hh = OPEN[3]; fx = BALL[0] + RAD[0] - 68; p = b["lash_tip"]; v = t["lash_tip"] - p; e = resample(b['upper'], n)[-1]; w = resample(t['upper'], n)[-1] - e; v = w + (v - w) * .85; v *= min(1, 9 / (np.hypot(*v) + 1e-9)); X.append(p); U.append(v)
    for r in (1.0, 1.35):
        for a in np.linspace(0, 2 * np.pi, 28, endpoint=False): X.append(c + np.array([(hw + 13 * r) * np.cos(a), (hh + 15 * r) * np.sin(a)])); U.append([0, 0])
    X, U = np.array(X), np.array(U); k = X[:, 0] > 1.; X, U = mirror(X[k], U[k]); f = Rbf(X, U, 0, 1e-5, "tps"); w = lambda P: 1 - ss(1.1, 1.5, np.hypot((np.abs(P[:, 1]) - c[0]) / (hw + 15), (P[:, 2] - c[1]) / (hh + 17)))
    return lambda P: np.c_[np.zeros(len(P)), f(P[:, 1:]) * (w(P) * ss(fx, fx + 20, P[:, 0]))[:, None]]


def errors(m, t):
    """目印ごとのずれ（mm）。m: 作った形、t: 絵"""
    from scipy.spatial import cKDTree
    d = lambda a, b: cKDTree(resample(b, 200)).query(resample(a, 41))[0]; r = {}; k = np.isfinite(t["contour"]); e = np.abs(m["contour"] - t["contour"])[k]; r["輪郭"] = e; r["目の上の縁"], r["目の下の縁"] = d(m["upper"], t["upper"]), d(m["lower"], t["lower"]); r["目頭・目尻"] = np.array([np.hypot(*(m["upper"][i] - t["upper"][i])) for i in (0, -1)]); r["瞳の中心"] = np.array([np.hypot(*(m["iris"][:2] - t["iris"][:2]))]); r["瞳の大きさ"] = np.abs(m["iris"][2:] - t["iris"][2:]); r["眉"] = d(m["brow"], t["brow"]); r["口"] = np.hypot(*(m["mouth"] - t["mouth"]).T); r["あご先"] = np.array([np.hypot(*(m["chin"] - t["chin"]))])
    if "skull" in t: z = O2[1] + np.cos(TH2) * m["skull"]; k = np.isfinite(t["skull"]) & (z > m["ear"][0, 1] + 6); r["頭の外形"] = np.abs(m["skull"] - t["skull"])[k]
    if "ear" in t: r["耳"] = np.hypot(*(m["ear"] - t["ear"]).T)
    return r
