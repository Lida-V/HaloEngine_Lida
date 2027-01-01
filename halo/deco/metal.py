# Copyright (c) 2026 Lida
"""金具：設定画の色分けのシートから、金具・石・鎖を読んで立体にする。冠・留め具・鎧の縁・建物の飾り板などに使う。

{"種類": "金具", "絵": "ornaments", "枠": [左, 上, 幅, 高さ]（絵の画素）, "基準": [横, 縦]（枠の中の画素）, "位置": [前後, 左右, 高さ]（基準の点を置く所 mm）, "倍率": 1画素が何 mm か,
 "巻き": {"半径": [前後, 左右]}（頭・腕のまわりへ巻く。書かなければ平ら。位置の前後は、いちばん手前の所）, "前後": [[画素の縦, mm], …]（高さごとに前へ出す量。真ん中ほど効く）, "使う": [左, 右]（この外の画素は使わない）, "除く": [[左, 上, 幅, 高さ], …],
 "厚み": 1.6, "丸み": 1.5（縁が立ち上がる幅）, "高さ": 1.2（ふくらみ）, "溝": 0.35（絵の中の線の深さ。1 で縁と同じ）,
 "帯": [[角度°, 画素の縦, 幅の画素], …]（正面の絵では見えない、後ろへ回る帯。左右に作る）, "帯の石": [[角度°, 帯の中央からの下がり, 長さ, 幅], …]（画素）, "鎖": [{"点": [[横, 縦], …], "玉": mm, "長さ": 縦長の倍率, "間隔": 玉の何倍おきか, "左右": true なら反対側にも}]}
左右・高さは正面の絵の位置のまま。前後だけを巻きの形から決めるので、正面で重ねると絵と合う"""
from pathlib import Path
import numpy as np
from ..core.geom import Material, make, unit, weld
from ..core.plane import cross2
from . import stone
from .plume import color
TAGS = {"金具": (160, 160, 176), "石": (0, 96, 255), "鎖": (255, 255, 0)}
_pic = {}


def _load(folder, name):
    from PIL import Image
    Image.MAX_IMAGE_PIXELS = None; k = (str(folder), name)
    if k not in _pic: _pic[k] = np.asarray(Image.open(Path(folder) / "design" / f"{name}.png").convert("RGB"))
    return _pic[k]


def read(folder, q):
    """絵 → dict(枠の絵, 金具の範囲, 石の範囲, 線)"""
    x, y, w, h = q["枠"]; a, p = (_load(folder, q["絵"] + s)[y:y + h, x:x + w].astype(int) for s in ("", "_parts")); d = np.stack([np.abs(p - np.array(c)).max(2) for c in TAGS.values()]); k = d.argmin(0); on = d.min(0) < 75; return dict(rgb=a, **{n: on & (k == i) for i, n in enumerate(TAGS)}, dark=a.max(2) < 150)


def _surface(q):
    """(横 m, 縦 m, 浮き m) → 位置と外向き"""
    P = np.asarray(q.get("位置", [0, 0, 0]), float) / 1000; r = q.get("巻き", {}).get("半径")
    fw = np.array(sorted(q.get("前後", [[0, 0]])), float); s, by = float(q["倍率"]) / 1000, q["基準"][1]; push = lambda u, v: np.interp(by - np.asarray(v) / s, fw[:, 0], fw[:, 1]) / 1000
    if r is None: return lambda u, v, l: (np.stack([P[0] + l, P[1] + u, P[2] + v], -1), np.broadcast_to([1., 0, 0], (*np.shape(u), 3)))
    a, b = np.asarray(r, float) / 1000
    def f(u, v, l):
        t = np.arcsin(np.clip(np.asarray(u) / b, -.9999, .9999)); n = np.stack([np.cos(t) / a, np.sin(t) / b, 0 * t], -1); n = n / np.linalg.norm(n, axis=-1, keepdims=True); return np.stack([P[0] - a + a * np.cos(t) + push(u, v) * np.clip(1 - (np.asarray(u) / (.76 * b)) ** 2, 0, 1), P[1] + b * np.sin(t), P[2] + np.asarray(v)], -1) + n * np.asarray(l)[..., None], n
    return f


def _rings(D, levels, step):
    """距離の絵 D の等高線を、step 画素おきの点に"""
    import cv2
    P = []
    for L in levels:
        for c in cv2.findContours((D > L).astype(np.uint8), cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)[0]:
            c = c[:, 0].astype(float)
            if len(c) < 5: continue
            z = np.r_[c, c[:1]]; s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(z, axis=0), axis=1))]; t = np.linspace(0, s[-1], max(4, int(s[-1] / step)), endpoint=False); P.append(np.stack([np.interp(t, s, z[:, i]) for i in (0, 1)], 1))
    return np.concatenate(P) if P else np.zeros((0, 2))


def plate(M, line, bev, up=2, step=3.):
    """範囲 M と中の線 line（画素の絵）→ (点 [画素の横, 縦], 三角, 縁からの立ち上がり 0〜1, 線の近さ 0〜1)。表の面だけ"""
    import cv2
    from scipy.ndimage import distance_transform_edt as edt, map_coordinates
    from scipy.spatial import Delaunay
    m = cv2.GaussianBlur(cv2.resize(M.astype(np.float32), None, fx=up, fy=up, interpolation=cv2.INTER_LINEAR), (0, 0), up * .8) > .5; m = np.pad(m, 2)[2:-2, 2:-2]; D = edt(np.pad(m, 1))[1:-1, 1:-1] / up; ln = cv2.resize((line & M).astype(np.uint8), None, fx=up, fy=up, interpolation=cv2.INTER_NEAREST) > 0; ln &= D > 5; n_, l_, s_, _ = cv2.connectedComponentsWithStats(ln.astype(np.uint8)); ln = np.isin(l_, [i for i in range(1, n_) if s_[i, 4] > 60 * up * up]); G = edt(~ln) / up if ln.any() else np.full(D.shape, 99.); E = np.where(D < 5, D, np.minimum(D, G + 1.2))
    P = np.concatenate([_rings(D, (0,), step * up), _rings(np.where(m, E, 0), (bev * .28, bev * .65, bev), step * up * 1.15), _rings(np.where(m & (D > 5), 6 - G, 0), (4.8,), step * up * 1.15)]); g = np.arange(0, m.shape[1], step * up * 3.2); X, Y = np.meshgrid(g, np.arange(0, m.shape[0], step * up * 3.2)); I = np.c_[X.ravel(), Y.ravel()]; I = I[E[I[:, 1].astype(int), I[:, 0].astype(int)] > bev * 1.5]; P = np.r_[P, I]; _, i = np.unique(np.round(P / (up * step * .42)), axis=0, return_index=True); P = P[np.sort(i)]
    T = Delaunay(P).simplices; c = P[T].mean(1); a = cross2(P[T[:, 1]] - P[T[:, 0]], P[T[:, 2]] - P[T[:, 0]]); mid = np.stack([(P[T[:, i]] + P[T[:, (i + 1) % 3]]) / 2 for i in range(3)], 1); ins = lambda z: m[np.clip(np.round(z[..., 1]).astype(int), 0, m.shape[0] - 1), np.clip(np.round(z[..., 0]).astype(int), 0, m.shape[1] - 1)]; ok = ins(c) & (ins(mid).sum(1) >= 2) & (np.abs(a) > .2); T = T[ok]; T[a[ok] > 0] = T[a[ok] > 0][:, ::-1]; u = np.unique(T); k = np.full(len(P), -1); k[u] = np.arange(len(u)); P, T = P[u], k[T]; s = lambda Z: map_coordinates(Z, [P[:, 1], P[:, 0]], order=1, mode="nearest"); return P / up, T, np.clip(s(D) / bev, 0, 1), np.clip(1 - s(G) / bev, 0, 1) * (s(D) > 4)


def _shell(V, B, T):
    """表 V と裏 B を縁でつないで閉じる"""
    n = len(V); E = np.r_[T[:, [0, 1]], T[:, [1, 2]], T[:, [2, 0]]]; s = {tuple(e) for e in E.tolist()}; e = np.array([x for x in E.tolist() if (x[1], x[0]) not in s]); return np.r_[V, B], np.r_[T, T[:, ::-1] + n, np.c_[e[:, 1], e[:, 0], e[:, 0] + n], np.c_[e[:, 1], e[:, 0] + n, e[:, 1] + n]]


def _outline(M, up=3):
    import cv2
    m = cv2.GaussianBlur(cv2.resize(M.astype(np.float32), None, fx=up, fy=up, interpolation=cv2.INTER_LINEAR), (0, 0), up * .8); c = max(cv2.findContours((m > .5).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0], key=len)[:, 0].astype(float) / up; return c


def _restore_baked(folder, q):
    """Restore pre-baked 3D ornament Parts from baked_steps.npz when design/ PNGs are absent."""
    import json
    bp = Path(folder) / "baked_steps.npz"
    if not bp.is_file():
        return None
    meta_key = f"deco_{q['名']}_meta"
    with np.load(bp, allow_pickle=False) as z:
        if meta_key not in z.files:
            return None
        meta = json.loads(str(z[meta_key].item()))
        out = []
        for idx, info in enumerate(meta):
            pfx = f"deco_{q['名']}_{idx}_"
            mats = [
                Material(m["name"], tuple(m["color"]), m["role"], vcol=m["vcol"], ink=m["ink"], gloss=m["gloss"])
                for m in info["mats"]
            ]
            p = make(info["name"], z[pfx + "V"].astype(np.float64), z[pfx + "T"].astype(np.int64), mats, orient=False, col=z[pfx + "col"].astype(np.float64))
            p.N = unit(z[pfx + "N"].astype(np.float64))
            p.weld = z[pfx + "weld"].astype(np.int64)
            p.tag = z[pfx + "tag"].astype(np.uint8)
            out.append(p)
        return out


def build(folder, q):
    """→ [Part]（名前.金具・名前.石・名前.鎖）"""
    if not (Path(folder) / "design" / f"{q['絵']}.png").is_file():
        baked = _restore_baked(folder, q)
        if baked is not None:
            return baked
    import cv2
    I = read(folder, q); s = float(q["倍率"]) / 1000; bx, by = q["基準"]; W = I["金具"].shape[1]; lo, hi = q.get("使う", [0, W]); f = _surface(q); uv = lambda p: ((p[:, 0] - bx) * s, (by - p[:, 1]) * s); th, hg, dp = float(q.get("厚み", 1.6)) / 1000, float(q.get("高さ", 1.2)) / 1000, float(q.get("溝", .35)); bev = float(q.get("丸み", 1.5)) / 1000 / s; pal = {**dict(金具="#c9ccda", 溝="#8f92ae", 石=list(stone.BLUE), 鎖="#d3d6e2"), **q.get("色", {})}; look = q.get("材質", {}); out = []; use = np.zeros_like(I["金具"]); use[:, max(0, lo):hi] = True; [use.__setitem__((slice(y, y + h), slice(x, x + w)), False) for x, y, w, h in q.get("除く", ())]; least = q.get("最小", 1500)
    V, T, N, C, o = [], [], [], [], 0; n, l, st, _ = cv2.connectedComponentsWithStats((I["金具"] & use).astype(np.uint8)); base, dark = color(pal["金具"]), color(pal["溝"])
    def add(v, t, nn, c): nonlocal o; V.append(v); T.append(np.asarray(t) + o); N.append(nn); C.append(np.broadcast_to(c, (len(v), 3)) if np.ndim(c) == 1 else c); o += len(v)
    from ..core.geom import normals
    for i in range(1, n):
        if st[i, 4] < least: continue
        x, y, w, h = st[i, :4]; x0, y0 = max(x - 6, 0), max(y - 6, 0); w_ = (slice(y0, y + h + 6), slice(x0, x + w + 6)); P, t, e, g = plate(l[w_] == i, I["dark"][w_], bev); P = P + [x0, y0]; z = hg * np.sqrt(np.clip(1 - (1 - e) ** 2, 0, 1)) * (1 - dp * g); a, nn = f(*uv(P), z); b, _ = f(*uv(P), np.full(len(P), -th)); v, tt = _shell(a, b, t); k = (np.maximum(g, .55 * (1 - e)) * .8)[:, None]; c = base * (1 - k) + dark * k; add(v, tt, normals(v, tt), np.r_[c, np.tile(dark, (len(b), 1))])
    if q.get("帯"):      # 後ろへ回る帯：角度ごとの断面（丸い長方形）をつなぐ
        a_, b_ = np.asarray(q["巻き"]["半径"], float) / 1000; P0 = np.asarray(q["位置"], float) / 1000; B = np.array(sorted(q["帯"]), float); ang = np.linspace(B[0, 0], B[-1, 0], 40); py, wd = (np.interp(ang, B[:, 0], B[:, i]) for i in (1, 2)); sec = np.array([[-.5, 0], [-.44, .8], [-.33, 1], [-.26, .95], [-.21, .35], [-.16, .95], [0, 1.1], [.16, .95], [.21, .35], [.26, .95], [.33, 1], [.44, .8], [.5, 0], [.42, -1], [-.42, -1]])      # 縁2本と、彫った筋2本
        for sg in (1, -1):
            r = np.radians(ang); nr = unit(np.stack([np.cos(r) / a_, np.sin(r) / b_, 0 * r], 1)); c0 = np.stack([P0[0] - a_ + a_ * np.cos(r), P0[1] + b_ * np.sin(r), P0[2] + (by - py) * s], 1); tg = unit(np.gradient(c0, axis=0)); w2 = unit(np.cross(tg, nr)); w2 *= np.sign(w2[:, 2:]); cap = np.sqrt(np.clip((ang[-1] - ang) / 6, .15, 1)); R = c0[:, None] + w2[:, None] * (sec[None, :, :1] * (wd * s * cap)[:, None, None]) + nr[:, None] * (np.where(sec[:, 1] > 0, sec[:, 1] * hg * .8, sec[:, 1] * th)[None, :, None]); v = (R * [1, sg, 1]).reshape(-1, 3); m, k = R.shape[:2]; i, j = np.meshgrid(np.arange(m - 1), np.arange(k), indexing="ij"); i, j = i.ravel(), j.ravel(); jj = (j + 1) % k; t = np.r_[np.c_[i * k + j, i * k + jj, i * k + k + jj], np.c_[i * k + j, i * k + k + jj, i * k + k + j], [[0, x + 1, x] for x in range(1, k - 1)], [[(m - 1) * k, (m - 1) * k + x, (m - 1) * k + x + 1] for x in range(1, k - 1)]]
            vol = (np.cross(v[t[:, 0]], v[t[:, 1]]) * v[t[:, 2]]).sum(); t = t if vol > 0 else t[:, ::-1]; kk = np.tile(np.where(np.abs(sec[:, 1] - .35) < .01, .95, np.where(np.abs(sec[:, 0]) > .4, .5, 0.)), m)[:, None]; add(v, t, normals(v, t), base * (1 - kk) + dark * kk)
    def done(name, kind, gloss, ink):
        nonlocal V, T, N, C, o
        if V: p = make(f"{q['名']}.{name}", np.concatenate(V), np.concatenate(T), [Material(f"{q['名']} {name}", (1, 1, 1), look.get(name, kind), vcol=True, ink=ink, gloss=gloss)], orient=False, col=np.concatenate(C)); p.N = unit(np.concatenate(N)); p.weld = weld(p.V, 1e-7); p.tag = np.tile(np.array(TAGS[name], np.uint8), (len(p.V), 1)); out.append(p)
        V, T, N, C, o = [], [], [], [], 0
    done("金具", "metal", .45, .55)
    n, l, st, _ = cv2.connectedComponentsWithStats((I["石"] & use).astype(np.uint8))
    for i in range(1, n):
        if st[i, 4] < q.get("最小の石", 200): continue
        x, y, w, h = st[i, :4]; x0, y0 = max(x - 5, 0), max(y - 5, 0); big = min(w, h) > 80; c = _outline(cv2.dilate((l[y0:y + h + 5, x0:x + w + 5] == i).astype(np.uint8), np.ones((3, 3), np.uint8))) + [x0, y0]; u, v = uv(c); O = np.c_[u, v]; O = O if cross2(O, np.roll(O, -1, 0)).sum() > 0 else O[::-1]; d = np.ptp(O, 0).max(); A = cv2.approxPolyDP((O * 1e6).astype(np.int32).reshape(-1, 1, 2), d * 1e6 * (.012 if big else .07), True)[:, 0] / 1e6; full = st[i, 4] * s * s / max(np.prod(np.ptp(O, 0)), 1e-12); Q = A if big or len(A) > 4 or .42 < full < .62 else A; F_, fc = stone.crack(O[::4], 24, 18, crown=.15) if big and len(A) > 4 else stone.cut(Q, 8 if full > .7 else max(3, len(A)), table=.55, crown=.2); Z = float(q.get("石の高さ", .5)) / 1000; a, t, nn, col = stone.facets(F_, fc, pal["石"], seed=i); X, m = f(a[:, 0], a[:, 1], a[:, 2] + Z); r_ = np.stack([-m[:, 1], m[:, 0], 0 * m[:, 0]], 1); add(X, t, unit(r_ * nn[:, :1] + np.array([0, 0, 1.]) * nn[:, 1:2] + m * nn[:, 2:]), col)
    for at, py, ln, wd in q.get("帯の石", ()):      # 後ろへ回る帯の上の石：角度・画素の縦・長さ・幅（画素）
        a_, b_ = np.asarray(q["巻き"]["半径"], float) / 1000; P0 = np.asarray(q["位置"], float) / 1000; r = np.radians(at); B = np.array(sorted(q["帯"]), float); c = lambda x: np.array([P0[0] - a_ + a_ * np.cos(x), P0[1] + b_ * np.sin(x), P0[2] + (by - np.interp(np.degrees(x), B[:, 0], B[:, 1]) - (py if py else 0)) * s]); g = unit(c(r + .02) - c(r - .02)); m = unit(np.array([np.cos(r) / a_, np.sin(r) / b_, 0])); w2 = np.cross(m, g); O = np.array([[ln / 2, 0], [0, wd / 2], [-ln / 2, 0], [0, -wd / 2]]) * s; F_, fc = stone.cut(O, 4, crown=.2); v, t, nn, col = stone.facets(F_, fc, pal["石"], seed=int(at))
        for sg in (1, -1): M = np.array([1, sg, 1.]); X = c(r) + v[:, :1] * g + v[:, 1:2] * w2 + (v[:, 2:] + hg * .75) * m; N_ = nn[:, :1] * g + nn[:, 1:2] * w2 + nn[:, 2:] * m; t2 = t if (np.linalg.det(np.stack([g, w2, m])) > 0) == (sg > 0) else t[:, ::-1]; add(X * M, t2, N_ * M, col)
    done("石", "metal", .9, .4)
    cc = color(pal["鎖"])
    for k in [z for k in q.get("鎖", ()) for z in ([k, {**k, "点": [[2 * bx - x, y] for x, y in k["点"]]}] if k.get("左右") else [k])]:
        from scipy.interpolate import CubicSpline
        c = np.array(k["点"], float); g = np.r_[0, np.cumsum(np.linalg.norm(np.diff(c, axis=0), axis=1))]; cs = CubicSpline(g / g[-1], c) if len(c) > 2 else None; t = np.linspace(0, 1, 200); L = cs(t) if cs else c[0] + (c[1] - c[0]) * t[:, None]; X, _ = f(*uv(L), np.full(200, float(k.get("浮き", 1.)) / 1000)); g = np.r_[0, np.cumsum(np.linalg.norm(np.diff(X, axis=0), axis=1))]; r, lg = float(k["玉"]) / 2000, float(k.get("長さ", 1.)); m = max(2, int(round(g[-1] / (2 * r * lg * k.get("間隔", 1.05))))); e = np.linspace(0, g[-1], m); Y, Y2 = (np.stack([np.interp(e + h, g, X[:, j]) for j in range(3)], 1) for h in (-1e-4, 1e-4)); sz = np.interp(np.linspace(0, 1, m), np.linspace(0, 1, len(k.get("大きさ", [1, 1]))), k.get("大きさ", [1, 1]))
        for p, d, z in zip((Y + Y2) / 2, Y2 - Y, sz): v, t_, nn = stone.bead(p, d, r * z, lg); add(v, t_, nn, cc)
    done("鎖", "metal", .5, .35); return out
