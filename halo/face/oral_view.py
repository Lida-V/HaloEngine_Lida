# Copyright (c) 2026 Lida
"""口元を、光線で直接描く軽い図。人物を組み立てないので、歯と舌の形を直しながら何度も見られる。
  shot(b, mix, yaw, pitch) → (n,n,3) uint8。b: Base か、parts と landmarks を持つ物。無地の色と点の色だけ（光と影は無し）。部品の境目に線を引く
  grid(b, mixes, views) → 横に口の形、縦に向きを並べた図"""
import numpy as np
from ..core.geom import Tree
from . import sink
VIEWS = (("正面", 0, 0), ("45度", 45, 0), ("75度", 75, 0), ("下から", 0, -25), ("上から", 0, 25))
_SM = {"mouthSmileLeft": 1., "mouthSmileRight": 1.}
MOUTHS = {"閉じ": {}, "開き始め": {"jawOpen": .2}, "あ 半分": {"jawOpen": .5}, "あ": {"jawOpen": 1.}, "い": {"mouthStretchLeft": .55, "mouthStretchRight": .55, "jawOpen": .16, "mouthLowerDownLeft": .3, "mouthLowerDownRight": .3}, "お": {"jawOpen": .55, "mouthPucker": .6}, "笑顔": _SM | {"jawOpen": .45}, "大きい笑顔": _SM | {"jawOpen": .9}}



def drawn(b):
    """絵の口（oral.py の drawn）を持つ素体か"""
    return bool((b.info.get("oral") or {}).get("drawn"))


def mouths(b):
    """検査と一覧に使う口の形 {名前: 表情の項目}。絵の口では、上唇も一緒に動く実際の組み合わせ（film.face）を使う"""
    if not drawn(b): return MOUTHS
    from ..film import marks
    from ..film.face import solve
    m = marks(b); f = lambda **k: {n: float(v) for n, v in solve(k, marks=m).items() if abs(float(v)) > 1e-6}
    return {"閉じ": {}, "開き始め": f(a=.2), "あ 半分": f(a=.5), "あ": f(a=1.), "い": f(i=1.), "お": f(o=1.), "笑顔": f(smile=.6, a=.7), "大きい笑顔": f(joy=1.), "食いしばる": f(angry=1.)}


def srgb(c): c = np.clip(c, 0, 1); return np.where(c <= .0031308, c * 12.92, 1.055 * c ** (1 / 2.4) - .055)


def scene(b, mix):
    L = []; hid = getattr(b, "helpers", ()) or ()
    for n, p in b.parts.items():
        if n in hid or p.V[:, 2].max() < b.landmarks["chin"][2] - .02: continue
        t, k = sink._visible_tris(p); mat = p.mat if p.mat is not None else np.zeros(len(p.T), int); mat = mat[[sink._is_visible(m) for m in np.take(np.array(p.mats, object), mat)]] if len(t) != len(p.T) else mat; col = np.array([np.asarray(m.color, float)[:3] if m.kind in ("oral", "teeth", "tongue") else (.93, .74, .66) for m in p.mats])
        L.append((sink._deform(p, mix), t, k, col[mat], np.asarray(p.col, float)[:, :3] if p.col is not None else np.ones((len(p.V), 3))))
    near = np.asarray(b.landmarks["mouth"], float); keep = [(np.abs(x[0][x[1]].mean(1) - near) < (.055, .045, .045)).all(1) for x in L]; L = [(x[0], x[1][q], x[2][q], x[3][q], x[4]) for x, q in zip(L, keep) if q.any()]      # 口のまわりだけ
    o = np.cumsum([0] + [len(x[0]) for x in L]); R = [np.concatenate(a) for a in ([x[0] for x in L], [x[1] + i for x, i in zip(L, o)], [x[2] for x in L], [x[3] for x in L], [x[4] for x in L], [np.full(len(x[1]), i) for i, x in enumerate(L)])]; return [*R, Tree(R[0], R[1])]


def shot(b, mix, yaw=0, pitch=0, size=.052, n=240, S=None, fine=2):
    V, T, K, C, P, J, tree = S or scene(b, mix); near = np.asarray(b.landmarks["mouth"], float); d, s, w = sink._view_basis(yaw, pitch); m = n * fine; g = (np.arange(m) + .5) / m - .5; u, v = np.meshgrid(g * size, -g * size); O = (near + [-.006, 0, -.008] + d * .3 + u[..., None] * s + v[..., None] * w).reshape(-1, 3); D = np.broadcast_to(-d, O.shape); x, f = tree.ray(O, D); hit = np.isfinite(x); I = np.full((len(O), 3), .80); q = f[hit]; X = O[hit] + D[hit] * x[hit, None]; a, e, c = (V[T[q, i]] for i in range(3)); N = np.cross(e - a, c - a); A = np.maximum((N * N).sum(1), 1e-24); r = (np.cross(c - e, X - e) * N).sum(1) / A; t = (np.cross(a - c, X - c) * N).sum(1) / A; r, t = r.clip(0, 1), t.clip(0, 1); I[hit] = C[q] * (P[T[q, 0]] * r[:, None] + P[T[q, 1]] * t[:, None] + P[T[q, 2]] * (1 - r - t).clip(0, 1)[:, None])
    j = np.full(len(O), -1); kinds = {k: i for i, k in enumerate(np.unique(K))}; j[hit] = [kinds[k] for k in K[q]]; j = j.reshape(m, m); inn = np.isin(j, [kinds[k] for k in ("oral", "teeth", "tongue") if k in kinds]); edge = np.zeros_like(inn)
    for ax in (0, 1): e = (np.roll(j, 1, ax) != j) & (inn | np.roll(inn, 1, ax)); edge |= e | (np.roll(e, -1, ax) if fine > 1 else e)
    I = srgb(I).reshape(m, m, 3); I[edge] = (.36, .13, .16); return (I.reshape(n, fine, n, fine, 3).mean((1, 3)) * 255).round().astype(np.uint8)


def measure(b, mix, yaw=0, pitch=0, size=.052, n=520, S=None):
    """開いた口の見え方の寸法。open_mm 口の中央の開き、width_mm 開きの幅、upper・lower・tongue: 中央で見える高さ÷開き、span: 上の歯の幅÷開きの幅、
    gap_mm: 上の歯の見えている範囲の中で、歯がとぎれる幅の最大、pieces: 上の歯の、離れて見える塊の数（0.5mm² 未満は除く）、gum_mm2: 見えている歯ぐきの面積"""
    from scipy.ndimage import label
    V, T, K, C, P, J, tree = S or scene(b, mix); names = [k for k, p in b.parts.items()]; near = np.asarray(b.landmarks["mouth"], float); d, s, w = sink._view_basis(yaw, pitch); g = ((np.arange(n) + .5) / n - .5) * size; u, v = np.meshgrid(g, -g); O = (near + [-.006, 0, -.008] + d * .3 + u[..., None] * s + v[..., None] * w).reshape(-1, 3); x, f = tree.ray(O, np.broadcast_to(-d, O.shape)); hit = np.isfinite(x); k = np.full(len(O), "", dtype=object); k[hit] = K[f[hit]]; z = np.full(len(O), np.nan); q = f[hit]; te = K == "teeth"; mean = {j: V[T[te & (J == j)]].mean((0, 1))[2] for j in np.unique(J[te])}; top = max(mean, key=mean.get); up = np.zeros(len(O), bool); up[hit] = J[q] == top; gum = np.zeros(len(O), bool); c = P[T[q]].mean(1); gum[hit] = te[q] & (c[:, 1] < .7 * c[:, 0]); k, up, gum = (a.reshape(n, n) for a in (k, up, gum))
    inn = np.isin(k, ("oral", "teeth", "tongue")); mm = size / n * 1000; r = dict(open_mm=0., width_mm=0., upper=0., lower=0., tongue=0., span=0., gap_mm=0., pieces=0, gum_mm2=round(float(gum.sum() * mm * mm), 2))
    if not inn.any(): return r
    col = np.flatnonzero(inn.any(0)); m = int(round((col[0] + col[-1]) / 2)) if yaw else n // 2; band = slice(max(m - 3, 0), m + 4); H = inn[:, band].sum(0).mean(); cnt = lambda a: float(a[:, band].sum(0).mean() / max(H, 1)); r |= dict(open_mm=round(float(H * mm), 2), width_mm=round(float((np.ptp(col) + 1) * mm), 2), upper=round(cnt(up), 3), lower=round(cnt((k == "teeth") & ~up), 3), tongue=round(cnt(k == "tongue"), 3)); a = np.flatnonzero(up.any(0))
    if len(a): L, c = label(up, np.ones((3, 3))); sz = np.bincount(L.ravel())[1:] * mm * mm; r |= dict(span=round(float((np.ptp(a) + 1) / (np.ptp(col) + 1)), 3), gap_mm=round(float((np.diff(a).max() - 1 if len(a) > 1 else 0) * mm), 2), pieces=int((sz > .5).sum()))
    return r


def grid(b, mixes=None, views=VIEWS, n=240, label=True):
    from PIL import Image, ImageDraw
    from ..core import fonts
    M = mixes or MOUTHS; L, H = (90, 34) if label else (0, 0); O = Image.new("RGB", (L + len(M) * n, H + len(views) * n), (245, 246, 250)); d = ImageDraw.Draw(O); f = fonts.font(19, False)
    for i, (k, m) in enumerate(M.items()):
        S = scene(b, m)
        if label: d.text((L + (i + .5) * n, H / 2), k, (30, 32, 42), f, anchor="mm")
        for j, (t, y, p) in enumerate(views): O.paste(Image.fromarray(shot(b, m, y, p, n=n, S=S)), (L + i * n, H + j * n)); label and not i and d.text((L / 2, H + (j + .5) * n), t, (30, 32, 42), f, anchor="mm")
    return O


if __name__ == "__main__":
    import sys
    from ..core.base import Base
    grid(Base(sys.argv[1])).save(sys.argv[2])
