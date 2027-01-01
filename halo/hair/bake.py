# Copyright (c) 2026 Lida
"""設定画の髪の色を、束ごとの画像へ写す。

頭のシート（hair_marks.json の main）は、向きごとのカメラが今の頭に合っている。束の面の点を絵へ写し、同じ区画の髪が写っている画素だけを読む。
飾り・肌・白飛びに隠れた所は読まず、細い隙間はまわりから埋め、広い所は paint.py の塗りに任せる。
  {"op": "bake", "skip": ["編み込み", "後ろ髪", "後ろ髪 内"], "low": -150}        low より下（頭の中心からの高さ mm）は、絵を使わない。
  "clean": [[18, 300], [-44, -26]] と書くと、その高さ（mm）だけで、鎖や眉の写り残りを除く（書かなければ全部の高さ）
"only": ["覆い"] と書くと、その束だけを写す。頭の丸みに沿う広い面はよく合うが、前髪のように向きごとに重なりが変わる束は、まだらになる（そこは paint.py の塗りの方がきれい）。
できた画像は作品の hair_art.npz。paint の "art" にその場所を書く。束の形を大きく変えたら、掛け直す"""
import numpy as np
import cv2
from ..core.geom import ROOT, unit
from .art import HAIR
PART = {"A": ("前髪",), "B": ("横髪",), "C1": ("後ろ髪", "前髪", "横髪"), "C2": ("後ろ髪",), "D": ("後ろ髪",)}      # 区画ごとに、読んでよい絵の色分け


from .paint import wrap


def surface(p, W, H, n=72):
    """束の上の面の、画素ごとの位置と外向き (H,W,3)"""
    w = int(np.clip(W / 8, 9, 160)); t, u = np.meshgrid(np.linspace(0, 1, n), np.linspace(0 if p.closed else .01, 1 if p.closed else .99, w), indexing="ij"); v = u.ravel() / wrap(p); P, U = p.strip(t.ravel(), np.minimum(v, 1)); m = v > 1
    if m.any(): k = ((v[m] - 1) / (1 / wrap(p) - 1))[:, None]; a, b = p.strip(t.ravel()[m], 0 * v[m]); P[m] = P[m] * (1 - k) + a * k; U[m] = unit(U[m] * (1 - k) + b * k)      # つなぎ目の1列は、左の端へ続く
    P, U = P.reshape(n, w, 3), U.reshape(n, w, 3); N = np.cross(np.gradient(P, axis=0), np.gradient(P, axis=1)); N = unit(N + 1e-12); N *= np.sign((N * U).sum(-1, keepdims=True) + 1e-9); N = unit(N + .4 * U); up = lambda a: cv2.resize(a.astype(np.float32), (W, H), interpolation=cv2.INTER_CUBIC); return up(P), unit(up(N))


def lookup(art, sheet, px=1024, edge=4):
    """コマごとの (絵, 区画ごとの読んでよい濃さ, カメラ)"""
    out = []; k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * edge + 1,) * 2)
    for i, c in enumerate(art.cams(sheet)):
        if abs(c["pitch"]) > 1: continue
        a = art.tile(sheet, i, None, px); white = cv2.dilate((a.min(2) > 250).astype(np.uint8), np.ones((5, 5), np.uint8)); dark = cv2.dilate((a.max(2) < 95).astype(np.uint8), np.ones((3, 3), np.uint8)); lab = cv2.cvtColor(a, cv2.COLOR_RGB2LAB).astype(int); tint = cv2.dilate(((np.abs(lab[..., 1] - 129) > 9) | (lab[..., 2] < 117) | (lab[..., 2] > 139)).astype(np.uint8), k)      # 白飛び、線画の黒、肌・石・花の色みは読まない
        ok = {n: cv2.GaussianBlur(cv2.erode(art.mask(sheet, i, (n,), px).astype(np.uint8), k) * (1. - white) * (1. - dark) * (1. - tint), (0, 0), 1.5).astype(np.float32) for n in HAIR}; out.append((i, a.astype(np.float32), ok, c))
    return out


def one(p, W, H, look, art, sheet, C, low, at=None):
    """1つの束の画像 (H,W,3) と、絵から読めた濃さ (H,W)。いちばん広く写っている向きの絵を使い、ほかの向きは、その絵から裏になる所だけに使う（線の位置が向きごとに少し違い、重ねると汚れる）"""
    P, N = surface(p, W, H); keep = np.clip(((P[..., 2] - C[2]) * 1000 - low) / 40, 0, 1); L = []
    for i, a, ok, c in look:
        q = np.clip((N @ c["n"] - .12) / .3, 0, 1)
        if q.max() <= 0: continue
        f = (art.flat(sheet, i, P) * 1024 - .5).astype(np.float32); m = np.max([ok[n] for n in PART[p.zone]], 0); w = cv2.remap(m, f[..., 0], f[..., 1], cv2.INTER_LINEAR) * q * keep; L.append((float((w * np.clip(N @ c["n"], 0, 1) ** 2).sum()), cv2.remap(a, f[..., 0], f[..., 1], cv2.INTER_CUBIC), w, q))
    out, al, free = np.zeros((H, W, 3), np.float32), np.zeros((H, W), np.float32), np.ones((H, W), np.float32)
    for v, a, w, q in sorted(L, key=lambda x: -x[0]):
        if v < 30: break
        k = cv2.GaussianBlur(q * free, (0, 0), 6); a = clean(a, w > .4, (P[..., 2] - C[2]) * 1000, at); m = (w > .4) & (a[..., 3] > 0); s = cv2.GaussianBlur(m.astype(np.float32), (0, 0), 1.5) * m * k * (1 - al); out += a[..., :3] * s[..., None]; al += s; free = free * (1 - q)
    im = np.where(al[..., None] > .02, out / np.maximum(al, 1e-3)[..., None], 0); g = im.mean(2, keepdims=True); return im + np.maximum(186 - g, 0) * .55, al      # 線画のまわりの濃い影は、束の境の線と重なるので、少し持ち上げる


def clean(a, ok, z=None, at=None):
    """毛の流れ（縦）と直角に走る細い筋（鎖・眉の線・飾りの縁の写り残り）を除く。at：除く高さの範囲 mm の一覧。書かない所の斜めの毛は、絵のまま残る → (画像, 使ってよい所)"""
    from .paint import PY
    L = np.clip(a.mean(2), 0, 255).astype(np.uint8); L = np.where(ok, L, np.median(L[ok]) if ok.any() else 0).astype(np.uint8); col = lambda mm: np.ones((max(int(mm * PY) | 1, 3), 1), np.uint8); bad = (cv2.morphologyEx(L, cv2.MORPH_BLACKHAT, col(9)) > 13) | (cv2.morphologyEx(L, cv2.MORPH_TOPHAT, col(4.5)) > 13); n, l, st, _ = cv2.connectedComponentsWithStats(bad.astype(np.uint8)); wide = st[:, 2] > 1.2 * st[:, 3] * 1.; bad = wide[l] & (l > 0); bad = bad if at is None else bad & np.any([(z > lo) & (z < hi) for lo, hi in at], 0); bad = cv2.dilate(bad.astype(np.uint8), np.ones((5, 3), np.uint8)) > 0; return np.dstack([a, (ok & ~bad).astype(np.float32)])


def fill(im, al, gap=26., fade=12.):
    """読めなかった所を、同じ毛の流れの上と下の色でつなぐ。gap mm より長い所は、端から fade mm で塗りへ移る → (画像, 濃さ)"""
    from .paint import PY
    H, W = al.shape; good = al > .5; out, k = im.astype(np.float32).copy(), good.astype(np.float32); r = np.arange(H)
    if good.mean() < .02: return im, al * 0
    for x in range(W):
        g = np.flatnonzero(good[:, x])
        if len(g) < 3: continue
        up = np.maximum.accumulate(np.where(good[:, x], r, -1)); dn = np.minimum.accumulate(np.where(good[:, x], r, H)[::-1])[::-1]; m = ~good[:, x]; a, b = up[m], dn[m]; lo, hi = np.where(a < 0, b, a), np.where(b >= H, a, b); lo, hi = np.clip(lo, 0, H - 1), np.clip(hi, 0, H - 1); f = np.where(hi > lo, (r[m] - lo) / np.maximum(hi - lo, 1), 0); f = f * f * (3 - 2 * f); out[m, x] = im[lo, x] * (1 - f[:, None]) + im[hi, x] * f[:, None]; d = np.minimum(np.where(a < 0, H, r[m] - a), np.where(b >= H, H, b - r[m])) / PY; k[m, x] = np.where((a >= 0) & (b < H) & ((hi - lo) / PY < gap), 1, np.clip(1.3 - d / fade, 0, 1))
    s = cv2.GaussianBlur(out, (0, 0), sigmaX=1.6, sigmaY=5); h = cv2.GaussianBlur((~good).astype(np.float32), (0, 0), 1.5)[..., None]; out = out * (1 - h) + s * h; out = cv2.GaussianBlur(out, (0, 0), sigmaX=.35, sigmaY=.5 * PY); return out, cv2.GaussianBlur(k, (0, 0), 2.)


def bake(hair, art, sheet, skip=("編み込み", "後ろ髪", "後ろ髪 内"), low=-150., at=None, only=None):
    """→ {束の名前: 画像と濃さ (H,W,4) uint8}"""
    from .paint import size
    look = lookup(art, sheet); out = {}
    for p in hair.pieces:
        if p.id.endswith(" 鏡") or p.share or p.kind == "braid" or p.of in skip or only and p.of not in only: continue
        W, H = size(p); im, al = fill(*one(p, W, H, look, art, sheet, hair.C, low, at))
        if al.max() > .1: out[p.id] = np.dstack([np.clip(im, 0, 255), al * 255]).astype(np.uint8)
    return out


def save(folder, tiles):
    from pathlib import Path
    f = Path(folder).resolve() / "hair_art.npz"; t = f.with_name("hair_art.tmp.npz"); np.savez_compressed(t, names=np.array(list(tiles)), **{f"a{i}": v for i, v in enumerate(tiles.values())}); t.replace(f)
    try: return f.relative_to(ROOT).as_posix()
    except ValueError: return str(f)


_kept = {}
def load(path):
    """paint の "art" に書いた場所から。無ければ None（塗りだけになる）"""
    f = ROOT / path
    if not f.is_file(): return {}
    k = str(f), f.stat().st_mtime_ns
    if _kept.get("k") != k: z = np.load(f); _kept.update(k=k, v={str(n): z[f"a{i}"] for i, n in enumerate(z["names"])})
    return _kept["v"]
