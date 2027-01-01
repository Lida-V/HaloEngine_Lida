# Copyright (c) 2026 Lida
"""正面で鼻の位置を伝える、細い印。法線では作らず、顔の面に貼った別の部品にする。
場所と大きさは、その顔の鼻の形を測って決める（measure）。目印は、測り始める所にだけ使う。
点は面の三角形に留めるので、表情では肌と同じだけ動き、骨の重みも肌から受け継ぐ。明暗は肌と同じ法線で受けるので、影の中では一緒に暗くなる。
  plane: 鼻先の下を向いた面だけを、少し濃い肌色にする（標準）
  line : 鼻先の下の面に沿う、両端の細い短い線
  sides: 鼻先の左右の下に、短い線を1本ずつ
  stem : 鼻先のすぐ下に、縦の短い線を1本
色は、印の下の肌の色から、影の色みの向きへ、見た目の明るさを決まった分だけ下げて作る。
形のキー HIDE を 1 にすると線の太さが0になる。値は hide(顔とカメラの左右の差, 部品) で出す。"""
import numpy as np
from ..core.geom import *
from .edit import inside
KINDS = ("line", "plane", "sides", "stem", "none"); HIDE = "鼻の印を消す"
SEAM = 1.3e-6    # 光線を左右の中心からずらす量 m。中心の線がちょうど面の辺だと、光線が辺をすり抜けることがある
LOW = .035        # 鼻先の出っ張り（鼻の付け根から）がこれより小さい顔には付けない。目からあご先までを1とした値
TINT = (.77, .71, .83)      # 影の肌 ÷ 日なたの肌（標準の空と光で描いて測った比）
LINE = (.43, .23, .27)      # 線の色みの向き
DARK = dict(plane=6.5, line=36., sides=36., stem=42.)     # 下げる明るさ（CIE L*）


DRAWN = "鼻の印は、素体の肌の画像に描いてあります"   # face/style.py が絵から写した物


def measure(base):
    """鼻の形を測る。→ (値の辞書, 理由)。測れない顔では (None, 理由)。長さは m、点は骨格の座標
    tip 鼻先、root 鼻の付け根（鼻の下の面が上唇へ折れる所）、lip 上唇の下の端、half 鼻先の片側の幅、fade 印が消え始める・消えきる角度"""
    f, L = base.face, base.landmarks; miss = [n for n in ("eye", "nose", "mouth", "chin") if n not in L]
    if f is None or miss: return None, "顔の目印がありません：" + "、".join(miss)
    u = float(L["eye"][2] - L["chin"][2])
    if u <= 0: return None, "目とあご先の目印の高さが逆です"
    f_T = f.T[~inside(f)]; tree = Tree(f.V, f_T); x0 = float(L["nose"][0]) + .6 * u
    def front(y, z):   # 前から見た面の位置 x。当たらない・奥へ抜ける所は nan
        y, z = np.broadcast_arrays(np.asarray(y, float), np.asarray(z, float)); q, _ = tree.ray(np.stack([np.full(y.shape, x0), y + SEAM, z], -1).reshape(-1, 3), [-1., 0, 0], 1.1 * u); q = (x0 - q).reshape(y.shape); return np.where(np.isfinite(q), q, np.nan)
    zs = np.arange(L["nose"][2] + .12 * u, L["mouth"][2] - .02 * u, -.005 * u); x = front(0., zs)
    if np.isnan(x[:24]).all(): return None, "鼻の目印の前に顔の面がありません"
    a = int(np.nanargmax(np.where(zs > (L["nose"][2] + L["mouth"][2]) / 2, x, np.nan))); hole = np.flatnonzero(np.isnan(x[a:]) | (np.r_[0, np.abs(np.diff(x[a:]))] > .08 * u) & (zs[a:] < zs[a] - .6 * (zs[a] - L["mouth"][2]))); z = a + (hole[0] - 1 if len(hole) else len(x) - a - 1)     # 口の開きの手前まで
    if z - a < 8: return None, "鼻先と口が近すぎます"
    P = np.c_[x[a:z + 1], zs[a:z + 1]]; c = unit(P[-1] - P[0]); behind = c[1] * (P[:, 0] - P[0, 0]) - c[0] * (P[:, 1] - P[0, 1]); r = int(behind.argmax()); D = P[0, 0] - P[r, 0]     # 鼻先と唇を結ぶ線から、いちばん奥へ離れた所が付け根
    if r < 3 or behind[r] < .012 * u: return None, "鼻先から上唇までがなだらかで、鼻の付け根がありません"
    if D < LOW * u: return None, f"鼻の出っ張りが低すぎます（{D * 1000:.1f}mm。{LOW * u * 1000:.1f}mm 以上が必要）"
    ys = np.arange(0, .5, .005) * u; tz = np.linspace(P[0, 1] + .1 * u, P[r, 1], 15)[:, None]; S = np.fmax(front(ys, tz), front(-ys, tz)); s = np.fmax(front(ys, P[0, 1]), front(-ys, P[0, 1])); low = np.flatnonzero(~(s > P[0, 0] - D / 2))
    if not len(low) or low[0] > 50: return None, "鼻先の幅が決まりません（左右へ平らに続いています）"
    half = 1.7 * float(ys[low[0]]); w = ys[2:] < 2.2 * half     # 輪郭線：横の断面の傾きが急な所ほど、小さい角度で頬の手前に縁が出る
    g = -(S[:, 2:] - S[:, :-2]) / (.01 * u); g = np.where(w[None, :g.shape[1]], g, np.nan); on = np.degrees(np.arctan2(1., np.nanmax(np.where(np.isfinite(g), g, 1e-3), 1))); fade = (max(5., float(on.min()) - 6), float(np.median(on)))
    return dict(u=u, tip=np.array([P[0, 0], 0, P[0, 1]]), root=np.array([P[r, 0], 0, P[r, 1]]), lip=np.array([P[-1, 0], 0, P[-1, 1]]), half=half, depth=D, fade=(fade[0], max(fade[1], fade[0] + 6)), tree=tree, T=f_T), ""


def _shapes(kind, h, l):
    """鼻の下の面の上の形 [(点 (n,m,2))]。h: 鼻先の片側の幅、l: 鼻先から付け根までの長さ（どちらも、目からあご先までを1とした値）。右が本人の左、原点が鼻先、上が正"""
    t = np.linspace(-1, 1, 25)[:, None]; k = np.linspace(-1, 1, 4)[None]; thin = min(1., l / .15)
    if kind == "line":   # 中央が下がる弧。中央が太く、端で0
        w = .0085 * thin * (1 - t ** 2) ** .8; return [np.stack(np.broadcast_arrays(h * t, l * (-.51 + .085 * t ** 2) + w * k), -1)]
    if kind == "stem":   # 鼻先の下の、縦に短い線。上がとがり、下が少し太い
        v = np.linspace(0, 1, 13)[:, None]; w = .0062 * thin * np.sin(np.pi * v ** .8) ** .8; return [np.stack(np.broadcast_arrays(w * k, -l * (.12 + .62 * v)), -1)]
    if kind == "plane":  # 上が広く、下へすぼむ。付け根の手前で終わる
        v = np.linspace(0, 1, 13)[:, None]; a = h * np.sqrt(np.clip(v / .25, 0, 1)) * (1 - v ** 1.8) ** .7; return [np.stack(np.broadcast_arrays(a * np.linspace(-1, 1, 17)[None], -l * (.20 + .62 * v)), -1)]
    w = .0095 * thin * (1 - t ** 2) ** .8; a = np.stack(np.broadcast_arrays(h * (.93 + .36 * t) + w * k * .55, l * (-.48 + .135 * t) - w * k), -1); return [a, a * [-1, 1]]


def _lab(c):
    q = np.clip(np.asarray(c, float), 0, None) @ np.array([.2126, .7152, .0722]); return np.where(q > .008856, 116 * np.cbrt(q) - 16, 903.3 * q)


def colour(skin, shade, down):
    """肌の色（線形）を、影の色みの向きへ、明るさ L* が down だけ下がるまで濃くする。とても暗い肌で下げきれないときは、逆に明るくする"""
    skin, shade = np.asarray(skin, float), np.clip(np.asarray(shade, float), .05, .98); L = float(_lab(skin)); k = np.linspace(0, 12, 1201)[:, None]; c = skin * shade ** k; q = _lab(c)
    if L - down > 6: return c[int(np.abs(q - (L - down)).argmin())]
    k = np.linspace(0, 1, 501)[:, None]; c = skin * (1 - k) + k * np.array([1., .8, .7]); return c[int(np.abs(_lab(c) - (L + down)).argmin())]


def make(base, kind="plane", size=1., strength=1., lift=.00025):
    """→ (鼻の印の部品, "")。付けられない顔では (None, 理由)。kind が none のときも None。size: 大きさの倍率。strength: 濃さの倍率。lift: 面から浮かせる量 m"""
    if kind not in KINDS: raise ValueError(f"nose: kind は {', '.join(KINDS)}")
    if kind == "none": return None, "指定が none です"
    if (getattr(base, "info", {}).get("face_look") or {}).get("nose_drawn"): return None, DRAWN
    m, why = measure(base)
    if m is None: return None, why
    fade = m["fade"]; f, u, tip, tree, T = base.face, m["u"], m["tip"], m["tree"], m["T"]; c = m["root"] - tip; l = float(np.linalg.norm(c)); up = -c / l; d = np.array([up[2], 0, -up[0]]); d = d if d[0] > 0 else -d; a = max(0., float(np.arctan2(-d[2], d[0])) - np.radians(50)); d = np.array([np.cos(a), 0, -np.sin(a)]); Z = _shapes(kind, m["half"] / u * size, l / u); V, F, n = [], [], 0     # up: 付け根から鼻先へ。d: 貼る向き。正面から貼るので、正面で見た形が崩れない。鼻の下の面が水平に近い（50度より寝ている）ときだけ、下へ傾ける
    for s in Z: r, q = s.shape[:2]; p = s.reshape(-1, 2) * u; V.append(tip + p[:, :1] * [0, 1, 0] + p[:, 1:] * up); F.append(grid_faces(r, q, False) + n); n += r * q
    O = np.concatenate(V) + [0, SEAM, 0]; h, k = tree.ray(O + d * u * .5, -d, u); bad = (k < 0) | (np.abs(h - .5 * u) > .3 * u)
    if bad.any(): return None, f"鼻の下の面に、印の {int(bad.sum())}/{len(O)} 点が当たりません"
    X = O + d * u * .5 - d * h[:, None]
    if X[:, 2].min() < m["root"][2] - .25 * max(m["root"][2] - m["lip"][2], 0): return None, "印が上唇にかかります"
    t = T[k]; A, B, C = (f.V[t[:, i]] for i in range(3)); N = np.cross(B - A, C - A); q = (N * N).sum(1); w = np.stack([(np.cross(C - B, X - B) * N).sum(1), (np.cross(A - C, X - C) * N).sum(1)], 1) / q[:, None]; w = np.c_[w, 1 - w.sum(1)]
    on = lambda x: (x[t] * (w[..., None] if x.ndim == 2 else w)).sum(1); G = normals(f.V, f.T, f.weld); tr = tris(np.concatenate(F))[0]; P = X + unit(on(G)) * lift; out = (np.cross(P[tr[:, 1]] - P[tr[:, 0]], P[tr[:, 2]] - P[tr[:, 0]]) @ d) < 0; tr[out] = tr[out][:, ::-1]
    M = f.mat[np.flatnonzero(~inside(f))][k]; uv = None if f.uv is None else on(f.uv); tone = []      # 印の下の肌の色（材質の色 × 画像 × 点の色）
    for i in np.unique(M):
        a = f.mats[i]; o = M == i; c = np.tile(np.asarray(a.color[:3], float), (o.sum(), 1))
        if a.texture is not None and uv is not None: y, x = a.texture.shape[:2]; z = uv[o] % 1; tx = a.texture[(z[:, 1] * (y - 1)).astype(int), (z[:, 0] * (x - 1)).astype(int), :3] / 255; c = c * np.where(tx <= .04045, tx / 12.92, ((tx + .055) / 1.055) ** 2.4)
        if a.vcol and f.col is not None: c = c * on(np.asarray(f.col, float))[o, :3]
        tone.append(c)
    tone = np.median(np.concatenate(tone), 0)
    p = Part("鼻の印", P, tr, [Material("鼻の印", tuple(colour(tone, TINT if kind == "plane" else LINE, DARK[kind] * strength)), "skin", ink=0., rim=0., shadow=False, double=False)], W={b: on(np.asarray(v)) for b, v in f.W.items() if on(np.asarray(v)).max() > 1e-4}, keys={b: on(v) for b, v in f.keys.items() if np.abs(v[t]).max() > 1e-7}); p.N = unit(on(f.N if f.N is not None else G)); p.Nk = None if f.Nk is None else on(np.asarray(f.Nk))
    out = unit(on(G)); H = np.zeros_like(P); o = 0      # 縮む先は、列の真ん中の点を、列の丸みの深さだけ浮かせた所。面の上の点へまっすぐ縮めると、途中で丸い鼻の中へ沈んで急に消える
    for z in Z:
        r, m = z.shape[:2]; i = np.arange(o, o + r * m).reshape(r, m); o += r * m; q = i[:, [(m - 1) // 2, m // 2]]; c, n = P[q].mean(1), unit(out[q].sum(1)); H[i] = (c + n * np.maximum(0, -((P[i] - c[:, None]) * n[:, None]).sum(2).min(1))[:, None])[:, None] - P[i]
    p.keys[HIDE] = H; p.fade, p.kind = fade, kind; p.tone = tuple(tone); return p, ""


def build(base, kind="plane", **kw):
    """make の部品だけを返す。kind が none なら None。付けられない顔では、理由を書いた ValueError（止めたくない所では make を使う）"""
    p, why = make(base, kind, **kw)
    if p is None and kind != "none" and why != DRAWN: raise ValueError(why)
    return p


def hide(yaw, part=None, px=None, small=(.6, 1.)):
    """斜めから見て、鼻が輪郭線で出る角度では印を細くして消す。yaw: 顔の正面とカメラの向きの左右の差（度）→ キー HIDE の値 0〜1。
    part: 印の部品。消える角度は、その顔で鼻の輪郭線が出始める角度から測ってある（無ければ 24〜40度）
    px: 鼻の所で 1mm が何画素に写るか。渡すと、small の範囲より小さく写るとき（全身など）も消す。細い線だけに効き、面の印（plane）は遠くでも揺れないので消さない"""
    h = ss(*(getattr(part, "fade", None) or (24., 40.)), np.abs(yaw)); return h if px is None or getattr(part, "kind", "") == "plane" else np.maximum(h, 1 - ss(*small, np.asarray(px, float)))
