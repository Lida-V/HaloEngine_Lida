# Copyright (c) 2026 Lida
"""斜めから見た鼻の線。look.json の "nose": {"line": {…}} で使う（省くと何もしない）。
輪郭線は、鼻と後ろのほおが前後に離れた所にしか出ない。斜め45〜60度では、太い線が鼻の途中で切れて見える。絵では、鼻すじの下から鼻先へ細く太っていき、鼻の下へ折り返す1本の線になる。
  under(b, q)        斜め〜真横で、鼻の下を絵のようにゆるい傾きへ直す（項目 AFXF_Design45・60。真横の線は変えない）
  draw(b, q, color)  線の部品 Nose.Line を置く。ふだん（正面〜30度）は肌の下に畳み、45度で細く、60度で輪郭線と同じ太さに開き、真横では輪郭線にゆずって、また畳む
  soften(b, q)       鼻すじの白い光を、線の手前の側へ寄せて細くし、真横で消す（輪郭線の上に重なると、線に白い切れ目が出る）
輪郭線の殻のほうは、make/character.py の ridge が、この部品のある顔では、顔の上に重なる所に出さない"""
import numpy as np
from ..core.geom import Tree, ss, unit

NAME = "Nose.Line"
SET = dict(bridge={45: 9., 60: 21., 90: 21.}, below={45: 5.5, 60: 8.5, 90: 8.5}, reach=13., hollow=.35, round=1.1, wide={45: .62, 60: .95}, lift=1.5, sink=.35, fold={30: 13., 90: 3.5})      # bridge 鼻先から上へ何 mm、below 下へ何 mm まで引くか（見る向きの角度ごと）、reach 鼻先から何 mm 下の線まで、まっすぐつなぐか、hollow その途中のへこみ mm、round 鼻先の丸み mm、wide いちばん太い所 mm、lift 肌からの浮き、sink 畳んだときの沈み mm、fold 30度と真横での沈み mm（深くしておくと、40度前後と70度前後で、線が途切れずにひと息で出入りする）


def setting(q): q = {} if q is True else dict(q or {}); r = SET | q; return r | {k: {float(a): v for a, v in r[k].items()} for k in ("bridge", "below", "wide", "fold")}


def _view(b, yaw, pitch=0.):
    """見る向き（pitch は、上から見ると正） → (カメラの側, 奥の側, 画面の上, 鼻先の原点)"""
    a, p = np.radians(yaw), np.radians(pitch); return np.array([np.cos(p) * np.cos(a), np.cos(p) * np.sin(a), np.sin(p)]), np.sign(yaw) * np.array([np.sin(a), -np.cos(a), 0.]), np.array([-np.sin(p) * np.cos(a), -np.sin(p) * np.sin(a), np.cos(p)]), np.asarray(b.info["landmarks"]["nose"], float)


def _skin(b):
    f = b.face; T = b.T(f); V = b.V(f); L = np.asarray(b.info["landmarks"]["nose"], float); C = V[T].mean(1); return T[np.isin(b.kind(f), ("skin", "skin_plain")) & (np.abs(C[:, 1] - b.mid) < .016) & (C[:, 2] - L[2] > -.021) & (C[:, 2] - L[2] < .034) & (C[:, 0] > L[0] - .05)]


def _outline(V, T, view, H):
    """鼻の部分だけの、奥の側の縁：高さ H mm（鼻先の点が 0、上が正）ごとの (奥の側へ mm, 立体の点)"""
    d, r, u, o = view; X, Y = (V - o) @ r * 1e3, (V - o) @ u * 1e3; E = np.concatenate([T[:, [0, 1]], T[:, [1, 2]], T[:, [2, 0]]]); A, B = E.T; lo, hi = np.minimum(Y[A], Y[B]), np.maximum(Y[A], Y[B]); x = np.full(len(H), np.nan); P = np.full((len(H), 3), np.nan)
    for j, h in enumerate(H):
        k = np.flatnonzero((lo <= h) & (hi > h))
        if len(k): t = (h - Y[A[k]]) / (Y[B[k]] - Y[A[k]]); e = X[A[k]] * (1 - t) + X[B[k]] * t; m = e.argmax(); x[j] = e[m]; P[j] = V[A[k[m]]] * (1 - t[m]) + V[B[k[m]]] * t[m]
    return x, P


def _pose(b, n, yaw, pitch=0.):
    from .fair import posed
    return posed(b, n, (yaw, pitch, 0))


def _tip(H, x): i = int(np.nanargmax(np.where(np.abs(H) < 7, x, np.nan))); return H[i], x[i]


def _below(q, H, x):
    """絵のような鼻の下の線：鼻先から reach mm 下の輪郭まで、わずかにへこんだ、ほぼまっすぐな線でつなぐ。→ (鼻先の高さ, H ごとの、奥の側へ mm)"""
    h0, x0 = _tip(H, x); ok = np.isfinite(x); D = q["reach"]; x1 = float(np.interp(h0 - D, H[ok], x[ok])); w = h0 - H; k = (x0 - x1) / (np.sqrt(D ** 2 + q["round"] ** 2) - q["round"]); return h0, np.where((w > 0) & (w < D), x0 - k * (np.sqrt(np.maximum(w, 0) ** 2 + q["round"] ** 2) - q["round"]) - q["hollow"] * np.sin(np.pi * np.clip(w / D, 0, 1)), x)


def under(b, q, rounds=3):
    q = setting(q); f = b.face; T = _skin(b); H = np.arange(-20., 12., .5); names = [f] + [n for n in b.names if n.startswith("Cheek")]; rep = {}; W0 = b.V(f)
    for a in (45, 60):
        for s, sg in (("L", 1), ("R", -1)):
            k = f"AFXF_Design{a}_{s}"; view = _view(b, a * sg); d, r, u, o = view; add = {n: np.zeros_like(b.V(n), float) for n in names}; far = 0.
            for _ in range(rounds):
                V = _pose(b, f, a * sg) + add[f]; x, P = _outline(V, T, view, H); h0, want = _below(q, H, x); go = np.maximum(want - x, 0); far = max(far, float(np.nanmax(go))); go = np.nan_to_num(go)
                for n in names: W = _pose(b, n, a * sg) + add[n]; y = (W - o) @ u * 1e3; g = np.interp(y, H, np.nan_to_num(x, nan=-99.)) - (W - o) @ r * 1e3; near = 1 - ss(2.5, 11., np.abs(g)); mid = 1 - ss(.0060, .0140, np.abs(b.V(n)[:, 1] - b.mid)); add[n] += (np.interp(y, H, go) * near * mid)[:, None] * r / 1e3
            for n in names:
                if np.abs(add[n]).max() > 1e-6: b.put(n, None, {k: (b.key(n, k) if k in b.keys(n) else 0) + add[n]})
            rep[f"{a}{s}"] = round(far, 2)
    return rep


def draw(b, q, color="#47221f", n=41):
    """線の帯。点の並びは、鼻すじの上（t −1）→ 鼻先（0）→ 鼻の下（1）"""
    from PIL import Image
    from .jawline import _bary
    from ..film.view import weights
    q = setting(q); f = b.face; T = _skin(b); full = b.T(f); full = full[np.isin(b.kind(f), ("skin", "skin_plain"))]; t = np.r_[np.linspace(-1, 0, n)[:-1], np.linspace(0, 1, n * 2 // 3)]; m = len(t); H = np.arange(-20., 30., .4); fat = np.where(t < 0, np.sqrt(np.clip(1 + t, 0, 1)) * (.35 + .65 * np.clip(1 + t, 0, 1)), np.clip(1 - t, 0, 1) ** .7); out = {}
    def strip(a, sg, open_, pitch=0.):
        view = _view(b, a * sg, pitch); d, r, u, o = view; V = _pose(b, f, a * sg, pitch); x, P = _outline(V, T, view, H); h0, want = _below(q, H, x); up, dn = q["bridge"].get(a, 9.) * (.3 if a < 30 else .4 if pitch > 0 else 1), q["below"].get(a, 5.5) * (1 if open_ else .1); h = np.where(t < 0, h0 - t * up, h0 - t * dn); ok = np.isfinite(x); e = np.interp(h, H[ok], (np.minimum(x, want) if a < 60 else x)[ok]);  k = np.exp(-((np.arange(m)[:, None] - np.arange(m)) / 1.4) ** 2); k /= k.sum(1, keepdims=True); e = np.where((np.arange(m) < 3) | (np.arange(m) > m - 4), e, k @ e); e = e if open_ else e - 1.; w = q["wide"].get(a, 0.) * fat; c = np.stack([e, h], 1); g = unit(np.gradient(c, axis=0)); N = np.stack([g[:, 1], -g[:, 0]], 1); N *= np.where(N[:, :1] < 0, -1, 1)      # N は、線から奥の側へ向く
        tr = Tree(V, full); R = []
        for s in (0., 1.):
            p = c - N * (w * s)[:, None]; q_ = np.stack([np.minimum(p[:, 0], e - .15), p[:, 1]], 1) / 1e3; O = o + q_[:, :1] * r + q_[:, 1:] * u + .2 * d; hit, _ = tr.ray(O, -d); z = .2 - hit; good = np.isfinite(z); z = np.interp(np.arange(m), np.flatnonzero(good), z[good]); z = np.minimum(k @ z, z + .0006); p = p / 1e3; R.append(o + p[:, :1] * r + p[:, 1:] * u + (z + (q["lift"] * (2.1 if a == 45 else 1.) if open_ else -q["fold"].get(a, 3.)) / 1e3)[:, None] * d)
        return np.concatenate(R)
    rest = (strip(20, 1, False) + strip(20, -1, False) * 1.) / 2; rest = np.concatenate([(rest[:m] + rest[m:]) / 2] * 2)      # 畳んだ形：鼻の中央の、肌のすぐ下の1本の線
    tr = Tree(b.V(f), full); P, i = tr.near(rest); rest = P + [-q["sink"] / 1e3, 0, 0]; hold = {}; g = np.exp(-((np.arange(m)[:, None] - np.arange(m)) / 4.) ** 2); g /= g.sum(1, keepdims=True)
    for s, sg in (("L", 1), ("R", -1)): V = _pose(b, f, 45 * sg); X = strip(45, sg, True); C, i = Tree(V, full).near((X[:m] + X[m:]) / 2); hold[s] = full[i], _bary(V, full[i], C)      # 表情で肌が動く分は、斜め45度の鼻の縁の肌から拾って、線に沿ってならす（畳んだ所の肌から拾うと、点ごとに違う面を拾って線がちぎれる）
    def at(D, k): L = [g @ (D[i] * w[..., None]).sum(1) for s, (i, w) in hold.items() if not k.endswith(("_L", "_R")) or k.endswith(s)]; return np.tile(sum(L) / len(L), (2, 1))
    for k in b.keys(f):
        D = at(b.key(f, k), k)
        if np.abs(D).max() > 2e-6 and not k.startswith(("AFXF_Design30", "AFXF_Design45", "AFXF_Design60", "AFXF_Design90")): out[k] = D
    for a in (30, 45, 60, 90):
        for s, sg in (("L", 1), ("R", -1)): out[f"AFXF_Design{a}_{s}"] = strip(a, sg, a in (45, 60)) - rest
    for k, pitch in (("AFXF_HighOblique25", 22.), ("AFXF_LowTurn25", -24.)):      # 上下を向いた斜めでは、鼻の縁の場所が変わる分だけ、線も移す。下を向くと鼻すじの縁が無くなるので、上側は短くする
        for s, sg in (("L", 1), ("R", -1)): v = {n: float(np.ravel(x)[0]) for n, x in weights(45 * sg, pitch).items()}; have = sum(v[n] * D for n, D in out.items() if v.get(n) and n != f"{k}_{s}"); out[f"{k}_{s}"] = (strip(45, sg, True, pitch) - rest - have) / v[f"{k}_{s}"]
    j = np.arange(m - 1); F = np.concatenate([np.stack([j, j + m, j + m + 1], 1), np.stack([j, j + m + 1, j + 1], 1)]); F = np.concatenate([F, F[:, ::-1]])      # 左右どちらから見ても表になるように、両面
    b.drop([NAME]); Image.new("RGB", (8, 8), tuple(int(color[i:i + 2], 16) + 27 for i in (1, 3, 5))).save(b.dir / "nose.png"); b.info["images"]["nose"] = "nose.png"; b.material(NAME, "line", "nose"); b.add(NAME, rest, F, NAME, np.zeros((2 * m, 2)), out); return dict(点=2 * m)


def soften(b, q=None, name="Nose.Light"):
    """白い光：60度では線の手前の側で細く、真横では消す"""
    if name not in b.names: return
    V = b.V(name); c = V.mean(0); f = b.face; full = b.T(f); full = full[np.isin(b.kind(f), ("skin", "skin_plain"))]
    for a, size, move in ((45, .8, .5), (60, .55, 1.5), (90, .05, 2.5)):
        for s, sg in (("L", 1), ("R", -1)):
            k = f"AFXF_Design{a}_{s}"; d, r, u, o = _view(b, a * sg); D = b.key(name, k) if k in b.keys(name) else 0 * V; X = V + D; c = X.mean(0); Y = c + ((X - c) @ r * size)[:, None] * r + ((X - c) @ u * (size if a > 60 else 1.))[:, None] * u - r * move / 1e3; tr = Tree(_pose(b, f, a * sg), full); base = Y - d * ((Y - o) @ d)[:, None]; hit, _ = tr.ray(base + .2 * d, -d); z = .2 - hit; near = Y - r * .0015 - d * ((Y - o) @ d)[:, None]; h1, _ = tr.ray(near + .2 * d, -d); top = np.nanmax(np.where(np.isfinite(h1), .2 - h1, np.nan)); z = np.clip(np.where(np.isfinite(z), z, top), top - .0035, None); b.put(name, None, {k: base + d * (z + (.0009 if a < 90 else -.0008))[:, None] - V})
