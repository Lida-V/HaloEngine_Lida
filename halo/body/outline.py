# Copyright (c) 2026 Lida
"""体の線（胴の幅・前・後ろ、脚の外・内・前・後ろ）を、高さごとの量で動かす。服を着せる前の体に当てるので、服はこの体に合わせて仕立てられる。
作品の outline.json に書く。値は `python -m halo bodyfit <作品> --write` が、体の線が見える絵から自動で作る。手で直してもよい。

  {"torso": {"z": [84, …, 112], "width": [0, …, 0], "front": [0, …, 0], "back": [0, …, 0]},
   "legs":  {"z": [16, …, 80], "out": […], "in": […], "front": […], "back": […]},
   "raised": true}
    z       床からの高さ cm（小さい順）。両端の量は 0 に決まっている。0 でないと、そこで元の体へ急に戻って棚のような段になる
    torso   width は脇を片側ずつ外へ、front は前へ、back は後ろへ出す量 mm（負で引っ込める）
    legs    脚の外側・内側・前・後ろを、外へ出す量 mm
    front_out・back_out  torso と legs の両方に書ける。斜め前・斜め後ろ（45度）の丸みを外へ出す量 mm。前・後ろ・脇の線は動かさない（輪切りの角ばりを直す）
    fold    お尻と ももの境目の折れ目を、形ごと下げる。{"at": 今の折れ目の高さ cm, "down": 下げる量 mm（負で上げる）}。線の量で埋めると、折れ目の無い外側にまで段が付く
    seat    お尻の下側の丸み。{"full": 0〜1, "under": 折れ目の深さ cm, "round": ふくらみ −1〜1}。折れ目を股のすぐ下に水平に通し、そこから丸く立ち上げる（halo/body/lobe.py）
    groin   足の付け根の線。{"depth": 前のくぼみの深さ mm}。網目の輪を、前の付け根の線と後ろの折れ目へ沿わせ、おなかと ももを分ける（halo/body/groin.py）
    knee    ひざの曲がり方。{"joint": 関節の位置（前の面から何 %）, "smooth": 曲げたとき消す凹凸の長さ mm}。皿を輪で囲み、骨・皿・肉の模型で曲げた形を解く。立ち姿の形は変えない。曲がり方は、比率と曲げの直しの後の別の段で作る（halo/body/kneecap.py・flesh.py）
    elbow   ひじの曲がり方。{"joint": 関節の位置（ひじの後ろの面から何 %）}。作り方はひざと同じで、伸ばした形は変えない。手袋など腕に沿う服も一緒に作り直す（elbow.py）
    foot    足先の形（甲・土踏まず・かかと・指・くるぶし・爪）。かかとを上げる前の素足へ、別の段で先に当てる（halo/body/foot_form.py）
    rings   お尻を囲む網目の輪。{"across": 0〜1, "up": 0〜1, "size": 0.8〜1.3}。輪を丸みの頂点へ寄せる。立ち姿の形は変えない。体の線の後の別の段で当てる（halo/body/seat_rings.py）
    crease  足の付け根の V の線と、股の底の丸み。{"drop": 下腹の面を下ろす量 mm, "groove": 底を左右に丸くする量 mm, "back": 尾骨の手前を上げる量 mm}。輪の次の別の段で当てる（halo/body/crease.py）
    straddle 脚を横へ開いた姿の内もも。{"hollow": へこませる量 mm, "reach": 股から ひざまでの割合}。立ち姿は変えない。体の比率の後の別の段で当てる（halo/body/straddle.py）
    steady  脚を前へ上げた姿の、腰の後ろとお尻。{"waist": 腰を骨盤に留める割合, "shade": お尻の陰影を直すか}。立ち姿は変えない。付け根の線の次と、いちばん後の2つの段で当てる（halo/body/steady.py）
    hip     股の曲がり方。{"fine": 1.3〜2.2（模型の格子の間隔）, "only": ["前", "後ろ", "横"]}。骨盤・ももの骨・肉の模型で、ひざが胸に付くまで・180度近い開脚までの形を解く。立ち姿の形と骨の重みは変えない。ひじの次の段で当てる（halo/body/hip_bend.py）
    armpit  腕を前へ深く回した姿の、わき。{"reach": 胸の側で直す範囲 mm, "hem": 服のふちへそろえる幅 mm}。伸び縮みを広く配り、服のふちとの間を開けない。立ち姿は変えない。ひじの次の段で当てる（halo/body/armpit.py）
    heel    足首を伸ばした姿の、かかとの丸み。{"round": 戻す割合 0〜1, "top"・"end": 固く動かす高さと、なじませ終わる高さ cm}。立ち姿は変えない。かかとを上げる段で当てる（halo/body/heel.py）
    raised  脚を前へ上げた姿のももの裏と、脚の間を整える（halo/body/legline.py）。省くと legs があるとき true
腕・胸のふくらみは動かさない。服がもう付いている作品（組み込みの服）では、服も同じだけ動かし、raised は掛けない。表情と姿勢の補正はそのまま付いて来る。試験は tests/bodyfit_check.py"""
import json
from pathlib import Path
import numpy as np
from scipy.interpolate import PchipInterpolator
from . import armpit, crease, elbow, foot_form, groin, heel, hip_bend, kneecap, lobe, seat_rings, steady, straddle

FILE = "outline.json"
TORSO, LEGS = ("width", "front", "back", "front_out", "back_out"), ("out", "in", "front", "back", "front_out", "back_out")
MOST = 40.                    # 1か所で動かせる量 mm。これを超えるずれは、体の寸法（body.json）から直す
TRUNK = ("Pelvis", "Spine", "Chest", "UpperChest", "UpperLeg")


def _table(name, q, keys):
    if not isinstance(q, dict) or set(q) - {"z", *keys} or "z" not in q or not set(q) & set(keys): raise ValueError(f"outline の {name} には、z と {'・'.join(keys)} のどれかを書いてください")
    try: z = np.asarray(q["z"], float); v = {k: np.asarray(q[k], float) for k in keys if k in q}
    except (TypeError, ValueError): raise ValueError(f"outline の {name} の z と量は、数の並びです") from None
    if z.ndim != 1 or len(z) < 3 or not np.isfinite(z).all() or (np.diff(z) <= 0).any(): raise ValueError(f"outline の {name} の z は、小さい順に3つ以上の高さ cm です")
    for k, a in v.items():
        if a.shape != z.shape or not np.isfinite(a).all(): raise ValueError(f"outline の {name} の {k} は、z と同じ {len(z)} 個の数です")
        if a[0] or a[-1]: raise ValueError(f"outline の {name} の {k} は、両端を 0 にしてください（0 でないと、そこに段ができます）")
        if np.abs(a).max() > MOST: raise ValueError(f"outline の {name} の {k} は ±{MOST:.0f}mm までです（{np.abs(a).max():.0f}mm）。大きなずれは body.json の寸法で直してください")
    return z, v


def validate(q):
    if not isinstance(q, dict) or set(q) - {"torso", "legs", "fold", "seat", "groin", "knee", "elbow", "foot", "rings", "crease", "straddle", "steady", "hip", "armpit", "heel", "raised", "note"}: raise ValueError("outline に書けるのは torso・legs・fold・seat・groin・knee・elbow・foot・rings・crease・straddle・steady・hip・armpit・heel・raised・note です")
    if not isinstance(q.get("raised", True), bool): raise ValueError("outline の raised は true か false です")
    if "torso" in q: _table("torso", q["torso"], TORSO)
    if "legs" in q: _table("legs", q["legs"], LEGS)
    if "seat" in q: lobe.validate(q["seat"])
    if "groin" in q: groin.validate(q["groin"])
    if "knee" in q: kneecap.validate(q["knee"])
    if "elbow" in q: elbow.validate(q["elbow"])
    if "foot" in q: foot_form.validate(q["foot"])
    if "rings" in q: seat_rings.validate(q["rings"])
    if "crease" in q: crease.validate(q["crease"])
    if "straddle" in q: straddle.validate(q["straddle"])
    if "steady" in q: steady.validate(q["steady"])
    if "hip" in q: hip_bend.validate(q["hip"])
    if "armpit" in q: armpit.validate(q["armpit"])
    if "heel" in q: heel.validate(q["heel"])
    if "fold" in q:
        f = q["fold"]
        if not isinstance(f, dict) or set(f) != {"at", "down"} or not all(isinstance(v, (int, float)) and not isinstance(v, bool) and np.isfinite(v) for v in f.values()): raise ValueError('outline の fold は {"at": 高さ cm, "down": 下げる量 mm} です')
        if abs(f["down"]) > 30: raise ValueError(f"outline の fold.down は ±30mm までです（今 {f['down']}）")
    return q


def load(folder):
    """作品の outline.json。無い・動かす所が無いなら None"""
    p = Path(folder) / FILE
    if not p.is_file(): return None
    try: q = validate(json.loads(p.read_text("utf8")))
    except json.JSONDecodeError as e: raise ValueError(f"{p} を読めません（{e}）") from None
    except ValueError as e: raise ValueError(f"{p}：{e}") from None
    return {k: v for k, v in q.items() if k != "note"} if {"torso", "legs", "fold", "seat", "groin", "knee", "elbow", "foot", "rings", "crease", "straddle", "steady", "hip", "armpit", "heel"} & set(q) else None


def cuts(V, E, Z, own=None):
    """高さ Z m ごとの切り口の [左右の最大, 左右の最小, 前, 後ろ]。E は辺。服に隠れて面を外した高さは、残っている点 own（番号）で測る。どちらも無ければ nan"""
    a, b = V[E[:, 0]], V[E[:, 1]]; s = a[:, 2] > b[:, 2]; a, b = np.where(s[:, None], b, a), np.where(s[:, None], a, b); o = np.full((len(Z), 4), np.nan); lo = np.argsort(a[:, 2]); a, b = a[lo], b[lo]; long = float((b[:, 2] - a[:, 2]).max())
    for i, z in enumerate(Z):
        k = slice(*np.searchsorted(a[:, 2], [z - long, z])); hit = b[k, 2] > z
        if hit.sum() < 6:
            x = V[own][np.abs(V[own, 2] - z) < .006] if own is not None else ()
            if len(x) >= 12: o[i] = x[:, 1].max(), x[:, 1].min(), x[:, 0].max(), x[:, 0].min()
            continue
        p, q = a[k][hit], b[k][hit]; f = ((z - p[:, 2]) / (q[:, 2] - p[:, 2]))[:, None]; x = p[:, :2] + (q[:, :2] - p[:, :2]) * f; o[i] = x[:, 1].max(), x[:, 1].min(), x[:, 0].max(), x[:, 0].min()
    return o


def edges(p, keep):
    """keep（点ごとの真偽）の点だけでできた面の辺"""
    T = p.T[keep[p.T].all(1)]; return np.unique(np.sort(np.concatenate([T[:, [0, 1]], T[:, [1, 2]], T[:, [2, 0]]]), 1), axis=0)


def weight(p, names):
    return np.clip(sum((np.asarray(w, float) for n, w in p.W.items() if n.startswith(names)), np.zeros(len(p.V))), 0, 1)


def torso(b, q):
    """胴の線を動かす。前・後ろ・脇へ行くほど強く、まん中では 0"""
    z, v = _table("torso", q, TORSO); p = b.face; V = p.V.astype(float); w = weight(p, TRUNK); f = {k: PchipInterpolator(z, a, extrapolate=False) for k, a in v.items()}; Z = np.arange(z[0] - 1, z[-1] + 1.01, 1.) / 100; C = cuts(V, edges(p, w > .5), Z, np.flatnonzero(w > .5)); ok = np.isfinite(C[:, 0])
    if ok.sum() < 3: raise ValueError("outline の torso の高さに、胴の面がありません")
    
    for c in [p] + around(b): _torso(c, z, f, Z[ok], C[ok])


def around(b):
    """もう着ている服（組み込みの服の作品）。体と同じだけ動かす"""
    return [c for c in b.parts.values() if c is not b.face and c.W and weight(c, TRUNK + ("LowerLeg",)).max() > .2]


def _torso(p, z, f, Z, C):
    V = p.V.astype(float); w = weight(p, TRUNK); i = np.flatnonzero((w > .01) & (V[:, 2] * 100 > z[0]) & (V[:, 2] * 100 < z[-1])); L, R, F, B = (np.interp(V[i, 2], Z, C[:, k]) for k in range(4)); u = np.clip((V[i, 0] - (F + B) / 2) / np.maximum((F - B) / 2, .01), -1.1, 1.1); s = np.clip((V[i, 1] - (L + R) / 2) / np.maximum((L - R) / 2, .01), -1.1, 1.1); g = lambda k: np.nan_to_num(f[k](V[i, 2] * 100)) if k in f else 0.
    O = np.zeros_like(V); O[i, 0] = (g("front") * np.maximum(u, 0) - g("back") * np.maximum(-u, 0)) * w[i] / 1000; O[i, 1] = g("width") * s * w[i] / 1000
    if "front_out" in f or "back_out" in f: r = np.hypot(u, s); d = (2 * u * s / np.maximum(r * r, 1e-9)) ** 2 * np.minimum(r, 1) * np.where(u > 0, g("front_out"), g("back_out")) * w[i] / 1414.2; O[i, 0] += d * np.sign(u); O[i, 1] += d * np.sign(s)
    p.V = (V + O).astype(p.V.dtype)


def fold(b, q):
    """お尻と ももの境目を、面に沿って上下へずらす。まん中（股）・体の横・前は動かさない"""
    from .legline import ss
    at, d = q["at"] / 100, q["down"] / 1000; r = b.rig; h, k = (r.H[r.i[n]] for n in ("UpperLeg.L", "LowerLeg.L")); s = float(np.linalg.norm(h - k)) / .38; y0 = abs(float(h[1])) / .085
    for p in [b.face] + around(b):
        V = p.V.astype(float); w = weight(p, ("Pelvis", "UpperLeg")); z = V[:, 2] - (at - d / 2); a = np.abs(V[:, 1]); t = np.clip(1 - np.abs(z) / (.075 * s), 0, 1); V[:, 2] -= d * t * t * (3 - 2 * t) * w * (1 - ss(h[0] - .05 * s, h[0] + .01 * s, V[:, 0])) * ss(.006 * y0, .055 * y0, a) * (1 - ss(.10 * y0, .16 * y0, a))
        if p.keys: _resettle(p, V)
        p.V = V.astype(p.V.dtype)


def _resettle(p, V):
    """面に沿って V へ動かす点の、骨への付き方と曲げの補正を、動いた先の面から読み直す。元の場所の値のままだと、曲げたとき隣と並びが入れ替わって折れる"""
    from ..core.geom import Tree
    i = np.flatnonzero(np.abs(V - p.V).max(1) > 1e-6)
    if not len(i): return
    t = Tree(p.V, p.T); o = t.near(V[i]); k = p.T[o[1]]; A, B, C = (np.asarray(p.V, float)[k[:, j]] for j in range(3)); u, v, x = B - A, C - A, V[i] - A; a, b, c, d, e = (u * u).sum(1), (u * v).sum(1), (v * v).sum(1), (x * u).sum(1), (x * v).sum(1); m = np.maximum(a * c - b * b, 1e-18); s, r = (c * d - b * e) / m, (a * e - b * d) / m; f = np.clip(np.stack([1 - s - r, s, r], 1), 0, 1); f /= f.sum(1, keepdims=True); read = lambda y: (y[k] * f.reshape(len(k), 3, *[1] * (y.ndim - 1))).sum(1)
    W = {n: np.asarray(w) for n, w in p.W.items()}; W = {n: (w, read(w)) for n, w in W.items() if w[k].any()}; total = sum(y for _, y in W.values()); p.W = dict(p.W); p.keys = dict(p.keys)
    for n, (w, y) in W.items(): w = w.copy(); w[i] = y / np.maximum(total, 1e-9); p.W[n] = w
    for n, y in list(p.keys.items()):
        if n.startswith("Pose.") and np.abs(np.asarray(y)[k]).max() > 1e-9: y = np.asarray(y).copy(); y[i] = read(y); p.keys[n] = y


def push(b, q):
    """立ち姿の線だけを動かす（向きと補正は触らない）"""
    from . import legline
    old = b.face.V
    if "fold" in q: fold(b, q["fold"])
    if "torso" in q: torso(b, q["torso"])
    if "legs" in q: _table("legs", q["legs"], LEGS); legline.push(b, dict(q["legs"], on=[c.name for c in around(b)]), oval=True)
    if "seat" in q: lobe.apply(b, q["seat"], [b.face])
    if "groin" in q: groin.apply(b, q["groin"], [b.face])
    if q.get("seat", {}).get("round"): lobe.swell(b, q["seat"]["round"], [b.face])
    return old


def apply(b, q):
    """人物 b（服を着せる前）へ掛ける"""
    if not q: return None
    from . import legline
    validate(q); p = b.face; worn = around(b); was = {id(c): (c, c.V) for c in worn}; old = push(b, q)
    if q.get("raised", "legs" in q) and not worn and any(k.startswith("Pose.hip_fwd") for k in p.keys):
        for _ in range(2): legline.raise_(b, {})
        legline.band(b, {})
    legline.shade(b, dict(on=[c.name for c in worn]), {id(p): (p, old), **was})
    b.rig.__dict__.pop("_single_pose", None); return q
