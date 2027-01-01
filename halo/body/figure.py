# Copyright (c) 2026 Lida
"""体つきの比率を、人物を全部組み終わった後に整える。頭の大きさ・肩幅・腕の太さ・脚の太さ。

  form.json に {"figure": {"head": 1.055, "shoulder": -11, "arm": {...}, "leg": {...}}}（どこに書いてもよい。当てるのは、服・髪・飾りが付いた最後）

  head      頭の大きさの倍率。あごの先の高さを動かさず、上と横へ大きくする。首で元へ戻る。髪・冠・顔の部品・表情も一緒
  shoulder  肩幅。片側を何 mm 動かすか（負で狭く）。腕は骨ごと平行に動く
  round     肩の頭（三角筋）の丸みを何 mm ふくらませるか。腕を細くすると肩の頭まで痩せて、なで肩の斜めの線になるのを戻す
  neck      {"wide": 0.90, "top": 0.84, "drop": 10}   首の太さの倍率と、首の横の肩の盛り上がり（僧帽筋）を下げる mm。襟も一緒に動く。
            top は頭につながる所（あごの裏、あごの 1〜4cm 上）だけの左右の倍率。ここが広がっていると、まん中がくびれて顔との境が太く見える
            下げるのは 10mm 前後まで。26mm 下げたら、筒が平らな肩に刺さった形になった（`halo figure` の「首から肩への傾き」が 1 を切る）
  arm       {"t": [0, 1, 2], "scale": [...]}   腕の太さの倍率。t は 0 肩の関節・1 ひじ・2 手首
  leg       {"z": [cm…], "scale": [...], "depth": .6}   脚の太さの倍率（正面から見た幅）。前後は depth 倍だけ効かせる。スカートのように脚から離れた布は動かさない
  tone      {}   あごの下から首の影を、1つのなだらかな影に塗り直す（色・形の項目は halo/body/tone.py の neck）。うなじは明るい舌の形に残る

なぜ最後か：服・髪・飾りは、体の寸法に合わせて cm で作ってある。体だけを後から細くすると、全部のすき間が狂う。最後にまとめて動かせば、肌と布と骨の関係はそのまま残る。
  腕の花びらのように離れて付く飾りは、縮めずに、腕の面が下がった分だけ寄せる。
form.json のほかの手順と `halo see`・`halo contour` は、これを当てる前の体の座標で書く。"""
import numpy as np

KEYS = {"head", "shoulder", "round", "neck", "arm", "leg", "tone"}
SLOPE = np.array([[0, 0], [.030, 0], [.050, .55], [.066, .92], [.080, 1], [.095, .84], [.115, .42], [.142, 0]])       # 首の芯からの横の距離 m ごとの、肩を下げる割合。山を広くなだらかにする（首のすぐ横だけを下げると、筒が平らな肩に刺さった形になる）


def ramp(x, a, b): t = np.clip((np.asarray(x, float) - a) / (b - a), 0, 1); return t * t * (3 - 2 * t)


def validate(q):
    if not isinstance(q, dict) or not q or set(q) - KEYS: raise ValueError(f"figure に書けるのは {', '.join(sorted(KEYS))} です")
    if not .8 <= q.get("head", 1) <= 1.3: raise ValueError("figure の head は 0.8〜1.3 倍です")
    if not -40 <= q.get("shoulder", 0) <= 40: raise ValueError("figure の shoulder は -40〜40 mm です")
    if not -15 <= q.get("round", 0) <= 20: raise ValueError("figure の round は -15〜20 mm です")
    v = q.get("neck", {})
    if not isinstance(v, dict) or set(v) - {"wide", "top", "drop"} or not .6 <= v.get("wide", 1) <= 1.4 or not .6 <= v.get("top", 1) <= 1.4 or not -20 <= v.get("drop", 0) <= 40: raise ValueError("figure の neck は {\"wide\": 0.6〜1.4 倍, \"top\": 0.6〜1.4 倍, \"drop\": -20〜40 mm} です")
    from .tone import NECK
    if not isinstance(q.get("tone", {}), dict) or set(q.get("tone", {})) - set(NECK): raise ValueError(f"figure の tone に書けるのは {', '.join(sorted(NECK))} です")
    for k, at in (("arm", "t"), ("leg", "z")):
        v = q.get(k)
        if v is None: continue
        if not isinstance(v, dict) or set(v) - {at, "scale", "depth"} or len(v.get(at, ())) != len(v.get("scale", ())) or len(v[at]) < 2 or list(v[at]) != sorted(set(v[at])) or not all(.6 <= x <= 1.5 for x in v["scale"]): raise ValueError(f"figure の {k} は {{\"{at}\": [小さい順], \"scale\": [同じ数。0.6〜1.5]}} です")


def _curve(x, y):
    from scipy.interpolate import PchipInterpolator
    f = PchipInterpolator(np.asarray(x, float), np.asarray(y, float)); return lambda v: f(np.clip(v, x[0], x[-1]))


class Figure:
    """休止の点を、新しい比率の位置へ写す。点ごとの「頭・腕・脚に付く割合」を先に決め、同じ割合のまま点・表情・骨を写す"""
    def __init__(s, b, q):
        validate(q); s.q, r = q, b.rig; s.r = r; s.H = r.H.astype(float).copy(); p = b.face; s.chin = np.asarray(b.landmarks["chin"], float); s.neck = s.H[r.i["Neck"]]; under = lambda n: {m for m in r.names if s._below(m, n)}
        s.sets = dict(head=under("Head"), wing={m for m in r.names if m.startswith("Wing")}); s.sets.update({f"arm{d}": under(f"UpperArm.{d}") for d in "LR"}); s.sets.update({f"leg{d}": under(f"UpperLeg.{d}") - {m for m in r.names if "Skirt" in m} for d in "LR"}); a = p.V.astype(float)
        s.axis, s.rad = {}, {}
        for d in "LR":       # 腕と脚の芯と、芯から面までの半径
            for k, n, step in ((f"arm{d}", ("UpperArm", "Forearm", "Hand"), 1), (f"leg{d}", ("UpperLeg", "LowerLeg", "Foot"), 2)):
                J = np.array([s.H[r.i[f"{m}.{d}"]] for m in n]); s.axis[k] = J; w = s.share(p, k); t, v, _ = s.local(k, a); R = np.linalg.norm(v, axis=1); c = np.linspace(-.15 if step == 1 else 0., 2., 24); m = [(w > .5) & (np.abs(t - x) < .06) for x in c]; y = np.array([np.median(R[i]) if i.sum() > 5 else np.nan for i in m]); g = np.isfinite(y); s.rad[k] = lambda x, c=c[g], y=y[g]: np.interp(x, c, y)
        s.slope = _curve(SLOPE[:, 0], SLOPE[:, 1]); s.arm = _curve(q["arm"]["t"], q["arm"]["scale"]) if "arm" in q else None; s.leg = _curve(q["leg"]["z"], q["leg"]["scale"]) if "leg" in q else None

    def _below(s, m, n):
        k, t = s.r.i[m], s.r.i[n]
        while k >= 0:
            if k == t: return True
            k = s.r.p[k]
        return False

    def share(s, p, k): return np.clip(sum((np.asarray(w, float) for n, w in p.W.items() if n in s.sets[k]), np.zeros(len(p.V))), 0, 1)

    def shares(s, p, skin=None):
        """点ごとの割合。肌のすぐ上の布や飾りは、下の肌と同じ割合にする（重みの付け方が違うと、肌だけ先に動いて布が沈む）"""
        o = {k: s.share(p, k) for k in s.sets}
        o["near"] = np.ones(len(p.V))
        if skin is not None:
            d, i = skin[0].query(p.V.astype(float), distance_upper_bound=.05); i = np.where(np.isfinite(d), i, 0); near = np.where(np.isfinite(d), 1 - ramp(d, .015, .045), 0.) * (o["head"] < .5) * (o["wing"] < .01)
            for k in s.sets: o[k] = o[k] * (1 - near) + skin[1][k][i] * near
            o["near"] = np.where(np.isfinite(d), 1 - ramp(d, .008, .030), 0.)
        o["free"] = 1 - o["wing"]; return o

    def local(s, k, X):
        """芯に沿った位置（関節ごとに 0・1・2）、芯から点への向き、芯の上の点"""
        J = s.axis[k]; i = 1 if k.startswith("arm") else 2; g = np.sign(J[2, i] - J[0, i]); u = g * X[:, i]; c = g * J[:, i]; t = np.interp(u, c, [0., 1., 2.]); lo = u < c[0]; t = np.where(lo, (u - c[0]) / (c[1] - c[0]), t); at = np.stack([np.interp(u, c, J[:, m]) for m in range(3)], 1); at[:, i] = X[:, i]; return t, X - at, at

    def move(s, X, w):
        """点 X を写す。w は shares の値（点ごと）"""
        X = np.asarray(X, float); o = X.copy(); q = s.q
        for d, g in (("L", 1.), ("R", -1.)):
            # ramp の下限までは変位が厳密にゼロ。反対の手足や髪の点は投影しない。
            if s.leg is not None:
                k = f"leg{d}"
                i = np.flatnonzero(w[k] > .15)
                if len(i):
                    t, v, _ = s.local(k, X[i])
                    R, R0 = np.linalg.norm(v, axis=1), s.rad[k](t)
                    f = s.leg(X[i, 2] * 100) - 1
                    near = 1 - ramp(R, R0 + .012, R0 + .034)
                    e = f * np.minimum(1., R0 / np.maximum(R, 1e-6)) * near * ramp(w[k][i], .15, .75) * w["free"][i]
                    o[i, 1] += v[:, 1] * e
                    o[i, 0] += v[:, 0] * e * q["leg"].get("depth", .6)
            k = f"arm{d}"; own = w[k] * w["free"]
            if s.arm is not None:
                i = np.flatnonzero(own > .1)
                if len(i):
                    t, v, _ = s.local(k, X[i])
                    R, R0 = np.linalg.norm(v, axis=1), s.rad[k](np.clip(t, 0, 2))
                    e = (s.arm(t) - 1) * np.minimum(1., R0 / np.maximum(R, 1e-6)) * ramp(own[i], .1, .8)
                    o[i] += v * e[:, None]
            if q.get("shoulder"):
                joint = s.H[s.r.i["UpperArm.L"]]
                active = (w["head"] != 1) & (w["free"] != 0)
                if joint[1] + .02 > .035: active &= g * X[:, 1] > .035
                i = np.flatnonzero(active)
                if len(i):
                    body = 1 - (1 - ramp(X[i, 2], joint[2] - .105, joint[2] - .035)) * (1 - own[i])
                    o[i, 1] += g * q["shoulder"] / 1000 * ramp(g * X[i, 1], .035, joint[1] + .02) * body * w["free"][i] * (1 - w["head"][i])
        if q.get("round"):
            i = np.flatnonzero((w["head"] != 1) & (w["free"] != 0))
            if len(i):
                for d, g in (("L", 1.), ("R", -1.)):
                    h = s.H[s.r.i[f"UpperArm.{d}"]]
                    c = h + [0, g * .012, float(s.rad[f"arm{d}"](.1)) * .85]
                    v = X[i] - h
                    v[:, 1] *= .35
                    amount = np.exp(-(((X[i] - c) * [.8, 1, 1]) ** 2).sum(1) / (2 * .030 ** 2))
                    o[i] += v / np.maximum(np.linalg.norm(v, axis=1), 1e-6)[:, None] * (q["round"] / 1000 * amount * w["free"][i] * (1 - w["head"][i]))[:, None]
        if q.get("neck"):
            i = np.flatnonzero((X[:, 2] > s.chin[2] - .120) & (w["free"] != 0) & ((w["head"] != 1) | (X[:, 2] < s.chin[2] + .062)))
            Y = X[i]
            v = q["neck"]; own = np.clip(1 - w["head"][i], 0, 1) * w["free"][i] * np.clip(1 - w["armL"][i] - w["armR"][i], 0, 1); z = s.chin[2]; ax = np.interp(Y[:, 2], [s.neck[2], s.H[s.r.i["Head"], 2]], [s.neck[0], s.H[s.r.i["Head"], 0]]); back = np.minimum(Y[:, 0] - ax, 0) * .8; R = np.hypot(Y[:, 1], back)
            o[i, 2] -= v.get("drop", 0) / 1000 * s.slope(R) * ramp(Y[:, 2], z - .120, z - .040) * (1 - .85 * ramp(Y[:, 0] - ax, .004, .040)) * own
            e = (v.get("wide", 1) - 1) * ramp(Y[:, 2], z - .085, z - .040) * (1 - ramp(Y[:, 2], z + .002, z + .026)) * (1 - ramp(np.hypot(Y[:, 1], Y[:, 0] - ax), .050, .100)) * w["free"][i] * np.where(w["head"][i] > .999, 0., 1.); o[i, 1] += Y[:, 1] * e; o[i, 0] += (Y[:, 0] - ax) * e * .35
            if v.get("top", 1) != 1: e = (v["top"] - 1) * ramp(Y[:, 2], z - .010, z + .020) * (1 - ramp(Y[:, 2], z + .032, z + .062)) * (1 - ramp(Y[:, 0] - ax, .012, .032)) * (1 - ramp(np.abs(Y[:, 1]), .052, .070)) * w["free"][i] * w["near"][i]; o[i, 1] += Y[:, 1] * e
        if q.get("head", 1) != 1:
            c = np.array([s.neck[0] * .5, 0., s.chin[2]]); lo = ramp(X[:, 2], s.neck[2] + .002, s.chin[2] + .004); far = ramp(X[:, 2], s.chin[2] - .22, s.chin[2]); up = X[:, 2] > s.chin[2] - .30; e = (q["head"] - 1) * (w["head"] * far + (1 - w["head"]) * lo * np.clip(1 - w["armL"] - w["armR"], 0, 1)) * w["free"] * up; o += (X - c) * e[:, None]
        return o


def _keys(f, p, V, o, w):
    """変位のある点だけを、複数キーまとめて同じ写し方に通す。"""
    def flush(batch):
        ix = np.concatenate([m for _, m in batch])
        delta = np.concatenate([np.asarray(p.keys[n])[m] for n, m in batch])
        d = f.move(V[ix] + delta, {k: v[ix] for k, v in w.items()}) - o[ix]
        start = 0
        for n, m in batch:
            K = np.asarray(p.keys[n])
            out = K.copy() if K.dtype == np.float32 else K.astype(float)
            out[m] = d[start:start + len(m)]
            p.keys[n] = out
            start += len(m)

    batch, count = [], 0
    for n, K in p.keys.items():
        K = np.asarray(K)
        a, b, c = K.T
        m = np.flatnonzero((np.abs(a) > 1e-7) | (np.abs(b) > 1e-7) | (np.abs(c) > 1e-7))
        if len(m):
            batch.append((n, m))
            count += len(m)
            if count >= 32768:
                flush(batch)
                batch, count = [], 0
    if batch: flush(batch)


def _project(f, body, parts):
    """変形キーに依存しない位置・法線。キーのある部品だけ、写すときの割合も残す。"""
    from scipy.spatial import cKDTree
    skin = cKDTree(body.V.astype(float)), f.shares(body)
    h = 1e-4
    for p in parts:
        w = skin[1] if p is body else f.shares(p, skin)
        V = p.V.astype(float, copy=False)
        o = f.move(V, w)
        normals = None
        if getattr(p, "N", None) is not None:
            i = np.flatnonzero(np.linalg.norm(o - V, axis=1) > 1e-7)
            if len(i):
                weights = {k: v[i] for k, v in w.items()}
                Y, target = V[i], o[i]
                J = np.stack([(f.move(Y + axis * h, weights) - target) / h for axis in np.eye(3)], 2)
                A = np.linalg.inv(J).transpose(0, 2, 1)
                N = np.einsum("nij,nj->ni", A, np.asarray(p.N, float)[i])
                normals = np.asarray(p.N).copy()
                normals[i] = N / np.maximum(np.linalg.norm(N, axis=1), 1e-9)[:, None]
        yield o, normals, w if p.keys else None


def _rest(q, chin, rig, face, rows):
    from types import SimpleNamespace
    names, indices, parents, H = rig
    r = SimpleNamespace(names=names, i=indices, p=parents, H=H)
    body = SimpleNamespace(V=face[0], W=dict(face[1]))
    parts = []
    for mesh, N, keys in rows:
        p = body if mesh is None else SimpleNamespace(V=mesh[0], W=dict(mesh[1]))
        p.N, p.keys = N, keys
        parts.append(p)
    f = Figure(SimpleNamespace(face=body, landmarks=dict(chin=chin), rig=r), q)
    return list(_project(f, body, parts))


def apply(b, q=None):
    """人物 b（服・髪・飾りまで付いた物）に当てる。q を省くと、form.json から受け取った b.figure"""
    q = q or getattr(b, "figure", None)
    if not q: return None
    from .hand_form import sync
    f = Figure(b, q); r = b.rig
    from ..core import stages
    parts = [p for p in {id(p): p for p in b.parts.values()}.values() if p.W]
    if stages.recording():
        # 形が同じなら姿勢の補正だけを写し直す。重みの和は辞書に入った順に計算する。
        face = b.face.V, list(b.face.W.items())
        rows = [(None if p is b.face else (p.V, list(p.W.items())), getattr(p, "N", None), bool(p.keys)) for p in parts]
        args = (q, f.chin, (r.names, r.i, r.p, f.H), face, rows)
        rest = stages.product("比率の休止形と法線", _rest, args)
    else:
        rest = _project(f, b.face, parts)
    for p, (o, normals, w) in zip(parts, rest):
        if p.keys: _keys(f, p, p.V.astype(float), o, w)
        if normals is not None: p.N = normals
        p.V = o.astype(p.V.dtype)
    one = {k: np.array([float(n in v) for n in r.names]) for k, v in f.sets.items()}; one["free"] = 1 - one["wing"]; one["near"] = np.zeros(len(r.names)); r.H, r.T = f.move(r.H, one), f.move(r.T, one); sync(r); r.__dict__.pop("_single_pose", None)
    k = dict(head=np.ones(1), free=np.ones(1), near=np.zeros(1), wing=np.zeros(1), armL=np.zeros(1), armR=np.zeros(1), legL=np.zeros(1), legR=np.zeros(1)); b.landmarks = {n: (f.move(np.asarray(v, float)[None], k)[0].tolist() if isinstance(v, list) else f.move(np.asarray(v, float)[None], k)[0]) for n, v in b.landmarks.items()}; b.figured = q
    if "tone" in q:
        from . import tone
        tone.neck(b, q["tone"])
    return f
