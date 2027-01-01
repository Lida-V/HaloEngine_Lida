# Copyright (c) 2026 Lida
"""かかとの丸み。足首を伸ばした姿で、かかとが角のようにとがるのを直す。

かかとの骨は、足の骨と一緒に動く。ところが骨の重みは、かかとの上（床から4〜5cm）で足とすねが半々になっていて、足首を伸ばすと、丸い肉がすねの側へ引かれてくさびの形につぶれる。
ヒールの靴の作品では、立ち姿がもう足首を伸ばした姿なので、つぶれは2回重なる。

ここでは、ヒールの高さへ上げる前の素足のかかとを覚えておき、足首を伸ばすほど、その丸い形へ戻す（補正 Pose.ankle_down55 に足す）。かかとは足の骨と一緒に固く動き、すぐ上のアキレス腱の所に、なめらかなくぼみができる。
丸みを全部戻すと、足首の後ろの皮膚の行き場がなくなって、かかとの上に棚のような出っ張りができる（描いて確かめた）。既定では4割だけ戻す。
立ち姿の形・骨・重みは変えない。outline.json に {"heel": {}} と書く。{"round": 0.4} で戻す割合、{"top": 2, "end": 7} で、固く動かす高さと、すねへなじませ終わる高さ（平らに立った素足の床から cm）を変えられる。試験は tests/heel_check.py"""
import numpy as np

KEY, DEG = "Pose.ankle_down55", 55.
MOST = {"top": (2., 7.), "end": (4., 14.), "round": (0., 1.)}


def validate(q):
    if not isinstance(q, dict) or set(q) - set(MOST): raise ValueError(f"outline の heel に書けるのは {'・'.join(MOST)} です")
    for k, v in q.items():
        if isinstance(v, bool) or not isinstance(v, (int, float)) or not MOST[k][0] <= v <= MOST[k][1]: raise ValueError(f"outline の heel.{k} は {MOST[k][0]}〜{MOST[k][1]} の数です")
    if q.get("top", 2.) >= q.get("end", 7.): raise ValueError("outline の heel は、top を end より低くしてください")


def keep(b):
    """かかとを上げる前の形を覚える"""
    r = b.rig; return dict(V=np.array(b.face.V), **{f"{n}.{sd}": np.stack([r.H[r.i[f"{n}.{sd}"]], r.T[r.i[f"{n}.{sd}"]]]) for n in ("Foot", "Toes") for sd in "LR"})


def _turn(a, c):
    """足の骨の、上げる前 → 上げた後の回転（横の軸のまわり）"""
    from .rig import rot
    f = lambda x: np.degrees(np.arctan2(x[1, 2] - x[0, 2], x[1, 0] - x[0, 0])); return rot(np.array([0., 1, 0]), f(a) - f(c))


def apply(b, was, q=None):
    """was: keep の戻り値。戻り値は {側: 動かした点の数}"""
    from . import drive, turn
    from .form import _edges, _net, ease
    from .rig import rot
    q = q or {}; top, end, much = q.get("top", 2.) / 100, q.get("end", 7.) / 100, q.get("round", .4); p, r = b.face, b.rig; n = len(p.V); g = p.weld if p.weld is not None else np.arange(n); m = g.max() + 1; ct = np.bincount(g, minlength=m)[:, None]; mean = lambda X: np.stack([np.bincount(g, X[:, k], m) for k in range(3)], 1) / ct; E = _edges(g[p.T], m); net = _net(E, m); out = {}
    if KEY + ".L" not in p.keys: raise ValueError("かかとの丸みには、足首を伸ばす補正（form.json の poses）が必要です")
    if len(was["V"]) != n: raise ValueError("かかとの丸みは、かかとを上げる段のすぐ後に当ててください（点の数が変わっています）")
    for sd in "LR":
        i = r.i[f"Foot.{sd}"]; H = r.H[i]; R0 = _turn(was[f"Foot.{sd}"], np.stack([H, r.T[i]])); V0 = was["V"]; H0 = was[f"Foot.{sd}"][0]; flat = (V0 - H0) @ R0.T + H      # 上げる前のかかとを、足の骨と一緒に固く回した形
        D, P = r.fk({f"Foot.{sd}": rot(np.array([0., 1, 0]), DEG)[None]}, np.zeros((1, 3))); w = {k: float(np.ravel(v)[0]) for k, v in drive(r, D).items()}; V = p.V + sum((p.keys[k] * v for k, v in w.items() if k in p.keys), np.zeros_like(p.V)); M = np.zeros((n, 3, 3)); X = np.zeros((n, 3))
        for k, x in p.W.items(): j = r.i[k]; o = np.flatnonzero(x > 0); M[o] += x[o, None, None] * D[j, 0]; X[o] += x[o, None] * ((V[o] - r.H[j]) @ D[j, 0].T + P[j, 0])
        side = V0[:, 1] * (1 if sd == "L" else -1) > 0; s = lambda x: x * x * (3 - 2 * x); z = s(np.clip((end - V0[:, 2]) / (end - top), 0, 1)); f = s(np.clip((H0[0] + .035 - V0[:, 0]) / .055, 0, 1)); a = much * side * z * f      # 下ほど・後ろほど、足の骨と一緒に
        a = np.where(sum((x for k, x in p.W.items() if k in (f"Foot.{sd}", f"Toes.{sd}", f"LowerLeg.{sd}", f"LowerLegTwist.{sd}")), np.zeros(n)) > .5, a, 0.); want = (flat - H) @ D[i, 0].T + P[i, 0]; Q = mean(X); A = (np.bincount(g, a, m) / ct[:, 0])[:, None]; Z = Q + A * (mean(want) - Q)
        band = np.clip(4 * (A / much) * (1 - A / much), 0, 1); Z = ease(Z, band, 40, E, .5, -.51, net); off = (Z - Q)[g]; o = np.flatnonzero(np.abs(off).max(1) > 1e-6); d = np.zeros((n, 3)); d[o] = np.linalg.solve(M[o], off[o][..., None])[..., 0]; k = f"{KEY}.{sd}"; p.keys[k] = p.keys.get(k, 0) + d / max(w.get(f"ankle_down55.{sd}", 1.), 1e-6); out[sd] = len(o)
    old = dict(getattr(p, "nkeys", None) or {}); mine = lambda k: "Pose.ankle_down" in k; r.__dict__.pop("_single_pose", None)
    if old: new = dict(turn.set(b)); p.nkeys = {k: v for k, v in old.items() if not mine(k)} | {k: v for k, v in new.items() if mine(k)}      # 陰影の向きは、動いた形から作り直す
    r.__dict__.pop("_single_pose", None); return out
