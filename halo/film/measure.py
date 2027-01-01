# Copyright (c) 2026 Lida
"""斜めから見た顔の測定。奥の目の幅、奥の頬からあごの線、鼻と口の位置を、どの顔でも同じ決まりで測る。
平行投影（遠近なし）。長さはすべて「目からあご先までの高さ」を 1 とした比。良し悪しは決めない（目標は設定画から読む）。"""
import numpy as np
from ..core.geom import Tree, components
EYE, COVER = ("iris", "sclera"), ("socket", "lash", "line")   # 眼球と、その手前や奥をふさぐ物
FINE = 200     # 目からあご先までを何本の光線で見るか（横はその倍の細かさ）


def pick(base, kinds, side=None, skip=None):
    """材質の役割 kinds の面 → [(部品名, 三角)]。side "L"・"R" では、つながった塊ごとに真ん中の位置で左右を決める（中心線を少しまたぐ眼球を割らない）"""
    R = []
    for n, q in base.parts.items():
        t = q.T[np.isin(q.mat, [i for i, m in enumerate(q.mats) if getattr(m, "kind", None) in kinds])]
        if q is skip or not len(t): continue
        if side:
            c = np.unique(components(len(q.V), t)[t[:, 0]], return_inverse=True)[1].ravel(); y = np.bincount(c, q.V[t][:, :, 1].mean(1)) / np.bincount(c); t = t[(y[c] > 0) == (side == "L")]
        if len(t): R.append((n, t))
    return R


def _outline(z, x, top, low):
    """輪郭 x(z) の、top から low までの性質：へこみの深さと高さ、いちばん急な曲がり"""
    from scipy.ndimage import gaussian_filter1d
    m = (z >= low) & (z <= top)
    if not m.any(): return 0., float(low), 0., float(low)
    z, x = z[m], gaussian_filter1d(x[m], .012 * FINE, mode="nearest"); hull = []
    for p in zip(z, x):   # 上側の凸包。輪郭が包みより内側にある量がへこみ
        while len(hull) > 1 and (hull[-1][0] - hull[-2][0]) * (p[1] - hull[-2][1]) - (hull[-1][1] - hull[-2][1]) * (p[0] - hull[-2][0]) >= 0: hull.pop()
        hull.append(p)
    gap = np.interp(z, *np.array(hull).T) - x; i = int(gap.argmax()); k = max(2, int(.08 * FINE))
    if len(z) <= 2 * k: return float(gap[i]), float(z[i]), 0., float(z[i])
    a = np.degrees(np.arctan2(x[k:] - x[:-k], z[k:] - z[:-k])); turn = a[:-k] - a[k:]; j = int(np.abs(turn).argmax())
    return float(gap[i]), float(z[i]), float(turn[j]), float(z[j + k])


def measure(base, yaw, pitch=0., w=None):
    """yaw・pitch 度のカメラ（yaw は本人の左が正）から見た値の辞書。w: 表情や補正の {項目: 値}。眼球は材質の役割（iris・sclera）で選び、左右は位置で分ける。
    見えない・測れない物は None。画面の横は、奥（カメラと反対の側）が正"""
    from .face import apply
    L = base.landmarks; h = L["eye"][2] - L["chin"][2]; far, near = ("R", "L") if yaw >= 0 else ("L", "R"); sg = 1. if yaw >= 0 else -1.; a, p = np.radians(yaw), np.radians(pitch)
    f = -np.array([np.cos(a) * np.cos(p), np.sin(a) * np.cos(p), np.sin(p)]); r = sg * np.array([np.sin(a), -np.cos(a), 0]); u = np.array([-np.cos(a) * np.sin(p), -np.sin(a) * np.sin(p), np.cos(p)])
    V = {n: apply(q, w or {}) for n, q in base.parts.items()}; face = base.face; o = L["chin"] * [0, 0, 1]; at = lambda P: np.array([(P - o) @ r, (P - o) @ u]) / h
    def moved(n):   # 目印に近い肌の点が、表情・補正で動いたぶんだけ目印も動かす
        i = np.linalg.norm(face.V - L[n], axis=1).argsort()[:4]; return at(L[n] + (V[face.name][i] - face.V[i]).mean(0))
    nose, mouth, chin = moved("nose"), moved("mouth"), moved("chin"); top = at(L["eye"] * [1, 0, 1])[1] + .75; hd = V[face.name][face.V[:, 2] > L["chin"][2] - .1 * h] - o; lim = max(abs((hd @ r).min()), abs((hd @ r).max())) / h + .05
    T = face.T[(face.V[face.T][:, :, 2] > L["chin"][2] - .1 * h).all(1)]; bridge = at(L["eye"] * [1, 0, 1])[0]   # 顔の部品が体まで続く素体では、頭だけを見る
    s, z = np.arange(-lim, lim, .5 / FINE), np.arange(chin[1] - .05, top, 1 / FINE); O = (o + 6 * h * -f + h * (s[None, :, None] * r + z[:, None, None] * u)).reshape(-1, 3)
    def depth(P): return np.min([Tree(V[n], t).ray(O, f)[0].reshape(len(z), len(s)) for n, t in P if len(t)] or [np.full((len(z), len(s)), np.inf)], 0)
    E = {k: pick(base, EYE, k, face) for k in "LR"}; df, dn, sk = depth(E[far]), depth(E[near]), depth([(face.name, T)])
    seen = {far: (df < sk) & (df <= dn) & (s > bridge), near: (dn < sk) & (dn < df)}
    cand_leak = (df < sk) & (df <= dn) & (s <= bridge)
    leak = int((cand_leak & (df < depth(pick(base, COVER, skip=face)))).any(0).sum()) if cand_leak.any() else 0
    col = {k: np.flatnonzero(q.any(0)) for k, q in seen.items()}; width = {k: len(c) * .5 / FINE if E[k] else None for k, c in col.items()}; solid = np.isfinite(np.minimum(np.minimum(df, dn), sk)); x = np.array([s[q].max() if q.any() else np.nan for q in solid]); fx = np.isfinite(x); X = (lambda q: float(np.interp(q, z[fx], x[fx]))) if fx.any() else (lambda q: float("nan"))
    R = {"奥の目の幅": width[far], "手前の目の幅": width[near], "奥の目÷手前の目": width[far] / width[near] if width[far] is not None and width[near] else None, "奥の目の中心〜鼻": float(s[col[far]].mean() - nose[0]) if len(col[far]) else None,
         "鼻から奥の輪郭": X(nose[1]) - float(nose[0]), "口から奥の輪郭": X(mouth[1]) - float(mouth[0]), "鼻と口の横のずれ": float(nose[0] - mouth[0]), "手前の目のすき間に見える奥の目": leak * .5 / FINE if E[far] else None}
    ye = at(L["eye"] * [1, 0, 1])[1]; ok = abs(yaw) >= 25 and R["鼻から奥の輪郭"] > .02 and np.isfinite(x[(z > chin[1] + .06) & (z < ye + .6)]).all()   # 正面寄りは耳が、真横寄りは鼻と口が輪郭になるので、頬の線としては測らない
    if ok: d, dz, _, _ = _outline(z, x, ye + .6, chin[1] + .06); c, cz, t, tz = _outline(z, x, ye - .12, chin[1] + .06)
    return R | ({"目の横のへこみ": d, "目の横のへこみの高さ": dz - chin[1], "頬〜あごのへこみ": c, "頬〜あごのへこみの高さ": cz - chin[1], "頬〜あごの急な曲がり度": t, "急な曲がりの高さ": tz - chin[1]} if ok else dict.fromkeys(("目の横のへこみ", "目の横のへこみの高さ", "頬〜あごのへこみ", "頬〜あごのへこみの高さ", "頬〜あごの急な曲がり度", "急な曲がりの高さ")))
