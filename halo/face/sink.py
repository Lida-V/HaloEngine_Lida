# Copyright (c) 2026 Lida
"""貼り物の検査。見えるはずの部品が、奥の部品の中へ沈んでいる画素（光線）を数える。
  sunk(base, 混ぜ方, 手前, 奥) → (沈んだ画素, 本来見える画素, いちばん深い所 mm)
手前・奥は、役割の名前か材質名の頭（組でもよい）。手前の部品が奥の部品より LIMIT 以内だけ後ろにあれば「沈んだ」、もっと後ろなら「もともと隠れている」とみなす"""
import numpy as np
from ..core.geom import Tree
from .gaze import is_, kind
LIMIT, PX, VIEWS = .0025, .0004, ((0, 0), (20, 0), (-20, 0), (45, 0), (0, 20), (0, -20))
CHIP_MM2, POKE_MM2 = 1.6, 1.6              # 欠けた歯・壁に近い歯の不合格基準 mm²（px=0.0004 で 10px、px=0.0003 で 18px 相当）
SLIT_MM = 1.0                              # 開きの平均の高さがこれより細い口は、口の線（約1mm）に区切られて見える
OPEN_MIN_MM2, OPEN_PER_JAW_MM2 = 1.6, 80.0 # expect_open 時の最低開口面積 mm²（正常最小 288.9/jaw、影の代理遮蔽最大 33.4/jaw）


def _hidden_names(b): return set(getattr(b, "helpers", ()) or ())
def _is_visible(m): return getattr(m, "visible", True) is not False
def _deform(p, mix): return p.V + sum((v * p.keys[k] for k, v in mix.items() if k in p.keys), 0 * p.V)


def _visible_tris(p):
    """非表示材質（visible=False）の面を除いた三角と役割配列を返す"""
    mat = p.mat if p.mat is not None else np.zeros(len(p.T), int)
    vis = np.array([_is_visible(m) for m in p.mats], dtype=bool)
    kinds = np.array([kind(m) for m in p.mats])
    keep = vis[mat]
    return (p.T, kinds[mat]) if keep.all() else (p.T[keep], kinds[mat[keep]])


def _view_basis(yaw, pitch):
    """視線基底 (d: カメラ方向, s: 水平, w: 上)。pitch < 0 で d.z < 0（カメラが下）、光線方向 -d は +Z 向き（見上げ）"""
    t, u = np.radians(yaw), np.radians(pitch)
    d = np.array([np.cos(t) * np.cos(u), np.sin(t) * np.cos(u), np.sin(u)])
    s = np.array([-np.sin(t), np.cos(t), 0.])
    return d, s, np.cross(d, s)


def sunk(b, mix, front, back, side="L", views=VIEWS, px=PX):
    P = getattr(b, "parts", b); helpers = _hidden_names(b)
    has = lambda p, n: [i for i, m in enumerate(p.mats) if _is_visible(m) and is_(m, n if isinstance(n, tuple) else (n,))]
    def tree(n, sided):
        L = []
        for k, p in P.items():
            if k in helpers or (sided and k.endswith((".L", ".R")) and not k.endswith("." + side)): continue
            idx = has(p, n)
            if not idx: continue
            mat = p.mat if p.mat is not None else np.zeros(len(p.T), int)
            t = p.T[np.isin(mat, idx)]
            if len(t): L.append((_deform(p, mix), t))
        if not L: return None, None
        o = np.cumsum([0] + [len(v) for v, _ in L])
        return Tree(np.concatenate([v for v, _ in L]), np.concatenate([t + a for (_, t), a in zip(L, o)])), np.concatenate([v[np.unique(t)] for v, t in L])
    (a, X), (c, _) = tree(front, True), tree(back, True)
    if a is None or c is None: return 0, 0, 0.
    mid, r = (X.min(0) + X.max(0)) / 2, np.ptp(X, axis=0).max() * .6; bad = see = 0; deep = 0.
    for yaw, pitch in views:
        d, s, v = _view_basis(yaw, pitch); g = np.arange(-r, r, px); m, n = np.meshgrid(g, g); O = (mid + d * .3 + m[..., None] * s + n[..., None] * v).reshape(-1, 3); D = np.broadcast_to(-d, O.shape); x = a.ray(O, D)[0]; j = np.isfinite(x); y = c.ray(O[j], D[j])[0]; e = x[j] - y; k = (e > 1e-7) & (e < LIMIT); bad += int(k.sum()); see += int((e < LIMIT).sum()); deep = max(deep, float(e[k].max(initial=0)))
    return bad, see, round(deep * 1000, 2)


def _low_ok(e, top, inn, near):
    """下の歯の塊 e が、正しい見え方か：下の縁の半分以上が唇に接していて、口の開きの下から6割より上へは出ていない。口の端の細い所（開きがいちばん高い所の半分に満たない列）は、歯が開きいっぱいに見えるのが自然なので、高さは問わない"""
    if (e & top).any(): return True      # 上の歯とつながった塊は、上の歯の側で数える
    n = np.arange(e.shape[0])[:, None]; c = np.flatnonzero(e.any(0)); lo = np.where(e, n, e.shape[0])[:, c].min(0); hi = np.where(e, n, -1)[:, c].max(0); a = np.where(inn, n, e.shape[0])[:, c].min(0); b = np.where(inn, n, -1)[:, c].max(0)
    tall = (b - a + 1) >= .5 * inn.sum(0).max(); return near[lo, c].mean() >= .5 and (not tall.any() or np.median(((hi - a) / np.maximum(b - a, 1))[tall]) <= .6)


def _mouth_one(scene_tree, teeth_tree, V, T, K, J, te, up, mid, r, yaw, pitch, px, jaw_eff, expect_open):
    from scipy.ndimage import binary_dilation, label      # 下の歯の塊が唇に接しているかを見る
    px_mm2 = (px * 1000.) ** 2
    d, s, w = _view_basis(yaw, pitch); g = np.arange(-r, r, px); m, n = np.meshgrid(g, g)
    O = (mid + d * .3 + m[..., None] * s + n[..., None] * w).reshape(-1, 3); D = np.broadcast_to(-d, O.shape)
    x, f = scene_tree.ray(O, D); ok = np.isfinite(x); k = np.where(ok, K[f], "")
    inn = np.isin(k, ("oral", "teeth", "tongue")).reshape(m.shape); tooth = (k == "teeth").reshape(m.shape)
    a, c = label(tooth, np.ones((3, 3))); W = np.flatnonzero(inn.any(0)); wide = np.ptp(W) + 1 if len(W) else 1; chips = low_bits = 0; top = np.zeros(len(O), bool); top[ok] = J[f[ok]] == up; top = top.reshape(m.shape); near = binary_dilation(~inn, iterations=2)      # 下の歯は、奥歯だけが下唇に沿って離れて見えるのが正しい形（docs/参考/顔ツール/歯の作り方.png）。唇から離れて浮いた塊と、上の歯より上まで出た塊は、欠けた歯と数える
    main = 1 + int(np.argmax([(a[top & tooth] == i).sum() for i in range(1, c + 1)])) if (top & tooth).any() else 0      # 上の歯の、いちばん大きい塊
    from .oral import STEP, step
    broken = [j for j in np.unique(J[te]) if step(V[np.unique(T[te[J[te] == j]])], j == up) > STEP]; whole = not broken      # 上下の歯列に欠けが無いか。無ければ、いちばん大きい塊は、唇から一部がのぞいているだけ
    slit = inn.sum() * px * 1000. < SLIT_MM * wide; part = label(inn)[0] if slit else None
    for i in range(1, c + 1):
        e = a == i; full = np.ptp(np.flatnonzero((part == part[e][0]).any(0))) + 1 if slit else wide      # 開き始めの細い口は、口の線がすき間を区切るので、区切られた1つの中で比べる
        h = np.flatnonzero(e.any(0))
        if np.ptp(h) + 1 < .35 * full and (i != main or not whole): q = _low_ok(e, top, inn, near); chips += int((e & (top | ~q)).sum()); low_bits += int((e & ~top & q).sum())
    if broken: chips = max(chips, int((ok & (k == "teeth") & np.isin(J[f], broken)).sum()))      # 歯列そのものが壊れていれば、見えている分は全部、欠けた歯
    y = teeth_tree.ray(O, D)[0]
    open_px = int(inn.sum()); upper_px = int(((k == "teeth") & (J[f] == up)).sum()); lower_px = int(((k == "teeth") & (J[f] != up)).sum()); poke_px = int(((k == "oral") & (y < x + .0015)).sum())
    open_mm2 = open_px * px_mm2; chips_mm2 = chips * px_mm2; poke_mm2 = poke_px * px_mm2
    want_open = (jaw_eff > .05 and abs(yaw) <= 60.) if expect_open is None else bool(expect_open)
    min_mm2 = max(OPEN_MIN_MM2, OPEN_PER_JAW_MM2 * jaw_eff) if jaw_eff > .05 else OPEN_MIN_MM2
    if want_open and open_px == 0: measured, reason = False, "mouth_not_visible"
    elif want_open and open_mm2 < min_mm2: measured, reason = False, f"mouth_occluded({open_mm2:.1f}<{min_mm2:.1f}mm2)"
    else: measured, reason = True, None
    return dict(open=open_px, upper=upper_px, lower=lower_px, chips=chips, poke=poke_px,
                measured=measured, reason=reason, px=float(px), pixel_mm2=round(px_mm2, 6),
                open_mm2=round(open_mm2, 3), teeth_mm2=round((upper_px + lower_px) * px_mm2, 3),
                chips_mm2=round(chips_mm2, 3), lower_bits_mm2=round(low_bits * px_mm2, 3), poke_mm2=round(poke_mm2, 3), yaw=float(yaw), pitch=float(pitch))


def mouth_failed(r, chip_mm2=CHIP_MM2, poke_mm2=POKE_MM2):
    """未計測・欠けた歯・壁に近い歯のどれかに当たれば True（未計測を合格扱いしない）"""
    return (not r.get("measured", True)) or r["chips_mm2"] >= chip_mm2 - 1e-9 or r["poke_mm2"] >= poke_mm2 - 1e-9


def mouth(b, mix, yaw=None, pitch=0, px=.0003, *, views=None, expect_open=None):
    """開いた口の見え方。口のまわりの光線で {"open": 口の中が見える画素, "upper"・"lower": 上・下の歯,
    "chips": 上の歯の見えている塊のうち、口の開きの幅の 35% に満たない物の画素（欠けて見える。上の歯列に欠けが無ければ、いちばん大きい上の歯の塊は、唇から一部がのぞいているだけなので数えない）, "lower_bits_mm2": 下の歯の同じ物（不合格にはしない）,
    "poke": 口の壁のすぐ裏 1.5mm に歯がある画素, "measured": 計測できたか, "reason": 未計測の理由, ...}。
    views=[(yaw, pitch), ...] を渡すと Tree を1回だけ作って list[dict] を返す。"""
    multi = views is not None
    if multi:
        VLIST = [(float(v[0]), float(v[1])) if isinstance(v, (tuple, list, np.ndarray)) else (float(v), float(pitch)) for v in views]
    else:
        if yaw is None: raise ValueError("yaw か views を指定してください")
        VLIST = [(float(yaw), float(pitch))]
    P = getattr(b, "parts", b); helpers = _hidden_names(b); L = []
    for nm, p in P.items():
        if nm in helpers: continue
        t_vis, k_vis = _visible_tris(p)
        if len(t_vis): L.append((_deform(p, mix), t_vis, k_vis))
    px_mm2 = (px * 1000.) ** 2
    if not L:
        empty = lambda y, pt: dict(open=0, upper=0, lower=0, chips=0, poke=0, measured=False, reason="no_visible_parts", px=float(px), pixel_mm2=round(px_mm2, 6), open_mm2=0., teeth_mm2=0., chips_mm2=0., poke_mm2=0., yaw=float(y), pitch=float(pt))
        return [empty(y, pt) for y, pt in VLIST] if multi else empty(*VLIST[0])
    o = np.cumsum([0] + [len(v) for v, _, _ in L])
    V, T, K = np.concatenate([v for v, _, _ in L]), np.concatenate([t + a for (_, t, _), a in zip(L, o)]), np.concatenate([k for _, _, k in L])
    J = np.concatenate([np.full(len(t), i) for i, (_, t, _) in enumerate(L)])
    te = np.flatnonzero(K == "teeth")
    if len(te) == 0:
        empty = lambda y, pt: dict(open=0, upper=0, lower=0, chips=0, poke=0, measured=False, reason="no_teeth", px=float(px), pixel_mm2=round(px_mm2, 6), open_mm2=0., teeth_mm2=0., chips_mm2=0., poke_mm2=0., yaw=float(y), pitch=float(pt))
        return [empty(y, pt) for y, pt in VLIST] if multi else empty(*VLIST[0])
    q = {j: V[T[te[J[te] == j]]].mean((0, 1))[2] for j in np.unique(J[te])}; up = max(q, key=q.get)
    X = V[np.unique(T[te])]; mid = np.array([X[:, 0].max(), 0, X[:, 2].mean()]); r = np.ptp(X[:, 1]) * .9
    jaw = max(float(mix.get("jawOpen", 0.)), 0.); jaw_eff = max(0., jaw * (1. - min(1., max(float(mix.get("mouthClose", 0.)), float(mix.get("AFXF_Seal", 0.)) / max(jaw, 1e-6), 0.))))      # 唇を閉じる動き（AFXF_Seal）は、あごの開きに対する割合で効く
    scene_tree, teeth_tree = Tree(V, T), Tree(V, T[te])
    res = [_mouth_one(scene_tree, teeth_tree, V, T, K, J, te, up, mid, r, y, pt, px, jaw_eff, expect_open) for y, pt in VLIST]
    return res if multi else res[0]
