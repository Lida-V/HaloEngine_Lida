# Copyright (c) 2026 Lida
"""作った顔の検査。表情ごとに、面の裏返り・口の中の突き抜け・閉じた目のすき間を数える。"""
import json
import numpy as np
from ..core.geom import ROOT, Tree, unit
from .gaze import kind
from .view import MIX, body_only, mixes as mixes_of
INNER = ("oral", "teeth", "tongue")


def posed(b, mix):
    out = {}
    for n, p in b.parts.items():
        v = p.V.copy()
        for k, w in mix.items():
            if k in p.keys: v += w * p.keys[k]
        out[n] = v
    return out


def nrm(V, T): return np.cross(V[T[:, 1]] - V[T[:, 0]], V[T[:, 2]] - V[T[:, 0]])


def flips(b, ref, mixes=None):
    """元の素体の同じ表情と、面の向きが逆になった面の数 {表情: {部品: 数}}。元の素体で 0.05 mm²・幅 0.3 mm に満たない細片は数えない"""
    from ..quality import mesh, pose
    other = {n: p for n, p in b.parts.items() if n not in ref.parts or not np.array_equal(ref.parts[n].T, p.T)}; topo = mesh.check_mesh(other, None, symmetric=())[1] if other else {}
    r = {}
    for k, m in (mixes or mixes_of(b)).items():
        A, B = posed(ref, m), posed(b, m); c = {}
        for n in b.parts:
            if body_only(b, n) or n != b.face.name and kind(b.parts[n].mats[0]) in ("brow", "socket"): continue   # 眉は置き直す物、目の奥の壁は見えない
            T = b.parts[n].T
            if n in other:   # 作り直した部品は、面の並びが元の素体と違う。自分の休止の形と比べる
                bad, _ = pose.turned(topo[n], topo[n].N, B[n])
                if bad.any(): c[n] = int(bad.sum())
                continue
            a, q = nrm(A[n], T), nrm(B[n], T); la, lq = np.linalg.norm(a, axis=1), np.linalg.norm(q, axis=1); e = np.max([np.linalg.norm(A[n][T[:, i]] - A[n][T[:, (i + 1) % 3]], axis=1) for i in range(3)], 0); bad = ((a * q).sum(1) < 0) & (la > 1e-7) & (la / np.maximum(e, 1e-9) > 3e-4)
            if bad.any(): c[n] = int(bad.sum())
        r[k] = c
    return r


def pokes(b, mixes=None):
    """歯・舌・口の壁の点のうち、唇の縁から 1.5mm より外で、肌より前へ出た数。
    顔の部品内にある場合（elyse等）と、別部品（std_full等）の両方に対応する。"""
    from scipy.spatial import cKDTree
    p = b.face; FACE = p.name; ks = [kind(m) for m in p.mats]
    oral_ids = [i for i, x in enumerate(ks) if x == "oral"]
    inner_ids = [i for i, x in enumerate(ks) if x in INNER]
    skin_ids = [i for i, x in enumerate(ks) if x in ("skin", "skin_plain")]
    if not oral_ids or not skin_ids:
        return {k: 0 for k in (mixes or mixes_of(b))}
    oral = np.isin(p.mat, oral_ids); inner = np.isin(p.mat, inner_ids); skin = np.isin(p.mat, skin_ids)
    w = p.weld; rim = np.intersect1d(w[p.T[oral]], w[p.T[skin]])
    if not len(rim):
        return {k: 0 for k in (mixes or mixes_of(b))}
    rim = np.flatnonzero(np.isin(w, rim)); rim = rim[np.unique(w[rim], return_index=True)[1]]
    iv = np.unique(p.T[inner]) if inner.any() else np.zeros(0, int)
    ext_parts = [n for n, pt in b.parts.items() if n != FACE and any(kind(m) in INNER for m in pt.mats)]
    # 唇より前とみなすしきい値（目の高さ・あご先・口の位置から相対計算）
    mouth_x = float(b.landmarks["mouth"][0]) if "mouth" in b.landmarks else float(p.V[rim, 0].mean())
    eye_z = float(b.landmarks["eye"][2]) if "eye" in b.landmarks else float(p.V[:, 2].max())
    chin_z = float(b.landmarks["chin"][2]) if "chin" in b.landmarks else float(p.V[:, 2].min())
    x_min = mouth_x - 0.55 * max(eye_z - chin_z, 0.04)
    r = {}
    for k, m in (mixes or mixes_of(b)).items():
        V = posed(b, m); f = V[FACE]; q = f[rim]; e = np.linspace(q[:, 1].min(), q[:, 1].max(), 25); g = np.abs(q[:, 1][None] - e[:, None]) <= np.maximum(np.sort(np.abs(q[:, 1][None] - e[:, None]), 1)[:, 3:4], 1e-6); hi, lo = np.where(g, q[:, 2], -np.inf).max(1), np.where(g, q[:, 2], np.inf).min(1)   # 開きの上下の縁。三日月形の口でも、輪郭がねじれない
        t = Tree(f, p.T[skin])
        pts = ([f[iv]] if len(iv) else []) + [V[n] for n in ext_parts]
        if not pts: r[k] = 0; continue
        X = np.vstack(pts)
        d, _ = t.ray(X + [1e-5, 0, 0], [1., 0, 0])
        out = ~np.isfinite(d) & (X[:, 0] > x_min) & ~((X[:, 1] > e[0]) & (X[:, 1] < e[-1]) & (X[:, 2] < np.interp(X[:, 1], e, hi)) & (X[:, 2] > np.interp(X[:, 1], e, lo))) & (cKDTree(q[:, 1:]).query(X[:, 1:])[0] > .0015)
        r[k] = int(out.sum())
    return r


def blink_gap(b, yaws=(0, 35, -35), mix=None):
    """目を閉じたとき、まぶた・まつ毛より手前に見える眼球の点の数（0.4mm 格子の光線）"""
    V = posed(b, mix or MIX["まばたき"]); r = {}; at = lambda g, *k: [n for n, p in b.parts.items() if n != b.face.name and kind(p.mats[0]) in k and p.V[:, 1].mean() * g > 0]
    for yaw in yaws:
        a = np.radians(yaw); f = np.array([np.cos(a), np.sin(a), 0]); s = np.array([-np.sin(a), np.cos(a), 0]); n = 0
        for g in (1, -1):
            e = b.landmarks["eye"] * [1, g, 1]; u, z = np.meshgrid(np.arange(-.026, .026, .0004), np.arange(-.02, .02, .0004)); O = e + f * .2 + u[..., None] * s + z[..., None] * [0, 0, 1.]; lid = [b.face.name, *at(g, "lash")]; d = np.min([Tree(V[x], b.parts[x].T).ray(O, -f)[0] for x in lid], 0); k = np.min([Tree(V[x], b.parts[x].T).ray(O, -f)[0] for x in at(g, "sclera", "iris")], 0); n += int((k < d - 1e-5).sum())
        r[yaw] = n
    return r


JAW_LIMIT = dict(ratio=.40, back=.45, upper_mm=.3, under=(.02, .16), ahead=.06)      # あご先の下がり÷開き、あご先の後退÷開き、上の歯の動き、回転の中心が耳の穴より下（頭の高さに対する比の範囲）、前後のずれ（同）


def jaw(b, ear=None):
    """「あ」（jawOpen 1）の、あごの動き。b: Base か、parts・face・landmarks を持つ物。ear: 本人の左の耳の位置（素体の head.npz にあれば読む）。
    回転の中心は、下の歯（あごに固く付く物）の動きから逆算する。ng に外れた項目の名前が入る"""
    L = {k: np.asarray(v, float) for k, v in b.landmarks.items() if np.ndim(v) == 1}; f = b.face; V, D = f.V, f.keys["jawOpen"]; mo, ch = L["mouth"], L["chin"]; J = JAW_LIMIT; unit = L["eye"][2] - ch[2]; mid = np.abs(V[:, 1]) < .017 * unit
    c = np.flatnonzero(mid & (V[:, 0] > mo[0] - .13 * unit) & (np.abs(V[:, 2] - mo[2]) < .14 * unit)); lo, up = c[D[c, 2].argmin()], c[D[c, 2].argmax()]; op = float(D[up, 2] - D[lo, 2])
    k = np.flatnonzero(mid & (np.linalg.norm(V - ch, axis=1) < .13 * unit) & (V[:, 2] < ch[2] + .05 * unit)); d = D[k][D[k, 2].argmin()]; r = dict(open_mm=round(op * 1000, 1), chin_down_mm=round(-float(d[2]) * 1000, 1), chin_back_mm=round(-float(d[0]) * 1000, 1), ratio=round(-float(d[2]) / max(op, 1e-6), 2), back=round(-float(d[0]) / max(op, 1e-6), 2)); ng = [n for n in ("ratio", "back") if r[n] > J[n]]
    p = {n.lower(): q for n, q in b.parts.items() if "teeth" in n.lower()}; u, l = (next((q for n, q in p.items() if s in n), None) for s in ("upper", "lower"))
    if u is not None: r["upper_teeth_mm"] = round(float(np.abs(u.keys["jawOpen"]).max()) * 1000, 2) if "jawOpen" in u.keys else 0.; ng += ["upper_teeth_mm"] * (r["upper_teeth_mm"] > J["upper_mm"])
    if l is not None and "jawOpen" in l.keys:
        P = l.V[:, [0, 2]]; E = l.keys["jawOpen"][:, [0, 2]]; A = np.zeros((2 * len(P), 4)); A[::2, 0], A[::2, 1], A[::2, 2] = P[:, 0], -P[:, 1], 1; A[1::2, 0], A[1::2, 1], A[1::2, 3] = P[:, 1], P[:, 0], 1; x = np.linalg.lstsq(A, (P + E).ravel(), rcond=None)[0]; M = np.array([[1 - x[0], x[1]], [-x[1], 1 - x[0]]])
        th = float(np.arctan2(x[1], x[0])); r["turn_deg"] = round(float(abs(np.degrees(th))), 1)
        if abs(th) > .01:
            o = np.linalg.solve(M, x[2:]); r["center_mm"] = np.round(o * 1000, 1).tolist()
            if ear is None and hasattr(b, "info"):
                ear = L.get("ear"); f = ROOT / "assets/base" / b.info["name"] / "head.npz"; ear = json.loads(str(np.load(f)["marks"])).get("ear_L") if ear is None and f.is_file() else ear
            if ear is not None: e = np.asarray(ear, float); H = 2.6 * unit; q = (e[2] - o[1]) / H, (o[0] - e[0]) / H; s = np.array([e[0], e[2]]) - o; r["below_ear_mm"], r["ahead_of_ear_mm"] = round((e[2] - o[1]) * 1000, 1), round((o[0] - e[0]) * 1000, 1); r["joint_forward_mm"] = round(float((np.cos(th) * s[0] - np.sin(th) * s[1] - s[0]) * 1000), 1); ng += ["center"] if not J["under"][0] <= q[0] <= J["under"][1] or abs(q[1]) > J["ahead"] else []
        else: ng.append("turn_deg")
    r["ng"] = ng; return r
