# Copyright (c) 2026 Lida
"""回転シート：今の3Dを決まった向きで並べた配置図を描き、清書した絵と重ねて、頭の形を直す。

  draw(素体, 出力png)            配置図（既定は22.5度おきの16方向）と、コマごとのカメラを書いた 出力.json を作る
  refine(素体, 新しい名前, [(清書png, json), …])   絵の輪郭へ寄せる

直し方は2段。どの向きの絵とも矛盾しない差は、立体そのものの差なので素体の形を直す。
それでも残る差は、角度ごとに描き方が違う分なので、AFXF_Design{30,45,60,90}_{L,R}・High25・Low25 の項目に入れる。
項目はカメラの向きで混ざる（film/view.py）。look.angle_fix を 0 にすると、補正なしの形になる。"""
import json
from pathlib import Path
import numpy as np
from ..core.geom import *
from ..core.base import Base, ROOT
RING = [(i * 22.5 if i <= 8 else i * 22.5 - 360, 0.) for i in range(16)]                       # カメラが左右へ回る角度（正で本人の右から見る）と、上下（正で上から）
TILT = [(y, p) for p in (25., -25.) for y in (0., 22.5, 45., 67.5, 90., 135., 180., -45.)]
KEYS = (30, 45, 60, 90)   # 項目の角度。絵の向きがぴったり同じでなくてよい（refine の at が両隣からつなぐ）


def cams(L, views, tall=3.9, drop=0.):
    """頭の枠のカメラ（素体の座標）：中心 o、右 r、上 u、手前 n、縦の長さ h"""
    c, ch = np.asarray(L["head_center"], float), np.asarray(L["chin"], float); o = np.array([c[0], c[1], c[2] * .93 + ch[2] * .07 - drop * (c[2] - ch[2])]); out = []
    for y, p in views:
        a, b = np.radians([y, p]); n = np.array([np.cos(a) * np.cos(b), -np.sin(a) * np.cos(b), np.sin(b)]); r = np.array([np.sin(a), np.cos(a), 0.]); out.append(dict(yaw=y, pitch=p, o=o.tolist(), r=r.tolist(), u=np.cross(n, r).tolist(), n=n.tolist(), h=float((c[2] - ch[2]) * tall)))
    return out


def arms_down(rig, deg=78):
    """配置図の立ち姿：腕だけを、顔にかからないように下ろす → (D, P, root)"""
    n = len(rig.names); D, P = np.tile(np.eye(3), (n, 1, 1, 1)), rig.H[:, None].copy(); root = np.array([[0, 1, 0, 0], [-1, 0, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1.]])
    for sd, g in (("L", -1), ("R", 1)):
        k = rig.i[f"UpperArm.{sd}"]; a = np.radians(deg) * g; R = np.array([[1, 0, 0], [0, np.cos(a), -np.sin(a)], [0, np.sin(a), np.cos(a)]])
        for j in range(n):
            q = j
            while q >= 0 and q != k: q = rig.p[q]
            if q == k: D[j, 0] = R; P[j, 0] = rig.H[k] + R @ (rig.H[j] - rig.H[k])
    return D, P, root


class Shoot:
    """素体の頭を、決まった立ち姿・光で1枚ずつ描く。shoot(カメラ, {項目: 量}, (幅, 高さ)) → 画像。引数は draw と同じ"""
    def __init__(s, name, look="toon", person=None, scene=None):
        from .. import spec as S, stage
        s.st = st = stage.Stage(S.normalize({"character": {"base": name, "hair": {"style": "none"}, "outfit": {"type": "none"}} | ({"body": {"skin": scene["character"]["body"]["skin"]}} if scene else {}) | (person or {})} | ({k: scene[k] for k in ("look", "world") if k in scene} if scene else {})), ".", world=False); s.b = b = st.base; s.L = Base(name).landmarks; s.k = b.landmarks["head_center"][2] / s.L["head_center"][2]
        s.sky = dict(st.sky, clouds=0., stars=0., top="#e8eaee", horizon="#e8eaee", **({"sun_yaw": -20} if not scene else {k: v for k, v in scene.get("world", {}).get("sky", {}).items() if k.startswith("sun_")})); s.look = dict(stage.with_look(look, st.look), bloom=0.); s.pose = arms_down(b.rig)
    def __call__(s, c, keys, size):
        from ..core.render import look_at, ortho
        w = lambda v: np.array([v[1], -v[0], v[2]]); t = w(np.array(c["o"]) * s.k); D, P, root = s.pose; s.st.R.pose(s.b, D, P, 0, root, dict(keys or {})); return s.st.R.frame(look_at(t + 10 * w(c["n"]), t), ortho(c["h"] * s.k, size[0] / size[1], .1, 60.), s.sky, s.look, size, head=t, focus=t, vignette=0.)


def draw(name, out, views=RING, cols=4, px=1024, look="toon", keys=None, person=None, tall=3.9, drop=0., scene=None):
    """keys: {項目: 量} か、カメラ1つを受けてそれを返す関数（角度の補正の「あり」を描くとき）。person: 設計値 character に足す項目（目や肌の色など）。scene: 作品の project.json の中身。書くと、その肌の色・光・輪郭線で描く"""
    from ..core.render import save
    f = Shoot(name, look, person, scene); C = cams(f.L, views, tall, drop); I = [f(c, keys(c) if callable(keys) else keys, (px, px)) for c in C]
    a = np.concatenate([np.concatenate(I[i:i + cols], 1) for i in range(0, len(I), cols)]); out = Path(out); save(str(out), a); out.with_suffix(".json").write_text(json.dumps(dict(base=name, cols=cols, cams=C), ensure_ascii=False, indent=1), "utf8"); return I, C


def read(png, meta, px=1024, line=3.):
    """清書を読み、コマごとに (カメラ, 輪郭までの符号つき距離 px（中が正）)。line: 主線の太さの分だけ内側を肌の縁とみなす"""
    import cv2
    from PIL import Image
    Image.MAX_IMAGE_PIXELS = None; m = json.loads(Path(meta).read_text("utf8")); n, C = m["cols"], m["cams"]; A = np.asarray(Image.open(png).convert("RGB").resize((n * px, -(-len(C) // n) * px), 3)); out = []
    for i, c in enumerate(C):
        a = A[i // n * px:(i // n + 1) * px, i % n * px:(i % n + 1) * px].astype(float); bg = np.median(np.r_[a[6:14, 6:-6].reshape(-1, 3), a[6:300, 6:14].reshape(-1, 3)], 0); q = (np.abs(a - bg).max(2) > 14).astype(np.uint8); k, l, s, _ = cv2.connectedComponentsWithStats(q); q = (l == 1 + s[1:, 4].argmax()).astype(np.uint8); e, _ = cv2.findContours(q, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE); q[:] = 0; cv2.drawContours(q, e, -1, 1, -1); q = cv2.morphologyEx(q, cv2.MORPH_OPEN, np.ones((9, 9), np.uint8))   # まつ毛の先を落とす
        out.append((c, cv2.distanceTransform(q, cv2.DIST_L2, 5) - cv2.distanceTransform(1 - q, cv2.DIST_L2, 5) - line))
    return out


def _flat(P, c, px): d = P - c["o"]; k = px / c["h"]; return np.c_[px / 2 + d @ c["r"] * k, px / 2 - d @ c["u"] * k]


def look(V, T, use, view, px=1024, step=5, far=24.):
    """モデルの輪郭の点と、絵の輪郭までの差。V・T: 頭の肌、use: 使ってよい点（耳や首を除く）→ (点, 向き, 差 m, 画面の位置)"""
    import cv2
    from scipy.spatial import cKDTree
    from scipy.ndimage import gaussian_filter1d
    c, sd = view; q = _flat(V, c, px); m = np.zeros((px, px), np.uint8)
    for t in np.round(q[T] * 16).astype(np.int32): cv2.fillConvexPoly(m, t, 1, 8, 4)
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8)); e, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE); e = max(e, key=len)[:, 0].astype(float); f = np.c_[gaussian_filter1d(e[:, 0], 5, mode="wrap"), gaussian_filter1d(e[:, 1], 5, mode="wrap")]; g = np.roll(f, -3, 0) - np.roll(f, 3, 0); g = np.c_[-g[:, 1], g[:, 0]]; g /= np.maximum(np.linalg.norm(g, axis=1, keepdims=True), 1e-9); inside = m[np.clip(np.round(f[:, 1] + 6 * g[:, 1]), 0, px - 1).astype(int), np.clip(np.round(f[:, 0] + 6 * g[:, 0]), 0, px - 1).astype(int)] > 0; g[inside] *= -1
    N = np.zeros_like(V); w = np.cross(V[T[:, 1]] - V[T[:, 0]], V[T[:, 2]] - V[T[:, 0]]); [np.add.at(N, T[:, i], w) for i in range(3)]; N /= np.maximum(np.linalg.norm(N, axis=1, keepdims=True), 1e-12); k = np.unique(T); k = k[np.abs(N[k] @ c["n"]) < .55]; d, j = cKDTree(q[k]).query(e[::step]); g, e = g[::step], e[::step]; k = k[j]
    y, x = np.clip(np.round(e[:, 1]), 0, px - 1).astype(int), np.clip(np.round(e[:, 0]), 0, px - 1).astype(int); v = sd[y, x]; ok = (d < 7) & use[k] & (np.abs(v) < far) & (e[:, 1] > 4) & (e[:, 1] < px - 6) & (e[:, 0] > 4) & (e[:, 0] < px - 6)
    return V[k[ok]], g[ok, :1] * np.array(c["r"]) - g[ok, 1:] * np.array(c["u"]), v[ok] * c["h"] / px, e[ok]


NA, NE = 48, 26
def _basis(P, c):
    """頭の中心から見た方位と仰角の格子の、重みと番号"""
    d = P - c; a = (np.arctan2(d[:, 1], d[:, 0]) / (2 * np.pi) % 1) * NA; e = np.clip((np.arctan2(d[:, 2], np.hypot(d[:, 0], d[:, 1])) / np.pi + .5) * (NE - 1), 0, NE - 1.001); i, j = np.floor(a).astype(int) % NA, np.floor(e).astype(int); fa, fe = a - np.floor(a), e - j
    return np.stack([i * NE + j, (i + 1) % NA * NE + j, i * NE + j + 1, (i + 1) % NA * NE + j + 1], 1), np.stack([(1 - fa) * (1 - fe), fa * (1 - fe), (1 - fa) * fe, fa * fe], 1)


def field(c, P, N, v, w, smooth=.25, small=.004):
    """差 v を満たす、なめらかなずれの場。隣どうしの差と、ずれの大きさを小さく保つ → fn(点) = ずれ"""
    import scipy.sparse as sp
    from scipy.sparse.linalg import spsolve
    n = NA * NE; I, B = _basis(P, c); m = len(P); r = np.repeat(np.arange(m), 12); col = (I[:, :, None] * 3 + np.arange(3)).reshape(-1); A = sp.csr_matrix(((B[:, :, None] * N[:, None]).reshape(-1), (r, col)), (m, 3 * n)); W = sp.diags(w)
    g = np.arange(n).reshape(NA, NE); el = (np.arange(NE) / (NE - 1) - .5) * np.pi; hk = np.repeat(1 / np.maximum(np.cos(el), .12)[None], NA, 0); pr = [(g, np.roll(g, -1, 0), hk), (g[:, :-1], g[:, 1:], np.ones((NA, NE - 1)))]; a, b, k = (np.concatenate([x[i].ravel() for x in pr]) for i in range(3)); L = sp.csr_matrix((np.r_[k, k], (np.r_[a, b], np.r_[a, b])), (n, n)) - sp.csr_matrix((np.r_[k, k], (np.r_[a, b], np.r_[b, a])), (n, n))
    M = A.T @ W @ A + sp.kron(smooth * (L @ L) + small * sp.eye(n), sp.eye(3)); X = spsolve(M.tocsc(), A.T @ (w * v)).reshape(n, 3); return lambda Q: (lambda i, b: (X[i] * b[..., None]).sum(1))(*_basis(Q, c))


def _mirror(P, N, y0): s = np.array([1, -1, 1.]); return P * s + [0, 2 * y0, 0], N * s


def refine(name, new, sheets, log=print, rounds=5, only_views=False, pitch_keys=False, hold=("mouth", "nose", "chin"), front_w=1., smooth=.25, face_only=False):
    """sheets: [(清書png, 配置の json)]。素体 name の頭を絵へ寄せ、残りを角度の項目にして new に書く。戻り値は向きごとの差（mm、直す前・素体・項目あり）
    hold: 正面から見た位置を留める目印。絵のあご先へ合わせたいときは chin を外す。front_w: 正面に近い絵の重み。smooth: 大きいほど、大きな形だけを直す。face_only: 目から下の、顔の側の線だけに合わせる（髪の下の頭骨は画像生成の想像なので使わない）"""
    b = Base(name); f = b.face; L = b.landmarks; y0 = float(L["chin"][1]); c = np.array([L["head_center"][0] + .012, y0, L["head_center"][2] - .012]); views = [v for s in sheets for v in read(*s) if not v[0].get("skip")]; hw = lambda p: np.clip(sum((p.W[n] for n in p.W if n == "Head" or n == "Jaw" or n.startswith(("Eye.", "Lid", "Brow", "Tongue"))), np.zeros(len(p.V))), 0, 1)
    H = hw(f); d = f.V - c; ear = (np.abs(d[:, 1]) > .55 * np.abs(d[H > .9][:, 1]).max()) & (np.abs(d[:, 0]) < .055) & (d[:, 2] < .03) & (d[:, 2] > -.06); use = (H > .97) & ~ear & ~((d[:, 0] < -.02) & (d[:, 2] < -.055)); T = f.T
    if face_only: use = use & (d[:, 0] > .01) & (f.V[:, 2] < L["eye"][2] + .004)
    rms = lambda V, vs=None: [round(float(np.sqrt(np.mean(look(V, T, use, v)[2] ** 2)) * 1000), 2) for v in (vs or views)]; first = rms(f.V); log("直す前", first)
    # 目・鼻・口・あご先は、正面の絵に合わせてある。輪郭に引かれて動かないように、正面から見た位置を留める
    An = [q.V[:: max(1, len(q.V) // 14)] for n, q in b.parts.items() if hw(q).min() > .97 and np.ptp(q.V[:, 1]) < .06 and q.V[:, 0].min() > c[0]]; An += [V_[np.argsort(np.linalg.norm(V_ - L[k], axis=1))[:10]] for V_ in [f.V] for k in hold]; An = np.concatenate(An)
    def pins(A, w, side=1.): return [(A, np.tile(n, (len(A), 1)).astype(float), (An - A) @ n, np.full(len(A), w * k)) for n, k in ((np.array([0, 1, 0]), side), (np.array([0, 0, 1]), 1.))]
    def gather(V, pick, A):
        Q = pins(A, 4.)
        for i, k in pick.items():
            P, N, v, _ = look(V, T, use, views[i]); s = np.clip(v, -.012, .012); a = np.full(len(v), k); P2, N2 = _mirror(P, N, y0); Q += [(P, N, s, a), (P2, N2, s, a)]
        return [np.concatenate(x) for x in zip(*Q)]
    front = {i: (front_w if abs(v[0]["yaw"]) < 8 else 1. if abs(v[0]["yaw"]) <= 95 else .5) for i, v in enumerate(views) if abs(v[0]["pitch"]) < 1}; V = f.V.copy(); steps = []
    if not only_views:
        A = An.copy()
        for _ in range(rounds): g = field(c, *gather(V, front, A), smooth=smooth); steps.append(g); V = V + g(V) * H[:, None]; A = A + g(A)
        def go(P, p, r):
            h = hw(p)[:, None]
            for g in steps: P = P + g(P) * h
            return P
        b.warp(go); L2 = {k: np.asarray(v, float) for k, v in L.items()}
        for k in L2:
            for g in steps: L2[k] = L2[k] + g(L2[k][None])[0]
        b.landmarks = L2; log("素体　", rms(b.face.V))
    # 残りを角度の項目へ。左右は同じ形を写して作る
    An = An if only_views else A; V0 = b.face.V.copy(); s2 = np.array([1, -1, 1.]); by = {}
    def solve(pick, n=3):
        V, G, A = V0.copy(), [], An.copy()
        for _ in range(n):
            Q = pins(A, 1.5, .3)
            for i, k, fl in pick:
                P, N, v, _ = look(V if not fl else V * s2 + [0, 2 * y0, 0], T if not fl else T[:, ::-1], use, views[i]); P, N = (P, N) if not fl else _mirror(P, N, y0); Q.append((P, N, np.clip(v, -.012, .012), np.full(len(v), k)))
            g = field(c, *[np.concatenate(x) for x in zip(*Q)], small=.012); G.append(g); V = V + g(V) * H[:, None]; A = A + g(A)
        return G
    for i, (cm, _) in enumerate(views):
        if abs(cm["pitch"]) < 1 and 8 < abs(cm["yaw"]) < 95: a = next((k for k in by if abs(k - abs(cm["yaw"])) < 9), abs(cm["yaw"])); by.setdefault(a, []).append((i, 1., cm["yaw"] < 0))      # 正の角度＝本人の右から。右の形を作り、左はその鏡
    F = {a: solve(p) for a, p in by.items()}; ang = np.array(sorted(F)); tilt = {n: [(i, 1., False) for i, (cm, _) in enumerate(views) if cm["pitch"] * s > 1 and abs(cm["yaw"]) < 50] for n, s in (("AFXF_High25", 1), ("AFXF_Low25", -1)) if pitch_keys}
    def run(G, P, h):
        q = P
        for g in G: q = q + g(q) * h
        return q - P
    def at(k, P, h):
        """項目の角度 k の量。絵の実際の向きは指定とずれるので、両隣の向きの結果をつなぐ（正面は0）"""
        i = int(np.searchsorted(ang, k)); hi = ang[min(i, len(ang) - 1)]; lo = ang[i - 1] if i > 0 else 0.; t = 1. if hi <= lo or k >= hi else (k - lo) / (hi - lo); r = t * run(F[hi], P, h); return r if lo == 0 or t == 1 else r + (1 - t) * run(F[lo], P, h)
    for p in b.parts.values():
        h = hw(p)[:, None]
        if h.max() < .01 or not len(ang): continue
        for k in KEYS:
            p.keys[f"AFXF_Design{k}_R"] = at(k, p.V, h); p.keys[f"AFXF_Design{k}_L"] = at(k, p.V * s2 + [0, 2 * y0, 0], h) * s2
        for n, pk in tilt.items():
            if pk: p.keys[n] = run(F[n] if n in F else F.setdefault(n, solve(pk)), p.V, h)
    from ..film.view import weights
    fixed = []
    for v in views:
        w = {k: float(x[0]) for k, x in weights(-v[0]["yaw"], v[0]["pitch"]).items() if k in b.face.keys}; fixed.append(rms(b.face.V + sum((k * b.face.keys[n] for n, k in w.items()), np.zeros_like(V0)), [v])[0])
    log("項目　", fixed); b.store(name, new); return dict(views=[(v[0]["yaw"], v[0]["pitch"]) for v in views], before=first, base=rms(b.face.V), fixed=fixed)
