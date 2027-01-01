# Copyright (c) 2026 Lida
"""設定画の法線の絵から、面の起伏を直接起こす（form.json の "relief"）。

筆で盛る・削るを推測で決めずに、絵の面の傾きと、今の体の面の傾きの差を積み上げて、体の前後（カメラの向き）の量にする。
輪郭まで変えないよう、箱（box）の縁では動かない。絵と体の比率が違う所は shift でずらして合わせる。

{"relief": {"sheet": "body8", "view": 4, "box": [-11, 11, 115, 129], ...}}
  sheet  作品の design/ のシート（<名前>.json と <名前>_normal.png）      view  何コマ目か
  cam    [中心の左右 m, 中心の高さ m, コマの高さ m]（halo.see の Board.panel が返す o と h。今の体に合わせた値を書いて固定する）
  box    [左, 右, 下, 上] cm。左右はカメラから見て右が＋、上下は床から
  shift  [右, 上] cm。絵のどれだけずれた所を読むか      feather  縁から何 cm かけて効き始めるか（既定 1.5。[左右, 上下] で別々にも書ける）
  max    動かす量の上限 mm（既定 8）      gain  効き（既定 1）      sym  左右を平均して対称にする（正面・真後ろだけ。既定 true）
  color  色分けの絵（<名前>_parts.png）で読んでよい色の一覧（["#ff8000"] など）。服や髪の縁の凹凸を写さない      boost  絵の起伏を何倍に強めて写すか（既定 1）
  detail 何 cm より細かい起伏だけを写すか（既定 5。広い形は輪郭と断面で決めた物を残す。0 で全部）      times  くり返す回数（既定 3）
  mirror true なら、箱を左右に鏡写しにした所も読み、2つを平均した同じ形を両側へ付ける（正面・真後ろの脚など）
  blur   絵を何 mm ぼかして読むか（既定 2.5。細かい汚れを拾わない）      bones  動かす骨の名前の先頭（既定は頭・手・足以外の全部）
"""
import json
from pathlib import Path
import numpy as np

STEP = .0015
KEYS = {"sheet", "view", "cam", "box", "shift", "feather", "max", "gain", "sym", "blur", "bones", "mirror", "detail", "times", "color", "boost"}


def axes(yaw):
    y = np.radians(yaw); return np.array([np.sin(y), np.cos(y), 0.]), np.array([np.cos(y), -np.sin(y), 0.])


def step_key(q):
    """Stable key for baked_steps.npz lookup."""
    import hashlib
    return "emboss_" + hashlib.sha256(json.dumps(q, sort_keys=True, ensure_ascii=False).encode("utf-8")).hexdigest()[:12] + "_"


def read(folder, q):
    """絵の法線 → 箱の格子の上の傾き (右へ, 上へ)。格子は [上下, 左右]"""
    f = Path(folder) / "design" / q["sheet"]
    if not f.with_suffix(".json").is_file():
        bp = Path(folder) / "baked_steps.npz"
        if bp.is_file():
            pfx = step_key(q)
            with np.load(bp, allow_pickle=False) as z:
                if pfx + "R" in z.files:
                    return (
                        z[pfx + "R"].astype(np.float64),
                        z[pfx + "U"].astype(np.float64),
                        z[pfx + "gr"].astype(np.float64),
                        z[pfx + "gu"].astype(np.float64),
                        float(z[pfx + "yaw"].item()),
                        z[pfx + "on"].astype(np.float64),
                    )
    import cv2
    from .. import maps
    meta = json.loads(f.with_suffix(".json").read_text("utf8")); a = maps.load(f.with_suffix(".png"), "normal"); i = q["view"]
    x0, y0, x1, y1 = maps.box(meta, i, a.shape[1], a.shape[0]); a = a[y0:y1, x0:x1].astype(np.float32); H, W = a.shape[:2]; cr, cu, h = q["cam"]; k = h / H; l, r, lo, hi = (v / 100 for v in q["box"]); dr, du = (v / 100 for v in q.get("shift", (0, 0)))
    R, U = np.arange(l, r + STEP / 2, STEP), np.arange(lo, hi + STEP / 2, STEP); s = max(q.get("blur", 2.5) / 1000 / k, .6); bg = np.median(a[:max(4, H // 50)].reshape(-1, 3), 0) - 127.5; a[..., :2] -= bg[:2] if np.abs(bg[:2]).max() < 24 else 0; a = cv2.GaussianBlur(a, (0, 0), s)
    X, Y = np.meshgrid((R + dr - cr) / k + W / 2 - .5, H / 2 - .5 - (U + du - cu) / k); n = cv2.remap(a, X.astype(np.float32), Y.astype(np.float32), cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE) / 127.5 - 1; n /= np.linalg.norm(n, axis=2, keepdims=True) + 1e-9; z = np.maximum(n[..., 2], .3)
    on = np.ones(z.shape)
    if "color" in q:
        from scipy.ndimage import distance_transform_edt
        c = maps.load(f.with_suffix(".png"), "parts"); x0, y0, x1, y1 = maps.box(meta, i, c.shape[1], c.shape[0]); c = c[y0:y1, x0:x1].astype(int); e = (x1 - x0) / W; m = np.min([np.abs(c - [int(v[j:j + 2], 16) for j in (1, 3, 5)]).max(2) for v in q["color"]], 0) < 60; m = cv2.remap(m.astype(np.uint8), (X * e).astype(np.float32), (Y * e).astype(np.float32), cv2.INTER_NEAREST) > 0; on = np.clip(distance_transform_edt(np.pad(m, 1, constant_values=True))[1:-1, 1:-1] * STEP / .008 - .5, 0, 1)      # 色の境から4mmは読まず、12mmで効ききる
    b = q.get("boost", 1.); return R, U, -n[..., 0] / z * b, -n[..., 1] / z * b, meta["cams"][i]["yaw"], on


def solver(shape):
    """格子の傾き (右へ, 上へ) を積み上げて高さにする関数（縁は0）"""
    from scipy.sparse import diags, kron, identity
    from scipy.sparse.linalg import splu
    m, n = shape; L = lambda k: diags([1, -2, 1], [-1, 0, 1], (k, k)); lu = splu((kron(identity(m - 2), L(n - 2)) + kron(L(m - 2), identity(n - 2))).tocsc())

    def solve(er, eu):
        d = np.zeros((m, n)); d[:, 1:-1] += (er[:, 2:] - er[:, :-2]) / 2; d[1:-1] += (eu[2:] - eu[:-2]) / 2
        h = np.zeros((m, n)); h[1:-1, 1:-1] = lu.solve((d[1:-1, 1:-1] * STEP).ravel()).reshape(m - 2, n - 2); return h
    return solve


def field(p, folder, q):
    """箱の格子の上の、動かす量 m（カメラへ向かって＋）と、体の面の位置。光線は1回だけ当て、くり返しは格子の上で行う"""
    from scipy.ndimage import gaussian_filter as blur
    from ..core.geom import Tree
    R, U, gr, gu, yaw, on = read(folder, q); r, n = axes(yaw); Rg, Ug = np.meshgrid(R, U); o = Rg.ravel()[:, None] * r + Ug.ravel()[:, None] * [0, 0, 1.] + n * 1.; t = Tree(p.V, p.T).ray(o, np.tile(-n, (len(o), 1)) + 0., 2.)[0].reshape(Rg.shape); hit = t < 1.4; X = np.where(hit, 1 - t, 0.)
    if q.get("sym", True) and abs(R[0] + R[-1]) < STEP and yaw % 180 == 0: gr, gu, on = (gr - gr[:, ::-1]) / 2, (gu + gu[:, ::-1]) / 2, np.minimum(on, on[:, ::-1])
    f = q.get("feather", 1.5); f = [v / 100 for v in (f if isinstance(f, (list, tuple)) else (f, f))]; e = lambda v, f: np.clip(np.minimum(v - v[0], v[-1] - v) / f, 0, 1); ramp = lambda v: v * v * (3 - 2 * v)
    s = q.get("blur", 2.5) / 1000 / STEP; inside = np.maximum(blur(hit.astype(float), s), 1e-3); slope = lambda X: np.gradient(np.where(hit, blur(X, s) / inside, 0), STEP)[::-1]; hr, hu = slope(X)
    w = blur(ramp(e(R, f[0]))[None] * ramp(e(U, f[1]))[:, None] * (blur(hit.astype(float), 2.) > .97) * (np.hypot(hr, hu) < 2.2) * on, 2.)
    c = lambda v: np.clip(v, -1.5, 1.5); a = q.get("detail", 5) / 200 / STEP; m = q.get("max", 8) / 1000; run = solver(w.shape); all_ = np.zeros(w.shape); k = np.maximum(blur(w, a), 1e-3) if a else 1
    for _ in range(int(q.get("times", 3))):
        hr, hu = slope(X + all_); er, eu = c(gr) - c(hr), c(gu) - c(hu)
        if a: er, eu = er - blur(er * w, a) / k, eu - blur(eu * w, a) / k      # 広い傾きの差は、読める範囲の中の平均として先に引く（引かないと、範囲の境に枠の線が出る）
        all_ += run(er * w, eu * w) * w * q.get("gain", 1.)
    return R, U, m * np.tanh(all_ / m), X, r, n


def apply(b, q, folder):
    p = b.face
    if not q.get("mirror"): return put(p, q, *field(p, folder, q))
    l, r, lo, hi = q["box"]; A, B = field(p, folder, dict(q, sym=False)), field(p, folder, dict(q, sym=False, box=[-r, -l, lo, hi])); h = (A[2] + B[2][:, ::-1]) / 2; return max(put(p, q, *A[:2], h, *A[3:]), put(p, q, *B[:2], h[:, ::-1], *B[3:]))


def put(p, q, R, U, h, X, r, n):
    from scipy.ndimage import map_coordinates
    V = p.V; g = p.weld if p.weld is not None else np.arange(len(V)); T = p.T; F = np.cross(V[T[:, 1]] - V[T[:, 0]], V[T[:, 2]] - V[T[:, 0]]); N = np.zeros((g.max() + 1, 3)); [np.add.at(N, g[T[:, k]], F) for k in range(3)]; N = N[g]; N /= np.maximum(np.linalg.norm(N, axis=1, keepdims=True), 1e-15)
    at = [(V[:, 2] - U[0]) / STEP, (V @ r - R[0]) / STEP]; d = map_coordinates(h, at, order=1, cval=0.); near = np.abs(map_coordinates(X, at, order=1, cval=-9) - V @ n) < .012; own = sum((w for k, w in p.W.items() if (k.startswith(tuple(q["bones"])) if "bones" in q else not k.startswith(("Head", "Jaw", "Eye", "Hand", "Thumb", "Index", "Middle", "Ring", "Little", "Foot", "Toes")))), np.zeros(len(V))) if p.W else 1.; d = d * near * np.clip((N @ n) * 3, 0, 1) * np.clip(own, 0, 1); G = np.bincount(g, d) / np.bincount(g); p.V = V + G[g][:, None] * n; return float(np.abs(d).max())
