# Copyright (c) 2026 Lida
"""設定画の肌に塗られた柔らかい影の色を、体の肌の画像へ写す（form.json の "shade"）。

トゥーンの肌はほぼ1色なので、形を作っても谷間・肩甲骨・ひざの影が見えない。絵の色を「いちばん明るい肌の色」で割った比を、肌の色に掛けて画像へ描く。
点の色（6〜10mm 間隔）では 2〜3mm の影がギザギザになるので、影を写す範囲だけを絵と同じ向きから投影した画像（STEP mm 刻み）にする。
線・服・髪は色分けの絵で外し、外した所はまわりの肌の色でなだらかに埋めるので、輪郭線の色は写らない。影の付き方は光の向きで変わらない。

{"shade": {"sheet": "body8", "view": 0, "cam": [0, 0.835, 1.755], "box": [-7, 7, 117, 125], "color": ["#ff8000"]}}
  sheet・view・cam・box・shift・sym は "relief"（halo/body/emboss.py）と同じ。color は色分けの絵で肌に使った色（上半身と脚で違うことがある）
  base    影の無い肌の色（書かなければ、箱の中の明るい側の肌から決める）      gain  濃さ（既定 1。0 で写さない）
  dark    肌の平均よりこれだけ暗い所は輪郭線と見なして外す（既定 45。ひざの筋のように、肌の中に細い濃い線を描いた所は 200 にして残す）
  line    線や服の縁から何 mm を読まないか（既定 2.5）      blur  絵を何 mm ぼかして読むか（既定 1.2）      feather  箱の縁から何 cm かけて効き始めるか（既定 1.5。[左右, 上下] でもよい）
形を決め終わった後（gather・profile・strokes の後）に書く。点は、影を写す範囲の縁でだけ増える。同じ面には1回しか写せない"""
import json
from pathlib import Path
import numpy as np
from .emboss import axes

STEP, SIZE = .0005, 1024      # 画像の1画素が体の何 m か・画像の1辺

KEYS = {"sheet", "view", "cam", "box", "shift", "sym", "color", "base", "gain", "line", "blur", "feather"}


def _rgb(v): return np.array([int(v[j:j + 2], 16) for j in (1, 3, 5)], float)


def _lin(c): c = np.asarray(c, float) / 255; return np.where(c <= .04045, c / 12.92, ((c + .055) / 1.055) ** 2.4)


def maps_of(m, most=3):
    """色分けの絵の中で広い色（広い順）"""
    c = m.reshape(-1, 3); u, k, n = np.unique(c // 32, axis=0, return_inverse=True, return_counts=True); return [np.median(c[k.ravel() == j], 0) for j in n.argsort()[::-1][:most]]


def step_key(q):
    """Stable key for baked_steps.npz lookup."""
    import hashlib
    return "tone_" + hashlib.sha256(json.dumps(q, sort_keys=True, ensure_ascii=False).encode("utf-8")).hexdigest()[:12] + "_"


def read(folder, q):
    """箱の格子の上の、影の色の比 [上下, 左右, 3]（1 が影なし、線形）と、左右・上下の位置 m、カメラの向き"""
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
                        z[pfx + "out"].astype(np.float64),
                        float(z[pfx + "yaw"].item()),
                    )
    import cv2
    from PIL import Image
    from scipy.ndimage import distance_transform_edt, gaussian_filter as soft
    from .. import maps
    Image.MAX_IMAGE_PIXELS = None; meta = json.loads(f.with_suffix(".json").read_text("utf8")); i = q["view"]; a = np.asarray(Image.open(f.with_suffix(".png")).convert("RGB")); m = maps.load(f.with_suffix(".png"), "parts"); cut = lambda x: (lambda b: x[b[1]:b[3], b[0]:b[2]])(maps.box(meta, i, x.shape[1], x.shape[0])); a, m = cut(a), cut(m).astype(int)
    cr, cu, h = q["cam"]; l, r, lo, hi = (v / 100 for v in q["box"]); dr, du = (v / 100 for v in q.get("shift", (0, 0))); R, U = np.arange(l, r + STEP / 2, STEP), np.arange(lo, hi + STEP / 2, STEP)
    def at(x, how): H, W = x.shape[:2]; k = h / H; X, Y = np.meshgrid((R + dr - cr) / k + W / 2 - .5, H / 2 - .5 - (U + du - cu) / k); return cv2.remap(x, X.astype(np.float32), Y.astype(np.float32), how, borderMode=cv2.BORDER_REPLICATE)
    skin = at((np.min([np.abs(m - _rgb(v)).max(2) for v in q["color"]], 0) < 60).astype(np.uint8), cv2.INTER_NEAREST) > 0; C = at(a.astype(np.float32), cv2.INTER_AREA).astype(float); lum = C.mean(2)
    if skin.sum() < 50: raise ValueError(f"shade: シート {q['sheet']} の {i} コマ目の箱の中に、color の色がありません。色分けの絵のこの場所は " + "・".join("#%02x%02x%02x" % tuple(int(x) for x in v) for v in maps_of(at(m.astype(np.uint8), cv2.INTER_NEAREST))))
    base = _rgb(q["base"]) if "base" in q else np.median(C[skin & (lum >= np.percentile(lum[skin], 70))], 0); line = lum < lum[skin].mean() - q.get("dark", 45)      # 色分けから漏れた輪郭線も外す
    ok = skin & ~line; d = distance_transform_edt(np.pad(ok, 1, constant_values=True))[1:-1, 1:-1] * STEP * 1000; w = np.clip((d - q.get("line", 2.5)) / 1.5, 0, 1); L = np.clip(_lin(C) / _lin(base), .05, 1.); s = max(q.get("blur", 1.2) / 1000 / STEP, .3)
    out = np.zeros_like(L); got = np.zeros(w.shape)
    for k in (s, s * 3, s * 8, s * 20, s * 60):      # 読めない所は、近い肌から順に広く埋める
        g = soft(w, k); v = np.stack([soft(L[..., c] * w, k) for c in range(3)], 2) / np.maximum(g, 1e-6)[..., None]; t = np.clip(g / .25, 0, 1) * (1 - got); out += v * t[..., None]; got += t
    out = np.where(got[..., None] > 1e-3, out / np.maximum(got, 1e-6)[..., None], 1.); yaw = meta["cams"][i]["yaw"]
    if q.get("sym", True) and abs(R[0] + R[-1]) < STEP and yaw % 180 == 0: out = (out + out[:, ::-1]) / 2
    return R, U, out, yaw


def _second(p):
    """四角を割った2枚目の三角。四角の途中で画像の境を作ると、面の流れが読めなくなる"""
    t, m = p.T, p.mat; two = np.zeros(len(t), bool); two[1:] = (t[:-1, 0] == t[1:, 0]) & (t[:-1, 2] == t[1:, 1]) & (m[:-1] == m[1:]); r = np.arange(len(t)); start = np.maximum.accumulate(np.where(two, 0, r)); return (r - start) % 2 == 1


def double(p, faces):
    """三角 faces と、ほかの三角の両方が使う点を、faces の側だけ別の点にする（場所・重み・表情・組は同じ）。画像の貼り方を変える境に使う"""
    from ..core.geom import weld
    if p.weld is None: p.weld = weld(p.V, 1e-6)
    n = len(p.V); a = np.zeros(n, bool); a[p.T[faces].ravel()] = True; o = np.zeros(n, bool); o[p.T[~faces].ravel()] = True; d = np.flatnonzero(a & o); to = np.arange(n); to[d] = n + np.arange(len(d)); more = lambda x: None if x is None else np.concatenate([np.asarray(x), np.asarray(x)[d]])
    p.T = p.T.copy(); p.T[faces] = to[p.T[faces]]
    for k in ("V", "uv", "col", "ink", "ridge", "weld", "N", "wind", "Nk", "solid_xyz"): setattr(p, k, more(getattr(p, k)))
    p.W = {k: more(x) for k, x in p.W.items()}; p.keys = {k: more(x) for k, x in p.keys.items()}; new = {}
    for k, (at, x) in p.nkeys.items(): h = np.full(n, -1); h[at] = np.arange(len(at)); m = np.flatnonzero(h[d] >= 0); new[k] = np.concatenate([at, n + m]), np.concatenate([x, x[h[d[m]]]])
    p.nkeys = new
    if p.quads is not None:
        from ..modeling import pair_triangles
        p.quads = pair_triangles(p.T, p.mat)[0]
    return len(d)


def apply(b, q, folder):
    if not q.get("gain", 1.): return 0.
    from ..core import stages
    R, U, C, yaw = stages.product("肌の陰の読取", lambda settings: read(folder, settings), (q,), folder)
    r, n = axes(yaw)
    return paint(b, R, U, C, (np.zeros(3), r, np.array([0, 0, 1.]), n), q)


def paint(b, R, U, C, frame, q):
    """影の色の比 C [上下, 左右, 3] を体の肌へ投影する。R・U 左右・上下の位置 m、frame (原点, 右, 上, 手前)"""
    from scipy.ndimage import gaussian_filter
    from ..core.geom import Tree
    p = b.face; j = next((k for k, m in enumerate(p.mats) if m.name == "Skin.Body"), None)
    if j is None or p.mats[j].texture is None: raise ValueError("shade: 体の肌（Skin.Body）と、その画像がありません")
    O, r, up, n = (np.asarray(v, float) for v in frame); V = p.V.astype(float) - O; f = q.get("feather", 1.5); f = [v / 100 for v in (f if isinstance(f, (list, tuple)) else (f, f))]; e = lambda x, o: (lambda t: t * t * (3 - 2 * t))(np.clip(np.minimum(x - x[0], x[-1] - x) / o, 0, 1))
    tree = Tree(V, p.T); G = np.stack(np.meshgrid(R, U), -1).reshape(-1, 2); d, t = tree.ray(G[:, :1] * r + G[:, 1:] * up + n * .4, np.tile(-n, (len(G), 1)) + 0., 1.); face = np.cross(V[p.T[:, 1]] - V[p.T[:, 0]], V[p.T[:, 2]] - V[p.T[:, 0]]); face /= np.maximum(np.linalg.norm(face, axis=1, keepdims=True), 1e-15); front = np.where((t >= 0) & (d < .7), np.abs(face[np.maximum(t, 0)] @ n), 0).reshape(C.shape[:2])
    w = e(R, f[0]) * e(U, f[1])[:, None] * np.clip((gaussian_filter(front, .002 / STEP) - .25) / .35, 0, 1); X = np.clip(1 + (C - 1) * (w * q.get("gain", 1.))[..., None], 0, 1); H, W = X.shape[:2]      # 横を向く面と箱の縁では、影なしへ戻す（継ぎ目が出ない）
    m = p.mats[j]; own = p.mat == j
    if not hasattr(m, "pen"):      # 体の肌だけの画像を作る。左上の角は、影なしの肌の色
        old = np.asarray(m.texture); u0 = np.asarray(p.uv)[p.T[own][0, 0]] % 1; c = old[min(int(u0[1] * old.shape[0]), old.shape[0] - 1), min(int(u0[0] * old.shape[1]), old.shape[1] - 1), :3]; double(p, own); own = p.mat == j; p.uv = np.asarray(p.uv, float).copy(); p.uv[p.T[own].ravel()] = 8 / SIZE; m.texture = np.tile(c.astype(np.uint8), (SIZE, SIZE, 1)); m.pen = [24, 8, 0]; m.skin = c; V = p.V.astype(float) - O
    x, y, row = m.pen
    if x + W + 8 > SIZE: x, y, row = 8, y + row + 8, 0
    if x + W > SIZE or y + H > SIZE: raise ValueError(f"shade: 肌の画像（{SIZE}画素）に入りきりません。箱を小さくしてください")
    P = V[p.T]; k = P.mean(1); a, h = P @ r, P @ up; inside = own & ((a > R[0]) & (a < R[-1]) & (h > U[0]) & (h < U[-1])).all(1); g = np.flatnonzero(inside); n2 = np.cross(P[g, 1] - P[g, 0], P[g, 2] - P[g, 0]); seen = np.abs(tree.ray((k[g] @ r)[:, None] * r + (k[g] @ up)[:, None] * up + n * .4, np.tile(-n, (len(g), 1)) + 0., 1.)[0] - (.4 - k[g] @ n)) < .006; g = g[seen & (np.abs(n2 @ n) > .1 * np.linalg.norm(n2, axis=1))]
    if len(g) and np.abs(np.asarray(p.uv)[p.T[g]] - 8 / SIZE).max() > 1e-9: raise ValueError("shade: 前の shade と同じ面に重なっています。箱を離してください")
    on = np.zeros(len(p.T), bool); on[g] = True; one = np.cumsum(~_second(p)) - 1; on = (np.bincount(one, ~on) == 0)[one]; double(p, on); v = np.unique(p.T[on]); p.uv[v] = np.stack([x + ((p.V[v] - O) @ r - R[0]) / STEP + .5, y + (U[-1] - (p.V[v] - O) @ up) / STEP + .5], 1) / SIZE; L = _lin(m.skin) * X[::-1]; m.texture = m.texture.copy(); m.texture[y:y + H, x:x + W] = np.clip(np.where(L <= .0031308, L * 12.92, 1.055 * np.maximum(L, 1e-9) ** (1 / 2.4) - .055) * 255 + .5, 0, 255).astype(np.uint8); m.pen = [x + W + 8, y, max(row, H)]
    return float((1 - X.min(2)).max())



NECK = {"color": [.79, .615, .62], "deep": [.70, .48, .50], "band": .9, "nape": [85, 4.5], "low": 1.6, "soft": 1.6, "top": [4.8, 6.4], "ear": [90, 104], "smooth": 1.2, "lift": .8, "corner": 0.}


def neck(b, q=None):
    """首の影の塗り直し（form.json の {"figure": {"tone": {...}}}。{} で既定。体つきを整えた最後に塗る）。あごの下から首・頭の付け根までの影を、肌の画像の影の帯1つにまとめて塗る。
    光で付く影と描いた影が首で重なると、境に明るい帯や濃い切れ端が出るので、塗る所では陰影の向きを光の側へ起こして、描いた影だけを見せる。
      color・deep   影の色と、あごの線のすぐ下の濃い影の色（肌に掛ける比、線形）      band  濃い影の幅（cm。0 で付けない）
      nape          明るく残すうなじの、丸い舌の形 [首の下での左右の広さ（まん中から何度）, 上の端の高さ（あごから上へ cm）]      soft  その境のぼけ（cm）
      low           影が消える幅（首の下の、体の肌との境から上へ cm。境で0になるので継ぎ目が出ない）      top  頭の付け根で影が消え始める・消え終わる高さ（あごから上へ cm）
      ear           耳の下のどこから後ろを頭の付け根とみなすか（首の芯のまわりの角度：効き始め・全部）。それより前はあごの線で影が切れる
      smooth・lift  塗る所の陰影の向きをならす広さ（cm）と、光の側（上）へ起こす強さ      corner  耳の下のあごの角で、起こす強さをどれだけに弱めるか（強いと、無地・写実の見た目で白い斑になる）"""
    from scipy.spatial import cKDTree
    if set(q or {}) - set(NECK): raise ValueError(f"figure の tone に書けるのは {', '.join(sorted(NECK))} です")
    q = {**NECK, **(q or {})}; p = b.face; r = b.rig; j = next((k for k, m in enumerate(p.mats) if m.name == "Skin.Head"), 0); m = p.mats[j]; n = 0 if m.texture is None else m.texture.shape[0]; uv = np.asarray(p.uv, float).copy(); own = np.zeros(len(p.V), bool); own[p.T[p.mat == j].ravel()] = True
    x0, x1, y0, y1 = 1000, 1512, 1660, 1720; row = (y0 + y1) / 2 / max(n, 1); k = np.flatnonzero(own & (np.abs(uv[:, 1] - row) * n < 2) & (uv[:, 0] * n > x0) & (uv[:, 0] * n < x1))
    if getattr(m, "toned", False): raise ValueError("figure の tone: この人物の首の影は、もう塗ってあります（2度塗ると、顔まで影になる）")
    if n != 2048 or not len(k): raise ValueError("figure の tone: 顔の肌の画像に、あごの下の影の帯がありません（look.json の neck を先に作る）")
    V = p.V.astype(float); chin = np.asarray(b.landmarks["chin"], float); H, T = r.H[r.i["Neck"]], r.H[r.i["Head"]]; ss = lambda a, c, x: (lambda t: t * t * (3 - 2 * t))(np.clip((x - a) / (c - a), 0, 1))
    D = V[:, 0] - (H[0] + (T[0] - H[0]) * np.clip((V[:, 2] - H[2]) / (T[2] - H[2]), 0, 1)); az = np.degrees(np.arctan2(np.abs(V[:, 1]), D)); up = (V[:, 2] - chin[2]) * 100; rad = np.hypot(D, V[:, 1]) * 100; w = np.degrees(q["soft"] / np.maximum(rad, 2.)) / 2; tall = np.clip((up + 3.) / (q["nape"][1] + 3.), 0, 1); lim = 180 - q["nape"][0] * np.sqrt(1 - tall ** 2) + np.where(tall >= 1, 2 * w, 0)
    strip = np.zeros(len(V), bool); strip[k] = True; c, count = np.unique((uv[own & ~strip] * n).round().astype(int), axis=0, return_counts=True); plain = own & ~strip & (np.abs(uv * n - c[count.argmax()]).max(1) < 1.5)      # 影の無い肌（1画素）を使う点は、帯の明るい端へ移す。貼り方が続くので、面を切らずに塗れる
    body = np.zeros(len(V), bool); body[p.T[p.mat != j].ravel()] = True; seam = V[k][cKDTree(V[body]).query(V[k])[0] < 1e-6]; seam = seam[seam[:, 2] < chin[2] + .02]; low = np.ones(len(V))
    if len(seam): low[k] = ss(.05, q["low"], cKDTree(seam).query(V[k])[0] * 100)
    A = low * (1 - ss(lim - w, lim + w, az)); base = ss(*q["ear"], az) * (1 - ss(*q["top"], up)) * (rad < 9.); a = np.where(strip, A * np.where(az > q["ear"][0], 1 - ss(*q["top"], up), 1.), np.where(plain, A * base, 0.))
    edge = cKDTree(V[k]).query(V[plain])[0] < 1e-6; J = V[plain][edge]; J = J[az[plain][edge] < q["ear"][0]]; deep = np.zeros(len(V))
    if q["band"] and len(J): deep[k] = (1 - ss(q["band"] * .55, q["band"], cKDTree(J).query(V[k])[0] * 100)) * (1 - ss(q["ear"][0] - 25, q["ear"][0], az[k]))
    t = np.clip((np.arange(x1 - x0) - 8) / (x1 - x0 - 16), 0, 1)[:, None]; c = 1 - np.clip(t / .7, 0, 1) * (1 - np.array(q["color"], float)); c = c + np.clip((t - .7) / .3, 0, 1) * (np.array(q["deep"], float) - c); m.toned = True; m.texture = np.asarray(m.texture).copy(); m.texture[y0:y1, x0:x1] = np.clip((1.055 * c ** (1 / 2.4) - .055) * 255, 0, 255).round().astype(np.uint8)[None]
    on = strip | plain; uv[on] = np.stack([(x0 + 8 + (a * .7 + deep * a * .3)[on] * (x1 - x0 - 16)) / n, np.full(on.sum(), row)], 1); p.uv = uv.astype(np.asarray(p.uv).dtype)
    if p.N is not None and (q["smooth"] or q["lift"]):
        corner = np.where(own & ~strip, ss(50, 62, az) * (1 - ss(*q["ear"], az)) * ss(2.2, 3.2, up) * (1 - ss(6.5, 8., up)) * (rad < 9.), 0.); g = np.maximum(np.where(strip, a, 0.), corner); up_ = np.where(strip, q["lift"], q["lift"] * q["corner"]); e = np.flatnonzero(g > .01); N = np.asarray(p.N, float); s = max(q["smooth"], .05) / 100; near = np.flatnonzero(own & (up > -12) & (up < 13)); area = np.bincount(p.T.ravel(), np.repeat(np.linalg.norm(np.cross(V[p.T[:, 1]] - V[p.T[:, 0]], V[p.T[:, 2]] - V[p.T[:, 0]]), axis=1), 3), len(V)); out = N.copy()
        for i, o in zip(e, cKDTree(V[near]).query_ball_point(V[e], s * 2.2)): o = near[o]; o = o[N[o] @ N[i] > .2]; z = np.exp(-((V[o] - V[i]) ** 2).sum(1) / (2 * s * s)) * area[o]; v = z @ N[o]; v = N[i] * (1 - g[i]) + (v / max(np.linalg.norm(v), 1e-12) + [0, 0, up_[i]]) * g[i]; out[i] = v / np.linalg.norm(v)
        p.N = out.astype(np.asarray(p.N).dtype)
    from ..face import makeup
    makeup.shade_match(b)
    return a[on]
