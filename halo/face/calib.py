# Copyright (c) 2026 Lida
"""設定画のシートの、コマごとのカメラを、絵に描かれた目鼻から決める。

    C = Views("projects/<名前>", unit)        unit: 3D の目印（骨格の座標 m）。cage.Cage が渡す
    C.cam("bald16", 1)                        そのコマのカメラ dict(yaw, pitch, o, r, u, n, h)。h はコマの高さ m
    C.flat("bald16", 1, [[px, py], …])        絵の画素（1コマ 1024）→ (右向き m, 上向き m)

色分けのシート（<名前>_parts.png）から、瞳・鼻・口・あご先の位置を読み、3D の目印がそこへ来る向き・縮尺・位置を解く。
頼んだ向きと描かれた向きは違うことがある（45度と頼んだ絵が30度だった）ので、向きも解く。体の背丈や頭の位置が変わっても、毎回ここで合わせ直す。
シートの json の cams は、頼んだ向き（始めの値）にだけ使う。読み違えたコマは projects/<名前>/face/camera.json に {"bald16": {"3": {"marks": {"chin": [px, py]}}}} と書くと、その点を使う。
同じ配置で描いたシートは {"pair16": {"like": "bald16"}} でカメラを借りる。"""
import json
from pathlib import Path
import numpy as np
PX = 1024
COLORS = dict(iris="#0000FF", white="#FFFFFF", lash="#FF00FF", brow="#00FF00", nose="#00FFFF", mouth="#8000FF", skin="#FF8000", ear="#FF0000", neck="#FFFF00")
WEIGHT = dict(iris_L=1., iris_R=1., nose=.5, mouth=.4, chin=1.)      # 真横では、あご先の下の端が横へずれるので使わない


def rgb(h): return np.array([int(h[i:i + 2], 16) for i in (1, 3, 5)], float)


class Views:
    def __init__(s, folder, unit=None):
        s.dir = Path(folder); s.unit = unit; s.im, s.memo, s.lut = {}, {}, None; f = s.dir / "face/camera.json"; s.own = json.loads(f.read_text("utf8")) if f.exists() else {}

    def sheet(s, name): return json.loads((s.dir / f"design/{name}.json").read_text("utf8"))

    def panel(s, name, i, kind=""):
        """1コマの絵 (1024,1024,3)。kind: "" カラー・gray・normal・depth・parts"""
        from PIL import Image
        Image.MAX_IMAGE_PIXELS = None; k = (name, kind)
        if k not in s.im: s.im[k] = Image.open(s.dir / f"design/{name}{'_' + kind if kind else ''}.png").convert("RGB")
        im = s.im[k]; n = s.sheet(name)["cols"]; w = im.width // n; return np.asarray(im.crop((i % n * w, i // n * w, i % n * w + w, i // n * w + w)).resize((PX, PX), 0 if kind == "parts" else 3))

    def label(s, name, i):
        """色分けの絵 → 画素ごとの番号（COLORS の順。背景は -1）"""
        k = ("label", name, i)
        if k in s.memo: return s.memo[k]
        if s.lut is None:
            g = np.stack(np.meshgrid(*[np.arange(32) * 8 + 4.] * 3, indexing="ij"), -1).reshape(-1, 3); C = np.stack([rgb(v) for v in COLORS.values()]); e = ((g[:, None] - C) ** 2).sum(-1); m = np.where(e.min(-1) < 72 ** 2, e.argmin(-1), -1); s.lut = m.astype(np.int8)      # 髪や飾りの色は、どれにも入れない
        f = s.dir / f"design/{name}_parts.png"; g = Path("work/cache") / f"label_{s.dir.name}_{name.replace('/', '_')}_{int(f.stat().st_mtime)}.npz"
        if g.exists(): s.memo.update({("label", name, j): m for j, m in enumerate(np.load(g)["m"])}); return s.memo[k]
        n = len(s.sheet(name)["cams"]); read = lambda j: (lambda a: s.lut[(a[..., 0] << 10) | (a[..., 1] << 5) | a[..., 2]])(s.panel(name, j, "parts").astype(int) >> 3); L = np.stack([read(j) for j in range(n)]); g.parent.mkdir(parents=True, exist_ok=True); np.savez_compressed(g, m=L); s.memo.update({("label", name, j): m for j, m in enumerate(L)}); return s.memo[k]
        a = s.panel(name, i, "parts").astype(int) >> 3; s.memo[k] = s.lut[(a[..., 0] << 10) | (a[..., 1] << 5) | a[..., 2]]; return s.memo[k]

    def face(s, name, i):
        """顔の肌の塊（胸や肩の肌は入らない）。瞳が見えないコマは None"""
        from scipy.ndimage import label
        k = ("face", name, i)
        if k not in s.memo:
            m = s.label(name, i); N = list(COLORS); g, _ = label(np.isin(m, [N.index("skin"), N.index("nose"), N.index("mouth")])); e, c = label(m == N.index("iris")); s.memo[k] = None
            if c:
                j = int(np.bincount(e.ravel())[1:].argmax()) + 1; y, x = np.nonzero(e == j); q = g[int(y.max()):int(y.max()) + 60, max(int(np.median(x)) - 14, 0):int(np.median(x)) + 15]; q = q[q > 0]; q = q[np.bincount(g.ravel())[q] > 3000]
                if len(q): s.memo[k] = g == q[0]
        return s.memo[k]

    def marks(s, name, i):
        """絵に描かれた目鼻の位置 {名前: (px, py)}。見えない物は無い"""
        from scipy.ndimage import label
        k = ("marks", name, i)
        if k in s.memo: return s.memo[k]
        m = s.label(name, i); N = list(COLORS); o = {}; yaw = s.sheet(name)["cams"][i]["yaw"]
        def blobs(n, least):
            a, c = label(m == N.index(n)); size = np.bincount(a.ravel())[1:]; r = []
            for j in np.flatnonzero(size > least): y, x = np.nonzero(a == j + 1); r.append((size[j], (x.min() + x.max()) / 2, (y.min() + y.max()) / 2, x.min(), x.max(), y.min(), y.max()))
            return sorted(r, reverse=True)
        face = s.face(name, i)
        if abs(yaw) < 100 and face is not None:
            y, x = np.nonzero(face); box = (x.min() - 12, x.max() + 12, y.min() - 12, y.max() + 12); near = lambda q: box[0] < q[1] < box[1] and box[2] < q[2] < box[3]
            e = sorted([q for q in blobs("iris", 60) if near(q)][:2], key=lambda q: q[1])      # 画面の左が、本人の右
            if len(e) == 2 and abs(yaw) < 70 and e[1][1] - e[0][1] > 40: o["iris_R"], o["iris_L"] = e[0][1:3], e[1][1:3]
            elif e: o["iris_L" if yaw < 0 else "iris_R"] = max(e)[1:3]
            t = y >= y.max() - 2; o["chin"] = (float(np.median(x[t])), float(y.max())); ey = np.mean([v[1] for n, v in o.items() if n != "chin"]) if len(o) > 1 else y.min()
            if abs(yaw) < 60:
                q = [q for q in blobs("mouth", 20) if near(q) and q[2] > ey + 20]
                if q: o["mouth"] = (q[0][1], q[0][5] + 1.)      # 口の線＝唇の色の上の端
                q = [q for q in blobs("nose", 12) if near(q) and ey + 8 < q[2] < o.get("mouth", (0, 1e9))[1] and q[0] < 1500]
                if q: o["nose"] = (q[0][1], q[0][6])      # 鼻の印の下の端
        o.update({a: tuple(v) for a, v in s.own.get(name, {}).get(str(i), {}).get("marks", {}).items()}); s.memo[k] = o; return o

    def cam(s, name, i):
        k = ("cam", name, i)
        if k in s.memo: return s.memo[k]
        if s.own.get(name, {}).get("like"): return s.cam(s.own[name]["like"], i)      # 同じ配置で描いたシートのカメラを借りる
        q = s.sheet(name)["cams"][i]; own = s.own.get(name, {}).get(str(i), {}); M = s.marks(name, i); U = s.unit; K = [a for a in M if a in U and a in WEIGHT and not (a == "chin" and abs(q["yaw"]) >= 60)]; P = np.array([U[a] for a in K]).reshape(-1, 3); Q = np.array([M[a] for a in K], float).reshape(-1, 2) * [1, -1]; w = np.array([WEIGHT[a] for a in K])
        def axes(yaw, pitch): a, b = np.radians([yaw, pitch]); n = np.array([np.cos(a) * np.cos(b), -np.sin(a) * np.cos(b), np.sin(b)]); r = np.array([np.sin(a), np.cos(a), 0.]); return r, np.cross(n, r), n
        def fit(yaw, pitch, roll=True):
            """縮尺・傾き・位置は、最小二乗で1回で決まる → (残り, 倍率, 位置, 軸, 点ごとのずれ)。頭の傾きは絵ごとに数度ある"""
            r, u, n = axes(yaw, pitch); X = np.c_[P @ r, P @ u]; a, b = (w[:, None] * X).sum(0) / w.sum(), (w[:, None] * Q).sum(0) / w.sum(); X0, Q0 = X - a, Q - b; z = (w * (X0[:, 0] + 1j * X0[:, 1]) * np.conj(Q0[:, 0] + 1j * Q0[:, 1])).sum() / max((w[:, None] * Q0 ** 2).sum(), 1e-9); z = z if roll and abs(np.angle(z)) < .15 else abs(z) + 0j
            k, g = abs(z), np.angle(z); c, d = np.cos(g), np.sin(g); G = np.array([[c, -d], [d, c]]); e = k * Q0 @ G.T - X0; return float((w[:, None] * e ** 2).sum() / w.sum()), k, a - k * G @ b, (r * c + u * d, u * c - r * d, n), e, g
        yaw, pitch = own.get("yaw", q["yaw"]), own.get("pitch", q.get("pitch", 0.))
        if len(K) >= 4 and "yaw" not in own:
            sg = np.sign(yaw) if abs(yaw) > 1 else 0; Y = np.arange(-6, 6.1, .5) if sg == 0 else sg * np.arange(max(4, abs(yaw) * .4), abs(yaw) * 1.25 + 1, .5); Z = [pitch] if pitch == 0 else pitch * np.linspace(.3, 1.3, 21); yaw, pitch = min(((y, z) for y in Y for z in Z), key=lambda v: fit(*v)[0])
        if len(K) >= 3: _, k_, t, ax, e, g = fit(yaw, pitch); G = np.array([[np.cos(g), -np.sin(g)], [np.sin(g), np.cos(g)]]); t = G.T @ t; fit_mm = float(np.sqrt((e ** 2).sum(1)).max() * 1000)
        elif "chin" in M and ("iris_L" in M or "iris_R" in M):      # 真横：瞳とあご先の高さで縮尺、瞳で前後を決める
            ax = axes(yaw, pitch); e = "iris_L" if "iris_L" in M else "iris_R"; k_ = float((U[e] - U["chin"]) @ ax[1] / (M["chin"][1] - M[e][1])); t = np.array([U[e] @ ax[0] - k_ * M[e][0], U[e] @ ax[1] + k_ * M[e][1]]); fit_mm = None
        else:      # 目鼻が1つも無い（真横より後ろ）：同じシートのほかのコマの縮尺と、首・あごの高さを借りる
            L = [(j, c) for j, c in enumerate(s.sheet(name)["cams"]) if j != i and len([a for a in s.marks(name, j) if a in WEIGHT]) >= 3 and abs(c["yaw"]) < 60]; o = [s.cam(name, j) for j, c in L if np.sign(c.get("pitch", 0)) == np.sign(q.get("pitch", 0))] or [s.cam(name, j) for j, _ in L]
            if not o: raise ValueError(f"{name}: 目鼻を読めるコマがありません。face/camera.json に marks を書いてください")
            k_ = float(np.median([c["k"] for c in o])); ax = axes(yaw, pitch); t = np.array([0., float(np.median([c["t"][1] for c in o]))]); fit_mm = None
        r, u, n = ax; c = np.array([PX / 2, -PX / 2]) * k_ + t; s.memo[k] = dict(yaw=float(yaw), pitch=float(pitch), k=k_, t=t, r=r, u=u, n=n, o=r * c[0] + u * c[1], h=PX * k_, ずれmm=None if fit_mm is None else round(fit_mm, 1), 目印=K); return s.memo[k]

    def flat(s, name, i, pts): c = s.cam(name, i); return np.asarray(pts, float) * [1, -1] * c["k"] + c["t"]
    def pixel(s, name, i, P): c = s.cam(name, i); return (np.c_[np.asarray(P) @ c["r"], np.asarray(P) @ c["u"]] - c["t"]) / c["k"] * [1, -1]


def start(V, name, front, side, ze, zc, x0):
    """正面と真横の2コマの目鼻から、3D の目印の始めの値を作る。高さと左右は正面、前後は真横。ze・zc: 目とあご先の高さ、x0: 真横の瞳の前後（m）"""
    a, b = V.marks(name, front), V.marks(name, side); ey = (a["iris_L"][1] + a["iris_R"][1]) / 2; k = (ze - zc) / (a["chin"][1] - ey); mid = (a["iris_L"][0] + a["iris_R"][0]) / 2
    y, x = np.nonzero(V.face(name, side)); e = b.get("iris_R") or b["iris_L"]; back = 1 if "iris_R" in b else -1; edge = lambda h: float((x * back)[np.abs(y - h) < 2].max()); low = y.max(); kb = (ze - zc) / (low - e[1]); h = lambda v: e[1] + (v - ey) / (a["chin"][1] - ey) * (low - e[1]); d = lambda p: x0 + (p - e[0] * back) * kb
    p = lambda n: np.array([0., (a[n][0] - mid) * k, ze - (a[n][1] - ey) * k]); o = {n: p(n) for n in ("iris_L", "iris_R", "nose", "mouth", "chin")}; o["iris_L"][0] = o["iris_R"][0] = x0
    band = [edge(v) for v in np.arange(h(a["nose"][1]) - 18, h(a["nose"][1]) + 6)]; o["nose"][0] = d(max(band)); o["mouth"][0] = d(edge(h(a["mouth"][1]))); o["chin"][0] = d(edge(low - 6))
    for n in ("nose", "mouth", "chin"): o[n][1] = 0.
    w = (o["iris_L"][1] - o["iris_R"][1]) / 2; o["iris_L"][1], o["iris_R"][1] = w, -w; return o
