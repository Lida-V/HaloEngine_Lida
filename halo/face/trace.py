# Copyright (c) 2026 Lida
"""顔の線くらべ。動画や絵のコマに、同じ向き・大きさの3Dの輪郭を重ね、ずれを mm で出す（赤＝元絵、青＝3D、緑＝ずれ。−は足りない・＋は出すぎ）。

    python -m halo.face.trace projects/<作品> [--base 素体] [--out 図.png] [--only n0,n45] [--plain]      --plain 角度の補正なし
    python -m halo.face.trace projects/<作品> --side 動画.mp4:98-124 …      真横のコマから横顔の線（鼻の下・唇・あごの前後）を読み、3Dとの差を mm で出す
    python -m halo.face.trace projects/<作品> --mouth                       口の線を重ね、口角と下の縁のずれを mm で出す（trace_mouth.py）

コマの一覧は <作品>/face/frames.json：
  {"folder": "design/expr", "frames": {"n45": {"eyes": [[左x, y], [右x, y]], "chin": [x, y], "side": 1, "mood": {"sad": 1}}}}
  eyes 画面の左・右の瞳のまん中（画素）／chin あご先／ear 見えている耳のいちばん上（うつむき・あおむきを読むとき）／pitch 上下の向き 度（＋はうつむき。書かなければ、ear のあるコマは読み取り、無いコマは 0）／side 顔の向き（1 画面の右、-1 左、0 正面、2・-2 真横。真横は eyes に見えている瞳を1つ）／mood 表情（省くと通常）／file 画像の名前（省くとコマの名前.png）
  far 奥の目じり〜ほおの輪郭線を、絵の上で上から下へ読んだ点 [[x, y], …]（画素）。目の横は髪とまつ毛が重なり、線を自動では読めない。書いてあるコマは「奥の目じり」の差も出す
向き・大きさ・傾きは、瞳とあご先が重なるように解く。描画はしないので、1回が数秒で終わる。
大きさは瞳とあご先の両方で決めるので、目が離れすぎ・顔が短いという違いは、線のずれに出ない。正面は、先に「縦横の比」の行を見る。
赤い線は、口のまん中から外へたどって最初に当たる、肌の色の線（茶色がかった暗い線）。髪の線（青みがかった灰色）に当たった向きは、顔の縁が見えていないので比べない。"""
import json
import re
from pathlib import Path
import numpy as np
from ..core.geom import ROOT
STEP = 3.      # 比べる向きの刻み 度


def head(name):
    """素体 → 顔の皮だけの三角（耳・首・口の中を除く）と、瞳・あご・口の位置 mm"""
    from ..core.base import Base
    from scipy.spatial import cKDTree
    b = Base(name); f = b.face; T = f.T; a = ROOT / "assets/base" / name / "head.npz"; h = np.load(a); L = b.landmarks; keep = np.ones(len(T), bool)
    skin = np.isin(f.mat, [i for i, m in enumerate(f.mats) if m.kind.startswith("skin")]); C = f.V[T].mean(1); at = h["V"][h["F"]].mean(1); off = np.asarray(L["chin"], float) - at[np.argmin(np.linalg.norm(at - np.asarray(L["chin"], float), axis=1))]; off = np.where(np.abs(off) > .012, off, 0)
    keep = skin & (h["patch"][cKDTree(at + off).query(C)[1]] < 9) & (C[:, 0] > L["chin"][0] - .115); ear = np.asarray(L["ear_L"], float) if "ear_L" in L else None
    if ear is not None: keep &= ~((np.linalg.norm((C * [1, 0, 1] - ear * [1, 0, 1]), axis=1) < .034) & (np.abs(C[:, 1]) > abs(ear[1]) - .012))
    return b, T[keep]


def line(img, c, ang, lo, hi):
    """c から向き ang へたどり、最初の暗い線までの距離（画素）。肌の線でなければ nan"""
    d = np.array([np.cos(ang), -np.sin(ang)]); r = np.arange(lo, hi, .5); p = c + r[:, None] * d; x, y = p.round().astype(int).T; k = (x >= 0) & (y >= 0) & (x < img.shape[1]) & (y < img.shape[0]); r, v = r[k], img[y[k], x[k]].astype(float)
    if not len(r): return np.nan
    lum = v.mean(1); i = np.flatnonzero(lum < 178)
    if not len(i): return np.nan
    j = i[0] + int(np.argmin(lum[i[0]:i[0] + 8])); q = v[j]; return r[i[0]] if q[0] - q[2] > 6 and lum[j] < 150 and lum[max(i[0] - 6, 0)] > 200 else np.nan


def ear_top(b):
    """素体の耳のいちばん上（本人の左）m。目より後ろで、頭の横へ出ている肌のうち、いちばん高い所"""
    f = b.face; e = np.asarray(b.landmarks["eye"], float); c = float(e[0]) - .095; V = f.V; k = (V[:, 1] > e[1] * 1.72) & (np.abs(V[:, 0] - c) < .035) & (V[:, 2] < e[2] + .05); return V[k][V[k][:, 2].argmax()]


def lift(m):
    """耳の上端が、手前の瞳よりどれだけ高く写っているか（瞳からあご先までの長さを1とする）"""
    E = np.array(m["eyes"], float); D = np.array(m["chin"], float); a = np.array(m["ear"], float); e = E[np.argmin(np.abs(E[:, 0] - a[0]))]; u = D - E.mean(0) if abs(m.get("side", 0)) < 2 else np.array([0., D[1] - E[0, 1]]); H = np.linalg.norm(u); u = u / H; return float((e - a) @ u / H)


def nods(b, frames):
    """うつむきの角度を読む → {コマ: 度}（＋は下向き）。頭を前へ倒すと、目より後ろにある耳が、目に対して上がって写る。耳の高さは絵の癖もあるので、同じ向きの通常の顔（"level": true のコマ）との差で読む"""
    A, e = ear_top(b), np.asarray(b.landmarks["eye"], float); H = float(e[2] - np.asarray(b.landmarks["chin"], float)[2]); ref = {abs(m.get("side", 0)): lift(m) for m in frames.values() if m.get("level") and "ear" in m}; o = {}
    for n, m in frames.items():
        s = abs(m.get("side", 0))
        if "ear" not in m or s not in ref: continue
        h = np.radians({0: 0., 1: 45., 2: 90.}[s]); back = (e[0] - A[0]) * np.cos(h) + (A[1] - e[1]) * -np.sin(h) if s < 2 else 0.; o[n] = round(float(np.degrees(np.arcsin(np.clip((lift(m) - ref[s]) * H / back, -1, 1)))), 1) if back > .01 else 0.
    return o


def pupils(b):
    """描いた瞳のまん中（左右）m。瞳の画像の中心を、瞳の部品の貼り方から戻す"""
    o = []
    for s in "RL":
        p = b.parts[f"L1 | Iris.{s}"]; uv = np.asarray(p.uv, float); d = np.linalg.norm(uv - .5, axis=1); k = np.argsort(d)[:6]; w = 1 / (d[k] + 1e-6); o.append((p.V[k] * w[:, None]).sum(0) / w.sum())
    return np.array(o)


def tall(b, frames):
    """正面の縦横の比：瞳からあご先までの高さ ÷ 左右の瞳の間隔。[(コマ, 元絵, 3D, 3Dの瞳の間隔のずれ mm（＋は離れすぎ）)]
    place は瞳とあご先の両方がいちばん合う大きさを解くので、目が離れすぎていても大きさに吸収され、輪郭のずれは小さく出る。正面は、先にこの比を見る。
    見るのは、基準の設定画（"ratio": true）。無ければ、うつむいていない通常の顔（"level": true）の正面。動画のコマは設定画より縦に長く描かれることがあるので、設定画があればそちらだけを見る（口を開いた顔・うつむいた顔・目を閉じた顔でも比は変わる）"""
    e = pupils(b); h = float(e[:, 2].mean() - np.asarray(b.landmarks["chin"], float)[2]); d = float(abs(e[1, 1] - e[0, 1])); o = []
    key = "ratio" if any(m.get("ratio") for m in frames.values()) else "level"
    for n, m in frames.items():
        if m.get(key) and not m.get("side", 0) and not m.get("mood") and len(m["eyes"]) == 2: E = np.array(m["eyes"], float); r = float((m["chin"][1] - E[:, 1].mean()) / np.linalg.norm(E[1] - E[0])); o.append((n, r, h / d, (d - h / r) * 1000))
    return o


def screen(P, v, nod=0.):
    """点 m → コマの画素。v は place の (向き, 傾き, 画素/mm, ずらし x, y)、nod はうつむき 度"""
    cn, sn = np.cos(np.radians(nod)), np.sin(np.radians(nod)); h = np.radians(v[0]); u, z = P @ [np.sin(h), np.cos(h), 0] * 1000, (P[..., 2] * cn - P @ [np.cos(h), -np.sin(h), 0] * sn) * 1000; t = np.radians(v[1]); return np.stack([(u * np.cos(t) - z * np.sin(t)) * v[2] + v[3], -(u * np.sin(t) + z * np.cos(t)) * v[2] + v[4]], -1)


def place(b, m, fix=True):
    """コマの印 → (向き, 傾き, 画素/mm, ずらし, 表情と補正を入れた肌の点 mm, ずれ mm)"""
    from scipy.optimize import least_squares
    from ..film import marks
    from ..film.face import solve
    from ..film.view import shown
    nod = float(m.get("pitch", 0.))      # うつむき：カメラを同じ角度だけ上げたのと同じ
    f = b.face; have = set(f.keys); mood = {k: float(v) for k, v in solve(m["mood"], marks=marks(b)).items()} if m.get("mood") else {}; I = [b.parts[f"L1 | Iris.{s}"] for s in "RL"]; ch = int(np.argmin(np.linalg.norm(f.V - np.asarray(b.landmarks["chin"], float), axis=1))); E = np.array(m["eyes"], float); D = np.array(m["chin"], float); s_ = m.get("side", 0)
    def pts(y):      # ここの向き y は、画面の右が奥（本人の左が奥）のとき＋。カメラの向き（film.view.shown）とは符号が逆
        k = mood | ({n: float(x[0]) for n, x in shown(-y, nod, mood).items() if n in have} if fix else {}); g = lambda p: p.V + sum((v * p.keys[n] for n, v in k.items() if n in p.keys), 0 * p.V); return g(f), [g(p).mean(0) for p in I]
    k0 = (D[1] - E[:, 1].mean()) / (1000 * (I[0].V[:, 2].mean() - f.V[ch, 2])); best = None
    for y0 in ({0: (0.,), 1: (15., 35., 55., 70.), 2: (90.,)}[abs(s_)]):
        y0 = y0 * (np.sign(s_) or 1); V, e = pts(y0)
        for _ in range(3):
            A = np.array([*( [e[0] if y0 > 0 else e[1]] if abs(s_) == 2 else e), f.V[ch] * 0 + V[ch]]); G = np.vstack([E, D]); fr = abs(s_) == 1; w = lambda v: ((np.sign(s_) * np.clip(abs(y0) + v[0] * 40, 6., 80.) if fr else y0), v[1], *v[2:]); r = least_squares(lambda v: np.r_[((screen(A, w(v), nod) - G) / v[2]).ravel(), .12 * v[1], .5 * v[0]], [0., 0., k0, D[0], D[1] + A[-1][2] * 1000 * k0], bounds=([-1, -.01 if abs(s_) == 2 else -12, k0 * .7, -1e5, -1e5], [1, .01 if abs(s_) == 2 else 12, k0 * 1.4, 1e5, 1e5]), x_scale=[1, 1, .01, 10, 10]); y0 = w(r.x)[0]; V, e = pts(y0)
            if fr and np.sign(y0) != np.sign(s_): break
        if best is None or r.cost < best[0]: best = (r.cost, (y0, *r.x[1:]), V, float(np.sqrt((r.fun[:-2] ** 2).mean())))
    _, v, V, err = best; return v, screen(V, v, nod), err


def one(b, T, img, m, fix=True):
    """1コマ → dict（向きごとの 赤・青の距離と mm、線の点）"""
    import cv2
    v, P, err = place(b, m, fix); k = v[2]; mo = np.asarray(b.landmarks["mouth"], float); i = int(np.argmin(np.linalg.norm(b.face.V - mo, axis=1))); D = np.array(m["chin"], float); c = np.array([P[i, 0], P[i, 1]]); H = np.linalg.norm(D - np.array(m["eyes"], float).mean(0)); s = m.get("side", 0); c = c - [np.sign(s) * .10 * H, 0]
    S = 2; q = ((P[T] + 200) * S).round().astype(np.int32); h, w = img.shape[:2]; M = np.zeros(((h + 400) * S, (w + 400) * S), np.uint8); [cv2.fillConvexPoly(M, t, 255) for t in q]; g_, _ = cv2.findContours(M, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE); cv2.drawContours(M, g_, -1, 255, -1); ang = np.radians(np.arange(-240., 75., STEP)); o = []
    for a in ang:
        up = -np.sin(a) * -1; ahead = np.cos(a) * (np.sign(s) or 0)      # 見る範囲：口より下は全部。口より上は、奥のほお（真横は鼻まで）だけ。ほかは髪に隠れる
        if not (up < .10 or (ahead > .35 and up < (.80 if abs(s) < 2 else .86))): o.append((np.nan, np.nan)); continue
        d = np.array([np.cos(a), -np.sin(a)]); r = np.arange(.1 * H, 1.3 * H, .25); p = ((c + r[:, None] * d + 200) * S).astype(int); z = (p[:, 0] >= 0) & (p[:, 1] >= 0) & (p[:, 0] < M.shape[1]) & (p[:, 1] < M.shape[0]); on = np.zeros(len(r), bool); on[z] = M[p[z, 1], p[z, 0]] > 0; gap = np.flatnonzero(~on); blue = r[gap[0] - 1] if len(gap) and gap[0] else np.nan; o.append((line(img, c, a, .22 * H, 1.3 * H), blue))
    R = np.array(o); red = R[:, 0].copy()
    for j in range(len(red)):      # 1つだけ飛んだ値は、髪の房や口の線を拾った物
        n = red[max(j - 2, 0):j + 3]; n = n[np.isfinite(n)]
        if np.isfinite(red[j]) and (len(n) < 3 or abs(red[j] - np.median(n)) > .10 * H): red[j] = np.nan
    red[np.abs(R[:, 1] - red) / k > 15] = np.nan      # 15mm を超える所は、髪や目の線を拾っている
    return dict(ang=ang, red=red, blue=R[:, 1], mm=(R[:, 1] - red) / k, c=c, view=v, err=err, scale=k, screen=P)


def corner(T, r, P):
    """奥の目じり〜ほおの線。P は、絵の輪郭線を上から下へ読んだ点（コマの画素）。同じ高さの3Dの肌の縁との差 mm（＋は3Dが外）。目の横は髪・まつ毛が重なり、線を自動では読めないので、frames.json の "far" に点を書いておく"""
    Q, s = r["screen"], np.sign(r["view"][0]); A, B = np.concatenate([T[:, [0, 1]], T[:, [1, 2]], T[:, [2, 0]]]).T; o = []
    for x, y in np.asarray(P, float):
        k = np.flatnonzero((np.minimum(Q[A, 1], Q[B, 1]) <= y) & (np.maximum(Q[A, 1], Q[B, 1]) > y)); w = (y - Q[A[k], 1]) / (Q[B[k], 1] - Q[A[k], 1]); e = Q[A[k], 0] * (1 - w) + Q[B[k], 0] * w; o.append((x, y, (e * s).max() * s if len(k) else np.nan))
    o = np.array(o); return dict(points=o, mm=(o[:, 2] - o[:, 0]) * s / r["scale"])


def compare(project, base=None, only=None, fix=True, b=None):
    from PIL import Image
    P = Path(project); J = json.loads((P / "face/frames.json").read_text("utf8")); b, T = b or head(base or f"{P.name}_face"); o = {}; nod = nods(b, J["frames"])
    for n, m in J["frames"].items():
        if only and n not in only: continue
        m = {"pitch": nod.get(n, 0.)} | m
        img = np.asarray(Image.open(P / J["folder"] / m.get("file", n + ".png")).convert("RGB")); o[n] = one(b, T, img, m, fix) | dict(img=img, nod=m["pitch"], eyes=np.array(m["eyes"], float), chin=np.array(m["chin"], float))
        if m.get("far"): o[n]["far"] = corner(T, o[n], m["far"])
    return b, o


def picture(b, R, out, cols=4, W=560):
    """重ねた図。枠は、目の上からあごの下まで"""
    import cv2
    from PIL import Image, ImageDraw
    from ..core import fonts
    f, g = (fonts.font(n, True, "meiryob.ttc") for n in (17, 15)); O = []
    rim = np.load(ROOT / "assets/base" / b.name / "head.npz") if hasattr(b, "name") and (ROOT / "assets/base" / b.name / "head.npz").is_file() else None
    from scipy.spatial import cKDTree
    eye = [cKDTree(b.face.V).query(rim["V"][rim[f"eye_{s}"]])[1] for s in "LR"] if rim is not None else []
    for n, r in R.items():
        ey, ch = r["eyes"].mean(0), r["chin"]; H = ch[1] - ey[1]; z = W / (2.05 * H); x0, y0 = (ey[0] + ch[0]) / 2 - W / 2 / z, ey[1] - .55 * H; I = Image.fromarray((r["img"] * .62 + 97).clip(0, 255).astype(np.uint8)).transform((W, W), Image.AFFINE, (1 / z, 0, x0, 0, 1 / z, y0), 3); a = np.asarray(I).copy(); at = lambda p: (np.asarray(p) - [x0, y0]) * z; d = np.stack([np.cos(r["ang"]), -np.sin(r["ang"])], 1)
        def poly(L, col):
            p = at(r["c"] + L[:, None] * d); k = np.isfinite(L)
            for i in np.flatnonzero(k[:-1] & k[1:]): cv2.line(a, *(tuple(int(v * 16) for v in p[j]) for j in (i, i + 1)), col, 2, cv2.LINE_AA, 4)
        poly(np.where(np.isfinite(r["red"]) | np.roll(np.isfinite(r["red"]), 2) | np.roll(np.isfinite(r["red"]), -2), r["blue"], np.nan), (25, 90, 215)); poly(r["red"], (215, 30, 35))
        far = abs(r["view"][0]) > 20
        for s, e in zip((1, -1), eye): q = at(r["screen"][e]); (abs(r["view"][0]) < 80 or s * r["view"][0] < 0) and cv2.polylines(a, [(np.r_[q, q[:1]] * 16).astype(np.int32)], False, (25, 90, 215), 1, cv2.LINE_AA, 4)
        if "far" in r: F = r["far"]["points"]; [cv2.polylines(a, [(at(F[:, [c_, 1]]) * 16).astype(np.int32)], False, col, 2, cv2.LINE_AA, 4) for c_, col in ((2, (25, 90, 215)), (0, (215, 30, 35)))]
        I = Image.fromarray(a); D = ImageDraw.Draw(I); D.rectangle((0, 0, W, 24), fill=(255, 255, 255)); D.text((5, 1), f"{n}  向き {r['view'][0]:+.0f}度 うつむき {r.get('nod', 0):+.0f}度  合わせの残り {r['err']:.1f}mm", (20, 20, 25), f)
        for j in range(0, len(r["ang"]), 3):
            if np.isfinite(r["mm"][j]) and abs(r["mm"][j]) < 15: p = at(r["c"] + (max(r["red"][j], r["blue"][j]) + 17 / z) * d[j]); D.text(tuple(p), f"{r['mm'][j]:+.1f}", (0, 125, 30), g, anchor="mm", stroke_width=2, stroke_fill="white")
        O.append(np.asarray(I))
    while len(O) % cols: O.append(np.full_like(O[0], 255))
    a = np.vstack([np.hstack(O[i:i + cols]) for i in range(0, len(O), cols)]); I = Image.new("RGB", (a.shape[1], a.shape[0] + 30), "white"); I.paste(Image.fromarray(a), (0, 30)); D = ImageDraw.Draw(I); x = 6
    for t, c in (("線くらべ", (20, 20, 25)), ("赤＝元絵", (215, 30, 35)), ("青＝3D", (25, 90, 215)), ("緑＝ずれ mm（−は足りない・＋は出すぎ）", (0, 125, 30))): D.text((x, 4), t, c, f); x += int(D.textlength(t, f)) + 22
    I.save(out); return Path(out)


def table(R):
    """場所ごとのまとめ。奥のほお・手前のほお・あご先のまわり"""
    o = []
    for n, r in R.items():
        s = np.sign(r["view"][0]) if abs(r["view"][0]) > 3 else 1; A = np.degrees(r["ang"]); side = np.cos(r["ang"]) * s; low = -np.sin(r["ang"]); P = {"奥のほお": (side > 0) & (low < .35), "奥のあご": (side > .2) & (low >= .35), "あご先": np.abs(side) <= .2, "手前のあご": (side < -.2) & (low >= .2)}; o.append((n, round(r["view"][0]), round(r["err"], 1), {k: (round(float(np.nanmean(r["mm"][m])), 1), round(float(np.nanmax(np.abs(r["mm"][m]))), 1), int(np.isfinite(r["mm"][m]).sum())) for k, m in P.items() if np.isfinite(r["mm"][m]).any() and (low[m] > -.5).any()} | ({"奥の目じり": (round(float(np.nanmean(r["far"]["mm"])), 1), round(float(np.nanmax(np.abs(r["far"]["mm"]))), 1), len(r["far"]["mm"]))} if "far" in r else {})))
    return o


def skin_side(img):
    """真横のコマ（右向き）の、顔の右の縁：行ごとの、輪郭線のまん中の x（無い行は nan）と、肌の範囲"""
    from scipy.ndimage import label
    g = np.asarray(img)[..., :3].astype(int); r, gg, b = g[..., 0], g[..., 1], g[..., 2]; l, n = label((r > 215) & (r - b > 12) & (gg > 175) & (r - gg < 60) & (r - b < 75)); H, W = l.shape; c = np.bincount(l[int(H * .55):int(H * .85), int(W * .45):].ravel(), minlength=n + 1); c[0] = 0; k = l == c.argmax(); lum = g.sum(2) / 3; R = np.full(H, np.nan)
    for i in np.flatnonzero(k.any(1)):      # 肌の右端から、暗い線の始まりと終わりを探す
        t = x = int(np.flatnonzero(k[i]).max())
        while t < min(x + 6, W - 2) and lum[i, t] > 150: t += 1
        u = t
        while u < min(t + 9, W - 2) and lum[i, u] <= 170: u += 1
        if u > t: R[i] = (t + u) / 2
    return R, k


def sides(files, height=61.7, z=np.arange(-1, 60, 1.)):
    """動画の真横のコマから、横顔の線を読む。files: ["動画.mp4:98-124:3", …]（コマの範囲と間隔）。戻り値：(高さ mm, 動画ごとの「鼻先とあごの前を結ぶ線」からの出 mm)。頭の傾きの違いは、この線を基準にすると消える"""
    import cv2
    out = []
    for s in files:
        m = re.fullmatch(r"(.+?):(\d+)-(\d+)(?::(\d+))?", str(s)); c = cv2.VideoCapture(m[1]); P = []
        for f in range(int(m[2]), int(m[3]) + 1, int(m[4] or 3)):
            c.set(cv2.CAP_PROP_POS_FRAMES, f); ok, g = c.read()
            if not ok: break
            R, k = skin_side(g[..., ::-1]); H = len(R); y = np.arange(H); w = (y > H * .55) & (y < H * .82) & np.isfinite(R); ny = y[w][np.argmax(R[w])]; nx = R[w].max(); u = H / 720; low = [np.flatnonzero(k[:, x] & (y > ny)) for x in range(int(nx - 120 * u), int(nx - 85 * u))]; cy = max(v.max() for v in low if len(v)) + 2 * u; mm = height / (cy - ny); q = np.isfinite(R); P.append((np.interp(cy - z / mm, y[q], R[q]) - nx) * mm)
        p = np.median(P, 0); lo = np.interp(3, z, p); out.append(p - lo * (height - z) / (height - 3))
    return z, np.array(out)


def main(a=None):
    import argparse, time
    p = argparse.ArgumentParser(prog="python -m halo.face.trace", description="顔の線くらべ（赤＝元絵、青＝3D、緑＝ずれ mm）"); p.add_argument("project"); p.add_argument("--base"); p.add_argument("--out"); p.add_argument("--only"); p.add_argument("--plain", action="store_true", help="角度の補正なし"); p.add_argument("--mouth", action="store_true", help="口の線を重ね、口角と下の縁のずれを mm で出す"); p.add_argument("--side", nargs="+", metavar="動画:始-終", help="動画の真横のコマ（右向き）から横顔の線を読み、3Dと比べる。look.json の lips.side.line に書ける表も出す"); a = p.parse_args(a); t = time.time()
    if a.mouth:
        from .trace_mouth import run
        run(a.project, a.base, a.only.split(",") if a.only else None, not a.plain, a.out); return
    if a.side:
        from ..core.base import Base
        from .lips import side_line
        z, E = sides(a.side); q = json.loads((Path(a.project) / "face/look.json").read_text("utf8")).get("lips", {}).get("side"); b = Base(a.base or f"{Path(a.project).name}_face"); h, e, _, H = side_line(b); mo = (float(b.landmarks["mouth"][2]) - float(b.landmarks["chin"][2])); mine = np.interp(np.interp(z, [0, (q or {}).get("seam", mo * 61.7 / H), 61.7], [0, mo, H]), h, e) * 61.7 / H; m = E.mean(0)
        print("高さmm  見本（動画ごと）  平均  3D  差   ※ 鼻先とあごを結ぶ線からの出。＋は前"); [print(f"{v:5.0f}  " + " ".join(f"{x:5.1f}" for x in E[:, i]) + f"  {m[i]:5.1f} {mine[i]:5.1f} {mine[i] - m[i]:+5.1f}") for i, v in enumerate(z) if v >= 3 and int(v) % 2]
        print("line:", json.dumps([[int(v), round(float(m[i]), 2)] for i, v in enumerate(z) if v >= 3 and int(v) % 2])); return
    b, R = compare(a.project, a.base, a.only.split(",") if a.only else None, not a.plain); f = picture(b, R, a.out or Path(a.project) / "face/線くらべ.png")
    for n, y, e, q in table(R): print(f"{n:<8}{y:+4d}度 残り{e}mm  " + "  ".join(f"{k} 平均{v[0]:+.1f}/最大{v[1]:.1f}" for k, v in q.items()))
    [print(f"正面の縦横の比（瞳→あご先 ÷ 瞳の間隔）{n}：元絵 {r:.3f}・3D {g:.3f}　瞳の間隔が {d:+.1f}mm" + ("　← 目が離れすぎ・顔が縦に短い" if d > 3 else "　← 目が寄りすぎ・顔が縦に長い" if d < -3 else "")) for n, r, g, d in tall(b, json.loads((Path(a.project) / "face/frames.json").read_text("utf8"))["frames"])]
    nod = {n: r["nod"] for n, r in R.items() if r.get("nod")}; nod and print("うつむき（通常の顔との差）", "  ".join(f"{n} {v:+.0f}度" for n, v in nod.items()))
    print("図", f, f"{time.time() - t:.1f}秒")


if __name__ == "__main__": main()
