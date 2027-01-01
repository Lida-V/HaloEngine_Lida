# Copyright (c) 2026 Lida
"""唇の造形。口もとの網目だけを細かくし、正面の法線の絵から、上唇の張り出しと巻き込み・下唇のふくらみ・その下のくぼみを起こす。
  lips.sculpt(name, project, q)     素体 name を書き換える。戻り値は測った量
  lips.paint(S, project, q)         肌の図 S（style の st["skin"]）へ、グレーの絵の唇の陰影を淡く塗る。アニメ調は影が2段なので、形だけでは唇の丸みが色に出ない
q は look.json の "lips"。省いた値は SET。頭全体を解く面（skin.py）は、口の合わせ目のそばを使わず、まん中の線しか絵へ合わせないので、唇はここで作る"""
import json
from pathlib import Path
import numpy as np
from ..core.geom import Tree, ss, weld

SET = dict(edge=1.3, near=13., amount=1., up=32, down=40, wide=22, steep=2.2, keep=.02, seat=2., shade=.55, tone=(.93, .72, .70), light=.35, normal=dict(mouth=.35, mouth_r=(.10, .24), soft_mouth=.02, post_mouth=0.))
# edge 網目の細かさ mm、near 細かくする範囲（口の縁から mm）、amount 起伏の強さ、up・down・wide 使う範囲（合わせ目から上・下、口角から外。画素）、steep 傾きの上限、keep 今の面への引き寄せ、seat 合わせ目を今の奥行きに留める強さ、shade 塗る陰影の濃さ、tone いちばん暗い所の色（肌に掛ける）、light 明るい側の強さ、normal 描画で顔の面の向きを丸い形へ寄せる強さ（shade/edit.py の FACE。標準のままだと、唇の起伏が描画で消える）


def _split(f, rim, edge, near, times=2):
    """口の縁から near の中の、edge より長い辺を割る。縁どうしの間に足した点は、まっすぐな真ん中へ置く（丸みを足すと、閉じた口が開く）"""
    from scipy.spatial import cKDTree
    from ..modeling import split_edges
    at_same = lambda V: np.unique(np.round(np.asarray(V, float) * 1e6).astype(np.int64), axis=0, return_inverse=True)[1].ravel()      # 肌と口の中は、同じ場所に別々の点を持つ。片側だけ割ると、すき間があく
    on = np.isin(at_same(f.V), at_same(f.V)[rim])
    for _ in range(times):
        skin = np.zeros(len(f.V), bool); skin[f.T[np.isin(f.mat, [i for i, m in enumerate(f.mats) if m.kind == "skin"])]] = True; same = at_same(f.V); skin = np.bincount(same, skin)[same] > 0; away = ~skin | (cKDTree(f.V[on]).query(f.V)[0] > near)
        s = split_edges(f.V, f.T, f.mat, None, edge, weld=weld(f.V, 1e-6), protected=away)
        if s is None: break
        a, b = s.parents.T; n = len(f.V); V = s.vertices; flat = on[a] & on[b]; V[n:][flat] = (V[a] + V[b])[flat] / 2; at = {k: s.interpolate(getattr(f, k, None)) for k in ("uv", "col", "ink", "ridge", "wind")}
        if f.weld is not None: f.weld = np.r_[f.weld, f.weld.max() + 1 + np.unique(np.sort(f.weld[s.parents], axis=1), axis=0, return_inverse=True)[1].ravel()]
        f.W = {k: s.interpolate(x) for k, x in f.W.items()}; f.keys = {k: s.interpolate(x) for k, x in f.keys.items()}; f.V, f.T, f.mat, f.quads = V.astype(np.float32), s.triangles, np.asarray(f.mat)[s.source], None; on = np.r_[on, flat]
        for k, v in at.items(): setattr(f, k, v)
    return on


def paint(S, project, q=None):
    import cv2
    from . import calib
    q = SET | dict(q or {}); P = Path(project); sh = json.loads((P / "face/shape.json").read_text("utf8")); v = calib.Views(P); G = v.panel(sh["sheet"], sh["front"], "gray").astype(np.float32).mean(-1); n = Views_n(v, sh); ax, y0, half = sh["axis"], sh["mouth"]["y"][0], sh["mouth"]["half"]; sn = _seam(n[..., 1], ax, half, y0); X = np.abs(np.arange(G.shape[1]) - ax); line = np.polyval(sn, np.minimum(X, half * .95)); o = np.arange(G.shape[0])[:, None] - line
    # 合わせ目の黒い線は、口の線が受け持つ。上下のすぐ外の明るさで埋める
    a = 4; rr = np.arange(G.shape[0])[:, None] * np.ones_like(X); near = (np.abs(o) < a) & (X < half * 1.15); src = np.where(o < 0, line - a, line + a); F = cv2.remap(G, np.broadcast_to(np.arange(G.shape[1]), G.shape).astype(np.float32), src.astype(np.float32), 1); G = np.where(near, F, G); G = (G + cv2.warpAffine(G, np.float32([[-1, 0, 2 * ax], [0, 1, 0]]), G.shape[::-1], borderMode=cv2.BORDER_REPLICATE)) / 2
    up = cv2.GaussianBlur(G, (0, 0), 2.); d = up - cv2.GaussianBlur(G, (0, 0), 26); e = np.hypot(np.where(o < 0, X / (half * 1.0), X / (half * .95)), np.where(o < 0, o / 20, o / 36)); d = d * (1 - ss(.35, 1., e)); dark, lit = np.clip(-d / 45, 0, 1), np.clip(d / 45, 0, 1)
    R = S["ratio"]; h, w = R.shape[:2]; ez, _ = S["eye"]; u = S["chin"] - ez; k = (sh["profile"]["chin"][1] + 1.5 - sh["iris"]["center"][1]) / u; yy, xx = np.mgrid[:h, :w].astype(np.float32); mx = (ax + (xx - S["eyemid"]) * k).astype(np.float32); my = (np.polyval(sn, 0) + (yy - S["mouth"]) * k).astype(np.float32); D, L = (cv2.remap(x.astype(np.float32), mx, my, 1, borderValue=0) for x in (dark, lit))
    S["ratio"] = (R * (1 - q["shade"] * D[..., None] * (1 - np.array(q["tone"], np.float32))) * (1 + q["shade"] * q["light"] * .1 * L[..., None])).astype(np.float32)


def _seam(ny, ax, half, y0):
    """法線の絵の、唇の合わせ目の行（まん中からの列ごと）：下を向いた面から上を向いた面へ変わる所"""
    y0 = int(round(y0)); c = np.arange(0, int(half * .9)); r = np.arange(y0 - 12, y0 + 12); a = (ny[r][:, (ax + c).astype(int)] + ny[r][:, (ax - c).astype(int)]) / 2; j = np.argmax(a[2:] - a[:-2], 0) + 1; return np.polyfit(c, r[j], 2)


def sculpt(name, project, q=None):
    import scipy.sparse as sp
    from scipy.sparse.linalg import spsolve
    from . import calib, lipline, style
    from ..core.base import Base
    q = SET | dict(q or {}); P = Path(project); sh = json.loads((P / "face/shape.json").read_text("utf8")); lk = json.loads((P / "face/look.json").read_text("utf8")); k = lk["mm_per_px"] / 1000; ax, y0, half = sh["axis"], sh["mouth"]["y"][0], sh["mouth"]["half"]
    up, lo = lipline.rims(style.Body(name)); b = Base(name); f = b.face; m0 = len(f.V); on = _split(f, np.r_[up, lo], q["edge"] / 1000, q["near"] / 1000); V = f.V.astype(float); mid = float(b.landmarks["chin"][1]); row = lambda z: lk["chin_row"] - (z - lk["chin_z"] / 1000) / k
    # 絵の向き（左右の平均）を、網目の口の縁を基準にした格子へ
    n = Views_n(calib.Views(P), sh); R = V[on]; rc = np.polyfit(np.abs(R[:, 1] - mid) / k, row(R[:, 2]), 4); sn = _seam(n[..., 1], ax, half, y0); H, W = q["up"] + q["down"] + 1, half + q["wide"] + 1; c = np.arange(W); base = np.polyval(rc, np.minimum(c, half)); shift = np.polyval(sn, np.minimum(c, half * .9)) - base; o = np.arange(-q["up"], q["down"] + 1)[:, None]; rows = base + o
    from scipy.ndimage import map_coordinates as mc
    take = lambda ch, sg: mc(n[..., ch], [rows + shift, np.broadcast_to(ax + sg * c, rows.shape)], order=1); N = np.stack([(take(0, 1) - take(0, -1)) / 2, (take(1, 1) + take(1, -1)) / 2, (take(2, 1) + take(2, -1)) / 2], -1); s = np.clip(N[..., :2] / np.maximum(N[..., 2:], .2), -q["steep"], q["steep"]); gz, gy = -s[..., 1], -s[..., 0]
    skin = np.isin(f.mat, [i for i, m in enumerate(f.mats) if m.kind == "skin"]); t = Tree(V, f.T[skin].astype(np.int32)); Q = np.stack([np.full(rows.shape, .5), np.broadcast_to(mid + np.maximum(c, .02) * k, rows.shape), lk["chin_z"] / 1000 + (lk["chin_row"] - rows) * k], -1); d = t.ray(Q.reshape(-1, 3), np.broadcast_to([-1., 0, 0], (H * W, 3)))[0].reshape(H, W); X0 = .5 - d
    # 起伏を解く：上下・左右の隣との差を絵の傾きへ。範囲の端は今の面のまま。合わせ目のすぐそばは傾きが混ざるので使わない
    e = np.hypot(np.maximum(c - half * .55, 0) / (half * .45 + q["wide"]), np.where(o < 0, o / q["up"], o / q["down"])); w = 1 - ss(.55, .97, e); idx = np.arange(H * W).reshape(H, W); A, B, G = [], [], []
    def eq(i, j, g, w_): A.append((i, j)); B.append(g); G.append(w_)
    U, D_ = gz.copy(), gz.copy(); z0 = q["up"]; U[z0 - 1:] = gz[z0 - 2]; D_[:z0 + 3] = gz[z0 + 3]; pair = np.where(o[1:] <= 0, (U[1:] + U[:-1]) / 2, (D_[1:] + D_[:-1]) / 2)      # 合わせ目へは、上唇は上側の、下唇は下側の傾きのままつなぐ
    w1 = np.sqrt(w[1:] * w[:-1]); eq(idx[:-1], idx[1:], pair * k * q["amount"] + (X0[:-1] - X0[1:]) * (1 - q["amount"]), w1)      # 行が下がると z が下がる
    zz = np.diff(rows, axis=1); w2 = np.sqrt(w[:, 1:] * w[:, :-1]) * .6 * (np.abs(o) > 1.2); eq(idx[:, 1:], idx[:, :-1], ((gy[:, 1:] + gy[:, :-1]) / 2 - (gz[:, 1:] + gz[:, :-1]) / 2 * zz) * k * q["amount"] + (X0[:, 1:] - X0[:, :-1]) * (1 - q["amount"]), w2)
    M, r, a = [], [], 0; I, J, D = [], [], []
    for (i, j), g, w_ in zip(A, B, G): u = i.ravel(); v = j.ravel(); ww = np.broadcast_to(w_, i.shape).ravel(); z = a + np.arange(len(u)); I += [z, z]; J += [u, v]; D += [ww, -ww]; r.append(((g - (X0.ravel()[u] - X0.ravel()[v]).reshape(i.shape)).ravel()) * ww); a += len(u)
    # 合わせ目は、奥行きがなめらかな弧（4次）になる所へ留める。でこぼこのままだと、見上げたときに口の線が波打つ
    hold = (q["keep"] + 3 * (1 - w) ** 2 + q["seat"] * (o == 0)).ravel(); I.append(a + np.arange(H * W)); J.append(np.arange(H * W)); D.append(hold); fit = np.polyfit(R[:, 1] - mid, R[:, 0], 4); goal = np.zeros((H, W)); arc = (np.polyval(fit, c * k) + np.polyval(fit, -c * k)) / 2; goal[z0, :half] = np.clip(arc - X0[z0], -.0012, .0012)[:half]; r.append((q["seat"] * goal).ravel()); K = sp.csr_matrix((np.concatenate(D), (np.concatenate(I), np.concatenate(J))), (a + H * W, H * W)); X = spsolve((K.T @ K).tocsc(), K.T @ np.concatenate(r)).reshape(H, W)
    X *= 1 - ss(.9, 1., e)
    # 点へ配る（口の中の面と共有する縁の点も同じだけ動く）
    cc = np.abs(V[:, 1] - mid) / k; oo = row(V[:, 2]) - np.polyval(rc, np.minimum(cc, half)); pts = np.unique(np.r_[np.unique(f.T[skin]), np.flatnonzero(on)]); front = V[pts, 0] > np.nanmin(X0) - .01; pts = pts[front & (cc[pts] < W - 1) & (np.abs(oo[pts] - (q["down"] - q["up"]) / 2) < H / 2)]; dx = mc(X, [oo[pts] + q["up"], cc[pts]], order=1); V1 = V.copy(); V1[pts, 0] += dx
    g = np.unique(np.round(V * 1e6).astype(np.int64), axis=0, return_inverse=True)[1].ravel(); mv = np.zeros(g.max() + 1); mv[g[pts]] = dx
    # 口の中の壁：下がった縁と同じだけ下げ、奥へ向けてなくす。下げないと、壁が唇の前へのぞく
    from scipy.spatial import cKDTree
    wall = np.setdiff1d(np.unique(f.T[~skin]), pts); dist, j = cKDTree(V[on]).query(V[wall], k=4); back = np.minimum(mv[g[on]][j], 0).mean(1) * (1 - ss(.002, .011, dist[:, 0])); mv[g[wall]] = np.where(back < 0, back, mv[g[wall]]); V1[:, 0] = V[:, 0] + mv[g]; f.V = V1.astype(np.float32); b.store(name, name); js = style.DIR / name / "base.json"; info = json.loads(js.read_text("utf8")); info["face_shade"] = q["normal"]; js.write_text(json.dumps(info, ensure_ascii=False, indent=1), "utf8")
    return dict(点=[m0, len(V)], 動かした量_mm=[round(float(dx.min()) * 1000, 2), round(float(dx.max()) * 1000, 2)], 縁_mm=[round(float(v) * 1000, 2) for v in (mv[g[on]].min(), mv[g[on]].max())])


def side_line(b, step=.0005):
    """横顔のまん中の線を「鼻先とあごの前を結ぶ線」からの出 m で返す：(高さ あご先から, 出, 前後 x, 鼻の高さ)。頭の傾きが違う絵とも比べられる"""
    f = b.face; V = f.V.astype(float); L = b.landmarks; c, n, y0 = float(L["chin"][2]), float(L["nose"][2]), float(L["chin"][1]); H = n - c; z = np.arange(.02 * H, H, step); y = np.arange(-.0016, .0017, .0004) + y0; g = np.stack(np.meshgrid(z, y, indexing="ij"), -1).reshape(-1, 2); d = Tree(V, f.T.astype(np.int32)).ray(np.c_[np.full(len(g), .5), g[:, 1], c + g[:, 0]], np.broadcast_to([-1., 0, 0], (len(g), 3)))[0].reshape(len(z), -1)
    x = .5 - d.min(1); m = (np.abs(V[:, 1] - y0) < .01) & (np.abs(V[:, 2] - n) < .2 * H); tip = V[m, 0].max(); lo = 3 / 61.7 * H; return z, x - (tip + (np.interp(lo, z, x) - tip) * (H - z) / (H - lo)), x, H


def side(name, q):
    """横顔の口もとを、見本の横顔の線へ合わせる。sculpt のあとに使う（正面の法線の絵だけでは、唇と鼻の下が前へ出すぎても分からない）。前後だけを動かすので、正面の見え方は変わらない。
    q["side"]: line [[高さ, 出], …] 見本の線（mm。鼻先〜あご先 ＝ height としたときの、鼻先とあごを結ぶ線からの出）、seam 見本で上唇と下唇が出会う高さ、wide [効く幅, 0 になる幅] mm、deep [同じだけ動く深さ, 0 になる深さ] mm、amount 強さ。口の中の部品も一緒に下げる"""
    from scipy.ndimage import gaussian_filter1d, map_coordinates as mc
    from ..core.base import Base
    s = dict(height=61.7, wide=(10, 32), deep=(6, 36), amount=1., ends=(3, 9, 50, 60)) | q["side"]; b = Base(name); f = b.face; z, e, x, H = side_line(b); k = H / s["height"]; c, y0 = float(b.landmarks["chin"][2]), float(b.landmarks["chin"][1]); mo = float(b.landmarks["mouth"][2]) - c; ln = np.array(s["line"], float); at = np.interp(z, [0, mo, H], [0, s["seam"], s["height"]]); w = ss(s["ends"][0], s["ends"][1], at) * (1 - ss(s["ends"][2], s["ends"][3], at)); D = gaussian_filter1d((np.interp(at, ln[:, 0], ln[:, 1]) * k - e) * w, 2.) * s["amount"]
    # いちばん手前の面：ここからの深さで、口の中へ向けて弱める
    ys = np.arange(0, s["wide"][1] + 4, 1.) / 1000; g = np.stack(np.meshgrid(z, ys, indexing="ij"), -1).reshape(-1, 2); F = .5 - Tree(f.V.astype(float), f.T.astype(np.int32)).ray(np.c_[np.full(len(g), .5), y0 + g[:, 1], c + g[:, 0]], np.broadcast_to([-1., 0, 0], (len(g), 3)))[0].reshape(len(z), -1)
    def move(P):
        a, h = np.abs(P[:, 1] - y0) * 1000, P[:, 2] - c; i = (h - z[0]) / (z[1] - z[0]); on = (i >= 0) & (i <= len(z) - 1) & (a < s["wide"][1]) & (P[:, 0] > 0); front = mc(F, [i, a], order=1, mode="nearest"); return np.where(on, np.interp(h, z, D) * (1 - ss(*s["wide"], a)) * (1 - ss(*s["deep"], (front - P[:, 0]) * 1000)), 0.)
    for n, p in b.parts.items():
        if p is f or n.startswith(("Teeth", "Tongue", "Oral", "Gum")): V = p.V.astype(float); V[:, 0] += move(V); p.V = V.astype(np.float32)
    b.store(name, name); r = side_line(Base(name))
    return dict(動かした量_mm=[round(float(D.min()) * 1000, 2), round(float(D.max()) * 1000, 2)], 見本との差_mm=round(float(np.abs((np.interp(at, ln[:, 0], ln[:, 1]) * k - np.interp(z, r[0], r[1])) * w).max()) * 1000, 2))


def Views_n(v, sh):
    n = v.panel(sh["sheet"], sh["front"], "normal").astype(float) / 127.5 - 1; return n / np.maximum(np.linalg.norm(n, axis=-1, keepdims=True), 1e-9)
