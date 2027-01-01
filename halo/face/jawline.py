# Copyright (c) 2026 Lida
"""首を上げたとき・下から見たときの、あごの形と線。look.json の "jaw" で使う（省くと何もしない）。
  chin(b, base, q)  上を向くほど、あごの線が 浅いV → 丸いU → 平ら → 上へ反る弧 と変わる見本の形へ、足りない分だけ直す。項目 AFXF_Low12・AFXF_Low25・AFXF_Low40（重みは film/view.py）
  ink(b, base, q)   耳の下からあご先まで切れない線（部品 Jaw.Line）。輪郭線は、あごと首が前後に離れた所にしか出ないので、斜めに見上げた顔では途中で切れる。
                    ふだんは肌の下へ1本に畳み、25度へ向けて開き、40度へ向けてまた畳む（見本では、上を向ききると、あごの下は線でなく影の境だけになる）。顔の向きを変えたら、奥の側は畳む（輪郭線と二重になるため。AFXF_LowTurn25_<L|R>）
b は顔（style.Body）、base は形だけの頭の名前（区分けと点の番号を読む。細かくした後も、初めの点の番号は変わらない）"""
import numpy as np
from scipy.interpolate import CubicHermiteSpline, PchipInterpolator
from ..core.geom import Tree, ss, unit

SET = dict(chin={12: [[0, 3.3], [4, 3.9], [12, 4.8], [20, 5.5], [28, 7.2], [36, 9.2], [44, 9.6]],
                 25: [[0, -1.4], [4, -.4], [12, 1.9], [20, 4.8], [28, 8.2], [36, 12.5], [44, 14.5]],
                 40: [[0, -15.], [4, -13.], [12, -7.4], [20, -.4], [28, 7.], [36, 14.6], [44, 19.1]]}, rise=30., ear=1.7, slack=.30, mouth={25: .8, 40: 3.}, far=.75, shade=[5., 34., 1., 2.],      # chin 上を向いた角度ごとの、あごの縁の動き [[中央からの横 mm, 正面の顔から下がる量 mm（−は上がる）], …]。見本の動画 face_closeup_look_up_down.mp4 から読んだ値。浅いV → 丸いU → 平ら → 中央が上へ反る弧、と変わる。rise 縁から上へ何 mm までなだらかに動かすか、ear 補正を 0 にする向き（正面から何ラジアン。1.7 で耳の後ろ）、slack 上を向いたときの、あごの裏の中央の傾きの上限（急だと、のどの手前に短い線が出る）、mouth 口角を下げる量 mm（上を向くほど、口の線は 平ら → 上へ反る弧 に見える）、far 斜めで、奥の口角のその動きを戻す割合、shade 斜めに見上げた顔の、奥のほおの下の影 [奥の輪郭までに境が下がる量 mm, あごの縁から上へ届く上限 mm, 肌からの浮き mm（見ている側へ出す。輪郭の外へは出ない）, 畳んだときの沈み mm]
           line=dict(wide=1.2, ear=.8, lift=.40, sink=.18, back=76., start=.29, up=(-.4, 1.2)))      # 線の太さ（あご先・耳の下 mm）、開いたときの浮き、畳んだときの沈み、終わる向き（正面から何度）、start 描き始める所（あご先 0 → 耳の下 1。あご先の近くは輪郭線が出るので、重ねると二重になる）、up あごの縁から面の上をほおの側へ上げる量（描き始め・終わり mm。首に描いた影の境から離さない。離すと、影の境と線の2本に見える）。色は、肌の輪郭線と同じ


def setting(q):
    bad = [k for k in q if k not in SET] + [f"line.{k}" for k in q.get("line", {}) if k not in SET["line"]]
    if bad: raise ValueError(f"jaw に知らない項目があります：{'、'.join(bad)}（使えるのは {'、'.join(SET)}）")
    r = {k: (v | q.get(k, {}) if k == "line" else q.get(k, v)) for k, v in SET.items()}; r.update({n: SET[n] | {int(k): v for k, v in r[n].items()} for n in ("chin", "mouth")}); return r


def edge(base):
    """あごの線から上（区分け 0〜8）と、あごの裏（9）の境の点の番号。本人の右の耳の下 → あご先 → 左の耳の下"""
    from .style import Body
    h = Body(base); V, T = h.V(h.face), h.T(h.face); tri = np.load(h.dir / "head.npz")["tri"]; k = np.round(V * 1e5).astype(np.int64); un, on = np.unique(T[tri == 9]), np.unique(T[(tri >= 0) & (tri < 9)]); have = {tuple(k[i]) for i in un}; seen = {}
    for i in on:
        if tuple(k[i]) in have: seen.setdefault(tuple(k[i]), i)
    e = np.array(sorted(seen.values())); return e[np.argsort(np.arctan2(V[e, 1], V[e, 0] - axis(h)))]


def axis(b): return float(b.info["landmarks"]["nose"][0]) - .131


def _marks(b): L = {k: np.asarray(v, float) for k, v in b.info["landmarks"].items()}; return L["eye"] * [1, 0, 1], L["chin"], L["mouth"]


def curve(b, e, deg, K=0., grid=np.linspace(0, 46, 24)):
    """deg 度（下からは −）で正面を見たときの、あごの縁の高さ mm（瞳から。左右の平均）。grid は中央からの横の距離 mm"""
    eye, _, _ = _marks(b); a = np.radians(deg); up = np.array([-np.sin(a), 0, np.cos(a)]); V = b.V(b.face).astype(float); X = V[e] + (K[e] if np.ndim(K) else 0); m = np.abs(np.degrees(np.arctan2(V[e][:, 1], V[e][:, 0] - axis(b)))) < 100; X = X[m]; h = (X - eye) @ up * 1e3; y = X[:, 1] * 1e3; f = lambda s: np.interp(grid, *_mono(s * y, h)); return (f(1) + f(-1)) / 2


def _mono(y, h): o = np.argsort(y); y, h = y[o], h[o]; k = np.r_[True, np.diff(y) > .05]; return y[k], h[k]


def goal(b, e, moves, grid=np.linspace(0, 46, 24)):
    """目標：正面の顔のあごの線を、表の量だけ下げた線"""
    P = np.array(moves, float); return curve(b, e, 0, grid=grid) - PchipInterpolator(P[:, 0], P[:, 1])(np.clip(grid, P[0, 0], P[-1, 0]))


def _slack(b, V, slope):
    """あごの裏の中央を、奥へ slope より急に上がらない面へ下ろす量 (n,3)。首の面は上下にすべるだけで、下へ 0 になる"""
    L = b.info["landmarks"]; c = np.asarray(L["chin"], float); T = b.T(b.face); X = c[0] - np.arange(.004, .056, .002); O = np.c_[X, 0 * X, 0 * X + c[2] - .055]; t, _ = Tree(V, T).ray(O, np.broadcast_to([0, 0, 1.], O.shape)); z = O[:, 2] + t; ok = np.isfinite(z) & (np.abs(z - c[2]) < .03); X, z = X[ok], z[ok]; n = int(np.argmax(z)) + 1; X, z = X[:n], z[:n]; k = int(np.argmin(z)); down = np.zeros(n); lim = z[k]
    for i in range(k + 1, n): lim = min(z[i], lim + slope * (X[i - 1] - X[i])); down[i] = z[i] - lim
    amt = np.interp(-V[:, 0], -X, down) * (V[:, 0] < X[k]) * (V[:, 2] < c[2] + .025) * (1 - ss(.008, .024, np.abs(V[:, 1]))) * ss(.010, .030, V[:, 2] - (c[2] - .042)) * ss(X[-1] - .030, X[-1] - .012, V[:, 0]); return -amt[:, None] * np.array([0, 0, 1.])


def _corner(P, m, half, mm, up):
    """口角を下げる動き。m 口のまん中、half 口の半分の幅"""
    r = np.hypot(np.clip(np.abs(P[:, 1]) - half, 0, None), P[:, 2] - m[2]); return -(np.minimum(np.abs(P[:, 1]) / half, 1.) ** 2 * (1 - ss(.004, .022, r)) * (P[:, 0] > m[0] - .035) * mm / 1e3)[:, None] * up


def chin(b, base, q):
    from .style import Body
    from .makeup import above_neck
    q = setting(q); f = b.face; e = edge(base); grid = np.linspace(0, 46, 24); V = b.V(f).astype(float); cx = axis(b); on = np.abs(np.degrees(np.arctan2(V[e, 1], V[e, 0] - cx))) < 100; ze = PchipInterpolator(*_mono(np.abs(V[e][on, 1]) * 1e3, V[e][on, 2]))      # 横の位置ごとの、縁の高さ
    az = lambda P: np.arctan2(np.abs(P[:, 1]), P[:, 0] - cx); rad = lambda P: np.hypot(P[:, 0] - cx, P[:, 1]); o = e[np.argsort(az(V[e]))]; K0 = b.key(f, "AFXF_Low25") if "AFXF_Low25" in b.keys(f) else 0 * V; out = float(q["chin"][25][-1][0]); R = {}; got = {}; m = np.asarray(b.info["landmarks"]["mouth"], float); half = float(np.abs(b.V("Mouth.Line")[:, 1]).max()); lift = {25: q["mouth"][25], 40: q["mouth"][40] - q["mouth"][25]}
    for name, deg in (("AFXF_Low25", 25), ("AFXF_Low40", 40), ("AFXF_Low12", 12)):      # 25度は全部、40度は 25度に足す分、12度は 25度の約半分に足す分（重みは film/view.py）
        K = K0 if deg == 25 else got[25] * min(deg / 25, 1)
        a = np.radians(-deg); up = np.array([-np.sin(a), 0, np.cos(a)]); now = curve(b, e, -deg, K, grid); d = now - goal(b, e, q["chin"][deg], grid); d = PchipInterpolator(grid, d); A, Y = az(V[o]), np.abs(V[o, 1]) * 1e3; a0 = float(np.interp(out - 3, *_mono(Y[A < 1.], A[A < 1.]))); v0 = float(d(out - 3)); s0 = (v0 - float(d(out - 7))) / (a0 - float(np.interp(out - 7, *_mono(Y[A < 1.], A[A < 1.])))); turn = CubicHermiteSpline([a0, q["ear"]], [v0, 0], [s0, 0])      # 下へ伸ばす量。角から先は、縁が後ろへ回って横の位置では表せないので、正面からの角度で、折れ目なく耳の下の 0 まで続ける（角で急に 0 にすると、そこで線が寝て角ばる）
        def move(P, skin):
            yy = np.abs(P[:, 1]) * 1e3; w = ss(out - 9, out - 3, yy); ang = az(P); zz = ze(np.clip(yy, 0, 43)) * (1 - w) + np.interp(ang, A, V[o, 2]) * w; amt = (d(np.clip(yy, 0, 46)) * (1 - w) * (1 - ss(1.47, 2.13, ang)) + np.where(ang < a0, d(np.interp(ang, A, Y)), turn(np.clip(ang, a0, q["ear"]))) * w) * (1 - ss(0, q["rise"], (P[:, 2] - zz) * 1e3)); r = np.interp(az(P), az(V[o]), rad(V[o])) - rad(P); amt = amt * np.where(P[:, 2] < zz - .0008, 1 - ss(-.004, .026, r), 1.) * ss(.044, .060, rad(P)) * above_neck(b, P) if skin else amt; return -amt[:, None] / 1e3 * up
        D = move(V, True); D = D + (_slack(b, V + K + D, q["slack"]) if deg == 25 else 0) + (_corner(V, m, half, lift[deg], up) if deg > 12 else 0); new = K + D if deg == 25 else D
        for n in b.names:
            if n == f: b.put(n, None, {name: new})
            elif n.startswith(("Mouth", "Teeth", "Tongue", "Lip", "Cheek")):
                k = move(b.V(n), False) + (_corner(b.V(n), m, half, lift[deg], up) if deg > 12 else 0); k = k + (b.key(n, name) if name in b.keys(n) else 0)
                if np.abs(k).max() > 1e-6: b.put(n, None, {name: k})
        got[deg] = K + D; K = got[deg]; R[deg] = dict(前=np.round(now[[0, 5, 10, 15, 20]], 1).tolist(), 後=np.round(curve(b, e, -deg, K, grid)[[0, 5, 10, 15, 20]], 1).tolist())
    return R


def thin(b):
    """見上げた口の線の端を細くする：下から見ると、線の帯の下の面まで見えて、口角だけが太い塊になる"""
    from .fair import posed
    n = "Mouth.Line"; V = b.V(n).astype(float); x = np.abs(V[:, 1]); x = x / x.max()
    for deg, k in ((25, .3), (40, .5)):
        a = np.radians(-deg); up = np.array([-np.sin(a), 0, np.cos(a)]); y = posed(b, n, (0, -deg, 0)) @ up; g = np.linspace(0, 1, 25); lo, hi = (np.array([f(y[np.abs(x - c) < .05]) for c in g]) for f in (np.min, np.max)); d = -((y - np.interp(x, g, (lo + hi) / 2)) * k * ss(.55, .95, x))[:, None] * up
        b.put(n, None, {f"AFXF_Low{deg}": b.key(n, f"AFXF_Low{deg}") + d})      # 40度は、25度で細くした後の姿から測るので、足す分だけが入る


def far_corner(b, q):
    """斜めに見上げた顔では、奥の口角を下げる動きを戻す（項目 AFXF_LowTurn25・40_<L|R>）。戻さないと、奥の口角だけが折れて垂れる"""
    q = setting(q); f = b.face; m = np.asarray(b.info["landmarks"]["mouth"], float); half = float(np.abs(b.V("Mouth.Line")[:, 1]).max())
    for tag, g in (("L", -1), ("R", 1)):      # _L は本人の左から見るとき。奥は右の側
        for n in b.names:
            if n != f and not n.startswith(("Mouth", "Teeth", "Tongue", "Lip", "Cheek")): continue
            Q = b.V(n); far = ss(0, .004, Q[:, 1] * g)[:, None]
            for name, deg, c in ((f"AFXF_LowTurn25_{tag}", 25, q["mouth"][25]), (f"AFXF_LowTurn40_{tag}", 40, q["mouth"][40] - q["mouth"][25])):
                r = np.radians(-deg); back = -_corner(Q, m, half, c, np.array([-np.sin(r), 0, np.cos(r)])) * far * q["far"]
                if np.abs(back).max() > 1e-6: b.put(n, None, {name: (b.key(n, name) if name in b.keys(n) else 0) + back})


def shade(b, base, q, view=(36, -40)):
    """斜めに見上げた顔の、奥のほおの下の影（部品 Jaw.Shade）。首に描いた影の境はあごの縁なので、斜めではあご先で縦に切れて、奥のほおの下だけが明るく残る。見本の影は、奥の輪郭までひと続き。
    肌の形は動かさず、肌と同じ面に影の色の面を重ねる。ふだんはあごの縁の下へ畳んで肌の中へ沈め、項目 AFXF_LowFar40_<L|R> で開く"""
    from .fair import _axes, posed
    drop, most, lift, sink = setting(q)["shade"]; f = b.face; e = edge(base); V, T = b.V(f).astype(float), b.T(f); T = T[np.isin(b.kind(f), ("skin", "skin_plain"))]; cx = axis(b); az = np.degrees(np.arctan2(V[e, 1], V[e, 0] - cx)); o = np.argsort(az); tr = Tree(V, T); A = np.linspace(-20, 104, 83); H = np.r_[-2.5, 0., np.arange(.06, 2., .06), np.arange(2., most + 2.01, .5)]; C, R = len(A), 10; X_, F_, keys, U = [], [], {}, []; have = [k for k in b.keys(f) if not k.startswith(("AFXF_LowTurn40", "AFXF_LowFar40"))]; g2 = np.exp(-((np.arange(C)[:, None] - np.arange(C)) / 2.5) ** 2); g2 /= g2.sum(1, keepdims=True); got = {}
    for s_, (tag, g) in enumerate((("L", -1), ("R", 1))):
        a = np.radians(A * g); r = np.stack([np.cos(a), np.sin(a), 0 * a], 1); z0 = np.interp(A * g, az[o], V[e[o], 2]); O = np.stack([cx + .3 * r[:, None, 0] + 0 * H, .3 * r[:, None, 1] + 0 * H, z0[:, None] + H / 1e3], 2); hit, t = tr.ray(O.reshape(-1, 3), np.repeat(-r, len(H), 0) + 0.); X0 = (O.reshape(-1, 3) - np.repeat(r, len(H), 0) * hit[:, None]).reshape(C, len(H), 3); rim = np.stack([np.interp(A * g, az[o], V[e[o], d]) for d in range(3)], 1); X0[:, 1] = rim; X0[:, 0] = rim - r * 2.5e-3 - [0, 0, .5e-3]; X0, t = tr.near(X0.reshape(-1, 3)); w = _bary(V, T[t], X0)      # いちばん下の2列は、あごの縁の点と、その裏へ 2.5mm 回り込んだ点
        at = lambda D: (D[T[t]] * w[..., None]).sum(1).reshape(C, len(H), 3)
        P = posed(b, f, (view[0] * -g, view[1], 0)); _, up, _ = _axes(b, (view[0] * -g, view[1])); a_, p_ = np.radians((view[0] * -g, view[1])); eye = np.array([np.cos(p_) * np.cos(a_), np.cos(p_) * np.sin(a_), np.sin(p_)]); up = up if up[2] > 0 else -up; Y = at(P) @ up * 1e3; k0 = int(np.argmin(np.abs(H))); peak = Y[np.argmin(np.abs(A)), k0]; k1 = np.argmin(np.abs(A + 16)); want = np.maximum(np.where(A < A[k1], -1e3, Y[k1, k0] + (peak - drop - Y[k1, k0]) * np.clip((A - A[k1]) / 76, 0, 1)), Y[:, k0] + .7 * ss(-19, -9, A) * (1 - ss(20, 40, A)))      # 見た目の高さで決める（あごの裏は平らに近く、立体の高さ 1mm が、面の上では 8mm にもなる）
        h = np.array([H[k0 + np.argmax(y[k0:] >= w_)] if (y[k0:] >= w_).any() else most for y, w_ in zip(Y, want)]); raw = np.clip(h, 0, most); h = np.minimum(np.clip(g2 @ raw, 0, most), raw) * (1 - ss(74, 100, A)); v = np.linspace(0, 1, R); hh = np.c_[np.full(C, -2.5), np.linspace(0, 1, R - 1)[None] * h[:, None]]
        pick = lambda G: np.stack([np.stack([np.interp(hh[i], H, G[i, :, d]) for d in range(3)], 1) for i in range(C)]); smooth = lambda N: unit(np.einsum("ij,jkl->ikl", g2, N)); nrm = lambda G: smooth(unit(np.cross(np.gradient(G, axis=0), np.gradient(G, axis=1))) + 1e-9); skin, now = pick(at(V)), pick(at(P)); N = nrm(np.where(hh[..., None] > -9, now + np.array([0, 0, 1e-6]) * v[None, :, None], now)); N = N * np.sign((N * r[:, None]).sum(2).mean()); foot = np.repeat(skin[:, :1], R, 1); n0 = t.reshape(C, len(H))[:, 0]; n0 = np.cross(V[T[n0, 1]] - V[T[n0, 0]], V[T[n0, 2]] - V[T[n0, 0]]); n0 = unit(g2 @ unit(n0))      # 肌の向きに沿って奥へしまう（横へ引くだけだと、平らに近いあごの裏では肌の外に残る）
        shut = foot - np.repeat(n0[:, None], R, 1) * sink / 1e3; total = shut.copy(); wt = {k: x for k, x in _weights(view[0] * -g, view[1]).items() if abs(x) > 1e-6}
        for k in have:
            D = np.repeat(pick(at(b.key(f, k)))[:, :1], R, 1); total = total + D * wt.get(k, 0.)
            if np.abs(D).max() > 2e-6: keys.setdefault(k, [np.zeros((C * R, 3))] * 2); keys[k] = [D.reshape(-1, 3) if i == s_ else x for i, x in enumerate(keys[k])]
        keys[f"AFXF_LowFar40_{tag}"] = [(now + eye * lift / 1e3 * (A > -18)[:, None, None] + np.where((A > -18)[:, None, None], 0, -.0008) * N - total).reshape(-1, 3) if i == s_ else np.zeros((C * R, 3)) for i in range(2)]
        i, j = np.meshgrid(np.arange(C - 1), np.arange(R - 1), indexing="ij"); q0 = (i * R + j).ravel(); F = np.concatenate([np.stack([q0, q0 + R, q0 + R + 1], 1), np.stack([q0, q0 + R + 1, q0 + 1], 1)]); Z = now.reshape(-1, 3); c = np.cross(Z[F[:, 1]] - Z[F[:, 0]], Z[F[:, 2]] - Z[F[:, 0]]); F = F[:, ::-1] if (c * np.repeat(r, R, 0)[F[:, 0]]).sum() < 0 else F; X_.append(shut.reshape(-1, 3)); F_.append(F + s_ * C * R); got[tag] = np.round(h[[8, 20, 32, 44]], 1).tolist()
    m0 = next(m for m in b.p(f)["mats"] if m == "Skin.Head"); uv = b.z[f"{b.i(f)}_uv"].astype(float); n = _size(b); k = np.flatnonzero((np.abs(uv[:, 1] * n - 1690) < 2) & (uv[:, 0] * n > 1000) & (uv[:, 0] * n < 1512)); dark = uv[k[np.argmax(uv[k, 0])]] if len(k) else uv[e[0]]
    X = np.concatenate(X_); b.drop(["Jaw.Shade"]); b.material("Skin.Shade", "skin_plain", b.info["materials"][m0]["image"], b.info["materials"][m0]["color"], False); b.add("Jaw.Shade", X, np.concatenate(F_), "Skin.Shade", np.tile(dark, (len(X), 1)), {k: np.concatenate(v) for k, v in keys.items()}); return got


def _weights(yaw, pitch):
    from ..film.view import weights
    return {k: float(np.ravel(v)[0]) for k, v in weights(yaw, pitch).items()}


def _size(b):
    from PIL import Image
    return Image.open(b.dir / b.info["images"]["skin"]).size[0]


def _path(b, e, q, n=97):
    """線を通す所：あごの縁をなめらかにし、面の上をほおの側へ up だけ上げた曲線。(点, あご先 0 → 耳の下 1)"""
    f = b.face; V, T = b.V(f).astype(float), b.T(f); T = T[np.isin(b.kind(f), ("skin", "skin_plain"))]; tr = Tree(V, T); az = np.degrees(np.arctan2(V[e, 1], V[e, 0] - axis(b))); C = V[e][np.abs(az) < q["back"]]; l = np.r_[0, np.cumsum(np.linalg.norm(np.diff(C, axis=0), axis=1))]; s = np.linspace(-1, 1, n); g = np.exp(-((s[:, None] - s) / .03) ** 2); g /= g.sum(1, keepdims=True); P = np.stack([PchipInterpolator(l / l[-1] * 2 - 1, C[:, k])(s) for k in range(3)], 1); P = g @ ((P + P[::-1] * [1, -1, 1]) / 2)
    for _ in range(5): P, i = tr.near(P); N = unit(np.cross(V[T[i, 1]] - V[T[i, 0]], V[T[i, 2]] - V[T[i, 0]])); m = np.cross(unit(np.gradient(P, axis=0)), unit(g @ N)); P = g @ (P + unit(m * np.sign(m[:, 2].mean())) * ((q["up"][0] + (q["up"][1] - q["up"][0]) * np.clip((np.abs(s) - .45) / .55, 0, 1) ** 2) / 5e3)[:, None])
    return tr.near(P)[0], np.abs(s)


def _bary(V, F, P): a, e1, e2, p = V[F[:, 0]], V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]], P - V[F[:, 0]]; A, B, C, D, E = ((x * y).sum(1) for x, y in ((e1, e1), (e1, e2), (e2, e2), (p, e1), (p, e2))); k = np.maximum(A * C - B * B, 1e-24); v, w = (C * D - B * E) / k, (A * E - B * D) / k; return np.stack([1 - v - w, v, w], 1)


def ink(b, base, q, color="#4a221d"):
    q = setting(q)["line"]; f = b.face; e = edge(base); P, s = _path(b, e, q); n = len(P); V, T = b.V(f).astype(float), b.T(f); T = T[np.isin(b.kind(f), ("skin", "skin_plain"))]; t = Tree(V, T); _, i = t.near(P); w = _bary(V, T[i], P); at = lambda D: (D[T[i]] * w[..., None]).sum(1); wide = np.interp(s, (0, .75, 1), (q["wide"], q["wide"], q["ear"])) * np.sqrt(np.clip((1 - s) / .06, 0, 1)) * ss(q["start"] - .10, q["start"] + .15, s) / 1e3; first = np.interp(s, (0, .75, 1), (q["wide"], q["wide"], q["ear"])) * np.sqrt(np.clip((1 - s) / .06, 0, 1)) * ss(.04, .16, s) / 1e3      # first は、少しだけ（12度）上を向いたときの太さ。まだVの線がはっきり出るので、あご先の近くから描く
    def frame(D): X = V + D; c = np.cross(X[T[i, 1]] - X[T[i, 0]], X[T[i, 2]] - X[T[i, 0]]); g = np.exp(-((np.arange(n)[:, None] - np.arange(n)) / 3.) ** 2); g /= g.sum(1, keepdims=True); N = unit(g @ unit(c)); p = P + at(D); d = unit(np.gradient(g @ p, axis=0)); return p, N, unit(np.cross(N, d))
    def strip(D, o, wide=wide): p, N, m = frame(D); m = m * np.sign((m * [0, 0, -1.]).sum(1).mean()); return np.concatenate([p + N * ((q["lift"] * o - q["sink"] * (1 - o)) / 1e3) + m * (wide * o * k)[:, None] for k in (-.5, .5)])
    def facing(D, wide, deg=12.): p, N, m = frame(D); a = np.radians(-deg); eye = np.array([np.cos(a), 0, np.sin(a)]); m = unit(np.cross(unit(np.gradient(p, axis=0)), eye)); m = m * np.sign((m * [0, 0, -1.]).sum(1).mean()); return np.concatenate([p + N * q["lift"] / 1e3 + m * (wide * k)[:, None] for k in (-.15, .85)])      # 見ている側へ向けた帯（肌に寝かせると、浅い見上げでは細くしか見えない）
    rest = strip(0 * V, 0.); keys = {}
    for k in b.keys(f):
        D = b.key(f, k)
        if k == "AFXF_Low25": keys[k] = strip(D, 1.) - rest
        elif np.abs(at(D)).max() > 2e-6: keys[k] = np.tile(at(D), (2, 1))
    shut = strip(b.key(f, "AFXF_Low25"), 0.) - rest - keys["AFXF_Low25"]; keys["AFXF_Low40"] = keys.get("AFXF_Low40", 0) + shut; side = np.tile(np.linspace(-1, 1, n), 2)
    for k, g in (("L", 1), ("R", -1)): keys[f"AFXF_LowTurn25_{k}"] = keys.get(f"AFXF_LowTurn25_{k}", 0) + shut * ss(-.08, .04, -g * side)[:, None]
    if "AFXF_Low12" in b.keys(f): keys["AFXF_Low12"] = facing(12 / 25 * b.key(f, "AFXF_Low25") + b.key(f, "AFXF_Low12"), first) - rest - 12 / 25 * keys["AFXF_Low25"]      # 12度でもう開ききる（25度へ向けて少しずつ開くだけだと、見本では線が続く12度で、途中から消える）
    if "AFXF_Low12" in keys:
        D12 = 12 / 25 * b.key(f, "AFXF_Low25") + b.key(f, "AFXF_Low12"); off = strip(D12, 0.) - rest - 12 / 25 * (keys["AFXF_Low25"] + shut) - keys["AFXF_Low12"]
        for k, g in (("L", 1), ("R", -1)): keys[f"AFXF_LowTurn12_{k}"] = keys.get(f"AFXF_LowTurn12_{k}", 0) + off * ss(-.08, .04, -g * side)[:, None]      # 奥の側では、線が輪郭からはみ出して波打って見えるので畳む
    j = np.arange(n - 1); F = np.concatenate([np.stack([j, j + n, j + n + 1], 1), np.stack([j, j + n + 1, j + 1], 1)]); X = rest + keys["AFXF_Low25"]; c = np.cross(X[F[:, 1]] - X[F[:, 0]], X[F[:, 2]] - X[F[:, 0]]); N = np.r_[frame(0 * V)[1], frame(0 * V)[1]]; F[(c * N[F[:, 0]]).sum(1) < 0] = F[(c * N[F[:, 0]]).sum(1) < 0][:, ::-1]
    from PIL import Image
    b.drop(["Jaw.Line"]); Image.new("RGB", (8, 8), tuple(int(color[i:i + 2], 16) + 27 for i in (1, 3, 5))).save(b.dir / "jaw.png"); b.info["images"]["jaw"] = "jaw.png"; b.material("Jaw.Line", "line", "jaw");      # 絵の無い線の材質は、組み立てのときに決まった色へ替わる。27：光を受けない絵は、輪郭線より暗く画面に出る分
    b.add("Jaw.Line", rest, F, "Jaw.Line", np.zeros((2 * n, 2)), keys); return dict(点=2 * n, 長さ_mm=round(float(np.linalg.norm(np.diff(P, axis=0), axis=1).sum() * 1e3), 1))
