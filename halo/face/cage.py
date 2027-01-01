# Copyright (c) 2026 Lida
"""設定画の線から、顔と頭の立体を作る（設計は docs/顔ツール設計.md の 4.3・4.4）。

    C = Cage("projects/lida", body)      body: halo.body.build の結果（首の輪と頭の置き場所を使う）
    h = C.solve()                        blank.Head（点・四角・表情）。C.marks が 3D の目印
    C.report                             方向ごとの、絵の外形との差 mm

projects/<名前>/face/shape.json に、回転シートの上の名前つきの線（画素。1コマ 1024）を書く。シートは向きが分かっていて、縮尺がどのコマも同じ物。
  "axis": 回転の軸の横の位置  "line": 絵の外形の線の太さの半分  "outline": {コマ: 強さ}  "profile": 真横の横顔の節（鼻の付け根・鼻の下・唇の合わせ目・あご先。鼻先は自動）
  "eye_upper"・"eye_lower": 正面の、本人の左の目の開き（目頭 → 目尻）  "mouth": 口の半分の幅と、線の高さ（中央 → 口角）  "jaw_top": あごの線が耳の下に着く高さ  "nape": 後ろの首の付け根の高さ  "side_y": 真横の高さ → 正面の高さ  "neck_low": 首の外形を使う下の端  "shift": 頭を前（＋）へずらす mm（書かなければ、耳が肩の関節の真上に来る所。stand）（首との前後の関係を絵に合わせる）
  "jaw": あごの開き方を標準（expr.JAW）から変えるときだけ書く。ratio あご先の下がり÷唇の開き、teeth、drop_mm、open_mm
  "oral": 口の中の見せ方を標準（oral.SET）から変えるときだけ書く。upper・open・lower・tongue・depth
1. 網目：quad.retopo の並び。あごの列は、あご先から耳の下・うなじへ通す（seat）
2. 形：網目の決まった列を、絵の線へ長さの割合で結ぶ。頭骨と頬は、各方向の外形へ、線に直角な向きだけ結ぶ。ほかの点は、動かした量がなめらかになる位置（バイラプラシアン）
3. 正面が決めるのは左右と高さ、真横は前後。首の輪は動かさない"""
import json
from pathlib import Path
import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import splu
from scipy.spatial import cKDTree
from ..core.geom import Tree, ss, tris, unit
from . import blank as B, expr, quad as Q
from .calib import COLORS, Views
PX = 1024


def share(P): l = np.r_[0, np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))]; return l / l[-1]


def along(P, t):
    """折れ線 P の、長さの割合 t の点"""
    P = np.asarray(P, float); l = np.r_[0, np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))]; return np.stack([np.interp(np.asarray(t) * l[-1], l, P[:, k]) for k in range(P.shape[1])], 1)


def seat(V, F, rows, fixed, tree, rounds=3):
    """列の点を rows {点: 行き先} へ、頭の面の上で滑らせる。まわりの点もならして付いて行く。fixed は動かさない"""
    n = len(V); A = B._nb(F, n); deg = np.asarray(A.sum(1)).ravel(); on = deg > 0; L = sp.diags(np.maximum(deg, 1)) - A; V = V.copy(); k = np.array(list(rows)); P = np.array([rows[i] for i in k]); hold = ~on; hold[fixed] = True; hold[k] = True; f, g = np.flatnonzero(~hold), np.flatnonzero(hold); K = (L @ L + .02 * L).tocsr(); S = splu(K[f][:, f].tocsc()); G = K[f][:, g]
    for r in range(rounds): D = np.zeros((n, 3)); D[k] = (P - V[k]) / (rounds - r); D[f] = S.solve(-(G @ D[g])); V += D; V[f] = tree.near(V[f])[0]
    return V


class Cage:
    leaned = False
    def __init__(s, folder, body, shape=None):
        s.dir = Path(folder); s.q = shape or json.loads((s.dir / "face/shape.json").read_text("utf8")); s.body = body; s.V = Views(folder); q = s.q; m = body.face_marks; s.yaw = [c["yaw"] for c in s.V.sheet(q["sheet"])["cams"]]; s.ze, s.zc = float(m["eye_L"][2]), float(m["chin"][2]); s.lab = {i: s.V.label(q["sheet"], i) for i in range(len(s.yaw))}; N = list(COLORS); s.id = {n: N.index(n) for n in N}
        y, x = np.nonzero(s.lab[q["front"]] == s.id["skin"]); s.cy = float(y.max()) - q["line"]; s.ey = q["iris"]["center"][1]; s.k = (s.ze - s.zc) / (s.cy - s.ey) * q.get("scale", 1.); s.x0 = float(np.asarray(m["nose_bridge"])[0]) - (q["profile"]["root"][0] - q["axis"]) * s.k; s.report = {}; s.sh = np.array([q["shift"] / 1000 if "shift" in q else s.stand(), 0, 0])
    def stand(s):
        """頭を前後へずらす量 m。自然に立ったとき耳が肩の関節の真上に来る所へ置く（設定画は首が前へ倒れて描かれることがあるので、体との前後は絵から取らない）。作品の form.json が肩と頭を動かす分も数える"""
        x = np.nonzero(s.lab[s.q["side"]] == s.id["ear"])[1]; ear = s.x0 + s.r((x.min() + x.max()) / 2); p = np.asarray(s.body.rig.b["UpperArm.L"]["head"], float); at = p[0]; f = s.dir / "form.json"
        for v in (json.loads(f.read_text("utf8")) if f.is_file() else []):
            if "posture" in v: from ..body.form import table; t = table(v["posture"]["z"], v["posture"]["x"]); at += float(t(p[2:3])[0]) - v["posture"].get("head", 0) / 1000
            elif "arms" in v: at -= v["arms"].get("back", 0) / 1000
        return float(at - ear)

    # 絵 → 骨格の座標
    def z(s, y): return s.zc + (s.cy - np.asarray(y, float)) * s.k
    def r(s, x): return (np.asarray(x, float) - s.q["axis"]) * s.k      # 軸からの、画面の右向きの距離
    def side(s, p):
        """真横の横顔の点 → (前後, 高さ)。"side_y" があれば、真横の絵の高さを正面の絵の高さへ直してから読む（口の線は、向きで数mm違う高さに描かれる）"""
        p = np.asarray(p, float); m = np.array(s.q.get("side_y", [[0, 0], [1, 1]]), float); return s.lean(np.c_[s.x0 + s.r(p[:, 0]), s.z(np.interp(p[:, 1], m[:, 0], m[:, 1]) if len(m) > 2 else p[:, 1])])

    def under(s, X):
        """正面から見て、あごの線より下へ出る面を、線まで上げる（あご先の前の面は、なめらかさで箱形に丸まり、あご先の両脇にこぶが出る）。幅は 0.8mm でなだらかに効かせる"""
        if not s.q.get("front_width"): return X
        J, _ = s.jawline(); o = np.argsort(J[:, 1]); X = np.array(X, float); y = np.abs(X[:, 1]); e = np.interp(y, J[o, 1], J[o, 2]) + .0002 - X[:, 2]; w = .0008; X[:, 2] += w * np.logaddexp(0, e / w) * (y < J[:, 1].max()) * ss(s.x0 + .010, s.x0 + .026, X[:, 0]) * (e < .012) * ss(0, .002, y); return X

    def lean(s, X, on=None):
        """顔の下側を後ろへ引く（横顔が、鼻の下からあご先へ向けて引っこむ）。設計値 "lean": [[瞳からあご先までの割合, 引く量 mm], …]。面を解いた後（s.leaned）から効く。後ろの方（あごの角・首）は動かさない"""
        if not (s.leaned if on is None else on): return X
        X = np.array(X, float); d = s.drop(X)
        t = np.array(s.q.get("lean") or [[0, 0], [1, 0]], float).T; X[:, 0] -= np.interp((s.ze - X[:, -1]) / (s.ze - s.zc), *t) / 1000 * ss(s.x0 - .030, s.x0 + .040, X[:, 0]); X[:, -1] -= d; return X

    def drop(s, X):
        """鼻と口を下げる量 m。設計値 "drop": [[瞳からあご先までの割合, 下げる量 mm], …]。顔のまん中（左右 22mm まで）に全部、45mm の外で 0"""
        t = s.q.get("drop")
        if not t: return np.zeros(len(X))
        y = np.abs(X[:, 1]) if X.shape[1] == 3 else np.zeros(len(X)); return np.interp((s.ze - X[:, -1]) / (s.ze - s.zc), *np.array(t, float).T) / 1000 * (1 - ss(.022, .045, y)) * ss(s.x0 + .005, s.x0 + .030, X[:, 0])

    def contour(s, i, step=16):
        """i コマの頭の外形（耳・首・まつ毛のそばを除く）→ (画素の点, 外向き)。線の太さの分だけ内側"""
        import cv2
        m = s.lab[i]; fg = ((m >= 0) & (m != s.id["lash"])).astype(np.uint8); fg = cv2.morphologyEx(fg, cv2.MORPH_OPEN, np.ones((7, 7), np.uint8)); c, _ = cv2.findContours(fg, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE); c = max(c, key=cv2.contourArea)[:, 0].astype(float); bad = (m == s.id["ear"]).astype(np.uint8); d = cv2.distanceTransform(1 - bad, cv2.DIST_L2, 5)
        g = np.stack([np.convolve(np.r_[c[-5:, k], c[:, k], c[:5, k]], np.ones(11) / 11, "valid") for k in (0, 1)], 1); t = np.roll(g, -4, 0) - np.roll(g, 4, 0); n = unit(np.c_[t[:, 1], -t[:, 0]]); u = (g + n * 5).round().astype(int).clip(0, PX - 1); n *= np.where(fg[u[:, 1], u[:, 0]] > 0, -1, 1)[:, None]; k = np.arange(0, len(g), step); at = g[k].round().astype(int).clip(0, PX - 1); k = k[(d[at[:, 1], at[:, 0]] > 18) & (g[k, 1] < s.q.get("neck_low", s.cy + 6))]; return g[k] - n[k] * s.q["line"], n[k]

    # 網目
    def net(s):
        m = s.body.face_marks; T = tris(s.body.F)[0]; c = s.q["counts"]; h = s.h = B.head(s.body.V, T, m, density="fine", **c); s.idx, _, _, s.L = Q.layout(**c, half=len(h.ring) // 2); s.n0 = len(s.idx); R, W = s.L["R"], s.L["W"]; g = lambda i, j: s.idx[("g", i, j)]; V = h.V; pt = h.patch; s.skin = np.unique(h.F[pt < 10]); s.face = np.unique(h.F[pt < 9]); s.twin = cKDTree(V).query(V * [1, -1, 1])[1]
        s.jaw = [g(R[5], j) for j in range(W + 1)]; a, b = s.jawline(); T0 = tris(h.F[pt < 10])[0]; tree = Tree(V.copy(), T0); C = np.array([.012, 0, 0]); az = np.arctan2(V[s.jaw, 1], V[s.jaw, 0] - C[0]); ta = np.r_[np.arctan2(a[:, 1], a[:, 0] - C[0]), np.pi]; tz = np.r_[a[:, 2], s.z(s.q["nape"])]; o = np.argsort(ta); zt = np.interp(az, ta[o], tz[o]); D = np.c_[np.cos(az), np.sin(az), np.zeros(len(az))]; O = np.c_[np.full(len(az), C[0]), np.zeros(len(az)), zt] + D * .3; t, _ = tree.ray(O, -D); P = O - D * t[:, None]; q = np.stack([np.interp(az, ta[:-1][np.argsort(ta[:-1])], a[np.argsort(ta[:-1]), c]) for c in range(3)], 1); front = az < ta[:-1].max(); P[front] = tree.near(q[front])[0]; P[0] = V[s.jaw[0]]; P[-1, 1] = 0
        rows = {}
        for v, p in zip(s.jaw, P):
            if np.isfinite(p).all(): rows[v] = p; rows[int(s.twin[v])] = p * [1, -1, 1]
        half = [i for i in s.skin if abs(V[i, 1]) < 2e-5]; fix = np.unique(np.r_[h.ring, h.eye["L"], h.eye["R"], h.mouth, [i for i in half if V[i, 0] > .05 and V[i, 2] > s.zc - .001]]); fix = np.setdiff1d(fix, list(rows)); s.before = V.copy(); V = seat(V, h.F[pt < 10], rows, fix, tree); V[half, 1] = 0; h.V[s.skin] = V[s.skin]; s.az = az; return h

    def jawline(s):
        """あごの線（あご先 → 耳の下）の 3D。左右は正面、前後は真横の、肌と首の色の境から"""
        f, d = s.lab[s.q["front"]], s.lab[s.q["side"]]; Y = np.arange(s.q["jaw_top"], int(s.cy) - 1, 4); w = np.array([np.ptp(np.flatnonzero(f[y] == s.id["skin"])) / 2 for y in Y]); w = np.convolve(np.pad(w, 3, "edge"), np.ones(7) / 7, "valid") + s.q["axis"] - s.q["line"]
        if s.q.get("front_width"): t_, w_ = np.array(s.q["front_width"], float).T; h_ = s.ze - s.zc; at_ = (s.ze - s.z(Y)) / h_; w = np.where((at_ >= t_.min()) & (at_ <= t_.max()), np.interp(at_, t_, w_) * h_ / s.k + s.q["axis"], w)
        e = []      # 左右の平均（絵のあごは、頭の軸から数画素ずれている）
        for y in Y: q = np.flatnonzero(d[y] == s.id["neck"]); k = np.flatnonzero(d[y] == s.id["skin"]); k = k[k > (q.max() if len(q) else 0)]; e.append(k.min() if len(k) else np.nan)
        e = np.array(e, float); ok = np.isfinite(e); Y, w, e = Y[ok], w[ok], np.maximum.accumulate(e[ok]); P = np.c_[s.x0 + s.r(e), s.r(w), s.z(Y)][::-1]; tip = np.array([s.x0 + s.r(s.q["profile"]["chin"][0]), 0, s.z(s.cy)]); P = np.r_[tip[None], P[P[:, 0] < tip[0] - .004]]
        # 左右をつないだ1本の曲線として、長さに沿ってならす（読み取りの段と、あご先の角を消す）
        Q_ = np.r_[P[:0:-1] * [1, -1, 1], P]; t = np.r_[0, np.cumsum(np.linalg.norm(np.diff(Q_, axis=0), axis=1))]; t -= t[len(P) - 1]; g = np.arange(-t[-1], t[-1], .0005); F_ = np.stack([np.interp(g, t, Q_[:, k]) for k in range(3)], 1); r = s.q.get("jaw_smooth", 3.) / .5; k_ = np.exp(-.5 * (np.arange(-int(3 * r), int(3 * r) + 1) / r) ** 2); k_ /= k_.sum(); m = len(k_) // 2; ext = np.r_[2 * F_[0] - F_[m:0:-1], F_, 2 * F_[-1] - F_[-2:-m - 2:-1]]; F_ = np.stack([np.convolve(ext[:, k], k_, "valid") for k in range(3)], 1); i = t[len(P) - 1:]; P = np.stack([np.interp(i, g, F_[:, k]) for k in range(3)], 1); P[0, 1] = 0.; P[:, 2] += (tip[2] - P[0, 2]) * np.exp(-i / (.004 * s.q.get("jaw_smooth", 3.))); return s.lean(P), w

    # 網目を面へ載せる
    def solve(s):
        h = s.net(); s.eyeball(); s.skin_(); s.slim(); s.leaned = True; s._move(s.under(s.lean(s.surf.P()))); s.surf.mesh(); s.lips(); q = s.q; V0 = h.V.copy(); n = len(V0); Fs = h.F[h.patch < 10]; used = np.zeros(n, bool); used[s.skin] = True; A = B._nb(Fs, n); deg = np.asarray(A.sum(1)).ravel(); L = sp.diags((deg > 0) * 1.) - sp.diags(1 / np.maximum(deg, 1)) @ A; K = (L.T @ L).tocsr(); fix = []      # (点, 向き, 値, 強さ)
        def pin(i, d, v, w): fix.append(([int(i)], [1.], np.asarray(d, float), float(v), w))
        X, Y, Z = np.eye(3); g = lambda i, j: s.idx[("g", i, j)]; R, ring = s.L["R"], s.L["ring"]
        # 真横：中心線を、鼻の付け根・鼻先・鼻の下・唇・あご先の間で結ぶ
        c, _ = s.contour(q["side"], 3); c = c[(c[:, 0] > q["axis"] + 40)]; b_ = (c[:, 1] // 3).astype(int); c = c[[np.flatnonzero(b_ == v)[c[b_ == v, 0].argmax()] for v in np.unique(b_)]]; c = c[c[:, 1].argsort()]; pr = q["profile"]; tip = c[(c[:, 1] > pr["root"][1]) & (c[:, 1] < pr["base"][1])]; tip = tip[tip[:, 0].argmax()]; s.tip = tip; cut = lambda a, b: np.r_[[a], c[(c[:, 1] > a[1] + 2) & (c[:, 1] < b[1] - 2)], [b]]
        mid = [int(i) for i in s.skin if abs(V0[i, 1]) < 2e-5]; ms = set(mid); mo = [int(i) for i in h.mouth]
        def walk(i, up):
            o = [i]
            while True:
                k = [j for j in A[o[-1]].indices if j in ms and j not in o and j not in mo]
                if not k: return o
                o.append(max(k, key=lambda j: V0[j, 2] * (1 if up else -1)))
        up, lo = walk(mo[0], True), walk(mo[len(mo) // 2], False); up = up[:int(np.argmax(V0[up, 2])) + 1]; near = lambda I, z: min(range(1, len(I)), key=lambda k: abs(V0[I[k], 2] - z)); m = s.body.face_marks
        a = max(range(near(up, m["nose_bridge"][2])), key=lambda k: V0[up[k], 0]); b = near(up[:a], m["nose_base"][2]) if a > 2 else 1; t = near(up, m["nose_bridge"][2]); e = lo.index(s.jaw[0]) if s.jaw[0] in lo else max(range(1, len(lo)), key=lambda k: .6 * V0[lo[k], 0] - V0[lo[k], 2])
        def lay(I, P, w=8.):
            for i, (x, z) in zip(I, s.side(along(P, share(V0[I])))): pin(i, X, x, w); pin(i, Z, z, w); pin(i, Y, 0, w)
        lips, base, root, chin = (np.array(pr[k], float) for k in ("lips", "base", "root", "chin")); lay(up[:b + 1], cut(lips, base)); lay(up[b:a + 1], cut(base, tip)); lay(up[a:t + 1], cut(tip, root)[::1] if tip[1] < root[1] else cut(root, tip)[::-1]); lay(lo[:e + 1], cut(lips, chin)); s.mids = dict(up=up, lo=lo, tip=up[a], base=up[b], root=up[t], chin=lo[e])
        for i in mid:
            if i not in up[:t + 1] and i not in lo[:e + 1]: pin(i, Y, 0, 8.)
        # 正面：目と口の縁
        from .parts import upper
        for sd, f in (("L", 1), ("R", -1)):
            for low, line in ((False, q["eye_upper"]), (True, q["eye_lower"])):
                i = upper(h, sd, True)[0] if low else upper(h, sd)[0]; P = along(line, share(V0[i]))
                for v, (x, y) in zip(i, P): pin(v, Y, f * s.r(x), 8.); pin(v, Z, s.z(y), 8.)
        w = np.abs(V0[mo, 1]).max()
        for v in mo: a_ = abs(V0[v, 1]) / w; pin(v, Y, np.sign(V0[v, 1]) * a_ * q["mouth"]["half"] * s.k, 6.); z_ = s.z(np.interp(a_, [0, .35, .7, 1], q["mouth"]["y"])); pin(v, Z, z_ - s.drop(np.array([[1., 0., z_]]))[0], 6.)
        # あごの線
        J, _ = s.jawline(); l = np.r_[0, np.cumsum(np.linalg.norm(np.diff(V0[s.jaw], axis=0), axis=1))]; az = np.arctan2(J[:, 1], J[:, 0] - .012); o = np.argsort(az)
        for v, z_ in zip(s.jaw[1:], s.az[1:]):
            if z_ > az.max(): break
            P = [np.interp(z_, az[o], J[o, c_]) for c_ in range(3)]
            for f, u in ((1, v), (-1, int(s.twin[v]))):
                for d_, val in zip((X, Y, Z), P): pin(u, d_, val * (f if d_ is Y else 1), 5.)
        for v in h.ring:
            for d_ in (X, Y, Z): pin(v, d_, V0[v] @ d_, 30.)
        def rows_(con):
            I, J_, S_, y = [], [], [], []
            for k, (i, c_, D, v, w) in enumerate(con):
                for a_, b_ in zip(i, c_):
                    for d_ in range(3):
                        if abs(D[d_]) > 1e-9: I.append(k); J_.append(3 * a_ + d_); S_.append(b_ * D[d_] * w)
                y.append(v * w)
            return sp.csr_matrix((S_, (I, J_)), (len(con), 3 * n)), np.array(y)
        lu = lambda G: splu(G.tocsc(), permc_spec="MMD_AT_PLUS_A", diag_pivot_thresh=0, options=dict(SymmetricMode=True)); keep = np.repeat(np.where(used, .002, 1.), 3); M, y = rows_(fix); V = V0 + lu(sp.kron(K * 6., sp.eye(3)) + sp.diags(keep) + M.T @ M * .3).solve(M.T @ (y - M @ V0.ravel()) * .3).reshape(-1, 3); V = (V + V[s.twin] * [1, -1, 1]) / 2
        # 面の上でならす。目・口の縁、中心線、あごの線は、決めた所から動かさない
        on = np.zeros(n, bool); on[s.face] = True; on = on | on[s.twin]; V[on] = s.surf.at(V[on]); held = np.unique([i[0] for i, *_ in fix]); mv = on.copy(); mv[held] = False; keep_ = [s.mids[k] for k in ("tip", "base", "root", "chin")] + mo + [int(v) for v in h.eye["L"]] + [int(v) for v in h.eye["R"]] + s.jaw + [int(s.twin[v]) for v in s.jaw]; mv[mid] = on[mid]; mv[keep_] = False; cl = np.zeros(n, bool); cl[mid] = True; Mn = sp.diags(1 / np.maximum(deg, 1)) @ A; k = np.flatnonzero(mv); c = k[cl[k]]
        yz = {}      # 目と口の縁は、正面から見た位置を変えず、前後だけ面へ載せる
        for i, _c, d_, v, w in fix:
            if abs(d_[0]) < .5 and (i[0] in set(mo) or i[0] in set(h.eye["L"].tolist()) or i[0] in set(h.eye["R"].tolist())): yz.setdefault(i[0], {})[1 if abs(d_[1]) > .5 else 2] = v
        yi = np.array(sorted(yz)); YZ = np.array([[yz[i][1], yz[i][2]] for i in yi]); O = np.c_[np.full(len(yi), .35), YZ]; t_, _ = s.surf.tree.ray(O + [0, 1e-6, 1e-6], np.broadcast_to([-1., 0, 0], O.shape)); F0 = np.c_[.35 - t_, YZ]; tip_ = V[s.jaw[0]].copy()
        for _ in range(40):
            V[yi] = F0; D = Mn @ V - V; V[k] += .5 * D[k]; V[c, 1] = 0; V[on] = s.surf.at(V[on])
        V[yi] = F0
        # あご先：面はなめらかさで丸まるので、あごの列だけ絵の線へ戻し、まわりへなだらかに広げる
        az_ = np.arctan2(V[s.jaw, 1], V[s.jaw, 0] - .012); dl = np.zeros((n, 3)); jr = []
        for v, z_ in zip(s.jaw, az_):
            if z_ > az.max() * .62: break      # 耳の近くは面のまま（読んだ線は左右と前後を別の絵から取っていて、後ろほど外へ出る）
            P = np.array([np.interp(z_, az[o], J[o, c_]) for c_ in range(3)]); w_ = np.clip((az.max() * .62 - z_) / .35, 0, 1); dl[v] = (P - V[v]) * w_; dl[s.twin[v]] = dl[v] * [1, -1, 1]; jr += [v, int(s.twin[v])]
        lay_ = B._layers(A, np.array(jr), 5); s.chin_move = float(np.abs(dl).max() * 1000); src = np.array(jr); q_ = np.flatnonzero((lay_ >= 1) & (lay_ <= 5) & used & ~np.isin(np.arange(n), np.r_[mo, h.eye["L"], h.eye["R"]])); near__ = cKDTree(V[src]).query(V[q_])[1]; dl[q_] = dl[src[near__]] * np.array([1, .72, .45, .22, .08, .02])[lay_[q_]][:, None]
        for _ in range(14): dl[q_] += .6 * (Mn @ dl - dl)[q_]      # 戻す量のほうを、まわりとならす（形をならすと、あご先だけがとげに残る）
        V += dl; V[mid, 1] = 0
        # 首：あごのすぐ下の段は面に載せ、そこから首の輪までをなめらかにつなぐ
        h.V = V; s.V0 = V0; s.finish(); V = h.V; neck = used & ~on; V[~neck] += s.sh; W_ = s.L["W"]; ringp = h.V[h.ring]; pin3 = []
        C_ = s.surf.C + s.sh
        for j in range(W_ + 1):      # 頭の中心から見た向きを、あごの線から首の輪まで回して、面に載せる
            v0 = s.jaw[j]; low = V0[g(R[-1], j)]; low = ringp[np.linalg.norm(V0[h.ring] - low, axis=1).argmin()]; a0, a1 = unit(V[v0] - C_), unit(low - C_)
            for i_ in range(1, 6): t_ = i_ / 8; v = g(R[5] + i_, j); d_ = unit(a0 * (1 - t_) + a1 * t_); V[v] = s.surf.at((s.surf.C + d_ * .1)[None])[0] + s.sh; V[s.twin[v]] = V[v] * [1, -1, 1]; pin3 += [v, int(s.twin[v])]
        still = np.isin(np.arange(n), np.r_[h.ring, pin3]); f = np.flatnonzero(neck & ~still); g_ = np.flatnonzero(used & ~np.isin(np.arange(n), f)); Kn = (L.T @ L).tocsr(); V[f] = lu(Kn[f][:, f] + sp.eye(len(f)) * 1e-9).solve(-(Kn[f][:, g_] @ V[g_])); q3 = np.array(pin3); body_ = np.flatnonzero(neck & ~np.isin(np.arange(n), h.ring))
        for _ in range(3): V[body_] += .5 * (Mn @ V - V)[body_]
        R5 = R[5]; e_ = np.nonzero(s.lab[q["side"]] == s.id["ear"])[1]; front = s.x0 + s.r(e_.max()) + s.sh[0]; near_ = np.unique([w_ for i in range(R5 - 4, R5 + 5) for j in range(12, W_ + 1) if ("g", i, j) in s.idx for w_ in (g(i, j), s.twin[g(i, j)])]); k_ = .6 * (1 - ss(front - .002, front + .022, V[near_, 0]))[:, None]
        for _ in range(25): V[near_] += k_ * (Mn @ V - V)[near_]; V[near_] = V[near_] * (1 - np.minimum(k_ * 2, 1)) + np.minimum(k_ * 2, 1) * (lambda X, w: s.surf.at(X) * (1 - w) + s.rough.at(X) * w)(V[near_] - s.sh, ss(s.x0 - .010, s.x0 - .040, V[near_, :1] - s.sh[0])) + np.minimum(k_ * 2, 1) * s.sh      # 耳の下からうなじ：列が折り返さないように、面の上でならす
        zj = np.maximum.accumulate(J[:, 2]) + np.arange(len(J)) * 1e-7      # あごの線の高さ（下 → 上）
        # あごのすぐ下の面は、正面から見てあごの線より下へ出さない
        o_ = np.argsort(J[:, 1]); R5_ = s.L["R"][5]
        for d_, a_ in ((1, 1.), (2, 1.), (3, .8), (4, .5)):
            i_ = np.unique([s.idx[("g", R5_ + d_, j)] for j in range(s.L["W"] + 1) if ("g", R5_ + d_, j) in s.idx]); i_ = np.unique(np.r_[i_, s.twin[i_]]); y_ = np.abs(V[i_, 1]); low = np.interp(y_, J[o_, 1], J[o_, 2]) + .0004 * d_ - V[i_, 2]; V[i_, 2] += a_ * np.maximum(low, 0) * (y_ < J[:, 1].max()) * ss(front - .004, front + .012, V[i_, 0])
        V = (V + V[s.twin] * [1, -1, 1]) / 2; V[mid, 1] = 0; h.V = V; s.on = on; s.place(); return h

    def corner(s):
        """目頭と目尻の前後の位置。真横の2方向の、目の開きの端から読む"""
        o = []
        for i, y in enumerate(s.yaw):
            if abs(abs(y) - 90) > 3: continue
            m = np.isin(s.lab[i], [s.id["iris"], s.id["white"]]); x = np.nonzero(m[int(s.ey) - 60:int(s.ey) + 60].sum(0) > 2)[0]; f = 1 if y > 0 else -1; v = np.sort(f * s.r(np.array([x.min(), x.max()]))) + s.x0; o.append(v)
        v = np.mean(o, 0); return dict(out=float(v[0]), **{"in": float(v[1])})

    def eyeball(s):
        """眼球：瞳の前と、目頭・目尻を通る球。まぶたの縁の、面の点も返す（s.lids）"""
        from scipy.optimize import least_squares
        h, q = s.h, s.q; I = q["iris"]; e = s.eyes = s.corner(); g0 = B.RIM_ * h.h; U, D = np.array(q["eye_upper"], float), np.array(q["eye_lower"], float); p = np.array([[s.x0 + s.r(I["side_x"]), s.r(I["center"][0]), s.z(I["center"][1])], [e["out"] - g0, s.r(U[-1][0]), s.z(U[-1][1])], [e["in"] - g0, s.r(U[0][0]), s.z(U[0][1])]]); c0, R0 = h.ball["L"]; p[:, 0] -= q.get("eye_back_mm", 0) / 1000      # 真横の絵は目を前へ寄せて描く。正面・斜めの頬の面と段差が出ない所まで下げる（真横では向きの補正 near_eye で戻す）
        f = lambda v: np.r_[np.linalg.norm(p - [v[0], v[1], v[2]], axis=1) - v[3], .15 * (v[3] - R0), .3 * (v[2] - p[0, 2])]; v = s.ball = least_squares(f, np.r_[c0, R0]).x; h.ball = {"L": (v[:3].copy(), float(v[3])), "R": (v[:3] * [1, -1, 1], float(v[3]))}
        E = np.r_[along(U, np.linspace(0, 1, 12)), along(D, np.linspace(0, 1, 12))[1:-1]]; y, z = s.r(E[:, 0]), s.z(E[:, 1]); s.lids = np.c_[B._on(h.ball["L"], y, z, g0), y, z]

    def finish(s):
        """眼球を合わせ、まぶたの縁・厚み・口の中を付け直して、表情を作る"""
        from .parts import upper
        h, q = s.h, s.q; V, n, A = h.V, len(h.V), B._nb(h.F, len(h.V)); I = q["iris"]; edges = {}
        for sd in "LR":
            r = h.eye[sd]; P = V[r].copy(); nn = B._outward(P); before = P[:, 0].copy()
            for i, w, t in ((r, 0, B.RIM_), (h.back[sd][0], B.BEVEL, B.EDGE), (h.back[sd][1], B.UNDER, B.BACK)): u = P.copy(); u[:, 1:] += nn * w * h.h; u[:, 0] = B._on(h.ball[sd], u[:, 1], u[:, 2], t * h.h); V[i] = u
            lay = B._layers(A, r, 7); dx = np.zeros(n); dx[r] = V[r, 0] - before; on = np.isin(np.arange(n), s.skin); fr = (lay >= 1) & (lay <= 6) & on; dx = B._solve(A, ~fr, dx); V[:, 0] += np.where(fr, dx, 0); k = (lay <= 5) & on & (B._oval(h, sd, V) < 1.42); V[k, 0] = np.maximum(V[k, 0], B._on(h.ball[sd], V[k, 1], V[k, 2], B.RIM_ * h.h)); edges[sd] = np.abs(V[r, 0] - before).max() * 1000
        s.edge = edges; mo = h.mouth; dm = V[mo] - s.V0[mo]
        for a_ in h.bag[1:]:
            if len(a_) == len(dm): V[a_] = s.V0[a_] + dm
        B._seam(V, mo, h.bag[1], h.h, 0.); s.fold = B.unfold(h)
        bk = np.unique(h.F[h.patch == 11]); rest = np.setdiff1d(bk, np.concatenate(h.bag)); V[rest] = s.V0[rest] + dm.mean(0)

    def place(s):
        """できた頭の目印を書き、表情を作る"""
        h, q, V, sh = s.h, s.q, s.h.V, s.sh; I = q["iris"]; h.ball = {k: (c + sh, R) for k, (c, R) in h.ball.items()}; h.rim0 = {k: V[i].copy() for k, i in h.eye.items()}; md = s.mids; m = {k: v for k, v in s.body.face_marks.items()}
        for k, v in m.items():
            if np.shape(v) == (3,): m[k] = np.asarray(v, float) + sh
        y, z = s.r(I["center"][0]), s.z(I["center"][1]); c, R = h.ball["L"]; e = np.array([float(B._on((c, R), y, z, 0.)), y, z]); M = np.array([1, -1, 1.]); m |= dict(nose=V[md["tip"]], nose_base=V[md["base"]], nose_bridge=V[md["root"]], chin=V[md["chin"]], eye_L=e, eye_R=e * M, eyeball_L=c, eyeball_R=c * M, eyeball_radius=R, crown=np.array([V[s.face, 0].mean(), 0, V[s.face, 2].max()])); m["mouth"] = np.array([V[h.mouth, 0].max(), 0, V[h.mouth, 2].mean()])
        x = np.nonzero(s.lab[q["side"]] == s.id["ear"]); ys = [np.nonzero((s.lab[i] == s.id["ear"]).sum(1) > 3)[0] for i, a_ in enumerate(s.yaw) if abs(a_) < 100]; ys = [(v.min(), v.max()) for v in ys if len(v)]; x = (x[0] + int(round(np.mean([a_ + b_ for a_, b_ in ys]) / 2 - (x[0].min() + x[0].max()) / 2)), x[1]); s.ear_y = ys; r = np.array([s.x0 + s.r((x[1].min() + x[1].max()) / 2), 0, s.z((x[0].min() + x[0].max()) / 2)]); r[1] = float(s.surf.at(np.array([[r[0], .09, r[2]]]))[0, 1]); h.ear = (np.ptp(x[0]) * s.k / (.172 * h.h), np.ptp(x[1]) * s.k / (.104 * h.h)); h.ear_box = (s.x0 + s.r(x[1].min()) + sh[0], s.x0 + s.r(x[1].max()) + sh[0], s.z(x[0].max()), s.z(x[0].min())); m["ear_L"] = r + sh; m["ear_R"] = (r + sh) * M; s.marks = m; h.iris = np.array([y, z, I["half"][0] * s.k, I["half"][1] * s.k]); h.jaw_set = {k[:-3] if k.endswith("_mm") else k: v / 1000 if k.endswith("_mm") else v for k, v in q.get("jaw", {}).items()}; h.oral_set = q.get("oral", {}); expr.build(h, lambda k: np.asarray(m[k], float))

    # 面
    def skin_(s):
        import inspect
        from .skin import Skin
        tag = inspect.getsource(type(s).skin_) + str(s.zc) + str(s.ze) + str(s.x0); q = s.q; px = lambda u, z: ((u / s.k + q["axis"]).round().astype(int), (s.cy - (z - s.zc) / s.k).round().astype(int)); views = []
        for i, w in q["outline"].items(): i = int(i); p, n = s.contour(i); m, ok = s.bend(i); views.append((s.yaw[i], w, np.c_[s.r(p[:, 0]), s.z(p[:, 1])], n * [1, -1], m, ok, px))
        c, _ = s.contour(q["side"], 4); pr = q["profile"]; line = c; t = c[(c[:, 1] > pr["root"][1]) & (c[:, 1] < pr["base"][1]) & (c[:, 0] > q["axis"])]; t = t[t[:, 0].argmax()]; at = lambda p, d: np.array([s.x0 + s.r(p[0] - d), 0, s.z(p[1])]); J, _ = s.jawline(); kw = dict(smooth=4., line=5., bend=4.) | q.get("skin", {})
        s.surf = Skin.kept(tag, views, [s.x0 + .004, 0, s.zc + .118], s.side(line), np.array([s.x0, 0, 0]), extra=[(J, 5.), (s.lids, 4.)], fine=[(at(t, 10), 7, .04), (at(pr["lips"], 0), 7, .3), (s.lids.mean(0), 13, .12), (J[0], 13, .1)], **kw)
        # 2回目：格子を半分にして、細かい起伏（唇・小鼻・まぶたのくぼみ・あご先）を起こす。目鼻口の位置は向きごとに少しずつ違って描かれるので、顔のまん中は正面の絵だけを使う
        s.rough = c1 = s.surf; d1 = q.get("detail", {}); lo_, hi_ = s.zc - .004, s.ze - .004; mid = lambda P: (1 - ss(.030, .046, np.abs(P[:, 1]))) * ss(lo_ - .012, lo_, P[:, 2]) * (1 - ss(hi_, hi_ + .020, P[:, 2])) * (P[:, 0] > s.x0 + .02)
        V2 = []
        for (yaw, w, p, n, *_, f), i in zip(views, q["outline"]): m, ok = s.bend(int(i), d1.get("blur", 1.), d1.get("gap", 2), True); V2.append((yaw, w, p[:0], n[:0], m, ok, f, (lambda P: 1 + 2 * mid(P)) if int(i) == q["front"] else (lambda P: 1 - mid(P))))
        r1 = lambda d: np.linalg.norm(c1.at(c1.C + d * .1) - c1.C, axis=1); c, _ = s.contour(q["side"], 1); c = c[(c[:, 0] > q["axis"]) & (c[:, 1] > pr["root"][1] - 20) & ((c[:, 1] < pr["base"][1] - 4) | (c[:, 1] > (pr["lips"][1] + pr["chin"][1]) / 2)) & (c[:, 1] < pr["chin"][1] - 8)]
        s.surf = Skin.kept(tag + str(s.rough.g.sum()), V2, c1.C, s.side(c), np.array([s.x0, 0, 0]), r0=r1, step=.5, rounds=d1.get("rounds", 2), start=3, anchor=d1.get("anchor", .02), pin=d1.get("pin", 3.), fine=[(at(t, 10), 5, .15), (at(pr["lips"], 0), 9, .15), (J[0], 10, .2)], smooth=d1.get("smooth", 1.5), line=0., bend=d1.get("bend", 10.)); return s.surf

    def slim(s, rounds=7):
        """面の横幅を、正面の絵の輪郭へ合わせる。斜めの絵と両立しない分（正面は細く描かれる）を、高さ方向になめらかな倍率で、顔の面全体へ配る。高さの一部だけを縮めると、頬に折れが出る。目の高さより上は縮めない（目じりは顔の幅の8割を超えた所にあり、面が下がると、まぶたの縁から外れる）"""
        q = s.q; f = s.surf; c, _ = s.contour(q["front"], 2); w = np.abs(s.r(c[:, 0])); z = s.z(c[:, 1]); g = np.arange(s.zc + .004, s.ze + .075, .002); goal = np.array([np.median(w[np.abs(z - v) < .0025]) if (np.abs(z - v) < .0025).sum() > 2 else np.nan for v in g]); ok = np.isfinite(goal); goal = np.interp(g, g[ok], goal[ok]); s.wide = []
        if q.get("front_width"): t_, w_ = np.array(q["front_width"], float).T; h_ = s.ze - s.zc; k = (g >= s.ze - h_ * t_.max()) & (g <= s.ze - h_ * t_.min()); goal[k] = np.interp((s.ze - g[k]) / h_, t_, w_) * h_; k3 = np.exp(-.5 * (np.arange(-6, 7) / 2.2) ** 2); goal = np.convolve(np.pad(goal, 6, "edge"), k3 / k3.sum(), "valid")      # 正面の顔の幅を、別の絵（表情の動画など）から読んだ値にする。[瞳からあご先までの割合, 半分の幅÷瞳からあご先]
        for _ in range(rounds):
            P = f.P(); o = P[:, 0] > s.x0 - .05; now = np.array([P[o & (np.abs(P[:, 2] - v) < .0016), 1].max(initial=1e-3) for v in g])
            if not s.wide: fa = np.array(q.get("front_fade", [46, 2]), float) / 1000; goal = now + (goal - now) * (1 - ss(s.ze - fa[0], s.ze - fa[1], g))      # front_fade：瞳から下へ何 mm の所から、幅の直しを弱めて 0 にするか
            s.wide.append(float(np.abs(goal - now).max() * 1000)); r = goal / now; k = np.exp(-.5 * (np.arange(-9, 10) / 3.) ** 2); r = np.convolve(np.pad(r, 9, "edge"), k / k.sum(), "valid"); f_ = ss(s.x0 - .070, s.x0 + .010, P[:, 0]) * ss(s.zc - .050, s.zc - .005, P[:, 2]); rr = np.interp(P[:, 2], g, r); nw = np.maximum(np.interp(P[:, 2], g, now), 1e-3)
            keep = q.get("cheek_keep", .70); y = P[:, 1]; a = np.minimum(keep, .96 * rr) * nw; u = np.clip((y - a) / np.maximum(nw - a, 1e-6), 0, 1); m = (nw - a) / np.maximum(rr * nw - a, 1e-6); cap = a + (rr * nw - a) * (1 - (1 - u) ** np.clip(m, 1, 6)); y2 = np.where(rr < 1, np.where(y > a, cap, y), y * rr); s._move(np.c_[P[:, 0], y + (y2 - y) * f_, P[:, 2]])      # 細くするときは、断面を丸ごと縮めず、横へ出ている所だけを抑える。丸ごと縮めると、斜めから見たほおの張りまで減る
        f.mesh()

    def _move(s, X):
        """面の点を X へ動かし、中心からの距離の表へ戻す"""
        f = s.surf; n = len(X); T = f.tris(); d = f.d.reshape(-1, 3); t, _ = Tree(np.r_[X, X * [1, -1, 1]], np.r_[T, T[:, ::-1] + n].astype(np.int32)).ray(np.broadcast_to(f.C + [0, 1e-6, 0], d.shape) + 0., d + 0.); f.g = np.where(np.isfinite(t), np.log(np.maximum(np.where(np.isfinite(t), t, 1), .01)), f.g)

    def lips(s):
        """横顔の、鼻の下からあご先まで（上唇・下唇・その下のくぼみ）を、真横の絵の線まで出す。まん中がいちばん強く、口角でなくなる。面の向きだけで起こすと、唇の出が2mmほど足りない"""
        q = s.q; pr = q["profile"]; f = s.surf; c, _ = s.contour(q["side"], 1); c = s.side(c[(c[:, 0] > q["axis"] + 60) & (c[:, 1] > pr["base"][1] - 3) & (c[:, 1] < pr["chin"][1] - 14)]); lo, hi = c[:, 1].min(), c[:, 1].max(); g = np.arange(lo, hi, .0004); goal = np.array([c[np.abs(c[:, 1] - v) < .0006, 0].max() if (np.abs(c[:, 1] - v) < .0006).any() else np.nan for v in g]); ok = np.isfinite(goal); goal = np.interp(g, g[ok], goal[ok]); now = .35 - f.tree.ray(np.c_[np.full(len(g), .35), np.full(len(g), 1e-6), g], np.broadcast_to([-1., 0, 0], (len(g), 3)))[0]
        k = np.exp(-.5 * (np.arange(-6, 7) / 2.) ** 2); D = np.convolve(np.pad((goal - now) * ss(lo, lo + .008, g) * (1 - ss(hi - .004, hi, g)), 6), k / k.sum(), "valid"); s.lip_mm = [round(float(v) * 1000, 2) for v in (D.min(), D.max())]; P = f.P(); X = P.copy(); X[:, 0] += np.interp(P[:, 2], g, D, 0, 0) * np.exp(-(P[:, 1] / q.get("lip_wide", .0115)) ** 2) * (P[:, 0] > s.x0 + .02); s._move(X); f.mesh()

    # 面の向き
    def vn(s, V, F): P = V[F]; m = np.cross(P[:, 2] - P[:, 0], P[:, 3] - P[:, 1]); o = np.zeros_like(V); [np.add.at(o, F[:, k], m) for k in range(4)]; return unit(o)

    def bend(s, i, blur=3.5, gap=9, detail=False):
        """法線のシートの1コマ → (骨格の座標の向き (1024,1024,3), 使ってよい所)。目・眉・口・耳・外形の線のそばは使わない。detail: 唇と鼻の中も使い、首と耳のそばは使わない"""
        import cv2
        a = cv2.GaussianBlur(s.V.panel(s.q["sheet"], i, "normal").astype(np.float32), (0, 0), blur) / 127.5 - 1; m = s.lab[i]; far = lambda x: cv2.distanceTransform(x.astype(np.uint8), cv2.DIST_L2, 5); ok = far(np.isin(m, [s.id[k] for k in (("skin", "nose", "mouth") if detail else ("skin", "neck"))])) > gap
        if detail and i == s.q["front"]:      # 唇の合わせ目の溝は、網目の口の縁が受け持つ。面には溝を彫らない
            w = s.q["mouth"]; t = np.linspace(-1, 1, 41); L_ = np.c_[s.q["axis"] + t * w["half"], np.interp(np.abs(t), [0, .35, .7, 1], w["y"])]; g = np.ones(m.shape, np.uint8); cv2.polylines(g, [L_.round().astype(np.int32)], False, 0, 1); ok &= far(g) > s.q.get("detail", {}).get("lip", 4)
        if detail: ok &= (far(m != s.id["ear"]) > 14) & (far(m != s.id["neck"]) > 8)
        q = np.radians(s.yaw[i]); r, v = np.array([np.sin(q), np.cos(q), 0]), np.array([np.cos(q), -np.sin(q), 0]); return unit(a[..., :1] * r + a[..., 1:2] * np.array([0, 0, 1.]) + np.maximum(a[..., 2:], .05) * v).astype(np.float32), ok
