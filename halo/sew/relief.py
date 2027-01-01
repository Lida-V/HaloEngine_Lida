# Copyright (c) 2026 Lida
"""布に載せる浮き彫りの飾り（銀の蔓・渦・枠・石）。作品の models/*.json の部品に steps の代わりに relief を書く。

{"name": "銀の蔓", "ride": ["胴着"], "materials": [金具, 石], "relief": {
  "on": ["胴着"]                 この面に沿わせる
  "mirror": true                 左右の反対側にも作る（まん中の線は1本のまま）
  "color": {"top": 明るい所, "side": くぼみ, "line": 縁取りの線}
  "strokes": [{"view": "front", "line": [[横 cm, 高さ cm, 幅 mm], …], "section": "groove", "close": false, "up": 0}, …]
  "stones":  [{"view": "front", "at": [横, 高さ], "shape": [[横, 高さ], …] か "size": [幅, 高さ], "frame": 枠の幅 mm, "lift": 浮き mm, "face": 0〜1}, …]}}

線の置き方（view）
  front・back・left・right か、見る向きの角度（0 正面・90 本人の右・180 後ろ・-90 本人の左。設定画の目盛りと同じ）
  {"axis": ["UpperArm.L", "Hand.L"], "at": [角度, 軸の上の位置 m]}  腕・脚・首に巻いた面。横は面に沿った長さ cm、高さは軸の始まりの向きが上。"unit": "deg" を足すと横は角度（ぐるりと巻く帯）
線（line）  [{"view": …, "line": […]}, …] と書くと、正面から横・後ろへ回る1本の線になる（読んだ向きごとに分けて書く）。なめらかにつなぐ点の並び。幅は点ごとに変えられる。先を細くするには、端の幅を小さく書く
section     groove 縁が立って中がくぼむ・round 丸い・flat 平たい帯・ridge まん中が立つ
rim         線の代わりに部品の名前を書くと、その布の縁に沿う帯になる（width 幅 mm、near [x,y,z] でいちばん近い縁を選ぶ。span [[x,y,z],[x,y,z]] で、縁のうち near を通る側だけを、その2点の間でたどる）
ink         まわりの縁取りの線の太さ mm（0 で無し）
up          ほかの線の上を通る所の持ち上げ mm    high 高さ mm（書かなければ幅から決める）
石（stones）は平らな面の上に切り子で作る。shape はまん中からの点の並び（cm）、size は縦長のひし形。枠は同じ面の上に付く"""
import numpy as np
from ..core.geom import Part, lin, normals, unit
from ..core.plane import cross2
SECTION = dict(groove=([-1, -.93, -.80, -.56, -.26, .26, .56, .80, .93, 1], [0, .42, .84, 1, .70, .70, 1, .84, .42, 0], [1.5, 1.1, .7, 0, 1, 1, 0, .7, 1.1, 1.5]),      # 横の位置・高さ・色（0 縁の明るい所・1 くぼみ・2 縁取りの線）
               round=([-1, -.90, -.62, 0, .62, .90, 1], [0, .42, .84, 1, .84, .42, 0], [1.5, 1.1, .5, 0, .5, 1.1, 1.5]),
               flat=([-1, -.94, -.82, .82, .94, 1], [0, .6, 1, 1, .6, 0], [1.5, 1.1, .2, .2, 1.1, 1.5]),
               ridge=([-1, -.90, -.72, 0, .72, .90, 1], [0, .2, .45, 1, .45, .2, 0], [1.5, 1.1, .8, 0, .8, 1.1, 1.5]))
YAW = dict(front=0., right=90., back=180., left=-90.)
KEYS = {"on", "mirror", "color", "strokes", "stones", "step"}
LINE = {"view", "line", "section", "close", "up", "high", "sink", "rim", "near", "span", "width", "ink"}
STONE = {"view", "at", "shape", "size", "kite", "frame", "lift", "face", "pal", "crown", "facets", "turn", "seed", "bands"}


class Chart:
    """絵の上の (横 cm, 高さ cm) → 面の上の点と、面の向き"""
    def __init__(s, view, on, against):
        from ..poly import _surface
        s.tree = _surface(against, on)
        s.V, s.T = s.tree.V, s.tree.T
        if not hasattr(s.tree, "face_normals"):
            q = s.V[s.T]
            s.tree.face_normals = unit(np.cross(q[:, 1] - q[:, 0], q[:, 2] - q[:, 0]))
        s.N = s.tree.face_normals
        s.arm = isinstance(view, dict)
        if s.arm:
            from .petal import Around
            if not {"axis", "at"} <= set(view) <= {"axis", "at", "unit"}: raise ValueError("view は {\"axis\": [骨, 骨], \"at\": [角度, 位置 m]} の形で書いてください")
            s.g = Around(view["axis"], on, against); s.at, s.deg = view["at"], view.get("unit") == "deg"
        else:
            if isinstance(view, str) and view not in YAW: raise ValueError(f"view {view!r} はありません（使えるのは {'・'.join(YAW)}、角度、axis と at）")
            a = np.radians(YAW[view] if isinstance(view, str) else float(view)); s.r, s.u, s.d = np.array([np.sin(a), np.cos(a), 0.]), np.array([0, 0, 1.]), np.array([np.cos(a), -np.sin(a), 0.])

    def rays(s, q):
        q = np.asarray(q, float) / 100
        if not s.arm: O = q[:, :1] * s.r + q[:, 1:2] * s.u + s.d * 2.5; return O, np.broadcast_to(-s.d, O.shape) + 0., 3.2
        g = s.g; z = s.at[1] - q[:, 1]; r0 = float(np.interp(s.at[1], g.Z, g.R[:, int(((s.at[0] + 180) % 360) / 5)])); D = g.dir(s.at[0] + (q[:, 0] * 100 if s.deg else np.degrees(q[:, 0] / max(r0, .02)))); return g.a + g.x * z[:, None] + D * g.far, -D, g.far

    def __call__(s, q):
        O, D, far = s.rays(q); t, f = s.tree.ray(O, D, far)[:2]; ok = np.isfinite(t) & (f >= 0)
        if not ok.any(): raise ValueError(f"線 {np.round(np.asarray(q)[0], 1).tolist()} 〜 の下に布がありません")
        k = np.flatnonzero(ok); i = k[np.abs(k[None] - np.arange(len(t))[:, None]).argmin(1)]; P = O + D * np.where(ok, t, t[i])[:, None]; N = s.N[f[i]]; N = np.where(((N * D).sum(1) > 0)[:, None], -N, N)
        if (~ok).any(): P[~ok] = s.tree.near(P[~ok])[0]      # 布の端から外へ出た所は、いちばん近い面へ
        return P, N

    def over(s, X, N, near=.011):
        """X の真上・真下の面までの高さ（N の向き。無ければ nan）"""
        t = s.tree.ray(X + N * near, -N, near * 2.2)[0]; return np.where(np.isfinite(t), near - t, np.nan)


def curve(L, close, n=None, wide=1.):
    """点の並び [[横, 高さ, 幅], …] → 細かい点 (横, 高さ, 幅)"""
    from scipy.interpolate import CubicSpline, PchipInterpolator
    L = np.asarray(L, float); L = np.r_[L, L[:1]] if close else L; s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(L[:, :2] * [wide, 1], axis=0), axis=1))]; keep = np.r_[True, np.diff(s) > 1e-6]; L, s = L[keep], s[keep]
    t = np.linspace(0, s[-1], n or max(12, int(s[-1] / .05))); q = CubicSpline(s, L[:, :2], bc_type="periodic" if close else "natural")(t) if len(L) > 2 else L[0, :2] + (L[1, :2] - L[0, :2]) * (t / s[-1])[:, None]; return np.c_[q, PchipInterpolator(s, L[:, 2])(t)]


def edge(r, c):
    """布の縁の輪 → (細かい点, 外向き, 布の内側への向き)"""
    r = r[np.r_[True, np.linalg.norm(np.diff(r, axis=0), axis=1) > 1e-6]]; q = np.r_[r, r[:1]]; s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(q, axis=0), axis=1))]; t = np.arange(0, s[-1] - 5e-4, .001); P = np.stack([np.interp(t, s, q[:, i]) for i in range(3)], 1); P = _smooth(P, 2.5, True); G = unit(np.roll(P, -4, 0) - np.roll(P, 4, 0)); o = P[:, :2] - c.V[:, :2].mean(0); O = unit(np.c_[o, 0 * o[:, 0]])
    from scipy.spatial import cKDTree
    C = c.V[c.T].mean(1); j = cKDTree(C).query(P, 24)[1]; M = c.N[j]; M = M * np.where((M * O[:, None]).sum(-1, keepdims=True) < 0, -1, 1); N = unit(M.mean(1)); I = C[j].mean(1) - P; I = I - G * (I * G).sum(1, keepdims=True); I = unit(I - N * (I * N).sum(1, keepdims=True)); I = unit(_smooth(I, 6, True)); return P, unit(_smooth(N, 6, True)), I


def chain(L, chart, close=False):
    """向きの違う絵から読んだ点 [{"view", "line"}, …] を、立体の上で1本につなぐ → (点, 向き, 幅 m)"""
    from scipy.interpolate import CubicSpline, PchipInterpolator
    P, w, C = [], [], None
    for q in L: C = chart(q["view"]); a = np.asarray(q["line"], float); P.append(C(a[:, :2])[0]); w.append(a[:, 2] / 1000)
    P, w = np.concatenate(P), np.concatenate(w); s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))]; t = np.linspace(0, s[-1], max(12, int(s[-1] / .0008))); X = CubicSpline(s, P)(t); N = C.N[C.tree.near(X)[1]]; o = X - C.V.mean(0); N = N * np.where(((N * np.c_[o[:, :2], 0 * o[:, 0]]).sum(1) < 0)[:, None], -1, 1); N = unit(_smooth(N, 22, False)); e = C.over(X, N, .025); i = np.flatnonzero(np.isfinite(e))
    from scipy.ndimage import maximum_filter1d
    if not len(i): raise ValueError("つないだ線の下に布がありません")
    e = np.interp(np.arange(len(e)), i, e[i]); e = _smooth(maximum_filter1d(e, 15, mode="nearest"), 9, False); return X + N * e[:, None], N, PchipInterpolator(s, w)(t)      # 布の段をまたぐ所は、外側の布の高さへなだらかに寄せる


def _smooth(X, k, close):
    from scipy.ndimage import gaussian_filter1d
    return gaussian_filter1d(X, k, axis=0, mode="wrap" if close else "nearest") if k > .2 else X


def thin(R, tol=1.1e-4, most=.008, close=False):
    """輪の並び R (n,k,3) から、形が tol m より変わらない所の輪を抜く → 残す番号。most はいちばん長い間隔 m"""
    n = len(R); s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(R[:, R.shape[1] // 2], axis=0), axis=1))]; keep, i = [0], 0
    while i < n - 1:
        j = i + 1
        while j + 1 < n and s[j + 1] - s[i] <= most:
            u = ((s[i + 1:j + 1] - s[i]) / max(s[j + 1] - s[i], 1e-9))[:, None, None]
            if np.linalg.norm(R[i] * (1 - u) + R[j + 1] * u - R[i + 1:j + 1], axis=-1).max() > tol: break
            j += 1
        keep.append(j); i = j
    return np.array(keep)


def tube(P, N, w, q, chart=None, step=.0026, close=False, mirror=False):
    """中心線 P・面の向き N・幅 w（m）→ (点, 三角, 色の割合) と、下に敷く縁取りの線 (点, 三角)。どちらも閉じた形。
    断面は曲げず、傾けて面に載せる（布の段をまたぐ所でも、金具が波打たない）"""
    e = np.linalg.norm(np.diff(P, axis=0), axis=1); s = np.r_[0, np.cumsum(e)]; h = max(s[-1] / max(len(P) - 1, 1), 1e-6); P, N = _smooth(P, .0016 / h, close), unit(_smooth(N, .005 / h, close)); meet = [bool(mirror and not close and abs(P[j, 1]) < 6e-4) for j in (0, -1)]; m = max(4, int(round(s[-1] / step)) + 1); t = np.linspace(0, s[-1], m)[:m - 1 if close else m]; cap = np.zeros(2)
    if not close:      # 端は丸く閉じる。左右の線が中央で出会う端は、そのまま相手とつなぐ
        cap = np.array([0 if meet[j] else min(w[-j] / 2, s[-1] * .3) for j in (0, 1)]); g_ = np.array([0, .06, .2, .42, .7, 1.]); t = np.unique(np.round(np.r_[t[(t > cap[0]) & (t < s[-1] - cap[1])], cap[0] * g_, s[-1] - cap[1] * g_, 0, s[-1]], 7))
    f = lambda X: np.stack([np.interp(t, s, X[:, i]) for i in range(X.shape[1])], 1); P, N, w = f(P), unit(f(N)), np.interp(t, s, w); z_ = np.minimum(np.where(cap[0] > 0, t / max(cap[0], 1e-9), 1), np.where(cap[1] > 0, (s[-1] - t) / max(cap[1], 1e-9), 1)); w = w if close else w * np.maximum(np.sqrt(np.clip(1 - (1 - np.clip(z_, 0, 1)) ** 2, 0, 1)), .10); G = (np.roll(P, -1, 0) - np.roll(P, 1, 0)) if close else np.gradient(P, axis=0); X = unit(np.cross(N, unit(G)))
    u, y, c = (np.array(k, float) for k in SECTION[q.get("section", "groove")]); fine = w.max() < .0034 and len(u) > 5; j_ = ([0, 2, 4, 5, 7, 9] if len(u) == 10 else [0, 2, 3, 5] if len(u) == 6 else [0, 2, 3, 4, 6]) if fine else slice(None); u, y, c = u[j_], y[j_], c[j_]; hi = np.full(len(w), q["high"] / 1000) if q.get("high") else np.clip(w * .45, .0010, .0030); hi = np.minimum(hi, w * .8); n = len(w); base = np.zeros((n, 2))      # 面からの高さ（まん中）と、横の傾き
    if chart is not None:
        g = np.array([-1, -.5, 0, .5, 1.]); Q = P[:, None] + X[:, None] * (g[None] * w[:, None] / 2)[..., None]; e = chart.over(Q.reshape(-1, 3), np.repeat(N, 5, 0)).reshape(n, 5); mid = np.where(np.isfinite(e[:, 2]), e[:, 2], np.where(np.isfinite(e).any(1), np.nanmax(np.where(np.isfinite(e), e, -1), 1), 0)); e = np.where(np.isfinite(e), e, mid[:, None]); e = np.clip(e, mid[:, None] - .004, mid[:, None] + .004); k = (e * g).sum(1) / (g * g).sum(); k = np.clip(k, -.45 * w / 2, .45 * w / 2); a = e.mean(1); lift = (e - a[:, None] - k[:, None] * g).max(1); base = np.stack([a + np.maximum(lift, 0) * .85, k], 1); base = np.maximum(_smooth(base, 1.4, close), np.c_[base[:, 0] - .0004, np.full(n, -1.)])
    ring = P[:, None] + X[:, None] * (np.array([-.5, 0, .5])[None] * w[:, None])[..., None] + N[:, None] * (base[:, :1] + base[:, 1:] * np.array([[-1, 0, 1.]]) + hi[:, None] * [[0, 1, 0]])[..., None]; k = thin(ring, 2.2e-4 if fine else 1.1e-4, close=close); P, X, N, w, hi, base, n = P[k], X[k], N[k], w[k], hi[k], base[k], len(k)
    up, sink = q.get("up", 0) / 1000, q.get("sink", .7) / 1000
    def loft(u, y, d):      # d: 縁からさらに外へ出す長さ（m）
        k = len(u); r = u[None] * w[:, None] / 2 + np.sign(u)[None] * d; Vg = P[:, None] + X[:, None] * r[..., None] + N[:, None] * (base[:, :1] + base[:, 1:] * (r / np.maximum(w[:, None] / 2, 1e-6)).clip(-1.2, 1.2) + y + up)[..., None]
        if any(meet):      # 中央の面（左右の境）を越えた所は、線に沿って境まで戻す
            sd = 1. if P[:, 1].mean() > 0 else -1.; G_ = np.gradient(P, axis=0); G_ = unit(G_); G_[:, 1] = np.where(np.abs(G_[:, 1]) < .15, .15 * sd, G_[:, 1]); q_ = Vg[..., 1] * sd; far_ = np.zeros(len(P), bool); far_[0], far_[-1] = meet; mv = (q_ < 0) | far_[:, None]; Vg = Vg + np.where(mv, -Vg[..., 1] / G_[:, None, 1], 0)[..., None] * G_[:, None]
        V = Vg.reshape(-1, 3); i, j = np.meshgrid(np.arange(n if close else n - 1), np.arange(k), indexing="ij"); i, j = i.ravel(), j.ravel(); a, b, i2, j2 = i * k + j, i * k + (j + 1) % k, (i + 1) % n * k + j, (i + 1) % n * k + (j + 1) % k; T = np.r_[np.c_[a, i2, j2], np.c_[a, j2, b]]
        if not close:
            for row, sg in ((0, 1), (n - 1, -1)): o = len(V); V = np.r_[V, V[row * k:row * k + k].mean(0)[None]]; z = np.arange(k); f_ = np.c_[np.full(k, o), row * k + z, row * k + (z + 1) % k]; T = np.r_[T, f_ if sg > 0 else f_[:, ::-1]]
        x = V[T]; return V, T if (np.cross(x[:, 0], x[:, 1]) * x[:, 2]).sum() > 0 else T[:, ::-1]
    V, T = loft(u, y[None] * hi[:, None] - sink * (y[None] == 0), 0.); C = np.r_[np.tile(c, n), [] if close else [1.5, 1.5]]; ink = q.get("ink", .9) / 1000
    return V, T, C, loft(np.array([-1., -1, 1, 1]), np.array([[-sink, .00025, .00025, -sink]]) + 0 * w[:, None], ink) if ink else None


def gem(P, X, Y, N, O, q):
    """平らな面の上の石 → (点, 三角, 向き, 色)"""
    from ..deco import stone
    O = np.asarray(O, float); O = O if cross2(O, np.roll(O, -1, 0)).sum() > 0 else O[::-1]; F, fc = stone.cut(np.repeat(O, 1, 0), int(q.get("facets", max(8, len(O)))), table=.5, crown=q.get("crown", .2), back=.05); v, t, nn, col = stone.facets(F, fc, tuple(q.get("pal", stone.BLUE)), seed=int(q.get("seed", 4)))
    if q.get("bands"):      # 色の帯が出るように、切り子の面を細かく割る（向きは変えない）
        for _ in range(3 if np.ptp(O[:, 1]) > .022 else 1): x, c_, m = v[t], col[t], nn[t]; h = lambda a: np.stack([a[:, 0], (a[:, 0] + a[:, 1]) / 2, (a[:, 0] + a[:, 2]) / 2, (a[:, 0] + a[:, 1]) / 2, a[:, 1], (a[:, 1] + a[:, 2]) / 2, (a[:, 0] + a[:, 2]) / 2, (a[:, 1] + a[:, 2]) / 2, a[:, 2], (a[:, 0] + a[:, 1]) / 2, (a[:, 1] + a[:, 2]) / 2, (a[:, 0] + a[:, 2]) / 2], 1).reshape(-1, 3); v, col, nn = h(x), h(c_), h(m); t = np.arange(len(v)).reshape(-1, 3); k = np.unique(np.round(np.c_[v * 1e6, nn * 100]), axis=0, return_index=True, return_inverse=True); v, col, nn, t = v[k[1]], col[k[1]], nn[k[1]], k[2].reshape(-1)[t]
        b = sorted(q["bands"]); y = v[:, 1] / max(np.abs(v[:, 1]).max(), 1e-9); g_ = np.stack([np.interp(y, [x[0] for x in b], [lin(x[1])[k] for x in b]) for k in range(3)], 1); m_ = col.mean(1, keepdims=True); col = g_ * (.72 + .56 * np.clip((m_ - m_.min()) / max(float(np.ptp(m_)), 1e-6), 0, 1))
    f = lambda a: a[:, :1] * X + a[:, 1:2] * Y + a[:, 2:] * N; return P + f(v), t, f(nn), col


def make(d, mats, against):
    name, q = d["name"], d["relief"]; bad = set(q) - KEYS
    if bad: raise ValueError(f"{name}: relief: 知らない項目 {'、'.join(sorted(bad))}（使えるのは {'・'.join(sorted(KEYS))}）")
    on, step = q["on"], q.get("step", 2.6) / 1000; pal = {**dict(top="#e6e5e3", side="#b9b8bd", line="#5b5966"), **q.get("color", {})}; tone = lambda a: np.stack([np.interp(a, [0, 1, 2], [lin(pal[k])[i] for k in ("top", "side", "line")]) for i in range(3)], 1); charts, V, T, C, M, NN, o = {}, [], [], [], [], [], 0
    from ..core.geom import Material
    solid = len(mats) - 1; mats = [*mats, Material(f"{name}.線", (1, 1, 1), "flat", ink=0., shadow=False)]
    def chart(v):
        k = str(v)
        if k not in charts: charts[k] = Chart(v, on, against)
        return charts[k]
    def add(v, t, col, mat, nn=None):
        nonlocal o
        for sg in (1, -1) if q.get("mirror") and np.abs(v[:, 1]).max() > .002 and abs(v[:, 1].mean()) > 4e-4 else (1,): m = np.array([1, sg, 1.]); V.append(v * m); T.append((t if sg > 0 else t[:, ::-1]) + o); C.append(np.tile(lin(pal["line"]), (len(v), 1)) if col is None else col); M.append(np.full(len(t), mat)); NN.append((normals(v, t) if nn is None else nn) * m); o += len(v)
    def put(P, N, w, k, c, close=False):
        v, t, a, line = tube(P, N, w, k, c, step, close, q.get("mirror", False)); add(v, t, tone(a), 0)
        if line: add(*line, None, len(mats) - 1)
    for i, k in enumerate(q.get("strokes", ())):
        x = set(k) - LINE; k = {"view": "front", **k}
        if x or not ("line" in k or "rim" in k): raise ValueError(f"{name}: 線 {i + 1}: 項目を直してください（{'、'.join(sorted(x)) or 'line が要ります'}。使えるのは {'・'.join(sorted(LINE))}）")
        if k.get("section", "groove") not in SECTION: raise ValueError(f"{name}: 線 {i + 1}: section {k['section']!r} はありません（使えるのは {'・'.join(SECTION)}）")
        if "rim" in k:
            R = [np.asarray(r, float) for r in against.get("rims", {}).get(k["rim"], ())]
            if not R: raise ValueError(f"{name}: 線 {i + 1}: 「{k['rim']}」の縁がありません（使えるのは {'、'.join(against.get('rims', {}))}）")
            r = R[int(np.argmin([np.linalg.norm(x - np.asarray(k["near"], float), axis=1).min() for x in R]))] if "near" in k else R[0]; P, N, X = edge(r, chart(k["view"])); whole = "span" not in k
            if not whole:      # 縁の一部だけ：2点のあいだのうち、near を通る側
                if "near" not in k: raise ValueError(f"{name}: 線 {i + 1}: span には near も書いてください（どちら側をたどるかを決めます）")
                a, b, c = (int(np.linalg.norm(P - np.asarray(z, float), axis=1).argmin()) for z in (*k["span"], k["near"])); n = len(P); j = (a + np.arange((b - a) % n + 1)) % n; j = j if c in j else (b + np.arange((a - b) % n + 1)) % n; P, N, X = P[j], N[j], X[j]
                if len(P) < 4: raise ValueError(f"{name}: 線 {i + 1}: span の2点が近すぎます")
            w = np.full(len(P), k.get("width", 7.) / 1000); put(P + X * w[:, None] * .3, N, w, k, None, whole)
        elif isinstance(k["line"][0], dict): P, N, w = chain(k["line"], chart); put(P, N, w, k, chart(k["line"][0]["view"]))
        else: L = curve(k["line"], k.get("close", False), wide=.08 if chart(k["view"]).arm and chart(k["view"]).deg else 1.); P, N = chart(k["view"])(L[:, :2]); put(P, N, L[:, 2] / 1000, k, chart(k["view"]), k.get("close", False))
    for i, k in enumerate(q.get("stones", ())):
        x = set(k) - STONE
        if x or "at" not in k or not ("shape" in k or "size" in k): raise ValueError(f"{name}: 石 {i + 1}: 項目を直してください（{'、'.join(sorted(x)) or 'at と、shape か size が要ります'}。使えるのは {'・'.join(sorted(STONE))}）")
        c = chart(k.get("view", "front")); at = np.array(k["at"], float); O = np.array(k["shape"], float) if "shape" in k else (lambda w, h, u: np.array([[0, h * u], [-w / 2, 0], [0, -h * (1 - u)], [w / 2, 0]]))(*k["size"], k.get("kite", .5)); g = np.radians(k.get("turn", 0)); O = O @ np.array([[np.cos(g), np.sin(g)], [-np.sin(g), np.cos(g)]]); lo = max(np.abs(O).max() * .5, .2); S = at + np.array([[0, 0], [lo, 0], [-lo, 0], [0, lo], [0, -lo]]); P, N = c(S); n = unit(N.mean(0)); up = P[3] - P[4]; out = c.d if not c.arm else n; n = unit(n * (1 - k.get("face", 0)) + out * k.get("face", 0)); Y = unit(up - n * (up @ n)); X = np.cross(Y, n); X = X if X @ (P[1] - P[2]) > 0 else -X
        n = np.cross(X, Y) if np.cross(X, Y) @ n > 0 else n; e = c.over(P[0] + X * O[:, :1] / 100 + Y * O[:, 1:] / 100, np.tile(n, (len(O), 1)), .02); hgt = max(np.nanmax(np.r_[e, 0]) * .85, 0) + k.get("lift", 1.2) / 1000; v, t, nn, col = gem(P[0] + n * hgt, X, Y, n, O / 100, k); add(v, t, col, min(1, solid), nn)
        if k.get("frame"):
            w = k["frame"] / 1000; Q = O / 100; cen = Q.mean(0); E = np.concatenate([np.linspace(Q[j], Q[(j + 1) % len(Q)], 9)[:-1] for j in range(len(Q))]); E = np.r_[E, E[:1]]; b = [np.array([Q[j] + unit(unit(Q[j] - Q[j - 1]) - unit(Q[(j + 1) % len(Q)] - Q[j])) * z for j in range(len(Q))]) for z in (0, 1)]; ring = lambda out_, h: P[0] + X * out_[:, :1] + Y * out_[:, 1:] + n * h
            def off(z):      # 輪郭を z m だけ外へ（角はとがったまま）
                R = []
                for j in range(len(Q)):
                    a_, b_ = unit(Q[j] - Q[j - 1]), unit(Q[(j + 1) % len(Q)] - Q[j]); na, nb = np.array([a_[1], -a_[0]]), np.array([b_[1], -b_[0]]); s_ = 1 if (Q[j] - cen) @ (na + nb) > 0 else -1; m_ = unit(na + nb) * s_; R.append(Q[j] + m_ * z / max(m_ @ na * s_, .35))
                return np.array(R)
            R = [ring(off(z), hgt + h) for z, h in ((-.0002, -.0022), (-.0002, .0006), (w * .3, .0014), (w * .7, .0011), (w, .0002), (w, -.0024))]; n_ = len(Q); vv = np.concatenate(R); m_ = len(R); f = np.array([[a_ * n_ + j, a_ * n_ + (j + 1) % n_, (a_ + 1) % m_ * n_ + (j + 1) % n_, (a_ + 1) % m_ * n_ + j] for a_ in range(m_) for j in range(n_)]); tt = np.r_[f[:, [0, 1, 2]], f[:, [0, 2, 3]]]; x_ = vv[tt]; tt = tt if (np.cross(x_[:, 0] - P[0], x_[:, 1] - P[0]) * (x_[:, 2] - P[0])).sum() > 0 else tt[:, ::-1]
            fv = vv[tt].reshape(-1, 3); fn = np.repeat(unit(np.cross(fv[1::3] - fv[::3], fv[2::3] - fv[::3])), 3, 0); sh = np.repeat(np.array([1.6, .5, 0, .4, 2, 2.]), n_)[tt].reshape(-1); add(fv, np.arange(len(fv)).reshape(-1, 3), tone(sh), 0, fn)
    if not V: raise ValueError(f"{name}: relief に strokes か stones を書いてください")
    from ..core.geom import weld
    p = Part(name, np.concatenate(V), np.concatenate(T), mats, np.concatenate(M)); p.N = unit(np.concatenate(NN)); p.weld = weld(p.V, 1e-7); p.col = np.concatenate(C)
    for m in p.mats: m.vcol, m.color = True, (1, 1, 1)
    return p
