# Copyright (c) 2026 Lida
"""翼と羽飾り。骨組みと、見本の羽根（先の位置・表の向き）を数か所だけ書くと、間の羽根が埋まる。羽根は1枚ずつ別の形で、番号で直せる。

骨組み [[所, 前後, 左右, 高さ], …]   羽を支える腕の線。所は 0（付け根）〜100（手の先）。mm、本人の左の羽で書く（右は写す）
見本   [{"所", "先": [前後, 左右, 高さ], "表": [x, y, z], "ふくらみ": 0.2, "曲げ": [x, y, z]}]  その所から生える羽根の先と、表がどちらを向くか。ふくらみは、表の側へ弓なりになる量（長さに対する割合）
層     [{"名", "枚数", "所": [始め, 終わり]（3つ以上書けば、1枚ずつの場所）, "始": 0, "長さ": 1, "並び": [倍率, ずらし]（枚数と所の代わりに、いちばん下の層の何倍・何枚ずらしで並べるか）, "かぶり": 1.7（隣との間隔の何倍の幅か。"幅" mm でも書ける）, "浮き": [付け根, 先], "段差": 1.5（隣の羽根との重なりの高さ mm。負で逆の順に重なる）, "面": "表", "すき間": 0.8（下の層とのすき間 mm。下の羽根に当たる分は自動で持ち上がる）}]  下から順。長さ・幅などは、数か [[所, 値], …]
色     {"表", "影", "境", "裏", "裏影", "裏境", "裏の白さ": [[所, 0〜1], …]（手の羽根のように、裏も表と同じ色にする所）}
材質   {"線の太さ": 0.9, "中の線": 130（前後の差がこの mm より小さい重なりには濃い線を引かない。境は色で見せる）}
直し   [{"羽根": "風切羽 3", "先": [dx, dy, dz], "長さ": 1.1, "幅": 0.9, "ねじり": 10, "浮き": 2, "裂け目": [[位置, 深さ, 側]], "抜く": true, "側": "左"}]"""
import zlib
import numpy as np
from scipy.interpolate import PchipInterpolator
from ..core.geom import Material, Part, make, ss, unit
from .plume import blade, color, paint
LAYER = dict(名="", 枚数=10, 所=[3, 97], 並び=None, 始=0., 長さ=1., 幅=None, かぶり=1.7, 浮き=[0., 0.], 傾き=None, 段差=1.5, すき間=.8, 先=.5, 付け根=.4, 腹=.5, 丸み=.18, 軸=0., 厚み=.9, 面="表", 裂け目=0., ばらつき=.02, 点=13, 色=None, 裏の色=None, 先の色=None, 線=1., 影=.55, 影の長さ=45., 境=.8, 色分け=None)


def table(v, scale=1.):
    """数か [[所, 値], …] → 所（0〜1）で読む関数"""
    if isinstance(v, (int, float)): return lambda s: np.full(np.shape(s), float(v) * scale)
    q = np.array(sorted(v), float)
    if len(q) == 1: return lambda s: np.full(np.shape(s), q[0, 1] * scale)
    f = PchipInterpolator(q[:, 0] / 100, q[:, 1:] * scale); return lambda s: f(np.clip(s, q[0, 0] / 100, q[-1, 0] / 100)) if q.shape[1] > 2 else f(np.clip(s, q[0, 0] / 100, q[-1, 0] / 100))[..., 0]


class Frame:
    """骨組みと見本から、所 s の羽根の中心線と表の向きを返す"""
    def __init__(s, q):
        s.arm = table([[a[0], *a[1:]] for a in q["骨組み"]], .001); m = sorted(q["見本"], key=lambda x: x["所"]); s.tip = table([[x["所"], *x["先"]] for x in m], .001); up = table([[x["所"], *unit(np.array(x["表"], float))] for x in m]); s.up = lambda t: unit(up(t)); s.bow = table([[x["所"], x.get("ふくらみ", .1)] for x in m]); s.bend = table([[x["所"], *x.get("曲げ", [0, 0, 0])] for x in m], .001); s.ends = min(a[0] for a in q["骨組み"]) / 100, max(a[0] for a in q["骨組み"]) / 100

    def spine(s, t, n=13, a=0., b=1.):
        """所 t の羽の線の a〜b の区間 → 点 (n,3)、表の向き (n,3)、全体の長さ"""
        p, q = s.arm(t), s.tip(t); L = float(np.linalg.norm(q - p)); U = s.up(t); m = p + .5 * (q - p) + U * L * 2 * float(s.bow(t)) + 2 * s.bend(t)
        w = 1 - (1 - np.linspace(0, 1, n)) ** 1.3; w = (a + (b - a) * w)[:, None]; C = (1 - w) ** 2 * p + 2 * w * (1 - w) * m + w * w * q; T = unit(2 * (1 - w) * (m - p) + 2 * w * (q - m)); return C, unit(U - (T * U).sum(1, keepdims=True) * T), L


def roll(U, C, deg): T = unit(np.gradient(C, axis=0)); a = np.radians(deg); return U * np.cos(a) + np.cross(T, U) * np.sin(a)


def _gaps(F, A, f, sg=1.):
    """隣の羽根との間隔 m（長さの6割の所で、羽根の向きに直角に測る）と、隣までに表の向きが回る角度（ふくらむ側が正）"""
    if len(A) < 2: return np.full(len(A), .04), np.zeros(len(A))
    P, T = [], []
    for t in A: e = float(f["長さ"](t)); C, _, _ = F.spine(t, 5, .58 * e, .62 * e); P.append(C[2]); T.append(unit(C[-1] - C[0]))
    P, T = np.array(P), np.array(T); D = np.diff(P, axis=0); M = unit(T[1:] + T[:-1]); g = np.linalg.norm(D - (D * M).sum(1, keepdims=True) * M, axis=1); U = np.array([F.up(t) for t in A]) * sg; k = np.arccos(np.clip((U[1:] * U[:-1]).sum(1), -1, 1)) * np.sign(((U[1:] - U[:-1]) * D).sum(1)); return np.r_[g[0], np.maximum(g[1:], g[:-1]), g[-1]], np.r_[k[0], (k[1:] + k[:-1]) / 2, k[-1]]


def _fixes(q, side):
    F = {}
    for x in q.get("直し", ()):
        if x.get("側", side) == side: F.setdefault(x["羽根"], []).append(x)
    return F


def feathers(q, side="左", fine=1.):
    """1枚ずつの羽根 → [dict(名, 所, 層, 点, 面, 向き, 色, 線, 軸)]。長さは m、本人の左の向き"""
    F = Frame(q); C_ = q.get("色", {}); white = table(C_.get("裏の白さ", 0.)); pal = {k: color(C_.get(k, v)) for k, v in dict(表="#fdfdff", 影="#d3d5ee", 境="#b3b3da", 裏="#d9dcf0", 裏影="#b4b9de", 裏境="#9ca1cd").items()}; out, fix = [], _fixes(q, side); known = set()
    over = []      # 同じ面で、すぐ上に重なる層の長さ（陰を落とす所を決める）
    for i, l in enumerate(q["層"]): u = next((x for x in q["層"][i + 1:] if x.get("面", "表") == l.get("面", "表")), None); over.append(table(u.get("長さ", 1.)) if u else None)
    for li, l0 in enumerate(q["層"]):
        l = {**LAYER, **l0}; back = l["面"] == "裏"; sg = -1. if back else 1.; f = {k: table(l[k]) for k in ("始", "長さ")}; lo, hi = (table(v) for v in l["浮き"]); A = np.array(l["所"], float) / 100; A = np.linspace(*A, int(l["枚数"])) if len(A) == 2 else A; low = first(q)
        if l["並び"]: m_ = np.arange(l["並び"][1], len(low) - 1 + 1e-6, 1 / l["並び"][0]); A = np.interp(m_, np.arange(len(low)), low)      # いちばん下の層を物差しに、段ごとにずらす
        n = max(7, int(l["点"] * fine)); gap, turn = _gaps(F, A, f, sg); wide = table(l["幅"], .001)(A) if l["幅"] is not None else gap * l["かぶり"]; lean = np.degrees(np.arcsin(np.clip(l["段差"] / 1000 / gap, -.35, .35))) if l["傾き"] is None else table(l["傾き"])(A); cup = l["丸み"] + wide / gap / 4 * turn      # 殻の曲がりに沿わせる
        for i, t in enumerate(A):
            name = f"{l['名']} {i + 1}"; known.add(name); X = {}; [X.update(x) for x in fix.get(name, ())]
            if X.get("抜く"): continue
            r = np.random.default_rng(zlib.crc32(name.encode())); e = float(f["長さ"](t)) * (1 + float(l["ばらつき"]) * r.uniform(-1, 1)) * X.get("長さ", 1.); C, U, L = F.spine(t, n, float(f["始"](t)), e); k = np.linspace(0, 1, n)[:, None]; C = C + U * sg * ((lo(t) + (hi(t) - lo(t)) * k ** 1.4 + X.get("浮き", 0.) * k) / 1000)
            if "先" in X: C = C + np.array(X["先"], float) / 1000 * k ** 2
            if "曲げ" in X: C = C + np.array(X["曲げ"], float) / 1000 * (4 * k * (1 - k))
            U = roll(U * sg, C, float(lean[i]) + X.get("ねじり", 0.)); cut = [(int(z[2]) if len(z) > 2 else 0, int(np.clip(round(z[0] * (n - 1)), 1, n - 2)), int(np.clip(round((1 - z[1]) * 6), 1, 5))) for z in X.get("裂け目", ())]
            if not cut and r.random() < l["裂け目"]: cut = [(int(r.integers(0, 2)), int(r.integers(n // 2, n - 2)), int(r.integers(2, 5)))]
            B = blade(C, U, float(wide[i]) * X.get("幅", 1.), l["厚み"] / 1000, float(cup[i]), X.get("とがり", l["先"]), l["付け根"], l["腹"], l["軸"], splits=tuple(cut)); hid = .12 if over[li] is None else float(np.clip(float(over[li](t)) / max(e, 1e-6) - .04, 0, .9)); up = B.a[:, 2:] > 0; pick = lambda k, d: color(l[k]) if l[k] else d
            face, rear = ((pal["裏"], pal["裏影"], pal["裏境"]), (pal["表"], pal["影"], pal["境"])) if back else ((pick("色", pal["表"]), pal["影"], pal["境"]), (pick("裏の色", pal["裏"]), pal["裏影"], pal["裏境"])); w_ = float(white(t)); face, rear = [tuple(a * (1 - w_) + b * w_ for a, b in zip(h, (pal["表"], pal["影"], pal["境"]))) if h[2] is pal["裏境"] else h for h in (face, rear)]; tip = color(l["先の色"]) if l["先の色"] else None; col = np.where(up, paint(B.a, *face, tip=tip, cover=hid, fade=float(np.clip(l["影の長さ"] / 1000 / max(L * e, 1e-3), .02, .6)), dark=l["影"], edge=l["境"]), paint(B.a, *rear, cover=.1, dark=l["影"], edge=l["境"]))
            whole = np.where(up, 1., -1.) * F.up(t) * sg; out.append(dict(名=name, 所=t, 層=li, V=B.V, Q=B.Q, up=U, N=unit(B.N * .8 + whole * .2), col=col, ink=np.full(len(B.V), float(l["線"])), C=C, a=B.a, tag=l["色分け"] or ("#ff8000" if back else "#0000ff")))
        _settle(out, li, sg, l["すき間"] / 1000, l["面"], q["層"])
    bad = [k for k in fix if k not in known]
    if bad: raise ValueError(f"{q['名']} の直し: 羽根「{'」「'.join(bad)}」がありません（使える名前は、層の名前と番号。例：{next(iter(known), '')}）")
    return out


def _settle(L, li, sg, gap, side, layers):
    """層 li の羽根を、下にある層の外へ gap だけ出す。羽根の形は変えず、長さの方向になめらかに持ち上げる"""
    from scipy.ndimage import gaussian_filter1d, maximum_filter1d
    from ..core.geom import Tree, tris
    top = [f for f in L if f["層"] == li]; low = [f for f in L if f["層"] < li and (layers[f["層"]].get("面", "表") == side or f["層"] == 0)]
    if not top or not low: return
    V, T, o = [], [], 0
    for f in low: V.append(f["V"]); T.append(tris(f["Q"])[0] + o); o += len(f["V"])
    V, T = np.concatenate(V), np.concatenate(T); FN = unit(np.cross(V[T[:, 1]] - V[T[:, 0]], V[T[:, 2]] - V[T[:, 0]])); m_ = len({f["層"] for f in low}); far = .024 + .006 * m_; K = np.linspace(0, 1, 13); U = [np.stack([np.interp(f["a"][:, 0], np.linspace(0, 1, len(f["up"])), f["up"][:, k]) for k in range(3)], 1) for f in top]; P, D = np.concatenate([f["V"] for f in top]), unit(np.concatenate(U)); d, i = Tree(V, T).ray(P + D * far, -D + 0., far * 1.6); ok = np.isfinite(d); ok &= np.where(ok, (FN[i] * D).sum(1), 0) > .6; need = np.minimum(np.where(ok, far - d + gap, -1.), .012 + .006 * m_); o = 0
    M = np.zeros((len(top), len(K)))
    for m, f in enumerate(top): n = len(f["V"]); np.maximum.at(M[m], np.clip(np.round(f["a"][:, 0] * 12).astype(int), 0, 12), need[o:o + n]); o += n
    M = gaussian_filter1d(gaussian_filter1d(maximum_filter1d(M, 3, axis=1, mode="nearest"), .8, axis=1, mode="nearest"), .9, axis=0, mode="nearest") * np.stack([ss(0, float(np.clip(.03 / max(np.linalg.norm(f["C"][-1] - f["C"][0]), 1e-3), .2, .7)), K) for f in top])      # 隣の羽根とも量をそろえる（別々に持ち上げると、隣どうしの重なりの順が入れ替わる）。付け根は腕の中に残す
    for f, u, k in zip(top, U, M): f["V"] = f["V"] + unit(u) * np.interp(f["a"][:, 0], K, k)[:, None]; f["C"] = f["C"] + unit(f["up"]) * np.interp(np.linspace(0, 1, len(f["C"])), K, k)[:, None]


def limb(q, fine=1.):
    """腕を包む羽毛のかたまり。前は丸く、後ろは羽の面へなめらかに薄くなる"""
    F = Frame(q); l = {**dict(幅=[[0, 30], [50, 46], [100, 16]], 厚み=[[0, 16], [50, 24], [100, 8]], 前=.24, 色=None), **q.get("腕", {})}; n, m = int(90 * fine), 20; a, b = F.ends; S = np.linspace(a, b, n); wf, tf = table(l["幅"], .001), table(l["厚み"], .001); x = np.linspace(0, 1, m // 2 + 1); prof = np.sqrt(np.maximum(x, 0)) * (1 - x) ** .9 * 1.9; R = []; NN = []
    for t in S:
        p = F.arm(t); d = unit(F.tip(t) - p); T = unit(F.arm(min(b, t + .01)) - F.arm(max(a, t - .01))); d = unit(d - (d @ T) * T); U = np.cross(T, d); U = U * (1 if U @ F.up(t) >= 0 else -1); e = min(1., .15 + 7 * (t - a), .15 + 7 * (b - t)) ** .5; w, h = float(wf(t)) * e, float(tf(t)) * e; X = (x - l["前"]) * w; top = np.c_[X, prof * h * .55]; low = np.c_[X, -prof * h * .45][1:-1][::-1]; r = np.r_[top, low]; R.append(p + r[:, :1] * d + r[:, 1:] * U); NN.append(U)
    from scipy.ndimage import gaussian_filter1d
    R = gaussian_filter1d(np.array(R), 1.6, axis=0, mode="nearest"); k = R.shape[1]; i, j = np.meshgrid(np.arange(n - 1), np.arange(k), indexing="ij"); j2 = (j + 1) % k; Q = np.stack([i * k + j, (i + 1) * k + j, (i + 1) * k + j2, i * k + j2], -1).reshape(-1, 4); V = R.reshape(-1, 3); cap = []
    for o, fl in ((0, 0), ((n - 1) * k, 1)):      # 両端は、上と下の点を順につないで閉じる
        for z in range(k // 2 - 1): a_, b_, c_, d_ = o + z, o + z + 1, o + k - 2 - z, o + k - 1 - z; f = [a_, b_, c_, d_]; cap.append(f[::-1] if fl else f)
    Q = np.r_[Q, np.array(cap)]; A, B_, C_ = V[Q[:, 0]], V[Q[:, 1]], V[Q[:, 2]]
    if (np.cross(B_ - A, C_ - A) * (A - V.mean(0))).sum() < 0: Q = Q[:, ::-1]
    c = color(l["色"] or q.get("色", {}).get("表", "#fcfcff")); return dict(名="腕", 所=np.repeat(S, k), V=V, Q=Q, N=None, col=np.tile(c, (len(V), 1)), ink=np.full(len(V), 1.), C=R.mean(1), a=None, tag="#ff0000")


def first(q):
    """いちばん下の層の羽根の所（0〜1）。羽軸の骨と、上の段の並びの物差し"""
    l = {**LAYER, **q["層"][0]}; A = np.array(l["所"], float) / 100; return np.linspace(*A, int(l["枚数"])) if len(A) == 2 else A


def build(q, side="左", fine=1.):
    """→ Part。p.piece 点ごとの羽根の番号、p.tag 色分けの絵と比べる色、p.pieces 羽根の名前、p.spines 羽軸の線"""
    L = feathers(q, side, fine) + ([limb(q, fine)] if q.get("腕", {}) is not None else []); o, V, Q, N, c, ink, S, I = 0, [], [], [], [], [], [], []; m = np.array([1, 1. if side == "左" else -1., 1]); from ..core.geom import normals, tris
    for k, f in enumerate(L):
        n = len(f["V"]); F = f["Q"]
        if f.get("a") is not None: F = np.where((F >= n // 2).all(1)[:, None], F[:, [3, 0, 1, 2]], F)      # 裏の面を、表と同じ対角線で割る。逆のままだと、しなった羽根で裏が表へ抜けて格子の模様になる
        V.append(f["V"] * m); Q.append((F if side == "左" else F[:, ::-1]) + o); N.append((f["N"] if f["N"] is not None else normals(f["V"], tris(f["Q"])[0])) * m); c.append(f["col"]); ink.append(f["ink"]); S.append(np.broadcast_to(np.asarray(f["所"], float), n)); I.append(np.full(n, k)); o += n
    look = {**dict(線の太さ=.9, 中の線=130., 材質="cloth", つや=0., 受ける影=.45), **q.get("材質", {})}; p = make(f"{q['名']}.{'L' if side == '左' else 'R'}", np.concatenate(V), np.concatenate(Q), [Material(q["名"], (1, 1, 1), look["材質"], vcol=True, ink=look["線の太さ"], gloss=look["つや"], through=.25, receive=look["受ける影"])], orient=False, col=np.concatenate(c), ink=np.concatenate(ink)); p.N = unit(np.concatenate(N)); p.ridge = np.full(len(p.V), float(look["中の線"])) if look["中の線"] else None; p.tag = np.array([[int(f["tag"][i:i + 2], 16) for i in (1, 3, 5)] for f in L], np.uint8)[np.concatenate(I)]; p.arm = np.array([f["a"] is None for f in L])[np.concatenate(I)]; p.piece, p.pieces, p.at, p.spines = np.concatenate(I), [f["名"] for f in L], np.concatenate(S), [f["C"] * m for f in L]; return p
