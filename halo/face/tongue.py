# Copyright (c) 2026 Lida
"""舌の動き。口の中にある舌の全体を、奥から先まで同じ幅の厚い1枚のまま前へ出し、曲げる・尖らす・広げる。どの顔にも同じ作り方で付ける。

    tongue.wear(b)          b: style.Body（顔の形が全部決まった後）。口の中の舌（部品 Tongue）に動きを足す
    tongue.weights(r)       {項目: 量} に、組にしたときの直し（AFXF_Tongue…）を足す。film.face.solve が呼ぶ
    tongue.track(shots…)    カットの "tongue"（出す・曲げる・くり返す）を、コマごとの量にする
    python -m halo tongue <作品> [--out 図.png] [--video 動画.mp4]      形の一覧と、動きの動画

動きの項目（0〜1。左右は本人の側）
  tongueOut 出す　tongueUp／tongueDown 上・下へ曲げる　tongueLeft／tongueRight 横へ曲げる　tongueNarrow 尖らす　tongueWide 広げる　tongueCup まん中をくぼませ、縁を上げる
  tongueOut が 0 なら口の中の舌が動き、出しているほど、外へ出た先が曲がる。

作り
1. 今ある舌の面を、同じ平面の上で細かく割る（普段の形は1画素も変わらない）。別の舌は足さない。足すと、口の中の舌と重なって見え、根元がつながらない。
2. 出すときは、舌の全体が動く。幅は口の幅の約7割のまま、付け根から唇の先まで変えず、厚みは口の中ほど厚い。普段の口に描いてある、口幅いっぱいの舌の丘は残さない。
   丘を残してまん中だけを引き出すと、付け根に肩、唇に首ができ、伸びたスライムに見える（2026-12-30 Lida の指摘）。
3. 出す動きは3段階（STEPS）。口の中で板の形になる → 下唇を越える → 先が下がる。芯の向きは奥から先へ下がるだけで、途中で折れ戻らない。
4. 横・上・下へ曲げるときも、全体をなだらかに曲げる。下唇のまわりだけを変えると、斜めから見た縁が波打つ。口の動き（あごの開き・笑う など）では、舌が丸ごと下唇に乗って動く。"""
import numpy as np
from ..core.geom import Tree, ss
from ..film.view import FRONT
NAME, MAT = "Tongue", "Mouth.Tongue"
MOVES = ("tongueUp", "tongueDown", "tongueLeft", "tongueRight", "tongueNarrow", "tongueWide", "tongueCup")
PAIR = {k: "AFXF_TongueOut" + k[6:] for k in MOVES}      # 外へ出た舌にだけ効く分。量は、唇から出た割合 × その動き
BOTH = {(a, b): f"AFXF_TongueOut{a[6:]}{b[6:]}" for a in MOVES[:2] for b in MOVES[2:4]}      # 上下と左右を同時に曲げたときの形。足し算だけだと、先がつぶれる
STEPS = ((.30, "AFXF_TongueLift"), (.60, "AFXF_TonguePass"))      # 出す途中の形と、それがちょうど出る量
RIDE = "AFXF_TongueOut_"      # 口の動きに合わせて、外へ出た舌が下唇に乗ったまま動く分。後ろに口の項目の名前が付く
SKIP = ("tongue", "AFXF_", "eye", "brow", "nose", "cheek")
# 長さは、目からあご先までの高さ H に対する比。幅は、口の幅の半分 M に対する比。角度は 度
SET = dict(
    out=.158,     # 唇の外へ出る長さ
    root=.215,    # 唇から、口の奥の舌の付け根までの長さ
    wide=.70,     # 幅の半分。奥から先の手前まで、この幅のまま変わらない
    thick=.030,   # 厚みの半分
    rise=.40,     # 口の中で、奥が下唇よりどれだけ高いか（口の開きに対する比）。正面から舌の上の面が見える高さ
    droop=30.,    # 力を抜いて出したときに、先が下がる角度
    up=92., down=18., side=30.,      # 曲げたときの、先の向き
    narrow=(.50, 1.22), broad=(1.26, .92),      # 尖らす・広げるときの (幅, 長さ) の倍率
    cup=.56,      # くぼませるときに縁が上がる量（幅の半分に対する比）
    gap=.005,     # 唇・肌とのすき間
    lay=(.35, .18),      # 下唇は口角へ向けて高い。その丸みに (舌の縁を沿わせる割合, 舌全体を持ち上げる割合)
    groove=.80, under=(.82, .60, .63))      # まん中の溝の明るさと、縁から裏へ向けた陰の色（元の色に掛ける 赤・緑・青）
FINE = 5      # 舌の手前の面を、縦に何倍に割るか
ROLL = np.radians(56)      # 出した舌で、裏の面を縁の上まで回す角度。裏は普段の口では見えないので、出したときだけ縁に陰が付く


def setting(own=None):
    bad = sorted(set(own or {}) - set(SET))
    if bad: raise ValueError(f"舌の設定に {'・'.join(bad)} はありません。使えるのは {'、'.join(SET)}")
    return SET | dict(own or {})


def ride(out):
    """舌が下唇に乗っている割合。出した量 → 0〜1"""
    return np.clip(np.asarray(out, float) / STEPS[1][0], 0, 1)


def weights(r):
    """出す途中の形・外へ出た舌の曲げ・唇に乗る動きの量を足す。上と下、左と右、尖らすと広げるは、打ち消し合わせてから掛ける"""
    if "tongueOut" not in r and not any(k in r for k in MOVES): return r
    g = lambda k: np.asarray(r.get(k, 0.), float)
    for a, b in (("tongueUp", "tongueDown"), ("tongueLeft", "tongueRight"), ("tongueNarrow", "tongueWide")):
        if a in r and b in r: d = g(a) - g(b); r[a], r[b] = np.maximum(d, 0), np.maximum(-d, 0)
    out = np.clip(g("tongueOut"), 0, 1); at = [0., *(v for v, _ in STEPS), 1.]
    for i, (_, n) in enumerate(STEPS): r[n] = np.interp(out, at, np.eye(len(at))[i + 1])
    past = np.clip((out - STEPS[0][0]) / (1 - STEPS[0][0]), 0, 1)
    for k in [k for k in r if not k.startswith(SKIP)]: r[RIDE + k] = ride(out) * g(k)
    for k in MOVES:
        if k in r: r[PAIR[k]] = past * g(k)
    for (a, b), n in BOTH.items():
        if a in r and b in r: r[n] = past * g(a) * g(b)
    return r


TRACK = {"out": (0, 1), "up": (-1, 1), "side": (-1, 1), "shape": (-1, 1), "cup": (0, 1)}      # カットに書く動き
SWING = {"左右": lambda x: dict(side=.85 * np.sin(x)), "上下": lambda x: dict(up=.75 * np.sin(x)), "ぐるり": lambda x: dict(side=.8 * np.sin(x), up=.7 * np.cos(x)), "ぺろぺろ": lambda x: dict(out=.5 * (1 - np.cos(x)) / 2, up=.6 * np.sin(x))}      # くり返す動き。x は 1 回で 2π


def check(q):
    """カットの "tongue" の書き方を確かめる"""
    num = lambda v: isinstance(v, (int, float)) and not isinstance(v, bool) and np.isfinite(v)
    if not isinstance(q, list): raise ValueError('：[{"t": 0, "out": .6, "up": -.8}, …] のように、配列で書いてください')
    for i, e in enumerate(q):
        if not isinstance(e, dict) or set(e) - {"t", "over", "move", "times", "seconds", *TRACK}: raise ValueError(f"[{i}]：使えるのは t, over, move, times, seconds, {', '.join(TRACK)}")
        if "move" in e and e["move"] not in SWING: raise ValueError(f"[{i}].move：{'、'.join(SWING)} のどれかにしてください")
        for k, v in e.items():
            if k == "move": continue
            lo, hi = TRACK.get(k, (0, 1e6))
            if not num(v) or not lo <= v <= hi: raise ValueError(f"[{i}].{k}：{lo}〜{hi} の数にしてください" if k in TRACK else f"[{i}].{k}：0以上の数にしてください")


def track(shots, fr, fps):
    """カットの "tongue" → {項目: (F,)}。{"t": 秒, "over": 変わる秒数（既定 .2）, "out": 出す量, "up": 上＋・下−, "side": 本人の左＋・右−, "shape": 広げる＋・尖らす−, "cup": くぼませる}。
    書かない項目は前のまま。"move": "左右"・"上下"・"ぐるり"・"ぺろぺろ" を書くと、"times" 回（既定 2）を "seconds" 秒（既定 1.2）かけてくり返す"""
    if not any(s.get("tongue") for s in shots): return {}
    F = fr[-1][0] + fr[-1][1]; X = {k: np.zeros(F) for k in TRACK}
    for s, (a, n) in zip(shots, fr):
        t = np.arange(n) / fps; v = {k: np.zeros(n) for k in TRACK}; L = sorted(s.get("tongue") or [], key=lambda e: e.get("t", 0))
        for q, e in enumerate(L):
            t0, d = float(e.get("t", 0)), max(float(e.get("over", .2)), 1e-3); w = np.ones(n) if t0 <= 0 and q == 0 else ss(t0, t0 + d, t)
            for k in TRACK:
                if k in e: v[k] = v[k] * (1 - w) + float(e[k]) * w
        for e in L:
            if "move" in e:
                t0, d, m = float(e.get("t", 0)), max(float(e.get("seconds", 1.2)), 1e-3), float(e.get("times", 2)); u = np.clip((t - t0) / d, 0, 1); g = ss(0, .12, u) * (1 - ss(.88, 1., u))
                for k, y in SWING[e["move"]](2 * np.pi * m * u).items(): v[k] = np.clip(v[k] + y * g, *TRACK[k])
        for k in TRACK: X[k][a:a + n] = v[k]
    p = lambda x: np.maximum(x, 0); r = {"tongueOut": X["out"], "tongueUp": p(X["up"]), "tongueDown": p(-X["up"]), "tongueLeft": p(X["side"]), "tongueRight": p(-X["side"]), "tongueWide": p(X["shape"]), "tongueNarrow": p(-X["shape"]), "tongueCup": X["cup"]}; return {k: v for k, v in r.items() if v.any()}


def _frames(th, ps):
    """向きの表（上下の角度 th、舌の面の中での左右の角度 ps）→ 芯の向きと、舌の幅の向き。左右は、舌の面に垂直な軸で曲げる（垂れた舌は、正面から見て振り子のように振れる）"""
    R = np.eye(3); D, W = np.empty((len(th), 3)), np.empty((len(th), 3)); dt, dp = np.diff(th, prepend=0.), np.diff(ps, prepend=0.)      # R の列：前・左・上
    for i, (x, y) in enumerate(zip(dt, dp)):
        c, d = np.cos(x), np.sin(x); R = R @ np.array([[c, 0, -d], [0, 1, 0], [d, 0, c]]); c, d = np.cos(y), np.sin(y); R = R @ np.array([[c, -d, 0], [d, c, 0], [0, 0, 1]]); D[i], W[i] = R[:, 0], R[:, 1]
    return D, W


def _pose(s, w=1., up=0., down=0., side=0., narrow=0., wide=0., cup=0., long=1., fall=1.):
    """出す量 w のときの舌の形 (列, 断面, 3)。列は 先 → 付け根 → 付け根の裏。
    舌は1枚の厚い板とみなし、奥から先まで同じ幅のまま、全体が前へ出る。まん中だけを引き出すと、付け根に肩、唇に首ができて、伸びた粘土に見える。
    long 出ている長さの割合、fall 先の下がり方の割合"""
    q, H, M, n, rad = s["q"], s["H"], s["M"], s["front"], np.radians
    fw = 1 + (q["narrow"][0] - 1) * narrow + (q["broad"][0] - 1) * wide; fl = 1 + (q["narrow"][1] - 1) * narrow + (q["broad"][1] - 1) * wide
    root, out, gape = q["root"] * H, q["out"] * H * fl * long, s["gape"] * w; W = min(q["wide"] * fw, .93) * M; full = root + out; k = 400; a = np.linspace(0, full, k); x = a / full      # x 付け根で 0、先で 1
    u = np.clip((a - root) / max(out, .3 * q["out"] * H), -9, 1); base = np.arcsin(np.clip(q["rise"] * gape / root, 0, .8))      # u 唇で 0、先で 1
    th = -base * (.92 + .16 * ss(0., 1., a / root)) - rad(q["droop"] * fall) * ss(-.25, 1., u) + rad(q["up"] * up) * ss(-.10, 1., u) - rad(q["down"] * down) * ss(-.25, .8, u); ps = rad(q["side"] * side) * ss(.05, 1., x)
    D, B0 = _frames(th, ps); da = a[1] - a[0]; P = np.r_[np.zeros((1, 3)), np.cumsum((D[1:] + D[:-1]) / 2 * da, axis=0)]; at = np.array([np.interp(root, a, P[:, i]) for i in range(3)])
    thick = min(q["thick"] * H, .19 * gape); L = s["lo"] + w * s["move"]; o = np.argsort(np.abs(L[:, 1] - s["y"])); g_y = np.linspace(0, .84 * M, 24); bowl = np.interp(g_y, np.abs(L[o, 1] - s["y"]), np.maximum.accumulate(L[o, 2])); bowl -= bowl[0]; lip = L[s["mid"]] + [-.004 * H, 0, thick + q["gap"] * H + q["lay"][1] * (1 - up) * float(np.interp(W, g_y, bowl))]; P = P - [at[0], 0, at[2]] + [lip[0], s["y"], lip[2]]      # 左右へ曲げるときは付け根が動かず、唇を通る所からもう寄っている
    e = (1 - s["tau"]) * full; I = lambda X, e=e: np.stack([np.interp(e, a, X[:, i]) for i in range(3)], 1); C, T, B = I(P), I(D), I(B0); T /= np.linalg.norm(T, axis=1, keepdims=True); B -= (B * T).sum(1, keepdims=True) * T; B /= np.linalg.norm(B, axis=1, keepdims=True); N = np.cross(T, B)
    tip, end = 1.02 * q["wide"] * M * (1 + .60 * narrow), .62 * root; left = np.clip((full - e) / tip, .004, 1); back = np.clip(e / end, 0, 1); arc = lambda t, g=2.: (1 - (1 - t) ** g) ** (1 / g)      # 先と付け根の丸み
    wd = W * arc(left, 2. - .30 * narrow) * (.20 + .80 * arc(back)); h = thick * arc(np.clip((full - e) / (.34 * tip), .012, 1)) * (.55 + .45 * ss(0., 1.5, (full - e) / tip)) * (.12 + .88 * arc(np.clip(back * 1.4, 0, 1))) * (1 + .15 * narrow - .12 * wide)
    b = s["rows"] - n; t = np.arange(1, b + 1) / b; ph = rad(105) * t; r = .055 * H * w ** 2; t0, n0 = T[-1], N[-1]      # 付け根の裏：同じ幅から、後ろへ回って下がる。正面からは見えない
    C = np.r_[C, C[-1] - t0 * (r * np.sin(ph))[:, None] - n0 * (r * (1 - np.cos(ph)))[:, None]]; N = np.r_[N, n0 * np.cos(ph)[:, None] - t0 * np.sin(ph)[:, None]]; B = np.r_[B, np.repeat(B[-1:], b, 0)]; wd = np.r_[wd, wd[-1] * (1 - .55 * t ** 1.5)]; h = np.r_[h, h[-1] * (1 - .5 * t)]; e = np.r_[e, np.full(b, 0.)]
    c, z = np.repeat(s["c"][1][None], s["rows"], 0), s["z"][1]; c[:, 11:14] = 0.; g_ = np.r_[s["open"], np.zeros(b)]; c[:, s["split"][0]] = .030 * g_; c[:, s["split"][1]] = -.030 * g_; y = wd[:, None] * c; v = h[:, None] * z * np.where(z < 0, 1 + 1.7 * (1 - ss(.30 * root, .98 * root, e))[:, None], 1.) + cup * q["cup"] * wd[:, None] * (c ** 2 - .35)
    X = np.zeros(n); far = lip[0] + .2; m = e[:n] > root      # 唇の外では、肌の手前へ出す
    if m.any():
        for g in (-.6, 0., .6):
            p = C[:n][m] + B[:n][m] * (wd[:n][m] * g)[:, None]; d, _ = s["skin"](w).ray(np.c_[np.full(m.sum(), far), p[:, 1:]], np.broadcast_to([-1., 0, 0], p.shape)); X[m] = np.maximum(X[m], np.where(np.isfinite(d), far - d + np.abs(N[:n][m][:, 0]) * h[:n][m] + q["gap"] * H - p[:, 0], 0))
        X = np.maximum.accumulate(X[::-1])[::-1]; ker = np.exp(-.5 * (np.arange(-4, 5) / 2.) ** 2); C[:n, 0] += np.convolve(np.pad(X, 4, mode="edge"), ker / ker.sum(), "valid") * ss(root * .6, root * 1.02, e[:n])
    v = v - .20 * wd[:, None] * c ** 2 * (1 - ss(0., root, e))[:, None]      # 付け根は、まん中が高い山なり
    P = C[:, None] + B[:, None] * y[..., None]      # 下唇は口角へ向けて高い。舌もその丸みに沿わせる。奥から先まで同じ丸みにしないと、斜めから見た縁が唇の所で波打つ
    v = v + (np.interp(np.abs(P[..., 1] - s["y"]), g_y, bowl)) * q["lay"][0]; return P + N[:, None] * v[..., None]


def _mesh(b):
    """今の舌を、同じ形のまま細かく割る。手前の面の列を FINE 倍にし、まん中に、閉じた溝の線を2本入れる（普段は幅 0 なので見えない）"""
    from .oral import HILL
    from .parts import tube
    i = b.i(NAME); V = b.V(NAME); C = b.z[f"{i}_col"].astype(float); n = len(HILL["t"]); drawn = len(V) == n * 44 and len(np.unique(C.round(4), axis=0)) == 2; n = n if drawn else len(V) // 44; seam = int(np.sum(np.array(HILL["t"]) < .5)) - 1 if drawn else int(round(.55 * (n - 1))); fine = FINE if drawn else 1      # 絵の口の舌は、手前の明るい面と奥の暗い面が、seam で色を替える
    at = np.r_[np.arange(seam * fine + 1) / fine, np.arange(seam + 1, n)]; lo = np.minimum(np.floor(at).astype(int), n - 1); hi = np.minimum(lo + 1, n - 1); f = (at - lo)[:, None, None]; cols = np.r_[0:12, 11, 11, 12:44]      # 11 が上の面のまん中
    def cut(X): X = X.reshape(n, 44, -1); return (X[lo] * (1 - f) + X[hi] * f)[:, cols].reshape(len(at) * len(cols), -1)
    K = {k: cut(b.key(NAME, k)) for k in b.keys(NAME)}; P = cut(V); _, T = tube(P.reshape(len(at), len(cols), 3)); return P, T, cut(C), K, seam * fine + 1, len(cols), len(at)


def _seat(b, q, front, rows):
    """顔から、口の幅・下唇の線と、舌を出したときの動き・肌を測る"""
    from . import lipline
    f = b.face; F = b.V(f); up, lo = lipline.rims(b); D = b.key(f, "tongueOut"); H = b.unit; M = float(np.abs(F[np.r_[up, lo], 1] - b.mid).max()); mid = int(np.argmin(np.abs(F[lo, 1] - b.mid))); u = up[np.argmin(np.abs(F[up, 1] - b.mid))]
    a = np.linspace(0, 2 * np.pi, 44, endpoint=False)[np.r_[0:12, 11, 11, 12:44]]; flat = lambda r: (lambda t: (np.sign(np.cos(t)) * np.abs(np.cos(t)) ** .82, np.sign(np.sin(t)) * np.abs(np.sin(t)) ** .80))(np.where(a <= np.pi + 1e-6, r + (np.pi - 2 * r) * a / np.pi, np.pi - r + (np.pi + 2 * r) * (a - np.pi) / np.pi)); (c0, z0), (c, z) = flat(0.), flat(ROLL); back = np.where(a > np.pi + 1e-6, np.minimum(a - np.pi, 2 * np.pi - a), 0) * (np.pi + 2 * ROLL) / np.pi / ROLL; tau = np.linspace(0, 1, front) ** 1.3; shut = ss(.06, .22, tau) * (1 - ss(.78, .95, tau)); T = b.T(f); k = b.kind(f); memo = {}
    def skin(w):
        if w not in memo: P = F + w * D; C = P[T].mean(1); memo[w] = Tree(P, T[np.isin(k, ("skin", "skin_plain")) & (np.abs(C[:, 1] - b.mid) < 2.2 * M) & (C[:, 2] < P[u, 2] + .02 * H) & (C[:, 2] > b.info["landmarks"]["chin"][2] - .01)])
        return memo[w]
    return dict(q=q, H=H, M=M, y=b.mid, front=front, rows=rows, tau=tau, c=(c0, c), z=(z0, z), open=shut, split=(11, 13), back=back, lo=F[lo], move=D[lo], mid=mid, low=lo[mid], skin=skin, gape=float((F + D)[u, 2] - (F + D)[lo[mid], 2]), top=float((F + D)[u, 0]))


def _inner(V, s, front, m):
    """口の中にあるときの舌の動き。手前の丘の高さ・左右・幅・くぼみを変える"""
    H, M = s["H"], s["M"]; g = np.repeat(np.r_[np.ones(front), np.linspace(.8, .1, len(V) // m - front)], m); y = V[:, 1] - s["y"]; top = V[:, 2].max(); base = V[:, 2].min(); r = np.clip((V[:, 2] - base) / max(top - base, 1e-9), 0, 1); O = 0 * y; w = np.abs(y) / max(np.abs(y).max(), 1e-9)
    return {"tongueUp": np.c_[-.006 * H * g, O, .050 * H * g * r], "tongueDown": np.c_[O, O, -.030 * H * (.4 + .6 * g) * r], "tongueLeft": np.c_[O, .22 * M * g, O], "tongueRight": np.c_[O, -.22 * M * g, O], "tongueNarrow": np.c_[O, -.34 * y, .010 * H * r], "tongueWide": np.c_[O, .16 * y, -.008 * H * r], "tongueCup": np.c_[O, .10 * y, H * (.058 * ss(.40, .90, w) * (.45 + .55 * g) - .036 * r * (1 - ss(.10, .65, w)))]}


def wear(b, own=None):
    """b の舌に動きを足し、測った値を返す"""
    if NAME not in b.names or STEPS[0][1] in b.keys(NAME): return None      # 舌が無い、またはもう付いている
    q = setting(own); V, T, col, K, front, m, rows = _mesh(b); s = _seat(b, q, front, rows); H = s["H"]; n = front * m; O = np.zeros_like(V); full = lambda *a, **p: _pose(s, *a, **p).reshape(-1, 3)
    V1 = full(); K["tongueOut"] = V1 - V; a, b_ = STEPS[0][0], STEPS[1][0]      # 口の中で板の形になる → 下唇を越える → 先が下がる
    K[STEPS[0][1]] = full(a, long=.10, fall=.2) - (V + a * K["tongueOut"]); K[STEPS[1][1]] = full(b_, long=.62, fall=.7) - (V + b_ * K["tongueOut"])
    inner = _inner(V, s, front, m)
    for k, p in (("tongueUp", dict(up=1.)), ("tongueDown", dict(down=1.)), ("tongueLeft", dict(side=1.)), ("tongueRight", dict(side=-1.)), ("tongueNarrow", dict(narrow=1.)), ("tongueWide", dict(wide=1.)), ("tongueCup", dict(cup=1.))): K[k] = inner[k]; K[PAIR[k]] = full(**p) - V1 - inner[k]
    for (x, y), k in BOTH.items(): K[k] = full(**{x[6:].lower(): 1., "side": 1. if y == "tongueLeft" else -1.}) - V1 - K[x] - K[PAIR[x]] - K[y] - K[PAIR[y]]
    for k in b.keys(b.face):      # 口の動きでは、舌が丸ごと下唇に乗って動く
        if not k.startswith(SKIP): d = b.key(b.face, k)[s["low"]] - K.get(k, O); K[RIDE + k] = np.where(np.abs(d).max() > 3e-4, d, 0)
    X, y = V1 - [s["lo"][s["mid"], 0], s["y"], 0], np.c_[np.ones(n), V[:n, 1] - s["y"]]      # 向きの補正（film/view.py）は、口の中の位置のまま掛けると、伸びた先が斜めにゆがむ。口の左右の位置だけで決まる動きに直して、先まで同じように掛ける
    for k in (k for k in b.keys(NAME) if k.startswith(FRONT)): q_ = np.linalg.lstsq(y, K[k][:n], rcond=None)[0]; K[RIDE + k[5:]] = q_[0] + X[:, 1:2] * q_[1] - X[:, :1] * [0, q_[1, 0], 0] - K[k]
    i = np.arange(n) % m; col[:n] *= np.where((i == 12)[:, None], q["groove"], 1 - (1 - np.array(q["under"])) * (np.clip(s["back"][i], 0, 1.2) / 1.2 * np.clip(np.arange(n) // m / 5, .2, 1))[:, None]); b.info["materials"][MAT]["vcol"] = True; b.add(NAME, V, T, MAT, np.zeros((len(V), 2)), K, col=col)
    return {"口の幅の半分 mm": round(s["M"] * 1000, 1), "舌を出したときの口の開き mm": round(s["gape"] * 1000, 1), "上唇からの突き出し mm": round(float(V1[:n, 0].max() - s["top"]) * 1000, 1)}
