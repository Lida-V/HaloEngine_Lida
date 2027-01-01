# Copyright (c) 2026 Lida
"""胸・おへそ・肩・わきの、網目の輪。測る・作る・整える。立ち姿の形は変えない。作品の loops.json に書く（値は `python -m halo loops <作品> --write` が作る）。
  {"胸": {"make": true, "even": 1}, "おへそ": {"make": {"at": 97.8}}, "肩": {"even": 1}, "わき": {"even": 1}}
    make   輪で囲む。胸は、ふくらみの中心の 4×4 マス（粗い網目のとき）を2重に囲む。おへそは切れ込みも作る（値は halo/body/navel.py と同じ）。もう囲まれている体には書かない
    valley 胸だけ。途中の高さで左右の胸がつながって谷が浅くなった所を、上下と同じ深さまで下げる（true）。山と、その外側は動かさない
    under  胸だけ。胸の下の折れ目に沿う線が V 字に寄った所を、点を面の上で滑らせてならす（true。形は変えない）。{"height": 110.8} と書くと、先に折れ目をその高さ cm へ動かす（いちばん出る所も6割ほど一緒に動く）
    even   動かしたときに四角がつぶれないよう、点を面の上で並べ直す強さ（0〜1）
考え方：輪は、丸みの縁と、曲がる所に沿わせる。胸は胴に付いた別の丸みなので同心の輪で、おへそは切れ込みを囲む輪で受ける。肩とわきは、腕の付け根を一周する輪が腕の動きを受ける。
並べ直しは、立ち姿だけでなく、腕を下ろす・上げる・前や後ろへ出す・体を曲げる姿を一緒に見て、どの姿でも四角の形が保たれる場所へ点を滑らせる。強く折れた線（わきの折れ目）の点は動かさない。
骨への付き方と曲げの補正は、移った先の面から読み直す。試験は tests/loops_check.py、図は docs/参考/トポロジー"""
import json
from pathlib import Path

import numpy as np

FILE = "loops.json"
NAMES = "胸", "おへそ", "肩", "わき"
BENT = 30.          # 胸の下の折れ目に沿う線が、これより強く曲がっていたら知らせる（度）
SQUASH = 55.        # 角が直角からこれより外れた四角を、つぶれたとみなす（度）
SHARP = 30., 48.    # これより折れた線の点は動かさない（度。手前から弱める）
TIMES, STEP = 40, .45    # ならす回数と、1回に動かす割合
TURN, SLIDE, EASE = 60, .0004, .15      # 角を起こす回数、1回に動かす長さ m、その間にならす割合
COARSE = .012       # 四角の辺の中央値がこれより長ければ、粗い網目とみなす m
FAIL = "マス目がそろわず、囲めなかった"
KEEP = .11          # 並べ直しで許す、立ち姿の面のずれ（四角の辺の長さに対する割合。粗い網目ほど、点が動くと面もずれる）


def validate(q):
    if not isinstance(q, dict) or set(q) - {*NAMES, "note"}: raise ValueError(f"loops に書けるのは {'・'.join(NAMES)}・note です")
    for n in NAMES:
        v = q.get(n)
        if v is None: continue
        may = {"even", *(("make",) if n in NAMES[:2] else ()), *(("valley", "under") if n == "胸" else ())}
        if not isinstance(v, dict) or not v or set(v) - may: raise ValueError(f"loops: {n} に書けるのは {'・'.join(sorted(may))} です")
        e = v.get("even", 1)
        if isinstance(e, bool) or not isinstance(e, (int, float)) or not 0 <= e <= 1: raise ValueError(f"loops: {n} の even は 0〜1 です")
        if v.get("valley", True) is not True: raise ValueError("loops: 胸 の valley は true です")
        u = v.get("under", True); h = u.get("height") if isinstance(u, dict) else 100
        if not (u is True or isinstance(u, dict) and set(u) == {"height"}) or isinstance(h, bool) or not isinstance(h, (int, float)) or not 20 < h < 250: raise ValueError('loops: 胸 の under は true か {"height": 折れ目の高さ cm} です')
        if "make" in v and not (v["make"] is True or n == "おへそ" and isinstance(v["make"], dict)): raise ValueError(f"loops: {n} の make は true{'か、navel と同じ値' if n == 'おへそ' else ''} です")
        if isinstance(v.get("make"), dict): from . import navel; navel.validate(v["make"])
    return q


def load(folder):
    p = Path(folder) / FILE
    if not p.is_file(): return None
    try: q = validate(json.loads(p.read_text("utf8")))
    except json.JSONDecodeError as e: raise ValueError(f"{p} を読めません（{e}）") from None
    except ValueError as e: raise ValueError(f"{p}：{e}") from None
    return {k: v for k, v in q.items() if k != "note"} or None


class Mesh:
    """肌の四角の網目。同じ場所の点を1つにまとめる"""
    def __init__(s, b):
        from ..modeling import pair_triangles
        p = s.p = b.face; s.b, s.r = b, b.rig; s.g = g = p.weld if p.weld is not None else np.arange(len(p.V)); s.m = g.max() + 1; s.first = np.full(s.m, -1); s.first[g[::-1]] = np.arange(len(g))[::-1]; s.used = np.zeros(s.m, bool); s.used[g[np.asarray(p.T)]] = True      # 囲むと、張り替わった元の点が面を持たずに残る
        s.V = np.asarray(p.V, float)[s.first]; Q = pair_triangles(p.T)[0] if p.quads is None or np.shape(p.quads)[-1] != 4 else np.asarray(p.quads); Q = Q[(Q >= 0).all(1)]; s.raw = Q; Q = g[Q]; k = np.array([len(set(x)) == 4 for x in Q.tolist()], bool); s.Q, s.raw = Q[k], s.raw[k]; s.T = g[np.asarray(p.T)]
        s.E = np.unique(np.sort(np.concatenate([s.Q[:, [i, (i + 1) % 4]] for i in range(4)]), 1), axis=0); s.val = np.bincount(s.E.ravel(), minlength=s.m)
        s.W = {n: np.asarray(w, float)[s.first] for n, w in p.W.items()}

    def on(s, *names): return sum((w for n, w in s.W.items() if n.startswith(names)), np.zeros(s.m))
    def H(s, n): return s.r.H[s.r.i[n]]


def poses(b, name, side="L"):
    """name を動かす姿 → {名前: 骨の回転}。腕は曲げの補正の姿、おへそは体を前後に曲げた姿"""
    from . import fix
    r = b.rig
    if name == "おへそ":
        o = {}
        for lab, a in (("前へ曲げる", 35.), ("反らす", -25.)):
            t = np.radians(a / 2); R = np.array([[np.cos(t), 0, np.sin(t)], [0, 1, 0], [-np.sin(t), 0, np.cos(t)]]); o[lab] = {n: R[None] for n in ("Spine", "Chest")}
        return o
    say = {"arm_down": "腕を下ろす", "arm_up": "腕を上げる", "arm_fwd": "腕を前へ", "arm_back": "腕を後ろへ"}
    return {f"{say[q['group']]} {q['deg']:g}度": fix.pose_G(r, q, None, side) for q in fix.poses().values() if q["group"] in say}


def bent(M, G):
    """姿 G にした肌の点（まとめた点）"""
    p, r = M.p, M.r; D, P = r.fk(G, np.zeros((1, 3)))[:2]; X = M.V.copy()
    for k, v in M.b.drive(D).items():
        if k in p.keys and abs(float(np.ravel(v)[0])) > 1e-6: X += np.asarray(p.keys[k], float)[M.first] * float(np.ravel(v)[0])
    o = np.zeros_like(X)
    for n, w in M.W.items():
        k = np.flatnonzero(w > 1e-6); i = r.i[n]; o[k] += w[k, None] * ((X[k] - r.H[i]) @ D[i, 0].T + P[i, 0])
    return o


def shape(X, Q):
    """四角ごとの、角の直角からのずれ（度）と、4辺の長さ"""
    e = np.roll(X[Q], -1, 1) - X[Q]; l = np.linalg.norm(e, axis=2); u = e / np.maximum(l, 1e-12)[..., None]
    return np.abs(np.degrees(np.arccos(np.clip(-(np.roll(u, 1, 1) * u).sum(2), -1, 1))) - 90).max(1), l


def places(M):
    """見る所の中心・向き・大きさ → {名前: dict(c 中心, n 向き, r 半径)}（本人の左）"""
    V, b = M.V, M.b; a, ch, sp = M.H("UpperArm.L"), M.H("Chest"), M.H("Spine"); trunk = (M.on("Head", "Neck", "Jaw", "Eye", "UpperArm", "Forearm", "Hand", "Finger") < .3) & M.used
    k = np.flatnonzero(trunk & (V[:, 1] > .25 * a[1]) & (V[:, 1] < .95 * a[1]) & (V[:, 2] > ch[2] - .02) & (V[:, 2] < a[2] - .04))
    if not len(k): raise ValueError("loops: 胸の肌の面が見つかりません（服で隠した肌は外れるので、服を着せる前の体で測ってください）")
    i = k[V[k, 0].argmax()]; near = k[np.linalg.norm(V[k] - V[i], axis=1) < .02]; w = np.exp((V[near, 0] - V[i, 0]) / .002); c = (V[near] * w[:, None]).sum(0) / w.sum()
    s = (a[1] / .128 + (a[2] - ch[2]) / .215) / 2      # 体の大きさ
    at = navel_at(M); f = np.flatnonzero(trunk & (np.abs(V[:, 1]) < .01) & (np.abs(V[:, 2] - at) < .02) & (V[:, 0] > sp[0]))
    return dict(胸=dict(c=c, n=np.array([1., .25, 0]), r=.075 * s), おへそ=dict(c=np.array([V[f, 0].max() if len(f) else sp[0] + .1, 0, at]), n=np.array([1., 0, 0]), r=.032 * s), 肩=dict(c=a, n=None, r=.085 * s), わき=dict(c=a, n=None, r=.10 * s))


def navel_at(M):
    """おへその高さ m。股関節と胸の骨の間、下から 0.32 の所（リダと標準の体の比から）"""
    p, c = M.H("Pelvis")[2], M.H("Chest")[2]; return float(p + .49 * (c - p))


def region(M, name, at=None):
    """name の範囲。点ごとの 0〜1（外へ向かって弱める）。左右とも"""
    q = (at or places(M))[name]; V = M.V * [1, 1, 1]; flip = V.copy(); flip[:, 1] = np.abs(flip[:, 1]); c, r = q["c"], q["r"]; d = np.linalg.norm(flip - c, axis=1); fade = lambda x, lo, hi: np.clip((hi - x) / (hi - lo), 0, 1); skip = 1 - np.clip(M.on("Head", "Neck", "Jaw", "Eye", "Hand") * 2, 0, 1); w = fade(d, r, r * 1.35) * skip * M.used
    if name == "胸": w = w * np.clip((flip[:, 0] - (M.H("Chest")[0] + .01)) / .02, 0, 1)
    if name == "おへそ": w = w * (V[:, 0] > M.H("Spine")[0])
    if name in ("肩", "わき"):
        low = np.clip((c[2] - .012 - flip[:, 2]) / .02 + .5, 0, 1); w = w * (low if name == "わき" else 1 - low)
    return w


def _front(M, at):
    """胸の前の面を、高さ×横の格子で読む → (高さ m, 横 m, 前への位置 m [左右の平均], 谷の深さ m, 山の番号)"""
    from ..core.geom import Tree
    q = at["胸"]; c, r = q["c"], q["r"]; H = c[2] + np.arange(-.45, .85, .04) * r; Y = np.linspace(0, 1, 26) * (c[1] + .25 * r); Y[0] = 2e-4; t = Tree(M.V, M.T); n = len(H) * len(Y); z, y = np.repeat(H, len(Y)), np.tile(Y, len(H))
    X = np.mean([.8 - np.ravel(t.ray(np.stack([np.full(n, .8), y * s, z], 1), np.tile([-1., 0, 0], (n, 1)), 1.2)[0]) for s in (1, -1)], 0).reshape(len(H), -1); X = np.where(np.isfinite(X), X, -1.); i = X.argmax(1); return H, Y, X, X.max(1) - X[:, 0], i


def valley(M, at):
    """胸の谷が、上から下まで続いているか → dict(深さmm={高さcm: mm}, つながり=None か (高さcm, 深さmm, 上下の深さmm))。途中だけ浅い所は、左右の胸の面が橋のようにつながっている（服を着た絵の輪郭を、肌の形として写したときに起きる）"""
    H, _, _, d, _ = _front(M, at); r = at["胸"]["r"]; up = np.maximum.accumulate(d[::-1])[::-1]; low = np.maximum.accumulate(d); side = np.minimum(up, low); gap = np.where(side > .1 * r, side - d, 0); i = int(gap.argmax())
    return dict(深さmm={round(float(h) * 100, 1): round(float(x) * 1000, 1) for h, x in list(zip(H, d))[::3]}, つながり=(round(float(H[i]) * 100, 1), round(float(d[i]) * 1000, 1), round(float(side[i]) * 1000, 1)) if gap[i] > .35 * side[i] else None)


def under(M, at):
    """胸の下の折れ目を、服を着せる前の体で読む → dict(折れ目cm, 頂cm, 奥行きmm, 傾き 度, 横ごと={横cm: 折れ目cm}, 曲がり=(度, 横cm, 高さcm) いちばん強い所, 曲がり数)。
    曲がり：折れ目に沿うはずの網目の線が、点を通るときに面の中で曲がる角度。BENT 度を超える所は、線が V 字に寄っていて、上に着せた布の影の縁が乱れる。折れ目がはっきりしない体では None"""
    from ..core.geom import Tree
    q = at["胸"]; c, r = q["c"], q["r"]; H = c[2] + np.arange(-1.5, .5, .04) * r; Y = c[1] * np.array([.5, .75, 1., 1.25, 1.5]); t = Tree(M.V, M.T); n = len(H) * len(Y); z, y = np.repeat(H, len(Y)), np.tile(Y, len(H))
    X = np.mean([.8 - np.ravel(t.ray(np.stack([np.full(n, .8), y * s, z], 1), np.tile([-1., 0, 0], (n, 1)), 1.2)[0]) for s in (1, -1)], 0).reshape(len(H), -1)

    def line(x):      # 縦の線 → (頂, 折れ目, 奥行き m, 下側の傾き 度)。折れ目は、頂より下で、線がいちばん強く前へ折れ返る所
        if not np.isfinite(x).all(): return None
        x = np.convolve(np.pad(x, 1, "edge"), [.25, .5, .25], "valid"); up = np.flatnonzero(np.abs(H - c[2]) < .4 * r); j = up[x[up].argmax()]; g = np.degrees(np.arctan(np.gradient(x, H))); e = np.gradient(g, H); k = np.arange(2, max(j - 2, 3)); k = k[e[k].argmax()]
        return H[j], H[k], x[j] - x[k], float(g[k:j + 1].max())
    L = [line(x) for x in X.T]; a = line(X.max(1)); L = {round(float(v) * 100, 1): x for v, x in zip(Y, L) if x and x[2] > .05 * r}
    if a is None or a[2] < .05 * r or a[3] < 15 or len(L) < 3: return None
    ys, zs = np.array(sorted(L)) / 100, np.array([L[k][1] for k in sorted(L)]); near = (M.val == 4) & (M.V[:, 1] > .3 * c[1]) & (M.V[:, 1] < 1.9 * c[1]) & (M.V[:, 0] > M.H("Chest")[0]) & (np.abs(M.V[:, 2] - np.interp(M.V[:, 1], ys, zs)) < .3 * r); at_ = {}; face = {}; worst = []
    for i, j in M.E: at_.setdefault(i, []).append(j); at_.setdefault(j, []).append(i)
    pole = (M.val != 4) & (M.val > 0); corner = np.zeros(M.m, bool); corner[np.unique(M.Q[pole[M.Q].any(1)])] = True; near &= ~corner      # 輪の角（辺が3本・5本の点）を回る線は、曲がるのが正しい
    for f in M.Q[near[M.Q].any(1)]:
        for v in f: face.setdefault(v, []).append(set(f.tolist()))
    for v in np.flatnonzero(near):
        N = at_.get(v, []); far = [(i, j) for i in N for j in N if i < j and not any(i in f and j in f for f in face.get(v, []))]      # 向かい合う2本の辺＝1本の線
        if len(N) != 4 or len(face.get(v, [])) != 4 or len(far) != 2: continue
        n = np.cross(M.V[far[0][1]] - M.V[far[0][0]], M.V[far[1][1]] - M.V[far[1][0]]); n /= np.linalg.norm(n) + 1e-12
        for i, j in far:
            p, s = M.V[i] - M.V[v], M.V[j] - M.V[v]; p, s = p - n * (p @ n), s - n * (s @ n)
            if abs(p[2]) + abs(s[2]) < abs(p[1]) + abs(s[1]) + abs(p[0]) + abs(s[0]): worst.append((180 - float(np.degrees(np.arccos(np.clip(p @ s / (np.linalg.norm(p) * np.linalg.norm(s) + 1e-15), -1, 1)))), v))
    w = max(worst, default=(0., 0)); cm = lambda x: round(float(x) * 100, 1)
    return dict(折れ目cm=cm(a[1]), 頂cm=cm(a[0]), 奥行きmm=round(float(a[2]) * 1000, 1), 傾き=round(a[3]), 横ごと={k: cm(L[k][1]) for k in sorted(L)}, 曲がり=(round(w[0]), cm(M.V[w[1], 1]), cm(M.V[w[1], 2])), 曲がり数=sum(x[0] > BENT for x in worst))


def _goal(d):
    """高さごとの谷の深さ d の、つながった所を、上下の続き（深さと傾き）から埋める → (目標の深さ, すぐ下のつながっていない段)"""
    from scipy.interpolate import CubicHermiteSpline
    n = len(d); side = np.minimum(np.maximum.accumulate(d[::-1])[::-1], np.maximum.accumulate(d)); m = int(np.argmax(side - d)); lo = hi = m
    while lo > 0 and d[lo - 1] > d[lo]: lo -= 1
    while hi < n - 1 and d[hi + 1] > d[hi]: hi += 1
    if d[hi] > 1.05 * d[lo] and hi - m > 2: hi = m + int(np.argmax(d[m:hi + 1] >= .95 * max(d[lo], side[m])))      # 上へ行くほど深い谷は、下と同じ深さまで戻った所から上を残す
    lo, hi = max(lo - 2, 0), min(hi + 1, n - 1); up = lambda k, e: float(np.polyfit(range(len(q := d[max(min(k, k + e), 0):max(k, k + e) + 1])), q, 1)[0]) if 0 < k < n - 1 else 0.
    f = CubicHermiteSpline([lo, hi], [d[lo], d[hi]], [up(lo, -3), up(hi, 3)]); g = d.copy(); k = np.arange(lo, hi + 1); g[k] = np.maximum(np.clip(f(k), 0, 1.25 * max(d[lo], d[hi], side[m])), d[k]); return g, lo


def open_valley(b):
    """左右の胸がつながった高さの、谷の底と壁だけを、上下と同じ深さまで下げる → 動いた量の最大 mm（つながっていなければ 0）"""
    from scipy.interpolate import RegularGridInterpolator
    from scipy.ndimage import gaussian_filter1d
    from ..core.geom import normals
    M = Mesh(b); at = places(M)
    if valley(M, at)["つながり"] is None: return 0.
    H, Y, X, d, i = _front(M, at); goal, k = _goal(d)
    s = (X[k].max() - X[k, :i[k] + 1]) / max(d[k], 1e-6); u = Y[:i[k] + 1] / Y[i[k]]      # 谷の壁の形は、すぐ下の、つながっていない高さから取る
    D = np.array([np.where(Y < Y[j], np.minimum(x.max() - g * np.interp(Y / Y[j], u, s) - x, 0), 0) if g - e > 1e-5 else 0 * x for x, g, e, j in zip(X, goal, d, i)]); D = gaussian_filter1d(D, .8, axis=0); D = np.c_[D[:, :1], D]; f = b.face; T = np.asarray(f.T); g = f.weld if f.weld is not None else np.arange(len(f.V)); n0 = normals(f.V, T, g)
    q = RegularGridInterpolator((H, np.r_[0, Y]), D, bounds_error=False, fill_value=0.)(np.c_[f.V[:, 2], np.abs(f.V[:, 1])]) * np.clip((f.V[:, 0] - (M.H("Chest")[0] + .01)) / .02, 0, 1); f.V = f.V + np.c_[q, 0 * q, 0 * q]
    if f.N is not None: N = f.N + normals(f.V, T, g) - n0; f.N = np.where((np.abs(q) > 0)[:, None] | (np.linalg.norm(f.N, axis=1) > 0)[:, None], N / np.maximum(np.linalg.norm(N, axis=1), 1e-9)[:, None], f.N)
    return round(float(np.abs(q).max()) * 1000, 1)


def lift_under(b, height):
    """胸の下の折れ目を高さ height cm へ動かす → (前の高さ, 後の高さ) cm。いちばん出る所も、その6割ほど一緒に動く（留めると、すぐ下に角が付く）。胸の上と、胸の下の胴は動かさない。面を上下へ寄せるだけで、前後・横の位置は変えない"""
    from ..core.geom import normals
    M = Mesh(b); at = places(M); u = under(M, at)
    if u is None: raise ValueError("loops: 胸の下の折れ目が、はっきりしていないので、高さを動かせません")
    r, cy, top, was = at["胸"]["r"], at["胸"]["c"][1], u["頂cm"] / 100, u["折れ目cm"] / 100; lo, hi = was - .45 * r, was + .5 * (top - was)
    if not lo <= height / 100 <= hi: raise ValueError(f"loops: 胸の下の折れ目の高さは {lo * 100:.1f}〜{hi * 100:.1f}cm にしてください（今は {was * 100:.1f}cm）")
    f = b.face; T = np.asarray(f.T); g = f.weld if f.weld is not None else np.arange(len(f.V)); n0 = normals(f.V, T, g); V0 = np.asarray(f.V, float); ys = np.array(sorted(u["横ごと"])) / 100; zs = np.array([u["横ごと"][k] for k in sorted(u["横ごと"])]) / 100; ss = lambda x: (x := np.clip(x, 0, 1)) * x * (3 - 2 * x)
    y = np.abs(V0[:, 1]); line = np.interp(y, ys, np.clip(zs, was - .3 * r, was + .1 * r)); z = V0[:, 2] - line; w = np.where(z > 0, 1 - ss(z / (np.maximum(top - line, .2 * r) + .9 * r)), 1 - ss(-z / (1.1 * r))) * (1 - ss((y - 1.5 * cy) / (.9 * cy))) * ss((V0[:, 0] - M.H("Chest")[0] - .005) / .03); d = height / 100 - was
    for _ in range(4):      # 折れ目は、線が折れ返る所として読むので、動かした後に読み直して合わせる
        f.V = V0 + np.c_[0 * w, 0 * w, d * w]; now = under(M := Mesh(b), places(M))
        if now is None or abs(e := height / 100 - now["折れ目cm"] / 100) < .0015: break
        d = float(np.clip(d + .8 * e, -.6 * r, .7 * (top - was)))
    if f.N is not None: N = f.N + normals(f.V, T, g) - n0; f.N = np.where((w > 0)[:, None] & (np.linalg.norm(f.N, axis=1) > 0)[:, None], N / np.maximum(np.linalg.norm(N, axis=1), 1e-9)[:, None], f.N)
    b.rig.__dict__.pop("_single_pose", None); return u["折れ目cm"], now and now["折れ目cm"]


def smooth_under(b):
    """胸の下の折れ目に沿う線の V 字を、点を今の面の上で滑らせてならす → (前の V 字の数, 後の数)。形は変えない。V 字が消えた所で止める"""
    from . import form
    M = Mesh(b); at = places(M); u = under(M, at)
    if u is None or not u["曲がり数"]: return (0, 0) if u is None else (u["曲がり数"], 0)
    c, r = at["胸"]["c"] * 100, at["胸"]["r"] * 100; zs = [min(max(z, u["折れ目cm"] - .4 * r), u["折れ目cm"] + .1 * r) for z in u["横ごと"].values()]; q = dict(z=[round(min(zs) - .8 * r, 1), round(max(zs) + .3 * r, 1)], y=[round(.3 * c[1], 1), round(2.05 * c[1], 1)], x=[round(M.H("Chest")[0] * 100 + 1.5, 1), 60], times=20); n = u["曲がり数"]
    for _ in range(6):
        form.apply(b, [{"slide": q}]); v = under(M := Mesh(b), places(M))
        if v is None or not v["曲がり数"]: break
    b.rig.__dict__.pop("_single_pose", None); return n, v["曲がり数"] if v else 0


def trace(M, near):
    """near の点を通る、閉じた辺の輪 → [点の並び]。辺が4本の点を、まっすぐ通り抜けてたどる"""
    Q = M.Q[near[M.Q].any(1)]; side = {}; nb = {}
    for f in Q.tolist():
        for i in range(4): a, b = f[i], f[(i + 1) % 4]; side.setdefault((min(a, b), max(a, b)), []).append(f); nb.setdefault(a, set()).add(b); nb.setdefault(b, set()).add(a)
    share = {e: {v for f in F for v in f} for e, F in side.items()}; seen, out = set(), []
    for e in side:
        if e in seen or not (near[e[0]] and near[e[1]]): continue
        a, b = e; L = [a, b]; ok = False
        for _ in range(600):
            k = [x for x in nb[b] if x != a and x not in share[(min(a, b), max(a, b))]] if M.val[b] == 4 and len(nb[b]) == 4 else []
            if len(k) != 1: break
            a, b = b, k[0]
            if b == L[0] and (min(a, b), max(a, b)) != e: ok = True; seen |= {(min(x, y), max(x, y)) for x, y in zip(L, L[1:] + L[:1])}; break
            if b in L[1:]: break
            L.append(b)
        if ok and len(L) > 5: out.append(np.array(L))
    return out


def circles(M, name, at=None):
    """name を囲む閉じた輪 → [dict(輪の点, 半径 cm, ゆがみ %)]（内から外へ。肩・わきは腕を一周する輪で、付け根からの距離 cm）"""
    q = (at or places(M))[name]; c, r = q["c"], q["r"]; arm = q["n"] is None; reach = .06 if arm else 1.5 * r; V = M.V
    if arm:
        n = M.H("Forearm.L") - c; n = n / np.linalg.norm(n); t = (V - c) @ n; near = (t > -.03) & (t < reach) & (np.linalg.norm(V - c - t[:, None] * n, axis=1) < .14) & (V[:, 1] > .03)
    else: n = q["n"] / np.linalg.norm(q["n"]); near = (np.linalg.norm(V - c, axis=1) < reach) & ((V[:, 1] > -1e-4) | (name == "おへそ"))
    e1 = np.cross(n, [0, 0, 1.] if abs(n[2]) < .9 else [1., 0, 0]); e1 /= np.linalg.norm(e1); e2 = np.cross(n, e1); out = []
    for L in trace(M, near):
        X = V[L] - c; x, y = X @ e1, X @ e2; d = np.diff(np.unwrap(np.arctan2(np.r_[y, y[0]], np.r_[x, x[0]]))).sum()
        if abs(abs(d) - 2 * np.pi) > .5: continue
        k = np.hypot(x - x.mean(), y - y.mean()); out.append(dict(L=L, r=float((X @ n).mean() if arm else k.mean()) * 100, skew=float(k.std() / k.mean() * 100)))
    return sorted(out, key=lambda o: o["r"])


def measure(b, names=NAMES):
    """場所ごとの網目 → {名前: dict(囲む輪, 輪のゆがみ, 極, 辺mm, 姿={姿: (つぶれ %, 伸び, 縮み)}, 最悪)}"""
    M = Mesh(b); at = places(M); out = {}; memo = {}
    for n in names:
        w = region(M, n, at); k = (w[M.Q] > .5).all(1) & (M.V[M.Q][:, :, 1].mean(1) > (-1 if n == "おへそ" else 0)); Q = M.Q[k]
        if len(Q) < 12: out[n] = dict(囲む輪=0, 四角=int(len(Q)), 訳="この場所に四角の網目がありません"); continue
        s0, l0 = shape(M.V, Q); C = circles(M, n, at); u = np.unique(Q); o = {"立ち姿": (round(float((s0 > SQUASH).mean() * 100), 1), 1., 1.)}
        for lab, G in poses(b, n).items():
            if lab not in memo: memo[lab] = bent(M, G)
            s, l = shape(memo[lab], Q); z = l / np.maximum(l0, 1e-9); o[lab] = (round(float((s > SQUASH).mean() * 100), 1), round(float(np.percentile(z, 98)), 2), round(float(np.percentile(z, 2)), 2))
        i = max(o, key=lambda x: o[x][0]); out[n] = dict(囲む輪=len(C), 輪=[round(x["r"], 1) for x in C], **({"谷": valley(M, at), "胸の下": under(M, at)} if n == "胸" else {}), ゆがみ=round(float(np.mean([x["skew"] for x in C])), 1) if C else None, 極=int((M.val[u] != 4).sum()), 四角=int(len(Q)), 辺mm=round(float(np.median(l0)) * 1000, 1), 姿=o, 最悪=(i, o[i][0]))
    return out


def even(b, names, power=1.):
    """names の点を、どの姿でも四角が保たれる場所へ滑らせる → 動かした点の数。b.loops_off に、立ち姿の面のずれ（許す長さに対する割合）を残す"""
    from copy import copy
    from scipy.spatial import cKDTree
    from ..core.geom import Tree
    names = {n: power for n in names} if not isinstance(names, dict) else names
    if "おへそ" in names and len(names) > 1: a = even(b, {n: v for n, v in names.items() if n != "おへそ"}); off = b.loops_off; a += even(b, {"おへそ": names["おへそ"]}); b.loops_off = max(b.loops_off, off); return a      # 動かす姿が違うので、別々に解く
    M = Mesh(b); at = places(M); w = np.max([region(M, n, at) * e for n, e in names.items()], 0); flip = _mirror(M); T = M.T[(M.T[:, 0] != M.T[:, 1]) & (M.T[:, 1] != M.T[:, 2]) & (M.T[:, 2] != M.T[:, 0])]; fold, along = _crease(M.V, T, M.m); e, c = np.unique(np.sort(np.concatenate([T[:, [0, 1]], T[:, [1, 2]], T[:, [2, 0]]]), 1), axis=0, return_counts=True); w[e[c == 1].ravel()] = 0
    b.loops_off = 0.; on = np.flatnonzero((w > .01) & ((M.V[:, 1] > -1e-6) | (flip is None)))      # 左右がそろっていれば、本人の左だけを解いて右へ写す
    if not len(on): return 0
    zone = np.zeros(M.m, bool); zone[M.used] = cKDTree(M.V[on]).query(M.V[M.used], distance_upper_bound=.04)[0] < .04; zone[on] = True      # 計算は、範囲とそのまわり4cmだけで行う
    if flip is not None: zone[flip[on]] = True
    T = T[zone[T].any(1)]; all_ = np.unique(T); m = len(all_); to = np.full(M.m, -1); to[all_] = np.arange(m); T, Q, on = to[T], to[M.Q], to[on]; Q = Q[(Q >= 0).all(1)]; Q = Q[np.isin(Q, on).any(1)]; E = to[M.E]; E = E[(E >= 0).all(1)]; w, fold, along = w[all_], fold[all_], along[all_]; mir = None if flip is None else to[flip[all_[on]]]; whole = M.V; P0 = whole[all_]
    look = [(1., P0)] + [(1., bent(M, G)[all_]) for n in names for G in poses(b, n).values() if n != "肩" or "わき" not in names]
    if flip is None: look += [(1., bent(M, G)[all_]) for n in names if n != "おへそ" for G in poses(b, n, "R").values()]
    tree = Tree(P0, T); near = np.unique(Q); E = E[np.isin(E, on).any(1)]; E = np.r_[E, E[:, ::-1]]; E = E[np.isin(E[:, 0], on)]; ix = np.full(m, -1); ix[on] = np.arange(len(on)); row = ix[E[:, 0]]; deg = np.bincount(row, minlength=len(on))[:, None]; at_ = np.full(m, -1); at_[near] = np.arange(len(near)); frames = [_frames(P0[T], X[T]) for _, X in look]; P = P0.copy(); mid = np.abs(P0[:, 1]) < 1e-5

    def put(P):
        q, t = tree.near(P[near])[:2]; A, B, C = (P0[T[t, i]] for i in range(3)); return q, t, _bary(q, A, B, C)

    def turned(P, d):
        P[on] += d; P[mid, 1] = 0
        if mir is not None: P[mir] = P[on] * [1, -1, 1]
        return P
    near_T = T[np.isin(T, on).any(1)]; lim = KEEP * float(np.median(shape(P0, Q)[1])); far = lambda P: np.linalg.norm(tree.near(P[near_T].mean(1))[0] - P[near_T].mean(1), axis=1)      # 立ち姿の面からのずれ
    best, keep, leash = None, P0.copy(), np.ones((len(on), 1))
    slot = np.full(m, -1); slot[on] = np.arange(len(on)); push = [_frames(X_[T], P0[T], True) for _, X_ in look]; m1, m2 = np.zeros((len(on), 3)), np.zeros(len(on)); f = fold[on][:, None]; hold = lambda d: d * (1 - f) + along[on] * (along[on] * d).sum(1, keepdims=True) * f
    for step in range(TIMES + TURN + 1):
        q, t, k = put(P); now = P.copy(); now[near] = q; X = [np.where(at_[:, None] >= 0, (S[T[t]] * k[..., None]).sum(1)[at_], S) for _, S in look]; bad = [shape(x, Q)[0] for x in X]; worst = np.mean([np.maximum(s - 40, 0).mean() + 3 * np.maximum(s - SQUASH, 0).mean() for s in bad]) + max(np.maximum(s - SQUASH, 0).mean() for s in bad) * 3
        o = far(now)
        if best is None or worst < best - 1e-6 and o.max() <= lim: best, keep = worst, now
        if step == TIMES + TURN: break
        if step == TIMES: P = now = keep.copy(); continue      # いちばん良い所から、角を起こす段へ
        move = np.zeros((len(on), 3)); total = 0.; j = at_[on]
        for (c, _), x, F, s in zip(look, X, frames, bad):      # まわりの点の真ん中へ寄せる
            g = c * (.3 + min(np.maximum(s - 35, 0).mean() / 4, 2.)); d = np.stack([np.bincount(row, (x[E[:, 1]] - x[E[:, 0]])[:, i], len(on)) for i in range(3)], 1) / deg; move += g * np.einsum("nij,nj->ni", F[t[j]], d); total += g
        d = hold(move / total) * w[on][:, None] * (STEP if step < TIMES else EASE)
        if step > TIMES:      # つぶれた角だけを、どの姿でも直角へ近づける
            move = hold(sum(np.einsum("nij,nj->ni", J[t[j]], _lean(x, Q, slot, len(on))) for x, J in zip(X, push))); m1 = .85 * m1 + .15 * move; m2 = .97 * m2 + .03 * (move ** 2).sum(1); n = step - TIMES; d -= SLIDE * w[on][:, None] * (m1 / (1 - .85 ** n)) / np.maximum(np.sqrt(m2 / (1 - .97 ** n)) + .02 * np.sqrt(m2.max()), 1e-12)[:, None]
        l = np.linalg.norm(d, axis=1, keepdims=True); d *= np.minimum(1, .0015 / np.maximum(l, 1e-9)); o_ = np.zeros(m, bool); o_[near_T[o > lim * .8]] = True; o_ = o_[on][:, None]; leash = np.where(o_, leash * .8, leash); P = turned(now, d * leash); P = turned(P, np.where(o_, .25 * (P0[on] - P[on]), 0))      # 面がずれ始めた所は、元の場所へ少し戻し、動ける量を縮める
    x = keep; keep = P0.copy(); keep[on] = x[on]      # 面へ載せ直しただけの、範囲の外の点は元のまま
    if mir is not None: keep[mir] = keep[on] * [1, -1, 1]
    d = np.zeros((M.m, 3)); d[all_] = keep - P0; new = np.asarray(b.face.V, float) + d[M.g]; go = np.abs(d).max(1) > 1e-6; b.loops_off = float(np.max(far(keep))) / lim; p = b.face; old = copy(p); i = np.flatnonzero(go[M.g]); p.V = new.astype(np.asarray(old.V).dtype)
    if len(i): carry_over(old, p, i)
    b.rig.__dict__.pop("_single_pose", None); return int(go.sum())


def _block(M, c, r, sd):
    """ふくらみの中心 c のまわりの、囲むマス目 → (面の番号, 点 → 番地 (-1〜1, -1〜1), 一辺のマスの数)。作れなければ None"""
    from .kneecap import _grid
    V = M.V; C = V[M.Q].mean(1); arm = M.on("UpperArm", "Forearm", "Hand"); n = np.cross(V[M.Q[:, 2]] - V[M.Q[:, 0]], V[M.Q[:, 3]] - V[M.Q[:, 1]]); k = np.flatnonzero((np.linalg.norm(C - c, axis=1) < 2.2 * r) & (n[:, 0] > 0) & (C[:, 1] * (1 if sd == "L" else -1) > 0)); Q = M.Q[k]
    if len(k) < 9: return None
    at = _grid(Q, np.arange(M.m), int(np.linalg.norm(C[k] - c, axis=1).argmin())); own = {}
    for f, ij in at.items():
        for v in Q[f]: own.setdefault(int(v), []).append(ij)
    own = {v: np.mean(x, 0) for v, x in own.items() if len(x) == 4}; u = np.array(list(own)); X = np.array([own[v] for v in u])      # 4面に囲まれた点の番地（面の番地の平均）
    if len(u) < 9: return None
    d = np.linalg.norm(V[u] - c, axis=1); w = np.exp(-(d / d.min().clip(.004)) ** 2 / 2); mid = (X * w[:, None]).sum(0) / w.sum(); h = float(np.median(shape(V, Q[d_[:16]] if (d_ := np.linalg.norm(C[k] - c, axis=1).argsort()) is not None else Q)[1])); face = {tuple(ij): f for f, ij in at.items()}
    for n in range(int(np.clip(round(1.5 * r / h), 3, 12)), 2, -1):
        lo = np.round(mid - (n - 1) / 2).astype(int); F = [face.get((lo[0] + i, lo[1] + j)) for i in range(n) for j in range(n)]
        if any(f is None for f in F): continue
        o = np.unique(Q[F]); g = {int(v): (own[v] - lo + .5) / n * 2 - 1 for v in o if v in own}
        if len(g) == len(o) == (n + 1) ** 2 and np.abs(V[o, 1]).min() > .006 and arm[o].max() < .45: return k[F], g, n
    return None


def chest(b, loops=None):
    """胸のふくらみを、同心の輪で囲む（左右とも）。元の点の番号は変えず、新しい点を後ろへ足す → 囲めたか"""
    from scipy.interpolate import RBFInterpolator
    from ..carry import Carry
    from ..modeling import pair_triangles
    from copy import copy
    M = Mesh(b); p = b.face; q = places(M)["胸"]; box = []
    for sd, s in (("L", 1), ("R", -1)):
        c = q["c"] * [1, s, 1]; x = _block(M, c, q["r"], sd)
        if x is None: return False
        box.append((c, q["n"] * [1, s, 1], *x))
    fine = float(np.median(shape(M.V, M.Q[box[0][2]])[1])) < COARSE * 1.35; loops = loops or (4 if fine else 2); src = copy(p)
    if src.quads is None or np.shape(src.quads)[-1] != 4: src.quads = pair_triangles(p.T)[0]      # 素体は三角の面だけを持っているので、四角にまとめてから切る
    C = Carry(src); from scipy.spatial import cKDTree
    for c, n, F, g, k in box:
        m = M.V[M.Q[F]].mean(1); i = cKDTree(np.array([np.mean([C.V[j] for j in f], 0) for f in C.F])).query(m)[1]; w = float(np.median(shape(M.V, M.Q[F])[1])) * .12; C.do("inset", sel=[int(j) for j in i], w=w); [C.do("inset", w=w * .8) for _ in range(loops - 1)]
    n_ = C.close(); g_ = n_.weld if n_.weld is not None else np.arange(len(n_.V)); n_.V = n_.V.copy(); near = {}; new = np.unique(g_[len(p.V):]); map_ = {}      # 新しい組の番号へ
    for v in np.unique(np.concatenate([list(x[3]) for x in box])): map_[int(v)] = int(g_[M.first[v]])
    Q = np.asarray(n_.quads); Q = g_[Q[(Q >= 0).all(1)]]; Q = Q[np.isin(Q, np.r_[new, list(map_.values())]).any(1)]
    for f in Q.tolist():
        for a, d in zip(f, f[1:] + f[:1]): near.setdefault(a, set()).add(d); near.setdefault(d, set()).add(a)
    put = {}; fresh = set(new.tolist())
    for c, n, F, g, k in box:
        n = n / np.linalg.norm(n); e1 = np.cross([0, 0, 1.], n); e1 /= np.linalg.norm(e1); e2 = np.cross(n, e1); plane = lambda X: np.stack([(X - c) @ e1, (X - c) @ e2], 1); o = np.flatnonzero((np.linalg.norm(M.V - c, axis=1) < 1.7 * q["r"]) & M.used & ((M.V[:, 1] * c[1]) > -1e-9)); T = M.T[np.isin(M.T, o).all(1)]; o = np.unique(T); N = np.cross(M.V[T[:, 1]] - M.V[T[:, 0]], M.V[T[:, 2]] - M.V[T[:, 0]]) @ n; o = np.setdiff1d(o, T[N <= 0].ravel()); up = RBFInterpolator(plane(M.V[o]) * 100, (M.V[o] - c) @ n * 100, kernel="thin_plate_spline", smoothing=1e-9, neighbors=60)
        A = np.array([np.r_[v, xy] for v, xy in g.items()]); v0 = A[:, 0].astype(int); rho = np.abs(A[:, 1:]).max(1); edge = rho > 1 - 1e-6; Y = plane(M.V[v0]); mid = Y[edge].mean(0); way = np.arctan2(*(Y[edge] - mid).T[::-1]); order = np.argsort(way); E, way = v0[edge][order], way[order]; B = Y[edge][order] - mid; R = np.linalg.norm(B, axis=1); even_ = -np.pi + (np.arange(len(E)) + .5) * 2 * np.pi / len(E); even_ += np.angle(np.exp(1j * (way - even_)).mean()); R_ = R * .1 + R.mean() * .9
        rim = lambda i, f, s: mid + f * ((1 - s) * B[i] + s * R_[i] * np.array([np.cos(even_[i]), np.sin(even_[i])])); at = lambda y: c + y[0] * e1 + y[1] * e2 + n * float(up(y[None] * 100)[0]) / 100
        ring = [map_[int(v)] for v in E]; seen = set(ring); size = np.linspace(1, .42 if loops > 2 else .46, loops + 1)
        for i, v in enumerate(ring): put[v] = at(rim(i, 1., .7))
        for f in size[1:]:
            nxt = []
            for i, v in enumerate(ring):
                x = [y for y in near[v] if y in fresh and y not in seen]
                if len(x) != 1: raise ValueError("loops: 胸の輪の点をたどれませんでした")
                nxt.append(x[0]); put[x[0]] = at(rim(i, f, min(1., .7 + (1 - f) * .8)))
            seen |= set(nxt); ring = nxt
        inner = _inside(M.Q[F], dict(zip(E.tolist(), ring)), Q, seen - set(ring)); xy = np.array([g[int(v)] for v in E]); turn = np.arctan2(xy[:, 1], xy[:, 0]); j = np.argsort(turn); t_ = np.r_[turn[j] - 2 * np.pi, turn[j], turn[j] + 2 * np.pi]
        for v, xy_, h in zip(v0[~edge], A[~edge, 1:], rho[~edge]):      # 中のマス目は、囲みの形のまま縮める
            if h < 1e-9: put[inner[int(v)]] = at(mid); continue
            a = np.arctan2(xy_[1], xy_[0]); z = np.stack([np.interp(a, t_, np.tile(rim_, 3)) for rim_ in np.array([rim(i, 1., 1.) - mid for i in j]).T]); put[inner[int(v)]] = at(mid + z * h * size[-1])
    i = np.flatnonzero(np.isin(g_, list(put))); n_.V[i] = np.array([put[int(v)] for v in g_[i]]); carry_over(p, n_, i); b.parts[n_.name] = n_; b.rig.__dict__.pop("_single_pose", None); return b.face is n_


def _inside(old, know, Q, out):
    """囲むと、中のマス目は新しい点へ張り替わる。いちばん内の輪 know {元の点: 新しい点} から、面を1枚ずつ照らして、中の点の対応を返す。out 輪より外の点"""
    know = dict(know); own = {(f[j], f[(j + 1) % 4]): f[j:] + f[:j] for f in Q.tolist() if not out & set(f) for j in range(4)}; todo = old.tolist()      # 辺は向きつきで引く（隣の面と取り違えない）
    while todo:
        rest = []
        for f in todo:
            j = next((j for j in range(4) if f[j] in know and f[(j + 1) % 4] in know and (know[f[j]], know[f[(j + 1) % 4]]) in own), None)
            if j is None: rest.append(f)
            else: know.update(zip(f[j:] + f[:j], own[know[f[j]], know[f[(j + 1) % 4]]]))
        if len(rest) == len(todo): raise ValueError("loops: 胸の輪の中の点をたどれませんでした")
        todo = rest
    return know


def carry_over(old, p, i):
    """p の点 i が持つ値を、置いた場所の、元の面 old から読み直す：骨への付き方・補正・陰影の向きと、画像の座標・色。画像の境で分かれた点は、自分の側の画像の続きを読む"""
    from ..core.geom import Tree, components, unit
    V, X = np.asarray(old.V, float), np.asarray(p.V, float)[i]; T = np.asarray(old.T); lo, hi = X.min(0) - .06, X.max(0) + .06; T = T[((V[T] > lo) & (V[T] < hi)).all(2).any(1)]; n = len(p.V)
    def at(T): k = T[Tree(V, T).near(X)[1]]; return k, _bary(X, *(V[k[:, j]] for j in range(3)), clip=False)
    k, f = at(T); f = np.clip(f, 0, 1); f /= f.sum(1, keepdims=True); mix = lambda y, k, f: (np.asarray(y, float)[k] * f.reshape(len(k), 3, *[1] * (np.ndim(y) - 1))).sum(1)
    def put(y, z, now): o = np.zeros((n, *np.shape(y)[1:]), np.asarray(y).dtype) if now is None else np.array(now); o[i] = z; return o
    W = {m: mix(w, k, f) for m, w in old.W.items()}; s = np.maximum(sum(W.values()), 1e-9); p.W = {**p.W, **{m: put(old.W[m], w / s, p.W.get(m)) for m, w in W.items()}}
    have = p.keys; p.keys = dict(have)
    for m, y in old.keys.items():
        if np.abs(np.asarray(y)[k]).max() > 0 or m in have and np.abs(np.asarray(have[m])[i]).max() > 0: p.keys[m] = put(y, mix(y, k, f), have.get(m))
    if getattr(old, "nkeys", None):      # 曲げたときの向きの直し。{名前: (点の番号, 差)} で、0 の点は書かない
        have = getattr(p, "nkeys", None) or {}; p.nkeys = {}
        for m, (u, y) in old.nkeys.items():
            d = np.zeros((len(V), 3)); d[u] = y; e = np.zeros((n, 3)); u2, y2 = have.get(m, (u[u < n], y[u < n])); e[u2] = y2; e[i] = mix(d, k, f); u2 = np.flatnonzero(np.abs(e).max(1) > 1e-4); p.nkeys[m] = (u2.astype(np.asarray(u).dtype), e[u2].astype(np.asarray(y).dtype))
    if old.N is not None: p.N = put(old.N, unit(mix(old.N, k, f)), p.N)
    if getattr(old, "Nk", None) is not None: p.Nk = put(old.Nk, mix(old.Nk, k, f), p.Nk)
    a, c = components(len(V), np.asarray(old.T)), components(n, np.asarray(p.T)); m = min(len(V), n); live = np.zeros(m, bool); live[np.asarray(old.T)[np.asarray(old.T) < m]] = True; live &= np.isin(np.arange(m), p.T)
    for z in np.unique(c[i]):      # 画像の島ごと
        s = c[i] == z; o = a[:m][live & (c[:m] == z)]; U = T if not len(o) else T[a[T[:, 0]] == np.bincount(o).argmax()]
        if not len(U): continue
        k, f = at(U); f = np.clip(f, -3, 4); f /= f.sum(1, keepdims=True); g = np.clip(f, 0, 1); g /= g.sum(1, keepdims=True)
        for m_ in ("uv", "col", "ink", "ridge", "wind", "solid_xyz"):
            y = getattr(old, m_, None)
            if y is None: continue
            v = np.array(getattr(p, m_)) if getattr(p, m_, None) is not None else put(y, 0, None); v[i[s]] = mix(y, k, f if m_ in ("uv", "solid_xyz") else g)[s]; setattr(p, m_, v)


def circled(b, name):
    """もう輪で囲まれているか（閉じた輪が2本以上）"""
    M = Mesh(b); return len(circles(M, name)) >= 2


def apply(b, q):
    """服を着せる前の人物へ当てる → したこと {場所: 説明}"""
    q = validate(q); did = {}
    if getattr(b, "bare", None) is not None: b.loops_skip = "服を先に着せた体なので、網目の輪は当てていません"; return {}      # 組み込みの服は体と一緒に作られ、隠れた肌の面が外れている
    if (q.get("胸") or {}).get("valley"): did["谷"] = f"左右のつながりを下げた（最大 {mm}mm）" if (mm := open_valley(b)) else "つながっていない"
    want = [n for n in NAMES[:2] if (q.get(n) or {}).get("make")]; rough = bool(want) and coarse(b)      # 胸を囲むと辺が短くなるので、先に見ておく
    if "胸" in want: did["胸"] = "輪で囲んだ" if not circled(b, "胸") and chest(b) else "もう囲まれている" if circled(b, "胸") else FAIL
    if rough: from . import form; form.apply(b, [{"split": {"not": ["Head", "Hand"]}}]); did["細かくした"] = len(b.face.V)
    if "おへそ" in want:
        from . import navel
        if b.face.quads is None: from ..modeling import pair_triangles; b.face.quads = pair_triangles(b.face.T)[0]
        if circled(b, "おへそ"): did["おへそ"] = "もう囲まれている"
        else: v = q["おへそ"]["make"]; navel.apply(b, dict(at=round(navel_at(Mesh(b)) * 100, 1)) if v is True else v); did["おへそ"] = "輪で囲んで、切れ込みを作った"
    if u := (q.get("胸") or {}).get("under"):
        h = lift_under(b, u["height"]) if isinstance(u, dict) else None; n = smooth_under(b); did["胸の下"] = "・".join(([f"折れ目を {h[0]} → {h[1]}cm にした"] if h else []) + ([f"線の V 字を {n[0]} → {n[1]}か所にならした"] if n[0] else [])) or "ならす所はない"
    e = {n: float(q[n]["even"]) for n in NAMES if (q.get(n) or {}).get("even")}
    if e: did["並べ直した点"] = even(b, e)
    return did


def coarse(b):
    M = Mesh(b); k = region(M, "胸") > .5; return float(np.median(shape(M.V, M.Q[k[M.Q].all(1)])[1])) > COARSE * 1.35


def _bary(q, A, B, C, clip=True):
    u, v, x = B - A, C - A, q - A; a, b, c, d, e = (u * u).sum(1), (u * v).sum(1), (v * v).sum(1), (x * u).sum(1), (x * v).sum(1); m = np.maximum(a * c - b * b, 1e-18); s, r = (c * d - b * e) / m, (a * e - b * d) / m; f = np.stack([1 - s - r, s, r], 1); f = np.clip(f, 0, 1) if clip else f; return f / f.sum(1, keepdims=True)


def _lean(X, Q, slot, n, lim=.55):
    """つぶれた角の、動かす向き（姿 X の上）。角の余弦が lim を超えた分の2乗を減らす向きの逆"""
    o = np.zeros((n, 3))
    for i in range(4):
        a, b, c = Q[:, i], Q[:, (i + 1) % 4], Q[:, i - 1]; u, v = X[b] - X[a], X[c] - X[a]; lu, lv = (np.maximum(np.linalg.norm(z, axis=1), 1e-9)[:, None] for z in (u, v)); s = (u * v).sum(1, keepdims=True) / (lu * lv); e = np.maximum(np.abs(s) - lim, 0) * np.sign(s) * 2; gu, gv = e * (v / (lu * lv) - s * u / lu ** 2), e * (u / (lu * lv) - s * v / lv ** 2)
        for k, g in ((b, gu), (c, gv), (a, -gu - gv)): h = slot[k] >= 0; np.add.at(o, slot[k][h], g[h])
    return o


def _frames(R, X, turn=False):
    """三角ごとの、動かした姿 X の向きの量を、立ち姿 R の面の上の量へ戻す行列。turn は、転置して返す（傾きを戻すとき）"""
    E0, E1 = (np.stack([Y[:, 1] - Y[:, 0], Y[:, 2] - Y[:, 0]], 2) for Y in (R, X)); G = np.einsum("nki,nkj->nij", E1, E1); G += np.eye(2) * (np.trace(G, axis1=1, axis2=2)[:, None, None] * 1e-4 + 1e-14); F = np.einsum("nij,njk,nlk->nil", E0, np.linalg.inv(G), E1); return np.swapaxes(F, 1, 2) if turn else F


def _crease(V, T, m):
    """強く折れた線の点ほど 1 と、その線の向き（端と枝分かれは 0。そこの点は動かさない）"""
    n = np.cross(V[T[:, 1]] - V[T[:, 0]], V[T[:, 2]] - V[T[:, 0]]); n /= np.maximum(np.linalg.norm(n, axis=1), 1e-15)[:, None]; e = np.sort(np.concatenate([T[:, [0, 1]], T[:, [1, 2]], T[:, [2, 0]]]), 1); f = np.tile(np.arange(len(T)), 3); o = np.lexsort(e.T); e, f = e[o], f[o]; k = np.flatnonzero((e[1:] == e[:-1]).all(1)); a = np.degrees(np.arccos(np.clip((n[f[k]] * n[f[k + 1]]).sum(1), -1, 1))); w = np.clip((a - SHARP[0]) / (SHARP[1] - SHARP[0]), 0, 1); o = np.zeros(m); np.maximum.at(o, e[k, 0], w); np.maximum.at(o, e[k, 1], w)
    s = w > .3; E, u = e[k][s], w[s]; d = V[E[:, 1]] - V[E[:, 0]]; d /= np.maximum(np.linalg.norm(d, axis=1), 1e-12)[:, None]; C = np.zeros((m, 3, 3)); x = u[:, None, None] * d[:, :, None] * d[:, None]; np.add.at(C, E[:, 0], x); np.add.at(C, E[:, 1], x); c = np.bincount(E.ravel(), minlength=m); L, B = np.linalg.eigh(C); ok = (c == 2) & (L[:, 2] > .85 * L.sum(1)); return o, np.where(ok[:, None], B[:, :, 2], 0)


def _mirror(M):
    """左右で向かい合う点の番号。左右の網目がそろっていなければ None"""
    if not hasattr(M, "_flip"): from scipy.spatial import cKDTree; d, i = cKDTree(np.where(M.used[:, None], M.V, 9.)).query(M.V * [1, -1, 1]); M._flip = i if np.percentile(d[M.used], 99) < 5e-4 else None
    return M._flip
