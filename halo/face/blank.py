# Copyright (c) 2026 Lida
"""目も口もまだ無い頭（halo-body の頭など）から、顔のある頭を作る。
  h = blank.head(V, T, marks, density="mid")     marks: body の face_marks、または marks.json のパス
  h.V, h.F, h.patch, h.ring, h.keys              全面四角の頭。首の輪は渡された点と同じ並び・同じ位置
  blank.check(h)                                 表情ごとの裏返り・眼球の突き抜け・閉じ目のすき間
作る物：目と口の穴、鼻、まぶたの厚み、唇、口の袋、表情の動き（expr.py）。眼球・歯・舌などの部品は parts.py。"""
import json
from dataclasses import dataclass, field
from pathlib import Path
import numpy as np
from ..core.geom import Tree, ss, unit
from . import expr, quad as Q
NAMES = Q.NAMES + ["まぶたの裏", "口の中"]
MIX = {"そのまま": {}, "まばたき": {"eyeBlinkLeft": 1., "eyeBlinkRight": 1.}, "半目": {"eyeBlinkLeft": .5, "eyeBlinkRight": .5}, "あ": {"jawOpen": 1.}, "お": {"jawOpen": .55, "mouthPucker": .6}, "う": {"mouthPucker": 1., "jawOpen": .12}, "笑顔": {"mouthSmileLeft": 1., "mouthSmileRight": 1., "jawOpen": .2}}


@dataclass
class Head:
    V: np.ndarray
    F: np.ndarray        # (m,4) 外向き。口の中・まぶたの裏も含む
    patch: np.ndarray    # NAMES の番号
    ring: np.ndarray     # 首の輪（前の中央 → 本人の左 → 後ろ → 右）
    eye: dict            # {"L","R"} まぶたの縁
    mouth: np.ndarray    # 口の縁
    ball: dict           # {"L": (中心, 半径), "R": …}
    h: float             # 頭の高さ（頭頂〜あご先）
    keys: dict = field(default_factory=dict)
    def posed(s, mix): return s.V + sum((w * s.keys[k] for k, w in mix.items()), np.zeros_like(s.V))


def marks_from(d):
    """body の face_marks（辞書か marks.json）→ retopo の目印"""
    if isinstance(d, (str, Path)): d = json.loads(Path(d).read_text("utf8"))
    r = d.get("neck_ring"); r = r["points"] if isinstance(r, dict) else r; m = Q.marks(d["eye_rim_L"], d["mouth_rim"], d["nose"], d["chin"], d.get("neck_height") or float(np.mean(np.asarray(r)[:, 2]))); m["neck_ring"] = r; return d, m


def head(V, T, marks, density="mid", **counts):
    d, m = marks_from(marks); q = Q.retopo(V, T, m, density=density, **counts); g = lambda k: np.asarray(d[k], float); H = float(np.asarray(d["crown"])[2] - g("chin")[2]) if "crown" in d else float(np.asarray(V)[np.unique(T), 2].max() - g("chin")[2])
    ball = {"L": (g("eyeball_L"), float(d["eyeball_radius"]))}; ball["R"] = (ball["L"][0] * [1, -1, 1], ball["L"][1]); s = Head(q.V.copy(), q.F.copy(), q.patch.copy(), q.ring, q.eye, q.mouth, ball, H); s.profile = d.get("profile") or {}; _sculpt(s, g); _even(s, g); _convex(s); _inside(s); expr.build(s, g); return s


def _nb(F, n):
    from scipy.sparse import coo_matrix
    e = np.concatenate([F[:, [i, (i + 1) % 4]] for i in range(4)]); A = coo_matrix((np.ones(2 * len(e)), (np.r_[e[:, 0], e[:, 1]], np.r_[e[:, 1], e[:, 0]])), (n, n)).tocsr(); A.data[:] = 1; return A


def _layers(A, start, k):
    """縁から何段目か（k 段まで。その先は k+1）"""
    d = np.full(A.shape[0], k + 1); d[start] = 0; now = np.zeros(A.shape[0], bool); now[start] = True
    for i in range(1, k + 1): new = (A @ now > 0) & (d > i); d[new] = i; now = new
    return d


def _on(ball, y, z, t):
    """眼球から t だけ外の面の x。輪郭の外は、ふちの高さでなだらかに続ける"""
    c, R = ball; r2 = (y - c[1]) ** 2 + (z - c[2]) ** 2; return c[0] + np.sqrt(np.maximum((R + t) ** 2 - r2, (.35 * R) ** 2))


RIM_, EDGE, BACK = .0085, .0055, .003   # まぶたの縁・縁の奥・裏の、眼球からの浮き（頭の高さに対する比）
BEVEL, UNDER = .0045, .018               # 縁の奥・裏を、縁から外へ離す幅。縁を斜めにして、閉じたとき上下の厚みが当たらないようにする
DROP = (.3, .5)        # 閉じるとき、目頭・目尻を下まぶたの底へ下げる割合
CAP = 1.12   # 眼球は、目の開きをこの倍に広げた所までの前の面だけ作る


def _oval(s, sd, P):
    """目の開きを 1 とした楕円の中の位置（1 より外はまぶたの下）"""
    p = s.V[s.eye[sd]] if not hasattr(s, "rim0") else s.rim0[sd]; a, b = p.min(0), p.max(0); c = (a + b) / 2; return np.hypot((P[..., 1] - c[1]) / (b[1] - a[1]), (P[..., 2] - c[2]) / (b[2] - a[2])) * 2


def _room(s, A, rim, w, k):
    """縁のまわりの列を、縁から w ずつ離す（口角で列が混むと、大きい表情で面がつぶれる）。x は元の面の上に取り直す"""
    V = s.V; d = _layers(A, rim, k + 2); t = Tree(V.copy(), tri(s.F)); p = V[rim, 1:]; e = np.roll(p, -1, 0) - p
    for i in range(1, k + 1):
        j = np.flatnonzero(d == i); q = V[j, 1:]; u = np.clip(((q[:, None] - p) * e).sum(-1) / np.maximum((e * e).sum(-1), 1e-14), 0, 1); c = p + u[..., None] * e; v = q[:, None] - c; l = np.hypot(v[..., 0], v[..., 1]); b = l.argmin(1); a = np.arange(len(j)); l, v = l[a, b], v[a, b]; m = (l < w * i) & (l > 1e-9)
        y = q[m] + v[m] * (w * i / l[m] - 1)[:, None]; O = np.c_[np.full(len(y), V[:, 0].max() + .1), y]; x, f = t.ray(O, np.broadcast_to([-1., 0, 0], O.shape)); ok = np.isfinite(x); V[j[m][ok]] = np.c_[O[ok, 0] - x[ok], y[ok]]


def _profile(P, h, chin, no, nb, br, mo, dn, bridge=1., lips=1.):
    """横顔の形：鼻の付け根のくぼみ → 鼻筋 → 鼻先 → 鼻の下 → 口もとのふくらみ。面からの前への出を返す。
    どの絵柄でも、口もとは鼻の付け根より前に出る（docs/参考/参考モデルとの差_20261226.md）"""
    from scipy.interpolate import PchipInterpolator
    y, z = P[:, 1], P[:, 2]; at = lambda q, v: PchipInterpolator(q, v)(np.clip(z, q[0], q[-1])); g = lambda w: np.exp(-(y / w) ** 2); L = br - no
    nose = at([nb - .030 * h, nb, nb + .45 * (no - nb), no, no + .22 * L, no + .60 * L, br - .02 * h, br + .01 * h], [0, .16, .74, 1., .76, .28, .06, 0]) * dn * g(at([nb, no, no + .5 * L, br], [.036, .030, .024, .026]) * h)
    root = -.010 * bridge * h * at([no + .45 * L, br - .015 * h, br + .025 * h, br + .10 * h], [0, 1., .45, 0]) * g(at([br, br + .10 * h], [.045, .11]) * h)
    m = .020 * lips * h * at([chin + .035 * h, mo - .055 * h, mo - .012 * h, mo + .016 * h, nb - .015 * h, nb + .03 * h], [0, .30, .72, 1., .80, 0]) * g(.105 * h)
    return nose + root + m


def _sculpt(s, g):
    V, h = s.V, s.h; A = _nb(s.F, len(V)); _room(s, A, s.mouth, .0075 * h, 3); V0 = V.copy()
    no, nb, br = g("nose"), g("nose_base"), g("nose_bridge"); near = V0[np.argmin(np.abs(V0[:, 1]) * 4 + np.abs(V0[:, 2] - no[2]) - (V0[:, 0] > g("chin")[0] - .02) * 1.)]; dn = max(no[0] - near[0], .01 * h)
    f = V0[:, 0] > g("chin")[0] - .03 * h; V[:, 0] += f * _profile(V0, h, g("chin")[2], no[2], nb[2], br[2], float(np.mean(V0[s.mouth, 2])), dn, **s.profile)
    ringn = 4; s.rim0 = {k: V[i].copy() for k, i in s.eye.items()}
    for sd, g_ in (("L", 1), ("R", -1)):   # まぶた：縁を眼球の面へ寄せ、輪の外で元の面へ戻す
        d = _layers(A, s.eye[sd], ringn); on = d <= ringn; wt = (1 - d / ringn).clip(0) ** 1.4; x = _on(s.ball[sd], V[:, 1], V[:, 2], RIM_ * h); V[on, 0] += (wt * (x - V[:, 0]))[on]; k = on & (_oval(s, sd, V) < CAP + .3); V[k, 0] = np.maximum(V[k, 0], _on(s.ball[sd], V[k, 1], V[k, 2], RIM_ * h))
    from scipy.sparse import diags
    M = diags(1 / np.asarray(A.sum(1)).ravel()) @ A; k = np.zeros(len(V), bool)   # まぶたの輪と鼻筋・頬の境に折れ目が残らないよう、動かした量をならす
    for sd in "LR": d = _layers(A, s.eye[sd], 9); k |= (d >= 2) & (d <= 9)
    k &= np.abs(V0[:, 1]) > .018 * h; D = V[:, 0] - V0[:, 0]
    for _ in range(12): D[k] += .6 * ((M @ D) - D)[k]
    V[:, 0] = V0[:, 0] + D
    for sd in "LR": k = (_layers(A, s.eye[sd], ringn) <= ringn) & (_oval(s, sd, V) < CAP + .1); V[k, 0] = np.maximum(V[k, 0], _on(s.ball[sd], V[k, 1], V[k, 2], RIM_ * h))
    d = _layers(A, s.mouth, 3); V[:, 0] += np.array([-.003, .0055, .003, 0, 0])[np.minimum(d, 4)] * h * (1 - (np.abs(V0[:, 1]) / np.abs(V0[s.mouth, 1]).max()).clip(0, 1) ** 3)


def _even(s, g):
    """あごの角から耳の下・首にかけて、元の面の角ばりが線に見えないようにならす。首の輪・あご先・顔の正面は動かさない"""
    from scipy.sparse import diags
    V, h = s.V, s.h; A = _nb(s.F, len(V)); M = diags(1 / np.asarray(A.sum(1)).ravel()) @ A; e = g("ear_L"); d = _layers(A, s.ring, 9); w = ss(.10, .20, np.abs(V[:, 1]) / h) * (1 - ss(e[2] - .02 * h, e[2] + .06 * h, V[:, 2])) * ss(1, 6, d) * (1 - ss(e[0] + .16 * h, e[0] + .30 * h, V[:, 0]))
    for _ in range(14):
        for k in (.55, -.57): V += (w * k)[:, None] * (M @ V - V)
    s.V = V


def _convex(s, n=60):
    """へこんだ四角の点を、まわりの点の平均へ少しずつ寄せる。まぶた・唇の縁と首の輪は動かさない。左右は対称のまま"""
    from scipy.sparse import diags
    A = _nb(s.F, len(s.V)); M = diags(1 / np.asarray(A.sum(1)).ravel()) @ A; keep = np.zeros(len(s.V), bool); keep[np.r_[s.eye["L"], s.eye["R"], s.mouth, s.ring]] = True; r = s.mouth; p = s.V[r]
    for c in _ends(p):   # 口角の外の1点は、上下の唇をのばした先に置く（どちらかへ寄ると、口角の四角がへこむ）
        t = p[c] - (p[c - 1] + p[(c + 1) % len(r)]) / 2; t /= np.linalg.norm(t); j = [k for k in A[r[c]].indices if k not in r]; k = max(j, key=lambda k: unit(s.V[k] - p[c]) @ t); l = .0055 * s.h; s.V[k] = p[c] + t * l; keep[k] = True
    for _ in range(n):
        q = s.V[s.F]; N = unit(np.cross(q[:, 2] - q[:, 0], q[:, 3] - q[:, 1])); c = np.stack([(np.cross(q[:, k] - q[:, k - 1], q[:, (k + 1) % 4] - q[:, k]) * N).sum(1) / np.maximum(np.linalg.norm(q[:, k] - q[:, k - 1], axis=1) * np.linalg.norm(q[:, (k + 1) % 4] - q[:, k], axis=1), 1e-14) for k in range(4)], 1); bad = (c < .06).any(1)
        if not bad.any(): break
        m = np.zeros(len(s.V), bool); m[s.F[bad]] = True; m &= ~keep; s.V[m] += .25 * (M @ s.V - s.V)[m]


def _strip(s, a, b, patch, closed=True):
    """縁 a の内側へ、b の列を四角でつなぐ。向きは縁に接する面に合わせ、三角に割る線（0-2）は左右で鏡にする"""
    n = len(a); k = np.arange(n if closed else n - 1); l = (k + 1) % n; E = {(int(p), int(q)) for f in s.F for p, q in zip(f, np.roll(f, -1))}; fw = (int(a[0]), int(a[1])) in E; f = np.stack([a[l], a[k], b[k], b[l]] if fw else [a[k], a[l], b[l], b[k]], 1); m = s.V[a[k], 1] + s.V[a[l], 1] < -1e-9; f[m] = np.roll(f[m], 1, 1); s.F = np.vstack([s.F, f]); s.patch = np.r_[s.patch, np.full(len(f), patch)]


def _add(s, P): i = np.arange(len(s.V), len(s.V) + len(P)); s.V = np.vstack([s.V, P]); return i


def _split(V, F):
    """四角を 0-2 の線で割った2枚の、形の良さ（正三角形で 1）の小さい方"""
    o = []
    for t in (F[:, [0, 1, 2]], F[:, [0, 2, 3]]): P = V[t]; o.append(np.linalg.norm(np.cross(P[:, 1] - P[:, 0], P[:, 2] - P[:, 0]), axis=1) * 3.4641 / np.maximum(((P - np.roll(P, 1, 1)) ** 2).sum((1, 2)), 1e-14))
    return np.minimum(*o)


def _outward(p):
    """閉じた輪 p の外向き (y,z)。角ではなだらかに回す"""
    q = p[:, 1:]; t = np.roll(q, -1, 0) - np.roll(q, 1, 0); n = np.stack([t[:, 1], -t[:, 0]], 1); n /= np.linalg.norm(n, axis=1, keepdims=True); n *= np.sign(((q - q.mean(0)) * n).sum())
    for _ in range(2): n = np.roll(n, 1, 0) + 2 * n + np.roll(n, -1, 0); n /= np.linalg.norm(n, axis=1, keepdims=True)
    return n


def _ends(p):
    """縁の両端（y の小さい側、大きい側）。端がまるいときは、低い方の点を角とみなす"""
    v = p[:, 1] - p[:, 1].mean(); t = .12 * np.abs(p[:, 2] - p[:, 2].min() - .35 * np.ptp(p[:, 2])); return int((v + t).argmin()), int((v - t).argmax())


def _apart(y, k0, k1, w):
    """縁の y を、目頭 k0・目尻 k1 から順に w 以上離す（角がまるい目を閉じたとき、点が1か所に重ならないように）"""
    y = y.copy(); n = len(y)
    for d in (1, -1):
        for k, sg in ((k0, 1), (k1, -1)):
            for i in range(1, n // 4): a, b = (k + d * i) % n, (k + d * (i - 1)) % n; y[a] = sg * max(sg * y[a], sg * y[b] + w)
    return y


def _closed(s, sd, joy=False):
    """目を閉じたときの、縁・縁の奥・裏の位置。上の縁は下の縁の少し手前へ、ごくわずかにかぶさる。joy は笑って閉じた目：上へふくらむ弧"""
    h = s.h; r = s.eye[sd]; p = s.V[r]; B = s.ball[sd]; y0, y1 = p[:, 1].min(), p[:, 1].max(); ys = np.linspace(y0, y1, 41)[1:-1]; c = [_cut(p, y) for y in ys]; U, D = np.array([x.max() for x in c]), np.array([x.min() for x in c]); k0, k1 = _ends(p); y0, y1 = p[k0, 1], p[k1, 1]; low = D.min(); da, db = (DROP if sd == "L" else DROP[::-1]) if not joy else ((.50, .42) if sd == "L" else (.42, .50)); z0, z1 = p[k0, 2] - da * (p[k0, 2] - low), p[k1, 2] - db * (p[k1, 2] - low)   # 目頭・目尻も少し下げる（弧が急だと、目尻で上下の皮膚が重なる）
    m = np.abs(ys - (y0 + y1) / 2).argmin(); dep = max((z0 + z1) / 2 - (D[m] + .22 * (U[m] - D[m])), .008 * h) * 4 if not joy else -max(D[m] + .66 * (U[m] - D[m]) - (z0 + z1) / 2, .02 * h) * 4; Y = _apart(p[:, 1], k0, k1, .025 * (y1 - y0)); t = (Y - y0) / (y1 - y0); line = z0 + (z1 - z0) * t - dep * t * (1 - t)   # 閉じ線は目頭と目尻を結ぶ、下へ（笑った目は上へ）ふくらんだ1つの弧
    up = np.interp(p[:, 1], ys, (U + D) / 2) < p[:, 2]; up[[k0, k1]] = False; o = np.clip(np.interp(p[:, 1], ys, U - D) / (.03 * h), 1, 1); o[[k0, k1]] = 0; q = p.copy(); q[:, 1] = Y; q[:, 2] = line - np.where(up, 4.5e-4 * h * o, 0); q[:, 0] = _on(B, q[:, 1], q[:, 2], RIM_ * h) + np.where(up, 1.6e-3 * h * o, 0)
    dl = ((z1 - z0) - dep * (1 - 2 * t)) / (y1 - y0); sg = np.where(up, 1., -1.); n = np.stack([-dl, np.ones(len(p))], 1) * sg[:, None]; n[k0], n[k1] = (-1, -dl[k0]), (1, dl[k1]); n /= np.linalg.norm(n, axis=1, keepdims=True); R = [q]
    for w, t_ in ((BEVEL, EDGE), (UNDER, BACK)): v = q.copy(); v[:, 1:] += n * w * h; v[:, 0] = _on(B, v[:, 1], v[:, 2], t_ * h); R.append(v)
    return R


def _seam(V, r, b, h, gap=None):
    """閉じた唇の合わせ目を、すぐ裏でふさぐ：袋の1つ目の輪の上半分と下半分を、合わせ目のまん中の高さで出会わせる（口角は縁のまま）。唇の間がわずかに開いていても、奥の歯が見えない"""
    n = len(r); p = V[r]; u = np.arange(n); q = n // 4; gap = (.000004 if n <= 24 else .00008) if gap is None else gap      # 点の多い口は、笑顔で上下の唇がわずかにすれ違うので、その分だけ空ける（0.04mm）
    up = (u < q) | (u > n - q); lo = (u > q) & (u < n - q); m = np.abs(p[:, 1]).max(); L = [i[np.argsort(p[i, 1])] for i in (np.flatnonzero(up), np.flatnonzero(lo))]; mid = sum(np.interp(p[:, 1], p[i, 1], p[i, 2]) for i in L) / 2; w = np.clip((1 - np.abs(p[:, 1]) / m) / .25, 0, 1); k = up | lo; t = mid + np.where(up, 1, -1) * .0003 * h      # ぴったり重ねると、面積0の面と交差になる
    V[np.asarray(b)[k], 2] += (w * (t - V[b, 2]))[k]
    V[np.asarray(r)[k], 2] += (mid + np.where(up, 1, -1) * gap * h - p[:, 2])[k]      # 唇の縁も、上下のすき間を gap の2倍まで詰める


def unfold(h, reach=.62):
    """口角のまわりの肌が折れ重なっていたら、まわりの列を口角の側へ少しずらしてほどく（口角を上げた形では、列の中心が口角より下に残るため）。縁は動かさず、離れるほど動きを弱め、元の肌の面へ載せる。
    ずらす量は、折れが無くなって、列の間がつぶれない、いちばん小さい物を探す。折れていない頭は変えない。戻り値は、口角ごとのずらした量 (横, 上) m"""
    from ..core.geom import tris
    F = h.F[h.patch != 11]; ring = np.zeros(len(h.V), bool); ring[h.mouth] = True; p = h.V[h.mouth]; M = np.abs(p[:, 1]).max(); T = tris(F)[0]; T = T[np.linalg.norm(h.V[T].mean(1) - p.mean(0), axis=1) < 3 * M]; tree = Tree(h.V.copy(), T); out = []
    for sg in (1, -1):
        c = p[np.argmax(sg * p[:, 1])]; e = unit(np.array([.8, .6 * sg, 0.])); a = np.array([-e[1], e[0], 0.]) * sg; g = np.exp(-(np.linalg.norm(h.V - c, axis=1) / (reach * M)) ** 2) * ~ring; k = np.isin(np.arange(len(h.V)), T) & (g > .01); t = T[(np.linalg.norm(h.V[T].mean(1) - c, axis=1) < 1.2 * M)]

        def worst(V):
            """面の、正面から見た向きのそろい具合の最小（負は裏返り。小さい値はつぶれ）"""
            x, z = V[t] @ a, V[t][:, :, 2]; u, v = np.stack([x[:, 1] - x[:, 0], z[:, 1] - z[:, 0]], 1), np.stack([x[:, 2] - x[:, 0], z[:, 2] - z[:, 0]], 1); q = u[:, 0] * v[:, 1] - u[:, 1] * v[:, 0]; return float((q * np.sign(np.median(q)) / np.maximum(np.linalg.norm(u, axis=1) * np.linalg.norm(v, axis=1), 1e-12)).min())
        w0 = worst(h.V)
        if w0 > .08: out.append((0., 0.)); continue
        best = None
        for z in np.arange(0, .27, .03) * M:
            for y in np.arange(-.03, .19, .03) * M:
                V = h.V.copy(); V[k] += g[k, None] * (y * a + np.array([0, 0, z])); w = worst(V); m = np.hypot(y, z)
                if best is None or (min(w, .08), -m) > (min(best[0], .08), -best[1]): best = (w, m, V, (float(y), float(z)))
        V = best[2]; P = V[k]; d, _ = tree.ray(P + e * .06, np.broadcast_to(-e, P.shape)); ok = np.isfinite(d) & (np.abs(d - .06) < .3 * M); P[ok] += e * (.06 - d[ok])[:, None]; h.V[k] = P; out.append(best[3])
    return out


def _inside(s):
    h = s.h; s.back = {}; n0 = len(s.V)
    s.out = {}
    for sd in "LR":   # まぶたの厚みと裏
        r = s.eye[sd]; p = s.V[r]; n = s.out[sd] = _outward(p); E = []
        for w, t in ((BEVEL, EDGE), (UNDER, BACK)): q = p.copy(); q[:, 1:] += n * w * h; q[:, 0] = _on(s.ball[sd], q[:, 1], q[:, 2], t * h); E.append(_add(s, q))
        _strip(s, r, E[0], 10); _strip(s, E[0], E[1], 10); s.back[sd] = tuple(E)
    r = s.mouth; p = s.V[r]; m = p.mean(0); u = np.arange(len(r)); n = len(r); up = np.cos(2 * np.pi * u / n); rows = [r]   # 口の袋
    for dx, ky, dz, lift in ((.0045, 1., .003, 0.), (.0165, 1.20, .019, .015), (.075, 1.56, .036, .015), (.125, 1.24, .034, .004)):      # lift: 上の壁を余分に高くする量（上の歯の根元が壁を抜ける所を、見上げても見えない高さへ）
        q = np.stack([p[:, 0] - (dx + (.0040 * ss(.45, .95, np.abs(p[:, 1]) / np.abs(p[:, 1]).max()) if not rows[1:] else 0)) * h, p[:, 1] * (ky if ky != 1.20 else np.where(up < 0, 1.10, ky)), m[2] + (p[:, 2] - m[2]) + up * (dz + lift * (up > 0)) * h], 1); q[:, 1:] = q[:, 1:] if len(rows) > 1 else p[:, 1:] + _outward(p) * .005 * h; rows.append(_add(s, q)); _strip(s, rows[-2], rows[-1], 11)
    half = n // 2; sd = 2 if half % 2 == 0 else 3; k = (half - sd) // 2; L = rows[-1]; top = np.r_[L[-k:], L[:k + 1]]; bot = L[half + k - np.arange(2 * k + 1)]; P = [top]; lc, rc = [L[n - k - i] for i in range(sd + 1)], [L[k + i] for i in range(sd + 1)]   # 奥のふた：四角の格子
    for i in range(1, sd): t = i / sd; row = s.V[top] * (1 - t) + s.V[bot] * t; row[:, 0] -= .008 * h; e = _add(s, row[1:-1]); P.append(np.r_[lc[i], e, rc[i]])
    P.append(bot)
    for x, y in zip(P, P[1:]): _strip(s, x, y, 11, False)
    s.bag = rows; s.n0 = n0; _seam(s.V, r, rows[1], h)
    m = s.patch == 1; q = _split(s.V, s.F); m &= q < .7 * _split(s.V, np.roll(s.F, 1, 1)); s.F[m] = np.roll(s.F[m], 1, 1)   # 唇は、つぶれない方の対角で割る
    for c in [a[k] for a in (*s.eye.values(), s.mouth) for k in _ends(s.V[a])]:   # 目頭・目尻・口角の四角は、角の点から三角に割る（割る線が角をまたぐと、閉じたとき反対側の面へ出る）
        i, j = np.nonzero(s.F == c)
        for a, b in zip(i, j): s.F[a] = np.roll(s.F[a], -b)


def _solve(A, fixed, val):
    """つながりの上で、決めた点の値をなめらかに広げる"""
    from scipy.sparse import diags
    from scipy.sparse.linalg import splu
    K = (diags(np.asarray(A.sum(1)).ravel()) - A).tocsr(); fr = np.flatnonzero(~fixed); val = np.asarray(val, float); o = val.copy(); o[fr] = splu(K[fr][:, fr].tocsc()).solve(-(K[fr][:, fixed] @ val[fixed])); return o


def _cut(p, y):
    """閉じた輪 p を縦線 y で切った高さ（2つ以上）"""
    q = np.roll(p, -1, 0); a, b = p[:, 1] - y, q[:, 1] - y; m = (a * b <= 0) & (np.abs(a - b) > 1e-12); z = p[m, 2] + (q[m, 2] - p[m, 2]) * a[m] / (a[m] - b[m]); return z if len(z) else p[[np.argmin(np.abs(a))], 2]


def tri(F): return np.stack([F[:, [0, 1, 2]], F[:, [0, 2, 3]]], 1).reshape(-1, 3)


def sphere(s, sd, n=64, m=20):
    """目の奥に見える眼球の前の面（目の開きの CAP 倍の楕円まで）"""
    p = s.rim0[sd]; a, b = p.min(0), p.max(0); c, e = (a + b) / 2, (b - a) / 2 * CAP; t, r = np.meshgrid(np.linspace(0, 2 * np.pi, n + 1), np.linspace(0, 1, m + 1), indexing="ij"); y, z = c[1] + e[1] * r * np.cos(t), c[2] + e[2] * r * np.sin(t); P = np.stack([_on(s.ball[sd], y, z, 0.), y, z], -1).reshape(-1, 3); i = (np.arange(n)[:, None] * (m + 1) + np.arange(m)).ravel(); return P, tri(np.stack([i, i + 1, i + m + 2, i + m + 1], 1)[:, ::-1])


def check(s, mixes=None):
    """{表情: {裏返り, 眼球の突き抜け, 閉じ目のすき間}}。裏返りは四角の対角の向きが休止と逆（ねじれた小さい面 0.05mm² 未満は除く）"""
    nq = lambda V: np.cross(V[s.F[:, 2]] - V[s.F[:, 0]], V[s.F[:, 3]] - V[s.F[:, 1]]); a = nq(s.V); la = np.linalg.norm(a, axis=1); r = {}; lid = np.unique(s.F[np.isin(s.patch, (0, 2, 3))])
    for k, m in (mixes or MIX).items():
        V = s.posed(m); b = nq(V); bad = s.patch[((a * b).sum(1) < 0) & (la > 1e-7)]; o = dict(裏返り=int((bad < 10).sum()), 裏側の裏返り=int((bad >= 10).sum())); dp = 0.
        for sd, B in s.ball.items(): q = V[lid]; k_ = (_oval(s, sd, q) < CAP); q = q[k_]; dp = max(dp, float((_on(B, q[:, 1], q[:, 2], 0.) - q[:, 0]).max(initial=0)))
        o["眼球の突き抜けmm"] = round(dp * 1000, 2)
        if k == "まばたき":
            t = Tree(V, tri(s.F)); n = 0
            for sd, B in s.ball.items(): p = s.rim0[sd]; u, v = np.meshgrid(np.arange(p[:, 1].min() - .008, p[:, 1].max() + .008, .0004), np.arange(p[:, 2].min() - .008, p[:, 2].max() + .008, .0004)); O = np.stack([0 * u + .3, u, v], -1).reshape(-1, 3); O = O[_oval(s, sd, O) < CAP]; x, _ = t.ray(O, np.broadcast_to([-1., 0, 0], O.shape)); n += int((.3 - _on(B, O[:, 1], O[:, 2], 0.) < x - 1e-6).sum())
            o["閉じ目のすき間"] = n
        r[k] = o
    return r


def parts(s, mix=None):
    """描画用の部品（肌・口の中・眼球）"""
    from ..core.geom import Material, Part, lin
    V = s.posed(mix or {}); skin = Part("頭", V, tri(s.F), [Material("肌", tuple(lin("#fbe3d6")), "skin"), Material("口の中", tuple(lin("#8c3a42")), "flat", ink=0.)], np.repeat(s.patch == 11, 2).astype(int)); skin.mats[0].kind, skin.mats[1].kind = "skin", "oral"; o = [skin]
    for sd, B in s.ball.items(): P, t = sphere(s, sd); p = s.rim0[sd]; q = P[t].mean(1); e = np.ptp(p[:, 2]) / 2; c = p.min(0) / 2 + p.max(0) / 2; m = np.hypot(q[:, 1] - c[1], q[:, 2] - c[2]) < e * 1.02; o.append(Part(f"眼球.{sd}", P, t, [Material("白目", tuple(lin("#f6f2f6")), "flat", ink=0.), Material("瞳", tuple(lin("#4d78bd")), "flat", ink=0.)], m.astype(int)))
    return o
