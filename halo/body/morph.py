# Copyright (c) 2026 Lida
"""組み上がった人物の体型を、つまみで変える。設計は docs/体型モーフ設計.md

    from halo.body import morph
    morph.apply(b, {"腰幅": .5, "胸の大きさ": -.3})      # b は person.build の人物（服・髪・飾りつき）。その場で書き換える

値は −1〜1、0 が今の形。全部 0 なら何もしない。名前は日本語でも英語（weight・hips・bust …）でもよい。
点の行き先は、部品の名前でなく休止の位置だけで決める。同じ場所の肌・布・骨が同じだけ動くので、重なりの順が入れ替わらない。
式に使う高さ・太さは、毎回その人物の肌から測る。どのつまみも元の位置で測って足すので、順番で結果は変わらない。"""
from dataclasses import dataclass
import numpy as np


@dataclass(frozen=True)
class Slider:
    key: str
    name: str
    plus: str
    minus: str


SLIDERS = (Slider("weight", "全体の肉づき", "ふくよか", "細い"), Slider("muscle", "筋肉", "付く", "落ちる"), Slider("shoulders", "肩幅", "広い", "狭い"), Slider("torso", "胴の太さ", "太い", "細い"), Slider("waist", "くびれ", "深い", "浅い"),
           Slider("hips", "腰幅", "広い", "狭い"), Slider("seat", "お尻の丸み", "丸い", "平ら"), Slider("thighs", "ももの太さ", "太い", "細い"), Slider("calves", "すねの太さ", "太い", "細い"), Slider("arms", "腕の太さ", "太い", "細い"), Slider("leg_length", "脚の長さ", "長い", "短い"),
           Slider("bust", "胸の大きさ", "大きい", "小さい"), Slider("bust_height", "胸の高さ", "高い", "低い"), Slider("bust_gap", "胸の間隔", "離れる", "寄る"))
BY_NAME = {n: s for s in SLIDERS for n in (s.key, s.name)}; BY_NAME["お尻のふくらみ"] = BY_NAME["seat"]
MID = .015        # 体の中心線で、左右の丸みをつなぐ幅 m
HARD = .040       # これより小さい塊（石・金具・縫い目）は、形を変えずに運ぶ m
ARM = ("UpperArm", "ElbowBend", "Forearm", "Hand", "Thumb", "Index", "Middle", "Ring", "Little")


def ramp(x, a, b):
    t = np.clip((np.asarray(x, float) - a) / (b - a), 0, 1); return t * t * (3 - 2 * t)


def curve(x, y):
    """表（位置の小さい順）をなめらかにつなぐ。端の外は、端の値のまま"""
    from scipy.interpolate import PchipInterpolator
    o = np.argsort(x); x, y = np.asarray(x, float)[o], np.asarray(y, float)[o]; f = PchipInterpolator(x, y); return lambda v: f(np.clip(v, x[0], x[-1]))


def read(values):
    """{名前: 値} を調べて、英語の名前・0 を除いた形にする"""
    if not isinstance(values, dict): raise ValueError("体型のつまみは {名前: 値} で書いてください")
    out = {}
    for n, v in values.items():
        if n not in BY_NAME: raise ValueError(f"体型のつまみ「{n}」はありません。使えるのは {'・'.join(s.name for s in SLIDERS)}")
        if isinstance(v, bool) or not isinstance(v, (int, float, np.integer, np.floating)) or not -1 <= v <= 1:
            raise ValueError(f"体型のつまみ「{n}」は −1〜1 の数です（今は {v!r}）")
        k = BY_NAME[n].key
        if k in out: raise ValueError(f"体型のつまみ「{BY_NAME[n].name}」が2回書かれています")
        out[k] = float(v)
    return {s.key: out[s.key] for s in SLIDERS if out.get(s.key)}


class Body:
    """人物から測った、体の芯と太さ。長さは m、座標は骨格（前 +X・本人の左 +Y・上 +Z）"""

    def __init__(s, b):
        s.b, r = b, b.rig; s.r = r; s.at = lambda n: r.H[r.i[n]].astype(float); f = b.face; s.V = f.V.astype(float); s.sets = {f"arm{d}": s._under(f"UpperArm.{d}") for d in "LR"}; s.sets["wing"] = {n for n in r.names if n.startswith("Wing")}; s.sets["head"] = s._under("Head")
        s.skin = {k: s.share(f, k) for k in s.sets}; limb = np.maximum(s.skin["armL"], s.skin["armR"]); body = (limb < .35) & (s.skin["head"] < .5); V = s.V[body]; F = f.T[body[f.T].all(1)]; F = F[s.V[F][:, :, 2].max(1) < r.H[r.i["Neck"]][2]]; dense = np.concatenate([V, *(s.V[F].transpose(0, 2, 1) @ np.array(k) for k in ((.5, .5, 0), (0, .5, .5), (.5, 0, .5), (.6, .2, .2), (.2, .6, .2), (.2, .2, .6)))])      # 網目の粗い所でも外形が途切れないよう、面の上にも点を取る
        fill = s._fill(dense); V, dense = np.concatenate([V, fill]), np.concatenate([dense, fill])
        s.ankle, s.knee, s.hip, s.shoulder, s.neck = (float(s.at(n)[2]) for n in ("Foot.L", "LowerLeg.L", "UpperLeg.L", "UpperArm.L", "Neck"))
        s.size = (s.neck - s.ankle) / 1.242      # 体の大きさ（リダが 1）。m で書いた量に掛ける
        z = np.arange(s.ankle, s.neck, .005); q = np.full((len(z), 3), np.nan)
        by = dense[np.argsort(dense[:, 2])]; lo, hi = np.searchsorted(by[:, 2], z - .006), np.searchsorted(by[:, 2], z + .006)
        for i, h in enumerate(z):
            v = by[lo[i]:hi[i]]
            if len(v) > 12: q[i] = v[:, 0].max(), v[:, 0].min(), np.abs(v[:, 1]).max()
        from scipy.ndimage import gaussian_filter1d
        ok = np.isfinite(q[:, 0]); q = np.stack([gaussian_filter1d(np.interp(z, z[ok], q[ok, i]), 3) for i in range(3)], 1); s.z = z; s.cx = (q[:, 0] + q[:, 1]) / 2; s.rx = (q[:, 0] - q[:, 1]) / 2; s.ry = q[:, 2]
        low = (z > s.hip - .05) & (z < s.hip + .06); s.wide = float(z[low][q[low, 2].argmax()]); mid = (z > s.wide + .08) & (z < s.at("UpperChest")[2]); s.waist = float(z[mid][q[mid, 2].argmin()])
        s.foot = min((float(p.V[:, 2].min()) for n, p in b.parts.items() if any(k.startswith("Skirt") for k in p.W)), default=s.knee)      # 垂れた布の裾
        s.rim = s._rim(dense); s.axis, s.rad = {}, {}
        for d in "LR":
            for k, names, share in ((f"arm{d}", ("UpperArm", "Forearm", "Hand"), s.skin[f"arm{d}"] > .5), (f"leg{d}", ("UpperLeg", "LowerLeg", "Foot"), (limb < .35) & (s.V[:, 1] * (1 if d == "L" else -1) > 0) & (s.V[:, 2] < s.hip))):
                J = np.array([s.at(f"{n}.{d}") for n in names]); s.axis[k] = J; t, v = s.local(k, s.V[share]); R = np.linalg.norm(v, axis=1); c = np.linspace(-.1, 2, 43); y = np.array([np.median(R[m]) if (m := np.abs(t - x) < .04).sum() > 5 else np.nan for x in c]); g = np.isfinite(y); s.rad[k] = curve(c[g], gaussian_filter1d(y[g], 1.))
        a, c = s.waist, s.shoulder - .050; up = float(np.clip(s.at("UpperChest")[2], a + (c - a) * .55, c)); s.ribs = float(np.clip(s.at("Chest")[2], a + (up - a) * .2, a + (up - a) * .8)), up      # 肋骨の下と、胸の上の高さ。どの体型でも、腰＜肋骨＜胸の上＜肩の順になる
        s.bust, s.seat = s._ball(V), s._seat(V); lat = s.at("UpperArm.L")[1]; s.half = float(lat); up = V[np.abs(V[:, 2] - (s.shoulder - .04)) < .006]; s.back = float(up[:, 0].min())      # 肩の関節の横の位置、肩甲骨の高さの背中

    def _under(s, top):
        t = s.r.i[top]; out = set()
        for n in s.r.names:
            k = s.r.i[n]
            while k >= 0 and k != t: k = s.r.p[k]
            if k == t: out.add(n)
        return out

    def share(s, p, k): return np.clip(sum((np.asarray(w, float) for n, w in p.W.items() if n in s.sets[k]), np.zeros(len(p.V))), 0, 1)

    def shares(s, p):
        """点ごとの、腕・翼・頭に付く割合。肌のすぐ上の布は、下の肌と同じ割合にする（重みの付け方が違うと、肌だけ先に動いて布が沈む）"""
        if p is s.b.face: return s.skin
        o = {k: s.share(p, k) for k in s.sets}; near = np.flatnonzero((o["head"] < .5) & (o["wing"] < .01) & (p.V[:, 2] > s.hip))
        if len(near):
            from scipy.spatial import cKDTree
            s._tree = getattr(s, "_tree", None) or cKDTree(s.V); d, i = s._tree.query(p.V[near].astype(float), distance_upper_bound=.045); w = np.where(np.isfinite(d), 1 - ramp(d, .015, .045), 0.); i = np.where(np.isfinite(d), i, 0)
            for k in s.sets: o[k][near] = o[k][near] * (1 - w) + s.skin[k][i] * w
        return o

    def probes(s):
        """足し合わせの上限を見る点（MOST の並び）→ (点, 割合, 外向き, 芯から面までの長さ m)"""
        X = lambda z, a: np.array([np.interp(z, s.z, s.cx) + a[0] * np.interp(z, s.z, s.rx), a[1] * np.interp(z, s.z, s.ry), z]); belly = (s.wide + s.waist) / 2 + .01; col = lambda a, z: float(np.interp(z, s.z, a)); r = s.rad["legL"]; J, A = s.axis["legL"], s.axis["armL"]; on = lambda J, t: J[int(t)] + (J[int(t) + 1] - J[int(t)]) * (t % 1)
        P = [X(s.wide, (0, 1)), X(belly, (1, 0)), X(s.waist, (0, 1)), s.seat["top"], on(J, .35) + [0, r(.35), 0], on(J, 1.3) + [0, r(1.3), 0], on(A, .35) + [0, 0, s.rad["armL"](.35)], s.bust["top"]]; N = np.array([[0, 1, 0], [1, 0, 0], [0, 1, 0], [-1, 0, 0], [0, 1, 0], [0, 1, 0], [0, 0, 1], [1, 0, 0]], float); size = [col(s.ry, s.wide), col(s.rx, belly), col(s.ry, s.waist), col(s.rx, s.wide), r(.35), r(1.3), s.rad["armL"](.35), 1.]
        w = {k: np.zeros(8) for k in s.sets}; w["armL"][6] = 1.; return np.array(P, float), w, N, np.array(size, float)

    def local(s, k, X):
        """芯に沿った位置（関節ごとに 0・1・2）と、芯から点への向き。脚は高さ、腕は横の位置で測る"""
        J = s.axis[k]; i = 1 if k.startswith("arm") else 2; g = np.sign(J[2, i] - J[0, i]); u, c = g * X[:, i], g * J[:, i]; t = np.interp(u, c, [0., 1., 2.]); t = np.where(u < c[0], (u - c[0]) / (c[1] - c[0]), t); C = np.stack([np.interp(u, c, J[:, m]) for m in range(3)], 1); C[:, i] = X[:, i]; return t, X - C

    def _fill(s, V):
        """腰から肩までで肌の無い向き（腰の肌が別の部品・服の下の肌が無い人物）を、いちばん内側の部品の点で補う。肌がそろっている人物では空"""
        r = s.r; lo, hi = s.at("UpperLeg.L")[2] - .02, s.at("UpperArm.L")[2] - .10; zs = [lo, s.at("Chest")[2], hi]; xs = [s.at("UpperLeg.L")[0], s.at("Chest")[0], s.at("UpperChest")[0]]; n = int((hi - lo) / .02) + 1
        def bins(P): d = P[:, 0] - np.interp(P[:, 2], zs, xs); return np.clip(((P[:, 2] - lo) / .02).astype(int), 0, n - 1) * 16 + (np.degrees(np.arctan2(P[:, 1], d)) % 360 / 22.5).astype(int) % 16, np.hypot(d, P[:, 1])
        in_ = lambda P: (P[:, 2] > lo) & (P[:, 2] < hi); have = np.zeros(n * 16, bool); have[bins(V[in_(V)])[0]] = True
        if have.all(): return np.zeros((0, 3))
        P = [q for p in {id(p): p for p in s.b.parts.values()}.values() if p is not s.b.face and p.W for q in [p.V[(s.share(p, "armL") + s.share(p, "armR") < .35) & (s.share(p, "head") < .5) & (s.share(p, "wing") < .01)]] if len(q)]
        if not P: return np.zeros((0, 3))
        P = np.concatenate(P).astype(float); P = P[in_(P)]; i, R = bins(P); near = np.full(n * 16, np.inf); ok = R > .04; np.minimum.at(near, i[ok], R[ok]); return P[ok & ~have[i] & (R < near[i] + .003)]

    def _rim(s, V):
        """腰から下の、肌の外形。体の真ん中から見た向きごとの、いちばん外の半径（高さ 1cm・向き 7.5 度の表。隣の最大を取り、肌を必ず中に含める）。だ円で代えると、ももの斜めの角が「体の外」に数えられる"""
        from scipy.ndimage import gaussian_filter, maximum_filter
        z0, n = s.ankle, int((s.wide + .03 - s.ankle) / .01) + 1; m = V[:, 2] < s.wide + .03; dx = V[m, 0] - np.interp(V[m, 2], s.z, s.cx); a = np.degrees(np.arctan2(V[m, 1], dx)) % 360; r = np.hypot(dx, V[m, 1]); i = np.clip(((V[m, 2] - z0) / .01).round().astype(int), 0, n - 1); R = np.zeros((n, 48)); np.maximum.at(R, (i, (a / 7.5).round().astype(int) % 48), r)
        for row in R:
            g = np.flatnonzero(row)
            if len(g): row[:] = np.interp(np.arange(48), np.r_[g - 48, g, g + 48], np.tile(row[g], 3))
        return z0, gaussian_filter(maximum_filter(R, 3, mode=("nearest", "wrap")), (1., .6), mode=("nearest", "wrap"))

    def outside(s, X):
        """腰から下で、肌の外形からどれだけ外にあるか m（中は負）"""
        from scipy.ndimage import map_coordinates
        z0, R = s.rim; dx = X[:, 0] - np.interp(X[:, 2], s.z, s.cx); a = np.degrees(np.arctan2(X[:, 1], dx)) % 360; return np.hypot(dx, X[:, 1]) - map_coordinates(np.pad(R, ((0, 0), (1, 2)), mode="wrap"), [np.clip((X[:, 2] - z0) / .01, 0, len(R) - 1), a / 7.5 + 1], order=1, mode="nearest")

    def _ball(s, V):
        """胸の丸みの中心と半径。頂は肌のいちばん前の点、下の縁は、頂の下でいちばん深く折れる高さ"""
        lo, hi = s.at("Chest")[2] - .02, s.shoulder - .04; m = (V[:, 2] > lo) & (V[:, 2] < hi) & (V[:, 1] > .025) & (V[:, 1] < s.at("UpperArm.L")[1]); v = V[m]; top = v[v[:, 0] > v[:, 0].max() - .004].mean(0)
        z = np.arange(top[2] - .11, top[2], .004); x = np.array([v[(np.abs(v[:, 2] - h) < .005) & (np.abs(v[:, 1] - top[1]) < .02), 0].max(initial=-9) for h in z]); ok = x > -1; z, x = z[ok], np.convolve(np.pad(x[ok], 1, "edge"), [.25, .5, .25], "valid")
        under = float(z[1 + np.argmax(x[:-2] - 2 * x[1:-1] + x[2:])]) if len(z) > 5 else top[2] - .06; R = float(np.clip(top[2] - under, .045, .085)); return dict(top=top, c=top - [R * .95, 0, 0], r=R, under=under)

    def _seat(s, V):
        """お尻の丸みの中心と半径。頂は、腰の後ろのいちばん出た点"""
        m = (V[:, 2] > s.hip - .10) & (V[:, 2] < s.hip + .07) & (V[:, 1] > .03) & (V[:, 1] < s.ry.max()); v = V[m]; top = v[v[:, 0] < v[:, 0].min() + .003].mean(0); R = float(np.interp(s.wide, s.z, s.rx)) * .75
        leg = V[(np.abs(V[:, 1] - top[1]) < .02 * s.size) & (V[:, 2] > s.hip - .15 * s.size) & (V[:, 2] < s.hip - .10 * s.size), 0]; return dict(top=top, c=top + [R * .95, 0, 0], r=R, out=float(leg.min() - top[0]) / s.size if len(leg) else .03)      # out は、ももの後ろからの出っ張り

    # ── 場。どれも「休止の位置 → ずれ m」

    def trunk(s, X, side, front, back, lift=0.):
        """胴を、高さごとに前・後ろ・左右の割合で広げる。side・front・back は高さ m → 割合。体の面より外では量を一定にし、腰より下の外側（垂れた布）は、いちばん広い所の量を引き継ぐ"""
        z = X[:, 2]; col = lambda a, h: np.interp(h, s.z, a); amount = lambda dx, y, rx, ry, h: (lambda q: np.stack([dx * (back(h) + (front(h) - back(h)) * ramp(dx / rx, -.7, .7)) * q, y * side(h) * q], 1))(1 / np.maximum(1, np.hypot(dx / rx, y / ry)))
        cx, rx, ry = col(s.cx, z), col(s.rx, z), col(s.ry, z); dx = X[:, 0] - cx; rho = np.hypot(dx / rx, X[:, 1] / ry); inner = amount(dx, X[:, 1], rx, ry, z); gap = (rho - 1) * (rx + ry) / 2
        top = np.maximum(z, s.wide); wx, wr, wy = col(s.cx, top), col(s.rx, top), col(s.ry, top); hang = amount(X[:, 0] - wx, X[:, 1], wr, wy, top) * (1 - .5 * np.clip((s.wide - z) / max(s.wide - s.foot, .1), 0, 1))[:, None]
        far = 1 - ramp(gap, .05, .15) * ramp(z, s.waist - .06, s.waist + .02); out = inner * far[:, None]; low = (z < s.wide)[:, None]; leg = np.min([np.linalg.norm(v, axis=1) - s.rad[k](t) for k in ("legL", "legR") for t, v in [s.local(k, X)]], axis=0); near = ramp(z, s.knee, s.hip); w = (ramp(np.minimum(s.outside(X), leg + near), .004, .055) * ramp(z, s.ankle + .02, s.ankle + .12))[:, None];      # ひざより下では、脚のすぐそば（靴・足首の飾り）を動かさない
        out = np.where(low, inner * (1 - w) + hang * w, out); return np.c_[out, np.zeros(len(X))]

    def limb(s, k, X, frac, reach=(.010, .090)):
        """脚・腕を、芯から外へ割合で太くする。frac は芯に沿った位置（0・1・2）→ 割合。面より外は同じ量で、reach の間で 0 へ"""
        t, v = s.local(k, X); R = np.linalg.norm(v, axis=1); R0 = s.rad[k](t); d = v * (frac(t) * np.minimum(1, R0 / np.maximum(R, 1e-6)) * (1 - ramp(R - R0, *reach)))[:, None]
        if k.startswith("leg"): g = 1 if k.endswith("L") else -1; y = g * X[:, 1]; d[:, 1] *= np.where(g * d[:, 1] < 0, ramp(y, 0, .035), 1); d *= ramp(y, -.010, .010)[:, None]      # 体の中心線を越えない
        return d

    def shift(s, X, ball, by, wide=(40., 105.), aim=(1., .10, 0.)):
        """丸みを、形を変えずに by [外へ, 上へ] m ずらす"""
        f = np.array(aim) / np.linalg.norm(aim); y = np.sqrt(X[:, 1] ** 2 + MID ** 2); v = np.stack([X[:, 0], y, X[:, 2]], 1) - ball["c"]; L = np.maximum(np.linalg.norm(v, axis=1), 1e-9); w = (1 - ramp(np.degrees(np.arccos(np.clip(v @ f / L, -1, 1))), *wide)) * ramp(L, 0, ball["r"]) * (1 - ramp(L - ball["r"], .030, .110)); w = w * s.size; return np.stack([0 * w, by[0] * w * X[:, 1] / y, by[1] * w], 1)

    def lift(s, X, by):
        """脚の長さ。足首の上から腰の下までを均等に伸ばし、腰から上は by m そのまま上げる。足首より下は動かない"""
        if not hasattr(s, "_lift"):
            a, b = (s.ankle + .02, s.ankle + .10), (s.wide - .06, s.wide + .03); z = np.arange(0, s.neck, .002); g = ramp(z, *a) * (1 - ramp(z, *b)); c = np.cumsum(g); s._lift = curve(z, c / c[-1])      # 両端で伸び方をなめらかに 0 へ
        return np.c_[np.zeros((len(X), 2)), by * s.size * s._lift(X[:, 2])]

    def spread(s, X, by):
        """肩幅。首の横から肩の関節へ向けて、横へ by m ずらす。背中の髪は動かさない"""
        y, z = np.abs(X[:, 1]), X[:, 2]; w = ramp(y, .055, s.half + .01) * ramp(z, s.shoulder - .130, s.shoulder - .035) * (1 - ramp(z, s.neck + .02, s.neck + .07)) * ramp(X[:, 0], s.back - .07, s.back - .01); return np.stack([0 * w, np.sign(X[:, 1]) * by * s.size * w, 0 * w], 1)

    def swell(s, X, ball, grow, sag=0., wide=(35., 100.), aim=(1., .10, -.05)):
        """丸みを、中心から放射状に grow m ふくらませる（負で小さく）。wide 度の間で壁へ消す。sag は一緒に下げる m"""
        f = np.array(aim) / np.linalg.norm(aim); y = np.sqrt(X[:, 1] ** 2 + MID ** 2); v = np.stack([X[:, 0], y, X[:, 2]], 1) - ball["c"]      # 左右を同じ式で測り、中心線では丸くつなぐ（左右別々に足すと、真ん中に縦の溝が出る）
        L = np.maximum(np.linalg.norm(v, axis=1), 1e-9); a = np.degrees(np.arccos(np.clip(v @ f / L, -1, 1))); w = (1 - ramp(a, *wide)) * (1 - np.maximum(0, 1 - L / ball["r"]) ** 2) * (1 - ramp(L - ball["r"], .030, .110)); d = v / L[:, None] * (grow * s.size * w)[:, None]; d[:, 2] -= sag * s.size * w; d[:, 1] *= np.where(v[:, 1] < 0, .4, 1) * X[:, 1] / y; return d


# ── つまみごとの形。sign は +1 か −1 で、「その向きへいっぱいに動かしたずれ」を返す関数を作る

def _weight(s, sign):
    """肉づき。腹・腰・もも・二の腕に多く、肩先・手首・足首・首には付けない"""
    k = 1.35 if sign > 0 else -.5; W, U = s.wide, s.waist; ch, up = s.ribs; h = W - s.knee; Z = [W - .50 * h, W - .21 * h, W, (W + U) / 2, U, ch, up, s.shoulder - .035, s.shoulder]; T = lambda *v: curve(Z, np.array(v) * k)
    side, front, back = T(0, .03, .07, .11, .15, .11, .06, .015, 0), T(0, .02, .09, .17, .15, .10, .03, .01, 0), T(0, .06, .09, .09, .10, .08, .06, .02, 0); leg = curve([-.12, .05, .22, .55, .85, 1., 1.3, 1.6, 1.85, 2.], np.array([0, .05, .115, .11, .06, .045, .085, .06, .02, 0]) * k)
    return lambda X: s.trunk(X, side, front, back) + s.limb("legL", X, leg) + s.limb("legR", X, leg) + s.swell(X, s.bust, .005 * k, sag=.001 * k)


def _hips(s, sign):
    """腰幅。股関節も同じ場で外へ動く。ひざより下はそのまま。高さの点は、ひざ〜腰の長さ h に対する割合（m で書くと、小柄の体で点が詰まって折れる）"""
    k = 1. if sign > 0 else -.65; W, U = s.wide, s.waist; h = W - s.knee; Z = [W - .76 * h, W - .35 * h, W - .06 * h, W + .24 * h, W + .40 * h, U]; T = lambda *v: curve(Z, np.array(v) * k); side, deep = T(0, .045, .100, .100, .045, 0), T(0, .01, .024, .025, .01, 0); return lambda X: s.trunk(X, side, deep, deep)


def _bust(s, sign):
    grow, sag = (.016, .003) if sign > 0 else (-.014, -.001); return lambda X: s.swell(X, s.bust, grow, sag=sag)


def _bust_height(s, sign): return lambda X: s.shift(X, s.bust, (0., .012 * sign))
def _bust_gap(s, sign): return lambda X: s.shift(X, s.bust, (.008 if sign > 0 else -.006, 0.))
def _leg_length(s, sign): return lambda X: s.lift(X, .100 if sign > 0 else -.080)
def _shoulders(s, sign): return lambda X: s.spread(X, .014 if sign > 0 else -.012)
def _seat(s, sign):
    """お尻のふくらみ。後ろへの丸み（_round）と、腰の横から後ろへ続く張り。横だけが動かないと、丸くするほど幅が狭く見える。前は動かさない"""
    k = 1. if sign > 0 else -.6; W, h = s.wide, s.wide - s.knee; side = curve([W - .30 * h, W - .08 * h, W + .06 * h, W + .20 * h, W + .36 * h, s.waist], np.array([0, .032, .048, .044, .018, 0]) * k); still = lambda z: np.zeros(len(z)); back = _round(s, sign)
    return lambda X: back(X) + s.trunk(X, side, still, still) * (1 - .8 * ramp(X[:, 0] - np.interp(X[:, 2], s.z, s.cx), 0., .5 * float(np.interp(W, s.z, s.rx))))[:, None]


def _round(s, sign): return lambda X: s.swell(X, s.seat, .016 if sign > 0 else -float(np.clip(.0065 + .4 * (s.seat["out"] - .030), .0065, .0125)), sag=-.002 * sign, wide=(30., 95.), aim=(-1., .12, .02))
def _legs(s, k, x, y): f = curve(x, np.array(y) * k); return lambda X: s.limb("legL", X, f) + s.limb("legR", X, f)
def _thighs(s, sign): return _legs(s, 1. if sign > 0 else -.6, [-.12, .02, .15, .40, .70, .95, 1.], [0, .05, .125, .145, .085, .015, 0])
def _calves(s, sign): return _legs(s, 1. if sign > 0 else -.7, [.95, 1.08, 1.22, 1.38, 1.60, 1.85, 2.], [0, .04, .11, .14, .08, .02, 0])
def _none(s, sign): return lambda X: np.zeros((len(X), 3))


def _torso(s, sign):
    """胴の太さ。肋骨から腰の上まで。腰の骨と肩先は変えない"""
    k = 1. if sign > 0 else -.6; W, U = s.wide, s.waist; ch, up = s.ribs; Z = [W - .025, W + .01, (W + U) / 2 + .01, U, ch, up, s.shoulder - .035, s.shoulder]; T = lambda *v: curve(Z, np.array(v) * k); side, deep = T(0, .015, .070, .110, .110, .080, .02, 0), T(0, .015, .070, .105, .095, .055, .01, 0); return lambda X: s.trunk(X, side, deep, deep)


def _waist(s, sign):
    """くびれ。いちばん細い高さだけを、横に強く、前後に弱く絞る"""
    k = -1. if sign > 0 else .85; W, U = s.wide, s.waist; Z = [W, (W + U) / 2, U - .02, U + .02, U + .07, U + .13]; T = lambda *v: curve(Z, np.array(v) * k); side, deep = T(0, .045, .110, .110, .045, 0), T(0, .015, .045, .045, .015, 0); return lambda X: s.trunk(X, side, deep, deep)


def _muscle(s, sign):
    """筋肉。肩・二の腕・背中の上・ももの前・ふくらはぎ。腹は太らせない"""
    k = 1. if sign > 0 else -.5; U = s.waist; ch, up = s.ribs; Z = [U - .02, ch, up, s.shoulder - .05, s.shoulder]; T = lambda *v: curve(Z, np.array(v) * k); side, front, back = T(0, .045, .100, .055, 0), T(0, .015, .025, .020, 0), T(0, .055, .110, .060, 0); legs = _legs(s, k, [-.12, .05, .25, .48, .80, .97, 1.08, 1.25, 1.50, 1.80, 2.], [0, .04, .110, .145, .070, .0, .04, .175, .070, 0, 0]); return lambda X: s.trunk(X, side, front, back) + legs(X)


def _arm(k, x, y): return lambda s, sign: curve(x, np.array(y) * (1. if sign > 0 else k))
ARMS = {"weight": _arm(-.37, [-.1, .1, .3, .6, 1., 1.3, 1.65, 1.88, 2.], [.027, .095, .175, .175, .108, .122, .068, 0, 0]), "arms": _arm(-.6, [-.1, .1, .3, .7, 1., 1.3, 1.65, 1.88, 2.], [.02, .09, .150, .140, .100, .120, .060, 0, 0]), "muscle": _arm(-.5, [-.15, 0., .16, .32, .52, .85, 1., 1.22, 1.55, 1.85, 2.], [.04, .150, .250, .170, .250, .060, .035, .210, .070, 0, 0])}
SHAPES = {"weight": _weight, "muscle": _muscle, "shoulders": _shoulders, "torso": _torso, "waist": _waist, "hips": _hips, "seat": _seat, "thighs": _thighs, "calves": _calves, "leg_length": _leg_length, "arms": _none, "bust": _bust, "bust_height": _bust_height, "bust_gap": _bust_gap}


class Field:
    """1つのつまみを片側いっぱいに動かしたときの、点のずれ"""

    def __init__(s, body, key, sign):
        s.m, s.key = body, key; s.shape = SHAPES[key](body, sign); s.thick = ARMS[key](body, sign) if key in ARMS else None; one = lambda n: s.shape(body.at(n)[None])[0]; s.arm = {d: one(f"UpperArm.{d}") for d in "LR"}; roots = [n for n in body.r.names if n.startswith("Wing1.")]; s.wing = {n[-1]: one(n) for n in roots}

    def __call__(s, X, w):
        """X は休止の点 (n,3)、w は shares の値"""
        X = np.asarray(X, float); m = s.m
        if s.key == "leg_length":      # 腕と翼に付く物（長い袖・羽先）は、腰より下へ垂れていても、丸ごと上がる。長い髪はスカートと同じ割合で動かし、重なりを保つ
            d, up = s.shape(X), np.clip(w["armL"] + w["armR"] + w["wing"], 0, 1); d[:, 2] = d[:, 2] * (1 - up) + s.arm["L"][2] * up; return d
        free = np.clip(1 - w["armL"] - w["armR"], 0, 1) * (1 - w["wing"]) * (1 - w["head"]); out = np.zeros_like(X); wide = s.key == "shoulders"; i = np.flatnonzero((free > 1e-4) & (X[:, 2] < m.neck + (.07 if wide else .01)))
        if len(i): out[i] = s.shape(X[i]) * (free[i] * (1 if wide else 1 - ramp(X[i, 2], m.shoulder - .01, m.neck)))[:, None]      # 首と肩先には掛けない（肩幅だけは、横の位置で首を外す）
        for d in "LR":
            k = f"arm{d}"; i = np.flatnonzero(w[k] > 1e-4)
            if not len(i): continue
            v = np.tile(s.arm[d], (len(i), 1))      # 腕は、肩の関節のずれだけ平行に動く
            if s.thick: v = v + m.limb(k, X[i], s.thick, (.080, .180))
            out[i] += v * (w[k][i] * (1 - w["wing"][i]))[:, None]
        for d, v in s.wing.items():
            i = np.flatnonzero((w["wing"] > 1e-4) & (X[:, 1] * (1 if d == "L" else -1) > 0))
            if len(i): out[i] += v * w["wing"][i, None]
        return out


MOST = {"腰の横": (.26, .13), "腹": (.36, .15), "くびれ": (.28, .17), "お尻": (.28, .13), "もも": (.30, .16), "すね": (.30, .14), "二の腕": (.40, .20), "胸": (.026, .018)}      # 部位ごとの、足し合わせた合計の上限（太る側・細る側）。胸は m、ほかは芯から面までの割合
ONLY = {"hips": ("腰の横",), "bust_height": (), "bust_gap": (), "shoulders": (), "leg_length": ()}      # 太さではなく場所を動かすつまみ。合計に数える部位
WHOLE = ("weight", "muscle", "torso")      # 何か所にも効くつまみ。重なったときは、部位のつまみを先に弱めて、こちらを残す


class Mix:
    """つまみの組。ずれを足し合わせる。同じ部位に重なって上限を超えた分は弱める。weak に {部位: [弱めたつまみ]}、used に実際に掛けた値"""
    def __init__(s, body, values, limit=True):
        F = [(k, v, Field(body, k, np.sign(v))) for k, v in values.items()]; keep, s.weak = {k: 1. for k in values}, {}
        if limit and len(F) > 1:
            P, w, axis, size = body.probes(); D = np.array([np.einsum("ni,ni->n", f(P, w), axis) * abs(v) / size for k, v, f in F]); D *= [[n in ONLY.get(k, MOST) for n in MOST] for k, _, _ in F]; whole = np.array([k in WHOLE for k, _, _ in F])      # [つまみ, 部位]。外向きが正
            for j, (name, (up, down)) in enumerate(MOST.items()):
                for sign, top in ((1, up), (-1, down)):
                    d = np.maximum(D[:, j] * sign, 0); room = top + np.maximum(-D[:, j] * sign, 0).sum(); a, b = d[whole].sum(), d[~whole].sum()
                    if a + b <= room + 1e-9: continue
                    g = np.where(whole, min(room / max(a, 1e-12), 1.), max(room - a, 0.) / max(b, 1e-12)); g = np.where(d > .05 * (a + b), g, 1.); s.weak[name] = [BY_NAME[k].name for (k, _, _), x in zip(F, g) if x < .999]
                    for (k, _, _), x in zip(F, g): keep[k] = min(keep[k], float(x))
        s.used = {k: float(v * keep[k]) for k, v in values.items()}; s.F = [(f, abs(s.used[k])) for k, _, f in F]
    def __call__(s, X, w): return sum((f(X, w) * a for f, a in s.F), np.zeros((len(X), 3)))


def pieces(p):
    """部品の中の、小さい塊 [(点の番号の列, 塊の番号)]。重なり合う塊（石と枠）は1つにまとめる"""
    from ..core.geom import components
    n = len(p.V); g = p.weld if p.weld is not None else np.arange(n); c = components(int(g.max()) + 1, g[p.T])[g]; _, c = np.unique(c, return_inverse=True); m = c.max() + 1
    if m < 2: return None
    V = np.asarray(p.V, float); lo, hi = np.full((m, 3), 9.), np.full((m, 3), -9.); np.minimum.at(lo, c, V); np.maximum.at(hi, c, V); small = np.linalg.norm(hi - lo, axis=1) < HARD
    if not small.any(): return None
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    from scipy.spatial import cKDTree
    k = np.flatnonzero(small); mid = (lo[k] + hi[k]) / 2; q = cKDTree(mid).query_pairs(HARD, output_type="ndarray"); q = q[((lo[k[q[:, 0]]] <= hi[k[q[:, 1]]]) & (lo[k[q[:, 1]]] <= hi[k[q[:, 0]]])).all(1)] if len(q) else np.zeros((0, 2), int); lab = connected_components(coo_matrix((np.ones(len(q)), (q[:, 0], q[:, 1])), shape=(len(k),) * 2), directed=False)[1]; to = np.full(m, -1); to[k] = lab; at = to[c]; i = np.flatnonzero(at >= 0); at = at[i]
    size = np.zeros((lab.max() + 1, 2, 3)); size[:, 0], size[:, 1] = 9., -9.; np.minimum.at(size[:, 0], at, V[i]); np.maximum.at(size[:, 1], at, V[i]); ok = np.linalg.norm(size[:, 1] - size[:, 0], axis=1) < HARD * 1.5
    if not ok.any(): return None
    return i[ok[at]], np.unique(at[ok[at]], return_inverse=True)[1]      # つながって長い列になった物は、布に沿わせたままにする


def rigid(V, d, piece):
    """塊ごとに、ずれ d を「平行移動＋回り」に直す。ずれの一次式なので、つまみを足し合わせても合う"""
    i, c = piece; m = c.max() + 1; n = np.bincount(c, minlength=m).astype(float); mean = lambda x: np.stack([np.bincount(c, x[:, a], m) for a in range(3)], 1) / n[:, None]; o, t = mean(V[i]), mean(d[i]); r, e = V[i] - o[c], d[i] - t[c]
    K = np.zeros((len(i), 3, 3)); K[:, 0, 1], K[:, 0, 2], K[:, 1, 0], K[:, 1, 2], K[:, 2, 0], K[:, 2, 1] = r[:, 2], -r[:, 1], -r[:, 2], r[:, 0], r[:, 1], -r[:, 0]; A, B = np.zeros((m, 3, 3)), np.zeros((m, 3)); np.add.at(A, c, np.einsum("nji,njk->nik", K, K)); np.add.at(B, c, np.einsum("nji,nj->ni", K, e)); A += np.eye(3) * (np.trace(A, axis1=1, axis2=2)[:, None, None] * 1e-4 + 1e-12); W = np.linalg.solve(A, B[..., None])[..., 0]
    d = d.copy(); d[i] = t[c] + np.einsum("nij,nj->ni", K, W[c]); return d


def _bones(body):
    """骨の両端の割合。骨は、付いている組へ丸ごと入る"""
    return {k: np.array([float(n in v) for n in body.r.names]) for k, v in body.sets.items()}


class Work:
    """人物の部品と、部品ごとの割合・小さい塊。ずれを部品へ配る"""
    def __init__(s, b):
        s.b, s.body = b, Body(b); s.parts = [p for p in {id(p): p for p in [*b.parts.values(), *getattr(b, "cloth_proxy", ())]}.values() if p.W]; s.w = {id(p): s.body.shares(p) for p in s.parts}; s.bit = {}      # 割合は、動かす前の肌で決める

    def ride(s, f, p):
        """部品 p の点のずれ (n,3)。動かない部品では None"""
        V = np.asarray(p.V, float); d = f(V, s.w[id(p)])
        if np.abs(d).max(initial=0) < 1e-8: return None
        if p is not s.b.face and getattr(p, "mats", None) and not all(m.role == "hair" for m in p.mats):
            if id(p) not in s.bit: s.bit[id(p)] = pieces(p)
            if s.bit[id(p)] is not None: d = rigid(V, d, s.bit[id(p)])
        return d

    def bones(s, f): r = s.b.rig; one = _bones(s.body); return f(r.H, one), f(r.T, one)


def apply(b, values):
    """人物 b へ焼き込む → 記録。値が全部 0 なら何もせず None"""
    q = read(values)
    if not q: return None
    from .hand_form import sync
    k = Work(b); f = Mix(k.body, q); h = 1e-4; most = {}; todo = [(p, k.ride(f, p)) for p in k.parts]; dH, dT = k.bones(f)
    for p, d in todo:
        if d is None: continue
        most[p.name] = float(np.linalg.norm(d, axis=1).max()); V = np.asarray(p.V, float); i = np.flatnonzero(np.abs(d).max(1) > 1e-8)      # 表情と曲げの補正（p.keys）は変えない。太さに合わせて伸び縮みさせると、肌と布で量がずれて、深く曲げたとき布を抜ける
        if getattr(p, "N", None) is not None:      # 陰影の向きは、場の傾きで直す
            at = {n: x[i] for n, x in k.w[id(p)].items()}; o = f(V[i], at); A = np.eye(3) + np.stack([(f(V[i] + e * h, at) - o) / h for e in np.eye(3)], 2); N = np.array(p.N); v = np.einsum("nji,nj->ni", np.linalg.inv(A), np.asarray(p.N, float)[i]); N[i] = v / np.maximum(np.linalg.norm(v, axis=1), 1e-9)[:, None]; p.N = N
        X = np.array(p.V); X[i] = (V + d)[i]; p.V = X
    r = b.rig; r.H, r.T = r.H + dH, r.T + dT; sync(r); up = float(dH[r.i["Head"]][2]); raise_head(b, up); settle(b); b.morphed = q
    return dict(values=q, used={k: round(v, 3) for k, v in f.used.items()}, weakened=f.weak, moved_mm={n: round(v * 1000, 1) for n, v in sorted(most.items(), key=lambda x: -x[1])})


class Live:
    """動きながら変える。部品へ Morph.<つまみ>.plus／minus のキーを足し、値は重みと骨の位置で変える

        q = Live(b)                                  # 1度だけ（描画へ送る前に）
        w = q.set({"腰幅": .5})                      # {キー: 重み}。表情の重みと一緒に Renderer.pose へ渡す
        P = q.place(D, P0)                           # 解いてある動きの骨の位置を、今の体に合わせる
        root[:3, :3] *= q.size                       # 「脚の長さ」を使うときだけ。身長を設定のままに保つ倍率

    形は apply と同じ。揺れの当たりは元の体のままなので、値が決まったら apply で焼き込む"""
    def __init__(s, b, names=None):
        k = Work(b); s.b, s.body, r = b, k.body, b.rig; s.H, s.T, s.move = r.H.copy(), r.T.copy(), {}; s.up, s.size, s.tall = 0., 1., float(b.height); use = [BY_NAME[n].key for n in names] if names is not None else [x.key for x in SLIDERS]
        for key in use:
            for sign, end in ((1, "plus"), (-1, "minus")):
                f = Mix(k.body, {key: float(sign)}); s.move[key, sign] = k.bones(f)
                for p in k.parts:
                    d = k.ride(f, p)
                    if d is not None and hasattr(p, "keys"): p.keys[f"Morph.{key}.{end}"] = d.astype(np.float32)
        s.names = use

    def set(s, values):
        q = read(values); lost = [BY_NAME[k].name for k in q if k not in s.names]
        if lost: raise ValueError(f"用意していないつまみです：{'・'.join(lost)}")
        from .hand_form import sync
        used = Mix(s.body, q).used if q else {}; r = s.b.rig; H, T = s.H.copy(), s.T.copy()
        for k, v in used.items(): dH, dT = s.move[k, int(np.sign(v))]; H += dH * abs(v); T += dT * abs(v)
        r.H, r.T = H, T; sync(r); r.__dict__.pop("_single_pose", None); up = float((H - s.H)[r.i["Head"]][2]); raise_head(s.b, up - s.up); s.up, s.size = up, s.tall / (s.tall + up); return {f"Morph.{k}.{'plus' if v > 0 else 'minus'}": abs(v) for k, v in used.items()}

    def place(s, D, P):
        """元の体で解いた骨の位置 P (骨,F,3) を、今の体の位置へ。関節の回転 D は変えない"""
        r, X = s.b.rig, np.array(P, float); d = r.H - s.H
        for k, p in enumerate(r.p): X[k] = P[k] + (d[k] if p < 0 else X[p] - P[p] + np.einsum("fij,j->fi", D[p], d[k] - d[p]))
        if s.up: foot = [r.i["Foot.L"], r.i["Foot.R"]]; X[:, :, 2] += P[foot, :, 2].min(0) - X[foot, :, 2].min(0)      # 脚の長さが変わると、ひざを曲げた姿で足の高さがずれる。低い方の足を元の高さへ戻す
        return X


def raise_head(b, up):
    """頭が上がった分を、位置で覚えている物（顔の目印・休止の身長）へ足す。身長の設定（project.json の height）は変わらないので、画面では全体が同じ高さに収まる"""
    if not up: return
    b.landmarks = {n: (np.asarray(v, float) + [0, 0, up]).tolist() if isinstance(v, list) else np.asarray(v, float) + [0, 0, up] for n, v in b.landmarks.items()}; b.height = b.height + up; b.marks = None


def settle(b):
    """体から測って使い回している表を捨てる（揺れの当たり・体の寸法）。次に使うとき、今の体から測り直される"""
    b.rig.__dict__.pop("_single_pose", None); b.rig.shape = None; b._balls = None
    if hasattr(b, "_field"): b._field = None


# ── 作品のファイル

FILE = "morph.json"


def load(folder):
    """作品の morph.json の値 {英語の名前: 値}。無ければ空"""
    from pathlib import Path
    from ..graphics import read_saved_json
    f = Path(folder) / FILE
    try: return read(read_saved_json(f, label="体型の設定"))
    except FileNotFoundError:
        if f.is_symlink():
            raise ValueError(f"{f}: 体型の設定のリンク先が見つかりません") from None
        return {}
    except ValueError as e: raise ValueError(f"{f}: {e}") from None


def save(folder, values, *, merge=False):
    """値を書く（日本語の名前で。0 は書かない）。全部 0 ならファイルを消す"""
    import json
    from pathlib import Path
    from ..graphics import save_state, save_json_text, read_saved_bytes, _remove_checked
    f = Path(folder) / FILE
    before = save_state(f)
    q = read(values)
    if merge:
        # 明示された0だけは既存の値を解除するので、正規化で省く前の名前も使う。
        previous = load(folder)
        previous.update({BY_NAME[n].key: v for n, v in values.items()})
        q = read(previous)
    if not q:
        if save_state(f) != before:
            raise ValueError(f"体型の設定が変更されました（{f}）")
        if before is not None:
            _remove_checked(f, before, read_saved_bytes(f, label="体型の設定"))
        return q
    text = json.dumps({BY_NAME[k].name: v for k, v in q.items()}, ensure_ascii=False, indent=1) + "\n"
    save_json_text(f, text, before)
    return q
