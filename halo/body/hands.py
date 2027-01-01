# Copyright (c) 2026 Lida
"""手の形：開く・握る・固く握る・つまむ・指さし・ピース。途中まで閉じた形は amount で出す。回転は手の骨から見た向きで決め、手がどう向いていても同じ形になる。"""
import numpy as np
from ..core.geom import normals, unit
from .fix import finger_axis
from .rig import FINGERS, rot

# 4本の指は (付け根, 中, 先) の度。親指は 中手・基節・末節 の向き（左手・手のひらを下にした T 字、x 前・y 指先・z 上）
SHAPES = {
    "open": dict(Index=(0, 0, 0), Middle=(0, 0, 0), Ring=(0, 0, 0), Little=(0, 0, 0), Thumb=None),
    "soft": dict(Index=(6, 12, 8), Middle=(11, 16, 10), Ring=(16, 20, 12), Little=(18, 20, 12), Thumb=((.56, .74, -.38), (.42, .82, -.40), (.30, .86, -.42))),      # 指を自然に開いて少し曲げる
    "hang": dict(Index=(6, 20, 8), Middle=(10, 24, 10), Ring=(15, 27, 11), Little=(18, 26, 11), Thumb=((.42, .78, -.46), (.18, .93, -.32), (.06, .98, -.18))),      # 腕を下ろした手。指は内へゆるく曲がり、親指は手に添う
    "relax": dict(Index=(18, 24, 14), Middle=(24, 30, 18), Ring=(28, 34, 20), Little=(30, 34, 20), Thumb=((.56, .74, -.38), (.42, .82, -.40), (.30, .86, -.42))),
    "fist": dict(Index=(82, 102, 66), Middle=(85, 103, 66), Ring=(86, 102, 64), Little=(84, 90, 56), Thumb=((.384, .519, -.763), (-.331, .552, -.765), (-.920, .242, -.308)), last=True),      # last：途中（amount が 1 未満）では、指が先に閉じ、親指は外を回ってあとから乗る
    "pinch": dict(Index=(60, 38, 12), Middle=(34, 34, 18), Ring=(24, 28, 18), Little=(18, 24, 16), Thumb=((.44, .59, -.67), (.06, .81, -.59), (-.40, .89, -.24)), roll=45, meet=True),      # meet：指先が合う所まで、その手の寸法で解く
    "clench": dict(Index=(90, 106, 56), Middle=(90, 111, 66), Ring=(90, 111, 66), Little=(90, 108, 60), Thumb=((.441, .513, -.737), (-.370, .549, -.749), (-.963, .174, -.206)), last=True),      # 固く握った拳。指先が手のひらの近くまで届き、親指は人差し指と中指の上
    "peace": dict(Index=(2, 4, 2), Middle=(2, 4, 2), Ring=(88, 108, 64), Little=(88, 108, 62), Spread=dict(Index=9, Middle=7), Thumb=((.208, .659, -.722), (-.718, .484, -.499), (-.997, .076, .001)), last=True),
    "grip": dict(Index=(66, 80, 45), Middle=(66, 82, 46), Ring=(66, 82, 46), Little=(66, 80, 45), Thumb=((.250, .449, -.858), (-.438, .433, -.788), (-.941, .132, -.313)), last=True),      # 棒を握る。親指は、棒の反対側から人差し指と中指の先の上へ回る
    "cat": dict(Index=(30, 95, 60), Middle=(30, 95, 60), Ring=(30, 95, 60), Little=(30, 95, 60), Thumb=((.42, .72, -.55), (.10, .86, -.50), (-.16, .92, -.36))),
    "point": dict(Index=(4, 4, 2), Middle=(85, 103, 66), Ring=(86, 102, 64), Little=(84, 90, 56), Thumb=((.48, .51, -.71), (-.41, .70, -.58), (-.97, .14, -.20))),
}


# 拳・固い拳・ピース・握りの親指の向きは、リダの手で「指の背に触れる所」まで決めた値。指の長さや太さが違う手では浮くので、thumbs が人物ごとに寄せる
MOTION = {"fist": "clench", "grip": "grip", "peace": "peace", "cat": "cat", "paw": "cat", "soft": "soft"}      # 動画・ゲーム・踊りの手の名前（素材の "hands"） → 形。relax と open は move/tools.py の CURL
DEEP = .165      # 閉じた指先が、手の面からこれより近づかない（指の長さに対する割合）。手のひらが厚い・指が長い手で、爪が手のひらへ入らないように


OUT = np.array([.50, .09, -.59])      # 親指が、閉じた指の外を回る向き（左手・T字の座標）。まっすぐ向かうと、途中で人差し指を約5mm突き抜ける


def arc(a, b):
    a, b = unit(np.asarray(a, float)), unit(np.asarray(b, float)); v = np.cross(a, b); K = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]]); return np.eye(3) + K + K @ K / (1 + a @ b)


def touch(rig, s, side, skin, finger="Index"):
    """その形にしたときの、親指と相手の指の肌のいちばん近い所の距離（m）"""
    from ..core.geom import Tree
    D, P = rig.fk({k: np.asarray(v)[None] for k, v in hand(rig, s, side).items()}, np.zeros((1, 3))); O = {}
    for f in (finger, "Thumb"):
        n = [rig.i[f"{f}{q}.{side}"] for q in (1, 2, 3)]; W = np.stack([np.asarray(skin.W[f"{f}{q}.{side}"], float) for q in (1, 2, 3)], 1); T = skin.T[(W.sum(1)[skin.T] > .9).all(1) & (W[:, 0][skin.T] < .5).all(1)]; g, T = np.unique(T, return_inverse=True); X = skin.V[g].astype(float); w = W[g] / W[g].sum(1, keepdims=True)
        O[f] = sum(w[:, [q]] * ((X - rig.H[k]) @ np.asarray(D[k][0]).T + np.asarray(P[k][0])) for q, k in enumerate(n)), T.reshape(-1, 3)
    (A, a), (B, b) = O[finger], O["Thumb"]; far = lambda X, V, T: np.linalg.norm(Tree(V, T).near(X)[0] - X, axis=1).min(); return float(min(far(B, A, a), far(A, B, b)))


def meet(rig, s, side, skin=None):
    """つまむ形：人差し指の腹と親指の腹が合うように、角度をその手の寸法で解く。{Index, Thumb} を直した形を返す。
    決まった角度のままだと、親指の長さが違う手で、指先が離れるか突き抜ける。もとの形からの変え方がいちばん小さい答えを選ぶ。
    skin（肌の部品）を渡すと、実際の肌どうしが触れる所まで寄せる（骨の先が指先と違う素体や、指の太さの違いに合う）"""
    k = 1 if side == "L" else -1; B = lambda f: np.array([rig.H[rig.i[f"{f}{q}.{side}"]] for q in (1, 2, 3)] + [rig.T[rig.i[f"{f}3.{side}"]]], float); I, M = B("Index"), B("Thumb"); key = (id(s), side, id(skin), I.tobytes(), M.tobytes()); memo = rig.__dict__.setdefault("_meet", {})
    if key in memo: return memo[key]
    if skin is not None:      # 指先は、骨の先でなく肌の先にする
        for f, J in (("Index", I), ("Thumb", M)): e = unit(J[3] - J[2]); J[3] = J[2] + e * ((skin.V[skin.W[f"{f}3.{side}"] > .5] - J[2]) @ e).max()
    gap = (.253 if skin is None else .33) * np.linalg.norm(rig.H[rig.i[f"Index1.{side}"]] - rig.H[rig.i[f"Little1.{side}"]]); d = unit(M[3] - M[1]); t0 = [unit(np.array(v) * [1, k, 1]) for v in s["Thumb"]]; bend = unit(np.cross(t0[0], t0[2])); side_ = unit(np.cross(bend, t0[1]))
    def form(x):      # x：人差し指の付け根・中と先（度）、親指を寄せる・起こす・曲げる（度）
        c = np.array(s["Index"], float) + [x[0], x[1], x[1] * .4]; R = rot(bend, x[2]) @ rot(side_, x[3]); t = [R @ rot(bend, x[4] * g) @ v for v, g in zip(t0, (0, .6, 1.))]; return c, t
    def miss(x):
        c, t = form(x); A, P = np.eye(3), I[0]
        for q in (1, 2, 3): A = A @ rot(finger_axis(rig, "Index", k, q), c[q - 1]); v = A @ (I[q] - I[q - 1]); a, P = P + v * .70, P + v
        n = A @ np.array([0, 0, -1.]); A, P = np.eye(3), M[0]
        for q in (1, 2, 3): A = arc(A @ d, t[q - 1]) @ A; v = A @ (M[q] - M[q - 1]); b, P = P + v * .50, P + v
        return np.r_[(a + n * gap - b) / gap * 8, np.asarray(x) * [.02, .05, .05, .05, .04]]
    x = np.zeros(5)
    for turn in range(1 if skin is None else 9):
        for _ in range(14 if turn == 0 else 5):
            r = miss(x); J = np.stack([(miss(x + e) - r) / .5 for e in np.eye(5) * .5], 1); x = np.clip(x + np.clip(np.linalg.lstsq(J, -r, rcond=None)[0], -12, 12), -45, 45)
        if skin is None: break
        c, t = form(x); off = touch(rig, dict(s, Index=tuple(c), Thumb=tuple(tuple(v * [1, k, 1]) for v in t), meet=False), side, skin)
        if off < .0003: break
        gap -= min(off - .0001, .3 * gap)
    c, t = form(x); memo[key] = dict(s, Index=tuple(c), Thumb=tuple(tuple(v * [1, k, 1]) for v in t)); return memo[key]


REST = dict(fist=("Index", "Middle"), clench=("Index", "Middle"), grip=("Index", "Middle"), peace=("Ring",))      # 親指を乗せる指。触れていない体型では、親指の向きを解く
LOOSE = .058      # 親指が指からこれより離れていたら、浮いている（手の幅に対する割合。リダの4つの形は .017〜.054）


class Lay:
    """親指を、閉じた指の背に触れる所まで寄せる。形に書いた向きから始めて少しずつ寄せ、入り込む手前で止める。
    曲げの補正（Pose.*）でふくらんだ後の肌で測る。補正を見ないと、触れたつもりで 2〜4mm 入り込む"""
    def __init__(s, base, rig, side):
        s.b, s.r, s.side, s.k = base, rig, side, 1 if side == "L" else -1; p = s.p = base.face; s.W = {n: np.asarray(p.W[f"{n}.{side}"], float) for n in [f"{f}{q}" for f in FINGERS for q in (1, 2, 3)] + ["Hand"]}
        def few(ok, T, most):      # 測る点：頂点と、面のまん中（目の粗い手では、頂点だけだと面どうしの食い込みを見落とす）
            i = np.flatnonzero(ok); I = np.concatenate([np.repeat(i[:, None], 3, 1), T[ok[T].all(1)]]); return I[:: max(1, len(I) // most)]
        s.palm = float(np.linalg.norm(rig.H[rig.i[f"Index1.{side}"]] - rig.H[rig.i[f"Little1.{side}"]])); s.body = s.cut([f"{f}{q}" for f in FINGERS[:4] for q in (1, 2, 3)] + ["Hand"]); t = s.thumb = s.cut(["Thumb2", "Thumb3"]); s.whole = s.cut(["Thumb1", "Thumb2", "Thumb3"]); s.few = few(np.ones(len(t[4]), bool), t[3], 700); s.ends = few(s.body[2][:, -1] < .1, s.body[3], 1200)
        d = unit(rig.T[rig.i[f"Thumb3.{side}"]] - rig.H[rig.i[f"Thumb3.{side}"]]); s.pad = (t[2][:, 1] > .7) & (t[5] @ np.cross(finger_axis(rig, "Thumb", s.k, 3), d) > .2)
        s.nail = []      # 爪・指輪・手袋など、親指の先に付く物
        for q in {id(q): q for q in base.parts.values()}.values():
            g = np.flatnonzero(np.asarray(q.W.get(f"Thumb3.{side}", ()), float) > .9) if q is not p and q.W else ()
            if len(g): s.nail.append((f"Thumb3.{side}", q.V[g[:: max(1, len(g) // 200)]].astype(float)))

    def cut(s, names):
        w = np.stack([s.W[n] for n in names], 1); T = s.p.T[(w.sum(1)[s.p.T] > .9).all(1)]; g, T = np.unique(T, return_inverse=True); T = T.reshape(-1, 3)
        E = np.sort(np.stack([T, np.roll(T, -1, 1)], 2).reshape(-1, 2), 1); w_ = s.p.weld[g] if s.p.weld is not None else np.arange(len(g)); _, i, n = np.unique(np.sort(w_[E], 1), axis=0, return_inverse=True, return_counts=True); rim = np.isin(T, np.unique(E[n[i.ravel()] == 1])).any(1)      # rim：切り口の三角。そこでは面の向きで中か外かを決められない
        return names, None, w[g] / w[g].sum(1, keepdims=True), T, g, normals(s.p.V[g].astype(float), T), rim

    def pose(s, q):
        G = {n: np.asarray(v)[None] for n, v in hand(s.r, q, s.side).items()}; D, P = s.r.fk(G, np.zeros((1, 3))); return D, P, {k: float(v[0]) for k, v in s.b.drive(D).items() if k in s.p.keys and abs(float(v[0])) > 1e-4}

    def put(s, at, c):
        D, P, w = at; X = s.p.V[c[4]].astype(float) + sum((np.asarray(s.p.keys[k])[c[4]] * v for k, v in w.items()), np.zeros((len(c[4]), 3))); return sum(c[2][:, [j]] * s.move(at, f"{n}.{s.side}", X) for j, n in enumerate(c[0]))

    def move(s, at, n, X): i = s.r.i[n]; return (X - s.r.H[i]) @ np.asarray(at[0][i][0]).T + np.asarray(at[1][i][0])

    def on(s, q, over):
        """形 q の、閉じた指（over の先の2節と、手の全体）を置く"""
        from ..core.geom import Tree
        B = s.put(s.pose(q), s.body); T = s.body[3]; j = [s.body[0].index(f"{f}{k}") for f in over for k in (2, 3)]; O = T[(s.body[2][:, j].sum(1)[T] > .9).all(1)]; s.tb, s.to, s.E = Tree(B, T), Tree(B, O), B[s.ends].mean(1); s.skip = None; s.skip = s.far(q)[1] < 0      # はじめの向きは入り込まない。負に出る点は、手の切り口や指先で向きを読み違えた点なので、離れている量だけで見る
        return s

    def far(s, q):
        """親指の腹から指の背まで（いちばん近い8点の平均）、親指・爪と指の各点の、相手の面からの高さ、親指のいちばん近い所から指まで（m）、触れる所が指の背の側か（1 が手のひらの反対の向き、負なら指の下へもぐっている）"""
        from ..core.geom import Tree
        def high(X, t, rim): y, i = t.near(X); g = np.linalg.norm(X - y, axis=1); return np.where(rim[i], np.minimum(g, .02), np.where(g < .02, ((X - y) * t.normal(i)).sum(1), .02)), np.minimum(g, .02)
        at = s.pose(q); A = s.put(at, s.thumb); c, j = s.to.near(A); a = np.linalg.norm(A - c, axis=1); near = np.flatnonzero(s.pad)[np.argsort(a[s.pad])[:8]]; X = np.concatenate([A[s.few].mean(1)] + [s.move(at, n, V) for n, V in s.nail]); h, g = (np.concatenate(v) for v in zip(high(X, s.tb, s.body[6]), high(s.E, Tree(s.put(at, s.whole), s.whole[3]), s.whole[6])))      # 親指が指へ、指が親指へ、の両方を見る（細い指先は、親指の面のまん中へ入る）
        return float(a[near].mean()), h if s.skip is None else np.where(s.skip, g, h), float(a.min()), float(-s.to.normal(j[near])[:, 2].mean())

    def solve(s, q, gap=.0006, steps=40):
        t0 = [unit(np.array(v) * [1, s.k, 1]) for v in q["Thumb"]]; bend = unit(np.cross(t0[0], t0[2])); side_ = unit(np.cross(bend, t0[1]))
        def form(x): R = rot(bend, x[0]) @ rot(side_, x[1]); return dict(q, Thumb=tuple(tuple(float(e) for e in R @ rot(bend, x[2] * a + x[3] * b) @ v * [1, s.k, 1]) for v, a, b in zip(t0, (0, 1, 1), (0, 0, 1))))
        def miss(x): far, h, _, back = s.far(form(x)); return np.r_[max(.45 - back, 0) * 6, np.sort(np.minimum(h - gap, 0))[:30] * 4000, max(far - .001, 0) * 1200, np.asarray(x) * [.015, .015, .02, .02]], far, h.min() if back > .3 else -1.
        a = s.far(q); best = (a[0] if a[1].min() > -.0002 else 1., np.zeros(4))
        for x in np.array([[0, 0, 0, 0], [8, 0, 12, 0], [0, 8, 14, 0], [0, -8, 14, 0], [14, 0, 24, 6], [-6, 0, 22, 8], [16, 14, 0, 0], [10, 14, 14, 0], [20, 8, 6, 0]], float):      # 指先どうしが当たる手では、始め方で行き止まりになる。触れる物が見つかるまで、順に試す
            idle, near = 0, 1.
            for _ in range(steps):
                r, far, low = miss(x); idle += 1
                if low > -.0002 and far < near - .00005: near, idle = far, 0
                if low > -.0002 and far < best[0]: best = far, x
                if near < .0013 or idle > 12: break
                J = np.stack([(miss(x + e)[0] - r) / .5 for e in np.eye(4) * .5], 1); x = np.clip(x + np.clip(np.linalg.solve(J.T @ J + .05 * np.eye(4), -J.T @ r), -2.5, 2.5), [-35, -35, -35, -20], [35, 35, 35, 20])
            if best[0] < .0030: break
        return form(best[1])["Thumb"], best[0]


def thumbs(base, rig=None):
    """この人物で親指が浮く形の、直した親指の向き {形: {"L": …, "R": …}}。触れている形は入れない（形に書いた向きのまま）。rig に覚えさせ、hand と moving が使う。
    解いた物は work/cache に残し、同じ手なら次から読む"""
    import hashlib, json, os
    from pathlib import Path
    from ..core.geom import ROOT
    rig = base.rig if rig is None else rig; rig.thumbs = {}; p = base.face; B = [f"{f}{q}.{e}" for f in FINGERS for q in (1, 2, 3) for e in "LR"] + ["Hand.L", "Hand.R"]
    if any(n not in p.W or n not in rig.i for n in B): return {}
    w = np.max([np.asarray(p.W[n], float) for n in B], 0) > .3; h = hashlib.sha1(Path(__file__).read_bytes()); [h.update(np.round(np.asarray(x, float), 6).astype(np.float32).tobytes()) for x in [p.V[w]] + [v[n] for n in B for v in ({n: rig.H[rig.i[n]] for n in B}, {n: rig.T[rig.i[n]] for n in B})]]; [h.update(k.encode() + np.round(np.asarray(v, float)[w], 6).astype(np.float32).tobytes()) for k, v in sorted(p.keys.items()) if k.startswith("Pose.")]; key = h.hexdigest()[:20]
    memo = base.__dict__.setdefault("_thumbs", {}); f = ROOT / f"work/cache/thumbs_{key}.json"
    if key not in memo:
        try: memo[key] = json.loads(f.read_text("utf8"))
        except (OSError, ValueError):
            o, Z = {}, {e: Lay(base, rig, e) for e in "LR"}
            for n, over in REST.items():
                for e in "LR":
                    z, q = Z[e].on(SHAPES[n], over), SHAPES[n]
                    if z.far(q)[2] <= LOOSE * z.palm: continue
                    if "L" in o.get(n, {}):      # 左で解いた向きを写す。左右で形が違って、離れる・入り込むなら解き直す
                        far, high, _, back = z.far(dict(q, Thumb=o[n]["L"]))
                        if far < .0025 and back > .3 and high.min() > -.0002: o[n]["R"] = o[n]["L"]; continue
                    o.setdefault(n, {})[e] = z.solve(q)[0]
                for e, x in (("L", "R"), ("R", "L")):      # 片側で行き止まりになったら、反対の手の答えから始め直す
                    if len(o.get(n, {})) < 2 or o[n][e] == o[n][x]: continue
                    z = Z[e].on(SHAPES[n], over); a = z.far(dict(SHAPES[n], Thumb=o[n][e]))[0]
                    if a > .003:
                        t, far = z.solve(dict(SHAPES[n], Thumb=o[n][x]))
                        if far < a: o[n][e] = t
            memo[key] = o
            try: f.parent.mkdir(parents=True, exist_ok=True); t = f.with_suffix(f".{os.getpid()}.tmp"); t.write_text(json.dumps(o), "utf8"); t.replace(f)
            except OSError: pass      # 書けなくても、結果はそのまま使う
    rig.thumbs = memo[key]; return memo[key]


def _thumb(rig, s, side):
    """形 s の親指の向き。人物ごとに解いた物があれば、そちら"""
    for n, v in (getattr(rig, "thumbs", None) or {}).items():
        if SHAPES[n] is s and side in v: return v[side]
    return s["Thumb"]


def closing(rig, s, f, side):
    """指 f を形 s まで閉じてよい割合 0.5〜1。骨の先と手の面との間で決める"""
    a = np.array(s[f], float)
    if a.sum() < 200: return 1.
    memo = rig.__dict__.setdefault("_closing", {}); k = 1 if side == "L" else -1; H = [np.asarray(rig.H[rig.i[f"{f}{q}.{side}"]], float) for q in (1, 2, 3)] + [np.asarray(rig.T[rig.i[f"{f}3.{side}"]], float)]; w = np.asarray(rig.H[rig.i[f"Hand.{side}"]], float); key = tuple(a), f, side, np.concatenate(H + [w]).tobytes()
    if key in memo: return memo[key]
    u = unit(H[0] - w); up = np.array([0, 0, 1.]); up = unit(up - u * (up @ u)); L = sum(np.linalg.norm(q - p) for p, q in zip(H, H[1:])); ax = [finger_axis(rig, f, k, q) for q in (1, 2, 3)]
    def depth(c):
        A, P = np.eye(3), np.zeros(3)
        for q in range(3): A = A @ rot(ax[q], a[q] * c); P = P + A @ (H[q + 1] - H[q])
        return -(P @ up) / L
    memo[key] = next((float(c) for c in np.arange(1., .499, -.01) if depth(c) >= DEEP), .5); return memo[key]


def moving(rig, side, rest, kind, w):
    """動きの手の形 kind を、効き w (F,) だけ掛けた、節ごとの回転 {骨: (F,3,3)}。親の骨から見た向き。rest: 効き 0 のときの {骨: (3,3)}。
    形に last があれば、指が先に閉じ、親指は外を回ってあとから乗る"""
    from ..move.tools import between, exp, log, mv, slerp
    s = SHAPES[MOTION[kind]]; k = 1 if side == "L" else -1; w = np.asarray(w, float); late = bool(s.get("last")); go, th = (np.minimum(w / .8, 1.), np.maximum(w - .4, 0.) / .6) if late else (w, w); full = hand(rig, s, side); G, up = {}, None
    for f in FINGERS[:4]:
        up = np.eye(3)
        for q in (1, 2, 3): n = f"{f}{q}.{side}"; G[n] = slerp(np.broadcast_to(rest[n], (len(w), 3, 3)), np.broadcast_to(up.T @ full[n], (len(w), 3, 3)), go); up = full[n]
    d = unit(rig.T[rig.i[f"Thumb3.{side}"]] - rig.H[rig.i[f"Thumb2.{side}"]]); A0, last = np.eye(3), None
    for q in (1, 2, 3):
        n = f"Thumb{q}.{side}"; A0 = A0 @ rest[n]; B = slerp(np.broadcast_to(A0, (len(w), 3, 3)), np.broadcast_to(full[n], (len(w), 3, 3)), th); a, b = A0 @ d, full[n] @ d; t = a * (1 - th)[:, None] + b * th[:, None] + (OUT * [1, k, 1] * (4 * th * (1 - th))[:, None] if late else 0.); A = between(mv(B, d), t) @ B; G[n] = A if last is None else np.swapaxes(last, -1, -2) @ A; last = A
    return G


def hand(rig, shape="fist", side="L", amount=1., world=None, skin=None):
    """{骨: (3,3)}。world: 手の骨の世界の回転（休止からの差）。shape は SHAPES の名前か同じ形の辞書。amount 0〜1 で開いた形から。skin: 肌の部品（つまむ形で、指先どうしを触れさせる）"""
    s = SHAPES[shape] if isinstance(shape, str) else shape; s = meet(rig, s, side, skin) if s.get("meet") else s; k = 1 if side == "L" else -1; H = np.eye(3) if world is None else np.asarray(world); G = {}
    late = s.get("last") and 0 < amount < 1; go, th = (min(amount / .8, 1.), max(amount - .4, 0.) / .6) if late else (amount, amount); wide = s.get("Spread") or {}      # 親指があとから乗る形
    for f in FINGERS[:4]:
        A = H @ rot([0, 0, 1.], k * (-1 if f == "Index" else 1) * wide[f] * go) if f in wide else H
        c = closing(rig, s, f, side)
        for q in (1, 2, 3): A = A @ rot(finger_axis(rig, f, k, q), s[f][q - 1] * go * c); G[f"{f}{q}.{side}"] = A
    d = unit(rig.T[rig.i[f"Thumb3.{side}"]] - rig.H[rig.i[f"Thumb2.{side}"]]); A = np.eye(3); thumb = _thumb(rig, s, side)
    for q in (1, 2, 3):
        t = d if thumb is None else unit(d * (1 - th) + unit(np.array(thumb[q - 1]) * [1, k, 1]) * th + (OUT * [1, k, 1] * 4 * th * (1 - th) if late else 0.)); A = arc(A @ d, t) @ A; A = rot(t, k * s["roll"] * th) @ A if q == 1 and s.get("roll") else A; G[f"Thumb{q}.{side}"] = H @ A      # roll：親指を自分の軸でひねる度。腹を相手の指へ向ける
    return G
