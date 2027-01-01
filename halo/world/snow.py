# Copyright (c) 2026 Lida
"""積もる雪・ぬれた表面・降る雪（R25）。深さと湿りは climate.py が時刻だけから決め、ここは形と色にする。

  Cover   地面と、屋根・石・柵などの上を向いた面に重ねる厚みのある層。浅いうちは、低い所からまだらに現れる。
          葉・石・屋根の点の色を、雪で白く、水で暗くする（木の葉は形を足さず、色だけ）
  Flakes  カメラの前だけに置く雪粒。場所は世界に固定なので、カメラが動いても粒は付いて来ない
どちらも、いまの深さ・湿り・時刻だけで決まる。前のコマは使わない。
"""
import numpy as np

from ..core.geom import Material, Part, Tree, normals, ss, unit
from .mesh import color, fbm

LAYER = "world.snowcover"
FALL = "world.snowfall"
WHITE = color("#eef3fb")
BURIED = ("grass", "flowers", "lawn", "petals", "fallen", "lilies", "water", "foam", "crystal", "lamplight")      # 層を重ねない部品（名前の先頭）
PLANTS = ("riverside.trees", "riverside.cover", "riverside.hills", "fern")      # 川沿いの細い枝と葉。点が多いので、空の見え方は調べない
TREES = ("tree", "cherry", "pine", "woods") + PLANTS
PUFFS = ("tree", "cherry", "woods")                          # 丸い葉の塊。横から見ても白く見えるよう、肩まで積もらせる
ROCKS = ("rock", "riverside.wall")                          # 角のある自然の石。雪の境が面の角で折れないよう、傾きをならす
FLAT = ("path", "paving")                                   # 地面の層に埋まるので、色だけ替える
GROUND = ("ground",)
SOAK = dict(stone=.40, roof=.36, wood=.42, bark=.40, plaster=.16, paint=.20, cloth=.34, earth=.42, ground=.26, stoneground=.38, sand=.34, far=.10, puff=.10, leaf=.10, leafsolid=.10, broadleaf=.10, hillside=.10, blade=.10, lane=.40, checks=.3)      # ぬれきったときに暗くなる割合
COAT = dict(stone=1., stoneground=1., lane=.8, checks=1., roof=.95, paint=.85, wood=.6, plaster=.35, bark=.3)      # ぬれきったときの水の膜（つや）。土・砂・布・葉には出さない
LEAFY = ("broadleaf", "hillside")                            # 絵を貼った葉。点の色でも白くできる
BARE = ("glass", "glow", "iron", "crystal", "firefly", "flake")     # 雪の白さを付けない材質
PATCH = .022                                                # まだらに見える深さ m。これより深ければ全部おおう
SINK = .004                                                 # 雪の無い所で、層を面の下へ隠す深さ m
DEEP = .030, .012                                          # 雪の無い点を沈めてよい深さ m（地面・物）。浅く打ち切ると、雪の境が網目の角に吸い付いてぎざぎざになる
CLOSE = 10.                                                 # 雪の境がなめらかに見えるよう、地面をさらに細かく（.12 m）する範囲 m
NEAR, EDGE = 26., .17                                       # 地面を細かくする範囲 m と、物の上の網目の細かさ m
STEP_CM, STEP_WET, STEP_WHITE = .2, 1 / 24, 1 / 12          # 送り直す刻み
BLOCK = 12288                                               # 1回に送る点の数


def kind(p):
    return p.name.removeprefix("world.").rstrip("0123456789")


def split(V, T, long, times=6):
    """long（三角ごと m）より長い辺を2つに分ける。となりと同じ点を使うので、すき間はできない"""
    for _ in range(times):
        E = np.sort(T[:, [0, 1, 1, 2, 2, 0]].reshape(-1, 2), 1)
        L = np.linalg.norm(V[E[:, 0]] - V[E[:, 1]], axis=1).reshape(-1, 3)
        cut = (L > long[:, None]).ravel()
        if not cut.any():
            break
        key = E[:, 0] * len(V) + E[:, 1]
        u, first, inv = np.unique(key, return_index=True, return_inverse=True)
        on = np.zeros(len(u), bool)
        on[inv[cut]] = True
        num = np.full(len(u), -1)
        num[on] = len(V) + np.arange(on.sum())
        V = np.r_[V, (V[E[first[on], 0]] + V[E[first[on], 1]]) / 2]
        m = num[inv].reshape(-1, 3)                         # 辺 01・12・20 の中点（無ければ −1）
        out, size = [], []
        code = (m >= 0) @ [1, 2, 4]
        for c in range(8):
            f = np.flatnonzero(code == c)
            if not len(f):
                continue
            a, b, d = T[f].T
            x, y, z = m[f].T
            new = {0: [(a, b, d)], 1: [(a, x, d), (x, b, d)], 2: [(a, b, y), (a, y, d)], 4: [(a, b, z), (z, b, d)],
                   3: [(x, b, y), (a, x, y), (a, y, d)], 6: [(y, d, z), (a, b, y), (a, y, z)], 5: [(a, x, z), (x, b, d), (x, d, z)],
                   7: [(a, x, z), (x, b, y), (z, y, d), (x, y, z)]}[c]
            for t in new:
                out.append(np.stack(t, 1))
                size.append(long[f])
        T, long = np.concatenate(out), np.concatenate(size)
    return V, T


class Cover:
    def __init__(s, world, snowy):
        s.world, s.sent, s.colour, s.cut, s.step_at = world, {}, {}, {}, None
        s.white, s.sink, s.prints, s.trod = WHITE * world.tint, SINK, None, None
        moving = {n for n, _ in world._move} | {n for o in world.tracked for n, _, _ in o["spans"]}
        solid = [p for p in world.parts if len(p.T) and not kind(p).startswith(BURIED + TREES + GROUND) and p.name not in moving]
        # 空からの当たり方。屋根や橋の下には積もらず、ぬれない。木の下は半分ほど
        s.roof = s._tree([p for p in solid if not kind(p).startswith(FLAT)])
        s.leaves = s._tree([p for p in world.parts if kind(p) in ("tree", "cherry", "pine")], ("puff", "leafsolid"))
        s.paint = []
        for p in world.parts:
            if p.name in moving or kind(p).startswith(("petals", "fallen", "lilies", "water", "foam", "lawn", "crystal")):
                continue
            if getattr(p, "tufts", None) or getattr(p, "grove", None):
                continue                                    # 同じ形をまとめて描く草木は、1つずつ色を替えられない
            s.paint.append(s._surface(p))
        s.layer = s._layer([p for p in world.parts if kind(p) in GROUND], [p for p in solid if not kind(p).startswith(FLAT)]) if snowy else None

    @staticmethod
    def _tree(parts, names=None):
        V, T, n = [], [], 0
        for p in parts:
            ok = np.array([m.visible and (names is None or m.name in names) for m in p.mats], bool)[p.mat]
            V.append(p.V)
            T.append(p.T[ok] + n)
            n += len(p.V)
        T = np.concatenate(T) if T else np.zeros((0, 3), int)
        return Tree(np.concatenate(V), T) if len(T) else None

    def open(s, X, wide=.22):
        """空の見え方 0〜1。まわり5点の平均で、軒下の境をぼかす"""
        out = np.zeros(len(X))
        for dx, dy in ((0, 0), (wide, 0), (-wide, 0), (0, wide), (0, -wide)):
            O = X + [dx, dy, .03]
            free = np.ones(len(X))
            if s.roof is not None:
                free = np.where(np.isfinite(s.roof.ray(O, [0, 0, 1.])[0]), 0., free)
            if s.leaves is not None:
                free = np.where(np.isfinite(s.leaves.ray(O, [0, 0, 1.])[0]), free * .5, free)
            out += free / 5
        return out

    @staticmethod
    def patch(X):
        """どこから先に白くなるか 0〜1。地面の網目（約 .24 m）で表せる大きさのむらだけにする。細かいと、境がぎざぎざになる"""
        return np.clip(.5 + .80 * fbm(X[:, 0] / 1.9, X[:, 1] / 1.9, 311, 2) + .30 * fbm(X[:, 0] / .80, X[:, 1] / .80, 313, 1), 0, 1)

    @staticmethod
    def _calm(x, T, times):
        """面の上で、となりの点とならす"""
        from scipy.sparse import coo_matrix
        i, j = T[:, [0, 1, 1, 2, 2, 0]].ravel(), T[:, [1, 0, 2, 1, 0, 2]].ravel()
        A = coo_matrix((np.ones(len(i)), (i, j)), (len(x), len(x))).tocsr()
        A.data[:] = 1.
        n = np.maximum(np.asarray(A.sum(1)).ravel(), 1)
        for _ in range(times):
            x = .4 * x + .6 * (A @ x) / n
        return x

    def _surface(s, p):
        """色を替えるための、点ごとの空の見え方・上向き・水の吸い方"""
        N = normals(p.V, p.T, p.weld) if p.N is None else unit(p.N)
        soak, white, coat = np.zeros((3, len(p.V)))
        for i, m in enumerate(p.mats):
            v = p.T[p.mat == i].ravel()
            soak[v] = SOAK.get(m.name.partition(".")[0], .22 if m.emit == 0 and m.role != "flat" else 0.)
            coat[v] = COAT.get(m.name.partition(".")[0], 0.)
            white[v] = float(m.name not in BARE and (m.texture is None or m.name in LEAFY) and m.role != "flat")
        for i, m in enumerate(p.mats):                      # 石畳のふちの点を草の面も使っていると、膜が草の側へにじむ
            if m.name.partition(".")[0] not in COAT:
                coat[p.T[p.mat == i]] = 0
        tree = kind(p).startswith(TREES + ("grass", "flowers"))
        free = np.ones(len(p.V)) if tree else s.open(p.V)
        up = ss(-.10, .52, N[:, 2]) if kind(p) in PUFFS else ss(.22, .80, N[:, 2]) if tree else ss(.42, .72, N[:, 2])
        if kind(p) in PUFFS:
            for i, m in enumerate(p.mats):
                if m.name == "bark":                        # 幹と枝は、上を向いた所だけ
                    v = p.T[p.mat == i].ravel()
                    up[v] = ss(.22, .80, N[v, 2])
        if kind(p).startswith(PLANTS):
            up = ss(.12, .75, np.abs(N[:, 2]))              # 葉は裏返しにも置かれている
            for i, m in enumerate(p.mats):
                if m.name == "hillside":                    # 立てた絵の樹冠は、上ほど白くする
                    t = p.T[p.mat == i]
                    z = p.V[t, 2]
                    up[t] = .30 + .55 * (z - z.min(1, keepdims=True)) / np.maximum(np.ptp(z, axis=1), 1e-6)[:, None]
        return p, (soak * free * (.5 + .5 * ss(-.3, .5, N[:, 2]))).astype(np.float32), (white * free * up * (.90 if tree else 1.)).astype(np.float32), s.patch(p.V).astype(np.float32), \
            (coat * free * (.30 + .70 * ss(-.1, .7, N[:, 2]))).astype(np.float32) if coat.any() and not p.W else None

    def _dry(s, X):
        """川と海の水面から出ている割合 0〜1。水の中の川底と石には積もらない"""
        g = s.world.ground
        if getattr(g, "profile", "default") not in ("stream", "coast", "kibune"):
            return np.ones(len(X))
        from .landform import bank, level
        x, y, z = X.T
        river = getattr(g, "river", None)
        top = river.level(river.project(x, y)[0]) if river is not None else level(g.profile, y)
        return np.where(bank(g, x, y) < 1.5, ss(.015, .07, z - top), 1.)

    def _layer(s, ground, solid):
        B, U, W, D, F, n = [], [], [], [], [], 0
        for p in ground:
            V, c = p.V, p.V[p.T].mean(1)
            r = np.hypot(c[:, 0], c[:, 1])
            V, T = split(V, p.T, np.where(r < CLOSE, .12, np.where(r < NEAR, .24, 1e9)), 4)
            w = s.open(V) * ss(.42, .74, normals(V, T)[:, 2]) * s._dry(V)
            for l in getattr(s.world, "lakes", ()):
                w *= ss(1.02, 1.10, l.q(V[:, 0], V[:, 1]))
            far = np.hypot(V[:, 0], V[:, 1])
            B.append(V); U.append(w); W.append(np.maximum(far - 30, 0) * .0012); D.append(np.full(len(V), DEEP[0])); F.append(T + n); n += len(V)
        for p in solid:
            ok = np.array([m.visible and m.name not in BARE for m in p.mats], bool)[p.mat]
            V, T = p.V, p.T
            q = np.cross(V[T[:, 1]] - V[T[:, 0]], V[T[:, 2]] - V[T[:, 0]])
            area = np.linalg.norm(q, axis=1)
            stone = kind(p) in ROCKS
            ok &= (q[:, 2] > (-.35 if stone else .22) * area) & (area > 1e-7)    # 急な面まで切り出し、どこまで積もるかは下の傾きで決める
            if not ok.any():
                continue
            # 同じ所の点を1つにまとめ、上向きの面だけを切り出して細かくする
            key, inv = np.unique(np.round(V / 1e-4).astype(np.int64), axis=0, return_inverse=True)
            t = inv.ravel()[T[ok]]
            t = t[(t[:, 0] != t[:, 1]) & (t[:, 1] != t[:, 2]) & (t[:, 2] != t[:, 0])]
            use, t = np.unique(t, return_inverse=True)
            V, T = key[use] * 1e-4, t.reshape(-1, 3)
            if not len(T):
                continue
            c = V[T].mean(1)
            far = np.hypot(c[:, 0], c[:, 1])
            V, T = split(V, T, np.where(far < (20 if stone else 45), .085 if stone else EDGE, .17 if stone else .6), 6)
            slope = s._calm(normals(V, T)[:, 2], T, 12 if stone else 1)        # 岩は面の角で雪の境が折れないよう、広くならす
            edge = 1. if stone else np.sqrt(1 - (1 - np.minimum(s._inside(V, T) / .11, 1)) ** 2)      # 平らな物は縁で丸く薄くする。岩は傾きだけで決まる
            w = ss(.36, .66, slope) * s.open(V, .08) * edge * .85 * s._dry(V)
            B.append(V); U.append(w); W.append(np.zeros(len(V))); D.append(np.full(len(V), DEEP[1])); F.append(T + n); n += len(V)
        if not n:
            return None
        s.base, s.weight, s.lift, s.deep = (np.concatenate(x) for x in (B, U, W, D))
        T = np.concatenate(F)
        keep = (s.weight[T] > .02).any(1)                   # 一度も雪が見えない面は持たない
        use, t = np.unique(T[keep], return_inverse=True)
        s.base, s.weight, s.lift, s.deep, T = s.base[use], s.weight[use], s.lift[use], s.deep[use], t.reshape(-1, 3)
        s.noise = s.patch(s.base)
        p = Part(LAYER, s.shape(8.), T, [Material("snowcover", (1, 1, 1), "world", vcol=True, rim=0., world=True, rough=.86, ink=0, noise=(.35, tuple(color("#d5dff0") * s.world.tint), .22))],
                 col=np.tile(WHITE * s.world.tint, (len(use), 1)))
        p.weld = np.arange(len(use))
        p.N = normals(p.V, T, p.weld)
        return p

    @staticmethod
    def _inside(V, T):
        """切り口（1枚だけに付く辺）からの距離 m"""
        from scipy.spatial import cKDTree
        E = np.sort(T[:, [0, 1, 1, 2, 2, 0]].reshape(-1, 2), 1)
        u, n = np.unique(E[:, 0] * len(V) + E[:, 1], return_counts=True)
        u = u[n == 1]
        if not len(u):
            return np.full(len(V), 1.)
        a, b = V[u // len(V)], V[u % len(V)]
        return cKDTree(np.r_[a, b, (a + b) / 2]).query(V)[0]

    def cover(s, m, w, noise):
        """深さ m が、どれだけ見えるか（負なら隠れる）"""
        return m * w - PATCH * noise * np.exp(-m / .06)

    def shape(s, cm, at=slice(None)):
        m = cm / 100
        t = s.cover(m, s.weight[at], s.noise[at])
        V = s.base[at].copy()
        V[:, 2] += np.where(t > 0, t + np.minimum(s.lift[at], t * 6), np.maximum(t, -s.deep[at])) - SINK * (1 - ss(0, 3 * SINK, t))
        return V

    @staticmethod
    def step(x, unit, shift):
        """x を unit ごとの段にする。段の替わる所を shift（0〜1）だけずらす"""
        return max(0., np.floor(x / unit + shift) * unit)

    def pieces(s, n):
        """点を小分けにする。[(始め, 終わり, 段のずれ)]。1コマに送る量をならすため、小分けごとに段をずらす"""
        s.made = getattr(s, "made", 0)
        out = []
        for lo in range(0, n, BLOCK):
            out.append((lo, min(lo + BLOCK, n), s.made * .618034 % 1))
            s.made += 1
        return out

    def prepare(s, R):
        """雪の層を初めて登録した時だけ真を返す。"""
        if s.layer is None or LAYER in R.mesh:
            return False
        R.add(s.layer, recalc_normals=False)
        s.sent[LAYER] = {}
        return True

    def draw(s, R, cm, wet, marks=()):
        """R へ、いまの深さと湿りと足跡を送る。段が同じ所は送らない。送る値は深さ・湿り・足跡だけで決まり、前の値にはよらない"""
        if s.layer is not None:
            # 地面の色を先に送る場合も、積雪の区画に同じ丸め位置を割り当てる。
            if LAYER not in s.cut:
                s.cut[LAYER] = s.pieces(len(s.base))
            live = LAYER in R.mesh
            if cm > 0 and not live:
                s.prepare(R)
            if cm > 0:
                sent, again = s.sent[LAYER], ()
                if marks and s.prints is None:
                    from .snowprint import Prints
                    s.prints, s.level = Prints(s), np.zeros(len(s.base))
                where = tuple(m[:6] for m in marks)
                if s.prints is not None and (s.trod != where or not live):
                    old = s.prints.sunk
                    s.prints.plan(marks)
                    s.trod = where
                    again = np.unique(np.setxor1d(old, s.prints.sunk) // BLOCK) * BLOCK      # 沈める点が替わった所も送り直す
                    if not live: s.prints.clear()
                moved = len(again) > 0
                for lo, hi, shift in s.cut[LAYER]:
                    v = s.step(cm, STEP_CM, shift)
                    if sent.get(lo) != v or lo in again:
                        V = s.shape(v, slice(lo, hi))
                        if s.prints is not None:
                            s.level[lo:hi] = v
                            k = s.prints.sunk
                            k = k[(k >= lo) & (k < hi)]
                            V[k - lo, 2] = s.base[k, 2] - 2 * SINK
                        R.patch(LAYER, lo, hi, V=V)
                        sent[lo], moved = v, True
                if s.prints is not None and (moved or s.sent.get("marks") != marks):
                    s.level[:] = np.concatenate([np.full(hi - lo, sent[lo]) for lo, hi, _ in s.cut[LAYER]])
                    # 同じ時刻区間の途中で踏んだり、巻き戻して消えたりした跡も映す。
                    if s.sent.get("marks", ()) != marks:
                        R._cube = None
                    s.prints.draw(R, marks, s.level)
                    s.sent["marks"] = marks
            if LAYER in R.mesh and (not live or s.sent.get("show") != (cm > 0)):
                R.show(LAYER, cm > 0)
                if s.prints is not None: s.prints.show(R, cm > 0)
                R._cube = None
                s.sent["show"] = cm > 0
        for p, soak, white, noise, coat in s.paint:
            if p.name not in R.mesh:
                continue
            if p.name not in s.cut:
                s.cut[p.name] = s.pieces(len(soak))
            data = R.mesh[p.name][1]
            if p.name not in s.colour or s.colour[p.name][0] is not data:
                s.colour[p.name] = data, data["c"][:, :3].copy()
                s.sent[p.name] = {}
            sent, full = s.sent[p.name], 12. if kind(p).startswith(TREES) else 4.       # 枝と葉は、積もるほど少しずつ白くなる
            for lo, hi, shift in s.cut[p.name]:
                a = min(1., s.step(cm / full, STEP_WHITE, shift)) if cm > 0 else 0.
                b = min(1., s.step(wet, STEP_WET, shift)) if wet > .004 else 0.
                if sent.get(lo, (0., 0.)) == (a, b):
                    continue
                C = s.colour[p.name][1][lo:hi] * (1 - b * soak[lo:hi, None])
                film = None if coat is None else b * coat[lo:hi]
                if a > 0:
                    k = (white[lo:hi] * ss(0, .010, s.cover(.04 * a, 1., noise[lo:hi])))[:, None] * min(1, 1.25 * a)
                    C = C * (1 - k) + WHITE * s.world.tint * k
                    if film is not None:
                        film = film * (1 - k[:, 0])         # 雪におおわれた所は光らない
                if film is not None:                        # 骨で動かない部品の空いた欄（重み）で渡す。足して 0 なので、骨の計算には入らない
                    data["w"][lo:hi, 0], data["w"][lo:hi, 1] = -film, film
                R.patch(p.name, lo, hi, C=C)
                sent[lo] = (a, b)


class Flakes:
    COUNT, WIDE, HIGH = 9000, 13., 10.

    def __init__(s, world):
        rng = np.random.default_rng(2511)
        k = s.COUNT
        s.at = rng.random((k, 3)) * [2 * s.WIDE, 2 * s.WIDE, s.HIGH]
        s.size = .0085 * rng.uniform(.55, 1.5, k)
        s.speed = rng.uniform(.75, 1.35, k)
        s.sway, s.phase = rng.uniform(.5, 1.5, (k, 2)), rng.uniform(0, 6.28, (k, 2))
        s.ball = np.array([[1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0], [0, 0, 1], [0, 0, -1]], float)
        T = np.array([[0, 2, 4], [2, 1, 4], [1, 3, 4], [3, 0, 4], [2, 0, 5], [1, 2, 5], [3, 1, 5], [0, 3, 5]])
        w = getattr(world, "wind", None) or {}
        a, v = np.radians(w.get("yaw", 0.)), float(w.get("speed", 0.)) * .5
        s.wind = np.array([-v * np.sin(a), v * np.cos(a)])
        solid = [p for p in world.parts if len(p.T) and not kind(p).startswith(BURIED + TREES + GROUND + FLAT)]
        s.roof = Cover._tree(solid)
        s.part = Part(FALL, np.zeros((k * 6, 3)), (T[None] + np.arange(k)[:, None, None] * 6).reshape(-1, 3),
                      [Material("flake", (1, 1, 1), "flat", vcol=True, ink=0, shadow=False)], col=np.tile(np.array([.97, .985, 1.]) * world.tint, (k * 6, 1)))

    def points(s, t, eye, forward):
        """カメラの前に来る粒の場所。世界に固定した升目のくり返しなので、時刻と場所だけで決まる"""
        f = np.array(forward[:2], float)
        c = np.array(eye[:2], float) + f / max(np.linalg.norm(f), 1e-6) * s.WIDE * .62
        P = s.at.copy()
        P[:, :2] += s.wind * t + .22 * np.sin(t * 1.1 * s.sway + s.phase)
        P[:, 2] -= s.speed * t
        low = np.array([*(c - s.WIDE), float(eye[2]) - s.HIGH * .42])
        return low + (P - low) % [2 * s.WIDE, 2 * s.WIDE, s.HIGH]

    def draw(s, R, t, strength, eye, forward):
        live = FALL in R.mesh
        n = int(round(s.COUNT * min(1., strength) ** .8))
        if not n:
            if live:
                R.show(FALL, False)
            return
        P = s.points(t, eye, forward)
        size = s.size.copy()
        size[n:] = 0
        near = np.linalg.norm(P - np.asarray(eye, float), axis=1)
        size *= ss(.9, 2.6, near)                            # レンズのすぐ前の粒は、角ばった大きい形に見えるので小さくする
        if s.roof is not None:                              # 屋根の下には降らない
            size[:n][np.isfinite(s.roof.ray(P[:n], [0, 0, 1.])[0])] = 0
        V = (P[:, None] + s.ball[None] * size[:, None, None]).reshape(-1, 3)
        if not live:
            R.add(s.part, V=V, recalc_normals=False, skip_weld=True)
        R.add(s.part, V=V, recalc_normals=False, skip_weld=True)
        R.show(FALL, True)
