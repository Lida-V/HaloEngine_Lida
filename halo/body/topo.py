# Copyright (c) 2026 Lida
"""素体の網目の設計図（点の並びと四角面だけ。位置は持たない）。

本人の左半分を名前つきの点で組み、右へ写してから1回細かくする（Catmull-Clark）。寸法を変えても番号は変わらない。
名前の意味:
  T 胴 (段, 列)      列 0=前の中央 5=脇 10=背の中央。段 0=脚の付け根の輪 8〜10=腕の穴 14=首の上端
  S 股の帯           A 腕 (段, 周)   周 0=前 3=上 6=後ろ 9=下（T字の腕）
  H 手  F 指 (指, 段, 周)   指 0=人差し 1=中 2=薬 3=小 4=親
  L 脚 (段, 周)      周 0=外 3=前 6=内 9=後ろ      J 足指 (指, 段, 周) 0=小 4=親
  D 頭 (段, 列)      列 0=前の中央 13=後ろの中央。段 0=顎の線 12=生え際の高さ
  B 顎の下  C 頭頂
頭は大きな形だけの格子（目・鼻・口・耳は halo-face が張る）。体と頭の境は首の途中の輪 ("T", 13, 列)。

面の流れは2種類（Net(kind)、寸法の flow で選ぶ）。頭・首・腕・手・足の並びは同じ:
  1 横の輪と縦の列だけの格子
  2 筋肉と曲がり方に沿わせた流れ。胸とお尻は、3×3マスを内へ2重に囲んだ輪（BLOCKS）。囲みの角（辺5本の点）は、胸骨の縁・わきの下・
    仙骨の横・大転子のくぼみに、内の角（辺3本の点）は丸みの途中に来る。脚の付け根は、曲げの線に沿う輪を2本足す（お尻の付け根の線も通る）。
    胴の横の輪は、下は鼠径の線・お腹はくびれ・上は肋骨の下の縁に沿わせる（高さは shape.py の表）
  段・周の番号に小数があるのは、1 の番号の間に足した物。("T", 7.5, 2) のような点は、段も列も補間した場所
"""
from functools import lru_cache
import numpy as np
from scipy.sparse import coo_matrix

ARM = 13          # 腕の輪の数（0=腕の穴、5・6・7=肘、12=手首）
LEG = 17          # 脚の輪の数（0=付け根、5・6・7=膝、12=足首、13〜16=足）
FINGER = 9        # 指の輪（0=指の股、3・4=第2関節、6・7=第1関節、8=指先）
NECK = 40         # 首の輪の点の数（細かくした後）
ROWS = {1: tuple(range(15)), 2: (0, 1, 2, 3, 4, 5, 6, 7, 7.25, 7.5, 7.75, 8, 9, 10, 11, 12, 13, 14)}      # 胴の段（下から）
RINGS = {1: tuple(range(LEG)), 2: (0, .5, 1, 1.5, *range(2, LEG))}      # 脚の輪（付け根から）
BLOCKS = {1: {}, 2: {"尻": ((1, 2, 3, 4), (6, 7, 8, 9)), "胸": ((7.25, 7.5, 7.75, 8), (1, 2, 3, 4))}}      # 輪で囲む所 {名前: (段4つ, 列4つ)}
INSET = (1., .74, .50)      # 囲みの大きさ（外の縁を 1 とする）。最後の輪の中は 3×3 マス


def arm(k, m):
    m %= 12
    if k: return ("A", k, m)
    return ("T", *{0: (9, 3), 1: (10, 3), 2: (10, 4), 3: (10, 5), 4: (10, 6), 5: (10, 7), 6: (9, 7), 7: (8, 7), 8: (8, 6), 9: (8, 5), 10: (8, 4), 11: (8, 3)}[m])


def leg(k, m):
    m %= 12
    if k: return ("L", k, m)
    return ("S", 1, m - 4) if 5 <= m <= 7 else ("T", 0, {0: 5, 1: 4, 2: 3, 3: 2, 4: 1, 8: 9, 9: 8, 10: 7, 11: 6}[m])


def hand(k, s, u):
    """手のひらの輪。s 0=甲 1=掌、u 0=親指側 → 5=小指側（k 3・4 は 0〜11）"""
    return ("A", 12, u if s == 0 else 11 - u) if k == 0 else ("H", k, s, u)


def finger(f, k, n):
    """n 0〜2=甲側、3〜5=腹側（輪になる順）"""
    s, a = (0, n) if n < 3 else (1, 5 - n)
    if k: return ("F", f, k, n)
    return hand(a, s, 0) if f == 4 else hand(4, s, 3 * f + a)


def toe(i, k, n):
    s, a = (0, n) if n < 2 else (1, 3 - n)
    return ("J", i, k, n) if k else ("H", 9, s, 2 * i + a)


def head(r, c): return ("T", 14, c - 3) if r == 0 and c >= 10 else ("D", r, c)
def under(j, c): return head(0, c) if j == 0 else head(0, 7 + j) if c == 7 else ("T", 14, c) if j == 3 else ("B", j, c)
def crown(i, j): return head(12, j) if i == 0 else head(12, 3 + i) if j == 3 else head(12, 13 - j) if i == 7 else ("C", i, j)


def inset(rows, cols, k, i, j):
    """囲み (段4つ, 列4つ) の k 番目の輪の、升目 (i, j) の点の名前。内の輪ほど丸い"""
    if INSET[k] == 1.: return ("T", rows[i], cols[j])
    u = np.array([-1, -1 / 3, 1 / 3, 1]); v = np.array([u[i], u[j]]); r = np.hypot(*v); round_ = .85 * (1 - INSET[k]) / (1 - INSET[-1]); v = v * INSET[k] * ((1 - round_) + round_ * 1.12 * np.abs(v).max() / r)
    return ("T", round(float(np.interp(v[0], u, rows)), 4), round(float(np.interp(v[1], u, cols)), 4))


class Net:
    """level 0 の点の名前・面と、細かくした後の対応を持つ"""
    def __init__(s, kind=1):
        s.kind, s.name, s.at, F, G = kind, [], {}, [], []; rows, legs, blocks = ROWS[kind], RINGS[kind], BLOCKS[kind]

        def q(g, *k):
            for a in k:
                if a not in s.at: s.at[a] = len(s.name); s.name.append(a)
            F.append([s.at[a] for a in k]); G.append(g)

        def grid(g, f, R, C, skip=lambda r, c: False):
            for r in range(R):
                for c in range(C):
                    if not skip(r, c): q(g(r, c) if callable(g) else g, f(r, c), f(r, c + 1), f(r + 1, c + 1), f(r + 1, c))
        # 胴・股・腕・脚
        inside = lambda r, c: any(R[0] <= rows[r] < R[-1] and C[0] <= c < C[-1] for R, C in blocks.values())
        grid(lambda r, c: "neck" if rows[r] == 13 else "torso_f" if c < 5 else "torso_b", lambda r, c: ("T", rows[r], c), len(rows) - 1, 10, lambda r, c: rows[r] in (8, 9) and 3 <= c < 7 or inside(r, c))
        for R, C in blocks.values():
            g = "torso_f" if C[0] < 5 else "torso_b"; e = [(0, a) for a in range(3)] + [(a, 3) for a in range(3)] + [(3, a) for a in (3, 2, 1)] + [(a, 0) for a in (3, 2, 1)]; at = lambda k, ij: inset(R, C, k, *ij)
            for k in range(len(INSET) - 1):
                for a in range(12): q(g, at(k, e[a]), at(k, e[(a + 1) % 12]), at(k + 1, e[(a + 1) % 12]), at(k + 1, e[a]))
            grid(g, lambda i, j: at(len(INSET) - 1, (i, j)), 3, 3)
        st = lambda j, i: ("T", 0, 10 - j if i == 4 else j) if i in (0, 4) else ("S", j, i)
        for i in range(4): q("torso_b", st(0, i), st(1, i), st(1, i + 1), st(0, i + 1))
        grid(lambda r, m: "arm_t" if m < 6 else "arm_b", arm, ARM - 1, 12)
        grid(lambda r, m: ("leg_f" if m < 6 else "leg_b") if legs[r] < 12 else "foot_t" if m < 6 else "foot_b", lambda r, m: leg(legs[r], m), len(legs) - 1, 12)
        # 手のひら：5列 → 11列。3本に分ける所の極は手の甲・掌の平らな所
        for sd in (0, 1):
            g = ("hand_t", "hand_b")[sd]; grid(g, lambda k, u: hand(k, sd, u), 2, 5); s._fan(q, g, lambda u: hand(2, sd, u), lambda t: hand(3, sd, t), lambda c, a: ("HQ", 3, sd, c, a), (1, 3, 3, 3, 1)); grid(g, lambda k, t: hand(3 + k, sd, t), 1, 11)
        for k, a, b in ((0, 5, 5), (1, 5, 5), (2, 5, 11), (3, 11, 11)): q("hand_b", hand(k, 0, a), hand(k + 1, 0, b), hand(k + 1, 1, b), hand(k, 1, a))
        for k in (2, 3): q("hand_b", hand(k, 0, 0), hand(k + 1, 0, 0), hand(k + 1, 1, 0), hand(k, 1, 0))
        for f in range(3): q("hand_b", hand(4, 0, 3 * f + 2), hand(4, 0, 3 * f + 3), hand(4, 1, 3 * f + 3), hand(4, 1, 3 * f + 2))
        for f in range(5):
            for k in range(FINGER - 1):
                for n in range(6): q("hand_t" if n < 2 else f"finger{f}", *(finger(f, *a) for a in ((k, n), (k, (n + 1) % 6), (k + 1, (n + 1) % 6), (k + 1, n))))
            for a in (0, 1): q(f"finger{f}", *(finger(f, FINGER - 1, n) for n in (a, a + 1, 4 - a, 5 - a)))
        # 足：5列 → 9列
        foot = lambda sd, u: leg(16, u if sd == 0 else 11 - u); tb = lambda sd, t: ("H", 9, sd, t)
        for sd in (0, 1): s._fan(q, ("foot_t", "foot_b")[sd], lambda u: foot(sd, u), lambda t: tb(sd, t), lambda c, a: ("HQ", 9, sd, c, a), (1, 3, 1, 3, 1))
        q("foot_b", foot(0, 0), tb(0, 0), tb(1, 0), foot(1, 0)); q("foot_b", foot(0, 5), tb(0, 9), tb(1, 9), foot(1, 5))
        for i in range(4): q("foot_b", tb(0, 2 * i + 1), tb(0, 2 * i + 2), tb(1, 2 * i + 2), tb(1, 2 * i + 1))
        for i in range(5):
            for k in range(3):
                for n in range(4): q("foot_t" if n == 0 else f"toe{i}", toe(i, k, n), toe(i, k, (n + 1) % 4), toe(i, k + 1, (n + 1) % 4), toe(i, k + 1, n))
            q(f"toe{i}", *(toe(i, 3, n) for n in range(4)))
        # 頭：穴の無い格子
        grid("head", head, 12, 13); grid("head", under, 3, 7); grid("head", crown, 7, 3)
        s.nh = len(s.name); s.seam = np.array([s._mid(k) for k in s.name])
        # 右へ写す
        m0 = np.arange(s.nh); m0[~s.seam] = s.nh + np.arange((~s.seam).sum()); s.mirror0 = np.concatenate([m0, np.flatnonzero(~s.seam)]); s.n0 = s.nh + (~s.seam).sum(); F = np.array(F); s.F0 = s._orient(np.concatenate([F, m0[F][:, ::-1]])); s.group0 = np.array(G + G); s.side0 = np.repeat([0, 1], len(F)); s._refine()

    @staticmethod
    def _mid(k):
        t = k[0]; return (t == "T" and k[2] in (0, 10)) or (t == "S" and k[1] == 0) or (t == "D" and k[2] in (0, 13)) or (t == "B" and k[2] == 0) or (t == "C" and k[2] == 0)

    @staticmethod
    def _fan(q, g, a, b, x, w):
        """1列を3列に分ける（辺3本の点2つと辺5本の点2つ）"""
        t = 0
        for c, n in enumerate(w):
            if n == 1: q(g, a(c), a(c + 1), b(t + 1), b(t))
            else: q(g, a(c), a(c + 1), x(c, 1), x(c, 0)); q(g, a(c), x(c, 0), b(t + 1), b(t)); q(g, x(c, 0), x(c, 1), b(t + 2), b(t + 1)); q(g, a(c + 1), b(t + 3), b(t + 2), x(c, 1))
            t += n

    @staticmethod
    def _orient(F):
        """隣どうしの辺の向きが逆になるように面の向きをそろえる"""
        E = {}
        for i, f in enumerate(F):
            for a in range(4): E.setdefault(frozenset((f[a], f[(a + 1) % 4])), []).append(i)
        F = F.copy(); done = np.zeros(len(F), bool); done[0] = True; st = [0]
        while st:
            i = st.pop(); f = F[i]
            for a in range(4):
                u, v = f[a], f[(a + 1) % 4]
                for j in E[frozenset((u, v))]:
                    if done[j]: continue
                    g = list(F[j]); p = g.index(u)
                    if g[(p + 1) % 4] == v: F[j] = F[j][::-1]
                    done[j] = True; st.append(j)
        if not done.all(): raise RuntimeError("素体の網目が1つにつながっていません")
        return F

    def _refine(s):
        F, n = s.F0, s.n0; E = np.sort(np.stack([F, np.roll(F, -1, 1)], -1).reshape(-1, 2), 1); U, inv, cnt = np.unique(E, axis=0, return_inverse=True, return_counts=True); s.E0, s.edge_use = U, cnt; inv = inv.reshape(-1, 4); ne, nf = len(U), len(F); I, J, X = [], [], []
        def put(i, j, x): i, j, x = np.broadcast_arrays(i, j, x); I.append(i.ravel()); J.append(j.ravel()); X.append(x.ravel().astype(float))
        val = np.bincount(U.ravel(), minlength=n); s.valence0 = val; fi = np.arange(nf)[:, None]
        put(np.arange(n), np.arange(n), (val - 3) / val)                              # 点
        for a, b in ((0, 1), (1, 0)): put(U[:, a], U[:, a], 1 / val[U[:, a]] ** 2); put(U[:, a], U[:, b], 1 / val[U[:, a]] ** 2)
        for a in range(4): put(F[:, a:a + 1], F, .25 / val[F[:, a:a + 1]] ** 2)
        for a in (0, 1): put(n + np.arange(ne), U[:, a], .25)                          # 辺
        for a in range(4): put(n + inv[:, a:a + 1], F, 1 / 16)
        put(n + ne + fi, F, .25)                                                       # 面
        s.S = coo_matrix((np.concatenate(X), (np.concatenate(I), np.concatenate(J))), (n + ne + nf, n)).tocsr(); s.n = n + ne + nf
        s.F = np.stack([F, n + inv, np.broadcast_to(n + ne + fi, F.shape), n + np.roll(inv, 1, 1)], -1).reshape(-1, 4); s.group, s.side = np.repeat(s.group0, 4), np.repeat(s.side0, 4)
        mE = np.sort(s.mirror0[U], 1); key = lambda e: e[:, 0].astype(np.int64) * n + e[:, 1]; me = np.searchsorted(key(U), key(mE)); s.mirror = np.concatenate([s.mirror0, n + me, n + ne + np.roll(np.arange(nf), nf // 2)])
        G = np.stack([s.F, np.roll(s.F, -1, 1)], -1).reshape(-1, 2); s.E, c = np.unique(np.sort(G, 1), axis=0, return_counts=True); s.valence = np.bincount(s.E.ravel(), minlength=s.n)
        # 名前つきの場所（細かくした後の点の番号）
        s._cell = {frozenset(map(int, f)): n + ne + i for i, f in enumerate(F)}
        s._edge = {(int(a), int(b)): n + i for i, (a, b) in enumerate(U)}

    def i(s, k, side="L"): v = s.at[k]; return int(v if side == "L" else s.mirror0[v])
    def loop(s, keys, side="L", closed=True):
        """level 0 の点の列 → 細かくした後の点の列（間の辺の点も入る）"""
        a = [s.i(k, side) for k in keys]; o = []
        for x, y in zip(a, a[1:] + a[:1] if closed else a[1:]): o += [x, s._edge[min(x, y), max(x, y)]]
        return np.array(o if closed else o + [a[-1]])
    def neck(s):
        """首の輪 40点。始まりは前の中央、本人の左 → 後ろの中央（20番目）→ 右へ回る"""
        k = [("T", 13, c) for c in range(11)]; return np.concatenate([s.loop(k, "L", False), s.loop(k, "R", False)[-2:0:-1]])
    def split(s):
        """(体の点の番号, 体の面の印)。体の点は並び順を保って詰めるので、頭の作りを変えても体の番号は変わらない"""
        m = ~np.isin(s.group, ("neck", "head")); return np.unique(s.F[m]), m


@lru_cache(2)
def net(kind=1): return Net(kind)
