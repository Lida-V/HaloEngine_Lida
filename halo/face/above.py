# Copyright (c) 2026 Lida
"""上から斜めに見たときの奥の頬を解く：正面の高さ（上下 0 度）から見た輪郭と同じ形が、上から見ても残るようにする。
上から見ると、カメラに近い口とあごは画面の下へ、遠い奥の頬は上へずれる。口の高さの輪郭があごの細い所に当たるので、頬がこけ、口の端が輪郭に付く。
瞳〜あご先の高さの割合ごとに、奥の輪郭があご先からどれだけ外にあるかを、上下 0 度と 8・14・22 度で比べ、頬の表（makeup.high_side の "cheek"）を最小二乗で求める。
    solve(b, q) → 頬の表 [[高さ, 外へ mm, 下へ mm], …]。b は顔の作り（style.Body と同じ読み書き）で、斜めの補正（AFXF_Design…）まで入っていること
    gap(b, …)   → 上下 0 度との差 mm、dent(b, …) → 輪郭のへこみ mm（試験と報告に使う）。解くときも、へこみが出ない形を選ぶ"""
import numpy as np
from ..film.view import mouth, weights

KEY = "AFXF_HighOblique25_L"; AT = np.array([.25, .36, .48, .62, .74, .84, .93]); HIGH = np.linspace(.12, .95, 26)
VIEWS = [(y, p) for y in (30, 38, 46) for p in (8, 14, 22)]
MOST = np.array([2, 8, 12, 12, 8, 6, 5, 1.5, 8, 14, 13, 6, 3, 1.5], float)      # 動かしてよい量 mm（外へ・下へ）。瞳とあご先の近くは、目の形と、あご先の横に段を作らないよう小さくする
START = MOST * .4; WAVE = 6.      # WAVE 輪郭がへこむことへの重み


class Side:
    """奥の輪郭を読む。左右対称の顔として、本人の左から見た向きだけを使う"""
    def __init__(s, b):
        L = b.info["landmarks"]; s.b = b; s.f = b.face; s.V = b.V(s.f).astype(float); s.eye, s.chin = np.asarray(L["eye"], float) * [1, 0, 1], np.asarray(L["chin"], float); s.tip = int(np.argmin(np.linalg.norm(s.V - s.chin, axis=1))); T = b.T(s.f); u = s.eye[2] - s.chin[2]
        on = np.zeros(len(s.V), bool); on[np.unique(T)] = 1; X = s.V - s.chin; on &= (X[:, 2] > -.13 * u) & (s.V[:, 2] < s.eye[2] + .13 * u) & (X[:, 0] > -.8 * u) & (X[:, 1] < .15 * u) & (X[:, 1] > -u); E = np.concatenate([T[:, [0, 1]], T[:, [1, 2]], T[:, [2, 0]]]); s.E = np.unique(np.sort(E[on[E].all(1)], 1), axis=0)

    def cam(s, V, y, p): a, q = np.radians([y, p]); return (V[:, 0] * np.sin(a) - V[:, 1] * np.cos(a)) * 1e3, (V[:, 2] * np.cos(q) - (V[:, 0] * np.cos(a) + V[:, 1] * np.sin(a)) * np.sin(q)) * 1e3

    def line(s, V, y, p, HIGH=HIGH):
        """高さの割合 HIGH ごとの、あご先から奥の輪郭までの幅 mm"""
        u, h = s.cam(V, y, p); top = s.cam(s.eye[None], y, p)[1][0]; t = (top - h) / (top - h[s.tip]); A, B = s.E.T; R = []
        for x in HIGH: m = (t[A] - x) * (t[B] - x) <= 0; k = np.clip((x - t[A[m]]) / (t[B[m]] - t[A[m]] + 1e-9), 0, 1); R.append((u[A[m]] * (1 - k) + u[B[m]] * k).max())
        return np.array(R) - u[s.tip]

    def shape(s, face, y, p):
        """表情 {項目: 量} の顔を、向きの補正まで入れて → (点, この補正の重み)"""
        sm = (face.get("mouthSmileLeft", 0) + face.get("mouthSmileRight", 0)) / 2; w = {k: float(v[0]) for k, v in weights(y, p, sm, lips=mouth(face)).items() if abs(v[0]) > 1e-6}; h = w.pop(KEY, 0.); have = set(s.b.keys(s.f)); return s.V + sum((x * s.b.key(s.f, k) for q in (face, w) for k, x in q.items() if k in have), 0 * s.V), h


FACES = {}, {"mouthSmileLeft": 1.5, "mouthSmileRight": 1.5, "jawOpen": .5}      # 通常と、口を開けた大きい笑顔


def gap(b, key=None, views=VIEWS, faces=FACES):
    """→ [(顔の番号, 向き, 上下, 高さ HIGH ごとの差 mm)]。− は痩せている。key: 補正の差（無ければ、顔が持っている物）"""
    s = Side(b); K = b.key(s.f, KEY) if key is None and KEY in b.keys(s.f) else key; R = []
    for i, face in enumerate(faces):
        for y, p in views: (V, h), g = s.shape(face, y, p), s.line(s.shape(face, y, 0)[0], y, 0); R.append((i, y, p, s.line(V if K is None else V + h * K, y, p) - g))
    return R


def dent(b, key=None, views=((20, 0), (30, 0), (36, 0), (45, 0), (30, 6), (36, 6), (30, 14), (36, 14), (45, 14)), faces=FACES):
    """ほおからあご先までの奥の輪郭のへこみ → [(顔の番号, 向き, 上下, へこみ mm, その高さ)]。外側へ張った線（凸包）からの引っ込みのいちばん深い所。あごの線が途中でうねると大きくなる"""
    s = Side(b); K = b.key(s.f, KEY) if key is None and KEY in b.keys(s.f) else key; t = np.linspace(.40, .96, 57); R = []
    for i, face in enumerate(faces):
        for y, p in views:
            V, h = s.shape(face, y, p); u = s.line(V if K is None else V + h * K, y, p, t); H = [0]
            for j in range(1, len(t)):
                while len(H) > 1 and (u[H[-1]] - u[H[-2]]) * (t[j] - t[H[-2]]) <= (u[j] - u[H[-2]]) * (t[H[-1]] - t[H[-2]]): H.pop()
                H.append(j)
            g = np.interp(t, t[H], u[H]) - u; k = int(g.argmax()); R.append((i, y, p, float(g[k]), float(t[k])))
    return R


def solve(b, q, rounds=12):
    from scipy.optimize import least_squares
    from .makeup import cheek_shift
    s = Side(b); C = [(*s.shape(face, y, p), s.line(s.shape(face, y, 0)[0], y, 0), y, p) for face in FACES for y, p in VIEWS]; n = len(AT); hold = np.interp(HIGH, [.12, .2, .85, .95], [.3, 1, 1, .5]); table = lambda x: np.c_[AT, x[:n], x[n:]]; move = cheek_shift(b, q, -1)
    def miss(x): K = move(table(x)); M = [s.line(V + h * K, y, p) for V, h, _, y, p in C]; wave = [WAVE * np.maximum(np.diff(m[8:], 2), 0) for m in M]; return np.r_[np.concatenate([(m - c[2]) * hold for m, c in zip(M, C)]), np.concatenate(wave), .12 * x, .6 * np.diff(np.r_[0, x[:n], 0], 2), .5 * np.diff(np.r_[0, x[n:], 0], 2)]
    r = least_squares(miss, START, bounds=(np.full(2 * n, -1.), MOST), diff_step=.05, max_nfev=rounds); return [[round(float(v), 2) for v in l] for l in table(r.x)]
