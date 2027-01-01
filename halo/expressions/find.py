# Copyright (c) 2026 Lida
"""表情を動かしたときの崩れを探す。表情ごとに、真顔には無かった物を拾い、部品の組と場所ごとにまとめる。

    沈み        眉・まつ毛・口の線・つやなど、面に載せた物が、下の面の中へ入って見えなくなる
    浮き        載せた物が、下の面から離れる
    はみ出し    まぶたの影が、目玉ではなく、肌やまつ毛の上に出る
    突き抜け    目玉が、まぶたの肌やまつ毛より前へ出る
    閉じ残り    目を閉じ切ったのに、まぶたの間に目玉が見える
    食い込み    肌どうし・歯・舌・服が、肌と新しく交わる
    裏返り・伸び  肌の面が裏返る、大きく引き伸ばされる

    look = Look(base); events = look.scan()      # 悪い順。各件に、部品・相手・場所・表情・面の番号
試す表情は、場面と操作画面が実際に使う組み合わせ（film/face.py の solve を通した値）と、書き出し先が1つずつ動かす単独の項目。
顔の補正（カメラの向きで変わる AFXF_…）を持つ顔は、斜め・横・上下から見た表情も試し、その向きから見える崩れだけを数える。
顔のまわりだけを切り出して調べる。髪は数えない（動きの計算と髪の道具が受け持つ）。"""
import copy
import os
import pickle
import subprocess
import sys
import tempfile
from itertools import product
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from ..bends.find import Later, Look as Bent, Pool as Workers, Rest, wanted
from ..core.geom import ROOT, Tree, unit
from ..core.roles import overlay
from ..film import dims, face as film, view
from ..quality import pose as Q, source
from ..quality.cross import sphere
from ..quality.limits import merge as limits
from ..quality.topo import Topo, clusters
from .mend import BALL, OUTER, STICKER, kind, roles

LONG, MORE = 2.5, 1.5       # 伸び：もとの何倍を超え、かつ何 mm を超えて伸びた辺を拾うか【仮】
NEAR = .003                 # 沈み・突き抜け：手前の面との差がこの距離 m までなら沈んだとみなす（もっと遠ければ、まぶたなどに隠れただけ）
FLOAT = .0005, .0010        # 浮き：真顔でこの距離 m までの物が、これより離れたら浮いたとみなす【仮】
PX = .0005                  # 目を調べる光線の間隔 m
SMALL = {"沈み": .5, "浮き": 1., "はみ出し": .5, "突き抜け": .5, "閉じ残り": .5, "食い込み": 1., "裏返り": 1., "伸び": 1.5}      # これ未満の件は拾わない【仮】
RANK = {"沈み": 2., "浮き": .5, "はみ出し": 3., "突き抜け": 3., "閉じ残り": 4., "食い込み": 1., "裏返り": 2., "伸び": 1.}        # 種類どうしを比べるときの重み【仮】
UNIT = {"沈み": "mm²", "浮き": "mm²", "はみ出し": "mm²", "突き抜け": "mm²", "閉じ残り": "mm²", "食い込み": "mm", "裏返り": "面", "伸び": "mm"}
MOUTH = {"teeth", "tongue"}      # 材質の役割：口の中の物
FOUR = np.array([[1 / 3, 1 / 3, 1 / 3], [2 / 3, 1 / 6, 1 / 6], [1 / 6, 2 / 3, 1 / 6], [1 / 6, 1 / 6, 2 / 3]])      # 1つの面を測る4点
WHOLE = ("突き抜け", "閉じ残り")      # 光線で数え、いつも目の全体を調べ直す物
MARGIN = .04                # 表情で動く所から、切り出す範囲までの余白 m
WORDS = dict(smile="笑顔", joy="大笑い", angry="怒り", sad="悲しみ", surprised="驚き", shy="照れ", blink="まばたき", wink_l="左目のウインク", wink_r="右目のウインク", a="あ", i="い", u="う", e="え", o="お")
MOODS, VOWELS = ("smile", "angry", "sad", "surprised", "shy"), "aiueo"
GAZE = {"左を見る": (1, 0), "右を見る": (-1, 0), "上を見る": (0, 1), "下を見る": (0, -1), "左上を見る": (1, 1), "右上を見る": (-1, 1), "左下を見る": (1, -1), "右下を見る": (-1, -1)}      # 本人の左右
VIEWS = {"左45度から": (45, 0), "右45度から": (-45, 0), "左の真横から": (90, 0), "右の真横から": (-90, 0), "上から": (0, 25), "下から": (0, -25)}
AWAY = ("Pose.", "AFXF_")   # 表情ではないキーの頭


def names(b): """素体が持つ、表情の項目"""; return [k for k in b.face.keys if not k.startswith(AWAY)]


def toward(yaw, pitch): y, p = np.radians(yaw), np.radians(pitch); return np.array([np.cos(y) * np.cos(p), np.sin(y) * np.cos(p), np.sin(p)])


class Pair(Q.Pose):
    """2つの項目を組にした表情"""
    def __init__(s, group, text, keys): super().__init__(group, 100, {}, keys=keys, unit="%"); s.text = text
    name = property(lambda s: s.text)


def moods(b, singles=True, angles=False):
    """試す表情の一覧 [Pose]。keys に項目の値、view に見る向き（決まっていなければ None）"""
    have, out = set(names(b)), []; m = dims.marks(b); every = have | {k for k in b.face.keys if k.startswith("AFXF_")}
    def add(group, t, mix, look=None, view_=None):
        w = {k: float(np.ravel(v)[0]) for k, v in film.solve(mix, look, m).items()}
        if view_: w |= {k: float(v[0]) for k, v in view.shown(*view_, w, view_).items()}
        w = {k: v for k, v in w.items() if k in every and abs(v) > 1e-4}
        if w: p = Q.Pose(group, t, {}, keys=w, unit="%"); p.view = toward(*view_) if view_ else None; out.append(p)
    def gaze(yaw, up): return {k: 1. for k in (("eyeLookOutLeft", "eyeLookInRight") if yaw > 0 else ("eyeLookInLeft", "eyeLookOutRight") if yaw < 0 else ()) + (("eyeLookUpLeft", "eyeLookUpRight") if up > 0 else ("eyeLookDownLeft", "eyeLookDownRight") if up < 0 else ())}
    for n, w in WORDS.items(): [add(w, t, {n: t / 100}) for t in (25, 50, 75, 100)]
    for n in MOODS:
        for v in VOWELS: add(f"{WORDS[n]}で「{WORDS[v]}」", 100, {n: 1, v: 1})
        for t in (50, 100): add(f"{WORDS[n]}でまばたき", t, {n: 1, "blink": t / 100})
    for w, d in GAZE.items():
        add(w, 100, {}, gaze(*d)); [add(f"{w}・まばたき", t, {"blink": t / 100}, gaze(*d)) for t in (50, 100)]
        if 0 in d: [add(f"{w}・{WORDS[n]}", 100, {n: 1}, gaze(*d)) for n in ("smile", "angry", "sad", "shy")]
    look = source.rule(b); pairs = Q.helper_keys({n: SimpleNamespace(part=p) for n, p in b.parts.items()}, look, names(b))      # あごを開いたまま唇を閉じる、のように、組にしたときだけ補助の補正（AFXF_Seal など）が効く表情
    for q in dict.fromkeys(q for L in pairs.values() for q in L if len(q) > 1):
        for v in product((.5, 1.), repeat=len(q)):
            w = {k: float(np.ravel(x)[0]) for k, x in look(dict(zip(q, v))).items()}; w = {k: x for k, x in w.items() if k in every and abs(x) > 1e-4}; p = Pair("＋".join(q), "・".join(f"{k} {x * 100:.0f}%" for k, x in zip(q, v)), w); p.view = None; out.append(p)
    if angles and any(k.startswith("AFXF_Design") for k in every):
        for w, d in VIEWS.items():
            for n in (None, "smile", "joy", "angry", "sad", "surprised", "blink", "a", "o"): add(f"{w}・{WORDS[n] if n else '真顔'}", 100, {n: 1} if n else {}, view_=d)
    if singles:
        for k in names(b):
            for t in (50, 100): p = Q.Pose(k, t, {}, keys={k: t / 100}, unit="%"); p.view = None; out.append(p)
    return out


def crop(p, keep):
    """面 keep だけの部品。もとの点の番号は .at"""
    F = p.T[keep]; u, T = np.unique(F, return_inverse=True); o = copy.copy(p); o.at, o.V, o.T, o.mat = u, p.V[u], T.reshape(-1, 3), None if p.mat is None else p.mat[keep]
    for k in ("uv", "col", "ink", "ridge", "weld", "N", "Nk", "solid_xyz"):
        v = getattr(p, k, None)
        if v is not None and len(v) == len(p.V): setattr(o, k, np.asarray(v)[u])
    o.keys = {k: np.asarray(v, float)[u] for k, v in p.keys.items() if not k.startswith("Pose.")}; o.W, o.nkeys, o.quads, o.wind = {k: np.asarray(v)[u] for k, v in p.W.items()}, {}, None, None; return o


class Head:
    """直す操作が使う、顔のまわりだけの人物"""
    def __init__(s, parts, name): s.parts, s.name, s.helpers = parts, name, ()
    face = property(lambda s: s.parts[s.name])


def cut(b):
    """表情で動く所のまわりだけを切り出す → Head"""
    f, K = b.face, names(b)
    if not K: raise ValueError("表情の項目がありません")
    m = np.zeros(len(f.V), bool)
    for k in K: m |= np.abs(np.asarray(f.keys[k])).max(1) > 3e-4
    lo, hi = f.V[m].min(0) - MARGIN, f.V[m].max(0) + MARGIN; out = {}
    for n, p in wanted(b).items():
        a = p.V[p.T]; k = ((a.min(1) <= hi) & (a.max(1) >= lo)).all(1)
        if k.any(): out[n] = crop(p, k)
    return Head(out, f.name)


class Look(Bent):
    """1人の顔を、表情ごとに調べる"""
    def __init__(s, b, lim=None):
        s.whole, s.b = b, cut(b); s.face, s.marks = s.b.name, dims.marks(b); s.tp = {n: Topo(p) for n, p in s.b.parts.items()}; s.lim = limits(lim); s.last, s.found = [], []
        for t in s.tp.values(): t.laid, t.first = overlay(t.part) is not None, np.unique(t.g, return_index=True)[1]
        s.soft = {n: np.zeros(len(t.G), bool) for n, t in s.tp.items()}; s.rest = Rest(dict(s.tp)); s._eyes(); s._places(); s._stickers()

    def with_parts(s, parts):
        """表情だけを差し替えた写し。形は変わらないので、つながりは使い回す"""
        o = copy.copy(s); o.tp = dict(s.tp); o.b = Head(s.b.parts | parts, s.b.name)
        for n, p in parts.items(): o.tp[n] = copy.copy(s.tp[n]); o.tp[n].part = p
        return o

    def poses(s, groups=None, also=None, angles=False): return [p for p in moods(s.whole, angles=angles) if groups is None or p.group in groups]

    def shape(s, pose, only=None):
        """部品 → 動いた点（1つだけの組。bends の Look とそろえる）"""
        return ({n: s.at(n, pose.keys) for n in s.tp if only is None or n in only},)

    def at(s, n, w): p = s.tp[n].part; return p.V + sum((p.keys[k] * v for k, v in w.items() if k in p.keys), 0.)

    # ---- 真顔で決まる物 ----
    def _eyes(s):
        """部品の種類分けと、左右の目玉。balls 目玉（膜と光も）、cards 面に載せた物、layer 肌のすぐ下に沈めてある物（照れの赤み）"""
        K = {n: roles(t.part) for n, t in s.tp.items()}; s.balls = {n for n, k in K.items() if k & BALL}; s.eyes = {}; s.film = {n for n, k in K.items() if k == {"cornea"}}
        for side in "LR":
            L = sorted(n for n in s.balls if n.endswith("." + side) and n not in s.film)
            if L: V = np.concatenate([s.tp[n].part.V[np.unique(s.tp[n].part.T)] for n in L]); s.eyes[side] = L, (V.min(0) + V.max(0)) / 2, np.ptp(V, axis=0) / 2
        light = {n: side for n, k in K.items() if k == {"glint"} for side, (_, c, r) in s.eyes.items() if np.linalg.norm(s.tp[n].part.V.mean(0) - c) < 1.3 * r.max()}; s.balls |= set(light)      # 目の光は、目玉と一緒に見る
        for n, side in light.items(): s.eyes[side][0].append(n)
        s.cards = {n for n, k in K.items() if k <= STICKER and n not in light}; s.mouth = {n for n, k in K.items() if k <= MOUTH}; s.layer = {n for n, k in K.items() if s.tp[n].laid and n not in s.cards}
        f = s.tp[s.face].part; s.outer = np.isin(f.mat, [i for i, m in enumerate(f.mats) if kind(m) in OUTER])

    def _places(s):
        """面ごとの、顔のどこか"""
        q = s.marks; e, n, c = q.eyes, q.nose, np.asarray(s.whole.landmarks["chin"], float); h = e[2] - c[2]; m = np.asarray(s.whole.landmarks.get("mouth", [0, 0, c[2] + .37 * h]), float); y = abs(s.eyes["L"][1][1]) if "L" in s.eyes else .47 * h
        s.spots = [(w, a, b) for w, a, b in (("鼻", 0, n[2]), ("口", 0, m[2]), ("あご", 0, c[2]), ("首", 0, c[2] - .3 * h), ("額", 0, e[2] + .8 * h))] + [(w, g * a, b) for g in (1, -1) for w, a, b in (("目", y, e[2]), ("目", .6 * y, e[2]), ("目", 1.4 * y, e[2]), ("眉", y, e[2] + .27 * h), ("眉", .6 * y, e[2] + .27 * h), ("眉", 1.4 * y, e[2] + .27 * h), ("口", .4 * y, m[2]), ("頬", 1.1 * y, (n[2] + m[2]) / 2), ("あご", y, c[2] + .15 * h))]
        A = np.array([x[1:] for x in s.spots]); s.zone = {k: ((t.C[:, None, 1:] - A) ** 2).sum(2).argmin(1) for k, t in s.tp.items()}

    def _stickers(s):
        """面に載せた物 → (下の部品, 面ごと・向きごとの、真顔で見えるか, 真顔で下の面から離れている距離)"""
        s.dirs = np.array([toward(*d) for d in ((0, 0), (30, 0), (-30, 0), (60, 0), (-60, 0), (0, 20), (0, -20))]); V = {n: t.part.V for n, t in s.tp.items()}; s.on = {}; every = [n for n in s.tp if n == s.face or n in s.balls and n not in s.film and "glint" not in roles(s.tp[n].part)]
        for n in sorted(s.cards):
            t = s.tp[n]; base = [m for m in every if m != s.face or "lid_shade" not in roles(t.part)]; o, tree = s.join(base, V); C = np.repeat(t.C[:, None], len(s.dirs), 1); D = np.broadcast_to(s.dirs, C.shape); up = tree.ray(C + D * 1e-7, D, 1.)[0]; down, f = tree.ray(C + D * 1e-7, -D, 2 * NEAR); clear = ~np.isfinite(up); under = clear & np.isfinite(down)
            if not under.any(): continue
            k = np.bincount(o.owner[f[under]], minlength=len(base)); L = [base[i] for i in np.flatnonzero(k > .05 * k.sum())]; s.on[n] = L, clear, np.linalg.norm(s.join(L, V)[1].near(t.C)[0] - t.C, axis=1)
        s.sky = sphere(48); s.sky = np.concatenate([s.sky, s.sky * [1, -1, 1]]); s.sky = s.sky[(s.sky[:, 0] > .1) & (s.sky[:, 2] > -.7)]      # 外から見えるかを調べる向き。切り出した顔は後ろが開いているので、前の側だけ
        s.rest_over = {}; still = Later(lambda L: s.join(L, V))
        for n in s.on:
            if "lid_shade" in roles(s.tp[n].part) and (r := s._over(n, V, None, still, np.ones(len(s.tp[n].C)), s.tp[n].C)): m = np.zeros(len(s.tp[n].C), bool); m[r[0]["i"]] = True; s.rest_over[n] = m
        s.poke = {k: s._through(k, V, None)[0] for k in s.eyes}

    def join(s, L, V):
        """部品 L を1つの光線用の木にする → (面の持ち主, 木)"""
        o = SimpleNamespace(names=L); c = np.cumsum([0] + [len(V[n]) for n in L]); T = [s.tp[n].part.T for n in L]; o.owner = np.repeat(np.arange(len(L)), [len(t) for t in T]); o.first = np.cumsum([0] + [len(t) for t in T]); o.V, o.T = np.concatenate([V[n] for n in L]), np.concatenate([t + a for t, a in zip(T, c)]); return o, Tree(o.V, o.T)

    # ---- 1つの表情 ----
    def one(s, pose, focus=None, held=None, only=None):
        """1つの表情 → 見つけた物の列。引数は bends.find.Look.one と同じ"""
        tp = s.tp; V = s.shape(pose, None if held is None else focus)[0]; V = V if held is None else {n: V.get(n, held.get(n)) for n in tp}; out, tree = [], Q.Lazy(tp, V); far = getattr(pose, "view", None); joined = Later(lambda L: s.join(L, V))
        mv = Later(lambda n: np.abs(V[n] - tp[n].part.V).max(1) > 1e-7); lab = Later(lambda n: np.where(mv[n][tp[n].part.T].any(1), -1, 0)); live = Later(lambda n: focus is None or n in focus)
        def shown(X, N):
            """外から（見る向きが決まっていれば、その向きから）見えるか"""
            if not len(X): return np.zeros(0, bool)
            N = unit(N); O = X + N * 5e-5
            if far is not None: return (N @ far > .05) & ~np.isfinite(tree.ray(O, np.broadcast_to(far, X.shape), 1.)[0])
            D = np.broadcast_to(s.sky, (len(X), *s.sky.shape)); return (~np.isfinite(tree.ray(np.broadcast_to(O[:, None], D.shape), D, 1.)[0])).sum(1) >= 2
        for n, t in tp.items():
            if not live[n] or t.laid or n in s.cards or n in s.balls or not mv[n].any(): continue
            T = t.part.T; u = np.flatnonzero(Q.turned(t, t.N, V[n])[0] & (True if only is None else only[n][0]))
            if len(u):
                q = V[n][T[u]]; m = unit(np.cross(q[:, 1] - q[:, 0], q[:, 2] - q[:, 0])); k = shown(q.mean(1), -m)
                if k.any(): out.append(dict(kind="裏返り", part=n, other=None, i=u[k], j=None, size=np.ones(k.sum()), depth=np.zeros(k.sum()), x=q.mean(1)[k]))
            if n in s.mouth: continue      # 口の中の物は、閉じた口の中に畳んであるので、伸びは数えない
            r, dl, A = Q.stretch(t, V[n]); e = np.flatnonzero((r > LONG) & (dl > MORE / 1000) & (True if only is None else only[n][1]))
            if len(e):
                c = np.cross(A[t.G[:, 1]] - A[t.G[:, 0]], A[t.G[:, 2]] - A[t.G[:, 0]]); N = np.zeros((t.n, 3)); [np.add.at(N, t.G[:, k], c) for k in range(3)]; m = A[t.E[e]].mean(1); e = e[shown(m, N[t.E[e]].sum(1))]
            if len(e): out.append(dict(kind="伸び", part=n, other=None, i=e, j=None, size=dl[e] * 1000, depth=r[e], x=A[t.E[e]].mean(1)))
        out += s._crossed(V, lab, focus, only, shown, pose.keys.get("cheekBlush", 0) > 0) + [q for n in s.on if live[n] for q in s._laid(n, V, far, joined)] + [q for k, (L, *_) in s.eyes.items() if focus is None or focus & set(L) for q in s._eye(k, pose, V, far)]; return s.zoned(out)

    def _crossed(s, V, lab, focus, only, shown, blush=False):
        """肌と、口の中の物・服・肌のすぐ下の物。目玉と、面に載せた物は、別の数え方で見る"""
        out = []; use = {n: V[n] for n in V if n not in s.balls and n not in s.cards and not (blush and n in s.layer)}
        for n, m, c, k in s.crosses(use, lab, focus, only):
            if s.face not in (n, m) and not {n, m} <= s.mouth or n == m and n != s.face: continue
            i, j = c["i"][k], c["j"][k]; f = lambda a, x: (lambda q: unit(np.cross(q[:, 1] - q[:, 0], q[:, 2] - q[:, 0])))(V[a][s.tp[a].part.T[x]]); x = (c["p0"][k] + c["p1"][k]) / 2; w = shown(x, f(n, i) + f(m, j)) & (c["depth"][k] > 2e-5)
            if w.any(): out.append(dict(kind="食い込み", part=n, other=m, i=i[w], j=j[w], size=c["length"][k][w] * 1000, depth=c["depth"][k][w] * 1000, x=x[w]))
        return out

    def _laid(s, n, V, far, joined):
        """載せた物 n の、沈んだ所・浮いた所・はみ出した所。面を4つに分けて測る。真顔で見えていた向きの半分以上で、すぐ手前に下の面が出ていたら沈み"""
        L, clear, off = s.on[n]; t = s.tp[n]; q = V[n][t.part.T]; C = q.mean(1); area = np.linalg.norm(np.cross(q[:, 1] - q[:, 0], q[:, 2] - q[:, 0]), axis=1) * 5e5; out = []
        if not any(np.abs(V[m] - s.tp[m].part.V).max(initial=0) > 1e-7 for m in [n, *L]): return out
        o, tree = joined[tuple(L)]; D = s.dirs if far is None else far[None]; use = clear if far is None else (clear @ np.maximum(s.dirs @ far, 0))[:, None] > .5; P = np.einsum("sk,fkx->fsx", FOUR, q)[:, :, None]; P = np.broadcast_to(P, (len(q), 4, len(D), 3)); d, f = tree.ray(P + D * 1e-7, np.broadcast_to(D, P.shape), NEAR); hit = np.isfinite(d) & use[:, None]
        if far is not None: T_ = o.T[np.where(hit, f, 0)]; X_ = o.V[T_]; hit &= (np.einsum("...k,k->...", np.cross(X_[..., 1, :] - X_[..., 0, :], X_[..., 2, :] - X_[..., 0, :]), far) > 0) | (o.owner[np.where(hit, f, 0)] != L.index(s.face) if s.face in L else True)      # 肌の丸みの向こうに隠れただけの所（光線が、肌の外から入る）は、沈みに数えない
        part = ((hit.sum(2) * 2 >= np.maximum(use.sum(1), 1)[:, None]) & use.any(1)[:, None]); bad = np.flatnonzero(part.any(1))
        if len(bad):
            z = np.where(hit[bad] & part[bad][:, :, None], d[bad], np.inf).reshape(len(bad), -1); k = z.argmin(1); deep = z[np.arange(len(bad)), k]; g = f[bad].reshape(len(bad), -1)[np.arange(len(bad)), k]; w = o.owner[g]
            for a in np.unique(w): k = w == a; out.append(dict(kind="沈み", part=n, other=L[a], i=bad[k], j=g[k] - o.first[a], size=(area * part.mean(1))[bad[k]], depth=deep[k] * 1000, x=C[bad[k]]))
        role = roles(t.part)
        if "lid_shade" in role: out += s._over(n, V, far, joined, area, C)
        if role & {"lash", "lid_shade"}: return out      # まつ毛の先と、まぶたの影は、もともと離れている
        stuck = np.flatnonzero((off < FLOAT[0]) & use.any(1)); y, f = tree.near(C[stuck]); d = np.linalg.norm(y - C[stuck], axis=1); k = np.flatnonzero(d > FLOAT[1])
        for a in np.unique(o.owner[f[k]]): z = k[o.owner[f[k]] == a]; out.append(dict(kind="浮き", part=n, other=L[a], i=stuck[z], j=f[z] - o.first[a], size=area[stuck[z]], depth=d[z] * 1000, x=C[stuck[z]]))
        return out

    def _over(s, n, V, far, joined, area, C):
        """まぶたの影が、肌・まつ毛より手前に見えている所（真顔でもそうなっている所は除く）"""
        L = [s.face, *(m for m in sorted(s.cards) if m.endswith(n[-2:]) and "lash" in roles(s.tp[m].part)), *(m for m in s.eyes.get(n[-1], ([],))[0] if "glint" not in roles(s.tp[m].part))]; o, tree = joined[tuple(L)]; D = s.dirs[:3] if far is None else far[None]; P = np.broadcast_to(C[:, None], (len(C), len(D), 3)); front = np.isinf(tree.ray(P + D * 1e-7, np.broadcast_to(D, P.shape), .05)[0]); d, f = tree.ray(P + D * 1e-7, np.broadcast_to(-D, P.shape), 2 * NEAR); cover = np.array(["sclera" not in roles(s.tp[m].part) and "iris" not in roles(s.tp[m].part) for m in L]); bad = (front & np.isfinite(d) & cover[o.owner[np.where(np.isfinite(d), f, 0)]]).sum(1) * 2 >= len(D)
        if n in s.rest_over: bad &= ~s.rest_over[n]
        k = np.flatnonzero(bad); return [dict(kind="はみ出し", part=n, other=s.face, i=k, j=None, size=area[k], depth=np.zeros(len(k)), x=C[k])] if len(k) else []

    def _through(s, side, V, d):
        """目のまわりへ、向き d（None は正面・斜め・上下の5つ）から光線を並べる → 向きごとの (目玉が見えている点の印, 目玉が肌より前へ出ている印, 位置, 目玉の部品, その面, 後ろの肌かまつ毛の面)。続けて、後ろの部品の名前と、その面の番号の始まり"""
        L, c, r = s.eyes[side]; near = [n for n in s.tp if n not in s.balls and (n not in s.on or n.startswith("Lash") and n.endswith("." + side)) and n not in s.layer]; o, tree = s.join([*L, *near], V); lash = [n for n in sorted(s.cards) if n.endswith("." + side) and "lash" in roles(s.tp[n].part)]; w_, wall = s.join([s.face, *lash], V); out = []
        for d in ([toward(*x) for x in ((0, 0), (35, 0), (-35, 0), (0, 18), (0, -18))] if d is None else [d]):
            a = unit(np.cross([0, 0, 1.], d)); u = np.cross(d, a); w = 1.15 * r[1:].max(); g = np.arange(-w, w, PX); x, y = (v.ravel() for v in np.meshgrid(g, g)); O = c + d * .2 + x[:, None] * a + y[:, None] * u; h, k = tree.ray(O, np.broadcast_to(-d, O.shape), .4); see = np.isfinite(h); see[see] = o.owner[k[see]] < len(L); X = O - d * np.where(see, h, 0)[:, None]; ahead = np.zeros(len(O), bool); back = np.zeros(len(O), int); i = np.flatnonzero(see); who = o.owner[k]
            if len(i): q, z = wall.ray(X[i] - d * 1e-7, np.broadcast_to(-d, (len(i), 3)), NEAR); ok = np.isfinite(q); i, z = i[ok], z[ok]; h_ = w_.owner[z]; ahead[i] = np.where(h_ > 0, True, s.outer[np.minimum(z, len(s.outer) - 1)] & (wall.normal(z) @ d > .1)); back[i] = z
            out.append((see, ahead, X, who, k - o.first[who], back))
        return out, [s.face, *lash], w_.first

    def _eye(s, side, pose, V, far):
        """突き抜けた目玉と、閉じ切った目の閉じ残り（見る向きの中でいちばん広い所）。目玉の面ごとの mm²"""
        out = []; w = dict(L="Left", R="Right")[side]; now, walls, start = s._through(side, V, far); was = s.poke[side] if far is None else [(0, False)] * len(now); one = PX * PX * 1e6; shut = sum(pose.keys.get(k + w, 0.) for k in ("eyeBlink", "eyeBlinkSmile")) >= .999
        for name, M in (("突き抜け", [q[1] & ~np.asarray(b[1]) for q, b in zip(now, was)]), ("閉じ残り", [q[0] & ~q[1] for q in now] if shut else [])):
            if not M: continue
            best = max(range(len(M)), key=lambda a: M[a].sum()); M = M[best]; _, _, X, who, f, back = now[best]
            on = np.searchsorted(start, back, side="right") - 1 if name == "突き抜け" else np.zeros(len(back), int)
            for k, h in sorted({(a, c) for a, c in zip(who[M], on[M])}): m = np.flatnonzero(M & (who == k) & (on == h)); u, first, inv, n = np.unique(f[m], return_index=True, return_inverse=True, return_counts=True); out.append(dict(kind=name, part=s.eyes[side][0][k], other=walls[h], i=u, j=back[m][first] - start[h] if name == "突き抜け" else None, size=n * one, depth=np.zeros(len(u)), x=np.stack([np.bincount(inv.ravel(), X[m][:, c]) / n for c in range(3)], 1)))
        return out

    def zoned(s, L):
        """見つけた物を、顔のどこかで分ける"""
        out = []
        for q in L:
            z = np.zeros(len(q["i"]), int) if q["kind"] in WHOLE else s.zone[q["part"]][q["i"]] if q["kind"] != "伸び" else ((s.tp[q["part"]].P[s.tp[q["part"]].E[q["i"]]].mean(1)[:, None, 1:] - np.array([x[1:] for x in s.spots])) ** 2).sum(2).argmin(1); w = np.array(["目" if q["kind"] in WHOLE else s.spots[k][0] for k in z])
            for k in dict.fromkeys(w): m = w == k; out.append(dict(kind=q["kind"], part=q["part"], other=q["other"], place=str(k), i=q["i"][m], j=None if q["j"] is None else q["j"][m], size=q["size"][m], depth=q["depth"][m], x=q["x"][m]))
        return out

    def scan(s, groups=None, workers=1):
        """→ 件の列（悪い順）。s.last に表情、s.found に表情ごとの細かい結果が残る"""
        s.last = P = s.poses(groups)
        if workers > 1 and len(P) > 12:
            with Pool(s, P, workers) as pool: s.found = pool.all(range(len(P)))
        else: s.found = [s.one(p) for p in P]
        return gather(P, s.found)


def side(x): return "左" if x > .006 else "右" if x < -.006 else "中央"


def gather(poses, found):
    """表情ごとの結果 → 部品の組・場所・左右ごとの件。悪い順。by に表情ごとの量、worst にいちばん悪い表情"""
    E = {}
    for p, L in zip(poses, found):
        for q in L:
            c = clusters(q["x"], .012)
            for k in np.unique(c):
                m = c == k; key = q["kind"], q["part"], q["other"], q["place"], side(q["x"][m][:, 1].mean()); e = E.setdefault(key, dict(kind=q["kind"], part=q["part"], other=q["other"], place=q["place"], side=key[4], by={}, worst=None)); v = float(q["size"][m].max() if q["kind"] == "伸び" else q["size"][m].sum()); e["by"][p.name] = max(e["by"].get(p.name, 0.), v) if q["kind"] == "伸び" else e["by"].get(p.name, 0.) + v
                w = e["worst"] if e["worst"] and e["worst"]["pose"] == p.name else dict(pose=p.name, i=[], j=[], x=[], depth=0., size=0.); w["i"].append(q["i"][m]); w["x"].append(q["x"][m]); w["depth"] = max(w["depth"], float(q["depth"][m].max())); w["size"] += float(q["size"][m].sum())
                if q["j"] is not None: w["j"].append(q["j"][m])
                if e["worst"] is None or w["size"] >= e["worst"]["size"]: e["worst"] = w
    out = []
    for e in E.values():
        w = e["worst"]; w["i"], w["x"] = np.unique(np.concatenate(w["i"])), np.concatenate(w["x"]); w["j"] = np.unique(np.concatenate(w["j"])) if w["j"] else None; e["most"], e["size"] = max(e["by"].values()), sum(e["by"].values())
        if e["most"] >= SMALL[e["kind"]]: out.append(e)
    return sorted(out, key=lambda e: -RANK[e["kind"]] * e["size"])


class Pool(Workers):
    """計算役の集まり。切り出した顔を1度だけ渡し、表情や直す案を配って、同時に調べる"""
    def __init__(s, look, poses, workers):
        n = max(1, min(workers, (os.cpu_count() or 2) - 2)); s.d = Path(tempfile.mkdtemp(prefix="halo_expressions_")); f = s.d / "in.pkl"; o = copy.copy(look); o.whole = None; o.last, o.found = [], []
        with open(f, "wb") as h: pickle.dump((o, poses), h, protocol=5)
        env = dict(os.environ, PYTHONPATH=str(ROOT) + os.pathsep + os.environ.get("PYTHONPATH", ""), OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1"); s.log = open(s.d / "log.txt", "wb")
        s.P = [subprocess.Popen([sys.executable, "-X", "utf8", "-m", "halo.expressions.worker", str(f)], env=env, cwd=ROOT, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=s.log) for _ in range(n)]
