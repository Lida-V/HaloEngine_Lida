# Copyright (c) 2026 Lida
"""根元から毛先まで1本で通った束で、頭を覆う・集めて結ぶ・垂らす・編む・団子にする・巻く。
どれも束（panel）と編み込み（braid）の設計値を書くだけで、形は build が作る。書いた後は、ほかの束と同じように1本ずつ直せる。

向きは [az, el]。az は真後ろを 0 とした度（＋は本人の左、90 が左耳、180 が正面）、el は仰角。長さは mm、頭の中心が 0。
高さ（end・z）は標準の頭（std_full）の寸法で書くと、目・あご・肩・胸・腰の高さを合わせて、その人の寸法に直す（"raw": true なら、そのまま）

cap    頭皮の下地。生え際までを薄く覆い、束のすき間から肌が見えるのを防ぐ  {"op":"cap","id":"地","from":[0,80],"inset":3,"shade":0.3}
cover  頭を覆う  {"op":"cover","id":"後ろ","from":[0,70],"az":[-125,125],"n":14,"end":-420}
       from 付け根。[az, el] の1点（つむじ）か、[[az, el], [az, el]] の線（分け目。後ろの端 → 前の端。真後ろの束は後ろの端、前の束は前の端から出る）
       az   頭のどこへ降りるか（360 で1周）、n は本数、end は毛先の高さ（数1つか [[az, 高さ], …]。負の az を書けば左右別々）
       lift 頭の面からの浮き [[根元 0〜降り口 1, mm], …]、leave 頭を離れる仰角（[[az, 度], …]）
       flow 垂れる向き [[毛先からの距離, 真下から外への度], …]。[[0,-70],[60,0]] なら毛先60 mm が内巻き、[[0,80],[45,0]] なら外はね
       set  束を1本ずつ決める [[az, 毛先の高さ, 幅の倍率, 横への傾き（度）], …]（az・n・end の代わり。後ろ2つは省ける）。前髪のように、幅も長さもそろわない束に使う
       slant 横への傾き（度。＋は本人の左）、hook 毛先だけを横へ流す mm（＋は耳の側へ）、wave {"amp":12,"pitch":130,"from":-60} で波（from はこの高さから下、ease は波が育つまでの長さ 180 mm、step は隣の束との波のずれ）、jit 毛先の高さの不ぞろい mm、rag 割れた爪どうしの長さの差（割合 .07）
       wide 隣と重なる幅の倍率（1.35）、tip 毛先に残す幅の割合（1 でまっすぐな切りそろえ）、thin 細り始める所（0〜1）
       behind 肩をよける向き。真後ろからこの角度までは背中へ、それより前は胸の前へ、なだらかに曲げる（104）。lane は、胸の前へ垂れる束の、体の中心からの距離 mm（80。0 で寄せない）
       layers [{"name":"外","up":6,"end":-40,"n":12,"phase":.5}, …] で段を重ねる。up は浮きへ、end は毛先の高さへ足す。ほかの項目は、その段だけの値になる
gathered  集めて結ぶ  {"op":"gathered","id":"寄せ","knot":[0,38],"edge":[[-150,null],[-60,null],[0,null],…],"n":22}
       edge は集める範囲のふち（el が null なら生え際）。並べた順にたどり、等しい間隔の根元から、頭の丸みに沿って結び目 knot へ集まる。close で輪に閉じる
       off 頭の面から結び目までの mm、puff 途中のふくらみ mm、face false で面にせず束を並べる（省くと、なでつけた1枚の面に n 本の筋を groove mm の深さで刻む）、comb 根元の向き（0 で結び目へまっすぐ、大きいほど、ふちに直角に生えてから曲がる）
tail   結び目から垂らす  {"op":"tail","id":"尾","knot":[0,38],"off":14,"end":-430,"n":9}
       out 出る向き [az, el]（省くと knot と同じ）、turn 真下を向くまでの長さ mm、size 太さ [[進み 0〜1, 半径 mm], …]、via 通る点 [[前, 左, 上], …]（書くと turn の代わり）、band 結んだ所の帯の幅 mm、tie 帯の色
       spin 束が根元から毛先までに回る周、sway 束ごとのうねり mm、flare 毛先が開く mm、loose 本体から離れて垂れる細い束の数（2）
braid  三つ編みを垂らす  {"op":"hang","id":"三つ編み","knot":[60,-30],"end":-380,"width":40}  道の決め方は tail と同じ。brush は毛先に残す房の長さ mm
bun    団子  {"op":"bun","id":"団子","knot":[70,48],"r":38,"n":5,"turns":1.1}
drill  縦ロール  {"op":"drill","id":"巻き","knot":[80,20],"end":-520,"size":[[0,16],[.2,34],[.8,26],[1,8]],"pitch":46}
       start 巻き始める所（0〜1。それより上はなめらかな尾）、pitch 1巻きの高さ mm、wide 1巻きの高さに対するリボンの幅（1 より小さいと、すき間から内側が見える）、n リボンの本数、top 上の尾の束の数
どの操作も、束の項目（thick・relief・round・ribs・cuts・bulge・tuck・zone・order・shade・dye・mirror・over など）をそのまま足せる。mirror は左右の鏡"""
import copy
import numpy as np
from scipy.interpolate import CubicSpline, PchipInterpolator
from ..core.geom import ss, unit
from ..strand.lock import facing
from ..strand.wire import dice
from .data import LISTS, NUM, WORDS, _radius, shape

STD = {"目": -53., "あご": -131., "肩": -228., "胸": -380., "腰": -560.}      # 標準の頭での高さ。長さの名前にも使う
DOWN = np.array([0, 0, -1.])
PANEL = dict(kind="panel", zone="C1", thick=4, relief=3.4, round=.8, bulge=2, tuck=2.4, root="flat", sink=.03, taper=.75, lead=.25)


def dirn(az, el):
    az, el = np.radians(np.asarray(az, float)), np.radians(np.asarray(el, float)); return np.stack([-np.cos(el) * np.cos(az), np.cos(el) * np.sin(az), np.sin(el) * np.ones_like(az)], -1)


LINE = np.array([[0, -92], [25, -92], [45, -86], [62, -76], [75, -62], [84, -46], [91, -36], [100, -33], [109, -36], [115, -50], [120, -44], [126, -14], [133, 18], [145, 45], [160, 57], [180, 60]], float)      # 生え際の高さ mm（標準の頭）。うなじ → 耳の後ろ → 耳の上 → もみあげ → こめかみ → 額


def hairline(az, m):
    """生え際の仰角（度）。耳や額の高さはその人の寸法に合わせるので、頭の面の高さから解く"""
    a = np.abs((np.asarray(az, float) + 180) % 360 - 180); z = np.interp(a, np.arange(181), PchipInterpolator(LINE[:, 0], LINE[:, 1])(np.arange(181))); z = m.fit(z); el = np.arange(-76, 71, 2.); out = []
    for x, h in zip(np.atleast_1d(a), np.atleast_1d(z)): k = m.on(dirn(np.full(len(el), x), el))[:, 2]; k = np.minimum.accumulate(k[::-1])[::-1] + 1e-6 * np.arange(len(k)); out.append(float(np.interp(h, k, el)))
    return np.array(out).reshape(np.shape(az))


def levels(base):
    """人物ごとの、目・あご・肩・胸・腰の高さ mm（頭の中心が 0）"""
    from ..strand.head import center
    b, L = base, base.landmarks; c = center(base)[2]; h = lambda n, d: float((b.rig.H[b.rig.i[n]][2] - c) * 1000) if n in b.rig.i else d
    return {"目": float((L["eye"][2] - c) * 1000), "あご": float((L["chin"][2] - c) * 1000), "肩": h("UpperArm.L", STD["肩"]), "胸": h("UpperChest", -324.) - 56, "腰": h("Spine", -526.) - 34}


def _table(v, x, w):
    """数1つか [[場所, 値], …]。負の場所が無ければ、左右同じ"""
    x = np.asarray(x, float)
    if isinstance(v, (int, float)): return np.full(x.shape, float(v))
    v = np.asarray(v, float)
    if v.ndim != 2 or v.shape[1] != 2 or (np.diff(v[:, 0]) <= 0).any(): raise ValueError(f"{w} は数1つか、[場所, 値] を小さい順に並べてください")
    x = np.where(np.abs(x) > 180, (x + 180) % 360 - 180, x); x = np.abs(x) if v[0, 0] >= 0 else x; return PchipInterpolator(v[:, 0], v[:, 1])(np.clip(x, v[0, 0], v[-1, 0])) if len(v) > 1 else np.full(x.shape, v[0, 1])


def worn(hair):
    """束をよけさせる相手。服を着た人物なら、服も数える"""
    b = getattr(hair, "base", None)
    if b is None: return getattr(hair, "body", None)
    if getattr(hair, "worn", None) is None:
        from .build import Body
        hair.worn = Body(b, True)
    return hair.worn


class Maker:
    def __init__(s, doc, q, hair):
        s.doc, s.q, s.head = doc, q, hair.head; s.body = worn(hair); s.R = shape(s.head)["r"]; s.id = q.get("id")
        if not s.id: raise ValueError(f"{q.get('op')} には id（束の名前）が要ります")
        m = getattr(hair, "levels", None) or STD; s.at_ = m; k = ["目", "あご", "肩", "胸", "腰"]; a, b = [0.] + [STD[x] for x in k] + [-1500.], [0.] + [m[x] for x in k]; b.append(b[-1] - (1500 + STD["腰"])); s.fit = (lambda z: np.asarray(z, float) * 1.) if q.get("raw") else (lambda z: np.where(np.asarray(z, float) < 0, np.interp(-np.asarray(z, float), -np.array(a), b), np.asarray(z, float)))
        s.C = s.head.C; s.made = []; s.mirror = bool(q.get("mirror", False))

    def rad(s, u):
        u = np.asarray(u, float).reshape(-1, 3); r = s.head.radius(u) * 1000; return np.where(r > 50, r, _radius(s.R, u))

    def on(s, u, off=0.): u = np.asarray(u, float).reshape(-1, 3); return u * (s.rad(u) + off)[:, None]

    def put(s, name, P, width, **more):
        """束を1本書く。P mm、width は点ごと"""
        P = np.asarray(P, float); keep = np.r_[True, np.linalg.norm(np.diff(P, axis=0), axis=1) > .3]; P, width = P[keep], np.broadcast_to(np.asarray(width, float), len(keep))[keep]; new = {**PANEL, **{k: copy.deepcopy(v) for k, v in s.q.items() if k in WORDS | set(NUM["panel"]) | LISTS["panel"] and k not in ("id", "width", "points", "twist", "arc")}, **more}
        for k in ("twist", "arc"):
            if isinstance(new.get(k), np.ndarray): new[k] = new[k][keep].round(2).tolist()
        new.update(id=name, points=P.round(2).tolist(), width=np.clip(width, .4, 390).round(2).tolist(), mirror=s.mirror); s.write(new)

    def write(s, new):
        L = s.doc["locks"]; i = next((i for i, l in enumerate(L) if l["id"] == new["id"]), None); s.made.append(new["id"])
        if i is None: L.append(new)
        else: L[i] = new

    def clean(s):
        """同じ名前で作り直すとき、前の本数の残りを消す"""
        s.doc["locks"] = [l for l in s.doc["locks"] if not (l["id"] == s.id or l["id"].startswith(s.id + " "))]

    def avoid(s, P, sd, gap=12., slope=.42, top=-95.):
        """体に入る所を、前（sd 1）か後ろ（-1）へ、手前からなだらかに曲げてよける"""
        from scipy.ndimage import gaussian_filter1d
        if s.body is None or P[-1, 2] > top: return P
        n = max(40, int(np.linalg.norm(np.diff(P, axis=0), axis=1).sum() / 4)); X = _even(P, n); d = np.r_[0, np.cumsum(np.linalg.norm(np.diff(X, axis=0), axis=1))]
        for _ in range(8):
            m = s.body.push(X / 1000 + s.C, float(sd), gap=gap / 1000) * 1000 * (X[:, 2] < top)
            if m.max() < .6: break
            if sd < 0: k = int(m.argmax()); m[k:] = np.maximum(m[k:], m[k] - .10 * (d[k:] - d[k]))      # 背中へ回した束は、肩の下でもすぐには前へ戻さない
            m = np.maximum((m[None] - slope * np.abs(d[:, None] - d[None])).max(1), 0); m = np.maximum(gaussian_filter1d(m, 7, mode="nearest"), .0) * ss(0, 40, d) * (m.max() / max(float(gaussian_filter1d(m, 7, mode="nearest").max()), 1e-6)); X[:, 0] += sd * m
        return _even(X, len(P))

    # ---- 断面を軸のまわりに向ける：build と同じ枠で、外向きを N にするひねり（度）
    def twist(s, P, N, fine=400):
        from .build import outward, rail
        X, _, *n = rail(np.asarray(P, float) / 1000 + s.C, fine, *np.asarray(N, float).T); T, S, U = facing(X, outward(X, s.C)); n = np.stack(n, 1); a = np.degrees(np.unwrap(np.arctan2(-(n * S).sum(1), (n * U).sum(1)))); d = np.linalg.norm(X[:, None] - (np.asarray(P, float) / 1000 + s.C)[None], axis=2)
        k, i0 = [], 0      # 巻く線は同じ場所の近くを何度も通るので、前の点より先だけから探す
        L = np.r_[0, np.cumsum(np.linalg.norm(np.diff(np.asarray(P, float), axis=0), axis=1))]; L = L / L[-1] * (fine - 1)
        for i in range(len(P)): lo, hi = max(i0, int(L[i] - fine * .03)), min(fine, int(L[i] + fine * .03) + 2); i0 = lo + int(d[lo:hi, i].argmin()); k.append(i0)
        a = a[k]; a = a - 360 * np.round(np.median(a) / 360); return np.clip(a, -719, 719)

    # ---- 結び目から垂れる中心線
    def path(s, q, r):
        """→ 中心線 (m,3) mm。r は当たりを空ける太さ mm"""
        if q.get("line"):      # 手本の頭での位置 [前, 左, 高さ]（目 0・あご -1）の並び → その人の頭へ
            from .fit import Person
            Q = Person(s).warp(np.asarray(q["line"], float)); d = np.r_[0, np.cumsum(np.linalg.norm(np.diff(Q, axis=0), axis=1))]; X = CubicSpline(d, Q)(np.linspace(0, d[-1], 240))
        else: K = dirn(*q["knot"]); P0 = s.on(K, q.get("off", 14.))[0]; D0 = dirn(*(q.get("out") or q["knot"])); ze = float(s.fit(q["end"]))
        if q.get("line"): pass
        elif q.get("via"):
            Q = np.vstack([P0, np.array([[x, y, float(s.fit(z))] for x, y, z in q["via"]], float)]); d = np.r_[0, np.cumsum(np.linalg.norm(np.diff(Q, axis=0), axis=1))]; X = CubicSpline(d, Q, bc_type=((1, D0), "natural"))(np.linspace(0, d[-1], 240))
        else:
            turn = float(q.get("turn", 90)); lean = np.asarray(q.get("lean", [0, 0]), float) / 100; X, p, a = [P0], P0.copy(), 0.
            while p[2] > ze and a < 3000: k = ss(0, turn, a); d = unit(D0 * (1 - k) + (DOWN + [lean[0], lean[1], 0]) * k); p = p + 3 * d; a += 3; X.append(p)
            X = np.array(X)
        w = q.get("wave")
        if w: d = np.r_[0, np.cumsum(np.linalg.norm(np.diff(X, axis=0), axis=1))]; T = unit(np.gradient(X, axis=0)); A = unit(np.cross(T, [1., 0, 0])); B = np.cross(T, A); g = ss(20, 120, d)[:, None] * w["amp"]; f = 2 * np.pi * d / w["pitch"] + w.get("phase", 0); X = X + g * (np.sin(f)[:, None] * A + .5 * np.cos(f)[:, None] * B)
        if s.body is not None:      # 体に入る所は、まとめてなだらかに前か後ろへ
            from scipy.ndimage import gaussian_filter1d, maximum_filter1d
            sd = 1. if X[len(X) // 2:, 0].mean() > -20 else -1.
            for _ in range(8):
                m = np.max([s.body.push((X + [0, e * float(np.max(r)), 0]) / 1000 + s.C, sd, gap=float(np.max(r)) * (1 - e * e) ** .5 / 1000 + .004) for e in (-.75, 0., .75)], 0) * 1000      # 束の太さの分、左右でも調べる
                if m.max() < .5: break
                m = gaussian_filter1d(maximum_filter1d(m, 41), 14, mode="nearest"); X = X + np.outer(m, [sd, 0, 0])
        return X

    @staticmethod
    def frame(X):
        """中心線に沿う、ねじれの無い枠 → T, A, B"""
        T = unit(np.gradient(X, axis=0)); a = np.cross(T[0], [0, 1., 0]); a = a if np.linalg.norm(a) > .2 else np.cross(T[0], [1., 0, 0]); A = [unit(a)]
        for t in T[1:]: v = A[-1] - (A[-1] @ t) * t; A.append(unit(v))
        A = np.array(A); return T, A, np.cross(T, A)


def _spread(P):
    """隣の束との間隔 (本, 点)。流れに直角の成分だけ"""
    T = unit(np.gradient(P, axis=1)); d = np.diff(P, axis=0); d = d - (d * T[:-1]).sum(-1, keepdims=True) * T[:-1]; g = np.linalg.norm(d, axis=-1); return np.concatenate([g[:1], (g[1:] + g[:-1]) / 2, g[-1:]]) if len(P) > 2 else np.concatenate([g, g])


def _even(P, m):
    d = np.r_[0, np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))]; return PchipInterpolator(d / d[-1], P)(np.linspace(0, 1, m))


def cover(doc, q, hair):
    s = Maker(doc, q, hair); s.clean(); L = q.get("layers") or [{}]
    for j, l in enumerate(L): _layer(s, {**q, **{k: v for k, v in l.items() if k not in ("up", "end")}}, s.id + (f" {l['name']}" if l.get("name") else f" 段{j + 1}" if len(L) > 1 else ""), float(l.get("up", 0)), float(l.get("end", 0)), j)
    return dict(できた束=s.made)


def _layer(s, q, name, up, down, j):
    S = q.get("set"); S = [list(x) + [1., None][len(x) - 2:] for x in S] if S else None      # 束ごとの [az, 毛先の高さ, 幅の倍率, 横への傾き]
    if S and any(len(x) != 4 for x in S) or S and any(b[0] <= a[0] for a, b in zip(S, S[1:])): raise ValueError("set は [az, 毛先の高さ, 幅の倍率, 横への傾き] を、az の小さい順に並べてください（後ろ2つは省けます）")
    a0, a1 = (S[0][0], S[-1][0]) if S else map(float, q["az"]); n = len(S) if S else int(q["n"]); rng = dice(s.doc.get("seed", 1), name); ring = abs(a1 - a0) > 359; az = a0 + (np.arange(n) + (float(q.get("phase", 0)) if ring else .5) + rng.uniform(-.12, .12, n)) / n * (a1 - a0)
    if not S and not ring and q.get("phase"): az = az + q["phase"] * (a1 - a0) / n * .5
    if S: ring, az = False, np.array([x[0] for x in S], float); az = az + float(q.get("phase", 0)) * (np.median(np.diff(az)) if n > 1 else 0) * .5
    F = np.asarray(q.get("from", [0, 72]), float); g = np.abs((az + 180) % 360 - 180) / 180; roots = np.tile(dirn(*F), (n, 1)) if F.ndim == 1 else unit(dirn(*F[0]) * (1 - g[:, None]) + dirn(*F[1]) * g[:, None])
    end = s.fit(np.array([x[1] for x in S], float) if S else _table(q.get("end", -200), az, "end")) + down + rng.uniform(-1, 1, n) * float(q.get("jit", 6)); el = _table(q.get("leave", [[0, 0], [100, 0], [135, 12], [180, 22]]), az, "leave"); flow = np.asarray(q.get("flow", [[0, 0]]), float); flow = np.atleast_2d(flow); lift = q.get("lift", [[0, 3], [.5, 12], [1, 12]]); slant = _table(q.get("slant", 0), az, "slant"); slant = np.tan(np.radians([x[3] if x[3] is not None else y for x, y in zip(S, slant)] if S else slant)); hook = _table(q.get("hook", 0), az, "hook"); G = np.linspace(0, 1, 26); out, flat, way = [], [], []; m = int(q.get("points", 16)); wave = q.get("wave")
    for i in range(n):
        u1 = dirn(az[i], el[i]); w = np.arccos(np.clip(roots[i] @ u1, -1, 1)); U = unit((np.sin((1 - G) * w)[:, None] * roots[i] + np.sin(G * w)[:, None] * u1) / max(np.sin(w), 1e-3)) if w > .02 else np.tile(u1, (26, 1)); P = s.on(U) + U * (_table(lift, G, "lift") + up * ss(0, .35, G))[:, None]; ze = end[i]
        if P[-1, 2] <= ze + 2: k = int(np.argmax(P[:, 2] <= ze + 2)); k = max(k, 4); P = P[: k + 1]      # 額で終わる短い毛
        else:
            h = unit(np.array([P[-1, 0], P[-1, 1], 0])); t = np.array([-h[1], h[0], 0]) * 1.; t = t if t[1] >= 0 else -t; T0 = unit(P[-1] - P[-3]); a_ = np.degrees(np.arctan2(T0 @ h, -T0[2])); a_ = np.clip(a_, -40, 60); lat = float(T0 @ t) * .6
            def fall(L):
                d = np.arange(0, L, 3.); th = np.interp(L - d, flow[:, 0], flow[:, 1]); k = ss(0, min(70, .7 * L), d); th = np.radians(a_ * (1 - k) + th * k); return P[-1] + np.cumsum(3 * (np.sin(th)[:, None] * h + np.cos(th)[:, None] * DOWN + (slant[i] * k + lat * (1 - k))[:, None] * t * np.cos(th)[:, None]), axis=0)
            lo, hi = 6., 2500.
            for _ in range(22): mid = (lo + hi) / 2; z = fall(mid); lo, hi = (lo, mid) if z[:, 2].min() < ze else (mid, hi)
            P = np.vstack([P, fall(hi)])
        if hook[i]: d = np.r_[0, np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))] / max(np.linalg.norm(np.diff(P, axis=0), axis=1).sum(), 1e-6); h_ = unit(np.array([-dirn(az[i], 0)[1], dirn(az[i], 0)[0], 0.])); P = P + (hook[i] * ss(.45, 1, d))[:, None] * h_ * (-1 if (az[i] + 180) % 360 - 180 > 0 else 1) * (1 if abs((az[i] + 180) % 360 - 180) < 179.9 else 0)
        flat.append(_even(P, 26)); w_ = (az[i] + 180) % 360 - 180
        if abs(w_) > float(q.get("behind", 104)) and ze < s.fit(STD["肩"]) - 25 and q.get("lane", 80): k = ss(-float(s.fit(STD["目"])), -float(s.fit(STD["肩"])) - 36, -P[:, 2]); P = P.copy(); P[:, 1] = P[:, 1] * (1 - k) + np.sign(P[-1, 1] + 1e-9) * max(float(q.get("lane", 80)) - (abs(w_) - 106) * .8, 25) * k      # 前へ垂れる束は、肩の外でなく、胸の前へ寄せる
        P = s.avoid(P, -1. if abs(w_) <= float(q.get("behind", 104)) else 1., gap=10. + 8 * j)
        if wave: d = np.r_[0, np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))]; g_ = np.clip((float(s.fit(wave.get("from", -60))) - P[:, 2]) / float(wave.get("ease", 180)), 0, 1); g_ = (g_ * g_ * (3 - 2 * g_))[:, None]; T = unit(np.gradient(P, axis=0)); H = unit(np.c_[P[:, :2], 0 * P[:, 2]]); A = unit(np.cross(T, H)); f = 2 * np.pi * d / wave["pitch"] + (wave.get("phase", 0) + i * wave.get("step", .9) + rng.uniform(-.3, .3)); P = P + g_ * wave["amp"] * (np.sin(f)[:, None] * A + .55 * np.cos(f)[:, None] * H)
        way.append(-1 if abs(w_) <= float(q.get("behind", 104)) else 1); out.append(_even(P, max(m, int(np.linalg.norm(np.diff(P, axis=0), axis=1).sum() / wave["pitch"] * 7) if wave else m)))
    k = max(len(p) for p in out); P = np.stack([_even(p, k) for p in out]); Q = np.stack([_even(p, k) for p in flat]); W = _spread(np.concatenate([Q[-1:], Q, Q[:1]]))[1:-1] if ring else _spread(Q) if n > 1 else np.full((1, k), 24.); W = W * (np.array([x[2] for x in S])[:, None] if S else 1.); W = np.maximum(W * float(q.get("wide", 1.35)), float(q.get("least", 7))); u = np.linspace(0, 1, k); tip = float(q.get("tip", .25)); W = W * (1 - (1 - tip) * ss(float(q.get("thin", .6)), 1, u)); W = np.minimum(W, float(q.get("most", 400)))
    c = q.get("cuts", 0); c = c if isinstance(c, int) else 0      # 割れた爪の長さは、少しだけ不ぞろいに
    for i in range(n): s.put(f"{name} {i + 1}", P[i], W[i], **({} if "tips" in q or not c else dict(tips=(1 - rng.uniform(0, 1, c + 1) * float(q.get("rag", .07))).round(3).tolist())), order=int(q.get("order", 0)) + (i % 2) + 2 * j, clear=way[i], **{x: q[x] for x in set(NUM["panel"]) | {"zone", "level", "root", "over", "cuts", "ribs", "tips"} if x in q and x not in ("order", "clear")})


def fit(doc, q, hair):
    """手本の絵から読んだ束（readart.trace）を、その人の頭へ着せる。かさは頭の大きさに対する比、高さは目・あご・肩…の位置で合わせる"""
    from .fit import Person
    from .readart import Chart, ZC, measure, plane, solid
    s = Maker(doc, q, hair); s.clean(); per = Person(s, q.get("skull")); h = q["hull"]; charts = {}; edge = np.asarray(q["cheek"], float)[::-1] if q.get("cheek") else None; crown = lambda v: np.where(v > .9, .9 + (v - .9) * 1.147, v).clip(None, .9976); reach = float(q.get("reach", 1)); zc = -.1
    for i, l in enumerate(q["leaves"]):
        if q.get("carve") and not l.get("blank"):      # 影をメッシュの溝で作る。前髪となでつけた髪は浅く。尾や団子は、絵を写せないので、式で並べた谷を彫る
            l = {"carve": round(float(q["carve"]) * (.6 if l.get("zone") == "A" else .5 if "skin" in l or l.get("comb") else 1), 2), **({"grain": 15.} if "N" in l and not l.get("fin") else {}), **l}
        view = l["view"]; g = np.linspace(l.get("from", 0.), .994, 30 if "L" in l else 54 if "M" in l else 26); k = np.linspace(0, 1, 5)[:, None, None]; f_ = lambda M: np.stack([np.interp(g, np.linspace(0, 1, len(M)), np.asarray(M, float)[:, c]) for c in range(len(M[0]))], 1); far = float(l.get("up", 0)) * (ss(0, .22, g)[None] if "L" in l else 1) + (i % 2 if "L" in l else 0) * .008 * ss(.05, .3, g)[None] + float(l.get("flip", 0)) * ss(.62, 1, g)[None] ** 1.5; e = float(l.get("lap", .022)) * (1 - ss(.70, .97, g))[:, None]; r_ = reach if l.get("zone") != "B" else min(reach, 1.1); tall = lambda v: np.where(v < zc, zc + (v - zc) * r_, v) if r_ != 1 and l.get("long", l.get("zone") != "A") else v
        if "L" in l:      # 絵の上の線
            F = charts.setdefault(view, None) or Chart(h, view); charts[view] = F; L, R = f_(l["L"]), f_(l["R"]); D = R - L; wd = np.linalg.norm(D, axis=1, keepdims=True); d = D / np.maximum(wd, 1e-6) * e * np.minimum(1, wd / .04); X = (L - d) * (1 - k) + (R + d) * k; hi = ss(.45, .95, X[..., 1:] - ZC); face_ = view == "side" and l.get("zone") in ("A", "B"); X = np.where(view == "side" and not face_, (X - [0, ZC]) * (1 + (.07 + .09 * (1 - ss(0, .22, g))[None, :, None]) * hi) + [0, ZC], X); a = F(X); az, v, up = a[..., 0], np.minimum(a[..., 1], .985), a[..., 2] * (1 - ss(*((.1, .4) if face_ else (.45, .75)), a[..., 1])); 
            if view == "side" and edge is not None and l.get("zone") in ("A", "B"):      # 顔のわきの束は、外形の丸みでなく、頬に沿う線を通す。目より下は、外形の前の端（長い髪では首の後ろまで下がる）で切らない
                Q = solid(h, az, v, up); z = Q[..., 2]; in_ = ss(0, .30, z); x = Q[..., 0] * in_ + X[..., 0] * (1 - in_); xe, ye = np.interp(z, edge[:, 0], edge[:, 1]), np.interp(z, edge[:, 0], edge[:, 2]); o_ = F(np.stack([0 * z + .28, z], -1)); y0 = np.minimum(solid(h, o_[..., 0], o_[..., 1])[..., 1], np.interp(z, edge[:, 0], edge[:, 3])); u = np.clip((x - .28) / np.maximum(xe - .28, .05), 0, 1); w_ = ss(.30, .85, z); Y = y0 + (ye - y0) * u ** 2.2 + up; Y = np.minimum(Q[..., 1], Y) * in_ + Y * (1 - in_); Y = Y * (1 - w_) + Q[..., 1] * w_; az, v, f = measure(np.stack([x, Y, z], -1)); f = f + far * ss(0, .1, g)[None]
            else: f = None
            az = -az if view == "side" and l.get("hand", 1) < 0 else az;      # 顔のわきの束は、前の縁を頬の側へ回り込ませる
            P = per.on(az, crown(tall(v)), h, (up + far) * per.size, v) if f is None else per.on(az, crown(tall(v)), f)      # 真横の絵の頭頂の線は、頭のまん中の線。左右がすき間なく出会うよう、線まで届かせる
        else:             # 手本の頭での位置で書いた、2本の縁
            A, B = f_(l["A"]), f_(l["B"]); L, R = (f_(l["PL"]), f_(l["PR"])) if "PL" in l else (plane(A, view), plane(B, view));      # PL・PR は、色を写す絵の場所（尾は、裏側の束も、見えている面の流れに沿って写す）
            D = B - A; wd = np.linalg.norm(D, axis=1, keepdims=True); d = D / np.maximum(wd, 1e-6) * e * np.minimum(1, wd / .04); X = (A - d) * (1 - k) + (B + d) * k; X = X + (f_(l["M"]) - (A + B) / 2) * (4 * k * (1 - k)) if "M" in l else X; out_ = np.broadcast_to(f_(l["N"]), X.shape) if "N" in l else np.concatenate([X[..., :2], 0 * X[..., :1]], -1) - [.1 * ("N" not in l), 0, 0]; out_ = out_ / np.maximum(np.linalg.norm(out_, axis=-1, keepdims=True), 1e-6); X = X + out_ * (float(l.get("round", 0. if "M" in l else .16)) * wd[None] * (1 - (2 * k - 1) ** 2) + far[..., None]); az, v, f = measure(X); P = per.on(az, crown(tall(v)), f)
            if "skin" in l:      # なでつけた髪は、その人の頭の肌に沿わせる
                v0, v1 = (np.interp(g, np.linspace(0, 1, len(x)), x) for x in l["v"]); a0, a1 = l["az"]; k_ = k[..., 0]; w_ = a1 - a0; v = v0 * (1 - k_) + v1 * k_; a_ = a0 - .04 * w_ + 1.08 * w_ * k_; P = per.skin(a_, crown(v), (float(l["skin"]) * (1 - .7 * ss(82, 106, np.abs(a_)) * (1 - ss(-.1, .22, v))) + far) * per.size)      # 顔のわきの束の下では、薄くする
            if l.get("flip_y"): P = P * [1, -1, 1]
        face = 0
        if "N" in l:      # 頭から離れた尾や団子は、外向きを束ごとに決める
            n_ = np.cross(np.gradient(P.transpose(1, 0, 2), axis=0), np.gradient(P.transpose(1, 0, 2), axis=1)); w_ = per.warp(X + .02 * out_) - P; face = 1 if (n_ * w_.transpose(1, 0, 2)).sum() > 0 else -1
        q_ = np.pad(P, ((0, 0), (3, 3), (0, 0)), "reflect", reflect_type="odd"); m_ = P.shape[1]; sm = sum(w_ * q_[:, 3 + o_:3 + o_ + m_] for o_, w_ in ((-2, .1), (-1, .22), (0, .36), (1, .22), (2, .1))); P = P + (sm - P) * ss(.5, .8, v)[..., None]; 
        for _ in range(8):      # 重なった点は、わずかに下へずらして離す
            t_ = np.linalg.norm(np.diff(P, axis=1), axis=2) < .1
            if not t_.any(): break
            P = P - np.array([0, 0, .13]) * np.cumsum(np.pad(t_, ((0, 0), (1, 0))), 1)[..., None]
        more = {"seam": .32, **({"face": face} if face else {}), **{x: l[x] for x in ("order", "mirror", "shade", "clear", "thick", "bulge", "tuck", "relief", "soft", "rows", "dye", "seam", "sink", "calm", "carve", "grain", "bake", "lit", "body", "swell", "fin") if x in l}, **({"sink": .13} if l.get("zone") in ("A", "B") and "L" in l and "sink" not in l else {})}
        if "skin" in l and q.get("knots") and more.get("carve"):      # なでつけた髪の溝は、結び目へ集める
            K_ = per.warp(np.asarray(q["knots"], float))[0]; more["to"] = [*K_.round(1).tolist(), int(bool(q.get("pair", True)))]      # 4つ目が 1 なら左右対称（結び目がまん中の1つか、左右に1つずつ）
        s.write(dict(id=f"{s.id} {l['id']}", kind="leaf", zone=l.get("zone", "C1"), lines=P.round(2).tolist(), **({"flat": 1} if l.get("blank") else {}), pic=None if l.get("blank") else dict(sheet=q["sheet"], row=q["row"], view=view, L=L.round(4).tolist(), R=R.round(4).tolist()), **more))
    for i, f in enumerate(q.get("flicks") or []):      # 外へはねる細い束 [向き, 始まりの高さ, 先の高さ, 先が離れる量, 幅, 横への流れ（度）, 先の反り返り]
        a0, v0, v1, amp, wide, lean, curl = [float(x) for x in (list(f) + [0, 0, 0])[:7]]; g = np.linspace(0, 1, 26); y = np.linspace(-1, 1, 5)[:, None]; sd = np.sign(lean or 1); v = v0 + (v1 - v0) * g + curl * ss(.5, 1, g) ** 1.5; w = wide / 2 * np.clip(1 - np.clip((g - .35) / .65, 0, 1) ** 1.25, .004, 1); up = -.17 + .195 * ss(0, .5, g) + amp * g ** 2.; P = per.on(a0 + lean * g ** 1.6 + np.degrees(y * w + sd * (wide / 2 - w) * .8), np.broadcast_to(v, (5, 26)), h, (up + y * w * .55 * sd * ss(.2, .8, g)) * per.size)
        s.write(dict(id=f"{s.id} はね {i + 1}", kind="leaf", zone="C1", lines=P.round(2).tolist(), mirror=True, thick=6, bulge=2.2, tuck=.8, soft=.45, flat=1))
    for i, b in enumerate(q.get("bands") or []):      # 結び目の帯 {"at": 位置, "to": 尾の向き, "r": 太さ, "width": mm}
        c, d = np.asarray(b["at"], float), np.asarray(b["to"], float); X = per.warp(c + np.outer(np.linspace(-.06, .06, 5), d / np.linalg.norm(d))[[0, 1, 2, 3, 4]]); was, s.id, s.mirror = s.id, f"{s.id} 結び {i + 1}", bool(b.get("mirror")); s.q = {**q, "tie": b.get("tie", "#3a3438")}; _band(s, X, float(b["r"]) * per.size - 4, float(b.get("width", 11))); s.id, s.mirror, s.q = was, False, q
    if q.get("core", True):      # すき間から頭の肌が見えないよう、髪の面のすぐ内側に下地を1枚
        A = np.arange(0, 360, 10.); low = np.interp(np.abs((A + 180) % 360 - 180), [0, 60, 100, 134, 147, 180], q.get("low") or [-.30, -.18, -.12, -.12, .12, .46]); G = np.linspace(.99, 0, 14)[:, None]; V_ = low + (1 - low) * G; A_ = np.broadcast_to(A, V_.shape); w_ = ss(.35, .85, V_)[..., None]; P = per.on(A_, V_, h, -.012 * per.size) * w_ + per.skin(A_, V_, .03 * per.size) * (1 - w_); s.write(dict(id=f"{s.id} 下地", kind="sheet", lines=[P[:, j].round(2).tolist() for j in range(len(A))], closed=True, zone="C1", thick=2, groove=0, bulge=0, order=0, cast=0, flat=1))
    return dict(できた束=s.made)


def gathered(doc, q, hair):
    s = Maker(doc, q, hair); s.clean(); K = dirn(*q["knot"]); E = np.array([[a, float(hairline(a, s)) + float(q.get("inset", 0)) if e is None else e] for a, e in q["edge"]], float); E = np.vstack([E, E[:1]]) if q.get("close") else E; g = np.linspace(0, 1, 13); D = np.concatenate([unit(dirn(*a)[None] * (1 - g)[:, None] + dirn(*b)[None] * g[:, None]) for a, b in zip(E[:-1], E[1:])]); n = int(q["n"]); d = np.r_[0, np.cumsum(np.linalg.norm(np.diff(D, axis=0), axis=1))]; at = (np.arange(n) + .5) / n * d[-1] if not q.get("close") else np.arange(n) / n * d[-1]; D = unit(np.stack([np.interp(at, d, D[:, c]) for c in range(3)], 1)); off, bulge = float(q.get("off", 14)), float(q.get("puff", 9)); P = []; rng = dice(doc.get("seed", 1), s.id); base = float(q.get("low", 2.5))
    loop = D if q.get("close") else np.vstack([D, K]); mid = np.cross(loop, np.roll(loop, -1, 0)).sum(0); mid = unit(mid * np.sign(mid @ K + 1e-9)); comb = float(q.get("comb", .4))      # 集める範囲の真ん中。反対側へ回る束が、顔の前を通らないように
    e1 = unit(np.cross(mid, [0, 0, 1.] if abs(mid[2]) < .9 else [1., 0, 0])); e2 = np.cross(mid, e1); G = np.linspace(0, .985, 21)
    def flat(p): a = np.stack([p @ e1, p @ e2], -1); n_ = np.linalg.norm(a, axis=-1, keepdims=True); return a / np.maximum(n_, 1e-9) * np.arctan2(n_, (p @ mid)[..., None])      # 範囲の真ん中から、頭の丸みを平らに開いた図。この上の線は、交わらずに結び目へ集まる
    k_ = flat(K)
    for u in D:
        a = flat(u); b = (a + k_) / 2 * (1 - comb) + a * .5 * comb; F = ((1 - G) ** 2)[:, None] * a + (2 * G * (1 - G))[:, None] * b + (G ** 2)[:, None] * k_; t = np.linalg.norm(F, axis=1, keepdims=True); U = unit(np.cos(t) * mid + np.sin(t) * (F / np.maximum(t, 1e-9) @ np.stack([e1, e2]))); w = np.arccos(np.clip(u @ K, -1, 1)); P.append(s.on(U) + U * (base + (off * .75 - base) * G ** 3 + bulge * np.sin(np.pi * G ** .8) * min(1, w / .9))[:, None])
    if q.get("face", True): s.write(dict(id=s.id, kind="sheet", lines=[p.round(2).tolist() for p in P], closed=bool(q.get("close", False)), zone=q.get("zone", "C1"), thick=float(q.get("thick", 3)), groove=float(q.get("groove", .9)), bulge=float(q.get("bulge", .8)), order=int(q.get("order", 0)), seam=float(q.get("seam", 1)), shade=float(q.get("shade", 0)), mirror=s.mirror)); return dict(できた束=s.made)
    P = np.stack(P); W = _spread(np.concatenate([P[-1:], P, P[:1]]))[1:-1] if q.get("close") else _spread(P); W = np.clip(W * float(q.get("wide", 1.5)), float(q.get("least", 9)), float(q.get("most", 130)))
    for i in range(n): s.put(f"{s.id} {i + 1}", P[i], W[i], order=int(q.get("order", 0)) + i % 2, taper=1, cuts=0, sink=q.get("sink", .03))
    return dict(できた束=s.made)


def cap(doc, q, hair):
    s = Maker(doc, q, hair); s.clean(); n = int(q.get("n", 40)); az = np.arange(n) / n * 360 - 180; c = dirn(*q.get("from", [0, 82])); U = dirn(az, hairline(az, s) + float(q.get("inset", 2))); g = np.linspace(.02, 1, 12)[:, None]; lift = float(q.get("lift", 2.2)); L = []
    for u in U: w = np.arccos(np.clip(u @ c, -1, 1)); D = unit(np.sin((1 - g) * w) * c + np.sin(g * w) * u); L.append(s.on(D, lift).round(2).tolist())
    s.write(dict(id=s.id, kind="sheet", lines=L, closed=True, zone=q.get("zone", "C1"), thick=float(q.get("thick", 1.4)), groove=0, bulge=0, order=0, shade=float(q.get("shade", .3)))); return dict(できた束=s.made)


def _rope(s, X, size, n, name, jit=.12, shade=None, spin=0., flare=0., sway=0., **more):
    """中心線 X のまわりへ、束を輪に並べる。spin 根元から毛先までに回る周、flare 毛先が外へ開く mm、sway 束ごとのうねり mm"""
    T, A, B = s.frame(X); u = np.linspace(0, 1, len(X)); r = _table(size, u, "size"); rng = dice(s.doc.get("seed", 1), name); m = 18; g = rng.uniform(.72, 1.3, n); g = np.cumsum(g) / g.sum(); c0 = np.r_[0, g[:-1]] / 2 + g / 2; wd = np.diff(np.r_[0, g])
    for i in range(n):
        e = 1 - rng.uniform(0, jit); k = np.linspace(0, e * (len(X) - 1), 240); t = k / (len(X) - 1); f = lambda M: np.stack([np.interp(k, np.arange(len(X)), M[:, a]) for a in range(3)], 1); c = 2 * np.pi * (c0[i] + spin * t) + sway / np.maximum(np.interp(k, np.arange(len(X)), r), 8) * ss(.1, .5, t) * np.sin(2 * np.pi * (t * rng.uniform(.9, 1.4) + rng.random())); N = unit(np.cos(c)[:, None] * f(A) + np.sin(c)[:, None] * f(B)); rr = np.interp(k, np.arange(len(X)), r) * (1 - .55 * ss(.6 * e, e, t)); out = flare * rng.uniform(.3, 1.) * ss(.72 * e, e, t) ** 1.5; P = f(X) + N * (rr + out)[:, None]; j = np.linspace(0, 239, m).astype(int); w = 2 * np.pi * rr[j] * wd[i] * 1.6; w = np.maximum(w, 6) * (1 - .88 * ss(.5, 1, np.linspace(0, 1, m))); s.put(f"{name} {i + 1}", P[j], w, twist=s.twist(P[j], N[j]), arc=np.clip(w ** 2 / (8 * np.maximum(rr[j], 5)), 0, .45 * w), order=0, sink=0, **{**dict(cuts=int(rng.random() < .5), fork=.8, taper=.7, tuck=1.2), **({} if shade is None else dict(shade=shade)), **more})


def _band(s, X, r, width):
    """結んだ所の帯：1周と少し巻く細い束"""
    if not width: return
    T, A, B = s.frame(X); c = X[2]; a = np.linspace(0, 2 * np.pi * 1.12, 15); N = np.cos(a)[:, None] * A[2] + np.sin(a)[:, None] * B[2]; P = c + N * (r + 4.) + T[2] * np.linspace(-1.5, 1.5, 15)[:, None]; s.put(f"{s.id} 帯", P, np.full(15, float(width)), twist=s.twist(P, N), arc=np.zeros(15), thick=2.6, relief=0, ribs=0, cuts=0, round=0, bulge=.8, tuck=.6, taper=1, sink=0, shade=.2, dye=s.q.get("tie", "#3a3438"), order=0, rows=120)


def tail(doc, q, hair):
    s = Maker(doc, q, hair); s.clean(); size = q.get("size", [[0, 9], [.14, 24], [.45, 30], [.8, 22], [1, 5]]); X = s.path(q, max(v for _, v in size) * .8); n = int(q.get("n", 7)); sp = float(q.get("spin", .3)); _rope(s, X, size, n, s.id, float(q.get("jit", .16)), spin=sp, flare=float(q.get("flare", 12)), sway=float(q.get("sway", 6))); _rope(s, X[: int(len(X) * .84)], [[a, b * .5] for a, b in size[:-1]] + [[1, 2]], max(3, n // 2), s.id + " 内", .05, shade=.3, spin=sp, cuts=0); _band(s, X, size[0][1], q.get("band", 9)); rng = dice(doc.get("seed", 1), s.id + "/ほつれ")
    for i in range(int(q.get("loose", 2))):      # 本体から少し離れて垂れる、細い束
        T, A, B = s.frame(X); c = 2 * np.pi * (i / max(int(q.get("loose", 2)), 1) + rng.uniform(0, .3)); e = rng.uniform(.80, 1.); k = np.linspace(4, e * (len(X) - 1), 18).astype(int); t = k / (len(X) - 1); N = unit(np.cos(c + 1.2 * t)[:, None] * A[k] + np.sin(c + 1.2 * t)[:, None] * B[k]); P = X[k] + N * (_table(size, t, "size") + 2 + 16 * ss(.15, .55, t) * (1 - .5 * ss(.7, 1, t)))[:, None]; w = 13 * np.minimum(1, .4 + 4 * t) * (1 - .9 * ss(.45, 1, t / e)); s.put(f"{s.id} ほつれ {i + 1}", P, w, twist=s.twist(P, N), order=0, sink=0, cuts=0, taper=.7, tuck=.8, relief=0)
    return dict(できた束=s.made)


def hang(doc, q, hair):
    s = Maker(doc, q, hair); s.clean(); w = float(q.get("width", 40)); X = s.path(q, w * .64); L = np.linalg.norm(np.diff(X, axis=0), axis=1).sum(); brush = float(q.get("brush", 60)); k = int(len(X) * (1 - brush / L)); Y = X[:k]; s.write(dict(id=s.id, kind="braid", weave="plait", zone=q.get("zone", "C2"), points=_even(Y, 14).round(2).tolist(), width=w, turns=round(float(q.get("turns", (L - brush) / (w * 2.1))), 2), relief=float(q.get("relief", 2.2)), taper=.10, mirror=s.mirror, shade=float(q.get("shade", 0)), order=0)); s.mirror = bool(q.get("mirror", False))
    r = w * .22; _rope(s, X[k - 3:], [[0, r], [.35, r * 1.5], [1, 3]], 5, s.id + " 先", .3); s_id, s.id = s.id, s.id + " 下"; _band(s, X[k - 5:], r + 1, q.get("band", 8)); s.id = s_id; return dict(できた束=s.made)


def bun(doc, q, hair):
    s = Maker(doc, q, hair); s.clean(); K = dirn(*q["knot"]); r = float(q.get("r", 36)); c = s.on(K, q.get("off", r * .62))[0]; a = np.cross(K, [0, 0, 1.]); e1 = unit(a if np.linalg.norm(a) > .2 else np.cross(K, [0, 1., 0])); e2 = np.cross(K, e1); n = int(q.get("n", 5)); turns = float(q.get("turns", 1.15)); flat = float(q.get("flat", .86)); g = np.linspace(0, 1, 15)
    for lay, (k, rr, sh) in enumerate(((n, 1., 0.), (max(3, n - 1), .8, .5))):
        for i in range(k):
            th = np.radians(118 - 112 * g ** 1.1); f = 2 * np.pi * (i / k + lay * .13 + turns * g); N = np.sin(th)[:, None] * (np.cos(f)[:, None] * e1 + np.sin(f)[:, None] * e2) + np.cos(th)[:, None] * K * flat; P = c + r * rr * N; w = r * rr * (.52 + .62 * np.sin(np.pi * np.clip(g * .92 + .04, 0, 1)) ** .8) * 5 / k; s.put(f"{s.id} {'内 ' if lay else ''}{i + 1}", P, w, twist=s.twist(P, unit(N)), arc=np.clip(w ** 2 / (8 * r), 0, .4 * w), order=0, sink=0, shade=sh, rows=110, **{**dict(cuts=0, taper=.9, bulge=r * .10, tuck=r * .13, relief=1.6, ribs=2, round=1), **{x: q[x] for x in ("cuts", "bulge", "tuck", "relief", "ribs", "round", "taper") if x in q}})
    if q.get("band", 8):      # 根元の留め
        a = np.linspace(0, 2 * np.pi * 1.1, 17); N = np.cos(a)[:, None] * e1 + np.sin(a)[:, None] * e2; P = c - K * r * .42 + N * r * .86; s.put(f"{s.id} 帯", P, np.full(17, float(q.get("band", 8))), twist=s.twist(P, N), arc=np.zeros(17), thick=2.6, relief=0, ribs=0, cuts=0, round=0, bulge=.8, tuck=.6, taper=1, sink=0, shade=.2, dye=q.get("tie", "#3a3438"), order=0, rows=140)
    return dict(できた束=s.made)


def drill(doc, q, hair):
    s = Maker(doc, q, hair); s.clean(); size = q.get("size", [[0, 10], [.1, 30], [.35, 34], [.5, 30], [1, 9]]); X = s.path(q, max(v for _, v in size)); a = float(q.get("start", .35)); T, A, B = s.frame(X); u = np.linspace(0, 1, len(X)); d = np.r_[0, np.cumsum(np.linalg.norm(np.diff(X, axis=0), axis=1))]; r = _table(size, u, "size"); pitch = float(q.get("pitch", 46)); k = int(q.get("n", 1)); way = -1 if q.get("left") else 1
    i0 = int(max(a - .10, 0) * (len(X) - 1)); up = int(min(a + .14, 1) * (len(X) - 1)); z = u[:up] / u[up - 1]
    if a > .05 and q.get("top", 6): _rope(s, X[:up], [[float(v), float(w)] for v, w in zip(np.linspace(0, 1, 9), np.interp(np.linspace(0, 1, 9), z, r[:up] * (1 - .35 * ss(.6, 1, z))))], int(q.get("top", 6)), s.id + " 上", .10, spin=.35 * way, sway=4)
    X, A, B, d, r = X[i0:], A[i0:], B[i0:], d[i0:] - d[i0], r[i0:]; v = d / d[-1]; p_ = pitch * np.clip(r / r.max(), .5, 1); f = 2 * np.pi * np.cumsum(np.r_[0, np.diff(d) / ((p_[1:] + p_[:-1]) / 2)]); m = min(170, max(24, int(f[-1] / (2 * np.pi) * 12))); j = np.interp(np.linspace(0, f[-1], m), f, np.arange(len(X))); at = lambda M: np.stack([np.interp(j, np.arange(len(X)), M[:, c]) for c in range(3)], 1); rr, ff, pp = (np.interp(j, np.arange(len(X)), y) for y in (r, f, p_)); g = np.linspace(0, 1, m); rr = rr * (.62 + .38 * ss(0, .14, g))
    for i in range(k): c = way * ff + 2 * np.pi * i / k; N = np.cos(c)[:, None] * at(A) + np.sin(c)[:, None] * at(B); w = np.clip(pp / k * float(q.get("wide", .92)), 5, 200) * (.35 + .65 * ss(0, .12, g)) * (1 - .75 * ss(.86, 1, g)); P = at(X) + N * rr[:, None]; s.put(f"{s.id} {i + 1}", P, w, twist=s.twist(P, N, 900), arc=np.zeros(m), order=0, sink=0, cuts=0, taper=.9, bulge=float(q.get("bulge", 3)), tuck=float(q.get("tuck", 1.5)), relief=1.6, ribs=q.get("ribs", 1), thick=float(q.get("thick", 3.5)), rows=min(400, int(m * 2.4)), **({"cel": 1} if (doc.get("paint") or {}).get("ramp") else {}))
    _rope(s, X, [[0, float(r[0] * .45)], [.5, float(r.max() * .42)], [1, 2]], 3, s.id + " 芯", .02, shade=float(q.get("core", .75))); X0 = s.path(q, max(v for _, v in size)); _band(s, X0, size[0][1], q.get("band", 9)); return dict(できた束=s.made)


MAKE = dict(fit=fit, cap=cap, cover=cover, gathered=gathered, tail=tail, hang=hang, bun=bun, drill=drill)
KEYS = dict(fit={"bands", "carve", "knots", "pair", "cheek", "core", "low", "flicks", "hull", "skull", "leaves", "sheet", "row", "reach"}, cap={"from", "n", "inset", "lift"}, cover={"from", "az", "n", "end", "lift", "leave", "flow", "slant", "wave", "jit", "layers", "wide", "least", "most", "tip", "thin", "points", "phase", "rag", "behind", "set", "hook", "lane"}, gathered={"knot", "edge", "n", "close", "off", "puff", "wide", "least", "most", "inset", "low", "comb", "face", "groove"},
            tail={"knot", "off", "out", "end", "turn", "lean", "via", "wave", "size", "n", "jit", "band", "tie", "spin", "flare", "sway", "loose"}, hang={"knot", "off", "out", "end", "turn", "lean", "via", "wave", "width", "turns", "brush", "band", "tie", "line"}, bun={"knot", "off", "r", "n", "turns", "flat", "band", "tie"}, drill={"knot", "off", "out", "end", "turn", "lean", "via", "wave", "size", "pitch", "n", "left", "band", "tie", "start", "top", "wide", "line", "core"})
NEED = dict(fit=("hull", "leaves", "sheet", "row"), cap=(), cover=(), gathered=("knot", "edge", "n"), tail=("knot", "end"), hang=("knot", "end"), bun=("knot",), drill=("knot", "end"))


def run(doc, q, hair):
    op = q["op"]; ok = KEYS[op] | {"op", "raw", "note", "long"} | (WORDS - {"kind", "parent", "section", "from", "edit", "weave", "closed"}) | set(NUM["panel"]) | LISTS["panel"] - {"points", "twist", "arc"}; x = set(q) - ok; lack = [k for k in NEED[op] if k not in q and not ("line" in q and k in ("knot", "end"))]
    if x: raise ValueError(f"{op} に知らない項目があります：{'、'.join(sorted(x))}（使えるのは {'、'.join(sorted(KEYS[op]))} と、束の項目）")
    lack += [k for k in ("az", "n") if k not in q] if op == "cover" and "set" not in q else []
    if lack: raise ValueError(f"{op} には {'、'.join(lack)} が要ります")
    return MAKE[op](doc, q, hair)
