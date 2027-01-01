# Copyright (c) 2026 Lida
"""既成毛髪構造基盤型・仮想理美容モデリング法（Virtual Hairdressing-Based Modeling、VHBM）。
1本の髪を根元から毛先まで通した束で頭を覆い、同じ束・同じ長さのまま、下ろす・結ぶ・ほどく・丸める・切るを、美容師の手順のように行う。

    固定の作り方（手順の combed・slick・tube、gathered・tail・bun）   結んだ形を、そのまま作る。絵に合わせやすい
    結ぶ作り方（strands → tie → untie）                               下ろした髪を作ってから結ぶ。結び目の場所・尾の形・本数を、あとから何度でも変えられる
    見本や手順の髪型は {"op":"style","name":"ポニーテール","way":"結ぶ"} のように、作り方を選んで着せられる（"固定"・"結ぶ"・"下ろす"）。結び目・尾の道筋・太さ・色は、固定の手順から引き継ぐ

strands  通しの束で頭を覆う
         {"op":"strands","id":"毛","length":420,"rows":[["生え際",0,20],["中",0.42,12],["頂",0.8,8]],"part":[180,62]}
         length 根元から毛先までの長さ mm（数1つか [[az, 長さ], …]）、rows は [段の名前, 生え際 0〜つむじ 1 の位置, 本数]。生え際の段が、結んだとき外側に見える
         part  分け目の頂点 [az, el]。下ろしたとき、束はここから離れる向きへ倒れて垂れる。"後ろ" と書くと、前と横の髪を後ろへ流して背中へ垂らす。skip は髪を生やさない向きの範囲 [[az0, az1], …]（別に作る前髪の所など）
         lift  頭の面からの浮き mm（既定 5。前髪や横髪を上に重ねるときは、小さくする）
         seam  二つ結びの分け目の向き [0]（真後ろ）や [0, 180]。分け目の両側に、根元を縦に並べた束を seams 本ずつ足す。gap は、分け目のすき間の片側（度、既定 2.5）
         edge  根元の線 [[az, el], …]（省くと生え際。前髪や横髪を別に作るときは、その後ろの線を書く）
tie      束を結ぶ
         {"op":"tie","ids":["毛"],"knot":[0,38],"off":16,"r":13,"out":[0,30],"band":9,"tail":{"spin":0.1,"size":[[0,1],[0.25,2.1],[1,0.5]]}}
         ids は名前の頭、from は集める向きの範囲 [[az0, az1], …]（省くと全部。二つ結びは左右で2回）、knot 結び目の向き、off 頭の面からの離れ mm、r 結び目の太さ mm
         out 尾が出る向き、fall 尾が真下を向くまでの長さ mm、via 尾の通り道 [[前, 左, 高さ], …] mm（毛先まで）、pull 髪の張り 0〜1（小さいほど、頭からふくらむ）
         size は尾の太さ [[0〜1, 結び目の太さの倍率], …]（[0〜1, 前後の倍率, 左右の倍率] も可）、flare 毛先の広がり mm、keep 残す後れ毛の割合 0〜1（下ろしたまま残す）
         trim  結び目から毛先までの長さ mm。書くと、束をこの長さに切りそろえる（ほどいたときの長さも変わる）。hues は尾の色 [[尾のまわりの角度, [[0〜1, "#rrggbb"], …]], …]
         bun   結んだ先で、お団子を作る。way で作り方を選ぶ
               {"way":"巻く","r":60,"flat":0.8,"twist":2.5,"n":7,"loose":0.4}   美容師の基本の手順。毛束を twist 回ねじり、結び目のまわりへ同じ向き（spin 時計・反時計）に巻き、毛先を下へ隠す。何周巻くかは、髪の長さと r（横の半径 mm）から決まる。loose は、ふんわり崩す度合い 0〜1
               {"way":"折り返す","r":60,"flat":0.8,"n":11,"turn":0.1,"gather":[180,-10]}   毛束を扇に広げ、上を越えて反対側へ折り返す。筋が1点から広がって見える。gather 束が集まる側 [結び目から見た向き 0 後ろ・180 前, 上下 度]
cut      切る {"op":"cut","ids":["横髪"],"z":-130,"curl":10}。いちばん長い束の毛先が、頭の中心から z mm の高さで終わる長さにする。毛先の細りと、束ごとの長さの差は残る。curl 毛先を内へ曲げる量 mm（負で外へ）。結んでいる間に切った束は、untie で元の長さに戻る
untie    ほどく {"op":"untie","ids":["毛"]}。下ろした形へ戻る（束の名前・長さ・色はそのまま）
rest     固定の作り方で仕上げた髪を、形を変えずに、結べる髪にする
         {"op":"rest","id":"毛","of":["覆い","後ろ髪","後ろ束","頭頂"],"edge":[[-180,64],[-110,2]],"rows":[…]}
         of の束を「下ろした形」として覚える（見た目は1つも変わらない）。of と edge を省くと、束の形から自動で決める：顔の横より前へ垂れる束（前髪・横髪・もみあげ）を残し、ほかを全部覚える（決め方は arrange.py）。tie で、頭全体に根元を持つ通しの束に組み替わり、untie で、覚えた束がそのまま戻る
         長さは書かない。覚えた髪の、頭に沿う長さと、頭を離れてから毛先までの長さから決まる。rows・edge・skip・crown・lift は strands と同じ
髪型の名前だけで結ぶときは {"op":"arrange","style":"お団子"}（ポニーテール・ツインテール・低い結び・お団子・下ろす。arrange.py）。揺れも付け直す

束は "born"（根元の範囲）・"length"・"way" を持つので、結んでほどいても元に戻る。となり合う束は根元の点を共有し、どの形でも縁がそろう。結んだ束も、ほかの束と同じように1本ずつ直せる（結び直すと計算し直す）"""
import copy

import numpy as np
from scipy.ndimage import gaussian_filter1d
from .cover import DOWN, Maker, _band, _table, dice, dirn, hairline, ss, unit
from .data import without

GROWN = ("part", "edge", "crown", "lift"); M, K, IN, OUT = 40, 5, 26, 44                              # 束1本の点の数（根元 → 毛先、幅の向き）、結び目まで・尾の点の数
ROWS = [["生え際", 0, 20], ["中", .42, 12], ["頂", .8, 8], ["つむじ", .97, 6]]


def _within(m, a, b): return b - a >= 360 or (m - a) % 360 <= (b - a) % 360


def _on(s, U, off=0.): return s.on(U, 0.).reshape(U.shape) + U * np.asarray(off, float)[..., None] if np.ndim(off) else s.on(U, off).reshape(U.shape)


def _arc(P): return np.concatenate([np.zeros((len(P), 1)), np.cumsum(np.linalg.norm(np.diff(P, axis=1), axis=2), 1)], 1)


def _along(P, d, t):
    """線の束 P (n,m,3) を、道のり d の上の t (n,k) で読む"""
    return np.stack([np.stack([np.interp(t[i], d[i], P[i, :, c]) for c in range(3)], 1) for i in range(len(P))])


def _root(s, q, az, g):
    """根元の向き。az は向き、g は生え際 0〜つむじ 1"""
    az, g = (np.asarray(x, float).ravel() for x in np.broadcast_arrays(az, g)); c = dirn(*(q.get("crown") or (q["part"] if isinstance(q.get("part"), (list, tuple)) else [0, 78])))
    if q.get("edge"): e = np.array(sorted([float(a), float(b)] for a, b in q["edge"])); el = np.interp((az + 180) % 360 - 180, np.r_[e[:, 0] - 360, e[:, 0], e[:, 0] + 360], np.tile(e[:, 1], 3))
    else: el = hairline(az, s) + 1.5
    u = dirn(az, el); w = np.arccos(np.clip(u @ c, -1, 1)); return unit((np.sin((1 - g) * w)[:, None] * u + np.sin(g * w)[:, None] * c) / np.maximum(np.sin(w), 1e-3)[:, None])


def _over(s, q, V, G, c=22.):
    """結び目へ向かう線 V (n,m,3) が顔やうなじへ下りないように、根元の線より上へなだらかに寄せる。並びの順は変えない"""
    az = np.degrees(np.arctan2(V[..., 1], -V[..., 0])); el = np.degrees(np.arcsin(np.clip(V[..., 2], -1, 1))); d = el - np.degrees(np.arcsin(np.clip(_root(s, q, az, 0.)[:, 2], -1, 1))).reshape(az.shape); up = np.where(d < c, c * np.exp((np.minimum(d, c) - c) / c) - d, 0) * ss(0, .2, G) * (1 - ss(.8, 1, G)); return dirn(az.ravel(), (el + up).ravel()).reshape(V.shape)


def _fibers(s, q, L):
    """束ごとに K 本の線の根元 → (n·K, 3)"""
    B = np.array([(l["born"] + l["born"][2:3])[:5] for l in L], float);      # [向き0, 向き1, 高さ, 段]。5つ目があれば、高さも 根元の左端 → 右端 で変わる
    k = np.linspace(0, 1, K); return _root(s, q, B[:, :1] + (B[:, 1:2] - B[:, :1]) * k, B[:, 2:3] + (B[:, 4:5] - B[:, 2:3]) * k)


def _claw(P, t, claw, bias, lap=.05):
    """K 本の線 (K,m,3) → 毛先へ細める。両側から同じだけ細めず、片方の縁を続けて鎌の形にする"""
    x = np.clip((t - (1 - claw)) / claw, 0, 1); w = 1 - x ** 1.25 * .985; c = np.clip(.5 + bias * x ** .8, w / 2, 1 - w / 2); k = np.linspace(-.5, .5, K)[:, None] * (1 + 2 * lap * (1 - x)); u = np.clip(c + k * w, -lap, 1 + lap) * (K - 1); i = np.clip(u.astype(int), 0, K - 2); f = (u - i)[..., None]; j = np.arange(P.shape[1]); return P[i, j] * (1 - f) + P[i + 1, j] * f


def _write(s, l, P, N, order, t, claw, bias, **more):
    """P (K,m,3) の面を1束として書く。N は外向き"""
    X = _claw(P, t, claw, bias); n = np.cross(np.gradient(X.transpose(1, 0, 2), axis=0), np.gradient(X.transpose(1, 0, 2), axis=1)); face = 1 if (n * N.transpose(1, 0, 2)).sum() > 0 else -1; keep = {k: l[k] for k in ("born", "length", "way", "dye", "zone") if k in l}
    s.write({**dict(id=l["id"], kind="leaf", zone="C1", lines=X.round(2).tolist(), flat=1, seam=.5, face=face, thick=4, bulge=.6, tuck=.6, relief=.8, rows=64, soft=.35, carve=3.2, grain=15., body=.16, swell=.2, order=order), **{k: v for k, v in s.q.items() if k in ("shade", "carve", "grain", "body", "swell", "thick", "seam") and not isinstance(v, list)}, **more, **keep})


def _drop(X, L, D):
    """頭を離れる所 X[-1] から、毛先まで垂らす。D は離れる向き"""
    e = ss(0, 60, np.arange(int(L / 4) + 2) * 4.)[:, None]; p = np.vstack([X, X[-1] + np.cumsum(4 * unit(D * (1 - e) + DOWN * e), 0)])[None]; return _along(p, _arc(p), np.linspace(0, L, M)[None])[0]


def _sweep(U):
    """根元の向き U が、うなじからどれだけ離れているか（度。耳 90、つむじ 110、額 160 前後）。前の髪ほど、後ろの髪の上に重なる"""
    return np.degrees(np.arccos(np.clip(U @ dirn(0, -20), -1, 1)))


def _swept(s, U, L, lift, narrow=.8):
    """前髪を残して下ろした線：頭の上を後ろへ回り、いちばん後ろの広い所から背中へ垂れる。U は1束3本ずつ (n,3) → (n,M,3)"""
    y, z, h = U[:, 1], U[:, 2], _sweep(U); f0 = np.degrees(np.arctan2(np.maximum(z, 0), -U[:, 0])); y1 = narrow * y; z1 = np.clip(np.minimum(z - .12, -.09), -.62, 0); T = np.stack([-np.sqrt(np.maximum(1 - y1 * y1 - z1 * z1, .02)), y1, z1], 1); T = unit(T); g = np.linspace(0, 1, 46); f1 = np.degrees(np.arctan2(T[:, 2], -T[:, 0])); f = np.radians(f0[:, None] + (f1 - f0)[:, None] * g); Y = y[:, None] + (T[:, 1] - y)[:, None] * ss(0, 1, g); C = np.sqrt(np.maximum(1 - Y * Y, 1e-6)); D = np.stack([-C * np.cos(f), Y, C * np.sin(f)], -1)
    turn = (ss(.2, .75, np.sqrt(np.maximum(1 - y * y, 0))) * ss(0, .35, z))[:, None, None]; D = unit(D * turn + unit(U[:, None] * (1 - g)[None, :, None] + T[:, None] * g[None, :, None]) * (1 - turn)); up = lift * (.6 + h / 30); X = _on(s, D, lift / 2 + (up - lift / 2)[:, None] * ss(0, .16, g))
    P = np.stack([_drop(x, n, unit(unit(x[-1] - x[-3]) * .5 + DOWN * .5)) for x, n in zip(X, L)]).reshape(-1, 3, M, 3); return np.concatenate([_clear(s, x, -1., 8. + float(v.mean()) / 18) for x, v in zip(P, h.reshape(-1, 3))])


def _down(s, U, L, q, lift, k):
    """下ろした線：分け目から離れる向きへ頭に沿い、いちばん広い所から真下へ垂れる。U (n,3)、L (n) → (n,M,3)。3本で1束"""
    if q.get("part") == "後ろ": return _swept(s, U, L, float(q.get("lift", 5.)))
    P0 = dirn(*q.get("part", [180, 60])); t = unit(U - (U @ P0)[:, None] * P0 + 1e-6 * DOWN); w0 = np.arccos(np.clip(U @ P0, -1, 1)); w = w0[:, None] + (np.pi * .98 - w0)[:, None] * np.linspace(0, 1, 90); D = np.cos(w)[..., None] * P0 + np.sin(w)[..., None] * t[:, None]; X = _on(s, D, 3. + (lift - 3.) * ss(0, .5, w - w0[:, None])); r = np.where(D[..., 2] > -.66, np.linalg.norm(X[..., :2], axis=2), -1); J = np.maximum(r.argmax(1), 1); side = np.where(X[np.arange(len(X)), J, 0].reshape(-1, 3).mean(1) > 35, 1., -1.)      # 落ちる所が前なら胸の前へ、ほかは背中へよける
    P = np.stack([_drop(x[:j + 1], n, unit(x[j] - x[j - 1])) for x, j, n in zip(X, J, L)]).reshape(-1, 3, M, 3); return np.concatenate([_clear(s, x, v, 9. + 5 * k) for x, v in zip(P, side)])


def _cap(s, doc, V, H, L, high=3.5, near=12., far=36.):
    """残した前髪・横髪の付け根に、結ぶ髪をかぶせる。付け根のまわりだけ high mm 持ち上げ、離れるほどなだらかに戻す。結ぶ髪の始まりは持ち上げない（前髪の下から出る）。二つ結びの分け目は、前側を閉じる（開いたままだと、付け根の所で地肌が点々に見える）"""
    R = []
    for m in (doc.get("rest") or {}).values():
        for l in doc["locks"]:
            if l["id"] in m.get("long", {}) and l["kind"] not in ("panel", "sheet"):
                p = np.asarray([l["points"]] if "points" in l else l["lines"], float)[:, 0]; R += [p, p * [1, -1, 1]] if l.get("mirror") else [p]
    if not R: return H
    R = unit(np.concatenate(R)); r = np.linalg.norm(H, axis=-1); d = np.arccos(np.clip((V @ R.T).max(-1), -1, 1)) * r; w = 1 - ss(near, far, d); H = H + V * (high * w * ss(0, 10, _arc(H)))[..., None]; part = np.repeat([len(l["born"]) > 4 and abs(l["born"][0]) > 90 for l in L], K)
    if part.any(): y = H[part, :, 1]; H[part, :, 1] = y - np.sign((V[part, :, 1]).mean(1, keepdims=True)) * 8. * (1 - ss(near + 60, far + 80, d[part])) * np.exp(-np.abs(y) / 14)
    return H


def _clear(s, P, sd, gap, slope=.42, top=-95.):
    """1束の3本の線 (3,m,3) を、体に入らないように、同じ量だけ前（sd 1）か後ろ（-1）へ、手前からなだらかに曲げる"""
    if s.body is None: return P
    P = P.copy()
    for _ in range(8):
        m = (s.body.push(P / 1000 + s.C, float(sd), gap=gap / 1000) * 1000 * (P[..., 2] < top)).max(0)
        if m.max() < .6: break
        z = P[..., 2].mean(0); d = np.abs(z[:, None] - z[None]); m = np.maximum((m[None] - slope * d).max(1), 0) if len(z) < 400 else m; P[..., 0] += sd * gaussian_filter1d(m, 1.2, mode="nearest")
    return P


def _hang(s, L, q):
    """束の並びを、下ろした形で書く"""
    rows = sorted({l["born"][3] for l in L}); rng = dice(s.doc.get("seed", 1), s.id + "/毛先")
    for i, k in enumerate(rows):      # 下の段から順に。つむじに近い段ほど外側に重なる
        g = [l for l in L if l["born"][3] == k]; U = _fibers(s, q, g).reshape(len(g), K, 3)[:, ::2].reshape(-1, 3); P = _down(s, U, np.repeat([l["length"] for l in g], 3), q, float(q.get("lift", 5.)) * (1 + i), i).reshape(len(g), 3, -1, 3); x = np.linspace(0, 1, K)[None, :, None, None]; P = P[:, :1] * (1 - x) * (1 - 2 * x) + P[:, 1:2] * 4 * x * (1 - x) + P[:, 2:] * x * (2 * x - 1); t = np.linspace(0, 1, P.shape[2])
        for j, l in enumerate(g):
            l["way"] = {"tie": False, **{x_: q[x_] for x_ in GROWN if x_ in q}}; N = P[j] * [1, 1, .4]; _write(s, l, P[j], N, (2 * int(np.clip(_sweep(U[3 * j + 1]) / 50, 0, 2)) if q.get("part") == "後ろ" else 2 * i) + j % 2, t, .36, float(rng.choice([-1, 1])) * .4)


def strands(doc, q, hair):
    s = Maker(doc, q, hair); s.clean(); rng = dice(doc.get("seed", 1), s.id); L = []; skip = q.get("skip") or []
    for k, row in enumerate(q.get("rows") or ROWS):
        name, g, n = row[:3]; e = (np.arange(n + 1) + .5 * (k % 2)) / n * 360 - 180
        for i in range(int(n)):
            m = (e[i] + e[i + 1]) / 2
            if any(_within(m, a, b) for a, b in skip): continue
            size = float(_table(q.get("length", 420), np.array([m]), "length")[0]) * (1 - rng.uniform(0, float(q.get("jit", .06)))); L.append(dict(id=f"{s.id} {name} {i + 1}", born=[round(float(e[i]), 3), round(float(e[i + 1]), 3), round(float(g), 3), k], length=round(size, 1), way={}, **({"dye": row[3]} if len(row) > 3 else {})))
    for a in q.get("seam") or []:      # 分け目の両側に、根元を縦に並べる
        gap = float(q.get("gap", 2.5)); m = int(q.get("seams", 6)); g = np.linspace(0, 1, m + 1)
        for sd in (1, -1):
            n_ = f"{s.id} 分け目 {'後ろ' if abs(a) < 90 else '前'}{'左' if sd > 0 else '右'}"; L.append(dict(id=f"{n_} 端", born=[round(a - sd * gap, 2), round(a - sd * 22, 2), 0., len(q.get("rows") or ROWS), 0.], length=round(float(_table(q.get("length", 420), np.array([a]), "length")[0]), 1), way={}))      # 生え際の束の下へ入る端。無いと、結んだとき、生え際の束との間に地肌の筋が開く
            for i in range(m): L.append(dict(id=f"{n_} {i + 1}", born=[round(a - sd * gap, 2), round(a - sd * (gap - .1), 2), round(float(g[i]), 3), len(q.get("rows") or ROWS), round(float(g[i + 1]), 3)], length=round(float(_table(q.get("length", 420), np.array([a]), "length")[0]) * (1 - rng.uniform(0, float(q.get("jit", .06)))), 1), way={}))
    if not L: raise ValueError("strands で生やす所がありません。skip の範囲を狭くしてください")
    _hang(s, L, q); return dict(できた束=s.made, 作り方="結ぶ（下ろした形）")


def rest(doc, q, hair):
    """今の束を、下ろした形として覚える。束は変えない"""
    from . import arrange
    n, of = q.get("id", "毛"), q.get("of"); of = arrange.auto(doc, hair)["of"] if of is None else [of] if isinstance(of, str) else of; own = lambda i: any(i == a or i.startswith(a + " ") for a in of); L = [l for l in doc["locks"] if own(l["id"])]
    miss = [a for a in of if not any(l["id"] == a or l["id"].startswith(a + " ") for l in L)]
    if miss: raise ValueError(f"rest：of の「{'、'.join(miss)}」という束がありません")
    if any("born" in l for l in L): raise ValueError("rest：結べる束が of に入っています。rest は、固定の作り方で作った束に使います（通しの束は、そのまま tie できます）")
    if any(l["id"] == n or l["id"].startswith(n + " ") for l in doc["locks"]) or n in (doc.get("rest") or {}): raise ValueError(f"rest：「{n}」は、もう使っている名前です")
    W = []      # 頭を離れてから毛先までの長さ：下まで届く束の、うなじの高さから先
    for l in L:
        for P in ([l["points"]] if "points" in l and l["kind"] != "braid" else l.get("lines") or []):
            P = np.asarray(P, float); d = np.r_[0, np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))]
            if P[0, 2] > -60 > P[-1, 2]: W.append(d[-1] - float(np.interp(60, np.maximum.accumulate(-P[:, 2]), d)))
    if not W: raise ValueError("rest：of の中に、うなじより下まで届く束がありません。結ぶ長さがありません")
    drop = float(np.percentile(W, 75)); grow = {k: v for k, v in q.items() if k not in ("op", "id", "of", "note")}; grow.setdefault("edge", arrange.edge(doc, hair, {l["id"] for l in doc["locks"] if not own(l["id"])})); grow.setdefault("rows", copy.deepcopy(arrange.ROWS)); grow.setdefault("lift", 1.5); doc.setdefault("rest", {})[n] = dict(of=of, drop=round(drop, 1), grow=grow)
    return dict(覚えた束=len(L), 結ぶ束=of, 残す束=arrange.short([l["id"] for l in doc["locks"] if not own(l["id"])], ()), 頭を離れてからの長さ=f"{drop:.0f} mm", 次に='{"op":"tie","ids":["%s"],"knot":[向き, 高さ]} で結べます' % n)


def _wake(doc, n, hair):
    """rest で覚えた髪を、通しの束に組み替える。覚えた束は doc["rest"] の中へしまう"""
    m = doc["rest"][n]; own = lambda i: any(i == a or i.startswith(a + " ") for a in m["of"]); m["locks"] = [[i, l] for i, l in enumerate(doc["locks"]) if own(l["id"])]
    for k in ("sway", "view"):      # しまった束だけを指す揺れ・向きの組も、一緒にしまう
        if doc.get(k): m[k] = copy.deepcopy(doc[k])
    m["over"] = {l["id"]: l["over"] for l in doc["locks"] if l.get("over")}      # 重なりの順も、しまった束の名前を含む形のまま覚える
    doc.update(without(doc, lambda l: own(l["id"]))); s = Maker(doc, {"op": "strands", "id": n}, hair); q = {"part": "後ろ", "lift": 2., **m["grow"], "id": n, "op": "strands", "length": 300}; strands(doc, q, hair)
    for l in doc["locks"]:
        if "born" in l and l["id"].startswith(n + " "): U = _fibers(s, q, [l])[K // 2:K // 2 + 1]; l["length"] = round(float(np.radians(_sweep(U)[0]) * s.rad(U)[0] + m["drop"]) * (1 - .06 * dice(doc.get("seed", 1), l["id"]).uniform()), 1)


    _under(doc, s, n, m)


def _under(doc, s, n, m):
    """結んだ髪と、残した前髪・横髪の境目を整える。向きの順に、結んだ髪 → 残した髪 と並べ、残した束（panel）は必ず結んだ髪の外に重ねる。同じ高さで食い込むと、境目がぎざぎざになる。重なりの順を持てない束は、付け根を結んだ髪の下へなだらかに沈める。元の形は覚えておき、ほどくと戻る"""
    doc["locks"].sort(key=lambda l: not l["id"].startswith(n + " ")); rows = list(dict.fromkeys(l["id"].rsplit(" ", 1)[0] for l in doc["locks"] if l["id"].startswith(n + " ") and "born" in l)); base = []      # base：残した束の下敷きの面。結ぶと、下敷きの上へ束を押し上げていた髪が無くなるので、下敷きの上にも重ねる
    e = np.array(sorted(m["grow"]["edge"]), float) if m["grow"].get("edge") else None
    for i, l in enumerate(doc["locks"]):
        P = [l["points"]] if "points" in l else l.get("lines"); reach, deep = 42., 5.
        if P is None or l["kind"] == "braid" or "born" in l or l["id"].startswith(n + " "): continue
        P = np.asarray(P, float); C = P.mean(0); a, el = float(np.degrees(np.arctan2(C[0, 1], -C[0, 0]))), float(np.degrees(np.arctan2(C[0, 2], np.hypot(*C[0, :2])))); line = float(np.interp((a + 180) % 360 - 180, np.r_[e[:, 0] - 360, e[:, 0], e[:, 0] + 360], np.tile(e[:, 1], 3))) if e is not None else float(np.ravel(hairline(np.array([a]), s))[0])
        if l["kind"] == "panel" and max(el, float(np.degrees(np.arcsin((C[:, 2] / np.linalg.norm(C, axis=1)).max())))) > line - 12: m.setdefault("long", {})[l["id"]] = copy.deepcopy(l); l["over"] = [*rows, *base, *(l.get("over") or [])]; continue
        if el < line - 3: continue
        if l["kind"] == "sheet": base.append(l["id"])
        else: reach, deep = 60., -6.      # 絵から起こした束は、付け根に結ぶ髪がかぶさる（_cap）ので、浅く長く沈める。深く沈めると、表へ出たあとに急に盛り上がって、切り株のような段になる
        d = np.r_[0, np.cumsum(np.linalg.norm(np.diff(C, axis=0), axis=1))]; w = np.clip(1 - d / min(reach, d[-1] * .4), 0, 1) ** 1.6; R = np.linalg.norm(P, axis=2); u = P / R[..., None]; to = np.minimum(R, s.rad(u.reshape(-1, 3)).reshape(R.shape) - deep); X = (u * (R + (to - R) * w[None])[..., None]).round(2)
        m.setdefault("long", {})[l["id"]] = copy.deepcopy(l); l.update({"points": X[0].tolist()} if "points" in l else {"lines": X.tolist()})


def _sleep(doc, n):
    """覚えた束を、元の場所へ戻す"""
    m = doc["rest"][n]; doc["locks"] = [l for l in doc["locks"] if not l["id"].startswith(n + " ")]
    for i, l in m.pop("locks"): doc["locks"].insert(min(i, len(doc["locks"])), l)
    long = m.pop("long", {}); doc["locks"] = [long.get(l["id"], l) for l in doc["locks"]]
    for k in ("sway", "view"):
        if k in m: doc[k] = m.pop(k)
    O = m.pop("over", {})
    for l in doc["locks"]:
        if l["id"] in O: l["over"] = O[l["id"]]


def pick(doc, q):
    ids = q.get("ids") or []; ids = [ids] if isinstance(ids, str) else ids; L = [l for l in doc["locks"] if "born" in l and (not ids or any(l["id"] == i or l["id"].startswith(i + " ") for i in ids))]
    if not L: raise ValueError("結べる束がありません。結べるのは、strands で作った、根元から毛先まで通った束だけです（固定の作り方で作った髪は、結び直せません。見本の髪型なら、style に \"way\":\"結ぶ\" を書くと作り直せます）")
    if q.get("from"): L = [l for l in L if any(_within((l["born"][0] + l["born"][1]) / 2, a, b) for a, b in q["from"])]
    if not L: raise ValueError("from の範囲に、束の根元がありません")
    return L


def _axis(s, q, k, L):
    """尾の中心線。結び目から out へ出て、真下へ垂れる。長さ L"""
    P0 = s.on(k, float(q.get("off", 16)))[0]; D = dirn(*(q.get("out") or q["knot"]))
    if q.get("via"):
        from scipy.interpolate import CubicSpline
        Q = np.vstack([P0, np.asarray(q["via"], float)]); d = np.r_[0, np.cumsum(np.linalg.norm(np.diff(Q, axis=0), axis=1))]; X = CubicSpline(d, Q, bc_type=((1, D), "natural"))(np.linspace(0, d[-1], 260)); e = np.linalg.norm(np.diff(X, axis=0), axis=1).sum()
        if e < L: X = np.vstack([X, X[-1] + unit(X[-1] - X[-6]) * np.linspace(3, L - e + 3, 40)[:, None]])
    else:
        f = float(q.get("fall", 110)); grow = float(q.get("rise", 0)); e = ss(grow, grow + f, np.arange(int(L / 3) + 2) * 3.)[:, None]; X = np.vstack([P0, P0 + np.cumsum(3 * unit(D * (1 - e) + DOWN * e + 1e-6), 0)])
    X = _along(X[None], _arc(X[None]), np.linspace(0, L, 260)[None])[0]; size = max(float(q.get("r", 13)) * max(v[1:]) for v in (q.get("tail") or {}).get("size", [[0, 1.], [1, 2.]]))
    if s.body is not None and not q.get("free"):
        from scipy.ndimage import maximum_filter1d
        sd = 1. if X[len(X) // 2:, 0].mean() > -20 else -1.
        for _ in range(8):
            m = np.max([s.body.push((X + [0, e * size, 0]) / 1000 + s.C, sd, gap=size * (1 - e * e) ** .5 / 1000 + .004) for e in (-.75, 0., .75)], 0) * 1000
            if m.max() < .5: break
            X = X + np.outer(gaussian_filter1d(maximum_filter1d(m, 41), 14, mode="nearest"), [sd, 0, 0])
    return X


def tie(doc, q, hair):
    for n, m in (doc.get("rest") or {}).items():
        if "locks" not in m and (not q.get("ids") or n in np.atleast_1d(q["ids"])): _wake(doc, n, hair)
    L = sorted(pick(doc, q), key=lambda l: (l["born"][3], l["born"][0])); s = Maker(doc, {"op": "tie", **q, "id": q.get("id") or L[0]["id"].split(" ")[0] + " 結び"}, hair); s.clean(); k = dirn(*q["knot"]); off, r = float(q.get("off", 16)), float(q.get("r", 13)); tail = q.get("tail") or {}; pull = float(q.get("pull", .8)); rng = dice(doc.get("seed", 1), s.id); spin, flare, claw = float(tail.get("spin", .1)), float(tail.get("flare", 8)), float(tail.get("claw", .42))
    if q.get("bun"): return _bun(doc, q, hair)
    size = np.array([[v[0], v[1], v[-1]] for v in tail.get("size", [[0, 1.], [.12, 1.7], [.4, 2.1], [.8, 1.5], [1, .5]])], float); wide = lambda x: np.stack([np.interp(x, size[:, 0], size[:, c]) for c in (1, 2)], -1); keep = float(q.get("keep", 0)); L = [l for l in L if not (keep and l["born"][2] == 0 and rng.random() < keep)]; n = len(L); grown = next((l["way"] for l in L if any(x in l["way"] for x in GROWN)), {}); grown = {x: grown[x] for x in GROWN if x in grown}; base = float(grown.get("lift", 5.)) / 2
    U = _fibers(s, grown, L); mid = unit(U.sum(0) / len(U) + k * .5); mid = k if mid @ k > .995 else mid; mid = mid if (U @ mid).min() > -.3 else unit(dirn(0, 35) + .3 * k); e1 = unit(np.cross(mid, [0, 0, 1.] if abs(mid[2]) < .9 else [1., 0, 0])); e2 = np.cross(mid, e1); flat = lambda p: (lambda a: a / np.maximum(np.linalg.norm(a, axis=-1, keepdims=True), 1e-9) * np.arctan2(np.linalg.norm(a, axis=-1), p @ mid)[..., None])(np.stack([p @ e1, p @ e2], -1))
    G = np.linspace(0, 1, IN); a, kf = flat(U)[:, None], flat(k); comb = float(q.get("comb", .35)); b = (a + kf) / 2 * (1 - comb) + a * .5 * comb; g = G[None, :, None]; F = (1 - g) ** 2 * a + 2 * g * (1 - g) * b + g ** 2 * kf; t_ = np.linalg.norm(F, axis=-1, keepdims=True); V = unit(np.cos(t_) * mid + np.sin(t_) * (F / np.maximum(t_, 1e-9) @ np.stack([e1, e2]))); V = _over(s, grown, V, G)      # 根元から結び目まで：頭の丸みを平らに開いた図の上で、結び目へ向かう
    rows = sorted({l["born"][3] for l in L}); row = np.array([rows.index(l["born"][3]) for l in L]); up = base * 1.3 * (len(rows) - 1 - np.repeat(row, K)); far = np.minimum(1, np.arccos(np.clip(U @ k, -1, 1)) / .9); H = _on(s, V, base + up[:, None] * ss(0, .25, G) + (off - base) * G ** 4 + (1 - pull) * 26 * np.sin(np.pi * G ** .8) * far[:, None]); H = _cap(s, doc, V, H, L); used = _arc(H)[:, -1].reshape(n, K).mean(1)
    if q.get("trim"):
        for l, u in zip(L, used): l["length"] = round(float(u + float(q["trim"]) * (1 - rng.uniform(0, float(tail.get("jit", .16))))), 1)
    rest = np.array([l["length"] for l in L]) - used
    if rest.min() < 12: raise ValueError(f"長さが足りない束があります（結び目まで最大 {used.max():.0f} mm、いちばん短い束は {min(l['length'] for l in L):.0f} mm）。strands の length を長くするか、結び目を近づけてください")
    X = _axis(s, q, k, float(rest.max())); T, A, B = s.frame(X); arc = np.linspace(0, float(rest.max()), len(X)); at = lambda Q, d: np.stack([np.interp(d, arc, Q[:, c]) for c in range(3)], -1); N0 = H[:, -4] - H[:, -1]; th = np.arctan2(N0 @ B[0], N0 @ A[0]); goal = np.zeros(n * K); depth = np.array([1., .74, .46, .3])[np.minimum(row, 3)]
    hand = 1. if np.cross(A[0], B[0]) @ mid >= 0 else -1.      # 尾のまわりに並べる向き。頭の上の並びと逆に回すと、束が結び目で半回転ねじれ、頭か尾のどちらかが裏返る
    for j in range(len(rows)):      # 段ごとに、根元の並びの順のまま、尾のまわりへ等しい幅で並べる
        i = np.flatnonzero(np.repeat(row, K) == j); m = len(i) // K
        if any(len(l["born"]) > 4 for l, o in zip(L, row) if o == j):      # 分け目に沿う束は、向きの順では輪にならない。根元を囲む輪の順に並べる
            R = a[i, 0].reshape(m, K, 2); R = R - R[:, K // 2].mean(0); turn = R[:, 0, 0] * R[:, -1, 1] - R[:, 0, 1] * R[:, -1, 0]; rank = np.argsort(np.argsort(np.arctan2(R[:, K // 2, 1], R[:, K // 2, 0]))); f = (rank[:, None] + np.where(turn[:, None] >= 0, np.linspace(0, 1, K)[None], np.linspace(1, 0, K)[None])).ravel() / m; x = hand * 2 * np.pi * f; goal[i] = x + np.angle(np.exp(1j * (th[i] - x)).mean()); th[i] = goal[i] + np.angle(np.exp(1j * (th[i] - goal[i]))); continue
        f = (np.repeat(np.arange(m), K) + np.tile(np.linspace(0, 1, K), m)) / m; w = np.unwrap(th[i]); q_ = a[i, 0]; z = np.roll(q_, -1, 0); sg = hand * (1. if (q_[:, 0] * z[:, 1] - q_[:, 1] * z[:, 0]).sum() >= 0 else -1.); x = sg * 2 * np.pi * f; shift = np.angle(np.exp(1j * (w - x)).mean()); goal[i] = x + shift; th[i] = w + 2 * np.pi * np.round((goal[i] - w).mean() / (2 * np.pi))
    hues = q.get("hues"); t = np.linspace(0, 1, M)
    for i, l in enumerate(L):
        d = np.r_[np.linspace(0, .12, 12)[:-1], np.linspace(.12, 1, OUT - 11)] * rest[i]; ring = r * wide(d / rest.max()) * depth[i]; j = slice(i * K, i * K + K); e = ss(0, 55, d); c = (th[j][:, None] * .35 + goal[j][:, None] * .65) * (1 - e) + goal[j][:, None] * e + 2 * np.pi * spin * d / rest.max(); N = np.cos(c)[..., None] * at(A, d) * ring[:, :1] + np.sin(c)[..., None] * at(B, d) * ring[:, 1:]; n_ = unit(N); tp = at(X, d) + N + n_ * (flare * rng.uniform(.1, 1.) * ss(.6, 1, d / rest[i]) ** 1.5)[:, None]
        g0 = ss(.70, 1, G)[None, :, None]; lead = H[j] * (1 - g0) + tp[:, :1] * g0; P = np.concatenate([lead[:, :-1], tp], 1); Nn = np.concatenate([V[j][:, :-1], n_], 1); dd = _arc(P).mean(0); dd = np.maximum.accumulate(dd + np.arange(len(dd)) * 1e-6)
        if q.get("trim"): l["length"] = round(float(dd[-1]), 1)      # 切りそろえるときは、尾の曲がりの外側を通る束も同じ所まで届く長さにする（芯の長さだけで切ると、外側の束だけ途中で終わり、尾が二手に分かれて見える）
        at_ = np.interp(np.linspace(0, min(dd[-1], l["length"]), M), dd, np.arange(len(dd))); k0 = np.minimum(at_.astype(int), len(dd) - 2); fr = (at_ - k0)[None, :, None]; P, Nn = (Z[:, k0] * (1 - fr) + Z[:, k0 + 1] * fr for Z in (P, Nn)); l["way"] = {"tie": True, "knot": q["knot"], **grown}
        if hues:      # 尾の色。まわりの角度がいちばん近い色を、束の長さの割合に直す
            c0 = float(np.degrees(goal[i * K + K // 2] + np.pi * spin)); h = min(hues, key=lambda v: abs((v[0] - c0 + 180) % 360 - 180))[1]; h0 = used[i] / l["length"]; l["dye"] = [[0, h[0][1]], *[[round(float(h0 + (1 - h0) * v), 3), x] for v, x in h if v > 0]] if h else None; l = l if h else {x: v for x, v in l.items() if x != "dye"}
        _write(s, l, P, Nn, 2 * (len(rows) - 1 - int(row[i])) + i % 2, t, claw * rest[i] / l["length"], float(rng.choice([-1, 1])) * .4)
    if q.get("band", 9): _band(s, X, r, q.get("band", 9))
    return dict(結んだ束=n, 作り方="結ぶ", 結び目から毛先まで=f"{rest.min():.0f}〜{rest.max():.0f} mm")


BUN = {"巻く": dict(r=(25, 160, 60), flat=(.4, 1.4, .8), n=(4, 14, 7), twist=(0, 8, 2.5), loose=(0, 1, .4)),
       "折り返す": dict(r=(10, 160, 60), flat=(.3, 1.3, .8), n=(5, 40, 11), turn=(-1, 1, .1), sink=(0, 1, .5), wrap=(90, 180, 128), inner=(0, 1, .9))}


def _bun(doc, q, hair):
    """束を結び目へ集め、先でお団子を作る。巻く：毛束をねじり、結び目のまわりへ同じ向きに巻き、毛先を下へ入れる。折り返す：毛束を扇に広げ、上を越えて反対側へ折り返す"""
    from .data import _num
    g = dict(q["bun"]); way = g.pop("way", "巻く")
    if way not in BUN: raise ValueError(f"tie の bun.way は 巻く・折り返す のどちらかです（今は {way!r}）")
    x = set(g) - set(BUN[way]) - ({"gather"} if way == "折り返す" else {"spin"})
    if x: raise ValueError(f"tie の bun（{way}）に知らない項目があります：{'、'.join(sorted(x))}（使えるのは {'、'.join([*BUN[way], 'gather' if way == '折り返す' else 'spin'])}）")
    v = {k: _num(g.get(k, d), lo, hi, f"tie の bun.{k}") for k, (lo, hi, d) in BUN[way].items()}; r, h = float(v["r"]), float(v["r"] * v["flat"]); k = dirn(*q["knot"]); name = q.get("id") or np.atleast_1d(q.get("ids") or ["毛"])[0] + " 結び"
    for a, m in (doc.get("rest") or {}).items():
        if "locks" not in m and (not q.get("ids") or a in np.atleast_1d(q["ids"])): _wake(doc, a, hair)
    full = {l["id"]: l["length"] for l in pick(doc, q)}; off = float(q.get("off", 6)); out = tie(doc, {**{a: b for a, b in q.items() if a not in ("bun", "band", "via", "tail", "fall")}, "id": name, "off": off, "r": float(q.get("r", 15)), "out": list(q["knot"]), "trim": max(20., h * (.7 if way == "折り返す" else .5)), "fall": 9999, "free": True, "band": 0, "tail": dict(size=[[0, 1.], [1, .8]], flare=0, spin=0, claw=.2, jit=0)}, hair); left = []
    for l in doc["locks"]:
        if l["id"] in full: left.append(full[l["id"]] - _arc(np.asarray(l["lines"], float))[:, -1].mean() + max(20., h * (.7 if way == "折り返す" else .5))); l["length"] = full[l["id"]]      # ほどいたときの長さは、結ぶ前のまま
    s = Maker(doc, {**{a: b for a, b in q.items() if a in LOOK - {"op", "id", "note"}}, "op": "tie", "id": name + " 団子"}, hair); s.clean(); back = unit(np.cross(np.cross(k, dirn(0, 0)), k)) if abs(k @ dirn(0, 0)) < .98 else np.array([0, 0, 1.]); side = np.cross(k, back); n = int(v["n"]); rng = dice(doc.get("seed", 1), s.id)
    if way == "巻く": return {**out, "結び目から毛先まで": _coil(s, v, k, back, side, off, float(np.mean(left)), 1. if g.get("spin", "時計") == "反時計" else -1., rng)}
    c = s.on(k, h * v["sink"])[0]; az, el = np.radians(g.get("gather", [180, -12]))
    a = unit(np.cos(el) * (np.cos(az) * back + np.sin(az) * side) + np.sin(el) * k); up = unit(k - (k @ a) * a); left_ = np.cross(a, up); ts = np.linspace(0, 1, M)
    for lay, (m, big, shade) in enumerate(((n, 1., 0.), (max(4, n - 3), float(v["inner"]), .35))):
        e = np.linspace(-1, 1, m + 1); e[1:-1] += rng.uniform(-.16, .16, m - 1) / m; f = np.radians(v["wrap"]) * e
        for i in range(m):
            lines = []
            for w in np.linspace(-.04, 1.04, K):
                p = f[i] + (f[i + 1] - f[i]) * w; t = np.pi * (.012 + .976 * ts); p = p + 2 * np.pi * v["turn"] * (ts - .5); u = np.cos(t)[:, None] * a + np.sin(t)[:, None] * (np.cos(p)[:, None] * up + np.sin(p)[:, None] * left_); z = u @ k; X = u - z[:, None] * k; hump = 1 + .012 * np.sin(np.pi * np.clip(w, 0, 1)); lines.append(c + big * hump * (r * X + h * z[:, None] * k))
            _put(s, f"{s.id} {'内 ' if lay else ''}{i + 1}", np.array(lines), np.array(lines) - c, r * .014, i % 2, shade, 60)
    return {**out, "結び目から毛先まで": f"折り返して、お団子（横 {2 * r:.0f} mm、高さ {2 * h:.0f} mm）にした"}


def _put(s, name, Y, N, bulge, order, shade, rows, **more):
    G = np.cross(np.gradient(Y.transpose(1, 0, 2), axis=0), np.gradient(Y.transpose(1, 0, 2), axis=1)); face = 1 if (G * N.transpose(1, 0, 2)).sum() > 0 else -1
    s.write({**dict(id=name, kind="leaf", zone="C1", lines=Y.round(2).tolist(), flat=1, seam=.5, face=face, thick=4, bulge=bulge, tuck=1.2, relief=.8, rows=rows, soft=.35, carve=2.2, grain=12., body=.16, swell=.2, order=order, shade=shade), **{a: b for a, b in s.q.items() if a in ("carve", "grain", "body", "swell", "thick") and not isinstance(b, list)}, **more})


def _coil(s, v, k, back, side, off, long, hand, rng):
    """ねじった毛束の道筋：結び目の中心を上がり、上から外へ、結び目のまわりを同じ向きに下りながら巻いて、毛先は下へ入る。何周するかは、結び目から先の髪の長さで決まる"""
    r = float(v["r"]); fat = r * .40; top = 2 * r * float(v["flat"]) - fat; wide = r - fat * .86; t = np.linspace(0, 1, 900); c0 = s.on(k, 0.)[0]
    def path(turns):
        e = np.clip((t - .10) / .90, 0, 1); phi = hand * 2 * np.pi * turns * e; q = np.radians(104) * e ** .72; R = wide * np.sin(q); low = off + fat * .55; Z = np.where(t < .10, off + (top - off) * ss(0, 1, t / .10), low + (top - low) * (np.cos(q) - np.cos(np.radians(104))) / (1 - np.cos(np.radians(104)))); Z = Z - fat * .9 * ss(.90, 1, e); R = R * (1 - .30 * ss(.90, 1, e)); D = np.cos(phi)[:, None] * back + np.sin(phi)[:, None] * side
        return s.on(unit(c0 + R[:, None] * D), 0.).reshape(-1, 3) + (Z[:, None]) * k
    size = lambda X: float(np.linalg.norm(np.diff(X, axis=0), axis=1).sum()); T_ = np.linspace(1.1, 4.6, 71); turns = float(np.interp(long, [size(path(a)) for a in T_], T_)); X = path(turns); X = gaussian_filter1d(X, 10, axis=0, mode="nearest"); d = np.r_[0, np.cumsum(np.linalg.norm(np.diff(X, axis=0), axis=1))]; m = 120; g = np.linspace(0, 1, m); X = np.stack([np.interp(g * d[-1], d, X[:, c]) for c in range(3)], 1); T, A, B = s.frame(X); n = int(v["n"])
    girth = fat * np.interp(g, [0, .06, .16, .55, .82, .94, 1], [.55, .7, .92, 1., .92, .66, .22]) * (1 + .10 * float(v["loose"]) * np.sin(2 * np.pi * (g * 3.3 + rng.random()))); cut_ = np.linspace(0, 1, n + 1); cut_[1:-1] += rng.uniform(-.22, .22, n - 1) / n
    for i in range(n):
        f = 2 * np.pi * (cut_[i] + (cut_[i + 1] - cut_[i]) * np.linspace(-.05, 1.05, K))[:, None] + hand * 2 * np.pi * float(v["twist"]) * g[None]; puff = 1 + float(v["loose"]) * .16 * rng.uniform(-.6, 1) * np.sin(np.pi * np.linspace(0, 1, K))[:, None] * np.sin(np.pi * np.clip((g * rng.uniform(1.4, 2.6) + rng.random()) % 1, 0, 1))[None]; N = np.cos(f)[..., None] * A + np.sin(f)[..., None] * B
        _put(s, f"{s.id} {i + 1}", X + N * (girth * puff)[..., None], N, fat * .05, i % 2, 0., 200)
    return f"ねじって {turns:.1f} 周巻き、毛先を下へ入れた（結び目から先の髪 約{long:.0f} mm）"


def cut(doc, q, hair):
    """毛先を z の高さで終わらせる。切り口は平らにせず、元の束の毛先の細りを、短くした長さへ付け直す。長さのそろい方（どの束が長いか）も残す"""
    ids = [q["ids"]] if isinstance(q["ids"], str) else q["ids"]; z = float(q["z"]); curl = float(q.get("curl", 0)); L = [l for l in doc["locks"] if any(l["id"] == i or l["id"].startswith(i + " ") for i in ids)]; todo = []
    if not L: raise ValueError(f"cut：「{'、'.join(ids)}」という束がありません")
    keep = next((m for m in (doc.get("rest") or {}).values() if "locks" in m), None)
    for l in L:
        P = [l["points"]] if "points" in l else l.get("lines")
        if P is None or l["kind"] == "braid": continue
        P = np.asarray(P, float)
        if P.mean(0)[-1, 2] < z: todo.append((l, P))
    if not todo: raise ValueError(f"cut：毛先はもう z={z:g} mm より上にあります。z を大きくしてください")
    low = min(P.mean(0)[-1, 2] for _, P in todo)
    for l, P in todo:
        if P.mean(0)[:, 2].max() <= z: raise ValueError(f"cut：「{l['id']}」は付け根から z={z:g} mm より下にあるので、切ると無くなります")
    for l, P in todo:
        if keep is not None: keep.setdefault("long", {}).setdefault(l["id"], copy.deepcopy(l))
        C = P.mean(0); top = C[:, 2].max(); n = C.shape[0]
        stop = z + (C[-1, 2] - low) * (top - z) / (top - low); d = np.r_[0, np.cumsum(np.linalg.norm(np.diff(C, axis=0), axis=1))]; g = np.linspace(0, d[-1], 800); h = np.interp(g, d, C[:, 2]); a = int(h.argmax()); under = np.flatnonzero(h[a:] < stop); end = g[a + under[0]] if len(under) else d[-1]
        u = d / d[-1]; at = u * end; mid = np.stack([np.interp(at, d, C[:, c]) for c in range(3)], 1); off = P - C; w = np.linalg.norm(off, axis=2).max(0)
        if w.max() > 1e-6: w = (w / w.max()) ** .7; w[:int(w.argmax())] = 1.; w = np.minimum(w, .04 + .96 * np.clip((1 - u) / .34, 0, 1) ** .75)
        else: w = np.ones(n)
        new = mid + np.stack([np.stack([np.interp(at, d, o[:, c]) for c in range(3)], 1) for o in off]) * w[None, :, None]
        if curl: r = -mid[-1, :2] / max(np.linalg.norm(mid[-1, :2]), 1e-6); new[:, :, :2] += (curl * np.clip((u - .45) / .55, 0, 1) ** 2)[None, :, None] * r
        if "points" in l:
            if isinstance(l.get("twist"), list): l["twist"] = np.interp(at, d, l["twist"]).round(2).tolist()
            l["points"] = new[0].round(2).tolist()
        else: l["lines"] = new.round(2).tolist()
    return dict(切った束=[l["id"] for l, _ in todo])


def untie(doc, q, hair):
    R = [n for n, m in (doc.get("rest") or {}).items() if "locks" in m and (not q.get("ids") or n in np.atleast_1d(q["ids"]))]
    if R and (q.get("from") or q.get("part")): raise ValueError("rest で覚えた髪は、覚えた形へまとめて戻します。untie に from と part は書けません")
    for n in R: _sleep(doc, n)
    if R: return dict(戻した髪=R, 作り方="覚えた形（下ろした形）")
    L = pick(doc, q); names = sorted({l["id"].split(" ")[0] for l in L}); s = Maker(doc, {**q, "id": names[0]}, hair)
    if not q.get("from"): doc["locks"] = [l for l in doc["locks"] if not any(l["id"].startswith(f"{n} 結び") for n in names)]
    old = next((l["way"] for l in L if len(l["way"]) > 1), {}); _hang(s, L, {**{k: old[k] for k in GROWN if k in old}, **{k: q[k] for k in ("part",) if k in q}}); return dict(ほどいた束=len(L), 作り方="結ぶ（下ろした形）")


def plan(name, q, hair, doc):
    """固定の作り方の手順（結ぶ髪型）→ 結ぶ作り方の操作。q は見本の fit、戻り値は (結ぶ束を外した fit, [strands, tie …])"""
    import json
    from .fit import Person
    from .learn import RECIPES
    from .readart import Sheet, tail as drawn_tail
    f = RECIPES / f"{name}.json"; J = json.loads(f.read_text("utf8")) if f.is_file() else {"leaves": []}; R = [{**l, "C": drawn_tail(Sheet(J["sheet"], J["row"]))} if l.get("C") == "絵" else l for l in J["leaves"]]; knots = np.asarray(q.get("knots") or np.zeros((0, 3)), float); tubes = [l for l in R if l.get("make") == "tube" and len(knots) and np.linalg.norm(knots - np.asarray(l["C"][0][:3], float), axis=1).min() < .42]; base = [l.get("name", "なでつけ") for l in R if l.get("make") in ("slick", "combed")]
    if not tubes or not base: raise ValueError(f"「{name}」は、結ぶ作り方で作れません。作れるのは、手順に、なでつけた髪（slick・combed）と、結び目から出る尾（tube）がある髪型です（団子・三つ編み・結ばない髪は、固定の作り方だけ）")
    s = Maker(doc, dict(op="cap", id="結ぶ"), hair); per = Person(s, q.get("skull")); own = lambda l, names: any(l["id"] == n or l["id"].startswith(n + " ") for n in names); thick = lambda l: max(max(c[3:5]) for c in l["C"]); main = [max(tubes, key=thick)]; main += [l for l in tubes if l is not main[0] and l["C"][0][1] * main[0]["C"][0][1] < -.01 and thick(l) > .6 * thick(main[0])]; E = []
    for l in q["leaves"]:      # 根元の線：なでつけた束の、下の端
        if own(l, base):
            for e in ("A", "B"):
                for sd in ((1, -1) if l.get("mirror") else (-1,) if l.get("flip_y") else (1,)): p = per.warp(np.asarray([l[e][-1]], float) * [1, sd, 1])[0]; E.append([round(float(np.degrees(np.arctan2(p[1], -p[0]))), 1), round(float(np.degrees(np.arcsin(p[2] / np.linalg.norm(p)))), 1)])
    E = sorted({a: b for a, b in E}.items()); end = max(abs(a) for a, _ in E); ties = []; tail = {}
    for l in main:
        for sd in ((1, -1) if l.get("mirror") else (1,)):
            C = np.asarray(l["C"], float) * [1, sd, 1, 1, 1]; X = per.warp(C[:, :3]); d = np.r_[0, np.cumsum(np.linalg.norm(np.diff(X, axis=0), axis=1))]; r = float(C[0, 3:5].mean() * per.size); u = unit(X[0]); az, el = float(np.degrees(np.arctan2(u[1], -u[0]))), float(np.degrees(np.arcsin(u[2]))); o = unit(X[1] - X[0]); side = np.array([[0, 180]] if C[0, 1] > 0 else [[-180, 0]]); mine = [x for x in q["leaves"] if own(x, [l["name"]]) and x.get("dye")]; count = max(1, sum(own(x, [l["name"]]) for x in q["leaves"]))
            band = next((b for b in q.get("bands") or []), None); two = l.get("mirror") or len(main) > 1; ties.append({"op": "tie", "ids": ["毛"], "id": "毛 結び" if not two else f"毛 結び {'左' if C[0, 1] > 0 else '右'}", "knot": [round(az, 1), round(el, 1)], "off": round(float(np.linalg.norm(X[0]) - s.rad(u[None])[0]), 1), "r": round(r, 1), "out": [round(float(np.degrees(np.arctan2(o[1], -o[0]))), 1), round(float(np.degrees(np.arcsin(o[2]))), 1)], "via": X[1:].round(1).tolist(), "trim": round(float(d[-1]), 1), "tail": {"spin": l.get("spin", .1), "claw": l.get("claw", .4), "size": [[round(float(a / d[-1]), 3), round(float(c[3] * per.size / r), 3), round(float(c[4] * per.size / r), 3)] for a, c in zip(d, C)]}, **({"from": side.tolist()} if two else {}), **({"band": band.get("width", 11), "tie": band.get("tie", "#3a3438")} if band else {"band": 0}), **({"hues": [[round(360. * (int(x["id"].split(" ")[-1]) - 1) / count, 1), x["dye"] if isinstance(x["dye"], list) else [[0, x["dye"]], [1, x["dye"]]]] for x in mine]} if mine else {})})
    names = [*base, *[l["name"] for l in main]]; new = {k: v for k, v in q.items() if k not in ("knots", "bands", "pair")}; new["leaves"] = [l for l in q["leaves"] if not own(l, names)]; near = lambda l: min(np.linalg.norm(np.asarray(m["C"], float)[:, :3] - np.asarray(l["C"][0][:3], float), axis=1).min() for m in main) < .42; more = [l["name"] for l in R if l.get("make") in ("tube", "tuft") and l not in main and near(l)]; reach = 60. + max(t["trim"] for t in ties)
    return new, [{"op": "strands", "id": "毛", "length": round(reach + 180, 1), "rows": [["生え際", 0, 18], ["中", .42, 9], ["頂", .8, 6]], **({"seam": [0, 180]} if len(ties) > 1 else {}), "part": "後ろ", "lift": 1.2, **({"skip": [[end, 360 - end]]} if end < 150 else {}), "edge": [list(e) for e in E]}, *ties], more


MAKE = dict(strands=strands, tie=tie, untie=untie, rest=rest, cut=cut)
KEYS = dict(strands={"length", "rows", "part", "skip", "crown", "jit", "edge", "lift", "seam", "seams", "gap"}, tie={"ids", "from", "knot", "off", "r", "out", "fall", "rise", "via", "pull", "comb", "tail", "band", "tie", "keep", "free", "trim", "hues", "bun"}, untie={"ids", "from", "part"}, rest={"of", "rows", "edge", "skip", "crown", "lift", "seam", "seams", "gap", "part"}, cut={"ids", "z", "curl"})
NEED = dict(strands=("id",), tie=("knot",), untie=(), rest=(), cut=("ids", "z"))
LOOK = {"op", "id", "note", "dye", "zone", "shade", "carve", "grain", "body", "swell", "thick", "seam"}


def run(doc, q, hair):
    op = q["op"]; ok = KEYS[op] | LOOK; x = set(q) - ok; lack = [k for k in NEED[op] if k not in q]
    if x: raise ValueError(f"{op} に知らない項目があります：{'、'.join(sorted(x))}（使えるのは {'、'.join(sorted(ok))}）")
    if lack: raise ValueError(f"{op} には {'、'.join(lack)} が要ります")
    return MAKE[op](doc, q, hair)
