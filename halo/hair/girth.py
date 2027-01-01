# Copyright (c) 2026 Lida
"""何本もの束を、まとめて細くする・広げる。高さごとの半幅か倍率を書くと、束の位置・幅・ねじれ・丸まりを、縮んだ面に合わせて計算し直す。

{"op":"girth","ids":["後ろ髪","後ろ束","編み込み"],"half":[[110,77],[-57,110],[-300,133],[-770,165]],"front":[-25,25]}

ids    束の名前の頭。書いた束だけが動く（子の束は親に付いて行く）
half   [高さ mm, 外側の半幅 mm] の並び。頭の中心が 0。今の幅は、組んだ形から自動で測る。書いた高さの間はなめらかにつなぎ、外は端の値の倍率のまま
scale  half の代わりに、[高さ mm, 倍率] の並び（1 で今のまま）。数1つなら全部の高さに同じ
axis   side 左右だけ（既定）／ round 前後も同じ割合
front  [a, b] mm。a より後ろは全部、b より前は動かさない。頭頂から前へ回る束で、顔の側の見え方を守る
width  0〜1（1）。束そのものの幅も同じ割合で変える。0 なら、束の太さはそのままで位置だけ寄せる
clear  頭の面から、これより近くへは寄せない mm（3）。もともと近い束は、今の近さまで

{"op":"dome","side":[[110,98],[70,120],[0,132],[-50,126],[-90,107],[-125,50]]}
真横から見た頭の丸み（外形）を、書いた線に合わせる。髪の全部を、重なりの順を保ったまま、頭の中心から放射状に動かす

side   [前後 mm, 高さ mm] の並び。頭の中心が 0、前が＋。前から後ろへ順に。線の両端より外は動かさない（15度でなめらかに 0 へ）
ids    動かす束の名前の頭（書かなければ全部）
wide   度（40、70）。まん中からの横の角度が、1つ目までは全部、2つ目より外は動かさない。正面から見た頭の幅を守る
back   side の代わりに、真後ろを詰める量 mm（負で、ふくらませる）だけを書く。{"op":"dome","back":12}。今の外形を測り、頭頂から後ろへなだらかに詰め、首の手前で元の線へ戻す。動かすのは頭に沿う束だけで、垂れる後ろ髪・前髪・横髪は動かない（ids・wide・press は自動）
press  true で、頭皮からの浮きだけを縮める（または広げる）。かさを減らすときはこちら。外側の3割の束は、束どうしの間隔を保ったまま動き、縮みは頭皮に近い側で受ける。半径ごと縮めると、内側の束が頭皮に当たって押し返され、外の束と入れ替わる。首の下まで線を書いてよい（真後ろから65度下まで）"""
import copy
import numpy as np
from scipy.interpolate import PchipInterpolator
from .data import kind, puff, shape, unpuff, _radius
KEYS = {"op", "ids", "half", "scale", "axis", "front", "width", "clear", "note"}
BAND = 12.      # 半幅を測る高さの幅 ± mm


def soft(x, a, b): t = np.clip((x - a) / max(b - a, 1e-6), 0, 1); return t * t * (3 - 2 * t)


def chosen(doc, ids):
    """名前の頭が合う束（子の束は除く）"""
    if not isinstance(ids, list) or not ids or not all(isinstance(n, str) and n for n in ids): raise ValueError('ids は束の名前の頭の並びです（例 ["後ろ髪", "編み込み"]）')
    for n in ids:
        if not any(q["id"].startswith(n) for q in doc["locks"]): raise ValueError(f"束「{n}」がありません（{'、'.join(q['id'] for q in doc['locks'])}）")
    out = [q for q in doc["locks"] if q["id"].startswith(tuple(ids)) and kind(q) != "child"]
    if not out: raise ValueError(f"{'・'.join(ids)} は子の束です。親の束の名前を書いてください")
    return out


def halves(hair, ids, Z, front=None):
    """組んだ形の、高さ Z（mm）ごとの外側の半幅 mm。束が無い高さは nan"""
    V = np.concatenate([p.V for p in hair.pieces if p.of.startswith(tuple(ids))]); V = (V - hair.C) * 1000
    if front is not None: V = V[V[:, 0] < front[1]]
    out = []
    for z in Z: y = np.abs(V[np.abs(V[:, 2] - z) < BAND, 1]); out.append(float(np.percentile(y, 99.5)) if len(y) > 20 else np.nan)
    return np.array(out)


def rows(q, hair):
    """書いた表 → (高さ, 倍率, 測った半幅)"""
    if ("half" in q) == ("scale" in q): raise ValueError("half（半幅 mm）か scale（倍率）の、どちらか1つを書いてください")
    a = "half" if "half" in q else "scale"; T = q[a]
    if a == "scale" and isinstance(T, (int, float)) and not isinstance(T, bool): T = [[0, T]]
    try: T = np.asarray(T, float)
    except (TypeError, ValueError): T = np.zeros(0)
    if T.ndim != 2 or T.shape[1:] != (2,) or not len(T) or not np.isfinite(T).all(): raise ValueError(f"{a} は [[高さ mm, {'半幅 mm' if a == 'half' else '倍率'}], …] の形で書いてください")
    T = T[np.argsort(T[:, 0])]
    if (np.diff(T[:, 0]) < 1).any(): raise ValueError(f"{a} に、同じ高さの行があります")
    now = halves(hair, q["ids"], T[:, 0], q.get("front")); k = T[:, 1]
    if a == "half":
        gone = np.isnan(now)
        if gone.any(): V = np.concatenate([p.V for p in hair.pieces if p.of.startswith(tuple(q["ids"]))]); raise ValueError(f"高さ {'・'.join(f'{z:g}' for z in T[gone, 0])} mm には、その束がありません（あるのは {(V[:, 2].min() - hair.C[2]) * 1000:.0f}〜{(V[:, 2].max() - hair.C[2]) * 1000:.0f} mm）")
        k = T[:, 1] / np.maximum(now, 1)
    if (k < .3).any() or (k > 3).any(): raise ValueError(f"今の幅の {k.min():.2f}〜{k.max():.2f} 倍になります。1回で変えられるのは 0.3〜3 倍です")
    return T[:, 0], k, now


def move(doc, L, hair, warp, own=1., rate=None, bind=None):
    """束 L の設計値を、組んだ形の点 mm を動かす関数 warp に合わせて書き換える。幅・ねじれ・丸まりは、動いた左右の縁から読み直す。own：束の幅も変える割合、rate：編み込みの幅の倍率を返す関数。
    bind：点の場所だけでなく、束のどこの点かで動きが決まるとき（core）。bind(束の線 mm) → f(点, 線の上の割合)。→ 変わった束の名前"""
    was = {l["id"]: copy.deepcopy(l) for l in L}
    from ..strand.lock import facing
    from .build import rail
    vol, C = float(doc.get("volume", 1.)), hair.C
    def lift(P): r = puff(dict(volume=vol, locks=[dict(points=np.asarray(P, float).tolist(), width=[1.] * len(P))]), hair.head)["locks"][0]; return np.asarray(r["points"]), np.asarray(r["width"])
    back = lambda P: unpuff(P, doc, hair.head)
    still = lambda A, at=None: np.abs(W(A, at) - A).max() < .1      # 0.1 mm も動かない束は、設計値をそのまま残す（丸めで作り直しにならないように）
    for l in L:
        t = kind(l); mid = np.mean([lift(a)[0] for a in l["lines"]], 0) if t in ("sheet", "leaf") else lift(l["points"])[0]; W = bind(mid) if bind else lambda A, at=None: warp(A); here = np.r_[0, np.cumsum(np.linalg.norm(np.diff(mid, axis=0), axis=1))]; here = here / max(here[-1], 1e-9)
        if t in ("sheet", "leaf") and all(still(lift(a)[0], here) for a in l["lines"]) or t == "braid" and still(mid, here): continue
        if t == "sheet": l["lines"] = [np.round(back(W(lift(a)[0], here)), 2).tolist() for a in l["lines"]]; continue
        if t == "leaf":
            A = np.array([lift(a)[0] for a in l["lines"]]); c = A.mean(0); B = np.array([W(a, here) for a in A]); m = W(c, here); l["lines"] = np.round([back(m + (a - c) * (1 - own) + (b - m) * own) for a, b in zip(A, B)], 2).tolist(); continue
        P = mid; N = W(P, here); n = len(P); even = np.linspace(0, 1, 61)
        if t == "braid": l["points"] = np.round(back(N), 2).tolist(); l["width"] = round(float(l["width"] * (1 + ((rate(P).mean() if rate else W.wide(here) if bind else 1.) - 1) * own)), 2); continue
        # 房と束：左右の縁を寄せて、そこから中心・幅・ねじれを読み直す
        w = np.broadcast_to(np.asarray(l["width"], float), n) * lift(l["points"])[1]; tw = np.broadcast_to(np.asarray(l.get("twist") or 0., float), n); u, v = np.linspace(0, 1, 61), np.linspace(0, 1, n); X, _, a = rail(P / 1000 + C, 61, tw); _, S, U = facing(X, hair.out(X)); a = np.radians(a)[:, None]; D = S * np.cos(a) + U * np.sin(a); h = np.interp(u, v, w)[:, None] / 2000
        E = [X + k * D * np.maximum(h, 5e-4) for k in (1, -1)]
        if all(still((e - C) * 1000, even) for e in (X, *E)): continue
        V = (W((E[0] - C) * 1000, even) - W((E[1] - C) * 1000, even)) / 1000; s = np.linalg.norm(V, axis=1) / (2 * np.maximum(h, 5e-4)[:, 0]); Y, _ = rail(N / 1000 + C, 61); _, S, U = facing(Y, hair.out(Y)); turn = np.degrees(np.unwrap(np.arctan2((V * U).sum(1), (V * S).sum(1)))); turn += 360 * np.round((tw[0] - turn[0]) / 360); at = lambda y: np.interp(v, u, y); s = 1 + (at(s) - 1) * own
        M = back(N); l["points"] = np.round(M, 2).tolist(); l["width"] = np.round(np.maximum(w * s / lift(M)[1], .6), 2).tolist(); l["twist"] = np.round(at(turn), 1).tolist()
        if isinstance(l.get("arc"), list): l["arc"] = np.round(np.asarray(l["arc"], float) * s, 2).tolist()
        elif l.get("arc"): l["arc"] = np.round(l["arc"] * s, 2).tolist()
    return [l["id"] for l in L if l != was[l["id"]]]


def swaying(doc, L):
    """揺れる束を変えたときの、次にすること"""
    return {"次に": "揺れる束の形が変わりました。halo hair <作品> --sway 首振り おじぎ で、折れが出ないかを見てください（細くしたら、sway の cols を減らす）"} if any(l["id"].startswith(tuple(r["of"])) for r in doc.get("sway") or [] for l in L) else {}


def run(doc, q, hair):
    x = set(q) - KEYS
    if x: raise ValueError(f"girth に無い項目です：{'、'.join(sorted(x))}（使えるのは {'、'.join(sorted(KEYS - {'op'}))}）")
    L = chosen(doc, q.get("ids")); axis = q.get("axis", "side"); f = q.get("front"); own, clear = q.get("width", 1), q.get("clear", 3)
    if axis not in ("side", "round"): raise ValueError(f"axis は side（左右だけ）か round（前後も）です（今は {axis!r}）")
    if f is not None and (not isinstance(f, list) or len(f) != 2 or not all(isinstance(v, (int, float)) for v in f) or f[0] >= f[1]): raise ValueError("front は [ここより後ろは全部, ここより前は動かさない] の mm です（例 [-25, 25]）")
    if isinstance(own, bool) or not isinstance(own, (int, float)) or not 0 <= own <= 1: raise ValueError("width は 0〜1 です")
    if isinstance(clear, bool) or not isinstance(clear, (int, float)) or not 0 <= clear <= 60: raise ValueError("clear は 0〜60 mm です")
    Z, K, now = rows(q, hair); g = PchipInterpolator(Z, K) if len(Z) > 1 else lambda z: np.full(np.shape(z), K[0]); R = shape(hair.head)["r"]

    def far(P): l = np.maximum(np.linalg.norm(P, axis=1), 1e-6); return l - _radius(R, P / l[:, None])
    def rate(P): a = np.ones(len(P)) if f is None else 1 - soft(P[:, 0], *f); return 1 + (g(np.clip(P[:, 2], Z[0], Z[-1])) - 1) * a

    def warp(P):
        """組んだ形の点 mm を、表のとおりに寄せる。頭へは入れない"""
        P = np.asarray(P, float); k = rate(P); Q = P.copy(); Q[:, 1] *= k
        if axis == "round": Q[:, 0] *= k
        need = np.where(P[:, 2] > -50, np.maximum(np.minimum(far(P), clear) - far(Q), 0), 0); return Q + Q / np.maximum(np.linalg.norm(Q, axis=1), 1e-6)[:, None] * need[:, None]

    done = move(doc, L, hair, warp, own, rate)
    out = {"変えた束": done, "測る": (Z, now, q["ids"], f)}
    return {**out, **swaying(doc, L)}


def table(hair, z, now, ids, front):
    """高さごとの [高さ, 前の半幅, 後の半幅]"""
    new = halves(hair, ids, z, front); r = lambda v: None if np.isnan(v) else round(float(v), 1); return [[float(a), r(b), r(c)] for a, b, c in zip(z, now, new)]


def outline(hair, ids=None, step=3., low=211.):
    """真横から見た髪の外形：角度（度、前が 0・真上が 90・真後ろが 180）ごとの、頭の中心からの距離 mm"""
    V = (np.concatenate([p.V for p in hair.pieces if ids is None or p.of.startswith(tuple(ids))]) - hair.C) * 1000; a = np.degrees(np.arctan2(V[:, 2], V[:, 0])); r = np.hypot(V[:, 0], V[:, 2]); A = np.arange(-30., low, step); a = np.where(a < -90, a + 360, a)
    return A, np.array([r[np.abs(a - g) < step * .7].max() if (np.abs(a - g) < step * .7).any() else np.nan for g in A])


def hugging(doc):
    """頭に沿う束の名前。結ぶ髪のうち、あごの高さより下へ垂れない物"""
    from .arrange import _points, stays
    keep = stays(doc); out = []
    for l in doc["locks"]:
        P = None if l["id"] in keep or kind(l) == "child" else _points(l)
        if P is None: continue
        up = P[:, 0].mean(0); el = np.degrees(np.arctan2(up[2], np.hypot(*up[:2])))
        if P[..., 2].min() > -115 and el > -12: out.append(l["id"])
    return out


def _back(doc, q, hair):
    """真後ろを詰める量だけから、外形の線と動かす束を決める"""
    x = set(q) - {"op", "back", "ids", "note"}; v = q["back"]
    if x: raise ValueError(f"dome の back と一緒に使えない項目です：{'、'.join(sorted(x))}（使えるのは ids、note）")
    if isinstance(v, bool) or not isinstance(v, (int, float)) or not np.isfinite(v) or not (-40 <= v <= 40 and v): raise ValueError(f"back は、真後ろを詰める量です。0 でない -40〜40 mm で書いてください（今は {v!r}）")
    ids = q.get("ids") or hugging(doc)
    if not ids: raise ValueError("頭の後ろに沿う束がありません。ids に、動かす束の名前を書いてください")
    A, now = outline(hair, low=246.); ok = np.isfinite(now); now = np.convolve(np.pad(np.interp(A, A[ok], now[ok]), 3, "edge"), np.ones(7) / 7, "valid"); c = np.radians(A); room = now - _radius(shape(hair.head)["r"], np.stack([np.cos(c), 0 * c, np.sin(c)], -1)); G = np.arange(94., 243., 6.); w = soft(G, 94, 168) * (1 - soft(G, 192, 222)); r, f = np.interp(G, A, now), np.interp(G, A, room); k = w > .05; most = float((.6 * f[k] / w[k]).min())
    if v > most: raise ValueError(f"今の髪は、頭皮から {np.interp(180, A, room):.0f} mm 浮いています。back で1回に詰められるのは、この形では {most:.0f} mm までです（今は {v:g}）")
    r = r - v * w; a = np.radians(G); done = dome(doc, {"op": "dome", "ids": ids, "side": np.stack([r * np.cos(a), r * np.sin(a)], 1).round(2).tolist(), "wide": [2, 42], "press": True}, hair); return {**done, "真後ろの浮き mm": [round(float(np.interp(180, A, room)), 1), round(float(np.interp(180, A, room)) - v, 1)], "動かした束": ids}


def dome(doc, q, hair):
    if "back" in q: return _back(doc, q, hair)
    x = set(q) - {"op", "side", "ids", "wide", "press", "note"}; T = q.get("side"); w = q.get("wide", [40, 70]); press = q.get("press", False)
    if x: raise ValueError(f"dome に無い項目です：{'、'.join(sorted(x))}（使えるのは side か back、ids、wide、press、note）")
    if not isinstance(press, bool): raise ValueError("press は true か false です")
    try: T = np.asarray(T, float)
    except (TypeError, ValueError): T = np.zeros(0)
    if T.ndim != 2 or T.shape[1:] != (2,) or len(T) < 4 or not np.isfinite(T).all(): raise ValueError("side は [[前後 mm, 高さ mm], …] を、前から後ろへ4点以上並べてください")
    a = np.degrees(np.arctan2(T[:, 1], T[:, 0])); a = np.where(a < -90, a + 360, a)
    if (np.diff(a) < 1).any(): raise ValueError("side は、前から頭の上を通って後ろへ順に並べてください")
    if not isinstance(w, list) or len(w) != 2 or not 0 <= w[0] < w[1] <= 90: raise ValueError("wide は [全部動かす角度, 動かさない角度] です（例 [40, 70]）")
    ids = q.get("ids"); L = chosen(doc, ids) if ids is not None else [l for l in doc["locks"] if kind(l) != "child"]; A, now = outline(hair, low=246. if press else 211.); ok = np.isfinite(now); blur = lambda v: np.convolve(np.pad(v, 3, "edge"), np.ones(7) / 7, "valid"); now = blur(np.interp(A, A[ok], now[ok])); want = PchipInterpolator(a, np.hypot(*T.T))(np.clip(A, a[0], a[-1])); fade = soft(A, a[0] - 15, a[0]) * (1 - soft(A, a[-1], a[-1] + 15)); k = 1 + (want / now - 1) * fade
    if (k < .7).any() or (k > 1.4).any(): raise ValueError(f"今の外形の {k.min():.2f}〜{k.max():.2f} 倍になります。1回で変えられるのは 0.7〜1.4 倍です")
    if press:
        R = shape(hair.head)["r"]; c = np.radians(A); skull = _radius(R, np.stack([np.cos(c), 0 * c, np.sin(c)], -1)); room = np.maximum(now - skull, 1e-6); go = now * (k - 1); bad = go < -.6 * room
        if bad.any(): raise ValueError(f"書いた線が、頭皮に近すぎます（{A[bad][0]:.0f} 度で、浮き {room[bad][0]:.0f} mm を {(room + go)[bad][0]:.0f} mm に）。1回で減らせるのは、浮きの6割までです")

        def flat(P):
            P = np.asarray(P, float); l = np.maximum(np.linalg.norm(P, axis=1), 1e-6); u = P / l[:, None]; g = np.degrees(np.arctan2(P[:, 2], P[:, 0])); g = np.where(g < -90, g + 360, g); side = np.degrees(np.arctan2(np.abs(P[:, 1]), np.hypot(P[:, 0], P[:, 2]))); far = np.maximum(l - _radius(R, u), 0); return P + u * (np.interp(g, A, go, 0., 0.) * np.minimum(1, far / (.7 * np.interp(g, A, room))) * (1 - soft(side, *w)))[:, None]

    def warp(P):
        P = np.asarray(P, float); g = np.degrees(np.arctan2(P[:, 2], P[:, 0])); g = np.where(g < -90, g + 360, g); side = np.degrees(np.arctan2(np.abs(P[:, 1]), np.hypot(P[:, 0], P[:, 2]))); return P * (1 + (np.interp(g, A, k, 1., 1.) - 1) * (1 - soft(side, *w)))[:, None]
    done = move(doc, L, hair, flat if press else warp); return {"変えた束": done, "外形の動き mm": [[int(g), round(float((u - 1) * n), 1)] for g, u, n in zip(A[::5], k[::5], now[::5]) if abs(u - 1) > 1e-3]}
