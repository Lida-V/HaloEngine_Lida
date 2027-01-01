# Copyright (c) 2026 Lida
"""顔まわりの髪。顔をどこまで隠すかで、同じ顔でも丸くも逆三角形にも見える。

inner   顔の側の縁を、高さごとの幅へ合わせる。書いた束の全部を、並びを保ったままなめらかに寄せる（外側の縁と、耳より後ろは動かない）
        {"op":"inner","ids":["横髪"],"edge":[[30,null],[-30,76],[-63,74],[-120,69],[-200,null]],"hold":112}
  edge    [高さ mm, まん中から髪の縁までの mm] の並び。頭の中心が 0。null は今のまま（端は null にすると、そこへなめらかにつながる）
  hold    まん中からこの幅 mm より外は動かさない（既定は、今の縁の 1.35 倍）
  front   [a, b] mm（10、50）。a より後ろは動かさず、b より前は全部動かす
  clear   頭の面からこれより近くへは入れない mm（4）
  own     0〜1（0）。寄せた分だけ、束の幅も変える割合

edges   束（panel）を、左右の縁を高さごとに書いて引き直す。書いた高さより上は今の形を残し、なめらかにつなぐ
        {"op":"edges","id":"横髪 頬","from":20,"rows":[[-35,[104,76],[97,90]],[-63,[90,74],[87,85]],…,[-111,[109,50],[109,50.4]]]}
  rows    [高さ, [前, 左], [前, 左]] mm を上から下へ3つ以上。1つ目が顔の側、2つ目が外の側。mirror の束は本人の左の側で書く
  from    これより上は今の形のまま（mm。書かなければ、1つ目の行の 40 mm 上）
  bulge   束のまん中のふくらみ。幅に対する割合（.07）

view    見る向きごとの寄せ。斜めから見たときだけ、束の先を手前の頬の側へ回す。正面と真横の形は変わらない
        {"op":"view","groups":[{"of":["前髪 中","前髪 渦"],"top":10,"low":-45,"turn":{"30":[3,1],"45":[6,2],"60":[8,2]}}]}
  of      束の名前の頭。組をいくつか並べたときは、名前がいちばん長く合う組が使われる（「前髪 中」と「前髪 中央下」なら、中央下は後の組）
  top・low  高さ mm。top より上（付け根）は動かず、low より下は全部動く
  turn    カメラの向き（30・45・60・90 度）ごとの、頭の縦の軸のまわりに回す角度（度。＋で手前の頬の側へ）。
          数1つなら左右同じ、[本人の右から見たとき, 本人の左から見たとき] と書くと別々。設計値の view に入り、組むと AFXF_Design<角度>_R・_L の項目になる"""
import numpy as np
from scipy.interpolate import PchipInterpolator
from .data import kind, puff, unpuff
from .girth import chosen, move, soft, swaying
STOPS = ("30", "45", "60", "90")
SLICE = 6.      # 縁を測る高さの幅 ± mm


def _num(v): return isinstance(v, (int, float)) and not isinstance(v, bool) and np.isfinite(v)


def _pair(v, name):
    if not isinstance(v, (list, tuple)) or len(v) != 2 or not all(map(_num, v)) or v[0] >= v[1]: raise ValueError(f"{name} は [小さい方, 大きい方] の mm です（今は {v!r}）")
    return float(v[0]), float(v[1])


def edge(hair, ids, Z, front=10.):
    """組んだ形の、高さ Z（mm）ごとの顔の側の縁：まん中からいちばん近い所までの mm。front より前にある所だけで測る。束が無い高さは nan"""
    V = [(p.V, p.T) for p in hair.pieces if p.of.startswith(tuple(ids))]; P = np.concatenate([v[t].reshape(-1, 3, 3)[:, [0, 1, 2, 0]] for v, t in V]); P = (P - hair.C) * 1000
    P = np.concatenate([P[:, i] * (1 - k) + P[:, i + 1] * k for i in range(3) for k in (0., .34, .67)]); P = P[P[:, 0] > front]; out = []
    for z in Z: y = np.abs(P[np.abs(P[:, 2] - z) < SLICE, 1]); out.append(float(np.percentile(y, .5)) if len(y) > 20 else np.nan)
    return np.array(out)


def inner(doc, q, hair):
    x = set(q) - {"op", "ids", "edge", "hold", "front", "clear", "own", "note"}
    if x: raise ValueError(f"inner に無い項目です：{'、'.join(sorted(x))}（使えるのは ids、edge、hold、front、clear、own、note）")
    L = chosen(doc, q.get("ids")); T = q.get("edge"); ok = isinstance(T, list) and len(T) > 1 and all(isinstance(r, (list, tuple)) and len(r) == 2 and _num(r[0]) and (r[1] is None or _num(r[1]) and r[1] > 0) for r in T)
    if not ok: raise ValueError("edge は [[高さ mm, 縁の幅 mm か null], …] を2行以上並べてください")
    T = sorted(T, key=lambda r: r[0]); Z = np.array([r[0] for r in T], float)
    if (np.diff(Z) < 2).any(): raise ValueError("edge に、同じ高さの行があります（2 mm 以上あけてください）")
    a, b = _pair(q.get("front", [10, 50]), "front"); clear, own = q.get("clear", 4), q.get("own", 0)
    if not _num(clear) or not 0 <= clear <= 40: raise ValueError("clear は 0〜40 mm です")
    if not _num(own) or not 0 <= own <= 1: raise ValueError("own は 0〜1 です")
    now = edge(hair, q["ids"], Z, a); need = np.array([r[1] is not None for r in T]); gone = np.isnan(now) & need
    if gone.any(): raise ValueError(f"高さ {'・'.join(f'{z:g}' for z in Z[gone])} mm には、顔の側にその束がありません")
    by = np.array([0. if r[1] is None else r[1] - n for r, n in zip(T, now)]); good = ~np.isnan(now); g = PchipInterpolator(Z, by); n0 = lambda z: np.interp(z, Z[good], now[good]); h = q.get("hold"); hold = (lambda z: np.full(np.shape(z), float(h))) if _num(h) else (lambda z: n0(z) * 1.35)
    thin = np.where(good, hold(Z) - np.nan_to_num(now), 1e9)
    if h is not None and not _num(h) or (thin < 8).any() or (by > .6 * thin).any() or (-by > 1.2 * thin).any(): raise ValueError("hold（動かさない外の幅 mm）は、今の縁より 8 mm 以上外にしてください。1回に寄せられるのは、縁から hold までの幅の、外へは 0.6 倍・内へは 1.2 倍までです")
    R = hair.head.radius; far = lambda P: (lambda l: l - R(P / l[:, None]) * 1000)(np.maximum(np.linalg.norm(P, axis=1), 1e-6))

    def warp(P):
        P = np.asarray(P, float); y = np.abs(P[:, 1]); z = P[:, 2]; k = 1 - soft((y - n0(z)) / np.maximum(hold(z) - n0(z), 1e-6), 0, 1); inside = (z > Z[0]) & (z < Z[-1])
        d = np.where(inside, g(np.clip(z, Z[0], Z[-1])), 0.) * k * soft(P[:, 0], a, b); Q = P.copy(); Q[:, 1] = np.sign(P[:, 1]) * np.maximum(y + d, 0); push = np.where(np.abs(d) > .05, np.maximum(np.minimum(far(P), clear) - far(Q), 0), 0); return Q + Q / np.maximum(np.linalg.norm(Q, axis=1), 1e-6)[:, None] * push[:, None]
    done = move(doc, L, hair, warp, own); return {"変えた束": done, "高さ・前の縁・書いた縁mm": [[float(z), None if np.isnan(n) else round(n, 1), r[1]] for z, n, r in zip(Z, now, T)], **swaying(doc, L)}


def rails(l, doc, hair):
    """束の設計値 → 組んだ形の (顔の側の縁, 外の側の縁, 中心の線, 丸まり) mm。根元 → 毛先に61点"""
    from ..strand.lock import facing
    from .build import rail
    n = len(l["points"]); r = puff(dict(volume=float(doc.get("volume", 1.)), locks=[dict(points=l["points"], width=[1.] * n)]), hair.head)["locks"][0]; P, up = np.asarray(r["points"], float), np.asarray(r["width"], float); w = np.broadcast_to(np.asarray(l["width"], float), n) * up; tw = np.broadcast_to(np.asarray(l.get("twist") or 0., float), n)
    X, _, a = rail(P / 1000 + hair.C, 61, tw); _, S, U = facing(X, hair.out(X)); a = np.radians(a)[:, None]; D = S * np.cos(a) + U * np.sin(a); f = lambda v: np.interp(np.linspace(0, 1, 61), np.linspace(0, 1, n), np.broadcast_to(np.asarray(v, float), n))[:, None]
    X = (X - hair.C) * 1000; E = [X + k * D * f(w) / 2 for k in (1, -1)]; M = X; A, B = sorted(E, key=lambda e: np.abs(e[30:, 1]).mean()); return A, B, M, f(l.get("arc") or 0.)[:, 0]


def edges(doc, q, hair):
    from .ops import find, ribbon
    x = set(q) - {"op", "id", "rows", "from", "bulge", "note"}
    if x: raise ValueError(f"edges に無い項目です：{'、'.join(sorted(x))}（使えるのは id、rows、from、bulge、note）")
    l = find(doc, q.get("id"))
    if kind(l) != "panel": raise ValueError("edges で引き直せるのは、束（panel）だけです")
    T = q.get("rows"); ok = isinstance(T, list) and len(T) > 2 and all(isinstance(r, (list, tuple)) and len(r) == 3 and _num(r[0]) and all(isinstance(e, (list, tuple)) and len(e) == 2 and all(map(_num, e)) for e in r[1:]) for r in T)
    if not ok: raise ValueError("rows は [[高さ, [前, 左], [前, 左]], …] を、上から下へ3行以上並べてください")
    z = np.array([r[0] for r in T], float); top = q.get("from", z[0] + 40); bulge = q.get("bulge", .07)
    if (np.diff(z) > -1).any(): raise ValueError("rows は、上から下へ（高さの大きい順に）並べてください")
    if not _num(top) or top < z[0] + 5: raise ValueError("from は、1つ目の行より 5 mm 以上高い所にしてください")
    if not _num(bulge) or not -.5 <= bulge <= .5: raise ValueError("bulge は -0.5〜0.5 です")
    A, B, M, arc = rails(l, doc, hair); high = M[:, 2] > top; k = int(np.argmin(high)) if not high.all() else len(M)
    if k < 4: raise ValueError(f"from（{top:g} mm）より上に、束の付け根がほとんどありません")
    a, b = (np.r_[E[:k], [[*r[i], r[0]] for r in T]] for E, i in ((A, 1), (B, 2))); c = (a + b) / 2; s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(c, axis=0), axis=1))]; s /= s[-1]; n = max(len(l["points"]), 26); u = np.linspace(0, 1, n); a, b = (PchipInterpolator(s, e, axis=0)(u) for e in (a, b)); arc = PchipInterpolator(s, np.r_[arc[:k], [bulge * np.linalg.norm(np.subtract(r[1], r[2])) for r in T]])(u)
    r = ribbon(a, b, (a + b) / 2, hair.C); P = np.asarray(r["points"], float); back = unpuff(P, doc, hair.head); up = np.asarray(puff(dict(volume=float(doc.get("volume", 1.)), locks=[dict(points=back.tolist(), width=[1.] * n)]), hair.head)["locks"][0]["width"], float)
    l.update(points=np.round(back, 2).tolist(), width=np.round(np.maximum(np.asarray(r["width"]) / up, .4), 2).tolist(), twist=r["twist"], arc=np.round(arc, 2).tolist()); return {"変えた束": [l["id"]], **swaying(doc, [l])}


# ---- 向きごとの寄せ
def owner(rows, ids):
    """束の名前ごとの、使う組の番号（無ければ -1）。いちばん長く合う名前の組。同じ長さで2組に合うときは ValueError"""
    out = []
    for k in ids:
        m = sorted(((max(map(len, a)), i) for i, q in enumerate(rows) if (a := [x for x in q["of"] if k.startswith(x)])), reverse=True)
        if len(m) > 1 and m[0][0] == m[1][0]: raise ValueError(f"view：束「{k}」は、{m[1][1] + 1}つ目の組と{m[0][1] + 1}つ目の組の両方に、同じ長さの名前で入っています。どちらか1つにしてください")
        out.append(m[0][1] if m else -1)
    return out


def check(rows, ids):
    """設計値の view を検査して、既定値を埋めた写し"""
    if rows is None: return []
    if not isinstance(rows, list): raise ValueError("hair.json の view は、向きごとに寄せる組を並べた一覧です")
    out = []
    for i, q in enumerate(rows):
        w = f"view[{i}]"
        if not isinstance(q, dict) or set(q) - {"of", "top", "low", "turn", "note"}: raise ValueError(f'{w} は {{"of", "top", "low", "turn"}} の形で書いてください')
        of, t = q.get("of"), q.get("turn")
        if not isinstance(of, list) or not of or not all(isinstance(a, str) and a and any(k.startswith(a) for k in ids) for a in of): raise ValueError(f"{w}.of は、束の名前の頭を並べてください（今は {of!r}）")
        if not _num(q.get("top")) or not _num(q.get("low")) or q["low"] > q["top"] - 10: raise ValueError(f"{w}：low は top より 10 mm 以上低くしてください（頭の中心が 0 の高さ mm）")
        if not isinstance(t, dict) or not t or set(t) - set(STOPS): raise ValueError(f"{w}.turn は、{'・'.join(STOPS)} のどれかの向きごとの角度です")
        g = {k: list(v) if isinstance(v, (list, tuple)) else [v, v] for k, v in t.items()}
        if any(len(v) != 2 or not all(_num(x) and -30 <= x <= 30 for x in v) for v in g.values()): raise ValueError(f"{w}.turn の角度は -30〜30 度です（数1つか、[右から見たとき, 左から見たとき]）")
        out.append(dict(q, turn=g))
    owner(out, ids); return out


def keys(rows, V, piece, names, C, head, clear=.0025):
    """髪の点 V（m）、点ごとの束の番号、束の名前 → 向きごとの項目 {名前: 動かす量 (N,3)}。頭の面へは、今より近くへ入れない（clear m まで）"""
    out = {}; P = V - C; l = np.maximum(np.linalg.norm(P, axis=1), 1e-9)
    of = np.array(owner(rows, names))
    for g, q in enumerate(rows):
        i = np.flatnonzero(of[piece] == g); w = soft(-P[i, 2] * 1000, -q["top"], -q["low"]); i, w = i[w > 0], w[w > 0]
        if not len(i): continue
        was = np.minimum(l[i] - head.radius(P[i] / l[i, None]), clear)
        for a, both in q["turn"].items():
            for tag, side, deg in (("R", -1, both[0]), ("L", 1, both[1])):
                if not deg: continue
                f = np.radians(deg) * side * w; c, s = np.cos(f), np.sin(f); Q = np.stack([P[i, 0] * c - P[i, 1] * s, P[i, 0] * s + P[i, 1] * c, P[i, 2]], 1); r = np.maximum(np.linalg.norm(Q, axis=1), 1e-9); Q *= (1 + np.maximum(was - (r - head.radius(Q / r[:, None])), 0) / r)[:, None]
                out.setdefault(f"AFXF_Design{a}_{tag}", np.zeros((len(V), 3), np.float32))[i] = Q - P[i]
    return out
