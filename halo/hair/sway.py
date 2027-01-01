# Copyright (c) 2026 Lida
"""髪の揺れの骨。hair.json の "sway" から、垂れる束へ骨の列と重みを付ける。計算は halo/move/sway.py が受け持つ。

"sway": [{"name": "後ろ", "of": ["後ろ髪", "後ろ束"], "top": -95, "cols": 7, "joints": 6},
         {"name": "横", "of": ["横髪"], "top": -60, "cols": 2, "joints": 3, "mirror": true, "feel": {"back": 18}}]
of      名前の頭で束を選ぶ。書いていない束は、頭に固定のまま（前髪・編み込み・頭頂など）
top     揺れ始める高さ（mm、頭の中心が 0）。それより上は頭に固定で、少しずつ骨へ移る
cols    頭のまわりに並べる骨の列の数      joints 上から下までの節の数
mirror  左右に分けて、同じ列を作る（顔の両わきの髪）
feel    揺れ方。back 形へ戻る強さ・air 空気の抵抗・wind 風の受け方・gravity 重さ・bend 1節の曲がりの上限（度）など。省くと髪の既定
droop   0〜1。作った形を保つ（0）か、重さに任せて垂れる（1）か。胸や肩に乗って曲がっている髪は、上げておくと、首を振っても曲がった形のまま横へ跳ねない
off     頭の面からこの長さ（mm）より近い所は、頭に固定する。1本の束が、頭の上を通ってから結び目の先へ垂れる髪（strands → tie）で、垂れた所だけを揺らす
stay    0〜1（既定 .75）。首だけ回したとき、頭と一緒に回る（0）か、体の前や背中の元の場所に残る（1）か
avoid   ["背中の羽"] のように部品の名前の頭を並べると、その組の髪だけがその物をよける。省くとよけない（体と服は、いつもよける）。計算は halo/move/avoid.py

重みは束ごとでなく、場所（頭のまわりの向きと高さ）だけで決める。重なった束が同じように動くので、動いても互いに食い込まない"""
import numpy as np
from ..core.geom import chain_weights
KEYS = {"name", "of", "top", "cols", "joints", "mirror", "feel", "droop", "stay", "off", "avoid", "note"}
RANGE = dict(top=(-600, 60), cols=(1, 16), joints=(1, 10), droop=(0, 1), stay=(0, 1), off=(0, 120))
MOST = 90      # 髪に使う骨の上限。描画は人物全体で256本まで


def check(rows, ids):
    """検査して既定値を埋めた写し。ids: 束の名前"""
    from ..move.sway import FEEL_KEYS
    if rows is None: return []
    if not isinstance(rows, list): raise ValueError("hair.json の sway は、揺らす組を並べた一覧です")
    out, seen, used = [], set(), {}
    for i, q in enumerate(rows):
        w = f"sway[{i}]"
        if not isinstance(q, dict): raise ValueError(f"{w} は {{\"name\", \"of\", \"top\", …}} の形で書いてください")
        q = dict(q); x = set(q) - KEYS; n = q.get("name")
        if x: raise ValueError(f"{w} に知らない項目があります：{'、'.join(sorted(x))}")
        if not isinstance(n, str) or not n.strip() or n in seen: raise ValueError(f"{w}.name は、重ならない名前にしてください（今は {n!r}）")
        seen.add(n); w += f"「{n}」"; of = q.get("of")
        if not isinstance(of, list) or not of or not all(isinstance(a, str) and a and any(k.startswith(a) for k in ids) for a in of): raise ValueError(f"{w}.of は、束の名前の頭を並べてください（今は {of!r}）")
        for k in ids:
            if any(k.startswith(a) for a in of):
                if k in used: raise ValueError(f"{w}：束「{k}」は「{used[k]}」でも揺らしています。どちらか1つにしてください")
                used[k] = n
        for k, de in (("top", None), ("cols", 1), ("joints", 3), ("droop", 0), ("stay", .75), ("off", 0)):
            if k == "off" and k not in q: continue
            v, (lo, hi) = q.setdefault(k, de), RANGE[k]
            if isinstance(v, bool) or not isinstance(v, (int, float)) or not lo <= v <= hi or k in ("cols", "joints") and v != int(v): raise ValueError(f"{w}.{k} は {lo}〜{hi} の{'整数' if k in ('cols', 'joints') else '数'}です（今は {v!r}）")
        if not isinstance(q.setdefault("mirror", False), bool): raise ValueError(f"{w}.mirror は true か false です")
        if "avoid" in q and not (isinstance(q["avoid"], list) and q["avoid"] and all(isinstance(a, str) and a.strip() for a in q["avoid"])): raise ValueError(f"{w}.avoid は、よける部品の名前の頭を並べてください。例 [\"背中の羽\"]（今は {q['avoid']!r}）")
        f = q.setdefault("feel", {})
        if not isinstance(f, dict) or set(f) - set(FEEL_KEYS) or any(isinstance(v, bool) or not isinstance(v, (int, float)) or not np.isfinite(v) or v < 0 for v in f.values()): raise ValueError(f"{w}.feel は {'・'.join(FEEL_KEYS)} の 0 以上の数です（今は {f!r}）")
        out.append(q)
    n = sum(q["cols"] * q["joints"] * (2 if q["mirror"] else 1) for q in out)
    if n > MOST: raise ValueError(f"sway の骨が {n} 本あります。cols × joints の合計（mirror は2倍）を {MOST} 本までにしてください")
    return out


def _round(V, C): return np.degrees(np.arctan2(V[:, 1], -(V[:, 0] - C[0])))      # 頭のまわりの向き（度）。真後ろ 0、本人の左が正


def _columns(V, C, q):
    """揺れる点 V から、列の向き (n,) と、関節 (n, 節+1, 3)"""
    n, m = q["cols"], q["joints"]; top = C[2] + q["top"] / 1000; low = V[V[:, 2] < top]
    if len(low) < 30: raise ValueError(f"sway「{q['name']}」の束は、top（{q['top']} mm）より下にほとんどありません。top を上げてください")
    a = _round(low, C); lo, hi = np.percentile(a, [1, 99]); step = (hi - lo) / n; A = lo + step * (np.arange(n) + .5); end = np.percentile(low[:, 2], 1); Z = np.linspace(top, end, m + 1); J = np.zeros((n, m + 1, 3)); gap = (top - end) / m
    for i in range(n):
        at = []
        for z in Z:      # その向き・その高さの髪の真ん中。毛先で髪が無い所は、上から続く向きへ延ばす
            for r in (1., 1.6):
                k = (np.abs(a - A[i]) < step * .6 * r) & (np.abs(low[:, 2] - z) < gap * .22 * r)
                if k.sum() > 7: break
            at.append(low[k, :2].mean(0) if k.sum() > 7 else at[-1] + (at[-1] - at[-2]) if len(at) > 1 else at[-1] if at else low[:, :2].mean(0))
        P = np.array(at); 
        if m > 2: P[1:-1] = .5 * P[1:-1] + .25 * (P[:-2] + P[2:])
        J[i] = np.c_[P, Z]
    return A, J


def _dense(part, mine):
    """列と関節を決めるための点。網目の段を抜いた髪（thin）では、抜いた所の点も補う"""
    f = getattr(part, "fill", None); V = part.V[mine]
    if f is None: return V
    I, w = f; k = mine[I[:, 0]]; return np.concatenate([V, (part.V[I[k]] * w[k][..., None]).sum(1)])


def attach(base, part, rows, C):
    """髪の部品 part（piece・pieces つき）へ骨を足し、重みを書く → 足した列。元の骨の並びは変えない"""
    rig = base.rig; first = list(rig.names); names = np.array(part.pieces); W = {"Head": np.ones(len(part.V))}; chains = []
    for q in rows:
        mine = np.isin(part.piece, np.flatnonzero([any(n.startswith(a) for a in q["of"]) for n in names]))
        more = _dense(part, mine); free = 1.
        if q.get("off"):      # 頭に沿う所は動かさない
            from ..strand.head import Head
            h = Head.of(base); far = lambda P: (lambda d, r: np.clip((d - h.radius((P - h.C) / np.maximum(d, 1e-9)[:, None]) - r) / (.8 * r), 0, 1))(np.linalg.norm(P - h.C, axis=1), q["off"] / 1000); free = far(part.V); free = free * free * (3 - 2 * free); more = more[far(more) > .5]
        for tag, side, half in ((".L", part.V[:, 1] > 0, more[:, 1] > 0), (".R", part.V[:, 1] <= 0, more[:, 1] <= 0)) if q["mirror"] else (("", True, slice(None)),):
            k = np.flatnonzero(mine & side)
            if not len(k): continue
            V = part.V[k]; A, J = _columns(more[half], C, q); m = q["joints"]; g = np.clip(_round(V, C), A.min(), A.max()); o = np.argsort(A); own = {}
            for j in o: own[j] = np.interp(g, A[o], (o == j) * 1.)
            z = J[0, :, 2]; st = [z[0] + .012] + [(z[c] + z[c + 1]) / 2 for c in range(m)]
            for j in range(q["cols"]):
                b = [f"HairSway_{q['name']}{j}{tag}_{c}" for c in range(m)]
                for c in range(m): rig.b[b[c]] = dict(head=J[j, c].tolist(), tail=J[j, c + 1].tolist(), parent="Head" if not c else b[c - 1])
                chains.append(dict(bones=b, kind="hair", snug=True, front=bool(J[:, 0, 0].mean() > C[0]), droop=q["droop"], stay=q["stay"], feel=dict(q["feel"]), **({"avoid": list(q["avoid"])} if q.get("avoid") else {})))
                for x, w in chain_weights(["Head"] + b, V[:, 2], st).items():
                    if x != "Head": W.setdefault(x, np.zeros(len(part.V), np.float32))[k] = w * own[j] * (free if np.isscalar(free) else free[k])
    swing = sum(w for n, w in W.items() if n != "Head"); W["Head"] = np.clip(1. - swing, 0, 1) if chains else W["Head"]; part.W = W; rig.refresh(first); base.chains += chains; return chains
