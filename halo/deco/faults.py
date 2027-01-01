# Copyright (c) 2026 Lida
"""飾りの違う所を探して、印にする（halo/notes_auto.py の FIND から呼ぶ）。描画は使わない。

  飾りの位置   設定画の色分けの絵と、飾りの真ん中を向きごとに比べ、どの向きにも共通する立体のずれだけを出す。向きごとにばらばらな分は、絵の側のずれとして捨てる。髪に乗せた飾りが髪に当たって戻れない分も数えない
                deco.json の飾りに "照合": {"シート": "hair16", "色": "#808080"} と書いた物だけ
  飾りの埋まり 頭の飾りが、髪や肌の外の面より内側にある所
  飾りの浮き   頭の飾りが髪から離れている所、翼の付け根が肌から離れている所
  羽の刺さり   翼を閉じる・立ち姿・開くの3つで、羽軸が体・服を通る所（髪とは調べない）
見つからない＝良い、ではない。形や色の良し悪しは見ない。"""
import numpy as np
from ..core.geom import Tree, normals
from .rest import behind
LIMIT = {"飾りの位置": 6., "飾りの埋まり": 3., "飾りの浮き": 9., "羽の刺さり": 1.}
UNIT = {"飾りの位置": "mm", "飾りの埋まり": "mm", "飾りの浮き": "mm", "羽の刺さり": "枚"}
WORD = (("前", "後ろ"), ("本人の左", "本人の右"), ("上", "下"))


def _items(eyes):
    """[(設計値, [部品])]。人物に付いている物だけ"""
    from . import data
    b = eyes.scene.base; Q = data.load(eyes.scene.folder)["飾り"]; return [(q, L) for q in Q if not q.get("隠す") for L in [[p for n, p in b.parts.items() if n.startswith(q["名"] + ".")]] if L]


def _cover(eyes):
    """髪と肌の面（休止の形）と、頭の中心"""
    m = eyes.memo
    if "飾りの下" not in m:
        b = eyes.scene.base; L = [p for n, p in b.parts.items() if n == "Halo_Hair" or p is b.face]; o = np.cumsum([0] + [len(p.V) for p in L]); m["飾りの下"] = Tree(np.concatenate([p.V for p in L]), np.concatenate([np.asarray(p.T) + k for p, k in zip(L, o)])), np.asarray(b.landmarks["head_center"], float)
    return m["飾りの下"]


def _note(eyes, find, key, p, at, value, text, want, score, pose="立ち", kind="pin"):
    from .. import notes_auto as A
    s = eyes.scene; M = [dict(kind=kind, at=[A.spot(s, p.name, p, int(v)) for v in at])]; c = p.V[at].mean(0) - np.array([-.04, 0, 0]); v = A.look_at(s, M, np.degrees(np.arctan2(c[1], c[0])), pose=pose, wide=.3); v["hidden"] = []
    return dict(find=find, key=f"{find}:{key}", value=round(float(value), 1), text=text, want=want, marks=M, view=v, score=float(score))


def _spread(V, i, n=5):
    """番号の列 i から、離れた点を n 個"""
    i = np.asarray(i); out = [i[0]]
    while len(out) < min(n, len(i)):
        d = np.min([np.linalg.norm(V[i] - V[k], axis=1) for k in out], 0)
        if d.max() <= .004: break      # 残りはどれも、選んだ点の 4mm 以内
        out.append(i[d.argmax()])
    return list(dict.fromkeys(out)) if len(i) else []


def buried(eyes):
    tr, C = _cover(eyes); out = []; I = _items(eyes)
    for q, P in I:
        if q["種類"] == "翼": continue
        for p in P:
            if p.name.endswith(".R"): continue      # 左と鏡
            d = p.V - C; r = np.linalg.norm(d, axis=1); d = d / r[:, None] + 0.; t, f = tr.ray(C + d * .6, -d, .6); x = np.where(f >= 0, (.6 - t - r) * 1000, -99)
            top = next(((w, y) for w, Y in I if w["種類"] == "花" for y in Y if y.name[-2:] == p.name[-2:]), None) if q["種類"] == "羽飾り" else None
            if top: x = np.where(behind(p.V, top[1], top[0]["外"]), -99, x)
            i = np.flatnonzero(x > LIMIT["飾りの埋まり"])
            if len(i) < max(6, .01 * len(x)): continue
            i = i[x[i].argsort()[::-1]]; v = float(np.percentile(x[i], 95)); out.append(_note(eyes, "飾りの埋まり", p.name, p, _spread(p.V, i[:max(6, len(i) // 2)]), v, f"{p.name.split('.')[0]}が髪か肌に{v:.0f}mm 埋まっている（点の{100 * len(i) / len(x):.0f}%）", "髪の外へ出す（deco.json の 付ける・離す）", v / 3 * min(1.5, len(i) / len(x) * 10)))
    return out


def loose(eyes):
    tr, C = _cover(eyes); b = eyes.scene.base; out = []; lim = LIMIT["飾りの浮き"]
    for q, P in _items(eyes):
        for p in P:
            if p.name.endswith(".R"): continue
            if q["種類"] == "翼":
                if not q.get("付ける", {}).get("肌へ", True): continue
                i = np.flatnonzero(p.piece == p.pieces.index("腕")); a = np.asarray(p.at)[i]; e = i[a == a.min()]; c = p.V[e].mean(0); f = b.face; k = int(np.linalg.norm(f.V - c, axis=1).argmin()); v = float((c - f.V[k]) @ normals(f.V, np.asarray(f.T))[k] * 1000)
                if v > -1: out.append(_note(eyes, "飾りの浮き", p.name, p, e[:1], max(v, 0) + 1, f"{q['名']}の付け根が、肌から{max(v, 0):.0f}mm 離れている", "付け根を肌の中へ入れる（halo/deco/make.py の _root）", 4.)); 
                continue
            use = np.arange(len(p.V)) if q["種類"] != "羽飾り" else np.flatnonzero(np.asarray(p.piece) >= 0); n = np.array(q.get("外", [0, 0, 0]), float)
            if n.any(): use = np.flatnonzero(np.linalg.norm(p.V - p.V.mean(0), axis=1) < .025) if q["種類"] == "花" else use; g = np.zeros(len(use), int)      # 花は真ん中、羽飾りは全体で、いちばん近い所
            else: g = np.round(np.degrees(np.arctan2(p.V[:, 1], p.V[:, 0] - C[0])) / 8).astype(int)      # 頭を囲む物は、角度ごと
            near = np.linalg.norm(tr.near(p.V[use])[0] - p.V[use], axis=1) * 1000; K = np.unique(g); m = np.array([near[g == k].min() for k in K]); bad = K[m > lim]
            if not len(bad): continue
            v = float(m.max()); i = [use[np.flatnonzero(g == k)[near[g == k].argmin()]] for k in bad]; out.append(_note(eyes, "飾りの浮き", p.name, p, _spread(p.V, i), v, f"{p.name.split('.')[0]}が髪から{v:.0f}mm 浮いている", "髪へ寄せる（deco.json の 位置・前後・付ける）", v / lim))
    return out


def stabbed(eyes):
    from .check import pierce
    s = eyes.scene; b = s.base; D, P = s.poses["立ち"]; out = []; word = {-1.: "閉じると", 0.: "立ち姿で", 1.: "開くと"}
    for q, L in _items(eyes):
        if q["種類"] != "翼": continue
        G = {}
        for h in pierce(b, q, D, P, (-1, 0, 1)): G.setdefault((h["翼"], h["相手"]), []).append(h)
        for (w, n), H in G.items():
            if w == "R" and ("L", n) in G: continue
            h = max(H, key=lambda x: len(x["羽根"])); p = b.parts[f"{q['名']}.{w}"]; at = [np.flatnonzero(p.piece == p.pieces.index(k)) for k in h["羽根"][:6]]; at = [int(i[np.argsort(np.asarray(p.at)[i] if p.at is not None else np.arange(len(i)))[len(i) // 6]]) for i in at]; k = len(h["羽根"]); side = "左右の" if ("R", n) in G and w == "L" else ""
            out.append(_note(eyes, "羽の刺さり", f"{q['名']}:{n}", p, at, k, f"{word[h['開き']]}、{side}羽根{k}枚が{n}を通る（{'、'.join(h['羽根'][:3])}{' ほか' if k > 3 else ''}）", f"羽根か{n}を動かして、重ならないようにする", 1 + k / 8))
    return out


def _views(eyes, sheet):
    """シートの向きごとの (カメラ, 色分けの絵のコマ)。頭の目印（hair_marks.json）があれば、今の頭へ合わせたカメラを使う"""
    from ..hair.art import Art
    s = eyes.scene; a = eyes.memo.setdefault("飾りの絵", None) or Art(s.folder, s.base.landmarks); eyes.memo["飾りの絵"] = a
    if sheet not in a.marks: raise ValueError(f"hair_marks.json に {sheet} の目印がありません。飾りの位置は、頭の目印のあるシートで比べます")
    return [(c, a.tile(sheet, i, "parts", 400).astype(int)) for i, c in enumerate(a.cams(sheet))]


def moved(q, P, views, solid, px=240, wall=None):
    """飾り q の、設定画に対する立体のずれ → (ずれ [前後, 左右, 上下] mm, 向きごとの残り mm, 使った向きの数)。ずれ＝今の位置 − 設定画の位置。wall: 動けない向き（髪の面の外向き）。面に沿うずれだけを解く"""
    import cv2
    tree, own, names = solid; hue = np.array([int(q["照合"]["色"][i:i + 2], 16) for i in (1, 3, 5)]); pair = any(p.name.endswith(".R") for p in P); R, Y = [], []
    for c, a in views:
        H = c["h"]; g = (np.arange(px) + .5) / px - .5; X, Z = np.meshgrid(g * H, -g * H); n = c["n"]; O = (c["o"] + X[..., None] * c["r"] + Z[..., None] * c["u"] + n * 1.5).reshape(-1, 3); _, t = tree.ray(O, np.broadcast_to(-n, O.shape) + 0., 4.); I = np.where(t >= 0, own[np.maximum(t, 0)], -1).reshape(px, px); A = cv2.resize((np.abs(a - hue).max(2) < 44).astype(np.uint8), (px, px), interpolation=cv2.INTER_AREA) > 0; k, lab, st, mid = cv2.connectedComponentsWithStats(cv2.dilate(A.astype(np.uint8), np.ones((3, 3), np.uint8))); mm = H * 1000
        for sd in ("L", "R") if pair else ("",):
            M = np.isin(I, [j for j, m in enumerate(names) if m.startswith(q["名"] + ".") and (not sd or m.endswith("." + sd))])
            if M.sum() < 30: continue
            v, u = np.nonzero(M); x, z = (u.mean() + .5) / px - .5, .5 - (v.mean() + .5) / px; B = A
            if sd:      # 左右2つの物は、今の位置に近い方の塊
                j = min((j for j in range(1, k) if st[j, 4] > 30), key=lambda j: np.hypot(mid[j][0] - u.mean(), mid[j][1] - v.mean()), default=None)
                if j is None or np.hypot(mid[j][0] - u.mean(), mid[j][1] - v.mean()) * mm / px > 45: continue
                B = A & (lab == j)
            if B.sum() < 30 or not .5 < M.sum() / B.sum() < 2: continue      # 片方だけ隠れている向きは、真ん中が比べられない
            v, u = np.nonzero(B); f = np.array([1, -1 if sd == "R" else 1, 1.]); w = min(M.sum(), B.sum()) ** .5
            for e, d in ((c["r"], x - ((u.mean() + .5) / px - .5)), (c["u"], z - (.5 - (v.mean() + .5) / px))): R.append(e * f * w); Y.append(d * mm * w)
    if len(R) < 6: return None
    R, Y = np.array(R), np.array(Y); w = np.linalg.norm(R, axis=1); k = np.ones(len(Y))
    if not pair: R = R * [1, 0, 1]      # 真ん中の物は、左右へずらさない
    if wall is not None: B = np.linalg.svd(np.asarray(wall, float)[None])[2][1:].T; R = R @ B
    for _ in range(8): d = np.linalg.lstsq(R * k[:, None], Y * k, rcond=None)[0]; e = np.abs(R @ d - Y) / w; k = np.minimum(1, 4 / np.maximum(e, 1e-6)) ** .5      # 1つの向きだけ大きく外れる分は、軽くする
    return (d if wall is None else B @ d), float(np.median(e)), len(Y) // 2


def place(eyes):
    b = eyes.scene.base; out = []; L = [(q, P) for q, P in _items(eyes) if q.get("照合")]
    if not L: return []
    wing = [q["名"] + "." for q, _ in _items(eyes) if q["種類"] == "翼"]; S = [p for n, p in b.parts.items() if not any(n.startswith(w) for w in wing) and n not in getattr(b, "helpers", ()) and any(getattr(m, "visible", True) for m in p.mats)]; o = np.cumsum([0] + [len(p.V) for p in S]); solid = Tree(np.concatenate([p.V for p in S]), np.concatenate([np.asarray(p.T) + k for p, k in zip(S, o)])), np.repeat(np.arange(len(S)), [len(p.T) for p in S]), [p.name for p in S]
    for q, P in L:
        r = moved(q, P, _views(eyes, q["照合"]["シート"]), solid)
        if r is None: continue
        d, rest, n = r
        if q.get("付ける", {}).get("離す") is not None:      # 髪に乗せた物は、髪に当たって戻れない向き（外側）の分を数えない
            v = np.array(q.get("外") or [1., 0, 0], float); v /= np.linalg.norm(v)
            if d @ v > 0: d, rest, n = moved(q, P, _views(eyes, q["照合"]["シート"]), solid, wall=v)
        size = float(np.linalg.norm(d))
        if size < LIMIT["飾りの位置"] or size < 1.2 * rest: continue
        say = "、".join(f"{WORD[i][0 if d[i] > 0 else 1] if i != 1 else ('外側' if d[i] > 0 else '内側')}へ{abs(d[i]):.0f}mm" for i in np.abs(d).argsort()[::-1] if abs(d[i]) > 2.5); p = P[0]; k = int(np.linalg.norm(p.V - p.V.mean(0), axis=1).argmin())
        out.append(_note(eyes, "飾りの位置", q["名"], p, [k], size, f"{q['名']}が、設定画より{say}ずれている（{n}か所の比べ。絵どうしの食い違い 約{rest:.0f}mm）", "逆の向きへ動かす（deco.json の 位置）。髪に当たって戻れない分は、髪の形を見る", size / LIMIT["飾りの位置"] * 1.5))
    return out


FIND = {"飾りの位置": place, "飾りの埋まり": buried, "飾りの浮き": loose, "羽の刺さり": stabbed}
