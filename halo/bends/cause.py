# Copyright (c) 2026 Lida
"""崩れの原因を、mm と骨の名前で返す。

食い込み：立ち姿で重なっていた2枚が、曲げるとなぜずれるのか。同じ場所の点を、部品の重みで動かした位置と、相手の重みで動かした位置を比べる。
  重み    2枚の骨の重みが違う（靴の口だけ、すねの骨に引かれる など）
  補正    曲げの補正（Pose.…）を、片方だけが受けている（ひもは動くのに、下の布は動かない など）
  折れ目  1枚の部品が、自分に食い込む
  当たり  立ち姿では離れている別の所どうしがぶつかる（上げた腕と髪 など）。重みでは直らない
  近すぎ  同じように動くのに、すき間が足りずに抜ける
伸び：辺の両端が別の骨に付いているのか、補正の量が違うのか、固い物（石・金具）が曲がっているのか。"""
import numpy as np

from ..core.geom import Tree, unit
from ..quality.topo import groups

APART, SAME = .020, .8      # 立ち姿でこれより離れていれば「当たり」m。ずれがこれ未満なら、同じように動いているとみなす mm【仮】
SOLID = .05                 # 固い物とみなす塊の大きさ m
TEXT = {"重み": "骨の重みが違う", "補正": "曲げの補正が片方だけに効く", "折れ目": "自分に折れ込む", "当たり": "離れた所どうしがぶつかる", "近すぎ": "すき間が足りない",
        "固い物": "固い物が、場所ごとに違う骨で動く", "段差": "隣の点の重みが急に変わる", "補正の差": "隣の点の補正の量が急に変わる", "細い面": "もとの辺が短い", "太さ": "2本の骨の平均で、太さが縮む", "ひねり": "ひねりを受ける骨も補正も無い"}


def touch(V, T, X, faces=None):
    """X の各点に、いちばん近い面 → (面の3点の番号 (n,3), 混ぜる割合 (n,3), 面の上の点, 面の向き)"""
    F = T if faces is None else T[faces]; y, f = Tree(V, F).near(X)[:2]; v = F[f]; A, B, C = (V[v[:, i]] for i in range(3)); n = np.cross(B - A, C - A); q = np.maximum((n * n).sum(1), 1e-18)
    u, w = (np.cross(C - B, y - B) * n).sum(1) / q, (np.cross(A - C, y - C) * n).sum(1) / q; b = np.clip(np.stack([u, w, 1 - u - w], 1), 0, 1); return v, b / b.sum(1, keepdims=True), y, unit(n)


def carry(rig, D, P, I, W, X):
    """点 X を、骨 I の重み W（骨, 点）で動かす → (位置, 回転の混ぜ)"""
    A = np.einsum("bn,bij->nij", W, D[I]); return np.einsum("bn,bnj->nj", W, np.stack([(X - rig.H[b]) @ D[b].T + P[b] for b in I])), A


def moved(part, keys, idx):
    """曲げの補正で動く量（休止の座標）"""
    return sum((np.asarray(part.keys[k])[idx] * w for k, w in keys.items() if k in part.keys and abs(w) > 1e-4), np.zeros((len(idx), 3)))


def pieces(t):
    """つながった塊の番号（点のまとめごと）と、塊の大きさ"""
    if not hasattr(t, "_piece"):
        c = groups(t.n, t.E[:, 0], t.E[:, 1]); c = np.unique(c[0] if isinstance(c, tuple) else c, return_inverse=True)[1].ravel(); m = c.max() + 1 if len(c) else 0; lo, hi = np.full((m, 3), np.inf), np.full((m, 3), -np.inf); np.minimum.at(lo, c, t.P); np.maximum.at(hi, c, t.P); t._piece = c, np.linalg.norm(hi - lo, axis=1)
    return t._piece


def points(look, e):
    """件に関わる点の番号 (部品の側, 相手の側)。伸びは辺の両端 (n,2)"""
    t = look.tp[e["part"]]; w = e["worst"]
    if e["kind"] == "伸び":
        first = np.zeros(t.n, int); first[t.g[::-1]] = np.arange(len(t.g))[::-1]; return first[t.E[w["i"]]], None
    return np.unique(t.part.T[w["i"]]), None if e["other"] is None or w["j"] is None else np.unique(look.tp[e["other"]].part.T[w["j"]])


def share(rig, Ia, Wa, Ib, Wb, n=3):
    """平均の重みの差が大きい骨 [(骨, 部品の側, 相手の側)]"""
    a, b = np.zeros(len(rig.names)), np.zeros(len(rig.names)); a[Ia] = Wa.mean(1); b[Ib] = Wb.mean(1); k = np.argsort(-np.abs(a - b))[:n]; return [(rig.names[i], round(float(a[i]), 2), round(float(b[i]), 2)) for i in k if abs(a[i] - b[i]) > .03]


def why(look, e):
    """件 e に cause（原因）と、その根拠の数を足して返す"""
    rig, skin = look.rig, look.skin; pose = next(p for p in look.last if p.name == e["worst"]["pose"])
    if e["kind"] == "痩せ": from .joint import motions; J = list(dict.fromkeys(e["worst"]["joint"])); return e | dict(cause="太さ" if any(motions(look, j, pose) for j in J) else "ひねり", why=dict(断面=round(float(min(e["worst"]["ratio"])), 3), 関節=J))
    D, P = skin.solve(pose); a, b = points(look, e); A = look.tp[e["part"]].part; r = {}
    if e["part"] not in skin.A: return e | dict(cause="当たり", why=r)
    I, W = skin.A[e["part"]]; hi = lambda x: round(float(np.quantile(x, .8)) * 1000, 1) if len(x) else 0.
    if e["kind"] == "伸び":
        t = look.tp[e["part"]]; c, big = pieces(t); u, v = a.T; x = (A.V[u] + A.V[v]) / 2; pu, Ru = carry(rig, D, P, I, W[:, u], x); pv, Rv = carry(rig, D, P, I, W[:, v], x); dw = np.linalg.norm(pu - pv, axis=1); dk = np.linalg.norm(moved(A, pose.all, u) - moved(A, pose.all, v), axis=1)
        solid = float((big[c[t.g[u]]] < SOLID).mean()); r = dict(重みで=hi(dw), 補正で=hi(dk), 骨=share(rig, I, W[:, u], I, W[:, v]), 固い塊=round(solid, 2)); cause = "固い物" if solid > .6 else "補正の差" if dk.mean() > dw.mean() else "段差"
        return e | dict(cause=cause, why=r)
    if e["other"] is None or e["other"] == e["part"]: k = moved(A, pose.all, a); return e | dict(cause="折れ目", why=dict(補正で=hi(np.linalg.norm(k, axis=1)), 骨=[(rig.names[I[i]], round(float(W[i, a].mean()), 2), None) for i in np.argsort(-W[:, a].mean(1))[:3]]))
    B = look.tp[e["other"]].part; X = A.V[a]; v, m, y, n = touch(B.V, B.T, X); away = np.linalg.norm(X - y, axis=1)
    if e["other"] not in skin.A or np.median(away) > APART: return e | dict(cause="当たり", why=dict(立ち姿の距離=round(float(np.median(away)) * 1000, 1)))
    J, U = skin.A[e["other"]]; Ub = np.einsum("bnk,nk->bn", U[:, v], m); pa, Ra = carry(rig, D, P, I, W[:, a], X); pb, Rb = carry(rig, D, P, J, Ub, X)
    ka = moved(A, pose.all, a); kb = np.einsum("nkj,nk->nj", moved(B, pose.all, v.ravel()).reshape(-1, 3, 3), m); ka, kb = np.einsum("nij,nj->ni", Ra, ka), np.einsum("nij,nj->ni", Rb, kb); dw, dk = np.linalg.norm(pa - pb, axis=1), np.linalg.norm(ka - kb, axis=1)
    side = float(((X - y) * n).sum(1).mean()); r = dict(重みで=hi(dw), 補正で=hi(dk), 部品の補正=hi(np.linalg.norm(ka, axis=1)), 相手の補正=hi(np.linalg.norm(kb, axis=1)), 骨=share(rig, I, W[:, a], J, Ub), 立ち姿の距離=round(float(np.median(away)) * 1000, 1), 外側=e["part"] if side > 0 else e["other"])
    return e | dict(cause="近すぎ" if max(r["重みで"], r["補正で"]) < SAME else "重み" if dw.mean() >= dk.mean() else "補正", why=r)


def words(e):
    """人が読む1行"""
    w = e["why"]; k = e["worst"]; what = f"{e['part']} × {e['other']}" if e["other"] and e["other"] != e["part"] else e["part"]
    size = f"{k['depth']:.1f}倍に伸びる" if e["kind"] == "伸び" else f"{e['total']}面" if e["kind"] == "裏返り" else f"断面積 {w['断面']:.0%}・{'・'.join(w['関節'])}" if e["kind"] == "痩せ" else f"交線 {e['size']:.0f} mm・深さ {k['depth']:.1f} mm"
    s = f"{e['kind']}　{what}　{e['place']}（{e['side']}）　{k['pose']}（{size}）　原因：{TEXT[e['cause']]}"
    if e["cause"] in ("重み", "段差") and w.get("骨"): s += "　" + "・".join(f"{n} {a:.0%}" + (f" と {b:.0%}" if b is not None else "") for n, a, b in w["骨"])
    if "重みで" in w: s += f"　ずれ：重みで {w['重みで']} mm・補正で {w['補正で']} mm"
    return s
