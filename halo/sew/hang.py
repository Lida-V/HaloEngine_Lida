# Copyright (c) 2026 Lida
"""着物の袖とマントの、垂れる骨。shell（top）と cape の中に "sway" を書く。計算は halo/move/sway.py が受け持つ。

shell の袖： "sway": {"stations": [.34, .62, .9], "joints": 3, "start": 5, "feel": {…}}      stations は腕に沿った所（肩 0〜手首 1）、start は腕の軸から何 cm 下で揺れ始めるか
cape：       "sway": {"columns": 9, "joints": 4, "feel": {…}}                               columns は骨の列の数（左の端から右の端まで）

服を着せたとき（bind）に、骨の場所と重みを p.hang に用意しておき、人物の骨がそろってから attach で付ける。
付ける前の重みは、列の付け根の骨にまとめてある。骨を付けても、揺らさない姿の形は変わらない。"""
import numpy as np
from ..core.geom import ss, unit
RANGE = dict(joints=(2, 8), start=(1, 20), columns=(3, 16))
MOST = 256


def check(q, name, kind):
    from ..move.sway import FEEL_KEYS
    ok = {"sleeve": {"stations", "joints", "start", "feel"}, "cape": {"columns", "joints", "feel"}}[kind]; q = dict(q); w = f"{name}: sway"; bad = set(q) - ok
    if bad: raise ValueError(f"{w} に知らない項目があります：{'、'.join(sorted(bad))}（使えるのは {'・'.join(sorted(ok))}）")
    for k, d in dict(joints=3 if kind == "sleeve" else 4, **({"start": 5} if kind == "sleeve" else {"columns": 9})).items():
        v, (a, b) = q.setdefault(k, d), RANGE[k]
        if isinstance(v, bool) or not isinstance(v, (int, float)) or not a <= v <= b or k != "start" and v != int(v): raise ValueError(f"{w}.{k} は {a}〜{b} の{'数' if k == 'start' else '整数'}です（今は {v!r}）")
    if kind == "sleeve":
        s = q.setdefault("stations", [.34, .62, .9])
        if not isinstance(s, list) or len(s) < 2 or not all(isinstance(x, (int, float)) and .1 <= x <= 1.05 for x in s) or sorted(s) != s: raise ValueError(f"{w}.stations は、0.1〜1.05 の所を肩に近い順に2つ以上並べてください（今は {s!r}）")
    f = q.setdefault("feel", {})
    if not isinstance(f, dict) or set(f) - set(FEEL_KEYS) or not all(isinstance(v, (int, float)) and not isinstance(v, bool) and v >= 0 for v in f.values()): raise ValueError(f"{w}.feel は {'・'.join(FEEL_KEYS)} の 0 以上の数です（今は {f!r}）")
    return q


def along(x, stops):
    """位置 x の、節ごとの重み (n, 節の数)。節のまん中で 1、境で半々"""
    m = len(stops) - 1; c = (stops[1:] + stops[:-1]) / 2; W = np.zeros((len(x), m))
    for i in range(m): W[:, i] = np.interp(x, c, np.eye(m)[i])
    return W


def fold(p, W, chains):
    """列の重みを付け根の骨へまとめた重みを p.W に、列の重みを p.hang に入れる。chains [(骨の名前, 関節, 付け根の骨, 種類, 揺れ方)]、W {列の骨: 重み}"""
    n = len(p.V); t = sum(W.values()) if W else np.zeros(n); p.W = {k: v * (1 - t) for k, v in p.W.items()}
    for names, _, root, *_r in chains:
        for b in names: p.W[root] = p.W.get(root, np.zeros(n)) + W[b]
    s = sum(p.W.values()); p.W = {k: v / s for k, v in p.W.items() if v.max() > 1e-4}; p.hang = dict(W=W, chains=chains)


def sleeves(p, at, q):
    """shell の袖。腕より下へ垂れる袋に、腕に沿って列を並べる"""
    q = check(q, p.name, "sleeve"); V = p.shell["form"][p.node]; m = q["joints"]; W, C = {}, []
    net = p.shell["net"]; tier = np.zeros(len(net.P))      # 袖の格子の中だけ。胴とのつなぎ目では 0 から始める
    for g, n in zip(net.G, net.names):
        if "袖" in n: tier[g] = ss(.03, .26, np.linspace(0, 1, g.shape[0]))[:, None]
    tier = tier[p.node]
    for s, sg in (("L", 1), ("R", -1)):
        sh, el, wr = (at[f"{k}.{s}"] for k in ("UpperArm", "Forearm", "Hand")); y = V[:, 1] * sg; Y = np.array([abs(sh[1]) + (abs(wr[1]) - abs(sh[1])) * t for t in q["stations"]]); z0 = sh[2] - q["start"] / 100; bag = (y > 0) & (tier > .3) & (V[:, 2] < z0); J = []
        if bag.sum() < 30: continue
        for t in Y: d = np.abs(y - t); k = bag & (d < .02); k = k if k.sum() > 5 else bag & (d < .05); low = np.percentile(V[k, 2], 1) if k.any() else z0 - .05; x = float(np.median(V[k, 0])) if k.any() else sh[0]; J.append(np.c_[np.full(m + 1, x), np.full(m + 1, t * sg), np.linspace(z0, min(low, z0 - .03), m + 1)])
        J = np.array(J); share = (1 - ss(z0 - .022, z0 + .022, V[:, 2])) * tier * (y > 0)
        for i in range(len(Y)):
            root = f"UpperArm.{s}" if q["stations"][i] < (abs(el[1]) - abs(sh[1])) / (abs(wr[1]) - abs(sh[1])) else f"Forearm.{s}"; names = [f"{p.name}袖{i + 1}_{j + 1}.{s}" for j in range(m)]; col = np.interp(y, Y, np.eye(len(Y))[i]); L = along(-V[:, 2], -J[i, :, 2])
            for j, b in enumerate(names): W[b] = share * col * L[:, j]
            C.append((names, J[i], root, "sleeve", q["feel"]))
    if C: fold(p, W, C)


def drop(p, base, D, P, k=0, back=None):
    """揺らさない姿勢 (D, P) で、列を重さで垂らした形 (n, 3)。形へ戻る力と重さのつり合う向き（halo/move/sway.py と同じ強さ）。絵を焼くときに使う。
    back 戻る力。手本の絵の袖の傾きに合わせて読むときに書く（省くと、動かすときの値）"""
    from ..move.sway import FEEL
    from .sway import posed
    from ..core.geom import normals
    X = posed(p, base, D[:, k:k + 1], P[:, k:k + 1])[0]; h = getattr(p, "hang", None)
    if not h: return X
    key = base.drive(D[:, k:k + 1]); V = p.V + sum((float(np.ravel(key[n])[0]) * d for n, d in p.keys.items() if n in key), np.zeros_like(p.V)); t = np.zeros(len(V)); add = np.zeros_like(V); root_ = np.zeros_like(V)
    for names, J, root, kind, feel in h["chains"]:
        q = {**FEEL[kind], **feel, **({"back": back} if back else {})}; i = base.rig.i[root]; R0, o = D[i, k], P[i, k]; H = base.rig.H[i]; c = R0 @ (J[0] - H) + o; R1 = R0
        for j, b in enumerate(names):
            u = unit(R0 @ (J[j + 1] - J[j])); g = unit(u * q["back"] + np.array([0, 0, -9.8 * q["gravity"]])) if kind == "sleeve" else u; v = np.cross(u, g); s_, c_ = np.linalg.norm(v), float(u @ g)
            if s_ > 1e-6: a = v / s_; K = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]]); R1 = (np.eye(3) + s_ * K + (1 - c_) * K @ K) @ R0
            w = h["W"][b][:, None]; add += w * ((V - J[j]) @ R1.T + c); root_ += w * ((V - H) @ R0.T + o); c = c + R1 @ (J[j + 1] - J[j])
    return X - root_ + add


def attach(base):
    """用意した列を、人物の骨へ足す → 足した列"""
    from ..edit import four
    rig, first, new = base.rig, list(base.rig.names), []
    for p in base.parts.values():
        h = getattr(p, "hang", None)
        if not h or h.get("done"): continue
        for names, J, root, kind, feel in h["chains"]:
            for j, b in enumerate(names): rig.b[b] = dict(head=J[j].tolist(), tail=J[j + 1].tolist(), parent=root if not j else names[j - 1]); w = h["W"][b]; p.W[root] = np.maximum(p.W.get(root, 0) - w, 0); p.W[b] = w
            new.append(dict(bones=list(names), kind=kind, feel=dict(feel)))
        p.W = four({k: v for k, v in p.W.items() if v.max() > 1e-4}); h["done"] = True
    if new:
        rig.refresh(first); base.chains += new; base._balls = None
        if len(rig.names) > MOST: raise ValueError(f"服の揺れの骨を足すと、人物の骨が {len(rig.names)} 本になります。描けるのは {MOST} 本までなので、sway の列か節を減らしてください")
    return new
