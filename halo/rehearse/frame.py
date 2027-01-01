# Copyright (c) 2026 Lida
"""動かす前の構造。人物：骨の左右差・関節の位置・重みの合計・立ち姿の重心・どこにも付いていない部品。物：重さ・重心・倒れる角度・浮いた部品・いちばん弱い断面。"""
import json
from pathlib import Path

import numpy as np

from .probes import BAD, OK, WARN, Find

# 材質: (密度 kg/m³, 曲げに耐える目安 MPa)。どれも【仮】の代表値
STUFF = {"木": (650, 12.), "石": (2500, 5.), "大理石": (2700, 7.), "鉄": (7850, 160.), "銀": (10400, 90.), "金": (17000, 60.), "真鍮": (8500, 120.), "ガラス": (2500, 20.), "革": (900, 4.), "布": (300, 1.), "樹脂": (1100, 25.)}
WORDS = (("木", ("wood", "木", "幹", "柄")), ("石", ("stone", "石", "rock", "岩")), ("鉄", ("iron", "steel", "鉄", "鋼", "metal", "刃", "金具")), ("真鍮", ("brass", "真鍮")), ("金", ("gold", "金")), ("銀", ("silver", "銀")), ("ガラス", ("glass", "ガラス", "硝子")), ("革", ("leather", "革")), ("布", ("cloth", "布", "fabric")))
ROD = ("Shoulder", "UpperArm", "Forearm", "Hand", "UpperLeg", "LowerLeg", "Foot", "Toes")


def _find(what, value, unit, lo, hi, text, part="体", at=(), cause="", fix=()):
    return Find("構造", what, "立ち姿", 0, part, round(float(value), 2), unit, OK if value <= lo else WARN if value <= hi else BAD, text, at=[list(map(float, a)) for a in at], cause=cause, fix=list(fix))


def person(base, scale):
    from ..body import anatomy
    from ..move.body import Body
    r = base.rig; out = []; H = {n: np.asarray(r.H[r.i[n]], float) for n in r.names}; d = {n: np.linalg.norm(H[f"{n}.L"] - H[f"{n}.R"] * [1, -1, 1]) * 1000 for n in ROD if f"{n}.L" in H}
    k = max(d, key=d.get); out.append(_find("骨の左右差", d[k], "mm", 1., 5., f"左右の{k}の位置が {d[k]:.1f}mm 違う", at=[H[f"{k}.L"]], cause="片側だけ直した関節がある")); out.append(_find("骨の数", len(r.names), "本", 240, 256, f"骨は {len(r.names)}本（描画は256本まで）", cause="揺れの列が多い"))
    worst, who = 0., "体"
    for n, p in base.parts.items():
        if not p.W or not len(p.T): continue
        w = sum((np.asarray(x, float) for x in p.W.values()), np.zeros(len(p.V)))[np.unique(p.T)]; e = float(np.abs(w - 1).max()) if len(w) else 0.
        if e > worst: worst, who = e, n
    out.append(_find("重みの合計", worst, "", .01, .1, f"{who}の骨の重みの合計が、1 から {worst:.3f} ずれる", part=who, cause="重みを足す・外す手順のあとで、合計をそろえていない"))
    for q in anatomy.shoulders(base):
        lo, hi = q["目安"]; v = max(lo - q["今"], q["今"] - hi, 0) / max(hi - lo, 1e-6); out.append(_find(q["項目"], v, "範囲の外", .001, .5, q["言葉"] or f"{q['項目']} は目安の中（{q['今']}）", at=[H["UpperArm.L"]], cause=q["言葉"]))
    for q in anatomy.roundness(base):
        lo, hi = q.get("範囲", (0, 9)); v = max(lo - q["比"], q["比"] - hi, 0)
        if v > 0: out.append(_find("断面の平たさ", v, "", .02, .12, f"{q['骨']}の断面が平たい（比 {q['比']:.2f}、目安 {lo}〜{hi}）", at=[H[q["骨"]]] if q["骨"] in H else [], cause="正面と真横の絵へ別々に合わせた"))
    return bones(r) + out + loose(base)


FINGERS = ("Thumb", "Index", "Middle", "Ring", "Little")
AIDS = (("ForearmTwist", "Forearm", "Hand", "axis", "手首をひねると、手首の手前の肌が絞れて細くなる"), ("UpperArmTwist", "Shoulder", "UpperArm", "axis", "腕をひねると、肩の下の肌が絞れて細くなる"), ("UpperLegTwist", "Pelvis", "UpperLeg", "axis", "脚をひねると、ももの付け根の肌が絞れて細くなる"),
        ("ElbowBend", "UpperArm", "Forearm", "bend", "ひじを深く曲げると、関節がつぶれる"), ("KneeBend", "UpperLeg", "LowerLeg", "bend", "ひざを深く曲げると、関節がつぶれる"))      # (追加の骨, 親の側, 動く側, 動かし方, 無いと起きること)


def bones(r):
    """骨の決まり。体の22本は必須（名前と親子を固定。動きの受け渡しと、ほかの形式への対応の土台）。指の30本は標準で、省いてよい。ほかは追加の骨で、52本の動きから計算するか、揺れとして解く"""
    from ..move.humanoid import PARENT, ROLES, inspect
    q = inspect(r); lost = [p["role"] for p in q["problems"] if p["reason"] == "候補なし"]; bad = [f"{p['role']}（{p['reason']}）" for p in q["problems"] if p["reason"] != "候補なし"]; other = [f"{k}は「{v}」" for k, v in q["mapping"].items() if k != v]; n = len(lost) + len(bad) + len(other)
    out = [_find("必須の骨", n, "件", 0, 0, f"体の必須の骨22本に、足りない・合わない物が {n}件ある：" + "、".join([f"{x}が無い" for x in lost] + bad + other) if n else "体の必須の骨22本は、名前も親子もそろっている", cause="動きのデータと、ほかの形式への書き出しは、この22本の名前と親子を使う")]
    have = {f"{f}{k}.{s}" for f in FINGERS for k in (1, 2, 3) for s in "LR"} & set(r.names); half = [f"{f}.{s}" for f in FINGERS for s in "LR" if 0 < sum(f"{f}{k}.{s}" in have for k in (1, 2, 3)) < 3]; up = [m for m in have if r.names[r.p[r.i[m]]] != (f"Hand.{m[-1]}" if m[-3] == "1" else f"{m[:-3]}{int(m[-3]) - 1}.{m[-1]}")]
    out.append(_find("指の骨", len(half) + len(up), "件", 0, 0, f"指の骨のつながりがおかしい：{'・'.join(half + sorted(up))}" if half or up else "指の骨30本がそろっている" if len(have) == 30 else f"指の骨は {len(have)}本（省いてよい）", cause="1本の指は、付け根から先まで3本を順につなぐ"))
    core = set(ROLES) | have | {"Root"}; stray = []
    for m in set(r.names) - core:
        k = r.p[r.i[m]]
        while k >= 0 and r.names[k] not in core: k = r.p[k]
        if k < 0 or r.names[k] == "Root": stray.append(m)
    out.append(_find("追加の骨の親", len(stray), "本", 0, 0, f"追加の骨 {len(stray)}本が、必須の骨につながっていない：{'・'.join(sorted(stray)[:4])}" if stray else f"追加の骨 {len(r.names) - len(core & set(r.names))}本は、全部が必須の骨か指の骨につながっている", cause="必須の骨の子にすると、動きに付いて来る"))
    for name, a, b, how, harm in AIDS:      # 52本だけを動かして、追加の骨が付いて来るかを見る
        P = [f"{name}{k}.L" for k in ("1", "2", "") if f"{name}{k}.L" in r.i]; A, B = (x if x in ("Pelvis",) else f"{x}.L" for x in (a, b))
        if not P: out.append(_find("ねじれと曲げの骨", 1, "", 0, 1, f"{name}の骨が無い。{harm}", at=[r.H[r.i[B]]] if B in r.i else [], cause="追加の骨（人物ごとに足してよい）")); continue
        if B not in r.i: continue
        x = r.T[r.i[A if name == "ForearmTwist" else B]] - r.H[r.i[A if name == "ForearmTwist" else B]]; x = x / np.linalg.norm(x); x = x if how == "axis" else np.cross(x, [0, 0, 1.] if abs(x[2]) < .9 else [1., 0, 0]); x /= np.linalg.norm(x); K = np.array([[0, -x[2], x[1]], [x[2], 0, -x[0]], [-x[1], x[0], 0]]); w = np.radians(60); R = np.eye(3) + np.sin(w) * K + (1 - np.cos(w)) * K @ K
        D, _ = r.fk({B: R[None]}, np.zeros((1, 3))); go = [np.degrees(np.arccos(np.clip((np.trace(D[r.i[p], 0].T @ D[r.i[A], 0]) - 1) / 2, -1, 1))) for p in P]; v = max(0., 10 - min(max(go), 60 - min(go) + 0.)); out.append(_find("ねじれと曲げの骨", v, "°", .5, 5, f"{name}が、60°の動きに付いて来ない（{'・'.join(f'{g:.0f}' for g in go)}°）。{harm}" if v > .5 else f"{name}は、60°の動きを {'・'.join(f'{g:.0f}' for g in go)}° に分けて受けている", at=[r.H[r.i[B]]], cause="追加の骨は、52本の動きから計算する"))
    return out


def loose(base, far=.004):
    """体につながっていない塊。飾りの石や縁が、休止の形で宙に浮いている物。石と台座のように、いくつかの塊が一緒に浮いた物は1つにまとめる"""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    from scipy.spatial import cKDTree
    from .probes import FACE
    from ..core.geom import Tree
    off = set(getattr(base, "helpers", ()) or ()); P = [p for n, p in base.parts.items() if n not in off and len(p.T) and p.W and any(getattr(m, "visible", True) for m in p.mats)]; I = [(p, L) for p in P for L in _islands(p)]; rng = np.random.default_rng(3); cloud, own, few = [], [], []
    for k, (p, L) in enumerate(I):
        V = np.asarray(p.V, float); m = np.zeros(len(V), bool); m[L] = True; X = np.concatenate([V[L], V[p.T[m[p.T[:, 0]]]].mean(1)]); cloud.append(X); own.append(np.full(len(X), k)); few.append(X if len(X) <= 160 else X[rng.choice(len(X), 160, replace=False)])
    own = np.concatenate(own); tree = cKDTree(np.concatenate(cloud)); who = np.repeat(np.arange(len(I)), [len(x) for x in few]); d, j = tree.query(np.concatenate(few), k=24, distance_upper_bound=far, workers=4); ok = np.isfinite(d); a, b = np.repeat(who, 24)[ok.ravel()], own[j[ok]]; lab = connected_components(coo_matrix((np.ones(len(a)), (a, b)), (len(I),) * 2), False)[1]
    size = [len(L) if p is base.face else 0 for p, L in I]; main = lab[int(np.argmax(size))]; G = [np.flatnonzero(lab == g) for g in np.unique(lab) if g != main]; out = []; rest = None
    for g in G:
        n = [I[k][0].name for k in g]
        if all(FACE.match(x) or x.startswith(("Halo_Hair", "Hair", "Body_Nail")) for x in n): continue
        X = np.concatenate([few[k] for k in g])      # 点どうしは離れていても、大きな面の上に載っていることがある。面までの距離で確かめる
        if rest is None: rest = [(p, Tree(np.asarray(p.V, float), np.asarray(p.T)), p.V.min(0) - .06, p.V.max(0) + .06) for p in P]
        inside = {p.name for p in P} & set(n); D = [np.linalg.norm(t.near(X)[0] - X, axis=1).min() for p, t, lo, hi in rest if p.name not in inside and ((X >= lo) & (X <= hi)).all(1).any()]; m = float(min(D, default=.06)) * 1000
        if m > far * 1000: c = X.mean(0); w = "・".join(dict.fromkeys(n)); out.append(_find("浮いた部品", min(m, 60), "mm", far * 1000, 10., f"{w}の塊が、どこからも {min(m, 60):.0f}mm 離れて浮いている", part=n[0], at=[c], cause="付ける相手の形が後から変わった"))
    return sorted(out, key=lambda q: -q.value)[:8]


def _islands(p):
    """面でつながった点の組"""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    V = np.asarray(p.V, float); g = np.unique(np.round(V, 5), axis=0, return_inverse=True)[1].ravel(); n = g.max() + 1; e = np.concatenate([p.T[:, :2], p.T[:, 1:]]); a, b = g[e[:, 0]], g[e[:, 1]]; c = connected_components(coo_matrix((np.ones(len(a)), (a, b)), (n, n)), False)[1][g]; u = np.unique(p.T); o = np.argsort(c[u], kind="stable"); return np.split(u[o], np.flatnonzero(np.diff(c[u][o])) + 1)


# ── 物 ────────────────────────────────────────────────

def stuff(p, given=None, usual="木"):
    """部品の材質 → (名前, 確かか)。名前の言葉で決め、無ければ、面積のいちばん広い材質が金属なら鉄、違えば usual（物の名前から読んだ材質）"""
    if given: return given, True
    n = next((k for m in p.mats for k, W in WORDS if any(w in str(getattr(m, "name", "")).lower() or w in p.name.lower() for w in W)), None)
    if n: return n, True
    V, T = np.asarray(p.V, float), np.asarray(p.T); a = np.bincount(np.asarray(p.mat, int), np.linalg.norm(np.cross(V[T[:, 1]] - V[T[:, 0]], V[T[:, 2]] - V[T[:, 0]]), axis=1), len(p.mats)); m = p.mats[int(a.argmax())]
    return ("鉄" if m.role == "metal" or float(getattr(m, "metal", 0) or 0) > .5 else usual), False


def solid(V, T):
    """閉じた形の 体積 m³・重心。閉じていない形は、向きをそろえずに求めた値なので当てにならない（呼ぶ側が辺で確かめる）"""
    a, b, c = (V[T[:, k]] for k in range(3)); v = np.einsum("ij,ij->i", a, np.cross(b, c)) / 6; s = v.sum(); return abs(float(s)), (v[:, None] * (a + b + c) / 4).sum(0) / s if abs(s) > 1e-12 else V.mean(0)


def closed(V, T):
    g = np.unique(np.round(V, 6), axis=0, return_inverse=True)[1].ravel()[T]; e = np.sort(np.concatenate([g[:, :2], g[:, 1:], g[:, [2, 0]]]), 1); c = np.unique(e, axis=0, return_counts=True)[1]; return bool((c % 2 == 0).all())


def section(V, T, z, d=None):
    """高さ z の切り口：面積 m²・図心・いちばん弱い向きの断面二次モーメントと端までの距離"""
    s = V[:, 2][T] - z; k = (s.min(1) < 0) & (s.max(1) > 0); P = []
    for t, q in zip(T[k], s[k]):
        x = [V[t[i]] + (V[t[j]] - V[t[i]]) * (q[i] / (q[i] - q[j])) for i, j in ((0, 1), (1, 2), (2, 0)) if (q[i] < 0) != (q[j] < 0)]; n = np.cross(V[t[1]] - V[t[0]], V[t[2]] - V[t[0]])
        if len(x) == 2: a, b = x[0][:2], x[1][:2]; P.append((a, b) if (b - a) @ np.array([-n[1], n[0]]) > 0 else (b, a))
    if not P: return None
    A, B = np.array([p[0] for p in P]), np.array([p[1] for p in P]); w = A[:, 0] * B[:, 1] - A[:, 1] * B[:, 0]; S = w.sum() / 2
    if abs(S) < 1e-10: return None
    c = ((A + B) * w[:, None]).sum(0) / (6 * S); A, B = A - c, B - c; w = A[:, 0] * B[:, 1] - A[:, 1] * B[:, 0]; Ix = (w * (A[:, 1] ** 2 + A[:, 1] * B[:, 1] + B[:, 1] ** 2)).sum() / 12; Iy = (w * (A[:, 0] ** 2 + A[:, 0] * B[:, 0] + B[:, 0] ** 2)).sum() / 12; far = float(np.abs(np.concatenate([A, B])).max()); return abs(float(S)), c, float(min(abs(Ix), abs(Iy))), far


def touching(P):
    """部品どうしが触れているか・食い込んでいるか (部品, 部品) と、面までのいちばん近い距離 mm"""
    from ..core.geom import Tree
    n = len(P); V = [np.asarray(p.V, float) for p in P]; T = [np.asarray(p.T) for p in P]; tree = [Tree(v, t) for v, t in zip(V, T)]; box = [(v.min(0) - .002, v.max(0) + .002) for v in V]; near = np.full((n, n), np.inf); rng = np.random.default_rng(1); few = lambda a, k: a if len(a) <= k else a[rng.choice(len(a), k, replace=False)]
    X = [few(np.concatenate([v, v[t].mean(1)]), 6000) for v, t in zip(V, T)]; E = [few(np.concatenate([t[:, :2], t[:, 1:]]), 12000) for t in T]
    for i in range(n):
        for j in range(n):
            if i == j: near[i, j] = 0; continue
            near[i, j] = np.linalg.norm(tree[j].near(X[i])[0] - X[i], axis=1).min() * 1000
            if near[i, j] > 1. and (box[i][0] <= box[j][1]).all() and (box[j][0] <= box[i][1]).all():      # 大きな面どうしが、点の間で食い込んでいる物
                a, b = V[i][E[i][:, 0]], V[i][E[i][:, 1]]; d = b - a; L = np.linalg.norm(d, axis=1); k = L > 1e-6; t, f = tree[j].ray(a[k], d[k] / L[k][:, None] + 0., float(L.max()))
                if ((f >= 0) & (t < L[k])).any(): near[i, j] = 0
    return np.minimum(near, near.T)


def prop(path, kinds=None, push=30.):
    """物の設計（halo model の JSON）→ (Find の列, 数の表)。push は、上の端を横から押す力 N（人が寄り掛かる・ぶつかる目安）。軽い物は、その前に倒れるので、倒れる力までにする"""
    from .. import poly
    from scipy.sparse.csgraph import connected_components
    from scipy.spatial import ConvexHull
    kinds = kinds or {}; usual = next((k for k, W in WORDS if any(w in Path(path).stem.lower() for w in W)), "木"); P = [p for p in poly.build(path) if len(p.T)]; out = []; rows = []; M, C, S = 0., np.zeros(3), []
    for p in P:
        V, T = np.asarray(p.V, float), np.asarray(p.T); n, sure = stuff(p, kinds.get(p.name), usual); vol, c = solid(V, T); ok = closed(V, T)
        if not ok: vol, c = float(np.linalg.norm(np.cross(V[T[:, 1]] - V[T[:, 0]], V[T[:, 2]] - V[T[:, 0]]), axis=1).sum() / 2 * .003), V[T].mean(1).mean(0)      # 閉じていない板は、厚み3mmとみなす
        m = vol * STUFF[n][0]; M += m; C += m * c; rows.append(dict(部品=p.name, 材質=n + ("" if sure else "（名前から分からないので仮）"), 重さkg=round(m, 3), 閉じた形=ok)); S.append(dict(name=p.name, V=V, T=T, m=m, ok=ok, most=STUFF[n][1], lo=V[:, 2].min(), hi=V[:, 2].max()))
    C /= max(M, 1e-9); X = np.concatenate([q["V"] for q in S]); z0, z1 = X[:, 2].min(), X[:, 2].max(); feet = X[X[:, 2] < z0 + .004][:, :2]; h = max(C[2] - z0, 1e-4); d = -1.
    if len(feet) >= 3 and np.ptp(feet, 0).min() > 1e-4: H = ConvexHull(feet).equations; d = float(-(H[:, :2] @ C[:2] + H[:, 2]).max())
    a = float(np.degrees(np.arctan2(d, h))); stand = a > 3
    out.append(_find("倒れやすさ", -a, "度", -12., -3., f"{a:.0f}度傾けると倒れる（重心の高さ {h * 100:.0f}cm）" if stand else "そのまま置くと倒れる。手に持つ・身に付ける物なら、このままでよい", part=P[0].name, at=[C], cause="足もとが狭いか、上が重い"))
    if not stand: out[-1].state = WARN
    if 1 < len(P) <= 60:
        near = touching(P); lab = connected_components((near < 2.).astype(int), False)[1]; main = lab[int(np.argmin([q["lo"] for q in S]))]
        for k in sorted(set(lab.tolist()) - {main}):
            i = np.flatnonzero(lab == k); g = float(near[np.ix_(i, np.flatnonzero(lab == main))].min()); n = "・".join(P[a].name for a in i[:4]); out.append(_find("浮いた部品", g, "mm", 2., 4., f"{n}が、床に立つ部品のどれとも {g:.0f}mm 離れている", part=P[i[0]].name, at=[P[i[0]].V.mean(0)], cause="支える部品が無いか、位置がずれている"))
    if stand:
        force = min(push, M * 9.81 * max(d, 0) / max(z1 - z0, 1e-3)); weak = strength(S, force, z0, z1)
        if weak: s, z, n = weak; out.append(_find("いちばん弱い断面", s, "目安の倍", .5, 1., f"高さ {z * 100:.0f}cm の{n}に、上の端を横から {force:.0f}N で押したとき、耐える目安の {s:.0%} の力が掛かる", part=n, at=[[C[0], C[1], z + z0]], cause="細いか、上が重い"))
    return out, dict(重さkg=round(M, 2), 重心m=[round(float(v), 3) for v in C], 置いて立つ=bool(stand), 部品=rows)


def strength(S, force, lo, hi):
    """高さごとに切り、上に乗る重さと、上の端を横に押す力で、断面に掛かる力を材料の目安と比べる → (割合, 高さ m, 部品)。まっすぐ立つ物の見積もり。表面の彫り（全体の重さの2%未満）は、支えに数えない"""
    total = sum(q["m"] for q in S); L = [q for q in S if q["ok"] and q["m"] > .02 * total]; best = None
    for z in np.linspace(lo + (hi - lo) * .03, hi - (hi - lo) * .1, 20):
        Q = [(q, k) for q in L if q["lo"] + .06 * (q["hi"] - q["lo"]) < z < q["hi"] - .06 * (q["hi"] - q["lo"]) and (k := section(q["V"], q["T"], z))]; up = sum(q["m"] * np.clip((q["hi"] - z) / max(q["hi"] - q["lo"], 1e-6), 0, 1) for q in S) * 9.81
        if not Q: continue
        I, A = sum(k[2] for _, k in Q), sum(k[0] for _, k in Q)
        for q, k in Q:
            s = (up / A + force * (hi - z) * k[3] / max(I, 1e-15)) / 1e6 / q["most"]
            if best is None or s > best[0]: best = (float(s), float(z - lo), q["name"])
    return best
