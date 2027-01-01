# Copyright (c) 2026 Lida
"""今の表示と計算後を、同じ数え方で比べる：動かす布・動かない相手・体・載る飾りと、計算に入れていない隣の部品。がたつきも測る。

合否は「重なりが減ったか・ほかで増えていないか」だけを見る。形の良し悪しは分からない（腕を突き抜けた形でも、交線は短いことがある）。必ず図を見る"""
from concurrent.futures import ThreadPoolExecutor
import numpy as np
from ..core.geom import Tree
from ..quality.cross import crossing
from . import scene as _scene
from .sheet import Body
from .show import Bind, parts_of
from .spec import cloths, moved
KINDS = ("動かす布どうし", "動かす布と動かない布", "動かす布と体", "載る飾り", "隣の部品", "動かない布どうし")
SAME = 20.      # 増えたとみなす最小の差 mm/コマ
MORE = .05      # 増えたとみなす割合
DEEP = .04      # 体の中とみなす深さの上限 m
INTO = .5, 3.    # 体の中の点が、これ（%）より増えたら 注意・不合格
SHAKE = 1.25    # がたつき（99%）が今のこの倍を超えたら注意


def length(q): return float(q["length"].sum() * 1000), float(q["depth"].max(initial=0) * 1000)


def reach(X, lo, hi): return bool((X.min(0) <= hi).all() and (X.max(0) >= lo).all())


def frame(g, bind, Y, others, skin):
    """1コマの重なり → {種類: {組: (mm, 深さ mm)}}。Y 表示の点、others {隣の部品: (点, 面)}、skin (点, 面)"""
    o = {k: {} for k in KINDS}; N = bind.names; still = g["still"]; free = [n for n in N if n not in still]

    def add(k, a, c, q):
        if len(q["i"]): o[k][f"{a}×{c}"] = length(q)
    for i, a in enumerate(N):
        for c in N[i:]: add(KINDS[0] if a in free and c in free else KINDS[1] if a in free or c in free else KINDS[5], a, c, bind.hit(Y, a, c))
    for a in free:
        t = bind.m[a]["S"]; lo, hi = Y[a].min(0), Y[a].max(0); add(KINDS[2], a, "体", crossing(Y[a], t, *skin))
        for n, (V, T) in others.items():
            if reach(V, lo, hi): add(KINDS[3] if n in g["ride"] else KINDS[4], a, n, crossing(Y[a], t, V, T))
    return o


def inside(body, tree, X):
    """肌の内側へ入った点の割合 %。布が丸ごと体の中へ入ると、面が交わらず、交線では分からない"""
    return float(body.inside(tree, X, DEEP).mean() * 100)


def shake(X):
    """前後のコマの平均からのずれ mm（99%・最大）"""
    if len(X) < 3: return [0., 0.]
    d = np.linalg.norm(X[1:-1] - (X[:-2] + X[2:]) / 2, axis=2) * 1000; return [round(float(np.quantile(d, .99)), 2), round(float(d.max()), 2)]


def neighbours(base, g, skip=()):
    """計算に入れていない、見える部品"""
    own = set(cloths(g)) | set(g["skin_with"]) | {base.face.name} | set(skip); return [n for n, p in base.parts.items() if n not in own and len(p.T) and any(m.visible for m in p.mats)]


def totals(o): return {k: round(sum(v[0] for v in o[k].values()), 1) for k in KINDS}


def compare(base, g, S, now, after, Y, every=6, frames=None, other=None, say=lambda *_: None):
    """now・after: 元の動きと計算に使った動き（person.Motion）。Y: 計算後の表示の点。other: ほかの組の計算後 {部品: (点, 面)} → 報告"""
    fr = list(range(0, len(now), every)) if frames is None else list(frames); old = Bind(g, S, {n: base.parts[n] for n in cloths(g)}); wide = parts_of(base, g); new = Bind(g, S, wide); near = neighbours(base, g); other = other or {}; free = [n for n in cloths(g) if n not in g["still"]]
    sk = [(p, t) for p, t in _scene.skin(base, g, S)]; st = np.vstack([t + a for (_, t), a in zip(sk, np.cumsum([0] + [len(p.V) for p, _ in sk]))]); skin_ = Body(np.concatenate([p.V for p, _ in sk]), st)

    def stage(m, f, mine):
        """1コマ分の、隣の部品と体の位置"""
        o = {n: (m.at(base.parts[n], [f])[0], base.parts[n].T) for n in near}
        if mine: o.update({n: (np.asarray(X[f], "f8"), t) for n, (X, t) in other.items() if n in o}); o.update({n: (Y[n][f].astype("f8"), base.parts[n].T) for n in g["ride"]})
        return o, (np.concatenate([m.at(p, [f])[0] for p, _ in sk]), st)

    def one(f):
        o = []
        for bind, X, (near_, sk_) in ((old, {n: now.at(base.parts[n], [f])[0] for n in old.names}, stage(now, f, False)), (new, {n: Y[n][f].astype("f8") for n in new.names}, stage(after, f, True))): tr = Tree(*sk_); o.append((frame(g, bind, X, near_, sk_), {n: inside(skin_, tr, X[n]) for n in free}))
        say(f"検査 コマ {f}"); return [o[0][0], o[1][0], o[0][1], o[1][1]]
    with ThreadPoolExecutor(3) as e: L = list(e.map(one, fr))
    A, B = [[totals(x[i]) for x in L] for i in (0, 1)]; r = dict(コマ=fr, 重なりmm={k: dict(今=stat([a[k] for a in A]), 計算後=stat([b[k] for b in B])) for k in KINDS}); worst = {}
    for (a, b, _, _), f in zip(L, fr):
        for k in KINDS:
            for c, v in b[k].items():
                if v[0] > worst.get(c, (0,))[0]: w = a[k].get(c, (0., 0.)); worst[c] = v[0], dict(組=c, 種類=k, コマ=f, 今mm=round(w[0], 1), 計算後mm=round(v[0], 1), 深さmm=round(v[1], 2))
    r["多く残った組"] = [w[1] for w in sorted(worst.values(), key=lambda x: -x[0])[:8]]; grown = {}
    for c in {c for a, b, _, _ in L for x in (a, b) for k in KINDS for c in x[k]}:      # 組ごとに、全部のコマの平均で増えた物
        x, y = (float(np.mean([sum(q[i][k].get(c, (0.,))[0] for k in KINDS) for q in L])) for i in (0, 1))
        if y > x + SAME and y > x * (1 + MORE): grown[c] = [round(x, 1), round(y, 1)]
    r["増えた組"] = dict(sorted(grown.items(), key=lambda x: x[1][0] - x[1][1])); r["体の中の点%"] = {n: dict(zip(("今", "計算後"), (round(max(q[i][n] for q in L), 2) for i in (2, 3)))) for n in free}; r["がたつきmm"] = {n: dict(zip(("今", "計算後"), (shake(now.at(wide[n])), shake(Y[n])))) for n in moved(g)}
    r["密着"] = bool(g["cling"]); return judge(r)      # 肌に付いて動く服では、体との重なりも直したい物に数える


def stat(v): return dict(平均=round(float(np.mean(v)), 1), 最大=round(float(np.max(v)), 1))


def judge(r, solved=None):
    """合格・注意・不合格と、その理由"""
    bad, care = [], []; m = r["重なりmm"]; s = solved or r.get("計算") or {}; r["計算"] = s
    if s.get("有限") is False: bad.append("計算の結果に、数でない値がある")
    if s.get("あふれ"): bad.append(f"近い組の表があふれた（{s['近い組の最大']} > {s['表の大きさ']}）。solver の pairs を増やす")
    a, b = (sum(m[x][k]["平均"] for x in KINDS[:3 if r.get("密着") else 2]) for k in ("今", "計算後"))
    if b > 1 and b >= a * .95: bad.append(f"動かす布の重なりが減っていない（{a:.0f} → {b:.0f} mm/コマ）")
    for k in KINDS[2:]:
        x, y = m[k]["今"]["平均"], m[k]["計算後"]["平均"]
        if y > x + SAME and y > x * (1 + MORE): (care if k == KINDS[3] else bad).append(f"{k}との重なりが増えた（{x:.0f} → {y:.0f} mm/コマ）" + {KINDS[3]: "。埋めて付けた分と突き抜けた分を見分けられないので、図で見る", KINDS[4]: "。still に入れて、よける相手にする"}.get(k, ""))
    for low, high, to in ((INTO[1], np.inf, bad), (*INTO, care)):
        into = [f"{n} {v['今']} → {v['計算後']}%" for n, v in r.get("体の中の点%", {}).items() if low < v["計算後"] - v["今"] <= high]
        if into: to.append("布が体の中へ入った：" + "・".join(into))
    if r.get("増えた組"): care.append("増えた組がある：" + "・".join(f"{c} {x:.0f} → {y:.0f}" for c, (x, y) in list(r["増えた組"].items())[:4]))
    j = [n for n, v in r.get("がたつきmm", {}).items() if v["計算後"][0] > v["今"][0] * SHAKE + .3]
    if j: care.append("がたつきが増えた：" + "・".join(f"{n} {r['がたつきmm'][n]['今'][0]} → {r['がたつきmm'][n]['計算後'][0]} mm" for n in j))
    if s.get("仕切り") is False and not s.get("あふれ"): care.append("snap を使ったので、布が突き抜けたまま残ることがある")
    if b > 50: care.append(f"動かす布の重なりが {b:.0f} mm/コマ 残っている")
    r["判定"] = "不合格" if bad else "注意" if care else "合格"; r["理由"] = bad + care; r["見る物"] = "数だけでは形の崩れが分からない。--picture・--film の図で、布のちぎれ・腕や体の突き抜けを目で見る"; return r
