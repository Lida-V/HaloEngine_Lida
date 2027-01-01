# Copyright (c) 2026 Lida
"""直す案を作り、試して、良くなって、ほかを悪くしない案だけを残す。

    r = repair(base)      # r["ops"] を bends.json へ書けば、次の組み立てから直った形になる
1) 全部の姿勢を調べ、部品の組ごとに原因を出す  2) 原因に合う案を数個ずつ作る  3) 崩れる姿勢だけで試し、上位を全部の姿勢で試す
4) 目当ての崩れが QUARTER 以上減り、ほかの崩れを増やさない案を採る  5) 直った人物で、次の組へ進む。最後に全部の姿勢をもう一度調べる"""
import time
from collections import defaultdict

import numpy as np

from . import cause, joint, mend
from .find import Look, Pool, gather
from ..quality.pose import Pose
from ..core.told import limit

QUARTER = .25                                                  # 採る下限：目当ての崩れが減る割合【仮】
WEIGHT = {"食い込み": 1., "伸び": .5, "裏返り": 8., "痩せ": 3., "ずれ": 0., "動き": 0.}            # 種類どうしを比べるときの重み（mm・mm・面）【仮】
MOVE, FOLD, PER = 2., 4., 10.                                  # 部品が動いてよい量 mm：MOVE ＋ 崩れのもとになったずれの3倍（折れ目は MOVE ＋ FOLD）か、崩れの合計の PER 分の1の、大きい方。小さい崩れのために大きく動かさない【仮】
SHIFT = 3.                                                     # 体の輪郭が、直す前からこれを超えて動く案は採らない mm【仮】
PLUMP = 25.                                                    # 痩せた関節を直すときに、部品が動いてよい量 mm。太さを戻すのが目的なので、輪郭のずれは見ない【仮】
PEAK = 1.1                                                     # いちばんひどい所が、この倍率を超えてひどくなる案は採らない
LEAST = {"食い込み": 1.5, "伸び": 3., "裏返り": .5, "痩せ": .5, "ずれ": 9e9, "動き": 9e9}            # ほかの崩れが増えても、見逃す幅
CLOSE, WIDE, BROAD, WHOLE = (.012, .030), (.030, .060), (.090, .120), (9., 0.)      # 直す範囲：全部効く距離と、そこから消えるまで m


def table(found):
    """姿勢ごとの結果 → {(種類, 部品, 相手, 場所): {姿勢: [合計, いちばんひどい所]}}。ひどい所は、食い込みの深さ mm・伸びた長さ mm"""
    out = defaultdict(dict)
    for i, L in found.items():
        for q in L:
            v = out[q["kind"], q["part"], q["other"], q["place"]].setdefault(i, [0., 0.]); v[0] += float(q["size"].sum()); v[1] = max(v[1], float((q["size"] if q["kind"] == "伸び" else q["depth"]).max()))
    return out


def merge(old, new):
    """直す前の結果 old の、変わった所だけを new に入れ替える。new = (変わった所, そこが関わる崩れ)"""
    only, r = new; out = []
    for q in old:
        m = np.zeros(len(q["i"]), bool)
        if q["part"] in only: m |= only[q["part"]][q["kind"] == "伸び"][q["i"]]
        if q["kind"] == "痩せ": m |= q["part"] in only      # 輪の太さは、部品のどこかが変われば測り直してある
        if q["j"] is not None and q["other"] in only: m |= only[q["other"]][0][q["j"]]
        if not m.any(): out.append(q)
        elif not m.all(): out.append({k: v[~m] if isinstance(v, np.ndarray) else v for k, v in q.items()})
    return out + r


def judge(target, before, after, poses, allow=9e9):
    """前後の表を比べる。allow 部品が動いてよい量 mm → (減った割合, 全体で減った量, 悪くなった物 [(種類, 部品, 相手, 場所, 前, 後)])"""
    s = lambda t, k: sum(t[k][i][0] for i in poses if i in t[k]) if k in t else 0.; m = lambda t, k: max((t[k][i][1] for i in poses if i in t[k]), default=0.) if k in t else 0.; a, b = s(before, target), s(after, target); worse, total = [], 0.
    for k in {*before, *after}:
        x, y, u, v = s(before, k), s(after, k), m(before, k), m(after, k); total += WEIGHT[k[0]] * (x - y)
        if k[0] == "ずれ":
            if v > SHIFT and target[0] != "痩せ": worse.append((*k, 0., round(v, 1)))
            continue
        if k[0] == "動き":
            if v > allow: worse.append((*k, round(allow, 1), round(v, 1)))
            continue
        if k != target and y - x > max(LEAST[k[0]], .05 * x): worse.append((*k, round(x, 1), round(y, 1)))
        elif x and v > u * PEAK + .3 and not (k[0] == "食い込み" and y < x / 2): worse.append((*k, round(u, 1), round(v, 1)))      # 合計が減っても、いちばんひどい所がひどくなるなら採らない（食い込みが半分より減るときは採る）
    return (a - b) / max(a, 1e-9), total, worse


def targets(look, events, found, groups=None):
    """直す相手の一覧（悪い順）。左右・動きの違いをまとめ、立ち姿での場所を付ける。groups: この動きの崩れだけを相手にする"""
    out = {}
    for e in events: out.setdefault((e["kind"], e["part"], e["other"], e["place"]), []).append(e)
    T = []
    for k, L in out.items():
        X, poses, depth = [], defaultdict(float), 0.; t = look.tp[k[1]]; o = look.tp.get(k[2])
        for i, F in enumerate(found):
            if groups and look.last[i].group not in groups: continue
            for q in F:
                if (q["kind"], q["part"], q["other"], q["place"]) != k: continue
                poses[i] += float(q["size"].sum()); depth = max(depth, float(np.quantile(q["depth"], .9))); v = np.unique(t.part.T[q["i"]]) if k[0] != "伸び" else np.flatnonzero(np.isin(t.g, t.E[q["i"]].ravel())); X.append(t.part.V[v])
                if o is not None and q["j"] is not None and k[2] != k[1]: X.append(o.part.V[np.unique(o.part.T[q["j"]])])
        if not X: continue
        c = defaultdict(float)
        for e in L: c[e["cause"]] += e["size"]
        need = max((max(e["why"].get("重みで") or 0., e["why"].get("補正で") or 0.) for e in L if e["cause"] != "折れ目"), default=FOLD / 3); T.append(dict(key=k, cause=max(c, key=c.get), allow=PLUMP if k[0] == "痩せ" else max(MOVE + 3 * need, WEIGHT[k[0]] * sum(poses.values()) / PER), at=mend.spots(np.concatenate(X)), poses=sorted(poses, key=lambda i: -poses[i]), size=sum(poses.values()), depth=depth, events=L))
    return sorted(T, key=lambda t: (t["key"][0] != "痩せ", -WEIGHT[t["key"][0]] * t["size"]))      # 太さを先に戻す。形が変わるので、ほかの崩れはその後で直す


def bends(look, t, only=.9):
    """崩れた姿勢のうち、1つの補正がほぼ全部効く物 → [(姿勢, 補正の名前, 直す場所)]。左右の補正は、その側の場所だけ"""
    best = {}
    for n, i in enumerate(t["poses"]):
        p = look.last[i]; W = [k for k, v in p.fix.items() if k.startswith(mend.HEAD) and v >= only]
        for k in W:
            if k not in best or (len(W), n) < best[k][0]: best[k] = ((len(W), n), p, k)
    out = []
    for n, p, k in sorted(best.values(), key=lambda x: (x[2].endswith(".LR"), x[0])):
        side = 1 if k.endswith(".L") else -1 if k.endswith(".R") else 0; at = [x for x in t["at"] if x[1] * side >= -.015 and _near(look, k, x)]
        if at: out.append((p, k, at))
    return out


def _near(look, k, x, far=.35):
    """場所 x が、補正 k の受け持つ関節の近くか（分からない名前は、どこでも近いとみなす）"""
    from ..body.fix import poses
    n, _, side = k[len(mend.HEAD):].partition("."); q = poses().get(n); J = [] if q is None else [look.rig.H[look.rig.i[f"{q['bone']}.{a}"]] for a in side if f"{q['bone']}.{a}" in look.rig.i]; return not J or min(np.linalg.norm(np.asarray(x) - j) for j in J) < far


def ideas(look, t, near={}):
    """1つの相手に試す案 [(名前, 操作の列)]。near: 部品ごとの、崩れた場所の全部"""
    if t["key"][0] == "痩せ": return joint.ideas(look, t)
    kind, a, b, _ = t["key"]; face, at, out = look.face, t["at"], []
    def op(name, part, size=CLOSE, **k): return dict(op=name, part=part, at=at, r=size[0], soft=size[1], **k)
    small = lambda n: (lambda c, big: float((big[c] < cause.SOLID).mean()) > .3)(*cause.pieces(look.tp[n]))
    if kind == "食い込み" and b and a != b:
        if t["cause"] == "当たり": return []
        cloth = [x for x in (a, b) if x != face]; mate = {a: b, b: a}
        for x in cloth:
            out += [(f"{x} を {mate[x]} に合わせる", [op("match", x, to=mate[x])]), (f"{x} を {mate[x]} に広く合わせる", [op("match", x, WIDE, to=mate[x])]), (f"{x} の縁を1本の骨に付ける", [op("grip", x)])]
            if small(x): out.append((f"{x} を塊ごとに固くする", [op("solid", x)]))
            if t["depth"] < 4: mm = round(min(t["depth"] + .3, 2.5), 2); out.append((f"{x} を {mate[x]} に合わせて {mm} mm 離す", [op("match", x, to=mate[x]), op("lift", x, **{"from": mate[x], "mm": mm})]))
        for x in cloth:      # 1枚の布が何枚もとぶつかるなら、その布の側に原因がある。崩れた所の全部・布の全体を、1度に合わせる案も試す
            if len(both := near.get(x, ())) > len(at): out.append((f"{x} の崩れた所を全部 {mate[x]} に合わせる", [op("match", x, WIDE, to=mate[x]) | dict(at=both)]))
            out.append((f"{x} の全体を {mate[x]} に合わせる", [op("match", x, WHOLE, to=mate[x]) | dict(at=[mend.middle(look.tp[x].part)])]))
        if len(cloth) == 2 and face in look.tp: out.append((f"{a} と {b} を肌に合わせる", [op("match", x, WIDE, to=face) for x in cloth]))
        return out
    from . import skin
    keyed = bends(look, t); carry = dict(carry=True) if a == face else {}
    def posed(name, size, **k): return [dict(op=name, part=a, turn=skin.turns(p), key=key, at=spot, r=size[0], soft=size[1], **k) for p, key, spot in keyed]
    if keyed and kind != "食い込み": out += [(f"{a} を曲げた面の上で滑らせる（{w}）", posed("slide", z, times=n, **m)) for w, z, n, m in (("狭く", CLOSE, 12, {}), ("狭く・強め", CLOSE, 12, dict(most=1.7)), ("広く", WIDE, 12, {}), ("もっと広く", WIDE, 40, {}), ("いちばん広く", BROAD, 40, {}))]
    if keyed and kind != "伸び": out += [(f"{a} の折れを曲げた形でならす（{n}回・{z[0] * 1000:.0f}mm）", posed("relax", z, times=n, **carry)) for z, n in (((.006, .012), 2), ((.006, .012), 4), (CLOSE, 6), (CLOSE, 20))]
    if small(a) and a != face: out.append((f"{a} を塊ごとに固くする", [op("solid", a)]))
    out += [(f"{a} をならす（{n}回）", [op("even", a, z, times=n, **(dict(what="weights") if a == face else {}), **carry)]) for z, n in ((CLOSE, 20), (WIDE, 60), (WIDE, 240), (BROAD, 600))]
    if a != face: out += [(f"{a} の縁を1本の骨に付ける", [op("grip", a, WIDE)])] + ([(f"{a} を肌に合わせる", [op("match", a, WIDE, to=face)])] if face in look.tp else [])
    return out


def repair(b, groups=None, workers=10, minutes=None, skin=True, only=None, say=lambda *x: None):
    """直す案を探す。groups この動きの崩れだけ、only この部品が関わる崩れだけを相手にする（ほかを悪くしないかは、いつも全部の姿勢で見る）。skin 体の肌の補正も直すか。b は変えない
    → {ops: 採った操作, taken: 採った案, left: 直せなかった物, rest: 時間で止めて試していない物, before / after: 崩れの一覧, seconds}
    minutes を省くと、相手が無くなるまで試す（結果はPCの速さで変わらない）"""
    t0 = time.time(); until, rest = limit(minutes), []; look = Look(b); P = look.last = look.poses(also=groups); taken, tried, ops = [], [], []
    with Pool(look, [*P, Pose("立ち姿", 0, {})], workers) as pool:      # 最後の1つは、立ち姿に新しい交差が出ないかを見るため
        found = look.found = pool.all(range(len(P))); first = [cause.why(look, e) for e in gather(P, found)]; now = {i: L for i, L in enumerate([*found, []])}; events, done, new = first, set(), {}; say(f"調べた：{len(P)}姿勢・{len(first)}件（{time.time() - t0:.0f}秒）")
        while True:
            T = [t for t in targets(look, events, [now[i] for i in range(len(P))], groups) if t["key"] not in done and (only is None or {*t["key"][1:3]} & set(only))]
            if not T: break
            if time.time() >= until: rest = [t["key"] for t in T]; break
            t = T[0]; done.add(t["key"]); near = {x: mend.spots(np.concatenate([u["at"] for u in T if x in u["key"][1:3]])) for x in t["key"][1:3] if x}; look.found_now = now; A = [(n, o) for n, o in ideas(look, t, near) if skin or all(q["part"] != look.face for q in o)]; best = None
            if A:
                few = t["poses"][:4]; R = pool.ask([dict(poses=few, ops=o, name=n) for n, o in A]); score = []      # 案ごとに1つの計算役が受け持ち、直すのは1度で済ませる
                for a, (n, o) in enumerate(A):
                    g, total, worse = judge(t["key"], table({i: now[i] for i in few}), table({i: merge(now[i], r) for i, r in zip(few, R[a])}), few, t["allow"]); score.append((g, total, worse, n, o))
                good = sorted([x for x in score if x[0] >= QUARTER and x[1] > 0 and not x[2]], key=lambda x: -x[1])[:3]
                if good:
                    every = [*range(len(P) + 1)]; n = max(1, len(pool.P) // len(good)); R = pool.ask([dict(poses=every[k::n], ops=x[4], name=x[3]) for x in good for k in range(n)])
                    for a, x in enumerate(good):
                        r = [None] * len(every)
                        for k in range(n): r[k::n] = R[a * n + k]
                        r = [merge(now[i], x) for i, x in enumerate(r)]; g, total, worse = judge(t["key"], table(now), table(dict(enumerate(r))), every, t["allow"])
                        if g >= QUARTER and total > 0 and not worse and (best is None or total > best[1]): best = (g, total, x[3], x[4], r)
                closest = max(score, key=lambda x: x[0])
            if best:
                g, total, n, o, r = best; pool.keep(o); parts = mend.trial(_with(b, new), o); new |= parts; look = _again(look, parts)
                for i in range(len(P)): now[i] = [q for q in r[i] if q["kind"] not in ("ずれ", "動き")]
                ops += o; taken.append(dict(key=t["key"], cause=t["cause"], name=n, cut=round(g, 3), ops=o)); events = [cause.why(look, e) for e in gather(P, [now[i] for i in range(len(P))])]; say(f"直した：{' × '.join(x for x in t['key'][1:3] if x)}（{t['key'][3]}の{t['key'][0]}）{n} → {g:.0%}減")
            else: tried.append(dict(key=t["key"], cause=t["cause"], size=round(t["size"], 1), why="離れた所どうしなので、重みでは直らない" if t["cause"] == "当たり" else "ひねりを受ける骨も補正も無い" if t["cause"] == "ひねり" else "体の肌の崩れ（肌は直さない指定）" if not A else "どの案も効かない" if closest[0] < .05 else f"良くなる案が無い（{closest[3]}：{closest[0]:.0%}減" + ("、" + _harm(closest[2][0]) if closest[2] else "") + "）"))
        last = pool.all(range(len(P)))
    after = [cause.why(look, e) for e in gather(P, last)]; return dict(ops=ops, taken=taken, left=tried, rest=rest, before=first, after=after, sum_before=total_of(found), sum_after=total_of(last), change=change(found, last), poses=len(P), seconds=round(time.time() - t0, 1), parts=new)


def change(found, last):
    """部品の組ごとの前後 {(種類, 部品, 相手, 場所): [合計の前, 後, いちばんひどい所の前, 後]}"""
    A, B = (table(dict(enumerate(x))) for x in (found, last)); f = lambda t, k: (sum(v[0] for v in t[k].values()), max((v[1] for v in t[k].values()), default=0.)) if k in t else (0., 0.); return {k: [round(v, 2) for p in zip(f(A, k), f(B, k)) for v in p] for k in {**A, **B}}


def _harm(w):
    """採れなかった理由の1つ"""
    k, a, b, place, x, y = w; return f"体の輪郭が {y} mm 動く" if k == "ずれ" else f"{a} が {y} mm 動く（必要なのは {x} mm まで）" if k == "動き" else f"{'×'.join(dict.fromkeys(n for n in (a, b) if n))} の{place}の{k}が悪化"


def total_of(found):
    t = table(dict(enumerate(found))); return {k: round(sum(x[0] for q, v in t.items() if q[0] == k for x in v.values()), 1) for k in WEIGHT}


def _with(b, new):
    import copy
    c = copy.copy(b); c.parts = b.parts | new; return c


def _again(look, parts): o = look.with_parts(parts); o.last = look.last; return o
