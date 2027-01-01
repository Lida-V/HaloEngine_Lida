# Copyright (c) 2026 Lida
"""直す案を作り、試して、良くなって、ほかを悪くしない案だけを残す。

    r = repair(base)      # r["ops"] を expressions.json へ書けば、次の組み立てから直った表情になる
1) 全部の表情を調べる  2) 眉・まつ毛・口の線など、面に載せた物を、問題の出る表情の全部でまとめて載せ直す（mend の settle。残った表情を足して解き直す）
3) 肌・目玉・口の中は、左右をまとめて、悪い所から順に、崩れの種類に合う案を数個ずつ作る。崩れる表情だけで試し、上位を全部の表情で試す
4) 目当ての崩れが QUARTER 以上減り、ほかの崩れを増やさず、見える形を動かしすぎない案を採る  5) 肌が変わったので、載せた物をもう一度合わせ、最後に全部の表情を調べ直す"""
import time
from collections import defaultdict

import numpy as np

from ..bends.mend import spots
from . import mend
from .find import RANK, SMALL, WHOLE, Look, Pool, gather
from ..core.told import limit

QUARTER = .25                   # 採る下限：目当ての崩れが減る割合【仮】
MORE = 3.                       # ほかの崩れ：どれか1つの表情で SMALL（一覧に載る量）より増えるか、全部の表情の合計で SMALL のこの倍を超えて増えたら、悪くなったとみなす【仮】
SKIN = .8                       # 肌と、唇・まぶたの縁の見える所が、直す前から動いてよい量 mm【仮】
BEND = 4.                       # 載せた線や眉の傾きが、案で変わってよい角度（正面から見た度）【仮】
GUARD = 2                       # カメラの向きの補正が掛かった表情で、増えてよい崩れ（一覧に載る量の何倍まで）【仮】
TURN = 1                        # 見えない所も入れて、裏返りが増えてよい面の数
MOVED = ("動き", "ゆがみ", "隠れた裏返り")      # 崩れではなく、案が形を変えすぎないかを見る物
SHARE = .2                      # 載せ直した物が、向きの補正が掛かった表情で悪くなってよい割合（正面でいちばん良くなった表情の改善に対して）【仮】
SIDE = .004                     # まん中からこれより離れた所は、左右の項目を分ける m
CARD = 1.5                      # 面に載せた物が動いてよい量 mm。沈み・浮きの深さが大きければ、その分を足す【仮】
LOW, HIGH = .3, .35          # 載せ直すとき：下の面からの高さの下限と、真顔の高さに足してよい量 mm【仮】
AT, TIGHT, LOOSE, WIDE = .004, (.003, .007), (.006, .014), (.010, .020)      # 直す場所の間隔と、範囲：全部効く距離と、そこから消えるまで m


def base(n): return n[:-2] if n and n.endswith((".L", ".R")) else n
def name(k): """左右をまとめた、件の名前"""; return k[0], base(k[1]), base(k[2]), k[3]


def table(found):
    """表情ごとの結果 → {(種類, 部品, 相手, 場所): {表情: [合計, いちばんひどい所]}}（左右はまとめる）"""
    out = defaultdict(dict)
    for i, L in found.items():
        for q in L: v = out[name((q["kind"], q["part"], q["other"], q["place"])) if q["kind"] not in MOVED else (q["kind"], q["part"], None, "")].setdefault(i, [0., 0.]); x = q["size"]; v[0] = max(v[0], float(x.max())) if q["kind"] in ("伸び", *MOVED) else v[0] + float(x.sum()); v[1] = max(v[1], float(q["depth"].max()))
    return out


def merge(old, new):
    """直す前の結果 old の、調べ直した部品が関わる分を new に入れ替える"""
    if new is None: return old
    redo, r = new; return [q for q in old if q["part"] not in redo and not (q["kind"] == "食い込み" and q["other"] in redo)] + r


def judge(mine, before, after, poses, allow, guard=()):
    """前後の表を比べる。mine(件の名前) 目当ての崩れか、allow(部品) 見える所が動いてよい量 mm、guard 直す相手ではない表情（Work.grown が見張る） → (減った割合, 全体で減った量, 悪くなった物 [(名前, 前, 後)])"""
    P, a, b, worse, total = set(poses), 0., 0., [], 0.
    for k in {*before, *after}:
        x, y = ({i: v[0] for i, v in t.get(k, {}).items() if i in P} for t in (before, after))
        if k[0] in MOVED:
            most = allow(k[1]) if k[0] == "動き" else BEND if k[0] == "ゆがみ" else TURN
            if y and max(y.values()) > most: worse.append((k, round(most, 2), round(max(y.values()), 2)))
            continue
        x, y = ({i: v for i, v in t.items() if i not in guard} for t in (x, y)); u, v = sum(x.values()), sum(y.values()); total += RANK[k[0]] * (u - v)
        # 口内で新たに見える短い交差や、長さが減っても深くなる交差も止める。
        if k[0] == "食い込み" and k[3] == "口":
            for i, size in y.items():
                if i not in x:
                    worse.append((k, 0., round(size, 3)))
                    break
                d, h = before[k][i][1], after[k][i][1]
                if h > d + 1e-6:
                    worse.append((("食い込みの深さ mm", *k[1:]), round(d, 3), round(h, 3)))
                    break
        if mine(k) and k[0] != "はみ出し": a, b = a + RANK[k[0]] * u, b + RANK[k[0]] * v; continue
        most = max((y[i] - x.get(i, 0.) for i in y), default=0.)
        if most > SMALL[k[0]] or v - u > MORE * SMALL[k[0]]: worse.append((k, round(u, 1), round(v, 1)))
    return (a - b) / max(a, 1e-9), total, sorted(worse, key=lambda w: w[1] - w[2])


def targets(look, found):
    """直す相手の一覧（悪い順）。parts に、左右それぞれの (部品, 相手, 真顔での場所, いちばん悪い表情, 深さ)"""
    out = {}
    for i, F in enumerate(found):
        for q in F:
            t = out.setdefault(name((q["kind"], q["part"], q["other"], q["place"])), dict(poses=defaultdict(float), parts={})); v = float(q["size"].max() if q["kind"] == "伸び" else q["size"].sum()); t["poses"][i] += v; e = t["parts"].setdefault((q["part"], q["other"]), dict(at=[], by=defaultdict(float), depth=0.)); e["by"][i] += v; e["depth"] = max(e["depth"], float(np.quantile(q["depth"], .9))); p = look.tp[q["part"]]
            e["at"].append(p.part.V[np.unique(p.part.T[q["i"]])] if q["kind"] != "伸び" else p.P[np.unique(p.E[q["i"]])])
            if q["other"] in look.tp and q["j"] is not None and q["other"] != q["part"]: o = look.tp[q["other"]].part; e.setdefault("there", []).append(o.V[np.unique(o.T[q["j"]])])
    T = []
    for k, t in out.items():
        if max(t["poses"].values()) < SMALL[k[0]]: continue
        for e in t["parts"].values(): e["at"] = spots(np.concatenate(e["at"]), AT); e["there"] = spots(np.concatenate(e["there"]), AT) if "there" in e else e["at"]; e["worst"] = max(e["by"], key=e["by"].get)
        T.append(dict(key=k, size=sum(t["poses"].values()), most=max(t["poses"].values()), poses=sorted(t["poses"], key=lambda i: -t["poses"][i]), parts=t["parts"], depth=max(e["depth"] for e in t["parts"].values())))
    return sorted(T, key=lambda t: -RANK[t["key"][0]] * t["size"])


def movers(look, pose, part, other, at, r=.006, q=.8):
    """表情 pose で、場所 at の部品を（相手に対して）いちばん動かしている項目 [(項目, 動く量 mm)]。大きい順"""
    from ..bends.cause import touch
    p = look.tp[part].part; i = np.flatnonzero(mend.field(dict(at=at, r=r, soft=0), p.V) > 0); out = []
    if not len(i): return out
    h = look.tp[other].part if other in look.tp and other != part else None
    if h is not None: v, m, _, _ = touch(h.V, h.T, p.V[i])
    for k, w in pose.keys.items():
        if k.startswith("AFXF_"): continue
        d = np.asarray(p.keys[k], float)[i] if k in p.keys else np.zeros((len(i), 3))
        if h is not None and k in h.keys: d = d - np.einsum("nkj,nk->nj", np.asarray(h.keys[k], float)[v], m)
        a = float(np.quantile(np.linalg.norm(d, axis=1), q)) * abs(w) * 1000
        if a > .02 and abs(w) > .05: out.append((k, a))
    return sorted(out, key=lambda x: -x[1])


def short(n): return (base(n) or "").split("| ")[-1]
def plain(k): return k.replace("Left", "").replace("Right", "")


def ideas(look, t):
    """1つの相手に試す案 [(名前, 操作の列)]。左右それぞれに同じ案を作り、まとめて1つにする"""
    kind, P = t["key"][0], look.last; plans = defaultdict(list)
    for (a, b), e in t["parts"].items():
        w = P[e["worst"]]; mix = {k: round(v, 4) for k, v in w.keys.items()}; mv = movers(look, w, a, b, e["at"]); top = [k for k, x in mv if x > .2 * mv[0][1]][:2]
        def op(o, key, size=TIGHT, at=e["at"], part=a, m=mix, **k):
            at = [x for x in at if not (key.endswith("Left") and x[1] < -SIDE or key.endswith("Right") and x[1] > SIDE)]; return dict(op=o, part=part, mix=m, key=key, at=at, r=size[0], soft=size[1], **k) if at else None      # 左目のそばは左の項目だけで直す。反対側へ書くと、片目を閉じたときに崩れる
        def add(text, *L): plans[text] += [x for x in L if x]
        if kind in WHOLE:
            light = "glint" in mend.roles(look.tp[a].part)
            for k in top:
                for gap in (.15, .4): add(f"{short(a)} を肌の奥へ入れる（{plain(k)}・{gap}mm）", op("behind", k, LOOSE, of=b or look.face, gap=gap, far=8, spread=0 if light else 12))
                if light: add(f"{short(a)} を丸ごと肌の奥へ入れる（{plain(k)}）", op("behind", k, LOOSE, of=b or look.face, gap=.2, far=8, rigid=True))
            for k in [k for k, _ in movers(look, w, look.face, a, e["there"])][:2] if b == look.face else []:
                for gap, n in ((.1, 12), (.25, 30)): add(f"まぶたを {short(a)} より手前へ出す（{plain(k)}・{gap}mm）", op("front", k, LOOSE, e["there"], look.face, of=a, gap=gap, spread=n, carry=True))
        elif kind == "食い込み" and b != a:
            if look.face not in (a, b):
                # 交差の検出順にかかわらず歯は固定し、歯の近くの舌だけを動かす。
                if not {a, b} <= look.mouth: continue
                ra, rb = (mend.roles(look.tp[n].part) for n in (a, b))
                if ra == {"tongue"} and rb == {"teeth"}:
                    tongue, teeth, at = a, b, e["at"]
                elif rb == {"tongue"} and ra == {"teeth"}:
                    tongue, teeth, at = b, a, e["there"]
                else:
                    continue
                for k, _ in movers(look, w, tongue, teeth, at)[:2]:
                    if k not in look.tp[tongue].part.keys: continue
                    for gap in (.2, .4, .65):
                        add(f"{short(tongue)} を {short(teeth)} から離す（{plain(k)}・{gap}mm）",
                            op("front", k, (.003, .006), at, tongue, of=teeth, gap=gap, far=1.4, spread=12))
                continue
            c, at, skin = (b, e["there"], e["at"]) if a == look.face else (a, e["at"], e["there"])
            if c in look.mouth:
                # あごと一緒に下がる舌を、真顔や舌出しの動きは変えずに持ち上げる。
                if mix.get("jawOpen", 0) > .05 and mend.roles(look.tp[c].part) == {"tongue"} and "jawOpen" in look.tp[c].part.keys:
                    for mm in (.55, 1.):
                        add(f"{short(c)} の下がり幅を減らす（開口時・{mm}mm）",
                            op("lift", "jawOpen", TIGHT, at, c, mm=mm * mix["jawOpen"]))
                for k in [k for k, _ in movers(look, w, c, look.face, at)][:2]:
                    for gap in (.1, .3): add(f"{short(c)} を口の壁から離す（{plain(k)}・{gap}mm）", op("front", k, LOOSE, at, c, of=look.face, gap=gap, inner=True, spread=12))
                    add(f"{short(c)} を丸ごと口の壁から離す（{plain(k)}）", op("front", k, LOOSE, at, c, of=look.face, gap=.1, inner=True, rigid=True)); add(f"{short(c)} を丸ごと唇の奥へ入れる（{plain(k)}）", op("behind", k, LOOSE, at, c, of=look.face, gap=.2, rigid=True))
            if c not in look.balls:
                for k in [k for k, _ in movers(look, w, look.face, c, skin)][:2]:
                    for gap in (.05, .2): add(f"肌を {short(c)} から離す（{plain(k)}・{gap}mm）", op("front", k, LOOSE, skin, look.face, of=c, gap=gap, spread=12, carry=True))
        else:
            ways = [("", dict(carry=True)), ("・まつ毛は動かさない", dict(carry="lines")), ("・載せた物は動かさない", {})] if a == look.face and e["at"] and t["key"][3] in ("目", "眉") else [("", dict(carry=True) if a == look.face else {})]; holds = (True, False) if a == look.face else (False,)
            for k in top:
                for more, on in ways:
                    for hold in holds:
                        note = ("・縁は留める" if hold else "") + more
                        for z, n in ((TIGHT, 6), (LOOSE, 30), (WIDE, 120)): add(f"{short(a)} の動く量をならす（{plain(k)}・{n}回{note}）", op("even", k, z, times=n, hold=hold, **on))
                        if kind != "伸び":
                            for z, n in ((TIGHT, 4), (TIGHT, 12), (LOOSE, 12)): add(f"{short(a)} の折れをならす（{plain(k)}・{n}回・{z[0] * 1000:.0f}mm{note}）", op("relax", k, z, times=n, hold=hold, **on))
                if kind == "伸び":
                    for z in (TIGHT, LOOSE): add(f"{short(a)} を面の上で滑らせる（{plain(k)}・{z[0] * 1000:.0f}mm）", op("slide", k, z, times=12, most=2., hold=False))
    return [(n, L) for n, L in plans.items() if L]


class Work:
    """直しの途中の状態：今の顔と、表情ごとの結果"""
    def __init__(s, b, workers, say):
        s.t0 = time.time(); s.look = Look(b); s.P = s.look.last = s.look.poses(angles=True); s.guard = {i for i, p in enumerate(s.P) if p.view is not None}; s.pool, s.say = Pool(s.look, s.P, workers), say; s.found = s.look.found = s.pool.all(range(len(s.P))); s.now = dict(enumerate(s.found)); s.taken, s.left, s.ops = [], [], []

    def mine(s, found): return [L for i, L in enumerate(found) if i not in s.guard]
    clock = property(lambda s: time.time() - s.t0)

    def few(s, A, poses): """案の列を、表情 poses だけで試す → 案ごとの {表情: 結果}"""; return [{i: merge(s.now[i], r) for i, r in zip(poses, R)} for R in s.pool.ask([dict(poses=poses, ops=o, name=n) for n, o in A])]

    def every(s, A):
        """案の列を、全部の表情で試す"""
        e = list(range(len(s.P))); n = max(1, 2 * len(s.pool.P) // len(A)); R = s.pool.ask([dict(poses=e[k::n], ops=o, name=name_) for name_, o in A for k in range(n)]); return [{i: merge(s.now[i], r) for k in range(n) for i, r in zip(e[k::n], R[a * n + k])} for a in range(len(A))]

    def views(s, found): return table({i: found[i] for i in s.guard})
    def grown(s, now, part=None, room=0.):
        """始めの顔より合計が増えた種類と、向きの補正が掛かった表情で増えた物。1つずつは小さい悪化でも、案を重ねて積もらせない。直している部品 part は、重みを掛けた合計で room まで許す"""
        x, y, z = s.views(s.found), s.views(s.now), s.views(now); at = lambda t, k, i: t.get(k, {}).get(i, (0.,))[0]; up, own = [], defaultdict(list)
        for k, t in z.items():
            if k[0] in MOVED: continue
            for i, (v, _) in t.items():
                if part in k[1:3] and k[0] not in WHOLE: own[i].append((RANK[k[0]] * (v - at(y, k, i)), k, i)); continue
                if v > at(y, k, i) + 1e-6 and v > min(at(x, k, i), at(y, k, i)) + GUARD * SMALL[k[0]]: up.append((k, round(at(x, k, i), 1), round(v, 1)))
        for L in own.values():
            if sum(q[0] for q in L) > max(room, GUARD * SMALL["沈み"] * RANK["沈み"]): _, k, i = max(L); up.append((k, round(at(y, k, i), 1), round(at(z, k, i), 1)))
        a, b, c = (total_of(s.mine(q)) for q in (s.found, [s.now[i] for i in range(len(s.P))], [now[i] for i in range(len(s.P))])); return up + [((k, "顔全体", None, "合計"), a[k], c[k]) for k in a if c[k] > b[k] + 1e-6 and c[k] > a[k] + MORE * SMALL[k]]

    def take(s, key, text, cut, ops, result):
        s.pool.keep(ops); o = s.look.with_parts(mend.trial(s.look.b, ops)); o.last = s.P; s.look = o; s.now = {i: [q for q in L if q["kind"] not in MOVED] for i, L in result.items()}; s.ops += ops; s.taken.append(dict(key=key, name=text, cut=round(cut, 3), ops=ops)); s.say(f"直した：{words(key)}　{text} → {cut:.0%}減（{s.clock:.0f}秒）")


def settle(w, c, wanted):
    """面に載せた物 c（左右とも）を、問題の出る表情の全部でまとめて載せ直す"""
    look = w.look; parts = [n for n in (*look.on, *look.layer) if base(n) == c]; mine = lambda k: c in k[1:3] and k[0] not in WHOLE; before = table(w.now); deep = CARD + 1.2 * max([max(v[1] for v in x.values()) for k, x in table({i: L for i, L in enumerate(w.found) if i not in w.guard}).items() if mine(k)], default=0.); allow = lambda n: deep
    def trouble(now, n):
        """部品 n の問題が大きい表情の順"""
        q = {i: sum(RANK[x["kind"]] * float(x["size"].sum()) for x in L if x["kind"] not in (*MOVED, *WHOLE) and n in (x["part"], x["other"]) and (n not in look.layer or x["kind"] == "食い込み")) for i, L in now.items() if wanted(i)}; return sorted((i for i in q if q[i] > 0), key=lambda i: -q[i])
    def worse_views(now, n):
        """向きの補正が掛かった表情のうち、始める前より悪くなった物"""
        size = lambda t, i: sum(RANK[x["kind"]] * float(x["size"].sum()) for x in t[i] if x["kind"] not in (*MOVED, *WHOLE) and n in (x["part"], x["other"])); up = {i: size(now, i) - size(w.now, i) for i in w.guard}; return sorted((i for i in up if up[i] > .3), key=lambda i: -up[i])
    use = {n: trouble(w.now, n)[:8] for n in parts}; use = {n: L for n, L in use.items() if L}; best = None
    if not use: return
    for step in range(4):
        ops = []
        for n, L in use.items():
            of = look.on[n][0] if n in look.on else [look.face]; mid = [np.round((look.tp[n].part.V.min(0) + look.tp[n].part.V.max(0)) / 2, 4).tolist()]; hurt = spots(np.concatenate([p.V[np.unique(p.T[x["i"] if x["part"] == n else x["j"]])] for i in L[:8] for x in w.now[i] if x["kind"] not in WHOLE and n in (x["part"], x["other"]) for p in [look.tp[n].part]] or [look.tp[n].part.V]), AT); keys = dict.fromkeys(k for i in L for k, _ in (*movers(look, w.P[i], n, of[0], mid, .3, .98), *movers(look, w.P[i], n, of[0], hurt, .002, .95))); ops += [dict(op="settle", part=n, of=of, mixes=[{k: round(v, 4) for k, v in w.P[i].keys.items() if k in keys or any(k in look.tp[o].part.keys for o in of)} for i in L], keys=list(keys), low=LOW, high=HIGH)] if keys else []
        if not ops: last = 0., []; break
        now = w.every([("載せ直し" + str(step), ops)])[0]; after = table(now); g, total, worse = judge(mine, before, after, range(len(w.P)), allow, w.guard); load = lambda t, i: sum(RANK[k[0]] * v[i][0] for k, v in t.items() if mine(k) and k[0] not in MOVED and i in v)
        worse += w.grown(now, c, SHARE * max(load(before, i) - load(after, i) for i in range(len(w.P)) if i not in w.guard))
        if g >= QUARTER and total > 0 and not worse and (best is None or total > best[1] * 1.02): best = (g, total, ops, now)
        more = {n: [i for i in trouble(now, n) if i not in L][:6] + [i for i in worse_views(now, n) if i not in L][:4] for n, L in use.items()}; last = g, worse
        if not any(more.values()): break
        use = {n: L + more[n] for n, L in use.items()}
    key = max((k for k in before if mine(k)), key=lambda k: RANK[k[0]] * sum(v[0] for i, v in before[k].items() if i not in w.guard))
    if best: w.take(key, f"{short(c)} を、{max(len(q['mixes']) for q in best[2])}個の表情でまとめて載せ直す", best[0], best[2], best[3])
    else: w.left.append(dict(key=key, size=0., most=0., pose="", why=f"載せ直しても良くならない（{last[0]:.0%}減" + (f"、{harm(last[1][0])}" if last[1] else "") + "）"))


def one(w, t, only_few=5):
    """肌・目玉・口の中の1つの相手を直す → 採れたか"""
    look, key = w.look, t["key"]; A = ideas(look, t); mine = lambda k: k == key; allow = lambda n: SKIN if n == look.face else CARD
    if not A: w.left.append(left(w, t, "直す案が無い組み合わせ")); return False
    few = list(dict.fromkeys([e["worst"] for e in t["parts"].values()] + t["poses"][:4]))[:only_few]; before = table(w.now); score = sorted([(*judge(mine, before, table(r), few, allow), n, o) for (n, o), r in zip(A, w.few(A, few))], key=lambda x: -x[1]); good = [x for x in score if x[0] >= QUARTER and x[1] > 0 and not x[2]][:3]; closest = max(score, key=lambda x: x[0]); best = None
    if good:
        for x, now in zip(good, w.every([(x[3], x[4]) for x in good])):
            g, total, worse = judge(mine, before, table(now), range(len(w.P)), allow, w.guard); worse += w.grown(now)
            if g >= QUARTER and total > 0 and not worse and (best is None or total > best[1]): best = (g, total, x[3], x[4], now)
            elif worse: closest = (g, total, worse, x[3], x[4])
    if best: w.take(key, best[2], best[0], best[3], best[4]); return True
    w.left.append(left(w, t, "どの案も効かない" if closest[0] < .05 else f"良くなる案が無い（{closest[3]}：{closest[0]:.0%}減" + (f"、{harm(closest[2][0])}" if closest[2] else "") + "）")); return False


def left(w, t, why): return dict(key=t["key"], size=round(t["size"], 1), most=round(t["most"], 1), pose=w.P[t["poses"][0]].name, why=why)


def repair(b, workers=10, minutes=None, only=None, groups=None, say=lambda *x: None):
    """直す案を探す。only この部品が関わる崩れだけ、groups この表情の崩れだけを相手にする（ほかを悪くしないかは、いつも全部の表情で見る）。b は変えない
    → {ops: 採った操作, taken: 採った案, left: 直せなかった物, rest: 時間で止めて試していない物, before / after: 崩れの一覧, sum_before / sum_after, seconds}
    minutes を省くと、相手が無くなるまで試す（結果はPCの速さで変わらない）"""
    until, rest = limit(minutes), {}
    w = Work(b, workers, say); P = w.P; keep = [i for i in range(len(P)) if i not in w.guard]; first = gather([P[i] for i in keep], w.mine(w.found)); say(f"調べた：{len(keep)}表情・{len(first)}件（{w.clock:.0f}秒）"); names = None if only is None else {base(x) for x in only}; wanted = lambda i: i not in w.guard and (groups is None or P[i].group in groups); done = defaultdict(int)
    def cards():
        order = defaultdict(float)
        for k, x in table({i: L for i, L in w.now.items() if wanted(i)}).items():
            for c in {base(n) for n in (*w.look.on, *w.look.layer)} & set(k[1:3]): order[c] += RANK[k[0]] * sum(v[0] for v in x.values())
        for c in sorted(order, key=lambda c: -order[c]):
            if names is not None and c not in names: continue
            if time.time() < until: settle(w, c, wanted)
            else: rest[f"{short(c)} の載せ直し"] = 1
    with w.pool as pool:
        cards(); every = {base(n) for n in (*w.look.on, *w.look.layer)}
        while True:
            T = [t for t in targets(w.look, [w.now[i] if wanted(i) else [] for i in range(len(P))]) if done[t["key"]] < 2 and not (every & set(t["key"][1:3]) and t["key"][0] != "突き抜け") and (names is None or names & set(t["key"][1:3]))]
            if not T: break
            if time.time() >= until: rest |= {words(t["key"]): 1 for t in T}; break
            done[T[0]["key"]] += 1 if one(w, T[0]) else 2
        w.left = [x for x in w.left if x["most"]]; cards(); last = pool.all(range(len(P)))
    w.look.found = last; return dict(ops=w.ops, taken=w.taken, left=w.left, rest=list(rest), before=first, after=gather([P[i] for i in keep], w.mine(last)), sum_before=total_of(w.mine(w.found)), sum_after=total_of(w.mine(last)), poses=len(keep), views=len(w.guard), seconds=round(w.clock, 1), look=w.look)


def words(k): return f"{(base(k[1]) or '').split('| ')[-1]}" + (f" × {(base(k[2]) or '').split('| ')[-1]}" if k[2] and k[2] != k[1] else "") + f"（{k[3]}の{k[0]}）"
def harm(w):
    k, x, y = w
    return f"{k[1]} が {y} mm 動く（{x} mm まで）" if k[0] == "動き" else f"{k[1]} の線の傾きが {y} 度変わる（{x} 度まで）" if k[0] == "ゆがみ" else f"{k[1]} の見えない所で {y} 面が裏返る" if k[0] == "隠れた裏返り" else f"{words(k)}が悪化 {x} → {y}"
def total_of(found): """種類ごとの合計"""; t = table(dict(enumerate(found))); return {k: round(sum(x[0] for q, v in t.items() if q[0] == k for x in v.values()), 1) for k in RANK}

