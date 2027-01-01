# Copyright (c) 2026 Lida
"""間合いを体格から決める。指示の「位置m」と「寄る」の「歩幅m」に "間合い" と書いた所を、数値へ置き換える。

値を細かく動かし、その値が効く攻めの踏み込み（前後の足の間 ÷ 脚の長さ）が、目安にいちばん近くそろう所を選ぶ。
体を解いてみて腕が届かなければ、足りない分だけ近づけて解き直す（nudge）。
背の高い人物・腕の長い人物に替えても、同じ指示がそのまま通る。数で書いた所は変えない。
"""
from copy import deepcopy

import numpy as np

from .plan import FAR, NEAR, arrange, level
from .score import AUTO, bad

WIDE = .72                          # 踏み込みの広さの目安。届く範囲（.34〜.94）の中ほどから、重心が前へ残る側【仮】
SHORT = .010                        # これより手前で止まる攻めは、届いていないとみなす m
SPARE = .025                        # 端から残しておく広さ。解いた体で測り直した分を、後で足せるように
NEARBY = np.arange(.50, 3.21, .02)  # 相手との距離 m
STRIDE = np.arange(-.30, .81, .02)  # 寄る1歩 m


def unknowns(d):
    """[(名前, 何番目の動きか None（立ち位置）)]"""
    return ([(n, None) for n, q in d["人物"].items() if q["位置m"] == AUTO]
            + [(n, i) for n, q in d["人物"].items() for i, m in enumerate(q["動き"]) if m["する"] == "寄る" and m["歩幅m"] == AUTO])


def shift(d, u, v):
    """値 u だけを v m 近づけた指示"""
    d, (n, i) = deepcopy(d), u
    if i is None:
        q = next(q for m, q in d["人物"].items() if m != n)
        d["人物"][n]["位置m"] = tuple(map(float, np.asarray(d["人物"][n]["位置m"], float)-level(q["向き"])[0]*v))
    else:
        d["人物"][n]["動き"][i]["歩幅m"] = float(np.clip(d["人物"][n]["動き"][i]["歩幅m"]+v, -.8, .8))
    return d


def nudge(d, log, people, more, left):
    """体を解いた後の、届かない攻めの分だけ近づける → (指示, 記録, 踏み込みへ足しておく m) か、直す所が無ければ None。
    people: 解いた時間割 {名前: Fighter}、more: 踏み込みへ足した m {攻め手: {回: m}}、left: 解いた後に残ったずれ [(攻め手, 回, [前, 左, 上] mm)]"""
    rest, short = {(n, j): e[0]/1000 for n, j, e in left}, {}
    for (n, j), e in rest.items():
        w = people[n].wants[j]
        if e > SHORT or w["足"] > FAR:       # 足だけで見た間合いに対して、体が本当に要った量。届いていても、踏み込みが足の広さの限りを超えるなら近づける
            short[n, j] = w["効く"]-(w["要る"]-more.get(n, {}).get(j, 0.))+max(e, 0.)
    need = [max((short.get(tuple(k), 0.) for k in q["攻め"]), default=0.) for q in log]
    if not any(v > 0 for v in need):
        return None
    seed = {n: {j: v for (m, j), v in short.items() if m == n} for n in people}
    log, near = deepcopy(log), 0.
    for q, v in zip(log, need):             # 前で近づいた分は、次の値で戻す
        if not q["攻め"]:
            continue
        v -= near
        d, near = shift(d, q["値"], v), near+v
        for k, s in (("相手まで_m", -1), ("歩幅m", 1)):
            if k in q:
                q[k] = round(float(q[k]+s*v), 3)
        q["腕の届く分_m"] = round(float(q.get("腕の届く分_m", 0.)+v), 3)
    return d, log, seed


def resolve(rig, scale, d, fps):
    """→ (数値だけになった指示, [決めた値の記録])"""
    todo = unknowns(d)
    if not todo:
        return d, []
    d = deepcopy(d)
    names = list(d["人物"])
    if len(names) != 2:
        bad("間合い", "相手がいる場面だけで使えます")
    if sum(i is None for _, i in todo) == 2:
        bad("間合い", "2人とも位置を「間合い」にすると、場所が決まりません。片方は数で書いてください")
    other = {names[0]: names[1], names[1]: names[0]}

    def write(u, v):
        n, i = u
        if i is None:
            q = d["人物"][other[n]]
            d["人物"][n]["位置m"] = tuple(map(float, np.asarray(q["位置m"], float)+level(q["向き"])[0]*v))
        else:
            d["人物"][n]["動き"][i]["歩幅m"] = float(v)

    value = {u: 1.3 if u[1] is None else .25 for u in todo}
    for u, v in value.items():
        write(u, v)

    def run():
        """今の値での、攻めの一覧 [(時刻, 攻め手, 広さ, 踏み込んだ足の広さ)]"""
        P = arrange(rig, scale, d, fps, loose=True)
        return P, sorted((w["t"], n, w["広さ"], w["足"]) for n, f in P.items() for w in f.wants)

    start = next((u for u in todo if u[1] is None), None)
    for v in (1.3, 1.1, 1.6, 1.9, .9, 2.3):                  # 動きの順番を知るための、仮の置き場
        if start:
            write(start, v)
        try:
            P, hits = run()
            break
        except ValueError as e:                             # 間合いでは直らない指示の誤りは、最後に出た理由をそのまま返す
            trouble = e
    else:
        raise trouble
    if not hits:
        bad("間合い", "攻めの無い場面では決められません。数で書いてください")
    when = {u: 0. if u[1] is None else P[u[0]].began[u[1]] for u in todo}
    todo.sort(key=lambda u: (when[u], u[1] is not None))

    def owned(k):
        """k 番目の値が効く攻めの番号。次の値が出て来るまで"""
        a = when[todo[k]]
        b = when[todo[k+1]] if k+1 < len(todo) else np.inf
        return [j for j, h in enumerate(hits) if a <= h[0] and h[0] <= b]

    log, skip = [], set()
    for k, u in enumerate(todo):
        what = "立ち位置" if u[1] is None else f"{u[1]+1}番目の「寄る」"
        if k in skip:                                       # 直前の立ち位置で、もう合わせてある
            log.append(dict(人物=u[0], 決めた物=what, 歩幅m=value[u], 値=u, 攻め=[]))
            continue
        mine = owned(k)
        if not mine and u[1] is None and k+1 < len(todo):   # はじめの攻めの前に「寄る」がある。立ち位置で合わせ、寄る歩幅は決めた値のまま
            mine = owned(k+1)
            skip.add(k+1)
        if not mine:
            bad(u[0] if u[1] is None else f"{u[0]} の{what}", "この後に攻めが無いので、間合いを決められません。数で書いてください")

        def cost(v):
            write(u, v)
            try:
                got = run()[1]
            except ValueError:                              # 遠すぎて体を運べない・足の運びが重なるなど
                return 1e6
            c = 0.
            for j in mine:
                wide, foot = got[j][2:]
                c += (wide-WIDE)**2+100*max(0., foot-(FAR-SPARE), NEAR+SPARE-foot)
            return c
        grid = NEARBY if u[1] is None else STRIDE
        c = np.array([cost(v) for v in grid])
        v = float(grid[int(c.argmin())])
        fine = np.arange(v-.018, v+.019, .003)
        v = float(fine[int(np.argmin([cost(x) for x in fine]))])
        value[u] = v
        write(u, v)
        got = run()[1]
        for j in mine:
            _, who, wide, foot = got[j]
            if not NEAR <= foot <= FAR:
                bad(f"{who} の{sum(h[1] == who for h in got[:j+1])}回目の攻め", f"間合いをどう取っても、踏み込みの広さが脚の {foot:.2f} 倍になります（{NEAR:g}〜{FAR:g}）。前に「寄る」（歩幅 間合い）か「構える」を足してください")
        turn = [(h[1], sum(g[1] == h[1] for g in got[:j])) for j, h in enumerate(got)]      # (攻め手, その人の何回目)
        log.append(dict(人物=u[0], 決めた物=what, **{"相手まで_m" if u[1] is None else "歩幅m": round(v, 3)}, 踏み込みの広さ=[round(float(got[j][2]), 2) for j in mine], 値=u, 攻め=[turn[j] for j in mine]))
    return d, log
