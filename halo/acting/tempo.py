# Copyright (c) 2026 Lida
"""MP29・32。役・感情・疲労の「間」（ため・緩み・余韻）を、日常動作の手順へ入れる秒に直す。

会話や決めの時刻が決まっている動作では、決まった長さの中で配分だけを替える（scene.settings）。日常動作は手順から
時刻が決まるので、間を足した時刻で全身を解き直す。足・座面・握りの条件は、どの時刻でも同じ検査を通す。
"""
import numpy as np

# {置く所: (量, 1 のときの秒, どの出来事の値を使うか)}。秒は、静止の見せ方から決めた【仮】
MAIN = {
    "座る前": ("ため", 1.3, "座る"), "座った後": ("余韻", 1.1, "座る"), "取る前": ("ため", 1.6, "見る"), "伸ばす": ("緩み", .55, "手を伸ばす"),
    "持ち上げる前": ("ため", .9, "握る"), "渡す前": ("ため", 1.8, "持ち上げる"), "離した後": ("余韻", 2.0, "離す"),
    "立つ前": ("余韻", 1.3, "立つ"), "終わり": ("余韻", 1.2, "立つ"),
}
OTHER = {"受ける前": ("ため", 1.8, "触れる"), "受ける手": ("緩み", .55, "触れる"), "受けた後": ("余韻", 1.3, "離す")}
LEAST = -.12           # 余韻が負の役（すぐ次へ移る）で、縮めてよい秒


def seconds(actor, route, main):
    """{置く所: 秒}。0 の所は持たない。route: 間を入れていない手順"""
    fx, out = actor.base, {}
    at = dict(route.events)
    for row in route.order:
        at.setdefault(row["する"], row["時"][0])
    end = route.m["秒"]
    for name, (key, size, when) in (MAIN if main else OTHER).items():
        v = fx(key)
        if not len(v) or not v.any():
            continue
        x = float(v[min(len(v)-1, round(at.get(when, end)*actor.fps))])*size
        if name in ("伸ばす", "受ける手"):
            x = max(x, 0.)
        x = float(np.clip(x, LEAST, 1.2))
        if abs(x) > .01:
            out[name] = round(x, 4)
    return out
