# Copyright (c) 2026 Lida
"""直す道具・調べる道具の結果に付ける、同じ形の報告。合格とも不合格とも言えない物を、結果の中に埋もれさせない。

    complete     頼まれた範囲を最後まで調べたか（False なら、続きがある）
    not_fixed    見つけたが、直せなかった物
    not_tested   調べていない物。範囲を絞った・時間で止めた・このPCに要る物が無い、など"""
import math
import time


def told(not_fixed=(), not_tested=(), rest=()):
    """rest 途中で止めたために、試していない物"""
    f, n, r = ([str(x) for x in L] for L in (not_fixed, not_tested, rest))
    return dict(complete=not r, not_fixed=f, not_tested=n + [f"{x}（時間で止めたので、直す案を試していない）" for x in r])


def lines(r, most=8):
    """人が読む行。長い一覧は先頭だけを出し、残りの数を書く"""
    out = [] if r["complete"] else ["途中で止めました。--minutes を外すと、PCの速さに関係なく最後まで試します"]
    for k, w in (("not_fixed", "直せなかった"), ("not_tested", "調べていない")):
        out += [f"{w}：{x}" for x in r[k][:most]] + ([f"{w}：ほか {len(r[k]) - most} 件"] if len(r[k]) > most else [])
    return out


def limit(minutes):
    """--minutes の値 → 止める時刻。指定が無ければ止めない。止める時刻をPCの速さと混み具合で決めると、同じ作品でも直る数が変わるため"""
    if minutes is None: return math.inf
    if isinstance(minutes, bool) or not math.isfinite(minutes) or minutes < 0: raise ValueError("--minutes は 0 以上の分で書いてください（省くと最後まで試します）")
    return time.time() + minutes * 60
