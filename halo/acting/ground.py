# Copyright (c) 2026 Lida
"""感情に合う、土台の動きを選ぶ。

感情の指定に "土台": "自動" と書いた時だけ働く。書かなければ、土台の動きは作者が決めた物のまま。
選べる土台は2種類。どちらも、立つ動き（idle）のカットにだけ入れる。
  手の置き場  立つ動きのまま、手を頬・腰・胸・反対の腕へ置く。使う人物の面に合わせるので、体型を選ばない（acting/hands.py）
  素材        カットの動きを、素材に替える。カットの長さが 秒 の範囲に合う時だけ
値と組み合わせは演出の初期値で、その感情の人が必ずこうするという意味ではない。
"""
from ..move import clips

BOTH = ("left", "right")
BASES = {
    "不安": [dict(名="反対の腕をつかむ", 手=[("left", "arm")])],
    "悲しみ": [dict(名="胸に手を当てる", 手=[("right", "chest")])],
    "喜び": [dict(名="跳んで喜ぶ", 素材="T_跳んで喜ぶ", 秒=(2.8, 4.), 強さ=.9, 外向=-.2),
           dict(名="ピース", 素材="P003", 秒=(4.4, 6.7), 強さ=.6, 外向=-.4),
           dict(名="胸に手を当てる", 手=[("right", "chest")])],
    "怒り": [dict(名="両手を腰に当てる", 手=[(s, "waist") for s in BOTH])],
    "照れ": [dict(名="片頬に手を当てる", 手=[("left", "cheek")])],
}
LEAST = 1.            # 置いた手を見せるのに要る長さ 秒
EASE = .25             # 感情が動き始めてから、手が動き始めるまで 秒
RAMP = .95             # 手を寄せる・離す時間 秒


def names(kind=None):
    """選べる土台の名前。kind: 感情の型"""
    return [q["名"] for k, rows in BASES.items() if kind in (None, k) for q in rows]


def check(v, kind):
    """「土台」の指定を確かめる"""
    ok = ["なし", "自動", *names(kind)]
    if v not in ok:
        raise ValueError(f"{kind}の土台に使えるのは {'・'.join(ok)}")
    return v


def _still(shot):
    m = shot.get("motion")
    return m is None or isinstance(m, dict) and m.get("type") == "idle"


def _clip(q, seconds, cover, e, traits):
    """素材を入れられない理由。入れられるなら None"""
    if e["土台"] == "自動" and e["強さ"] < q.get("強さ", 0): return "感情が弱い"
    if e["土台"] == "自動" and traits.get("外向", 0) < q.get("外向", -1): return "性格に合わない"
    if q["素材"] not in clips.names()+clips.made(): return "この環境に素材が無い"
    if not q["秒"][0] <= seconds <= q["秒"][1]: return f"{q['名']}に合うカットの長さは {q['秒'][0]}〜{q['秒'][1]} 秒"
    return None if cover > .7 else "感情がカットの一部にしか掛からない"


def apply(shots, cast, who, protect=(), fps=24):
    """感情に合わせて土台を替えたカットの写しと、報告 [{カット, 感情, 土台, 秒} か {…, 見送り}] を返す"""
    rows = [e for e in cast["感情"].get(who, ()) if e.get("土台", "なし") != "なし"]
    if not rows:
        return shots, []
    traits = (cast["役"].get(who) or {}).get("性格", {})
    out, report, t0 = [dict(q) for q in shots], [], 0.
    for k, shot in enumerate(out):
        sec = float(shot["seconds"])
        for e in rows:
            a, b = max(e["開始秒"]-t0, 0.), min(e["終了秒"]-t0, sec)
            if b-a <= max(.05, min(.6, .2*sec)) and b-a < e["終了秒"]-e["開始秒"]-.05:      # 前後のカットの感情が、少し重なっているだけ
                continue
            row = dict(カット=k+1, 感情=e["型"])
            why = None
            if shot.get("touch") or not _still(shots[k]) or not _still(shot):
                why = "動きか手の置き場が、すでに決まっている"
            elif any(t0*fps <= f < (t0+sec)*fps for f in protect):
                why = "保護したコマがある"
            picks = [] if why else [q for q in BASES.get(e["型"], ()) if e["土台"] in ("自動", q["名"])]
            for q in picks:
                if "素材" in q:
                    why = _clip(q, sec, (b-a)/sec, e, traits)
                    if why:
                        continue
                    shot["motion"] = q["素材"]
                    row.update(土台=q["名"], 秒=[round(t0, 2), round(t0+sec, 2)])
                    break
                before, after = e["開始秒"] < t0-.05, e["終了秒"] > t0+sec+.05          # 前後のカットへ続く感情は、置いたまま始める・終わる
                x = -1. if before else a+EASE+RAMP
                y = sec+2. if after or b > sec-.1 and k == len(out)-1 and not before and sec-x < LEAST+RAMP else b-EASE-RAMP
                if min(y, sec)-max(x, 0) < LEAST:
                    why = f"感情が {b-a:.1f} 秒しかない"
                    continue
                shot["touch"] = [{"hand": h, "at": at, "from": x+.08*i, "to": y+.05*i} for i, (h, at) in enumerate(q["手"])]
                row.update(土台=q["名"], 秒=[round(t0+max(x, 0), 2), round(t0+min(y, sec), 2)])
                break
            else:
                row["見送り"] = why or "合う土台が無い"
            report.append(row)
        t0 += sec
    return out, report


def notes(report, rows=()):
    """見送った所の注意。report: apply の報告（会話・運搬・日常動作では None）、rows: 設計の感情"""
    if report is None:
        asked = [e["型"] for e in rows if e.get("土台", "なし") != "なし"]
        return [f"{'・'.join(asked)}　土台の動きは元のまま（会話・運搬・日常動作では選び替えません）"] if asked else []
    return [f"カット{r['カット']}の{r['感情']}　土台の動きは元のまま（{r['見送り']}）" for r in report if "見送り" in r]
