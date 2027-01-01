# Copyright (c) 2026 Lida
"""戦闘の指示を読み、技ごとの時間割（いつ・どこへ・どの姿勢で）にする。

    {"人物": {
        "攻め": {"武器": "剣", "位置m": [0, 0], "向き": 0, "動き": [
            {"する": "構える", "秒": 0.7},
            {"する": "斬る", "型": "袈裟", "相手": "受け", "結果": "受けられる",
             "軌跡": {"通る所m": [x, y, z], "始まり": {...}, "終わり": {...}},     武器の通り道だけを変える
             "決め": {"秒": 0.35, "胸": [ひねり, 左を上げる, 前へ], "沈み": 0.16},    打ち終わりの姿勢と長さ
             "静止": {"当たり": 0.10},                                            当たった瞬間に止める秒（映像の時間だけを止める）
             "誇張": {"予備": 1.3, "踏み込み": 1.1, "捻り": 1.2, "残り": 1.1},       大きさの倍率。1 は誇張なし
             "演出": {"外す": ["支え", "力"], "理由": "…"}},                         釣り合いを外すと決めた区間。書かない所は外せない
            {"する": "残心", "秒": 0.9}]},
        "受け": {...}},
     "主役": "攻め", "カメラ": {"見る所m": [0.9, 0, 0.9], "回り": 62, "見下ろし": 5, "距離m": 4.5, "焦点": 46}}

位置は上から見た m。x は主役の前、y は左。向きは左回りの度。片方の「位置m」と、「寄る」の「歩幅m」には "間合い" と書ける。体格から数値を決める（spacing.py）。
"検査": "速報" を書くと、体・人・地面の貫通を調べずに早く返す（動きと音の調整用。仕上げの前に外す）。
時刻は技の順に積み上がる。「当たる秒」を書くと、その時刻に合わせて予備を伸び縮みさせる。
"""
import math
from copy import deepcopy

DO = ("構える", "寄る", "斬る", "突く", "殴る", "受ける", "よける", "よろける", "残心")
WEAPON = ("剣", "素手")
RESULT = ("空振り", "受けられる", "当たる")
AUTO = "間合い"          # 数の代わりに書くと、体格から決める
EXAGGERATE = dict(予備=(.5, 1.8), 踏み込み=(.6, 1.35), 捻り=(.5, 1.5), 残り=(.5, 1.5))
FREE = ("支え", "力")

# 剣の通り道。胸の中心から見た、柄の中心（腕の長さに対する割合。前・左・上）と、刃の向き。体の向いている方が前
CUTS = {
    "袈裟": dict(始まり=((.12, -.50, .44), (-.52, -.30, .80)), 当たり=(.93, -.10, .34), 終わり=((.80, .44, -.88), (.50, .50, -.71)), 胸=(-42, 8, 44), 倒す=(-7, 19, 31), 横=(-7, 0, 8)),
    "逆袈裟": dict(始まり=((.12, .42, .40), (-.45, .42, .79)), 当たり=(.93, .12, .34), 終わり=((.74, -.40, -.84), (.50, -.52, -.70)), 胸=(38, -2, -34), 倒す=(-5, 18, 28), 横=(7, 0, -8)),
    "横薙ぎ": dict(始まり=((.10, -.72, -.02), (-.66, -.73, .20)), 当たり=(.97, -.18, .07), 終わり=((.90, .46, .04), (.40, .90, .12)), 胸=(-50, 2, 52), 倒す=(3, 13, 16), 横=(-3, 0, 4)),
    "唐竹": dict(始まり=((.16, -.05, 1.02), (-.70, -.04, .71)), 当たり=(.90, 0., .43), 終わり=((.86, .02, -.72), (.84, .02, -.54)), 胸=(-8, 0, 5), 倒す=(-12, 20, 33), 横=(0, 0, 0)),
    "切り上げ": dict(始まり=((.20, -.52, -.60), (-.30, -.52, -.80)), 当たり=(.95, .02, -.05), 終わり=((.60, .44, .78), (.10, .50, .86)), 胸=(-40, 4, 40), 倒す=(20, 8, -9), 横=(4, 0, -5)),
    "突き": dict(始まり=((-.10, -.52, -.34), (.97, .20, .12)), 当たり=(.995, .03, .08), 終わり=((1.24, -.02, -.06), (.995, .04, .06)), 胸=(-44, 22, 26), 倒す=(3, 15, 17), 横=(0, 0, 0)),
}
# 胸の中心から見た、こぶしの置き場（腕の長さに対する割合）
FISTS = dict(構え=dict(L=(.86, .28, .12), R=(.72, -.32, .08)), 引き=dict(L=(.50, .26, .06), R=(.24, -.60, -.10)))
PUNCH = {
    "突き.左": dict(胸=(6, -36, -28), 倒す=(2, 11, 9), 予備秒=.38, 振り秒=.13, 歩=.30, 乗る=.62),
    "突き.右": dict(胸=(-46, 42, 48), 倒す=(-1, 22, 27), 予備秒=.40, 振り秒=.15, 歩=.42, 乗る=.74),
    "鉤.左": dict(胸=(36, -34, -46), 倒す=(4, 12, 12), 予備秒=.34, 振り秒=.17, 歩=.26, 乗る=.60),
}
DODGE = ("下がる", "右へ", "左へ", "沈む")
SWORD = dict(予備秒=.46, 溜め秒=.12, 振り秒=.17, 抜き秒=.20)


def bad(where, why):
    raise ValueError(f"戦闘の指示　{where}　{why}")


def num(q, key, d, lo, hi, where):
    v = q.get(key, d)
    if type(v) not in (int, float) or not math.isfinite(v) or not lo <= v <= hi:
        bad(where, f"{key} は {lo:g}〜{hi:g} です")
    return float(v)


def only(q, keys, where):
    if not isinstance(q, dict):
        bad(where, "{…} で書いてください")
    odd = set(q)-set(keys)
    if odd:
        bad(where, "知らない項目 "+"・".join(sorted(odd))+"（使えるのは "+"・".join(keys)+"）")


def vec(v, n, lo, hi, where):
    if not isinstance(v, (list, tuple)) or len(v) != n or any(type(x) not in (int, float) or not math.isfinite(x) or not lo <= x <= hi for x in v):
        bad(where, f"{lo:g}〜{hi:g} の数を{n}個書いてください")
    return tuple(map(float, v))


KEYS = {
    "構える": ("秒", "沈み"), "寄る": ("歩幅m", "秒", "歩数"), "残心": ("秒",),
    "斬る": ("型", "相手", "結果", "当たる秒", "軌跡", "決め", "静止", "誇張", "演出", "予備秒", "溜め秒", "振り秒", "抜き秒"),
    "受ける": ("秒", "押される"), "よける": ("型", "秒", "幅m", "当たる秒"), "よろける": ("秒", "歩幅m", "歩数"),
}
KEYS["突く"] = tuple(k for k in KEYS["斬る"] if k != "型")
KEYS["殴る"] = KEYS["斬る"]+("手",)


def move(q, where, people, me, weapon):
    if not isinstance(q, dict) or q.get("する") not in DO:
        bad(where, "「する」は "+"・".join(DO)+" から選んでください")
    do = q["する"]
    only(q, ("する",)+KEYS[do], where)
    q = deepcopy(q)
    if do in ("斬る", "突く") and weapon != "剣":
        bad(where, f"素手では {do} を使えません")
    if do == "殴る" and weapon != "素手":
        bad(where, "殴る は武器が素手のときに使います")
    if do in ("斬る", "突く", "殴る"):
        if do == "突く":
            q["型"] = "突き"
        elif do == "斬る":
            if q.setdefault("型", "袈裟") not in CUTS or q["型"] == "突き":
                bad(where, "型は "+"・".join(k for k in CUTS if k != "突き")+" です（突きは「突く」）")
        else:
            q["手"] = q.get("手", "右")
            q["型"] = q.get("型", "突き")
            if q["手"] not in ("左", "右") or f"{q['型']}.{q['手']}" not in PUNCH:
                bad(where, "手と型は "+"・".join(PUNCH)+" から選んでください")
        q.setdefault("結果", "空振り")
        if q["結果"] not in RESULT:
            bad(where, "結果は "+"・".join(RESULT)+" です")
        who = q.setdefault("相手", None)
        if who is not None and (who not in people or who == me):
            bad(where, f"相手 {who} がいません")
        if q["結果"] != "空振り" and who is None:
            bad(where, f"{q['結果']} には相手が要ります")
        if do != "殴る" and q["結果"] == "当たる":
            bad(where, "剣が体を斬る表現は作れません。結果は 空振り か 受けられる にしてください")
        base = SWORD if do != "殴る" else dict(PUNCH[f"{q['型']}.{q['手']}"], 溜め秒=.05, 抜き秒=.16)
        q["体に合わせる"] = [k for k in ("振り秒", "抜き秒") if k not in q]       # 書いていない秒は、腕の長さに合わせて伸び縮みさせる
        for k, lo, hi in (("予備秒", .12, 1.5), ("溜め秒", 0., 1.), ("振り秒", .09, .5), ("抜き秒", .10, .8)):
            q[k] = num(q, k, base[k], lo, hi, where)
        if "当たる秒" in q:
            num(q, "当たる秒", 0, .3, 60, where)
        t = q.setdefault("軌跡", {})
        only(t, ("通る所m", "始まり", "終わり", "当たりの刃", "刃の割合"), where+" 軌跡")
        if "通る所m" in t:
            vec(t["通る所m"], 3, -20, 20, where+" 通る所m")
        if "当たりの刃" in t:
            vec(t["当たりの刃"], 3, -1, 1, where+" 当たりの刃")
        if "刃の割合" in t:
            num(t, "刃の割合", .6, .2, .95, where+" 軌跡")
        for k in ("始まり", "終わり"):
            if k in t:
                only(t[k], ("柄", "刃"), f"{where} 軌跡 {k}")
                for a, lo in (("柄", 1.6), ("刃", 1.)):
                    if a in t[k]:
                        vec(t[k][a], 3, -lo, lo, f"{where} 軌跡 {k} {a}")
        e = q.setdefault("誇張", {})
        only(e, tuple(EXAGGERATE), where+" 誇張")
        for k, (lo, hi) in EXAGGERATE.items():
            e[k] = num(e, k, 1., lo, hi, where+" 誇張")
        d = q.setdefault("決め", {})
        only(d, ("秒", "胸", "沈み", "頭"), where+" 決め")
        d["秒"] = num(d, "秒", .30, 0, 3, where+" 決め")
        if "胸" in d:
            vec(d["胸"], 3, -80, 80, where+" 決め 胸")
        if "頭" in d:
            vec(d["頭"], 3, -60, 60, where+" 決め 頭")
        if "沈み" in d:
            num(d, "沈み", .1, 0, .30, where+" 決め")
        s = q.setdefault("静止", {})
        only(s, ("当たり", "決め"), where+" 静止")
        s["当たり"] = num(s, "当たり", 0. if q["結果"] == "空振り" else .08, 0, .5, where+" 静止")
        s["決め"] = num(s, "決め", 0., 0, 2, where+" 静止")
        if q.get("演出") is not None:
            only(q["演出"], ("外す", "理由"), where+" 演出")
            w = q["演出"]
            if not isinstance(w.get("外す"), list) or not w["外す"] or set(w["外す"])-set(FREE):
                bad(where, "演出の 外す は "+"・".join(FREE)+" の一覧です")
            if not isinstance(w.get("理由"), str) or not w["理由"].strip():
                bad(where, "演出には 理由 が要ります（どこを、何のために外すか）")
    elif do == "よける":
        if q.setdefault("型", "下がる") not in DODGE:
            bad(where, "型は "+"・".join(DODGE)+" です")
        num(q, "幅m", .45, .1, 1., where)
        if "当たる秒" in q:
            num(q, "当たる秒", 0, .2, 60, where)
    dflt = dict(構える=.7, 残心=1.0, 寄る=.42, 受ける=.6, よける=.55, よろける=.9)
    if do in dflt:
        q["秒"] = num(q, "秒", dflt[do], .15, 6, where)
    if do == "寄る":
        q["歩幅m"] = AUTO if q.get("歩幅m") == AUTO else num(q, "歩幅m", .3, -.8, .8, where)
        q["歩数"] = int(num(q, "歩数", 2, 1, 8, where))
    if do == "よろける":
        q["歩幅m"], q["歩数"] = num(q, "歩幅m", .24, .05, .6, where), int(num(q, "歩数", 2, 1, 4, where))
    if do == "受ける":
        q["押される"] = num(q, "押される", .07, 0, .2, where)
    return q


def read(d):
    """指示の全体を確かめ、既定を入れて返す。場面を組み立てる前に呼ぶ"""
    only(d, ("人物", "主役", "説明", "カメラ", "音", "検査"), "全体")
    P = d.get("人物")
    if not isinstance(P, dict) or not 1 <= len(P) <= 2:
        bad("人物", "1人か2人を書いてください")
    out = dict(人物={}, 主役=d.get("主役", next(iter(P))), 説明=d.get("説明", ""), カメラ={})
    eye = d.get("カメラ", {})
    only(eye, ("見る所m", "回り", "見下ろし", "距離m", "焦点"), "カメラ")
    if eye:
        if "見る所m" in eye:
            x, y, z = vec(eye["見る所m"], 3, -20, 20, "カメラ 見る所m")
            out["カメラ"]["target"] = [y, -x, z]
        for a, b, lo, hi in (("回り", "yaw", -360, 360), ("見下ろし", "pitch", -30, 80), ("距離m", "distance", .5, 40), ("焦点", "lens", 12, 200)):
            if a in eye:
                out["カメラ"][b] = num(eye, a, 0, lo, hi, "カメラ")
    from .sound import settle
    out["音"] = settle(d.get("音"))
    out["検査"] = d.get("検査", "全部")
    if out["検査"] not in ("全部", "速報"):
        bad("検査", "全部 か 速報 です（速報は、体・人・地面の貫通を調べない）")
    if out["主役"] not in P:
        bad("主役", "人物の名前から選んでください")
    for n, p in P.items():
        only(p, ("武器", "位置m", "向き", "動き"), n)
        if p.get("武器", "剣") not in WEAPON:
            bad(n, "武器は "+"・".join(WEAPON)+" です")
        rows = p.get("動き")
        if not isinstance(rows, list) or not rows:
            bad(n, "動き を1つ以上書いてください")
        w = p.get("武器", "剣")
        q = dict(武器=w, 位置m=AUTO if p.get("位置m") == AUTO else vec(p.get("位置m", (0, 0)), 2, -20, 20, n+" 位置m"), 向き=num(p, "向き", 0, -360, 360, n),
                 動き=[move(r, f"{n} の{i}番目の動き", P, n, w) for i, r in enumerate(rows, 1)])
        out["人物"][n] = q
    # 受けられる・当たる攻めには、同じ数の受け・よろけが相手に要る
    for n, p in out["人物"].items():
        for i, q in enumerate(p["動き"], 1):
            need = dict(受けられる="受ける", 当たる="よろける").get(q.get("結果"))
            if need:
                mine = sum(x.get("結果") == q["結果"] and x["相手"] == q["相手"] for x in p["動き"][:i])
                got = sum(x["する"] == need for x in out["人物"][q["相手"]]["動き"])
                if got < mine:
                    bad(f"{n} の{i}番目の動き", f"{q['相手']} の動きに、{mine}回目の「{need}」がありません")
    return out
