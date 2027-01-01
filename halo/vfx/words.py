# Copyright (c) 2026 Lida
"""VX29 見本に無い効果を、言葉からひな形（recipes.py）で組み立てる。外部のモデルは呼ばない。

  build("緑の毒の霧と泡")         → 霧と泡を緑で
  build("氷の槍を3本、そのあとに白い閃光")
読めない言葉があるときは黙って捨てず、どの言葉かを返して止まる。"""
import re
from unicodedata import normalize
from . import recipes
from .finish import COUNTED, GRADES, HERO

# 色を決める言葉。色の名前が書いてあれば、そちらを優先する
THING = {"毒": "緑", "氷": "水色", "水": "水色", "海": "青", "炎": "橙", "火": "橙", "溶岩": "橙", "雷": "紫", "闇": "紫", "影": "黒", "血": "赤", "聖": "金", "光の": "金",
         "砂": "茶", "土": "茶", "風": "水色", "桜": "桃", "森": "緑", "星": "金", "岩": "茶", "大地": "茶", "花": "桃", "魔力": "青"}
# 性質：差し色・破片・床の跡・残る粒が変わる
NATURE = {"毒": "毒", "氷": "氷", "水": "水", "海": "水", "炎": "炎", "火": "炎", "溶岩": "溶岩", "雷": "雷", "闇": "闇", "影": "闇", "血": "血", "聖": "光", "光の": "光",
          "砂": "土", "土": "土", "岩": "土", "大地": "土", "風": "風", "森": "風", "桜": "花", "花": "花", "星": "魔力", "魔力": "魔力"}
GRADE = (("必殺技", "必殺技"), ("必殺の", "必殺技"), ("必殺", "必殺技"), ("奥義", "必殺技"), ("大技", "必殺技"), ("豪華な", "必殺技"), ("豪華", "必殺技"), ("派手な", "必殺技"), ("派手", "必殺技"), ("控えめな", "控えめ"), ("控えめ", "控えめ"), ("地味な", "控えめ"), ("小技", "控えめ"))
# 光の後ろに敷く影。黒は、闇の性質だけの既定
SHADOW = (("影なしの", "なし"), ("影なし", "なし"), ("影のない", "なし"), ("墨入りの", "黒"), ("墨を足した", "黒"), ("黒を足した", "黒"), ("黒い影の", "黒"))
SHADE = {"ピンク": "桃", "オレンジ": "橙", "シアン": "水色", "エメラルド": "青緑", "青白": "水色", "金色": "金", "銀": "白", "赤紫": "桃"}
SIZE = (("巨大", 2.4), ("大きめ", 1.3), ("大き", 1.7), ("小さめ", .75), ("小さ", .5), ("大型", 2.), ("小型", .6))
MUCH = (("大量", 2.5), ("たくさん", 2.), ("激し", 1.8), ("濃い", 1.6), ("少し", .5), ("少な", .5), ("まばら", .4), ("薄い", .6))
PACE = (("素早", .6), ("一瞬", .5), ("速い", .7), ("短い", .6), ("ゆっくり", 1.6), ("長い", 1.6), ("長く", 1.8))
VERB = ("立ち上る", "立ちのぼる", "吹き上がる", "吹き荒れる", "湧き上がる", "渦巻く", "飛び散る", "舞い散る", "燃え上がる", "突き出る", "広がる", "上がる", "落ちる", "舞う", "降る", "飛ぶ", "走る", "出す", "出る",
        "回る", "漂う", "消える", "現れる", "はじける", "吹く", "湧く", "散る", "生える", "作って", "作る", "ください", "して", "効果", "エフェクト", "演出", "静かな", "静かに", "足もと", "足元", "地面", "床", "空中", "斜め上", "真上", "頭上", "から", "まわり", "色", "毎", "感じ")
JOIN = r"(。|\n|そのあとに|そのあと|そのあとで|のあとに|の後に|に続いて|それから|次に|が舞う|をまとった|をまとう|を伴う|に包まれた|、|,|\+|＋|と)"
LATER = ("そのあと", "あとに", "後に", "続いて", "それから", "次に")
# 個数の数え方：粒の数で数える物と、置く数で数える物
GRAINS = ("花びら", "木の葉", "泡", "破片", "雪", "針の光", "きらめき", "火の粉")
KANJI = {c: i+1 for i, c in enumerate("一二三四五六七八九")} | {"十": 10}


def keywords():
    return {w: t for t, r in recipes.BOOK.items() for w in (*r["tags"], t)}


def head(text, table):
    """日本語は後ろの名詞が主になる。いちばん後ろで終わる、いちばん長い言葉 → (言葉, 終わりの位置)"""
    found = [(m.end(), len(w), w) for w in table for m in re.finditer(re.escape(w), text)]
    return (max(found)[2], max(found)[0]) if found else (None, -1)


def special(text, catalog):
    """「桜の爆発」「毒の竜巻」「血の斬撃」。題材の見本が持たない性質を書いてあれば、組み立てる"""
    text, _ = _shadow(normalize("NFKC", text))
    word, _ = head(text, keywords())
    if word is None or keywords()[word] not in HERO:
        return False
    named = [w for w in NATURE if w in text.replace(word, " ")]
    same = {w for w, t in keywords().items() if t == keywords()[word]}      # 爆発・爆炎など、同じ題材を指す言葉
    mine = [r for r in catalog.values() if same & {r["title"], *r["tags"]}]
    return bool(named) and not any(max(named, key=len) in "".join((r["title"], *r["tags"])) for r in mine)


def prefer(text, catalog):
    """登録済みの見本より、ひな形で組む方が合う指示か"""
    text, shadow = _shadow(normalize("NFKC", text))
    if solid_of(text):
        return True
    word, end = head(text, keywords())
    if word is None:
        return False
    if shadow:                                             # 影を選べるのは、ひな形だけ
        return True
    if special(text, catalog):
        return True
    old, at = head(text, [w for n, r in catalog.items() for w in (n, r["title"], *r["tags"])])
    if old is None or (end, len(word)) > (at, len(old)):
        return True
    # 見本は色の5組しか替えられない。大きさ・量・数・速さ・ほかの色・2つ以上の形は、ひな形で応える
    from .compose import PALETTES
    asked = any(w in text for t in (SIZE, MUCH, PACE) for w, _ in t) or re.search(r"([0-9]+|[一二三四五六七八九十])(本|つ|個|発|枚|筋|回)", text)
    color = any(w in text for w in (*SHADE, *(c+x for c in recipes.HUES for x in ("い", "の", "色")))) and not any(w in text for w in (*PALETTES, "青"))
    parts = [head(p, keywords())[0] for p in re.split(JOIN, text)]
    return word in keywords() and bool(asked or color or sum(p is not None for p in parts) > 1)


def asked(text):
    """仕上げの段を書いてあるか"""
    return next((g for w, g in GRADE if w in normalize("NFKC", text)), None)


# 自作モデルを使う技。「剣の雨」「歯車が砕ける」「睡蓮がせり上がる」
ACT = (("降る立体", ("の雨", "が降", "を降", "降り注", "降る")), ("砕ける立体", ("が砕", "を砕", "の粉砕", "が割れ", "を割", "が壊", "を壊", "の破壊", "粉々")),
       ("並ぶ立体", ("が並", "を並", "の輪", "が囲", "が浮", "を浮", "を展開", "の展開", "が展開")), ("せり上がる立体", ("がせり上が", "が突き出", "が生え", "が咲", "が立ち上が", "が現れ", "を生や", "がそび")))
ALIAS = {"剣": "長剣", "刀剣": "長剣", "ソード": "長剣", "石の柱": "石柱", "円柱": "石柱", "蓮": "睡蓮", "蓮の花": "睡蓮", "大輪の花": "睡蓮", "ギア": "歯車"}


STUFF = {"すりガラス": "すりガラス", "ガラス": "ガラス", "結晶": "結晶", "水晶": "結晶", "クリスタル": "結晶", "透明": "ガラス", "透き通": "結晶", "氷": "氷", "水": "水", "光": "光の結晶", "鋼": "磨いた金属", "金属": "磨いた金属"}


def solid_of(text):
    """「金色の剣の雨」→ (「金色の」, ひな形, モデル)。自作モデルの名前と動きの言葉がそろった時だけ"""
    from .solid import names
    table = {**ALIAS, **{n: n for n in names()}}
    for title, ways in ACT:
        for w in sorted(table, key=len, reverse=True):
            m = re.search(re.escape(w)+"("+"|".join(map(re.escape, ways))+")[ぐりるえいすせてちたっぎがけくさ注込]*", text)
            if m and table[w] in names():
                return text[:m.start()]+" "+text[m.end():], title, table[w]
    return None


# 床そのものが変わる言い方。「床が凍る」「地面を濡らす」「草原が燃え広がる」
SOIL = (("凍る床", "凍|氷結"), ("濡れる床", "濡|水浸|水びたし"), ("燃え広がる床", "燃え広|焦げ|焦が|焼け|焼き|燃える|燃やす"))


def soil(text):
    for title, ways in SOIL:
        text = re.sub(r"(床|地面|大地|石畳|草原|草地|道)(一面)?[がをはも](一面)?("+ways+")[ぁ-ん]*", title, text)
    return text


def _shadow(text):
    """影の言葉を抜き取る → (残り, 影)。「赤黒い雷」は、赤に黒い影"""
    if "赤黒い" in text:
        return text.replace("赤黒い", "赤い"), "黒"
    for w, v in SHADOW:
        if w in text:
            return text.replace(w, ""), v
    return text, None


def _pick(text, table):
    for word, value in table:
        if word in text:
            return value, word
    return 1., ""


def phrase(text, fancy=False):
    """「緑の大きな毒の霧」1つ分 → (ひな形, 指定, 置く数, くり返し)"""
    text, shadow = _shadow(soil(text))
    own = solid_of(text)
    if own:                                                # 立体の名前を、ひな形の名前に置き替えて読む
        text, title, model = own
        stuff = next((w for w in STUFF if re.search(w+"(の|った|な|製の)", text)), None)
        if stuff and stuff not in THING and stuff+"の" not in THING and stuff not in recipes.HUES:      # 氷・水・光は、色の言葉としても読む
            text = re.sub(stuff+"(の|った|な|製の)", " ", text)
        text += title
    word, _ = head(text, keywords())
    if word is None:
        raise ValueError(f"「{text}」に当たるひな形がありません。あるのは {' / '.join(recipes.BOOK)}")
    title, rest, k = keywords()[word], text.replace(word, " "), dict(shade=shadow) if shadow else {}
    if own:
        k["solid"] = model
        if stuff:
            k["stuff"] = STUFF[stuff]
    hues = {**SHADE, **{c: c for c in recipes.HUES}}
    named = max((w for w in hues if w in rest), key=len, default="")
    thing = max((w for w in THING if w in rest or (w in word and word != title)), key=len, default="")
    fancy = fancy and title in HERO
    if fancy and thing in NATURE:                          # 性質が色も決める。色の名前があれば、そちらを主色にする
        k["nature"] = NATURE[thing]
        if named:
            k["color"] = hues[named]
    elif named or thing:
        k["color"] = hues[named] if named else THING[thing]
    code = re.search("#[0-9a-fA-F]{6}", rest)
    if code:
        k["color"], rest = code[0], rest.replace(code[0], " ")
    for key, table in (("size", SIZE), ("amount", MUCH), ("life", PACE)):
        value, used = _pick(rest, table)
        if used:
            k[key], rest = value, rest.replace(used, " ")
    copies = turns = 1
    m = re.search(r"([0-9]+|[一二三四五六七八九十])(本|つ|個|発|枚|筋|回)", rest)
    if m:
        n, rest = KANJI.get(m[1]) or int(m[1]), rest.replace(m[0], " ")
        if m[2] == "回" and title not in COUNTED:
            turns = n
        elif title in COUNTED:
            k["count"] = n
        elif title in GRAINS:
            k["amount"] = n/recipes.make(title)[0]["count"]
        else:
            copies = n
        most = COUNTED[title] if title in COUNTED else 400 if title in GRAINS and m[2] != "回" else 8
        if not 1 <= n <= most:
            raise ValueError(f"「{m[0]}」は多すぎます。{title} は {most} までです")
    for w in sorted([named, thing, *VERB, *(w for w, t in keywords().items() if t == title)], key=len, reverse=True):
        rest = rest.replace(w, " ") if w else rest
    lost = re.findall(r"[一-龥々ァ-ヶーA-Za-z0-9]+", rest)
    if lost:
        raise ValueError(f"「{'」「'.join(lost)}」を読めません。形は {' / '.join(recipes.BOOK)}、色は {'・'.join(recipes.HUES)} か #RRGGBB で書いてください")
    return title, k, copies, turns


def rows(text, grade=None):
    text = normalize("NFKC", text).strip().rstrip("。")
    top = grade or asked(text) or "標準"
    for w, _ in GRADE:
        text = text.replace(w+"の", "").replace(w, "")
    fancy = top != "なし"
    if fancy and top not in GRADES:
        raise ValueError(f"仕上げは {' / '.join(GRADES)} / なし、指定 {top!r}")
    known, out, clock, last = sorted(keywords(), key=len, reverse=True), [], 0., 0.
    spot = goal = None                                     # 溜めた所・弾の着いた所で、次の物を起こす
    marks = {}                                            # 「雨と」の「と」で切り、「ひと」「あと」の中では切らない
    for i, w in enumerate(w for w in (*known, "足もと", "もと", "ひと") if "と" in w):
        marks[chr(0xE000+i)] = w
        text = text.replace(w, chr(0xE000+i))
    later = False
    for part in re.split(JOIN, text):
        for c, w in marks.items():
            part = part.replace(c, w)
        if re.fullmatch(JOIN, part):
            later = later or any(w in part for w in LATER)
            continue
        part = part.strip(" ")
        if not part.startswith(tuple(known)):              # 「もくもく」の「も」は切らない
            part = part.lstrip(" でにをがはも")
        part = part if part.endswith(tuple(known)) else part.rstrip(" でにをがはも")
        if not part:
            continue
        title, k, copies, turns = phrase(part, fancy)
        if later:
            clock, later, spot = clock+last, False, goal
        size = k.get("size", 1.)
        if fancy and title in HERO:
            k["grade"] = top
            layers, beat, _ = recipes._finished(recipes.BOOK[title], dict(k))
            full = recipes.length(layers)
            share, way, base = (beat+.35)/full, None, (0, 0, 0)
        else:
            layers = recipes.make(title, **k)
            full = recipes.length(layers)
            share, way = recipes.BOOK[title]["hit"]
            base = recipes.BOOK[title]["at"]
        if spot:                                          # 床に置く物は、床の高さのまま
            base = (*spot[:2], spot[2] if base[2] > 0 else base[2])
        last, goal = full*share, way and tuple(b+w*size for b, w in zip(base, way))
        for t in range(turns):
            for i in range(copies):
                out.append((title, k | dict(start=recipes.r4(clock+t*max(.25, full*.6)+i*.04), at=[recipes.r4(base[0]+(i-(copies-1)/2)*1.5*size), *base[1:]])))
        last += (turns-1)*max(.25, full*.6)
    if not out:
        raise ValueError("組み立てる言葉がありません")
    return out


def _budget(out):
    """1作品32層まで。人物の体に掛ける効果や、弾の群れのように層の多い物が入るときは64層まで。主役が2つ以上なら、最後の見せ場に層を多く回す"""
    big = [recipes.make(t, **k) for t, k in out if "grade" not in k]
    most = 64 if any(len(L) > 20 for L in big) or any(q["type"] == "body" for t, k in out for q in recipes.make(t, **k)) else 32
    count = lambda rows: sum(len(recipes.make(t, **k)) for t, k in rows)
    main = [i for i, (_, k) in enumerate(out) if "grade" in k]
    order = list(GRADES)
    while count(out) > most:
        high = max((order.index(out[i][1]["grade"]) for i in main[:-1]), default=0)
        pick = next((i for i in main[:-1] if order.index(out[i][1]["grade"]) == high and high), None)
        if pick is None and main and order.index(out[main[-1]][1]["grade"]):
            pick = main[-1]
        if pick is None:
            plain = [i for i in main if "grade" in out[i][1]]
            if not plain:
                if most < 64:                              # 仕上げを外しても入らない長い組み立ては、上限いっぱいまで使う
                    most = 64
                    continue
                raise ValueError(f"1つの作品に入る層は{most}までです。分けて作り、組み立て（compose）でつなぐか、数を減らしてください")
            t, k = out[plain[0]]                            # 先の物から、仕上げを外す
            out[plain[0]] = t, {a: b for a, b in k.items() if a not in ("grade", "nature", "count")}
            main = main[1:]
            continue
        t, k = out[pick]
        out[pick] = t, k | dict(grade=order[order.index(k["grade"])-1])
    return out


def build(text, grade=None):
    out = _budget(rows(text, grade))
    wide = max(abs(k["at"][0])+1.6*k.get("size", 1.) for _, k in out)
    tall = max(3.2*k.get("size", 1.) for _, k in out)
    h = recipes.r4(max(3.6, 2*wide, tall*1.25, recipes.tall(out)))
    return recipes.new(out, height=h, target=[0, 0, recipes.r4(min(h*.36, h/2-.25))])
