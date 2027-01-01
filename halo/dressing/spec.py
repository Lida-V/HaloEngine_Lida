# Copyright (c) 2026 Lida
"""作品の dressing.json を読む。長さは m（_mm と書いた物は mm）、角度は度。座標は骨格の座標（正面 +X・左 +Y・上 +Z）

  name      服の名前
  layers    計算で動かす布の部品（下の段から）。最後に硬い板の部品
  sew       [上の縁を縫う布, 縫い付ける相手]
  band      腰に掛かる布。上の縁に伸びにくい帯が付く
  top       帯に留める点の、いちばん低い高さ
  fabric    material（solver.FABRICS の名前）・density kg/m²・friction
  plate     形の変わらない板：part（部品）・names（左, 右, 後ろ）・border（後ろの板の幅を決める縁取り）・thick_mm・material・density・friction
  opening   開き口：angle（真正面から左へ）・gap_mm・low {布: 切り口の下の端の高さ}・hooks（ホックの数）
  decor     布に載る飾り
  cut       開き口で左右に分けて動かす部品
  over      開き口の外側にかぶる飾り（左半分は、開き口の脇の側に付く）
  stiff     形を変えずに動く飾り（1つ目が本体、残りはその縁）と、その下にある部品
  plated    板に載る部品
  body      体の殻に入れる部品（肌と、体に沿う服）
  leave     人物を描くときに外す部品の、名前の始まり
  neck      これより上は作品の肌、下は中に着る服の肌を使う高さ
  hands     waist（引き上げた時の左手の位置）・down（外して押し下げる先）・lean（その時のおじぎの角度）
  under     作品の動画・ゲームで、服の下にはく物：inner（下の inner の名前）・parts（使う部品）・hide（代わりに隠す、作品の部品）
  inner     中に着る服 {名前: {glb, parts}}（人物 GLB。無くてもよい）
  wardrobe  全身の着替え（手袋・胴着。無くてもよい）：
    glove   part（手袋）・cuff（袖口）・ends（計算に使う範囲。T字の左腕の 左右 の位置、上の縁と手首の側）・pinch（右手でつまむ所）・soft（布に沿って動く部品）・hard（1枚ずつ形を保つ部品）
    bodice  part（胴着）・follow（一緒に外す部品。part も含む）・bits {飾りの部品: かたまりのこの割合より多くが硬い所なら、硬い所に付ける}・cloth（[高さ, 前の真ん中から布の続く角度] の並び。ここから外は硬い殻）・hold（布をつまむ所）・front（外すときに手を置く所。どちらも左手）
    lower   胴着の場面で隠す、腰から下の服
    inner・lining・cord（無地のインナー・胴着の裏地・ひもの色）・hem（インナーの裾の高さ）"""
import json
from pathlib import Path
from types import SimpleNamespace
from .solver import FABRICS
NEED = ("name", "layers", "sew", "band", "top", "fabric", "plate", "opening", "decor", "cut", "over", "stiff", "plated", "body", "leave", "neck", "hands")


def read(folder):
    f = Path(folder) / "dressing.json"
    if not f.is_file(): raise ValueError(f"{f} がありません。書き方は docs/着脱.md です")
    J = json.loads(f.read_text("utf8")); lost, more = set(NEED) - set(J), set(J) - set(NEED) - {"inner", "under", "wardrobe"}
    if lost: raise ValueError(f"{f.name} に {'・'.join(sorted(lost))} がありません")
    if more: raise ValueError(f"{f.name} の {'・'.join(sorted(more))} は知らない項目です")
    c = SimpleNamespace(**{"inner": {}, "under": None, "wardrobe": None, **J}); L = set(c.layers)
    for k, v in {"sew": {x for p in c.sew for x in p}, "band": {c.band}, "opening.low": set(c.opening["low"]), "plate.part": {c.plate["part"]}}.items():
        if v - L: raise ValueError(f"{f.name} の {k} の {'・'.join(sorted(v - L))} が、layers にありません")
    if c.layers[-1] != c.plate["part"]: raise ValueError(f"{f.name} の layers の最後は、硬い板の部品（{c.plate['part']}）にします")
    if c.band not in c.opening["low"]: raise ValueError(f"{f.name} の opening.low に、腰に掛かる布 {c.band} を書きます")
    if len(c.plate["names"]) != 3: raise ValueError(f"{f.name} の plate.names は、左・右・後ろの3つです")
    if int(c.opening["hooks"]) < 2: raise ValueError(f"{f.name} の opening.hooks は 2 以上です")
    for m in (c.fabric["material"], c.plate["material"]):
        if m not in FABRICS: raise ValueError(f"素材 {m} はありません。使えるのは {'・'.join(FABRICS)}")
    if {"waist", "down", "lean"} - set(c.hands): raise ValueError(f"{f.name} の hands には waist・down・lean が要ります")
    if c.under and (set(c.under) != {"inner", "parts", "hide"} or c.under["inner"] not in c.inner): raise ValueError(f"{f.name} の under は {{inner（{'・'.join(c.inner)} のどれか）, parts, hide}} です")
    if c.wardrobe is not None: _wardrobe(c.wardrobe, f.name)
    c.soft = c.layers[:-1]; c.show = c.layers + c.decor; c.source = J; return c


W_NEED = dict(wardrobe={"glove", "bodice", "lower", "inner", "lining", "cord", "hem"}, glove={"part", "cuff", "ends", "pinch", "soft", "hard"}, bodice={"part", "follow", "bits", "cloth", "hold", "front"})


def _wardrobe(w, name):
    for k, q in (("wardrobe", w), ("glove", w.get("glove")), ("bodice", w.get("bodice"))):
        if not isinstance(q, dict) or set(q) != W_NEED[k]: raise ValueError(f"{name} の {k} に要る項目は {'・'.join(sorted(W_NEED[k]))} です")
    g, b = w["glove"], w["bodice"]
    if {g["part"], g["cuff"]} - set(g["soft"]): raise ValueError(f"{name} の glove.soft に、{g['part']} と {g['cuff']} を入れます")
    if b["part"] not in b["follow"] or set(b["bits"]) - set(b["follow"]): raise ValueError(f"{name} の bodice.follow に、胴着の本体と bits の部品を入れます")
    z = [x[0] for x in b["cloth"]]
    if len(z) < 2 or z != sorted(set(z)): raise ValueError(f"{name} の bodice.cloth は、[高さ, 角度] を低い方から2つ以上並べます")


def parts(c):
    """人物から読む部品"""
    return list(dict.fromkeys(c.show + c.body + [c.plate["border"], "Face.Skin"]))
