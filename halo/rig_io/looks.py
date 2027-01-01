# Copyright (c) 2026 Lida
"""材質の対応表（1か所）。Halo の材質（core.geom.Material）の全項目が、VRM の MToon と FBX（UE も同じ）でどうなるか。文書は docs/人物の書き出し.md の「材質」。

  TABLE   {項目: Look(内容, VRM の扱い, MToon の項目, FBX の扱い, 補足)}
  SCENE   材質でなく、見た目の設定（look）・部品・作品の側にある物
  dropped(材質の列)   その人物で使っているのに、渡らない効果 [(内容, 材質の数)]

扱い：入る（値を写す）、焼く（画像や別の値に変えて入れる）、一部、入らない、対象外（写実か背景だけで使う）。
Material に項目が増えたら、ここにも足す（tests/rig_io_check.py の「材質」が、抜けを見つける）"""
from typing import NamedTuple


class Look(NamedTuple):
    what: str
    vrm: str
    field: str = ""
    fbx: str = "入らない"
    more: str = ""


TABLE = {
    "name": Look("名前", "入る", "name", "入る", "英数字に直す。見た目が同じ材質は1つにまとめる"),
    "color": Look("元の色", "焼く", "baseColorTexture・shadeMultiplyTexture", "焼く", "画像へ掛けて入れる"),
    "role": Look("役割（肌・布・髪・金属・光を受けない）", "焼く", "shadeColorFactor・shadingShiftFactor", "入らない", "役割ごとの影の色と境を値にする。光を受けない材質は、影の色を元の色と同じにする"),
    "texture": Look("画像", "入る", "baseColorTexture・shadeMultiplyTexture", "入る"),
    "vcol": Look("点の色", "焼く", "baseColorTexture・shadeMultiplyTexture", "焼く", "MToon も UE の自動の材質も点の色を読まないので、画像にする。明るさは 1 まで"),
    "iris": Look("瞳の2色", "焼く", "baseColorTexture", "焼く"),
    "alpha": Look("透明度", "入る", "baseColorFactor の4つ目・alphaMode BLEND", "入る"),
    "cutout": Look("画像の透明な所を抜く", "入る", "alphaMode MASK・alphaCutoff", "入る"),
    "double": Look("裏からも見える", "入る", "doubleSided", "入らない", "FBX には項目が無い。UE では材質の Two Sided を入れる"),
    "emit": Look("自分で光る", "入る", "emissiveFactor", "入る", "明るさは 1 まで"),
    "shade": Look("影の色", "入る", "shadeColorFactor"),
    "ink": Look("輪郭線の太さ", "一部", "outlineWidthMode・outlineWidthFactor", "入らない", "点ごとの太さは「線あり・なし」の2段になる。寄っても細くならないので、0.55 倍で入れる"),
    "ink_color": Look("輪郭線の色", "入る", "outlineColorFactor", "入らない", "0.04 刻みにそろえる"),
    "sphere": Look("顔の丸い陰影", "入らない", "", "入らない", "面の向き（NORMAL）は、エンジンが整えた物を入れる"),
    "gloss": Look("つや", "入らない", "（matcapTexture で近づけられる。未対応）"),
    "rim": Look("縁の光", "入らない", "（parametricRimColorFactor で近づけられる。未対応）", "入らない", "エンジンは光の側だけを明るくする"),
    "noise": Look("色むら", "入らない"),
    "receive": Look("落ち影を受ける割合", "入らない", "", "入らない", "MToon に項目が無い。表示するソフトの影の設定で決まる"),
    "shadow": Look("影を落とすか", "入らない", "", "入らない", "glTF に項目が無い"),
    "visible": Look("影だけを落とす面", "入らない", "", "入らない", "書き出さない"),
    "behind": Look("裏地を奥へずらす", "入らない"),
    "world": Look("背景の物", "対象外", "", "対象外"),
    "rough": Look("粗さ", "対象外", "roughnessFactor は 0.9 で固定", "入る", "MToon は使わない。MToon を読めないソフトのための値"),
    "metal": Look("金属", "対象外", "metallicFactor は 0 で固定", "入る"),
    "fuzz": Look("布の毛羽", "対象外", "", "対象外"), "through": Look("光の透け", "対象外", "", "対象外"), "relief": Look("細かい凹凸", "対象外", "", "対象外"), "normal": Look("法線の画像", "対象外", "（normalTexture がある。未対応）", "対象外"),
    "both": Look("裏も同じ向きで塗る", "対象外", "", "対象外"), "orm": Look("陰・粗さ・金属の画像", "対象外", "", "対象外"), "solid": Look("写実の立体材質", "対象外", "", "対象外")}
SCENE = {
    "look.shade_depth": Look("影の濃さ", "焼く", "shadeColorFactor"), "look.shade_soft": Look("影の境のぼかし", "入る", "shadingToonyFactor（1 − ぼかし）"), "look.outline_mm": Look("輪郭線の太さ mm", "入る", "outlineWidthFactor"),
    "look.bloom・saturation": Look("光のにじみ・彩度", "入らない", "", "入らない", "表示するソフトの画面の効果で足す"), "look.face_shadow・contact・bounce": Look("髪が顔へ落とす影・接した所の陰・照り返し", "入らない"),
    "luster.json": Look("つやの塗り（輪・縁の光・マットキャップ）", "入らない", "（matcapTexture で近づけられる。未対応）"), "Part.ridge": Look("鼻筋などの線を奥へずらす", "入らない", "", "入らない", "斜めから見た鼻筋に線が出ることがある"),
    "カメラの向きごとの形の補正（AFXF_*）": Look("斜め・真横の顔と前髪の形", "入らない")}


def markdown():
    """文書に載せる表（docs/人物の書き出し.md の「材質」と同じ文字。違うと試験「材質」が知らせる）"""
    o = ["| 物 | VRM | MToon・glTF の項目 | FBX・UE | 補足 |", "|---|---|---|---|---|"]
    for k, q in (*TABLE.items(), *SCENE.items()):
        if q.vrm == q.fbx == "対象外": continue
        o.append(f"| {q.what}（`{k}`） | {q.vrm} | {q.field.replace('・', ' ') or '—'} | {q.fbx} | {q.more} |".replace("  ", " "))
    return "\n".join(o)


def dropped(mats):
    """使っているのに渡らない効果 [(内容, 材質の数)]。役割ごとの既定の値（core.render の GLOSS・RIM）も数える"""
    from ..core.render import GLOSS, RIM
    use = {"sphere": lambda m: m.sphere, "gloss": lambda m: m.gloss or GLOSS.get(m.role, 0), "rim": lambda m: RIM.get(m.role, 0) if m.rim is None else m.rim, "noise": lambda m: m.noise, "behind": lambda m: m.behind}
    return [(TABLE[k].what, n) for k, f in use.items() if (n := sum(bool(f(m)) for m in mats))]
