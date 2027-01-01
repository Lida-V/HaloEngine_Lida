# ガイドワイヤー → 髪の房

並べたワイヤーを房ごとに包み、閉じた四角面の髪にする。中・小の束は道具が補う。外部の3Dソフトは使わない。

## 使い方

```
python -m halo.strand.view 髪.json                 確認画面（http://127.0.0.1:8791）。保存すると作り直す
python -m halo.strand.view 髪.json --out 図.png    正面・斜め45度・真横・俯瞰 × トゥーン・無地・網目
python tests/strand_check.py                       検査
python tests/strand_views.py                       品質基準書の撮り方（7方向・光の掃引）
python tests/strand_check.py 0 20                  設定と点を散らした検査（番号の範囲。並べて回せる）
```

画面の赤い線は、JSON に書いたワイヤー。書きかけで読めないときは、理由を出して前の図を残す。頭の後ろの面は見るための仮の下地で、房には入らない。

```python
from halo.strand import load, build, to_part, Head
st = build(load("髪.json"), Head.of(base))    # st.locks：房の一覧
base.add(to_part(st))                         # Part（UV・色・重みつき）
```

見本は `sample_front7.json`（ワイヤー 7 本・房 5 つ）。

## JSON

点は骨格の座標（正面 +X・左 +Y・上 +Z・m）で、根元 → 毛先の順。

| 場所 | 項目 | 内容 |
|---|---|---|
| wires | id・group | 名前と、入る房 |
| | points | 通る点 `[x,y,z]` を 2 点以上 |
| | radius | 半幅 m。数 1 つ、または点ごとの並び |
| groups | id | 房の名前。**書いた順の隣どうし**の間へ中の束を補う |
| | level | `large`（輪郭。補う束の元）・`mid`・`small`。自分で描いた中・小には、さらに補わない |
| | order | 重なりの順。大きいほど外 |
| | chain | 揺れの骨の名前（省ける） |
| | fill | false なら、この房のまわりへ補わない |
| groups・settings | flat tip root clump wrap edge groove twist tilt jitter | 平たさ・毛先の細さ・根元の幅・集まり具合・頭の丸みへの沿い・ふちの薄さ・溝・ねじれ・傾き・ばらつき。settings は全体、groups はその房だけ |
| settings | scale rings sides | 太さの倍率、長さと断面の分割数 |
| | gap root_free layer | 頭との間、根元で頭へ入ってよい長さ、順 1 つの浮き |
| | mid mid_length max_gap small small_width stray | 補う束の数・長さ・幅、房の外へ出てよい距離 |
| 一番上 | seed・color | 乱数の種、根元と毛先の色 |

範囲と既定値は `wire.py` の `SHAPE`・`SETTINGS`。知らない項目や範囲の外は、場所を示して止まる。

ワイヤーが複数の房は、分割数が少ないと薄い断面の表と裏が触れるため、断面を 8＋4×本数 以上にする。ねじれが大きいときは、長さの分割も増やす。毛先は 1 点へ集まるので、2 本組の毛先は 2 本の間に来る。

## 作り方の決まり

- 断面の向きは根元で決め、順に引き継ぐ。`twist` だけがねじれを足す
- 断面は、横の位置ごとに「上の高さ・下の高さ」を決める。表と裏は入れ替わらない
- 曲がりがきつい所は、輪どうしが重ならない幅まで細くする
- 頭と重なる輪は、断面の形を変えずに輪ごと動かす。量は前後の輪へなだらかに広げる
- 乱数は房の名前ごとに独立。1 本動かして変わるのは、その房と、その房につながる中・小の束だけ
- UV は房ごとに 1 列で、根元が上・毛先が下。実寸の比を保つ。継ぎ目の点は `Part.weld` でつながる

## Kanzashi のワイヤーとの対応

Kanzashi はベジェ曲線の集まり（`LS_Wires_<髪>`）で、曲線 1 本が毛束 1 つ。

| この JSON | Kanzashi | 違い |
|---|---|---|
| wires[].points | 曲線の制御点の位置 | 座標は x＝−Y、y＝X、z＝Z（正面 −Y の場合）。物体の行列を掛け、素体の大きさに合わせる。曲線の補間が違うので、点の間は少しずれる |
| wires[].radius | 制御点の半径 m | Kanzashi は断面の周 ÷ 2π。こちらは半幅なので、平たい房では広めに直す |
| wires[].id | 曲線の番号・`lw_id` | |
| groups | `lw_groups` | Kanzashi では 1 本が 1 房。まとまりは近い根元と枝分かれ。1 本 1 房で読めば形が保てる |
| 小の束の親 | `lw_parent` | JSON には書かない（補う束は名前で親を示す） |
| 平たさ・毛先・順・階層 | なし | 読むときは既定値 |

変換はまだ作っていない。

## 髪型の自動生成との境目

この道具は、ガイドワイヤーの読み込み・編集と、ワイヤーから房にする所まで。髪型を自動で組む機能は持たない（`halo/make/` の担当）。

渡す形は、線 1 本ごとの辞書：`path (n,3)`・`width`（全幅 m）・`thick`（全体の厚み m）・`up (n,3)`（外向き）・`name`（束の名前）。

```python
from halo.strand.lines import export, build_lines
lines = export(st)                 # ワイヤー → 線の一覧
st2 = build_lines(lines, head)     # 線の一覧 → 房（1 本 1 房、束は補わない）
```

`build.as_hair(房)` は、`hair.py` が房ごとに持つ辞書（V F t x chain path cut tone）と同じ形を返す。`finish()` に通す試験はまだ。

`tuft()` との比べは `python tests/strand_versus.py`。`tuft()` の `thick` は断面の上側の高さなので、全体の厚み ÷ 1.55 を渡してそろえている。

## 限界

- 幅より急な曲がり（半径 5〜9 mm に幅 10〜40 mm など）では、細くしても表と裏が触れることがある。`check.report()` で見つかる
- 離れた所どうしが触れる輪（自分に巻き付く線）は直さない
