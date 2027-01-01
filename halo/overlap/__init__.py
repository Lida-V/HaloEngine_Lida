# Copyright (c) 2026 Lida
"""布の重なりを計算で解く。使い方は docs/布の重なり.md、命令は python -m halo overlap <作品>。

  spec    作品の overlap.json（どの布を動かすか・よける相手・硬い飾り・載る飾り・内外の順）
  sheet   表示用の部品（表・裏・縁、面を減らした物）⇔ 計算用の1枚の布
  rest    立ち姿の重なりをほどく
  person  保存した人物と動きを読む
  limb    布が挟まれないよう、腕などを体から離す
  hard    硬い飾りを、形を保って動かし、1枚ずつ曲げてよける
  scene   動き → 計算の場面（目標の動き・体・留めた所）
  solver  GPU の計算（engine/overlap.hlsl・halo_overlap.dll。Windows だけ）
  show    計算した布 → 表示用の布
  check   今と計算後を同じ数え方で比べる
  view    並べた図と動画
  cmd     命令の段取り

体や布の名前・数値は、作品の設定に書く。ここには書かない"""


def register(x):
    x.add_argument("--group", nargs="+", metavar="組", help="overlap.json の組の名前。省くと全部"); x.add_argument("--untie", action="store_true", help="立ち姿の重なりをほどく。省くと測るだけ")
    x.add_argument("--move", nargs="+", metavar="動き", help="動きを解いて検査する（歩く・しゃがむ・蹴る・走るなど halo sew --sway の動きと、overlap.json の moves）"); x.add_argument("--motion", metavar="動き.npz", help="解いてある動き（D・P、24 fps）を使う"); x.add_argument("--every", type=int, default=6, help="検査するコマの間隔"); x.add_argument("--no-check", action="store_true", help="検査を省く（図だけ作り直すとき）")
    x.add_argument("--picture", metavar="コマ,…", help="今と計算後を並べた図"); x.add_argument("--film", action="store_true", help="今と計算後を並べた動画"); x.add_argument("--person", metavar="人物.pkl", help="保存した人物のファイル。省くと作品の物（halo notes --build）"); x.add_argument("--fresh", action="store_true", help="残した結果を使わず、始めから"); x.add_argument("--out", help="結果の置き場所")
