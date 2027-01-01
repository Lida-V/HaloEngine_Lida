# Copyright (c) 2026 Lida
"""短編を通しで作る。場面ごとに Motion Studio で計算・直接編集・補正・検査・保存を行い、保存した設計から作り直して一致を確かめ、
つなぎと字幕を入れた1本の動画と、手直し・待ち時間・残りをまとめた報告を出す。

  python -m halo short projects/shorts/会話.json --check                    書き方と、場面ごとの設計だけを確かめる（数秒）
  python -m halo short projects/shorts/会話.json --out 新規フォルダ          作る
  python -m halo short projects/shorts/会話.json --out 新規 --actor 名前     人物を全場面で替えて作る（projects の中の作品名）
  python -m halo short projects/shorts/会話.json --out 前のフォルダ --resume 変えた場面だけ作り直す
  python -m halo short 報告A --compare 報告B                               2回の結果を場面ごとに並べる

指示の書き方は plan.py の先頭。
"""


def register(add):
    from .run import command
    x = add("short", command, "場面をつないだ短編を、計算・補正・保存・作り直しの照合・動画まで通しで作る", False)
    x.add_argument("instruction", help="短編の指示 JSON。--compare のときは前の結果のフォルダ")
    x.add_argument("--out", help="結果のフォルダ")
    x.add_argument("--actor", help="全場面の人物を替える。projects の中の作品名か、素体の名前（base:名前）")
    x.add_argument("--check", action="store_true", help="場面を解かず、書き方と設計だけを確かめる")
    x.add_argument("--resume", action="store_true", help="--out の中の、入力が同じ場面を使い回す")
    x.add_argument("--only", nargs="+", help="この名前の場面だけを作る（1本へのつなぎはしない）")
    x.add_argument("--jobs", type=int, default=3, help="同時に作る場面の数（既定3）")
    x.add_argument("--no-video", action="store_true", help="動画を作らず、計算と検査だけ")
    x.add_argument("--no-again", action="store_true", help="保存した設計からの作り直しを省く（報告には未測定と書く）")
    x.add_argument("--compare", help="もう1つの結果のフォルダ")
