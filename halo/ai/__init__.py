# Copyright (c) 2026 Lida
"""AIモデルを使う追加機能。モデルは同梱せず、python -m halo models で本人が取得する。無くてもエンジンの他の機能は動く。
  store.py   一覧・取得・照合・置き場所（models.json が登録の正本）
  bricks.py  MotionBricks。直前の4コマと目標の1〜4コマから、間の動きを作る
  join.py    素材の動きどうしをつないで、1本の素材として書き出す"""
