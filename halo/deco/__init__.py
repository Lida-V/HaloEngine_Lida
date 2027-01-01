# Copyright (c) 2026 Lida
"""飾り：翼・羽飾り・冠・宝石・鎖・花・板。作品の deco.json に全部を文字で持つ。設計は docs/装飾ツール設計.md。

    from halo import deco
    q = deco.load("projects/<名前>")            読む（誤りは、どこが・なぜを返して止まる）
    deco.wear(base, "projects/<名前>")          人物 base（Base）へ部品と骨を足す → 部品の名前
    deco.parts(q["飾り"][0])                    人物なしで部品だけ作る → [Part]
命令  python -m halo deco projects/<名前> --list ／ --see whole3 ／ --do '{…}'（書き方は ops.py）／ --undo 1 ／ --check ／ --see body8 --worn --mode gray（人物に付けて）
物    python -m halo deco assets/models/彫りの剣.json --list ／ --only 鍔の葉 ／ --do '{…}' ／ --check（人物のいない物に載せる彫り飾り。carve.py・prop.py）"""
from .data import load, save, validate
from .make import parts, wear
