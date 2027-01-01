# Copyright (c) 2026 Lida
"""服を縫う道具。布を1枚ずつ、ひだを1本ずつ持ち、布の上の場所で直す。設計は docs/服ツール設計.md

cloth.py  土台の面・ひだ・裾・重なり → 部品
desk.py   絵の上の位置で直す・設定画と並べて見る（python -m halo sew <作品>）
check.py  突き抜け・ひだのぶつかり・裏返りの確認"""
