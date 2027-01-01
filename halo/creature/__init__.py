# Copyright (c) 2026 Lida
"""MP08 人型に限らない身体の構造（節・関節・支持・筋腱）の定義と、支え・荷重・関節の力の推定。

定義の書き方は spec.py の先頭、見本は samples/。人型の計算（halo.move.body）とは別で、互いに影響しない。
値は制作上の推定で、実在の動物の計測・医療の判断には使わない。
"""
from .command import register  # noqa: F401
from .spec import CreatureError, read, validate  # noqa: F401
