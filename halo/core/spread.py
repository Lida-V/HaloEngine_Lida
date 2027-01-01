"""コマごと・部品ごとの計算を並べる。制作の道具と、書き出したアプリの両方で使う"""
from concurrent.futures import ThreadPoolExecutor
import os

WORKERS = min(6,max(1,(os.cpu_count() or 2)//4))


def spread(fn,items):
    """コマごとの計算を並べる。順番と結果は1つずつ計算したときと同じ"""
    items = list(items)
    if WORKERS<2 or len(items)<4:
        return [fn(x) for x in items]
    with ThreadPoolExecutor(WORKERS) as pool:
        return list(pool.map(fn,items))
