"""紋織りPBR材質のための織り組織（意匠図）の生成と浮き長さの計測。

格子は ``grid[y][x]`` で参照する。行 y が横糸、列 x が縦糸を表し、
True は縦糸が表、False は横糸が表に出ていることを示す。
格子は上下左右に反復して貼る前提で、端と反対側の端はつながっている。
値は糸の本数単位であり、長さ（m）への換算は呼び出し側が糸の間隔を掛けて行う。
"""

__all__ = ["draft", "floats"]

MIN_COUNT = 2
MAX_COUNT = 512

# 組織ごとの (一行目の一周期, 一行進むごとに右へずらす本数)
_WEAVES = {
    # 平織: 縦糸と横糸が一本ずつ交互に表へ出る
    "plain": ((True, False), 1),
    # 2/2 綾: 二本ずつ交互、一行ごとに一本ずれて斜めの畝を作る
    "twill": ((True, True, False, False), 1),
    # 5枚朱子（縦朱子）: 縦糸が四本表・一本裏、飛び数2で裏の点を散らす
    "satin": ((False, True, True, True, True), 2),
}


def draft(style, count):
    """織り組織を count × count の bool 二次元リストで返す。

    style: "plain"（平織）、"twill"（2/2 綾）、"satin"（5枚縦朱子、飛び数2）。
    count: 一辺の糸本数。2〜512 の整数で、周期（順に 2, 4, 5）の倍数。
    各行は独立したリストなので、返り値を書き換えても他の行に影響しない。
    条件に合わない入力は ValueError とする。
    """
    if not isinstance(style, str) or style not in _WEAVES:
        raise ValueError("style は plain, twill, satin のいずれかにしてください")
    # bool は int の派生型なので明示的に除外する
    if isinstance(count, bool) or not isinstance(count, int):
        raise ValueError("count は整数にしてください")
    if not MIN_COUNT <= count <= MAX_COUNT:
        raise ValueError("count は 2 以上 512 以下にしてください")
    base, step = _WEAVES[style]
    period = len(base)
    if count % period:
        raise ValueError(f"{style} の count は {period} の倍数にしてください")
    return [
        [base[(x - step * y) % period] for x in range(count)]
        for y in range(count)
    ]


def _check_grid(grid):
    """長方形かつ非空の bool 二次元リストであることを確かめる。"""
    if not isinstance(grid, list) or not grid:
        raise ValueError("grid は空でない二次元リストにしてください")
    for row in grid:
        if not isinstance(row, list) or not row:
            raise ValueError("grid の各行は空でないリストにしてください")
        if len(row) != len(grid[0]):
            raise ValueError("grid の各行は同じ長さにしてください")
        if not all(isinstance(cell, bool) for cell in row):
            raise ValueError("grid の要素は bool にしてください")


def _longest_run(cells, target):
    """環状の並び cells で target が連続する最長の長さを返す（一周が上限）。"""
    best = 0
    run = 0
    head = None  # 先頭から続く区間の長さ。途切れるまでは None
    for cell in cells:
        if cell is target:
            run += 1
            continue
        if head is None:
            head = run
        best = max(best, run)
        run = 0
    if head is None:
        return run  # 一度も途切れない場合は一周分
    # 末尾の区間は先頭の区間へつながる
    return max(best, run + head)


def floats(grid):
    """最長の浮きを整数の組 (warp, weft) で返す。

    warp は True が縦（列方向）に、weft は False が横（行方向）に連続する最長の
    本数。端は反対側の端へつなげて数え、一周（warp は行数、weft は列数）を
    上限とする。該当する要素がなければ 0。grid は変更しない。
    計算時間は要素数に比例する。条件に合わない入力は ValueError とする。
    """
    _check_grid(grid)
    warp = max(_longest_run(column, True) for column in zip(*grid))
    weft = max(_longest_run(row, False) for row in grid)
    return warp, weft
