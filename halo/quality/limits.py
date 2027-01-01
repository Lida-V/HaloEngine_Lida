# Copyright (c) 2026 Lida
"""検査の数値。基準書で【仮】の物と、このツールで決めた物。check(limits={名前: 値}) で変えられる。知らない名前は止める。"""
DEFAULT = dict(
    # 基準書で【仮】の数値
    side=1e-4,                       # M04 左右の位置の差（身長に対する割合）
    size=2.,                         # Q04 隣の面との面積比（図に印を付けるだけで、合否には使わない）
    area90=.80, area_max=.70,        # M22・M23 断面積（元の形との比）
    stretch90=1.6,                   # M24 肘・膝・指の中と先の、辺の伸び（倍、99.5%の値）
    stretch_ball=2.,                 # M24 肩・股・指の付け根
    stretch_look=2.5,                # M24 最大がこれを超えたら、合格の値でも目で確認
    reach=4.,                        # M24 測る範囲（関節の中心から、太さの半径の何倍まで）
    angles={},                       # 5.4 検査する角度。{"肘を曲げる": [45, 90, 120, 145]} のように替えたい動きだけ書く
    steps=(.25, .5, .75, 1.),        # 4.3 表情の途中の割合（組み合わせ E01〜E05）
    fov=18.,                         # 8 図の縦の画角（度）
    # このツールで決めた数値
    single_steps=(.5, 1.),           # E00 単位の形の途中の割合
    uv=.001,                         # X02 UV の重なり（使っている画素に対する割合）
    tear=3., tear_mm=5.,             # X07 伸びすぎ（倍 と mm の両方を超えた辺）
    gap_mm=.05,                      # X07 切れ目の開き
    sway_bones=(),                   # M21 動きの物理で揺れる骨（素体の chains から自動で入る）
    skip_keys=(),                    # 単位の形として試さない表情の名前の頭（姿勢や角度の補正用のキー）
)


def merge(given=None):
    bad = set(given or {}) - set(DEFAULT)
    if bad: raise ValueError(f"limits: 知らない名前 {', '.join(sorted(bad))}。使えるのは {', '.join(DEFAULT)}")
    return DEFAULT | dict(given or {})
