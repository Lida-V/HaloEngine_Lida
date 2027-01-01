# Copyright (c) 2026 Lida
"""拍に合わせるダンス。カットの motion に書く。

    {"type": "dance",
     "beats": {"bpm": 116, "count": 16, "first": 0.8},      拍の時刻（beats.py）
     "steps": ["R side", "L close", …],                      1拍ごとの足の運び（steps.py）。拍数は steps の数の倍数
     "poses": {"4": "open", "6": "groove", "8": {…}},        その拍に着く決めの姿勢（poses.py）。次に書いた拍まで続く
     "offsets": {"8": 0.06},                                 足をわざとずらす秒（遅らせると正）。姿勢は poses の late
     "loop": true, "travel": false,                          くり返す。travel は1周ごとに進み続ける
     "size": 1, "bounce": 1, "sway": 1, "arms": 1,           歩幅・沈み・腰と胸の揺れ・休む腕の振りの倍率
     "delay": {"chest": 0.05, "head": 0.10, "arms": 0.06}}    腰から遅れる秒

拍ではなく、決まった順番の姿勢を続けて演じる「型」（太極拳24式など）は {"type": "dance", "form": …}。書き方は form.py。

既存の振り付けや撮影した動きは使わない。足の置き場と体重から重心の道筋を解き、関節の角度で書いた姿勢を重ねる。"""
from .build import Score
from .sound import track


def generate(rig,m,times,fps,scale):
    """拍の踊りか、型（"form" のある物。form.py）の全身を解く"""
    from . import build,form
    return (form if "form" in m else build).generate(rig,m,times,fps,scale)
