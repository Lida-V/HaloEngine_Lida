# Copyright (c) 2027 Lida
"""映像の秒で指定する演出。元の体温と水分収支は書き換えない。"""
from dataclasses import dataclass, asdict, replace
import numpy as np
from . import PARTS


@dataclass(frozen=True)
class Art:
    amount: float = 1.
    minimum: float = 0.
    flow: float = 1.
    shine: float = 1.
    lens: float = 1.
    gain: float = 1.65
    style: float = .22

    def __post_init__(self):
        for (key,x),hi in zip(asdict(self).items(),[4,1,3,3,2,5,1],strict=True):
            if type(x) not in (float,int) or not 0<=x<=hi:
                raise ValueError(f"{key} は0〜{hi}")


class Track:
    def __init__(self,regions=None,keys=(),**kwargs):
        regions = regions or {}
        if set(regions)-set(PARTS):
            raise ValueError("部位名は regions.csv の region を使用してください")
        self.factor = np.array([regions.get(name,1) for name in PARTS],float)
        if not ((0<=self.factor)&(self.factor<=4)).all():
            raise ValueError("部位倍率は0〜4")
        self.times = [0.]
        self.points = [Art(**kwargs)]
        for item in keys:
            row = dict(item)
            t = float(row.pop("time"))
            if not np.isfinite(t) or t<=self.times[-1]:
                raise ValueError("演出キーは0秒より後、時刻順にしてください")
            self.times.append(t)
            self.points.append(replace(self.points[-1],**row))

    def evaluate(self,t,wet):
        a = Art(**{k:float(np.interp(t,self.times,[getattr(p,k) for p in self.points]))
                   for k in vars(self.points[0])})
        strength = np.maximum(np.asarray(wet)*a.amount,a.minimum)
        return a,np.clip(strength*self.factor,0,1)
