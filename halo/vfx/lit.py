# Copyright (c) 2026 Lida
"""編集机の平面の絵に、周りを照らす光・後ろの歪み・粒の影を出す。

透過シートと同じ向き・大きさの平行投影で、試し置きの床・柱・玉ごと専用エンジンで描く。
作るのも使うのも、編集机の裏の1本のスレッドだけ（描画の装置はスレッドをまたいで使えない）"""
import numpy as np
from . import setting
from .scene import Clip
from .sim import play_time


class Lit:
    def __init__(self):
        self.R = self.clip = self.sim = self.scale = None

    def draw(self, sim, t, size, clay=False, white=False):
        from ..core.render import Renderer, orbit, ortho
        from ..spec import normalize
        if self.R is None:
            self.R = Renderer()
            spec = normalize({})
            self.sky, self.look = spec["world"]["sky"], dict(spec["look"], outline_mm=0, contact=0, bounce=0, bloom=.34, vignette=0)
        d = sim.design
        if self.sim is not sim:
            self.clip, self.sim = Clip(d), sim
        if self.scale != d["height"]/3:
            self.R.clear()
            self.scale = d["height"]/3
            k = self.scale
            # 玉は効果に重ならない左右の端へ置く。床は画面の下まで続ける
            parts = [setting.floor(12*k, 24), *setting.props(k)[1:3],
                     setting.ball("試し玉1", np.array([-1.24, -.5, .2])*k, .2*k, (.62, .58, .55)),
                     setting.ball("試し玉2", np.array([1.22, -.3, .24])*k, .24*k, (.55, .58, .62))]
            for p in parts:
                self.R.add(p)
        back = "#f5f5f5" if white else "#0a0e1e"
        target, w, h = np.array(d["target"], float), size[0], size[1]
        view = orbit(target, d["yaw"], d["pitch"], 6*d["height"])[1]
        # 平行投影の奥行きは、作品の大きさの12倍まで
        proj = ortho(d["height"], w/h, .1, 12*d["height"])
        return self.R.frame(view, proj, dict(self.sky, clouds=0, stars=0, top=back, horizon=back),
                            dict(self.look, preset="clay" if clay else "toon"), (w, h), ss=2, time=t,
                            focus=target, radius=d["height"]/2, vfx=self.clip.sample(t, np.zeros(3), 1.)).copy()
