# Copyright (c) 2027 Lida
"""映像の破砕。出力fpsから独立した120 Hzの状態を0.2秒単位で保存する。"""
import numpy as np

from ..core import film_bake
from . import fracture

STEPS = 24
COUNTS = ("contacts", "secondary", "unsupported", "substeps")


def prepare(structure, plan):
    policy = getattr(plan, "sim_plan", None) or {}
    stats = policy.get("film_cache", {})
    if policy.get("purpose") != "film" or not stats.get("reuse_physics_bake"):
        return None
    try:
        # 原点は描画の最後に加える。衝突用の床と衝撃はすべて構造物の局所座標。
        version = film_bake.signature("fracture", structure.q,
                                      [__file__, fracture.__file__, fracture.library()._name])
    except (AttributeError, OSError, RuntimeError):
        return None
    return Playback(structure, version, stats) if version else None


def restore(s, block, i, frame):
    state, broken, damage, counts = block
    s.a[:] = state[i]
    s.broken[:] = broken[i]
    s.damage[:] = damage[i]
    for name, value in zip(COUNTS, counts[i]):
        setattr(s, name, int(value))
    s.frame = frame


class Playback:
    def __init__(self, structure, version, stats):
        self.s, self.version, self.stats = structure, version, stats
        self.last = round(fracture.HZ * structure.q["duration"])
        # 支えを失った積み方は、打撃がなくても最初から落下する。
        self.still = 0 if structure.broken.any() else min(structure.hits, default=self.last)
        self.start, self.block = None, None

    def count(self, name):
        self.stats[name] = self.stats.get(name, 0) + 1

    def address(self, start):
        s = self.s
        n = min(STEPS, self.last - start)
        layout = [((n, *s.a.shape), "f8"), ((n, s.n), "?"),
                  ((n, s.n), "f8"), ((n, len(COUNTS)), "i8")]
        return film_bake.key(self.version, start, layout), layout

    def position(self, start):
        # 前の区間の最後を復元できれば、途中からでも接触や二次破断を続けられる。
        s = self.s
        if s.frame == start:
            return
        if start:
            prev = start - STEPS
            if self.start == prev:
                restore(s, self.block, -1, start)
                return
            block = film_bake.load(*self.address(prev))
            if block is not None:
                restore(s, block, -1, start)
                self.count("fracture_resumes")
                return
        s.seek(start / fracture.HZ)

    def seek(self, seconds):
        s = self.s
        frame = round(fracture.HZ * max(0, min(seconds, s.q["duration"])))
        if frame == s.frame:
            return
        if frame <= self.still:
            if s.frame > self.still:
                s.reset()
            s.frame = frame
            return
        # 区間は (start, start+24]。最初の衝撃も元の advance と同じ順序で適用する。
        start = (frame - 1) // STEPS * STEPS
        if start != self.start:
            key, layout = self.address(start)
            if not key:
                s.seek(seconds)
                return
            block = film_bake.load(key, layout)
            if block is None:
                try:
                    block = [np.empty(shape, dtype) for shape, dtype in layout]
                except MemoryError:
                    s.seek(seconds)
                    return
                self.position(start)
                state, broken, damage, counts = block
                for i in range(len(state)):
                    s.advance()
                    state[i], broken[i], damage[i] = s.a, s.broken, s.damage
                    counts[i] = [getattr(s, name) for name in COUNTS]
                film_bake.save(key, block)
                self.count("fracture_misses")
            else:
                self.count("fracture_disk_hits")
            self.start, self.block = start, block
        restore(s, self.block, frame - start - 1, frame)
