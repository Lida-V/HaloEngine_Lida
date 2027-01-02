"""Reuse the authored wing rig at fixed play ticks, relative to the moving chest."""
import numpy as np


class WingPose:
    def __init__(self, rig, spec, span):
        from ..deco import spread, tip
        self.rig, self.spec, self.span = rig, spec, span
        names = spread.joints(spec)["names"]
        self.indices = []
        self.parents = []
        for side,_ in tip.sides(spec):
            bones = [rig.i[f"{n}.{side}"] for n in names]
            bones.extend(rig.i[k] for j in tip.which(spec)
                         if (k := f"QuillTip{j+1}.{side}") in rig.i)
            self.indices.extend(bones)
            self.parents.extend([rig.p[bones[0]]] * len(bones))
        self.indices = np.array(self.indices)
        self.parents = np.array(self.parents)
        # Each reversal stays on a grid starting at one of the two endpoints.
        step = 4 / 120
        delta = np.arange(0., span-.22, step)
        radii = np.unique(np.round(np.r_[.22+delta, span-delta, .22, span], 10))
        self.lookup = {r:i for i,r in enumerate(radii)}
        n = len(radii)
        d = np.broadcast_to(np.eye(3), (len(rig.names), n, 3, 3)).copy()
        p = np.zeros(d.shape[:-1])
        spread.apply(rig, d, p, spec, self.amount(radii))
        self.d = np.ascontiguousarray(d[self.indices].swapaxes(0,1))
        self.p = np.ascontiguousarray(p[self.indices].swapaxes(0,1))

    def amount(self, radius):
        return np.clip(2*(radius-.22)/(self.span-.22)-1, -1., 1.)

    def apply(self, d, p, radius):
        k = self.lookup.get(round(float(radius),10))
        if k is None:
            from ..deco import spread
            spread.apply(self.rig, d[:,None], p[:,None], self.spec, self.amount(radius))
            return
        rot = d[self.parents]
        d[self.indices] = rot @ self.d[k]
        p[self.indices] = p[self.parents] + (rot @ self.p[k,...,None])[...,0]
