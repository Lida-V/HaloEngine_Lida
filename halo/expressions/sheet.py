# Copyright (c) 2026 Lida
"""表情の崩れの寄りの図。作品と同じ見た目で、崩れた表情を、崩れた所が見える向きから描く。髪は外す。直した物は、同じ表情・同じ向きの前と後を並べる。"""
import numpy as np

from ..core.render import Renderer, look_at, ortho
from ..quality.view import SKY, grid, label, save, unit, world
from .find import UNIT, toward

PX, WIDE = 400, (.045, .075)      # 1コマの大きさ、写す幅の下限・上限 m
FACING = [toward(*x) for x in ((0, 0), (25, 0), (-25, 0), (50, 0), (-50, 0), (0, 25), (0, -20))]


class Photo:
    """人物を1度だけ登録して、表情と向きを替えて描く"""
    def __init__(s, b, look="toon", hide=("Hair", "髪")):
        from .. import spec
        s.R, s.b = Renderer(), b; s.L = dict(spec.normalize({})["look"], preset=look, bloom=0.)
        for n, p in b.parts.items():
            if not any(h in n for h in hide): s.R.add(p, b.rig.i)
        s.D, s.P = b.rig.fk({}, np.zeros((1, 3))); s.root = np.eye(4); s.root[:3, :3] = [[0, 1, 0], [-1, 0, 0], [0, 0, 1.]]

    def take(s, keys, at, wide, d):
        """位置 at を、向き d（本人の座標）から、幅 wide m で写す"""
        s.R.pose(s.b, s.D, s.P, 0, s.root, {k: np.array([v]) for k, v in keys.items()}); t = world(np.asarray(at)); return s.R.frame(look_at(t + 1.5 * world(d), t), ortho(wide, 1, .2, 4.), SKY, s.L, (PX, PX), ss=2, head=t, focus=t, radius=.3, vignette=0.)


def aim(look, e, pose):
    """件 e が、いちばん広く見える向きと、写す中心・幅"""
    V = look.shape(pose)[0]; _, tree = look.join(list(V), V); X = e["worst"]["x"]; X = X[np.linspace(0, len(X) - 1, min(len(X), 60)).astype(int)]; best, far = -1, FACING[0]
    for d in FACING if getattr(pose, "view", None) is None else [pose.view]:
        h = tree.ray(X + d * .004, np.broadcast_to(d, X.shape), 1.)[0]; n = np.isinf(h).mean() - .02 * (d @ FACING[0] < .99)
        if n > best: best, far = n, d
    w = float(np.clip(2.4 * np.linalg.norm(e["worst"]["x"] - e["worst"]["x"].mean(0), axis=1).max(initial=0.) + .02, *WIDE)); return e["worst"]["x"].mean(0), w, far


def words(e): return f"{e['kind']} {e['most']:.1f}{UNIT[e['kind']]}　{e['part'].split('| ')[-1]}　{e['worst']['pose']}"


def pictures(file, look, E, after=None, most=20, style="toon"):
    """E の寄りを並べる。after（直した後の人物）を渡すと、前｜後 の組にする"""
    if not E: return None
    shots = [(e, *aim(look, e, p), p.keys) for e in E[:most] for p in [next(p for p in look.last if p.name == e["worst"]["pose"])]]; A = Photo(look.whole, style); before = [A.take(k, at, w, d) for _, at, w, d, k in shots]
    if after is None: tiles = [label(im, words(s[0])) for im, s in zip(before, shots)]
    else: B = Photo(after, style); tiles = [np.concatenate([label(im, "前　" + words(s[0])), label(B.take(s[4], *s[1:4]), f"後　幅 {1000 * s[2]:.0f} mm")], 1) for im, s in zip(before, shots)]
    save(str(file), grid(tiles, 5 if after is None else 3)); return str(file)
