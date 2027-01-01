# Copyright (c) 2026 Lida
"""動きを立体的に見る。同じ時刻を、正面・横・斜め・真上から並べる。

    from halo.motion_studio import around
    around.sheet(stage, plan, [コマ…], "図.png")           # 時刻ごとに1列、向きごとに1行
    around.movie(stage, plan, "動画.mp4", slow=.5)          # 4つの向きを1画面に並べた動画。手足の直前の軌跡つき
    around.turn(stage, plan, コマ, "一周.mp4")              # 止めた姿のまわりを一周する

向きは、その人が最初に向いている方を正面とする。カメラは腰を追うので、歩いても跳んでも外れない。
軌跡は、本人の右が赤い丸、左が青い四角（Lida の Motion Review と同じ見方）。"""
from copy import copy, deepcopy

import numpy as np

from .. import film

VIEWS = [("正面", 0, 3), ("左から", 90, 3), ("斜め", 42, 14), ("真上", 0, 78)]
MARK = {"Hand.R": ("#e0405a", "o"), "Hand.L": ("#3a8de0", "s"), "Foot.R": ("#f0909c", "o"), "Foot.L": ("#90c0f0", "s")}


def _world(plan, rig, name):
    """骨の世界の場所 (コマ,3)"""
    i, M = rig.i[name], plan.root
    return np.einsum("fij,fj->fi", M[:, :3, :3], plan.P[i])+M[:, :3, 3]


def facing(plan, rig, f=0):
    """胸の向き（度）"""
    v = plan.root[f][:3, :3]@(plan.D[rig.i["UpperChest"], f]@np.array([1., 0, 0]))
    return float(np.degrees(np.arctan2(v[1], v[0])))


def cameras(stage, plan, views=VIEWS, lens=60, room=1.3, follow=.35):
    """向きごとの撮影の予定。room: 身長の何倍を写すか"""
    from scipy.ndimage import gaussian_filter1d
    rig = stage.rig if hasattr(stage, "rig") else stage.base.rig
    hip = gaussian_filter1d(_world(plan, rig, "Pelvis"), follow*plan.fps/2, axis=0, mode="nearest")
    tall = stage.base.height*stage.scale
    az = facing(plan, rig)
    out = []
    for _, yaw, pitch in views:
        p = copy(plan)
        cam = dict(target=hip[0].tolist(), yaw=az+90+yaw, pitch=pitch, distance=room*tall*lens/27., lens=lens)
        p.cams = film.cameras([dict(deepcopy(v), camera=cam) for v in plan.shots], plan.fps, plan.A, stage.height, 1.)
        for (a, n), c in zip(film.shot_frames(plan.shots, plan.fps), p.cams):       # 腰を追う
            at = hip[int(a):int(a)+int(n)]
            view = np.repeat(np.asarray(p.cams[0].view)[:1], len(at), 0).copy()
            view[:, :3, 3] -= np.einsum("fij,fj->fi", view[:, :3, :3], at-hip[0])
            c.view, c.lens, c.point = view, np.full(len(at), float(lens)), at
        out.append(p)
    return out


def picture(stage, plans, f, size, views=VIEWS, trail=1., label=True):
    """f コマ目を、向きごとに描いた絵の並び"""
    from PIL import Image, ImageDraw
    from ..core.fonts import font
    rig = stage.base.rig
    tracks = {n: _world(plans[0], rig, n) for n in MARK} if trail else {}
    row = []
    for (name, *_), p in zip(views, plans):
        im = Image.fromarray(np.asarray(stage.draw(p, f, size))[:, :, :3])
        d = ImageDraw.Draw(im)
        first, cam = next((int(s), c) for (s, n), c in zip(film.shot_frames(p.shots, p.fps), p.cams) if s <= f < s+n)
        view, lens = cam.view[f-first], cam.lens[f-first]
        a = max(f-int(trail*p.fps), first)                          # カットをまたぐ軌跡は引かない
        for n, x in tracks.items():
            q = film.camera.project(view, lens, size[0]/size[1], x[a:f+1])
            q = (q*np.array(size)).tolist()
            col, kind = MARK[n]
            if len(q) > 1:
                d.line([tuple(v) for v in q], fill=col, width=3, joint="curve")
            u, v = q[-1]
            (d.ellipse if kind == "o" else d.rectangle)([u-5, v-5, u+5, v+5], fill=col, outline="white")
        if label:
            d.text((12, 8), name, font=font(20, True), fill="white", stroke_width=3, stroke_fill="#222222")
        row.append(np.asarray(im))
    return row


def sheet(stage, plan, frames, path, size=(360, 420), views=VIEWS, trail=.5, **more):
    """行が向き、列が時刻の一覧"""
    from PIL import Image
    plans = cameras(stage, plan, views, **more)
    cols = [np.vstack(picture(stage, plans, int(f), size, views, trail)) for f in frames]
    Image.fromarray(np.hstack(cols)).save(path)
    return path


def movie(stage, plan, path, frames=None, size=(640, 360), views=VIEWS, slow=1., trail=.8, **more):
    """4つの向きを2×2に並べた動画"""
    plans = cameras(stage, plan, views, **more)
    grid = lambda r: np.vstack([np.hstack(r[i:i+2]) for i in range(0, len(r), 2)])
    _write(path, (grid(picture(stage, plans, f, size, views, trail)) for f in (range(plan.F) if frames is None else frames)), plan.fps*slow)
    return path


def turn(stage, plan, f, path, size=(720, 720), seconds=6., pitch=8, **more):
    """止めた姿のまわりを一周する"""
    n = int(seconds*24)
    views = [("", 360*i/n, pitch) for i in range(n)]
    plans = cameras(stage, plan, views, **more)
    _write(path, (picture(stage, [p], f, size, [v], 0, False)[0] for v, p in zip(views, plans)), 24)
    return path


def _write(path, images, fps):
    import subprocess
    from ..film.video import ffmpeg
    pipe = None
    for im in images:
        if pipe is None:
            h, w = im.shape[:2]
            pipe = subprocess.Popen([str(ffmpeg()), "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{w}x{h}", "-r", f"{fps:g}", "-i", "-",
                                     "-c:v", "libx264", "-crf", "19", "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(path)], stdin=subprocess.PIPE)
        pipe.stdin.write(np.ascontiguousarray(im).tobytes())
    if pipe is not None:
        pipe.stdin.close()
        if pipe.wait():
            raise RuntimeError("動画を書き出せませんでした")
