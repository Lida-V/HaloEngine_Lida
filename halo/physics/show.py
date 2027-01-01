# Copyright (c) 2026 Lida
"""物理の中身を絵にする。仕上がりの絵だけでは、効いているか・どこで効いているかが分からないときに使う。
python -m halo physics sway <作品> --out 動画.mp4 [--motion run] [--strong]   揺れの量を、肌と服に色でのせ、部位ごとの mm をグラフで出す
python -m halo physics knee <作品> --out 図.png|動画.mp4 [--deg 0 45 90 130]    曲げたひざの断面。骨・皿・肉と、肉がつぶれた所
python -m halo physics hits <記録.npz> --out 動画.mp4                          剛体の記録から、ぶつかった点と押す力
どれも、計算した変位・力をそのまま描く。動きは拡大しない。"""
import argparse
import json
from pathlib import Path

import numpy as np

from ..core.coords import m_to_mm

RAMP = np.array([(43, 79, 184), (37, 182, 214), (95, 212, 107), (255, 210, 60), (255, 74, 46)], float)
SKIN, BONE, CAP, JOINT = [np.array(c, float) for c in ((236, 172, 150), (240, 236, 220), (222, 206, 170), (196, 214, 232))]
FLESH = np.array([(250, 214, 190), (255, 196, 110), (244, 112, 60), (206, 34, 60)], float)
BACK = (238, 242, 250)


def ramp(u, table=RAMP):
    """0〜1 → 色（0〜255）"""
    u = np.clip(np.asarray(u, float), 0, 1)*(len(table)-1)
    i = np.minimum(u.astype(int), len(table)-2)
    w = (u-i)[..., None]
    return table[i]*(1-w)+table[i+1]*w


def nearest(points, tri, tint, size):
    """画素ごとに、いちばん手前の面の値（0〜1）。手前に動かない物がある所は 0。points は画素の x, y と、手前ほど大きい z"""
    from .. import native_rs, portable
    dll, _ = native_rs.choose("rust")
    # 値を平らな明るさとして塗り、背景の灰色と区別できる色の組で受け取る。
    level = np.clip(np.asarray(tint, float), 0, 1)
    color = np.stack([level**2.2, np.zeros_like(level), np.zeros_like(level)], 1)
    normal = np.tile([0., 0., 1.], (len(points), 1))
    args = points, normal, np.asarray(tri, np.int64), np.arange(len(tri)), color, np.array([0., 0., 1.]), size
    rgb = (native_rs.raster(dll, *args) if dll is not None else portable.raster(*args))[1][0]
    return np.where(rgb[..., 1] == 0, rgb[..., 0]/255., 0.)


def pixels(xyz, view, proj, w, h):
    """世界の点 → 画素の x, y と、手前ほど大きい奥行き、カメラの前にあるか"""
    q = np.c_[xyz, np.ones(len(xyz))]@(proj@view).T
    front = q[:, 3] > 1e-4
    d = np.where(front, q[:, 3], 1.)
    return np.stack([(q[:, 0]/d*.5+.5)*w-.5, (.5-q[:, 1]/d*.5)*h-.5, 1/d], 1), front


class Sway:
    """揺れを入れた姿と入れない姿の差（mm）を、画面に見えている肌と服だけに塗る。"""
    def __init__(self, stage, plan, preview):
        from ..film.output_match import Frames
        self.plain, self.moved = Frames(stage, plan), Frames(stage, preview)
        self.first = np.cumsum([0]+[len(q.part.V) for q in self.plain.person])
        self.tri = np.concatenate([q.tri+i for q, i in zip(self.plain.person, self.first)])
        self.size = plan.size

    def frame(self, f):
        a, b = (np.concatenate(s.vertices(f)) for s in (self.plain, self.moved))
        return b, m_to_mm(np.linalg.norm(b-a, axis=1))

    def picture(self, f, image, top):
        world, mm = self.frame(f)
        h, w = image.shape[:2]
        view, proj, _ = self.moved.camera(f)
        p, front = pixels(world, view, proj, w, h)
        use = self.tri[front[self.tri].all(1)]
        value = np.zeros(len(use))
        value[:] = mm[use].mean(1)/top
        return tint(image, nearest(p, use, value, max(w, h))[:h, :w])


def tint(image, value, floor=.04):
    """絵の明るさを残して、値の色をのせる。"""
    import cv2
    a = cv2.GaussianBlur((value > floor).astype(np.float32), (0, 0), max(1., image.shape[0]/700))*.86
    light = image.astype(np.float32).mean(2, keepdims=True)/235
    return (image*(1-a[..., None])+np.clip(ramp(value)*light, 0, 255)*a[..., None]).clip(0, 255).astype(np.uint8)


def graph(image, rows, at, top, unit="mm"):
    """右下に、部位ごとの値の動きと今の値を描く。rows = [(名前, 値の列, 色)]"""
    from PIL import Image, ImageDraw
    from ..core.fonts import font
    h, w = image.shape[:2]
    s = h/1080
    im = Image.fromarray(image).convert("RGBA")
    layer = Image.new("RGBA", im.size)
    d = ImageDraw.Draw(layer)
    box, high = int(330*s), int(150*s)
    x0, y = w-box-int(24*s), h-int(24*s)-len(rows)*(high+int(12*s))
    for name, v, color in rows:
        v = np.asarray(v, float)
        d.rounded_rectangle((x0, y, x0+box, y+high), int(14*s), fill=(255, 255, 255, 232))
        d.text((x0+int(16*s), y+int(8*s)), name, font=font(max(9, int(28*s)), True), fill=(30, 34, 54, 255))
        d.text((x0+box-int(16*s), y+int(8*s)), f"{v[at]:.0f}{unit}", font=font(max(9, int(30*s)), True), fill=color, anchor="ra")
        px = x0+int(16*s)+np.arange(len(v))/max(len(v)-1, 1)*(box-int(32*s))
        py = y+high-int(14*s)-np.clip(v/top, 0, 1)*(high-int(66*s))
        line = list(map(tuple, np.stack([px, py], 1)))
        if len(line) > 1:
            d.line(line, fill=(205, 210, 222, 255), width=max(1, int(3*s)))
        if at:
            d.line(line[:at+1], fill=color, width=max(2, int(5*s)))
        y += high+int(12*s)
    return np.asarray(Image.alpha_composite(im, layer).convert("RGB"))


# ---- 揺れ
def settings(project, strong=False, adult=None):
    """作品の揺れの設定。無ければ、胸・お尻・太ももの標準。strong は、映像で見えるように大きく長く揺らす値"""
    source = project/"softbody.json"
    if source.is_file():
        cfg = json.loads(source.read_text("utf-8-sig"))
    else:
        cfg = dict(enabled=True, max_mm=12, fit=dict(chest={}, seat={}, thigh={}))
    if adult:
        # 胸専用の計算（NatuPy）。人体を測った値ではなく、調整用の値。
        chest = cfg.setdefault("fit", {}).setdefault("chest", {})
        chest.setdefault("chest", dict(adult=True, volume_ml=float(adult), condition="bra"))
        chest.setdefault("gain", 1.)
    if strong:
        cfg["max_mm"] = max(cfg.get("max_mm", 8), 40)
        for key, opt in cfg.get("fit", {}).items():
            if not isinstance(opt, dict):
                continue
            if isinstance(opt.get("chest"), dict):
                opt["chest"].update(softness=1.5, damping=.5)
            elif key in ("chest", "seat", "thigh", "upper_arm"):
                opt.update(gain=1., damping=.3)
            opt.setdefault("max_mm", 40 if key == "chest" else 25)
    cfg["enabled"] = True
    if cfg.get("contact", False) is False:
        cfg.setdefault("follow", True)
    return cfg


def regions(stage, cfg, skin):
    """部位の名前 → 肌の点。グラフに出す範囲"""
    from ..core.coords import skel_to_world
    from ..softbody.actor import fit
    from ..softbody.settings import LABELS
    out = {}
    for key, opt in cfg.get("fit", {}).items():
        if opt is False:
            continue
        hit = np.zeros(len(skin), bool)
        for r in fit(stage, {key: opt}):
            c = skel_to_world(stage.rig.H[stage.rig.i[r["joint"]]], stage.scale)+np.asarray(r["center"], float)
            hit |= (((skin-c)/np.asarray(r["radii"], float))**2).sum(1) < .6
        out[LABELS.get(key, "腹部" if key == "waist" else key)] = hit
    return out


def sway(a):
    from .. import spec
    from ..core.coords import skel_to_world
    from ..film import video
    from ..softbody.actor import mounted
    from ..stage import Stage
    project = Path(a.project)
    q = json.loads((project/"project.json").read_text("utf-8-sig"))
    if a.motion:
        camera = dict(target="body", size=.86, lens=60, yaw=a.yaw, pitch=4)
        q["movie"] = dict(q.get("movie", {}), fps=30, size=[a.size, a.size], shots=[dict(seconds=a.seconds, motion=dict(type=a.motion), camera=camera, name="s01")])
    q = spec.normalize(q)
    m = q["movie"]
    if not m["shots"]:
        raise ValueError("作品にカットがありません。--motion で動きを指定してください")
    cfg = settings(project, a.strong, a.chest_ml)
    stage = Stage(q, project)
    plan = stage.plan(m["shots"], m["fps"], m["size"])
    with mounted(stage, plan, cfg) as (preview, report):
        view = Sway(stage, plan, preview)
        skin = next(i for i, s in enumerate(view.plain.person) if s.part is stage.base.face)
        lo, hi = view.first[skin:skin+2]
        areas = regions(stage, cfg, skel_to_world(stage.base.face.V, stage.scale))
        rows = np.array([[np.percentile(v[lo:hi][k], 90) for k in areas.values()] for v in (view.frame(f)[1] for f in range(plan.F))])
        top = float(max(a.top or rows.max(), .5))
        colors = [(226, 40, 84, 255), (30, 96, 216, 255), (24, 150, 96, 255), (214, 120, 20, 255), (120, 70, 190, 255)]
        graphs = [(n, rows[:, i], colors[i % len(colors)]) for i, n in enumerate(areas)]
        def frames():
            for f in range(plan.F):
                yield graph(view.picture(f, stage.draw(preview, f), top), graphs, f, top)
        out = Path(a.out)
        if out.suffix.lower() == ".png":
            from PIL import Image
            at = int(rows.max(1).argmax())
            Image.fromarray(graph(view.picture(at, stage.draw(preview, at), top), graphs, at, top)).save(out)
        else:
            video.write(out, frames(), plan.fps)
    peak = {n: round(float(rows[:, i].max()), 2) for i, n in enumerate(areas)}
    return dict(out=str(out), 揺れの最大mm=peak, 服=report["clothing"], 服の伸び=report.get("cloth_stretch"), 色の上限mm=round(top, 2))


# ---- ひざの断面
class Knee:
    """ひざの肉の模型（halo/body/flesh.py）を解いて、真ん中の縦の断面を描く。"""
    def __init__(self, base, degs, side="L", grid=.1, say=False):
        from ..body import kneecap
        self.leg = leg = kneecap.leg(base, side)
        # 途中の角度は、解いた角度の間をつなぐ。間が広いと弧が縮むので、5度きざみで解く。
        self.degs = [0]+[d for d in range(5, 141, 5) if d <= max(degs)+4.9]
        solved = leg.solve(self.degs[1:], step=5., say=say) if len(self.degs) > 1 else {}
        z0 = leg.K[2]
        x = np.arange(leg.lo[0], leg.lo[0]+leg.N[0]*leg.h, grid)
        z = np.arange(z0-17.5, z0+17.5, grid)
        A, B = np.meshgrid(x, z, indexing="ij")
        p = np.stack([A, np.full_like(A, leg.K[1]), B], -1).reshape(-1, 3)
        self.depth = leg.sign(p)
        kind = np.where(leg.in_femur(p), 1, np.where(leg.in_tibia(p), 2, np.where(leg.in_patella(p), 3, np.where(leg.cavity(p), 4, 0))))
        n = np.arange(A.size).reshape(A.shape)
        quad = np.stack([n[:-1, :-1], n[1:, :-1], n[1:, 1:], n[:-1, 1:]], -1).reshape(-1, 4)
        self.quad = quad[(self.depth[quad] < .12).all(1)]
        self.kind = np.array([np.bincount(k, minlength=5).argmax() for k in kind[self.quad]])
        put = leg.embed(p)
        states = [leg.X]+[solved[d] for d in self.degs[1:]]
        self.points = np.array([(put@s)[:, [0, 2]] for s in states])
        self.press = np.array([put@self.squash(s) for s in states])
        self.volume = [float(leg.volume(leg.B@s)/leg.full) for s in states]

    def squash(self, x):
        """四面体が、いちばん縮んだ向きに縮んだ割合（0〜1）を点へ"""
        leg = self.leg
        s = 1-np.linalg.svd((leg.Gm@x).reshape(-1, 3, 3), compute_uv=False)[:, -1]
        t = leg.T.ravel()
        return np.bincount(t, np.repeat(s, 4), len(leg.X))/np.maximum(np.bincount(t, minlength=len(leg.X)), 1)

    def at(self, deg):
        i = min(max(int(np.searchsorted(self.degs, deg, side="right"))-1, 0), max(len(self.degs)-2, 0))
        if len(self.degs) == 1:
            return self.points[0], self.press[0]
        u = np.clip((deg-self.degs[i])/(self.degs[i+1]-self.degs[i]), 0, 1)
        return self.points[i]*(1-u)+self.points[i+1]*u, self.press[i]*(1-u)+self.press[i+1]*u

    def picture(self, deg, size=540):
        import cv2
        n = size*2
        scale = n/41.
        q, press = self.at(deg)
        t = np.radians(deg*.66)          # ももを上げながら曲げる向き。右が前
        turn = np.array([[np.cos(t), -np.sin(t)], [np.sin(t), np.cos(t)]])
        q = (q-self.leg.K[[0, 2]])@turn.T
        q = np.stack([n*(.52+.20*deg/128)+q[:, 0]*scale, n*(.5-.12*deg/128)-q[:, 1]*scale], 1)
        color = ramp((press[self.quad].mean(1)-.06)/.40, FLESH)
        color = np.where((self.depth[self.quad].mean(1) > -.28)[:, None], SKIN, color)
        for k, c in ((4, JOINT), (1, BONE), (2, BONE), (3, CAP)):
            color = np.where((self.kind == k)[:, None], c, color)
        im = np.full((n, n, 3), BACK, np.uint8)
        for p, c in zip(np.round(q[self.quad]*16).astype(np.int32), color):
            cv2.fillConvexPoly(im, p, tuple(map(float, c)), cv2.LINE_8, 4)
        mask = (np.abs(im.astype(int)-BACK).max(2) > 6).astype(np.float32)
        mask = (cv2.GaussianBlur(mask, (0, 0), n/540) > .5).astype(np.uint8)
        im[mask == 0] = BACK
        line, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        cv2.drawContours(im, line, -1, (120, 62, 54), max(2, n//300), cv2.LINE_AA)
        return cv2.resize(im, (size, size), interpolation=cv2.INTER_AREA)


def label(image, text):
    from PIL import Image, ImageDraw
    from ..core.fonts import font
    im = Image.fromarray(image)
    ImageDraw.Draw(im).text((image.shape[1]*.03, image.shape[0]*.02), text, font=font(max(10, image.shape[0]//22), True), fill=(30, 34, 54))
    return np.asarray(im)


def knee(a):
    from ..film import video
    from ..joints import build
    project = Path(a.project)
    degs = [float(d) for d in a.deg]
    if not degs or min(degs) < 0 or max(degs) > 140:
        raise ValueError("--deg は 0〜140 です")
    k = Knee(build(project), degs, a.side, say=a.say)
    out = Path(a.out)
    if out.suffix.lower() == ".png":
        from PIL import Image
        rows = [label(k.picture(d, a.size), f"{d:.0f}°") for d in degs]
        Image.fromarray(np.concatenate(rows, 1)).save(out)
    else:
        t = np.arange(78)/30
        s = lambda a, b: (lambda u: u*u*(3-2*u))(np.clip((t-a)/(b-a), 0, 1))
        video.write(out, (k.picture(float(d), a.size) for d in max(degs)*s(.2, 1.15)*(1-s(1.4, 2.3))), 30)
    return dict(out=str(out), 四面体=len(k.leg.T), 体積の残り=round(min(k.volume), 3), つぶれ最大=round(float(k.press[-1][k.depth < 0].max()), 2))


# ---- ぶつかった力
CORNER = np.array([[-1, -1, -1], [1, -1, -1], [1, 1, -1], [-1, 1, -1], [-1, -1, 1], [1, -1, 1], [1, 1, 1], [-1, 1, 1]])/2.
FACE = np.array([[0, 3, 2, 1], [4, 5, 6, 7], [0, 1, 5, 4], [1, 2, 6, 5], [2, 3, 7, 6], [3, 0, 4, 7]])


class Hits:
    """剛体の記録（halo.integration の npz：poses・contacts・starts）を、箱と、ぶつかった点の力で描く。"""
    def __init__(self, record, size):
        with np.load(record) as z:
            if not {"poses", "contacts", "starts"} <= set(z.files):
                raise ValueError("剛体の記録ではありません（poses・contacts・starts が要ります）")
            self.poses, self.contacts, self.starts = z["poses"], z["contacts"], z["starts"]
        n = self.poses.shape[1]
        size = np.asarray(size, float)
        self.size = np.broadcast_to(size, (n, 3)) if size.ndim == 1 else size
        if self.size.shape != (n, 3) or not (self.size > 0).all():
            raise ValueError(f"箱の大きさは {n} 個ぶん、または1組（m）で指定してください")
        self.corner = CORNER[FACE].reshape(1, 24, 3)*self.size[:, None]
        t = np.concatenate([[[4*i, 4*i+1, 4*i+2], [4*i, 4*i+2, 4*i+3]] for i in range(6)])
        self.tri = (t[None]+24*np.arange(n)[:, None, None]).reshape(-1, 3)
        side = np.cross(CORNER[FACE][:, 1]-CORNER[FACE][:, 0], CORNER[FACE][:, 2]-CORNER[FACE][:, 0])
        self.side = np.repeat(side/np.linalg.norm(side, axis=1)[:, None], 4, 0)
        # 崩れて散った後まで入る画角。遠くへ飛んだ数個には合わせない。
        c = np.percentile(self.poses[::max(1, len(self.poses)//40), :, :3].reshape(-1, 3), [1, 99], axis=0)
        first = self.poses[0][:, :3]
        lo, hi = np.minimum(c[0], first.min(0)), np.maximum(c[1], first.max(0))
        self.focus = (hi+lo)/2
        self.reach = float(max(np.linalg.norm(hi-lo)*.8, np.linalg.norm(self.size[0])))

    def at(self, step):
        """その刻みの (点, 力積)"""
        c = self.contacts[self.starts[step]:self.starts[step+1]]
        return c[:, 2:5], c[:, 9]

    def picture(self, step, size=720, yaw=-32., pitch=10., top=None, trail=2):
        import cv2
        from .. import native_rs, portable
        from ..core.geom import unit
        from ..core.render import orbit, perspective
        pose = self.poses[step]
        turn = pose[:, 3:].reshape(-1, 3, 3)
        world = (np.einsum("nij,nkj->nki", turn, self.corner)+pose[:, None, :3]).reshape(-1, 3)
        eye, view = orbit(self.focus, yaw, pitch, self.reach*2.1)
        proj = perspective(30, 1)
        p, front = pixels(world, view, proj, size, size)
        tri = self.tri[front[self.tri].all(1)]
        normal = np.einsum("nij,kj->nki", turn, self.side).reshape(-1, 3)
        light = unit(np.asarray(eye, float)-self.focus+[0, 0, self.reach])
        dll, _ = native_rs.choose("rust")
        args = p, normal, tri, np.zeros(len(tri), np.int64), np.array([[.10, .055, .035]]), light, size
        depth, rgb = native_rs.raster(dll, *args) if dll is not None else portable.raster(*args)
        im = np.where(np.isfinite(depth)[..., None], rgb[0], np.array([24, 27, 38], np.uint8)).astype(np.float32)
        glow = np.zeros_like(im)
        top = top or self.top()
        for back in range(trail):
            if step-back < 0:
                break
            at, force = self.at(step-back)
            use = force > top*.02
            q, ok = pixels(at[use], view, proj, size, size) if use.any() else (np.zeros((0, 3)), np.zeros(0, bool))
            for (x, y, _), f, good in zip(q, force[use], ok):
                if good and 0 <= x < size and 0 <= y < size:
                    g = float(np.clip(f/top, .02, 1))**.5*.72**back
                    cv2.circle(glow, (int(x*8), int(y*8)), max(8, int((1.4+5*g)*size/1080*8)), tuple(255*c for c in (min(1., g+.2), .62*g+.05, .1)), -1, cv2.LINE_AA, 3)
        return (im+glow+cv2.GaussianBlur(glow, (0, 0), size/150)*1.2).clip(0, 255).astype(np.uint8)

    def top(self):
        return float(max(np.percentile(self.contacts[:, 9], 99), 1e-9)) if len(self.contacts) else 1.


def hits(a):
    from ..film import video
    size = np.load(a.size[0]) if len(a.size) == 1 and a.size[0].endswith(".npy") else [float(v) for v in a.size]
    if np.ndim(size) == 1 and len(size) != 3:
        raise ValueError("--size は 幅 奥行き 高さ（m）か、個数×3 の .npy です")
    h = Hits(a.record, size)
    count = np.diff(h.starts)
    steps = np.arange(0, len(h.poses), 2)          # 120Hzの記録を毎秒60刻みで
    out = Path(a.out)
    draw = lambda k: h.picture(int(k), a.px, a.yaw, a.pitch)
    if out.suffix.lower() == ".png":
        from PIL import Image
        pick = steps[np.linspace(0, len(steps)-1, 4).astype(int)]
        Image.fromarray(np.concatenate([draw(k) for k in pick], 1)).save(out)
    else:
        rows = [("ぶつかっている点", count[steps], (232, 120, 20, 255))]
        video.write(out, (graph(draw(k), rows, i, max(count.max(), 1), "") for i, k in enumerate(steps)), 60//max(1, round(a.slow)))
    return dict(out=str(out), 箱=h.poses.shape[1], 刻み=len(h.poses), 点の最大=int(count.max()), 力積の99パーセント点=round(h.top(), 3))


def register(add):
    p = add("physics", command, "物理の中身を絵にする（sway 揺れの量・knee 曲げたひざの断面・hits ぶつかった力）", False)
    arguments(p)


def arguments(parser):
    sub = parser.add_subparsers(dest="kind", required=True)
    s = sub.add_parser("sway", help="揺れの量を、肌と服に色でのせ、mm のグラフを出す")
    s.add_argument("project")
    s.add_argument("--out", required=True, help="動画 .mp4 か、いちばん揺れたコマの .png")
    s.add_argument("--motion", help="作品のカットの代わりに使う動き（run・walk・jump など）")
    s.add_argument("--seconds", type=float, default=2.)
    s.add_argument("--yaw", type=float, default=60.)
    s.add_argument("--size", type=int, default=1080)
    s.add_argument("--strong", action="store_true", help="映像で見えるように、標準より大きく長く揺らす")
    s.add_argument("--chest-ml", type=float, metavar="片側mL", help="胸専用の計算（NatuPy。work に別途導入）を使う。成人の人物だけ")
    s.add_argument("--top", type=float, help="色の上限 mm（省くと最大値）")
    k = sub.add_parser("knee", help="曲げたひざの断面")
    k.add_argument("project")
    k.add_argument("--out", required=True)
    k.add_argument("--deg", nargs="+", type=float, default=[0, 45, 90, 130])
    k.add_argument("--side", choices=("L", "R"), default="L")
    k.add_argument("--size", type=int, default=540)
    k.add_argument("--say", action="store_true", help="解いている途中の体積などを出す")
    h = sub.add_parser("hits", help="剛体の記録から、ぶつかった点と押す力")
    h.add_argument("record")
    h.add_argument("--size", nargs="+", required=True, help="箱の大きさ 幅 奥行き 高さ（m）か、個数×3 の .npy")
    h.add_argument("--out", required=True)
    h.add_argument("--px", type=int, default=720)
    h.add_argument("--yaw", type=float, default=-32.)
    h.add_argument("--pitch", type=float, default=10.)
    h.add_argument("--slow", type=float, default=1., help="何分の1の速さで見せるか")


def command(a):
    out = Path(a.out)
    if out.suffix.lower() not in (".mp4", ".png"):
        raise ValueError("--out は .mp4 か .png です")
    out.parent.mkdir(parents=True, exist_ok=True)
    return dict(sway=sway, knee=knee, hits=hits)[a.kind](a)
