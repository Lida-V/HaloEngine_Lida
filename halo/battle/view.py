# Copyright (c) 2026 Lida
"""戦闘動作の確認図。攻めごとに、予備・当たり・決めの瞬間を、4方向の色と無地、手もとの寄り、決めの影で並べる。

  python -m halo.battle … --out フォルダ --sheet      フォルダに sheet_*.png を足す
"""
import numpy as np
from PIL import Image, ImageDraw

from .. import film
from ..core.fonts import font
from ..core.render import orbit, perspective
from ..dialogue import Company
from ..stage import with_look
from . import body

VIEWS = ("正面", 0), ("斜め", 40), ("横", 90), ("後ろ", 180)
INK, PAPER = "#17293c", "#eef3f8"


def moments(s, name):
    """攻めごとの (見出し, 映像のコマ)。攻めが無い人は、受けた・よけた瞬間"""
    f, m, fps = s.fighters[name], s.M[name], s.plans[name].fps
    last = s.plans[name].F-1
    at = lambda t: int(np.clip(round(body.shown(m, t)*fps), 0, last))
    out = []
    for r in f.log:
        kind = r.get("型", r["する"])
        if "振り" in r and "決め" in r:
            a, b = r["決め"]
            out += [(f"{kind}\n溜め", at(r["振り"]-.02)), (f"{kind}\n当たり", at(r["当たる"])), (f"{kind}\n決め", at((a+b)/2))]
        elif "当たる" in r:
            out.append((r["する"]+"\n"+(kind if kind != r["する"] else ""), at(r["当たる"]+.06)))
    return out+[("終わり", last)]


class Booth:
    """背景を外し、2人だけを好きな向きから描く"""
    def __init__(self, s):
        self.s, self.p = s, s.plans[s.main]
        self.c = Company(s, s.plans, s.main)
        s.R.clear()
        s._cleared = True           # 次に場面を描くときは、背景ごと入れ直す
        self.empty = {}
        self.tall = s.scale*s.base.height
        self.full = False

    def where(self, name, bone, f):
        p, i = self.s.plans[name], self.s.rig.i[bone]
        return p.P[i, f]@p.root[f, :3, :3].T+p.root[f, :3, 3]

    def facing(self, name):
        """始めに向いていた方。技の途中の体のひねりでは回さない"""
        return float(self.s.d["人物"][name]["向き"])

    def shot(self, f, at, yaw, pitch, far, size, look="toon", fov=30, people=True):
        s = self.s
        _, view = orbit(at, yaw, pitch, far)
        if people:
            if not self.full:
                for part in s.base.parts.values():
                    s.R.add(part, s.rig.i)
                self.full = True
            s.R.pose(s.base, self.p.D, self.p.P, f, self.p.root[f], film.frame_of(self.p.w, f))
            self.c.pose(f)
        img = s.R.frame(view, perspective(fov, size[0]/size[1]), s.sky, with_look(look, s.look), size, focus=np.asarray(at, float))
        return np.asarray(img)[..., :3].copy()


def _board(rows, heads, cell, left=104):
    """rows = [(見出し, [絵…])]"""
    W, H = cell
    out = Image.new("RGB", (left+W*len(heads), 28+H*len(rows)), PAPER)
    pen = ImageDraw.Draw(out)
    for i, h in enumerate(heads):
        pen.text((left+i*W+8, 4), h, font=font(15), fill=INK)
    for j, (title, images) in enumerate(rows):
        for k, line in enumerate(title.split("\n")):
            pen.text((8, 36+j*H+k*22), line, font=font(16 if k == 0 else 14), fill=INK)
        for i, im in enumerate(images):
            out.paste(Image.fromarray(im), (left+i*W, 28+j*H))
    return out


def sheet(s, out):
    """→ 書いた絵の一覧"""
    done = []
    b = Booth(s)
    sky = {}
    cell, near, wide = (300, 340), (300, 260), (430, 330)
    pose = s.main
    rows = moments(s, pose)
    middle = lambda f: np.mean([b.where(n, "Pelvis", f) for n in s.plans], 0)*[1, 1, 0]+[0, 0, .52*b.tall]
    apart = lambda f: max([np.linalg.norm((b.where(n, "Pelvis", f)-b.where(pose, "Pelvis", f))[:2]) for n in s.plans])
    # 影だけの絵は、人のいない背景との差で抜く
    blank = b.shot(0, middle(0), 90, 3, 4., wide, "clay", people=False)
    for look, label in (("toon", "色"), ("clay", "無地")):
        table = []
        for title, f in rows:
            turn = b.facing(pose)
            far = 2.5*b.tall+1.1*apart(f)
            table.append((f"{title}\n{f}コマ", [b.shot(f, middle(f), turn+yaw, 4, far, cell, look) for _, yaw in VIEWS]))
        path = out/f"sheet_{label}.png"
        _board(table, [v[0]+"　"+label for v in VIEWS], cell).save(path)
        done.append(path)
    # 手もと：左右の手を、外・前・上から
    table = []
    for n in s.plans:
        for title, f in moments(s, n):
            turn = b.facing(n)
            sword = s.fighters[n].w == "剣"
            hands = [("R", b.where(n, "Hand.R", f)), ("L", b.where(n, "Hand.L", f))]
            spot = (hands[0][1]+hands[1][1])/2
            shots = [(spot, -80, 6), (spot, 24, 28), (spot, 80, 6), (spot, 10, 70)] if sword else [(hands[0][1], -60, 8), (hands[0][1], 30, 40), (hands[1][1], 60, 8), (hands[1][1], -30, 40)]
            table.append((f"{n}\n{title}\n{f}コマ", [b.shot(f, x, turn+yaw, pitch, .62*b.tall/1.58*1.6, near, "toon", 26) for x, yaw, pitch in shots]))
    path = out/"sheet_手もと.png"
    _board(table, ("右から", "前から", "左から", "上から") if s.fighters[pose].w == "剣" else ("右手 外", "右手 上", "左手 外", "左手 上"), near, 120).save(path)
    done.append(path)
    # 影：カメラの向きと横から
    eye = s.d["カメラ"].get("yaw", 72.)
    table = []
    for title, f in rows:
        line = []
        for yaw in (eye, eye+90):
            at, far = middle(f), 2.3*b.tall+1.0*apart(f)
            im = b.shot(f, at, yaw, 3, far, wide, "clay")
            sky[yaw] = blank if yaw not in sky else sky[yaw]
            mask = np.abs(im.astype(int)-blank.astype(int)).max(2) > 10
            line.append(np.where(mask[..., None], np.uint8([24, 36, 52]), np.uint8([238, 243, 248])))
        table.append((f"{title}\n{f}コマ", line))
    path = out/"sheet_影.png"
    _board(table, ("映像のカメラの向き", "その横"), wide).save(path)
    done.append(path)
    s.R.clear()
    return done
