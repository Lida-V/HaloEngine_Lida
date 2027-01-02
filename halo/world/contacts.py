# Copyright (c) 2026 Lida
"""配置キーに追従する歩行用の円柱と、カメラ用の局所座標の面。単位は m、秒。"""
import math
import numpy as np
from . import tracks
from .mesh import rotz


class Contacts:
    def __init__(self, world):
        # Game と Rules はこの配列を共有する。更新時も配列を置き換えない。
        self.c = world.space.c
        self.ground = world.ground
        self.rooms = getattr(world, "interiors", ())
        self.moving = np.zeros(len(self.c), bool)
        self.z = np.tile([-np.inf, np.inf], (len(self.c), 1))
        self.entries = []
        self.time = None
        self.poses = {}
        self.decks = []
        times = set()
        self.max_speed = 0.
        for obj in world.tracked:
            if obj.get("platform"):
                self.decks.append((obj, tracks.rest(obj)))
                continue
            rows = slice(*obj["circle_span"])
            self.moving[rows] = True
            base = tracks.rest(obj)
            local = self.c[rows].copy()
            if not len(local): continue
            local[:, :2] -= base[:2]
            physics = getattr(world,"physics_parts",{})
            heights = [physics[n].V[physics[n].T,2] if n in physics else world.track_parts[n].V[a:b,2]
                       for n,a,b in obj["spans"] if b>a]
            if not heights: continue
            limits = np.array([min(z.min() for z in heights), max(z.max() for z in heights)]) - base[2]
            extent = max(np.max(np.hypot(*local[:, :2].T) + local[:, 2]), max(abs(limits)))
            self.entries.append((obj, rows, base, local, limits, extent))
            # 通常の歩行時は全物体の両端を敵ごとに補間し直さずに済む。
            frames = obj["frames"]
            times.update(frames[:, 0])
            if len(frames) > 1:
                delta = np.diff(frames, axis=0)
                pos_dt = delta[:, 0] > 0
                if pos_dt.any():
                    d_pos = delta[pos_dt]
                    k = np.maximum(frames[1:, 5][pos_dt], frames[:-1, 5][pos_dt])
                    edge = extent/base[4] * (k*np.abs(np.radians(d_pos[:, 4])) + np.abs(d_pos[:, 5]))
                    speed = (np.linalg.norm(d_pos[:, 1:4], axis=1) + edge)/d_pos[:, 0]
                    self.max_speed = max(self.max_speed, float(speed.max()))
        self.times = np.array(sorted(times))
        self.seek(0.)

    def seek(self, t):
        """描画の有無・前の時刻に依存せず、基本配置から再計算する。"""
        if self.time == t: return
        for obj, base in self.decks:
            # 足場の面はカメラの遮蔽にも使う。
            pose = tracks.sample(obj, t)
            self.poses[obj["key"]] = (pose[:3], rotz(pose[3]-base[3]), pose[4]/base[4])
        for obj, rows, base, local, limits, _ in self.entries:
            pose = tracks.sample(obj, t)
            k = pose[4] / base[4]
            R = rotz(pose[3] - base[3])
            self.c[rows, :2] = local[:, :2] @ R[:2, :2].T * k + pose[:2]
            self.c[rows, 2] = local[:, 2] * k
            self.z[rows] = limits * k + pose[2]
            self.poses[obj["key"]] = (pose[:3], R, k)
        self.time = t

    def clear(self, x, y, radius, height):
        """到達地図からは除いた可動物について、現在の占有だけを調べる。"""
        p = np.array([x, y])
        if any(room.push(p, radius, height, 0.) is not p for room in self.rooms):
            return False
        c = self.c[self.moving]
        z = self.z[self.moving]
        floor = float(self.ground.height(x, y))
        return not np.any((np.hypot(c[:, 0]-x, c[:, 1]-y) < c[:, 2]+radius)
                          & (z[:, 1] > floor) & (z[:, 0] < floor+height))

    def push(self, p, radius, height, lift=0.):
        """接触した円から順に押し出す。隣の円を処理する前に距離を取り直す。"""
        for _ in range(8 if len(self.c) else 0):
            d = np.hypot(self.c[:, 0]-p[0], self.c[:, 1]-p[1])
            hits = np.flatnonzero(d < self.c[:, 2]+radius-1e-10)
            if not len(hits): break
            floor = float(self.ground.height(*p)) + lift
            changed = False
            for i in hits:
                if self.z[i, 1] <= floor or self.z[i, 0] >= floor+height: continue
                center, gap = self.c[i, :2], self.c[i, 2]+radius
                v = p - center
                dist = math.hypot(*v)
                if dist >= gap-1e-10: continue
                p = center + (v/dist if dist > 1e-10 else np.array([1., 0.])) * gap
                changed = True
            if not changed: break
        if hasattr(self, "hinges"):
            p = self.hinges.push(p,radius,height,lift)
        for room in self.rooms:
            p = room.push(p, radius, height, lift)
        return p

    def _advance(self,p,radius,height,lift):
        result=self.push(p,radius,height,lift)
        for room in self.rooms:
            room.travel(result)
        return result

    def move(self, p, goal, radius, height, start, end, lift=0., *, track_floor=True):
        """120Hzの刻みの途中にある折り返しも通る。速い区間だけ円の移動量で細分。"""
        if end <= start:
            self.seek(end)
            return self.push(goal, radius, height, lift)
        # 床の選択は操作人物だけが進める。敵の移動でプレイヤーを別階に移さない。
        advance = self._advance if track_floor and self.rooms else self.push
        delta = goal-p
        a = self.times.searchsorted(start, side="right")
        b = self.times.searchsorted(end)
        if a == b and self.max_speed*(end-start) + math.hypot(*delta) <= .5*radius:
            self.seek(end)
            return advance(goal, radius, height, lift)
        left = start
        for right in (*self.times[a:b], end):
            fraction = (right-left)/(end-start)
            travel = 0.
            for obj, _, base, _, _, extent in self.entries:
                a, b = tracks.sample(obj, left), tracks.sample(obj, right)
                angle = abs(math.radians(b[3]-a[3]))
                edge = extent/base[4] * (max(a[4], b[4])*angle + abs(b[4]-a[4]))
                travel = max(travel, math.dist(a[:3], b[:3]) + edge)
            # 押された位置から次の一歩を足す。元の目的地へ引き戻さない。
            n = min(256, max(1, math.ceil((travel + math.hypot(*delta)*fraction)/(.5*radius))))
            step = delta * (fraction/n)
            for j in range(1, n+1):
                self.seek(right if j == n else left + (right-left)*j/n)
                p = advance(p + step, radius, height, lift)
            left = right
        return p


# 光線もボールも通り抜ける物（葉・草・花・水・地面。地面の高さは別に読む）
SOFT_PARTS = {"world.ground", "world.lawn", "world.grass", "world.flowers", "world.petals", "world.fallen", "world.lilies", "world.foam", "world.woods"}
SOFT_MATS = {"leaf", "puff", "leafsolid", "blade", "petal", "flake", "firefly", "foam", "glow", "glass"}


def solid_tree(world, exclude=()):
    """置いてある固い物の面 → (動く物の CameraMeshes, 止まっている物の Tree か None)"""
    from ..core.geom import Tree
    moving = CameraMeshes(world); V, T, o = [], [], 0
    for p in getattr(world, "parts", ()):
        if p.name in exclude or p.name in SOFT_PARTS or p.name.startswith(("world.water", "world.petals")): continue
        p = moving.geometry(p)
        keep = np.array([m.role not in ("water", "flat") and m.alpha >= .8 and m.name not in SOFT_MATS for m in p.mats])
        if not keep.any(): continue
        ti = moving.split(p, p.T[keep[p.mat]])
        if not len(ti): continue
        V.append(p.V); T.append(ti + o); o += len(p.V)
    return moving, Tree(np.concatenate(V), np.concatenate(T)) if T else None


class CameraMeshes:
    """同じ部品に混在する静止物と可動物を分離。木は作り直さず光線を逆変換する。"""
    def __init__(self, world):
        self.contacts = getattr(world, "contacts", None)
        self.physics = getattr(world,"physics_parts",{})
        self.spans = {}
        self.trees = []
        for obj in getattr(world, "tracked", ()):
            for name, start, end in obj["spans"]:
                # 物理用は独立部品。表示用の頂点範囲で切ると細分した面が静止物に残る。
                if name in self.physics:
                    start,end = 0,len(self.physics[name].V)
                self.spans.setdefault(name, []).append((start, end, obj))

    def geometry(self, part):
        return self.physics.get(part.name,part)

    def split(self, part, faces):
        from ..core.geom import Tree
        if part.name not in self.spans: return faces
        # 配置ごとに頂点範囲が独立し、境界をまたぐ三角形はない。
        fixed = np.ones(len(faces), bool)
        for a, b, obj in self.spans[part.name]:
            use = (faces[:, 0] >= a) & (faces[:, 0] < b)
            if not use.any(): continue
            fixed[use] = False
            tree = Tree(part.V[a:b] - tracks.rest(obj)[:3], faces[use] - a)
            self.trees.append((obj["key"], tree))
        return faces[fixed]

    def ray(self, origin, direction, limit):
        best = math.inf
        for key, tree in self.trees:
            center, rotation, k = self.contacts.poses[key]
            if k <= 0: continue
            d, _ = tree.ray((origin-center) @ rotation / k, direction @ rotation, min(limit, best)/k)
            best = min(best, float(d)*k)
        return best
