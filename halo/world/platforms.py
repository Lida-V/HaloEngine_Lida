# Copyright (c) 2026 Lida
"""play の片面足場。XYは支持面の局所座標、足元の高さは世界座標のmで扱う。"""
import math
import numpy as np
from ..spec import SpecError
from .mesh import rotz
from .tracks import rest, sample

STEP = .18
MAX_SLOPE = 45.  # 水平からの角度（度）
MAX_GRADE = math.tan(math.radians(MAX_SLOPE))
GRAVITY = 9.81
EPS = 1e-7


class Deck:
    def __init__(self, obj, parts):
        self.obj = obj
        self.key = obj["key"]
        base = rest(obj)
        triangles = []
        for n, a, b in obj["spans"]:
            part = parts[n]
            if hasattr(part, "platform_mesh"):
                # 独立した自作足場は描画LODと別の面を持てる。
                points, tri = part.platform_mesh
            else:
                points = part.V
                tri = part.T[(part.T[:,0] >= a) & (part.T[:,0] < b)]
            if len(tri):
                triangles.append((points[tri]-base[:3]) @ rotz(base[3]) / base[4])
        if not triangles:
            raise SpecError(f"{self.key}: 足場に面がありません")
        # 頂点法線は見た目用。面の巻き順で底面・壁・急斜面を外す。
        tri = np.concatenate(triangles)
        edges = tri[:,1:] - tri[:,:1]
        normal = np.cross(edges[:,0], edges[:,1])
        limit = math.cos(math.radians(MAX_SLOPE))
        valid = (normal[:,2] > 1e-12) & (normal[:,2] >= (limit-EPS)*np.linalg.norm(normal, axis=1))
        if not valid.any():
            raise SpecError(f"{self.key}: 上向きで傾斜{MAX_SLOPE:g}度以内の面が必要です")
        xy = tri[valid,:,:2]
        self.origin = xy[:,0]
        self.inverse = np.linalg.inv(edges[valid,:,:2])
        self.z0 = tri[valid,0,2]
        self.dz = edges[valid,:,2]
        self.lo, self.hi = xy.min(axis=(0,1)), xy.max(axis=(0,1))

    @staticmethod
    def local(p, pose):
        return (p-pose[:2]) @ rotz(pose[3])[:2,:2] / pose[4]

    def levels(self, p, pose):
        """足元の三角形だけを補間する。同じ配置物の複数階も別々に扱う。"""
        q = self.local(p, pose)
        if (q < self.lo-EPS).any() or (q > self.hi+EPS).any(): return ()
        uv = np.einsum("ij,ijk->ik", q-self.origin, self.inverse)
        inside = (uv >= -EPS).all(axis=1) & (uv.sum(axis=1) <= 1+EPS)
        z = self.z0[inside] + np.einsum("ij,ij->i", uv[inside], self.dz[inside])
        return pose[2] + pose[4]*z

    def carry(self, p, start, end):
        a, b = sample(self.obj, start), sample(self.obj, end)
        local = self.local(p, a)
        return local @ rotz(b[3])[:2,:2].T * b[4] + b[:2], b[3]-a[3]


def create(world, p, t):
    objects = [o for o in world.objects if o.get("platform")]
    if not objects: return None
    parts = {v.name: v for v in world.parts}
    return Rider(world, [Deck(o, parts) for o in objects], p, t)


class Rider:
    """支持先が無いときは地面または空中。押し出しと歩行を終えた足元で支持先を選ぶ。"""
    def __init__(self, world, decks, p, t):
        self.world, self.decks = world, decks
        self.reset(p, t)

    def reset(self, p, t):
        self.deck = None
        self.z = float(self.world.height(*p))
        self.pos = np.array(p, float)
        self.airborne = False
        self.vz = 0.
        self.advance(p, t, 0.)

    def carry(self, p, start, end):
        if self.deck is None: return p, 0.
        return self.deck.carry(p, start, end)

    def advance(self, p, t, dt, launch=False):
        """一段で上がれる面と、上から横切った面だけを着地候補にする。"""
        floor = float(self.world.height(*p))
        previous = self.z
        if self.deck is not None:
            # 足場自体の昇降・拡縮を除いてから、歩行による段差を測る。
            a, b = sample(self.deck.obj, t-dt), sample(self.deck.obj, t)
            self.z = b[2] + (previous-a[2])*b[4]/a[4]
        if launch and not self.airborne:
            self.airborne, self.deck = True, None
            self.vz = math.sqrt(2*GRAVITY*.32)
        if self.airborne:
            self.z += self.vz*dt - .5*GRAVITY*dt*dt
            self.vz -= GRAVITY*dt
        elif self.deck is None:
            self.z = floor

        best, support = floor, None
        for deck in self.decks:
            pose = sample(deck.obj, t)
            for z in deck.levels(p, pose):
                if z < best-EPS: continue
                step = not self.airborne and abs(z-self.z) <= STEP+EPS
                if not step:
                    if self.z > z+EPS: continue
                    # 着地には前の足元と前の斜面を比較。新しく縁に入った場合は
                    # 同じ局所点を戻す。下から通り抜けた面には吸着しない。
                    old = sample(deck.obj, t-dt)
                    ref = old[2] + (z-pose[2])*old[4]/pose[4]
                    levels = deck.levels(self.pos, old)
                    height = min(levels, key=lambda h: abs(h-ref), default=ref)
                    # 隣の段を同じ斜面の続きと誤認しない。最大勾配で届かない
                    # 高低差なら、以前の位置にこの面は無かったものとする。
                    if height != ref:
                        delta = deck.local(p, pose) - deck.local(self.pos, old)
                        if abs(height-ref) > old[4]*np.linalg.norm(delta)*MAX_GRADE+EPS:
                            height = ref
                    if previous < height-EPS: continue
                if z > best+EPS or support is None or deck is self.deck:
                    best, support = z, deck

        self.pos[:] = p
        if support is not None or self.z <= floor+EPS:
            self.deck, self.z, self.vz, self.airborne = support, best, 0., False
        elif not self.airborne:
            # 歩いて縁を越えた。地面に瞬間移動させない。
            self.deck, self.vz, self.airborne = None, 0., True
