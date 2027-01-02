"""Collision proxies for the two poses of a rigid world part."""
import math
import numpy as np
from .story import available


class Footprint:
    """Vertical prism around a projected convex hull, with rounded player clearance."""
    def __init__(self, vertices):
        from scipy.spatial import ConvexHull
        self.lo, self.hi = vertices.min(0), vertices.max(0)
        points = np.unique(vertices[:,:2],axis=0)
        if len(points)>2:
            if np.linalg.matrix_rank(points - points[0]) == 2:
                points = points[ConvexHull(points).vertices]
            else:
                points = points[[0,-1]]
        self.points = points
        self.edges = np.roll(points,-1,axis=0)-points
        self.sq = np.maximum(np.einsum("ij,ij->i", self.edges,self.edges),1e-24)
        self.out = self.edges[:,::-1]*[1,-1]/np.sqrt(self.sq[:,None])
        if len(points)==1:
            self.out[0] = (1,0)

    def push(self, p, radius, bottom, height):
        x,y = p
        if (bottom >= self.hi[2] or bottom+height <= self.lo[2]
                or x < self.lo[0]-radius or x > self.hi[0]+radius
                or y < self.lo[1]-radius or y > self.hi[1]+radius):
            return p
        delta = p-self.points
        if len(delta)>2:
            side = np.einsum("ij,ij->i",delta,self.out)
            i = side.argmax()
            if side[i] <= 0:
                return p + self.out[i]*(radius-side[i])
        t = np.clip(np.einsum("ij,ij->i",delta,self.edges)/self.sq,0,1)
        gap = delta - self.edges*t[:,None]
        i = np.einsum("ij,ij->i",gap,gap).argmin()
        d = math.hypot(*gap[i])
        if d >= radius-1e-10:
            return p
        return p + (gap[i]/d if d>1e-10 else self.out[i])*(radius-d)


class Hinges:
    def __init__(self, world, interaction):
        from ..world.contacts import Contacts
        from ..core.geom import Tree
        from .scene import rotate
        self.contacts = Contacts(world)
        # Contacts.seek updates transforms for platforms and tracked objects. Keep the
        # camera on the same timeline as the new collision provider.
        if world.contacts is not None:
            self.contacts.poses = world.contacts.poses
        self.poses = []
        self.active = []
        parts = {q["part"] for q in interaction.config["hinges"]}
        self.skip = set()
        for obj in world.objects:
            names = {name for name,a,b in obj.get("spans",()) if a<b}
            if not names & parts:
                continue
            if obj.get("keys") or obj.get("platform"):
                raise ValueError(f"game.scene.hinges: moving object {obj['key']}")
            if "circle_span" in obj:
                # A separate lid must not remove the base's collider.
                if names <= parts:
                    self.skip.update(range(*obj["circle_span"]))
        for i in self.skip:
            self.contacts.z[i] = (math.inf,math.inf)
        for q in interaction.config["hinges"]:
            part = interaction.parts[q["part"]]
            opened = interaction.rotated[part.name] = rotate(part.V,q)
            poses = [(Footprint(v),Tree(v,part.T)) for v in (part.V,opened)]
            self.poses.append((q,poses))
        self.contacts.hinges = self

    def select(self, values):
        self.active = [pair[available(q,values,{})] for q,pair in self.poses]

    def push(self,p,radius,height,lift):
        bottom = self.contacts.ground.height(*p)+lift
        for footprint,_ in self.active:
            p = footprint.push(p,radius,bottom,height)
        return p

    def ray(self,origin,direction,limit):
        return min(float(tree.ray(origin,direction,limit)[0]) for _,tree in self.active)
