"""近接する布の点を肌の三角形に対応付けて双方向に解く。世界座標、m。"""
import numpy as np
from ..core.geom import Tree, unit
from ..core.coords import mm_to_m, m_to_mm
from ..motion_studio.muscle_shape import _array


def dot(a, b):
    return np.einsum("ij,ij->i", a, b)


def scatter(ids, values, n):
    return np.column_stack([np.bincount(ids, v, minlength=n) for v in values.T])


def clip(v, limit):
    return v * np.minimum(1., np.asarray(limit)/np.maximum(np.linalg.norm(v, axis=1), 1e-15))[:, None]


def number(options, name, default, low, high):
    value = float(_array(options.get(name, default), name, ()))
    if not low <= value <= high:
        raise ValueError(f"{name} は {low}〜{high} です")
    return value


class Volume:
    """開いた肌でも境界を固定すれば、各三角が掃いた符号付き体積を加算できる。"""
    def __init__(self, x, tri, mobility, weights=None):
        self.faces = tri
        self.n = len(x)
        self.mobility = mobility
        self.active = np.flatnonzero(mobility>0)
        self.weights = np.ones((1,len(self.active))) if weights is None else weights
        self.a, b, c = x[tri].transpose(1, 0, 2)
        self.u, self.v = b-self.a, c-self.a
        self.start = np.cross(self.u, self.v)

    def measure(self, delta):
        # 直線補間した辺の外積は二次式なので、0、1/2、1での積分が厳密。
        a, b, c = delta[self.faces].transpose(1, 0, 2)
        u, v = self.u+b-a, self.v+c-a
        end = np.cross(u, v)
        area = self.start + np.cross(self.u+u, self.v+v) + end
        # 頂点ごとの面積ベクトルを各部位へ配分する。胸の減少を腰で補わない。
        gradient = scatter(self.faces.ravel(), np.repeat(area/36,3,axis=0),self.n)[self.active]
        return self.weights @ dot(gradient,delta[self.active]), end, gradient

    def project(self, delta):
        error, _, gradient = self.measure(delta)
        direction = gradient * self.mobility[self.active,None]
        gram = (self.weights*dot(gradient,direction)) @ self.weights.T
        multiplier = np.linalg.lstsq(gram,error,rcond=1e-8)[0]
        delta[self.active] -= direction*(multiplier @ self.weights)[:,None]


def bind(skin, tri, cloth, mobility, reach):
    """静止形状で対応を固定。反対側の部品を拾わないよう全身から最近面を選ぶ。"""
    tree = Tree(skin, tri)
    p, face = tree.near(cloth)
    t = tri[face]
    a, b, c = skin[t].transpose(1, 0, 2)
    e, f, u = b-a, c-a, p-a
    ee, ef, ff = dot(e,e), dot(e,f), dot(f,f)
    det = ee*ff - ef*ef
    inv = 1 / np.maximum(det, 1e-24)
    v = (dot(u,e)*ff-dot(u,f)*ef)*inv
    w = (dot(u,f)*ee-dot(u,e)*ef)*inv
    bary = np.maximum(0, np.column_stack((1-v-w, v, w)))
    bary /= bary.sum(1)[:, None]
    strength = dot(mobility[t], bary)
    ids = np.flatnonzero((det > 1e-20) & (np.linalg.norm(cloth-p,axis=1) <= reach)
                         & (strength > .001))
    return ids, t[ids], bary[ids], strength[ids]


def protect(points, faces, delta, budget):
    """薄い縁が潰れるとき、元の面に投影した面積の勾配に沿って最小限だけ開く。"""
    t = faces[(budget[faces]>0).any(axis=1)]
    a,b,c = points[t].transpose(1,0,2)
    ref = np.cross(b-a,c-a)
    area = np.linalg.norm(ref,axis=1)
    normal = unit(ref)
    changed = set()
    for _ in range(12):
        a,b,c = (points[t]+delta[t]).transpose(1,0,2)
        current = dot(normal,np.cross(b-a,c-a))
        bad = np.flatnonzero((area>1e-12) & (current<area*.08))
        if not len(bad):
            break
        changed.update(bad)
        ids = t[bad]
        edges = np.stack((b[bad]-c[bad], c[bad]-a[bad], a[bad]-b[bad]),axis=1)
        g = np.cross(edges,normal[bad,None,:])
        g *= (budget[ids]>0)[:,:,None]
        step = (area[bad]*.1-current[bad])/np.maximum((g*g).sum(axis=(1,2)),1e-24)
        affected, index, count = np.unique(ids.ravel(),return_inverse=True,return_counts=True)
        correction = scatter(index,(g*step[:,None,None]).reshape(-1,3),len(affected))
        delta[affected] = clip(delta[affected]+correction/count[:,None],budget[affected])
    a,b,c = (points[t]+delta[t]).transpose(1,0,2)
    if (dot(normal,np.cross(b-a,c-a)) < 0).any():
        raise ValueError("衣装の面が反転します。変位上限または強さを下げてください")
    return len(changed)


class Contact:
    """投影を同じ面の点に分配。摩擦の上限はこの刻みの法線補正量に比例する。"""
    def __init__(self, skin, faces, cloth, mobility, options, cloth_faces=None):
        if not isinstance(options, dict) or options.keys()-{
                "reach_mm", "gap_mm", "friction", "share", "limit_mm", "iterations"}:
            raise ValueError("接触設定を確認してください")
        self.gap = mm_to_m(number(options,"gap_mm",2,0,15))
        reach = mm_to_m(number(options,"reach_mm",12,.1,60))
        if self.gap > reach:
            raise ValueError("gap_mm は reach_mm 以下にしてください")
        self.mu = number(options,"friction",0,0,2)
        self.share = number(options,"share",.3,0,1)
        self.limit = mm_to_m(number(options,"limit_mm",8,.01,40))
        self.iterations = options.get("iterations", 8)
        if type(self.iterations) is not int or not 1 <= self.iterations <= 64:
            raise ValueError("iterations は1〜64の整数です")
        self.ids, t, self.b, self.strength = bind(skin, faces, cloth, mobility, reach)
        if not len(t):
            raise ValueError("指定領域と衣装の近接点がありません。対象部品と reach_mm を確認してください")
        self.t = t
        self.cloth_faces = cloth_faces
        a,b,c = skin[t].transpose(1,0,2)
        rest = self.relative(skin,cloth[self.ids])
        self.clearance = np.minimum(dot(rest,unit(np.cross(b-a,c-a))), self.gap)
        self.m = mobility[t]*self.b
        self.normalizer = np.maximum(1, np.bincount(t.ravel(), self.b.ravel(), minlength=len(skin)))
        self.previous = None

    def relative(self, x, y):
        return y - np.einsum("ij,ijk->ik", self.b, x[self.t])

    def solve(self, x, cloth, delta, volume, cap, pressure=None):
        y = cloth[self.ids]
        a,b,c = x[self.t].transpose(1,0,2)
        n = unit(np.cross(b-a,c-a))
        valid = dot(n,n) > .99
        base = self.relative(x,y)
        # 元から重なる裏地は、静止時から増えた食い込みを対象とする。
        initial = dot(base,n)
        # 領域の端では接触による押し込みも弱める。肌から離れた布は引き戻さない。
        target = np.minimum(self.gap, initial + np.maximum(0., self.clearance-initial)*self.strength)
        tangent = unit(b-a)
        basis = np.stack((tangent, np.cross(n,tangent), n), axis=1)
        old = None if self.previous is None else np.einsum("ijk,ij->ik", basis,self.previous)
        free = delta.copy()
        dy = np.zeros_like(y)
        if pressure is not None:
            # 指に押された衣装の内側も、対応する肌の三角形と一緒に動かす。
            dy = clip(np.einsum("ij,ijk->ik",self.b,pressure[self.t]),
                      np.minimum(cap,self.limit*self.strength))
        push = np.zeros_like(initial)
        drag = np.zeros_like(y)
        for _ in range(self.iterations):
            rel = base + self.relative(delta,dy)
            depth = np.where(valid, np.maximum(target-dot(rel,n), 0.), 0.)
            push += depth
            correction = depth[:,None]*n
            if self.mu and old is not None:
                slip = rel-old
                slip -= dot(slip,n)[:,None]*n
                updated = clip(drag-slip, self.mu*push)
                correction += updated-drag
                drag = updated
            # 同一頂点への多数の押し戻しを正規化し、UV継ぎ目も一緒に処理する。
            impulse = self.m[:,:,None]*correction[:,None,:]
            dx = scatter(self.t.ravel(),impulse.reshape(-1,3),len(x))
            delta -= self.share*dx/self.normalizer[:,None]
            dy += (1-self.share)*correction
            dy = clip(dy, self.limit*self.strength)
            if volume is not None:
                volume.project(delta)
            delta[:] = clip(delta, cap)
        out = np.zeros_like(cloth)
        out[self.ids] = dy
        guarded = 0
        if self.cloth_faces is not None:
            budget = np.zeros(len(cloth))
            budget[self.ids] = self.limit*self.strength
            guarded = protect(cloth,self.cloth_faces,out,budget)
            dy = out[self.ids]
        final = base + self.relative(delta,dy)
        self.previous = np.einsum("ijk,ik->ij",basis,final)
        distance = dot(final,n)
        return out, dict(active=int((push>1e-10).sum()), guarded=guarded, skipped=int((~valid).sum()),
                         friction_mm=m_to_mm(np.linalg.norm(dy-dot(dy,n)[:,None]*n,axis=1).max()),
                         skin_response_mm=m_to_mm(np.linalg.norm(free-delta,axis=1).max()),
                         cloth_mm=m_to_mm(np.linalg.norm(dy,axis=1).max()),
                         baseline_mm=m_to_mm(max(0.,-initial.min())),
                         penetration_mm=m_to_mm(max(0.,-distance.min())),
                         residual_mm=m_to_mm(max(0.,(target-distance).max())))
