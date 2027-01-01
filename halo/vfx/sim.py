# Copyright (c) 2026 Lida
"""固定刻みの粒子と気体。位置と速度は世界軸、単位はmと秒。"""
import numpy as np
from scipy import fft, ndimage
from . import figure, motion, shape, solid, validate

HZ = 120


def sample(keys, t):
    x,y = zip(*keys)
    return float(np.interp(t,x,y))


def play_time(d,t):
    if d.get("step",1)>1:
        t = np.floor((t*d["fps"]+1e-8)/d["step"])*d["step"]/d["fps"]
    return sample(d["clock"],t) if "clock" in d else t


def animated(q,t):
    if "sequence" in q:
        frames=q["sequence"]
        index=min(len(frames)-1,int(max(0,t)/q.get("life",1)*len(frames)))
        q=dict(q,material=dict(q["material"],map=frames[index]))
    if not q.get("curves"):
        return q
    result = q.copy()
    for key,keys in q["curves"].items():
        if key.startswith("tilt_"):
            angles = list(result.get("tilt",[0,0,0]))
            angles["xyz".index(key[-1])] = sample(keys,t)
            result["tilt"] = angles
        else:
            result[key] = sample(keys,t)
    return result


def origin(q, t):
    o = np.array(q.get("origin", [0, 0, 0]), float)
    if "keys" in q:
        time, *xyz = np.array(q["keys"]).T
        return o + np.stack([np.interp(t, time, x) for x in xyz], axis=-1)
    return o


def divergence(v):
    return sum(x - np.roll(x, 1, i) for i, x in enumerate(v))


class Gas:
    """周期境界の圧力ポアソン方程式。輸送は外周で吸収し、反対側への染料の回り込みを防ぐ。"""
    xp = np
    def __init__(self, q):
        self.q = q
        self.pulses = []
        n = q.get("cells", 32)
        self.dx = q.get("span", 2.) / n
        self.grid = np.indices((n,)*3, dtype=np.float32)
        self.center = (n - 1) / 2
        self.local = (self.grid - self.center) * self.dx
        self.v = np.zeros_like(self.grid)
        self.d = np.zeros_like(self.grid[0])
        self.o = origin(q, 0)
        self.points = self.local.reshape(3, -1).T + self.o
        self.edge = np.clip(self.center - np.abs(self.grid - self.center).max(axis=0), 0, 2) / 2
        a = -4*np.sin(np.pi*fft.fftfreq(n))**2
        lap = a[:, None, None] + a[None, :, None] + a[None, None, :n//2+1]
        lap[0, 0, 0] = 1.
        self.inv = (1/lap).astype(np.float32)

    def project(self):
        # 後退差分の発散と前進差分の勾配を対にする
        p = fft.irfftn(fft.rfftn(divergence(self.v))*self.inv, s=self.d.shape, axes=(0, 1, 2))
        for i in range(3):
            self.v[i] -= np.roll(p, -1, i) - p

    def sample(self, points):
        ijk = ((points-self.o) / self.dx + self.center).T
        return np.stack([ndimage.map_coordinates(v, ijk, order=1) for v in self.v], axis=1)

    def advect(self, dt):
        upstream = self.grid - self.v*(dt/self.dx)
        for a in (*self.v, self.d):
            a[:] = ndimage.map_coordinates(a, upstream, order=1)*self.edge

    def step(self, t, dt):
        q, xp = self.q, self.xp
        self.advect(dt)
        self.d *= np.exp(-dt*q.get("cooling", 2))
        x, y, z = self.local
        if t < q.get("emit", .75):
            r = q.get("radius", .12)
            # 時間とともに揺れる噴出口。箱の下から約1/4の位置
            x0 = x - .48*r*np.sin(t*17)
            y0 = y - .38*r*np.cos(t*21)
            z0 = z + q.get("span", 2.)*.27
            jet = xp.exp(-((x0/r)**2 + (y0/r)**2 + (z0/r)**2)*.75)*self.edge
            self.d += (1-self.d)*jet*min(1., dt*32)
            a = q.get("swirl", 6)
            for i, (push, twist) in enumerate(zip(q.get("velocity", [0, 0, 2]), (-y0*a, x0*a, 0))):
                self.v[i] += (push + twist - self.v[i])*jet*min(1., dt*24)
        for source in q.get("jets", [])+self.pulses:
            # 積分区間と噴射の重なり。1刻みより短い噴射も取りこぼさない。
            start = source["t"]
            active = min(t+dt,start+source["duration"])-max(t,start)
            if active <= 0:
                continue
            dist2 = sum((a-b)**2 for a,b in zip(self.local,source["at"]))
            w = xp.exp(-dist2/source["radius"]**2)*self.edge
            self.d += (1-self.d)*w*min(1.,32*active)*source.get("dye",1.)
            for i,push in enumerate(source["velocity"]):
                self.v[i] += (push-self.v[i])*w*min(1.,24*active)
        self.v[2] += self.d*(q.get("lift", 8)*dt)
        if q.get("turbulence"):
            # 温かい領域に大小の渦を加え、その後まとめて圧力を解く
            a = dt*q["turbulence"]*xp.sqrt(self.d)
            for i, (j, k) in enumerate(((1, 2), (2, 0), (0, 1))):
                self.v[i] += a*(xp.sin(14*self.local[j]+9*t)*xp.cos(17*self.local[k]-13*t)
                                + .48*xp.sin(30*self.local[k]+21*t))
        self.project()


class Particles:
    def __init__(self, q, seed):
        self.q = q
        rng = np.random.default_rng(seed)
        n = q.get("count", 80)
        delay = shape.delays(q, rng.random(n)*q.get("emit", 0))
        self.birth = np.rint((delay + q.get("start", 0))*HZ).astype(int)
        self.lifetime = np.maximum(1, np.rint(q.get("life", 1)*shape.spread(q, "life", rng.uniform(.62, 1, n))*HZ))
        theta = rng.uniform(0, 2*np.pi, n)
        direction = np.stack([np.cos(theta), np.sin(theta), np.zeros(n)], axis=1)
        self.p = np.broadcast_to(origin(q, delay), (n, 3)).copy()
        self.p += direction * (q.get("radius", 0)*np.sqrt(rng.random((n, 1))))
        self.v = direction * rng.uniform(.18, 1, (n, 1))*q.get("speed", 2.)
        self.v[:, 2] += rng.uniform(.1, 1, n)*q.get("lift", 3.)
        if "shape" in q:
            move, self.v = shape.place(q, n, seed, delay)
            self.p = np.broadcast_to(origin(q, delay), (n, 3))+move
        self.v += q.get("velocity", [0, 0, 0])
        if "motion" in q:
            motion.begin(self, q, delay)
        self.width = shape.spread(q, "width", rng.uniform(.34, 1.2, n))*q.get("width", .018)
        self.stars = rng.random(n) < q.get("star", 0)
        self.history = [self.p.copy()]
        if "surface" in q:
            from .emit import sample_surface, positions
            m=q["surface"]
            self.face,self.bary=sample_surface(m["vertices"],m["faces"],n,rng)
            self.p+=positions(m,self.face,self.bary,self.birth/HZ)
            self.history[0][:]=self.p
        if q.get("children"):
            self.touched=np.zeros(n,bool)
        if "stream" in q or "turbulence" in q:
            from .drift import Drift
            self.drift = Drift(q,n,seed,self.birth,self.lifetime)
            self.drift.place(self.p)
            self.history[0][:] = self.p
        self.hits = 0
        self.wind = np.array(q.get("wind", [0, 0, 0]))
        self.g = np.array(q.get("gravity", [0, 0, -9.81]))
        if "floor" in q:
            self.p[:, 2] = np.maximum(self.p[:, 2], q["floor"])
            self.history[0][:] = self.p
        if "model" in q and solid.own(q["model"]):         # VX34
            solid.prepare(self, n)
        self.home = self.p.copy()                          # 生まれる場所。体の面から出すとき（skin.py）に引く

    def step(self, tick, gas):
        age = tick - self.birth
        live = (age >= 0) & (age < self.lifetime)
        q = self.q
        if q.get("children"):
            self.first_hits=()
        if live.any():
            p, v = self.p[live], self.v[live]
            before, hit = self.p[live], None
            dt = 1/HZ
            old = v.copy()
            if "field" in q:
                field=q["field"]
                delta=np.asarray(field.get("center",[0,0,0]))-p
                direction=delta/np.maximum(np.linalg.norm(delta,axis=1,keepdims=True),1e-8)
                v+=dt*(field.get("pull",0)*direction+
                       field.get("vortex",0)*np.cross(direction,[0,0,1]))
            if q.get("swirl"):
                a = q["swirl"]*dt
                c, s = np.cos(a), np.sin(a)
                v[:, :2] = v[:, :2] @ [[c, s], [-s, c]]
            v += self.g*dt
            if hasattr(self,"drift"):
                self.drift.push(np.flatnonzero(live),p,v,tick,dt)
            v += (self.wind-v)*(-np.expm1(-dt*q.get("drag", 0)))
            if gas and q.get("flow"):
                v += (gas.sample(p)-v)*(-np.expm1(-dt*q["flow"]))
            if "motion" in q:
                p += (old+v)*(.5*dt)*motion.pace(self, q, live, v, tick)
            else:
                p += (old+v)*(.5*dt)
            m=q.get("surface")
            if m and m.get("follow"):
                from .emit import positions
                args=m,self.face[live],self.bary[live]
                p+=positions(*args,(tick+1)/HZ)-positions(*args,tick/HZ)
            if q.get("follow"):
                t = tick*dt - q.get("start", 0)
                p += (origin(q, t+dt) - origin(q, t))*q["follow"]
            if "floor" in q:
                hit = p[:, 2] < q["floor"]
                if q.get("children"):
                    self.first_hits=np.flatnonzero(live)[hit & ~self.touched[live]]
                    self.touched[self.first_hits]=True
                self.hits += int(hit.sum())
                p[hit, 2] = q["floor"]
                v[hit, 2] = np.maximum(0, -v[hit, 2]*q.get("bounce", .35))
                v[hit, :2] *= 1-q.get("friction", .2)
            if "spiral" in q:                            # VX38 渦の道は式で決まる
                p = figure.spiral(q["spiral"], self.home[live], (tick+1-self.birth[live])/self.lifetime[live], origin(q, 0.))
                v = (p-before)*HZ
            self.p[live], self.v[live] = p, v
            if hasattr(self, "head"):
                solid.note(self, live, before, hit, tick)
        if q.get("trail"):
            self.history.append(self.p.copy())
            self.history = self.history[-(q["trail"]+1):]
        else:
            # 軌跡を描かない星も先端は毎刻の現在位置を使う。
            self.history[0] = self.p


class Simulation:
    def __init__(self, design, *, live_cuda=False):
        self.design = validate(design)
        self.live_cuda = live_cuda
        self.reset()

    def reset(self):
        self.tick = 0
        previous = getattr(self,"gas",None)
        self.gas = None
        self.clouds = {}
        self.cascade = None
        cascade=any(q.get("children") for q in self.design["layers"])
        for i, q in enumerate(self.design["layers"]):
            if not q.get("enabled", True):
                continue
            if q["type"] == "particles":
                from zlib import crc32
                fallback=crc32(q["name"].encode()) if cascade else i
                self.clouds[i] = Particles(q, [self.design["seed"], q.get("seed",fallback)])
            if q["type"] == "gas":
                if self.live_cuda:
                    from .gas_cuda import CudaGas
                    self.gas = previous or CudaGas(q)
                    self.gas.clear()
                else:
                    self.gas = Gas(q)

        if cascade:
            from .emit import Cascade
            self.cascade=Cascade(self)

    def seek(self, seconds):
        goal = round(seconds*HZ)
        if goal < self.tick:
            self.reset()
        while self.tick < goal:
            if self.gas and self.tick % 4 == 0:
                q = self.gas.q
                t = self.tick/HZ - q.get("start", 0)
                if 0 <= t < q.get("life", 1):
                    self.gas.step(t, 4/HZ)
                elif t >= q.get("life", 1):
                    self.gas.v[:] = 0
            for cloud in self.clouds.values():
                cloud.step(self.tick, self.gas)
            self.tick += 1
            if self.cascade:
                self.cascade.finish(self.tick)
        return self


def rotation(tilt):
    x, y, z = np.radians(tilt)
    a, b, c = np.cos([x, y, z])
    d, e, f = np.sin([x, y, z])
    return (np.array([[c,-f,0],[f,c,0],[0,0,1]]) @
            np.array([[b,0,e],[0,1,0],[-e,0,b]]) @
            np.array([[1,0,0],[0,a,-d],[0,d,a]]))


def orientation(q,t):
    tilt = rotation(q.get("tilt",[0,0,0]))
    if not q.get("orient"):
        return tilt
    keys = np.asarray(q["keys"],float)
    delta = np.diff(keys[:,1:],axis=0)
    valid = np.flatnonzero(np.linalg.norm(delta,axis=1)>1e-9)
    if not len(valid):
        return tilt
    # 停止中は直前の向き、開始前は最初の移動方向を保つ。
    i = max(0,np.searchsorted(keys[valid,0],t,side="right")-1)
    x = delta[valid[i]]
    x /= np.linalg.norm(x)
    y = np.cross(q.get("up",[0,0,1]),x)
    if np.linalg.norm(y)<1e-8:
        y = np.cross(np.eye(3)[np.argmin(abs(x))],x)
    y /= np.linalg.norm(y)
    return np.column_stack((x,y,np.cross(x,y))) @ tilt


def trim(q,t):
    if "draw_out" not in q:
        return 0.,1.
    left = np.clip((q.get("life",1)-t)/q["draw_out"],0,1)
    return (1-left,1.) if q.get("erase_from","start")=="start" else (0.,left)


def arc_shape(q, t):
    u = t / q.get("life", 1)
    r = q.get("radius", 1)*(1-q.get("growth", .8)*(1-u)**3)
    phi = np.linspace(*trim(q,t),257)
    sweep = q.get("sweep", 360)
    if "draw_in" in q:
        sweep *= 1 - (1-min(1., t/q["draw_in"]))**2
    theta = np.radians(q.get("angle", 0)+q.get("spin", 0)*t + sweep*phi)
    wave = .46*np.sin(theta*9+t*8)+.32*np.cos(17*theta-t*5)+.22*np.sin(theta*35+t*4)
    axis = np.stack([np.cos(theta), np.sin(theta), np.zeros_like(theta)], axis=1)
    axis = axis @ orientation(q,t).T
    radius = r*(1+q.get("jagged", 0)*wave)
    if "sides" in q:
        half = np.pi/q["sides"]
        local = np.radians(sweep*phi) % (2*half) - half
        radius *= np.cos(half)/np.cos(local)
    thickness = q.get("width", .055)*(1-u**2)
    if abs(sweep) != 360:
        thickness *= np.sin(np.pi*phi)**.7 * (.25+phi*1.35)
    return axis, radius, thickness, min(1, (1-u)*2.4)
