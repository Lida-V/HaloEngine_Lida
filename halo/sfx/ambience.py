# Copyright (c) 2026 Lida
"""風と草木の音。風の速さの移り変わりと、木の種類・大きさ・距離から計算する。

葉ずれ　広い葉は、当たり合って高いざわめきになる。風の速さの約2乗で強くなり、少し高くなる。
松風　　針葉は、葉の太さ約1 mm を過ぎる風の渦で鳴る。渦の回数 = 0.2 × 風速 ÷ 太さ で、風が強いほど高い。
草　　　太さ約2 mm の茎の渦と、低いこすれ。
突風は風下へ流れるので、木ごとに鳴る時刻がずれ、音が場面を通り過ぎる。
"""
import numpy as np
from .common import C, SR, put, rng, shaped, warped

LEAVES = ("広葉", "針葉", "草")
CALM = .35            # これより弱い風では葉が触れ合わない m/秒


def gusts(seed, seconds, speed, gust, rate=30):
    """風の速さの列。映像の風の指定が無い所で使う。→ (時刻, 速さ)"""
    n = max(8, int(seconds*rate)+2)
    m = max(256, 2*n)
    f = np.fft.rfftfreq(m, 1/rate)
    a = 1/(1+(f/.12)**2)**.85
    a[0] = 0
    x = np.fft.irfft(a*np.exp(2j*np.pi*rng(seed, 91).random(len(f))), m)[:n]
    x /= max(1e-9, np.sqrt(np.mean(x*x)))
    return np.arange(n)/rate, speed*np.exp(np.clip(gust*x*.7, -1.6, 1.1))


class Grain:
    """形の決まった雑音を1度だけ作り、木ごとにずらして使う。輪になっているので、どこから読んでも切れ目が無い"""
    def __init__(self, seed):
        self.seed, self.made = seed, {}

    def __call__(self, r, n, name, spectrum):
        m = int(2**np.ceil(np.log2(max(n, 5*SR))))
        if (name, m) not in self.made:
            self.made[name, m] = shaped(rng(self.seed, 98, len(self.made)), m, spectrum)
        x, i = self.made[name, m], int(r.integers(m))
        return np.concatenate([x[i:], x[:i]])[:n]


STEP = 120            # 風の強弱を求める刻み（標本）。ゆっくりした値なので、音の細かさでは計算しない


def coarse(n): return np.arange(n//STEP+2)*(STEP/SR)
def fine(v, n): return np.interp(np.arange(n), np.arange(len(v))*STEP, v)


def sway(r, k, hz=6., rate=SR/STEP):
    """枝葉のゆっくりしたふるえ（実効値1）"""
    m = max(64, 2*k)
    f = np.fft.rfftfreq(m, 1/rate)
    a = 1/(1+(f/hz)**4)**.5
    a[0] = 0
    x = np.fft.irfft(a*np.exp(2j*np.pi*r.random(len(f))), m)[:k]
    return x/max(1e-9, np.sqrt(np.mean(x*x)))


def plant(r, wind, leaf, height, noise, n):
    """1本（草は1か所）から 1 m での音圧。wind はその場所の風の速さ（STEP の刻み）"""
    w = np.maximum(0, wind-CALM)
    size = np.sqrt(height/8)
    if leaf == "針葉":
        g = fine((w/3)**2*size, n)
        x = .0125*g*warped(r, np.cumsum(fine(np.clip(.2*wind/.001, 120, 5000), n))/SR, 1.5)
        return x+.0022*g*noise(r, n, "針", lambda f: (f/2600)**2/(1+(f/2600)**2)**2.2)
    if leaf == "草":
        g = fine((w/3)**1.8, n)
        x = .0030*g*warped(r, np.cumsum(fine(np.clip(.2*wind/.002, 90, 2500), n))/SR, 1.1)
        return x+.0024*g*noise(r, n, "茎", lambda f: (f/2700)**2/(1+(f/2700)**2)**2.3)
    up = np.clip(w/6, 0, 1)
    low, top = (noise(r, n, c, lambda f, c=c: (f/c)**1.6/(1+(f/c)**2)**2.3) for c in (1300, 2900))
    g = .0165*(w/3)**2.1*size*np.exp(.32*sway(r, len(w)))                # 葉の房が、秒に数回ずつふるえる
    return fine(g*np.sqrt(1-up), n)*low+fine(g*np.sqrt(up+.25), n)*top


def breeze(seed, n, wind):
    """耳元と地面を過ぎる風そのもの"""
    out = np.zeros((n, 2))
    for c in range(2):
        r = rng(seed, 93, c)
        s = shaped(r, n, lambda f: (f/55)**2/(1+(f/55)**2)/(1+(f/170)**2.2))
        t = shaped(r, n, lambda f: (f/300)**2/(1+(f/300)**2)/(1+(f/900)**3))
        out[:, c] = .0042*fine((wind/4)**2, n)*s+.0012*fine((wind/4)**2.6, n)*t
    return out


def bed(seed, seconds, t, speed, plants, ears=None, flow=(1., 0.), near=6, air=True):
    """場面の環境音 (n,2)。speed は時刻 t の風速。
    plants: [dict(pos=(x,y), leaf, height)]。ears(秒) → (耳の (x,y), 右の向き (x,y))。近い near 本は1本ずつ、残りは広がりとしてまとめる"""
    n = int(round(seconds*SR))
    ears = ears or (lambda s: (np.zeros(2), np.array([0., -1.])))
    clock = np.linspace(0, seconds, max(2, int(seconds*30)))
    E = [ears(s) for s in clock]
    eye, right = np.array([e[0][:2] for e in E], float), np.array([e[1][:2] for e in E], float)
    mean = max(1., float(np.mean(speed)))
    flow = np.asarray(flow, float)[:2]
    flow = flow/max(1e-9, np.linalg.norm(flow))
    slow = coarse(n)
    blow = lambda late: np.interp(slow-late, t, speed)
    out, noise = breeze(seed, n, blow(0)) if air else np.zeros((n, 2)), Grain(seed)
    rows = []
    for i, p in enumerate(plants):
        v = np.asarray(p["pos"], float)[:2]-eye
        d = np.sqrt((v*v).sum(1)+(.45*p["height"])**2)
        rows.append((float(d.mean()), i, v, d, p))
    rows.sort(key=lambda r: r[:2])
    for far, i, v, d, p in rows[:near]:
        late = float(np.clip((v[0]@flow)/mean, -8, 8))
        x = plant(rng(seed, 94, i), blow(late), p["leaf"], p["height"], noise, n)
        pan = np.clip((v*right).sum(1)/d, -1, 1)*.8
        for c, s in enumerate((-1, 1)):
            out[:, c] += x*fine(np.interp(slow, clock, np.sqrt(1+s*pan)/d), n)
    for leaf in LEAVES:                                                  # 遠くの草木。左右で別々のざわめき
        rest = [r for r in rows[near:] if r[4]["leaf"] == leaf]
        if rest:
            power = np.sqrt(sum(r[4]["height"]/8/r[0]**2 for r in rest))
            k = np.exp(-np.mean([r[0] for r in rest])/90)                # 空気と木々で高い音から消える
            for c in range(2):
                out[:, c] += power*k*plant(rng(seed, 95, c, LEAVES.index(leaf)), .5*(blow(-1.3)+blow(1.7)), leaf, 8., noise, n)
    return out


def scatter(seed, leaf, count, inner, outer, height):
    """場所の名前だけが決まっているときの、まわりの草木"""
    r = rng(seed, 97)
    a, d = r.random(count)*2*np.pi, np.sqrt(r.uniform(inner**2, outer**2, count))
    return [dict(pos=(float(x*np.cos(y)), float(x*np.sin(y))), leaf=leaf, height=float(h)) for x, y, h in zip(d, a, r.uniform(.7, 1.25, count)*height)]


# 立体音響の場所の名前 → 風（m/秒, 強弱）と草木（種類, 数, 内側 m, 外側 m, 高さ m）
AROUND = {"forest": ((2.3, .5), (("広葉", 30, 11, 45, 10.), ("草", 14, 3, 14, .5))), "field": ((2.8, .55), (("草", 40, 2, 30, .6),)),
          "valley": ((4., .6), (("針葉", 16, 25, 90, 14.), ("草", 12, 3, 20, .5))), "snowfield": ((3., .5), ()),
          "street": ((1.6, .4), ()), "arena": ((2., .45), ())}


def wind(q):
    """単体で作る風と草木の音"""
    n = int(q["seconds"]*SR)
    t, v = gusts(q["seed"], q["seconds"]+2, q["wind"], q["gust"])
    plants = scatter(q["seed"], q["leaf"], q["count"], q["near"], q["near"]*4+4, q["height"]) if q["count"] else []
    x = bed(q["seed"], q["seconds"], t, v, plants)
    if not q["loop"]:
        s = np.arange(n)/SR
        x *= (np.clip(s/min(.5, q["seconds"]*.2), 0, 1)*np.clip((q["seconds"]-s)/min(.8, q["seconds"]*.3), 0, 1))[:, None]
    return dict(x=x, mark=0., wind_max=round(float(v.max()), 2))


TREES = {"tree": ("広葉", 6.5), "cherry": ("広葉", 5.6), "pine": ("針葉", 9.)}


def scene(world, spec, place, plan, seconds, seed=1):
    """場面の風と草木、足りなければ場所の名前から、環境音を作る → (音 (標本,2) か None, 要約)。
    world.wind があればその風を使う（布や髪を動かす風と同じ列）"""
    from ..move.sway import wind_at
    (speed, gust), kinds = AROUND.get(place, ((0., .5), ()))
    plants = [dict(pos=(o["x"], o["y"]), leaf=TREES[o["type"]][0], height=TREES[o["type"]][1]*o.get("scale", 1.))
              for o in getattr(world, "objects", ()) if o.get("type") in TREES]
    if getattr(getattr(world, "ground", None), "type", None) == "grass":
        plants += scatter(seed+1, "草", 24, 2, 18, .5)
    if not plants:
        for i, (leaf, count, a, b, h) in enumerate(kinds):
            plants += scatter(seed+2+i, leaf, count, a, b, h)
    w = (spec or {}).get("wind")
    flow = (1., 0.)
    if w and w.get("speed"):
        t = np.arange(int(seconds*30)+3)/30
        v = wind_at(w, t)
        speed = np.linalg.norm(v, axis=1)
        flow = v.mean(0)[:2]
    elif speed:
        t, speed = gusts(seed, seconds, speed, gust)
    else:
        return None, None

    def ears(s):
        f = int(np.clip(s*plan.fps, 0, plan.F-1))
        c = next((c for c in plan.cams if f < c.start+c.n), plan.cams[-1])
        return c.eye[f-c.start], c.view[f-c.start][0, :3]
    x = bed(seed, seconds, t, speed, plants, ears, flow)
    n = len(x)
    k = min(n//2, int(.25*SR))
    x[:k] *= (np.arange(k)/k)[:, None]
    x[n-k:] *= (np.arange(k, 0, -1)/k)[:, None]
    return x, dict(plants=len(plants), wind_mean=round(float(np.mean(speed)), 2), wind_max=round(float(np.max(speed)), 2), place=place)


def level(x, gain=1.):
    """場面の音の後ろへ置く大きさにそろえる。強い風ほど大きいが、差は縮める"""
    e = float(np.sqrt(np.mean(x**2)))
    db = 20*np.log10(max(e, 1e-9)/2e-5)
    return x*gain*10**((-49+.45*(np.clip(db, 20, 90)-48))/20)/max(e, 1e-12)
