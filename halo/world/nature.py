# Copyright (c) 2026 Lida
"""自然の部品：木・岩・水晶・花・草。どれも原点に立つ見本（Mesh）を返す。lod 0=近く 1=中 2=遠く 3=森"""
from . import seasons
from .mesh import *


def _dirs(n, rng, lo=-1.):
    """球の上にほぼ均等な向き。lo より下は使わない"""
    k = np.arange(n) + .5; z = 1 - k / n * (1 - lo); a = np.pi * (1 + 5 ** .5) * k + rng.uniform(0, 6.28); r = np.sqrt(np.maximum(1 - z * z, 0)); return np.c_[r * np.cos(a), r * np.sin(a), z]


LEAF = ((-1, 0, 0), (-.42, .40, -.06), (.28, .36, .04), (1.05, 0, .30), (.28, -.36, .04), (-.42, -.40, -.06))   # 葉1枚：付け根・左右のふくらみ・垂れた先
def puffs(m, cen, rad, sub, col, rng, leaves=0, leaf=.16, squash=.86, cool=(.72, .80, .95), mid=None, H=None, vary=.05):
    """葉の塊。cen (k,3)・rad (k,)。葉の面は塊の法線を借りるので、陰影が塊ごとにまとまる"""
    S, T = ico(sub); k = len(cen); mid = cen.mean(0) if mid is None else mid; lo, hi = H or (cen[:, 2].min() - rad.max(), cen[:, 2].max() + rad.max()); col = color(col)
    d = S[None] * (1 + .10 * np.sin(S @ rng.normal(0, 3.2, (3, k)) + rng.uniform(0, 6, k)).T[..., None]); V = cen[:, None] + d * rad[:, None, None] * [1, 1, squash]
    def shade(P, j): h = np.clip((P[..., 2] - lo) / (hi - lo), 0, 1)[..., None]; warm = np.array([1.13, 1.08, .92]); cold = np.array(cool); return col * (cold + (warm - cold) * h) * j
    jit = 1 + rng.uniform(-vary, vary, (k, 1, 1)); o = m.raw(V.reshape(-1, 3), (T[None] + np.arange(k)[:, None, None] * len(S)).reshape(-1, 3), "puff", (shade(V, jit) * (.90 if leaves else 1)).reshape(-1, 3), ink=0, wind=np.repeat(np.c_[np.zeros(k), np.full(k, .25), np.zeros(k), rng.random(k)], len(S), 0))
    if not leaves: return
    w = rad ** 2; own = rng.choice(k, leaves, p=w / w.sum()); vi = rng.integers(0, len(S), leaves); P = V[own, vi] + rng.normal(0, 1, (leaves, 3)) * rad[own, None] * .13; n = unit((P - cen[own]) / [1, 1, squash]); hid = np.zeros(leaves, bool)
    for q in range(k): hid |= (np.linalg.norm((P - cen[q]) / (rad[q] * np.array([1, 1, squash])), axis=1) < .90) & (own != q)
    P, n, own, vi = P[~hid], n[~hid], own[~hid], vi[~hid]; c = len(P); f = unit(n + rng.normal(0, .55, (c, 3))); a = unit(np.cross(f, rng.normal(0, 1, (c, 3)))); b = np.cross(f, a); s = leaf * rng.uniform(.65, 1.35, (c, 1)); P = P + n * s * .25; g = o + own * len(S) + vi
    L = np.stack([P + a * s * x + b * s * y - f * s * z for x, y, z in LEAF], 1); i = np.arange(c)[:, None] * 6; T = np.concatenate([i + t for t in ([0, 1, 5], [1, 2, 4], [1, 4, 5], [2, 3, 4])]); u = np.where(rng.random((c, 1, 1)) < .4, rng.uniform(1.05, 1.22, (c, 1, 1)), rng.uniform(.84, 1., (c, 1, 1))); m.raw(L.reshape(-1, 3), T, "leaf", (shade(L, jit[own] * u)).reshape(-1, 3), G=np.repeat(-1 - g, 6), ink=0, wind=np.c_[np.zeros(c * 6), np.tile([.2, .5, .8, 1., .8, .5], c), np.zeros(c * 6), np.repeat(rng.random(c), 6)])


def trunk(m, H, r, col, rng, n, lean=.05, top=.72, branches=(), flare=True):
    """幹と枝。branches: 枝先の列"""
    z = np.linspace(0, top, 7 if n > 6 else 4); w = rng.normal(0, lean, (2, 2)); P = np.c_[(w[0, 0] * np.sin(z * 4) + w[0, 1] * z) * H, (w[1, 0] * np.sin(z * 3.4) + w[1, 1] * z) * H, z * H]; P[0, 2] = -.35; rr = r * (1 - .62 * z / top); rr[0] *= 1.75 if flare else 1.1; col = color(col)
    def bark(V): return col * (.80 + .35 * np.clip(V[:, 2:] / (H * .5), 0, 1))
    V, F = tube(P, rr, n)
    if flare and n > 6: a = np.arctan2(V[:, 1], V[:, 0]); k = np.clip(1 - V[:, 2] / (H * .10), 0, 1); V[:, :2] *= (1 + .35 * k * np.maximum(0, np.cos(a * 5 + rng.uniform(0, 6))))[:, None]
    m.add(V, F, "bark", bark(V), angle=70)
    for b in branches:
        s = rng.uniform(.50, .74); A = np.array([np.interp(s * top * H, P[:, 2], P[:, k]) for k in range(3)]); b = np.asarray(b); mid = A * .5 + b * .5 + [0, 0, -.06 * np.linalg.norm(b - A)]; q = np.linspace(0, 1, 5)[:, None]; V, F = tube((1 - q) ** 2 * A + 2 * q * (1 - q) * mid + q * q * b, r * np.linspace(.42, .10, 5), max(5, n - 3)); m.add(V, F, "bark", bark(V), angle=70)
    return P


def tree(k, seed, lod, cherry=False):
    """広葉樹・桜"""
    rng = np.random.default_rng(1000 + seed); m = Mesh(); H = k["height"]; f = k["full"]; a, b = ((.47, .19) if cherry else (.36, .27)); a, b = a * H * f, b * H * f; mid = np.array([0, 0, H * (.70 if cherry else .66)]); n = (26 if cherry else 24, 15, 6, 2)[lod]
    d = _dirs(n, rng, -.55); cen = mid + d * [a, a, b] * rng.uniform(.62, .98, (n, 1)); rad = H * f * rng.uniform(.095, .150, n) * (1, 1.2, 1.6, 2.1)[lod]
    if lod < 2: cen, rad = np.r_[cen, [mid]], np.r_[rad, b * .92]
    if lod == 3: cen, rad = np.array([mid, mid + [a * .35, 0, b * .5]]), np.array([a * .85, a * .6])
    bare = k.get("_bare")       # 冬の裸木（world/seasons.py）。近くは枝、遠くは細い三角のほうき形
    if bare and lod < 2:
        r = .042 * H ** .92; tips = cen[:n]
        trunk(m, H, r, k["trunk"], rng, (12, 8)[lod], branches=tips[::(1, 2)[lod]], flare=True)
        seasons.twigs(m, np.array([0, 0, H * .45]), tips[::(1, 2)[lod]], r, color(k["trunk"]) * 1.15, rng, tube)
        return m
    if bare:
        V, F = tube([[0, 0, -.35], [0, 0, H * .5]], np.array([.05, .03]) * H * .7, 4, False); m.add(V, F, "bark", k["trunk"], orient=False)
        seasons.broom(m, H, a, b, (0, 0, 46, 20)[lod], rng)
        return m
    size = .034 * H ** .5 * (1.15 if cherry else 1.4); puffs(m, cen, rad, (2, 1, 1, 0)[lod], k["color"], rng, leaves=(6200, 1700, 110, 0)[lod], leaf=size * (1, 1.7, 3.2, 1)[lod], mid=mid, cool=(1.0, .86, .80) if cherry else (.72, .80, .95))
    if lod < 3: trunk(m, H, .042 * H ** .92, k["trunk"], rng, (12, 8, 5)[lod], branches=cen[np.argsort(cen[:n, 2])[:(8, 5, 0)[lod]]] if lod < 2 else (), flare=lod < 2)
    else: V, F = tube([[0, 0, -.3], [0, 0, mid[2]]], .03 * H, 4, False); m.add(V, F, "bark", k["trunk"], orient=False)
    return m


def fir(k,seed,lod):
    """針葉樹の主枝と下垂する側枝。雪が上面にだけ残るよう葉束に稜線を作る。"""
    from .riverside import _sticks
    rng=np.random.default_rng(seed+431)
    m=Mesh()
    h=k["height"]
    count=119 if not lod else 70
    z=np.sort(rng.uniform(.136,.983,count))
    angle=np.arange(count)*2.39996+rng.uniform(-.28,.28,count)
    outward=np.c_[np.cos(angle),np.sin(angle),np.zeros(count)]
    side=np.c_[-np.sin(angle),np.cos(angle),np.zeros(count)]
    lean=rng.uniform(-.034,.034,size=2)
    start=h*z[:,None]*np.r_[lean,1.]
    tr=np.linspace(-.025,1.,13)
    wood=color(k["trunk"])
    m.add(*tube(tr[:,None]*h*np.r_[lean,1.],h*(.021-.020*tr),9),"bark",wood,orient=False)
    length=(.028+.21*(1-z)**.78)*h*k["full"]*rng.uniform(.65,1.23,count)
    end=start+length[:,None]*(outward+np.c_[np.zeros((count,2)),rng.uniform(-.45,.04,count)+.22*z])
    if lod==0:
        _sticks(m,start,end,length*.019,length*.002,np.broadcast_to(wood,(count,1,3)),4)
    strands=18 if not lod else 10
    frac=np.linspace(.02,.98,strands)[None,:,None]
    tangent=(end-start)[:,None,:]
    root=start[:,None,:]+frac*tangent
    alt=np.where(np.arange(strands)%2==0,1.,-1.)[None,:,None]
    dist=length[:,None,None]*(.196+.35*(1-frac))*rng.uniform(.73,1.32,(count,strands,1))
    tip=root+dist*(side[:,None,:]*alt*.61+outward[:,None,:]*.83+[0,0,-.57])
    mid=root*.55+tip*.45
    width=dist*outward[:,None,:]*(.39 if not lod else .52)
    ridge=mid+dist*[0,0,.31]
    v=np.stack((root,mid+width,tip,mid-width,ridge),2).reshape(-1,3)
    t=np.arange(count*strands)[:,None]*5+[0,1,4,1,2,4,2,3,4,3,0,4]
    t=t.reshape(-1,3)
    rev=np.cross(v[t[:,1]]-v[t[:,0]],v[t[:,2]]-v[t[:,0]])[:,2]<0
    t[rev]=t[rev,::-1]
    tint=rng.uniform(.35,1.22,(count,strands,1))*color(k["color"])*(.54+.46*z[:,None,None])
    colors=(tint[:,:,None,:]*np.array([.54,.93,1.22,.83,1.11])[None,None,:,None]).reshape(-1,3)
    if k.get("frost"):
        amount=rng.uniform(.34,1.,(count,strands,1,1))*np.array([.21,.53,.24,.53,1.])[None,None,:,None]
        colors+=amount.reshape(-1,1)*(color("#edf2ff")-colors)
    m.raw(v,t,"leafsolid",colors,ink=0)
    return m


def pine(k, seed, lod):
    """針葉樹：垂れた枝の段を重ねる"""
    rng = np.random.default_rng(2000 + seed); m = Mesh(); H = k["height"]; col = color(k["color"]); n = (13, 9, 5, 2)[lod]; c = (26, 16, 9, 4)[lod]; base = .13 if lod < 3 else .06; z = np.linspace(base, .90, n) ** .95
    if lod < 3: trunk(m, H, .026 * H ** .95, k["trunk"], rng, (10, 7, 5)[lod], lean=.008, top=.93, flare=lod < 2)
    for i, q in enumerate(z):
        R = H * .25 * k["full"] * (1 - q) ** .82 + H * .012; dz = H * (1.75 * (.9 - base) / n + .03); a = np.arange(2 * c) * np.pi / c + rng.uniform(0, 6); out = np.where(np.arange(2 * c) % 2 == 0, 1., .70) * (1 + rng.uniform(-.10, .10, 2 * c)); u = np.array([.06, .42, 1.]); rows = []
        for t in u: rows.append(np.c_[np.cos(a) * R * (t if t < .9 else 1) * (out if t > .3 else 1), np.sin(a) * R * (t if t < .9 else 1) * (out if t > .3 else 1), np.full(2 * c, q * H + dz * (1 - t) ** 1.25 - dz * .30 * t * t * (out if t > .5 else 1))])
        inner = np.c_[np.cos(a) * R * .15, np.sin(a) * R * .15, np.full(2 * c, q * H + dz * .15)]; V = np.concatenate(rows + [inner]); w = 2 * c; F = [[r * w + j, r * w + (j + 1) % w, (r + 1) * w + (j + 1) % w, (r + 1) * w + j] for r in range(3) for j in range(w)]; F = np.array(F)[:, ::-1]
        h = .82 + .34 * q; C = np.concatenate([np.full((w, 1), .82), np.full((w, 1), .95), np.where(np.arange(w) % 2 == 0, 1.32, .98)[:, None], np.full((w, 1), .5)]) * h * rng.uniform(.94, 1.06) * col; m.add(V, F, "leafsolid", C, angle=75, orient=False, ink=0)
    return m


def rock(k, seed, lod):
    """丸い塊を平面で切って、面の立った岩にする"""
    rng = np.random.default_rng(3000 + seed); m = Mesh(); V, T = ico((3, 2, 1, 1)[lod]); V = V * (1 + .14 * np.sin(V @ rng.normal(0, 2.2, 3) + rng.uniform(0, 6)))[:, None]
    for d in unit(rng.normal(0, 1, (11, 3)) + [0, 0, .15]): h = V @ d - rng.uniform(.60, .86); V = V - np.maximum(h, 0)[:, None] * d
    s = k["size"]; V = V * [.62 * s * rng.uniform(.85, 1.2), .52 * s * rng.uniform(.85, 1.15), .46 * s * rng.uniform(.8, 1.25)]; V[:, 2] -= V[:, 2].min() + .22 * s * .5; col = color(k["color"]); N = normals(V, T); C = col * (.82 + .30 * np.clip(V[:, 2:] / (.6 * s), 0, 1)); q = k["moss"] * ss(.62, .80, N[:, 2])[:, None]; C = C * (1 - q) + q * color(k.get("top", "#7f9f56")); m.add(V, T, "stone", C, angle=17, orient=False); return m


def crystal(k, seed, lod=0):
    """六角の結晶の株"""
    rng = np.random.default_rng(4000 + seed); m = Mesh(); H = k["height"]; col = color(k["color"])
    for i in range(k["shards"]):
        h = H * (1 if i == 0 else rng.uniform(.28, .72)); r = h * rng.uniform(.10, .14) if i else H * .13; V, F = lathe([(r * .8, -.12 * H), (r, h * .55), (r * .92, h * .76), (0.001, h)], 6, rng.uniform(0, 1), False); t = np.radians(rng.uniform(4, 9) if i == 0 else rng.uniform(16, 42)); a = i * 2.4 + rng.uniform(-.4, .4); R = rotz(np.degrees(a)) @ np.array([[np.cos(t), 0, np.sin(t)], [0, 1, 0], [-np.sin(t), 0, np.cos(t)]]); q = np.clip(V[:, 2:] / h, 0, 1); C = col * (.42 + .75 * q) + (1 - col) * .55 * ss(.7, 1, q) + .02; V = V @ R.T + (0 if i == 0 else np.array([np.cos(a), np.sin(a), 0]) * H * .10); m.add(V, F, "crystal", C, angle=12)
    return m


def flower(k, near=True, stem="#5f9a48"):
    """花1輪（2色は置くときに掛ける。花びらは白で作る）。戻り値 (茎と葉, 花びら, 中心)"""
    h = k["height"]; up = np.array([[-.002, -.002, -.04], [.002, -.002, -.04], [0, .002, -.04]]); a, b, c = Mesh(), Mesh(), Mesh(); g = color(stem)
    ct, sn = np.cos(.62), np.sin(.62)
    def two(m, V, T, C, tip=False):
        V = np.asarray(V, float)
        if tip: Q = V - [0, 0, h]; V = np.c_[Q[:, 0] * ct + Q[:, 2] * sn, Q[:, 1], Q[:, 2] * ct - Q[:, 0] * sn + h]
        o = m.raw(up, [[0, 1, 2]], "blade", g, G=[0, 0, 0], ink=0); T = np.asarray(T); m.raw(V, np.r_[T, T[:, ::-1]], "blade", C, G=np.full(len(V), -1 - o), ink=0)
    w = .004 + .006 * h; two(a, [[-w, 0, -.03], [w, 0, -.03], [w * .5, 0, h], [-w * .5, 0, h], [0, -w, -.03], [0, w, -.03], [0, 0, h]], [[0, 1, 2], [0, 2, 3], [4, 5, 6]], np.outer([.7, .7, 1.1, 1.1, .7, .7, 1.1], g))
    if near: two(a, [[0, 0, h * .1], [h * .22, .03 * h, h * .42], [h * .34, 0, h * .50], [h * .20, -.05 * h, h * .34], [-h * .24, .03 * h, h * .36], [-h * .32, 0, h * .40], [-h * .2, -.05 * h, h * .26]], [[0, 1, 2], [0, 2, 3], [0, 4, 5], [0, 5, 6]], g * 1.05)
    r = .040 + .10 * h; t = np.arange(5) * 2 * np.pi / 5
    if near:
        V, T = [[0, 0, h]], []
        for q in t: e = np.array([np.cos(q), np.sin(q), 0]); s = np.array([-np.sin(q), np.cos(q), 0]); n = len(V); V += [e * r * .62 - s * r * .40 + [0, 0, h + r * .24], e * r * 1.02 - s * r * .16 + [0, 0, h + r * .26], e * r * 1.02 + s * r * .16 + [0, 0, h + r * .26], e * r * .62 + s * r * .40 + [0, 0, h + r * .24]]; T += [[0, n, n + 1], [0, n + 1, n + 2], [0, n + 2, n + 3]]
    else: V = [[0, 0, h * .97]] + [[np.cos(q) * r, np.sin(q) * r, h + r * .2] for q in t]; T = [[0, i + 1, (i + 1) % 5 + 1] for i in range(5)]
    two(b, V, T, np.r_[[[.80, .80, .80]], np.ones((len(V) - 1, 3))], True); q = np.arange(5) * 2 * np.pi / 5; two(c, np.r_[[[0, 0, h + r * .22]], np.c_[np.cos(q) * r * .26, np.sin(q) * r * .26, np.full(5, h + r * .12)]], [[0, i + 1, (i + 1) % 5 + 1] for i in range(5)], color(k["center"]), True); return a, b, c


def tuft(h, n, seed, wide=1.):
    """草の株。根元の下に隠した小さな三角の法線（上向き）を全部の葉が借りる"""
    rng = np.random.default_rng(5000 + seed); a = rng.uniform(0, 6.28, n); r = h * rng.uniform(.02, .28, n); s = h * rng.uniform(.55, 1.1, n); b = s * rng.uniform(.15, .55, n); w = h * .075 * wide * rng.uniform(.8, 1.3, n); e = np.c_[np.cos(a), np.sin(a)]; t = np.c_[-np.sin(a), np.cos(a)]; o = e * r[:, None]; z = np.zeros(n)
    V = np.stack([np.c_[o - t * w[:, None], z - .06 * h - .02], np.c_[o + t * w[:, None], z - .06 * h - .02], np.c_[o + e * (b * .35)[:, None] + t * w[:, None] * .7, s * .6], np.c_[o + e * (b * .35)[:, None] - t * w[:, None] * .7, s * .6], np.c_[o + e * b[:, None], s]], 1).reshape(-1, 3); i = np.arange(n)[:, None] * 5; T = np.concatenate([i + [0, 1, 2], i + [0, 2, 3], i + [3, 2, 4]]); C = np.tile([.80, .80, 1.02, 1.02, 1.22], n)[:, None] * np.ones(3)
    m = Mesh(); u = h * .05; g = m.raw([[-u, -u, -.05 - u], [u, -u, -.05 - u], [0, u, -.05 - u]], [[0, 1, 2]], "blade", (.8, .8, .8), G=[0, 0, 0], ink=0); m.raw(V, np.r_[T, T[:, ::-1]], "blade", C, G=np.full(len(V), -1 - g), ink=0); return m
