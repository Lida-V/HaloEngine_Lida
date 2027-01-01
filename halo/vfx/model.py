# Copyright (c) 2026 Lida
"""VX23 粒に立体のモデルを使う。花びら・花・葉を式で作り、粒ごとに位置・向き・反りを変える。

"model": {"kind":"petal", "bend":[-.2,.9], "twist":.4, "tumble":[.4,1.2], "settle":.5, "back":.5, "shine":.25}

形は長さの半分を1とし、粒の width を掛けた大きさになる。y が付け根から先、z が表の向き。
画面は engine/vfx.hlsl の VfxModelVS・VfxModelPS、透過シートは faces() が同じ式で描く。"""
from functools import lru_cache
import numpy as np
from .material import offset

KINDS = ("petal", "blossom", "leaf", "broadleaf", "maple", "rock", "feather")
RADIAL = {"blossom"}                                     # 反りを中心から外へ掛ける形
# 陰の色は、花びらは紫、葉は青緑へ寄せる
LOOK = {k: dict(shade=[.93, .64, .82], accent="#F2B83C", ink=.0, gloss=.10) for k in KINDS[:2]} | {
        k: dict(shade=[.46, .62, .60], accent="#8A6A3A", ink=.0, gloss=.35) for k in KINDS[2:5]}
LOOK["rock"] = dict(shade=[.40, .36, .44], accent="#5a4a44", ink=.0, gloss=.05, bend=[0., 0.], twist=0., rib=0., shine=0., back=0., sway=0., vary=.35, grow=.02, shrink=.06)
LOOK["feather"] = dict(shade=[.62, .72, .98], accent="#ffffff", ink=.0, gloss=.05, bend=[.15, .75], twist=.25, tumble=[.1, .45], sway=.7, flutter=.5, settle=.8, rib=.5, back=.1, shine=.45, vary=.12, shrink=.3)
KEYS = dict(bend="range", tumble="range", twist=(0, 4), settle=(0, 10), sway=(0, 2), back=(0, 1), shine=(0, 1),
            vary=(0, 1), gloss=(0, 2), rib=(0, 1), scatter=3, flutter=(0, 2), grow=(0, .9), shrink=(0, .9))
DEFAULT = dict(bend=[0., .6], tumble=[.4, 1.2], twist=.3, settle=0., sway=.35, back=.45, shine=.25, vary=.25,
               rib=1., flutter=0., grow=.06, shrink=.22)
LIMIT = dict(bend=(-3, 3), tumble=(0, 12))


def check(q, path="layer"):
    from . import fields, number
    m = q["model"]
    if q["type"] != "particles":
        raise ValueError(f"{path}.model は particles だけで使えます")
    bad = [k for k in ("material", "petal", "trail", "star", "star_axis", "star_velocity", "refract", "soft", "opacity", "curves", "sequence", "light") if q.get(k)]
    if bad:
        raise ValueError(f"{path}.model は {'・'.join(bad)} と併用できません")
    if isinstance(m, dict) and isinstance(m.get("kind"), str) and m["kind"] not in KINDS:      # VX34 自作モデル
        from . import solid
        return solid.check(q, path)
    fields(m, {k: v for k, v in KEYS.items() if v != "range"}, ["kind", "accent", "shade", *LIMIT], path+".model")
    if m.get("kind") not in KINDS:
        from .solid import names
        raise ValueError(f"{path}.model.kind は {' / '.join((*KINDS, *names()))} か、モデルの設計 JSON のパス")
    for k, limit in LIMIT.items():
        v = m.get(k, DEFAULT[k])
        if not isinstance(v, list) or len(v) != 2 or not all(number(x, *limit) for x in v) or v[0] > v[1]:
            raise ValueError(f"{path}.model.{k} は [最小,最大]、範囲は {limit}")
    s = m.get("shade")
    if s is not None and (not isinstance(s, list) or len(s) != 3 or not all(number(x, 0, 1) for x in s)):
        raise ValueError(f"{path}.model.shade は陰で掛ける色 [r,g,b] 0〜1")
    if "accent" in m:
        import re
        if not isinstance(m["accent"], str) or not re.fullmatch("#[0-9a-fA-F]{6}", m["accent"]):
            raise ValueError(f"{path}.model.accent は #RRGGBB")


def get(m, k):
    return m[k] if k in m else LOOK[m["kind"]][k] if k in LOOK[m["kind"]] else DEFAULT[k]


# ---- 形
def curve(points, n):
    """通る点から、なめらかな外形を取る。両端はとがったまま残す"""
    from scipy.interpolate import CubicSpline
    p = np.asarray(points, float)
    t = np.r_[0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1)**.7)]
    f = CubicSpline(t/t[-1], p)
    fine = f(np.linspace(0, 1, 400))
    d = np.r_[0, np.cumsum(np.linalg.norm(np.diff(fine, axis=0), axis=1))]
    s = np.linspace(0, 1, n)
    return s, np.stack([np.interp(s, d/d[-1], c) for c in fine.T], 1)


def half(edge, rib, height, nu, nv, side=1, part=0):
    """中央の筋から外形までを張る片側。edge は外形の点、rib(s) は筋の上の点。戻り値 点・uv・三角"""
    s, b = curve(edge, nv)
    b[:, 0] *= side
    a = rib(s)
    r = np.linspace(0, 1, nu)
    xy = a[:, None]+(b-a)[:, None]*r[None, :, None]
    u, v = np.broadcast_to(r, (nv, nu)), np.broadcast_to(s[:, None], (nv, nu))
    p = np.dstack([xy, height(xy[..., 0], xy[..., 1], u, v)]).reshape(-1, 3)
    uv = np.stack([(u*side).ravel(), v.ravel(), u.ravel(), np.full(nu*nv, part, float)], 1)
    i = np.arange(nu*nv).reshape(nv, nu)
    q = np.stack([i[:-1, :-1], i[:-1, 1:], i[1:, 1:], i[1:, :-1]], -1).reshape(-1, 4)
    f = np.concatenate([q[:, [0, 1, 2]], q[:, [0, 2, 3]]])
    if side < 0:
        f = f[:, ::-1]
    return p, uv, f


def normals(p, f, weld=True):
    n = np.cross(p[f[:, 1]]-p[f[:, 0]], p[f[:, 2]]-p[f[:, 0]])
    key = np.unique(np.rint(p*1e5), axis=0, return_inverse=True)[1].ravel() if weld else np.arange(len(p))
    out = np.zeros((key.max()+1, 3))
    for k in range(3):
        np.add.at(out, key[f[:, k]], n)
    out = out[key]
    return out/np.maximum(np.linalg.norm(out, axis=1, keepdims=True), 1e-12)


def sheet(edge, rib, height, nu, nv, weld=True):
    parts = [half(edge, rib, height, nu, nv, s) for s in (1, -1)]
    p = np.concatenate([parts[0][0], parts[1][0]])
    f = np.concatenate([parts[0][2], parts[1][2]+len(parts[0][0])])
    return p, np.concatenate([parts[0][1], parts[1][1]]), f, normals(p, f, weld)


def join(items):
    k, out = 0, [[], [], [], []]
    for p, uv, f, n in items:
        for a, b in zip(out, (p, uv, f+k, n)):
            a.append(b)
        k += len(p)
    return tuple(np.concatenate(a) for a in out)


def tube(path, width, part):
    """細い茎・しべ。十字に組んだ2枚の帯で、どの向きからも見える"""
    path = np.asarray(path, float)
    d = path[-1]-path[0]
    x = np.cross(d, [0, 0, 1.] if abs(d[2]) < .9*np.linalg.norm(d) else [1., 0, 0])
    x /= np.linalg.norm(x)
    y = np.cross(d, x)/np.linalg.norm(d)
    items, w = [], np.broadcast_to(width, len(path))[:, None]
    for a in (x, y):
        p = np.concatenate([path-a*w, path+a*w])
        n, i = len(path), np.arange(len(path)-1)
        f = np.concatenate([np.stack([i, i+n, i+n+1], 1), np.stack([i, i+n+1, i+1], 1)])
        v = np.tile(np.linspace(0, 1, n), 2)
        items.append((p, np.stack([np.zeros(2*n), v, np.zeros(2*n), np.full(2*n, part, float)], 1), f, normals(p, f)))
    return join(items)


PETAL = [(0, -1), (.17, -.84), (.50, -.28), (.71, .22), (.68, .62), (.47, .90), (.20, .99), (0, .78)]
LEAF = [(0, -.92), (.13, -.74), (.29, -.32), (.33, .02), (.27, .40), (.13, .76), (0, 1.06)]
BROAD = [(0, -.80), (.30, -.72), (.56, -.34), (.60, .04), (.44, .46), (.18, .80), (0, 1.06)]

FEATHER = [(0, -.74), (.10, -.66), (.20, -.40), (.265, -.02), (.255, .34), (.19, .66), (.08, .92), (0, 1.02)]


def calm(v):
    """縁の波を、幅が0になる両端で消す。残すと、同じ場所に高さの違う点ができて面が立つ"""
    return np.minimum(1, 7*np.minimum(v, 1-v))


def petal(nu, nv):
    up = lambda x, y, u, v: .30*x*x+.10*(y+1)**2*.5+.045*u**3*np.sin(7*v+.6)*calm(v)-.10
    return sheet(PETAL, lambda s: np.stack([0*s, -1+1.78*s**1.15], 1), up, nu, nv)


def leaf(nu, nv, edge=LEAF, fold=.42):
    y0, y1 = edge[0][1], edge[-1][1]
    up = lambda x, y, u, v: fold*np.abs(x)-.10*y*y+.030*u*u*np.cos(2*np.pi*7*v)*calm(v)
    body = sheet(edge, lambda s: np.stack([0*s, y0+(y1-y0)*s**1.45], 1), up, nu, nv, weld=False)
    z = -.10*y0*y0
    return join([body, tube([[0, y0+.05, z], [.015, y0-.18, z-.02], [.05, y0-.36, z-.07]], .016, 1)])


def feather(nu, nv):
    """細い軸の両側に、先へ流れる羽枝。左右で幅を変え、途中に裂け目を入れて、葉に見せない"""
    items = []
    for side, wide, splits in ((1, 1., (.42, .71)), (-1, .74, (.55, .83))):
        s, b = curve([(x*wide, y) for x, y in FEATHER], nv)
        cut = sum(np.exp(-((s-c)/.022)**2)*np.where(s > c, .25, 1) for c in splits)
        b[:, 0] *= 1-.30*cut
        up = np.clip(s*1.06-.055, 0, 1)
        rib = np.stack([.055*np.sin(2.1*up), -.74+1.76*up**1.1], 1)      # 羽枝は斜め上へ流れるので、軸の側は付け根寄りから出る
        r = np.linspace(0, 1, nu)
        xy = rib[:, None]+(np.stack([b[:, 0]*side, b[:, 1]], 1)+rib*[1, 0]-rib)[:, None]*r[None, :, None]
        u, v = np.broadcast_to(r, (nv, nu)), np.broadcast_to(s[:, None], (nv, nu))
        p = np.dstack([xy, .16*np.abs(xy[..., 0])-.12*xy[..., 1]**2]).reshape(-1, 3)
        i = np.arange(nu*nv).reshape(nv, nu)
        q = np.stack([i[:-1, :-1], i[:-1, 1:], i[1:, 1:], i[1:, :-1]], -1).reshape(-1, 4)
        f = np.concatenate([q[:, [0, 1, 2]], q[:, [0, 2, 3]]])
        f = f if side > 0 else f[:, ::-1]
        items.append((p, np.stack([(u*side).ravel(), v.ravel(), u.ravel()*.6, np.zeros(nu*nv)], 1), f, normals(p, f, False)))
    return join([*items, tube([[.05, .6, -.03], [.03, -.2, 0], [0, -.74, -.06], [-.03, -1.02, -.13]], [.006, .014, .018, .012], 1)])


def maple(nu, nv):
    """掌の形。先と谷を交互に置き、隣どうしは中心から谷までの辺を共有する"""
    tip = np.radians([-128, -72, -34, 0, 34, 72, 128])
    long = np.array([.52, .92, 1.16, 1.32, 1.16, .92, .52])
    c, items = np.array([0, -.42]), []
    way = lambda a: np.array([np.sin(a), np.cos(a)])
    gap = np.r_[np.radians(-168), (tip[1:]+tip[:-1])/2, np.radians(168)]
    deep = np.r_[.10, .52*np.minimum(long[1:], long[:-1]), .10]
    for k, (a, l) in enumerate(zip(tip, long)):
        for side, g, m in ((-1, gap[k], deep[k]), (1, gap[k+1], deep[k+1])):
            valley, peak = c+way(g)*m, c+way(a)*l
            mid = valley*.55+peak*.45+way(a+side*np.pi/2)*.075*l
            s, cut = np.linspace(0, 1, nv), nv*2//5             # 中心から谷まではまっすぐ。隣の片と辺がそろう
            b = np.concatenate([c+(valley-c)*np.linspace(0, 1, cut)[:, None], curve([valley, mid, valley*.2+peak*.8, peak], nv-cut+1)[1][1:]])
            r = np.linspace(0, 1, nu)
            rib = c+(peak-c)*(s**1.2)[:, None]
            xy = rib[:, None]+(b-rib)[:, None]*r[None, :, None]
            u, v = np.broadcast_to(r, (nv, nu)), np.broadcast_to(s[:, None], (nv, nu))
            far = np.linalg.norm(xy-c, axis=-1)
            off = np.abs((xy-c)@way(a+np.pi/2))
            p = np.dstack([xy, .34*off-.16*far**2]).reshape(-1, 3)
            i = np.arange(nu*nv).reshape(nv, nu)
            q = np.stack([i[:-1, :-1], i[:-1, 1:], i[1:, 1:], i[1:, :-1]], -1).reshape(-1, 4)
            f = np.concatenate([q[:, [0, 1, 2]], q[:, [0, 2, 3]]])
            f = f if side > 0 else f[:, ::-1]
            uv = np.stack([(u*side).ravel(), v.ravel(), u.ravel()*v.ravel()**.5, np.zeros(nu*nv)], 1)
            items.append((p, uv, f, normals(p, f, False)))
    return join([*items, tube([[*c, 0], [.02, -.75, -.02], [.09, -1.05, -.08]], .017, 1)])


def blossom(nu, nv, stamens=13):
    p, uv, f, _ = petal(nu, nv)
    items = []
    for k in range(5):
        a = 2*np.pi*k/5
        q = p*[.60, .47, .5]
        q[:, 1] += .53                                    # 付け根を中心の近くへ
        far = np.hypot(q[:, 0], q[:, 1])
        q[:, 2] += .16*far**1.4+.085*q[:, 0]      # 隣の花びらへ少し重ねる
        c, s = np.cos(a), np.sin(a)
        r = np.stack([q[:, 0]*c+q[:, 1]*s, -q[:, 0]*s+q[:, 1]*c, q[:, 2]], 1)
        items.append((r, uv, f, normals(r, f)))
    a = np.linspace(0, 2*np.pi, 11)[:-1]                  # 花びらの付け根をふさぐ芯
    p = np.vstack([[0, 0, .03], np.stack([np.sin(a)*.13, np.cos(a)*.13, np.full(10, .012)], 1)])
    f = np.stack([np.zeros(10, int), (np.arange(10)+1) % 10+1, np.arange(10)+1], 1)
    items.append((p, np.zeros((11, 4)), f, normals(p, f)))
    rng = np.random.default_rng(5)
    for k in range(stamens):
        a, far = 2*np.pi*(k+rng.uniform(-.3, .3))/stamens, rng.uniform(.20, .36)
        d = np.array([np.sin(a), np.cos(a), 0])
        top = d*far+[0, 0, rng.uniform(.17, .25)]
        items.append(tube([d*.02+[0, 0, .02], d*far*.6+[0, 0, top[2]*.75], top], [.010, .008, .006], 2))
        items.append(tube([top-[0, 0, .022], top+[0, 0, .026]], .026, 1))
    return join(items)


def rock(n, cuts):
    """球を何枚もの平面で削った塊。面ごとに向きをそろえ、角が立って見える"""
    rng = np.random.default_rng(29)
    way = rng.normal(size=(cuts, 3))
    way /= np.linalg.norm(way, axis=1, keepdims=True)
    deep = rng.uniform(.62, .92, cuts)
    rng_tone = rng.uniform(.05, .95, cuts)
    items = []
    s = np.linspace(-1, 1, n+1)
    a, b = np.meshgrid(s, s, indexing="ij")
    i = np.arange((n+1)**2).reshape(n+1, n+1)
    q = np.stack([i[:-1, :-1], i[1:, :-1], i[1:, 1:], i[:-1, 1:]], -1).reshape(-1, 4)
    f = np.concatenate([q[:, [0, 1, 2]], q[:, [0, 2, 3]]])
    for k in range(3):
        for side in (1, -1):
            p = np.stack([np.tan(a*np.pi/4).ravel(), np.tan(b*np.pi/4).ravel(), np.ones(a.size)], 1)[:, [(2, 0, 1), (1, 2, 0), (0, 1, 2)][k]]*side
            p /= np.linalg.norm(p, axis=1, keepdims=True)
            hit = p@way.T
            cut = np.where(hit > .05, deep/np.maximum(hit, .05), 9)
            tone = rng_tone[np.argmin(cut, axis=1)]        # 割れた面ごとに、明るさを少し変える
            p *= np.min(cut, axis=1).clip(.5, 1)[:, None]*[1., .84, .78]
            g = f if side > 0 else f[:, ::-1]
            if np.einsum("ij,ij->i", np.cross(p[g[:, 1]]-p[g[:, 0]], p[g[:, 2]]-p[g[:, 0]]), p[g].mean(1)).sum() < 0:
                g = g[:, ::-1]
            c = p[g].reshape(-1, 3)                        # 角を共有させず、平らな面のまま
            v = np.arange(len(c)).reshape(-1, 3)
            m = np.cross(c[v[:, 1]]-c[v[:, 0]], c[v[:, 2]]-c[v[:, 0]])
            t = np.repeat(np.median(tone[g], axis=1), 3)
            uv = np.stack([np.zeros(len(c)), t, t*.6, np.zeros(len(c))], 1)
            items.append((c, uv, v, np.repeat(m/np.maximum(np.linalg.norm(m, axis=1, keepdims=True), 1e-12), 3, axis=0)))
    return join(items)


@lru_cache(maxsize=None)
def template(kind, fine=True):
    """三角の角を並べた (n,10)。位置3・向き3・uv(横 -1〜1、縦 0〜1)・縁への近さ・部位（0 本体 1 差し色 2 しべの糸）"""
    size = dict(petal=((6, 19), (3, 9)), blossom=((5, 13), (3, 7)), leaf=((5, 19), (3, 15)),
                broadleaf=((6, 17), (3, 15)), maple=((4, 12), (2, 7)), rock=((12, 26), (6, 26)), feather=((4, 44), (3, 26)))[kind][0 if fine else 1]
    make = dict(petal=petal, blossom=lambda *a: blossom(*a, 13 if fine else 6), leaf=leaf, maple=maple, rock=rock, feather=feather,
                broadleaf=lambda *a: leaf(*a, BROAD, .30))[kind]
    p, uv, f, n = make(*size)
    keep = np.linalg.norm(np.cross(p[f[:, 1]]-p[f[:, 0]], p[f[:, 2]]-p[f[:, 0]]), axis=1) > 1e-9
    out = np.ascontiguousarray(np.concatenate([p, n, uv], 1)[f[keep].ravel()], np.float32)
    out.setflags(write=False)
    return out


# ---- 動き
def instances(cloud, tick, path, seed=0):
    """粒ごとの (n,4,4)。位置と大きさ、向き（四元数）、反りとねじれ、色の差"""
    age = (tick-cloud.birth)/cloud.lifetime
    ids = np.flatnonzero((age >= 0) & (age < 1))
    if not len(ids):
        return None
    m, u = cloud.q["model"], age[ids]
    rng = np.random.default_rng([cloud.q.get("seed", 0), 23, len(cloud.birth)])
    k = rng.random((len(cloud.birth), 10))[ids]
    t = (tick-cloud.birth[ids])/120
    lo, hi = get(m, "tumble")
    rate = 2*np.pi*(lo+(hi-lo)*k[:, 0])*np.where(k[:, 1] < .5, -1, 1)
    calm = get(m, "settle")
    turn = rate*(-np.expm1(-calm*t)/calm if calm > 1e-6 else t)      # 空気で回りが緩む
    rock = get(m, "sway")*np.sin(2*np.pi*(k[:, 2]+t*(.7+.8*k[:, 3])))
    way = 2*np.pi*k[:, 4]
    drop = get(m, "flutter")
    late = np.clip((u-.12)/.35, 0, 1)                    # 流れから離れるにつれて揺れが大きくなる
    beat = 2*np.pi*(k[:, 2]+t*(.75+.75*k[:, 3]))
    if m["kind"] in RADIAL:
        # 花は萼を軸に回り、その軸が傾いたまま首を振る。1輪ごとに傾き・向き・速さが違う
        tilt = np.pi*(.12+.62*k[:, 5])+(.30+drop)*np.sin(beat)*(.4+.6*late)
        q = mul(axis(2, way+(.25+.5*k[:, 9])*turn), axis(0, tilt))
        q = mul(q, axis(2, 2*np.pi*k[:, 6]+1.15*turn))
    else:
        # 花びらと葉は、傾いた軸のまわりに回りながら、軸ごと向きを変え、左右へ揺れる
        q = axis(2, way+(.2+.5*k[:, 9])*turn)
        q = mul(q, axis(0, np.pi*(k[:, 5]-.5)+turn+rock+drop*late*np.sin(beat)))
        q = mul(q, axis(1, 2*np.pi*k[:, 6]+.45*rock))
    # ひらひら落ちる。傾いた側へ滑り、切り返しで少し浮く
    glide = (cloud.width[ids]*3.2*drop*late)[:, None]*np.stack([np.cos(way)*np.cos(beat), np.sin(way)*np.cos(beat), .35*np.cos(2*beat)], 1)
    lo, hi = get(m, "bend")
    grow, shrink = max(get(m, "grow"), 1e-6), max(get(m, "shrink"), 1e-6)
    size = np.clip(u/grow, 0, 1)*np.clip((1-u)/shrink, 0, 1)**.6
    data = np.zeros((len(ids), 4, 4), np.float32)
    data[:, 0, :3], data[:, 0, 3] = path[-1][ids]+offset(m, ids)+glide, cloud.width[ids]*size
    data[:, 1] = q
    data[:, 2, 0] = lo+(hi-lo)*k[:, 7]+.25*rock
    data[:, 2, 1] = get(m, "twist")*(2*k[:, 8]-1)
    data[:, 2, 3] = 2
    data[:, 3, 0] = get(m, "vary")*(2*k[:, 9]-1)
    data[:, 3, 3] = 1
    return data


def axis(i, a):
    q = np.zeros((len(a), 4))
    q[:, i], q[:, 3] = np.sin(a/2), np.cos(a/2)
    return q


def mul(a, b):
    v = a[:, 3:]*b[:, :3]+b[:, 3:]*a[:, :3]+np.cross(a[:, :3], b[:, :3])
    return np.column_stack([v, a[:, 3]*b[:, 3]-(a[:, :3]*b[:, :3]).sum(1)])


def pack(m):
    """描画へ渡す4組。[形の番号,反りの向き,自ら明るい割合,つや] [陰の色3,裏の淡さ] [差し色3,筋の濃さ] [予備]"""
    from ..core.geom import lin
    out = np.zeros((4, 4), np.float32)
    out[0] = KINDS.index(m["kind"]), m["kind"] in RADIAL, get(m, "shine"), get(m, "gloss")
    out[1] = *get(m, "shade"), get(m, "back")
    out[2] = *lin(get(m, "accent")), get(m, "rib")
    return out


def bent(points, normal, data, radial):
    """反り・ねじれ・回転・大きさを掛ける。VfxModelVS と同じ式。(粒, 点, 3) を2つ返す"""
    p, n = (np.broadcast_to(a, (len(data), *a.shape)).astype(float).copy() for a in (points, normal))
    b, w = data[:, 2, 0].astype(float)[:, None], data[:, 2, 1].astype(float)[:, None]
    if radial:
        r = np.hypot(p[..., 0], p[..., 1])
        d = p[..., :2]/np.maximum(r, 1e-6)[..., None]
    else:
        c, s = np.cos(w*p[..., 1]), np.sin(w*p[..., 1])
        for a in (p, n):
            a[..., 0], a[..., 2] = a[..., 0]*c+a[..., 2]*s, a[..., 2]*c-a[..., 0]*s
        r, d = p[..., 1], np.broadcast_to([0., 1.], (*p.shape[:2], 2))
    b = np.where(np.abs(b) < 1e-3, 1e-3, b)
    c, s, z = np.cos(b*r), np.sin(b*r), p[..., 2]
    q = p.copy()
    q[..., :2] += d*(s/b-z*s-r)[..., None]
    q[..., 2] = (1-c)/b+z*c
    along = (n[..., :2]*d).sum(-1)
    n[..., :2] += d*(along*c-n[..., 2]*s-along)[..., None]
    n[..., 2] = along*s+n[..., 2]*c
    e, f = data[:, None, 1, :3].astype(float), data[:, None, 1, 3:].astype(float)
    spin = lambda a: a+2*np.cross(e, np.cross(e, a)+f*a)
    return spin(q)*data[:, None, 0, 3:]+data[:, None, 0, :3], spin(n)


def tone(uv, kind, shift, rib):
    """付け根から先への濃淡と筋。colors の並びの中の位置 0〜1。VfxModelPS と同じ式"""
    u, v, edge = np.abs(uv[..., 0]), uv[..., 1], uv[..., 2]
    step = lambda a, b, x: (lambda k: k*k*(3-2*k))(np.clip((x-a)/(b-a), 0, 1))
    if kind in ("petal", "blossom"):
        k = .16+.74*step(0, .72, v)+.10*edge
        k -= rib*.12*(1-step(.0, .10, np.abs((uv[..., 0]*3.5) % 1-.5)))*(1-v)
    else:
        k = .52+.20*edge+.10*v
        k += rib*.42*(1-step(.02, .06, u))
        side = np.abs((v*(5 if kind == "maple" else 7)) % 1-.5)
        k += rib*.22*(1-step(.02, .08, side))*(1-step(.80, 1., u))
        k -= .20*step(.86, 1., edge)
    return np.clip(k+.30*shift, 0, 1)


def faces(q, cloud, tick):
    """透過シート用。粒ごとの三角 (m,3,3) と sRGB の色 (m,3)。光は右上手前の固定"""
    from ..core.geom import lin
    from . import solid
    if solid.own(q["model"]):
        return solid.faces(q, cloud, tick)
    data = instances(cloud, tick, np.stack(cloud.history))
    if data is None:
        return None
    m = q["model"]
    kind, a, s = m["kind"], template(m["kind"], False), pack(m)
    p, n = bent(a[:, :3], a[:, 3:6], data, kind in RADIAL)
    p, n = p.reshape(-1, 3, 3), n.reshape(-1, 3, 3).mean(1)
    n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-9)
    uv = a[:, 6:].reshape(-1, 3, 4).mean(1)
    shift = data[:, 3, 0]
    part = np.tile(np.rint(uv[:, 3]).astype(int), len(data))
    k = tone(uv[None], kind, shift[:, None], s[2, 3]).ravel()
    ramp = np.array([lin(c) for c in q["colors"]])
    rgb = np.stack([np.interp(k, np.linspace(0, 1, len(ramp)), c) for c in ramp.T], 1)
    rgb[part == 1] = s[2, :3]
    rgb[part == 2] = ramp[0]*.4+ramp[-1]*.6
    return p, n, rgb, s


def lit(n, rgb, s, eye, sun=(.42, -.55, .72)):
    """固定の光で塗る。eye は面から目への向き"""
    sun = np.asarray(sun)/np.linalg.norm(sun)
    side = np.sign((n@eye)+1e-9)
    n = n*side[:, None]
    base = np.where(side[:, None] < 0, rgb+(1-rgb)*.35*s[1, 3], rgb)
    d = n@sun
    k = np.clip((d+.06)/.30, 0, 1)
    k = k*k*(3-2*k)
    thin = np.clip(-d, 0, 1)*.45                          # 裏から当たった光が透ける
    out = base*(s[1, :3]*(1-k[:, None])+k[:, None])*(.80+.20*k+thin)[:, None]
    return np.clip(out+(base-out)*s[0, 2], 0, 1)**(1/2.2)
