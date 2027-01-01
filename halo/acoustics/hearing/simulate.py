"""場面の形と材質から響きを計算する。

聞く位置ごとに音の光線を飛ばし、低・中・高のエネルギーが届く時刻を集計して、残響時間・響きの強さ・
はね返す面を求める。計算は読み込み時に1回だけで、操作中は結果を読む。

光線の近似なので、波長より小さい形の回折や、低音の定在波は含まない。
"""
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace
import numpy as np
from .air import absorption, speed
from .presets import MATERIALS
from .room import BANDS, Room

VERSION = 2
REF = 2.                                          # 強さの基準にする距離 m
BIN = .004                                        # 時刻の刻み 秒
LONG = 8.                                         # 追う長さ 秒
CACHE = Path(__file__).resolve().parents[3]/"work"/"cache"
# 面の細かい凹凸で散る割合と、すき間を通り抜ける割合。測定値ではなく代表値。
SCATTER = dict(rock=.6, foliage=.9, grass=.6, soil=.6, sand=.5, snow=.5, curtain=.5, brick=.35, stone=.3, wood=.25, carpet=.3)
PASS = dict(foliage=.5)
# 名前の一部 → 音の材質。上から順に見る。
WORDS = (("foliage", "leaf puff leaves bush 葉 茂み"), ("carpet", "carpet rug 絨毯 じゅうたん"), ("tatami", "tatami 畳"),
         ("curtain", "cloth curtain flag fabric banner tent 布 幕 旗"), ("glass", "glass crystal ice window ガラス 水晶 氷 窓"),
         ("metal", "iron metal gold steel brass silver bronze copper 金 鉄 銀 銅"), ("water", "water 水面"),
         ("brick", "brick 煉瓦 れんが"), ("tile", "tile roof ceramic 瓦 屋根 タイル"), ("marble", "marble 大理石"),
         ("concrete", "concrete コンクリート"), ("rock", "world.rock cliff cave 岩 崖"), ("stone", "stone paving cobble slate 石"),
         ("wood", "wood bark plank timber log 木 板"), ("plaster", "plaster wall 壁 漆喰"), ("soil", "earth dirt soil mud 土"),
         ("sand", "sand 砂"), ("snow", "snow 雪"), ("grass", "grass lawn 草 芝"))
GROUND = dict(grass="grass", dirt="soil", stone="stone", sand="sand", snow="snow")
SKIP = ("blade", "petal", "glow", "foam", "smoke", "spark")


def material(part, name, ground, chosen):
    """→ 音の材質, 決め方（指定・名前・既定）"""
    full = f"{part}/{name}".lower()
    for k, v in chosen.items():
        if k.lower() in full: return v, "指定"
    if part.startswith("world.ground") and name in ("ground", "far"): return GROUND.get(ground, "soil"), "名前"
    for text in (name.lower(), full):
        for kind, words in WORDS:
            if any(w in text for w in words.split()): return kind, "名前"
    return "plaster", "既定"


class Scene:
    """計算に使う三角形と、面ごとの吸音・散り方。"""
    def __init__(s, V, T, kinds, index):
        from ...core.geom import Tree
        s.tree = Tree(V, T)
        a, b, c = (np.asarray(V, float)[np.asarray(T)[:, k]] for k in range(3))
        n = np.cross(b-a, c-a)
        s.area = np.linalg.norm(n, axis=1)/2
        s.normal = n/np.maximum(2*s.area, 1e-12)[:, None]
        s.alpha = np.array([MATERIALS[k] for k in kinds], float)[index]
        s.scatter = np.array([SCATTER.get(k, .15) for k in kinds])[index]
        s.passes = np.array([PASS.get(k, 0.) for k in kinds])[index]


def gather(world, chosen=None):
    """場面の部品 → Scene, 使った材質の一覧, 形の目印"""
    V, T, index, kinds, table, stamp, n = [], [], [], [], {}, {}, 0
    for p in world.parts:
        if p.name.startswith(("world.grass", "world.lawn", "world.petals", "world.flowers", "world.sky")): continue
        use = np.array([m.alpha >= .3 and m.visible and not any(w in m.name.lower() for w in SKIP) for m in p.mats], bool)
        mat = np.zeros(len(p.T), int) if p.mat is None else np.asarray(p.mat)
        keep = use[mat]
        if not keep.any(): continue
        local = np.zeros(len(p.mats), int)
        for i, m in enumerate(p.mats):
            if not use[i]: continue
            kind, how = material(p.name, m.name, world.ground.type, chosen or {})
            if kind not in kinds: kinds.append(kind)
            local[i] = kinds.index(kind)
            row = table.setdefault(f"{p.name}/{m.name}", dict(material=kind, by=how, triangles=0))
            row["triangles"] += int((mat[keep] == i).sum())
        V.append(np.asarray(p.V, float))
        T.append(np.asarray(p.T)[keep]+n)
        index.append(local[mat[keep]])
        n += len(p.V)
        q = p.V[np.asarray(p.T)[keep]].reshape(-1, 3)
        stamp[p.name] = [int(keep.sum()), *np.round(q.mean(0), 3).tolist(), *np.round(np.ptp(q, axis=0), 3).tolist()]
    if not T: raise ValueError("音を返す面が場面にありません")
    return Scene(np.concatenate(V), np.concatenate(T), kinds, np.concatenate(index)), table, stamp


def _sphere(rng, n):
    d = rng.normal(size=(n, 3))
    return d/np.linalg.norm(d, axis=1, keepdims=True)


def trace(scene, eye, rays, rng, c, air):
    """→ 届いたエネルギー (時刻, 3)（2 m の直接音を1とする）、平均自由行程、空へ抜けた割合、反射の明るさ"""
    eye = np.asarray(eye, float)
    around = np.array([[1, 0, 0], [0, 1, 0], [-1, 0, 0], [0, -1, 0]], float)
    free = np.minimum(scene.tree.ray(eye, around)[0], 1e6)
    src = eye+around*np.minimum(REF, .6*free)[:, None]          # 音は聞く人の近くの4か所から出す
    near = float(np.linalg.norm(scene.tree.near(eye[None])[0][0]-eye))
    R = float(np.clip(.95*near, .15, 1.5))
    O = src[np.arange(rays) % 4]
    D = _sphere(rng, rays)
    E = np.full((rays, 3), 1/rays)
    L = np.zeros(rays)
    mirror = np.zeros(rays, bool)                               # 直前が鏡のような反射。直接音は数えない
    first = np.ones(rays, bool)
    unit = 16*np.pi*(REF/2)**2                                  # 強さを「2 m の直接音」の単位へ直す
    hist = np.zeros((int(LONG/BIN)+1, 3))
    travelled = hits = lost = 0.
    shine = np.zeros(2)

    def put(at, e):
        k = np.minimum((at/c/BIN).astype(int), len(hist)-1)
        for b in range(3): hist[:, b] += np.bincount(k, e[:, b]*unit, len(hist))

    for turn_ in range(4000):
        # 残り −32 dB まで追えば、残響時間（−5〜−25 dB の傾き）が決まる。
        if not len(O) or E.sum(0).max() < 10**-3.2: break
        if turn_ in (24, 48, 96) and len(O) > 256:      # 響きがならされた後は、本数を半分・重さを2倍にする
            pick = np.sort(rng.permutation(len(O))[:len(O)//2])
            O, D, E, L, mirror, first = O[pick], D[pick], E[pick]*(len(O)/len(pick)), L[pick], mirror[pick], first[pick]
        t, tri = scene.tree.ray(O, D)
        if mirror.any():        # 聞く位置の球を横切った長さ ÷ 球の体積 ＝ その場の強さ
            q = eye-O[mirror]
            mid = np.einsum("ij,ij->i", q, D[mirror])
            half = np.sqrt(np.maximum(0, R*R-(q*q).sum(1)+mid*mid))
            lo, hi = np.maximum(0, mid-half), np.minimum(t[mirror], mid+half)
            ok = hi > lo
            if ok.any():
                put(L[mirror][ok]+(lo[ok]+hi[ok])/2, E[mirror][ok]*((hi-lo)[ok]/(4/3*np.pi*R**3))[:, None])
        hit = tri >= 0
        lost += first[~hit].sum()
        O, D, E, L, t, tri, mirror, first = (x[hit] for x in (O, D, E, L, t, tri, mirror, first))
        if not len(O): break
        O, L = O+D*t[:, None], L+t
        through = rng.random(len(O)) < scene.passes[tri]
        travelled += t.sum()
        hits += (~through).sum()
        n = scene.normal[tri]
        n = np.where((np.einsum("ij,ij->i", n, D) > 0)[:, None], -n, n)
        turn = ~through
        a = scene.alpha[tri]
        if first.any():
            w = first & turn
            shine += [(1-a[w, 1]).sum(), (1-a[w, 2]).sum()]
        first &= through
        E = np.where(turn[:, None], E*(1-a), E)
        # 散る分は、跳ね返るたびに聞く位置へ届く量を直接数える。
        to = eye-O
        r = np.linalg.norm(to, axis=1)
        cos = np.einsum("ij,ij->i", n, to)/np.maximum(r, 1e-9)
        see = np.flatnonzero(turn & (cos > 1e-6) & (r > .02))
        if len(see):
            way = to[see]/r[see, None]
            block, by = scene.tree.ray(O[see]+n[see]*1e-3, way, 1e9)
            open_ = np.where(block < r[see]-.01, scene.passes[by], 1.)
            put(L[see]+r[see], E[see]*(scene.scatter[tri[see]]*open_*cos[see]/(np.pi*np.maximum(r[see], .5)**2))[:, None])
        rough = turn & (rng.random(len(O)) < scene.scatter[tri])
        spec = turn & ~rough
        D = np.where(spec[:, None], D-2*np.einsum("ij,ij->i", D, n)[:, None]*n, D)
        if rough.any():
            q = n[rough]+_sphere(rng, int(rough.sum()))         # ランバートの法則
            D[rough] = q/np.maximum(np.linalg.norm(q, axis=1), 1e-9)[:, None]
        mirror = np.where(turn, spec, mirror)
        O = O+np.where(turn[:, None], n, D)*1e-3
        live = (E.max(1) > 1e-5/rays) & (L < LONG*c)
        O, D, E, L, mirror, first = (x[live] for x in (O, D, E, L, mirror, first))
    hist *= np.exp(-air*c*BIN*(np.arange(len(hist))+.5)[:, None])
    path = travelled/max(1., hits)
    return hist, float(np.clip(path, .5, 80)), float(lost/rays), float(np.sqrt(shine[1]/shine[0])) if shine[0] > 0 else 1.


def decay_time(h):
    """減り方の線 −5〜−25 dB の傾きから残響時間（T20）。"""
    e = np.cumsum(h[::-1])[::-1]
    if e[0] <= 0: return .08
    db = 10*np.log10(np.maximum(e/e[0], 1e-12))
    k = np.flatnonzero((db <= -5) & (db >= -25))
    if len(k) < 4: return .08
    return float(np.clip(-60/min(-1e-6, np.polyfit(k*BIN, db[k], 1)[0]), .08, 12.))


def planes(scene, eye, c):
    """はね返す大きな面を6枚まで。→ [法線3, 位置, 振幅]。法線は聞く人の側を向く。"""
    k = np.arange(1500)+.5                                      # 球面に均等な向き
    z, a = 1-2*k/len(k), np.pi*(1+5**.5)*k
    D = np.stack([np.sqrt(1-z*z)*np.cos(a), np.sqrt(1-z*z)*np.sin(a), z], 1)
    t, tri = scene.tree.ray(eye, D)
    ok = np.flatnonzero((tri >= 0) & (t < 60))
    n = scene.normal[tri[ok]]
    n = np.where((np.einsum("ij,ij->i", n, D[ok]) > 0)[:, None], -n, n)
    far = -np.einsum("ij,ij->i", n, D[ok])*t[ok]                # 面までの垂直な距離
    left, out = np.ones(len(ok), bool), []
    rng = np.random.default_rng(5)
    for _ in range(24):
        if not left.any() or len(out) == 6: break
        # いちばん多くの光線が同じ平面に当たった向きから取る
        seeds = np.flatnonzero(left)[::max(1, int(left.sum())//60)]
        same = (n[seeds]@n.T > .98) & (np.abs(far[seeds][:, None]-far) < .15+.03*far) & left
        best = int(same.sum(1).argmax())
        group = same[best]
        if group.sum() < 6: break
        left &= ~group
        m = n[group].mean(0)
        m /= np.linalg.norm(m)
        d = float(np.median(-np.einsum("ij,ij->i", D[ok][group], np.broadcast_to(m, (group.sum(), 3)))*t[ok][group]))
        if d < .1 or any(np.dot(m, p[:3]) > .97 and abs(m@eye-d-p[3]) < .4 for p in out): continue      # 地面と敷石のような重なりは1枚
        # 500 Hz の第1フレネル帯の中に面がどれだけあるかで、反射の強さを決める
        size = np.sqrt(c/500*d/2)
        u = np.cross(m, [1, 0, 0] if abs(m[0]) < .7 else [0, 1, 0])
        u /= np.linalg.norm(u)
        v = np.cross(m, u)
        q = size*np.sqrt(rng.random(64))
        w = 2*np.pi*rng.random(64)
        way = -m*d+(q*np.cos(w))[:, None]*u+(q*np.sin(w))[:, None]*v
        long = np.linalg.norm(way, axis=1)
        s, by = scene.tree.ray(eye, way/long[:, None])
        there = (by >= 0) & (np.abs(s-long) < .15+.05*d)
        if there.mean() < .1: continue
        keep = np.sqrt((1-scene.alpha[by[there], 1])*(1-scene.scatter[by[there]])*(1-scene.passes[by[there]])).mean()
        out.append([*m.tolist(), float(m@eye-d), float(there.mean()*keep)])
    return out


def probe(scene, eye, h, rays, seed):
    """聞く位置1か所の結果。"""
    c = speed(h["temperature"])
    air = absorption(BANDS, h["temperature"], h["humidity"])/4.343
    hist, path, lost, bright = trace(scene, eye, rays, np.random.default_rng(seed), c, air)
    wait = min(.08, path/c)
    at = (np.arange(len(hist))+.5)*BIN
    if lost > .3:         # 開けた所では、遠くの壁から返ってくるまで待つ
        late = np.where(at > .02, hist[:, 1], 0)
        if late.sum() > 0: wait = float(np.clip(at[np.searchsorted(np.cumsum(late), .1*late.sum())], wait, .4))
    rest = hist[at >= wait]
    return dict(eye=[round(float(v), 3) for v in eye], rt=[round(decay_time(hist[:, b]), 4) for b in range(3)],
                level=round(float(np.sqrt(rest[:, 1].sum())), 5), wait=round(wait, 5), path=round(path, 3),
                open=round(lost, 4), bright=round(min(1.2, bright), 4),
                planes=[[round(v, 4) for v in p] for p in planes(scene, np.asarray(eye, float), c)])


def couple(scene, eyes, i, h, rays, wait):
    """位置 i の音が、番号の大きい各位置へ響きとして届く強さ。逆向きは同じ値になる（相反）。

    跳ね返った点から各位置が見えるかを数える。入口や窓から漏れる響きと、部屋の中の響きがこれで決まる。"""
    c, at = speed(h["temperature"]), eyes[i+1:]
    out = np.zeros(len(at))
    if not len(at): return out
    air = float(absorption(BANDS[1:2], h["temperature"], h["humidity"])[0]/4.343)
    direct = np.linalg.norm(at-eyes[i], axis=1)
    rng = np.random.default_rng(900+i)
    O, D = np.repeat(eyes[i][None], rays, 0), _sphere(rng, rays)
    E, L = np.full(rays, 1/rays), np.zeros(rays)
    for k in range(1000):
        if not len(O) or E.sum() < 1e-3: break
        if k in (12, 24, 48) and len(O) > 128:
            pick = np.sort(rng.permutation(len(O))[:len(O)//2])
            O, D, E, L = O[pick], D[pick], E[pick]*(len(O)/len(pick)), L[pick]
        t, tri = scene.tree.ray(O, D)
        hit = tri >= 0
        O, D, E, L, t, tri = (x[hit] for x in (O, D, E, L, t, tri))
        if not len(O): break
        O, L, E = O+D*t[:, None], L+t, E*np.exp(-air*t)
        turn = rng.random(len(O)) >= scene.passes[tri]
        n = scene.normal[tri]
        n = np.where((np.einsum("ij,ij->i", n, D) > 0)[:, None], -n, n)
        E = np.where(turn, E*(1-scene.alpha[tri, 1]), E)
        to = at[None]-O[:, None]
        r = np.linalg.norm(to, axis=2)
        cos = np.einsum("ij,ikj->ik", n, to)/np.maximum(r, 1e-9)
        a, b = np.nonzero(turn[:, None] & (cos > 1e-6) & (r > .02) & (L[:, None]+r > direct+c*wait))
        if len(a):
            d = r[a, b]
            block, by = scene.tree.ray(O[a]+n[a]*1e-3, to[a, b]/d[:, None])
            see = np.where(block < d-.01, scene.passes[by], 1.)*np.exp(-air*d)
            out += np.bincount(b, E[a]*see*cos[a, b]/(np.pi*np.maximum(d, .5)**2)*16*np.pi*(REF/2)**2, len(at))
        rough = turn & (rng.random(len(O)) < scene.scatter[tri])
        D = np.where((turn & ~rough)[:, None], D-2*np.einsum("ij,ij->i", D, n)[:, None]*n, D)
        q = n+_sphere(rng, len(O))
        D = np.where(rough[:, None], q/np.maximum(np.linalg.norm(q, axis=1), 1e-9)[:, None], D)
        O = O+np.where(turn[:, None], n, D)*1e-3
    return out


def spots(scene, world, spec, cams, opts):
    """計算する位置。指定が無ければ、カメラの通り道と、そのまわりの歩ける高さに並べる。"""
    if opts["points"]: return np.array(opts["points"], float)
    first = []
    for q in cams or ():
        for p in np.asarray(q.eye, float)[::6]:
            if not first or np.linalg.norm(np.array(first)-p, axis=1).min() > opts["spacing"]*.6: first.append(p)
    game = spec.get("game") or {}
    centers = [p[:2] for p in first]
    for k in ("start", "goal", "at"):
        v = game.get(k)
        v = v.get("at", v.get("place")) if isinstance(v, dict) else v
        if isinstance(v, list) and len(v) >= 2 and all(type(x) in (int, float) for x in v[:2]): centers.append(np.array(v[:2], float))
    if game or not centers: centers.append(np.zeros(2))
    g = opts["spacing"]
    k = np.arange(-int(opts["radius"]/g), int(opts["radius"]/g)+1)*g
    grid = [tuple(np.round(p+[x, y], 2)) for p in centers[:12] for x in k for y in k if x*x+y*y <= opts["radius"]**2]
    rest = [np.array([x, y, float(world.height(x, y))+1.6]) for x, y in dict.fromkeys(grid)]
    out = [p for p in first]
    if rest:
        rest = np.array(rest)
        rest = rest[np.linalg.norm(scene.tree.near(rest)[0]-rest, axis=1) > .25]
    while len(out) < opts["probes"] and len(rest):              # 離れた所から順に足す
        gap = np.min([np.linalg.norm(rest-p, axis=1) for p in out], 0) if out else -np.linalg.norm(rest-rest.mean(0), axis=1)
        i = int(np.argmax(gap))
        if out and gap[i] < g*.6: break
        out.append(rest[i])
        rest = np.delete(rest, i, 0)
    return np.array(out[:opts["probes"]])


def _same(a, b):
    return (isinstance(a, dict) and set(a) == set(b) and
            all(a[k][0] == b[k][0] and np.abs(np.subtract(a[k][1:], b[k][1:])).max() <= .02 for k in b))


def _conditions(h):
    return dict(version=VERSION, options=h["simulate"], temperature=h["temperature"], humidity=h["humidity"])


def compute(world, spec, h, cams=None):
    scene, table, stamp = gather(world, h["simulate"]["materials"])
    at = spots(scene, world, spec, cams, h["simulate"])
    if not len(at): raise ValueError("計算する位置がありません。hearing.simulate.points で指定してください")
    from concurrent.futures import ThreadPoolExecutor
    with ThreadPoolExecutor(4) as pool:                 # 位置ごとに乱数を分けるので、並べても結果は同じ
        rows = list(pool.map(lambda q: probe(scene, q[1], h, h["simulate"]["rays"], 100+q[0]), enumerate(at)))
        far = list(pool.map(lambda i: couple(scene, at, i, h, h["simulate"]["rays"]//2, rows[i]["wait"]), range(len(at))))
    pairs = np.diag([p["level"] for p in rows])
    for i, e in enumerate(far): pairs[i, i+1:] = pairs[i+1:, i] = np.sqrt(e)
    # 開けた所は届く光線が少なく、残響時間がばらつく。近くの開けた所どうしで、響きの強さを重みにしてならす。
    rt = [np.log(p["rt"]) for p in rows]
    for i, p in enumerate(rows):
        if p["open"] < .3: continue
        near = [k for k, q in enumerate(rows) if q["open"] >= .3 and np.linalg.norm(at[k]-at[i]) <= 2*h["simulate"]["spacing"]]
        p["rt"] = np.exp(np.average([rt[k] for k in near], 0, [rows[k]["level"]**2+1e-9 for k in near])).round(4).tolist()
    return dict(_conditions(h), stamp=stamp, materials=table, probes=rows, pairs=pairs.round(5).tolist())


def check(d):
    """読み込んだ計算結果の形と値。"""
    ok = isinstance(d, dict) and d.get("version") == VERSION and isinstance(d.get("probes"), list) and 1 <= len(d["probes"]) <= 128
    try:
        for p in d["probes"] if ok else ():
            v = np.array([*p["eye"], *p["rt"], p["level"], p["wait"], p["path"], p["open"], p["bright"]], float)
            q = np.array(p["planes"], float).reshape(-1, 5)
            ok &= (len(v) == 11 and np.isfinite(v).all() and np.isfinite(q).all() and len(q) <= 6 and (v[3:6] > 0).all()
                   and v[3:6].max() <= 12 and 0 <= v[6] < 100 and 0 <= v[7] <= .4 and v[8] > 0)
        if ok:
            m = np.array(d["pairs"], float)
            ok = m.shape == (len(d["probes"]),)*2 and np.isfinite(m).all() and (m >= 0).all() and m.max() < 100
    except (KeyError, TypeError, ValueError): ok = False
    if not ok: raise ValueError("空間の計算結果が不正です。--simulate で作り直してください")
    return d


def stored(folder): return Path(folder)/"sounds"/"space.json"


def prepare(cfg, folder, world=None, spec=None, cams=None):
    """再生に使う計算結果。作品に保存した物 → 前に計算した物 → 今計算する、の順。計算しない設定なら None。"""
    from .presets import resolve
    h = resolve(cfg["hearing"])
    if h["simulate"] is None: return None
    file = stored(folder)
    saved = json.loads(file.read_text("utf8")) if file.is_file() else None
    if saved is not None and (world is None or saved.get("version") == VERSION): check(saved)
    elif saved is not None: saved = None              # 前の版の結果。場面があるので計算し直せる
    want = json.loads(json.dumps(_conditions(h)))
    if world is None:
        if saved is None: raise ValueError("先に python -m halo.acoustics.hearing 作品 --simulate で空間を計算してください")
        return saved
    if saved and all(saved.get(k) == v for k, v in want.items()):
        eyes = np.array([p["eye"] for p in saved["probes"]])
        reach = 2.5*h["simulate"]["spacing"]
        near = all(np.linalg.norm(eyes[:, None]-np.asarray(q.eye, float)[::6], axis=2).min(0).max() <= reach for q in cams or ())
        if near and _same(saved.get("stamp"), gather(world, h["simulate"]["materials"])[2]): return saved
    route = [np.round(np.asarray(q.eye, float)[::6], 2).tolist() for q in cams or ()]
    stamp = gather(world, h["simulate"]["materials"])[2]
    game = (spec or {}).get("game")
    key = hashlib.sha256(json.dumps([want, stamp, route, game], sort_keys=True).encode()).hexdigest()[:20]
    kept = CACHE/f"hearing_{key}.json"
    if kept.is_file():
        try: return check(json.loads(kept.read_text("utf8")))
        except ValueError: pass
    d = compute(world, spec or {}, h, cams)
    save(kept, d)
    return d


def save(path, d):
    import os
    import tempfile
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, name = tempfile.mkstemp(dir=path.parent, suffix=".tmp")
    with os.fdopen(fd, "w", encoding="utf8") as f: json.dump(d, f, ensure_ascii=False)
    os.replace(name, path)


class Spot:
    """計算した位置1つ。Room と同じ読み方ができる。"""
    key, faces, outdoor = "simulate", ("planes",), False

    def __init__(s, p, h, ref=2.):
        s.eye = np.array(p["eye"], float)
        s.c = speed(h["temperature"])
        s.planes = np.array(p["planes"], float).reshape(-1, 5)
        rt, level = np.array(p["rt"], float), p["level"]*ref/REF
        raw = max(p["level"], 1e-6)
        s.wait, s.path, s.bright, s.open = p["wait"], p["path"], p["bright"], p["open"]
        a = np.ones(len(s.planes))
        if h["toward"]:                    # 計算した響きを、名前で選んだ場所へ寄せる
            goal, w = h["toward"]
            g = Room(goal, dict(h, wet=1., rt=1., early=1.), ref)
            rt = np.exp((1-w)*np.log(rt)+w*np.log(np.maximum(.08, g.rt)))
            level = np.exp((1-w)*np.log(max(level, 1e-3))+w*np.log(max(g.level, 1e-3)))
            s.wait, s.path = (1-w)*s.wait+w*g.wait, float(np.exp((1-w)*np.log(s.path)+w*np.log(g.path)))
            s.bright, s.open, a = (1-w)*s.bright+w*g.bright, (1-w)*s.open+w*g.outdoor, a*(1-w)
        s.reflect = s.planes[:, 4]*a*h["early"]
        s.energy = level**2
        s.level = level*h["wet"]
        s.rt = np.clip(rt*h["rt"], .05, 12.)
        s.late = s.level > 1e-4
        s.scale = s.level/raw                       # 計算した強さ → 使う強さ。よその位置から届く響きにも掛ける
        s.distance = None
        s.size = np.full(3, 2*s.path)

    def sends(s, d):
        if not s.late: return np.zeros_like(d)
        far = 5*s.path
        near = np.minimum(d, far)
        inside = np.exp(-.02*near/max(.1, s.rt[1]))*np.minimum(1, far/np.maximum(d, 1e-3))
        w = min(1., 2*s.open)
        return s.level*((1-w)*inside+w*np.minimum(1, (2/np.maximum(d, 1e-3))**.5))

    def images(s, eye, diff):
        """面ごとに音源を映した位置。面の裏側にある音や耳では鳴らさない。"""
        n = len(s.planes)
        out, extra, ratio = np.repeat(diff[:, None], 6, 1), np.zeros((len(diff), 6)), np.zeros((len(diff), 6))
        if not n: return out, extra, ratio
        m, at = s.planes[:, :3], s.planes[:, 3]
        ear = m@eye-at
        src = diff@m.T+ear
        out[:, :n] -= 2*src[..., None]*m
        base = np.maximum(.12, np.linalg.norm(diff, axis=1))[:, None]
        far = np.maximum(np.linalg.norm(out[:, :n], axis=2), base)
        extra[:, :n] = far-base
        ratio[:, :n] = np.where((src > 0) & (ear > 0), s.reflect*base/far, 0)
        return out, extra, ratio


def networks(rooms, most=3):
    """似た響きの位置をまとめ、残響の計算を most 系統までにする。→ 位置ごとの系統番号, 系統の代表"""
    f = np.array([[*np.log(r.rt), .5*np.log(r.path)] for r in rooms])
    groups = [[i] for i in range(len(rooms))]
    while len(groups) > 1:
        c = np.array([f[g].mean(0) for g in groups])
        d = np.linalg.norm(c[:, None]-c, axis=2)+np.eye(len(c))*1e9
        i, j = sorted(np.unravel_index(int(d.argmin()), d.shape))
        if len(groups) <= most and d[i, j] > .12: break
        groups[i] += groups.pop(j)
    index = np.zeros(len(rooms), int)
    out = []
    for k, g in enumerate(groups):
        index[g] = k
        out.append(SimpleNamespace(rt=np.exp(f[g, :3].mean(0)), path=float(np.exp(2*f[g, 3].mean())), c=rooms[0].c,
                                   wait=float(np.mean([rooms[i].wait for i in g])), late=any(rooms[i].late for i in g)))
    return index, out
