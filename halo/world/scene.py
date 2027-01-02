# Copyright (c) 2026 Lida
"""置き方と組み立て。world.build(w) → World"""
import time
from .mesh import *
from . import nature as nt, building as bd, places
from .ground import Ground, Lake, Path, Terrace, Pad, Cuts
from .items import check, SpecError
from . import models, glb_asset, placement, tracks, contacts, shape_edit
from .placement import SOLID
from . import seasons
WILD = ("tree", "cherry", "pine", "rock", "crystal")
EMIT = ("glow", "glass", "crystal", "firefly")
LIMIT = 2_000_000


def darkness(sky): L = float((.5 * lin(sky["top"]) + .5 * lin(sky["horizon"])) @ [.2126, .7152, .0722]); return float(np.clip(1 - (L - .015) / .22, 0, 1))


def materials(tint, glow):
    c = lambda h: tuple(color(h) * tint); M = lambda n, **k: Material(n, (1, 1, 1), k.pop("role", "world"), vcol=True, rim=k.pop("rim", 0.), world=True, **k)
    return dict(ground=M("ground", relief=("stone", .30, .03), noise=(.55, c("#5f8f48"), .30), ink=0, shadow=True), earth=M("earth", relief=("stone", .12, .02), noise=(1.6, c("#a78a62"), .30), ink=0), stoneground=M("stoneground", relief=("stone", .20, .02), rough=.8, noise=(.8, c("#8f897d"), .30), ink=0), sand=M("sand", relief=("stone", .05, .006), noise=(.45, c("#d2b987"), .35), ink=0), snow=M("snow", noise=(.35, c("#c9d6ea"), .30), ink=0), far=M("far", noise=(.018, c("#4f7566"), .30), ink=0), farsand=M("farsand", noise=(.018, c("#c2a877"), .30), ink=0), farsnow=M("farsnow", noise=(.018, c("#a9bcd8"), .35), ink=0),
        puff=M("puff", relief=("foliage", .17, 0.), through=.8, rough=.65, ink=0), leaf=M("leaf", both=True, through=.9, rough=.6, ink=0, shadow=False), leafsolid=M("leafsolid", through=.2, rough=.6, ink=0), bark=M("bark", relief=("wood", .05, .02), noise=(5., c("#3a2a26"), .35), ink=1.), blade=M("blade", through=.3, rough=.95, double=False, ink=0, shadow=False), stone=M("stone", relief=("stone", .16, .014), rough=.8, noise=(1.9, c("#77747c"), .22), ink=1.2), wood=M("wood", relief=("wood", .035, .003), rough=.7, noise=(3.4, c("#4a3428"), .16), ink=1.), plaster=M("plaster", relief=("stone", .05, .0015), noise=(.9, c("#cdbfae"), .22), ink=1.), roof=M("roof", relief=("stone", .10, .006), rough=.7, noise=(1.1, c("#3e3a48"), .14), ink=1.), paint=M("paint", ink=1.2, rim=.05), iron=M("iron", relief=("hammered", .02, .0006), rough=.4, role="metal", ink=.8, gloss=.3, rim=.1), cloth=M("cloth", relief=("plain", .003, .0006)),
        glass=Material("glass", (1, 1, 1), "flat", vcol=True, ink=0), glow=Material("glow", (1, 1, 1), "flat", vcol=True, ink=0, emit=.35 * glow, shadow=False), crystal=M("crystal", rough=.12, ink=1., rim=.45), petal=M("petal", through=.6, rough=.8, ink=0, shadow=False), flake=Material("flake", (1, 1, 1), "flat", vcol=True, ink=0, shadow=False), firefly=Material("firefly", (1, 1, 1), "flat", vcol=True, ink=0, shadow=False, emit=1.2), foam=Material("foam", (1, 1, 1), "flat", vcol=True, alpha=.55, ink=0, shadow=False))


class Space:
    """場所取り。円の集まり"""
    def __init__(s): s.c = np.zeros((0, 3)); s.who = []
    def add(s, x, y, r, who): s.c = np.r_[s.c, [[x, y, r]]]; s.who.append(who)
    def hit(s, x, y, r):
        """重なりの深さ（m）と相手。重ならなければ (0, None)"""
        if not len(s.c): return 0., None
        d = s.c[:, 2] + r - np.hypot(s.c[:, 0] - x, s.c[:, 1] - y); i = int(d.argmax()); return (float(d[i]), s.who[i]) if d[i] > 0 else (0., None)
    def inside(s, P, pad=0.):
        """点がどれかの円の中にあるか（まとめて）"""
        o = np.zeros(len(P), bool)
        for x, y, r in s.c: o |= np.hypot(P[:, 0] - x, P[:, 1] - y) < r + pad
        return o


def circles(it, x, y, turn, sc):
    """部品がふさぐ円の列 (x, y, r)"""
    t = it["type"]; R = rotz(turn)[:2, :2]; k = it["scale"] * sc
    def line(w, r, oy=0.): n = max(1, int(np.ceil(w / r))); return [(*(R @ [u, oy] + [x, y]), r) for u in (np.linspace(-w / 2 + r * .5, w / 2 - r * .5, n) if n > 1 else [0.])]
    if t in ("tree", "cherry"): return [(x, y, it["height"] * k * it["full"] * (.32 if t == "tree" else .37))]
    if t == "pine": return [(x, y, it["height"] * k * it["full"] * .23)]
    if t == "rock": return [(x, y, it["size"] * k * .62)]
    if t == "crystal": return [(x, y, it["height"] * k * .42)]
    if t == "pillar": return [(x, y, it["height"] * k * .16)]
    if t == "lamp": return [(x, y, .42 * k)]
    if t == "bench": return line(it["width"] * k + .1, .42 * k)
    if t == "fence": return line(it["length"] * k, .30)
    if t == "tower": return [(x, y, (it["width"] / 2 + 1.0) * k)]
    if t == "asset": return [(x, y, it["foot"] * k)]
    if t == "house": W, D = it["width"], it["depth"]; e = 2. if it["style"] == "shrine" else .9; n = max(1, int(np.ceil(max(W, D) / min(W, D)))); r = np.hypot(W / n / 2, D / 2) if W >= D else np.hypot(D / n / 2, W / 2); return [(*(R @ ([u, 0] if W >= D else [0, u]) * k + [x, y]), (r + e) * k) for u in (np.arange(n) - (n - 1) / 2) * max(W, D) / n]
    if t == "arch": p = max(.32, it["width"] * .24); return [(*(R @ [q * (it["width"] / 2 + p / 2) * k, 0] + [x, y]), max(p, it["depth"]) * .62 * k) for q in (-1, 1)]
    if t == "torii": W = it["height"] * .86; return [(*(R @ [q * (W / 2 + .035 * it["height"]) * k, 0] + [x, y]), it["height"] * .085 * k) for q in (-1, 1)]
    return []


class World:
    tracked = ()
    contacts = None
    fluid = None
    def __init__(s): s.parts, s.notes, s.lights, s.sky, s.objects, s.stats, s._move = [], [], [], None, [], {}, []
    def height(s, x, y): return s.ground.height(x, y)
    def underfoot(s, x, y):
        """足元の種類 grass・dirt・stone・sand・snow（足音に使う）"""
        for room in getattr(s, "interiors", ()):
            if np.isfinite(room(x,y)): return "stone"
        q = np.array([float(x)]), np.array([float(y)]); t = s.ground.type
        for p in getattr(s, "paths", ()):
            if p.near(*q)[0][0] < p.w / 2 + .05: return "dirt" if p.kind == "dirt" else "stone"
        if any(l.q(*q)[0] < 1.06 for l in getattr(s, "lakes", ())): return "snow" if t == "snow" else "sand"
        if np.hypot(x, y) < getattr(s, "plaza", 0) or t == "none": return "stone"
        return "grass" if t == "stone" else t
    def update(s, t):
        """時刻 t 秒の、動く部品の新しい点 {名前: V}"""
        if s.contacts: s.contacts.seek(t)
        vertices = {n: f(float(t)) for n, f in s._move}
        tracks.update(s, t, vertices)
        return vertices
    def drift(s, R, t, stage):
        """舞う花びらや葉だけを、時刻 t 秒の場所に置く（映り込みを区切りの時刻で写す時に使う）。当たりや配置キーは進めない"""
        for n, f in s._move:
            if n in R.mesh:
                p = stage._part(n)
                R.add(p, V=f(float(t)), recalc_normals=not stage._flat_moving[n], skip_weld=stage._flat_moving[n])


def _expand(items):
    out, sky, ground = [], None, None
    for i, (it, name) in enumerate(zip(items, placement.identities(items))):
        q = check(i, it)
        q["_source"] = (i, name, "")
        if q["type"] != "place": out.append(q); continue
        try: p = places.get(q["name"], q["time"], q["seed"])
        except KeyError as e: raise SpecError(f"world.items[{i}]（place）: {e.args[0]}")
        if sky is None: sky, ground = p["sky"], p["ground"]
        out += [dict(check(j, x), _source=(i, name, f"{j}.")) for j, x in enumerate(p["items"])]
    return out, sky, ground


def _merge_explicit(rules, base, given):
    """place 由来の base に対し、given で既定値と異なる項目だけ上書きする"""
    merged = dict(base)
    for k, r in rules.items():
        if k in given and given[k] != r[3]:
            merged[k] = given[k]
    return merged


def build(w, folder=None):
    """w: spec.normalize の world。folder: asset の相対パスの元。戻り値 World"""
    from .. import spec
    t0 = time.time(); S = World(); items, sky, gr = _expand(w.get("items", []))
    S.sky = spec.table("world.sky", spec.SKY, _merge_explicit(spec.SKY, sky, w.get("sky") or {}) if sky else w["sky"])
    g = spec.table("world.ground", spec.GROUND, _merge_explicit(spec.GROUND, gr, w.get("ground") or {}) if gr else w["ground"])
    S.wind = w.get("wind") or spec.table("world.wind", spec.WIND, {})
    season = w.get("_season")           # 作品の climate.json の季節（world/seasons.py）
    items = seasons.items(items, season)
    G = S.ground = Ground(g); seasons.ground(G, season); sp = S.space = Space(); dark = darkness(S.sky); tint = np.array([1, 1, 1.]) * (1 - dark) + dark * np.array([.36, .46, .80]); S.tint, S.dark = tint, dark; B = {}; L = S.lights
    if w.get("brushes"):
        from .sculpt import Stroke
        G.brushes=[Stroke(r) for r in w["brushes"]]
    if "river" in w:
        from .routes import River
        G.river=River(w["river"])
    def M(name):
        if name not in B:
            B[name] = Mesh()
            if w.get("instancing", False) and name in ("grass", "lawn"): B[name].tufts = []
            if w.get("instancing", False) and not w.get("_snowy") and name in ("tree", "cherry", "pine", "rock", "woods"): B[name].grove = []      # 雪は木ごとに白さが違うので、1本ずつ描く
        return B[name]
    snow = g["type"] == "snow"; leafy = g["type"] in ("grass", "stone")
    # 1. 地面の形を変える物
    for it in items:
        if it["type"] == "water": m = Lake(it, G); G.mods.append(m)
    for it in items:
        if it["type"] == "path":
            path=Path(it,G)
            if path.spans:G.crossing=True
            G.mods.append(path)
    steps = []
    for it in items:
        if it["type"] == "stairs":
            for x, y, tn in _spots(it): m = Terrace(it, (x, y), tn, G); G.mods.append(m); G.walk.append(m.step); steps.append((it, x, y, tn, m)); [sp.add(*(m.R @ [0, v] + m.at), m.w * .5 + .5, "stairs") for v in np.arange(0, m.L + m.w * .3, m.w * .4)]
    lakes = S.lakes = [m for m in G.mods if isinstance(m, Lake)]; paths = S.paths = [m for m in G.mods if isinstance(m, Path)]
    def wet(x, y): return any(m.q(x, y) < 1.0 for m in lakes)
    def shore(P, k=1.03):
        o = np.zeros(len(P), bool)
        for m in lakes: o |= m.q(P[:, 0], P[:, 1]) < k
        if G.profile in ("stream","coast","kibune"):
            from .landform import bank
            o |= bank(G,P[:,0],P[:,1]) < (2.7 if G.profile=="coast" else .56)
        return o
    def onpath(P, e=0.): o = np.zeros(len(P), bool); [o.__ior__(m.near(P[:, 0], P[:, 1])[0] < m.w / 2 + e) for m in paths]; return o
    # 2. 置く位置。指定された物が先、散らす物は空いた所へ
    clear = min(g["flat"] * .6, 5.); put = []
    start = len(sp.who)
    raw = w.get("items", [])
    edited = any(item.get("layout") for item in raw)
    solid = [it for it in items if it["type"] in SOLID]
    loaded = {}
    for it in solid:
        if it["type"] != "asset": continue
        path = models.asset_path(it["file"], folder)
        if path.suffix.lower() == ".json":
            key = (path, it["height"])
            if key not in loaded: loaded[key] = models.load(path, it["height"], tint)
            it["model"], it["foot"] = loaded[key]
        else:
            it["mesh"], it["foot"] = _asset(it, path)
    for scat in (False, True):
        for n, it in enumerate(solid):
            loose = it["arrange"] == "scatter" and (it["count"] > 1 or "radius" in it["given"])
            if loose != scat: continue
            rng = np.random.default_rng([it["seed"], n, 77]); J = it["jitter"]
            if not loose:
                for x, y, tn in _spots(it):
                    sc = 1.; C = circles(it, x, y, tn, sc)
                    for c in (() if edited else C):
                        d, who = sp.hit(*c)
                        if d > .25 and it["type"] not in ("fence",) and who != "fence": S.notes.append(f"{it['type']} [{x:.1f}, {y:.1f}] が {who} と {d:.1f} m 重なっています"); break
                    if not edited and wet(x, y): S.notes.append(f"{it['type']} [{x:.1f}, {y:.1f}] は水の中です")
                    [sp.add(*c, it["type"]) for c in C]; put.append((it, x, y, tn, sc, 0))
                continue
            made = 0; r0, r1 = it["radius"]
            for _ in range(it["count"] * 40):
                if made == it["count"]: break
                a = rng.uniform(0, 2 * np.pi); r = np.sqrt(rng.uniform(r0 * r0, r1 * r1)); x, y = it["at"][0] + r * np.cos(a), it["at"][1] + r * np.sin(a); sc = 1 + rng.uniform(-J, J); tn = rng.uniform(0, 360) if it["type"] in WILD else np.degrees(np.arctan2(it["at"][0] - x, y - it["at"][1])) + it["turn"]; C = circles(it, x, y, tn, sc); q = max(c[2] for c in C); e = np.array([[c[0], c[1]] for c in C])
                if np.hypot(x, y) < clear + q or any(sp.hit(*c)[1] for c in C) or shore(e, 1.04).any() or any((m.near(e[:, 0], e[:, 1])[0] < m.w / 2 + (.6 if it["type"] in ("tree", "cherry", "pine") else q)).any() for m in paths): continue
                if lakes and any((m.q(e[:, 0], e[:, 1]) - 1).min() * m.R < q * (.45 if it["type"] in ("tree", "cherry", "pine") else 1) for m in lakes): continue
                if G.slope(x, y) > (.75 if it["type"] in WILD else .3): continue
                if len(steps) and any(((lambda p: (abs(p[0]) < m.w / 2 + q + .5) & (p[1] > -2.5) & (p[1] < m.L + 1.5))(m.loc(x, y))) for *_, m in steps): continue
                [sp.add(*c, it["type"]) for c in C]; put.append((it, x, y, tn, sc, 1)); made += 1
            if made < it["count"]: S.notes.append(f"{it['type']}: 空きが足りず {it['count']} のうち {made} だけ置きました")
    info = placement.apply(raw, put, sp, start, circles, wet, S.notes)
    for row in put:
        it = row[0]
        x, y, tn, sc = info[id(row)][0]
        if it["type"] in ("house", "tower") or (it["type"] == "asset" and it["foot"] > 1.5): q = circles(it, x, y, tn, sc); r = max(np.hypot(c[0] - x, c[1] - y) + c[2] for c in q); G.mods.append(Pad(x, y, r, G))
    # 3. 地面
    cuts = w.get("surfaces", {}).get("cuts")
    if cuts:
        G.cuts = Cuts(cuts)
        G.mods.append(G.cuts)
    if g["type"] != "none": _ground(S, G, M("ground"), paths, lakes, leafy, w.get("_game_paint"))
    # 4. 部品
    near = sorted([p for p in put if p[0]["type"] in ("tree", "cherry", "pine") and p[5]], key=lambda p: np.hypot(p[1], p[2])); rank = {id(p): i for i, p in enumerate(near)}; group = {}
    for p in put:
        it, x, y, tn, sc, loose = p; t = it["type"]; d = np.hypot(x, y); lod = 0 if not loose else 0 if d < 26 and rank.get(id(p), 0) < 26 else 1 if d < 75 else 2
        if t in ("rock", "crystal"): lod = 0 if d < 30 else 1
        group.setdefault((id(it), lod), []).append(p)
    for (_, lod), ps in group.items():
        it = ps[0][0]; t = name = it["type"]
        coords, records = zip(*(info[id(p)] for p in ps))
        X = np.array(coords, float)
        z = _foot(G, it, X) + [o["lift"] for o in records]
        k = it["scale"] * X[:, 3]
        for o, (a, b, tn, sc), zz in zip(records, X, z):
            feet = [c[:2] for c in circles(it, a, b, tn, sc)] if t in ("arch", "torii") else [(a, b)]
            o.update(type=t, x=a, y=b, z=float(zz), turn=float(tn), scale=float(it["scale"] * sc), feet=feet)
            S.objects.append(o)
        lit = dark if it.get("lit") is None else it["lit"]
        if t in WILD:
            v = min(len(ps), (4, 4, 3)[lod]); fn = dict(tree=nt.tree, cherry=lambda k, s, l: nt.tree(k, s, l, True), pine=nt.pine, rock=nt.rock, crystal=nt.crystal)[t]; kk = dict(it, top="#f4f8ff", moss=max(it["moss"], .9)) if t == "rock" and snow else it
            if t=="pine" and g["fine_trees"] and lod<2:
                fn=nt.fir
                kk=dict(kk,frost=snow)
            for i in range(v):
                first = M(name).n
                s = np.arange(i, len(ps), v)
                m = fn(seasons.leaf(kk, i), it["seed"] * 13 + i, lod)
                if snow and t!="rock" and fn is not nt.fir: m=_snow(m, *(.12,.34) if t=="pine" else ())
                rng = np.random.default_rng([it["seed"], i, 5])
                tt = np.repeat(1 + rng.uniform(-.07, .07, (len(s), 1)), 3, 1) if t != "crystal" else None
                M(name).copies(m, np.c_[X[s, :2], z[s]], X[s, 2], k[s], tint=tt, wind=dict(tree=.055, cherry=.06, pine=.035).get(t))
                for j, ix in enumerate(s):
                    records[ix]["spans"].append(("world." + name, first + j * m.n, first + (j + 1) * m.n))
            if t == "crystal" and it["glow"] > 0:
                for j, o in enumerate(records): o["light"] = len(L) + j
                [L.append((x, y, zz + .5 * it["height"] * q, color(it["color"]), it["glow"] * (.25 + .9 * dark), 2.6 * it["height"] * q + 1)) for (x, y, *_), zz, q in zip(X, z, k)]
            continue
        if t == "fence":
            for o, (x, y, tn, sc), q in zip(records, X, k):
                n = max(1, int(round(it["length"] * q / 1.7)))
                u = np.linspace(-.5, .5, n + 1) * it["length"] * q
                P = np.c_[u, 0 * u] @ rotz(tn)[:2, :2].T + [x, y]
                first = M(name).n
                M(name).append(bd.fence(it, np.c_[P, G.surface(P[:, 0], P[:, 1]) + o["lift"]], it["seed"]))
                o["spans"].append(("world." + name, first, M(name).n))
            continue
        for i, ((x, y, tn, sc), q, zz) in enumerate(zip(X, k, z)):
            if t == "lamp":
                if i == 0: m, hz = bd.lamp(it, it["seed"], it["light"] * (.25 + .75 * dark))
                records[i]["light"] = len(L)
                L.append((x, y, zz + hz * q, color(it["color"]), it["light"] * (.10 + 1.5 * dark), 6.5 * q))
            elif "model" in it:
                index = len(S.objects) - len(ps) + i
                S.objects[index]["file"] = it["file"]
                for part in models.place(it["model"], index, (x, y, zz), tn, q, edits=records[i].get("edits")):
                    records[i]["spans"].append((part.name, 0, len(part.V)))
                    S.parts.append(part)
                continue
            elif t == "asset":
                index = len(S.objects) - len(ps) + i
                S.objects[index]["file"] = it["file"]
                part = glb_asset.place_glb(
                    it["mesh"],
                    index,
                    (x, y, zz),
                    tn,
                    q,
                    file=it["file"],
                    edits=records[i].get("edits"),
                    tint=tint,
                    emit=EMIT,
                )
                records[i]["spans"].append((part.name, 0, len(part.V)))
                S.parts.append(part)
                continue
            elif i == 0 or t in ("house", "tower", "pillar") and len(ps) < 24: m = dict(pillar=bd.pillar, arch=bd.arch, bench=bd.bench, torii=bd.torii).get(t, lambda a, b: (bd.house if t == "house" else bd.tower)(a, b, lit))(it, it["seed"] + i)
            m = _snow(m) if snow and i == 0 and t != "asset" else m
            if t in ("house", "tower") and lit > .1:
                records[i]["light"] = len(L)
                f = rotz(tn) @ [0, -(it["depth"] if t == "house" else it["width"]) / 2 - 1.2, 0]; L.append((x + f[0] * q, y + f[1] * q, zz + 1.5, color("#ffbf6a"), .8 * lit, 5.5 * q))
            first = M(name).n
            edits_i = records[i].get("edits")
            M(name).join(shape_edit.apply_mesh(m, edits_i) if edits_i else m, (x, y, zz), tn, q)
            records[i]["spans"].append(("world." + name, first, M(name).n))
    for it, x, y, tn, m in steps: st = bd.stairs(it, it["seed"]); M("stairs").join(_snow(st) if snow else st, (x, y, m.z0), tn, it["scale"])
    for m in lakes: _water(S, G, M, m, snow, sp, paths)
    if G.profile in ("stream","coast","kibune"):
        from .landform import continuation
        continuation(S,G)
    if getattr(G,"river",None) is not None:
        from .riverside import _wall
        for side in G.river.sides:
            _wall(M("revetment"),side,np.random.default_rng([G.seed,326+side]),G.river)
    S.bridges=[]
    for m in paths:
        _paving(S,G,M("path"),m)
        if m.spans:
            from .bridges import build as bridge
            bridge(S,G,m,M("bridge"))
    if g["type"] == "stone": _plaza(S, G, M("paving"), g["flat"], paths, lakes, sp)
    for n, it in enumerate(items):
        if it["type"] in ("flowers", "grass"):
            name="fern" if it.get("style")=="fern" else it["type"]
            _plants(S, G, M(name), it, n, sp, shore, onpath)
    if G.profile=="kibune":
        from .riverside import build as riverside
        riverside(G,M,S)
    elif g["type"] == "grass": _lawn(G, M("lawn"), sp, shore, onpath, g)
    if g["type"] in ("grass", "snow", "stone") and G.profile not in ("kibune","alpine"): _woods(S, G, M("woods"), sp, shore, onpath, g, snow, items)
    for n, it in enumerate(items):
        if it["type"] == "petals": _petals(S, G, M, it, n)
    # 5. 夜の色と灯り、部品にまとめる
    mats = materials(tint, dark)
    if getattr(G, "far", None):
        from dataclasses import replace
        tone = tuple(color(G.far) * tint)
        for name in ("ground", "far"): mats[name] = replace(mats[name], noise=(mats[name].noise[0], tone, mats[name].noise[2]))
    if G.profile=="kibune" or any(it.get("style")=="lodge" for it in solid):
        mats["checks"]=Material("checks",(1,1,1),"world",vcol=True,world=True,
                                rough=.93,shadow=False,ink=0,both=True)
    if G.profile=="kibune":
        from .riverside import foliage_textures,paving
        from dataclasses import replace
        mats["lane"]=replace(mats["stone"],name="lane",rough=.94,texture=paving(G.seed),
                             relief=("stone",.042,.0014),ink=0)
        for name,tex in zip(("broadleaf","hillside"),foliage_textures()):
            mats[name]=Material(name,(1,1,1),"world",texture=tex,vcol=True,world=True,
                                both=True,through=.25,rough=.84,shadow=True,ink=0,cutout=True)
    for it in solid:
        if "mesh" in it: mats.update(it["mesh"].tex)
    for name, m in B.items():
        if not m.n: continue
        m.done(); own = np.array([x in EMIT for x in m.names]); e = np.zeros(len(m.V), bool); e[m.T[own[m.m]].ravel()] = True; C = np.where(e[:, None], m.C, m.C * tint); base = m.C
        if any(x == "crystal" for x in m.names): C = m.C * (1 + .35 * dark)
        m.set(C=np.clip(C, 0, 6)); P = m.part("world." + name, mats); S.parts.append(P)
        if hasattr(m,"grain_coords"):P.solid_xyz=m.grain_coords
        if getattr(m, "tufts", None):
            from .instances import attach
            attach(P, m.tufts, tint)
    if w.get("studio"):
        from .studio_layers import assemble
        assemble(S, w["studio"], mats)
    S.parts += S.__dict__.pop("_water", []); S.materials = mats; S.stats = dict(seconds=round(time.time() - t0, 2), triangles=int(sum(len(p.T) for p in S.parts)), by_part={p.name: len(p.T) for p in S.parts}, objects=len(S.objects), lights=len(L))
    if "surfaces" in w:
        from ..shade.solid import apply
        apply(S, w["surfaces"])
    if S.stats["triangles"] > LIMIT: S.notes.append(f"三角形が {S.stats['triangles']:,} で、目安の {LIMIT:,} を超えています。count を減らしてください")
    if S.bridges:
        from .bridges import clearance
        clearance(S)
    tracks.prepare(S)
    if w.get("instancing"):
        from .grove import attach as attach_grove
        moving = {name for obj in S.tracked for name, _, _ in obj["spans"]}
        for p in S.parts:
            m = B.get(p.name.removeprefix("world."))
            if p.name not in moving and getattr(m, "grove", None): attach_grove(p, m.grove)
    if S.tracked or getattr(S, "interiors", None): S.contacts = contacts.Contacts(S)
    if w.get("surfaces", {}).get("fluid"):
        from .fluid import Simulation
        S.fluid = Simulation(S, w["surfaces"])
        for p in S.parts:
            if p.name == "world.ground":
                p.fluid = S.fluid
    return S


def _spots(it):
    """並べ方 → [(x, y, 向き)]"""
    x, y = it["at"]; t = it["turn"]; n = it["count"]
    if it["arrange"] == "ring" and n > 1: a = np.arange(n) * 360 / n; R = it["radius"][1] if "radius" in it["given"] else it["spacing"] * n / (2 * np.pi); return [(x + R * np.sin(np.radians(b + t)), y - R * np.cos(np.radians(b + t)), b + t + 180) for b in a]
    d = np.array([-np.sin(np.radians(t)), np.cos(np.radians(t))]) * it["spacing"]; return [(x + d[0] * i, y + d[1] * i, t) for i in range(n)]


def _foot(G, it, X):
    """足元の高さ。まわりのいちばん低い所に合わせ、浮かないようにする"""
    t = it["type"]; r = {"house": 0, "tower": 0, "rock": .22 * it.get("size", 1), "crystal": .12 * (it.get("height") or 1), "torii": 0, "arch": 0}.get(t, .12) * it["scale"]; z = G.surface(X[:, 0], X[:, 1])
    if t in ("arch", "torii", "bench"):
        for c in range(len(X)): q = circles(it, X[c, 0], X[c, 1], X[c, 2], X[c, 3]); z[c] = min(G.surface(np.array([a[0] for a in q]), np.array([a[1] for a in q])))
        return z
    for a in np.arange(4) * np.pi / 2: z = np.minimum(z, G.surface(X[:, 0] + r * np.cos(a), X[:, 1] + r * np.sin(a))) if r else z
    return z


def _snow(m, lo=.42, hi=.62):
    """上を向いた面に雪"""
    N = m.normals(); skip = np.array([x in ("glow", "glass", "crystal", "iron") for x in m.names]); f = np.zeros(len(m.V), bool); f[m.T[~skip[m.m]].ravel()] = True; w = (ss(lo, hi, N[:, 2]) * f)[:, None]; return m.set(C=m.C * (1 - w) + w * color("#f2f6fd"))


def _paint_cells(vertices, colors, paint):
    # Only inspect vertices covered by the grid. Out-of-bounds and protected land retain their colors.
    from ..core.geom import lin
    layer = np.asarray(paint["layers"], dtype=np.uint8)
    h,w = layer.shape
    x,y = (vertices[:,:2] / paint["cell"]).T
    keep = np.flatnonzero((x >= -w*.5) & (x < w*.5) & (y >= -h*.5) & (y < h*.5))
    i = np.minimum((y[keep]+h*.5).astype(int),h-1)
    j = np.minimum((x[keep]+w*.5).astype(int),w-1)
    kinds = layer[i,j]
    for n,tone in enumerate(("#466863","#ceb38e","#786e69")):
        idx = keep[kinds==n]
        colors[idx] = .15*colors[idx]+.85*lin(tone)


def _ground(S, G, m, paths, lakes, leafy, paint=None):
    V, T = G.mesh(); N = normals(V, T); C = G.paint(V, N); c = V[T].mean(1); r = np.hypot(c[:, 0], c[:, 1]); t = G.type; k = np.full(len(T), {"grass": "ground", "stone": "stoneground", "sand": "sand", "snow": "snow"}[t], object); far = {"sand": "farsand", "snow": "farsnow"}.get(t, "far"); k[r > 170] = far
    if paint:
        _paint_cells(V,C,paint)
    if t == "stone": k[(r > G.flat * 1.3 + 2) & (r <= 170)] = "ground"
    for p in paths: k[p.near(c[:, 0], c[:, 1])[0] < p.w / 2 + .07] = "earth" if p.kind == "dirt" else "stoneground"
    for l in lakes: k[(l.q(c[:, 0], c[:, 1]) < 1.06)] = "sand" if t != "snow" else "snow"
    m.done(); u = sorted(set(k)); m.names = list(u); m.set(V=V, T=T, m=np.array([u.index(x) for x in k]), C=C, G=np.arange(len(V)), K=np.zeros(len(V)), U=np.zeros((len(V), 2))); m.n = len(V)


def _plaza(S, G, m, flat, paths, lakes, sp):
    """中央の敷石（輪に並べた石）"""
    R = min(flat, 22.); w = .92; n = int(R / w); rng = np.random.default_rng(9); base = G.base; top = .03; r0 = np.arange(n) * w; tone = [base * 1.04, base * np.array([.90, .88, .86]), base * np.array([1.05, .98, .90])]
    for i in range(n):
        a, b = max(r0[i], .001) + .016, r0[i] + w - .016; k = max(1, int(round(2 * np.pi * (r0[i] + w / 2) / 1.12))) if i else 1
        if i == 0: V, F = lathe([(b, -.10), (b, top - .012), (b - .012, top)], 28); m.add(V, F, "stone", base * .85, angle=30); continue
        ph = rng.uniform(0, 6.28); q = 4 if i < 5 else 3; t = np.linspace(0, 1, q); g = .016; A0 = ph + np.arange(k) * 2 * np.pi / k; dA = 2 * np.pi / k; ang_i = A0[:, None] + g / a + (dA - 2 * g / a) * t; ang_o = A0[:, None] + g / b + (dA - 2 * g / b) * t; ring = np.concatenate([np.stack([np.cos(ang_o) * b, np.sin(ang_o) * b], -1), np.stack([np.cos(ang_i) * a, np.sin(ang_i) * a], -1)[:, ::-1]], 1); c = ring.mean(1); keep = np.ones(k, bool)
        for p in paths: keep &= p.near(c[:, 0], c[:, 1])[0] > p.w / 2 + .5
        for l in lakes: keep &= l.q(c[:, 0], c[:, 1]) > 1.12
        ring = ring[keep]; k = len(ring); e = 2 * q; zt = top + rng.uniform(-.006, .006, (k, 1)); V = np.concatenate([np.dstack([ring, np.repeat(zt, e, 1)]), np.dstack([ring, np.full((k, e), -.10)])], 1); f = [[j, j + 1, e - 2 - j, e - 1 - j] for j in range(q - 1)] + [[j, e + j, e + (j + 1) % e, (j + 1) % e] for j in range(e)]; T = tris(np.array(f))[0]
        if k: col = np.array(tone[1 if i % 5 == 4 else 0]) * rng.uniform(.90, 1.06, (k, 1)); m.add(V.reshape(-1, 3), (T[None] + np.arange(k)[:, None, None] * 2 * e).reshape(-1, 3), "stone", np.repeat(col, 2 * e, 0), angle=30, orient=False, ink=.7)
    Rm = n * w; G.walk.append(lambda x, y: np.where((np.hypot(x, y) < Rm), top, -1e9)); S.plaza = Rm


def _paving(S, G, m, p):
    rng = np.random.default_rng([p.it["seed"], 21]); L = p.S[-1]; c = color(p.it["color"]) if "color" in p.it["given"] else color("#cfc9bd")
    def at(s, o): x = np.stack([np.interp(s, p.S, p.P[:, k]) for k in (0, 1)], -1); n = np.stack([np.interp(s, p.S, p.N[:, k]) for k in (0, 1)], -1); return x + n * o[..., None]
    from .bridges import covered
    if p.kind == "stone":
        s, top = 0., .03; V, F, C = [], [], []; j = 0
        while s < L - .1:
            d = min(rng.uniform(.62, .95), L - s); k = max(1, int(round(p.w / .95))); u = np.sort(np.r_[0, 1, (np.arange(1, k) + rng.uniform(-.22, .22, k - 1)) / k]) * p.w - p.w / 2
            if p.spans:
                blocked=next((b for a,b in p.spans if a<=s<b),None)
                if blocked is not None:
                    s=blocked
                    continue
                d=min([d]+[a-s for a,b in p.spans if a>s])
                if d<.06:
                    s+=d
                    continue
            for i in range(k):
                g = .014; q = rng.uniform(-.012, .012, 4); a = np.array([s + g, s + g, s + d - g, s + d - g]) + q; o = np.array([u[i] + g, u[i + 1] - g, u[i + 1] - g, u[i] + g]); P = at(a, o); z = np.interp(a, p.S, p.z) + top + rng.uniform(-.005, .005); V.append(np.r_[np.c_[P, z], np.c_[P, z - .12]]); F.append(np.array([[0, 1, 2, 3], [0, 4, 5, 1], [1, 5, 6, 2], [2, 6, 7, 3], [3, 7, 4, 0]]) + j); C.append(np.tile(c * rng.uniform(.86, 1.05), (8, 1))); j += 8
            s += d
        if V:m.add(np.concatenate(V), np.concatenate(F), "stone", np.concatenate(C), angle=20, orient=False, ink=.7)
        def walk(x,y):
            d,z=p.near(x,y)
            on=d<p.w/2
            if p.spans:
                q=np.stack(np.broadcast_arrays(x,y),-1)
                i=p.kd.query(q)[1]
                on&=~covered(p,p.S[i]+((q-p.P[i])*p.T[i]).sum(-1))
            return np.where(on,z+top,-1e9)
        G.walk.append(walk); return
    n = int(L * p.w * (1.1 if p.kind == "dirt" else 14)); n = min(n, 6000); a, o = rng.uniform(0, L, n), rng.uniform(-.5, .5, n) * p.w * 1.02
    if p.kind == "dirt": o = np.where(rng.random(n) < .75, np.sign(o) * p.w * rng.uniform(.38, .55, n), o)
    if p.spans:
        keep=~covered(p,a)
        a,o=a[keep],o[keep]
        n=len(a)
        if n==0:return
    P = at(a, o); V, T = ico(0); q = Mesh(); q.raw(V * [1, .8, .5], T, "stone", c * (1. if p.kind == "gravel" else .92), ink=0); r = rng.uniform(.016, .042, n) * (1 if p.kind == "gravel" else 1.3); m.copies(q, np.c_[P, G.surface(P[:, 0], P[:, 1]) + r * .15], rng.uniform(0, 360, n), r, rng.uniform(.75, 1.1, (n, 1)) * np.ones(3))


def _water(S, G, M, l, snow, sp, paths):
    it = l.it; rng = np.random.default_rng([it["seed"], 41]); n = 160; o = l.ring(1.03, n); V = np.r_[[[*l.c, l.level]], np.c_[o, np.full(n, l.level)]]; T = np.array([[0, i + 1, (i + 1) % n + 1] for i in range(n)]); wt = Material(f"water{len(S.__dict__.setdefault('_water', []))}", tuple(color(it["color"]) * (S.tint * .7 + .3 * S.tint ** 2 if S.dark > 0 else 1)), "water", alpha=.90, ink=0, shadow=False); S._water.append(Part(f"world.water{len(S._water)}", V, T, [wt])); a, b = l.ring(1.004, n * 2), l.ring(1 - .10 / l.R ** .75, n * 2); k = n * 2; q = np.arange(k); w = .5 + .5 * noise(np.cos(q * 2 * np.pi / k) * 9, np.sin(q * 2 * np.pi / k) * 9, 3); b = a + (b - a) * w[:, None]; V = np.r_[np.c_[a, np.full(k, l.level + .012)], np.c_[b, np.full(k, l.level + .012)]]; M("foam").raw(V, np.r_[np.c_[q, (q + 1) % k, k + (q + 1) % k], np.c_[q, k + (q + 1) % k, k + q]], "foam", (.95, .98, 1.), ink=0)
    c = it["stones"]
    if c:
        th = rng.uniform(0, 1, c); R = l.ring(1., 720); P = R[(th * 720).astype(int)]; P = l.c + (P - l.c) * (1 + rng.uniform(-.2, 1.1, (c, 1)) / np.linalg.norm(P - l.c, axis=1)[:, None]); s = rng.uniform(.25, .75, c); ok = ~sp.inside(P, .5)
        for p in paths: ok &= p.near(P[:, 0], P[:, 1])[0] > p.w / 2 + .6
        for i in range(3): j = np.flatnonzero(ok)[i::3]; m = nt.rock(dict(size=1., color="#94949c", moss=.5 if not snow else .95, top="#7f9f56" if not snow else "#f4f8ff"), 60 + i, 1); M("shore").copies(m, np.c_[P[j], G.surface(P[j, 0], P[j, 1]) - .05], rng.uniform(0, 360, len(j)), s[j])
    if G.type in ("grass", "stone"):
        c = int(min(900, 26 * l.R)); R = l.ring(1., 720); P = R[(np.abs(rng.normal(0, 1, c)) * 180 + rng.integers(0, 3, c) * 250).astype(int) % 720]; P = l.c + (P - l.c) * (1 + rng.uniform(-.25, .7, (c, 1)) / np.linalg.norm(P - l.c, axis=1)[:, None]); ok = ~sp.inside(P)
        for p in paths: ok &= p.near(P[:, 0], P[:, 1])[0] > p.w / 2 + .4
        P = P[ok]; t = nt.tuft(.62, 7, 3, .55); M("shore").copies(t, np.c_[P, G.surface(P[:, 0], P[:, 1])], rng.uniform(0, 360, len(P)), rng.uniform(.6, 1.35, len(P)), np.outer(rng.uniform(.8, 1.1, len(P)), seasons.grass("#6f9a4a", getattr(G, "season", None))), wind=.8)
    if it["lilies"]:
        c = it["lilies"]; a = np.linspace(.35, 2 * np.pi - .1, 12); q = Mesh(); V = np.r_[[[0, 0, 0.]], np.c_[np.cos(a), np.sin(a), np.zeros(12)]]; q.raw(V, [[0, i + 1, i + 2] for i in range(11)], "puff", color("#5f9a5a") * np.r_[[[.8]], np.full((12, 1), 1.08)], ink=0); th = rng.integers(0, 720, c); u = 1 - rng.uniform(.12, .55, c) ** 1.4; P = l.c + (l.ring(1., 720)[th] - l.c) * u[:, None]; r = rng.uniform(.14, .34, c); M("lilies").copies(q, np.c_[P, np.full(c, l.level + .02) + rng.uniform(0, .008, c)], rng.uniform(0, 360, c), r); f = nt.flower(dict(height=.10, center="#f5c542"), True)[1:]; j = np.flatnonzero(rng.random(c) < .3)
        for m, cc in zip(f, ("#f7c6dc", None)): M("lilies").copies(m, np.c_[P[j], np.full(len(j), l.level - .05)], rng.uniform(0, 360, len(j)), 2.6, None if cc is None else np.tile(color(cc), (len(j), 1)))


def _field(rng, it, n, patch, seed):
    """散らす点。patch で群れにかたまる"""
    r0, r1 = it["radius"]; m = n * (14 if it.get("style")=="fern" else 5) + 200; a = rng.uniform(0, 2 * np.pi, m); r = np.sqrt(rng.uniform(r0 * r0, r1 * r1, m)); P = np.c_[np.cos(a) * r, np.sin(a) * r] + it["at"]; q = fbm(P[:, 0] / 5.2, P[:, 1] / 5.2, seed + 50, 3); return P[rng.random(m) < 1 - patch + patch * ss(-.05, .30, q) * 1.0]


def _plants(S, G, M, it, n, sp, shore, onpath):
    rng = np.random.default_rng([it["seed"], n, 91]); P = _field(rng, it, it["count"], it["patch"], it["seed"]); P = P[~sp.inside(P, -.15) & ~shore(P, 1.05) & ~onpath(P, .06)]; P = P[G.slope(P[:, 0], P[:, 1]) < .9]
    if getattr(S, "plaza", 0): P = P[np.hypot(*P.T) > S.plaza + .1]
    P = P[:it["count"]]; k = len(P)
    if k < it["count"]: S.notes.append(f"{it['type']}: 空きが足りず {it['count']} のうち {k} だけ置きました")
    if not k: return
    z = G.surface(P[:, 0], P[:, 1]); tn = rng.uniform(0, 360, k); sc = it["scale"] * rng.uniform(.7, 1.25, k); X = np.c_[P, z]; d = np.hypot(*P.T)
    if it.get("style")=="fern":
        from .riverside import _ferns
        _ferns(M,X,rng,sc*it["height"]/.32,it["color"])
        return
    if it["type"] == "grass":
        c = color(it["color"])
        for i in range(3): j = np.arange(i, k, 3); M.copies(nt.tuft(it["height"], 9 if i else 7, i), X[j], tn[j], sc[j], np.outer(rng.uniform(.82, 1.12, len(j)), c), wind=.8)
        return
    mix = ss(-.15, .15, noise(P[:, 0] / 3.1, P[:, 1] / 3.1, it["seed"] + 8) + rng.uniform(-.2, .2, k))[:, None]; col = color(it["color"]) * (1 - mix) + color(it["color2"]) * mix; col = col * rng.uniform(.93, 1.05, (k, 1))
    for q, near in ((d < 16, True), (d >= 16, False)):
        j = np.flatnonzero(q)
        if len(j): a, b, c = nt.flower(it, near); M.copies(a, X[j], tn[j], sc[j], wind=.45); M.copies(b, X[j], tn[j], sc[j], col[j], wind=.45); M.copies(c, X[j], tn[j], sc[j], wind=.45)


def _lawn(G, m, sp, shore, onpath, g):
    """草の地面に、いつも生える短い草"""
    rng = np.random.default_rng([g["seed"], 17]); n = 12000; r = 62 * rng.random(n) ** .80; a = rng.uniform(0, 2 * np.pi, n); P = np.c_[np.cos(a) * r, np.sin(a) * r]; P = P[~sp.inside(P, -.3) & ~shore(P, 1.06) & ~onpath(P, .05)]; P = P[G.slope(P[:, 0], P[:, 1]) < .8]; k = len(P); z = G.surface(P[:, 0], P[:, 1]); d = np.hypot(*P.T); C = G.paint(np.c_[P, z], np.tile([0, 0, 1.], (k, 1))); s = rng.uniform(.7, 1.3, k) * (1 + d / 34)
    for i in range(3): j = np.arange(i, k, 3); m.copies(nt.tuft(.085, 6, 20 + i, 1.3), np.c_[P, z][j], rng.uniform(0, 360, len(j)), s[j], C[j] * rng.uniform(.95, 1.12, (len(j), 1)), wind=.8)


def _woods(S, G, m, sp, shore, onpath, g, snow, items):
    """丘と山すその森（遠景）"""
    rng = np.random.default_rng([g["seed"], 23]); r0 = max(58., g["flat"] * 2.4, *[min(it["radius"][1] * 1.1, 90) for it in items if it["type"] in WILD]) if items else max(58., g["flat"] * 2.4); n = 6500; r = r0 + (760 - r0) * rng.random(n) ** 1.25; a = rng.uniform(0, 2 * np.pi, n); P = np.c_[np.cos(a) * r, np.sin(a) * r]; q = fbm(P[:, 0] / 85, P[:, 1] / 85, g["seed"] + 5, 3); P = P[(rng.random(n) < ss(-.08, .22, q)) & ~sp.inside(P, 3) & ~shore(P, 1.12) & ~onpath(P, 3.)]; P = P[G.slope(P[:, 0], P[:, 1], 3) < 1.1][:2100]; k = len(P); z = G.surface(P[:, 0], P[:, 1]); P, z = P[z < 85], z[z < 85]; k = len(P); r = np.hypot(*P.T); pine = rng.random(k) < (1. if snow else .25 + .5 * ss(20, 70, z)); s = rng.uniform(.85, 1.45, k) * (1 + r / 900); tn = rng.uniform(0, 360, k); tc = np.outer(rng.uniform(.84, 1.10, k), [1, 1, 1]) * (1 + rng.uniform(-.07, .07, (k, 3))); green = "#6d9a58" if g["type"] == "grass" else "#7d9a62"
    if g["type"] == "grass": b = G.base * .82; green = b / max(b.max(), 1e-3) * min(b.max(), .5)
    season = getattr(G, "season", None)
    T = dict(height=8.5, full=1.25, color=green, trunk="#6d5444", **(dict(_leaf=(*seasons.MAPLE[:2], "#a8863c")) if season == "autumn" else dict(_bare=True) if season == "winter" else {})); Q = dict(height=11., full=1.15, color="#46765c", trunk="#5d4538")
    for near, lod in ((r < 105, 2), (r >= 105, 3)):
        for kind, fn, kk in ((~pine, nt.tree, T), (pine, nt.pine, Q)):
            j = np.flatnonzero(near & kind)
            for i in range(3):
                if len(j[i::3]): t = fn(seasons.leaf(kk, i), 70 + i, lod); t = _snow(t, .12, .34) if snow else t; u = j[i::3]; m.copies(t, np.c_[P[u], z[u] - .2], tn[u], s[u], tc[u], wind=.05)


SIZE = dict(sakura=.021, leaf=.036, snow=.011, firefly=.013)
def _petals(S, G, M, it, n):
    """舞う物。update(t) で動く"""
    rng = np.random.default_rng([it["seed"], n, 33]); k = it["count"]; kind = it["kind"]; R = it["radius"][1]; H = it["height"]; s = (it["size"] or SIZE[kind]) * it["scale"]; at = np.array(it["at"])
    spread = R * .82 if kind == "firefly" else R
    u = rng.uniform(-spread, spread, (k, 2)); h = rng.uniform(0, H, k); sz = s * rng.uniform(.7, 1.35, k); v = dict(sakura=.62, leaf=.75, snow=.80, firefly=0.)[kind] * it["speed"] * rng.uniform(.75, 1.25, k); f = rng.uniform(.5, 1.5, (k, 3)); ph = rng.uniform(0, 6.28, (k, 4)); ax = unit(rng.normal(0, 1, (k, 3))); g = np.linspace(-R, R, 49); X, Y = np.meshgrid(g + at[0], g + at[1], indexing="ij"); Z = G.height(X, Y); col = color(it["color"]) if "color" in it["given"] else color(dict(sakura="#f9c3d6", leaf="#e08a3c", snow="#ffffff", firefly="#d8ff7a")[kind])
    for l in [m for m in G.mods if isinstance(m, Lake)]: Z = np.maximum(Z, np.where(l.q(X, Y) < 1.02, l.level, -1e9))
    from scipy.ndimage import map_coordinates
    q = np.array([[0, -1, 0], [.62, -.1, .16], [.34, .85, .05], [0, .62, 0], [-.34, .85, .05], [-.62, -.1, .16]]) if kind in ("sakura", "leaf") else ico(0)[0] * .7; T = np.array([[0, 1, 2], [0, 2, 3], [0, 3, 4], [0, 4, 5]]) if kind in ("sakura", "leaf") else ico(0)[1]; q = q * ([.7, 1.25, 1] if kind == "leaf" else [1, 1, 1])
    # 世界の風（speed, yaw, gust）を、個別の wind 未指定時に反映する
    wd = getattr(S, "wind", None) or {}
    if "wind" not in it["given"] and wd.get("speed", 0) > 0:
        wy = np.radians(wd.get("yaw", 0.)); ws = float(wd["speed"]); gust = float(wd.get("gust", 0.))
        wvx, wvy = -ws * np.sin(wy) * .45, ws * np.cos(wy) * .45
    else:
        wvx, wvy, gust = float(it["wind"]), 0., 0.
    # 回転行列の固定部分を事前計算（update(t) で毎フレーム K@K を避ける）
    ax_x, ax_y, ax_z = ax.T; o0 = np.zeros(k)
    K = np.stack([np.stack([o0, -ax_z, ax_y], -1), np.stack([ax_z, o0, -ax_x], -1), np.stack([-ax_y, ax_x, o0], -1)], 1)
    KK = K @ K; I3 = np.eye(3); inv_2R = 48.0 / (2 * R); qT = q.T
    f0, f1, f2 = f[:, 0], f[:, 1], f[:, 2]; ph0, ph1, ph2, ph3 = ph[:, 0], ph[:, 1], ph[:, 2], ph[:, 3]
    u0, u1 = u[:, 0], u[:, 1]; two_R = 2 * R; at0, at1 = float(at[0]), float(at[1])
    def at_time(t):
        if kind == "firefly":
            px = u0 + (np.sin(t * .35 * f0 + ph0) + .4 * np.sin(t * .9 * f1 + ph1)) * .9
            py = u1 + (np.cos(t * .31 * f1 + ph2) + .4 * np.sin(t * .8 * f2 + ph3)) * .9
            # 境界で張り付かないようソフトに折り返す
            px = np.clip(px, -R * .98, R * .98) if R < 1.5 else -R + np.abs((px + R + two_R) % (4 * R) - two_R)
            py = np.clip(py, -R * .98, R * .98) if R < 1.5 else -R + np.abs((py + R + two_R) % (4 * R) - two_R)
            z = .25 + h * .5 + .25 * np.sin(t * .6 * f2 + ph0)
            blink = .25 + .75 * np.clip(np.sin(t * 1.4 * f0 + ph1) * 1.6 + .4, 0, 1)
        else:
            dt = t + (gust * .18 * np.sin(t * .7) if gust > 0 else 0.)
            px = (u0 + wvx * dt + .28 * np.sin(t * 1.3 * f0 + ph0) + R) % two_R - R
            py = (u1 + wvy * dt + .22 * np.sin(t * 1.1 * f1 + ph1) + R) % two_R - R
            z = (h - v * t) % H + .03
            blink = 1.
        P0 = px + at0; P1 = py + at1
        ang = ph2 + t * 1.9 * f2; ca, sa = np.cos(ang)[:, None, None], np.sin(ang)[:, None, None]
        A = I3 + sa * K + (1 - ca) * KK
        sc = (sz * blink)[:, None, None] if isinstance(blink, np.ndarray) else sz[:, None, None]
        ground_z = map_coordinates(Z, np.vstack([(px + R) * inv_2R, (py + R) * inv_2R]), order=1, mode="nearest")
        off = np.c_[P0, P1, ground_z + z][:, None, :]
        return (np.matmul(A, qT).swapaxes(1, 2) * sc + off).reshape(-1, 3)
    mat = dict(sakura="petal", leaf="petal", snow="flake", firefly="firefly")[kind]; C = np.repeat(col * rng.uniform(.88, 1.08, (k, 1)), len(q), 0); name = "petals" if n == 0 else f"petals{n}"; M(name).raw(at_time(0.), (T[None] + np.arange(k)[:, None, None] * len(q)).reshape(-1, 3), mat, C, ink=0); S._move.append(("world." + name, at_time))
    if kind in ("sakura", "leaf"):   # 地面に落ちた分
        c = int(k * 1.6); a = rng.uniform(0, 6.28, c); r = R * np.sqrt(rng.random(c)); P = np.c_[np.cos(a) * r, np.sin(a) * r] + at; P = P[~S.space.inside(P, -.2)]; P = P[~np.any([l.q(P[:, 0], P[:, 1]) < 1.02 for l in G.mods if isinstance(l, Lake)] or [np.zeros(len(P), bool)], 0)]; m = Mesh(); m.raw(q * [1, 1, .4], T, "petal", col, ink=0); c = len(P); M("fallen").copies(m, np.c_[P, G.height(P[:, 0], P[:, 1]) + .012], rng.uniform(0, 360, c), s * rng.uniform(.7, 1.3, c), rng.uniform(.88, 1.06, (c, 1)) * np.ones(3))


def _asset(it, p):
    """GLB を読み、足元の中心を原点へ。戻り値 (形, 足元の半径)"""
    from ..core.glb import Glb
    if not p.is_file(): raise SpecError(f"world.items（asset）.file: {it['file']} が見つかりません")
    b = Glb(p); W, _ = b.globals(); m = Mesh(); m.tex = {}; R = np.array([[1, 0, 0], [0, 0, -1], [0, 1, 0.]])
    for i, n in enumerate(b.j["nodes"]):
        if "mesh" not in n: continue
        for q in b.j["meshes"][n["mesh"]]["primitives"]:
            if q.get("mode", 4) != 4: continue
            A = q["attributes"]; V = b.acc(A["POSITION"]).astype(float); V = (V @ W[i][:3, :3].T + W[i][:3, 3]) @ R.T; T = b.acc(q["indices"]).astype(np.int64).reshape(-1, 3) if "indices" in q else np.arange(len(V)).reshape(-1, 3); mt = b.j.get("materials", [{}])[q["material"]] if "material" in q else {}; pb = mt.get("pbrMetallicRoughness", {}); c = np.array(pb.get("baseColorFactor", [1, 1, 1, 1])[:3], float); key = f"asset_{abs(hash(str(p))) % 99999}_{q.get('material', -1)}"
            if key not in m.tex:
                tx = None
                if "baseColorTexture" in pb and "TEXCOORD_0" in A:
                    import io; from PIL import Image
                    tx = np.asarray(Image.open(io.BytesIO(b.image(b.j["textures"][pb["baseColorTexture"]["index"]]["source"]))).convert("RGB"))
                def img(d, nm):   # 法線・粗さの画像は、写実の描画で使う
                    if nm not in d or "TEXCOORD_0" not in A: return None
                    import io; from PIL import Image; return np.asarray(Image.open(io.BytesIO(b.image(b.j["textures"][d[nm]["index"]]["source"]))).convert("RGB"))
                m.tex[key] = Material(key, (1, 1, 1), "world", texture=tx, vcol=True, rim=0., double=True, ink=.6, normal=img(mt, "normalTexture"), orm=img(pb, "metallicRoughnessTexture"), rough=float(pb.get("roughnessFactor", 1.)), metal=float(pb.get("metallicFactor", 1.)) if "metallicRoughnessTexture" in pb or "metallicFactor" in pb else 0.)
            C = np.tile(c, (len(V), 1)); C = C * b.acc(A["COLOR_0"])[:, :3] if "COLOR_0" in A else C; from ..core.geom import weld; g = weld(V, 1e-6); first = np.full(g.max() + 1, -1); first[g[::-1]] = np.arange(len(V))[::-1]; k = np.linalg.norm(np.cross(V[T[:, 1]] - V[T[:, 0]], V[T[:, 2]] - V[T[:, 0]]), axis=1) > 1e-14; m.raw(V, T[k], key, C, G=first[g], uv=b.acc(A["TEXCOORD_0"]) if "TEXCOORD_0" in A else None)
    if not m.n: raise SpecError(f"world.items（asset）.file: {p.name} に面がありません")
    m.done(); V = m.V; lo, hi = V.min(0), V.max(0); V = V - [(lo[0] + hi[0]) / 2, (lo[1] + hi[1]) / 2, lo[2]]; V = V * (it["height"] / (hi[2] - lo[2]) if it["height"] else 1.); m.set(V=V); return m, float(np.hypot(V[:, 0], V[:, 1]).max())
