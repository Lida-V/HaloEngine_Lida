"""World Studio の設計を scene.build で再生。画面、映像、ゲームで同じ形を使う。"""
from collections import Counter
from copy import deepcopy
from math import isfinite

from .building_gen import BuildingSpec, generate_building
from .scatter import ExclusionZone, ScatterBrush, ScatterLayer


def number(x, lo, hi):
    return type(x) in (int, float) and isfinite(x) and lo <= x <= hi


def points(p, minimum=1):
    if not isinstance(p, list) or not minimum <= len(p) <= 128 or not all(
        isinstance(q, list) and len(q) == 2 and all(number(x, -600, 600) for x in q) for q in p
    ):
        raise ValueError(f"points は ±600 m 以内の [x,y] を {minimum}〜128 点で指定します")
    return p


def brush(row):
    kind = row["kind"]
    if kind not in ("tree", "bush", "grass", "rock"):
        raise ValueError("kind は tree / bush / grass / rock を指定してください")
    kw = dict(species=kind, density=.3, min_spacing=.75, max_slope_deg=40, height_range=(-600, 600))
    return ScatterBrush(**(kw | {k: v for k, v in row.items() if k not in ("op", "points")}))


def _building(row):
    return BuildingSpec.from_dict({k:v for k,v in row.items() if k not in ("furniture","door_open")})


def validate(data):
    if not isinstance(data, dict) or set(data) - {"zones", "buildings", "strokes","party","panes"}:
        raise ValueError("world.studio は zones、buildings、strokes、party、panes で指定します")
    from ..world_studio.party import validate as check_party
    check_party(data.get("party",[]))
    for k, limit in [("panes",32),("zones", 128), ("buildings", 64), ("strokes", 512)]:
        a = data.get(k, [])
        if not isinstance(a, list) or len(a) > limit or not all(isinstance(r, dict) for r in a):
            raise ValueError(f"studio.{k} は {limit} 件までの配列です")
    for zone in data.get("zones", []):
        ExclusionZone.from_dict(zone)
    names = set()
    for row in data.get("buildings", []):
        b = _building(row)
        if b.name in names:
            raise ValueError("建物名が重複しています " + b.name)
        names.add(b.name)
    for r in data.get("strokes", []):
        if r.get("op") == "grow" and set(r) == {"op", "days", "climate"} and number(r["days"], .01, 3650):
            if r["climate"] is not None:
                from .climate import Climate
                Climate(r["climate"])
            continue
        points(r.get("points"))
        if not number(r.get("radius"), .05, 30):
            raise ValueError("散布・消去の半径は 0.05〜30 m です")
        if r.get("op") == "scatter" and "kind" in r:
            try:
                brush(r)
            except (TypeError, OverflowError) as e:
                raise ValueError(f"散布設定を確認してください {e}") from e
        elif r.get("op") != "erase" or set(r) - {"op", "points", "radius", "species"}:
            raise ValueError("strokes は scatter、erase、grow の設定です")
    return deepcopy(data)


def _grow(layer, eco, row):
    from .ecosystem import Plant
    from .climate import Climate
    # 筆を入れた順を保つ。後から植えた木には、それ以前の経過日数を加えない。
    items = {it.id: it for it in layer.items if it.kind != "rock"}
    for ch in eco.chunks.values():
        ch.plants = [p for p in ch.plants if p.id in items]
    known = {p.id for ch in eco.chunks.values() for p in ch.plants}
    for it in items.values():
        if it.id not in known:
            if it.chunk not in eco.chunks:
                eco.create_chunk(*it.chunk)
            eco.add_plant(Plant(it.id, it.x, it.y, it.z, it.kind, growth=.3))
    state = Climate(row["climate"]).at(0) if row["climate"] is not None else None
    eco.step(row["days"], state)
    # 散布レイヤーの既存個体だけを反映。自生候補を手描きの個体に混ぜない。
    plants = {p.id: p for ch in eco.chunks.values() for p in ch.plants}
    return {i: plants[i] for i in items}


def _vegetation(world, layer, mats):
    import numpy as np
    from . import nature, seasons
    from .items import check
    from .mesh import Mesh

    state = layer.to_dict()
    state["items"] = [r for r in state["items"] if r["kind"] == "grass"]
    if state["items"]:
        world.parts.extend(ScatterLayer.from_dict(state).to_parts())
    for kind in ("tree", "bush", "rock"):
        group = [it for it in layer.items if it.kind == kind]
        if not group:
            continue
        t = "tree" if kind == "bush" else kind
        cfg = check(0, dict(type=t, at=[0, 0]))
        if t == "tree":
            cfg.update(height=1.1 if kind == "bush" else 3.6, full=1.15 if kind == "bush" else .82)
        cfg = seasons.items([cfg], world.ground.season)[0]
        mesh = Mesh()
        for j in range(min(4, len(group))):
            batch = group[j::4]
            fn = nature.tree if t == "tree" else nature.rock
            proto = fn(seasons.leaf(cfg, j), world.ground.seed * 13 + j, 2 if len(group) > 80 else 1)
            mesh.copies(proto, np.array([[i.x, i.y, i.z] for i in batch]),
                        np.array([i.yaw_deg for i in batch]), np.array([i.scale for i in batch]),
                        wind=.055 if t == "tree" else None)
        mesh.done()
        mesh.set(C=mesh.C * world.tint)
        world.parts.append(mesh.part("world.studio_" + kind, mats))


def assemble(world, data, mats):
    from ..core.geom import Material
    from .ecosystem import EcoConfig, EcosystemWorld
    def height(x, y):
        return float(world.ground.surface(x, y))

    zones = [ExclusionZone.from_dict(q) for q in data.get("zones", [])]
    for row in data.get("buildings", []):
        from .interior import Interior, interior_parts
        result = generate_building(_building(row), terrain_fn=height, open_entry=True)
        room = Interior(result)
        world.ground.walk.append(room)
        world.__dict__.setdefault("interiors", []).append(room)
        world.__dict__.setdefault("entrances", {})[result.spec.name] = result.door_approaches
        zones.append(result.to_exclusion_zone(margin=.12))
        m = result.mesh
        palette = {k: mats.get(k) or Material(k, (1, 1, 1), role="world", vcol=True, ink=0) for k in m.names}
        world.parts.append(m.part("world.studio_" + result.spec.name, palette))
        world.parts.extend(interior_parts(room,row,palette))
    from .mesh import box,rotz,Mesh
    world.glass_balls=[]
    for i,q in enumerate(data.get("panes",[])):
        def triple(k,lo,hi):
            v=q.get(k)
            if not isinstance(v,list) or len(v)!=3 or not all(number(x,lo,hi) for x in v):
                raise ValueError("glass "+k+" は範囲内の3成分が必要です")
            return v
        if set(q)-{"center","size","yaw","ior","tint","shape"} or not number(q.get("yaw",0),-360,360) or not number(q.get("ior",1.52),1,2.6):
            raise ValueError("glass の形状・角度・屈折率を確認してください")
        pane=Mesh()
        size=triple("size",.005,100)
        center=triple("center",-600,600)
        tint=triple("tint",0.,1.) if "tint" in q else (.96,.98,1.)
        if q.get("shape","box")=="box":
            pane.add(*box(size,center,rotz(q.get("yaw",0))),"glass",tint,orient=False)
        elif q["shape"]=="sphere" and size[0]==size[1]==size[2] and size[0]>=.05:
            from ..world_studio.caustic import sphere
            radius=size[0]*.5
            pane.raw(*sphere(center,radius),"glass",tint)
            world.glass_balls.append((center,radius,q.get("ior",1.52),tint))
        else:
            raise ValueError("glass.shape は box または sphere（直径は3軸同じで5cm以上）")
        glass=Material("glass",(1.,1.,1.),role="world",vcol=True,alpha=.3,ink=0)
        glass.pt_ior=q.get("ior",1.52)
        world.parts.append(pane.part("world.studio_glass_"+str(i),{"glass":glass}))
    world.party=deepcopy(data.get("party",[]))
    world.studio_zones = [z.to_dict() for z in zones]
    river = getattr(world.ground, "river", None)
    if river:
        zones.append(ExclusionZone.from_road("river", river.P.tolist(), river.cfg["width"], margin=.12))
    for i, p in enumerate(world.paths):
        zones.append(ExclusionZone.from_road(f"road_{i}", p.P.tolist(), p.w, margin=.12))
    layer = ScatterLayer(exclusions=zones)
    eco = EcosystemWorld(EcoConfig(seed=world.ground.seed, chunk_size=layer.chunk_size),
                         height_fn=height, exclusions=zones)
    growth = {}
    for row in data.get("strokes", []):
        if row["op"] == "scatter":
            for it in layer.paint(row["points"], brush(row), height):
                growth.pop(it.id, None)
        elif row["op"] == "erase":
            layer.erase(row["points"], row["radius"], row.get("species"))
        else:
            growth = _grow(layer, eco, row)
    if growth:
        state = layer.to_dict()
        state["items"] = [it for it in state["items"] if it["id"] not in growth or growth[it["id"]].alive]
        for it in state["items"]:
            if it["id"] in growth:
                it["scale"] *= .7 + growth[it["id"]].growth
        layer = ScatterLayer.from_dict(state)
    _vegetation(world, layer, mats)
    world.studio = dict(counts=dict(Counter(it.kind for it in layer.items)), days=eco.sim_days,
                        buildings=len(data.get("buildings", [])), zones=len(data.get("zones", [])),
                        growth=sum(p.growth for p in growth.values()) / max(1, len(growth)))
