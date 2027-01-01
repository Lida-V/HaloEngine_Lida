"""個数を既存の World Studio の散布設定へ変換し、保存した各操作の配置を再計測する。"""
from collections import Counter
from copy import copy, deepcopy
from math import dist, pi

# 1回の自動選択で試す配置数・再試行数。散布の度に地面の高さと傾斜を測る。
LIMIT = 512
TRIALS = 32
STROKES = ("scatter", "grow", "erase")


def validate(row):
    from ..world.studio_layers import brush, number
    n = row["count"]
    if type(n) is not int or not 1 <= n <= LIMIT:
        raise ValueError(f"散布の count は1〜{LIMIT}の整数です")
    if len(row["points"])!=1 or "density" in row:
        raise ValueError("個数を指定する散布は中心1点と半径で指定し、密度は省いてください")
    if not number(row["radius"], .05, 30):
        raise ValueError("散布の半径は0.05〜30 mです")
    b = brush({k:v for k,v in row.items() if k!="count"})
    # 各点を半径「最小間隔の半分」の円で囲むと、重ならない全円が外周まで収まる必要がある。
    half = b.min_spacing / 2
    if n>1 and (b.min_spacing>2*b.radius or n*half*half > (b.radius+half)**2):
        raise ValueError("指定した半径・最小間隔ではこの個数を配置できません")


def _layer(world):
    """studio_layers.assemble と同じ、編集後の建物・道・川・明示的な除外範囲を使う。"""
    from ..world.scatter import ScatterLayer, ExclusionZone
    zones = [ExclusionZone.from_dict(z) for z in getattr(world, "studio_zones", [])]
    river = getattr(world.ground, "river", None)
    if river:
        zones.append(ExclusionZone.from_road("river", river.P.tolist(), river.cfg["width"], margin=.12))
    for i, path in enumerate(world.paths):
        zones.append(ExclusionZone.from_road(f"road_{i}", path.P.tolist(), path.w, margin=.12))
    return ScatterLayer(exclusions=zones)


def _paint(layer, row, height):
    from ..world.studio_layers import brush
    if row["op"]=="scatter":
        return layer.paint(row["points"], brush(row), height)
    if row["op"]=="erase":
        layer.erase(row["points"], row["radius"], row.get("species"))
    return []


def _fit(layer, row, height):
    """中心・半径・間隔は固定。推定密度だけで受理せず、同じ地形で実測した案に限る。"""
    target = row.pop("count")
    estimate = target / (pi * row["radius"] ** 2)
    density = estimate
    for trial in range(TRIALS):
        candidate = dict(row, density=density, seed=row.get("seed", trial))
        placed = len(_paint(layer, candidate, height))
        if placed==target:
            return candidate
        if placed:
            layer.undo()
        # 部分的に道が横切る場合は密度を調整する。選べないときも半径や間隔を緩めない。
        density = min(estimate*6, density * max(.6, min(1.5, target / max(placed, .5))))
    raise ValueError(f"{row['kind']} を指定範囲に {target} 個ちょうど配置できません。半径・間隔・除外範囲を確認してください")


def resolve(ed, edits):
    """散布位置を左右する地形・道・建物などを先に試算。実際の適用順や履歴は変えない。"""
    view = copy(ed)
    view.raw, view.weather = ed.snapshot()
    view.past, view.future = [], []
    setup = [r for r in edits if r["op"] not in STROKES]
    if setup:
        view.apply(setup)
    layer = _layer(view.world)
    height = view.world.ground.surface
    # 成長後の枯死は全ストローク適用後に反映されるため、候補選択中には取り除かない。
    for row in view.raw["world"].get("studio", {}).get("strokes", []):
        _paint(layer, row, height)
    resolved = deepcopy(edits)
    for i, row in enumerate(resolved):
        if "count" in row:
            resolved[i] = _fit(layer, row, height)
        else:
            _paint(layer, row, height)
    return resolved


def measure(ed, edits):
    """保存形式から再生。既存個体とはIDで区別し、消去・枯死した物は実現数に含めない。"""
    from ..world.ecosystem import EcoConfig, EcosystemWorld
    from ..world.studio_layers import _grow
    world = ed.world
    layer = _layer(world)
    height = world.ground.surface
    eco = EcosystemWorld(EcoConfig(seed=world.ground.seed, chunk_size=layer.chunk_size),
                         height_fn=height, exclusions=layer.exclusions)
    strokes = ed.raw["world"]["studio"]["strokes"]
    selected = [(i,r) for i,r in enumerate(edits) if r["op"] in STROKES]
    first = len(strokes)-len(selected)
    if first<0:
        raise ValueError("保存された散布・消去・成長の記録が足りません")
    measured = []
    growth = {}
    for j, row in enumerate(strokes):
        if row["op"]=="grow":
            growth = _grow(layer, eco, row)
        added = _paint(layer, row, height)
        if j>=first:
            i, spec = selected[j-first]
            if "count" in spec:
                if row["op"]!="scatter" or any(row[k]!=spec[k] for k in ("kind", "radius", "points")):
                    raise ValueError("保存された散布の種類・中心・半径が依頼と一致しません")
                measured.append((i, spec, row, added))

    live = {it.id:it for it in layer.items if it.id not in growth or growth[it.id].alive}
    if dict(Counter(it.kind for it in live.values()))!=world.studio["counts"]:
        raise ValueError("散布を再生した個数と実際の場面の個数が一致しません")
    result = []
    for i, spec, row, added in measured:
        positions = [[it.x,it.y,it.z] for it in added if it.id in live and it.kind==spec["kind"]]
        if len(positions)!=spec["count"]:
            raise ValueError(f"編集 {i+1} の散布数が指定と一致しません。成長や消去後の配置を確認してください")
        if len({(x,y) for x,y,z in positions})!=spec["count"]:
            raise ValueError(f"編集 {i+1} に同じ位置への重複があります")
        center = spec["points"][0]
        maximum = max(dist(center, p[:2]) for p in positions)
        if maximum>spec["radius"]:
            raise ValueError(f"編集 {i+1} に指定半径の外の配置があります")
        result.append(dict(edit=i, kind=spec["kind"], center=center, radius=spec["radius"],
                           count=len(positions), positions=positions, max_distance_m=maximum,
                           density=row["density"], seed=row["seed"]))
    return result
