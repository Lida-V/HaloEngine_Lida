# Copyright (c) 2026 Lida
"""写実用の立体材質。生成は GPU、配置の逆変換は組み立て時に一度だけ。"""
from dataclasses import dataclass, replace
from zlib import crc32
import numpy as np
from ..core.coords import mm_to_m

# 値は shaders.hlsl の solidSurface と共通。通常の relief とは別の範囲。
KINDS = {"wood": 12, "rock": 13, "bark": 14, "soil": 15,
         "cloth": 16, "leather": 17, "velvet": 18, "metal": 19,
         "terrain": 20, "snow": 21, "ice": 22}
LAYERED = ("terrain", "snow", "ice")
WEAVES = ("plain", "twill", "satin", "knit")
# 材質名 → 生成規則、基本寸法倍率。遠景専用の地面と雪には適用しない。
WORLD = {"wood": ("wood", 1.), "stone": ("rock", 1.), "stoneground": ("rock", .7),
         "bark": ("bark", 1.), "ground": ("soil", 1.), "earth": ("soil", .85),
         "sand": ("soil", .32), "iron": ("metal", 1.), "cloth": ("cloth", 1.)}


@dataclass(frozen=True)
class Solid:
    kind: str
    seed: int = 1
    scale: float = 1.
    relief: float = 1.
    detail: float = 1.
    ring_mm: float = 4.
    grain_axis: str = "x"
    dirt: float = 0.
    wear: float = 0.
    wet: float = 0.
    age: float = 0.
    weave: str = "plain"
    topsoil_mm: float = 110.
    subsoil_mm: float = 300.
    cover_mm: float = 85.
    exposure_mm: float = 0.

    def __post_init__(self):
        if type(self.seed) is not int or not 0 <= self.seed <= 999999:
            raise ValueError("立体材質の種は 0〜999999 の整数です")
        if not isinstance(self.kind, str) or self.kind not in KINDS:
            raise ValueError(f"種類 kind は {', '.join(KINDS)} から選んでください")
        if self.grain_axis not in ("x", "y", "z") or self.weave not in WEAVES:
            raise ValueError("繊維方向または織り方が不正です")
        for k, lo, hi in (("scale", .05, 4), ("ring_mm", .5, 20), ("relief", 0, 2),
                          ("topsoil_mm", 10, 1500), ("subsoil_mm", 10, 3000),
                          ("cover_mm", 0, 2000), ("exposure_mm", 0, 8000),
                          ("detail", 0, 1), ("wet", 0, 1), ("dirt", 0, 1), ("wear", 0, 1), ("age", 0, 1)):
            v = getattr(self, k)
            if type(v) not in (float, int) or not lo <= v <= hi:
                raise ValueError(f"solid.{k}: {lo}〜{hi} の数値が必要です")

    def state(self):
        """既存の定数バッファの空き2成分。各状態を12ビットで格納する。"""
        def pair(a, b): return round(a * 4095) + 4096 * round(b * 4095)
        return pair(self.dirt, self.wear), pair(self.wet, self.age)

    def constants(self):
        """材質ごとの定数。乱数の状態や Python の hash に依存しない。"""
        rng = np.random.default_rng(self.seed)
        if self.kind in LAYERED:
            return ([KINDS[self.kind], 1 / self.scale, self.relief],
                    (rng.uniform(-9., 9.), mm_to_m(self.topsoil_mm), mm_to_m(self.subsoil_mm)),
                    (self.detail, mm_to_m(self.cover_mm), mm_to_m(self.exposure_mm)))
        direction = WEAVES.index(self.weave) if self.kind == "cloth" else "xyz".index(self.grain_axis)
        return ([KINDS[self.kind], 1 / self.scale, self.relief],
                rng.uniform(-9., 9., 3), (self.detail, mm_to_m(self.ring_mm), direction))


def configured(kind, cfg, scale=1., weave="plain"):
    fields = {k: cfg[k] for k in ("seed", "relief", "detail", "grain_axis", "ring_mm",
                                    "wet", "wear", "dirt", "age") if k in cfg}
    if kind in LAYERED:
        fields.update({k: cfg[k] for k in ("topsoil_mm", "subsoil_mm", "cover_mm", "exposure_mm") if k in cfg})
        scale *= cfg.get("soil_scale", 1.)
    return Solid(kind, scale=scale * cfg.get(kind + "_scale", 1.), weave=weave, **fields)


def pack(part, vertices):
    """画像を読まない頂点だけ、UV 2成分と未使用の頂点色αで3座標を渡す。"""
    use = np.array([m.solid is not None for m in part.mats])[part.mat]
    mask = np.zeros(len(part.V), bool)
    mask[part.T[use]] = True
    textures = np.array([any(x is not None for x in (m.texture, m.normal, m.orm)) for m in part.mats])
    if mask[part.T[textures[part.mat]]].any():
        raise ValueError(f"{part.name}: 立体材質とUV材質の共有頂点を分離してください")
    xyz = part.V if part.solid_xyz is None else part.solid_xyz
    if xyz.shape != part.V.shape or not np.isfinite(xyz).all():
        raise ValueError(f"{part.name}: 立体材質の座標には頂点ごとの有限な3成分が必要です")
    vertices["uv"][mask] = xyz[mask, :2]
    vertices["c"][mask, 3] = xyz[mask, 2]


def apply(world, cfg):
    from ..world.mesh import rotz
    for name, (kind, scale) in WORLD.items():
        m = world.materials[name]
        if name == "cloth": kind = cfg.get("fabric", kind)
        m.solid = configured(kind, cfg, scale)

    kind = cfg.get("ground_material", "auto")
    # 時刻・視点に依存する効果はベイクや個別部品の Solid に含めない。
    if any(cfg.get(k) for k in ("rain", "puddles", "footprints", "ice_clarity")):
        for p in world.parts:
            if p.name == "world.ground":
                p.surface_fx = (cfg, world.ground)
    if kind in LAYERED:
        # 地面だけ。敷石などの共有材質は変更しない。z は標高でなく各地点の元の地表からの差。
        layered = configured(kind, cfg)
        for p in world.parts:
            if p.name != "world.ground": continue
            p.mats = [replace(m, solid=layered) for m in p.mats]
            p.solid_xyz = p.V.astype(np.float32)
            cuts = world.ground.cuts
            p.solid_xyz[:, 2] = -cuts.depth(*p.V[:, :2].T) if cuts else 0.

    # 地面は連続した世界座標。複製した物は配置番号ごとに異なる範囲を切り出す。
    parts = {p.name: p for p in world.parts if p.solid_xyz is None and any(m.solid for m in p.mats)}
    for obj in world.objects:
        for name, lo, hi in obj["spans"]:
            p = parts.get(name)
            if p is None: continue
            if p.solid_xyz is None: p.solid_xyz = p.V.astype(np.float32)
            key = crc32(obj["key"].encode("utf8"))
            offset = np.array([(key >> k) & 1023 for k in (0, 10, 20)]) * .00037
            local = (p.V[lo:hi] - [obj["x"], obj["y"], obj["z"]]) @ rotz(obj["turn"])
            p.solid_xyz[lo:hi] = local / obj["scale"] + offset
