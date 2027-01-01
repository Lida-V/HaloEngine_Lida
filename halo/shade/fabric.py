# Copyright (c) 2026 Lida
"""写実（look.preset "real"）のときの、布・革・歯などの質感。形と色は変えない。"""
# 名前: (粗さ, 毛羽, 凹凸 (種類, 1つの幅 m, 高さ m))
FABRICS = dict(
    cotton=(.85, .25, ("plain", .0008, .00007)), linen=(.90, .15, ("plain", .0018, .00022)), wool=(.95, .70, ("twill", .0026, .0003)), denim=(.90, .15, ("twill", .0016, .00025)),
    satin=(.34, .05, ("satin", .0007, .00003)), velvet=(1., 2.0, ("none", .001, 0.)), knit=(.95, .50, ("knit", .0050, .0009)), leather=(.42, 0., ("leather", .0021, .00016)), enamel=(.12, 0., ("none", .001, 0.)))
AUTO = {"Halo main": "wool", "Halo sub": "cotton", "Halo Ribbon": "satin", "Halo boot_color": "leather", "Halo Sole": "leather", "Halo sock_color": "knit", "Halo Under": "cotton", "Gown Cloth": "satin"}
BODY = dict(teeth=.18, tongue=.30, oral=.35, nail=.25, socket=.5)   # 体の部位の粗さ


def apply(base, outfit, surfaces=None):
    """outfit: 設計値の衣装。fabric（主の布）・fabric_sub（副の布）が auto なら、部品ごとの既定を使う"""
    pick = {"Halo main": outfit.get("fabric", "auto"), "Gown Cloth": outfit.get("fabric", "auto"), "Halo sub": outfit.get("fabric_sub", "auto")}
    for m in {id(m): m for p in base.parts.values() for m in p.mats}.values():
        k = getattr(m, "kind", None)
        if k in BODY: m.rough = BODY[k]
        n = pick.get(m.name, "auto"); n = AUTO.get(m.name) if n == "auto" else n
        if m.role == "cloth" and n: m.rough, m.fuzz, m.relief = FABRICS[n]
        if surfaces is None or m.role not in ("cloth", "metal") or m.solid is not None: continue
        if n == "enamel" or m.iris or any(x is not None for x in (m.texture, m.normal, m.orm)): continue
        from .solid import configured, WEAVES
        kind = "metal" if m.role == "metal" else n if n in ("leather", "velvet") else "cloth"
        weave = m.relief[0] if m.relief and m.relief[0] in WEAVES else "plain"
        m.solid = configured(kind, surfaces, weave=weave)
