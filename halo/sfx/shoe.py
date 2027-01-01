# Copyright (c) 2026 Lida
"""靴の形と材質 → 足音の性格。音源ファイルは持たず、寸法だけを持つ。

    measure(素体か人物, 倍率) → {"length_mm": …, "heel_mm": …, …}   実際の靴のメッシュを測る
    derive(寸法) → 当たっている時間、鳴る高さと減り、床の砂粒を噛む強さ

かかとが当たる時間は、底の材質の固さ×接地面積÷厚みのばねで決まる。鳴る高さは、底板の曲げ、かかとの柱の曲げ、
靴の中と筒の空気から決まる。同じ靴なら同じ性格になり、形や材質を変えれば音も変わる。
"""
import math
import re
import numpy as np

# 固さ Pa、密度 kg/m³、減り（損失）、砂粒を噛む強さ
MATERIALS = {"素肌": (6e5, 1100, .60, .30), "布": (1.5e6, 500, .50, .40), "ゴム": (7e6, 1150, .30, .75), "革": (1.2e8, 950, .14, 1.),
             "木": (9e9, 620, .035, .8), "プラスチック": (1.6e9, 1150, .06, .6), "金属": (1.1e11, 7800, .01, .9)}
# mm・cm²。shaft は足首より上を包む筒の高さ、sole は前の底の厚み、lift はかかとの先の、床に触れる板の厚み
FIELDS = dict(length_mm=(80, 450), width_mm=(30, 200), heel_mm=(0, 200), heel_cm2=(.3, 90), ball_cm2=(3, 150), sole_mm=(1, 120), lift_mm=(1, 60), shaft_mm=(0, 900))
SHOES = {
    "裸足": dict(length_mm=235, width_mm=88, heel_mm=0, heel_cm2=22, ball_cm2=45, sole_mm=14, lift_mm=16, shaft_mm=0, sole="素肌", heel="素肌"),
    "靴": dict(length_mm=255, width_mm=90, heel_mm=12, heel_cm2=30, ball_cm2=60, sole_mm=9, lift_mm=14, shaft_mm=0, sole="ゴム", heel="ゴム"),
    "革靴": dict(length_mm=265, width_mm=88, heel_mm=25, heel_cm2=32, ball_cm2=55, sole_mm=6, lift_mm=8, shaft_mm=0, sole="革", heel="革"),
    "ブーツ": dict(length_mm=265, width_mm=92, heel_mm=32, heel_cm2=36, ball_cm2=60, sole_mm=10, lift_mm=9, shaft_mm=260, sole="革", heel="革"),
    "ヒール": dict(length_mm=225, width_mm=78, heel_mm=72, heel_cm2=3, ball_cm2=38, sole_mm=4, lift_mm=5, shaft_mm=0, sole="革", heel="プラスチック"),
    "下駄": dict(length_mm=235, width_mm=95, heel_mm=45, heel_cm2=22, ball_cm2=26, sole_mm=22, lift_mm=45, shaft_mm=0, sole="木", heel="木"),
    "鉄靴": dict(length_mm=280, width_mm=100, heel_mm=20, heel_cm2=40, ball_cm2=70, sole_mm=4, lift_mm=5, shaft_mm=330, sole="金属", heel="金属"),
}


def settle(q):
    """名前・寸法・{"like": 名前, 変える所} → 全部の寸法"""
    if isinstance(q, str):
        q = dict(like=q)
    if not isinstance(q, dict):
        raise ValueError("shoe は靴の名前か寸法です")
    base = q.get("like", "靴")
    if base not in SHOES:
        raise ValueError(f"shoe: {'、'.join(SHOES)} から選ぶか、寸法を書いてください（{base!r}）")
    out = {**SHOES[base], **{k: v for k, v in q.items() if k != "like"}}
    for k, v in out.items():
        if k in ("sole", "heel"):
            if v not in MATERIALS:
                raise ValueError(f"shoe.{k}: {'、'.join(MATERIALS)} から選んでください")
        elif k not in FIELDS:
            raise ValueError(f"shoe.{k}: 使えるのは like、sole、heel、{'、'.join(FIELDS)}")
        elif type(v) not in (int, float) or not math.isfinite(v) or not FIELDS[k][0] <= v <= FIELDS[k][1]:
            raise ValueError(f"shoe.{k}: {FIELDS[k][0]}〜{FIELDS[k][1]} の数です（{v!r}）")
    return out


def derive(q):
    q = settle(q)
    L, W, H = q["length_mm"]/1000, q["width_mm"]/1000, q["heel_mm"]/1000
    parts = {}
    for name, area, thick, mat, load in (("heel", q["heel_cm2"], q["lift_mm"], q["heel"], .6), ("ball", q["ball_cm2"], q["sole_mm"], q["sole"], .4)):
        E, dense, _, _ = MATERIALS[mat]
        # 最初の当たりで跳ねるのは靴だけ。足はやわらかい肉ごしに、遅れて乗る。素足は肉そのものがばね
        m = .4 if mat == "素肌" else .09+load*L*W*(.012*dense/1000+.004)*8
        k = 1/(thick/1000/(.3*E*area/1e4)+1/9e7)                       # 面のでこぼこで、当たるのは面積の3割。床の固さと直列
        parts[name] = math.pi*math.sqrt(m/k)
    E, rho, loss, bite = MATERIALS[q["sole"]]
    c = math.sqrt(E/rho)
    hz, rate, gain = [], [], []

    def add(f, eta, g, low=110.):
        if 170 < f < 9000:                                              # これより低い曲げは、足が乗っていて鳴らない
            hz.append(f)
            rate.append(math.pi*f*eta+low)
            gain.append(g)
    for n, g in ((1., .8), (2.76, .7), (5.4, .45), (8.93, .3)):          # 底板の曲げ。中の芯の分で、やわらかい底も少し鳴る
        add(1.03*n*(q["sole_mm"]/1000)/L**2*max(c, 420)*1.6, max(loss, .10), g*(1 if E > 5e7 else .35), 130)
    if H > .015:                                                       # かかとの柱
        E2, rho2, loss2, _ = MATERIALS[q["heel"]]
        d = math.sqrt(q["heel_cm2"]/1e4)*1.35
        f = min(5200, .1615*d/H**2*math.sqrt(E2/rho2))
        add(f, max(loss2, .05), 1.1, 150)
        add(f*2.31, max(loss2, .05), .6, 200)
    room = 343/(4*(L*.55+q["shaft_mm"]/1000))                            # 靴の中と筒の空気
    hollow = .25+.75*min(1, q["shaft_mm"]/250)
    if q["sole"] != "素肌":
        add(room, .10, .55*hollow, 90)
        add(room*3, .12, .35*hollow, 130)
    return dict(touch=parts, hz=np.array(hz), rate=np.array(rate), gain=np.array(gain), bite=bite, slap=.35+.5*min(1, q["ball_cm2"]/70),
                hard=min(1., (1e-3/parts["heel"])**.5), size=q)


NAMED = re.compile(r"shoe|boot|heel|sandal|pumps|loafer|sneaker|靴|ブーツ|パンプス|サンダル|下駄|草履|くつ", re.I)


def _hull(v):
    from scipy.spatial import ConvexHull, QhullError
    try:
        return float(ConvexHull(v).volume)
    except (QhullError, ValueError):
        return 0.


def _surface(V, T, step=.002):
    """面の上に、約2mm おきに点を置く。粗い網目では、頂点だけだと細いかかとや土踏まずを見落とす"""
    a, b, c = V[T[:, 0]], V[T[:, 1]], V[T[:, 2]]
    side = np.sqrt(np.maximum.reduce([((b-a)**2).sum(1), ((c-a)**2).sum(1), ((c-b)**2).sum(1)]))
    cut = np.clip(np.ceil(side/step), 1, 40).astype(int)
    out = [V[np.unique(T)]]
    for n in np.unique(cut):
        i, j = np.meshgrid(np.arange(n+1), np.arange(n+1), indexing="ij")
        ok = i+j <= n
        u, w = i[ok]/n, j[ok]/n
        k = cut == n
        out.append((a[k][:, None]+u[None, :, None]*(b-a)[k][:, None]+w[None, :, None]*(c-a)[k][:, None]).reshape(-1, 3))
    return np.concatenate(out)


def measure(base, scale=1., side="L"):
    """靴のメッシュを測る。base は素体（parts・rig）。靴の部品が無ければ素足。材質は形から推すので、違うときは作品で指定する"""
    rig = base.rig
    ankle, toe = (rig.H[rig.i[n+"."+side]] for n in ("Foot", "Toes"))
    parts = base.parts.values() if isinstance(base.parts, dict) else base.parts
    shoes, bare = [], []
    for p in parts:
        if not p.W or p.name in getattr(base, "helpers", ()):
            continue
        W = {k: p.W[k+"."+side] for k in ("Foot", "Toes", "LowerLeg") if k+"."+side in p.W}
        if "Foot" not in W and "Toes" not in W:
            continue
        on = sum(W.get(k, 0) for k in ("Foot", "Toes"))
        used = np.zeros(len(p.V), bool)
        used[np.unique(p.T)] = True                                     # 服に隠れて面を外した肌は数えない
        foot = (on > .5) & used
        if foot.sum() < 12:
            continue
        skin = not NAMED.search(p.name) and any(getattr(m, "kind", "") == "skin" for m in p.mats)   # 靴まで肌の材質で取り込まれた素体がある
        leg = used & (on+W.get("LowerLeg", 0) > .5)
        (bare if skin else shoes).append((p, foot, leg, float(np.ptp(p.V[foot][:, 0]))))
    long = float(np.linalg.norm((toe-ankle)[:2]))
    worn = [s for s in shoes if s[3] > 1.1*long]                         # 足の長さを覆う物だけ。ひもや飾りは靴とみなさない
    rows = worn or bare or shoes
    if not rows:
        return dict(SHOES["裸足"], measured=False)
    v = np.concatenate([_surface(p.V*scale, p.T[f[p.T].all(1)]) for p, f, _, _ in rows])
    ankle, toe = ankle*scale, toe*scale
    v = v[v[:, 2] < ankle[2]+.01]                                      # 足首より上の飾りや筒は、底の寸法に入れない
    floor = v[:, 2].min()
    x = v[:, 0]
    gap = toe[0]-ankle[0]
    mm = 1000.
    rear, front = x < ankle[0]+.30*gap, x > ankle[0]+.62*gap
    back = v[rear][:, 2].min() if rear.any() else floor
    heel = v[rear & (v[:, 2] < back+.004)]
    ball = v[front & (v[:, 2] < (v[front][:, 2].min() if front.any() else floor)+.004)]
    # 横から見て、底の下のすき間がいちばん高い所。かかとの柱の高さになる
    edge = np.arange(ankle[0]-.25*gap, ankle[0]+.75*gap, .004)
    low = [v[(x >= e) & (x < e+.004), 2] for e in edge]
    arch = max([float(z.min()-floor) for z in low if len(z)] or [0.])
    got = dict(length_mm=float(np.ptp(x))*mm, width_mm=float(np.ptp(v[front][:, 1]) if front.any() else np.ptp(v[:, 1]))*mm,
               heel_mm=max(0., arch)*mm, heel_cm2=_hull(heel[:, :2])*1e4 if len(heel) > 3 else 20., ball_cm2=_hull(ball[:, :2])*1e4 if len(ball) > 3 else 40.)
    if worn:
        top = max(float((p.V[leg][:, 2].max() if leg.any() else p.V[f][:, 2].max())*scale) for p, f, leg, _ in worn)
        got["shaft_mm"] = max(0., top-ankle[2]-.02)*mm
        high, thin = got["heel_mm"] > 38, got["heel_cm2"] < 14
        like = "ヒール" if high and (thin or got["shaft_mm"] < 60) else "ブーツ" if got["shaft_mm"] > 60 else "靴"
        rest = SHOES[like]
        got.update(sole=rest["sole"], heel=rest["heel"], sole_mm=rest["sole_mm"], lift_mm=rest["lift_mm"])
    else:
        got.update({k: SHOES["裸足"][k] for k in ("sole", "heel", "sole_mm", "lift_mm", "shaft_mm")}, heel_mm=0.)
    for k, (lo, hi) in FIELDS.items():
        got[k] = round(float(np.clip(got[k], lo, hi)), 1)
    return got
