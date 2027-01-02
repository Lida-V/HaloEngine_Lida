# Copyright (c) 2027 Lida
"""発汗の制作計算。時間は秒、面積は m²、水分は g。"""
from dataclasses import dataclass, asdict, replace
from pathlib import Path
import math
import sys
import numpy as np
from .physics import Physics, water, muscle_heat, bind_heat
from .glands import Detail

LIB = Path(__file__).resolve().parents[2] / "work/Sweat/lib"
PARTS = "head neck chest back pelvis left_shoulder left_arm left_hand right_shoulder right_arm right_hand left_thigh left_leg left_foot right_thigh right_leg right_foot".split()


def library():
    from importlib.metadata import version, PackageNotFoundError
    if LIB.is_dir() and str(LIB) not in sys.path:
        sys.path.insert(0, str(LIB))
    try:
        if version("pythermalcomfort") != "4.9.1" or version("CoolProp") != "7.2.0":
            raise ImportError
        from pythermalcomfort.models import JOS3
        from pythermalcomfort.jos3_functions.thermoregulation import evaporation
    except (ImportError, PackageNotFoundError) as e:
        raise RuntimeError("導入手順は docs/発汗シミュレーター.md を参照（pythermalcomfort 4.9.1 と CoolProp 7.2.0）") from e
    return JOS3, evaporation


@dataclass(frozen=True)
class Climate:
    air: float = 33
    rh: float = 75
    wind: float = .4
    clo: float = .35
    par: float = 3.5
    stress: float = 0
    taste: float = 0
    manual: float = 0

    def __post_init__(self):
        for (key, x), (a, b) in zip(asdict(self).items(), [
                (5, 42), (0, 100), (.05, 8), (0, 2), (1, 6), (0, 1), (0, 1), (0, 2000)], strict=True):
            if type(x) not in (int, float) or not a <= x <= b:
                raise ValueError(f"{key} は {a}〜{b} で指定してください")


class Body:
    def __init__(self, height=1.70, weight=65, age=28, sex="female", *, physics=None):
        if not (1.4 <= height <= 2.1 and 40 <= weight <= 140 and 18 <= age <= 80
                and sex in ("male", "female")):
            raise ValueError("成人の体格設定を確認してください")
        jos, self.evaporation = library()
        self.model = jos(height=height, weight=weight, age=age, sex=sex)
        self.area = self.model.bsa.copy()
        self.physics = physics or Physics()
        self.load = np.zeros(17)
        bind_heat(self.model,self)
        self.cooling_J = 0.
        self.time = 0.
        self.pool = np.zeros(17)
        self.fabric = np.zeros(17)
        self.total = np.zeros((5, 17))
        self.history = []

    def advance(self, climate, seconds):
        if not math.isfinite(seconds) or not 1.e-12 < seconds <= 7200:
            raise ValueError("区間は0秒超〜7200秒")
        while seconds>1e-12:
            dt = min(seconds, self.physics.step)
            self.step(climate, dt)
            seconds -= dt
        return self.history[-1]

    def step(self, c, dt):
        m = self.model
        m.tdb = c.air
        m.tr = c.air if self.physics.radiation is None else self.physics.radiation
        m.rh, m.v, m.par = c.rh, c.wind, c.par
        if self.load.any():
            m.par = 1.+self.load.sum()/(m.bmr*self.area.sum())
        covered = np.array([0, 0, 1, 1, 1, .5, 0, 0, .5, 0, 0, .7, .3, 1, .7, .3, 1])
        m.clo = c.clo * covered
        # 同じ温度誤差で蒸発上限だけを十分高くし、制御信号を取り出す。体温は実環境で解く。
        _, _, limit, signal = self.evaporation(
            m.t_core - m.cr_set_point, m.t_skin - m.sk_set_point, m.t_skin,
            np.zeros(17), np.zeros(17), np.full(17, 1.e-6),
            m._height, m._weight, m._bsa_equation, m._age)
        _,native,cap,_ = self.evaporation(
            m.t_core-m.cr_set_point,m.t_skin-m.sk_set_point,m.t_skin,m.tdb,m.rh,m.r_et,
            m._height,m._weight,m._bsa_equation,m._age)
        if (not np.isfinite([signal, cap, m.t_skin]).all() or np.any(signal >= limit)
                or np.any(cap < 0)):
            raise ValueError("計算範囲外または結露条件です。湿度・気温・運動負荷を下げてください")
        latent = water(m.t_skin)[3]
        heat = np.maximum(signal, 0) * dt / latent
        # 追加した水の蒸発も熱収支に含める。描画のみの調整は別。
        extra = self.area * c.manual
        extra[[0, 7, 10, 13, 16]] += c.stress * np.array([44., 28., 28., 5., 5.])
        extra[0] += 45 * c.taste
        extra *= dt / 3600
        self.pool += heat + extra
        # 不感蒸泄分を除いた蒸発余力。衣服内の水も同じ予算を使う。
        budget = .94 * cap * dt / latent
        evap = np.minimum(self.pool, budget)
        self.pool -= evap
        dry = np.minimum(self.fabric, budget - evap)
        self.fabric -= dry
        room = np.maximum(0., self.physics.fabric * self.area * covered * c.clo - self.fabric)
        absorbed = np.minimum(room, self.pool * (1 - np.exp(-dt * covered * c.clo / 12)))
        self.fabric += absorbed
        self.pool -= absorbed
        runoff = np.maximum(self.pool - 28 * self.area, 0.)
        self.pool -= runoff
        # JOS-3が既に引く熱を戻し、実際に蒸発できた分だけ引き直す。不感蒸泄は残す。
        cooling = latent*(evap+dry)/dt
        correction = self.physics.cooling*(native-.06*cap-cooling)
        m._set_ex_q("skin",correction)
        m.simulate(1,dtime=dt)
        out = m._history.pop()
        if not np.isfinite(m.t_body).all():
            raise ValueError("温度計算が発散しました")
        self.cooling_J += cooling.sum()*dt
        self.total += np.array([heat, extra, evap + dry, runoff, absorbed])
        self.time += dt
        self.history.append(dict(seconds=self.time, skin_C=m.t_skin.copy(),core_C=m.t_core.copy(),
            skin_flow_L_h=np.array([getattr(out.bf_skin,k) for k in PARTS]),
            muscle_W=self.load.copy(),work_W=np.array([getattr(out.q_work,k) for k in PARTS]),
            capacity_W=cap,cooling_W=cooling,feedback_W=correction,
            thermal_g=heat, directed_g=extra, evaporated_g=evap + dry,
            runoff_g=runoff, absorbed_g=absorbed, skin_g=self.pool.copy(),
            fabric_g=self.fabric.copy(), wet=np.clip(self.pool / (28*self.area), 0, 1)))

    def summary(self):
        h, a, e, r, b = self.total
        residual = h + a - e - r - self.pool - self.fabric
        return dict(seconds=self.time, cooling_J=self.cooling_J,thermal_g=h.sum(), directed_g=a.sum(),
                    evaporated_g=e.sum(), runoff_g=r.sum(), absorbed_g=b.sum(),
                    skin_g=self.pool.sum(), fabric_g=self.fabric.sum(),
                    max_error_g=abs(residual).max())


def simulate(settings):
    unknown = set(settings) - {"body", "climate", "phases", "physics", "art", "detail", "materials"}
    if unknown:
        raise ValueError(f"不明な項目 {unknown}")
    c = Climate(**settings.get("climate", {}))
    phases = settings.get("phases", [{"seconds": 900}])
    if not phases or len(phases) > 100:
        raise ValueError("区間は1〜100個")
    body = Body(**settings.get("body", {}),physics=Physics(**settings.get("physics",{})))
    from .art import Track
    body.track = Track(**settings.get("art",{}))
    body.detail = Detail(**settings.get("detail",{}))
    from .fabric import overrides
    body.materials = overrides(body.detail,settings.get("materials",{}))
    for phase in phases:
        args = dict(phase)
        duration = args.pop("seconds")
        watts = args.pop("muscle_W",{})
        if set(watts)-set(PARTS): raise ValueError("筋発熱の部位名を確認してください")
        body.load = np.array([watts.get(name,0.) for name in PARTS],float)
        if body.load.shape!=(17,) or not np.all(body.load>=0) or body.load.sum()>1200:
            raise ValueError("筋の追加発熱は合計0〜1200 W")
        if body.load.any():
            if args.get("par",1.)!=1.: raise ValueError("筋発熱と活動倍率は重ねられません")
            args["par"] = 1.
        c = replace(c, **args)
        body.advance(c, duration)
    return body
