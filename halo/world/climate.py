# Copyright (c) 2026 Lida
"""R25　時刻・天候・季節。作品の climate.json と秒から、空・太陽・雨・濡れ・風・環境音の値を求める。

状態は時刻だけの関数で、前のコマに頼らない。連続再生・巻き戻し・保存再開・コマ抜けでも同じ値になる。

    {"start": 6.5, "day_seconds": 240, "season": "spring", "latitude": 35, "clouds": 0.4,
     "events": [{"type": "rain", "from": 14, "to": 17, "strength": 0.7, "day": 0}]}

積もる雪は events の snow から深さ（cm）を求め、日差し・気温・雨で融ける。snow_cm は始まりの深さ。形と色は world/snow.py、季節の葉と草は world/seasons.py。

cloud_shadows は、流れる雲が地面へ落とす影の濃さ 0〜1（0 で無し）。空に見える雲と同じ形で、world.wind の向きへ流れる。雨と雪の間は、日差しそのものを弱めるので影は消える。

start は始まりの時刻（時）、day_seconds は1日を何秒で進めるか（0 で時刻を止める）。events の from・to は時（to が from より小さければ翌日まで）。
"""
from bisect import bisect_right
import copy
import json
import math
from pathlib import Path

import numpy as np

SEASONS = dict(spring=100, summer=190, autumn=285, winter=10)       # 春夏秋冬を代表する日（1月1日から）
TYPES = ("rain", "snow", "cloudy")
RAMP = .25                                                          # 降り始めと降り終わりにかける時間（時）
WET_IN, DRY = .35, 2.2                                              # 強さ1の雨で濡れきるまで・乾くまでの目安（時）
SNOW_IN = 1.6                                                       # 強さ1の降雪で積雪1.0に達する目安（時）
MELT_TAU = dict(spring=3.5, summer=1.2, autumn=3.8, winter=14.0)    # 季節ごとの融雪時定数（時）
SEASON_TEMP_C = dict(spring=14.0, summer=27.0, autumn=15.0, winter=1.5)
FOLIAGE_TINTS = dict(
    spring=(1.06, 1.08, 0.96),
    summer=(0.92, 1.02, 0.90),
    autumn=(1.35, 0.86, 0.50),
    winter=(0.78, 0.74, 0.72),
)
FOLIAGE_MATS = {"puff", "leaf", "leafsolid", "blade", "petal"}
STONE_MATS = {"stone", "stoneground"}
WOOD_MATS = {"wood", "bark"}
SNOW_MATS = {"ground", "earth", "stone", "stoneground", "roof", "wood", "plaster", "puff", "leaf", "leafsolid"}
_MELT_WET_GAIN = 2.8
_SNOW_LIN = np.array([0.80, 0.85, 0.92], dtype=np.float64)
SNOWFALL = 5.                                                       # 強さ1の雪が1時間に積もる深さ cm
MELT = dict(spring=(.8, 2.6), summer=(4., 8.), autumn=(.4, 1.6), winter=(.04, .55))     # 融ける速さ cm/時（日陰と夜の分、真上の晴れた日差しで加わる分）
HELD = 1 / 60                                                       # 映り込みを写し直す間隔（作品の中の時）。太陽が .25 度動く間
CLOUD_HIGH, CLOUD_WIND = 34., 1.6                                    # 影の大きさを決める雲の高さ m（低いほど細かい）と、地上が無風でも雲が流れる速さ m/秒
STEP = .05                                                          # 積雪を解く時間の刻み（時）。始まりから順に1回だけ解き、間は直線でつなぐ
# 太陽の高さ（度）: (空の上, 地平線, 太陽の色, 太陽の強さ, 星)。色は 0〜255
KEYS = ((-18, (10, 16, 42), (26, 36, 72), (120, 140, 200), .16, 1.),
        (-6, (28, 40, 88), (120, 92, 120), (150, 150, 200), .22, .55),
        (0, (64, 84, 146), (246, 158, 112), (255, 150, 90), .9, .06),
        (8, (92, 134, 196), (250, 206, 160), (255, 200, 140), 2.1, 0.),
        (25, (79, 143, 216), (216, 236, 247), (255, 242, 220), 3.2, 0.),
        (90, (62, 130, 214), (208, 232, 248), (255, 247, 236), 3.4, 0.))


class ClimateError(ValueError): pass


def _number(q, key, lo, hi, default):
    v = q.get(key, default)
    if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) or not lo <= v <= hi:
        raise ClimateError(f"climate.{key} は {lo}〜{hi} の数です")
    return float(v)


def normalize(q):
    if not isinstance(q, dict):
        raise ClimateError("climate.json は {…} の形で書いてください")
    extra = set(q) - {"start", "day_seconds", "season", "latitude", "north", "clouds", "cloud_shadows", "events", "snow_cm"}
    if extra:
        raise ClimateError(f"climate に知らない項目があります {sorted(extra)}")
    season = q.get("season", "spring")
    if season not in SEASONS:
        raise ClimateError(f"climate.season は {', '.join(SEASONS)} のどれかです")
    out = dict(start=_number(q, "start", 0, 24, 12), day_seconds=_number(q, "day_seconds", 0, 86400, 240), season=season,
               latitude=_number(q, "latitude", -66, 66, 35), north=_number(q, "north", -180, 180, 0),
               clouds=_number(q, "clouds", 0, 1, .4), cloud_shadows=_number(q, "cloud_shadows", 0, 1, .8), snow_cm=_number(q, "snow_cm", 0, 100, 0), events=[])
    if 0 < out["day_seconds"] < 10:
        raise ClimateError("climate.day_seconds は 10 以上です（0 で時刻を止める）")
    rows = q.get("events", [])
    if not isinstance(rows, list) or len(rows) > 200:
        raise ClimateError("climate.events は200件までの並びです")
    for i, e in enumerate(rows):
        if not isinstance(e, dict) or e.get("type") not in TYPES or set(e) - {"type", "from", "to", "strength", "day"}:
            raise ClimateError(f"climate.events[{i}] は type（{'・'.join(TYPES)}）、from、to、strength、day で書いてください")
        a, b = _number(e, "from", 0, 24, None), _number(e, "to", 0, 24, None)
        day = _number(e, "day", 0, 1000, 0)
        a += 24 * day
        b += 24 * day + (24 if b + 24 * day <= a else 0)
        if b - a < 2 * RAMP:
            raise ClimateError(f"climate.events[{i}] は {2 * RAMP:g} 時間以上にしてください")
        out["events"].append(dict(type=e["type"], start=a, end=b, strength=_number(e, "strength", 0, 1, .6)))
    out["events"].sort(key=lambda e: (e["start"], e["end"]))
    for a, b in zip(out["events"], out["events"][1:]):
        if b["start"] < a["end"]:
            raise ClimateError("climate.events の時間が重なっています")
    return out


def load(folder):
    path = Path(folder) / "climate.json"
    if not path.is_file():
        return None
    try:
        return Climate(json.loads(path.read_text("utf8")))
    except (OSError, ValueError) as e:
        if isinstance(e, ClimateError):
            raise
        raise ClimateError(f"climate.json を読めません（{e}）") from e


def _hex(c):
    return "#" + "".join(f"{int(round(float(np.clip(v, 0, 255)))):02x}" for v in c)


class Climate:
    def __init__(self, q):
        self.q = q = normalize(q)
        self.drift = np.array([0., CLOUD_WIND])                      # 背景を組む前は world({}) と同じ無風
        # 濡れ・積雪・融雪水分は、区切りごとに閉じた式で解く。区切りの頭の値だけを先に求めておく
        self.knots, self.wet0, self.snow0, self.melt_wet0 = [0.], [0.], [0.], [0.]
        marks = []
        for e in q["events"]:
            if e["type"] in ("rain", "snow"):
                marks.extend((e["start"], e["start"] + RAMP, e["end"] - RAMP, e["end"]))
        for h in sorted(marks):
            self._knot(h)
        self._snow()

    def _snow(self):
        """積雪の深さ cm と、雨・雪融けによる物の表面の湿り 0〜1 を、始まりから順に解いておく"""
        q, start, cold = self.q, self.q["start"], MELT[self.q["season"]]
        self.snowy = q["snow_cm"] > 0 or any(e["type"] == "snow" and e["strength"] > 0 for e in q["events"])
        self.hours, self.cm, self.damp = np.zeros(1), np.zeros(1), None
        if not self.snowy:
            return
        last = max([start, *(e["end"] for e in q["events"])])
        most = q["snow_cm"] + sum(SNOWFALL * e["strength"] * (e["end"] - e["start"]) for e in q["events"] if e["type"] == "snow")
        n = int(math.ceil((last - start + most / cold[0] + 6 * DRY) / STEP)) + 1
        cm, damp, depth, wet = np.zeros(n), np.zeros(n), q["snow_cm"], self.wetness(start)
        for i in range(n):
            cm[i], damp[i] = depth, wet
            h = start + (i + .5) * STEP
            if depth <= 0 and wet < 1e-3 and h > last:
                cm, damp = cm[:i + 1], damp[:i + 1]
                break
            kind, fall = self._rain(h)
            if depth > 0 or kind == "snow":
                high = max(0., math.sin(math.radians(self.sun(h)[0])))
                shade = max(q["clouds"], .9 if kind else 0.)
                melt = cold[0] + cold[1] * high * (1 - .8 * shade) + (4 * fall if kind == "rain" else 0.)
                gone = min(depth + (SNOWFALL * fall * STEP if kind == "snow" else 0.), melt * STEP)
                depth = max(0., depth + (SNOWFALL * fall * STEP if kind == "snow" else 0.) - gone)
                soak = min(1., gone / STEP / 1.2)               # 融けた水が表面をぬらす
            else:
                soak = 0.
            into, out = max(fall if kind == "rain" else 0., soak) / WET_IN, 0. if kind == "rain" and fall > 0 else 1 / DRY      # わずかな融け水は、乾く速さとつり合う
            goal, speed = into / (into + out), into + out
            wet = goal + (wet - goal) * math.exp(-speed * STEP)
        self.hours, self.cm, self.damp = start + np.arange(len(cm)) * STEP, cm, damp
        fall = [SNOWFALL * STEP * f if k == "snow" else 0. for k, f in (self._rain(start + (i + .5) * STEP) for i in range(len(cm) - 1))]
        self.bare_hours = self.hours[cm == 0]             # 融けきる前の足跡は、次に積もった雪に残さない
        self.fallen = np.r_[0., np.cumsum(fall)]            # 始まりから降った雪の合計 cm（融けた分は引かない）

    def snow_cm(self, h):
        """積もっている雪の深さ cm"""
        return float(np.interp(h, self.hours, self.cm)) if self.snowy else 0.

    def dampness(self, h):
        """石や木の表面の湿り。雨と雪融けの両方でぬれる"""
        return float(np.interp(h, self.hours, self.damp)) if self.snowy else self.wetness(h)

    def _rain(self, h):
        for e in self.q["events"]:
            if e["start"] <= h < e["end"]:
                return e["type"], e["strength"] * min(1., (h - e["start"]) / RAMP, (e["end"] - h) / RAMP)
        return None, 0.

    def _advance(self, wet, a, b):
        """a から b 時まで。雨の間は濡れきる方へ、止めば乾く方へ近づく。強さは区切りの中の平均を使う"""
        if b <= a:
            return wet
        kind, _ = self._rain((a + b) / 2)
        mean = (self._rain(a + 1e-9)[1] + self._rain(b - 1e-9)[1]) / 2 if kind == "rain" else 0.
        goal, speed = (1., mean / WET_IN) if mean > 0 else (0., 1 / DRY)
        return goal + (wet - goal) * math.exp(-speed * (b - a))

    def _advance_snow_and_melt(self, snow, melt_wet, a, b):
        """a から b 時までの積雪と融雪水分の閉形式解（分割・逆順・飛躍で完全一致）。"""
        if b <= a:
            return snow, melt_wet
        dt = b - a
        kind, _ = self._rain((a + b) / 2)
        mean = (self._rain(a + 1e-9)[1] + self._rain(b - 1e-9)[1]) / 2 if kind == "snow" else 0.
        exp_dry = math.exp(-dt / DRY)
        if mean > 0:
            speed = mean / SNOW_IN
            snow_next = 1.0 + (snow - 1.0) * math.exp(-speed * dt)
            melt_wet_next = melt_wet * exp_dry
        else:
            tau = MELT_TAU[self.q["season"]]
            exp_tau = math.exp(-dt / tau)
            snow_next = snow * exp_tau
            if snow > 0.:
                k_src = _MELT_WET_GAIN / tau
                if abs(tau - DRY) > 1e-6:
                    inflow = k_src * snow * (tau * DRY / (tau - DRY)) * (exp_tau - exp_dry)
                else:
                    inflow = k_src * snow * dt * exp_dry
                melt_wet_next = melt_wet * exp_dry + inflow
            else:
                melt_wet_next = melt_wet * exp_dry
        return float(np.clip(snow_next, 0.0, 1.0)), float(np.clip(melt_wet_next, 0.0, 1.0))

    def _knot(self, h):
        if h > self.knots[-1]:
            a = self.knots[-1]
            self.wet0.append(self._advance(self.wet0[-1], a, h))
            sn, mw = self._advance_snow_and_melt(self.snow0[-1], self.melt_wet0[-1], a, h)
            self.snow0.append(sn)
            self.melt_wet0.append(mw)
            self.knots.append(h)

    def hour(self, seconds):
        """始まりからの通算の時（24 を超えると翌日）"""
        q = self.q
        return q["start"] + (float(seconds) / q["day_seconds"] * 24 if q["day_seconds"] else 0.)

    def wetness(self, h):
        i = bisect_right(self.knots, h) - 1
        return self._advance(self.wet0[i], self.knots[i], h) if i >= 0 else 0.

    def _snow_pair(self, h):
        i = bisect_right(self.knots, h) - 1
        return self._advance_snow_and_melt(self.snow0[i], self.melt_wet0[i], self.knots[i], h) if i >= 0 else (0., 0.)

    def snow_cover(self, h):
        """積雪量 [0.0, 1.0]（時刻のみの閉形式）。"""
        return self._snow_pair(h)[0]

    def melt_rate(self, h):
        """融雪の勢い [0.0, 1.0]（降雪中または積雪0なら 0.0）。"""
        kind, fall = self._rain(h)
        if kind == "snow" and fall > 0.:
            return 0.0
        snow = self.snow_cover(h)
        if snow <= 1e-9:
            return 0.0
        return float(np.clip((snow / MELT_TAU[self.q["season"]]) * 3.0, 0.0, 1.0))

    def surface_wetness(self, h):
        """雨＋融雪を合わせた表面の濡れ [0.0, 1.0]。"""
        wet = self.wetness(h)
        _, melt_wet = self._snow_pair(h)
        return float(np.clip(wet + 0.45 * melt_wet, 0.0, 1.0))

    def temperature(self, h):
        """推定気温 [℃]（季節基準＋太陽高度による日変化＋雲量・積雪減衰）。"""
        up, _ = self.sun(h)
        kind, fall = self._rain(h)
        cover = max(self.q["clouds"], (.45 + .55 * fall / max(self._strength(h), 1e-9)) if kind else 0.)
        snow = self.snow_cover(h)
        base = SEASON_TEMP_C[self.q["season"]]
        diurnal = 6.0 * math.sin(math.radians(up))
        return round(float(base + diurnal - 3.0 * cover - 2.5 * snow), 3)

    def foliage_tint(self, h):
        """季節ごとの植生色倍率 (r, g, b)。"""
        del h
        return FOLIAGE_TINTS[self.q["season"]]

    def sun(self, h):
        """太陽の (高さ, 方位) 度。方位は北から時計回り"""
        day, lat = SEASONS[self.q["season"]] + h // 24, math.radians(self.q["latitude"])
        tilt = math.radians(-23.44 * math.cos(2 * math.pi * (day + 10) / 365.25))
        angle = math.radians((h % 24 - 12) * 15)
        up = math.asin(np.clip(math.sin(lat) * math.sin(tilt) + math.cos(lat) * math.cos(tilt) * math.cos(angle), -1, 1))
        side = math.atan2(-math.cos(tilt) * math.sin(angle), math.cos(lat) * math.sin(tilt) - math.sin(lat) * math.cos(tilt) * math.cos(angle))
        return math.degrees(up), math.degrees(side) % 360

    def at(self, seconds):
        if not math.isfinite(seconds) or seconds < 0:
            raise ClimateError("時刻は0秒以上です")
        q, h = self.q, self.hour(seconds)
        kind, fall = self._rain(h)
        up, side = self.sun(h)
        x = [k[0] for k in KEYS]
        mix = lambda i: np.array([np.interp(up, x, [k[i][c] for k in KEYS]) for c in range(3)])
        top, low, sun = mix(1), mix(2), mix(3)
        power, stars = float(np.interp(up, x, [k[4] for k in KEYS])), float(np.interp(up, x, [k[5] for k in KEYS]))
        cover = max(q["clouds"], (.45 + .55 * fall / max(self._strength(h), 1e-9)) if kind else 0.)
        dull = float(np.clip((cover - .55) / .45, 0, 1)) if kind else 0.       # 雨雲の下は、空の色が灰色へ寄り、日差しが弱まる
        gray = lambda c, k: c * (1 - k) + np.dot(c, (.30, .59, .11)) * np.array([.92, .97, 1.05]) * k
        top, low = gray(top, .75 * dull) * (1 - .22 * dull), gray(low, .75 * dull) * (1 - .14 * dull)
        sun, power, stars = gray(sun, .6 * dull), power * (1 - .62 * dull), stars * (1 - dull) * (1 - .6 * q["clouds"])
        moon = up < -3                      # 夜は、太陽の反対側の低くない所から月の光を当てる
        bearing = side + 180 if moon else side
        power *= .12 + .88 * float(np.clip(abs(up + 3) / 3, 0, 1))        # 太陽から月へ替わる瞬間は光を弱め、影の向きが急に変わって見えないようにする
        yaw = (bearing - q["north"] + 180) % 360 - 180
        pitch = float(np.clip(28 - .8 * up, 25, 60)) if moon else float(np.clip(up, 4, 88))
        wet = self.wetness(h)
        snow_cov, melt_wet = self._snow_pair(h)
        melt = self.melt_rate(h)
        surf_wet = float(np.clip(wet + 0.45 * melt_wet, 0.0, 1.0))
        temp_c = self.temperature(h)
        tint = self.foliage_tint(h)
        rain = fall if kind == "rain" else 0.
        day = float(np.clip((up + 4) / 12, 0, 1))
        warm = dict(spring=.7, summer=1., autumn=.75, winter=0.)[q["season"]]
        return dict(
            hour=h % 24, day=int(h // 24), sun_height=up, moon=moon, kind=kind, rain=rain, snow=fall if kind == "snow" else 0., wet=wet,
            snow_cover=round(snow_cov, 6), melt=round(melt, 6), surface_wet=round(surf_wet, 6), temperature_c=temp_c,
            foliage=dict(season=q["season"], tint=[round(c, 4) for c in tint]),
            materials=dict(
                stone_albedo_scale=round(1.0 - 0.34 * surf_wet, 4),
                stone_rough_scale=round(1.0 - 0.52 * surf_wet, 4),
                wood_albedo_scale=round(1.0 - 0.30 * surf_wet, 4),
                wood_rough_scale=round(1.0 - 0.45 * surf_wet, 4),
                snow_blend=round(snow_cov, 4),
            ),
            snow_cm=self.snow_cm(h), damp=self.dampness(h), shade=round(q["cloud_shadows"] * (1 - dull), 4),
            sky=dict(top=_hex(top), horizon=_hex(low), sun_color=_hex(sun), sun_power=round(power, 4), sun_yaw=round(yaw, 3), sun_pitch=round(pitch, 3), stars=round(stars, 4), clouds=round(float(cover), 4)),
            sound=dict(rain=round(rain ** .7, 4) if rain else 0., wind=round(min(1., .25 + .5 * fall), 4),
                       birds=round(warm * day * (1 - min(1., 2 * fall)), 4), insects=round((warm if q["season"] in ("summer", "autumn") else 0.) * (1 - day) * (1 - min(1., 2 * fall)), 4)))

    def _strength(self, h):
        return next((e["strength"] for e in self.q["events"] if e["start"] <= h < e["end"]), 0.)

    def starts(self, a, b):
        """a 秒より後、b 秒までに始まる・終わる出来事。どこで区切っても、1つの出来事は1回だけ返る"""
        x, y = self.hour(a), self.hour(b)
        return [(e["type"], "始まり" if k == "start" else "終わり", e[k]) for e in self.q["events"] for k in ("start", "end") if x < e[k] <= y]

    def sky(self, seconds, sky, look=None):
        """作品の空へ、いまの値を重ねる。写実で時刻が進む間は、映り込みを写す区切りの時刻の空も held（番号・過ぎた秒・空）で渡す"""
        out = self._sky(seconds, sky, look)
        if look and look.get("preset") == "real" and self.q["day_seconds"]:
            k, start = self._held(seconds)
            out["held"] = k, max(0., seconds - start), self._sky(start, sky, look)
        return out

    def _held(self, seconds):
        """映り込みを写す区切りの (番号, 始まりの秒)。1/6 秒の倍数なので、12・24・30・60 コマのどれでも、区切りがコマに重なる"""
        step = max(1, round(self.q["day_seconds"] * HELD / 24 * 6)) / 6
        k = math.floor(seconds / step + 1e-6)
        return k, k * step

    def _sky(self, seconds, sky, look=None):
        """写実は暗さをそのまま計算するので、夜は月明かりと空を強める"""
        s = self.at(seconds)
        now = dict(s["sky"])
        if look and look.get("preset") == "real":
            k = float(np.clip((2 - s["sun_height"]) / 10, 0, 1))
            for name in ("top", "horizon"):
                c = np.array([int(now[name][i:i + 2], 16) for i in (1, 3, 5)], float)
                now[name] = _hex(c * (1 + 1.5 * k))
            now["sun_power"] = round(now["sun_power"] * (1 + 7 * k), 4)
        # EI10 雲層ボリュームが指定されているときだけ透過率・被覆率を同期（未指定時は従来と1ビットも変えない）
        if isinstance(sky.get("volume"), dict):
            from ..integration import clouds as ei_clouds
            vol = copy.deepcopy(ei_clouds.check(sky["volume"]))
            cover = float(np.clip(s["sky"]["clouds"], 0.0, 1.0))
            vol["layers"][0]["coverage"] = round(cover, 4)
            if s["sun_height"] > 2.0:
                el = math.radians(s["sun_height"])
                az = math.radians(s["sky"]["sun_yaw"])
                sun_dir = np.array([math.cos(el) * math.sin(az), math.cos(el) * math.cos(az), math.sin(el)], dtype=float)
                t_raw = ei_clouds.transmission(
                    vol,
                    (0.0, 0.0, 0.0),
                    sun_dir,
                    lambda pos: np.full(len(pos), max(cover, 0.0) * 0.0018),
                    time=float(seconds),
                )
                t_cloud = float(np.clip(t_raw, 0.25, 1.0))
            else:
                t_cloud = 1.0
            now["sun_power"] = round(now["sun_power"] * t_cloud, 4)
            now["volume"] = vol
            now["cloud_transmission"] = round(t_cloud, 4)
        if self.q["cloud_shadows"] > 0:                             # 本降りで影が消えても雲は同じ風で流す
            now["cloud_shadow"] = 1.25 / CLOUD_HIGH, s["shade"], *(self.drift * 1.25 / CLOUD_HIGH)      # 1.25 は、空の雲の模様の細かさ
        return dict(sky, **now)

    def apply_world(self, renderer, world, seconds):
        """植生の季節色・石/木の濡れ・積雪を world の材質と頂点色へ非破壊反映する（順逆・飛躍でドリフト0）。"""
        if world is None:
            return
        parts = getattr(world, "parts", None)
        if not parts:
            return
        # 雪と濡れの材質を cover と同じ時刻にそろえ、途中からでも同じ景色を映す。
        _, start = self._held(seconds)
        s = self.at(start)
        season = s["foliage"]["season"]
        tint = np.asarray(s["foliage"]["tint"], dtype=np.float64)
        mats_cfg = s["materials"]
        sw = float(s["surface_wet"])
        sc = float(mats_cfg["snow_blend"])
        key = (season, round(sw, 3), round(sc, 3))
        # 雪と地面が重なる所は登録順で絵が変わる。初回も材質の再登録時と同じく雪を先に置く。
        fresh = (self.snowy and s["snow_cm"] > 0 and hasattr(renderer, "mesh")
                 and self._cover_for(renderer, world).prepare(renderer))
        if not fresh and getattr(world, "_climate_key", None) == key:
            return

        targets = FOLIAGE_MATS | STONE_MATS | WOOD_MATS | SNOW_MATS
        orig = getattr(world, "_climate_orig", None)
        if orig is None:
            from ..core.geom import normals as calc_normals
            orig = {}
            for p in parts:
                if not any(m.name in targets for m in p.mats):
                    continue
                m_orig = [
                    (tuple(float(v) for v in m.color[:3]), m.rough, m.gloss, m.noise, m.solid, m.name, bool(m.vcol))
                    for m in p.mats
                ]
                col_orig = p.col.copy() if p.col is not None else None
                if p.N is not None and len(p.N) == len(p.V):
                    nz = np.asarray(p.N, dtype=np.float64)[:, 2]
                elif len(p.T):
                    nz = calc_normals(p.V, p.T, p.weld)[:, 2]
                else:
                    nz = np.ones(len(p.V), dtype=np.float64)
                up = np.clip((nz - 0.35) / 0.40, 0.0, 1.0)
                v_cat = {}
                if col_orig is not None and len(p.T):
                    for cat, name_set in (("foliage", FOLIAGE_MATS), ("stone", STONE_MATS), ("wood", WOOD_MATS), ("snow", SNOW_MATS)):
                        m_idx = {i for i, m in enumerate(p.mats) if m.name in name_set}
                        if m_idx:
                            tri_mask = np.isin(p.mat, list(m_idx))
                            if np.any(tri_mask):
                                verts = np.unique(p.T[tri_mask])
                                v_cat[cat] = verts
                orig[p.name] = dict(mats=m_orig, col=col_orig, up=up, v_cat=v_cat)
            world._climate_orig = orig

        if not orig:
            world._climate_key = key
            return

        stone_a = float(mats_cfg["stone_albedo_scale"])
        stone_r = float(mats_cfg["stone_rough_scale"])
        wood_a = float(mats_cfg["wood_albedo_scale"])
        wood_r = float(mats_cfg["wood_rough_scale"])
        mesh_map = getattr(renderer, "mesh", None)
        cache_map = getattr(renderer, "_mesh_cache", None)
        mat_cache = getattr(renderer, "mat", None)
        saved_fx = getattr(renderer, "_surface_fx", None)

        for p in parts:
            rec = orig.get(p.name)
            if rec is None:
                continue
            for m, (c0, r0, g0, n0, sol0, mname, is_vcol) in zip(p.mats, rec["mats"]):
                c = np.asarray(c0, dtype=np.float64)
                ro = r0
                gl = g0
                ns = n0
                sol = sol0
                if mname in FOLIAGE_MATS and not is_vcol:
                    c = c * tint
                if mname in STONE_MATS:
                    if not is_vcol:
                        c = c * stone_a
                    base_r = 0.78 if r0 is None else float(r0)
                    ro = float(np.clip(base_r * stone_r, 0.08, 1.0))
                    gl = float(np.clip((0.0 if g0 is None else float(g0)) + 0.35 * sw, 0.0, 1.0))
                elif mname in WOOD_MATS:
                    if not is_vcol:
                        c = c * wood_a
                    base_r = 0.72 if r0 is None else float(r0)
                    ro = float(np.clip(base_r * wood_r, 0.12, 1.0))
                    gl = float(np.clip((0.0 if g0 is None else float(g0)) + 0.28 * sw, 0.0, 1.0))
                if mname in SNOW_MATS and sc > 0.0:
                    if not is_vcol:
                        c = c * (1.0 - 0.85 * sc) + _SNOW_LIN * (0.85 * sc)
                    # 地面の緑・茶ノイズや土壌シェーダーも積雪率に合わせて雪白へ寄せる
                    if n0 is not None:
                        n_scale, n_col, n_amt = n0
                        nc = np.asarray(n_col, dtype=np.float64)
                        nc_new = tuple(float(v) for v in (nc * (1.0 - 0.88 * sc) + _SNOW_LIN * (0.88 * sc)))
                        ns = (n_scale, nc_new, float(n_amt * (1.0 - 0.55 * sc)))
                    if p.name == "world.ground" and mname in ("ground", "earth", "stoneground") and sol0 is not None and sc >= 0.35:
                        from ..shade.solid import Solid
                        sol = Solid(
                            "snow",
                            seed=sol0.seed,
                            scale=sol0.scale,
                            relief=max(0.15, float(sol0.relief) * (1.0 - 0.35 * sc)),
                            detail=sol0.detail,
                            cover_mm=float(np.clip(sc * 260.0, 40.0, 1500.0)),
                            wet=float(np.clip(sw * 0.4, 0.0, 1.0)),
                        )
                elif mname in FOLIAGE_MATS and n0 is not None:
                    n_scale, n_col, n_amt = n0
                    nc = np.asarray(n_col, dtype=np.float64) * tint
                    ns = (n_scale, tuple(float(v) for v in np.clip(nc, 0.0, 2.5)), n_amt)
                m.color = tuple(float(v) for v in np.clip(c, 0.0, 2.5))
                m.rough = ro
                m.gloss = gl
                m.noise = ns
                m.solid = sol
                # Renderer._m() のキャッシュから旧材質キーを外して最新 rough/gloss/color/noise/solid を反映させる
                if isinstance(mat_cache, dict):
                    mat_cache.pop(id(m), None)
                    mat_cache.pop((id(m), "cutout"), None)

            if rec["col"] is not None:
                new_col = rec["col"].astype(np.float64, copy=True)
                v_cat = rec["v_cat"]
                if "foliage" in v_cat:
                    idx = v_cat["foliage"]
                    new_col[idx, :3] *= tint
                if "stone" in v_cat:
                    idx = v_cat["stone"]
                    new_col[idx, :3] *= stone_a
                if "wood" in v_cat:
                    idx = v_cat["wood"]
                    new_col[idx, :3] *= wood_a
                if "snow" in v_cat and sc > 0.0:
                    idx = v_cat["snow"]
                    w = (sc * rec["up"][idx])[:, None]
                    new_col[idx, :3] = new_col[idx, :3] * (1.0 - w) + _SNOW_LIN * w
                p.col = np.clip(new_col, 0.0, 2.5)

            # Renderer.add() の既存メッシュ経路は頂点色 a["c"] と hr_material を更新しないため、
            # 状態変化時のみ該当部品を登録し直す。
            # ・world.ground の part.surface_fx は一時退避し、fresh 登録による雨満タン再送信・footprints 初期化を防ぐ
            # ・skip_weld=False で part.weld を再利用し、スムーズ法線（地面の黒潰れ防止）を完全維持する
            if renderer is not None and hasattr(renderer, "add"):
                had_pfx = hasattr(p, "surface_fx")
                orig_pfx = getattr(p, "surface_fx", None) if had_pfx else None
                try:
                    if had_pfx:
                        p.surface_fx = None
                    if isinstance(mesh_map, dict) and p.name in mesh_map:
                        if hasattr(renderer, "show"):
                            renderer.show(p.name, False)
                        mesh_map.pop(p.name, None)
                        if isinstance(cache_map, dict):
                            cache_map.pop(p.name, None)
                    renderer.add(p, recalc_normals=False, skip_weld=False)
                finally:
                    if had_pfx:
                        p.surface_fx = orig_pfx

        if renderer is not None and saved_fx is not None and getattr(renderer, "_surface_fx", None) is not saved_fx:
            renderer._surface_fx = saved_fx
        world._climate_key = key

    def world(self, w):
        """背景を組む前に、季節と雪の有無を world の指定へ足す。春と夏で雪が無ければ何も変えない"""
        wind = w.get("wind") or {}
        a = math.radians(wind.get("yaw", 0.))
        self.drift = np.array([-math.sin(a), math.cos(a)]) * (CLOUD_WIND + wind.get("speed", 0.))      # 草や木がなびく向きと同じ
        if self.q["season"] == "spring" and not self.snowy:
            return w
        return dict(w, _season=self.q["season"], _snowy=self.snowy)

    def marks(self, trail, seconds):
        """雪に残る足跡 [(x, y, z, 向き, 長さ, 幅, 踏んだ時の深さ m, その後に積もった深さ m, 残り方)]。新しい雪で埋まった物は除く"""
        if trail is None or not self.snowy:
            return ()
        total = lambda h: float(np.interp(h, self.hours, self.fallen))
        hour = self.hour(seconds)
        end = self.bare_hours.searchsorted(hour, side="right")
        last_bare = self.bare_hours[end - 1] if end else -math.inf
        now, out = total(hour), []
        for t, m in trail.at(seconds):
            h = self.hour(t)
            if h <= last_bare:
                continue
            turn = abs(m[0] * 7.31 + m[1] * 3.17) % 1              # 2 mm ごとに送り直す。全部の足跡が同じコマに重ならないよう、段をずらす
            was, since = self.snow_cm(h), max(0, math.floor(now / .2 + turn) - math.floor(total(h) / .2 + turn)) * .2
            left = 1 - min(1., since / max(3., 1.2 * was)) if was > .2 else 0.
            if left > 0:
                out.append((*m, was / 100, since / 100, round(left * left * (3 - 2 * left), 4)))
        return tuple(out)

    def _cover_for(self, renderer, world):
        held = getattr(renderer, "_cover", None)            # 背景は使い回されるので、送った状態は描画器の側に持つ
        if held is None or held.world is not world:
            from .snow import Cover
            held = renderer._cover = Cover(world, self.snowy)
        return held

    def cover(self, renderer, world, seconds, trail=None):
        """積もった雪の形と、雪・湿りによる背景の色を、いまの時刻に合わせる。trail は雪に残る足跡（footsteps.Trail）"""
        if world is None or not (self.snowy or any(e["type"] == "rain" for e in self.q["events"])):
            return
        held = self._cover_for(renderer, world)
        k, start = self._held(seconds)                      # 深さと湿りも、映り込みと同じ区切りで進める。写した景色と食い違わない
        if held.step_at != k:
            held.step_at, renderer._cube = k, None
        h = self.hour(start)
        held.draw(renderer, self.snow_cm(h), self.dampness(h), self.marks(trail, seconds))

    def flakes(self, renderer, world, seconds, eye, forward):
        """降っている雪。カメラの前のまわりだけに置く"""
        if world is None or not any(e["type"] == "snow" for e in self.q["events"]):
            return
        held = getattr(renderer, "_flakes", None)
        if held is None or held[0] is not world:
            from .snow import Flakes
            held = renderer._flakes = (world, Flakes(world))
        kind, fall = self._rain(self.hour(seconds))
        held[1].draw(renderer, float(seconds), fall if kind == "snow" else 0., eye, forward)

    def surface(self, renderer, seconds, prints=False):
        """雨粒と水たまりの量。world.surfaces に書いた rain と puddles を、いちばん強いときの量とみなす"""
        fx = getattr(renderer, "_surface_fx", None)
        if fx is None:
            return
        cfg, ground = fx
        full = cfg.get("_full") or dict(rain=cfg.get("rain", 0), puddles=cfg.get("puddles", 0))
        s = self.at(seconds)
        renderer._surface_fx = (dict(cfg, _full=full, rain=full["rain"] * s["rain"], puddles=full["puddles"] * s["wet"]), ground)
        if not prints:              # 足跡のある作品では、このあとの足跡の処理が一緒に送る
            renderer.footprints(())

    def levels(self, seconds):
        """環境音の大きさ {名前: 0〜1}"""
        return {k: v for k, v in self.at(seconds)["sound"].items() if k != "wind"}


def sounds():
    """環境音の輪（雨・鳥・虫）。どれも継ぎ目が無い"""
    from ..sound import SR, ring
    out = dict(rain=ring(1200, 8800, 4, 25, (5, 13, 31), .27))
    r, n = np.random.default_rng(2504), SR * 14
    birds = np.zeros(n)
    for start in np.sort(r.uniform(0, 14, 15)):              # さえずりの1声を、短い上下の繰り返しで作る
        f, k, amp = r.uniform(2600, 4600), int(r.integers(2, 6)), r.uniform(.3, 1)
        for j in range(k):
            m = int(SR * r.uniform(.045, .10))
            t = np.arange(m) / m
            sweep = f * (1 + r.uniform(-.22, .30) * t + .05 * np.sin(2 * np.pi * r.uniform(1, 3) * t))
            at = int((start + j * r.uniform(.10, .15)) * SR)
            np.add.at(birds, (at + np.arange(m)) % n, amp * np.sin(2 * np.pi * np.cumsum(sweep) / SR) * np.sin(np.pi * t) ** 2)
    n = SR * 8
    t = np.arange(n) / SR
    bugs = sum(a * np.sin(2 * np.pi * f * t) * np.clip(np.sin(2 * np.pi * p * t), 0, 1) ** 2 * (.55 + .45 * np.sin(2 * np.pi * s * t + q))
               for f, p, s, q, a in ((4100, 26, .25, 0, 1), (4675, 31, .375, 2, .7), (3525, 19, .125, 4, .5)))
    for name, x, peak in (("birds", birds, .30), ("insects", bugs, .16)):
        out[name] = (x * peak / np.abs(x).max()).astype(np.float32)
    return out
