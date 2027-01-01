"""操作中の再生。1刻みの全音・環境音・曲を1回で混ぜ、出口で真のピークを制限する。"""
import numpy as np
from ...sound import SR
from .engine import MAXN, Engine
from .presets import resolve

BEDS = ("wind", "leaves", "rain", "water")


class Ears:
    def __init__(s, cfg, walls, limit, bank, probes=None):
        s.engine = Engine(resolve(cfg["hearing"]), cfg["space"], cfg["seed"], walls, capacity=max(32, limit), probes=probes)
        s.bank, s.levels = bank, {}
        s.reset()

    def worn(s):
        w = getattr(s.bank, "wearing", None)
        return w.names if w else ()

    def reset(s):
        s.engine.reset()
        s.eye = None
        s.loops = {}

    @property
    def active(s):
        return s.engine.active or any(v > 0 for v in s.levels.values()) or any(g for _, g in s.loops.values())

    def _loop(s, name, n):
        """輪になる音を続きから読む。音量は区間の中でつなぐ。"""
        x = s.bank.set.get(name)
        if not x or not len(x[0]): return None
        at, before = s.loops.get(name, (0, 0.))
        now = float(s.levels.get(name, 0.))*s.bank.volume(name)
        if not before and not now: return None
        w = x[0]
        y = w[(at+np.arange(n)) % len(w)]*np.linspace(before, now, n, endpoint=False, dtype=np.float32)
        s.loops[name] = ((at+n) % len(w), now)
        return y

    def mix(s, n, start, ear, river=None):
        eye, right, front = np.asarray(ear[0], float), ear[1], ear[3]
        out = np.empty((n, 2), np.float32)
        for a in range(0, n, MAXN):
            m = min(MAXN, n-a)
            # 視点は描画のたびに段になって動く。約25 msでならし、切り替えの跳びはそのまま移す。
            if s.eye is None or np.linalg.norm(eye-s.eye) > 2.: s.eye = eye.copy()
            else: s.eye = s.eye+(eye-s.eye)*(1-np.exp(-m/SR/.025))
            bed = None
            for name in BEDS:
                y = s._loop(name, m)
                if y is not None: bed = y if bed is None else bed+y
            music = None if river is None else river[a:a+m]
            tune = s._loop("bgm", m)
            for name in s.worn():                                        # 衣ずれは人物のすぐそば。場所の響きは付けず、そのまま重ねる
                y = s._loop(name, m)
                if y is not None: tune = y if tune is None else tune+y
            if tune is not None:
                tune = np.repeat(.707107*tune[:, None], 2, 1)
                music = tune if music is None else music+tune
            out[a:a+m] = s.engine.finish(s.engine.mix(m, start+a, (s.eye, right, front), bed, music))
        return out

    def skip(s, gap, now):
        s.engine.skip(gap, now)
        for name, (at, g) in s.loops.items(): s.loops[name] = (at+gap, g)

    def state(s):
        return dict(engine=s.engine.state(), eye=None if s.eye is None else s.eye.copy(),
                    loops={k: (int(a), float(g)) for k, (a, g) in s.loops.items()}, levels={k: float(v) for k, v in s.levels.items()})

    def check(s, data):
        if (not isinstance(data, dict) or not isinstance(data.get("loops"), dict) or "eye" not in data
                or any(k not in (*BEDS, "bgm", *s.worn()) or len(v) != 2 or type(v[0]) is not int or v[0] < 0
                       or not np.isfinite(v[1]) or v[1] < 0 for k, v in data["loops"].items())):
            raise ValueError("保存した立体音響の環境音が不正です")
        if (not isinstance(data.get("levels"), dict) or any(not isinstance(k, str) or not np.isfinite(v) or v < 0
                                                            for k, v in data["levels"].items())):
            raise ValueError("保存した環境音の音量が不正です")
        if data["eye"] is not None and (np.shape(data["eye"]) != (3,) or not np.isfinite(data["eye"]).all()):
            raise ValueError("保存した聞く位置が不正です")
        s.engine.check(data["engine"])

    def restore(s, data):
        s.check(data)
        s.reset()
        s.eye = None if data["eye"] is None else np.array(data["eye"], float)
        s.levels = dict(data["levels"])
        s.loops = {k: tuple(v) for k, v in data["loops"].items()}
        return s.engine.restore(data["engine"])
