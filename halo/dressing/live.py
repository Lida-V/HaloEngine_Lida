# Copyright (c) 2026 Lida
"""ゲームで着替える。作品のフォルダに play.dress.json {"key": "Q"} を置くと、キーで脱ぎ、脱いだ服のそばでもう一度押すと着る。
{"key": "Q", "set": "全身"} と書くと、手袋・スカート・胴着を順に脱ぎ着する（full.py）。

撮り置き（take.py）を流すだけなので、布の計算器も GPU の計算も使わない。着替えの間は歩けない。脱いだ服はその場に残る。
始まりと終わりは、そのときの立ち姿・服の形から少しの間でつなぎ、切り替わりが跳ばないようにする。"""
import json, math
import numpy as np
from ..core.rig import Rig
from ..move.tools import slerp, ss5
from . import full, scene, take as store
FILE, KEYS = "play.dress.json", "789QFGZXC"
IN, OUT, REACH, NEAR, STEP = .35, .45, 1.6, .02, .75      # つなぐ秒（始め・終わり）、服へ歩いて寄れる距離 m、着いたとみなす距離 m、寄る速さ m/秒


def load(folder):
    f = folder / FILE
    if not f.is_file(): return None
    from ..spec import SpecError
    try: q = json.loads(f.read_text("utf8"))
    except ValueError as e: raise SpecError(f"{FILE}: JSON として読めません（{e}）")
    if not isinstance(q, dict) or not {"key"} <= set(q) <= {"key", "set"} or q.get("set", "スカート") not in ("スカート", "全身") or not isinstance(q["key"], str) or len(q["key"]) != 1 or q["key"].upper() not in KEYS: raise SpecError(f'{FILE}: {{"key": "Q"}} の形で書いてください（全身を着替えるなら "set": "全身" も）。key は {"・".join(KEYS)} のどれか')
    return q["key"].upper(), q.get("set", "スカート")


def prepare(g):
    q = load(g.path.parent)
    if q is None or g.st.base is None: return None
    from ..spec import SpecError
    try: return (Whole if q[1] == "全身" else Dresser)(g, q[0])
    except ValueError as e: raise SpecError(str(e)) from e


class Dresser:
    tuck = {scene.TUCK: 1.}                              # 脱いだ姿の間、肌に掛ける差
    """着 → 外す → 脱 → 寄る → 留める → 着"""
    def __init__(s, g, key):
        s.key, s.g = key, g; s.wear = scene.Wear(g.st.base, g.st.actor); s.rig = g.st.rig; s.state = "着"; s.t = 0.; s.left = s.shift = s.note = None; r = s.rig; s.idx = {n: np.array([r.i[b] for b in T.bones]) for n, T in s.wear.takes.items()}; s.foot = r.i["Foot.L"]

    def start(s):
        """立つ動きを解いた後に、撮り置きの足の高さを合わせる"""
        g = s.g; s.wear.ready(g.st.R); T = s.wear.takes["外す"]; s.lift = float(g.clips.kind["idle"][1][s.foot, 0, 2] - T.P[T.bones.index("Foot.L"), 0, 2])

    @property
    def busy(s): return s.state in ("外す", "寄る", "留める")

    @property
    def off(s): return s.state != "着"

    def near(s): return s.left is not None and float(np.hypot(*(s.left["pos"] - s.g.pos))) <= REACH

    def text(s):
        if s.busy: return None
        if s.state == "着": return f"{s.key}：脱ぐ"
        return f"{s.key}：着る" if s.near() else None

    def press(s, i):
        """キーを読む。着替えの間は、移動と跳躍のキーを渡さない"""
        g = s.g; free = g.clips.air is None and not (g.rider and g.rider.airborne) and not getattr(g, "network", None) and not (g.rules and g.rules.state != "play")
        if i.hit[ord(s.key)] and not i.down[17] and not s.busy and free:
            if s.state == "着": s.begin("外す")
            elif s.near(): s.state = "寄る"; s.t = 0.
        if s.busy:
            for k in (*b"WASDE ", 37, 38, 39, 40): i.down[k] = i.hit[k] = 0

    def begin(s, name):
        s.state, s.t, s.shift = name, 0., None
        if name == "外す": s.left = dict(pos=np.array(s.g.pos, float), yaw=float(s.g.yaw), z=None)

    def step(s, D, P, dt):
        """1刻み。D・P (骨,…) は揺れまで入った姿勢。戻り値：描く姿勢"""
        g = s.g; s.idle = D, P
        if s.state == "寄る":
            d = s.left["pos"] - g.pos; far = float(np.hypot(*d)); want = math.degrees(math.atan2(d[0], -d[1])) if far > .12 else s.left["yaw"]; e = (want - g.yaw + 180) % 360 - 180; g.yaw += float(np.clip(e, -260 * dt, 260 * dt)); s.t += dt
            if far > NEAR:
                go = min(STEP * dt * max(0., math.cos(math.radians(min(abs(e), 90)))) if far > .12 else .35 * dt, far); g.pos = g.pos + d / far * go; g.speed = go / dt
            else: g.pos = s.left["pos"].copy(); g.speed = 0.
            if far <= NEAR and abs(e) < 1. or s.t > 6.: g.pos, g.yaw = s.left["pos"].copy(), s.left["yaw"]; s.begin("留める")
        if s.state in s.wear.takes:
            T = s.wear.takes[s.state]; g.speed = 0.; s.t = min(s.t + dt, T.seconds); u = float(ss5(0, IN, np.array([s.t]))[0] * (1 - ss5(T.seconds - OUT, T.seconds, np.array([s.t]))[0])); A, B = scene.pose(T, s.rig, D[:, None], P[:, None], [s.t]); A, B = A[:, 0], B[:, 0] + [0, 0, s.lift]
            D = slerp(D, A, np.full(len(D), u)); P = P * (1 - u) + B * u
            if s.t >= T.seconds: s.state = "脱" if s.state == "外す" else "着"; s.shift = None; s.left = s.left if s.state == "脱" else None; g.happen("undress" if s.state == "脱" else "dress")
        return D, P

    def worn(s, w):
        """立つ・歩く姿勢での、作品の服の点（骨格の座標）。撮り置きとの差をつなぐのに使う"""
        b, (D, P) = s.g.st.base, s.idle; out = {}; w = {**{k: float(np.ravel(v)[0]) for k, v in b.drive(D[:, None]).items()}, **w}
        for n, q in s.wear.takes["外す"].parts.items():
            p = b.parts[n]; V = np.asarray(p.V, float)
            for k, x in p.keys.items():
                if abs(w.get(k, 0.)) > 1e-4: V = V + w[k] * x
            o, m = np.zeros_like(V), np.zeros(len(V))
            for a, c in p.W.items():
                if a in s.rig.i: j = np.flatnonzero(c > 1e-5); i = s.rig.i[a]; o[j] += c[j, None] * ((V[j] - s.rig.H[i]) @ D[i].T + P[i]); m[j] += c[j]
            out[n] = (o / np.maximum(m, 1e-9)[:, None])[q["src"]].astype("f4")
        return out

    def draw(s, root, w, tolerance):
        R, W, st = s.g.st.R, s.wear, s.g.st; W.show(R, s.off, s.off)
        if not s.off: return
        full = {k: float(np.ravel(v)[0]) for k, v in st.base.drive(s.g.D).items()}
        for k, v in w.items(): full[k] = full.get(k, 0.) + v
        W.bend(R, full, tolerance)
        if s.state in W.takes: s.left["M"] = scene.place(root, s.lift); name, t = s.state, s.t
        else: name, t = "外す", W.takes["外す"].seconds
        T = W.takes[name]; k = 0.
        if name == s.state:
            k = 1 - float(ss5(0, IN, np.array([t]))[0]) if name == "外す" else float(ss5(T.seconds - OUT, T.seconds, np.array([t]))[0])
        if k > 1e-3:
            if s.shift is None: e = 0. if name == "外す" else T.seconds; s.shift = {n: V - np.float32([0, 0, s.lift]) - T.points(n, e)[0] for n, V in s.worn(w).items()}      # 差は1回だけ測り、つなぐ間は同じ物を弱めていく
            W.cloth(R, name, t, s.left["M"], {n: V * np.float32(k) for n, V in s.shift.items()})
        else: s.shift = None; W.cloth(R, name, t, s.left["M"])

    def reset(s): s.state, s.t, s.left, s.shift = "着", 0., None, None


class Whole(Dresser):
    """全身の着替え。着 → 全部脱ぐ → 脱 → 寄る → 全部着る → 着。始めは姿勢だけをつなぎ、形がそろってから服を差し替える"""
    LEAD = .5

    def __init__(s, g, key): super().__init__(g, key); s.fit = full.Outfit(g.st.base, g.st.actor, s.wear); s.K = None

    def start(s): g = s.g; C = s.fit.clips["offL"]; s.wear.ready(g.st.R); s.lift = float(g.clips.kind["idle"][1][s.foot, 0, 2] - C.P[s.fit.idx["Foot.L"], 0, 2])

    @property
    def busy(s): return s.state in ("全部脱ぐ", "全部着る", "寄る")

    @property
    def tuck(s): return s.K["w"] if s.K else {}

    def begin(s, name):
        if name == "外す": s.left = dict(pos=np.array(s.g.pos, float), yaw=float(s.g.yaw), M=None)
        s.state = {"外す": "全部脱ぐ", "留める": "全部着る"}[name]; s.t = -s.LEAD

    def step(s, D, P, dt):
        g, o = s.g, s.fit; act = s.state
        if act == "寄る": D, P = super().step(D, P, dt); act = s.state
        if act in full.ACTS:
            g.speed = 0.; T = o.seconds(act); s.t = min(s.t + dt, T + s.LEAD); t = s.t; u = float(ss5(-s.LEAD, 0, np.array([t]))[0] * (1 - ss5(T, T + s.LEAD, np.array([t]))[0])); A, B = o.pose(act, t, D, P); D = slerp(D, A, np.full(len(D), u)); P = P * (1 - u) + (B + [0, 0, s.lift]) * u; off = act == "全部脱ぐ"
            if t < 0: s.K = None if off else s.rest("bodice_on", -t / s.LEAD)
            elif t > T: s.K = s.rest("bodice_off", (t - T) / s.LEAD) if off else None
            else: s.K = o.look(act, t)
            if t >= T + s.LEAD: s.state = "脱" if off else "着"; s.left = s.left if off else None; g.happen("undress" if off else "dress")
        elif act in ("脱", "寄る"): s.K = o.look(None, 0.)
        else: s.K = None
        return D, P

    def rest(s, c, k): K = s.fit.look(None, 0.); K["loose"] = K["loose"][:2] + [(c, float(k))]; return K

    def draw(s, root, w, tolerance):
        R, o = s.g.st.R, s.fit
        if s.K is None:
            if o.on: o.clear(R)
            return
        M = scene.place(root, s.lift)
        if s.state == "全部脱ぐ" or s.left["M"] is None: s.left["M"] = M
        z = {k: float(np.ravel(v)[0]) for k, v in s.g.st.base.drive(s.g.D).items()}
        for k, v in w.items(): z[k] = z.get(k, 0.) + v
        o.draw(R, s.K, M, z, tolerance, floor=s.left["M"])

    def reset(s): super().reset(); s.K = None
