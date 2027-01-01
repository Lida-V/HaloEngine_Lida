# Copyright (c) 2026 Lida
"""遊んでいる間に、キーを押すと素材の動きを1回する。作品のフォルダに play.actions.json を置く。

    {"actions": [{"key": "7", "motion": "SP_throw_in", "name": "スローイン"}]}

key は 7・8・9・Q・F・G・Z・X・C のどれか。motion は素材の名前（文字だけ）。name は画面と説明書に出す名前（省くと素材の名前）。
立つ・歩く・走ると同じに、読み込みのときに解いておく。体が進む動き・向きが変わる動きは、腰の道筋を場所と向きへ移すので、壁や物で止まり、終わった所からそのまま歩ける。
手や足を離れたボールは、重力・空気抵抗・跳ね返り・転がりで動き、動きが終わっても残る。人物が触れると転がる。
動きの途中で移動のキーを新しく押すと、そこで切り上げる（はじめの HOLD 秒は切り上げない）。跳んでいる間・複数人で遊ぶ間は使えない"""
import json
import math

import numpy as np

from .move import ball, clips as material
from .move.tools import Z, deg
from .physics import ball as physics
from .spec import SpecError

FILE, KEYS = "play.actions.json", "789QFGZXC"
IN, OUT, HOLD, LONG, STAY = .18, .25, .3, 15., 20.     # 混ざり始め・終わりの秒、切り上げられない秒、1本の長さの上限、止まったボールを残す秒


def load(folder):
    """→ [{"key", "motion", "name"}]。ファイルが無ければ空"""
    p = folder / FILE
    if not p.is_file(): return []
    try: q = json.loads(p.read_text("utf8"))
    except ValueError as e: raise SpecError(f"{FILE}: JSON として読めません（{e}）")
    if not isinstance(q, dict) or set(q) != {"actions"} or not isinstance(q["actions"], list): raise SpecError(f'{FILE}: {{"actions": [...]}} の形で書いてください')
    o = []
    for i, a in enumerate(q["actions"]):
        w = f"{FILE} の actions[{i}]"
        if not isinstance(a, dict) or set(a) - {"key", "motion", "name"} or not {"key", "motion"} <= set(a): raise SpecError(f"{w}: 使えるのは key, motion, name です（key と motion は必ず書く）")
        k, m, n = a["key"], a["motion"], a.get("name", a["motion"])
        if not isinstance(k, str) or len(k) != 1 or k.upper() not in KEYS: raise SpecError(f"{w}.key: {'・'.join(KEYS)} のどれかにしてください")
        if k.upper() in [x["key"] for x in o]: raise SpecError(f"{w}.key: {k.upper()} が2つあります")
        if not isinstance(m, str) or not material.path(m).is_file(): raise SpecError(f"{w}.motion: 素材がありません {m!r}")
        if material.length(material.load(m)) > LONG: raise SpecError(f"{w}.motion: {m} は {LONG:g} 秒より長い動きです")
        if not isinstance(n, str) or not n.strip() or len(n) > 24: raise SpecError(f"{w}.name: 1〜24文字で書いてください")
        o.append(dict(key=k.upper(), motion=m, name=n.strip()))
    return o


def guide(rows): return "　".join(f"{a['key']}：{a['name']}" for a in rows)


def note(folders):
    """単体アプリの説明書に足す行：動きのキーと、出典の表示。無ければ空"""
    from .move import packs
    rows = [load(f) for f in folders]; keys = dict.fromkeys(guide(r) for r in rows if r); credit = sorted({c for r in rows for a in r if (c := packs.credit(a["motion"]))})
    return "".join(f"動き　　{k}\n" for k in keys) + "".join(f"出典　　{c}\n" for c in credit)


def _spin(v, r): return np.array([-v[1], v[0], 0.]) / r      # 滑らずに転がるときの回転
def _roll(v, r, dt): w = _spin(v, r); u = float(np.linalg.norm(w)); return w / u, u * dt


def _ramp(x): x = min(max(x, 0.), 1.); return x * x * (3 - 2 * x)


class Acts:
    """解いた動きと、いま動いている物。now は None か dict(motion, t 秒, w 混ざり具合, out 切り上げ中か, gone ボールを放したか)。loose は手や足を離れたボール（physics/ball.py）"""
    def __init__(s, st, rows, fps, baked=None):
        s.rig, s.k, s.fps, s.rows, s._ball = st.rig, st.scale, fps, rows, None; s.made, s.field = {}, None; s.clear()
        if baked is not None and set(baked) == {a["motion"] for a in rows}: s.made = {n: dict(q) for n, q in baked.items()}; return
        from . import move
        for n in dict.fromkeys(a["motion"] for a in rows):
            m = move.solve(st.rig, st.base.chains, [dict(name=n, seconds=material.length(material.load(n)), motion=n)], fps, st.scale, base=st.base, do_sway=False); s.made[n] = s._own(m)

    def _own(s, m):
        """腰の道筋（場所と向き）を外へ出し、残りを「その場の姿勢」にする"""
        i = s.rig.i["Pelvis"]; f = m.D[i][:, :, 0]; f = f / np.maximum(np.linalg.norm(f[:, :2], axis=1, keepdims=True), 1e-6); a = np.unwrap(np.arctan2(f[:, 1], f[:, 0])); flat = np.linalg.norm(m.D[i][:, :2, 0], axis=1) < .35      # 寝た・逆立ちの腰は向きが決まらない
        if flat.any(): x = np.flatnonzero(~flat); a = np.interp(np.arange(len(a)), x, a[x]) if len(x) else np.zeros(len(a))
        g = np.arange(-6, 7); w = np.exp(-(g / 3.) ** 2); w /= w.sum(); a = np.convolve(np.pad(a, 6, mode="edge"), w, "valid"); a -= a[0]
        B = deg(Z, -np.degrees(a)); xy = m.P[i, :, :2].copy(); at = np.c_[xy, np.zeros(len(xy))]; rest = np.array([*s.rig.H[i][:2], 0.])
        put = lambda x: np.einsum("fij,...fj->...fi", B, x - at) + rest; q = m.balls[0]
        return dict(D=B[None] @ m.D, P=put(m.P), xy=xy, yaw=a, ball=None if q is None else dict(pos=put(q["pos"]), radius=q["radius"], free=(e := q.get("free")) and dict(f=e["f"], v=B[int(np.clip(round(e["f"]), 0, len(B) - 1))] @ e["v"])), credit=m.report.get("credits", []), ok=m.report["shots"][0]["ok"])

    def state(s): return s.made
    @property
    def on(s): return s.now is not None
    def length(s, n): return (s.made[n]["D"].shape[1] - 1) / s.fps
    def start(s, n):
        s.now = dict(motion=n, t=0., w=0., out=False, gone=False)
        if s.made[n]["ball"] is not None: s.loose, s._last, s.R = None, None, np.eye(3)      # ボールは1つ。前の動きの物は片づける
    def stop(s):
        if s.now and s.now["t"] >= HOLD: s.now["out"] = True

    def advance(s, dt):
        """dt 秒進める → (場所の進み（体から見た 前・左 m）, 向きの進み 度)。終わったら now が None になる"""
        q, u = s.now, s.made[s.now["motion"]]; T = s.length(q["motion"]); a = q["t"]; b = q["t"] = min(a + dt, T); at = lambda x, t: np.array([np.interp(t * s.fps, np.arange(len(x)), c) for c in (x.T if x.ndim > 1 else [x])])
        ya, yb = at(u["yaw"], a)[0], at(u["yaw"], b)[0]; d = at(u["xy"], b) - at(u["xy"], a); c, e = math.cos(ya), math.sin(ya)
        q["w"] = max(0., q["w"] - dt / OUT) if q["out"] else _ramp(min(b / IN, (T - b) / OUT))
        if b >= T or q["out"] and q["w"] <= 0: s.now = None
        return np.array([c * d[0] + e * d[1], -e * d[0] + c * d[1]]) * s.k, math.degrees(yb - ya)

    def blend(s, D, P):
        """立つ・歩くの姿勢へ、いまの動きを混ぜる"""
        q = s.now
        if q is None or q["w"] <= 0: return D, P
        u = s.made[q["motion"]]; n = u["D"].shape[1]; x = q["t"] * s.fps; i = min(int(x), n - 1); j = min(i + 1, n - 1); f = x - i; w = q["w"]; mix = lambda y: y[:, i] * (1 - f) + y[:, j] * f
        return D * (1 - w) + mix(u["D"]) * w, P * (1 - w) + mix(u["P"]) * w

    def _held(s, D, P, root):
        """素材の道筋にあるボール → (中心 世界, 半径)。姿勢がほぼ動きの物になっている間だけ"""
        q = s.now; b = s.made[q["motion"]]["ball"] if q and q["w"] > .6 else None
        if b is None: return None
        x = q["t"] * s.fps; n = len(b["pos"]); i = min(int(x), n - 1); at = b["pos"][i] * (1 - (x - i)) + b["pos"][min(i + 1, n - 1)] * (x - i); k = s.rig.i["Pelvis"]; M = s.rig.matrices(D, P, 0, root)[k]; return M[:, :3] @ (s.rig.H[k] + D[k, 0].T @ (at - P[k, 0])) + M[:, 3], b["radius"]

    def tick(s, g, dt):
        """1固定ステップ。素材のボールが手や足を離れたら（動きを切り上げて手放したときも）、その後は物理で飛ばす"""
        root = g.actor_transform() @ g.st.root; at = s._held(g.D, g.P, root); q = s.now; b = s.made[q["motion"]]["ball"] if q else None; walk = (g.pos - s._was) / dt if s._was is not None else np.zeros(2); s._was = g.pos.copy()
        if at is not None and not (q["gone"]):
            free = b.get("free"); a = math.radians(g.yaw); r = at[1]; v = None if s._last is None else (at[0] - s._last) / dt; ground = g.st.height(float(at[0][0]), float(at[0][1])); low = at[0][2] - ground < r + .03
            if v is not None and np.linalg.norm(v) < 40: s.R = physics.turn(*_roll(v, r, dt)) @ s.R if low and np.hypot(*v[:2]) > 1e-3 else s.R
            s._last = at[0]
            if free and q["t"] * s.fps >= free["f"]:
                u = free["v"] * s.k; v = np.array([math.sin(a) * u[0] + math.cos(a) * u[1], math.sin(a) * u[1] - math.cos(a) * u[0], u[2]]); s._let(at, v, low); q["gone"] = True
        elif s._last is not None and at is None and s.loose is None: s._let((s._last, s._size), s._speed, False)      # 切り上げた・終わったのに、まだ持っていた
        if at is not None and not (q and q["gone"]): s._size, s._speed = at[1], v if at is not None and v is not None and np.linalg.norm(v) < 40 else np.zeros(3)
        if s.loose is None: return
        if s.field is None: s.field = physics.Field.of(g.st, g._cam_tree)
        if not s.now: s.loose.push((*g.pos, g.floor_height()), walk if np.hypot(*walk) < 8 else (0, 0), .2, 1.4)
        s.loose.step(s.field, dt); s.still = s.still + dt if s.loose.rest else 0.
        if s.still > STAY or s.loose.p[2] < -200: s.loose = None

    def _let(s, at, v, low): s.loose = physics.Ball(at[0], v, _spin(v, at[1]) if low else (0, 0, 0), physics.Kind(radius=at[1]), s.R); s._last, s.still = None, 0.

    def draw(s, R, D, P, root):
        """素材のボール。手や足に触れている間は動きに付き、離れた後は物理で動く"""
        q = s.now; at = s._held(D, P, root) if not (q and q["gone"]) else None
        if at is None and s.loose is not None: at = s.loose.p, s.loose.kind.radius
        if at is None:
            if s._ball is not None: R.show(ball.NAME, False)
            return None
        if s._ball is None or s._ball[1] != at[1]: s._ball = ball.part(at[1]), at[1]
        ball.place(R, s._ball[0], (*at, s.loose.R if s.loose is not None and (q is None or q["gone"]) else s.R)); return at[0]

    # 保存（F2・F3）。動いていないときは何も足さず、前からの保存と同じ形に保つ
    @property
    def busy(s): return s.now is not None or s.loose is not None
    def pack(s): v = lambda x: None if x is None else np.asarray(x, float).tolist(); return dict(now=s.now and dict(s.now), loose=s.loose and s.loose.state(), still=float(s.still), R=v(s.R), last=v(s._last), was=v(s._was), size=s._size, speed=v(s._speed))
    def check(s, q):
        """保存の中身を確かめる → pack と同じ形。ボールの物理が無かった版の保存（動きだけ）も読む"""
        num = lambda x: type(x) in (int, float) and math.isfinite(x); vec = lambda x, *n: np.asarray(x, float).shape == n and np.isfinite(np.asarray(x, float)).all()
        if q is None: return None
        try:
            if "motion" in q: q = dict(now=q | dict(gone=False), loose=None, still=0., R=np.eye(3).tolist(), last=None, was=None, size=.11, speed=[0., 0., 0.])
            a, b = q["now"], q["loose"]; good = set(q) == {"now", "loose", "still", "R", "last", "was", "size", "speed"} and num(q["still"]) and num(q["size"]) and vec(q["R"], 3, 3) and vec(q["speed"], 3) and (q["last"] is None or vec(q["last"], 3)) and (q["was"] is None or vec(q["was"], 2))
            if a is not None: good = good and set(a) == {"motion", "t", "w", "out", "gone"} and a["motion"] in s.made and num(a["t"]) and 0 <= a["t"] <= s.length(a["motion"]) and num(a["w"]) and 0 <= a["w"] <= 1 and type(a["out"]) is type(a["gone"]) is bool
            if b is not None: good = good and set(b) == {"p", "v", "w", "R", "rest", "t", "mass", "radius"} and vec(b["R"], 3, 3) and all(vec(b[k], 3) for k in "pvw") and type(b["rest"]) is bool and num(b["t"]) and num(b["mass"]) and b["mass"] > 0 and num(b["radius"]) and b["radius"] > 0
        except (TypeError, KeyError, ValueError): good = False
        if not good: raise ValueError("保存した動きが、今の作品にありません")
        return q

    def back(s, q):
        """check を通した保存へ戻す。None なら何もしていない姿へ"""
        s.clear()
        if q is None: return
        v = lambda x: None if x is None else np.array(x, float); s.now, s.loose, s.still, s.R, s._last, s._was, s._size, s._speed = q["now"] and dict(q["now"]), q["loose"] and physics.Ball.back(q["loose"]), q["still"], v(q["R"]), v(q["last"]), v(q["was"]), q["size"], v(q["speed"])

    def clear(s): s.now = s.loose = s._last = s._was = None; s.still = 0.; s.R = np.eye(3); s._size, s._speed = .11, np.zeros(3)
