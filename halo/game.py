# Copyright (c) 2026 Lida
"""遊びの決まり。project.json の "game" に、集める物・相手・目当ての場所・時間を書く。描画も操作も知らないので、画面なしで試せる。

    "game": {"title": "花あつめ", "time": 60, "life": 3, "start": [0, 0],
             "goal": {"collect": 8, "reach": [0, 12]},
             "items": [{"kind": "gem", "count": 8, "radius": [3, 14]}, {"kind": "heart", "at": [[4, 2]]}],
             "foes": [{"kind": "slime", "count": 3, "radius": [6, 14]}]}

勝ち：goal に書いたことを全部満たす（collect 集めた数、defeat 倒した数、survive 逃げ切る秒、reach 着く場所。reach は、ほかを満たすと現れる）
負け：体力が 0、または time が切れる。slime は上から踏むと倒せる。ghost は倒せない"""
import math
from collections import Counter
from .ga.story import available
import numpy as np
from .core.geom import *
from .spec import SpecError
from .game_spec import (GAME, GOAL, PLACE, ITEM, FOE, COLORS, TOP, PORTAL, TALK,
                        _xy, _spread, _check_portals, _check_talks, check)

BODY, FEAR = .20, 1.6   # 人物の半径 m、触れた後に無敵の秒


def ground_map(world, start, reach=40., cell=.25, pad=BODY + .04):
    """start から歩いて行ける所の地図。→ (x, y) がその中かを返す関数"""
    from scipy.ndimage import label
    n = int(reach / cell); S = np.asarray(start, float); g = (np.arange(-n, n + 1)) * cell; X, Y = np.meshgrid(S[0] + g, S[1] + g, indexing="ij"); free = np.ones(X.shape, bool)
    # 動く扉で通路が永久に閉じないよう、連結判定は固定物だけで行う。
    contacts = getattr(world, "contacts", None)
    circles = world.space.c if hasattr(world, "space") else ()
    if contacts: circles = circles[~contacts.moving]
    # 各障害物円の bbox 範囲のみ hypot を評価（全格子走査と同値・ビット一致）
    for x, y, r in circles:
        rad = r + pad
        i0 = max(0, int(math.floor((x - rad - S[0]) / cell)) + n)
        i1 = min(2 * n, int(math.ceil((x + rad - S[0]) / cell)) + n)
        j0 = max(0, int(math.floor((y - rad - S[1]) / cell)) + n)
        j1 = min(2 * n, int(math.ceil((y + rad - S[1]) / cell)) + n)
        if i0 <= i1 and j0 <= j1:
            free[i0:i1 + 1, j0:j1 + 1] &= np.hypot(X[i0:i1 + 1, j0:j1 + 1] - x, Y[i0:i1 + 1, j0:j1 + 1] - y) > rad
    for l in getattr(world, "lakes", ()) if world is not None else (): free &= np.asarray(l.q(X.ravel(), Y.ravel())).reshape(X.shape) > 1.02
    free[n, n] = True; ok = label(free)[0]; ok = ok == ok[n, n]
    def inside(x, y, *, fixed=False):
        i, j = int(round((x - S[0]) / cell)) + n, int(round((y - S[1]) / cell)) + n
        return (0 <= i <= 2*n and 0 <= j <= 2*n and bool(ok[i, j])
                and (fixed or not contacts or contacts.clear(x, y, pad, 1.7)))
    def near(p): d = np.where(ok, np.hypot(X - p[0], Y - p[1]), 1e9); i = np.unravel_index(d.argmin(), d.shape); return f"[{X[i]:.1f}, {Y[i]:.1f}]"
    inside.near = near; return inside


class Rules:
    """遊びの状態。step() に人物の場所を渡して進める。起きたことは step の戻り値（["get", "hurt", "stomp", "win", "lose", "portal", "talk", "notice"] のうち）"""
    def __init__(s, g, world=None):
        s.contacts = getattr(world, "contacts", None)
        if s.contacts: s.contacts.seek(0.)
        extra_pts = [np.hypot(*p["at"]) for p in list(g.get("portals", ())) + list(g.get("talks", ()))]
        s.g, s.world = g, world; s.solid = world.space.c if world is not None and hasattr(world, "space") else np.zeros((0, 3)); far = max([30.] + [np.hypot(*q["around"]) + q["radius"][1] for q in g["items"] + g["foes"]] + [np.hypot(*p) for q in g["items"] + g["foes"] for p in q["at"] or ()] + [np.hypot(*g["goal"].get("reach", [0, 0]))] + extra_pts) + np.hypot(*g["start"]) + 6
        s.open = ground_map(world, g["start"], min(far, 120.)); rng = np.random.default_rng([g["seed"], 77]); s.rng = rng; used = [np.array(g["start"])]; s.items, s.foes = [], []
        if "reach" in g["goal"] and not s.open(*g["goal"]["reach"], fixed=True): raise SpecError(f"game.goal.reach: 始まりの場所から歩いて行けません。物の中か、水の中です。いちばん近い行ける所は {s.open.near(g['goal']['reach'])}")
        for k, out in (("items", s.items), ("foes", s.foes)):
            for n, q in enumerate(g[k]):
                for i in range(q["count"]):
                    if q["at"]:
                        p = np.array(q["at"][i])
                        if not s.open(*p): raise SpecError(f"game.{k}[{n}].at[{i}]: 始まりの場所から歩いて行けません。物の中か、水の中です。いちばん近い行ける所は {s.open.near(p)}")
                    else:
                        for gap in [2.] * 60 + [1.2] * 60 + [.5] * 120 + [0.] * 200:
                            a = rng.uniform(0, 2 * math.pi); r = math.sqrt(rng.uniform(q["radius"][0] ** 2, q["radius"][1] ** 2)); p = np.array(q["around"]) + r * np.array([math.cos(a), math.sin(a)]); away = 3.5 if k == "foes" else 1.
                            if s.open(*p) and np.hypot(*(p - used[0])) > min(away, q["radius"][1] * .5) and min(np.hypot(*(p - u)) for u in used) > gap: break
                        else: raise SpecError(f"game.{k}[{n}]: 置ける場所が見つかりません。radius を広げるか count を減らしてください")
                    used.append(p); c = dict(kind=q["kind"], p=p, size=q["size"], color=q["color"] or COLORS[q["kind"]], on=True, phase=float(rng.uniform(0, 6.28)))
                    out.append(c if k == "items" else c | dict(home=p.copy(), speed=q["speed"], sight=q["sight"], yaw=float(rng.uniform(-180, 180)), chase=False, to=p.copy(), rest=float(rng.uniform(0, 2)), hop=float(rng.uniform(0, 1)), flat=0.))
        s.variables, s.visits = {}, Counter()
        s.scene_state = {}
        s.portals, s.talks = [], []
        for n, q in enumerate(g.get("portals", ())):
            if not s.open(*q["at"]): raise SpecError(f"game.portals[{n}].at: 始まりの場所から歩いて行けません。いちばん近い行ける所は {s.open.near(q['at'])}")
            s.portals.append(dict(q, p=np.array(q["at"], float), on=True, cooldown=0.))
        for n, q in enumerate(g.get("talks", ())):
            if not s.open(*q["at"]): raise SpecError(f"game.talks[{n}].at: 始まりの場所から歩いて行けません。いちばん近い行ける所は {s.open.near(q['at'])}")
            s.talks.append(dict(q, p=np.array(q["at"], float), on=True, cooldown=0.))
        s.time, s.life, s.got, s.beaten, s.safe, s.state, s.push = 0., g["life"], 0, 0, 0., "play", np.zeros(2); s.need = int(sum(q["count"] for q in g["items"] if q["kind"] != "heart"))
        s.why, s.next_stage, s.active_talk, s.notice, s.talk_log = "", None, None, None, []

    def show_notice(s, text, duration=2.5, speaker=""):
        """短い通知テキストを設定する"""
        if text: s.notice = dict(text=str(text), left=float(duration), speaker=str(speaker))

    def talk_text(s):
        """現在表示中の会話または通知テキストを返す。無ければ None"""
        if s.active_talk is not None:
            t = s.active_talk
            return dict(kind="talk", id=t["id"], speaker=t["speaker"], text=t["lines"][t["index"]], page=t["index"] + 1, pages=len(t["lines"]))
        if s.notice is not None:
            return dict(kind="notice", id=None, speaker=s.notice["speaker"], text=s.notice["text"], page=1, pages=1)
        return None

    def options(s):
        t = s.active_talk
        if t and t["index"] == len(t["lines"]) - 1:
            return next((q.get("choices") for q in s.talks if q["id"] == t["id"]), None)

    def choose(s, choice):
        options = s.options()
        if not options or type(choice) is not int or choice not in (0, 1):
            raise ValueError("invalid conversation choice")
        s.variables.update(options[choice]["set"])
        s.active_talk = None
        return ("choice_a", "choice_b")[choice]

    def advance_talk(s):
        """表示中の会話を次の行へ送る。最後なら閉じる。戻り値：続いたか"""
        if s.active_talk is None: return False
        t = s.active_talk
        if t["index"] + 1 < len(t["lines"]):
            t["index"] += 1; t["left"] = t["duration"]; return True
        s.active_talk = None; return False

    def clear_transition(s):
        """ステージ切り替え要求を確認済みにして play 状態へ戻す"""
        req = s.next_stage; s.next_stage = None
        if s.state == "portal": s.state = "play"
        return req

    @property
    def left(s): return max(0., s.g["time"] - s.time) if s.g["time"] else None
    def done(s):
        """reach のほかを満たしたか"""
        g = s.g["goal"]; return s.got >= g.get("collect", 0) and s.beaten >= g.get("defeat", 0) and s.time >= g.get("survive", 0)

    def block(s, p, r):
        if s.contacts: return s.contacts.push(p, r, .46*r/.22)
        for _ in range(2):
            if not len(s.solid): break
            d = p - s.solid[:, :2]; q = np.hypot(*d.T)
            for k in np.flatnonzero(q < s.solid[:, 2] + r): p = s.solid[k, :2] + d[k] / max(q[k], 1e-6) * (s.solid[k, 2] + r)
        return p

    def step(s, pos, dt, falling=False, interact=False, *, elapsed=None, choice=None):
        """pos: 人物の場所 (x,y)、falling: 跳んで下りている間、interact: 調べる操作。戻り値：起きたこと"""
        ev = []; pos = np.asarray(pos, float); s.push = s.push * math.exp(-dt * 7)
        for q in s.talks:
            if q["cooldown"] > 0: q["cooldown"] = max(0., q["cooldown"] - dt)
        for q in s.portals:
            if q["cooldown"] > 0: q["cooldown"] = max(0., q["cooldown"] - dt)
        if s.notice is not None:
            s.notice["left"] -= dt
            if s.notice["left"] <= 0: s.notice = None
        opened = False
        opts = s.options()
        if opts:
            if choice is not None and s.state == "play":
                ev.append(s.choose(choice))
                opened = True
        elif s.active_talk is not None:
            s.active_talk["left"] -= dt
            if interact or s.active_talk["left"] <= 0:
                if s.advance_talk(): ev.append("talk"); opened = True
        if s.state != "play": return ev
        # 固定刻みの制御からは場面内の時刻を渡す。旧作品は既存の加算順を維持。
        s.time = s.time + dt if elapsed is None else elapsed
        s.safe = max(0., s.safe - dt)
        if s.contacts: s.contacts.seek(s.time)
        for i in s.items:
            if i["on"] and np.hypot(*(i["p"] - pos)) < BODY + .30 * max(1., i["size"]):
                if i["kind"] == "heart":
                    if s.life >= s.g["life"]: continue
                    s.life += 1
                else: s.got += 1
                i["on"] = False; ev.append("get")
        for f in s.foes:
            if not f["on"]: f["flat"] = min(1., f["flat"] + dt / .5); continue
            d = pos - f["p"]; r = float(np.hypot(*d)); f["chase"] = f["sight"] > 0 and r < f["sight"] * (1.5 if f["chase"] else 1.) and s.safe <= .4
            if f["chase"]: to, v = pos, f["speed"]
            else:   # 持ち場のまわりをうろつく
                f["rest"] -= dt
                if f["rest"] <= 0: a = s.rng.uniform(0, 6.283); q = f["home"] + s.rng.uniform(.5, 2.5) * np.array([math.cos(a), math.sin(a)]); f["to"] = q if s.open(*q) else f["home"]; f["rest"] = float(s.rng.uniform(1.5, 4.))
                to, v = f["to"], .45 * f["speed"]
            w = to - f["p"]; n = float(np.hypot(*w)); moving = n > .08; f["hop"] = (f["hop"] + dt * (1.8 if f["chase"] else 1.1)) % 1 if moving or f["hop"] > .02 else 0.
            previous = f["p"]
            if moving:
                yaw = math.degrees(math.atan2(w[0], -w[1])); f["yaw"] += ((yaw - f["yaw"] + 180) % 360 - 180) * (1 - math.exp(-dt * 6)); go = v * (1.6 * math.sin(math.pi * f["hop"]) if f["kind"] == "slime" else 1.); p = f["p"] + w / n * min(go * dt, n)
                if f["kind"] == "slime" and not s.contacts: p = s.block(p, .22 * f["size"])
                f["p"] = p
            for o in s.foes:   # 重ならないように離れる
                if o is not f and o["on"]:
                    e = f["p"] - o["p"]; m = float(np.hypot(*e)); k = .30 * (f["size"] + o["size"])
                    if 1e-6 < m < k: f["p"] = f["p"] + e / m * (k - m) * min(1., dt * 6)
            if s.contacts and f["kind"] == "slime":  # 静止中も押される。ghost は通過する。
                size = f["size"]
                f["p"] = s.contacts.move(previous, f["p"], .22*size, .46*size, s.time-dt, s.time,
                                         .13*math.sin(math.pi*f["hop"])*size, track_floor=False)
            touch = BODY + .27 * f["size"]; r = float(np.hypot(*(pos - f["p"])))
            if r < touch + (.16 if falling and f["kind"] == "slime" else 0):
                if falling and f["kind"] == "slime": f["on"] = False; f["flat"] = 0.; s.beaten += 1; ev.append("stomp")
                elif s.safe <= 0: s.life -= 1; s.safe = FEAR; s.push = (pos - f["p"]) / max(r, 1e-6) * 4.5; ev.append("hurt")
        if s.life <= 0: s.state = "lose"; s.why = "体力がなくなりました"; ev.append("lose")
        elif s.done() and ("reach" not in s.g["goal"] or np.hypot(*(pos - s.g["goal"]["reach"])) < .9): s.state = "win"; ev.append("win")
        elif s.g["time"] and s.time >= s.g["time"]: s.state = "lose"; s.why = "時間切れです"; ev.append("lose")
        if s.state == "play":
            for q in s.portals:
                # 壊れた移動先を毎刻み読み直さない。いったん離れれば再試行できる。
                if q.get("retry_outside"):
                    if np.hypot(*(q["p"] - pos)) < BODY + q["radius"]: continue
                    del q["retry_outside"]
                if not q["on"] or q["cooldown"] > 0 or (q["require_done"] and not s.done()): continue
                if np.hypot(*(q["p"] - pos)) < BODY + q["radius"]:
                    if q["once"]: q["on"] = False
                    else: q["cooldown"] = 2.0
                    s.next_stage = dict(target=q["target"], spawn=q["spawn"], label=q["label"], at=list(q["at"]))
                    if q["label"]: s.show_notice(q["label"], 2.5)
                    if q["target"]: s.state = "portal"
                    ev.append("portal")
                    if s.state == "portal": return ev
            for q in s.talks:
                if not q["on"] or q["cooldown"] > 0 or (q["require_done"] and not s.done()): continue
                if np.hypot(*(q["p"] - pos)) >= BODY + q["radius"]: continue
                if not (q["auto"] or interact): continue
                if not available(q, s.variables, s.visits): continue
                if q["kind"] == "notice":
                    s.visits[q["id"]] += 1
                    s.show_notice(q["lines"][0], q["duration"], q["speaker"]); s.talk_log.append(q["id"])
                    if q["once"]: q["on"] = False
                    else: q["cooldown"] = q["duration"] + 2.0
                    ev.append("notice")
                elif s.active_talk is None and not opened:
                    s.visits[q["id"]] += 1
                    s.active_talk = dict(id=q["id"], speaker=q["speaker"], lines=list(q["lines"]), index=0, left=q["duration"], duration=q["duration"]); s.talk_log.append(q["id"])
                    if q["once"]: q["on"] = False
                    else: q["cooldown"] = q["duration"] * len(q["lines"]) + 2.0
                    ev.append("talk"); opened = True; break
        return ev

    def lines(s):
        """画面の左上に出す文字"""
        g = s.g["goal"]; o = []
        if "collect" in g: o.append(f"あつめた {min(s.got, int(g['collect']))} / {int(g['collect'])}")
        if "defeat" in g: o.append(f"たおした {min(s.beaten, int(g['defeat']))} / {int(g['defeat'])}")
        if "survive" in g: o.append(f"にげきるまで {max(0, math.ceil(g['survive'] - s.time))}")
        if "reach" in g and s.done() and s.state == "play": o.append("光の柱へ")
        return o


# ------------------------------------------------------------ 形
def _ball(k):
    from .world.mesh import ico
    V, T = ico(k); return V.copy(), T.copy()


def item_shape(kind):
    """(点, 三角, 明るさ)。中心が原点、高さおよそ 0.3 m"""
    if kind == "gem":
        a = np.arange(8) * math.pi / 4; R = np.c_[np.cos(a), np.sin(a)]; V = np.r_[np.c_[R * .13, np.full(8, .05)], np.c_[R * .075, np.full(8, .11)], [[0, 0, .11], [0, 0, -.17]]]; T = [t for i in range(8) for j in [(i + 1) % 8] for t in ((i, j, 8 + j), (i, 8 + j, 8 + i), (8 + i, 8 + j, 16), (j, i, 17))]
    elif kind == "star": a = np.arange(10) * math.pi / 5 + math.pi / 2; r = np.where(np.arange(10) % 2 == 0, .17, .08); V = np.r_[np.c_[np.cos(a) * r, 0 * a, np.sin(a) * r], [[0, -.055, 0], [0, .055, 0]]]; T = [t for i in range(10) for j in [(i + 1) % 10] for t in ((i, j, 10), (j, i, 11))]
    elif kind == "flower":
        V, T = [], []
        for i in range(5):
            b, t = _ball(1); a = i * 2 * math.pi / 5 + math.pi / 2; V.append(b * [.075, .035, .075] + [math.cos(a) * .095, 0, math.sin(a) * .095]); T.append(t + 42 * i)
        b, t = _ball(1); V.append(b * [.05, .05, .05]); T.append(t + 210); V, T = np.concatenate(V), np.concatenate(T)
    else: a = np.linspace(0, 2 * math.pi, 24, endpoint=False); x, z = 16 * np.sin(a) ** 3, 13 * np.cos(a) - 5 * np.cos(2 * a) - 2 * np.cos(3 * a) - np.cos(4 * a); V = np.r_[np.c_[x, 0 * a, z] * .0095, [[0, -.075, .02], [0, .075, .02]]]; T = [t for i in range(24) for j in [(i + 1) % 24] for t in ((i, j, 24), (j, i, 25))]
    V, T = np.asarray(V, float), np.asarray(T, int); T = outward(V, T) if kind != "flower" else T; n = unit(np.cross(V[T[:, 1]] - V[T[:, 0]], V[T[:, 2]] - V[T[:, 0]])); return V[T].reshape(-1, 3), np.arange(3 * len(T)).reshape(-1, 3), np.repeat(.78 + .34 * np.clip(n @ unit(np.array([.3, -.5, .8])), 0, 1), 3)


def foe_shape(kind):
    """(点, 三角, 色の種類 0=体 1=白目 2=瞳, 裾か)。足元が原点、正面 −Y、高さおよそ 0.42 m"""
    V, T = _ball(3); z = V[:, 2]
    if kind == "slime": V = V * [.27, .27, .23]; V[:, 2] = np.where(z < 0, V[:, 2] * .72, V[:, 2] * (1 + .30 * z ** 3)) + .165; V[:, :2] *= (1 + .16 * np.clip(-z, 0, 1))[:, None]
    else: a = np.arctan2(V[:, 1], V[:, 0]); low = np.clip(-z, 0, 1); V = V * [.22, .22, .27]; V[:, :2] *= (1 + .55 * low * (1 - low))[:, None]; V[:, 2] = np.where(z < 0, -.18 * low * (1 + .45 * np.sin(a * 5)), V[:, 2]) + .42
    P, F, K = [V], [T], [np.zeros(len(V), int)]; o = len(V); e = .235 if kind == "slime" else .50
    for sg in (1, -1):
        for r, k, y in ((.052, 1, .0), (.030, 2, .026)): b, t = _ball(2); Q = b * [r * .85, r * .45, r * 1.15]; x = sg * .092; q = V[np.argmin(np.hypot(V[:, 0] - x, V[:, 2] - e) + (V[:, 1] > 0) * 9)]; P.append(Q + [x, q[1] + .006 - y, e + (.004 if k == 2 else 0)]); F.append(t + o); K.append(np.full(len(b), k)); o += len(b)
    return np.concatenate(P), np.concatenate(F), np.concatenate(K)


class Cast:
    """遊びの物を描く部品。毎コマ、場所と形を点に書き込む"""
    def __init__(s, rules, stage):
        s.r, s.st = rules, stage; s.parts = {}; w = stage.world; t = np.asarray(w.tint, float) if w else np.ones(3); s.mat = dict(items=Material("game.item", (1, 1, 1), "cloth", vcol=True, emit=.35, rim=.5, gloss=.5, ink=.7, rough=.25), foes=Material("game.foe", (1, 1, 1), "cloth", vcol=True, rim=.45, gloss=.35, ink=.9, rough=.35), goal=Material("game.goal", tuple(lin("#fff2b0")), "flat", emit=.9, alpha=.38, ink=0., shadow=False)); s.dark = 1 - (1 - t) * .6
        for k, L, f in (("items", rules.items, item_shape), ("foes", rules.foes, foe_shape)):
            if not L: continue
            V, T, col, o = [], [], [], 0; s.__dict__[k] = []
            for q in L:
                v, tr, tone = f(q["kind"]); c = lin(q["color"]); a = c * np.asarray(tone)[:, None] if k == "items" else np.where((tone == 0)[:, None], c * (.82 + .30 * np.clip(v[:, 2:] / .4, 0, 1)), np.where((tone == 1)[:, None], .92, lin("#2a2140"))); s.__dict__[k].append((slice(o, o + len(v)), v * q["size"], normals(v, np.asarray(tr), np.arange(len(v))))); V.append(v); T.append(tr + o); col.append(a * s.dark); o += len(v)
            weld_ = np.arange(o); s.parts[k] = Part(f"game.{k}", np.concatenate(V), np.concatenate(T), [s.mat[k]], col=np.concatenate(col), weld=weld_)
        if "reach" in rules.g["goal"]: a = np.linspace(0, 2 * math.pi, 28, endpoint=False); c = np.c_[np.cos(a), np.sin(a)] * .75; i = np.arange(28); j = (i + 1) % 28; V = np.r_[np.c_[c, 0 * a], np.c_[c, 0 * a + 6]]; s.parts["goal"] = Part("game.goal", V, np.r_[np.c_[i, j, 28 + j], np.c_[i, 28 + j, 28 + i]], [s.mat["goal"]])
        if rules.portals:
            s.mat["portal"] = Material("game.portal", tuple(lin(rules.portals[0]["color"])), "flat", emit=.85, alpha=.38, ink=0., shadow=False)
            a = np.linspace(0, 2 * math.pi, 24, endpoint=False); c = np.c_[np.cos(a), np.sin(a)]; i = np.arange(24); j = (i + 1) % 24
            v0 = np.r_[np.c_[c, 0 * a], np.c_[c, 0 * a + 2.4]]; t0 = np.r_[np.c_[i, j, 24 + j], np.c_[i, 24 + j, 24 + i]]
            s._portal_shape = (v0, t0)
            s.parts["portal"] = Part("game.portal", np.tile(v0, (len(rules.portals), 1)), np.concatenate([t0 + k * len(v0) for k in range(len(rules.portals))]), [s.mat["portal"]])
        if rules.talks:
            s.mat["talk"] = Material("game.talk", tuple(lin(rules.talks[0]["color"])), "flat", emit=.7, rim=.4, ink=.5, shadow=False)
            v0, t0, _ = item_shape("gem"); s._talk_shape = (v0 * .9, t0)
            s.parts["talk"] = Part("game.talk", np.tile(v0, (len(rules.talks), 1)), np.concatenate([t0 + k * len(v0) for k in range(len(rules.talks))]), [s.mat["talk"]])
    def draw(s, R, t):
        h=s.st.height
        L=s.r.items+s.r.foes
        gone=np.array([0,0,-500.])
        z={}
        if L:
            X=np.array([q["p"] for q in L]).reshape(-1,2)
            heights=np.zeros(len(L)) if s.st.world is None else np.broadcast_to(s.st.world.height(*X.T),(len(L),))
            z={id(q):float(v) for q,v in zip(L,heights)}
        for k in ("items", "foes"):
            if k not in s.parts: continue
            p = s.parts[k]; V, N = np.empty_like(p.V), np.empty_like(p.V)
            for q, (sl, v, n0) in zip(s.r.__dict__[k], s.__dict__[k]):
                if k == "items":
                    if not q["on"]: V[sl], N[sl] = gone, n0; continue
                    a = t * 1.9 + q["phase"]; c, d = math.cos(a), math.sin(a); M = np.array([[c, -d, 0], [d, c, 0], [0, 0, 1.]]); V[sl] = v @ M.T + [*q["p"], z[id(q)] + .42 + .06 * math.sin(t * 2.4 + q["phase"])]; N[sl] = n0 @ M.T; continue
                if not q["on"] and q["flat"] >= 1: V[sl], N[sl] = gone, n0; continue
                a = math.radians(q["yaw"]); c, d = math.cos(a), math.sin(a); M = np.array([[c, -d, 0], [d, c, 0], [0, 0, 1.]]); up = 0.; sz = 1.
                if not q["on"]: f = q["flat"]; sz = max(.12, 1 - 6 * f) * (1 - f) + .02   # 踏まれてつぶれ、消える
                elif q["kind"] == "slime": x = math.sin(math.pi * q["hop"]); up = .13 * x * q["size"]; sz = 1 + .16 * x - .16 * math.exp(-((min(q["hop"], 1 - q["hop"])) / .10) ** 2) + .02 * math.sin(t * 3 + q["phase"])
                else: up = .05 * math.sin(t * 2.1 + q["phase"])
                w = 1 / math.sqrt(max(sz, .15)) if q["on"] else 1.45 - .45 * q["flat"]; V[sl] = (v * [w, w, sz]) @ M.T + [*q["p"], z[id(q)] + up]; N[sl] = unit(n0 / [w, w, sz]) @ M.T
            if p.name not in R.mesh: R.add(p, V=V)
            i, a = R.mesh[p.name]; a["p"] = V; a["n"] = a["sn"] = N; R.d.hr_update(i, ptr(a))   # 向きは元の物を回すだけ（毎コマ面から計算し直すと重い）
        if "goal" in s.parts:
            p=s.parts["goal"]
            g=s.r.g["goal"]["reach"]
            if s.r.done() and s.r.state=="play":
                ground=getattr(s.st.world,"ground",None)
                stable=ground is not None and not (getattr(ground,"deformation",None) or getattr(ground,"cuts",None))
                key=(id(ground),id(getattr(ground,"tri",None)),tuple(g))
                if not stable or getattr(s,"_goal_key",None)!=key:
                    s._goal_height=h(*g)
                    s._goal_key=key if stable else None
                k=1+.05*math.sin(t*3)
                R.add(p,V=p.V*[k,k,1]+[*g,s._goal_height])
            else:R.add(p,V=p.V*0+gone)
        if "portal" in s.parts:
            p = s.parts["portal"]; v0, _ = s._portal_shape; n0 = len(v0); V = np.empty_like(p.V)
            for idx, q in enumerate(s.r.portals):
                sl = slice(idx * n0, (idx + 1) * n0)
                if q["on"] and (not q["require_done"] or s.r.done()) and s.r.state == "play":
                    k = q["radius"] * (.85 + .05 * math.sin(t * 3.5 + idx)); V[sl] = v0 * [k, k, 1] + [*q["p"], h(*q["p"])]
                else: V[sl] = gone
            R.add(p, V=V, recalc_normals=False, skip_weld=True)
        if "talk" in s.parts:
            p = s.parts["talk"]; v0, _ = s._talk_shape; n0 = len(v0); V = np.empty_like(p.V)
            for idx, q in enumerate(s.r.talks):
                sl = slice(idx * n0, (idx + 1) * n0)
                if not q["on"] or (q["require_done"] and not s.r.done()) or not available(q, s.r.variables, s.r.visits): V[sl] = gone; continue
                a = t * 1.5 + idx; c, d = math.cos(a), math.sin(a); M = np.array([[c, -d, 0], [d, c, 0], [0, 0, 1.]]); V[sl] = v0 @ M.T + [*q["p"], h(*q["p"]) + 1.15 + .08 * math.sin(t * 2.8 + idx)]
            R.add(p, V=V, recalc_normals=False, skip_weld=True)


def hud(r, size, hint=True):
    """画面に重ねる絵 (h,w,4)。体力・集めた数・時間・勝ち負け・会話・遷移（HALO CELESTIAL OBSIDIAN）"""
    from PIL import Image, ImageDraw
    from .film.video import font
    w, h = size; u = h / 720; im = Image.new("RGBA", (w, h), (0, 0, 0, 0)); d = ImageDraw.Draw(im); m = int(24 * u)
    obs_dark = (10, 12, 18, 240)
    gold = (226, 184, 107, 255)
    gold_hi = (242, 206, 136, 255)
    gold_deep = (143, 112, 53, 220)
    crystal = (143, 184, 248, 245)
    crystal_hi = (198, 220, 255, 255)
    ink = (237, 240, 245, 255)
    def text(x, y, t, k, fill=ink, mid=None):
        f = font(max(10, int(k * u))); b = d.textbbox((0, 0), t, font=f, stroke_width=0); x = x - (b[2] - b[0]) * (0 if mid is None else mid)
        d.text((x, y), t, font=f, fill=fill, stroke_width=max(1, int(k * u * .11)), stroke_fill=obs_dark)
        return b[3]
    def corner_reticle(x0, y0, x1, y1, s, col_a, col_b, lw):
        d.line([(x0, y0 + s), (x0, y0), (x0 + s, y0)], fill=col_a, width=lw)
        d.line([(x1 - s, y0), (x1, y0), (x1, y0 + s)], fill=col_b, width=lw)
        d.line([(x0, y1 - s), (x0, y1), (x0 + s, y1)], fill=col_b, width=lw)
        d.line([(x1 - s, y1), (x1, y1), (x1, y1 - s)], fill=col_a, width=lw)
    a = np.linspace(0, 2 * math.pi, 40); X, Y = 16 * np.sin(a) ** 3, -(13 * np.cos(a) - 5 * np.cos(2 * a) - 2 * np.cos(3 * a) - np.cos(4 * a))
    for i in range(r.g["life"]):
        q = [(m + (15 + 36 * i) * u + x * .85 * u, m + 14 * u + y * .85 * u) for x, y in zip(X, Y)]
        d.polygon(q, fill=(235, 96, 126, 255) if i < r.life else (38, 42, 56, 175))
        d.line(q + [q[0]], fill=gold_deep if i < r.life else (66, 74, 92, 180), width=max(1, int(2.2 * u)))
    y = m + 40 * u
    for t in r.lines(): text(m, y, t, 26, ink); y += 36 * u
    if r.left is not None:
        n = math.ceil(r.left)
        text(w - m, m - 6 * u, f"{n // 60}:{n % 60:02d}", 40, (242, 198, 108, 255) if n <= 10 else ink, 1)
    msg = r.talk_text()
    if r.g["title"] and r.time < 2.5 and r.state == "play" and msg is None:
        text(w / 2, h * .76, r.g["title"], 54, gold_hi, mid=.5)
    if msg is not None and r.state == "play":
        if msg["kind"] == "talk":
            x0, y0, x1, y1 = int(w * .14), int(h * .72), int(w * .86), int(h * .92)
            lw = max(1, int(2 * u))
            d.rounded_rectangle([x0, y0, x1, y1], radius=int(6 * u), fill=(14, 16, 22, 224), outline=gold_deep, width=max(1, int(1.5 * u)))
            # 上部1pxプラチナ/蒼晶リム光と四隅L字アクセント
            d.line([(x0 + int(10 * u), y0 + lw), (x1 - int(10 * u), y0 + lw)], fill=(184, 208, 245, 190), width=max(1, int(1.2 * u)))
            corner_reticle(x0 - 1, y0 - 1, x1 + 1, y1 + 1, int(16 * u), gold, crystal, lw)
            ty = y0 + int(16 * u)
            if msg["speaker"]:
                sx = x0 + int(24 * u)
                cy = ty + int(12 * u); rr = int(5 * u)
                d.polygon([(sx + rr, cy - rr), (sx + 2 * rr, cy), (sx + rr, cy + rr), (sx, cy)], fill=crystal, outline=crystal_hi)
                text(sx + int(18 * u), ty, msg["speaker"], 24, gold)
                ty += int(32 * u)
            text(x0 + int(24 * u), ty, msg["text"], 28, ink)
            opts = r.options()
            if opts:
                for j, opt in enumerate(opts):
                    text(x0 + int(24*u) + j*(x1-x0)//2, y1-int(42*u),
                         ("[B] ", "[N] ")[j] + opt["text"], 22, gold_hi)
            elif msg["pages"] > 1:
                text(x1 - int(22 * u), y1 - int(32 * u), f"{msg['page']}/{msg['pages']}", 18, crystal_hi, 1)
        else:
            text(w / 2, h * .80, msg["text"], 32, gold_hi, .5)
    if r.state == "portal":
        y0, y1 = int(h * .35), int(h * .60); lw = max(1, int(2 * u))
        d.rectangle([0, y0, w, y1], fill=(12, 16, 24, 208))
        d.line([(0, y0), (w, y0)], fill=crystal, width=lw)
        d.line([(0, y1), (w, y1)], fill=gold_deep, width=lw)
        lbl = (r.next_stage or {}).get("label") or "次のエリアへ"
        text(w / 2, h * .39, lbl, 58, crystal_hi, .5)
        tgt = (r.next_stage or {}).get("target")
        if tgt: text(w / 2, h * .50, tgt, 26, gold_hi, mid=.5)
        if hint: text(w / 2, h * .55, "Enter でもう一度", 22, ink, mid=.5)
    elif r.state != "play":
        y0, y1 = int(h * .33), int(h * .62); lw = max(1, int(2 * u))
        win = r.state == "win"
        d.rectangle([0, y0, w, y1], fill=(12, 14, 20, 208))
        edge = gold if win else crystal
        d.line([(0, y0), (w, y0)], fill=edge, width=lw)
        d.line([(0, y1), (w, y1)], fill=edge, width=lw)
        text(w / 2, h * .36, "クリア！" if win else "ざんねん…", 74, gold_hi if win else crystal_hi, .5)
        text(w / 2, h * .505, f"{r.time:.1f} 秒" if win else r.why, 28, ink, mid=.5)
        if hint: text(w / 2, h * .56, "Enter でもう一度", 24, (196, 204, 218, 255), mid=.5)
    return np.asarray(im)


def hud_key(r):
    msg = r.talk_text()
    mk = None if msg is None else (msg["kind"], msg["speaker"], msg["text"], msg["page"], msg["pages"], msg.get("id"))
    pk = None if r.next_stage is None else (r.next_stage.get("target"), r.next_stage.get("label"))
    return r.life, r.got, r.beaten, r.state, None if r.left is None else math.ceil(r.left), "survive" in r.g["goal"] and math.ceil(r.g["goal"]["survive"] - r.time), r.done(), r.time < 2.5, mk, pk
