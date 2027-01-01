# Copyright (c) 2026 Lida
"""手順を、全身・手・物・相手・視線の動きにする。

体は move.daily、握りと腕は move.cup_contact、揺れは move.retake の計算をそのまま使う。ここで決めるのは
物の通り道、2人の手の受け持ち、重さで下がる肩、見る先と見る時刻、座面にかかる裾。
"""
from copy import copy, deepcopy
import numpy as np

from .. import film
from ..cli import person
from ..core.coords import skel_to_world, world_to_skel
from ..drawn import Stage
from ..film import face
from ..film.dims import strength
from ..move import cup_contact as cup, daily, retake
from ..move.tools import *
from . import cloth, grips, route

LEAD = .55              # 目が手より先に動き出す秒。家事の視線の実測 0.5〜1 秒（Land ほか 1999）の範囲
LIFT = .13              # 置いてある物を持ち上げる高さ m。袖が台の縁をかすめない高さ【仮】
SHOULDER = 3.6          # 1 kg を持ったときに肩が下がる角度 度【仮】
HOLD = .62, .20, -.30   # 運ぶあいだの握りの位置。胸の骨から、前・使う手の側・上。腕の長さに対する割合【仮】


def shots_for(movie, seconds):
    """カットの割り。全体の長さに合わせて最後のカットを伸び縮みさせる"""
    fps, out, left = movie["fps"], [], round(seconds*movie["fps"])
    rows = movie["shots"]
    for i, row in enumerate(rows):
        n = left if i == len(rows)-1 else min(left, max(1, round(row["seconds"]*fps)))
        if n < 6:
            break
        out.append((row, n))
        left -= n
    if left:
        out[-1] = out[-1][0], out[-1][1]+left
    return out


ELBOW_IN = 40.       # 台を避けるとき、ひじを体の側へ回す角度【仮】


class DailyStage(Stage):
    def __init__(self, config, folder, q, *, plan_only=True, cast=(), **more):
        q = route.validate(q)
        config = deepcopy(config)
        if "物" in q:
            name, _, slot = q["物"]["道具"].partition(":")
            item = next((v for v in config["world"]["items"] if v.get("id") == name), None)
            if item is None or item["type"] != "asset" or not slot.isdecimal() or int(slot) >= item.get("count", 1):
                raise ValueError(f"物 {q['物']['道具']} が場面にありません。asset の id と番号（bottle:0 など）で指定してください")
            pose = item.setdefault("layout", {}).setdefault(slot, {})
            if pose.get("keys"):
                raise ValueError("物に配置キーがあるため、動きを上書きできません")
            pose["keys"] = [dict(t=0, lift=pose.get("lift", 0))]
        super().__init__(person(config), folder, plan_only=plan_only, cast=cast, **more)
        from ..move import shape
        self.rig.shape = shape.measure(self.rig, self.base)      # 手順も、体を解くとき（move.solve）と同じ寸法・体重で決める
        self.q = q
        self.tool = next((o for o in self.world.tracked if "物" in q and o["key"] == q["物"]["道具"]), None)
        self.instruction = None
        self.fits = {}
        self.tuck = set()                  # 座る・立つ間、台を避けて体の前へ出す手 {(座る・立つ, 側)}。brush が決める
        self.holding = self.taker = None
        if "物" in q and "握り中心m" not in q["物"]:
            self._holds(q)
        self.said = []
        if "相手" in q and self.holding is None:
            self._stack(q)
        self.drop = cloth.seat_drop(self, route.seat_of(self, q["椅子"]["物"])["上"]) if "椅子" in q else None

    def _stack(self, q):
        """円筒を手渡すとき、2人の手が上下に重ならないよう、受け取る人の持つ高さを手の幅から上げる"""
        k = self.tool["scale"]
        side = "R" if q["利き手"] == "右" else "L", "R" if q["相手"]["手"] == "右" else "L"
        low = q["物"]["握り中心m"]
        high = q["相手"].setdefault("握り中心m", list(low))
        def reach(sd, c):
            hand, (R, off, a, _) = self.grip(sd, center=c)
            z = (grips.Fingers(hand).points(a)@R.T-off)[:, 2]
            return float(z.min()), float(z.max())
        need = reach(side[0], low)[1]-reach(side[1], high)[0]
        now = (high[2]-low[2])*k
        if need-now <= .004:                              # 指の向きが違うので、これくらいの重なりは実際には触れない
            return
        up = low[2]*k+need+.001
        top = float(np.concatenate([route.meshes(self)[n].V[a:b, 2] for n, a, b in self.tool["spans"]]).max()-self.tool["frames"][0, 3])
        if up+.030 > top:
            raise route.Unreachable(f"高さ {top*1000:.0f} mm の円筒に、2人の手（{need*1000:.0f} mm）が上下に並びません", "手首."+side[1], up+.030-top, ["高い物に替える", "取っ手のある物に替える"])
        q["相手"]["握り中心m"] = [0., 0., up/k]
        self.said.append(f"2人の手が {(need-now)*1000:.0f} mm 重なります　→ 受け取る手を {up*1000:.0f} mm の高さへ上げる")

    def _holds(self, q):
        """物の形から、渡す人と受け取る人の持ち方を決める"""
        o, k = q["物"], self.tool["scale"]
        thing = self.thing = grips.Thing(self)
        kind = o["持ち方"] = grips.decide(thing, o["持ち方"])
        main = "R" if q["利き手"] == "右" else "L"
        his = "R" if q.get("相手", {}).get("手", "右") == "右" else "L"
        if kind == "円筒":
            if "相手" in q and thing.h < .17:
                raise route.Unreachable(f"高さ {thing.h*1000:.0f} mm の円筒は、2人の手が上下に並びません（170 mm 以上）", "手首", plans=["取っ手のある物に替える", "高い物に替える"])
            o["握り半径m"], o["握り中心m"] = thing.radius/k, [0., 0., max(.055, .27*thing.h)/k]
            if "相手" in q:
                q["相手"].setdefault("握り中心m", [0., 0., (thing.h-.057)/k])
            return
        rig = self.rig                                       # 持つ所（手のひらの先寄り）から指先まで
        tip = max(float(np.linalg.norm(rig.T[rig.i["Middle3."+sd]]-rig.H[rig.i["Middle1."+sd]]))for sd in "LR")*self.scale-.006
        best, trouble = None, None
        for hold in grips.options(kind, thing, self, main, tip):
            self.holding = hold
            self.taker = grips.receive(kind, thing, hold, his, tip)
            try:
                p = route.Planner(self, q, seat_drop=.11)
                yaw = p.way
                # 立って取るなら、手の向きに合う立ち位置があり、開始位置に近い縁を選ぶ。座って取るなら、椅子の向きに近い縁
                flow = [v.partition(":")[0] for v in q["流れ"]]
                if "座る" in flow[:flow.index("取る")]:
                    cost = abs(route.turned(q["椅子"]["向き"], yaw))
                    if cost > route.WRIST+20:
                        raise route.Unreachable(f"物の持つ所が、座った体の向きから {cost:.0f} 度ずれています", "手首."+main, plans=[f"物を {route.turned(yaw, q['椅子']['向き']):+.0f} 度回して置く", "先に立って取る"])
                else:
                    p.at = route.skel(q["開始"]["m"]), q["開始"]["向き"]
                    cost = p.stance(p.grip, "物 "+self.tool["key"], None, yaw)[2][2]
                if best is None or cost < best[0]:
                    best = cost, self.holding, self.taker
            except route.Unreachable as e:
                trouble = trouble or e
        if best is None:
            raise trouble
        _, self.holding, self.taker = best

    def route(self):
        """手順。同じ場面で何度解いても同じになるよう、1回だけ組む"""
        if getattr(self, "plain", None) is not None:
            return self.plain
        if "椅子" in self.q:                  # 足の置き場で、ももの傾きと座面に当たる面が変わる。1回目の置き場で測り直す
            s = route.Planner(self, self.q, seat_drop=self.drop).seat
            self.drop = cloth.seat_drop(self, s["上"], float((s["立つ所"]-s["腰"][:2])@s["前"]))
        r = route.Planner(self, self.q, seat_drop=self.drop).plan()
        self.plain = self.steps = r
        return r

    def paced(self, r, acting, fps):
        """役・感情・疲労の「間」を入れた手順。間が無ければ元の手順のまま"""
        from ..acting import tempo
        from ..acting.scene import Actor
        pause = {}
        for name, spec in acting.items():
            if name == "主役" or name == self.q.get("相手", {}).get("名前"):
                a = Actor(self, spec, name, [dict(seconds=r.m["秒"])], fps, task=self.task(name, r, fps))
                pause |= tempo.seconds(a, r, name == "主役")
        return route.Planner(self, self.q, seat_drop=self.drop, pause=pause).plan() if pause else r

    def grip(self, side, hold=None, center=None):
        """手の形 (手, (回転, 手首から持つ所まで, 指の曲げ, すき間))。同じ物・同じ手なら1回だけ解く"""
        if center is None:
            hold = hold or self.holding
            key = hold.kind, side, hold is self.taker and hold.kind == "両手", hold.inset(side)       # 縁や側面が違っても、手から見た形は同じ。箱だけは持つ高さが違う
            if key not in self.fits:
                hand = cup.Hand(self.base, self.scale, side)
                self.fits[key] = hand, cup.fit(hand, hold.thing.radius, hold.thing.h, True) if hold.kind == "円筒" else grips.fit(hand, hold)
            return self.fits[key]
        t = self.q["物"]
        key = side, tuple(center)
        if key not in self.fits:
            hand = cup.Hand(self.base, self.scale, side)
            s = self.tool["scale"]
            self.fits[key] = hand, cup.fit(hand, t["握り半径m"]*s, 2*center[2]*s, t["指"] == "自然")
        return self.fits[key]

    def solve(self, acting=None, *, broken=None, swing=True):
        """全員の動きを解く。戻り値 {名前: Plan}。acting: {名前: 演じ分けの指定（acting.roles の検査済み）}。
        swing=False は髪と裾の揺れを省く（数だけを見るとき）。broken は試験用。座面から浮かせる・足を滑らせる・物を手から離す"""
        self.swing = swing
        for part, key in getattr(self, "cuff_keys", ()):
            part.keys.pop(key, None)
        self.cuff_keys = []
        r = self.route()
        movie = self.spec["movie"]
        if acting:
            r = self.paced(r, acting, movie["fps"])
        self.steps = r
        cut = shots_for(movie, r.m["秒"])
        fps, size = movie["fps"], movie["size"]
        def shots(motion):
            out, at = [], 0
            for row, n in cut:
                out.append(dict(deepcopy(row), seconds=n/fps, motion=motion, motion_start=at/fps, place=[0., 0.], turn=0.))
                at += n
            return out
        m = deepcopy(r.m)
        if broken == "座面から浮く":
            for row in m["段"]:
                if row["種"] == "座る":
                    row["腰m"][2] += .05
        if broken == "足が滑る":
            m["滑り"] = .06
        plans = {"主役": Stage.plan(self, shots(m), fps, size)}
        hit = self.brush(plans["主役"], r)
        if hit:                             # 座る・立つ間に、下げた手が隣の台に当たる。その手だけ体の前へ寄せて、組み直す
            self.tuck |= hit
            self.plain = None
            return self.solve(acting, broken=broken, swing=swing)
        plans["主役"] = self.elbows_in(plans["主役"], r)
        if hasattr(r, "got"):
            plans[self.q["相手"]["名前"]] = Stage.plan(self, shots(self.receiver(r)), fps, size)
        actors = {}
        for name, spec in (acting or {}).items():
            if name not in plans:
                raise ValueError(f"演じ分けの {name} は、この場面にいません（{'・'.join(plans)}）")
            from ..acting.scene import Actor
            # 腰を下ろし始めてから触れるまでと、離れる前後は、支えに余裕がない。役と疲労の影響を、その間だけ弱める
            tight = []
            for q in r.m["段"] if name == "主役" else ():
                if q["種"] in ("座る", "立つ"):
                    a, b, _ = q["時"]
                    tight += [round(v*fps) for v in ((a, (a+b)/2, b) if q["種"] == "座る" else ((a+b)/2, b, b+.45))]
            actors[name] = Actor(self, spec, name, plans[name].shots, fps, task=self.task(name, r, fps), protect=tight)
        for name in list(plans):
            plans[name] = self.solve_person(name, plans[name], r, actors.get(name), broken)
        self.actors = actors
        self.plans = plans
        self.main = "主役"
        self.current = plans["主役"]
        if self.tool is not None:
            self.hand, self.instruction = self.current.grip["手"], self.current.grip["指示"]
        return plans

    def brush(self, p, r):
        """座る・立つ間に、手か前腕が台へ当たる所 {(する事, 側)}。もう直した手は数えない"""
        from . import check
        out, spans = set(), [(q["種"], q["時"][0], q["時"][2]) for q in r.m["段"] if q["種"] in ("座る", "立つ")]
        for do, a, b in spans:
            got = check.furniture(self, p, some=range(max(0, int(a*p.fps)), min(p.F, int(b*p.fps)+1)))
            out |= {(do, n[-1]) for n, v in got.items() if n[:-2] in ("Hand", "Forearm") and v["深さmm"] > check.INTO and v["物"] != self.q["椅子"]["物"]}
        return out-self.tuck

    def elbows_in(self, p, r):
        """手を体の前へ寄せている間、手首の位置と手の向きを変えずに、ひじを体の側へ回す。ひじが外へ張ると、隣の台に当たる"""
        i, t = self.rig.i, np.arange(p.F)/p.fps
        for do, sd in sorted(self.tuck):
            for row in r.m["段"]:
                if row["種"] != do:
                    continue
                a, mid, b = row["時"]
                w = ss5(a, a+.35, t)*(1-ss5(mid+.35, mid+.85, t)) if do == "座る" else ss5(a+.35, mid, t)*(1-ss5(b-.10, b+.50, t))
                S, E, H = (p.P[i[n+"."+sd]] for n in ("UpperArm", "Forearm", "Hand"))
                axis = unit(H-S)
                e = E-S
                e = unit(e-(e*axis).sum(1, keepdims=True)*axis)
                yaw = np.radians(row.get("向き", r.seat["向き"]))
                out = (1 if sd == "L" else -1)*np.array([-np.sin(yaw), np.cos(yaw), 0.])
                R = exp(axis*(-np.clip(np.cross(axis, e)@out/.3, -1, 1)*np.radians(ELBOW_IN)*w)[:, None])
                p = self.shift(self.shift(p, "UpperArm."+sd, R), "Hand."+sd, np.swapaxes(R, 1, 2))
        return p

    # 相手
    def receiver(self, r):
        """受け取る人の、立ち姿と上体"""
        g, sh = r.got, r.sh
        yaw = g["相手の向き"]
        e = g["時"]
        foot = {s: [*(daily.ankle(sh, g["相手の足"]/self.scale, yaw, s)*self.scale), yaw] for s in "LR"}
        a = g["相手"]
        end = r.m["秒"]+9
        return dict(type="daily", 秒=r.m["秒"], 向き=float(yaw), 足={s: [round(float(v), 6) for v in x] for s, x in foot.items()}, 段=[], 手={"L": [], "R": []},
                    上体=[dict(時=[e["手を伸ばす"]-.08, e["触れる"], e["受け取る"]+.1, e["引き寄せる"]+.1], 傾き=a[0], ひねり=a[1], 落とすm=a[3])],
                    荷=dict(kg=self.q["物"]["質量kg"], 側=1 if g["相手の手"] == "L" else -1, 道=[[0., *map(float, g["点"][:2])], [end, *map(float, g["点"][:2])]], 時=[e["握る"], e["受け取る"], end, end+1]))

    def events(self, name, r, fps):
        """腕の計算へ渡す時刻（コマ）"""
        if name == "主役":
            e = {k: r.events[k] for k in ("見る", "手を伸ばす", "触れる", "握る", "持ち上げる", "運び終える", "置く", "離す", "手を戻す")}
            e["手を伸ばす"] = r.events.get("腕の開始", e["手を伸ばす"])      # 縁を越える間は、手の通り道の側が受け持つ
        else:
            g, far = r.got["時"], r.m["秒"]
            e = dict(見る=g["見る"], 手を伸ばす=g["手を伸ばす"], 触れる=g["触れる"], 握る=g["握る"], 持ち上げる=g["受け取る"],
                     運び終える=g["引き寄せる"], 置く=far+1, 離す=far+2, 手を戻す=far+4)
        return {k: round(v*fps) for k, v in e.items()}

    def task(self, name, r, fps):
        if self.tool is None:
            return None
        side = r.side if name == "主役" else r.got["相手の手"]
        return dict(手="左" if side == "L" else "右", 道具=self.tool["key"], 時刻=self.events(name, r, fps))

    # 1人ぶん
    def solve_person(self, name, src, r, actor=None, broken=None):
        fps = src.fps
        def attempt():
            p = src if actor is None else actor.body(src)
            p = copy(p)
            p.w = dict(p.w)
            if self.tool is not None:
                try:
                    p = self.arm(name, p, r, broken, actor)
                except route.Unreachable as err:
                    if actor is None or not actor.active:
                        raise
                    from ..acting.scene import CARRY, Conflict
                    raise Conflict(err.part, self.events(name, r, fps)["触れる"], str(err), [CARRY, "手の軌道", "姿勢"]) from None
            p = self.watch(name, p, r)
            if actor is not None:
                p = actor.head(p, self.partner_look)
                self.keep_support(name, p, src, r)
            return p
        if actor is not None and actor.active:
            p = actor.settle(attempt)
        else:
            p = attempt()
        if self.swing:
            p = cloth.drape(self, p, r if name == "主役" else None, broken == "裾を合わせない")
        if actor is not None:
            p = actor.finish(p)
        if self.tool is not None and name == "主役":
            for sd in self.holding.hands if self.holding is not None else r.side:
                p = cloth.cuffs(self, p, sd)
        if name == "主役" and getattr(r, "seat", {}).get("ひじ"):
            for side in "LR":
                p = cloth.cuffs(self, p, side, True)
        p.report = deepcopy(p.report)
        p.daily = name
        return p

    def keep_support(self, name, p, src, r):
        """演じ分けで上体が変わっても、体を支える点が足・座面・手の中に残ること"""
        from ..acting.scene import Conflict
        from . import check
        out = check.longer(p, check.support(self, p, r, name))
        if out.max() > check.OUT:
            raise Conflict("支持の中心", int(out.argmax()), f"体を支える点が {out.max():.1f} mm 外れます", ["姿勢", "手の軌道"], np.flatnonzero(out > check.OUT))

    def shift(self, p, bone, R):
        """bone から先を、付け根のまわりに回す（世界の軸 (F,3,3)）"""
        rig = self.rig
        j0, own = rig.i[bone], set()
        D, P = p.D.copy(), p.P.copy()
        for j, up in enumerate(rig.p):
            if j == j0 or up in own:
                own.add(j)
                D[j] = R@p.D[j]
                P[j] = p.P[j0]+mv(R, p.P[j]-p.P[j0])
        q = copy(p)
        q.D, q.P = D, P
        return q

    def front(self, p, side):
        """運ぶあいだの握り中心 m（骨格軸）。胸の向きに付いて動く"""
        rig, k = self.rig, self.scale
        g = 1 if side == "L" else -1
        i = {n: rig.i[n+"."+side] for n in ("UpperArm", "Forearm", "Hand")}
        arm = (np.linalg.norm(rig.H[i["Forearm"]]-rig.H[i["UpperArm"]])+np.linalg.norm(rig.H[i["Hand"]]-rig.H[i["Forearm"]]))*k
        yaw = self.facing(p)
        c = p.P[rig.i["UpperChest"]]*k
        kg = self.q["物"]["質量kg"]
        v = np.array([HOLD[0]-.13*kg/(1+kg), g*HOLD[1], HOLD[2]-.10*kg/(1+kg)])*arm
        if self.holding is not None and self.holding.kind == "両手":
            v = np.array([HOLD[0]-.05, 0., HOLD[2]-.10*kg/(1+kg)])*arm
        v = v      # 重いほど、体に近く低い所で持つ
        x = c+yaw@v
        return smooth(x, .10*p.fps)

    def elbow(self, p, r, side):
        """肩が台の面に近いほど、ひじを外へ張って、前腕を台の上に通す。0 は張らない"""
        f = round(r.events["触れる"]*p.fps)
        shoulder = p.P[self.rig.i["UpperArm."+side], f, 2]*self.scale
        size = float(np.clip((.15-(shoulder-r.rest[2]))/.08, 0, 1.4)*2.4)
        a, b, c = (r.events[k]*p.fps for k in ("腕の開始" if "腕の開始" in r.events else "手を伸ばす", "触れる", "持ち上げる"))
        t = np.arange(p.F)
        return size*ss5(a, b-.1*p.fps, t)*(1-ss5(c, c+.5*p.fps, t))

    def facing(self, p):
        """胸の向き（縦軸まわりだけ）の回転 (F,3,3)"""
        f = p.D[self.rig.i["UpperChest"], :, :2, 0]
        a = np.unwrap(np.arctan2(f[:, 1], f[:, 0]))
        return deg(Z, np.degrees(smooth(a, .08*p.fps)))

    def arm(self, name, p, r, broken=None, actor=None):
        """物の通り道を決め、手と腕を合わせる"""
        t = self.q["物"]
        lead = name == "主役"
        side = r.side if lead else r.got["相手の手"]
        g = 1 if side == "L" else -1
        hold = self.holding if lead else self.taker
        sides = list(hold.hands) if hold is not None else [side]
        center = t["握り中心m"] if hold is None and lead else self.q["相手"].get("握り中心m", t["握り中心m"]) if hold is None else [0., 0., hold.thing.h/2/self.tool["scale"]]
        e = self.events(name, r, p.fps)
        f = np.arange(p.F, dtype=float)
        kg = t["質量kg"]
        fx = actor.fx if actor is not None else None          # 役・疲労による、持ち上げる高さとひじの張り
        high = LIFT if fx is None else LIFT*float(np.clip(1+.6*fx.peak("高さ"), .72, 1.5))
        wide = 0. if fx is None else .6*fx.peak("肘張り")
        down = ss5(e["触れる"], e["持ち上げる"], f)*(1-ss5(e["置く"], e["離す"], f))
        for sd in sides:
            if "Shoulder."+sd in self.rig.i:
                p = self.shift(p, "Shoulder."+sd, deg(X, -(1 if sd == "L" else -1)*SHOULDER*kg*down/len(sides)))
        # 握り中心の道。骨格軸の m
        H = r.got["点"]                          # 渡す人の握り中心で書いた、渡す位置
        if lead:
            R0 = r.grip
            up = ss5(r.events["持ち上げ始め"]*p.fps, e["持ち上げる"], f)**(1+kg/(1+kg))
            lift = R0+up[:, None]*[0, 0, high]
            begin, across = r.got["始まり"]*p.fps, r.got["着く"]*p.fps
            path = lift
            if begin > e["持ち上げる"]+.6*p.fps:
                u = ss5(e["持ち上げる"]-.30*p.fps, e["持ち上げる"]+.45*p.fps, f)[:, None]
                path = path+(self.front(p, side)-path)*u
            path = path+(H-path)*ss5(begin, across, f)[:, None]
        else:
            free = r.events["離す"]*p.fps
            if hold is None:
                top = H+[0, 0, center[2]-t["握り中心m"][2]]
            else:                                # 渡す人が離すときの、物の位置と向きから
                last = self.track[min(round(free), p.F-1)]
                top = route.skel(last[1:4])-[0, 0, route.ground(self)]+self.middle(hold, last[4])
            u = ss5(r.got["時"]["引き始め"]*p.fps, e["運び終える"], f)[:, None]
            path = top+(self.front(p, side)-top)*u
        # 体が向きを変えると、物も手と一緒に回る。渡す間は回さない
        face_ = np.unwrap(np.arctan2(p.D[self.rig.i["UpperChest"], :, 1, 0], p.D[self.rig.i["UpperChest"], :, 0, 0]))
        face_ = smooth(face_, .08*p.fps)
        a, b = (e["握る"], round(r.got["着く"]*p.fps)) if lead else (round(r.events["離す"]*p.fps), p.F-1)
        a, b = min(a, p.F-1), min(b, p.F-1)
        spin = np.degrees(face_[np.clip(np.arange(p.F), a, max(a, b))]-face_[a])
        turn = self.tool["turn"]+spin if hold is None else (hold.thing.turn if lead else last[4])+spin
        base = path-([0, 0, center[2]*self.tool["scale"]] if hold is None else self.middle(hold, turn))
        frames = np.column_stack([f/p.fps, route.world(base)+[0, 0, route.ground(self)], turn, np.full(p.F, self.tool["scale"])])
        spec = dict(手="右" if side == "R" else "左", 握り半径m=t.get("握り半径m", .03/self.tool["scale"]), 握り中心m=center, 質量kg=kg, 指=t["指"], 道具=t["道具"])
        hand, form = self.grip(side, center=center) if hold is None else self.grip(side, hold)
        p.report = dict(p.report, grasp=dict(side=side, events=e, object=self.tool["key"], fps=p.fps,
                        frames=[dict(frame=i, object_m=x.tolist(), attached=bool(e["握る"] <= i <= e["置く"])) for i, x in enumerate(frames[:, 1:4])]))
        me = copy(self)
        me.tool = dict(self.tool, frames=frames)
        me.instruction = spec
        out = copy(p)
        out.D, out.P = p.D.copy(), p.P.copy()
        try:
            if hold is None:
                cup.refine(me, out, p, spec, hand, form, self.elbow(p, r, side)+wide*down if lead else wide*down, turn=self.facing(p),
                           away=np.where((f < e["離す"])[:, None], [-.145, .075, .068], [-.15, .085, -.06]))      # 離した後は、手前の下へ引く
            else:
                self.shaped(me, out, p, spec, hold, e, turn, np.degrees(face_), self.elbow(p, r, side)+wide*down if lead else wide*down)
        except ValueError as err:
            raise route.Unreachable(f"{name}の手が、物の通り道の途中で届きません（{err}）", "手首."+side, plans=["物や相手を近づける"]) from None
        out.grip = dict(手=hand, 指示=spec, 道=frames, 持ち方=hold)
        if lead:
            self.track = self.tool["frames"] = frames.copy()
        else:
            n = round(r.events["離す"]*p.fps)
            self.track[n:, 1:4] = frames[n:, 1:4]
            self.track[n:, 4] = self.track[n-1, 4]+frames[n:, 4]-frames[n, 4]
            if broken == "物が手から離れる":
                k = round((r.events["持ち上げる"]+.2)*p.fps)
                self.track[k:k+6, 3] -= .06
            self.tool["frames"] = self.track
        return out

    def middle(self, hold, turn):
        """物の原点から、持つ所の真ん中まで m（骨格軸）。turn はコマごとでもよい"""
        at = np.mean([h["at"] for h in hold.hands.values()], 0)
        return route.skel(deg(Z, turn)@at)

    def shaped(self, me, out, p, spec, hold, e, turn, face, elbow):
        """形に合わせた持ち方で、手ごとに腕を解く。握っている間の手の向きは、物の向きに合わせる"""
        f = np.arange(p.F)
        a, b = min(e["触れる"], p.F-1), min(e["離す"], p.F-1)
        g = out.report["grasp"]
        g["hands"] = {}
        for sd in hold.hands:
            hand, form = self.grip(sd, hold)
            q = hold.hands[sd]
            if q["yaw"] is None:
                way, pre, away, back, open_ = face, None, (-.145, .075, .068), (-.15, .085, -.06), None
            else:
                t = np.clip(f, a, b)
                way = hold.way(sd, turn[t])+face-face[t]
                pre, away, back = grips.AWAY[hold.kind]
                open_ = grips.spread(hold.kind, form[2])
            if pre is None:
                pre, open_ = (-.4*hold.thing.radius, .4*hold.thing.radius, 0.), cup.open_pose(form[2])
            goal = me.tool["frames"][:, 1:4]+deg(Z, me.tool["frames"][:, 4])@q["at"]
            goal = world_to_skel(goal-p.root[:, :3, 3], self.scale)
            cup.refine(me, out, p, spec, hand, form, elbow, turn=deg(Z, way), away=np.where((f < e["離す"])[:, None], away, back), hold=dict(点=goal, 手前=pre, 開き=open_))
            g["hands"][sd] = dict(hand_offset=g["hand_offset"], max_gap_mm=g["max_gap_mm"])

    # 視線
    def watch(self, name, p, r):
        """見る先を順に移す。目が先に動き、頭が後から付いていく"""
        rows = self.targets(name, p, r)
        F, fps = p.F, p.fps
        self.partner_look = np.zeros(F)
        if not rows:
            return p
        t = np.arange(F)/fps
        eyes = self.marks.eyes if self.marks is not None else None
        lim = strength(self.marks)
        own = np.zeros((2, F))
        eye, head = own.copy(), own.copy()
        amount = np.zeros(F)
        for row in rows:
            goal = route.world(np.broadcast_to(row["点"], (F, 3)))+p.root[:, :3, 3]
            y, z = film.angles(self.rig, p.D, p.P, p.root, goal, eyes)
            y, z = np.clip(y, -row.get("頭まで", 58.), row.get("頭まで", 58.)), np.clip(z, -48., 30.)
            a, b = row["時"]
            quick = ss5(a, a+.16, t)
            slow = ss5(a+.05, a+.48, t)
            eye += (np.stack([y, z])-eye)*quick
            head += (np.stack([y, z])*[[.72], [.62]]-head)*slow
            amount += (1-amount)*quick
            if row["先"] == "相手":
                self.partner_look = np.maximum(self.partner_look, quick*(t < b))
            else:
                self.partner_look = self.partner_look*(1-quick)
        head = np.stack([smooth(v, .05*fps) for v in head])
        q = copy(p)
        q.D, q.P = face.turn_head(self.rig, p.D, p.P, *head)
        rest = eye-head
        keys = face.look_keys(np.clip(rest[0], -lim.eye_yaw, lim.eye_yaw), np.clip(rest[1], -lim.eye_pitch, lim.eye_pitch), self.marks)
        q.w = dict(p.w)
        for k, v in keys.items():
            old = np.broadcast_to(np.asarray(q.w.get(k, 0.), float), (F,))
            q.w[k] = old*(1-amount)+np.clip(v, 0, 1)*amount
        q.gaze = rows
        return q

    def targets(self, name, p, r):
        """[{先, 点 m（骨格軸）, 時 [始まり, 終わり]}] を時刻の順に"""
        k = self.scale
        head = self.rig.i["Head"]
        out = []
        ahead = lambda f: p.P[head, f]*k+p.D[head, f, :, 0]*2.
        far = r.m["秒"]+9
        def add(who, point, at):
            if out:
                out[-1]["時"][1] = at
            out.append(dict(先=who, 点=np.asarray(point, float), 時=[float(at), far]))
        got = getattr(r, "got", None)
        if name == "主役":
            faces = None
            if got:
                faces = np.r_[r.other, self.eye_height()]
            for row in r.order:
                a, b = row["時"]
                if row["する"] == "近づく":
                    where = dict(椅子=lambda: np.r_[r.seat["腰"][:2], r.seat["上"]+.05], 物=lambda: r.grip, 相手=lambda: faces)[row["先"]]()
                    # 椅子の前で後ろを向くときは、目を離して前を見る
                    add(row["先"], where, a+.02)
                    if row["先"] == "椅子":
                        turn = next((w["着く"] for s in r.m["段"] if s["種"] == "歩く" and s["時"][0] >= a-.01 for w in s["歩"] if abs(route.turned(w["向き"], r.seat["向き"])) < 95), b-1.)
                        x = np.radians(r.seat["向き"])
                        add("前", np.r_[r.seat["立つ所"]+1.6*np.array([np.cos(x), np.sin(x)]), .95], min(turn, b-.4))
                elif row["する"] == "取る":
                    add("物", r.grip, r.events["手を伸ばす"]-LEAD)
                elif row["する"] == "渡す":
                    add("相手", faces, max(r.events["握る"]+.15, got["始まり"]-.55))
                    add("渡す所", got["点"], got["着く"]-.35)
                    add("相手", faces, got["時"]["受け取る"]-.05)
                elif row["する"] in ("座る", "立つ") and got is None:
                    x = np.radians(r.m["段"][-1].get("向き", r.seat["向き"]))
                    add("前", np.r_[r.seat["立つ所"]+2.2*np.array([np.cos(x), np.sin(x)]), .9 if row["する"] == "座る" else 1.2], a+.02)
            return out
        me = np.r_[(r.seat["腰"][:2] if self.seated_at(r, got["着く"]) else self.stand_at(r)), self.eye_height()-(.42 if self.seated_at(r, got["着く"]) else 0.)]
        add("相手", me, .0)
        add("物", got["点"]+[0, 0, .05], got["時"]["手を伸ばす"]-LEAD)
        add("相手", me, got["時"]["受け取る"]+.25)
        return out

    def eye_height(self):
        e = self.marks.eyes if self.marks is not None else None
        return float(self.rig.H[self.rig.i["Head"]][2]*self.scale+.07) if e is None else float(np.asarray(e).reshape(-1, 3)[:, 2].mean()*self.scale)

    def seated_at(self, r, t):
        s = [v["する"] for v in r.order if v["時"][0] < t]
        return "座る" in s and "立つ" not in s[s.index("座る"):]

    def stand_at(self, r):
        rows = [w for s in r.m["段"] if s["種"] == "歩く" for w in s["歩"]]
        return np.mean([w["足首m"] for w in rows[-2:]], 0) if rows else np.asarray(route.skel(self.q["開始"]["m"]))
