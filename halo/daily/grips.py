# Copyright (c) 2026 Lida
"""物の形ごとの持ち方。手の向き、物の持つ所、指の曲げを決める。腕と手首は move.cup_contact.refine がそのまま解く。

手の枠  x 指先の向き（水平）、y 左、z 上。持つ所を原点とする。右手なら、物は手のひらの側（+y）にある。
円筒は cup_contact.fit のまま。ここで足すのは 取っ手・平たい・両手 の3つ。どれも、物の網目そのものへ指を触れさせる。
"""
import numpy as np

from ..core.coords import m_to_mm, mm_to_m
from ..core.geom import Tree, components
from ..move.cup_contact import DIGITS, GROUPS, finger_pose
from ..move.tools import *
from . import route

KINDS = "自動", "円筒", "取っ手", "平たい", "両手"
PINCH = .052           # 平たい物の縁から、指が入る深さ m【仮】
UNDER = .020           # 平たい物の下に要る、指の入るすき間 m【仮】
HOLE = .020            # 取っ手と胴のすき間の下限 m。指の太さ 約16 mm に余裕を足す【仮】
LOOP = .036            # 取っ手の内側の高さの下限 m。指2本分【仮】
ROUND = .018, .050     # 片手で巻ける半径 m（cup_contact.fit の範囲）
THICK = .004, .045     # つまめる厚さ m【仮】
WIDE = .14, .40        # 両手ではさむ幅 m【仮】
TALL = .15             # 両手で渡す箱の高さの下限 m。2人の手が上下に並ぶ【仮】
EDGE_IN = .006         # 箱の手前の縁から、持つ所までの下限 m【仮】
ASIDE = 35.          # 取っ手を持つとき、指先の向きと胴の向きの差 度【仮】
CONTACT, DEEP, SLIP = 2., 1., 2.       # 触れているとみなす差、入り込み、ずれ mm（cup_contact.measure と同じ）

# 指の曲げの初め・下限・上限（親指3つ、ほか4本。度）、触れさせる部位と重み、向かい合う組
FORM = {
    "取っ手": dict(want={"Index*": 1, "Middle*": 1, "Ring*": .5, "Thumb": 1}, start=(74, -45, 43, 105, 108, 105, 95), low=(20, -90, 0, 40, 40, 20, 20), high=(115, 40, 90, 160, 160, 160, 160)),
    "平たい": dict(want={"Index": 1, "Middle": 1, "Ring": 1, "Thumb": 1.2}, start=(90, -20, 40, 20, 20, 20, 20), low=(-60, -100, -20, 0, 0, 0, 0), high=(120, 90, 90, 70, 70, 70, 70)),
    "両手": dict(want={"Hand": 1, "Index": 1, "Middle": 1, "Ring": 1, "Little": .5, "Thumb": .7}, start=(42, -40, 8, 18, 19, 19, 21), low=(0, -100, -20, -10, -10, -10, -10), high=(120, 60, 60, 60, 60, 60, 60)),
}
# 触れる直前・離した直後の手首のずれ、伸ばす途中・引く途中の逃げ m（手の枠。y は物と反対の側が正）
AWAY = {
    "取っ手": ((-.012, .018, 0.), (-.145, .075, .100), (-.15, .085, -.06)),
    "平たい": ((-.080, 0., 0.), (-.10, .03, -.03), (-.12, .04, -.06)),
    "両手": ((0., .035, 0.), (-.08, .07, .065), (-.10, .08, -.02)),
}


def direction(a):
    return np.array([np.cos(np.radians(a)), np.sin(np.radians(a)), 0.])


class Thing:
    """場面の物を、底の中心を原点にした形で測る。長さは m（拡大した後）"""
    def __init__(self, stage):
        o = stage.tool
        parts = route.meshes(stage)
        V, T, n = [], [], 0
        for name, a, b in o["spans"]:
            tri = parts[name].T
            V.append(parts[name].V[a:b])
            T.append(tri[((tri >= a) & (tri < b)).all(1)]-a+n)
            n += b-a
        V, T = np.concatenate(V), np.concatenate(T)
        self.turn = float(o["turn"])
        lo, hi = V.min(0), V.max(0)
        mid = np.asarray(o["frames"][0, 1:4]) if o.get("frames") is not None else np.r_[(lo+hi)[:2]/2, lo[2]]
        self.base = mid                                       # 置いてある所（世界 m）
        self.V = (V-mid)@deg(Z, self.turn)                    # 物の枠
        self.T = T
        _, same = np.unique(self.V.round(6), axis=0, return_inverse=True)
        same = np.ravel(same)
        label = components(same.max()+1, same[T])[same]
        self.blobs = [T[label[T[:, 0]] == c] for c in np.unique(label[T[:, 0]])]
        self.trees = [Tree(self.V, t) for t in self.blobs]
        self.lo, self.hi = self.V.min(0), self.V.max(0)
        self.size, self.h = self.hi-self.lo, float(self.hi[2])
        self.center = np.r_[(self.lo+self.hi)[:2]/2, 0.]
        self.handle = None
        self._body()

    def _body(self):
        """いちばん大きい塊を胴とし、丸さと、横へ突き出た取っ手を探す"""
        v = [self.V[np.unique(t)] for t in self.blobs]
        k = int(np.argmax([np.prod(np.ptp(x, 0)+1e-6) for x in v]))
        x = v[k]
        c = (x.max(0)+x.min(0))[:2]/2
        r = np.linalg.norm(x[:, :2]-c, axis=1)
        side = np.arctan2(*(x[:, :2]-c).T[::-1])
        out = np.array([r[np.abs(np.angle(np.exp(1j*(side-a)))) < .2].max(initial=0.) for a in np.linspace(0, 2*np.pi, 16, endpoint=False)])
        self.radius = float(r.max())
        self.round = bool(out.min() > .97*out.max())
        self.axis = c
        for i, w in enumerate(v):
            if i == k:
                continue
            d = w[:, :2]-c
            far = np.linalg.norm(d, axis=1)
            u = unit(d[far > .97*far.max()].mean(0))
            wide = np.ptp(d@[-u[1], u[0]])
            if far.max() > self.radius+.012 and wide < .035 and np.ptp(w[:, 2]) > .025:
                rod = wide/2
                bar = float((d@u).max()-rod)
                near = w[d@u > bar-.3*rod]
                a, b = float(near[:, 2].min()), float(near[:, 2].max())
                body = float(r[(x[:, 2] >= a) & (x[:, 2] <= b)].max(initial=self.radius))
                self.handle = dict(番号=i, 胴=body, 向き=float(np.degrees(np.arctan2(u[1], u[0]))), 棒=bar, 太さ=rod, すき間=bar-rod-body, 高さ=(a, b), 内側=float(np.ptp(w[:, 2]))-4*rod)

    def through(self, q):
        """取っ手の輪の中（棒と胴のすき間）にある点。q は物の枠 (…,3)"""
        h = self.handle
        u = direction(h["向き"])
        d = np.asarray(q)-np.r_[self.axis, 0]
        far, side = d@u, d@np.array([-u[1], u[0], 0.])
        return (far > h["胴"]) & (far < h["棒"]-.5*h["太さ"]) & (np.abs(side) < h["太さ"]) & (d[..., 2] > h["高さ"][0]) & (d[..., 2] < h["高さ"][1])

    def sdf(self, q, only=None):
        """物の面までの符号つき距離 m（内側は負）。q は物の枠。only は塊の番号"""
        x = np.asarray(q, float).reshape(-1, 3)
        out = np.full(len(x), np.inf)
        for t in self.trees if only is None else [self.trees[only]]:
            p, i = t.near(x)
            d = x-p
            far = np.linalg.norm(d, axis=1)
            inside = (d*t.normal(i)).sum(1) < -.6*far         # 縁の近くは、面の向きだけでは内外を決められない
            out = np.minimum(out, np.where(inside, -far, far))
        return out.reshape(np.shape(q)[:-1])

    def extent(self, a):
        """a 度の向きの (手前, 奥)"""
        x = self.V@direction(a)
        return float(x.min()), float(x.max())


class Hold:
    """1人ぶんの持ち方。手ごとに、物の枠での持つ所 at m と、手の向き yaw 度（物の枠）"""
    def __init__(self, kind, hands, thing):
        self.kind, self.hands, self.thing = kind, hands, thing

    def inset(self, side):
        """手前の縁から持つ所までの mm。平たい物と箱だけ"""
        q = self.hands[side]
        return None if q["yaw"] is None or self.kind == "取っ手" else round(float(m_to_mm(q["at"]@direction(q["yaw"])-self.thing.extent(q["yaw"])[0])), 1)

    def way(self, side, turn):
        """物の向きが turn 度（世界）のときの、手の向き 度（骨格軸）"""
        return self.hands[side]["yaw"]+turn+90.

    def point(self, side, turn):
        """物の原点から持つ所まで m（骨格軸）"""
        return route.skel(deg(Z, turn)@self.hands[side]["at"])


def refuse(text, plans, part="手首"):
    raise route.Unreachable(text, part, plans=plans)


def decide(thing, want):
    """形から持ち方を選ぶ。持てない形は、理由と案を返して止める"""
    h, (a, b) = thing.h, np.sort(thing.size[:2])
    mm = lambda v: f"{v*1000:.0f} mm"
    if want in ("自動", "取っ手") and thing.handle:
        q = thing.handle
        if q["すき間"] >= HOLE and q["内側"] >= LOOP and q["太さ"] <= .013:
            return "取っ手"
        if want == "取っ手":
            refuse(f"取っ手のすき間 {mm(q['すき間'])}・内側の高さ {mm(q['内側'])} に指が入りません（{mm(HOLE)}・{mm(LOOP)} 以上）", ["胴を持つ（持ち方 円筒）", "取っ手の大きい物に替える"])
    if want == "取っ手":
        refuse("この物に取っ手が見つかりません", ["持ち方を 自動 にする"])
    if want in ("自動", "平たい") and h <= THICK[1] and b >= .08:
        if h < THICK[0]:
            refuse(f"厚さ {mm(h)} は薄すぎて、指で挟めません", [f"厚さ {mm(THICK[0])} 以上の物に替える"])
        if a < PINCH+.02:
            refuse(f"幅 {mm(a)} では、縁から指が入る深さ {mm(PINCH)} が取れません", ["円筒か箱の形に替える"])
        return "平たい"
    if want == "平たい":
        refuse(f"厚さ {mm(h)} は指で挟めません（{mm(THICK[1])} まで）", ["両手で持つ"])
    if want in ("自動", "円筒") and thing.round and ROUND[0] <= thing.radius <= ROUND[1] and h >= .07:
        return "円筒"
    if want == "円筒":
        refuse(f"半径 {mm(thing.radius)}・高さ {mm(h)} は片手で巻けません（半径 {ROUND[0]*1000:.0f}〜{ROUND[1]*1000:.0f} mm の丸い物）", ["取っ手を付ける", "両手で持つ"])
    if WIDE[0] <= a <= WIDE[1] or WIDE[0] <= b <= WIDE[1]:
        if h < TALL:
            refuse(f"高さ {mm(h)} の箱は、渡すときに2人の手が上下に並びません（{mm(TALL)} 以上）", ["高い箱に替える", "薄い物（45 mm まで）にして片手で渡す"])
        return "両手"
    if b < WIDE[0]:
        refuse(f"幅 {mm(b)}・高さ {mm(h)} の形は、片手では巻けず、両手では手どうしが当たります", ["丸い物（半径 18〜50 mm）に替える", "取っ手を付ける", f"幅 {mm(WIDE[0])} 以上にして両手で持つ"])
    refuse(f"幅 {mm(a)} は、両手でも抱えられません（{mm(WIDE[1])} まで）", ["小さい物に替える"])


def edges(thing):
    """平たい物をつまめる縁 [手の向き]"""
    if thing.round:
        return np.arange(0., 360., 15.)
    return np.arange(0., 360., 90.)


def blocked(thing, stage, a):
    """a 度の向きに手を差し込むとき、縁の下をふさぐ台までの不足 m。空いていれば 0"""
    lo, _ = thing.extent(a)
    u, s = direction(a), direction(a+90)
    short = 0.
    for depth in np.linspace(-.02, PINCH+.012, 9):
        for w in (-.045, 0., .045):
            q = thing.base+deg(Z, thing.turn)@(u*(lo+depth)+s*w)
            for key, b in route.boxes(stage).items():
                if key == stage.tool["key"]:
                    continue
                x = route.skel(q)-[0, 0, route.ground(stage)]
                if np.all(x[:2] > b[0][:2]) and np.all(x[:2] < b[1][:2]) and x[2]-UNDER < b[1][2] and b[0][2] < x[2]:
                    short = max(short, PINCH+.012-depth+.007)
    return short


def options(kind, thing, stage, side, tip=.075):
    """渡す人の持ち方の候補"""
    g = 1 if side == "L" else -1
    if kind == "取っ手":
        q = thing.handle
        z = (max(q["高さ"][0], 0)+q["高さ"][1])/2
        at = np.r_[thing.axis, 0]+direction(q["向き"])*q["棒"]+[0, 0, z]
        # 指は棒を回り込み、胴とのすき間を横切る。棒から見て、胴は指先の側のやや手のひら寄りにある
        return [Hold(kind, {side: dict(at=at, yaw=q["向き"]+180.+g*ASIDE)}, thing)]
    if kind == "平たい":
        out, lack = [], []
        for a in edges(thing):
            short = blocked(thing, stage, a)
            lack.append(short)
            if not short:
                out.append(Hold(kind, {side: pinch(thing, a, side)}, thing))
        if not out:
            refuse(f"平らに置いた物の下に指が入りません（縁の下が {m_to_mm(PINCH):.0f} mm 要り、あと {m_to_mm(min(lack)):.0f} mm）",
                   [f"台の手前の縁から {m_to_mm(PINCH+.012):.0f} mm 以上はみ出させて置く", "高さのある物に替える"], "手首."+side)
        return out
    out = [a for a in np.arange(0., 360., 90.) if WIDE[0] <= thing.size[1 if a % 180 == 0 else 0] <= WIDE[1]]
    deep = max(np.ptp(thing.extent(a)) for a in out)
    if deep < 2*(tip+EDGE_IN):
        refuse(f"奥行き {m_to_mm(deep):.0f} mm の箱では、向かい合う2人の指先が当たります（この手では {m_to_mm(2*(tip+EDGE_IN)):.0f} mm 以上）", ["奥行きのある箱に替える"])
    return [Hold(kind, clasp(thing, a, False, tip), thing) for a in out if np.ptp(thing.extent(a)) >= 2*(tip+EDGE_IN)]


def pinch(thing, a, side):
    """縁をつまむ所。四角い物では自分の手の側へ寄せる（向かいから持つ人の手と、互い違いになる）"""
    lo, _ = thing.extent(a)
    c = thing.center-direction(a)*(thing.center@direction(a))
    if not thing.round:
        wide = np.ptp(thing.extent(a+90))/2
        c = c+direction(a+90)*(1 if side == "L" else -1)*float(np.clip(wide-.029, 0, .046))
    return dict(at=c+direction(a)*(lo+PINCH)+[0, 0, thing.h/2], yaw=float(a))


def clasp(thing, a, other, tip=.075):
    """箱を左右からはさむ。渡す人は下寄り、受け取る人は上寄り。tip: 持つ所から指先まで m。向かいの人の指と、箱の真ん中で当たらない深さにする"""
    lo, _ = thing.extent(a)
    z = thing.h-.050 if other else .044
    out = {}
    for s, g in (("L", 1), ("R", -1)):
        wide = thing.extent(a+90)[1 if g > 0 else 0]
        out[s] = dict(at=direction(a)*(lo+float(np.clip(np.ptp(thing.extent(a))/2-tip, EDGE_IN, .045)))+direction(a+90)*wide+[0, 0, z], yaw=float(a))
    return out


def receive(kind, thing, given, side, tip=.075):
    """受け取る人の持ち方。渡す人の手と反対の側から"""
    if kind == "取っ手":
        return Hold("円筒", {side: dict(at=np.r_[thing.axis, thing.h/2], yaw=None)}, thing)
    a = next(iter(given.hands.values()))["yaw"]+180.
    if kind == "平たい":
        return Hold(kind, {side: pinch(thing, a, side)}, thing)
    return Hold(kind, clasp(thing, a, True, tip), thing)


class Fingers:
    """指の曲げ 7 個から、手の面の点（手首を原点、m）"""
    def __init__(self, hand):
        self.hand, r = hand, hand.rig
        side = hand.side
        self.wrist = r.H[r.i["Hand."+side]]
        self.at = lambda n: r.H[r.i[n+"."+side]]
        self.mats = [(sf.weights[ids], sf.part.V[ids]) for sf, ids in hand.parts]
        self.keys = [r.i[f"{n}{k}.{side}"] for n in DIGITS for k in (1, 2, 3)]
        label = np.concatenate([np.asarray(w.argmax(axis=1)).ravel() for w, _ in self.mats])
        self.tips = {n: np.flatnonzero(label == r.i[f"{n}3.{side}"]) for n in DIGITS}
        self.groups = dict(zip(GROUPS, hand.groups))

    def points(self, x):
        r, T = self.hand.rig, np.tile(np.eye(4)[:3], (len(self.hand.rig.names), 1, 1))
        pose = finger_pose(self.hand, x)
        for j in self.keys:
            D, up = pose[r.names[j]], T[r.p[j]]
            T[j, :, :3] = D
            T[j, :, 3] = (up[:, :3]-D)@r.H[j]+up[:, 3]
        v = []
        for W, V in self.mats:
            m = (W@T.reshape(len(T), 12)).reshape(-1, 3, 4)
            v.append(np.einsum("nij,nj->ni", m[:, :, :3], V)+m[:, :, 3])
        return (np.concatenate(v)-self.wrist)*self.hand.scale

    def turned(self, up):
        """指先を +x、親指の側を up へ向ける手の回転"""
        return frame(X, np.asarray(up, float))@frame(self.at("Middle1")-self.wrist, self.at("Index1")-self.at("Little1")).T

    def pick(self, want):
        """部位は指の名前（先の節）、「指の名前*」（指のどこか）、Hand（手のひら）"""
        return {k: self.groups[k.rstrip("*")] if k.endswith("*") or k == "Hand" else self.tips[k] for k in want}


def fit(hand, hold):
    """触れさせたい面を物へ触れさせ、どこも入り込まない、指の曲げと手首の位置。戻り値は cup_contact.fit と同じ並び"""
    from scipy.optimize import least_squares
    kind, side = hold.kind, hand.side
    f, q, form = Fingers(hand), hold.hands[side], FORM[kind]
    g = 1 if side == "L" else -1
    R = f.turned([0, g, 0] if kind == "平たい" else Z)
    L = m_to_mm(np.linalg.norm(f.at("Middle1")-f.wrist)*hand.scale)
    move = {"取っ手": ((L+12, -g*14, 0), (40, min(-g*60, g*10), -30), (125, max(-g*60, g*10), 30)),
            "平たい": ((L+32, 0, 30), (30, -50, -30), (170, 50, 60)),
            "両手": ((L+14, -g*23, 0), (20, min(-g*45, g*5), -25), (120, max(-g*45, g*5), 25))}[kind]
    start, low, high = (np.r_[np.asarray(form[k], float), move[i]] for i, k in enumerate(("start", "low", "high")))
    to = deg(Z, q["yaw"])
    want = wanted(hold, side)
    pick, groups = f.pick(want), list(f.groups.values())
    weight = np.array(list(want.values()))
    def gaps(x):
        v = (f.points(x[:7])@R.T-mm_to_m(x[7:]))@to.T+q["at"]
        d = m_to_mm(hold.thing.sdf(v))
        bar = d if kind != "取っ手" else m_to_mm(hold.thing.sdf(v, hold.thing.handle["番号"]))        # 触れる先は、胴でなく取っ手
        low_ = m_to_mm(v[:, 2].min()) if kind != "平たい" else 9.          # 台に置いてある間、手の下側が台へ入らない
        return np.array([bar[i].min() for i in pick.values()]), np.array([d[i].min() for i in groups]), min(low_-2., 0.)
    def cost(x):
        near, deep, low_ = gaps(x)
        return np.r_[weight*(near-.3), 3*np.minimum(deep-.3, 0), low_, .03*(x[:7]-start[:7]), .06*(x[7:]-start[7:])]
    best = None
    starts = [start+np.r_[0, 0, k, [k]*4, 0, 0, 0] for k in (0, 8, -8, 16)]
    if kind == "取っ手":
        more = [(100, 8, 49, 124, 119, 113, 64), (75, 30, 20, 130, 128, 120, 110), (110, -15, 65, 118, 112, 100, 90), (60, 0, 70, 135, 132, 125, 120)]
        starts[1:1] = [np.r_[m, L+far, -g*side_, z] for m in more for far, side_, z in ((10, 26, -10), (18, 30, -22))]
    if kind == "平たい":
        starts += [np.r_[m, L+far, 0, 24] for m in ((60, 20, 20, 25, 25, 25, 25), (40, -40, 20, 15, 15, 15, 15), (100, -10, 55, 12, 12, 12, 14)) for far in (32, 45)]
    for s in starts:                       # 初めの曲げを変えて、入り込みの残らない解を採る
        s = np.clip(s, low+1e-6, high-1e-6)
        x = least_squares(cost, s, bounds=(low, high), max_nfev=70, diff_step=1e-4).x
        near, deep, low_ = gaps(x)
        bad = max(np.abs(near).max(), 3*max(-deep.min(), 0), -.5*low_)
        if kind == "取っ手":                 # 輪を通らない解は、すき間が小さくても採らない
            v = (f.points(x[:7])@R.T-mm_to_m(x[7:]))@to.T+q["at"]
            bad += 50*sum(not hold.thing.through(v[pick[k]]).any() for k in ("Index*", "Middle*"))
        if best is None or bad < best[0]:
            best = bad, x, near, deep
        if bad < 1.:
            break
    bad, x, near, deep = best
    hold.gaps = dict(zip(pick, near.round(2).tolist()))
    if kind == "取っ手":
        v = (f.points(x[:7])@R.T-mm_to_m(x[7:]))@to.T+q["at"]
        if not all(hold.thing.through(v[pick[k]]).any() for k in ("Index*", "Middle*")):
            refuse("指が取っ手の輪を通りません", ["取っ手の大きい物に替える", "胴を持つ（持ち方 円筒）"], "手首."+side)
    if -deep.min() > DEEP or (near > CONTACT).any():
        refuse(f"{kind}の持ち方で、指が物に合いません（すき間 {near.max():.1f} mm、入り込み {max(-deep.min(), 0):.1f} mm）", ["物の大きさか持ち方を替える"], "手首."+side)
    return R, mm_to_m(x[7:]), x[:7], near


def wanted(hold, side):
    """触れさせる部位。箱の縁の近くを持つ大きい手では、手のひらは箱の手前へ外れるので、指だけではさむ"""
    want = dict(FORM[hold.kind]["want"])
    if hold.kind == "両手":
        q = hold.hands[side]
        if q["at"]@direction(q["yaw"])-hold.thing.extent(q["yaw"])[0] < .036:
            want.pop("Hand")
    return want


def spread(kind, angles):
    """近づくときの、開いた手の形"""
    a = np.array(angles, float)
    if kind == "取っ手":
        return np.r_[.8*a[0], a[1], 16., 20., 25., 31., 37.]
    if kind == "平たい":
        return np.r_[a[0], a[1], a[2]-30., np.maximum(a[3:]-6., 0)]
    return np.r_[a[:3]*.6, np.maximum(a[3:]-4., 0)]


def measure(hand, hold, vertices, track):
    """握っている間の、手の面と物のすき間・入り込み・ずれ。vertices (F,n,3) 世界 m、track [秒,x,y,z,向き,倍率]"""
    side = hand.side
    R = deg(Z, track[:, 4])
    local = (vertices-track[:, None, 1:4])@R
    sdf = np.stack([hold.thing.sdf(v) for v in local])
    gap = np.stack([sdf[:, i].min(1) for i in hand.groups], 1)
    pick = Fingers(hand).pick(wanted(hold, side))
    near = {k: m_to_mm(sdf[:, i].min(1)) for k, i in pick.items()}
    inside = None
    if hold.kind == "取っ手":
        only = hold.thing.handle["番号"]
        near = {k: m_to_mm(np.array([hold.thing.sdf(v[i], only).min() for v in local])) for k, i in pick.items()}
        inside = {k: int(hold.thing.through(local[:, pick[k]]).any(1).sum()) for k in ("Index*", "Middle*")}
    # 向かい合い。取っ手と平たい物は親指と指、両手は手のひらどうし（もう片方の手と組で見る）
    to = lambda i, f: local[f, i[sdf[f, i].argmin()]]
    along = deg(Z, hold.hands[side]["yaw"])
    side_of = lambda v: v@along
    face = 180.
    if hold.kind != "両手":
        ax = 2 if hold.kind == "平たい" else 1
        c = side_of(hold.hands[side]["at"])[ax]
        got = [(side_of(to(pick["Thumb"], f))[ax]-c, side_of(to(pick["Index" if ax == 2 else "Index*"], f))[ax]-c) for f in range(len(local))]
        face = 180. if all(a*b < 0 for a, b in got) else 0.
    anchor = np.array([i[sdf[0, i].argmin()] for i in pick.values()])
    slip = m_to_mm(np.linalg.norm(local[:, anchor]-local[0, anchor], axis=2)).max()
    deep = float(max(0, -m_to_mm(sdf.min())))
    worst, vi = np.unravel_index(sdf.argmin(), sdf.shape)
    miss = max(float(v.max()) for v in near.values())
    loop = inside is None or min(inside.values()) == len(local)
    return dict(指が輪を通る=None if inside is None else loop, min_opposition_deg=face, held_frames=len(local), opposed_frames=len(local) if face else 0, max_depth_mm=deep, max_drift_mm=float(slip), max_gap_mm=round(miss, 2),
                worst=dict(frame=int(worst), part=hand.refs[vi][0], vertex=hand.refs[vi][1]), gap_mm={k: m_to_mm(gap[:, i]).round(4).tolist() for i, k in enumerate(GROUPS)},
                ok=bool(loop and face >= 80 and deep <= DEEP and slip <= SLIP and miss <= CONTACT))
