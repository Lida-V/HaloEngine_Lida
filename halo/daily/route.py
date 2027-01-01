# Copyright (c) 2026 Lida
"""目的と家具・物・相手から、手順、足の置き場、時刻を決める。

長さは m、位置は場面の世界座標（人物は向き 0 で −Y を向く）。中の計算は骨格軸（前 +X・左 +Y）で行う。
届かないときは、立つ所を変える → 手順を変える、の順に案を探し、見つからなければ部位と足りない長さを返す。
"""
from copy import deepcopy
import heapq
import math
import numpy as np

from ..move import act, daily, gait
from ..move.shape import of, stand as stand_drop
from ..move.tools import *

PURPOSE = {
    "座って休む": ["近づく:椅子", "座る", "立つ"],
    "座って取って渡す": ["近づく:椅子", "座る", "取る", "渡す", "立つ"],
    "取って渡す": ["近づく:物", "取る", "渡す"],
    "取って運んで渡す": ["近づく:物", "取る", "近づく:相手", "渡す"],
    "取ってから座って渡す": ["近づく:物", "取る", "近づく:椅子", "座る", "渡す", "立つ"],
}
DOES = ("近づく", "座る", "取る", "渡す", "立つ")
KNEE = .60                                # 座面がひざの高さのこの割合より低い椅子では、手で支えて立ち座りする【仮】
LEAN_MAX = 48.                             # これを超える前傾が要る椅子では、手で支える【仮】
SINK = 0., .06, .12, .18, .24              # 立ったまま低い物を取るときに、ひざを曲げて腰を落とす量 m
MEET = .96                                 # 取っ手・平たい物・箱を渡す高さ m。ひじの少し下【仮】
WRIST = 34.                                # 物の向きに合わせて、手首を横へ曲げてよい角度 度。人の可動域（親指側20・小指側30 前後）と前腕のひねりの分【仮】
REACH_LEAN = 50.                           # 物へ手を伸ばすときの前傾の上限 度【仮】
ARM = .915                                 # 腕の長さのうち、無理なく使う割合【仮】
BACK = .185                               # 深く座ったときの、腰の骨から背もたれの面まで【仮】
CALF = .030                                # ふくらはぎと座面の前の縁のすき間【仮】
TURN_ROOM = .17                            # 椅子の前で向き直るときに空ける距離【仮】
BODY = .15                                 # 歩く道と家具の間に空ける、体の半分の幅【仮】
BY_KNEE = {"割合": .90, "浮かせるm": .05, "越すm": .12}      # 座る・立つ間に手を通すひざの上。股関節からの割合、ももの面からの高さ、移る途中で上へ越す量【仮】
SECONDS = dict(始まり=.35, 見る=.45, 伸ばす=.80, 握る=.35, 持ち上げる=.72, 運ぶ=.75, 重なり=.50, 離す=.32, 戻す=.80, 終わり=.70)


class Unreachable(ValueError):
    """届かない・支えられない条件。part: 部位、short_m: 足りない長さ、plans: 代わりの案"""
    def __init__(self, text, part=None, short_m=None, plans=()):
        super().__init__(text+("　案："+"／".join(plans) if plans else ""))
        self.part, self.short_m, self.plans = part, short_m, list(plans)


def number(x, lo, hi, name):
    if type(x) not in (int, float) or not math.isfinite(x) or not lo <= x <= hi:
        raise ValueError(f"日常動作の {name} は {lo}〜{hi} の数値で指定してください")
    return float(x)


def table(x, keys, name, need=()):
    if not isinstance(x, dict) or set(x)-set(keys) or set(need)-set(x):
        raise ValueError(f"日常動作の {name} に使える項目は {'・'.join(keys)}"+(f"（{'・'.join(need)} は必須）" if need else ""))
    return x


def point(x, n, name):
    if not isinstance(x, list) or len(x) != n:
        raise ValueError(f"日常動作の {name} は {n} 個の数値です")
    return [number(v, -600, 600, name) for v in x]


def validate(q):
    """指示の検査。場面を組み立てる前に呼ぶ。戻り値は既定値を補った写し"""
    q = deepcopy(table(q, ("目的", "流れ", "開始", "椅子", "物", "利き手", "相手", "手の支え", "速さ", "届かないとき", "名前"), "項目"))
    if ("目的" in q) == ("流れ" in q):
        raise ValueError("日常動作は、目的か流れのどちらか一つを指定してください")
    if "目的" in q:
        if q["目的"] not in PURPOSE:
            raise ValueError("目的は "+"・".join(PURPOSE)+" から指定してください")
        q["流れ"] = list(PURPOSE[q["目的"]])
    flow = q["流れ"]
    if not isinstance(flow, list) or not flow or not all(isinstance(v, str) for v in flow):
        raise ValueError("流れは 近づく:椅子・座る・取る・渡す・立つ の並びで指定してください")
    seated = held = done = False
    for v in flow:
        do, _, to = v.partition(":")
        if do not in DOES or (to and (do != "近づく" or to not in ("椅子", "物", "相手"))) or do == "近づく" and not to:
            raise ValueError(f"流れの {v} は使えません")
        if do == "近づく" and seated or do == "座る" and seated or do == "立つ" and not seated:
            raise ValueError(f"流れの順番が合いません（{v} の前に、座っているか立っているかを確認してください）")
        if do == "取る" and (held or done) or do == "渡す" and not held:
            raise ValueError("物は1つを1回だけ、取ってから渡します")
        seated = seated or do == "座る"
        seated = seated and do != "立つ"
        held = held or do == "取る"
        if do == "渡す":
            held, done = False, True
    if held:
        raise ValueError("取った物は、流れの中で渡してください")
    does = [v.partition(":")[0] for v in flow]
    for key, use in (("椅子", "座る" in does), ("物", "取る" in does), ("相手", "渡す" in does)):
        if use != (key in q):
            raise ValueError(f"{key} の指定が"+("必要です" if use else "要らない流れです"))
    s = q["開始"] = table(q.get("開始", dict(m=[0., 0.])), ("m", "向き"), "開始", ("m",))
    s["m"], s["向き"] = point(s["m"], 2, "開始m"), number(s.get("向き", 0.), -720, 720, "開始の向き")
    if "椅子" in q:
        c = table(q["椅子"], ("物", "向き", "深さm", "背", "休む秒"), "椅子", ("物",))
        c["背"] = c.get("背", "自動")
        if c["背"] not in ("自動", "使う", "使わない"):
            raise ValueError("椅子の背は 自動・使う・使わない")
        if "休む秒" in c:
            number(c["休む秒"], 0, 30, "休む秒")
        c["向き"] = number(c.get("向き", 0.), -720, 720, "椅子の向き")
        if "深さm" in c:
            number(c["深さm"], .08, .6, "座る深さ")
    if "物" in q:
        o = table(q["物"], ("道具", "質量kg", "握り中心m", "握り半径m", "指", "持ち方"), "物", ("道具", "質量kg"))
        number(o["質量kg"], .01, 3., "質量kg")
        by_hand = "握り中心m" in o and "握り半径m" in o             # 円筒の持つ所を数で指定。無ければ、形から持ち方を決める
        o["持ち方"] = o.get("持ち方", "円筒" if by_hand else "自動")
        if o["持ち方"] not in ("自動", "円筒", "取っ手", "平たい", "両手"):
            raise ValueError("持ち方は 自動・円筒・取っ手・平たい・両手")
        if ("握り中心m" in o) != ("握り半径m" in o) or by_hand and o["持ち方"] != "円筒":
            raise ValueError("握り中心m と 握り半径m は、持ち方が円筒のときに2つとも書きます。書かなければ、物の形から決めます")
        if by_hand:
            number(o["握り半径m"], .018, .05, "握り半径m")
            point(o["握り中心m"], 3, "握り中心m")
        o.setdefault("指", "自然")
    q["利き手"] = q.get("利き手", "右")
    if q["利き手"] not in ("右", "左"):
        raise ValueError("利き手は 右・左")
    if "相手" in q:
        p = table(q["相手"], ("名前", "m", "向き", "手", "握り中心m"), "相手", ("m",))
        p["m"] = point(p["m"], 2, "相手m")
        p["名前"], p["手"] = p.get("名前", "相手"), p.get("手", "右")
        if p["手"] not in ("右", "左") or not isinstance(p["名前"], str) or not p["名前"].strip():
            raise ValueError("相手の手は 右・左、名前は文字で指定してください")
        if p.get("向き") is not None:
            number(p["向き"], -720, 720, "相手の向き")
        if "握り中心m" in p:
            point(p["握り中心m"], 3, "相手の握り中心m")
    q["手の支え"] = q.get("手の支え", "自動")
    if q["手の支え"] not in ("自動", "使う", "使わない"):
        raise ValueError("手の支えは 自動・使う・使わない")
    q["届かないとき"] = q.get("届かないとき", "直す")
    if q["届かないとき"] not in ("直す", "止める"):
        raise ValueError("届かないときは 直す・止める")
    q["速さ"] = number(q.get("速さ", .9), .4, 1.3, "歩く速さ")
    return q


def skel(p):
    """世界 → 骨格軸の m"""
    p = np.asarray(p, float)
    return np.concatenate([-p[..., 1:2], p[..., :1], p[..., 2:]], -1)


def world(p):
    p = np.asarray(p, float)
    return np.concatenate([p[..., 1:2], -p[..., :1], p[..., 2:]], -1)


def meshes(stage):
    """家具・物の部品。動く物がある場面では、動く前の形を使う"""
    return getattr(stage.world, "track_parts", None) or {p.name: p for p in stage.world.parts}


def ground(stage):
    """人物の足元の高さ。中の計算は、ここを 0 とする"""
    return float(stage.height(0., 0.))


def boxes(stage):
    """床に置かれた家具の、上から見た箱（骨格軸の m）と高さ"""
    out, parts, floor = {}, meshes(stage), ground(stage)
    for o in stage.world.objects:
        v = np.concatenate([parts[n].V[a:b] for n, a, b in o["spans"]]) if o["spans"] else np.zeros((0, 3))
        if len(v):
            v = skel(v)-[0, 0, floor]
            out[o["key"]] = v.min(0), v.max(0)
    return out


def seat_of(stage, key):
    """物の面から座面を読む。上を向いた面を高さで分け、.20〜.75 m でいちばん広い高さを座面とする"""
    o = next((o for o in stage.world.objects if o["key"] == key), None)
    if o is None:
        raise ValueError(f"椅子 {key} が場面にありません")
    tri, parts = [], meshes(stage)
    for n, a, b in o["spans"]:
        p = parts[n]
        tri.append(p.V[p.T[(p.T >= a).all(1) & (p.T < b).all(1)]])
    q = skel(np.concatenate(tri))-[0, 0, ground(stage)]
    c = np.cross(q[:, 1]-q[:, 0], q[:, 2]-q[:, 0])
    size = np.linalg.norm(c, axis=1)/2
    up = np.abs(c[:, 2]) > .98*2*np.maximum(size, 1e-12)
    z = q[:, :, 2].mean(1)
    m = up & (z > .20) & (z < .75)
    if not m.any():
        raise ValueError(f"椅子 {key} に、座れる高さ（0.20〜0.75 m）の平らな面がありません")
    level = np.round(z[m], 2)
    area = {h: size[m][level == h].sum() for h in set(level)}
    best = max(h for h in area if area[h] > .6*max(area.values()))      # 板の表・裏と脚の上端が並ぶので、広い面のうち上を採る
    top = z[m][level == best].max()
    v = q[m][level == best].reshape(-1, 3)
    if np.ptp(v[:, 0]) < .22 or np.ptp(v[:, 1]) < .22:
        raise ValueError(f"椅子 {key} の座面が小さすぎます（{np.ptp(v[:, 0]):.2f}×{np.ptp(v[:, 1]):.2f} m）")
    return dict(低=v.min(0)[:2], 高=v.max(0)[:2], 上=float(top))


def chair_of(stage, key, seat, yaw):
    """座面のまわりの、背もたれとひじ掛け。座る人の前 d に沿った値と、左 s に沿った値で返す
    背 dict(面=体の当たる面, 低, 高)、ひじ {側: dict(左右, 前後=(奥, 手前), 上)}"""
    from . import check
    r = np.radians(yaw)
    d, s = np.array([np.cos(r), np.sin(r)]), np.array([-np.sin(r), np.cos(r)])
    corner = np.array([[x, y] for x in (seat["低"][0], seat["高"][0]) for y in (seat["低"][1], seat["高"][1])])
    front, back = (corner@d).max(), (corner@d).min()
    mid, half = (corner@s).mean(), np.ptp(corner@s)/2
    floor, rows = ground(stage), []
    for k, _, _, lo, hi in check.solids(stage):
        if k == key:
            v = skel(np.array([[x, y, z] for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])]))-[0, 0, floor]
            rows.append((v[:, :2]@d, v[:, :2]@s, v[:, 2]))
    behind = [(f.max(), z.min(), z.max()) for f, w, z in rows
              if f.max() < back+.30*(front-back) and z.max() > seat["上"]+.18 and np.ptp(w) > .5*half and np.ptp(z) > .05 and z.min() > seat["上"]-.05]
    rest = None if not behind else dict(面=float(max(v[0] for v in behind)), 低=float(min(v[1] for v in behind)), 高=float(max(v[2] for v in behind)))
    arms = {}
    for f, w, z in rows:
        x = (w.max()+w.min())/2-mid
        if seat["上"]+.10 < z.max() < seat["上"]+.34 and np.ptp(f) > .16 and abs(x) > .55*half and np.ptp(w) < .16:
            arms["L" if x > 0 else "R"] = dict(左右=float((w.max()+w.min())/2), 前後=(float(f.min()), float(f.max())), 上=float(z.max()), 内=float(np.abs(w-mid).min()))
    return rest, arms if len(arms) == 2 else {}


class Reach:
    """この体の、立った・座った姿勢から手がどこまで届くか"""
    def __init__(self, rig, scale, side, grip, offset=None):
        """offset: 手首から持つ所まで m（手の枠。前・左・上）。無ければ、円筒を横から握る形"""
        self.rig, self.scale, self.side, self.g = rig, scale, side, 1 if side == "L" else -1
        i = {n: rig.i[n+"."+side] for n in ("UpperArm", "Forearm", "Hand", "Middle1")}
        H = rig.H
        self.shoulder = i["UpperArm"]
        self.arm = (np.linalg.norm(H[i["Forearm"]]-H[i["UpperArm"]])+np.linalg.norm(H[i["Hand"]]-H[i["Forearm"]]))*scale
        self.palm = np.linalg.norm(H[i["Middle1"]]-H[i["Hand"]])*scale*.86
        self.off = grip+.014
        self.offset = offset
        self.lean = np.arange(0., REACH_LEAN+1, 2.)
        self.twist = np.arange(-28., 29., 7.)
        self.memo = {}

    def shoulders(self, B, yaw, hip=None):
        """傾き×ひねりごとの肩の位置 m (n,k,3)。hip: 座っているときの腰 (x, y, 高さ) 骨格の単位"""
        a = np.radians(yaw)
        turn = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
        B = np.asarray(B, float)
        near = None if hip is None else np.r_[(np.asarray(hip[:2])-B/self.scale)@turn, hip[2]]
        key = None if hip is None else tuple(np.round(near, 5))
        if key not in self.memo:
            self.memo[key] = self._shoulders(near)
        L, T, sink, S = self.memo[key]
        return L, T, sink, np.c_[S[:, :2]@turn.T+B, S[:, 2]]

    def _shoulders(self, hip):
        """基準点を原点、向きを 0 に置いた体の、肩の位置"""
        B, yaw = np.zeros(2), 0.
        L, T, S = (v.ravel() for v in np.meshgrid(self.lean, self.twist, SINK if hip is None else (0.,), indexing="ij"))
        n, rig, sh = len(L), self.rig, of(self.rig)
        A = {s: daily.ankle(sh, np.asarray(B)/self.scale, yaw, s) for s in "LR"}
        foot = {s: (yaw, 0., 0.) for s in "LR"}
        # 伸ばした腕の重さとつり合うように、体は後ろへ下がる
        arms = {s: np.tile((62., 10., 28.) if s == self.side else (6., 9., 16.), (n, 1)) for s in "LR"}
        bow = L+(daily.SEATED_LEAN if hip is not None else 1.)
        base = daily.posture(rig, n, .02, np.full(n, yaw), bow, T, arms, foot, bow*.8-(daily.SEATED_TILT if hip is not None else 0.))
        P0 = rig.H[rig.i["Pelvis"]]
        feet = {s: np.tile(np.r_[A[s], sh.ankle], (n, 1)) for s in "LR"}
        goal = np.mean([daily.sole_point(sh, A[s], yaw, daily.MID) for s in "LR"], 0)
        pel = np.tile((np.r_[goal, P0[2]-stand_drop(rig)] if hip is None else np.asarray(hip))-P0, (n, 1))-Z*S[:, None]/self.scale
        body = daily.Body(rig, self.scale)
        for _ in range(5 if hip is None else 1):
            G = dict(base)
            legs(rig, G, pel, feet)
            D, P = rig.fk(G, pel)
            if hip is None:
                pel[:, :2] += goal-body.com(D, P)[:, :2]
        return L, T, S, P[self.shoulder]*self.scale

    def costs(self, goal, B, yaw, hip=None, way=None):
        """傾き×ひねりごとの (傾き, ひねり, 沈み, 届くか, 無理の大きさ, 肩から手首まで m, 前にあるか)。way: 決まっている手の向き 度"""
        L, T, sink, S = self.shoulders(B, yaw, hip)
        r = np.radians(yaw+T)
        f = np.stack([np.cos(r), np.sin(r), 0*r], 1)
        s = np.stack([-np.sin(r), np.cos(r), 0*r], 1)
        if self.offset is None:
            wrist = np.asarray(goal)-f*self.palm+s*self.g*self.off
        else:
            w = r if way is None else np.full(len(r), np.radians(way))
            wrist = np.asarray(goal)-np.stack([np.cos(w), np.sin(w), 0*w], 1)*self.offset[0]-np.stack([-np.sin(w), np.cos(w), 0*w], 1)*self.offset[1]-Z*self.offset[2]
        v = wrist-S
        far = np.linalg.norm(v, axis=1)
        ok = (far < ARM*self.arm) & (far > .30*self.arm) & ((v*f).sum(1) > .02)
        front = (v*f).sum(1) > .02
        cost = L*L/70+900*sink*sink+.55*np.abs(T)+90*np.maximum(goal[2]-S[:, 2]-.02, 0)+40*np.abs(far/self.arm-.74)+14*np.abs((v*s).sum(1)/self.arm)
        if way is not None:                       # 手首を横へ曲げて合わせる分
            bend = np.abs((way-yaw-T+180) % 360-180)
            ok, cost = ok & (bend < WRIST), cost+.012*bend**2
        return L, T, sink, ok, cost, far, front

    def solve(self, goal, B, yaw, hip=None, way=None):
        """握り中心 goal m へ届く、いちばん楽な (傾き, ひねり, 無理の大きさ, 腰を落とす m)。届かなければ (None, 足りない m)"""
        L, T, sink, ok, cost, far, front = self.costs(goal, B, yaw, hip, way)
        if not ok.any():
            return None, max(float((far[front]-ARM*self.arm).min()), .001) if front.any() else float("inf")
        k = int(np.where(ok, cost, np.inf).argmin())
        return (float(L[k]), float(T[k]), float(cost[k]), float(sink[k])), 0.


class Both:
    """両手で持つ物へ、左右の手が一緒に届くか"""
    def __init__(self, hands):
        self.hands = hands

    def solve(self, goals, B, yaw, hip=None, way=None):
        L, T, sink, ok, cost, far, front = self.hands["L"].costs(goals["L"], B, yaw, hip, way)
        _, _, _, ok2, cost2, far2, front2 = self.hands["R"].costs(goals["R"], B, yaw, hip, way)
        ok, cost, front = ok & ok2 & (np.abs(T) < 1), cost+cost2, front & front2
        if not ok.any():
            most = np.maximum(far, far2)[front]
            return None, max(float((most-ARM*self.hands["L"].arm).min()), .001) if len(most) else float("inf")
        k = int(np.where(ok, cost, np.inf).argmin())
        return (float(L[k]), float(T[k]), float(cost[k]), float(sink[k])), 0.


def clear(p, obstacles, room):
    return all(np.any(p < lo[:2]-room) or np.any(p > hi[:2]+room) for lo, hi in obstacles)


def path(a, b, obstacles, room=BODY):
    """家具をよけた折れ線。端の点は、家具のすぐそばでもよい"""
    def free(p, q):
        n = max(2, int(np.linalg.norm(q-p)/.02))
        u = np.linspace(0, 1, n+1)[:, None]
        line = p+(q-p)*u
        for lo, hi in obstacles:
            near = min(room, *(max(0., float(np.linalg.norm(np.maximum(np.maximum(lo[:2]-e, e-hi[:2]), 0)))-1e-6) for e in (a, b)))
            if np.all((line > lo[:2]-near+1e-9) & (line < hi[:2]+near-1e-9), 1).any():
                return False
        return True
    nodes = [np.asarray(a, float), np.asarray(b, float)]
    for lo, hi in obstacles:
        r = room+.03
        nodes += [p for x in (lo[0]-r, hi[0]+r) for y in (lo[1]-r, hi[1]+r) if clear(p := np.array([x, y]), obstacles, room)]
    far, back, heap = {0: 0.}, {}, [(0., 0)]
    while heap:
        d, i = heapq.heappop(heap)
        if i == 1:
            out = [1]
            while out[-1]:
                out.append(back[out[-1]])
            return [nodes[j] for j in out[::-1]]
        if d > far[i]:
            continue
        for j in range(len(nodes)):
            w = d+float(np.linalg.norm(nodes[j]-nodes[i]))+.15*(j > 1)
            if j != i and w < far.get(j, 1e9) and free(nodes[i], nodes[j]):
                far[j], back[j] = w, i
                heapq.heappush(heap, (w, j))
    raise Unreachable("家具にふさがれて、そこまで歩く道がありません", "足", plans=["家具の間を 0.3 m 以上空ける"])


def turned(a, b):
    """a から b への、近い側の回り"""
    return (b-a+180.) % 360.-180.


class Walk:
    """足を交互に置く列を作る。向きを変える所では、開く側の足から大きく、閉じる側は小さく回す"""
    def __init__(self, rig, scale, speed):
        self.rig, self.scale, self.sh, self.speed = rig, scale, of(rig), speed
        self.c = act.cycle(rig, scale, speed, "walk")
        self.half = self.c.T/2
        self.step = self.c.S/2*scale

    def go(self, t0, start, goal, line, first=None, back=None):
        """start・goal: (点 m, 向き)。back: 向き直った後に、向きを変えずに下がる所。戻り値は daily の「歩く」の段"""
        rows, side = [], None
        t = t0+.42+(1-self.c.duty)*self.c.T
        B, yaw = np.asarray(start[0], float), float(start[1])
        def put(B, yaw, a):
            nonlocal t, side
            xy = daily.ankle(self.sh, B/self.scale, yaw, side)*self.scale
            rows.append(dict(側=side, 着く=round(t, 5), 足首m=[round(float(v), 6) for v in xy], 向き=round(float(yaw), 4), 歩幅=round(float(a), 4)))
            t += self.half
            side = "R" if side == "L" else "L"
        def turn(B, yaw, to, last):
            nonlocal side
            left = turned(yaw, to)
            if abs(left) < 3 and not last:
                return yaw
            if side is None:
                side = first or ("L" if left >= 0 else "R")
            end = yaw+left
            while abs(end-yaw) > .01:
                opens = (side == "L") == (end > yaw)
                yaw += float(np.clip(end-yaw, -46., 46.) if opens else np.clip(end-yaw, -16., 16.))
                put(B, yaw, .36)
            return yaw
        for p, q in zip(line, line[1:]):
            q = np.asarray(q, float)
            far = float(np.linalg.norm(q-B))
            if far < .06:
                continue
            to = float(np.degrees(np.arctan2(*(q-B)[::-1])))
            short = far < .30          # 近い所へは、向きを変えずに踏み替えて寄る
            if not short:
                yaw = turn(B, yaw, to, False)
            if side is None:
                move = (q-B)@np.array([-np.sin(np.radians(yaw)), np.cos(np.radians(yaw))])
                side = first or ("L" if move >= 0 else "R")
            n = max(1, int(np.ceil(far/self.step-.25))) if short else max(2, int(np.ceil(far/self.step+.75)))
            w = np.ones(n)
            if n > 1:
                w[0], w[-1] = .62, .72
            at = np.cumsum(w/w.sum())
            size = np.clip(far*(w/w.sum())/self.step, .22 if short else .3, 1.)
            for u, a in zip(at, size):
                put(B+(q-B)*u, yaw, a)
            B = q
        end = float(goal[1])
        yaw = turn(B, yaw, end, True)
        if back is not None:
            far = np.asarray(back, float)-B
            for u in (.62, 1.):
                if side is None:
                    side = first or "R"
                put(B+far*u, yaw, .32)
            goal = np.asarray(back, float), goal[1]
        if not rows:
            return None, t0, start
        # 最後の位置と向きへ、両足をそろえる
        for k in range(2):
            last = {r["側"]: r for r in rows}
            want = daily.ankle(self.sh, np.asarray(goal[0])/self.scale, yaw, side)*self.scale
            r = last.get(side)
            if r is None or abs(r["向き"]-yaw) > .05 or np.linalg.norm(np.array(r["足首m"])-want) > .004:
                put(np.asarray(goal[0], float), yaw, .30)
            else:
                break
        stop = rows[-1]["着く"]+.50
        return dict(種="歩く", 時=[round(t0, 5), round(stop, 5)], 速さ=self.speed, 向き=round(yaw, 4), 歩=rows), stop, (np.asarray(goal[0], float), yaw)


class Planner:
    def __init__(self, stage, q, *, seat_drop=None, pause=None):
        """seat_drop: 腰の骨から、座ったときのお尻の下の面まで m。pause: 役ごとの間の秒（acting.tempo）"""
        self.pause = pause or {}
        self.s, self.q = stage, q
        self.rig, self.scale, self.sh = stage.rig, stage.scale, of(stage.rig)
        self.drop = seat_drop
        self.box = boxes(stage)
        self.notes = list(getattr(stage, "said", ()))
        self.tuck = getattr(stage, "tuck", None) or set()
        for do, sd in sorted(self.tuck):
            self.notes.append(f"{do}間、{'左' if sd == 'L' else '右'}手が隣の台に当たるので、{'体の前へ寄せます' if do == '座る' else '腕を前へ伸ばして立ちます'}")
        self.tool = q.get("物")
        self.side = "R" if q["利き手"] == "右" else "L"
        self.g = 1 if self.side == "L" else -1
        self.hold = getattr(stage, "holding", None) if self.tool else None              # 円筒でない物の持ち方（grips.Hold）
        self.both = self.hold is not None and self.hold.kind == "両手"
        if self.hold is None:
            self.reach = Reach(self.rig, self.scale, self.side, self.tool["握り半径m"] if self.tool else .03)
        if self.tool:
            if self.tool["道具"] not in self.box:
                raise ValueError(f"物 {self.tool['道具']} が場面にありません")
            lo, hi = self.box[self.tool["道具"]]
            self.rest = np.r_[(lo[:2]+hi[:2])/2, lo[2]]
            if self.hold is None:
                self.grip = self.rest+[0, 0, self.tool["握り中心m"][2]]
            else:
                self.turn = self.hold.thing.turn
                self.rest = skel(self.hold.thing.base)-[0, 0, ground(stage)]
                hands = {sd: Reach(self.rig, self.scale, sd, 0., self.s.grip(sd)[1][1]) for sd in self.hold.hands}
                self.reach = Both(hands) if self.both else hands[self.side]
                self.goals = {sd: self.rest+self.hold.point(sd, self.turn) for sd in self.hold.hands}
                self.grip = np.mean(list(self.goals.values()), 0)
                self.way = self.hold.way(self.side, self.turn)
        small = {self.tool["道具"]} if self.tool else set()
        self.solid = [(lo, hi) for k, (lo, hi) in self.box.items() if k not in small and lo[2] < 1.2]
        if "椅子" in q:
            self.seat = self._seat(q["椅子"])
        if "相手" in q:
            self._partner(q["相手"])

    def _seat(self, c):
        """座る深さと足の置き場。前傾が無理のない範囲で、ふくらはぎが座面の縁に当たらない所を選ぶ"""
        f = seat_of(self.s, c["物"])
        yaw = c["向き"]
        r = np.radians(yaw)
        d, side = np.array([np.cos(r), np.sin(r)]), np.array([-np.sin(r), np.cos(r)])
        corner = np.array([[x, y] for x in (f["低"][0], f["高"][0]) for y in (f["低"][1], f["高"][1])])
        front, back = (corner@d).max(), (corner@d).min()
        mid = (corner@side).mean()
        depth = front-back
        if depth < .22:
            raise Unreachable(f"座面の奥行き {depth:.2f} m では浅すぎて座れません", "腰", plans=["奥行きのある椅子に替える"])
        calf = self.sh.limb["LowerLeg"]*self.scale
        rest, arms = chair_of(self.s, c["物"], f, yaw)
        if c["背"] == "使う" and rest is None:
            raise ValueError(f"椅子 {c['物']} に、もたれる背がありません")
        lie = rest is not None and (c["背"] == "使う" or c["背"] == "自動" and not {"取る", "渡す"} & set(self.q["流れ"]))      # 座っている間に何もしない流れ
        wall = None if rest is None else rest["面"]          # 背もたれの面。使わなくても、裾は後ろへ抜けられない
        rows, short = [], []
        rel = {s: (daily.ankle(self.sh, np.zeros(2), yaw, s), yaw) for s in "LR"}
        back_of = {w: daily.hip_back(self.rig, self.scale, rel, yaw, (f["上"]+self.drop)/self.scale, w) for w in (daily.HEEL, daily.HEEL_HANDS)}
        for deep in [c["深さm"]] if "深さm" in c else np.arange(.10, min(.22, depth-.10)+.001, .02):
            hip = np.r_[d*(front-deep)+side*mid, f["上"]+self.drop]
            for far in np.arange(deep, deep+.24, .01):
                B = d*(front-deep+far)+side*mid
                A = daily.ankle(self.sh, B/self.scale, yaw, "L")*self.scale
                if not CALF <= A@d-calf-front < CALF+.05:
                    continue
                for where in (daily.HEEL, daily.HEEL_HANDS):
                    lean, miss = daily.lean_for(*back_of[where], float((hip[:2]-B)@d)/self.scale, self.scale)
                    if lean is None:
                        short.append(miss)
                    elif lean <= LEAN_MAX:
                        rows.append((abs(lean-38.)-160*deep+(60 if where != daily.HEEL else 0), float(far), lean, where, B, hip))
        if not rows:
            miss = min((v for v in short if v is not None), default=None)
            raise Unreachable(f"座面の高さ {f['上']:.2f} m へは、体の重さを足の上に保ったまま腰を下ろせません", "腰", miss,
                              ["座面を高くする", "浅く座る（深さm を小さくする）"])
        _, far, lean, where, B, hip = min(rows, key=lambda v: v[0])
        knee = self.rig.H[self.rig.i["LowerLeg.L"], 2]*self.scale
        low = where != daily.HEEL or f["上"] < KNEE*knee
        hands = self.q["手の支え"] == "使う" or low
        if low and self.q["手の支え"] == "使わない":
            raise Unreachable(f"座面の高さ {f['上']:.2f} m では、手で支えずに立ち座りできません", "腰", None, ["手の支えを 自動 にする", "座面を高くする"])
        if hands and self.q["手の支え"] != "使う":
            self.notes.append(f"座面が低い（{f['上']:.2f} m）ので、座面の縁に手をついて立ち座りします")
        half = ((corner@side).max()-(corner@side).min())/2
        if arms:
            wide = 2*(self.sh.hip+.104*self.sh.leg)*self.scale          # 股関節の幅＋ももの太さ
            inner = sum(v["内"] for v in arms.values())
            if inner < wide:
                raise Unreachable(f"ひじ掛けの間 {inner:.2f} m に、腰の幅 {wide:.2f} m が入りません", "腰", wide-inner, ["ひじ掛けの間が広い椅子に替える"])
            if self.q["手の支え"] == "使わない":
                arms = {}
            hands = hands or bool(arms)
        if lie:
            from . import cloth
            # 浅く腰を下ろしてから、背の近くまで座り直す。ひざの裏が座面の縁に当たらない所まで
            H, i = self.rig.H, self.rig.i
            thigh = float(np.linalg.norm(H[i["LowerLeg.L"]]-H[i["UpperLeg.L"]]))*self.scale
            deep = min(hip[:2]@d-rest["面"]-BACK, thigh-.06-(front-hip[:2]@d))
            deep = max(0., round(deep, 3))
            rest = dict(rest, 下がるm=deep, 傾き=cloth.recline(self.s, np.r_[hip[:2]-d*deep, hip[2]], yaw, B, rest))
            if not self.s._daily_back_hit:
                self.notes.append(f"背もたれが遠く、背中が触れません（腰から {hip[:2]@d-deep-rest['面']:.2f} m）")
        return dict(f, 壁=wall, 背=rest if lie else None, ひじ=arms, 腰=hip, 向き=yaw, 立つ所=B, 傾き=lean, 重さ=where, 手=hands, 前=d, 左=side, 前縁=front, 奥縁=back, 半幅=half, 中=mid)

    def _partner(self, p):
        self.other = skel(p["m"])
        self.facing = p.get("向き")

    # 足の置き場の候補
    def stance(self, goal, what, near=None, fixed_yaw=None):
        """goal m へ届く立ち位置を、物のまわりから探す"""
        best, least = None, np.inf
        now = near if near is not None else self.at[0]
        ground = np.asarray(goal[:2])
        for out in np.arange(0, 360, 15.) if fixed_yaw is None else [fixed_yaw]+([] if self.both else [fixed_yaw-15., fixed_yaw+15.]):
            for far in np.arange(.24, .72, .04):
                for turn in (0., 14.*self.g, 28.*self.g):
                    r = np.radians(out)
                    B = ground-far*np.array([np.cos(r), np.sin(r)])
                    yaw = out-turn            # 使う手の側へ物が来るように、体を少し開く
                    if not clear(B, self.solid, .115):
                        continue
                    if self.both and turn:
                        continue
                    a, short = self.reaches(goal, B, yaw)
                    if a is None:
                        least = min(least, short)
                        continue
                    cost = a[2]+9*np.linalg.norm(B-now)+.05*abs(turned(self.at[1], yaw))
                    if best is None or cost < best[0]:
                        best = cost, B, yaw, a
        if best is None:
            z = float(goal[2])
            raise Unreachable(f"{what}（高さ {z:.2f} m）へは、どこに立っても手が届きません", "手首."+self.side,
                              None if not np.isfinite(least) else round(least, 3), ["置き場所を手前の縁へ寄せる", "高さを 0.5〜1.5 m にする"])
        return best[1:]

    def reaches(self, goal, B, yaw, hip=None):
        """置いてある物へ手が届くか。形で手の向きが決まる物は、その向きで"""
        if self.hold is None:
            return self.reach.solve(goal, B, yaw, hip)
        return self.reach.solve(self.goals if self.both else goal, B, yaw, hip, self.way)

    def meet(self, B, yaw, hip):
        """渡す位置。2人の肩の中間で、高さはひじのあたり。両方の手が届く所を選ぶ"""
        p = self.q["相手"]
        side = "R" if p["手"] == "右" else "L"
        far = {}
        if self.hold is None:
            other = Reach(self.rig, self.scale, side, self.tool["握り半径m"])
            zb = p.get("握り中心m", self.tool["握り中心m"])[2]-self.tool["握り中心m"][2]
        else:
            take = self.s.taker
            if take.kind == "円筒":
                other = Reach(self.rig, self.scale, side, self.hold.thing.radius)
            else:
                hands = {sd: Reach(self.rig, self.scale, sd, 0., self.s.grip(sd, take)[1][1]) for sd in take.hands}
                other = Both(hands) if self.both else hands[side]
            zb = 0.
            # 体の向きと物の向きの差は、取ったときのまま。渡すときは、持つ人の正面へ向く
            turn = lambda y, T: self.turn+(y+T)-self.carry_way if self.carry_way is not None else self.turn
        g = 1 if side == "L" else -1
        # 相手は、渡す人を向いて立つ
        c = self.other
        out = np.asarray(hip[:2]) if hip is not None else B
        face = self.facing if self.facing is not None else float(np.degrees(np.arctan2(*(out-c)[::-1])))
        A = c+.33*self.sh.ball*self.scale*np.array([np.cos(np.radians(face)), np.sin(np.radians(face))])
        best, need = None, [np.inf, np.inf]
        dist = float(np.linalg.norm(A-out))
        u = (A-out)/max(dist, 1e-6)
        n = np.array([-u[1], u[0]])
        for mid in (.50, .46, .54, .42, .58, .38, .62):
            for lat in (0., -.06, .06, -.12, .12):
                for z in np.arange(.72, 1.21, .06):
                    H = np.r_[out+u*dist*mid+n*lat, z]
                    seat = None if hip is None else np.asarray(hip)/self.scale
                    if self.hold is None:
                        a, s0 = self.reach.solve(H, B, yaw, seat)
                        b, s1 = other.solve(H+[0, 0, zb], A, face)
                    else:
                        now = turn(yaw, 0.)
                        mid_ = np.mean([self.hold.point(sd, now) for sd in self.hold.hands], 0)
                        at = lambda h: {sd: H-mid_+h.point(sd, now) for sd in h.hands}
                        pts, his = at(self.hold), at(take)
                        a, s0 = self.reach.solve(pts if self.both else H, B, yaw, seat, self.hold.way(self.side, now))
                        b, s1 = other.solve(his if self.both else his[side], A, face, None, None if take.kind == "円筒" else take.way(side, now))
                    need = [min(need[0], s0), min(need[1], s1)]
                    if a is None or b is None:
                        continue
                    cost = a[2]+b[2]+60*abs(mid-.5)+(25*abs(z-1.) if self.hold is None else 160*abs(z-MEET))
                    if best is None or cost < best[0]:
                        best = cost, H, a, b
        if best is None:
            who, short = (p["名前"], need[1]) if need[1] > need[0] else ("渡す人", need[0])
            return None, (who, None if not np.isfinite(short) else max(short, 0.), dist)
        return dict(点=best[1], 自分=best[2], 相手=best[3], 相手の足=A, 相手の向き=face, 相手の手=side, 段差=zb), None

    def plan(self):
        """手順ごとの足の置き場・向き・時刻。届かなければ手順を組み替える"""
        flow = [v.split(":") for v in self.q["流れ"]]
        fix = self.q["届かないとき"] == "直す"
        tried = [flow]
        for _ in range(3):
            self.carry_way = None
            self.at = skel(self.q["開始"]["m"]), self.q["開始"]["向き"]
            try:
                return self._run(flow)
            except Change as c:
                if not fix or c.flow in tried:
                    raise Unreachable(c.text, c.part, c.short, [c.advice]) from None
                self.notes.append(c.text+"　→ "+c.advice)
                flow = c.flow
                tried.append(flow)
        raise Unreachable("手順を組み替えても届きません", "手首."+self.side)

    def _run(self, flow):
        q, S = self.q, SECONDS
        walk = Walk(self.rig, self.scale, q["速さ"])
        t = S["始まり"]
        rest = lambda name: self.pause.get(name, 0.)
        B, yaw = self.at
        feet = {s: [*(daily.ankle(self.sh, B/self.scale, yaw, s)*self.scale), yaw] for s in "LR"}
        m = dict(type="daily", 向き=yaw, 足={s: [round(float(v), 6) for v in x] for s, x in feet.items()}, 段=[], 上体=[], 手={"L": [], "R": []})
        seated, hip, resting = False, None, []
        events, carry, order = {}, {}, []
        kg = self.tool["質量kg"] if self.tool else 0.
        slow = 1+.35*kg/(1+kg)              # 重いほど、持ち上げと運びに時間を掛ける
        rest_hand, by_knee = {}, {}
        thigh = getattr(self.s, "_daily_thigh", None)
        def on_leg(side, share, when, **more):
            """ももの上に手を置く行。share: 股関節 0〜ひざ 1"""
            m["手"][side].append(dict(所="もも", 割合=share, **more, 時=[round(v, 4) for v in when]))
        def knee(side, *when):
            """前かがみの間は、手をひざの上へ回す。体の横からももへまっすぐ移すと、腰から垂れた布を通り抜ける"""
            on_leg(side, BY_KNEE["割合"], when, 厚みm=round((thigh or self.sh.limb["UpperLeg"]*.8*self.scale)+BY_KNEE["浮かせるm"], 5), 越すm=BY_KNEE["越すm"])
        def lap(side, a, sit=None):
            """a から手をももへ。sit は (かがみ始め, 腰が着く) 時刻で、書くとひざを通る"""
            rest_hand[side] = a if sit is None else sit[1]+.30
            by_knee[side] = sit
        def lift_hand(side, b, slow_=.42, stand=None):
            """b までに手をももから離す。stand は (立ち始め, 立ち終わり) 時刻で、書くとひざを通る"""
            if side in rest_hand:
                a, sit = rest_hand.pop(side), by_knee.pop(side, None)
                if sit is None and stand is None and b-a <= 1.:
                    return
                if sit is not None:
                    knee(side, sit[0], sit[0]+.60, sit[1]+.80, sit[1]+.90)
                if stand is not None:
                    knee(side, stand[0]-.05, stand[0], stand[1]-.85, stand[1]+.20)
                    b, slow_ = stand[0]+.35, .35
                on_leg(side, .62 if side == "L" else .66, (a, a+(.62 if sit is None else .50), b-slow_, b), **({"厚みm": round(thigh, 5)} if thigh else {}))
        free = "L" if self.side == "R" else "R"
        for k, (do, *to) in enumerate(flow):
            t0 = t
            if do == "近づく":
                if to[0] == "椅子":
                    goal = self.seat["立つ所"], self.seat["向き"]
                elif to[0] == "物":
                    P, y, _ = self.stance(self.grip, "物 "+self.tool["道具"], B, None if self.hold is None else self.way)
                    goal = P, y
                else:
                    goal = self._near_partner(B)
                back = None
                if to[0] == "椅子":            # すねが当たらないよう、少し手前で向き直ってから下がる
                    pre = goal[0]+self.seat["前"]*TURN_ROOM
                    if np.linalg.norm(B-goal[0]) > .05 and clear(pre, self.solid, .10):
                        back, goal = goal[0], (pre, goal[1])
                line = path(B, goal[0], self.solid)
                row, t, at = walk.go(t, (B, yaw), goal, line, back=back)
                if row:
                    m["段"].append(row)
                    B, yaw = at
            elif do == "座る":
                if self.both and carry:
                    raise Unreachable("両手がふさがったままでは座れません", "手首", plans=["先に渡してから座る", "片手で持てる物に替える"])
                c = self.seat
                if np.linalg.norm(B-c["立つ所"]) > .05 or abs(turned(yaw, c["向き"])) > 3:
                    raise Change("椅子の前に立っていません", "足", None, flow[:k]+[["近づく", "椅子"]]+flow[k:], "椅子の前まで歩いてから座る")
                hip = c["腰"]
                t += rest("座る前")
                a, touch = t+.05, t+.05+1.0+.5*max(0., .44-c["上"])
                end = touch+.85+rest("座った後")
                still = not any(v[0] in ("取る", "渡す") for v in flow[k+1:]) and not carry         # 立つまで手を使わない
                m["段"].append(dict(種="座る", 時=[a, touch, end-rest("座った後")], 腰m=hip.tolist(), 向き=yaw, 傾き=c["傾き"], 重さ=c["重さ"], 傾きの高さm=getattr(self.s, "_daily_tilt", None)))
                for s in "LR":
                    if (do, s) in self.tuck and not (carry and s == self.side):
                        m["手"][s].append(self._front(B, yaw, s, (a-.12, a+.36, touch-.60, touch), .32))
                if c["手"]:
                    kept = self._hands_on_seat(m, a+(.0 if c["ひじ"] else .15), touch-(.30 if c["ひじ"] else .18), touch+.35, touch+.75, carry and self.side)
                    resting = kept if c["ひじ"] and still else []            # ひじ掛けの手は、休む間も置いておく
                for s in "LR":
                    if c["手"] and resting:
                        break
                    if not (carry and s == self.side):
                        lap(s, touch+.05, None if c["手"] else (a, touch))      # 手で支えない椅子では、かがむときからひざに手を添える
                if c["背"] and still:
                    lean_ = dict(種="もたれる", 時=[end-.10, end+.65, None, None], 下がるm=c["背"]["下がるm"], 前=[round(float(v), 6) for v in c["前"]], 傾き=c["背"]["傾き"], 点m=[round(float(v), 5) for v in (*(c["前"]*c["背"]["面"]+c["左"]*c["中"]), min(c["背"]["高"]-.04, c["上"]+.36))])
                    m["段"].append(lean_)
                    end += 1.70
                if still:
                    end += self.q["椅子"].get("休む秒", 1.2 if c["背"] else 0.)
                seated, t = True, end
            elif do == "立つ":
                c = self.seat
                t += rest("立つ前")
                for row in m["段"]:                       # 背から体を起こしてから、立ち始める
                    if row["種"] == "もたれる" and row["時"][2] is None:
                        row["時"] = [*row["時"][:2], t+.70, t+1.42]
                        t += 1.36
                a = t+.05
                off = a+.80+.5*max(0., .44-c["上"])
                end = off+1.05
                m["段"].append(dict(種="立つ", 時=[a, off, end], 傾き=c["傾き"], 重さ=c["重さ"]))
                for s in "LR":
                    lift_hand(s, *(a+.95, .30) if c["ひじ"] else (a+.30,), stand=None if c["手"] else (a, end))      # ひじ掛けに着くまで、手をももから離さない
                if c["手"] and resting:
                    for row in resting:
                        row["時"][2:] = [off+.34, off+.92]
                elif c["手"]:
                    self._hands_on_seat(m, a+.02, a+(.62 if c["ひじ"] else .38), off+.34, off+.92, carry and self.side, .08)
                for s in "LR":
                    if (do, s) in self.tuck and not (carry and s == self.side):          # 腕を前へ伸ばして立つ。ひじが曲がると、外へ張って台に当たる
                        m["手"][s].append(self._front(c["立つ所"], yaw, s, (off+.34, off+.74, off+.88, off+1.53), .85, .80))
                seated, hip, t = False, None, end
            elif do == "取る":
                if "座る" not in [v[0] for v in flow[:k]] and not any(v[0] == "近づく" for v in flow[:k]):
                    pass
                if self.both and any(v[0] == "座る" for v in flow[:k]) != any(v[0] == "立つ" for v in flow[:k]):
                    raise Unreachable("両手で持つ物は、座ったままでは取れません（ひざと机の間を通せない）", "手首", plans=["立って取る（流れを 近づく:物・取る・近づく:相手・渡す にする）"])
                a, short = self.reaches(self.grip, B, yaw, hip/self.scale if seated else None)
                if a is None:
                    if seated:
                        n = max(i for i, v in enumerate(flow[:k]) if v[0] == "座る")
                        head = [v for v in flow[:n] if v != ["近づく", "椅子"]]
                        raise Change(f"座ったままでは物へ {short*1000:.0f} mm 届きません", "手首."+self.side, short,
                                     head+[["近づく", "物"], ["取る"], ["近づく", "椅子"], ["座る"]]+flow[k+1:], "先に物を取ってから座る")
                    raise Change(f"いまの足の位置では物へ {short*1000:.0f} mm 届きません", "手首."+self.side, short,
                                 flow[:k]+[["近づく", "物"]]+flow[k:], "物へ届く所まで足を踏み替える")
                look = t+.05
                reach_ = look+S["見る"]+rest("取る前")
                edge = self._over_edge(B, yaw, hip if seated else None) is not None
                rise = max(0., self.rest[2]-(self.seat["上"] if seated else self.rest[2])-.24)*2.2      # ひざから机までが高いほど、ゆっくり上げる
                touch = reach_+S["伸ばす"]+rest("伸ばす")+(.55+rise if edge else 0.)      # 縁を越える分だけ長く
                lock = touch+S["握る"]*(1+.2*kg)
                up = lock+rest("持ち上げる前")+S["持ち上げる"]*slow
                events["持ち上げ始め"] = lock+rest("持ち上げる前")
                events.update(見る=look, 手を伸ばす=reach_, 触れる=touch, 握る=lock, 持ち上げる=up)
                m["上体"].append(dict(時=[reach_-.08, touch, up-.05, up+.60], 傾き=a[0], ひねり=a[1], 落とすm=a[3], 用="取る"))
                for sd in "LR" if self.both else self.side:
                    lift_hand(sd, reach_+(.80+rise if edge and seated else .30))      # 縁を越える間は、体の側の点に着くまで手をももから離さない（離すと、一度体の横へ落ちる）
                if not seated:                 # 背の低い体では、下げた手が台の高さにある。台の横へ着く前に上げておく
                    came = [v["歩"] for v in m["段"] if v["種"] == "歩く"]
                    for sd in "LR":
                        up_ = self._hang(B, yaw, sd)
                        if up_ is not None:
                            near_ = [w["着く"] for w in (came[-1] if came else ()) if np.linalg.norm(np.asarray(w["足首m"])-self.grip[:2]) < .80]
                            a_ = (near_[0] if near_ else reach_)-1.0
                            use = sd == self.side or self.both
                            end_ = (reach_+.10, reach_+.60) if use else (up+.90, up+1.60)
                            m["手"][sd].append(dict(所="点", 点m=[round(float(v), 5) for v in up_], 指先=round(yaw, 3), 時=[round(v, 4) for v in (a_, a_+.55, *end_)]))
                for sd in ("LR" if self.both else self.side) if edge else "":                       # 体の側でまず上げ、それから縁を越える
                    way_ = self._over_edge(B, yaw, hip if seated else None, sd)
                    if way_ is None:
                        continue
                    near, over = way_
                    for point_, when in ((near, (reach_-.04, reach_+.40+rise, reach_+.42+rise, reach_+.80+rise)), (over, (reach_+.34+rise, reach_+.70+rise, touch+.1, touch+1.2))):
                        m["手"][sd].append(dict(所="点", 点m=[round(float(v), 5) for v in point_], 指先=round(yaw+a[1], 3), 時=[round(v, 4) for v in when]))
                if edge:
                    events["腕の開始"] = touch-.92
                carry = dict(取る向き=yaw+a[1], 座って取る=seated)
                self.carry_way = yaw+a[1]
                t = up+(.35 if flow[k+1][0] != "渡す" else 0.)      # 歩き出す・座る前に、体の前へ引き寄せる
            elif do == "渡す":
                got, why = self.meet(B, yaw, hip if seated else None)
                if got is None:
                    who, short, dist = why
                    text = f"{'座ったまま' if seated else 'いまの足の位置'}では、相手まで {dist:.2f} m あり、{who}の手が"+(f" {short*1000:.0f} mm" if short else "")+"届きません"
                    if seated:
                        raise Change(text, "手首."+self.side, short, flow[:k]+[["立つ"], ["近づく", "相手"], ["渡す"]]+[v for v in flow[k+1:] if v != ["立つ"]], "立って相手へ近づいてから渡す")
                    raise Change(text, "足", short, flow[:k]+[["近づく", "相手"]]+flow[k:], "相手へ近づくまで足を踏み替える")
                begin = t+.02+rest("渡す前")
                across = begin+S["運ぶ"]*slow
                take = across+.10+max(0., rest("受ける前")+rest("受ける手"))      # 相手の手が触れる。相手がためらう間は、差し出したまま待つ
                hold = take+S["握る"]
                give = hold+S["重なり"]+.08*kg      # 両方が持っている時間。重い物ほど長い
                free_ = give+S["離す"]
                back = free_+rest("離した後")+S["戻す"]
                events["戻し始め"] = free_+rest("離した後")
                events.update(運び終える=across, 置く=give, 離す=free_, 手を戻す=back)
                m["上体"].append(dict(時=[begin, across, give+rest("離した後"), back], 傾き=got["自分"][0], ひねり=got["自分"][1], 落とすm=got["自分"][3], 用="渡す"))
                see = begin-.10
                take_from = max(see+.25, take-S["伸ばす"]-max(0., rest("受ける手")))
                self.got = dict(got, 時=dict(見る=see, 手を伸ばす=take_from, 触れる=take, 握る=hold, 受け取る=give, 引き寄せる=free_+.95+rest("受けた後"), 引き始め=free_+max(0., rest("受けた後"))), 始まり=begin, 着く=across)
                if seated:
                    lap(self.side, events["戻し始め"]-.70)       # 戻り先をももにしておく（この間は渡す手が見えている）
                carry, t = {}, back-.15
            order.append(dict(する=do, 先=to[0] if to else None, 時=[round(t0, 4), round(t, 4)]))
        if seated:
            for s in list(rest_hand):
                lift_hand(s, t+60.)
        total = t+S["終わり"]+max(0., rest("終わり"))
        for s in "LR":                       # 終わりより後へ伸ばした手は、そのまま置いておく
            for row in m["手"][s]:
                row["時"] = [round(float(v), 4) for v in row["時"]]
        m["秒"] = math.ceil(total*24-1e-6)/24
        if self.tool:
            path_ = [[0., *self.rest[:2]], [events["握る"], *self.rest[:2]]]
            x = [r for r in m["段"] if r["種"] == "歩く" and r["時"][0] >= events["持ち上げる"]-.01]
            for r in x:
                y = np.radians(r["向き"])
                e = np.mean([np.array(w["足首m"]) for w in r["歩"][-2:]], 0)+.30*np.array([np.cos(y), np.sin(y)])
                path_.append([r["時"][1], *e])
            path_.append([events["運び終える"], *self.got["点"][:2]])
            m["荷"] = dict(kg=kg, 側=0 if self.both else self.g, 道=[[round(float(v), 5) for v in p] for p in path_], 時=[events["握る"], events["持ち上げる"], events["置く"], events["離す"]])
        self.m, self.events, self.order = m, events, order
        return self

    def _hang(self, B, yaw, sd):
        """立って下げた手が家具の中に来るとき、代わりに手首を置く所 m。当たらなければ None"""
        i, k, g = self.rig.i, self.scale, 1 if sd == "L" else -1
        H, T = self.rig.H, self.rig.T
        arm = sum(np.linalg.norm(H[i[b+"."+sd]]-H[i[a+"."+sd]]) for a, b in (("UpperArm", "Forearm"), ("Forearm", "Hand")))*k
        hand = np.linalg.norm(T[i["Middle3."+sd]]-H[i["Hand."+sd]])*k
        r = np.radians(yaw)
        f, s = np.array([np.cos(r), np.sin(r)]), np.array([-np.sin(r), np.cos(r)])
        wrist = H[i["UpperArm."+sd], 2]*k-.97*arm
        at = np.asarray(B)+s*g*(abs(H[i["UpperArm."+sd], 1])*k+.05)
        for lo, hi in self.solid:
            for ahead in (0., .10, .18):                    # 歩きの終わりの振りの分
                p = at+f*ahead
                if (p > lo[:2]-.08).all() and (p < hi[:2]+.08).all() and lo[2] < wrist and wrist-hand < hi[2]+.01:
                    return np.r_[at-f*.02+s*g*.02, hi[2]+.09]
        return None

    def _front(self, B, yaw, sd, when, ahead=.45, down=.80):
        """座る・立つ間、台を避けて手首を置く、体の前の所。ahead・down: 立った肩から前と下へ、腕の長さに対する割合"""
        i, k, g, H = self.rig.i, self.scale, 1 if sd == "L" else -1, self.rig.H
        arm = sum(np.linalg.norm(H[i[b+"."+sd]]-H[i[a+"."+sd]]) for a, b in (("UpperArm", "Forearm"), ("Forearm", "Hand")))*k
        r = np.radians(yaw)
        f, s = np.array([np.cos(r), np.sin(r)]), np.array([-np.sin(r), np.cos(r)])
        up = H[i["UpperArm."+sd]]*k
        p = np.r_[np.asarray(B)+f*ahead*arm+s*g*abs(up[1])*.85, up[2]-down*arm]
        return dict(所="点", 点m=[round(float(v), 5) for v in p], 指先=round(float(yaw-g*25.), 3), 時=[round(float(v), 4) for v in when])

    def _over_edge(self, B, yaw, hip, side=None):
        """物を載せた台の縁を、上から越えるための手首の通り道 (体の側, 縁の上) m。台に載っていなければ None"""
        g = self.goals[side] if self.both and side else self.grip
        for lo, hi in self.solid:
            if abs(hi[2]-self.rest[2]) < .02 and np.all(g[:2] > lo[:2]) and np.all(g[:2] < hi[:2]):
                r = np.radians(yaw)
                s = np.asarray(hip[:2] if hip is not None else B)+(self.g if side is None else 1 if side == "L" else -1)*(.18 if self.both else .13)*np.array([-np.sin(r), np.cos(r)])
                u = np.linspace(0, 1, 200)[:, None]
                line = g[:2]+(s-g[:2])*u
                out = np.any((line < lo[:2]-.05) | (line > hi[:2]+.05), 1)
                if not out.any():
                    return None
                k = out.argmax()
                far = min(len(line)-1, k+int(.13/max(np.linalg.norm(s-g[:2])/199, 1e-6)))
                return np.r_[line[far], hi[2]+.10], np.r_[line[k], hi[2]+.125]
        return None

    def _hands_on_seat(self, m, a, b, c, d, busy, over=.075):
        """ひじ掛けか、無ければ座面の左右の縁へ手をつく。戻り値は、足した行"""
        s, rows = self.seat, []
        for side, g in (("L", 1), ("R", -1)):
            if busy == side:
                continue
            if s["ひじ"]:
                q = s["ひじ"][side]
                p, z, way = s["前"]*(q["前後"][1]-.085)+s["左"]*q["左右"], q["上"], s["向き"]
            else:
                p, z, way = s["前"]*(s["腰"][:2]@s["前"]+.03)+s["左"]*(s["中"]+g*min(s["半幅"]-.02, .19)), s["上"], s["向き"]+g*24.
            rows.append(dict(所="座面", 点m=[round(float(v), 5) for v in (*p, z)], 指先=way, 時=[a, b, c, d], **({"越すm": over} if s["ひじ"] else {})))
            m["手"][side].append(rows[-1])
        return rows

    def _near_partner(self, B):
        """相手と向き合って、手が届く所"""
        best = None
        for far in np.arange(.70, 1.12, .06):
            a0 = self.facing if self.facing is not None else 0.
            at = lambda out: self.other+far*np.array([np.cos(np.radians(out)), np.sin(np.radians(out))])
            got, _ = self.meet(at(a0), a0+180., None)
            if got is None:
                continue
            for out in np.arange(-180., 180., 15.) if self.facing is None else [self.facing]:
                P, yaw = at(out), out+180.
                if not clear(P, self.solid, .14):
                    continue
                cost = got["自分"][2]+got["相手"][2]+12*np.linalg.norm(P-B)
                if best is None or cost < best[0]:
                    best = cost, P, yaw
        if best is None:
            raise Unreachable("相手の前に、手が届いて家具に当たらない立ち位置がありません", "足", None, ["相手を家具から離す"])
        return best[1:]


class Change(Exception):
    """手順を組み替えれば続けられる"""
    def __init__(self, text, part, short, flow, advice):
        super().__init__(text)
        self.text, self.part, self.short, self.flow, self.advice = text, part, short, flow, advice
