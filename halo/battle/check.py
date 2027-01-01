# Copyright (c) 2026 Lida
"""戦闘動作の検査。当たる時刻と所、空振りの間、握り、足の滑り、決めと静止、武器と体の貫通を全コマで測る。

武器は速いので、画面のコマより細かい解（1秒に96コマ以上）で測る。人と人・人と地面・自分の体への貫通は、MP25・26 と同じ面どうしの検査を使う。
"""
from threading import RLock

import numpy as np
from scipy.spatial import cKDTree

from ..core.coords import m_to_mm, skel_to_world
from ..core.geom import Tree
from ..motion_studio import pierce, touch
from ..motion_studio.pierce_state import spread
from ..move.sword import hand
from ..move.tools import *
from ..world.sole_fit import sole
from . import body, cull, weapon

AIM = 12.               # 当たる瞬間の、指定した所からのずれ mm【仮】
GRIP = 3.               # こぶしと、置くはずの所のずれ mm
HILT = 12.              # 手のひらの握る点から、柄の中心線までの距離 mm【仮】
CROSS = 30.             # 受けた時の、刃と刃のいちばん近い距離 mm（刃の幅の内）。身長に合わせて剣が大きくなる分だけ伸ばす
MISS = 25.              # 空振りで、相手の面から空ける距離 mm【仮】
SLIDE = 2.5             # 着いた足の水平のずれ mm/コマ
SINK = 30.              # こぶしが服へ沈んでよい深さ mm【仮】
CLASH = 45.             # 受けている間の、刃と刃の重なり mm【仮】
NICK = 4.               # 刃が、自分の体・地面へ入ってよい深さ mm【仮】
EARLY = 35.             # 当たる前の0.12秒に、相手の胸が動いてよい量 mm【仮】
NEARBY = .10            # 刃と自分の体を、その瞬間の姿勢で測り直す距離 m
SWORD = "剣"


def stage_loose():
    from .stage import LOOSE
    return LOOSE


class Regions(pierce.Regions):
    """剣を1つの部位として分ける。握っている両手とは触れてよい。広い袖の布は、腕と分けて「袖」と呼ぶ"""
    def __init__(self, stage):
        super().__init__(stage)
        unit = stage.base.height*stage.scale/1.58
        at = np.concatenate([q.part.V for q in self.surfaces])
        self.wide = {}
        for i, (a, z, k) in enumerate(self.names):
            bone, _, sd = z.partition(".")
            if k != "服" or bone not in ("前腕", "上腕"):
                continue
            j = stage.rig.i[("Forearm." if bone == "前腕" else "UpperArm.")+sd]
            v = at[np.unique(self.tri[self.group == i])]-stage.rig.H[j]
            e = norm_(stage.rig.T[j]-stage.rig.H[j])
            far = float(np.percentile(np.linalg.norm(v-(v@e)[:, None]*e, axis=1), 90))*stage.scale
            if far > stage_loose()*unit:
                self.names[i] = a, "袖."+sd, k
                self.wide[a, "袖."+sd] = round(float(m_to_mm(far)))
        self.names = [(a, SWORD, "服") if a == weapon.PART else (a, z, k) for a, z, k in self.names]
        arm = [a == weapon.PART for a, _, _ in self.names]
        for i, a in enumerate(self.names):
            for j, b in enumerate(self.names):
                if arm[i] or arm[j]:
                    other = b if arm[i] else a
                    free = arm[i] and arm[j] or other[1].startswith("手") or other[2] in ("他", "目")
                    self.relation[i, j] = "" if free else pierce.LIMB


class Scene(touch.Scene):
    """許す接触は、受けた刃どうしと、当たったこぶしだけ"""
    def __init__(self, s, plans, main, regions):
        super().__init__(s, plans, main, (), regions)
        self.pairs = []

    def fits(self, rule, q):
        return False

    def expand(self, rows):
        out = super().expand(rows)
        for q in out:
            sides = {(a or "", b) for a, b in q["sides"]}
            q["allowed"] = any(p["first"] <= q["frame"] <= p["last"] and q["depth_mm"] <= p["深さmm"] and
                               any(a in p["a"] and b in p["b"] for a, b in (tuple(sides), tuple(sides)[::-1])) for p in self.pairs if len(sides) == 2)
        return out

    def events(self, rows):
        """袖の布の交差は、体どうしの交差と分け、注意として残す"""
        ev, fine = super().events(rows)
        for e in ev:
            if any(z.startswith("袖") for _, z in e["sides"]):
                e["grade"] = touch.NOTE
        return ev, fine


def norm_(v):
    return v/np.linalg.norm(v)


def segments(a0, a1, b0, b1):
    """線分どうしの最短距離 (F,) と、それぞれの上の割合"""
    d1, d2, r = a1-a0, b1-b0, a0-b0
    a, e, f = (d1*d1).sum(1), (d2*d2).sum(1), (d2*r).sum(1)
    c, b = (d1*r).sum(1), (d1*d2).sum(1)
    den = np.maximum(a*e-b*b, 1e-12)
    s = np.clip((b*f-c*e)/den, 0, 1)
    t = np.clip((b*s+f)/e, 0, 1)
    s = np.clip((b*t-c)/a, 0, 1)
    return np.linalg.norm(a0+d1*s[:, None]-b0-d2*t[:, None], axis=1), s, t


def blade(s, name):
    """細かい解の、刃の根元と切先（世界 m）(F,3)×2"""
    q, D, P = s.exact(name)
    c, b, _ = weapon.axis(s.rig, D, P, s.scale)
    k = weapon.size(s.rig)*s.scale
    return skel_to_world(c+b*weapon.BLADE[0]*k), skel_to_world(c+b*weapon.BLADE[1]*k)


class Bodies:
    """人物の面。映像のコマごとの頂点を覚え、間は直線でつなぐ。剣は入れない"""
    def __init__(self, s, regions, plans, quick=False):
        """quick: 全身の頂点を作らず、武器の近くだけを計算する（cull.py）。貫通まで調べるときは、どうせ全コマの頂点が要るので使わない"""
        self.s, self.r = s, regions
        self.skin = cull.Skin(regions) if quick else None
        self.lumps, self.poses, self.wraps, self.lock = {}, {}, {}, RLock()
        self.track = {n: pierce.Track(s, p, regions) for n, p in plans.items()}
        self.fps = next(iter(plans.values())).fps
        self.F = next(iter(plans.values())).F
        hand = [n[0] == weapon.PART or n[1].startswith("手") or n[2] in ("他", "目") for n in regions.names]
        only = [n[0] == weapon.PART or n[2] in ("他", "目") for n in regions.names]
        self.group, self.box, self.seen = {}, {}, set()
        self.tri = {True: regions.tri[~np.array(hand)[regions.group]], False: regions.tri[~np.array(only)[regions.group]]}
        self.zone = {k: regions.group[~np.array(v)[regions.group]] for k, v in ((True, hand), (False, only))}

    def pose(self, name, f):
        key = name, f
        with self.lock:
            if key not in self.poses:
                while len(self.poses) > 63:
                    self.poses.pop(next(iter(self.poses)))
                self.poses[key] = self.track[name].pose(f)
            return self.poses[key]

    def wrap(self, name, f, own):
        key = name, f, own
        with self.lock:
            if key in self.wraps:
                return self.wraps[key]
            if own not in self.lumps:
                self.lumps[own] = cull.Blocks(self.skin, self.tri[own])
        got = self.lumps[own].boxes(*self.pose(name, f))
        with self.lock:
            while len(self.wraps) > 63:
                self.wraps.pop(next(iter(self.wraps)))
            self.wraps[key] = got
        return got

    def least(self, name, f, own, pts):
        """点から面までの距離の下限 m。全身を調べる方式では 0（何も分からない）"""
        return cull.apart(self.lumps[own], None, pts, box) if self.skin is not None and (box := self.wrap(name, f, own)) else 0.

    def ready(self, name, f):
        """f から続くコマの頂点を、まとめて並列に計算しておく。貫通の検査が全コマを使うので、無駄にならない"""
        if (name, f) not in self.seen:
            some = range(f, min(f+16, self.F))
            self.track[name].ahead(some)
            self.seen.update((name, k) for k in some)
            for own in self.group:
                need = [k for k in some if (name, k, own) not in self.box]
                self.box.update(zip([(name, k, own) for k in need], spread(lambda k: self.around(name, k, own), need)))

    def blocks(self, name, f, own):
        """近い面どうしの小さなまとまりごとの、f コマでの範囲 (下, 上)"""
        if own not in self.group:
            T, k = self.tri[own], 128
            at = self.r.rest_v[T].mean(1)
            order = np.lexsort(np.floor(at/.04).astype(int).T)
            which = np.repeat(np.arange(-(-len(T)//k)), k)[:len(T)]
            pair = np.unique(np.stack([np.repeat(which, 3), T[order].ravel()], 1), axis=0)
            self.group[own] = order, which, pair[:, 1], np.flatnonzero(np.r_[True, np.diff(pair[:, 0]) > 0])
        key = name, f, own
        if key not in self.box:
            self.box[key] = self.around(name, f, own)
        return self.box[key]

    def around(self, name, f, own):
        _, _, ids, start = self.group[own]
        v = self.track[name].vertices(f).take(ids, axis=0)
        return np.minimum.reduceat(v, start), np.maximum.reduceat(v, start)

    def between(self, name, x, own, pts):
        """コマの間の時刻 x での、点から面までの距離の下限 m"""
        f = int(np.clip(np.floor(x), 0, self.F-1))
        a, b = self.wrap(name, f, own), self.wrap(name, min(f+1, self.F-1), own)
        return cull.apart(self.lumps[own], None, pts, (np.minimum(a[0], b[0]), np.maximum(a[1], b[1])))

    def tree(self, name, x, own, pts, reach=0.):
        """映像の x コマ目（小数）の面のうち、点 pts に近い所だけ → (面の木, 元の面の番号, 確かな距離 m)。own: 自分の剣と比べるので、握っている手を外す。
        いちばん近い面と、確かな距離（reach 以上）より近い面は、必ず入る。それより遠い点の答えは、本当より遠く出ることがある"""
        f = int(np.clip(np.floor(x), 0, self.F-1))
        two = x-f > 1e-6 and f+1 < self.F
        if self.skin is not None:
            fs = (f, f+1) if two else (f,)
            box = [self.wrap(name, k, own) for k in fs]
            return cull.near(self.lumps[own], [self.pose(name, k) for k in fs], x-f, pts, reach, box)
        a = self.track[name].vertices(f)
        b = self.track[name].vertices(f+1) if two else None
        at = lambda ids: a[ids]+(b[ids]-a[ids])*(x-f) if two else a[ids]
        self.ready(name, f)
        low, high = self.blocks(name, f, own)
        if two:             # 間の時刻の面は、前後のコマの範囲を合わせた中にある
            low, high = (g(u, w) for g, u, w in zip((np.minimum, np.maximum), (low, high), self.blocks(name, f+1, own)))
        order, which, ids, start = self.group[own]
        far = max(reach, float(cKDTree(pts).query(at(ids[start]))[0].min())+1e-6)       # まとまりごとに1つの頂点までの距離。いちばん近い面は、これより遠くない
        # 箱までの距離がどの点からも far を超えるまとまりには、いちばん近い面が無い
        lo, hi = pts.min(0)-far, pts.max(0)+far
        some = np.flatnonzero(((low <= hi) & (high >= lo)).all(1))
        out = np.maximum(np.maximum(low[some, None]-pts, pts-high[some, None]), 0).astype(float)
        near = np.zeros(len(low), bool)
        near[some] = ((out*out).sum(2).min(1) <= (far+1e-5)**2)
        use = order[near[which]]
        ids, tri = np.unique(self.tri[own][use], return_inverse=True)
        return Tree(at(ids), tri.reshape(-1, 3)), use, far

    def gap(self, name, pts, x, own=False):
        """点から面までの、いちばん近い距離 m と、その部位"""
        t, use, _ = self.tree(name, x, own, pts)
        p, k = t.near(pts)
        d = np.linalg.norm(p-pts, axis=1)
        i = int(d.argmin())
        return float(d[i]), self.r.names[self.zone[own][use[k[i]]]][1], i

    def least_of(self, name, rows, best=(9., "", 0)):
        """rows = [(点, 時刻, 番号)] の中の、いちばん近い (距離, 部位, 番号)。下限の小さい順に調べ、もう縮まらなければ終わる"""
        if self.skin is None:
            return min([best]+[(*self.gap(name, p, x)[:2], k) for p, x, k in rows])
        for low, i in sorted((self.between(name, x, False, p), i) for i, (p, x, k) in enumerate(rows)):
            if low > best[0]:
                break
            p, x, k = rows[i]
            best = min(best, (*self.gap(name, p, x)[:2], k))
        return best


def hits(s, bodies):
    """攻めごとの、時刻・所・結果"""
    out = []
    for n, f in s.fighters.items():
        q, D, P = s.exact(n)
        m = s.M[n]
        for j, h in enumerate(f.hits):
            i = int(round(h["t"]*q.rate))
            frame = body.shown(m, h["t"])*bodies.fps
            x = body.strike_point(s.rig, D, P, s.scale, h)
            miss = float(m_to_mm(np.linalg.norm(x[i]-np.asarray(h["所"]))))
            row = dict(人物=n, 番号=j+1, 型=h["型"], 相手=h["相手"], 結果=h["結果"], 秒=round(body.shown(m, h["t"]), 3), コマ=int(round(frame)), コマのずれ=round(abs(frame-round(frame)), 3),
                       所m=np.round(skel_to_world(np.asarray(h["所"])), 3).tolist(), ずれmm=round(miss, 1), 速さm秒=round(float(np.linalg.norm(x[i]-x[i-2])*q.rate/2), 1), 不合格=[])
            bad = row["不合格"]
            if miss > AIM:
                e = next((v for a_, k_, v in getattr(s, "left", ()) if (a_, k_) == (n, j)), None)
                hint = f"（{e[0]:.0f} mm 前に届かない。{e[0]/10+2:.0f} cm 近くに立たせるか、先に「寄る」を足す）" if e and e[0] > AIM else ""
                bad.append(f"当たる瞬間に、指定した所から {miss:.0f} mm ずれる{hint}")
            if row["コマのずれ"] > .02:
                bad.append("当たる瞬間が、映像のコマに乗っていない")
            a, b = int(h["予備"][1]*q.rate), min(len(q.t)-1, int(np.ceil(h["終わり"]*q.rate)))
            who = h["相手"]
            if who:
                if h["結果"] == "受けられる":
                    A, B = blade(s, n), blade(s, who)
                    gap, u, v = segments(*A, *B)
                    gap = m_to_mm(gap)
                    row["刃の距離mm"], row["刃の割合"] = round(float(gap[i]), 1), [round(float(u[i]), 2), round(float(v[i]), 2)]
                    if gap[i] > CROSS*weapon.size(s.rig)*s.scale:
                        bad.append(f"受けた瞬間に、刃と刃が {gap[i]:.0f} mm 離れている")
                    near = bodies.least_of(who, [(along(*(v[k] for v in blade_of(s, n))), body.shown(m, q.t[k])*bodies.fps, k) for k in range(i, min(len(q.t), i+int(.4*q.rate)), 4)])
                    row["相手の体までmm"] = round(float(m_to_mm(near[0])), 1)
                    if m_to_mm(near[0]) < MISS:
                        bad.append(f"受けた後、切先が相手の{pierce.show(near[1])}まで {m_to_mm(near[0]):.0f} mm")
                    early = a+int(np.argmax(gap[a:i+1] < 12)) if (gap[a:i+1] < 12).any() else i
                    if i-early > .04*q.rate:
                        bad.append(f"受ける {(i-early)/q.rate:.2f} 秒前に、刃と刃が重なっている")
                    # 受けた後に、刃が相手の刃をすり抜けない
                    side = np.einsum("fi,fi->f", np.cross(A[1]-A[0], B[1]-B[0]), B[0]-A[0])
                    hold = slice(i, min(len(gap), i+int(.22*q.rate)))
                    sign = np.sign(side[max(0, i-3)])
                    thru = -sign*side[hold]/np.maximum(np.linalg.norm(np.cross(A[1]-A[0], B[1]-B[0]), axis=1)[hold], 1e-9)
                    row["すり抜けmm"] = round(float(max(0, m_to_mm(thru.max()))), 1)
                    if row["すり抜けmm"] > CROSS*weapon.size(s.rig)*s.scale:
                        bad.append(f"受けた後に、刃が相手の刃を {row['すり抜けmm']:.0f} mm 通り抜ける")
                elif h["結果"] == "空振り":
                    rows = []
                    for k in range(a, b+1):
                        if h["道"] == "剣":
                            p0, p1 = (v[k] for v in blade_of(s, n))
                            pts = p0+(p1-p0)*np.linspace(0, 1, 24)[:, None]
                        else:
                            pts = skel_to_world(x[k:k+1])
                        rows.append((pts, body.shown(m, q.t[k])*bodies.fps, k))
                    best = bodies.least_of(who, rows)
                    row["相手との間mm"], row["いちばん近い部位"] = round(float(m_to_mm(best[0])), 1), pierce.show(best[1])
                    if m_to_mm(best[0]) < MISS:
                        bad.append(f"空振りなのに、相手の{pierce.show(best[1])}まで {m_to_mm(best[0]):.0f} mm（{q.t[best[2]]:.2f}秒）")
                else:
                    d, z, _ = bodies.gap(who, skel_to_world(x[i:i+1]), body.shown(m, h["t"])*bodies.fps)
                    row["面との距離mm"], row["当たった部位"] = round(float(m_to_mm(d)), 1), pierce.show(z)
                    if m_to_mm(d) > AIM:
                        bad.append(f"当たる瞬間に、こぶしが相手の面から {m_to_mm(d):.0f} mm 離れている")
                if h["結果"] != "空振り":
                    row.update(reaction(s, who, h))
                    if row["反応"] != "よい":
                        bad.append(row["反応"])
            out.append(row)
    return out


def along(p0, p1):
    """刃の上の点"""
    return p0+(p1-p0)*np.linspace(0, 1, 20)[:, None]


def blade_of(s, n):
    if getattr(s, "_blade", None) is None or s._blade[0] != (n, s.M[n]["鍵"]):
        s._blade = (n, s.M[n]["鍵"]), blade(s, n)
    return s._blade[1]


def reaction(s, who, h):
    """受けた人の胸が、当たる前に動き出さず、当たった後すぐ動くか"""
    q, D, P = s.exact(who)
    c = body.center(s.rig, D, P)*s.scale
    v = np.linalg.norm(np.gradient(c, 1/q.rate, axis=0)[:, :2], axis=1)
    i = int(round(h["t"]*q.rate))
    before, after = float(m_to_mm(np.linalg.norm(c[i]-c[max(0, i-int(.12*q.rate))]))), float(v[i:i+int(.25*q.rate)].max())
    row = dict(当たる前の胸mm=round(before, 1), 後の胸m秒=round(after, 2), 反応="よい")
    if h["結果"] == "当たる":
        if before > EARLY:
            row["反応"] = f"当たる前の0.12秒に、相手の胸が {before:.0f} mm 動いている"
        elif after < .5:
            row["反応"] = f"当たっても、相手の胸が {after:.1f} m/秒 しか動かない"
    elif after < .10:
        row["反応"] = "受けた後に、体が押されない"
    return row


def holds(s, name, plan):
    """決めの長さと静けさ、当たりの静止（映像の同じ絵が続くコマ数）"""
    f, m = s.fighters[name], s.M[name]
    q, D, P = s.exact(name)
    out = []
    hand = np.stack([P[s.rig.i["Hand."+sd]]*s.scale for sd in "LR"])
    v = np.linalg.norm(np.gradient(hand, 1/q.rate, axis=1), axis=2).max(0)
    bones = [s.rig.i[b] for b in ("Pelvis", "UpperChest", "Hand.L", "Hand.R", "Foot.L", "Foot.R")]       # 髪と裾は、止まっている間も揺れてよい
    still = np.abs(np.diff(plan.P[bones], axis=1)).max((0, 2)) < 1e-7
    for r in f.log:
        if "振り" not in r or "決め" not in r:
            continue
        a, b = r["決め"]
        k = slice(int((a+min(.10, .4*(b-a)))*q.rate), max(int(b*q.rate), int(a*q.rate)+2))
        want = (r.get("止め") or {}).get("当たり", 0)
        i = int(round(body.shown(m, r["当たる"])*plan.fps))
        n = 0
        while i+n < len(still) and still[i+n]:
            n += 1
        row = dict(型=r.get("型", r["する"]), 予備秒=round(r["振り"]-r["予備"], 2), 決め秒=round(b-a, 2), 決めの手m秒=round(float(np.median(v[k])), 2), 静止コマ=n, 指定の静止コマ=int(round(want*plan.fps)), 不合格=[])
        if want and n < row["指定の静止コマ"]:
            row["不合格"].append(f"静止が {n} コマしか続かない（指定 {row['指定の静止コマ']}）")
        if b-a >= .2 and row["決めの手m秒"] > .45:
            row["不合格"].append(f"決めの間も、手が {row['決めの手m秒']:.1f} m/秒 で動いている")
        out.append(row)
    return out


def hilt(s, name):
    """手のひらの握る点から、柄の中心線までの距離 mm。解いた側の記録でなく、できた姿勢から測る → {手: (最大, 秒)}"""
    q, D, P = s.exact(name)
    c, b, _ = weapon.axis(s.rig, D, P, s.scale)
    k, out = weapon.size(s.rig)*s.scale, {}
    for sd in "LR":
        i = s.rig.i["Hand."+sd]
        x = (P[i]+mv(D[i], np.broadcast_to(hand(s.rig, sd)["off"], P[i].shape)))*s.scale-c
        u = np.clip((x*b).sum(1), -.16*k, .06*k)            # 柄の長さの中
        far = m_to_mm(np.linalg.norm(x-b*u[:, None], axis=1))
        out[sd] = round(float(far.max()), 1), round(float(q.t[int(far.argmax())]), 2)
    return out


def slip(a, b, near):
    """着いた面 a → b の1コマの滑り m。その場で足をひねる分は数えない。
    面の回転と移動を求め、回る中心が着いた面の中（端から2 cmまで）にあれば0、外なら、いちばん近い端の動き"""
    p, q = a[near][:, :2], b[near][:, :2]
    c, v = p.mean(0), (q-p).mean(0)
    r, d = p-c, (q-p)-v
    w = (r[:, 0]*d[:, 1]-r[:, 1]*d[:, 0]).sum()/max((r*r).sum(), 1e-12)
    if abs(w) < 1e-6:
        return float(np.linalg.norm(v))
    x = np.clip(np.array([-v[1], v[0]])/w, r.min(0)-.02, r.max(0)+.02)
    return float(np.linalg.norm(v+w*np.array([-x[1], x[0]])))


def slide(s, p):
    """足ごとの、着いている間の滑りと、靴底の高さ"""
    out = {}
    for sd in "LR":
        foot, toe = sole(s.base, sd)
        i, j = s.rig.i["Foot."+sd], s.rig.i["Toes."+sd]
        v = p.P[i, :, None]+foot@p.D[i].transpose(0, 2, 1)+toe@p.D[j].transpose(0, 2, 1)
        v = v@p.root[:, :3, :3].transpose(0, 2, 1)+p.root[:, None, :3, 3]
        on = p.touch[sd][1:] & p.touch[sd][:-1]
        near = v[..., 2] < v[..., 2].min(1, keepdims=True)+.006
        both = near[1:] & near[:-1]                 # かかとが上がる間に離れていく点は、滑りに数えない
        near = np.where(both.sum(1, keepdims=True) > 2, both, near[:-1])
        go = m_to_mm(np.array([slip(v[f], v[f+1], near[f]) if on[f] else 0. for f in range(len(on))]))
        ground = s.world.height(v[..., 0].ravel(), v[..., 1].ravel()).reshape(v.shape[:2]) if s.world is not None else 0.
        low = m_to_mm((v[..., 2]-ground).min(1))
        out[sd] = dict(滑りmm=round(float(go.max()), 2), コマ=int(go.argmax()), 着地の高さmm=[round(float(low[p.touch[sd]].min()), 1), round(float(low[p.touch[sd]].max()), 1)], いちばん低いmm=round(float(low.min()), 1))
    return out


def edge(s, name, bodies):
    """自分の刃が、自分の体・地面へ入らないか。細かい解の全コマ"""
    A, B = blade_of(s, name)
    q = s.exact(name)[0]
    m = s.M[name]
    low = m_to_mm(np.minimum(A[:, 2]-s.world.height(A[:, 0], A[:, 1]), B[:, 2]-s.world.height(B[:, 0], B[:, 1]))) if s.world is not None else np.full(len(A), 999.)
    best = 9., "", 0
    x = np.array([body.shown(m, t)*bodies.fps for t in q.t])
    pts = A[:, None]+(B-A)[:, None]*np.linspace(.06, 1, 20)[:, None]
    # いちばん近い映像のコマの体と比べ、近い所だけ、その瞬間の体で測り直す
    frame = np.clip(np.round(x).astype(int), 0, bodies.F-1)
    def look(f):
        """→ (コマ, その間の番号, 距離か、遠いと分かっているときは None, 距離の下限)"""
        ks = np.flatnonzero(frame == f)
        p = pts[ks].reshape(-1, 3)
        away = bodies.least(name, int(f), True, p)
        if away >= NEARBY:
            return f, ks, None, away
        t = bodies.tree(name, float(f), True, p, NEARBY+.05)[0]
        return f, ks, np.linalg.norm(t.near(p)[0]-p, axis=1).reshape(len(ks), -1).min(1), away
    seen = spread(look, np.unique(frame)) if bodies.skin is not None else map(look, np.unique(frame))
    later = []
    for f, ks, d, away in seen:
        if d is None:
            later.append((f, ks, away))
            continue
        for k in ks[d < min(NEARBY, best[0]+.05)]:
            if best[1] and bodies.skin is not None and bodies.between(name, x[k], True, pts[k]) > best[0]:
                continue            # いちばん近い所は、もう変わらない
            d_, z, _ = bodies.gap(name, pts[k], x[k], True)
            best = min(best, (d_, z, k))
        if not best[1]:
            best = min(best, (float(d.min()), "", int(ks[d.argmin()])))
    for f, ks, away in later if not best[1] else ():                      # ずっと離れているときだけ、飛ばしたコマの正確な距離も要る
        if away <= best[0]:
            p = pts[ks].reshape(-1, 3)
            d = np.linalg.norm(bodies.tree(name, float(f), True, p)[0].near(p)[0]-p, axis=1).reshape(len(ks), -1).min(1)
            best = min(best, (float(d.min()), "", int(ks[d.argmin()])))
    return dict(地面までmm=round(float(low.min()), 1), 体までmm=round(float(m_to_mm(best[0])), 1), 体の部位=pierce.show(best[1]) if best[1] else "", 秒=round(float(q.t[best[2]]), 2))


def everyone(s, plans=None, deep=True, say=lambda m: None, quick=None):
    """全部の検査。deep=False なら、面どうしの貫通を除き、武器の近くの面だけを計算する（quick。答えは同じ。
    素手は調べる回数が少なく、全身を作る方が速いので使わない）"""
    plans = plans or s.plans
    r = Regions(s)
    b = Bodies(s, r, plans, not deep and any(f.w == SWORD for f in s.fighters.values()) if quick is None else quick)
    s._blade = None
    r.kept = pierce.Kept()          # 刃・人どうし・体の検査で、同じコマの全身の頂点を使い回す
    try:
        return whole(s, plans, r, b, deep, say)
    finally:
        del r.kept


def whole(s, plans, r, b, deep, say):
    say("当たりと空振りを検査")
    out = dict(当たり=hits(s, b), 人物={}, 試していない=["刃と髪・裾の細かい当たり（面の交差だけを見る）", "相手から受ける力の大きさ（当たった前後 0.045 秒と、突かれた人の 0.12 秒は、支えと力の検査から外す）"])
    for n, p in plans.items():
        q, rep = s.exact(n)[0], p.report["shots"]
        bad = []
        for x in rep:
            bad += [dict(項目="体", 理由=t) for t in x["issues"]]
        grip = float(q.info["握りのずれmm"])
        if grip > GRIP and s.fighters[n].w != "剣":        # 剣は、できた姿勢の手のひらと柄で測る（hilt）
            bad.append(dict(項目="こぶし", 理由=f"手が、置くはずの所から {grip:.0f} mm 離れる"))
        feet = slide(s, p)
        for sd, v in feet.items():
            if v["滑りmm"] > SLIDE:
                bad.append(dict(項目="足", 秒=round(v["コマ"]/p.fps, 2), 理由=f"着いた足 {sd} が {v['滑りmm']:.1f} mm/コマ 滑る"))
            if v["いちばん低いmm"] < -12 or v["着地の高さmm"][1] > 12:
                bad.append(dict(項目="足", 理由=f"足 {sd} の裏が地面から {v['いちばん低いmm']:.0f}〜{v['着地の高さmm'][1]:.0f} mm"))
        row = dict(握りのずれmm=grip, 足=feet, 決め=holds(s, n, p), 演出=[dict(秒=[round(a, 2), round(c, 2)], **w) for a, c, w in s.M[n]["演出"]])
        for v in row["決め"]:
            bad += [dict(項目="決め", 理由=t) for t in v["不合格"]]
        if s.fighters[n].w == "剣":
            say(f"{n} の刃を検査")
            row["柄までmm"] = hilt(s, n)
            for sd, (far, at) in row["柄までmm"].items():
                if far > HILT:
                    bad.append(dict(項目="握り", 秒=at, 理由=f"{'左' if sd == 'L' else '右'}手のひらが柄から {far:.0f} mm 離れる"))
            row["刃"] = e = edge(s, n, b)
            if e["地面までmm"] < -NICK:
                bad.append(dict(項目="刃", 理由=f"刃が地面へ {-e['地面までmm']:.0f} mm 入る"))
            if e["体までmm"] < m_to_mm(weapon.HALF):
                bad.append(dict(項目="刃", 秒=e["秒"], 理由=f"刃が自分の{e['体の部位']}に触れる（{e['体までmm']:.0f} mm）"))
        out["人物"][n] = row
        row["不合格"], row["注意"] = bad, []
    if deep:
        piercing(s, plans, r, out, say)
    for h in out["当たり"]:
        out["人物"][h["人物"]]["不合格"] += [dict(項目="当たり", 秒=h["秒"], 理由=t) for t in h["不合格"]]
    out["ok"] = all(not v["不合格"] for v in out["人物"].values())
    return out


def stray(s, e):
    """素体の作りによる交差か。ひざより下にあるのに骨盤の骨へ付いた面は、脚を曲げると脚の中へ残る"""
    knee = s.rig.H[s.rig.i["LowerLeg.L"]][2]*1.1
    for q in e["faces"]:
        p = s.base.parts[q["part"]]
        if q["zone"] == "腰" and p.V[p.T[q["face"]]][:, 2].mean() < knee:
            return True
    return False


def piercing(s, plans, r, out, say):
    """面どうしの貫通。自分の体は MP25、相手と地面は MP26 の検査"""
    say("人と人・地面の貫通を検査")
    c = Scene(s, plans, s.main, r)
    fps = c.p.fps
    for n, f in s.fighters.items():
        for h in f.hits:
            if h["結果"] == "空振り" or not h["相手"]:
                continue
            i = int(round(body.shown(s.M[n], h["t"])*fps))
            end = int(np.ceil(body.shown(s.M[n], h["終わり"])*fps))
            if h["結果"] == "受けられる":
                c.pairs.append(dict(a={(n, SWORD)}, b={(h["相手"], SWORD)}, first=i-1, last=end+round(.35*fps), 深さmm=CLASH))
            else:
                hand = {(n, z+"."+h["道"]) for z in ("手", "前腕", "袖")}
                c.pairs.append(dict(a=hand, b={(h["相手"], z) for z in ("胴", "頭", "首", "髪")}, first=i-1, last=end+round(.25*fps), 深さmm=SINK))
    rows = [q for q in c.scan() if "step" not in q or not any(b == SWORD for _, b in map(c.who, q["pair"]))]     # 刃のコマ間は edge・hits が細かい解で調べる
    ev, fine = c.events(rows+[q for q in c.ground() if q["zone"] != SWORD])
    out["人と人"] = dict(出来事=ev, 許した接触=fine)
    for e in ev:
        if e["grade"] == touch.NOTE and any(z.startswith("袖") for _, z in e["sides"]) and e["depth_mm"] >= touch.DEEP_MM:
            who = next(a for a, _ in e["sides"] if a)
            out["人物"][who]["注意"].append(dict(項目="袖の布", 秒=round(e["frame"]/fps, 2), 理由=e["text"]+f"（{e['depth_mm']:.0f} mm）"))
        if e["grade"] == touch.BAD:
            who = next(a for a, _ in e["sides"] if a)
            out["人物"][who]["不合格"].append(dict(項目="貫通", 秒=round(e["frame"]/fps, 2), 理由=e["text"]+f"（{e['depth_mm']:.0f} mm）"))
    for n, p in plans.items():
        say(f"{n} の体の貫通を検査")
        t = c.track[n]
        rows = [q for q in t.scan((pierce.LIMB,)) if "step" not in q or not any(r.names[i][1] == SWORD for i in q["pair"])]
        ev, known = pierce.merge(rows, r, fps)
        out["人物"][n]["体の貫通"] = ev
        for e in ev:
            if e["depth_mm"] >= touch.DEEP_MM and e["length_mm"] >= touch.LONG_MM and not {"裾", "髪"} & {z.partition(".")[0] for z in e["zones"]}:
                loose = any(z.startswith("袖") for z in e["zones"]) or stray(s, e)
                out["人物"][n]["注意" if loose else "不合格"].append(dict(項目="素体の重み" if stray(s, e) else "袖の布" if loose else "貫通", 秒=round(e["deepest"]/fps, 2), 理由=e["text"]+f"（{e['depth_mm']:.0f} mm）"))
