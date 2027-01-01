# Copyright (c) 2026 Lida
"""2人の場面。踏み込みと当たる所を、解いた体と実際の面で測りながら決め、髪と裾の揺れ・視線を足す。"""
import hashlib
import pickle
from copy import copy, deepcopy
from pathlib import Path

import numpy as np

from ..cli import person
from ..core.coords import skel_to_world
from ..drawn import Stage
from ..move.sword import hand
from ..move.tools import *
from . import body, plan, score, spacing, weapon

CLOSE = .008            # 打つ瞬間の、体の前後の合わせ残し m
DEPTH = .006            # こぶしが服へ沈む深さ m【仮】
SPARE = .010            # 刃を合わせる場所を決めるとき、腕の届く長さから残す量 m
TRIES = 4
REFINE = 3


def version():
    """計算のコードが変わったら、前の結果を使わないための印"""
    h = hashlib.sha1()
    here = Path(__file__).parent
    for p in [here/(n+".py") for n in ("arms", "body", "plan", "score", "stage", "weapon", "guard")]+[here.parent/"move"/(n+".py") for n in ("body", "tools", "sword", "gait", "act")]:
        h.update(p.read_bytes())
    return h.hexdigest()


LOOSE = .06             # 腕の軸からこれより離れた布は、広い袖とみなす m（身長1.58 mの体）【仮】


class BattleStage(Stage):
    def __init__(self, config, folder, d, *, plan_only=True, **more):
        self.d = score.read(d)
        super().__init__(person(config), folder, plan_only=plan_only, **more)
        from ..move import shape
        self.sword = weapon.attach(self.base)
        self.rig.shape = shape.measure(self.rig, self.base)       # 仕上げの検査と同じ、服を含めた実測の寸法で解く
        self.rig.front = body.Front(self.base, self.rig, self.scale, LOOSE)
        self.d, self.spaced = spacing.resolve(self.rig, self.scale, self.d, self.spec["movie"]["fps"])
        if self.R is not None:
            self.R.add(self.sword, self.rig.i)
        self.notes = []

    # 噛み合わせ
    def match(self, say=lambda m: None):
        """踏み込みの長さと、こぶしの当たる所を決める → {名前: Fighter}。「間合い」と書いた所は、腕が届くまで近づける"""
        self.drafts, self.skins = {}, None
        try:
            return self.near(say)
        finally:
            del self.drafts, self.skins

    def near(self, say):
        got = self.fit(say)
        for _ in range(2):
            new = spacing.nudge(self.d, self.spaced, got[0], self.more, self.left) if self.spaced else None
            if new is None:
                break
            old = self.d, self.spaced, self.more, self.left
            self.d, self.spaced, seed = new
            try:
                got = self.fit(say, seed)
            except ValueError as e:         # 近づけると足の運びが重なる。前の間合いのまま、届かない分を検査が知らせる
                self.d, self.spaced, self.more, self.left = old
                say(f"これより近づけません　{e}")
                break
        return got

    def fit(self, say=lambda m: None, seed=None):
        fps = self.spec["movie"]["fps"]
        rate = body.rate(fps)
        more, aims = {n: dict((seed or {}).get(n, {})) for n in self.d["人物"]}, {}
        best = None
        drafts = self.drafts                     # 粗く解いた姿。相手の時間割が前の回と同じなら、解き直さない
        key = "match_"+hashlib.sha1(pickle.dumps(({k: v for k, v in self.d.items() if k not in ("音", "検査", "カメラ", "説明")}, fps, sorted(self.rig.b.items()), self.scale, version(), self.rig.front.x.tobytes(), self.rig.front.arm)+((more,) if seed else ()))).hexdigest()
        got = body.recall(key)
        if got is not None:             # 前に決めた踏み込みを使う
            more, aims, self.left = got
            self.more = more
            P = plan.arrange(self.rig, self.scale, self.d, fps, aims, more)
            return P, self.motions(P, rate)
        # はじめは粗く解いて間合いを探し、合ったら仕上がりと同じ解き方で詰める
        fine = 0
        for turn in range(TRIES+REFINE):
            used = deepcopy(more), dict(aims)
            P = plan.arrange(self.rig, self.scale, self.d, fps, aims, more)
            motions = self.motions(P, rate)
            full = turn >= TRIES or fine > 0
            pose = {}

            def look(n):
                if n not in pose:
                    same = full, motions[n]["鍵"], body.FLOOR
                    if same not in drafts:
                        q = body.solved(self.rig, motions[n], self.scale) if full else body.solve(self.rig, motions[n], self.scale, 2)
                        while len(drafts) > 5:
                            drafts.pop(next(iter(drafts)))
                        drafts[same] = (q,)+self.rig.fk(q.G, q.pel)
                    pose[n] = drafts[same]
                return pose[n]
            worst, left = 0., []
            for n, f in P.items():
                if not f.hits:
                    continue
                q, D, X_ = look(n)
                for j, h in enumerate(f.hits):
                    if h["結果"] == "当たる" and not h["指定"]:
                        new = self.surface(look(h["相手"]), h, plan.level(f.yaw_at(h["t"]))[0])
                        worst = max(worst, float(np.linalg.norm(new-np.asarray(h["所"]))))
                        aims[n, j] = new
                    i = int(round(h["t"]*rate))
                    if h["結果"] == "受けられる" and not h["指定"]:       # 刃を合わせる場所を、2人の両手がどちらも届く所へ寄せる
                        gap = self.short(look(h["相手"]), motions[h["相手"]], h["t"])
                        e = np.asarray(h["所"])-body.strike_point(self.rig, D, X_, self.scale, h)[i]
                        worst = max(worst, float(np.linalg.norm(gap)), float(np.linalg.norm(e)))
                        d = plan.level(f.yaw_at(h["t"]))[0]
                        aims[n, j], go = self.meet((D, X_), look(h["相手"])[1:], motions[h["相手"]], h, i, d)
                        more[n][j] = more[n].get(j, 0.)+go
                        far = turned_back(e, f.yaw_at(h["t"]))
                        if np.linalg.norm(e) > CLOSE:       # 残ったずれの前後は、まだ前へ要る量で示す
                            far[0] = max(far[0], go)
                        left.append((n, j, np.round(far*1000).tolist()))
                        continue
                    e = np.asarray(aims.get((n, j), h["所"]))-body.strike_point(self.rig, D, X_, self.scale, h)[i]
                    d = plan.level(f.yaw_at(h["t"]))[0]
                    go = float(e[:2]@d)
                    if h["結果"] == "空振り" and not h["指定"]:          # 場所の指定が無い空振りは、左右と高さを腕の届く所へ寄せる
                        side = e if full else e-np.r_[d*go, 0]          # 仕上げでは、残った前後のずれも場所の側で受ける
                        aims[n, j] = np.asarray(h["所"], float)-side*.8
                    more[n][j] = more[n].get(j, 0.)+go
                    worst = max(worst, float(np.linalg.norm(e)))
                    left.append((n, j, np.round(turned_back(e, f.yaw_at(h["t"]))*1000).tolist()))
            say(f"間合い {turn+1}回目{'（仕上げ）' if full else ''}　残り {worst*1000:.0f} mm")
            if best is None or full and not best[5] or full == best[5] and worst < best[0]:
                best = worst, P, motions, left, used, full
            if worst < CLOSE:
                if full:
                    break
                fine = 1
            fine += full
            if fine > REFINE:
                break
        self.left, self.more = best[3], best[4][0]
        body.remember(key, best[4]+(best[3],))
        return best[1], best[2]

    def draft(self):
        """体を解く前の時間割。届くか・いつ当たるかだけ"""
        return plan.arrange(self.rig, self.scale, self.d, self.spec["movie"]["fps"])

    def meet(self, his, mine, m, h, i, d):
        """2人の両手がどちらも届く、刃の合う所 → (場所 m, 打つ人がさらに前へ出る量 m)。his・mine: 打つ人・受ける人の fk、d: 打つ向き。
        片方ずつ寄せると引っ張り合って収まらないので、4本の腕と踏み込みを一度に解く"""
        from scipy.optimize import least_squares
        far, back = body.arm_limits(self.rig)
        lock = next(v for v in m["合わせる"]["剣"] if v["from"] <= h["t"] <= v["to"])
        X, k = np.asarray(h["所"], float), self.scale
        at = np.array([np.interp(h["t"], lock["t"], np.asarray(lock["at"], float)[:, c]) for c in range(3)])
        blade = np.asarray(lock["R"], float)[min(int(np.searchsorted(lock["t"], h["t"])), len(lock["R"])-1)][:, 0]
        cut, d = np.asarray(h["刃"], float), np.r_[d, 0.]
        arms = []                           # (場所から見た手の位置 − 肩, 届く長さ, 踏み込みで動くか)
        for (D, P), hilt, b, moves in ((his, X-cut*h["刃m"], cut, 1.), (mine, at, blade, 0.)):
            for s in "RL":
                arms.append((hilt-b*(back*k if s == "L" else 0.)-P[self.rig.i[f"UpperArm.{s}"]][i]*k, far[s]*k-SPARE, moves))

        def cost(q):
            return np.r_[[max(0., np.linalg.norm(v+q[:3]-d*q[3]*w)-r) for v, r, w in arms], q[:3]*.05, q[3]*.04]
        q = least_squares(cost, np.zeros(4), bounds=(-.35, .35)).x
        return X+q[:3], float(q[3]-q[:3]@d)         # 場所を動かした分は、踏み込みの長さ（plan）がもう数えている

    def short(self, pose, m, t):
        """受ける剣の柄が、置きたい所から足りない分 m（置きたい所 − 実際）"""
        q, D, P = pose
        lock = next(v for v in m["合わせる"]["剣"] if v["from"] <= t <= v["to"])
        want = np.array([np.interp(t, lock["t"], np.asarray(lock["at"], float)[:, k]) for k in range(3)])
        return want-weapon.axis(self.rig, D, P, self.scale)[0][int(round(t*q.rate))]

    def surface(self, pose, h, go):
        """当たる瞬間の、相手の服の面 → こぶしが浅く沈む所 m"""
        from ..core.geom import Tree
        from ..move.audit import Surface
        q, D, P = pose
        i = int(round(h["t"]*q.rate))
        root = np.eye(4)
        M = self.rig.matrices(np.stack([D[b] for b in range(len(self.rig.names))]), np.stack([P[b] for b in range(len(self.rig.names))]), i, root)
        if self.skins is None:                   # 体と服は、間合いを決める間は変わらない
            self.skins = [q for q in (Surface(p, self.rig, 1.) for p in self.base.parts.values() if p.name != weapon.PART and len(p.T) and p.W) if len(q.tri)]
        go = np.r_[go, 0.]
        x = np.asarray(h["所"], float)
        a, b = x-go*.6, x+go*.6                  # こぶしの通り道。この線分の箱に掛かる面だけを調べる
        low, high = np.minimum(a, b)-1e-4, np.maximum(a, b)+1e-4
        V, T, at = [np.zeros((0, 3))], [np.zeros((0, 3), int)], 0
        for q_ in self.skins:
            v = q_.vertices(M, {})*self.scale
            side = (v < low)*np.uint8([1, 2, 4])+(v > high)*np.uint8([8, 16, 32])
            side = side.sum(1, dtype=np.uint8)[q_.tri]
            use = np.flatnonzero((side[:, 0] & side[:, 1] & side[:, 2]) == 0)
            if len(use):
                ids, tri = np.unique(q_.tri[use], return_inverse=True)
                V.append(v[ids])
                T.append(tri.reshape(-1, 3)+at)
                at += len(ids)
        far = Tree(np.concatenate(V), np.concatenate(T)).ray(a[None], go[None], 1.2)[0] if at else np.array([np.inf])
        if not np.isfinite(far[0]):
            raise ValueError(f"戦闘の指示　{h['相手']} の体が、当たる所の前にありません")
        return x-go*.6+go*(far[0]+DEPTH)

    def motions(self, P, rate):
        fps = self.spec["movie"]["fps"]
        stop = []
        for f in P.values():
            for q in f.log:
                s = q.get("止め") or {}
                for a, sec in ((q.get("当たる"), s.get("当たり", 0)), (q.get("決め", [0, 0])[0]+.15 if "決め" in q else None, s.get("決め", 0))):
                    if a is not None and sec > 0:
                        stop.append((round(a*fps)/fps, max(1, round(sec*fps))/fps))
        end = max(f.t for f in P.values())
        end = np.ceil(end*fps)/fps
        out = {}
        for i, (n, f) in enumerate(P.items()):
            m = f.motion(end, sorted(stop), i, rate)
            m["衝突"] = [(h["t"]-body.HIT, h["t"]+(body.PUSH if h["結果"] == "当たる" and h["相手"] == n else body.HIT)) for g in P.values() for h in g.hits if h["結果"] != "空振り"]
            m["突かれる"] = [h["t"] for g in P.values() for h in g.hits if h["結果"] == "当たる" and h["相手"] == n]
            m["版"] = version()
            m["鍵"] = hashlib.sha1(pickle.dumps((m, sorted(self.rig.b.items()), self.scale, self.rig.front.x.tobytes(), self.rig.front.arm))).hexdigest()
            out[n] = m
        return out

    def plan(self, *a, **k):
        with body.dispatch():
            return super().plan(*a, **k)

    def length(self, m):
        return m["秒"]+sum(d for _, d in m["止め"])

    def solve(self, say=lambda m: None, *, swing=True, change=None):
        """全員の動き → {名前: Plan}。change(名前, 時間割) は試験用。時間割を変えてから解く"""
        P, M = self.match(say)
        self.fighters, self.M = P, M
        if change:
            for n in M:
                M[n] = change(n, deepcopy(M[n])) or M[n]
                M[n]["鍵"] = hashlib.sha1(pickle.dumps((n, M[n], self.scale))).hexdigest()
        from ..daily.stage import shots_for
        movie = deepcopy(self.spec["movie"])
        for row in movie["shots"]:
            row["camera"] = {**row.get("camera", {}), **self.d["カメラ"]}
        fps = movie["fps"]
        first = next(iter(M.values()))
        cut = shots_for(movie, self.length(first))
        plans = {}
        for n, m in M.items():
            out, at = [], 0
            for row, F in cut:
                out.append(dict(deepcopy(row), seconds=F/fps, motion=m, motion_start=at/fps, place=[0., 0.], turn=0., look=self.watch(n, at/fps, F/fps)))
                at += F
            say(f"{n} の全身を解いています")
            plans[n] = p = self.plan(out, fps, movie["size"])
            p.battle = n
            if P[n].w == "剣":
                p.payload = self.weight(p)
            p.w = dict(p.w)
            if P[n].w != "剣":
                p.w[weapon.HIDE] = np.ones(p.F)
            if swing:
                from ..dance import finish
                q, info = finish.apply(self, p)
                q.battle, q.report["swing"] = n, info
                plans[n] = self.floor_cloth(q)
        if swing:
            from . import sleeves
            sleeves.finish(self, plans)
        self.plans, self.main = plans, self.d["主役"]
        self.current = plans[self.main]
        return plans

    def floor_cloth(self, p):
        """骨の揺れだけで床に戻らなかった裾を、地面からの距離に応じて補正する。"""
        if self.world is None:
            return p
        from ..daily import check, cloth
        rows = cloth._tail(self)
        if not rows:
            return p
        q = copy(p)
        q.w = dict(p.w)
        for f, (M, keys) in check.frames(self, p, range(p.F)):
            for row in rows:
                sf = row["sf"]
                v = sf.vertices(M, keys)
                ids = np.flatnonzero((~sf.unbound) & (v[:, 2] < p.root[f, 2, 3] + .15))
                if "付き" in row and row["三角"] is None:
                    ids = np.intersect1d(ids, row["付き"][0])
                if not len(ids):
                    continue
                gap = v[ids, 2] - self.world.height(v[ids, 0], v[ids, 1])
                low = gap < .012
                if not low.any():
                    continue
                ids = ids[low]
                # 日常動作で使う床の曲線を、傾いた地面にも点ごとに適用。
                rel = v[ids].copy()
                rel[:, 2] = gap[low]
                delta = cloth._on_floor(rel, 0.)
                A = (sf.weights[ids] @ M.reshape(len(M), 12)).reshape(-1, 3, 4)[:, :, :3]
                local = np.zeros_like(sf.part.V, dtype=np.float32)
                local[ids] = np.linalg.solve(A, delta[..., None])[..., 0]
                key = f"AFXF_FLOOR_{sf.part.name}_{f}_" + hashlib.sha256(local).hexdigest()[:16]
                sf.part.keys[key] = local
                q.w[key] = np.zeros(p.F)
                q.w[key][f] = 1.
        return q

    def weight(self, p):
        """筋の計算（halo creature --motion と同じ道）へ渡す、右手に掛かる剣の重さ"""
        from ..film import shot_frames
        from ..move.payload import demand
        i, k = self.rig.i[weapon.BONE], weapon.size(self.rig)
        at = (p.P[i]+mv(p.D[i], np.broadcast_to(hand(self.rig, "R")["th"]*weapon.MIDDLE*k, p.P[i].shape)))*self.scale
        return demand("R", weapon.KG*(k*self.scale)**3, at, np.ones(p.F, bool), shot_frames(p.shots, p.fps), 1/p.fps)

    def watch(self, name, start, sec):
        """相手の目を見続ける。鍵は0.2秒おき"""
        others = [f for n, f in self.fighters.items() if n != name]
        if not others:
            return []
        f = others[0]
        m = self.M[name]
        out = []
        for t in np.arange(0, sec, .2):
            a = float(body.clock(m, start+t))
            xy = f.where(a)
            z = f.shoulder+.17-.6*f.leg*float(np.interp(a, [x for x, _ in f.keys["沈み"]], [y for _, y in f.keys["沈み"]]))
            out.append(dict(t=round(float(t), 3), at=skel_to_world(np.r_[xy, z]).tolist()))
        return out

    def exact(self, name):
        """画面のコマに間引く前の、細かい解 → (解, D, P)"""
        q = body.solved(self.rig, self.M[name], self.scale)
        if not hasattr(q, "pose"):
            q.pose = self.rig.fk(q.G, q.pel)
        return (q,)+q.pose


def turned_back(v, yaw):
    """骨格軸のずれ → 体から見た（前・左・上）"""
    return plan.turned(v, -yaw)
