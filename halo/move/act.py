# Copyright (c) 2026 Lida
"""素材を使わない動き。歩く・走る・その場で向きを変える・跳ぶ・回る・立つを、力のつり合いから作る。

どれも同じ順で解く：足の置き方と押す力の中心を決める → 重心の道筋を力学で解く → 腰をその重心に合わせる → 足首へ脚を合わせる。"""
import numpy as np
from . import gait, girdle
from .body import LIMIT, Body, conserve_spin
from .shape import of, stand as stand_drop
from .tools import *
WALKS = ("walk", "run", "turn"); TYPES = ("walk", "run", "turn", "jump", "spin", "idle")
KEYS = {"walk": {"speed", "stride", "duty", "start", "stop", "curve", "sway", "arms", "foot"}, "run": {"speed", "stride", "duty", "curve", "arms"}, "turn": {"angle", "seconds", "wait"}, "jump": {"height", "distance", "spin", "wait", "tuck"}, "spin": {"turns", "wait", "side"}, "idle": {"sway", "look", "shoulders"}}


def pose(rig, F, dt, yaw, hip, chest, head, arms, foot, freq=2.4, shoulders=(0., 0.)):
    """体の角度（度）から回転を組む。hip・chest: (ひねり, 左を上げる, 前へ倒す)、head: (ひねり, 前へ倒す)、
    arms: {L/R: (F,3) 前へ振る・横へ開く・ひじ}、foot: {L/R: (向き, 傾き, 指の付け根の曲げ)}。腕は重さのあるばねで遅れて付いてくる。shoulders: 肩を (後ろへ, 上へ) 足す分"""
    a3 = lambda v: np.broadcast_to(np.asarray(v, float), (F,)); W = deg(Z, a3(yaw)); at = lambda q: W @ deg(Z, a3(q[0])) @ deg(X, a3(q[1])) @ deg(Y, a3(q[2])); G = {"Pelvis": at(hip), "UpperChest": at(chest)}; G["Spine"], G["Chest"] = slerp(G["Pelvis"], G["UpperChest"], .30), slerp(G["Pelvis"], G["UpperChest"], .68); G["Head"] = W @ deg(Z, a3(head[0])) @ deg(Y, a3(head[1])); G["Neck"] = slerp(G["UpperChest"], G["Head"], .5); T = G["UpperChest"]
    for sd, sg in (("L", 1), ("R", -1)):
        q = lag(np.broadcast_to(np.asarray(arms[sd], float), (F, 3)), dt, freq) if freq else np.broadcast_to(np.asarray(arms[sd], float), (F, 3)); fw, op, el = np.radians(q).T; H = lambda n: rig.H[rig.i[f"{n}.{sd}"]]; d0, d1 = H("Forearm") - H("UpperArm"), H("Hand") - H("Forearm")
        d = np.stack([np.sin(fw) * np.cos(op), sg * np.sin(op), -np.cos(fw) * np.cos(op)], 1); G[f"Shoulder.{sd}"] = T @ girdle.turn(d, sg, *shoulders)
        bend = np.stack([np.cos(fw), -.42 * sg * np.cos(np.minimum(np.abs(fw), 1.5)) * ss(-1.3, .5, fw), np.sin(fw)], 1); h = np.cross(d, bend); A = frame(d, h) @ frame(d0, -sg * Z).T; f = unit(d * np.cos(el)[:, None] + unit(bend - (bend * d).sum(1)[:, None] * d) * np.sin(el)[:, None]); G[f"UpperArm.{sd}"] = T @ A @ deg(d0, sg * 22.); G[f"Forearm.{sd}"] = T @ frame(f, h) @ frame(d1, -sg * Z).T; G[f"Hand.{sd}"] = G[f"Forearm.{sd}"] @ deg(X, -sg * 6.) @ deg(d1, sg * 8.)
        y, p, t = foot[sd]; Fy = deg(Z, a3(y)); G[f"Foot.{sd}"] = Fy @ deg(Y, a3(p)); G[f"Toes.{sd}"] = Fy @ deg(Y, a3(p) - a3(t))
    return G


SPEED = {"run": (1.9, 4.5), "walk": (.35, 1.9)}   # 受け付ける速さ m/秒
MARGIN = 2.6   # 重心のずれを測るとき、前後に余分に歩かせる秒数。stepping の余白 1.3 秒より長くする（足りないと、端で止まった足が測定に混ざる）
LEAD = {}   # 腰から見た重心のずれ（一度解いた歩き方ごとに覚えておく）


def limbs(rig, scale):
    """1周の逆動力学に使う、足・すね・腿の重さ（体重比）・重心・回転半径²"""
    b = Body(rig, scale); o = []
    for n in ("Foot.L", "LowerLeg.L", "UpperLeg.L"): j = b.i.index(rig.i[n]); q = (b.c0[j][0], b.c0[j][2]) if n[0] == "F" else (dict(L=.44, U=.361)[n[0]], 0.); o.append(tuple(round(float(v), 6) for v in (b.m[j] / b.mass, *q, b.J[j][1, 1] / b.m[j] / scale ** 2)))
    return tuple(o)


class _PlannedCycle(gait.Cycle):
    """歩幅と周期は姿勢に依存しない。角度や接地が必要になった時点で一度だけ解く。"""
    def __init__(self, rig, scale, speed, args):
        from copy import copy
        l1, l2, foot, _, k, v, kind, step, _ = args
        velocity = v / k
        self.S = step / k if step else gait.stride(l1+l2+foot[0], velocity, G9/k, kind=="run")
        self.T = self.S / velocity
        # 次の動作で rig.shape、mass、swing が差し替わっても、計画時の寸法を使う。
        self._pending = (copy(rig), scale, speed, args)

    def __getattr__(self, name):
        pending = vars(self).get("_pending")
        if pending is None or name.startswith("__"):
            raise AttributeError(name)
        solved = _solve_cycle(*pending)
        vars(self).update(vars(solved))
        del self._pending
        return getattr(solved, name)


def cycle(rig, scale, speed, kind, stride=None, duty=None):
    sh = of(rig)
    H = lambda n: rig.H[rig.i[n]]
    r = lambda v: round(float(v), 6)
    a = (r(np.linalg.norm(H("LowerLeg.L") - H("UpperLeg.L"))),
         r(np.linalg.norm(H("Foot.L") - H("LowerLeg.L"))),
         tuple(map(r, (sh.ankle, sh.heel, sh.ball, sh.tip, sh.toe_z))),
         (r((H("UpperLeg.L")[1] - H("UpperLeg.R")[1]) / 2), r(H("UpperLeg.L")[2] - H("Pelvis")[2])),
         r(scale), round(float(speed), 3), kind, stride, duty)
    return _PlannedCycle(rig, scale, speed, a)


def _solve_cycle(rig, scale, speed, a):
    sh = of(rig)
    kind = a[6]
    q = dict(pitch=round(sh.pitch, 3), limbs=limbs(rig, scale), limit=tuple(LIMIT.values()), tilt=(4.5, 3.8) if kind == "walk" else (6., 3.)); k = a + (speed, id(sh))
    if k in LEAD: return gait.solve(*a, **q, lead=LEAD[k])
    c = gait.solve(*a, **q); fps = 96; ts = np.arange(int(np.ceil(c.T * fps)) + 1) / fps; S = c.S; m = 2 * int(np.ceil(MARGIN / c.T)); st = [dict(side="LR"[i % 2], t=(i - m) * c.T / 2, x=(i - m) * S / 2, y=c.w * (1 if i % 2 == 0 else -1), yaw=0., a=1.) for i in range(2 * m + 4)]; G, pel, *_ = stepping(rig, scale, c, st, ts, fps, c.T, dict(speed=speed)); D, P = rig.fk(G, pel)   # 手足の振りで重心が腰からどれだけ動くかを測り、それを入れてもう一度解く
    off = (Body(rig, scale).com(D, P) - P[rig.i["Pelvis"]])[:, 0]; p = np.arange(gait.N) / gait.N; v = np.interp(p * c.T, ts, off); v = (v + np.roll(v, gait.N // 2)) / 2; w = 4 * np.pi * p; LEAD[k] = tuple(round(float(x), 6) for x in (v.mean(), *(2 * np.mean(v * b) for b in (np.cos(w), np.sin(w), np.cos(2 * w), np.sin(2 * w))))); return gait.solve(*a, **q, lead=LEAD[k])


def stepping(rig, scale, c, steps, times, fps, T, style):
    """足の置き方の列から全身を作る。steps: [dict(side, t=着く時刻, x, y, yaw, a=歩幅の割合)]（単位は骨格・秒・度）。t=-99 は最初から立っている足"""
    body = Body(rig, scale); sh = body.sh; za = sh.heel + .38 * (sh.ball - sh.heel); run = c.kind == "run"; pad = 1.3; dt = 1 / fps; n0 = int(round(pad * fps)); F = len(times) + 2 * n0; t = times[0] + (np.arange(F) - n0) * dt; duty, sole = c.duty, c.sole; mid = .42 * duty; g0 = 0 if run else duty - .5; zm = za + (sh.ball - za) * (mid - g0) / ((min(duty, .5) if run else .43) - g0);   # 接地の途中で歩幅の割合が切り替わっても、押す点が跳ばない基準
    foot, touch, feetp, spot, wt = {}, {}, {}, {}, {}; xc = lambda p: c.ankle(p)[0] + c.S * p; x0, x1 = xc(np.array([duty]))[0], c.ankle(np.array([1.]))[0][0] + c.S; z0, z1 = c.ankle(np.array([duty]))[1][0], c.ankle(np.array([1.]))[1][0]; ph0, ph1 = c.phi(np.array([duty]))[0], c.phi(np.array([1.]))[0]; ds = max(duty - .5, .0) * T
    for sd, sg in (("L", 1), ("R", -1)):
        E = [s for s in steps if s["side"] == sd]; A = np.zeros((F, 3)); yw, fi, bend = np.zeros(F), np.zeros(F), np.zeros(F); on = np.zeros(F, bool); sx, up = np.zeros(F), np.zeros(F)
        for i, e in enumerate(E):
            nx = E[i + 1] if i + 1 < len(E) else None; land = e["t"]; off = nx["t"] - (1 - duty) * T if nx else 1e9; q = (t >= land) & (t < off); aO = nx["a"] if nx else 0.
            pe, pl = np.clip((t - land) / T, 0, mid), np.clip(duty - (off - t) / T, mid, duty); early = (t - land) / T < mid; p = np.where(early, pe, pl); am = e["a"] + (aO - e["a"]) * ss(mid - .12, mid + .12, (t - land) / T); f = c.phi(p) * am; cy, sy = np.cos(np.radians(e["yaw"])), np.sin(np.radians(e["yaw"])); rx = sole.x(f)
            A[q] = np.stack([e["x"] + cy * rx, e["y"] + sy * rx, sole.z(f)], 1)[q]; yw[q], fi[q], on[q] = e["yaw"], f[q], True; bend[q] = np.maximum(f, 0)[q]; s1 = np.clip((np.where(early, pe, np.maximum(pl, mid)) - (0 if run else duty - .5)) / ((min(duty, .5) if run else .43) - (0 if run else duty - .5)), 0, 1); amp = am; sx[q] = (zm + ((np.interp(p, np.arange(gait.N) / gait.N, c.cop) if run else np.interp(s1, [0, 1], [za, sh.ball])) - zm) * amp - (0 if run else (za - sh.heel) * (1 - ss(.03, .13, pe)) * early * amp))[q]
            ru = ds if land > -90 else 1; first = land < -90; rd = .42 if first or (nx and nx["a"] < 1 and off - land > duty * T * 1.05) else ds; up[q] = ((ss(land, land + max(ru, .02), t) if not run else 1) * (1 - ss(off - max(rd, .02), off, t) if nx and not run else 1) + 1e-6 * np.ones(F))[q]
            if nx:
                q = (t >= off) & (t < nx["t"]); p = np.clip(duty + (t - off) / T, duty, 1); u = (p - duty) / (1 - duty); a = nx["a"]; g = (xc(p) - x0) / (x1 - x0); c0, s0, c1, s1_ = cy, sy, np.cos(np.radians(nx["yaw"])), np.sin(np.radians(nx["yaw"])); f0, f1 = ph0 * a, ph1 * a; b = .010 * np.sin(np.pi * u) ** 2 * sg; yy = e["yaw"] + (nx["yaw"] - e["yaw"]) * ss5(0, 1, u); lift = c.ankle(p)[1] - (z0 + (z1 - z0) * u); r = np.radians(yy)
                X0, Y0 = e["x"] + c0 * sole.x(f0), e["y"] + s0 * sole.x(f0); X1, Y1 = nx["x"] + c1 * sole.x(f1), nx["y"] + s1_ * sole.x(f1); Zs = sole.z(f0) + (sole.z(f1) - sole.z(f0)) * u + lift * a; sw = np.maximum(.016 * np.sin(np.pi * u) ** 1.5, 1e-5); Zs = Zs + sw * np.logaddexp(0, (sole.z(c.phi(p) * a) + .003 * np.sin(np.pi * u) ** 2 - Zs) / sw)   # 歩幅の小さい一歩でも、長い足のつま先・かかとが床へ入らない
                A[q] = np.stack([X0 + (X1 - X0) * g - np.sin(r) * b, Y0 + (Y1 - Y0) * g + np.cos(r) * b, Zs], 1)[q]; yw[q] = yy[q]; fi[q] = (c.phi(p) * a)[q]; bend[q] = (np.maximum(c.phi(p) * a, 0) * (1 - ss(duty, duty + .2, p)))[q]
        out = np.r_[4., 0][0] * sg; foot[sd] = (yw + out * 0, np.degrees(fi), np.degrees(bend)); feetp[sd], touch[sd], wt[sd] = A, on, up * on; r = np.radians(yw); spot[sd] = np.stack([A[:, 0] - np.cos(r) * (sole.x(fi) - sx) - np.sin(r) * .006 * -sg, A[:, 1] - np.sin(r) * (sole.x(fi) - sx) + np.cos(r) * .006 * -sg], 1)
    tot = wt["L"] + wt["R"]; hold = tot > 1e-9; Pz = (spot["L"] * wt["L"][:, None] + spot["R"] * wt["R"][:, None]) / np.maximum(tot, 1e-9)[:, None]; g = np.flatnonzero(hold); Pz = np.stack([np.interp(np.arange(F), g, Pz[g, k]) for k in (0, 1)], 1)
    ks = sorted([s for s in steps if s["t"] > -90], key=lambda s: s["t"]); tk = np.array([s["t"] for s in ks]); ref = next(s for s in ks if s["side"] == "L")["t"]; ph = (t - ref) / T; amp = smooth(np.interp(t, np.r_[tk[0] - T / 2, tk, tk[-1] + T * .5], np.r_[0 if style.get("start") else ks[0]["a"], [s["a"] for s in ks], 0 if style.get("stop") else ks[-1]["a"]]), .10 / dt); hd = smooth(np.interp(t, tk - T * .12, np.unwrap(np.radians([s["yaw"] for s in ks])) * 180 / np.pi), .13 / dt)
    hz, _ = c.hip(ph); vz = np.interp(np.mod(ph, 1), c.p1, np.r_[c.vz, c.vz[0]]); stand = rig.H[rig.i["Pelvis"]][2] - stand_drop(rig); high = (hz + vz) * amp + stand * (1 - amp); nz = np.interp(np.mod(ph, 1), c.p1, np.r_[c.n, c.n[0]]) * scale if run else np.maximum(G9 + acc(smooth(high, .02 / dt), dt) * scale, 3.)
    com_h = np.full(F, (rig.H[rig.i["Pelvis"]][2] + sh.drop + .085 * sh.leg) * scale); xy = np.stack([gait.follow(Pz[:, k] * scale, nz, com_h, G9, dt) for k in (0, 1)], 1); w = 2 * np.pi * ph; v = style["speed"]; swing = style.get("arms", 1.) * amp; ay, al = c.pose(ph); tw = (9. if run else 6.5) * np.cos(w) * swing; ar = {}
    if style.get("pivot"):
        # 最初の着地点の向きを待機中まで延長しない。左右の足は連続した角度で補間済み。
        hd = smooth((foot["L"][0]+foot["R"][0])*.5,.09/dt)
    for sd, sg in (("L", 1), ("R", -1)):
        s = -sg * np.cos(w + (.25 if not run else .15))
        ar[sd] = np.stack([(s * 21 * np.clip(v / 1.1, .5, 1.3) + 1) * swing + 3 * (1 - swing), 9 - 1.5 * swing + 0 * s, 15 + (6 + 11 * np.maximum(s, -.4)) * swing], 1) if not run else np.stack([s * 34 - 8, 18 + 3 * s, 84 + 14 * s], 1)
    lean = (6.5 if run else 1.5) * amp + 1.; bob = np.cos(2 * w - .6); hip = (ay * amp * style.get("sway", 1.), al * amp * style.get("sway", 1.), (5. if run else 1.5) * amp); chest = (tw, -al * .30 * amp, lean + .8 * bob * amp); head = (tw * .12, lean * .35 - .7 * bob * amp); H = rig.H[rig.i["Pelvis"]]
    adjust = style.get("pelvis",{})
    strength = adjust.get("strength",1.)
    if adjust and strength:
        # 位相は足の一周に対する割合。足を置く時刻と位置を変えない。
        twist, tilt = c.pose(ph+adjust.get("phase",0.))
        sway = amp*style.get("sway",1.)
        dy = strength*(twist*adjust.get("twist",1.)*sway-hip[0])
        dr = strength*(tilt*adjust.get("tilt",1.)*sway-hip[1])
        dp = strength*amp*adjust.get("lean_deg",0.)
        delta = (dy,dr,dp)
        hip = tuple(a+b for a,b in zip(hip,delta))
        chest = tuple(a+adjust.get("chest_follow",0.)*b for a,b in zip(chest,delta))
        high = high+strength*(adjust.get("lift",1.)-1.)*(high-high.mean())*amp
    # 肩の後退・挙上は胸郭基準。頭を胸へ寄せる量と、首に分配する量を分ける。
    shoulder = (0.,0.)
    if adjust and strength:
        follow = strength*adjust.get("head_follow",0.)
        head = tuple(a+follow*(b-a) for a,b in zip(head,(chest[0],chest[2])))
        shoulder = tuple(strength*amp*adjust.get(k,0.) for k in ("shoulder_back_deg","shoulder_up_deg"))
    base = pose(rig, F, dt, hd, hip, chest, head, ar, foot, 2.6 if not run else 3.6,shoulder)
    if strength and "neck_share" in adjust:
        base["Neck"] = slerp(base["UpperChest"],base["Head"],.5+strength*(adjust["neck_share"]-.5))
    com = np.c_[xy, np.zeros(F)]; pel = np.c_[xy / scale - H[:2], high - H[2]]
    # 肩の調整で手が腰へ入る場合。体格ごとの胴の太さから腕を解き、重心の反復にも含める。
    clearance = strength*adjust.get("arm_clear",0.)
    if clearance:
        from .body import clear_arms
        from .check import penetration
        fixed = dict(base)
        # 手首を外へ出しても、腕の長さで制限すると前腕が再び入ることがある。
        for _ in range(4):
            if not clear_arms(rig,fixed,pel,dt,allow=0.) or not penetration(rig,*rig.fk(fixed,pel),scale):
                break
        for key in fixed:
            if key in base and fixed[key] is not base[key] and key.startswith(("UpperArm.","Forearm.")):
                base[key] = slerp(base[key],fixed[key],clearance)
    for r in range(6):   # 重心と腰のずれを消しながら、振りの勢いも入れて解き直す。高さは1周の解のまま
        G = dict(base); need = legs(rig, G, pel, feetp)
        if need.max() > 1e-4 and r < 5: pel[:, 2] -= smooth(np.maximum.reduce([np.roll(need, i) for i in range(-2, 3)]) * 1.6, .03 / dt); G = dict(base); legs(rig, G, pel, feetp)   # 脚が届かない分は、重心を合わせる前に腰を下げる
        st = body.state(G, pel, dt)
        dL = smooth(diff(st["L"], dt), .02 / dt) / body.mass; h = st["com"][:, 2]; e = np.stack([-dL[:, 1] / h, dL[:, 0] / h], 1); e = np.clip(e, -6., 6.); tgt = np.stack([gait.follow(Pz[:, k] * scale, nz, h, G9, dt, e[:, k]) for k in (0, 1)], 1); pel[:, :2] += (tgt - st["com"][:, :2]) / scale
        if run: e = st["com"][:, 2] / scale - high; pel[:, 2] -= e - e[n0:-n0].mean()   # 走りは、浮いている間の重心が放物線を通るように
    G = dict(base); need = legs(rig, G, pel, feetp)
    if need.max() > 1e-4: pel[:, 2] -= smooth(np.maximum.reduce([np.roll(need, i) for i in range(-2, 3)]) * 1.6, .03 / dt); G = dict(base); need = legs(rig, G, pel, feetp)
    fingers(rig, dict(left="grip", right="grip") if run else {}, G, np.zeros(F), F)   # 走りは、軽く握った手
    if not run:
        from . import passive_hand
        passive_hand.walk(rig, G, dt)
    cut = slice(n0, n0 + len(times)); return {k: v[cut] for k, v in G.items()}, pel[cut], {s: v[cut] for s, v in feetp.items()}, {s: v[cut] for s, v in touch.items()}, dict(cycle=c.report, reach_short_mm=round(float(need[cut].max()) * scale * 1000, 1))


RUNS = ((None, 1.), (None, 1.15), (.39, 1.15), (.43, 1.), (None, 1.3), (.39, 1.), (.43, 1.15), (None, .85))   # 走りが通らないときに試す（接地の長さ、歩幅の倍率）。体・速さを変えて240通り解いた表から、通る組が多い順
WALK = ((None, 1.), (None, .92), (None, 1.08), (.62, .92), (None, .84))


def variants(rig, m, scale):
    """歩き・走りで順に試す指定の一覧。1つ目は元のまま。利用者が決めた歩幅・接地は変えない"""
    if m["type"] not in ("walk", "run"): return [m]
    run = m["type"] == "run"; o = [m]
    for d, f in (RUNS if run else WALK)[1:]:
        q = dict(m) | ({"duty": d} if d and not m.get("duty") else {}) | ({"stride": round(float(natural(rig, m, scale) * f), 4)} if f != 1 and not m.get("stride") else {})
        if q not in o: o.append(q)
    return o


def natural(rig, m, scale):
    """この体・この速さの、ふつうの歩幅（1周）m"""
    H = lambda n: rig.H[rig.i[n]]; leg = np.linalg.norm(H("LowerLeg.L") - H("UpperLeg.L")) + np.linalg.norm(H("Foot.L") - H("LowerLeg.L")) + of(rig).ankle; return gait.stride(leg, float(m.get("speed", 2.8 if m["type"] == "run" else 1.1)) / scale, G9 / scale, m["type"] == "run") * scale


def walk(rig, m, times, fps, scale):
    """{"type": "walk"|"run", "speed": m/秒, "stride": 1周の歩幅 m, "duty": 1周のうち足が着いている割合, "start": 止まった所から, "stop": 最後に止まる, "curve": この間に曲がる角度（度、左が正）}"""
    run = m["type"] == "run"; v = float(m.get("speed", 2.8 if run else 1.1)); lo, hi = SPEED[m["type"]]
    if not lo <= v <= hi: raise ValueError(f"{m['type']} の speed は {lo}〜{hi} m/秒")
    c = cycle(rig, scale, v, m["type"], m.get("stride"), m.get("duty")); T, S = c.T, c.S; end = float(times[-1]); start, stop = bool(m.get("start")) and not run, bool(m.get("stop")) and not run; curve = float(m.get("curve", 0)); st = []; W = c.w; h0 = rig.H[rig.i["Foot.L"]][0]; order = ("L", "R")
    if start: t0 = float(times[0]) + .50 + (1 - c.duty) * T; st += [dict(side=s, t=-99., d=0., a=0.) for s in "RL"]; ramp = [(.50, .55), (.88, .85)]; k0 = 1
    else: t0 = float(times[0]) - 4 * T / 2 * np.ceil(2.6 / T); ramp = []; k0 = 0
    n = int(np.ceil((end + (0 if stop else 2.6) - t0) / (T / 2))) + 1; n = max(n - (1 if stop else 0), 3 if stop else 1); d = 0. if start else -v / scale * (float(times[0]) - t0) * 1.; last = {"L": 0., "R": 0.}
    if stop: n = max(int((end - .45 - t0) / (T / 2)) + 1, 3)
    for k in range(n):
        r, a = ramp[k] if k < len(ramp) else (1., 1.); left = n - 1 - k
        if stop and left < 3: r, a = [(0., .30), (.62, .60), (.90, .88)][left] if left else (0., .30)
        d += S / 2 * r; st.append(dict(side=order[(k + k0) % 2], t=t0 + k * T / 2, d=d, a=a))
    end_d = d if stop else v / scale * (end - float(times[0])) if not start else d; total = max(end_d, 1e-6)
    for e in st:
        u = np.clip(e["d"] / total, 0, 1) if curve else 0.; R = total / np.radians(curve) if abs(curve) > .01 else None; psi = np.radians(curve) * u; ex = e["d"] - total * u if curve else 0.; px, py = (R * np.sin(psi) + ex * np.cos(psi), R * (1 - np.cos(psi)) + ex * np.sin(psi)) if R else (e["d"], 0.); sg = 1 if e["side"] == "L" else -1; w = W if e["a"] > .2 else W * 1.07; e |= dict(x=h0 + px - sg * w * np.sin(psi), y=py + sg * w * np.cos(psi), yaw=float(np.degrees(psi)))
    return stepping(rig, scale, c, st, times, fps, T, dict(speed=v, start=start, stop=stop, arms=m.get("arms", 1.), sway=m.get("sway", 1.), pelvis=m.get("pelvis",{})))


def turn(rig, m, times, fps, scale):
    """{"type": "turn", "angle": 度（左が正）, "seconds": 掛ける時間, "wait": 始まるまで}。足を踏みかえて向きを変える"""
    ang = float(m.get("angle", 180)); n = max(2, int(np.ceil(abs(ang) / 48))); n += n % 2; T = np.clip(2 * float(m["seconds"]) / (n + 1), .75, 1.3) if m.get("seconds") else .98; c = cycle(rig, scale, .6, "walk"); wait = float(m.get("wait", .25)); h0 = rig.H[rig.i["Foot.L"]][0]; sh = of(rig); mid = .33 * sh.ball; piv = np.array([h0 + mid, 0]); W = .84 * sh.hip; first = "L" if ang > 0 else "R"; other = {"L": "R", "R": "L"}
    def put(side, t, yaw, a): r = np.radians(yaw); sg = 1 if side == "L" else -1; fx, fy = np.cos(r), np.sin(r); return dict(side=side, t=t, yaw=yaw, a=a, x=piv[0] - mid * fx - sg * W * fy, y=piv[1] - mid * fy + sg * W * fx)
    st = [put(s, -99., 0., 0.) for s in "RL"]; t0 = float(times[0]) + wait + .42 + (1 - c.duty) * T; yaws = [ang * min(1, (k + 1) / (n - 1)) if k < n - 1 else ang for k in range(n)]; sd = first
    for k, y in enumerate(yaws): st.append(put(sd, t0 + k * T / 2, y, .36)); sd = other[sd]
    G, pel, feet, touch, info = stepping(rig, scale, c, st, times, fps, T, dict(speed=.5, start=True, stop=True, arms=.35, sway=.5, pivot=True))
    # 踏み替え中に手が腰へ入る場合だけ、全身の物理検査の前に腕を解き直す。
    from .body import clear_arms
    from ..core.coords import m_to_mm
    info["pivot_arm_mm"] = round(float(m_to_mm(clear_arms(rig,G,pel,1/fps,allow=0.)*scale)),4)
    info["done_at_s"] = round(t0 + (n - 1) * T / 2 + .3, 2)
    return G, pel, feet, touch, info


def idle(rig, m, times, fps, scale):
    """{"type": "idle", "sway": 重心のゆれの大きさ}。左右の足へゆっくり体重を移し、呼吸で胸が動く。
    "shoulders": {"back": 後ろへ, "up": 上へ} 度（すくめる・張る・すぼめる）、または "circle"（肩を回す）"""
    q = m.get("shoulders") or {}; q = girdle.circle(times) if q == "circle" else (np.clip(float(q.get("back", 0)), -16, 17), np.clip(float(q.get("up", 0)), -7, 13))
    t = np.asarray(times, float); F, dt = len(t), 1 / fps; body = Body(rig, scale); A = float(m.get("sway", 1.)); s = lambda f, p: np.sin(2 * np.pi * f * t + p); sw = A * (.62 * s(.13, .4) + .28 * s(.31, 1.9) + .10 * s(.71, .3)); fb = A * (.6 * s(.17, 2.2) + .4 * s(.41, .7)); br = s(.25, 0) + .22 * s(.5, .9); H = {x: rig.H[rig.i[f"Foot.{x}"]] + [0, 0, body.sh.drop] for x in "LR"}; feet = {x: np.tile(H[x] + [0, .006 * g, 0], (F, 1)) for x, g in (("L", 1), ("R", -1))}; on = np.ones(F, bool)
    arms = {x: np.stack([3.5 + 1.0 * br + 1.2 * sw * g + 1.1 * fb, 9.5 + .9 * br, 16 + 1.4 * br], 1) for x, g in (("L", 1), ("R", -1))}; base = pose(rig, F, dt, 0., (1.6 * sw, -1.5 * sw, 1.), (-1.2 * sw, .8 * sw, 1.2 - .9 * br), (-1.5 * sw, .8 + .5 * br + .8 * fb), arms, {"L": (5., 0., 0.), "R": (-5., 0., 0.)}, 1.6, q)
    mid = (H["L"] + H["R"]) / 2 * scale; u = body.sh.ball * scale; com = np.stack([mid[0] + u * (.47 + .11 * fb), mid[1] + .21 * body.sh.hip * scale * sw, np.zeros(F)], 1); hp = rig.H[rig.i["Pelvis"]]; pel = np.c_[com[:, :2] / scale - hp[:2], np.full(F, .0003 - stand_drop(rig)) - .0012 * np.abs(sw) + .0005 * br]
    for _ in range(3): G = dict(base); legs(rig, G, pel, feet); pel[:, :2] += (com - body.state(G, pel, dt)["com"])[:, :2] / scale
    G = dict(base); legs(rig, G, pel, feet); fingers(rig, {}, G, np.zeros(F), F); return G, pel, feet, {"L": on, "R": on.copy()}, {}


def twist(fw, fi, r, on):
    """指の付け根の丸み r で立って向き fw を変えるときの、足のずらし (F,2)。床に触れている点は傾き fi（ラジアン）につれて前へ移るので、付け根でなくその点のまわりに回す"""
    o = np.zeros((len(fi), 2)); fi = np.maximum(fi, 0)
    for a, b in runs(on): f, w = fi[a:b], fw[a:b]; c = np.r_[[w[0] * r * f[0]], (w[1:] + w[:-1]) / 2 * r * np.diff(f)[:, None]].cumsum(0); o[a:b] = c - w * r * f[:, None]
    return o


def quintic(t, a, b, p0, v0, a0, p1, v1, a1):
    T = b - a; u = np.clip((t - a) / T, 0, 1); M = np.array([[1, 0, 0, 0, 0, 0], [0, 1, 0, 0, 0, 0], [0, 0, 2, 0, 0, 0], [1, 1, 1, 1, 1, 1], [0, 1, 2, 3, 4, 5], [0, 0, 2, 6, 12, 20.]]); return np.stack([u ** i for i in range(6)], -1) @ np.linalg.solve(M, [p0, v0 * T, a0 * T * T, p1, v1 * T, a1 * T * T])


def whirl(body, make, s, total, dt, rounds=6):
    """全身の縦の軸まわりの勢いが λ·s(t) になる向きの列を解く（合計 total ラジアン）。腕をたたむと速く、開くと遅くなる。make(yaw) → G, pel"""
    F = len(s); w = s / max(s.sum() * dt, 1e-9) * total; yaw = np.cumsum(w) * dt
    for _ in range(rounds):
        G, pel = make(yaw); st = body.state(G, pel, dt); I = st["I"][:, 2, 2]; own = smooth(st["L"][:, 2] - I * diff(yaw, dt), .015 / dt); gate = ss(0, .25, s / s.max()); base = -own / I * gate; g = s / I; lam = (total - np.trapezoid(base, dx=dt)) / np.trapezoid(g, dx=dt); w = lam * g + base; yaw = np.r_[0, np.cumsum((w[1:] + w[:-1]) / 2)] * dt
    return yaw, float(lam * s.max()), I, w


THIGH = .438      # 太ももの長さ ÷ 股の高さ。標準の3体型とリダは .439〜.444、エリースは .388


def jump(rig, m, times, fps, scale, low=(0., 0.), tries=8, calm=(False, False)):
    """{"type": "jump", "height": 重心が上がる高さ m, "distance": 前へ m, "spin": 空中を含めて回る角度（度、左が正）, "wait": しゃがみ始めるまで秒, "tuck": 脚のたたみ}
    高さから滞空時間・しゃがみの深さ・踏み切りの長さが決まり、着地では同じ勢いを吸収する。
    太ももの短い体は、脚の長さに対して同じだけ沈むと、太ももが水平まで上がってお腹に入る。沈みを太ももの長さの割合まで浅くする。
    0.15 m までの小さい跳びは浅くしない（股が深く曲がらない）。0.4 m を超えると踏み切りの力が足りなくなるので、0.5 m までに元の深さへ戻す。
    calm: （しゃがみ始め, 着地からの立ち上がり）の勢いを、体が立った高さを越えない所（20×沈み÷秒²）で止める"""
    t = np.asarray(times, float); F, dt = len(t), 1 / fps; body = Body(rig, scale); h = float(m.get("height", .3)); dist = float(m.get("distance", 0.)); spin = np.radians(float(m.get("spin", 0.))); wait = float(m.get("wait", .3))
    if not .03 <= h <= .8: raise ValueError("jump の height は 0.03〜0.8 m")
    sh = body.sh; lg = sh.leg * scale / .924; sole = gait.Sole(sh.ankle, sh.heel, sh.ball, sh.toe_z); rise = max(.020, .078 * lg + (float(sole.z(np.radians(52.))) - sh.ankle + .004) * scale); tip, tip2 = rise - low[0], .078 * lg + .3 * (rise - .078 * lg) - low[1]; tip2 = min(tip2, tip + .9 * h); d = float(np.clip(lg * (.18 + .52 * h + .06 * (abs(spin) > .8)), .19 * lg, .42 * lg)); d *= 1 - max(0., 1 - float(np.linalg.norm(rig.H[rig.i["LowerLeg.L"]] - rig.H[rig.i["UpperLeg.L"]])) / (THIGH * sh.leg)) * float(ss(.15, .3, h) * (1 - ss(.4, .5, h))); vz = np.sqrt(2 * G9 * h); air = (vz + np.sqrt(vz * vz + 2 * G9 * (tip - tip2))) / G9; v2 = air * G9 - vz; tp = 2.05 * (d + tip) / vz; tc = .36 + .5 * d; dl = d * .90; tl = 2.25 * (dl + tip2) / v2; s0 = float(t[0]) + wait; c0 = s0 + tc; p0 = c0 + tp; l0 = p0 + air; e0 = l0 + tl; r0 = e0 + .62; push, up = vz / tp * 1.35, v2 / tl * 1.2; push, up = min(push, 20 * d / tc ** 2) if calm[0] else push, min(up, 20 * dl / (r0 - e0) ** 2) if calm[1] else up
    z = np.zeros(F); q = (t >= s0) & (t < c0); z[q] = quintic(t[q], s0, c0, 0, 0, 0, -d, 0, push); q = (t >= c0) & (t < p0); z[q] = quintic(t[q], c0, p0, -d, 0, push, tip, vz, -G9); q = (t >= p0) & (t < l0); z[q] = tip + vz * (t[q] - p0) - G9 / 2 * (t[q] - p0) ** 2; q = (t >= l0) & (t < e0); z[q] = quintic(t[q], l0, e0, tip2, -v2, -G9, -dl, 0, up); q = (t >= e0) & (t < r0); z[q] = quintic(t[q], e0, r0, -dl, 0, up, 0, 0, 0)
    fly = (t >= p0) & (t < l0); big = np.clip(h / .35, .4, 1.3); rot_ = abs(spin) > .8; key = lambda *k: flow(t, [(float(t[0]) - 9, k[0][1]), *k, (r0 + 99, k[-1][1])])
    fold = (62, 12, 112) if rot_ else (118 * min(1, big), 30, 24); arms = {}
    for sd in "LR": arms[sd] = key((s0, (3.5, 10, 16)), (c0 - .04, (-46 * min(big, 1.05), 13, 12)), (p0 - .01, ((100, 42, 20) if rot_ else (112 * min(1, big), 18, 30))), (p0 + air * (.30 if rot_ else .45), fold), (l0 - air * .20, fold if rot_ else (78, 36, 24)), (l0 + .03, (44, 46, 26)), (e0, (22, 30, 30)), (r0 + .15, (3.5, 10, 16)))
    lean = key((s0, 1.), (c0, 40 * d / (.32 * lg)), (p0, 3.), (p0 + air / 2, 4.), (l0, 9.), (e0, 36 * dl / (.32 * lg)), (r0, 1.2)); hipl = lean * .72; nod = -lean * .30
    s = np.interp(t, [c0 + tp * .15, p0, l0, e0], [0, 1, 1, 0]) * 1.; s = np.where(t < p0, ss(c0 + tp * .1, p0, t), np.where(t >= l0, 1 - ss(l0, e0, t), 1.)); tw = np.sign(spin) * key((s0, 0.), (c0, -16. if rot_ else 0.), (p0, 8. if rot_ else 0.), (p0 + air * .5, 0.), (r0, 0.))
    pt = key((c0 + tp * .45, 0.), (p0 - dt * .5, 52.), (p0 + air * .5, 44.), (l0, 24.), (l0 + min(.11, tl * .5), 0.), (r0, 0.)); fi = np.radians(pt); bend = np.where(t < p0, pt, np.where(t < l0, pt * (1 - ss(p0, p0 + .12, t)), 0)) + np.where(t >= l0 - .06, np.maximum(pt, 0) * ss(l0 - .06, l0, t), 0); bend = np.minimum(bend, pt); tuck = float(m.get("tuck", .35)) * min(1., h / .30); on = ~fly; H = rig.H[rig.i["Pelvis"]]; G0 = {}
    legmax = (np.linalg.norm(rig.H[rig.i["LowerLeg.L"]] - rig.H[rig.i["UpperLeg.L"]]) + np.linalg.norm(rig.H[rig.i["Foot.L"]] - rig.H[rig.i["LowerLeg.L"]])) * .985; tau = .034; W = sh.hip * (.84 + .15 * ss(p0, l0, t)); base = np.array([rig.H[rig.i["Foot.L"]][0], 0]); air_i = np.flatnonzero(fly); turn_z = lambda a: exp(np.stack([0 * a, 0 * a, a], -1))
    def feet_of(yaw, pel, com):
        """足首の道筋。床の上では指の付け根を動かさず向きだけ変え、空中では体と一緒に動かして、離れる形から着く形へつなぐ"""
        last = max(air_i[0] - 1, 0) if len(air_i) else F - 1; first = min(air_i[-1] + 1, F - 1) if len(air_i) else F - 1; end = spin if t[-1] > l0 else yaw[-1]; before = np.sign(spin) * np.maximum(np.abs(yaw) - .5, 0); facing = np.where(t < p0, before, end); facing[fly] = before[last] + (end - before[last]) * np.clip((yaw[fly] - yaw[last]) / ((yaw[first] - yaw[last]) or 1), 0, 1); stand = np.where(t < l0, 0., end); go = np.where(t < l0, 0., dist / scale); o, ya = {}, {}
        for sd, sg in (("L", 1), ("R", -1)):
            out = np.radians(sg * 7.); d2 = lambda a: np.stack([np.cos(a), np.sin(a)], 1); ball = base + np.c_[go, 0 * go] + np.stack([-np.sin(stand), np.cos(stand)], 1) * (sg * W)[:, None] + d2(stand + out) * sh.ball + d2(stand + out + np.pi / 2) * sg * sh.out; A = np.c_[ball + twist(d2(facing + out), fi, sh.toe_z, on) + d2(facing + out) * (sole.x(fi) - sh.ball)[:, None] - d2(facing + out + np.pi / 2) * sg * sh.out, sole.z(fi)]
            if len(air_i):
                c = com / scale; hipj = pel + rig.H[rig.i[f"UpperLeg.{sd}"]]; rel = [mv(turn_z(-yaw[i]), A[i] - c[i]) for i in (last, first)]; u = np.clip((t[fly] - t[last]) / max(t[first] - t[last], dt), 0, 1); x = rel[0] + (rel[1] - rel[0]) * ss5(0, 1, u)[:, None]; e0, e1 = t[fly] - t[last], t[first] - t[fly]; room = [max(0., legmax - np.linalg.norm(A[i] - hipj[i])) * np.e / tau for i in (last, first)]
                x[:, 2] -= min(vz / scale, room[0]) * e0 * np.exp(-e0 / tau) + min(v2 / scale, room[1]) * e1 * np.exp(-e1 / tau)   # 離れた直後・着く直前は、伸びる勢いの分だけ脚が伸びる
                k = np.sin(np.pi * u) ** 1.5; far = sd == "R"; x += k[:, None] * sh.leg / .877 * np.array([-.10 * tuck * (1.5 if far else .5), -sg * .02 * rot_, .34 * tuck * (1.25 if far else .85)]); A[fly] = c[fly] + mv(turn_z(yaw[fly]), x)
            o[sd], ya[sd] = A, np.degrees(facing + out)
        return o, ya
    state = dict(pel=None)
    n = np.maximum(G9 + acc(z, dt), 0.); n = np.where(fly, 0, np.maximum(n, .2)); foot_x = (rig.H[rig.i["Foot.L"]][0] + sh.ball * (.49 + .33 * ss(c0, p0, t) * (t < p0) + .40 * (1 - ss(l0, l0 + .2, t)) * (t >= l0))) * scale; Pz = np.c_[foot_x + dist * ss(p0, l0, t), 0 * t]; hc = np.zeros(F) + 1.
    def solve(yaw, rounds=3, pel=None):
        com = np.c_[gait.follow(Pz[:, 0], n, np.maximum((H[2] + sh.drop + .007) * scale + z, .35), G9, dt), 0 * t, (H[2] + sh.drop + .007) * scale + z] if "h0" not in state else np.c_[state["xy"], state["h0"] + z]; pel = com / scale - H if pel is None else pel
        for _ in range(rounds):
            feet, fy = feet_of(yaw, pel, com); G = pose(rig, F, dt, np.degrees(yaw), (0 * t, 0 * t, hipl), (tw, 0 * t, lean), (tw * .3, nod), arms, {x: (fy[x], pt, bend) for x in "LR"}, 4.2); legs(rig, G, pel, feet); st = body.state(G, pel, dt)
            if "h0" not in state:   # 立ったときの重心の高さを基準にする
                state["h0"] = float(st["com"][0, 2] - (pel[0, 2] + stand_drop(rig)) * scale)
            dL = smooth(diff(st["L"], dt), .03 / dt) / body.mass; hh = np.maximum(state["h0"] + z, .35); state["xy"] = np.stack([gait.follow(Pz[:, k], n, hh, G9, dt, np.where(fly, 0, np.clip(e, -1.5, 1.5))) for k, e in ((0, -dL[:, 1] / hh), (1, dL[:, 0] / hh))], 1); com = np.c_[state["xy"], state["h0"] + z]; pel = pel + (com - st["com"]) / scale
        feet, fy = feet_of(yaw, pel, com); G = pose(rig, F, dt, np.degrees(yaw), (0 * t, 0 * t, hipl), (tw, 0 * t, lean), (tw * .3, nod), arms, {x: (fy[x], pt, bend) for x in "LR"}, 4.2); state["short"] = legs(rig, G, pel, feet, np.where((t > p0 - .10) & (t < p0) | (t >= l0) & (t < l0 + .07), .944, .9995)); state["feet"] = feet; return G, pel
    yaw = np.zeros(F)
    if rot_:
        def mk(y): G, state["pel"] = solve(y, 2, state["pel"]); return G, state["pel"]
        yaw, L0, I, w = whirl(body, mk, s, spin, dt, 6)
    G, pel = solve(yaw, 4, state["pel"]); short = state["short"] * scale * on; half = p0 + air / 2; most = lambda k: float(short[k].max(initial=0)); up0, up1 = (most(k) - float(short[0]) > .0016 for k in (t < c0, t >= e0)); a_, b_ = most((t < half) & ~(up0 & (t < c0))), most((t >= half) & ~(up1 & (t >= e0))); over = (calm[0] or up0, calm[1] or up1)
    # 脚が届かない分だけ、離れる・着く高さを下げて解き直す。しゃがみ始めと立ち上がりで（立ち姿より）届かないのは体が浮きすぎたせいなので、高さは下げず勢いを抑える（下げると余計に強く浮き、解き直すたびに悪くなる）
    if tries and (max(a_, b_) > .0016 or over != calm): return jump(rig, m, times, fps, scale, tuple(q + e * 1.15 * (e > .0016) for q, e in zip(low, (a_, b_))), tries - 1, over)
    if fly.sum() > 4: G, pel = conserve_spin(body, G, pel, fly, dt); D, P = rig.fk(G, pel); state["feet"] = {s: np.where(fly[:, None], P[rig.i[f"Foot.{s}"]], v) for s, v in state["feet"].items()}; legs(rig, G, pel, state["feet"])
    fingers(rig, {}, G, np.zeros(F), F); info = dict(air_s=round(float(air), 3), crouch_m=round(d, 3), push_s=round(float(tp), 3), landing_s=round(float(l0 - t[0]), 2), needs_s=round(float(r0 + .2 - t[0]), 2), reach_short_mm=round(float(state["short"].max()) * scale * 1000, 1))
    if rot_: info |= dict(spin_momentum=round(L0, 2), turn_rate_deg_s=[round(float(np.degrees(np.abs(w[fly]).min())), 0), round(float(np.degrees(np.abs(w[fly]).max())), 0)] if fly.any() else None)
    return G, pel, state["feet"], {"L": on, "R": on.copy()}, info


def spin(rig, m, times, fps, scale):
    """{"type": "spin", "turns": 回る数（左回りが正）, "wait": 始まるまで秒}。片足のつま先で回る。勢いは踏み込みで付き、回っている間は保たれるので、腕をたたむと速くなる"""
    t = np.asarray(times, float); F, dt = len(t), 1 / fps; body = Body(rig, scale); turns = float(m.get("turns", 1.)); sg0 = np.sign(turns) or 1.; total = 2 * np.pi * turns; a = float(t[0]) + float(m.get("wait", .3)); b = a + .55; c_ = b + .30; hold = .62 * abs(turns) ** .9 + .12; e = c_ + hold; f = e + .42; g = f + .55; sup, fre = ("L", "R") if sg0 > 0 else ("R", "L"); gs = 1 if sup == "L" else -1; sh = body.sh; sole = gait.Sole(sh.ankle, sh.heel, sh.ball, sh.toe_z); st0 = stand_drop(rig); lu = sh.leg / .877; key = lambda *k: flow(t, [(float(t[0]) - 9, k[0][1]), *k, (g + 99, k[-1][1])]); H = rig.H[rig.i["Pelvis"]]
    op, cl = (28, 74, 26), (40, 15, 114); arms = {sup: key((a, (3.5, 10, 16)), (b, (10, 66, 24)), (c_, op), (c_ + .30, cl), (e - .12, cl), (f, (20, 68, 22)), (g + .1, (3.5, 10, 16))), fre: key((a, (3.5, 10, 16)), (b, (62, 30, 60)), (c_, op), (c_ + .30, cl), (e - .12, cl), (f, (20, 68, 22)), (g + .1, (3.5, 10, 16)))}
    up = sh.drop; drop = key((a, -st0), (b, up - .085 * lu), (c_ - .02, up - .022 * lu), (c_ + .1, up - .014 * lu), (e, up - .014 * lu), (f, up - .050 * lu), (g, -st0)); pt = key((b, 0.), (c_, 34.), (c_ + .1, 40.), (e, 40.), (f - .10, 0.)); fi = np.radians(pt); drop = drop + .8 * (sole.z(fi) - sh.ankle); s = ss(b, c_, t) * (1 - ss(e + .03, f, t)) * np.exp(-.10 * np.clip(t - c_, 0, None)); lift = ss(c_ - .06, c_ + .16, t) * (1 - ss(e + .02, f - .06, t)); on_s = np.ones(F, bool); on_f = (t < c_ - .06) | (t >= f - .06); W = .89 * sh.hip; hx = rig.H[rig.i["Foot.L"]][0]; ball0 = np.array([hx + sh.ball, gs * (W + sh.out)]); state = dict(pel=None); tw = sg0 * key((a, 0.), (b, -24.), (c_, 10.), (e, 4.), (g, 0.)); lean = key((a, 1.2), (b, 9.), (c_, 0.), (e, 0.), (f, 7.), (g, 1.2))
    def feet_of(yaw):
        r = np.where(t < b, 0, np.where(t < f - .06, yaw, total)); r = np.where(t < c_, sg0 * np.maximum(np.abs(yaw) - .35, 0), r); lag_ = .35 * sg0 * (1 - ss(c_, e, t)); r = np.where((t >= c_) & (t < f - .06), yaw - lag_, r); r = np.where(t >= f - .06, total, np.where(t > e, np.minimum(np.abs(r), abs(total)) * sg0, r)); r = smooth(r, .02 / dt); q = r + np.radians(gs * 6.); fw = np.stack([np.cos(q), np.sin(q)], 1); tip = ball0 + twist(fw, fi, sh.toe_z, on_s); state["tip"] = tip; A = {sup: np.c_[tip + fw * (sole.x(fi) - sh.ball)[:, None] - np.stack([-fw[:, 1], fw[:, 0]], 1) * gs * sh.out, sole.z(fi)]}
        # 浮いた足は、支えるひざの横に添える
        yb = np.where(t < c_ - .06, 0, yaw); p0 = np.array([hx, -gs * W, sh.ankle]); c2 = np.array([ball0[0], ball0[1], 0]); start = np.tile(p0, (F, 1)); R = lambda a_: exp(np.stack([0 * a_, 0 * a_, a_], 1)); body0 = np.array([ball0[0] - sh.ball, 0, 0]); near = c2 + mv(R(yaw), np.array([-.137 * sh.shin, -gs * 1.08 * sh.hip, sh.ankle + .745 * sh.shin])); rel = p0 - np.array([ball0[0], ball0[1], 0]); endp = c2 + mv(exp(np.array([0, 0, total])), rel); put = np.where((t < (c_ + e) / 2)[:, None], start, endp); A[fre] = put * (1 - lift[:, None]) + near * lift[:, None]; A[fre][:, 2] = np.maximum(A[fre][:, 2], p0[2]); yf = np.where(t < c_ - .06, 0., np.where(t >= f - .06, total, yaw)); yf = np.where(lift > 0, (np.where(t < (c_ + e) / 2, 0, total)) * (1 - lift) + yaw * lift, yf); return A, {sup: np.degrees(q), fre: np.degrees(yf) - gs * 6.}
    Lp = lambda A, sd: A[sd][:, :2]
    def solve(yaw, rounds=2, pel=None):
        feet, fy = feet_of(yaw); q = np.radians(fy[sup]); bs = state["tip"] + np.stack([np.cos(q), np.sin(q)], 1) * (-.74 * sh.ball * (1 - ss(b, c_, t) * (1 - ss(e, f, t))))[:, None]; q2 = np.radians(fy[fre]); bf = feet[fre][:, :2] + np.stack([np.cos(q2), np.sin(q2)], 1) * (.41 * sh.ball); wf = np.where(t < c_, .5 * (1 - ss(b - .15, c_ - .06, t)), .5 * ss(f - .06, f + .25, t)); P = (bs * (1 - wf[:, None]) + bf * wf[:, None]) * scale; pel = np.c_[P / scale - H[:2], drop] if pel is None else pel; pel[:, 2] = drop
        ptf = lift * 48.; mk = lambda: pose(rig, F, dt, np.degrees(yaw), (0 * t, gs * 3. * lift, lean * .5), (tw, 0 * t, lean), (tw * .2, lean * .2), arms, {sup: (fy[sup], pt, pt), fre: (fy[fre], ptf, 0 * t)}, 3.4)
        for _ in range(rounds):
            G = mk(); open_hip(G, yaw); legs(rig, G, pel, feet); st = body.state(G, pel, dt); hh = st["com"][:, 2]; n = np.maximum(G9 + acc(smooth(hh, .02 / dt), dt), 3.); dL = smooth(diff(st["L"], dt), .04 / dt) / body.mass; com = np.stack([gait.follow(P[:, 0], n, hh, G9, dt, np.clip(-dL[:, 1] / hh, -.8, .8)), gait.follow(P[:, 1], n, hh, G9, dt, np.clip(dL[:, 0] / hh, -.8, .8))], 1); pel = pel.copy(); pel[:, :2] += (com - st["com"][:, :2]) / scale
        G = mk(); open_hip(G, yaw); state["short"] = legs(rig, G, pel, feet); state["feet"] = feet; return G, pel
    def open_hip(G, yaw):   # 浮いた脚は、ひざを外へ開いて添える
        d = unit(rig.H[rig.i[f"LowerLeg.{fre}"]] - rig.H[rig.i[f"UpperLeg.{fre}"]]); G[f"UpperLeg.{fre}"] = deg(Z, np.degrees(yaw)) @ deg(Z, -gs * 38. * lift) @ deg(Y, -62. * lift)
    def mk(y): G, state["pel"] = solve(y, 2, state["pel"]); return G, state["pel"]
    yaw, L0, I, w = whirl(body, mk, s, total, dt, 6); G, pel = solve(yaw, 3, state["pel"]); fingers(rig, {}, G, np.zeros(F), F); q = (t >= c_) & (t <= e); info = dict(spin_momentum=round(L0, 2), inertia_open_closed=[round(float(I[np.searchsorted(t, c_, "left") % F]), 2), round(float(I[q].min()), 2)] if q.any() else None, turn_rate_deg_s=[round(float(np.degrees(np.abs(w[q])).min())), round(float(np.degrees(np.abs(w[q])).max()))] if q.any() else None, needs_s=round(g + .2 - float(t[0]), 2), reach_short_mm=round(float(state["short"].max()) * scale * 1000, 1)); return G, pel, state["feet"], {sup: on_s, fre: on_f}, info


PELVIS_RANGE = dict(strength=(0,1),twist=(0,2),tilt=(0,2),lean_deg=(-8,8),
                    phase=(-.2,.2),chest_follow=(0,1),lift=(.5,1.5),
                    shoulder_back_deg=(-8,8),shoulder_up_deg=(-6,8),head_follow=(0,1),neck_share=(0,1),
                    arm_clear=(0,1))
for _kind in ("walk","run"):
    KEYS[_kind].add("pelvis")


def check_pelvis(m):
    q = m["pelvis"]
    if m.get("type") not in ("walk","run") or not isinstance(q,dict) or not q or set(q)-PELVIS_RANGE.keys():
        raise ValueError("pelvis は歩行・走行の骨盤調整です。項目を確認してください")
    for name,value in q.items():
        lo,hi = PELVIS_RANGE[name]
        if type(value) not in (int,float) or not lo<=value<=hi:
            raise ValueError(f"pelvis.{name} は {lo}〜{hi}")
    return bool(q.get("strength",1))


def generate(rig, m, times, fps, scale):
    k = m.get("type")
    if k not in TYPES: raise ValueError(f"動きの種類 {k} はありません。使えるのは {', '.join(TYPES)}")
    bad = set(m) - KEYS[k] - {"type"}
    if "pelvis" in m:
        check_pelvis(m)
    if bad: raise ValueError(f"{k} に知らない項目 {', '.join(sorted(bad))}。使えるのは {', '.join(sorted(KEYS[k]))}")
    return dict(walk=walk, run=walk, turn=turn, idle=idle, jump=jump, spin=spin)[k](rig, m, np.asarray(times, float), fps, scale)
