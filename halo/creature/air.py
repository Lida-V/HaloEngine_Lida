# Copyright (c) 2026 Lida
"""翼が空気から受ける力。翼を細い帯に分け、帯ごとの速さと迎え角から、揚力と抗力を出す（準定常の翼素の計算）。

係数は、羽ばたく平たい翼を油の中で動かした実測（Dickinson, Lehmann & Sane 1999）の式。小さい翼の値なので、大きい鳥や竜では目安。
渦の遅れ・左右の翼や胴との干渉・翼のたわみ・羽根の間を抜ける空気は数えない。
"""
import numpy as np

from .model import G, cross, dot

AIR = 1.225         # 空気の密度 kg/m³（海面、15度）


def coefficients(a):
    """迎え角 rad（0〜π/2）→ 揚力と抗力の係数"""
    d = np.degrees(a)
    return .225+1.58*np.sin(np.radians(2.13*d-7.20)), 1.92-1.55*np.cos(np.radians(2.04*d-9.82))


class Wings:
    """定義の wings。帯の中心・面積・弦の向き（後ろの縁から前の縁へ）・表の向きを、節の座標で持つ"""
    def __init__(s, m):
        s.m, rows = m, []
        for w in m.d.get("wings", ()):
            k = m.i[w["segment"]]
            a, b = (m.place(w["segment"], v) for v in w["span"])
            c0, c1 = w["chord"]
            n = w.get("strips", 6)
            u = (np.arange(n)+.5)/n
            front = np.array(w["front"], float)
            along = (b-a)/np.linalg.norm(b-a)
            front = front-(front@along)*along
            front /= np.linalg.norm(front)
            chord = c0+(c1-c0)*u
            at = a+(b-a)*u[:, None]-front*(chord*(w.get("axis", .25)-.25))[:, None]
            rows += [(k, at[i], chord[i]*np.linalg.norm(b-a)/n, front, along) for i in range(n)]
        s.seg = np.array([r[0] for r in rows], int)
        s.at, s.front, s.along = (np.array([r[i] for r in rows], float).reshape(-1, 3) for i in (1, 3, 4))
        s.area = np.array([r[2] for r in rows], float)

    def __len__(s):
        return len(s.seg)

    def force(s, st, wind=(0, 0, 0), density=AIR):
        """→ 点 (帯,F,3) と、空気が翼へ加える力 (帯,F,3)、迎え角 (帯,F)。st は速度の入った Model.fk の結果"""
        R = st["R"][s.seg]
        r = np.einsum("pfij,pj->pfi", R, s.at)
        p = st["O"][s.seg]+r
        v = st["v"][s.seg]+cross(st["w"][s.seg], r)-np.asarray(wind, float)
        front, along = (np.einsum("pfij,pj->pfi", R, a) for a in (s.front, s.along))
        flat = v-dot(v, along)[..., None]*along             # 翼の長さに沿う流れは、力を生まない
        speed = np.linalg.norm(flat, axis=-1)
        go = flat/np.maximum(speed, 1e-9)[..., None]
        top = cross(front, along)
        a = np.arcsin(np.clip(np.abs(dot(go, top)), 0, 1))
        cl, cd = coefficients(a)
        # 揚力は流れに直角で、翼の面が流れを押し返す側
        side = -np.sign(dot(go, top))[..., None]*top
        up = side-dot(side, go)[..., None]*go
        up /= np.maximum(np.linalg.norm(up, axis=-1), 1e-9)[..., None]
        q = .5*density*s.area[:, None]*speed**2
        return p, (q*cl)[..., None]*up-(q*cd)[..., None]*go, a


class Flight:
    """決まった羽ばたきを1周期くり返したとき、空気の力で体重を支えられるか。体は一定の速さで進むとみなす"""
    def __init__(s, model, flap=None, frames=None):
        g = s.g = dict(model.d["flap"] if flap is None else flap)
        s.m = model
        F = s.F = frames or g.get("frames", 120)
        s.dt = g["period"]/F
        t = 2*np.pi*np.arange(F)/F
        W = 2*np.pi/g["period"]
        q = np.repeat(model.rest()[None], F, 0)
        qd, qdd = np.zeros_like(q), np.zeros_like(q)
        for j, turn in g["joints"].items():
            for d, (mid, amp, phase) in turn.items():
                k, a, u = model.k[j, d], np.radians(amp), t+2*np.pi*phase
                q[:, k] = np.radians(mid)+a*np.sin(u)
                qd[:, k], qdd[:, k] = a*W*np.cos(u), -a*W*W*np.sin(u)
        s.q = q
        s.out = (q < model.low-1e-9) | (q > model.high+1e-9)
        c, w = np.cos(np.radians(g.get("pitch", 0.))), np.sin(np.radians(g.get("pitch", 0.)))
        Q = np.repeat(np.array([[[c, 0, w], [0, 1, 0], [-w, 0, c]]]), F, 0)
        x = np.repeat(model.at[:1], F, 0)
        v = np.repeat([[g.get("speed", 0.), 0, g.get("climb", 0.)]], F, 0).astype(float)
        s.st = model.fk(q, x, Q, qd, qdd, v, np.zeros((F, 3)))
        s.wings = Wings(model)
        s.p, s.air, s.angle = s.wings.force(s.st)
        s.st["push"] = [(int(k), s.p[n], -s.air[n]) for n, k in enumerate(s.wings.seg)]
        # 羽ばたきに要る関節の力。空気の力と、翼を振る勢いの両方
        s.tau, s.f, _ = model.wrench(s.st)
        s.power = (s.tau.T*qd).sum(1)

    def report(s):
        m, W = s.m, s.m.total*G
        all_ = s.air.sum(0)
        mean = all_.mean(0)
        r = lambda v, n=4: np.round(np.asarray(v, float), n).tolist()
        bad = []
        if s.out.any():
            bad.append("可動域の外です："+" ".join(sorted({" ".join(m.dof[j]) for j in np.flatnonzero(s.out.any(0))})))
        if mean[2] < W:
            bad.append(f"平均の揚力が体重の {mean[2]/W*100:.0f}% で、浮き続けられません")
        return dict(ok=not bad, problems=bad, period_s=s.g["period"], area_m2=r(s.wings.area.sum()), lift_share=r(mean[2]/W), thrust_N=r(mean[0], 3), side_N=r(mean[1], 6),
                    lift_range=r([all_[:, 2].min()/W, all_[:, 2].max()/W], 3), angle_deg=r(np.degrees([s.angle.min(), s.angle.max()]), 1),
                    power_W_kg=dict(mean=r(s.power.mean()/m.total, 2), peak=r(np.abs(s.power).max()/m.total, 2)),
                    torque_peak_Nm={" ".join(m.dof[j]): r(v, 3) for j, v in enumerate(np.abs(s.tau).max(1))},
                    basis="準定常の翼素の計算。係数は Dickinson ほか 1999 の平たい翼。渦の遅れと胴との干渉は数えない")
