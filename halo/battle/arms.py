# Copyright (c) 2026 Lida
"""柄を両手で握る計算の速い版。move/sword.hold と1ビットも変わらない答えを返す（試験 tests/eng_match_fast.py）。

戦闘の間合い合わせは、この計算を1場面で100回以上くり返す。次の無駄を省く：
- 手と前腕が体に入っていなければ、握り直しても同じ答えになるので、そこで終わる
- くり返しの途中で使わない、腕の回転を求めない
- 動きの間で変わらない値を、毎回求めない
- 指の姿勢が決まる前は、指の骨を計算しない（Lean）
move/sword.py を直したら、こちらも同じに直す。
"""
import numpy as np
from scipy.ndimage import maximum_filter1d

from ..core.rig import Rig
from ..move.clips import Q
from ..move.shape import of
from ..move.sword import hand
from ..move.tools import Z, mv, slerp, smooth


def dot(a, b):
    return a[:, 0]*b[:, 0]+a[:, 1]*b[:, 1]+a[:, 2]*b[:, 2]


def unit(v):
    return v/(np.sqrt(dot(v, v))+1e-12)[:, None]


def cross(a, b):
    out = np.empty(np.broadcast_shapes(a.shape, b.shape))
    out[:, 0] = a[:, 1]*b[:, 2]-a[:, 2]*b[:, 1]
    out[:, 1] = a[:, 2]*b[:, 0]-a[:, 0]*b[:, 2]
    out[:, 2] = a[:, 0]*b[:, 1]-a[:, 1]*b[:, 0]
    return out


def frame(d, h, ready=False):
    """tools.frame と同じ枠。ready: d はもう長さをそろえてある"""
    d = d if ready else unit(d)
    h = unit(h-dot(h, d)[:, None]*d)
    out = np.empty((len(h), 3, 3))
    out[:, :, 0], out[:, :, 1], out[:, :, 2] = d, h, cross(d, h)
    return out


class Arm:
    """片腕の、動きの間で変わらない値"""
    def __init__(s, rig, sd):
        U, Fo, Ha = (rig.H[rig.i[f"{n}.{sd}"]] for n in ("UpperArm", "Forearm", "Hand"))
        s.a0, s.b0 = Fo-U, Ha-Fo
        s.l1, s.l2 = np.linalg.norm(s.a0), np.linalg.norm(s.b0)
        r = (-Z*(1 if sd == "L" else -1))[None]
        s.up, s.fore = frame(s.a0[None], r)[0].T, frame(s.b0[None], r)[0].T

    def bend(s, A, W, pole):
        """手首を W へ。肘は pole の側へ → (肘 K, 手首 E)"""
        v = W-A
        L = np.sqrt(dot(v, v))
        c = np.clip(L, .06, (s.l1+s.l2)*.998)
        e = v/L[:, None]
        q = smooth(unit(pole-dot(pole, e)[:, None]*e), 2.)
        q = unit(q-dot(q, e)[:, None]*e)
        x = (s.l1**2-s.l2**2+c**2)/(2*c)
        return A+e*x[:, None]+q*np.sqrt(np.maximum(s.l1**2-x**2, 0))[:, None], A+e*c[:, None]

    def turn(s, A, K, E):
        """上腕と前腕の回転"""
        h = cross(K-A, E-K)
        return frame(K-A, h)@s.up, frame(E-K, h)@s.fore


def push_out(cap, pts, r, dt, fwd):
    """move/sword.push_out と同じ。cap は of(rig).caps()"""
    go = np.zeros_like(pts[0])
    rows = []
    for n, p, q, rr in cap:
        ab = q-p
        a1 = unit(ab)
        rows.append((p, ab, np.maximum(dot(ab, ab), 1e-9), unit(fwd-dot(fwd, a1)[:, None]*a1)*(n != "Head"), rr))
    for _ in range(5):
        push, deep = np.zeros_like(go), np.zeros(len(go))
        for p, ab, long, g0, rr in rows:
            for x in pts:
                x = x+go
                u = np.clip(dot(x-p, ab)/long, 0, 1)
                v = x-p-ab*u[:, None]
                c = (rr+r)**2-dot(v, v)
                if not (c > 0).any():                                    # どのコマでも触れていない
                    continue
                g = unit(g0+v/(rr+r)*.5)
                b = dot(v, g)
                d = np.where(c > 0, -b+np.sqrt(np.maximum(b*b+c, 0)), 0)
                m = d > deep
                push[m] = (g*d[:, None])[m]
                deep = np.maximum(deep, d)
        if deep.max() < .002:
            break
        go = go+unit(smooth(push, .05/dt)+1e-9*fwd)*smooth(maximum_filter1d(np.maximum(deep, 0), 2*int(.06/dt)+1), .05/dt)[:, None]
    return go


def hold(rig, G, pel, sw, pick, dt):
    """G の両腕を、柄を握る形に解き直す。引数と戻り値は move/sword.hold と同じ"""
    D, P = rig.fk(G, pel)
    C = D[rig.i["UpperChest"]]
    toC = lambda v: mv(C, np.asarray(v, float)@Q.T)
    H = lambda n, s: rig.H[rig.i[f"{n}.{s}"]]
    ln = np.mean([np.linalg.norm(H("Forearm", s)-H("UpperArm", s))+np.linalg.norm(H("Hand", s)-H("Forearm", s)) for s in "LR"])
    k = ln/sw.get("ref_arm", .419)
    sh = {s: P[rig.i[f"UpperArm.{s}"]] for s in "LR"}
    mid = P[rig.i["UpperChest"]]+mv(C, (H("UpperArm", "L")+H("UpperArm", "R"))/2-rig.H[rig.i["UpperChest"]])
    gp = mid+toC((pick(sw["grip"])-np.array(sw.get("ref_mid", [0, .03, -.016])))*k)
    bl = unit(toC(pick(sw["blade"])))
    cap = of(rig).caps(D, P, rig)
    thick = of(rig).limb["Hand"]
    gp = gp+push_out(cap, [gp, gp-bl*sw.get("back", .085)*k], 2*thick, dt, C[:, :, 0])
    two = np.clip(pick(np.asarray(sw["two"], float)[:, None])[:, 0], 0, 1)
    down = toC([0, -.15, 0])
    geo, arm = {s: hand(rig, s) for s in "LR"}, {s: Arm(rig, s) for s in "LR"}
    poles = {s: toC([.7*(1 if s == "L" else -1), -.6, -.4]) for s in "LR"}
    bl1 = unit(bl)

    def grab(sd, point):
        g, a, A, pole = geo[sd], arm[sd], sh[sd], poles[sd]
        f = unit(point-A)+down
        f = unit(f-dot(f, bl)[:, None]*bl)
        lean = np.full(len(f), np.radians(18))
        side = np.broadcast_to(g["f"], f.shape)
        for _ in range(10):
            ax = g["th"]*np.cos(lean)[:, None]+g["f"]*np.sin(lean)[:, None]
            R = frame(bl1, f, True)@np.swapaxes(frame(ax, side), 1, 2)
            K, E = a.bend(A, point-mv(R, g["off"]), pole)
            fo = unit(E-K)
            on = dot(fo, bl)
            phi = np.degrees(np.arccos(np.clip(on, -1, 1)))
            lean = .5*lean+.5*np.radians(np.clip(90-phi, 8, 52))
            c = fo-on[:, None]*bl
            ok = np.sqrt(dot(c, c)) > .2
            f = np.where(ok[:, None], unit(f+unit(c)), f)
            f = smooth(f, 1.5)
            f = unit(f-dot(f, bl)[:, None]*bl)
            lean = smooth(lean, 1.5)
        return R, E, K

    back = sw.get("back", .085)*k
    w = two[:, None]
    tip = {x: (rig.T[rig.i[f"Hand.{x}"]]-rig.H[rig.i[f"Hand.{x}"]])*1.3 for x in "LR"}
    mine = lambda x: x*w+gp*(1-w)
    for turn in range(6):   # 握った手と前腕が体へ入るなら、入った分だけ柄を外へ出して握り直す
        R, E, K1 = grab("R", gp)
        real = E+mv(R, geo["R"]["off"])
        hold_ = real-bl*back
        R2, E2, K2 = grab("L", hold_)
        if two.min() < .999:   # 片手になる間は、素材の左腕へ戻す
            R2 = slerp(G["Hand.L"], R2, two)
            K2, E2 = arm["L"].bend(sh["L"], P[rig.i["Hand.L"]]*(1-w)+(hold_-mv(R2, geo["L"]["off"]))*w, poles["L"])
        if turn < 5:
            go = push_out(cap, [E, E+mv(R, tip["R"]), E*.7+K1*.3, mine(E2), mine(E2+mv(R2, tip["L"])), mine(E2*.7+K2*.3)], 1.15*thick, dt, C[:, :, 0])
            if not go.any():                                             # 動かさないなら、この後の握り直しも同じ答え
                break
            gp = gp+go
    G["UpperArm.R"], G["Forearm.R"] = arm["R"].turn(sh["R"], K1, E)
    G["UpperArm.L"], G["Forearm.L"] = arm["L"].turn(sh["L"], K2, E2)
    G["Hand.R"], G["Hand.L"] = R, R2
    a, b = E2+mv(R2, geo["L"]["off"])-hold_, real-gp
    gap = np.sqrt(dot(a, a))[two > .99]
    return dict(pos=real, blade=bl, side=mv(R, geo["R"]["f"])), round(float(max(np.sqrt(dot(b, b)).max(), gap.max(initial=0)))*100, 1)


FINGERS = ("Thumb", "Index", "Middle", "Ring", "Little")


class Lean(Rig):
    """動きを決める骨だけの骨格。指の姿勢が決まる前は、指の計算を省く（D・P の指の所は NaN。使うとすぐ分かる）。ほかの骨は Rig と同じ答え"""
    def fk(s, G, pelvis):
        # 補助の骨があるときは、元の計算に任せる
        if any(n.startswith(FINGERS) for n in G) or any(n.startswith(("KneeBend.", "ElbowBend.")) for n in s.names):
            return super().fk(G, pelvis)
        F, nb = len(pelvis), len(s.names)
        D, P = np.full((nb, F, 3, 3), np.nan), np.full((nb, F, 3), np.nan)
        s._forward(G, pelvis, [k for k, n in enumerate(s.names) if not n.startswith(FINGERS)], D, P)
        return D, P
