# Copyright (c) 2026 Lida
"""出来上がった人物の動きに、骨格と代表的な筋を当てはめて、力と筋の無理を調べる。動きは変えない。

節の質量・重心・慣性と、床に着く点は halo.move.body の値を読む（値も計算も変えない）。筋は human.json。
動きの各コマで  床の力 → 関節に要る力 → 筋の分担  の順に解く。筋の力から動きを作る計算ではない。
"""
import json
from pathlib import Path

import numpy as np

from ..move import body as frame_body
from ..move.shape import across
from ..move.tools import acc, diff, log, runs, smooth, spin_rate
from . import spec
from .model import G, NOT, Model
from .solve import UNMEASURED, _r, forces, tendons

DATA = Path(__file__).with_name("human.json")
CORE = ["Pelvis", "Spine", "Chest", "UpperChest", "Neck", "Head"]
LIMB = ["Shoulder", "UpperArm", "Forearm", "Hand", "UpperLeg", "LowerLeg", "Foot", "Toes"]
NEXT = dict(Pelvis="Spine", Spine="Chest", Chest="UpperChest", UpperChest="Neck", Neck="Head", Shoulder="UpperArm", UpperArm="Forearm",
            Forearm="Hand", UpperLeg="LowerLeg", LowerLeg="Foot", Foot="Toes")
JOINT = dict(Spine="腰", Chest="胸", UpperChest="上胸", Neck="首", Head="頭", Shoulder="鎖骨", UpperArm="肩", Forearm="ひじ", Hand="手首",
             UpperLeg="股", LowerLeg="ひざ", Foot="足首", Toes="つま先")
# 自由度の名前と、左半身での軸（親の節に付いた向き）。右半身は、同じ符号で左右対称に動く向き
TRUNK = {"前へ": (0, 1, 0), "右へ": (1, 0, 0), "左へひねる": (0, 0, 1)}
FREE = {"UpperLeg": {"後ろ": (0, 1, 0), "開く": (1, 0, 0), "ひねる": (0, 0, 1)}, "UpperArm": {"上げる": (1, 0, 0), "ひねる": (0, 1, 0), "後ろ": (0, 0, 1)},
        "Foot": {"つま先を下げる": (0, 1, 0), "傾き": (1, 0, 0), "ひねる": (0, 0, 1)}, "LowerLeg": {"曲げ": (0, 1, 0)}, "Forearm": {"曲げ": (0, 0, -1)}}
HINGE = ("LowerLeg", "Forearm")
HARD, SLOW = 1., .05          # 上限を超えたとみなす割合と、続いた秒数（body.HOLD と同じ考え）
LONG = .10                    # 床が受け持てない力。体重に対する割合


def sided(names):
    return [n for n in CORE if n in names]+[f"{n}.{s}" for s in "LR" for n in LIMB if n in names]


def joint(bone):
    b, _, s = bone.partition(".")
    return JOINT[b]+("."+s if s else "")


def define(b):
    """body.Body → 身体の定義（spec の書式）。体格と体重に合わせる。"""
    raw = json.loads(DATA.read_text("utf8"))
    rig, k, sh = b.rig, b.k, b.sh
    H = lambda n: rig.H[rig.i[n]]*k
    tall = sh.top*k
    order = [n for n in sided(CORE+LIMB) if n in rig.i]
    solid = {n: j for j, (n, *_) in enumerate(frame_body.SEG)}
    segments, joints = [], []
    for n in order:
        base, _, s = n.partition(".")
        after = NEXT.get(base)
        after = after and (after+"."+s if s else after)
        way = H(after)-H(n) if after in rig.i else (np.array([sh.head[0], 0, sh.top])*k-H(n) if base == "Head" else (rig.T[rig.i[n]]-rig.H[rig.i[n]])*k)
        long = float(np.linalg.norm(way))
        row = dict(id=n, length=long, dir=way.tolist(), mass=0., com=0., inertia=[0., 0.])
        if n in solid:      # 質量のある節。無い節（首・手など）は、隣の節の質量に入っている
            j = solid[n]
            u = b.c0[j]/np.linalg.norm(b.c0[j])
            axial = float(u@b.J[j]@u)
            row.update(mass=float(b.m[j]), com=(b.c0[j]*k).tolist(), inertia=[axial, float((np.trace(b.J[j])-axial)/2)])
        segments.append(row)
        if n == "Pelvis":
            continue
        up = rig.names[rig.p[rig.i[n]]]
        while up not in order:      # 補助の骨をとばす
            up = rig.names[rig.p[rig.i[up]]]
        side = -1 if s == "R" else 1
        axes = TRUNK if base in CORE else FREE.get(base, {})
        joints.append(dict(id=joint(n), parent=up, child=n, at=(H(n)-H(up)).tolist(),
            dof=[dict(id=d, axis=[a[0]*side, a[1], a[2]*side], range=[-180, 180]) for d, a in axes.items()]))
    supports = []
    for s in "LR":
        y = lambda x: across(sh, s, x)
        flat = [[x, y(x)+w, -sh.ankle] for x in (sh.heel, sh.ball) for w in (sh.half, -sh.half)]
        toe = [[sh.tip-sh.ball, w, 0] for w in (sh.half, -sh.half)]
        for name, seg, pts in ((f"足裏.{s}", f"Foot.{s}", flat), (f"つま先.{s}", f"Toes.{s}", toe), (f"ひざ.{s}", f"LowerLeg.{s}", [[0, 0, 0]])):
            supports.append(dict(id=name, segment=seg, kind="other" if "ひざ" in name else "foot", points=(np.array(pts)*k).tolist(), friction=.9))
    muscles = []
    grow = (b.mass/raw["reference_kg"])**(2/3)
    for m in raw["muscles"]:
        for s in "LR":
            side = 1 if s == "L" else -1
            path = []
            for p in m["path"]:
                if isinstance(p, dict):
                    (j, arms), = p.items()
                    mid = j in ("腰", "胸", "上胸")
                    for d, arm in arms.items():     # 体の中央の関節では、右の筋の左右・ひねりは逆へ引く
                        path.append(dict(joint=j if mid else f"{j}.{s}", dof=d, arm=arm*tall*(side if mid and d != "前へ" else 1)))
                    continue
                on, near, along, off = p
                on, near = (n if n in CORE else f"{n}.{s}" for n in (on, near))
                way = np.array(next(x["dir"] for x in segments if x["id"] == near))
                path.append(dict(segment=on, at=(H(near)-H(on)+way*along+np.array(off)*[1, side, 1]*tall).tolist()))
            row = dict(id=f"{m['id']}.{s}", path=path, max_force=m["force"]*grow)
            if "fiber" in m:
                row.update(fiber=m["fiber"]*tall/raw["reference_m"], rest_length=1.)       # rest_length は下で測る
            muscles.append(row)
    d = dict(schema=1, name="人物", basis=raw["basis"], root=dict(segment="Pelvis", at=H("Pelvis").tolist()), segments=segments, joints=joints, supports=supports, muscles=muscles)
    d = spec.validate(d)
    L = Model(d).cords(Model(d).fk(np.zeros((1, sum(len(j["dof"]) for j in joints))), H("Pelvis")[None]))[0][:, 0]
    for m, v in zip(d["muscles"], L):       # 長さは、休止姿勢（T字）との比で見る
        m["rest_length"] = float(v)
    return d


class Fit:
    """体に筋を付けたもの。1つの体で1回作り、何本の動きにも使う。"""
    def __init__(s, rig, scale, mass=None, hill=False):
        """hill: 筋の長さと縮む速さで、出せる力が変わる分を数える"""
        s.body = frame_body.Body(rig, scale, mass)
        d = define(s.body)
        if not hill:
            for m in d["muscles"]:
                m.pop("fiber", None)
        s.hill = hill
        s.m = Model(d)
        s.rig, s.k = rig, scale
        s.pick = [rig.i[n] for n in s.m.names]
        s.hard, s.long = HARD, LONG     # 注意にする境目。直すときは、少し内側へ寄せて使うことがある
        s.spare = .06*s.body.mass       # 筋の少ない向きへ許す残り Nm
        ways = {(v["joint"], v["dof"]) for m in s.m.muscles for v in m["path"] if "joint" in v}
        ways |= {d for d in s.m.dof if d[0].startswith("肩")}
        s.cover = np.array([d in ways for d in s.m.dof])     # 筋を付けた向き

    def state(s, D, P, dt):
        """骨格の回転 D・位置 P（骨格の単位）→ 節の状態。回転を関節の角度へ直さず、そのまま使う。"""
        m = s.m
        R, O = D[s.pick], P[s.pick]*s.k
        F = O.shape[1]
        com = O+np.einsum("sfij,sj->sfi", R, m.com)
        I = R@m.J[:, None]@np.swapaxes(R, -1, -2)
        heavy = m.mass > 0
        a, dH = np.zeros_like(O), np.zeros_like(O)
        for k in np.flatnonzero(heavy):
            a[k] = acc(com[k], dt)
            dH[k] = diff(np.einsum("fij,fj->fi", I[k], spin_rate(R[k], dt)), dt)
        A, C, q = np.empty((m.nq, F, 3)), np.empty((m.nq, F, 3)), np.empty((m.nq, F))
        back = np.zeros(F)
        for k, n in enumerate(m.names):
            if not m.of[k]:
                continue
            p = m.p[k]
            C[m.of[k]] = O[k]
            nominal = np.einsum("fij,dj->dfi", R[p], m.axes[m.of[k]])
            if n.split(".")[0] in HINGE:
                # ひじ・ひざは、前後の骨の向きから軸と曲げを測る。骨のねじれの決まりに左右されない
                u, v = R[p]@(m.tip[p]/m.length[p]), R[k]@(m.tip[k]/m.length[k])
                c = np.cross(u, v)
                sign = np.where((c*nominal[0]).sum(1) < 0, -1., 1.) if n.startswith("LowerLeg") else 1.
                h = c*np.reshape(sign, (-1, 1))+.03*nominal[0]
                A[m.of[k][0]] = h/np.linalg.norm(h, axis=1)[:, None]
                size = np.linalg.norm(c, axis=1)
                q[m.of[k][0]] = np.arctan2(size, (u*v).sum(1))*sign
                if n.startswith("LowerLeg"):
                    back = np.minimum(back, q[m.of[k][0]])
            else:
                A[m.of[k]] = nominal
                q[m.of[k]] = np.einsum("fi,di->df", log(np.swapaxes(R[p], -1, -2)@R[k]), m.axes[m.of[k]])
        bend0 = getattr(s, "bend0", None)
        if bend0 is None:                   # 巻き付く腱の長さは、休止の曲がりからの差で測る
            s.bend0 = np.zeros(m.nq)
            if F != 1 or np.abs(R-np.eye(3)).max() > 0:
                rest = s.state(np.tile(np.eye(3), (len(s.rig.names), 1, 1, 1)), s.rig.H[:, None], dt)
                s.bend0 = rest["bend"][:, 0]
            bend0 = s.bend0
        return dict(q=q-bend0[:, None], bend=q, R=R, O=O, A=A, C=C, com=com, acc=a, dH=dH, knee_back=np.rad2deg(back))

    def solve(s, D, P, touch, dt, grip=None):
        """1カット分。touch は {"L": (F,), "R": (F,)} の接地。"""
        st = s.state(D, P, dt)
        if grip is not None:
            st["payload"] = (s.m.i["Hand."+grip.side], grip.point, grip.force)
        F = st["O"].shape[1]
        _, on = frame_body.support(s.body, dict(D=D, P=P, dt=dt), {k: np.asarray(v, bool) for k, v in touch.items()})
        # body の並び（足ごとに かかと2・母趾球2・つま先2、最後に左右のひざ）を、支持の点の並びへ
        r = forces(s.m, st, on[:, [0, 1, 2, 3, 4, 5, 12, 6, 7, 8, 9, 10, 11, 13]], dt)
        r["raw"] = r["tau"]
        r["tau"] = smooth(r["tau"].T, .012/dt).T
        c = tendons(s.m, st, r, s.spare, dt if s.hill else None)
        c["use"] = c["force"]/c["able"]
        c["held"] = np.stack([frame_body.held(v, dt, SLOW) for v in c["use"]])
        return st, r, c

    def capacity(s, c, r, k):
        """k コマ目に、筋の上限までで出せる力（自由度ごと Nm）。要る力と同じ向きの筋だけを足す。"""
        a = c["arm"][:, :, k]*c["limit"][:, None]
        return np.where(r["tau"][:, k] >= 0, np.maximum(a, 0).sum(0), np.maximum(-a, 0).sum(0))

    def report(s, st, r, c, dt, first=0):
        """1カットの結果。コマは映像の通し番号。"""
        m, F = s.m, st["O"].shape[1]
        weight = m.total*G
        air = ~r["on"].any(1)
        gap = np.hypot(r["short_N"], r["short_Nm"]/(s.body.sh.top*s.k/2))/weight
        ends = np.ones(F, bool)
        if F > 4:                   # 両端は加速度を隣から写した値なので、合否に使わない
            ends[[0, 1, -1, -2]] = False
        cover = c["covered"]
        left = np.abs(np.where(cover[:, None], c["rest"], 0))
        rows = []

        def span(mask, kind, name, value, unit, note):
            for a, b in runs(mask & ends):
                if (b-a)*dt >= SLOW-1e-9 or kind == "ひざの逆曲がり":
                    k = a+int(np.argmax(value[a:b]))
                    rows.append(dict(kind=kind, where=name, first=int(first+a), last=int(first+b-1), worst=int(first+k), time_s=_r((first+k)*dt, 3), value=_r(value[k], 3), unit=unit, note=note))

        for n, v in enumerate(m.muscles):
            span(c["held"][n] > s.hard, "筋の上限", v["id"], c["held"][n], "上限に対する割合", "この体格の見込みより強い力が要る")
        for j in np.flatnonzero(cover):
            need = left[j]/m.total
            span(need > .5, "筋で出せない力", " ".join(m.dof[j]), need, "Nm/kg", "付けた筋では受けきれない。関節の骨・靭帯か、付けていない筋が受ける分")
        span((gap > s.long) & ~air, "床で支えきれない", "全身", gap, "体重に対する割合", "床が押す力だけでは、この動きにならない")
        span((gap > s.long) & air, "空中の動き", "全身", gap, "体重に対する割合", "どこも着いていないのに、落ち方・回り方が変わっている")
        span(st["knee_back"] < -5, "ひざの逆曲がり", "ひざ", -st["knee_back"], "度", "ひざが前へ折れている")
        rows.sort(key=lambda v: v["worst"])
        use = c["held"][:, ends] if ends.any() else c["held"]
        at = np.flatnonzero(ends)[use.argmax(1)] if ends.any() else use.argmax(1)
        stretch = c["length"]/np.array([v["rest_length"] for v in m.muscles])[:, None]
        load = {v["id"]: r["load"][m.touch_of == k].sum(0)[:, 2]/weight for k, v in enumerate(m.supports)}
        return dict(first=first, count=F, air_frames=int(air.sum()), notices=rows,
            muscles={v["id"]: dict(peak=_r(use[n].max(), 3), frame=int(first+at[n]), force_N=_r(c["force"][n, at[n]], 1), length=_r([stretch[n].min(), stretch[n].max()], 3)) for n, v in enumerate(m.muscles)},
            joints={" ".join(m.dof[j]): dict(peak_Nm_kg=_r(np.abs(r["tau"][j, ends]).max()/m.total, 3), left_Nm_kg=_r(left[j, ends].max()/m.total, 3) if cover[j] else NOT) for j in range(m.nq)} if ends.any() else NOT,
            bone_peak=dict((joint(m.names[k]), _r(np.linalg.norm(c["bone"][k][ends], axis=1).max()/weight, 2)) for k in range(1, len(m.names)) if m.of[k]) if ends.any() else NOT,
            load_peak={k: _r(v.max(), 3) for k, v in load.items()},
            unheld_peak=dict(ground=_r(gap[ends & ~air].max(), 3) if (ends & ~air).any() else NOT, air=_r(gap[ends & air].max(), 3) if (ends & air).any() else NOT))


def analyze(stage, plan, mass=None, hill=False):
    """Stage.plan の最終姿勢を読む。カットをまたぐ差分は取らない。戻り値 (結果, Fit, カットごとの計算)"""
    from .. import film
    if stage.base is None:
        raise ValueError("人物のある場面が必要です")
    fit = Fit(stage.rig, stage.scale, mass, hill)
    clock, dt = film.clock(plan.shots, plan.fps), 1/plan.fps
    shots, raw = [], []
    grip = None
    if "grasp" in (getattr(plan,"report",None) or {}) and hasattr(stage,"instruction"):
        from ..move.payload import from_plan
        grip = from_plan(stage,plan)
    elif getattr(plan, "payload", None) is not None:        # 剣など、手に付いた物の重さ
        grip = plan.payload
    for a, n in film.shot_frames(plan.shots, plan.fps):
        a, n = int(a), int(n)
        at = np.clip(np.rint(clock[a:a+n]).astype(int), a, a+n-1)
        x = fit.solve(plan.D[:, a:a+n], plan.P[:, a:a+n], {s: np.asarray(plan.touch[s], bool)[at] for s in "LR"}, dt,
                      grip.section(slice(a,a+n)) if grip is not None else None)
        raw.append((a, *x))
        shots.append(fit.report(*x, dt, a))
    props = [k for k, v in enumerate(getattr(plan, "props", None) or []) if v]
    tall = fit.body.sh.top*fit.k
    build = fit.m.total/tall**2
    miss = {k: f"{NOT}（{v}）" for k, v in UNMEASURED.items() if k not in ("aero_N",)}
    miss.update(props=f"{NOT}（手に持った物の重さ）", hands=f"{NOT}（手や腰を床・物に着いた力）", neck=f"{NOT}（首・手首・指・足指の筋）", range=f"{NOT}（股・肩・胴の可動域の判定）")
    extra = {}
    if grip is not None:
        extra["payload"] = dict(side=grip.side,mass_kg=grip.mass,frames=int(grip.attached.sum()),
                                model="握り中心の質点。握ってから置くまでの並進と重力",
                                peak_N=float(np.linalg.norm(grip.force,axis=1).max()))
        miss["props"] = f"{NOT}（握り中心からの重心のずれ、回転慣性、他の小物、机との荷重分担）"
        miss["hands"] = f"{NOT}（指ごとの把持力、手や腰での体の支持）"
        miss["joint_muscles"] = sorted({joint(name) for k,name in enumerate(fit.m.names)
                                        if k and not fit.m.of[k]} | {"指"} |
                                       {" ".join(fit.m.dof[j]) for _,_,_,c in raw
                                        for j in np.flatnonzero(~c["covered"])})
        for (a,st,_,_),shot in zip(raw,shots):
            sl = slice(a,a+shot["count"])
            g = grip.section(sl)
            moments = {joint(name):np.cross(g.point-st["O"][fit.m.i[name]],g.force)
                       for name in (b+"."+g.side for b in ("Hand","Forearm","UpperArm"))}
            shot["payload"] = [dict(attached=bool(active),point_m=g.point[i].tolist(),
                force_N=g.force[i].tolist(),moment_Nm={k:v[i].tolist() for k,v in moments.items()})
                for i,active in enumerate(g.attached)]
    source = json.loads(DATA.read_text("utf8"))["source"]
    notes = sum(len(v["notices"]) for v in shots)
    return dict(ok=notes == 0, name="人物", basis=fit.m.d["basis"], source=source, mass_kg=_r(fit.m.total, 2), height_m=_r(tall, 3),
                mass_note=f"体重÷身長² が {build:.1f}。服や靴まで体積に数えた可能性があります。--mass-kg で指定してください" if mass is None and not 16 <= build <= 28 else None, fps=plan.fps,
                muscles=len(fit.m.muscles), notices=notes, shots=shots, prop_shots=props, not_measured=miss, **extra), fit, raw
