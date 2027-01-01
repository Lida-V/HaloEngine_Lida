# Copyright (c) 2026 Lida
"""日常動作の検査。座面との接触、支えの切り替えと荷重、足の滑り、手と物、視線の先行をコマごとに測る。"""
import numpy as np

from .. import film
from ..core import worn
from ..core.coords import m_to_mm, world_to_skel
from ..move import audit, body, daily
from ..move.tools import *
from ..world.sole_fit import sole
from . import grips, cloth, route

SEAT = -14., 6.          # 座っている間の、お尻の下の面と座面の差 mm。負は、体の重さで沈む分【仮】
SLIDE = 3.               # 着いた足の水平のずれ mm/コマ
PUSH = 8., .09            # 歩きの蹴り出し（足が離れる前の秒）でつま先を軸に足を起こす間は、この mm/コマ まで。歩きの計算の近似で約6 mm出る
OUT = 5.                 # 体を支える点が、足・座面・手から外れてよい量 mm【仮】
LOOK = .5                # 目が手より先に動き出す最小の秒（Land ほか 1999）
HOLD = 1.5               # 持っている間の、手と物のずれ mm


FINGER = {f"{n}{i}" for n in ("Thumb", "Index", "Middle", "Ring", "Little") for i in (1, 2, 3)}
CLASH = 3.               # 2人の手の面が重なってよい深さ、持った物が体へ入ってよい深さ mm。布と肌が軽く押される分【仮】
INTO = 4.                # 腕・脚が家具へ入ってよい深さ mm【仮】


def report(p):
    """体の解に付く、座面・手の支えの記録。カットをまたいで全コマにつなぐ"""
    rows = [q["daily"] for q in p.report["shots"]]
    return {k: np.concatenate([np.asarray(q[k]) for q in rows]) for k in ("座面の効き", "背の効き")} | {
        "手の点": {s: np.concatenate([np.asarray(q["手の点"][s]).reshape(-1, 4) for q in rows]) for s in "LR"}}


def support(s, p, r, name):
    """仕上がった姿勢と、手に掛かる物の重さから、足・座面・手の荷重をもう一度分ける"""
    rig, k, dt = s.rig, s.scale, 1/p.fps
    m = body.Body(rig, k)
    z = rig.i["Pelvis"]
    st = m.state(dict(zip(rig.names, p.D)), p.P[z]-rig.H[z], dt)
    pts, on = body.support(m, st, p.touch)
    on[:, 12:] = False
    info = report(p)
    held = {sd: (v[:, :3]/k, v[:, 3]) for sd, v in info["手の点"].items() if v[:, 3].any()}
    extra = None
    if hasattr(p, "grip"):
        x = p.grip["道"][:, 1:4]
        e = p.report["grasp"]["events"]
        f = np.arange(p.F)
        # 2人で持つ間は、渡す側から受け取る側へ重さが移る
        share = ss5(e["触れる"], e["握る"], f)*(1-ss5(e["置く"]-.4*p.fps, e["置く"], f)) if name == "主役" else ss5(e["握る"], e["持ち上げる"], f)
        c = np.asarray(p.grip["指示"]["握り中心m"])*s.tool["scale"]
        force = p.grip["指示"]["質量kg"]*(acc(smooth(x, .04*p.fps), dt)+G9*Z)*share[:, None]
        extra = world_to_skel(force), world_to_skel(x+c-p.root[:, :3, 3])
    load, N, center, left = daily.share(m, st, pts, on, info["座面の効き"], daily.seat_points(r.m, k, np.arange(p.F)*dt) if name == "主役" else np.zeros((0, 2)), held, dt, extra,
                                      daily.behind(info["背の効き"], r.m) if info["背の効き"].any() else None)
    out = np.nan_to_num(left)*1000
    out[:2] = out[2]
    out[-2:] = out[-3]
    W = m.mass*G9
    return dict(荷重N={n: v.round(1).tolist() for n, v in load.items()}, 体重N=round(W, 1), 外れmm=out.round(2).tolist(),
                支え=["・".join(n for n in load if load[n][f] > .02*W) for f in range(p.F)])


def longer(p, sup):
    """2コマ以上続く、支えの外れ mm。触れた瞬間の1コマは、間引いた後の速度の差分が大きく出るので除く。
    歩行の支えは、体の解が細かい刻みで検査するので 0 とする"""
    v = np.minimum(sup["外れmm"][:-1], sup["外れmm"][1:])
    walk = np.concatenate([q["daily"]["歩き"] for q in p.report["shots"]])[:-1]
    return np.where(walk, 0, v)


def switches(names, fps):
    """支えの切り替わり [{秒, 支え}]。1〜2コマのちらつきは前の支えへ含める"""
    out = []
    for f, n in enumerate(names):
        if not out or n != out[-1]["支え"]:
            out.append(dict(コマ=f, 支え=n))
    keep = []
    for a, b in zip(out, out[1:]+[dict(コマ=len(names))]):
        if keep and b["コマ"]-a["コマ"] < 3:
            continue
        if not keep or keep[-1]["支え"] != a["支え"]:
            keep.append(dict(秒=round(a["コマ"]/fps, 3), コマ=a["コマ"], 支え=a["支え"]))
    return keep


def solids(s):
    """家具を、つながった部分ごとの凸な立体にする [(物, 面の外向き, 位置, 低, 高)]。凸でない部分は数えない"""
    if getattr(s, "_daily_solid", None) is None:
        from scipy.sparse import coo_matrix
        from scipy.sparse.csgraph import connected_components
        out, parts = [], route.meshes(s)
        for o in s.world.objects:
            if o is s.tool or o["type"] != "asset":
                continue
            for name, a, b in o["spans"]:
                q = parts[name]
                tri = q.T[((q.T >= a) & (q.T < b)).all(1)]-a
                _, same = np.unique(q.V[a:b].round(5), axis=0, return_inverse=True)
                same = np.ravel(same)
                t = same[tri]
                n = same.max()+1
                g = coo_matrix((np.ones(3*len(t)), (t[:, [0, 1, 2]].ravel(), t[:, [1, 2, 0]].ravel())), (n, n))
                _, label = connected_components(g, directed=False)
                for c in range(label.max()+1):
                    w = tri[label[t[:, 0]] == c]
                    if len(w) < 4:
                        continue
                    v = q.V[a:b][w]
                    normal = np.cross(v[:, 1]-v[:, 0], v[:, 2]-v[:, 0])
                    keep = np.linalg.norm(normal, axis=1) > 1e-10
                    normal = unit(normal[keep])
                    at = (normal*v[keep, 0]).sum(1)
                    pts = v.reshape(-1, 3)
                    if ((normal*pts.mean(0)).sum(1) > at).all():
                        normal, at = -normal, -at
                    if (pts@normal.T-at).max() < 5e-4:
                        out.append((o["key"], normal, at, pts.min(0), pts.max(0)))
        s._daily_solid = out
    return s._daily_solid


def furniture(s, p, side=None, step=2, some=None):
    """腕・手・脚の面が家具へ入った深さ mm。{骨の名前: {深さmm, 秒, 物}}。some: 調べるコマ（省けば全部）"""
    rig = s.rig
    names = [n+"."+sd for sd in "LR" for n in ("Forearm", "Hand", "LowerLeg", "Foot")]
    if getattr(s, "_daily_limb", None) is None:
        s._daily_limb = []
        for part in s.base.parts.values():
            if not len(part.T) or not part.W:
                continue
            sf = audit.Surface(part, rig, s.scale)
            if sf.weights is None or not len(sf.used):
                continue
            groups = {}
            w = sf.weights.tocsc()
            for n in names:
                ids = [i for i, v in enumerate(rig.names) if v == n or n.startswith("Hand") and v.endswith(n[-2:]) and v[:-3] in FINGER]
                full = np.asarray(w[:, ids].sum(1)).ravel() > .6
                pick = np.intersect1d(np.flatnonzero(full & ~sf.unbound), sf.used)
                if len(pick):
                    groups[n] = pick
            if groups:
                s._daily_limb.append((sf, groups))
    worst = {}
    for f, (M, w) in frames(s, p, range(0, p.F, step) if some is None else some):
        for sf, groups in s._daily_limb:
            v = sf.vertices(M, w)
            for n, ids in groups.items():
                x = v[ids]
                lo, hi = x.min(0), x.max(0)
                for key, normal, at, a, b in solids(s):
                    if (lo > b).any() or (hi < a).any():
                        continue
                    deep = float((at-x@normal.T).min(1).max())*1000
                    if deep > worst.get(n, dict(深さmm=.5))["深さmm"]:
                        worst[n] = dict(深さmm=round(deep, 1), 秒=round(f/p.fps, 3), 物=key, 部品=sf.part.name)
    return worst


def frames(s, p, some):
    drive = {n: np.broadcast_to(np.ravel(v), (p.F,)) for n, v in s.base.drive(p.D).items()}
    shot = [q for q, (_, n) in zip(p.shots, film.shot_frames(p.shots, p.fps)) for _ in range(n)]
    for f in some:
        yield f, audit.frame_data(s, p, shot[f], f, drive)


def grip(s, p, full=False):
    """物の面と手の接触。物は手と一緒に回るので、物の向きに合わせて測る"""
    q, e = p.grip, p.report["grasp"]["events"]
    k = s.tool["scale"]
    c = np.asarray(q["指示"]["握り中心m"])*k
    f = np.arange(p.F)
    held = (f >= e["握る"]) & (f <= e["置く"])
    track = q["道"][held]
    hold = q.get("持ち方")
    if hold is not None:
        some = list(frames(s, p, f[held]))
        got = []
        for sd in hold.hands:
            hand, _ = s.grip(sd, hold)
            v = np.array([hand.vertices(M, w) for _, (M, w) in some])
            if hold.kind == "円筒":
                got.append(hand.measure(v, track[:, 1:4]+deg(Z, track[:, 4])@hold.hands[sd]["at"], np.ones(len(v), bool), hold.thing.radius, hold.thing.h, axes=deg(Z, track[:, 4])))
            else:
                got.append(grips.measure(hand, hold, v, track))
        out = max(got, key=lambda m: (not m["ok"], m["max_depth_mm"]))
        out["worst"]["frame"] += int(np.flatnonzero(held)[0])
        out["手ごと"] = {sd: {n: m[n] for n in ("ok", "指が輪を通る", "min_opposition_deg", "max_depth_mm", "max_drift_mm", "max_gap_mm") if n in m} for sd, m in zip(hold.hands, got)}
        if full:
            return dict(out, gap_mm={n: np.where(held, np.interp(f, f[held], x), 0.) for n, x in out["gap_mm"].items()})
        return {n: x for n, x in out.items() if n != "gap_mm"}
    v = np.array([q["手"].vertices(M, w) for _, (M, w) in frames(s, p, f[held])])
    out = q["手"].measure(v, track[:, 1:4]+c, np.ones(len(v), bool), q["指示"]["握り半径m"]*k, 2*c[2], axes=deg(Z, track[:, 4]))
    out["worst"]["frame"] += int(np.flatnonzero(held)[0])
    if full:                                      # 全コマにそろえた形。握っていないコマは 0
        return dict(out, gap_mm={n: np.where(held, np.interp(f, f[held], x), 0.) for n, x in out["gap_mm"].items()})
    return {n: x for n, x in out.items() if n != "gap_mm"}


def inside(s, p, step=6):
    """持っている物が、持つ手と前腕より内側の体・服へ入った深さ mm (深さ, 秒, 部品)"""
    q, e, k = p.grip, p.report["grasp"]["events"], s.rig
    hold = q["持ち方"]
    thing = hold.thing
    arm = [i for i, n in enumerate(k.names) if n[-2:] in [f".{sd}" for sd in hold.hands] and (n[:-2] in ("Hand", "Forearm", "ElbowBend") or n[:-3] in FINGER or n[:-2] in FINGER)]
    parts = []
    for part in s.base.parts.values():
        if part.W and len(part.T) and worn.kinds(s.base).get(part.name) != "sleeve" and any(m.visible for m in part.mats):
            sf = audit.Surface(part, k, s.scale)
            if sf.weights is not None and len(sf.used):
                far = np.asarray(sf.weights[:, arm].sum(1)).ravel() < .05
                ids = np.intersect1d(np.flatnonzero(far & ~sf.unbound), sf.used)
                if len(ids):
                    parts.append((sf, ids))
    worst = 0., None, None
    for f, (M, w) in frames(s, p, range(e["握る"], min(e["置く"], p.F-1)+1, step)):
        x = q["道"][f]
        for sf, ids in parts:
            v = (sf.vertices(M, w)[ids]-x[1:4])@deg(Z, x[4])
            v = v[((v > thing.lo) & (v < thing.hi)).all(1)]
            if len(v):
                deep = float(-m_to_mm(thing.sdf(v).min()))
                if deep > worst[0]:
                    worst = deep, round(f/p.fps, 3), sf.part.name
    return worst


def apart(s, plans):
    """手渡しの間、2人の手の面が重なった深さ mm (深さ, 秒)"""
    from ..core.geom import Tree
    a, b = plans["主役"], next(p for n, p in plans.items() if n != "主役")
    def hands(p):
        hold = p.grip.get("持ち方")
        return [p.grip["手"]] if hold is None else [s.grip(sd, hold)[0] for sd in hold.hands]
    ea, eb = a.report["grasp"]["events"], b.report["grasp"]["events"]
    some = range(eb["触れる"], min(ea["離す"], a.F-1)+1, 2)
    worst = 0., None
    for (f, (Ma, wa)), (_, (Mb, wb)) in zip(frames(s, a, some), frames(s, b, some)):
        for one in hands(b):
            v = one.vertices(Mb, wb)
            for other in hands(a):
                for sf, ids in other.parts:
                    x = sf.vertices(Ma, wa)
                    own = np.zeros(len(x), bool)
                    own[ids] = True
                    T = sf.part.T[own[sf.part.T].all(1)]
                    near = v[((v > x[ids].min(0)-.01) & (v < x[ids].max(0)+.01)).all(1)]
                    if len(T) and len(near):
                        t = Tree(x, T)
                        at, i = t.near(near)
                        d = near-at
                        far = np.linalg.norm(d, axis=1)
                        n = t.normal(i)
                        deep = np.where(((d*n).sum(1) < -.9*far) & (far < .03), far, 0).max()
                        if m_to_mm(deep) > worst[0]:
                            worst = float(m_to_mm(deep)), round(f/a.fps, 3)
    return worst


def person(s, name, p, r):
    """1人ぶんの検査"""
    fps, k, rig = p.fps, s.scale, s.rig
    out, bad = {}, []
    sup = support(s, p, r, name)
    out["荷重"] = sup
    out["支えの切り替え"] = switches(sup["支え"], fps)
    lasting = longer(p, sup)
    worst = int(np.argmax(lasting))
    out["支点の外れmm"], out["1コマだけの外れmm"] = round(float(lasting[worst]), 2), max(sup["外れmm"])
    if lasting[worst] > OUT:
        bad.append(dict(項目="支え", 秒=round(worst/fps, 3), 理由=f"体を支える点が、足・座面・手の外へ {lasting[worst]:.0f} mm"))
    # 足の裏
    out["足"] = {}
    for sd in "LR":
        foot, toe = sole(s.base, sd)
        i, j = rig.i["Foot."+sd], rig.i["Toes."+sd]
        v = p.P[i, :, None]+foot@p.D[i].transpose(0, 2, 1)+toe@p.D[j].transpose(0, 2, 1)
        v = v@p.root[:, :3, :3].transpose(0, 2, 1)+p.root[:, None, :3, 3]
        low = v[:, :, 2].argmin(1)
        on = p.touch[sd][1:] & p.touch[sd][:-1]
        # 支えている所の近くの点が、次のコマで水平にどれだけ動いたか
        step = np.linalg.norm(v[1:, :, :2]-v[:-1, :, :2], axis=2)
        near = v[:-1, :, 2] < v[:-1, :, 2].min(1, keepdims=True)+.004
        slide = m_to_mm(np.where(near, step, np.inf).min(1))*on
        n = max(1, round(PUSH[1]*fps))
        leave = np.convolve(~p.touch[sd][1:], np.ones(n+1), "full")[n:n+len(on)] > .5        # この後 n コマのうちに離れる
        kick = slide*leave
        slide = slide*~leave
        out["足"][sd] = dict(滑りmm=round(float(slide.max()), 2), コマ=int(slide.argmax()), 蹴り出しmm=round(float(kick.max()), 2))
        if kick.max() > PUSH[0]:
            bad.append(dict(項目="足の滑り", 秒=round(int(kick.argmax())/fps, 3), 理由=f"離れる直前の足 {sd} が {kick.max():.1f} mm/コマ 滑る"))
        if slide.max() > SLIDE:
            bad.append(dict(項目="足の滑り", 秒=round(int(slide.argmax())/fps, 3), 理由=f"着いた足 {sd} が {slide.max():.1f} mm/コマ 滑る"))
    # 座面
    if name == "主役" and hasattr(r, "seat"):
        w = report(p)["座面の効き"]
        # 触れてから沈み終わるまで（約0.3秒）と、離れる前の同じ長さは、差に数えない
        n = round(.3*fps)
        full = np.convolve(w > .98, np.ones(2*n+1), "same") > 2*n+.5
        sit = np.flatnonzero(full)
        edited = getattr(p, "seat_frames", None)
        if edited is not None and len(edited):
            from . import hem
            views = hem.look(s, p, edited)
            out["編集後の裾"] = hem.brief(views)
            for side, values in views.items():
                area, f = max(((a, f) for f, (a, _) in values.items() if w[f] > .98), default=(0., 0))
                if area > (4. if r.seat.get("壁") is not None else 1.):
                    bad.append(dict(項目="裾", 秒=round(f/fps, 3), 理由=f"{side}で座面が布を {area:.1f} cm² 抜ける"))
            out["編集後の沈み"] = hem.sunk(s, p, edited)
            for kind, limit in (("床", 5.), ("椅子", 20.)):
                hit = out["編集後の沈み"][kind]
                if hit["深さmm"] > limit:
                    bad.append(dict(項目="裾", 秒=round(hit["コマ"]/fps, 3), 理由=f"{hit['部品']}が{kind}へ {hit['深さmm']:.1f} mm 入る"))
        row = []
        pel = p.P[rig.i["Pelvis"]]*k
        selected = sit[::max(1, len(sit)//24)]
        if edited is not None:
            selected = np.union1d(selected, np.intersect1d(sit, edited))
        for f, (M, keys) in frames(s, p, selected):
            low, part = cloth.under(s, M, keys, pel[f], r.seat["向き"])
            row.append((float(m_to_mm(low-p.root[f, 2, 3]-r.seat["上"])), int(f), part))
        gap = np.array([v[0] for v in row])
        if len(gap):
            out["座面との差mm"] = [round(float(gap.min()), 1), round(float(gap.max()), 1)]
            out["座面に触れる部品"] = row[int(gap.argmin())][2]
            if gap.max() > SEAT[1] or gap.min() < SEAT[0]:
                i = int(np.argmax(np.maximum(gap-SEAT[1], SEAT[0]-gap)))
                bad.append(dict(項目="座面", 秒=round(row[i][1]/fps, 3), 理由=f"お尻の下の面が座面から {gap[i]:+.0f} mm"))
        full = np.array(sup["荷重N"]["座面"])[sit]/sup["体重N"]
        out["座面の荷重"] = [round(float(full.min()), 3), round(float(np.median(full)), 3), round(float(full.max()), 3)] if len(sit) else None
    # 手と物
    if hasattr(p, "grip"):
        g = p.report["grasp"]
        e = g["events"]
        q = p.grip
        c = np.asarray(q["指示"]["握り中心m"])*s.tool["scale"]
        hold = q.get("持ち方")
        hand, real = [], []
        for sd, at, offset in [(g["side"], c, g["hand_offset"])] if hold is None else [(sd, h["at"], g["hands"][sd]["hand_offset"]) for sd, h in hold.hands.items()]:
            i = rig.i["Hand."+sd]
            hand.append((p.P[i]+mv(p.D[i], np.asarray(offset)))*k)
            real.append(world_to_skel(s.track[:, 1:4]+(at if hold is None else deg(Z, s.track[:, 4])@at)-p.root[:, :3, 3]))
        hand, real = np.array(hand), np.array(real)
        a, b = (e["握る"], e["置く"]) if name == "主役" else (e["持ち上げる"], p.F-1)
        off = m_to_mm(np.linalg.norm(hand-real, axis=2)).max(0)[a:b+1]
        out["手と物のずれmm"] = round(float(off.max()), 2)
        if off.max() > HOLD:
            bad.append(dict(項目="手と物", 秒=round((a+int(off.argmax()))/fps, 3), 理由=f"持っている物が手から {off.max():.0f} mm 離れる"))
        touch = grip(s, p)
        out["握り"] = touch
        if not touch["ok"]:
            bad.append(dict(項目="握り", 秒=None, 理由=f"指の接触（向かい合い {touch['min_opposition_deg']:.0f} 度、食い込み {touch['max_depth_mm']:.2f} mm、ずれ {touch['max_drift_mm']} mm）"))
        if hold is not None:
            deep, when, part = inside(s, p)
            out["物が体へ入るmm"] = round(deep, 1)
            if deep > CLASH:
                bad.append(dict(項目="物と体", 秒=when, 理由=f"持った物が {part} へ {deep:.0f} mm 入る"))
        go = r.events["手を伸ばす"] if name == "主役" else e["手を伸ばす"]/fps
        see = next((v for v in getattr(p, "gaze", []) if v["先"] == "物" and v["時"][1] > go), None)
        first = go-see["時"][0] if see else None
        out["目の先行秒"] = None if first is None else round(first, 3)
        if first is None or first < LOOK-1/fps:
            bad.append(dict(項目="視線", 秒=round(go, 3), 理由="目が手より先に物を見ていない"))
    out["家具へのめり込み"] = hit = furniture(s, p)
    for n, v in hit.items():
        if v["深さmm"] > INTO:
            bad.append(dict(項目="家具", 秒=v["秒"], 理由=f"{n}（{v['部品']}）が {v['物']} へ {v['深さmm']:.0f} mm 入る"))
    for q, (a, n) in zip(p.report["shots"], film.shot_frames(p.shots, fps)):
        for text in q["issues"]:
            bad.append(dict(項目="動き", 秒=round(a/fps, 3), 理由=text))
        jumps = q["numbers"]["joint_jumps"]
        for bone, v in jumps.items():
            bad.append(dict(項目="関節", 秒=round(a/fps, 3), 理由=f"{bone} が跳ぶ（最大 {v['max_cm']} cm）"))
        if q["numbers"]["penetration"]:
            out["体への食い込み"] = q["numbers"]["penetration"]
    out["不合格"] = bad
    out["ok"] = not bad
    return out


def everyone(s, plans=None):
    plans = plans or s.plans
    r = s.steps
    people = {n: person(s, n, p, r) for n, p in plans.items()}
    if "相手" in s.q and len(plans) > 1:
        deep, when = apart(s, plans)
        people["主役"]["2人の手の重なりmm"] = round(deep, 1)
        if deep > CLASH:
            people["主役"]["不合格"].append(dict(項目="2人の手", 秒=when, 理由=f"渡す手と受け取る手が {deep:.0f} mm 重なる"))
            people["主役"]["ok"] = False
    return dict(ok=all(v["ok"] for v in people.values()), 手順=r.order, 出来事=r.events, 案=r.notes, 人物=people)
