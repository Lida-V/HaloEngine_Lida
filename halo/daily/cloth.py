# Copyright (c) 2026 Lida
"""座面と体・布の当たり。お尻の下の面を測る、裾を座面の縁から垂らす。"""
from copy import copy
import numpy as np

from ..core import worn
from ..core.coords import root_matrix, skel_to_world, world_to_skel
from ..move import audit, daily, retake
from ..move.shape import of
from ..move.tools import *

LEVEL = .15          # 骨盤が傾いても裾が下へ垂れる割合。大きくすると、骨盤に付いた内側の布とずれて裏地が出る【仮】
GAP = .010            # 布と座面のすき間 m
THIGH = .104          # ももの太さ（半径）の、脚の長さに対する割合。測った値は服を含むので使わない【仮】
EDGE = .028           # 座面の縁から裾の骨までの余白 m【仮】。骨と骨の間の布は on_seat が直す


def route_ground(stage):
    from .route import ground
    return ground(stage)


def surfaces(stage):
    """体に沿う部品。揺れる布に付いた頂点は、座面との当たりの検査から外す"""
    if getattr(stage, "_daily_sf", None) is None:
        rig = stage.rig
        swing = {b for c in retake.chains(stage.base) for b in c["bones"]}
        seat = [i for i, n in enumerate(rig.names) if n in ("Pelvis", "Hips", "Spine", "UpperLeg.L", "UpperLeg.R") or n.startswith(("UpperLeg", "Hip"))]
        loose = [i for i, n in enumerate(rig.names) if n in swing]
        out = []
        for part in stage.base.parts.values():
            if not len(part.T) or not part.W:
                continue
            sf = audit.Surface(part, rig, stage.scale)
            if sf.weights is None or not len(sf.used):
                continue
            w = np.asarray(sf.weights[:, seat].sum(1)).ravel()
            free = np.asarray(sf.weights[:, loose].sum(1)).ravel() if loose else 0*w
            ok = np.zeros(len(w), bool)
            ok[sf.used] = True
            ok &= (w > .9) & (free < .02) & ~sf.unbound
            rest = world_to_skel(part.V)-rig.H[rig.i["Pelvis"]]          # 腰から離れた飾り・ひざの近くは、座る面にならない
            size = of(rig).leg
            ok &= (rest[:, 2] > -.30*size) & (np.linalg.norm(rest[:, :2], axis=1) < .26*size)
            if ok.any():
                out.append((sf, np.flatnonzero(ok)))
        # 脚を上げると太ももの上へ載る布（素体の lap）は、横が脚のわきへ垂れるので、座る面にならない
        lap = getattr(stage.base, "info", {}).get("lap") or {}
        out = [x for x in out if x[0].part.name not in {lap.get("cloth"), *lap.get("layers", ())}] or out
        # 体から離れて垂れる布（花びらの形の裾など）は、座る面にならない
        kinds = worn.kinds(stage.base)
        body = [sf.part.V[ids] for sf, ids in out if any(getattr(m, "kind", None) == "skin" for m in sf.part.mats) or kinds.get(sf.part.name) == "shorts"]
        if body:
            from scipy.spatial import cKDTree
            tree = cKDTree(np.concatenate(body))
            out = [(sf, keep) for sf, ids in out if len(keep := ids[tree.query(sf.part.V[ids])[0]*stage.scale < AWAY])]
        stage._daily_sf = out
    return stage._daily_sf


def big(stage):
    """腰まわりを探す範囲を、体の大きさに合わせる倍率。脚の長さ .80 m の体が 1"""
    return of(stage.rig).leg*stage.scale/.80


def under(stage, M, w, hip, yaw):
    """腰のまわりで、体に沿う面のいちばん低い所 (高さ m, 部品名)。M: 描画の行列、hip: 腰の骨（骨格軸の m）"""
    r = np.radians(yaw)
    f, s = np.array([np.cos(r), np.sin(r)]), np.array([-np.sin(r), np.cos(r)])
    rows = []
    snug = getattr(stage, "_daily_snug", None)
    # 股関節からももの太さの 1.6 倍までを体とみなす。それより下は、垂れたスカートなので座る面に数えない
    rig, sh = stage.rig, of(stage.rig)
    floor = hip[2]-(rig.H[rig.i["Pelvis"], 2]-rig.H[rig.i["UpperLeg.L"], 2]+1.6*THIGH*sh.leg)*stage.scale
    for sf, ids in surfaces(stage):
        if snug is not None and sf.part.name not in snug:
            continue
        v = world_to_skel(sf.vertices(M, w)[ids])
        d = v[:, :2]-hip[:2]
        u = big(stage)
        near = (np.abs(d@s) < .16*u) & (d@f > -.15*u) & (d@f < .06*u) & (v[:, 2] < hip[2]-.02*u)
        if near.sum() >= 6:
            low = float(np.percentile(v[near, 2], 1.))
            if snug is not None or low > floor:
                rows.append((low, sf.part.name))
    if snug is None and rows:
        # 座る高さを測ったときの部品だけを、動きの中でも数える
        stage._daily_snug = {n for z, n in rows if z < min(rows)[0]+.03}
    return min(rows) if rows else (np.inf, None)


def seat_drop(stage, seat, far=.22):
    """座ったときの、腰の骨からお尻の下の面まで m。体と服の形から測る。seat: 座面の高さ m、far: 腰から足の置き場までの前後 m。
    前へかがむと当たる面が変わるので、骨盤の傾きごとの差も stage._daily_tilt に残す"""
    rig, k, sh = stage.rig, stage.scale, of(stage.rig)
    B = np.array([far/k, 0.])
    bow = np.array([daily.SEATED_LEAN, 14., 26., 38., 50., -9., -20.])
    n = len(bow)
    tilt = np.where((np.arange(n) == 0) | (bow < 0), daily.seated_tilt(bow), bow*.8)
    feet = {s: np.tile(np.r_[daily.ankle(sh, B, 0., s), sh.ankle], (n, 1)) for s in "LR"}
    foot = {s: (0., 0., 0.) for s in "LR"}
    arms = {s: np.tile((3., 9., 15.), (n, 1)) for s in "LR"}
    G = daily.posture(rig, n, .04, np.zeros(n), bow, np.zeros(n), arms, foot, tilt)
    stage._daily_snug = None
    pel = np.tile(np.array([0., 0., (seat+.10*big(stage))/k])-rig.H[rig.i["Pelvis"]], (n, 1))
    legs(rig, G, pel, feet)
    D, P = rig.fk(G, pel)
    drive = {key: np.broadcast_to(np.ravel(v), (n,)) for key, v in stage.base.drive(D).items()}
    drop = np.zeros(n)
    for f in range(n):
        M = rig.matrices(D, P, f, root_matrix(k))
        w = {key: float(v[f]) for key, v in drive.items()}
        h = P[rig.i["Pelvis"], f]*k
        drop[f] = h[2]-under(stage, M, w, h, 0.)[0]
        if f == 0:
            # 手を置く高さ。付け根からひざまでの .60 の所で、骨の線から上の面まで
            a, b = (P[rig.i[j+".L"], 0]*k for j in ("UpperLeg", "LowerLeg"))
            c, top = a+(b-a)*.60, []
            for part in stage.base.parts.values():
                if not len(part.T) or not part.W or all(getattr(m, "kind", None) != "skin" for m in part.mats):
                    continue
                v = world_to_skel(audit.Surface(part, rig, k).vertices(M, w))-c
                v = v[(np.abs(v[:, 0]) < .03) & (np.abs(v[:, 1]) < .035) & (v[:, 2] > .02) & (v[:, 2] < .13)]
                if len(v) > 2:
                    top.append(float(np.percentile(v[:, 2], 95)))
            stage._daily_thigh = max(top) if top else None
    if not np.isfinite(drop).all():
        raise ValueError("腰まわりの面が見つからず、座る高さを決められません")
    stage._daily_drop = float(drop[0])
    stage._daily_tilt = [[round(float(x), 3), round(float(v-drop[0]), 5)] for x, v in sorted(zip(tilt, drop))]
    return stage._daily_drop


def _back(stage):
    """背もたれに触れる背中の面。飾り・髪・袖は数えない"""
    rig, rows = stage.rig, []
    trunk = [i for i, name in enumerate(rig.names) if name in ("Spine", "Chest", "UpperChest")]
    for part in stage.base.parts.values():
        if part.W and len(part.T) and (part is stage.base.face or part.name in worn.covers(stage.base, "trunk")):
            sf = audit.Surface(part, rig, stage.scale)
            ok = (np.asarray(sf.weights[:, trunk].sum(1)).ravel() > .8) & ~sf.unbound
            if ok.any():
                rows.append((sf, np.flatnonzero(ok)))
    return rows


def behind(stage, p, frames):
    """背中の面が、背もたれの面より後ろへ入った深さ mm"""
    from . import check
    rest, r = stage.steps.seat["背"], stage.steps
    a = np.radians(r.seat["向き"])
    d = np.array([np.cos(a), np.sin(a)])
    deep = 0.
    for f, (M, w) in check.frames(stage, p, frames):
        for sf, ids in _back(stage):
            v = world_to_skel(sf.vertices(M, w)[ids]-p.root[f, :3, 3])
            v = v[(v[:, 2] > rest["低"]) & (v[:, 2] < rest["高"])]
            if len(v) > 5:
                deep = max(deep, rest["面"]-float(np.percentile(v[:, :2]@d, 1.)))
    return deep*1000


def recline(stage, hip, yaw, B, rest):
    """背もたれの面に背中が触れる、上体の傾き 度（負）。hip: 腰の骨 m、B: 足の置き場 m"""
    rig, k, sh = stage.rig, stage.scale, of(stage.rig)
    bow = np.arange(0., -31., -3.)
    n = len(bow)
    feet = {s: np.tile(np.r_[daily.ankle(sh, np.asarray(B)/k, yaw, s), sh.ankle], (n, 1)) for s in "LR"}
    foot = {s: (yaw, 0., 0.) for s in "LR"}
    arms = {s: np.tile((3., 9., 15.), (n, 1)) for s in "LR"}
    G = daily.posture(rig, n, .04, np.full(n, float(yaw)), bow, np.zeros(n), arms, foot, daily.seated_tilt(bow))
    pel = np.tile(np.asarray(hip)/k-rig.H[rig.i["Pelvis"]], (n, 1))
    legs(rig, G, pel, feet)
    D, P = rig.fk(G, pel)
    drive = {key: np.broadcast_to(np.ravel(v), (n,)) for key, v in stage.base.drive(D).items()}
    r = np.radians(yaw)
    d = np.array([np.cos(r), np.sin(r)])
    rows = _back(stage)
    gap = np.full(n, np.inf)
    for f in range(n):
        M, w = rig.matrices(D, P, f, root_matrix(k)), {key: float(v[f]) for key, v in drive.items()}
        for sf, ids in rows:
            v = world_to_skel(sf.vertices(M, w)[ids])
            v = v[(v[:, 2] > rest["低"]) & (v[:, 2] < rest["高"]+.01)]
            if len(v) > 5:
                gap[f] = min(gap[f], np.percentile(v[:, :2]@d, 1.)-rest["面"])
    stage._daily_back_gap = gap
    if not np.isfinite(gap).any():
        return -12.
    hit = np.flatnonzero(gap < -SINK_BACK)
    stage._daily_back_hit = bool(len(hit))
    if not len(hit):
        return float(bow[-1])                       # 浅く腰かけて深くもたれる形の上限
    j = max(int(hit[0]), 1)
    u = np.clip((gap[j-1]+SINK_BACK)/max(gap[j-1]-gap[j], 1e-6), 0, 1)
    return float(bow[j-1]+(bow[j]-bow[j-1])*u)


def drape(stage, p, r=None, raw=False):
    """揺れを解いた後、座面を通り抜ける裾を、座面の上に置いて縁から垂らす。raw は試験用で、裾と座面の合わせを省く"""
    if not retake.chains(stage.base):
        return p
    q, detail = retake.safe_swing(stage, p)
    q.w = p.w
    # 直接編集で骨を変えたあと、同じ列と強さで揺れを解き直すための記録
    q.report = dict(q.report, swing=dict(rows=[dict(kind=c["kind"], bones=list(c["bones"])) for c in retake.chains(stage.base)], gains=[t["gain"] for t in detail["tips"]]))
    if r is None or not hasattr(r, "seat"):
        return q
    rig, k = stage.rig, stage.scale
    s = r.seat
    lo, hi, top = s["低"]/k, s["高"]/k, (s["上"]+GAP)/k
    wall = None if s.get("壁") is None else s["壁"]/k
    rear = int(np.argmin([-s["前"][0], s["前"][0], -s["前"][1], s["前"][1]]))        # push の列のうち、背もたれの側
    pel = q.P[rig.i["Pelvis"]]
    near = 1-ss5(.10/k, .30/k, pel[:, 2]-s["腰"][2]/k)
    near *= 1-ss5(.22/k, .45/k, np.linalg.norm(pel[:, :2]-s["腰"][:2]/k, axis=1))
    if not near.any():
        return q
    D, P = q.D.copy(), q.P.copy()
    fps = p.fps
    # 骨盤の傾きを戻す回転（向きは残す）
    up_ = q.D[rig.i["Pelvis"], :, :, 2]
    level = between(up_, np.broadcast_to(Z, up_.shape))
    for row in retake.chains(stage.base):
        if row["kind"] == "hair":
            continue
        for name in row["bones"]:
            i = rig.i[name]
            up = rig.p[i]
            a = P[up]+mv(D[up], rig.H[i]-rig.H[up])
            rest = rig.T[i]-rig.H[i]
            L = np.linalg.norm(rest)
            d = mv(q.D[i], rest)/L
            # 前へかがむ間、裾は骨盤と一緒に傾かず、下へ垂れる
            d = unit(d+(mv(level, d)-d)*LEVEL*near[:, None])
            e = a+d*L
            m = EDGE/k
            inside = lambda x: ((x[:, :2] > lo-m) & (x[:, :2] < hi+m)).all(1)
            out = a[:, :2]-pel[:, :2]
            out = out/np.maximum(np.linalg.norm(out, axis=1, keepdims=True), 1e-9)
            flat = unit(np.c_[d[:, :2]+.8*out, 0*d[:, :1]])
            # 座面の上：高さを縁までそろえて寝かせる。縁を越えた先：外側へ逃がして垂らす
            dz = np.clip(top-a[:, 2], -L*.98, L*.6)
            lay = flat*np.sqrt(np.maximum(L*L-dz*dz, 1e-9))[:, None]+Z*dz[:, None]
            hit = inside(e) & (e[:, 2] < top) & (a[:, 2] > top-.03/k)
            push = np.stack([lo[0]-m-e[:, 0], hi[0]+m-e[:, 0], lo[1]-m-e[:, 1], hi[1]+m-e[:, 1]], 1)
            if wall is not None:                          # 背もたれのある側へは垂らさない
                push = np.where(np.arange(4) == rear, np.inf, push)
            side = np.abs(push).argmin(1)
            f = np.arange(len(e))
            shove = np.zeros_like(e)
            shove[f, side//2] = push[f, side]
            hang = unit(e+shove-a)*L
            want = np.where(hit[:, None], lay, np.where((inside(e) & (e[:, 2] < top))[:, None], hang, d*L))
            v = unit(want)
            if wall is not None:                          # 背もたれの面で止め、残りの長さは横へ
                e = a+v*L
                deep = np.minimum(e[:, :2]@s["前"]-wall-.02/k, 0)*(e[:, 2] > lo[2] if len(lo) > 2 else e[:, 2] > top-.12/k)
                w = v*L-np.r_[s["前"], 0.]*deep[:, None]
                left = L*L-(w*w).sum(1)
                sign = np.where(out@s["左"] >= 0, 1., -1.)
                w = w+np.r_[s["左"], 0.]*(sign*np.sqrt(np.maximum(left, 0)))[:, None]
                v = np.where((deep < 0)[:, None], unit(w), v)
            v = unit(np.stack([smooth(v[:, j], .05*fps) for j in range(3)], 1))
            v = unit(d+(v-d)*near[:, None])
            # 床へ届く分は、腰から離れる向きへ寝かせる（骨格の座標では、床はいつも 0）
            deep = FLOOR/k-(a+v*L)[:, 2]
            if (deep > 0).any():
                dz = np.clip(FLOOR/k-a[:, 2], -L, L)
                h = unit(v[:, :2]+out*(1e-3+np.clip(deep*k/.10, 0, 1)*.8)[:, None])
                laid = np.c_[h*np.sqrt(np.maximum(L*L-dz*dz, 0))[:, None], dz]
                v = np.where((deep > 0)[:, None], unit(laid), v)
            D[i] = between(mv(q.D[i], rest), v)@q.D[i]
            P[i] = a
    x = copy(q)
    x.D, x.P = D, P
    return x if raw else on_seat(stage, x, r, near)


FLOOR = .012           # 床へ寝かせる裾の骨の高さ m【仮】
ATTACH = .02           # 飾りが裾に付いているとみなす距離 m【仮】
NEARBY = .09           # 裾を好みの向き（前・上）へ優先して出す距離の上限 m【仮】
SPOTS = np.array([[1, 1, 1], [4, 1, 1], [1, 4, 1], [1, 1, 4], [1, 1, 0], [0, 1, 1], [1, 0, 1]], float)
SPOTS /= SPOTS.sum(1, keepdims=True)
FINE = np.array([[i, j, 8-i-j] for i in range(9) for j in range(9-i)], float)/8      # 座面の角が面のまん中を貫くのを見つける細かさ


def _leave(v, lo, hi, gap, cost):
    """板の中の点から、いちばん出やすい外への移動。cost: [-x, +x, -y, +y, 上] へ出る距離に掛ける重み。下へは出さない"""
    out = np.stack([lo[0]-gap-v[:, 0], hi[0]+gap-v[:, 0], lo[1]-gap-v[:, 1], hi[1]+gap-v[:, 1], hi[2]+gap-v[:, 2]], 1)
    far = np.abs(out)
    best = np.where(far < NEARBY, far*cost, far*np.where(np.isfinite(cost), np.maximum(cost, 1), cost)).argmin(1)      # 遠くまで動かすときは、好みの向きより近さを採る
    move = np.zeros_like(v)
    i = np.arange(len(v))
    move[i, np.array([0, 0, 1, 1, 2])[best]] = out[i, best]
    return move


AWAY = .060           # 休止の形で、体からこれより離れた布は座る面に数えない m【仮】
SINK_BACK = .004       # 背もたれへ背中が沈む量 m【仮】
REACH = .62            # 腰がこの距離より座面に近い間、裾と座面の当たりを直す m【仮】
HANG = 1.20, 1.35      # 骨盤が傾いたとき、短い裾が真下へ垂れる割合。横・真後ろ。真後ろは、お尻に沿って内側へ寄る【仮】
OFF = .010             # 垂らした裾と、下ばきのすき間 m
LAYER = .004           # 表地と裏地の、すき間の下限 m


def _same(V):
    """同じ場所にある点の組。縫い目を開かないように、組ごとに同じだけ動かす"""
    _, i = np.unique(np.round(V, 6), axis=0, return_inverse=True)
    i = i.ravel()
    return i, np.bincount(i)


def _together(move, same):
    i, n = same
    return np.stack([np.bincount(i, move[:, k])/n for k in range(3)], 1)[i]


def _tail(stage):
    """裾の部品ごとの下ごしらえ。[dict(sf, 組, 三角, 短い裾の垂れ, 表地)]。表地 → 裏地の順に並べる"""
    if getattr(stage, "_daily_tail", None) is not None:
        return stage._daily_tail
    from ..core.geom import Tree
    rig, base = stage.rig, stage.base
    swing = {b for c in retake.chains(base) if c["kind"] != "hair" for b in c["bones"]}
    rows, kinds, inner, hangs = {}, worn.kinds(base), worn.linings(base), worn.covers(base, "skirt")
    for part in base.parts.values():
        if not len(part.T) or not part.W:
            continue
        # 揺れる骨の飾りが少し混ざった肌や靴は、布ではない（飾りの塊だけを、下の「付き」で動かす）
        most = np.mean(np.sum([np.asarray(part.W[b]).ravel() for b in swing & set(part.W)], 0) > .5) > .5
        if kinds.get(part.name) == "shoe" or not (most or part.name in hangs):
            continue
        sf = audit.Surface(part, rig, stage.scale)
        rows[part.name] = dict(sf=sf, 名前=part.name, 組=_same(part.V), 三角=np.asarray(part.T)[~sf.unbound[part.T].any(1)], 揺れ=bool(swing & set(part.W)))
    # 短い裾：腰まわりの高さを軸に、下ほど・後ろほど真下へ垂らす
    for row in rows.values():
        if row["揺れ"] or row["名前"] not in hangs:
            continue
        v = world_to_skel(row["sf"].part.V)
        top = np.percentile(v[:, 2], 97)
        c = v[:, :2]-rig.H[rig.i["Pelvis"], :2]
        back = ss5(-.45, .25, -c[:, 0]/np.maximum(np.linalg.norm(c, axis=1), 1e-6))
        down = ss5(0, 1, np.clip((top-v[:, 2])/(.10/stage.scale), 0, 1))
        rear = ss5(.45, .85, -c[:, 0]/np.maximum(np.linalg.norm(c, axis=1), 1e-6))
        row["垂れ"] = skel_to_world(np.r_[rig.H[rig.i["Pelvis"], :2], top][None], 1.)[0], down*back*(HANG[0]+(HANG[1]-HANG[0])*rear)
    # 裏地：表地の面のどこに、どれだけ離れて付くか
    for name, row in rows.items():
        face = rows.get(inner.get(name))
        if face is None or face is row:
            continue
        P, T = face["sf"].part.V, face["三角"]
        t = Tree(P, T)
        at, i = t.near(row["sf"].part.V)
        a, b, c = (P[T[i, k]] for k in range(3))
        n = np.cross(b-a, c-a)
        area = np.maximum((n*n).sum(1), 1e-20)
        w1, w2 = (np.cross(at-a, c-a)*n).sum(1)/area, (np.cross(b-a, at-a)*n).sum(1)/area
        n = n/np.sqrt(area)[:, None]
        off = row["sf"].part.V-at
        side = (off*n).sum(1)
        sign = -1. if np.median(side) < 0 else 1.
        k = stage.scale
        row["表地"] = dict(名前=face["名前"], 面=T, 側=sign, 三角=T[i], 重み=np.stack([1-w1-w2, w1, w2], 1), 離れ=sign*np.maximum(np.abs(side)*k, LAYER), 効き=1-ss5(.020, .045, np.linalg.norm(off, axis=1)*k))
    # 裾に付いた飾りが腰の骨へ固定されている素体では、いちばん近い裾の点に付いて行かせる
    from ..core.geom import components, weld
    from scipy.spatial import cKDTree
    tails = [row for row in rows.values() if row["揺れ"] and "表地" not in row and row["名前"] in hangs]
    if tails:
        points = np.concatenate([t["sf"].part.V for t in tails])
        owner = np.concatenate([np.full(len(t["sf"].part.V), i) for i, t in enumerate(tails)])
        index = np.concatenate([np.arange(len(t["sf"].part.V)) for t in tails])
        tree, hip = cKDTree(points), rig.H[rig.i["Pelvis"]]
        left, done = [], []                            # まだ付いていない塊 (部品, 点) と、付け終わった塊 (部品, 点, 木, 裾, 裾の点)
        for part in base.parts.values():
            if part.name in rows and not worn.dangles(base, part.name) or not len(part.T) or not part.W:
                continue
            own = [np.asarray(part.W[b]).ravel() for b in swing & set(part.W)]
            tied = np.sum(own, 0) > .5 if own else np.zeros(len(part.V), bool)
            if "Pelvis" in part.W:
                tied |= np.asarray(part.W["Pelvis"]).ravel() > .99
            v = world_to_skel(part.V)-hip
            tied &= (np.linalg.norm(v[:, :2], axis=1)*stage.scale > .13) & (v[:, 2]*stage.scale < -.10)
            if tied.any():
                same = weld(part.V)
                blob = components(same.max()+1, same[part.T])[same]
                left += [(part, j) for j in (np.flatnonzero(blob == b) for b in np.unique(blob[tied])) if tied[j].all()]
        for part, j in list(left):
            far, near = tree.query(part.V[j])
            if far.min()*stage.scale < ATTACH:
                n = near[far.argmin()]
                done.append((part, j, cKDTree(part.V[j]), owner[n], index[n]))
        left = [x for x in left if not any(x[1] is d[1] for d in done)]
        while done and left:                           # 飾りの先に下がる粒は、部品をまたいで、近い飾りから順に同じ点へ
            gap = [min((d[2].query(part.V[j])[0].min(), n) for n, d in enumerate(done)) for part, j in left]
            n = int(np.argmin([g[0] for g in gap]))
            if gap[n][0]*stage.scale > 2*ATTACH:
                break
            (part, j), d = left.pop(n), done[gap[n][1]]
            done.append((part, j, cKDTree(part.V[j]), d[3], d[4]))
        for part in {id(d[0]): d[0] for d in done}.values():
            mine = [d for d in done if d[0] is part]
            put = tuple(np.concatenate([x(d) for d in mine]) for x in (lambda d: d[1], lambda d: np.full(len(d[1]), d[3]), lambda d: np.full(len(d[1]), d[4])))
            rows[part.name] = dict(rows.get(part.name) or dict(sf=audit.Surface(part, rig, stage.scale), 名前=part.name, 組=None, 三角=None, 揺れ=False),
                                   付き=(*put, [t["名前"] for t in tails], np.repeat(np.arange(len(mine)), [len(d[1]) for d in mine])))
    stage._daily_tail = sorted(rows.values(), key=lambda r: 2*("付き" in r)+("表地" in r))
    return stage._daily_tail


# 裾の長い辺が椅子の細い脚の角をかすめる場合は、辺の上だけ標本を増やす。
_EDGE = np.array([[i, 32-i, 0] for i in range(1, 32) if i % 4], float)/32
LEG_SPOTS = np.vstack([FINE, _EDGE, np.roll(_EDGE, 1, axis=1), np.roll(_EDGE, 2, axis=1)])


def _out_of(v, T, lo, hi, gap, cost, spots=FINE):
    """板 lo〜hi の外へ出す移動。頂点と、面の途中の点を調べる"""
    move = np.zeros_like(v)
    inside = ((v > lo-gap) & (v < hi+gap)).all(1)
    if inside.any():
        move[inside] = _leave(v[inside], lo, hi, gap, cost)
    box = v[T]
    T = T[((box.max(1) > lo-gap) & (box.min(1) < hi+gap)).all(1)]
    for _ in range(12):
        if not len(T):
            break
        c = np.einsum("sk,tkd->tsd", spots, (v+move)[T])
        deep = ((c > lo-.6*gap) & (c < hi+.6*gap)).all(2)
        if not deep.any():
            break
        push = np.zeros_like(c)
        push[deep] = _leave(c[deep], lo, hi, .7*gap, cost)
        push = push[np.arange(len(T)), np.linalg.norm(push, axis=2).argmax(1)]
        total, count = np.zeros_like(v), np.zeros(len(v))
        on = np.abs(push).sum(1) > 0
        for k in range(3):
            np.add.at(total, T[on, k], push[on])
            np.add.at(count, T[on, k], 1)
        move += total/np.maximum(count, 1)[:, None]
    return move


def _free(v, boxes, gap):
    """板の中に残った点だけを、どの板にも入らない所へ出す移動。boxes: [(低, 高, 5方向の好み)]
    _out_of は面ごとの押す向きを平均するので、数点が板の中へ戻る。座面と柱が重なる角では、片方から出た先がもう片方の中になるので、出た先も見る"""
    move = np.zeros_like(v)
    inside = lambda x: np.any([((x > lo) & (x < hi)).all(-1) for lo, hi, _ in boxes], 0)
    i = np.flatnonzero(inside(v))
    if not len(i):
        return move
    out, cost = [], []
    for lo, hi, way in boxes:                          # どれかの板の面のすぐ外、が出口の候補
        for k, (axis, at) in enumerate(((0, lo[0]-gap), (0, hi[0]+gap), (1, lo[1]-gap), (1, hi[1]+gap), (2, hi[2]+gap))):
            go = np.zeros((len(i), 3))
            go[:, axis] = at-v[i, axis]
            far = np.abs(go[:, axis])
            out.append(go)
            cost.append(np.where(inside(v[i]+go), np.inf, far*np.maximum(way[k], 1) if np.isfinite(way[k]) else 1e3+far))
    cost = np.stack(cost)
    best = cost.argmin(0)
    ok = np.isfinite(cost.min(0))
    move[i[ok]] = np.stack(out)[best, np.arange(len(i))][ok]
    return move


def _stuck(v, T, boxes, skin=.001):
    """板の中を通る面の数（面の途中の点も見る）"""
    box, n = v[T], np.zeros(len(T), bool)
    for lo, hi in boxes:
        i = np.flatnonzero(((box.max(1) > lo) & (box.min(1) < hi)).all(1) & ~n)
        if len(i):
            c = np.einsum("sk,tkd->tsd", FINE, box[i])
            n[i] = ((c > lo+skin) & (c < hi-skin)).all(2).any(1)
    return int(n.sum())


def _wild(V, T):
    """休止の点 V・面 T の布 → 点の位置を渡すと、2 cm を超える伸び縮みの合計 m を返す関数"""
    E = np.unique(np.sort(np.concatenate([T[:, [0, 1]], T[:, [1, 2]], T[:, [2, 0]]]), 1), axis=0)
    long = lambda v: np.linalg.norm(v[E[:, 0]]-v[E[:, 1]], axis=1)
    rest = long(V)
    return lambda v: float(np.maximum(np.abs(long(v)-rest)-.02, 0).sum())


def _borrow(m, frames, cut, at, out, T, wild, boxes, also=(), far=4, sat=None):
    """板の中に面が残ったコマを、きれいに出せた近くのコマの動かし方から解き直す（m を書き換える）→ 変えたコマの組
    裾は板を素通りした形から出すので、柱のそばでは、隣り合う点が別々の向きへ逃げて、とげのように折れるコマがある。前後のコマではうまく出ていることが多い。
    wild: 布の伸び縮み（_wild）。also: 表地を解き直したので、一緒に解き直すコマ。
    sat: コマごとの「座面の上にいるか」。借りる相手と違うコマは、相手の側の出し方でも試す（腰が後ろへ寄りながら座ると、切り替わる直前の1コマだけ、どちらの形にもならず板に残った）"""
    left = {j: _stuck(at(j)+m[j], T, boxes) for j in frames}
    good, late = {j for j, n in left.items() if not n and j not in also}, set()
    group = np.searchsorted(cut, np.arange(len(m)), "right")
    def lend(j, lenders):
        """lenders のコマの動かし方から j を解き直し、良くなれば入れ替える"""
        v, best = at(j), None
        for g in lenders:
            for like in (j,) if sat is None or sat[j] == sat[g] else (j, g):
                go = out(j, v, m[g].astype(float), like)
                x = _stuck(v+go, T, boxes), wild(v+go), go
                best = x if best is None or x[:2] < best[:2] else best
        if best is not None and best[:2] < (left[j], wild(v+m[j])):
            late.add(j)
            m[j], left[j] = best[2], best[0]
            if not best[0]:
                good.add(j)
    for j in sorted((j for j in left if left[j] or j in also), key=lambda j: min((abs(j-g) for g in good), default=0)):
        # 前と後ろの、いちばん近い良いコマ
        near = (min((g for g in good if 0 < (g-j)*side <= far and group[g] == group[j]), key=lambda g: abs(g-j), default=None) for side in (-1, 1))
        lend(j, [g for g in near if g is not None])
    for j in [j for j in left if left[j]]:                # まだ残るコマは、少し残っていても、すぐ隣の方が形が近い
        lend(j, [g for g in (j-1, j+1) if g in left and group[g] == group[j] and left[g] < left[j]])
    return late


STILL = .014           # 1コマにこれだけ動く布は、隣のコマの出し方を引き継がない m。止まっているほど、強く引き継ぐ【仮】


def _hold(m, frames, cut, at, out, T, wild, boxes, free):
    """布がほとんど動かない間は、隣のコマの動かし方を引き継ぐ（m を書き換える）。
    コマごとに一から出すと、呼吸ほどの動きでも答えが変わり、止まっているはずの裾の点が 10 cm 以上飛んでちらつく。
    動いている所まで引き継ぐと、座り込む・起き上がる途中の形が古いまま残り、後ろから下ばきが見えた（STILL 25 mm で 7 → 11.5 cm²）"""
    runs, was, move = [], None, {}
    for j in frames:
        v = at(j)
        if runs and runs[-1][-1] == j-1 and j not in cut:                          # コマが続いている所だけ
            move[j] = float((np.linalg.norm(v-was, axis=1)*free[:, 0]).max())
        if move.get(j, STILL) < STILL:
            runs[-1].append(j)
        else:
            runs.append([j])
        was = v
    for run in runs:
        if len(run) < 2:
            continue
        i = min(range(len(run)), key=lambda i: (_stuck(at(run[i])+m[run[i]], T, boxes), wild(at(run[i])+m[run[i]])))
        for way in (run[i:], run[:i+1][::-1]):                                      # いちばん素直に出たコマから、前後へ
            for a, j in zip(way, way[1:]):
                v = at(j)
                go = out(j, v, m[j]+(m[a].astype(float)-m[j])*(1-move[max(a, j)]/STILL))
                if _stuck(v+go, T, boxes) <= _stuck(v+m[j], T, boxes):
                    m[j] = go


def _outside(v, V, T, gap):
    """体の面の内側・すぐ外にある点を、面から gap だけ外へ出す移動"""
    from ..core.geom import Tree
    t = Tree(V, T)
    at, i = t.near(v)
    n = t.normal(i)
    d = v-at
    far = np.linalg.norm(d, axis=1)
    side = (d*n).sum(1)
    short = np.where(side < 0, gap+far, gap-far)
    way = np.where((far > 1e-5)[:, None], d/np.maximum(far, 1e-9)[:, None]*np.sign(side+1e-12)[:, None], n)
    return way*np.where((side > -.06) & (far < .06), np.maximum(short, 0), 0)[:, None]


def _behind(v, T, V, F, side):
    """裏地の面の途中の点が表地を抜けないように、表地の内側へ LAYER だけ下げる移動"""
    from ..core.geom import Tree
    t = Tree(V, F)
    N_ = unit(np.cross(V[F[:, 1]]-V[F[:, 0]], V[F[:, 2]]-V[F[:, 0]]))*side
    move = np.zeros_like(v)
    for turn_ in range(4):
        c = np.einsum("sk,tkd->tsd", SPOTS, (v+move)[T])
        x = c.reshape(-1, 3)
        at, i = t.near(x)
        d, n = x-at, N_[i]
        h = (d*n).sum(1)
        # 面の真裏・真上にある点だけ。縁の外は、向きが決まらない
        off = d-n*h[:, None]
        need = np.where(((off*off).sum(1) < 4e-6) & (np.abs(h) < .030) & (h < .6*LAYER), LAYER-h, 0).reshape(c.shape[:2])
        j = need.argmax(1)
        r_ = np.arange(len(T))
        on = need[r_, j] > 0
        if not on.any():
            break
        push = (n.reshape(c.shape)[r_, j]*need[r_, j][:, None])[on]
        hit = T[on]
        flat = hit.T.ravel()
        count = np.bincount(flat, minlength=len(v))
        total = np.stack([np.bincount(flat, np.tile(push[:, k], 3), minlength=len(v)) for k in range(3)], 1)
        move += total/np.maximum(count, 1)[:, None]
        T = T[(count[T] > 0).any(1)]                  # 次は、動いた点の付く面だけを見る
    return move


SWINGS = np.radians([0., 30., -30., 60., -60., 100., -100.])     # 飾りを振る向き。0 は体の外へ
ANGLES = np.radians(np.arange(0., 106., 5.))


def _spin(axis, a):
    """水平な軸 axis (3,) のまわりに a (n,) 回す行列"""
    K = np.array([[0, -axis[2], axis[1]], [axis[2], 0, -axis[0]], [-axis[1], axis[0], 0]])
    a = np.asarray(a, float)[..., None, None]
    return np.eye(3)+np.sin(a)*K+(1-np.cos(a))*(K@K)


def _hung(rows, done, poses, some, cut, boxes, floor, hip, rig, gap=.003):
    """裾の先に下がる飾りの動き {部品: (コマ, 点, 3)}。
    同じ裾の点に下がる金具・粒は、部品をまたいでひとつながりとし、形も互いの間も変えずに、裾の点に付いて行かせる。
    家具に入るときは、裾の点を中心に外へ振り（座面の上では寝る）、残りだけ持ち上げる。塊ごとに押し出すと、ばらばらに離れる"""
    hang = [r for r in rows if "付き" in r]
    names = hang[0]["付き"][3]
    tail = {r["名前"]: r for r in rows}
    owner = np.concatenate([r["付き"][1] for r in hang])
    index = np.concatenate([r["付き"][2] for r in hang])
    ends = np.cumsum([0]+[len(r["付き"][0]) for r in hang])
    pair, group = np.unique(np.stack([owner, index], 1), axis=0, return_inverse=True)
    group = np.ravel(group)
    F = len(some)
    V, old, C = np.zeros((F, len(owner), 3)), np.zeros((F, len(owner), 3)), np.zeros((F, len(pair), 3))
    for j, (M, _) in enumerate(poses):
        flat = M.reshape(len(M), 12)
        go = lambda sf, w, v: np.einsum("nij,nj->ni", (A := (sf.weights[w]@flat).reshape(-1, 3, 4))[:, :, :3], v)+A[:, :, 3]
        for n, name in enumerate(names):
            sf, shift = tail[name]["sf"], done[name][j]
            on = owner == n
            rest = np.concatenate([r["sf"].part.V[r["付き"][0]] for r in hang])[on]
            V[j, on] = go(sf, index[on], rest)+shift[index[on]]
            g = np.flatnonzero(pair[:, 0] == n)
            C[j, g] = go(sf, pair[g, 1], sf.part.V[pair[g, 1]])+shift[pair[g, 1]]
        for r, a, b in zip(hang, ends, ends[1:]):
            old[j, a:b] = go(r["sf"], r["付き"][0], r["sf"].part.V[r["付き"][0]])
    way = np.array([[-1, 0, 0], [1, 0, 0], [0, -1, 0], [0, 1, 0], [0, 0, 1]], float)
    def rest_of(x, f):
        """(向き, 点, 3) → 家具と床から出すのに要る、いちばん短い動き (向き, 3)。横と上から選ぶ"""
        go = np.zeros((len(x), 3))
        for lo, hi, _ in boxes:
            y = x+go[:, None]
            inside = ((y > lo-gap) & (y < hi+gap)).all(-1)
            if not inside.any():
                continue
            far = np.stack([y[..., 0]-lo[0]+gap, hi[0]+gap-y[..., 0], y[..., 1]-lo[1]+gap, hi[1]+gap-y[..., 1], hi[2]+gap-y[..., 2]], -1)
            far = np.where(inside[..., None], far, 0).max(1)
            k = far.argmin(1)
            go += way[k]*far[np.arange(len(x)), k][:, None]
        go[:, 2] += np.maximum(floor[f]+gap-(x+go[:, None])[..., 2], 0).max(1)
        return go
    size = lambda v: np.linalg.norm(v, axis=-1)
    from scipy.ndimage import gaussian_filter1d, maximum_filter1d
    out = V.copy()
    for g in range(len(pair)):
        mine = np.flatnonzero(group == g)
        away = C[:, g, :2]-hip[:, :2]
        away = away/np.maximum(np.linalg.norm(away, axis=1, keepdims=True), 1e-9)
        for a, b in zip(cut, cut[1:]):
            hit = [j for j in range(a, b) if rest_of(V[j, mine][None], j).any()]
            if not hit:
                continue
            best = None
            for turn_ in SWINGS:                           # ひと続きの間は、同じ側へ振る
                need, cost = np.zeros(b-a), 0.
                for j in hit:
                    c, s = np.cos(turn_), np.sin(turn_)
                    d = np.array([c*away[j, 0]-s*away[j, 1], s*away[j, 0]+c*away[j, 1], 0.])
                    x = C[j, g]+np.einsum("aij,nj->ani", _spin(np.cross(d, Z), ANGLES), V[j, mine]-C[j, g])
                    h = size(rest_of(x, j))
                    n = int((ANGLES+h/.012).argmin())
                    need[j-a] = ANGLES[n]
                    cost += ANGLES[n]+h[n]/.012
                cost += .15*abs(turn_)*len(hit)
                if best is None or cost < best[0]:
                    best = cost, turn_, need
            _, turn_, need = best
            ease = lambda x: gaussian_filter1d(maximum_filter1d(x, 5, mode="nearest"), 1.2, mode="nearest", truncate=2)
            need = ease(need)
            c, s = np.cos(turn_), np.sin(turn_)
            for j in np.flatnonzero(need > 1e-4)+a:
                d = np.array([c*away[j, 0]-s*away[j, 1], s*away[j, 0]+c*away[j, 1], 0.])
                out[j, mine] = C[j, g]+(V[j, mine]-C[j, g])@_spin(np.cross(d, Z), need[j-a]).T
            push = gaussian_filter1d(np.stack([rest_of(out[j, mine][None], j)[0] for j in range(a, b)]), 1., axis=0, mode="nearest")
            for j in range(a, b):
                x = out[j, mine]+push[j-a]
                out[j, mine] = x+rest_of(x[None], j)[0]
    return {r["名前"]: (out-old)[:, a:b].astype(np.float32) for r, a, b in zip(hang, ends, ends[1:])}


def _on_floor(v, z, soft=.010, least=.002):
    """床より下の点を床の上へ。高さの順（重なりの順）は変えない → 動かす量"""
    low = z+least+soft
    move = np.zeros_like(v)
    under = v[:, 2] < low
    move[under, 2] = z+least+soft*np.exp((v[under, 2]-low)/soft)-v[under, 2]
    return move


def refit_seat(stage, p, mask):
    """腰や脚を直接編集した範囲だけ、元の座面キーを外して裾を合わせ直す。"""
    r = stage.steps
    hip = p.P[stage.rig.i["Pelvis"]]
    near = 1-ss5(.10/stage.scale, .30/stage.scale, hip[:, 2]-r.seat["腰"][2]/stage.scale)
    near *= 1-ss5(.22/stage.scale, .45/stage.scale, np.linalg.norm(hip[:, :2]-r.seat["腰"][:2]/stage.scale, axis=1))
    q = copy(p)
    q.w = dict(p.w)
    for name, v in p.w.items():
        if name.startswith("AFXF_MP29_HEM_") and np.any(v[mask]):
            q.w[name] = np.where(mask, 0., v)
    q = on_seat(stage, q, r, near, mask=mask)
    if stage.tool is not None:
        for side in stage.holding.hands if stage.holding is not None else r.side:
            q = cuffs(stage, q, side, mask=mask)
    return q


def on_seat(stage, p, r, near, *, mask=None):
    """裾と座面をコマごとに合わせる。座面の板へ入る面を外へ出し、前かがみで上がる短い裾を真下へ垂らし、裏地を表地の内側に保つ"""
    from . import check
    parts = [q for q in check.solids(stage) if q[0] == stage.q["椅子"]["物"]]
    top = r.seat["上"]+p.root[0, 2, 3]
    seat = max((q for q in parts if abs(q[4][2]-top) < .02), key=lambda q: np.prod((q[4]-q[3])[:2]))
    # 座面と、その下の脚・貫（厚みのある立体だけ）
    boxes = [(seat[3], seat[4], True)]+[(q[3], q[4], False) for q in parts if q is not seat]
    high = r.seat["上"]+p.root[0, 2, 3]+.10
    x = np.radians(r.seat["向き"])
    front = int(np.argmax([-np.sin(x), np.sin(x), np.cos(x), -np.cos(x)]))            # 座る人の前（世界の向き）にあたる列
    def way_of(up, hi, sat):
        """外へ出す向きの好み（小さいほど優先）。世界の −X・+X・−Y・+Y・+Z の順"""
        way = np.array([1, 1, 1, 1, .7]) if sat else np.array([1, 1, 1, 1, 3.])
        if not sat:
            way[front] = .25
        if not up:
            way[4] = np.inf
        if hi[2] > high and r.seat.get("壁") is not None:          # 背もたれとひじ掛けの柱。体の側へ出す
            way = np.array([1, 1, 1, 1, np.inf])
            way[front], way[front ^ 1] = .3, 4.
        return way

    def clear(v, T, gap, sat):
        """sat: 座面の上にいるか。立っている間、裾は座面の前に垂れる。角で横と前に分かれないよう、前へそろえて出す"""
        move = np.zeros_like(v)
        a, b = v.min(0), v.max(0)
        for lo, hi, up in boxes:
            if (a < hi+gap).all() and (b > lo-gap).all():
                spots = LEG_SPOTS if mask is not None and not up else FINE
                move += _out_of(v+move, T, lo, hi, gap if up else .6*gap, way_of(up, hi, sat), spots)
        return move
    rig, k = stage.rig, stage.scale
    pel = p.P[rig.i["Pelvis"]]*k
    away = np.linalg.norm(pel[:, :2]-r.seat["腰"][:2], axis=1)
    some = np.flatnonzero((away < REACH) if mask is None else ((away < REACH) & mask))
    if not len(some):
        return p
    use = 1-ss5(REACH-.14, REACH, away)
    under_ = worn.under(stage.base)
    under_ = audit.Surface(stage.base.parts[under_], rig, k) if under_ else None
    rows = _tail(stage)
    pel_world = skel_to_world(p.P[rig.i["Pelvis"]][some], k)+p.root[some, :3, 3]
    moves = {q["名前"]: np.zeros((len(some), len(q["sf"].part.V), 3), np.float32) for q in rows}
    for j, (f, (M, keys)) in enumerate(check.frames(stage, p, some)):
        flat, posed = M.reshape(len(M), 12), {}
        for q in rows:
            sf, name = q["sf"], q["名前"]
            if q["三角"] is None:                           # 飾りだけの部品は、裾が決まった後に動かす
                continue
            v = sf.vertices(M, keys)
            move = np.zeros_like(v)
            if "垂れ" in q:
                pivot, much = q["垂れ"]
                A = M[rig.i["Pelvis"]]
                up = unit(A[:, :3]@Z)
                o = A[:, :3]@pivot+A[:, 3]
                angle = np.arccos(np.clip(up[2], -1, 1))*much
                axis = np.cross(up, Z)
                size = np.linalg.norm(axis)
                if size > 1e-3:
                    axis, d = axis/size, v-o
                    c, n_ = np.cos(angle)[:, None], np.sin(angle)[:, None]
                    move += o+d*c+np.cross(axis, d)*n_+axis*(d@axis)[:, None]*(1-c)-v
                    if under_ is not None:
                        move += _outside(v+move, under_.vertices(M, keys), under_.tri, OFF)*(much > .02)[:, None]
            if "表地" in q:
                o = q["表地"]
                tri = posed[o["名前"]][o["三角"]]
                n = unit(np.cross(tri[:, 1]-tri[:, 0], tri[:, 2]-tri[:, 0]))
                want = np.einsum("nk,nkd->nd", o["重み"], tri)+n*o["離れ"][:, None]
                move += (want-v-move)*o["効き"][:, None]
                move += _behind(v+move, q["三角"], posed[o["名前"]], o["面"], o["側"])
            move += clear(v+move, q["三角"], .005 if "表地" in q else .010, near[f] > .5)
            move[sf.unbound] = 0
            move = _together(move, q["組"])*use[f]
            move += np.where(sf.unbound[:, None], 0, _on_floor(v+move, p.root[f, 2, 3]))
            posed[name] = v+move
            moves[name][j] = move
    q = copy(p)
    q.w = dict(p.w)
    stage.base.info.setdefault("face", stage.base.face.name)            # キーの数で顔を選ぶので、増やす前に固定する
    cut = np.r_[0, np.flatnonzero(np.diff(some) > 1)+1, len(some)]       # 続いているコマの組
    poses = [x for _, x in check.frames(stage, p, some)]
    done, hung = {}, None                                   # 決まった裾の動きと、そこに下がる飾りの動き
    fixed = {}                                              # 近くのコマから解き直したコマ（表地と裏地をそろえる）
    for row in rows:
        name, sf = row["名前"], row["sf"]
        m = moves.pop(name)
        for a, b in zip(cut, cut[1:]):
            m[a:b] = smooth(m[a:b].reshape(b-a, -1), .6).reshape(b-a, -1, 3) if b-a > 2 else m[a:b]
        if "付き" in row:
            hung = _hung(rows, done, poses, some, cut, boxes, p.root[some, 2, 3], pel_world, rig) if hung is None else hung
            m[:, row["付き"][0]] = hung[name]*use[some][:, None, None]
        busy = np.abs(m).max((0, 2)) > 2e-5
        if not busy.any():
            done[name] = m
            continue
        ids = np.flatnonzero(busy & ~sf.unbound)
        free = (busy & ~sf.unbound)[:, None]
        gap = .003 if "表地" in row else .007
        def out(j, v, go, like=None):
            """時間でならして、座面へ戻った分をもう一度出す。like: 外へ出す向きの好みを借りるコマ"""
            sat = near[some[j if like is None else like]] > .5
            again = clear(v+go, row["三角"], gap, sat)
            again = _together(np.where(sf.unbound[:, None], 0, again), row["組"])*busy[:, None]
            if "付き" in row:
                again[row["付き"][0]] = 0
            go = go+again
            go += np.where(free, _free(v+go, [(lo, hi, way_of(up, hi, sat)) for lo, hi, up in boxes], gap), 0)
            return go+np.where(free, _on_floor(v+go, p.root[some[j], 2, 3]), 0)
        again_ = [j for j, f in enumerate(some) if use[f] > .5 and row["三角"] is not None and np.abs(m[j, ids]).max() >= 2e-5]
        for j, f in enumerate(some):
            if np.abs(m[j, ids]).max() < 2e-5:
                continue
            if j in again_:
                m[j] = out(j, sf.vertices(*poses[j]), m[j])
        if again_:
            boards, at = [(a, b) for a, b, _ in boxes], lambda j: sf.vertices(*poses[j])
            wild = _wild(sf.part.V*k, row["三角"])
            fixed[name] = _borrow(m, again_, cut, at, out, row["三角"], wild, boards, fixed.get(row["表地"]["名前"], ()) if "表地" in row else (), sat=near[some] > .5)
            _hold(m, again_, cut, at, out, row["三角"], wild, boards, free)
        if "付き" in row:                                   # 布の解き直しで動いた分を戻す
            m[:, row["付き"][0]] = hung[name]*use[some][:, None, None]
        done[name] = m
        for j, f in enumerate(some):
            if np.abs(m[j, ids]).max() < 2e-5:
                continue
            A = (sf.weights[ids]@poses[j][0].reshape(-1, 12)).reshape(-1, 3, 4)[:, :, :3]
            local = np.zeros(sf.part.V.shape, np.float32)
            local[ids] = np.linalg.solve(A, m[j, ids].astype(float)[:, :, None])[:, :, 0]
            key = f"AFXF_MP29_HEM_{name}_{f}"
            if mask is not None:
                # 再検査が使う編集前の面と、同じ番号の別案を上書きしない。
                import hashlib
                key += "_" + hashlib.sha256(local).hexdigest()[:16]
                if key in sf.part.keys:
                    q.w[key] = np.zeros(p.F)
                    q.w[key][f] = 1.
                    continue
            sf.part.keys[key] = local
            stage.cuff_keys.append((sf.part, key))
            q.w[key] = np.zeros(p.F)
            q.w[key][f] = 1.
    return q


def cuffs(stage, p, side, arms=False, *, mask=None):
    """台の上へ手を伸ばしたとき、天板を通り抜けて垂れる袖を、天板の上に載せる。コマごとの補正のキーを作る。
    arms: 椅子のひじ掛けに載せる"""
    from . import check
    rig = stage.rig
    tops = {}
    for key, normal, at, lo, hi in check.solids(stage):
        if arms:
            z = stage.steps.seat["ひじ"][side]["上"]+route_ground(stage)
            if key == stage.q["椅子"]["物"] and abs(hi[2]-z) < .01 and hi[2]-lo[2] < .10:
                tops[len(tops)] = lo, hi
            continue
        if "椅子" in stage.q and key == stage.q["椅子"]["物"]:
            continue
        if hi[2] > tops.get(key, (None, np.array([0, 0, -1.])))[1][2]:
            tops[key] = lo, hi
    arm = [i for i, n in enumerate(rig.names) if n in ("Forearm."+side, "Hand."+side, "ElbowBend."+side)]
    b_arm = [i for i, n in enumerate(rig.names) if n in ("UpperArm."+side, "Forearm."+side, "Hand."+side, "ElbowBend."+side)]
    skin = getattr(stage, "_daily_snug", None) or set()
    made = 0
    hand = rig.i["Hand."+side]
    wrist = skel_to_world(p.P[hand], stage.scale)+p.root[:, :3, 3]
    rows = []
    for part in stage.base.parts.values():
        if not len(part.T) or not part.W or part.name in skin or part.name not in worn.covers(stage.base, "arm"):
            continue
        sf = audit.Surface(part, rig, stage.scale)
        if sf.weights is not None:
            own = np.asarray(sf.weights[:, arm].sum(1)).ravel() > .5
            b_own = np.asarray(sf.weights[:, b_arm].sum(1)).ravel() > .3
            if ((own | b_own) & ~sf.unbound).any():
                rows.append((sf, own & ~sf.unbound, b_own & ~sf.unbound))
    if not rows or (not tops and (arms or stage.tool is None)):
        return p
    bottle = None
    if not arms and stage.tool is not None and stage.tool.get("frames") is not None:
        from . import route
        o = stage.tool
        o_frames = o["frames"]
        b_parts = route.meshes(stage)
        bV = np.concatenate([b_parts[n].V[a:b] for n, a, b in o["spans"]]) if o.get("spans") else np.zeros((0, 3))
        if len(bV):
            b_rel = bV - o_frames[0, 1:4]
            b_rad = float(np.linalg.norm(b_rel[:, :2], axis=1).max())
            bottle = (o_frames, b_rad, float(b_rel[:, 2].min()), float(b_rel[:, 2].max()))
    q = copy(p)
    q.w = dict(p.w)
    # 1) 持ち物の側面を袖が通り抜けないよう、外側へ逃がす（天板の持ち上げより先に適用する）
    if bottle is not None:
        o_frames, b_rad, b_zlo, b_zhi = bottle
        b_gap = .007
        b_c = o_frames[:, 1:4]
        b_near = np.flatnonzero((np.linalg.norm(wrist[:, :2]-b_c[:, :2], axis=1) < b_rad+.28)
                                & (wrist[:, 2] > b_c[:, 2]+b_zlo-.08) & (wrist[:, 2] < b_c[:, 2]+b_zhi+.18))
        if mask is not None:
            b_near = b_near[mask[b_near]]
        for f, (M, w) in check.frames(stage, q, b_near):
            bc = b_c[f]
            for sf, own, b_own in rows:
                v = sf.vertices(M, w)
                dxy = v[:, :2]-bc[:2]
                dist = np.linalg.norm(dxy, axis=1)
                dz = v[:, 2]-bc[2]
                hit = b_own & (dz > b_zlo-.005) & (dz < b_zhi+.005) & (dist < b_rad+b_gap)
                if not hit.any():
                    continue
                push = np.zeros_like(v)
                u_dir = np.where((dist[hit] > 1e-4)[:, None], dxy[hit]/np.maximum(dist[hit], 1e-6)[:, None], np.array([[1., 0.]]))
                push[hit, :2] = u_dir*(b_rad+b_gap-dist[hit])[:, None]
                A = (sf.weights[hit]@M.reshape(len(M), 12)).reshape(-1, 3, 4)[:, :, :3]
                local = np.zeros_like(sf.part.V)
                local[hit] = np.linalg.solve(A, push[hit, :, None])[:, :, 0]
                name = f"AFXF_MP29_{len(stage.cuff_keys)}"
                stage.base.info.setdefault("face", stage.base.face.name)
                sf.part.keys[name] = local
                stage.cuff_keys.append((sf.part, name))
                q.w[name] = np.zeros(p.F)
                q.w[name][f] = 1.
                made += 1
    # 2) 天板を通り抜けて垂れる袖を、天板の上（縁の外側にも平らな余裕を持たせて）に載せる
    for lo, hi in tops.values():
        near = np.flatnonzero(((wrist[:, :2] > lo[:2]-.22) & (wrist[:, :2] < hi[:2]+.22)).all(1) & (wrist[:, 2] > hi[2]) & (wrist[:, 2] < hi[2]+.30))
        if mask is not None:
            near = near[mask[near]]
        for f, (M, w) in check.frames(stage, q, near):
            for sf, own, _ in rows:
                v = sf.vertices(M, w)
                away = np.linalg.norm(np.maximum(np.maximum(lo[:2]-v[:, :2], v[:, :2]-hi[:2]), 0), axis=1)
                want = hi[2]+.004-.9*np.maximum(away-.018, 0.)
                rise = np.where(own & (away < .065) & (v[:, 2] > lo[2]-.16), np.maximum(want-v[:, 2], 0), 0)
                on = rise > 1e-5
                if not on.any():
                    continue
                A = (sf.weights[on]@M.reshape(len(M), 12)).reshape(-1, 3, 4)[:, :, :3]
                local = np.zeros_like(sf.part.V)
                local[on] = np.linalg.solve(A, (rise[on, None]*Z)[:, :, None])[:, :, 0]
                name = f"AFXF_MP29_{len(stage.cuff_keys)}"
                stage.base.info.setdefault("face", stage.base.face.name)      # キーの数で顔を選ぶので、増やす前に固定する
                sf.part.keys[name] = local
                stage.cuff_keys.append((sf.part, name))
                q.w[name] = np.zeros(p.F)
                q.w[name][f] = 1.
                made += 1
    q.cuffs = made
    return q
