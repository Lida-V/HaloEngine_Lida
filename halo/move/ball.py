# Copyright (c) 2026 Lida
"""ボールのある素材。素材から受け取るのは「どの手が、いつ触れているか」とボールの道筋だけで、指の角度は写さない。
触れている手は、手のひらをボールの面へ合わせ、指を付け根から、この体の太さで触れる所まで曲げる。持っていない間のボールは、当たる瞬間に、同じ部位の同じ側へ来るように置く"""
import numpy as np
from ..physics import ball as physics
from .shape import of
from .sword import hand, reach
from .tools import *
DIGITS = ("Index", "Middle", "Ring", "Little", "Thumb")
TILT = 12.          # 手のひらをボールへ向けるために手首を回してよい角度。残りはボールの側を寄せる
BENDS = {False: ((-30, 60), (-4, 75), (-4, 50)), True: ((-12, 50), (-8, 50), (-8, 50))}      # 付け根・まん中・先の節を曲げて探す範囲（度）。親指は True


def radii(base):
    """指の節の太さ {骨: 骨格の単位}。骨の線から肌まで"""
    rig = base.rig; p = max((p for p in base.parts.values() if "Hand.L" in p.W and "Index2.L" in p.W), key=lambda p: len(p.V), default=None); R = {}
    for n in (f"{g}{j}.{sd}" for sd in "LR" for g in DIGITS for j in "123"):
        if n not in rig.i: continue
        i = rig.i[n]; V = p.V[np.asarray(p.W[n]) > .8] if p is not None and n in p.W else np.zeros((0, 3)); a, d = rig.H[i], rig.T[i] - rig.H[i]; u = np.clip(((V - a) @ d) / (d @ d), 0, 1); R[n] = float(np.percentile(np.linalg.norm(V - a - u[:, None] * d, axis=1), 75)) if len(V) > 3 else .005
    return R


def _path(rig, c, pel, scale, pick, hit, P=None):
    """ボールの道筋 (F,3) 骨格の座標。体格の比で縮め、止まった物は止まったまま、転がる物は床の上"""
    from .clips import Q, leg_ratio
    b = c["ball"]; k, r, r0 = leg_ratio(rig, c), b["radius"] / scale, b["radius"]; x = pick(b["path"], True) @ Q.T; x = np.c_[x[:, :2] * k, r + np.maximum(x[:, 2] - r0, 0) * k]
    if P is None: return x + (pel - pick(c["hips_pos"], True) @ Q.T * k) * [1, 1, 0]
    f, h = hit; d = np.mean([P[rig.i[n], f] for n in h["bones"]], 0) + np.asarray(h["ball_from"]) @ Q.T - x[f]; x[:, :2] += d[:2]; g = np.arange(len(x)) - f; x[:, 2] = np.maximum(x[:, 2] + d[2] * np.exp(-(g / h["near"]) ** 2), r); return x


def _runs(L, idx):
    """素材のコマの区間 → いまのコマの区間"""
    on = np.zeros(len(idx), bool)
    for a, b in L: on |= (idx >= a) & (idx < b)
    return [(int(a), int(b)) for a, b in runs(on)]


def _weight(L, F, n):
    w = np.zeros(F); f = np.arange(F)
    for a, b in L: w = np.maximum(w, (ss(a - n, a, f) if a > 0 else 1.) * (1 - ss(b - 1, b - 1 + n, f) if b < F else 1.))
    return w


def _axes(rig, sd, g):
    """節ごとの (曲げの軸, 開きの軸)。motion_studio/fingers.py の axes と同じ向き（単体アプリには制作の道具が入らないので、ここに持つ）"""
    from ..body.fix import finger_axis
    k = 1 if sd == "L" else -1; o = []
    for q in (1, 2, 3):
        i = rig.i[f"{g}{q}.{sd}"]; d = unit(rig.T[i] - rig.H[i])
        if g == "Thumb": a = finger_axis(rig, g, k, q); o.append((a, unit(np.cross(d, a)) * k))
        else: o.append((unit(np.cross(d, -Z)), -Z * (k if g == "Index" else -k)))
    return o


def _finger(rig, sd, g, c, r, R):
    """ボールの中心 c（手から見た、休止の向き）へ触れるまで曲げた3つの節の向き [(3,3)]。付け根から順に全部の組を試し、めり込まず、いちばん近い物を選ぶ"""
    thumb = g == "Thumb"; ax = _axes(rig, sd, g); N = [f"{g}{j}.{sd}" for j in "123"]; V = [rig.T[rig.i[n]] - rig.H[rig.i[n]] for n in N]; at = rig.H[rig.i[N[0]]] - rig.H[rig.i[f"Hand.{sd}"]]; A = [np.arange(a, b + .1, 3.) for a, b in BENDS[thumb]]; u = np.linspace(.3, 1, 5)[:, None]; best = None; turn = lambda x, k: exp(np.radians(x)[:, None] * k)
    for sp in (0, 12, 24, 36, 46) if thumb else (0,):
        R1 = exp(np.radians(float(sp)) * ax[0][1]) @ turn(A[0], ax[0][0]); p1 = at + R1 @ V[0]; g1 = np.linalg.norm(at + (R1 @ V[0])[:, None] * u - c, axis=2).min(1) - r - R[N[0]]
        R2 = R1[:, None] @ turn(A[1], ax[1][0])[None]; d2 = R2 @ V[1]; p2 = p1[:, None] + d2; g2 = np.linalg.norm(p1[:, None, None] + d2[:, :, None] * u - c, axis=3).min(2) - r - R[N[1]]
        R3 = R2[:, :, None] @ turn(A[2], ax[2][0])[None, None]; d3 = R3 @ V[2]; g3 = np.linalg.norm(p2[:, :, None, None] + d3[:, :, :, None] * u - c, axis=4).min(3) - r - R[N[2]]
        cost = sum(np.where(x < -.0008, 40 * np.abs(x) + .05, np.abs(x)) for x in (g1[:, None, None], g2[:, :, None], g3)) + .00004 * (np.abs(A[1][None, :, None] - A[2][None, None] * 1.4) + np.abs(A[0])[:, None, None] * .3); i = np.unravel_index(cost.argmin(), cost.shape)
        if best is None or cost[i] < best[0]: best = cost[i], [R1[i[0]], R2[i[0], i[1]], R3[i]]
    return best[1]


def _leave(c, idx, path, rate, scale):
    """最後に触れてから、ボールが自由になる所 → dict(s 秒, v 骨格の座標の速さ)。最後まで触れていれば None"""
    b = c["ball"]; k = physics.left(b["path"], b["radius"], [h for v in b["held"].values() for h in v], c.get("fps", 60), 1); f = np.flatnonzero(np.asarray(idx) >= k)
    if k >= len(b["path"]) - 1 or not len(f): return None
    f = int(min(f[0], len(path) - 2)); v = (path[f + 1] - path[f]) * rate
    if path[f, 2] * scale > b["radius"] + .03: v[2] += .5 * physics.G / scale / rate
    return dict(s=f / rate, v=v)


def hold(rig, c, G, pel, pick, idx, rate, scale):
    """→ (姿勢, ボールの中心 (F,3)、報告)。触れる手が無い素材は、姿勢を変えずに道筋だけを返す"""
    from .clips import Q
    G = dict(G); F = len(pel); b = c["ball"]; r = b["radius"] / scale; D, P = rig.fk(G, pel); have = all(f"{g}{j}.{sd}" in rig.i for g in DIGITS for j in "123" for sd in "LR"); L = {sd: _runs(b["held"][s], idx) if have else [] for s, sd in (("left", "L"), ("right", "R"))}; W = {sd: _weight(L[sd], F, .15 * rate) for sd in "LR"}; use = [sd for sd in "LR" if L[sd]]
    if not use: f = int(np.abs(np.asarray(idx) - b["hit"]["frame"]).argmin()); path = _path(rig, c, pel, scale, pick, (f, b["hit"] | dict(near=.23 * rate)), P); return G, path, dict(radius=b["radius"], touch={}, free=_leave(c, idx, path, rate, scale), hit=dict(frame_s=round(f / rate, 2), bone=b["hit"]["bones"][0]))
    path = _path(rig, c, pel, scale, pick, None); on = np.maximum.reduce([W[s] for s in use]) > .999; gi = np.flatnonzero(on); fill = lambda x, at: np.stack([np.interp(np.arange(F), at, x[at, a]) for a in range(3)], 1); want, num, den = {}, np.zeros((F, 3)), np.zeros(F); f = np.arange(F, dtype=float)
    for s, sd in (("left", "L"), ("right", "R")):
        if sd not in use: continue
        q = hand(rig, sd); i = rig.i[f"Hand.{sd}"]; at = np.flatnonzero(W[sd] > .999); u = unit(smooth(pick(b["palm"][s]) @ Q.T, .033 * rate)); n = mv(D[i], -Z); v = log(between(n, -u)); a = np.linalg.norm(v, axis=1, keepdims=True); H = exp(fill(v * np.minimum(1, np.radians(TILT) / np.maximum(a, 1e-9)), at)) @ D[i]; u = -mv(H, -Z); off = mv(H, q["off"]); want[sd] = H, off, u, at; num += (P[i] + off - u * r) * W[sd][:, None]; den += W[sd]
    gap = fill(num / np.maximum(den, 1e-6)[:, None] - path, gi); far = np.abs(f[:, None] - gi[None]).min(1); ball = path + gap * (1 - ss(0, .4 * rate, far))[:, None]; miss = 0.; two = len(use) == 2; mid = (P[rig.i["Hand.L"]] + P[rig.i["Hand.R"]]) / 2
    for sd in use:
        H, off, u, at = want[sd]; w = W[sd]; ia, ie, ih = (rig.i[f"{n}.{sd}"] for n in ("UpperArm", "Forearm", "Hand")); goal = P[ih] + fill(ball + u * r - off - P[ih], at); s0 = at[0]; full = w > .999
        if two and s0 > 0: near = ss(s0 - .4 * rate, s0 - .13 * rate, f) * (f < s0); goal = goal * (1 - near[:, None]) + (mid + goal[s0] - mid[s0]) * near[:, None]; w = np.maximum(w, near)      # 両手で捕る前は、2つの手の間をボールの幅だけ開けて待つ
        A = P[ia]; GU, GF, _, E = reach(rig, sd, A, goal, unit(P[ie] - (A + P[ih]) / 2 + 1e-6)); miss = max(miss, float(np.linalg.norm(E - goal, axis=1)[full].max())); a0, b0 = rig.H[ie] - rig.H[ia], rig.H[ih] - rig.H[ie]; new = between(mv(D[ia], a0), mv(GU, a0)) @ D[ia], between(mv(D[ie], b0), mv(GF, b0)) @ D[ie], H      # 腕は元のひねりのまま、向きだけを最短で寄せる
        for n, i, x in zip(("UpperArm", "Forearm", "Hand"), (ia, ie, ih), new): G[f"{n}.{sd}"] = slerp(D[i], x, w)
    D, P = rig.fk(G, pel); R = getattr(rig.shape, "digits", None) or {f"{g}{j}.{sd}": .005 for g in DIGITS for j in "123" for sd in "LR"}; touch = {}
    for sd in use:
        H = D[rig.i[f"Hand.{sd}"]]; e = hand(rig, sd)["off"] - Z * r
        for g in DIGITS:
            for j, x in zip("123", _finger(rig, sd, g, e, r, R)): n = f"{g}{j}.{sd}"; G[n] = H @ slerp(np.swapaxes(H, 1, 2) @ D[rig.i[n]], np.repeat(x[None], F, 0), W[sd])
    D, P = rig.fk(G, pel)
    for sd in use:
        full = W[sd] > .999; e = {n: np.min([np.linalg.norm(P[rig.i[n]] + mv(D[rig.i[n]], rig.T[rig.i[n]] - rig.H[rig.i[n]]) * x - ball, axis=1) for x in np.linspace(.25, 1, 6)], 0)[full] - r - R[n] for n in (f"{g}{j}.{sd}" for g in DIGITS for j in "123")}
        touch[sd] = dict(seconds=[[round(a / rate, 2), round(b / rate, 2)] for a, b in L[sd]], fingers=round(float(sum(np.mean(np.min([e[f"{g}{j}.{sd}"] for j in "123"], 0) * scale < .003) for g in DIGITS)), 1), inside_mm=round(float(-min(v.min() for v in e.values())) * scale * 1000, 1))
    return G, ball, dict(radius=b["radius"], touch=touch, free=_leave(c, idx, path, rate, scale), wrist_gap_cm=round(miss * scale * 100, 2), moved_cm=round(float(np.linalg.norm(gap[gi], axis=1).max()) * scale * 100, 1))


NAME = "動きのボール"
def _panels():
    """切頂二十面体の面 → [(中心の向き, 角の向き (5か6,3) 左回り)]。五角形12枚が先、六角形20枚が後"""
    g = (1 + 5 ** .5) / 2; C = unit(np.array([q for i in (-1, 1) for j in (-g, g) for q in ((0, i, j), (i, j, 0), (j, 0, i))], float)); near = C @ C.T > .4; np.fill_diagonal(near, False)
    cut = lambda a, b: unit(2 * C[a] + C[b])      # 辺を3つに分けた、a に近い方の点
    tri = [(a, b, c) for a in range(12) for b in range(a + 1, 12) for c in range(b + 1, 12) if near[a, b] and near[b, c] and near[a, c]]; rows = [(C[a], [cut(a, b) for b in np.flatnonzero(near[a])]) for a in range(12)] + [(unit(C[a] + C[b] + C[c]), [cut(*q) for q in ((a, b), (b, a), (b, c), (c, b), (c, a), (a, c))]) for a, b, c in tri]; out = []
    for c, P in rows: P = np.array(P); x = unit(P[0] - (P[0] @ c) * c); out.append((c, P[np.argsort(np.arctan2(P @ np.cross(c, x), P @ x))]))
    return out


def part(radius):
    """サッカーボール。黒い五角形12枚と白い六角形20枚を縫い合わせた形で、縫い目は溝になる。いちばん外が radius"""
    from ..core.geom import Material, make
    n = 6; SEAM, BLACK, WHITE = (.10, .10, .115), (.022, .022, .028), (.84, .84, .86); V, col, F, seen = [], [], [], {}      # n は1辺を分ける数。隣のパネルとは、縫い目の底の点を共有する
    for c, P in _panels():
        k = len(P); mid = np.linalg.norm(unit(P[0] + P[1]) / (unit(P[0] + P[1]) @ c) - c) * .11; E = np.concatenate([P[i] + (P[(i + 1) % k] - P[i]) * np.arange(n)[:, None] / n for i in range(k)]); E = E / (E @ c)[:, None]; last = None
        for inset, deep, color in ((0., .0011, SEAM), (.0007, .0007, SEAM), (.0008, .0006, None), (.0020, .00015, None), (.0045, 0., None), (.3, 0., None), (.65, 0., None)):      # 縁からの距離 m（.1 以上は中心までの割合）と、溝の深さ m。半径 11 cm の球での寸法
            s = 1 - (inset if inset > .1 else inset / mid); X = unit(c + (E - c) * s) * (1 - deep / .11); ids = []
            for x in X:
                key = tuple(np.round(x, 6) + 0.) if inset == 0 else None
                if key in seen: ids.append(seen[key]); continue
                ids.append(len(V)); V.append(x); col.append(color or (BLACK if k == 5 else WHITE))
                if key: seen[key] = ids[-1]
            if last: F += [[last[i], last[(i + 1) % len(ids)], ids[(i + 1) % len(ids)], ids[i]] for i in range(len(ids))]
            last = ids
        V.append(c); col.append(BLACK if k == 5 else WHITE); F += [[last[i], last[(i + 1) % len(last)], len(V) - 1] for i in range(len(last))]
    p = make(NAME, np.array(V) * radius, F, [Material(NAME, (1, 1, 1), "world", vcol=True)], orient=False); p.col = np.array(col, float); return p


def _world(stage, plan, f, at):
    """骨格の座標の点 at → 世界。腰の骨が、姿勢と一緒に動かされた分も足す"""
    k = stage.rig.i["Pelvis"]; M = stage.rig.matrices(plan.D, plan.P, f, plan.root[f])[k]; return M[:, :3] @ (stage.rig.H[k] + plan.D[k, f].T @ (at - plan.P[k, f])) + M[:, 3]


def _solve(stage, plan, c):
    """カット c のボールを、動きのコマごとに世界の座標で決める。触れている間は素材の道筋、離れた後は物理（physics/ball.py）"""
    (a, b), q = plan.ball_cuts[c], plan.balls[c]; F = len(q["pos"]); clock = plan.motion_clock[a:b] - a; near = np.abs(clock[None] - np.arange(F)[:, None]).argmin(1) + a; X = np.array([_world(stage, plan, near[i], q["pos"][i]) for i in range(F)]); r = q["radius"]; R = np.tile(np.eye(3), (F, 1, 1)); fps = plan.fps; free = q.get("free"); n = F if free is None else int(np.clip(np.ceil(free["f"] - 1e-6), 0, F)); hold = np.zeros(F, bool); side = None
    for sd, L in (q.get("held") or {}).items():
        for s, e in L: hold[max(int(s * fps), 0):max(int(np.ceil(e * fps)), 0)] = True; side = side or sd
    ground = lambda i: stage.height(float(X[i, 0]), float(X[i, 1])); hand = None if side is None else [stage.rig.matrices(plan.D, plan.P, near[i], plan.root[near[i]])[stage.rig.i[f"Hand.{side}"]][:, :3] / np.cbrt(np.linalg.det(stage.rig.matrices(plan.D, plan.P, near[i], plan.root[near[i]])[stage.rig.i[f"Hand.{side}"]][:, :3])) for i in range(min(n + 1, F))]
    spin = lambda v: np.array([-v[1], v[0], 0.]) / r
    for i in range(1, min(n + 1, F)):      # 触れている間の向き：手に持てば手と一緒に、床の上なら転がる
        w = spin((X[i] - X[i - 1]) * fps); u = np.linalg.norm(w); R[i] = hand[i] @ hand[i - 1].T @ R[i - 1] if hand and hold[i] else physics.turn(w / u, u / fps) @ R[i - 1] if u > 1e-6 and X[i, 2] - ground(i) < r + .02 else R[i - 1]
        U, _, W = np.linalg.svd(R[i]); R[i] = U @ W      # 掛け重ねた丸めの分を落とす
    out = dict(pos=X, turn=R, free=None)
    if n < F:
        f = near[n]; o = _world(stage, plan, f, np.zeros(3)); v = (_world(stage, plan, f, free["v"]) - o) if n - free["f"] < 1.01 else (X[min(n + 1, F - 1)] - X[n]) * fps; low = X[n, 2] - ground(n) < r + .03; g = physics.Ball(X[n], v, spin(v) if low else (0, 0, 0), physics.Kind(radius=r), R[n]); field = getattr(stage, "_ball_field", None)
        if field is None: field = stage._ball_field = physics.Field.of(stage)
        out["pos"][n:], out["turn"][n:] = physics.fly(g, field, F - n, fps); out["free"] = dict(frame=n, speed=round(float(np.linalg.norm(v)), 2), bounces=g.hits, far=round(float(np.linalg.norm(g.p[:2] - X[n, :2])), 2), end_speed=round(float(np.linalg.norm(g.v)), 2), rest=g.rest)
        plan.report.setdefault("balls", []).append(dict(shot=c) | out["free"])
    return out


def where(stage, plan, f):
    """場面の f コマ目の (ボールの中心 世界 m, 半径 m, 向き (3,3))。ボールの無いカットでは None"""
    for c, ((a, b), q) in enumerate(zip(plan.ball_cuts, plan.balls)):
        if not a <= f < b or q is None: continue
        s = q.get("solved") or q.setdefault("solved", _solve(stage, plan, c)); x = plan.motion_clock[f] - a; i = int(np.clip(np.floor(x), 0, len(s["pos"]) - 1)); j = min(i + 1, len(s["pos"]) - 1); return s["pos"][i] + (s["pos"][j] - s["pos"][i]) * (x - i), q["radius"], slerp(s["turn"][i:i + 1], s["turn"][j:j + 1], np.array([x - i]))[0]
    return None


def place(R, has, at):
    """球 has を (中心, 半径, 向き) へ置いて描く"""
    R.add(has, V=has.V @ at[2].T + at[0]); R.show(NAME, True)


def draw(stage, plan, f):
    """場面の f コマ目に、素材のボールを置く。ボールの無いカットでは隠す"""
    at = where(stage, plan, f); has = getattr(stage, "_ball", None)
    if at is None:
        if has is not None: stage.R.show(NAME, False)
        return
    if has is None: has = stage._ball = part(at[1])
    place(stage.R, has, at)
