# Copyright (c) 2026 Lida
"""髪が当たる面。胸・首まわりと頭の表面（服・襟・リボンも含む）から、面までの距離の場を作る。棒の組み合わせでは、襟やリボンの出っぱりを表せない。"""
import numpy as np
from . import avoid
from .shape import filled, lost, of
from .tools import *
CELL = .008
GAP = .004   # 毛束の面と服のすき間
THIN = .012  # snug の髪の、中心線から面までの厚み。横に広い束なので、幅ではなく厚みで決める
OWN = .8     # snug の髪で、当たりを見る点に選ぶ、この列の重みの割合
SNUG = .045  # snug の髪が、場の中へ入ってよい深さの上限


class Field:
    """休止の骨格の座標で、面までの距離（外が正）を引く。bone と一緒に動く"""
    def __init__(s, bone, lo, D, turn=False): s.bone, s.lo, s.D, s.n, s.turn = bone, lo, D, np.array(D.shape) - 1.001, turn; s.flat, s.sy = D.ravel(), D.shape[2]; s.sx = s.sy * D.shape[1]; s.off = np.array([a * s.sx + b * s.sy + c for a in (0, 1) for b in (0, 1) for c in (0, 1)]); half = s.n * CELL / 2; m = lo + half; s.mid = m[[0, 2, 1]] if turn else m; s.far = (np.linalg.norm(half) + .13) ** 2   # 節の長さ（約 12cm）の分だけ広く見る
    def dist(s, p):
        """点の列 (…,3) の距離。箱の外は 0.1"""
        if s.turn: p = p[..., [0, 2, 1]]
        g = (p - s.lo) * (1 / CELL); ins = ((g >= 0) & (g <= s.n)).all(-1); o = np.full(g.shape[:-1], .1)
        if not ins.any(): return o
        g = g[ins]; i = g.astype(np.int64); f = g - i; x, y, z = f[:, 0], f[:, 1], f[:, 2]; k = i[:, 0] * s.sx + i[:, 1] * s.sy + i[:, 2]; v = s.flat[k[:, None] + s.off]; v = v[:, :4] * (1 - x)[:, None] + v[:, 4:] * x[:, None]; v = v[:, :2] * (1 - y)[:, None] + v[:, 2:] * y[:, None]; o[ins] = v[:, 0] * (1 - z) + v[:, 1] * z; return o


def lowered(rig, base):
    """腕を下げた姿勢 (回転, 位置, 効いている補正 {名前: 強さ})。袖のふくらみは腕の向きで変わるので、当たりを作るのに使う"""
    G = {f"UpperArm.{sd}": deg(X, np.array([-sg * 76.])) for sd, sg in (("L", 1), ("R", -1))}; D, P = rig.fk(G, np.zeros((1, 3))); return D[:, 0], P[:, 0], {k: float(np.ravel(v)[0]) for k, v in (base.drive(D) or {}).items()}


def _whole(p, memo):
    """部品の点・重み・いちばん効く骨の番号。体の面を場所ごとに何度も拾う間（fields）は、memo に残して使い回す"""
    if memo is not None and id(p) in memo: return memo[id(p)]
    V, W = filled(p); r = V, W, np.argmax([W[n] for n in W], 0)
    if memo is not None: memo[id(p)] = r
    return r


def samples(base, bones, cloth=False, at=None, memo=None):
    """選んだ骨が主に動かす面の上の点（髪・揺れる物・背中の羽は除く。cloth=True ならスカートは入れる）。at=(姿勢, 骨): その姿勢で動かした面を、骨の休止の座標へ戻す"""
    swing = {b for c in base.chains for b in c["bones"] if not (cloth and c["kind"] == "skirt")}; bones = bones | ({b for c in base.chains if c["kind"] == "skirt" for b in c["bones"]} if cloth else set()); o = []; w = np.array([(i, j, 4 - i - j) for i in range(5) for j in range(5 - i)]) / 4
    for p in base.parts.values():
        if not p.W or p.name in getattr(base, "helpers", ()) or all(m.role == "hair" for m in p.mats) or avoid.wing(p): continue
        q = lost(p); V, W, d = _whole(p, memo); k = list(W); good = np.array([n in bones and n not in swing for n in k])[d]; T = q["T"] if q else base.bare[0] if p is base.face and hasattr(base, "bare") else p.T; T = T[good[T].any(1)]      # 面を減らした服（sew/thin.py）は、減らす前の面で測る
        if not len(T): continue
        if at:
            (D, P, key), bone = at; u = np.arange(len(p.V)) if q else np.unique(T); x = p.V[u] + sum((d[u] * key[n] for n, d in p.keys.items() if key.get(n)), np.zeros((len(u), 3))); V = np.zeros_like(p.V)
            for n in k: i = base.rig.i[n]; V[u] += p.W[n][u, None] * ((x - base.rig.H[i]) @ D[i].T + P[i])
            i = base.rig.i[bone]; V[u] = (V[u] - P[i]) @ D[i] + base.rig.H[i]
            if q: V = np.concatenate([V, np.einsum("ij,ijx->ix", q["w"], V[q["at"]]) + q["off"]])
        o.append(np.einsum("sk,tkx->tsx", w, V[T]).reshape(-1, 3))
    return np.concatenate(o) if o else np.zeros((0, 3))


def _most(at, v, shape, empty):
    """ますごとの最大。番号を1列にすると、NumPy の速い道を通る"""
    o = np.full(int(np.prod(shape)), float(empty)); np.maximum.at(o, at, v.astype(float)); return o.reshape(shape)


def build(bone, S, lo, hi, axis, turn=False):
    """点の群れ S から、中の詰まった形を作って距離にする。axis: 縦の軸の (x, y)。面が開いていても（服の口など）中とみなす。turn: y と z を入れ替えて渡した時（腕のように横へ伸びる物）"""
    from scipy.ndimage import distance_transform_edt, gaussian_filter, maximum_filter
    n = np.ceil((hi - lo) / CELL).astype(int) + 1; S = S[((S >= lo) & (S <= hi)).all(1)]
    if len(S) < 200: return None
    q = S[:, :2] - axis; th = ((np.arctan2(q[:, 1], q[:, 0]) / (2 * np.pi)) % 1 * 72).astype(int) % 72; z = np.round((S[:, 2] - lo[2]) / CELL).astype(int); R = _most(th * n[2] + z, np.linalg.norm(q, axis=1), (72, n[2]), -np.inf); R[np.isneginf(R)] = np.nan; a = np.arange(72)
    for j in range(n[2]):
        k = np.isfinite(R[:, j]); R[:, j] = np.interp(a, a[k], R[k, j], period=72) if k.sum() > 12 else np.nan
    k = np.isfinite(R[0]); 
    if k.sum() < 4: return None
    R = np.stack([np.interp(np.arange(n[2]), np.flatnonzero(k), r[k], left=0, right=0) for r in R]); ij = np.round((S[:, :2] - lo[:2]) / CELL).astype(int); top = _most(ij[:, 0] * n[1] + ij[:, 1], S[:, 2], n[:2], -9.); top = maximum_filter(top, 3); far = distance_transform_edt(top < -1, return_distances=False, return_indices=True); top = top[far[0], far[1]]   # 点の無い所（首の中など）は、いちばん近い面の高さ
    X_, Y_, Z_ = np.meshgrid(*[lo[i] + np.arange(n[i]) * CELL for i in range(3)], indexing="ij"); dx, dy = X_ - axis[0], Y_ - axis[1]; t = (np.arctan2(dy, dx) / (2 * np.pi)) % 1 * 72; i0 = t.astype(int) % 72; f = t - np.floor(t); kz = np.broadcast_to(np.arange(n[2]), i0.shape); r = R[i0, kz] * (1 - f) + R[(i0 + 1) % 72, kz] * f; M = (np.hypot(dx, dy) <= r) & (turn | (Z_ <= top[..., None] + CELL / 2))
    if not M.any(): return None
    return Field(bone, lo, gaussian_filter((distance_transform_edt(~M) - distance_transform_edt(M)) * CELL + CELL / 2 * np.where(M, 1, -1), .8), turn)


_samples, _build = samples, build


def fields(rig, base):
    """[胸と首, 頭, 腰とスカート, 腹, 左右の肩・上腕（袖）・前腕・手] の場。背中の羽のような付け足しの物は入れない（髪の組ごとに選ぶ。avoid.py）。肩は鎖骨の骨と一緒に動く（胸の場にも休止の肩が入っているが、それは動かない）。スカートは休止の形のまま腰に付ける。同じ衣装のあいだは使い回す"""
    key = ("体と服", tuple(base.parts), len(base.chains)); old = getattr(base, "_field", None)
    if old and old[0] == key: return old[1]
    from ..core.spread import spread
    memo, jobs = {}, []; samples = lambda *a, **q: _samples(*a, memo=memo, **q); build = lambda *a: jobs.append(a)      # 先に面の点を全部拾い、形は最後にまとめて作る
    H = lambda n: rig.H[rig.i[n]]; w = H("UpperArm.L")[1] * 1.02; c = H("UpperChest"); top = base.height; o = []
    S = samples(base, {"Chest", "UpperChest", "Neck", "Shoulder.L", "Shoulder.R", "Axilla.L", "Axilla.R", "Spine"}); lo, hi = np.array([c[0] - .22, -w, H("Chest")[2] - .03]), np.array([c[0] + .24, w, H("Head")[2] - .004]); o.append(build("UpperChest", S, lo, hi, H("Neck")[:2] * [1, 0] + [.0, 0]))
    S = samples(base, {"Head"}); hc = base.landmarks.get("head_center", H("Head") + [0, 0, .07]); o.append(build("Head", S, np.array([hc[0] - .20, -.18, base.landmarks["chin"][2] - .03 if "chin" in base.landmarks else H("Head")[2]]), np.array([hc[0] + .20, .18, top + .02]), hc[:2] * [1, 0]))
    low = lowered(rig, base); c, z1 = H("Pelvis"), H("Spine")[2] + .04; S = samples(base, {"Pelvis", "Spine", "Chest", "UpperLeg.L", "UpperLeg.R"}, True); lo, hi = np.array([c[0] - .32, -.32, H("UpperLeg.L")[2] - .55 * of(rig).leg]), np.array([c[0] + .32, .32, z1]); o.append(build("Pelvis", S[S[:, 2] < z1], lo, hi, c[:2] * [1, 0]))
    z0, z1 = H("Spine")[2] - .03, H("Chest")[2] + .04; S = samples(base, {"Pelvis", "Spine", "Chest", "UpperChest"}, True); o.append(build("Spine", S, np.array([c[0] - .24, -.24, z0]), np.array([c[0] + .24, .24, z1]), H("Spine")[:2] * [1, 0]))   # 腹。体を反らす・ひねると胸と腰の間が開くので、間をつなぐ
    for sd, sg in (("L", 1), ("R", -1)):
        n = lambda *k: {x for x in rig.i if x.startswith(k) and x.endswith("." + sd)}; tip = max((rig.T[rig.i[x]][1] * sg for x in n("Middle", "Index")), default=H(f"Hand.{sd}")[1] * sg + .15) * sg
        for bone, use, a, b, over in (("Shoulder", n("Shoulder", "UpperArm", "Axilla") | {"UpperChest"}, H(f"Shoulder.{sd}") * .55 + H(f"UpperArm.{sd}") * .45, H(f"UpperArm.{sd}") + [0, sg * .03, 0], 0.), ("UpperArm", n("UpperArm", "Shoulder", "Axilla"), H(f"UpperArm.{sd}"), H(f"Forearm.{sd}"), .02), ("Forearm", n("Forearm", "Elbow"), H(f"Forearm.{sd}"), H(f"Hand.{sd}"), .01), ("Hand", n("Hand", "Thumb", "Index", "Middle", "Ring", "Little"), H(f"Hand.{sd}"), np.array([*H(f"Hand.{sd}")[:1], tip, H(f"Hand.{sd}")[2]]), .01)):
            y0, y1 = sorted((a[1] - sg * over, b[1])); use = {str(x) for x in use}; S = samples(base, use); S = np.concatenate([S, samples(base, use, at=(low, f"{bone}.{sd}"))]) if bone == "UpperArm" else S; S = S[(S[:, 1] > y0) & (S[:, 1] < y1)][:, [0, 2, 1]]; c = (a + b) / 2; o.append(build(f"{bone}.{sd}", S, np.array([c[0] - .16, c[2] - .18, y0]), np.array([c[0] + .16, c[2] + .16, y1]), c[[0, 2]], True))
    o = [x for x in spread(lambda a: _build(*a), jobs) if x is not None]; base._field = key, o; return o


class Guard:
    """髪の節を、体の面の外と、顔の横に保つための表。1コマごとの計算は engine/halo_sway.cpp"""
    def __init__(s, rig, base, chains, K, ok, scale):
        want = [avoid.heads(c) if c["kind"] == "hair" else () for c in chains]; own = fields(rig, base); more = avoid.fields(rig, base, [a for w in want for a in w]); s.F = own + more; s.i = [rig.i[f.bone] for f in s.F]; s.H = rig.H; w = widths(rig, base, chains); w = np.where([bool(c.get("snug")) for c in chains], np.minimum(w, THIN), w); s.hair = np.array([c["kind"] == "hair" for c in chains]); s.head = rig.i["Head"]; lm = base.landmarks; s.wall = "eye" in lm and "chin" in lm; A = np.where(ok[..., None], rig.H[K], 9.); B = np.where(ok[..., None], rig.T[K], 9.)
        p = np.stack([(A + B) / 2, B]); s.rows = [np.flatnonzero(s.hair & ok[:, m]) for m in range(K.shape[1])]; at = lambda v: [v[:, r, m] for m, r in enumerate(s.rows)]
        s.near = [at(np.minimum(w[:, None], f.dist(p) - .002)) if not f.turn else None for f in own] + [at(np.minimum(w[:, None], f.dist(p) - avoid.EASE)) for f in more]   # 休止ですでに近い所は、その近さまで許す
        ax = rig.H[rig.i["Pelvis"]] * [1, 0, 0]; q, s.off, s.lever = spots(rig, base, chains, K, s.rows, [f for f in own if f.bone in ("UpperChest", "Pelvis", "Spine") or f.bone.startswith("UpperArm")]); s.edge = [[np.minimum(GAP, f.dist(v) - .001) if f.bone == "Head" else np.minimum(GAP, f.dist(v) + (.02 if f.bone.startswith("Shoulder") else 9. if f.turn else .02 if f.bone == "UpperChest" else .01)) for v in q] for f in own] + [[np.minimum(GAP, f.dist(v) + .01) for v in q] for f in more]   # 肩と胸では、休止で服に入っている毛束も 2cm まで外へ出す。腕は姿勢で大きく動くので、休止（T字）の近さは見ない
        snug = np.array([bool(c.get("snug")) for c in chains])
        if snug.any():      # 組んだ形で服に当たっていないと確かめてある髪（halo/hair/sway.py）。場は服の飾りの間まで詰まった形なので、腕を下げた立ち姿で空いている分を、そのまま許す
            D, P, _ = lowered(rig, base)
            for f, E in zip(s.F, s.edge):
                i = rig.i[f.bone]; ease = avoid.EASE if hasattr(f, "of") else .001
                for m, r in enumerate(s.rows):
                    k = np.flatnonzero(snug[r])
                    if len(k): v = q[m][:, k]; E[m][:, k] = np.minimum(GAP, np.maximum(f.dist((v - P[i]) @ D[i] + rig.H[i]) - ease, -SNUG))
        s.home = [unit((v - ax) * [1, 1, 0] + 1e-9) for v in q]; y = p[..., 1]; half = .82 * of(rig).head[2]; s.lim = at(np.where(np.abs(y) > .025, np.minimum(np.abs(y) * .9, half), 0.)); s.side = at(np.sign(y))
        if s.wall: s.eye, s.chin = lm["eye"], lm["chin"]
        s.near = [np.stack([n[m] if n is not None and (hasattr(f, "of") or f.bone not in ("Pelvis", "Spine")) else np.full((2, len(rw)), -9.) for f, n in zip(s.F, s.near)]) for m, rw in enumerate(s.rows)]; s.edge = [np.stack([e[m] for e in s.edge]) for m in range(len(s.rows))]   # [節][場, 点, 列]
        for j, f in enumerate(more, len(own)):      # avoid に書いていない列は、その物をすり抜ける
            no = np.array([not any(f.of.startswith(a) for a in w) for w in want])
            for m, r in enumerate(s.rows): s.near[m][j][:, no[r]] = -9.; s.edge[m][j][:, no[r]] = -9.
        s.trunk = np.array([not hasattr(f, "of") and f.bone in ("UpperChest", "Pelvis", "Spine") for f in s.F]); s.mid = np.array([f.mid for f in s.F]) - rig.H[s.i]; s.far = np.array([f.far for f in s.F]); s.half = np.array([np.linalg.norm(f.n * CELL / 2) for f in s.F]); s.all = np.array([*s.i, s.head])
        ln = np.linalg.norm(rig.T[K] - rig.H[K], axis=2); s.reach = [np.maximum(np.linalg.norm(o, axis=2).max(0), 0) + ln[rw, m] if len(rw) else np.zeros(0) for m, (o, rw) in enumerate(zip(s.off, s.rows))]
    def fixed(s):
        """engine/halo_sway.cpp へ渡す、姿勢によらない表。列ごとの値は (節, …, 列) に並べ、髪でない列は 0 のまま"""
        n, M, N = len(s.F), len(s.rows), len(s.hair); ns = s.off[0].shape[0]; swap = lambda v, f: v[[0, 2, 1]] if f.turn else v
        def full(rows, *shape):
            o = np.zeros((M, *shape))
            for m, r in enumerate(s.rows):
                if len(r): o[m][..., r] = rows[m]
            return o
        v3 = lambda rows: np.stack([full([x[..., k] for x in rows], ns, N) for k in range(3)], -1)
        t = dict(mid=s.mid, flat=np.concatenate([f.flat for f in s.F]), fbase=np.r_[0, np.cumsum([f.D.size for f in s.F])[:-1]], lo=[f.lo for f in s.F], n=[f.n for f in s.F], H=[swap(h, f) for h, f in zip(s.H[s.i], s.F)], fsx=[f.sx for f in s.F], fsy=[f.sy for f in s.F], turn=[f.turn for f in s.F], trunk=s.trunk, far=s.far, half=s.half, head=s.H[s.head])
        t |= dict(edge=full(s.edge, n, ns, N), near=full(s.near, n, 2, N), off=v3(s.off), lever=full(s.lever, ns, N), home=v3(s.home), lim=full(s.lim, 2, N), side=full(s.side, 2, N), reach=full(s.reach, N))
        return t | (dict(eye=s.eye, chin=s.chin) if s.wall else {})


def _swinging(base, chains):
    """{部品の名前: 揺れる骨全部の重みの合計}。列を登録していない取り込み素体では、渡された列を使う"""
    names = {b for c in base.chains or chains for b in c["bones"]}
    return {p.name: sum(w for n, w in p.W.items() if n in names) for p in base.parts.values() if p.W and names.intersection(p.W)}


def _geom_weights(rig, base, bones, total, share=.5):
    """鎖の骨ごとの重みを休止Zから直接求める。リング重み均一化と衝突代表点を切り離す。
    となりの列と重みを分け合う髪（halo/hair/sway.py）では、この列の割合が share 以上の点だけを使う。total は _swinging"""
    from ..core.geom import chain_weights
    idx = [rig.i[b] for b in bones]; m = len(idx)
    if m == 0: return
    J = np.vstack([rig.H[idx[0]], rig.T[idx]])
    mono = np.all(np.diff(J[:, 2]) < -1e-6)
    st = [J[0, 2] + .012] + [(J[a, 2] + J[a + 1, 2]) / 2 for a in range(m)] if mono else None
    for p in base.parts.values():
        ws = [p.W[b] for b in bones if b in p.W]
        if not ws: continue
        own = sum(ws)
        if mono:
            k = np.flatnonzero((own > 1e-4) & (own >= share * total[p.name] - 1e-6))
            if not len(k): continue
            gw = chain_weights(["Head"] + list(bones), p.V[k, 2], st)
            yield p, k, {b: gw[b] for b in bones}
        else:
            yield p, np.arange(len(p.V)), {b: p.W[b] for b in bones if b in p.W}


def spots(rig, base, chains, K, rows, F, n=16):
    """毛束の面から、節ごとに n 点（半分は服に近い側から、残りは互いに離れた所から）を選ぶ → [休止の位置 (n, 行, 3)], [節の付け根からのずれ], [先をどれだけ動かすか]"""
    P, O, L = [], [], []
    total = _swinging(base, chains); by_chain = {a: list(_geom_weights(rig, base, chains[a]["bones"], total, OWN if chains[a].get("snug") else .5)) for rw in rows for a in rw}
    for m, rw in enumerate(rows):
        X = np.zeros((n, len(rw), 3)); lv = np.ones((n, len(rw)))
        for j, a in enumerate(rw):
            b = chains[a]["bones"][m]; i = K[a, m]; h = rig.H[i]; d = rig.T[i] - h; V = [p.V[k[gw[b] > .5]] for p, k, gw in by_chain[a] if b in gw]; V = np.concatenate(V) if V else np.zeros((0, 3)); u = (V - h) @ d / (d @ d) if len(V) else np.zeros(0); V = V[u > .2]
            if len(V) < 3: X[:, j] = rig.T[i]; continue
            q = [int(np.argmax(np.linalg.norm(V - V.mean(0), axis=1)))]; far = np.linalg.norm(V - V[q[0]], axis=1); near = np.min([f.dist(V) for f in F], 0) if F else np.zeros(len(V)); near = np.where(near < np.partition(near, len(V) // 3)[len(V) // 3] + 1e-4, 1., .0)
            for a_ in range(n - 1):
                if a_ < n // 2: g = far * near; q.append(int(g.argmax())); far = np.minimum(far, np.linalg.norm(V - V[q[-1]], axis=1)); continue
                q.append(int(far.argmax())); far = np.minimum(far, np.linalg.norm(V - V[q[-1]], axis=1))
            X[:, j] = V[q]; lv[:, j] = np.clip(1 / np.clip((V[q] - h) @ d / (d @ d), .4, 1), 1, 2)
        P.append(X); O.append(X - rig.H[K[rw, m]] if len(rw) else X); L.append(lv)
    return P, O, L


def widths(rig, base, chains):
    """髪の束の太さの半分（骨の軸から毛の点までの距離の中ほど）"""
    o = []; total = _swinging(base, chains); cloth = [filled(p) for p in base.parts.values() if p.W] if any(c.get("kind") != "hair" for c in chains) else []
    for c in chains:
        r = []
        if c.get("kind") == "hair":
            for p, k, gw in _geom_weights(rig, base, c["bones"], total):
                for b in c["bones"]:
                    if b in gw:
                        m = k[gw[b] > .6]
                        if len(m) > 8: i = rig.i[b]; a = rig.H[i]; d = rig.T[i] - a; u = np.clip((p.V[m] - a) @ d / (d @ d), 0, 1); r.append(np.linalg.norm(p.V[m] - a - u[:, None] * d, axis=1))
        else:
            for V, W in cloth:
                for b in c["bones"]:
                    if b in W:
                        k = W[b] > .6
                        if k.sum() > 8: i = rig.i[b]; a = rig.H[i]; d = rig.T[i] - a; u = np.clip((V[k] - a) @ d / (d @ d), 0, 1); r.append(np.linalg.norm(V[k] - a - u[:, None] * d, axis=1))
        o.append(float(np.percentile(np.concatenate(r), 60)) if r else .012)
    return np.clip(o, .006, .030)
