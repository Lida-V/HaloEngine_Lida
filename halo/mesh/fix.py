# Copyright (c) 2026 Lida
"""立ち姿の網目を直す操作。部品を番号でなく名前と場所で指すので、上流の形が少し変わっても当て直せる。

    [{"op":"join","part":"長手袋"}]                          重複した点を1つにし、つぶれた面を消す
    [{"op":"branch","part":"冠.金具"}]                       同じ面の重なりと、辺を3枚以上にしている余分な面を外す
    [{"op":"turn","part":"Body_NailGems","at":[[x,y,z],…]}]  at の面を含む、向きのそろったひとつながりを裏返す
    [{"op":"fill","part":"襟の縁"}]                          小さい穴をふさぐ。ふさぐと自分に食い込む・面が枝分かれする・陰影の向きと合わない穴は残す
    [{"op":"bones","part":"Halo_Hair"}]                      1点を動かす骨を、重みの大きい4本までにする
    [{"op":"paste","part":"袖"}]                             画像の離れた場所を指す角を直す（貼り違い。paste.py）。動かすのは画像の位置だけ
    [{"op":"shell","part":"プリーツ","keep":"first","least":0.15}]  厚みを付けた布で、裏が表へ突き抜けた所だけ、裏を表へ寄せて薄くする。keep 動かさない側（first 番号の若い側 ／ last）、least 残す厚み mm
    [{"op":"untangle","part":"腰布","spots":[[x,y,z,"smooth",0.6,2],…]}]
        場所 (x,y,z) から REACH 以内の、自分に食い込んだ折れをほどく。書いた順に当てる。あとの3つは、ほどき方（smooth となり合う点でならす ／ push 食い込んだ分だけ互いに押し離す ／ both 両方）、
        直す前の場所から点が動く上限 mm、動かす範囲を広げる輪の数
点の数と番号は変えない。表情で動く点は動かさない。"""
import copy

import numpy as np

from . import find, paste
from ..core.geom import follow_normals, normals, unit

NEED = {"join": {"part"}, "branch": {"part"}, "turn": {"part", "at"}, "fill": {"part"}, "bones": {"part"}, "paste": {"part"}, "shell": {"part", "keep", "least"}, "untangle": {"part", "spots"}}
HOW = ("smooth", "push", "both")
HOLE = .012           # ふさぐ穴の大きさの上限 m
REACH = .005          # untangle の1か所の半径 m
SLIM = .15            # shell で残す厚みの下限 mm。これより近いと、離れたカメラで表と裏がまだらに見える
TIMES = 30            # untangle のくり返しの上限
FLAP = 12             # 余分な面とみなす、ひとつながりの面の数の上限


def validate(ops):
    if not isinstance(ops, list): raise ValueError("mesh.json は操作の列で書いてください")
    for q in ops:
        o = q.get("op") if isinstance(q, dict) else None
        if o not in NEED: raise ValueError(f"mesh.json: 知らない操作 {o}。使えるのは {'・'.join(NEED)}")
        k = set(q) - {"op"}
        if miss := NEED[o] - k: raise ValueError(f"mesh.json: {o} に {'・'.join(sorted(miss))} がありません")
        if bad := k - NEED[o]: raise ValueError(f"mesh.json: {o} に使えない項目 {'・'.join(sorted(bad))}")
        if "at" in q and (np.ndim(q["at"]) != 2 or np.shape(q["at"])[1] != 3): raise ValueError(f"mesh.json: {o} の at は [[x,y,z],…] で書いてください")
        if o == "shell" and (q["keep"] not in ("first", "last") or not SLIM <= q["least"] <= 5): raise ValueError(f"mesh.json: shell の keep は first か last、least は {SLIM}〜5 mm です")
        for x in q.get("spots", []):
            if len(x) != 6 or x[3] not in HOW or not 0 < x[4] <= 5: raise ValueError(f"mesh.json: untangle の spots は [x, y, z, {'／'.join(HOW)}, 動く上限 mm（0〜5）, 輪の数] の列で書いてください")
    return ops


def apply(b, ops):
    """人物 b へ順に当てる。無い部品は飛ばす → {操作の番号: 直した数}"""
    done = {}; fresh = {}
    for i, q in enumerate(ops):
        n = q["part"]; p = b.parts.get(n)
        if p is None or not len(p.T): continue
        if n not in fresh: fresh[n] = b.parts[n] = copy.copy(p)      # 元の部品は書き換えない
        done[i] = OPS[q["op"]](fresh[n], q)
    return done


def trial(p, ops):
    """部品 p の写しへ当てる → 新しい部品"""
    p = copy.copy(p)
    for q in ops: OPS[q["op"]](p, q)
    return p


# ------------------------------------------------------------ 面の一覧
def _faces(p, T, mat, r=None):
    """面を入れ替える。四角面の一覧は、三角が2枚とも残った四角だけを残し、あとは三角のまま並べる。r 点の付け替え"""
    p.T, p.mat = T, mat; q = p.quads
    if q is not None:
        q = np.asarray([f for f in q if len(f) == 4 and min(f) >= 0], np.int64).reshape(-1, 4); p.quads = _requad(q if r is None else r[q], T)
    if hasattr(p, "faces"): p.faces = p.quads


def _requad(q, T):
    n = int(T.max()) + 2 if len(T) else 1; key = lambda a: (lambda s: (s[:, 0] * n + s[:, 1]) * n + s[:, 2])(np.sort(a, 1)); have = key(T); order = np.argsort(have, kind="stable"); s = have[order]; used = np.zeros(len(T), bool); keep = np.zeros(len(q), bool)
    q = np.where(q < n - 1, q, n - 2); hit = lambda k: (lambda i: np.where((i < len(s)) & (s[np.minimum(i, len(s) - 1)] == k), order[np.minimum(i, len(s) - 1)], -1))(np.searchsorted(s, k))
    for a, b, turn in (([0, 1, 2], [0, 2, 3], [0, 1, 2, 3]), ([0, 1, 3], [1, 2, 3], [1, 2, 3, 0])):       # 四角は、最初の点から割ると元の三角になる向きと始まりで書く
        x, y = hit(key(q[:, a])), hit(key(q[:, b])); g = np.flatnonzero((x >= 0) & (y >= 0) & (x != y) & ~keep); g = g[~used[x[g]] & ~used[y[g]]]; keep[g] = True; used[x[g]] = used[y[g]] = True; f, t = q[g][:, a], T[x[g]]; k = (t == f[:, :1]).argmax(1); back = t[np.arange(len(g)), (k + 1) % 3] != f[:, 1]; q[g] = q[g][:, turn]; q[g[back]] = q[g[back]][:, [0, 3, 2, 1]]
    rest = T[~used]; return np.concatenate([q[keep], np.c_[rest, np.full(len(rest), -1)]]).astype(np.int64)


# ------------------------------------------------------------ 点と面の掃除
def join(p, q):
    from ..core.tidy import tidy
    t = find.topo(p); r = find.twins(t); i = np.flatnonzero(r != np.arange(len(r))); n = 0
    if len(i):      # 重み・補正・法線がほとんど同じ点だけを、平均した値で1つにする
        far = np.zeros(len(r))
        for w in p.W.values(): far[i] = np.maximum(far[i], np.abs(np.asarray(w)[i] - np.asarray(w)[r[i]]) / .02)
        for k in p.keys.values(): far[i] = np.maximum(far[i], np.abs(np.asarray(k)[i] - np.asarray(k)[r[i]]).max(1) / 5e-5)
        i = i[far[i] < 1]; r = np.where(np.isin(np.arange(len(r)), i), r, np.arange(len(r))); n = len(i)
        c = np.bincount(r, minlength=len(r)).astype(float); mix = lambda a: _mean(np.asarray(a, float), r, c)
        if n: p.W = {k: mix(w) for k, w in p.W.items()}; p.keys = {k: mix(x) for k, x in p.keys.items()}; p.V = mix(p.V); p.N = None if p.N is None else unit(mix(p.N)); _faces(p, r[p.T], p.mat, r)
    t = find.topo(p); z = int(t.zero.sum())
    if not z: return n
    a = p.quads, getattr(p, "faces", None); p.quads = None
    if hasattr(p, "faces"): p.faces = None
    tidy(p); t = find.topo(p); dead = t.same; T, m = p.T[~dead], p.mat[~dead]; p.quads = a[0]
    _faces(p, T, m); return n + z - int(find.topo(p).zero.sum())


def _mean(a, r, c):
    out = np.zeros_like(a); np.add.at(out, r, a); return np.where((c > 0).reshape(-1, *[1] * (a.ndim - 1)), out / np.maximum(c, 1).reshape(-1, *[1] * (a.ndim - 1)), a)


def branch(p, q):
    first = None
    for _ in range(4):
        t = find.topo(p); e = np.flatnonzero(t.ec > 2); extra = t.extra & ~t.zero & ((t.N * t.N[t.twin]).sum(1) > 0); n = len(e) + int(extra.sum()); first = n if first is None else first
        if extra.any(): _faces(p, p.T[~extra], p.mat[~extra]); continue
        if not len(e): break
        # 2枚の面が共有する辺だけでつないだ塊。小さい塊を1つ（または2つ）外して、枝分かれが減り、開いた縁が増えない組を選ぶ
        c = find.Q.groups(len(p.T), t.pair[:, 0], t.pair[:, 1]); size = np.bincount(c); cut = np.zeros(len(p.T), bool); at = np.isin(t.he, e); own = {}
        for h, f in zip(t.he[at].tolist(), t.hf[at].tolist()): own.setdefault(h, set()).add(int(c[f]))
        for L in own.values():
            L = [k for k in L if size[k] <= FLAP and not cut[c == k].any()]; best = (0, None)
            for S in [(k,) for k in L] + [(a, b) for i, a in enumerate(L) for b in L[i + 1:]]:
                m = np.isin(c, S); h = np.bincount(t.he[np.isin(t.hf, np.flatnonzero(m | cut))], minlength=len(t.ec)); after = t.ec - h; gain = int((t.ec > 2).sum() - (after > 2).sum()); hole = int((after == 1).sum() - (t.ec == 1).sum())
                if gain > 0 and hole <= 0 and (gain, -m.sum()) > (best[0], -np.inf if best[1] is None else -best[1].sum()): best = gain, m
            if best[1] is not None: cut |= best[1]
        if not cut.any(): break
        _faces(p, p.T[~cut], p.mat[~cut])
    t = find.topo(p); return (first or 0) - int((t.ec > 2).sum())


def turn(p, q):
    t = find.topo(p); c = t.orient()[0]; d = np.linalg.norm(t.C[None] - np.asarray(q["at"], float)[:, None], axis=2); k = d.argmin(1)[d.min(1) < .002]
    if not len(k): return 0
    m = np.isin(c, c[k]); T = p.T.copy(); T[m] = T[m][:, ::-1]; _faces(p, T, p.mat)
    if p.N is not None: N = np.asarray(p.N, float).copy(); u = np.unique(T[m]); u = u[~np.isin(u, T[~m])]; G = normals(p.V, T, p.weld); u = u[(N[u] * G[u]).sum(1) < 0]; N[u] *= -1; p.N = N
    return int(m.sum())


def fill(p, q):
    t = find.topo(p); own, new = {}, []
    for h, f in zip(t.he.tolist(), t.hf.tolist()):
        if t.ec[h] == 1: own[h] = f
    for e in find.small(t):
        X = t.P[np.unique(t.E[e])]
        if np.linalg.norm(np.ptp(X, axis=0)) > HOLE or len(e) < 3: continue
        nxt = {}
        for h in e.tolist():       # 開いた縁を、面の向きと逆にたどる
            f = own[h]; g = t.G[f].tolist(); a, b = t.E[h].tolist(); k = next(k for k in range(3) if {g[k], g[(k + 1) % 3]} == {a, b}); nxt[g[(k + 1) % 3]] = (g[k], int(p.T[f, k]), f)
        s = next(iter(nxt)); x, ring, f = s, [], None
        while x in nxt: x, v, f = nxt.pop(x); ring.append(v)
        if x != s or len(ring) != len(e): continue
        if L := _ears(p.V[ring]): new.append(([tuple(ring[i] for i in q) for q in L], p.mat[f], np.linalg.norm(np.ptp(X, axis=0)) < 3e-4))      # 0.3 mm 未満の割れ目では、向きの食い違いは見えない
    # ふさいだ面が悪さをする穴は、ふさがずに残す
    for _ in range(4):
        if not new: return 0
        o = copy.copy(p); size = [len(f) for f, *_ in new]; own = np.repeat(np.arange(len(new)), size); m0 = len(p.T); _faces(o, np.r_[p.T, np.array([x for f, *_ in new for x in f], p.T.dtype)], np.r_[p.mat, np.repeat(np.array([m for _, m, _ in new], p.mat.dtype), size)])
        u = find.topo(o); c = find.own(u); e = u.ec[u.he] > 2; tiny = np.r_[np.zeros(m0, bool), np.repeat([x for *_, x in new], size)]; f = np.r_[c["i"], c["j"], u.hf[e], np.flatnonzero(find.turned(u).any(1) & ~tiny | u.zero)]; bad = np.unique(own[f[f >= m0] - m0])
        if not len(bad): p.T, p.mat, p.quads = o.T, o.mat, o.quads; hasattr(p, "faces") and setattr(p, "faces", o.quads); return len(new)
        new = [x for i, x in enumerate(new) if i not in set(bad.tolist())]
    return 0


def _ears(P):
    """縁の点の列 P を三角に分ける → [(番号, 番号, 番号)]。くぼんだ縁でも重ならないように、縁の平面へ写して、ほかの点を含まない出っ張った角から取る"""
    X = P - P.mean(0); a = np.linalg.svd(X, full_matrices=False)[2][:2]; U = X @ a.T; turn = lambda a, b, c: (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0]); s = sum(U[i - 1][0] * U[i][1] - U[i - 1][1] * U[i][0] for i in range(len(U))); U = U if s > 0 else U * [1, -1]; left, out = list(range(len(P))), []
    while len(left) > 3:
        best = None
        for k in range(len(left)):
            i, j, m = left[k - 1], left[k], left[(k + 1) % len(left)]; A = turn(U[i], U[j], U[m]); e = max(np.dot(U[i] - U[j], U[i] - U[j]), np.dot(U[j] - U[m], U[j] - U[m]), np.dot(U[m] - U[i], U[m] - U[i]))
            if A <= 1e-9 * e or any(turn(U[i], U[j], U[q]) > 0 and turn(U[j], U[m], U[q]) > 0 and turn(U[m], U[i], U[q]) > 0 for q in left if q not in (i, j, m)): continue
            if best is None or A / e > best[0]: best = A / e, k
        if best is None: return _zip(P)
        k = best[1]; out.append((left[k - 1], left[k], left[(k + 1) % len(left)])); left.pop(k)
    return out + [tuple(left)]


def _zip(P):
    """細い割れ目の縁を、いちばん鋭く閉じる角から順に閉じる → [(番号, 番号, 番号)]"""
    left, out = list(range(len(P))), []
    while len(left) > 3: X = P[left]; a, b = unit(np.roll(X, 1, 0) - X), unit(np.roll(X, -1, 0) - X); k = int((a * b).sum(1).argmax()); out.append((left[k - 1], left[k], left[(k + 1) % len(left)])); left.pop(k)
    return out + [tuple(left)]


def bones(p, q):
    i = find.many(p)
    if not len(i): return 0
    names = list(p.W); W = np.maximum(np.array([p.W[k] for k in names], float), 0); g = find.topo(p).g; M = np.zeros((len(names), g.max() + 1)); c = np.maximum(np.bincount(g), 1)
    for k in range(len(names)): M[k] = np.bincount(g, W[k], g.max() + 1) / c        # 縫い目の両側で、同じ骨を選ぶ
    o = np.argsort(-M[:, g[i]], axis=0, kind="stable")[:find.MOST]; keep = np.zeros((len(names), len(i)), bool); keep[o, np.arange(len(i))] = True; w = W[:, i] * keep; W[:, i] = w / np.maximum(w.sum(0), 1e-12); p.W = {k: W[a] for a, k in enumerate(names) if W[a].any()}; return len(i)


def stick(p, q):
    n = int(paste.wrong(p).sum()); i, x = paste.mend(p)
    if len(i): p.uv = np.array(p.uv); p.uv[i] = x
    return n - int(paste.wrong(p).sum())


# ------------------------------------------------------------ 厚みを付けた布
def layers(p, far=.0035):
    """表と裏の点の組 → (番号の若い側, もう片方)。厚み付けで作った布は、裏の点が決まった数だけ後ろの番号にある。管や帯のように、1つの点が表にも裏にもなる形と、見つからない物は None"""
    from scipy.spatial import cKDTree
    u = np.unique(p.T); N = normals(p.V, p.T, p.weld); s = u[np.linspace(0, len(u) - 1, min(len(u), 3000)).astype(int)]; d, j = cKDTree(p.V[u]).query(p.V[s], min(40, len(u))); j = u[j]; m = (d < far) & ((N[j] * N[s][:, None]).sum(2) < -.5) & (d > 5e-5)
    if not m.any(): return None
    k, c = np.unique(np.abs(j - s[:, None])[m], return_counts=True); k = int(k[c.argmax()]); used = np.zeros(len(p.V) + k, bool); used[u] = True; a = u[used[u + k]]; h = np.linalg.norm(p.V[a + k] - p.V[a], axis=1); a = a[(h < far) & (h < 1.6 * np.median(h))]; return (a, a + k) if len(a) > .3 * len(u) and np.isin(a, a + k).mean() < .25 else None


def shell(p, q):
    """裏が表へ突き抜けた所だけ、裏を表へ寄せる → 減った組の数"""
    L = layers(p)
    if L is None: return 0
    a, b = L if q["keep"] == "first" else L[::-1]; t = find.topo(p); c = find.own(t); n0 = len(c["i"]); D = p.V[b] - p.V[a]; h = np.linalg.norm(D, axis=1); least = np.minimum(q["least"] / 1000 / np.maximum(h, 1e-9), 1.); mate = np.full(t.n, -1); mate[t.g[b]] = t.g[b]; mate[t.g[a]] = t.g[b]; s, low = np.ones(t.n), np.ones(t.n); low[t.g[b]] = least; E = np.concatenate([t.E, t.E[:, ::-1]]); deg = np.maximum(np.bincount(E[:, 0], minlength=t.n), 1); best = n0, None
    for _ in range(14):
        if not best[0]: break
        x = mate[np.unique(t.G[np.r_[c["i"], c["j"]]])]; x = np.unique(x[x >= 0])
        if not len(x) or (s[x] <= low[x]).all(): break
        s[x] = np.maximum(s[x] * .6, low[x]); m = np.bincount(E[:, 0], s[E[:, 1]], t.n) / deg; s = np.minimum(s, .5 * s + .5 * m); s = np.maximum(s, np.where(low < 1, low, 0)); P = t.P.copy(); P[t.g[b]] = p.V[a] + D * s[t.g[b]][:, None]      # まわりへなめらかに広げる
        c = find.crossing(P[t.g], p.T, GA=t.G, skipA=~t.ok | t.zero, group=t.fcomp); k = c["length"] > find.TOUCH; c = {i: v[k] for i, v in c.items()}
        if len(c["i"]) < best[0]: best = len(c["i"]), P
    if best[1] is not None: move_points(p, t, best[1])
    return n0 - best[0]


# ------------------------------------------------------------ 折れをほどく
def still(t):
    """動かさない点（位置の番号ごと）：表情で動く点"""
    m = np.zeros(t.n, bool)
    for k, x in t.part.keys.items():
        if not k.startswith("Pose."): m[t.g[np.abs(np.asarray(x)).max(1) > 1e-5]] = True
    return m


class Patch:
    """場所 x から REACH 以内の折れの、まわりだけの小さな網目。P いまの場所、P0 直す前の場所（どちらも位置の番号ごと）"""
    def __init__(s, t, P, P0, x, move, rings, fixed, ok):
        q = P[t.G]; lo, hi = q.min(1), q.max(1); s.n0 = 0; f = np.flatnonzero(ok & (lo <= x + REACH).all(1) & (hi >= x - REACH).all(1)); s.t, s.move = t, move
        if not len(f): return
        c = find.crossing(P, t.G[f], GA=t.G[f], group=t.fcomp[f]); k = (c["length"] > find.TOUCH) & (np.linalg.norm((c["p0"] + c["p1"]) / 2 - x, axis=1) < REACH)
        if not k.any(): return
        hot = np.zeros(t.n, bool); hot[t.G[f[np.r_[c["i"][k], c["j"][k]]]]] = True
        for _ in range(rings): hot[t.E[hot[t.E].any(1)]] = True
        hot &= ~fixed; star = ok & hot[t.G].any(1)
        if not star.any(): return
        a, b = lo[star].min(0) - move, hi[star].max(0) + move; s.f = np.flatnonzero(ok & (lo <= b).all(1) & (hi >= a).all(1) & np.isin(t.fcomp, np.unique(t.fcomp[star]))); s.u, G = np.unique(t.G[s.f], return_inverse=True); s.G = G.reshape(-1, 3)
        s.start, s.P0, s.comp, s.on = P[s.u], P0[s.u], t.fcomp[s.f], hot[s.u]; at = np.full(t.n, -1); at[s.u] = np.arange(len(s.u)); e = np.flatnonzero((at[t.E] >= 0).all(1)); r = np.zeros(t.n, bool); r[t.E[t.ec == 1]] = True; rim, o, e = r[s.u], t.ec[e] == 1, at[t.E[e]]
        A, o = np.concatenate([e, e[:, ::-1]]), np.r_[o, o]; A = A[~rim[A[:, 0]] | o]; deg = np.bincount(A[:, 0], minlength=len(s.u)); s.A, s.deg, s.lone = A, np.maximum(deg, 1)[:, None], deg == 0      # 縁の点は、縁に沿った隣だけでならす
        s.c0 = s.cross(s.start); s.n0 = len(s.c0["i"]); s.bend0 = s.sharp(s.start)

    def cross(s, P):
        c = find.crossing(P, s.G, GA=s.G, group=s.comp); k = c["length"] > find.TOUCH; return {q: v[k] for q, v in c.items()}

    def normal(s, P): return unit(np.cross(P[s.G[:, 1]] - P[s.G[:, 0]], P[s.G[:, 2]] - P[s.G[:, 0]]))

    def sharp(s, P):
        """となりの面と折れ重なった組の数"""
        if not hasattr(s, "pair"): e = np.sort(np.concatenate([s.G[:, [0, 1]], s.G[:, [1, 2]], s.G[:, [2, 0]]]), 1); f = np.tile(np.arange(len(s.G)), 3); o = np.lexsort(e.T); e, f = e[o], f[o]; k = np.flatnonzero((e[1:] == e[:-1]).all(1)); s.pair = np.stack([f[k], f[k + 1]], 1)
        N = s.normal(P); return int(((N[s.pair[:, 0]] * N[s.pair[:, 1]]).sum(1) < -.5).sum())

    def mean(s, X): m = np.zeros_like(X); np.add.at(m, s.A[:, 0], X[s.A[:, 1]]); return np.where(s.lone[:, None], X, m / s.deg)

    def push(s, P, c, over=3e-5):
        """食い込んだ点を、相手の面の外まで戻す量。2枚で半分ずつ動く"""
        N = s.normal(P); D, w = np.zeros_like(P), np.zeros(len(P))
        for a, b in ((c["i"], c["j"]), (c["j"], c["i"])):
            A, n = P[s.G[a]], N[b]; d = np.einsum("kij,kj->ki", A - P[s.G[b, 0]][:, None], n); up = d > 0; one = up.sum(1) == 1; side = np.where(one, 1., -1.); m = np.where(one[:, None], up, ~up); v = np.abs(d) * m; v = np.where(m, v + over, 0) * .5; x = s.G[a].ravel(); np.add.at(D, x, (-side[:, None, None] * v[:, :, None] * n[:, None]).reshape(-1, 3)); np.add.at(w, x, m.ravel().astype(float))
        return D / np.maximum(w, 1)[:, None], w > 0

    def run(s, how, times=TIMES):
        """→ (残った組の数, 場所)。途中でいちばん良かった形を返す"""
        P, c, best = s.start.copy(), s.c0, (s.n0, s.start)
        for _ in range(times):
            if how != "smooth":
                D, hot = s.push(P, c); hot &= s.on
                for _ in range(4): D = np.where(hot[:, None], D, s.mean(D))
                P = np.where(s.on[:, None], P + D, P)
            if how != "push": P = np.where(s.on[:, None], P + .5 * (s.mean(P) - P), P)
            d = P - s.P0; L = np.linalg.norm(d, axis=1, keepdims=True); P = s.P0 + d * np.minimum(1, s.move / np.maximum(L, 1e-12)); c = s.cross(P); n = len(c["i"])
            if n < best[0] and s.sharp(P) <= s.bend0: best = n, P
            if not n and best[0] == 0: break
        return best


def move_points(p, t, P):
    """位置の番号ごとの新しい場所 P を部品へ入れる。動かない点の値は元のまま。指定した法線は、面の向きの変化に付いて行く"""
    d = (P - t.P)[t.g]; k = np.abs(d).max(1) > 0
    if not k.any(): return
    V = p.V + np.where(k[:, None], d, 0)
    if p.N is not None: a, b = normals(p.V, p.T, p.weld), normals(V, p.T, p.weld); N = np.asarray(p.N, float); m = np.abs(a - b).max(1) > 1e-9; N = N.copy(); N[m] = follow_normals(N[m], a[m], b[m]); p.N = N
    p.V = V


def untangle(p, q):
    """場所ごとに、まわりの折れをほどく → 減った組の数"""
    t = find.topo(p); fixed, ok = still(t), t.ok & ~t.zero; P = t.P.copy(); gone = 0
    for *x, how, move, rings in q["spots"]:
        s = Patch(t, P, t.P, np.asarray(x, float), move / 1000, rings, fixed, ok)
        if s.n0: n, Y = s.run(how); P[s.u] = Y; gone += s.n0 - n
    move_points(p, t, P); return gone


OPS = dict(join=join, branch=branch, turn=turn, fill=fill, bones=bones, paste=stick, shell=shell, untangle=untangle)
