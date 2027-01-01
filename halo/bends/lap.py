# Copyright (c) 2026 Lida
"""脚を上げたときに、前の布を太ももの上へ載せる補正を作る。

    python -m halo.bends.lap elyse_body63      # 素体の base.json の "lap" を読んで解き、pose.npz に残す（約30秒）
    base.json：{"lap": {"cloth": "Body_Skirt", "layers": {"Body_Skirt_Inner": 0.03}, "avoid": ["Elyse_InnerShorts"]}}
      cloth 載せる布、layers 一緒に動かす部品と、布からの距離の上限 m、avoid 脚の肌のほかに布が避ける部品
以後は素体を読むだけで、股を前へ曲げた角度に合わせて効く（45度までは変わらず、そこから90度・112度の形へ移る）。GLB にも入る。

左だけ・右だけ・両脚の3通りで、脚を少しずつ上げ、布の点と辺を脚の外へ押し出しながら、辺の長さを保つ（止まった布のつり合いを、角度ごとに解く）。
骨で動かした形からの差を休止の座標に戻し、股の前曲げの補正（halo/body/fix.py の hip_fwd。.L・.R と、両脚の時に足す .LR）の名前で返す。
布が滑り放題だと、計算の最後の桁の違いだけで、しわの折れる向きが分かれる。どのPCでも同じ形になるように、触れた布は肌と一緒に動かし（STICK）、位置を細かい刻みへそろえる（GRID）"""
import numpy as np

from ..core.geom import Tree, normals, unit, weld
from .cause import touch

FREE = 45.                # この角度までは、骨で動かした形のまま（歩き・走りの見た目は変わらない）
TURN = (90, 130)          # 補正を持つ角度（fix.py の hip_fwd と同じ）
FULL = 112.               # いちばん深い補正を、実際に合わせる角度。130度では太ももが腹に付き、布の入る所が無い
STEP = 3.                 # 脚を上げる刻み 度
GAP = .015                # 布と脚のすき間 m
OPEN = 7., 14.            # 残す形が避ける、脚を外へ開いた角度（跳ぶ・しゃがむと少し開く）
SHORT, LONG = .85, 1.05   # 辺の長さの範囲（倍）
TIMES = 40                # 1刻みでくり返す回数
DONE = 3                  # 残す形を、開いた脚の外へ出す回数
LAST = 8                  # 重なった部品を、最後に脚の外へ出す回数
HARD = 12                 # 1回の中で、辺の長さを直す回数
FLOW = .1                 # 1回で、動いた量をとなりとならす割合（布の張り）
PULL = .003               # 1回で、FREE の姿の垂れ方へ戻る割合（重さの代わり）
DEEP = .07                # これより深く入った点は、反対側へ出ないように動かさない m
WAIST = .055, .095        # 股の関節からの高さ m。下は動いてよい所、上は腰に留まった所（間はなだらかに）
UNDER = .003              # 布の下の部品（裏地）と、脚とのすき間 m
BACK = -.05, .01          # 股の関節からの前後 m。後ろは動かさない（動かすと、座る途中で後ろから下ばきが見える）
GRID = 2. ** -20          # 位置をそろえる刻み m（約1/1000 mm）。計算の最後の桁はPCで違い、放っておくと、しわの折れる向きまで変わる
CARRY = 20                # 触れていない所へ、動きを伝える回数
FEW = 4                   # 90度より深い所でくり返す回数。脚と腹がつかえて、解くほど形が決まらなくなる
STICK = .9                # 肌に触れた布が、肌の動きに付いて行く割合
SIDE = "L", "R"
LEG = "UpperLeg", "KneeBend", "LowerLeg"


def _rot(d): a = np.radians(d); c, s = np.cos(a), np.sin(a); return np.array([[[c, 0, -s], [0, 1, 0], [s, 0, c]]])      # 前（+x）へ上げる


class Skin:
    """骨で動かす計算。差 d（休止の座標）を足した形と、その点ごとの回し"""
    def __init__(s, rig, p):
        s.V = np.asarray(p.V, float); n = [k for k in p.W if np.any(p.W[k])]; s.b = [rig.i[k] for k in n]; w = np.stack([np.asarray(p.W[k], float) for k in n], 1); s.w = w / np.maximum(w.sum(1, keepdims=True), 1e-9); s.H = rig.H[s.b]

    def at(s, D, P): s.A = np.einsum("nb,bij->nij", s.w, D[s.b]); s.t = np.einsum("nb,nbi->ni", s.w, np.einsum("bij,nbj->nbi", D[s.b], s.V[:, None] - s.H) + P[s.b]); return s.t


def _edges(T): E = np.unique(np.sort(np.concatenate([T[:, [0, 1]], T[:, [1, 2]], T[:, [2, 0]]]), 1), axis=0); return E[E[:, 0] != E[:, 1]].T


def mean_of(d, p):
    """縫い目で分かれた、同じ場所の点を同じだけ動かす"""
    g = weld(p.V, 1e-5); c = np.bincount(g); return np.stack([(np.bincount(g, d[:, k]) / c)[g] for k in range(3)], 1)


def _clear(V, F, N, x, gap, i, j, free):
    """点と、辺のまん中を脚の外へ出す（布の面は太ももより粗いので、点だけだと面が中へ入る）→ (点, 点の高さ)"""
    y, r = _out(V, F, x, gap, N); x = x + (y - x) * free; m = (x[i] + x[j]) / 2; k = np.flatnonzero(free[i, 0] + free[j, 0] > 0); y, _ = _out(V, F, m[k], gap, N); q = np.abs(y - m[k]).max(1) > 0; k, d = k[q], (y - m[k])[q]
    if len(k): a = np.r_[i[k], j[k]]; w = np.bincount(a, minlength=len(x)); x = x + np.stack([np.bincount(a, np.r_[d[:, c], d[:, c]], len(x)) for c in range(3)], 1) / np.maximum(w, 1)[:, None] * free
    return x, r


def _facing(V, F):
    """点ごとの外向き（まわりの面の向きを、角の大きさで重み付け）"""
    c = V[F]; n = unit(np.cross(c[:, 1] - c[:, 0], c[:, 2] - c[:, 0])); out = np.zeros_like(V)
    for k in range(3): a, b = unit(c[:, (k + 1) % 3] - c[:, k]), unit(c[:, (k + 2) % 3] - c[:, k]); w = np.arccos(np.clip((a * b).sum(1), -1, 1)); out += np.stack([np.bincount(F[:, k], n[:, q] * w, len(V)) for q in range(3)], 1)
    g = weld(V, 1e-5); return unit(np.stack([np.bincount(g, out[:, q])[g] for q in range(3)], 1))


def _pull(x, ropes):
    """辺の長さを SHORT〜LONG 倍に保つ（x を書き換える）。縮みも止めないと、布が太ももの上へ広がらず、しわくちゃに集まる"""
    for _ in range(HARD):
        for i, j, lo, hi, a, b in ropes: e = x[j] - x[i]; l = np.sqrt((e * e).sum(1)); e *= ((l - np.clip(l, lo, hi)) / np.maximum(l, 1e-9))[:, None]; x[i] += e * a; x[j] -= e * b


def _colors(i, j, m):
    """辺を、同じ点を2度使わない組に分ける"""
    used = [set() for _ in range(m)]; c = np.empty(len(i), int)
    for k, (a, b) in enumerate(zip(i.tolist(), j.tolist())):
        n = 0
        while n in used[a] or n in used[b]: n += 1
        c[k] = n; used[a].add(n); used[b].add(n)
    return [np.flatnonzero(c == n) for n in range(c.max() + 1)]


def _out(V, F, x, gap, N):
    """脚 (V, F) から gap m 以内か中にある点を、外へ gap m の所まで出す → (点, 脚の面からの高さ。中は負)
    N は脚の点ごとの向き。面の向きで中と外を決めると、辺の真上の点は、どちらの面を選ぶかがPCで変わり、判定もひっくり返る"""
    f, b, y, _ = touch(V, F, x); n = (N[f] * b[..., None]).sum(1); s = ((x - y) * n).sum(1); r = np.linalg.norm(x - y, axis=1) * np.where(s < 0, -1, 1); k = (r < gap) & (r > -DEEP); far = np.abs(r) > 1e-5; v = np.where(far[:, None], (x - y) / np.where(far, r, 1)[:, None], unit(n))
    out = x.copy(); out[k] = (y + v * gap)[k]; return out, r


def _even(x): return np.round(x / GRID) * GRID


def lift(rig, deg, wide=0., up="LR"):
    """up の脚を前へ deg 度上げ、外へ wide 度開いた姿勢"""
    G = {}
    for k, s in zip(SIDE, (1, -1)):
        if k in up: a = np.radians(s * wide); c, q = np.cos(a), np.sin(a); G[f"UpperLeg.{k}"] = np.array([[c, -q, 0], [q, c, 0], [0, 0, 1.]]) @ _rot(deg)
    D, P = rig.fk(G, np.zeros((1, 3))); return D[:, 0], P[:, 0]


def legs(base, extra=()):
    """ぶつかる相手（脚の肌と、extra の部品）→ [(動かす計算, 面)]"""
    out = []
    for n in (base.face.name, *extra):
        p = base.parts[n]; w = sum(np.asarray(p.W.get(f"{k}.{s}", np.zeros(len(p.V)))) for k in LEG for s in SIDE) + np.asarray(p.W.get("Pelvis", np.zeros(len(p.V)))); T = p.T[(w[p.T] > .5).all(1)]
        if len(T): out.append((Skin(rig=base.rig, p=p), T))
    return out


def solve(base, cloth, layers=None, extra=(), say=lambda *a: None):
    """左だけ・右だけ・両脚を上げた形を別々に解いて、補正の名前に分ける（両脚の分 .LR は、左右の和との差）→ {部品: {補正の名前: 差 (n,3)}}"""
    one = {up: drape(base, cloth, layers, extra, up, say) for up in ("L", "R", "LR")}; u = (FULL - TURN[0]) / (TURN[1] - TURN[0]); keys = {}
    for n in one["LR"]:
        q = {up: {TURN[0]: x[n][TURN[0]], TURN[1]: (x[n][FULL] - (1 - u) * x[n][TURN[0]]) / u} for up, x in one.items()}      # 90度と130度の補正を混ぜた時に、FULL の形になるように
        keys[n] = {f"Pose.hip_fwd{a}.{up}": q[up][a] if up != "LR" else q[up][a] - q["L"][a] - q["R"][a] for up in q for a in TURN}
    return keys


def drape(base, cloth, layers, extra, up, say):
    """cloth 載せる布の部品。layers {部品: 前後にずれていても連れて動く距離 m}。extra 脚のほかに、布が避ける部品（下ばき）
    up 上げる脚 → {部品: {角度: 差 (n,3)}}"""
    p, rig = base.parts[cloth], base.rig; sk = Skin(rig, p); g = weld(p.V, 1e-5); m = g.max() + 1; first = np.unique(g, return_index=True)[1]; c = np.bincount(g, minlength=m)[:, None]; mean = lambda x: np.stack([np.bincount(g, x[:, k], m) for k in range(3)], 1) / c
    E = np.unique(np.sort(np.concatenate([g[p.T[:, [0, 1]]], g[p.T[:, [1, 2]]], g[p.T[:, [2, 0]]]]), 1), axis=0); E = E[E[:, 0] != E[:, 1]]; i, j = E.T; L = np.linalg.norm(sk.V[first][i] - sk.V[first][j], axis=1); deg = np.maximum(np.bincount(i, minlength=m) + np.bincount(j, minlength=m), 1)[:, None]
    hip = max(rig.H[rig.i[f"UpperLeg.{s}"]][2] for s in SIDE); hold = np.clip((sk.V[first][:, 2:] - hip - WAIST[0]) / (WAIST[1] - WAIST[0]), 0, 1); hold = np.maximum(hold, np.clip((BACK[1] - sk.V[first][:, :1] + rig.H[rig.i["UpperLeg.L"]][0]) / (BACK[1] - BACK[0]), 0, 1))      # 腰に付いた所と後ろは動かさない
    body = legs(base, extra); out = {}; near = {n: _over(base.parts[n], p, r) for n, r in (layers or {}).items()}; soft = {n: Skin(rig, base.parts[n]) for n in near}; ends = {n: _edges(base.parts[n].T) for n in near}; rest = {n: {} for n in near}; turn = *TURN[:-1], FULL; add = lambda k, x: np.stack([np.bincount(k, x[:, q], m) for q in range(3)], 1)
    free = 1 - hold[:, 0]; ropes = []
    for q in _colors(i, j, m):         # 点を共有しない辺ごとに、順に直す（まとめて平均するより、ずっと早く伸びが取れる）
        k = free[i[q]] + free[j[q]]; q, k = q[k > 1e-6], k[k > 1e-6]; ropes.append((i[q], j[q], SHORT * L[q], LONG * L[q], (free[i[q]] / k)[:, None], (free[j[q]] / k)[:, None]))
    D, P = lift(rig, FREE, up=up); sk.at(D, P); hang = sk.t[first].copy(); x = hang; old = None
    for a in sorted({*np.arange(FREE + STEP, max(turn), STEP).tolist(), *map(float, turn)}):
        D, P = lift(rig, a, up=up); sk.at(D, P); S, A = sk.t[first], sk.A[first]; x = x * (1 - hold) + S * hold
        def legs_at(wide):
            at = lift(rig, a, wide, up); V = [b.at(*at) for b, _ in body]; o = np.cumsum([0, *map(len, V)]); V = _even(np.concatenate(V)); F = np.concatenate([T + k for (_, T), k in zip(body, o)]); return V, F, _facing(V, F)
        V, F, N_ = leg_ = legs_at(0.)
        if old is not None:                # 太ももに触れている布は、肌と一緒に動く（まさつ）。滑り放題だと、しわの折れる向きがわずかな差で変わる
            f, b, y, _ = touch(old, F, x); c_ = np.clip(2 - np.linalg.norm(x - y, axis=1) / GAP / 1.5, 0, 1)[:, None]; go = ((V[f] - old[f]) * b[..., None]).sum(1) * c_; u = go
            for _ in range(CARRY): u = go + ((add(i, u[j]) + add(j, u[i])) / deg) * (1 - c_)      # 触れていない所は、となりの動きをならして受け継ぐ
            x = x + u * STICK * (1 - hold)
        old = V; x = was = _even(x)
        for k in range(TIMES if a <= TURN[0] else FEW):
            u = x - was; x = x + (FLOW * ((add(i, u[j]) + add(j, u[i])) / deg - u) + (hang - x) * PULL) * (1 - hold)
            _pull(x, ropes)
            x, r = _clear(*leg_, x, GAP, i, j, 1 - hold); x = _even(x)
        if a in turn:
            near_legs, keep = [legs_at(w) for w in OPEN], x          # 開いた脚も避けるのは、残す形だけ。次の角度へは持ち越さない（持ち越すと、形が1つに決まらない）
            for _ in range(DONE):
                x = x.copy(); _pull(x, ropes)
                for leg_ in near_legs: x, r = _clear(*leg_, x, GAP, i, j, 1 - hold)
                x = _even(x)
            d = np.linalg.solve(A, (x - S)[..., None])[..., 0]
            l = np.linalg.norm(x[j] - x[i], axis=1) / np.maximum(L, 1e-6); say(f"{up} {a:.0f}度　中に残った点 {int(((r < 0) & (r > -DEEP)).sum())}/{m}　いちばん動いた点 {np.linalg.norm(d, axis=1).max() * 1e3:.0f} mm　辺の伸び 99% {np.quantile(l, .99):.2f} 倍"); out[a] = d[g]; N = normals(x[g], p.T, p.weld)
            for n, (i_, f, w, h) in near.items():         # 重なった部品は、布の面からの高さを保って付いていく
                z = soft[n]; z.at(D, P); go = np.einsum("nk,nkj->nj", w, x[g][p.T[f]]) + unit(np.einsum("nk,nkj->nj", w, N[p.T[f]])) * h[:, :1]
                q_ = z.t.copy(); q_[i_] += (go - z.t[i_]) * h[:, 1:]; on = np.zeros((len(q_), 1)); on[i_] = h[:, 1:]
                for leg_ in near_legs * LAST: q_ = _even(_clear(*leg_, q_, UNDER, *ends[n], on)[0])
                q_ = np.linalg.solve(z.A, (q_ - z.t)[..., None])[..., 0]; rest[n][a] = mean_of(q_, base.parts[n])
            x = keep
    return {cloth: out, **rest}


def _over(q, p, far):
    """部品 q のうち、布 p から far m 以内にある点 → (点, 布の面, 混ぜる割合, [布の面からの高さ, 効き])"""
    T = Tree(np.asarray(p.V, float), p.T); y, f = T.near(np.asarray(q.V, float)); N = normals(p.V, p.T, p.weld); r = np.linalg.norm(q.V - y, axis=1); i = np.flatnonzero(r < far); f = f[i]; v = p.V[p.T[f]]
    e, g, o = v[:, 1] - v[:, 0], v[:, 2] - v[:, 0], y[i] - v[:, 0]; a, b, c, s, t = (e * e).sum(1), (e * g).sum(1), (g * g).sum(1), (o * e).sum(1), (o * g).sum(1); k = np.maximum(a * c - b * b, 1e-18); u, w = (c * s - b * t) / k, (a * t - b * s) / k; W = np.clip(np.c_[1 - u - w, u, w], 0, 1); W /= W.sum(1, keepdims=True)
    n = unit(np.einsum("nk,nkj->nj", W, N[p.T[f]])); h = ((q.V[i] - y[i]) * n).sum(1); w = np.clip(2 - 2 * r[i] / far, 0, 1); return i, f, W, np.c_[h, w]


def shade(base, q, least=1.):
    """載せた布の陰影の向き（Part.nkeys）を、載せた形に合わせる。骨の回転を混ぜた向きのままだと、しわの影がずれ、裏地を奥へずらす処理（Material.behind）も裏と表を取り違える。
    素体を読むたびに作る（約0.1秒）"""
    from ..body import drive
    from ..body.turn import gap
    from ..core.geom import follow_normals
    r = base.rig; u = (FULL - TURN[0]) / (TURN[1] - TURN[0]); names = [f"Pose.hip_fwd{a}" for a in TURN]
    for n in (q["cloth"], *(q.get("layers") or {})):
        p = base.parts[n]
        if any(f"{k}.{s}" not in p.keys for k in names for s in ("L", "R", "LR")): continue
        g = p.weld if p.weld is not None else weld(p.V, 1e-6); n0 = normals(p.V, p.T, g); own = lambda X: normals(X, p.T, g) if p.N is None else follow_normals(unit(p.N), n0, normals(X, p.T, g)); d = {}
        for up in ("L", "R", "LR"):
            x = []
            for a in (TURN[0], FULL): D, P = lift(r, a, up=up); w = {k: float(np.ravel(v)[0]) for k, v in drive(r, D[:, None]).items()}; x.append(gap(p, r, D[:, None], P[:, None], w, g, own)[0])
            d[up] = dict(zip(names, (x[0], (x[1] - (1 - u) * x[0]) / u)))
        nk = dict(p.nkeys or {})
        for up, x in d.items():
            for k, v in x.items():
                if up == "LR": v = v - d["L"][k] - d["R"][k]
                i = np.flatnonzero(np.linalg.norm(v, axis=1) > np.radians(least)); nk[f"{k}.{up}"] = (i, v[i])
        p.nkeys, p.nform = nk, True      # nform は描画（core/render.py の Shape.turn）が読む


def main(name, say=print):
    from ..core.base import Base, save_pose
    b = Base(name); q = b.info["lap"]; keys = solve(b, q["cloth"], q.get("layers"), q.get("avoid", ()), say)
    for n, p in b.parts.items():       # ほかの姿勢の補正は、そのまま残す
        old = {k: v for k, v in p.keys.items() if k.startswith("Pose.") and k not in keys.get(n, {})}
        if old: keys[n] = {**old, **keys.get(n, {})}
    say(save_pose(name, keys))


if __name__ == "__main__":
    import sys
    main(sys.argv[1])
