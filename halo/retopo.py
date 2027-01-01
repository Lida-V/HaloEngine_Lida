# Copyright (c) 2026 Lida
"""網目の張り直し：細かく不規則な網目を、流れのそろった四角の網目に置き換える。人物・靴・物のどれにも使う。

流れはAIが決め、間を埋めて元の表面に沿わせる作業を道具が受け持つ。結果は halo/poly.py の Poly なので、そのまま押し出す・切る・直すへ続けられる。

    python -m halo.retopo 手順.json          張り直して、元の形・張り直した形・面の流れを同じ向きで並べて描く

手順.json
  source   元の形。.glb、.npz（V 点・T 三角）、.json（halo model の手順）。人物の素体は "base:名前"（肌）、"base:名前/部品"（服など）
  hide     [[最小],[最大]] の箱の一覧。中の三角は無いものとして扱う（別に作る所、重なった布など）
  tubes    筒の一覧。1つの筒は
    rings    輪を通す所 [{"at": [x,y,z], "normal": [x,y,z]}, …]。at は形の内側の点、normal は筒の進む向き（省くと、輪の並びの道すじから決める）。曲がる所では少しずつ傾ける
             平らでない縁（靴底の縁、襟ぐり）には "line": [[x,y,z], …] を足す。一周のおおよその位置を4点以上で書く。"snap": .006 で、その近くのいちばん折れた所へ寄せる
    rows     輪と輪の間の段の数（1つの数か、間ごとの一覧）
    n        一周の列の数。端をふさぐ（cap）なら偶数
    start    1列目の向き
    rails    角に沿わせる線 [{"line": [[x,y,z], …], "snap": .006}, …]。列がこの線をたどる。snap m の中でいちばん折れた所へ寄せる
    cap      ふさぐ端 ["始め", "終わり"]。四角の格子で埋める
    steps    この筒だけに行う面の操作。左右の写し ["mirror", {"axis": "y"}] など
    reach    輪の中心から見る距離 m。ほかの部品まで拾うときに小さくする
    name     筒の名前。面の名前にもなる。分かれ目（branches）で使う
    look     "外"（外側から中心へ見る。始めの値）か "内"（中心から外へ見る。隣の筒とくっつきそうな指・脚に使う）
  branches 筒の終わりが、2本以上の筒に分かれる所。{"from": "腰", "to": ["左脚", "右脚"]} と書くと、間を四角だけで埋める。書き方は halo/retopo_branch.py の先頭
  steps    続けて行う面の操作（halo/poly.py の手順）。["fit", {"sel": …, "most": .01}] は、選んだ面の点を元の表面へ寄せる
  view     図の向き {"yaws": [0, 60], "pitch": 12, "color": "#a9805a"}。向きごとに見下ろす角度を変えるなら "yaws": [[0, 60], [90, -20]]。"smooth" は、この角度より折れた角で陰影を分ける（始めは 40。列の少ない指などは 70）
輪ごとに、外側から中心へ光線を当てて表面を読む。内側に重なった面や、中の空洞は拾わない。中心から見て折れ返る形（深いひだ）は、筒を分けるか steps で足す。枝分かれは branches に書く。
単位は m。測った差は壊れていないかの確認で、採否は図を見て決める。"""
import inspect, json
from pathlib import Path
import numpy as np
from . import poly
from .core.geom import Material, Part, Tree, lin, unit
from .poly import Poly


def load(src, folder=Path(".")):
    """元の形を読む → 点・三角"""
    if isinstance(src, (tuple, list)): return np.asarray(src[0], float), np.asarray(src[1], np.int64)
    if str(src).startswith("base:"):
        from .core.base import Base
        n, _, k = str(src)[5:].partition("/"); b = Base(n)
        if k and k not in b.parts: raise ValueError(f"素体 {n} に部品「{k}」がありません（あるのは {'、'.join(b.parts)}）")
        f = b.parts[k] if k else b.face; return f.V, f.T
    p = Path(src) if Path(src).is_absolute() else Path(folder) / src
    if not p.is_file(): raise ValueError(f"元の形がありません: {p}")
    if p.suffix == ".npz": z = np.load(p); return z["V"].astype(float), z["T"].astype(np.int64)
    if p.suffix == ".json": L = poly.build(p); o = np.cumsum([0] + [len(x.V) for x in L]); return np.concatenate([x.V for x in L]), np.concatenate([x.T + k for x, k in zip(L, o)])
    if p.suffix == ".glb":
        from .core.glb import Glb
        g = Glb(p); W = g.globals()[0]; V, T, o = [], [], 0
        for i, n in enumerate(g.j["nodes"]):
            if "mesh" not in n: continue
            for q in g.j["meshes"][n["mesh"]]["primitives"]:
                if q.get("mode", 4) != 4: continue
                v = np.asarray(g.acc(q["attributes"]["POSITION"]), float).reshape(-1, 3); t = np.asarray(g.acc(q["indices"]), np.int64).reshape(-1, 3) if "indices" in q else np.arange(len(v)).reshape(-1, 3); V.append((np.c_[v, np.ones(len(v))] @ np.asarray(W[i]).T)[:, [2, 0, 1]]); T.append(t + o); o += len(v)      # 上が +Y・正面が +Z → 上が +Z・正面が +X
        return np.concatenate(V), np.concatenate(T)
    raise ValueError(f"元の形は .npz・.glb・.json にしてください: {p.name}")


K = 360


def shoot(tree, O, D, far): return tree.ray(O, np.asarray(D) + 0., far)      # 向きの -0 を +0 にする。-0 のまま面の境にちょうど乗ると、共通の光線の計算が外れと判定する


def ring_height(tree, c, m, start, reach, line, snap=0.):
    """縁の線を、輪の平面からの高さ (K,) に直す。snap m の中で、上下に見ていちばん折れた高さへ寄せる"""
    from scipy.ndimage import gaussian_filter1d, median_filter
    u = unit(start - np.dot(start, m) * m); v = np.cross(m, u); L = np.asarray(line, float) - c; a = np.arctan2(L @ v, L @ u) % (2 * np.pi); o = np.argsort(a); g = np.arange(K) * 2 * np.pi / K; h = np.interp(g, a[o], (L @ m)[o], period=2 * np.pi)
    if not snap: return h
    e = np.linspace(-1.5 * snap, 1.5 * snap, 25); P = np.stack([section(tree, c, m, start, reach, h + x)[0] for x in e], 1); w = 3; b = np.full((K, 25), -1.); x, y = unit(P[:, w:-w] - P[:, :-2 * w]), unit(P[:, 2 * w:] - P[:, w:-w]); b[:, w:-w] = np.arccos(np.clip((x * y).sum(2), -1, 1)) - .5 * (e[w:-w] / snap) ** 2; b[:, np.abs(e) > snap] = -1; return h + gaussian_filter1d(median_filter(e[b.argmax(1)], 21, mode="wrap"), 4, mode="wrap")


def section(tree, c, m, start, reach, h=0., look="外"):
    """中心 c・向き m の平面（h: 角度ごとの、平面からの高さ）で、外側（look="内" なら中心）から見た輪郭 → 角度の順の点 (K,3)、当たった割合"""
    k = K; c0 = c; c = c + np.broadcast_to(np.asarray(h, float), (k,))[:, None] * m; u = unit(start - np.dot(start, m) * m); v = np.cross(m, u); a = np.arange(k) * 2 * np.pi / k; d = np.cos(a)[:, None] * u + np.sin(a)[:, None] * v; r = shoot(tree, c, d, reach)[0] if look == "内" else reach - shoot(tree, c + d * reach, -d, reach)[0]; ok = np.isfinite(r) & (r > 1e-6)
    if ok.any(): from scipy.ndimage import median_filter; f = median_filter(np.interp(np.arange(k), np.flatnonzero(ok), r[ok], period=k), k // 12 | 1, mode="wrap"); ok &= np.abs(r - f) < .3 * f      # すき間を抜けて反対側に当たった光線は使わない
    if ok.sum() < k * .3: raise ValueError(f"輪 {np.round(c0, 3).tolist()} の周りに面が見つかりません（{ok.mean():.0%}）。at が形の内側にあるか、normal の向きを確かめてください")
    P = c + d * np.where(ok, r, 0)[:, None]; x = np.arange(k); P = np.stack([np.interp(x, x[ok], P[ok, i], period=k) for i in range(3)], 1); return P, float(ok.mean()), (u, v)      # 当たらない所は、両側をまっすぐつなぐ


def cross(line, c, m):
    """折れ線が平面を横切る点（中心にいちばん近い物）。横切らなければ None"""
    L = np.asarray(line, float); h = (L - c) @ m; i = np.flatnonzero(h[:-1] * h[1:] <= 0)
    if not len(i): return None
    t = h[i] / np.where(h[i] == h[i + 1], 1, h[i] - h[i + 1]); q = L[i] + (L[i + 1] - L[i]) * t[:, None]; return q[np.linalg.norm(q - c, axis=1).argmin()]


def tube(tree, rings, rows=4, n=16, start=(1, 0, 0), rails=(), cap=(), reach=None, name="面", look="外", _ends=(None, None)):
    """輪の並びから筒を張る → Poly、記録。_ends は分かれ目につながる端の、列ごとの位置（一周の割合）"""
    from scipy.interpolate import PchipInterpolator
    if len(rings) < 2: raise ValueError("rings は2つ以上書いてください")
    A = np.array([r["at"] for r in rings], float); way = np.gradient(A, axis=0); M = unit(np.array([r.get("normal", w) for r, w in zip(rings, way)], float)); rows = [rows] * (len(rings) - 1) if np.ndim(rows) == 0 else list(rows)
    if len(rows) != len(rings) - 1: raise ValueError(f"rows の数 {len(rows)} が、輪の間の数 {len(rings) - 1} と合いません")
    if look not in ("外", "内"): raise ValueError(f"look は 外・内 です: {look}")
    if cap and n % 2: raise ValueError("cap を使うときは n を偶数にしてください")
    if (np.abs((M[1:] * M[:-1]).sum(1)) < .2).any(): raise ValueError("となりの輪の向きが違いすぎます。間に輪を足して、少しずつ傾けてください")
    t = np.concatenate([[0.]] + [i + np.arange(1, k + 1) / k for i, k in enumerate(rows)]); x = np.arange(len(rings)); C, N = PchipInterpolator(x, A)(t), unit(PchipInterpolator(x, M)(t)); reach = reach or float(np.linalg.norm(np.ptp(tree.V, axis=0))); start = np.asarray(start, float); H = np.array([ring_height(tree, a, m, start, reach, q["line"], q.get("snap", 0.)) if "line" in q else np.zeros(K) for a, m, q in zip(A, M, rings)]); H = PchipInterpolator(x, H)(t)
    S, hit, F = [], [], np.full((len(t), len(rails)), np.nan)
    for i, (c, m) in enumerate(zip(C, N)):
        P, h, (u, v) = section(tree, c, m, start, reach, H[i], look); k = len(P); L = np.r_[0, np.cumsum(np.linalg.norm(np.roll(P, -1, 0) - P, axis=1))]; S.append((P, L)); hit.append(h)
        for j, r in enumerate(rails):
            q = cross(r["line"], c, m)
            if q is None: continue
            o = int(round(np.arctan2((q - c) @ v, (q - c) @ u) / (2 * np.pi) * k)) % k; w = r.get("snap", 0.)
            if w:      # 線の近くで、いちばん鋭く折れた所へ寄せる
                e = np.abs((L[:-1] - L[o] + L[-1] / 2) % L[-1] - L[-1] / 2); near = np.flatnonzero(e <= w); g = max(2, int(np.searchsorted(L, L[-1] * .015))); a, b = unit(P - np.roll(P, g, 0)), unit(np.roll(P, -g, 0) - P); bend = np.arccos(np.clip((a * b).sum(1), -1, 1)); o = near[(bend[near] - .6 * e[near] / w).argmax()]
            F[i, j] = L[o] / L[-1]
    pins, col = np.zeros((len(t), 0)), np.zeros(0, int)
    if len(rails):
        if len(rails) > n: raise ValueError(f"rails の数 {len(rails)} が列数 n ({n}) を超えています")
        for j in range(len(rails)):
            ok = np.isfinite(F[:, j])
            if not ok.any(): raise ValueError(f"rails の {j + 1}本目が、どの輪も横切っていません")
            f = np.unwrap(F[ok, j] * 2 * np.pi) / (2 * np.pi); f = np.interp(np.arange(len(t)), np.flatnonzero(ok), f); F[:, j] = f if len(f) < 5 else np.r_[f[:1], (f[:-2] + 2 * f[1:-1] + f[2:]) / 4, f[-1:]]
        F -= np.floor(np.median(F, 0)); o = np.argsort(np.median(F, 0)); F = F[:, o]; gap = np.diff(np.r_[np.median(F, 0), np.median(F[:, 0]) + 1]); w = np.maximum(1, np.round(gap * n)).astype(int)
        while w.sum() != n: j = np.argmax((gap * n - w) if w.sum() < n else np.where(w > 1, w - gap * n, -9)); w[j] += 1 if w.sum() < n else -1
        pins, col = F, np.r_[0, np.cumsum(w)[:-1]]
        if (np.diff(np.c_[F, F[:, :1] + 1], axis=1) <= 0).any(): raise ValueError("rails の並びが途中で入れ替わります。線を離すか、snap を小さくしてください")
    R = np.zeros((len(t), n, 3)); G = None if len(col) or all(e is None for e in _ends) else blend(_ends, np.r_[0, np.cumsum(np.linalg.norm(np.diff(C, axis=0), axis=1))])      # rails があれば、列は rails が決める
    for i, (P, L) in enumerate(S):
        f = G[i] if G is not None else np.arange(n) / n if not len(col) else np.interp(np.arange(n) , np.r_[col, n], np.r_[pins[i], pins[i, 0] + 1]); s = (f % 1) * L[-1]; Q = np.vstack([P, P[:1]]); R[i] = np.stack([np.interp(s, L, Q[:, a]) for a in range(3)], 1)
    p = Poly.sheet(R, True, name); q = p.center() - np.repeat(R[:-1].mean(1) + R[1:].mean(1), n, 0) / 2
    if (p.normal() * q).sum() < 0: p.flip()
    for e in cap:
        if e not in ("始め", "終わり"): raise ValueError(f"cap は 始め・終わり です: {e}")
        i = 0 if e == "始め" else len(t) - 1; lid(p, tree, [i * n + j for j in range(n)], N[i] * (-1 if i == 0 else 1), e)
    return p, dict(段=len(t), 列=n, 面が見つかった割合=round(float(np.mean(hit)), 3), 線のある列=col.tolist())


def blend(ends, L):
    """両端の列の位置を、道の長さ L に沿ってなめらかにつなぐ → (段, 列)。片方だけなら、反対の端は等間隔"""
    a, b = ends; n = len(a if a is not None else b); j = np.arange(n); even = lambda g: j / n + (g - j / n).mean(); a, b = even(b) if a is None else np.asarray(a), even(a) if b is None else np.asarray(b); far = lambda k: b[(j + k) % n] + (j + k) // n; k = min(range(-n, n + 1), key=lambda k: ((far(k) - a) ** 2).sum()); s = L / max(L[-1], 1e-12); s = (s * s * (3 - 2 * s))[:, None]; return (1 - s) * a + s * far(k)


def lid(p, tree, ring, out, name):
    """輪 ring の内側を、四角の格子で埋める。out は外の向き"""
    n = len(ring); X = p.V[ring] - p.V[ring].mean(0); w, U = np.linalg.eigh(X.T @ X); z = X @ U[:, 2]; y = X @ U[:, 1]; a = int(np.clip(round(n / 2 * np.ptp(y) / (np.ptp(y) + np.ptp(z))), 1, n // 2 - 1)); b = n // 2 - a      # 長い向きに b 列。短い辺のまん中を、いちばん先の点に合わせる
    o = (int(z.argmax()) - a // 2) % n; e = unit(np.roll(X, -1, 0) - X + 1e-30); bend = np.arccos(np.clip((e * np.roll(e, 1, 0)).sum(1), -1, 1)); bend = (bend + np.roll(bend, 1) + np.roll(bend, -1)) / max(bend.sum(), 1e-9)
    k, i, j = max((float(bend[[j, (j + i) % n, (j + n // 2) % n, (j + n // 2 + i) % n]].sum()), i, j) for i in range(max(1, a - 3), min(n // 2, a + 4)) for j in range(n))
    if n >= 24 and k > .7: a, b, o = i, n // 2 - i, j      # 四角い輪（曲がりの7割が4か所に集まる）は、格子の角を輪の角に合わせる
    r = [ring[(k + o) % n] for k in range(n)]; G = np.full((a + 1, b + 1), -1); G[:, 0] = r[:a + 1]; G[a, :] = r[a:a + b + 1]; G[::-1, b] = r[a + b:2 * a + b + 1]; G[0, 1:b] = r[2 * a + b + 1:][::-1]
    s, u = np.linspace(0, 1, a + 1)[:, None, None], np.linspace(0, 1, b + 1)[None, :, None]; W = np.zeros((a + 1, b + 1, 3)); e = G >= 0; W[e] = p.V[G[e]]; X = (1 - s) * W[:1] + s * W[-1:] + (1 - u) * W[:, :1] + u * W[:, -1:] - ((1 - s) * (1 - u) * W[0, 0] + s * (1 - u) * W[-1, 0] + (1 - s) * u * W[0, -1] + s * u * W[-1, -1]); q = X[~e]
    if len(q):
        size = float(np.linalg.norm(np.ptp(W[e], axis=0))); most = .3 * float(np.ptp(y)); d = size - shoot(tree, q + out * size, -out, 2 * size)[0]; miss = ~np.isfinite(d); d[miss] = size - shoot(tree, q[miss] + out * size + unit(X[1, 1] - X[0, 0]) * size * 1e-4, -out, 2 * size)[0] if miss.any() else 0; d = np.where(np.isfinite(d) & (np.abs(d) < most), d, 0.); G[~e] = p._new(q + out * d[:, None])      # 遠くの面（中の空洞、反対側）は拾わない
    f0 = next(f for f in p.F if r[0] in f and r[1] in f); fwd = f0[(f0.index(r[0]) + 1) % len(f0)] == r[1]
    for i in range(a):
        for j in range(b): f = [G[i, j], G[i + 1, j], G[i + 1, j + 1], G[i, j + 1]]; p._face(f[::-1] if fwd else f, name, 0)


def fit(p, tree, sel=None, most=.01, times=2):
    """選んだ面の点を、向きの合う元の表面へ寄せる。most m より離れた所は動かさない"""
    U = np.unique([a for i in p.pick(sel) for a in p.F[i]]).astype(int)
    for _ in range(times):
        N = np.zeros_like(p.V); [np.add.at(N, f, q) for f, q in zip(p.F, p.normal())]; N = unit(N[U] + 1e-30); X = p.V[U]; a = shoot(tree, X + N * most, -N, 2 * most)[0]; ok = np.isfinite(a); X[ok] += N[ok] * (most - a[ok])[:, None]; p.V[U] = X
    return p


def gap(p, V, T, _tree=None):
    """張り直した面から元の表面までの距離 mm（面の上の6,000点）。張り残しは分からないので、図で見る"""
    from .core.geom import tris
    t = tris(p.F)[0]; A = Tree(V, T) if _tree is None else _tree; rng = np.random.default_rng(0); q = lambda X, F: (lambda i, w: (X[F[i]] * w[..., None]).sum(1))(rng.choice(len(F), 6000, p=(s := np.linalg.norm(np.cross(X[F[:, 1]] - X[F[:, 0]], X[F[:, 2]] - X[F[:, 0]]), axis=1)) / s.sum()), rng.dirichlet([1, 1, 1], 6000)); x = q(p.V, t); d = np.linalg.norm(A.near(x)[0] - x, axis=1) * 1000; return dict(中央=round(float(np.median(d)), 2), 九割五分=round(float(np.percentile(d, 95)), 2), 最大=round(float(d.max()), 2), 最大の場所=np.round(x[d.argmax()], 3).tolist())


def work(p, steps, tree, where):
    """面の操作を順に行う"""
    for i, (op, *k) in enumerate(steps):
        k = k[0] if k else {}; at = f"{where} {i + 1}番目（{op}）"
        if op == "fit": fit(p, tree, **k); continue
        if op == "add": p.add(poly.run(k["steps"], at)); continue
        if op not in poly.OPS or isinstance(vars(Poly)[op], classmethod): raise ValueError(f"{at}: 使えるのは fit・add と {'、'.join(sorted(o for o in poly.OPS if not isinstance(vars(Poly)[o], classmethod)))}")
        try: p = getattr(p, op)(**k) or p
        except (ValueError, TypeError, KeyError, IndexError) as e: raise ValueError(f"{at}: {e}") from e
    return p


def build(q, folder=Path(".")):
    """手順（辞書か JSON のファイル）→ (Poly, 元の点, 元の三角, 記録)"""
    if not isinstance(q, dict): folder = Path(q).parent; q = json.loads(Path(q).read_text("utf8"))
    bad = set(q) - {"source", "hide", "tubes", "branches", "steps", "view"}
    if bad: raise ValueError(f"知らない項目です: {'、'.join(sorted(bad))}")
    if not q.get("tubes"): raise ValueError("tubes は1つ以上書いてください")
    V, T = load(q["source"], folder); c = V[T].mean(1); keep = np.ones(len(T), bool)
    for lo, hi in q.get("hide", ()): keep &= ~((c >= lo) & (c <= hi)).all(1)
    full = Tree(V, T); tree = full if keep.all() else Tree(V, T[keep]); p, log = None, []
    if "branches" in q:
        from . import retopo_branch
        p, log, more = retopo_branch.build(tree, full, q["tubes"], q["branches"], V, T); p = work(p, q.get("steps", ()), full, "steps の"); return p, V, T, dict(筒=log, 分かれ目=more, 網目=p.check(), 元の三角=int(len(T)))
    for i, k in enumerate(q["tubes"]):
        k = dict(k); more = k.pop("steps", ()); bad = set(k) - {a for a in inspect.signature(tube).parameters if a[0] != "_"} | {"tree"} & set(k)
        if bad: raise ValueError(f"tubes の {i + 1}つ目: 知らない項目です: {'、'.join(sorted(bad))}")
        try: o, r = tube(tree, **k)
        except ValueError as e: raise ValueError(f"tubes の {i + 1}つ目: {e}") from e
        r["ずれmm"] = gap(o, V, T, _tree=full); o = work(o, more, full, f"tubes の {i + 1}つ目の steps の"); p = o if p is None else p.add(o); log.append(r)
    p = work(p, q.get("steps", ()), full, "steps の")
    return p, V, T, dict(筒=log, 網目=p.check(), 元の三角=int(len(T)))


def lines(p, r):
    """面の境を、細い棒の部品にする（面の流れを、形と同じ見え方で重ねる）"""
    E = np.array(list(p.edges())); a, b = p.V[E[:, 0]], p.V[E[:, 1]]; d = unit(b - a); u = unit(np.cross(d, np.where(np.abs(d[:, 2:]) < .9, [[0, 0, 1.]], [[1., 0, 0]]))); v = np.cross(d, u); P = np.stack([x + r * (np.cos(t) * u + np.sin(t) * v) for x in (a, b) for t in (0, 2.0944, 4.1888)], 1); f = np.array([[0, 1, 4], [0, 4, 3], [1, 2, 5], [1, 5, 4], [2, 0, 3], [2, 3, 5]]); return Part("流れ", P.reshape(-1, 3), (np.arange(len(E))[:, None, None] * 6 + f).reshape(-1, 3), [Material("流れ", tuple(lin("#1f4fa8")), "flat", ink=0., shadow=False)])


def draw(p, V, T, out, yaws=(30, 0, 90, 200), box=None, color="#d8cfc4", size=(520, 420), pitch=12., smooth=40.):
    """元の形・張り直した形・面の流れを、同じカメラで3段に並べる。box の外の元の形は描かない"""
    from PIL import Image
    from . import spec as S
    from .core.render import Renderer, orbit, perspective
    lo, hi = p.V.min(0), p.V.max(0); m = .04 * np.ptp(p.V, axis=0).max(); lo, hi = (lo - m, hi + m) if box is None else np.asarray(box, float); k = ((V[T] >= lo) & (V[T] <= hi)).all((1, 2)); c = (p.V.min(0) + p.V.max(0)) / 2; r = float(np.linalg.norm(p.V - c, axis=1).max()); mat = [Material("m", tuple(lin(color)), "cloth")]; new = p.part("新", mat, smooth); d = S.normalize({}); sky = dict(d["world"]["sky"], clouds=0., stars=0., top="#cfd6e4", horizon="#eceef3", sun_color="#ffffff"); rows = []
    for L in ([Part("元", V, T[k], mat)], [new], [new, lines(p, r * .0022)]):
        R = Renderer(); [R.add(x) for x in L]; rows.append(np.concatenate([R.frame(orbit(c, y, h, r * 5.2)[1], perspective(24, size[0] / size[1]), dict(sky, sun_yaw=float((y - 35 + 180) % 360 - 180), **({"sun_pitch": -40.} if h < -20 else {})), dict(d["look"], preset="clay", bloom=0.), size, head=c, focus=c, radius=r * 1.3, vignette=0.) for y, h in ((y, pitch) if np.ndim(y) == 0 else y for y in yaws)], 1))
    Path(out).parent.mkdir(parents=True, exist_ok=True); Image.fromarray(np.concatenate(rows)).save(out); return str(out)


def main(argv=None):
    import argparse
    a = argparse.ArgumentParser(prog="halo.retopo", description="網目を、流れのそろった四角に張り直す"); a.add_argument("recipe"); a.add_argument("--out", help="図の保存先（省くと手順と同じ名前の .png）"); a.add_argument("--save", help="張り直した形を .npz（V 点・F 面）に保存"); a = a.parse_args(argv)
    try: p, V, T, log = build(a.recipe)
    except ValueError as e: print(f"張り直せません: {e}"); return 1
    q = json.loads(Path(a.recipe).read_text("utf8")); print(json.dumps(log, ensure_ascii=False, indent=1)); print(draw(p, V, T, a.out or str(Path(a.recipe).with_suffix(".png")), **q.get("view", {})))
    if a.save: np.savez_compressed(a.save, V=p.V, F=np.array([list(f) + [-1] * (max(map(len, p.F)) - len(f)) for f in p.F]))
    return 0


if __name__ == "__main__": raise SystemExit(main())
