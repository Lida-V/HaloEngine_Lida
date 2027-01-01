# Copyright (c) 2026 Lida
"""組み立てた部品の後始末。見た目を変えずに、網目のごみだけを直す。

点の番号・数は変えない（面の側の番号を付け替え、面を減らすだけ）ので、点の番号で覚えている物（表情・重み・隠した肌の表）はそのまま使える。
  ・ほとんど同じ場所（NEAR m 以内）にある辺の両端を1点にまとめる：羽や花びらの先が、極小の面の束になって自分と交わるのを防ぐ
  ・同じ場所・同じ値の点を1つにする
  ・つぶれた面（高さ THIN m 未満）は、となりの面と対角線を入れ替えて消す。穴は開けない"""
import numpy as np
NEAR, THIN = 2e-5, 1.2e-6


def _same(p, a, b, tol):
    """点 a と b が、表情を動かしても重みを掛けても同じ動きをするか"""
    ok = np.ones(len(a), bool)
    for d in p.keys.values(): ok &= np.abs(d[a] - d[b]).max(1) < tol
    for w in (p.W or {}).values(): ok &= np.abs(np.asarray(w)[a] - np.asarray(w)[b]) < .02
    return ok


def _join(n, a, b):
    """組 (a,b) をつないだ、点ごとの代表（いちばん若い番号）"""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    c = connected_components(coo_matrix((np.ones(len(a)), (a, b)), (n, n)), False)[1]; r = np.full(c.max() + 1, n); np.minimum.at(r, c, np.arange(n)); return r[c]


def _twins(p):
    """位置・UV・色・法線・材質・重み・表情がどれも同じ点。角を立てるために分けた点（宝石の切子など）は、法線が違うので残る"""
    n = len(p.V); m = np.full(n, -1); m[p.T.ravel()] = np.repeat(p.mat, 3); r = np.arange(n); use = np.flatnonzero(m >= 0)
    if not len(use): return r
    mix = np.random.default_rng(1).integers(1, 2 ** 62, 64) | 1; key = lambda x: (np.round(x).astype(np.int64) * mix[:x.shape[1]]).sum(1)   # 列をまとめて1つの数にして、速く探す
    k = key(p.V[use] / 1e-7); o = np.argsort(k, kind="stable"); same = np.zeros(len(k), bool); d = k[o][1:] == k[o][:-1]; same[o[1:][d]] = True; same[o[:-1][d]] = True; use = use[same]   # 同じ場所にある点だけを調べる
    if not len(use): return r
    if p.weld is not None:
        w_arr = p.weld if type(p.weld) is np.ndarray else np.asarray(p.weld)
        side = [w_arr[use].reshape(len(use), 1)]
    else:
        # 候補頂点 use に接する三角だけから法線を累積（全頂点 normals() と数学的に完全一致）
        in_use = np.zeros(n, bool); in_use[use] = True
        touch = in_use[p.T].any(axis=1)
        T_sub = p.T[touch]
        fn = np.cross(p.V[T_sub[:, 1]] - p.V[T_sub[:, 0]], p.V[T_sub[:, 2]] - p.V[T_sub[:, 0]])
        N_acc = np.zeros((n, 3), float)
        for kk in range(3): np.add.at(N_acc, T_sub[:, kk], fn)
        N_use = N_acc[use]
        N_use = N_use / np.maximum(np.linalg.norm(N_use, axis=1, keepdims=True), 1e-12)
        side = [N_use * 1e3]
    nu = len(use)
    q = [p.V[use] / 1e-7, m[use, None]] + [(x[use] if type(x) is np.ndarray else np.asarray(x, float)[use]).astype(float, copy=False).reshape(nu, -1) * 1e5 for x in (p.uv, p.col, p.ink, p.N, p.Nk, getattr(p, "wind", None)) if x is not None] + side
    first, inv = np.unique(key(np.concatenate(q, 1)), return_index=True, return_inverse=True)[1:]; a = use[first[inv.ravel()]]; g = a != use; use, a = use[g], a[g]
    ok = _same(p, use, a, 1e-7); r[use[ok]] = a[ok]; return r


def _flat(P, T):
    """面の (高さ, いちばん長い辺の番号)"""
    v0, v1, v2 = P[T[:, 0]], P[T[:, 1]], P[T[:, 2]]
    e01 = v1 - v0; e12 = v2 - v1; e20 = v0 - v2
    e = np.stack([np.linalg.norm(e01, axis=1), np.linalg.norm(e12, axis=1), np.linalg.norm(e20, axis=1)], 1)
    a = np.linalg.norm(np.cross(e01, v2 - v0), axis=1)
    return a / np.maximum(e.max(1), 1e-12), e.argmax(1)


def tidy(p):
    """部品 p の面を直す。戻り値：直した数 {まとめた点, 外した面, 入れ替えた面}（何も無ければ空）"""
    rep = {}; T = np.asarray(p.T); n = len(p.V)
    if not len(T) or getattr(p, "faces", None) is not None or getattr(p, "quads", None) is not None: return rep
    e0 = np.concatenate([T[:, 0], T[:, 1], T[:, 2]]); e1 = np.concatenate([T[:, 1], T[:, 2], T[:, 0]])
    neq = e0 != e1; e0, e1 = e0[neq], e1[neq]
    # 先に長さの2乗で粗く絞り、該当辺のみ重複除去する（全辺 np.unique(axis=0) を回避）
    dv = p.V[e0] - p.V[e1]
    cand = (dv * dv).sum(axis=1) < (NEAR * NEAR * 1.001)
    if cand.any():
        E_cand = np.unique(np.sort(np.stack([e0[cand], e1[cand]], 1), 1), axis=0)
        s = E_cand[np.linalg.norm(p.V[E_cand[:, 0]] - p.V[E_cand[:, 1]], axis=1) < NEAR]
    else:
        s = np.zeros((0, 2), dtype=T.dtype)
    s = s[_same(p, s[:, 0], s[:, 1], NEAR)] if len(s) else s
    r = _join(n, s[:, 0], s[:, 1]) if len(s) else np.arange(n)
    if len(s):   # つないだ結果が長く伸びる鎖（細かい網目の列）は、まとめない
        far = np.zeros(n); np.maximum.at(far, r, np.linalg.norm(p.V - p.V[r], axis=1)); r = np.where(far[r] < 3 * NEAR, r, np.arange(n))
    t = r[T]; dead = (t[:, 0] == t[:, 1]) | (t[:, 1] == t[:, 2]) | (t[:, 0] == t[:, 2])
    if dead.any() or len(s): p.T, p.mat = t[~dead], p.mat[~dead]; rep["外した面"] = int(dead.sum()); rep["まとめた点"] = int((r != np.arange(n)).sum())
    w = _twins(p); c = int((w != np.arange(n)).sum())
    if c: p.T = w[p.T]; rep["まとめた点"] = rep.get("まとめた点", 0) + c
    for _ in range(3):
        h, k = _flat(p.V, p.T); bad = np.flatnonzero(h < THIN)
        if not len(bad): break
        T = p.T; in_bad = np.zeros(n, bool); in_bad[T[bad]] = True
        own = {}; done = set(); c = 0
        # 参照される辺はすべて bad 三角の頂点を少なくとも1つ含むため、周辺辺のみ所有表へ登録
        for f in range(3):
            ea = T[:, f]; eb = T[:, (f + 1) % 3]
            m_inc = in_bad[ea] | in_bad[eb]
            if not m_inc.any(): continue
            idx_inc = np.flatnonzero(m_inc)
            for i, a, b in zip(idx_inc.tolist(), ea[idx_inc].tolist(), eb[idx_inc].tolist()):
                own.setdefault((a, b), (i, f))
        for i in bad:
            j = int(k[i]); a, b, c0 = (int(T[i, (j + q) % 3]) for q in range(3)); o = own.get((b, a))
            if o is None or o[0] in done or i in done or p.mat[o[0]] != p.mat[i]: continue
            d = int(T[o[0], (o[1] + 2) % 3])
            if d == c0 or (c0, d) in own or (d, c0) in own: continue
            new = np.array([[a, d, c0], [d, b, c0]])
            if _flat(p.V, new)[0].min() <= h[i]: continue
            T[i], T[o[0]] = new; done |= {i, o[0]}; c += 1
        if not c: break
        rep["入れ替えた面"] = rep.get("入れ替えた面", 0) + c
    return {k: v for k, v in rep.items() if v}


def clean(base):
    """素体の全部の部品へ掛ける。直した数は base.tidied に残る"""
    base.tidied = {n: r for n, p in base.parts.items() if (r := tidy(p))}; return base.tidied


# ------------------------------------------------------------ 保存した素体の直し（1度だけ掛ける）
def mend(p, hole=.012, move=8e-4):
    """部品の、裏返った小さな面を返し、hole m より小さい穴をふさぎ、自分と交わる小さな所を move m 以内でならす。点の数と番号は変えない。戻り値：直した数"""
    from ..quality.cross import crossing
    from ..quality.mesh import flipped
    from ..quality.topo import Topo
    from .geom import Tree
    rep = {}; T0 = p.T.copy(); t = Topo(p); i = flipped({p.name: t}, Tree(p.V, p.T))[p.name]
    if 0 < len(i) < 40: p.T = p.T.copy(); p.T[i] = p.T[i][:, ::-1]; rep["返した面"] = len(i)
    t = Topo(p); add, am = [], []; D = np.concatenate([p.T[:, [0, 1]], p.T[:, [1, 2]], p.T[:, [2, 0]]]); own = {(int(t.g[a]), int(t.g[b])): (int(a), int(b), k % len(p.T)) for k, (a, b) in enumerate(D.tolist())}
    for e in t.loops():
        X = t.P[np.unique(t.E[e])]
        if len(e) < 3 or len(e) > 12 or np.linalg.norm(np.ptp(X, axis=0)) > hole: continue
        nxt = {}
        for a, b in t.E[e].tolist():   # 開いた縁を、面の向きと逆にたどる
            k = own.get((a, b)) or own.get((b, a)); u, v = (b, a) if (a, b) in own else (a, b); nxt[u] = (v, k[1] if (a, b) in own else k[1], k[2])
        s = next(iter(nxt)); x, loop, face = s, [], None
        while x in nxt and len(loop) < len(e): y, vid, face = nxt.pop(x); loop.append(vid); x = y
        if x != s or len(loop) != len(e): continue
        while len(loop) > 3:   # いちばん鋭く閉じる角から順にふさぐ
            P = p.V[loop]; a, b = np.roll(P, 1, 0) - P, np.roll(P, -1, 0) - P; k = int(np.argmax((a * b).sum(1) / np.maximum(np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1), 1e-15))); add.append((loop[k - 1], loop[k], loop[(k + 1) % len(loop)])); am.append(p.mat[face]); loop.pop(k)
        add.append(tuple(loop)); am.append(p.mat[face]); rep["ふさいだ穴"] = rep.get("ふさいだ穴", 0) + 1
    if add: p.T = np.r_[p.T, np.array(add)]; p.mat = np.r_[p.mat, np.array(am)]
    t = Topo(p); 
    def see(V):   # 別々の塊どうしの重なり（毛の束など）は数えない
        c = crossing(V, p.T, GA=t.G, skipA=~t.ok | t.zero); k = t.fcomp[c["i"]] == t.fcomp[c["j"]]; return {"i": c["i"][k], "j": c["j"][k]}
    c = see(p.V); n0 = len(c["i"]); P0 = t.P.copy(); best = (n0, p.V)
    if n0:
        A = np.concatenate([t.E, t.E[:, ::-1]]); deg = np.maximum(np.bincount(A[:, 0], minlength=t.n), 1)[:, None]; P = P0.copy(); rim = np.zeros(t.n, bool); rim[t.E[t.ec == 1].ravel()] = True
        for _ in range(40):
            hot = np.unique(t.G[np.r_[c["i"], c["j"]]]); near = np.zeros(t.n, bool); near[hot] = True; near[A[near[A[:, 0]], 1]] = True; near &= ~rim; m = np.zeros_like(P); np.add.at(m, A[:, 0], P[A[:, 1]]); d = np.where(near[:, None], P + .5 * (m / deg - P), P) - P0; L = np.linalg.norm(d, axis=1, keepdims=True); P = P0 + d * np.minimum(1, move / np.maximum(L, 1e-12)); V = p.V + (P - P0)[t.g]; c = see(V)
            if len(c["i"]) < best[0]: best = len(c["i"]), V
            if not len(c["i"]): break
        if best[0] < n0: p.V = best[1]; rep["交差"] = (n0, best[0])
    return rep


def save(name, parts):
    """保存した素体 assets/base/<name> の部品を mend で直して書き戻す。姿勢の補正（pose.npz）の印も付け直す"""
    import json
    from .base import Base, _sig
    from .geom import ROOT
    d = ROOT / "assets/base" / name; b = Base(name); info = json.loads((d / "base.json").read_text("utf8")); z = dict(np.load(d / "base.npz")); at = {q["name"]: i for i, q in enumerate(info["parts"])}; out = {}
    for n in parts:
        p = b.parts[n]; i = at[n]; r = {**tidy(p), **mend(p)}; r |= {k: v for k, v in tidy(p).items() if k not in r}
        if r: z |= {f"{i}_V": p.V.astype(np.float32), f"{i}_T": p.T.astype(np.int32), f"{i}_mat": p.mat.astype(np.uint8)}; out[n] = r
    np.savez_compressed(d / "base.npz", **z); info["mended"] = {**info.get("mended", {}), **{n: str(r) for n, r in out.items()}}; (d / "base.json").write_text(json.dumps(info, ensure_ascii=False, indent=1), "utf8"); f = d / "pose.npz"
    if f.is_file():
        q = dict(np.load(f)); head = json.loads(str(q["head"])); head = [[a, k, _sig(z, at[a]) if a in out else h] for a, k, h in head]; q["head"] = json.dumps(head, ensure_ascii=False); np.savez_compressed(f, **q)
    return out
