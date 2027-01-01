# Copyright (c) 2026 Lida
"""脚を前へ上げた姿の、腰の後ろとお尻。outline.json の steady に書く。立ち姿は変えない。試験は tests/steady_check.py

  {"steady": {"waist": 1, "shade": true}}
    waist   お尻の上から腰の後ろを、骨盤に留める割合（0〜1）。脚の骨の重みと 股の補正（Pose.hip*）が腰の高さまで届くと、上げた側だけ腰の縁が下がって段になる
    shade   お尻の陰影の向き。脚を大きく上げる補正は、立ち姿の座標で面を折り返すことがある（骨で曲げた後の形はなめらか）。
            折り返した面の向きに付いて行くと、補正と補正の間の角度（75〜85度など）で陰影がギザギザになる。その所だけ、付いて行くのをやめて向きを解き直す

waist は服を着せる前の肌へ（付け根の線の次の段）当て、肌に沿う布にも、曲げの直し（bends.json）の前にもう一度当てる。布は お尻の間をまたぐので、少し下の肌の動きを拾って、縁が 1cm ほど動いたまま残る。shade は曲げの直しが終わった形から（ひざ・ひじの後の段）当てる。
窓（play）では陰影だけが直り、影をずらす向きは前のまま（halo/move/live_shape.py が Part.nlead を読まない）"""
import numpy as np
from scipy.spatial import cKDTree
from ..core.geom import follow_normals, normals, ss, unit, weld

LOW, HIGH, FRONT, BACK = -.0752, .0645, .0442, -.0755      # 股の関節から（m。太ももの骨が 38cm の体）。留め始める高さ・留め終わる高さ・前の端・後ろの端
NEAR, FAR, FOLD = .01, .03, .3      # 折り返した面から、向きを決め直す範囲（m）と、折り返しとみなす向きの内積


def validate(q):
    if not isinstance(q, dict) or set(q) - {"waist", "shade"}: raise ValueError("outline の steady に書けるのは waist・shade です")
    w = q.get("waist", 1.)
    if isinstance(w, bool) or not isinstance(w, (int, float)) or not 0 <= w <= 1: raise ValueError(f"outline の steady.waist は 0〜1 です（今 {w}）")
    if not isinstance(q.get("shade", True), bool): raise ValueError("outline の steady.shade は true か false です")
    return q


def hold(p, rig, k=1.):
    """部品 p のお尻の上〜腰の後ろを骨盤に留める。戻り値は変えた点の数"""
    h, e = (rig.H[rig.i[n]] for n in ("UpperLeg.L", "LowerLeg.L")); s = float(np.linalg.norm(h - e)) / .38; V = (np.asarray(p.V, float) - h) / s; f = k * ss(LOW, HIGH, V[:, 2]) * (1 - ss(BACK, FRONT, V[:, 0])); gone = np.zeros(len(V)); W = dict(p.W)
    for n in W:
        if n.startswith("UpperLeg"): w = np.asarray(W[n]); gone += w * f; W[n] = (w * (1 - f)).astype(w.dtype)
    if not gone.any(): return 0
    w = np.asarray(W.get("Pelvis", np.zeros(len(V), np.float32))); W["Pelvis"] = (w + gone).astype(w.dtype); p.W = W; p.keys = {n: (np.asarray(d) * (1 - f[:, None])).astype(np.asarray(d).dtype) if n.startswith("Pose.hip") else d for n, d in p.keys.items()}; return int((f > 1e-6).sum())


def _pins():
    """{関節の動き: [補正の名前…]}（角度の小さい順）と、その姿勢の表"""
    from .fix import poses
    P, seq = poses(), {}
    for n, q in P.items():
        if n.startswith("hip"): seq.setdefault(q["group"], []).append(n)
    return P, seq


def folded(p):
    """股の補正を足したとき、立ち姿の座標で折り返す面の番号"""
    V, T = np.asarray(p.V, float), np.asarray(p.T); face = lambda X: unit(np.cross(X[T[:, 1]] - X[T[:, 0]], X[T[:, 2]] - X[T[:, 0]])); f0, bad = face(V), np.zeros(len(T), bool); _, seq = _pins()
    for s in "LR":
        for m in [{n: 1.} for L in seq.values() for n in L] + [{a: .5, c: .5} for L in seq.values() for a, c in zip(L, L[1:])]:
            K = [(np.asarray(p.keys[k], float), a) for n, a in m.items() if (k := f"Pose.{n}.{s}") in p.keys]
            if K: bad |= (f0 * face(V + sum(d * a for d, a in K))).sum(1) < FOLD
    return np.flatnonzero(bad)


def shade(p, rig, least=.5):
    """折り返す所の陰影の向きを決め直す。戻り値は範囲の点の数（折り返しが無ければ 0）"""
    from types import SimpleNamespace as NS
    from . import drive, fix, turn
    if p.N is None or not (bad := folded(p)).size: return 0
    h, e = (rig.H[rig.i[n]] for n in ("UpperLeg.L", "LowerLeg.L")); s = float(np.linalg.norm(h - e)) / .38; V, T = np.asarray(p.V, float), np.asarray(p.T); g = np.asarray(p.weld if p.weld is not None else weld(p.V, 1e-6)); d = cKDTree(V[np.unique(T[bad])]).query(V, distance_upper_bound=FAR * s)[0]; m = np.where(np.isfinite(d), 1 - ss(NEAR * s, FAR * s, np.where(np.isfinite(d), d, 0)), 0.)
    top = np.zeros(g.max() + 1); np.maximum.at(top, g, m); m = top[g]; on = np.flatnonzero(m > 0); nk = dict(getattr(p, "nkeys", None) or {}); p.Nk = (np.ones(len(V)) if p.Nk is None else np.asarray(p.Nk, float)) * (1 - m)
    # 範囲とまわりの面だけを取り出して解く
    hot = np.zeros(g.max() + 1, bool); hot[g[on]] = True; F = T[hot[g][T].any(1)]; u = np.unique(F); at = np.full(len(V), -1); at[u] = np.arange(len(u)); sub = NS(V=V[u], T=at[F], W={n: np.asarray(w)[u] for n, w in p.W.items() if np.asarray(w)[u].any()}, keys={k: np.asarray(x, float)[u] for k, x in p.keys.items() if k.startswith("Pose.") and np.abs(np.asarray(x)[u]).max() > 1e-8}); gu = np.unique(g[u], return_inverse=True)[1].ravel(); n0, N, keep, put_ = normals(sub.V, sub.T, gu), unit(np.asarray(p.N, float)[u]), p.Nk[u][:, None], at[on]
    own = lambda X: unit(N + (follow_normals(N, n0, normals(X, sub.T, gu)) - N) * keep); P_, seq = _pins()

    def put(k, x):      # 範囲の中だけ置き換える。戻り値は、範囲の点の差
        j, old = nk.get(k, (np.zeros(0, int), np.zeros((0, 3)))); new = x[put_]; full = np.zeros((len(V), 3)); full[j] = old; full[on] = new; i = np.union1d(np.setdiff1d(j, on), on[np.linalg.norm(new, axis=1) > np.radians(least)]); nk[k] = (i, full[i]); out = np.zeros_like(x); out[put_] = full[on] * (np.linalg.norm(new, axis=1, keepdims=True) > np.radians(least)); return out

    for side in "LR":
        for L in seq.values():
            prev = None
            for n in L:
                k = f"Pose.{n}.{side}"
                if k not in p.keys: continue
                def solve(deg=None):
                    D, Q = rig.fk(fix.pose_G(rig, P_[n], deg, side), np.zeros((1, 3))); w = {a: float(np.ravel(v)[0]) for a, v in drive(rig, D).items()}; return turn.gap(sub, rig, D, Q, {a: v for a, v in w.items() if a in sub.keys}, gu, own)[0], w
                x = put(k, solve()[0]); mid, w = solve(((P_[prev[0]]["deg"] if prev else 0) + P_[n]["deg"]) / 2); a = w.get(k, 0.); c = w.get(f"Pose.{prev[0]}.{side}", 0.) if prev else 0.; f = 4 * a * (c if prev else 1 - a)
                if f >= .2: put(f"Pose.{prev[0]}.{side}*{k}" if prev else f"{k}*", (mid - x * a - (prev[1] * c if prev else 0)) / f)
                prev = (n, x)
        for n, q in fix.deep().items():      # 深い開脚の補正（hip_bend.py）。もとの補正に足して使うので、足した残りだけを持つ
            k, a = f"Pose.{n}.{side}", f"Pose.{q.get('base')}.{side}"
            if "end" in q or k not in p.keys: continue
            from . import hip_bend
            if "mix" in q:      # 斜めの向き。前と横の直しを足しても残る分だけ
                D, Q = hip_bend.stand(rig, q["group"], q["deg"], side); w = {c: float(np.ravel(v)[0]) for c, v in drive(rig, D).items()}; have = np.zeros((len(u), 3)); have[put_] = hip_bend.shade({c: v for c, v in nk.items() if c != k}, w, len(V))[on]; put(k, (turn.gap(sub, rig, D, Q, {c: v for c, v in w.items() if c in sub.keys}, gu, own)[0] - have) / max(w[k], .5)); continue
            def deep_(deg): D, Q = hip_bend.stand(rig, "hip_out" if q["group"] == "hip_wide" else "hip_back", deg, side); w = {c: float(np.ravel(v)[0]) for c, v in drive(rig, D).items()}; return turn.gap(sub, rig, D, Q, {c: v for c, v in w.items() if c in sub.keys}, gu, own)[0], w
            j, d = nk.get(a, (np.zeros(0, int), np.zeros((0, 3)))); full = np.zeros((len(V), 3)); full[j] = d; first = np.zeros((len(u), 3)); first[put_] = full[on]; x = put(k, deep_(q["deg"])[0] - first); mid, w = deep_((q["start"] + q["deg"]) / 2); v = w[k]; put(f"{k}*", (mid - first - x * v) / (4 * v * (1 - v)))
    if getattr(rig, "deep", False):      # 両脚を一緒に曲げたとき（hip_bend.py）。左右それぞれの直しを足しても残る分
        from . import hip_bend
        for kind, deg in hip_bend.PAIR:
            k = f"Pose.{kind}{deg}.LR"
            if k not in p.keys: continue
            D, Q = hip_bend.stand(rig, kind, deg, "LR"); w = {c: float(np.ravel(v)[0]) for c, v in drive(rig, D).items()}; have = np.zeros((len(u), 3)); have[put_] = hip_bend.shade({c: v for c, v in nk.items() if c != k}, w, len(V))[on]; put(k, (turn.gap(sub, rig, D, Q, {c: v for c, v in w.items() if c in sub.keys}, gu, own)[0] - have) / max(w[k], .5))
    for k in [k for k in nk if "*" in k and "Pose.hip" in k]:      # 途中の直しの点は、両端の補正にも（差 0 で）置く。描画は、補正に書いてある点だけを毎回もとの向きから書き直す
        for e in filter(None, k.split("*")):
            j, x = nk.get(e, (np.zeros(0, int), np.zeros((0, 3)))); more = np.setdiff1d(nk[k][0], j)
            if len(more): i = np.r_[j, more]; o = np.argsort(i); nk[e] = (i[o], np.concatenate([x, np.zeros((len(more), 3))])[o])
    p.nkeys = nk; p.nlead = (on, m[on]); return len(on)      # nlead は描画（core/render.py の Shape.turn）が読む


def _held(b, p, k):
    """部品 p を留めて、股を曲げたときの陰影の向きも、留めた動き方に合わせて作り直す。作り直さないと、留めた所と動く所の境に線が出る"""
    from . import turn
    if not (n := hold(p, b.rig, k)): return 0
    b.rig.__dict__.pop("_single_pose", None); was = dict(getattr(p, "nkeys", None) or {})
    if was: new = dict(turn.set(b, part=None if p is b.face else p)); hip = lambda x: "Pose.hip" in x; p.nkeys = {x: v for x, v in was.items() if not hip(x)} | {x: v for x, v in new.items() if hip(x)}
    b.rig.__dict__.pop("_single_pose", None); return n


def pin(b, q):
    """人物 b（服を着せる前）の肌へ waist を当てる"""
    validate(q); k = float(q.get("waist", 1.)); return _held(b, b.face, k) if k else 0


def cloth(b, q):
    """服まで着た人物 b の、肌に沿う布（股の補正を持つ部品）へ waist を当てる。戻り値は {部品名: 変えた点の数}"""
    validate(q); k = float(q.get("waist", 1.)); out = {p.name: _held(b, p, k) for p in list(b.parts.values()) if p is not b.face and any(n.startswith("Pose.hip") for n in p.keys)} if k else {}; return {n: v for n, v in out.items() if v}


def light(b, q):
    """人物 b（すべての曲げの直しが終わった物）の、肌に沿う部品へ shade を当てる。戻り値は {部品名: 範囲の点の数}"""
    validate(q)
    if not q.get("shade", True): return {}
    out = {p.name: shade(p, b.rig) for p in b.parts.values() if getattr(p, "nkeys", None) and any(k.startswith("Pose.hip") for k in p.keys)}; b.rig.__dict__.pop("_single_pose", None); return {k: v for k, v in out.items() if v}
