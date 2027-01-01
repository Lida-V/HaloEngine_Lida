# Copyright (c) 2026 Lida
"""作品のカットで、撮り置きした着脱を再生する。人物は作品のまま（髪・表情・上の服も）で、スカートだけを撮り置きの物に差し替える。

カットの書き方
  "motion": {"type": "dressing", "act": "外す"}      外して床へ脱ぐ。"act": "留める" は、床から引き上げて着て留める。seconds・speed・motion_start・timing が効く
  "dress": "脱いだ"                                   脱いだ後の姿で、ほかの動きをする
  "dress": {"state": "脱いだ", "floor": [x, y, 向き]}  そのカットの床に、脱いだ服を置く
全身（full.py）は、"act": "全部脱ぐ"・"全部着る"（手袋を外す・スカートを脱ぐ・胴着を脱ぐ・胴着を着る・スカートを着る・手袋をはめる も可）、"dress": "インナー" と書く"""
import copy
import numpy as np
from ..core.geom import Tree, normals
from ..core.render import ptr
from . import take as store
TYPE = "dressing"; PRE = "着替."; TUCK = "AFXF_Dress_tuck"      # TUCK：はく物の下の肌を、内側へ引っ込める差


def act_of(q): m = q.get("motion"); return m.get("act") if isinstance(m, dict) and m.get("type") == TYPE else None


def whole(): from . import full; return full


def state_of(q): d = q.get("dress"); return d.get("state") if isinstance(d, dict) else d


def used(shots): return any(act_of(q) or state_of(q) for q in shots)


def check(q, path=""):
    """カットの書き方を調べる。誤りは ValueError"""
    m, d = q.get("motion"), q.get("dress")
    if isinstance(m, dict) and m.get("type") == TYPE:
        if set(m) != {"type", "act"} or m["act"] not in (*store.NAMES, *whole().ACTS): raise ValueError(f'{path}.motion: {{"type": "dressing", "act": 名前}} と書きます。名前は {"・".join((*store.NAMES, *whole().ACTS))}')
        if d is not None: raise ValueError(f"{path}: 着脱の動きのカットに dress は書けません")
    if d is None: return
    e = {"state": d} if isinstance(d, str) else d
    if not isinstance(e, dict) or set(e) - {"state", "floor"} or e.get("state") not in ("脱いだ", whole().STATE): raise ValueError(f'{path}.dress: "脱いだ"・"インナー" か {{"state": "脱いだ", "floor": [x, y, 向き]}} と書きます')
    if "floor" in e and (not isinstance(e["floor"], (list, tuple)) or len(e["floor"]) != 3 or not all(isinstance(x, (int, float)) and not isinstance(x, bool) and np.isfinite(x) for x in e["floor"])): raise ValueError(f"{path}.dress.floor: [x, y, 向き（度）] の数で書きます")


def plain(q):
    """元の場面に渡すカット。着脱の間は、立っているだけの動きとして解いておき、後で差し替える"""
    return {k: v for k, v in q.items() if k not in ("motion", "motion_start", "speed", "look_at_camera")} if act_of(q) else q


class Wear:
    """差し替える部品。動画とゲームで共通"""
    def __init__(s, base, folder, names=store.NAMES):
        s.base, s.rig = base, base.rig; s.takes = {n: store.load(folder, base, n) for n in names}; t = next(iter(s.takes.values())); s.parts, s.src, s.skirt = {}, {}, [n for n in list(t.parts) + ["影の裾"] if n in base.parts]
        for n, q in t.parts.items(): s.parts[n] = cloth(base.parts[n], q, PRE + n)
        s.body, s.hide = under(base, folder); s.now = s.sent = None

    def ready(s, R):
        """描画器に部品を登録する（場面を作り直した後も）"""
        if s.parts and PRE + next(iter(s.parts)) in R.mesh: return
        for p in s.parts.values(): R.add(p); R.show(p.name, False)
        for p in s.body: R.add(p, s.rig.i); R.show(p.name, False)
        s.now = s.sent = None

    def show(s, R, off, cloth):
        """off: 作品のスカートを外した姿か。cloth: 撮り置きの服を出すか"""
        if s.now == (off, cloth): return
        s.ready(R)
        for n in s.skirt + s.hide: R.show(n, not off)
        for p in s.body: R.show(p.name, off)
        for p in s.parts.values(): R.show(p.name, cloth)
        s.now = off, cloth

    def bend(s, R, w, tolerance=0.):
        """はく物に、姿勢の補正を掛ける"""
        R.apply_shapes(s.body, w, tolerance=tolerance)

    def cloth(s, R, name, t, M, shift=None):
        """撮り置きの t 秒の形を送る。M: 骨格の座標 → 世界（4x4）。shift: 部品ごとの、点のずれ（骨格の座標）"""
        k = (name, t, M.tobytes(), shift is not None)
        if k == s.sent and shift is None: return
        s.sent = k; A = np.asarray(M[:3, :3], "f4"); Q = A / np.linalg.norm(A[:, 0])
        for n, p in s.parts.items():
            V, N = s.takes[name].points(n, t)
            if shift is not None: V = V + shift[n]
            m, a = R.mesh[p.name]; a["p"] = V @ A.T + M[:3, 3].astype("f4"); a["n"] = a["sn"] = N @ Q.T; R._mesh_cache[p.name]["moved"] = True; R.d.hr_update(m, ptr(a))


def cloth(p, q, name):
    """作品の服の部品 → 開き口や板の境で分けた部品（色と材質は作品の物）"""
    r = copy.copy(p); n, i = len(p.V), q["src"]
    for a, x in vars(p).items():
        if isinstance(x, np.ndarray) and x.ndim and len(x) == n and a not in ("T", "mat"): setattr(r, a, x[i].copy())
    r.name = name; r.T, r.mat, r.weld = q["T"].astype(p.T.dtype), q["mat"], q["weld"].astype(int); r.W, r.keys, r.nkeys, r.N, r.Nk = {}, {}, {}, None, None; r.V = np.asarray(r.V, "f4"); return r


def under(base, folder):
    """→ (はく物, 代わりに隠す部品)。すぐ下の肌は、曲げたときに抜けないよう、引っ込める差 TUCK を足しておく"""
    import pickle
    f = store.home(folder) / "under.pkl"
    if not f.is_file(): return [], []
    with open(f, "rb") as h: d = pickle.load(h)
    L = []
    for n, p in d["parts"].items(): q = copy.copy(p); q.name = PRE + n; q.W = {b: w for b, w in p.W.items() if b in base.rig.i}; L.append(q)
    s = base.parts["Face.Skin"]; V = np.concatenate([np.asarray(p.V, float) for p in L]); k = np.cumsum([0] + [len(p.V) for p in L[:-1]]); T = np.concatenate([p.T + i for p, i in zip(L, k)]); tr = Tree(V, T); lo, hi = V.min(0) - .01, V.max(0) + .01; X = np.asarray(s.V, float); i = np.flatnonzero(((X > lo) & (X < hi)).all(1)); y, g = tr.near(X[i]); k = i[np.linalg.norm(X[i] - y, axis=1) < .012]; N = np.asarray(s.N if s.N is not None else normals(s.V, s.T, s.weld), float); m = np.zeros_like(X); m[k] = -.008 * N[k] / np.maximum(np.linalg.norm(N[k], axis=1, keepdims=True), 1e-9); s.keys = {**s.keys, TUCK: m}; return L, [n for n in d["hide"] if n in base.parts]


def pose(take, rig, D, P, t):
    """撮り置きの t 秒 (n,) の姿勢を、作品の骨の並びへ入れる。撮り置きに無い骨は親に付いて動く"""
    from ..film.effects import sample
    A, B = sample(take.D, take.P, np.clip(np.asarray(t, float) * take.fps, 0, take.n - 1)); i = {n: k for k, n in enumerate(take.bones)}; D, P = D.copy(), P.copy()
    for b, n in enumerate(rig.names):      # 親が先に並ぶ
        if n in i: D[b], P[b] = A[i[n]], B[i[n]]
        elif rig.p[b] >= 0: a = rig.p[b]; D[b] = D[a]; P[b] = P[a] + np.einsum("fij,j->fi", D[a], rig.H[b] - rig.H[a])
    return D, P


class Shots:
    """通しのコマ → どの服をどう描くか"""
    def __init__(s, wear, outfit=None): s.wear, s.rows, s.outfit = wear, [], outfit

    def draw(s, st, P, f):
        R, W = st.R, s.wear; st._ensure_scene(); W.ready(R); r = next((r for r in s.rows if r["a"] <= f < r["b"]), None)
        o = s.outfit
        if o and (r is None or "look" not in r) and o.on: o.clear(R)
        if r is None: W.show(R, False, False); return
        if "look" in r: o.draw(R, r["look"](f - r["a"]), r["M"], s.weights(st, P, f), floor=r.get("floor")); return
        W.show(R, True, r["act"] is not None)
        W.bend(R, s.weights(st, P, f))
        if r["act"]: W.cloth(R, r["act"], float(r["t"][f - r["a"]]), r["M"])

    def weights(s, st, P, f):
        w = {k: float(np.ravel(v)[f if np.size(v) > 1 else 0]) for k, v in s.drive(st, P).items()}
        for k, v in P.w.items(): w[k] = w.get(k, 0.) + float(np.ravel(v)[f if np.size(v) > 1 else 0])
        return w

    def drive(s, st, P):
        if getattr(s, "_drive", (None,))[0] is not P.D: s._drive = P.D, st.base.drive(P.D)
        return s._drive[1]


def place(root, lift): M = np.array(root, float); M[:3, 3] += M[:3, :3] @ [0, 0, lift]; return M


def spot(q, root):
    """カットの place・turn → 骨格の座標での (回転, 移動)"""
    a = np.radians(float(q.get("turn", 0))); c, i = np.cos(a), np.sin(a); return np.array([[c, -i, 0], [i, c, 0], [0, 0, 1.]]), np.linalg.inv(root[:3, :3]) @ [*q.get("place", (0, 0))[:2], 0.]


def whole_cut(s, P, q, a, b, rep, x, touched):
    """全身の着替えのカット（full.py）"""
    o, act, full = s._outfit, act_of(q), whole(); foot = s.rig.i["Foot.L"]; C = o.clips["offL"]; n = b - a
    if act:
        t = np.clip(float(q.get("motion_start", 0)) + (x[a:b] - a) / P.fps * float(q.get("speed", 1.)), 0, o.seconds(act)); L = [o.pose(act, u, P.D[:, a + i], P.P[:, a + i]) for i, u in enumerate(t)]; lift = float(P.P[foot, a, 2] - C.P[o.idx["Foot.L"], 0, 2]); Z, e = spot(q, s.root); P.D[:, a:b] = Z @ np.stack([d for d, _ in L], 1); P.P[:, a:b] = np.stack([p for _, p in L], 1) @ Z.T + e + [0, 0, lift]; M = np.eye(4); M[:3, :3], M[:3, 3] = Z, e; touched[a:b] = True; P.dress.rows.append(dict(a=a, b=b, act=act, t=t, M=place(P.root[a] @ M, lift), look=lambda i, t=t: o.look(act, t[i])))
        rep.update(before=None, after=None, numbers={}, motion=f"着脱：{act}", seconds=round(n / P.fps, 2), ok=True, result="合格", issues=[], note=f"全身の記録（{o.seconds(act):.1f} 秒）を再生" + ("" if t[-1] >= o.seconds(act) - .05 else f"。{t[-1]:.1f} 秒の所で切れています")); return
    K = o.look(None, 0.); fl = q["dress"].get("floor") if isinstance(q["dress"], dict) else None; M = np.eye(4); lift = float(P.P[foot, a, 2] - C.P[o.idx["Foot.L"], 0, 2])
    if fl: c, i = np.cos(np.radians(fl[2])), np.sin(np.radians(fl[2])); M[:3, :3] = np.array([[c, -i, 0], [i, c, 0], [0, 0, 1]]) @ s.root[:3, :3]; M[:3, 3] = [fl[0], fl[1], s.height(fl[0], fl[1])]; M = place(M, lift)
    else: K = {**K, "loose": [], "skirt": None}
    P.dress.rows.append(dict(a=a, b=b, act=None, M=M, look=lambda i, K=K: K))


def apply(s, P, shots):
    """解き終わった Plan の、着脱のカットだけを差し替える。shots: 元のカット（着脱の書き方が残っている物）"""
    if s.base is None: raise ValueError("着脱のカットには人物が必要です")
    from .. import film, move
    from ..shade import nose
    from ..stage import _angle_fix
    wear = getattr(s, "_wear", None) or Wear(s.base, s.actor); s._wear = wear; big = whole(); need = any(act_of(q) in big.ACTS or state_of(q) == big.STATE for q in shots); outfit = s._outfit = getattr(s, "_outfit", None) or (big.Outfit(s.base, s.actor, wear) if need else None); P.dress = Shots(wear, outfit); F = [(c.start, c.start + c.n) for c in P.cams]; P.D, P.P = np.array(P.D), np.array(P.P); x = np.asarray(P.motion_clock, float); rig = s.rig; foot = rig.i["Foot.L"]; mk = dict(marks=s.marks); touched = np.zeros(P.F, bool)
    for q, (a, b), rep in zip(shots, F, P.report["shots"]):
        act, off = act_of(q), state_of(q)
        if act in big.ACTS or off == big.STATE: whole_cut(s, P, q, a, b, rep, x, touched); continue
        if act:
            T = wear.takes[act]; t = float(q.get("motion_start", 0)) + (x[a:b] - a) / P.fps * float(q.get("speed", 1.)); D, Q = pose(T, rig, P.D[:, a:b], P.P[:, a:b], t); lift = float(P.P[foot, a, 2] - T.P[T.bones.index("Foot.L"), 0, 2]); Z, o = spot(q, s.root); P.D[:, a:b] = Z @ D; P.P[:, a:b] = Q @ Z.T + o + [0, 0, lift]; M = np.eye(4); M[:3, :3], M[:3, 3] = Z, o; touched[a:b] = True; P.dress.rows.append(dict(a=a, b=b, act=act, t=np.clip(t, 0, T.seconds), M=place(P.root[a] @ M, lift)))
            rep.update(before=None, after=None, numbers={}, motion=f"着脱：{act}", seconds=round((b - a) / P.fps, 2), ok=True, result="合格", issues=[], note=f"撮り置き（{T.seconds:.1f} 秒）を再生" + ("" if t[-1] >= T.seconds - .05 else f"。{t[-1]:.1f} 秒の所で切れています") + ("" if t[-1] <= T.seconds + .5 else "。終わりの形で止まっています"))
        elif off:
            r = dict(a=a, b=b, act=None); fl = q["dress"].get("floor") if isinstance(q["dress"], dict) else None
            if fl:
                T = wear.takes["外す"]; lift = float(P.P[foot, a, 2] - T.P[T.bones.index("Foot.L"), 0, 2]); c, i = np.cos(np.radians(fl[2])), np.sin(np.radians(fl[2])); M = np.eye(4); M[:3, :3] = np.array([[c, -i, 0], [i, c, 0], [0, 0, 1]]) @ s.root[:3, :3]; M[:3, 3] = [fl[0], fl[1], s.height(fl[0], fl[1])]; r.update(act="外す", t=np.full(b - a, T.seconds), M=place(M, lift))
            P.dress.rows.append(r)
    tuck = np.zeros(P.F)
    for r in P.dress.rows:
        if "look" not in r: tuck[r["a"]:r["b"]] = 1.
    more = {k: np.zeros(P.F) for r in P.dress.rows if "look" in r for f in range(r["b"] - r["a"]) for k in r["look"](f)["w"]}
    for r in P.dress.rows:
        if "look" in r:
            for f in range(r["a"], r["b"]):
                for k, v in r["look"](f - r["a"])["w"].items(): (tuck if k == TUCK else more[k])[f] = v
    more.pop(TUCK, None); P.w |= more
    P.w[TUCK] = tuck
    if not touched.any(): return P
    H = s.spec["character"]["body"]["height"]; size = P.size; P.A = film.anchors(rig, P.D, P.P, P.root, H, **mk); P.cams = film.cameras(P.shots, P.fps, P.A, s.height, size[0] / size[1]); g = film.gaze(P.shots, P.fps, rig, P.D, P.P, P.root, P.cams, **mk); w = film.face_weights(P.shots, P.fps, g, folder=str(s.folder), marks=s.marks)
    for k, v in move.knees(rig, P.D, s.base).items(): w[k] = np.maximum(w.get(k, 0), v)
    w |= film.correct(P.cams, rig, P.D, P.P, P.root, w, gain=_angle_fix(s.look), **mk); eye = np.concatenate([c.eye for c in P.cams]); w[nose.HIDE] = nose.hide(film.angles(rig, P.D, P.P, P.root, eye, s.marks)[0], px=s.pixels(P, size), part=s.base.parts.get("鼻の印")); full = lambda v: np.array(np.broadcast_to(np.ravel(v), (P.F,)), float); new = {}
    for k in set(w) | set(P.w): new[k] = np.where(touched, full(w.get(k, 0.)), full(P.w.get(k, 0.)))
    P.w = new; P.w[TUCK] = tuck; P.w |= more; P.fx = film.track(P.shots, P.fps, P.cams, P.A); return P
