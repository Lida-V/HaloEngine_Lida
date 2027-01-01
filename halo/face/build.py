# Copyright (c) 2026 Lida
"""目印に合わせた新しい素体を作って保存する。"""
import json, shutil
import numpy as np
from ..core import roles
from ..core.geom import ROOT, Tree, weld, ss, unit
from . import fit as F, paint
DIR = ROOT / "assets/base"


class Raw:
    """素体のファイルを読んだ物（mm）。あご先を fit.CHIN、あご先〜頭頂を fit.HEAD にそろえた座標で持つ。実寸へは real で戻す。
    部品と材質は、名前ではなく役割（core/roles.py）で探す。like: そろえ方を借りる Raw（作った物を、元の素体と同じ座標で測るとき）"""
    def __init__(s, name, like=None):
        s.dir = DIR / name; s.info = json.loads((s.dir / "base.json").read_text("utf8")); z = np.load(s.dir / "base.npz"); s.z = {k: z[k] for k in z.files}; s.i = {p["name"]: i for i, p in enumerate(s.info["parts"])}; s.roles = roles.table(s.info)
        if like is None: k = np.unique(s.T(s.face)[np.isin(s.kind(s.face), ("skin", "skin_plain"))]); c = np.asarray(s.info["landmarks"]["chin"], float); s.at, s.u = c, float((s.z[f"{s.i[s.face]}_V"][k, 2].max() - c[2]) * 1000 / F.HEAD)
        else: s.at, s.u = like.at, like.u
        s.same = abs(s.u - 1) < 1e-6 and np.abs(s.at * 1000 - F.CHIN).max() < 1e-4
        if not s.same:
            for k in s.z:
                if k.endswith("_V"): s.z[k] = (s.z[k].astype(float) - s.at) / s.u + F.CHIN / 1000
                elif "_k" in k and k.endswith("d"): s.z[k] = s.z[k].astype(float) / s.u
    @property
    def ruled(s): return (s.dir / "head.npz").is_file()   # head() の規則から作った素体か
    def real(s, p): return (np.asarray(p, float) - F.CHIN / 1000) * s.u + s.at   # m → 実寸の m
    @property
    def face(s):
        """顔の部品の名前。選び方は core/base.py の Base.face と同じ"""
        return s.info["face"] if "face" in s.info else max(s.i, key=lambda n: (len(s.keys(n)), len(s.z[f"{s.i[n]}_V"])))
    def V(s, n): return s.z[f"{s.i[n]}_V"].astype(float) * 1000
    def T(s, n): return s.z[f"{s.i[n]}_T"].astype(np.int64)
    def mat(s, n): return s.z[f"{s.i[n]}_mat"].astype(int)
    def mats(s, n): return s.info["parts"][s.i[n]]["mats"]
    def keys(s, n): return s.info["parts"][s.i[n]]["keys"]
    def kinds(s, n): return {s.roles[m] for m in s.mats(n)}
    def kind(s, n): return np.array([s.roles[m] for m in s.mats(n)])[s.mat(n)]   # 面ごとの役割
    def named(s, *k): return [m for m, r in s.roles.items() if r in k]
    def head(s): return [n for n in s.i if n not in (s.info.get("hip_skin"), s.info.get("underwear")) and s.kinds(n) != {"nail"}]   # 体だけの部品を除く
    def find(s, kind, side=None, pick=max):
        """役割 kind だけでできた部品。side: "L" か "R"（本人の左右）。いくつもあれば、広がりのいちばん大きい物（まつ毛は pick=max で上、min で下）"""
        L = [n for n in s.i if n != s.face and s.kinds(n) == {kind} and (side is None or (s.V(n)[:, 1].mean() > 0) == (side == "L"))]
        if not L: raise ValueError(f"{s.dir.name}: 役割 {kind} の部品がありません" + (f"（{side}）" if side else ""))
        return pick(L, key=lambda n: s.V(n)[:, 2].mean()) if kind == "lash" else max(L, key=lambda n: np.ptp(s.V(n), axis=0).max())
    @property
    def skins(s): return [s.face] + [n for n in s.i if n != s.face and n in s.head() and s.kinds(n) <= {"skin", "skin_plain"}]   # 顔と、別の部品になっている耳
    def view(s, fn=lambda n, v: v):
        """fit.measure に渡す形。fn(部品名, 点) → 写した点"""
        L = [(fn(n, s.V(n)), s.T(n), s.kind(n)) for n in s.skins]; o = np.cumsum([0] + [len(v) for v, _, _ in L]); P = dict(face=(np.concatenate([v for v, _, _ in L]), np.concatenate([t + a for (_, t, _), a in zip(L, o)]), np.concatenate([k for _, _, k in L])))
        for sd in "LR":
            for a, n in dict(sclera=s.find("sclera", sd), iris=s.find("iris", sd), upper=s.find("lash", sd), lower=s.find("lash", sd, min), brow=s.find("brow", sd)).items(): P[f"{a}.{sd}"] = (fn(n, s.V(n)), s.T(n))
        return P
    def edge(s, A, B):
        """顔の部品の、役割 A の面と B の面の境の点"""
        V, T, k = s.V(s.face), s.T(s.face), s.kind(s.face); w = weld(V, .01); rep = np.unique(w, return_index=True)[1]; g = lambda S: np.unique(w[T[np.isin(k, S)]]); return V[rep[np.intersect1d(g(A), g(B))]]
    @property
    def rim(s):
        """口の縁の点の番号（口の中の材質の境）"""
        V, T = s.V(s.face), s.T(s.face); wd = weld(V, .01); g = wd[T[s.kind(s.face) == "oral"]]; E = np.sort(np.concatenate([g[:, [0, 1]], g[:, [1, 2]], g[:, [2, 0]]]), 1); u, c = np.unique(E, axis=0, return_counts=True); k = np.unique(u[c == 1]); first = np.full(wd.max() + 1, -1); first[wd[::-1]] = np.arange(len(wd))[::-1]; return first[k]
    @property
    def body(s):
        """体の肌の材質名：顔の部品の肌のうち、いちばん下まである物"""
        V, T, m, n = s.V(s.face), s.T(s.face), s.mat(s.face), s.mats(s.face); return min((x for i, x in enumerate(n) if s.roles[x] == "skin" and (m == i).any()), key=lambda x: V[T[m == n.index(x)], 2].min())
    @property
    def neck(s):
        """体の肌と頭の肌の境の点"""
        V, T, m, b = s.V(s.face), s.T(s.face), s.mat(s.face), s.mats(s.face).index(s.body); w = weld(V, .01); rep = np.unique(w, return_index=True)[1]; o = np.isin(s.kind(s.face), ("skin", "skin_plain")) & (m != b); r = np.intersect1d(np.unique(w[T[m == b]]), np.unique(w[T[o]])); return V[rep[r]]


def brow_map(b0, t, tree, tree0):
    """眉は帯の中心線と太さで置き直し、新しい肌の上へ載せる"""
    c0, c1 = F.resample(b0["brow"], 60), F.resample(t["brow"], 60); k = t["brow_width"] / b0["brow_width"] if t.get("brow_width") else 1.; k = np.clip(k, .5, 2.2)
    def f(P):
        g = np.where(P[:, 1] >= 0, 1., -1.); q = P[:, 1:] * np.c_[g, np.ones(len(P))]; u = (q[:, 0] - c0[0, 0]) / (c0[-1, 0] - c0[0, 0]); s = np.linspace(0, 1, 60); uc = np.clip(u, 0, 1); z0 = np.interp(uc, s, c0[:, 1]); y1 = np.interp(uc, s, c1[:, 0]) + (u - uc) * (c1[-1, 0] - c1[0, 0]); z1 = np.interp(uc, s, c1[:, 1]) + (q[:, 1] - z0) * k; x0 = F.hits(tree0, P[:, 1], P[:, 2])[0]; x1 = F.hits(tree, y1 * g, z1)[0]; return np.c_[x1 + np.maximum(P[:, 0] - x0, .35), y1 * g, z1]
    def key(v, d):   # 眉を動かした先でも、肌からの浮きを保つ
        q = v + d; q[:, 0] = np.maximum(q[:, 0], F.hits(tree, q[:, 1], q[:, 2])[0] + np.maximum(v[:, 0] - F.hits(tree, v[:, 1], v[:, 2])[0], .35) + .4 + np.maximum(d[:, 0], 0)); return q
    f.key = key; return f


# 点の並び・表情のキーは、選んだ素体の物をそのまま変形して使う（画角の補正などの独自のキーも同じ）
def make(raw, t, side=None, iters=3, log=None):
    """raw: 素体、t: 行き先（fit.to_mm）。戻り値 (部品名 → 写像, 測り直した目印, 始めの目印)"""
    F.use(raw); W = F.Warp(); b0 = None; tree0 = Tree(*raw.view()["face"][:2]); BALLS = ("iris", "sclera", "cornea", "glint"); eye = lambda n: bool(raw.kinds(n) & {*BALLS}) or raw.kinds(n) == {"socket"} and not raw.keys(n)   # まぶたと一緒に動かない奥の殻は、眼球と一緒に移す
    def now():
        P = raw.view(lambda n, v: W.eye(v, "iris" in raw.kinds(n)) if eye(n) else v if "brow" in raw.kinds(n) else W.full(v)); tr = Tree(*P["face"][:2])
        if b0 is not None:
            f = brow_map(b0, t, tr, tree0)
            for s in "LR": n = f"brow.{s}"; P[n] = (f(P[n][0]), *P[n][1:])
        m = F.measure(P); m["tree"] = tr; return m if b0 is None else m | dict(ear_x=b0["ear_x"])
    b = now(); first = b
    if "crown" in t and min(t["crown"]) < .995: W.side(F.crown_step(b, t)); b = now()
    for it in range(iters):
        W.side(F.head_step(b, t, side, 1. if it == 0 else .9))
        W.iris = np.asarray(t["iris"], float).copy(); W.t[1:] = W.iris[:2] - F.IRIS[:2]; p = np.array([[F.ball(*F.IRIS[:2]) + 2, *F.IRIS[:2]]]); W.t[0] = (W.skin(p) - p)[0, 0]; W.ky = max(1., (t["upper"][-1, 0] + 1.5 - F.BALL[1] - W.t[1]) / (F.RAD[1] * .93)); b0 = first; b = now()
        W.side(F.eye_step(b, t)); b = now()
        if log is not None: log.append({k: float(np.max(v)) for k, v in F.errors(b, t).items()})
    if "neck" in t:   # 首は、頭の形が決まってから
        f = raw.face; W.neck = F.neck_step(W.skin(raw.V(f)), raw.T(f)[np.isin(raw.kind(f), ("skin", "skin_plain"))], t, side)
    bm = brow_map(b0, t, b["tree"], tree0); fn = {}
    for n in raw.head(): fn[n] = (lambda P, i=bool(raw.kinds(n) & {"iris", "glint"}): W.eye(P, i)) if eye(n) else bm if "brow" in raw.kinds(n) else W.full
    return fn, b, first, W


def save(raw, fn, name, meta, extra=None, W=None):
    """写像を休止の形と表情の行き先へ掛けて、assets/base/<name>/ に書く"""
    d = DIR / name; d.mkdir(parents=True, exist_ok=True); out = dict(raw.z); info = json.loads(json.dumps(raw.info)); info["name"] = name
    face = raw.face; T = raw.T(face); a0 = fn[face](raw.V(face)); fix = paint.Unflip(raw); a1 = fix(raw.V(face), paint.seal(raw, paint.calm(raw, a0)))
    from scipy.spatial import cKDTree
    sk = np.unique(T[np.isin(raw.kind(face), ("skin", "skin_plain"))]); kd = cKDTree(a0[sk]); shift = (a1 - a0)[sk]
    t0, t1 = Tree(a0, T), Tree(a1, T)
    def ride(v, front=False):   # まつ毛・二重は、ならした肌と一緒に動かす。眉は前後だけ
        if front: d = np.nan_to_num(F.hits(t1, v[:, 1], v[:, 2])[0] - F.hits(t0, v[:, 1], v[:, 2])[0]); return v + np.c_[np.clip(d, -4, 5), 0 * d, 0 * d]
        d, k = kd.query(v, k=16); w = np.exp(-.5 * (d / 1.6) ** 2) + 1e-9; return v + (shift[k] * (w / w.sum(1, keepdims=True))[..., None]).sum(1)
    for n, f in fn.items():
        i = raw.i[n]; V = raw.V(n); v = f(V); rest = a1 if n == face else ride(v, "brow" in raw.kinds(n)) if raw.kinds(n) & {"lash", "line", "brow", "lid_shade"} or raw.kinds(n) == {"socket"} and raw.keys(n) else v; out[f"{i}_V"] = (rest / 1000).astype(np.float32); B, S = [], []
        for a, k in enumerate(raw.keys(n)): h, q = raw.z[f"{i}_k{a}i"], raw.z[f"{i}_k{a}d"].astype(float) * 1000; B.append(V[h] + q); S.append(h)
        if not B: continue
        if "brow" in raw.kinds(n): R = [f.key(v[h], b - V[h]) for h, b in zip(S, B)]
        else: q = f(np.concatenate(B)); R = np.split(q, np.cumsum([len(x) for x in B])[:-1])
        for a, (h, r) in enumerate(zip(S, R)):
            u = r - v[h]
            if n == face and not raw.keys(n)[a].startswith(("AFXF_Knee", "Pose.")): X, Y = V.copy(), rest.copy(); X[h] = B[a]; Y[h] += u; Z = fix(X, Y, .1, 24, True); more = np.flatnonzero((np.abs(Z - Y).max(1) > 1e-5) | (np.abs(Y - rest).max(1) > 1e-7)); u = (Z - rest)[more]; out[f"{i}_k{a}i"] = more.astype(np.int32)
            out[f"{i}_k{a}d"] = (u / 1000).astype(np.float32)
    if raw.ruled:
        from .parts import rebuild
        rebuild(raw, out, info, W)
    from .view import mixes
    paint.settle(raw, fix, out, raw.i[face], mixes(list(raw.keys(face))).values())
    if extra: extra(raw, out, info, d)
    info["face"], info["face_look"] = face, meta
    if raw.same: out = {k: v.astype(np.float32) if v.dtype == np.float64 else v for k, v in out.items()}
    else: out = {k: raw.real(v).astype(np.float32) if k.endswith("_V") else (v.astype(float) * raw.u).astype(np.float32) if "_k" in k and k.endswith("d") else v for k, v in out.items()}
    np.savez_compressed(d / "base.npz", **out)
    for f in set(info["images"].values()):
        if not (d / f).exists() or (raw.dir / f).exists() and f not in meta.get("own", []): shutil.copyfile(raw.dir / f, d / f)
    (d / "base.json").write_text(json.dumps(info, ensure_ascii=False, indent=1), "utf8"); return d
