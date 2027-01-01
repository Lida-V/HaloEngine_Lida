# Copyright (c) 2027 Lida
"""全身の着替えの記録を作る：計算した手袋・胴着・ひもを、作品の実物の部品（刺しゅう・銀の飾り・花びら）へ写し、体の動きと一緒に場面ごとに残す。再生は full.py。
場面：offL・offR・skirt_off・bodice_off・bodice_on・skirt_on・onL・onR。スカートは撮り置き（take.py）を使い、ここでは体・髪・下に見える物だけを合わせる"""
import copy, json, os, pickle
from types import SimpleNamespace
import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree
from ..core.geom import Material, Part, Tree, lin, normals
from ..move.tools import slerp, ss5
from . import bodice, glove, lace, scene, take
from .act import FPS
from .person import pack
from .skin import part, trim, used, weld

SCENES = ("offL", "offR", "skirt_off", "bodice_off", "bodice_on", "skirt_on", "onL", "onR"); MIRROR = np.array([1, -1, 1.]); FLOOR = take.FLOOR; STEP = take.STEP
J0 = 66      # 胴着の動きのうち、ひもをほどき終えたコマ（ここから先を使う）
UPPER = ("UpperArm", "UpperArmTwist", "Forearm", "ForearmTwist", "Hand")


# ---- 網目の道具 ----
def turn_name(n): return n[:-2] + {".L": ".R", ".R": ".L"}[n[-2:]] if n[-2:] in (".L", ".R") else n.replace(".L.", ".\0.").replace(".R.", ".L.").replace(".\0.", ".R.")


def vertex_normals(V, T): n = np.zeros_like(V); f = np.cross(V[T[:, 1]] - V[T[:, 0]], V[T[:, 2]] - V[T[:, 0]]); [np.add.at(n, T[:, x], f) for x in range(3)]; return n / np.maximum(np.linalg.norm(n, axis=1), 1e-20)[:, None]


def frames(V, T):
    """点ごとの枠（面に沿う2本と、外の向き）"""
    N = vertex_normals(V, T); a = np.zeros(len(V), int); a[T[:, 0]] = T[:, 1]; a[T[:, 1]] = T[:, 2]; a[T[:, 2]] = T[:, 0]; q = V[a] - V; q -= N * (q * N).sum(1)[:, None]; q /= np.maximum(np.linalg.norm(q, axis=1), 1e-12)[:, None]; return np.stack([q, np.cross(N, q), N], 2)


def smooth_normals(n, T, k=14):
    e = np.vstack([T[:, [0, 1]], T[:, [1, 2]], T[:, [2, 0]]])
    for _ in range(k): z = n.copy(); [np.add.at(z, e[:, x], n[e[:, 1 - x]]) for x in (0, 1)]; n = z / np.maximum(np.linalg.norm(z, axis=1), 1e-20)[:, None]
    return n


def pieces(T, n): return connected_components(coo_matrix((np.ones(len(T) * 3), (T.ravel(), np.roll(T, 1, 1).ravel())), (n, n)), False)[1]


def tube(P, r=.0019, k=8):
    """ひもの折れ線 → 筒"""
    d = np.gradient(P, axis=0); d /= np.linalg.norm(d, axis=1)[:, None] + 1e-12; u = np.zeros_like(P); u[0] = np.cross(d[0], [.3, .5, .8])
    for i in range(1, len(P)): u[i] = u[i - 1] - d[i] * (u[i - 1] @ d[i]); u[i] /= np.linalg.norm(u[i]) + 1e-12
    u[0] = u[1]; v = np.cross(d, u); a = np.arange(k) * 2 * np.pi / k; V = (P[:, None] + r * (np.cos(a)[None, :, None] * u[:, None] + np.sin(a)[None, :, None] * v[:, None])).reshape(-1, 3); i, j = np.meshgrid(np.arange(len(P) - 1), np.arange(k), indexing="ij"); q = lambda x, y: (x * k + y % k).ravel(); return V, np.vstack([np.c_[q(i, j), q(i + 1, j), q(i + 1, j + 1)], np.c_[q(i, j), q(i + 1, j + 1), q(i, j + 1)]])


def paint(name, color, ink=None):
    m = Material(name, lin(color), "cloth"); m.vcol = False
    if ink is not None: m.ink = ink
    return m


def plain(name, V, T, m, W=None): return Part(name, np.asarray(V, "f4"), T, W=W or {"Pelvis": np.ones(len(V), "f4")}, mats=[m])


def take_faces(p, keep, name):
    """部品の一部の面だけの写し"""
    q = copy.copy(p); q.T, q.mat = p.T[keep], np.asarray(p.mat)[keep]; q.quads = q.lost = None; q.nkeys = {}; q = pack(q); q.name = name; return q


def flip(p):
    """左右の鏡"""
    q = copy.copy(p); q.V = (q.V * MIRROR).astype("f4"); q.T = q.T[:, ::-1].copy(); q.W = {turn_name(a): w for a, w in q.W.items()}; q.keys = {turn_name(a): (x * MIRROR).astype(x.dtype) for a, x in q.keys.items()}; q.N = q.Nk = None; return q


# ---- 姿勢の道具。D（骨, コマ, 3, 3）・P（骨, コマ, 3）----
def _root(u): return u is None or u < 0
def _gap(r, D, P): return np.stack([P[i] if _root(u) else np.einsum("...ji,...j->...i", D[u], P[i] - P[u]) for i, u in enumerate(r.p)])      # 親から見た関節のずれ（骨盤のように、親と別に動く骨の動きも残る）


def _chain(r, D, O):
    P = np.zeros(O.shape)
    for i, u in enumerate(r.p): P[i] = O[i] if _root(u) else P[u] + np.einsum("nij,nj->ni", D[u], O[i])
    return P


def mirror(r, D, P):
    """左右を入れ替えた姿勢。髪・布の揺れは親に付ける"""
    Q = np.zeros_like(D); o = _gap(r, D, P); q = np.zeros_like(o); H = np.asarray(r.H, float)
    for i, a in enumerate(r.names):
        u, b = r.p[i], turn_name(a)
        if _root(u) or (b in r.i and (b != a or abs(H[i][1]) < .002) and not a.startswith(("Skirt", "Hair", "Halo"))): k = r.i.get(b, i); Q[i] = MIRROR[:, None] * D[k] * MIRROR; q[i] = o[k] * MIRROR
        else: Q[i] = Q[u]; q[i] = H[i] - H[u]
    return Q, _chain(r, Q, q)


def blend(r, A, B, w):
    """姿勢 A = (D, P)（1コマ）から B へ。w（コマ,）"""
    loc = lambda D: np.stack([D[i] if _root(u) else D[u].T @ D[i] for i, u in enumerate(r.p)]); a, c = loc(A[0]), loc(B[0]); n = len(w); D = np.zeros((len(r.p), n, 3, 3)); oa, ob = _gap(r, *A), _gap(r, *B)
    for i, u in enumerate(r.p): L = slerp(np.repeat(a[i][None], n, 0), np.repeat(c[i][None], n, 0), w); D[i] = L if _root(u) else D[u] @ L
    return D, _chain(r, D, oa[:, None] * (1 - w[None, :, None]) + ob[:, None] * w[None, :, None])


def soften(r, D, P, j, k):
    """つないだ所 j の段差を、後ろの k コマでなじませる"""
    A = D[:, j - 1].copy(), P[:, j - 1].copy()
    for f in range(j, min(j + k, D.shape[1])): q, p = blend(r, A, (D[:, f].copy(), P[:, f].copy()), ss5(0, 1, np.array([(f - j + 1) / (k + 1)]))); D[:, f], P[:, f] = q[:, 0], p[:, 0]


def hair_back(r, chains, D, P):
    """かがむ間、長い髪を背中と腰に沿わせる（そのままだと、体を突き抜けて前へ出る）。立っている時は元の揺れのまま"""
    L = {x for c in chains if c["kind"] == "hair" for x in c["bones"]}; iu, ip = r.i["UpperChest"], r.i["Pelvis"]; n = D.shape[1]; w = ss5(6, 26, np.degrees(np.arccos(np.clip(D[iu][:, 2, 2], -1, 1)))); H = np.asarray(r.H, float); o = _gap(r, D, P); Q = D.copy()
    for i, a in enumerate(r.names):
        u = r.p[i]
        if _root(u): continue
        if a in L: Q[i] = slerp(D[i], slerp(D[iu], D[ip], np.full(n, float(np.clip((1.12 - H[i, 2]) / .25, 0, 1)))), w)
        elif r.names[u] in L: Q[i] = Q[u]
    return Q, _chain(r, Q, o)


class Set:
    """場面を作る元：組み立て済みの人物、服の下まである体、計算した手袋・胴着・ひも"""
    def __init__(s, base, who, c, folder, made):
        s.b, s.who, s.c, s.w, s.folder, s.made = base, who, c, c.wardrobe, folder, made; s.r = who.rig; s.take = {n: take.Take(take.home(folder) / f"{n}.npz") for n in take.NAMES} if "ropes" in made else {}; s.arm = glove.Arm(who); s.gloves = tuple(s.w["glove"]["soft"] + s.w["glove"]["hard"])

    # ---- 腕 ----
    def sleeve(s, name):
        """手袋の下で面が抜けている・引っ込めてある左腕の肌"""
        k = s.who.skin; have = {tuple(x) for x in np.sort(s.b.face.T, 1).tolist()}; row = {tuple(x): i for i, x in enumerate(k.T.tolist())}; low = np.linalg.norm(s.b.face.V[k.src].astype(float) - k.V, axis=1) > 2e-4; q = take_faces(k, [row[tuple(x)] for x in s.arm.T.tolist() if low[x].any() or tuple(np.sort(k.src[x]).tolist()) not in have], name); del q.src; return q      # src：服の無い体での点の番号。組み立て済みの人物と同じ。low：手袋の下で引っ込めてある所

    def bare(s, right, name): q = s.sleeve(name); q = flip(q) if right else q; q.name = name; return q

    def glove(s, name):
        """手袋の1場面。右は、左の計算を鏡に写し、右の本物の部品へ付ける"""
        mode, right = name[:-1], name[-1] == "R"; o = s.made["glove_" + mode]; M = MIRROR if right else np.ones(3); b, r, w = s.b, s.r, s.w["glove"]; X, V0, T0 = o.X, o.V0, o.T; body = o.body.astype(float); BT = s.arm.BT; BR = s.arm.V[s.arm.first]; G0 = frames(V0, T0); tr = cKDTree(V0); move, still, tie = {}, {}, {}
        for a in s.gloves:
            p = b.parts[a]; mine = ((p.V[p.T][..., 1] * M[1]) > 0).all(1); q = move[a + ".左"] = take_faces(p, mine, a + ".左"); q.W = {}; q.keys = {}; Y = q.V.astype(float) * M
            if (mode, right) in (("off", False), ("on", True)) and not mine.all(): h = copy.copy(p); h.T, h.mat = p.T[~mine], np.asarray(p.mat)[~mine]; h.quads = None; still[a] = h      # もう片方は、まだ（もう）着けている
            if a in w["soft"]: d, i = tr.query(Y, 5); u = 1 / (d + .001) ** 2; tie[a] = i, u / u.sum(1)[:, None], np.einsum("nkji,nkj->nki", G0[i], Y[:, None] - V0[i])
            else:      # 花びらは、1枚ずつ形を保って付いて行く
                l = pieces(q.T, len(Y)); tie[a] = [(m, tr.query(Y[m[d < d.min() + .004]].mean(0), 45)[1]) for u in np.unique(l) for m in [np.flatnonzero(l == u)] for d in [tr.query(Y[m])[0]]], Y
        if not still: q = s.bare(not right, "腕の肌.別"); still[q.name] = q
        skin = s.sleeve("腕の肌"); AV = skin.V.astype(float); j = cKDTree(BR).query(AV)[1]; near = np.unique(np.round(AV / 1e-6).astype(np.int64), axis=0, return_inverse=True)[1].ravel(); n = vertex_normals(AV, skin.T); z = np.zeros((near.max() + 1, 3)); np.add.at(z, near, n); AN = z[near]; AN /= np.maximum(np.linalg.norm(AN, axis=1), 1e-20)[:, None]
        pose = s.posed(skin, o.D, o.P); move["腕の肌"] = flip(skin) if right else skin; FV = b.face.V.astype(float) * M; d, i = cKDTree(BR).query(FV); FI = np.flatnonzero((FV[:, 1] > .2) & (d < .002)); FM = i[FI]; FN = vertex_normals(BR, BT)[FM]; pull = []; F = np.arange(o.cut, len(X)); V = {a: [] for a in move}

        def lift(Y, f, need):
            """肌から need より近い点・中へ入った点を、肌の外へ浮かせる"""
            p, t = Tree(body[f], BT).near(Y)[:2]; m = bodice.face_normals(body[f], BT)[np.asarray(t).reshape(len(Y), -1)[:, 0]]; return Y + m * np.where(np.linalg.norm(Y - p, axis=1) < .006, np.maximum(need - ((Y - p) * m).sum(1), 0), 0)[:, None]
        for f in F:
            E = frames(X[f], T0); cloth = cKDTree(X[f]); V["腕の肌"].append(pose(f, AV - AN * (.0030 * np.clip((.010 - cloth.query(body[f][j])[0]) / .004, 0, 1))[:, None])); pull.append(.0020 * np.clip((.009 - cloth.query(body[f][FM])[0]) / .004, 0, 1))      # 布の下に隠れる肌は引っ込める
            for a in s.gloves:
                if a in w["soft"]: i, u, l = tie[a]; Y = lift(((X[f][i] + np.einsum("nkij,nkj->nki", E[i], l)) * u[..., None]).sum(1), f, np.where(l[:, 0, 2] > -.0004, .0034, .0018) if a in (w["part"], w["cuff"]) else .0040)
                else:
                    L, R0 = tie[a]; Y = np.zeros_like(R0)
                    for m, i in L: R, h = bodice.fit(V0[i], X[f][i]); Y[m] = R0[m] @ R.T + h
                V[a + ".左"].append(Y)
        D, P = (mirror(r, o.D, o.P) if right else (o.D, o.P)); k = np.array(pull); top = k.max(0); g = top > 1e-5; out = SimpleNamespace(D=D[:, F], P=P[:, F], move=move, still=still, hide=list(s.gloves), skirt=None, tuck=None, V={}, N={})
        for a, q in move.items(): Y = np.stack(V[a]) * M; out.V[a] = Y; out.N[a] = [normals(y, q.T, q.weld) if a == "腕の肌" else vertex_normals(y, q.T) for y in Y]
        out.pull = k[:, g].sum(1) / max(top[g].sum(), 1e-9); out.arm = ((FV[FI] * M)[g].astype("f4"), (-FN[g] * top[g][:, None] * M).astype("f4")); return out

    def posed(s, p, D, P):
        """骨と姿勢の補正で、部品の点を動かす：(コマ, 休止の点) → 点"""
        r = s.r; K = s.b._drive(r, D); ix = [a for a in p.W if a in r.i and np.any(p.W[a])]; W = np.stack([np.asarray(p.W[a], float) for a in ix], 1); W /= np.maximum(W.sum(1, keepdims=True), 1e-9)
        def at(f, V):
            for a, x in p.keys.items():
                w = K.get(a); w = 0. if w is None else float(np.ravel(w)[f if np.size(w) > 1 else 0]); V = V + w * x if abs(w) > 1e-4 else V
            return sum(W[:, k, None] * ((V - r.H[r.i[a]]) @ D[r.i[a], f].T + P[r.i[a], f]) for k, a in enumerate(ix))
        return at

    # ---- 胴着 ----
    def torso(s):
        """胴着の下に見える物：無地のインナーと、胴着の縁のすぐ下の肌"""
        if hasattr(s, "V1"): return
        o = s.made["bodice"]; sk = s.who.skin; w = s.w; f, ST = weld(sk.V, sk.T); SV = np.asarray(sk.V, float)[f]; s.f, s.SV, s.ST = f, SV, ST; DQ = bodice.squeeze(o.b, SV, ST); bo = np.unique((lambda e: (lambda u, n: u[n == 1])(*np.unique(e, axis=0, return_counts=True)))(np.sort(np.vstack([o.b.T[:, [0, 1]], o.b.T[:, [1, 2]], o.b.T[:, [2, 0]]]), 1))); an = lambda Q: np.arctan2(Q[:, 1], Q[:, 0] - .02); az = np.linspace(-np.pi, np.pi, 181); q = o.b.V[bo]; q = q[q[:, 2] > 1.06]; i = np.argsort(an(q)); hz = np.interp(az, np.r_[an(q)[i] - 2 * np.pi, an(q)[i], an(q)[i] + 2 * np.pi], np.tile(q[i, 2], 3)); hz = np.minimum(hz, gaussian_filter1d(hz, 2., mode="wrap")); s.top = lambda Q: np.interp(an(Q), az, hz); arm = part(sk.W, UPPER)[f]; hem = w["hem"]
        def cut(lo, hi, g): k = (arm[ST] < .5).all(1) & (SV[ST][..., 2].max(1) < hi) & (SV[ST][..., 2].min(1) > lo); return trim(*used(SV, ST[k])[:2], g)
        s.V1, s.T1 = cut(.60, 1.27, lambda Q: np.minimum(s.top(Q) - .012 - Q[:, 2], Q[:, 2] - hem)); s.V2, s.T2 = cut(1.0, 1.30, lambda Q: np.minimum(Q[:, 2] - (s.top(Q) - .020), s.top(Q) + .010 - Q[:, 2])); tr = Tree(SV, ST)
        def onto(Q):
            p, k = tr.near(Q)[:2]; t = ST[np.asarray(k).ravel()]; a, u, v = SV[t[:, 0]], SV[t[:, 1]] - SV[t[:, 0]], SV[t[:, 2]] - SV[t[:, 0]]; z = p - a; uu, uv, vv, zu, zv = ((x * y).sum(1) for x, y in ((u, u), (u, v), (v, v), (z, u), (z, v))); d = np.maximum(uu * vv - uv * uv, 1e-30); y, x = (vv * zu - uv * zv) / d, (uu * zv - uv * zu) / d; return (DQ[t] * np.stack([1 - y - x, y, x], 1)[..., None]).sum(1)
        s.D1, s.D2 = onto(s.V1), onto(s.V2); s.thick = .0006 + .0014 * np.clip((hem + .035 - s.V1[:, 2]) / .03, 0, 1); s.cloth = paint("インナー", w["inner"]); m = copy.copy(s.b.face.mats[0]); m.vcol = False; m.texture = None; s.flesh = m
        o.CV = np.vstack([p.V for p in o.P]); at = np.cumsum([0] + [len(p.V) for p in o.P]); o.CT = np.vstack([p.T + a for p, a in zip(o.P, at)]); o.id = np.repeat(np.arange(3), [len(p.V) for p in o.P]); o.G = frames(o.CV, o.CT); s.parts = {}; s.tie = {}
        for n in w["bodice"]["follow"]:
            for g, q in s.halves(s.b.parts[n]): s.parts[q.name] = q; s.tie[q.name] = s.bind(q.V.astype(float), np.asarray(q.N, float), s.owner(n, q.V.astype(float), q.T, g))
        s.shut = np.concatenate([x[0] for x in o.Q]); s.lace = s.holes()

    def owner(s, name, Y, T, g):
        """点ごとの持ち主（0 布、1 左の殻、2 右の殻）。飾りは、ひとかたまりごとに決める（途中で曲がらない）"""
        c = s.w["bodice"]; hard = np.abs(bodice.angle(Y)) >= bodice.width(c)(Y[:, 2]); o = np.where(~hard, 0, np.where(Y[:, 1] >= 0, 1, 2)); o[(o > 0) & (Y[:, 0] < 0) & (np.abs(Y[:, 1]) < .012)] = 1 if g > 0 else 2      # 背中の線の上の点だけ、左右の組で決める
        if name in c["bits"]:
            w = np.unique(np.round(Y / 1e-6).astype(np.int64), axis=0, return_inverse=True)[1].ravel(); l = pieces(w[T], w.max() + 1)[w]
            for u in np.unique(l): m = l == u; o[m] = (1 if Y[m, 1].mean() >= 0 else 2) if (o[m] > 0).mean() > c["bits"][name] else 0
        return o

    def halves(s, p):
        """背中の線で左右に分ける。布に埋まっている飾りの裏側は、内側から見えるので外す"""
        b = s.made["bodice"].b
        if p.name != s.w["bodice"]["part"]: c = p.V[p.T].astype(float).mean(1); q, i = Tree(b.V, b.T).near(c)[:2]; k = ((c - q) * bodice.face_normals(b.V, b.T)[np.asarray(i).ravel()]).sum(1) > -.0010; p = copy.copy(p); p.T, p.mat = p.T[k], np.asarray(p.mat)[k]
        V = p.V.astype(float); y = V[p.T][..., 1]; back = (V[p.T][..., 0] < .0).all(1); out = []
        for g in (1, -1):
            k = (~back & (g > 0)) | (back & (np.sign(y.mean(1) + 1e-12) == g))
            if k.any(): q = copy.copy(p); Y = V.copy(); Y[(V[:, 0] < .0) & (g * V[:, 1] < 0) & (np.abs(V[:, 1]) < .012), 1] = 0.; q.V = Y.astype("f4"); q = take_faces(q, k, p.name + (".左" if g > 0 else ".右")); q.keys = {}; q.W = {}; out.append((g, q))
        return out

    def bind(s, Y, N, own):
        o = s.made["bodice"]; j = np.zeros((len(Y), 5), int); d = np.zeros((len(Y), 5))
        for h in range(3):
            m = own == h
            if m.any(): u = np.flatnonzero(o.id == h); d[m], i = cKDTree(o.CV[u]).query(Y[m], 5); j[m] = u[i]
        w = 1 / (d + .001) ** 2; return j, w / w.sum(1)[:, None], np.einsum("nkji,nkj->nki", o.G[j], Y[:, None] - o.CV[j]), np.einsum("nkji,nj->nki", o.G[j], N)

    @staticmethod
    def carry(tie, X, E): j, w, l, ln = tie; n = (np.einsum("nkij,nkj->nki", E[j], ln) * w[..., None]).sum(1); return ((X[j] + np.einsum("nkij,nkj->nki", E[j], l)) * w[..., None]).sum(1), n / np.maximum(np.linalg.norm(n, axis=1), 1e-12)[:, None]

    def holes(s, n=7):
        """ひもを通す穴。布の内側に置く → 布の形から穴の位置を返す関数"""
        o = s.made["bodice"]; b = o.b; z = b.V[b.edge["L"], 2]; zs = np.linspace(z.min() + .008, z.max() - .008, n); E = {}
        for k, g in (("L", 1), ("R", -1)): e = b.edge[k]; T = b.T[(b.V[b.T][..., 0].max(1) < .02) & (g * b.V[b.T][..., 1].mean(1) > 0)]; q, i = Tree(b.V, T).near(np.stack([np.interp(zs, b.V[e, 2], b.V[e, 0]), np.full(n, g * .009), zs], 1))[:2]; m = bodice.face_normals(b.V, T)[np.asarray(i).ravel()]; E[k] = s.bind(q - m * .0030, m, np.full(n, 1 if g > 0 else 2))
        return lambda X: (lambda F: {k: s.carry(t, X, F)[0] for k, t in E.items()})(frames(X, o.CT))

    def dress(s, D, P, cloth, loose, cord, name):
        """胴着の場面：コマごとに、布・インナー・肌の帯・ひもの形を作る"""
        o = s.made["bodice"]; n = D.shape[1]; move = {"インナー": plain("インナー", s.V1, s.T1, s.cloth), "肌の帯": plain("肌の帯", s.V2, s.T2, s.flesh), "裏地": plain("裏地", o.CV, o.CT[:, ::-1].copy(), paint("裏地", s.w["lining"], .4)), **{a: q for a, q in s.parts.items()}}; V = {a: [] for a in [*move, "ひも"]}; N = {a: [] for a in V}; last = None; e = np.vstack([s.T1[:, [0, 1]], s.T1[:, [1, 2]], s.T1[:, [2, 0]]])
        for f in range(n):
            X = cloth(f); a = loose[f]; B = s.V1 + s.D1 * a; m = vertex_normals(B, s.T1); d = np.linalg.norm(Tree(X, o.CT).near(B)[0] - B, axis=1); q = np.where(d < .0060, np.minimum(s.thick, d - .0034), s.thick)      # 布のすぐ下は、裏地（2.2 mm 内）に当たらない所まで引っ込める
            for _ in range(2): z = q.copy(); [np.minimum.at(z, e[:, x], q[e[:, 1 - x]] + .0004) for x in (0, 1)]; q = z
            V["インナー"].append(B + m * q[:, None]); N["インナー"].append(smooth_normals(m, s.T1)); C = s.V2 + s.D2 * a; m = vertex_normals(C, s.T2); V["肌の帯"].append(C - m * .0009); N["肌の帯"].append(m)
            if last is None or X is not last[0]: E = frames(X, o.CT); m = E[..., 2]; last = X, {"裏地": (X - m * .0022, -m), **{k: s.carry(t, X, E) for k, t in s.tie.items()}}
            for k, (v, m) in last[1].items(): V[k].append(v); N[k].append(m)
            v, T = tube(cord(f, B)); V["ひも"].append(v); N["ひも"].append(vertex_normals(v, T))
        move["ひも"] = plain("ひも", V["ひも"][0], T, paint("ひも", s.w["cord"], .5)); return SimpleNamespace(D=D, P=P, move=move, still=s.arms(), hide=[*s.w["lower"], *s.w["bodice"]["follow"], *s.gloves], skirt=["外す", None, 0], tuck=(s.V1.astype("f4"), s.T1.astype(np.int32), (s.top(s.V1) - .014).astype("f4"), s.w["hem"] + .005), pull=None, arm=None, V=V, N=N)

    def arms(s): return {n: s.bare(r, n) for n, r in (("腕の肌.左", False), ("腕の肌.右", True))}

    def taken(s, n): T = s.take[n]; k = {a: x for x, a in enumerate(T.bones)}; i = [k[a] for a in s.r.names]; return T.D[i], T.P[i]

    def hands(s, P): r = s.r; return {h: (P[r.i[f"Index3.{h}"]] + P[r.i[f"Thumb3.{h}"]]) / 2 for h in "LR"}

    def bodice(s, name):
        s.torso(); o = s.made["bodice"]; R = s.made["ropes"]; r = s.r; D, P, info = bodice.motion(s.who, s.w["bodice"], R[0][0][0][lace.at(lace.S1)], lace.AIM, lace.PALM); way = {h: info["道" + h] for h in "LR"}; here = {h: way[h][J0] for h in "LR"}; X = [np.concatenate(x) for x in zip(*(o.Q if name == "bodice_off" else s.made["bodice_on"]))]; n = min(len(X), D.shape[1]); loose = 1 - ss5(bodice.OUT[0] + .1, bodice.FREE - .45, o.t); L = lace.Lace([q[0] for q in R[0]], s.lace, way["R"], s.shut, s.V1 + s.D1, s.T1, drop=FLOOR + .003 if name == "bodice_off" else None); one = lambda D, P: (D[:, -1:], P[:, -1:])
        if name == "bodice_off":      # 蝶結びをほどく → 緩めて外す
            a, b = one(*s.taken("外す")); Du, Pu, _, U = lace.untie_hands(s.who, R, s.hands(b[:, 0]), here); m = len(U[0]); od = np.arange(J0, n); D, P = np.concatenate([a, Du, D[:, od]], 1), np.concatenate([b, Pu, P[:, od]], 1); soften(r, D, P, 1, 14); soften(r, D, P, m + 1, 12); return s.dress(D[:, 1:], P[:, 1:], lambda f: s.shut if f < m else X[od[f - m]], np.r_[np.ones(m), loose[od]], lambda f, B: L.tied(s.shut, U[0][f], U[1][f]) if f < m else L.line(X[od[f - m]], od[f - m], B), name)
        Dt, Pt, _, U = lace.tie_hands(s.who, R, here); od = np.arange(n - 1, J0 - 1, -1); m = len(od); D, P = np.concatenate([D[:, od], Dt], 1), np.concatenate([P[:, od], Pt], 1); a, b = s.taken("留める"); q, p = blend(r, (D[:, -1], P[:, -1]), (a[:, 0], b[:, 0]), ss5(0, 1, np.linspace(0, 1, 16))[1:]); D, P = np.concatenate([D, q], 1), np.concatenate([P, p], 1)      # 当てる → 締める → 結ぶ → スカートの始めの姿勢へ
        return s.dress(D, P, lambda f: X[od[f]] if f < m else s.shut, np.r_[loose[od], np.ones(D.shape[1] - m)], lambda f, B: L.line(X[od[f]], od[f], B) if f < m else L.tied(s.shut, *[u[min(f - m, len(u) - 1)] for u in U]), name)

    # ---- スカート ----
    def skirt(s, name):
        """スカートの場面：布は撮り置き。腰と脚が深く曲がるので、曲げに合わせてあるはく物を、インナーと同じ色にしてはかせる"""
        s.torso(); act = {"skirt_off": "外す", "skirt_on": "留める"}[name]; D, P = hair_back(s.r, s.b.chains, *s.taken(act)); V = s.V1 + s.D1; z = V[s.T1][..., 2]; k = (z.min(1) > .875) & (z.max(1) < .99); n = vertex_normals(V, s.T1); sk = s.who.skin; B = s.b.parts[s.w["bodice"]["part"]]; d, j = cKDTree(B.V).query(V, 4); g = 1 / (d + .002) ** 2; g /= g.sum(1)[:, None]; J = cKDTree(s.SV).query(V)[1]; K = np.clip((V[:, 2] - .90) / .05, 0, 1); W = {}
        for a in set(B.W) | set(sk.W):
            if a in s.r.i: x = ((np.asarray(B.W[a], float)[j] * g).sum(1) if a in B.W else 0.) * K + (np.asarray(sk.W[a], float)[s.f][J] if a in sk.W else 0.) * (1 - K); W |= {a: x.astype("f4")} if x.any() else {}
        q = plain("インナー", V + n * .0006, s.T1[k], s.cloth, W); q.N = smooth_normals(n, s.T1).astype("f4"); still = {"インナー": q, **s.arms()}; f = s.b.face; was = f.V, f.keys
        try: f.keys = dict(f.keys); L = scene.under(s.b, s.folder)[0]
        finally: f.V, f.keys = was
        for p in L: p.mats = [s.cloth] * len(p.mats); p.name = "インナー." + p.name; p.quads = None; still[p.name] = p
        R = s.made["ropes"]; bow = [q[-1] for q in R[2]]; v, T = tube(lace.Lace([q[0] for q in R[0]], s.lace, np.zeros((1, 3)), s.shut, s.V1 + s.D1, s.T1).tied(s.shut, *bow)); j = cKDTree(s.SV).query(v)[1]; p = still["ひも"] = plain("ひも", v, T, paint("ひも", s.w["cord"], .5), {a: np.asarray(w, "f4")[s.f][j] for a, w in sk.W.items() if a in s.r.i}); p.N = vertex_normals(v, T).astype("f4")
        return SimpleNamespace(D=D, P=P, move={}, still=still, hide=[*s.w["lower"], *s.gloves], skirt=[act, 0, 1], tuck=None, pull=None, arm=None, V={}, N={})

    def make(s, name): return s.glove(name) if name[-1] in "LR" else s.skirt(name) if name.startswith("skirt") else s.bodice(name)


def _lean(p, still):
    q = copy.copy(p); q.keys = {a: x for a, x in p.keys.items() if a.startswith("Pose") and np.any(x)} if still else {}; q.nkeys = {}; q.quads = q.lost = q.Nk = None
    if q.weld is None: q.weld = np.unique(np.round(np.asarray(q.V, float) / 1e-6).astype(np.int64), axis=0, return_inverse=True)[1].ravel()
    return q


def save(o, r, name, home):
    """1場面を残す → (大きさ MB, コマ数)"""
    A = dict(D=o.D.astype("f4"), P=o.P.astype("f4"), rest=np.asarray(r.H, "f4")); home.mkdir(parents=True, exist_ok=True)
    for k, a in enumerate(o.move):
        V = np.round(np.stack(o.V[a]) / STEP).astype(np.int32); lo = (V.min((0, 1)) + V.max((0, 1))) // 2; V = V - lo
        if np.abs(V).max() > 32767: raise ValueError(f"{name} の {a}: 動く範囲が大きすぎて残せません（{np.abs(V).max() * STEP:.2f} m）")
        A |= {f"V{k}": V.astype(np.int16), f"N{k}": np.round(np.stack(o.N[a]) * 127).astype(np.int8), f"o{k}": lo * STEP}
    if o.pull is not None: A["pull"] = o.pull.astype("f4")
    A["info"] = json.dumps(dict(name=name, fps=FPS, frames=o.D.shape[1], bones=list(r.names), floor=FLOOR, parts={a: k for k, a in enumerate(o.move)}), ensure_ascii=False); Q = dict(move={k: _lean(p, False) for k, p in o.move.items()}, still={k: _lean(p, True) for k, p in o.still.items()}, hide=o.hide, skirt=o.skirt, arm=o.arm, tuck=o.tuck); f = home / f"{name}.npz"; t = [home / f".{name}.{os.getpid()}.{x}" for x in ("npz", "pkl")]; np.savez_compressed(t[0], **A)
    with open(t[1], "wb") as h: pickle.dump(Q, h)
    os.replace(t[1], f.with_suffix(".pkl")); os.replace(t[0], f); return round(f.stat().st_size / 1e6, 1), o.D.shape[1]
