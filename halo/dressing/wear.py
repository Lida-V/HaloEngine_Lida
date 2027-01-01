# Copyright (c) 2027 Lida
"""体に沿う服（水着・下着・スポーツウェアなど）を脱ぐ・着る動きを、布の本計算で作って検査する。

  python -m halo.dressing.wear <作品> [服 …] [--act 脱ぐ 着る] [--only 下 上] [--look] [--sheet コマ,…]

作品の wear.json に服を書く：
  {"服の名前": {"glb": "人物 GLB（服の下の肌も面があるもの）",
                "下": {"part": "部品", "cell_mm": 6, "stretch": 1.5, "young": 300, "snug": 0.03},
                "上": {"part": "部品", "tie": "首へ回すひもの部品（無くてもよい）", "cell_mm": 6}}}
snug：着た形より、どれだけ細く仕立てるか（ゴムの締まり）。0 だと、手を放した後にずり落ちる。
下：腰の両わきをつまみ、しゃがんで足首まで下ろす。着るのは、足を通して足首で持った所から引き上げる。
上：背中の真ん中で開き、左右の端を前へ回して外す。首のひもがあれば、先にうなじでほどく。着るのは前から当てて背中で留める（前を支えて外す動きを解き、逆にたどる）。
道すじは服と体の形から決めるので、体型や服を替えても数値を書き直さない。体は無地のインナーを着た1色の図で描く（形の検査用）。
結果は work/dressing/<作品>/wear/<服>/。ひもの結び目そのものは計算しない（結ぶ・ほどく計算は lace.py）。"""
import argparse, json, pickle, sys
from pathlib import Path
import numpy as np
from scipy.interpolate import PchipInterpolator
from scipy.ndimage import gaussian_filter1d
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components, dijkstra
from scipy.spatial import ConvexHull, cKDTree
from ..core.geom import Tree
from ..core.rig import Rig
from ..move.tools import ss5, unit
from . import act, person, solver
from .act import END, FPS, FREE, GRAB
from .mesh import crossing, edges
from .skin import bump, flat, grain, keys, weld
from .solver import Body, Cloth, Grip, Scene, say
ROOT = Path(__file__).resolve().parents[2]; ARM = ("UpperArm", "Forearm", "UpperArmTwist", "ForearmTwist", "ElbowBend", "Hand", "Index", "Middle", "Ring", "Little", "Thumb"); LEG = ("Pelvis", "Spine", "UpperLeg", "UpperLegTwist", "LowerLeg", "LowerLegTwist", "KneeBend", "Foot", "Toes", "HipBend")
TIME = dict(neck=(.95, 1.55), back=(2.35, 2.75), front=4.3, away=5.1, end=5.6)      # 上（秒）：うなじを持つ・放す、背中を持つ・開き始め、前へ回り終わり、体から離れる、終わり
EASY = dict(density=.2, gap=.0005)


def read(folder):
    f = Path(folder) / "wear.json"
    if not f.is_file(): raise ValueError(f"{f} がありません。書き方は docs/体に沿う服.md です")
    J = json.loads(f.read_text("utf-8-sig"))
    if not isinstance(J, dict) or not J: raise ValueError(f"{f.name} に服を1つ以上書きます")
    for n, q in J.items():
        if not isinstance(q, dict) or "glb" not in q or set(q) - {"glb", "下", "上"} or not ({"下", "上"} & set(q)): raise ValueError(f"{f.name} の {n} は {{glb, 下, 上}} です（下・上はどちらか1つ以上）")
        if not (ROOT / q["glb"]).is_file(): raise ValueError(f"{n} の {q['glb']} がありません")
        for k in ("下", "上"):
            x = q.get(k, {"part": ""}); more = set(x) - {"part", "cell_mm", "stretch", "young", "snug", "tie"}
            if "part" not in x or more: raise ValueError(f"{n} の {k}：part が要ります。使えるのは part・cell_mm・stretch・young・snug・tie（上だけ）です")
    return J


class Wearer(person.Person):
    """着る人。体は服の GLB の肌（服の下まで面がある）、動かし方は組み立て済みの人物の骨"""
    def __init__(s, folder, q, file=None):
        with open(person.source(folder, file), "rb") as h: d = pickle.load(h)
        b = d["base"]; c = type("c", (), {"inner": {"_": dict(glb=q["glb"], parts=[x for k in ("下", "上") if k in q for x in (q[k]["part"], q[k].get("tie")) if x])}}); s.rig = Rig(b.rig.b); s.rig.deep = True; s.drive = b._drive; s.parts = person.wear(dict(c=c, root=np.asarray(d["root"], float)), "_"); s.skin = s.parts["体の肌"]; s.I = {}
        for n, p in s.parts.items(): k = [a for a in p.W if a in s.rig.i and np.any(p.W[a])]; M = np.stack([np.asarray(p.W[a], float) for a in k], 1); t = M.sum(1, keepdims=True); s.I[n] = ([s.rig.i[a] for a in k], M / np.where(t > 0, t, 1))
        s.V = np.asarray(s.skin.V, float); s.f, T = weld(s.V, s.skin.T); s.Z = s.V[s.f]; s.T = T
        r = rim(T); z = s.Z[np.unique(r)] if len(r) else np.zeros((0, 3)); hole = ((z[:, 2] > .15) & (z[:, 2] < .88 * s.rig.H[s.rig.i["Head"], 2])).sum()
        if hole > 400: raise ValueError(f"{q['glb']} の肌は、服の下の面が抜けています（縁の点 {hole}）。服の下も肌のある GLB を使います")
    def weight(s, names): return sum((np.asarray(v, "f8") for k, v in s.skin.W.items() if k.split(".")[0].rstrip("123") in names), np.zeros(len(s.V)))[s.f]
    def body(s, D, P): at = s.pose(D, P); return np.stack([at(f, ("体の肌",))["体の肌"][s.f] for f in range(D.shape[1])])
    def carry(s, V, name, D, P, f=0):
        """元の部品の動きで、計算用の網目を運ぶ"""
        U = np.asarray(s.parts[name].V, float); d, i = cKDTree(U).query(V, 4); w = 1 / (d + 1e-5) ** 2; w /= w.sum(1)[:, None]; return V + ((s.pose(D, P)(f, (name,))[name] - U)[i] * w[..., None]).sum(1)


def rim(T): e = np.sort(np.vstack([T[:, [0, 1]], T[:, [1, 2]], T[:, [2, 0]]]), 1); u, c = np.unique(e, axis=0, return_counts=True); return u[c == 1]


def groups(n, e): return connected_components(coo_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), (n, n)), False)[1]


def clean(V, T, sets):
    """つぶれた面と、使わない点を除く。sets {名前: 点の番号} も付け替える"""
    q = V[T]; h = np.linalg.norm(np.cross(q[:, 1] - q[:, 0], q[:, 2] - q[:, 0]), axis=1) / np.maximum(np.linalg.norm(q - np.roll(q, 1, 1), axis=2).max(1), 1e-12); T = T[h > 3e-4]; u = np.unique(T); m = np.full(len(V), -1); m[u] = np.arange(len(u)); return V[u], m[T], {k: m[v][m[v] >= 0] for k, v in sets.items()}


def sheet(who, name, cell):
    """服の外側の面だけを、粒のそろった1枚にする"""
    p = who.parts[name]; f, T = weld(np.asarray(p.V, float), p.T); V = np.asarray(p.V, float)[f]
    if not len(rim(T)):      # 閉じた網目（厚みのある布）は、体から外を向く面だけを残す
        a = V[T]; n = unit(np.cross(a[:, 1] - a[:, 0], a[:, 2] - a[:, 0])); m = a.mean(1); q = Tree(who.Z, who.T).near(m)[0]; T = T[((m - q) * n).sum(1) > 0]; l = groups(len(V), edges(T)); T = T[l[T[:, 0]] == np.bincount(l[T[:, 0]]).argmax()]
    return grain(V, T, cell)


def off_skin(V, tree, Z, T, gap=.0016):
    """肌より内側・近すぎる点を、肌の外 gap へ"""
    p, k = tree.near(V)[:2]; a = Z[T[np.asarray(k).reshape(len(V), -1)[:, 0]]]; n = unit(np.cross(a[:, 1] - a[:, 0], a[:, 2] - a[:, 0])); return V + n * np.maximum(gap - ((V - p) * n).sum(1), 0)[:, None]


class Lower:
    """腰で下ろす・引き上げる服"""
    def __init__(s, who, q):
        s.who, s.part = who, q["part"]; V, T = sheet(who, s.part, q.get("cell_mm", 6) / 1e3); w = who.weight(LEG); s.BT = who.T[(w[who.T] > .5).all(1)]; s.V, s.T, _ = clean(off_skin(V, Tree(who.Z, s.BT), who.Z, s.BT), T, {}); e = rim(s.T)
        if len(e) < 12: raise ValueError(f"{s.part} に腰と脚の口がありません")
        l = groups(len(s.V), e); o = np.unique(e); s.ring = np.flatnonzero(l == max(np.unique(l[o]), key=lambda x: s.V[l == x, 2].mean())); R = s.V[s.ring]; y = R[R[:, 1].argmax()]; s.high = y - [0, 0, .004]; s.low = np.array([-.045, .150, .085]); s.used = np.unique(s.BT)

    def move(s, kind, real=None):
        t = np.arange(0, END + 1e-6, 1 / FPS); u = END - t if kind == "脱ぐ" else t; o = np.argsort(u, kind="stable"); r = s.who.rig; G, pel, _, _, info = act.solve(r, u[o], s.who.skin, s.high, s.low, None if real is None else {k: v[o] for k, v in real.items()}); D, P = r.fk(flat(s.who, G), pel); i = np.argsort(o); return t, D[:, i], P[:, i], {k: info[f"道{k}"][i] for k in "LR"}

    def _tube(s, X):
        """体の高さごとの太さ。輪を、その外側へ沿わせて運ぶ"""
        V, B = s.who.Z[s.used], s.V[s.ring]; s.z = np.arange(.10, s.high[2] + .03, .02); c = B.mean(0); s.a = np.arctan2(B[:, 1] - c[1], B[:, 0] - c[0]); s.h = B[:, 2] - c[2]; s.u = np.stack([np.cos(s.a), np.sin(s.a)], 1); O, R, W = [], [], []
        for z in s.z:
            k = np.flatnonzero((abs(V[:, 2] - z) < .013) & (abs(V[:, 1]) < .20)); q = V[k]; m = q.mean(0); Y = X[:, k]; n = Y.mean(1); U, _, Vt = np.linalg.svd(np.einsum("vi,nvj->nij", q - m, Y - n[:, None])); g = np.sign(np.linalg.det(U @ Vt)); U[..., 2] *= g[:, None]; Q = np.swapaxes(U @ Vt, 1, 2); L = np.einsum("nji,nvj->nvi", Q, Y - n[:, None]); r = np.zeros((len(X), len(B))); cc = np.zeros((len(X), 3))
            for f in range(len(X)): w = L[f][:, :2]; mid = (w.min(0) + w.max(0)) / 2; e = ConvexHull(w - mid).equations; d = s.u @ e[:, :2].T; r[f] = np.where(d > 1e-6, -e[:, 2] / np.maximum(d, 1e-6), np.inf).min(1); cc[f, :2] = mid
            O.append(n + np.einsum("nij,nj->ni", Q, cc)); R.append(Q); W.append(r)
        s.O, s.R, s.W = np.array(O), np.array(R), gaussian_filter1d(np.array(W), 1., 0)

    def _at(s, z, f, gap): j = np.clip((z - s.z[0]) / .02, 0, len(s.z) - 1.001); i = int(j); t = j - i; mix = lambda a: a[i, f] * (1 - t) + a[i + 1, f] * t; w, _, q = np.linalg.svd(mix(s.R)); return mix(s.O) + np.c_[s.u * (mix(s.W) + gap)[:, None], s.h] @ (w @ q).T

    def scene(s, kind, done=None):
        t, D, P, path = s.move(kind); X = s.who.body(D, P); a, b = (END - FREE[0], END - GRAB[1] + .05) if kind == "脱ぐ" else (GRAB[1], FREE[0] + .02); g0 = int(round(a * FPS)); s._tube(X[:, s.used]); tm = s.who.carry(s.V, s.part, D, P) if kind == "脱ぐ" else done[int(round((END - GRAB[1]) * FPS))].astype(float)      # 着る：足首の所で手に持っている瞬間から。床に落ちた後だと、足が縁を踏んで引っ掛かる
        K = np.repeat(tm[s.ring][None], len(t), 0); zs = np.arange(.13, s.high[2] + .015, .005); side = np.flatnonzero(abs(abs(np.degrees(s.a)) - 90) < 14); lev = []
        for f in range(g0, len(t)): h = (path["L"][f, 2] + path["R"][f, 2]) / 2; q = np.array([s._at(z, f, .012)[side, 2].mean() for z in zs]); lev.append(zs[abs(q - h).argmin()])
        lev = gaussian_filter1d((np.maximum if kind == "着る" else np.minimum).accumulate(np.asarray(lev, float)), 2.5)
        for f in range(g0, len(t)): m = ss5(0, .45 if kind == "着る" else .3, np.array([t[f] - a]))[0]; e = 1 - ss5(b - .35, b, np.array([t[f]]))[0] if kind == "着る" else 1.; K[f] = tm[s.ring] * (1 - m) + s._at(lev[f - g0], f, .012 * e + .003) * m
        if kind == "着る":
            for f in range(g0, len(t)):
                m = ss5(b - .45, b - .05, np.array([t[f]]))[0]
                if m > 0: K[f] = K[f] * (1 - m) + s.who.carry(s.V, s.part, D, P, f)[s.ring] * m
            t, X, D, P, K, b = t[g0:] - t[g0], X[g0:], D[:, g0:], P[:, g0:], K[g0:], b - g0 / FPS
        k = t <= b + 1e-6; return dict(t=t, D=D, P=P, X=X, V=tm, grips=[Grip("腰の縁", s.ring, t[k], K[k], float(b) + .02, 40.)], floor=float(X[:, s.used, 2].min()) - .002, friction=.3)

    def worn(s, D, P): return s.who.carry(s.V, s.part, D, P, D.shape[1] - 1)


class Upper:
    """背中で開いて前へ外す・前から当てて背中で留める服"""
    def __init__(s, who, q):
        s.who, s.part = who, q["part"]; tie = q.get("tie"); V, T = sheet(who, s.part, q.get("cell_mm", 4.5 if tie else 6) / 1e3); arm = who.weight(ARM); low = who.rig.H[who.rig.i["Pelvis"], 2]; s.BT = who.T[(arm[who.T] < .5).all(1) & (who.Z[who.T][..., 2] > low - .06).all(1)]; s.used = np.unique(s.BT); sk = Tree(who.Z, s.BT); V, T, L, R = s._open(V, T); S = {"L": L, "R": R}
        if min(len(L), len(R)) < 2: raise ValueError(f"{s.part} の背中の真ん中に布がありません。背中で閉じている服に使います")
        if tie: V, T = s._tie(V, T, tie, sk, S)
        s.V, s.T, S = clean(off_skin(V, sk, who.Z, s.BT), T, S); s.edge = {k: S[k] for k in "LR"}; s.nape = {k: S["n" + k] for k in "LR" if "n" + k in S}

    def _open(s, V, T, gap=.0009):
        """背中の真ん中（y = 0、後ろ）で左右に分ける → 点, 面, 左の端, 右の端"""
        back = V[T].mean(1)[:, 0] < V[:, 0].mean() * 0 - .02; L = V[T].mean(1)[:, 1] > 0; m = np.intersect1d(np.unique(T[L & back]), np.unique(T[~L & back])); n = len(V); V = V.copy(); V[m, 1] = gap; mp = np.arange(n); mp[m] = n + np.arange(len(m)); T = T.copy(); T[~L & back] = mp[T[~L & back]]; V = np.vstack([V, V[m] * [1, -1, 1]]); on = np.zeros(len(V), bool); on[m] = on[n:] = True; T = T[~on[T].all(1)]; l, r = m, n + np.arange(len(m))
        if len(m) and np.ptp(V[m, 2]) < .03: b = (V[:, 0] < -.02) & (abs(V[:, 1]) < .012); l, r = np.union1d(l, np.flatnonzero(b & (V[:, 1] > 0))), np.union1d(r, np.flatnonzero(b & (V[:, 1] < 0)))      # 細い帯は、端の 12 mm をまとめて持つ
        return V, T, l, r

    def _tie(s, V, T, name, sk, S, half=.00375, step=.0065):
        """首へ回す管のひも → 肌に沿う平らなひも。胸の側は布の縁へつなぎ、うなじで左右に分ける"""
        p = s.who.parts[name]; f, _ = weld(np.asarray(p.V, float), p.T); U = np.asarray(p.V, float)[f]
        for g, k in ((1, "L"), (-1, "R")):
            Q = U[U[:, 1] * g > -.0005]; t = cKDTree(Q); d = dijkstra(t.sparse_distance_matrix(t, .006).tocsr(), indices=Q[:, 0].argmax()); Q, d = Q[np.isfinite(d)], d[np.isfinite(d)]; m = max(int(d.max() / .004), 2); i = np.minimum((d / d.max() * m).astype(int), m - 1); C = np.stack([Q[i == a].mean(0) for a in range(m) if (i == a).any()]); C[-1, 1] = .0012 * g; C = gaussian_filter1d(C, 1.2, 0, mode="nearest"); l = np.r_[0, np.cumsum(np.linalg.norm(np.diff(C, axis=0), axis=1))]; x = np.linspace(0, l[-1], int(l[-1] / step) + 1); C = np.stack([np.interp(x, l, C[:, a]) for a in range(3)], 1)
            q = sk.near(C)[0]; n = unit(C - q); w = unit(np.cross(unit(np.gradient(C, axis=0)), n)); C = q + n * np.maximum(np.linalg.norm(C - q, axis=1), .0016)[:, None]; A = np.stack([C - w * half, C + w * half], 1); e = rim(T); e = e[(e < len(V)).all(1)]; top = e[np.linalg.norm(V[e].mean(1) - C[0], axis=1).argmin()]
            if np.linalg.norm(V[top].mean(0) - C[0]) > .02: raise ValueError(f"{name} の端が {s.part} の縁から離れています")
            if np.linalg.norm(V[top] - A[1], axis=1).sum() > np.linalg.norm(V[top[::-1]] - A[1], axis=1).sum(): top = top[::-1]
            k0 = len(V); V = np.vstack([V, A[1:].reshape(-1, 3)]); at = lambda i, j: top[j] if i == 0 else k0 + 2 * (i - 1) + j; m = len(A); T = np.vstack([T, [x for i in range(m - 1) for x in ([at(i, 0), at(i + 1, 0), at(i + 1, 1)], [at(i, 0), at(i + 1, 1), at(i, 1)])]]); S["n" + k] = np.array([at(i, j) for i in (m - 2, m - 1) for j in (0, 1)])
        return V, T

    def tracks(s, t):
        """背中の端を、胴の外まわりに沿って前へ回す道 {"L","R"} と、その中心（左）"""
        b0, b1 = TIME["back"]; p0 = s.V[s.edge["L"]].mean(0); Q = s.who.Z[s.used]; Q = Q[abs(Q[:, 2] - p0[2]) < .03][:, :2]; c = np.array([.01, 0.]); a = np.linspace(-np.pi, np.pi, 180); e = ConvexHull(Q - c).equations; d = np.stack([np.cos(a), np.sin(a)], 1) @ e[:, :2].T; r = np.where(d > 1e-6, -e[:, 2] / np.maximum(d, 1e-6), np.inf).min(1); th = np.pi * (1 - .90 * ss5(b1, TIME["front"], t)); R = np.interp(th, a, r) + .030 * ss5(b1, b1 + .35, t); q = np.stack([c[0] + np.cos(th) * R, c[1] + np.sin(th) * R, np.full(len(t), p0[2])], 1); m = ss5(b1 - .05, b1 + .4, t)[:, None]; q = p0 * (1 - m) + q * m; f = ss5(TIME["front"] - .35, TIME["away"], t)[:, None]; q = q * (1 - f) + np.array([r.max() + .20, .115, p0[2] + .01]) * f; al = (th - np.pi) * m[:, 0]; E = {}
        for k, g in (("L", 1), ("R", -1)): v = s.V[s.edge[k]]; l = v - v.mean(0); C, S = np.cos(al)[:, None], (np.sin(al) * g)[:, None]; E[k] = q[:, None] * [1, g, 1] + np.stack([C * l[:, 0] - S * l[:, 1], S * l[:, 0] + C * l[:, 1], np.repeat(l[None, :, 2], len(t), 0)], 2)
        return E, q

    def move(s, t, q):
        r, m, b0, n0, n1 = s.who.rig, np.array([1, -1, 1.]), TIME["back"][0], *TIME["neck"]; sh = r.H[r.i["UpperArm.L"]]; H = {0: tuple(act.SIDE), .45: (-.02, .33, sh[2] - .11)}; up = bool(s.nape)
        if up: n = tuple(s.V[s.nape["L"]].mean(0) + [-.022, .022, .012]); H.update({n0: n, n1: n, 1.85: (-.10, .22, sh[2] + .07), 2.1: (-.13, .22, sh[2] - .09)})
        else: H[1.2] = (-.10, .33, sh[2] - .28)
        H[b0] = tuple(q[0] + [-.022, .030, 0]); K = keys(H, np.minimum(t, b0)); o = np.stack([PchipInterpolator([b0, 3.2, 3.8, 9], x)(np.maximum(t, b0)) for x in ((-.022, 0, .01, .01), (.030, .032, .018, .012), (0, 0, 0, 0))], 1); k = ss5(b0 - .1, b0 + .1, t)[:, None]; L = gaussian_filter1d(K * (1 - k) + (q + o) * k, 1.5, 0, mode="nearest"); both = lambda A: {"L": keys(A, t), "R": keys(A, t) * m}; neck = lambda v: {n0 - .05: v, n1: v} if up else {}
        pole = {0: (-1, .35, -.15), **neck((.1, 1, .5)), 2.3: (-.8, 1, -.3), 3.0: (-.7, 1, -.3), 3.7: (-.2, 1, -.5), 4.5: (-.2, 1, -.8), 5.6: (-.2, 1, -.8)}; aim = {0: (.1, .1, -1), **neck((-.1, -1, .2)), 2.3: (.15, -1, .1), 2.9: (.15, -1, .1), 3.6: (1, -.5, 0), 4.4: (.9, -.5, .1), 5.6: (1, -.3, .1)}; palm = {0: (0, -1, 0), **neck((1, 0, 0)), 2.3: (1, .1, 0), 2.9: (1, .1, 0), 3.6: (0, -1, 0), 4.4: (-.3, -1, 0), 5.6: (-.3, -1, 0)}; gr = bump(t, b0 - .1, b0 + .1, 9, 10); gr = np.maximum(gr, bump(t, n0 - .15, n0, n1, n1 + .15)) if up else gr
        plan = dict(path={"L": L, "R": L * m}, grip={"L": gr, "R": gr}, aim={k: unit(v) for k, v in both(aim).items()}, palm={k: unit(v) for k, v in both(palm).items()}, pole=both(pole), hold={k: 0 * t for k in "LR"}, look=8 * bump(t, .3, .9, 1.6, 2.2) + 10 * ss5(3.6, 4.6, t), lean=0 * t); G, pel, _, _, info = act.solve(r, t, s.who.skin, s.who.Z[s.used].max(0), plan=plan); D, P = r.fk(flat(s.who, G), pel); s.reach = max(float(info[f"腕{k}"].max()) for k in "LR"); return D, P

    def scene(s, kind, done=None):
        t = np.arange(0, TIME["end"] + 1e-6, 1 / FPS); E, q = s.tracks(t); D, P = s.move(t, q); X = s.who.body(D, P); tm = s.who.carry(s.V, s.part, D, P); G = []; fix = {k: E[k] + (tm - s.V)[s.edge[k]] for k in "LR"}
        if kind == "脱ぐ":
            G = [Grip("背中" + k, s.edge[k], t, fix[k], 99., 0.) for k in "LR"]; u = t <= TIME["neck"][1]; G += [Grip("うなじ" + k, i, t[u], np.repeat(tm[i][None], u.sum(), 0), TIME["neck"][1], 0.) for k, i in s.nape.items()]
        else: G = [Grip("背中" + k, s.edge[k], t, fix[k], 99., 0.) for k in "LR"] + s._place(t, tm)
        return dict(t=t, D=D, P=P, X=X, V=tm, grips=G, floor=None, friction=.35, reverse=kind == "着る")

    def _place(s, t, worn):
        """着る動きは、前の布を胸に当てて支えたまま、ゆっくり外す動きを解き、逆にたどる（落ちた布を拾って当てると、折れたり絡んだりする。逆にたどれば、着終わりは必ず着た形になる）"""
        i = np.flatnonzero(abs(np.arctan2(s.V[:, 1], s.V[:, 0] - .01)) < np.radians(50)); i = np.setdiff1d(i, np.concatenate([np.zeros(0, int), *s.nape.values()])); m = ss5(TIME["front"] - .35, TIME["away"], t)[:, None, None]; far = s.who.Z[s.used][:, 0].max() + .17; G = [Grip("前", i, t, worn[i] + m * [max(far - worn[i, 0].max(), .12), 0, -.05], 99., 10.)]; sh = s.who.rig.H[s.who.rig.i["UpperArm.L"], 2]; n1 = TIME["neck"][1]
        for side, g in (("L", 1), ("R", -1)):
            if side in s.nape: j = s.nape[side]; c = worn[j].mean(0); q = {0: c, n1: c, n1 + .5: (-.09, g * .09, sh + .03), 3.5: (-.09, g * .09, sh + .03), 4.1: (0., g * .10, sh + .10), 4.6: (.20, g * .09, sh + .08), 5.3: (far, g * .09, sh - .02), TIME["end"]: (far, g * .09, sh - .02)}; x = np.array(sorted(q)); y = gaussian_filter1d(PchipInterpolator(x, np.array([q[v] for v in x], float))(np.clip(t, 0, x[-1])), 1.5, 0, mode="nearest"); G.append(Grip("うなじ" + side, j, t, y[:, None] + worn[j] - c, 99., 0.))
        return G

    def worn(s, D, P): return s.who.carry(s.V, s.part, D, P, D.shape[1] - 1)


KIND = {"下": Lower, "上": Upper}


def build(s, q, c):
    """段取り c → 計算の場面"""
    f, o = 1 - float(q.get("snug", .03)), s.V[:, 0].mean()
    k = f"体に沿う布 {q.get('young', 300):g} {q.get('stretch', 1.5):g}"; solver.FABRICS[k] = {"ppf": {"young-mod": float(q.get("young", 300)), "poiss-rat": .3, "bend": .8, "strain-limit": float(q.get("stretch", 1.5)), "ease-rest-shape": 1.}}; m = np.full(len(c["X"][0]), -1); m[s.used] = np.arange(len(s.used))
    return Scene([Cloth(s.part, c["V"], s.T, k, EASY["density"], c["friction"], gap=EASY["gap"], rest=s.V * [f, f, 1] + [o * (1 - f), 0, 0], grips=c["grips"])], [Body("体", m[s.BT], c["t"], c["X"][:, s.used], c["friction"], EASY["gap"])], float(c["t"][-1]), fps=FPS, floor=c["floor"], settle=1 / 60, sub=2)


def check(s, c, X, kind, step=4):
    """体・腕（持っている手は除く）・布どうしの交差、伸び、着終わりの位置"""
    T, e, eb, out = s.T, edges(s.T), edges(s.BT), {}; w = s.who.weight([x for x in ARM if x in ("UpperArm", "Forearm", "UpperArmTwist", "ForearmTwist", "ElbowBend")]); A = s.who.T[(w[s.who.T] > .5).all(1)]; n = min(len(X), len(c["X"])); l0 = np.linalg.norm(s.V[e[:, 0]] - s.V[e[:, 1]], axis=1); st = []; bad = {"体": 0, "布どうし": 0, "腕": 0}
    for f in range(0, n, step): b, x = c["X"][f], X[f].astype(float); bad["体"] += crossing(b, s.BT, x, e) + crossing(x, T, b, eb); bad["布どうし"] += crossing(x, T, x, e, True); bad["腕"] += crossing(b, A, x, e); st.append(np.linalg.norm(x[e[:, 0]] - x[e[:, 1]], axis=1) / l0)
    out = dict(コマ=n, 検査したコマ=len(st), 交差={k: int(v) for k, v in bad.items()}, 伸び_99=round(float(np.percentile(st, 99)), 2), 伸び_最大=round(float(np.max(st)), 2)); ok = not (bad["体"] + bad["布どうし"])
    if kind == "着る": d = np.linalg.norm(X[n - 1] - s.worn(c["D"], c["P"]), axis=1) * 1e3; out["着終わりのずれ_mm"] = [round(float(x), 1) for x in np.percentile(d, [50, 95, 100])]; ok &= bool(np.percentile(d, 95) < 15)
    return {**out, "ok": bool(ok)}


def draw(s, c, X, file, frames, size):
    """陰影だけの図（CPU。描画の準備が要らない）"""
    from PIL import Image
    W, H = size; rows = []; up = isinstance(s, Upper); z = s.V[:, 2].mean() if up else s.high[2] * .58; half = .48 if up else s.high[2] * .68
    for yaw in ((20, 100, 190) if up else (25, 90)):
        a = np.radians(yaw); right, front = np.array([-np.sin(a), np.cos(a), 0]), np.array([np.cos(a), np.sin(a), 0]); row = []
        for f in frames:
            im, zb = np.full((H, W), .93), np.full((H, W), -9.)
            for V, T, g in ((c["X"][f], s.who.T, .30), (X[f], s.T, .88)):
                V = np.asarray(V, float); p = np.stack([W / 2 + V @ right * H / 2 / half, H / 2 - (V[:, 2] - z) * H / 2 / half, V @ front], 1); q = p[T]; v = V[T]; n = np.cross(v[:, 1] - v[:, 0], v[:, 2] - v[:, 0]); n /= np.maximum(np.linalg.norm(n, axis=1), 1e-15)[:, None]; sh = g * (.62 + .38 * np.abs(n @ unit(front * .8 + right * .35 + [0, 0, .5]))); m = np.maximum(np.ceil(np.ptp(q[..., :2], axis=1).max(1) * 1.5), 1).astype(int)
                for k in np.unique(np.minimum(m, 40)):
                    i = np.flatnonzero(np.minimum(m, 40) == k); uv = np.array([(x, y) for x in range(k + 1) for y in range(k + 1 - x)]) / k; B = np.c_[1 - uv.sum(1), uv]; P = np.einsum("bk,nkj->nbj", B, q[i]).reshape(-1, 3); S = np.repeat(sh[i], len(B)); x, y = np.round(P[:, 0]).astype(int), np.round(P[:, 1]).astype(int); ok = (x >= 0) & (x < W) & (y >= 0) & (y < H); x, y, d, S = x[ok], y[ok], P[ok, 2], S[ok]; o = np.argsort(d, kind="stable"); x, y, d, S = x[o], y[o], d[o], S[o]; w = d > zb[y, x]; zb[y[w], x[w]] = d[w]; im[y[w], x[w]] = S[w]
            row.append(im)
        rows.append(np.hstack(row))
    Image.fromarray((np.vstack(rows) * 255).astype("u1")).save(file); return str(file)


def main():
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter); a.add_argument("project"); a.add_argument("names", nargs="*"); a.add_argument("--act", nargs="+", choices=("脱ぐ", "着る"), default=["脱ぐ", "着る"]); a.add_argument("--only", nargs="+", choices=("下", "上")); a.add_argument("--look", action="store_true", help="解かずに、始めの交差と手の道だけを調べる"); a.add_argument("--sheet", help="図にするコマ（コンマ区切り）。省くと等間隔"); a.add_argument("--out"); a.add_argument("--person"); a.add_argument("--cores", type=int, default=4); a = a.parse_args()
    from ..notes import folder_of
    folder = Path(folder_of(a.project)); J = read(folder); lost = [n for n in a.names if n not in J]; res = {}
    if lost: raise ValueError(f"{'・'.join(lost)} は wear.json にありません（{'・'.join(J)}）")
    for name in a.names or J:
        who = Wearer(folder, J[name], a.person)
        for side in ("下", "上"):
            if side not in J[name] or (a.only and side not in a.only): continue
            q = J[name][side]; s = KIND[side](who, q); out = (Path(a.out) if a.out else ROOT / "work/dressing" / folder.name / "wear") / name; out.mkdir(parents=True, exist_ok=True); done = None
            for kind in ("脱ぐ", "着る"):
                if kind not in a.act and not (kind == "脱ぐ" and not a.look): continue
                key = f"{side}_{kind}"; f = out / f"{key}.npz"; old = np.load(f)["X"] if f.is_file() else None
                if kind not in a.act:      # 着るだけを頼まれた時は、残してある脱ぐ動きを使う
                    if old is None or old.shape[1] != len(s.V): raise ValueError(f"先に「脱ぐ」を計算します（{f} が今の服に合いません）")
                    done = old; continue
                if kind == "着る" and done is None: break
                c = s.scene(kind, done); sc = build(s, q, c); e = edges(s.T); x0 = c["X"][0]; begin = crossing(x0, s.BT, c["V"], e) + crossing(c["V"], s.T, x0, edges(s.BT)), crossing(c["V"], s.T, c["V"], e, True); say(name, key, "点", len(s.V), "始めの交差", begin); r = dict(点=len(s.V), 始めの交差=list(map(int, begin)))
                if any(begin): raise RuntimeError(f"{name} の {key}：始めから交差しています {begin}")
                if hasattr(s, "reach"): r["腕の伸び"] = round(s.reach, 2)
                if not a.look: R = solver.solve(sc, out / key, cores=a.cores); X = next(iter(R["clothes"].values()));
                if not a.look and c.get("reverse"): X = X[:len(c["X"])][::-1]; c |= dict(X=c["X"][::-1], D=c["D"][:, ::-1], P=c["P"][:, ::-1])
                if not a.look: done = X if kind == "脱ぐ" else done; np.savez_compressed(f, X=X.astype("f4"), D=c["D"], P=c["P"]); r |= dict(計算_秒=round(R["report"]["solve_seconds"])) | check(s, c, X, kind); n = min(len(X), len(c["X"])); fr = [int(x) for x in a.sheet.split(",") if int(x) < n] if a.sheet else np.linspace(0, n - 1, 9).astype(int).tolist(); r["図"] = draw(s, c, X, out / f"{key}.png", fr, (230, 330))
                res[f"{name} {key}"] = r; say(json.dumps(r, ensure_ascii=False))
    print(json.dumps(dict(ok=all(r.get("ok", True) for r in res.values()), 解いた=not a.look, **res), ensure_ascii=False, indent=1)); sys.exit(0 if all(r.get("ok", True) for r in res.values()) else 1)


if __name__ == "__main__": main()
