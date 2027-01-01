# Copyright (c) 2026 Lida
"""絵から作った頭（face.from_image の素体）を、寸法から組んだ体（body.build）へ首でつないで、新しい素体を書く。
頭は形・表情・目の部品をそのまま使い、大きさだけ体の頭身へ合わせる。首の切り口は同じ輪に縫い、肌の色は頭の首の色にそろえる。

    from halo import body
    body.graft("lida_b", body.build("standard", heads=5.8, legs=.44), "lida")"""
import json
import numpy as np
from ..core.base import Base
from ..core.geom import *
DROP = ("AFXF_Knee", "AFXF_Design", "AFXF_High", "AFXF_Low", "AFXF_Smile", "Hip_", "Pose.")   # 体の補正と、前の顔のために作った角度の補正は持ち込まない


def _cut(p, up, keys):
    """部品を面 up（点 → 面からの高さ）より上だけにする。材質ごとに切り、同じ位置の点は法線の計算でまとめられる"""
    from ..make.wear_parts import cut
    n = len(p.V); names = list(p.W); A = np.concatenate([p.uv, p.col, np.stack([p.W[b] for b in names], 1), *(p.keys[k] for k in keys)], 1); V, T, M, B, o = [], [], [], [], 0
    for m in np.unique(p.mat):
        v, t, a = cut(p.V, p.T[p.mat == m], A, up(p.V))
        if len(t): V.append(v); T.append(t + o); B.append(a); M.append(np.full(len(t), m)); o += len(v)
    V, T, B, M = map(np.concatenate, (V, T, B, M)); k = 5 + len(names); return V, T, M, B[:, :2], B[:, 2:5], {b: B[:, 5 + i] for i, b in enumerate(names)}, {q: B[:, k + 3 * i:k + 3 * i + 3] for i, q in enumerate(keys)}


def _rim(V, T, up):
    """切り口の面の上にある開いた縁を、前の中央から左回りに並べる。同じ位置の点は1つとみなす → 点の番号"""
    g = weld(V, 1e-6); _, f = np.unique(g, return_index=True); q = g[T]; E = np.concatenate([q[:, [0, 1]], q[:, [1, 2]], q[:, [2, 0]]]); u, i, c = np.unique(np.sort(E, 1), axis=0, return_inverse=True, return_counts=True); e = E[c[i.ravel()] == 1]; nx = dict(map(tuple, e.tolist())); left, best = set(nx), None
    while left:
        a = k = next(iter(left)); o = []
        while k in left: o.append(k); left.discard(k); k = nx.get(k, -1)
        if k == a and len(o) > 8 and np.abs(up(V[f[o]])).max() < 1e-4 and (best is None or len(o) > len(best)): best = o
    if best is None: raise ValueError("首の切り口が1つの輪になりません")
    o = f[np.array(best)]; c = V[o].mean(0); a = np.arctan2(V[o, 1] - c[1], V[o, 0] - c[0]); o = o if (np.angle(np.exp(1j * np.diff(np.r_[a, a[0]])))).sum() > 0 else o[::-1]; return np.roll(o, -int(np.argmin(np.abs(np.angle(np.exp(1j * (np.arctan2(V[o, 1] - c[1], V[o, 0] - c[0]))))))))


def _zip(A, B, a, b):
    """2つの輪（番号 a・b、点 A・B。同じ向き）の間を三角で縫う"""
    T, i, j, n, m = [], 0, 0, len(a), len(b)
    while i < n or j < m:
        p, q = A[i % n], B[j % m]; da = np.linalg.norm(A[(i + 1) % n] - q) if i < n else 9; db = np.linalg.norm(B[(j + 1) % m] - p) if j < m else 9
        if da <= db: T.append((a[i % n], a[(i + 1) % n], b[j % m])); i += 1
        else: T.append((a[i % n], b[(j + 1) % m], b[j % m])); j += 1
    return np.array(T)


def graft(head, b, name, gap=.004, blend=.030):
    """head: 頭を取る素体の名前。b: body.Body。gap: 切り口の間 m、blend: 首の太さを体の輪へなじませる高さ m。戻り値は報告"""
    H = Base(head); f = H.face; bp = b.part(); L, M = H.landmarks, b.landmarks; own = {"Head"}
    for i, n in enumerate(H.rig.names):
        if H.rig.p[i] >= 0 and H.rig.names[H.rig.p[i]] in own: own.add(n)
    hw = np.clip(sum((w for n, w in f.W.items() if n in own), np.zeros(len(f.V))), 0, 1); top = f.V[hw > .9][:, 2].max(); s = (b.V[:, 2].max() - M["chin"][2]) / (top - L["chin"][2]); R = b.V[b.ring]; rc = R.mean(0); tilt = float(np.polyfit(R[:, 0] - rc[0], R[:, 2] - rc[2], 1)[0]); x0 = float(H.rig.H[H.rig.i["Head"]][0]); off = float(np.max(R[:, 2] - rc[2] - tilt * (R[:, 0] - rc[0]))) + gap      # 首の輪は後ろが高い。頭も同じ傾きで切る
    z0 = L["chin"][2] + (rc[2] + off - M["chin"][2]) / s; up = lambda P: P[:, 2] - z0 - tilt * (P[:, 0] - x0); keys = [k for k in f.keys if not k.startswith(DROP)]; V, T, mat, uv, col, W, K = _cut(f, up, keys)
    keep = components(weld(V, 1e-6).max() + 1, weld(V, 1e-6)[T])[weld(V, 1e-6)]; big = np.bincount(keep).argmax(); lo = np.full(keep.max() + 1, 9.); np.minimum.at(lo, keep, up(V)); ok = (keep == big) | (lo[keep] > 1e-4); t = ok[T[:, 0]]; T, mat = T[t], mat[t]       # 手や肩の切れ端を外す
    r = _rim(V, T, up); c = (V[r].max(0) + V[r].min(0)) / 2; g = np.r_[((R.max(0) + R.min(0)) / 2)[:2], 0.]; g[2] = rc[2] + off + tilt * (g[0] - rc[0]); go = lambda P: g + s * (np.asarray(P, float) - c); V = go(V); hi = V[:, 2] - g[2] - tilt * (V[:, 0] - g[0])
    th = lambda P: np.arctan2(P[:, 1] - g[1], P[:, 0] - g[0]); rad = lambda P: np.hypot(P[:, 1] - g[1], P[:, 0] - g[0])
    def ringr(P): a, q = th(P), rad(P); o = np.argsort(a); a, q = a[o], q[o]; return lambda x: np.interp(x, np.r_[a - 2 * np.pi, a, a + 2 * np.pi], np.r_[q, q, q])
    ratio = lambda x, A=ringr(R), B=ringr(V[r]): A(x) / B(x); k = 1 - ss(0, blend, hi); q = 1 + (ratio(th(V)) - 1) * k * (np.abs(rad(V)) < .09); V[:, :2] = g[:2] + (V[:, :2] - g[:2]) * q[:, None]
    # 縁の点が体の輪と同じ重みになるように、首の重みをなじませる
    rn = b.rig.names; rw = {n: float(b.W[b.ring, i].mean()) for i, n in enumerate(rn) if b.W[b.ring, i].mean() > .02}; hh = np.clip(sum((w for n, w in W.items() if n in own), np.zeros(len(V))), 0, 1); hh = np.maximum(hh, ss(.5 * blend, 1.5 * blend, hi)); k = ss(0, blend, hi); w = {n: v * (1 - k) for n, v in rw.items()}; w["Head"] = w.get("Head", 0) + hh * k; w["Neck"] = w.get("Neck", 0) + (1 - hh) * k
    # 体：首の輪から下の面
    BF = b.F[b.body_faces]; from .io import split_uv
    i, Q, bu = split_uv(BF, b.uv[b.body_faces]); BV = b.V[i]; BT = tris(Q)[0]; nb = len(BV); at = {int(p): a for a, p in reversed(list(enumerate(i)))}; ring = np.array([at[int(p)] for p in b.ring]); a = th(BV[ring]); ring = ring if np.angle(np.exp(1j * np.diff(np.r_[a, a[0]]))).sum() > 0 else ring[::-1]; ring = np.roll(ring, -int(np.argmin(np.abs(th(BV[ring])))))
    seam = _zip(BV[ring], V[r], ring, r + nb); tint = np.median(col[r], 0); ref = lin("#ffe9de"); names = ["Skin.Body"] + [m.name for m in f.mats]; n = nb + len(V)
    A = np.concatenate([BV, V]); FT = np.concatenate([BT, seam, T + nb]); fm = np.r_[np.zeros(len(BT) + len(seam), int), mat + 1]; p0 = Tree(b.V, tris(b.F)[0])      # 縫った面を外向きに
    e = np.arange(len(BT), len(BT) + len(seam)); nrm = np.cross(A[FT[e, 1]] - A[FT[e, 0]], A[FT[e, 2]] - A[FT[e, 0]]); flip = (nrm * (A[FT[e]].mean(1) - g)).sum(1) < 0; FT[e[flip]] = FT[e[flip]][:, ::-1]
    BW = {x: b.W[i, a] for a, x in enumerate(rn) if b.W[i, a].any()}; allw = sorted(set(BW) | set(w)); WW = np.stack([np.r_[BW.get(x, np.zeros(nb)), w.get(x, np.zeros(len(V)))] for x in allw], 1); WW /= np.maximum(WW.sum(1, keepdims=True), 1e-9)
    kk = {k: np.r_[np.zeros((nb, 3)), v * s] for k, v in K.items()} | {("Pose." + k): np.r_[v[i], np.zeros((len(V), 3))] for k, v in b.fixes.items()}
    parts = [dict(name="Face.Skin", V=A, T=FT, uv=np.r_[bu, uv], col=np.r_[np.tile(tint, (nb, 1)), col], mat=fm, mats=names, W=WW, bones=allw, keys=kk)]; used = set(names)
    for q in H.parts.values():   # 目・眉・まつ毛・舌などの、頭だけに付く部品
        if q is f or q.name.startswith("Body_") or q.name == H.info.get("underwear"): continue
        if up(q.V).min() < 0: continue
        parts.append(dict(name=q.name, V=go(q.V), T=q.T, uv=q.uv, col=q.col, mat=q.mat, mats=[m.name for m in q.mats], W=np.ones((len(q.V), 1)), bones=["Head"], keys={k: v * s for k, v in q.keys.items() if not k.startswith(DROP)})); used |= {m.name for m in q.mats}
    d = ROOT / "assets/base" / name; mk = d / "base.json"
    if mk.is_file() and not json.loads(mk.read_text("utf8")).get("graft"): raise FileExistsError(f"{d} は graft が作った素体ではないので上書きしません")
    d.mkdir(parents=True, exist_ok=True); out = {}; info = dict(name=name, made_by="halo.body", graft=dict(head=head, scale=float(s)), face="Face.Skin", dims=vars(b.d), parts=[], images={}, materials={"Skin.Body": dict(color=[1, 1, 1, 1], image=None, vcol=True)}, roles={"Skin.Body": "skin"}, bones=b.rig.b, landmarks={k: go(v).tolist() for k, v in L.items()}, face_look=H.info.get("face_look"))
    if "look" in H.info: info["look"] = H.info["look"]
    for m, v in H.info["materials"].items():
        if m in used:
            info["materials"][m] = v; info["roles"][m] = H.roles[m]
            if v["image"] is not None: fn = H.info["images"][str(v["image"])]; info["images"][str(v["image"])] = fn; (d / fn).write_bytes((ROOT / "assets/base" / head / fn).read_bytes())
    for a, p in enumerate(parts):
        info["parts"].append(dict(name=p["name"], mats=list(p["mats"]), bones=list(p["bones"]), keys=list(p["keys"]))); out |= {f"{a}_V": p["V"].astype(np.float32), f"{a}_T": p["T"].astype(np.int32), f"{a}_uv": p["uv"].astype(np.float32), f"{a}_col": p["col"].astype(np.float32), f"{a}_mat": p["mat"].astype(np.uint8), f"{a}_W": p["W"].astype(np.float32)}
        for x, v in enumerate(p["keys"].values()): h = np.flatnonzero(np.abs(v).max(1) > 1e-7); out[f"{a}_k{x}i"], out[f"{a}_k{x}d"] = h.astype(np.int32), v[h].astype(np.float32)
    np.savez_compressed(d / "base.npz", **out); mk.write_text(json.dumps(info, ensure_ascii=False, indent=1), "utf8"); return dict(name=name, head_scale=round(float(s), 3), rim=len(r), neck_ratio=np.round([ratio(x) for x in (0., 1.57, 3.14, -1.57)], 2).tolist(), points=n, dir=str(d))
