# Copyright (c) 2026 Lida
"""GPU で布の重なりを解く（engine/overlap.hlsl。Windows の Direct3D 11）。目標の動きをなぞらせ、ぶつかる所だけを直す。

近い組ごとに仕切りの面を置き、点の移動をその手前で切るので、始めに交差が無ければ、ほとんど交差しない。ただし目標の動きの分だけ全部を運ぶ段（carry）は
仕切りの外なので、急な動きや狭い所では交差が残ることがある。体との当たりは押し出しだけ。だから結果は必ず check で測る。始めに交差があれば解かずに止める"""
import ctypes as ct
import sys
from pathlib import Path
import numpy as np
from .sheet import borders, outward, spots
ROOT = Path(__file__).resolve().parents[2]
DLL, CODE = ROOT / "bin/halo_overlap.dll", ROOT / "engine/overlap.hlsl"
SET = dict(sub=20, iters=1, every=5, slides=2, thick=.0018, range=.003, body_range=.025, cells=[.012, .02, .02], pairs=4000000, grab_max=.004, gamma=.8, damp=.01, low=1e-4, bend=2e-3, stretch=1.25, weight=4000., near=48, carry=1, snap=0., gravity=0., give=0.)
# sub 1/60秒の分割・thick 布どうしの間 m・range 近い組を探す幅 m・pairs 組の表の大きさ・grab_max 1分割で目標へ引く最大 m・damp 1秒後に残る速さ・bend 曲げの柔らかさ・stretch 探す辺の長さの余裕
# give 辺が元の長さからこの割合までは自由に伸び縮みする（曲げた関節で縮む・伸びる分。0 は遊びなし）
# carry 目標の動きの分だけ、先に全部をそろえて運ぶ・snap 目標からこの m を超えて離れた点の仕切りを外す（引っ掛かりは取れるが、突き抜けたまま残ることがある。0 で切）
FIELDS = [(n, ct.c_uint) for n in "n edges colors tris triEdges bodyPoints bodyTris bodyFrames grabs grabFrames steps sub maxPair iters every slides carry keep".split()] + [(n, ct.c_float) for n in "fps mu muBody floor thick range offBody rangeBody cellT cellE cellB gamma damp grab low halfE halfB grabMax gravity snap give".split()]
Setup = type("Setup", (ct.Structure,), {"_fields_": FIELDS})
ORDER = "colorStart points edge tri triEdge bodyX bodyT rest grabI grabX grabR bodyNear bodyN off carryX".split()
Arrays = type("Arrays", (ct.Structure,), {"_fields_": [(n, ct.c_void_p) for n in ORDER]})
Stats = type("Stats", (ct.Structure,), {"_fields_": [(n, ct.c_double) for n in ("gpuMs", "gpu95", "cpuMs", "pairsMost", "pairsFirst")]})
Tick = ct.CFUNCTYPE(ct.c_int, ct.c_uint)


def lack():
    """使えない理由。使えるなら None"""
    if sys.platform != "win32": return "布の重なりの計算は Windows の Direct3D 11 用です。ほかの OS では、立ち姿をほどく所と検査だけが使えます"
    if not DLL.is_file(): return "bin/halo_overlap.dll がありません。engine/build_overlap.cmd を実行してください"
    return None


def edges(T): return np.unique(np.sort(np.vstack([T[:, [0, 1]], T[:, [1, 2]], T[:, [2, 0]]]), 1), axis=0)


def morton(X, s=.004):
    """近い物どうしが並ぶ順。GPU の読み込みがそろう"""
    q = ((X - X.min(0)) / s).astype(np.uint64); r = np.zeros(len(X), np.uint64)
    for b in range(10):
        for a in range(3): r |= ((q[:, a] >> np.uint64(b)) & np.uint64(1)) << np.uint64(3 * b + a)
    return np.argsort(r, kind="stable")


def links(T, R, soft):
    """伸び（辺）と、向かい合う点を結ぶ曲げを、同じ点を触らない色に分ける → (色の始まり, 並んだ辺)"""
    u = edges(T); a = np.vstack([T[:, [0, 1]], T[:, [1, 2]], T[:, [2, 0]]]); far = np.r_[T[:, 2], T[:, 0], T[:, 1]]; k = np.sort(a, 1); o = np.lexsort(k.T[::-1]); k = k[o]; s = np.flatnonzero((k[1:] == k[:-1]).all(1)); B = np.c_[far[o[s]], far[o[s + 1]]]; E = np.vstack([u, B]); C = np.r_[np.zeros(len(u)), np.full(len(B), soft)]; L = np.linalg.norm(R[E[:, 0]] - R[E[:, 1]], axis=1)
    mask = [0] * len(R); col = np.empty(len(E), int)
    for j, (x, y) in enumerate(E.tolist()): q = mask[x] | mask[y]; b = ~q & (q + 1); col[j] = b.bit_length() - 1; mask[x] |= b; mask[y] |= b
    o = np.argsort(col, kind="stable"); e = np.zeros(len(E), [("a", "u4"), ("b", "u4"), ("l", "f4"), ("c", "f4")]); e["a"], e["b"], e["l"], e["c"] = E[o, 0], E[o, 1], L[o], C[o]; return np.r_[0, np.cumsum(np.bincount(col))].astype("u4"), e


def around(T, most=16):
    """面ごとの、点を共有する面"""
    from scipy.sparse import coo_matrix
    I = coo_matrix((np.ones(T.size), (np.repeat(np.arange(len(T)), 3), T.ravel()))).tocsr(); A = (I @ I.T).tocsr(); o = np.full((len(T), most), 0xffffffff, "u4")
    for t in range(len(T)): q = A.indices[A.indptr[t]:A.indptr[t + 1]]; q = q[q != t][:most]; o[t, :len(q)] = q
    return o


def rim(V, T):
    """体の面に縁の印を付ける：31 ビット目＝次の点までの辺が縁、30 ビット目＝点が縁"""
    e, p = borders(V, T); return T.astype("u4") | e.astype("u4") << np.uint32(31) | p.astype("u4") << np.uint32(30)


def tangled(scene):
    """始めの形で交わっている、動かす布の組 {(布, 布): (組, mm, 深さ mm)}"""
    from .rest import left
    return left({c["name"]: [c["V"], c["T"]] for c in scene["cloths"]}, [c["name"] for c in scene["cloths"] if c["fixed"]])


def solve(scene, values=None, say=lambda *_: None, check=True):
    """→ ({布: 位置 (コマ,点,3)}（場面と同じ fps）, 数)。動かす布が無ければ、目標をそのまま返す"""
    C = scene["cloths"]; free = [c for c in C if not c["fixed"]]
    if not free: return {c["name"]: np.asarray(c["X"], "f4") for c in C}, dict(計算="なし（布として解く所が無い）")
    why = lack()
    if why: raise RuntimeError(why)
    if check and (bad := tangled(scene)): raise ValueError("始めの形で布が交わっているので解けません：" + "・".join(f"{a}×{b} {v[0]}組" for (a, b), v in bad.items()) + "。overlap.json の order に内外の順を足して、立ち姿をほどいてください")
    v = {**SET, **(values or {})}; off = np.cumsum([0] + [len(c["V"]) for c in C]); V = np.vstack([c["V"] for c in C]).astype("f8"); R = np.vstack([c["R"] for c in C]).astype("f8"); T = np.vstack([c["T"] + a for c, a in zip(C, off)]); n = len(V); po = morton(V); inv = np.argsort(po); V, R = V[po], R[po]; T = inv[T]; T = T[morton(V[T].mean(1))]; cat = lambda k: np.concatenate([np.asarray(c[k], "f4") for c in C])[po]
    u = edges(T); u = u[morton(V[u].mean(1))]; start, e = links(T, R, v["bend"]); BX, BT = np.asarray(scene["body"]["X"], "f4"), scene["body"]["T"]; BT = BT[morton(BX[0][BT].mean(1).astype("f8"))]; X = np.concatenate([np.asarray(c["X"], "f4") for c in C], 1)[:, po]; frames = len(X)
    if len(BX) != frames or frames < 2: raise ValueError(f"体のコマ {len(BX)} と布の目標のコマ {frames} をそろえてください（2 コマ以上）")
    cu = np.zeros_like(X)      # 運ぶ量。同じ場所の布は、どの布でも同じにする（まわりの点の平均を2回）
    if v["carry"]:
        from scipy.spatial import cKDTree
        for t in range(frames - 1): k = cKDTree(X[t]).query(X[t], k=min(v["near"], n), workers=4)[1]; cu[t] = (X[t + 1] - X[t])[k].mean(1)[k].mean(1)
    w = np.concatenate([np.where(c["fixed"] | np.asarray(c.get("pin", np.zeros(len(c["V"]), bool))), 0., v["weight"]) for c in C])[po]; vo = np.zeros((n, 4), "f4"); vo[:, 3] = np.where(w > 0, cat("off"), -1); b = BX[0][BT]; fps = scene["fps"]; keep = round(60 / fps)
    if abs(60 / fps - keep) > 1e-6: raise ValueError(f"場面の fps は 60 を割り切れる数にしてください（今は {fps}）")
    steps = round(scene["seconds"] * 60); most = float(np.linalg.norm(R[u[:, 0]] - R[u[:, 1]], axis=1).max() * v["stretch"])
    A = dict(colorStart=start, points=np.c_[V, w].astype("f4"), edge=e, tri=T.astype("u4"), triEdge=u.astype("u4"), bodyX=BX, bodyT=rim(BX[0], BT), rest=np.c_[R, np.zeros(n)].astype("f4"), grabI=np.arange(n, dtype="u4"), grabX=X, grabR=np.c_[np.full(n, 1e6), np.where(w > 0, cat("pull"), 1)].astype("f4"), bodyNear=around(BT), bodyN=outward(BX, BT, spots(BX[0])).astype("f4"), off=vo, carryX=cu)
    A = {k: np.ascontiguousarray(a) for k, a in A.items()}; S = Setup(n=n, edges=len(e), colors=len(start) - 1, tris=len(T), triEdges=len(u), bodyPoints=BX.shape[1], bodyTris=len(BT), bodyFrames=frames, grabs=n, grabFrames=frames, steps=steps, sub=v["sub"], maxPair=v["pairs"], iters=v["iters"], every=v["every"], slides=v["slides"], carry=int(bool(v["carry"])), keep=keep,
              fps=fps, mu=0, muBody=0, floor=-9, thick=v["thick"], range=v["range"], offBody=.005, rangeBody=v["body_range"], cellT=v["cells"][0], cellE=v["cells"][1], cellB=v["cells"][2], gamma=v["gamma"], damp=v["damp"], grab=.2, low=v["low"], halfE=most / 2, halfB=float(np.linalg.norm(b - b.mean(1, keepdims=True), axis=2).max()), grabMax=v["grab_max"], gravity=v["gravity"], snap=v["snap"], give=v["give"])
    out = np.zeros((steps // keep, n, 4), "f4"); st, msg = Stats(), ct.create_string_buffer(2048); code = CODE.read_bytes(); tell = max(steps // 5, 1)

    @Tick
    def tick(i):
        if i % tell == tell - 1: say(f"計算 {i + 1}/{steps}")
        return 0
    f = ct.CDLL(str(DLL)).ho_solve; f.argtypes = [ct.c_char_p, ct.c_size_t, ct.c_void_p, ct.c_size_t, ct.c_void_p, ct.c_void_p, Tick, ct.c_void_p, ct.c_char_p, ct.c_size_t]
    if f(code, len(code), ct.byref(S), ct.sizeof(S), ct.byref(Arrays(**{k: A[k].ctypes.data for k in ORDER})), out.ctypes.data, tick, ct.byref(st), msg, len(msg)): raise RuntimeError("布の計算に失敗しました：" + msg.value.decode("utf8", "replace"))
    Y = np.concatenate([V[None].astype("f4"), out[..., :3]])[:, inv]; r = dict(点=n, GPU_ms=round(st.gpuMs, 1), GPU95_ms=round(st.gpu95, 1), CPU_ms=round(st.cpuMs, 2), 近い組の最大=int(st.pairsMost), 表の大きさ=v["pairs"], あふれ=st.pairsMost > v["pairs"], 有限=bool(np.isfinite(Y).all()), 仕切り=not v["snap"] and st.pairsMost <= v["pairs"])
    return {c["name"]: Y[:, a:z] for c, a, z in zip(C, off, off[1:])}, r
