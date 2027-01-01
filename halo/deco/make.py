# Copyright (c) 2026 Lida
"""deco.json の1つの飾りから部品を作り、人物へ付ける"""
import numpy as np
from . import bloom, data, metal, rest, spread, wing


def parts(q, fine=1., folder=None):
    """人物なしで部品だけ作る"""
    if q["種類"] == "翼": return [wing.build(q, s, fine) for s in (("左", "右") if q.get("鏡", True) else ("左",))]
    if q["種類"] == "金具": return metal.build(folder, q)
    if q["種類"] in ("花", "羽飾り"): return bloom.build(q)
    raise ValueError(f"まだ作れない種類です: {q['種類']}")


def _bones(rig, q, parent):
    """翼の骨を足す → 側ごとの骨の名前"""
    J = spread.joints(q); out = {}; old = list(rig.names)
    for sd, sg in (("L", 1), ("R", -1)):
        m = np.array([1, sg, 1]); N = [f"{n}.{sd}" for n in J["names"]]; out[sd] = N
        for k, n in enumerate(N): rig.b[n] = dict(head=(J["head"][k] * m).tolist(), tail=(J["tail"][k] * m).tolist(), parent=parent if J["parent"][k] is None else N[J["parent"][k]])
    rig.refresh(old)      # 先に描画へ送った体の骨の番号を変えない
    return out


def _root(b, p, bone, reach=.2, sink=8.):
    """羽の腕の付け根を、いちばん近い肌までなめらかに伸ばしてつなぐ。体の形が変わっても、組むたびに今の肌へ合う。付け根は体の骨に付けるので、羽を開いても離れない → 伸ばした長さ mm"""
    from scipy.spatial import cKDTree
    from ..core.geom import normals
    f = b.face; i = np.flatnonzero(p.piece == p.pieces.index("腕")); at = np.asarray(p.at)[i]; u = (at - at.min()) / np.ptp(at); w = np.clip(1 - u / reach, 0, 1); w = w * w * (3 - 2 * w); c = p.V[i][u < 1e-6].mean(0); k = cKDTree(f.V).query(c)[1]; n = normals(f.V, f.T)[k]; d = f.V[k] - n * sink / 1000 - c
    p.V[i] += w[:, None] * d; v = normals(p.V, np.asarray(p.T), p.weld)[i]; p.N[i] = p.N[i] * (1 - w[:, None]) + v * w[:, None]; p.N[i] /= np.linalg.norm(p.N[i], axis=1, keepdims=True) + 1e-12
    for m in dict.fromkeys([*p.W, bone]): a = np.array(p.W.get(m, np.zeros(len(p.V))), float); a[i] = a[i] * (1 - w) + (w if m == bone else 0); p.W[m] = a
    return float(np.linalg.norm(d) * 1000)


def wear(b, folder, only=None, fine=1.):
    """人物 b（Base）へ足す → 部品の名前"""
    from ..core import stages
    new, made = [], []
    for q in data.load(folder)["飾り"]:
        if q.get("隠す") or only and q["名"] not in only: continue
        # 保存するのは取り付け前の部品。人物の目印・骨・肌・髪への合わせは毎回行う。
        P = stages.product("飾りの部品", lambda spec, level: parts(spec, level, folder), (q, fine), folder)
        at = q.get("付ける", {}); mark = at.get("合わせる"); bone = at.get("骨", "UpperChest" if q["種類"] == "翼" else "Head")
        if bone not in b.rig.i: raise ValueError(f"{q['名']} の 付ける: 骨 {bone} がありません（{'、'.join(b.rig.names)}）")
        if mark:      # 設定画での目印の位置と、人物の目印の差だけ、形を変えずに動かす
            k, z = mark; m = np.asarray(b.landmarks[k], float) * 1000; d = np.array([0 if v is None else m[i] - v for i, v in enumerate(z)]) / 1000
            for p in P: p.V = p.V + d
        if q["種類"] == "翼":
            N = _bones(b.rig, q, bone)
            for p in P: p.W = spread.weights(q, p.at, p.arm, N[p.name[-1]])
            if at.get("肌へ", True): [_root(b, p, bone) for p in P]
            from . import tip; tip.add(b.rig, q); [tip.split(b.rig, q, p) for p in P]
        else:
            for p in P: p.W = {bone: np.ones(len(p.V))}
            made.append((q, P))
        for p in P: b.parts[p.name] = p; new.append(p.name)
    b.settled = rest.settle(b, folder, made)      # 髪の面へ乗せる
    return new
