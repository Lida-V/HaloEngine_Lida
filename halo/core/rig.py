# Copyright (c) 2026 Lida
"""骨格。姿勢は「休止からの世界の回転 D」と「付け根の位置 P」で持つ（骨のねじれの決まりに左右されない）。"""
import numpy as np


class Rig:
    def __init__(s, bones):
        """bones: {名前: {"head": [x,y,z], "tail": [x,y,z], "parent": 名前 or None}}"""
        s.b = {k: dict(v) for k, v in bones.items()}; s.refresh()
    def refresh(s, first=()):
        """骨の並び・親・位置の表を作り直す。first: 先頭に並びごと残す骨（描画へ送った後に骨を足すとき、番号を変えないため）"""
        s.names, done = list(first), set(first)
        while len(s.names) < len(s.b):
            n0 = len(s.names)
            for n, v in s.b.items():
                if n not in done and (v["parent"] is None or v["parent"] in done): done.add(n); s.names.append(n)
            if len(s.names) == n0: raise ValueError("骨の親子が輪になっています")
        s.i = {n: k for k, n in enumerate(s.names)}; s.p = [s.i[s.b[n]["parent"]] if s.b[n]["parent"] else -1 for n in s.names]; s.H = np.array([s.b[n]["head"] for n in s.names], float); s.T = np.array([s.b[n]["tail"] for n in s.names], float)
        s._off = np.array([s.H[k] - s.H[p] if p >= 0 else s.H[k] for k, p in enumerate(s.p)], float)
    def add_chain(s, prefix, parent, J):
        """関節の列 J から、prefix_0, prefix_1 … の骨を足す"""
        for k in range(len(J) - 1): s.b[f"{prefix}_{k}"] = dict(head=list(map(float, J[k])), tail=list(map(float, J[k + 1])), parent=parent); parent = f"{prefix}_{k}"
        s.refresh(); return [f"{prefix}_{k}" for k in range(len(J) - 1)]
    def fk(s, G, pelvis):
        """G: {骨: (F,3,3)}、pelvis: (F,3) 腰のずれ。戻り値 D (骨,F,3,3)、P (骨,F,3)。G に無い骨は親と一緒に動く"""
        F = len(pelvis); nb = len(s.names); D, P = np.empty((nb, F, 3, 3)), np.empty((nb, F, 3))
        s._forward(G, pelvis, range(nb), D, P)
        s.helpers(D, G)
        return D, P

    def fk_subset(s, G, pelvis, names):
        """指定した骨と祖先だけを骨番号で引ける辞書にする。反復補正の途中で使う。"""
        use = set()
        for name in names:
            k = s.i[name]
            while k>=0 and k not in use:
                use.add(k)
                k = s.p[k]
        # 補助骨の回転には親子関係の外の骨も要る。
        if any(s.names[k].startswith(("KneeBend.","ElbowBend.")) for k in use):
            D,P = s.fk(G,pelvis)
            return {k:D[k] for k in use}, {k:P[k] for k in use}
        F = len(pelvis)
        D = {k:np.empty((F,3,3)) for k in use}
        P = {k:np.empty((F,3)) for k in use}
        s._forward(G,pelvis,sorted(use),D,P)
        return D,P

    def _forward(s, G, pelvis, indices, D, P):
        off = s._off; I3 = np.eye(3)
        for k in indices:
            n = s.names[k]
            p = s.p[k]
            D[k][...] = G[n] if n in G else (D[p] if p>=0 else I3)
            if n=="Pelvis": P[k][...] = s.H[k]+pelvis
            elif p<0: P[k][...] = s.H[k]
            else: P[k][...] = P[p]+D[p] @ off[k]

    def helpers(s, D, G):
        """ひざ・ひじの間に置く補助の骨は、曲げの半分だけ回す"""
        for sd in "LR":
            for h, a, b in ((f"KneeBend.{sd}", f"UpperLeg.{sd}", f"LowerLeg.{sd}"), (f"ElbowBend.{sd}", f"UpperArm.{sd}", f"Forearm.{sd}")):
                if h in s.i and h not in G: M = D[s.i[a]] + D[s.i[b]]; U, _, V = np.linalg.svd(M); d = np.sign(np.linalg.det(U @ V)); U[..., :, 2] *= d[..., None]; D[s.i[h]] = U @ V
    def matrices(s, D, P, f, root):
        """f コマ目の描画用の行列 (骨,3,4)。root: 骨格の座標 → 世界 (4,4)"""
        Df = D[:, f]; rR = root[:3, :3]; rt = root[:3, 3]
        out = np.empty((len(s.names), 3, 4), dtype=np.float32)
        out[:, :, :3] = rR @ Df
        out[:, :, 3] = (P[:, f] - (Df @ s.H[:, :, None])[..., 0]) @ rR.T + rt
        return out
