# Copyright (c) 2026 Lida
"""設計値 → 1人のキャラクター。素体を読み、顔と体の寸法を変え、材質・髪・衣装・影の法線を付ける。
大きさはすべて素体の目印（landmarks）と骨の位置から決めるので、目印のそろった素体なら同じ設計値が使える。"""
import numpy as np
from ..core.base import Base
from ..core.roles import FLAT, NOLINE
from ..core.geom import *

LOOK = dict(iris="#4a78c8", iris_light="#a9dcf5", lash="#2a1a26", brow="#6b4a4a")


def blob(d, r): return 1 - ss(r[0], r[1], d)


def face_warp(base, k, scale=1.):
    """顔の設計値の変形。重みは休止の点だけで決めるので、表情の動きにも同じ拡大・回転が掛かる"""
    # mm は出力時の実寸。身長倍率を先に打ち消す。角度や比率には掛けない。
    def mm(n): return k[n] * .001 / scale
    L = base.landmarks; u = L["eye"][2] - L["chin"][2]; E, M, N, C, H = (L[n] for n in ("eye", "mouth", "nose", "chin", "head_center")); F = base.face; tree = Tree(F.V, F.T); top = float(F.V[:, 2].max())
    def skin(t, X): O = X.copy(); O[:, 0] = N[0] + u; return N[0] + u - t.ray(O, [-1., 0, 0], 3 * u)[0]   # 前から見た肌の位置 x
    brows = {n: p.V.copy() for n, p in base.parts.items() if n.startswith("Brow")}
    # 網目に分布の頂点がなくても、片側の肌の最大移動が指定mmとなるようにする。
    # 眉・目などの別部品、表情キーと目印にも、休止時の肌で測った同じ倍率を使う。
    def width_weights(b, z):
        side = ss(.06 * u, .60 * u, np.abs(b[:, 1]))
        side *= ss(H[0] - .45 * u, H[0] + .6 * u, b[:, 0]) * ss(C[2] - .5 * u, C[2] - .15 * u, b[:, 2])
        return side * np.exp(-((b[:, 2] - z) / (.32 * u)) ** 2)
    widths = []
    for key, h in (("jaw_width", .17), ("cheek_width", .60)):
        if not k[key]: continue
        z = C[2] + h*u
        w = width_weights(F.V, z)
        peak = np.array([w[F.V[:, 1]*sign > 0].max(initial=0.) for sign in (-1, 1)])
        if np.any(peak <= 1e-6):
            raise ValueError(f"character.face.{key}: 左右の肌に幅の基準点がありません")
        widths.append((z, mm(key)/peak))
    def fn(P, part, b):
        P = P.copy(); front = ss(H[0], H[0] + .45 * u, b[:, 0]); y = np.abs(b[:, 1]); sg = np.sign(b[:, 1])
        if part.name.startswith("Brow"): P[:, 2] += mm("brow_raise"); return P
        a = np.radians(k["eye_tilt"])
        for s in (1, -1):   # 目：中心のまわりに拡大・傾け、場所を動かす。白目・まつ毛・まぶたが同じ写像で動く
            c = np.array([E[0], s * E[1], E[2]]); w = blob(np.hypot(b[:, 1] - c[1], b[:, 2] - c[2]) / u, (.30, .50)) * front; q = P - c; dy, dz = q[:, 1] * k["eye_scale"], q[:, 2] * k["eye_scale"] * k["eye_height"]; t = a * s; P[:, 1] += w * (dy * np.cos(t) - dz * np.sin(t) - q[:, 1] + s * mm("eye_apart")); P[:, 2] += w * (dy * np.sin(t) + dz * np.cos(t) - q[:, 2] + mm("eye_raise"))
        w = blob(np.linalg.norm(b - N, axis=1) / u, (.05, .28)); P[:, 0] += w * mm("nose_out"); P[:, 2] += w * mm("nose_raise")
        w = blob(np.hypot((b[:, 1]) / (1.25 * u), (b[:, 2] - M[2]) / (.8 * u)) * 2, (.36, .95)) * front; P[:, 1] += w * P[:, 1] * (k["mouth_width"] - 1); P[:, 2] += w * mm("mouth_raise")
        for z, amount in widths:
            P[:, 1] += sg * width_weights(b, z) * np.where(sg > 0, amount[1], amount[0])
        w = (1 - ss(C[2], M[2] - .06 * u, b[:, 2])) * ss(C[0] - 1.45 * u, C[0] - .5 * u, b[:, 0]) * ss(C[2] - .5 * u, C[2] - .15 * u, b[:, 2]); P[:, 2] -= w * mm("chin_length"); P[:, 0] += w * mm("chin_out")
        if k["ear_scale"] != 1: c = np.array([H[0] - .05 * u, 0, E[2] - .15 * u]); w = ss(0, .10 * u, y - ear_base(b, H, E, u)) * (np.abs(b[:, 2] - c[2]) < .75 * u) * (np.abs(b[:, 0] - c[0]) < .6 * u); c = np.c_[np.full(len(b), c[0]), sg * ear_base(b, H, E, u), np.full(len(b), c[2])]; P += (w * (k["ear_scale"] - 1))[:, None] * (P - c)
        return P
    base.warp(fn, [n for n, p in base.parts.items() if p.W.get("Head", np.zeros(1)).max() > .5])
    if brows:   # 眉は、変形した後の肌から元と同じだけ浮かせる
        new = Tree(F.V, F.T)
        for n, v in brows.items(): p = base.parts[n]; d = skin(new, p.V) - skin(tree, v); p.V[:, 0] += np.where(np.isfinite(d), d, 0)
    for n, s in (("eye", 1), ("mouth", 0), ("nose", 0), ("chin", 0)):   # 目印も同じだけ動かす
        d = Part("目印", L[n][None], np.zeros((0, 3), int), []); L[n] = fn(L[n][None].copy(), d, L[n][None])[0]


def ear_base(b, H, E, u): return .97 * u + .25 * np.maximum(b[:, 2] - E[2], 0)   # 耳の付け根の左右の位置


def body_warp(base, k):
    r = base.rig; J = {n: (r.H[r.i[n]], r.T[r.i[n]]) for n in ("UpperArm.L", "Forearm.L", "UpperLeg.L", "LowerLeg.L")}; ch = r.H[r.i["UpperChest"]]; f = base.face.V; q = (np.abs(f[:, 2] - ch[2]) < .05) & (f[:, 1] > .02) & (f[:, 1] < .12); tip = f[q][f[q][:, 0].argmax()]
    def fn(P, part, b):
        P = P.copy(); s = np.where(b[:, 1] >= 0, 1., -1.)[:, None] * [[0, 1, 0]] + [[1, 0, 1]]; B, X = b * s, P * s
        def swell(a, c, m, w): d = unit(c - a); o = a + ((X - a) @ d)[:, None] * d; return (w * (m - 1))[:, None] * (X - o)
        hip, foot, sh, wr = J["UpperLeg.L"][0], J["LowerLeg.L"][1], J["UpperArm.L"][0], J["Forearm.L"][1]; D = 0
        if k["legs"] != 1: w = 1 - ss(hip[2] - .16, hip[2] - .03, B[:, 2]); D = D + swell(*J["UpperLeg.L"], k["legs"], w * ss(-.03, .03, B[:, 2] - J["LowerLeg.L"][0][2])) + swell(*J["LowerLeg.L"], k["legs"], w * (1 - ss(-.03, .03, B[:, 2] - J["LowerLeg.L"][0][2])))
        if k["arms"] != 1: e = J["Forearm.L"][0][1]; w = ss(sh[1] + .03, sh[1] + .11, B[:, 1]) * (1 - ss(wr[1] - .05, wr[1] - .005, B[:, 1])); t = ss(e - .03, e + .03, B[:, 1]); D = D + swell(*J["UpperArm.L"], k["arms"], w * (1 - t)) + swell(*J["Forearm.L"], k["arms"], w * t)
        if k["bust"] != 1: d = np.hypot(B[:, 1] - tip[1], B[:, 2] - tip[2]); x0 = tip[0] - .085; X[:, 0] += (k["bust"] - 1) * np.maximum(B[:, 0] - x0, 0) * blob(d, (.02, .085))
        return (X + D) * s
    base.warp(fn, [n for n, p in base.parts.items() if p.W.get("Head", np.zeros(len(p.V))).min() < .5])


TORSO = ("Bodice", "Belt", "Hip", "Lacing", "Brief", "Collar", "Blouse", "Placket", "Suit")


def _skip(n, k):
    """布 n に、肌の姿勢の補正 k を写さないか。袖は全部、胴まわりは腕の補正のほか（股・ひざなど）を写さない。
    胴まわりの布は脚の付け根をまたぐので、肌の深い折れ目をそのまま写すと裏返る"""
    return "Sleeve" in n or any(x in n for x in TORSO) and not k.startswith(("Pose.arm_", "Pose.elbow"))


def pose_regions(f, reach):
    """隠す前の肌から、衣装の全グループに共通の補正範囲を求める。"""
    head = f.W.get("Head", np.zeros(len(f.V)))
    keys = {}
    for k, d in f.keys.items():
        m = np.flatnonzero(np.maximum(np.maximum(np.abs(d[:, 0]), np.abs(d[:, 1])), np.abs(d[:, 2])) > 1e-6)
        if len(m) and head[m].max() < .5:
            points = f.V[m]
            keys[k] = (d, points.min(0) - reach, points.max(0) + reach)
    return keys


def follow_pose(base, names, skin, reach=.02):
    """体の姿勢の補正（ひざ・ひじの曲げなど、頭に付かないキー）を、体に沿う布にも同じだけ掛ける。
    skin: 隠れる肌を外す前の三角。外した後の肌から写すと、布の途中で動きが途切れて突き抜ける。
    袖は体から離れてふくらむので、ひじ・肩の補正 Pose.* は写さない（近い所だけ動いて、肩の上が破れる）"""
    # 追加の衣装がなければ、補正を写す先もなく最近点検索のライブラリは不要。
    if names: follow_regions(base, names, skin, reach, pose_regions(base.face, reach))


def follow_regions(base, names, skin, reach, every):
    """同じ肌から測った範囲を共有し、最近点は各グループの対象面から選ぶ。"""
    if not names or not every: return
    f = base.face
    tree = Tree(f.V, skin)
    for n in names:
        p = base.parts[n]; keys = {k: v for k, v in every.items() if not (k.startswith("Pose.") and _skip(n, k))}
        if not any(((p.V > a) & (p.V < b)).all(1).any() for _, a, b in keys.values()): continue
        X, t = tree.near(p.V); A, B, C = (f.V[skin[t, i]] for i in range(3)); N = np.cross(B - A, C - A); q = np.maximum((N * N).sum(1), 1e-18); u = (np.cross(C - B, X - B) * N).sum(1) / q; v = (np.cross(A - C, X - C) * N).sum(1) / q; w = np.clip(np.stack([u, v, 1 - u - v], 1), 0, 1); w /= w.sum(1, keepdims=True); near = 1 - ss(reach * .6, reach, np.linalg.norm(X - p.V, axis=1))
        triangles = skin[t]
        used = np.unique(triangles)
        for k, (d, _, _) in keys.items():
            if not d[used].any(): continue
            e = (d[triangles] * w[..., None]).sum(1) * near[:, None]
            if np.abs(e).max() > 1e-6: p.keys[k] = p.keys.get(k, 0) + e


def dress(base, body, eyes):
    """材質を決める。素体の画像はそのまま使い、色は掛ける。目の色は 設計値 → 素体が持つ色 → 標準 の順"""
    own = (base.info.get("face_look") or {}).get("color") or {}; col = lambda n: lin(eyes[n] or own.get(n) or LOOK[n]); skin = lin(body["skin"]) / lin("#ffe9de")
    for p in base.parts.values():
        for m in p.mats:
            n = m.kind; lit = m.color[:3]; m.sphere = 0.; m.role = "flat" if n in FLAT else m.role
            if n == "iris": m.iris = None if own.get("iris_image") and not eyes["iris"] else (col("iris"), col("iris_light"))
            elif n == "sclera": m.color = (.93, .90, .93)
            elif n == "socket" and own.get("socket"): m.role, m.color, m.vcol, m.texture = "flat", lin(own["socket"]), False, None   # 目の奥の壁。光を受けると影の中で桃色の帯に見える
            elif n == "cornea": m.color, m.alpha = (1, 1, 1), .02
            elif n == "glint": m.color = (1, 1, 1)
            elif n == "lid_shade": m.color, m.alpha = (.10, .06, .16), .3
            elif ".Drawn" in m.name and not eyes.get("brow" if n == "brow" else "lash"): m.vcol, m.color = m.texture is None, (1, 1, 1)   # 絵の色のまま（face/style.py）
            elif n in ("lash", "line"): m.vcol = False; m.color = tuple(col("lash")) if n == "lash" else (.35, .16, .17)
            elif n == "brow": m.vcol, m.color = False, tuple(col("brow"))
            else: m.color = tuple(np.clip(np.asarray(m.color[:3]) * skin, 0, 1))
            if n in ("oral", "teeth", "tongue") and m.vcol: m.color, m.sphere, m.receive = tuple(lit), 1. if n == "oral" else .3, 0.   # 奥行きは点の色（face/oral.py）で付ける。落ち影は受けず、奥の壁は一様な陰、歯と舌は明るい側にする。肌の色も掛けない
            if n in NOLINE: m.ink = 0.; m.shadow = m.role != "flat"


def fade_ink(part, reach={"oral": (.0001, .0008), "skin_plain": (.0004, .003)}):
    """線を出さない面との境目へ向けて、輪郭線を細くして消す。境目に太さが残ると、口角に黒い点、目頭に短い線が出る。
    reach: 役割 → (線を0にする距離, 元の太さに戻る距離) m。口は短くする（長いと、口を開けた横顔で唇の輪郭が途切れる）"""
    from scipy.spatial import cKDTree
    ink = np.asarray(part.ink if part.ink is not None else np.ones(len(part.V)), float)
    for kind, r in reach.items():
        no = np.isin(part.mat, [i for i, m in enumerate(part.mats) if getattr(m, "kind", "") == kind])
        if not no.any() or no.all(): continue
        e = np.intersect1d(part.weld[part.T[no]], part.weld[part.T[~no]])
        if len(e): ink = ink * ss(*r, cKDTree(part.V[np.isin(part.weld, e)]).query(part.V)[0])
    part.ink = ink


def ridge(base, deep=24.):
    """鼻すじと口もとの輪郭線を、奥へ deep mm ずらす。斜めから見て、すぐ後ろに頬がある所では線が消え、真横で後ろが背景になると出る。
    ずらさないと、斜め45度で眉間から鼻先まで太い縦線が出る。向きごとの切り替えを作らずに済む"""
    f, L = base.face, base.landmarks; u = L["eye"][2] - L["chin"][2]; y, z = f.V[:, 1] - L["nose"][1], f.V[:, 2]; front = f.V[:, 0] > L["head_center"][0] + .3 * u
    if "Nose.Line" in base.parts: deep = np.where((np.abs(y) < .024) & (z > L["nose"][2] - .022) & (z < L["nose"][2] + .066), 60., deep)      # 鼻の線を部品で描く顔（face/nose_line.py）では、顔の上に重なる鼻の輪郭線を出さない
    f.ridge = deep * front * (1 - ss(.30 * u, .55 * u, np.abs(y))) * ss(L["mouth"][2] - .22 * u, L["mouth"][2] - .08 * u, z) * (1 - ss(L["eye"][2] + .45 * u, L["eye"][2] + .75 * u, z))


def mouth_profile_ink(base, theta_deg=72., tilts=(35., 58.), s_out=.0001, embed=.00003,
                      eps=5e-6, g_len=5e-6, guide_copies=16, mat_ink=1.):
    """開いた口を横から見たときの輪郭線用ヘルパー部品（Mouth.ProfileInk）を追加する。
    engine/shaders.hlsl を変更せず、skin–oral 境目辺のすぐ裏へ、極細・角度選別リボンを作る。
    - 通常パス / real / clay では、その場所の肌と同じ材質・色・法線なので、細く見えても分からない。
    - 線の太さは寄ると画素で頭打ちになる（VSInk の px * 3.2）。深く埋めると寄りで皮膚の裏に隠れて消えるので、embed は浅く保つ。
    - 輪郭線パス（VSInk / rFront）では全頂点 ink=0 の同座標ガイド三角（weld 統合）で
      前縁・奥縁の平滑法線のみを ±d_ext へ振り、展開後も法線を N_tgt=(sinθ, ±cosθ, 0) に保つ。
      正面・斜め45°では表面カリングされ、左右80°/90°付近でのみ唇の輪郭線を補完する。
    clean() の後に呼び、ガイド頂点の統合を防ぐ。"""
    import copy, math
    f = base.face
    if "Mouth.ProfileInk" in base.parts or f.weld is None: return None
    oral_ids = [i for i, m in enumerate(f.mats) if getattr(m, "kind", "") == "oral"]
    if not oral_ids: return None
    oral_mask = np.isin(f.mat, oral_ids)
    skin_mask = ~oral_mask
    if not oral_mask.any() or not skin_mask.any(): return None
    oral_T, skin_T = f.T[oral_mask], f.T[skin_mask]
    oral_edges = {(int(f.weld[u]), int(f.weld[v])) for t in oral_T for u, v in ((t[0], t[1]), (t[1], t[2]), (t[2], t[0]))}
    edges = [(int(u), int(v)) for t in skin_T for u, v in ((t[0], t[1]), (t[1], t[2]), (t[2], t[0])) if (int(f.weld[v]), int(f.weld[u])) in oral_edges]
    if not edges: return None

    N_skin = normals(f.V, skin_T, f.weld)
    edge_set = {(int(f.weld[u]), int(f.weld[v])) for u, v in edges}
    opp = {}
    for t in skin_T:
        for i in range(3):
            a, b, c = int(t[i]), int(t[(i + 1) % 3]), int(t[(i + 2) % 3])
            if (int(f.weld[a]), int(f.weld[b])) in edge_set: opp[(int(f.weld[a]), int(f.weld[b]))] = c
    v_out = {}
    for u, v in edges:
        c = opp.get((int(f.weld[u]), int(f.weld[v])))
        if c is None: continue
        d = f.V[c] - .5 * (f.V[u] + f.V[v])
        for idx in (u, v):
            n = N_skin[idx]; dt = d - n * np.dot(d, n); l = np.linalg.norm(dt)
            if l > 1e-8: v_out[idx] = v_out.get(idx, np.zeros(3)) + dt / l
    for idx, vec in list(v_out.items()):
        l = np.linalg.norm(vec); v_out[idx] = vec / l if l > 1e-8 else np.zeros(3)

    th = math.radians(theta_deg); st_th, ct_th = math.sin(th), math.cos(th)
    V_list, T_list, src_idx, ink_list = [], [], [], []
    for li, tilt_deg in enumerate(tilts):
        tl = math.radians(tilt_deg); st_tl, ct_tl = math.sin(tl), math.cos(tl)
        for sg in (1., -1.):
            N_tgt = np.array([st_th, -sg * ct_th, 0.])
            for u, v in edges:
                pu0 = f.V[u].copy() + v_out.get(u, 0.) * s_out - N_skin[u] * embed
                pv0 = f.V[v].copy() + v_out.get(v, 0.) * s_out - N_skin[v] * embed
                ev = pv0 - pu0; elen = np.linalg.norm(ev)
                if elen < 1e-8: continue
                t_hat = ev / elen
                d_ext = np.cross(N_tgt, t_hat); dl = np.linalg.norm(d_ext)
                if dl < 1e-6: continue
                d_ext /= dl

                # 層ごと・左右ごとに 10μm 以上離し、render.py の weld(1e-6) 非衝突を保証
                sep = np.array([0., sg * (1.2e-5 + li * 2.0e-5), 0.])
                shrink = min(2.0e-6, elen * .001)
                p0 = pu0 + sep + t_hat * shrink; p1 = pv0 + sep - t_hat * shrink
                p2 = p1 + d_ext * eps; p3 = p0 + d_ext * eps
                sn_f = N_tgt * ct_tl - d_ext * st_tl; sn_b = N_tgt * ct_tl + d_ext * st_tl
                d_gf = unit(np.cross(sn_f, t_hat)); d_gb = unit(np.cross(sn_b, t_hat))

                bi = len(V_list)
                V_list.extend([p0, p1, p2, p3]); src_idx.extend([u, v, v, u]); ink_list.extend([1., 1., 1., 1.])
                if np.dot(np.cross(p1 - p0, p2 - p0), N_tgt) >= 0: T_list += [[bi, bi + 1, bi + 2], [bi, bi + 2, bi + 3]]
                else: T_list += [[bi, bi + 2, bi + 1], [bi, bi + 3, bi + 2]]

                # ガイド三角は全頂点 ink=0.0（PSInk で完全破棄）かつ面A縁と同座標（weld 統合）
                gf = len(V_list); g0, g1 = p0 + d_gf * g_len, p1 + d_gf * g_len
                V_list.extend([p0.copy(), p1.copy(), g0, g1]); src_idx.extend([u, v, u, v]); ink_list.extend([0., 0., 0., 0.])
                tf1 = [gf, gf + 1, gf + 2] if np.dot(np.cross(p1 - p0, g0 - p0), sn_f) >= 0 else [gf, gf + 2, gf + 1]
                tf2 = [gf + 1, gf + 3, gf + 2] if np.dot(np.cross(g1 - p1, g0 - p1), sn_f) >= 0 else [gf + 1, gf + 2, gf + 3]
                T_list.extend([tf1, tf2] * guide_copies)

                gb = len(V_list); g2, g3 = p3 + d_gb * g_len, p2 + d_gb * g_len
                V_list.extend([p3.copy(), p2.copy(), g2, g3]); src_idx.extend([u, v, u, v]); ink_list.extend([0., 0., 0., 0.])
                tb1 = [gb, gb + 1, gb + 2] if np.dot(np.cross(p2 - p3, g2 - p3), sn_b) >= 0 else [gb, gb + 2, gb + 1]
                tb2 = [gb + 1, gb + 3, gb + 2] if np.dot(np.cross(g3 - p2, g2 - p2), sn_b) >= 0 else [gb + 1, gb + 2, gb + 3]
                T_list.extend([tb1, tb2] * guide_copies)

    if not T_list: return None
    V = np.array(V_list, float); T = np.array(T_list, np.int64); src = np.array(src_idx, int)
    # 通常の描画に漏れても見えないよう、その場所の肌と同じ材質・色・法線にする
    near = np.bincount(f.mat[skin_mask][np.isin(skin_T, np.unique(src)).any(1)]).argmax()
    mat = copy.copy(f.mats[near]); mat.name = "Mouth.ProfileInk"; mat.ink, mat.double, mat.shadow, mat.alpha = mat_ink, False, False, 1.
    mat.kind = "line"
    keys = {k: dv[src] for k, dv in f.keys.items() if not k.startswith("Pose.") and np.abs(dv[src]).max() > 1e-7}
    p = Part("Mouth.ProfileInk", V, T, [mat], uv=None if f.uv is None else f.uv[src], col=None if f.col is None else f.col[src], N=(N_skin if f.N is None else f.N)[src],
             Nk=None if f.Nk is None else f.Nk[src],
             ink=np.array(ink_list, float), W={bn: w[src] for bn, w in f.W.items()}, keys=keys).limit()
    base.add(p); base.helpers.append(p.name)
    return p


def _visible_ids(original, triangles):
    # 元の面の番号を、向きを含む頂点番号の組で照合する。
    index = {tuple(t): i for i, t in enumerate(original)}
    if len(index) != len(original): return None
    ids = np.array([index.get(tuple(t), -1) for t in triangles], dtype=np.intp)
    if np.any(ids < 0) or len(np.unique(ids)) != len(ids): return None
    return ids


def visible_faces(original, triangles, quads):
    """残った三角に対応する元の四角面を保つ。片側だけ残った所は三角のまま。"""
    if len(original) != len(quads) * 2 or not len(triangles): return None
    ids = _visible_ids(original, triangles)
    if ids is None: return None
    keep = np.zeros(len(original), bool)
    keep[ids] = True
    from .wear_parts import keep_quads
    return keep_quads(quads, keep)


def _dressed_faces(part, original, materials, quads):
    """服に隠れる面を元の四角単位で外す。境界で見えている肌は削らない。"""
    from .wear_parts import keep_quads
    expanded, owner = tris(quads)
    if not np.array_equal(original, expanded) or len(materials) != len(original): return None
    if np.any(np.bincount(owner, minlength=len(quads)) > 2): return None
    ids = _visible_ids(original, part.T)
    if ids is None or not len(ids) or not np.array_equal(part.mat, materials[ids]): return None
    keep = np.zeros(len(original), bool)
    keep[ids] = True
    # 連続する三角のうち、由来と材質が一致する対だけを一緒に残す。
    first = np.flatnonzero((owner[1:] == owner[:-1]) & (materials[1:] == materials[:-1]))
    keep[first] = keep[first + 1] = keep[first] | keep[first + 1]
    part.T, part.mat = original[keep], materials[keep]
    if len(first) == len(quads): return np.asarray(quads)[keep[::2]]
    return keep_quads(quads, keep)


def _stage_files():
    """各段階が依存するソースファイル一覧を返す"""
    from pathlib import Path
    here = Path(__file__).parent
    halo = here.parent
    body_py = sorted((halo / "body").glob("*.py"))
    shade_py = sorted((halo / "shade").glob("*.py"))
    core_base = [halo / "core" / n for n in ("base.py", "geom.py", "rig.py", "roles.py")]
    base = [here / "character.py", here / "proportion.py", here / "wear_pattern.py", *core_base, *body_py]
    outfit = [here / n for n in ("character.py", "outfit.py", "gown.py", "wear_parts.py", "wear_pattern.py", "wear_strand.py", "jewel.py")] + [halo / "quality/source.py"]
    hair = [here / n for n in ("character.py", "hair.py", "hair_chart.py", "hair_lines.py", "wear_parts.py", "wear_pattern.py", "wear_strand.py", "wear_press.py")] + [halo / "quality/pose.py"]
    decor = [here / n for n in ("character.py", "wing.py", "crown.py", "jewel.py", "wear_parts.py", "wear_pattern.py")]
    shade = [here / "character.py", halo / "core/tidy.py", *shade_py]
    return dict(base=base, outfit=outfit, hair=hair, decor=decor, shade=shade)


def _asset_files(c):
    """設計値が参照する素体・髪設計図ファイル"""
    base_dir = ROOT / "assets/base" / c["base"]
    base_assets = [base_dir / n for n in ("base.json", "base.npz", "pose.npz")]
    hair_assets = []
    if c["hair"].get("style") == "chart" and c["hair"].get("chart"):
        hair_assets.append(ROOT / "assets/hair" / f"{c['hair']['chart']}.json")
    return base_assets, hair_assets


def _stage_keys(c, shade):
    """段階ごとの依存キー（正規化JSON＋親段階キー＋関連ファイルmtime/sizeハッシュ）"""
    from ..core import cache
    from .hair import ARM
    files = _stage_files()
    base_assets, hair_assets = _asset_files(c)
    eyes_color = {k: v for k, v in c["eyes"].items() if k != "nose_mark"}
    k_base = cache.digest("char.base", c["base"], c["face"], c["body"], eyes_color, cache.stamp_files(files["base"] + base_assets))
    quad_file = ROOT / "assets/base" / c["base"] / "quads.npz"
    k_outfit = cache.digest("char.outfit", k_base, c["outfit"], list(ARM), cache.stamp_files(files["outfit"] + [quad_file]))
    k_hair = cache.digest("char.hair", k_outfit, c["hair"], c["outfit"], cache.stamp_files(files["hair"] + hair_assets))
    k_decor = cache.digest("char.decor", k_hair, c["wings"], c["crown"], cache.stamp_files(files["decor"]))
    shade_stamp = cache.stamp_files(files["shade"])
    k_face_shade = cache.digest("char.face_shade", k_outfit, shade_stamp)
    k_hair_shade = cache.digest("char.hair_shade", k_hair, shade_stamp)
    k_shade = cache.digest("char.shade", k_decor, bool(shade), c["eyes"]["nose_mark"], shade_stamp)
    return dict(base=k_base, outfit=k_outfit, hair=k_hair, decor=k_decor, shade=k_shade,
                face_shade=k_face_shade, hair_shade=k_hair_shade)


def build(c, shade=True):
    """c: spec.normalize の character。戻り値 Base（parts・rig・chains つき）。描画だけに使う部品の名前は base.helpers"""
    from ..core import cache
    from . import hair, outfit, proportion, wear_press, wing, crown
    use_cache = cache.enabled()
    status = {s: "skip" for s in ("base", "outfit", "hair", "decor", "shade")}
    keys = _stage_keys(c, shade) if use_cache else None

    if use_cache:
        # 深い段階から逆順に探すことで、完全一致時はコピー1回のみで返す
        hit = cache.CACHE.get("char.shade", keys["shade"])
        if hit is not None:
            status["shade"] = "hit"
            cache.CACHE.last["character"] = status
            return hit
        decor_hit = cache.CACHE.get("char.decor", keys["decor"])
        if decor_hit is not None:
            b, hair_name = decor_hit
            status["decor"] = "hit"
            start = "shade"
        else:
            hair_hit = cache.CACHE.get("char.hair", keys["hair"])
            if hair_hit is not None:
                b, hair_name = hair_hit
                status["hair"] = "hit"
                start = "decor"
            else:
                outfit_hit = cache.CACHE.get("char.outfit", keys["outfit"])
                if outfit_hit is not None:
                    b = outfit_hit
                    hair_name = None
                    status["outfit"] = "hit"
                    start = "hair"
                else:
                    base_hit = cache.CACHE.get("char.base", keys["base"])
                    if base_hit is not None:
                        b = base_hit
                        hair_name = None
                        status["base"] = "hit"
                        start = "outfit"
                    else:
                        b = None
                        hair_name = None
                        start = "base"
    else:
        b = None
        hair_name = None
        start = "base"

    order = ("base", "outfit", "hair", "decor", "shade")
    run_from = order.index(start)

    if run_from <= 0:
        status["base"] = "miss"
        b = Base(c["base"]); f, B = c["face"], c["body"]; b.helpers, b.notes = [], []
        if proportion.needed(B): b.proportion = proportion.fit(b, B)
        if any(f[n] != (1. if n in ("eye_scale", "eye_height", "mouth_width", "ear_scale") else 0.) for n in f): face_warp(b, f, B["height"] / b.height)
        if any(B[n] != 1 for n in ("bust", "legs", "arms")): body_warp(b, B)
        dress(b, B, c["eyes"]); fade_ink(b.face)
        if use_cache: cache.CACHE.put("char.base", keys["base"], b)

    if run_from <= 1:
        status["outfit"] = "miss"
        full = b.face.T.copy()
        if c["outfit"]["type"] != "none":
            from ..quality.source import quads
            original = b.face.quads
            if original is None: original = quads(b, {b.face.name: b.face}).get(b.face.name)
        else:
            original = None
        new = outfit.build(b, c["outfit"])
        if original is not None and len(b.face.T) != len(full):
            q = _dressed_faces(b.face, full, b.bare[1], original); b.bare_quads = original      # 服を切ったときに肌を戻すための、隠す前の四角
            b.face.quads = q
            b.face.faces = q   # 既存外部参照互換のエイリアス
            if q is None: b.notes.append("着衣後の肌の四角面を対応付けられません")
        follow_pose(b, [n for n in new if n not in ("Halo_Skirt", "Halo_Petticoat")], full)
        if use_cache: cache.CACHE.put("char.outfit", keys["outfit"], b)

    if run_from <= 2:
        status["hair"] = "miss"
        h = hair.build(b, c["hair"], c["outfit"]); wear_press.press(b)
        hair_name = h.name if h is not None else None
        if use_cache: cache.CACHE.put("char.hair", keys["hair"], (b, hair_name))

    if run_from <= 3:
        status["decor"] = "miss"
        wing.build(b, c["wings"]); crown.build(b, c["crown"])
        if use_cache: cache.CACHE.put("char.decor", keys["decor"], (b, hair_name))

    if run_from <= 4:
        status["shade"] = "miss"
        if shade:
            from ..shade import caster, face_edit, hair_edit, nose
            fs_hit = cache.CACHE.get("char.face_shade", keys["face_shade"]) if use_cache else None
            if fs_hit is not None:
                face_N, face_Nk, face_shadows, caster_part = fs_hit
                b.face.N = face_N
                b.face.Nk = face_Nk
                for m, sh in zip(b.face.mats, face_shadows):
                    m.shadow = sh
                s = b.add(caster_part); b.helpers.append(s.name)
                status["face_shade"] = "hit"
            else:
                e = face_edit(b); e.bake(); s = b.add(caster(b, e)); b.helpers.append(s.name)
                if use_cache:
                    cache.CACHE.put("char.face_shade", keys["face_shade"], (b.face.N, b.face.Nk, [m.shadow for m in b.face.mats], s))
                status["face_shade"] = "miss"
            if c["eyes"]["nose_mark"] != "none":
                try:
                    q = nose.build(b, c["eyes"]["nose_mark"])
                    if q is not None: b.add(q); b.helpers.append(q.name)
                except ValueError as x: b.notes.append(f"鼻の印を付けられないので、印なしで続けます（{x}）")
            if hair_name is not None and hair_name in b.parts:
                h = b.parts[hair_name]
                hs_hit = cache.CACHE.get("char.hair_shade", keys["hair_shade"]) if use_cache else None
                if hs_hit is not None:
                    h.N, h.Nk = hs_hit
                    [setattr(m, "sphere", 0.) for m in h.mats]
                    status["hair_shade"] = "hit"
                else:
                    hair_edit(h, b.landmarks["head_center"] + [0, 0, .02]).bake(); [setattr(m, "sphere", 0.) for m in h.mats]
                    if use_cache:
                        cache.CACHE.put("char.hair_shade", keys["hair_shade"], (h.N, h.Nk))
                    status["hair_shade"] = "miss"
        from ..core.tidy import clean
        clean(b); ridge(b); mouth_profile_ink(b)
        if use_cache: cache.CACHE.put("char.shade", keys["shade"], b)

    if use_cache:
        cache.CACHE.last["character"] = status
    return b
