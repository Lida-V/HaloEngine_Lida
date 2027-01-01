# Copyright (c) 2026 Lida
"""検査の下ごしらえ。UV や材質の切れ目で分かれた点を位置でまとめ、辺と隣の面を作る。"""
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree
from ..core.geom import unit


def groups(n, a, b):
    """つながり (a,b) から塊の番号 (n,)"""
    return connected_components(coo_matrix((np.ones(len(a)), (a, b)), (n, n)), False)[1]


def near_weld(V, tol):
    """tol 以内の点を同じ番号にする（桁の丸めと違い、ます目の境をまたいでも外れない）"""
    p = cKDTree(V).query_pairs(tol, output_type="ndarray")
    return groups(len(V), p[:, 0], p[:, 1]) if len(p) else np.arange(len(V))


class Topo:
    """1部品のつながり。g: 点→位置の番号、T: 位置の番号で書いた三角"""
    def __init__(s, part, tol=1e-5):
        s.part, s.V = part, part.V; T = part.T; V = s.V
        if len(T):
            e = np.linalg.norm(V[T] - V[np.roll(T, 1, 1)], axis=2); m = np.median(e[e > 0]) if (e > 0).any() else 1.; tol = min(tol, .05 * m)
        s.tol = tol; s.g = s._join(near_weld(V, tol) if len(V) else np.zeros(0, int)); s.n = int(s.g.max()) + 1 if len(V) else 0
        s.G = s.g[T]; s.P = np.zeros((s.n, 3)); s.P[s.g] = V
        c = np.cross(V[T[:, 1]] - V[T[:, 0]], V[T[:, 2]] - V[T[:, 0]]); s.area = np.linalg.norm(c, axis=1) / 2; s.N = unit(c); s.C = V[T].mean(1) if len(T) else np.zeros((0, 3))
        L = np.linalg.norm(V[T] - V[np.roll(T, 1, 1)], axis=2).max(1) if len(T) else np.zeros(0)
        s.same = (s.G[:, 0] == s.G[:, 1]) | (s.G[:, 1] == s.G[:, 2]) | (s.G[:, 2] == s.G[:, 0])
        s.zero = s.same | (2 * s.area < 1e-4 * L * L) & (2 * s.area / np.maximum(L, 1e-12) < 1e-6)       # 高さ 0.001mm 未満のつぶれた面
        k = np.sort(s.G, 1); _, i, c = np.unique(k, axis=0, return_inverse=True, return_counts=True); i = i.ravel(); s.dup = (c[i] > 1) & ~s.same
        first = np.full(i.max() + 1 if len(i) else 0, -1); o = np.arange(len(i))[::-1]; first[i[o]] = o; s.extra = s.dup & (first[i] != np.arange(len(i)))   # 同じ3点を使う2枚目以降
        s.ok = ~s.same & ~s.extra; s.twin = first[i] if len(i) else i
        # 辺：つぶれた面と2枚目の面は数えない
        F = np.flatnonzero(s.ok); A = s.G[F]; h = np.stack([A, np.roll(A, -1, 1)], -1).reshape(-1, 2); s.hf = np.repeat(F, 3); lo, hi = h.min(1), h.max(1); s.hdir = h[:, 0] < h[:, 1]
        u, s.he, s.ec = np.unique(lo * (s.n + 1) + hi, return_inverse=True, return_counts=True); s.he = s.he.ravel(); s.E = np.stack([u // (s.n + 1), u % (s.n + 1)], 1).astype(int)
        o = np.argsort(s.he, kind="stable"); st = np.concatenate([[0], np.cumsum(s.ec)])[:-1] if len(u) else np.zeros(0, int); two = np.flatnonzero(s.ec == 2)
        s.pairE = two; s.pair = np.stack([s.hf[o[st[two]]], s.hf[o[st[two] + 1]]], 1) if len(two) else np.zeros((0, 2), int)      # 2面で共有する辺の左右の面
        s.agree = s.hdir[o[st[two]]] != s.hdir[o[st[two] + 1]] if len(two) else np.zeros(0, bool)
        s.comp = groups(s.n, s.E[:, 0], s.E[:, 1]) if s.n else np.zeros(0, int); s.fcomp = s.comp[s.G[:, 0]] if len(T) else np.zeros(0, int)

    def _join(s, g):
        """同じ場所の点のうち、縫い目として本当につながる点だけをまとめる。閉じた唇のように、別の面が触れているだけの所は分ける。
        touch: 触れているだけとみなした場所の数"""
        s.touch = 0; T = s.part.T
        if not len(T): return g
        n = len(g); h = np.sort(np.stack([T, np.roll(T, -1, 1)], -1).reshape(-1, 2), 1); u, c = np.unique(h, axis=0, return_counts=True); rim = np.zeros(n, bool); rim[u[c == 1].ravel()] = True; many = np.bincount(g, minlength=n)[g] > 1; lone = many & ~rim       # 面に囲まれた点は、ほかとつなぐ必要がない
        out = g.copy(); i = np.flatnonzero(lone); out[i] = g.max() + 1 + np.arange(len(i)); s.touch = len(np.unique(g[i]))
        e = np.sort(out[h], 1); e = e[e[:, 0] != e[:, 1]]; u, c = np.unique(e, axis=0, return_counts=True); bad = np.zeros(out.max() + 1, bool); bad[u[c > 2].ravel()] = True; i = np.flatnonzero(bad[out] & many & ~lone)
        if len(i) and s.part.keys:      # 3面以上になる縁は、表情で一緒に動く点どうしだけをつなぐ
            K = np.concatenate([np.asarray(k)[i] for k in s.part.keys.values() if np.abs(np.asarray(k)[i]).max() > 5e-4] or [np.zeros((len(i), 1))], 1); q = near_weld(np.concatenate([K * 1., out[i, None] * 1e3], 1), 2e-4); s.touch += len(np.unique(q)) - len(np.unique(out[i])); out[i] = out.max() + 1 + q
        return np.unique(out, return_inverse=True)[1].ravel()

    group, laid = None, False      # 髪の束の番号・わざと重ねた面の印（mesh.check_mesh が付ける。姿勢と表情の検査も同じ扱いにする）

    quad_edges = property(lambda s: s.E if s._q is None else s._q); _q = None

    def use_faces(s, F):
        """四角面の一覧から、三角に割った斜めの線を含まない辺を作る"""
        Q_arr = _pure_quad_arr(F)
        if Q_arr is not None:
            if not len(Q_arr): s._q = np.zeros((0, 2), int); return
            G = s.g[Q_arr]
            ea = G.ravel()
            eb = np.roll(G, -1, axis=1).ravel()
            keep = ea != eb
            ea, eb = ea[keep], eb[keep]
            if not len(ea): s._q = np.zeros((0, 2), int); return
            lo = np.minimum(ea, eb); hi = np.maximum(ea, eb)
            stride = np.int64(s.n + 1)
            u = np.unique(lo.astype(np.int64) * stride + hi.astype(np.int64))
            s._q = np.stack([u // stride, u % stride], 1).astype(int)
            return
        fl = [np.asarray(f)[np.asarray(f) >= 0] for f in F]
        fl = [f for f in fl if len(f) >= 2]
        if not fl: s._q = np.zeros((0, 2), int); return
        e = np.concatenate([np.stack([s.g[f], s.g[np.roll(f, -1)]], 1) for f in fl]); e = np.unique(np.sort(e, 1), axis=0); s._q = e[e[:, 0] != e[:, 1]]

    all_edges = None      # 服で隠して描かない面も含む辺（whole で入れる）。辺の伸びは、着衣でも素肌と同じ辺で測る

    def whole(s, F): q = s._q; s.use_faces(F); s.all_edges, s._q = s._q, q

    def orient(s):
        """向きのそろったひとつながりの面の番号と、食い違う辺で隣り合う組"""
        a = s.pair[s.agree]; return groups(len(s.G), a[:, 0], a[:, 1]), s.pair[~s.agree]

    def loops(s):
        """開いた縁を、つながった輪ごとに。[辺の番号の列]"""
        e = np.flatnonzero(s.ec == 1)
        if not len(e): return []
        c = groups(s.n, s.E[e, 0], s.E[e, 1])[s.E[e, 0]]; o = np.argsort(c, kind="stable"); return np.split(e[o], np.flatnonzero(np.diff(c[o])) + 1)


def clusters(X, r):
    """近い点どうしをまとめた番号"""
    if len(X) < 2: return np.zeros(len(X), int)
    if len(X) > 20000: q = np.round(X / r).astype(int); X, i = np.unique(q, axis=0, return_inverse=True); return near_weld(X.astype(float), 1.8)[i.ravel()]
    return near_weld(X, r)


def spots(X, r=.004, w=None, faces=None, n=8):
    """問題の点の一覧 → 場所ごとのまとめ（大きい順）。where に入れる形"""
    X = np.asarray(X, float).reshape(-1, 3)
    if not len(X): return []
    c = clusters(X, r); w = np.ones(len(X)) if w is None else np.asarray(w, float); t = np.bincount(c, w); out = []
    for k in np.argsort(-t, kind="stable")[:n]:
        i = np.flatnonzero(c == k); q = X[i]; m = (q.min(0) + q.max(0)) / 2; m = q[np.linalg.norm(q - m, axis=1).argmin()]; d = dict(p=m, size=float(np.linalg.norm(q.max(0) - q.min(0))), count=int(len(i)), amount=float(t[k]))
        if faces is not None: d["faces"] = np.unique(np.asarray(faces)[i])
        out.append(d)
    return out


# ------------------------------------------------------------ 四角面トポロジー計測（制作Wiki TOP 基準）
def _pure_quad_arr(F):
    """純四角面（(nf,4) 全要素>=0）であれば int64 配列を返す。混在・三角・空・非配列は None"""
    if isinstance(F, np.ndarray) and F.ndim == 2 and F.shape[1] == 4:
        arr = np.asarray(F, np.int64)
        if len(arr) > 0 and (arr >= 0).all():
            return arr
    return None


def _norm_polys(F):
    """四角面・混在面の入力 → 各面が有効な頂点番号1次元配列のリスト。あわせて頂点数配列 (m,) を返す"""
    if F is None: return [], np.zeros(0, int)
    if isinstance(F, np.ndarray) and F.ndim == 2:
        if not len(F): return [], np.zeros(0, int)
        arr = F.astype(np.int64)
        if arr.shape[1] == 4 and (arr >= 0).all():
            return [arr[i] for i in range(len(arr))], np.full(len(arr), 4, int)
        polys = [row[row >= 0] for row in arr]
    else:
        polys = [np.asarray(f, np.int64)[np.asarray(f, np.int64) >= 0] for f in F]
    polys = [p for p in polys if len(p) >= 3]
    return polys, np.array([len(p) for p in polys], int)


def _expand_polys(polys):
    """ポリゴン一覧 → (三角 (t,3), 元面番号 (t,))"""
    if not polys: return np.zeros((0, 3), np.int64), np.zeros(0, np.int64)
    T, S = [], []
    for i, f in enumerate(polys):
        for a in range(1, len(f) - 1): T.append((int(f[0]), int(f[a]), int(f[a + 1]))); S.append(i)
    return np.array(T, np.int64).reshape(-1, 3), np.array(S, np.int64)


def _canon_tris(T):
    """向きを保ったまま巡回最小の頂点から始まる正規化三角 (t,3)"""
    if not len(T): return np.zeros((0, 3), np.int64)
    T = np.asarray(T, np.int64); k = np.argmin(T, axis=1); r = np.arange(len(T))
    return np.stack([T[r, k], T[r, (k + 1) % 3], T[r, (k + 2) % 3]], 1)


def _multiset_tri_match_count(T_orig, T_rec):
    """正規化済み三角集合どうしの多重集合一致数を高速に求める（21bit×3パック優先、範囲外は Counter）"""
    if not len(T_orig) or not len(T_rec):
        return 0
    A = _canon_tris(T_orig)
    B = _canon_tris(T_rec)
    lim = 1 << 21
    if int(A.min()) >= 0 and int(B.min()) >= 0 and int(A.max()) < lim and int(B.max()) < lim:
        au = A.astype(np.uint64)
        bu = B.astype(np.uint64)
        ka = (au[:, 0] << np.uint64(42)) | (au[:, 1] << np.uint64(21)) | au[:, 2]
        kb = (bu[:, 0] << np.uint64(42)) | (bu[:, 1] << np.uint64(21)) | bu[:, 2]
        if len(ka) == len(kb) and np.array_equal(ka, kb):
            return int(len(ka))
        sa = np.sort(ka)
        sb = np.sort(kb)
        if len(sa) == len(sb) and np.array_equal(sa, sb):
            return int(len(sa))
        ua, ca = np.unique(sa, return_counts=True)
        ub, cb = np.unique(sb, return_counts=True)
        idx = np.searchsorted(ub, ua)
        valid = idx < len(ub)
        idx_c = np.where(valid, idx, 0)
        hit = valid & (ub[idx_c] == ua)
        return int(np.minimum(ca[hit], cb[idx_c[hit]]).sum())
    from collections import Counter
    c_orig = Counter(map(tuple, A.tolist()))
    c_rec = Counter(map(tuple, B.tolist()))
    return int(sum((c_orig & c_rec).values()))


def poly_edges(polys):
    """面の一覧（点の番号）→ 辺の始まり・終わり・面の番号。面の順に並ぶ"""
    L = np.array([len(f) for f in polys], int); a = np.concatenate([np.asarray(f) for f in polys]) if len(L) else np.zeros(0, int); end = np.cumsum(L); b = np.roll(a, -1); k = L > 0; b[end[k] - 1] = a[(end - L)[k]]
    return a, b, np.repeat(np.arange(len(L), dtype=np.int64), L)


def tri_match(part, quads):
    """元の四角面・混在面 quads を三角展開し、part.T との一致率（向き付き巡回一致・多重集合）を返す"""
    Q_arr = _pure_quad_arr(quads)
    if Q_arr is not None:
        T_rec = np.stack([Q_arr[:, [0, 1, 2]], Q_arr[:, [0, 2, 3]]], axis=1).reshape(-1, 3)
    else:
        polys, _ = _norm_polys(quads); T_rec, _ = _expand_polys(polys)
    T_orig = np.asarray(part.T, np.int64)
    matched = _multiset_tri_match_count(T_orig, T_rec)
    n_orig = len(T_orig); n_rec = len(T_rec)
    missing = n_orig - matched; extra = n_rec - matched
    rate = 100.0 if n_orig == 0 and n_rec == 0 else (100.0 * matched / max(n_orig, n_rec, 1))
    return dict(match_rate=round(rate, 4), matched=int(matched), total_part_tris=int(n_orig), total_restored_tris=int(n_rec), missing=int(missing), extra=int(extra), exact_match=(missing == 0 and extra == 0))


def _main_bone(name):
    """Twist / Bend 補助骨を主骨名へ寄せる（関節境界検出の安定化）"""
    for suf in ("Twist1", "Twist2", "Twist3", "Twist"):
        if suf in name: return name.replace(suf, "")
    if name.startswith("ElbowBend"): return "Forearm" + name[len("ElbowBend"):]
    if name.startswith("KneeBend"): return "LowerLeg" + name[len("KneeBend"):]
    return name


def _poly_weights(part, tp):
    """溶接頂点ごとの主骨重み {骨名: (tp.n,)}（補助骨を主骨へ統合）"""
    W = part.W or {}
    if not W: return {}
    out = {}
    for b, w in W.items():
        mb = _main_bone(b); acc = out.setdefault(mb, np.zeros(tp.n, float))
        np.maximum.at(acc, tp.g, np.asarray(w, float))
    return out


def _edge_keys(E, n):
    lo, hi = np.minimum(E[:, 0], E[:, 1]), np.maximum(E[:, 0], E[:, 1])
    return lo.astype(np.int64) * np.int64(n + 1) + hi.astype(np.int64)


def crease_info(part, tp=None, rig=None, landmarks=None, crease=None):
    """目・口・関節の折れ線（溶接頂点集合）を汎用検出する。
    crease を明示指定（{ラベル: 頂点boolマスク or 溶接点番号一覧 or 辺配列}）したときはそれを優先する。
    戻り値: (dict[ラベル -> set(溶接頂点番号)], dict[溶接頂点番号 -> list(ラベル)])"""
    tp = Topo(part) if tp is None else tp
    groups_map = {}
    if crease is not None:
        for lbl, val in crease.items():
            a = np.asarray(val)
            if a.dtype == bool:
                if len(a) == len(part.V): ids = set(map(int, np.unique(tp.g[a])))
                elif len(a) == tp.n: ids = set(map(int, np.flatnonzero(a)))
                else: ids = set()
            elif a.ndim == 2 and a.shape[1] == 2:
                ids = set(map(int, np.unique(tp.g[a.ravel()] if a.max() >= tp.n else a.ravel())))
            else:
                ids = set(map(int, np.unique(a)))
            if ids: groups_map[lbl] = ids
    else:
        # 1) 目・口の折れ線：材質 kind（socket/oral）の境界、および目口付近の開いた縁・表情キー境界
        kinds = np.array([getattr(m, "kind", "") for m in part.mats])
        used_mats = np.unique(part.mat) if len(part.mat) else np.zeros(0, int)
        def _mat_boundary(target_kinds, label):
            sel = np.isin(part.mat, [i for i in used_mats if kinds[i] in target_kinds])
            if not sel.any() or sel.all(): return
            va = np.unique(tp.g[part.T[sel].ravel()]); vb = np.unique(tp.g[part.T[~sel].ravel()])
            bd = np.intersect1d(va, vb)
            if len(bd): groups_map.setdefault(label, set()).update(map(int, bd))
        if len(part.mats) and len(part.T):
            _mat_boundary(("socket",), "eye")
            _mat_boundary(("oral",), "mouth")
        # 目口付近の開いた縁（眼球用の穴など）
        if landmarks and "eye" in landmarks:
            ec = np.asarray(landmarks["eye"], float); ch = np.asarray(landmarks.get("chin", ec - [0, 0, .08]), float)
            u = max(float(abs(ec[2] - ch[2])), .04); ey = abs(float(ec[1]))
            eye_L = np.array([ec[0], ey, ec[2]]); eye_R = np.array([ec[0], -ey, ec[2]])
            for e in tp.loops():
                pts = np.unique(tp.E[e]); ctr = tp.P[pts].mean(0)
                if min(np.linalg.norm(ctr - eye_L), np.linalg.norm(ctr - eye_R)) < .65 * u:
                    groups_map.setdefault("eye", set()).update(map(int, pts))
        if landmarks and "mouth" in landmarks and "mouth" not in groups_map:
            mc = np.asarray(landmarks["mouth"], float); ec = np.asarray(landmarks.get("eye", mc + [0, 0, .05]), float)
            u = max(float(abs(ec[2] - mc[2])), .025)
            for e in tp.loops():
                pts = np.unique(tp.E[e]); ctr = tp.P[pts].mean(0)
                if np.linalg.norm(ctr - mc) < .9 * u:
                    groups_map.setdefault("mouth", set()).update(map(int, pts))
        # 2) 関節の折れ線：親骨と子骨の主重み0.5境界を跨ぐエッジ列（四辺辺優先）
        Wm = _poly_weights(part, tp)
        if Wm:
            joint_pairs = [
                ("UpperArm.L", "Forearm.L", "elbow.L"), ("UpperArm.R", "Forearm.R", "elbow.R"),
                ("Forearm.L", "Hand.L", "wrist.L"), ("Forearm.R", "Hand.R", "wrist.R"),
                ("Shoulder.L", "UpperArm.L", "shoulder.L"), ("Shoulder.R", "UpperArm.R", "shoulder.R"),
                ("UpperLeg.L", "LowerLeg.L", "knee.L"), ("UpperLeg.R", "LowerLeg.R", "knee.R"),
                ("LowerLeg.L", "Foot.L", "ankle.L"), ("LowerLeg.R", "Foot.R", "ankle.R"),
                ("Pelvis", "UpperLeg.L", "hip.L"), ("Pelvis", "UpperLeg.R", "hip.R"),
                ("UpperChest", "Neck", "neck"), ("Neck", "Head", "head_base"),
            ]
            # 辺は四角面が登録されていればその非対角辺を使う
            E = tp.quad_edges
            if len(E):
                names = sorted(Wm); matW = np.stack([Wm[k] for k in names], 1)
                idx = {k: i for i, k in enumerate(names)}
                for b0, b1, lbl in joint_pairs:
                    if b0 not in idx or b1 not in idx: continue
                    w0, w1 = matW[:, idx[b0]], matW[:, idx[b1]]
                    s = w0 + w1
                    d0, d1 = w0[E[:, 0]] - w1[E[:, 0]], w0[E[:, 1]] - w1[E[:, 1]]
                    cross = (d0 * d1 <= 0) & ((d0 != 0) | (d1 != 0)) & (s[E[:, 0]] > .45) & (s[E[:, 1]] > .45)
                    # 片端だけがほぼ100%その2骨に支配される真の関節境界
                    if cross.any():
                        pts = np.unique(E[cross].ravel())
                        groups_map.setdefault(lbl, set()).update(map(int, pts))
    v_labels = {}
    for lbl, ids in groups_map.items():
        for vid in ids: v_labels.setdefault(vid, []).append(lbl)
    return groups_map, v_labels


def default_regions(part, polys=None, tp=None, rig=None, landmarks=None):
    """骨重み・目印・材質から変形域ごとの面マスク dict[領域名 -> bool(len(polys))] を汎用生成する"""
    tp = Topo(part) if tp is None else tp
    qsrc = getattr(part, "quads", None) if polys is None else polys
    Q_arr = _pure_quad_arr(qsrc)
    if Q_arr is not None:
        nf = len(Q_arr)
        Q_g = tp.g[Q_arr]
        pC = tp.P[Q_g].mean(axis=1)
        def _pw(b):
            w = Wm.get(b)
            if w is None: return np.zeros(nf, float)
            return w[Q_g].max(axis=1)
        def _pw_any(prefixes):
            keys = [k for k in Wm if any(k == p or k.startswith(p) for p in prefixes)]
            if not keys: return np.zeros(nf, float)
            arr = np.maximum.reduce([Wm[k] for k in keys])
            return arr[Q_g].max(axis=1)
    else:
        polys_list = _norm_polys(qsrc)[0] if polys is None else polys
        nf = len(polys_list)
        if not nf: return {}
        # ポリゴン重心・構成溶接頂点
        pG = [tp.g[f] for f in polys_list]
        pC = np.array([tp.P[g].mean(0) for g in pG])
        # ポリゴン単位の骨重み最大値
        def _pw(b):
            w = Wm.get(b)
            if w is None: return np.zeros(nf, float)
            return np.array([w[g].max() for g in pG], float)
        def _pw_any(prefixes):
            keys = [k for k in Wm if any(k == p or k.startswith(p) for p in prefixes)]
            if not keys: return np.zeros(nf, float)
            arr = np.maximum.reduce([Wm[k] for k in keys])
            return np.array([arr[g].max() for g in pG], float)
    Wm = _poly_weights(part, tp)
    out = {}
    # 1) 顔・目・口（landmarks や表情キーから）
    if landmarks and "eye" in landmarks and "chin" in landmarks:
        ec = np.asarray(landmarks["eye"], float); ch = np.asarray(landmarks["chin"], float)
        u = max(float(abs(ec[2] - ch[2])), .04); ey = abs(float(ec[1]))
        eye_L = np.array([ec[0], ey, ec[2]]); eye_R = np.array([ec[0], -ey, ec[2]])
        d_eye = np.minimum(np.linalg.norm(pC - eye_L, axis=1), np.linalg.norm(pC - eye_R, axis=1))
        m_eye = d_eye < .48 * u
        if "Head" in Wm: m_eye &= _pw("Head") > .3
        if m_eye.any(): out["eye"] = m_eye
        if "mouth" in landmarks:
            mc = np.asarray(landmarks["mouth"], float)
            m_mouth = np.linalg.norm(pC - mc, axis=1) < .45 * u
            if "Head" in Wm: m_mouth &= _pw("Head") > .3
            if m_mouth.any(): out["mouth"] = m_mouth
        if "head_center" in landmarks:
            hc = np.asarray(landmarks["head_center"], float)
            m_face = (pC[:, 0] > hc[0] + .15 * u) & (pC[:, 2] > ch[2] - .15 * u) & (pC[:, 2] < ec[2] + .85 * u)
            if "Head" in Wm: m_face &= _pw("Head") > .5
            if m_face.any(): out["face"] = m_face
    # 2) 首・胴・関節まわり（重みの混合域）
    if Wm:
        m = _pw("Neck") > .2
        if m.any(): out["neck"] = m
        m = (_pw_any(("Shoulder.",)) > .15) & (_pw_any(("UpperArm.", "UpperChest", "Chest")) > .15)
        if m.any(): out["shoulder"] = m
        m = (_pw_any(("UpperArm.",)) > .12) & (_pw_any(("Forearm.",)) > .12)
        if m.any(): out["elbow"] = m
        m = (_pw_any(("Forearm.",)) > .12) & (_pw_any(("Hand.",)) > .12)
        if m.any(): out["wrist"] = m
        m = (_pw("Pelvis") > .12) & (_pw_any(("UpperLeg.",)) > .12)
        if m.any(): out["hip"] = m
        m = (_pw_any(("UpperLeg.",)) > .12) & (_pw_any(("LowerLeg.",)) > .12)
        if m.any(): out["knee"] = m
        m = (_pw_any(("LowerLeg.",)) > .12) & (_pw_any(("Foot.",)) > .12)
        if m.any(): out["ankle"] = m
        m = _pw_any(("Pelvis", "Spine", "Chest", "UpperChest")) > .5
        if m.any(): out["torso"] = m
        m = _pw_any(("Hand.", "Thumb", "Index", "Middle", "Ring", "Little")) > .5
        if m.any(): out["hand"] = m
    out["all"] = np.ones(nf, bool)
    return out


def _as_face_mask(mask, polys, tp):
    """頂点マスク/溶接点マスク/面マスクを面boolマスクへ変換する"""
    m = np.asarray(mask, bool)
    if len(m) == len(polys): return m
    if isinstance(polys, np.ndarray) and polys.ndim == 2:
        if len(m) == tp.n: return m[tp.g[polys]].any(axis=1)
        if len(m) == len(tp.V): return m[polys].any(axis=1)
    else:
        if len(m) == tp.n: return np.array([m[tp.g[f]].any() for f in polys], bool)
        if len(m) == len(tp.V): return np.array([m[f].any() for f in polys], bool)
    raise ValueError(f"region マスクの長さ {len(m)} が面数 {len(polys)} / 頂点数 {len(tp.V)} / 溶接点数 {tp.n} のどれとも一致しません")


def analyze_quads(part, quads=None, regions=None, rig=None, landmarks=None, area_limit=2.0, crease=None, topo=None):
    """四角面トポロジーを自動計測する（制作Wiki TOP 基準対応）。
    計測内容:
      - 元の三角への復元一致率（%）
      - 全体・領域別の四角面率（≥90%）
      - 極（辺が4本以外の内部点）の総数・次数内訳・目口／関節の折れ線上の極（=0）
      - ポリゴン隣接面積比 > area_limit の全箇所一覧（対角線を除く共有辺で計測）
      - 四角でない面（三角・五角以上）の箇所一覧"""
    qsrc = getattr(part, "quads", None) if quads is None else quads
    if qsrc is None: qsrc = getattr(part, "faces", None)
    if qsrc is None:
        return dict(part=part.name, has_quads=False, total_faces=0, quad_count=0, tri_count=0, ngon_count=0, quad_ratio=None,
                    tri_restore=None, regions={}, min_region_quad_ratio=None, deform_regions_pass=None,
                    poles=None, area_ratio=None, non_quad_faces=[])
    tp = Topo(part) if topo is None else topo
    Q_arr = _pure_quad_arr(qsrc)
    if Q_arr is not None:
        nf = len(Q_arr)
        lens = np.full(nf, 4, int)
        is_quad = np.ones(nf, bool); is_tri = np.zeros(nf, bool); is_ngon = np.zeros(nf, bool)
        nq, nt, nn = nf, 0, 0
        polys_ref = Q_arr
    else:
        polys_ref, lens = _norm_polys(qsrc); nf = len(polys_ref)
        if not nf:
            return dict(part=part.name, has_quads=False, total_faces=0, quad_count=0, tri_count=0, ngon_count=0, quad_ratio=None,
                        tri_restore=tri_match(part, qsrc), regions={}, min_region_quad_ratio=None, deform_regions_pass=None,
                        poles=None, area_ratio=None, non_quad_faces=[])
        is_quad = lens == 4; is_tri = lens == 3; is_ngon = lens > 4
        nq, nt, nn = int(is_quad.sum()), int(is_tri.sum()), int(is_ngon.sum())
    restore = tri_match(part, Q_arr if Q_arr is not None else qsrc)
    # 領域別四角面率
    if regions is None: reg_masks = default_regions(part, polys_ref, tp, rig, landmarks)
    else: reg_masks = {k: _as_face_mask(v, polys_ref, tp) for k, v in regions.items()}
    reg_stats = {}
    for rn, mask in reg_masks.items():
        cnt = int(mask.sum())
        if not cnt: continue
        qc = int((is_quad & mask).sum()); tc = int((is_tri & mask).sum()); nc = int((is_ngon & mask).sum())
        qr = 100.0 * qc / cnt
        reg_stats[rn] = dict(total=cnt, quads=qc, tris=tc, ngons=nc, quad_ratio=round(qr, 2), pass_90=(qr >= 90.0))
    deform_keys = [k for k in reg_stats if k != "all"]
    min_reg = min((reg_stats[k]["quad_ratio"] for k in deform_keys), default=(reg_stats["all"]["quad_ratio"] if "all" in reg_stats else None))
    deform_pass = (min_reg is not None and min_reg >= 90.0)
    # ポリゴン辺（対角線を除く）→ 極と隣接面積比を厳密に計算
    if Q_arr is not None:
        Q_g = tp.g[Q_arr]
        ea = Q_g.ravel()
        eb = np.roll(Q_g, -1, axis=1).ravel()
        ef = np.repeat(np.arange(nf, dtype=np.int64), 4)
    else:
        ea, eb, ef = poly_edges(polys_ref); ea, eb = tp.g[ea], tp.g[eb]
    keep_e = ea != eb; ea, eb, ef = ea[keep_e], eb[keep_e], ef[keep_e]
    lo, hi = np.minimum(ea, eb), np.maximum(ea, eb)
    keys = lo.astype(np.int64) * np.int64(tp.n + 1) + hi.astype(np.int64)
    u, inv, ec = np.unique(keys, return_inverse=True, return_counts=True); inv = inv.ravel()
    E_q = np.stack([u // np.int64(tp.n + 1), u % np.int64(tp.n + 1)], 1).astype(int)
    # 極（内部頂点 valence != 4）
    val = np.bincount(E_q.ravel(), minlength=tp.n)
    rim = np.zeros(tp.n, bool); rim[E_q[ec == 1].ravel()] = True
    pole_ids = np.flatnonzero((val > 0) & (val != 4) & ~rim)
    rim_non3 = np.flatnonzero((val > 0) & (val != 3) & rim)
    val_tab = {}
    for a, b in zip(*np.unique(val[pole_ids], return_counts=True)): val_tab[int(a)] = int(b)
    _, v_labels = crease_info(part, tp, rig, landmarks, crease)
    all_poles = []; on_crease = []
    for vid in pole_ids:
        iv = int(vid); lbs = v_labels.get(iv, [])
        rec = dict(vid=iv, p=tp.P[iv].tolist(), valence=int(val[iv]), crease=lbs)
        all_poles.append(rec)
        if lbs: on_crease.append(rec)
    # ポリゴン面積と隣接面積比（共有辺ごと、対角線は除外）
    if Q_arr is not None:
        P_all = tp.V[Q_arr]
        ctrs = P_all.mean(axis=1)
        p0 = P_all[:, 0]
        areas = (
            0.5 * np.linalg.norm(np.cross(P_all[:, 1] - p0, P_all[:, 2] - p0), axis=1)
            + 0.5 * np.linalg.norm(np.cross(P_all[:, 2] - p0, P_all[:, 3] - p0), axis=1)
        )
    else:
        areas = np.zeros(nf, float); ctrs = np.zeros((nf, 3), float)
        for n_ in np.unique(lens):      # 角の数が同じ面をまとめて計算する
            i_ = np.flatnonzero(lens == n_); P = tp.V[np.stack([polys_ref[i] for i in i_])]; ctrs[i_] = P.mean(1)
            for k in range(1, n_ - 1): areas[i_] += 0.5 * np.linalg.norm(np.cross(P[:, k] - P[:, 0], P[:, k + 1] - P[:, 0]), axis=1)
    # ポリゴン所属領域ラベル（最初の該当変形域）
    def _face_region(fi):
        for rn in deform_keys:
            if reg_masks[rn][fi]: return rn
        return "all"
    o = np.argsort(inv, kind="stable"); st = np.concatenate([[0], np.cumsum(ec)])[:-1] if len(u) else np.zeros(0, int)
    two = np.flatnonzero(ec == 2)
    spots_over = []; max_ratio = 1.0; total_pairs = 0
    if len(two):
        fa = ef[o[st[two]]]; fb = ef[o[st[two] + 1]]; ok = fa != fb; two, fa, fb = two[ok], fa[ok], fb[ok]
        aa, ab = areas[fa], areas[fb]; valid = (aa > 1e-14) | (ab > 1e-14)
        total_pairs = int(valid.sum())
        if valid.any():
            r = np.maximum(aa[valid], ab[valid]) / np.maximum(np.minimum(aa[valid], ab[valid]), 1e-14)
            max_ratio = float(r.max())
            vi = np.flatnonzero(valid); over = vi[r > area_limit]
            if len(over):
                rv = r[r > area_limit]; ord_ = np.argsort(-rv, kind="stable")
                mid_pts = tp.P[E_q[two[over]]].mean(1)
                for idx_ in ord_:
                    j = int(over[idx_]); f0, f1 = int(fa[j]), int(fb[j])
                    spots_over.append(dict(a=f0, b=f1, ratio=round(float(rv[idx_]), 3),
                                           area_a_mm2=round(float(areas[f0]) * 1e6, 4),
                                           area_b_mm2=round(float(areas[f1]) * 1e6, 4),
                                           p=mid_pts[idx_].tolist(),
                                           region=_face_region(f0)))
    over_pts = np.array([s["p"] for s in spots_over], float).reshape(-1, 3)
    over_w = np.array([np.log2(max(s["ratio"], 1.0)) for s in spots_over], float)
    clustered = [dict(p=s["p"].tolist(), size=s["size"], count=s["count"], amount=round(s["amount"], 3))
                 for s in spots(over_pts, .006, over_w, n=12)] if len(over_pts) else []
    over_by_region = {}
    for s in spots_over: over_by_region[s["region"]] = over_by_region.get(s["region"], 0) + 1
    non_quad = [dict(face=int(fi), sides=int(lens[fi]), p=ctrs[fi].tolist(), region=_face_region(int(fi)))
                for fi in np.flatnonzero(~is_quad)]
    return dict(
        part=part.name,
        has_quads=True,
        total_faces=nf,
        quad_count=nq,
        tri_count=nt,
        ngon_count=nn,
        quad_ratio=round(100.0 * nq / nf, 2),
        tri_restore=restore,
        regions=reg_stats,
        min_region_quad_ratio=min_reg,
        deform_regions_pass=deform_pass,
        poles=dict(total=len(all_poles), valence=val_tab, on_crease_count=len(on_crease),
                   on_crease=on_crease, all=all_poles, crease_pass=(len(on_crease) == 0),
                   rim_non3_count=int(len(rim_non3))),
        area_ratio=dict(limit=float(area_limit), total_adj_pairs=total_pairs,
                        over_count=len(spots_over),
                        over_pct=round(100.0 * len(spots_over) / max(total_pairs, 1), 3),
                        max_ratio=round(max_ratio, 3),
                        by_region=over_by_region,
                        spots_over=spots_over,
                        clustered=clustered),
        non_quad_faces=non_quad,
    )
