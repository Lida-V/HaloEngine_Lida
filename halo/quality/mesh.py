# Copyright (c) 2026 Lida
"""動かす前の網目の検査。番号は docs/品質基準書_顔と素体.md に合わせる（X は基準書に無い追加の試験）。"""
import numpy as np
from scipy.spatial import cKDTree
from ..core.geom import Tree, unit
from ..core.roles import overlay
from concurrent.futures import ThreadPoolExecutor
from .cross import crossing, visible, sphere
from .topo import groups, spots, Topo, analyze_quads, poly_edges
from .limits import merge
OK, NG, EYE, NA = "合格", "不合格", "目で確認", "対象外"


def item(id, stage, name, result, value=None, unit_="", limit="", where=(), cause="", limits="", **kw):
    return dict(id=id, stage=stage, name=name, result=result, value=value, unit=unit_, limit=limit, where=list(where), cause=cause, limits=limits, **kw)


M, Q = "最低条件", "品質条件"


def tag(sp, part): return [dict(x, part=part) for x in sp]
def top(sp, n=12): return sorted(sp, key=lambda x: -x["amount"])[:n]


def duplicates(tp):
    """位置も UV も材質も同じなのに分かれている点と、同じ3点を使う面"""
    out = []
    for n, t in tp.items():
        p = t.part; k = [t.g]; m = np.full(len(t.V), -1); m[p.T.ravel()] = np.repeat(p.mat, 3); used = m >= 0; k.append(m)
        for a in (p.uv, p.col): k += [] if a is None else list(np.round(np.asarray(a)[:, :3] * 1e5).astype(int).T)
        k = np.stack(k, 1); o = np.flatnonzero(used); _, i, c = np.unique(k[o], axis=0, return_inverse=True, return_counts=True); i = i.ravel(); bad = o[c[i] > 1]
        # 縫い目として意図して分けた点（法線を分ける印 weld が別の番号）は別に数える
        w = p.weld; split = np.zeros(len(t.V), bool)
        if getattr(p, "N", None) is not None and len(bad): N = np.round(np.asarray(p.N)[bad], 3); u = np.unique(np.concatenate([t.g[bad, None], N], 1), axis=0); split[bad] = (np.bincount(u[:, 0].astype(int), minlength=t.n) > 1)[t.g[bad]]       # 法線が違う点は、角を立てるために分けた物
        if w is not None and len(bad):
            q = np.stack([t.g[bad], w[bad]], 1); u = np.unique(q, axis=0); many = np.bincount(u[:, 0], minlength=t.n) > 1; split[bad] |= many[t.g[bad]]
        out.append((n, t, bad[~split[bad]], bad[split[bad]], np.flatnonzero(~used)))
    return out


def check_points(tp):
    d = duplicates(tp); wp = [s for n, t, b, _, _ in d for s in tag(spots(t.V[b], .003), n)]; nb = sum(len(np.unique(t.g[b])) for _, t, b, _, _ in d); ns = sum(len(b) for _, _, _, b, _ in d); nu = sum(len(u) for *_, u in d)
    out = [item("M01a", M, "余分に重なった点", OK if not nb else NG, nb, "か所", "0", top(wp), "" if not nb else "同じ場所・同じUV・同じ材質の点が分かれている。書き出しや部品の結合のあとに、つないでいない", "UV・色・材質・法線（Part.N がある場合）の切れ目で分かれた点は数えない。Part.N が無い部品は、角を立てるために分けた点かどうかは分からない", split_on_purpose=ns, unused_points=nu)]
    z = {n: np.flatnonzero(t.zero) for n, t in tp.items()}; c = sum(map(len, z.values())); out.append(item("M01b", M, "面積0の面", OK if not c else NG, c, "面", "0", top([s for n, i in z.items() for s in tag(spots(tp[n].C[i], .003, faces=i), n)]), "" if not c else "同じ点を2回使う面、または高さ0.001mm未満につぶれた面"))
    s1, s2, w = 0, 0, []
    for n, t in tp.items():
        e = np.flatnonzero(t.extra & ~t.zero); same = (t.N[e] * t.N[t.twin[e]]).sum(1) > 0; s1 += int(same.sum()); s2 += int((~same).sum()); w += tag(spots(t.C[e], .003, faces=e), n)
    out.append(item("X01", M, "同じ所に重なった面", NG if s1 else EYE if s2 else OK, s1 + s2, "面", "0", top(w), "" if not s1 + s2 else "同じ3点の面が2枚ある" + ("（表裏の1組は、両面用に足した物か確かめる）" if s2 else ""), same_side=s1, opposite_side=s2)); return out


def flipped(tp, tree):
    """裏返った面。隣と向きが食い違う小さい方と、裏だけが外から見える塊"""
    res = {}
    for n, t in tp.items():
        if not len(t.G): res[n] = np.zeros(0, int); continue
        c, bad = t.orient(); ar = np.bincount(c, t.area, c.max() + 1); m = np.zeros(len(t.G), bool); D = sphere(26); f = np.flatnonzero(t.ok & ~t.zero)
        # 塊ごとに最大300面（束の多い髪は60面）を抜き出して、表と裏のどちらから外へ抜けるかを見る
        o = f[np.argsort(c[f], kind="stable")]; most = 60 if strands(t.part) else 300; k = np.concatenate([np.unique(np.linspace(0, len(q) - 1, min(len(q), most)).astype(int)) + b for q, b in zip(*(lambda s: (s, np.cumsum([0] + [len(x) for x in s])[:-1]))(np.split(o, np.flatnonzero(np.diff(c[o])) + 1)))]) if len(o) else np.zeros(0, int); i = o[k]
        if len(i):
            fr = []
            for sg in (1, -1):
                O = t.C[i] + t.N[i] * sg * 2e-4; h, _ = tree.ray(np.broadcast_to(O[:, None], (len(i), 26, 3)), np.broadcast_to(D, (len(i), 26, 3)), 10.); w = (D @ t.N[i].T).T * sg > .1; fr.append(((~np.isfinite(h) | (h > 9.9)) & w).sum(1) / w.sum(1))
            K = c.max() + 1; a = t.area[i] + 1e-15; A = np.bincount(c[i], a, K); A[A == 0] = 1; front, back = (np.bincount(c[i], a * x, K) / A for x in fr); m |= ((front < .02) & (back > .12) & (back > 6 * front))[c]
        # 食い違う辺で隣り合う組は、面積の小さい側を裏返りとする（すでに塊で決まった分は除く）
        for a, b in np.unique(c[bad], axis=0) if len(bad) else []:
            if a != b and m[c == a].any() == m[c == b].any(): m[c == (a if ar[a] < ar[b] else b)] = True
        res[n] = np.flatnonzero(m & t.ok)
        t.twist = int(sum(c[bad[:, 0]] == c[bad[:, 1]])) if len(bad) else 0
    return res


def check_flip(tp, tree):
    r = flipped(tp, tree); c = sum(map(len, r.values())); tw = sum(getattr(t, "twist", 0) for t in tp.values())
    return item("M01c", M, "裏返った面", OK if not c + tw else NG, c + tw, "面", "0", top([s for n, i in r.items() for s in tag(spots(tp[n].C[i], .006, tp[n].area[i], i), n)]), "" if not c + tw else "隣の面と表裏が逆、または外から裏だけが見える塊がある", "お椀のように表も裏も外から見える開いた1枚は、全体が逆でも見分けられない（色分けの図で見る）", twisted_edges=tw)


def check_edges(tp, openings):
    """M02 と M03。openings: 意図した縁の一覧 [{"part": 部品, "p": 縁の中心 m（休止）, "r": 中心からいちばん遠い点までの距離 m, "why": 理由}]
    1件は縁1つだけに当たる。大きさも比べるので、同じ場所に後からあいた小さい穴は隠さない。当たる縁の無くなった件は unused に返す"""
    w2, c2 = [], 0
    for n, t in tp.items():
        e = np.flatnonzero(t.ec > 2); c2 += len(e); X = t.P[t.E[e]].mean(1) if len(e) else np.zeros((0, 3)); w2 += tag(spots(X, .004), n)
    out = [item("M02", M, "3面以上が共有する辺", OK if not c2 else NG, c2, "辺", "0", top(w2), "" if not c2 else "面が枝分かれしている。内側に残った面か、別の部品との結合の誤り")]
    small, big, known, left = [], [], [], list(openings or [])
    for n, t in tp.items():
        size = np.linalg.norm(t.V.max(0) - t.V.min(0)) if len(t.V) else 1
        for e in t.loops():
            X = t.P[np.unique(t.E[e])]; L = float(np.linalg.norm(t.P[t.E[e, 0]] - t.P[t.E[e, 1]], axis=1).sum()); m = (X.min(0) + X.max(0)) / 2; d = dict(p=m, size=float(np.linalg.norm(X.max(0) - X.min(0))), count=len(e), amount=L, part=n, edges=t.E[e], length_mm=round(L * 1000, 2))
            hit = next((q for q in left if q["part"] == n and str(q.get("why", "")).strip() and .7 * q["r"] <= np.linalg.norm(X - np.asarray(q["p"], float), axis=1).max() <= 1.1 * q["r"]), None)
            if hit: left.remove(hit); known.append(dict(d, why=hit["why"]))
            elif (len(e) <= 12 and L < .12 * size) or len(e) <= 4 or L < .02 * size: small.append(d)
            else: big.append(d)
    c = len(small) + len(big); out.append(item("M03", M, "開いた縁", NG if small else EYE if big else OK, c, "か所", "意図した所だけ", top(small) + top(big), ("" if not c else (f"小さい穴 {len(small)} か所（面が抜けた所）。" if small else "") + (f"大きい縁 {len(big)} か所。首・袖口・1枚布のように意図した縁なら、場所と理由を openings に書く" if big else "")) + (f"一覧の {len(left)} 件は、当たる縁が無い（{'・'.join(dict.fromkeys(q['part'] for q in left))}）。形が変わったので見直す" if left else ""), "意図した縁かどうかは形だけでは決められない", holes=len(small), wide=len(big), known=[dict(part=k["part"], p=k["p"], why=k["why"]) for k in known], unused=[dict(part=q["part"], p=list(q["p"]), why=q.get("why", "")) for q in left])); return out


def check_quads(tp, faces, rig=None, landmarks=None, area_limit=2.):
    """Q01・Q03。四角面の一覧がある部品だけ。faces: {部品: 面の一覧（点の番号）}"""
    if not faces: return [item("Q01", Q, "四角面の割合", NA, None, cause="四角面の情報が無い。三角に分けた後の網目からは決めない"), item("Q03", Q, "極（辺が4本以外の点）", NA, None, cause="四角面の情報が無い")]
    nq = nt = 0; w, tab = [], {}; per_part = {}; crease_poles = []
    for n, F in faces.items():
        t = tp[n]; F = [np.asarray(f) for f in F]; F = [f[f >= 0] for f in F]; L = np.array([len(f) for f in F]); nq += int((L == 4).sum()); nt += len(L)
        if len(F):
            res = analyze_quads(t.part, quads=F, rig=rig, landmarks=landmarks, area_limit=area_limit, topo=t)
            per_part[n] = dict(quad_ratio=res["quad_ratio"], tri_restore=res["tri_restore"],
                               regions=res["regions"], min_region_quad_ratio=res["min_region_quad_ratio"],
                               crease_poles=res["poles"]["on_crease_count"],
                               area_over=res["area_ratio"]["over_count"],
                               max_area_ratio=res["area_ratio"]["max_ratio"])
            for p_ in res["poles"]["on_crease"]: crease_poles.append(dict(part=n, **p_))
            e = np.stack([t.g[x] for x in poly_edges([f for f in F if len(f) >= 2])[:2]], 1)
            e = np.sort(e, 1); e = e[e[:, 0] != e[:, 1]]; u, c = np.unique(e, axis=0, return_counts=True); v = np.bincount(u.ravel(), minlength=t.n); rim = np.zeros(t.n, bool); rim[u[c == 1].ravel()] = True; k = np.flatnonzero((v > 0) & (v != 4) & ~rim)
            for a, b in zip(*np.unique(v[k], return_counts=True)): tab[int(a)] = tab.get(int(a), 0) + int(b)
            w += [dict(p=t.P[i], size=.004, count=1, amount=float(abs(v[i] - 4)), part=n, valence=int(v[i])) for i in k]
    r = nq / max(nt, 1); return [item("Q01", Q, "四角面の割合", EYE, round(r * 100, 1), "%", "大半", cause="流れが形と動きに合うかは網目の図で見る", per_part=per_part), item("Q03", Q, "極（辺が4本以外の点）", EYE, len(w), "点", "口角・まぶた・肘膝の折れ目を外す", sorted(w, key=lambda x: -x["amount"])[:12], "場所の良し悪しは図で見る", valence=tab, poles=[dict(part=x["part"], p=x["p"], valence=x["valence"]) for x in w], crease_poles=crease_poles, crease_poles_count=len(crease_poles))]


def _get_quads(part):
    """Part.quads を一次参照し、無いときだけ旧互換の Part.faces を参照する"""
    q = getattr(part, "quads", None)
    return q if q is not None else getattr(part, "faces", None)


def check_top(tp, faces=None, rig=None, landmarks=None, area_limit=2.):
    """制作Wiki TOP 基準の詳細計測。戻り値 (dict[部品名 -> analyze_quads結果], item一覧)"""
    F = {} if faces is None else faces
    details = {}
    for n, t in tp.items():
        q = F[n] if n in F else _get_quads(t.part)
        if q is not None: details[n] = analyze_quads(t.part, quads=q, rig=rig, landmarks=landmarks, area_limit=area_limit, topo=t)
    if not details:
        return {}, [item("TOP", Q, "面の流れ（領域別・復元・折れ線極・面積比）", NA, None, cause="四角面の情報を持つ部品が無い")]
    min_restore = min(d["tri_restore"]["match_rate"] for d in details.values())
    min_reg = min((d["min_region_quad_ratio"] for d in details.values() if d["min_region_quad_ratio"] is not None), default=None)
    tot_crease = sum(d["poles"]["on_crease_count"] for d in details.values())
    tot_over = sum(d["area_ratio"]["over_count"] for d in details.values())
    w_over = [dict(p=np.asarray(s["p"]), size=.006, count=s["count"], amount=s["amount"], part=n)
              for n, d in details.items() for s in d["area_ratio"]["clustered"]]
    w_pole = [dict(p=np.asarray(s["p"]), size=.004, count=1, amount=float(abs(s["valence"] - 4)), part=n, crease=s["crease"], valence=s["valence"])
              for n, d in details.items() for s in d["poles"]["on_crease"]]
    items = [
        item("TOP1", Q, "元の三角への復元一致", OK if min_restore == 100.0 else NG, min_restore, "%", "100%"),
        item("TOP2", Q, "領域別四角面率（最小）", NA if min_reg is None else (OK if min_reg >= 90.0 else NG), min_reg, "%", "90%以上"),
        item("TOP3", Q, "目口・関節の折れ線上の極", OK if tot_crease == 0 else NG, tot_crease, "点", "0", top(w_pole)),
        item("TOP4", Q, f"隣接面積比 {area_limit:g} 超の箇所", OK if tot_over == 0 else EYE, tot_over, "組", "全箇所を確認", top(w_over)),
    ]
    return details, items


def check_size(tp, limit=2.):
    """Q04。隣の面との面積の比。四角を2つに割った組は、長い辺を共有するので数えない"""
    n0 = n1 = 0; w = []
    for n, t in tp.items():
        if not len(t.pair): continue
        a, b = t.area[t.pair[:, 0]], t.area[t.pair[:, 1]]; r = np.maximum(a, b) / np.maximum(np.minimum(a, b), 1e-14); k = ~t.zero[t.pair].any(1); n0 += int(k.sum()); i = np.flatnonzero(k & (r > limit)); n1 += len(i); j = i[r[i] > 2 * limit]; X = t.P[t.E[t.pairE[j]]].mean(1) if len(j) else np.zeros((0, 3)); w += tag(spots(X, .004, np.log2(np.maximum(r[j], 1)), t.pair[j, 0]), n)
    return item("Q04", Q, "面の大きさの急な変化", EYE, round(100 * n1 / max(n0, 1), 1), "%の辺", f"隣との面積比 {limit:g} 倍以内が目安", top(w), "" if not n1 else f"比が {limit:g} 倍を超える隣どうし。図は {2 * limit:g} 倍を超える所", "三角で測るので、細長い四角や扇形の端も数に入る")


def check_sides(tp, height, limit=1e-4, on=True):
    """M04。y の符号を替えた形との差。部品名の終わりが .L / .R の組と、1部品の左右。on: 左右対称に作る部品名（True は全部）"""
    miss = tot = 0; dmax = 0.; w = []; done = set(); smax = {}
    for n, t in tp.items():
        if n in done or not len(t.G) or (on is not True and n not in on): continue
        m = n[:-2] + (".R" if n.endswith(".L") else ".L") if n.endswith((".L", ".R")) else n
        if m not in tp: miss += t.n; tot += t.n; w.append(dict(p=t.V.mean(0), size=.02, count=t.n, amount=1., part=n)); continue
        if m == n and abs(t.V[:, 1].max() + t.V[:, 1].min()) > .2 * np.ptp(t.V[:, 1]): continue           # 片側だけの飾り
        done |= {n, m}; o = tp[m]; A = np.unique(t.g[t.part.T]); X = t.P[A] * [1, -1, 1]; d, _ = cKDTree(o.P[np.unique(o.g[o.part.T])]).query(X); e = np.median(np.linalg.norm(t.P[t.E[:, 0]] - t.P[t.E[:, 1]], axis=1)); f = np.linalg.norm(Tree(o.V, o.part.T).near(X)[0] - X, axis=1)
        k = d > max(limit * height, .3 * e); miss += int(k.sum()); tot += len(A); dmax = max(dmax, float(f.max())); smax[n] = round(float(f.max()) * 1000, 3); b = np.flatnonzero(f > limit * height); w += tag(spots(t.P[A[b]], .008, f[b]), n)
    if not tot: return item("M04", M, "左右の対応", NA, None, cause="左右対称に作る部品が指定されていない")
    lim = limit * height * 1000; good = miss == 0 and dmax * 1000 <= lim
    return item("M04", M, "左右の対応", OK if good else EYE, round(dmax * 1000, 3), "mm（面までの差の最大）", f"対称に作る部分は {lim:.2f}mm 以下、対応のない点 0", top(w), "" if good else "左右で形か網目が違う。意図した左右差か、直し漏れかを図で見る", "左右対称に作る約束の部品かどうかは数値で決められない。約束した部品は symmetric に名前を書くと合否を付ける", unmatched=miss, points=tot, per_part=smax)


def raster_uv(U, size):
    """UV の三角を、画素の中心で塗る。戻り値 (画素の番号, 三角の番号)"""
    U = np.asarray(U, np.float32); P = U * np.float32(size) - np.float32(.5)
    lo = np.ceil(P.min(1)).astype(np.int32); hi = np.floor(P.max(1)).astype(np.int32)
    w = np.maximum(hi - lo + 1, 0); n = w[:, 0].astype(np.int64) * w[:, 1].astype(np.int64)
    k = np.flatnonzero(n)
    if not len(k): return np.zeros(0, np.int32), np.zeros(0, np.int32)
    cs = np.cumsum(n[k]); cuts = np.flatnonzero(np.diff(cs // 1500000)) + 1
    out_p, out_t = [], []; eps = np.float32(1e-6); sz = np.int32(size)
    for q in np.split(k, cuts):
        if not len(q): continue
        nq = n[q]; starts = np.cumsum(nq) - nq
        t = np.repeat(q, nq); o = np.arange(int(nq.sum()), dtype=np.int64) - np.repeat(starts, nq)
        wt = w[t, 0].astype(np.int64); x = (lo[t, 0] + (o % wt)).astype(np.float32); y = (lo[t, 1] + (o // wt)).astype(np.float32)
        A, B, C = P[t, 0], P[t, 1], P[t, 2]
        a = (B[:, 0] - A[:, 0]) * (y - A[:, 1]) - (B[:, 1] - A[:, 1]) * (x - A[:, 0])
        b = (C[:, 0] - B[:, 0]) * (y - B[:, 1]) - (C[:, 1] - B[:, 1]) * (x - B[:, 0])
        c = (A[:, 0] - C[:, 0]) * (y - C[:, 1]) - (A[:, 1] - C[:, 1]) * (x - C[:, 0])
        s = np.sign(a + b + c); h = (a * s > eps) & (b * s > eps) & (c * s > eps)
        if h.any():
            px = (y[h].astype(np.int32) % sz) * sz + (x[h].astype(np.int32) % sz)
            out_p.append(px); out_t.append(t[h].astype(np.int32))
    return (np.concatenate(out_p), np.concatenate(out_t)) if out_p else (np.zeros(0, np.int32), np.zeros(0, np.int32))


def check_uv(tp, size=1024, share=.001):
    """X02。同じ画像を使う面の、UV の重なり"""
    bag = {}
    for n, t in tp.items():
        if t.part.uv is None or strands(t.part): continue      # 束の部品は、束ごとに同じ絵を重ねて貼る
        for k, m in enumerate(t.part.mats):
            if m.texture is not None: f = np.flatnonzero((t.part.mat == k) & ~t.zero); bag.setdefault(id(m.texture), []).append((n, f))
    if not bag: return item("X02", M, "UVの重なり", NA, None, cause="画像を使う材質が無い")
    pix = lap = mir = 0; w = []; zero = 0
    def one(L):       # 1枚の画像。画像ごとに独立なので、並べて計算する
        pix = lap = mir = 0; w = []; zero = 0
        name = np.concatenate([[n] * len(f) for n, f in L]); F = np.concatenate([f for _, f in L]); U = np.concatenate([tp[n].part.uv[tp[n].part.T[f]] for n, f in L]); C = np.concatenate([tp[n].C[f] for n, f in L]); a = np.abs(np.cross(U[:, 1] - U[:, 0], U[:, 2] - U[:, 0])) if U.shape[-1] == 3 else np.abs((U[:, 1, 0] - U[:, 0, 0]) * (U[:, 2, 1] - U[:, 0, 1]) - (U[:, 1, 1] - U[:, 0, 1]) * (U[:, 2, 0] - U[:, 0, 0])); zero += int((a < 1e-10).sum())
        p, t = raster_uv(U, size)
        if not len(p): return pix, lap, mir, zero, w
        sz2 = size * size; cnt = np.bincount(p, minlength=sz2); pix += int((cnt > 0).sum()); dup_mask = (cnt > 1)[p]
        if not dup_mask.any(): return pix, lap, mir, zero, w
        p, t = p[dup_mask], t[dup_mask]; o = np.argsort(p, kind="quicksort"); p, t = p[o], t[o]; same = np.flatnonzero(p[1:] == p[:-1])
        if not len(same): return pix, lap, mir, zero, w
        i, j = t[same].astype(np.int64), t[same + 1].astype(np.int64); nf = np.int64(len(F)); q, c = np.unique(np.minimum(i, j) * nf + np.maximum(i, j), return_counts=True); i, j = q // nf, q % nf
        k = c >= 2; i, j, c = i[k], j[k], c[k]        # 1画素だけの重なりは縁の丸めとみなす
        if not len(i): return pix, lap, mir, zero, w
        s = np.linalg.norm(C[i] - C[j] * [1, -1, 1], axis=1) < 2e-3; s |= np.linalg.norm(U[i].min(1) - U[j].min(1), axis=1) + np.linalg.norm(U[i].max(1) - U[j].max(1), axis=1) < 1e-4; mir += int(c[s].sum()); lap += int(c[~s].sum())
        for n in np.unique(name[i[~s]]) if (~s).any() else []: h = ~s & (name[i] == n); w += tag(spots(C[i[h]], .006, c[h], F[i[h]]), n)
        return pix, lap, mir, zero, w
    with ThreadPoolExecutor(6) as E:
        for a, b, c, d, e in E.map(one, bag.values()): pix += a; lap += b; mir += c; zero += d; w += e
    r = lap / max(pix, 1); return item("X02", M, "UVの重なり", NG if r > share else EYE if lap + mir else OK, round(r * 100, 3), "%の画素", f"{share * 100:g}% 以下", top(w), "" if not lap else "離れた面が画像の同じ所を使っている。片方だけ塗り直せない", f"{size}×{size} の画素で数える。左右の鏡や、UVが全く同じ面で画像を共用する組は別に数える（意図した共用かは人が決める）。束を重ねて作った部品（髪・羽など）は、同じ絵を重ねて貼るので数えない", shared_percent=round(100 * mir / max(pix, 1), 3), zero_uv_faces=zero)


def check_weights(tp, bones, most=4, parent=None):
    """M06・M07・X03。parent は骨の親（離れた骨の影響を探す）"""
    bad, over, split, unk, w6, w7, w3 = 0, 0, 0, set(), [], [], []; near = 0; mx = 0; worst = 0.; ws = 0.; any_ = False
    for n, t in tp.items():
        W = t.part.W
        if not W: continue
        any_ = True; k = list(W); A = np.array([W[x] for x in k], float); unk |= {x for x in k if bones is not None and x not in bones}; u = np.zeros(len(t.V), bool); u[t.part.T.ravel()] = True; nz = (A != 0).sum(0); s = A.sum(0); near += int((u & (np.abs(s - 1) > np.maximum(nz, 1) * 2e-7 + 1e-9)).sum()); b = np.flatnonzero(u & ((np.abs(s - 1) > 1e-3) | (A < 0).any(0) | ~np.isfinite(A).all(0))); worst = max(worst, float(np.abs(s[u] - 1).max()) if u.any() else 0); bad += len(b); w6 += tag(spots(t.V[b], .006, np.abs(s[b] - 1) + 1e-6), n)
        c = np.flatnonzero(u & (nz > most)); mx = max(mx, int(nz[u].max()) if u.any() else 0); over += len(c); w7 += tag(spots(t.V[c], .01), n)
        lo, hi = np.full((t.n, len(k)), 9.), np.full((t.n, len(k)), -9.); np.minimum.at(lo, t.g[u], A.T[u]); np.maximum.at(hi, t.g[u], A.T[u]); d = np.where(hi > -9, hi - lo, 0).max(1); i = np.flatnonzero(d > .01); ws = max(ws, float(d.max())); split += len(i); w3 += tag(spots(t.P[i], .006, d[i]), n)
    if not any_: return [item("M06", M, "重みの合計", NA, None, cause="骨で動く部品が無い")]
    return [item("M06", M, "重みの合計", NG if bad or unk else EYE if near else OK, bad, "点", "合計1（差0.001を超えたら不合格、書き出しの推奨は 非0の数×2e-7）・負なし", top(w6), ("合計が1でない、または負の点がある。" if bad else "") + (f"書き出しの推奨の誤差を超える点 {near}。書き出す前に合計を1へそろえ直す。" if near and not bad else "") + (f"骨組みに無い骨: {', '.join(sorted(unk))}" if unk else ""), "合計が合っていても、別の骨に付いた誤りは分からない。ポーズの検査で見る", worst=worst, over_recommended=near),
            item("M07", M, "1点に影響する骨の数", OK if not over else NG, mx, "本（最大）", f"{most} 本以内", top(w7), "" if not over else f"{over} 点が上限を超える。描画のときに小さい重みが捨てられて形が変わる", over=over),
            item("X03", M, "切れ目の両側の重みの差", OK if not split else NG, split, "か所", "0.01 以内", top(w3), "" if not split else "UVや材質の切れ目で分かれた2点の重みが違う。動かすと裂ける", worst=round(ws, 4))]


def stray(tp, rig):
    """X04。まわりの点と主な骨が違い、骨組みの上でも離れている点（別の手足に付いた重み）"""
    if rig is None: return item("X04", M, "離れた骨の重み", NA)
    side = np.array([1 if n.endswith(".L") else -1 if n.endswith(".R") else 0 for n in rig.names]); L = np.linalg.norm(rig.T - rig.H, axis=1); cnt, w = 0, []; seg = rig.T - rig.H
    for n, t in tp.items():
        k = [x for x in t.part.W if x in rig.i]
        if not k or strands(t.part): continue
        I = np.array([rig.i[x] for x in k]); A = np.array([t.part.W[x] for x in k]).T; X = t.V; u = np.zeros(len(X), bool); u[t.part.T.ravel()] = True; D = np.empty((len(X), len(k)))
        for a, b in enumerate(I): s = np.clip(((X - rig.H[b]) @ seg[b]) / max(L[b] ** 2, 1e-12), 0, 1); D[:, a] = np.linalg.norm(X - rig.H[b] - s[:, None] * seg[b], axis=1)
        far = (A > .05) & (D > 2.5 * D.min(1, keepdims=True) + .06); sd = side[I]; opp = (A > .25) & (sd[None] * X[:, 1:2] < -.03) & (sd != 0); G = np.zeros((t.n, len(k))); np.maximum.at(G, t.g[u], A[u]); e = t.E; nb = np.zeros_like(G); np.add.at(nb, e[:, 0], G[e[:, 1]]); np.add.at(nb, e[:, 1], G[e[:, 0]]); deg = np.maximum(np.bincount(e.ravel(), minlength=t.n), 1)[:, None]; lone = (G - nb / deg)[t.g] > .5
        far &= lone
        # 同じ骨の重みが、網目の上で離れ小島になり、その骨から遠い所。となりの骨へなめらかに混ざる所は挙げない
        for c in range(len(k)):
            m = G[:, c] > .05; w_ = A[:, c]; hv = w_ > .05
            if not m.any(): continue
            e_ = t.E[m[t.E].all(1)]; isl = groups(t.n, e_[:, 0], e_[:, 1])[t.g]; d_, w_ = D[hv, c], w_[hv]; q = isl[hv]; mass = np.bincount(q, w_); main = q == mass.argmax()
            o_ = np.argsort(d_[main]); cw = np.cumsum(w_[main][o_]); ref = d_[main][o_][np.searchsorted(cw, .9 * cw[-1])]; dmin = np.full(isl.max() + 1, np.inf); np.minimum.at(dmin, q, d_); dmin[mass.argmax()] = 0; far[:, c] |= hv & (dmin > 1.5 * ref + .03)[isl]      # ふつうの距離は、いちばん重い島から測る
        b = np.flatnonzero(u & (far.any(1) | opp.any(1) | (lone & (D > 1.5 * D.min(1, keepdims=True) + .03)).any(1))); cnt += len(b); w += [dict(x, bones=sorted({k[c] for q in b[np.linalg.norm(X[b] - x["p"], axis=1) <= x["size"] / 2 + .002] for c in np.flatnonzero(far[q] | opp[q] | lone[q])})[:4]) for x in tag(spots(X[b], .01), n)]
    return item("X04", M, "離れた骨の重み", OK if not cnt else NG, cnt, "点", "0", top(w), "" if not cnt else "近くの骨ではなく、反対側や遠くの骨に付いた点がある", "骨までの距離と、重みの離れ小島で探す推定。束を重ねて作った部品（髪・羽など）は、重みを式で配るので数えない")


def strands(part):
    """束・羽根・花びらを重ねて作った部品か。作る道具が付ける名前（Part.pieces）か、髪の材質で見分ける"""
    return bool(getattr(part, "pieces", None)) or bool(part.mats) and all(getattr(m, "role", None) == "hair" for m in part.mats)


def split(t, most=40000):
    """自分どうしの交差を、並べて計算できるように分ける → [面の印]。束ごとに独立に調べる部品だけ"""
    if t.group is None or len(t.G) < 2 * most: return [None]
    u, i, c = np.unique(t.group, return_inverse=True, return_counts=True); k = np.zeros(len(u), int); load = [0]
    for g in np.argsort(-c):       # 大きい束から、空いている組へ
        a = int(np.argmin(load))
        if load[a] and load[a] + c[g] > most: load.append(0); a = len(load) - 1
        k[g] = a; load[a] += c[g]
    return [k[i.ravel()] == a for a in range(len(load))]


def rest_cross(tp, tree, near=None, skip=()):
    """X05・X06。動かす前の交差。戻り値 (項目, {組: 交差})。skip は、自分との交差を数えない部品（わざと重ねた面）"""
    N = list(tp); base, w5, w6, tot, vis, pairs = {}, [], [], 0, 0, []
    def between(c, k, n, m):      # 別の物どうしの重なり（部品どうし、または1部品の中の別の塊どうし）。見える長さは最大3000組から見積もる
        s = k[np.linspace(0, len(k) - 1, min(len(k), 3000)).astype(int)]; X = (c["p0"][s] + c["p1"][s]) / 2; v = visible(tree, X, tp[n].N[c["i"][s]] + tp[m].N[c["j"][s]]); r = len(k) / len(s); pairs.append(dict(a=n, b=m, faces=len(k), length_mm=round(float(c["length"][k].sum()) * 1000, 1), visible_mm=round(float(c["length"][s][v].sum()) * 1000 * r, 1), depth_mm=round(float(c["depth"][k].max()) * 1000, 2))); return [dict(x, other=m) for x in tag(spots(X[v], .01, c["length"][s][v] + 1e-6, c["i"][s][v]), n)]
    for t in tp.values(): t.group = t.fcomp if strands(t.part) else None       # 髪・羽・花：束どうしは重ねて作るので、1本の束が自分を突き抜けた所だけを見る
    lock = {n for n in N if tp[n].group is not None}
    def pair(q):
        n, m, part = q; t, u = tp[n], tp[m]
        if n == m: return crossing(t.V, t.part.T, GA=t.G, skipA=~t.ok | t.zero if part is None else ~t.ok | t.zero | ~part, group=t.group)
        return crossing(t.V, t.part.T, u.V, u.part.T, skipA=~t.ok | t.zero, skipB=~u.ok | u.zero)
    todo = [(n, n, part) for n in N for part in split(tp[n])] + [(n, m, None) for a, n in enumerate(N) for m in N[a + 1:] if len(tp[n].V) and len(tp[m].V) and not ((tp[n].V.max(0) + 1e-4 < tp[m].V.min(0)).any() or (tp[m].V.max(0) + 1e-4 < tp[n].V.min(0)).any())]
    todo.sort(key=lambda q: -len(tp[q[0]].part.T) - len(tp[q[1]].part.T))
    with ThreadPoolExecutor(6) as E:
        for (n, m, _), c in zip(todo, E.map(pair, todo)): base[n, m] = c if (n, m) not in base else {k: np.concatenate([base[n, m][k], v]) for k, v in c.items()}
    for a, n in enumerate(N):
        t = tp[n]; c = base[n, n]
        if len(c["i"]):
            one = t.fcomp[c["i"]] == t.fcomp[c["j"]]; k = np.flatnonzero(one); X = (c["p0"] + c["p1"]) / 2; k = k[:0] if n in skip else k
            if len(k): tot += len(k); vis += int(visible(tree, X[k], t.N[c["i"][k]] + t.N[c["j"][k]]).sum()); w5 += tag(spots(X[k], .006, c["length"][k] + 1e-6, c["i"][k]), n)
            if not one.all(): w6 += between(c, np.flatnonzero(~one), n, n)
        for m in N[a + 1:]:
            c = base.get((n, m))
            if c and len(c["i"]): w6 += between(c, np.arange(len(c["i"])), n, m)
    pairs.sort(key=lambda x: -x["visible_mm"]); sv = sum(p["visible_mm"] for p in pairs)
    return [item("X05", M, "自分どうしの交差（動かす前）", OK if not tot else NG, tot, "組の面", "0", top(w5), "" if not tot else f"ひとつながりの面が自分を突き抜けている。うち外から見える所 {vis} 組", "接しているだけの面は数えない。1部品の中の別の塊どうし（髪の房、結び目と帯など）の重なりは X06 へ分ける", visible=vis),
            item("X06", M, "部品どうし・別の塊どうしの交差（動かす前）", OK if not pairs else EYE, round(sv, 1), "mm（外から見える交線）", "差し込みとして意図した所だけ", top(w6), "" if not pairs else "髪の根元や目の部品のような差し込みか、突き抜けかを図で見る", "見える・見えないは、48方向へ光線を飛ばした推定" + (f"。束を重ねて作った部品（{'・'.join(sorted(lock))}）の、束どうしの差し込みは数えない。髪・飾りの道具の検査で見る" if lock else ""), pairs=pairs)], base


def check_normals(tp):
    """M30。Part.N（編集後の法線）の長さ・非有限値・面に対して裏を向いた角の数"""
    from ..core.geom import normals as geo_normals
    has = [(n, t) for n, t in tp.items() if getattr(t.part, "N", None) is not None]
    if not has:
        return item("M30", M, "法線の長さと向き", NA, cause="Part.N が設定された部品が無い（法線編集前の素体）")
    nan_tot = back_before = back_after = shape_bad = 0; max_err = 0.; w = []
    for n, t in has:
        N = np.asarray(t.part.N, float)
        if N.shape != t.V.shape:
            shape_bad += 1; w.append(dict(p=t.V.mean(0), size=.02, count=len(t.V), amount=1., part=n)); continue
        use = np.zeros(len(N), bool); use[t.part.T.ravel()] = True; N = np.where(use[:, None], N, [0., 0, 1])   # 服で隠して面が無くなった点は、法線を使わない
        fin = np.isfinite(N).all(1); nb = int((~fin).sum()); nan_tot += nb
        if fin.any():
            e = np.abs(np.linalg.norm(N[fin], axis=1) - 1.); max_err = max(max_err, float(e.max()))
            bad_len = np.flatnonzero(fin)[e > 1e-3]
            if len(bad_len): w += tag(spots(t.V[bad_len], .006, e[e > 1e-3]), n)
        if nb: w += tag(spots(t.V[~fin], .006), n)
        T = t.part.T; ok = t.ok & ~t.zero
        if ok.any() and not strands(t.part):      # 束の部品は、陰影の向きをなめらかな面から借りるので、面と逆を向く角があってよい
            fn = t.N[ok]; To = T[ok]; G = geo_normals(t.V, T, t.part.weld)
            bb = int((np.einsum("tkj,tj->tk", G[To], fn) < 0).sum())
            ba = int((np.einsum("tkj,tj->tk", N[To], fn) < 0).sum())
            back_before += bb; back_after += ba
            if ba > bb:
                cf = np.flatnonzero(ok)[(np.einsum("tkj,tj->tk", N[To], fn) < 0).any(1)]
                w += tag(spots(t.C[cf], .006, faces=cf), n)
    hard = bool(shape_bad or nan_tot or max_err > 1e-3 or back_after > back_before)
    res = NG if hard else EYE if back_after else OK
    cause = ""
    if shape_bad: cause += f"法線配列の形状不一致 {shape_bad} 部品。"
    if nan_tot: cause += f"NaN/Inf が {nan_tot} 点。"
    if max_err > 1e-3: cause += f"長さの誤差が最大 {max_err:.4f}。"
    if back_after > back_before: cause += f"編集後に裏向きの角が増加（{back_before}→{back_after}）。"
    elif back_after and not hard: cause += f"元からある裏向き角 {back_after}（増加なし）。"
    return item("M30", M, "法線の長さと向き", res, round(max_err, 6), "（長さ誤差の最大）", "長さ1（誤差0.001以内）・NaN 0・裏向き角が増えない", top(w), cause, f"Part.N を持つ {len(has)} 部品を検査。束を重ねて作った部品（髪・羽など）は、長さと非有限値だけを見る", nan=nan_tot, back_before=back_before, back_after=back_after, parts_checked=len(has))


def layered(tp, why, tree):
    """X08。わざと重ねた面。形の決まりには当てないが、何がいくつあるかは残す（数が変わったら気づけるように）"""
    if not tp: return []
    F = flipped(tp, tree); rows = []
    for n, t, b, _, _ in duplicates(tp):
        c = {"M01a": len(np.unique(t.g[b])), "M01b": t.zero.sum(), "X01": (t.extra & ~t.zero).sum(), "M01c": len(F[n]) + getattr(t, "twist", 0), "M02": (t.ec > 2).sum(), "M03": len(t.loops())}; rows.append(dict(part=n, why=why[n], faces=len(t.part.T), **{k: int(v) for k, v in c.items()}))
    return [item("X08", M, "わざと重ねた面", OK, sum(len(t.part.T) for t in tp.values()), "面", "", (), "", "形の検査から外した部品：" + "、".join(f"{q['part']}（{q['why']}）" for q in rows), overlays=rows)]


def check_mesh(parts, rig=None, faces=None, openings=None, symmetric=True, most=4, limits=None, landmarks=None):
    """動かす前の検査を全部。戻り値 (項目の列, {部品: Topo}, 休止の交差)"""
    l = merge(limits); tp = {n: Topo(p) for n, p in parts.items()}; V = np.concatenate([t.V for t in tp.values()]); h = float(np.ptp(V[:, 2])); o = np.cumsum([0] + [len(t.V) for t in tp.values()]); tree = Tree(V, np.concatenate([t.part.T + k for t, k in zip(tp.values(), o)]))
    F = {n: f for n, f in ((n, faces[n] if faces and n in faces else _get_quads(p)) for n, p in parts.items()) if f is not None}
    for n, f in F.items(): tp[n].use_faces(f)
    lay = {n: w for n, p in parts.items() if (w := overlay(p))}; own = {n: t for n, t in tp.items() if n not in lay} or tp; over = {} if own is tp else {n: tp[n] for n in lay}; [setattr(tp[n], "laid", True) for n in over]      # 重ねた面だけの検査では、その面も普通に調べる
    out = check_points(own) + [check_flip(own, tree)] + check_edges(own, openings) + layered(over, lay, tree); s = check_sides(tp, h, l["side"], symmetric); s["result"] = NG if s["result"] == EYE and symmetric is not True else s["result"]; out.append(s)
    out += check_weights(tp, None if rig is None else rig.i, most) + [stray(tp, rig), check_uv(tp, share=l["uv"])]; r, base = rest_cross(tp, tree, skip=over); out += r + [check_normals(own)] + check_quads({n: t for n, t in tp.items() if not strands(t.part)}, {n: f for n, f in F.items() if not strands(tp[n].part)}, rig=rig, landmarks=landmarks, area_limit=l["size"]) + [check_size(tp, l["size"])]
    return out, tp, base, tree
