# Copyright (c) 2026 Lida
"""代理形状の法線を、部位ごとの強さで元の網目へ移す。

  法線 = 混ぜる(形の法線, 代理の法線, 強さ)  →  形の面から向きすぎた分を戻す

形の法線は、面の上で広さ soft だけならしてから使う（細かい凹凸の影を消し、大きな形は残す）。
表情のあとは「形の法線」を変形後の点から計算し直し、代理の法線は点に付いたまま、面が大きく回った分だけ
follow の割合で回す。骨の回転は描画側のスキンの計算が掛けるので、ここでは休止の向きのまま渡す。"""
import re
import numpy as np
from scipy.sparse import coo_matrix, diags
from scipy.sparse.linalg import splu
from ..core import roles
from ..core.geom import *
from .proxy import Proxy
INSIDE = ("oral", "teeth", "tongue", "socket", "orbital", "lidshade")   # 外から見えない面の材質名
# 強さ（代理へ寄せる割合）と範囲。長さは顔の高さ（目の線からあご先まで）を1とする。
# soft_mouth・post_mouth: 口のまわりだけの、ならす広さと、仕上げのならしの割合（1 でほかと同じ）
# lift: 顔の前側で代理が下を向く分を弱める割合（高い光で、口の下に影の帯が出るのを防ぐ）
FACE = dict(strength=.98, eye=.94, nose=.80, mouth=.90, ear=.0, under=.05, lift=.65, eye_r=(.22, .62), nose_r=(.10, .36), mouth_r=(.16, .50), soft=.12, soft_nose=.05, soft_mouth=.12, follow=.35, limit=72., deg=6, stiff=1e-3, post_soft=.35, post_low=1., post_high=.20, post_mouth=1., ahead=0., chin=0., chin_x=(.62, .28))      # chin: あごの裏の、あご先に近い側を明るくする量。chin_x はあご先から後ろへの距離 ÷（目〜あごの長さ）で、影が細くなり始める所と消える所（耳の側から細くなり、あご先の手前で消える影になる）。ahead: 顔の前の面の向きを正面へ寄せる量。上げるほど、斜めの光でも頬に影が出ず、絵のように平らに明るい顔になる


def turn(a, b, t):
    """a を b へ向ける回転を t 倍して返す関数。x に掛ける（ロドリゲスの式）"""
    c = np.cross(a, b); s = np.linalg.norm(c, axis=1); th = np.arctan2(s, (a * b).sum(1)) * t; u = c / np.maximum(s, 1e-9)[:, None]
    return lambda x: x * np.cos(th)[:, None] + np.cross(u, x) * np.sin(th)[:, None] + u * ((u * x).sum(1) * (1 - np.cos(th)))[:, None]


def clamp(n, g, deg):
    """n が形の法線 g から deg 度より離れた分だけ、g の側へ戻す（連続）"""
    c = np.clip((n * g).sum(1), -1, 1); m = np.radians(deg); th = np.arccos(c); over = th > m; p = unit(n - c[:, None] * g); r = n.copy(); r[over] = (np.cos(m) * g + np.sin(m) * p)[over]; return r


class Diffuse:
    """面の上のならし（熱の広がり1回分）。r: 広さ m。網目の細かさに左右されない"""
    def __init__(s, V, T, r):
        a = [V[T[:, k]] for k in range(3)]; I, J, X = [], [], []; ar = np.linalg.norm(np.cross(a[1] - a[0], a[2] - a[0]), axis=1) / 2; M = np.zeros(len(V))
        for k in range(3):
            i, j, o = T[:, (k + 1) % 3], T[:, (k + 2) % 3], a[k]; u, v = V[i] - o, V[j] - o; c = np.clip((u * v).sum(1) / np.maximum(np.linalg.norm(np.cross(u, v), axis=1), 1e-14), .02, 20) / 2; I += [i, j]; J += [j, i]; X += [c, c]; np.add.at(M, T[:, k], ar / 3)
        A = coo_matrix((np.concatenate(X), (np.concatenate(I), np.concatenate(J))), (len(V),) * 2).tocsr(); M = np.maximum(M, 1e-12); s.M = M; s.lu = splu((diags(M) + r * r / 4 * (diags(np.asarray(A.sum(1)).ravel()) - A)).tocsc())
    def __call__(s, x): return s.lu.solve(s.M[:, None] * x)


class NormalEdit:
    """part: 部品。proxy: 代理形状。w: 点ごとの強さ (n,)。outer: ならしに使う三角（外から見える面）。soft: ならす広さ m。
    agree: (下, 上) 形と代理の向きの内積。下より小さい面（房の内側）は寄せない"""
    def __init__(s, part, proxy, w, outer=None, soft=0., soft_w=None, follow=.35, limit=72., agree=None, post_mask=None, post_soft=0., post_low=1., post_high=0., skip_np=False):
        s.part, s.proxy, s.follow, s.limit, s.agree = part, proxy, follow, limit, agree; g = part.weld if part.weld is not None else weld(part.V, 1e-6); s.g = g; n = g.max() + 1; s.first = np.zeros(n, int); s.first[g[::-1]] = np.arange(len(g))[::-1]; c = np.bincount(g, minlength=n)
        s.w = np.bincount(g, np.asarray(w, float), n) / c; s.TG = g[part.T]; s.Np = None if skip_np else proxy.normal(part.V[s.first]); s.on = np.flatnonzero(s.w > 1e-4); s.dif = None; s.sw = None
        if soft > 0:
            t = s.TG if outer is None else s.TG[outer]; t = t[(s.w[t] > 1e-4).any(1)]; s.use = np.unique(t); re = np.full(n, -1); re[s.use] = np.arange(len(s.use)); s.dif = Diffuse(part.V[s.first][s.use], re[t], soft); s.ot = t; s.ote = re[t]
            s.sw = np.ones(len(s.use)) if soft_w is None else (np.bincount(g, soft_w, n) / c)[s.use]
        s.post_dif = None; s.post_use = None; s.post_a = None
        if post_soft > 0 and post_mask is not None:
            pt = s.TG[post_mask]
            if len(pt):
                pu = np.unique(pt); pre = np.full(n, -1); pre[pu] = np.arange(len(pu))
                s.post_dif = Diffuse(part.V[s.first][pu], pre[pt], post_soft); s.post_use = pu
                wu = np.clip(s.w[pu], 0., 1.); s.post_a = (post_low * (1. - wu) + post_high * wu)[:, None]
        use = np.zeros(len(g), bool); use[part.T if outer is None else part.T[outer]] = True; s.skin = use        # 口の中など、隠れた面だけが使う点は、形の法線のままにする
        s.raw = np.zeros(n, bool); s.Tk = s.TG if outer is None else s.TG[outer]; s.Tk = s.Tk[(s.w[s.Tk] > 1e-4).any(1)]; s.Tk_all = s.TG if outer is None else s.TG[outer]; s.k = None; s._G0, s.N0 = s._smooth(part.V)

    def _smooth(s, V):
        P = V[s.first]; G = normals(P, s.TG); H = G.copy()
        if s.dif is not None: q = normals(P[s.use], s.ote); f = (s.sw * np.minimum(1, s.w[s.use] * 4))[:, None]; H[s.use] = unit(q * (1 - f) + unit(s.dif(q)) * f)
        return G, H

    def _keep(s, N, G, V, eps=.03, tris=None):
        """形の法線なら表を向く角が、寄せたせいで裏を向いた点だけ、向かなくなる所まで形の側へ戻す"""
        P = V[s.first]; T = s.Tk if tris is None else tris; c = np.cross(P[T[:, 1]] - P[T[:, 0]], P[T[:, 2]] - P[T[:, 0]]); n = unit(c)
        g = np.einsum("tkj,tj->tk", G[T], n); valid = (g > 0).any(1)
        M = N.copy()
        if not valid.any(): return M
        Tv = T[valid]; nv = n[valid]; gv = g[valid]; pos_g = gv > 0; lim = np.minimum(eps, gv * .5)
        dots = np.einsum("tkj,tj->tk", M[Tv], nv)
        for t in np.linspace(.1, 1, 10):
            bad = np.zeros(len(N), bool); bad[Tv[(dots < lim) & pos_g]] = True
            if not bad.any(): break
            M[bad] = unit(N[bad] * (1 - t) + G[bad] * t)
            touch = bad[Tv].any(1)
            if touch.any(): dots[touch] = np.einsum("tkj,tj->tk", M[Tv[touch]], nv[touch])
        return M

    def normals(s, V=None):
        """→ (描画に使う法線, 形の法線)。どちらも (n,3)・長さ1・休止の向き"""
        Vp = s.part.V if V is None else V; G, H = (s._G0, s.N0) if V is None else s._smooth(Vp)
        if s.Np is None: s.Np = s.proxy.normal(s.part.V[s.first])
        N = G.copy(); o = s.on; p = s.Np[o]
        if V is not None and s.follow > 0: p = turn(s.N0[o], H[o], s.follow)(p)
        w = s.w[o, None]; w = w if s.agree is None else w * ss(*s.agree, (G[o] * p).sum(1))[:, None]; N[o] = clamp(unit(H[o] * (1 - w) + p * w), G[o], s.limit); N = s._keep(unit(N), G, Vp)
        if s.post_dif is not None:
            # 頭・顔だけの外向き面で軽く法線拡散し、あご裏・耳付け根の影の島を抑える（逆向き増加は厳密に0）
            N0 = N; pu = s.post_use; nu = unit(N0[pu]); ns = unit(s.post_dif(nu))
            Nm = N0.copy(); Nm[pu] = unit(nu * (1. - s.post_a) + ns * s.post_a)
            M = s._keep(Nm, G, Vp, tris=s.Tk_all)
            P = Vp[s.first]; T = s.Tk_all; fn = unit(np.cross(P[T[:, 1]] - P[T[:, 0]], P[T[:, 2]] - P[T[:, 0]]))
            bo = np.einsum("tkj,tj->tk", N0[T], fn) < 0; bn = np.einsum("tkj,tj->tk", M[T], fn) < 0
            reg = np.zeros(len(M), bool); reg[T[bn & ~bo]] = True; M[reg] = N0[reg]; N = M
        N[s.raw] = G[s.raw]; return np.where(s.skin[:, None], N[s.g], G[s.g]), G[s.g]

    def bake(s, mixes=None):
        """休止の法線を part.N、形の変化に付いて行く割合を part.Nk に入れる。以後は描画側が、表情と骨の回転に付いて行かせる。
        mixes: 割合を決めるときに試す表情 [{形のキー: 値}]。省くと expressions() の一覧"""
        s.part.Nk = s.ratio(mixes)
        if getattr(s, "_baked_N", None) is not None and s._baked_mixes is None:
            N = s._baked_N.copy()
            if s.raw.any():
                N = np.where(s.skin[:, None], np.where(s.raw[s.g, None], s._baked_G, N), s._baked_G)
            s.part.N = N
        else:
            s.part.N = s.normals()[0]
        return s.part.N

    def ratio(s, mixes=None):
        """点ごとの、面の向きの変化に付いて行く割合 (n,) 0〜1。代理へ寄せた所ほど小さい（1 のままだと、表情で口角やまぶたのまだらな影が戻る）。
        小さいままだと表情で裏を向く点だけ、向かなくなる所まで上げる"""
        if s.k is None or mixes is not None:
            f = s.part; s._baked_mixes = mixes; mixes = expressions(f) if mixes is None else mixes
            N0, G_full = s.normals(); s._baked_N = N0; s._baked_G = G_full
            if not mixes:
                s.raw = np.zeros(len(s.w), bool)
                s.k = np.where(s.skin, (1. - s.w)[s.g], 1.)
                return s.k
            T = s.Tk; n_pts = len(s.w); act_first = np.zeros(n_pts, bool); act_first[T] = True; act = act_first[s.g]
            P0 = f.V[s.first]; G0 = s._G0; h = np.flatnonzero(s.skin); N = G0.copy(); N[s.g[h]] = N0[h]; base = 1 - s.w; k = base.copy(); L = []; Nt = N[T]
            for m in mixes:
                d = np.zeros_like(f.V)
                for a, v in m.items():
                    if a in f.keys:
                        d += f.keys[a] * v
                if np.abs(d[act]).max() < 1e-7: continue
                P = P0 + d[s.first]; G = normals(P, s.TG); c = np.cross(P[T[:, 1]] - P[T[:, 0]], P[T[:, 2]] - P[T[:, 0]]); cl = np.linalg.norm(c, axis=1); q = cl > 1e-12; n = unit(c); g = np.einsum("tkj,tj->tk", G[T], n); A = follow_normals(N, G0, G); d0 = np.einsum("tkj,tj->tk", Nt, n); d1 = np.einsum("tkj,tj->tk", A[T], n) - d0; ok = (g > 0) & q[:, None]; L.append((d0, d1, ok))
            best = np.full(n_pts, np.inf)
            for t in np.linspace(0, 1, 11):   # 裏を向く回数がいちばん少ない、いちばん小さい割合
                x = base + (1 - base) * t; xT = x[T]; c = np.zeros(n_pts)
                for d0, d1, ok in L:
                    bad = (d0 + d1 * xT < 0) & ok
                    if bad.any(): h = np.zeros(n_pts, bool); h[T[bad]] = True; c += h
                b = c < best; best[b] = c[b]; k[b] = x[b]
            s.raw = best > 0; s.raw[~np.isfinite(best)] = False; k[s.raw] = 1; s.k = np.where(s.skin, k[s.g], 1.)      # それでも裏を向く点は、形の法線をそのまま使う
        return s.k

    def apply(s, R, V=None):
        """表情ごとに法線を解き直して、描画に登録済みの部品へ書く。輪郭線は形の法線のまま。材質の sphere は 0 にしておく"""
        k, a = R.mesh[s.part.name][:2]; N, G = s.normals(V); a["p"], a["n"], a["sn"] = s.part.V if V is None else V, N, G; R.d.hr_update(k, ptr(a)); return N


def expressions(part):
    """試す表情：エンジンの表情の表のうち、部品が形のキーを持つ物。1つも無ければ、形のキーを1つずつ。
    キー1つを最大にした形は、実際の表情より極端で、口角などの割合を余計に上げてしまう"""
    from ..film.face import TABLE, solve
    m = [{k: float(v) for k, v in solve({n: 1.}).items() if k in part.keys} for n in TABLE]; return [x for x in m if x] or [{k: 1.} for k in part.keys]


def inside(part):
    """外から見えない面。語の頭で比べる（"Perioral"＝口のまわりの肌を、"oral" と取り違えない）"""
    return np.array([m.kind in roles.INSIDE if getattr(m, "kind", None) else any(x.startswith(INSIDE) for x in re.split(r"[^a-z]+", m.name.lower())) for m in part.mats])[part.mat]


def face_edit(base, **kw):
    """素体の顔。kw は FACE の値の上書き。素体の base.json に face_shade があれば、それも上書きに使う（唇を形どおりに見せる顔など）。landmarks の eye nose mouth chin head_center と、骨 Head の重みだけを使う"""
    kw = {**{a: tuple(v) if isinstance(v, list) else v for a, v in (getattr(base, "info", None) or {}).get("face_shade", {}).items()}, **kw}; bad = set(kw) - set(FACE)
    if bad: raise ValueError(f"face_edit: 知らない項目 {', '.join(sorted(bad))}")
    k = {**FACE, **kw}; f = base.face; V, T, L = f.V, f.T, base.landmarks; u = L["eye"][2] - L["chin"][2]; ins = inside(f); head = np.asarray(f.W["Head"]); out = np.zeros(len(V), bool); out[T[~ins]] = True; hid = np.zeros(len(V), bool); hid[T[ins]] = True
    ar = np.zeros(len(V)); A = np.linalg.norm(np.cross(V[T[:, 1]] - V[T[:, 0]], V[T[:, 2]] - V[T[:, 0]]), axis=1); [np.add.at(ar, T[:, j], A) for j in range(3)]
    N = normals(V, T, f.weld); side = L["eye"][1]; ear = (np.abs(V[:, 1]) > side * 1.86) & (V[:, 2] < L["eye"][2] + .7 * u) & (V[:, 0] < L["head_center"][0] + .35 * u); neck = (V[:, 2] < L["mouth"][2]) & ((N[:, 2] < -.6) | (V[:, 0] < L["head_center"][0] + .5 * u)); fit = out & ~hid & (head > .6) & (V[:, 2] > L["chin"][2] - .02 * u) & ~ear & ~neck
    nose = np.linalg.norm(V - L["nose"], axis=1) < .3 * u; P = Proxy(L["head_center"], k["deg"]).fit(V[fit], ar[fit] * np.where(nose[fit], .1, 1), k["stiff"])
    dist = lambda c, sx=1., sz=1.: np.sqrt(((V[:, 0] - c[0]) / 1.4) ** 2 + ((np.abs(V[:, 1]) - c[1]) / sx) ** 2 + ((V[:, 2] - c[2]) / sz) ** 2) / u
    w = np.full(len(V), k["strength"])
    for name, d in (("eye", dist(L["eye"], 1.25, .8)), ("nose", dist(L["nose"], .75, 1.15)), ("mouth", dist(L["mouth"], 1.3, .75))): w = w * (1 - (1 - min(1, k[name] / k["strength"])) * bump(d, *k[name + "_r"]))
    # 輪郭：耳・首は代理の面から離れるので、離れた分だけ弱める。あごの裏は向きで弱める
    e = P.level(V) / u; front = ss(L["head_center"][0] + .2 * u, L["head_center"][0] + .7 * u, V[:, 0]); w = w * (1 - (1 - k["ear"]) * ss(.07, .20, e) * (1 - front))
    s = NormalEdit(f, P, w * out * head, ~ins, .10 * u, skip_np=True); z = s.N0[s.g][:, 2]; low = bump(V[:, 2], L["chin"][2] + .02 * u, L["mouth"][2] - .02 * u); low = low + (1 - low) * (1 - front) * bump(V[:, 2], L["mouth"][2], L["mouth"][2] + .4 * u); under = low * ss(.45, .85, -z); w = w * (1 - (1 - k["under"]) * under)
    zj = np.interp(V[:, 0], [L["head_center"][0] + .25 * u, L["chin"][0]], [L["eye"][2] - .5 * u, L["chin"][2] - .12 * u]); w = w * ss(-.08 * u, .16 * u, V[:, 2] - zj) * ss(.5, .98, head) * out   # あごの線（耳の下からあご先）より下の首は形のまま
    tip = k["chin"] * ss(L["chin"][0] - k["chin_x"][0] * u, L["chin"][0] - k["chin_x"][1] * u, V[:, 0]) * ss(L["chin"][2] - .20 * u, L["chin"][2] - .06 * u, V[:, 2]) * (1 - ss(L["chin"][2] + .10 * u, L["chin"][2] + .30 * u, V[:, 2])) * ss(.5, .9, head) * out; w = w + (1 - w) * tip
    pm = (~ins) & (V[T].mean(1)[:, 2] > L["chin"][2] - .10 * u) & (head[T].mean(1) > .5)
    sn = (1 - (1 - k["soft_nose"] / k["soft"]) * bump(dist(L["nose"]), *k["nose_r"])) * (1 - (1 - k["soft_mouth"] / k["soft"]) * bump(dist(L["mouth"], 1.3, .75), *k["mouth_r"])); r = NormalEdit(f, P, w, ~ins, k["soft"] * u, sn, k["follow"], k["limit"], post_mask=pm, post_soft=k["post_soft"] * u, post_low=k["post_low"], post_high=k["post_high"])
    if k["post_mouth"] != 1. and r.post_a is not None: r.post_a = r.post_a * (1 - (1 - k["post_mouth"]) * bump(dist(L["mouth"], 1.3, .75), *k["mouth_r"]))[r.first][r.post_use][:, None]      # 口もとだけ、仕上げの広いならしを弱める（唇の起伏を残す）
    r.unit = u; d = np.minimum(r.Np[:, 2], 0) * k["lift"] * front[r.first]; r.Np[:, 2] -= d; r.Np = unit(r.Np); r.Np = unit(r.Np + np.c_[k["ahead"] * (front * ss(L["chin"][2] - .02 * u, L["chin"][2] + .14 * u, V[:, 2]))[r.first], 0 * d, 0 * d]) if k["ahead"] else r.Np; r.Np = unit(r.Np + tip[r.first][:, None] * [1.5, 0., .8]) if k["chin"] else r.Np; r.outline = Proxy(L["head_center"], 14).fit(V[fit], ar[fit] * np.where(nose[fit], .02, 1), 1e-7); return r


def caster(base, edit, bone="Head", inset=.003, materials=None):
    """落ち影だけを、鼻のない代理形状（法線用より細かく、あごまで沿う）に受け持たせる。顔の網目が自分へ落とす影（鼻の下の点、影の縁のぎざぎざ）を消し、頭から首への影は残す。
    戻り値の部品を素体に足す。inset m だけ内側へ縮め、面を裏向きにするので、画面には写らない（眼球の所は奥へ引っ込める）。顔の材質は shadow=False にする"""
    f = edit.part; on = np.zeros(len(f.V), bool); on[edit.w[edit.g] > .3] = True; hit = np.bincount(f.mat, on[f.T].all(1), len(f.mats)) / np.maximum(1, np.bincount(f.mat, minlength=len(f.mats))); ins = np.bincount(f.mat, inside(f), len(f.mats)) > 0
    for m, h, i in zip(f.mats, hit, ins):
        if (h > .3 or i) if materials is None else m.name in materials: m.shadow = False
    o = getattr(edit, "outline", edit.proxy); V, T = o.surface(64); c = o.c; q = V - c; r = np.linalg.norm(q, axis=1); hs = [(f.V, f.T[~inside(f)])] + [(p.V, p.T) for p in base.parts.values() if any("sclera" in m.name.lower() for m in p.mats)]; h = np.min([Tree(*x).ray(c, q / r[:, None])[0] for x in hs], 0); r = np.minimum(r, h) - inset; return Part("影の代理", c + unit(q) * r[:, None], outward(V, T)[:, ::-1], [Material("影の代理", (.5, .4, .4), "skin", double=False, ink=0., visible=False)], W={bone: np.ones(len(V))})


def hair_edit(part, center, strength=.75, tip=.45, drop=.02, deg=5, sym=False, stiff=5e-4, limit=60.):
    """髪。外形を代理にして、房ごとの向きを束のまとまった向きへ寄せる。tip: 頭から離れた毛先での強さ"""
    P = Proxy(center, deg, sym, drop).fit(part.V, None, stiff, 4); d = np.maximum(0, center[2] - drop - part.V[:, 2]); w = strength + (tip - strength) * ss(.05, .35, d); return NormalEdit(part, P, w, limit=limit, agree=(.25, .75))
