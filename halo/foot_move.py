# Copyright (c) 2026 Lida
"""足を動かして、寸法・接地・曲がった形・皮膚を確かめる。

  python -m halo.foot_move <作品>                    指の長さ、素足で立つ・つま先で立つときの接地、限界まで曲げたときの崩れを表にする
  python -m halo.foot_move <作品> --sheet 図のフォルダ    足の寄り（3種類の見た目）と、足の裏の圧力の図も描く
  python -m halo.foot_move <作品> --film 動画.mp4      足首と指を限界まで回す動き（ひざから下。全身の動きは python -m halo.rehearse で見る）

角度は、平らに立った素足を 0 とする（足首：伸ばす +・反らす −、つま先：反らす +・丸める −、内へ +）。人物は保存してある物を読むだけで、変えない。
接地は、足の裏の肉を、場所ごとに厚みの違うばねの面とみなし、体重と重心の位置につり合う沈みと傾きを解く。人の値：かかと 60%・真ん中 8%・前 28%、圧力の最大はかかと 139・前 53 kPa（裸足で立つ107人。Cavanagh 1987, doi 10.1177/107110078700700502）。
指の長さは、人の計測と同じく「足の裏の付け根のしわ → 指先」で測る。手本は成人女性の計測（PMC4995814。親指から順に 45.73・33.31・26.63・22.89・19.77 mm）。
足の長さに対する指先の位置は、参考シートの裏の図からの読み取り【仮】。試験は tests/foot_move_check.py"""
import argparse
import pickle
import sys
from pathlib import Path

import numpy as np
from .core.geom import Tree, normals

NAMES = ("親指", "2番目", "3番目", "4番目", "小指")
HUMAN = np.array([45.73, 33.31, 26.63, 22.89, 19.77]) / 45.73        # 親指を1としたときの、指の長さ
SHARE = .187                                                           # 親指の長さ ÷ 足の長さ。上の計測の親指 45.73mm ÷ 成人女性の足 24.5cm 前後【仮】
TIPS = np.array([100, 98.6, 95.0, 90.0, 83.5])                         # かかとから指先まで ÷ 足の長さ %


def toes(X, T, floor=0.):
    """足の網目（cm。X 前・Y 外・Z 上、左足）から、指ごとの (長さ cm, 指先の位置 %, 幅 cm, しわの位置 cm)"""
    X = X - [0, 0, floor]; k = X[:, 2] < 3.2; big = np.ptp(X[k, 0]) / 22.2; X = X / big; floor = 0.; tree = Tree(X, T); low = X[:, 2] < floor + 3.2; heel, tip = X[low, 0].min(), X[low, 0].max(); L = tip - heel; ys = np.arange(X[low, 1].min() + .1, X[low, 1].max(), .05)
    def front(y, z): d, _ = tree.ray(np.stack([np.full(len(y), tip + 5), y, np.full(len(y), z)], 1), np.array([-1., 0, 0])); return np.where(np.isfinite(d), tip + 5 - d, np.nan)
    f = np.nan_to_num(np.stack([front(ys, floor + z) for z in np.arange(.3, 1.3, .1)]), nan=-1e9).max(0); f = np.where(f < -1e8, np.nan, f); g = np.where(np.isnan(f), heel, f); out = []
    peaks = [i for i in range(1, len(g) - 1) if g[i] == g[max(i - 8, 0):i + 9].max() and g[i] > heel + .72 * L]; keep = []
    for i in peaks:
        if not keep or ys[i] - ys[keep[-1]] > .5: keep.append(i)
        elif g[i] > g[keep[-1]]: keep[-1] = i
    for i in sorted(sorted(keep, key=lambda i: -g[i])[:5], key=lambda i: ys[i]):
        t = g[i]; y = ys[(ys > ys[i] - .9) & (ys < ys[i] + .9) & (g > t - .45)].mean(); x = np.arange(t - 6.5, t - .1, .04); d, _ = tree.ray(np.stack([x, np.full(len(x), y), np.full(len(x), floor - 2.)], 1), np.array([0, 0, 1.])); z = np.where(np.isfinite(d), d - 2., np.nan); a = np.flatnonzero(x > t - 1.0)[0]; k = a - int(np.nanargmax(z[max(a - 80, 0):a][::-1] > np.nanmax(z[max(a - 60, 0):a]) - .02) + 1); ball = np.nanmin(z[max(k - 60, 0):k]); wall = np.flatnonzero(z[:k + 1] < ball + .5 * (z[k] - ball)).max(); w = np.arange(t - .8, t - .4, .1); m = tree.ray(np.stack([w, np.full(len(w), y), np.full(len(w), 6.)], 1), np.array([0, 0, -1.]))[0]; h = 6 - m; mid = [(np.nan if not np.isfinite(q) else sum(tree.ray(np.array([[u, y, max(q - .55, .3)]]), np.array([0, s, 0.]))[0][0] for s in (1., -1.))) for u, q in zip(w, h)]; out.append((t - x[wall], (t - heel) / L * 100, float(np.nanmedian(mid)), x[wall]))
    o = np.array(out); o[:, [0, 2, 3]] *= big; return L * big, o      # 大きさの違う足も、同じ大きさにそろえて測ってから戻す


def table(X, T, floor=0.):
    """指の長さの表（文字）"""
    L, q = toes(X, T, floor); r = q[:, 0] / q[0, 0]
    return "\n".join([f"足の長さ {L:.2f}cm　幅 {np.ptp(X[X[:, 2] < floor + 3, 1]):.2f}cm（長さの {np.ptp(X[X[:, 2] < floor + 3, 1]) / L * 100:.1f}%）"] + [f"{n}　長さ {a[0]:.2f}cm（親指を1として {b:.2f}、人 {h:.2f}、足の長さの {a[0] / L * 100:.1f}%）　指先の位置 {a[1]:.1f}%（見本 {t:.1f}%）　幅 {a[2]:.2f}cm" for n, a, b, h, t in zip(NAMES, q, r, HUMAN, TIPS)])


# ── 骨を動かして、足の形を取り出す

Y = np.array([0, 1., 0])
POSES = {"平らに立つ": (0, 0, 0), "つま先立ち 30": (30, 30, 0), "つま先立ち 45": (45, 45, 0), "つま先立ち 60": (60, 60, 0), "限界まで伸ばす": (80, 0, 0), "伸ばして丸める": (80, -48, 0), "限界まで反らす": (-35, 0, 0), "反らして指も反らす": (-35, 85, 0), "指だけ反らす": (0, 85, 0), "指だけ丸める": (0, -48, 0), "足の裏を内へ": (0, 0, 38), "足の裏を外へ": (0, 0, -22)}
PAD = ((0, 18.), (.30, 13.), (.45, 9.), (.62, 8.), (.75, 7.), (.86, 6.), (1., 6.))      # 足の裏の肉の厚み mm（足の長さに対する位置）。かかと 18（PMC11452880）・指の付け根 7（MDPI 2227-9032/13/24/3219）、間は【仮】
STIFF = 170.                                                                            # 肉の固さ kPa【仮】。かかとの圧力の最大が、人の 139 kPa に近くなる値
HEEL, FRONT, TOE = .30, .58, .80                                                        # 荷重を分けて数える境目（かかと・真ん中・前・指）


def rotations(rig, down, back, inward=0., side="L", level=0.):
    """平らに立った素足から測った角度 → rig.fk に渡す骨の向き。level: かかとと指の付け根が同時に床へ着く角度の、骨から見積もった角度との差（Sole.level）"""
    from .body.rig import rot
    from .rehearse.whole import rest
    a0, t0 = (x + level for x in rest(rig, side)); k = 1 if side == "L" else -1; R = rot(Y, down - a0) @ rot(np.array([1., 0, 0]), -k * inward); return {f"Foot.{side}": R[None], f"Toes.{side}": (R @ rot(Y, -(back - t0)))[None]}


class Sole:
    """人物 b の片足（足首の関節の少し上まで）。形は、描くときと同じ補正を掛けて曲げる"""
    def __init__(s, b, side="L", up=.045):
        s.b, s.side, s.k = b, side, 1. if side == "L" else -1.; p, r = b.face, b.rig; w = lambda *n: sum((np.asarray(p.W[f"{x}.{side}"], float) for x in n if f"{x}.{side}" in p.W), np.zeros(len(p.V))); on = (w("Foot", "Toes", "LowerLeg", "LowerLegTwist") > .5) & (p.V[:, 1] * s.k > 0) & (p.V[:, 2] < r.H[r.i[f"Foot.{side}"]][2] + up); T = p.T[on[p.T].all(1)]; use = np.unique(T); at = np.full(len(p.V), -1); at[use] = np.arange(len(use)); s.ids, T = use, at[T]
        g = np.asarray(p.weld)[use] if p.weld is not None else np.arange(len(use)); _, s.g = np.unique(g, return_inverse=True); s.g = s.g.ravel(); s.T = T if s.k > 0 else T[:, ::-1]; e = np.unique(np.sort(np.concatenate([s.g[T[:, [0, 1]]], s.g[T[:, [1, 2]]], s.g[T[:, [2, 0]]]]), 1), axis=0); s.E = e[e[:, 0] != e[:, 1]]; s.first = np.unique(s.g, return_index=True)[1]; s.toe = w("Toes")[use]; s.foot = w("Foot")[use]
        s.level = 0.; f = lambda a: (setattr(s, "level", a), (lambda X, w: X[w < .28, 2].min() - X[(w > .55) & (w < .78), 2].min())(X := s.at(0, 0), (X[:, 0] - X[:, 0].min()) / np.ptp(X[:, 0])))[1]; a, c = f(0.), f(1.); s.level = float(np.clip(-a / (c - a), -6, 6)) if abs(c - a) > 1e-6 else 0.
        s.flat = s.at(0, 0); s.floor = s.flat[:, 2].min(); s.heel, s.tip = s.flat[:, 0].min(), s.flat[s.flat[:, 2] < s.floor + 3, 0].max(); s.long = s.tip - s.heel; s.where = (s.flat[:, 0] - s.heel) / s.long

    def at(s, down, back, inward=0., joint=False):
        """曲げた形 cm（左足の向き。X 前・Y 外・Z 上。足首の関節が原点）"""
        from .body import drive
        from .body.turn import skinned
        from types import SimpleNamespace as NS
        p, r, i = s.b.face, s.b.rig, s.ids; D, P = r.fk(rotations(r, down, back, inward, s.side, s.level), np.zeros((1, 3))); w = {k: float(np.ravel(v)[0]) for k, v in drive(r, D).items()}; V = np.asarray(p.V, float)[i] + sum((v * p.keys[k][i] for k, v in w.items() if k in p.keys and v > 1e-4), np.zeros((len(i), 3))); H = r.H[r.i[f"Foot.{s.side}"]]; f = lambda x: (x - H) * [1, s.k, 1] * 100
        X = f(skinned(NS(W={n: np.asarray(v, float)[i] for n, v in p.W.items() if np.asarray(v)[i].any()}), r, D, P, V)[0]); return (X, f(P[r.i[f"Toes.{s.side}"], 0])) if joint else X

    # ── 接地
    def stand(s, X, load=235., at=None, tilt=True):
        """床に立ったときの接地。load: 片足にかかる力 N、at: 重心の真下（足首の関節から前へ cm。None で足の長さの 36%。人の荷重の割合から）→ {沈み mm・傾き 度・面積 cm2・割合・圧力の最大 kPa・押す点 cm・点ごとの圧力}"""
        from scipy.optimize import least_squares
        T = s.T; C = X[T].mean(1); n = np.cross(X[T[:, 1]] - X[T[:, 0]], X[T[:, 2]] - X[T[:, 0]]) / 2; down = np.clip(-n[:, 2], 0, None); w = s.where[T].mean(1); h = np.interp(w, *np.array(PAD).T); goal = s.heel + .36 * s.long if at is None else at; mid = np.average(C[down > 0, 1], weights=down[down > 0] * np.exp(-(C[down > 0, 2] - X[:, 2].min()) / .3)); z0 = X[:, 2].min(); keep = (down > 0) & (C[:, 2] < z0 + 2.5); C, down, w, h = C[keep], down[keep], w[keep], h[keep]
        def press(q): d = np.clip((z0 + q[0] / 10 - C[:, 2] + np.tan(np.radians(q[1])) * (C[:, 0] - goal) + np.tan(np.radians(q[2])) * (C[:, 1] - mid)) * 10, 0, None); return STIFF * d / h * (1 + (d / h / .45) ** 2)      # 肉は、つぶれるほど固くなる
        def off(q): p = press(q) * down / 10; F = p.sum(); m = max(F, 1e-6); return [(F - load) / load, ((p * C[:, 0]).sum() / m - goal) / 2, ((p * C[:, 1]).sum() / m - mid) / 2] if tilt else [(F - load) / load, 0, 0]
        q = least_squares(off, [2., 0., 0.], x_scale=[1, 1, 1], bounds=([0, -15, -15], [15, 15, 15])).x; p = press(q); f = p * down / 10; F = max(f.sum(), 1e-9); part = lambda a, c: float(f[(w >= a) & (w < c)].sum() / F * 100); full = np.zeros(len(T)); full[keep] = p
        return dict(sink=float(q[0]), pitch=float(q[1]), roll=float(q[2]), area=float(down[p > 2].sum()), share=(part(-1, HEEL), part(HEEL, FRONT), part(FRONT, TOE), part(TOE, 2)), peak=float(p.max()), heel=float(p[w < HEEL].max(initial=0)), front=float(p[w >= FRONT].max(initial=0)), point=(float((f * C[:, 0]).sum() / F), float((f * C[:, 1]).sum() / F)), arch=s.arch(X), press=full, error=float(np.abs(off(q)).max()))

    def arch(s, X):
        """土踏まずの高さ mm：足の真ん中（かかとから 45〜52%）の内側で、床からいちばん浮いた所"""
        t = Tree(X, s.T); w = np.linspace(.45, .52, 8) * s.long + s.heel; y = np.arange(-4., 0., .15); g = np.stack(np.meshgrid(w, y, [X[:, 2].min() - 3.]), -1).reshape(-1, 3); d, _ = t.ray(g, np.array([0, 0, 1.])); z = (d - 3).reshape(len(y), len(w)); return float(np.nanmedian(np.array([z[:, k][np.isfinite(z[:, k])].max() if np.isfinite(z[:, k]).any() else np.nan for k in range(len(w))])) * 10)

    # ── 形
    def heel_round(s, X):
        """かかとが丸いまま動いたか：かかとの下半分を固い物として重ねたときのずれ mm（95%）"""
        m = (s.where < .22) & (s.flat[:, 2] < s.floor + 4.2); a, c = s.flat[m], X[m]; A, C = a - a.mean(0), c - c.mean(0); U, _, V = np.linalg.svd(A.T @ C); R = (U @ np.diag([1, 1, np.sign(np.linalg.det(U @ V))]) @ V).T; return float(np.percentile(np.linalg.norm(A @ R.T - C, axis=1), 95) * 10)

    def skin(s, X):
        """皮膚：平らに立った形からの辺の伸び（1mm より長い辺。5%・99%）、裏返った三角の面積 mm2、外へとがった角（いちばん強い6か所の折れの平均 度。指と付け根を除く）"""
        P, Q = s.flat[s.first], X[s.first]; a, c = (np.linalg.norm(v[s.E[:, 0]] - v[s.E[:, 1]], axis=1) for v in (P, Q)); on = a > .1; r = c[on] / a[on]; N = normals(X, s.T, s.g); n = np.cross(X[s.T[:, 1]] - X[s.T[:, 0]], X[s.T[:, 2]] - X[s.T[:, 0]]); A = np.linalg.norm(n, axis=1) / 2; n = n / np.maximum(2 * A, 1e-12)[:, None]; bad = (n[:, None] * N[s.T]).sum(2).min(1) < 0
        T = s.g[s.T]; k = np.concatenate([T[:, [0, 1]], T[:, [1, 2]], T[:, [2, 0]]]); f = np.tile(np.arange(len(T)), 3); o = np.lexsort(np.sort(k, 1).T); k, f = np.sort(k, 1)[o], f[o]; two = np.flatnonzero((k[1:] == k[:-1]).all(1)); i, j = f[two], f[two + 1]; big = np.minimum(A[i], A[j]) > .01; i, j, e = i[big], j[big], k[two][big]; bend = np.degrees(np.arccos(np.clip((n[i] * n[j]).sum(1), -1, 1))); out = ((X[s.T[j]].mean(1) - X[s.T[i]].mean(1)) * n[i]).sum(1) < 0; body = s.toe[s.first][e].max(1) < .5; m = out & body & ~(s.where[s.first][e].max(1) > FRONT + .1)
        return dict(short=float(np.percentile(r, 5)), long=float(np.percentile(r, 99)), folded=float(A[bad].sum() * 100), corner=float(np.sort(bend[m])[-6:].mean()) if m.any() else 0.)


def report(b, side="L", weight=48.):
    """全部測る → (文字の表, 値)。weight: 体重 kg"""
    s = Sole(b, side); out, L = {}, []; L.append(table(s.flat, s.T, s.floor)); L.append("\n接地（素足。片足に体重の半分。つま先立ちは、付け根のふくらみの上に重心）\n　姿勢　　　　　　沈みmm 傾き度 面積cm2 | かかと 真ん中 前 指 % | 最大kPa かかと 前 | 土踏まずmm"); half = weight * 9.81 / 2
    for k in ("平らに立つ", "つま先立ち 30", "つま先立ち 45", "つま先立ち 60"):
        X, J = s.at(*POSES[k], joint=True); q = s.stand(X, half, None if k == "平らに立つ" else J[0] + .4); out[k] = q; L.append(f"　{k:　<9} {q['sink']:5.1f} {q['pitch']:5.1f} {q['area']:6.1f}   | {q['share'][0]:4.0f} {q['share'][1]:4.0f} {q['share'][2]:4.0f} {q['share'][3]:4.0f}   | {q['heel']:4.0f} {q['front']:4.0f}  | {q['arch']:4.1f}")
    L.append("　人（立つ）　　　　　　　　　　　　　|   60    8   28   少  |  139   53\n\n曲げた形\n　姿勢　　　　　　　かかとの丸みのずれmm　皮膚の縮み〜伸び　裏返りmm2　角 度")
    for k, a in POSES.items(): X = s.at(*a); q = dict(heel=s.heel_round(X), **s.skin(X)); out[k + "｜形"] = q; L.append(f"　{k:　<10} {q['heel']:5.1f}　　　　　　 {q['short']:.2f}〜{q['long']:.2f}　　 {q['folded']:5.1f}　　 {q['corner']:4.0f}")
    return "\n".join(L), out, s


def finds(folder, weight=48., b=None):
    """動きの検証（python -m halo.rehearse）に足す「素足」の検査。人物 folder の、靴をはく前の足を動かして測る → [Find の辞書]。
    b: 人物を渡すと、folder を読まずにその足を測る。
    接地：平らに立つ・つま先で立つときの、荷重の割合と圧力。形：限界まで曲げたときの、かかとの丸み・角・裏返り・伸び。寸法：指の長さ"""
    from .rehearse.limits import barefoot
    from .rehearse.probes import BAD, OK, WARN, Find
    from .rehearse.whole import rest
    b = b or barefoot(Path(folder)); L = []
    if b is None:
        from .notes import snapshot_path
        b = pickle.loads(snapshot_path(Path(folder)).read_bytes())["base"]
    def put(what, name, v, unit, state, text, cause=""): L.append(Find("素足", what, name, 0, "素足", round(float(v), 2), unit, state, text, cause=cause).dict())
    judge = lambda v, warn, bad: OK if v <= warn else WARN if v <= bad else BAD; side = {"L": "左", "R": "右"}; half = weight * 9.81 / 2
    for k in "LR":
        s = Sole(b, k); w = side[k]; t = toes(s.flat, s.T, s.floor)[1]; X = s.at(0, 0); q = s.stand(X, half); area = q["area"]
        if len(t) != 5: put("指の長さ", f"平らに立つ（{w}）", 1, "割", WARN, f"{w}足の指が {len(t)}本しか見分けられない", "指の間が閉じている")
        else:
            r = t[:, 0] / t[0, 0]; i = int(np.abs(r - HUMAN).argmax()); v = abs(r[i] - HUMAN[i])
            if t[0, 0] < .12 * s.long or r.max() > 1.25: put("指の長さ", f"平らに立つ（{w}）", 1, "割", WARN, f"{w}足は、足の裏に指の付け根のしわが無く、指の長さを測れない", "足の裏に指の形が無い")
            else: put("指の長さ", f"平らに立つ（{w}）", v, "割", judge(v, .10, .20), f"{w}足の{NAMES[i]}の長さが、親指を1として {r[i]:.2f}（人は {HUMAN[i]:.2f}）", "足の形（foot の shape）")
            i = int(np.abs(t[:, 1] - TIPS).argmax()); v = abs(t[i, 1] - TIPS[i]); put("指先の位置", f"平らに立つ（{w}）", v, "%", judge(v, 3, 7), f"{w}足の{NAMES[i]}の先が、足の長さの {t[i, 1]:.0f}% の所にある（見本は {TIPS[i]:.0f}%）", "足の形（foot の shape）")
        v = q["arch"]; put("土踏まず", f"平らに立つ（{w}）", v, "mm", OK if v > 8 else WARN if v > 3 else BAD, f"平らに立つと、{w}足の土踏まずが床から {v:.0f}mm 浮く"); v = abs(q["share"][0] - 60); put("荷重の割合", f"平らに立つ（{w}）", v, "%", judge(v, 16, 28), f"平らに立つと、{w}足のかかとに {q['share'][0]:.0f}% 乗る（人は約 60%）", "かかとと付け根の高さがそろっていない")
        for n in ("平らに立つ", "つま先立ち 30", "つま先立ち 45", "つま先立ち 60"):
            X, J = s.at(*POSES[n], joint=True); q = s.stand(X, half, None if n == "平らに立つ" else J[0] + .4); v = q["peak"]; put("接地の圧力", f"{n}（{w}）", v, "kPa", judge(v, 180, 300), f"{n}で、{w}足の床に着く所が {q['area']:.0f}cm² しかなく、圧力が {v:.0f}kPa に集まる" if v > 180 else f"{n}で、{w}足は {q['area']:.0f}cm² が床に着く（圧力の最大 {v:.0f}kPa）", "床に着く面が、角や点になっている")
        for n, p in POSES.items():
            X = s.at(min(p[0], rest(b.rig, k)[0] + 55), *p[1:]); q = s.skin(X); h = s.heel_round(X); u = area / 62      # 補正は、もとの形から 55 度まで（人の限界は、平らから約 50 度）
            for what, v, unit, lim, text in (("かかとの丸み", h, "mm", (13, 20), "かかとの丸みが"), ("足の角", q["corner"], "度", (48, 65), "足の外形に角が"), ("足の裏返り", q["folded"] / u, "mm2", (220, 500), "足の皮膚の裏返りが"), ("足の伸び", q["long"], "倍", (2.6, 3.5), "足の皮膚の伸びが")):
                j = judge(v, *lim)
                if j != OK: put(what, f"{n}（{w}）", v, unit, j, f"{n}で、{w}{text} {v:.1f}{unit}", "曲げた形の補正（foot_bend）")
    return L


# ── 図

def sole_map(s, X, q, size=(300, 560)):
    """足の裏から見た圧力の図（親指が左）"""
    from PIL import Image, ImageDraw
    k = min(size[0] / 11., size[1] / (s.long + 2)); im = Image.new("RGB", size, (245, 246, 250)); D = ImageDraw.Draw(im); P = np.stack([size[0] / 2 + (X[:, 1]) * k, size[1] - (X[:, 0] - X[:, 0].min() + 1) * k], 1); n = np.cross(X[s.T[:, 1]] - X[s.T[:, 0]], X[s.T[:, 2]] - X[s.T[:, 0]])[:, 2]; low = X[s.T].mean(1)[:, 2]
    for t in np.argsort(-low):
        if n[t] >= 0 or low[t] > X[:, 2].min() + 6: continue
        v = min(q["press"][t] / 140, 1); c = (np.array([226, 228, 236]) * (1 - min(v * 6, 1)) + np.array([90, 170, 230]) * min(v * 6, 1)) if v < 1 / 6 else np.array([90, 170, 230]) * (1 - (v - 1 / 6) * 1.2) + np.array([235, 60, 50]) * (v - 1 / 6) * 1.2; c = tuple(int(x) for x in np.clip(c, 0, 255)); D.polygon([tuple(P[i]) for i in s.T[t]], fill=c, outline=c)
    x, y = size[0] / 2 + q["point"][1] * k, size[1] - (q["point"][0] - X[:, 0].min() + 1) * k; D.ellipse((x - 5, y - 5, x + 5, y + 5), fill=(30, 30, 40)); return np.asarray(im)


def main(argv=None):
    p = argparse.ArgumentParser(prog="python -m halo.foot_move", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter); p.add_argument("project"); p.add_argument("--side", choices="LR", default="L"); p.add_argument("--weight", type=float, default=48.); p.add_argument("--sheet"); p.add_argument("--film"); a = p.parse_args(argv)
    from .notes import folder_of, snapshot_path
    f = Path(a.project); path = f if f.suffix == ".pkl" else snapshot_path(folder_of(a.project))
    if not path.is_file(): raise SystemExit(f"人物がまだ組まれていません。先に: python -m halo notes {a.project} --build")
    q = pickle.loads(path.read_bytes())
    if f.suffix != ".pkl":
        from .rehearse.limits import barefoot
        b = barefoot(folder_of(a.project)) or q["base"]      # 靴のある作品は、靴をはく前の足で見る（靴の中の肌は、靴の形へ押し込んである）
    else: b = q["base"]
    t, out, s = report(b, a.side, a.weight); print(t)
    if a.sheet or a.film:
        from . import foot_view
        foot_view.draw(q, b, s, out, a.sheet, a.film)


if __name__ == "__main__": sys.stdout.reconfigure(encoding="utf-8"); main()
