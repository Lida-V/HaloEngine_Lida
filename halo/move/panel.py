# Copyright (c) 2026 Lida
"""動きの検証画面。キャラクターの横に、関節の角度・接地・足と床のずれ・関節の力・不合格のコマを、時間をそろえて並べる。

    r = panel.make(stage, plan, "work/move/walk")   # stage: halo.stage.Stage、plan: stage.plan(…)
    → {"images": [カットごとの png], "movie": mp4, "shots": [数値]}

歩き・走りには人の値の帯を重ねる。出どころは画面の下に書く（HUMAN）。"""
from pathlib import Path
import numpy as np
from . import body, check, gait
from .shape import of
from .tools import *
SIDE = {"L": ("#257de0", "左足"), "R": ("#f47230", "右足")}; INK, SUB, LINE, BASE, BAD, BAND = "#191919", "#666666", "#e7e7e7", "#c2c2c2", "#dc3c3d", "#e3e6ec"
JP = {"ankle": "足首", "knee": "ひざ", "hip": "股"}; FAIL = {"ankle": "足首の力", "knee": "ひざの力", "hip": "股の力", "balance": "押す点が足の外", "slide": "足が滑る", "push": "床を押しすぎ", "pull": "床に引かれる", "air": "空中が放物線・回転からずれる", "knee_back": "ひざが逆に曲がる", "jump": "関節が跳ぶ", "inside": "体へめり込む"}
HUMAN = {"walk": (gait.WALK, .59, 5, "人の歩きの帯：ひざは実測15件の中央値（毎秒1.1〜1.2m）、足の傾きは収録536周の中央値。帯の幅 ±5° は見やすさのための目安で、ばらつきの計測値ではない"), "run": (gait.RUN, .35, 8, "人の走りの帯：毎秒 3 m 前後の代表的な形。計測値ではない。帯の幅 ±8° も目安")}
TOP, LEFT = 134, 760   # 右のグラフの上端と左端（画素）


def angles(rig, D):
    """股（腿の前への振り）・ひざ・足首（つま先が上がる向き）の角度 度。横から見た値 {名前: {L/R: (F,)}}。足首は、はだしで真っすぐ立ったときが 0（かかとの高い靴では、立つだけで下向きになる）"""
    F = D[rig.i["Pelvis"]][:, :, 0] * [1, 1, 0]; F = unit(F); r = dict(hip={}, knee=knee_angles(rig, D), ankle={}); pit = of(rig).pitch; tilt = lambda v: np.degrees(np.arctan2((v * F).sum(1), -v[:, 2]))
    for s in "LR":
        U, L, T = (rig.i[f"{n}.{s}"] for n in ("UpperLeg", "LowerLeg", "Foot")); a = tilt(mv(D[U], rig.H[L] - rig.H[U])); b = tilt(mv(D[L], rig.H[T] - rig.H[L])); x = D[T][:, :, 0]; r["hip"][s] = a; r["ankle"][s] = -b - np.degrees(np.arcsin(np.clip(-x[:, 2], -1, 1))) - pit
    return r


def soles(base, rig, D, P, k):
    """靴（無ければ素足）の面のいちばん低い点の、床からの高さ mm {L/R: (F,)}。計算に使った靴底の寸法ではなく、描く形そのものを測る"""
    r = {}
    for s in "LR":
        z = []; names = {f"Foot.{s}", f"Toes.{s}"}
        for p in base.parts.values():
            if p.name in getattr(base, "helpers", ()) or not names & set(p.W): continue
            w = np.stack(list(p.W.values()), 1); own = sum(p.W[n] for n in names if n in p.W); m = own > .5 * w.sum(1)
            if m.sum() < 4: continue
            V = p.V[m]; m2 = V[:, 2] < V[:, 2].min() + .045; V = V[m2]; W = w[m][m2]; W = W / W.sum(1, keepdims=True); q = 0
            for j, n in enumerate(p.W):
                if W[:, j].max() > 1e-4: i = rig.i[n]; q = q + W[None, :, j] * ((V - rig.H[i]) @ D[i][:, 2].T + P[i][:, 2]).T
            z.append(q.min(1))
        r[s] = np.min(z, 0) * k * 1000 if z else None
    return r


def human(kind, touch, fps):
    """人の値を、この動きの着く・離れる時刻に合わせて並べる {名前: {L/R: (F,)}}。着く時刻が2回以上無ければ空"""
    tab, duty, _, _ = HUMAN[kind]; R = gait.R; n = len(touch["L"]); o = {"hip": {}, "knee": {}, "ankle": {}}
    for s in "LR":
        c = np.diff(np.r_[touch[s][0], touch[s]].astype(int)); on, off = np.flatnonzero(c == 1).astype(float), np.flatnonzero(c == -1).astype(float)
        if len(on) < 2: return {}
        T = np.median(np.diff(on)); on = np.r_[on[0] - T * np.arange(int(on[0] / T) + 2, 0, -1), on, on[-1] + T * np.arange(1, int((n - on[-1]) / T) + 3)]; d = np.median([(off[off > a][0] - a) / T for a in on if (off > a).any() and off[off > a][0] - a < T] or [duty]); t = np.arange(n); i = np.searchsorted(on, t, "right") - 1; p = (t - on[i]) / (on[i + 1] - on[i]); p = np.interp(p, [0, d, 1], [0, duty, 1]); a, b, f = (np.interp(p, R, tab[q]) for q in ("theta", "kappa", "phi")); o["hip"][s], o["knee"][s], o["ankle"][s] = a, b, b - a - f
    return o


def kind_of(rep, motion):
    """人の値を重ねる動きか"""
    if isinstance(motion, dict) or motion is None: k = (motion or {}).get("type"); return k if k in HUMAN else None
    return "walk" if "歩き" in str(rep.get("category")) else None


class Shot:
    """1カット分のグラフ。時間の軸は全部の段で同じ"""
    def __init__(s, stage, m, i, fps, size, motion):
        from ..film.video import font
        s.fps, s.size, s.font = fps, size, font; a, b = m.cuts[i]; s.a, s.n = a, b - a; sl = slice(a, b); rig, base = stage.rig, stage.base; s.rep, s.ser = m.report["shots"][i], m.series[i]; D, P = m.D[:, sl], m.P[:, sl]; s.touch = {k: v[sl] for k, v in m.touch.items()}; s.ang = angles(rig, D); s.sole = soles(base, rig, D, P, stage.scale); s.kind = kind_of(s.rep, motion); s.ref = human(s.kind, s.touch, fps) if s.kind else {}; s.pitch = of(rig).pitch; s.t = np.arange(s.n) / fps; s.bad = {k: v[:s.n] for k, v in s.ser["bad"].items()}; s.any = np.any(list(s.bad.values()), 0) if s.bad else np.zeros(s.n, bool); s.name = s.rep.get("name") or {"walk": "歩き", "run": "走り", "turn": "向きを変える", "jump": "跳躍", "spin": "回転", "idle": "立ち"}.get(s.rep["motion"] if isinstance(s.rep["motion"], str) else "", str(s.rep["motion"])); s.image = s._draw()
    def numbers(s):
        g = np.concatenate([v[s.touch[k]] for k, v in s.sole.items() if v is not None and s.touch[k].any()] or [np.zeros(1)]); q = s.rep["numbers"]
        o = dict(result=s.rep["result"], issues=s.rep["issues"], sole_gap_mm=[round(float(g.min()), 1), round(float(g.max()), 1)], slide_mm_max=q["foot_slide_mm_max"], force=q["joint_force_Nm_per_kg"], limit=body.LIMIT, heel_lift_deg=round(s.pitch, 1), angle_deg={k: [round(float(min(x.min() for x in v.values()))), round(float(max(x.max() for x in v.values())))] for k, v in s.ang.items()}, bad_frames={k: np.flatnonzero(v).tolist() for k, v in s.bad.items()})
        if s.rep.get("knee"): o["knee"] = s.rep["knee"]
        if s.ref: o["off_from_human_deg"] = {k: round(float(np.sqrt(np.mean([(s.ang[k][x] - s.ref[k][x]) ** 2 for x in "LR"]))), 1) for k in s.ref}
        return o
    def worst(s):
        """静止画で見せるコマ。不合格の項目がいちばん重なるコマ、無ければまん中あたりの着地"""
        if s.any.any(): c = np.sum(list(s.bad.values()), 0) + .01 * np.max(list(s.ser["force"].values()), 0)[:s.n]; return int(c.argmax())
        c = np.flatnonzero(np.diff(s.touch["L"].astype(int)) == 1) + 1; return int(c[np.argmin(np.abs(c - s.n / 2))]) if len(c) else s.n // 2
    def x(s, f): return s.x0 + (s.x1 - s.x0) * np.asarray(f, float) / max(s.n - 1, 1)
    def _draw(s):
        from PIL import Image, ImageDraw
        W, H = s.size; z = 2; im = Image.new("RGB", ((W - LEFT) * z, H * z), "#ffffff"); d = ImageDraw.Draw(im); F = lambda q: s.font(q * z); s.x0, s.x1 = 128, W - LEFT - 34; text = lambda x, y, t, q=15, c=INK, an="la": d.text((x * z, y * z), t, font=F(q), fill=c, anchor=an); line = lambda p, c, w: d.line([(float(x) * z, float(y) * z) for x, y in p], fill=c, width=int(w * z), joint="curve")
        ok = s.rep["result"]; q = s.rep["numbers"]; motion = s.rep["motion"]; tag = {"合格": "#006c10", "注意": "#8a5a00"}.get(ok, BAD); text(24, 20, s.name, 26); w = d.textlength(s.name, F(26)) / z; text(24 + w + 18, 27, {"合格": "✓ 合格", "注意": "! 注意（元の動きが速い）"}.get(ok, "× 不合格"), 19, tag); cy = s.rep.get("cycle")
        note = "；".join(s.rep["issues"]) or "検査した項目はすべて目安の中"; note += f"　歩幅 {cy['stride_m']} m・1周 {cy['period_s']} 秒" if cy and s.kind else ""; kn = s.rep.get("knee"); note += f"　ひざ {kn['load']:.0f}→{kn['low']:.0f}→{kn['swing']:.0f}°（人 " + "→".join(f"{a}〜{b}" for a, b in kn["human"].values()) + "°）" if kn else ""; note = note if d.textlength(note, F(14)) / z < W - LEFT - 48 else s._cut(d, note, F(14), (W - LEFT - 48) * z); text(24, 60, note, 14, SUB)
        lx = 24
        for sd in "LR": d.rounded_rectangle([lx * z, 93 * z, (lx + 22) * z, 98 * z], 2 * z, fill=SIDE[sd][0]); text(lx + 28, 86, SIDE[sd][1], 14, SUB); lx += 96
        if s.ref: d.rectangle([lx * z, 89 * z, (lx + 22) * z, 101 * z], fill=BAND); text(lx + 28, 86, "人の値（左右それぞれの着く・離れる時期に合わせる）", 14, SUB)
        rows = [("deg", "hip", 108), ("deg", "knee", 108), ("deg", "ankle", 108), ("touch", None, 46), ("gap", None, 78), ("force", "ankle", 100), ("force", "knee", 100), ("force", "hip", 100), ("bad", None, 34 + 17 * max(len(s.bad) - 1, 0))]; foot = 74; room = H - TOP - foot; gap = 10; k = (room - gap * (len(rows) - 1)) / sum(r[2] for r in rows); y = TOP; s.top = TOP; s.rows = {}; step = next(q for q in (.1, .2, .25, .5, 1, 2, 5, 10) if s.n / s.fps / q <= 12)
        for kind, name, h in rows:
            h = h * k; y0, y1 = y, y + h; s.rows[(kind, name)] = (y0, y1); [line([(s.x(g * s.fps), y0), (s.x(g * s.fps), y1)], LINE, .6) for g in np.arange(0, (s.n - 1) / s.fps + 1e-6, step)]
            if kind in ("deg", "force", "gap"):
                S = {"deg": lambda: s.ang[name], "force": lambda: {x: s.ser["force"][f"{name}.{x}"][:s.n] for x in "LR"}, "gap": lambda: {x: v for x, v in s.sole.items() if v is not None}}[kind](); allv = np.concatenate([np.where(s.touch[x], v, 0) if kind == "gap" else v for x, v in S.items()] + [v for v in (s.ref.get(name, {}) if kind == "deg" else {}).values()] or [np.zeros(1)])
                if kind == "force": lo, hi, tk = 0., max(body.LIMIT[name] * 1.18, float(allv.max()) * 1.08), [0, 2, 4, 6, 8]
                elif kind == "gap": lo, hi = min(-6., float(allv.min()) * 1.15), max(6., float(allv.max()) * 1.15); tk = [-5, 0, 5] if hi - lo < 25 else [0, 20 * round(hi / 40), 20 * round(lo / 40)]
                else: lo, hi = float(allv.min()) - 6, float(allv.max()) + 6; st = 20 if hi - lo < 90 else 40; tk = np.arange(np.ceil(lo / st) * st, hi, st)
                Y = lambda v: y1 - (np.clip(v, lo, hi) - lo) / (hi - lo) * (y1 - y0)
                for v in tk:
                    if lo <= v <= hi: line([(s.x0, Y(v)), (s.x1, Y(v))], BASE if v == 0 else LINE, .8); text(s.x0 - 7, Y(v), f"{v + 0.:.0f}".replace("-0", "0") if abs(v) < .5 else f"{v:.0f}", 12, SUB, "rm")
                if kind == "deg" and s.ref:
                    e = HUMAN[s.kind][2]
                    for x in "LR": r = s.ref[name][x]; j = np.arange(s.n); d.polygon([(float(s.x(f)) * z, float(Y(v)) * z) for f, v in zip(np.r_[j, j[::-1]], np.r_[r + e, (r - e)[::-1]])], fill=BAND)
                    for v in tk:
                        if lo <= v <= hi: line([(s.x0, Y(v)), (s.x1, Y(v))], BASE if v == 0 else "#dcdfe5", .6)
                if kind == "force": line([(s.x0, Y(body.LIMIT[name])), (s.x1, Y(body.LIMIT[name]))], BAD, 1.4); text(s.x1, Y(body.LIMIT[name]) - 2, f"上限 {body.LIMIT[name]}", 12, BAD, "rb")
                for x, v in S.items():
                    for i, j in (runs(s.touch[x]) if kind == "gap" else [(0, s.n)]):
                        p = [(s.x(f), Y(v[f])) for f in range(i, j)]
                        if len(p) > 1: line(p, SIDE[x][0], 2)
                        elif p: r = 2; d.ellipse([(float(p[0][0]) - r) * z, (float(p[0][1]) - r) * z, (float(p[0][0]) + r) * z, (float(p[0][1]) + r) * z], fill=SIDE[x][0])
                t, u = {"deg": (f"{JP.get(name, '')}の角度", {"hip": "前 +／後ろ −", "knee": "曲げ +", "ankle": "つま先上 +／下 −"}.get(name, "")), "force": (f"{JP.get(name, '')}の力", "Nm/kg"), "gap": ("足と床のずれ", "mm・浮き +")}[kind]; text(12, (y0 + y1) / 2 - 17, t, 14); text(12, (y0 + y1) / 2 + 3, u, 11, SUB)
            elif kind == "touch":
                text(12, (y0 + y1) / 2 - 9, "接地", 14)
                for r, x in enumerate("LR"):
                    yy = y0 + (y1 - y0) * (.27 + .46 * r); line([(s.x0, yy), (s.x1, yy)], LINE, .8)
                    for i, j in runs(s.touch[x]): d.rounded_rectangle([float(s.x(i)) * z, (yy - 7) * z, float(s.x(min(j, s.n - 1))) * z, (yy + 7) * z], 4 * z, fill=SIDE[x][0])
                    text(s.x0 - 7, yy, "左右"[r], 12, SUB, "rm")
            else:
                text(12, y0 + 6, "不合格のコマ", 14)
                if not s.bad: text(s.x0, y0 + 6, "なし" if ok == "合格" else "コマで示せる項目なし", 14, SUB)
                for r, (e, v) in enumerate(s.bad.items()):
                    yy = y0 + (y1 - y0) * (r + .5) / len(s.bad); line([(s.x0, yy), (s.x1, yy)], LINE, .8)
                    for i, j in runs(v): d.rounded_rectangle([(float(s.x(i)) - 2) * z, (yy - 6) * z, (float(s.x(j - 1)) + 2) * z, (yy + 6) * z], 2 * z, fill=BAD)
                    text(s.x1, yy - 1, FAIL[e], 12, INK, "rm")
            y = y1 + gap
        s.low = y - gap
        for g in np.arange(0, (s.n - 1) / s.fps + 1e-6, step): text(s.x(g * s.fps), s.low + 4, f"{g:g}" + ("秒" if g == 0 else ""), 12, SUB, "ma")
        if s.any.any() and s.rep["issues"]:   # 不合格のコマは、全部の段を薄い赤で通す
            ov = Image.new("RGB", im.size, "#ffd9d9"); mk = Image.new("L", im.size, 0); md = ImageDraw.Draw(mk); [md.rectangle([(float(s.x(i)) - 2) * z, s.top * z, (float(s.x(j - 1)) + 2) * z, s.low * z], fill=70) for i, j in runs(s.any)]; im.paste(ov, mask=mk)
        d = ImageDraw.Draw(im); foot = [HUMAN[s.kind][3] if s.ref else None, "角度は横から見た値。足首の 0 は、はだしの立ち姿" + (f"（この靴は、立つだけで {s.pitch:.0f}° 下向き）" if s.pitch > 1 else "") + f"。力は {body.HOLD:g} 秒以上続いた高さで判定（それより短い山は、筋でなく骨と軟らかい組織が受ける）"]
        for r, t in enumerate([t for t in foot if t]): d.text((12 * z, (H - 44 + 19 * r) * z), s._cut(d, t, F(12), (W - LEFT - 24) * z), font=F(12), fill=SUB)
        return np.asarray(im.resize((W - LEFT, H), Image.LANCZOS))
    @staticmethod
    def _cut(d, t, f, w):
        if d.textlength(t, f) <= w: return t
        while t and d.textlength(t + "…", f) > w: t = t[:-1]
        return t + "…"
    def at(s, f):
        """f コマ目の線を入れたグラフ"""
        from PIL import Image, ImageDraw
        im = Image.fromarray(s.image); d = ImageDraw.Draw(im); x = float(s.x(f)); d.line([(x, s.top - 4), (x, s.low)], fill=INK, width=2); t = f"{f / s.fps:.2f}秒・{f}コマ"; q = s.font(13); w = d.textlength(t, q); a = min(max(x - w / 2, s.x0), s.x1 - w); d.rectangle([a - 5, s.top - 24, a + w + 5, s.top - 5], fill="#ffffff"); d.text((a, s.top - 23), t, font=q, fill=INK); return np.asarray(im)


def floor(stage):
    """床の無い舞台に敷く、20cm の市松の床"""
    from ..core.geom import Material, make
    g = np.arange(-60, 61) * .2; V, F, C = [], [], []
    for i in range(120):
        for j in range(120): n = len(V); V += [[g[i], g[j], 0], [g[i + 1], g[j], 0], [g[i + 1], g[j + 1], 0], [g[i], g[j + 1], 0]]; F.append((n, n + 1, n + 2, n + 3)); C += [[.70, .74, .82] if (i + j) % 2 else [.82, .85, .90]] * 4
    return make("panel.floor", V, F, [Material("panel.floor", (1, 1, 1), "world", vcol=True, ink=0.)], orient=False, col=np.array(C, float))


def bones(stage, P, f, im, view, proj):
    """脚の骨を、グラフと同じ色で重ねる（スカートで脚が見えなくても、形を確かめられる）"""
    from PIL import Image, ImageDraw
    rig = stage.rig; h, w = im.shape[:2]; z = 2; pic = Image.fromarray(im).convert("RGB").resize((w * z, h * z)); d = ImageDraw.Draw(pic); M = np.asarray(P.root[f]); sh = of(rig)
    for s in "RL":
        i = [rig.i[f"{n}.{s}"] for n in ("UpperLeg", "LowerLeg", "Foot", "Toes")]; X = [P.P[j, f] for j in i]; A, D = X[2], P.D[i[2], f]; X += [X[3] + P.D[i[3], f] @ np.array([sh.tip - sh.ball, 0, 0]), A + D @ np.array([sh.heel, 0, -sh.ankle])]; q = []
        for x in X: c = proj @ np.r_[(view @ np.r_[M[:3, :3] @ x + M[:3, 3], 1])[:3], 1]; q.append(((c[0] / c[3] * .5 + .5) * w * z, (.5 - c[1] / c[3] * .5) * h * z))
        for a, b in ((0, 1), (1, 2), (2, 3), (3, 4), (2, 5)): d.line([q[a], q[b]], fill="#ffffff", width=5 * z); d.line([q[a], q[b]], fill=SIDE[s][0], width=3 * z)
        for a in q[:4]: d.ellipse([a[0] - 4 * z, a[1] - 4 * z, a[0] + 4 * z, a[1] + 4 * z], fill=SIDE[s][0], outline="#ffffff", width=z)
    return np.asarray(pic.resize((w, h), Image.LANCZOS))


def picture(stage, P, f, yaw, size):
    """左の絵。上：全身（横から少し斜め）、下：足元の寄り（真横）"""
    from ..core.render import orbit, perspective
    from ..film import frame_of
    R, k = stage.R, stage.scale; R.pose(stage.base, P.D, P.P, f, P.root[f], frame_of(P.w, f)); H = stage.base.height * k; hc = stage.point(P, f, "head_center"); hip = P.A["hips"][f]; ground = P.root[f][2, 3]; low = min(P.A[n][f][2] for n in ("foot_l", "foot_r")); o = []
    lift = max(0., low - ground - .12 * H); fl = np.array([np.floor(hip[0] / .2) * .2, np.floor(hip[1] / .2) * .2, ground])
    for c, a, el, dist, fov, sz in ((np.array([hip[0], hip[1], ground + .50 * H + lift]), yaw - 22, 5, 3.75 * H, 24, (size[0], size[1] * 2 // 3)), (np.array([hip[0], hip[1], ground + .115 * H]), yaw, 2, 3.2 * H, 15, (size[0], size[1] - size[1] * 2 // 3))):
        e, v = orbit(c, a, el, dist); o.append(R.frame(v, perspective(fov, sz[0] / sz[1]), stage.sky, dict(stage.look, bloom=0.), sz, head=hc, focus=P.A["body"][f], vignette=0.)); o[-1] = bones(stage, P, f, o[-1], v, perspective(fov, sz[0] / sz[1]))
    im = np.concatenate(o, 0); im[size[1] * 2 // 3 - 1:size[1] * 2 // 3 + 1] = 255; return im


def make(stage, plan, path, size=(1920, 1080), movie=True, at=None, step=1, yaw=None):
    """検証画面を作る。path: 出力の名前（拡張子なし。<path>_1.png …、<path>.mp4）。at: 静止画の時刻（カットの頭から秒。省くと、不合格がいちばん重なるコマか、まん中の着地）
    step: 動画を何コマおきに描くか。yaw: 見る向き（省くと、進む向きの左の真横）。戻り値 {"images", "movie", "shots"}"""
    from .. import move
    from ..film import video
    if stage.base is None: raise ValueError("人物がいないので、動きの検証画面は作れません")
    wind = stage.spec["world"].get("wind"); wind = wind if wind and wind["speed"] > 0 else None; q = [{k: v for k, v in s.items() if k != "look_at_camera"} for s in plan.shots]; m = move.solve(stage.rig, stage.base.chains, q, plan.fps, stage.scale, wind=wind, base=stage.base, do_sway=False)   # 揺れを除いた体の動き。plan で解いた物が保存から返る
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True); S = [Shot(stage, m, i, plan.fps, size, s.get("motion")) for i, s in enumerate(plan.shots)]; stage._ensure_scene(); own = stage.world is None
    if own: stage.R.add(floor(stage))
    def full(s, f): y = (90 + float(plan.shots[S.index(s)].get("turn", 0))) if yaw is None else yaw; return np.concatenate([picture(stage, plan, s.a + f, y, (LEFT, size[1])), s.at(f)], 1)
    try:
        from PIL import Image
        images = []
        for i, s in enumerate(S): f = s.worst() if at is None else int(np.clip(round(at * plan.fps), 0, s.n - 1)); p = path.with_name(f"{path.name}_{i + 1}.png"); Image.fromarray(full(s, f)).save(p); images.append(str(p))
        out = str(video.write(path.with_name(path.name + ".mp4"), (full(s, f) for s in S for f in range(0, s.n, step)), plan.fps / step)["path"]) if movie else None
    finally:
        if own: stage._cleared = True   # 足した床を、次に描くときに外す
    return dict(images=images, movie=out, shots=[dict(name=s.name, **s.numbers()) for s in S])
