# Copyright (c) 2026 Lida
"""設定画のシートを今の頭へ合わせ、絵の線を立体の線にする。

作品の hair_marks.json に、頭のシートごとの目印を書く（値はコマの中の割合 0〜1。縦は上から）。
  {"pair16": {"front": {"view": 0, "eye": .459, "chin": .635, "x": .493},      正面のコマ。瞳の中心の高さ、あご先の高さ、顔の中心の横位置
              "side":  {"view": 2, "eye": .427, "chin": .592, "nose": .708},    真横のコマ。鼻先の横位置
              "legend": {"前髪": "#00ffff", …, "目": "#0000ff"}},              色分けの絵の色
   "tilt16": {"like": "pair16"}}                                            同じ手順で作ったシートは、目印を借りる
いくつかあるとき、自動の検査の基準にするシートに "main": true を書く。
絵は向きごとに大きさが少し違うので、正面と真横の縮尺を別々に決め、間の向きはなめらかにつなぐ。
左右の位置もコマごとにずれている。瞳の見えるコマは瞳で、見えないコマは頭まわりの髪の丸みで合わせる（shift に、動かした量 mm を残す）。"""
import json
from pathlib import Path
import numpy as np
HAIR = ("前髪", "横髪", "後ろ髪", "編み込み")


def rgb(h): return np.array([int(h[i:i + 2], 16) for i in (1, 3, 5)])


class Art:
    def __init__(s, folder, landmarks):
        s.folder = Path(folder); s.lm = {k: np.asarray(v, float) for k, v in landmarks.items() if np.shape(v) == (3,)}; f = s.folder / "hair_marks.json"; s.marks = json.loads(f.read_text("utf8")) if f.exists() else {}; s.im, s.cam, s.bulk_ = {}, {}, {}
        for n, q in s.marks.items():
            r = s.marks.get(q["like"], {}) if "like" in q else q
            if not {"front", "side"} <= set(r): raise ValueError(f"hair_marks.json の {n}：front と side の目印が要ります")

    def ref(s, sheet): q = s.marks[sheet]; return dict(s.marks[q["like"]], **{k: v for k, v in q.items() if k != "like"}) if "like" in q else q
    def spec(s, sheet): return json.loads((s.folder / "design" / f"{sheet}.json").read_text("utf8"))

    def tile(s, sheet, i, kind=None, px=512):
        """1コマ (px,px,3)"""
        from PIL import Image
        k = (sheet, kind, px)
        if k not in s.im:
            Image.MAX_IMAGE_PIXELS = None; n = s.spec(sheet)["cols"]; s.im[k] = np.asarray(Image.open(s.folder / "design" / f"{sheet}{'_' + kind if kind else ''}.png").convert("RGB").resize((n * px,) * 2, Image.NEAREST if kind == "parts" else Image.LANCZOS)), n
        a, n = s.im[k]; return a[i // n * px:(i // n + 1) * px, i % n * px:(i % n + 1) * px]

    def mask(s, sheet, i, names, px=512):
        g = s.ref(sheet).get("legend", {}); a = s.tile(sheet, i, "parts", px).astype(int); return np.any([np.abs(a - rgb(g[n])).max(2) < 48 for n in names if n in g] or [np.zeros((px, px), bool)], 0)

    def cams(s, sheet):
        """今の頭へ合わせたカメラの一覧 dict(o, r, u, n, h, yaw, pitch)"""
        if sheet in s.cam: return s.cam[sheet]
        q = s.ref(sheet); C = s.spec(sheet)["cams"]; f, d = q["front"], q["side"]; up = s.lm["eye"][2] - s.lm["chin"][2]; H0, H2 = up / (f["chin"] - f["eye"]), up / (d["chin"] - d["eye"]); side_ = {}; ax = np.array([s.lm["nose"][0] - (d["nose"] - .5) * H2, -(f["x"] - .5) * H0]); out, off = [], {}
        eye = s.lm["eye"] - [.004, 0, 0]
        for i, c in enumerate(C):
            y, p = np.radians([c["yaw"], c.get("pitch", 0)]); n = np.array([np.cos(y) * np.cos(p), -np.sin(y) * np.cos(p), np.sin(p)]); r = np.array([np.sin(y), np.cos(y), 0.]); u = np.cross(n, r); H = H0 + (H2 - H0) * np.sin(y) ** 2; m = s.mask(sheet, i, ("目",)); m[int(.62 * len(m)):] = False; A = np.array([ax[0], ax[1], eye[2]]); k = None
            if m.sum() > 25:      # 瞳の高さで合わせる。片方しか見えない向きは、手前の瞳
                yy = np.argwhere(m)[:, 0]; near = np.sign(-np.sin(y)) if abs(np.sin(y)) > .5 else 0; E = eye * [1, near, 1]; k = float(E @ u - (.5 - ((yy.min() + yy.max()) / 2 + .5) / len(m)) * H); off.setdefault(round(np.degrees(p)), []).append(k - A @ u); side_[i] = s._pupil(m, E, eye, r, u, n, H, i, d['view'])
            out.append(dict(yaw=c["yaw"], pitch=c.get("pitch", 0), r=r, u=u, n=n, h=float(H), A=A, z=k))
        for c in out:
            z = c.pop("z"); A = c.pop("A"); L = off.get(round(c["pitch"])) or [0.]; z = A @ c["u"] + float(np.median(L)) if z is None else z; c["o"] = c["r"] * (A @ c["r"]) + c["u"] * z
        s.shift = {i: 0. for i in range(len(out))}; s.cam[sheet] = out
        for i, x in side_.items():
            if x is not None and i not in (f["view"], d["view"]): t = x - out[i]["o"] @ out[i]["r"]; out[i]["o"] = out[i]["o"] + out[i]["r"] * t; s.shift[i] = t * 1000
        back = []
        for i, c in enumerate(out):      # 真後ろは瞳が見えないので、髪の左右のまん中を体のまん中へ合わせる
            if c["n"][0] > -.985: continue
            m = np.argwhere(s.mask(sheet, i, ("後ろ髪",))); y = np.unique(m[:, 0]); L = [(m[m[:, 0] == v, 1].min(), m[m[:, 0] == v, 1].max()) for v in y[::4]] if len(y) > 40 else []
            if L: t = c["o"] @ c["r"] + (float(np.median(np.mean(L, 1)) + .5) / 512 - .5) * c["h"]; c["o"] = c["o"] - c["r"] * t; s.shift[i] = -t * 1000; back.append(i)
        s.sure = {f["view"], d["view"], *(i for i, x in side_.items() if x is not None), *back}; return out

    @staticmethod
    def _pupil(m, E, eye, r, u, n, H, i, side):
        """瞳の左右の位置から、コマの中心が体のどこを写しているか（右へ m）。両目が見える向きだけ。真横に近いと、瞳は細くて当てにならない"""
        import cv2
        if abs(n[1]) > .8: return None
        c, l, st, ce = cv2.connectedComponentsWithStats(m.astype(np.uint8)); k = [j for j in range(1, c) if st[j, 4] > 25]
        if len(k) < 2: return None
        k = sorted(k, key=lambda j: -st[j, 4])[:2]; x = np.mean([(st[j, 0] + st[j, 2] / 2) / len(m) for j in k]); return float((eye * [1, 0, 1]) @ r - (x - .5) * H)

    # ---- コマの割合 (横, 縦) ⇔ 平面（右へ, 上へ） m
    def plane(s, sheet, i, xy): c = s.cams(sheet)[i]; xy = np.asarray(xy, float); return np.stack([c["o"] @ c["r"] + (xy[..., 0] - .5) * c["h"], c["o"] @ c["u"] + (.5 - xy[..., 1]) * c["h"]], -1)
    def flat(s, sheet, i, P): c = s.cams(sheet)[i]; X = np.asarray(P) - c["o"]; return np.stack([.5 + X @ c["r"] / c["h"], .5 - X @ c["u"] / c["h"]], -1)

    def bulk(s, sheet):
        """髪のかさ：高さごとの、前・後ろ・半幅。正面と真横の外形から。飾りで欠けた前の線は、外へふくらんだ1本の弧でまたぐ"""
        if sheet in s.bulk_: return s.bulk_[sheet]
        import cv2
        from scipy.spatial import ConvexHull
        q = s.ref(sheet); i, j = q["front"]["view"], q["side"]["view"]; k = np.ones((5, 5), np.uint8); op = lambda m: cv2.morphologyEx(m.astype(np.uint8), cv2.MORPH_OPEN, k) > 0; a, b, c = op(s.mask(sheet, i, HAIR[:3])), op(s.mask(sheet, j, HAIR[:2])), op(s.mask(sheet, j, HAIR[2:])); px = len(a); row = (np.arange(px) + .5) / px
        def edge(m, v, side):
            y = np.flatnonzero(m.any(1)); x = np.array([(np.flatnonzero(m[r])[0 if side < 0 else -1] + .5) / px for r in y]); return s.plane(sheet, v, np.c_[x, row[y]])[::-1]
        L, R, F, B = edge(a, i, -1), edge(a, i, 1), edge(b, j, 1), edge(c, j, -1); lo, hi = max(R[0, 1], F[0, 1], B[0, 1]), min(R[-1, 1], B[-1, 1]); Z = np.linspace(lo, hi, 120); at = lambda E: np.interp(Z, E[:, 1], E[:, 0]); sm = lambda v, w=4: np.convolve(np.pad(v, w, "edge"), np.ones(2 * w + 1) / (2 * w + 1), "valid"); fr = sm(at(F)); k = Z > s.lm["eye"][2] - .004
        if k.sum() > 8: P = np.c_[Z[k], fr[k]]; h = ConvexHull(np.r_[P, [[P[0, 0], -1], [P[-1, 0], -1]]]).vertices; h = np.sort(h[h < len(P)]); fr[k] = sm(np.interp(Z[k], P[h, 0], P[h, 1]), 6)
        s.bulk_[sheet] = dict(z=Z, front=fr, back=sm(at(B)), half=sm(np.maximum(at(R), -at(L)))); return s.bulk_[sheet]

    def dome(s, sheet, head, low=-35.):
        """頭まわりの髪のかさ：頭の中心から向き D (n,3) に見た、髪の外の面までの半径 m を返す関数。全部の向きのコマの外形から、なめらかな面を1枚求める（左右は同じとみなす）。
        飾りで隠れた所は、外形に数えず、ほかの向きと、なめらかさで決まる"""
        k = ("dome", sheet)
        if k in s.bulk_: return s.bulk_[k]
        C, px, P, v, view = head.C, 1024, [], [], []; T = np.radians(np.arange(low, 181 - low, 4)); g = np.arange(.06, .22, .0005)
        def basis(D): x, y, z = np.asarray(D).T; y = y * y; return np.stack([np.ones_like(x), x, z, x * x, x * z, z * z, y, x ** 3, x * x * z, x * z * z, z ** 3, x * y, z * y, x ** 4, x ** 3 * z, x * x * z * z, x * z ** 3, z ** 4, x * x * y, z * z * y, x * z * y], 1)
        for i, c in enumerate(s.cams(sheet)):
            if abs(c["pitch"]) > 1: continue
            m = s.mask(sheet, i, HAIR[:3], px); bg = s.tile(sheet, i, "parts", px).max(2) < 48; D = np.cos(T)[:, None] * c["r"] + np.sin(T)[:, None] * c["u"]
            for d in D:
                f = np.clip((s.flat(sheet, i, C + d * g[:, None]) * px).astype(int), 0, px - 1); h = np.flatnonzero(m[f[:, 1], f[:, 0]])
                if len(h) and h[-1] + 6 < len(g) and bg[f[h[-1] + 3:h[-1] + 7, 1], f[h[-1] + 3:h[-1] + 7, 0]].all(): P.append(d); v.append(g[h[-1]]); view.append(i)
        if len(v) < 60: raise ValueError(f"{sheet}：髪の外形が足りず、かさを読めません（{len(v)} 点）")
        cam = s.cams(sheet); P, view = np.array(P), np.array(view); D = np.zeros((len(v), len(cam))); D[np.arange(len(v)), view] = [d @ cam[i]["r"] for d, i in zip(P, view)]      # コマごとの左右のずれも、一緒に解く
        A, v = np.concatenate([basis(P), D], 1), np.array(v); w = np.ones(len(v)); H = np.diag([0.] + [.02] * 6 + [.3] * 14 + [60. if i in s.sure else .02 for i in range(len(cam))])
        for _ in range(8): c = np.linalg.solve(A.T @ (A * w[:, None]) + H, A.T @ (v * w)); e = v - A @ c; w = 1 / (1 + (e / .004) ** 2)      # 外れた点（羽の根元・飾りの影）は弱める
        for i, t in enumerate(c[21:]):      # 外形が dx だけ右へ写っている → カメラを左へ
            if i not in s.sure: cam[i]["o"] = cam[i]["o"] + cam[i]["r"] * -t; s.shift[i] = float(-t * 1000)
        c = c[:21]; s.bulk_[k] = lambda D: basis(D) @ c; s.dome_error = float(np.median(np.abs(e))); return s.bulk_[k]

    def deepen(s, sheet, i, Q, head, lift=.012):
        """平面の点 Q（右へ, 上へ）に、髪のかさの表面の奥行きを付ける → (n,3)。かさが分からないシートは、頭の面＋lift"""
        c = s.cams(sheet)[i]; Q = np.asarray(Q, float); th = np.linspace(-np.pi, np.pi, 721); ca, sa = np.cos(th), np.sin(th); e = 2 / 2.7; p = lambda v: np.sign(v) * np.abs(v) ** e
        try: b = s.bulk(sheet)
        except Exception: b = None
        out = []
        for a, z in Q:
            if abs(c["pitch"]) > 1: raise ValueError("見下ろし・見上げのコマからは、まだ起こせません。水平の向きのコマを使ってください")
            if b is not None: f, k, h = (np.interp(z, b["z"], b[n]) for n in ("front", "back", "half")); x0 = (f + k) / 2 if f > k else k; S = np.stack([x0 + (f - x0) * p(ca), h * p(sa)], 1)
            else: d = np.stack([ca, sa, 0 * ca], 1); zz = np.clip(z - head.C[2], -.09, None); r = head.radius(np.array([[x, y, zz] for x, y in zip(ca * .1, sa * .1)]) / np.hypot(.1, zz)) * .1 / np.hypot(.1, zz) + lift; S = head.C[:2] + d[:, :2] * r[:, None]
            q = S @ c["r"][:2]; g = S @ c["n"][:2]; front = g > np.median(g); q, g, S2 = q[front], g[front], S[front]; o = np.argsort(q); q, g = q[o], g[o]; depth = np.interp(np.clip(a, q[0], q[-1]), q, g); base = c["r"] * a + np.array([0, 0, z]); w = np.arange(.22, -.1, -.002); X = base + c["n"] * w[:, None] - head.C; l = np.linalg.norm(X, axis=1); R = head.radius(X / l[:, None]); hit = np.flatnonzero((R > .05) & (l <= R + .006)); depth = max(depth, w[hit[0]]) if len(hit) else depth; out.append(c["r"] * a + c["n"] * depth + np.array([0, 0, z]))
        return np.array(out)
