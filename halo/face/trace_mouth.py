# Copyright (c) 2026 Lida
"""口の線くらべ。見本のコマの口に、同じ向き・大きさの3Dの口の線を重ね、口角と下の縁のずれを mm で出す（trace.py と同じコマの一覧 face/frames.json を使う）。

    python -m halo.face.trace projects/<作品> --mouth [--only n45,joy45] [--base 素体] [--out 図.png] [--plain]

左が見本、右が見本に3Dの線（青）と読み取った見本の口の端（赤い点）を重ねた物。
「回したときの行き来」は、表情のまま正面から真横まで回したときに、口の傾きと高さが行って戻った量（turn）。0 に近いほど、回しても口が動いて見えない。
ずれの向きは、横は ＋が顔の奥の側（画面の外の側）、高さは ＋が上。「奥の下の縁」は、開いた口の、奥の口角といちばん低い所の中ほどの高さで比べる。＋なら、3Dの下唇が前へ出て見える。直す値は look.json の under_lip（makeup.py）。
口の無い線画や、髪・手が口に掛かったコマは読めない（「読めない」と出す）。"""
import numpy as np
WIDE, HIGH = 26., 22.      # 見る範囲の半分 mm


def read(img, c, k):
    """見本の口の画素（まわりの肌より暗い・赤い塊）→ [N,2] 画素。読めなければ None"""
    import cv2
    x0, y0, x1, y1 = (int(round(v)) for v in (c[0] - WIDE * k, c[1] - HIGH * k, c[0] + WIDE * k, c[1] + HIGH * k)); h, w = img.shape[:2]
    if x0 < 0 or y0 < 0 or x1 > w or y1 > h: return None
    a = img[y0:y1, x0:x1].astype(float); near = a[a.shape[0] // 4:-(a.shape[0] // 4), a.shape[1] // 4:-(a.shape[1] // 4)].reshape(-1, 3); skin = np.median(near[near.mean(1) >= np.quantile(near.mean(1), .4)], 0)
    m = (a.mean(2) < skin.mean() - 40) | (a[..., 0] - a[..., 1] > skin[0] - skin[1] + 45); n, lab, st, mid = cv2.connectedComponentsWithStats(cv2.morphologyEx(m.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8)))
    ok = [i for i in range(1, n) if st[i, 4] > .4 * k and st[i, 0] > 0 and st[i, 1] > 0 and st[i, 0] + st[i, 2] < a.shape[1] and st[i, 1] + st[i, 3] < a.shape[0] and abs(mid[i, 1] + y0 - c[1]) < 11 * k]      # 端に触れる塊は、あごの線・髪。閉じた口の線は、まん中が細くて切れることがあるので、同じ高さの塊をまとめる
    if not ok: return None
    top = max(ok, key=lambda i: st[i, 4]); ok = [i for i in ok if abs(mid[i, 1] - mid[top, 1]) < 5 * k and st[i, 4] > .04 * st[top, 4]]; r, q = np.nonzero(np.isin(lab, ok)); return np.c_[q + x0, r + y0].astype(float) if np.ptp(q) > 8 * k else None


def ends(P, s, k):
    """口の点（画素）→ 手前の口角・奥の口角の横、いちばん低い所の高さ、奥の下の縁の横。s は奥が画面の右なら 1"""
    x, y = P[:, 0] * s, P[:, 1]; far, low = P[x.argmax()], y.max(); at = (far[1] + low) / 2; band = np.abs(y - at) < max(.5 * k, 1.); return dict(near=x.min(), far=x.max(), low=low, edge=x[band].max() if band.any() and low - far[1] > 3 * k else np.nan)



BEND = (.12, .3, .5, .7, .88)      # 線の曲がり方を比べる所（手前の口角 0〜奥の口角 1）


def bend(P, s, k):
    """閉じた口の線の点（画素）→ BEND の所の高さ mm（手前の口角から上へ）。口角の位置だけを比べると、両端が下へ巻いた口（へこんで見える）を見逃す。
    3Dの線は、位置合わせの傾きを入れずに渡す（この絵は、斜めの顔で奥の瞳を低く描くが、口は画面に対して水平に描く。傾けて比べると、奥の端が下がって出る）"""
    x = P[:, 0] * s; u = (x - x.min()) / max(np.ptp(x), 1e-9); q = np.arange(0, 1.0001, .02); i = np.clip((u / .02).round().astype(int), 0, 50); n = np.bincount(i, minlength=51); h = np.bincount(i, P[:, 1], 51)[n > 0] / n[n > 0]; h = np.interp(q, q[n > 0], h); return -(np.interp(BEND, q, h) - h[1:3].mean()) / k


def turn(b, mood, gain=1., step=2.):
    """表情 {項目: 値} のまま顔を正面から真横まで回したときの、口の線の動き → {"向き", "傾き"（度。手前の口角から奥の見える端へ、上がりが +）, "手前"・"奥"・"頂点"（高さ mm）, "戻り": {名前: 行き来した量}}。
    見本の絵は、角度ごとに口の高さと傾きが少しずつ違う。1枚ずつ合わせると、回したときに口が傾いたり戻ったりして見える。戻り（上がった合計と下がった合計の小さい方）が 0 に近いほど、同じ口のまま回って見える"""
    from ..film.view import shown
    n, L = 65, b.parts["Mouth.Line"]; O = []; q = np.arange(0, 90.01, step); own = L.V[:, 1]
    for y in q:
        w = mood | {k: float(np.ravel(v)[0]) for k, v in shown(y, 0., mood, None, gain).items()}; V = (L.V + sum((x * L.keys[k] for k, x in w.items() if k in L.keys), 0 * L.V)) * 1000; a = np.radians(y)
        C = V[[*range(n), *range(2 * n, 3 * n), *range(5 * n, 6 * n), *range(7 * n, 8 * n)]].reshape(4, n, 3); i = np.argsort(-own[:n]); C = C[:, i]; M = C.mean(0); u = M @ [np.sin(a), -np.cos(a), 0]; k = int(np.argmax(u)) + 1      # 真横では、見えている手前の半分だけで測る
        O.append((np.degrees(np.arctan2(M[k - 1, 2] - M[0, 2], u[k - 1] - u[0])), M[0, 2], M[k - 1, 2], C[:2].mean(0)[:k, 2].max()))
    O = np.array(O).T; r = dict(zip(("傾き", "手前", "奥", "頂点"), O)); r["戻り"] = {t: round(float(min(np.maximum(d, 0).sum(), np.maximum(-d, 0).sum())), 2) for t, d in ((t, np.diff(v)) for t, v in r.items())}; return {"向き": q} | r


def compare(project, base=None, only=None, fix=True):
    import json
    from pathlib import Path
    from PIL import Image
    from ..film import marks
    from ..film.face import solve
    from ..film.view import shown
    from . import trace
    P_ = Path(project); J = json.loads((P_ / "face/frames.json").read_text("utf8")); b, _ = trace.head(base or f"{P_.name}_face"); nod = trace.nods(b, J["frames"]); L = b.parts["Mouth.Line"]; o = {}
    for n, m in J["frames"].items():
        if (only and n not in only) or (not only and abs(m.get("side", 0)) == 2): continue      # 真横は --side で比べる
        m = {"pitch": nod.get(n, 0.)} | m; v, _, err = trace.place(b, m, fix); mood = {k: float(x) for k, x in solve(m["mood"], marks=marks(b)).items()} if m.get("mood") else {}
        w = mood | ({k: float(x[0]) for k, x in shown(-v[0], m["pitch"], mood).items()} if fix else {}); pose = L.V + sum((x * L.keys[k] for k, x in w.items() if k in L.keys), 0 * L.V); Q = trace.screen(pose, v, m["pitch"]); img = np.asarray(Image.open(P_ / J["folder"] / m.get("file", n + ".png")).convert("RGB")); s = np.sign(v[0]) if abs(v[0]) > 3 else 1.; A = read(img, Q.mean(0), v[2]); r = dict(img=img, view=v, nod=m["pitch"], err=err, lines=Q, art=A, mood=mood, asked=m.get("mood"))
        if A is not None: a, d = ends(A, s, v[2]), ends(Q, s, v[2]); r["mm"] = {t: float((d[k] - a[k]) * g / v[2]) for t, k, g in (("手前の口角", "near", 1), ("奥の口角", "far", 1), ("下の縁の高さ", "low", -1), ("奥の下の縁", "edge", 1))}
        if A is not None and "sad" in (m.get("mood") or {}): z = 65; q = trace.screen(pose, (v[0], 0., *v[2:]), m["pitch"]); r["bend"] = bend(np.concatenate([(q[:z] + q[2 * z:3 * z]) / 2, (q[5 * z:6 * z] + q[7 * z:8 * z]) / 2]), s, v[2]) - bend(A, s, v[2])
        o[n] = r
    return b, o


def picture(R, out, W=420):
    import cv2
    from PIL import Image, ImageDraw
    from ..core import fonts
    f = fonts.font(16, True); O = []
    for n, r in R.items():
        k, Q = r["view"][2], r["lines"]; c, half = Q.mean(0), WIDE * k; z = W / (2 * half); a = np.asarray(Image.fromarray(r["img"]).transform((W, W), Image.AFFINE, (1 / z, 0, c[0] - half, 0, 1 / z, c[1] - half), 3)).copy(); d = a.copy(); at = lambda p: ((np.asarray(p) - c + half) * z * 16).astype(np.int32); N = 65
        [cv2.polylines(d, [at(Q[j * N:(j + 1) * N])], False, (20, 90, 220), 1, cv2.LINE_AA, 4) for j in range(min(8, len(Q) // N))]
        if r["art"] is not None: A = r["art"]; [cv2.circle(d, tuple(int(v) for v in at(A[i])), 60, (215, 30, 35), -1, cv2.LINE_AA, 4) for i in (A[:, 0].argmin(), A[:, 0].argmax(), A[:, 1].argmax())]
        I = Image.fromarray(np.concatenate([np.full((52, 2 * W + 12, 3), 255, np.uint8), np.concatenate([a, np.full((W, 12, 3), 255, np.uint8), d], 1)])); D = ImageDraw.Draw(I); D.text((4, 2), f"{n}　向き {r['view'][0]:+.0f}度・うつむき {r['nod']:+.0f}度", (20, 20, 25), f); D.text((4, 26), "  ".join(f"{t} {v:+.1f}" for t, v in r["mm"].items() if np.isfinite(v)) + " mm" if "mm" in r else "見本の口を読めない", (0, 110, 30), f); O.append(np.asarray(I))
    cols = 2 if len(O) > 1 else 1
    while len(O) % cols: O.append(np.full_like(O[0], 255))
    Image.fromarray(np.vstack([np.hstack(O[i:i + cols]) for i in range(0, len(O), cols)])).save(out); return out


def run(project, base=None, only=None, fix=True, out=None):
    from pathlib import Path
    b, R = compare(project, base, only, fix); f = picture(R, out or Path(project) / "face/口くらべ.png")
    for n, r in R.items(): print(f"{n:<8}{r['view'][0]:+4.0f}度  " + ("  ".join(f"{t} {v:+.1f}" for t, v in r["mm"].items() if np.isfinite(v)) + (f"  線の曲がり {np.abs(r['bend']).max():.1f}" if "bend" in r else "") + " mm" if "mm" in r else "見本の口を読めない"))
    for n, m in {str(r["asked"]): r["mood"] for r in R.values() if r["asked"]}.items(): print(f"回したときの行き来（正面〜真横、{n}）： " + "  ".join(f"{t} {v}" for t, v in turn(b, m)["戻り"].items()) + "（傾きは度、ほかは mm）")
    print("図", f); return R
