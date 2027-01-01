# Copyright (c) 2026 Lida
"""人が印を付ける前に、違う所を自動で見つけて印を付ける。直して組み直し、消えるまで繰り返すための目。

    python -m halo notes projects/lida --round      組み直す → 探す → 前の回と比べる（増えた・減った・消えた・変わらない）
    python -m halo notes projects/lida --auto       保存した人物から探すだけ

探し方（FIND）。どれも、画面の点でなく体の上の場所を返す：
  輪郭    設定画の色分けの絵と、部位ごとの左右の端を比べる（halo/contour.py）。向かい合う2つの向きで食い違う分は、絵の側のずれとして外す
  陰影    設定画のグレースケールと、同じ光で描いた無地を比べ、片方にだけある溝・影を拾う。位置が1cmほどずれた同じ影は、違いに数えない
  左右    立ち姿を鏡に写して、合わない所
  肌の出  休止でぴったり覆われた肌が、曲げた姿勢で外に出た所
  段      肌の、まわりとつながらない細かい段・凸凹
  平たさ  腕・すねの断面が板のように平たい所（正面と真横の絵へ別々に合わせると起きる）
  手      手だけの設定画（design/ の、json に read があるシート）と比べて、指の長さ・太さが違う所、爪が無い所
  髪の肌・髪の貫通・髪の輪郭・髪の色    halo/hair/auto.py
  検査    halo check の不合格（最後に流した結果。形より古ければ使わない）
  飾りの位置・飾りの埋まり・飾りの浮き・羽の刺さり    羽・冠・花など、deco.json の飾り（halo/deco/faults.py）
見つからない＝良い、ではない。拾えるのは上の種類だけ。数値の合格を、見た目の合格と言わない。"""
import sys, copy, json, time
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from . import notes as N
from .deco import faults
from .core.geom import Tree, unit
from .edit import Desk

SHEET = "body8"
SKIN = "Face.Skin"
TIGHT = ("長手袋", "胴着", "襟", "靴", "手袋", "Glove", "Shoe", "Bodice")
BEND = ("腕を前", "腕を上", "ひじを曲げる", "前かがみ", "ひざを曲げる")
FINE = ("Jaw", "Eye", "Hand", "Thumb", "Index", "Middle", "Ring", "Little", "Foot", "Toes")      # 細かい形があって当たり前の所
LIMIT = {"体つき": 5., "輪郭": 8., "陰影": 9., "左右": 8., "肌の出": 1., "段": .45, "折れ": 18., "平たさ": 0., "網目": 35., "ぼこぼこ": 2.7, "表": 6., "手": 3.}
UNIT = {"体つき": "%", "輪郭": "mm", "陰影": "段階", "左右": "mm", "肌の出": "cm²", "段": "mm", "折れ": "度", "平たさ": "%", "網目": "%", "ぼこぼこ": "度/cm", "表": "mm", "手": "%", "検査": ""}


def plain(scene, p):
    """首から下の、なめらかなはずの肌の点か（手足の先と、あごより上を除く）"""
    return (sum((w for k, w in p.W.items() if k.startswith(FINE)), np.zeros(len(p.V))) < .4) & (p.V[:, 2] < scene.base.landmarks["chin"][2] - .004 - .035 * np.clip((p.V[:, 0] + .03) / .03, 0, 1) + .05 * np.clip((.02 - p.V[:, 0]) / .06, 0, 1))


def by_cloth(f, k, C, d=.012):
    """服や靴のすぐそばか（縁の下の肌は、服に押されて折れていて当たり前）"""
    from scipy.spatial import cKDTree
    q = np.unique(f.T[f.tri_part != k]); return cKDTree(f.world_V[q]).query(C, distance_upper_bound=d)[0] < d


class Eyes(Desk):
    """保存した人物を、設定画と重ねて測る机。人物は組み直さない。髪と羽は外して、体と服だけを比べる"""
    def __init__(s, scene):
        from .core.base import Base
        from .part import Shot
        s.scene, s.folder, s.person, s.base, s.look, s.fix, s.memo, s.pic, s.worn = scene, scene.folder, None, None, "toon", True, {}, {}, None; s.sheets = {p.stem: p for p in sorted((s.folder / "design").glob("*.json")) if p.with_suffix(".png").exists() and '"cams"' in p.read_text("utf8")}
        off = {n for g in scene.groups.values() for n in g}; b = copy.copy(scene.base); b.parts = {n: p for n, p in b.parts.items() if n not in off}; h = s.shot = object.__new__(Shot); h.b, h.st, h.spec, h.pose, h.k = b, SimpleNamespace(R=SimpleNamespace(show=lambda *a: None), base=b, sky=scene.sky, look=scene.look), dict(look=scene.look), (*scene.poses["立ち"], None), 1.
        if "name" in b.info: h.k = b.landmarks["head_center"][2] / Base(b.info["name"]).landmarks["head_center"][2]
        h.gather(); s.parts = [(n, p) for n, p in b.parts.items() if n not in getattr(b, "helpers", ()) and any(getattr(q, "visible", True) for q in p.mats)]; s.all = (h.T, h.id); s.edge = np.cumsum([0] + [len(p.V) for _, p in s.parts])

    def anchor(s, v):
        """まとめた点の番号 → 場所の記録（halo/notes.py と同じ形）"""
        k = int(np.searchsorted(s.edge, v, "right") - 1); n, p = s.parts[k]; return spot(s.scene, n, p, int(v - s.edge[k]))

    def gray(s, i, size):
        """設定画のグレースケールと、同じ光の無地（どちらも 高さ×幅）"""
        import cv2
        from . import maps
        keep = s.panel(SHEET, i); q = s.cams(SHEET); a = maps.load(s.sheets[SHEET].with_suffix(".png"), "gray"); x0, y0, x1, y1 = maps.box(q, i, a.shape[1], a.shape[0]); s.pic[(SHEET, i)] = (cv2.resize(a[y0:y1, x0:x1], keep[0].shape[1::-1], interpolation=cv2.INTER_AREA), keep[1])
        try: A = s.art(SHEET, i, size)
        finally: s.pic[(SHEET, i)] = keep
        return A[..., 0].astype(np.float32), s.mold(SHEET, i, size, ss=1)[..., 0].astype(np.float32)


def spot(scene, name, p, v):
    hit = np.flatnonzero((p.T == v).any(1))
    if not len(hit): used = np.unique(p.T); v = int(used[((p.V[used] - p.V[v]) ** 2).sum(1).argmin()]); hit = np.flatnonzero((p.T == v).any(1))      # 隠れて面を外した点は、いちばん近い、面のある点で示す
    t = int(hit[0]); a, b, c = p.V[p.T[t]]; W = sorted(((k, float(w[v])) for k, w in p.W.items() if w[v] > .02), key=lambda q: -q[1])[:4]; f = scene.frame(); w = f.world_V[f.part_voffset[f.part_names.index(name)] + v] if name in f.part_names else scene.root[:3, :3] @ p.V[v]
    return dict(part=name, material=p.mats[int(p.mat[t])].name, rest=[round(float(x), 5) for x in p.V[v]], normal=[round(float(x), 3) for x in unit(np.cross(b - a, c - a))], bones={k: round(w_, 2) for k, w_ in W}, world=[round(float(x), 5) for x in w])


def look_at(scene, marks, yaw, pitch=4., pose="立ち", clay=False, wide=None):
    """印がよく見える視点。体を見る時は、髪と羽を外す"""
    s = scene; keep = s.pose_name, set(s.hidden); s.pose_name = pose; s.hidden = set(); P = np.concatenate([s.points(m) for m in marks]); s.pose_name, s.hidden = keep; size = max(float(np.ptp(P, 0).max()) * 2.4, wide or .34); parts = {a["part"] for m in marks for a in m.get("at", ())}
    return dict(yaw=round(float((yaw + 180) % 360 - 180), 1), pitch=float(pitch), dist=round(size / (2 * np.tan(np.radians(N.FOV / 2))), 3), target=[round(float(v), 4) for v in (P.min(0) + P.max(0)) / 2], pose=pose, face="なし", look="clay" if clay else "toon", hidden=sorted(g for g, L in s.groups.items() if not parts & set(L)), fix=True, aspect=1.2)


def thin(L, n=12): return [L[int(round(i))] for i in np.linspace(0, len(L) - 1, min(n, len(L)))]


def lumps(P, size=.02):
    """近い点どうしをまとめる → 番号の組の列（大きい順）"""
    from scipy.ndimage import label
    if not len(P): return []
    g = np.floor((P - P.min(0)) / size).astype(int) + 1; G = np.zeros(g.max(0) + 2, bool); G[tuple(g.T)] = True; l = label(G, np.ones((3, 3, 3)))[0][tuple(g.T)]; return sorted((np.flatnonzero(l == k) for k in np.unique(l)), key=lambda i: -len(i))


# ── 探す ──────────────────────────────────────────────

def open_sides(eyes, i, H=700):
    """外形として比べてよい端か、を答える関数。髪や服に隠れた境目は、体の端ではないので比べない"""
    from . import maps
    import cv2
    q = eyes.cams(SHEET); lab = maps.load(eyes.sheets[SHEET].with_suffix(".png"), "parts"); x0, y0, x1, y1 = maps.box(q, i, lab.shape[1], lab.shape[0]); a = lab[y0:y1, x0:x1]; bg = np.median(np.concatenate([a[:6].reshape(-1, 3), a[:, :6].reshape(-1, 3)]), 0); A = np.abs(a.astype(float) - bg).max(2) < 40; c = eyes.panel(SHEET, i)[1]; B = eyes.shot.seen(dict(c, o=c["o"] / eyes.shot.k, h=c["h"] / eyes.shot.k, pitch=c.get("pitch", 0)), H)[0] < 0; X0, Z0 = c["o"] @ c["r"], c["o"] @ c["u"]
    def far(M, x, z, sd, d): m = c["h"] / len(M); v = int(round((Z0 - z) / m + len(M) / 2)); u = [int(round((x + sd * k - X0) / m + M.shape[1] / 2)) for k in (d, d * 2)]; return 0 <= v < len(M) and all(0 <= k < M.shape[1] and M[v, k] for k in u)
    return lambda z, art, now, sd: far(A, art, z, sd, .007) and far(B, now, z, sd, .005)


def outline(eyes, step=.02):
    from .contour import compare
    s, V, out = eyes.scene, eyes.shot.V, []; R = compare(eyes, SHEET, step); near = lambda a, b: abs((a - b + 180) % 360 - 180) < 12; by = {}
    for r in R: by.setdefault((r["部位"], r["_"][0]), {}).setdefault(round(r["_"][1], 3), []).append(r)
    def fat(name, r, sd, Z, z):
        """端のずれ（外へ太い＝正）。斜めの線は、線に直角の幅へ直す。腕は、左右の端が同じ向きに動いた分（＝腕の角度の違い）を除く"""
        a, b = r["左mm"], r["右mm"]; k = (a + b) / 2 if "腕" in name and a * b > 0 else 0; v = (-(a - k), b - k)[sd]; L = [q["_"][3][sd] for y in (round(z - step, 3), round(z + step, 3)) for q in Z.get(y, ()) if q["側"] == r["側"]]; L.insert(1, r["_"][3][sd]) if len(L) == 1 else None
        return v / (1 + ((L[-1] - L[0]) / (step * (2 if len(L) == 2 and round(z - step, 3) in Z and round(z + step, 3) in Z else 1))) ** 2) ** .5 if len(L) >= 2 else v
    for (name, i), Z in by.items():
        free = eyes.memo.setdefault(("open", i), None) or eyes.memo.update({("open", i): open_sides(eyes, i)}) or eyes.memo[("open", i)]; yaw = eyes.cams(SHEET)["cams"][i]["yaw"]; seek = lambda y: next((q for (n, j), q in by.items() if n == name and near(eyes.cams(SHEET)["cams"][j]["yaw"], y)), None); others = [q for q in (seek(yaw + 180), seek(-yaw)) if q]      # 向かいの絵と、左右を写した向きの絵。体は左右対称なので、どちらでも同じずれになるはず
        for tag in {r["側"] for L in Z.values() for r in L}:
            for sd in (0, 1):
                run = []
                for z in sorted(Z) + [None]:
                    r = next((r for r in Z.get(z, ()) if r["側"] == tag), None) if z is not None else None; v = fat(name, r, sd, Z, z) if r and free(z, r["_"][2][sd], r["_"][3][sd], (-1, 1)[sd]) else 0.
                    for back in others if r else ():      # 小さい方を採り、向きが逆なら0（絵どうしの食い違い）
                        o = next((q for q in back.get(z, ()) if q["側"] == {"画面左": "画面右", "画面右": "画面左", "": ""}[tag]), None)
                        if o: w = fat(name, o, 1 - sd, back, z); v = 0. if v * w <= 0 else min(v, w, key=abs)
                    if r and abs(v) >= LIMIT["輪郭"] and (not run or np.sign(v) == np.sign(run[-1][1])): run.append((z, v, r)); continue
                    if len(run) * step >= .038: out.append(edge(eyes, name, i, yaw, sd, run))
                    run = [(z, v, r)] if r and abs(v) >= LIMIT["輪郭"] else []
    return out


def edge(eyes, name, i, yaw, sd, run):
    s, V = eyes.scene, eyes.shot.V; c = eyes.panel(SHEET, i)[1]; X, Z = V @ c["r"], V @ c["u"]; at, line = [], []
    for z, v, r in thin(run, 8): x, y = r["_"][3][sd], r["_"][2][sd]; k = int(((X - x) ** 2 + (Z - z) ** 2).argmin()); at.append(eyes.anchor(k)); line.append([round(float(q), 5) for q in s.root[:3, :3] @ (V[k] + c["r"] * (y - x))])
    v = float(np.median([q[1] for q in run])); M = [dict(kind="trace", at=at), dict(kind="ideal", free=line)]
    return dict(find="輪郭", value=round(abs(v), 1), text=f"{name}の輪郭が、設定画より{abs(v):.0f}mm {'太い' if v > 0 else '細い'}（高さ{run[0][0] * 100:.0f}〜{run[-1][0] * 100:.0f}cm）", want="緑の線（設定画の端）まで" + ("引っこめる" if v > 0 else "出す"), marks=M, view=look_at(s, M, -yaw), score=abs(v) / LIMIT["輪郭"] * (len(run) / 3) ** .5)


def shade(eyes, H=1240):
    """肌だけを比べる（服は刺しゅうの線が多く、溝と見分けられない）"""
    import cv2
    from . import maps
    from .contour import _hex
    s, out = eyes.scene, []; W = H // 2; reg = eyes.cams(SHEET).get("regions", {}); cols = {k for n in ("肩", "首", "脚") if n in reg for k in reg[n]["color"]}
    if not cols: return []
    lab = maps.load(eyes.sheets[SHEET].with_suffix(".png"), "parts"); V, q = eyes.shot.V, eyes.cams(SHEET); skin = next(k for k, n in enumerate(eyes.shot.names) if n == SKIN or n[0] == SKIN); o = next(k for k, (n, _) in enumerate(eyes.parts) if n == SKIN); p = eyes.parts[o][1]; body = plain(s, p); live = np.zeros(len(p.V), bool); live[np.ravel(p.T)] = True      # 服の下で面を外した点には、印を付けない
    for i, cam in enumerate(q["cams"]):
        A, B = eyes.gray(i, (W, H)); a, c = eyes.panel(SHEET, i); x0, y0, x1, y1 = maps.box(q, i, lab.shape[1], lab.shape[0]); keep = eyes.pic[(SHEET, i)]; eyes.pic[(SHEET, i)] = (cv2.resize(lab[y0:y1, x0:x1], a.shape[1::-1], interpolation=cv2.INTER_NEAREST), c); L = eyes.art(SHEET, i, (W, H)).astype(float); eyes.pic[(SHEET, i)] = keep
        I = eyes.shot.seen(dict(c, o=c["o"] / eyes.shot.k, h=c["h"] / eyes.shot.k, pitch=c.get("pitch", 0)), H)[0][:, (H - W) // 2:(H - W) // 2 + W]; m = np.zeros((H, W), bool)
        for k in cols: m |= np.abs(L - _hex(k)).max(2) < 70
        disk = lambda r: cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1)); bg = np.median(L[:6].reshape(-1, 3), 0); other = (np.abs(L - bg).max(2) > 40) & ~cv2.dilate(m.astype(np.uint8), disk(2)).astype(bool) | (I >= 0) & (I != skin); M = (cv2.erode((m & (I == skin)).astype(np.uint8), disk(4)) > 0) & ~(cv2.dilate(cv2.morphologyEx(other.astype(np.uint8), cv2.MORPH_OPEN, disk(2)), disk(13)) > 0)      # 服や飾りのすぐそばは、その影が落ちるので比べない
        G = lambda x, r: cv2.GaussianBlur(np.where(M, x, 0).astype(np.float32), (0, 0), r) / np.maximum(cv2.GaussianBlur(M.astype(np.float32), (0, 0), r), .04); band = lambda x: np.where(M, G(x, 1.8) - G(x, 13), 0); a_, b_ = band(A), band(B); t = LIMIT["陰影"]
        for D, O, only3d in ((b_, a_, True), (a_, b_, False)):
            K = (D < -t) & ~(cv2.dilate((O < -t * .5).astype(np.uint8), disk(8)) > 0); n, l, st, _ = cv2.connectedComponentsWithStats(cv2.morphologyEx(K.astype(np.uint8), cv2.MORPH_CLOSE, disk(3)))
            for j in range(1, n):
                Y, X = np.nonzero((l == j) & K); mm = c["h"] / H * 1000
                if len(X) * mm * mm < 90: continue
                P = np.c_[X, Y].astype(float); u = np.linalg.svd(P - P.mean(0), full_matrices=False)[2][0] if len(P) > 2 else np.array([1., 0]); w = (P - P.mean(0)) @ u; long = float(np.ptp(w)) * mm; val = float(-D[Y, X].mean() - max(0, -O[Y, X].mean())); pts = [P[np.abs(w - z) <= 1.5].mean(0) for z in np.linspace(w.min(), w.max(), int(np.clip(long / 6, 3, 12))) if (np.abs(w - z) <= 1.5).any()]
                at = []; U = V[eyes.edge[o]:eyes.edge[o + 1]] - c["o"]; sx, sy, sz = (U @ c["r"]) / c["h"] * H + W / 2, H / 2 - (U @ c["u"]) / c["h"] * H, U @ c["n"]
                for x, y in pts:
                    d = np.where(live, np.hypot(sx - x, sy - y), np.inf); k = np.flatnonzero(d < max(d.min() * 1.6, 3)); k = int(k[sz[k].argmax()])
                    if body[k]: at.append(eyes.anchor(eyes.edge[o] + k))
                if len(at) < 2: continue
                mk = [dict(kind="trace", at=at)]; out.append(dict(find="陰影", value=round(val, 1), text=(f"設定画に無い溝・影がある" if only3d else "設定画にある影・くぼみが無い") + f"（長さ{long / 10:.1f}cm）", want="ならすか、短く浅くする" if only3d else "同じ所にくぼみを付ける", marks=mk, view=look_at(s, mk, -cam["yaw"], clay=True), score=val / t * (long / 25) ** .5 * (1.2 if only3d else 1.)))
    return out


def mirror(eyes):
    s = eyes.scene; s.pose_name, s.hidden = "立ち", {"髪"}; f = s.frame(); V = f.world_V; use = np.arange(0, len(V), 2 if len(V) > 2e5 else 1); q = V[f.T]; size = np.bincount(f.T.ravel(), np.repeat(np.linalg.norm(np.cross(q[:, 1] - q[:, 0], q[:, 2] - q[:, 0]), axis=1) / 6, 3), len(V)) * 1e4 * len(V) / len(use); d = np.linalg.norm(Tree(V, f.T).near(V[use] * [-1, 1, 1])[0] - V[use] * [-1, 1, 1], axis=1) * 1000; k = use[d > LIMIT["左右"]]; d = d[d > LIMIT["左右"]]; out = []
    for i in lumps(V[k], .025)[:12]:
        wide = float(size[k[i]].sum())      # cm²
        if wide < 4: continue
        top = i[d[i].argsort()[::-1]]; P = V[k[top[0]]]; pick = [k[top[0]]]
        for j in top[1:]:
            if len(pick) < 6 and min(np.linalg.norm(V[k[j]] - V[q]) for q in pick) > .03: pick.append(k[j])
        at = [of_frame(s, f, v) for v in pick]; M = [dict(kind="pin", at=at)]; val = float(d[i].max()); yaw = np.degrees(np.arctan2(P[0], -P[1])); out.append(dict(find="左右", value=round(val, 1), text=f"左右で形が違う（最大{val:.0f}mm）", want="反対側とそろえる。わざと左右を変えた飾りなら保留にする", marks=M, view=look_at(s, M, 0 if abs(yaw) < 100 else 180, wide=.5), score=val / LIMIT["左右"] * min(wide / 60, 4) ** .5, key="・".join(sorted({a_["part"] for a_ in at}))))
    return out


def of_frame(s, f, v):
    k = int(np.searchsorted(f.part_voffset, v, "right") - 1); n = f.part_names[k]; return spot(s, n, s.base.parts[n], int(v - f.part_voffset[k]))


def bare(eyes):
    """ぴったりした服の下の肌が、曲げると布を突き抜けて外に出る所。すぐ後ろに布がない肌（縁の下から滑って出た分・襟ぐりからのぞく分）は、外に出たと数えない"""
    s, out = eyes.scene, []; s.hidden = {"髪", "羽と飾り"}; s.pose_name = "T字"; f = s.frame()
    if SKIN not in f.part_names: return []
    def state(f):
        o = f.part_voffset[f.part_names.index(SKIN)]; p = s.base.parts[SKIN]; V = f.world_V; T = p.T + o; C = V[T].mean(1); n = np.cross(V[T[:, 1]] - V[T[:, 0]], V[T[:, 2]] - V[T[:, 0]]); A = np.linalg.norm(n, axis=1); n /= np.maximum(A, 1e-15)[:, None]; tight = np.isin(f.tri_part, [k for k, q in enumerate(f.part_names) if any(t in q for t in TIGHT)]); cloth = f.tri_part != f.part_names.index(SKIN); return C, n, A / 2, Tree(V, f.T[tight]) if tight.any() else None, Tree(V, f.T[cloth]) if cloth.any() else None
    C, n, _, tight, cloth = state(f)
    if tight is None: return []
    under = tight.ray(C, n + 0., .008)[0] < .008; near = tight.ray(C + n * .012, -n + 0., .02)[0] < .0125; under &= near
    for pose in BEND:
        s.pose_name = pose; f = s.frame(); C, n, A, tight, cloth = state(f); j = np.flatnonzero(under); far = ~(cloth.ray(C[j] + n[j] * 2e-4, n[j] + 0., .05)[0] < .05); j = j[far]; j = j[tight.ray(C[j] - n[j] * 1e-4, -n[j] + 0., .015)[0] < .015]
        for i in lumps(C[j], .012)[:4]:
            q = j[i]; area = float(A[q].sum() * 1e4)
            if area < LIMIT["肌の出"]: continue
            T = s.base.parts[SKIN].T; o = f.part_voffset[f.part_names.index(SKIN)]; at = [of_frame(s, f, o + int(T[t, 0])) for t in thin(q[C[q][:, 2].argsort()], 6)]; m = [dict(kind="pin", at=at)]; w = n[q].mean(0); yaw = np.degrees(np.arctan2(w[0], -w[1])); out.append(dict(find="肌の出", value=round(area, 1), text=f"{pose}と、服の下の肌が{area:.1f}cm² 外に出る", want="曲げた姿勢でも、服が肌の外に来るようにする", marks=m, view=look_at(s, m, yaw, float(np.clip(np.degrees(np.arcsin(np.clip(w[2], -1, 1))), -40, 60)), pose), score=1.4 * (area / LIMIT["肌の出"]) ** .5))
    return out


def bumps(eyes):
    """まわりの面から、細かく飛び出し・へこんだ所。わきや胸の下のように、面どうしが向かい合う折れ目と、その縁（1.6cm）は外す"""
    from scipy.spatial import cKDTree
    s = eyes.scene; s.pose_name, s.hidden = "立ち", {"髪", "羽と飾り"}; f = s.frame()
    if SKIN not in f.part_names: return []
    k = f.part_names.index(SKIN); o, p = f.part_voffset[k], s.base.parts[SKIN]; V = f.world_V[o:o + len(p.V)]; seen = np.zeros(len(V), bool); seen[p.T.ravel()] = True; body = plain(s, p); u, i, g = np.unique(np.round(V / 2e-5).astype(np.int64), axis=0, return_index=True, return_inverse=True); g = g.ravel(); P = V[i]; T = g[p.T]; nf = np.cross(P[T[:, 1]] - P[T[:, 0]], P[T[:, 2]] - P[T[:, 0]]); n = np.zeros_like(P); [np.add.at(n, T[:, c], nf) for c in range(3)]; n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-15)
    ok = (seen & body)[i]; deep = Tree(f.world_V, f.T).ray(P + n * .0015, n + 0., .06)[0] < .06; own = Tree(V, p.T).ray(P + n * .0015, n + 0., .03)[0] < .03; own &= seen[i]; ok &= ~deep; ok &= cKDTree(P[own]).query(P)[0] > .016 if own.any() else True; ok &= ~by_cloth(f, k, P) if (f.tri_part != k).any() else True; j = np.flatnonzero(ok);     from .body.form import rough
    h = np.zeros(len(P)); h[j] = rough(P, n * seen[i][:, None], j)
    k = np.flatnonzero(h > LIMIT["段"]); out = []
    for q in lumps(P[k], .015)[:10]:
        if len(q) < 6: continue
        w = k[q]; val = float(np.percentile(h[w], 90)); size = float(np.ptp(P[w], 0).max()); c = P[w]; ax = np.linalg.svd(c - c.mean(0), full_matrices=False)[2][0]; r = w[((c - c.mean(0)) @ ax).argsort()]; at = [of_frame(s, f, o + int(i[v])) for v in thin(r, 8)]; m = [dict(kind="trace" if len(at) > 2 else "pin", at=at)]; d = n[w].mean(0); yaw = np.degrees(np.arctan2(d[0], -d[1])); out.append(dict(find="段", value=round(val, 2), text=f"肌に細かい段・凸凹がある（{val:.1f}mm、広さ{size * 100:.0f}cm）", want="まわりへなめらかにつなぐ", marks=m, view=look_at(s, m, yaw, clay=True, wide=.26), score=val / LIMIT["段"] * (size / .03) ** .5))
    return out


GAP = .0032  # 折れの角度を比べる間隔 m。面が大きいと、同じ丸みでも隣どうしの角度が大きく出るので、この間隔あたりに直す


def folds(eyes):
    """なめらかなはずの肌で、面が角ばって折れている所（つなぎ目など）。わきのように、面どうしが向かい合う深い折れ目は外す"""
    s = eyes.scene; s.pose_name, s.hidden = "立ち", {"髪", "羽と飾り"}; f = s.frame()
    if SKIN not in f.part_names: return []
    k = f.part_names.index(SKIN); o, p = f.part_voffset[k], s.base.parts[SKIN]; V = f.world_V[o:o + len(p.V)]; body = plain(s, p); g = np.unique(np.round(V / 2e-5).astype(np.int64), axis=0, return_inverse=True)[1].ravel(); first = np.unique(g, return_index=True)[1]; T = g[p.T]; q = V[p.T]; n = np.cross(q[:, 1] - q[:, 0], q[:, 2] - q[:, 0]); area = np.linalg.norm(n, axis=1); n /= np.maximum(area, 1e-15)[:, None]
    E = np.sort(np.concatenate([T[:, [0, 1]], T[:, [1, 2]], T[:, [2, 0]]]), 1); at = np.tile(np.arange(len(T)), 3); w = np.lexsort((E[:, 1], E[:, 0])); E, at = E[w], at[w]; same_ = (E[1:] == E[:-1]).all(1); j = np.flatnonzero(same_ & ~np.r_[False, same_[:-1]] & ~np.r_[same_[1:], False]); a, b = at[j], at[j + 1]; e = first[E[j]]
    ang = np.degrees(np.arccos(np.clip((n[a] * n[b]).sum(1), -1, 1))); L = np.linalg.norm(V[e[:, 0]] - V[e[:, 1]], axis=1); high = np.minimum(area[a], area[b]) / np.maximum(L, 1e-9); ang = ang * np.minimum(1, GAP / np.maximum((area[a] + area[b]) / np.maximum(L, 1e-9) / 3, 1e-9)); mid = (V[e[:, 0]] + V[e[:, 1]]) / 2; near = np.flatnonzero((ang > LIMIT["折れ"]) & body[e].all(1)); from scipy.spatial import cKDTree; big = np.flatnonzero(L > .001); usual = np.median(ang[big][cKDTree(mid[big]).query(mid[near], 60)[1]], axis=1) if len(near) else np.zeros(0); over = np.zeros(len(ang), bool); over[near] = (ang[near] - 2 * usual > LIMIT["折れ"] / 3) & (ang[near] < 80)      # もともと曲がりのきつい所は、まわりの曲がりを引いて見る
    ok = over & body[e].all(1) & (L > .0015) & (high > .0008); j = np.flatnonzero(ok); C = (V[e[j, 0]] + V[e[j, 1]]) / 2; m = n[a[j]] + n[b[j]]; m /= np.maximum(np.linalg.norm(m, axis=1, keepdims=True), 1e-9); free = ~(Tree(f.world_V, f.T).ray(C + m * .0015, m + 0., .06)[0] < .06); cloth = f.tri_part != k; free &= ~(Tree(f.world_V, f.T[cloth]).ray(C - m * .003, m + 0., .4)[0] < .4) if cloth.any() else True; free &= ~by_cloth(f, k, C) if cloth.any() else True; j, C, m = j[free], C[free], m[free]; out = []
    for i in lumps(C, .012)[:10]:
        long = float(L[j[i]].sum())
        if long < .012: continue
        c = C[i]; val = float(np.average(ang[j[i]], weights=L[j[i]])); ax = np.linalg.svd(c - c.mean(0), full_matrices=False)[2][0] if len(i) > 1 else np.array([1., 0, 0]); r = i[((c - c.mean(0)) @ ax).argsort()]; pts = [of_frame(s, f, o + int(e[j[v], 0])) for v in thin(r, 8)]; M = [dict(kind="trace" if len(pts) > 2 else "pin", at=pts)]; d = m[i].mean(0); yaw = np.degrees(np.arctan2(d[0], -d[1])); out.append(dict(find="折れ", value=round(val, 1), text=f"肌が角ばって{val:.0f}度折れている（長さ{long * 100:.1f}cm）", want="折れを丸くつなぐ", marks=M, view=look_at(s, M, yaw, clay=True, wide=.26), score=val / LIMIT["折れ"] * (long / .03) ** .5))
    return out


def failed(eyes):
    s = eyes.scene; p = s.folder / "check/result.json"
    if not p.is_file() or any(p.stat().st_mtime_ns < v for k, v in N.stamps(s.folder).items() if k in ("form.json", "edits.json", "body.json", "project.json") or k.startswith("models/")): return []
    out = []; s.pose_name, s.hidden = "立ち", set()
    for q in json.loads(p.read_text("utf8")).get("failed", []):
        at = []
        for w in q.get("where", [])[:4]:
            b = s.base.parts.get(w.get("part"))
            if b is not None: at.append(spot(s, w["part"], b, int(np.linalg.norm(b.V[np.unique(b.T)] - w["p"], axis=1).argmin()) if len(np.unique(b.T)) == len(b.V) else int(np.unique(b.T)[np.linalg.norm(b.V[np.unique(b.T)] - w["p"], axis=1).argmin()])))
        if at: m = [dict(kind="pin", at=at)]; x = at[0]["normal"]; out.append(dict(find="検査", key=q["id"], value=float(q.get("value") or 0) if isinstance(q.get("value"), (int, float, type(None))) else float(sum(w.get("count", 1) for w in q.get("where", []))), text=f"検査 {q['id']} {q['name']}：{q.get('value')}{q.get('unit', '')}（基準 {q.get('limit')}）", want=str(q.get("cause", ""))[:90], marks=m, view=look_at(s, m[:1], 0 if x[0] > -.3 else 180, wide=.5), score=.8))
    return out


def flat(eyes):
    """腕・すねが板のように平たい所。絵の正面と真横に別々に合っていても、回すと潰れて見える"""
    from .body.anatomy import roundness
    s = eyes.scene; s.pose_name, s.hidden = "T字" if "T字" in s.poses else "立ち", {"髪", "羽と飾り"}; f = s.frame(); p = s.base.parts[SKIN]; L = roundness(s.base); out = []
    for n in dict.fromkeys(q["骨"] for q in L):
        bad = [q for q in L if q["骨"] == n and not q["範囲"][0] <= q["比"] <= q["範囲"][1]]
        if not bad: continue
        w = max(bad, key=lambda q: max(q["範囲"][0] - q["比"], q["比"] - q["範囲"][1])); v = max(w["範囲"][0] - w["比"], w["比"] - w["範囲"][1]); pts = [spot(s, SKIN, p, k) for k in w["点"]]
        out.append(dict(find="平たさ", key=f"平たさ {n}", value=round(v * 100, 1), text=f"{'上腕' if n.startswith('UpperArm') else 'すね'}の断面が平たい（前後 {w['前後']}cm・もう一方 {w['幅']}cm、比 {w['比']}。目安 {w['範囲'][0]}〜{w['範囲'][1]}）", marks=[dict(kind="pin", at=pts)], view=look_at(s, [dict(kind="pin", at=pts)], 130. if n.endswith("L") else 230., clay=True), want="前後の幅ともう一方の幅を近づけて、丸い断面に戻す", score=1. + v * 12))
    return out


def hands(eyes):
    """手の形。手のひらの幅が合っていても、指が同じ太さの棒だったり爪が無かったりする。寄りで見ないと気づけないので、手だけの設定画の寸法と比べる"""
    from . import hand
    from .body import hand_form as HF
    s = eyes.scene; b = s.base; f = next((p for p in sorted((Path(eyes.folder) / "design").glob("*.json")) if p.with_name(p.stem + "_parts.png").is_file() and "read" in json.loads(p.read_text("utf8"))), None); out = []
    if f is None or "Index3.L" not in b.rig.i: return out
    s.pose_name, s.hidden = "立ち", {"髪", "羽と飾り"}; ref = HF.read(eyes.folder, f.stem); h = HF.Hand(b, "L"); p = b.parts[SKIN]; nails = [q for n, q in b.parts.items() if "nail" in n.lower() and any(k.startswith("Index3") for k in q.W)]
    def note(bone, key, value, text, want, score): i = b.rig.i[bone]; mid = (b.rig.H[i] + b.rig.T[i]) / 2; w = p.W.get(bone); v = np.flatnonzero(w > .5); v = v if len(v) else np.arange(len(p.V)); pts = [spot(s, SKIN, p, int(v[((p.V[v] - mid) ** 2).sum(1).argmin()]))]; M = [dict(kind="pin", at=pts)]; out.append(dict(find="手", key=f"手 {key}", value=round(value, 1), text=text, marks=M, view=look_at(s, M, 80., wide=.24), want=want, score=score))
    if not nails and any(v["nail"] for v in ref["指"].values()): note("Index3.L", "爪", 100., "爪が無い（設定画にはある）", "form.json に hand を書く（halo/body/hand_form.py）", 6.)
    R = hand.rows(ref, h.report(ref["指"]["親指"]["yaws"]))
    from .body import nail
    for n, k, x, y in R:
        if k == "付け根の太さ" and x - y > .02: note(f"{HF.NAMES[n]}1.L", f"{n}の付け根", (x - y) * 100, f"{n}の付け根が細い（手のひらの幅を100として、設定画 {x * 100:.0f}・今 {y * 100:.0f}）。指は付け根がいちばん太い", "form.json の hand の roots（既定 1）を 0 にしていないか、後ろの手順で細くなっていないかを見る", 1. + (x - y) * 40)
    if nails and hasattr(nails[0], "grid"):
        for q in sorted(nail.faults(b, ref), key=lambda q: -q["by"])[:3]: note(f"{HF.NAMES[q['指']]}3.{q['側']}", f"{q['指']}の爪", q["by"], q["text"], "form.json の hand の nails（halo/body/nail.py の先頭）を見る", 1. + q["by"] / 2)
    for n, bone in HF.NAMES.items():
        L = [(abs(y - x) * 100, k, x, y) for m, k, x, y in R if m == n and k != "付け根の太さ"]
        if L and max(L)[0] > LIMIT["手"]: d, k, x, y = max(L); note(f"{bone}2.L", n, d, f"{n}の{k}が設定画と違う（手のひらの幅を100として、設定画 {x * 100:.0f}・今 {y * 100:.0f}）", "form.json に hand を書く。書いてあれば、後ろの手順で形が変わっていないかを見る", 1. + d / 5)
    return out


def tangle(eyes):
    """体の網目の流れが崩れた所（三角ばかり・1点に辺が集まりすぎ・四角が斜めにつぶれている）。形の図では見えないが、曲げたときにしわになり、細かく割った所は面が折れて線の色の点に見える"""
    from . import flow
    from .core.geom import weld
    s = eyes.scene; s.pose_name, s.hidden = "T字" if "T字" in s.poses else "立ち", {"髪", "羽と飾り"}; p = s.base.parts[SKIN]; g = p.weld if p.weld is not None else weld(p.V, 1e-6); first = np.unique(g, return_index=True)[1]; V, F = flow.polys(p); four, tri = flow.order(V, F); body = plain(s, p)[first]; miss = (1 - four) * 100; bent = flow.warp(V, F) * 100; out = []; look = [(k[i], c) for k, c in ((np.flatnonzero(body & np.isfinite(miss) & (miss > LIMIT["網目"]) & (tri > .2)), 0), (np.flatnonzero(body & (bent > 40)), 1)) if len(k) for i in lumps(V[k], .025)[:6]]
    for j, crushed in look:
        if len(j) < 20: continue
        c = V[j].mean(0); mid = j[((V[j] - c) ** 2).sum(1).argmin()]; pts = [spot(s, SKIN, p, int(first[mid]))]; M = [dict(kind="pin", at=pts)]; v = float(np.mean((bent if crushed else miss)[j])); d = pts[0]["normal"]; yaw = float(np.degrees(np.arctan2(d[0], -d[1])))
        out.append(dict(find="網目", value=round(v, 1), text=(f"四角が斜めにつぶれている（つぶれた四角 {v:.0f}%" if crushed else f"網目の流れが崩れている（辺が4本の点 {100 - v:.0f}%・三角 {np.mean(tri[j]):.0%}") + f"、広さ {np.ptp(V[j], 0).max() * 100:.0f}cm）", marks=M, view=look_at(s, M, yaw, pose=s.pose_name, clay=True), want="形を変えずに点を並べ直す（slide）。折れ目は sharp で留める" if crushed else "長い辺を割る手順（refine）を外し、四角のまま割る（split）か、列を寄せる（gather）", score=1. + v / 25))
    return out


def lumpy(eyes):
    """面が細かくぼこぼこしている所（肌と、体にぴったりの布）。角ばった折れが無くても、向きを変えると影が波打って見える。無地の図では気づきにくいので、曲がり方の変わりを測る"""
    from . import zebra; from scipy.spatial import cKDTree
    s, out = eyes.scene, []; s.pose_name, s.hidden = "立ち", {"髪", "羽と飾り"}; f = s.base.parts[SKIN]; skin = cKDTree(f.V); body = cKDTree(f.V[plain(s, f)]); hide = {n for L in s.groups.values() for n in L}; cloth = cKDTree(np.concatenate([p.V for n, p in s.base.parts.items() if n != SKIN and n not in hide and not n.startswith(("Face.", "Eye.", "Mouth."))] or [np.full((1, 3), 99.)]))
    chest = s.base.rig.H[s.base.rig.i["Chest"], 2] if "Chest" in s.base.rig.i else 9.      # 胸の谷間は、わざと作った細い谷
    for name, p in s.base.parts.items():
        if name != SKIN and (len(p.V) < 1500 or name in hide or name.startswith(("Face.", "Eye.", "Mouth.")) or np.quantile(skin.query(p.V)[0], .95) > .008): continue      # 体から離れた布は、しわやひだが荒れに見える
        P, r = zebra.lumpy(p.V, p.T, lambda X: (body.query(X)[0] < .012) & (name != SKIN or (cloth.query(X)[0] > .012) & ~((X[:, 0] > .02) & (np.abs(X[:, 1]) < .015) & (X[:, 2] > chest)))); j = np.flatnonzero(r > LIMIT["ぼこぼこ"])
        for i in lumps(P[j], .012)[:6]:
            c = P[j[i]]
            if len(i) < 6: continue
            m = c[r[j[i]].argmax()]; pts = [spot(s, name, p, int(((p.V - m) ** 2).sum(1).argmin()))]; M = [dict(kind="pin", at=pts)]; d = pts[0]["normal"]; yaw = float(np.degrees(np.arctan2(d[0], -d[1]))); v = float(r[j[i]].max()); out.append(dict(find="ぼこぼこ", value=round(v, 1), text=f"{'肌' if name == SKIN else name}の面がぼこぼこしている（荒れ {v:.1f} 度/cm、広さ {np.ptp(c, 0).max() * 100:.0f}cm）", marks=M, view=look_at(s, M, yaw, clay=True, wide=.26), want="form.json の polish（ぴったりの布は under の wave）で、短い凹凸だけを磨いて消す", score=v / LIMIT["ぼこぼこ"]))
    return out


def erased(eyes):
    """form.json の断面の表（"at": true の profile）で決めた形が、後ろの手順で消えた所。図では「少し浅い」としか見えない"""
    import json
    from .body.form import missed
    s = eyes.scene; p = s.folder / "form.json"; out = []
    if not p.exists(): return out
    s.pose_name, s.hidden = "T字" if "T字" in s.poses else "立ち", {"髪", "羽と飾り"}; f = s.base.face
    for i, q in enumerate(json.loads(p.read_text("utf8"))):
        v = q.get("profile")
        if not v or not v.get("at"): continue
        d, at = missed(s.base, v, [n for n in s.base.parts if n != SKIN and not n.startswith(("Face.", "Eye.", "Mouth.")) and not any(n in L for L in s.groups.values())])
        if d < LIMIT["表"]: continue
        pts = [spot(s, SKIN, f, int(((f.V - at) ** 2).sum(1).argmin()))]; M = [dict(kind="pin", at=pts)]
        out.append(dict(find="表", key=f"表 {i}", value=round(d, 1), text=f"form.json の{i}番で決めた断面から {d:.0f}mm 外れている（横{abs(at[1]) * 100:.0f}cm・高さ{at[2] * 100:.0f}cm）", marks=M, view=look_at(s, M, 0. if v.get("on") == "front" else 180., pose=s.pose_name, clay=True), want="この手順より後ろの「ならす」筆や edits.json が、同じ場所に掛かっていないかを見る", score=1. + d / 4))
    return out


def balance(eyes):
    """体つきの釣り合い（頭・肩・首・腕・脚の割合）が、どの設定画からも外れている所"""
    from . import proportion
    s = eyes.scene; b = s.base; p = b.parts[SKIN]; out = []
    for q in proportion.table(eyes.folder, s):
        if abs(q["差"]) <= proportion.SLACK * 100: continue
        s.pose_name, s.hidden = "立ち", set(); i = b.rig.i[q["骨"]]; mid = (b.rig.H[i] + b.rig.T[i]) / 2; w = p.W.get(q["骨"]); v = np.flatnonzero(np.asarray(w) > .5) if w is not None else np.arange(0); v = v if len(v) else np.arange(len(p.V)); M = [dict(kind="pin", at=[spot(s, SKIN, p, int(v[((p.V[v] - mid) ** 2).sum(1).argmin()]))])]
        out.append(dict(find="体つき", key=f"体つき {q['項目']}", value=abs(q["差"]), text=f"{q['項目']}が、設定画より{'大きい' if q['差'] > 0 else '小さい'}（あご〜靴底を100として 今 {q['今']}・絵 {'〜'.join(str(x) for x in (min(q['絵']), max(q['絵'])))}）", marks=M, view=look_at(s, M, 0., wide=1.), want=f"{proportion.where(q)} を直す（python -m halo figure <作品> で表と図）", score=1.5 + abs(q["差"]) / 5))
    if "Neck" in b.rig.i:
        v = proportion.neckline(s)
        if v < 1.: s.pose_name, s.hidden = "立ち", set(); c = np.array([b.rig.H[b.rig.i["Neck"], 0], .06, b.rig.H[b.rig.i["Neck"], 2]]); M = [dict(kind="pin", at=[spot(s, SKIN, p, int(((p.V - c) ** 2).sum(1).argmin()))])]; out.append(dict(find="体つき", key="体つき 首の線", value=round((1 - v) * 100, 1), text=f"首と肩の境が棚のように平らで、首が筒に見える（傾き {v:.2f}。目安 1.2〜2.2）", marks=M, view=look_at(s, M, 180., wide=.5), want="form.json の figure の neck の drop を小さくする", score=3.))
        v = proportion.flare(b)
        if v > proportion.FLARE: s.pose_name, s.hidden = "立ち", set(); c = np.asarray(b.landmarks["chin"], float) * [0, 0, 1] + [b.rig.H[b.rig.i["Head"], 0], .045, .02]; M = [dict(kind="pin", at=[spot(s, SKIN, p, int(((p.V - c) ** 2).sum(1).argmin()))])]; out.append(dict(find="体つき", key="体つき 首の頭側", value=round((v - 1) * 100, 1), text=f"首の、顔とつながる所が太い（すぐ下のいちばん細い所の {v:.2f}倍。目安 {proportion.FLARE} 以下）", marks=M, view=look_at(s, M, 180., wide=.4), want="form.json の figure の neck の top を小さくする", score=2.5))
    return out


FIND = {"体つき": balance, "左右": mirror, "肌の出": bare, "段": bumps, "平たさ": flat, "手": hands, "網目": tangle, "ぼこぼこ": lumpy, "表": erased, "折れ": folds, "検査": failed, "輪郭": outline, "陰影": shade}      # 描画を使わない物が先
FIND = {**{k: v for k, v in FIND.items() if k not in ("輪郭", "陰影")}, **faults.FIND, "輪郭": outline, "陰影": shade}; UNIT.update(faults.UNIT)
from .hair import auto as _hair      # 髪の肌・髪の貫通・髪の輪郭・髪の色
FIND.update(_hair.FIND); LIMIT.update(_hair.LIMIT); UNIT.update(_hair.UNIT)


# ── 前の回とつなぐ ───────────────────────────────────────

def center(note):
    """印の場所。左右をまとめた印は、大きい方の片側で見る"""
    L = N.anchors(dict(marks=note["marks"][:note["one"]] if note.get("one") else note["marks"])); return np.mean([a["rest"] for a in L], 0) if L else np.zeros(3)


def kind(n): return n["text"].removeprefix("左右とも：")[:6] if n["find"] in ("陰影",) else "太" if "太い" in n["text"] else "細" if "細い" in n["text"] else ""


def same(a, b):
    """同じ所の、同じ種類の印か"""
    if a.get("find") != b.get("find") or a.get("key") != b.get("key"): return False
    return a.get("key") is not None or (a["view"]["pose"] == b["view"]["pose"] and min(np.linalg.norm(center(a) - center(b)), np.linalg.norm(center(a) - center(b) * [1, -1, 1]) if a.get("one") or b.get("one") else 9) < .035 and kind(a) == kind(b))


def search(scene, only=None):
    eyes, out, took = Eyes(scene), [], {}
    for n, f in FIND.items():
        if only and n not in only: continue
        t = time.time(); L = f(eyes) if n not in ("輪郭", "陰影") or SHEET in eyes.sheets else []; took[n] = (len(L), round(time.time() - t, 1)); print(f"  {n} {took[n][0]}件 {took[n][1]}秒", file=sys.stderr, flush=True); out += L
    scene.pose_name, scene.hidden = "立ち", set(); merged = []
    clash = lambda a, b: a["find"] == b["find"] == "輪郭" and kind(a) != kind(b) and min(np.linalg.norm(center(a) - center(b)), np.linalg.norm(center(a) - center(b) * [1, -1, 1])) < .06
    out = [q for q in out if not any(clash(q, m) for m in out)]      # 同じ所が、向きによって太くも細くも出る＝絵どうしの食い違い
    for q in sorted(out, key=lambda q: -q["score"]):      # 同じ所を別の向きから見た物は、いちばん大きい1つにする
        if any(same(q, m) for m in merged): continue
        flip = center(q) * [1, -1, 1]; twin = next((m for m in merged if q["find"] in ("輪郭", "陰影", "肌の出", "段", "折れ", "ぼこぼこ") and m["find"] == q["find"] and m["view"]["pose"] == q["view"]["pose"] and abs(flip[1]) > .015 and np.linalg.norm(center(dict(m, marks=m["marks"][:m.get("one", 99)])) - flip) < .045 and m["value"] < q["value"] * 1.5 and not m.get("both")), None)
        if q["find"] == "左右" and any(m["find"] == "左右" and np.linalg.norm(center(m) - flip) < .05 for m in merged): continue      # 反対側の同じずれ
        if twin: twin.update(both=True, one=len(twin["marks"]), marks=twin["marks"] + q["marks"], text="左右とも：" + twin["text"])      # 左右で同じ違いは1件に
        else: merged.append(q)
    return merged, took


ALWAYS = ("体つき", "手")      # 全体の形の違いは、細かい印の数に押し出されない


def update(scene, only=None, most=24):
    """探して、notes.json の自動の印へ反映する。人が付けた印には触れない → まとめ"""
    found, took = search(scene, only)
    record, before = N.edit_record(scene.folder)
    L = record["notes"]
    now = N.now(); names = only or list(FIND); new, less, stay, back, gone = [], [], [], [], []; over = {}; number = record["last_number"]; used = set()
    for q in found:
        old = next((n for n in L if n.get("source") == "auto" and n["number"] not in used and same(n, q)), None)
        if old is None:
            if q["find"] not in ALWAYS and len([n for n in L if n.get("source") == "auto" and n["status"] in N.OPEN and (n.get("find") in faults.FIND) == (q["find"] in faults.FIND)]) >= most: over[q["find"]] = over.get(q["find"], 0) + 1; continue      # 飾りの印は、体と服の印の数に押し出されない
            number += 1; old = dict(number=number, source="auto", status="未対応", created=now, history=[]); L.append(old); new.append(number)
        elif old["status"] == "保留": pass
        elif old["status"] in ("消えた", "OK"): old["status"] = "未対応"; back.append(old["number"])
        else: (less if q["value"] < old["value"] * .85 else stay).append(old["number"]); old["status"] = "未対応"
        used.add(old["number"]); old.update({k: q.get(k) for k in ("find", "key", "value", "text", "want", "marks", "view", "score", "one")}, score=round(q["score"], 2), unit=UNIT[q["find"]], scale=scene.scale, built=scene.built, updated=now); old["history"] = (old["history"] + [[scene.built, q["value"]]])[-12:] if not old["history"] or old["history"][-1][0] != scene.built else old["history"][:-1] + [[scene.built, q["value"]]]
    for n in L:
        if n.get("source") == "auto" and n["number"] not in used and n.get("find") in names and n["status"] in (*N.OPEN, "直した") and not (n["find"] == "検査" and not took.get("検査", (0,))[0]): n.update(status="消えた", updated=now); gone.append(n["number"])
    pictures = {}
    for n in L:
        if n["number"] in used:
            p = scene.folder / "notes" / f"{n['number']:04d}.jpg"
            if n["number"] in new or not p.is_file():
                scene.go(n["view"])
                pictures.update(N.picture(scene, n, (1080, 900), new=True, quality=88))
    N.save_record(scene.folder, record, before, pictures)
    stuck = [n["number"] for n in L if n.get("source") == "auto" and n["status"] in N.OPEN and len(n["history"]) >= 3 and n["history"][-1][1] > n["history"][-3][1] * .9]
    return dict(新しい=new, 付けきれない=over, 減った=less, 変わらない=stay, ぶり返した=back, 消えた=gone, 直し方を変える=stuck, 未対応=[dict(番号=n["number"], 種類=n["find"], 値=f"{n['value']}{n['unit']}", 内容=n["text"], 場所=N.where(N.anchors(n), n.get("scale", 1.))) for n in sorted((n for n in L if n.get("source") == "auto" and n["status"] in N.OPEN), key=lambda n: -n.get("score", 0))], 秒と件数=took)
