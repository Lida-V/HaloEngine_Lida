# Copyright (c) 2026 Lida
"""髪の不具合を自動で探し、3Dの印にする（halo/notes_auto.py の FIND に入る）。保存した人物だけを使い、髪は組み直さない。

  髪の肌    まわりと上下から見て、生え際より内側の肌が、髪のすき間に見える所
  髪の生え際 もみあげ・耳の上・耳の後ろ・うなじの肌に、毛が沿っているか。離れて垂れる髪に隠れていても、肌のすぐ上に毛が無ければ数える
  髪の流れ  毛の向きが、設定画の筆の跡と40度より大きく違う所。編み込みと、向きのはっきりしない所は見ない
  髪の貫通  立ち姿で、髪と、服・体が刺し合う所（外から見える所だけ）。冠・花・頭の羽は、髪に差す物なので数えない。背中の羽と髪の当たりも調べない（2026-12-29 Lida の判断）
  髪の輪郭  設定画の髪の外形とのずれ。コマごとの絵のずれと間違えないよう、向かいの絵と、左右を写した絵で同じ向きにずれる所だけ
  髪の色    設定画の髪との、明るさ・濃淡の幅・色みの差と、束の境の黒い線の多さ
見つからない＝良い、ではない。毛先の形・編み目の形は見ていない。"""
import numpy as np
from ..core.geom import Tree, unit
from .art import HAIR, Art
from .check import axes
from .measure import edges

NAME = "Halo_Hair"
WORN = ("冠", "頭の羽", "頭の花")                         # 髪に差す飾り
LIMIT = {"髪の肌": .4, "髪の生え際": 25., "髪の流れ": 40., "髪の貫通": 3., "髪の輪郭": 10., "髪の色": 1.}
UNIT = {"髪の肌": "cm²", "髪の生え際": "%", "髪の流れ": "度", "髪の貫通": "cm", "髪の輪郭": "mm", "髪の色": "倍"}
VIEWS = [(y, 0) for y in range(0, 360, 30)] + [(y, 35) for y in range(0, 360, 60)] + [(y, -20) for y in (0, 45, 90, 180, 270, 315)]


def _hair(s): return s.base.parts.get(NAME)


def _mark(s, name, ids, kind="pin"):
    from ..notes_auto import spot
    p = s.base.parts[name]; at = [spot(s, name, p, int(v)) for v in ids]; return dict(kind=kind if len(at) > 1 else "pin", at=at)


def _view(s, marks, yaw, pitch=3., wide=.5): from ..notes_auto import look_at; return dict(look_at(s, marks, yaw, pitch, wide=wide), hidden=[])      # 髪の印は、何も隠さずに見る


def _solid(s, skip=()):
    """描かれている部品を1つの網目に → (点, 三角, 三角の持ち主の番号, 部品名)。休止の形"""
    off = set(getattr(s.base, "helpers", ())); L = [(n, p) for n, p in s.base.parts.items() if n not in off and not n.startswith(tuple(skip) or ("\0",)) and any(getattr(m, "visible", True) for m in p.mats)]; o = np.cumsum([0] + [len(p.V) for _, p in L]); return np.concatenate([p.V for _, p in L]), np.concatenate([p.T + k for (_, p), k in zip(L, o)]), np.repeat(np.arange(len(L)), [len(p.T) for _, p in L]), [n for n, _ in L]


def skin(eyes, px=200, size=.36):
    from ..make.hair import hairline
    from ..notes_auto import SKIN, lumps
    from ..strand.head import Head
    s = eyes.scene
    if _hair(s) is None or SKIN not in s.base.parts: return []
    V, T, own, names = _solid(s); tr = Tree(V, T); C = Head.of(s.base).C; k = names.index(SKIN); p = s.base.parts[SKIN]; first = int(np.flatnonzero(own == k)[0]); g = ((np.arange(px) + .5) / px - .5) * size; X, Y = np.meshgrid(g, -g); cell = (size / px * 100) ** 2; out = []
    for y, pitch in VIEWS:
        r, u, n = axes(y, pitch); O = (C + [0, 0, .01] + X[..., None] * r + Y[..., None] * u + n).reshape(-1, 3); d, t = tr.ray(O, np.broadcast_to(-n, O.shape) + 0., 1.6); h = np.flatnonzero((t >= 0) & (own[np.maximum(t, 0)] == k)); q = O[h] - n * d[h, None]; e = q - C; m = np.arcsin(np.clip(e[:, 2] / np.linalg.norm(e, axis=1), -1, 1)) > hairline(np.arctan2(e[:, 1], e[:, 0])) + np.radians(6); h, q = h[m], q[m]
        for i in lumps(q, .008):
            a = len(i) * cell
            if a < LIMIT["髪の肌"]: break
            c = q[i[np.linalg.norm(q[i] - q[i].mean(0), axis=1).argmin()]]; f = p.T[int(t[h[i[np.linalg.norm(q[i] - c, axis=1).argmin()]]]) - first]; M = [_mark(s, SKIN, [f[np.linalg.norm(p.V[f] - c, axis=1).argmin()]])]
            out.append(dict(find="髪の肌", value=round(a, 1), text=f"髪のすき間から、生え際の内側の肌が{a:.1f}cm² 見える", want="近い束の付け根を広げるか、下に1本足してふさぐ", marks=M, view=_view(s, M, y, pitch), score=(a / LIMIT["髪の肌"]) ** .5))
    return out


FACE = .0938                                              # RIM の高さを決めた頭の、目からあごまで（m）
RIM = {"もみあげ": [(a, z) for a in (110, 113, 116) for z in range(-5, -61, -5)], "耳の上": [(a, z) for a in range(80, 109, 4) for z in range(-6, -int((108 - a) * .9) - 13, -5)],
       "耳の後ろ": [(a, z) for a in range(52, 74, 4) for z in range(-40, -86, -5)], "うなじ": [(a, z) for a in range(3, 41, 5) for z in range(-45, -101, -6)]}      # [向き, 高さ mm]。目からあごまで 94 mm の頭での値


def rim(eyes, near=.010):
    from ..notes_auto import SKIN
    from ..strand.head import Head
    from .ops import on_skin
    s = eyes.scene; h = _hair(s)
    if h is None or SKIN not in s.base.parts: return []
    H = Head.of(s.base); C, L = H.C, s.base.landmarks; k = (L["eye"][2] - L["chin"][2]) / FACE; tr = Tree(h.V, h.T); p = s.base.parts[SKIN]; out = []
    for name, pts in RIM.items():
        for sg, side in ((1, "左"), (-1, "右")):
            a, z = np.array(pts, float).T; P, ok = on_skin(H, sg * a, z * k); P = P[ok]
            if not len(P): continue
            o = unit(P); t, f = tr.ray(C + P - o * .004, o + 0., near + .004); bare = f < 0; v = 100 * bare.mean()
            if v < LIMIT["髪の生え際"]: continue
            c = C + P[bare].mean(0); M = [_mark(s, SKIN, [int(np.linalg.norm(p.V - (C + P[bare][np.linalg.norm(C + P[bare] - c, axis=1).argmin()]), axis=1).argmin())])]; y = float(np.degrees(np.arctan2(c[1] - C[1], c[0] - C[0])))
            out.append(dict(find="髪の生え際", key=f"髪の生え際:{name}{side}", value=round(float(v)), text=f"{side}の{name}に毛が無い（{v:.0f}% が素肌）", want="halo hair の rim で、肌に沿う毛を足す", marks=M, view=_view(s, M, y, -12 if name == "うなじ" else 3., .3), score=v / LIMIT["髪の生え際"]))
    return out


def flow(eyes, cells=4):
    """毛の向きが、設定画と大きく違う所（つむじから放射して、横髪が頭頂から生えて見えるなど）"""
    from scipy.ndimage import label
    from .measure import flow as angle
    s = eyes.scene; h = _hair(s); a, sheet = _art(s) if h is not None and h.uv is not None else (None, None); out = []
    for i, c in enumerate(a.cams(sheet)) if a is not None else ():
        if abs(c["pitch"]) > 1 or i not in a.sure: continue
        d, who, P = angle(h, a, sheet, i); G, n = label(d > LIMIT["髪の流れ"], np.ones((3, 3)))
        for k in range(1, n + 1):
            m = G == k
            if m.sum() < cells: continue
            val = float(np.median(d[m])); w = who[m]; ids, num = np.unique(w, return_counts=True); X = P[m]; at = X[np.argmin(np.linalg.norm(X - X.mean(0), axis=1))]; M = [_mark(s, NAME, [int(np.linalg.norm(h.V - at, axis=1).argmin())])]; out.append(dict(find="髪の流れ", value=round(val), text=f"「{h.pieces[ids[num.argmax()]]}」などの毛の向きが、設定画と{val:.0f}度違う", want="束を、絵の毛の向きに流し直す（頭の上は sweep、面は trace・shell）", marks=M, view=_view(s, M, -c["yaw"], 12., .4), score=val / LIMIT["髪の流れ"] * (m.sum() / cells) ** .5))
    best = []
    for q in sorted(out, key=lambda q: -q["score"]):
        c = np.array(q["marks"][0]["at"][0]["rest"])
        if all(np.linalg.norm(c - o) > .07 for o, _ in best): best.append((c, q))
    return [q for _, q in best[:4]]


def cross(eyes):
    from ..notes_auto import lumps, of_frame
    s = eyes.scene
    if _hair(s) is None: return []
    s.pose_name, s.hidden = "立ち", set(); f = s.frame(); V, names = f.world_V, f.part_names; k = names.index(NAME); own = f.tri_part; off = {i for i, n in enumerate(names) if n.startswith((*WORN, "背中の羽")) or n == NAME or n in getattr(s.base, "helpers", ())}; other = f.T[~np.isin(own, list(off))]; oid = own[~np.isin(own, list(off))]; hair = f.T[own == k]; lo, hi = V[hair].min((0, 1)) - .01, V[hair].max((0, 1)) + .01; near = ((V[other] > lo) & (V[other] < hi)).all(2).any(1); other, oid = other[near], oid[near]
    if not len(other): return []
    def hits(A, B, ids):
        """A の辺が B の面を通る点 → (点, A の点の番号, B の三角の番号)"""
        E = np.unique(np.sort(np.concatenate([A[:, [0, 1]], A[:, [1, 2]], A[:, [2, 0]]]), 1), axis=0); d = V[E[:, 1]] - V[E[:, 0]]; L = np.linalg.norm(d, axis=1); m = (L > 1e-6) & (L < .2); E, d, L = E[m], d[m], L[m]; t, j = Tree(V, B).ray(V[E[:, 0]], d / L[:, None] + 0., .2); m = (j >= 0) & (t < L); return V[E[m, 0]] + d[m] / L[m, None] * t[m, None], E[m, 0], j[m]
    P, v, j = hits(hair, other, oid); who = oid[j]; Q, w, j = hits(other, hair, None); first = np.zeros(len(V), int); first[other.ravel()] = np.repeat(oid, 3); P, v, who = np.concatenate([P, Q]), np.concatenate([v, hair[j, 0]]), np.concatenate([who, first[w]])
    if not len(P): return []
    tr = Tree(V, f.T[~np.isin(own, [i for i, n in enumerate(names) if n in getattr(s.base, "helpers", ())])]); seen, best = np.zeros(len(P), bool), np.zeros(len(P))
    for a in range(0, 360, 30):      # 外のどこかの向きから見えるか
        d = np.array([np.sin(np.radians(a)), -np.cos(np.radians(a)), .05]); d /= np.linalg.norm(d); free = ~(tr.ray(P + d * .004, np.broadcast_to(d, P.shape) + 0., 1.5)[0] < 1.5); best[free & ~seen] = a; seen |= free
    out = []
    for n in np.unique(who[seen]):
        m = np.flatnonzero(seen & (who == n))
        for i in lumps(P[m], .02)[:4]:
            i = m[i]; c = P[i]; ax = np.linalg.svd(c - c.mean(0), full_matrices=False)[2][0] if len(i) > 2 else np.array([0, 0, 1.]); long = float(np.ptp((c - c.mean(0)) @ ax)) * 100
            if long < LIMIT["髪の貫通"]: continue
            o = i[((c - c.mean(0)) @ ax).argsort()]; at = [of_frame(s, f, int(v[q])) for q in o[np.unique(np.linspace(0, len(o) - 1, 6).astype(int))]]; M = [dict(kind="pin", at=at)]; a = np.radians(best[i]); yaw = float(np.degrees(np.arctan2(np.sin(a).mean(), np.cos(a).mean()))); out.append(dict(find="髪の貫通", key=None, value=round(long, 1), text=f"髪と「{names[n]}」が{long:.0f}cm にわたって刺し合う", want="髪を外へ逃がすか、相手の付け根を髪の外に出す", marks=M, view=_view(s, M, yaw), score=(long / LIMIT["髪の貫通"]) ** .5))
    return out


def _art(s):
    """基準にする頭のシート。hair_marks.json に "main": true を書いた物、無ければ向きがいちばん多い物"""
    f = s.folder / "hair_marks.json"
    if not f.is_file(): return None, None
    a = Art(s.folder, s.base.landmarks); L = [n for n in a.marks if (s.folder / "design" / f"{n}_parts.png").is_file() and sum(abs(c.get("pitch", 0)) < 1 for c in a.spec(n)["cams"]) > 4]; return (a, max(L, key=lambda n: (bool(a.ref(n).get("main")), len(a.spec(n)["cams"])))) if L else (None, None)


def outline(eyes, px=1024, step=.01):
    from ..strand.head import Head
    s = eyes.scene; h = _hair(s); a, sheet = _art(s) if h is not None else (None, None)
    if a is None: return []
    try: a.dome(sheet, Head.of(s.base))      # 後ろ向きのコマの、左右のずれも直しておく
    except ValueError: pass
    D, at, cams, Z = edges(h, a, sheet, px, step, s.base.landmarks["chin"][2] - .01)
    yaw = [c["yaw"] for c in cams]; find = lambda y: next((j for j, v in enumerate(yaw) if abs((v - y + 180) % 360 - 180) < 13 and abs(cams[j]["pitch"]) < 1), None); out = []
    for i, c in enumerate(cams):
        if i not in a.sure: continue      # 向きを目分量で書いたコマは、確かめる相手にだけ使う
        for sd in (-1, 1):
            run = []
            for q in [*Z, None]:
                k = (i, sd, round(float(q), 3)) if q is not None else None; v = D.get(k, 0.)
                for j in {find(yaw[i] + 180), find(-yaw[i])} - {None, i} if v else ():
                    o = D.get((j, -sd, k[2]))
                    if o is not None: v = 0. if v * o <= 0 else min(v, o, key=abs)
                if abs(v) >= LIMIT["髪の輪郭"] and (not run or run[-1][1] * v > 0): run.append((k, v)); continue
                if len(run) * step >= .05:
                    val = float(np.median([r[1] for r in run])); pick = [run[int(r)] for r in np.unique(np.linspace(0, len(run) - 1, 8).astype(int))]; M = [_mark(s, NAME, [at[r[0]][0] for r in pick], "trace"), dict(kind="ideal", free=[[round(float(x), 5) for x in s.root[:3, :3] @ (h.V[at[r[0]][0]] + c["r"] * (at[r[0]][1] - h.V[at[r[0]][0]] @ c["r"]))] for r in pick])]
                    out.append(dict(find="髪の輪郭", value=round(abs(val), 1), text=f"髪の輪郭が、設定画より{abs(val):.0f}mm {'太い' if val > 0 else '細い'}（高さ{run[0][0][2] * 100:.0f}〜{run[-1][0][2] * 100:.0f}cm）", want="緑の線（設定画の端）まで" + ("引っこめる" if val > 0 else "出す"), marks=M, view=_view(s, M, -yaw[i]), score=abs(val) / LIMIT["髪の輪郭"] * (len(run) / 6) ** .5))
                run = [(k, v)] if abs(v) >= LIMIT["髪の輪郭"] else []
    best = []      # 向きを替えて同じ所を何度も拾うので、離れた所だけを大きい順に
    for q in sorted(out, key=lambda q: -q["score"]):
        c = np.mean([m["rest"] for m in q["marks"][0]["at"]], 0)
        if all(np.linalg.norm(np.abs(c) - np.abs(o)) > .07 for o, _ in best): best.append((c, q))
    return [q for _, q in best[:4]]


def tone(rgb, mask):
    """髪の画素 → 明るさの中央・幅（10〜90%）・色み a b（どれも Lab）と、細い黒い線の割合 %"""
    import cv2
    a = cv2.cvtColor((np.asarray(rgb, np.float32) / 255), cv2.COLOR_RGB2LAB); m = cv2.erode(mask.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0; L = a[..., 0]; q = np.percentile(L[m], [10, 50, 90]); line = cv2.morphologyEx(L, cv2.MORPH_BLACKHAT, np.ones((7, 7), np.uint8)); return dict(明=q[1], 幅=q[2] - q[0], a=float(np.median(a[m, 1])), b=float(np.median(a[m, 2])), 線=100 * float((line[m] > 22).mean()))


def colour(eyes, px=560):
    """正面と真後ろの、頭のまわりを同じ大きさで比べる"""
    import cv2
    from ..strand.head import Head
    s = eyes.scene; h = _hair(s); a, sheet = _art(s) if h is not None else (None, None)
    if a is None: return []
    from ..notes import FOV
    C = Head.of(s.base).C; low = s.base.landmarks["chin"][2]; cams = a.cams(sheet); keep = s.view(), s.size; R = {}
    for want in (0, 180):
        i = min((i for i, c in enumerate(cams) if abs(c["pitch"]) < 1), key=lambda i: abs((cams[i]["yaw"] - want + 180) % 360 - 180)); c = cams[i]; H = .34; k = H / c["h"]; f = a.flat(sheet, i, C); im = cv2.getRectSubPix(np.ascontiguousarray(a.tile(sheet, i, None, 1024)), (int(1024 * k),) * 2, tuple(float(v * 1024) for v in f)); lab = cv2.getRectSubPix(a.mask(sheet, i, HAIR, 1024).astype(np.uint8) * 255, (int(1024 * k),) * 2, tuple(float(v * 1024) for v in f)); A = cv2.resize(im, (px, px), interpolation=cv2.INTER_AREA); m = cv2.resize(lab, (px, px)) > 200
        s.go(dict(yaw=-c["yaw"], pitch=0., dist=H * s.scale / (2 * np.tan(np.radians(FOV / 2))), target=(s.root[:3, :3] @ C + s.root[:3, 3]).tolist(), pose="立ち", face="なし")); B = s.draw((px, px), 2); f = s.frame(); e, v, p = s.matrices(); g = (np.arange(px) + .5) / px * 2 - 1; X, Y = np.meshgrid(g / p[0, 0], -g / p[1, 1]); d = unit(np.stack([X, Y, -np.ones_like(X)], -1).reshape(-1, 3) @ v[:3, :3]) + 0.; vis = np.isin(f.tri_part, [j for j, n in enumerate(f.part_names) if n not in getattr(s.base, "helpers", ())]); own = f.tri_part[vis]; t = Tree(f.world_V, f.T[vis]).ray(np.broadcast_to(e, d.shape) + 0., d, 9.)[1]; w = ((t >= 0) & (own[np.maximum(t, 0)] == f.part_names.index(NAME))).reshape(px, px)
        z = C[2] + (.5 - (np.arange(px) + .5) / px) * H; m[z < low], w[z < low] = False, False
        if m.sum() > 4000 and w.sum() > 4000: R[want] = tone(A, m), tone(B, w)
    s.go(keep[0]); s.size = keep[1]; out = []
    if not R: return []
    M = lambda y: [_mark(s, NAME, [int(np.linalg.norm(h.V - (C + axes(y, 25)[2] * .16), axis=1).argmin())])]
    def add(key, y, val, text, want): m = M(y); out.append(dict(find="髪の色", key=key, value=round(val, 2), text=text, want=want, marks=m, view=_view(s, m, -y, wide=.4), score=val))
    say = {0: "正面", 180: "真後ろ"}
    for y, (p, q) in R.items():
        if p["幅"] / max(q["幅"], 1e-6) > 1.6: add(f"幅{y}", y, p["幅"] / max(q["幅"], 1e-6), f"{say[y]}の髪の濃淡が、設定画より狭い（明るさの幅 {q['幅']:.0f}、設定画 {p['幅']:.0f}）", "paint.tones に、設定画の色と割合を書く")
        if abs(p["明"] - q["明"]) > 7: add(f"明{y}", y, abs(p["明"] - q["明"]) / 7, f"{say[y]}の髪が、設定画より{'暗い' if q['明'] < p['明'] else '明るい'}（{q['明']:.0f}、設定画 {p['明']:.0f}）", "paint.tones の色か割合を直す")
        d = float(np.hypot(p["a"] - q["a"], p["b"] - q["b"]))
        if d > 4: add(f"色{y}", y, d / 4, f"{say[y]}の髪の色みが、設定画と違う（赤 {q['a'] - p['a']:+.1f}、黄 {q['b'] - p['b']:+.1f}）", "paint.tones の色みを直す")
        if q["線"] > 2.2 * p["線"] + .8: add(f"線{y}", y, q["線"] / max(p["線"], .5), f"{say[y]}の髪に、束の境の黒い線が多い（{q['線']:.1f}%、設定画 {p['線']:.1f}%）", "根元側の線を seam で消すか、細い線 paint.lines を減らす")
    colour.last = R; return out


FIND = {"髪の肌": skin, "髪の生え際": rim, "髪の流れ": flow, "髪の貫通": cross, "髪の輪郭": outline, "髪の色": colour}
