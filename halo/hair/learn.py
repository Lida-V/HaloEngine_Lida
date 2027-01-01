# Copyright (c) 2026 Lida
"""絵から、髪型の見本を作る。

    python -m halo hair --learn 名前 --art 絵.png --color "#8a5a44"      取り込んで、束を読み、見本を作る（色分けは 絵_parts.png か --parts）
    python -m halo hair --learn 名前 --art 絵.png --seeds 種.json        色分けの絵が無いとき。種の点を数か所打つと、線画の線を境に色分けを作る（seeds.py）
    python -m halo hair --learn 名前 --grid 図.png                        絵に目盛りと、読んだ束の縁を重ねる（手順に書く数を読む）
    python -m halo hair --learn 名前                                      手順を直したあと、作り直す
    python -m halo hair --styles 名前 --out 図.png                        手本の絵と、リダに着せた3Dを4方向で並べる

絵は、正面・斜め45度・真横（右向き）・真後ろを横に並べた1枚。斜めは無くてもよい（--views 0,-,1,2）。大きさ・位置・顔の幅は、目とあごと鼻を読んで見本の頭にそろえる。
色分けは 前髪 #00FFFF・横髪 #0080FF・後ろ髪 #008000・髪留め #FFFF00・肌 #FF8000・目 #FF00FF・服 #FFFFFF・背景 #000000。ほかの色の絵は --palette '{"後ろ髪":["#663300"],"飾り":["#c0c0ff"]}'。飾りは、髪の上に載って髪を隠している物。

手順は assets/hair/recipes/<名前>.json。上から順に束を足す。
  {"name", "tags", "color", "sheet", "row", "read": {…}, "leaves": [{"make": "read"}, …], "cap": {…}, "fit": {…}, "more": [操作…], "sway": […]}
make は readart.py の関数の名前で、残りはその引数。数はすべて、目を 0・目からあごまでを 1 とした比。
  read    絵から自動で読んだ束を、ここへ入れる。何を読むかは、いちばん外の read に書く（front・side・back・under を false で止める。tied 結ぶ髪、fall 背中へ垂れる髪の奥行き）
  ink     線画の輪郭を自動で拾う束。束1本につき、根元から毛先へ線を1本書くだけでよい（ink.py）
  wisps   はね毛・後れ毛・細い房を、絵から自動で拾う束（wisps.py）。ほかの束を全部書いた、いちばん後ろに置く。要らない束は skip に番号を書く。least 拾う長さ、most 本数の上限
  drawn   絵の線をなぞった束。root 集まる所、left・right 両わきの線、P は "n-.7,.4 m-.7,.2 t-.68,.05 …"（n 切れ込み・t 毛先・m 途中）
  edges   2本の縁 A・B の間の束。点は [前, 左, 高さ]            curtain  背中を覆う幕
  slick   頭になでつけた髪（頭頂から下へ）      combed  結び目へなでつけた髪（生え際から結び目へ。low と flip に "絵" と書くと、絵から読む）      tube  結んだ尾（C に "絵" と書くと、真横の絵から道筋と太さを読む）      orb  団子      tuft  はね毛
自動で下書きするのは、下ろす髪・前髪の無い分け目・1つか2つに結んだ尾・団子・細い束まで（髪留めの色分けが要る）。編み込み・巻き髪・ハーフアップの小さな尾は、手順に書き足す。下書きは下地なので、はね毛や前髪の細い束も --grid の図で読んで書き足す。"""
import copy, inspect, json
from pathlib import Path
import numpy as np
from . import readart as R
from .ink import ink
from .readart import DIR, PAL, Sheet
from .wisps import wisps

RECIPES = DIR.parent / "recipes"
MAKE = {**{n: getattr(R, n) for n in ("drawn", "edges", "curtain", "slick", "combed", "tube", "orb", "tuft")}, "ink": ink, "wisps": wisps}
KEYS = {"name", "tags", "color", "sheet", "row", "read", "leaves", "cap", "fit", "more", "sway", "note"}
LENS = {"前髪": dict(body=.26, swell=.30), "横髪": dict(body=.26, swell=.30), "後ろ": dict(body=.20, swell=.25), "横後ろ": dict(body=.20, swell=.25)}      # 自動で読んだ束の、断面のふくらみ
CELL = 1024                                              # 取り込んだ絵の、1コマの画素
LAY = dict(short=(.397, .62, .76), long=(.221, .337, .635))      # 目の高さ・あごの高さ・鼻先の場所。長い髪は、毛先まで入るように頭を小さく置く
SPACE = .908                                             # 見本の絵の、両目の間（目からあごまでを 1 として）
NAMES = {"前髪": "front", "横髪": "side", "後ろ髪": "back", "髪留め": "tie", "肌": "skin", "目": "eye", "服": "cloth", "背景": "none", "飾り": "hide"}
LEGEND = {"front hair (bangs)": "#00FFFF", "side hair in front of the ears": "#0080FF", "back hair": "#008000", "hair ties": "#FFFF00", "skin": "#FF8000", "whole eyes": "#FF00FF", "clothes": "#FFFFFF"}


def points(P):
    """線の点。"n-.7,.4 m-.7,.2" の文字でも、[["n", -.7, .4], …] の並びでもよい"""
    bad = ValueError(f'線の点は "n-.7,.4 m-.7,.2 t-.68,.05 n-.5,.6" のように書いてください（今は {str(P)[:40]!r}）')
    try: Q = [(a[0], *(float(v) for v in a[1:].split(","))) for a in P.split()] if isinstance(P, str) else [(p[0], float(p[1]), float(p[2])) for p in P]
    except (ValueError, TypeError, IndexError): raise bad from None
    if not all(len(q) == 3 and q[0] in ("n", "m", "t") for q in Q): raise bad
    k = "".join(q[0] for q in Q).replace("m", "")
    if len(k) < 3 or k[0] != "n" or k[-1] != "n" or "nn" in k: raise ValueError(f"線の点は、切れ込み n で始まって n で終わり、n と n の間に毛先 t が要ります（今の並びは {k or 'なし'}）")
    return Q


def recipe(name):
    f = RECIPES / f"{name}.json"
    if not f.is_file(): raise ValueError(f"「{name}」の手順がありません（{f.name}）。新しく作るときは --art で絵を渡してください。あるのは {'、'.join(sorted(x.stem for x in RECIPES.glob('*.json')))}")
    r = json.loads(f.read_text("utf8")); x = set(r) - KEYS
    if x: raise ValueError(f"手順「{name}」に知らない項目があります：{'、'.join(sorted(x))}")
    return r


def leaves(r):
    """手順 → (読んだ絵, かさ hull, 顔のわきの縁 cheek, 束)"""
    q = copy.deepcopy(r.get("read") or {}); miss = [f for f in (f"{r['sheet']}.json", f"{r['sheet']}.png", f"{r['sheet']}_parts.png") if not (DIR / f).is_file()]
    if miss: raise ValueError(f"手本の絵がありません：{'、'.join(miss)}（配布版には、見本の元の絵を入れていません。--art で渡した絵から作った見本は、作り直せます）")
    S = Sheet(r["sheet"], r["row"])
    if q.get("fall") == "auto": q["fall"] = fall(S)
    try: T = R.trace(r["sheet"], r["row"], raw=DIR / f"{r['sheet']}_parts.png", **q)
    except TypeError as e: raise ValueError(f"手順の read：{e}") from None
    out = []
    for i, l in enumerate(r["leaves"]):
        l = copy.deepcopy(l); m = l.pop("make", None)
        if m == "read":
            own = r.get("sheet", "").startswith("絵_"); out += [{**(LENS.get(x["id"].split(" ")[0], {}) if own else {}), **x, **l} for x in T["leaves"] if not (own and "L" in x and x["L"][-1][1] > .75)]; continue      # 頭の上で終わる「先」は、色分けの範囲の角で、毛先ではない
        if m not in MAKE: raise ValueError(f"手順の {i + 1} 番目：make は read・{'・'.join(MAKE)} のどれかです（今は {m!r}）")
        f = MAKE[m]; k = inspect.signature(f).parameters; miss = [a for a, p in k.items() if p.default is p.empty and p.kind == p.POSITIONAL_OR_KEYWORD and a not in l and a not in ("h", "S", "done")]; extra = [a for a in l if a not in k and not any(p.kind == p.VAR_KEYWORD for p in k.values())]
        if miss or extra: raise ValueError(f"手順の {i + 1} 番目（{m} {l.get('name', '')}）：" + (f"{'、'.join(miss)} がありません" if miss else f"知らない項目 {'、'.join(extra)}"))
        if m == "drawn": l["P"] = points(l["P"])
        top = T["hull"]
        if m == "tube" and l.get("C") == "絵":
            l["C"] = R.tail(S)
            if l["C"] is None: raise ValueError("tube の C を絵から読めません。読めるのは、真横の絵に髪留めと、その先の尾が1本写っているときだけです（C に [前, 左, 高さ, 太さ, 太さ] の点を書いてください）")
        if m in ("slick", "combed") and l.get("low") == "絵": top = R.hull(S, True, nape=True); l["low"] = R.nape(S, top)
        if m == "ink": l = {("other" if a == "else" else a): v for a, v in l.items()}
        x = f(**({"h": top} if "h" in k else {}), **({"S": S} if "S" in k else {}), **({"done": out, "base": ground(r)} if m == "wisps" else {}), **l); out += x if isinstance(x, list) else [x]
    open_ = [x for x in out if x.get("flip") == "絵"]
    if open_: f = R.flare(S, T["hull"], open_); [x.update(flip=f[x["id"]]) for x in open_]
    if own_colours(r["sheet"]): hues(r, out)
    ids = [x["id"] for x in out]; twice = sorted({x for x in ids if ids.count(x) > 1})
    if twice: raise ValueError(f"手順「{r['name']}」：同じ名前の束があります（{'、'.join(twice)}）。name を変えてください")
    return S, T["hull"], T["cheek"], out


def ground(r):
    """髪の地の色（RGB）"""
    from .paint import rgb
    return rgb(json.loads((DIR / f"{r['sheet']}.json").read_text("utf8"))["ramps"][r["row"]][6])


def own_colours(sheet, least=.04): return json.loads((DIR / f"{sheet}.json").read_text("utf8")).get("many", 0) > least


def hues(r, L, n=9, far=15.):
    """束ごとの色の並び（根元 → 毛先）を、絵から読む。髪の地の色と違う束だけに dye を付ける"""
    import cv2
    from PIL import Image
    from .paint import rgb as hx
    Image.MAX_IMAGE_PIXELS = None; im = np.asarray(Image.open(DIR / f"{r['sheet']}.png").convert("RGB")); w = im.shape[1] // 4; S = Sheet(r["sheet"], r["row"]); m = json.loads((DIR / f"{r['sheet']}.json").read_text("utf8")); base = hx(m["ramps"][r["row"]][6]); lab = lambda c: cv2.cvtColor(np.asarray(c, np.float32).reshape(1, -1, 3) / 255, cv2.COLOR_RGB2LAB)[0]; k = w / S.w; b0 = lab(base)[0]
    for l in L:
        if "dye" in l or l.get("blank"): continue
        A, B = (np.asarray(l[q], float) for q in (("L", "R") if "L" in l else ("PL", "PR") if "PL" in l else ("A", "B"))); A, B = (x if x.shape[1] == 2 else R.plane(x, l["view"]) for x in (A, B)); t = (np.arange(n * 5) + .5) / (n * 5); g = np.linspace(0, 1, len(A)); f = lambda M: np.stack([np.interp(t, g, M[:, i]) for i in (0, 1)], 1); u = np.linspace(.14, .86, 15)[None, :, None]; q = f(A)[:, None] * (1 - u) + f(B)[:, None] * u; i = R.VIEW[l["view"]]; sg = -1. if l["view"] == "back" else 1.
        px = ((S.x0[l["view"]] * S.w + sg * q[..., 0] * S.u) * k).astype(int).clip(0, w - 1); py = ((S.eye * S.w - q[..., 1] * S.u) * k).astype(int).clip(0, w - 1); hair = cv2.erode(S.mask(l["view"], "front", "side", "back").astype(np.uint8), np.ones((5, 5), np.uint8)) > 0; ok = hair[(py / k).astype(int).clip(0, S.w - 1), (px / k).astype(int).clip(0, S.w - 1)]; c = im[r["row"] * w + py, i * w + px].astype(float); D = []
        for j in range(n):
            s = np.s_[j * 5:(j + 1) * 5]; e = c[s][ok[s]]
            if len(e) < 6: D.append(None); continue
            y = e @ [.3, .59, .11]; D.append(np.median(e[(y >= np.percentile(y, 35)) & (y <= np.percentile(y, 90))], 0))
        Y = [None if d is None else lab(d)[0] for d in D]; odd = [y is not None and np.linalg.norm((y - b0)[1:]) > far * .6 for y in Y]; D = [None if d is None or (odd[j] and not any(odd[i] and np.linalg.norm((Y[i] - Y[j])[1:]) < 2.2 * far for i in (j - 1, j + 1) if 0 <= i < n)) or Y[j][0] > max(b0[0] + 7, 93) else d for j, d in enumerate(D)]      # 1か所だけの色と、背景の白は、読み違い
        g = [j for j, d in enumerate(D) if d is not None]
        if len(g) < 2: continue
        D = np.stack([np.interp(np.arange(n), g, [D[j][a] for j in g]) for a in range(3)], 1); Q = lab(D); d = np.linalg.norm((Q - b0)[:, 1:], axis=1)
        if d.max() < far: continue
        D = np.where((d < far * .6)[:, None], base, D); at = np.r_[0, (np.arange(n) + .5) / n, 1]; D = np.concatenate([D[:1], D, D[-1:]]); keep = [0]      # 色の変わる所だけ残す
        for j in range(1, len(D) - 1):
            a, e = keep[-1], j + 1; w_ = (at[j] - at[a]) / (at[e] - at[a])
            if np.abs(D[j] - (D[a] * (1 - w_) + D[e] * w_)).max() > 9: keep.append(j)
        keep.append(len(D) - 1); l["dye"] = [[round(float(at[j]), 3), "#" + "".join(f"{int(round(v)):02x}" for v in D[j])] for j in keep]


def make(r):
    """手順 → 髪型の見本（styles.py が読む形）"""
    S, h, c, L = leaves(r); m = json.loads((DIR / f"{r['sheet']}.json").read_text("utf8"))
    d = {k: r[k] for k in ("name", "tags", "color", "sheet", "row")}; d["ramp"] = m["ramps"][r["row"]]
    d["ops"] = [dict(op="cap", id="地", **{"shade": .5, "inset": 3, **(r.get("cap") or {})}), dict(op="fit", id="髪", **{"carve": 6, **(r.get("fit") or {})}, sheet=r["sheet"], row=r["row"], hull=h, **({"skull": m["skull"]} if m.get("skull") else {}), cheek=c, leaves=L), *(r.get("more") or [])]
    if r.get("sway"): d["sway"] = r["sway"]
    d["length"] = round(float(np.interp(1 / R.reach(d["ops"], -1.) * .9 + .1, [.36, 1, 2, 3, 4, 6], [-53, -131, -228, -380, -560, -920]))); return json.loads(json.dumps(d, ensure_ascii=False))


def save(name):
    """手順から見本を作って書く"""
    d = make(recipe(name)); f = DIR / f"{d['name']}.json"; t = f.with_suffix(".tmp"); t.write_text(json.dumps(d, ensure_ascii=False), encoding="utf8"); t.replace(f); return d


# ---- 絵の取り込み

def rgb(c): c = c.lstrip("#"); return tuple(int(c[i:i + 2], 16) for i in (0, 2, 4))


def snap(a, palette=None):
    """色分けの絵 → 名前の番号（PAL の順、次に cloth・none・hide）。palette は {名前: [色…]}"""
    names = [*PAL, "cloth", "none", "hide"]; col = [(names.index(k), v) for k, v in PAL.items()] + [(6, (255, 255, 255)), (7, (0, 0, 0))]
    for k, v in (palette or {}).items():
        n = NAMES.get(k, k)
        if n not in names: raise ValueError(f"色分けの名前「{k}」が分かりません。使えるのは {'・'.join(NAMES)} です")
        v = [v] if isinstance(v, str) else v; col = [c for c in col if not any(np.abs(np.subtract(c[1], rgb(x))).sum() < 60 for x in v)] + [(names.index(n), rgb(x)) for x in v]
    c = np.array([x for _, x in col], np.int16); i = np.array([x for x, _ in col]); a = np.asarray(a).astype(np.int16); return np.concatenate([i[np.abs(a[y:y + 256][:, :, None] - c[None, None]).sum(-1).argmin(-1)] for y in range(0, len(a), 256)])


def bare(k):
    """飾りで隠れた髪を埋める。髪にはさまれた飾りは、いちばん近い髪とみなし、髪から外へ出た飾りは背景にする"""
    import cv2
    from scipy.ndimage import distance_transform_edt
    hide = k == 8
    if not hide.any(): return k
    hair = np.isin(k, (0, 1, 2)); w = len(k); r = lambda v: cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * round(v * w) + 1,) * 2); big = np.pad(hair.astype(np.uint8), w // 6); near = cv2.morphologyEx(big, cv2.MORPH_CLOSE, r(.075))[w // 6:-(w // 6), w // 6:-(w // 6)] > 0; j = distance_transform_edt(~hair, return_distances=False, return_indices=True); return np.where(hide, np.where(near, k[j[0], j[1]], 7), k)


def unveil(a, k):
    """飾りの下の髪の色を、まわりの髪の色で埋めた絵（髪の濃淡を読むときだけに使う）"""
    import cv2
    if not (k == 8).any(): return a
    w = len(k); far = cv2.dilate((k == 8).astype(np.uint8), np.ones((max(3, round(.014 * w)) | 1,) * 2, np.uint8)) > 0; hair = np.isin(k, (0, 1, 2)) & ~far; out = a.astype(np.float32); left = far.copy()
    for r in (.03, .08, .25):      # 飾りの縁の暗い線を引き延ばさないよう、近くの髪の平均の色で埋める。近くに髪が無い所だけ、広く見る
        g = lambda x: cv2.GaussianBlur(x, (0, 0), r * w / 4) if r > .1 else cv2.GaussianBlur(x, (0, 0), r * w); d = 4 if r > .1 else 1; m = cv2.resize(hair.astype(np.float32), None, fx=1 / d, fy=1 / d, interpolation=cv2.INTER_AREA); q = cv2.resize(a.astype(np.float32) * hair[..., None], None, fx=1 / d, fy=1 / d, interpolation=cv2.INTER_AREA); n = cv2.resize(g(m), hair.shape[::-1]); c = cv2.resize(g(q), hair.shape[::-1]); go = left & (n > .02); out[go] = c[go] / n[go][:, None]; left &= ~go
    return np.clip(out, 0, 255).astype(np.uint8)


def largest(m):
    import cv2
    n, l, s, _ = cv2.connectedComponentsWithStats(m.astype(np.uint8)); return l == 1 + int(s[1:, cv2.CC_STAT_AREA].argmax()) if n > 1 else m


def face(m, eye):
    """肌の塊のうち、顔（目につながる塊。目が見えなければ、上半分でいちばん前へ出た塊）"""
    import cv2
    n, l, s, _ = cv2.connectedComponentsWithStats(m.astype(np.uint8))
    if n < 2: return m
    if eye is not None: return l == np.bincount(l[eye]).argmax()
    big = [i for i in range(1, n) if s[i, 4] > 2e-3 * m.size and s[i, 1] < .6 * len(m)] or [1 + int(s[1:, 4].argmax())]; return l == max(big, key=lambda i: s[i, 0] + s[i, 2])


def cutoff(k):
    """髪の下の端が、広い幅で一直線か（絵の切れ目）"""
    h = largest(np.isin(k, (0, 1, 2))); y = np.where(h.any(0), len(k) - 1 - h[::-1].argmax(0), -1); y = y[y >= 0]; return len(y) > 0 and int((y >= y.max() - 2).sum()) > .10 * len(k)


def marks(front, side):
    """色分けの正面と真横 → 目の高さ・あごの高さ・鼻先（どれも画素）と、両目の間・正面の中心"""
    import cv2
    w = len(front); e = front == 5; n, l, s, c = cv2.connectedComponentsWithStats(cv2.morphologyEx(e.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))); o = [i for i in range(1, n) if s[i, 4] > 2e-4 * w * w]
    if not o: raise ValueError("色分けの正面に、目（#FF00FF）が見つかりません。--marks 目,あご,鼻（正面と真横のコマでの割合 0〜1）を書くか、色分けを直してください")
    o = sorted(o, key=lambda i: -s[i, 4])[:2]; eye = float(np.mean([s[i, 1] + s[i, 3] / 2 for i in o])); two = len(o) == 2 and abs(c[o[0]][1] - c[o[1]][1]) < .05 * w; hx = np.flatnonzero(np.isin(front, (0, 1, 2))[int(eye)]); mid, gap = (float(np.mean([c[i][0] for i in o])), float(abs(c[o[0]][0] - c[o[1]][0]))) if two else (float(hx.min() + hx.max()) / 2 if len(hx) else w / 2, None)
    ek = largest(side == 5) if (side == 5).sum() > 1e-4 * w * w else None; f = face(np.isin(side, (4, 5)), ek); y = np.flatnonzero(f.any(1)); x = np.full(w, np.nan); x[y] = [np.flatnonzero(f[j]).max() for j in y]; es = np.flatnonzero(ek.any(1)) if ek is not None else []; ey = float((es.min() + es.max()) / 2) if len(es) else eye; g = np.arange(int(ey), min(int(ey + .5 * w), w - 2)); g = g[np.isfinite(x[g])]; j = int(g[: max(3, int(.62 * len(g)))][np.nanargmax(x[g[: max(3, int(.62 * len(g)))]])]); nose = float(x[j])
    # あごは、鼻の下で、顔の前の縁が首へ向かって急に下がる（または顔が途切れる）所
    d = max(3, round(.022 * w)); q = np.where(np.isfinite(x), x, 0.); h = np.arange(j + d, min(int(j + .5 * w), w - d - 1)); drop = q[h] - q[h + d]; hit = np.flatnonzero(drop > .05 * w)
    if not len(hit) or not np.isfinite(x[j:h[hit[0]]]).all(): raise ValueError("真横の色分けから、あごの高さを読めません。--marks 目,あご,鼻（正面と真横のコマでの割合 0〜1）を書いてください")
    k = int(h[hit[0]]); step = q[k:k + 2 * d] - q[k + 1:k + 2 * d + 1]; chin = float(k + int(step.argmax()) + 1); u = chin - ey; return dict(eye=eye - .016 * u, eye_side=ey - .016 * u, chin=chin + .013 * u, nose=nose, mid=mid, gap=gap)      # 見本の16種の絵で測った、読み取りのくせを引く


def cut(im, views, cols=None, rows=None):
    """並んだ絵 → [正面, 斜め, 真横, 真後ろ]。views は左上から数えたコマの番号（無い向きは None）"""
    H, W = im.shape[:2]
    if cols is None: cols = max((x for x in views if x is not None)) + 1 if W > 1.9 * H else 4
    rows = rows or (1 if W > 1.9 * H else max(1, round(H / (W / cols)))); w, h = W / cols, H / rows; out = []
    if not .45 < w / h < 2.2: raise ValueError(f"--views の番号と絵の形が合いません（横 {cols} × 縦 {rows} に分けると、1コマが {w:.0f}×{h:.0f} になります）。番号を直すか、横に並ぶコマの数を --cols で書いてください")
    for v in views:
        if v is None: out.append(None); continue
        if not 0 <= v < cols * rows: raise ValueError(f"--views の {v} 番目のコマがありません（この絵は {cols}×{rows} コマ）")
        out.append(im[int(v // cols * h):int((v // cols + 1) * h), int(v % cols * w):int((v % cols + 1) * w)])
    return out


def move(a, s, sx, p, q, fill, near=False, cell=CELL):
    """コマ a を s 倍（横は sx 倍）して、点 p が q に来るように、cell 角へ写す"""
    import cv2
    M = np.array([[s * sx, 0, q[0] - s * sx * p[0]], [0, s, q[1] - s * p[1]]]); return cv2.warpAffine(a, M, (cell, cell), flags=cv2.INTER_NEAREST if near else cv2.INTER_AREA if s < .8 else cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=fill)


def place(K, m, u, low):
    """髪の広がり → ((目の高さ, あごの高さ, 鼻先の場所), 1コマの画素)。ふつうは見本と同じ置き方。頭より高く上がる尾や、後ろへ張り出す尾は、切れないように頭を小さく置き、その分だけ細かく写す"""
    E, C, N = LAY["long" if low < -2.4 else "short"]; r = C - E; H = [(largest(np.isin(K[i], (0, 1, 2))), e) for i, e in ((0, "eye"), (2, "eye_side"))]; top = max((m[e] - np.flatnonzero(h.any(1)).min()) / u for h, e in H); x = np.flatnonzero(H[1][0].any(0)); back, front = (m["nose"] - x.min()) / u, max((x.max() - m["nose"]) / u, 0)
    if top * r <= E + .012 and -low * r <= 1 - E and back * r <= N + .01: return (E, C, N), CELL
    r = min(r, .95 / (top + max(-low, 1.6)), .95 / (back + front + .1)); E = .025 + top * r; return (round(E, 4), round(E + r, 4), round(min(max(N, back * r + .02), .98 - front * r), 4)), CELL * (1 if r > .17 else 2)


def bring(name, art, parts=None, views=(0, 1, 2, 3), palette=None, at=None, cols=None, rows=None, bald=None):
    """絵と色分け → assets/hair/styles/絵_<名前>（色・色分け・濃さ・読んだ印）。戻り値は、読んだ印と注意"""
    from PIL import Image
    from ..maps import prompts
    Image.MAX_IMAGE_PIXELS = None; art = Path(art); parts = Path(parts) if parts else art.with_name(f"{art.stem}_parts.png")
    if not art.is_file(): raise ValueError(f"絵がありません：{art}")
    if not parts.is_file(): raise ValueError(f"色分けの絵がありません：{parts}\n絵を参照に付けて、次の文で頼むと作れます（Nano Banana 3 など）。\n\n{prompts(LEGEND)['parts']}")
    a, b = (np.asarray(Image.open(f).convert("RGB")) for f in (art, parts))
    if abs(a.shape[1] / a.shape[0] - b.shape[1] / b.shape[0]) > .02: raise ValueError(f"絵 {a.shape[1]}×{a.shape[0]} と色分け {b.shape[1]}×{b.shape[0]} の縦横の比が違います。同じ配置の絵を使ってください")
    if a.shape != b.shape: b = np.asarray(Image.fromarray(b).resize(a.shape[1::-1], Image.NEAREST))
    A, B = cut(a, views, cols, rows), cut(b, views, cols, rows)
    if any(B[i] is None for i in (0, 2, 3)): raise ValueError("正面・真横・真後ろの3コマは、必ず要ります（--views 正面,斜め,真横,真後ろ。斜めだけは - でよい）")
    K = [None if x is None else snap(x, palette) for x in B]; warn = []; k = K[2]; f = np.isin(k, (4, 5)); hx = np.flatnonzero(np.isin(k, (0, 1, 2)).any(0))
    if f.any() and np.flatnonzero(f.any(0)).mean() < hx.mean(): A[2], K[2] = A[2][:, ::-1], K[2][:, ::-1]; warn.append("真横の絵が左向きだったので、左右を返して読みました")
    Z = [None if x is None else unveil(A[i], x) for i, x in enumerate(K)]; K = [None if x is None else bare(x) for x in K]; w = K[0].shape[1]; m = marks(K[0], K[2]) if at is None else dict(eye=at[0] * len(K[0]), eye_side=at[0] * len(K[2]), chin=at[1] * len(K[2]), nose=at[2] * K[2].shape[1], mid=w / 2, gap=None); u = m["chin"] - m["eye_side"]
    if u < .06 * w: raise ValueError(f"目とあごの間が {u:.0f} 画素しかありません。顔を大きく描いた絵を使うか、--marks で場所を書いてください")
    ends = [(m[e] - (np.flatnonzero(largest(np.isin(K[i], (0, 1, 2))).sum(1) > .004 * w).max())) / u for i, e in ((0, "eye"), (2, "eye_side"))]; low = min(ends); (EYE, CHIN, NOSE), size = place(K, m, u, low); s = (CHIN - EYE) * size / u; sx = 1. if m["gap"] is None else float(np.clip(SPACE * u / m["gap"], .85, 1.18)); hair = lambda x: np.isin(x, (0, 1, 2)); top = lambda x: float(np.flatnonzero(largest(hair(x)).any(1)).min()); span = lambda x, y: (lambda q: (q.min() + q.max()) / 2)(np.flatnonzero(hair(x)[int(y)])); y0 = m["eye"] - .5 * u; lean = span(K[0], y0) - m["mid"]; tb = top(K[3]); back = (span(K[3], tb + y0 - top(K[0])) + lean, tb + m["eye"] - top(K[0]))      # 真後ろは顔が無いので、頭のてっぺんの高さと、髪の外形のまん中でそろえる
    if sx != 1. and abs(sx - 1) > .03: warn.append(f"顔の幅を、見本の頭に合わせて {sx:.2f} 倍にしました")
    P = [(m["mid"], m["eye"]), (w / 2, m["eye"]), (m["nose"], m["eye_side"]), back]; Q = [(.5 * size, EYE * size), (.5 * size, EYE * size), (NOSE * size, EYE * size), (.5 * size, EYE * size)]; X = [sx, sx, 1., sx]; col = np.array([*PAL.values(), (255, 255, 255), (0, 0, 0), (0, 0, 0)], np.uint8)
    bg = tuple(int(v) for v in np.median(np.concatenate([a[:4].reshape(-1, 3), a[-4:].reshape(-1, 3)]), 0)); C = [np.full((size, size, 3), bg, np.uint8) if x is None else move(x, s, X[i], P[i], Q[i], bg, cell=size) for i, x in enumerate(A)]; V = [C[i] if x is None or x is A[i] else move(x, s, X[i], P[i], Q[i], bg, cell=size) for i, x in enumerate(Z)]; D = [np.zeros((size, size, 3), np.uint8) if x is None else col[move(x.astype(np.uint8), s, X[i], P[i], Q[i], 7, True, size)] for i, x in enumerate(K)]
    if any((np.isin(K[i][-max(2, w // 300):], (0, 1, 2)).any(0)).mean() > .06 or cutoff(K[i]) for i in (2, 3)): warn.append("髪が、絵の下の端で切れています。毛先の形は読めないので、毛先まで入った絵を使うか、手順の束に tips や tuft で毛先を書いてください")
    if (hid := max(float((snap(B[i], palette) == 8).sum() / max(1, hair(K[i]).sum())) for i in (0, 2, 3))) > .08: warn.append(f"髪の {hid * 100:.0f}% が飾りで隠れています。隠れた所の色と形は推測です。飾りの無い絵の方が、きれいに読めます")
    if s > 1.6: warn.append(f"顔が小さい絵です（{s:.1f} 倍に伸ばしました）。毛先の細かい形は読めないことがあります")
    skull = None
    if bald:      # 同じ配置の、髪なしの絵。髪の厚みを、その人の頭を基準に測る
        from .seeds import ground
        c = np.asarray(Image.open(bald).convert("RGB")); c = c if c.shape == a.shape else np.asarray(Image.fromarray(c).resize(a.shape[1::-1], Image.LANCZOS)); H = cut(c, views, cols, rows); flip = any("左右を返して" in t for t in warn)
        if H[0] is None or H[2] is None: raise ValueError("--bald の絵には、正面と真横が要ります（--art と同じ並びにしてください）")
        O = [move(largest(~ground(x)).astype(np.uint8), s, X[i], P[i], Q[i], 0, True, size) > 0 for i, x in ((0, H[0]), (2, H[2][:, ::-1] if flip else H[2]))]; skull = R.bones(O[0], O[1], EYE * size, (CHIN - EYE) * size, (NOSE - R.HEAD["nose"] * (CHIN - EYE)) * size)
        if not all(.6 < v < 1.9 for n in ("half", "front", "back") for v in skull[n]): raise ValueError("--bald の絵の頭の位置が、--art の絵と合っていません。同じ配置・同じ大きさの、髪だけを消した絵を使ってください")
    sheet = f"絵_{name}"; DIR.mkdir(parents=True, exist_ok=True); full, seg = np.concatenate(C, 1), np.concatenate(D, 1); Image.fromarray(seg).resize((4 * size // 2, size // 2), Image.NEAREST).save(DIR / f"{sheet}_parts.png", optimize=True); Image.fromarray(full).save(DIR / f"{sheet}.png", optimize=True)
    cams = json.loads((DIR / "1_下ろす短い髪.json").read_text("utf8")); t = float(np.flatnonzero(hair(snap(D[0])).any(1)).min()) / size; J = dict(base=cams["base"], cols=4, cams=cams["cams"][:4], top=round(t, 4), chin=CHIN, read=dict(eye=EYE, chin=CHIN, nose=NOSE), marks={k: None if v is None else round(v, 1) for k, v in m.items()}, scale=[round(s, 4), round(sx, 4)], **({"skull": skull} if skull else {})); f = DIR / f"{sheet}.json"; f.write_text(json.dumps(J, ensure_ascii=False), encoding="utf8"); many = []; J["ramps"] = R.make_tone(sheet, np.concatenate(V, 1), seg, soft=True, many=many); J["many"] = round(max(many, default=0.), 3); f.write_text(json.dumps(J, ensure_ascii=False), encoding="utf8"); return sheet, J, warn


def fall(S):
    """背中へ垂れる長い髪の奥行き：真横の絵から、後ろの面と、横の端の前後の位置を読む"""
    from scipy.ndimage import gaussian_filter1d
    k = S.mask("side", "back", clean=5); z = np.arange(0, -7., -.1); b, e = [], []
    for v in z:
        j = int(round(S.eye * S.w - v * S.u)); q = np.flatnonzero(k[j]) if 0 <= j < S.w else []
        if len(q) < 3: break
        x = S.xy("side", q, 0)[0]; b.append(x.min()); e.append(x.max())
    if len(b) < 12: return None
    z = z[:len(b)]; b, e = np.array(b), np.array(e); lim = np.interp(z, [-2.8, -1.5, -1, 0], [-.62, -.30, -.15, .05]); e = np.minimum(np.minimum(e, lim), np.r_[e[0], np.minimum.accumulate(e)[:-1] + .02]); b = np.minimum.accumulate(np.where(z > -3.2, b, b.min())); e = np.maximum(e, b + .30); b, e = (gaussian_filter1d(x, 2.5, mode="nearest") for x in (b, e)); i = np.unique(np.r_[np.arange(0, len(z), 5), len(z) - 1]); g = lambda x: np.c_[z[i], x[i]].round(3).tolist(); return dict(back=g(b), edge=g(e), half=[[0, 1.]], around=109)


SWAY = dict(back=dict(stay=.6, feel=dict(link=.35, bend=22, wind=1.1, air=7)), face=dict(mirror=True, stay=.6, feel=dict(back=9, wind=1.2, air=6)))


def gathered(S):
    """髪留めのある絵 → 結んだ所の下書き (手順に足す束, knots, bands, 揺れの組)。高い尾・二つ結び・片側の尾・団子を、頭の外形からはみ出した髪の形で見分ける"""
    import cv2
    h = R.hull(S, True, 9 * S.w // 512 | 1); w, u = S.w, S.u; Y = np.arange(w); z = S.xy("back", 0 * Y, Y)[1]; K = {v: S.mask(v, "back", "tie", clean=max(3, w // 256 | 1)) for v in ("back", "side")}; v = np.linspace(.99, 0, 60); rim = lambda view, az, art: np.where(z > art[1][0], np.interp(z, *(lambda q: (q[:, 1][::-1], np.abs(q[:, 0][::-1])))(R.plane(R.solid(h, az, v), view))), np.interp(-z, [-a[0] for a in art[1:]], [a[1] for a in art[1:]])); H_, B_ = rim("back", 90., R.ART_HALF), rim("side", 0., R.ART_BACK)      # 頭の横幅の半分と、後ろの面（高さごと）
    H_, B_ = (np.where(z > 1.45, 0, q) for q in (H_, B_)); y, x = S.xy("back", Y, 0)[0], S.xy("side", Y, 0)[0]; top = z > -.62; out = {s: K["back"] & ((s * y)[None] > np.where(top, H_ + .06, .02)[:, None]) for s in (1, -1)}; low = K["back"] & (z < -.95)[:, None] & (z > -1.7)[:, None]; mid = low[:, np.abs(y) < .20].sum() / max(1, low.sum()); area = {s: float((q & (z > -1.7)[:, None]).sum()) / u ** 2 for s, q in out.items()}
    two = min(area.values()) > .05 and min(area.values()) > .45 * max(area.values()) and mid < .12; one = not two and max(area.values()) > .10 and min(area.values()) < .25 * max(area.values()) and abs(float((low * y[None]).sum()) / max(1, low.sum())) > .35; hand = 1 if two else (max(area, key=area.get) if one else 0)
    def spots(view): n, _, st, c = cv2.connectedComponentsWithStats(S.mask(view, "tie", clean=3).astype(np.uint8)); return [(float(a), float(b), int(s)) for (a, b), s in ((S.xy(view, *c[i]), st[i, 4]) for i in range(1, n)) if s > 2e-5 * w * w]
    T = spots("side"); Tb = [t for t in spots("back") if not hand or t[0] * hand > 0]; far = K["side"] & (x[None] < -np.where(top, B_ + .05, -9.)[:, None]); body = largest(cv2.morphologyEx((out[hand] if hand else far).astype(np.uint8), cv2.MORPH_OPEN, np.ones((max(3, round(.05 * u)),) * 2, np.uint8)) > 0)
    if body.sum() < .01 * u * u: return [], [], [], []
    long_ = R.tail(S) if T and not Tb else None      # 後ろの絵に髪留めが見えない1つ結び：真横の絵だけから読む
    if long_: return [dict(make="tube", name="尾", C="絵", n=8)], [long_[0][:3]], [dict(at=long_[0][:3], to=long_[1][:3], r=.19, width=13)], [dict(name="尾", of=["髪 尾"], at=round(long_[0][2] - .5, 2), cols=2, joints=6, stay=.45, feel=dict(back=11, wind=1.1, air=9, bend=18))]
    rows = np.flatnonzero(body.sum(1) > .02 * u); zt, zl = float(z[rows[0]]), float(z[rows[-1]]); T, Tb = ([q for q in e if q[1] > zt - .9] for e in (T, Tb))      # 編んだ髪の先だけを留めた輪は、結び目に数えない
    t = max(T, key=lambda q: q[2]) if T else None; at = [t[0] if t else -.6, hand * float(np.interp(-(t[1] if t else zt - .2), -z, H_)) * .97 if hand else 0., t[1] if t else (max(Tb, key=lambda q: q[2])[1] if Tb else zt - .25)]
    if hand and Tb: at[1] = hand * max(abs(max(Tb, key=lambda q: q[2])[0]), .6 * abs(at[1]))
    run = lambda k, j, c: (lambda e: None if not len(e) else (lambda g: g[np.argmin([abs(float(np.mean(q)) - c) for q in g])])(np.split(e, np.flatnonzero(np.diff(e) > .32 * u) + 1)))(np.flatnonzero(k[j]))
    if zl > at[2] - 1.15 and zl > -1.35:      # 団子
        r = float(np.clip((zt - zl) / 2, .15, .7)); cz = (zt + zl) / 2; e = np.abs(y if hand else x)[None] * body; edge = float(np.percentile(e[body], 99)); c = [at[0] - .05, hand * (edge - .88 * r), cz] if hand else [-(edge - .8 * r), 0., cz]; c = [round(q, 3) for q in c]
        return [dict(make="orb", name="団子", c=c, r=[round(q * r, 3) for q in ((1., .88, 1.) if hand else (.8, 1., 1.))], axis=[-.35, .85 * hand, .35] if hand else [-1, 0, -.12], n=10, swirl=.35, **({"mirror": True} if two else {}))], [[round(q, 3) for q in at]], [], []
    N = []      # 尾：高さごとの、真ん中と太さ
    for q in np.linspace(min(zt - .12, at[2] + .12), zl + .04, 12):
        j = int(np.argmin(np.abs(z - q))); a = run(far if not hand else (K["side"] if q < -.95 else np.zeros_like(far)), j, 0 if not hand else S.x0["side"] * w + at[0] * u); b = run(out[hand] if hand and q > -.62 else (K["back"] if q < -.95 else np.zeros_like(far)), j, (S.x0["back"] * w - hand * 1.1 * u) if hand else S.x0["back"] * w); f = lambda e, k: None if e is None else (float(k[e].min() + k[e].max()) / 2, float(k[e].max() - k[e].min()) / 2); N.append([q, f(a, x), f(b, y)])
    g = lambda i, c, d: (lambda ok: np.interp([-n[0] for n in N], [-o[0] for o in ok], [o[i][c] for o in ok]) if ok else np.full(len(N), d))([n for n in N if n[i] is not None]); cx, rx, cy, ry = g(1, 0, at[0]), g(1, 1, .3), g(2, 0, at[1]), g(2, 1, .3); has = lambda i: np.array([n[i] is not None for n in N]); q = np.array([n[0] for n in N])
    if hand: k = ~has(1); s = np.clip((at[2] - q) / max(at[2] + .95, .3), 0, 1); cx = np.where(k & (q > -.95), at[0] - .12 + (cx - at[0] + .12) * s, cx); rx = np.where(k, np.maximum(ry * 1.2, .16), rx); inner = np.where((q > -.62), np.interp(-q, -z, H_) - .10, 0); cy = np.where(q > -.62, hand * (np.abs(cy) + ry + inner) / 2, cy); ry = np.where(q > -.62, np.maximum((np.abs(g(2, 0, at[1])) + g(2, 1, .3) - inner) / 2, .12), ry)
    else: k = ~has(2); ry = np.where(k, np.clip(rx * 1.12, .14, .5), ry); cy = np.where(k, 0., cy)
    from scipy.ndimage import gaussian_filter1d, median_filter
    cx, rx, cy, ry = (gaussian_filter1d(median_filter(e, 3, mode="nearest"), .8, mode="nearest") for e in (cx, rx, cy, ry)); rx, ry = (np.minimum(e, np.interp(-q, [.9 * -zl - .1, -zl], [e.max(), .10])) for e in (rx, ry))      # 割れた毛先で太さが跳ねるので、ならす
    r = lambda *a: [round(float(b), 3) for b in a]; C = [r(at[0], at[1], at[2], .13, .11), *(r(cx[i], cy[i], q[i], max(rx[i], .06), max(ry[i], .06)) for i in range(len(q)))]; C[-1][3:] = r(.4 * C[-1][3], .4 * C[-1][4]); C = [C[0]] + [c for i, c in enumerate(C[1:]) if i == 0 or c[2] < C[i][2] - .02]
    if len(C) < 5: return [], [], [], []
    b = dict(at=C[0][:3], to=r(C[2][0], C[2][1], min(C[2][2], at[2] - .5)), r=.17, width=11, **({"mirror": True} if two else {})); return [dict(make="tube", name="尾", C=C, n=8, **({"mirror": True} if two else {}), **({"front": True} if hand else {}), **({"seen": "front"} if one else {}))], [C[0][:3]], [b], [dict(name="尾", of=["髪 尾"], at=round(at[2] - .5, 2), cols=1 if hand else 2, joints=6, **({"mirror": True} if two else {}), stay=.45, feel=dict(back=11, wind=1.1, air=9, bend=18))]


def draft(name, sheet, color=None, tags=()):
    """取り込んだ絵 → 手順の下書き。下ろす髪は、このままで見本になる"""
    S = Sheet(sheet, 0); k = S.mask("back", "back", "side", clean=5); low = float(S.xy("back", 0, np.flatnonzero(k.any(1)).max())[1]); tied = bool(S.mask("side", "tie", clean=3).sum() + S.mask("back", "tie", clean=3).sum() > 1.2e-4 * S.w ** 2); Y = np.arange(S.w); z, y = S.xy("back", 0 * Y, Y)[1], S.xy("back", Y, 0)[0]; half = tied and bool(k[np.ix_((z < -1.1) & (z > -1.6), np.abs(y) < .8)].mean() > .85); tied &= not half; long = low < -1.6 and not tied; m = json.loads((DIR / f"{sheet}.json").read_text("utf8")); q = dict(back=not long and not tied, tied=tied, **({"fall": "auto"} if long else {}), **({} if S.mask("front", "front", clean=5).sum() > .02 * S.u ** 2 else {"part": True})); more, knots, bands, tail = gathered(S) if tied else ([], [], [], [])
    cols, joints, at = (7, 6, -.6) if low < -2.2 else (6, 3, -.45) if low < -1.2 else (5, 2, -.35); sway = (tail if tied else [] if low > -.5 else [dict(name="後ろ", of=["髪 後ろ", "髪 横後ろ", "髪 はね"], at=at, cols=cols, joints=joints, **SWAY["back"])]) + [dict(name="横", of=["髪 横髪"], at=-.35, cols=1, joints=2, **SWAY["face"])]
    warn = ([f"髪留めがあるので、結んだ髪として、{'団子' if more[0]['make'] == 'orb' else '尾'}{'を左右に' if more[0].get('mirror') else ''}下書きしました。目盛りの図で位置と太さを見て、手順の {more[0]['make']} を直してください。編み込みは読めません（more に書き足す）"] if more else ["髪留めがありますが、結んだ先の形を読めませんでした。手順に tube（尾）・orb（団子）・more（編み込み）を書き足してください"]) if tied else ["髪留めがありますが、襟足の髪が下りているので、下ろした髪として読みました（ハーフアップ）。結んだ小さな尾は、手順に tube で書き足してください"] if half else []
    return dict(name=name, tags=list(tags), color=color or m["ramps"][0][6], sheet=sheet, row=0, read=q, leaves=[*([dict(make="slick", n=[5, 7], top=180., **({"hand": "split", "blank": ["left"]} if more and more[0].get("seen") == "front" and more[0]["C"][0][1] < 0 else {"hand": "split", "blank": ["right"]} if more and more[0].get("seen") == "front" else {}))] if tied else []), dict(make="read"), *more, dict(make="wisps")], sway=sway, **({"fit": {"knots": knots, "core": False, **({"bands": bands} if bands else {}), **({"pair": False} if more and more[0].get("seen") == "front" else {})}} if knots else {})), warn


def grid(name, out=None, leaf=True, px=900):
    """手本の絵に、手順で使う目盛り（目 0・あご -1）と、束の縁を重ねる。正面・真横・真後ろ"""
    from PIL import Image, ImageDraw
    from ..core.fonts import font
    r = recipe(name); S, _, _, L = leaves(r); im = Image.open(DIR / f"{r['sheet']}.png").convert("RGB"); w = im.width // 4; low = min([p[-1] for l in L for k in ("L", "R", "A", "B") if k in l for p in l[k]] + [-1.4]); H = 1.75 - max(low, -6) + .2; O = []; u = (S.chin - S.eye) * w; Z = px / (4 * u); f = font(max(11, int(px / 62))); f2 = font(max(12, int(px / 58)), True)
    for i, v in ((0, "front"), (2, "side"), (3, "back")):
        x0, y0 = S.x0[v] * w + i * w, S.eye * w + r["row"] * w; c = im.crop((int(x0 - 2 * u), int(y0 - 1.75 * u), int(x0 + 2 * u), int(y0 + (H - 1.75) * u))).resize((px, int(px * H / 4)), Image.LANCZOS); D = ImageDraw.Draw(c); X = lambda x: px / 2 + x * px / 4; Y = lambda z: (1.75 - z) * px / 4; b = -1 if v == "back" else 1
        for k in range(-8, 9): D.line((X(k / 4), 0, X(k / 4), c.height), fill=(230, 90, 90) if k % 4 == 0 else (240, 190, 190), width=2 if k % 4 == 0 else 1); D.text((X(k / 4) + 3, 2), f"{b * k / 4:g}", font=f, fill=(180, 30, 30))
        for k in range(int(np.ceil((1.75 - H) * 4)), 8): D.line((0, Y(k / 4), px, Y(k / 4)), fill=(80, 120, 230) if k % 4 == 0 else (185, 200, 240), width=2 if k % 4 == 0 else 1); D.text((3, Y(k / 4) + 1), f"{k / 4:g}", font=f, fill=(30, 60, 180))
        for n, l in enumerate(L if leaf else []):
            if l["view"] != v: continue
            q = [np.asarray(l[k], float) for k in (("L", "R") if "L" in l else ("A", "B"))]; q = [x if x.shape[1] == 2 else R.plane(x, v) for x in q]; e = [(X(b * x), Y(z)) for x, z in np.concatenate([q[0], q[1][::-1]])]; h = ("#c2185b", "#00796b", "#5e35b1", "#e65100", "#2e7d32", "#1565c0")[n % 6]; D.line(e, fill=h, width=2); t = q[0][-1]; D.text((X(b * t[0]) - 8, Y(t[1]) + 2), l["id"], font=f2, fill=h, stroke_width=2, stroke_fill="white")
        O.append(np.asarray(c))
    a = np.concatenate(O, 1)
    if out: Path(out).parent.mkdir(parents=True, exist_ok=True); Image.fromarray(a).save(out)
    return a


def run(name, art=None, parts=None, color=None, views=None, palette=None, at=None, cols=None, tags=(), picture=None, seeds=None, bald=None):
    """命令 halo hair --learn の中身"""
    warn = []; RECIPES.mkdir(parents=True, exist_ok=True); f = RECIPES / f"{name}.json"
    if any(c in name for c in '\\/:*?"<>|') or name.startswith("絵_") or not name.strip(): raise ValueError(f"髪型の名前に使えない文字があります：{name!r}")
    if art:
        if f.is_file(): raise ValueError(f"「{name}」はもうあります。絵だけを取り込み直すときは、先に {f.relative_to(DIR.parents[2]).as_posix()} の名前を変えてください")
        if seeds:      # 種の点から、色分けの絵を作る
            import tempfile
            from .seeds import parts as spread
            if parts: raise ValueError("--parts と --seeds は、どちらか1つだけ書いてください")
            parts = Path(tempfile.mkdtemp(prefix="halo_parts_")) / "parts.png"; spread(art, seeds, views or (0, 1, 2, 3), cols, out=parts)
        sheet, m, w = bring(name, art, parts, views or (0, 1, 2, 3), palette, at, cols, bald=bald); warn += w; r, w = draft(name, sheet, color, tags); warn += w; f.write_text(json.dumps(r, ensure_ascii=False, indent=1), encoding="utf8")
    d = save(name)
    if picture: grid(name, picture)
    L = d["ops"][1]["leaves"]; guess = [l["id"] + f"（{l['guess']}）" for l in L if l.get("guess") and l["id"][-2:] not in (" 2", " 3")]; warn += [f"1つの向きの絵にしか写っていない細い束は、もう片方の位置を推定しました：{'、'.join(guess)}。要らない束は、手順の wisps の skip に番号を書くと外せます"] if guess else []; return dict(見本=d["name"], 束=[l["id"] for l in L], 長さ=d["length"], 手順=f.relative_to(DIR.parents[2]).as_posix(), **({"図": str(picture)} if picture else {}), **({"注意": warn} if warn else {}), 次=f"python -m halo hair --styles {name} --out 図.png で、手本の絵と3Dを並べて見られます", 作り方の選び方=f"付けるときに、方式を選ぶ：--style {name} --way 固定（絵の形のまま。短い髪も可）か --way VHBM（結ぶ・ほどくができる）。メリット・デメリットは halo hair --ways")
