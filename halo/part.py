# Copyright (c) 2026 Lida
"""パーツごとの道具の共通部分。どのパーツも「絵（向きのそろったシート）→ 作る → 同じカメラで比べる」だけで閉じる。
projects/<名前>/parts.json:
  {"hair": {"sheet": "design/hair9.png", "person": {…そのパーツだけを見せる設計値の上書き…}, "crop": [x0,y0,x1,y1], "of": ["Halo_Hair"]}, …}
python -m halo part projects/<名前> hair → parts/hair/ に 採点.json・直す所.png（点の低い所の拡大だけ）・比較.png・無地.png

絵を目で見比べる代わりに、文字で直せるように返す：
  todo   どの部品・房が、どの向きで、横と縦へ何 mm ずれているか（光学フロー）。大きい順
  extra・lack  絵より外へはみ出した所・足りない所（画面の位置と広さ）
点は 0〜100（外形 4割、線 3割、色 3割）の目安。似ているかの最後の判断は、直す所.png と比較.png を見て決める。"""
import json
from pathlib import Path
import numpy as np
from .core.geom import Tree
SEEN = 350      # 部品の番号を調べる細かさ（画素）


class Shot:
    """シートと同じ向きで人物を描き、画素ごとの部品と房の番号も持つ"""
    def __init__(s, spec, sheet, folder=".", partial=True, *, defer_edits=False):
        from PIL import Image
        from . import stage
        from .core.geom import ROOT
        from .face.turn import arms_down
        Image.MAX_IMAGE_PIXELS = None; m = json.loads(Path(sheet).with_suffix(".json").read_text("utf8")); s.cols, s.C, s.spec = m["cols"], m["cams"], spec; s.im = Image.open(sheet).convert("RGB"); s.st = stage.Stage(spec, folder, world=False, partial=partial, defer_edits=defer_edits); b = s.b = s.st.base
        # 比較用の高さだけを読む。素体の面・全キー・画像はここでは不要。
        info = ROOT / "assets/base" / spec["character"]["base"] / "base.json"
        height = json.loads(info.read_text("utf8"))["landmarks"]["head_center"][2]
        s.k = b.landmarks["head_center"][2] / np.float64(height)
        s.pose = arms_down(b.rig)
        s.gather()
    def gather(s):
        """今の姿勢の面を1つにまとめる。s.b と s.pose があれば、組み立てた人物を渡すだけで使える（halo/notes_auto.py）"""
        b = s.b; V, T, I, s.names, o = [], [], [], [], 0; D, P, _ = s.pose; H = b.rig.H
        for n, p in b.parts.items():
            if n in getattr(b, "helpers", ()) or not any(getattr(q, "visible", True) for q in p.mats): continue
            names = list(p.W)
            columns = [np.asarray(p.W[name]) for name in names]
            # 元の行ごとの足し順を保ち、全身×全骨の表を作らない。
            step = max(512, 131072 // len(columns))
            total = np.concatenate([np.stack([w[j:j + step] for w in columns], 1).sum(1)
                                    for j in range(0, max(len(p.V), 1), step)])
            total = np.maximum(total, 1e-9)
            dtype = np.result_type(*columns)
            v = np.zeros(p.V.shape, dtype=np.result_type(p.V, H, D, P, total))
            for name, raw in zip(names, columns):
                j = b.rig.i[name]
                w = raw.astype(dtype, copy=False)
                t = np.flatnonzero(w)
                if len(t):
                    weight = (w[t] / total[t])[:, None]
                    v[t] += weight * ((p.V[t] - H[j]) @ D[j, 0].T + P[j, 0])
            V.append(v); T.append(p.T + o); o += len(v); pc = getattr(p, "piece", None); lab = p.pieces if pc is not None else [n]; I.append((np.zeros(len(p.T), int) if pc is None else np.asarray(pc)[p.T[:, 0]]) + len(s.names)); s.names += [(n, q) for q in lab]
        s.V, s.T = np.concatenate(V), np.concatenate(T); s.id = np.concatenate(I); s.keys = {}; o = 0
        for n, p in b.parts.items():
            if n in getattr(b, "helpers", ()) or not any(getattr(q, "visible", True) for q in p.mats): continue
            for k, v in p.keys.items():
                if k.startswith("AFXF_Design"):
                    if k not in s.keys: s.keys[k] = np.zeros_like(s.V)
                    s.keys[k][o:o + len(v)] = v
            o += len(p.V)
    def picture(s, i, px):
        q = s.im.width / s.cols; n = s.cols; return np.asarray(s.im.crop([int(i % n * q), int(i // n * q), int(i % n * q + q), int(i // n * q + q)]).resize((px, px), 3))
    def render(s, px=700, look="toon"):
        from . import stage
        from .core.render import look_at, ortho
        from .film.view import weights
        sky = dict(s.st.sky, clouds=0., stars=0., top="#e8eaee", horizon="#e8eaee", sun_color="#ffffff"); L = dict(stage.with_look(look, s.st.look), bloom=0.); w = lambda v: np.array([v[1], -v[0], v[2]]); D, P, root = s.pose; on = s.spec["look"].get("angle_fix", 1.); have = {k for p in s.b.parts.values() for k in p.keys}; out = []
        for c in s.C:
            sky["sun_yaw"] = float((-c["yaw"] - 14 + 180) % 360 - 180); t = w(np.array(c["o"]) * s.k); k = {n: float(x[0]) * on for n, x in weights(-c["yaw"], c["pitch"]).items() if n in have}; s.st.R.pose(s.b, D, P, 0, root, k); out.append(s.st.R.frame(look_at(t + 10 * w(c["n"]), t), ortho(c["h"] * s.k, 1, .1, 60.), sky, L, (px, px), head=t, focus=t, vignette=0.))      # シートはどの向きも正面から光が当たっている
        return out
    def ids(s, c, px=SEEN): return s.seen(c, px)[0]
    def seen(s, c, px=SEEN):
        """部品の番号と面の向き（右・上・手前）。従来のカメラは素体の倍率を掛ける。"""
        return s.surface(dict(c, o=np.asarray(c["o"]) * s.k, h=c["h"] * s.k),
                         (px, px), s.spec["look"].get("angle_fix", 1.))[:2]

    def surface(s, c, size, fix=1.):
        """描画時のカメラで一度だけ光線を当て、可視部品・法線・手前の高さ(m)・面番号を返す。"""
        from .film.view import weights
        w = {k: float(x[0]) * fix for k, x in weights(-c["yaw"], c.get("pitch", 0)).items()
             if k in s.keys and x[0] > 1e-4 and fix}
        V = s.V + sum((x * s.keys[k] for k, x in w.items()), np.zeros_like(s.V)) if w else s.V
        W, H = size
        ids = np.full((H, W), -1, int)
        N = np.zeros((H, W, 3))
        z = np.zeros((H, W))
        if not len(s.T):
            return ids, N, z, ids.copy()
        o, r, u, n = (np.asarray(c[k]) for k in "orun")
        X, Y = np.meshgrid((np.arange(W) + .5 - W / 2) / H, .5 - (np.arange(H) + .5) / H)
        P = o + (X[..., None] * r + Y[..., None] * u) * c["h"] + n * 1.5
        d, t = Tree(V, s.T).ray(P.reshape(-1, 3), np.broadcast_to(-n, (W * H, 3)), 4.)
        t = t.reshape(H, W)
        hit = t >= 0
        q = V[s.T[t[hit]]]
        f = np.cross(q[:, 1] - q[:, 0], q[:, 2] - q[:, 0]) @ np.stack([r, u, n], 1)
        f *= np.where(f[:, 2:] < 0, -1, 1)
        N[hit] = f / np.maximum(np.linalg.norm(f, axis=1, keepdims=True), 1e-12)
        ids[hit] = s.id[t[hit]]
        z[hit] = 1.5 - d.reshape(H, W)[hit]
        return ids, N, z, t


def ground(a):
    """絵の人物の範囲。背景は、画面の上と左右の端からつながる、ほぼ背景色の所。主線で止まるので、背景に近い色の髪でも抜けない"""
    import cv2
    bg = np.median(a[3:9, 3:-3].reshape(-1, 3), 0)
    if a.dtype == np.uint8 and np.isfinite(bg).all():
        # inRange は両端を含む。中央値が半整数のときも差 11 未満を保つ。
        lo, hi = np.floor(bg - 11) + 1, np.ceil(bg + 11) - 1
        free = cv2.inRange(a, lo, hi) // 255
    else:
        free = (np.abs(a.astype(float) - bg).max(2) < 11).astype(np.uint8)
    free = cv2.erode(free, np.ones((3, 3), np.uint8)); free[0], free[:, 0], free[:, -1] = 1, np.maximum(free[:, 0], free[:, 1]), np.maximum(free[:, -1], free[:, -2]); n, l = cv2.connectedComponents(free); keep = np.unique(np.r_[l[0], l[: int(.9 * len(l)), 0], l[: int(.9 * len(l)), -1]]); return cv2.erode((~np.isin(l, keep[keep > 0])).astype(np.uint8), np.ones((3, 3), np.uint8)) > 0


def facing(sh, i, seen, of, sheet, regions=None):
    """法線の絵・色分けの絵との比べ → {"面": 点, "範囲": 点, "房": {番号: (左右, 上下) の傾きの差 度}, "範囲ごと": {名前: 重なり}}。絵が無ければ空"""
    import cv2
    from . import maps
    I, N = seen; px = I.shape[0]; n = sh.cols; out = {}; mine = np.isin(I, [j for j, x in enumerate(sh.names) if not of or x[0] in of]); get = lambda k: maps.load(sheet, k, n * px)[i // n * px:(i // n + 1) * px, i % n * px:(i % n + 1) * px]
    if maps.path(sheet, "normal").exists():
        a = get("normal").astype(float) / 127.5 - 1; a[..., 2] = np.maximum(a[..., 2], .02); a /= np.linalg.norm(a, axis=2, keepdims=True); m = mine & (np.abs(get("normal").astype(int) - [128, 128, 255]).max(2) > 3); b = np.stack([cv2.GaussianBlur(N[..., j], (0, 0), 1.2) for j in range(3)], 2); b /= np.maximum(np.linalg.norm(b, axis=2, keepdims=True), 1e-6)
        if m.sum() > 50: ang = np.degrees(np.arccos(np.clip((a * b).sum(2), -1, 1))); out["面"] = round(float(100 * np.clip(1 - ang[m].mean() / 90, 0, 1)), 1); t = np.degrees(np.arcsin(np.clip(a, -1, 1)) - np.arcsin(np.clip(b, -1, 1))); out["房"] = {int(j): [round(float(t[..., c][m & (I == j)].mean())) for c in (0, 1)] for j in np.unique(I[m]) if (m & (I == j)).sum() > 40}
    if regions and maps.path(sheet, "parts").exists():
        c = get("parts").astype(int); each = {}
        for name, q in regions.items(): w = np.any([np.abs(c - [int(h[1:3], 16), int(h[3:5], 16), int(h[5:7], 16)]).max(2) < 60 for h in q["color"]], 0); g = np.isin(I, [j for j, x in enumerate(sh.names) if any(x[1].startswith(p) for p in q["part"])]); each[name] = round(float((w & g).sum() / (w | g).sum()), 2) if (w | g).sum() > 80 else None
        v = [(x, 1) for x in each.values() if x is not None]; out["範囲ごと"] = each; out["範囲"] = round(100 * float(np.mean([x for x, _ in v])), 1) if v else None
    return out


def closeup(a, b, sheet, i, cols, colors, mm):
    """目・眉・鼻・口のまわりだけの線の比べ。全体の点では頭と肩の輪郭に薄まって、顔の崩れが出ない。
    足りない線と余分な線を別々に数え、悪い方を点にする。向きによって顔の部品が見えなければ None"""
    import cv2
    from . import maps
    if not colors or not maps.path(sheet, "parts").exists(): return None
    n = a.shape[0]; c = maps.load(sheet, "parts", cols * n)[i // cols * n:(i // cols + 1) * n, i % cols * n:(i % cols + 1) * n].astype(int); m = np.any([np.abs(c - [int(h[j:j + 2], 16) for j in (1, 3, 5)]).max(2) < 60 for h in colors], 0); m = cv2.morphologyEx(m.astype(np.uint8), cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))
    if m.sum() < n * n * 2e-3: return None
    y, x = np.nonzero(m); g = int(9 / mm); box = np.zeros((n, n), bool); box[max(y.min() - g, 0):y.max() + g, max(x.min() - g, 0):x.max() + g] = True; r = 1.5 / mm
    A, B = (lines(q) > .16 for q in (a, b)); dt = [cv2.distanceTransform((~e).astype(np.uint8), cv2.DIST_L2, 5) for e in (A, B)]; f = lambda e, d: float(np.exp(-(d[e & box] / r) ** 2).mean()) if (e & box).any() else 0.
    lack, extra = f(A, dt[1]), f(B, dt[0]); return dict(絵の線が3Dにある=round(100 * lack, 1), 三Dの線が絵にある=round(100 * extra, 1), 点=round(100 * min(lack, extra), 1))


def lines(a, s=1.):
    import cv2
    g = cv2.cvtColor(a, cv2.COLOR_RGB2GRAY).astype(np.float32); return np.clip(cv2.GaussianBlur(g, (0, 0), 5 * s) - cv2.GaussianBlur(g, (0, 0), s), 0, 40) / 40


def compare(a, b, ids, names, mm, crop=None, of=None):
    """a: 絵、b: 描いた絵（同じ画素数）、ids: 部品の番号。mm: 1画素の長さ → (点の辞書, 直す所の一覧)"""
    import cv2
    n = a.shape[0]; I = cv2.resize(ids.astype(np.int32).astype(np.float32), (n, n), interpolation=cv2.INTER_NEAREST).astype(int); A, B = ground(a), I >= 0; box = np.zeros((n, n), bool); x0, y0, x1, y1 = (np.array(crop or [0, 0, 1, 1]) * n).astype(int); box[y0:y1, x0:x1] = True; A, B = A & box, B & box; shape = (A & B).sum() / max((A | B).sum(), 1); L = [lines(q) * box for q in (a, b)]; E = [q > .22 for q in L]; r = n * .012; dt = [cv2.distanceTransform((~e).astype(np.uint8), cv2.DIST_L2, 5) for e in E]; near = [np.exp(-(dt[1 - i][E[i]] / r) ** 2).mean() if E[i].any() else 0. for i in (0, 1)]; line = 2 * near[0] * near[1] / max(sum(near), 1e-6); lab = [cv2.cvtColor(cv2.GaussianBlur(q, (0, 0), n / 60).astype(np.float32) / 255, cv2.COLOR_RGB2LAB) for q in (a, b)]; de = np.linalg.norm(lab[0] - lab[1], axis=2); own = A & B & np.isin(I, [j for j, x in enumerate(names) if x[0] in of]) if of else A & B; d = float(de[own if own.any() else A & B].mean());      # 色は、見ている部品の中だけで比べる
    col = float(np.exp(-(d / 22) ** 1.2)); v = lambda x: round(100 * float(x), 1); res = dict(外形=v(shape), 線=v(line), 色=v(col), 色の差=round(d, 1), 点=v(.4 * np.clip((shape - .6) / .38, 0, 1) + .3 * np.clip(line / .85, 0, 1) + .3 * col))
    F = [np.clip(cv2.GaussianBlur(e, (0, 0), 2.) * 255 + 90 * m, 0, 255).astype(np.uint8) for e, m in zip(L, (A, B))]; f = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM); f.setFinestScale(1); flow = f.calc(F[1], F[0], None); todo = []      # 描いた絵 → 絵
    for i in np.unique(I[B]):
        m = B & (I == i) & (dt[1] < 4); c = int((B & (I == i)).sum())
        if c < 60 or m.sum() < 25: continue
        g = flow[m]; dx, dy = np.median(g, 0) * mm
        if np.hypot(dx, dy) > 25 or np.median(np.abs(g - np.median(g, 0))) * mm > 9: continue      # 大きすぎる・ばらつく値は、対応を取り違えた物
        y, x = np.nonzero(B & (I == i)); lab_ = (lab[0] - lab[1])[B & A & (I == i)]; todo.append(dict(部品=names[i][0], 房=names[i][1], 右へmm=round(float(dx), 1), 上へmm=round(float(-dy), 1), 明るさ=round(float(lab_[:, 0].mean()), 1) if len(lab_) else None, 広さ=round(c / n / n * 100, 2), 所=[int(x.mean() * 100 / n), int(y.mean() * 100 / n)]))
    def blobs(m):
        k, l, s, ce = cv2.connectedComponentsWithStats(cv2.morphologyEx(m.astype(np.uint8), cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))); return [dict(所=[int(ce[j, 0] * 100 / n), int(ce[j, 1] * 100 / n)], 幅mm=round(float(s[j, 2] * mm)), 高さmm=round(float(s[j, 3] * mm)), 部品="・".join(dict.fromkeys(names[q][1] for q in np.unique(I[l == j])[:4] if q >= 0))) for j in np.argsort(-s[1:, 4])[:5] + 1 if s[j, 4] > n * n * 4e-4]
    return res, todo, blobs(B & ~A), blobs(A & ~B)


def run(folder, name, px=700, cols=5, pictures=True):
    from PIL import Image, ImageDraw
    from . import spec as S
    folder = Path(folder); q = S.read_part(folder, name)
    d = json.loads((folder / "project.json").read_text("utf8")); c = dict(d["character"])
    for k, v in (q.get("person") or {}).items(): c[k] = dict(c.get(k) or {}, **v) if isinstance(v, dict) and v else v
    sh = Shot(S.normalize(dict(d, character=c)), folder / q["sheet"], folder); R = sh.render(px); out = folder / "parts" / name; out.mkdir(parents=True, exist_ok=True); views, todo, pairs = [], {}, []
    for i, (cam, b) in enumerate(zip(sh.C, R)):
        a = sh.picture(i, px); mm = cam["h"] * 1000 / px; seen = sh.seen(cam); res, t, ex, la = compare(a, b, seen[0], sh.names, mm, q.get("crop"), q.get("of")); fc = facing(sh, i, seen, q.get("of"), folder / q["sheet"], q.get("regions")); turn = {sh.names[j]: v for j, v in fc.pop("房", {}).items()}; res |= fc; near = closeup(a, b, folder / q["sheet"], i, sh.cols, q.get("closeup"), mm); res |= {"顔": near["点"], "顔の線": near} if near else {}; views.append(dict(向き=[cam["yaw"], cam["pitch"]], **res, はみ出し=ex, 足りない=la)); pairs.append((a, b))
        for e in t:
            if q.get("of") and e["部品"] not in q["of"]: continue
            todo.setdefault((e["部品"], e["房"]), []).append(dict(向き=[cam["yaw"], cam["pitch"]], **{k: e[k] for k in ("右へmm", "上へmm", "明るさ", "広さ")}, 傾き=turn.get((e["部品"], e["房"]))))
    rank = sorted(((float(np.sum([np.hypot(e["右へmm"], e["上へmm"]) * e["広さ"] for e in v])), k, v) for k, v in todo.items()), key=lambda e: -e[0]); top = [dict(部品=k[0], 房=k[1], 向きごと=sorted(v, key=lambda e: -np.hypot(e["右へmm"], e["上へmm"]) * e["広さ"])[:3]) for _, k, v in rank[:12]]
    if pictures:
        tile = lambda L: np.concatenate([np.concatenate(L[i:i + cols] + [np.full(L[0].shape, 255, np.uint8)] * (cols - len(L[i:i + cols])), 1) for i in range(0, len(L), cols)]); Image.fromarray(tile([np.concatenate(p) for p in pairs])).save(out / "比較.png"); Image.fromarray(tile(sh.render(px, "clay"))).save(out / "無地.png")      # 形の良し悪しは、色のない図で見る
        worst = sorted(range(len(views)), key=lambda i: views[i]["点"])[:3]; G = []
        for i in worst: a, b = pairs[i]; m = np.stack([255 * (1 - lines(b)), 255 * (1 - .5 * lines(a) - .5 * lines(b)), 255 * (1 - lines(a))], 2).astype(np.uint8); w = Image.fromarray(np.concatenate([a, b, m], 1)); ImageDraw.Draw(w).text((8, 8), f"yaw {views[i]['向き'][0]} pitch {views[i]['向き'][1]}  {views[i]['点']}", fill=(200, 0, 0)); G.append(np.asarray(w))
        Image.fromarray(np.concatenate(G)).save(out / "直す所.png")      # 右端は線の重ね図（青が描いた絵、赤が元の絵）
    from . import maps
    lack = [v for k, v in maps.KINDS.items() if not maps.path(folder / q["sheet"], k).exists()]
    rep = dict(part=name, 無いシート=lack, 平均=round(float(np.mean([v["点"] for v in views])), 1), 最低=min(v["点"] for v in views), todo=top, views=views, images=dict(直す所=str(out / "直す所.png"), 比較=str(out / "比較.png"), 無地=str(out / "無地.png"))); (out / "採点.json").write_text(json.dumps(rep, ensure_ascii=False, indent=1), "utf8"); return rep


def _hair_input(folder, name):
    # 設計図を一時的に書き換える前に、重ね見で読む両ファイルを調べる。
    from . import edit, spec
    q = spec.read_part(folder, name)
    edit.saved_ops(folder)
    return q


def angles(folder, name="hair", chart="lida", z0=1285):
    """斜めの絵での髪の外形と、立体の外形の差を測って、髪の設計図の "view" に書く。正面（0度）で残る差は立体の側の問題なので引く"""
    from scipy.ndimage import gaussian_filter1d, median_filter
    from .core.geom import ROOT
    from . import spec as S
    folder = Path(folder)
    q = _hair_input(folder, name)
    if not q.get("of"):
        raise S.SpecError(f"parts.json.{name}.of: 対象部品が必要です。指定例 [\"Halo_Hair\"]")
    p = ROOT / "assets/hair" / f"{chart}.json"; c = json.loads(p.read_text("utf8")); c["view"] = c["lines"] = None; p.write_text(json.dumps(c, ensure_ascii=False), "utf8"); d = json.loads((folder / "project.json").read_text("utf8")); ch = dict(d["character"])
    for k, v in (q.get("person") or {}).items(): ch[k] = dict(ch.get(k) or {}, **v) if isinstance(v, dict) and v else v
    sh = Shot(S.normalize(dict(d, character=ch)), folder / q["sheet"], folder); n = SEEN; hair = [i for i, x in enumerate(sh.names) if x[0] in q["of"]]; Z = np.arange(z0, 1590, 10.); out = {}
    for i, cam in enumerate(sh.C):
        if abs(cam["pitch"]) > 1 or not -1 < cam["yaw"] < 181: continue
        lim = 28 if cam["yaw"] < 100 else 48; A = ground(sh.picture(i, n)); I = sh.ids(cam); mm = cam["h"] * 1000 / n; row = np.round((np.array(cam["o"])[2] * 1000 - Z) / mm + n / 2 - .5).astype(int); L, R = [], []
        for y in row:
            e = [np.nan, np.nan]
            if 0 <= y < n:
                a, b = np.flatnonzero(A[y]), np.flatnonzero(I[y] >= 0)
                if len(a) and len(b): e = [(b[0] - a[0]) * mm if I[y, b[0]] in hair else np.nan, (a[-1] - b[-1]) * mm if I[y, b[-1]] in hair else np.nan]
            L.append(e[0]); R.append(e[1])
        def clean(v): v = np.array(v); ok = np.isfinite(v); v = np.interp(np.arange(len(v)), np.flatnonzero(ok), v[ok]) if ok.any() else 0 * v; return gaussian_filter1d(median_filter(np.clip(v, -lim, lim), 5, mode="nearest"), 1.5)
        out[cam["yaw"]] = (clean(L), clean(R))
    c["view"] = {str(a): dict(z=Z.tolist(), l=np.round(v[0], 1).tolist(), r=np.round(v[1], 1).tolist()) for a, v in out.items() if a > 1}; p.write_text(json.dumps(c, ensure_ascii=False), "utf8"); return {a: (round(float(np.abs(v[0]).mean()), 1), round(float(np.abs(v[1]).mean()), 1)) for a, v in out.items()}


def strands(folder, name="hair", chart="lida"):
    """絵の毛の線を取り出して、髪の設計図の "lines" に書く（angles の後で呼ぶ）。戻り値：向きごとの本数"""
    from . import spec as S
    from .core.base import Base
    from .core.geom import ROOT
    from .make import hair_lines
    folder = Path(folder)
    q = _hair_input(folder, name)
    p = ROOT / "assets/hair" / f"{chart}.json"; c = json.loads(p.read_text("utf8")); c["lines"] = None; p.write_text(json.dumps(c, ensure_ascii=False), "utf8"); d = json.loads((folder / "project.json").read_text("utf8")); ch = dict(d["character"])
    for k, v in (q.get("person") or {}).items(): ch[k] = dict(ch.get(k) or {}, **v) if isinstance(v, dict) and v else v
    L = hair_lines.trace(Shot(S.normalize(dict(d, character=ch)), folder / q["sheet"], folder), folder / q["sheet"], ["Halo_Hair"]); c["lines"] = dict(head=float(Base(ch["base"]).landmarks["head_center"][2]), list=L); p.write_text(json.dumps(c, ensure_ascii=False), "utf8"); return {v: sum(x["view"] == v for x in L) for v in hair_lines.VIEWS}


def text(r):
    """採点の結果を、短い文字の表にする"""
    o = [f"{r['part']}  平均 {r['平均']}  最低 {r['最低']}" + ("  ※シートに無い種類：" + "・".join(r["無いシート"]) if r.get("無いシート") else "")]
    for v in r["views"]: o.append(f"  {v['向き'][0]:>6}/{v['向き'][1]:<4} 点{v['点']:>5} 外形{v['外形']:>5} 線{v['線']:>5} 色{v['色']:>5}" + (f" 面{v['面']:>5}" if v.get('面') else "") + (f" 範囲{v['範囲']:>5}" if v.get('範囲') else "") + "".join(f"  ＋{e['所']} {e['幅mm']}×{e['高さmm']}mm {e['部品']}" for e in v["はみ出し"][:2]) + "".join(f"  −{e['所']} {e['幅mm']}×{e['高さmm']}mm" for e in v["足りない"][:2]))
    for t in r["todo"]: o.append(f"  {t['部品']}/{t['房']}: " + " ".join(f"{e['向き'][0]}°→({e['右へmm']:+},{e['上へmm']:+})mm 明{e['明るさ']}" + (f" 傾き{e['傾き']}" if e.get('傾き') else "") for e in t["向きごと"]))
    return "\n".join(o)
