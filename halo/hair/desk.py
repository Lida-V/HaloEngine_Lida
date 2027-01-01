# Copyright (c) 2026 Lida
"""髪を1本ずつ直して、すぐ見る。

    python -m halo hair projects/<名前>                              束の一覧
    python -m halo hair projects/<名前> --do '{"op":"move","id":"前髪 左外","point":4,"by":[4,10,4]}'
    python -m halo hair projects/<名前> --pick "前髪 左外" --yaw -30   その房の点の番号・幅・直す前の形を、3Dに重ねて見る
    python -m halo hair projects/<名前> --see pair16 --views 0,2      設定画と、5種類の絵（色・無地・法線・深度・色分け）で並べる
    python -m halo hair projects/<名前> --check                      すき間・根元・突き抜け・面・瞳の隠れ
    python -m halo hair projects/<名前> --undo 1
    python -m halo hair projects/<名前> --keep                       組み立てたまま待つ（上の命令が1〜3秒で返る）。--stop で終わる
直し方の一覧は halo/hair/ops.py、書式は data.py の先頭。直しは hair.json に入り、直す前の版は hair_undo.json に 30 回分残る。
服は出さない（--dress で出す）。頭は edits.json・form.json の直しを当てた形。頭が後で変わったら、点を頭の面の差だけ動かして合わせる。"""
import copy, json, time
from pathlib import Path
import numpy as np
from ..core.geom import Tree, tris
from .. import edit
from ..edit import Desk
from . import check as K, ops
from .art import HAIR, Art, rgb
from .build import Hair
from .data import ZONES, kind, load, normalize, save, write, without
PORT = 47833
EMPTY = {"format": "halo-hair", "version": 1, "locks": []}
COLOR = dict(前髪=(0, 255, 255), 横髪=(0, 128, 255), 後ろ髪=(0, 128, 0), 編み込み=(128, 64, 0))


def region(p): return "編み込み" if p.kind == "braid" else {"A": "前髪", "B": "横髪"}.get(p.zone, "後ろ髪")


def _below(L, base):
    """edits.json の、あごより上をつかむ直しを外す。--base で別の頭を使うとき、前の頭に合わせた直しが二重に掛かるため"""
    from ..core.base import Base
    z = Base(base).landmarks["chin"][2] - .01; return [q for q in L if np.shape(q.get("at")) != (3,) or q["at"][2] < z]


def _rough(b, folder):
    """体の大きな形だけを当てる。髪に効かない、mm 単位の起伏と細かい割り直し（form.json の大半の時間）は飛ばす"""
    from ..body import form
    f = Path(folder) / "form.json"; L = json.loads(f.read_text("utf8")) if f.exists() else []; form.apply(b, [q for q in L if not {"relief", "fold", "strokes"} & set(q) and not ("refine" in q and q["refine"].get("edge", 12) < 14)], folder)


def _bare(b):
    """まだ束が無いときの、頭と体だけの入れ物"""
    from ..strand.head import Head
    from .build import Body
    from .cover import levels
    return type("Bare", (), dict(head=Head.of(b), body=Body(b), levels=levels(b), base=b))


class HairDesk(Desk):
    dress = deco = False
    held = None                                          # まとめて直す間、戻すための版をためる
    def build(s):
        from ..body import form
        s.hair = s.bald = s.ghost = None; real, ops = form.load, edit.read_ops; form.load = real if s.dress else _rough
        if s.base: edit.read_ops = lambda folder: _below(ops(folder), s.base)
        try: super().build()
        finally: form.load, edit.read_ops = real, ops
        h, b = s.shot, s.shot.b; s.bald = dict(V=h.V, all=s.all, names=list(h.names), parts=list(s.parts), keys=dict(h.keys)); s.fresh()

    def fresh(s):
        """hair.json と目印を読み直して、髪だけを組む"""
        b = s.shot.b; s.art_ = Art(s.folder, b.landmarks); f = s.folder / "hair.json"; doc = load(f) if f.exists() else copy.deepcopy(EMPTY); s.hair, was = None, s.hair; s.ghost = None; s.pic = {}
        if doc["locks"]: s.hair = Hair(b, doc); s.doc = ops_doc(doc, s.hair); s._show()
        else: s.hair = was; s.renew(doc)

    def models(s):
        if s.dress: super().models()
        else: s.sync()
        if s.deco and (s.folder / "deco.json").exists(): from ..deco.desk import hang; hang(s)

    # ---- 髪を場面へ
    def _show(s):
        """髪の部品を描画と重ね見の一覧へ入れ直す"""
        h, b, R, q = s.shot, s.shot.b, s.shot.st.R, s.bald; p = s.hair.part(); was = b.parts.get(s.hair.name)
        if p.name in R.mesh and (was is None or len(was.V) != len(p.V) or len(was.T) != len(p.T) or p.mats[0].texture is not None): R.show(p.name, False); del R.mesh[p.name], R._mesh_cache[p.name]
        if p.name in R.mesh: a = R.mesh[p.name][1]; a["ink"] = p.ink; a["c"][:, :3] = p.col[:, :3]
        b.parts[p.name] = p; R.add(p, b.rig.i); n, k = len(q["V"]), len(q["names"]); h.V = np.concatenate([q["V"], p.V]); h.names[:] = q["names"] + [("髪 " + x, x) for x in p.pieces]; s.all = (np.concatenate([q["all"][0], p.T + n]), np.concatenate([q["all"][1], p.piece[p.T[:, 0]] + k])); s.parts = q["parts"] + [(p.name, p)]; h.keys = {a: np.concatenate([v, np.zeros((len(p.V), 3))]) for a, v in q["keys"].items()}; h.T, h.id = s.all; s.worn = None; s.memo = {}

    def renew(s, doc):
        """設計値を差し替える → (作り直した束, 形が変わったのに頼んでいない束)"""
        if not doc["locks"]:
            if s.hair: s.shot.st.R.show(s.hair.name, False); s.shot.b.parts.pop(s.hair.name, None)
            s.doc, s.hair = doc, None; return []
        if s.hair is None: s.hair = Hair(s.shot.b, doc); done = [q["id"] for q in s.hair.doc["locks"]]
        else:
            if not s.held: s.ghost = {p.id: (p.V, p.F) for p in s.hair.pieces}
            done = s.hair.renew(doc)
        s.doc = ops_doc(doc, s.hair); s.held is None and s._show(); return done

    def panel(s, sheet, i):
        """頭のシートは、目印で今の頭へ合わせたカメラにする"""
        a, c = super().panel(sheet, i)
        if getattr(s, "art_", None) and sheet in s.art_.marks:
            from ..maps import path
            if path(s.sheets[sheet], "parts").exists(): c = dict(s.art_.cams(sheet)[i])
        return a, c

    def draw(s, *a, **k): s.ready(a[0] if a else k["sheet"]); return super().draw(*a, **k)

    # ---- 直す
    def do(s, op, **k):
        if op not in ops.OPS: raise ValueError(f"知らない直し方です: {op}（{'・'.join(ops.OPS)}）。頭や体の点を直すときは halo edit を使ってください")
        q = dict(k, op=op); doc = copy.deepcopy(s.doc); hair = s.hair or _bare(s.shot.b)
        if s.hair is None: hair.C = hair.head.C
        r = ops.run(doc, q, hair, s.art_) or {}; normalize(doc); before = copy.deepcopy(s.doc); done = s.renew(doc); s.keep(before); mine = {q.get("id"), q.get("parent"), r.get("束"), *r.get("できた束", ()), *r.get("変えた束", ())}; more = [x for x in done if x not in mine and op != "way"]      # 方式の切り替えは、形を変えない
        if "測る" in r:
            from .girth import table
            r["高さ・前の半幅・後の半幅mm"] = table(s.hair, *r.pop("測る"))
        return {"直した": op, "束": q.get("id") or q.get("parent"), **r, **({"付いて動いた束": more} if more else {})}      # r も「束」を返すことがある（pull は、絵の上でつかんだ束の名前）

    def many(s, L):
        """続けて直す。描き直しと保存は最後に1回だけ。途中で止まっても、そこまでの直しは残る"""
        s.held = []
        try: return [s.do(**o) for o in L]
        finally:
            old, s.held = s.held, None
            if old: s._show() if s.hair else None; s.keep(*old)

    def keep(s, *before):
        if s.held is not None: s.held += before; return
        f = s.folder / "hair_undo.json"; L = json.loads(f.read_text("utf8")) if f.exists() else []; write(f, json.dumps((L + list(before))[-30:], ensure_ascii=False)); s.save()

    def save(s): save(s.folder / "hair.json", s.doc, s.hair.head if s.hair else None)

    def undo(s, n=1):
        f = s.folder / "hair_undo.json"; L = json.loads(f.read_text("utf8")) if f.exists() else []; n = min(n, len(L))
        if n: s.renew(L[-n]); write(f, json.dumps(L[:-n], ensure_ascii=False)); s.save()
        return dict(戻した回数=n, 残り=len(L) - n)

    # ---- 見る
    def table(s):
        out = []
        for q in (s.hair.doc["locks"] if s.hair else []):
            p = s.hair.at[q["id"]]; g = p.P; out.append({"束": q["id"], "種類": dict(lock="房", child="子", sheet="面", braid="編み込み", panel="束", leaf="絵の束")[kind(q)], "区画": f"{q['zone']} {ZONES[q['zone']]}", "段": q["level"], "順": q["order"], "長さmm": round(float(np.linalg.norm(np.diff(g, axis=0), axis=1).sum() * 1000)), **({"最大幅mm": round(float(p.half.max() * 2000))} if hasattr(p, "half") else {}), **({"親": q["parent"]} if q.get("parent") else {}), **({"鏡": True} if q["mirror"] else {})})
        return out

    def eye(s, yaw=0., pitch=0., size=(760, 760), h=.30, at=None, look=None):
        """頭のまわりから見た絵と、点を絵へ写す関数"""
        from .. import stage
        from ..core.render import look_at, ortho
        if s.worn is None: s.ready(next((k for k in s.sheets if k in s.art_.marks), next(iter(s.sheets))))      # 飾りで骨が増えたら、立ち姿も作り直す
        r, u, n = K.axes(yaw, pitch); C = np.asarray(at if at is not None else s.shot.b.landmarks["head_center"] + [.02, 0, -.025], float); w = lambda v: np.array([v[1], -v[0], v[2]]); S = s.shot; R = S.st.R; D, P, root = S.pose; sky = dict(S.st.sky, clouds=0., stars=0., top="#e8eaee", horizon="#e8eaee", sun_color="#ffffff", sun_yaw=float((-yaw - 14 + 180) % 360 - 180)); L = dict(stage.with_look(look or "toon", S.st.look), bloom=0.); R.pose(S.b, D, P, 0, root, {}); t = w(C); im = R.frame(look_at(t + 10 * w(n), t, 0.), ortho(h, size[0] / size[1], .1, 60.), sky, L, size, head=t, focus=t, vignette=0.); return im, lambda X: np.stack([size[0] / 2 + (np.asarray(X) - C) @ r / h * size[1], size[1] / 2 - (np.asarray(X) - C) @ u / h * size[1]], -1)

    def pick(s, id, yaw=0., pitch=0., size=(860, 860), h=None, look=None):
        """房の中心線の点（番号つき）と幅、直す前の形（青い影）を重ねた絵"""
        import cv2
        q = next((x for x in s.hair.doc["locks"] if x["id"] == id), None)
        if q is None: ops.find(s.doc, id)
        p = s.hair.at[id]; mid = (p.V.max(0) + p.V.min(0)) / 2; r, u, _ = K.axes(yaw, pitch); X = p.V - mid; h = h or max(.10, 1.35 * max(np.ptp(X @ r), np.ptp(X @ u))); im, to = s.eye(yaw, pitch, size, h, mid, look); im = im.copy(); blue = (25, 95, 215)
        if s.ghost and id in s.ghost and not np.array_equal(s.ghost[id][0], p.V):
            g = im.copy(); Q = to(s.ghost[id][0]); [cv2.fillConvexPoly(g, Q[f].astype(np.int32), (70, 120, 225)) for f in s.ghost[id][1]]; im = cv2.addWeighted(g, .38, im, .62, 0)
        def line(P, names, c=blue):
            a = to(P).astype(np.int32); cv2.polylines(im, [a], False, (255, 255, 255), 6, cv2.LINE_AA); cv2.polylines(im, [a], False, c, 2, cv2.LINE_AA)
            for x, n in zip(*names): x = tuple(map(int, x)); cv2.circle(im, x, 7, (255, 255, 255), -1, cv2.LINE_AA); cv2.circle(im, x, 7, c, 2, cv2.LINE_AA); cv2.putText(im, str(n), (x[0] + 10, x[1] + 5), 0, .55, (255, 255, 255), 4, cv2.LINE_AA); cv2.putText(im, str(n), (x[0] + 10, x[1] + 5), 0, .55, c, 1, cv2.LINE_AA)
        if hasattr(p, "half"):
            for i in np.linspace(0, len(p.P) - 1, 8).astype(int): a, b = (tuple(map(int, to(p.P[i] + k * p.S[i] * p.half[i]))) for k in (-1, 1)); cv2.line(im, a, b, blue, 1, cv2.LINE_AA); [cv2.rectangle(im, (x[0] - 3, x[1] - 3), (x[0] + 3, x[1] + 3), (250, 215, 90), -1) for x in (a, b)]
        if kind(q) == "sheet":
            for j, l in enumerate(q["lines"]): L = np.asarray(l) / 1000 + s.hair.C; line(L, (to(L), [f"{j}-{i}" for i in range(len(L))]))
        else:
            n = len(q.get("points", ())) or 7; P = p.P
            if "points" in q: c = np.asarray(q["points"]) / 1000 + s.hair.C; k = [int(np.linalg.norm(P - x, axis=1).argmin()) for x in c]
            else: k = np.linspace(0, len(P) - 1, n).astype(int)
            m = len(q["lines"][0]) if kind(q) == "leaf" else n; line(P, (to(P[k]), np.linspace(0, m - 1, n).round().astype(int)))
        return im

    def areas(s, sheet, i, px=360):
        """色分けの絵との比べ → (3Dの色分け, [{区画, 重なり, 足りない cm², 余る cm²}])"""
        c = s.panel(sheet, i)[1]; s.ready(sheet); g = (np.arange(px) + .5) / px - .5; X, Y = np.meshgrid(g * c["h"], -g * c["h"]); n = c["n"]; O = (c["o"] + X[..., None] * c["r"] + Y[..., None] * c["u"] + n * 1.5).reshape(-1, 3); _, t = Tree(s.shot.V, s.shot.T).ray(O, np.broadcast_to(-n, O.shape), 4.); I = np.where(t >= 0, s.shot.id[np.maximum(t, 0)], -1).reshape(px, px); k = len(s.bald["names"]); a = np.zeros((px, px, 3), np.uint8); a[I >= 0] = (255, 128, 0); L = np.array([HAIR.index(region(p)) for p in s.hair.pieces]); M = np.where(I >= k, L[np.maximum(I - k, 0)], -1); T = []; cm = (c["h"] / px * 100) ** 2
        for j, name in enumerate(HAIR):
            a[M == j] = COLOR[name]; w = s.art_.mask(sheet, i, (name,), px); m = M == j
            if w.sum() + m.sum() > 60: T.append(dict(区画=name, 重なり=round(float((w & m).sum() / (w | m).sum()), 2), 足りないcm2=round(float((w & ~m).sum() * cm), 1), 余るcm2=round(float((m & ~w).sum() * cm), 1)))
        return a, T

    def five(s, sheet, i, size=(400, 400), zoom=(.5, .5, 1.)):
        """5種類の絵で、設定画（上）と3D（下）を並べる → 絵, 差の一覧"""
        import cv2
        from .. import maps
        W, H = size; A, B, say = [s.art(sheet, i, size, zoom)], [s.draw(sheet, i, size, zoom)], {}; miss = [k for k in maps.KINDS if not maps.path(s.sheets[sheet].with_suffix(".png"), k).exists()]
        for k in ("gray", "normal", "depth"):
            if k in miss: A.append(np.full((H, W, 3), 255, np.uint8)); B.append(A[-1]); continue
            im, d = s.relief(sheet, i, size, zoom, k); A.append(im[:, :W]); B.append(im[:, W:2 * W]); d = [dict(x, 部品=x["部品"][2:]) for x in d if x["部品"].startswith("髪 ")][:8]
            if d: say[maps.KINDS[k]] = d
        if "parts" not in miss: q = s.art_.tile(sheet, i, "parts", 900); m, t = s.areas(sheet, i); say["色分け"] = t; f = lambda x: cv2.resize(x, (900, 900), interpolation=0)[int(max(0, (zoom[1] - zoom[2] / 2) * 900)):int((zoom[1] + zoom[2] / 2) * 900), int(max(0, (zoom[0] - zoom[2] / 2) * 900)):int((zoom[0] + zoom[2] / 2) * 900)]; A.append(cv2.resize(f(q), size, interpolation=0)); B.append(cv2.resize(f(m), size, interpolation=0))
        if miss: say["未確認"] = [maps.KINDS[k] for k in miss]
        say["線のずれ"] = [x for x in s.guide(sheet, i, (700, 700), zoom)[1] if x["部品"].startswith("髪 ")][:6]; return np.concatenate([np.concatenate(A, 1), np.concatenate(B, 1)]), say


def ops_doc(doc, hair):
    """今の頭へ合わせ直した点と、その頭の面の表を、一緒に設計値へ写す。片方だけだと、次に組むときに二重にずれるか、合わせた分が消える"""
    from .data import stored
    for q, r in (*zip(doc["locks"], hair.doc["locks"]), *zip(stored(doc), stored(hair.doc))):
        for a in ("points", "lines"):
            if a in q: q[a] = copy.deepcopy(r[a])
    doc["head"] = copy.deepcopy(hair.doc["head"]); return doc


def answer(d, q):
    """1回の頼みに答える。q: do [直し…]・undo・list・pick・see・views・check・reload・out"""
    from PIL import Image
    t = time.perf_counter(); r = {}; out = Path(q.get("out") or d.folder / "parts" / "髪.png"); pics = []
    if q.get("reload"):      # 髪のコードと hair.json は、ここで読み直す。頭が変わっていなければ、髪だけを組み直す
        import sys
        import halo
        dress, deco = type(d).dress, type(d).deco; [sys.modules.pop(k) for k in list(sys.modules) if k.startswith("halo.hair")]; delattr(halo, "hair") if hasattr(halo, "hair") else None
        from halo.hair import desk as new
        new.HairDesk.dress, new.HairDesk.deco = dress, deco; d.__class__ = new.HairDesk
        if q["reload"] == "hair" or not d.reload().get("rebuilt"): d.fresh()      # "hair" なら、ほかの担当のコードが変わっていても体は組み直さない
        return new.answer(d, {k: v for k, v in q.items() if k != "reload"})
    if d.hair is not None and d.hair.moved: r["頭に合わせて動かした束mm"] = dict(d.hair.moved)
    if q.get("hide"):      # 名前の頭が合う束を外して見る。hair.json は変えない
        full = d.doc
        try: d.renew(without(full, lambda l: l["id"].startswith(tuple(q["hide"])))); return answer(d, {k: v for k, v in q.items() if k not in ("hide", "do", "undo")})
        finally: d.renew(full)
    if q.get("bare"):      # 冠・花・羽を外して見る
        if d.worn is None: d.eye(0, 0, (64, 64))      # 飾りを付け終えてから外す
        R, b = d.shot.st.R, d.shot.b; off = [n for n in b.parts if n.startswith(("冠", "頭の羽", "頭の花"))]
        try: [R.show(n, False) for n in off]; return answer(d, {k: v for k, v in q.items() if k != "bare"})
        finally: [R.show(n, True) for n in off]
    if q.get("undo"): r.update(d.undo(int(q["undo"])))
    if q.get("do"): r["直した"] = d.many(q["do"])
    y, p = float(q.get("yaw") or 0), float(q.get("pitch") or 0); look = "clay" if q.get("clay") else None
    if d.hair is None and any(q.get(k) for k in ("pick", "see", "pair", "check")): raise ValueError("hair.json に束がありません。trace か add で作ってください")
    if q.get("pick"): pics.append(d.pick(q["pick"], y, p, look=look))
    if q.get("inspect"):
        from ..inspect_maps import report
        if q.get("check"): r["検査"] = K.check(d.shot.b, d.hair)
        if q.get("list"): r["束"] = d.table()
        return r | report(d, q["see"], q, "hair")
    if q.get("map"):      # 形の地図：区画の重なりと、端のずれ mm
        from . import shape
        im, r["端のずれ"], r["区画の重なり"] = shape.chart(d, q["map"], q.get("views") or [0, 3, 6, 9], int(q.get("px") or 512)); pics.append(im)
        if q.get("bulk"): im, r["かさのずれ"], _ = shape.bulk(d, q["map"]); pics.append(im)
    if q.get("measure"):      # 手本との、外形の幅と溝の濃さの差
        from . import measure
        im, x = measure.measure(d, q["measure"], q.get("views") or [0, 2], int(q.get("px") or 700)); pics.append(im); r.update(x)
    if q.get("turn"):      # 回転動画と、同じ向き・同じ大きさで並べる
        from . import turn
        if turn.marked(d.folder, q["turn"]): L = turn.close(d, q["turn"], q.get("frames"), int(q.get("px") or 440), look, q.get("gray", True)); k = min(int(q.get("cols") or 4), len(L)); x = [v for _, v, _ in L]; x += [np.full_like(x[0], 255)] * (-len(x) % k); pics.append(np.concatenate([np.concatenate(x[j:j + k], 1) for j in range(0, len(x), k)])); q = {k: v for k, v in q.items() if k != "turn"}
    if q.get("turn"):
        n = len(turn.spec(d.folder, q["turn"])["yaw"]); L = turn.pairs(d, q["turn"], q.get("frames") or list(range(0, n, int(q.get("every") or 24))), int(q.get("px") or 440), look, q.get("gray", True)); r["合わせた位置mm"] = {i: c["slid"] for i, _, c in L[:: max(1, len(L) // 16)]}
        if q.get("movie"): r["動画"] = turn.movie(L, q["movie"], float(q.get("fps") or 24) / float(q.get("every") or 1))
        else: k = int(q.get("cols") or 4); x = [a for _, a, _ in L]; x += [np.full_like(x[0], 255)] * (-len(x) % k); pics.append(np.concatenate([np.concatenate(x[j:j + k], 1) for j in range(0, len(x), k)]))
    if q.get("pair"):      # 設定画（上）と3D（下）だけを大きく並べる。速い
        z, size = tuple(q.get("zoom") or (.5, .5, 1.)), tuple(q.get("size") or (620, 620)); pics.append(np.concatenate([np.concatenate([d.art(q["pair"], i, size, z), d.draw(q["pair"], i, size, z)]) for i in (q.get("views") or [0, 2])], 1))
    if q.get("mold"):      # グレースケールの設定画（上）と、同じ光で描いた3D（下）だけ。速い
        z, size = tuple(q.get("zoom") or (.5, .5, 1.)), tuple(q.get("size") or (620, 620)); pics.append(np.concatenate([(lambda a: np.concatenate([a[:, :size[0]], a[:, size[0]:2 * size[0]]]))(d.relief(q["mold"], i, size, z, "gray")[0]) for i in (q.get("views") or [0, 2])], 1))
    if q.get("see"): z = tuple(q.get("zoom") or (.5, .5, 1.)); r["差"] = {}; [(pics.append(im), r["差"].update({f"{q['see']} {i}": say})) for i in (q.get("views") or [0, 2]) for im, say in [d.five(q["see"], i, tuple(q.get("size") or (400, 400)), z)]]
    if q.get("check"): r["検査"] = K.check(d.shot.b, d.hair)
    if q.get("whole"): z = d.shot.b.landmarks["chin"][2] * .62; skin = d.shot.b.face.name; R = d.shot.st.R; R.show(skin, d.dress); pics.append(np.concatenate([d.eye(a, 0, (620, 1000), 1.75, [-.02, 0, z], look)[0] for a in (0, 45, 90, 180)], 1)); R.show(skin, True)      # 服なしのときは、体を出さない
    if q.get("eye"): pics.append(np.concatenate([d.eye(e[0], e[1], tuple(q.get("size") or (620, 620)), float(q.get("dist") or .36), None if len(e) < 5 else d.shot.b.landmarks["head_center"] + np.array(e[2:5], float) / 1000, look)[0] for e in q["eye"]], 1))      # 好きな向き [左右, 上下] から。続けて [前後, 左右, 上下] を書くと、頭の中心からの mm の所を真ん中に
    if q.get("around"): L = [d.eye(a, b, (430, 430), .36, look=k)[0] for k in ("toon", "clay") for a, b in ((0, 0), (45, 0), (90, 0), (180, 0), (-45, 0), (0, 35))]; pics.append(np.concatenate([np.concatenate(L[:6], 1), np.concatenate(L[6:], 1)]))
    if pics: w = max(x.shape[1] for x in pics); out.parent.mkdir(parents=True, exist_ok=True); Image.fromarray(np.concatenate([np.pad(x, ((0, 0), (0, w - x.shape[1]), (0, 0)), constant_values=255) for x in pics])).save(out); r["絵"] = str(out)
    if q.get("list") or not any(q.get(k) for k in ("do", "undo", "pick", "see", "mold", "check", "eye", "around", "whole", "pair", "map", "turn", "measure")): r["束"] = d.table()
    r["秒"] = round(time.perf_counter() - t, 2); return r
