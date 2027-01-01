# Copyright (c) 2026 Lida
"""用途を選ぶと、影響の無い所から順にポリゴンを下げ、段ごとに 形・見た目・計算 を測って、影響が出る手前で止まる。足りない分は、次に下げる所と、その影響を返す。"""
import copy
from types import SimpleNamespace as NS
import numpy as np
from . import cut, seen, sort
# 用途：目標の三角の数（下・上）、形のずれの上限 mm（顔・髪・手のまわり、それ以外）、写る画面（縦の画素、いちばん寄ったときに画面の縦に入る長さ m：顔まわり・全身）、skin 揺れとへこみの計算のために残す、体の肌の三角（頭・手・足を除く）
PURPOSE = {
    "映像": dict(goal=None, mm=(.15, .2), screen=2160, near=(.45, 1.), skin=30_000),
    "ソロゲーム 寄り": dict(goal=None, mm=(.35, .7), screen=1080, near=(.5, 1.), skin=15_000, fine=((.35, 2.), (.25, 2.), (.7, .5))),
    "ソロゲーム": dict(goal=(100_000, 200_000), mm=(.7, 1.2), screen=1080, near=(.9, 1.8), skin=11_000, fine=((.5, 2.), (.35, 2.), (1., .5))),
    "複数人ゲーム": dict(goal=(60_000, 80_000), mm=(1., 1.8), screen=1080, near=(1.4, 2.4), skin=8_000),
    "VRChat PC": dict(goal=(32_000, 70_000), mm=(1., 1.8), screen=1080, near=(1.4, 2.4)),
    "VRChat PC 最高": dict(goal=(20_000, 32_000), mm=(1.5, 2.5), screen=1080, near=(1.8, 2.4)),
    "VRChat スマホ": dict(goal=(7_500, 15_000), mm=(2., 4.), screen=1080, near=(2.4, 2.4))}
WHY = {"固い": "動いても形が変わらず、揺れや当たりの計算にも使わない", "飾り": "体や服に付いて曲がるだけで、計算には使わない", "髪": "揺れの束の付き方は変えない。毛先と房の境の見え方に出やすい", "布": "表と裏を一緒に減らさないと、裏地が表へ出る。ひだと裾の見え方に出やすい", "肌": "へこみと曲げの計算に使う。顔は表情の見え方に出やすい", "表情": "目・口・まゆ。表情の途中で、重なりの順が変わりやすい"}
LADDER = (1., 1.), (.6, 1.), (1., 3.), (.6, 3.), (1., 7.), (.6, 7.), (.36, 7.)      # 見た目に出た部品のやり直し：(形の上限に掛ける割合, 向きと色を守る強さ)。別の部品が重なる物は、すき間も守るやり方を足す。部品ごとに、三角が少なく済む物から試し、差が大きければ飛ばして進む
SHINY = "metal", "gem", "glass"      # 光の映り込みで見える材質。はじめから向きを強く守る
STAGES = "固い", "飾り", "髪", "布", "表情", "肌"      # 下げる順。形が変わらず計算にも使わない物から、へこみの計算に使う肌まで
LEVELS = ("見た目が変わらない", 1., 1.), ("近くで見比べると分かる", 1.8, 3.), ("ふつうに見ても分かる", 3., 9.)      # 目標に届かないときの段：(名前, 形の上限に掛ける数, 見た目の差の上限に掛ける数)
CLOSE = "Head", "Neck", "Hand", "Thumb", "Index", "Middle", "Ring", "Little", "Pinky"
LOOK = .25          # 1つの段で増えてよい見た目の差：1枚の絵で、人物の画素のうち、1画素のずれを許しても色が変わった割合（%）
PART = .06, .003, .1, .015, .25    # 1つの部品で変わってよい割合：人物の画素の .06% ＋ その部品が写る広さの .3%。細い飾りが欠けないよう、写っている広さの 10% まで（人物の .015% より小さい差は数えない）、淡い差（FAINT）でも 25% まで。超えた部品だけ、守りを強めてやり直す
TELL, FAINT, SOFT, EVEN = 26, 12, 4., 4.           # 色が変わったとみなす差（0〜255）：1画素の差と、9×9 画素をならした差（頬の赤みのような、淡い濃淡のむら）。ならした差は、元の絵で 15×15 画素のばらつきが EVEN より小さい所だけで見る（髪や羽の細かい光で数えない）
VIEWS = (("全身 前", -25, 3, 1, (0, 0, .84)), ("全身 後ろ", 155, 4, 1, (0, 0, .84)), ("頭 斜め", 30, 4, 0, "head"), ("頭 横", -90, 2, 0, "head"), ("頭 後ろ", 160, 12, 0, "head"), ("胸と腰", -20, 3, 1, (0, 0, 1.12)), ("手", 60, 8, 0, "hand"), ("足もと", 30, 10, 1, (0, 0, .3)),
         ("腕を上", -25, 3, 1, (0, 0, 1.), "腕を上"), ("腕を上 後ろ", 150, 3, 1, (0, 0, 1.), "腕を上"), ("ひざを曲げる", 40, 3, 1, (0, 0, .84), "ひざを曲げる"), ("前かがみ", -75, 3, 1, (0, 0, .84), "前かがみ"))      # (名前, 横の向き, 上下, 顔まわり0・全身1, 見る点, 姿勢, 表情)
MOOD = (("笑顔", 20, 2, 0, "head", "立ち", "笑顔"), ("まばたき", 0, 0, 0, "head", "立ち", "まばたき"), ("あ", -45, 2, 0, "head", "立ち", "あ"), ("お", 0, 0, 0, "head", "立ち", "お"), ("悲しみ", 45, 0, 0, "head", "立ち", "悲しみ"), ("怒り", -30, 0, 0, "head", "立ち", "怒り"), ("照れ", 25, 0, 0, "head", "立ち", "照れ"))


def close(p):
    """顔・髪・手のまわりの部品か"""
    w = {k: float(np.mean(v)) for k, v in p.W.items()}; t = sum(w.values()) or 1.; return sum(v for k, v in w.items() if k.split(".")[0].startswith(CLOSE)) / t > .5


def count(b): return sum(len(p.T) for n, p in b.parts.items() if not n.startswith("影の"))


def one(p, tol, c, ok, hold=1., tries=3, gap=None):
    """部品1つ。ずれの上限（m）を守れた面 → (T, mat, 使った上限, ずれ 95%・最大 mm)。守れなければ上限を下げてやり直し、だめなら None"""
    sheet = cut.sides(p, c); whole = cut.paired(p, c, *sheet[:2])
    for _ in range(tries):
        T, m = cut.faces(p, tol, c, ok, sheet, hold=hold, gap=gap); q = cut.off(p.V, whole, T, 6000)
        if len(T) >= len(p.T) * .97: return None
        if q[0] <= tol * 1300 and q[1] <= max(tol * 4000, .8): return T, m, tol, q
        tol *= .65
    return None


def trunk(p):
    """体の肌（頭・手・足を除く）の三角の数"""
    w = sum((np.asarray(v, float) for k, v in p.W.items() if k.split(".")[0].startswith(CLOSE[:1] + CLOSE[2:] + ("Foot", "Toe"))), np.zeros(len(p.V))); return int((w[p.T].mean(1) < .5).sum())


def lower(b, K, kind, mm, only=None, ease=None, order=None, orig=None, skin=0, gaps=None, twin=None, fine=None):
    """種類 kind の部品を減らす（その場で書き換える）→ {部品: 記録}, {部品: 減らす前}。ease {部品: 何度目のやり直しか}、order {部品: やり方を、数の少ない順に並べた物}、orig {部品: 最初の形}。前の段で減らした物も、最初の形から減らし直す。fine は、口もと・目もとと、指と、揺れる肌だけの ([上限 mm, 強さ], …)"""
    out, was = {}, {}; orig = {} if orig is None else orig; order = {} if order is None else order
    for n, (k, c, ok) in K.items():
        if k != kind or (only and n not in only) or n in (twin or {}): continue      # 写しの面は、元の部品と一緒に
        p = b.parts[n]; old = copy.copy(p); back(b, {n: orig.setdefault(n, old)})
        if len(p.T) < 100 or np.linalg.norm(np.cross(p.V[p.T[:, 1]] - p.V[p.T[:, 0]], p.V[p.T[:, 2]] - p.V[p.T[:, 0]]), axis=1).sum() < 1e-7: continue      # ふだんは1点に畳んである物（涙など）は、広げた形が分からない
        if c is None: c, ok = sort.rigid(p)
        tol = mm[0 if close(p) else 1] / 1000; gap = (gaps or {}).get(n); shiny = any(getattr(m, "role", None) in SHINY for m in p.mats or []); k = (ease or {}).get(n, 0)
        if k:      # 2度目からは、全部のやり方の数を先に調べ、少ない順に
            if n not in order: sheet = cut.sides(p, c); lap = gap is not None and np.isfinite(gap[np.unique(p.T)]).mean() > .02; w = sorted({(f, max(h, 5. if shiny else 1.), g) for f, h in LADDER for g in range(1 + lap)}); z = {x: len(cut.faces(p, tol * x[0], c, ok, sheet, hold=x[1], gap=gap if x[2] else None)[0]) for x in w}; order[n] = sorted((x for x in w if z[x] < len(p.T) * .97), key=z.get)
            if k >= len(order[n]): back(b, {n: old}); continue
            f, hold, lap = order[n][k]
        else: f, hold, lap = 1., 5. if shiny else 1., 0
        gap = gap if lap else None; r = one(p, tol * f, c, ok, hold, gap=gap); full = trunk(p) if skin and p is b.face else 0
        while r and full and trunk(NS(W=p.W, V=p.V, T=r[0])) < min(skin, full): f *= .75; r = one(p, tol * f, c, ok, hold, gap=gap)      # 揺れとへこみの計算に要る細かさを残す
        if r and fine and p is b.face and not sways(b, p): r = *cut.split(p, r[2], zones(b, p, *fine), c, ok, hold, gap), *r[2:]
        if r and sways(b, p): T, m, _ = cut.mend(p, r[0], r[1], r[2], c, ok); r = T, m, *r[2:]      # 細い毛束を痩せさせない
        if r is None or len(r[0]) >= len(old.T): back(b, {n: old}); continue
        for m, (h, at) in (twin or {}).items():
            if h == n: z = b.parts[m]; was[m] = copy.copy(z); back(b, {m: orig.setdefault(m, was[m])}); e = len(z.T); cut.drop(z, *cut.follow(z, at, r[0])); out[m] = dict(前=e, 後=len(z.T), 写し=n)
        was[n] = old; a = len(p.T); cut.drop(p, r[0], r[1], sways(b, p)); out[n] = dict(前=a, 後=len(p.T), 上限mm=round(r[2] * 1000, 3), 強さ=hold, 重なり=lap, ずれmm=[round(x, 2) for x in r[3]])
    return out, was


def back(b, was):
    for n, p in was.items(): q = dict(p.__dict__); b.parts[n].__dict__.clear(); b.parts[n].__dict__.update(q)


def sways(b, p):
    """この部品が、揺れる髪か（髪の列の骨の重みを持つ）"""
    use = {n for c in getattr(b, "chains", ()) if c["kind"] == "hair" for n in c["bones"]}; return any(n in use and np.any(w) for n, w in p.W.items())


def hangs(b, p):
    """この部品が、揺れるスカートの布か"""
    use = {n for c in getattr(b, "chains", ()) if c["kind"] == "skirt" for n in c["bones"]}; return any(n in use and np.any(w) for n, w in p.W.items())


def put(b, got):
    """減らした面 {部品: (面, 材質)} を人物へ入れる → 面の合計。前の面の点の番号で覚えている、布と髪の当たりの表は捨てる"""
    for n, r in got.items():
        if hangs(b, b.parts[n]): cut.remember(b.parts[n])
        cut.drop(b.parts[n], *r, sways(b, b.parts[n]))
    for k in ("_balls", "_field"):
        if hasattr(b, k): setattr(b, k, None)
    return count(b)


ONE, HIDDEN = "1枚", "隠れた面"
CLOSER = "顔のまわり"      # slim.json のこの名前に、いちばん近くで見られる所だけの細かさを書く：{"肌の部品": [上限 mm, 強さ], "髪の部品": [上限 mm, 強さ]}。肌は口もとと目もと、髪はその前に掛かる束
FINGERS = "指"      # 同じ書き方で、手の指だけの細かさを書く：{"肌の部品": [上限 mm, 強さ]}
SWING = "揺れる肌"      # 同じ書き方で、胸・お尻・太もも（halo/softbody が揺らす所）だけの細かさを書く：{"肌の部品": [上限 mm, 強さ]}
REACH = .03      # 口もと・目もとの肌から、この近さ（m）にある髪の束を、顔に掛かる束とみなす


def ones(b, parts):
    """「1枚」と書いた部品の、重ねた三角を1枚にする"""
    for n, v in parts.items():
        if v == ONE and n in b.parts: cut.single(b.parts[n])
    return count(b)


def face_of(p):
    """髪の形の印。結ぶ・切る・巻くなどで組み直すと変わる"""
    import hashlib
    h = hashlib.sha256(np.round(np.asarray(p.V, float), 4).astype(np.float32).tobytes()); h.update(np.asarray(p.T, np.int32).tobytes()); return h.hexdigest()[:16]


def spare(b, names, q):
    """髪型が変わったときの決め方。絵で確かめて決めた上限は今の髪型だけの値なので、形の印と、形から自動で決める段を一緒に残す"""
    level = "寄り" if q["goal"] is None else "標準" if q["goal"][1] >= 100_000 else "引き"
    return {n: {"印": face_of(b.parts[n]), "段": [level, q["goal"][1] // 4] if q["goal"] else level} for n in names if n in b.parts and sways(b, b.parts[n])}


def settle(b, spec):
    """設定を、今の髪型に合わせる → (部品ごとの値, 自動に替えた部品)。印の違う髪は、書いてある上限を使わず、自動で決める"""
    q, new = dict(spec["部品"]), []
    for n, x in (spec.get("髪が変わったとき") or {}).items():
        if n not in q or n not in b.parts: continue
        if not isinstance(x, dict) or set(x) != {"印", "段"}: raise ValueError(f"slim.json の「髪が変わったとき」の {n} は、印 と 段 で書いてください")
        if face_of(b.parts[n]) != x["印"]: q[n] = x["段"]; new.append(n)
    return q, new


def zones(b, p, near=None, tips=None, soft=None):
    """肌 p の、細かく残す所 → cut.split の zones"""
    return [(f(p), v[0] / 1000, float(v[1])) for f, v in ((cut.lively, near), (cut.fingers, tips), (lambda p: swings(b, p), soft)) if v]


def swings(b, p):
    """面ごとの、揺れの計算で動く肌か（胸・お尻・太もも）。細長い面が残っていると、走りの着地で裏返る"""
    from types import SimpleNamespace as NS
    from ..core.coords import skel_to_world
    from ..softbody.actor import fit
    no = np.zeros(len(p.T), bool); rig = getattr(b, "rig", None)
    if rig is None or p is not getattr(b, "face", None): return no
    at = NS(base=b, rig=rig, scale=1.); V = skel_to_world(p.V, 1.); on = np.zeros(len(V), bool)
    for k in ("chest", "seat", "thigh"):
        try: rows = fit(at, {k: {}})
        except ValueError: continue      # 骨の足りない素体・人の形でない物は、その部位を飛ばす
        for r in rows: on |= np.linalg.norm((V - skel_to_world(rig.H[rig.i[r["joint"]]], 1.) - r["center"]) / np.asarray(r["radii"]), axis=1) < 1
    return on[p.T].any(1)


def front(b, p):
    """髪 p のうち、口もと・目もとの近くを通る束の番号"""
    from scipy.spatial import cKDTree
    f = getattr(b, "face", None)
    if f is None or f is p: return []
    hot = cut.lively(f)
    if not hot.any(): return []
    d = cKDTree(np.asarray(f.V, float)[np.unique(f.T[hot])]).query(np.asarray(p.V, float), distance_upper_bound=REACH)[0]; return np.unique(cut.bundles(p)[0][np.isfinite(d)])


def key(b, spec):
    """人物の形・色・動きと、設定・減らし方のコードから決まる印。どれかが変われば、使い回さない"""
    import hashlib, json
    from pathlib import Path
    h = hashlib.sha256(json.dumps([spec["部品"], spec.get(HIDDEN), spec.get(CLOSER), spec.get(FINGERS), spec.get(SWING)], sort_keys=True, ensure_ascii=False).encode()); [h.update(Path(__file__).with_name(n).read_bytes()) for n in ("cut.py", "sort.py", "guide.py", "seen.py")]
    for n, p in b.parts.items():
        h.update(n.encode())
        for q in (p.V, p.T, p.mat, p.uv, p.col, p.ink, *(p.W[k] for k in sorted(p.W)), *(x for k in sorted(p.keys) for x in (np.frombuffer(k.encode(), np.uint8), p.keys[k])), *(m.texture for m in p.mats or [] if isinstance(getattr(m, "texture", None), np.ndarray))): h.update(b"-" if q is None else np.ascontiguousarray(q))
    return h.hexdigest()[:24]


def apply(b, spec, keep=None):
    """書き残した設定どおりに減らす。spec = {"用途": …, "部品": {名前: 上限 mm、または [上限 mm, 向きと色を守る強さ, 重なる物とのすき間も守るか 0・1]、または "寄り"・"標準"・"引き"（形を毎回測って自動で決める。cut.auto。["標準", 50000] と書くと面の上限つき）}} → (前, 後)。自動で決めた段は b.slim に残る。髪型が変わる髪は、自動で書く。keep は結果を残すフォルダ（同じ人物・同じ設定なら、次は減らす計算をしない）"""
    a = count(b); put(b, faces(b, spec, keep)); return a, ones(b, spec["部品"])


def faces(b, spec, keep=None):
    """設定どおりに減らした面 {部品: (面, 材質)}。人物の面はまだ変えない。自動で決めた記録は b.slim に残る"""
    if not isinstance(spec, dict) or not isinstance(spec.get("部品"), dict): raise ValueError("slim.json には、部品ごとの上限 mm を {\"部品\": {名前: 数}} の形で書いてください")
    lack = [n for n in spec["部品"] if n not in b.parts]
    if lack: raise ValueError(f"slim.json にある {'・'.join(lack)} という部品は、この人物にありません")
    if spec.get(HIDDEN, "残す") not in ("外す", "残す"): raise ValueError(f"slim.json の「{HIDDEN}」は、外す か 残す で書いてください")
    near, tips, soft = (spec.get(w) or {} for w in (CLOSER, FINGERS, SWING))
    for word, q in ((CLOSER, near), (FINGERS, tips), (SWING, soft)):
        if not isinstance(q, dict) or any(n not in b.parts or not isinstance(v, (list, tuple)) or len(v) != 2 or not all(isinstance(x, (int, float)) and not isinstance(x, bool) for x in v) or not 0 < v[0] <= 20 or not 0 < v[1] <= 100 for n, v in q.items()): raise ValueError(f"slim.json の「{word}」は、{{部品の名前: [上限 0〜20（mm）, 強さ 0〜100]}} で書いてください")
    todo = {}; use, new = settle(b, spec); spec = {"部品": use, HIDDEN: spec.get(HIDDEN, "残す"), CLOSER: near, FINGERS: tips, SWING: soft}
    for n, v in use.items():
        if v == ONE: continue
        q = list(v) if isinstance(v, (list, tuple)) else [v]
        if q and isinstance(q[0], str):
            if q[0] not in cut.LEVEL or len(q) > 2 or len(q) == 2 and (isinstance(q[1], bool) or not isinstance(q[1], int) or q[1] < 100): raise ValueError(f"slim.json の {n} を自動で決めるときは、{'・'.join(cut.LEVEL)} のどれかか、[段, 面の上限] で書いてください")
            todo[n] = q; continue
        v = list(v) if isinstance(v, (list, tuple)) else [v, 1.]; v += [0] * (3 - len(v))
        if len(v) != 3 or v[2] not in (0, 1) or not all(isinstance(x, (int, float)) and not isinstance(x, bool) for x in v) or not 0 <= v[0] <= 20 or not 0 < v[1] <= 100: raise ValueError(f"slim.json の {n} は、上限 0〜20（mm）か、[上限, 守る強さ 1〜100, 重なりを守るか 0・1] で書いてください")
        if v[0]: todo[n] = v
    import json
    f = None; b.slim = {}
    if keep is not None:
        from pathlib import Path
        f = Path(keep) / f"{key(b, spec)}.npz"
        try:
            with np.load(f) as z: got = {n: (z[f"{i}_T"], z[f"{i}_m"]) for i, n in enumerate(z["名前"].tolist())}; note = json.loads(str(z["記録"]))
            b.slim = {n: {**x, "髪型が変わった": n in new} for n, x in note.items()}
            return got
        except (OSError, KeyError, ValueError): pass      # 無い・書きかけなら、計算し直す
    twin = cut.copies(b); gaps = cut.above(b, twin=twin); got = {}
    for n, v in todo.items():
        if n in twin: continue
        p = b.parts[n]; c, ok = sort.rigid(p)
        if isinstance(v[0], str): *r, b.slim[n] = cut.auto(p, v[0], c, ok, v[1] if len(v) > 1 else None); got[n] = tuple(r); got.update({m: cut.follow(b.parts[m], at, r[0]) for m, (h, at) in twin.items() if h == n}); continue
        gap, x = gaps.get(n) if v[2] else None, near.get(n); at = [] if sways(b, p) else zones(b, p, x, tips.get(n), soft.get(n))
        got[n] = cut.faces(p, v[0] / 1000, c, ok, hold=float(v[1]), gap=gap) if not at else cut.split(p, v[0] / 1000, at, c, ok, float(v[1]), gap)
        if sways(b, p):
            got[n] = cut.mend(p, *got[n], v[0] / 1000, c, ok)[:2]
            if x: got[n] = cut.closer(p, *got[n], front(b, p), x[0] / 1000, float(x[1]), c, ok)
        got.update({m: cut.follow(b.parts[m], at, got[n][0]) for m, (h, at) in twin.items() if h == n})
    if spec[HIDDEN] == "外す" and any(n in got for n in b.parts): seen.strip(b, sort.kinds(b), got)
    note = json.dumps(b.slim, ensure_ascii=False); b.slim = {n: {**x, "髪型が変わった": n in new} for n, x in b.slim.items()}
    if f is not None:
        import os
        f.parent.mkdir(parents=True, exist_ok=True); t = f.with_suffix(f".{os.getpid()}.tmp")
        with open(t, "wb") as o: np.savez(o, 名前=np.array(list(got)), 記録=np.array(note), **{f"{i}_{k}": x for i, r in enumerate(got.values()) for k, x in zip("Tm", r)})
        os.replace(t, f)
    return got


# 測る

def spot(s, at):
    """見る点（世界）。減らす前に1度だけ決めて、前後で同じ所を見る"""
    if not isinstance(at, str): return np.array(at, float) * [1, 1, s.scale]
    b = s.base; f = s.frame(); W = lambda n: f.world_V[f.part_voffset[f.part_names.index(n)]:][:len(b.parts[n].V)]; p = b.face; head = p.V[:, 2] > b.landmarks["chin"][2]
    if at == "head": return W(p.name)[head].mean(0) + [0, 0, .03]
    return W(p.name)[np.asarray(p.W["Hand.L"]) > .9].mean(0) - [0, 0, .05]


SIZE = 900           # 検査の絵の大きさ


def shots(s, q, size=SIZE, views=VIEWS, spots=None, cams=None):
    """用途 q の画面で、いちばん寄ったときと同じ細かさの絵"""
    from ..notes import FACES, FOV
    FACES.setdefault("照れ", "shy")
    out = {}; s.look_name = s.usual; spots = {v[0]: spot(s, v[4]) for v in views} if spots is None else spots
    for name, yaw, pitch, far, at, *rest in views:
        s.pose_name, s.face = (*rest, "なし")[:2] if rest else ("立ち", "なし")
        tall = q["near"][far] * size / q["screen"]; tall = max(tall, 1.9 if name.startswith("全身") else 2.3) if name.startswith("全身") or rest and far else tall
        s.target = spots[name]; s.yaw, s.pitch, s.dist = yaw, pitch, tall / 2 / np.tan(np.radians(FOV / 2)); out[name] = np.asarray(s.draw((size, size), 2))[..., :3].astype(np.int16)
        if cams is not None: cams[name] = s.matrices(), s.pose_name, s.face
    s.pose_name, s.face = "立ち", "なし"; return out


def differ(a, b):
    """1画素のずれを許した色の差 → (差の絵, 人物の画素か, 変わった割合 %)"""
    def one(a, b):
        d = np.full(a.shape[:2], 999, np.int16); B = np.pad(b, ((1, 1), (1, 1), (0, 0)), "edge")
        for i in range(3):
            for j in range(3): d = np.minimum(d, np.abs(a - B[i:i + a.shape[0], j:j + a.shape[1]]).max(2))
        return d
    from scipy.ndimage import uniform_filter
    d = np.maximum(one(a, b), one(b, a)); f = lambda x, n: uniform_filter(x.astype(np.float32), (n, n, 1)); soft = np.abs(f(b - a, 9)).max(2); even = np.sqrt(np.maximum(f(np.square(a.astype(np.float32)), 15) - f(a, 15) ** 2, 0)).max(2) < EVEN; d = np.where((soft > SOFT) & even, np.maximum(d, TELL + 1), d); body = (np.abs(a - a[2, 2]).max(2) > 6) | (np.abs(b - a[2, 2]).max(2) > 6); return d, body, float((d[body] > TELL).mean() * 100) if body.any() else 0.


def redraw(s): s.sent = False; s._frame, s._rest = {}, {}


def body(b):
    """揺れ・当たり・足の接地に使う寸法"""
    from ..move import shape
    q = shape.measure(b.rig, b); f = [q.heel, q.ball, q.tip, q.half, q.ankle, q.leg, q.pitch / 100, *q.limb.values(), *q.head]; return np.array(f + [v for _, x, y, r in q.trunk for v in (*x, *y, r)], float)


def owners(s, cams):
    """減らす前の絵で、画素ごとの手前の部品（縦横とも1つおき）→ {絵: (番号。何も無い所は -1, 部品の名前)}。沈んで見えなくなった部品は、減らした後の絵からは分からない"""
    out = {}
    for name, ((e, v, p), *at) in cams.items():
        s.pose_name, s.face = at; f = s.frame(); ends = np.cumsum([len(s.base.parts[n].T) for n in f.part_names]); h = w = SIZE; y, x = np.mgrid[0:h:2, 0:w:2]; c = np.c_[((x.ravel() + .5) / w * 2 - 1) / p[0, 0], (1 - (y.ravel() + .5) / h * 2) / p[1, 1], np.full(x.size, -1.)]; c /= np.linalg.norm(c, axis=1, keepdims=True); t = f.tree.ray(np.broadcast_to(e, c.shape), c @ v[:3, :3])[1]; out[name] = np.where(t >= 0, np.searchsorted(ends, t, "right"), -1).reshape(x.shape), list(f.part_names)
    s.pose_name, s.face = "立ち", "なし"; return out


def share(D, own):
    """色が変わった画素を、減らす前にそこに写っていた部品ごとに数える → {部品: 変わってよい量の何倍か（いちばん多い絵で）}。D は {絵: (差の絵, 人物の画素)}"""
    out = {}
    for name, (d, body) in D.items():
        o, names = own[name]; half = d[::2, ::2]; n = len(names); whole = max(int(body[::2, ::2].sum()), 1); area, loud, faint = (np.bincount(o[(o >= 0) & m], minlength=n) for m in (True, half > TELL, half > FAINT))
        for q in np.flatnonzero(area): w, v = area[q] / whole * 100, loud[q] / whole * 100; out[names[q]] = max(out.get(names[q], 0.), (v - PART[1] * w) / PART[0], v / PART[2] / max(w, .05) if v > PART[3] else 0., faint[q] / area[q] / PART[4] if faint[q] / whole * 100 > PART[3] else 0.)      # 1 で上限
    return out


def blame(s, cams, D, own):
    """share に、減らした後の絵で手前にある部品（輪郭の線のはみ出しと、下から出てきた物）の分も足す"""
    out = share(D, own)
    for name, (d, body) in D.items():
        y, x = np.nonzero((d > TELL) & body); whole = max(int(body.sum()), 1); o, names = own[name]; wide = np.bincount(o[o >= 0], minlength=len(names)) * 4 / whole * 100
        if len(x) < whole * PART[3] / 100: continue      # どの部品も上限を超えない絵は、調べない
        s.pose_name, s.face = cams[name][1:]; f = s.frame(); ends = np.cumsum([len(s.base.parts[n].T) for n in f.part_names])
        k = max(1, len(x) // 4000); y, x = y[::k], x[::k]; h, w = d.shape; e, v, p = cams[name][0]; u = np.c_[(x + .5) / w * 2 - 1, 1 - (y + .5) / h * 2]; C = np.c_[u[:, 0] / p[0, 0], u[:, 1] / p[1, 1], np.full(len(u), -1.)]; C /= np.linalg.norm(C, axis=1, keepdims=True); hit = np.full(len(u), -1)
        for du in ((0, 0), (1.5, 0), (-1.5, 0), (0, 1.5), (0, -1.5)):      # 輪郭の線は部品の外へはみ出すので、すぐ隣も見る
            i = np.flatnonzero(hit < 0)
            if not len(i): break
            c = C[i] + np.r_[np.array(du) * 2 / h / np.array([p[0, 0], p[1, 1]]), 0]; hit[i] = f.tree.ray(np.broadcast_to(e, c.shape), c @ v[:3, :3])[1]
        for q, m in zip(*np.unique(np.searchsorted(ends, hit[hit >= 0], "right"), return_counts=True)): n = f.part_names[q]; v = m * k / whole * 100; out[n] = max(out.get(n, 0.), (v - PART[1] * wide[q]) / PART[0], v / PART[2] / max(wide[q], .05) if v > PART[3] else 0.)
    s.pose_name, s.face = "立ち", "なし"; return out


def run(s, purpose, stages=STAGES, look=True, say=print, push=1):
    """s は notes.Scene。その場で減らす → 記録。push 目標に届かないとき、LEVELS の何番目まで進むか（0 は、見た目が変わらない所まで）"""
    if purpose not in PURPOSE: raise ValueError(f"用途 {purpose} はありません（{'・'.join(PURPOSE)}）")
    q = PURPOSE[purpose]; b = s.base; K = sort.kinds(b); twin = cut.copies(b); gaps = cut.above(b, twin=twin); start = count(b); every = VIEWS + MOOD; spots = {v[0]: spot(s, v[4]) for v in every} if look else None; first = {}; before = shots(s, q, views=every, spots=spots, cams=first) if look else {}; own = owners(s, first) if look else {}; size = body(b); log, spec, now, orig, rows = [], {}, dict(before), {}, []; full = lambda: q["goal"] and count(b) <= q["goal"][1]
    hair = spare(b, [n for n in b.parts], q); spec = {n: ONE for n in K if cut.stacked(b.parts[n])}; ones(b, spec); K = {n: x for n, x in K.items() if n not in spec}
    say(f"{purpose}：今 {start:,} 三角" + (f" → 目標 {q['goal'][0]:,}〜{q['goal'][1]:,}" if q["goal"] else "（目標の数なし。見た目が変わらない所だけ下げる）"))
    for level, (title, wide, slack) in enumerate(LEVELS[:push + 1 if q["goal"] else 1]):
        if full(): break
        say(f"{title} 範囲")
        for kind in stages:
            if full(): break
            a = count(b); ease, done, was, bad, move, order = {}, {}, {}, {}, 0., {}; again = None; views = every if kind in ("肌", "表情") else VIEWS; tries = len(LADDER) if level == 0 else 4
            if look and views is every: redraw(s); now.update(shots(s, q, views=MOOD, spots=spots))      # 表情の絵は、ほかの段では描き直していない
            had = {n: differ(before[n], v)[2] for n, v in now.items()}
            for k in range(tries):
                d, w = lower(b, K, kind, [x * wide for x in q["mm"]], again, ease, order, orig, q.get("skin", 0), gaps, twin, q.get("fine")); done.update(d); was.update(w)
                if not done: break
                guilty = {}
                if look: redraw(s); cams = {}; new = shots(s, q, views=views, spots=spots, cams=cams); D = {n: differ(before[n], new[n]) for n in cams}; bad = {n: x[2] for n, x in D.items()}; guilty = {n: v for n, v in blame(s, cams, {n: x[:2] for n, x in D.items()}, own).items() if n in done}
                move = float(np.abs(body(b) - size).max() * 1000); over = [n for n, v in guilty.items() if v > slack]
                more = {n: v - had[n] for n, v in bad.items()}      # 前の段までに出た差は引いて、この段で増えた分を見る
                if not over and guilty and (max(more.values()) > LOOK * slack or any(v > LOOK * slack * 2 and more[n] > LOOK * slack / 4 for n, v in bad.items())): over = sorted(guilty, key=guilty.get)[-3:]
                if move > .5: over = list(done)
                if not over: now.update(new if look else {}); break
                over = list(dict.fromkeys(done[n].get("写し", n) for n in over)); both = [n for n, x in done.items() if n in over or x.get("写し") in over]; back(b, {n: was.pop(n) for n in both}); [done.pop(n) for n in both]; again = over; ease.update({n: ease.get(n, 0) + 1 + sum(guilty.get(n, 0.) > slack * x for x in (3, 10)) for n in over}); say(f"  {kind}：{'・'.join(over[:6])}{' ほか' if len(over) > 6 else ''} が見た目に出るので、" + ("その部品だけ守りを強める" if k < tries - 1 else "この範囲では下げない"))
            else:
                if look and done: redraw(s); new = shots(s, q, views=views, spots=spots); bad = {n: differ(before[n], v)[2] for n, v in new.items()}; now.update(new)
            redraw(s); spec.update({n: [x["上限mm"], x["強さ"], x["重なり"]] for n, x in done.items() if "写し" not in x}); log.append(dict(範囲=title, 段=kind, 前=a, 後=count(b), 見た目={n: round(v, 3) for n, v in bad.items()} if done else {}, 寸法の動きmm=round(move, 3), 部品=done, 下げなかった=[n for n, z in K.items() if z[0] == kind and n not in done and n not in twin and len(b.parts[n].T) >= 100])); say(f"  {kind}：{a:,} → {count(b):,}" + (f"（色が変わった画素 最大 {max(bad.values(), default=0.):.2f}%、体の寸法の動き {move:.2f} mm）" if done else ""))
        rows.append((title, count(b), dict(now)))
    return dict(用途=purpose, 前=start, 後=count(b), 目標=q["goal"], 段=log, 設定={"用途": purpose, "部品": spec, **({"髪が変わったとき": k} if (k := {n: x for n, x in hair.items() if n in spec}) else {}), **{w: {b.face.name: list(v)} for w, v in zip((CLOSER, FINGERS, SWING), q.get("fine") or ()) if b.face.name in spec and not sways(b, b.face)}}, 今の内訳={k: v for k, v in sort.table(b, K).items() if v}, 体の肌=trunk(b.face), 絵=[("今", start, before), *rows])
