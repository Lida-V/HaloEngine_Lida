# Copyright (c) 2026 Lida
"""作画演出。カットの fx に書く、絵へ直接描き込む演出：漫画記号・残像・筆の軌跡・流線・人物と背景の描き分け。
{"t": 秒, "type": 名前, "seconds": 長さ, "strength": 0〜2, "at": 追う場所, "color": "#rrggbb", …}
粒子や気体のような立体の効果は halo/vfx。ここは描き終わった絵への平面の作画で、人物の範囲だけを同じカメラでもう1枚描いて使う。"""
import copy
import math
import numpy as np

from .camera import project
from .effects import foreshorten
from .face import frame_of
from .manga import INK, SYMBOLS, WHITE, Paper, circle, cloud, curve, rgb, ribbon, star, symbol, taper
from ..core.geom import Material, Tree, ss

# 名前: (日本語, 分け方, 長さ 秒, 既定の色, 追う場所)
KINDS = {
    "sweat": ("汗", "記号", 1.2, None, "head"), "anger": ("怒り", "記号", 1.2, None, "head"), "surprise": ("びっくり線", "記号", .7, None, "head"),
    "question": ("はてな", "記号", 1.2, None, "head"), "exclaim": ("びっくり", "記号", 1., None, "head"), "heart": ("ハート", "記号", 2., None, "head"),
    "sleep": ("ねむり", "記号", 2.5, None, "head"), "sigh": ("ため息", "記号", 1., None, "head"), "sparkle": ("きらきら", "記号", 1.5, None, "head"),
    "note": ("音符", "記号", 2., None, "head"), "dizzy": ("ぐるぐる", "記号", 1.5, None, "head"), "idea": ("ひらめき", "記号", 1.2, None, "head"),
    "blush": ("照れ線", "顔", 1.5, "#e8455f", "face"), "tears": ("涙", "顔", 1.5, "#9fdcff", "face"), "gloom": ("どんより", "顔", 1.5, "#4a4f96", "head"),
    "afterimage": ("残像", "動き", .5, None, "body"), "brush": ("筆の軌跡", "動き", .6, INK, "hand_r"), "speed": ("流線", "動き", .6, WHITE, "body"),
    "puff": ("土煙", "動き", .7, "#f3ead9", "feet"),
    "focus": ("筆の集中線", "衝撃", .5, INK, "face"), "burst": ("ベタフラッシュ", "衝撃", .4, INK, "face"), "ring": ("衝撃の輪", "衝撃", .45, WHITE, "hand_r"),
    "crack": ("亀裂", "衝撃", .5, WHITE, "hand_r"), "cross": ("十字光", "衝撃", .35, "#fff4d0", "hand_r"),
    "rush": ("放射ぶれ", "衝撃", .4, None, "hand_r"), "impact": ("インパクトフレーム", "衝撃", 1 / 6, "#0c0812", "hand_r"), "kanada": ("金田光り", "衝撃", 10 / 24, "#3d5cff", "hand_r"), "bolt": ("稲光", "衝撃", .4, "#8fd0ff", "hand_r"),
    "backdrop": ("背景の置き換え", "描き分け", .4, WHITE, "body"), "silhouette": ("影絵", "描き分け", .25, INK, "body"), "rim": ("縁の光", "描き分け", .6, "#ffe9b0", "body"),
    "duotone": ("2色刷り", "描き分け", .4, INK, "body"), "halftone": ("網点", "描き分け", .8, INK, "body"), "hatch": ("ハッチング", "描き分け", .8, INK, "body"),
    "grade": ("色の世界", "描き分け", 1.5, "#0a1040", "body"), "glare": ("強い光のにじみ", "衝撃", 1.5, None, "hand_r"),
}
SCOPES = ("all", "person", "background")
ITEMS = {"t", "type", "seconds", "strength", "at", "offset", "size", "color", "color2", "side", "angle", "scope", "count", "seed", "step", "level", "who", "snap", "front", "hold", "phase", "spin", "layers", "frames", "keep", "toward", "invert"}
FRONT = {"backdrop", "silhouette", "rim", "duotone", "halftone", "hatch", "focus", "burst", "speed"}      # 人物と背景を分ける種類。front（手前の物を残す）が使える
LATE = {"anger", "dizzy", "exclaim", "heart", "idea", "note", "question", "sleep", "sweat"}   # 1枚目が空の記号。snap で2枚目から始める
ORDER = {"描き分け": 0, "動き": 1, "衝撃": 2, "顔": 3, "記号": 4}              # 重ねる順。記号がいちばん上


def check(q, path="fx"):
    """1つの指定を検査する。作画演出でなければ False"""
    k = q.get("type") if isinstance(q, dict) else None
    if k not in KINDS: return False
    def bad(name, text): raise ValueError(f"{path}.{name}: {text}")
    extra = set(q) - ITEMS
    if extra: bad(k, f"知らない項目 {sorted(extra)}。使えるのは {', '.join(sorted(ITEMS))}")
    number = lambda v: type(v) in (int, float) and math.isfinite(v)
    for name, lo, hi in (("t", 0, 120), ("seconds", .01, 120), ("strength", 0, 2), ("size", .05, 10), ("angle", -360, 360), ("level", 0, 1), ("count", 1, 200), ("seed", 0, 10 ** 6), ("step", 1, 12)):
        if name in q and not (number(q[name]) and lo <= q[name] <= hi): bad(name, f"{q[name]!r} は {lo}〜{hi} の数にしてください")
    for name in ("count", "seed", "step"):
        if name in q and q[name] != int(q[name]): bad(name, "整数にしてください")
    for name in ("color", "color2"):
        v = q.get(name)
        if v is not None and not (isinstance(v, str) and len(v) == 7 and v[0] == "#" and all(c in "0123456789abcdefABCDEF" for c in v[1:])): bad(name, f"{v!r} は #RRGGBB で書いてください")
    if type(q.get("snap", False)) is not bool: bad("snap", "true か false")
    if "hold" in q and (k != "impact" or type(q["hold"]) is not bool): bad("hold", "impact だけの項目で、true か false（当たりの間、動きと技を止めるか）")
    for name in ("frames", "keep"):
        if name in q and k != "impact": bad(name, "impact だけの項目です")
    if "frames" in q:
        v, life = q["frames"], q.get("seconds", KINDS["impact"][2])
        if not isinstance(v, list) or not v or any(x not in ("flash", "void", "night", "day") for x in v): bad("frames", "flash（真っ白）・void（真っ黒）・night（黒地の絵）・day（白地の絵）を、1コマ（1/24秒）ずつ並べた物")
        if len(v) > life * 24 + 1e-6: bad("frames", f"{len(v)} コマ分あります。seconds を {len(v) / 24:.4f} 以上にしてください")
    if "keep" in q:
        try: rgb(q["keep"])
        except (ValueError, TypeError, AttributeError): bad("keep", "#rrggbb の色（光っている所だけに残す色）")
    if "invert" in q and type(q["invert"]) is not bool: bad("invert", "true か false（最後の1コマで明暗を反転するか）")
    if "toward" in q and (not isinstance(q["toward"], list) or len(q["toward"]) != 3 or any(type(x) not in (int, float) or not math.isfinite(x) for x in q["toward"])): bad("toward", "[x, y, z]（撃つ先の場所）")
    for name in ("phase", "spin", "layers", "toward", "invert"):
        if name in q and k != "kanada": bad(name, "kanada だけの項目です")
    if q.get("phase", "flash") not in ("flash", "burst", "charge"): bad("phase", "flash（撃つ瞬間の一瞬の光）か burst（弾けて星が散る光）か charge（ゆっくり溜める光）")
    if q.get("phase", "flash") != "flash" and ("toward" in q or "invert" in q): bad("toward・invert", "phase が flash のときだけの項目です")
    if "spin" in q and not (number(q["spin"]) and abs(q["spin"]) <= 180): bad("spin", "1秒に回る角度。-180〜180 の数")
    if "layers" in q and q["layers"] not in (1, 2, 3, 4): bad("layers", "重ねる数。1〜4 の整数")
    if "side" in q and q["side"] not in ("left", "right"): bad("side", "left か right（画面の向き）")
    if "scope" in q and q["scope"] not in SCOPES: bad("scope", f"使えるのは {', '.join(SCOPES)}")
    if "offset" in q and not (isinstance(q["offset"], (list, tuple)) and len(q["offset"]) == 2 and all(map(number, q["offset"]))): bad("offset", "[横, 縦] の2つの数")
    if "who" in q and not (isinstance(q["who"], str) and q["who"]): bad("who", "会話の人物の名前を書いてください")
    v = q.get("front", False)
    if type(v) is not bool and not (isinstance(v, (list, tuple)) and v and all(isinstance(n, str) and n for n in v)): bad("front", "true か、配置物の id の並び（例：[\"desk\"]）")
    if v and k not in FRONT: bad("front", f"使えるのは {', '.join(sorted(FRONT))}")
    v = q.get("at")
    if v is not None and not isinstance(v, str) and not (isinstance(v, (list, tuple)) and len(v) == 3 and all(map(number, v))): bad("at", "場所の名前か [x, y, z]")
    if KINDS[k][1] in ("記号", "顔") and v not in (None, "head", "face"): bad("at", f"{k} は頭に付きます。位置は offset で動かしてください")
    return True


class Cutout:
    """人物の範囲と、顔の肌の範囲。色の絵と同じ姿勢・カメラで、塗り分けた絵を1枚描いて読む"""
    def __init__(s, stage, front=frozenset()):
        """front: 人物と一緒に残す配置物の key"""
        from .. import spec
        from ..core.render import Renderer
        s.stage, s.R, s.key = stage, Renderer(), None
        base = stage.base
        s.look = dict(spec.normalize({})["look"], preset="toon", bloom=0., outline_mm=0., saturation=1.)
        s.sky = dict(stage.sky, clouds=0., stars=0., haze=0., sun_power=0., top="#000000", horizon="#000000")
        s.sky.pop("physical", None)
        s.tools, s.skin = {}, None
        def flat(p, color, vcol=False):
            q = copy.copy(p)
            q.mats = [Material(f"cut{i}", color, "flat", ink=0., shadow=False, vcol=vcol, visible=m.visible, double=m.double,
                               alpha=1. if m.alpha > .5 else .01) for i, m in enumerate(p.mats)]
            q.solid_xyz = q.N = None
            return q
        s.flat = flat
        if base:
            for p in base.parts.values():
                q = flat(p, (1, 1, 1), True)
                skin = np.zeros(len(p.V))
                if p is base.face:
                    i = stage.rig.i["Head"]
                    skin = s.skin = np.asarray(sum((w for n, w in p.W.items() if n == "Head" or _under(stage.rig, stage.rig.i[n], i)), np.zeros(len(p.V)))) > .5
                q.col = np.stack([np.ones(len(p.V)), skin.astype(float), np.zeros(len(p.V))], 1)
                s.R.add(q, stage.rig.i)
        if stage.world:
            tool = getattr(stage, "tool", None) or {}
            spans = tool.get("spans", ())
            keep_ = [q for o in stage.world.objects if o["key"] in front and o["key"] != tool.get("key") for q in o["spans"]]
            for p in stage.world.parts:
                hold = np.zeros(len(p.V), bool)
                for n, a, b in spans: hold[a:b] |= n == p.name
                near = np.zeros(len(p.V), bool)
                for n, a, b in keep_: near[a:b] |= n == p.name
                if not hold.any() and not near.any():
                    s.R.add(flat(p, (0, 0, 0)))
                    continue
                part, near = hold[p.T].all(1), near[p.T].all(1)                       # 手に持つ道具だけを分け、持っている間は人物として塗る
                for tag, keep, color in (("rest", ~part & ~near, (0, 0, 0)), ("front", near, (0, 0, 1)), ("free", part, (0, 0, 0)), ("held", part, (1, 0, 0))):
                    if not keep.any(): continue
                    q = flat(p, color)
                    q.name, q.T, q.mat = f"{p.name}#{tag}", p.T[keep], np.asarray(p.mat)[keep]
                    s.R.add(q, skip_weld=True)
                    s.tools.setdefault(p.name, []).append((tag, q))
        s.crowd = {}

    def held(s, P, f):
        """道具を握ってから離すまで"""
        e = (P.report.get("grasp") or {}).get("events") if isinstance(getattr(P, "report", None), dict) else None
        return bool(e) and e["握る"] <= f < e["離す"]

    def __call__(s, P, f, view, proj, size, limb=None, eye=None, time=None):
        """→ (人物, 顔の肌, 手前に残す物)。どれも (高さ,幅) 0〜1"""
        key = (id(P.D), f, view.tobytes(), proj.tobytes(), tuple(size))
        if key != s.key:
            st = s.stage
            time = f / P.fps if time is None else time
            if st.world:
                for n, V in st.world.update(time).items():
                    for _, p in s.tools.get(n) or [(None, st._part(n))]: s.R.add(p, V=V, recalc_normals=False, skip_weld=True)
                on = s.held(P, f)
                for rows in s.tools.values():
                    for tag, p in rows:
                        if tag in ("free", "held"): s.R.show(p.name, on == (tag == "held"))
            company = getattr(st, "company", None)
            if company:                                                             # 会話の相手も人物。顔の肌は色で分ける
                for p, V in company.poses(f):
                    if p.name not in s.crowd:
                        q = s.crowd[p.name] = s.flat(p, (1, 1, 1), True)
                        q.col = np.stack([np.ones(len(p.V)), s.skin if p.name.endswith("." + st.base.face.name) else np.zeros(len(p.V)), np.zeros(len(p.V))], 1)
                    s.R.add(s.crowd[p.name], V=V, recalc_normals=False, skip_weld=True)
            s.R.pose(st.base, P.D, P.P, f, P.root[f], frame_of(P.w, f))
            if limb: s.R.bones(foreshorten(st.rig.matrices(P.D, P.P, f, P.root[f]), st.rig, limb, eye))
            a = s.R.frame(view, proj, s.sky, s.look, size, head=st.point(P, f, "head_center"), focus=P.A["body"][f], time=time, vignette=0.,
                          wind=st.spec["world"].get("wind")).astype(np.float32) / 255
            s.key, s.value = key, (a[..., 0].copy(), a[..., 1].copy(), a[..., 2].copy())
        return s.value


def _under(rig, i, top):
    while i >= 0:
        if i == top: return True
        i = rig.p[i]
    return False


def in_front(stage, P, c, frames, share=.005, points=3000):
    """frames の間に、人物より手前で人物を隠す配置物の key。人物の点からカメラへの間にある物を数え、点の share 以上を隠した物だけを返す"""
    from ..move.audit import Surface, frame_data
    w, st = stage.world, stage
    if w is None or not w.objects: return frozenset()
    parts = {p.name: p for p in w.parts}
    solid = {n: p.T[np.array([m.alpha > .5 and m.visible for m in p.mats])[np.asarray(p.mat)]] for n, p in parts.items()}
    if getattr(st, "_front", None) is None:
        rows = [(n, a, b, i) for i, o in enumerate(w.objects) for n, a, b in o["spans"] if n in parts]
        T = {}
        for n, a, b, i in rows:
            t = solid[n]
            T.setdefault(n, []).append((t[((t >= a) & (t < b)).all(1)], i))
        st._front = T, [q for q in (Surface(p, st.rig, st.scale) for p in st.base.parts.values() if len(p.T)) if len(q.tri)], {}
    groups, person, trees = st._front
    hit = np.zeros(len(w.objects))
    total = 0
    driven = {k: np.broadcast_to(np.ravel(v), (P.F,)) for k, v in st.base.drive(P.D).items()}
    for f in frames:
        moved = w.update(f / P.fps)
        key = f if moved else None
        if key not in trees:
            V, tri, own, at = [], [], [], 0
            for n, q in groups.items():
                X = moved.get(n, parts[n].V)
                V.append(X)
                for t, i in q:
                    tri.append(t + at)
                    own.append(np.full(len(t), i))
                at += len(X)
            trees[key] = (Tree(np.concatenate(V).astype(float), np.concatenate(tri)), np.concatenate(own)) if at else None
        if trees[key] is None: continue
        tree, own = trees[key]
        M, k = frame_data(st, P, {}, f, driven)
        X = np.concatenate([q.vertices(M, k) for q in person])
        i, eye = f - c.start, c.eye[f - c.start]
        q = project(c.view[i], c.lens[i], P.size[0] / P.size[1], X)
        X = X[(q > 0).all(1) & (q < 1).all(1) & ((X - eye) @ -c.view[i][2, :3] > .05)]
        if not len(X): continue
        X = X[np.random.default_rng(f).permutation(len(X))[:points]]
        d = X - eye
        far = np.linalg.norm(d, axis=1)
        t, face = tree.ray(np.broadcast_to(eye, X.shape), d / far[:, None])
        on = (face >= 0) & (t < far - .01)
        hit += np.bincount(own[face[on]], minlength=len(hit))
        total += len(X)
    return frozenset(w.objects[i]["key"] for i in np.flatnonzero(hit > share * max(total, 1)))


class Shot:
    """1コマぶんの、カメラ・人物の範囲・追う点"""
    def __init__(s, stage, P, f, c, i, q, size, look, img, who=None):
        """who: 会話の相手に付けるときの、その人物の計画"""
        from ..core.render import perspective
        s.main = P
        P = who or P
        s.stage, s.P, s.f, s.c, s.i, s.q, s.size, s.look, s.img = stage, P, f, c, i, q, size, look, img
        s.view, s.proj, s.asp = c.view[i], perspective(c.fov(i), size[0] / size[1]), size[0] / size[1]
        s.k = size[1] / 720                                    # 線の太さの基準。720p で決めた画素を、絵の高さに合わせる
        s.paper, s.item, s.span = None, None, None

    def front(s):
        """今描いている指定（paint が入れる item・span）の、手前に残す物の key"""
        v = s.item.get("front") if s.item else None
        if not v: return frozenset()
        st = s.stage
        if v is not True: return frozenset(o["key"] for o in (st.world.objects if st.world else ()) if o["key"] in v or o["key"].rsplit(":", 1)[0] in v)
        a, b = s.span
        key = id(s.main.D), s.c.start, a, b
        memo = st.__dict__.setdefault("_front_memo", {})
        if key not in memo:                                                          # 演出の間ずっと同じ物を残す。途中で出たり消えたりさせない
            memo[key] = in_front(st, s.main, s.c, np.unique(np.linspace(max(a, s.c.start), min(b, s.c.start + s.c.n - 1), 6).round().astype(int)))
        return memo[key]

    def cut(s, f=None):
        st = s.stage
        if st.base is None: raise ValueError("この演出には人物が必要です")
        front, made = s.front(), st.__dict__.setdefault("_cutout", {})
        if front not in made: made[front] = Cutout(st, front)
        return made[front](s.main, s.f if f is None else f, s.view, s.proj, s.size, s.q.get("foreshorten"), s.c.eye[s.i], s.f / s.P.fps)

    def person(s):
        """人物の範囲。front を書いた演出では、手前に残す物も入る"""
        a = s.cut()
        return a[0] if s.item is None or not s.item.get("front") else np.minimum(a[0] + a[2], 1)

    def px(s, X):
        """世界の点 → 画素"""
        return project(s.view, s.c.lens[s.i], s.asp, X) * [s.size[0], s.size[1]]

    def anchor(s, at, f=None):
        """追う場所の世界の点"""
        f = s.f if f is None else f
        if not isinstance(at, str): return np.asarray(at, float)
        A = s.P.A or {}
        at = "face" if at == "head" else at
        if np.ndim(A.get(at)) != 2: raise ValueError(f"fx.at: {at!r} は使えません。使えるのは {', '.join(sorted(k for k, v in A.items() if np.ndim(v) == 2))} または [x,y,z]")
        return A[at][min(f, len(A[at]) - 1)]

    def ahead(s, X): return float(-(s.view[2, :3] @ X + s.view[2, 3]))    # カメラからの奥行き m

    def head(s):
        """頭の中心・半径・上の向き（画面）"""
        A, st = s.P.A, s.stage
        crown, face = A["crown"][s.f], st.point(s.P, s.f, "head_center")
        up3 = crown - face
        a, b = s.px(face), s.px(crown)
        r = float(np.linalg.norm(up3)) * s.size[1] / (2 * s.ahead(face) * 13.5 / float(s.c.lens[s.i])) * 1.02
        up = b - a
        up = up / np.linalg.norm(up) if np.linalg.norm(up) > .25 * r else np.array([0., -1.])
        return a, r, up

    def region(s, scope): return None if scope == "all" else s.person() if scope == "person" else 1 - s.person()


# ---- 顔に描く物。休止の顔へ正面から当てた点を、頭の骨で動かす ----
def on_face(s, yz):
    """休止の顔の上の点 (左右, 高さ) → 画素と、カメラを向いているか"""
    st = s.stage
    face = st.base.face
    if getattr(st, "_face_tree", None) is None: st._face_tree = Tree(face.V, face.T)
    yz = np.asarray(yz, float)
    o = np.c_[np.full(len(yz), 1.), yz]
    d, t = st._face_tree.ray(o, np.array([-1., 0, 0]))
    X = o - np.c_[np.where(t >= 0, d, .9), np.zeros((len(yz), 2))]
    N = st._face_tree.normal(np.maximum(t, 0))
    M = st.rig.matrices(s.P.D, s.P.P, s.f, s.P.root[s.f])[st.rig.i["Head"]].astype(float)
    W = X @ M[:, :3].T + M[:, 3]
    to = s.c.eye[s.i] - W
    return s.px(W), ((N @ M[:, :3].T) * to).sum(1) > .15 * np.linalg.norm(to, axis=1) * np.linalg.norm(M[0, :3])


def blush(s, p, q, u, life, a):
    """ほおの斜め線。髪に隠れる所には描かない"""
    L, skin = s.stage.base.landmarks, s.cut()[1]
    ey, ez, mz = abs(L["eye"][1]), L["eye"][2], L["mouth"][2]
    r = s.head()[1]
    n = int(q.get("count", 3))
    z = ez - .56 * (ez - mz)
    size = q.get("size", 1.)
    grow = np.clip(u / .15, 0, 1)
    for sd in (1, -1):
        c = np.array([sd * ey * 1.12, z])
        P, face = on_face(s, c + np.stack([np.linspace(-1, 1, 9) * ey * .5, np.zeros(9)], 1))
        if face.mean() > .4:                                                       # 線の下の、ほんのりした赤み
            m = p.mask([curve(np.concatenate([P + [0, -.1 * r], P[::-1] + [0, .1 * r]]), True, 3)])
            if m:
                import cv2
                full = np.zeros((p.h, p.w), np.float32)
                full[m[0]] = m[1]
                full = cv2.GaussianBlur(full, (0, 0), max(.08 * r, .5))
                p.lay((slice(None), slice(None)), full, q.get("color2", "#ff8fa0"), .5 * a * grow, skin, "multiply")
        for k in range(n):
            x = (k - (n - 1) / 2) * ey * .34 * size
            v = np.linspace(-1, 1, 9)
            line = c + np.stack([x + v * ey * .12 * size, v * ey * .26 * size], 1)
            Q, ok = on_face(s, line)
            if ok.sum() > 3: p.fill(ribbon(Q[ok], (.5 * r * .052 * size * taper(9, .3, .5, .2) * grow)[ok]), q.get("color", KINDS["blush"][3]), a, skin)


def tears(s, p, q, u, life, a):
    """両目からあごへ流れる涙。先は流れ落ち、しずくが離れる"""
    L, skin = s.stage.base.landmarks, s.cut()[1]
    ey, ez, cz = abs(L["eye"][1]), L["eye"][2], L["chin"][2]
    r = s.head()[1]
    size, color = q.get("size", 1.), q.get("color", KINDS["tears"][3])
    top, low = ez - .27 * (ez - cz), cz + .2 * (ez - cz)
    reach = np.clip(u / .35, 0, 1)
    for sd in (1, -1):
        z = np.linspace(top, top + (low - top) * reach, 16)
        y = sd * ey * (1.04 + .1 * np.sin((top - z) / max(top - low, 1e-6) * 2.4) - .34 * ((top - z) / max(top - low, 1e-6)) ** 2)
        Q, ok = on_face(s, np.stack([y, z], 1))
        far = np.linalg.norm(np.diff(Q, axis=0), axis=1)
        jump = np.flatnonzero(far > np.maximum(5 * np.median(far), .12 * r))            # 細いあごでは、頬を外れて奥の首や襟に当たる。そこから先は描かない
        if len(jump): ok[jump[0] + 1:] = False
        if ok.sum() < 4: continue
        Q = Q[ok]
        w = r * .05 * size * (.75 + .25 * np.sin(np.arange(len(Q)) * .9 - u * 14)) * np.linspace(.75, 1.15, len(Q))
        p.fill(ribbon(Q, w + .018 * r), "#3f78b8", a * .9, skin)
        p.fill(ribbon(Q, w), color, a, skin)
        p.fill(ribbon(Q + [-.018 * r, 0], w * .32), WHITE, a, skin)
        if reach >= 1:
            v = ((u - .35) * 2.2 + (sd > 0) * .5) % 1
            c = Q[-1] + [sd * .03 * r, (.1 + 1.1 * v * v) * r]
            from .manga import Pen, drop
            pen = Pen(p, c, r * .2 * size, 0, a * min(1, (1 - v) * 3))
            pen.shape(drop(), color, .08, "#3f78b8")
            pen.done()


def gloom(s, p, q, u, life, a):
    """頭の片側にかかる縦線と、青い陰"""
    c, r, up = s.head()
    person = s.person()
    color, side = q.get("color", KINDS["gloom"][3]), 1 if q.get("side", "right") == "right" else -1
    size, n = q.get("size", 1.), int(q.get("count", 9))
    g = np.random.default_rng(q.get("seed", 0) + 5)
    y, x = np.mgrid[0:p.h, 0:p.w].astype(np.float32)
    d = (np.stack([x - c[0], y - c[1]], -1) @ up.astype(np.float32)) / r           # 頭の上が正
    shade = ss(-.75, .9, d).astype(np.float32) * (d < 2.2) * float(np.clip(u / .25, 0, 1))
    grey = _light(p.a)[..., None] * 255
    p.a += (grey - p.a) * (shade * person * .55 * a)[..., None]                  # 色を抜いてから青くする。黄色い髪でも濁らない
    p.lay((slice(None), slice(None)), shade, "#6f78c8", .72 * a, person, "multiply")
    right = np.array([-up[1], up[0]])
    for k in range(n):
        v = (k + .5) / n
        x0 = side * (-.15 + 1.3 * v) * size
        top, long = 1.42 - .3 * v ** 2, (.75 + .6 * g.uniform() + .45 * v) * size * np.clip(u / .2 - v * .6, 0, 1)
        if long < .05: continue
        P = [c + right * x0 * r + up * (top - long * t) * r for t in np.linspace(0, 1, 10)]
        p.fill(ribbon(P, r * .022 * taper(10, .05, .8, .1)), color, a * .95)


# ---- 動き ----
def afterimage(s, p, q, u, life, a):
    """前のコマの人物を、今の人物の後ろへ薄く残す。color を書くと1色の影になる"""
    n, gap = int(q.get("count", 3)), int(q.get("step", 3))
    now = s.person()
    room = 1 - now
    P = copy.copy(s.main)
    j = P.cams.index(s.c)
    c = copy.copy(s.c)
    c.eye, c.view, c.lens, c.want, c.point, c.height = (np.broadcast_to(np.asarray(v)[s.i], np.shape(v)) for v in (c.eye, c.view, c.lens, c.want, c.point, c.height))
    P.cams = [*P.cams[:j], c, *P.cams[j + 1:]]
    P.shots, P.drawn = [{k: v for k, v in x.items() if k not in ("fx", "vfx")} for x in P.shots], None
    P.fx = [dict(lines=0., line_center=(.5, .5), flash=0., vignette=0., black=0., invert=0., mono=0.)] * P.F
    P.footsteps = P.rain_actor = None
    for k in range(n, 0, -1):                                                       # 古い物から重ねる
        g = s.f - k * gap
        if g < s.c.start: continue
        m = s.cut(g)[0]
        ghost = s.stage.draw(P, g, s.size, s.look).astype(np.float32)
        if "color" in q:
            v = (ghost @ np.array([.3, .59, .11], np.float32))[..., None] / 255
            ghost = rgb(q["color"]) * (.45 + .55 * v) + 255 * .25 * v * v
        w = (m * room * (.72 * a * (1 - (k - 1) / (n + .6))))[..., None]
        p.a += (ghost - p.a) * w


def path(s, at, f0, f1, n):
    """追う場所の、コマの間もなめらかな道のり（世界）"""
    f = np.linspace(max(f0, s.c.start), f1, n)
    A = s.P.A["face" if at == "head" else at]
    if np.ndim(A) != 2: raise ValueError(f"fx.at: {at!r} は動く場所ではありません")
    lo = int(max(s.c.start, math.floor(f[0]) - 2))
    hi = int(min(s.c.start + s.c.n - 1, math.ceil(f[-1]) + 2))
    from scipy.interpolate import CubicSpline
    if hi - lo < 2: return f, np.repeat(A[lo:lo + 1], n, 0)
    return f, CubicSpline(np.arange(lo, hi + 1), A[lo:hi + 1])(f)


def brush(s, p, q, u, life, a):
    """手や足が通った道に、毛先の割れた筆の線を引く。既定は人物の奥。scope を all にすると、手前を通る所は人物に重ねる"""
    at = q.get("at", KINDS["brush"][4])
    if not isinstance(at, str): raise ValueError("fx.at: brush は動く場所の名前を書いてください")
    n = 90
    t0 = s.c.start + (s.f - s.c.start) - u * s.P.fps
    back_ = min(.42, life) * s.P.fps                                                  # 線に残る時間
    f, X = path(s, at, max(t0, s.f - back_), s.f, n)
    Q = s.px(X)
    long = np.linalg.norm(np.diff(Q, axis=0), axis=1).sum()
    if long < 14 * s.k: return
    r, person = s.head()[1], s.person()
    depth = np.array([s.ahead(x) for x in X]) > s.ahead(s.P.A["hips"][s.f]) + .05
    if q.get("scope", "background") != "all": depth[:] = True
    size, color = q.get("size", 1.), q.get("color", KINDS["brush"][3])
    speed = np.r_[0, np.linalg.norm(np.diff(Q, axis=0), axis=1)]
    speed = np.convolve(np.pad(speed, 6, "edge"), np.ones(13) / 13, "valid") / max(speed.max(), 1e-6)
    age = (s.f - f) / max(back_, 1e-6)                                              # 0 が今、1 がいちばん古い
    w = .34 * r * size * (.45 + .55 * speed) * np.interp(age, [0, .12, .5, 1], [.12, .8, 1., .55])
    d = np.gradient(Q, axis=0)
    d /= np.linalg.norm(d, axis=1, keepdims=True) + 1e-9
    nrm = np.stack([-d[:, 1], d[:, 0]], 1)
    g = np.random.default_rng(q.get("seed", 0) + 11)
    under = 1 - person
    def lay(ids, L, z):
        for part, clip in ((depth, under), (~depth, None)):
            k = np.flatnonzero(ids & part)
            for run in np.split(k, np.flatnonzero(np.diff(k) > 1) + 1):
                if len(run) > 2: p.fill(ribbon(L[run], z[run]), color, a, clip)
    lay(age < .5, Q, w * np.interp(age, [0, .2, .5], [1, .85, 0]))                  # 墨の乗った、つながった線
    lanes = 22
    for j in range(lanes):                                                          # 毛の束。古い所ほど割れて、先に行くほど途切れる
        v = (j + .5) / lanes * 2 - 1
        end = g.uniform(.45, 1.02) - .18 * abs(v)
        off = v * .96 + .04 * np.sin(age * g.uniform(5, 14) + g.uniform(0, 6))
        z = 1.35 * w / lanes * g.uniform(.6, 1.3) * np.clip((end - age) / .35, 0, 1)
        dry = np.sin(age * g.uniform(24, 60) + g.uniform(0, 6)) > 1.7 - 1.1 * age / max(end, .1)
        lay((age < end) & ~dry, Q + nrm * (off * w)[:, None], np.maximum(z, .3))
    if q.get("color2"):
        color = q["color2"]
        lay(age < .6, Q, w * .16 * np.interp(age, [0, .3, .6], [.6, 1, 0]))


def heading(s, q, at="body"):
    """流れの向き（画面の度）。書いていなければ、追う場所が動いている向き"""
    if "angle" in q: return math.radians(q["angle"])
    at = q.get("at", at)
    if isinstance(at, str) and s.P.A and np.ndim(s.P.A.get(at)) == 2:
        A = s.P.A[at]
        i, j = max(s.f - 2, s.c.start), min(s.f + 2, s.c.start + s.c.n - 1)
        # カメラが付いて行くときも、世界の中で進んだ向きを使う
        d = s.px(A[j]) - s.px(A[i])
        if np.linalg.norm(d) > 5 * s.k: return math.atan2(d[1], d[0])
    return 0.


def speed_lines(q, u, size, k, th):
    """流線の並び。(始まり, 終わり, 半分の太さ, 暗い色か, 濃さ)。窓（play_fx）と同じ物を使う"""
    d, nrm = np.array([math.cos(th), math.sin(th)]), np.array([-math.sin(th), math.cos(th)])
    R, c = math.hypot(*size), np.asarray(size) / 2
    g = np.random.default_rng(q.get("seed", 0) + 3)
    for j in range(int(q.get("count", 70))):
        lane, long, w = g.uniform(-.55, .55) * R, g.uniform(.18, .75) * R, g.gamma(1.6, 1.) * 1.35 * k * q.get("size", 1.)
        x = (g.uniform() - u * g.uniform(3.2, 5.)) % 1 * 1.9 - .95
        o = c + nrm * lane + d * x * R
        yield o - d * .5 * long, o + d * .5 * long, w, j % 6 == 0, g.uniform(.45, .95)


def speed(s, p, q, u, life, a):
    """背景を流れる線。進む向きと反対へ流れる"""
    clip = s.region(q.get("scope", "background"))
    color, dark = q.get("color", KINDS["speed"][3]), q.get("color2", INK)
    for A, B, w, deep, b in speed_lines(q, u, (p.w, p.h), s.k, heading(s, q)):
        p.fill(ribbon((A + B) / 2 + (B - A) * np.linspace(-.5, .5, 12)[:, None], w * taper(12, .6, .25)), dark if deep else color, a * b, clip)


def puff(s, p, q, u, life, a):
    """足もとの土煙。輪郭のある、もくもくした塊がふくらんで消える"""
    X = s.anchor(q.get("at", "feet"))
    f0 = int(max(s.c.start, round(s.f - u * s.P.fps)))
    X = s.anchor(q.get("at", "feet"), f0) if isinstance(q.get("at", "feet"), str) else X       # 出た所に残る
    c, r = s.px(X), s.head()[1]
    th = heading(s, q) if ("angle" in q) else None
    g = np.random.default_rng(q.get("seed", 0) + 8)
    n, size, v = int(q.get("count", 8)), 1.9 * q.get("size", 1.), u / life
    color, clip = q.get("color", KINDS["puff"][3]), None
    from .manga import Pen
    pen = Pen(p, [0, 0], 1., alpha=a, halo=False)
    for k in range(n):
        side = -math.cos(th) if th is not None else (-1 if k % 2 else 1)
        lag = g.uniform(0, .25)
        w = np.clip((v - lag) / (1 - lag), 0, 1)
        if w <= 0: continue
        out = 1 - (1 - w) ** 2.2
        at = c + np.array([side * (.35 + 1.5 * out * g.uniform(.6, 1.1)) + g.uniform(-.2, .2), .28 - out * g.uniform(.15, .6)]) * r * size
        z = r * size * g.uniform(.32, .55) * (.45 + .75 * out) * (1 - ss(.65, 1, w))
        if z < 1.5: continue
        q_ = Pen(p, at, z, g.uniform(-.3, .3), 1., clip, False, pen.ops)
        q_.shape(cloud(int(g.integers(1e6)), 7, 1., .82), color, .09, "#6d5a4e")
        q_.line([[-.35, .22], [-.1, .38], [.2, .3]], .07, "#d8c5ad", low=.1)
    pen.done()


# ---- 衝撃 ----
def _center(s, q, name): return s.px(s.anchor(q.get("at", KINDS[name][4]))) + np.asarray(q.get("offset", (0, 0)), float) * s.size[1]


def focus_lines(q, turn, h, k_):
    """集中線の並び。(向き, 内側の端までの距離, 太さ)。turn: 描き直した回数"""
    g = np.random.default_rng(q.get("seed", 0) + 100 * turn)
    n, size = int(q.get("count", 90)), q.get("size", 1.)
    a0 = np.sort(g.uniform(0, 2 * np.pi, n))
    bunch = .5 + .5 * np.sin(a0 * 5 + g.uniform(0, 6)) * np.sin(a0 * 3 + g.uniform(0, 6))
    for t, b in zip(a0, bunch):
        r0 = (.30 + .20 * g.uniform() + .1 * (1 - b)) * h * size * [1.25, 1.][abs(math.sin(t)) > .7]
        yield np.array([math.cos(t), math.sin(t)]), r0, (g.gamma(1.4, 1.) * (.9 + 2.6 * b) + .5) * 1.5 * k_ * size


def focus(s, p, q, u, life, a):
    """筆で描いた集中線。太い線の束と細い線を混ぜ、真ん中を不ぞろいに空ける"""
    c, R = _center(s, q, "focus"), math.hypot(p.w, p.h)
    clip = s.region(q.get("scope", "background"))
    color = q.get("color", KINDS["focus"][3])
    v = np.linspace(0, 1, 14)
    for d, r0, w in focus_lines(q, int(u * s.P.fps / q.get("step", 2)), p.h, s.k):                # 2コマごとに描き直す
        p.fill(ribbon(c + d * (r0 + (R - r0) * v)[:, None], w * (v ** .75) * 3.2 + .15), color, a, clip)


def burst_shape(q, turn, h, k_):
    """ベタフラッシュの形 → (白い星形の点, 線の並び (始まり, 終わり, 太さ))。中心からの位置"""
    g = np.random.default_rng(q.get("seed", 0) + 100 * turn)
    n, size = int(q.get("count", 64)), q.get("size", 1.)
    t = (np.arange(n * 2) + g.uniform(-.32, .32, n * 2)) * np.pi / n
    r = np.where(np.arange(n * 2) % 2, g.uniform(.38, .46, n * 2), g.uniform(.56, 1.25, n * 2) * (1 + .4 * (g.uniform(size=n * 2) > .86))) * h * size
    star_, lines = np.stack([np.cos(t) * r * 1.18, np.sin(t) * r], 1), []
    for k in range(n):                                                              # 白い線を外へ散らす
        b, r0 = g.uniform(0, 2 * np.pi), g.uniform(.6, 1.) * h * size
        d = np.array([math.cos(b) * 1.18, math.sin(b)])
        long = g.uniform(.2, .6) * h
        lines.append((d, r0, long, g.uniform(.6, 2.) * k_))
    return star_, lines


def burst(s, p, q, u, life, a):
    """ベタフラッシュ。真ん中を白く残して、まわりをインクで塗りつぶす"""
    c = _center(s, q, "burst")
    clip = s.region(q.get("scope", "background"))
    p.lay((slice(None), slice(None)), np.ones((p.h, p.w), np.float32), q.get("color", KINDS["burst"][3]), a, clip)
    star_, lines = burst_shape(q, int(u * s.P.fps / q.get("step", 2)), p.h, s.k)
    p.fill([c + star_], q.get("color2", WHITE), a, clip)
    v = np.linspace(0, 1, 8)
    for d, r0, long, w in lines: p.fill(ribbon(c + d * (r0 + long * v)[:, None], w * taper(8, .4, .6)), q.get("color2", WHITE), a, clip)


def ring(s, p, q, u, life, a):
    """広がる輪。輪の所で絵がゆがみ、かすれた筆の輪が残る"""
    c, v = _center(s, q, "ring"), np.clip(u / life, 0, 1)
    size = q.get("size", 1.)
    r = (1 - (1 - v) ** 2.6) * .62 * s.size[1] * size + 4 * s.k
    fade = a * (1 - v) ** .8
    if s.img is not None:                                                         # 窓では絵を読み戻さないので、ゆがみは付けない
        y, x = np.mgrid[0:p.h, 0:p.w].astype(np.float32)
        dx, dy = x - c[0], y - c[1]
        d = np.sqrt(dx * dx + dy * dy) + 1e-3
        band = np.exp(-((d - r) / (.055 * s.size[1] * size)) ** 2) * fade * 16 * s.k
        p.warp(x - dx / d * band, y - dy / d * band)
    g = np.random.default_rng(q.get("seed", 0) + 21)
    color = q.get("color", KINDS["ring"][3])
    for k in range(5):
        t0, long = g.uniform(0, 2 * np.pi), g.uniform(1.6, 4.4)
        t = np.linspace(t0, t0 + long, 60)
        rr = r * (1 + g.uniform(-.06, .05)) + 2 * s.k * np.sin(t * 3 + k)
        w = (1.2 + 5.5 * (1 - v)) * g.uniform(.35, 1.) * s.k * size * taper(60, .35, .55)
        L = c + np.stack([np.cos(t) * rr, np.sin(t) * rr], 1)
        p.fill(ribbon(L, w + 1.1 * s.k), INK, fade * .55)
        p.fill(ribbon(L, w), color, min(1., fade * 1.3))


def crack(s, p, q, u, life, a):
    """ガラスのような亀裂。枝分かれした折れ線と、浮いた破片"""
    c, size = _center(s, q, "crack"), q.get("size", 1.)
    g = np.random.default_rng(q.get("seed", 0) + 31)
    grow = 1 - (1 - np.clip(u / .1, 0, 1)) ** 2
    fade = a * (1 - ss(.6, 1., u / life))
    n, R = int(q.get("count", 13)), .55 * s.size[1] * size
    arms = []
    for k in range(n):
        base, r, P = (k + g.uniform(-.3, .3)) * 2 * np.pi / n, 0., [c]
        t = base
        far = R * g.uniform(.5, 1.)
        while r < far * grow:
            r += far * (.05 + .3 * r / far + .04 * g.uniform())                    # 中心ほど細かく割れる
            t = base + (t - base) * .5 + g.uniform(-.13, .13)                       # 元の向きから離れすぎない
            P.append(c + np.array([math.cos(t), math.sin(t)]) * min(r, far * grow))
        arms.append(np.array(P))
    light, dark = q.get("color", KINDS["crack"][3]), q.get("color2", INK)
    for k, P in enumerate(arms):                                                    # 腕の間の破片を、少し明るく・暗く
        Q = arms[(k + 1) % n]
        for i in range(0, min(len(P), len(Q)) - 1, 2):
            p.fill([[P[i], P[i + 1], Q[i + 1], Q[i]]], light if (i // 2 + k) % 2 else dark, fade * .16)
    def line(P, w):
        z = w * np.linspace(1, .12, len(P))
        p.fill(ribbon(P + [1.3 * s.k, 1.6 * s.k], z + .6 * s.k), dark, fade * .75)
        p.fill(ribbon(P, z), light, fade)
    for k, P in enumerate(arms):
        line(P, 2.6 * s.k * size)
        Q = arms[(k + 1) % n]
        for i in range(1, min(len(P), len(Q))):                                     # 横につなぐ割れ
            if g.uniform() < .8 - .07 * i:
                m = (P[i] + Q[i]) / 2 + (c - (P[i] + Q[i]) / 2) * g.uniform(.05, .16)
                line(np.array([P[i], m, Q[i]]), 1.2 * s.k * size)


def cross(s, p, q, u, life, a):
    """十字に伸びる光。縦横の長い光と、短い斜めの光"""
    c, size, v = _center(s, q, "cross"), q.get("size", 1.), np.clip(u / life, 0, 1)
    b = a * math.sin(math.pi * min(1, .15 + v * .85)) ** .7
    color, R = q.get("color", KINDS["cross"][3]), .62 * s.size[1] * size * (.55 + .6 * v)
    tilt = math.radians(q.get("angle", 12))
    parts = []
    for k, (m, w) in enumerate(((1., .018), (.6, .016), (.26, .009), (.26, .009))):
        t = tilt + [0, np.pi / 2, np.pi / 4, -np.pi / 4][k]
        d, nrm = np.array([math.cos(t), math.sin(t)]), np.array([-math.sin(t), math.cos(t)])
        L = R * m
        parts.append(np.array([c + d * L, c + nrm * s.size[1] * w * size * (1 - .6 * v), c - d * L, c - nrm * s.size[1] * w * size * (1 - .6 * v)]))
    body = [circle(c, .034 * s.size[1] * size * (1 - .5 * v), 40)]
    p.glow(parts + body, color, 24 * s.k * size, .75 * b)
    p.glow(parts + body, color, 6 * s.k * size, .8 * b)
    p.fill(parts + body, WHITE, min(1., b * 1.1))


def bolt(s, p, q, u, life, a):
    """枝分かれする稲光。2コマごとに形が変わる"""
    c, size = _center(s, q, "bolt"), q.get("size", 1.)
    g = np.random.default_rng(q.get("seed", 0) + 41 + int(u * s.P.fps / q.get("step", 2)))
    color, n = q.get("color", KINDS["bolt"][3]), int(q.get("count", 5))
    def zig(A, B, rough):
        P = np.array([A, B])
        while len(P) < 24:
            m = (P[:-1] + P[1:]) / 2
            d = np.diff(P, axis=0)
            m += np.stack([-d[:, 1], d[:, 0]], 1) * g.uniform(-rough, rough, len(m))[:, None]
            P = np.insert(P, np.arange(1, len(P)), m, axis=0)
        return P
    lines = []
    for k in range(n):
        t = math.radians(q["angle"]) + g.uniform(-.5, .5) if "angle" in q else k * 2 * np.pi / n + g.uniform(-.4, .4)
        B = c + np.array([math.cos(t), math.sin(t)]) * s.size[1] * g.uniform(.25, .5) * size
        P = zig(c, B, .24)
        lines.append((P, 2.6 * g.uniform(.7, 1.2)))
        for _ in range(2):
            i = int(g.integers(len(P) // 4, len(P) - 3))
            e = t + g.choice([-1, 1]) * g.uniform(.4, .9)
            lines.append((zig(P[i], P[i] + np.array([math.cos(e), math.sin(e)]) * s.size[1] * g.uniform(.07, .16) * size, .26), 1.2))
    z = [r for P, w in lines for r in ribbon(P, w * s.k * size * np.linspace(1, .1, len(P)))]
    b = a * (1 if int(u * s.P.fps) % 4 else .7)
    p.glow(z, color, 13 * s.k, 1.9 * b)
    p.glow(z, color, 4 * s.k, 1.6 * b)
    p.fill(z, WHITE, b)


def ink_noise(g, x, n, octaves=3):
    """0〜1 のなめらかなゆらぎ。x: 0〜1 で一周してつながる位置"""
    v, w = 0., 0.
    for k in range(octaves):
        m = n * 2 ** k
        t = g.uniform(0, 1, m)
        y = x * m
        i = np.floor(y).astype(np.int32)
        f = y - i
        v, w = v + (t[i % m] * (1 - f) + t[(i + 1) % m] * f) * .6 ** k, w + .6 ** k
    return v / w


FRAMES = ("flash", "night", "night", "day")


def impact(s, p, q, u, life, a):
    """インパクトフレーム。当たった瞬間の絵そのものを、強い2色の原画に描き替える。
    人物・技・背景をそれぞれ別の決まりで2色に分けて描き直す。覆いを重ねるのではない。
    frames に1コマずつの並びを書く。既定は 真っ白1 → 黒地の絵2 → 白地の絵1。同じ物が続く間は同じ絵で止まる"""
    import cv2
    order = q.get("frames", FRAMES)
    now = min(int(u * 24 + 1e-6), len(order) - 1)
    kind, turn = order[now], sum(a != b for a, b in zip(order[:now], order[1:now + 1]))
    if kind in ("flash", "void"):
        p.a += ((rgb(q.get("color2", WHITE)) if kind == "flash" else rgb(q.get("color", KINDS["impact"][3]))) - p.a) * min(a, 1.)
        return
    g = np.random.default_rng(q.get("seed", 0) + 71 + 100 * turn)
    c, h, size = _center(s, q, "impact"), p.h, q.get("size", 1.)
    night = kind == "night"
    m = (s.person() if getattr(s.stage, "base", None) is not None else np.zeros((p.h, p.w))).astype(np.float32)
    blur = lambda A, w: cv2.GaussianBlur(A, (0, 0), w * s.k)
    src = np.asarray(p.a if s.img is None else s.img, np.float32)                      # 先に重ねた光や線ではなく、描く前の絵から起こす
    v = _light(src).astype(np.float32)
    y, x = np.mgrid[0:p.h, 0:p.w].astype(np.float32)
    dx, dy = (x - c[0]) / h, (y - c[1]) / h
    r, t = np.hypot(dx, dy) / size, np.arctan2(dy, dx) / (2 * np.pi) + .5
    soft = lambda e, w: np.clip(e * w + .5, 0, 1)

    # 背景：当たりから走る光。長さのまちまちな鋭い筋の束で、先へ細る。床の目地や木の形は線で残し、場所が読めるようにする
    reach = .16 + .30 * ink_noise(g, t, 9, 2) ** 1.5 + .85 * ink_noise(g, t, 37, 2) ** 4 + 1.25 * ink_noise(g, t, 260, 1) ** 9
    lit = (reach - r) / (.006 + .025 * r)
    streak = (ink_noise(g, t, 420, 1) - .93) * 30 - np.clip((.42 - r) * 40, 0, 9)      # 遠くだけを走る細い流線
    lit = np.maximum(lit, streak)
    # 技：場面より明るく光っている所は、そのまま光の形にする
    top, low = src.max(2) / 255, src.min(2) / 255
    hot = np.clip((top - .90) * 12, 0, 1) * np.clip((top - low - .10) * 6, 0, 1) * np.clip((.8 - r) * 4, 0, 1) * (1 - m)
    lit = np.maximum(lit, (blur(hot.astype(np.float32), 3.) - .5) * 40)
    back = soft(lit.astype(np.float32), 1.)
    scene = np.clip((np.abs(blur(v, 1.1) - blur(v, 3.4)) - .016) * 40, 0, 1) * np.clip((r - .25) * 3, 0, 1)

    # 人物：当たりに向いた側が光り、反対側がベタになる。中の線（目鼻・服の縁）は残す
    inside = m > .5
    person = np.zeros_like(v)
    if inside.any():
        big = max(float(np.sqrt(inside.sum())) / 190 / s.k, .5)                          # 人物の写る大きさ。寄りほど大きくならす
        n = blur(m, 1e-3 + 2.6 * big) + 1e-3
        flat = blur(v * m, 2.6 * big) / n
        lo, hi = np.percentile(flat[inside], [8, 92])
        flat = np.clip((flat - lo) / max(hi - lo, .05), 0, 1)
        thick = blur(m, 9 * big)
        gx, gy = cv2.Sobel(thick, cv2.CV_32F, 1, 0), cv2.Sobel(thick, cv2.CV_32F, 0, 1)      # 縁ほど内を向く
        turned = -(gx * dx + gy * dy) / (np.hypot(dx, dy) + 1e-4)                    # 当たりを向いた縁で負
        turned = np.clip(turned / max(np.percentile(np.abs(turned[inside]), 90), 1e-4), -1, 1)
        skin = blur(np.asarray(s.cut()[1], np.float32), 1.2 * big)
        shade = flat * .62 - turned * .38 + (.55 * skin if night else 0.)            # 黒地では、顔と手足を光の側へ寄せて読めるようにする
        level = lambda k: soft((shade - np.percentile(shade[inside], k)).astype(np.float32), 60 / big ** .5)
        line = np.clip((blur(v, 2.6 * big) - blur(v, .7) - .034) * 34, 0, 1)            # 暗い線
        edge = cv2.distanceTransform(inside.astype(np.uint8), cv2.DIST_L2, 5)
        if night: person = np.maximum(np.abs(level(50) - line), np.clip(1.6 * s.k - edge + .5, 0, 1))      # 黒地。光る所は黒い線、ベタの所は白い線で描く。外側の縁も細く抜く
        else: person = np.maximum(level(87), .9 * line * np.clip(edge / (3 * s.k), 0, 1))               # 白地。人物は影になり、光る縁と中の線だけが抜ける
    ground = np.maximum(back, scene * .9) if night else 1 - np.maximum(back, scene * .8)
    # 人物のまわりを地の色で縁取り、光の筋と重なっても形が読めるようにする
    d = cv2.distanceTransform((~inside).astype(np.uint8), cv2.DIST_L2, 5) if inside.any() else np.full_like(v, 1e6)
    moat = np.clip(3.2 * s.k - d + .5, 0, 1)
    ground = ground * (1 - moat) + (0. if night else 1.) * moat
    k = (ground * (1 - m) + person * m)[..., None].astype(np.float32)
    dark, light = rgb(q.get("color", KINDS["impact"][3])), rgb(q.get("color2", WHITE))
    out = dark + (light - dark) * k
    if "keep" in q:                                                                   # 光っている所だけは、技の色を残す
        _, piece = cv2.connectedComponents((blur(hot.astype(np.float32), 4.) > .30).astype(np.uint8))
        near = np.unique(piece[r < .16])
        on = np.isin(piece, near[near > 0]).astype(np.uint8)                          # 当たりにかかる光のかたまりだけ。床の照り返しは2色のまま
        d = cv2.distanceTransform(on, cv2.DIST_L2, 5)
        out = out + (rgb(q["keep"]) - out) * np.clip(d, 0, 1)[..., None]
        if night: out = out + (light - out) * np.clip((d - 9 * s.k) * .7, 0, 1)[..., None]      # 黒地では芯を白く残し、技の色は太い縁になる
    p.a += (out - p.a) * min(a, 1.)


def _bands(mask, k):
    """形の縁からの距離（画素）。内が正"""
    import cv2
    hard = (mask > .06).astype(np.uint8)                                              # 細い腕の先を途切れさせない
    inn, out = cv2.distanceTransform(hard, cv2.DIST_L2, 5), cv2.distanceTransform(1 - hard, cv2.DIST_L2, 5)
    return cv2.GaussianBlur(np.where(hard > 0, inn - .5, .5 - out).astype(np.float32), (0, 0), .7 * k)


def spike(arms, angle, n=48, bend=.42):
    """付け根が内へえぐれた、長い腕を持つ光の形。arms: 腕の長さの並び（隣どうしは等しい角度で並ぶ）。中心からの位置"""
    m, out = len(arms), []
    for i in range(m):
        a, b = angle + 2 * np.pi * i / m, angle + 2 * np.pi * (i + 1) / m
        A, B = np.array([math.cos(a), math.sin(a)]) * arms[i], np.array([math.cos(b), math.sin(b)]) * arms[(i + 1) % m]
        t = np.linspace(0, 1, n, endpoint=False)[:, None]
        w0, w1 = np.clip(1 - t ** bend, 0, 1) ** (1 / bend), np.clip(1 - (1 - t) ** bend, 0, 1) ** (1 / bend)      # 超楕円。bend が小さいほど腕が細い
        out.append(A * w0 + B * w1)
    return np.concatenate(out)


def _cross(p, k, c, L, turn, bend, disc, colors, a, left=1., hoop=None, rim_=0., flip=None):
    """付け根のえぐれた十字の光を1つ塗る。L: 腕の長さ [横, 縦]、left: 縁取りの太さの割合、hoop: 一緒に縁取る輪（縁からの画素）、flip: 反転の (地の色, 形の色, 白くする濃さ)"""
    main, second, pale = colors
    white, px, every = rgb(WHITE), p.h / 720, (slice(None), slice(None))
    tint = lambda col, w: white + (col - white) * w
    M, o = np.zeros((p.h, p.w), np.float32), p.mask([c + spike(np.array([L[0], L[1], L[0], L[1]]), turn, bend=bend), circle(c, max(disc, .01), 48)])
    if o is not None: M[o[0]] = o[1]
    d = _bands(M, k)
    y, x = np.mgrid[0:p.h, 0:p.w].astype(np.float32)
    co, si = math.cos(turn), math.sin(turn)
    along = np.hypot(((x - c[0]) * co + (y - c[1]) * si) / L[0], ((y - c[1]) * co - (x - c[0]) * si) / L[1])      # 中心で0、腕の先で1
    thin = np.clip(1.05 - along, .06, 1) * left                                       # 縁取りも腕の先で細くとがる
    ringed = hoop is not None and rim_ > .02
    def band(off):
        """縁から off 画素だけ外（負は内）までの濃さ"""
        A = np.clip(d + off * px * thin + .5, 0, 1)
        return np.maximum(A, np.clip(hoop + off * px * .7 * rim_ + .5, 0, 1)) if ringed else A
    if flip:
        ground, deep, wash = flip
        p.a += (ground - p.a) * (wash * a)[..., None]
        for off, col in ((15, pale), (6, tint(main, .55)), (0, deep)): p.lay(every, band(off), col, a)
        return
    far = np.clip(-(np.maximum(d, hoop) if ringed else d), 0, None)                   # 外から、にじみ・水色の縁・主色・淡い色・白い芯
    p.lay(every, np.exp(-far / (34 * px * thin)).astype(np.float32), tint(main, .8), .75 * a * left, None, "add")
    for off, col in ((13, pale), (7, main), (0, tint(second, .55)), (-9, tint(second, .22)), (-17, white)): p.lay(every, band(off), col, a)


def _ghosts(p, c, size, colors, a, turn=0.):
    """レンズの写り込み。光から画面の中心を通る線の上に、平たい輪と多角形が並ぶ"""
    main, second, pale = colors
    h, w = p.h, np.array([p.w, p.h]) / 2 - c
    if a < .02 or np.linalg.norm(w) < .05 * h: return
    tint = lambda col, k: rgb(WHITE) + (col - rgb(WHITE)) * k
    for t, r, sides, col in ((.45, .030, 6, second), (.95, .055, 40, main), (1.5, .040, 6, pale), (2.1, .085, 40, second)):
        C = circle(c + w * t, h * r * size, sides)
        p.fill([C], tint(col, .7), .16 * a, None, "add")
        p.fill(ribbon(np.concatenate([C, C[:2]]), np.full(len(C) + 2, 2.4 * h / 720)), tint(col, .6), .7 * a)


def _charge(s, p, q, f, F, c, size, colors, a):
    """技の前に出す金田光り。1点がきらめく → 輪と光の粒が吸い込まれ、重ねた十字がゆっくり回りながらふくらむ → 中心へ収束 → 横へ細く抜けて、技へ渡す。
    長さの8割の所で技が放たれ、残りの2割は光がなごって薄れる"""
    main, second, pale = colors
    h, px, T = p.h, p.h / 720, max(F * .8, 1.)
    z, tail = min((f + 1) / T, 1.), float(np.clip((f + 1 - T) / max(F - T, 1.), 0, 1))      # 溜めの進み具合と、放たれたあとの進み具合
    tint = lambda col, k: rgb(WHITE) + (col - rgb(WHITE)) * k
    at = lambda T, V: float(np.interp(z, T, V))
    g = np.random.default_rng(q.get("seed", 0) + 83)
    y, x = np.mgrid[0:h, 0:p.w].astype(np.float32)
    r = np.hypot(x - c[0], y - c[1]) / h
    glow = at([0, .12, .72, .88, 1], [.25, .5, 1., .8, .55]) * (1 + 1.1 * tail)
    shade = at([0, .25, .80, 1], [0., .30, .52, .34]) * (1 - tail) ** 1.5              # まわりを沈めて、光を強く見せる
    dim = (1 - tail) ** 1.6                                                          # 余韻は広がりながら薄れる
    p.a *= 1 - (shade * a * np.clip(r / .55 / size, .15, 1))[..., None]
    p.a += (tint(main, .85) * (min(glow, 1.) * dim * .55 * np.exp(-(r / (.34 * size * glow)) ** 1.3) * a)[..., None]).astype(np.float32)
    # 吸い込まれる輪。外から内へ、だんだん速く
    for i in range(3):
        v = (z - .10 - .19 * i) / .42
        if not 0 < v < 1: continue
        R, w = h * size * (.62 * (1 - v ** 1.7) + .03), (1.2 + 5 * v) * px
        m = np.clip(w / 2 - np.abs(r * h - R) + .5, 0, 1) * min(1, v * 4) * a
        p.lay((slice(None), slice(None)), np.exp(-np.abs(r * h - R) / (9 * px)).astype(np.float32), tint(main, .8), .45 * min(1, v * 3) * a, None, "add")
        p.lay((slice(None), slice(None)), m.astype(np.float32), tint(second if i % 2 else main, .35), 1.)
    # 吸い込まれる光の粒。中心へ向いた細い楔
    for i in range(int(q.get("count", 26))):
        t, t0, far, wide = g.uniform(0, 2 * np.pi), g.uniform(.02, .60), g.uniform(.35, .95), g.uniform(.6, 1.6)
        v = (z - t0) / .26
        if not 0 < v < 1: continue
        d = np.array([math.cos(t), math.sin(t)])
        a0 = h * size * far * (1 - v ** 1.8) + h * .02 * size
        a1 = a0 + h * size * .16 * math.sin(math.pi * min(v * 1.1, 1)) + 2 * px
        k = np.linspace(0, 1, 10)
        p.fill(ribbon(c + d * (a0 + (a1 - a0) * k)[:, None], 4.2 * px * wide * taper(10, .25, .7)), tint((main, second, pale)[i % 3], .55), .95 * a)
    # 重ねた十字。奥ほど大きく細く、交互に逆へ、ゆっくり回る
    n, spin = int(q.get("layers", 2)), math.radians(q.get("spin", 24.)) * f / s.P.fps
    beat = 1 + .05 * math.sin(f * 1.9)                                                 # わずかなまたたき
    base = math.radians(q.get("angle", 8))
    full = at([0, .07, .16, .74, .90, 1], [.10, .62, .46, 1.02, .16, .05]) * beat * size
    for i in reversed(range(n if tail == 0 else 0)):
        turn = base + (spin if i % 2 == 0 else -spin * .7) + i * math.pi / 4 * (1 if n < 4 else .75)
        k = (1., .95, 1.35, .6)[i] * h * full
        wide = (.50, .46, .40, .44)[i]
        L = np.array([.80, .62]) * k if i == 0 else np.array([.66, .66]) * k
        _cross(p, s.k, c, L, turn, wide, h * .055 * full if i == 0 else 0., (main, second, pale) if i % 2 == 0 else (second, main, pale), a, at([0, .1, .8, 1], [.5, .85, 1., .35]) * (1. if i == 0 else .62))
    if z > .84:                                                                        # 収束したあと、横へ細く抜ける光。ここで技へ渡す
        v = (z - .84) / .16
        k = np.linspace(-1, 1, 40)
        P = c + np.outer(k * h * size * (.35 + 1.5 * v), [math.cos(base * .3), math.sin(base * .3)])
        P = P + (P - c) * .35 * tail
        a = a * dim
        w = 9 * px * size * (1 - .55 * v) * (1 - .7 * tail) * (1 - np.abs(k)) ** .8
        p.glow(ribbon(P, w), tint(main, .8), (10 + 14 * tail) * px, 1.1 * a)
        p.fill(ribbon(P, w + 3 * px * (1 - np.abs(k))), tint(main, .7), a)
        p.fill(ribbon(P, w * .6), WHITE, a)
        p.fill([circle(c, h * .020 * size * (1.4 - .6 * v), 40)], WHITE, a)
    _ghosts(p, c, size, colors, a * at([0, .15, .75, .9], [0., .5, 1., 0.]))


def _flash(s, p, q, i, c, size, colors, a):
    """撃つ瞬間の金田光り。24コマ/秒の10コマで終わる。
    0・1 小さな十字と輪 → 2・3 場面が真っ黒に落ち、白い光が画面を端まで貫く → 4 技が放たれる（toward があれば3本の光線） → 5〜9 平たい輪と十字が、またたいて消える"""
    main, second, pale = colors
    h, px, white = p.h, p.h / 720, rgb(WHITE)
    base = math.radians(q.get("angle", 8))
    turn = base + math.radians(q.get("spin", 0.)) * i / 24
    tint = lambda col, k: white + (col - white) * k
    n = int(q.get("layers", 1))
    side = lambda ang: np.array([math.cos(ang), math.sin(ang)])
    def through(ang, wide, col, k, long=2.4):
        """中心を通って画面の端まで貫く、先の細い光の帯"""
        t = np.linspace(-1, 1, 60)
        return p.fill(ribbon(c + np.outer(t * h * long, side(ang)), h * wide * size * (.10 + .90 * (1 - np.abs(t)) ** 1.6)), col, k)
    def burst(r, jag, seed, col, k):
        """縁がとげとげした光の玉"""
        g, m = np.random.default_rng(q.get("seed", 0) + seed), 44
        R = np.where(np.arange(2 * m) % 2 == 0, 1., 1 + jag * g.uniform(.35, 1.3, 2 * m))
        t = np.arange(2 * m) * np.pi / m + turn
        P = c + h * r * size * R[:, None] * np.stack([np.cos(t), np.sin(t)], 1)
        if k > 0: p.fill([P], col, k)
        return P
    if i < 2:                                                                         # 小さな光。2コマ目で少し伸びる
        L = h * size * (.13, .20)[i]
        _cross(p, s.k, c, np.array([1., .8]) * L, turn, .5, L * .16, colors, a, .5)
        if i: p.fill(ribbon(circle(c, L * .62, 60), np.full(60, 3.2 * px)), tint(main, .45), a)
        return
    if i < 4:                                                                         # まわりを真っ黒に落とし、光だけを残す
        p.a *= 1 - .97 * a
        big = (1., 1.12)[i - 2]
        p.glow(burst(.20 * big, .55, 5, white, 0), tint(main, .9), 46 * px * size, 1.2 * a)
        for ang, w in ((turn, .085), (turn + math.pi / 2, .060)):
            through(ang, w * 1.9 * big, main, a); through(ang, w * 1.25 * big, tint(main, .4), a)
        for j in range(1, n): through(turn + j * math.pi / 4 * (1 if n < 4 else .75), .045 * big, tint(second, .8), a)
        burst(.225 * big, .62, 5, main, a); burst(.205 * big, .58, 5, tint(main, .35), a)
        for ang, w in ((turn, .085), (turn + math.pi / 2, .060)): through(ang, w * .72 * big, white, a)
        burst(.17 * big, .55, 5, white, a)
        if i == 3 and q.get("invert"): p.a += (rgb(WHITE) - p.a * (rgb(WHITE) - rgb(q.get("color", KINDS["kanada"][3])) * .25) / 255 - p.a) * a      # 白地に、濃い色の光
        return
    if i < 6 and "toward" in q:                                                       # 放たれた直後の3本の光線。根元が細く、先ほど太い
        way = s.px(np.asarray(q["toward"], float)) - c
        R, ang = max(np.hypot(*way), .15 * h), math.atan2(way[1], way[0])
        for off, far, w in ((-.17, .95, .030), (.01, 1.20, .052), (.15, .86, .024)):
            t = np.linspace(0, 1, 24)
            k = (1., .6)[i - 4]
            line = c + np.outer(t * R * far, side(ang + off * k))
            W = h * size * w * k * (.12 + .88 * t) * np.clip((1 - t) * 14, 0, 1) * 2
            p.fill(ribbon(line, W + 7 * px * k), main, a); p.fill(ribbon(line, W), tint(main, .30), a); p.fill(ribbon(line, W * .5), white, a)
    if i == 4:                                                                        # 場面が戻り、光はまだいちばん大きい
        L = np.array([1.5, .95]) * h * size
        for j in reversed(range(1, n)): _cross(p, s.k, c, L[1] * np.array([.8, .8]), turn + j * math.pi / 4, .44, 0., (second, main, pale), a, .7)
        _cross(p, s.k, c, L, turn, .50, h * .10 * size, colors, a)
        _ghosts(p, c, size, colors, a)
        return
    k = (1., .30, .85, .45, .16)[min(i - 5, 4)] * a                                      # なごり。1コマ弱まってから戻る、またたき
    big = 1 + .05 * (i - 5)
    for r, off, col in ((.21, (0, 0), main), (.115, (.20, .13), second)):
        o = c + np.array(off) * h * size
        p.fill([circle(o, h * r * size * big, 72)], tint(col, .35), .30 * k, None, "add")
        p.fill(ribbon(circle(o, h * r * size * big, 72), np.full(72, 4 * px)), tint(col, .30), .9 * k)
    _cross(p, s.k, c, np.array([.62, .46]) * h * size * (1 - .13 * (i - 5)), turn, .38, 0., colors, k, .45)
    _ghosts(p, c, size, colors, .8 * k)


def kanada(s, p, q, u, life, a):
    """金田光り。付け根のえぐれた太い十字の光が、向きを変えずに鋭く伸び、明暗が反転し、細くなって消える。
    前ぶれの細い光線 → 十字が一気に伸びて輪が広がる（途中の2コマだけ明暗が反転） → 平たい色の星が散る。
    向きをコマごとに変えると、カクカク回って見えるので、十字も光線も星も向きは最後まで固定する"""
    import cv2
    fps, step = s.P.fps, int(q.get("step", 1))
    F = max(int(round(life * fps)), 1)
    f = int(u * fps + 1e-6) // step * step                                            # step を 2 にすると2コマ打ちになる
    if q.get("phase", "flash") == "flash":
        colors = rgb(q.get("color", KINDS["kanada"][3])), rgb(q.get("color2", "#ff4fc8")), rgb("#ffffff") * .55 + rgb("#7ff4ff") * .45
        return _flash(s, p, q, min(int(u / life * 10 + 1e-6), 9), _center(s, q, "kanada"), q.get("size", 1.), colors, min(a, 1.))
    if q.get("phase") == "charge":
        return _charge(s, p, q, f, F, _center(s, q, "kanada"), q.get("size", 1.), (rgb(q.get("color", KINDS["kanada"][3])), rgb(q.get("color2", "#ff4fc8")), rgb("#ffffff") * .55 + rgb("#7ff4ff") * .45), min(a, 1.))
    c, h, size = _center(s, q, "kanada"), p.h, q.get("size", 1.)
    main, second = rgb(q.get("color", KINDS["kanada"][3])), rgb(q.get("color2", "#ff4fc8"))
    pale = rgb("#ffffff") * .55 + rgb("#7ff4ff") * .45                                # 縁のいちばん外の明るい線
    g = np.random.default_rng(q.get("seed", 0) + 81)
    base = math.radians(q.get("angle", 8)) + math.radians(q.get("spin", 0.)) * f / fps      # spin はなめらかな、ゆっくりした回転
    start = max(1, int(round(F * .12)))                                               # 前ぶれのコマ数
    N = max(4, int(round(F * .64)))                                                   # 太い光のコマ数
    every, a1, px = (slice(None), slice(None)), min(a, 1.), h / 720
    tint = lambda col, k: rgb(WHITE) + (col - rgb(WHITE)) * k
    at = lambda e, T, V: float(np.interp(e, T, V))

    def needles(n, long, wide, near=.02):
        """細い光線。向きと長さの並びは最初から最後まで同じで、長さだけが伸び縮みする"""
        e = np.random.default_rng(q.get("seed", 0) + 950)
        v = np.linspace(0, 1, 24)
        for i in range(n):
            t = base + .3 + 2 * np.pi * (i + e.uniform(-.35, .35)) / n
            d, R = np.array([math.cos(t), math.sin(t)]), h * long * e.uniform(.45, 1.25)
            w = h * wide * e.uniform(.5, 1.3) * (v ** .8 + .04) * np.sqrt(np.clip(1 - v ** 5, 0, 1)) * size      # 外へ太り、先でとがる光
            yield ribbon(c + d * (h * near * size + R * v)[:, None], w), (second if i % 2 else main)

    if f < start:                                                                     # 前ぶれ：小さい芯と、色の付いた細い光線が伸びる
        z = (f + 1) / start
        for poly, col in needles(8, (.45 + .45 * z) * size, .009): p.fill(poly, tint(col, .85), a1 * .9)
        for r, col, k in ((.050, main, .9), (.034, second, .7), (.020, rgb(WHITE), 1.)): p.fill([circle(c, h * r * size * (.55 + .45 * z), 40)], col, min(1., a * k))
        return
    e = f - start                                                                     # 太い光が開いてからのコマ
    if e < N:
        z = e / N
        grow = at(e, [0, 1, 3, .55 * N, N], [.95, 1.45, 1.22, 1.02, .12]) * size         # 一気に伸び、少し戻り、縮む
        flip = 2 <= e < 4                                                              # 明暗の反転は2コマだけ
        y, x = np.mgrid[0:p.h, 0:p.w].astype(np.float32)
        r = np.hypot(x - c[0], y - c[1]) / h
        left, colors = at(z, [0, .6, 1], [1., 1., .22]), (main, second, pale)          # 消えぎわは、縁取りも細くする
        out = h * at(z, [0, .15, .4, 1], [.20, .42, .72, 1.25]) * size                 # なめらかに広がる輪
        wide = h * at(z, [0, .15, .75], [.050, .044, .004]) * size
        hoop, bend = wide / 2 - np.abs(r * h - out - wide / 2), at(z, [0, .15, 1], [.55, .52, .46])
        back = None
        if flip:                                                                      # 反転：まわりが明るく飛び、光の形が深い色で抜ける
            H = cv2.cvtColor((main[None, None] / 255).astype(np.float32), cv2.COLOR_RGB2HSV)[0, 0]
            H = np.float32([[[(H[0] + (-14 if H[0] < 60 else 12)) % 360, .92, .72]]])           # 主の色を濃く。暖色は赤へ、寒色は紫へ寄せて濁りを避ける
            back = tint(second, .22), cv2.cvtColor(H, cv2.COLOR_HSV2RGB)[0, 0] * 255, np.clip(1.0 - .34 * r, .5, .92).astype(np.float32)
        for i in reversed(range(1, int(q.get("layers", 1)))):                          # 奥に重ねる十字。差し色で、45度ずらす
            if not flip: _cross(p, s.k, c, np.array([.80, .80]) * h * grow * (1., .82, 1.1, .7)[i], base * (-1 if "spin" in q else 1) + i * math.pi / 4, bend, 0., (second, main, pale), a1, left * .7)
        _cross(p, s.k, c, np.array([1.35, .74]) * h * grow, base, bend, h * at(z, [0, .15, .45], [.07, .10, .0]) * size, colors, a1, left, hoop, at(z, [0, .4, .75], [1., .8, 0.]), back)
        for poly, col in needles(8, at(z, [0, .2, 1], [.95, 1.5, 1.8]) * size, at(z, [0, .2, .8, 1], [.010, .016, .006, 0.]), at(z, [0, .3, 1], [.02, .05, .9])): p.fill(poly, tint(col, .9 if flip else .6), .85 * a1)
        if not flip: _ghosts(p, c, size, colors, a1 * at(z, [0, .15, .55, .8], [.6, 1., .7, 0.]))
    # 平たい色の星。太い光の途中から外へ跳ね、縮んで消える
    k0 = 2
    if e < k0: return
    n = int(q.get("count", 12))
    for i in range(n):
        t, far, late = base + 2 * np.pi * (i + g.uniform(-.4, .4)) / n, g.uniform(.25, .95), g.uniform(0, .3)
        big, lean, five = g.uniform(.06, .19), g.uniform(-.35, .35), g.uniform() < .35
        col = (main, second, rgb("#ffe94a"), pale)[i % 4]
        z = (e - k0) / max(F - start - k0, 1) * (1 + late) - late
        if not 0 <= z < 1: continue
        o = c + np.array([math.cos(t), math.sin(t)]) * h * size * far * (.30 + .70 * (1 - (1 - z) ** 3))
        r = h * big * size * at(z, [0, .08, .3, 1], [.5, 1.15, .9, 0.])
        if r < 1.5 * px: continue
        L, bend = ([r] * 5, .72) if five else ([r * 1.5, r * .8] * 2, .50)
        P = spike(L, lean, 14, bend)
        p.glow([o + P], tint(col, .8), 7 * s.k, .5 * a1)
        p.fill([o + P], tint(col, .95), a1)
        p.fill([o + P * .55], tint(col, .25), a1)


def rush(s, p, q, u, life, a):
    """放射ぶれ。当たりから外へ、絵が流れるようにぼける。端へ行くほど色もずれる"""
    import cv2
    c, z = _center(s, q, "rush"), a * (1 - np.clip(u / life, 0, 1)) ** 1.6 * q.get("size", 1.)
    if z < .02 or s.img is None: return
    grow = lambda k: np.float32([[k, 0, c[0] * (1 - k)], [0, k, c[1] * (1 - k)]])
    at = lambda A, k: cv2.warpAffine(A, grow(k), (p.w, p.h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    n, out = 6, np.zeros_like(p.a)
    for i in range(n):                                                               # 赤は外、青は内へ寄せて重ねる
        k = 1 + .13 * z * i / (n - 1)
        A = at(p.a, k)
        out[..., 1] += A[..., 1]
        out[..., 0] += at(p.a[..., 0], k + .016 * z)
        out[..., 2] += at(p.a[..., 2], k - .012 * z)
    y, x = np.mgrid[0:p.h, 0:p.w].astype(np.float32)
    w = ss(.05, .42, np.hypot(x - c[0], y - c[1]) / p.h)[..., None].astype(np.float32)      # 当たりの近くはぼかさない
    p.a += (out / n - p.a) * w


# ---- 描き分け ----
def backdrop(s, p, q, u, life, a):
    """人物を残して、背景だけを塗り替える。color2 を書くと上から下への2色"""
    m = 1 - s.person()
    c = rgb(q.get("color", KINDS["backdrop"][3]))
    if "color2" in q: c = c + (rgb(q["color2"]) - c) * np.linspace(0, 1, p.h, dtype=np.float32)[:, None, None]
    p.a += (c - p.a) * (m * a)[..., None]


def silhouette(s, p, q, u, life, a):
    """人物を1色の影にする。背景は color2（既定は白）"""
    m = s.person()[..., None]
    out = rgb(q.get("color2", WHITE)) * (1 - m) + rgb(q.get("color", KINDS["silhouette"][3])) * m
    p.a += (out - p.a) * a


def rim_step(q, r, k):
    """縁の光の、ずらす量（横・縦の画素）と内側のぼけ。r: 頭の半径"""
    t = math.radians(q.get("angle", -40))
    w = max(2.2 * k * q.get("size", 1.) * r / (60 * k), 1.2 * k)
    return -math.cos(t) * w * 2, -math.sin(t) * w * 2, max(w * .5, .4)


def rim(s, p, q, u, life, a):
    """人物の縁の光。angle の側（画面の度、既定は右上）の縁だけが光り、外へにじむ"""
    import cv2
    m = s.person()
    dx, dy, soft = rim_step(q, s.head()[1], s.k)
    M = np.float32([[1, 0, dx], [0, 1, dy]])
    inner = cv2.GaussianBlur(cv2.warpAffine(m, M, (p.w, p.h), borderMode=cv2.BORDER_REPLICATE), (0, 0), soft)
    edge = np.clip(m - inner, 0, 1) * m
    color, all_ = rgb(q.get("color", KINDS["rim"][3])), (slice(None), slice(None))
    p.lay(all_, edge, color, 1.15 * a, None, "add")
    p.lay(all_, cv2.GaussianBlur(edge, (0, 0), 7 * s.k), color, 1.6 * a, None, "add")
    p.lay(all_, cv2.GaussianBlur(edge, (0, 0), 24 * s.k), color, 1.3 * a, None, "add")


WHITE_RGB = np.float32([255, 255, 255])
def _light(a): return (a @ np.array([.3, .59, .11], np.float32)) / 255


def duotone(s, p, q, u, life, a):
    """明るさを2色の刷り物に置き換える。暗い所は color、明るい所は color2、間に中間の1段"""
    v = _light(p.a)
    m = s.region(q.get("scope", "all"))
    lo, hi = np.percentile(v if m is None else v[m > .5] if (m > .5).any() else v, [38, 66])
    dark, light = rgb(q.get("color", KINDS["duotone"][3])), rgb(q.get("color2", "#ffe9dc"))
    e = .02
    k = .5 * ss(lo - e, lo + e, v) + .5 * ss(hi - e, hi + e, v)
    out = dark + (light - dark) * k[..., None]
    w = a if m is None else (m * a)[..., None]
    p.a += (out - p.a) * w


def grade(s, p, q, u, life, a):
    """場面全体を1つの色の世界へ落とす。暗い所は color、中ほどは color2、光は白へ抜ける。
    level は、鮮やかな光に元の色を残す割合。人物には6割だけ掛けて、肌と服の色を残す。
    前のカットから続けるときは snap を true にすると、最初のコマから全部掛かる"""
    a = min(a, 1.) * float((1 if q.get("snap") else ss(0, min(.10, life / 4), u + 1 / 48)) * ss(0, min(.45, life / 3), life - u))
    if a < .004: return
    v = _light(p.a)[..., None]
    dark, mid = rgb(q.get("color", KINDS["grade"][3])), rgb(q.get("color2", "#4f6dff"))
    out = dark * (.25 + .75 * ss(0, .22, v)) + (mid - dark) * ss(.10, .62, v)
    out = out + (WHITE_RGB - out) * ss(.58, .97, v)
    top = p.a.max(2, keepdims=True)
    vivid = ss(.35, .8, (top - p.a.min(2, keepdims=True)) / np.maximum(top, 1)) * ss(.35, .75, top / 255)
    w = a * (1 - q.get("level", .4) * vivid)
    m = s.region(q.get("scope", "all"))
    if m is not None: w = w * m[..., None]
    elif getattr(s.stage, "base", None) is not None: w = w * (1 - .4 * s.person()[..., None])
    p.a += (out - p.a) * w


def glare(s, p, q, u, life, a):
    """強い光のにじみ。白く光っている所だけを、広くにじませ、縦横へ細く伸ばす。color を書くとその色に寄る"""
    import cv2
    a *= float((1 if q.get("snap") else ss(0, min(.06, life / 4), u + 1 / 48)) * ss(0, min(.35, life / 3), life - u))
    if a < .004: return
    n = max(int(round(p.h / 270)), 1); size = (max(p.w // n, 1), max(p.h // n, 1)); k = size[1] / 270
    x = cv2.resize(p.a, size, interpolation=cv2.INTER_AREA)
    lit = x * np.clip((x.max(2, keepdims=True) / 255 - q.get("level", .8)) / .2, 0, 1) ** 1.5
    if "color" in q: lit = lit.mean(2, keepdims=True) * rgb(q["color"]) / 255 * .75 + lit * .25
    z = k * q.get("size", 1.)
    out = sum(cv2.GaussianBlur(lit, (0, 0), w * z) * g for w, g in ((2.5, .30), (8, .32), (26, .34)))
    core = lit * np.clip((_light(x)[..., None] - .93) / .06, 0, 1)
    out = out + (cv2.GaussianBlur(core, (0, 0), 46 * z, sigmaY=.7 * k) * 1.1 + cv2.GaussianBlur(core, (0, 0), .7 * k, sigmaY=30 * z) * .7)
    out = cv2.resize(np.maximum(out, 0).astype(np.float32), (p.w, p.h), interpolation=cv2.INTER_CUBIC) * a
    p.a += np.clip(out, 0, 255) * (1 - np.clip(p.a, 0, 255) / 255 * .75)


def halftone(s, p, q, u, life, a):
    """影の所を、暗いほど大きい網点にする。点は画面に固定"""
    v = _light(p.a)
    cell = 7.2 * s.k * q.get("size", 1.)
    t = math.radians(q.get("angle", 45))
    y, x = np.mgrid[0:p.h, 0:p.w].astype(np.float32)
    cx, cy = (x * math.cos(t) + y * math.sin(t)) / cell, (-x * math.sin(t) + y * math.cos(t)) / cell
    d = np.hypot(cx - np.floor(cx) - .5, cy - np.floor(cy) - .5)
    top = q.get("level", .62)                                                       # これより暗い所に点を打つ。明るい背景の飾りには 1
    r = .74 * np.sqrt(np.clip((top - v) / max(top, 1e-6), 0, 1))
    m = np.clip((r - d) * cell + .5, 0, 1) * (r > .06)
    p.lay((slice(None), slice(None)), m.astype(np.float32), q.get("color", KINDS["halftone"][3]), .8 * a, s.region(q.get("scope", "all")), "multiply")


def hatch_table(q, turn):
    """斜線の3段ぶんの (ゆらぎの位相, 同, 太さの表 97)"""
    g = np.random.default_rng(q.get("seed", 0) + 51 + turn)
    return [(g.uniform(0, 6), g.uniform(0, 6), g.uniform(.45, 1.15, 97)) for _ in range(3)]


def hatch(s, p, q, u, life, a):
    """暗さに合わせて重ねるペンの斜線。2段目から交差する"""
    import cv2
    v = cv2.GaussianBlur(_light(p.a), (0, 0), 2.2 * s.k)
    table = hatch_table(q, int(u * s.P.fps / q.get("step", 3)))
    clip = s.region(q.get("scope", "all"))
    gap, base = 6.2 * s.k * q.get("size", 1.), math.radians(q.get("angle", -52))
    y, x = np.mgrid[0:p.h, 0:p.w].astype(np.float32)
    ink = np.zeros((p.h, p.w), np.float32)
    for k, (level, turn) in enumerate(((.62, 0.), (.42, 1.35), (.24, .55))):
        t = base + turn
        along, over = x * math.cos(t) + y * math.sin(t), -x * math.sin(t) + y * math.cos(t)
        wave = .9 * s.k * np.sin(along / (47 * s.k) + table[k][0]) + .5 * s.k * np.sin(along / (17 * s.k) + table[k][1])
        n = np.floor((over + wave) / gap)
        d = np.abs((over + wave) / gap - n - .5) * gap
        w = np.interp(n % 97, np.arange(97), table[k][2]) * s.k * 1.15
        press = np.clip((level - v) / .16, 0, 1)
        ink = np.maximum(ink, np.clip(w * press - d + .5, 0, 1) * np.minimum(press * 3, 1))
    p.lay((slice(None), slice(None)), ink.astype(np.float32), q.get("color", KINDS["hatch"][3]), .88 * a, clip, "multiply")


def draw(stage, P, f, img, c, i, q, items, look):
    """カット q の作画の指定 items を、描き終わった絵へ重ねる"""
    todo = []
    for n, e in enumerate(items):
        k = e["type"]
        _, group, life, _, _ = KINDS[k]
        life = float(e.get("seconds", life))
        u = i / P.fps - round(float(e.get("t", 0)) * P.fps) / P.fps + 1e-6
        if 0 <= u < life: todo.append((ORDER[group], n, k, e, u, life))
    if not todo: return img
    size, cast = (img.shape[1], img.shape[0]), {}
    paper = Paper(img)
    def shot(name):
        if name not in cast:
            company = getattr(stage, "company", None)
            if name is not None and (not company or name not in company.plans): raise ValueError(f"fx.who: {name!r} という会話の人物はいません")
            cast[name] = Shot(stage, P, f, c, i, q, size, look, img, name and company.plans[name])
        return cast[name]
    todo = [(*x, shot(x[3].get("who"))) for x in todo]
    paint(paper, todo, P.fps)
    return paper.image()


def fade(e, u, life):
    """指定の濃さ。終わりぎわに薄れる種類と、最後まで同じ濃さの種類がある"""
    k, group, a = e["type"], KINDS[e["type"]][1], float(e.get("strength", 1.))
    if (group in ("顔", "描き分け") or k in ("afterimage", "focus", "speed", "brush")) and k not in ("silhouette", "backdrop", "duotone", "burst", "grade"):
        a *= float(np.clip((life - u) / min(.12, life / 3), 0, 1))
    return min(a, 1.) if group != "衝撃" else a


def paint(paper, todo, fps):
    """todo: (重ねる順, 番号, 種類, 指定, 経過, 長さ, Shot) を紙へ描く"""
    for _, n, k, e, u, life, s in sorted(todo, key=lambda x: x[:2]):
        group = KINDS[k][1]
        s.item = e
        if hasattr(s, "f"):
            f0 = s.f - int(round(u * fps))
            s.span = f0, f0 + max(int(math.ceil(life * fps)) - 1, 0)
        a = float(e.get("strength", 1.))
        if group == "記号":
            at, r, up = s.head()
            step = e.get("step", 2) / fps                                         # 2コマ打ち
            t = math.floor(u / step + 1e-6) * step
            if e.get("snap") and k in LATE: t = max(t, min(step, life / 2))
            symbol(paper, k, at, r, up, t, life, e.get("seed", 0), e.get("color"), e.get("offset"), e.get("size", 1.),
                   -1 if e.get("side") == "left" else 1, e.get("count"), min(a, 1.))
        else:
            globals()[k](s, paper, e, u, life, fade(e, u, life))


def describe():
    """種類の一覧（params と文書用）"""
    rows = {}
    for k, v in KINDS.items(): rows.setdefault(v[1], []).append(f"`{k}`（{v[0]}）")
    return "\n### カットの fx に書く作画演出\n" + "\n".join(f"- {g}: " + ", ".join(r) for g, r in rows.items()) + "\n項目: " + ", ".join(sorted(ITEMS))
