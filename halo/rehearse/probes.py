# Copyright (c) 2026 Lida
"""動きのコマごとに数える物。どれも、見つけた物を同じ形（Find）で返すので、どの道具から呼んでも同じように読める。"""
import re
from dataclasses import asdict, dataclass, field

import numpy as np

from ..core.geom import Tree
from ..hair import moves as hair
from ..sew import moves as sew
from ..sew.sway import posed

STEP = 3      # 何コマおきに見るか
OK, WARN, BAD = "合格", "注意", "要修正"
# 検査: {項目: (注意, 要修正, 単位)}。どれも【仮】の目安。数だけで決めず、図で見る
LIMIT = {"布を抜けた肌": (4., 20., "cm²"), "布の伸び": (2.2, 3.2, "倍"), "つぶれた肌": (4., 14., "cm²"), "伸びた肌": (4., 14., "cm²"), "裏返った肌": (.4, 2., "cm²"), "髪が入った割合": (2., 6., "%"), "髪の折れ": (*hair.FOLD, "%"), "付け根の離れ": (4., 9., "mm"), "付け根の沈み": (4., 9., "mm"), "立ち姿のずれ": (3., 10., "mm"),
         "関節の力": (1., 1.25, "目安の倍"), "足の滑り": (2., 6., "mm/コマ"), "床への沈み": (6., 20., "mm"), "重心の外れ": (1.5, 5., "cm")}


@dataclass
class Find:
    check: str      # 布・髪・付け根・足もと・力・構造・曲げ・肌の揺れ
    what: str       # 項目の名前
    motion: str
    frame: int
    part: str
    value: float
    unit: str
    state: str
    text: str
    other: str = ""
    at: list = field(default_factory=list)      # 休止の形での場所（m、骨格の座標）。確認画面の印に使う
    cause: str = ""
    fix: list = field(default_factory=list)      # [{"file","how"}]
    def key(s): return "|".join((s.check, s.what, s.motion, s.part, s.other))
    def dict(s): return asdict(s)


def judge(what, v):
    lo, hi, unit = LIMIT[what]; return (OK if v <= lo else WARN if v <= hi else BAD), unit


def make(check, what, take, f, part, v, text, **k):
    st, unit = judge(what, v); return Find(check, what, take if isinstance(take, str) else take.name, int(f), part, round(float(v), 2), unit, st, text, **k)


class Cloth:
    """揺れる布：下の肌が布を抜けた広さと、布の伸び"""
    def __init__(s, base, folder):
        from ..sew import sway
        s.b = base; rows = [x for _, x in sway.read(folder)]; s.names = [n for x in rows for n in x["of"] + x.get("with", []) if n in base.parts]; s.on = bool(s.names) and any(c["kind"] == "skirt" for c in base.chains)
        if s.on: s.p = sew.Probe(base, s.names)

    def run(s, t):
        if not s.on: return []
        q = [(f, s.p.frame(t.D[:, f], t.P[:, f])) for f in range(0, t.F, STEP)]; out = []; f, w = max(q, key=lambda x: x[1]["広さ"]); n = next(iter(w["所"]), s.names[0]); at = [s._rest(t, f, x) for x in w["点"][:: max(1, len(w["点"]) // 4)][:4]]
        out.append(make("布", "布を抜けた肌", t, f, n, w["広さ"], f"{t.name}で、肌が{n}を {w['広さ']:.0f}cm² 抜ける", at=at, cause="布が脚の動きに追いついていない")); f, w = max(q, key=lambda x: x[1]["伸び"]); out.append(make("布", "布の伸び", t, f, s.names[0], w["伸び"], f"{t.name}で、揺れる布が {w['伸び']:.1f}倍に伸びる", cause="隣の列との動きの差"))
        if t.name == "立つ": v = sew.drift(s.b, t.D, t.P); out.append(make("布", "立ち姿のずれ", t, t.F - 1, s.names[0], v.max(), f"立っているだけで、裾が作った形から {v.max():.0f}mm ずれる", cause="当たりの骨が太いか、押す力が強い"))
        return out

    def _rest(s, t, f, x):
        """動いた後の場所 → いちばん近い肌の点の、休止の場所"""
        b = s.b.face; k = np.unique(b.T[s.p.k]); V = posed(b, s.b, t.D[:, f:f + 1], t.P[:, f:f + 1], k)[0]; return [round(float(v), 4) for v in b.V[k[((V - x) ** 2).sum(1).argmin()]]]


class Hair:
    """揺れる髪：服や体へ入った割合と、束の折れ"""
    def __init__(s, base, folder):
        s.b = base; s.h = next((p for p in base.parts.values() if any(k.startswith("HairSway_") for k in p.W)), None); s.on = s.h is not None
        if s.on: s.p, s.f = hair.Probe(base, s.h, 5000), hair.Fold(base, s.h, 16000)

    def run(s, t):
        if not s.on: return []
        K = range(0, t.F, STEP * 2); q = [(f, s.p.frame(t.D[:, f], t.P[:, f])) for f in K]; f, w = max(q, key=lambda x: x[1]["割合"]); n = next(iter(w["所"]), ""); out = [make("髪", "髪が入った割合", t, f, s.h.name, w["割合"], f"{t.name}で、揺れる髪の {w['割合']:.1f}% が{n or '体'}の中へ入る（深さ {w['深さ']:.0f}mm）", other=n, cause="当たりの骨から離れた髪が、面を越える")]
        k = hair.folds(s.f, t.D, t.P, STEP); out.append(make("髪", "髪の折れ", t, k["コマ"], s.h.name, k["割合"], f"{t.name}で、{k['組'] or '髪'}の束の {k['割合']:.0f}% が隣を越えて裏返る", other=k["組"], cause="列どうしの動きの差が大きい")); return out


BODY = re.compile(r"^(Face\.Skin|Body|下ばき|Skin)")      # 体の動きで見る部品。肌と、肌にぴったり付いて動く物


def zones(base, at, bone):
    """面の真ん中と、いちばん効いている骨 → (場所の名前の一覧, 面ごとの番号)。わき・お尻は骨の名前では言えないので、関節からの位置で分ける"""
    rig = base.rig; J = lambda n: np.asarray(rig.H[rig.i[n]], float); arm, leg = J("UpperArm.L"), J("UpperLeg.L"); hip = abs(leg[1]); stem = np.array([n.split(".")[0] for n in bone]); side = np.where(at[:, 1] > .004, "（左）", np.where(at[:, 1] < -.004, "（右）", "")); name = np.array([PLACE.get(n, n) for n in stem], object)
    pit = np.isin(stem, ("UpperChest", "Chest", "Shoulder", "UpperArm")) & (np.abs(at[:, 1]) > .72 * abs(arm[1])) & (at[:, 2] < arm[2] - .015); seat = np.isin(stem, ("Pelvis", "UpperLeg", "UpperLegTwist1")) & (at[:, 0] < leg[0] - .02) & (at[:, 2] > leg[2] - 1.3 * hip); name[pit] = "わき"; name[seat] = "お尻"; trunk = np.isin(name.astype(str), ("お腹", "胸の下", "腰", "首", "頭")); full = np.array([n if m else n + d for n, d, m in zip(name, side, trunk)]); return np.unique(full, return_inverse=True)


class Skin:
    """体の肌：動きの中で、つぶれた面・引き伸ばされた面・裏返った面の広さ。場所は、いちばん効いている骨の名前で言う。
    T字の体から腕を下ろしただけで、わきのひだは大きく縮む。立ち姿（見た目を確かめて決めた形）でもう縮んでいる面は数えず、動いて新しく崩れた所だけを出す"""
    check = "体"

    def __init__(s, base, folder):
        s.b = base; s.on = True; p = base.face; s.p = p; V, T = np.asarray(p.V, float), np.asarray(p.T); head = sum((np.asarray(w, float) for k, w in p.W.items() if k in ("Head", "Neck")), np.zeros(len(V))); s.k = np.flatnonzero(head[T].mean(1) < .6); T = T[s.k]; s.T = T; s.u, s.inv = np.unique(T, return_inverse=True); s.inv = s.inv.reshape(T.shape); s.A0 = _area(V[T]); names = [n for n in p.W if not n.startswith(("Skirt", "HairSway"))]; W = np.stack([np.asarray(p.W[n], float) for n in names]); s.bone = np.array(names)[W[:, T].mean(2).argmax(0)]
        s.zones, s.zone = zones(base, V[T].mean(1), s.bone)
        g = np.asarray(p.weld)[T] if p.weld is not None and len(p.weld) == len(V) else T; from scipy.sparse import coo_matrix; n = g.max() + 1; f = np.repeat(np.arange(len(T)), 3); M = coo_matrix((np.ones(len(f)), (f, g.ravel())), (len(T), n)).tocsr(); s.near = M @ M.T; s.sum = np.maximum(np.asarray(s.near @ s.A0).ravel(), 1e-12); s.N0 = _normal(V[T]); s.main = W[:, T].mean(2).argmax(0); s.names = names; s.over = [q for n, q in base.parts.items() if WORN.match(n) and len(q.T)]; from ..notes import poses; D, P = poses(base.rig, folder)["立ち"]; s.usual = {k: m for k, m in s.look(np.asarray(D), np.asarray(P)).items()}

    def look(s, D, P):
        """1コマの、崩れた面 {項目: (面,) の真偽}。周りの面とならした広さの比と、骨と一緒に回したときの向きとの差で見る"""
        q = posed(s.p, s.b, D, P, s.u)[0][s.inv]; r = np.asarray(s.near @ _area(q)).ravel() / s.sum; R = np.stack([D[s.b.rig.i[n], 0] for n in s.names]); turn = (np.einsum("fab,fb->fa", R[s.main], s.N0) * _normal(q)).sum(1); out = {"つぶれた肌": r < .35, "伸びた肌": r > 2.4, "裏返った肌": (turn < -.3) & (r < .8)}; any_ = np.flatnonzero(np.any(list(out.values()), 0))
        if len(any_): see = np.zeros(len(r), bool); see[any_] = _seen(q, any_, np.einsum("fab,fb->fa", R[s.main[any_]], s.N0[any_]), [posed(o, s.b, D, P)[0][o.T] for o in s.over]); out = {k: m & see for k, m in out.items()}
        return out

    def run(s, t):
        K = np.arange(0, t.F, STEP); K = np.unique(np.append(K, t.F - 1)); out = []; bad = {k: [] for k in ("つぶれた肌", "伸びた肌", "裏返った肌")}; do = dict(つぶれた肌="つぶれる", 伸びた肌="引き伸ばされる", 裏返った肌="裏返る")
        for i in K:
            for k, m in s.look(t.D[:, i:i + 1], t.P[:, i:i + 1]).items(): bad[k].append(np.flatnonzero(m & ~s.usual[k]))
        for k, L in bad.items():      # 場所ごとに、いちばん広く崩れたコマを出す。1つの大きな崩れに、ほかの場所が隠れないように
            A = np.stack([np.bincount(s.zone[f], s.A0[f], len(s.zones)) for f in L]) * 1e4; top = A.max(0); Z_ = [z for z in np.argsort(-top) if judge(k, top[z])[0] != OK]
            for z in Z_: i = int(A[:, z].argmax()); f = L[i][s.zone[L[i]] == z]; at = [[round(float(c), 4) for c in s.p.V[s.T[j]].mean(0)] for j in f[np.linspace(0, len(f) - 1, min(4, len(f))).astype(int)]]; out.append(make(s.check, k, t, K[i], s.p.name, top[z], f"{t.name}で、{s.zones[z]}の肌が {top[z]:.0f}cm² {do[k]}" if top[z] >= 1 else f"{t.name}で、{s.zones[z]}の肌が {top[z]:.1f}cm² {do[k]}", other=s.zones[z], at=at, cause="関節の補正か、骨の重みの境"))
            if not Z_: out.append(make(s.check, k, t, K[0], s.p.name, float(top.max()), f"{t.name}で、目立つ{k}はない"))
        return out


class Limit(Skin):
    """人が曲げられる限界の姿勢（ヨガ・ストレッチ。limits.json）での、体の肌の崩れ。立ち姿から曲げていく途中も見る"""
    check = "限界"

    def __init__(s, base, folder): super().__init__(base, folder); s.folder, s.foot = folder, None

    def run(s, t):
        from . import limits
        out = super().run(t); e = limits.entry(t.name)
        if not e or e.get("寄り") != "足" or not s.folder: return out
        b = limits.barefoot(s.folder)      # 足首と足の指は、靴をはく前の足で見る。靴の中の肌は、靴の形へ押し込んである
        if b is None: return out
        s.foot = s.foot or Skin(b, s.folder); s.foot.check = s.check; z = lambda x: any(w in (x.other or "") for w in ("足", "つま先", "かかと", "すね")); L = [x for x in s.foot.run(limits.solve(b, t.name)) if x.state == OK or z(x)]
        for x in L: x.part, x.text = "素足", x.text.replace("で、", "で、素足の", 1)
        return [x for x in out if not z(x)] + L


WORN = re.compile(r"^(胴着|長手袋|下ばき|襟|靴)")      # 体の動きを見るときも着ている物。これに隠れた肌は、崩れていても見えない
PLACE = {"Pelvis": "腰", "Spine": "お腹", "Chest": "胸の下", "UpperChest": "胸の上", "Shoulder": "肩", "UpperArm": "肩先", "UpperArmTwist1": "二の腕", "UpperArmTwist2": "二の腕", "ElbowBend": "ひじ", "Forearm": "前腕", "ForearmTwist1": "前腕", "Hand": "手", "UpperLeg": "脚の付け根", "UpperLegTwist1": "太もも", "UpperLegTwist2": "太もも", "KneeBend": "ひざ", "LowerLeg": "すね", "LowerLegTwist1": "すね", "Foot": "足首", "Toes": "つま先"}


JOINTS = {"UpperArm": "肩", "Forearm": "ひじ", "Hand": "手首", "UpperLeg": "脚の付け根", "LowerLeg": "ひざ", "Foot": "足首", "Toes": "つま先"}


def limb(base, at, near=.09):
    """休止の位置が、腕か脚のどの関節のそばか。いちばん効く骨の名前だけで言うと、かかとの上が「ひざ」になる"""
    r = base.rig; d = {(n, w): np.linalg.norm(np.asarray(r.H[r.i[f"{k}.{n}"]], float) - at) for k, w in JOINTS.items() for n in "LR" if f"{k}.{n}" in r.i}; k = min(d, key=d.get); return f"{k[1]}（{'左' if k[0] == 'L' else '右'}）" if d[k] < near else ""


def under(base, part, at, reach=.012):
    """休止の位置が、体の動きを見るときも着ている物（靴・手袋・胴着）の下に隠れているか"""
    p = base.parts[part]; V = np.asarray(p.V, float); T = np.asarray(p.T); c = V[T].mean(1); f = np.argsort(np.linalg.norm(c - at, axis=1))[:12]; n = _normal(V[T[f]]); n = n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)
    over = [np.asarray(q.V, float)[np.asarray(q.T)] for m, q in base.parts.items() if WORN.match(m) and m != part and len(q.T)]; X = np.concatenate(over).reshape(-1, 3) if over else np.zeros((0, 3))
    if not len(X): return False
    hit = np.asarray(Tree(X, np.arange(len(X)).reshape(-1, 3)).ray(c[f] - n * .002, n + 0., reach)[1]) >= 0; return bool(hit.mean() > .6)


def _seen(q, f, n, over=(), far=.3):
    """面 f が外から見えるか。ひだの奥・腕と胴の間にはさまった面は、つぶれていても見えないので数えない。面の外側の7方向へ光線を飛ばし、3本以上が何にも当たらなければ見える"""
    X = np.concatenate([q, *over]).reshape(-1, 3); tree = Tree(X, np.arange(len(X)).reshape(-1, 3)); c = q[f].mean(1); n = n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12); a = np.cross(n, np.where(np.abs(n[:, 2:]) < .9, [[0., 0, 1]], [[1., 0, 0]])); a /= np.linalg.norm(a, axis=1, keepdims=True); b = np.cross(n, a); free = np.zeros(len(f), int)
    for t in (None, *np.radians([0, 60, 120, 180, 240, 300])): d = n if t is None else n * .6 + (a * np.cos(t) + b * np.sin(t)) * .8; free += np.asarray(tree.ray(c + n * .004, d + 0., far)[1]) < 0
    return free >= 3


def _area(q): return np.linalg.norm(np.cross(q[..., 1, :] - q[..., 0, :], q[..., 2, :] - q[..., 0, :]), axis=-1) / 2


def _normal(q): n = np.cross(q[..., 1, :] - q[..., 0, :], q[..., 2, :] - q[..., 0, :]); return n / np.maximum(np.linalg.norm(n, axis=-1, keepdims=True), 1e-15)


FACE = re.compile(r"^(Lash|Brow|L[123] |Mouth|Teeth|Tongue|Cheek|Nose|Lip|Socket|Jaw|Ear|影|Face)")


class Roots:
    """付いている物（飾り・縁・靴・石など）が、動いたときに付け根から離れないか。休止で相手の面に触れている点を、相手の同じ面と一緒に追う。沈んで見えなくなる方も数える"""
    NEAR, MOST = .0025, 260

    def __init__(s, base, folder):
        s.b = base; off = set(getattr(base, "helpers", ()) or ()); swing = lambda p: max((float(np.mean(sum((np.asarray(w, float) for k, w in p.W.items() if k.startswith(("Skirt", "HairSway"))), np.zeros(len(p.V))) > .3)), 0.))
        P = [p for n, p in base.parts.items() if n not in off and len(p.T) and p.W and not FACE.match(n) and any(getattr(m, "visible", True) for m in p.mats)]; body = [base.face, *P]; s.pairs = []; box = {p.name: (p.V.min(0) - s.NEAR, p.V.max(0) + s.NEAR) for p in body}; tree = {}; rng = np.random.default_rng(2)
        for p in P:
            if swing(p) > .5 or p.name.startswith(("Halo_Hair", "Hair")): continue
            u = np.unique(p.T); k = u if len(u) <= 2600 else rng.choice(u, 2600, replace=False); best = np.full(len(k), np.inf); who = np.full(len(k), -1); face = np.zeros(len(k), int)
            for j, q in enumerate(body):
                if q is p or q.name.startswith(("Halo_Hair", "Hair")): continue
                m = ((p.V[k] >= box[q.name][0]) & (p.V[k] <= box[q.name][1])).all(1)
                if not m.any(): continue
                t = tree.setdefault(q.name, Tree(np.asarray(q.V, float), np.asarray(q.T))); y, f = t.near(np.asarray(p.V[k[m]], float)); d = np.linalg.norm(y - p.V[k[m]], axis=1); i = np.flatnonzero(m); better = d < best[i]; best[i[better]], who[i[better]], face[i[better]] = d[better], j, np.asarray(f)[better]
            for j in np.unique(who[(best < s.NEAR) & (who >= 0)]):
                i = np.flatnonzero((who == j) & (best < s.NEAR))
                if len(i) < 8: continue
                i = i if len(i) <= s.MOST else rng.choice(i, s.MOST, replace=False); q = body[j]; tri = q.T[face[i]]; A = q.V[tri].astype(float); x = p.V[k[i]].astype(float); s.pairs.append((p, k[i], q, tri, _bary(A, x)))

    def run(s, t):
        out = []; K = np.arange(0, t.F, STEP); D, P = t.D[:, K], t.P[:, K]; key = s.b.drive(D); rest = {}
        for p, v, q, tri, m in s.pairs:
            u, inv = np.unique(tri, return_inverse=True); X = posed(p, s.b, D, P, v, key); Y = posed(q, s.b, D, P, u, key)[:, inv.reshape(tri.shape)]; g = _height(X, Y, m); g0 = _height(np.asarray(p.V[v], float)[None], np.asarray(q.V, float)[tri][None], m)[0]; d = (g - g0) * 1000
            for what, w, sg in (("付け根の離れ", "離れる", 1), ("付け根の沈み", "沈む", -1)):
                a = np.percentile(sg * d, 90, axis=1); f = int(a.argmax())
                if judge(what, a[f])[0] == OK: continue
                i = np.argsort(-sg * d[f])[:4]; out.append(make("付け根", what, t, K[f], p.name, a[f], f"{t.name}で、{p.name}が{q.name}から {a[f]:.0f}mm {w}", other=q.name, at=[[round(float(c), 4) for c in p.V[v[j]]] for j in i], cause="付いている相手と、骨の重みが違う"))
        return out


def _bary(A, x):
    """面 A (n,3,3) の上で、点 x にいちばん近い所の割合 (n,3)"""
    a, b, c = A[:, 0], A[:, 1], A[:, 2]; u, v, w = b - a, c - a, x - a; d00, d01, d11, d20, d21 = ((p * q).sum(1) for p, q in ((u, u), (u, v), (v, v), (w, u), (w, v))); z = np.maximum(d00 * d11 - d01 * d01, 1e-18); y = (d11 * d20 - d01 * d21) / z; k = (d00 * d21 - d01 * d20) / z; m = np.clip(np.c_[1 - y - k, y, k], 0, None); return m / m.sum(1, keepdims=True)


def _height(X, Y, m):
    """相手の面からの高さ (コマ, 点) m。面の向きへの成分だけを見る（面に沿った滑りは、離れに数えない）"""
    n = np.cross(Y[..., 1, :] - Y[..., 0, :], Y[..., 2, :] - Y[..., 0, :]); n /= np.maximum(np.linalg.norm(n, axis=-1, keepdims=True), 1e-12); return ((X - np.einsum("fnij,ni->fnj", Y, m)) * n).sum(-1)


class Ground:
    """力と足もと。関節に掛かる力（体重あたり）、足の滑り、床への沈み、重心の外れ"""
    def __init__(s, base, folder): s.on = True

    def run(s, t):
        from ..move.body import LIMIT as FORCE
        from .whole import UPPER
        shots = (getattr(t.motion, "report", None) or {}).get("shots")      # 全身を物理まで解いた動きだけ（takes.WHOLE と、limits.json の「足場」がある物）
        if not shots: return []
        n = shots[0].get("numbers") or {}; up = n.get("upper_force_Nm_per_kg") or {}; j = n.get("joint_force_Nm_per_kg") or {}; jp = {"ankle": "足首", "knee": "ひざ", "hip": "股"}; out = []
        if j: k = max(j, key=lambda a: j[a] / FORCE[a]); v = j[k] / FORCE[k]; out.append(make("力", "関節の力", t, 0, jp[k], v, f"{t.name}で、{jp[k]}に体重1kgあたり {j[k]:.1f}Nm（目安の {v:.0%}）", cause="動きが速いか、重心が足から遠い"))
        if up: k = max(up, key=lambda a: up[a] / UPPER[a]); v = up[k] / UPPER[k]; out.append(make("力", "関節の力", t, 0, k, v, f"{t.name}で、{k}に体重1kgあたり {up[k]:.1f}Nm（目安の {v:.0%}。目安は仮）", cause="動きが速いか、上体や腕が遠くへ出ている"))
        from .limits import entry
        if (entry(t.name) or {}).get("軸足で回る"): n = dict(n); n.pop("foot_slide_mm_max", None)      # 軸足のつま先で回る蹴りは、足の裏が床の上で回るのが正しい
        for what, a, w, cause in (("足の滑り", "foot_slide_mm_max", "足が1コマに {:.1f}mm 滑る", "歩幅と進む速さが合っていない"), ("床への沈み", "foot_under_floor_mm", "足が床へ {:.0f}mm 沈む", "靴の高さか、足首の角度"), ("重心の外れ", "balance_outside_cm_p95", "重心が足の外へ {:.1f}cm 出る", "上体の傾き")):
            if a in n: out.append(make("足もと" if what != "重心の外れ" else "力", what, t, 0, "足", n[a], f"{t.name}で、" + w.format(n[a]), cause=cause))
        return out


class Corner:
    """体の角：動きの中の体を6方向から見た外形の線が、4cm の間に外へ何度曲がるか。丸いはずのお尻・太ももに角が立つ崩れは、面の広さや裏返りの数には出ない。
    着ている物の下の肌の面は外してあるので、外す前の面（Base.skin_T）で測る。足首から先は、靴をはく前の足で見る"""
    ZONES = {"お尻": (40, 60), "太もも": (40, 60), "脚の付け根": (40, 60), "腰": (45, 65), "お腹": (45, 65), "すね": (70, 90), "足首": (80, 105)}      # 場所: (注意, 要修正) 度。ひざ・かかとは、曲げるともともと鋭い。どれも【仮】
    WAYS, SPAN, PX, STEP = (0, 30, 60, 90, 120, 150), .04, .002, 9

    def __init__(s, base, folder): s.on = True; s.folder = folder; s.body = s._set(base); s.foot = None

    def _set(s, base):
        import copy
        from . import takes
        b, p = copy.copy(base), copy.copy(base.face); T = np.asarray(getattr(base, "skin_T", None) if getattr(base, "skin_T", None) is not None else p.T)
        if T.max() >= len(p.V): T = np.asarray(p.T)
        p.T, p.mat, p.quads = T, np.zeros(len(T), int), None; b.parts = {n: p if q is base.face else q for n, q in base.parts.items()}; k = Skin(b, s.folder); z = np.full(len(p.V), -1); z[k.T.ravel()] = np.repeat(k.zone, 3); t = takes.solve(base, 1., "立つ", False); w = dict(b=b, p=p, T=T, used=np.unique(T), fill=s._fill(np.asarray(p.V, float)[T]), z=z, names=k.zones); w["rest"] = {u: v[0] for u, v in s.look(w, t.D[:, :1], t.P[:, :1]).items()}; return w

    @staticmethod
    def _fill(F, step=.005):
        """面を点で埋める割り方。粗い網目を角の点だけで描くと、外形に穴が開いて、無い角が出る"""
        n = np.clip(np.ceil(np.linalg.norm(F - np.roll(F, 1, 1), axis=2).max(1) / step), 1, 40).astype(int); out = []
        for k in np.unique(n): out.append((np.flatnonzero(n == k), np.array([(1 / 3, 1 / 3, 1 / 3)] if k == 1 else [(i / k, j / k, (k - i - j) / k) for i in range(k + 1) for j in range(k + 1 - i) if max(i, j, k - i - j) < k])))
        return out

    def look(s, w, D, P):
        """1コマ → {場所の番号: (角 度, 見た向き 度, いちばん近い点)}"""
        import cv2
        from scipy.spatial import cKDTree
        X = posed(w["p"], w["b"], D, P)[0]; f = D[w["b"].rig.i["Pelvis"], 0][:, 0]; y0 = np.arctan2(f[1], f[0]); S = np.concatenate([X[w["used"]], *(np.einsum("bk,fkc->bfc", B, X[w["T"][i]]).reshape(-1, 3) for i, B in w["fill"])]).astype(np.float32); best = {}
        for way in s.WAYS:
            a = y0 + np.radians(way); r = np.array([-np.sin(a), np.cos(a), 0.], np.float32); q = np.c_[S @ r, S[:, 2]]; lo = q.min(0) - .03; H, W = (np.ptp(q, 0)[::-1] / s.PX + 40).astype(int); m = np.zeros((H, W), np.uint8); u = np.round((q - lo) / s.PX).astype(int); m[u[:, 1], u[:, 0]] = 1; m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8)); C, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
            c = max(C, key=len)[:, 0].astype(float) * s.PX; d = np.r_[0, np.cumsum(np.linalg.norm(np.diff(c, axis=0), axis=1))]; g = np.arange(0, d[-1], .004); c = np.stack([np.interp(g, d, c[:, i]) for i in (0, 1)], 1); k = np.exp(-.5 * (np.arange(-3, 4) / 1.2) ** 2); k /= k.sum(); c = np.stack([np.convolve(np.r_[c[-3:, i], c[:, i], c[:3, i]], k, "valid") for i in (0, 1)], 1); h = int(round(s.SPAN / 2 / .004)); v1, v2 = c - np.roll(c, h, 0), np.roll(c, -h, 0) - c
            turn = np.degrees(np.arctan2(v1[:, 0] * v2[:, 1] - v1[:, 1] * v2[:, 0], (v1 * v2).sum(1))) * np.sign(np.sum(c[:, 0] * np.roll(c[:, 1], -1) - np.roll(c[:, 0], -1) * c[:, 1])); at = np.c_[X @ r, X[:, 2]] - lo; j = cKDTree(at).query(c)[1]; z = w["z"][j]
            for n in np.unique(z[z >= 0]):
                i = np.flatnonzero(z == n); e = i[turn[i].argmax()]
                if turn[e] > best.get(n, (-1,))[0]: best[n] = float(turn[e]), way, int(j[e])
        return best

    def run(s, t):
        from . import limits, takes
        e = limits.entry(t.name) or {}; foot = e.get("寄り") == "足" and s.folder is not None; w, u = s.body, t
        if foot:
            b = limits.barefoot(s.folder)
            if b is not None: s.foot = s.foot or s._set(b); w, u = s.foot, limits.solve(b, t.name)
        K = sorted({*range(0, u.F, s.STEP), takes.deepest(u)}) if "流れ" in e or not e else [int(u.F * .4), takes.deepest(u)]; top = {}
        for f in K:
            for n, v in s.look(w, u.D[:, f:f + 1], u.P[:, f:f + 1]).items():
                if v[0] > top.get(n, (-1,))[0]: top[n] = (*v, f)
        out = []
        for n, (v, way, j, f) in sorted(top.items(), key=lambda q: -q[1][0]):
            name = str(w["names"][n]); lim = next((x for z, x in s.ZONES.items() if name.startswith(z)), None)
            if lim is None or name.startswith("足首") != foot or v <= lim[0] or v < w["rest"].get(n, 0.) + 12: continue      # 靴に隠れる足首は、足を見る姿勢だけ。そのときは、ももの仕上げ前の体なので、足首だけ
            out.append(Find("角", "体の角", t.name, int(f), "素足" if w is s.foot else w["p"].name, round(v, 1), "度", WARN if v <= lim[1] else BAD, f"{t.name}で、{name}の外形に {v:.0f}度の角が立つ（立ち姿 {w['rest'].get(n, 0.):.0f}度。体の正面から {way}度の向きで見える）", other=name, at=[[round(float(c), 4) for c in w["p"].V[j]]], cause="曲げたときの補正が、丸みを作っていない"))
        return out or [Find("角", "体の角", t.name, int(K[-1]), w["p"].name, 0., "度", OK, f"{t.name}で、丸い所に角は立たない")]


PROBES = {"体": Skin, "限界": Limit, "角": Corner, "布": Cloth, "髪": Hair, "付け根": Roots, "力": Ground}
