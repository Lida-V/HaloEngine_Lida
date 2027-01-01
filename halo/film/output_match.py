# Copyright (c) 2026 Lida
"""MP07 映像と出力の照合。本番カメラでの隠れ・人物GLBの再読込・同じコマの比較図。
隠れ：対象だけに光線を当てて「本来見える面」を決め、同じ光線を全部の面へ当てて、手前で遮った部品を数える。
GLB：書き出したファイルを読み直し、骨・表情の重み・変形後の頂点を、エンジン側の計算と全コマで比べる。
画像の透明な部分（描画で抜く所）は、光線も通り抜ける。--between はコマの間も測り、--scene は背景・カメラを含む場面GLBも照合する。
測れなかった物は合格にせず「未測定」と返す。しきい値は制作時の暫定値で、見た目の採否ではない。"""
import time
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import numpy as np
from scipy.sparse import csr_matrix
from scipy.spatial.transform import Rotation

from .camera import shot_frames
from .effects import foreshorten
from .measure import EYE, pick
from .scene_match import Holes, compare as compare_scene, person_file, person_looks
from ..core.coords import R_GLB_WORLD, m_to_mm
from ..core.geom import Tree
from ..core.render import perspective
from ..core.replay import Replay
from ..move.audit import Surface, angle, frame_data

PASS, FAIL, NONE = "合格", "不合格", "未測定"
SEEN = dict(face=.5, eyes=.4, hand=.25, prop=.25, part=.25)    # 画面内に入った面のうち、見えていてほしい割合
LIMIT = dict(bone_mm=.1, bone_deg=.01, weight=2e-4, surface_mm=.1)
GRID = 96            # 対象の外形の長い辺を何本の光線で見るか
SMALL = 16.          # 画面内の面積がこれより小さい（画素）と測らない
AWAY = -.17          # 顔の正面とカメラの向きの cos。これより後ろ向きなら測らない（約100度）
OPAQUE = .5          # これより薄い材質は、遮る物に数えない
NEAR_HAND = .15      # 動く配置物のうち、手首からこの距離 m まで来た物を持ち物とみなす
LISTED = 200         # 記録に残す異常の数。総数は別に数える
OUTSIDE = ["雨・水面・VFX・画面効果・字幕による隠れ", "草木の風の揺れ", "GLBの粗さ・金属・凹凸の画像、人物の法線", "トゥーンの影と輪郭線（GLBには入らない）", "見た目の採否"]
FINE = 8             # コマの間を最大でいくつに分けるか


def overall(results):
    results = list(results)
    return FAIL if FAIL in results else NONE if NONE in results or not results else PASS


def spans(frames):
    """コマ番号の並び → [[始め, 終わり], …]（両端を含む）"""
    f = np.unique(np.asarray(frames, int))
    return [[int(q[0]), int(q[-1])] for q in np.split(f, np.flatnonzero(np.diff(f) > 1) + 1)] if len(f) else []


class Frames:
    """コマごとの人物と背景の世界座標。人物は GPU と同じ4本の重みで計算する。"""
    def __init__(s, stage, plan):
        s.stage, s.plan, s.rig = stage, plan, stage.rig
        s.person = [q for q in (Surface(p, s.rig, stage.scale) for p in stage.base.parts.values() if len(p.T)) if len(q.tri)]
        s.names = [q.part.name for q in s.person]
        s.driven = {k: np.broadcast_to(np.ravel(a), (plan.F,)) for k, a in stage.base.drive(plan.D).items()}
        s.shots = shot_frames(plan.shots, plan.fps)
        world = stage.world
        s.moving = [p for p in world.parts if p.name in world.update(0.) and len(p.T)] if world else []
        s.still = [p for p in world.parts if p not in s.moving and len(p.T)] if world else []

    def shot(s, f): return next(i for i, (a, n) in enumerate(s.shots) if a <= f < a + n)

    def middle(s, f):
        """コマの間 f（小数）の姿勢だけを持つ、1コマの計画。GLBの再生と同じく、親に対する回転と位置を補間する"""
        if getattr(s, "_mid", (None,))[0] == f: return s._mid[1]
        a, p, rig = int(f), s.plan, s.rig
        u, up = f - a, np.asarray(rig.p)
        ch = np.flatnonzero(up >= 0)
        L, x = p.D[:, a:a + 2].astype(float).copy(), p.P[:, a:a + 2].astype(float).copy()
        Dp = p.D[up[ch], a:a + 2]
        L[ch], x[ch] = np.swapaxes(Dp, -1, -2) @ p.D[ch, a:a + 2], np.einsum("bfji,bfj->bfi", Dp, p.P[ch, a:a + 2] - p.P[up[ch], a:a + 2])
        R = L[:, 0] @ Rotation.from_rotvec(Rotation.from_matrix(np.swapaxes(L[:, 0], 1, 2) @ L[:, 1]).as_rotvec() * u).as_matrix()
        x = x[:, 0] * (1 - u) + x[:, 1] * u
        D, P, done = np.empty_like(R), np.empty_like(x), np.zeros(len(up), bool)
        while not done.all():                                                          # 親から順に
            q = np.flatnonzero(~done & ((up < 0) | done[up]))
            r, c = q[up[q] < 0], q[up[q] >= 0]
            D[r], P[r] = R[r], x[r]
            D[c], P[c] = D[up[c]] @ R[c], P[up[c]] + np.einsum("bij,bj->bi", D[up[c]], x[c])
            done[q] = True
        root = p.root[a] * (1 - u) + p.root[a + 1] * u
        w = {k: np.asarray(v)[a] * (1 - u) + np.asarray(v)[a + 1] * u if np.ndim(v) and len(v) == p.F else v for k, v in p.w.items()}
        view, proj, eye = s.camera(f)
        m = SimpleNamespace(D=D[:, None], P=P[:, None], root=root[None], w={k: np.reshape(v, 1) if np.ndim(v) == 0 else v for k, v in w.items()}, cams=[SimpleNamespace(start=0, n=1, eye=eye[None])], F=1)
        s._mid = f, m
        return m

    def pose(s, f, video=True):
        """骨の行列と表情。video=False は、GLB に入らない遠近の誇張を外した姿勢"""
        q = s.plan.shots[s.shot(f)]
        q = q if video else {k: v for k, v in q.items() if k not in ("foreshorten", "stretch", "smear")}
        if f == int(f): return frame_data(s.stage, s.plan, q, int(f), s.driven)
        a, u = int(f), f - int(f)
        return frame_data(s.stage, s.middle(f), q, 0, {k: [v[a] * (1 - u) + v[a + 1] * u] for k, v in s.driven.items()})

    def vertices(s, f, video=True):
        M, w = s.pose(f, video)
        return [q.vertices(M, w) for q in s.person]

    def camera(s, f):
        c = next(c for c in s.plan.cams if c.start <= f < c.start + c.n)
        i, u = int(f) - c.start, f - int(f)
        asp = s.plan.size[0] / s.plan.size[1]
        if not u: return c.view[i], perspective(c.fov(i), asp), c.eye[i]
        A, B = c.view[i][:3, :3], c.view[i + 1][:3, :3]
        V, eye = np.eye(4), c.eye[i] * (1 - u) + c.eye[i + 1] * u
        V[:3, :3] = A @ Rotation.from_rotvec(Rotation.from_matrix(A.T @ B).as_rotvec() * u).as_matrix()
        V[:3, 3] = -V[:3, :3] @ eye
        return V, perspective(c.fov(i) * (1 - u) + c.fov(i + 1) * u, asp), eye


def heaviest(q):
    """面ごとに、いちばん重い骨の番号"""
    w = sum(q.weights[q.tri[:, k]] for k in range(3)).tocoo()
    o = np.lexsort((w.data, w.row))
    out = np.full(len(q.tri), -1)
    out[w.row[o]] = w.col[o]                 # 同じ面では、重い骨が後から上書きする
    return out


def columns(tri): return [np.ascontiguousarray(tri[:, k]) for k in range(3)]


def span(v, cols):
    """面ごとの値の範囲（低い, 高い）"""
    a, b, c = (np.take(v, k) for k in cols)
    return np.minimum(np.minimum(a, b), c), np.maximum(np.maximum(a, b), c)


def through(ids, low, high, lo, hi, n):
    """面 ids のうち、格子に並んだ光線のどれかが通る物。光線と光線の間に収まる細かい面は、結果に関わらないので外す。
    low, high: 横と縦それぞれの、面ごとの範囲を返す関数"""
    for i in (0, 1):
        k = np.float32(n[i] / (hi[i] - lo[i]))
        a, b = low(i, ids), high(i, ids)
        ids = ids[np.ceil((a - np.float32(lo[i])) * k - np.float32(.502)) <= np.floor((b - np.float32(lo[i])) * k - np.float32(.498))]
    return ids


class Scene:
    """遮る面の一覧。三角ごとに部品と、いちばん重い骨を持つ。"""
    def __init__(s, frames):
        s.f, s.parts, s.offset = frames, [], {}
        s.holes, uv, mask = Holes(), [], []
        tri, owner, bone, n = [], [], [], 0
        def flat(p): return np.zeros((len(p.V), 2)) if p.uv is None else np.asarray(p.uv, float)

        def solid(p, faces): return np.array([m.visible and m.alpha >= OPAQUE for m in p.mats], bool)[p.mat[faces]]
        for q in frames.person:
            keep = solid(q.part, q.faces)
            s.offset[q.part.name] = n
            tri.append(q.tri[keep] + n)
            owner.append(np.full(keep.sum(), len(s.parts)))
            b = np.full(len(q.tri), -1)
            if q.weights is not None:
                b = heaviest(q)
            bone.append(b[keep])
            s.parts.append(q.part.name)
            uv.append(flat(q.part)); mask.append(s.holes.faces(q.part)[q.faces[keep]])
            n += len(q.part.V)
        for p in frames.moving:
            faces = np.flatnonzero(solid(p, np.arange(len(p.T))))
            s.offset[p.name] = n
            tri.append(p.T[faces] + n)
            owner.append(np.full(len(faces), len(s.parts)))
            bone.append(np.full(len(faces), -1))
            s.parts.append(p.name)
            uv.append(flat(p)); mask.append(s.holes.faces(p)[faces])
            n += len(p.V)
        s.tri, s.owner, s.bone = np.concatenate(tri).astype(np.int32), np.concatenate(owner), np.concatenate(bone)
        s.uv, s.mask = np.concatenate(uv), np.concatenate(mask)
        V, T, o, n, uv, mask = [], [], [], 0, [], []
        for p in frames.still:
            faces = np.flatnonzero(solid(p, np.arange(len(p.T))))
            V.append(p.V)
            T.append(p.T[faces] + n)
            o.append(np.full(len(faces), len(s.parts)))
            s.parts.append(p.name)
            uv.append(flat(p)); mask.append(s.holes.faces(p)[faces])
            n += len(p.V)
        s.back = Tree(np.concatenate(V), np.concatenate(T)) if T and sum(map(len, T)) else None
        s.back_owner = np.concatenate(o) if o else None
        s.back_uv, s.back_mask = (np.concatenate(uv), np.concatenate(mask)) if o else (None, None)

    def masked(s, tri):
        """面（点の番号3つ）→ 透明な画像の番号。対象だけに光線を当てるときに使う"""
        if not s.holes.images: return np.full(len(tri), -1)
        n = int(s.tri.max()) + 1
        code = lambda t: (t[:, 0].astype(np.int64) * n + t[:, 1]) * n + t[:, 2]
        if not hasattr(s, "_code"):
            c = code(s.tri)
            s._order = np.argsort(c)
            s._code = c[s._order]
        c = code(np.asarray(tri))
        k = np.minimum(np.searchsorted(s._code, c), len(s._code) - 1)
        return np.where(s._code[k] == c, s.mask[s._order[k]], -1)

    def vertices(s, f):
        return s.f.vertices(f)

    def update(s, f):
        s.view, s.proj, s.eye = s.f.camera(f)
        moved = s.f.stage.world.update(f / s.f.plan.fps) if s.f.moving else {}
        s.V = np.concatenate([*s.vertices(f), *(np.asarray(moved.get(p.name, p.V)) for p in s.f.moving)]).astype(float)
        s.prepare_rays()

    def prepare_rays(s):
        h = np.c_[s.V, np.ones(len(s.V))] @ (np.asarray(s.proj, float) @ s.view).T
        w = h[:, 3]
        xy = h[:, :2] / np.maximum(w, 1e-9)[:, None]
        if getattr(s, "_cols", (None,))[0] is not s.tri: s._cols = s.tri, columns(s.tri)
        s.at = [v.astype(np.float32) for v in (xy[:, 0], xy[:, 1], w)]
        (x0, x1), (y0, y1), (s.near, _) = (span(v, s._cols[1]) for v in s.at)
        s.low, s.high = np.stack([x0, y0], 1), np.stack([x1, y1], 1)
        s.behind = s.near <= .0301
        s.sieve = s.skip = None

    def among(s, tri):
        """scene.tri のうち、対象の面そのものか。対象は自分を隠さないので、遮る物から外す"""
        n = int(max(s.tri.max(), tri.max())) + 1
        code = lambda t: (t[:, 0].astype(np.int64) * n + t[:, 1]) * n + t[:, 2]
        return np.isin(code(s.tri), code(np.asarray(tri)))

    def first(s, eye, d, lo, hi, far):
        """画面の範囲 lo〜hi で奥行き far m より手前の面だけに当てる → (距離, 部品番号, 骨番号)。何も無ければ inf, -1, -1"""
        dist, owner, bone = s.dynamic(eye,d,lo,hi,far)
        if s.back is not None:
            far, k = s.holes.ray(s.back, s.back_uv, s.back_mask, eye, d)
            nearer = far < dist
            dist, owner, bone = np.where(nearer, far, dist), np.where(nearer, s.back_owner[k], owner), np.where(nearer, -1, bone)
        return dist, owner, bone

    def dynamic(s,eye,d,lo,hi,far):
        L, H = s.low, s.high
        lo_, hi_, far_ = np.float32(lo) - 1e-5, np.float32(hi) + 1e-5, np.float32(far + 1e-4)        # 画面の範囲は単精度。丸めの分だけ広く取る
        near = np.flatnonzero(s.behind | (L[:, 0] <= hi_[0]) & (L[:, 1] <= hi_[1]) & (H[:, 0] >= lo_[0]) & (H[:, 1] >= lo_[1]) & (s.near <= far_))
        if s.skip is not None: near = near[~s.skip[near]]
        if s.sieve is not None:
            back = s.behind[near]
            front = through(near[~back], lambda i, k: L[k, i], lambda i, k: H[k, i], *s.sieve)
            near = np.sort(np.concatenate([near[back], front])) if back.any() else front
        dist, owner, bone = np.full(len(eye), np.inf), np.full(len(eye), -1), np.full(len(eye), -1)
        if len(near):
            dist, t = s.holes.ray(Tree(s.V, s.tri[near]), s.uv, s.mask[near], eye, d)
            hit = t >= 0
            owner[hit], bone[hit] = s.owner[near[t[hit]]], s.bone[near[t[hit]]]
        return dist, owner, bone


class Target:
    """見えていてほしい面。shade は、隠しても異常に数えない相手（目に対するまぶたなど）の三角。"""
    def __init__(s, name, kind, tri, shade=None, forward=None):
        s.name, s.kind, s.forward = name, kind, forward
        s.tri = np.asarray(tri, np.int32)
        s.all = s.tri if shade is None else np.concatenate([s.tri, shade]).astype(np.int32)
        s.points = np.unique(s.tri)
        s.used, small = np.unique(s.all, return_inverse=True)
        s.small = small.reshape(-1, 3).astype(np.int32)

    def ray(s, scene, V, o, d, sieve=None):
        """対象だけに光線を当てる → (距離, 面の番号, 面の向き)"""
        X, keep = V[s.used], np.arange(len(s.small))
        if sieve is not None:
            if not hasattr(s, "_cols"): s._cols = columns(s.small)
            if hasattr(s, "V"):
                h = np.c_[X, np.ones(len(X))] @ (np.asarray(scene.proj, float) @ scene.view).T
                at = [v.astype(np.float32) for v in (*(h[:, :2] / np.maximum(h[:, 3], 1e-9)[:, None]).T, h[:, 3])]
            else: at = [v[s.used] for v in scene.at]
            behind = span(at[2], s._cols)[0] <= .0301
            got = {}
            def ends(i, k, high):                                                      # 縦は、横で残った面だけ計算する
                if i not in got: got[i] = span(at[i], [c[k] for c in s._cols])
                return got[i][high]
            front = through(np.flatnonzero(~behind), lambda i, k: ends(i, k, 0), lambda i, k: ends(i, k, 1), *sieve)
            keep = np.sort(np.concatenate([np.flatnonzero(behind), front])) if behind.any() else front
        if not len(keep): return np.full(len(o), np.inf), np.full(len(o), -1), lambda t: np.zeros((len(t), 3))
        own = Tree(X, s.small[keep])
        if not scene.holes.images: dist, t = own.ray(o, d)
        else:
            if not hasattr(s, "mask"): s.mask, s.uv = (s.still_mask, s.still_uv[s.used]) if hasattr(s, "V") else (scene.masked(s.all), scene.uv[s.used])
            dist, t = scene.holes.ray(own, s.uv, s.mask[keep], o, d)
        return dist, np.where(t >= 0, keep[t], -1), lambda k: own.normal(np.searchsorted(keep, k))


def branch(rig, bone):
    ids = {rig.i[bone]}
    for j, p in enumerate(rig.p):
        if p in ids: ids.add(j)
    return ids


def held(frames):
    """手の近くまで来る、動く配置物"""
    world, plan, rig = frames.stage.world, frames.plan, frames.rig
    if not world: return []
    hands = [np.einsum("fij,fj->fi", plan.root[:, :3, :3], plan.P[rig.i[b]]) + plan.root[:, :3, 3] for b in ("Hand.L", "Hand.R") if b in rig.i]
    near = {}
    for f in range(plan.F):
        moved = world.update(f / plan.fps)
        for o in world.tracked:
            for n, a, b in o["spans"]:
                v = moved[n][a:b]
                for h in hands:
                    d = np.linalg.norm(np.maximum(np.maximum(v.min(0) - h[f], h[f] - v.max(0)), 0))
                    near[o["key"]] = min(near.get(o["key"], np.inf), d)
    return [k for k, d in near.items() if d <= NEAR_HAND]


def targets(scene, names=None):
    """names: face eyes hand.L hand.R prop:配置ID part:部品名。None なら顔・目・両手と、手に触れる配置物"""
    s, base, rig = scene, scene.f.stage.base, scene.f.rig
    auto = names is None
    if auto: names = ["face", "eyes", *(h for h in ("hand.L", "hand.R") if "Hand" + h[4:] in rig.i), *("prop:" + k for k in held(scene.f))]
    skin = base.face
    L = base.landmarks
    q = next(x for x in s.f.person if x.part is skin)
    c = skin.V[q.tri].mean(1)
    head = np.isin(heaviest(q), sorted(branch(rig, "Head")))
    brow = L["eye"][2] + .7 * (L["eye"][2] - L["mouth"][2])                           # まゆの高さ。前髪の下になる額は数えない
    front = head & (c[:, 0] > (L["head_center"][0] + L["eye"][0]) / 2) & (c[:, 2] > L["chin"][2]) & (c[:, 2] < brow)
    near = L["head_center"][0]
    features, ball = [], []                                                                       # 目・まつ毛・まゆ・口の中など、頭だけに付く顔の小物
    for p in base.parts.values():
        kinds = {getattr(m, "kind", None) for m in p.mats}
        if p is not skin and p.name in s.offset and kinds & {"iris", "sclera", "cornea", "glint"}: ball.append(p.T + s.offset[p.name])
        elif p is not skin and p.name in s.offset and (kinds & {"brow", "lash", "line", "lid_shade", "socket", "tongue", "teeth", "oral"} or p.name in base.helpers):
            features.append(p.T + s.offset[p.name])
    look = (rig.i["Head"], np.array([1., 0, 0]))
    out = []
    for name in dict.fromkeys(names):
        kind, _, key = name.partition(":")
        if name == "face":
            out.append(Target(name, "face", np.concatenate([q.tri[front] + s.offset[skin.name], *features, *ball]), forward=look))
        elif name == "eyes":
            eye = [t + s.offset[n] for n, t in pick(base, EYE) if n in s.offset]           # 目が顔と同じ部品の素体でも拾う
            if ball: eye = ball
            if not eye: raise ValueError("目の材質（iris・sclera）が見つかりません")
            lids = [q.tri[head & (c[:, 0] > near)] + s.offset[skin.name], *features]
            out.append(Target(name, "eyes", np.concatenate(eye), np.concatenate(lids), look))
        elif name in ("hand.L", "hand.R"):
            if "Hand" + name[4:] not in rig.i: raise ValueError(f"{name}: 手の骨がありません")
            pick_ = np.isin(s.bone, sorted(branch(rig, "Hand" + name[4:])))
            if not pick_.any(): raise ValueError(f"{name}: 手に付いて動く面がありません")
            out.append(Target(name, "hand", s.tri[pick_]))
        elif kind in ("prop", "part") and key:
            if kind == "prop":
                o = next((o for o in (s.f.stage.world.objects if s.f.stage.world else ()) if o["key"] == key), None)
                if o is None: raise ValueError(f"{name}: 配置物がありません")
                parts = {p.name: p for p in (*s.f.moving, *s.f.still)}
                tri = [(n, parts[n].T[(parts[n].T[:, 0] >= a) & (parts[n].T[:, 0] < b)]) for n, a, b in o["spans"]]
            else:
                p = next((p for p in (*base.parts.values(), *s.f.moving, *s.f.still) if p.name == key), None)
                if p is None: raise ValueError(f"{name}: 部品がありません")
                tri = [(key, p.T)]
            if any(n not in s.offset for n, _ in tri):                                  # 動かない物。毎コマ同じ点を使う
                all_ = {p.name: p for p in s.f.still}
                V, T, n0, uv, mask = [], [], 0, [], []
                for n, t in tri:
                    p = all_[n]
                    keep = np.ones(len(p.T), bool) if t is p.T or len(t) == len(p.T) else (p.T[:, 0] >= t.min()) & (p.T[:, 0] <= t.max())
                    V.append(p.V); T.append(t + n0); n0 += len(p.V)
                    uv.append(np.zeros((len(p.V), 2)) if p.uv is None else p.uv); mask.append(s.holes.faces(p)[keep])
                x = Target(name, kind, np.concatenate(T)); x.V = np.concatenate(V).astype(float)
                x.still_uv, x.still_mask = np.concatenate(uv).astype(float), np.concatenate(mask)
                out.append(x)
            else: out.append(Target(name, kind, np.concatenate([t + s.offset[n] for n, t in tri])))
        else: raise ValueError(f"対象 {name!r} は使えません。使えるのは face eyes hand.L hand.R prop:配置ID part:部品名")
    return out


def rays(view, proj, xy):
    """画面の位置 xy（−1〜1）を通る光線。近い面から始める"""
    inv = np.linalg.inv(np.asarray(proj, float) @ np.asarray(view, float))
    def plane(z):
        p = np.c_[xy, np.full(len(xy), z), np.ones(len(xy))] @ inv.T
        return p[:, :3] / p[:, 3:]
    o = plane(0.)
    d = plane(1.) - o
    return o, d / np.linalg.norm(d, axis=1, keepdims=True)


def look(scene, target, M, size, grid=GRID):
    """1コマ・1対象。見えている割合と、隠した部品"""
    view, proj, eye = scene.view, scene.proj, scene.eye
    V = getattr(target, "V", scene.V)
    if not len(target.points): return dict(state="対象面なし")
    if target.forward is not None:
        i, axis = target.forward
        a = M[i, :, :3] @ axis
        b = eye - V[target.points].mean(0)
        if a @ b < AWAY * np.linalg.norm(a) * np.linalg.norm(b): return dict(state="後ろ向き")
    h = np.c_[V[target.points], np.ones(len(target.points))] @ (np.asarray(proj, float) @ view).T
    h = h[h[:, 3] > .03]
    if not len(h): return dict(state="カメラの後ろ")
    p = h[:, :2] / h[:, 3:]
    lo, hi = np.maximum(p.min(0), -3), np.minimum(p.max(0), 3)                          # 画面の外も3倍まで見て、切れた割合を出す
    if (hi <= lo).any() or (hi <= -1).any() or (lo >= 1).any(): return dict(state="画面外")
    px = (hi - lo) * np.asarray(size) / 2
    n = np.maximum(np.ceil(px * grid / px.max()).astype(int), 2)
    x, y = [lo[k] + (hi[k] - lo[k]) * (np.arange(n[k]) + .5) / n[k] for k in (0, 1)]
    xy = np.stack(np.meshgrid(x, y), -1).reshape(-1, 2)
    o, d = rays(view, proj, xy)
    sieve = lo, hi, n
    dist, t, normal = target.ray(scene, V, o, d, sieve)
    on = (t >= 0) & (t < len(target.tri))
    on[on] = (normal(t[on]) * d[on]).sum(1) < 0                                         # 裏の面だけが見える所は数えない
    area = float(px.prod() / n.prod())
    inside = on & (np.abs(xy) < 1).all(1)
    r = dict(state="測定", pixels=round(float(inside.sum() * area), 1), in_frame=round(float(inside.sum() / max(on.sum(), 1)), 4))
    if not on.any(): return dict(state="カメラに向いた面なし")
    if not inside.any(): return dict(r, state="画面外")
    if r["pixels"] < SMALL: return dict(r, state="小さすぎる")
    if not hasattr(target, "self_"): target.self_ = np.zeros(len(scene.tri), bool) if hasattr(target, "V") else scene.among(target.all)
    scene.sieve, scene.skip = sieve, target.self_
    first, owner, bone = scene.first(o[inside], d[inside], np.maximum(lo, -1), np.minimum(hi, 1), h[:, 3].max() + .01)
    scene.sieve = scene.skip = None
    clear = first >= dist[inside] - 1e-5
    r["visible"] = round(float(clear.mean()), 4)
    hidden, blockers = ~clear, []
    for k in np.unique(owner[hidden]):
        m = hidden & (owner == k)
        b, c = np.unique(bone[m], return_counts=True)
        top = [scene.f.rig.names[j] for j in b[np.argsort(-c)] if j >= 0][:3]
        blockers.append(dict(part=scene.parts[k], share=round(float(m.sum() / len(m)), 4), **({"bones": top} if top else {})))
        if hasattr(scene, "actors"):
            blockers[-1]["actor"] = scene.actors[k]
    r["hidden_by"] = sorted(blockers, key=lambda q: -q["share"])[:5]
    return r


def visibility(frames, names=None, minimum=None, allow=(), every=1, grid=GRID, between=False):
    """本番カメラで全コマを測る。minimum: {対象: 割合}（hand・prop のように種類でも可）、allow: [(対象, 始め, 終わり)]"""
    minimum = dict(minimum or {})
    scene = Scene(frames)
    T = targets(scene, names)
    r = measure_targets(scene, T, minimum, allow, every, grid)
    if between: gaps(scene, T, r, allow, grid)
    return r


def screen(scene, V):
    """点 → 画面の範囲（低い所, 高い所）。カメラの後ろへ回った点は外す"""
    h = np.c_[V, np.ones(len(V))] @ (np.asarray(scene.proj, float) @ scene.view).T
    h = h[h[:, 3] > .03]
    p = h[:, :2] / h[:, 3:]
    return (p.min(0), p.max(0)) if len(p) else (np.full(2, np.nan), np.full(2, np.nan))


def gaps(scene, T, report, allow, grid):
    """コマの間。まず全部の真ん中を測り、見え方が変わる所と、画面を速く横切る物がある所を最大 FINE 等分まで細かくする"""
    F, plan, rig = scene.f, scene.f.plan, scene.f.rig
    rows, inside = {t.name: {} for t in T}, [f for a, n in F.shots for f in range(a, a + n - 1)]
    whole = {t["target"]: {r["frame"]: r for r in t["frames"]} for t in report["targets"]}
    need = {t["target"]: t["minimum"] for t in report["targets"]}
    # 物と手が、1コマで画面をどれだけ動くか。対象と物の小さい方の半分より大きければ、間を細かくする
    spans_ = [(o["key"], [(scene.offset[n] + a, scene.offset[n] + b) for n, a, b in o["spans"] if n in scene.offset]) for o in (F.stage.world.tracked if F.stage.world else ())]
    hand = [rig.i[b] for b in ("Hand.L", "Hand.R") if b in rig.i]
    def boxes(f):
        scene.update(f)
        out = {k: screen(scene, np.concatenate([scene.V[a:b] for a, b in z])) for k, z in spans_ if z}
        for i in hand:
            x = plan.root[f, :3, :3] @ plan.P[i, f] + plan.root[f, :3, 3]
            out[rig.names[i]] = screen(scene, x + np.array([[-.06, -.06, -.06], [.06, .06, .06], [.06, -.06, .06], [-.06, .06, -.06]]))
        return out, {t.name: screen(scene, getattr(t, "V", scene.V)[t.points]) for t in T if len(t.points)}
    cut, coarse, last = {}, [], None
    for f in inside:
        A = last[1] if last and last[0] == f else boxes(f)
        B = boxes(f + 1)
        last = f + 1, B
        n = 2
        for name, (lo, hi) in A[1].items():
            lo2, hi2 = B[1][name]
            size = np.nanmin([hi - lo, hi2 - lo2], 0)
            for k, (a, b) in A[0].items():
                a2, b2 = B[0][k]
                if not np.isfinite([a, b, a2, b2, lo, hi, lo2, hi2]).all(): continue
                if (np.minimum(a, a2) > np.maximum(hi, hi2)).any() or (np.maximum(b, b2) < np.minimum(lo, lo2)).any(): continue    # 対象の前を通らない
                move = np.abs((a2 + b2) - (a + b)) / 2 - np.abs((lo2 + hi2) - (lo + hi)) / 2
                n = max(n, int(np.ceil((np.abs(move) / np.maximum(.5 * np.minimum(size, b - a), 1e-4)).max())))
        if n > FINE: coarse.append(f)
        cut[f] = min(n, FINE)
    def measure(f, names):
        scene.update(f)
        M, _ = F.pose(f)
        for t in T:
            if t.name in names: rows[t.name][f] = dict(frame=round(float(f), 4), shot=F.shot(f), **look(scene, t, M, plan.size, grid))
    shown = lambda r: r["visible"] if r["state"] == "測定" else None
    for f in inside:
        k = 1
        while k < cut[f]: k *= 2
        k = min(k, FINE)
        for i in range(1, k): measure(f + i / k, need)
        todo = [(f + i / k, f + (i + 1) / k, n) for i in range(k) for n in need]
        while todo:                                                                    # 見え方が大きく変わる区間を、半分ずつ狭める
            split = {}
            for a, b, n in todo:
                if b - a <= 1 / FINE + 1e-9: continue
                at = lambda x: shown(whole[n].get(int(x)) if x == int(x) else rows[n].get(x)) if (x in rows[n] or (x == int(x) and int(x) in whole[n])) else None
                p, q = at(a), at(b)
                if p is None or q is None: continue
                if abs(p - q) > .1 or min(p, q) < need[n] + .1 and abs(p - q) > .02: split.setdefault((a, b), set()).add(n)
            todo = []
            for (a, b), names in split.items():
                m = (a + b) / 2
                measure(m, names)
                todo += [(x, y, n) for x, y in ((a, m), (m, b)) for n in names]
    for t in report["targets"]:
        n = t["target"]
        R = [rows[n][f] for f in sorted(rows[n])]
        done = [r for r in R if r["state"] == "測定"]
        covered = lambda f: any(k == n and a <= int(f) and int(np.ceil(f)) <= b for k, a, b in allow)
        low = [r for r in done if r["visible"] < t["minimum"]]
        fail = [r["frame"] for r in low if not covered(r["frame"])]
        under = {r["frame"] for r in t["frames"] if r["state"] == "測定" and r["visible"] < t["minimum"]}
        hidden = [f for f in fail if not {int(np.floor(f)), int(np.ceil(f))} & under]          # 両側のコマは見えているのに、間だけ隠れる所
        t["between"] = dict(samples=len(R), measured=len(done), failed=fail, only_between=hidden, worst=min(done, key=lambda r: r["visible"]) if done else None)
        if fail: t["result"] = FAIL
        elif coarse and t["result"] == PASS: t["result"] = NONE
        t["between_frames"] = [r for r in done if r["visible"] < t["minimum"] + .1]
    report["between"] = dict(intervals=len(inside), samples=sum(len(q) for q in rows.values()), finest=FINE, too_fast=coarse,
                             note="速く動く物があり、間の刻みが足りない区間は未測定" if coarse else None)
    if report["result"] != FAIL or any(t["result"] == FAIL for t in report["targets"]): report["result"] = overall(t["result"] for t in report["targets"])


def measure_targets(scene, T, minimum, allow, every, grid):
    frames = scene.f
    known = {t.name for t in T}
    bad = [k for k in minimum if k not in known | set(SEEN)] + [k for k, *_ in allow if k not in known]
    if bad: raise ValueError(f"対象にない名前です: {', '.join(bad)}")
    size, F = frames.plan.size, frames.plan.F
    rows = {t.name: [] for t in T}
    todo = sorted({*range(0, F, every), *(a for a, _ in frames.shots), F - 1})
    for f in todo:
        scene.update(f)
        M, _ = frames.pose(f)
        for t in T: rows[t.name].append(dict(frame=f, shot=frames.shot(f), **look(scene, t, scene.matrices[t.actor] if hasattr(t, "actor") else M, size, grid)))
    out = []
    for t in T:
        need = float(minimum.get(t.name, minimum.get(t.kind, SEEN[t.kind])))
        R = rows[t.name]
        ok_ = lambda f: any(k == t.name and a <= f <= b for k, a, b in allow)
        done = [r for r in R if r["state"] == "測定"]
        low = [r["frame"] for r in done if r["visible"] < need]
        fail = [f for f in low if not ok_(f)]
        missing = [r["frame"] for r in R if r["state"] != "測定"]
        worst = min(done, key=lambda r: r["visible"]) if done else None
        out.append(dict(target=t.name, minimum=need, result=FAIL if fail else PASS if done else NONE,
                        measured=len(done), not_measured=len(missing), unmeasured=spans(missing) if every == 1 else missing, reasons=sorted({r["state"] for r in R} - {"測定"}),
                        worst=worst, failed=spans(fail) if every == 1 else fail, allowed=[f for f in low if ok_(f)], frames=R))
    result = overall(t["result"] for t in out)
    if every > 1 and result == PASS: result = NONE                                      # 間引いた下見は、合格にしない
    return dict(result=result, every=every, targets=out,
                note=None if every == 1 else f"{every}コマおき。間のコマは未測定")


# ---- GLB ----
AX = np.eye(3)[[1, 2, 0]]           # 骨格 → GLB の軸の並べ替え


def write_glb(frames, path):
    """画面と同じ地面の高さを含めて人物GLBを書き出す"""
    from .. import export
    s, p = frames.stage, frames.plan
    P = p.P + p.root[None, :, :3, 3] / s.scale
    # 同じ素体を使う別の人物の衣装補正は、この動きの再生には要らない。
    keys = None
    if getattr(p, "battle", None) is not None:
        keys = {k for part in s.base.parts.values() for k in part.keys
                if not k.startswith("AFXF_Press_") or k in p.w or k in frames.driven}
    return export.glb(path, s.base, s.scale, [("movie", p.D, P, p.fps, p.w)], keys=keys, mode="replay")


def compare_glb(frames, path, limits=None):
    """GLB を読み直して、骨・表情の重み・全頂点を全コマで照合する"""
    lim = LIMIT | dict(limits or {})
    s, p, rig = frames.stage, frames.plan, frames.rig
    replay = Replay(path)
    events, count, structure = [], {}, []

    def event(kind, f, **q):
        count[kind] = count.get(kind, 0) + 1
        events.append(dict(kind=kind, frame=int(f), shot=frames.shot(f), **q))

    if replay.frames != p.F: structure.append(f"コマ数 {replay.frames}（計算は {p.F}）")
    elif np.abs(replay.times - np.arange(p.F) / p.fps).max() > 1e-4: structure.append("コマの時刻が計算と違います")
    lost = [n for n in rig.names if n not in replay.bones]
    if lost: structure.append(f"GLBに無い骨: {', '.join(lost[:10])}")
    helpers = set(getattr(s.base, "helpers", ()))
    want = {q.part.name: q for q in frames.person if q.part.name not in helpers}
    lost = [n for n in want if n not in replay.parts]
    if lost: structure.append(f"GLBに無い部品: {', '.join(lost[:10])}")
    extra = [n for n in replay.parts if n not in s.base.parts]
    if extra: structure.append(f"計算に無い部品: {', '.join(extra[:10])}")
    wrong = [n for n in want if n in replay.parts and len(replay.parts[n].V) != len(want[n].part.V)]
    if wrong: structure.append(f"頂点数が違う部品: {', '.join(wrong[:10])}")
    n = min(replay.frames, p.F)

    # 骨。付け根の世界の位置と、休止からの回転
    ids = [i for i, b in enumerate(rig.names) if b in replay.bones]
    at = [replay.bones.index(rig.names[i]) for i in ids]
    G = replay.matrices[:n, at].astype(float)
    H = rig.H[ids][:, [1, 2, 0]] * s.scale
    pos = np.einsum("fbij,bj->fbi", G[..., :3], H) + G[..., 3]
    pos = pos[..., [0, 2, 1]] * [1, -1, 1]
    ref = np.einsum("fij,bfj->fbi", p.root[:n, :3, :3], p.P[ids][:, :n]) + p.root[:n, None, :3, 3]
    ground = True
    if n and np.abs(pos - ref).max() > lim["bone_mm"] / 1000 and np.ptp(p.root[:n, 2, 3]) + abs(p.root[0, 2, 3]) > 1e-6:
        flat = ref - p.root[:n, None, :3, 3]                                           # 地面の高さを入れない書き出し（export --motion）
        if np.abs(pos - flat).max() < np.abs(pos - ref).max(): ref, ground = flat, False
    mm = m_to_mm(np.linalg.norm(pos - ref, axis=2))
    turn = angle(AX.T @ G[..., :3] @ AX, p.D[ids][:, :n].swapaxes(0, 1))
    finite = bool(np.isfinite(mm).all() and np.isfinite(turn).all())
    if not finite: structure.append("骨の値が有限ではありません")
    bad = ~((mm <= lim["bone_mm"]) & (turn <= lim["bone_deg"]))
    where = {i: k for k, i in enumerate(ids)}
    for f, k in np.argwhere(bad):
        a = rig.p[ids[k]]
        if a in where and bad[f, where[a]]: count["bone_follow"] = count.get("bone_follow", 0) + 1       # 親に付いて動いただけの骨
        else: event("bone", f, bone=rig.names[ids[k]], mm=round(float(mm[f, k]), 4), deg=round(float(turn[f, k]), 4))

    # 表情の重み。0.0001 以下は描画でも GLB でも掛けない
    values = {k: np.array(v[:p.F], float) for k, v in frames.driven.items()}
    for k, v in p.w.items(): values[k] = values.get(k, 0.) + np.broadcast_to(np.ravel(v), (p.F,))
    peak_w = 0.
    for name, q in want.items():
        if name not in replay.parts: continue
        have = {k: replay.weights[name][:n, j] for j, k in enumerate(replay.parts[name].keys)}
        for k in q.part.keys:
            v = values.get(k, np.zeros(p.F))[:n]
            v = np.where(np.abs(v) > 1e-4, v, 0.)
            if k not in have:
                if v.any(): structure.append(f"{name}: 使っている表情 {k} がGLBにありません")
                continue
            e = np.abs(have[k] - v)
            peak_w = max(peak_w, float(e.max(initial=0)))
            for f in np.flatnonzero(~(e <= lim["weight"])):
                event("weight", f, part=name, key=k, glb=round(float(have[k][f]), 5), engine=round(float(v[f]), 5))

    # 変形後の表面。GLB の重みと行列を、部品ごとに疎行列でまとめて掛ける
    fast = {}
    for name in want:
        if name not in replay.parts or name in wrong: continue
        J, W = replay.skin[name]
        fast[name] = csr_matrix((W.astype(float).ravel(), np.asarray(J, np.int32).ravel(), np.arange(0, W.size + 1, W.shape[1])), shape=(len(W), len(replay.bones)))

    def again(f):
        M = replay.matrices[f].astype(float).reshape(-1, 12)
        for name, w in fast.items():
            part = replay.parts[name]
            v = np.array(part.V, float)
            for q, d in zip(replay.weights[name][f], part.keys.values()):
                if q: v += q * d
            m = (w @ M).reshape(-1, 3, 4)
            yield name, (np.einsum("nij,nj->ni", m[:, :, :3], v) + m[:, :, 3])[:, [0, 2, 1]] * [1, -1, 1]
    best = {name: (-1., 0, 0) for name in want if name in replay.parts and name not in wrong}
    video = []

    def compare(f):
        """1コマ分の、部品ごとの (ずれ mm, 頂点, 許容を超えた数)。コマどうしは独立なので並べて計算する"""
        mine = dict(zip(frames.names, frames.vertices(f, video=False)))
        drop, out = p.root[f, :3, 3] if not ground else 0., {}
        for name, x in again(f):
            e = np.linalg.norm(x - (mine[name] - drop), axis=1)
            i = int(e.argmax())
            v = m_to_mm(float(e[i])) if np.isfinite(e).all() else np.inf
            out[name] = v, i, 0 if v <= lim["surface_mm"] else int((~(e <= lim["surface_mm"] / 1000)).sum())
        return out
    from ..motion_studio.pierce_state import spread
    for f, got in enumerate(spread(compare, range(n))):
        for name in best:
            v, i, over = got[name]
            if v > best[name][0]: best[name] = (v, f, i)
            if not v <= lim["surface_mm"]:
                event("surface", f, part=name, vertex=i, mm=round(v, 4), count=over)
        if any(p.shots[frames.shot(f)].get(k) for k in ("foreshorten", "stretch", "smear")):
            a, b = frames.pose(f)[0], frames.pose(f, video=False)[0]
            H1 = np.c_[rig.H, np.ones(len(rig.H))]
            d = np.linalg.norm(np.einsum("bij,bj->bi", a - b, H1), axis=1)
            video.append((m_to_mm(float(d.max())), f, rig.names[int(d.argmax())]))
    worst = max(best.items(), key=lambda x: x[1][0], default=None)
    rank = dict(bone=0, weight=1, surface=2)
    size = lambda q: -max(q.get("mm", 0), 0 if q["kind"] != "weight" else abs(q["glb"] - q["engine"]))
    events.sort(key=lambda q: (rank[q["kind"]], size(q)))
    kept = [q for k in rank for q in [e for e in events if e["kind"] == k][:LISTED // 3]]
    result = FAIL if structure or events else PASS if n and best else NONE
    return dict(result=result, path=str(path), frames=n, bones=len(ids), parts=len(best), vertices=int(sum(len(want[k].part.V) for k in best)),
                limits=lim, ground=ground, structure=structure, counts=count, bad_frames=spans([q["frame"] for q in events]),
                max=dict(bone_mm=float(mm.max(initial=0)), bone_deg=float(turn.max(initial=0)), weight=peak_w,
                         surface=dict(mm=worst[1][0], part=worst[0], frame=worst[1][1], vertex=worst[1][2]) if worst else None),
                per_part={k: dict(mm=round(v[0], 6), frame=v[1], vertex=v[2]) for k, v in best.items()}, events=kept,
                video_only=dict(reason=("遠近の誇張・のび縮み・スミア変形は映像だけに掛かり、GLBには入らない" if any(q.get("stretch") or q.get("smear") for q in p.shots) else "遠近の誇張は映像だけに掛かり、GLBには入らない"), max_mm=round(max(video)[0], 3), frame=max(video)[1], bone=max(video)[2],
                                frames=spans([f for _, f, _ in video])) if video else None,
                helpers=sorted(helpers)), replay


# ---- 図 ----
YAWS = ((0, "正面"), (45, "斜め"), (90, "本人の左"), (180, "後ろ"))


def hidden_map(frames, name, f, img):
    """本番の絵に、見えている面を緑、隠れている面を赤で重ねる"""
    s = Scene(frames)
    t = targets(s, [name])[0]
    s.update(f)
    view, proj = s.view, s.proj
    h, w = img.shape[:2]
    y, x = np.indices((h, w))
    xy = np.stack([(x + .5) / w * 2 - 1, 1 - (y + .5) / h * 2], -1).reshape(-1, 2)
    o, d = rays(view, proj, xy)
    V = getattr(t, "V", s.V)
    dist, k, normal = t.ray(s, V, o, d)
    on = (k >= 0) & (k < len(t.tri))
    on[on] = (normal(k[on]) * d[on]).sum(1) < 0
    clear = on.copy()
    if on.any(): clear[on] = s.first(o[on], d[on], np.array([-1, -1]), np.array([1, 1]), np.inf)[0] >= dist[on] - 1e-5
    out = img[..., :3].astype(float).reshape(-1, 3)
    out[clear] = out[clear] * .55 + np.array([40, 200, 90]) * .45
    out[on & ~clear] = out[on & ~clear] * .35 + np.array([255, 40, 40]) * .65
    return out.reshape(h, w, 3).astype(np.uint8)


def pictures(frames, out, report, replay=None, extra=(), count=3):
    """異常のコマと、いちばん悪いコマの比較図。戻り値：{図の名前: パス}"""
    from ..core.render import Renderer, orbit, save
    from ..stage import grid, label
    s, p, R = frames.stage, frames.plan, frames.stage.R
    if R is None: raise ValueError("図には描画つきの Stage が必要です")
    vis, glb = report.get("visibility"), report.get("glb")
    want = [int(f) for f in extra]
    if glb:
        want += [q["frame"] for q in glb["events"][:1]]
    hid = sorted((t for t in (vis or {}).get("targets", ()) if t["worst"]), key=lambda t: (t["result"] != FAIL, t["worst"]["visible"] - t["minimum"]))
    want += [t["worst"]["frame"] for t in hid[:2]]
    if glb and glb["max"]["surface"]: want.append(glb["max"]["surface"]["frame"])
    want = list(dict.fromkeys(want or [p.F // 2]))[:max(count, len(extra))]
    files = {}
    look_ = lambda k: dict(s.look, preset=k)
    toon = s.look["preset"] if s.look["preset"] != "clay" else "toon"
    G = Renderer() if replay else None
    try:
        for f in want:
            f = int(f)
            # 4方向 ×（エンジン・GLB）×（色・無地）。背景を隠し、同じカメラと光で描く
            s.draw(p, f, (320, 180))
            world = [q.name for q in s.world.parts] if s.world else []
            for n in world: R.show(n, False)
            at = p.A["hips"][f] * [1, 1, 0] + [0, 0, p.root[f, 2, 3] + s.spec["character"]["body"]["height"] * .52]
            head = s.point(p, f, "head_center")
            if G and f < replay.frames: replay.show(G, f)
            rows = []
            for who, r in (("エンジン", R), ("GLB再読込", G if G and f < replay.frames else None)):
                if r is None: continue
                for preset, kind in ((toon, "色"), ("clay", "無地")):
                    row = []
                    for yaw, jp in YAWS:
                        _, v = orbit(at, yaw, 4, 4.3 * s.spec["character"]["body"]["height"] / 1.58)
                        row.append(label(r.frame(v, perspective(28, .75), s.sky, look_(preset), (300, 400), head=head, focus=p.A["body"][f]).copy(), f"{who} {kind} {jp} {f}"))
                    rows.append(row)
            files[f"views_{f:04d}"] = _save(save, out / f"views_{f:04d}.png", grid(rows))
            for n in world: R.show(n, True)
            # 本番カメラの連番。カットをまたがない
            a, n = frames.shots[frames.shot(f)]
            seq = [g for g in range(f - 2, f + 3) if a <= g < a + n]
            w = 360
            small = (w, int(round(w * p.size[1] / p.size[0] / 2)) * 2)
            rows = [[label(s.draw(p, g, small, look_(k)).copy(), f"{jp} {g}") for g in seq] for k, jp in ((toon, "本番 色"), ("clay", "本番 無地"))]
            if G:
                row = []
                for g in seq:
                    if g >= replay.frames: continue
                    replay.show(G, g)
                    view, proj, _ = frames.camera(g)
                    row.append(label(G.frame(view, proj, s.sky, look_("clay"), small, head=s.point(p, g, "head_center"), focus=p.A["body"][g]).copy(), f"GLB 無地 {g}"))
                if row: rows.append(row)
            files[f"sequence_{f:04d}"] = _save(save, out / f"sequence_{f:04d}.png", grid(rows))
        cells = []
        for t in hid[:6]:
            f = t["worst"]["frame"]
            img = hidden_map(frames, t["target"], f, s.draw(p, f, (480, int(round(240 * p.size[1] / p.size[0])) * 2)).copy())
            by = "、".join(f"{q['part']} {q['share']:.0%}" for q in t["worst"]["hidden_by"][:2])
            cells.append(label(img, f"{t['result']} {t['target']} {f} 見えている {t['worst']['visible']:.0%}\n{by}"))
        if cells: files["hidden"] = _save(save, out / "hidden.png", grid([cells[i:i + 2] for i in range(0, len(cells), 2)]))
    finally:
        if G: G.clear()
    return files


def scene_pictures(F, out, report, file, replay, extra=(), count=3):
    """本番カメラで、エンジンの絵と場面GLBを読み直した絵を並べる。異常のコマと、カットごとの真ん中"""
    from ..core.render import Renderer, save
    from ..stage import grid, label
    s, p = F.stage, F.plan
    want = [*extra, *report["bad_frames"][:1], *(q["frame"] for q in report["person"]["events"][:1] if "frame" in q), *(a + n // 2 for a, n in F.shots)]
    want = [int(f) for f in dict.fromkeys(want)][:max(count, len(extra))]
    size = (480, int(round(240 * p.size[1] / p.size[0])) * 2)
    G, rows = Renderer(), []
    fov = file.fov(p.F, p.fps)
    try:
        for f in want:
            file.show(G, f, p.fps); replay.show(G, f)
            M = file.nodes.world(file.camera, np.array([f / p.fps]))[0]
            V = np.eye(4)
            V[:3, :3] = (R_GLB_WORLD @ M[:3, :3]).T
            V[:3, 3] = -V[:3, :3] @ (R_GLB_WORLD @ M[:3, 3])
            rows.append([label(s.draw(p, f, size).copy(), f"エンジン {f}"),
                         label(G.frame(V, perspective(float(fov[f]), size[0] / size[1]), s.sky, dict(s.look, preset="toon" if s.look["preset"] == "clay" else s.look["preset"]), size, head=s.point(p, f, "head_center"), focus=p.A["body"][f]).copy(), f"場面GLB {f}")])
    finally: G.clear()
    return {"scene": _save(save, out / "scene.png", grid(rows))}


def _save(save, path, a):
    if path.is_symlink() or path.exists(): raise FileExistsError(f"比較図の出力先が使用中です: {path}")
    save(path, a)
    return str(path)


def looks(path, base, r):
    """GLB の材質（色・画像・透明な部分）の照合を、compare_glb の結果へ足す"""
    from ..core.glb import Glb
    L = person_looks(Glb(path), base)
    r["materials"] = dict(checked=L.seen, image=round(L.worst, 2), holes=sum(cut for _, _, cut in L.done))
    if L.events:
        r["result"], r["counts"]["material"] = FAIL, len(L.events)
        r["events"] = L.events[:LISTED // 3] + r["events"]


def scene(F, out, path=None, limits=None):
    """場面GLBを書き出して読み直し、背景・カメラ・灯りと、中の人物を照合する"""
    from .. import scene_glb
    s = F.stage
    if not s.world: raise ValueError("場面GLBの照合には、背景のある作品が必要です")
    if path is None:
        path = out / "scene.glb"
        if path.is_symlink() or path.exists(): raise FileExistsError(f"場面の出力先が使用中です: {path}")
        scene_glb.write(path, s, motion=True)
    r, file = compare_scene(s, F.plan, path, limits)
    # 指定された人物GLBや、利用者の同名ファイルに一時抽出先を重ねない。
    with TemporaryDirectory(dir=out, prefix=".halo-person-") as tmp:
        one = person_file(path, Path(tmp) / "scene_person.glb")
        r["person"], replay = compare_glb(F, one)
        looks(one, s.base, r["person"])
    r["person"]["path"] = str(path)
    r["result"] = overall((r["result"], r["person"]["result"]))
    return r, file, replay


def match(stage, plan, out, names=None, minimum=None, allow=(), glb=None, frames=(), images=True, every=1, limits=None, parts=("visibility", "glb"), between=False, *, save_report=False):
    """計算 → 書き出し → 再読込 → 比較図。戻り値は report（JSON にそのまま書ける）。glb: 既にある人物GLBを調べるとき。
    parts に scene を足すと場面GLB、between=True でコマの間も調べる"""
    if stage.base is None: raise ValueError("人物のいる作品を指定してください")
    if every < 1: raise ValueError("every は1以上です")
    if any(not 0 <= f < plan.F for f in frames): raise ValueError(f"コマ番号は 0〜{plan.F - 1} です")
    out = Path(out)
    if out.is_symlink() or (hasattr(out, "is_junction") and out.is_junction()):
        raise ValueError(f"照合の出力先にリンクは使えません: {out}")
    out.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=out, prefix=".halo-match-") as tmp:
        staged = Path(tmp)
        r = _measure(stage, plan, staged, names, minimum, allow, glb, frames, images, every, limits, parts, between)
        _publish_match(staged, out, r, glb, save_report)
        return r


def _publish_match(staged, out, r, glb, save_report):
    """既存の出力と同名なら、今回の図・GLB・報告をまとめて別の場所へ出す。"""
    from ..portable import _publish
    names = [Path(p).name for p in r.get("images", {}).values()]
    if "glb" in r and glb is None: names.append("person.glb")
    if "scene" in r: names.append("scene.glb")
    if save_report: names.append("match.json")
    if not names: return
    dest = out
    number = 1
    if any((out / name).is_symlink() or (out / name).exists() for name in names):
        while True:
            number += 1
            dest = out / f"match-{number}"
            try:
                dest.mkdir()
                break
            except FileExistsError:
                continue
    try:
        if "glb" in r and glb is None: r["glb"]["path"] = str(dest / "person.glb")
        if "scene" in r:
            r["scene"]["path"] = r["scene"]["person"]["path"] = str(dest / "scene.glb")
        for key, path in r.get("images", {}).items():
            r["images"][key] = str(dest / Path(path).name)
        if save_report:
            from ..cli import write
            write(staged / "match.json", r)
            r["report"] = str(dest / "match.json")
        _publish(staged, {dest / name: None for name in names}, {})
    except BaseException:
        if dest != out:
            try: dest.rmdir()  # 別の保存が届いていたらそのまま残す
            except OSError: pass
        raise


def _measure(stage, plan, out, names, minimum, allow, glb, frames, images, every, limits, parts, between):
    F, t = Frames(stage, plan), time.time()
    r = dict(frames=plan.F, fps=plan.fps, size=list(plan.size), cuts=F.shots, not_tested=list(OUTSIDE), seconds={})
    replay = None
    if "visibility" in parts:
        r["visibility"] = visibility(F, names, minimum, allow, every, between=between)
        if not between: r["not_tested"].append("コマの間の見え隠れ（--between）")
        r["seconds"]["visibility"] = round(time.time() - t, 1); t = time.time()
    else: r["not_tested"].append("本番カメラでの隠れ")
    if "glb" in parts:
        if glb is None:
            glb = out / "person.glb"
            write_glb(F, glb)
        r["glb"], replay = compare_glb(F, glb, limits)
        looks(glb, stage.base, r["glb"])
        r["seconds"]["glb"] = round(time.time() - t, 1); t = time.time()
    else: r["not_tested"].append("GLBの再読込")
    file = None
    if "scene" in parts:
        r["scene"], file, z = scene(F, out)
        replay = replay or z
        r["seconds"]["scene"] = round(time.time() - t, 1); t = time.time()
    else: r["not_tested"].append("場面GLBの背景・カメラ・灯り（--scene）")
    r["result"] = overall(r[k]["result"] for k in ("visibility", "glb", "scene") if k in r) if {"visibility", "glb"} <= set(parts) else (
        FAIL if any(r[k]["result"] == FAIL for k in parts) else NONE)
    if images:
        r["images"] = pictures(F, out, r, replay, frames)
        if file: r["images"] |= scene_pictures(F, out, r["scene"], file, z, frames)
        r["seconds"]["images"] = round(time.time() - t, 1)
    else: r["not_tested"].append("比較図")
    r["ok"] = r["result"] == PASS
    return r


def brief(r):
    """標準出力に返す要点。コマごとの値は JSON に残す"""
    skipped = [r.get("visibility", {}).get("note"), r.get("visibility", {}).get("between", {}).get("note")]
    q = dict(ok=r["ok"], checked=True, scope="output-match", result=r["result"], quality="未確認", frames=r["frames"])
    if "visibility" in r:
        q["visibility"] = [dict({k: t[k] for k in ("target", "result", "minimum", "measured", "unmeasured", "failed")}, reasons=t["reasons"],
                                worst={k: t["worst"][k] for k in ("frame", "shot", "visible", "hidden_by")} if t["worst"] else None,
                                **({"between": {k: t["between"][k] for k in ("samples", "failed", "only_between")}} if "between" in t else {})) for t in r["visibility"]["targets"]]
    if "glb" in r:
        g = r["glb"]
        q["glb"] = {k: g[k] for k in ("result", "path", "structure", "max", "counts", "bad_frames", "video_only")} | dict(events=g["events"][:8])
    if "scene" in r:
        g = r["scene"]
        q["scene"] = {k: g[k] for k in ("result", "path", "structure", "pieces", "max", "counts", "video_only")} | dict(bad_frames=spans(g["bad_frames"]), events=g["events"][:8], person={k: g["person"][k] for k in ("result", "structure", "max", "counts")} | dict(events=g["person"]["events"][:4]))
    return q | dict(images=r.get("images", {}), not_tested=[*r["not_tested"], *filter(None, skipped)], seconds=r["seconds"])


def command(a):
    from ..cli import load, person
    from ..drawn import Stage
    folder, spec = load(a.project)
    movie = person(spec)["movie"]
    if not movie or not movie["shots"]: raise ValueError("movie.shots が必要です")
    minimum = {}
    for x in a.min:
        k, _, v = x.rpartition("=")
        try: v = float(v)
        except ValueError: v = -1.
        if not k or not 0 <= v <= 1: raise ValueError(f"--min {x!r}: 対象=0〜1 で書いてください（例 hand=0.1）")
        minimum[k] = v
    allow = []
    for x in a.allow:
        k, _, v = x.partition("@")
        lo, _, hi = v.partition("-")
        if v and not (lo.isdigit() and (hi or lo).isdigit()): raise ValueError(f"--allow {x!r}: 対象@始め-終わり で書いてください（例 hand.L@0-23）")
        allow.append((k, int(lo) if v else 0, int(hi or lo) if v else 10 ** 9))
    stage = Stage(spec, folder, plan_only=not a.images)
    plan = stage.plan(movie["shots"], movie["fps"], tuple(movie["size"]))
    out = Path(a.out) if a.out else folder / "match"
    r = match(stage, plan, out, a.target or None, minimum, allow, a.glb, a.frame, a.images, a.every, parts=("visibility", "glb", *(["scene"] if a.scene else [])), between=a.between, save_report=True)
    return brief(r) | dict(report=r["report"])


def register(add):
    import argparse
    x = add("output-match", command, "本番カメラでの顔・手・持ち物の隠れと、人物GLBの再読込を全コマで照合する")
    x.add_argument("--target", action="append", help="face eyes hand.L hand.R prop:配置ID part:部品名（既定は顔・目・両手と手に触れる配置物）")
    x.add_argument("--min", action="append", default=[], metavar="対象=割合", help="見えていてほしい割合。例 hand=0.1")
    x.add_argument("--allow", action="append", default=[], metavar="対象@始め-終わり", help="意図して隠す通しコマ（0始まり）。記録には残す")
    x.add_argument("--glb", help="既にある人物GLBを調べる。省くと今の動きを書き出して調べる")
    x.add_argument("--frame", type=int, action="append", default=[], help="比較図に必ず入れる通しコマ")
    x.add_argument("--every", type=int, default=1, help="隠れを何コマおきに測るか（既定1＝全コマ）")
    x.add_argument("--between", action="store_true", help="コマの間の見え隠れも測る（1コマを2〜8つに分ける）")
    x.add_argument("--scene", action="store_true", help="背景・カメラ・灯りを含む場面GLBも書き出して照合する")
    x.add_argument("--images", action=argparse.BooleanOptionalAction, default=True, help="比較図を出す")
    x.add_argument("--out", help="出力フォルダ（既定は作品の match）。同名のファイルがあれば、その中の match-2 以降にまとめて保存")
