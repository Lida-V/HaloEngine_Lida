# Copyright (c) 2026 Lida
"""VX34 エンジンで作ったモデルを、技の立体に使う。降らせる・並べる・床からせり上げる・砕く。

"model": {"kind":"歯車", "aim":"up", "spin":[.2,.2], "appear":"rise", "break":{"at":1.2,"pieces":40}}

kind は assets/models の名前か、モデルの設計 JSON のパス。大きさは粒の width（いちばん長い辺の半分 m）。
aim    tumble 転がる / up 立てたまま / path 飛ぶ向き / out 発生源から外へ / in 内へ
point  aim が向ける、モデルの側の向き（剣なら刃先の [0,0,1]）。pivot は粒の位置に来る所（center / base / [x,y,z]、長い辺の半分が1）
appear・vanish  scale 大きさ / rise（sink）床から / melt 光る縁で溶ける / none
finish 質感の名前（FINISH）。clear 透け・bend 屈折・haze 曇り・depth 色の深さ・split 虹・inner 中の光・reflect 映り込み・metal 金属らしさ・tone なめらかさ で、くっきりした絵柄から結晶まで行き来できる
clear_parts  部品の名前ごとの透けやすさ {"刃":1,"軸":.3}。書かない部品は1。金属は名指しか metal:0 で透ける
break  砕く。at は生まれてからの秒か "floor"（床に着いた瞬間）
画面は engine/vfx.hlsl の VfxModelVS・VfxModelPS、透過シートは faces() が同じ動きで描く。"""
from functools import lru_cache
from pathlib import Path
import numpy as np
from ..core.geom import ROOT, lin
from . import blob

BASE = 32                                                # これ以上の番号が自作モデル。描画の置き場は native.py が割り当てる
AIM = ("tumble", "up", "path", "out", "in")
APPEAR, VANISH = ("scale", "rise", "melt", "none"), ("scale", "sink", "melt", "none")
DEFAULT = dict(aim="tumble", turn=[0, 0, 0], point=[0, 0, 1], pivot="center", yaw=[0, 360], lean=[0, 0], spin=[.3, .9], spin_axis=[0, 0, 1],
               appear="scale", appear_time=.2, vanish="scale", vanish_time=.3, edge=.12, light=0., flash=0., rim=.35, orbit=0., ink=1.2, ink_color="#1c1a2c",
               gloss=.5, shade=[.52, .50, .68], vary=.0, detail=3600)
NUMBERS = dict(turn=3, point=3, spin_axis=3, scatter=3, appear_time=(0, 10), vanish_time=(0, 10), edge=(0, 1), light=(0, 1), flash=(0, 10), rim=(0, 2),
               ink=(0, 6), orbit=(-10, 10), gloss=(0, 2), vary=(0, 1), detail=(60, 9000),
               clear=(0, 1), bend=(-.6, .6), haze=(0, 1), depth=(0, 3), split=(0, 1), inner=(0, 3), reflect=(0, 2), tone=(-1, 1), metal=(-1, 1))
# VX38 質感。値はどれも上書きでき、間の表現も作れる。clear を0にすれば、透けずに質感だけが変わる
FINISH = {"そのまま": {},
          "なめらか": dict(tone=1., ink=.5, gloss=.8, reflect=.35),
          "結晶": dict(clear=.9, bend=.16, depth=.6, split=.6, inner=.3, reflect=1., tone=1., ink=0, gloss=1.4, rim=.6),
          "ガラス": dict(clear=.96, bend=.10, depth=.22, split=.25, reflect=1., tone=1., ink=0, gloss=1.5, rim=.25),
          "すりガラス": dict(clear=.88, bend=.05, haze=.55, depth=.4, inner=.15, reflect=.5, tone=1., ink=0, gloss=.4, rim=.4),
          "氷": dict(clear=.8, bend=.12, haze=.18, depth=.5, split=.2, inner=.6, reflect=.8, tone=1., ink=0, gloss=1.2, rim=.7),
          "水": dict(clear=.95, bend=.22, depth=.35, split=.1, reflect=.9, tone=1., ink=0, gloss=1.6, rim=.2),
          "光の結晶": dict(clear=.7, bend=.1, depth=.3, split=.9, inner=1.3, reflect=.6, tone=1., ink=0, gloss=1.2, rim=1.1),
          "磨いた金属": dict(metal=1., tone=1., ink=0, gloss=1.6, reflect=1., rim=.5)}
LOOK = dict(clear=0., bend=.1, haze=0., depth=.5, split=0., inner=0., reflect=0., tone=-1., metal=-1.)
DEFAULT |= LOOK | dict(finish="そのまま", clear_parts={})
RANGES = dict(yaw=(-720, 720), lean=(0, 180), spin=(-20, 20))
BREAK = dict(at=1., pieces=36, speed=[1.2, 4.], push=[0, 0, 1.2], source=[0, 0, 0], wave=.06, spin=[.4, 2.], gravity=9.8, drag=.6, bounce=.28, inherit=.35,
             inside="#6a5f78", heat=0., seed=3)
BREAK_NUMBERS = dict(pieces=(2, 160), push=3, source=3, wave=(0, 5), gravity=(-50, 50), drag=(0, 30), bounce=(0, 1), inherit=(0, 2), heat=(0, 4), seed=(0, 9999))
SHARED = ("scatter",)


def names():
    """assets/models にある、名前だけで呼べるモデル"""
    from unicodedata import normalize
    return tuple(sorted(normalize("NFC", p.stem) for p in (ROOT/"assets/models").glob("*.json")))


def find(kind, folders=()):
    """名前かパス → 設計 JSON。無ければ None"""
    if not isinstance(kind, str) or not kind.strip() or "\0" in kind:
        return None
    if not kind.endswith(".json"):
        from unicodedata import normalize
        want = normalize("NFC", kind)
        return next((p for p in (ROOT/"assets/models").glob("*.json") if normalize("NFC", p.stem) == want), None)
    path = Path(kind)
    tries = [path] if path.is_absolute() else [*(Path(f)/path for f in folders), ROOT/path]
    return next((p for p in tries if p.is_file()), None)


def settle(d, folder):
    """設計を読んだとき、モデルのパスを、作品を移しても読める形（エンジンからの相対か絶対）に直す"""
    folder = Path(folder).resolve()
    for q in d.get("layers", []) if isinstance(d, dict) else []:
        m = q.get("model") if isinstance(q, dict) else None
        k = m.get("kind") if isinstance(m, dict) else None
        if isinstance(k, str) and k.endswith(".json"):
            p = find(k, [folder, *list(folder.parents)[:2]])
            if p:
                p = p.resolve()
                m["kind"] = p.relative_to(ROOT.resolve()).as_posix() if p.is_relative_to(ROOT.resolve()) else p.as_posix()
    return d


def get(m, k):
    if k not in m and m.get("kind") == "blob" and k in blob.DEFAULT:
        return blob.DEFAULT[k]
    return m[k] if k in m else FINISH.get(m.get("finish"), {}).get(k, DEFAULT[k])


def check(q, path):
    from . import fields, number
    import re
    m = q["model"]
    p = path+".model"
    if m["kind"] == "blob":                              # VX38 粒どうしがつながる塊
        return blob.check(q, path)
    if find(m["kind"]) is None:
        from .model import KINDS
        raise ValueError(f"{p}.kind {m['kind']!r} がありません。{' / '.join((*KINDS, *names()))} か、モデルの設計 JSON のパス")
    pair = lambda v, lo, hi: isinstance(v, list) and len(v) == 2 and all(number(x, lo, hi) for x in v) and v[0] <= v[1]
    fields(m, NUMBERS, ["kind", "aim", "pivot", "appear", "vanish", "ink_color", "shade", "break", "finish", "clear_parts", *RANGES], p)
    if get(m, "finish") not in FINISH:
        raise ValueError(f"{p}.finish は {' / '.join(FINISH)}。値を1つずつ書いて、自分の質感にもできます")
    v = get(m, "clear_parts")
    if not isinstance(v, dict) or not all(isinstance(k, str) and k and number(x, 0, 1) for k, x in v.items()):
        raise ValueError(f"{p}.clear_parts は {{部品の名前: 0〜1}}")
    have = parts(m["kind"])
    lost = [k for k in v if not any(n.startswith(k) for n in have)]
    if lost:
        raise ValueError(f"{p}.clear_parts の {lost[0]} に当たる部品がありません。あるのは {' / '.join(dict.fromkeys(have))}")
    for k, have in (("aim", AIM), ("appear", APPEAR), ("vanish", VANISH)):
        if get(m, k) not in have:
            raise ValueError(f"{p}.{k} は {' / '.join(have)}")
    for k, limit in RANGES.items():
        if not pair(get(m, k), *limit):
            raise ValueError(f"{p}.{k} は [最小,最大]、範囲は {limit}")
    for k in ("point", "spin_axis"):
        if not any(get(m, k)):
            raise ValueError(f"{p}.{k} はゼロ以外の向き")
    v = get(m, "pivot")
    if v not in ("center", "base") and not (isinstance(v, list) and len(v) == 3 and all(number(x, -3, 3) for x in v)):
        raise ValueError(f"{p}.pivot は center / base / [x,y,z]（長い辺の半分が1）")
    s = get(m, "shade")
    if not (isinstance(s, list) and len(s) == 3 and all(number(x, 0, 1) for x in s)):
        raise ValueError(f"{p}.shade は陰で掛ける色 [r,g,b] 0〜1")
    if type(get(m, "detail")) is not int:
        raise ValueError(f"{p}.detail は三角の数の目安（整数）")
    colors = [(p+".ink_color", get(m, "ink_color"))]
    if "break" in m:
        b = m["break"]
        fields(b, BREAK_NUMBERS, ["at", "speed", "spin", "inside"], p+".break")
        b = BREAK | b
        if b["at"] != "floor" and not number(b["at"], 0, 60):
            raise ValueError(f"{p}.break.at は生まれてからの秒か floor")
        if b["at"] == "floor" and "floor" not in q:
            raise ValueError(f"{p}.break.at を floor にするには、層に床の高さ floor が要ります")
        if type(b["pieces"]) is not int or type(b["seed"]) is not int:
            raise ValueError(f"{p}.break.pieces・seed は整数")
        for k, limit in (("speed", (0, 60)), ("spin", (0, 20))):
            if not pair(b[k], *limit):
                raise ValueError(f"{p}.break.{k} は [最小,最大]、範囲は {limit}")
        colors.append((p+".break.inside", b["inside"]))
    for name, c in colors:
        if not isinstance(c, str) or not re.fullmatch("#[0-9a-fA-F]{6}", c):
            raise ValueError(f"{name} は #RRGGBB")


# ---- 形
def _unit(a):
    return a/np.maximum(np.linalg.norm(a, axis=-1, keepdims=True), 1e-12)


def _texel(m, uv):
    t = np.asarray(m.texture)
    h, w = t.shape[:2]
    x, y = (np.floor(uv[:, 0] % 1*w).astype(int) % w, np.floor(uv[:, 1] % 1*h).astype(int) % h)
    return (t[y, x, :3]/255.)**2.2


def _soup(path):
    """三角ごとの角 (m,3,9)［位置・向き・線形色］、印（光る量・金属）、材質の番号"""
    from .. import poly
    A, F, G, k, names_ = [], [], [], 0, []
    for p in poly.build(path):
        N = p.N if p.N is not None and len(p.N) == len(p.V) else np.zeros_like(p.V)
        for i, m in enumerate(p.mats):
            t = p.T[p.mat == i] if p.mat is not None else p.T
            if not len(t) or not m.visible:
                continue
            c = np.ones((len(p.V), 3))*np.asarray(m.color, float)
            if m.vcol and p.col is not None:
                c = c*p.col
            if m.texture is not None and p.uv is not None:
                c = c*_texel(m, np.asarray(p.uv, float))
            metal = m.metal if m.metal is not None else float(m.role == "metal")
            A.append(np.concatenate([p.V, N, c], 1)[t])
            F.append(np.full(len(t), min(3, round(2*float(m.emit)))+4*min(3, round(3*metal)), int))
            G.append(np.full(len(t), k, int))
            k += 1
            names_.append(p.name)
    if not A:
        raise ValueError(f"{Path(path).name}: 面がありません")
    return np.concatenate(A).astype(float), np.concatenate(F), np.concatenate(G), names_


def _facet(P):
    return np.cross(P[:, 1]-P[:, 0], P[:, 2]-P[:, 0])


def _smooth(P, group, cos=.80):
    """角ごとの向き。折れの浅い所だけ、隣の面とならす"""
    f = _facet(P)
    key = np.column_stack([np.rint(P.reshape(-1, 3)*1e5), np.repeat(group, 3)]).astype(np.int64)
    u = np.unique(key, axis=0, return_inverse=True)[1].ravel()
    s = np.stack([np.bincount(u, np.repeat(f[:, k], 3)) for k in range(3)], 1)
    s = _unit(s)[u].reshape(-1, 3, 3)
    n = _unit(f)[:, None]
    return np.where(((s*n).sum(-1) > cos)[..., None], s, n), s


def _reduce(A, F, G, target):
    """升目ごとに1点へまとめて、三角を減らす。点は、触れる面の平面にいちばん近い所へ置くので、角が残る"""
    P = A[..., :3]
    lo, span = P.min((0, 1)), np.ptp(P, axis=(0, 1)).max()
    n, d = _facet(P), None
    area = np.linalg.norm(n, axis=1)
    n = _unit(n)
    d = (n*P[:, 0]).sum(1)

    def cells(k):
        c = np.minimum(((P-lo)/span*k).astype(np.int64), k-1).reshape(-1, 3)
        key = ((c[:, 0]*k+c[:, 1])*k+c[:, 2])*(G.max()+1)+np.repeat(G, 3)
        u = np.unique(key, return_inverse=True)[1].reshape(-1, 3)
        return u, (u[:, 0] != u[:, 1]) & (u[:, 1] != u[:, 2]) & (u[:, 0] != u[:, 2])

    a, b = 4, 2048
    while b-a > max(1, a//24):
        k = (a+b)//2
        u, live = cells(k)
        if live.sum() > target*1.35:                       # 重なって消える分を見込む
            b = k
        else:
            a = k
    u, live = cells(a)
    m = u.max()+1
    v = u.ravel()
    w = np.repeat(area, 3)
    pile = lambda x: np.bincount(v, x, m)
    many = np.maximum(pile(np.ones(len(v))), 1)
    mean = np.stack([pile(P.reshape(-1, 3)[:, k]) for k in range(3)], 1)/many[:, None]
    nn, dd = np.repeat(n, 3, 0), np.repeat(d, 3)
    Q = np.stack([pile(w*nn[:, i]*nn[:, j]) for i in range(3) for j in range(3)], 1).reshape(-1, 3, 3)
    r = np.stack([pile(w*nn[:, i]*dd) for i in range(3)], 1)
    e = np.maximum(np.trace(Q, axis1=1, axis2=2), 1e-18)*.02
    x = np.linalg.solve(Q+e[:, None, None]*np.eye(3), (r+e[:, None]*mean)[..., None])[..., 0]
    far = np.linalg.norm(x-mean, axis=1) > span/a
    x[far] = mean[far]
    col = np.stack([pile(A[..., 6+k].ravel()) for k in range(3)], 1)/many[:, None]
    u, F, G = u[live], F[live], G[live]
    one = np.unique(np.sort(u, 1), axis=0, return_index=True)[1]
    u, F, G = u[one], F[one], G[one]
    P = x[u]
    good = np.linalg.norm(_facet(P), axis=1) > 1e-12*span*span
    P, F, G, u = P[good], F[good], G[good], u[good]
    return np.concatenate([P, _smooth(P, G)[0], col[u]], -1), F, G


class Form:
    """1つのモデル。長い辺の半分を1にした三角と、その範囲"""
    def __init__(self, kind, detail, pivot, clear=()):
        path = find(kind)
        A, F, G, self.names = _soup(path)
        lo, hi = A[..., :3].min((0, 1)), A[..., :3].max((0, 1))
        self.half = float((hi-lo).max()/2)
        if self.half <= 0:
            raise ValueError(f"{kind}: 大きさがありません")
        self.faces = len(A)
        if len(A) > detail:
            A, F, G = _reduce(A, F, G, detail)
        mid = (lo+hi)/2
        if pivot == "base":
            mid[2] = lo[2]
        A[..., :3] = (A[..., :3]-mid)/self.half
        if isinstance(pivot, tuple):
            A[..., :3] -= pivot
        self.weights = clear
        self.clear = np.array([next((x for k, x in clear if n.startswith(k)), 1.) for n in self.names])
        named = np.array([any(k and x > 0 and n.startswith(k) for k, x in clear) for n in self.names])
        if named.any():                                    # 名指しで透かした金属は、透ける物として描く
            F = np.where(named[G], F & 3, F)
        self.A, self.F, self.G = self.weigh(A, G), F, G
        self.lo, self.hi = A[..., :3].min((0, 1)), A[..., :3].max((0, 1))

    def weigh(self, A, G):
        """部品ごとの透けやすさを、向きの長さに載せる（1 が全部、.25 が透けない）"""
        if self.weights:
            A = A.copy()
            A[..., 3:6] = _unit(A[..., 3:6])*(.25+.75*self.clear[G])[:, None, None]
        return A

    def coarse(self, n):
        """もっと粗くした写し"""
        if len(self.A) <= n:
            return self
        out = object.__new__(Form)
        out.__dict__.update(self.__dict__)
        A, out.F, out.G = _reduce(self.A, self.F, self.G, n)
        out.A = self.weigh(A, out.G)
        return out


@lru_cache(maxsize=32)
def _form(kind, detail, pivot, stamp, clear=()):
    return Form(kind, detail, pivot, clear)


@lru_cache(maxsize=64)
def _parts(kind, stamp):
    return tuple(_soup(find(kind))[3])


def parts(kind):
    """モデルの部品の名前"""
    s = find(kind).stat()
    return _parts(kind, (s.st_mtime_ns, s.st_size))


def _weights(m):
    """部品ごとの透けやすさ。長い名前を先に見る。透けないときは空（形は今までと同じ）"""
    if get(m, "clear") <= 0:
        return ()
    return tuple(sorted(get(m, "clear_parts").items(), key=lambda r: -len(r[0])))+(("", 1.),)


def form(m):
    p = get(m, "pivot")
    s = find(m["kind"]).stat()
    return _form(m["kind"], get(m, "detail"), tuple(p) if isinstance(p, list) else p, (s.st_mtime_ns, s.st_size), _weights(m))


# ---- 砕く
def _clip(A, F, n, d):
    """平面の n·p <= d の側だけを残す。三角を切り直す"""
    s = A[..., :3]@n-d
    s = np.where(np.abs(s) < 1e-9, 0, s)
    k = (s > 0).sum(1)
    out, flag = [A[k == 0]], [F[k == 0]]
    for many in (1, 2):
        at = np.flatnonzero(k == many)
        if not len(at):
            continue
        lone = np.argmax((s[at] > 0) == (many == 1), 1)    # 1つだけ反対側にある角
        i = (lone[:, None]+[0, 1, 2]) % 3
        T, z = np.take_along_axis(A[at], i[..., None], 1), np.take_along_axis(s[at], i, 1)
        cut = lambda a, b: T[:, a]+(T[:, b]-T[:, a])*(z[:, a]/np.where(z[:, a] == z[:, b], 1, z[:, a]-z[:, b]))[:, None]
        p, q = cut(0, 1), cut(0, 2)
        if many == 1:
            out += [np.stack([p, T[:, 1], T[:, 2]], 1), np.stack([p, T[:, 2], q], 1)]
            flag += [F[at], F[at]]
        else:
            out.append(np.stack([T[:, 0], p, q], 1))
            flag.append(F[at])
    A, F = np.concatenate(out), np.concatenate(flag)
    good = np.linalg.norm(_facet(A[..., :3]), axis=1) > 1e-10
    return A[good], F[good]


def _open(P, G):
    """面が閉じていない部品の三角に1"""
    u = np.unique(np.column_stack([np.rint(P.reshape(-1, 3)*1e4), np.repeat(G, 3)]).astype(np.int64), axis=0, return_inverse=True)[1].reshape(-1, 3)
    e = np.sort(np.concatenate([u[:, [0, 1]], u[:, [1, 2]], u[:, [2, 0]]]), 1)
    _, back, many = np.unique(e, axis=0, return_inverse=True, return_counts=True)
    lone = (many[back.ravel()] == 1).reshape(3, -1).sum(0)
    return (np.bincount(G, lone)/np.maximum(np.bincount(G), 1) > .08).astype(int)[G]


class Rubble:
    """割った形。かけらごとに、表の面と、かけらの中心へ向かう断面を持つ"""
    def __init__(self, f, pieces, inside, source, seed):
        rng = np.random.default_rng([seed, 34])
        A, F = f.A, f.F+64*_open(f.A[..., :3], f.G)        # 薄い一枚物（花びらなど）には、断面を作らない
        area = np.linalg.norm(_facet(A[..., :3]), axis=1)
        center = (A[..., :3].mean(1)*area[:, None]).sum(0)/area.sum()
        src = np.asarray(source, float)
        pick = rng.choice(len(A), 40*pieces, p=area/area.sum())
        w = rng.dirichlet([1, 1, 1], len(pick))
        spots = (A[pick, :, :3]*w[..., None]).sum(1)
        spots += (center-spots)*rng.uniform(0, .45, (len(spots), 1))
        far = np.linalg.norm(spots-src, axis=1)
        close = .45+.9*far/max(far.max(), 1e-9)            # 当たった所に近いほど細かく割れる
        seeds = [spots[rng.integers(len(spots))]]
        gap = np.linalg.norm(spots-seeds[0], axis=1)
        while len(seeds) < pieces:                         # 離れた所を選ぶが、少し乱して大きさをそろえない
            i = int(np.argmax(gap/close*rng.uniform(.45, 1, len(spots))))
            seeds.append(spots[i])
            gap = np.minimum(gap, np.linalg.norm(spots-spots[i], axis=1))
        seeds = np.array(seeds)
        near = np.argmin(((A[..., None, :3]-seeds)**2).sum(-1), -1)
        whole = (near == near[:, :1]).all(1)
        out, flags, owner, middle, size = [], [], [], [], []
        dark = lin(inside)
        for c in range(pieces):
            keep = whole & (near[:, 0] == c)
            n = _unit(np.delete(seeds, c, 0)-seeds[c])
            d = (n*(np.delete(seeds, c, 0)+seeds[c])/2).sum(1)
            a, g = A[~whole], F[~whole]
            for k in np.argsort(np.linalg.norm(np.delete(seeds, c, 0)-seeds[c], axis=1)):
                if not len(a):
                    break
                a, g = _clip(a, g, n[k], d[k])
            a, g = np.concatenate([A[keep], a]), np.concatenate([F[keep], g])
            if not len(a):
                continue
            t = a[..., :3]
            s = _facet(t)
            r = np.linalg.norm(s, axis=1)
            mid = (t.mean(1)*r[:, None]).sum(0)/r.sum()
            wide = np.sqrt(((t.reshape(-1, 3)-mid)**2).sum(1).mean())
            way = s.sum(0)/r.sum()                         # 1に近いほど、片側だけの薄い面
            apex = mid-_unit(way)*wide*.75*np.clip(np.linalg.norm(way)*1.4-.35, 0, 1)
            on = np.abs(t@n.T-d) < 2e-6
            rows = []
            for i, j in ((0, 1), (1, 2), (2, 0)):
                e = (on[:, i] & on[:, j]).any(1) & (g < 64)
                rows.append(np.stack([t[e, j], t[e, i], np.broadcast_to(apex, (e.sum(), 3))], 1))
            cone = np.concatenate(rows)
            cone = cone[np.linalg.norm(_facet(cone), axis=1) > 1e-10]
            b = np.zeros((len(cone), 3, 9))
            b[..., :3], b[..., 3:6] = cone, _unit(_facet(cone))[:, None]
            tone_ = .72+.5*rng.random(len(cone))
            b[..., 6:] = (dark*tone_[:, None])[:, None]
            out += [a, b]
            flags += [g, np.full(len(b), 32)]
            k = len(middle)
            owner += [np.full(len(a)+len(b), k)]
            middle.append((mid+apex)/2)
            size.append(wide)
        self.A, self.F, self.owner = np.concatenate(out), np.concatenate(flags) % 64, np.concatenate(owner)
        self.middle, self.size = np.array(middle), np.array(size)
        self.lo, self.hi, self.half = f.lo, f.hi, f.half
        way = _unit(np.array([[x, y, z] for x in (-1, 0, 1) for y in (-1, 0, 1) for z in (-1, 0, 1) if x or y or z], float))
        self.reach = np.empty((len(middle), len(way), 3))      # かけらごとの、いろいろな向きにいちばん遠い点。床との当たりに使う
        for j in range(len(middle)):
            p = self.A[self.owner == j][..., :3].reshape(-1, 3)-self.middle[j]
            self.reach[j] = p[(p@way.T).argmax(0)]


@lru_cache(maxsize=32)
def _rubble(kind, detail, pivot, stamp, pieces, inside, source, seed, clear=()):
    f, n = _form(kind, detail, pivot, stamp, clear), detail
    while True:                                            # 切り口で三角が増える。輪郭線の裏打ちを残せる数まで、粗い形から割り直す
        r = Rubble(f, pieces, inside, source, seed)
        if len(r.A) <= 8000 or n < 300:
            return r
        n = int(min(n, len(f.A))*.8)
        f = _form(kind, detail, pivot, stamp, clear).coarse(n)


def rubble(m):
    b = BREAK | m["break"]
    p, s = get(m, "pivot"), find(m["kind"]).stat()
    return _rubble(m["kind"], get(m, "detail"), tuple(p) if isinstance(p, list) else p, (s.st_mtime_ns, s.st_size), b["pieces"], b["inside"], tuple(b["source"]), b["seed"], _weights(m))


# ---- 描画へ渡す形。番号は BASE から
_ids, _made = {}, []


def _corners(A, F, owner, ink):
    """角ごとの 位置・向き・色・［かけら×64＋印］。ink は、外へふくらませて輪郭線にする裏打ちを足す"""
    w = (owner*64+F).astype(float)
    out = np.concatenate([A, np.broadcast_to(w[:, None, None], (len(A), 3, 1))], -1)
    if ink:
        B, own_ = A, owner
        if len(A) > 5000:                                  # 表の形はそのまま、裏打ちだけを粗くする
            B, _, own_ = _reduce(A, F, owner, int((10000-len(A))*.72))
            B, own_ = B[:10000-len(A)], own_[:10000-len(A)]
        s = _smooth(B[..., :3], own_)[1]
        hull = np.concatenate([B[..., :3], s, np.zeros((len(B), 3, 3)), np.broadcast_to((own_*64+16.)[:, None, None], (len(B), 3, 1))], -1)
        out = np.concatenate([out, hull])
    if len(out)*3 > 30000:
        raise ValueError(f"立体の三角が {len(out)} 枚あります。10000 枚までです。model.detail か break.pieces を減らしてください")
    return np.ascontiguousarray(out.reshape(-1, 10), np.float32)


def number_of(m, broken=False):
    f = rubble(m) if broken else form(m)
    ink = get(m, "ink") > 0
    key = (id(f), ink)
    if key not in _ids:
        _ids[key] = len(_made)
        _made.append((f, _corners(f.A, f.F, f.owner if broken else np.zeros(len(f.A), int), ink)))
    return BASE+_ids[key]


def molten(f, ink):
    """毎コマ形の変わる塊の番号。描画の置き場を使い回す"""
    global _turn
    key = ("blob", _turn)
    _turn = (_turn+1) % blob.POOL
    if key not in _ids:
        _ids[key] = len(_made)
        _made.append(None)
        MOLTEN.add(BASE+_ids[key])
    _made[_ids[key]] = (f, _corners(f.A, f.F, f.owner, ink))
    return BASE+_ids[key]


MOLTEN, _turn = set(), 0                                 # 送り直しが要る番号


def corners(i):
    return _made[int(i)-BASE][1]


# ---- 動き
def quat(axis_, a):
    axis_ = _unit(np.broadcast_to(np.asarray(axis_, float), (len(a), 3)))
    return np.column_stack([axis_*np.sin(a/2)[:, None], np.cos(a/2)])


def toward(a, b):
    """向き a を b へ回す最短の回転"""
    a, b = np.broadcast_arrays(_unit(np.asarray(a, float)), _unit(np.asarray(b, float)))
    c = np.cross(a, b)
    w = 1+(a*b).sum(-1)
    flip = w < 1e-6
    if flip.any():
        side = np.cross(a[flip], np.where(np.abs(a[flip, :1]) < .8, [[1., 0, 0]], [[0., 1, 0]]))
        c, w = c.copy(), w.copy()
        c[flip], w[flip] = _unit(side), 0
    return _unit(np.column_stack([c, w]))


def spun(q, v):
    e, w = q[..., :3], q[..., 3:]
    return v+2*np.cross(e, np.cross(e, v)+w*v)


def needs_heading(q):
    return get(q["model"], "aim") == "path" if "model" in q and own(q["model"]) else False


def own(m):
    from .model import KINDS
    return m.get("kind") not in KINDS


def prepare(cloud, n):
    """粒の側に、飛ぶ向きと、砕けた時刻・場所の控えを作る"""
    if cloud.q["model"]["kind"] == "blob":
        return
    cloud.head = np.where(np.linalg.norm(cloud.v, axis=1, keepdims=True) > 1e-6, cloud.v, [0, 0, 1.])
    b = cloud.q["model"].get("break")
    if b:
        cloud.broke = np.full(n, 2**40)
        cloud.spot, cloud.flew = np.zeros((n, 3)), np.zeros((n, 3))
        at = (BREAK | b)["at"]
        cloud.fuse = None if at == "floor" else np.rint(at*120).astype(int)
        cloud.debris = {}
        number_of(cloud.q["model"], True)                  # 割る計算は1〜2秒かかるので、動かす前に済ませる
    number_of(cloud.q["model"])


def note(cloud, live, before, hit, tick):
    """1刻みの後。before は動く前の位置。tick は、この刻みの始まり"""
    ids = np.flatnonzero(live)
    move = cloud.p[ids]-before
    fast = np.linalg.norm(move, axis=1) > .002
    fast &= ~hit | (cloud.head[ids, 2] > 0) if hit is not None else True
    cloud.head[ids[fast]] = move[fast]
    if not hasattr(cloud, "broke"):
        return
    done = cloud.broke[ids] <= tick
    cloud.p[ids[done]], cloud.v[ids[done]] = cloud.spot[ids[done]], 0
    now = ~done & ((hit if hit is not None else False) if cloud.fuse is None else tick+1 >= cloud.birth[ids]+cloud.fuse)
    now = np.broadcast_to(now, done.shape)
    i = ids[now]
    cloud.broke[i], cloud.spot[i], cloud.flew[i] = tick+1, cloud.p[i], move[now]*120


def _ease(x):
    x = np.clip(x, 0, 1)
    return 1-(1-x)**3


def pose(cloud, ids, tick, head):
    """粒ごとの向き（四元数）"""
    from .model import mul
    m, n = cloud.q["model"], len(cloud.birth)
    k = np.random.default_rng([cloud.q.get("seed", 0), 34, n]).random((n, 8))[ids]
    t = (tick-cloud.birth[ids])/120
    pick = lambda key, r: get(m, key)[0]+(get(m, key)[1]-get(m, key)[0])*r
    spin = 2*np.pi*pick("spin", k[:, 0])
    a = np.radians(get(m, "turn"))
    base = mul(mul(quat([0, 0, 1], np.full(len(ids), a[2])), quat([0, 1, 0], np.full(len(ids), a[1]))), quat([1, 0, 0], np.full(len(ids), a[0])))
    aim = get(m, "aim")
    if aim == "tumble":
        z = 2*k[:, 1]-1
        w = 2*np.pi*k[:, 2]
        s = np.sqrt(1-z*z)
        way = np.stack([np.cos(w)*s, np.sin(w)*s, z], 1)
        q = mul(quat(way, spin*t*np.where(k[:, 3] < .5, -1, 1)), mul(quat([0, 0, 1], 2*np.pi*k[:, 4]), quat([1, 0, 0], np.pi*k[:, 5])))
        return mul(q, base)
    if aim == "up":
        w = 2*np.pi*k[:, 1]
        lean = np.radians(pick("lean", k[:, 2]))
        q = mul(quat(np.stack([np.cos(w), np.sin(w), 0*w], 1), lean), quat([0, 0, 1], np.radians(pick("yaw", k[:, 3]))))
        return mul(mul(q, quat(get(m, "spin_axis"), spin*t)), base)
    if aim == "path":
        way = head[ids]
    else:
        from .sim import origin
        way = cloud.home[ids]-np.asarray(origin(cloud.q, np.zeros(len(ids))))
        way = np.where(np.linalg.norm(way, axis=1, keepdims=True) > 1e-6, way, [0, 0, 1.])*(1 if aim == "out" else -1)
    q = toward(np.broadcast_to(get(m, "point"), way.shape), way)
    if aim != "path":                                      # 薄い側を、並びの軸へ向ける。刃の平らな面が見える
        from .sim import rotation
        f, p = form(m), np.abs(_unit(np.asarray(get(m, "point"), float)))
        thin = np.eye(3)[np.argmin(np.where(p > .7, 9, f.hi-f.lo))]
        way, at = _unit(way), spun(q, np.broadcast_to(thin, way.shape))
        r = rotation(cloud.q.get("shape", {}).get("tilt", [0, 0, 0]))@[0, 0, 1.]
        q = mul(quat(way, np.arctan2((np.cross(at, r)*way).sum(1), at@r)), q)
    return mul(mul(q, quat(get(m, "point"), spin*t+np.radians(pick("yaw", k[:, 3])))), base)


class Scatter:
    """砕けた物1つ分の飛び散り。1/120 秒ごとの位置と回りを、要る所まで解いて控える（戻しても同じ絵になる）"""
    def __init__(self, cloud, i, q0, size):
        b, f = BREAK | cloud.q["model"]["break"], rubble(cloud.q["model"])
        rng = np.random.default_rng([b["seed"], 35, int(i)])
        n = len(f.middle)
        self.end = max(2, int(cloud.birth[i]+cloud.lifetime[i]-cloud.broke[i])+2)
        c = spun(q0[None], f.middle)*size
        s = c-spun(q0[None], np.asarray(b["source"], float)[None])*size
        far = np.linalg.norm(s, axis=1)
        way = _unit(_unit(s)+rng.normal(0, .32, (n, 3)))
        light = np.clip((f.size.mean()/np.maximum(f.size, 1e-6))**.6, .5, 1.8)
        self.v = way*(rng.uniform(*b["speed"], n)*light)[:, None]+np.asarray(b["push"], float)*rng.uniform(.4, 1, (n, 1))+cloud.flew[i]*b["inherit"]
        self.rate = 2*np.pi*rng.uniform(*b["spin"], n)*light
        self.turn = _unit(rng.normal(size=(n, 3)))
        self.wait = np.rint(b["wave"]*far/max(far.max(), 1e-9)*120).astype(int)
        self.p, self.a = c.copy(), np.zeros(n)
        self.b, self.q0, self.slow = b, q0, np.exp(-b["drag"]/120)
        self.base = None if "floor" not in cloud.q else cloud.q["floor"]-cloud.spot[i, 2]
        self.far, self.reach = np.linalg.norm(f.reach, axis=2).max(1)*size, f.reach*size
        self.P, self.W = [], []

    def at(self, tick):
        tick = min(tick, self.end-1)
        while len(self.P) <= tick:
            self.P.append(self.p.astype(np.float32))
            self.W.append(self.a.astype(np.float32))
            self.step(len(self.P)-1)
        return self.P[tick], self.W[tick]

    def step(self, k):
        from .model import mul
        p, v, b = self.p, self.v, self.b
        go = k >= self.wait
        v[go, 2] -= b["gravity"]/120
        v[go] *= self.slow
        p[go] += v[go]/120
        self.a[go] += self.rate[go]/120
        if self.base is None:
            return
        near = np.flatnonzero(go & (p[:, 2]-self.far < self.base))
        if len(near):                                      # 回った姿の、いちばん低い点で床に着く
            q = mul(quat(self.turn[near], self.a[near]), np.broadcast_to(self.q0, (len(near), 4)))
            deep = self.base-(p[near, 2]+spun(q[:, None], self.reach[near])[..., 2].min(1))
            hit = near[deep > 0]
            p[hit, 2] += np.minimum(deep[deep > 0], .03)   # 床の下で割れた分は、押し出すように上げる
            hit = hit[v[hit, 2] < 0]
            v[hit, 2] *= -b["bounce"]
            v[hit, :2] *= .62
            self.rate[hit] *= .5
            v[hit[np.abs(v[hit, 2]) < .25], 2] = 0


def debris(cloud, i, q0, size):
    key = (int(i), int(cloud.broke[i]))
    if key not in cloud.debris:
        cloud.debris[key] = Scatter(cloud, i, q0, size)
    return cloud.debris[key]


def instances(cloud, tick, path, head=None, raw=None):
    """描く組の並び [(形の番号, かけらの数, (n,4,4))]。raw は、人や剣へ付ける前の粒の位置"""
    from .model import mul
    from .material import offset
    if cloud.q["model"]["kind"] == "blob":
        m = cloud.q["model"]
        f = blob.build(cloud, tick, path+offset(m, np.arange(len(cloud.birth))) if m.get("scatter") else path)
        if f is None:
            return []
        data = np.zeros((1, 4, 4), np.float32)
        data[0, 0, 3], data[0, 1, 3], data[0, 2, 1], data[0, 2, 3], data[0, 3, 1], data[0, 3, 3] = 1, 1, get(m, "light"), 2, -1e6, 1
        return [(molten(f, get(m, "ink") > 0), 1, data)]
    age = (tick-cloud.birth)/cloud.lifetime
    ids = np.flatnonzero((age >= 0) & (age < 1))
    if not len(ids):
        return []
    m = cloud.q["model"]
    f = form(m)
    t, left = (tick-cloud.birth[ids])/120, (cloud.birth[ids]+cloud.lifetime[ids]-tick)/120
    k = np.random.default_rng([cloud.q.get("seed", 0), 36, len(cloud.birth)]).random((len(cloud.birth), 2))[ids]
    q = pose(cloud, ids, tick, cloud.head if head is None else head)
    size = cloud.width[ids].astype(float)
    p = path[-1][ids]+offset(m, ids)
    melt, light, clip = np.zeros(len(ids)), np.full(len(ids), float(get(m, "light"))), np.full(len(ids), -1e6)
    span = f.hi[2]-f.lo[2]
    scale = np.ones(len(ids))
    for how, near, time in ((get(m, "appear"), t, get(m, "appear_time")), (get(m, "vanish"), left, get(m, "vanish_time"))):
        if how == "none" or not time:
            continue
        x = np.clip(near/time, 0, 1)
        if how == "scale":
            scale *= _ease(x) if near is t else x**.6
        elif how == "melt":
            melt = np.maximum(melt, 1-x)
        else:
            u = _ease(x) if near is t else x*x*(3-2*x)
            low = u < 1
            clip[low] = (p[:, 2]+f.lo[2]*size)[low]
            p[:, 2] -= (1-u)*(span*size+.02)
    if get(m, "flash"):
        light = np.maximum(light, np.clip(1-t/get(m, "flash"), 0, 1)**.7)
    if get(m, "orbit"):                                    # 発生源の軸のまわりに、並びごと回す
        from .sim import origin, rotation
        axis_ = rotation(cloud.q.get("shape", {}).get("tilt", [0, 0, 0]))@[0, 0, 1.]
        turn = quat(axis_, np.full(len(ids), 2*np.pi*get(m, "orbit")*(tick/120-cloud.q.get("start", 0))))
        o = np.asarray(origin(cloud.q, np.zeros(len(ids))))
        p, q = spun(turn, p-o)+o, mul(turn, q)
    data = np.zeros((len(ids), 4, 4), np.float32)
    data[:, 0, :3], data[:, 0, 3], data[:, 1] = p, size*scale, q
    data[:, 2, 0], data[:, 2, 1], data[:, 2, 3] = melt, light, 2
    data[:, 3, 0], data[:, 3, 1], data[:, 3, 3] = get(m, "vary")*(2*k[:, 0]-1), clip, 1
    gone = cloud.broke[ids] <= tick if hasattr(cloud, "broke") else np.zeros(len(ids), bool)
    out = [(number_of(m), 1, np.ascontiguousarray(data[~gone]))] if (~gone).any() else []
    if gone.any():
        r = rubble(m)
        n = len(r.middle)
        rows = np.repeat(data[gone], n, 0)
        for a, j in enumerate(np.flatnonzero(gone)):
            i = ids[j]
            at = int(cloud.broke[i])
            shift = p[j]-(cloud.p[i] if raw is None else raw[-1][i])
            held = getattr(cloud, "still", None)
            if held is None:
                held = cloud.still = {}
            if (i, at) not in held:                        # 砕けた瞬間の向き。飛ぶ向きは、その後も変わらない
                held[i, at] = pose(cloud, np.array([i]), at, cloud.head if head is None else head)[0]
            q0 = held[i, at]
            fly = debris(cloud, i, q0, size[j])
            P, W = fly.at(tick-at)
            q2 = mul(quat(fly.turn, W.astype(float)), np.broadcast_to(q0, (n, 4)))
            row = rows[a*n:a*n+n]
            row[:, 1], row[:, 3, 2] = q2, np.exp(-(tick-at)/120/.45)      # 断面の熱は冷めていく
            row[:, 0, :3] = cloud.spot[i]+shift+P-spun(q2, r.middle)*row[:, 0, 3:]
        rows[:, 3, 1] = -1e6
        out.append((number_of(m, True), n, np.ascontiguousarray(rows)))
    return out


def pack(m, number, pieces, count=0):
    """描画へ渡す4組。[形の番号,縁の光,光の姿の強さ,つや] [陰の色3,溶ける縁の幅] [線の色3,線の太さ] [かけらの数,断面の熱,組の数,予備]
    質感を使うときは、続けて [透け,屈折 m,曇り,色の深さ] [なめらかさ+1,虹,中の光,映り込み] [金属らしさ+1,予備3]"""
    look = {k: float(get(m, k)) for k in LOOK} if m.get("kind") != "blob" else LOOK
    out = np.zeros((7 if look["clear"] > 0 or look["tone"] >= 0 or look["reflect"] > 0 or look["metal"] >= 0 else 4, 4), np.float32)
    out[0] = number, get(m, "rim"), 1., get(m, "gloss")
    out[1] = *get(m, "shade"), get(m, "edge")
    out[2] = *lin(get(m, "ink_color")), get(m, "ink")
    out[3, :3] = pieces, (BREAK | m.get("break", {}))["heat"], count
    if len(out) > 4:
        out[4] = look["clear"], look["bend"], look["haze"], look["depth"]
        out[5] = look["tone"]+1 if look["tone"] >= 0 else 0, look["split"], look["inner"], look["reflect"]
        out[6, 0] = look["metal"]+1 if look["metal"] >= 0 else 0
    return out


# ---- 透過シート
def grain(p):
    """溶ける模様。vfx.hlsl の meltNoise と同じ作り（値の並びは別）"""
    s = np.sin(p@np.array([[3.1, 1.7, -2.3], [-1.9, 4.3, 1.1], [2.7, -3.3, 3.9]]).T*2.2+[.3, 1.9, 4.1]).sum(-1)
    return .5+.5*np.sin(1.7*s+2.1*np.sin(p[..., 2]*5.3))


def faces(q, cloud, tick):
    """粒ごとの三角 (m,3,3)・向き・線形の色・線を描くか。model.faces と同じ役"""
    m = q["model"]
    P, N, C = [], [], []
    ramp = np.array([lin(c) for c in q["colors"]])
    for number, pieces, data in instances(cloud, tick, np.stack(cloud.history)):
        f = _made[number-BASE][0]
        owner = f.owner if pieces > 1 else np.zeros(len(f.A), int)
        for g in range(len(data)//pieces):
            d = data[g*pieces+owner].astype(float)
            p = spun(d[:, None, 1], f.A[..., :3])*d[:, None, 0, 3:]+d[:, None, 0, :3]
            n = _unit(_facet(p))
            c = f.A[..., 6:].mean(1)*(1+.5*d[:, 3, :1])
            c = c*(1+.5*(f.F & 3))[:, None]
            keep = p[..., 2].mean(1) >= d[:, 3, 1]
            if d[0, 2, 0] > 0:
                k = grain(f.A[..., :3].mean(1)*1.6)-d[:, 2, 0]*(1+get(m, "edge"))+get(m, "edge")
                keep &= k > 0
                c = np.where((k < get(m, "edge"))[:, None], ramp[-1]*1.3, c)
            c = c+(ramp[-1]-c)*d[:, 2, 1:2]*.85
            P.append(p[keep]), N.append(n[keep]), C.append(c[keep])
    if not P or not sum(map(len, P)):
        return None
    s = np.zeros((4, 4))
    s[1, :3], s[0, 2] = get(m, "shade"), get(m, "light")
    return np.concatenate(P), np.concatenate(N), np.concatenate(C), s
