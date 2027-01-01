# Copyright (c) 2026 Lida
"""VX32 動いている人物の体の面から、粒を出す。粒の層に "skin" を書く。

  "skin": {"where": {"wing":1,"metal":.5}, "order": "out", "from": "chest", "out": 0.4}
where  出す場所と多さ。種類は body.py の KINDS。省略すると体の全部
order  生まれる順。out 起点から外へ、up 足もとから、down 頭から。省略すると、ばらばら
       front で、体の層（layer に名前）の先端に沿って生まれる：溶ける縁、灯りの先、走査の帯。lead 秒だけ先回りできる（正なら、先端が届く前にそこから生まれる）
from   out の起点。chest crown feet hips hand_l hand_r か、休止の体の座標 [x,y,z]
spot   true で、面からではなく from の1点から出す（胸の石のきらめきなど）
stick  true で、生まれた後も体に付いて動く
lift   生まれる場所を面から浮かせる距離 m。大きな光が体に切られるのを防ぐ
out    面から離れる向きの速さ m/秒。空気でゆるむ
粒は、生まれた瞬間の体の面に置かれ、その後は体から離れて漂う。人物のいない場面（部品だけの確認）では、層の shape から出る。"""
import numpy as np

KINDS = ("other", "skin", "hair", "cloth", "metal", "gem", "wing", "trim", "flower", "eye", "face", "accent")      # engine/shaders.hlsl の bodyPick と同じ並び
NAMES = dict(metal="銀・金具", gem="石・宝石", trim="縁取り・刺しゅう", wing="羽", flower="花", cloth="服", hair="髪", skin="肌", eye="目", face="顔の線", accent="材質で指定した所", other="その他")
POINTS = ("chest", "crown", "feet", "hips", "hand_l", "hand_r")


def kind(m):
    """材質 → 光らせるときの種類。Material.glow に名前を書けば、それを使う"""
    import re
    own = getattr(m, "glow", None)
    if own:
        if own not in KINDS:
            raise ValueError(f"材質 {m.name} の glow は {' / '.join(KINDS)}、指定 {own!r}")
        return own
    n, r, k = m.name.lower(), m.role, getattr(m, "kind", "")
    if k == "iris":
        return "eye"
    if k in ("nail", "oral", "socket", "teeth", "tongue", "lash", "line", "brow", "glint", "sclera", "cornea", "lid_shade"):
        return "face"
    if r == "skin":
        return "skin"
    if r == "hair":
        return "hair"
    if re.search("石|宝|gem|stone|jewel|crystal", n) and not re.search("縁|線$", n) and r != "flat" and not n.endswith((".metal",)) and (r != "metal" or n == "冠 石" or "gem" in n) or .05 < m.emit < .4:
        return "gem"
    if re.search("羽|翼|wing|feather", n):
        return "wing"
    if re.search("花|flower|petal", n) and not re.search("縁", n):
        return "flower"
    if r == "metal":
        return "metal"
    if re.search("下ばき|under|飾り布", n):
        return "cloth"
    if re.search("縁|刺しゅう|縫い目|飾り|ひも|鎖|線|石|trim|lace|embroid|piping", n):
        return "trim"
    return {"cloth": "cloth"}.get(r, "other")


def rest(base, name):
    """起点の名前 → 休止の体の座標（正面 +X・左 +Y）"""
    if not isinstance(name, str):
        return np.asarray(name, float)
    H, T, i = base.rig.H, base.rig.T, base.rig.i
    if name == "chest":
        return H[i["UpperChest"]]+[.10, 0, .04]
    if name == "crown":
        return T[i["Head"]].copy()
    if name == "hips":
        return H[i["Pelvis"]].copy()
    if name == "feet":
        return (H[i["Foot.L"]]+H[i["Foot.R"]])/2
    return H[i[f"Hand.{name[-1].upper()}"]].copy()


def present(base):
    """この人物にある種類 → 体の面全体に占める割合"""
    if getattr(base, "_kind_area", None) is None:
        a = np.zeros(len(KINDS))
        for p in base.parts.values():
            if p.W and p.name not in getattr(base, "helpers", ()):
                t = p.V[p.T]
                np.add.at(a, np.array([KINDS.index(kind(m)) for m in p.mats])[p.mat], np.linalg.norm(np.cross(t[:, 1]-t[:, 0], t[:, 2]-t[:, 0]), axis=1)/2)
        base._kind_area = {k: x/a.sum() for k, x in zip(KINDS, a) if x > 0}
    return base._kind_area


def shares(where, base=None):
    """where → 種類ごとの割合 (12,)。省略は全部 1。
    選んだ飾りや羽がこの人物にほとんど無いとき（1つの網目で取り込んだ人物など）は、服と髪を光らせる"""
    if where is None:
        return np.ones(len(KINDS))
    a = np.array([float(where.get(k, 0)) for k in KINDS])
    main = [k for k in where if k not in ("cloth", "hair", "skin", "eye", "face", "other")]
    if base is not None and main and sum(present(base).get(k, 0) for k in main) < .03:
        a[KINDS.index("eye")] = 0
        plain = present(base).get("cloth", 0)+present(base).get("hair", 0) < .1      # 材質の役割を分けずに取り込んだ人物。顔のほかを光らせる
        for k, v in (("skin", .5),) if plain else (("cloth", .55), ("hair", .45)):
            a[KINDS.index(k)] = max(a[KINDS.index(k)], v*max(where[x] for x in main))
    return a


def sources(where, base):
    """粒を出す所の割合。服・髪・肌も選んであれば、飾りや羽の無い人物でもそこから出す。羽だけなどの指定は、無ければ出さない"""
    return shares(where, base if where and set(where) & {"cloth", "hair", "skin"} else None)


def check(q, path):
    from . import fields, number
    fields(q, dict(out=(-10, 10), lift=(-2, 2), lead=(-10, 10)), ["where", "order", "from", "spot", "stick", "layer"], path)
    for k in ("spot", "stick"):
        if type(q.get(k, False)) is not bool:
            raise ValueError(f"{path}.{k} は真偽値")
    where(q.get("where"), path)
    if q.get("order") not in (None, "out", "up", "down", "front"):
        raise ValueError(f"{path}.order は out / up / down / front")
    if q.get("order") == "front" and not isinstance(q.get("layer"), str):
        raise ValueError(f"{path}.layer に、合わせる体の層の名前が必要です")
    point(q.get("from", "chest"), path)


def where(w, path):
    from . import number
    if w is not None and (not isinstance(w, dict) or not w or any(k not in KINDS or not number(v, 0, 4) for k, v in w.items()) or not any(w.values())):
        raise ValueError(f"{path}.where は {{種類: 0〜4}}。種類は {' / '.join(KINDS)}")


def point(p, path):
    from . import number
    if not (p in POINTS if isinstance(p, str) else isinstance(p, list) and len(p) == 3 and all(number(x, -10, 10) for x in p)):
        raise ValueError(f"{path}.from は {' / '.join(POINTS)} か [x,y,z]")


class Skin:
    """カット1つ分の体の面。plan は D・P・root を持つ解いた動き、start はカットの最初のコマ"""
    def __init__(self, base, plan, start, frames):
        self.base, self.plan, self.start, self.end = base, plan, start, frames
        self.faces, self.done, self.frame = None, {}, None

    def _faces(self):
        if self.faces is None:
            names = {n: k for k, n in enumerate(self.base.rig.names)}
            rows = []
            hidden = getattr(self.base, "helpers", ())
            for p in self.base.parts.values():
                if not p.W or p.name in hidden or not any(m.visible for m in p.mats):
                    continue
                a = p.V[p.T]
                n = np.cross(a[:, 1]-a[:, 0], a[:, 2]-a[:, 0])
                rows.append((p, np.array([KINDS.index(kind(m)) for m in p.mats])[p.mat], n, a.mean(1), [names[b] for b in p.W], np.stack(list(p.W.values()))))
            self.faces = rows
        return self.faces

    def box(self):
        """描画（render.body_box）と同じ、休止の体の外枠"""
        if self.frame is None:
            V = [p.V for p in self.base.parts.values() if p.W]
            self.frame = np.min([v.min(0) for v in V], 0), np.max([v.max(0) for v in V], 0)
        return self.frame

    @staticmethod
    def _near(f, tip, rng):
        """先端の値に近い点。先端が体の外にある間も、端の1点に固めない"""
        n, line = len(f), np.argsort(f)
        near = np.clip(np.searchsorted(f[line], tip), .015*n, .985*n)+rng.integers(-(n//120)-1, n//120+2, len(tip))
        return line[np.clip(near, 0, n-1).astype(int)]

    def pick(self, q, birth, seed, front=None, t0=0.):
        """生まれる順にそろえた、面の上の点 → (休止の位置, 法線, 骨の番号の列, 重みの列)"""
        rng, n, share = np.random.default_rng([seed, 32]), len(birth), sources(q.get("where"), self.base)
        rows = self._faces()
        edge = q.get("order") == "front"
        if q.get("spot"):                                  # 1点。いちばん近い点の重みで動く
            x = rest(self.base, q.get("from", "chest"))
            p, k = min(((r[0], np.linalg.norm(r[0].V-x, axis=1)) for r in rows), key=lambda r: r[1].min())
            B = np.zeros((n, len(self.base.rig.names)))
            for b, w in p.W.items():
                B[:, self.base.rig.i[b]] = w[k.argmin()]
            return np.tile(x+[q.get("lift", 0), 0, 0], (n, 1)), np.tile([1., 0, 0], (n, 1)), B/B.sum(1, keepdims=True)
        weight = np.concatenate([np.linalg.norm(r[2], axis=1)*share[r[1]] for r in rows])
        if weight.sum() <= 0:                              # 羽の無い人物の羽根など。その層だけ出さない（missing で分かる）
            return None
        want, n = n, max(6000, 12*n) if edge else n         # 先端に沿わせるときは、多めに取ってから選ぶ
        ids = rng.choice(len(weight), n, p=weight/weight.sum())
        s, t = np.sqrt(rng.random(n)), rng.random(n)
        bary = np.stack([1-s, s*(1-t), s*t], 1)
        first = np.cumsum([0]+[len(r[2]) for r in rows])
        which = np.searchsorted(first, ids, "right")-1
        V, N, B = np.zeros((n, 3)), np.zeros((n, 3)), np.zeros((n, len(self.base.rig.names)))
        for k, (p, _, normal, _, bones, W) in enumerate(rows):
            at = np.flatnonzero(which == k)
            if len(at):
                f = ids[at]-first[k]
                tri = p.T[f]
                V[at] = (p.V[tri]*bary[at][:, :, None]).sum(1)
                N[at] = normal[f]/np.maximum(np.linalg.norm(normal[f], axis=1, keepdims=True), 1e-12)
                B[np.ix_(at, bones)] = (W[:, tri]*bary[at]).sum(2).T
        B /= np.maximum(B.sum(1, keepdims=True), 1e-9)
        if edge:                                           # 生まれる時刻に、先端がちょうど通る点を選ぶ
            from . import body
            tip = body.front(front, birth+q.get("lead", 0)-front.get("start", 0))
            at = np.empty(want, int)
            if body.rises(front):                          # 今の姿勢の高さで進む。コマごとに、その姿勢で選ぶ
                rig, plan = self.base.rig, self.plan
                g = np.clip(np.rint(self.start+(birth+q.get("lead", 0)+t0)*plan.fps), self.start, self.end-1).astype(int)
                for k in np.unique(g):
                    some = rng.choice(n, min(n, 1500), replace=False)
                    M = rig.matrices(plan.D, plan.P, k, plan.root[k])
                    R = np.tensordot(B[some], M[:, 2], 1)
                    d, off = body.tall(front, rig, M, self.box())
                    z = (R[:, :3]*V[some]).sum(1)+R[:, 3]
                    who = np.flatnonzero(g == k)
                    at[who] = some[self._near(body.field(front, V[some], self.box(), self.base, np.clip(z*d[2]+off, 0, 1)), tip[who], rng)]
            else:
                at[:] = self._near(body.field(front, V, self.box(), self.base), tip, rng)
            V, N, B = V[at], N[at], B[at]
        elif q.get("order"):                                 # 早く生まれる粒ほど、起点に近い点へ
            key = V[:, 2] if q["order"] == "up" else -V[:, 2] if q["order"] == "down" else np.linalg.norm(V-rest(self.base, q.get("from", "chest")), axis=1)
            key = np.argsort(key+rng.normal(0, .04, n))
            place = np.empty(n, int)
            place[np.argsort(birth, kind="stable")] = key
            V, N, B = V[place], N[place], B[place]
        return V+N*q.get("lift", 0), N, B

    def birth(self, key, q, birth, seed, t0, now=0., front=None):
        """粒ごとの、生まれた瞬間の世界の位置と、面の向き。birth は効果の秒、t0 は配置の時刻"""
        if key in self.done and not q.get("stick"):
            return self.done[key]
        if key not in self.done:
            self.done[key] = self.pick(q, birth, seed, front, t0)
        if self.done[key] is None:
            return None
        V, N, B = self.done[key]
        birth = np.maximum(birth, now) if q.get("stick") else birth
        x = np.clip(self.start+(birth+t0)*self.plan.fps, self.start, self.end-1)
        X, D = np.zeros((len(V), 3)), np.zeros((len(V), 3))
        for step in (0, 1):
            f = np.minimum(np.floor(x).astype(int)+step, self.end-1)
            w = (x-np.floor(x) if step else 1-x+np.floor(x))[:, None]
            for g in np.unique(f):
                at = np.flatnonzero(f == g)
                M = np.tensordot(B[at], self.base.rig.matrices(self.plan.D, self.plan.P, g, self.plan.root[g]), 1)
                X[at] += w[at]*(np.einsum("nij,nj->ni", M[:, :, :3], V[at])+M[:, :, 3])
                D[at] += w[at]*np.einsum("nij,nj->ni", M[:, :, :3], N[at])
        D /= np.maximum(np.linalg.norm(D, axis=1, keepdims=True), 1e-9)
        if not q.get("stick"):
            self.done[key] = X, D
        return X, D


def missing(design, base):
    """この人物に無くて、出ない層 → [(層, 選んだ種類)]"""
    have = np.array([present(base).get(k, 0) for k in KINDS])
    return [(q["name"], sorted(q["skin"]["where"])) for q in design["layers"] if q.get("skin", {}).get("where") and not (have*sources(q["skin"]["where"], base)).any()]


def moved(cloud, path, tick, where, normal, at, scale, out):
    """粒の道のりを、発生源から体の面へ移す"""
    from .sim import HZ
    n = len(path)
    age = np.maximum(tick-np.arange(n)[::-1, None]-cloud.birth, 0)/HZ
    go = normal*(out*(1-np.exp(-2.2*age))/2.2)[..., None]
    return (path-cloud.home+(where-np.asarray(at, float)+go)/scale).astype(np.float32)
