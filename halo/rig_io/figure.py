# Copyright (c) 2026 Lida
"""書き出しの途中の形（方式によらない人物）。組み上がった人物 Base から作り、VRM・FBX・UE の書き出しが同じ物を読む。

    f = figure.read(base, scale)            骨・網目・材質・表情・揺れ
    f.clips.append(figure.clip(base, "歩く", D, P, fps, weights, scale))

座標は骨格の座標（正面 +X・本人の左 +Y・上 +Z、m）のまま。身長の倍率 scale は掛けてある。
点の色は、VRM の MToon が読まず、UE の自動の材質も読まないので、画像へ移す（_paint。色が平面に乗る組は誤差なしで移る）"""
import copy
from dataclasses import dataclass, field

import numpy as np

from ..core.geom import normals, unit

DROP = ("AFXF_",)      # カメラの向きごとの形の補正。向きを知らない書き出し先では使えない
SEAL = "AFXF_Seal"      # これだけは表情の一部（あごを開いたまま唇を閉じる）
POSE = "Pose."
TILE = 32      # 色の板の1枚の大きさ（画素）


@dataclass
class Mat:
    """color 線形の RGB（画像があるときは 1。色は画像に入れてある）、tex uint8 の画像か None、shade トゥーンの影の色（線形。画像に掛ける）、edge 影の境（向き, ぼかし）、ink 線の太さ m と色、glow 光る色"""
    name: str
    color: np.ndarray
    tex: object = None
    alpha: float = 1.
    mask: bool = False
    double: bool = True
    role: str = "cloth"
    shade: np.ndarray = None
    edge: tuple = (-.16, .97)
    ink: float = 0.
    ink_color: np.ndarray = None
    glow: tuple = (0., 0., 0.)
    rough: float = .8
    metal: float = 0.


@dataclass
class Mesh:
    name: str
    V: np.ndarray
    N: np.ndarray
    T: np.ndarray
    uv: np.ndarray
    col: np.ndarray
    mat: np.ndarray      # 三角ごとの、Figure.mats の番号
    J: np.ndarray      # (n,k) 骨の番号
    W: np.ndarray      # (n,k) 重み。合計 1
    morphs: dict = field(default_factory=dict)      # {名前: (点の番号, 形の差, 向きの差)}
    source: np.ndarray = None      # 元の部品の点の番号（色のために点を分けたので）


@dataclass
class Clip:
    name: str
    fps: float
    D: np.ndarray      # (骨,F,3,3) 休止からの世界の回転
    P: np.ndarray      # (骨,F,3) 付け根の位置
    w: dict = field(default_factory=dict)      # {表情: (F,)}


@dataclass
class Figure:
    name: str
    scale: float
    bones: list
    parent: np.ndarray
    H: np.ndarray
    T: np.ndarray
    meshes: list
    mats: list
    chains: list = field(default_factory=list)      # [{"kind", "bones": [番号], "feel": {…}}]
    colliders: list = field(default_factory=list)      # [{"bone", "a", "b", "r", "for"}]
    clips: list = field(default_factory=list)
    face: dict = field(default_factory=dict)      # 目の中心・頭・表情の組み合わせ
    notes: list = field(default_factory=list)      # 出せない物・変えた物
    twist: bool = False      # ねじれの骨が、決まりどおりに動く骨格か
    @property
    def i(s): return {n: k for k, n in enumerate(s.bones)}
    def morph_names(s): return list(dict.fromkeys(k for m in s.meshes for k in m.morphs))
    def copy(s): q = copy.copy(s); q.meshes = [copy.copy(m) for m in s.meshes]; q.clips = [copy.copy(c) for c in s.clips]; q.notes = list(s.notes); q.bones = list(s.bones); return q
    def note(s, what, why, how=""): s.notes.append(dict(物=what, 理由=why, 代わり=how))


def srgb(c): c = np.clip(np.asarray(c, float), 0, 1); return np.where(c <= .0031308, c * 12.92, 1.055 * np.maximum(c, 1e-9) ** (1 / 2.4) - .055)
def linear(c): c = np.asarray(c, float); return np.where(c <= .04045, c / 12.92, ((np.maximum(c, 0) + .055) / 1.055) ** 2.4)


def _shade(m, look):
    """描画（engine/shaders.hlsl の PSMain のトゥーン）と同じ式の、影の色と境"""
    from ..core.render import SHADE
    c = np.asarray(m.color[:3], float)
    if m.role == "flat": return c, (-1.5, .97)      # 光を受けない：影の色を元の色と同じにするので、どちら側でも同じ色
    s = np.asarray(m.shade if m.shade is not None else SHADE.get(m.role, SHADE["cloth"]), float)[:3]; d = look["shade_depth"] * (.8 if m.role == "skin" else 1.); mid = .02 if m.role == "skin" else .16
    return np.clip(c * (1 - d * (1 - s)), 0, 1), (-mid, float(np.clip(1 - max(.006, look["shade_soft"]), 0, 1)))


def _iris(m):
    """瞳の画像：明暗から2色で塗る（export.materials と同じ式）"""
    a = np.asarray(m.texture)
    if not m.iris: return a
    L = np.asarray(a[..., :3], float) / 255 @ [.2126, .7152, .0722]; c = np.stack([np.interp(L, [0, .12, .34, .66, .95], [.05 * m.iris[0][q], .45 * m.iris[0][q], m.iris[0][q], m.iris[1][q], 1]) for q in range(3)], -1); return (srgb(c) * 255).round().astype(np.uint8)


def sample(tex, uv, soft=True):
    """画像を UV で読む（v は下向き、線形の色、4画素の混ぜ）"""
    a = linear(np.asarray(tex)[..., :3] / 255.) if np.asarray(tex).dtype == np.uint8 else tex; h, w = a.shape[:2]; x, y = np.asarray(uv, float)[:, 0] * w - .5, np.asarray(uv, float)[:, 1] * h - .5; i, j = np.floor(x).astype(int), np.floor(y).astype(int); fx, fy = (x - i)[:, None], (y - j)[:, None]
    g = lambda q, r: a[np.mod(r, h), np.mod(q, w)]
    return (g(i, j) * (1 - fx) + g(i + 1, j) * fx) * (1 - fy) + (g(i, j + 1) * (1 - fx) + g(i + 1, j + 1) * fx) * fy


def _plane(c):
    """色の組 c (n,3) → (UV 0〜1, 色の板 (TILE,TILE,3) 線形, 平面からの外れの最大)。UV の中で色が1次式なので、点と点の間の色も元と同じに混ざる"""
    u = np.unique(np.round(c, 5), axis=0)
    if len(u) == 1: return np.full((len(c), 2), .5), np.broadcast_to(np.clip(u[0], 0, 1), (TILE, TILE, 3)).copy(), 0.
    m = u.mean(0); E = np.linalg.svd(u - m, full_matrices=False)[2][:2]; q = (c - m) @ E.T; lo, hi = q.min(0), q.max(0); size = np.maximum(hi - lo, 1e-6); t = (q - lo) / size; k = .5 / TILE + np.arange(TILE) / TILE; g = (k * TILE - 1) / (TILE - 2); G = np.stack(np.meshgrid(g, g), -1); tile = m + (lo + G * size) @ E
    return (1 + t * (TILE - 2)) / TILE, np.clip(tile, 0, 1), float(np.abs(m + q @ E - c).max())


class _Board:
    """色の板を並べた1枚の画像"""
    def __init__(s, wide=32): s.tiles, s.wide = [], wide
    def add(s, tile):
        for i, t in enumerate(s.tiles):
            if np.abs(t - tile).max() < 2e-3: return i
        s.tiles.append(tile); return len(s.tiles) - 1
    def image(s):
        n = max(len(s.tiles), 1); w = min(s.wide, n); w = int(2 ** np.ceil(np.log2(w))); h = int(2 ** np.ceil(np.log2(np.ceil(n / w)))); a = np.ones((h * TILE, w * TILE, 3))
        for i, t in enumerate(s.tiles): y, x = divmod(i, w); a[y * TILE:(y + 1) * TILE, x * TILE:(x + 1) * TILE] = t
        s.shape = w, h; return (srgb(a) * 255).round().astype(np.uint8)
    def place(s, i, uv): w, h = s.shape; y, x = divmod(i, w); return (uv + [x, y]) / [w, h]


def _wash(tex, uv, col, T):
    """画像に、点の色を面ごとに掛けた写しを作る。面の外へ2画素はみ出して塗り、継ぎ目を隠す"""
    h, w = tex.shape[:2]; m = np.ones((h, w, 3), np.float32); done = np.zeros((h, w), bool)
    for t in T:
        p = uv[t] * [w, h] - .5; c = col[t]; lo, hi = np.floor(p.min(0) - 2).astype(int), np.ceil(p.max(0) + 2).astype(int) + 1; x0, y0, x1, y1 = max(lo[0], 0), max(lo[1], 0), min(hi[0], w), min(hi[1], h)
        if x0 >= x1 or y0 >= y1: continue
        gx, gy = np.meshgrid(np.arange(x0, x1), np.arange(y0, y1)); e1, e2 = p[1] - p[0], p[2] - p[0]; det = e1[0] * e2[1] - e1[1] * e2[0]
        if abs(det) < 1e-12: continue
        dx, dy = gx - p[0, 0], gy - p[0, 1]; b = (dx * e2[1] - dy * e2[0]) / det; a = (e1[0] * dy - e1[1] * dx) / det; L = np.stack([1 - a - b, b, a], -1); inside = L.min(-1) >= -1e-6; r = 2 * (abs(e1).max() + abs(e2).max()) / abs(det); near = (L.min(-1) >= -r) & ~done[y0:y1, x0:x1]; use = inside | near
        q = np.clip(L, 0, 1); q /= q.sum(-1, keepdims=True); m[y0:y1, x0:x1][use] = (q @ c)[use]; done[y0:y1, x0:x1] |= inside
    return (srgb(linear(tex[..., :3] / 255.) * np.minimum(m, 1.)) * 255).round().astype(np.uint8)


def read(base, scale=1., look=None, name="figure", *, influences=4, view_keys=False, pose_keys=True, normals_too=True):
    """組み上がった人物 → Figure。influences: 1点の骨の数（4 が描画と同じ）、view_keys: カメラの向きの補正も入れる"""
    from ..core.geom import follow_normals
    from ..modeling.weights import output_skin, skin_weights
    from ..body.rig import BodyRig
    look = dict(shade_depth=.55, shade_soft=.03, outline_mm=.9) | {k: v for k, v in (look or {}).items() if k in ("shade_depth", "shade_soft", "outline_mm")}; rig = base.rig; f = Figure(name, float(scale), list(rig.names), np.asarray(rig.p, int), rig.H * scale, rig.T * scale, [], [], twist=isinstance(rig, BodyRig)); board, wait, seen, lost, worst, dyed, hold = _Board(), [], {}, {}, 0., {}, []
    def mat(m, cls, tex, ink, hole):
        """cls: "色" 色の板を読む、"絵" 自分の画像を読む"""
        key = id(m), cls, ink, id(tex) if cls == "絵" else 0
        if key not in seen:
            from ..core.render import INK, REAL
            shade, edge = _shade(m, look); c = np.asarray(m.color[:3], float); r = REAL.get(m.role, (.8, 0., 0., None)); w = look["outline_mm"] * 1e-3 * m.ink if ink and m.role != "flat" else 0.
            tone = np.where(c > 1e-4, shade / np.maximum(c, 1e-4), 1.); q = Mat(m.name, np.ones(3), tex if cls == "絵" else None, float(m.alpha), hole, bool(m.double), m.role, np.clip(tone, 0, 1), edge, float(w), np.clip(np.asarray(m.ink_color if m.ink_color is not None else .3 * INK + .07 * c, float), 0, 1), tuple(np.clip(c * float(m.emit or 0), 0, 1)), float(r[0] if m.rough is None else m.rough), float(r[1] if m.metal is None else m.metal)); q.board = cls == "色"; f.mats.append(q); seen[key] = len(f.mats) - 1
        return seen[key]
    from ..export import holes
    for n, p in base.parts.items():
        if n in (getattr(base, "helpers", ()) or ()) or not len(p.T): continue
        show = np.array([getattr(m, "visible", True) for m in p.mats])[p.mat]
        if not show.any(): lost.setdefault("見えない部品", []).append(n); continue
        if not p.W: lost.setdefault("骨の無い部品", []).append(n); continue
        T, slot = p.T[show], p.mat[show]; V = p.V * scale; N = unit(p.N if p.N is not None else normals(p.V, p.T, p.weld)); J, W = output_skin(p, rig.i) if influences == 4 else skin_weights(p.W, rig.i, len(p.V), influences); uv = np.zeros((len(V), 2)) if p.uv is None else np.asarray(p.uv, float); col = np.ones((len(V), 3)) if p.col is None else np.asarray(p.col, float)[:, :3]; ink = np.ones(len(V)) if p.ink is None else np.asarray(p.ink, float)
        # 三角を組に分ける：材質・線のあるなし・色の読み方
        group = {}
        for s in np.unique(slot):
            m = p.mats[s]; F = np.flatnonzero(slot == s); t = T[F]; thick = (ink[t].mean(1) > .25) & (m.ink > 0); tex = None if m.texture is None else _iris(m); colored = m.vcol and p.col is not None and np.ptp(col[np.unique(t)], 0).max() > 1e-4; tint = col[t[0, 0]] if m.vcol and p.col is not None and not colored else np.ones(3)
            flat = np.zeros(len(t), bool) if tex is None else np.ptp(uv[t], 1).max(1) < 1e-6
            for on in (True, False):
                a = F[thick == on]
                if not len(a): continue
                b = flat[thick == on]
                for cls, idx in (("色", a if tex is None else a[b] if m.vcol and p.col is not None else a[:0]), ("絵", a[:0] if tex is None else a[~b] if m.vcol and p.col is not None else a)):
                    if len(idx): group[int(s), bool(on), cls] = idx, tex, colored, tint
        washed = {}; parts = []
        for (s, on, cls), (idx, tex, colored, tint) in group.items():
            m = p.mats[s]; v, inv = np.unique(T[idx], return_inverse=True); t = inv.reshape(-1, 3); u = uv[v]; c = col[v] if m.vcol and p.col is not None else np.ones((len(v), 3))
            if cls == "色":
                c = c * np.asarray(m.color[:3], float)
                if tex is not None: c = c * sample(tex, u)
                top = c.max()
                if top > 1.0001: lost.setdefault("1を超える点の色", set()).add(n)
                u, tile, off = _plane(np.clip(c, 0, 1)); k = board.add(tile); worst = max(worst, off); mi = mat(m, "色", None, on, False); wait.append((n, len(parts), k))
            else:
                if colored:
                    if s not in washed: A = np.concatenate([g[0] for q, g in group.items() if q[0] == s and q[2] == "絵"]); washed[s] = _wash(tex, uv, np.clip(col, 0, 1), T[A])
                    tex = washed[s]
                elif np.abs(tint - 1).max() > 1e-4 and s not in washed: washed[s] = (srgb(linear(np.asarray(tex)[..., :3] / 255.) * np.clip(tint, 0, 1)) * 255).round().astype(np.uint8)
                tex = washed.get(s, tex); k = np.clip(np.asarray(m.color[:3], float), 0, 1)
                if np.abs(k - 1).max() > 1e-3:
                    if (id(tex), *k) not in dyed: a = np.array(tex, np.uint8); a[..., :3] = (srgb(linear(a[..., :3] / 255.) * k) * 255).round(); dyed[id(tex), *k] = a; hold.append(tex)
                    tex = dyed[id(tex), *k]
                mi = mat(m, "絵", tex, on, holes(p, m))
            parts.append((v, t, u, mi))
        # 組どうしで、UV が同じ点は分けない
        off, VV, TT, UU, MM = 0, [], [], [], []
        for v, t, u, mi in parts: VV.append(v); TT.append(t + off); UU.append(u); MM.append(np.full(len(t), mi)); off += len(v)
        src = np.concatenate(VV); mesh = Mesh(n, V[src], N[src], np.concatenate(TT), np.concatenate(UU), col[src], np.concatenate(MM), J[src], W[src], source=src); mesh._cuts = np.cumsum([0] + [len(v) for v in VV]); keep = {}; n0 = normals(p.V, p.T, p.weld) if normals_too and p.keys and p.N is not None else None
        for k, d in p.keys.items():
            if k.startswith(DROP) and k != SEAL and not view_keys: lost.setdefault("向き", set()).add(k); continue
            if k.startswith(POSE) and not pose_keys: continue
            h = np.abs(d).max(1) > 1e-7
            if not h.any(): continue
            if normals_too: n1 = normals(p.V + d, p.T, p.weld); dn = (n1 if p.N is None else follow_normals(N, n0, n1)) - N
            else: dn = np.zeros_like(N)
            h |= np.abs(dn).max(1) > 1e-3; i = np.flatnonzero(h[src])
            if len(i): keep[k] = i.astype(np.int32), d[src[i]] * scale, dn[src[i]]
        mesh.morphs = keep; f.meshes.append(mesh)
    image = board.image(); by = {m.name: m for m in f.meshes}
    for n, i, k in wait: m = by[n]; a, b = m._cuts[i:i + 2]; m.uv[a:b] = board.place(k, m.uv[a:b])
    for m in f.mats:
        if m.board: m.tex = image
    f.board = image; f.color_error = worst; _merge(f)
    f.face = dict(eye=np.asarray(base.landmarks.get("eye", base.landmarks.get("head_center", rig.H[rig.i["Head"]])), float) * scale, head=rig.H[rig.i["Head"]] * scale)
    _sway(f, base, scale)
    from .looks import dropped
    from .standard import lacking
    for L, w in lacking(rig.names): f.note("骨 " + "・".join(L), "この人物が持っていない", f"書き出さない。{w}")
    if gone := dropped({id(m): m for n, p in base.parts.items() if n not in (getattr(base, "helpers", ()) or ()) for m in p.mats if getattr(m, "visible", True)}.values()): f.note("材質の効果：" + "・".join(f"{a}（材質 {n}個）" for a, n in gone), "MToon・FBX へ対応させていない", "色・影の色・輪郭線だけで見える（docs/人物の書き出し.md の「材質」）")
    if lost.get("骨の無い部品"): f.note("・".join(lost["骨の無い部品"]), "骨に付いていない", "先に重みを付ける")
    if lost.get("1を超える点の色"): f.note("明るさ 1 を超える点の色（" + "・".join(sorted(lost["1を超える点の色"])) + "）", "画像の色は 1 まで", "1 に切った")
    if lost.get("向き"): f.note(f"カメラの向きごとの形の補正と、舌を出したときの補正（AFXF_*）{len(lost['向き'])}個", "書き出し先は、カメラの向きや、表情の組み合わせで形を変えない", "入れない。顔は、補正なしの立体で見える")
    return f


def _merge(f):
    """見た目の同じ材質を1つにする（色は画像の側にあるので、多くが同じになる）。線の色は 0.04 刻みにそろえる"""
    seen, to, keep = {}, [], []
    for m in f.mats:
        m.ink_color = np.clip(np.round(np.asarray(m.ink_color) / .04) * .04, 0, 1); k = (id(m.tex), round(m.alpha, 3), m.mask, m.double, m.role if m.role in ("flat", "metal", "gem") else "", *np.round(m.shade, 2), *np.round(m.edge, 2), round(m.ink, 5), *(np.round(m.ink_color, 2) if m.ink else ()), *np.round(m.glow, 2), round(m.rough, 1), round(m.metal, 1))
        if k not in seen: seen[k] = len(keep); keep.append(m)
        to.append(seen[k])
    f.mats = keep; to = np.array(to)
    for m in f.meshes: m.mat = to[m.mat]


def encode(a):
    """画像 → (バイト列, 種類)。透明な所があるか小さい画像は PNG、ほかは JPEG"""
    import io
    from PIL import Image
    a = np.asarray(a, np.uint8); b = io.BytesIO()
    if a.shape[2] == 4 and a[..., 3].min() < 255: Image.fromarray(a).save(b, "PNG"); return b.getvalue(), "image/png"
    if a.shape[0] * a.shape[1] <= 1 << 18: Image.fromarray(a[..., :3]).save(b, "PNG"); return b.getvalue(), "image/png"
    Image.fromarray(a[..., :3]).save(b, "JPEG", quality=95, subsampling=0); return b.getvalue(), "image/jpeg"


def _measured(base):
    """髪とスカートの当たりの太さを、エンジンの動きの計算と同じく、体の面から測っておく（測っていないと、骨の長さからの見積もりになる）"""
    from ..move import shape
    if getattr(base.rig, "shape", None) is None and base.chains: base.rig.shape = shape.measure(base.rig, base)


def breasts(base, q=None):
    """胸の骨 Breast.L・Breast.R を、書き出す人物へ足す（halo/body/breast_bone.py）→ 足せたら ""、足せなければ理由。base の骨・重み・揺れの列を書き換える。
    エンジンの動画は胸を軟体の計算で揺らすので、骨を持たない。ほかのソフトで揺らすためだけに、書き出すときに足す"""
    from ..body import breast_bone as B
    if any(n in base.rig.b for n in B.NAMES): return ""
    _measured(base)      # 太さは重みから測るので、骨を足す前に
    try: L = B.add(base, q)
    except ValueError as e: return str(e)
    base.chains = list(base.chains or ()) + L; return ""


def follow(base, D, P):
    """胸の骨を足す前に解いた動きへ、胸の骨の分を足す（体に付いて動くだけ）。骨の数が同じなら、そのまま"""
    from ..body import breast_bone as B
    return B.follow(base.rig, D, P)


def _sway(f, base, scale):
    from ..move.sway import FEEL, FEEL_KEYS, capsules, resolve_kind
    from .standard import extra
    at = {n: k for k, n in enumerate(f.bones)}
    for c in getattr(base, "chains", ()) or ():
        kind = resolve_kind(c.get("kind", "cloth")); feel = {k: float(v) for k, v in (FEEL[kind] | {a: b for a, b in (c.get("feel") or {}).items() if a in FEEL_KEYS}).items()}; f.chains.append(dict(kind="soft" if extra(c["bones"][0]).kind == "軟体" else kind, bones=[at[b] for b in c["bones"]], feel=feel | {"r": feel["r"] * scale}))
    if f.chains: _measured(base); f.colliders = [dict(bone=at[n], a=np.asarray(a, float) * scale, b=np.asarray(b, float) * scale, r=float(r) * scale, to=to) for n, a, b, r, to in capsules(base.rig)]


def clip(f, base, name, D, P, fps, weights=None, drive=True):
    """動き → Clip を足す。drive: 姿勢の補正（Pose.*）の量も、コマごとの表情の値として入れる"""
    w = {k: np.asarray(v, float) for k, v in (base.drive(D) if drive else {}).items()}
    for k, v in (weights or {}).items(): w[k] = np.asarray(v, float) + w.get(k, 0.)
    have = set(f.morph_names()); F = D.shape[1]; c = Clip(name, float(fps), np.asarray(D, float), np.asarray(P, float) * f.scale, {k: np.broadcast_to(v, (F,)).astype(float) for k, v in w.items() if k in have and np.any(np.abs(v) > 1e-6)}); f.clips.append(c); return c


def matrices(f, D, P):
    """1コマの骨の行列 (骨,3,4)。D (骨,3,3)、P (骨,3)"""
    return np.concatenate([D, (P - np.einsum("bij,bj->bi", D, f.H))[..., None]], 2)


def pose(f, D, P, w=None, meshes=None):
    """1コマの、部品ごとの点と向き {名前: (V, N)}（骨格の座標、m）。書き出したファイルの読み戻しと比べる相手"""
    M = matrices(f, D, P); o = {}
    for m in f.meshes:
        if meshes is not None and m.name not in meshes: continue
        V, N = m.V, m.N
        if w:
            V, N = V.copy(), N.copy()
            for k, a in w.items():
                if k in m.morphs and abs(a) > 1e-9: i, d, n = m.morphs[k]; V[i] += a * d; N[i] += a * n
        o[m.name] = blend(M, m.J, m.W, V, N)
    return o


def blend(M, J, W, V, N=None):
    A = np.zeros((len(V), 3, 4))
    for k in range(J.shape[1]): A += M[J[:, k]] * W[:, k, None, None]
    X = np.einsum("vij,vj->vi", A[:, :, :3], V) + A[:, :, 3]
    return X, None if N is None else unit(np.einsum("vij,vj->vi", A[:, :, :3], N))
