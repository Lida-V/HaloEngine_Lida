# Copyright (c) 2026 Lida
"""顔だけを描いて確かめる。"""
import json
import numpy as np
from ..core.geom import *
from ..core.base import Base
from ..core.render import Renderer, orbit, look_at, ortho, perspective, save
from .. import spec
from ..core import roles
from .gaze import kind
def _mixes(mood=False):
    """確認に使う表情。演技の表（halo/film/face.py の TABLE）から作るので、確認した形と演技の形が食い違わない"""
    from ..film.dims import Limits
    from ..film.face import solve
    lim = Limits(mood=mood, happy_eye="eyeBlinkSmile" if mood else None); f = lambda **k: {a: float(np.ravel(v)[0]) for a, v in solve(k, marks=lim).items() if float(np.ravel(v)[0])}
    return {"そのまま": {}, "あ": f(a=1.), "い": f(i=1.), "う": f(u=1.), "え": f(e=1.), "お": f(o=1.), "まばたき": f(blink=1.), "笑顔": f(smile=1.), "目を閉じた笑い": f(joy=1.), "怒り": f(angry=1.), "悲しみ": f(sad=1.), "驚き": f(surprised=1.), "照れ": f(shy=1.), "半目": f(blink=.5)}


MIX, MIX_MOOD = _mixes(), _mixes(True)      # 取り込んだ素体と、標準の頭（笑った目・怒りと悲しみのまぶたを持つ）


def mixes(b):
    """素体（または表情の項目の名前）に合う、確認の表情"""
    k = b if isinstance(b, (set, list, tuple)) else {x for p in b.parts.values() for x in p.keys}; return MIX_MOOD if "eyeLidSadLeft" in k else MIX


def body_only(b, n):
    """顔ではなく体だけの部品か（下着・腰の肌・爪）"""
    return n in (b.info.get("hip_skin"), b.info.get("underwear")) or all(kind(m) == "nail" for m in b.parts[n].mats)


# 色が無いときは仮の色
def dress(b):
    """読んだ色（base.info["face_look"]["color"]）で材質を決める。無い素体は仮の色"""
    c = (b.info.get("face_look") or {}).get("color") or {}; col = lambda k, d: tuple(lin(c.get(k) or d)); flat = dict(sclera=("sclera", "#f8f3f8"), lash=("lash", "#2a1e24"), line=("fold", "#a0706f"), brow=("brow", "#6c4b4b"))
    for n, p in b.parts.items():
        for m in p.mats:
            k = kind(m); m.role = "flat" if k in roles.FLAT else "skin"
            if k == "iris": m.iris = None if c.get("iris_image") else (lin("#4a78c8"), lin("#a9dcf5"))
            elif k in flat: m.color = (1, 1, 1) if m.texture is not None and k in ("lash", "line", "brow") else col(*flat[k]); m.vcol = m.vcol and k == "sclera"
            elif k == "cornea": m.color, m.alpha = (1, 1, 1), .02
            elif k == "glint": m.color = (1, 1, 1)
            elif k == "lid_shade": m.color, m.alpha = (.10, .06, .16), .3
            else: m.sphere = 0. if body_only(b, n) else .88
            if k in roles.NOLINE: m.ink = 0.; m.shadow = m.role != "flat"
    return b


class Stage:
    def __init__(s, b, wire=None):
        s.b = b; s.R = Renderer(); s.idx = b.rig.i; s.names = [n for n in b.parts if not body_only(b, n)]; s.root = np.eye(4); s.root[:3, :3] = [[0, 1, 0], [-1, 0, 0], [0, 0, 1.]]; D, P = b.rig.fk({}, np.zeros((1, 3))); s.M = b.rig.matrices(D, P, 0, s.root); q = spec.normalize({}); s.sky, s.look = q["world"]["sky"], q["look"]
        for n in s.names: s.R.add(b.parts[n], s.idx)
        s.R.bones(s.M); s.hc = s.root[:3, :3] @ b.landmarks["head_center"]
    def pose(s, mix):
        s.V = {}
        for n in s.names:
            p = s.b.parts[n]; v = p.V.copy()
            for k, w in mix.items():
                if k in p.keys: v += w * p.keys[k]
            s.V[n] = v; s.R.add(p, s.idx, v)
    def shot(s, yaw=0, pitch=0, size=(480, 600), h=.27, at=None, preset="toon", sky=None, **look):
        a = s.hc + [0, 0, -.005] if at is None else np.asarray(at, float); e, v = orbit(a, yaw, pitch, 2.); L = dict(s.look, preset=preset, bloom=0., **look); return s.R.frame(v, ortho(h, size[0] / size[1]), s.sky | dict(sun_yaw=-28, sun_pitch=38, clouds=0, haze=0, horizon="#e9e7ee", top="#e9e7ee") | (sky or {}), L, size, head=s.hc, focus=tuple(s.hc), radius=.35, vignette=0.)


def label(a, t, size=22, col=(40, 30, 50)):
    from PIL import Image, ImageDraw
    from ..core import fonts
    i = Image.fromarray(a); d = ImageDraw.Draw(i)
    try: f = fonts.font(size, False)
    except (OSError, RuntimeError): f = None
    d.text((8, 4), t, fill=col, font=f); return np.asarray(i)


def compare(b, im, path=None, size=(620, 760)):
    """絵・モデル・半分ずつ重ねた図を、同じ向きと大きさで横に並べる"""
    import cv2
    s = Stage(b); m = b.info["face_look"]["place"]; k = m["scale"]; R = np.array(m["R"]); xc, xm, cy = m["center"]; h = .235; px = size[1] / (h * 1000); c = np.array([0, m["chin"] + 98.])   # 図の中心（y, z mm）
    # 図の画素 → 素体の mm → 絵の画素
    A = np.array([[1 / px, 0, c[0] - size[0] / 2 / px], [0, -1 / px, c[1] + size[1] / 2 / px]]); B = np.array([[1 / k, 0, xm], [0, -1 / k, cy + m["chin"] / k]]); M = R.T @ (B @ np.vstack([A, [0, 0, 1]])); a = cv2.warpAffine(im, M, size, flags=cv2.INTER_AREA | cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_REPLICATE)
    g = s.shot(0, 0, size, h=h, at=[c[0] / 1000, -.1, c[1] / 1000]); o = np.concatenate([a, g, (a * .5 + g * .5).astype(np.uint8)], 1)
    if path: save(path, o)
    return o


VIEWS = ((0, 0), (45, 0), (90, 0), (0, 30), (0, -30), (45, -25), (135, 0), (180, 0))


def sheets(b, folder, im=None, net=True):
    """1つの素体の図をまとめて書く：絵との比較・8方向（トゥーン／無地）・表情（正面・45°・真横）・区分けと網目・網目のままの表情"""
    from pathlib import Path
    from . import quad as Q
    d = Path(folder); d.mkdir(parents=True, exist_ok=True); dress(b); cat = np.concatenate; lit = lambda y: dict(sun_yaw=y - 35, sun_pitch=50)
    if im is not None: compare(b, im, d / "絵との比較.png")
    s = Stage(b); save(d / "向き.png", cat([cat([label(s.shot(y, p, (320, 400), preset=k, sky=None if k == "toon" else lit(y)), f"{y},{p}") for y, p in VIEWS], 1) for k in ("toon", "clay")]))
    near = lambda y: s.hc + np.array([0, -.0585 * np.sin(np.radians(y)), -.025])
    rows = [[] for _ in range(6)]
    MIX = mixes(b)
    for k, m in MIX.items():
        s.pose(m)
        for i, y in enumerate((0, 45, 90)): rows[i].append(label(s.shot(y, 0, (290, 300), h=.155, at=near(y)), k)); rows[i + 3].append(label(s.shot(y, 0, (290, 300), h=.155, at=near(y), preset="clay", sky=lit(y)), k))
    save(d / "表情.png", cat([cat(r, 1) for r in rows[:3]])); save(d / "表情_無地.png", cat([cat(r, 1) for r in rows[3:]]))
    if not net: return
    f = b.face; names = [m.name for m in f.mats]; mk = Q.marks_of(b); keep = ~np.isin(f.mat, [names.index(x) for x in mk["skip"]]) | ((f.mat == names.index(mk["body"])) & (f.V[f.T].mean(1)[:, 2] > mk["neck"] - .06)); q = Q.retopo(f.V, f.T[keep], mk); p = Q.part(q, src=f, skip=[x for x in mk["skip"] if x != mk["body"]]); rt = s.root[:3, :3]; s.pose({})
    def put(mix):
        v = p.V.copy()
        for k, w in mix.items():
            if k in p.keys: v += w * p.keys[k]
        s.R.clear(); w = Q.wires(q, v); w.V = w.V @ rt.T; s.R.add(p, V=v @ rt.T); s.R.add(w)
    p.W = {}; put({}); shot = lambda y, pi, size, h, at=None: s.shot(y, pi, size, h=h, at=at, sky=lit(y), outline_mm=0.)
    a = cat([shot(y, pi, (480, 600), .27) for y, pi in ((0, 0), (45, 0), (90, 0), (150, 10), (20, 50))], 1); e = rt @ b.landmarks["eye"]; n = cat([shot(0, 0, (1200, 1000), .14, s.hc + [0, 0, -.028]), shot(20, -35, (1200, 1000), .14, e + [-.02, 0, -.06])], 1); save(d / "区分けと網目.png", cat([a, n]))
    rows = [[], []]
    for k in ("そのまま", "まばたき", "あ", "う", "笑顔"):
        put(MIX[k])
        for i, y in enumerate((0, 45)): rows[i].append(label(shot(y, 0, (480, 480), .14, near(y)), k))
    save(d / "網目の表情.png", cat([cat(r, 1) for r in rows])); return Q.quality(q, f.V, f.T[keep])


def looks(name, path, art=(), size=(620, 760)):
    """見た目を付けた素体 name の図。上から：絵（art: 同じ大きさに切った絵の一覧）、正面・45°・真横、目元の表情、口の表情。材質は本番（make/character.py の dress）と同じ"""
    from pathlib import Path
    from ..make import character as C
    b = Base(name); MIX = mixes(b); C.dress(b, {"skin": "#ffe9de"}, dict(iris=None, iris_light=None, lash=None, brow=None)); C.fade_ink(b.face); s = Stage(b); L = b.landmarks; u = L["eye"][2] - L["chin"][2]; cat = np.concatenate; to = lambda x, z: s.root[:3, :3] @ np.array([x, L["chin"][1], z]); rows = []
    s.pose({}); W, H = size; rows += [cat([s.shot(y, 0, size, h=3.0 * u, at=to(L["eye"][0] - .85 * u, L["chin"][2] + 1.05 * u)) for y in (0, 45, 90)], 1)]
    if len(art): rows.insert(0, cat([np.asarray(a)[..., :3] for a in art], 1))
    n = W * 3 // 4; eye = lambda k, y: (s.pose(MIX[k]), label(s.shot(y, 0, (n, int(n * .42)), h=.89 * u, at=to(L["eye"][0] - .03, L["eye"][2])), k))[1]; ks = ("まばたき", "半目", "笑顔", "目を閉じた笑い", "怒り", "驚き", "悲しみ", "照れ"); rows += [cat([eye(k, 0) for k in ks[:4]], 1), cat([eye(k, 0) for k in ks[4:]], 1), cat([eye(k, 45) for k in ("まばたき", "半目", "驚き", "照れ")], 1)]
    n = W * 3 // 8; mo = lambda k, y: (s.pose(MIX[k]), label(s.shot(y, 0, (n, n), h=.95 * u, at=to(L["mouth"][0] - .03, L["mouth"][2])), k))[1]; ks = ("そのまま", "笑顔", "あ", "い", "う", "お", "怒り", "悲しみ"); rows += [cat([mo(k, y) for k in ks], 1) for y in (0, 45)]
    w = max(r.shape[1] for r in rows); Path(path).parent.mkdir(parents=True, exist_ok=True); save(path, cat([np.pad(r, ((0, 0), (0, w - r.shape[1]), (0, 0)), constant_values=235) for r in rows])); return path
