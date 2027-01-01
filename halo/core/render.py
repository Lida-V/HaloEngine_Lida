# Copyright (c) 2026 Lida
"""GPU描画の呼び出し。世界の座標は 正面 −Y・右 +X（本人の左）・上 +Z・m。"""
import math
import sys
from contextlib import nullcontext
import numpy as np
from .geom import *
from .gpu import lack, open_error
NGX_DIR = ROOT/"work/sdk/ngx"
VTX = np.dtype([("p", "<f4", 3), ("n", "<f4", 3), ("sn", "<f4", 3), ("uv", "<f4", 2), ("c", "<f4", 4), ("ink", "<f4"), ("w", "<f4", 4), ("j", "u1", 4)])
ROLE = dict(skin=0, hair=1, cloth=2, metal=3, world=4, water=5, flat=9)
SHADE = dict(skin=(1., .70, .66), hair=(.60, .56, .82), cloth=(.60, .58, .80), metal=(.52, .42, .50), world=(.52, .58, .82), water=(.5, .6, .8), flat=(1, 1, 1)); RIM = dict(hair=.14, cloth=.09, metal=.22, skin=.04); GLOSS = dict(metal=.55)
MAX_BONES, LAMPS, LAMP_SHADOWS = 256, 64, 4
LAMP = np.dtype([("p", "<f4", 4), ("c", "<f4", 4), ("m", "<f4", (4, 4))])
INK = np.array((.035, .018, .030))      # shaders.hlsl の PSInk：点の色のある材質の線の色 ＝ .3×INK ＋ .07×点の色


def ink_scale(m):
    """線の色 Material.ink_color（線形）→ 点の色へ掛ける値。指定がなければ 1"""
    c = getattr(m, "ink_color", None); return np.ones(3) if c is None else np.maximum((np.asarray(c, float) - .3 * INK) / .07, .02)


def ink_paint(part, a):
    """線の色を持つ材質の点へ、点の色を掛ける。点の色を使わない材質の点は 1 に戻してから掛ける。同じ部品の肌どうしは、同じ線の色にしておく（境の点を共有するため）"""
    use = np.zeros(len(a), bool); plain = np.ones(len(a), bool)
    for i, m in enumerate(part.mats):
        v = np.unique(part.T[part.mat == i])
        if m.vcol: plain[v] = False
    for i, m in enumerate(part.mats):
        if getattr(m, "ink_color", None) is None: continue
        v = np.unique(part.T[part.mat == i]); v = v[~use[v]]; use[v] = True; q = v[plain[v]]; a["c"][q, :3] = 1; a["c"][v, :3] *= ink_scale(m)


RELIEF = dict(none=0, plain=1, satin=2, twill=3, knit=4, leather=5, hammered=6, stone=7, wood=8, strand=9, pore=10, foliage=11)   # 写実の凹凸：平織り 繻子 綾織り 編み 革 打ち出し 石 木目 毛筋 肌のきめ 葉の茂み
EYE = dict(iris=1, sclera=2, cornea=3)   # 写実で光に応える目の部品
# 役割ごとの (粗さ, 金属, 毛羽, 凹凸)。材質に指定があればそちらを使う
REAL = dict(skin=(.5, 0, 0, ("pore", .0009, .000035)), hair=(.4, 0, 0, ("strand", .0011, .0004)), cloth=(.82, 0, .25, ("plain", .0008, .00007)), metal=(.28, 1, 0, None), world=(.92, 0, 0, None), water=(.05, 0, 0, None), flat=(1, 0, 0, None))


def air(pitch, dust=1., size=(256, 256)):
    """太陽の高さ（度）と空気中のちりの量から、大気の空を計算する。戻り値 (画像 (h,w,4) 線形, 太陽の光の色)"""
    k = (round(float(pitch), 2), round(float(dust), 2), size)
    if k not in _AIR:
        a = np.zeros((size[1], size[0], 4), np.float32); c = np.zeros(3, np.float32); d = dll(); d.ha_sky.argtypes = [ctypes.c_int] * 2 + [ctypes.c_float] * 4 + [ctypes.c_void_p] * 2; d.ha_sky(*size, math.radians(pitch), 1., dust, 1., ptr(a), ptr(c)); _AIR.clear(); _AIR[k] = a, c.astype(float)
    return _AIR[k]
_AIR = {}


def look_at(eye, at, roll=0.):
    """カメラの行列（世界 → カメラ、前は −Z）"""
    eye, at = np.asarray(eye, float), np.asarray(at, float)
    f = unit(at - eye)
    x, y, z = f
    # 上向きの基準は通常 +Z、ほぼ真上・真下なら +Y。
    r = unit([y, -x, 0.] if abs(z) < .999 else [-z, 0., x])
    a, b, c = r
    u = np.array([b*z-c*y, c*x-a*z, a*y-b*x])
    if roll:
        angle = math.radians(roll)
        co, si = math.cos(angle), math.sin(angle)
        r, u = r*co + u*si, u*co - r*si
    M = np.eye(4)
    M[:3, :3] = [r, u, -f]
    M[:3, 3] = -M[:3, :3] @ eye
    return M


def perspective(fov, aspect, near=.03, far=1500.):
    """fov: 縦の画角（度）"""
    t = 1 / math.tan(math.radians(fov) / 2); return np.array([[t / aspect, 0, 0, 0], [0, t, 0, 0], [0, 0, far / (near - far), near * far / (near - far)], [0, 0, -1, 0]])


def _probe_views():
    """六面の向きは共通。キューブの +X, −X, +Y, −Y, +Z, −Z の順。"""
    from .coords import cube_to_world
    direction = cube_to_world([(1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1)])
    up = cube_to_world([(0, 1, 0), (0, 1, 0), (0, 0, -1), (0, 0, 1), (0, 1, 0), (0, 1, 0)])
    views = np.tile(np.eye(4), (6, 1, 1))
    views[:, :3, :3] = np.stack((np.cross(direction, up), up, -direction), axis=1)
    views.setflags(write=False)
    return views


_PROBE_VIEWS = _probe_views()
_PROBE_PROJ = perspective(90., 1., .05, 1500.)
_PROBE_PROJ.setflags(write=False)


def ortho(h, aspect, near=.01, far=200.): w = h * aspect; return np.array([[2 / w, 0, 0, 0], [0, 2 / h, 0, 0], [0, 0, 1 / (near - far), near / (near - far)], [0, 0, 0, 1.]])


def fov_of(lens): return math.degrees(2 * math.atan(13.5 / lens))   # 横36mm・縦20.25mm相当ではなく、縦27mm（3:4〜16:9の中間）で換算


def orbit(target, yaw=0., pitch=0., dist=3., roll=0.):
    """yaw 0 = 正面、正で本人の左（+X）へ。pitch 正で上から"""
    y, p = math.radians(yaw), math.radians(pitch); e = np.asarray(target, float) + dist * np.array([math.sin(y) * math.cos(p), -math.cos(y) * math.cos(p), math.sin(p)]); return e, look_at(e, target, roll)


class Shape:
    """部品1つの、表情による形と法線の変化（C++）。まわりの動かない点は計算しない"""
    def __init__(s, p, cache):
        d = s.d = dll(); d.hp_new.restype = ctypes.c_void_p; d.hp_new.argtypes = [ctypes.c_int, ctypes.c_void_p] * 2 + [ctypes.c_void_p] * 3; d.hp_free.argtypes = [ctypes.c_void_p]; d.hp_key.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p]; d.hp_apply.argtypes = [ctypes.c_void_p, ctypes.c_int] + [ctypes.c_void_p] * 3 + [ctypes.c_int, ctypes.c_void_p]
        if cache["weld"] is None: cache["weld"] = p.weld if p.weld is not None else weld(p.V, 1e-6)
        s.part, s.V, s.N, s.keys, s.turns, s.all = p, p.V, p.N, {}, {}, True; f = lambda x, t: None if x is None else np.ascontiguousarray(x, t); a = [f(p.V, np.float64), f(p.T, np.int32), f(cache["weld"], np.int32), f(p.N, np.float64), f(p.Nk, np.float64)]
        if p.N is not None and len(p.N) != len(p.V): raise ValueError(f"{p.name}: 法線の数 {len(p.N)} が点の数 {len(p.V)} と違います")
        if p.Nk is not None and len(p.Nk) != len(p.V): raise ValueError(f"{p.name}: Nk の数 {len(p.Nk)} が点の数 {len(p.V)} と違います")
        q = [None if x is None else ptr(x) for x in a]; s.h = d.hp_new(len(p.V), q[0], len(p.T), q[1], q[2], q[3], q[4] if p.N is not None else None)
    def __del__(s):
        if getattr(s, "h", None): s.d.hp_free(s.h)
    def within(s,prev,current,tolerance):
        # 最後に実際に送った重みとの差を積算して上限を保証する。
        delta=0.
        if s.all:return False
        for name in prev.keys()|current.keys():
            dw=abs(current.get(name,0.)-prev.get(name,0.))
            if not dw:continue
            if not name.startswith("Pose.") or name not in s.keys:return False
            key=s.keys[name]
            if key[0] is not s.part.keys.get(name):return False
            delta+=dw*key[2]
            if delta>tolerance:return False
        return True

    def apply(s, w, a):
        """w {キー: 量} の形を、点の並び a に書く。戻り値：書いた範囲 [始め, 終わり)"""
        s.register(w)
        i = np.array([s.keys[n][1] for n in w], np.int32); v = np.array(list(w.values()), np.float64); r = np.zeros(2, np.int32); s.d.hp_apply(s.h, len(i), ptr(i), ptr(v), ptr(a), int(s.all), ptr(r)); s.all = False; return s.turn(w, a, r)

    def turn(s, w, a, r):
        """補正のキーが持つ向きの直し（Part.nkeys）を、書き直したばかりの法線へ足す。戻り値：書いた範囲"""
        on = [n for n in w if n in s.turns]
        if not on: return r
        w = dict(w); pair = {}      # "甲*乙"：2つの補正が混ざる途中の角度の直し（量 4×甲×乙）。"甲*"：0 から甲までの途中（量 4×甲×(1−甲)）
        for n, t in (getattr(s.part, "nkeys", None) or {}).items():
            if "*" in n:
                a_, b_ = n.split("*"); k = 4 * w.get(a_, 0.) * (w.get(b_, 0.) if b_ else max(0., 1. - w.get(a_, 0.)) if not any(m.startswith(a_ + "*") and w.get(m.split("*")[1], 0.) > 0 for m in s.part.nkeys if not m.endswith("*")) else 0.)
                if k > 1e-4: pair[n] = (t, k)
        i = np.unique(np.concatenate([s.turns[n][0] for n in on])) if len(on) > 1 else s.turns[on[0]][0]
        for f in ("n", "sn") if getattr(s.part, "nform", False) else ("n",):      # nform：形の向き（輪郭線を押し出す向きと、Material.behind が裏表を見分ける向き）にも足す。素体の lap の布だけ
            m = a[f][i].astype(np.float64)
            for n in on: q, d = s.turns[n]; m[np.searchsorted(i, q)] += d * w[n]
            for (q, d), k in pair.values(): j = np.minimum(np.searchsorted(i, q), len(i) - 1); ok = i[j] == q; m[j[ok]] += d[ok] * k
            a[f][i] = m / np.maximum(np.linalg.norm(m, axis=1, keepdims=True), 1e-12)
        if (q := getattr(s.part, "nlead", None)) is not None:      # nlead：補正が立ち姿の座標で面を折り返す所（body/steady.py）。形の向きも、陰影の向きにそろえる。影をずらす向きが裏返るのを防ぐ
            ok = np.isin(q[0], i, assume_unique=True); j, k = q[0][ok], q[1][ok, None]; m = a["n"][j] * k + a["sn"][j] * (1 - k); a["sn"][j] = m / np.maximum(np.linalg.norm(m, axis=1, keepdims=True), 1e-12)
        return (min(int(r[0]), int(i[0])), max(int(r[1]), int(i[-1]) + 1)) if r[1] > r[0] else (int(i[0]), int(i[-1]) + 1)

    def register(s,w):
        for n in w:
            x = s.part.keys[n]
            if n not in s.keys or s.keys[n][0] is not x: 
                t = (getattr(s.part, "nkeys", None) or {}).get(n); t = None if t is None or len(t[0]) == 0 or t[0].max() >= len(x) else t
                i = np.flatnonzero(np.abs(x).max(1) > 1e-7).astype(np.int32)
                if t is None: s.turns.pop(n, None)
                else: s.turns[n] = t; i = np.union1d(i, t[0]).astype(np.int32)      # 向きだけ直す点も渡しておくと、毎回もとの向きに書き直される
                v = np.ascontiguousarray(x[i], np.float64); s.keys[n] = (x, s.d.hp_key(s.h, len(i), ptr(i), ptr(v)), float(np.linalg.norm(v,axis=1).max(initial=0)))


def _batch(renderer,changes):
    # ShapeJob (halo_shape.cpp)。部品の順・各キーの加算順を保って一括更新。
    jobs=np.empty(len(changes),dtype=[('shape',np.uintp),('vertices',np.uintp),
                  ('first','i4'),('count','i4'),('all','i4'),('lo','i4'),('hi','i4'),('pad','i4')])
    keys,weights=[],[]
    for i,(q,w,m,a) in enumerate(changes):
        q.register(w)
        jobs[i]=(q.h,a.ctypes.data,len(keys),len(w),q.all,0,0,0)
        keys.extend(q.keys[n][1] for n in w)
        weights.extend(w.values())
    ids=np.asarray(keys,np.int32)
    values=np.asarray(weights,np.float64)
    fn=getattr(renderer.d,"hp_ranges",None) if renderer.partial_uploads=="auto" else None
    gaps=np.zeros((len(jobs),2),np.int32)
    extra=(gaps.ctypes.data,) if fn else ()
    fn=fn or renderer.d.hp_batch
    fn.argtypes=[ctypes.c_int]+[ctypes.c_void_p]*(3+len(extra))
    fn.restype=None
    fn(len(jobs),jobs.ctypes.data,ids.ctypes.data,values.ctypes.data,*extra)
    for i,((q,w,m,a),lo,hi) in enumerate(zip(changes,jobs['lo'],jobs['hi'])):
        q.all=False
        lo,hi=q.turn(w,a,(lo,hi))
        # 法線補正はネイティブ処理の後で空白にも書くことがある。
        if gaps[i,0] and not q.turns:
            left,right=map(int,gaps[i])
            renderer._upload(m,a,None,int(lo),left)
            renderer._upload(m,a,None,right,int(hi))
            renderer.upload_stats["previous_bytes"]+=(right-left)*VTX.itemsize
        else:
            renderer._upload(m,a,None,int(lo),int(hi))
        renderer.shape[q.part.name]=w


def changed_ranges(before,after,first=0,end=None):
    """比較はGPUへ渡すバイト列。近接する変更をまとめ、断片化したら従来の範囲へ戻す。"""
    end = len(after) if end is None else end
    if first>=end:
        return []
    packed = np.dtype(f"V{VTX.itemsize}")
    changed = np.flatnonzero(before[first:end].view(packed)!=after[first:end].view(packed))+first
    if not len(changed):
        return []
    sizes = np.diff(changed)
    gaps = np.flatnonzero(sizes>9)
    if len(gaps)>=8:
        # 1部品8回を上限とし、一番大きな未変更区間から省く。
        gaps = np.sort(gaps[np.argsort(-sizes[gaps],kind="stable")[:7]])
    if changed[-1]-changed[0]+1-(sizes[gaps]-1).sum()>.9*(end-first):
        return [(first,end)]
    return [(int(a),int(b)+1) for a,b in zip(np.r_[changed[0],changed[gaps+1]],
                                           np.r_[changed[gaps],changed[-1]])]


def vertex_copy(a):
    # 構造化配列のフィールド単位コピーを避け、転送と同じ順で複写する。
    return a.view(np.uint8).copy().view(VTX)


def normal_input(part,V,g):
    """呼び出し元が同じ配列を上書きする場合にも、直前の法線入力を比較できるようにする。"""
    arrays = [part.V if V is None else V,part.T,g]
    if part.N is not None:
        arrays.append(part.N)
        if V is not None:
            arrays.extend((part.V,part.Nk))
    def snapshot(x):
        if x is None: return None
        x = np.asarray(x)
        return x.dtype,x.shape,x.tobytes()
    return V is None,tuple(map(snapshot,arrays))


class Renderer:
    # True は常に差分、False は常に従来の連続範囲。auto は更新の種類で選ぶ。
    partial_uploads = "auto"
    texture_max = 0
    _history = None

    def reset_history(s):
        """カットや再開を次の描画に通知。"""
        s._history = None

    def vectors(s):
        """直前の描画の現→前の変位（右・下が正のpx）と現在・前回の深度。"""
        s._bind()
        if not s._history: raise ValueError("履歴のある描画が必要です")
        w,h = s._history[0][:2]
        result = np.empty((h,w,4),np.float32)
        if not s.d.hr_vectors(w,h,ptr(result)): raise RuntimeError("移動量を読み出せません")
        return result

    def _temporal(s, look, w, h, time, view, proj):
        mode = {"off":0,"motion":1,"taa":2}[look.get("temporal","off")]
        if look.get("upscale") in ("dlss","dlaa"): mode=3
        if look.get("upscale")=="fsr3": mode=4
        if not mode:
            if getattr(s,"_temporal_on",False): s.d.hr_temporal(0,0,None)
            s._temporal_on = False
            s.reset_history()
            return proj,(0.,0.)
        key = (w,h,mode,look["preset"],look.get("upscale"),float(proj[3,2]),
               look.get("exposure"),look.get("saturation"),look.get("haze"))
        cut = not s._history or s._history[0]!=key or look.get("cut",False)
        eye = -view[:3,:3].T @ view[:3,3]
        if not cut:
            _,last,pos,forward,frame = s._history
            cut = time<last or time-last>.25 or np.linalg.norm(eye-pos)>3 or view[2,:3]@forward<.65
        phase = 0 if cut else (frame+1)%8
        path = ctypes.c_wchar_p(str(ROOT/"engine/temporal.hlsl"))
        if not s.d.hr_temporal(mode,int(cut),path): raise RuntimeError(s._err())
        s._temporal_on = True
        s._history = (key,time,eye,view[2,:3].copy(),phase)
        jitter = (0.,0.)
        if mode>=2:
            jitter = ((0,-.25,.25,-.375,.125,-.125,.375,-.4375)[phase],
                      (1/3,2/3,1/9,4/9,7/9,2/9,5/9,8/9)[phase]-.5)
            proj = proj.copy()
            proj[0] += 2*jitter[0]/w*proj[3]
            proj[1] -= 2*jitter[1]/h*proj[3]
        return proj,jitter
    def __init__(s):
        s.upload_stats = dict(calls=0,bytes=0,previous_bytes=0)
        s.d = dll(); s.d.hr_open.argtypes = [ctypes.c_wchar_p]
        s.d.hr_bones.argtypes = [ctypes.c_int, ctypes.c_void_p]; s.d.hr_bones.restype = ctypes.c_int
        s.d.hr_scene_new.argtypes = []; s.d.hr_scene_new.restype = ctypes.c_int
        s.d.hr_scene_bind.argtypes = [ctypes.c_int]; s.d.hr_scene_bind.restype = ctypes.c_int
        s.d.hr_scene_free.argtypes = [ctypes.c_int]; s.d.hr_scene_free.restype = ctypes.c_int
        s._sid = -1
        if sys.platform == "darwin":
            from ..window import check_video_session
            check_video_session()  # 窓を出さない描画でもhr_openの中でSDLの画面を初期化する
        startup = nullcontext()
        if sys.platform == "win32":
            from .gpu import wanted
            if not wanted():
                from .compute import d3d_startup
                from ..win_shaders import prepare
                prepare(ROOT)
                startup = d3d_startup()
        with startup:
            if not s.d.hr_open(str(ROOT / "engine/shaders.hlsl")):
                raise RuntimeError(open_error(s._err()))
        sid = int(s.d.hr_scene_new())
        if sid < 0: raise RuntimeError(s._err())
        s._sid = sid
        s._surface_fx = None
        from .ice_geometry import Geometry
        s._ice_geometry = Geometry()
        s._flow = None
        s.tex, s.mat, s.mesh, s._mesh_cache, s.shape = {}, {}, {}, {}, {}; s._drive = s._sky = s._cube = None

    def __del__(s):
        sid = getattr(s, "_sid", -1)
        if sid >= 1:
            try: s.d.hr_scene_free(sid)
            except Exception: pass
            s._sid = -1

    def _bind(s):
        sid = getattr(s, "_sid", -1)
        if sid >= 0 and not s.d.hr_scene_bind(sid): raise RuntimeError(s._err())

    def _err(s): return s.d.hc_error().decode("utf8", "replace")

    def _m(s, m, cutout=False):
        material_key = (id(m),"cutout") if cutout else id(m)
        if material_key in s.mat: return s.mat[material_key][0]
        if m.solid is not None and (m.role not in ("world", "metal", "cloth") or m.iris or any(x is not None for x in (m.texture, m.normal, m.orm))):
            raise ValueError(f"{m.name}: 立体材質は画像なしの world、metal、cloth に指定してください")
        def image(x, color):
            if x is None: return -1
            keep_alpha = bool((cutout or hasattr(m,"model_maps")) and color)
            k = (id(x), color, keep_alpha)
            if k not in s.tex:
                a = np.asarray(x, np.uint8)
                if not keep_alpha and not hasattr(m,"model_maps") and s.texture_max and max(a.shape[:2]) > s.texture_max:
                    from ..graphics import reduce_texture
                    a = reduce_texture(a, s.texture_max, color)
                a = np.ascontiguousarray(a if keep_alpha else np.dstack([a[..., :3], np.full(a.shape[:2], 255, np.uint8)]))
                ti = s.d.hr_texture(a.shape[1], a.shape[0], ptr(a), color)
                if ti < 0: raise RuntimeError(s._err())
                s.tex[k] = (ti, x)
            return s.tex[k][0]
        t, tn, to = image(m.texture, 1), image(m.normal, 0), image(m.orm, 0)
        r = m.role; n = m.noise or (0, (0, 0, 0), 0); a, b = m.iris or ((0, 0, 0), (0, 0, 0))
        ro, mt, fuzz, rl = REAL[r]; rl = rl if m.relief is None else m.relief
        if rl is not None and rl[0] not in RELIEF: raise ValueError(f"{m.name}: 凹凸の種類 {rl[0]!r} はありません。使えるのは {'、'.join(RELIEF)}")
        real = [*((RELIEF[rl[0]], 1 / rl[1], rl[2]) if rl else (0, 1, 0)), (tn >= 0) + 2 * (to >= 0), ro if m.rough is None else m.rough, mt if m.metal is None else m.metal, 1., EYE.get(getattr(m, "kind", None), 0) if r == "flat" else fuzz if m.fuzz is None else m.fuzz]
        k_ = ink_scale(m)      # 線の色を材質で決めるとき（Material.ink_color）は、色を k_ で割り、点の色へ k_ を掛けておく。面の色は変わらず、線だけがその色になる
        p = np.array([*(np.asarray(m.color[:3], float) / k_), 1, *(getattr(m, "shade", None) or SHADE[r]), m.receive, m.sphere, m.gloss or GLOSS.get(r, 0), RIM.get(r, 0) if m.rim is None else m.rim, m.emit, n[0], n[2], m.ink, ROLE[r], *n[1], 1, 2. if m.iris else 1. if m.texture is not None else 0., float(m.vcol or getattr(m, "ink_color", None) is not None), m.alpha, float(m.world or r in ("world", "water")), *a, m.through, *b, float(m.both), *real], np.float32)
        if m.solid is not None:
            # 瞳とは排他。既存の定数バッファの p3.xyz, irisA.rgb, irisB.rgb を使う。
            p[32:35], p[24:27], p[28:31] = m.solid.constants()
            p[3], p[19] = m.solid.state()  # base.a、noiseCol.a。透明度は p2.z
            # 立体材質には法線画像がない。p4.z の負値で世界の地面だけを識別する。
            if s._surface_fx and any(m is item for item in s._ground_mats): p[38] = -1
            defaults = {"cloth": (.78, 0., .28), "leather": (.43, 0., 0.),
                        "velvet": (.89, 0., 1.25), "metal": (.32, .96, 0.)}
            if m.solid.kind in defaults:
                for slot, value, default in zip((36, 37, 39), (m.rough, m.metal, m.fuzz), defaults[m.solid.kind]):
                    if value is None: p[slot] = default
        if cutout: p[20] = 3.  # p2.x。雨と同じUVの抜き
        if m.behind and not m.both: p[31] = -m.behind  # irisB.w。負の値は、2で割った余りが、裏側を奥へずらす量 m
        if hasattr(m,"model_maps"):
            from ..modelkit_direct import constants
            constants(m,p)
        override=getattr(m,"rim_role",None)
        if override and not p[23] and r in ("skin","hair","cloth","metal"):
            p[23]=-(1+ROLE[override])   # 縁光だけの分類。通常の材質はそのまま。
        if not hasattr(m,"model_maps") and m.solid is None and not m.world and r not in ("world","water"):
            from ..vfx.skin import KINDS, kind
            p[31] += (-2 if p[31] < 0 else 2)*KINDS.index(kind(m))   # 体の光をどこへ乗せるか（vfx/body.py の where）
        if getattr(m, "luster", None) is not None:
            from ..shade.luster import constants as shine
            to = shine(m, p, to, image)      # つやを重ねるアニメ塗り（作品の luster.json）。マットキャップは、トゥーンで空いている to の枠へ入れる
        mi = s.d.hr_material(ptr(p), t, tn, to)
        if mi < 0: raise RuntimeError(s._err())
        finish=getattr(s,"optical_materials",{}).get(m.name)
        if finish and r not in ("flat","water"):
            from ..lighting.advanced import material
            if not hasattr(s.d,"hr_finish") or not s.d.hr_finish(mi,ptr(material(finish))):
                raise RuntimeError("光学材質に対応したDLLが必要です。engine/build.cmd")
        s.mat[material_key] = (mi, m); return mi

    def show(s, name, on=True):
        """登録した部品を一時的に隠す・出す（影も）"""
        s._bind()
        if name in s.mesh:
            record = s._mesh_cache[name]
            record["hidden"] = not on
            s._ice_geometry.show(name,on)
            for k in record.get("tufts") or record.get("grove") or (s.mesh[name][0],):
                s.d.hr_show(k, int(on))

    def clear(s):
        s.face_fill_head=None
        s._bounce_owner=None
        s.dynamic_shade=None
        s._shade_pose=None
        s._shade_bound=False
        s._water_owner=None
        s._bind()
        s.d.hr_clear()
        s.reset_history()
        s._cube = s._sky = s._surface_fx = s._ground_mats = s._flow = None
        s._ice_geometry = type(s._ice_geometry)()
        s.tex, s.mat, s.mesh, s._mesh_cache, s.shape = {}, {}, {}, {}, {}

    def replace_ground(s, part, topology_changed):
        """足跡の局所細分化で面数が変わるときだけ置換。減衰だけなら既存頂点を更新。"""
        name = part.name
        if name != "world.ground" or name not in s.mesh: raise ValueError("登録済みの地面が必要です")
        s._bind()
        old, a = s.mesh[name]
        if topology_changed:
            if not hasattr(s.d, "hr_replace_ground"): raise RuntimeError(lack("地形の変形", "地形変形には engine/build.cmd の実行が必要です"))
            cache = s._mesh_cache.pop(name)
            del s.mesh[name]
            try:
                s.add(part, skip_weld=True)
                added, v = s.mesh[name]
                if not s.d.hr_replace_ground(old, added): raise RuntimeError(s._err())
                s.mesh[name] = (old, v)
            except Exception:
                s.mesh[name], s._mesh_cache[name] = (old, a), cache
                raise
        else:
            a["p"] = part.V
            a["sn"] = normals(part.V, part.T, None)
            a["n"] = a["sn"] if part.N is None else part.N
            a["c"][:,3] = part.solid_xyz[:,2]
            s.d.hr_update(old, ptr(a))
        s._cube = None

    def _water_frame(s, t, frame):
        if s._surface_fx:
            cfg = s._surface_fx[0]
            frame[154] = float(cfg.get("ice_clarity",0)>0 and cfg.get("ice_objects", True))
            frame[155] = float(cfg.get("deform_footprints",False))
        if s._flow is None: return
        frame[163]={"stream":1,"coast":2,"kibune":3}.get(getattr(s._flow,"profile","default"),0)
        if getattr(s._flow,"resident",False):
            from ..world.resident import bind
            if bind(s,s._flow,float(t),frame): return
        if not hasattr(s.d, "hr_flow"): raise RuntimeError(lack("水面", "流体には engine/build.cmd の実行が必要です"))
        s._water_owner=None
        state = s._flow.seek(float(t))
        grid, drops = state.grid, state.drops
        n, count = len(grid), len(drops)
        if grid.shape!=(n,n,4) or drops.shape!=(count,8) or n>256 or count>4096:
            raise ValueError("流体の格子または雨粒数が不正です")
        crests = state.crests if state.crests is not None else ()
        sheet = state.sheet if state.sheet is not None else ()
        if any(len(a) and a.shape!=(len(a),8) for a in (sheet,crests)):
            raise ValueError("波頭の頂点は8成分です")
        data = np.empty(n*n*4+(count+len(crests)+len(sheet))*8,np.float32)
        data[:n*n*4] = grid.ravel()
        # 砕波がある場面は最初の粒が現れる前、最後の泡が消えた後も
        # 同じ法線の補間と反射式で描く。粒の有無だけで水面が切り替わらないようにする。
        if state.aeration is not None or getattr(s._flow,"breakers",0)>0:
            # 法線XYをhalf2にまとめ、同じ16バイトの格子に泡の密度を収める。
            # 物理状態・衝突・外部に返す格子の精度は変えない。
            normal=np.ascontiguousarray(grid[:,:,2:],np.float16)
            pair=data[:n*n*4].reshape(n,n,4)
            pair[:,:,2]=normal.view(np.float32)[:,:,0]
            pair[:,:,3]=0 if state.aeration is None else state.aeration
            frame[162]=1
        data[n*n*4:n*n*4+count*8] = drops.ravel()
        frame[148:154] = [*state.bounds, n, count]
        if len(crests) or len(sheet):
            start=n*n*4+count*8
            end=start+len(crests)*8
            if len(crests): data[start:end] = crests.ravel()
            if len(sheet): data[end:] = sheet.ravel()
            frame[160]=end//4
            if not s.d.hr_flow_surf(n,count,len(crests),len(sheet),ptr(data)): raise RuntimeError(s._err())
        elif not s.d.hr_flow(n, count, ptr(data)): raise RuntimeError(s._err())

    def footprints(s, prints):
        """接地履歴を時刻ごとに置き換える。XY・向き・長さ・幅・深さ・秒・残存率。"""
        if s._surface_fx is None: return
        cfg, ground = s._surface_fx
        a = np.asarray(prints, np.float32)
        if not a.size: a = np.empty((0, 8), np.float32)
        if a.ndim != 2 or a.shape[1] != 8 or len(a) > 64 or not np.isfinite(a).all():
            raise ValueError("足跡には最大64行、8列の有限値が必要です")
        if not hasattr(s.d, "hr_weather"):
            raise RuntimeError(lack("雨・足跡・氷", "降雨・足跡・氷の描画には engine/build.cmd で DLL を更新してください"))
        n = len(a)
        amount = 0 if s._flow is not None else cfg.get("rain",0)
        rain = round(amount*8192)
        data = np.zeros(8+12*n, np.float32)
        data[:8] = [n, rain, cfg.get("puddles", 0), amount,
                    (cfg["seed"]*0.618033989 % 1)*83, cfg.get("splash", 1),
                    cfg.get("ice_clarity", 0), cfg.get("ice_ior", 1.31)]
        splash = data[2] > 0 and data[5] > 0
        if n:
            rows = data[8:].reshape(n,12)
            rows[:,:8] = a
            active = (a[:,6] <= 1.25) & (a[:,7] > 0)
            if data[2] > 0 and active.any():
                x, y = a[active,:2].T.astype(float)
                rows[active,8] = ground.surface(x,y)
                if ground.cuts: rows[active,9] = ground.cuts.depth(x,y)
                rows[active,10] = ground.slope(x,y,.06)
                rows[active,11] = 1
                splash = splash and np.any(a[active,6] <= .45)
            else: splash = False
        s._bind()
        if not s.d.hr_weather(ptr(data), n, rain, int(splash)): raise RuntimeError(s._err())

    def add(s, part, bones=None, V=None, recalc_normals=True, skip_weld=False, edited=False, N=None):
        """部品を登録する。bones: 骨の名前 → 番号（骨で動く部品だけ）。同じ名前で呼び直すと形だけ更新する。
        recalc_normals=False で位置のみ高速更新（粒・雪など向け）。skip_weld=True で weld を省略。
        edited=True：直接編集の描き直し。前に送った形と比べ、向きは動いた所のまわりだけ計算する（値は全部の計算と同じ）。
        N：呼ぶ側で計算済みの向き（normals と同じ値）。登録済みの部品の更新だけで使う"""
        s._bind()
        P = part.V if V is None else V
        fresh = part.name not in s.mesh
        if fresh and part.name == "world.ground": s._flow = getattr(part,"fluid",None)
        if fresh and getattr(part, "surface_fx", None):
            s._surface_fx = part.surface_fx
            s._ground_mats = part.mats
            s.footprints([])
        if not fresh and ("tufts" in s._mesh_cache[part.name] or "grove" in s._mesh_cache[part.name]):
            # 直接編集された部品は初回更新時に通常の可変メッシュへ戻す。
            s.show(part.name, False)
            del s.mesh[part.name], s._mesh_cache[part.name]
        elif part.name not in s.mesh and V is None and not skip_weld and getattr(part, "tufts", None) and hasattr(s.d, "hr_tufts2"):
            from ..world.instances import upload
            if upload(s, part): return
        if part.name in s.mesh:
            k, a = s.mesh[part.name]
            cache = s._mesh_cache[part.name]
            if len(P)!=len(a):
                raise ValueError(f"{part.name}: 頂点数が変化したため再登録が必要です")
            # 初回の全更新は静止物の描画範囲を無効にする。以降は自作背景を部分更新できる。
            delta = part.name.startswith("world.model.") and cache.get("moved",False)
            auto = s.partial_uploads=="auto"
            # 変形キーのない背景は法線の全入力が一致すれば再計算も省く。
            last = cache.pop("normal_input",None)
            inputs = None
            g = None if skip_weld else cache["weld"]
            if recalc_normals and g is None and not skip_weld:
                g = part.weld if part.weld is not None else weld(part.V, 1e-6)
                cache["weld"] = g
            if auto and part.name.startswith("world.model.") and recalc_normals and not part.keys:
                inputs = normal_input(part,V,g)
                if delta and inputs==last:
                    cache["normal_input"] = last
                    s._ice_geometry.update(part,a)
                    s.upload_stats["previous_bytes"] += a.nbytes
                    return
            old = vertex_copy(a) if delta and s.partial_uploads is True else None
            a["p"] = P
            s._ice_geometry.update(part,a)
            if "shape" in cache: cache["shape"].all = True   # 次の pose で全部の点を書き直す
            if recalc_normals:
                if N is None: N = s._edited(part, g, cache) if edited and V is None and g is not None and part.N is not None else normals(P, part.T, g)
                a["sn"] = N
                a["n"] = N if part.N is None else s._n(part, V, g, N, cache)
            if hasattr(part,"model_uv"):
                from ..modelkit_direct import vertex
                vertex(part,a)
            if delta:
                s._upload(k,a,old,0,len(a))
            else:
                s.d.hr_update(k, ptr(a))
                cache["moved"] = True
            if inputs is not None: cache["normal_input"] = inputs
            return
        g = None if skip_weld else (part.weld if part.weld is not None else weld(part.V, 1e-6))
        cache = {"weld": g, "rest_N": None, "N_ref": None, "unit_N": None, "Nk_ref": None, "Nk_arr": None}
        if not part.W:
            cache["optical_faces"]=part.T
            solid=np.array([m.shadow and m.alpha>=.5 for m in part.mats])   # VX28 効果の光を遮る面
            cache["blocks"]=part.T if solid.all() else part.T[solid[part.mat]]
        if getattr(s,"optical_materials",None):
            from ..lighting.diffusion import register
            cache["diffusion"]=register(part,s.optical_materials)
        N = normals(P, part.T, g)
        a = np.zeros(len(P), VTX); a["p"], a["sn"] = P, N
        a["n"] = N if part.N is None else s._n(part, V, g, N, cache)   # 線は形の法線、陰影は指定の法線
        a["uv"] = 0 if part.uv is None else part.uv; a["c"] = 1
        if part.col is not None: a["c"][:, :3] = part.col[:, :3]
        if any(getattr(m, "ink_color", None) is not None for m in part.mats): ink_paint(part, a)
        if any(m.solid is not None for m in part.mats):
            from ..shade.solid import pack
            pack(part, a)
        a["ink"] = 1 if part.ink is None else part.ink
        if part.ridge is not None: a["ink"] = np.minimum(a["ink"], 1) + 2 * np.round(np.clip(part.ridge, 0, 60))
        if part.wind is not None and not part.W: a["j"] = np.round(np.clip(part.wind, 0, 1) * 255)
        if part.W:
            from ..modeling.weights import output_skin
            j, w = output_skin(part,bones)
            if j.size and (j.min() < 0 or j.max() >= MAX_BONES):
                raise ValueError(f"{part.name}: 骨の番号が範囲 0〜{MAX_BONES - 1} を外れています")
            a["w"], a["j"] = w, j
        if hasattr(part,"model_uv"):
            from ..modelkit_direct import vertex
            vertex(part,a)
        if fresh and V is None and not skip_weld and getattr(part, "grove", None) and hasattr(s.d, "hr_grove_blocks"):
            from ..world.grove import upload
            if upload(s, part, a): return
        o = np.argsort(part.mat, kind="stable"); I = np.ascontiguousarray(part.T[o], np.uint32)
        k = s.d.hr_mesh(len(a), ptr(a), I.size, ptr(I))
        if k < 0: raise RuntimeError(s._err())
        s._ice_geometry.update(part,a)
        s.mesh[part.name] = (k, a); s._mesh_cache[part.name] = cache; m = part.mat[o]
        for q in np.unique(m):
            r = np.flatnonzero(m == q)
            M = part.mats[q]
            flags = (int(M.double) | 2 * (not M.shadow) | 4 * (M.ink <= 0) | 8 * (M.alpha < 1 or getattr(M,"model_maps",{}).get("mode")=="BLEND")
                     | 16 * (not M.visible) | 32 * (part.name in ("world.lamp","world.ground"))
                     | 64 * (part.wind is not None) | 256 * (part.name == "world.ground"))
            if part.name.partition("@")[0] in ("world.tree","world.cherry","world.pine","world.rock"):
                flags |= (512 if "@" in part.name else 0) | (1024 if M.name == "leaf" else 0)
            masked = getattr(M,"cutout",False)
            if part.W and M.texture is not None:
                from ..world.rain_garment import cutout
                masked = cutout(M, part.name)
            s.d.hr_item(k, int(r[0]) * 3, len(r) * 3, s._m(M,masked), flags)

    def replace(s, part, a):
        """登録した部品の頂点の並びを、位置と向きを書き直した a に取り替えて、GPUへ送る"""
        k = s.mesh[part.name][0]
        s.mesh[part.name] = k, a
        s._ice_geometry.update(part, a)
        s.d.hr_update(k, ptr(a))
        s._mesh_cache[part.name]["moved"] = True

    def patch(s, name, lo, hi, V=None, C=None):
        """登録した部品の lo〜hi 番の点だけ、場所か色を替える（雪と湿り。world/snow.py）"""
        s._bind()
        k, a = s.mesh[name]
        if V is not None: a["p"][lo:hi] = V
        if C is not None: a["c"][lo:hi, :3] = C
        cache = s._mesh_cache[name]
        if V is not None and not cache.get("moved"):
            s.d.hr_update(k, ptr(a))        # 初回は全部送る。画面の外を省く範囲が、登録した時の形のまま残らないように
            cache["moved"] = True
        else:
            s._upload(k, a, None, lo, hi)
        if not s._cube or s._cube[0] != "held": s._cube = None      # 時刻の区切りで写している間は、少しずつの送り直しでは写し直さない

    @staticmethod
    def _edited(part, g, cache):
        """直接編集した部品の面の向き。前の形が分かれば、動いた点に触れる所だけ計算し直す"""
        V, T, old = part.V, part.T, cache.get("edited")
        if old is None or old[1] is not T or old[2] is not g or len(old[0]) != len(V): N, f = normals(V, T, g), None
        else:
            m = np.flatnonzero((old[0] != V).any(1)); N, f = old[3:]
            if len(m): f = f or Fan(T, g); i = f.touched(m); N = N.copy(); N[i] = f.normals(i, V)[0]
        cache["edited"] = (V, T, g, N, f); return N

    def _n(s, part, V, g, N, cache=None):
        if len(part.N) != len(part.V): raise ValueError(f"{part.name}: 法線の数 {len(part.N)} が点の数 {len(part.V)} と違います")
        if cache is None:
            n = unit(part.N)
            if V is None: return n
            r = follow_normals(n, normals(part.V, part.T, g), N)
            if part.Nk is None: return r
            if len(part.Nk) != len(n): raise ValueError(f"{part.name}: Nk の数 {len(part.Nk)} が点の数 {len(n)} と違います")
            return unit(n + (r - n) * np.asarray(part.Nk, float)[:, None])
        if cache["N_ref"] is not part.N:
            cache["unit_N"] = unit(part.N); cache["N_ref"] = part.N
        n = cache["unit_N"]
        if V is None: return n
        if cache["rest_N"] is None: cache["rest_N"] = normals(part.V, part.T, g)
        r = follow_normals(n, cache["rest_N"], N)
        if part.Nk is None: return r
        if len(part.Nk) != len(n): raise ValueError(f"{part.name}: Nk の数 {len(part.Nk)} が点の数 {len(n)} と違います")
        if cache["Nk_ref"] is not part.Nk:
            cache["Nk_arr"] = np.asarray(part.Nk, float)[:, None]; cache["Nk_ref"] = part.Nk
        return unit(n + (r - n) * cache["Nk_arr"])

    def _shape(s, p):
        """部品の表情・補正を C++ に渡しておく。{キー: (元の配列, 番号)}"""
        c = s._mesh_cache[p.name]; q = c.get("shape")
        if q is None or q.part is not p or q.V is not p.V or q.N is not p.N: q = c["shape"] = Shape(p, c)
        return q

    def _upload(s,mesh,a,old,lo,hi):
        if hi<=lo: return
        ranges = [(lo,hi)] if old is None else changed_ranges(old,a,lo,hi)
        stats = s.upload_stats
        stats["previous_bytes"] += (hi-lo)*VTX.itemsize
        for start,end in ranges:
            s.d.hr_update_part(mesh,start,end-start,ctypes.c_void_p(a.ctypes.data+start*VTX.itemsize))
            stats["calls"] += 1
            stats["bytes"] += (end-start)*VTX.itemsize

    def set_skin(s,name,skin):
        s._bind()
        mesh,a = s.mesh[name]
        old = vertex_copy(a) if s.partial_uploads else None
        a["j"],a["w"] = skin
        s._upload(mesh,a,old,0,len(a))

    def pose(s, base, D, P, f, root, weights=None, *, tolerance=0.):
        """f コマ目の姿勢にする。表情 weights {名前: 量} と、姿勢から決まる補正 base.drive() を形に掛け、骨を送る。部品は add 済みのこと"""
        s._bind()
        s._posed = base
        if D.shape[1]==1:
            w={k:float(np.ravel(a)[0]) for k,a in base.drive(D).items()}
        else:
            if s._drive is None or s._drive[0] is not D or s._drive[1] is not base:
                s._drive = (D, base, {k: np.broadcast_to(np.ravel(a), (D.shape[1],)) for k, a in base.drive(D).items()})
            w = {k: float(a[f]) for k, a in s._drive[2].items()}
        for k, a in (weights or {}).items(): w[k] = w.get(k, 0.) + float(a)
        s.apply_shapes(base.parts.values(), w, tolerance=tolerance)
        M=base.rig.matrices(D, P, f, root)
        s.bones(M)
        return M

    def apply_shapes(s, parts, w, *, tolerance=0.):
        """複数人でも部品ごとに表情と補正を送り、骨の更新は最後にまとめる。"""
        changes=[]
        if tolerance:
            from ..move import live_pose
        batch=tolerance and live_pose.enabled and s.partial_uploads is not True and hasattr(s.d,'hp_batch')
        for p in parts:
            if p.name not in s.mesh or not p.keys: continue
            k = {n: a for n, a in w.items() if n in p.keys and abs(a) > 1e-4}
            prev=s.shape.get(p.name,{})
            if prev != k:
                if tolerance and prev and k and s._shape(p).within(prev,k,tolerance):
                    continue
                m, a = s.mesh[p.name]
                if batch:
                    changes.append((s._shape(p),k,m,a))
                    continue
                # hp_apply が変更のある区間を返す。auto では二度目の探索をしない。
                old = vertex_copy(a) if s.partial_uploads is True else None
                lo,hi = s._shape(p).apply(k,a)
                s._upload(m,a,old,int(lo),int(hi))
                s.shape[p.name] = k
        if changes:_batch(s,changes)

    def body_box(s):
        """骨で動く部品の、休止の姿の範囲。体に掛ける効果の進む向きに使う"""
        rows = [k for k, (_, a) in s.mesh.items() if len(a) and a["w"][0].any()]
        now = getattr(s, "_box", None)
        if now is None or now[0] != rows:
            P = [np.asarray(s.mesh[k][1]["p"], float) for k in rows]
            now = s._box = rows, (np.min([p.min(0) for p in P], 0), np.max([p.max(0) for p in P], 0)) if P else (np.zeros(3), np.ones(3))
        return now[1]

    def bones(s, M):
        s._bind()
        M = np.ascontiguousarray(M, np.float32)
        if len(M) > MAX_BONES: raise ValueError(f"骨の数 {len(M)} が上限 {MAX_BONES} を超えています")
        if not s.d.hr_bones(len(M), ptr(M)): raise RuntimeError(s._err())
        s._shade_pose=M

    def _lamps(s, lamps, c, r, maximum=LAMP_SHADOWS, limit=LAMPS):
        """灯りを送る。人物（中心 c・半径 r）に近い物から影を付ける。戻り値：数"""
        q = [(l, float(np.linalg.norm(np.asarray(l[:3], float) - c))) for l in lamps if l[4] >= .02]; q.sort(key=lambda x: -x[0][4] * (1 - x[1] / (x[0][5] + r)) if x[1] < x[0][5] + r else x[1])
        s.light_stats=dict(eligible=len(q),limit=limit,overflow=max(0,len(q)-limit))
        q = q[:limit]; a = np.zeros(len(q), LAMP); k = 0
        s._lt_lights = [l for l,d in q]
        for i, (l, d) in enumerate(q):
            a["p"][i], a["c"][i] = [*l[:3], l[5]], [*(np.asarray(l[3], float) * l[4]), -1]
            if (len(l)==6 or l[6]["shadow"]) and k < min(maximum,LAMP_SHADOWS) and .3 < d < l[5] + r: a["m"][i] = perspective(2 * math.degrees(min(math.asin(min(r * 1.15 / d, 1.)), 1.3)), 1., .35, l[5] + 1) @ look_at(l[:3], c); a["c"][i, 3] = k; k += 1
        s._lamp_buffer = a
        if not s.d.hr_lamps(len(a), ptr(a)): raise RuntimeError(s._err())
        s.light_shadows = k
        return len(a)

    def _probe_target(s, look, size, ss):
        """途中再生で六面を作るときだけ、表示しない画面をSDL_GPUの最小寸法にする。"""
        # 六面は halo_gpu.cpp が各256角に固定する。窓用の read=False と区別する。
        if hasattr(s.d, "hg_info"):
            return dict(look, upscale="native"), (16, 16), 1
        return look, size, ss

    def _around(s, c):
        """映り込みを写す場所と、写し直すかを決める値（場所・背景の部品の数）"""
        p = np.round(c * [.5, .5, 0]) * 2 + [0, 0, c[2] + .5]
        return p, (tuple(np.round(p, 1)), sum(n.startswith("world.") for n in s.mesh))

    @staticmethod
    def _lamp_key(lamps, look):
        """同じ数の灯りでも、位置・色・強さ・範囲や影の変更で六面を写し直す。"""
        return (look.get("lamp_shadows", LAMP_SHADOWS),
                tuple((*l[:3], tuple(l[3]), l[4], l[5], len(l) == 6 or l[6]["shadow"]) for l in lamps))

    def _probe(s, p, key):
        """写実の反射を登録。戻り値は無効 0・六面 1・環境光 2。キーは描画成功後に確定する。"""
        if getattr(s, "_lt_env", None) is not None:
            return 2
        if s._cube == key:
            return 1
        # 各面の平行移動だけを入れ替える。逆行列を求めてから送信用の単精度にする。
        views = _PROBE_VIEWS.copy()
        views[:, :3, 3] = -views[:, :3, :3] @ p
        vp = _PROBE_PROJ @ views
        q = np.empty((6, 2, 4, 4), np.float32)
        q[:, 0], q[:, 1] = vp, np.linalg.inv(vp)
        # ここでは行列の登録だけ。六面を作る描画が成功するまで再利用しない。
        s._cube = None
        if not s.d.hr_probe(ptr(q), ptr(np.ascontiguousarray(p, np.float32))):
            s.reset_history()
            raise RuntimeError(s._err())
        return 1

    def _air(s, sky, hz):
        """計算した空を送る。明るさは、設計値の地平線の明るさに合わせる。戻り値 (地平線, 天頂, 太陽の色)"""
        a, c = air(sky["sun_pitch"], .4 + 2.4 * sky["haze"]); lum = np.array([.2126, .7152, .0722]); h = a.shape[0]; ring = a[int(h * .56):int(h * .62), a.shape[1] // 4:, :3].mean((0, 1)); k = float(hz @ lum) / max(float(ring @ lum), 1e-6)
        if s._sky is None or s._sky[0] is not a or abs(s._sky[1] - k) > 1e-6: b = np.ascontiguousarray(np.minimum(a * [k, k, k, 1], 12), np.float32); s.d.hr_sky(b.shape[1], b.shape[0], ptr(b)); s._sky = (a, k)
        return ring * k, a[-3:, :, :3].mean((0, 1)) * k, c / max(c.max(), 1e-6)

    def frames(s, indices, draw, *, depth=3):
        """連続出力。draw(i, read) はこの描画器の frame(..., read=read) を返す。

        既定は最大2コマ先行。同期する場合は depth=1。加工は返ってきた画像に行う。
        """
        from .readback import frames
        return frames(s, indices, draw, depth=depth)

    def frame(s, view, proj, sky, look, size=(1280, 720), ss=2, head=(0, 0, 1.5), focus=(0, 0, .8), radius=1.6, time=0., lines=0., line_center=(.5, .5), flash=0., vignette=.12, shadows_once=False, lamps=(), dim=(1, 1, 1), world_dim=(1, 1, 1), ground=None, read=True, focal=None, wind=None, actor_pos=None, vfx=None, _held=None):
        """1枚描いて (高さ,幅,3) の uint8 を返す。sky・look は spec の辞書。
        shadows_once=True で直前のシャドウマップが有効かつ光VP不変なら再描画を省く。
        lamps: 灯り (x, y, z, 色(線形), 強さ, 届く距離) の並び（近くて強い順に64個まで。影は人物に近い4つ）。dim・world_dim: 夜に人物・ワールドの色へ掛けた割合。ground: 足元の地面の色（線形）。focal: (ピントの合う奥行き m, 焦点距離 mm)。look["aperture"]（F値）と合わせてぼかす。wind: 風の辞書（speed・yaw・gust）。草木が揺れる。actor_pos: 人物の足元世界座標 None または (x, y, z[, radius[, strength]])。近くの草・花を外側へ押し分ける。read=False で絵を読み戻さない（窓へ出すとき）。look["bounce"]: 照り返し 0〜1。look["contact"]: 物の近くの柔らかい陰 0〜1（無ければ0）"""
        s._bind()
        if _held and not read:
            look, size, ss = s._probe_target(look, size, ss)
        # R25 時刻が進む作品の映り込みは、区切りの時刻に1回だけ写す。途中から描く時は、区切りの時刻の空で写してから描くので、順番によらず同じ絵になる
        back, held = (_held["back"], None) if _held else (0., sky.get("held"))
        hold = _held and _held["key"]
        pos = _held and _held["pos"]
        if held:
            sky = {k: v for k, v in sky.items() if k != "held"}
            if look["preset"] == "real" and proj[3, 2] and look.get("upscale", "native") in ("native", "linear", "fsr1") and look.get("temporal", "off") == "off" and not {"_lighting", "_hdr", "_rooms"} & look.keys():
                # カットの境で風や灯りを替えた場合は、同じ区切りでも写し直す。
                breeze = (wind["speed"], wind["yaw"], wind["gust"]) if wind and wind["speed"] > 0 else None
                pos, around = s._around(np.asarray(focus, float))
                key = ("held", held[0], *around, s._lamp_key(lamps, look), breeze)
                if s._cube != key and held[1] > 1e-4:
                    eye = -view[:3, :3].T @ view[:3, 3]
                    drift = held[3] if len(held) > 3 else lambda t: None
                    try:
                        drift(time - held[1])
                        s.frame(look_at(eye, eye + [0, 0, 1.]), proj, held[2], look, size, ss, head, focus, radius, time - held[1], lamps=lamps, dim=dim, world_dim=world_dim, ground=ground, read=False,
                                wind=wind, actor_pos=actor_pos, _held=dict(key=key, pos=pos, back=held[1]))
                    finally:
                        drift(time)
                hold = key
        out_w, out_h = size
        method = look.get("upscale","native")
        scale = look.get("scale",100)
        if method not in ("native","linear","fsr1","dlss","dlaa","fsr3") or not 50<=scale<=100:
            raise ValueError("拡大指定が不正です")
        if method!="native":
            w,h = (max(16,(x*scale+99)//100) for x in size)
            if method=="dlaa": w,h=size
            if method=="dlss" and scale==67: w,h=((x*2+1)//3 for x in size)
            ss = 1
        else:
            w,h = size
        proj,jitter = s._temporal(look,w,h,time,view,proj)
        if s._history: ss=1
        if not s.d.hr_size(w, h, ss): raise RuntimeError(s._err())
        blockers = look.get("blockers")
        if hasattr(s.d, "hr_view"):
            count = 0 if blockers is None else len(blockers)
            if count and (blockers.dtype != np.float32 or blockers.shape != (count,10) or not blockers.flags.c_contiguous):
                raise ValueError("遮蔽用の三角形が不正です")
            s.d.hr_view(ctypes.c_float(look.get("distance",0)), ctypes.c_float(look.get("leaf_lod",0)),
                        count, ptr(blockers) if count else None)
        y, p = math.radians(sky["sun_yaw"]), math.radians(sky["sun_pitch"]); L = np.array([math.sin(y) * math.cos(p), -math.cos(y) * math.cos(p), math.sin(p)]); VP = proj @ view; eye = -view[:3, :3].T @ view[:3, 3]; sun = lin(sky["sun_color"]); sun = sun / max(sun.max(), 1e-3); hz, tp, phys = lin(sky["horizon"]), lin(sky["top"]), look.get("sky", "paint") == "physical"
        if "haze" in look: sky = dict(sky,haze=look["haze"])
        if phys:
            hz, tp, physical = s._air(sky, hz)
            if not sky.get("_direct"): sun = physical
        elif s._sky is not None: s.d.hr_sky(0, 0, None); s._sky = None
        far = max(radius, look["shadow_far"]) if "shadow_far" in look else max(26, radius * 9)
        is_ortho = not bool(proj[3, 2])
        f = np.zeros(192, np.float32)
        f[:16], f[48:64] = VP.ravel(), np.linalg.inv(VP).ravel()
        # 影の投影はカメラの向きによらない。変更され得る中心や方向は値で保存。
        key = (*focus, *L, radius, far)
        if getattr(s, "_shadow_view_key", None) != key:
            center = np.asarray(focus, float)
            def light(r):
                return ortho(2*r, 1, 1, 2+6*r) @ look_at(center + L*(1+3*r), center)
            f[16:32], f[32:48] = light(radius).ravel(), light(far).ravel()
            s._shadow_views = f[16:48].copy()
            s._shadow_view_key = key
        else:
            f[16:48] = s._shadow_views
        px = 2 / (proj[1, 1] * h)   # 透視：距離1での1画素、平行：そのまま1画素 m
        mode = dict(toon=0, real=1, clay=2)[look["preset"]]; bg = 0. if mode == 2 else look["bloom"]
        if mode==1 and any("diffusion_mm" in v for v in getattr(s,"optical_materials",{}).values()):
            from ..lighting.diffusion import bind as diffuse
            diffuse(s,L)
        f[64:112] = [*eye, 1, *L, sky["sun_power"], *sun, 1, *hz, 1, *tp, 1, *head, 1, sky["clouds"], sky["stars"], sky["haze"], time, mode, look["shade_depth"], look["shade_soft"], look["outline_mm"] * 1e-3, bg, look["saturation"], 1., vignette if mode != 2 else 0., lines, *line_center, flash, w, h, px, ss, float(is_ortho), 0, 0, 0]
        f[98] = 2.**look.get("exposure",0)
        if "vignette" in look: f[99] = look["vignette"]
        f[109] = look.get("sort_alpha", False)
        f[110:112] = jitter
        n = s._lamps(lamps, np.asarray(focus, float), radius,look.get("lamp_shadows",LAMP_SHADOWS),128 if look.get("_lighting",{}).get("lights") else LAMPS) if mode < 2 else 0
        if vfx is not None: s._lt_lights = s._lt_lights + [l[:6] for l in getattr(vfx, "lamps", ())] if mode < 2 else []   # 効果の灯りも同じ並びで区画に分ける
        persp = bool(proj[3, 2]) and mode < 2
        rooms=look.get("_rooms") if mode==1 and persp else None
        maps=rooms.refresh(time + back) if rooms is not None else None
        if maps is not getattr(s,"_lt_rooms",None):
            if not hasattr(s.d,"hr_rooms") or not s.d.hr_rooms(
                    len(maps) if maps else 0,ptr(rooms.boxes) if maps else None,ptr(rooms.ptrs) if maps else None):
                raise RuntimeError(lack("部屋ごとの映り込み", "反射プローブを登録できません。engine/build.cmd の実行を確認してください"))
            s._lt_rooms=maps
        environment = look.get("_hdr") if mode==1 and persp else None
        if environment is not getattr(s,"_lt_env",None):
            if not hasattr(s.d,"hr_environment") or not s.d.hr_environment(
                    ptr(environment) if environment is not None else None, len(environment) if environment is not None else 0):
                raise RuntimeError(lack("HDRの環境光", "環境光を登録できません。engine/build.cmd の実行を確認してください"))
            s._lt_env = environment
            s._cube = None
        if "_lighting" in look or getattr(s,"_lt_active",False):
            from ..lighting.gpu import bind
            key = bind(s,look,mode,persp,view,proj)
            if getattr(s,"_lt_key",None)!=key:
                s._cube = None
                s._lt_key = key
        b = look.get("bounce", 0.)
        moving=getattr(s,"moving_light",None)
        a=()
        if moving is not None and hasattr(s.d,"hr_bounce_objects"):
            a=moving(time + back,focus) if b and mode==1 else ()
            if len(a) and hasattr(moving,"bind") and hasattr(s.d,"hr_bounce_regions"):
                moving.bind(s,a)
            else:
                upload=s.d.hr_bounce_objects
                upload.argtypes=[ctypes.c_int,ctypes.c_void_p]
                if not upload(min(len(a),16),ptr(a) if len(a) else None):raise RuntimeError(s._err())
        shade=getattr(s,"dynamic_shade",None)
        if shade is not None and mode==1 and b and persp and hasattr(s.d,"hr_bounce_shade"):
            shade.bind(s,focus,eye,a)
            s._shade_bound=True
        elif getattr(s,"_shade_bound",False):
            s.d.hr_bounce_shade(0,0,None)
            s._shade_bound=False
        # EI10・11 天候と雲が移動した距離を反射用の空と共有。無風・固定天候で毎回写さない。
        cloud_key=()
        if "volume" in sky and mode!=2:
            from ..integration.clouds import pack
            vol=sky["volume"]
            f[164:176]=pack(vol,time)
            f[179]=vol.get("night_fill",0.) * max(0.,1.-sky["sun_power"])
            cloud_key=(*f[164:176],*(f[172:174]*f[91]),f[179])
        elif "cloud_shadow" in sky and mode!=2:              # R25 空の平らな雲の影を地面へ写す
            f[164:168]=sky["cloud_shadow"]
        g = (np.asarray(ground, float) if ground is not None else hz * .35) * np.asarray(world_dim if ground is not None else 1., float); sh = .42 * sky["sun_power"] * sun * max(L[2], 0) * .55 + (hz + tp) / 2 if mode == 1 else 1.; g = .55 * g + .45 * float(g @ [.2126, .7152, .0722])   # 足元の影や遠くの物の分だけ、色も明るさも弱める
        f[112:128] = [(1.6 if mode == 1 else 1.) * b if persp else 0., 1., 1., n, *(g * sh * (.6 if mode == 1 else 1.)), .45 * b, float(phys), .010 / (2 * radius), 1 + 6 * radius, 0., *(1 / np.maximum(world_dim, .05)), 0]
        if "_lighting" in look:
            f[121] *= look["_lighting"]["shadows"].get("softness",1.)
        f[176:179] = 1 / np.maximum(dim, .05)
        F = look.get("aperture", 0.)
        if persp and F > 0 and focal: d, l = max(focal[0], .05), focal[1] * 1e-3; f[128:132] = [d, l * l / (F * max(d - l, .01)) / .027 * h, h * .035, 1]   # 錯乱円の直径（画素）= 値 × |奥行き−d|/奥行き
        if wind and wind["speed"] > 0: a = math.radians(wind["yaw"]); f[136:140] = [-math.sin(a), math.cos(a), min((wind["speed"] / 8) ** 1.3, 2.6), wind["gust"]]
        if actor_pos is not None:
            ap = np.asarray(actor_pos, float).ravel()
            if ap.size < 3: raise ValueError("actor_pos は (x, y, z[, radius[, strength]]) を指定してください")
            rad = float(ap[3]) if ap.size >= 4 else 0.38
            stg = float(ap[4]) if ap.size >= 5 else 1.0
            if rad > 0. and stg > 0.:
                f[140:144] = [ap[0], ap[1], ap[2], rad]
                f[144:148] = [stg, 0.75, 0., 0.]
        # 頭の正面は骨格の +X。カメラだけが動いても補助光の量を変えない。
        portrait = getattr(s, "face_fill_head", None)
        fill = look.get("face_fill", 0.)
        if mode == 1 and fill and portrait and getattr(s, "_shade_pose", None) is not None:
            joint, reach = portrait
            forward = s._shade_pose[joint, :, 0]
            scale = float(np.linalg.norm(forward))
            if scale * reach > 1e-6:
                t = min(1., max(0., (-float(forward @ L) / scale - .12) / .72))
                f[146:148] = [fill * t*t*(3-2*t), 1 / (scale * reach)]
        f[132] = look.get("reflect", 0.) if persp and mode == 1 else 0.
        s._water_frame(time + back, f)
        if f[154]:
            f[156:160] = [*focus, s._surface_fx[0].get("ice_span",8.)]
            if mode==1 and s._surface_fx[0].get("ice_geometry",True):
                s._ice_geometry.bind(s,f)
        if proj[3, 2] and mode < 2: f[180:] = [*-view[2, :3], proj[2, 2], *view[0, :3] / proj[0, 0], proj[2, 3], *view[1, :3] / proj[1, 1], look.get("contact", 0.)]   # 近くの陰（遠近のあるカメラだけ）
        o = np.empty((out_h,out_w,3), np.uint8) if read else None
        args = (ptr(f), ptr(o) if read else None, int(bool(shadows_once)))
        if vfx is not None or getattr(s, "_bodied", False):
            from ..vfx.body import bind as wear
            wear(s, getattr(vfx, "body", ()))
        if getattr(vfx, "gusts", ()) or getattr(s, "_gusty", False):
            from ..vfx.land import bind as breeze
            breeze(s, getattr(vfx, "gusts", ()))
        if vfx is not None:
            from ..vfx.native import submit
            submit(s, vfx, view, focus, radius)
        cube = s._cube
        if mode == 1 and persp:
            key = hold
            if key is None:
                pos, (at, count) = s._around(np.asarray(focus, float))
                light = (*L, sky["sun_power"], *sun, *hz, *tp, sky["haze"], phys, *cloud_key)
                key = at, tuple(np.round(light, 4)), count, s._lamp_key(lamps, look)
            f[123] = s._probe(pos, key)
            cube = key if f[123] == 1 else None
        if method=="native":
            ok = s.d.hr_render(*args)
        else:
            index={"linear":1,"fsr1":2,"dlss":3,"dlaa":4,"fsr3":5}[method]
            file = str(NGX_DIR if index>=3 else ROOT/"engine/fsr1/upscale.hlsl")
            if method=="fsr3": file=str(ROOT/"work/sdk/ffx")
            stops = ctypes.c_float(2*(1-look.get("sharpness",.5)))
            ok = s.d.hr_upscale(*args,out_w,out_h,index,stops,ctypes.c_wchar_p(file))
        if not ok:
            s._cube = None
            s.reset_history()
            raise RuntimeError(s._err())
        s._cube = cube
        return o


def save(path, a): from PIL import Image; Image.fromarray(a).save(path)
