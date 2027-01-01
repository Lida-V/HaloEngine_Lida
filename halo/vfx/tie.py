# Copyright (c) 2026 Lida
"""効果を、動いている物へつなぐ。配置（カットの vfx の1項目）に書く。設計は変えずに、描く直前の位置だけを移す。

  {"source":"斬撃.json", "on":"blade"}                                 弧を、剣が実際に通った面にする。t を省くと、速く振った所を探す
  {"source":"斬撃.json", "on":"blade", "swing":2, "reach":1.4}         2振り目に。刃より4割長く伸ばす
  {"source":"光線.json", "t":1, "from":"hand_r", "to":[3,0,1.2]}       手から、その場所へ。どちらが動いても付いて行く
  {"source":"電撃.json", "t":1, "from":"hand_r", "to":{"item":"柱","at":[0,0,1]}}   動く配置物へ
  {"source":"火の粉.json", "anchor":"hand_r", "leave":true}            出た粒をその場へ残し、尾を引かせる

from・to・anchor に書ける場所：体の点（film.anchors の face・chest・hand_r・foot_l など）、
blade_tip・blade_mid・blade_base（剣を持つ動き）、[x,y,z]、{"item":配置物の名前,"at":[その物の中の x,y,z]}
設計の側で「端から端まで」を表すのは line（[[始まり],[終わり]]）。光線・弾・電撃のひな形には最初から入っている。"""
import numpy as np
from .sim import arc_shape, orientation, origin, sample, trim

BLADE = "blade_base", "blade_mid", "blade_tip"
FINE = 240                       # 1秒を何点で読むか。24コマの動きの間も、弧がなめらかにつながる


def check(q, path="vfx"):
    """配置の from・to・on・leave。間違いは止める"""
    from . import number
    def place(v, key):
        if isinstance(v, str) and v:
            return
        if isinstance(v, dict) and set(v) <= {"item", "at"} and isinstance(v.get("item"), str) and v["item"]:
            v = v.get("at", [0, 0, 0])
        if not isinstance(v, list) or len(v) != 3 or not all(number(x, -1000, 1000) for x in v):
            raise ValueError(f"{path}.{key} は 体の点の名前（hand_r など）、[x,y,z]、{{\"item\":配置物の名前,\"at\":[x,y,z]}} のどれか")
    if ("from" in q) != ("to" in q):
        raise ValueError(f"{path} の from と to は両方書いてください")
    for key in ("from", "to"):
        if key in q:
            place(q[key], key)
    if "on" in q and q["on"] != "blade":
        raise ValueError(f"{path}.on は blade（剣の通った面）")
    ways = [k for k in ("from", "on", "anchor") if q.get(k)]
    if len(ways) > 1:
        raise ValueError(f"{path} の {'・'.join(ways)} は、どれか1つにしてください")
    if ("swing" in q or "reach" in q) and "on" not in q:
        raise ValueError(f"{path} の swing・reach は on と一緒に使います")
    if "swing" in q and type(q["swing"]) is not int:
        raise ValueError(f"{path}.swing は何振り目か（1から）の整数")
    if "leave" in q and (type(q["leave"]) is not bool or not q.get("anchor")):
        raise ValueError(f"{path}.leave は真偽値。anchor と一緒に使います")
    if ways and ways[0] != "anchor" and any(k in q for k in ("loop", "crater", "demolition")):
        raise ValueError(f"{path} の {ways[0]} は loop・crater・demolition と一緒に使えません")
    if "on" in q and "at" in q:
        raise ValueError(f"{path} の on では、場所は剣から決まります。at を外してください")


class Blade:
    """カット1つ分の剣の動き。コマの間は、向きも位置もなめらかに読む"""
    def __init__(s, plan, cut, start, frames, fps):
        from scipy.interpolate import CubicSpline
        from scipy.spatial.transform import Rotation, RotationSpline
        prop = plan.props[cut] if plan is not None and getattr(plan, "props", None) else None
        if prop is None:
            raise ValueError("vfx.on は、剣を持つ動き（S001〜S005 など）のカットに書いてください。このカットの動きには剣がありません")
        f = np.arange(start, start+frames)
        root = np.broadcast_to(plan.root, (start+frames, 4, 4))[f]
        turn = root[:, :3, :3]
        size = np.linalg.norm(turn[0][:, 0])
        n = min(len(prop["pos"]), frames)
        way = lambda k: np.einsum("fij,fj->fi", turn[:n], prop[k][:n])/size
        z = way("blade")
        z /= np.linalg.norm(z, axis=1, keepdims=True)
        x = way("side")
        x -= z*(x*z).sum(1, keepdims=True)
        x /= np.linalg.norm(x, axis=1, keepdims=True)
        t = np.arange(n)/fps
        s.pos = CubicSpline(t, np.einsum("fij,fj->fi", turn[:n], prop["pos"][:n])+root[:n, :3, 3])
        s.rot = RotationSpline(t, Rotation.from_matrix(np.stack([x, np.cross(z, x), z], -1)))
        s.end = t[-1]
        s.long = np.array([.18, .5, .82])*size*getattr(plan, "blade", 1.)      # 柄の中心から、刃の始まり・中ほど・切先
        x = getattr(plan, "motion_clock", None)
        s.clock = None if x is None else (np.arange(frames)/fps, (np.asarray(x[start:start+frames], float)-start)/fps)      # 時間の演出（止め・緩急）。描くコマの秒 → 動きの秒

    def moved(s, t):
        """演出の秒 → 動きの秒"""
        return np.clip(t if s.clock is None else np.interp(t, *s.clock), 0, s.end)

    def frame(s, t):
        """柄の位置、向き（列が 幅・厚み・刃先）"""
        t = np.atleast_1d(s.moved(t))
        return s.pos(t), s.rot(t).as_matrix()

    def points(s, t):
        """→ (点, 3つの場所, 3)"""
        p, R = s.frame(t)
        return p[:, None]+R[:, None, :, 2]*s.long[:, None]

    def swings(s, seconds):
        """速く振った区間 → [(始まり, 終わり)]。切先の速さの山ごとに、山の3割まで落ちた所で切る"""
        t = np.arange(0, seconds, 1/FINE)
        tip = s.points(t)[:, 2]
        v = np.linalg.norm(np.gradient(tip, axis=0), axis=1)*FINE
        k = np.ones(9)/9
        v = np.convolve(np.pad(v, 4, "edge"), k, "valid")
        top = v.max()
        out, left = [], v > max(.65*top, 3.)               # 構え直しや振りかぶりは、斬る速さに届かない
        used = np.zeros(len(v), bool)
        while left.any():
            i = int(np.argmax(np.where(left, v, 0)))
            a = b = i
            while a > 0 and v[a-1] > .3*v[i] and not used[a-1]:
                a -= 1
            while b < len(v)-1 and v[b+1] > .3*v[i] and not used[b+1]:
                b += 1
            left[a:b+1], used[a:b+1] = False, True
            if b-a > .05*FINE:
                out.append((t[a], t[b]))
        return sorted(out)


class World:
    """カットの中の点を、秒で読む。anchors は (コマ,3) の表、items は動く配置物を読む関数"""
    def __init__(s, plan=None, cut=0, start=0, frames=1, fps=24., anchors=None, items=None, halt=None):
        s.plan, s.cut, s.start, s.frames, s.fps = plan, cut, start, frames, fps
        s.anchors = anchors if anchors is not None else getattr(plan, "A", None) or {}
        s.items, s._blade = items, None
        halt = getattr(plan, "halt", {}).get(start)                            # 絵が止まる間は、技の時計も止まっている
        s.halt = None if halt is None else np.asarray(halt, float)/fps

    def out(s, t):
        """技の秒 → 描くコマの秒"""
        return t if s.halt is None else np.interp(t, s.halt+np.arange(len(s.halt))*1e-9, np.arange(len(s.halt))/s.fps)

    @property
    def length(s):
        return s.frames/s.fps

    @property
    def blade(s):
        if s._blade is None:
            s._blade = Blade(s.plan, s.cut, s.start, s.frames, s.fps)
        return s._blade

    changing = False                                             # 同じ時刻を2度読めば、同じ値になる

    def at(s, place, t):
        """場所の指定 → 秒ごとの世界の位置 (n,3)"""
        t = np.atleast_1d(np.asarray(s.out(np.asarray(t, float))))
        if isinstance(place, list):
            return np.tile(np.asarray(place, float), (len(t), 1))
        if isinstance(place, dict):
            if s.items is None:
                raise ValueError("配置物へつなぐ効果は、場面のある作品（world.items）で使ってください")
            return s.items(place["item"], place.get("at", [0, 0, 0]), t+s.start/s.fps)
        if place in BLADE:
            return s.blade.points(t)[:, BLADE.index(place)]
        a = s.anchors.get(place)
        if np.ndim(a) != 2 or np.shape(a)[1] != 3:
            raise ValueError(f"vfx の場所の名前が使えません {place}。使えるのは {'・'.join(sorted(k for k, v in s.anchors.items() if np.ndim(v) == 2 and np.shape(v)[1] == 3))}・{'・'.join(BLADE)}")
        f = np.clip(s.start+t*s.fps, s.start, min(s.start+s.frames, len(a))-1)
        i = np.floor(f).astype(int)
        j = np.minimum(i+1, min(s.start+s.frames, len(a))-1)
        return a[i]+(a[j]-a[i])*(f-i)[:, None]


# ---- 端から端まで ----
def ground(q):
    """床に置いた層。上下に動かさず、向きも変えない"""
    low = origin(q, 0)
    z = low[2] if low.ndim == 1 else low[..., 2].max()
    if q["type"] == "arc":
        return z < .25 and abs(orientation(q, 0)[2, 2]) > .9
    return q["type"] == "particles" and z < .3 and "row" not in q and q.get("role") in ("土台", None) and not q.get("shape", {}).get("size", [0, 0, 9])[2] > .4


def turn(a, b):
    """向き a を b へ、最短で回す行列"""
    v, c = np.cross(a, b), float(a@b)
    if c < -.9999:
        return -np.eye(3)+2*np.outer(*(np.array([0, 0, 1.]),)*2) if abs(a[2]) < .9 else np.diag([1., -1, -1])
    K = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
    return np.eye(3)+K+K@K/(1+c)


class Span:
    """設計の line を、世界の2点へ張る。端の形は伸ばさず、間だけを伸ばす"""
    def __init__(s, line, P, Q, scale):
        A, B = np.asarray(line, float)*scale
        s.A, s.B, s.P, s.Q, s.k = A, B, np.asarray(P, float), np.asarray(Q, float), scale
        d, w = B-A, s.Q-s.P
        s.L, s.M = np.linalg.norm(d), max(np.linalg.norm(w), 1e-3)
        s.d, s.w = d/s.L, w/s.M if np.linalg.norm(w) > 1e-3 else d/s.L
        s.R = turn(s.d, s.w)
        flat = lambda v: v[:2]/max(np.linalg.norm(v[:2]), 1e-6)
        a, b = flat(s.d), flat(s.w)
        c, z = a@b, a[0]*b[1]-a[1]*b[0]
        s.yaw = np.array([[c, -z, 0], [z, c, 0], [0, 0, 1.]]) if abs(s.d[2]) < .9 and abs(s.w[2]) < .99 else np.eye(3)

    def along(s, u):
        """道のり u（0〜L）→ 新しい道のり。端から2割までは形を保つ"""
        k = s.M/s.L
        if k < .6:
            return u*k
        x = np.clip(u/s.L, 0, 1)
        e = .2
        y = np.clip((x-e)/(1-2*e), 0, 1)
        return u+(s.M-s.L)*y*y*(3-2*y)

    def __call__(s, x, low=False):
        """設計の座標 m（倍率込み）→ 世界 m"""
        x = x-s.A
        if low:                                          # 床の跡。真上から見た向きだけをそろえる
            u = x@s.d
            y = (s.d*u[..., None]) if x.ndim > 1 else s.d*u
            side = (x-y)*[1, 1, 1]
            go = s.along(u)
            out = s.P+go[..., None]*s.w+side@s.yaw.T
            out[..., 2] = (x+s.A)[..., 2]
            return out
        u = x@s.d
        side = x-u[..., None]*s.d
        return s.P+s.along(u)[..., None]*s.w+side@s.R.T

    def way(s, v):
        return v@s.R.T


def shift(data, f, turnway):
    """描く面・線・粒の列（native.py の並び）へ、位置の写し方 f と、向きの写し方を掛ける"""
    x = data.astype(np.float64)
    mode = x[:, 2, 3]
    face, line, dot = mode < 0, mode > 2.5, (mode >= 0) & (mode <= 2.5)
    if face.any():
        a = x[face]
        a[:, :, :3] = f(a[:, :, :3].reshape(-1, 3)).reshape(-1, 4, 3)
        x[face] = a
    if line.any():
        a = x[line]
        a[:, :2, :3] = f(a[:, :2, :3].reshape(-1, 3)).reshape(-1, 2, 3)
        x[line] = a
    if dot.any():
        a = x[dot]
        a[:, 0, :3] = f(a[:, 0, :3])
        a[:, 1, :3] = turnway(a[:, 1, :3])
        x[dot] = a
    out = np.ascontiguousarray(x.astype(np.float32))
    if line.any():
        knots(out, line)
    return out


def knots(data, line):
    """線の節の向きを、動かした後の形から付け直す（native.strand と同じ畳み方）"""
    i = np.flatnonzero(line & (data[:, 2, 3] > 3.2))
    if not len(i):
        return
    x = data[i]
    d = x[:, 1, :3]-x[:, 0, :3]
    d = d/np.maximum(np.linalg.norm(d, axis=1, keepdims=True), 1e-12)
    join = (np.linalg.norm(x[1:, 0, :3]-x[:-1, 1, :3], axis=1) < 1e-5) & ((d[1:]*d[:-1]).sum(1) > -.5)
    a, b = d.copy(), d.copy()
    m = d[1:]+d[:-1]
    a[1:][join] = b[:-1][join] = m[join]
    e = np.stack([a, b], 1)
    e /= np.maximum(np.abs(e).sum(-1, keepdims=True), 1e-12)
    flat = e[..., :2].copy()
    low = e[..., 2] < 0
    flat[low] = (1-np.abs(e[low][:, 1::-1]))*np.where(e[low][:, :2] >= 0, 1, -1)
    x[:, 2, 2], x[:, 3, 0], x[:, 3, 1:3] = flat[:, 0, 0], flat[:, 0, 1], flat[:, 1]
    data[i] = x


# ---- 剣の通った面 ----
def leading(design):
    """弧のうち、刃にあたる層。いちばん広い帯の中で、いちばん早く始まる物"""
    rows = [q for q in design["layers"] if q["type"] == "arc" and q.get("enabled", True) and abs(q.get("sweep", 360)) < 359]
    if not rows:
        raise ValueError("vfx.on は、弧（arc）で刃の形を作った設計に使います。斬撃のひな形か、crescent・slash・iai などを指定してください")
    first = min(q.get("start", 0) for q in rows)
    same = [q for q in rows if q.get("start", 0) < first+.1]
    return max(same, key=lambda q: q.get("width", .055)*(.5 if q.get("material", {}).get("blend") == "over" else 1))


class Sweep:
    """設計の弧を、剣の1振りへ移す"""
    def __init__(s, design, blade, span, reach, scale):
        s.blade, (s.t0, s.t1), s.reach, s.k = blade, span, reach, scale
        s.main = q = leading(design)
        same = [a for a in design["layers"] if a["type"] == "arc" and a.get("enabled", True) and abs(a.get("sweep", 360)) < 359]
        w = np.array([a.get("width", .055) for a in same])
        s.ref = float((w*[a.get("radius", 1) for a in same]).sum()/w.sum())      # 刃先にあたる半径
        s.first = min(a.get("start", 0) for a in same)
        s.draw = max(q.get("draw_in", .1), .05)                                  # 設計の中で、弧を描き終えるまでの秒
        s.angle, s.turn = q.get("angle", 0), q.get("sweep", 360)
        s.O = orientation(q, 0)
        s.time = np.linspace(s.t0, s.t1, max(8, int((s.t1-s.t0)*2*FINE)))
        tip = blade.points(s.time)[:, 2]
        way = np.r_[0, np.linalg.norm(np.diff(tip, axis=0), axis=1).cumsum()]
        s.way = way/way[-1]
        # 弧の中心と向き。弧でない層（当たり・火花・床の跡）を置く場所に使う
        a = blade.points([s.t0, (s.t0+s.t1)/2, s.t1])
        s.mid = a[1, 2]
        n = np.cross(a[1, 2]-a[0, 2], a[2, 2]-a[1, 2])
        s.normal = n/max(np.linalg.norm(n), 1e-9)

    def when(s, u):
        """弧の割合（0 振り始め〜1 振り終わり）→ 演出の秒"""
        return np.interp(u, s.way, s.time)

    def clock(s, t):
        """配置の秒 → 設計の秒。弧は刃と同じ速さで進み、当たりは刃が着いた瞬間に起きる"""
        x = t-s.first
        if x <= 0:
            return t
        D = s.t1-s.t0
        return s.first+(s.draw*float(np.interp(s.t0+x, s.time, s.way)) if x < D else x-D+s.draw)

    def ribbon(s, q, t, now):
        """→ (面の列, 濃さ, 模様の伸び)。今の刃より先へは出ない"""
        from . import material
        m = "material" in q
        axis, radius, inner, outer, phi, gain = material.ribbon(q, t) if m else (*arc_shape(q, t)[:2], *(lambda w: (w, .38*w))(arc_shape(q, t)[2]), np.linspace(*trim(q, t), 257), arc_shape(q, t)[3])
        late = q.get("start", 0)-s.first
        head = np.clip((now-late-s.first)/s.draw, 0, 1)         # 遅れて出る層は、遅れて追う
        # この層が受け持つ範囲を、刃の層の角度で測る
        a = (q.get("angle", 0)-s.angle)/s.turn
        b = a+q.get("sweep", 360)/s.turn
        a, b = np.clip(a, 0, .5), np.clip(b, .55, 1)
        end = min(b, head)
        if end-a < .004:
            return None
        u = a+(end-a)*phi
        P = s.blade.points(s.when(u))
        base, tip = P[:, 0], P[:, 2]
        out = tip-base
        long = np.linalg.norm(out, axis=1, keepdims=True)
        out = out/long
        long = long[:, 0]*s.reach
        lift = (axis@s.O[:, 2])*radius*s.k                        # 刃の層から傾けてある分は、面の外へずらす
        n = np.gradient(tip, axis=0)
        n = np.cross(out, n)
        n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-9)
        edge = long+(radius-s.ref)*s.k
        thin = np.minimum(1, .96*long/np.maximum(inner.max()*s.k, 1e-6))
        # 振り始めの短い間に、広い帯が扇のように見えないようにする
        thin = thin*min(1, .25+1.5*(end-a))
        A = base+out*np.maximum(edge-inner*s.k*thin, .02*long)[:, None]+n*lift[:, None]
        B = base+out*(edge+outer*s.k*thin)[:, None]+n*lift[:, None]
        data = np.zeros((len(A)-1, 4, 4), np.float32)
        data[:, 0, :3], data[:, 1, :3], data[:, 2, :3], data[:, 3, :3] = A[:-1], A[1:], B[:-1], B[1:]
        if m:
            data[:, 0, 3], data[:, 1, 3] = phi[:-1], phi[1:]
        data[:, 2, 3], data[:, 3, 3] = -1, 1
        return data, gain, (end-a)/(b-a)

    def move(s, x):
        """設計の中の場所 (n,3) → 振りの中の場所 (n,3) と、向きを移す行列 (n,3,3)。弧の角度と半径で読む"""
        y = (x-origin(s.main, 0))@s.O
        go = np.sign(s.turn)
        a = np.degrees(np.arctan2(y[:, 1], y[:, 0]))
        u = (a-s.angle)*go % 360/abs(s.turn)
        over = u > 1
        u = np.where(over, np.where(u-1 < (360/abs(s.turn)-1)/2, 1., 0.), u)
        r = np.hypot(y[:, 0], y[:, 1])/s.ref
        t = s.when(u)
        P = s.blade.points(t)
        long = P[:, 2]-P[:, 0]
        to = P[:, 0]+long*s.reach*np.clip(r, .1, 1.25)[:, None]
        c, z = np.cos(np.radians(s.angle+s.turn*u)), np.sin(np.radians(s.angle+s.turn*u))
        zero = np.zeros_like(c)
        old = np.stack([np.stack([c, z, zero], -1)@s.O.T, np.stack([-z, c, zero], -1)@s.O.T*go], 1)      # 弧の外向きと、進む向き
        out = long/np.linalg.norm(long, axis=1, keepdims=True)
        way = s.blade.points(np.minimum(t+.004, s.t1))[:, 2]-s.blade.points(np.maximum(t-.004, s.t0))[:, 2]
        way -= out*(way*out).sum(1, keepdims=True)
        way /= np.maximum(np.linalg.norm(way, axis=1, keepdims=True), 1e-9)
        box = lambda f: np.concatenate([f, np.cross(f[:, 0], f[:, 1])[:, None]], 1)
        return to, np.einsum("nki,nkj->nij", box(np.stack([out, way], 1)), box(old))

    def spot(s, q):
        """弧でない層を、振りのどこへ移すか → 足す量 m（世界）"""
        x = origin(q, 0)
        x = x if x.ndim == 1 else x[0]
        to = s.move(x[None])[0][0]
        if ground(q):
            to[2] = x[2]*s.k
        return to-x*s.k

    def carry(s, q, c, path, tick, hz):
        """粒の道のりを、生まれた所の刃の向きへ回して移す。重さで落ちる分は、下のまま"""
        to, R = s.move(c.home)
        if ground(q):
            to[:, 2], R[:] = c.home[:, 2]*s.k, np.eye(3)
        n = len(path)
        age = np.maximum(0, tick-np.arange(n)[::-1, None]-c.birth)/hz
        k = q.get("drag", 0)
        fall = (age**2/2 if k < 1e-3 else (age-(1-np.exp(-k*age))/k)/k)[..., None]*c.g
        out = to/s.k+fall+np.einsum("nij,tnj->tni", R, path-c.home-fall)
        if "floor" in q:
            out[..., 2] = np.maximum(out[..., 2], q["floor"])
        return out.astype(np.float32)


# ---- 配置1つ分のつなぎ
class Hold:
    """1つの配置を、動く物へつないだ状態。scene.Clip.parts が層ごとに呼ぶ"""
    def __init__(s, q, design, world):
        s.q, s.design, s.world, s.t = q, design, world, q.get("t", 0)
        s.leave, s.sweep, s.line = bool(q.get("leave")), None, None
        s.kept = {}

    def ribbon(s, i, q, local, real, scale):
        if s.sweep is None or abs(q.get("sweep", 360)) >= 359:
            return None
        got = s.sweep.ribbon(q, local, real)
        if got is None:
            return False
        data, gain, ratio = got
        data[:, :, :3] /= scale
        return np.ascontiguousarray(data), gain, ratio

    def left(s, i, birth, at, scale):
        """粒を、生まれた時の場所へ残す"""
        if s.world.changing or i not in s.kept:
            s.kept[i] = s.world.at(s.q["anchor"], birth+s.t)+np.asarray(s.q.get("at", [0, 0, 0]), float)
        return ((s.kept[i]-at)/scale).astype(np.float32)

    def span(s, real, scale):
        P, Q = s.world.at(s.q["from"], real+s.t)[0], s.world.at(s.q["to"], real+s.t)[0]
        return Span(s.line, P, Q, scale)

    def place(s, i, q, params, data, at, scale, real):
        """描く直前の層を移す → (params, data)"""
        if s.sweep is not None and q["type"] == "particles":      # 粒は、もう移してある
            params[0, :3] = 0
            return params, data
        if s.sweep is not None:
            if i not in s.kept:
                s.kept[i] = s.sweep.spot(s.design["layers"][i])
            params[0, :3] = at+s.kept[i]
            return params, data
        if s.line is None:
            return params, data
        f = s.span(real, scale)
        low = ground(s.design["layers"][i])
        put = lambda x: f(x, low)
        o = origin(q, 0)
        o = o if o.ndim == 1 else o[0]
        to = put(o[None]*scale)[0]
        if params[1, 3] or "model" in q:                   # 気体と立体の粒は、向きを変えずに運ぶ
            params[0, :3] = to-o*scale
            return params, data
        way = (lambda v: v@f.yaw.T) if low else f.way
        data = shift(data, lambda x: put(x*scale)/scale, way)
        params[0, :3] = 0
        params[2, :3] = to/scale
        if len(params) == 24 and q["type"] == "stroke":     # 伸ばした分だけ模様を繰り返し、間延びさせない
            params[17:19, 0] *= max(.4, f.M/f.L)
        return params, data


def hold(q, design, world):
    """配置 → (時刻を決めた配置, つなぎ)。どこへもつながない配置は (そのまま, None)"""
    if not ({"on", "from"} & q.keys() or q.get("leave") or q.get("anchor") and any("trace" in a for a in design["layers"])):
        return q, None
    if world is None:
        raise ValueError("vfx の on・from・leave は、人物か場面のあるカットで使ってください")
    if "from" in q:
        h = Hold(q, design, world)
        h.line = ends(design, q["source"])
        return q, h
    if "on" in q:
        leading(design)
        blade, k = world.blade, q.get("scale", 1)
        rows = blade.swings(world.length)
        if not rows:
            raise ValueError("vfx.on：このカットには、剣を速く振った所がありません")
        first = min(a.get("start", 0) for a in design["layers"] if a["type"] == "arc" and a.get("enabled", True) and abs(a.get("sweep", 360)) < 359)
        n = q.get("swing")
        if n is None:
            n = 1 if "t" not in q else 1+int(np.argmin([abs(a-q["t"]-first) for a, _ in rows]))
        if n > len(rows):
            raise ValueError(f"vfx.swing：{n} 振り目はありません。このカットで速く振ったのは {len(rows)} 回（{'、'.join(f'{a:.2f}〜{b:.2f} 秒' for a, b in rows)}）")
        q = q | dict(t=round(float(rows[n-1][0]-first), 4), at=[0, 0, 0])
        h = Hold(q, design, world)
        h.sweep = Sweep(design, blade, rows[n-1], q.get("reach", 1.15), k)
        return q, h
    return q, Hold(q, design, world)


def ends(design, name=""):
    """設計の端から端まで。line が無い作品は、撃つ所と当たる所から読む"""
    if "line" in design:
        return design["line"]
    from .finish import moment, release
    try:
        a, b = release(design, name)[1], moment(design, name)[1]
    except ValueError:
        a = b = [0, 0, 0]
    if np.linalg.norm(np.subtract(a, b)) < .4:               # 仕上げの無い設計は、いちばん長い線か、飛ぶ道の両端
        ways = [np.asarray(q["points"], float)[[0, -1]]+origin(q, 0) for q in design["layers"] if q["type"] == "stroke" and q.get("enabled", True) and "trace" not in q and "keys" not in q]
        ways += [origin(q, np.array([q["keys"][0][0], q["keys"][-1][0]])) for q in design["layers"] if q.get("keys") and q.get("enabled", True)]
        if ways:
            a, b = max(ways, key=lambda w: np.linalg.norm(w[1]-w[0])).tolist()
    if np.linalg.norm(np.subtract(a, b)) < .4:
        raise ValueError(f"{name} は、端から端までの形が決まっていません。光線・弾・電撃のように2点を結ぶ設計を使うか、設計に \"line\":[[始まり],[終わり]] を書いてください")
    return [a, b]


def items(world):
    """動く配置物の中の点を、秒で読む関数"""
    from ..world.tracks import rest, sample as at
    def read(name, point, t):
        o = next((o for o in world.objects if o["key"] in (name, name+":0")), None)
        if o is None:
            raise ValueError(f"vfx の item がありません {name}。使えるのは {'・'.join(sorted({o['key'].rsplit(':', 1)[0] for o in world.objects}))}")
        a, out = rest(o), []
        for x in t:
            b = at(o, float(x))
            c, z = np.cos(np.radians(b[3])), np.sin(np.radians(b[3]))
            p = np.asarray(point, float)*b[4]
            out.append([b[0]+c*p[0]-z*p[1], b[1]+z*p[0]+c*p[1], b[2]+p[2]])
        return np.array(out)
    return read


class Past:
    """操作画面用。体の点が通った所を、描くたびに覚える。戻したときは、その先を忘れる"""
    changing, blade, KEEP = True, None, 6.
    def __init__(s):
        s.t, s.rows = [], []

    def note(s, t, anchors):
        while s.t and s.t[-1] >= t-1e-6:
            s.t.pop(), s.rows.pop()
        s.t.append(t)
        s.rows.append({k: np.array(v[0], float) for k, v in (anchors or {}).items() if np.ndim(v) == 2 and np.shape(v)[1] == 3})
        while s.t[0] < t-s.KEEP:
            s.t.pop(0), s.rows.pop(0)
        return s

    def at(s, place, t):
        t = np.atleast_1d(np.asarray(t, float))
        if isinstance(place, list):
            return np.tile(np.asarray(place, float), (len(t), 1))
        if isinstance(place, dict) or place not in s.rows[-1]:
            raise ValueError(f"操作画面でつなげる場所は、体の点（{'・'.join(sorted(s.rows[-1]))}）か [x,y,z] です。指定 {place}")
        a = np.array([r[place] for r in s.rows])
        return np.stack([np.interp(t, s.t, c) for c in a.T], -1)


def traced(q, real, at, scale, hold):
    """動いた跡の線。つなぐ相手が無いとき（単体の確認）は、手を振ったような見本の道"""
    local = real-q.get("start", 0)
    n = int(np.clip(q["trace"]*120, 16, 240))
    t = np.linspace(max(0, local-q["trace"]), local, n)+q.get("start", 0)
    if "keys" in q:                                      # VX38 自分の道（keys）を通った跡。着いた後は、尾が先へ追い付いて消える
        p = origin(q, t-q.get("start", 0))
        q = {k: v for k, v in q.items() if k not in ("keys", "origin", "orient")}
    elif hold is not None:
        p = (hold.world.at(hold.q["anchor"], t+hold.t)+np.asarray(hold.q.get("at", [0, 0, 0]), float)-at)/scale
    else:
        w = 2*np.pi*t/1.3
        p = np.stack([.95*np.sin(w), .3*np.cos(w), .42*np.sin(2*w)], -1)
    keep = np.r_[True, np.linalg.norm(np.diff(p, axis=0), axis=1) > 1e-5]
    p = p[keep]
    if len(p) < 3 or np.linalg.norm(np.diff(p, axis=0), axis=1).sum() < .01:
        return None
    return dict(q, points=p.tolist())
