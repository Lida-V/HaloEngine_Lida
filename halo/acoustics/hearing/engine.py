"""共通の1系統で全部の音を混ぜる。動画の書き出しと操作中の再生が同じ式を使う。

音ごとに計算するのは直接音（方向・距離・空気・遮り・近さをまとめた応答1つ）と6面の反射だけ。
後期残響・広がりの散らし・音量の制限は、音の数によらず1回で済む。
"""
import ctypes as ct
from functools import lru_cache
from types import SimpleNamespace
import numpy as np
from ...sound import SR
from ..scene import group
from . import ears, room as rooms
from .ears import BINS, LEAD, N, TAPS
from .presets import AMOUNTS, tuned

MAXN = 400
DEPTH = 12.                                     # 遅延線のゆらぎ（標本）
WIDE = {"blast": 2.5, "debris": 2., "splash": .6}      # 大きさの指定が無いときの広がり m（演出の強さに比例）
DRY = ("get", "stomp", "hurt", "win", "lose")   # 遊びの合図は部屋に置かない


@lru_cache(maxsize=1)
def library():
    from ...core.native import load
    try:
        d = load("hearing")
        p, i = ct.c_void_p, ct.c_int
        d.hh_responses_v1.argtypes = [i]+[p]*8
        d.hh_voices_v1.argtypes = [i, i]+[p]*15
        d.hh_late_v1.argtypes = [i, p, i, p, ct.c_int64]+[p]*5+[ct.c_float, p, ct.c_float, p]
        d.hh_taps_v1.argtypes = [i, p, i, i, p, p, i, p]
        d.hh_taps_v1.restype = d.hh_responses_v1.restype = d.hh_voices_v1.restype = None
        return d
    except (OSError, AttributeError):
        return None


def _a(x): return x.ctypes.data


def _sparse(lib, full, m, lag, amp, out, e=None):
    """out += Σ amp·full[m-lag : m-lag+n]。e は左右2列のときの列。"""
    n = len(out)
    if lib:
        w = 1 if e is None else 2
        lib.hh_taps_v1(n, _a(full)+4*(e or 0), m, len(lag), _a(lag), _a(amp), w, _a(out)+4*(e or 0))
        return
    for t, a in zip(lag, amp):
        if e is None: out += a*full[m-t:m-t+n]
        else: out[:, e] += a*full[m-t:m-t+n, e]


def _cubic(x, q):
    f = np.floor(q)
    i, t = f.astype(np.int64), (q-f).astype(np.float32)
    a, b, c, d = (_at(x, i+k) for k in (-1, 0, 1, 2))
    return b+.5*t*(c-a+t*(2*a-5*b+4*c-d+t*(3*(b-c)+d-a)))


def _at(x, i):
    ok = (i >= 0) & (i < len(x))
    return np.where(ok, x[np.clip(i, 0, len(x)-1)], 0)


def _tap(x, q0, step, g0, g1, n):
    if g0 == 0 and g1 == 0: return 0.
    if step == 1: q0 = np.floor(q0+.5)
    q = q0+step*np.arange(n)
    f = np.floor(q)
    i, t = f.astype(np.int64), (q-f).astype(np.float32)
    a, b = _at(x, i), _at(x, i+1)
    return (a+t*(b-a))*(g0+(g1-g0)*np.arange(n)/n)


class Late:
    """場所1つ分の後期残響。"""
    SIZE = 16384

    def __init__(s, room, seed, lib, gain=None):
        s.lib = lib
        net = rooms.network(room, seed)
        s.lengths, s.filters, s.taps, s.amps = net["lengths"], np.ascontiguousarray(net["filters"]), net["taps"], net["amps"]
        s.rate, s.phase = net["rate"], net["phase"]
        s.line = np.zeros((rooms.LINES, s.SIZE), np.float32)
        s.state = np.zeros((rooms.LINES, 2), np.float32)
        s.past = np.zeros(int(s.taps.max())+1, np.float32)
        s.cursor = s.SIZE
        s.left = 0
        s.hold = int((max(room.rt)*1.15+.1)*SR)
        # 単位の音に対し、左右の強さの合計が1になる倍率。
        s.gain = gain or _unit(float(room.path), float(room.c), float(room.wait), tuple(map(float, room.rt)), seed)

    def process(s, x, out, start=0):
        n = len(x)
        if not np.any(x) and s.left <= 0: return
        if s.left <= 0: s.cursor = s.SIZE+start       # ゆらぎは時刻で決める。系統ごとに分けた書き出しと操作中がそろう
        if np.any(x): s.left = s.hold+len(s.past)
        if s.left <= 0: return
        s.left -= n
        full = np.concatenate([s.past, x])
        m = len(s.past)
        fed = np.zeros(n, np.float32)
        _sparse(s.lib, full, m, s.taps, s.amps, fed)
        s.past = full[n:].copy()
        # 最も短い線より長い区間は分けて回す。
        most = min(MAXN, int(s.lengths.min()-DEPTH-3))
        for i in range(0, n, most):
            part = np.ascontiguousarray(fed[i:i+most])
            s._step(part, out[i:i+len(part)])
        if s.left <= 0:
            s.line.fill(0)
            s.state.fill(0)
            s.past.fill(0)

    def _step(s, x, out):
        n = len(x)
        if s.lib:
            y = np.zeros((n, 2), np.float32)
            if not s.lib.hh_late_v1(n, _a(x), s.SIZE, _a(s.line), s.cursor, _a(s.lengths), _a(s.filters), _a(s.state),
                                    _a(s.rate), _a(s.phase), DEPTH, _a(rooms.SIGN), s.gain, _a(y)):
                raise ValueError("残響の線の長さが不正です")
            out += y
        else:
            from scipy.signal import lfilter
            t = s.cursor+np.arange(n)
            y = np.empty((rooms.LINES, n), np.float32)
            for k in range(rooms.LINES):
                a, b = (np.sin(s.phase[k]+s.rate[k]*((t >> 3)*8+j)) for j in (0, 8))
                q = t-s.lengths[k]+DEPTH*(a+(b-a)*(t & 7)*.125)
                f = np.floor(q)
                i, w = f.astype(np.int64), (q-f).astype(np.float32)
                a, b, c, d = (s.line[k, (i+j) & (s.SIZE-1)] for j in (-1, 0, 1, 2))
                z = b+.5*w*(c-a+w*(2*a-5*b+4*c-d+w*(3*(b-c)+d-a)))
                g = s.filters[k].astype(float)
                y[k], s.state[k] = lfilter(g[:3], np.r_[1., g[3:]], z, zi=s.state[k].astype(float))
            out += s.gain*(rooms.SIGN[1:3]@y).T
            s.line[:, t & (s.SIZE-1)] = rooms.LINES**-.5*(rooms.SIGN@y+rooms.SIGN[5][:, None]*x)
        s.cursor += n


@lru_cache(maxsize=64)
def _unit(path, c, wait, rt, seed):
    late = Late(SimpleNamespace(path=path, c=c, wait=wait, rt=np.array(rt)), seed, library(), 1.)
    x, total = np.zeros(MAXN, np.float32), 0.
    x[0] = 1
    for _ in range(int((max(rt)+wait+.2)*SR/MAXN)+1):
        y = np.zeros((MAXN, 2), np.float32)
        late.process(x, y)
        x = np.zeros(MAXN, np.float32)
        total += float((y*y).sum())
    return total**-.5


class Voice:
    """鳴っている音1つ。数値の状態は Engine の配列に置く。"""
    custom = simple = False
    def __init__(s, engine, slot, x, e):
        s.engine, s.slot, s.x, s.e = engine, slot, x, e
        s.priority = 1

    @property
    def done(s): return s.engine.voices.get(s.slot) is not s

    def release(s): s.engine.release(s)


STATE = "pos vel born base p step old_ir ir old_early early old_send send wait dying fixed bound key wide tr seen dry aimed spot net_of"


class Engine:
    def __init__(s, h, space, seed=1, walls=None, capacity=128, native=True, probes=None):
        s.h, s.space = h, space
        s.lib = library() if native else None
        s.walls = walls                           # Space：壁・扉・立体の遮り
        s.c = ears.speed(h["temperature"])
        s.table, s.delay = ears.table(h["output"], round(h["cue"], 4), round(h["width"], 4))
        s.flat = s.table.reshape(-1, 2, BINS)
        s.late_ear = s.delay.reshape(-1, 2)*h["itd"]*h["head_radius"]/.0875
        s.near = ears.near().reshape(-1, BINS)
        s.basis = ears.basis(h["temperature"], h["humidity"])
        s.spots, base = None, []
        if h["simulate"] is not None:              # 場面から計算した位置ごとの響き
            from .simulate import Spot, networks
            if probes is None: raise ValueError("空間の計算結果がありません")
            base = [Spot(p, h, space["ref"]) for p in probes["probes"]]
            s.spots = np.array([r.eye for r in base])
            s.pairs = np.array(probes["pairs"], float)
            s.reach = 1.5*h["simulate"]["spacing"]
        named = [rooms.Room(p, h, space["ref"]) for p in h["rooms"][bool(base):]]
        s.rooms, nets, s.net = base+named, named, np.arange(len(named))
        if base:
            index, shared = networks(base)
            nets, s.net = shared+named, np.r_[index, len(shared)+s.net]
        s.longer = np.array([r.rt[1] for r in s.rooms])
        s.first = len(base) or 1                   # areas の先頭の番号
        s.lates = [Late(r, seed+7*i, s.lib) if r.late else None for i, r in enumerate(nets)]
        s.areas = [np.array(a, float) for a in h["areas"]]
        # 響きの分だけ全体が大きくならないよう、主な場所の強さで下げておく。
        s.trim = (1+.5*(float(np.median([r.energy for r in base])) if base else s.rooms[0].energy)*h["wet"]**2)**-.5
        s.scatter = rooms.decorrelators(seed)
        s.capacity = 0
        s.grow(capacity)
        s.reset()

    # ---- 音の出し入れ
    def grow(s, capacity):
        old = s.capacity
        s.capacity = capacity
        kinds = dict(pos=(3, float), vel=(3, float), born=(0, float), base=(0, float), p=(0, float), step=(0, float),
                     old_ir=((2, TAPS), np.float32), ir=((2, TAPS), np.float32),
                     old_early=((6, 4), np.float32), early=((6, 4), np.float32), old_send=(3, np.float32), send=(3, np.float32),
                     wait=(0, bool), dying=(0, bool), fixed=(0, bool), bound=(0, np.int64), key=(0, bool), wide=(0, float),
                     tr=(0, float), seen=((7,), float), dry=(0, bool), aimed=(0, bool), ptr=(0, np.uintp),
                     tune=(len(AMOUNTS), float), boost=(0, float), floor=(0, float), center=(0, float), spot=(0, np.int64), net_of=(0, np.int64))
        for k, (shape, kind) in kinds.items():
            shape = shape if isinstance(shape, tuple) else (shape,) if shape else ()
            new = np.zeros((capacity, *shape), kind)
            if old: new[:old] = getattr(s, k)
            setattr(s, k, new)

    def reset(s):
        s.voices = {}
        s.ids = None                              # 鳴っている番号。出入りがあったときだけ並べ直す
        s.free = list(range(s.capacity))[::-1]
        s.eye = s.axes = None
        s.area = 0
        s.duck = 1.
        s.level = 0.
        s.turn = s.beat = 0
        s.first_step = True
        s.past = np.zeros((int(s.scatter[0].max())+1, 2), np.float32)
        s.shine = np.zeros(2)
        s.bright = None
        s.side = np.zeros(2)
        for i, l in enumerate(s.lates):
            if l is not None:
                l.line.fill(0)
                l.state.fill(0)
                l.past.fill(0)
                l.cursor, l.left = l.SIZE, 0
        s.limiter = s.night = None
        from .loudness import Limiter, Night
        s.limiter, s.night = Limiter(s.h["ceiling"]), Night(s.h["night"])

    def add(s, x, e, late_start=False):
        """音を1つ加える。late_start は、送れずに待っていた音を今の位置から続けるとき。"""
        if not s.free:
            old = s.capacity
            s.grow(old*2)
            s.free = list(range(old, s.capacity))[::-1]
        i = s.free.pop()
        x = np.ascontiguousarray(x, np.float32)
        v = Voice(s, i, x, e)
        s.voices[i] = v
        for k in ("p", "step", "base", "old_ir", "ir", "old_early", "early", "old_send", "send"): getattr(s, k)[i] = 0
        s.pos[i], s.vel[i] = e.get("pos", (0, 0, 0)), e.get("velocity", (0, 0, 0))
        s.born[i] = round(e["t"]*SR)
        s.wait[i], s.dying[i] = True, False
        s.fixed[i] = late_start
        s.bound[i] = len(x)
        q = tuned(s.h, e, group(e))
        s.tune[i] = [q.get(k, 1.) for k in AMOUNTS]
        s.boost[i] = 10**(q["gain"]/20) if "gain" in q else 1.
        s.floor[i] = 10**(q["keep"]/20) if "keep" in q else 0.
        s.center[i] = q.get("center", 0.)
        s.key[i] = q.get("important", False) or e.get("priority", 1) >= s.h["important"]
        s.wide[i] = e.get("extent", WIDE.get(e["kind"], 0.)*s.h["style"])*s.h["extent"]
        s.tr[i] = 1.
        s.spot[i] = s.net_of[i] = -1
        s.dry[i], s.aimed[i] = e["kind"] in DRY, "range" in e or "directivity" in e
        s.ptr[i] = x.ctypes.data
        s.ids = None
        return v

    def release(s, v):
        """途中で止める。次の区間で滑らかに消してから空ける。"""
        if not v.done: s.dying[v.slot] = True

    @property
    def active(s):
        return bool(s.voices) or any(l is not None and l.left > 0 for l in s.lates)

    # ---- 1区間
    def _pass(s, i, src, eye, t):
        """遮るものを通った割合。重い判定なので、操作中は1区間に16音ずつ順番に更新する。"""
        w = s.walls
        if w is None or not (w.walls or w.s.get("zones") or w.tree is not None or w.moving): return
        from .. import paths
        from ..space import crosses
        order = list(i)
        if s.share and len(order) > s.share:
            fresh = [k for k in order if s.wait[k]]
            rest = [k for k in order if not s.wait[k]]
            a = s.turn % len(rest) if rest else 0
            order = fresh+(rest[a:]+rest[:a])[:s.share]
            s.turn += s.share
        where = {k: j for j, k in enumerate(i)}
        shut = np.zeros(len(order), bool)
        if w.tree is not None and order:           # 動かない形への光線は、まとめて1回で調べる
            way = src[[where[k] for k in order]]-eye
            far = np.linalg.norm(way, axis=1)
            way /= np.maximum(far, 1e-9)[:, None]
            shut = (far > .04) & (w.tree.ray(eye+.02*way, way, float(far.max()))[0] <= far-.04)      # 範囲は paths.ray と同じ
        for k, closed in zip(order, shut):
            p, tr = src[where[k]], 1.
            if w.s.get("zones"):
                from ..rooms import transmission
                tr = transmission(w.s, eye, p, t)
            for wall in w.walls:
                if crosses(eye, p, paths.at(wall, t)): tr *= wall["transmission"]
            if closed or (w.moving and paths.blocks(w, eye, p, t)): tr *= w.s["transmission"]
            s.tr[k] = tr

    share = 16

    def _home(s, i, src):
        """音がある場所の計算位置。近くに見える位置が無ければ -1（聞く位置の響きだけを使う）。"""
        fresh = s.wait[i]
        some = np.flatnonzero(fresh | ((i+s.beat) % 16 == 0)) if s.share else np.arange(len(i))
        if not len(some): return
        d = np.linalg.norm(src[some][:, None]-s.spots, axis=2)
        order = np.argsort(d, axis=1, kind="stable")[:, :3]
        far = np.take_along_axis(d, order, 1)
        ok = far <= s.reach
        tree = s.walls.tree if s.walls is not None else None
        if tree is not None:
            way = s.spots[order]-src[some][:, None]
            hit = tree.ray(np.repeat(src[some], order.shape[1], 0), (way/np.maximum(far, 1e-6)[..., None]).reshape(-1, 3))[0]
            ok &= hit.reshape(far.shape) >= far-.05
        s.spot[i[some]] = np.where(ok.any(1), np.take_along_axis(order, ok.argmax(1)[:, None], 1)[:, 0], -1)

    def _direction(s, rel, d):
        """表の番号と重み。→ index (V,12), weight (V,12), 耳ごとの遅れ (V,2)"""
        x, y, z = rel.T
        el = np.clip((np.degrees(np.arctan2(z, np.hypot(x, y)))+40)/10, 0, 13)
        az = np.degrees(np.arctan2(x, y)) % 360/5
        a, b = np.minimum(el.astype(int), 12), az.astype(int) % 72
        u, w = el-a, az-np.floor(az)
        n = (b+1) % 72
        index = np.stack([a*72+b, a*72+n, (a+1)*72+b, (a+1)*72+n], 1)
        weight = np.stack([(1-u)*(1-w), (1-u)*w, u*(1-w), u*w], 1)
        delay = np.einsum("vk,vke->ve", weight, s.late_ear[index])
        r = np.interp(np.log(np.maximum(d, .01)), np.log(ears.NEAR), np.arange(10.))
        g = np.minimum(r.astype(int), 8)
        side = np.clip(x/np.maximum(d, 1e-9), -1, 1)
        rows, ws = [index], [weight]
        for c in (-side, side):
            q = np.degrees(np.arccos(c))/10
            m = np.minimum(q.astype(int), 17)
            rows.append(np.stack([g*19+m, g*19+m+1, (g+1)*19+m, (g+1)*19+m+1], 1))
            ws.append(np.stack([(1-r+g)*(1-q+m), (1-r+g)*(q-m), (r-g)*(1-q+m), (r-g)*(q-m)], 1))
        return np.concatenate(rows, 1).astype(np.int32), np.concatenate(ws, 1).astype(np.float32), delay

    def _responses(s, slots, index, weight, coef):
        if s.lib:
            args = [np.ascontiguousarray(q) for q in (slots.astype(np.int32), index, weight, coef.astype(np.float32))]
            s.lib.hh_responses_v1(len(slots), *map(_a, args), _a(s.flat), _a(s.near), _a(s.basis), _a(s.ir))
            return
        C = np.einsum("vk,vkef->vef", weight[:, :4], s.flat[index[:, :4]])
        C += coef[:, 1, None, None]*s.basis[0]+coef[:, 2, None, None]*s.basis[1]
        for e in (0, 1):
            C[:, e] += coef[:, 3, None]*np.einsum("vk,vkf->vf", weight[:, 4+4*e:8+4*e], s.near[index[:, 4+4*e:8+4*e]])
        H = coef[:, 0, None, None]*np.exp(C-2j*np.pi/N*np.arange(BINS)*(coef[:, 4:6, None]+LEAD))
        h = np.fft.irfft(H, N, axis=2)[..., :TAPS]
        h[..., -24:] *= np.arange(24, 0, -1)/25
        s.ir[slots] = h[..., ::-1]

    def _where(s, eye):
        for i, (lo, hi) in enumerate(s.areas):
            if np.all(eye >= lo) and np.all(eye < hi): return i+s.first
        if s.spots is None: return 0
        # いちばん近い計算位置。壁の向こうは選ばず、境目で行き来しないよう今の位置を少し優先する。
        d = np.linalg.norm(s.spots-eye, axis=1)
        if s.eye is not None and s.area < len(d): d[s.area] -= .4
        order = np.argsort(d, kind="stable")[:5]
        tree = s.walls.tree if s.walls is not None else None
        if tree is not None and len(order) > 1:
            way = s.spots[order]-eye
            far = np.maximum(np.linalg.norm(way, axis=1), 1e-6)
            seen = tree.ray(eye, way/far[:, None])[0] >= far-.05
            if seen.any(): return int(order[np.argmax(seen)])
        return int(order[0])

    def mix(s, n, start, ear, bed=None, music=None, duck=None, cut=False):
        """start から n 標本（最大400）。ear は区間の終わりの (位置, 右, 上でない前)。

        bed：広がりとして混ぜる環境音（モノラル）。music：そのまま足すステレオ。duck：外で決めた (始め, 終わり) の倍率。cut：カメラが切り替わった。"""
        assert 0 < n <= MAXN
        h = s.h
        eye, right, front = (np.asarray(q, float) for q in ear)
        if s.eye is None: s.eye = eye.copy()
        moved = np.linalg.norm(eye-s.eye)
        up = np.cross(right, front)
        area = s.area
        if s.spots is None or s.first_step or cut or moved > .6 or s.beat % 4 == 0: area = s._where(eye)      # 計算位置は約33 msごとに見直す
        s.first_step = False
        s.beat += 1
        room = s.rooms[area]
        out = np.zeros((n, 2), np.float32)
        net, net0 = int(s.net[area]), int(s.net[s.area])
        sends = {k: np.zeros(n, np.float32) for k in {net, net0}}
        if s.ids is None: s.ids = np.array(sorted(s.voices), int)
        ids = s.ids
        s.level = 0.
        buses = None
        if len(ids):
            end = start+n
            fresh = s.wait[ids]
            # 遅れて届いた合図は、頭を切らずに今から鳴らす。
            late = fresh & ~s.fixed[ids] & (s.born[ids] < start)
            s.born[ids[late]] = start
            clock = (end-s.born[ids])/SR
            src = s.pos[ids]+s.vel[ids]*clock[:, None]
            t_dist, t_air, t_wall, t_dop, t_delay, t_early, t_wet = s.tune[ids].T
            k_d, k_p = h["doppler"]*s.space["doppler"]*t_dop, h["delay"]*t_delay
            # いま耳に届いているのは、少し前の位置から出た音。|D - v・遅れ| = c・遅れ を解く。
            diff, vel = src-eye, s.vel[ids]
            d = np.linalg.norm(diff, axis=1)
            samples = d/s.c*SR
            moving = vel.any(1)
            if moving.any():
                room2 = np.maximum(s.c**2-(vel*vel).sum(1), (.2*s.c)**2)
                dot = (diff*vel).sum(1)
                ago = np.where(moving, (np.sqrt(dot*dot+room2*d*d)-dot)/room2, d/s.c)
                samples = np.where(moving, ago*SR, samples)
                diff = diff-vel*(ago*k_p)[:, None]
                d = np.linalg.norm(diff, axis=1)
            if fresh.any():
                j = ids[fresh]
                s.base[j] = np.round(k_p[fresh]*samples[fresh])-k_d[fresh]*samples[fresh]
                s.p[j] = start-s.born[j]-np.round(k_p[fresh]*samples[fresh])
                s.step[j] = 1.
            p0 = s.p[ids].copy()
            p1 = end-s.born[ids]-s.base[ids]-k_d*samples
            rate = (p1-p0)/n
            # 視点の切り替えなどで距離が跳んだときは、高さを変えずに続ける。
            jump = ~fresh & ((rate < .5) | (rate > 2.)) | (~fresh & (cut or moved > .6))
            s.base[ids[jump]] += p1[jump]-(p0[jump]+n)
            p1[jump] = p0[jump]+n
            close = np.abs(p1-p0-n) < 1e-6
            p1[close] = p0[close]+n
            s._pass(ids, eye+diff, eye, end/SR)
            held = None
            if s.spots is not None:
                s._home(ids, eye+diff)
                here = s.spot[ids] if area < len(s.spots) else np.full(len(ids), -1)
                # 響きの長い方の場所が、その音の残響を受け持つ
                both = np.where(here >= 0, here, area)
                goal = np.where(s.longer[both] > s.longer[area], s.net[both], net)
                s.net_of[ids[fresh]] = goal[fresh]
                held = s.net_of[ids] != goal              # 送り先を替える区間は、いったん0まで下げる
                leak = np.where(here >= 0, s.pairs[area, both]*s.rooms[area].scale if s.first > area else 0., -1.)
            tr = s.tr[ids]**t_wall
            size = s.wide[ids]
            eff = np.maximum(d, np.maximum(.12, .5*size))
            ref = s.space["ref"]
            gain = np.where(eff > ref, (ref/np.maximum(eff, 1e-9))**(h["fall"]*t_dist), np.minimum(h["cap"], ref/eff)**t_dist)*s.boost[ids]
            whole = np.ones(len(ids))
            for k in np.flatnonzero(s.aimed[ids]):
                from ..production import directed
                e = s.voices[ids[k]].e
                gain[k] *= directed(e, diff[k])
                whole[k] = 1-.5*e.get("directivity", 0)
                if "range" in e: whole[k] *= max(0., 1-(d[k]/e["range"])**2)
            rel = np.stack([diff@right, diff@front, diff@up], 1)
            mid = s.center[ids]
            if mid.any():        # 聴かせたい音を正面へ寄せる。距離は変えない
                r = rel*(1-mid)[:, None]
                r[:, 1] += mid*d
                r *= (d/np.maximum(np.linalg.norm(r, axis=1), 1e-9))[:, None]
                rel = np.where((mid > 0)[:, None], r, rel)
            angle = np.arctan2(.5*size, np.maximum(d, 1e-6))
            straight, spreadout = np.cos(angle), np.sin(angle)
            loud = np.maximum(gain*straight*np.maximum(tr, 1e-4), s.floor[ids])
            side = np.clip(rel[:, 0]/np.maximum(d, 1e-9), -1, 1)
            dry = s.dry[ids]
            key = s.key[ids]
            # 前と全く同じなら応答を作り直さない。
            now = np.column_stack([rel, loud, tr, np.full(len(ids), area)] + ([] if held is None else [np.where(held, -1, s.net_of[ids]*1000+s.spot[ids])]))
            same = ~fresh & np.all(np.abs(now-s.seen[ids][:, :now.shape[1]]) < 1e-9, axis=1) & ~s.dying[ids]
            todo = ~same if held is None else ~same | held
            if s.share and len(ids) > 64:       # 音が多い操作中は、応答を1刻みおきに半分ずつ更新する（読み出し位置は毎回）
                s.turn += 1
                todo &= fresh | jump | s.dying[ids] | (area != s.area) | ((ids+s.turn) % 2 == 0)
            s.seen[ids[todo], :now.shape[1]] = now[todo]
            s.old_early[ids], s.old_send[ids] = s.early[ids], s.send[ids]
            if todo.any():
                j = ids[todo]
                s.old_ir[j] = s.ir[j]
                index, weight, delay = s._direction(rel[todo], eff[todo])
                s._responses(j, index, weight, np.stack([loud[todo], np.minimum(d[todo], 3000)*h["air"]*t_air[todo], 1-tr[todo],
                                                         np.where(eff[todo] < 1.4, h["near"], 0.), *delay.T], 1))
                E = np.zeros((todo.sum(), 6, 4), np.float32)
                if room.faces and h["early"] > 0:
                    to, extra, ratio = room.images(eye, diff[todo])
                    lateral = np.clip((to@right)/np.linalg.norm(to, axis=2), -1, 1)
                    if h["output"] == "headphones":
                        far = np.arcsin(np.abs(lateral))
                        itd = h["head_radius"]/s.c*(far+np.abs(lateral))*h["itd"]*SR
                        E[..., 0] = np.where(lateral > 0, itd, 0)
                        E[..., 1] = np.where(lateral < 0, itd, 0)
                        shade = 10**(-7/20*np.abs(lateral))
                        g = np.stack([np.where(lateral > 0, shade, 1), np.where(lateral < 0, shade, 1)], -1)
                        g /= np.linalg.norm(g, axis=-1, keepdims=True)
                    else:
                        pan = np.clip(2*lateral*h["width"], -1, 1)
                        g = np.sqrt(np.stack([.5-.5*pan, .5+.5*pan], -1))
                    E[..., :2] += (extra/s.c*SR)[..., None]
                    clear = np.where(key[todo], h["clear"], 1.)
                    E[..., 2:] = g*(ratio*((gain*tr**.5*~dry*t_early)[todo]*clear)[:, None])[..., None]
                s.early[j] = E
                clear = np.where(key[todo], h["clear"], 1.)
                level = room.sends(d[todo])*tr[todo]**.35
                if held is not None:       # 位置の組で計算した強さ。遮りは計算に入っている
                    level = np.where(held[todo], 0., np.where(leak[todo] >= 0, leak[todo], level))
                s.send[j, 0] = (level*whole[todo]*clear*~dry[todo]*(t_wet*s.boost[ids])[todo])
                pan = .7*side[todo]
                g = np.sqrt(np.stack([.5-.5*pan, .5+.5*pan], 1))
                s.send[j, 1:] = g*(gain*tr*spreadout*~dry)[todo, None]
            gone = ids[s.dying[ids]]
            s.ir[gone] = s.early[gone] = s.send[gone] = 0
            j = ids[fresh]
            s.old_ir[j], s.old_early[j], s.old_send[j] = s.ir[j], s.early[j], s.send[j]
            swap = jump | (area != s.area)
            flags = ((todo & ~fresh)*1+(swap & todo)*2).astype(np.int32)
            pos = np.column_stack([p0, p1, s.step[ids]])
            rest = ~key
            if key.any():
                s.level = s._loud(ids[key], p0[key], p1[key], gain[key])
            g0, g1 = s._duck(n) if duck is None else duck
            buses = [np.zeros((n, 2), np.float32) for _ in range(3)]+[np.zeros(n, np.float32)]
            extra = {}
            def voices(some):
                """残響の送り先ごとに分けて混ぜる。"""
                if held is None: return s._voices(n, ids[some], pos[some], flags[some], buses)
                for k in np.unique(s.net_of[ids[some]]):
                    q = some & (s.net_of[ids] == k)
                    late = extra.setdefault(int(k), np.zeros(n, np.float32))
                    s._voices(n, ids[q], pos[q], flags[q], [*buses[:3], late])
            if rest.any(): voices(rest)
            if key.any() or bed is not None or music is not None or g1 != 1 or g0 != 1:
                ramp = np.linspace(g0, g1, n, endpoint=False, dtype=np.float32)
                if g0 != 1 or g1 != 1:
                    for b in [*buses, *extra.values()]: b *= ramp if b.ndim == 1 else ramp[:, None]
                bed = None if bed is None else bed*ramp
                music = None if music is None else music*ramp[:, None]
            if key.any(): voices(key)
            if held is not None:
                for k, b in extra.items(): sends[k] = sends.get(k, 0)+b
                s.net_of[ids[held]] = goal[held]
            s.p[ids], s.step[ids] = p1, (p1-p0)/n
            s.wait[ids] = False
            reach = s.bound[ids]+TAPS+2+s.early[ids][..., :2].max((1, 2))
            for i in ids[(p1 > reach) | s.dying[ids]]:
                del s.voices[i]
                s.free.append(int(i))
                s.ids = None
        else:
            g0, g1 = s._duck(n) if duck is None else duck
            if g0 != 1 or g1 != 1:
                ramp = np.linspace(g0, g1, n, endpoint=False, dtype=np.float32)
                bed = None if bed is None else bed*ramp
                music = None if music is None else music*ramp[:, None]
        wide = np.zeros((n, 2), np.float32)
        if buses is not None:
            out += buses[0]+s._shine(buses[2], room.bright)
            wide += buses[1]
            if net == net0: sends[net] += buses[3]
            else:       # 場所の境では、前の場所の響きを残したまま送り先だけを移す
                w = np.arange(n, dtype=np.float32)/n
                sends[net0] += buses[3]*(1-w)
                sends[net] += buses[3]*w
        elif np.any(s.shine): out += s._shine(np.zeros((n, 2), np.float32), room.bright)
        if bed is not None: wide += (.707107*bed.astype(np.float32))[:, None]
        out += s._scatter(wide)
        tail = np.zeros((n, 2), np.float32)
        for i, l in enumerate(s.lates):
            if l is not None: l.process(sends.get(i, np.zeros(n, np.float32)), tail, start)
        out += s._ears(tail)
        s.eye, s.area = eye.copy(), area
        out *= np.float32(s.trim)
        if music is not None: out += music.astype(np.float32)
        return out

    def _voices(s, n, ids, pos, flags, buses):
        if s.lib:
            ptr, size = s.ptr[ids], s.bound[ids]
            slot = ids.astype(np.int32)
            pos, flags = np.ascontiguousarray(pos), np.ascontiguousarray(flags)
            s.lib.hh_voices_v1(len(ids), n, _a(slot), _a(ptr), _a(size), _a(pos), _a(flags), _a(s.old_ir), _a(s.ir),
                               _a(s.old_early), _a(s.early), _a(s.old_send), _a(s.send), *map(_a, buses))
            return
        waves = [s.voices[i].x for i in ids]
        direct, wide, early, late = buses
        w = np.arange(n, dtype=np.float32)/n
        for i, x, (p0, p1, before), f in zip(ids, waves, pos, flags):
            step = (p1-p0)/n
            if p1 > 0 and p0-TAPS*before < len(x)+2:
                if p0 == np.floor(p0) and step == 1 and before == 1:
                    dry = _at(x, int(p0)-TAPS+1+np.arange(n+TAPS-1))
                else:
                    dry = _cubic(x, np.concatenate([p0-before*np.arange(TAPS-1, 0, -1), p0+step*np.arange(n)]))
                for e in (0, 1):
                    y = np.convolve(dry, s.ir[i, e, ::-1], "valid")
                    if f & 1: y = (1-w)*np.convolve(dry, s.old_ir[i, e, ::-1], "valid")+w*y
                    direct[:, e] += y
                now = dry[TAPS-1:]
                g = s.old_send[i]+(s.send[i]-s.old_send[i])*w[:, None]
                late += now*g[:, 0]
                wide += now[:, None]*g[:, 1:]
            for u, v in zip(s.old_early[i], s.early[i]):
                for e in (0, 1):
                    if f & 2:
                        early[:, e] += _tap(x, p0-float(u[e]), step, u[2+e], 0, n)+_tap(x, p0-float(v[e]), step, 0, v[2+e], n)
                    else:
                        early[:, e] += _tap(x, p0-float(u[e]), step if u[e] == v[e] else (p1-float(v[e])-p0+float(u[e]))/n, u[2+e], v[2+e], n)

    def _loud(s, ids, p0, p1, gain):
        total = 0.
        for i, a, b, g in zip(ids, p0, p1, gain):
            part = s.voices[i].x[max(0, int(a)):max(0, int(b))]
            if len(part): total += g*g*float(part@part)/MAXN
        return total**.5

    def _duck(s, n):
        """大事な音の大きさ → ほかの音の下げ幅。立ち上がり30 ms、戻り0.35秒。"""
        depth = s.h["duck"]
        want = 0.
        if depth and s.level > 0: want = depth*float(np.clip((20*np.log10(s.level)+48)/20, 0, 1))
        now = -20*np.log10(s.duck)
        now += (want-now)*(1-np.exp(-n/SR/(.03 if want > now else .35)))
        if now < 1e-3: now = 0.
        before, s.duck = s.duck, 10**(-now/20)
        return before, s.duck

    def _shine(s, x, bright):
        """初期反射の材質による高音の減り。場所が変わるときは区間の中でつなぐ。"""
        bright, s.bright = np.linspace(s.bright or bright, bright, len(x), endpoint=False)[:, None], bright
        from scipy.signal import lfilter
        a = 1-np.exp(-2*np.pi*2000/SR)
        low, z = lfilter([a], [1, a-1], x, axis=0, zi=s.shine[None])
        s.shine = z[0] if np.abs(z).max() > 1e-9 else np.zeros(2)
        return (bright*x+(1-bright)*low).astype(np.float32)

    def _scatter(s, x):
        if not np.any(x) and not np.any(s.past): return 0.
        full = np.ascontiguousarray(np.concatenate([s.past, x]), np.float32)
        m, n = len(s.past), len(x)
        y = np.zeros((n, 2), np.float32)
        for e in (0, 1):
            _sparse(s.lib, full, m, s.scatter[0][e], s.scatter[1][e], y, e)
        s.past = full[n:].copy()
        return y

    def _ears(s, x):
        """拡散音場の左右の似かた。低い音は両耳でほぼ同じになり、頭の外に広がって聞こえる。"""
        if s.h["output"] != "headphones" or (not np.any(x) and not np.any(s.side)): return x
        from scipy.signal import lfilter
        m = np.stack([x[:, 0]+x[:, 1], x[:, 0]-x[:, 1]], 1)*.5
        a = 1-np.exp(-2*np.pi*550/SR)
        low, z = lfilter([a], [1, a-1], m, axis=0, zi=s.side[None])
        s.side = z[0] if np.abs(z).max() > 1e-9 else np.zeros(2)
        mid, side = m[:, 0]+(2**.5-1)*low[:, 0], m[:, 1]-low[:, 1]
        return np.stack([mid+side, mid-side], 1).astype(np.float32)

    def finish(s, y):
        """操作中の出口。小音量向けの圧縮と真のピークの制限（1.5 ms遅れる）。"""
        return s.limiter.process(s.night.process(y))

    def skip(s, gap, now):
        """計算できなかった区間。遅れて鳴らさず、位置だけ進める。"""
        for i in list(s.voices):
            if not s.wait[i]:
                s.p[i] += gap*s.step[i]
                s.base[i] += gap*(1-s.step[i])

    # ---- 保存と再開
    def state(s):
        ids = np.array(sorted(s.voices), int)
        data = {k: getattr(s, k)[ids].copy() for k in STATE.split()}
        lates = [None if l is None else dict(line=l.line.copy(), state=l.state.copy(), past=l.past.copy(), cursor=int(l.cursor),
                                             left=int(l.left)) for l in s.lates]
        lim, ni = s.limiter, s.night
        return dict(voices=[(s.voices[i].x, s.voices[i].e, int(s.voices[i].priority)) for i in ids], data=data, lates=lates,
                    eye=None if s.eye is None else s.eye.copy(), area=int(s.area), duck=float(s.duck), turn=int(s.turn), beat=int(s.beat), bright=None if s.bright is None else float(s.bright),
                    past=s.past.copy(), shine=s.shine.copy(), side=s.side.copy(),
                    limiter=(lim.past.copy(), lim.need.copy(), float(lim.last), lim.tail.copy()),
                    night=(None if ni.level is None else float(ni.level), float(ni.gain), ni.z.copy()))

    def check(s, data):
        """再開の前に、保存した状態の形と値を調べる。"""
        def need(ok):
            if not ok: raise ValueError("保存した立体音響の状態が不正です")
        def like(a, b):
            need(isinstance(a, np.ndarray) and a.shape == b.shape and a.dtype == b.dtype and (a.dtype == bool or np.isfinite(a).all()))
        need(isinstance(data, dict) and isinstance(data.get("voices"), list) and isinstance(data.get("data"), dict)
             and isinstance(data.get("lates"), list) and len(data["lates"]) == len(s.lates))
        n = len(data["voices"])
        for item in data["voices"]:
            need(isinstance(item, (tuple, list)) and len(item) == 3 and isinstance(item[0], np.ndarray) and item[0].dtype == np.float32
                 and item[0].ndim == 1 and np.isfinite(item[0]).all() and isinstance(item[1], dict) and "kind" in item[1])
        for k in STATE.split():
            a = getattr(s, k)
            need(k in data["data"])
            like(data["data"][k], np.zeros((n, *a.shape[1:]), a.dtype))
        need(all(b == len(v[0]) for b, v in zip(data["data"]["bound"], data["voices"])))
        for l, a in zip(s.lates, data["lates"]):
            need((l is None) == (a is None))
            if l is not None:
                for k in ("line", "state", "past"): like(a[k], getattr(l, k))
                need(type(a["cursor"]) is int and a["cursor"] >= l.SIZE and type(a["left"]) is int)
        for k in ("past", "shine", "side"): like(data[k], getattr(s, k))
        if data["eye"] is not None: like(data["eye"], np.zeros(3))
        need(type(data["area"]) is int and 0 <= data["area"] < len(s.rooms) and 0 < data["duck"] <= 1 and type(data["turn"]) is int and type(data["beat"]) is int
             and (data["bright"] is None or 0 <= data["bright"] <= 2))
        for a, b in zip(data["limiter"], (s.limiter.past, s.limiter.need, 0., s.limiter.tail)):
            like(a, b) if isinstance(b, np.ndarray) else need(np.isfinite(a))
        like(data["night"][2], s.night.z)

    def restore(s, data):
        s.check(data)
        s.reset()
        for j, (x, e, priority) in enumerate(data["voices"]):
            v = s.add(x, e)
            v.priority = priority
            for k, a in data["data"].items(): getattr(s, k)[v.slot] = a[j]
        for l, a in zip(s.lates, data["lates"]):
            if l is not None:
                l.line[:], l.state[:], l.past[:], l.cursor, l.left = a["line"], a["state"], a["past"], a["cursor"], a["left"]
        s.eye, s.area, s.duck, s.turn = data["eye"], data["area"], data["duck"], data["turn"]
        s.bright, s.beat, s.first_step = data["bright"], data["beat"], data["eye"] is None
        s.past, s.shine, s.side = data["past"].copy(), data["shine"].copy(), data["side"].copy()
        a = data["limiter"]
        s.limiter.past, s.limiter.need, s.limiter.last, s.limiter.tail = a[0].copy(), a[1].copy(), a[2], a[3].copy()
        s.night.level, s.night.gain, s.night.z = data["night"][0], data["night"][1], data["night"][2].copy()
        return list(s.voices.values())
