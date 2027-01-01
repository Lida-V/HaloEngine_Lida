# Copyright (c) 2026 Lida
"""VX29 粒の放出の形・まとめ放出・ばらつき。どれも書いた層だけに効く。

"shape": {"type":"cone","radius":0.2,"angle":20,"speed":[1,3],"tilt":[0,0,0]}
  type  sphere 球 / cone 円すい / box 箱 / ring 輪 / disc 円盤 / line 線 / sweep 弧をなぞって順に出す（begin 始まりの角度、turn 回る角度）
  radius 半径 m、size 箱の辺と線の長さ m、angle 円すいの開き（半角・度）、
  shell 0 中まで詰まる〜1 表面だけ、toward 飛ぶ向き（out 形の外へ / up 軸の向き / random ばらばら）、
  speed [最小,最大] m/秒、tilt 形ごと傾ける、even 真なら、出る順に等間隔で並べる（VX34）
  書いた層では radius・speed・lift の代わりに使い、velocity はその上に足す
"bursts": [[秒,個数],…]   層の開始から数えて、その瞬間にまとめて出す。残りの粒は emit の間にばらけて出る
"vary": {"life":[0.62,1],"width":[0.34,1.2]}   寿命と大きさの倍率の [最小,最大]"""
import numpy as np

TYPES = ("sphere", "cone", "box", "ring", "disc", "line", "sweep")
TOWARD = ("out", "up", "random")
SHAPE = dict(even=False, begin=0., turn=180., type="sphere", radius=.2, size=[1., 1., 0.], angle=20., shell=0., toward="out", speed=[1., 2.], tilt=[0, 0, 0])
VARY = dict(life=(.62, 1.), width=(.34, 1.2))
KEYS = ("shape", "bursts", "vary")


def pair(v, lo, hi):
    from . import number
    return isinstance(v, list) and len(v) == 2 and all(number(x, lo, hi) for x in v) and v[0] <= v[1]


def check(q, name):
    from . import fields
    if "shape" in q:
        m = q["shape"]
        fields(m, dict(radius=(0, 100), size=3, angle=(0, 180), shell=(0, 1), tilt=3, begin=(-720, 720), turn=(-720, 720)), ["type", "toward", "speed", "even"], name+".shape")
        if type(m.get("even", False)) is not bool:
            raise ValueError(f"{name}.shape.even は真偽値")
        if m.get("type") not in TYPES:
            raise ValueError(f"{name}.shape.type は {' / '.join(TYPES)}")
        if m.get("toward", "out") not in TOWARD:
            raise ValueError(f"{name}.shape.toward は {' / '.join(TOWARD)}")
        if not pair(m.get("speed", SHAPE["speed"]), -100, 100):
            raise ValueError(f"{name}.shape.speed は [最小,最大] m/秒")
        if min(m.get("size", SHAPE["size"])) < 0:
            raise ValueError(f"{name}.shape.size は0以上")
        clash = [k for k in ("radius", "speed", "lift", "surface") if q.get(k)]
        if clash:
            raise ValueError(f"{name}: shape と {'・'.join(clash)} は併用できません。速さは shape.speed に書きます")
    if "bursts" in q:
        rows = q["bursts"]
        if (not isinstance(rows, list) or not 1 <= len(rows) <= 64 or
                any(not isinstance(r, list) or len(r) != 2 or not pair([0, r[0]], 0, 30)
                    or type(r[1]) is not int or r[1] < 1 for r in rows)):
            raise ValueError(f"{name}.bursts は [[秒,個数],…]、64回まで")
        if sum(r[1] for r in rows) > q.get("count", 80):
            raise ValueError(f"{name}.bursts の合計 {sum(r[1] for r in rows)} 個が count {q.get('count', 80)} を超えています")
    if "vary" in q:
        m = q["vary"]
        if not isinstance(m, dict) or not m or set(m)-set(VARY) or not all(pair(v, .01, 10) for v in m.values()):
            raise ValueError(f"{name}.vary は life・width の [最小,最大] 倍率、0.01〜10")


def delays(q, delay):
    """まとめ放出。先頭の粒から順に割り当てるので、個数を増やしても前の粒の並びは変わらない"""
    at = 0
    for t, n in q.get("bursts", []):
        delay[at:at+n] = t
        at += n
    if q.get("shape", {}).get("even") and not q.get("bursts"):      # 並ぶ物は、番号の順に出す
        delay[:] = np.arange(len(delay))/len(delay)*q.get("emit", 0)
    return delay


def spread(q, key, factor):
    """今までの乱数の倍率を、書かれた範囲へ引き直す"""
    if key not in q.get("vary", {}):
        return factor
    (a, b), (lo, hi) = VARY[key], q["vary"][key]
    return lo+(factor-a)/(b-a)*(hi-lo)


def place(q, n, seed, delay=None):
    """粒ごとの、発生源からのずれと初速。delay は粒が出る時刻（sweep が使う）"""
    from .sim import rotation
    m = SHAPE | q["shape"]
    rng = np.random.default_rng([*np.atleast_1d(seed).tolist(), 29])
    k = rng.random((n, 6))
    kind, r, inner = m["type"], m["radius"], 1-m["shell"]
    if m.get("even"):                                        # 輪は等分、円盤は渦巻き、箱と線は端から
        i = (np.arange(n)+.5)/n
        k[:, 0] = np.arange(n)*.381966 % 1 if kind in ("disc", "cone", "sphere") else np.arange(n)/n
        k[:, 1], k[:, 2] = i, i
    a = 2*np.pi*k[:, 0]
    ring = np.stack([np.cos(a), np.sin(a), np.zeros(n)], 1)
    fill = lambda power: (1-inner+inner*k[:, 1]**(1/power))[:, None]
    z = 2*k[:, 2]-1
    ball = ring*np.sqrt(1-z*z)[:, None]
    ball[:, 2] = z
    up = np.tile([0., 0., 1.], (n, 1))
    if kind == "sphere":
        p, out = ball*r*fill(3), ball
    elif kind == "cone":                                     # 口の外側の粒ほど、開いて飛ぶ
        f = fill(2)
        half = np.radians(m["angle"])*f
        p, out = ring*r*f, ring*np.sin(half)+up*np.cos(half)
    elif kind == "sweep":                                    # 出る順に、弧の始まりから終わりへ
        u = k[:, 0] if delay is None or not q.get("emit") else np.clip(delay/q["emit"], 0, 1)
        a = np.radians(m["begin"]+m["turn"]*u)
        ring = np.stack([np.cos(a), np.sin(a), np.zeros(n)], 1)
        go = np.stack([-ring[:, 1], ring[:, 0], np.zeros(n)], 1)*np.sign(m["turn"])
        p = ring*r*(1-inner*.35*k[:, 1:2]**2)
        out = go*(.35+.65*k[:, 2:3])+ring*(.9*k[:, 3:4]-.25)+up*(1.1*k[:, 4:5]-.55)
    elif kind in ("ring", "disc"):
        p = ring*r*(1 if kind == "ring" else fill(2))
        out = ring
    else:
        size = np.array(m["size"], float)*([1, 1, 1] if kind == "box" else [1, 0, 0])
        u = k[:, [1, 2, 3]]*2-1
        if kind == "box" and m["shell"]:                     # いちばん近い面へ寄せる
            axis = np.argmax(np.abs(u)*(size > 0), 1)
            row = np.arange(n)
            face = np.sign(u[row, axis])
            u[row, axis] += (face-u[row, axis])*m["shell"]
        p = u*size/2
        size_max = max(size.max(), 1e-9)
        far = np.linalg.norm(p, axis=1, keepdims=True)
        out = np.where(far > 1e-6*size_max, p/np.maximum(far, 1e-9), up) if kind == "box" else up
    if m["toward"] == "up":
        out = up
    elif m["toward"] == "random":
        b, w = 2*np.pi*k[:, 4], 2*k[:, 5]-1
        s = np.sqrt(1-w*w)
        out = np.stack([np.cos(b)*s, np.sin(b)*s, w], 1)
    lo, hi = m["speed"]
    turn = rotation(m["tilt"]).T
    return p @ turn, (out*(lo+(hi-lo)*rng.random(n))[:, None]) @ turn
