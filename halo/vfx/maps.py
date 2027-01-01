# Copyright (c) 2026 Lida
"""VFXの模様の素材。計算だけで作り、乱数の種を固定する。R＝形・模様、G＝陰影。
帯に流す模様は上下左右がつながり、粒に貼る絵は縁で0になる。"""
from functools import lru_cache
import numpy as np
from scipy import ndimage

SIZE = 512
FLOW = ("blast", "smoke", "fire")            # 流体から焼いた連番の絵（flow.py）。1つ12枚
REAL = ("fireball", "blaze", "plume", "splash")      # 写実の爆発・炎・煙（combust.py）、水しぶき（splash.py）。1つ36枚
REAL_FILES = {"real.npz": REAL[:2], "vapor.npz": REAL[2:]}      # 置き場所
HOT = REAL[:2]                                  # まわりを照らす火
SHEETS = FLOW+REAL
NAMES = ("streak", "cloud", "wisp", "puff", "shard", "glow", "flare", "burst",
         "flame", "petal", "leaf", "crystal", "crack", "rune", "silk", "needle", "star", "bubble", "flake")
TAU = 2*np.pi


def _smooth(lo, hi, x):
    k = np.clip((x-lo)/(hi-lo), 0, 1)
    return k*k*(3-2*k)


def _unit(a, low=1, high=99):
    """端の値に引っ張られず、0〜1へ広げる"""
    lo, hi = np.percentile(a, [low, high])
    return np.clip((a-lo)/(hi-lo), 0, 1).astype(np.float32)


def _field(rng, sx, sy):
    """継ぎ目のない滑らかな乱数。sx・sy は横・縦のまとまりの大きさ（画素）"""
    a = ndimage.gaussian_filter(rng.normal(size=(SIZE, SIZE)), (sy, sx), mode="wrap")
    return a/a.std()


def _bend(a, dx, dy):
    y, x = np.indices(a.shape)
    return ndimage.map_coordinates(a, [y+dy, x+dx], order=1, mode="grid-wrap")


def _fbm(rng, base, octaves=5, gain=.55, wide=1.):
    return sum(_field(rng, base*wide/2**k, base/2**k)*gain**k for k in range(octaves))


def _polar():
    y, x = (np.indices((SIZE, SIZE))+.5)/SIZE*2-1
    return x, y, np.hypot(x, y), np.arctan2(y, x)


def _streak(rng):
    """刃の筋。横へ長く流れ、所々で切れる。太い束の中に細い筋がある"""
    bundle = _field(rng, 85, 13)
    thread = _field(rng, 60, 3.2)
    hair = _field(rng, 42, 1.15)
    a = _bend(.85*bundle+.75*thread+.42*hair, 0, 7*_field(rng, 60, 40))
    gaps = _fbm(rng, 34, 3, wide=2.6)
    return _unit(a+.45*gaps)**1.15, _unit(hair)


def _cloud(rng):
    a = _fbm(rng, 46)
    a = _bend(a, 26*_field(rng, 40, 40), 26*_field(rng, 40, 40))
    return _unit(a), _unit(_fbm(rng, 24, 4))


def _wisp(rng):
    """薄い膜がちぎれた形。谷線を細く残す"""
    a = _bend(_fbm(rng, 40, 4, wide=2.4), 34*_field(rng, 50, 30), 20*_field(rng, 50, 30))
    ridge = 1-_unit(np.abs(a), 0, 92)
    return _unit(ridge**2.2*(.45+.55*_unit(_fbm(rng, 60, 3, wide=2)))), _unit(a)


def _puff(rng):
    """煙の一塊。大小の丸い膨らみを重ね、左上からの光で陰影を付ける。外形は丸くしない"""
    x, y, r, _ = _polar()
    dx, dy = (.030*_field(rng, 26, 26)+.012*_field(rng, 9, 9) for _ in range(2))
    x2, y2 = x+dx, y+dy
    height = np.zeros((SIZE, SIZE))
    for k in range(34):
        d, a = (.16 if k < 5 else .52)*np.sqrt(rng.random()), rng.uniform(0, TAU)
        s = rng.uniform(.26, .36) if k < 5 else rng.uniform(.10, .25)
        q = 1-((x2-d*np.cos(a))**2+(y2-.82*d*np.sin(a))**2)/s**2
        height = np.maximum(height, np.where(q > 0, np.sqrt(np.clip(q, 0, 1))*s+.30*(.6-d), 0))
    soft = ndimage.gaussian_filter(height, 5)
    gy, gx = np.gradient(soft, 2/SIZE)
    z = 1/np.sqrt(1+gx**2+gy**2)
    light = _smooth(-.45, 1.05, (.42*gx+.60*gy+.68)*z)*(.80+.20*_smooth(0, .45, soft))
    n = _unit(_fbm(rng, 18, 4))
    shape = _smooth(.03, .30, ndimage.gaussian_filter(height, 3))*(.70+.30*n)
    return shape*(1-_smooth(.86, .99, r)), light


def _shard(rng):
    """割れた光の破片。縦に長い2枚の面で、境の線が明るい"""
    x, y, _, _ = _polar()
    def side(top, width):
        k = np.where(y < top, (y+.95)/(top+.95), (.95-y)/(.95-top))
        return width*np.clip(k, 0, 1)**.9
    line = .06*y-.04
    inside = np.minimum(x+side(-.10, .30), side(-.38, .22)-x)
    shape = _smooth(0, .03, inside)
    ridge = np.exp(-((x-line)/.022)**2)*np.clip(inside*8, 0, 1)
    face = np.where(x < line, .40, .74)+.20*y
    return shape*np.clip(.35+.65*np.maximum(face, ridge), 0, 1), np.clip(np.maximum(face, ridge), 0, 1)


def _glow(rng):
    _, _, r, _ = _polar()
    a = np.exp(-(r/.34)**2)*.8+np.exp(-(r/.11)**2)*.6
    return np.clip(a*(1-_smooth(.7, 1, r)), 0, 1), np.clip(1-r, 0, 1)


def _flare(rng):
    """打点の閃光。長い一筋と短い筋、中心の玉。左右の長さをそろえない"""
    x, y, r, _ = _polar()
    def ray(angle, length, width):
        c, s = np.cos(np.radians(angle)), np.sin(np.radians(angle))
        u, v = x*c+y*s, -x*s+y*c
        k = np.clip(1-np.abs(u)/np.where(u > 0, length, length*.72), 0, 1)
        return k**1.4*np.exp(-(v/(width*(.12+k)))**2)
    a = ray(90, .98, .050)+.55*ray(4, .52, .034)+.34*ray(52, .34, .024)+.28*ray(-37, .42, .020)
    return np.clip(a+.9*np.exp(-(r/.085)**2)+.22*np.exp(-(r/.26)**2), 0, 1)*(1-_smooth(.9, 1, r)), np.clip(1-r, 0, 1)


def _burst(rng):
    """飛び散る光。筋の向き・太さ・長さが全部違う。中心は抜けている"""
    x, y, r, t = _polar()
    a = np.zeros((SIZE, SIZE))
    for _ in range(58):
        c, w = rng.uniform(-np.pi, np.pi), rng.uniform(.006, .034)
        near, far = rng.uniform(.10, .34), rng.uniform(.42, .96)
        k = np.clip((r-near)/(far-near), 0, 1)
        d = np.angle(np.exp(1j*(t-c)))*r
        a = np.maximum(a, np.exp(-(d/(w*(1.05-k)+1e-4))**2)*_smooth(0, .16, k)*(1-k)**.7*rng.uniform(.5, 1))
    return np.clip(a, 0, 1), np.clip(1-r, 0, 1)


def _flame(rng):
    """炎の舌。根元がふくらみ、先が揺れて細る。上が先"""
    x, y, _, _ = _polar()
    h = np.clip((.95-y)/1.9, 0, 1)                              # 0 根元 → 1 先
    sway = (.13*np.sin(3.1*h+.6)+.09*np.sin(7.3*h+1.9))*h
    width = .50*np.clip(h/.20, 0, 1)**.55*np.clip(1-h, 0, 1)**.80+.004
    lick = _bend(_fbm(rng, 26, 4), 0, 0)
    e = 1-np.abs(x-sway+.055*lick*h)/width
    grain = _unit(_fbm(rng, 30, 4)*.6+np.roll(_field(rng, 9, 46), 40, 0))
    shape = _smooth(0, .55, e)*(.42+.58*grain)*_smooth(0, .05, h)*(1-_smooth(.95, .995, h))*(1-_smooth(.93, 1, np.abs(x)))
    return shape*(1-.35*h), np.clip(_smooth(.1, 1, e)*(1.15-h), 0, 1)


def _petal(rng):
    """桜の花びら。先に切れ込み、根元が細い。上が先"""
    x, y, _, _ = _polar()
    h = np.clip((.88-y)/1.72, 0, 1)
    width = .66*np.sin(np.pi*np.clip(h, 0, 1)**.72)**.8*(1-.12*h)
    top = .96-.17*np.exp(-(x/.13)**2)-.30*np.abs(x)**2.4
    inside = np.minimum(width-np.abs(x), (top-h)*1.3)
    shape = _smooth(0, .045, inside)*(h > .001)
    vein = sum(np.exp(-((x-k*h**1.3)/.012)**2) for k in (-.36, -.18, 0, .18, .36))*_smooth(.05, .3, h)*(1-h)
    shade = .50+.42*h+.16*x-.16*vein-.20*np.exp(-inside/.05)*(inside > 0)+.05*_unit(_fbm(rng, 30, 3))
    return shape, np.clip(shade, 0, 1)


def _leaf(rng):
    """とがった葉。中央の脈で明暗が分かれる"""
    x, y, _, _ = _polar()
    h = np.clip((.94-y)/1.88, 0, 1)
    mid = .07*np.sin(np.pi*h)
    width = .34*np.sin(np.pi*h**.85)**.9*(1-.25*h)
    inside = width-np.abs(x-mid)
    shape = _smooth(0, .03, inside)
    side = np.where(x < mid, .42, .74)
    rib = np.exp(-((x-mid)/.013)**2)
    veins = np.clip(np.cos((h*9-np.abs(x-mid)*7)*TAU), 0, 1)**10*.16
    return shape, np.clip(side+.12*h+.30*rib+veins-.15*np.exp(-np.maximum(inside, 0)/.03), 0, 1)


def _crystal(rng):
    """氷晶。根元が太く先がとがる柱。3枚の面と、中の筋と、明るい角"""
    x, y, _, _ = _polar()
    h = np.clip((.97-y)/1.94, 0, 1)
    width = np.where(h < .74, .34-.10*h/.74, .24*(1-h)/.26)+.02*(h < .985)
    skew = .10*np.clip((h-.74)/.26, 0, 1)
    u = (x-skew)/np.maximum(width, 1e-3)
    shape = _smooth(0, .05, (1-np.abs(u))*width/.24)*(h > .004)*(h < .992)
    a, b = -.42+.10*h, .30-.16*h
    face = np.where(u < a, .34, np.where(u < b, .80, .52))
    tip = (h > .74+.10*u)
    face = np.where(tip, np.clip(face+.22, 0, 1), face)
    line = np.exp(-((u-a)/.05)**2)+np.exp(-((u-b)/.045)**2)+.8*np.exp(-((h-.74-.10*u)/.008)**2)
    inner = _unit(_bend(_field(rng, 5, 60), 18*_field(rng, 40, 60), 0))
    shade = face*(.70+.45*inner)+.42*np.clip(line, 0, 1)+.10*(h-.5)
    return shape*(.80+.20*inner), np.clip(shade, 0, 1)


def _crack(rng):
    """地割れ。横が角度、縦が中心からの距離。中心から枝分かれして走る"""
    v, u = np.indices((SIZE, SIZE))/SIZE
    a, glow = np.zeros((SIZE, SIZE)), np.zeros((SIZE, SIZE))
    def run(start, lo, hi, wide):
        t = np.linspace(lo, hi, 26)
        way = np.cumsum(rng.normal(0, .020, 26)*(.35+.65*(rng.random(26) < .5)))+start
        c = np.interp(v[:, 0], t, way)[:, None]
        d = np.abs((u-c+.5) % 1-.5)*np.maximum(v, .03)*TAU     # 中心からの距離を掛けて、幅を実寸にそろえる
        w = wide*np.clip((hi-v)/(hi-lo), 0, 1)**.7*(v >= lo)*(v <= hi)
        np.maximum(a, np.where(w > 0, np.exp(-(d/np.maximum(w, 1e-5))**2), 0), out=a)
        np.maximum(glow, np.where(w > 0, np.exp(-d/np.maximum(4.5*w, 1e-5)), 0), out=glow)
        return t, way
    for k in range(11):
        far = rng.uniform(.55, .97)
        t, way = run((k+rng.uniform(-.28, .28))/11, .0, far, rng.uniform(.014, .026))
        for _ in range(rng.integers(1, 4)):
            i = rng.integers(6, 18)
            run(way[i]+rng.choice([-1, 1])*.004, t[i], min(.98, t[i]+rng.uniform(.14, .34)), .011)
    return np.clip(a, 0, 1), np.clip(glow, 0, 1)


def _rune(rng):
    """魔法陣の帯。実在しない文字を並べ、上下を細い線ではさむ。横につながる"""
    import cv2
    n = SIZE*2
    a = np.zeros((n, n), np.uint8)
    for y, w in ((60, 14), (110, 5), (n-110, 5), (n-60, 14)):
        cv2.line(a, (-9, y), (n+9, y), 255, w, cv2.LINE_AA)
    cells = 8
    for k in range(cells):
        cx, half = (k+.5)*n/cells, n/cells*.29
        spots = [(cx+half*i, n/2+n*.27*j) for j in (-1, -.33, .33, 1) for i in (-1, 0, 1)]
        order = rng.permutation(12)[:5]
        for i, j in zip(order, order[1:]):
            cv2.line(a, tuple(int(q) for q in spots[i]), tuple(int(q) for q in spots[j]), 255, 15, cv2.LINE_AA)
        i = rng.integers(12)
        cv2.circle(a, tuple(int(q) for q in spots[i]), 24, 255, 10, cv2.LINE_AA)
    a = cv2.resize(a, (SIZE, SIZE), interpolation=cv2.INTER_AREA)/255.
    return a, _unit(ndimage.gaussian_filter(a, 9, mode="wrap"), 0, 100)


def _silk(rng):
    """光の軌跡。長くなめらかな束と、所々の細い糸。ざらつきを入れない"""
    band = _field(rng, 190, 17)
    fold = _field(rng, 150, 6.5)
    a = _unit(_bend(band+.55*fold, 0, 9*_field(rng, 150, 60)))
    thread = np.clip(_field(rng, 170, 1.7)-1.15, 0, 1.5)/1.5
    return np.clip(.10+.80*a**1.35+.55*thread, 0, 1), _unit(fold)


def _needle(rng):
    """針の火花。両端がとがり、中心より先寄りが太く明るい。上が進む向き"""
    x, y, _, _ = _polar()
    h = np.clip((.96-y)/1.92, 0, 1)
    k = h**1.5*(1-h)**.62/(.707**1.5*.293**.62)
    d = np.abs(x)/(.20*k+1e-4)
    return np.clip(np.exp(-(d*1.5)**2)*np.clip(k*1.6, 0, 1), 0, 1)*(np.abs(y) < .955), np.clip(np.exp(-(d*2.8)**2)*k, 0, 1)


def _star(rng):
    """星の粒。小さい芯と、縦横の細い光"""
    x, y, r, _ = _polar()
    def ray(u, v, length):
        k = np.clip(1-np.abs(u)/length, 0, 1)
        return k**2.2*np.exp(-(v/(.018+.040*k))**2)
    a = np.exp(-(r/.085)**2)+.30*np.exp(-(r/.22)**2)+.85*ray(y, x, .95)+.70*ray(x, y, .80)
    return np.clip(a, 0, 1)*(1-_smooth(.86, .98, r)), np.clip(1-r, 0, 1)


def _bubble(rng):
    """泡。うすい膜の縁と、左上の照り返し、右下の細い返し"""
    x, y, r, _ = _polar()
    rim = np.exp(-((r-.82)/.045)**2)+.34*_smooth(.30, .84, r)*(r < .86)
    spot = np.exp(-(((x+.34)/.17)**2+((y-.38)/.11)**2))+.7*np.exp(-(((x+.52)/.06)**2+((y-.10)/.07)**2))
    back = .55*np.exp(-((r-.66)/.05)**2)*np.clip((x-y)/1.2, 0, 1)**2
    a = np.clip(rim*(.72+.28*np.clip((y-x)/1.6+.5, 0, 1))+spot+back, 0, 1)*(1-_smooth(.90, .98, r))
    return a, np.clip(spot+rim*.8, 0, 1)


def _flake(rng):
    """雪の結晶。6本の枝"""
    x, y, r, a = _polar()
    k = np.abs((a+np.pi/6) % (np.pi/3)-np.pi/6)              # いちばん近い枝からの角度
    u, v = r*np.cos(k), r*np.sin(k)                           # 枝に沿う向きと、直角の向き
    out = np.exp(-(v/.030)**2)*(u < .84)
    for at, size in ((.34, .20), (.56, .17), (.72, .10)):       # 枝から斜めに出る小枝
        t = (u-at)*.5+v*.866
        out = np.maximum(out, np.exp(-(((u-at)*.866-v*.5)/.024)**2)*(t > -.02)*(t < size))
    out = np.maximum(out, np.exp(-(r/.10)**2))
    return ndimage.gaussian_filter(np.clip(out, 0, 1), 2.)*(1-_smooth(.88, .98, r)), np.clip(1-r, 0, 1)


@lru_cache(1)
def flow():
    """煙と炎の連番（FLOW の順に12枚ずつ）"""
    from ..core.geom import ROOT
    path = ROOT/"assets/vfx/flow.npz"
    if not path.is_file():
        raise RuntimeError("煙と炎の連番 assets/vfx/flow.npz がありません。リポジトリの物を置くか、CUDA版の PyTorch がある端末で python -m halo.vfx.flow を実行してください")
    with np.load(path, allow_pickle=False) as q:
        data = q["data"]
    if data.shape != (12*len(FLOW), SIZE, SIZE, 2) or data.dtype != np.uint8:
        raise RuntimeError("煙と炎の連番 flow.npz の寸法が今のコードと違います。python -m halo.vfx.flow で作り直してください")
    return data


@lru_cache(1)
def real():
    """写実の連番（REAL の順に36枚ずつ）"""
    from ..core.geom import ROOT
    out = []
    for name, keys in REAL_FILES.items():
        path = ROOT/"assets/vfx"/name
        if not path.is_file():
            raise RuntimeError(f"写実の連番 assets/vfx/{name} がありません。リポジトリの物を置くか、CUDA版の PyTorch がある端末で python -m halo.vfx.combust を実行してください")
        with np.load(path, allow_pickle=False) as q:
            data = q["data"]
        if data.shape != (36*len(keys), SIZE, SIZE, 2) or data.dtype != np.uint8:
            raise RuntimeError(f"写実の連番 {name} の寸法が今のコードと違います。python -m halo.vfx.combust で作り直してください")
        out.append(data)
    return np.concatenate(out)


@lru_cache(1)
def sheets():
    """連番の全部。SHEETS の順"""
    return np.concatenate([flow(), real()])


def first(name):
    """連番 name の最初の絵の番号（sheets の中）"""
    return 12*FLOW.index(name) if name in FLOW else 12*len(FLOW)+36*REAL.index(name)


def upload():
    """描画へ渡す全部の絵。模様の後ろに連番が続く"""
    return np.ascontiguousarray(np.concatenate([build(), sheets()]))


@lru_cache(1)
def build():
    """N×512×512×2 の8bit"""
    # 展開版は作成時の模様を再生し、OpenCVを要求しない。
    from pathlib import Path
    cached = Path(__file__).with_name("patterns.npy")
    if cached.is_file():
        data = np.load(cached, allow_pickle=False)
        if data.shape != (len(NAMES), SIZE, SIZE, 2) or data.dtype != np.uint8:
            raise ValueError("VFX模様の寸法または型が違います")
        return np.ascontiguousarray(data)
    try:
        return ready()                                  # 今のコードで作った物が残っていれば、それを読む（約0.1秒。描き直すと約8秒）
    except (RuntimeError, OSError, ValueError, KeyError):
        pass
    try:
        import cv2      # noqa: F401  模様の一部は OpenCV で描く
    except ImportError:
        return ready()                                  # 描き直せない端末では、理由を伝えて止まる
    return fresh()


def fresh():
    """保存した物を使わず、最初から描く"""
    make = (_streak, _cloud, _wisp, _puff, _shard, _glow, _flare, _burst,
            _flame, _petal, _leaf, _crystal, _crack, _rune, _silk, _needle, _star, _bubble, _flake)
    out = np.stack([np.stack(f(np.random.default_rng(1900+i)), -1) for i, f in enumerate(make)])
    return np.ascontiguousarray(np.rint(np.clip(out, 0, 1)*255).astype(np.uint8))


def _stamp():
    """この模様を作るコードの指紋。改行の違いは無視する"""
    import hashlib
    from pathlib import Path
    return hashlib.sha256(Path(__file__).read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def ready():
    """OpenCV の無い端末用。作成済みの模様（assets/vfx/patterns.npz）を読む"""
    from ..core.geom import ROOT
    path = ROOT/"assets/vfx/patterns.npz"
    if not path.is_file():
        raise RuntimeError("効果の模様がありません。OpenCV（opencv-python）を入れるか、OpenCVのある端末で python -m halo.vfx.maps --save を実行してください")
    with np.load(path, allow_pickle=False) as q:
        if str(q["stamp"]) != _stamp():
            raise RuntimeError("効果の模様が今のコードより古い版です。OpenCVのある端末で python -m halo.vfx.maps --save を実行してください")
        return np.ascontiguousarray(q["data"])


if __name__ == "__main__":
    import sys
    if sys.argv[1:] == ["--save"]:
        from ..core.geom import ROOT
        (ROOT/"assets/vfx").mkdir(parents=True, exist_ok=True)
        np.savez_compressed(ROOT/"assets/vfx/patterns.npz", data=fresh(), stamp=_stamp())
        raise SystemExit
    from PIL import Image
    a = build()
    Image.fromarray(np.vstack([np.hstack(list(a[k:k+4, ..., c])) for k in range(0, len(a)-len(a) % 4, 4) for c in (0, 1)])).save(sys.argv[1])
