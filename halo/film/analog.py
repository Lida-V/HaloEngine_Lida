"""アナログ映像風のフレーム効果（VHS / CRT / フィルム）。

numpyだけで動くオフライン処理。乱数は (seed, frame, 用途) から毎回作り直し、
前フレームの状態を持たない。したがって途中のフレームだけを描いても、
先頭から順に描いた場合と同じ結果になる。

    from halo.film.analog import analog
    out = analog(rgb, 12, style="vhs", strength=0.8, seed=7)
"""
import operator

import numpy as np

__all__ = ["STYLES", "analog"]

_TO_YIQ = np.array([[0.299, 0.587, 0.114],
                    [0.595716, -0.274453, -0.321263],
                    [0.211456, -0.522591, 0.311135]])
_TO_RGB = np.linalg.inv(_TO_YIQ).T.astype(np.float32)
_TO_YIQ = _TO_YIQ.T.astype(np.float32)


# --- 共通部品 ---------------------------------------------------------------

def _rng(seed, index, tag):
    """用途tagごとに独立した乱数。負数や大きな整数も64bitに畳んで受ける。"""
    words = [tag]
    for value in (seed, index):
        value &= 0xFFFFFFFFFFFFFFFF
        words += [value & 0xFFFFFFFF, value >> 32]
    return np.random.Generator(np.random.PCG64(np.random.SeedSequence(words)))


def _smooth(t):
    return t * t * (3.0 - 2.0 * t)


def _drift(seed, frame, tag, period, size):
    """periodフレーム間隔の乱数を滑らかにつないだ、[-1, 1]の値をsize個返す。"""
    key, rest = divmod(frame, period)
    a = _rng(seed, key, tag).uniform(-1, 1, size)
    b = _rng(seed, key + 1, tag).uniform(-1, 1, size)
    return a + (b - a) * _smooth(rest / period)


def _spread(nodes, count):
    """節点の値を、count行へ滑らかに引き伸ばす。"""
    pos = np.linspace(0, len(nodes) - 1, count)
    i = np.minimum(pos.astype(np.intp), len(nodes) - 2)
    return nodes[i] + (nodes[i + 1] - nodes[i]) * _smooth(pos - i)


def _blur_x(a, radius):
    """横方向の箱型ぼかし。画面外は端の画素で埋め、反対側へ回り込ませない。"""
    if radius < 1:
        return a
    pad = [(0, 0)] * a.ndim
    pad[1] = (radius + 1, radius)
    total = np.cumsum(np.pad(a, pad, mode="edge"), axis=1, dtype=np.float64)
    n = 2 * radius + 1
    return ((total[:, n:] - total[:, :-n]) / n).astype(np.float32)


def _axis(pos, size):
    pos = np.clip(pos, 0, size - 1)
    lo = pos.astype(np.intp)
    return lo, np.minimum(lo + 1, size - 1), (pos - lo).astype(np.float32)


def _sample(img, y, x):
    """双線形補間。y, xは互いにブロードキャスト可能な画素座標。端は固定。"""
    h, w = img.shape[:2]
    y0, y1, fy = _axis(y, h)
    x0, x1, fx = _axis(x, w)
    fy, fx = fy[..., None], fx[..., None]
    top = img[y0, x0] * (1 - fx) + img[y0, x1] * fx
    low = img[y1, x0] * (1 - fx) + img[y1, x1] * fx
    return top * (1 - fy) + low * fy


# --- 各スタイル。入出力は0〜1を基準とするfloat32のRGB ------------------------

def _vhs(img, frame, seed):
    h, w = img.shape[:2]
    rows = np.arange(h)

    # トラッキング帯。上下の画面外まで動かし、折り返しを見せない。
    period = 150
    phase = (frame + int(_rng(seed, 0, 10).integers(period))) % period / period
    center = (1.3 - 1.6 * phase) * h
    band = np.exp(-((rows + 0.5 - center) / max(0.035 * h, 0.75)) ** 2)

    # 時間軸の揺れ。行方向にも時間方向にも連続させる。
    slow = _spread(_drift(seed, frame, 11, 9, 9), h)
    fast = _spread(_drift(seed, frame, 12, 2, max(2, h // 12 + 2)), h)
    tear = _spread(_drift(seed, frame, 13, 2, max(2, h // 5 + 2)), h)
    shift = w * (0.0022 * slow + 0.0008 * fast + band * (0.010 + 0.012 * tear))
    img = _sample(img, rows[:, None], np.arange(w)[None, :] + shift[:, None])

    # 色信号だけ帯域を狭め、右へ遅らせて滲ませる。
    yiq = img @ _TO_YIQ
    luma = _blur_x(yiq[..., 0], round(w / 900))
    radius = round(w / 110)
    chroma = _blur_x(_blur_x(yiq[..., 1:], radius), radius)
    chroma = _sample(chroma, rows[:, None], np.arange(w)[None, :] - w / 160)

    # 横に伸びたテープノイズ。帯の中では強め、白い筋を加える。
    rng = _rng(seed, frame, 14)
    grain = round(w / 700) + 1
    band = band[:, None].astype(np.float32)
    noise = _blur_x(rng.standard_normal((h, w), np.float32), grain)
    noise *= (2 * grain + 1) ** 0.5
    luma = 0.03 + 0.94 * luma + noise * (0.022 + 0.10 * band)
    streak = _blur_x((rng.random((h, w), np.float32) > 0.985)
                     .astype(np.float32), 2 * grain)
    luma += band * np.minimum(streak * 3.0, 0.6)
    stain = _blur_x(rng.standard_normal((h, w, 2), np.float32), radius + 1)
    chroma = chroma * (1 - 0.6 * band[..., None]) + stain * 0.07

    return np.concatenate([luma[..., None], chroma], axis=2) @ _TO_RGB


def _crt(img, frame, seed):
    h, w = img.shape[:2]
    v = ((np.arange(h) + 0.5) * 2 / h - 1)[:, None]
    u = ((np.arange(w) + 0.5) * 2 / w - 1)[None, :]

    # 弱い樽形の曲面。管面の外は黒へ、約1画素の幅で滑らかに落とす。
    su, sv = u * (1 + 0.025 * v * v), v * (1 + 0.035 * u * u)
    x, y = (su + 1) * w / 2 - 0.5, (sv + 1) * h / 2 - 0.5
    mask = np.clip((1 - abs(su)) * w / 2 + 0.5, 0, 1)
    mask = mask * np.clip((1 - abs(sv)) * h / 2 + 0.5, 0, 1)
    out = _sample(_blur_x(img, round(w / 1100)), y, x)

    # 走査線、周辺減光、ゆっくり流れる明暗。
    pitch = max(3.0, h / 270)
    line = 0.86 + 0.14 * np.cos(2 * np.pi * (y + 0.5) / pitch)
    shade = 1 - 0.16 * (su * su + sv * sv) / 2
    start = int(_rng(seed, 0, 20).integers(180))
    roll = 1 + 0.025 * np.cos(np.pi * sv - 2 * np.pi * ((frame + start) % 180) / 180)
    hum = 1 + 0.008 * float(_drift(seed, frame, 21, 2, 1)[0])
    gain = mask * line * shade * roll * hum * 1.18

    # RGBの縦縞蛍光体。3本の平均利得は1。
    cell = np.arange(w) // max(1, round(h / 1080)) % 3
    phosphor = np.where(cell[:, None] == np.arange(3), 1.20, 0.90)
    return out * gain[..., None].astype(np.float32) * phosphor.astype(np.float32)


def _film(img, frame, seed):
    h, w = img.shape[:2]
    # ゲートの揺れは画面全体のサブピクセル移動。
    weave = _drift(seed, frame, 30, 7, 2) + 0.3 * _drift(seed, frame, 31, 2, 2)
    dy, dx = weave * h * np.array([0.0022, 0.0028])
    out = _sample(img, np.arange(h)[:, None] + dy, np.arange(w)[None, :] + dx)

    rng = _rng(seed, frame, 32)
    flicker = 1 + 0.025 * _drift(seed, frame, 33, 5, 1)[0] + rng.uniform(-0.02, 0.02)
    out = out * np.float32(flicker)
    out += rng.standard_normal((h, w, 1), np.float32) * np.float32(0.016)

    # 縦傷は36フレーム単位で現れ、ゆっくり動き、滑らかに消える。
    for slot in range(3):
        key, rest = divmod(frame + slot * 12, 36)
        r = _rng(seed, key, 40 + slot)
        if r.random() > 0.6:
            continue
        t = rest / 36
        x = (r.uniform(0.03, 0.97) + r.uniform(-0.02, 0.02) * t) * w
        width = max(0.6, h * r.uniform(0.0005, 0.0011))
        tone = r.choice([-0.22, 0.28]) * np.sin(np.pi * t)
        wear = 0.65 + 0.35 * _spread(r.uniform(-1, 1, 9), h)
        line = np.exp(-((np.arange(w) + 0.5 - x) / width) ** 2)
        out += (tone * wear[:, None] * line[None, :])[..., None].astype(np.float32)

    # 塵は1フレームだけの不規則な斑点。画面内に切った矩形だけを描く。
    for _ in range(int(rng.integers(3, 10))):
        cx, cy = rng.uniform(0, w), rng.uniform(0, h)
        size = max(0.6, h * 0.0015 * rng.uniform(0.7, 2.6))
        stretch, angle = rng.uniform(1, 3), rng.uniform(0, np.pi)
        wobble, tone = rng.uniform(0, 2 * np.pi), rng.choice([-0.65, -0.65, 0.6])
        reach = int(np.ceil(size * stretch * 2)) + 1
        x0, x1 = max(0, int(cx) - reach), min(w, int(cx) + reach + 1)
        y0, y1 = max(0, int(cy) - reach), min(h, int(cy) + reach + 1)
        px = np.arange(x0, x1)[None, :] + 0.5 - cx
        py = np.arange(y0, y1)[:, None] + 0.5 - cy
        a = (px * np.cos(angle) + py * np.sin(angle)) / (size * stretch)
        b = (py * np.cos(angle) - px * np.sin(angle)) / size
        edge = 1 + 0.25 * np.sin(3 * np.arctan2(b, a) + wobble)
        spot = tone * np.exp(-(np.hypot(a, b) / edge) ** 4)
        out[y0:y1, x0:x1] += spot[..., None].astype(np.float32)
    return out


_EFFECTS = {"vhs": _vhs, "crt": _crt, "film": _film}
STYLES = tuple(_EFFECTS)


def analog(rgb, frame, *, style="vhs", strength=1.0, seed=0):
    """uint8のRGB/RGBA画像 (高さ, 幅, 3か4) に効果をかけ、新しい配列を返す。

    frame     フレーム番号（整数）。時間変化はこの番号だけで決まる。
    style     "vhs"、"crt"、"film" のいずれか。
    strength  原画との混合率 [0, 1]。0は原画と完全に一致する。
    seed      ノイズや傷の配置を選ぶ整数。

    入力は変更しない。アルファはそのまま複写する。RGBは乗算済みとして扱わず、
    透明部にも効果をかける。不正な引数はTypeErrorかValueErrorになる。
    """
    if not isinstance(rgb, np.ndarray) or rgb.dtype != np.uint8:
        raise TypeError("rgbはuint8のnumpy配列にしてください")
    if rgb.ndim != 3 or rgb.shape[2] not in (3, 4) or 0 in rgb.shape:
        raise ValueError("rgbの形は空でない (高さ, 幅, 3か4) にしてください")
    if style not in STYLES:
        raise ValueError("styleは%sから選んでください" % ", ".join(STYLES))
    frame, seed, strength = operator.index(frame), operator.index(seed), float(strength)
    if not 0.0 <= strength <= 1.0:
        raise ValueError("strengthは0以上1以下にしてください")

    out = np.array(rgb, order="C")
    if strength == 0.0:
        return out
    src = out[..., :3].astype(np.float32)
    effect = np.clip(_EFFECTS[style](src / 255, frame, seed) * 255, 0, 255)
    out[..., :3] = np.rint(src + (effect - src) * np.float32(strength))
    return out
