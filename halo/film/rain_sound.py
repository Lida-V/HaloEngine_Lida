"""雨の街の映像に付ける音。雨音と濡れた石畳の足音を式で作り、新しい WAV に書く（音楽なし）。

    write("rain.wav", frames=240, fps=24, steps=[0, 13, 26], seed=47, rain=.65)
"""
from io import BytesIO
from pathlib import Path
import wave
import numpy as np
from ..sound import SR, ring, step

PEAK = .89       # 仕上がりの上限（約 -1 dBFS）


def write(path, *, frames, fps, steps, seed=47, rain=.65):
    """48 kHz・16 bit・ステレオの WAV を作り、その Path を返す。同名のファイルがあれば FileExistsError。

    steps は接地するコマの番号（0 始まり、重複なしの昇順）。rain は雨の強さで、0 なら足音だけ。
    """
    path = Path(path)
    _check(frames, fps, steps, seed, rain)
    if path.exists():
        raise FileExistsError(f"既にあるので上書きしません: {path}")
    x = _rain(round(frames * SR / fps), seed, rain)
    _walk(x, [round(k * SR / fps) for k in steps], seed)
    x *= _fade(len(x), .002, .020)[:, None]              # 頭の足音を残すため、全体の入りは短く
    x *= min(1., PEAK / max(np.abs(x).max(), 1e-9))
    data = BytesIO()
    with wave.open(data, "wb") as w:
        w.setnchannels(2); w.setsampwidth(2); w.setframerate(SR)
        w.writeframes(np.rint(x * 32767).astype("<i2").tobytes())
    with open(path, "xb") as f:                          # x: 合成中に同名ができても上書きしない
        f.write(data.getvalue())
    return path


def _check(frames, fps, steps, seed, rain):
    whole = lambda v, lo, hi=float("inf"): type(v) is int and lo <= v <= hi      # bool は整数と見なさない
    if not whole(frames, 1, 720): raise ValueError(f"frames は 1..720 の整数です: {frames!r}")
    if not whole(fps, 12, 60): raise ValueError(f"fps は 12..60 の整数です: {fps!r}")
    if not whole(seed, 0): raise ValueError(f"seed は 0 以上の整数です: {seed!r}")
    if isinstance(rain, bool) or not isinstance(rain, (int, float)) or not 0 <= rain <= 1:
        raise ValueError(f"rain は 0..1 の数です: {rain!r}")
    if not isinstance(steps, list) or not all(whole(k, 0, frames - 1) for k in steps):
        raise ValueError(f"steps は 0..{frames - 1} の整数の list です: {steps!r}")
    if any(a >= b for a, b in zip(steps, steps[1:])):
        raise ValueError(f"steps は重複なしの昇順です: {steps!r}")


def _fade(n, up, down):
    """両端が 0 のなめらかな音量の線。短い音では、入りと終わりを長さの 1/4 までにする"""
    g = np.ones(n)
    for seconds, side in ((up, g), (down, g[::-1])):
        k = min(int(seconds * SR), n // 4)
        side[:k] *= .5 - .5 * np.cos(np.pi * np.arange(k) / k)
    return g


def _add(x, at, y, pan):
    """at から y を足す。はみ出す分は捨てる。pan は -1（左）..1（右）"""
    y = y[:max(len(x) - at, 0)]
    x[at:at + len(y)] += y[:, None] * np.sqrt([(1 - pan) / 2, (1 + pan) / 2])


def _drop(f, ms):
    """水滴1つ。高さが少し上がりながら消える"""
    t = np.arange(int(ms * .005 * SR)) / SR
    return np.sin(2 * np.pi * f * (t + 8 * t * t)) * np.exp(-t / (ms * .001)) * np.minimum(t * 3000, 1)


def _rain(n, seed, rain):
    """遠くの雨（左右で別の雑音＋共通の低い響き）と、近くの雨滴"""
    x = np.zeros((n, 2))
    if not rain: return x
    rng = np.random.default_rng([seed, 101])
    seconds = max(12, -(-n // SR))                       # 短い映像でも雨の音量が変わらない長さ
    near = [ring(700, 7500, seconds, int(k), (2, 5, 9), .18)[:n] for k in rng.integers(2**32, size=2)]
    far = ring(140, 700, seconds, int(rng.integers(2**32)), (1, 3), .2)[:n]
    x += np.stack(near, 1) + .45 * far[:, None]
    for _ in range(rng.poisson(70 * rain * n / SR)):
        y = _drop(np.exp(rng.uniform(np.log(1100), np.log(6500))), rng.uniform(1.5, 6))
        _add(x, int(rng.integers(n)), y * .16 * rng.uniform(.15, 1) ** 2, rng.uniform(-.9, .9))
    return x * rain * _fade(n, .5, .7)[:, None]


def _walk(x, starts, seed):
    """濡れた石畳の足音。石の足音に、薄い水の音と小さなはねを重ね、左右の足を交互に置く"""
    water = ring(1600, 6500, 1, seed, (1,), 0)
    t = np.arange(int(.16 * SR)) / SR
    shape = np.minimum(t / .006, 1) * np.exp(-t / .032)
    for i, at in enumerate(starts):
        rng = np.random.default_rng([seed, 102, i])
        pan, gain = (-.2, .2)[i % 2], rng.uniform(.85, 1)
        _add(x, at, gain * step("stone", seed + i), pan)
        cut = rng.integers(len(water) - len(t))
        _add(x, at, gain * .5 * water[cut:cut + len(t)] * shape, pan)
        for _ in range(rng.integers(4, 9)):
            y = _drop(rng.uniform(900, 3800), rng.uniform(3, 9))
            _add(x, at + int(rng.uniform(.015, .13) * SR), y * gain * rng.uniform(.015, .06), pan + rng.uniform(-.5, .5))
