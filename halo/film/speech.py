# Copyright (c) 2026 Lida
"""せりふ → 口の形。かな文字と時刻から、または WAV の音から母音を推定する（学習済みモデルは使わない）。"""
import functools, wave
import numpy as np
_G = ("あかがさざただなはばぱまやらわぁゃゎ", "いきぎしじちぢにひびぴみりゐぃ", "うくぐすずつづぬふぶぷむゆるゔぅゅ", "えけげせぜてでねへべぺめれゑぇ", "おこごそぞとどのほぼぽもよろをぉょ")
KANA = {c: v for v, g in zip("aiueo", _G) for c in g}
LIPS = set("まみむめもばびぶべぼぱぴぷぺぽ")               # 出す前に唇を閉じる音
FORMANT = dict(a=(800, 1350), i=(325, 2350), u=(375, 1375), e=(525, 1950), o=(500, 950))
PAUSE = {"、": 1.4, ",": 1.4, "。": 2.4, ".": 2.4, "！": 2., "!": 2., "？": 2., "?": 2., "…": 2.4, " ": 1., "　": 1., "\n": 2.4}


def morae(text):
    """→ [(母音 a i u e o / n / closed / sil, 長さの比, 唇を閉じてから出すか)]"""
    r = []
    for c in text:
        if "ァ" <= c <= "ヶ": c = chr(ord(c) - 96)
        if c in PAUSE: r.append(("sil", PAUSE[c], False))
        elif c in "・「」『』〜~♪": continue
        elif c == "ー": r.append((r[-1][0], 1., False)) if r and r[-1][0] != "sil" else None
        elif c in "ぁぃぅぇぉゃゅょゎ" and r and r[-1][0] in "aiueo": r[-1] = (KANA[c], r[-1][1], r[-1][2])
        elif c == "ん": r.append(("n", .9, False))
        elif c == "っ": r.append(("closed", .8, False))
        elif c in KANA: r.append((KANA[c], 1., c in LIPS))
        else: raise ValueError(f"say: {c!r} は読めません。ひらがなかカタカナの読みで書いてください（漢字は kana に読みを書く）")
    return r


def from_kana(text, t0=0., seconds=None, rate=7.5):
    """→ [(始まり秒, 終わり秒, 形, 強さ, 唇を閉じるか)]。seconds を省くと 1 秒に rate 音で話す"""
    m = morae(text); w = np.array([x[1] for x in m]); T = w.sum() / rate if seconds is None else seconds; e = t0 + np.r_[0, np.cumsum(w)] / max(w.sum(), 1e-9) * T; out = []
    for k, (v, _, lip) in enumerate(m): last = k + 1 == len(m) or m[k + 1][0] == "sil"; out.append((e[k], e[k + 1], v, .8 if last else 1., lip))
    return out


def read_wav(path):
    with wave.open(str(path), "rb") as f: n, c, b, r = f.getnframes(), f.getnchannels(), f.getsampwidth(), f.getframerate(); d = f.readframes(n)
    if b == 3: a = np.frombuffer(d, np.uint8).reshape(-1, 3).astype(np.int32); x = (a[:, 0] | a[:, 1] << 8 | a[:, 2] << 16); x = np.where(x >= 1 << 23, x - (1 << 24), x) / float(1 << 23)
    elif b in (1, 2, 4): x = np.frombuffer(d, {1: np.uint8, 2: np.int16, 4: np.int32}[b]).astype(float); x = (x - 128) / 128 if b == 1 else x / float(1 << (8 * b - 1))
    else: raise ValueError("audio: 8〜32bit の PCM の WAV を使ってください")
    return x.reshape(-1, c).mean(1), r


@functools.lru_cache(16)
def _dft_basis(step_ratio):
    hz = np.arange(200, 3151, 50.)
    return hz, np.exp(-2j * np.pi * hz[:, None] * step_ratio * np.arange(13))


def _vowel(x, rate):
    """線形予測で声の山（フォルマント）を2つ探し、いちばん近い母音を返す"""
    q = max(1, round(rate / 10000)); x = x[:len(x) // q * q].reshape(-1, q).mean(1)
    if len(x) < 14: return "a"
    x = (x[1:] - .96 * x[:-1]) * np.hamming(len(x) - 1); r = np.array([x[:len(x) - k] @ x[k:] for k in range(13)])
    if not np.isfinite(r).all() or r[0] < 1e-9: return "a"
    from scipy.linalg import solve_toeplitz
    r[0] *= 1.0001; a = np.r_[1, -solve_toeplitz(r[:-1], r[1:])]; hz, E = _dft_basis(q / rate); p = 1 / np.maximum(np.abs(E @ a), 1e-8)
    pk = [k for k in range(1, len(hz) - 1) if p[k - 1] < p[k] >= p[k + 1]]; low = [k for k in pk if hz[k] <= 1000]; top = max((p[k] for k in low), default=0); f1 = next((hz[k] for k in low if p[k] >= .5 * top), 450.); f2 = next((hz[k] for k in pk if hz[k] >= max(800, f1 + 300)), 1500.)
    return min(FORMANT, key=lambda v: np.log(f1 / FORMANT[v][0]) ** 2 + np.log(f2 / FORMANT[v][1]) ** 2)


def from_wav(path, kana=None, t0=0.):
    """声のある所を音量から探し、読みがあれば割り付け、無ければ母音を推定する"""
    x, rate = read_wav(path); hop = max(1, rate // 100); n = len(x) // hop
    if not n: return []
    f = x[:n * hop].reshape(n, hop); rms = f.std(1); peak = rms.max(); on = rms >= max(10 ** (-48 / 20), peak * .042); runs = []
    for i in np.flatnonzero(on):
        if runs and i - runs[-1][1] <= 6: runs[-1][1] = i + 1
        else: runs.append([i, i + 1])
    runs = [r for r in runs if r[1] - r[0] >= 4]; amp = lambda a, b: .45 + .55 * float(np.sqrt(rms[a:max(b, a + 1)].max() / peak)); out = []
    if not runs: return []
    if kana:   # 声のある時間だけをつないだ時計の上で、読みを割り付ける
        m = [q for q in morae(kana) if q[0] != "sil"]
        if not m: return []
        w = np.array([q[1] for q in m]); ws = float(w.sum())
        if ws <= 0: return []
        L = np.array([b - a for a, b in runs]); C = np.r_[0, np.cumsum(L)]; e = np.r_[0, np.cumsum(w)] / ws * C[-1]
        for k, (v, _, lip) in enumerate(m):
            for (a, b), c in zip(runs, C):
                p, q = max(e[k], c) - c + a, min(e[k + 1], c + b - a) - c + a
                if q - p > .5: out.append((t0 + p / 100, t0 + q / 100, v, amp(int(p), int(q)), lip and p - a >= e[k] - c - .5))
        return out
    for a, b in runs:
        lab = [_vowel(x[max(0, (i - 1) * hop):(i + 3) * hop], rate) for i in range(a, b, 2)]; lab = [max(set(lab[max(0, i - 2):i + 3]), key=lab[max(0, i - 2):i + 3].count) for i in range(len(lab))]; s = 0
        for i in range(1, len(lab) + 1):
            if i == len(lab) or lab[i] != lab[s]: p, q = a + 2 * s, min(b, a + 2 * i); out.append((t0 + p / 100, t0 + q / 100, lab[s], amp(p, q), False)); s = i
    return out
