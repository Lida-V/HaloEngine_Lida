"""両耳応答の表。KEMARの測定を「音色（最小位相）」と「左右の到達時間」に分け、方向の間は別々に補間する。

測定した波形のまま混ぜると、到達時間の違う2つの山が重なって高音が打ち消し合う。分けておくと山は1つのまま動く。
音色の側は対数スペクトルなので、空気・壁・近さの効果も足し算で重ねられる。
"""
from functools import lru_cache
import numpy as np
from ...sound import SR
from .air import absorption, speed

N, BINS, TAPS = 256, 129, 192
LEAD = 8                                    # 分数遅延の立ち上がりを収める余白（標本）
FREQ = np.arange(BINS)*SR/N
ELEV = np.arange(-40, 91, 10)
AZIM = np.arange(0, 360, 5)
NEAR = np.array([.12, .16, .2, .25, .32, .42, .56, .75, 1., 1.4])     # 頭の中心からの距離 m


def minimum(logmag):
    """対数振幅（自然対数、0〜24 kHz の 129 点）→ 最小位相の複素対数スペクトル。"""
    m = 2048
    fine = np.arange(m//2+1)*(BINS-1)/(m//2)
    i = np.minimum(fine.astype(int), BINS-2)
    w = fine-i
    full = logmag[..., i]*(1-w)+logmag[..., i+1]*w
    c = np.fft.irfft(full, m, axis=-1)
    c[..., 1:m//2] *= 2
    c[..., m//2+1:] = 0
    out = np.fft.rfft(c, axis=-1)[..., ::m//2//(BINS-1)].copy()
    out.imag[..., [0, -1]] = 0
    return out


def _onset(h, logmag):
    """最小位相の応答と最もよく重なる遅れ（標本）。h (…,時間)。

    左右差の手掛かりになる 500 Hz〜3 kHz で合わせる。高い帯域を入れると、影の側の回り込みで方位ごとに跳ぶ。"""
    m, up = 512, 16
    M = np.exp(minimum(logmag))
    k = np.arange(m//2+1)*(BINS-1)/(m//2)
    i = np.minimum(k.astype(int), BINS-2)
    M = M[..., i]*(1-(k-i))+M[..., i+1]*(k-i)
    f = k*SR/N
    X = np.fft.rfft(h, m, axis=-1)*np.conj(M)*np.clip((f-250)/250, 0, 1)*np.clip((4000-f)/1000, 0, 1)
    r = np.fft.irfft(X, m*up, axis=-1)[..., :m*up//4]
    j = np.clip(r.argmax(-1), 1, r.shape[-1]-2)
    a, b, c = (np.take_along_axis(r, (j+q)[..., None], -1)[..., 0] for q in (-1, 0, 1))
    return (j+.5*(a-c)/(a-2*b+c))/up


@lru_cache(maxsize=1)
def measured():
    """測定点ごとの対数振幅と到達時間差を 10度×5度の格子へ。→ (仰角, 方位, 耳, 129), (仰角, 方位)"""
    from ..kemar import measurements
    rings = measurements()
    logs = np.zeros((len(ELEV), len(AZIM), 2, BINS))
    itd = np.zeros((len(ELEV), len(AZIM)))
    for i, el in enumerate(ELEV):
        az, ir = rings[int(el)]
        az, ir = np.asarray(az, float), np.asarray(ir, float)
        ir = ir.transpose(0, 2, 1)
        rows = np.log(np.maximum(1e-4, np.abs(np.fft.rfft(ir, N, axis=2))))
        # 128点の測定は約350 Hzより下が当てにならない。低音は両耳とも同じ大きさへ寄せる。
        low = rows[..., 2].mean(1, keepdims=True)
        rows[..., 0], rows[..., 1] = low, .5*(low+rows[..., 2])
        late = _onset(ir, rows)
        late = late[:, 0]-late[:, 1]      # 右側の音なので左が遅れる
        if len(az) == 1:
            logs[i] = rows[0].mean(0)       # 真上は左右をそろえる
            continue
        late[az == 0] = 0
        late[az == 180] = 0
        for j, a in enumerate(AZIM):
            q = a if a <= 180 else 360-a
            k = min(max(1, int(az.searchsorted(q))), len(az)-1)
            w = (q-az[k-1])/(az[k]-az[k-1])
            row = rows[k-1]*(1-w)+rows[k]*w
            logs[i, j] = row if a <= 180 else row[::-1]
            itd[i, j] = (late[k-1]*(1-w)+late[k]*w)*(1 if a <= 180 else -1)
    for j in (0, len(AZIM)//2):             # 正面・真後ろは左右対称
        logs[:, j] = logs[:, j].mean(1, keepdims=True)
    # 全方向の平均で割る。ヘッドホンでは耳の穴の共鳴が二重に掛かるので、方向による違いだけを残す。
    weight = np.cos(np.radians(ELEV))
    weight[-1] = np.sin(np.radians(2.5))
    power = np.einsum("i,ijef->f", weight, np.exp(2*logs))/(weight.sum()*2*len(AZIM))
    logs -= .5*np.log(power)
    return logs, itd


def _finish(logs):
    # 測定の無い帯域（22 kHz以上）で分数遅延が暴れないよう、19 kHzから落とす。
    tone = logs-np.maximum(0, (FREQ-19000)/5000)*3.5-.5*np.log(2)
    return minimum(tone).astype(np.complex64)


@lru_cache(maxsize=8)
def table(output="headphones", cue=1., width=1.):
    """→ 複素対数スペクトル (14,72,2,129)、耳ごとの遅れ（標本）(14,72,2)"""
    if output == "headphones":
        logs, itd = measured()
        delay = np.stack([np.maximum(itd, 0), np.maximum(-itd, 0)], -1)
        return _finish(logs*cue), delay.astype(np.float32)
    # 左右30度に置いた2本のスピーカー。後ろの音は出せないので、少しこもらせて前と分ける。
    az, el = np.radians(AZIM)[None], np.radians(ELEV)[:, None]
    pan = np.clip(np.sin(az)*np.cos(el)/np.sin(np.radians(30))*width, -1, 1)
    gains = np.log(np.maximum(10**(-30/20), np.sqrt(np.stack([.5-.5*pan, .5+.5*pan], -1))))+.5*np.log(2)
    rear = np.clip(-np.cos(az)*np.cos(el), 0, 1)*cue
    shelf = -.5*np.log(1+(FREQ/4500)**2)/(1+.5*np.log(1+(FREQ/4500)**2))
    logs = gains[..., None]+.6*rear[..., None, None]*shelf
    return _finish(logs), np.zeros((len(ELEV), len(AZIM), 2), np.float32)


@lru_cache(maxsize=2)
def near(radius=.0875):
    """近い音源での変化。剛体球に点音源を当てた厳密解（Duda・Martens 1998）の、1.4 m との比。

    距離そのものによる音量の変化は含まない。→ 複素対数 (距離10, 耳からの角度19, 129)"""
    from scipy.special import eval_legendre, spherical_jn, spherical_yn
    mu = 2*np.pi*FREQ[1:]*radius/speed()
    order = np.arange(int(mu[-1]+30))[:, None]
    P = eval_legendre(order, np.cos(np.radians(np.arange(0, 181, 10))))
    with np.errstate(all="ignore"):
        slope = spherical_jn(order, mu, True)+1j*spherical_yn(order, mu, True)
        rows = []
        for d in NEAR:
            rho = d/radius
            h = spherical_jn(order, mu*rho)+1j*spherical_yn(order, mu*rho)
            ratio = np.nan_to_num(h/slope, posinf=0, neginf=0)
            rows.append(np.abs(rho/mu*np.einsum("mf,ma->af", (2*order+1)*ratio, P)))
    logs = np.log(np.maximum(1e-5, np.array(rows)))
    logs -= logs[-1:]
    logs = np.concatenate([logs[..., :1], logs], -1)
    # 影の側の高い帯域は干渉のしまが細かい。間の距離で補間できるよう、変化を±24 dBに収める。
    return minimum(np.clip(logs, -2.76, 2.76)).astype(np.complex64)


@lru_cache(maxsize=4)
def basis(celsius=20., humidity=50.):
    """→ (空気 1 m分, 遮られたときの高音の減り 1.0分) の複素対数 (2,129)"""
    air = -absorption(FREQ, celsius, humidity)*np.log(10)/20
    wall = -np.log(10)/20*6*np.log2(np.maximum(1, FREQ/250))         # 質量則の傾き 6 dB/オクターブ
    return np.stack([minimum(air), minimum(wall)]).astype(np.complex64)
