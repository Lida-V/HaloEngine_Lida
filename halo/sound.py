# Copyright (c) 2026 Lida
"""窓で鳴らす音。足音・着地・衣ずれ・風を式で作る。プロジェクトの sounds/ に同じ名前の wav を置けば、そちらを使う。

    sounds/step_grass_1.wav, step_grass_2.wav …（番号の数だけ、かわるがわる鳴る。番号なしの1つでもよい）
    名前：step_・land_ ＋ grass dirt stone sand snow、cloth（跳ぶ時の衣ずれ）、wind・leaves（輪になる）、get・hurt・stomp・win・lose（遊び）、bgm（輪になる曲）
"""
from copy import deepcopy
import ctypes
from pathlib import Path
import numpy as np
from .core.geom import dll
SR, GROUNDS, LOOPS = 48000, ("grass", "dirt", "stone", "sand", "snow"), ("wind", "leaves", "bgm")


def _band(x, lo, hi, order=2):
    from scipy.signal import butter, sosfilt
    return sosfilt(butter(order, [lo, min(hi, SR * .45)], "band", fs=SR, output="sos"), x)


def _grains(rng, n, count, lo, hi, at, spread, ms):
    """短い粒の集まり（草の葉・砂利・雪のきしみ）"""
    o = np.zeros(n)
    for a, f, g in zip(rng.normal(at, spread, count), np.exp(rng.uniform(np.log(lo), np.log(hi), count)), rng.uniform(.2, 1, count) ** 2):
        k = int(ms * 1e-3 * SR * rng.uniform(.5, 1.6)); i = int(max(a, .002) * SR)
        if i + k < n: t = np.arange(k) / SR; o[i:i + k] += g * np.sin(2 * np.pi * f * t + rng.uniform(0, 6)) * np.exp(-t / (ms * .25e-3)) * np.minimum(t * 4000, 1)
    return o


def _thump(n, f, ms, at=0.): t = np.maximum(np.arange(n) / SR - at, 0); return np.sin(2 * np.pi * (f * t + f * .012 * (1 - np.exp(-t / .012)))) * np.exp(-t / (ms * 1e-3)) * np.minimum(t * 700, 1)
def _swell(n, up, down): t = np.arange(n) / SR; return np.minimum(t / up, 1) ** 1.5 * np.exp(-np.maximum(t - up, 0) / down)


def step(kind, seed, land=False):
    """足音1つ。かかと → つま先の2度当たり。land は両足の着地"""
    rng = np.random.default_rng([seed, GROUNDS.index(kind), int(land)]); n = int(SR * (.42 if land else .30)); w = rng.normal(0, 1, n); two = .02 if land else rng.uniform(.055, .075); j = lambda a: a * rng.uniform(.93, 1.07)
    if kind == "stone": t = np.arange(n) / SR; tap = lambda at, g: g * sum(a * np.sin(2 * np.pi * j(f) * np.maximum(t - at, 0)) * np.exp(-np.maximum(t - at, 0) / d) * (t >= at) for f, a, d in ((1150, .5, .010), (1900, .7, .007), (2950, .45, .005), (4300, .25, .003))); x = .75 * _thump(n, j(120), 26) + tap(.001, .8) + tap(two, .42) + .30 * _band(w, 1800, 7000) * (_swell(n, .001, .010) + .5 * np.roll(_swell(n, .001, .016), int(two * SR)))
    elif kind == "dirt": x = .9 * _thump(n, j(88), 34) + .45 * _band(w, 300, 1800) * _swell(n, .004, .035) + .30 * _grains(rng, n, 46, 1400, 5200, .055, .030, 5)
    elif kind == "grass": x = .55 * _thump(n, j(76), 32) + .42 * _band(w, 1500, 6500) * (_swell(n, .018, .040) + .6 * np.roll(_swell(n, .02, .045), int(two * SR))) + .26 * _grains(rng, n, 60, 2200, 8000, .075, .040, 6)
    elif kind == "sand": x = .50 * _thump(n, j(70), 38) + .85 * _band(w, 700, 3800) * _swell(n, .030, .060) + .16 * _grains(rng, n, 40, 2500, 7000, .09, .04, 4)
    else: x = .40 * _thump(n, j(80), 40) + .55 * _band(w, 600, 2600) * _swell(n, .035, .060) * (.45 + .55 * np.abs(np.sin(2 * np.pi * j(46) * np.arange(n) / SR))) + .55 * _grains(rng, n, 130, 900, 3600, .085, .038, 7)
    if land: x = x + 1.1 * _thump(n, j(58), 70)
    return _finish(x, .55 if land else .40)


def _finish(x, peak):
    n = len(x)
    if not n: return np.zeros(0, np.float32)
    k = min(n, int(.02 * SR)); x = np.array(x, float)
    if k > 0: x[-k:] *= np.linspace(1, 0, k)
    return (x * peak / max(np.abs(x).max(), 1e-9)).astype(np.float32)


def cloth(seed): rng = np.random.default_rng([seed, 90]); n = int(SR * .34); return _finish(_band(rng.normal(0, 1, n), 500, 3600) * _swell(n, .09, .07) * (1 + .5 * np.sin(2 * np.pi * 23 * np.arange(n) / SR)), .20)


def tones(notes, peak, seconds=None, bright=.35):
    """やわらかい鐘の音の並び。notes: [(始まり 秒, 高さ Hz, 長さ 秒)]"""
    n = int(SR * (seconds or max(a + c for a, _, c in notes) + .05)); t = np.arange(n) / SR; x = np.zeros(n)
    for a, f, c in notes: q = np.maximum(t - a, 0); x += (t >= a) * np.minimum(q * 300, 1) * np.exp(-q / (c * .30)) * (np.sin(2 * np.pi * f * q) + bright * np.sin(4 * np.pi * f * q) * np.exp(-q / (c * .12)) + .4 * bright * np.sin(2 * np.pi * 5.4 * f * q) * np.exp(-q / .03))
    return _finish(x, peak)


def slide(f0, f1, seconds, peak, noise=0.):
    """高さがすべる音（ぽよん・ぶにっ）"""
    n = int(SR * seconds); t = np.arange(n) / n; f = f0 * (f1 / f0) ** t; x = np.sin(2 * np.pi * np.cumsum(f) / SR) * np.exp(-t * 4) * np.minimum(t * 60, 1); return _finish(x + noise * _band(np.random.default_rng(5).normal(0, 1, n), 300, 2500) * np.exp(-t * 7), peak)


def ring(lo, hi, seconds, seed, slow, deep):
    """継ぎ目の無い輪。周波数の側で作るので、終わりと始まりがつながる"""
    rng = np.random.default_rng([seed, 91]); n = int(SR * seconds); f = np.fft.rfftfreq(n, 1 / SR); a = (np.maximum(f, 1) / lo) ** 2 / (1 + (np.maximum(f, 1) / lo) ** 2) / (1 + (f / hi) ** 2) / np.sqrt(np.maximum(f, 20)); x = np.fft.irfft(a * np.exp(2j * np.pi * rng.random(len(f))), n); t = np.arange(n) / n; m = 1 + deep * sum(np.sin(2 * np.pi * (k * t + rng.random())) / len(slow) for k in slow); y = x * m; return (y * .25 / max(np.abs(y).max(), 1e-9)).astype(np.float32)


def read(path,*,channels=False):
    """48 kHzで読む。マイク別に測るときはチャンネルを混ぜない。"""
    import warnings
    from math import gcd
    from scipy.io import wavfile
    from scipy.signal import resample_poly
    # scipy は途中で切れた WAV でも読めた分だけ返す。未知の付加情報は引き続き許す。
    with warnings.catch_warnings():
        warnings.filterwarnings("error", r"Reached EOF prematurely|Incomplete chunk ID", wavfile.WavFileWarning)
        try:
            r,x=wavfile.read(str(path))
        except wavfile.WavFileWarning as e:
            raise ValueError("WAV ファイルが途中で切れています") from e
    if x.dtype==np.uint8: x=x.astype(float)/128.-1.
    elif x.dtype.kind=="i": x=x.astype(float)/np.iinfo(x.dtype).max
    else: x=x.astype(float)
    if x.ndim==2 and not channels: x=x.mean(1)
    if r!=SR:
        g=gcd(r,SR)
        x=resample_poly(x,SR//g,r//g,axis=0)
    return x.astype(np.float32)


def _restore_bank(baked):
    """ベイク済み Bank 辞書を厳密検証してコピー復元する（不正は ValueError）。"""
    if not isinstance(baked, dict):
        raise ValueError(f"Bank baked は dict が必要です: {type(baked).__name__}")
    ver = baked.get("version")
    if isinstance(ver, bool) or ver != 1:
        raise ValueError(f"Bank baked の version が未対応です: {ver!r}")
    required = {"design", "mix_levels", "set", "id", "own", "notes"}
    missing = required - set(baked.keys())
    if missing:
        raise ValueError(f"Bank baked に必須キーが不足しています: {sorted(missing)}")

    design = baked["design"]
    if design is not None and not isinstance(design, dict):
        raise ValueError(f"Bank baked.design は dict または None が必要です: {type(design).__name__}")
    mix_levels = baked["mix_levels"]
    if not isinstance(mix_levels, dict):
        raise ValueError(f"Bank baked.mix_levels は dict が必要です: {type(mix_levels).__name__}")
    raw_set = baked["set"]
    raw_id = baked["id"]
    if not isinstance(raw_set, dict) or not isinstance(raw_id, dict):
        raise ValueError("Bank baked.set / id は dict が必要です")
    if set(raw_set.keys()) != set(raw_id.keys()):
        raise ValueError("Bank baked の set と id のキー集合が一致しません")
    if not raw_set:
        raise ValueError("Bank baked に音源がありません")
    own = baked["own"]
    notes = baked["notes"]
    if not isinstance(own, list) or not isinstance(notes, list):
        raise ValueError("Bank baked.own / notes は list が必要です")

    out_set, out_id = {}, {}
    seen_ids = set()
    total = 0
    for k, waves in raw_set.items():
        ids = raw_id[k]
        if not isinstance(k, str) or not isinstance(waves, list) or not isinstance(ids, list):
            raise ValueError(f"Bank baked[{k!r}] の型が不正です")
        if len(waves) != len(ids):
            raise ValueError(f"Bank baked の波形数と ID 数が一致しません: {k} ({len(waves)} != {len(ids)})")
        if not waves:
            raise ValueError(f"Bank baked.set[{k}] に再生候補がありません")
        norm_waves = []
        for wi, w in enumerate(waves):
            try:
                arr_raw = np.asarray(w)
            except Exception as e:
                raise ValueError(f"Bank baked.set[{k}][{wi}] を配列化できません: {e}") from e
            if arr_raw.dtype.kind not in ("f", "i", "u"):
                raise ValueError(f"Bank baked.set[{k}][{wi}] の数値型が不正です: {arr_raw.dtype}")
            arr = np.ascontiguousarray(arr_raw, dtype=np.float32)
            if arr.ndim != 1:
                raise ValueError(f"Bank baked.set[{k}][{wi}] は 1D 配列が必要です: shape={arr.shape}")
            if not arr.size:
                raise ValueError(f"Bank baked.set[{k}][{wi}] の波形が空です")
            if not np.all(np.isfinite(arr)):
                raise ValueError(f"Bank baked.set[{k}][{wi}] に非有限値が含まれています")
            norm_waves.append(arr.copy())
        norm_ids = []
        for idx_val in ids:
            if isinstance(idx_val, bool) or not isinstance(idx_val, int) or idx_val < 0:
                raise ValueError(f"Bank baked.id[{k}] に不正な ID があります: {idx_val!r}")
            if idx_val in seen_ids:
                raise ValueError(f"Bank baked.id に重複 ID があります: {idx_val}")
            seen_ids.add(idx_val)
            norm_ids.append(idx_val)
        out_set[k] = norm_waves
        out_id[k] = norm_ids
        total += len(norm_ids)

    if seen_ids != set(range(total)):
        raise ValueError(f"Bank baked.id が 0..{total - 1} の連番ではありません")

    return deepcopy(design), dict(mix_levels), out_set, out_id, list(own), list(notes)


class Bank:
    """音の一覧と、鳴らす口。出す先が無い（試験の）ときも、いつ何が鳴ったかは heard に残る"""
    def __init__(s, folder=None, live=False, baked=None, stage=None):
        s.d = None; s.turn, s.heard, s.level, s.mute, s._loop_offsets, s.worn = {}, [], {}, False, {}, False     # どちらの作り方でも要る
        s.wearing = s.outside = None; s.made, s.plain = {}, {}                             # 服の動き・風と草木から計算した輪（ゲームだけ）
        if baked is not None:
            s.design, s.mix_levels, s.set, s.id, s.own, s.notes = _restore_bank(baked)
            s.worn = any(not np.array_equal(s.set[k][0], step("stone", 0, k == "land_stone")) for k in ("step_stone", "land_stone") if k in s.set and k not in s.own)
            s.dress(stage)
            if live:
                s.connect()
            return
        from .acoustics import load
        s.design = load(folder) if folder else None
        s.mix_levels = (s.design or {}).get("mix", {})
        s.set = {f"{a}_{g}": [step(g, i, a == "land") for i in range(4 if a == "step" else 2)] for a in ("step", "land") for g in GROUNDS}; s.set |= dict(cloth=[cloth(0), cloth(1)], wind=[ring(110, 420, 12, 1, (1, 2, 5), .5)], leaves=[ring(1800, 5200, 11, 2, (2, 3, 7, 11), .7)]); s.notes, s.own = [], []
        s.set |= dict(get=[tones([(0, a, .5), (.07, a * 1.5, .6)], .30) for a in (1047., 1175., 1319.)], hurt=[slide(420, 130, .35, .45, .5)], stomp=[slide(180, 520, .28, .42, .35)], win=[tones([(0, 784, .5), (.13, 988, .5), (.26, 1175, .5), (.39, 1568, 1.6), (.39, 1175, 1.6)], .42)], lose=[tones([(0, 523, .7), (.22, 440, .7), (.44, 349, 1.6), (.44, 262, 1.6)], .38, bright=.15)])
        if s.design and s.design["environment"]:
            from .acoustics.scene import textures
            s.set.update({n:[x] for n,x in textures(s.design["seed"]).items()})
        if folder and (Path(folder) / "climate.json").is_file():
            from .world.climate import sounds
            s.set.update({n: [x] for n, x in sounds().items()})
        for f in sorted((Path(folder) / "sounds").glob("*.wav")) if folder else ():
            n = f.stem if f.stem in s.set or f.stem == "bgm" else f.stem.rpartition("_")[0]
            if n not in s.set and n != "bgm": s.notes.append(f"sounds/{f.name}: 使わない名前です"); continue
            try: x = read(f)
            except Exception as e: s.notes.append(f"sounds/{f.name}: 読めません（{e}）"); continue
            if not len(x) or not np.isfinite(x).all():
                s.notes.append(f"sounds/{f.name}: 空または非有限値を含む波形です")
                continue
            if n not in s.own: s.set[n] = []; s.own.append(n)
            s.set[n].append(x)
        if stage is not None and getattr(stage, "base", None) is not None:       # 履いている靴の形と材質から、足音を計算する
            from .sfx.feet import takes
            for a, n in (("step", 4), ("land", 2)):
                for g in GROUNDS:
                    if f"{a}_{g}" not in s.own: s.set[f"{a}_{g}"] = takes(stage, g, a == "land", n)
            s.worn = True
        s.id, k = {}, 0
        for n, v in s.set.items(): s.id[n] = list(range(k, k + len(v))); k += len(v)
        s.dress(stage)
        if live:
            s.connect()

    def dress(s, stage):
        """ゲームの場面に、衣ずれと環境音の輪を用意する。自分の音（sounds/）・天候・川のある作品はこれまでの音のまま"""
        if stage is None or getattr(stage, "base", None) is None: return
        from .acoustics.river import spatial
        from .sfx.feet import settings
        from .sfx.outside import Outside
        from .sfx.wearing import Wearing
        q = s.design or {}
        if q.get("environment", True) and not {"wind", "leaves"} & set(s.own) and not getattr(stage, "climate", None) and not spatial(stage.world):
            place = None
            if "hearing" in q:
                from .acoustics.hearing import resolve
                place = resolve(q["hearing"])["place"]
            start = (stage.spec.get("game") or {}).get("start") or (0., 0.)
            out = Outside(stage.world, stage.spec["world"], place, start[:2], q.get("seed", 1))
            if out: s.outside = out; s.made |= {n: [x] for n, x in out.waves().items()}
        if q.get("actor", True) and not (q.get("cloth_motion") or q.get("contacts") or q.get("fabric")) and "cloth" not in s.own:
            worn = Wearing(stage, settings(stage.folder)["style"])
            if worn.names: s.wearing = worn; s.made |= {n: [x] for n, x in worn.waves().items()}
        k = sum(map(len, s.id.values()))
        for n in s.made:
            if n not in s.id: s.id[n] = [k]; k += 1
        s.plain = {n: s.set[n] for n in s.made if n in s.set}                  # 書き出す時は、計算で作り直せる輪を入れない
        s.set.update(s.made)

    def around(s, t, wind, eye, loop):
        """風と葉ずれの大きさ。計算した輪が無ければ False"""
        if s.outside is None: return False
        for n, g in s.outside.gains(t, wind, eye).items(): loop(n, g)
        return True

    def rustle(s, t, D, P, root, loop, far=1.):
        """服の動きから、衣ずれの輪の大きさを決める"""
        for n, g in s.wearing.tick(t, D, P, root): loop(n, g * far)

    def state(s) -> dict:
        """ベイク保存用の辞書を返す（Bank(..., baked=state) で再合成なし復元）。"""
        return dict(
            version=1,
            design=deepcopy(s.design),
            mix_levels=dict(s.mix_levels),
            set={k: [np.ascontiguousarray(x, np.float32) for x in s.plain.get(k, v)] for k, v in s.set.items() if k not in s.made or k in s.plain},
            id={k: list(v) for k, v in s.id.items() if k not in s.made or k in s.plain},
            own=list(s.own),
            notes=list(s.notes),
        )

    def connect(s):
        """読み込んだ音を出力へ接続する。場面移動では旧シーンの終了後に呼ぶ。"""
        if s.d is None:
            from .core.calc import Absent
            d = dll()
            try: d.ha_load
            except Absent as e:
                s.notes.append(f"音なしで続けます（{e}）")
                return
            d.ha_load.argtypes = [ctypes.c_int, ctypes.c_void_p, ctypes.c_int]; d.ha_play.argtypes = [ctypes.c_int] + [ctypes.c_float] * 3; d.ha_loop.argtypes = [ctypes.c_int, ctypes.c_float]; d.ha_volume.argtypes = [ctypes.c_float]
            if not d.ha_open():
                s.notes.append("音の出る先が見つからないので、音なしで続けます")
                return
            try:
                # 開き直すと機器側の音量は初期値に戻る。音源を登録する前に消音を戻す。
                if s.mute:
                    d.ha_volume(0.)
                if s.design and (not hasattr(d, "ha_stereo") or
                                 (s.design["space"]["tracking"] and not hasattr(d, "ha_stream"))):
                    raise RuntimeError("音響対応DLLが必要です。engine/build.cmd を実行してください")
                for name, waves in s.set.items():
                    for i, x in zip(s.id[name], waves, strict=True):
                        if not d.ha_load(i, x.ctypes.data, len(x)):
                            s.notes.append(f"音源 {name}（番号 {i}）を登録できないので、音なしで続けます")
                            return
                # 保存からの再開は attach_registered に任せる。同じ音源を開き直す場合だけ位置を戻す。
                if getattr(s, "_saved_loops", None) is None:
                    seek = getattr(d, "ha_loop_seek", None)
                    for name, gain in s.level.items():
                        if gain <= 0:
                            continue
                        # level はミックス後の値。loop() を通すと音量が二重に掛かる。
                        i, at = s.id[name][0], s._loop_offsets.get(name)
                        if at is not None and seek is not None:
                            ok = seek(i, at, ctypes.c_float(gain))
                        else:
                            ok = d.ha_loop(i, gain)
                        if not ok:
                            s.notes.append(f"ループ音 {name} を再開できないので、音なしで続けます")
                            return
                s._loop_offsets.clear()
                s.d = d
            finally:
                # 一部だけ登録された機器は接続済みにしない。次回は最初から登録できる。
                if s.d is None:
                    d.ha_close()

    def volume(s, name):
        from .acoustics import bus
        mix = getattr(s, "mix_levels", {})
        return mix.get("master", 1.) * mix.get(bus(name), 1.)

    def play(s, name, gain=1., pan=0., ratio=1., t=0.):
        gain *= s.volume(name)
        k = s.turn[name] = (s.turn.get(name, -1) + 1) % len(s.id[name]); s.heard.append((t, name, k, float(gain), float(pan), float(ratio))); del s.heard[:-2000]
        if s.d: s.d.ha_play(s.id[name][k], gain, pan, ratio)
    def loop(s, name, gain):
        gain *= s.volume(name)
        if not s.d and gain <= 0:
            s._loop_offsets.pop(name, None)
        if name in s.id and (gain > 0 or name in s.level): s.level[name] = gain; s.d and s.d.ha_loop(s.id[name][0], gain)
    def quiet(s, on): s.mute = on; s.d and s.d.ha_volume(0. if on else 1.)
    def close(s):
        try:
            if getattr(s,"audio_scheduler",None): s.audio_scheduler.close()
        finally:
            s.audio_scheduler=None
            if s.d:
                d, s.d = s.d, None
                try:
                    query = getattr(d, "ha_loop_position", None)
                    if query is not None:
                        gain = ctypes.c_float()
                        for name, level in s.level.items():
                            if level > 0:
                                at = query(s.id[name][0], ctypes.byref(gain))
                                if at >= 0:
                                    s._loop_offsets[name] = at
                finally:
                    d.ha_close()

    def mix(s, seconds):
        """heard を1本の音にする（試験・確認用）(n,2)"""
        from math import ceil, isfinite
        o = np.zeros((int(seconds * SR), 2))
        for t, n, k, g, p, r in s.heard:
            x = s.set[n][k]
            if len(x) < 2 or not all(map(isfinite, (t, g, p, r))): continue
            # SDL・XAudio2 と同じ単精度の速度。長い音も出力に重なる区間だけ補間する。
            r = float(np.float32(max(.5, min(2., r))))
            i = int(t * SR)
            a, b = max(0, i), min(len(o), i + ceil((len(x) - 1) / r))
            if a >= b: continue
            pos = np.arange(a - i, b - i) * r
            j = pos.astype(np.intp)
            y = (x[j] + (x[j + 1] - x[j]) * (pos - j)) * g
            pc = max(-1., min(1., float(p)))
            o[a:b] += y[:, None] * np.sqrt([(1 - pc) / 2, (1 + pc) / 2])
        return o
