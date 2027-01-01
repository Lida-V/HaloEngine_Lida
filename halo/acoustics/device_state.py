"""VS08　XAudio2・SDLの未再生標本と登録音の再生位置を保存・復元する。"""
import ctypes as ct
import numpy as np

CAPACITY = 24*4800


def _call(fn, pcm):
    fn.argtypes = [ct.c_void_p, ct.c_int]
    fn.restype = ct.c_int
    return fn(pcm.ctypes.data, len(pcm))


def pending(audio):
    saved = getattr(audio, "unplayed", None)
    if saved is not None:
        return saved
    device = getattr(getattr(audio, "bank", None), "d", None)
    fn = getattr(device, "ha_stream_pending", None)
    if fn is None:
        return None
    pcm = np.empty((CAPACITY, 2), np.float32)
    n = _call(fn, pcm)
    if not 0 <= n <= CAPACITY:
        raise RuntimeError("音声機器の未再生区間を取得できません")
    shots = []
    shot = getattr(device, "ha_shot_pending", None)
    if shot is not None:
        shot.argtypes = [ct.c_int, ct.c_void_p, ct.c_int]
        shot.restype = ct.c_int
        for slot in range(32):
            size = shot(slot, None, 0)
            if not 0 <= size <= 48000*180:
                raise RuntimeError("効果音の再生位置を取得できません")
            if size:
                wave = np.empty((size, 2), np.float32)
                left = shot(slot, wave.ctypes.data, size)
                if not 0 <= left <= size:
                    raise RuntimeError("効果音の転送に失敗しました")
                if left:
                    shots.append(wave[:left])
    if n or shots:
        return dict(stream=pcm[:n].copy(), shots=shots)
    return None


def restore(audio, saved):
    if not isinstance(saved, dict) or not isinstance(saved.get("shots"), list) or len(saved["shots"]) > 32:
        raise ValueError("音声機器の保存形式が不正です")
    stream, shots = saved["stream"], saved["shots"]
    for i, pcm in enumerate([stream, *shots]):
        if (not isinstance(pcm, np.ndarray) or pcm.dtype != np.float32 or pcm.ndim != 2
                or len(pcm) > (48000*180 if i else CAPACITY) or (i and not len(pcm))
                or pcm.shape[1] != 2 or not np.isfinite(pcm).all()):
            raise ValueError("音声機器の保存標本が不正です")
    device = audio.bank.d
    if not device:
        # --resume や場面移動では後から音声機器を開く。
        audio.unplayed = saved
        return
    fn = getattr(device, "ha_stream_restore", None)
    if fn is None or not hasattr(device, "ha_shots_reset"):
        raise RuntimeError("未再生区間の復元にはXAudio2対応の新しい描画DLLが必要です")
    device.ha_shots_reset()
    if not _call(fn, np.ascontiguousarray(stream)):
        raise RuntimeError("保存した未再生区間を音声機器へ戻せません")
    for wave in shots:
        if not _call(device.ha_stereo, np.ascontiguousarray(wave)):
            raise RuntimeError("効果音を音声機器へ戻せません")
    audio.unplayed = None


class _Mono(ct.Structure):
    _fields_ = [("id", ct.c_int), ("gain", ct.c_float), ("pan", ct.c_float),
                ("ratio", ct.c_float), ("at", ct.c_double)]


def _call_mono(fn, rows, count):
    fn.argtypes = [ct.POINTER(_Mono), ct.c_int]
    fn.restype = ct.c_int
    return fn(rows, count)


def mono(bank):
    """同じ音を複数重ねたときも、声ごとの再生位置・音量・定位・速度を保つ。"""
    from hashlib import sha256
    saved = getattr(bank, "_saved_mono", None)
    if saved is not None:
        return saved
    query = getattr(getattr(bank, "d", None), "ha_mono_pending", None)
    if query is None:
        return []
    rows = (_Mono*24)()
    count = _call_mono(query, rows, len(rows))
    if not 0 <= count <= len(rows):
        raise RuntimeError("単発音の再生位置を取得できません")
    if not count:
        return []
    names = {v: (k, i) for k, ids in bank.id.items() for i, v in enumerate(ids)}
    result = []
    for row in rows[:count]:
        name, i = names[row.id]
        result.append((name, i, sha256(bank.set[name][i]).hexdigest(),
                       row.at, row.gain, row.pan, row.ratio))
    return result


def restore_mono(bank, saved):
    from hashlib import sha256
    if not isinstance(saved, list) or len(saved) > 24:
        raise ValueError("単発音の保存形式が不正です")
    valid = []
    rows = (_Mono*24)()
    for item in saved:
        if not isinstance(item, (tuple, list)) or len(item) != 7:
            raise ValueError("単発音の保存形式が不正です")
        name, i, digest, at, gain, pan, ratio = item
        if (not isinstance(name, str) or type(i) is not int or i < 0 or not isinstance(digest, str)
                or any(type(f) not in (int, float) for f in (at, gain, pan, ratio))
                or not 0 <= gain <= 16777216 or not -1 <= pan <= 1 or not .5 <= ratio <= 2):
            raise ValueError("単発音の保存値が不正です")
        if (name not in bank.id or i >= len(bank.id[name])
                or sha256(bank.set[name][i]).hexdigest() != digest):
            continue
        if not 0 <= at < len(bank.set[name][i]):
            raise ValueError("単発音の再生位置が不正です")
        rows[len(valid)] = _Mono(bank.id[name][i], gain, pan, ratio, at)
        valid.append(tuple(item))
    if not getattr(bank, "d", None):
        bank._saved_mono = valid or None
        return
    send = getattr(bank.d, "ha_mono_restore", None)
    if send is None:
        if valid:
            raise RuntimeError("単発音の復元には音声ライブラリの更新が必要です")
        return
    if not _call_mono(send, rows, len(valid)):
        raise RuntimeError("単発音を音声機器へ戻せません")
    bank._saved_mono = None


def attach_registered(bank):
    restore_loops(bank, getattr(bank, "_saved_loops", None))
    if getattr(bank, "_saved_mono", None) is not None:
        restore_mono(bank, bank._saved_mono)


def loops(bank):
    """機器の番号は接続ごとに異なるので音源名と波形の一致を確かめる。"""
    from hashlib import sha256
    saved = getattr(bank, "_saved_loops", None)
    if saved is not None:
        return saved
    query = getattr(getattr(bank, "d", None), "ha_loop_position", None)
    if query is None:
        return None
    query.argtypes = [ct.c_int, ct.POINTER(ct.c_float)]
    query.restype = ct.c_int
    result = {}
    for name in bank.level:
        gain = ct.c_float()
        offset = query(bank.id[name][0], ct.byref(gain))
        if offset >= 0:
            result[name] = (offset, gain.value, sha256(bank.set[name][0]).hexdigest())
    return result


def restore_loops(bank, saved):
    from hashlib import sha256
    if saved is None:
        return
    if not isinstance(saved, dict):
        raise ValueError("ループ音の保存形式が不正です")
    valid = {}
    for name, (offset, gain, digest) in saved.items():
        if name not in bank.id or sha256(bank.set[name][0]).hexdigest() != digest:
            continue  # 音を差し替えた場合は次の指示で先頭から鳴らす。
        if (type(offset) is not int or not 0 <= offset < len(bank.set[name][0])
                or type(gain) not in (int, float) or not 0 <= gain <= 16777216):
            raise ValueError("ループ音の保存位置または音量が不正です")
        valid[name] = (offset, gain, digest)
    if not getattr(bank, "d", None):
        bank._saved_loops = valid or None
        return
    seek = getattr(bank.d, "ha_loop_seek", None)
    if seek is None:
        return
    seek.argtypes = [ct.c_int, ct.c_int, ct.c_float]
    seek.restype = ct.c_int
    bank.d.ha_loops_reset()
    bank.level.clear()
    for name, (offset, gain, _) in valid.items():
        if not seek(bank.id[name][0], offset, gain):
            raise RuntimeError("ループ音を再開できません")
        bank.level[name] = gain
    bank._saved_loops = None
