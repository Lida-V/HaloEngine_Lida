"""VS08　足跡・水・音の再開。機器のハンドルは保存せず、次の刻みに必要な値を転送する。"""
from collections import deque
from copy import deepcopy
from dataclasses import fields
from hashlib import sha256
import json
import numpy as np


def _fields(obj, names):
    return {k: getattr(obj, k) for k in names.split() if hasattr(obj, k)}


def _restore(obj, data, names):
    for key in names.split():
        if key in data:
            setattr(obj, key, data[key])


def _array(x, shape, kind="f"):
    if (not isinstance(x, np.ndarray) or x.dtype.kind not in kind or x.ndim != len(shape)
            or any(n is not None and n != m for n, m in zip(shape, x.shape))
            or not np.isfinite(x).all()):
        raise ValueError("保存した配列の形または値が不正です")
    return x


def _water(sim):
    flow = sim.flow
    data = {f.name: getattr(flow, f.name) for f in fields(flow)}
    for k in ("rng", "spray_rng"):
        data[k] = data[k].bit_generator.state
    if flow.foam is not None:
        data["foam"] = {f.name: getattr(flow.foam, f.name) for f in fields(flow.foam)}
    return data


def _flow(sim, data):
    from .world.fluid import _Water, MAX_SPRAY
    from .world.breakers import Crest
    q = _Water(**data)
    if type(q.tick) is not int or q.tick < 0:
        raise ValueError("水面の時刻が不正です")
    # 雨が着くときに必ず加算する4項目。動く物や髪などの集計は最初の衝突で増える。
    if (not isinstance(q.counts, dict) or not {"ground", "water", "obstacle", "splash"} <= q.counts.keys()
            or any(not isinstance(k, str) or type(v) is not int or v < 0 for k, v in q.counts.items())):
        raise ValueError("雨や飛沫の集計が不正です")
    if not _number(q.added) or q.added < 0:
        raise ValueError("雨で増えた水量が不正です")
    # 保存時はsim.flow自身を検査するため、同じ配列の形との比較だけでは不足する。
    n = sim.n
    shapes = dict(h=(n, n), qx=(n, n+1), qy=(n+1, n), surface=(n, n), rain=(len(sim.flow.rain), 8))
    for k, shape in shapes.items():
        if _array(getattr(q, k), shape).dtype != getattr(sim.flow, k).dtype:
            raise ValueError("水面の精度が違います")
    if len(_array(q.spray, (None, 8))) > MAX_SPRAY or np.any(q.h < 0):
        raise ValueError("水深または飛沫の数が不正です")
    if q.moving_mask is not None:
        _array(q.moving_mask, q.h.shape, "b")
    if q.suds is not None:
        _array(q.suds, q.h.shape)
    if q.foam is not None:
        q.foam = Crest(**q.foam)
        _array(q.foam.parcels, (None, 8))
        _array(q.foam.sources, (len(q.foam.parcels),), "i")
        _array(q.foam.bubbles, (None, 5))
    for k in ("rng", "spray_rng"):
        gen = np.random.default_rng(0)
        gen.bit_generator.state = data[k]
        setattr(q, k, gen)
    return q


def _resume_water(sim, data, actor, steps):
    flow = _flow(sim, data)
    sim.actor, sim.steps = actor, steps if getattr(steps, "deformation", None) is not None else None
    sim.flow = flow
    sim._saved = {flow.tick: deepcopy(flow)}
    sim._generation += 1


def _audio_id(audio):
    # sound.json はゲーム進行の版とは独立。変更後は旧音源だけを捨てる。
    return sha256(json.dumps(audio.cfg, ensure_ascii=False, sort_keys=True,
                             default=lambda x: np.asarray(x).tolist()).encode()).hexdigest()


PROBE = "prev vel last"
SOUND = "block_start water raw_water refresh old_eye eye_time velocity"
VOICE = "cursor last_ratio last_ir tail clock priority custom simple"


def _audio(a):
    a.flush()
    events = {id(e): i for i, e in enumerate(a.cfg["events"])}
    data = dict(design=_audio_id(a), queue=[events.get(id(e), e) for e in a.queue],
                clock=_fields(a, SOUND), probes=[_fields(p, PROBE) for p, _ in a.cloth.probes],
                voices=[] if getattr(a, "ears", None) else [(v.x, v.e, _fields(v, VOICE)) for v in a.voices])
    if getattr(a, "ears", None):
        data["hearing"] = a.ears.state()
    from .acoustics.device_state import pending
    pcm = pending(a)
    if pcm is not None:
        data["unplayed"] = pcm
    if a.reverb:
        r = a.reverb
        data["reverb"] = (r.history.view(np.float32), r.overlap, r.index, r.left)
    if a.river:
        data["river"] = a.river.last
    if a.hydro:
        data["water"] = _water(a.hydro)
        data["drops"] = _fields(a.hydro.audio, "pending formed total used")
    return data


def _number(x):
    return (isinstance(x, (int, float, np.integer, np.floating))
            and not isinstance(x, bool) and np.isfinite(float(x)))


def _check_drops(drops):
    """次の着水で追記・並べ替え・消去される雨音と泡の待ち行列。"""
    if (not isinstance(drops, dict) or not isinstance(drops.get("pending"), list)
            or any(type(drops.get(k)) is not int or drops[k] < 0 for k in ("formed", "total", "used"))
            or drops["used"] > drops["total"]):
        raise ValueError("保存した雨音の予約または集計が不正です")
    for e in drops["pending"]:
        if (not isinstance(e, dict) or e.get("kind") not in ("drop", "bubble")
                or not isinstance(e.get("surface"), str) or not _number(e.get("t")) or e["t"] < 0
                or not _number(e.get("gain")) or e["gain"] < 0
                or not isinstance(e.get("pos"), list) or len(e["pos"]) != 3 or not all(map(_number, e["pos"]))):
            raise ValueError("保存した雨音の種類・時刻・強さ・位置が不正です")
        if e["kind"] == "bubble" and (not _number(e.get("hz")) or e["hz"] <= 0):
            raise ValueError("保存した泡の音の周波数が不正です")


def _check_voice(x, event, values):
    """次の音声ブロックを読み出し、直前の左右の応答とつなげられる状態か。"""
    if (not isinstance(event, dict) or not _number(event.get("t")) or event["t"] < 0
            or not isinstance(values, dict) or not len(_array(x, (None,)))
            or any(not _number(values.get(k)) or values[k] < 0 for k in ("cursor", "clock"))):
        raise ValueError("保存した発音の時刻または再生位置が不正です")
    for name in ("pos", "velocity"):
        if name in event:
            point = event[name]
            if (not isinstance(point, (list, tuple, np.ndarray)) or np.shape(point) != (3,)
                    or not all(map(_number, point))):
                raise ValueError("保存した音源の位置または速度が不正です")
    if (type(values.get("priority")) is not int or not 0 <= values["priority"] <= 9
            or type(values.get("custom")) is not bool or type(values.get("simple", False)) is not bool):
        raise ValueError("保存した発音の優先度または処理方法が不正です")
    ratio = values.get("last_ratio")
    if ratio is not None and (not _number(ratio) or not .5 <= ratio <= 2.):
        raise ValueError("保存した音の再生速度が不正です")
    _array(values.get("tail"), (None, 2))
    ir = values.get("last_ir")
    if ir is not None and not len(_array(ir, (None, 2))):
        raise ValueError("保存した音の左右の応答が空です")


def _check_audio(a, data, now):
    """次に鳴る合図と、音を聞く位置の移動を計算できるか調べる。"""
    from .acoustics import KINDS, num, vector
    from .sound import SR
    if "water" in data:
        _check_drops(data.get("drops"))
    for x, event, values in data["voices"]:
        _check_voice(x, event, values)
    if getattr(a, "ears", None):
        a.ears.check(data.get("hearing"))
    if "reverb" in data:
        history, overlap, index, left = data["reverb"]
        r = a.reverb
        if r is None:
            raise ValueError("保存した残響を使えません")
        count = len(r.filters)
        if (type(index) is not int or not 0 <= index < count
                or type(left) is not int or not 0 <= left <= count):
            raise ValueError("残響の位置が不正です")
        # Late.process は連続した範囲を読めるよう、同じ履歴を前半と後半に書く。
        _array(history, (2*count, 2*(r.n+1)))
        _array(overlap, (r.n, 2))
        if not np.array_equal(history[:count], history[count:]):
            raise ValueError("残響の履歴の前半と後半が一致しません")
    queue, clock = data.get("queue"), data.get("clock")
    if not isinstance(queue, list) or not isinstance(clock, dict):
        raise ValueError("保存した音の予約または時計が不正です")
    for e in queue:
        if type(e) is int and 0 <= e < len(a.cfg["events"]):
            continue
        # sound.json にある音は番号、プレイ中の合図からの追加分は設定そのもの。
        if (not isinstance(e, dict) or not isinstance(e.get("kind"), str) or e["kind"] not in KINDS
                or not _number(e.get("t")) or e["t"] < 0):
            raise ValueError("保存した音の予約が不正です")
        if (e["kind"] == "clip" or "clip" in e) and (not isinstance(e.get("clip"), str)
                                                     or e["clip"] not in a.cfg.get("clips", {})):
            raise ValueError("保存した音の素材が不正です")
        if type(e.get("priority", 1)) is not int or not 0 <= e.get("priority", 1) <= 9:
            raise ValueError("保存した音の優先度が不正です")
        num(e.get("gain", 1), "保存した音の強さ")
        for key in ("pos", "velocity", "local", "axis"):
            if key in e:
                vector(e[key], "保存した音の" + key)
    block = clock.get("block_start")
    if type(block) is not int or not 0 <= block <= round(now * SR):
        raise ValueError("保存した音の再生位置が不正です")
    if any(not _number(clock[k]) for k in ("water", "raw_water", "refresh") if k in clock):
        raise ValueError("保存した水音の強さまたは更新時刻が不正です")
    if clock.get("old_eye") is not None:
        _array(clock["old_eye"], (3,))
        _array(clock.get("velocity"), (3,))
        if not _number(clock.get("eye_time")) or not 0 <= clock["eye_time"] <= now + 1e-8:
            raise ValueError("音を聞く位置の更新時刻が不正です")


def _resume_audio(g, data):
    a = g.audio
    now = g.time-a.start
    if data is None or data["design"] != _audio_id(a):
        from .sound import SR
        a.queue = deque(e for e in a.queue if e["t"] > now)
        a.block_start = max(0, round(now*SR))
    else:
        _check_audio(a, data, now)
        a.queue = deque(a.cfg["events"][e] if type(e) is int else e for e in data["queue"])
        _restore(a, data["clock"], SOUND)
        if not a.block_start and getattr(getattr(a, "bank", None), "d", None):
            from .sound import SR
            a.block_start = max(0, round(now*SR))
        for (probe, _), values in zip(a.cloth.probes, data["probes"], strict=True):
            _restore(probe, values, PROBE)
        for x, event, values in data["voices"]:
            voice = a.voice_type(x, event, a.space)
            _restore(voice, values, VOICE)
            voice.cursor = float(voice.cursor)
            a.voices.append(voice)
        if getattr(a, "ears", None):
            a.voices = a.ears.restore(data["hearing"])
        if "reverb" in data:
            r = a.reverb
            h, overlap, i, left = data["reverb"]
            r.history.view(np.float32)[:] = h
            r.overlap[:] = overlap
            r.index, r.left = i, left
        if "river" in data:
            a.river.last[:] = _array(data["river"], a.river.last.shape)
        if "water" in data:
            _resume_water(a.hydro, data["water"], g._rain_actor, g.footsteps)
            _restore(a.hydro.audio, data["drops"], "pending formed total used")
        if "unplayed" in data:
            from .acoustics.device_state import restore
            restore(a, data["unplayed"])
    if a.capture:
        a.capture.until(now)  # 保存前の打音を再発音しない


def _body_history(fast, data=None):
    import ctypes as ct
    lib = fast.lib
    fn = getattr(lib, "body_history", None)
    if fn is None:
        raise ValueError("接触の保存には engine/build_contact.cmd でDLLを更新してください")
    fn.argtypes = [ct.c_void_p, ct.c_void_p, ct.c_int, ct.c_int, ct.c_int]
    ns, nj = fast.batch.ns, fast.batch.nj
    shape = (ns+2*nj, 3)
    points = (np.empty(shape) if data is None else
              np.ascontiguousarray(_array(data, shape), np.float64))
    if fn(fast.h, points.ctypes.data, ns, nj, int(data is not None)) != 1:
        raise ValueError("接触計算の前回の姿勢が不正です")
    return points


def _cloth_history(fabric, data=None):
    import ctypes as ct
    mesh, nb = fabric.mesh, len(fabric.heads)
    fn = mesh.lib.cloth_history
    fn.argtypes = [ct.c_void_p, ct.c_void_p, ct.c_int, ct.c_void_p, ct.c_int, ct.c_int]
    if data is None:
        ids, pose = np.zeros(6+4*512*2, np.int32), np.empty(4+12*nb)
    else:
        ids, pose = data
        if (len(_array(ids, (None,), "i")) > 6+4*512*2 or ids.dtype != np.int32
                or _array(pose, (4+12*nb,)).dtype != np.float64):
            raise ValueError("布の探索記録が不正です")
        ids, pose = np.ascontiguousarray(ids), np.ascontiguousarray(pose)
    n = fn(mesh.h, ids.ctypes.data, len(ids), pose.ctypes.data, nb, int(data is not None))
    if not n:
        raise ValueError("布の探索位置が不正です")
    return ids[:n], pose


def _contact(guard):
    data = dict(angle=guard.angle, weights=guard.belt.weights, stats=guard.stats, prev=guard.prev)
    if guard.fast and guard.prev is not None:
        data["points"] = _body_history(guard.fast)
    f = guard.fabric
    if f:
        data["fabric"] = dict(history=_cloth_history(f), modes=f.modes[:len(f.mode_keys)],
                              keys=f.mode_keys, values=f.values, elapsed=f.elapsed, defer=f.defer)
    return data


def _resume_contact(guard, data):
    guard.reset()
    if data is None:
        return
    guard.angle[:] = _array(data["angle"], guard.angle.shape)
    guard.prev = data["prev"]
    if guard.fast and guard.prev is not None:
        _body_history(guard.fast, data["points"])
    guard.stats.update(data["stats"])
    f = guard.fabric
    if f:
        from hashlib import blake2b
        q = data["fabric"]
        count = len(q["keys"])
        modes = _array(q["modes"], (count, *f.modes.shape[1:]))
        if count > f.capacity or count != len(q["values"]) or modes.dtype != f.modes.dtype:
            raise ValueError("布の補正形の数または型が違います")
        _cloth_history(f, q["history"])
        shapes = [mode*f.mode_scale for mode in modes]
        keys = ["Pose.IPC.Fabric."+blake2b(x, digest_size=10).hexdigest() for x in shapes]
        if not all(np.isfinite(q["values"])) or q["elapsed"] < 0 or q["defer"] < 0:
            raise ValueError("布の補正値が不正です")
        if keys != q["keys"]:
            raise ValueError("布の補正形が一致しません")
        for key in set(f.mode_keys)-set(keys):
            f.weights.pop(key, None)
            for part in f.mesh.parts:
                part.keys.pop(key, None)
        for key, shape in zip(keys, shapes):
            if key not in f.mode_keys:
                f.register(key, shape)
        f.modes[:count] = modes
        f.mode_keys, f.values, f.elapsed, f.defer = keys, q["values"], q["elapsed"], q["defer"]
    if guard.belt.weights.keys() != data["weights"].keys():
        raise ValueError("接触補正の対象が違います")
    guard.belt.weights.update(data["weights"])


def _acts(g):
    """素材の動き（play.actions.json）のある作品だけが持つ"""
    return getattr(getattr(g, "clips", None), "acts", None)


def snapshot(g):
    data = {}
    if _acts(g) and _acts(g).busy:
        data["act"] = _acts(g).pack()
    if g.ipc_guard:
        data["contact"] = _contact(g.ipc_guard)
    if g.footsteps is not None:
        data["prints"] = _fields(g.footsteps, "times marks raised")
    if getattr(g, "trail", None) is not None:
        data["trail"] = _fields(g.trail, "times marks raised begun")
    sim = getattr(g.st.world, "fluid", None)
    if sim is not None:
        if sim.resident:
            from .world import resident
            data["resident"] = resident.snapshot(g.st.R, sim, g.time)
        else:
            data["water"] = _water(sim)
        actor = getattr(g, "_rain_actor", None)
        if actor is not None and actor.current is not None:
            data["actor"] = (actor.tick, actor.previous, actor.current, actor.prior.points, actor.latest.points)
    if g.audio:
        data["sound"] = _audio(g.audio)
        data["listener"] = _fields(g, "cam_eye cam_right")
    bank = getattr(g, "bank", None)
    if bank is not None:
        from .acoustics.device_state import loops, mono
        voices = mono(bank)
        if voices:
            data["mono"] = voices
        state = loops(bank)
        if state:
            data["loops"] = state
        if getattr(bank, "wearing", None):
            data["wearing"] = bank.wearing.state()
    return data


def check_snapshot(g, data):
    _check_footprints(g, data, g.time)
    if "water" in data:
        _flow(g.st.world.fluid, data["water"])
    if g.audio:
        _check_audio(g.audio, data["sound"], g.time - g.audio.start)
        if "water" in data["sound"]:
            _flow(g.audio.hydro, data["sound"]["water"])
        for point in data["listener"].values():
            _array(point, (3,))


def _check_footprints(g, data, now):
    """次の着地で追記する時刻・足跡と、左右を個別に書き換える離地状態を調べる。"""
    from .world import footsteps
    if not isinstance(data, dict):
        raise ValueError("保存した効果の一覧が不正です")

    def check(key, label, limit, size_at):
        row = data.get(key)
        if row is None:  # 足跡のない旧形式
            return
        if not isinstance(row, dict):
            raise ValueError(f"保存した{label}が不正です")
        times, marks, raised = (row.get(k) for k in ("times", "marks", "raised"))
        if (not all(isinstance(v, list) for v in (times, marks, raised))
                or len(times) != len(marks) or len(times) > limit
                or len(raised) != 2 or not all(isinstance(b, (bool, np.bool_)) for b in raised)
                or any(not _number(t) or not 0 <= t <= now + 1e-8 for t in times)
                or times != sorted(times)
                or any(not isinstance(m, (tuple, list, np.ndarray)) or np.ndim(m) != 1 or len(m) != 6
                       or not all(_number(x) for x in m) or min(m[size_at:size_at+2]) <= 0 for m in marks)
                or (key == "trail" and (type(row.get("begun")) is not bool or (marks and not row["begun"])))):
            raise ValueError(f"保存した{label}が不正です")

    if g.footsteps is not None:
        check("prints", "足跡", footsteps.LIMIT, 3)
    if getattr(g, "trail", None) is not None:
        check("trail", "雪の足跡", g.trail.KEEP, 4)


def resume(g, data):
    _check_footprints(g, data, g.time)
    act = data.get("act")
    if act is not None and not _acts(g):
        raise ValueError("保存した動きが、今の作品にありません")
    if _acts(g):
        _acts(g).back(_acts(g).check(act))
    if g.ipc_guard:
        _resume_contact(g.ipc_guard, data.get("contact"))
    steps = g.footsteps
    if steps is not None:
        record = data.get("prints")
        if record is None:
            steps.clear()
        else:
            _restore(steps, record, "times marks raised")
            if steps.deformation is not None:
                steps.deformation.update(steps.at(g.time))
    if getattr(g, "trail", None) is not None:               # 積もった雪の足跡（R25）
        g.trail.clear()
        record = data.get("trail")
        if record is not None:
            _restore(g.trail, record, "times marks raised begun")
    sim = getattr(g.st.world, "fluid", None)
    actor = None
    if sim is not None:
        if ("resident" if sim.resident else "water") in data:
            if "actor" in data:
                from .world.rain_contact import Live, Surface
                actor = Live(g.st)
                tick, prev, cur, prior, latest = data["actor"]
                actor.tick = tick
                actor.previous = _array(prev, actor.ends.shape)
                actor.current = _array(cur, actor.ends.shape)
                n = actor.garment.skin.shape[0] if len(actor.garment.codes) else 0
                actor.prior = Surface(actor.garment, _array(prior, (n, 3)))
                actor.latest = Surface(actor.garment, _array(latest, prior.shape))
            if sim.resident:
                from .world import resident
                sim.actor = actor
                sim.steps = steps if getattr(steps, "deformation", None) is not None else None
                resident.resume(g.st.R, sim, g.time, data["resident"])
            else:
                _resume_water(sim, data["water"], actor, steps)
        else:
            sim.actor = None
            sim._reset()
    g._rain_actor = actor
    if g.audio:
        # 描画した後に巻き戻すと、未来の視点を耳の位置に流用してしまう。
        for k in ("cam_eye", "cam_right"):
            if k in data.get("listener", {}):
                setattr(g, k, _array(data["listener"][k], (3,)))
            elif hasattr(g, k):
                delattr(g, k)
        _resume_audio(g, data.get("sound"))
    bank = getattr(g, "bank", None)
    if bank is not None:
        from .acoustics.device_state import restore_loops, restore_mono
        unchanged = not g.audio or data.get("sound", {}).get("design") == _audio_id(g.audio)
        restore_loops(bank, data.get("loops", {}) if unchanged else {})
        restore_mono(bank, data.get("mono", []) if unchanged else [])
        worn = getattr(bank, "wearing", None)
        if worn:
            worn.reset()                                    # 服を替えた後や旧形式の保存では、静かな所から始める
            if unchanged and "wearing" in data and len(data["wearing"]["a"]) == len(worn.names):
                worn.restore(data["wearing"])
