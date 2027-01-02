"""VS11　操作画面の固定刻みをTCPへ送る。描画用の状態は操作スレッドだけで更新する。"""
import asyncio
import ctypes as ct
from collections import deque
from copy import copy, deepcopy
import math
import threading
import time

import numpy as np

from .control.network import Client
from .control.peer_motion import History, cloth_delta, cloth_id, decode, pack, rig_id
from .core.geom import Material, Part, lin
from .core.render import MAX_BONES
from .modeling.weights import output_skin


def palette(base, rig, count, *, capacity=None, aliases=None):
    """GPUの骨枠を多数の頂点に影響する骨から配る。残りは同じ4本の重みでCPU変形。"""
    if capacity is None:
        capacity = (MAX_BONES-len(rig.names))//count
    if capacity < 0:
        raise ValueError("操作する人物の骨数が描画上限を超えています")
    influence = np.zeros(len(rig.names), dtype=np.int64)
    skins = []
    for part in base.parts.values():
        if not part.W:
            continue
        joints, weights = output_skin(part, rig.i)
        if aliases is not None:
            joints = aliases[joints]
        influence += np.bincount(joints[weights > 0], minlength=len(influence))
        skins.append((part, joints, weights))
    keep = np.argsort(-influence, kind="stable")[:capacity]
    index = np.full(len(influence), -1, dtype=np.int32)
    index[keep] = np.arange(len(keep))
    return keep, index, skins


def upload_ranges(rows, gap=1024, limit=4):
    """昇順の頂点番号から、広い空白を除いた半開区間を登録時に作る。"""
    if not len(rows):
        return ()
    spaces = np.diff(rows)
    cuts = np.flatnonzero(spaces > gap)
    if len(cuts) >= limit:
        cuts = np.sort(cuts[np.argsort(-spaces[cuts],kind="stable")[:limit-1]])
    return tuple((int(a[0]),int(a[-1])+1) for a in np.split(rows,cuts+1))


class ExtraBones:
    """枠外の骨が動かす頂点だけ、表情補正後の座標と2種類の法線を変換。"""
    def __init__(self, renderer, name, rows, joints, weights):
        self.mesh, self.vertices = renderer.mesh[name]
        if (joints.shape != (len(self.vertices),4) or weights.shape != joints.shape
                or not self.vertices.flags.c_contiguous):
            raise ValueError("参加者の頂点と骨の配列が一致しません")
        self.rows = np.ascontiguousarray(rows, np.int32)
        self.ranges = upload_ranges(self.rows)
        self.joints = np.ascontiguousarray(joints[rows], np.int32)
        w = weights[rows]
        self.weights = np.ascontiguousarray(w / w.sum(axis=1, keepdims=True), np.float64)
        self.local = self.vertices[rows]
        self.native = getattr(renderer.d, "hp_peer_skin", None)
        if self.native:
            self.native.argtypes = [ct.c_int]*3+[ct.c_void_p]*6
            self.native.restype = ct.c_int
            self._inputs = self.rows.ctypes.data, self.joints.ctypes.data, self.weights.ctypes.data

    def _apply(self, matrices=None):
        m = None if matrices is None else np.ascontiguousarray(matrices, np.float32)
        if m is not None and m.shape[1:] != (3,4):
            raise ValueError("参加者の骨行列の形が違います")
        if not self.native(len(self.rows), len(self.vertices), 0 if m is None else len(m), *self._inputs,
                           None if m is None else m.ctypes.data, self.vertices.ctypes.data, self.local.ctypes.data):
            raise ValueError("参加者の骨または頂点番号が範囲外です")

    def reset(self):
        # 部分更新する表情処理に前のコマの世界座標を渡さない。
        if self.native:
            self._apply()
        else:
            self.vertices[self.rows] = self.local

    def upload(self, renderer, matrices):
        a, rows = self.vertices, self.rows
        if self.native:
            self._apply(matrices)
        else:
            self.local = a[rows]
            m = np.einsum("ij,ijkm->ikm", self.weights, matrices[self.joints])
            for name in ("p", "n", "sn"):
                value = np.einsum("ijk,ik->ij", m[:,:,:3], self.local[name])
                if name == "p":
                    value += m[:,:,3]
                else:
                    value /= np.maximum(np.linalg.norm(value, axis=1, keepdims=True), 1e-12)
                a[name][rows] = value
        for lo,hi in self.ranges:
            renderer._upload(self.mesh,a,None,lo,hi)


class Avatar:
    def __init__(self, g, slot, color, pos, keep, index, skins, *, bone_slots=None):
        st = g.st
        self.keep = keep
        self.parts = []
        self.history = History()
        self.rig = rig_id(st.rig)
        self.shown = np.array(pos, float)
        self.shown_pose = None
        self.last_motion = -100
        self.draw_time = g.time
        self.pos = np.array(pos, float)
        self.yaw = 0.
        self.clips = copy(g.clips)
        self.clips.reset_phase()
        self.clips.air = None
        self.pose = self.clips.step(0., 0.)
        self.falling = False
        prefix = f"peer.{slot}."
        offset = len(st.rig.names)+slot*len(keep)
        self.extra = []
        self.fabric = getattr(g.ipc_guard, "fabric", None)
        self.layout = cloth_id(self.fabric)
        self.layers = []
        maps = {} if self.layout is None else {
            p.name: mapping[1] for p,mapping in zip(self.fabric.mesh.parts,self.fabric.mesh.mapping)}
        for part, joints, weights in skins:
            other = copy(part)
            other.name = prefix+part.name
            compact = index[joints]
            rows = np.flatnonzero(np.any((compact < 0) & (weights > 0), axis=1))
            gpu = np.where(weights > 0, offset+compact, 0)
            if bone_slots is not None and len(bone_slots):
                gpu=np.where(weights>0,bone_slots[compact],0)
            w = weights.copy()
            # 両方ゼロにするとシェーダーは骨変形も草木の風も適用しない。
            gpu[rows] = 0
            w[rows] = 0
            other.fitted_skin = (gpu, w)
            st.R.add(other, st.rig.i)
            if len(rows):
                self.extra.append(ExtraBones(st.R, other.name, rows, joints, weights))
            if part.name in maps:
                self.layers.append((other,maps[part.name]))
            else:
                self.parts.append(other)
        # 頭上に各参加者の色の目印。位置と姿勢は参加者ごとに独立。
        v = np.array([[0,0,.075],[0,0,-.09],[.065,0,0],[0,.065,0],[-.065,0,0],[0,-.065,0]])
        t = [(0, i+2, (i+1)%4+2) for i in range(4)]
        t += [(1, k, j) for _, j, k in t]
        mat = Material(prefix+"color", tuple(lin(color)), "flat", emit=.6, shadow=False)
        self.marker = Part(prefix+"marker", v, np.array(t), [mat])

    def advance(self, dt, pos, falling):
        delta = np.asarray(pos)-self.pos
        speed = float(np.linalg.norm(delta))/dt
        if speed > .005:
            self.yaw = math.atan2(delta[0], -delta[1])
        if falling and not self.falling and self.clips.air is None:
            self.clips.air = self.clips.off + .2*(1-self.clips.off)
        self.falling = falling
        self.pose = self.clips.step(dt, speed)
        self.pos[:] = pos

    def matrices(self, g):
        st = g.st
        sample = self.history.sample(g.time-self.draw_time)
        self.draw_time = g.time
        self.shown, self.shown_pose = sample if sample is not None else (self.pos, None)
        pose = self.shown_pose
        yaw = self.yaw if pose is None else pose.yaw
        c, s = math.cos(yaw), math.sin(yaw)
        root = np.eye(4)
        root[:2, :2] = [[c, -s], [s, c]]
        root[:3, 3] = [*self.shown, st.height(*self.shown) if pose is None else pose.height]
        if np.linalg.norm(self.shown-g.pos) < .32:
            root[2, 3] -= 500.  # 共通の出現位置で自分と重ねない
        d, p = self.pose if pose is None else pose.matrices()
        weights = {k: float(np.ravel(v)[0]) for k,v in st.base.drive(d[:, None]).items()}
        if pose is not None:
            for name, value in pose.face.items():
                weights[name] = weights.get(name, 0.) + value
        if getattr(g, "cam_eye", None) is not None:      # 顔の補正は、見ている側のカメラで決める
            weights = g.seen_face(d[:, None], p[:, None], root @ st.root, g.cam_eye, weights)
        for extra in self.extra:
            extra.reset()
        st.R.apply_shapes(self.parts, weights)
        if self.layers:
            field = None
            if pose and pose.cloth and pose.cloth[0] == self.layout:
                if pose.cloth[1].shape == self.fabric.mesh.rest.shape:
                    field = pose.cloth[1]
            for part, indices in self.layers:
                points = part.V.copy()
                for name, value in weights.items():
                    if name in part.keys and abs(value)>1e-4:
                        points += value*part.keys[name]
                if field is not None:
                    points += field[indices]
                st.R.add(part, V=points)
        matrices = st.rig.matrices(d[:, None], p[:, None], 0, root @ st.root)
        for extra in self.extra:
            extra.upload(st.R, matrices)
        head = matrices[st.rig.i["Head"]]
        at = head[:, :3] @ st.base.landmarks["head_center"] + head[:, 3]
        st.R.add(self.marker, V=self.marker.V+at+[0, 0, .36])
        return matrices[self.keep]


class Session:
    """描画は応答を待たない。未確定の操作は最大24刻みまでに抑える。"""
    def __init__(self, g, peer, peers, host="127.0.0.1", port=47261, timeout=60):
        if not g.rules:
            raise ValueError("複数人の3D操作にはゲームの設定が必要です")
        self.client = Client(peer, g.raw["game"], peers, timeout=timeout, project=g.home)
        self.others = [p for p in self.client.peers if p != peer]
        self.serial = asyncio.Lock()
        self.loop = asyncio.new_event_loop()
        self.worker = threading.Thread(target=self.loop.run_forever, name="Halo TCP", daemon=True)
        self.queue = deque()
        self.inputs = []
        self.effects = []
        self.endpoint = host, port
        self.failure = None
        self.retry_at = self.failures = 0
        self.rejoining = self.leaving = None
        self.avatars = {}
        self.tick = self.sent = self.generation = 0
        self.worker.start()
        try:
            initial = asyncio.run_coroutine_threadsafe(self._join(host, port), self.loop)
            self._switch(g, initial.result(timeout*3+1))
            g.network = self
        except BaseException:
            self.close()
            raise

    def _switch(self, g, view):
        """新しい場面が作れない端末だけ離脱。最後に成功した場面を表示し続ける。"""
        previous = g.st
        try:
            self._install(g, *view)
        except (OSError, ValueError, RuntimeError, KeyError, MemoryError) as exc:
            if not view[3] or g.st is not previous:
                raise
            self._pause(exc)
            if not hasattr(g, "D"):
                d, p = g.clips.step(0., 0.)
                g.D, g.P = d[:, None], p[:, None]
            return False
        self.failure = None
        self.failures = 0
        return True

    async def _leave(self):
        async with self.serial:
            await self.client.close()

    def _pause(self, exc):
        self.failure = str(exc) or type(exc).__name__
        self.failures += 1
        self.retry_at = time.monotonic() + (1. if self.failures == 1 else 4.)
        self.inputs.clear()
        self.effects.clear()
        self.queue.clear()
        self.leaving = asyncio.run_coroutine_threadsafe(self._leave(), self.loop)
        print(f"複数人の場面移動を保留　{self.failure}（Rで再参加）", flush=True)

    def _recover(self, g, retry):
        if self.leaving is not None:
            if not self.leaving.done():
                return False
            self.leaving.result()
            self.leaving = None
        if self.rejoining is None:
            if not retry and (self.failures >= 3 or time.monotonic() < self.retry_at):
                return False
            self.rejoining = asyncio.run_coroutine_threadsafe(self._join(*self.endpoint), self.loop)
        if not self.rejoining.done():
            return False
        future, self.rejoining = self.rejoining, None
        try:
            view = future.result()
            if view[3] == 0:
                raise ValueError("ホストが開始場面に戻ったため、作品を開き直してください")
        except (ValueError, OSError, asyncio.IncompleteReadError) as exc:
            self._pause(exc)
            return False
        return self._switch(g, view)

    def _install(self, g, tick, rules, positions, generation, path):
        from .game import Cast
        from . import play_portal
        local = positions[self.client.peer]
        new = g
        if generation:
            new = play_portal.prepare(g, dict(target=path, spawn=local))
        try:
            if generation:
                stages = self.client.stages
                if new.raw != stages.manifest[stages.index][0]:
                    raise ValueError("移動先の設定が開始時と違います")
            keep, index, skins = palette(new.st.base, new.st.rig, len(self.others))
            new.rules, new.quest = rules, None
            new.cast = Cast(rules, new.st)
            new.pos[:] = local
            if new.rider:
                new.rider.reset(new.pos, new.time)
            colors = ("#27dafe", "#ff874e", "#ab83ff", "#aaf643")
            avatars = {p: Avatar(new, j, colors[self.client.peers.index(p)], positions[p], keep, index, skins)
                       for j, p in enumerate(self.others)}
            if new is not g:
                new.weights, new.face = {}, None
                d, p = new.clips.step(0., 0.)
                new.D, new.P = d[:, None], p[:, None]
                play_portal.enter(g, new)
        except Exception:
            if new is not g:
                new.bank.close()
                g.st.R._bind()
            raise
        self.avatars = avatars
        self.generation = generation
        self.rig = rig_id(g.st.rig)
        self.fabric = getattr(g.ipc_guard, "fabric", None)
        self.layout = cloth_id(self.fabric)
        if self.fabric is not None and self.layout is None:
            print("複数人の布の点数が同期範囲外です。骨と固定の補正だけを送ります", flush=True)
        self.tick = self.sent = tick
        self.effects.clear()
        self.inputs.clear()

    def _view(self):
        sim = self.client.node.sim
        path = self.client.stages.path if self.client.stages else None
        return sim.tick, deepcopy(sim.rules), dict(sim.peer_pos), sim.events.scene_gen, path

    async def _join(self, host, port):
        await self.client.connect(host, port)
        return self._view()

    async def _send(self, inputs, generation, motion):
        async with self.serial:
            if generation != self.client.node.sim.events.scene_gen:
                return None
            batches = await self.client.steps(inputs, motion=motion)
            return self._view(), self.client.frames, [e for batch in batches for e in batch]

    def submit(self, g):
        if self.inputs:
            # 衝突・足裏・揺れの補正後の姿勢を、描画区間の最後の入力に載せる。
            face = g.actor_weights()
            cloth = cloth_delta(self.fabric, self.layout, face)
            motion = pack(self.rig, math.radians(g.yaw), g.actor_transform()[2,3],
                          g.D[:,0], g.P[:,0], face, cloth)
            job = asyncio.run_coroutine_threadsafe(self._send(self.inputs, self.generation, motion), self.loop)
            self.queue.append(job)
            self.sent += len(self.inputs)
            self.inputs = []

    def poll(self, g, *, retry=False):
        if self.failure is not None:
            return self._recover(g, retry)
        while self.queue and self.queue[0].done():
            result = self.queue.popleft().result()
            if result is None:
                continue
            view, frames, events = result
            tick, rules, positions, generation, path = view
            if generation != self.generation:
                if not self._switch(g, view):
                    return False
                continue
            for stamp, rows in frames:
                for row in rows:
                    peer = row["peer_id"]
                    if peer == self.client.peer or "motion" not in row:
                        continue
                    pose = decode(row["motion"])
                    if pose.rig == self.rig and len(pose.bones) == len(g.st.rig.names):
                        avatar = self.avatars[peer]
                        avatar.history.push(stamp, row["pos"], pose)
                        avatar.last_motion = stamp
            for peer, avatar in self.avatars.items():
                falling = any(r["falling"] for _, rows in frames for r in rows if r["peer_id"] == peer)
                avatar.advance((tick-self.tick)/120., positions[peer], falling)
                if tick-avatar.last_motion > 8:
                    avatar.history.push(tick, positions[peer], None)
            self.tick = tick
            # Radius and sound phase are local to this player, even on a shared map.
            rules.scene_state = g.rules.scene_state
            g.rules = g.cast.r = rules
            for event in events:
                if event.kind == "stomp" and event.payload.get("peer_id") != self.client.peer:
                    continue
                self.effects.append("talk" if event.kind == "talk_advance" else event.kind)
        return self.sent-self.tick <= 16

    def step(self, pos, falling, interact, choice=None):
        row = dict(pos=pos.tolist(), falling=bool(falling), interact=bool(interact))
        if choice is not None:
            row["choice"] = choice
        self.inputs.append(row)
        events, self.effects = self.effects, []
        return events

    def draw(self, g, local):
        bones = [local] + [avatar.matrices(g) for avatar in self.avatars.values()]
        g.st.R.bones(np.concatenate(bones))

    async def _shutdown(self):
        self.client.abort()
        tasks = [t for t in asyncio.all_tasks() if t is not asyncio.current_task()]
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)

    def close(self):
        if self.loop.is_closed():
            return
        try:
            asyncio.run_coroutine_threadsafe(self._shutdown(), self.loop).result(5)
        finally:
            self.loop.call_soon_threadsafe(self.loop.stop)
            self.worker.join()
            self.loop.close()
