"""VS11　信頼できる端末間のTCP同期。全員の入力を待って1刻みずつ確定する。"""
import asyncio
from hashlib import sha256
import json
import struct

from .sync import PeerNode, InputPacket, SyncValidationError

MAX_FRAME = 4*1024*1024
MAX_INPUT = 256*1024  # 姿勢と、最大10,240点の布の変位を含む
WIRE = 1


def _json(value):
    return json.dumps(value, ensure_ascii=False, allow_nan=False, sort_keys=True,
                      separators=(",", ":")).encode("utf8")


def _frame(message):
    data = _json(message)
    if len(data) > MAX_FRAME:
        raise SyncValidationError("同期データが大きすぎます")
    return struct.pack("!I", len(data))+data


async def _send(writer, message, timeout):
    await _write(writer, _frame(message), timeout)


async def _write(writer, frame, timeout):
    writer.write(frame)
    await asyncio.wait_for(writer.drain(), timeout)


async def _read(reader, timeout, limit=MAX_FRAME):
    async def frame():
        size, = struct.unpack("!I", await reader.readexactly(4))
        if not 0 < size <= limit:
            raise SyncValidationError("同期データの長さが不正です")
        data = json.loads((await reader.readexactly(size)).decode("utf8"))
        if not isinstance(data, dict):
            raise SyncValidationError("同期データには辞書が必要です")
        return data
    return await asyncio.wait_for(frame(), timeout)


def _identity(game, peers, project, options):
    ids = tuple(sorted(peers))
    if (not 2 <= len(ids) <= 4 or len(set(ids)) != len(ids)
            or any(not isinstance(p, str) or not 0 < len(p) <= 64 for p in ids)):
        raise ValueError("参加者は異なる名前で2〜4人指定してください")
    stages = None
    if project is not None and game.get("portals"):
        from .stages import Stages
        stages = options["stage_loader"] = Stages(project, game)
    design = stages.manifest if stages else game
    # Avoid silently dropping choices on older clients.
    games = stages.games if stages else [game]
    enhanced = any(g.get("scene") or any({"choices","when","visits"} & q.keys()
                   for q in g.get("talks", [])) for g in games)
    return ids, sha256(_json([2 if enhanced else WIRE, ids, design])).hexdigest(), stages


def _commit(node, rows, expected=None):
    tick = node.sim.tick+1
    packets = [node.validate_packet(row) for row in rows]
    if (not packets or len({p.peer_id for p in packets}) != len(packets)
            or any(p.tick != tick or p.seq != tick for p in packets)):
        raise SyncValidationError("参加者または入力の刻みが一致しません")
    frozen = {tick: set(node.peer_ids).difference(p.peer_id for p in packets)}
    for p in packets:
        node.ingest_packet(p)
    node.advance_to(tick, frozen_by_tick=frozen)
    # 一致するまで外へ音や報酬を送らない。
    check = [node.state_hash(), node.rng_hash()]
    if expected is not None and check != expected:
        raise SyncValidationError("同期に差が出ました。再接続してください")
    effects = node.confirm_up_to(tick, require_inputs=True, frozen_by_tick=frozen)
    # TCPでは確定した入力を再送しない。長時間動かしても履歴を積まない。
    for p in packets:
        node.seq_registry.pop((p.peer_id, tick), None)
    node.received_inputs.pop(tick, None)
    node.used_inputs.pop(tick-1, None)
    return check, effects


class Host:
    """1つのイベントループで全参加者の受信・確定を直列化する。"""

    def __init__(self, game, peers, *, timeout=30, project=None, **options):
        self.peers, self.design, self.stages = _identity(game, peers, project, options)
        self.motion = {}
        self.node = PeerNode("host", game, self.peers, is_authority=True, **options)
        self.timeout = timeout
        self.connected = {}
        self.tasks = set()
        self.inputs = {}
        self.started = False
        self.server = None
        self.rejected = 0

    async def listen(self, host="127.0.0.1", port=0):
        if self.server:
            raise RuntimeError("すでに待ち受けています")
        self.server = await asyncio.start_server(self._accept, host, port)
        return self.server.sockets[0].getsockname()[:2]

    async def close(self):
        if self.server:
            self.server.close()
            await self.server.wait_closed()
            self.server = None
        tasks = list(self.tasks)
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)

    def _finish(self):
        if (not self.started or not self.inputs or self.inputs.keys() != self.connected.keys()):
            return
        rows = []
        for p in sorted(self.inputs):
            row = self.inputs[p][0].to_dict()
            if p in self.motion:
                row["motion"] = self.motion[p]
            rows.append(row)
        self.motion.clear()
        check, _ = _commit(self.node, rows)
        # 全員に同一の確定結果を送る。大きな衣装も一度だけ直列化する。
        batch = _frame(dict(rows=rows, check=check))
        for _, future in self.inputs.values():
            if not future.done():
                future.set_result(batch)
        self.inputs.clear()

    def _leave(self, peer, writer):
        if self.connected.get(peer) is writer:
            del self.connected[peer]
            self.inputs.pop(peer, None)
            self.motion.pop(peer, None)
            if self.server and self.server.is_serving():
                self._finish()

    async def _accept(self, reader, writer):
        task = asyncio.current_task()
        self.tasks.add(task)
        peer = None
        try:
            hello = await _read(reader, self.timeout, MAX_INPUT)
            who = hello.get("peer")
            if (who not in self.peers or who in self.connected
                    or hello != dict(peer=who, design=self.design)):
                self.rejected += 1
                await _send(writer, dict(error="参加者または作品が一致しません"), self.timeout)
                return
            peer = who
            self.connected[peer] = writer
            self.started |= len(self.connected) == len(self.peers)
            await _send(writer, dict(snapshot=self.node.export_snapshot_dict()), self.timeout)
            while True:
                message = await _read(reader, self.timeout, MAX_INPUT)
                if message == {"leave": True}:
                    self._leave(peer, writer)
                    await _send(writer, dict(left=True), self.timeout)
                    return
                pkt = self.node.validate_packet(message)
                if pkt.peer_id != peer or pkt.tick != self.node.sim.tick+1 or pkt.seq != pkt.tick:
                    raise SyncValidationError("送信元または刻みが違います")
                if "motion" in message:
                    from .peer_motion import validate
                    validate(message["motion"])
                    self.motion[peer] = message["motion"]
                ready = asyncio.get_running_loop().create_future()
                self.inputs[peer] = (pkt, ready)
                self._finish()
                batch = await asyncio.wait_for(asyncio.shield(ready), self.timeout*2)
                await _write(writer, batch, self.timeout)
        except (asyncio.IncompleteReadError, OSError, asyncio.TimeoutError):
            pass
        except (ValueError, RecursionError, OverflowError):
            self.rejected += 1
        finally:
            self._leave(peer, writer)
            writer.close()
            self.tasks.discard(task)


class Client:
    """接続し直すと確定状態だけを取得し、過去の効果を鳴らさない。"""

    def __init__(self, peer, game, peers, *, timeout=30, project=None, **options):
        self.peers, self.design, self.stages = _identity(game, peers, project, options)
        self.frames = []
        if peer not in self.peers:
            raise ValueError("参加者に名前がありません")
        self.peer, self.game, self.options = peer, game, options
        self.timeout = timeout
        self.writer = self.node = None
        self.lock = asyncio.Lock()

    async def connect(self, host, port):
        async with self.lock:
            if self.writer:
                raise RuntimeError("接続中です")
            reader, writer = await asyncio.wait_for(asyncio.open_connection(host, port), self.timeout)
            try:
                await _send(writer, dict(peer=self.peer, design=self.design), self.timeout)
                reply = await _read(reader, self.timeout)
                if "snapshot" not in reply:
                    raise SyncValidationError("接続を拒否されました")
                node = PeerNode(self.peer, self.game, self.peers, **self.options)
                node.restore_snapshot_dict(reply["snapshot"])
                if self.stages:
                    self.stages.resume(node.sim.event_records)
                self.frames.clear()
            except BaseException:
                writer.close()
                raise
            self.node, self.reader, self.writer = node, reader, writer
            return node.confirmed_tick

    async def step(self, pos, *, falling=False, interact=False, choice=None):
        return (await self.steps([dict(pos=pos, falling=falling, interact=interact, choice=choice)]))[0]

    async def steps(self, inputs, *, motion=None):
        """すでに操作済みの1〜8刻みを一括送信。判定と照合は毎刻行う。"""
        if not 1 <= len(inputs) <= 8:
            raise ValueError("1〜8刻み分の入力が必要です")
        async with self.lock:
            if not self.writer:
                raise ConnectionError("接続してください")
            generation = self.node.sim.events.scene_gen
            portal = bool(self.node.sim.rules.portals)
            rows = []
            self.frames = []
            for tick, state in enumerate(inputs, self.node.confirmed_tick+1):
                pkt = InputPacket(self.peer, tick, tick, stage_gen=self.node.sim.events.scene_gen, **state)
                rows.append(pkt.to_dict())
            if motion is not None:
                rows[-1]["motion"] = motion
            # 送信途中に上限を超えると、先頭だけ確定して端末が切断される。
            # どの刻みも送る前に、ホストと同じく長さ欄を除いたバイト数を調べる。
            frames = [_frame(row) for row in rows]
            if any(len(frame)-4 > MAX_INPUT for frame in frames):
                raise SyncValidationError("1刻みの同期入力が大きすぎます")
            try:
                # 門を通ったら残りは旧場面の入力。同じ世代の間だけ送る。
                if not portal:
                    self.writer.write(b"".join(frames))
                    await asyncio.wait_for(self.writer.drain(), self.timeout)
                result = []
                for row, frame in zip(rows, frames):
                    if portal:
                        await _write(self.writer, frame, self.timeout)
                    batch = await _read(self.reader, self.timeout*3)
                    if row not in batch["rows"] or not isinstance(batch["check"], list):
                        raise SyncValidationError("自分の入力を確認できません")
                    result.append(_commit(self.node, batch["rows"], batch["check"])[1])
                    if generation != self.node.sim.events.scene_gen:
                        self.frames.clear()
                        break
                    self.frames.append((self.node.confirmed_tick, batch["rows"]))
                return result
            except BaseException:
                self.abort()
                raise

    def abort(self):
        if self.writer:
            self.writer.close()
            self.writer = None

    async def close(self):
        async with self.lock:
            if self.writer:
                try:
                    await _send(self.writer, dict(leave=True), self.timeout)
                    await _read(self.reader, self.timeout)
                except (asyncio.IncompleteReadError, OSError, asyncio.TimeoutError):
                    pass
                finally:
                    self.abort()


async def _main():
    import argparse
    from pathlib import Path
    import sys

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("host", "join"))
    parser.add_argument("project", type=Path, help="project.json またはゲームの設計JSON")
    parser.add_argument("peers", nargs="+", help="全員の参加名")
    parser.add_argument("--peer", help="自分の参加名（join）")
    parser.add_argument("--host", default="127.0.0.1", help="待受または接続先のアドレス")
    parser.add_argument("--port", default=47261, type=int)
    parser.add_argument("--timeout", default=30., type=float)
    args = parser.parse_args()
    data = json.loads(args.project.read_text("utf-8-sig"))
    game = data.get("game", data)
    if args.mode == "host":
        host = Host(game, args.peers, timeout=args.timeout, project=args.project)
        address = await host.listen(args.host, args.port)
        print(json.dumps(dict(address=address)), flush=True)
        try:
            await host.server.serve_forever()
        finally:
            await host.close()
    else:
        if not args.peer:
            parser.error("join には --peer が必要です")
        client = Client(args.peer, game, args.peers, timeout=args.timeout, project=args.project)
        tick = await client.connect(args.host, args.port)
        try:
            print(json.dumps(dict(connected=tick, state=client.node.state_hash())), flush=True)
            for line in sys.stdin.buffer:
                values = json.loads(line.decode("utf8"))
                batches = await client.steps(values if isinstance(values, list) else [values])
                effects = [effect for batch in batches for effect in batch]
                node = client.node
                print(json.dumps(dict(tick=node.confirmed_tick, state=node.state_hash(),
                                      positions=node.sim.peer_pos, effects=[e.to_dict() for e in effects]),
                                 allow_nan=False), flush=True)
        finally:
            await client.close()


if __name__ == "__main__":
    try:
        asyncio.run(_main())
    except KeyboardInterrupt:
        pass
