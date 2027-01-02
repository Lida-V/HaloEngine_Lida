# Copyright (c) 2026 Lida
"""複数人の状態同期: 端末内模擬ネットワークによる決定論的同期（VS11）。

特徴:
- 外部ネットワーク依存ゼロ（標準ライブラリ・numpy・既存 halo.control のみ）。
- 120Hz 整数刻み（TICK_HZ = 120）を基準に、権威サーバーと複数クライアント端末（PeerNode）
  の同一シミュレーションを実行する。
- 遅延・ジッタ・重複・順序逆転・欠損・一時切断を決定論的シード付き模擬回線（SimChannel）で再現。
- 遅延・順序逆転到着時は最古の未反映入力刻みからロールバック＆再実行して全端末収束を保証。
- 未確定（予測）刻みの外部出力は一切送出せず、確定刻みのみ EffectKey を用いて 1 回だけ送出
  （未確定出力 0 件・重複出力 0 件）。
- 同一刻みに複数人が同一アイテムへ到達した場合、(距離, peer_id 昇順) の固定順で 1 人のみ取得
  （報酬一回性）。
- ロールバック窓を超える切断からの再接続時は、チェックサム付き JSON スナップショットで復帰し、
  復帰時の二重発音 0 件と連続実行との完全一致を保証。
- 不正パケット・版違い・改ざんスナップショットは SyncValidationError で事前拒否し、状態を変更しない。
"""
from __future__ import annotations

import copy
from dataclasses import dataclass
import hashlib
import json
import math
import random
from typing import Any, Callable

import numpy as np

from .. import game
from .events import Effect, EffectKey, EventBus
from .runtime import BranchScope, Runtime, TICK_HZ
from .scene_graph import Node, SceneGraph

PROTOCOL_VERSION = 1
MAX_COORD = 250.0
MIN_PEERS = 2
MAX_PEERS = 4
DEFAULT_ROLLBACK_WINDOW = 32
DEFAULT_MAX_FUTURE_TICKS = 60
DEFAULT_RETRANSMIT_AFTER = 6
MAX_RETRANSMIT_ATTEMPTS = 8


class SyncValidationError(ValueError):
    """不正パケット・プロトコル版違い・改ざんスナップショットの拒否例外。"""


def _is_strict_int(v: Any) -> bool:
    return isinstance(v, int) and not isinstance(v, bool)


def _is_finite_real(v: Any) -> bool:
    if isinstance(v, bool) or not isinstance(v, (int, float)):
        return False
    return math.isfinite(float(v))


def _canonical_json(obj: Any) -> str:
    return json.dumps(obj, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)


def _sha256_json(obj: Any) -> str:
    return hashlib.sha256(_canonical_json(obj).encode("utf-8")).hexdigest()


def _copy_rng_state(state: dict[str, Any]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for k, v in state.items():
        if isinstance(v, dict):
            out[k] = _copy_rng_state(v)
        elif isinstance(v, np.ndarray):
            out[k] = v.copy()
        else:
            out[k] = v
    return out


def _json_rng_state(state: dict[str, Any]) -> dict[str, Any]:
    return json.loads(json.dumps(state))


def _copy_entity_fast(d: dict[str, Any]) -> dict[str, Any]:
    out = dict(d)
    for k in ("p", "home", "to"):
        v = out.get(k)
        if isinstance(v, np.ndarray):
            out[k] = v.copy()
    if "lines" in out and isinstance(out["lines"], list):
        out["lines"] = list(out["lines"])
    return out


def _serialize_entity_json(d: dict[str, Any]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for k, v in d.items():
        if isinstance(v, np.ndarray):
            out[k] = [float(x) for x in v.tolist()]
        elif isinstance(v, (np.floating, np.integer)):
            out[k] = v.item()
        elif isinstance(v, np.bool_):
            out[k] = bool(v)
        elif isinstance(v, (list,dict)):
            out[k] = copy.deepcopy(v)
        else:
            out[k] = v
    return out


def _deserialize_entity_json(d: dict[str, Any]) -> dict[str, Any]:
    out = copy.deepcopy(d)
    for k in ("p", "home", "to"):
        if k in out and out[k] is not None:
            out[k] = np.array(out[k], dtype=np.float64)
    return out


def _sanitize_pos(raw: Any, label: str = "pos") -> tuple[float, float]:
    if not isinstance(raw, (list, tuple)) or len(raw) != 2:
        raise SyncValidationError(f"{label} は長さ 2 の座標列が必要です: {raw!r}")
    x_raw, y_raw = raw[0], raw[1]
    if not _is_finite_real(x_raw) or not _is_finite_real(y_raw):
        raise SyncValidationError(f"{label} に NaN/Inf または非数値が含まれています: {raw!r}")
    x, y = float(x_raw), float(y_raw)
    if abs(x) > MAX_COORD or abs(y) > MAX_COORD:
        raise SyncValidationError(f"{label} が座標範囲（±{MAX_COORD}m）を超えています: ({x}, {y})")
    return (x, y)


@dataclass(frozen=True)
class InputPacket:
    """1プレイヤー・1刻み分の決定論的入力パケット（JSON 直列化可能）。"""

    peer_id: str
    seq: int
    tick: int
    pos: tuple[float, float]
    falling: bool = False
    interact: bool = False
    stage_gen: int = 0
    protocol_version: int = PROTOCOL_VERSION
    choice: tuple[str, int, int] | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.peer_id, str) or not self.peer_id:
            raise SyncValidationError(f"peer_id は空でない文字列が必要です: {self.peer_id!r}")
        if not _is_strict_int(self.protocol_version):
            raise SyncValidationError(f"protocol_version は整数が必要です: {self.protocol_version!r}")
        if not _is_strict_int(self.seq) or self.seq < 0:
            raise SyncValidationError(f"seq は 0 以上の整数が必要です: {self.seq!r}")
        if not _is_strict_int(self.tick) or self.tick < 0:
            raise SyncValidationError(f"tick は 0 以上の整数が必要です: {self.tick!r}")
        if not _is_strict_int(self.stage_gen) or self.stage_gen < 0:
            raise SyncValidationError(f"stage_gen は 0 以上の整数が必要です: {self.stage_gen!r}")
        if not isinstance(self.falling, bool):
            raise SyncValidationError(f"falling は bool が必要です: {self.falling!r}")
        if not isinstance(self.interact, bool):
            raise SyncValidationError(f"interact は bool が必要です: {self.interact!r}")
        c = self.choice
        if c is not None:
            if not (isinstance(c, (tuple, list)) and len(c) == 3 and isinstance(c[0], str)
                    and 1 <= len(c[0]) <= 40 and type(c[1]) is int and c[1] > 0
                    and type(c[2]) is int and c[2] in (0,1)):
                raise SyncValidationError("choice: [会話ID, 開始回数, 0か1]")
            object.__setattr__(self, "choice", tuple(c))
        clean_pos = _sanitize_pos(self.pos, "pos")
        object.__setattr__(self, "pos", clean_pos)

    def same_payload(self, other: "InputPacket") -> bool:
        return (
            self.peer_id == other.peer_id
            and self.seq == other.seq
            and self.tick == other.tick
            and self.pos == other.pos
            and self.falling == other.falling
            and self.interact == other.interact
            and self.choice == other.choice
            and self.stage_gen == other.stage_gen
            and self.protocol_version == other.protocol_version
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "peer_id": self.peer_id,
            "seq": self.seq,
            "tick": self.tick,
            "pos": [self.pos[0], self.pos[1]],
            "falling": self.falling,
            "interact": self.interact,
            **({"choice": list(self.choice)} if self.choice is not None else {}),
            "stage_gen": self.stage_gen,
            "protocol_version": self.protocol_version,
        }

    def to_json(self) -> str:
        return _canonical_json(self.to_dict())

    @classmethod
    def from_dict(cls, raw: Any) -> "InputPacket":
        if not isinstance(raw, dict):
            raise SyncValidationError(f"InputPacket は dict が必要です: {type(raw).__name__}")
        req = {"peer_id", "seq", "tick", "pos"}
        missing = req - set(raw.keys())
        if missing:
            raise SyncValidationError(f"InputPacket に必須キーが不足しています: {sorted(missing)}")
        return cls(
            peer_id=raw["peer_id"],
            seq=raw["seq"],
            tick=raw["tick"],
            pos=raw["pos"],
            falling=raw.get("falling", False),
            interact=raw.get("interact", False),
            choice=raw.get("choice"),
            stage_gen=raw.get("stage_gen", 0),
            protocol_version=raw.get("protocol_version", PROTOCOL_VERSION),
        )

    @classmethod
    def from_json(cls, text: str) -> "InputPacket":
        if not isinstance(text, str):
            raise SyncValidationError("InputPacket JSON は文字列が必要です")
        try:
            data = json.loads(text)
        except json.JSONDecodeError as exc:
            raise SyncValidationError(f"InputPacket JSON が破損しています: {exc}") from exc
        return cls.from_dict(data)


@dataclass(frozen=True)
class NetworkProfile:
    """模擬ネットワーク条件（すべて決定論的シード制御）。"""

    seed: int = 1
    min_delay_ticks: int = 0
    max_delay_ticks: int = 0
    drop_rate: float = 0.0
    dup_rate: float = 0.0
    reorder_rate: float = 0.0

    def __post_init__(self) -> None:
        if not _is_strict_int(self.seed):
            raise SyncValidationError(f"seed は整数が必要です: {self.seed!r}")
        if not _is_strict_int(self.min_delay_ticks) or self.min_delay_ticks < 0:
            raise SyncValidationError(f"min_delay_ticks は 0 以上の整数が必要です: {self.min_delay_ticks!r}")
        if not _is_strict_int(self.max_delay_ticks) or self.max_delay_ticks < self.min_delay_ticks:
            raise SyncValidationError(
                f"max_delay_ticks ({self.max_delay_ticks}) は min_delay_ticks ({self.min_delay_ticks}) 以上が必要です"
            )
        for name, val in (
            ("drop_rate", self.drop_rate),
            ("dup_rate", self.dup_rate),
            ("reorder_rate", self.reorder_rate),
        ):
            if not _is_finite_real(val) or not (0.0 <= float(val) <= 1.0):
                raise SyncValidationError(f"{name} は 0.0〜1.0 の有限値が必要です: {val!r}")
            object.__setattr__(self, name, float(val))

    def to_dict(self) -> dict[str, Any]:
        return {
            "seed": self.seed,
            "min_delay_ticks": self.min_delay_ticks,
            "max_delay_ticks": self.max_delay_ticks,
            "drop_rate": self.drop_rate,
            "dup_rate": self.dup_rate,
            "reorder_rate": self.reorder_rate,
        }

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> "NetworkProfile":
        if not isinstance(raw, dict):
            raise SyncValidationError("NetworkProfile は dict が必要です")
        return cls(
            seed=raw.get("seed", 1),
            min_delay_ticks=raw.get("min_delay_ticks", 0),
            max_delay_ticks=raw.get("max_delay_ticks", 0),
            drop_rate=raw.get("drop_rate", 0.0),
            dup_rate=raw.get("dup_rate", 0.0),
            reorder_rate=raw.get("reorder_rate", 0.0),
        )


@dataclass
class _Envelope:
    deliver_tick: int
    order: int
    src: str
    dst: str
    payload: Any


class SimChannel:
    """端末内模擬ネットワーク。

    遅延・ジッタ・重複・順序逆転・欠損・一時切断を決定論的シードで再現する。
    """

    def __init__(self, profile: NetworkProfile):
        self.profile = profile
        self._rng = random.Random(profile.seed)
        self._queue: list[_Envelope] = []
        self._seq_counter = 0
        self.disconnected: set[str] = set()
        self.stats: dict[str, int] = {
            "sent": 0,
            "delivered": 0,
            "dropped": 0,
            "dropped_disconnect": 0,
            "duplicated": 0,
            "reordered": 0,
        }

    def disconnect(self, peer_id: str) -> None:
        self.disconnected.add(peer_id)

    def reconnect(self, peer_id: str) -> None:
        self.disconnected.discard(peer_id)
        # 切断前・切断中に滞留していた古いパケットを破棄（スナップショット復帰後の汚染防止）
        self._queue = [env for env in self._queue if env.src != peer_id and env.dst != peer_id]

    def is_disconnected(self, peer_id: str) -> bool:
        return peer_id in self.disconnected

    def pending_count(self) -> int:
        return len(self._queue)

    def send(
        self,
        now_tick: int,
        src: str,
        dst: str,
        payload: Any,
        *,
        allow_drop: bool = True,
        extra_delay: int = 0,
    ) -> bool:
        """パケットを回線へ投入する。切断中または欠損で破棄されたら False を返す。"""
        self.stats["sent"] += 1
        if src in self.disconnected or dst in self.disconnected:
            self.stats["dropped_disconnect"] += 1
            return False

        p = self.profile
        if allow_drop and p.drop_rate > 0.0 and self._rng.random() < p.drop_rate:
            self.stats["dropped"] += 1
            return False

        delay = self._rng.randint(p.min_delay_ticks, p.max_delay_ticks) + max(0, int(extra_delay))
        if p.reorder_rate > 0.0 and self._rng.random() < p.reorder_rate:
            # 順序逆転を確実に起こすため追加遅延を振る
            jitter = self._rng.randint(1, max(2, p.max_delay_ticks - p.min_delay_ticks + 2))
            delay += jitter
            self.stats["reordered"] += 1

        self._enqueue(now_tick + delay, src, dst, payload)

        if p.dup_rate > 0.0 and self._rng.random() < p.dup_rate:
            dup_delay = delay + self._rng.randint(0, 2)
            self._enqueue(now_tick + dup_delay, src, dst, payload)
            self.stats["duplicated"] += 1
        return True

    def _enqueue(self, deliver_tick: int, src: str, dst: str, payload: Any) -> None:
        self._seq_counter += 1
        self._queue.append(_Envelope(deliver_tick=deliver_tick, order=self._seq_counter, src=src, dst=dst, payload=payload))

    def drain(self, now_tick: int, dst: str | None = None) -> list[tuple[str, str, Any]]:
        """now_tick 以下で到達したメッセージを (src, dst, payload) の決定論順で取り出す。"""
        ready: list[_Envelope] = []
        keep: list[_Envelope] = []
        for env in self._queue:
            if env.deliver_tick <= now_tick and (dst is None or env.dst == dst):
                if env.src in self.disconnected or env.dst in self.disconnected:
                    self.stats["dropped_disconnect"] += 1
                    continue
                ready.append(env)
            else:
                keep.append(env)
        self._queue = keep
        ready.sort(key=lambda e: (e.deliver_tick, e.order))
        self.stats["delivered"] += len(ready)
        return [(e.src, e.dst, e.payload) for e in ready]


class _MultiSimCore:
    """複数プレイヤー共有の決定論的ゲーム状態コア（game.Rules + SceneGraph + Runtime + EventBus）。"""

    def __init__(
        self,
        game_spec: dict[str, Any],
        peer_ids: tuple[str, ...],
        *,
        world=None,
        stage_loader: Callable[[str, dict[str, Any]], dict[str, Any]] | None = None,
        tick_hz: int = TICK_HZ,
    ):
        self.world = world
        self.stage_loader = stage_loader
        self.tick_hz = int(tick_hz)
        self.peer_ids = tuple(sorted(peer_ids))
        checked = game.check(copy.deepcopy(game_spec))
        self.rules = game.Rules(checked, world=world)
        self.events = EventBus(scene_gen=0)
        self.runtime = Runtime(tick_hz=self.tick_hz)
        self.scene = SceneGraph()
        self.tick: int = 0
        self.stage_tick: int = 0
        self.transition_count: int = 0
        self.reward_sources: set[str] = set()
        self.peer_pos: dict[str, tuple[float, float]] = {
            pid: (float(checked["start"][0]), float(checked["start"][1])) for pid in self.peer_ids
        }
        self.peer_falling: dict[str, bool] = {pid: False for pid in self.peer_ids}
        self.peer_interact: dict[str, bool] = {pid: False for pid in self.peer_ids}
        self.peer_seq: dict[str, int] = {pid: -1 for pid in self.peer_ids}
        self.active_scope_id: str = f"stage:{self.events.scene_gen}"
        self.last_error: str | None = None
        # 確定/未確定を区別するための全イベント履歴（(scene_gen, tick, kind, source_id, payload)）
        self.event_records: list[dict[str, Any]] = []
        self._init_stage_graph_and_scope()

    def _init_stage_graph_and_scope(self) -> None:
        self.scene = SceneGraph()
        for pid in self.peer_ids:
            px, py = self.peer_pos[pid]
            self.scene.add(Node(f"player:{pid}", pos=(px, py, 0.0), tags=("actor", pid)))
        for idx, it in enumerate(self.rules.items):
            p = it["p"]
            self.scene.add(Node(f"item:{idx}", pos=(float(p[0]), float(p[1]), 0.0), tags=("item", it["kind"])))
        for idx, foe in enumerate(self.rules.foes):
            p = foe["p"]
            self.scene.add(Node(f"foe:{idx}", pos=(float(p[0]), float(p[1]), 0.0), tags=("foe", foe["kind"])))
        for idx, pt in enumerate(self.rules.portals):
            p = pt["p"]
            self.scene.add(Node(f"portal:{idx}", pos=(float(p[0]), float(p[1]), 0.0), tags=("portal",)))
        for idx, tk in enumerate(self.rules.talks):
            p = tk["p"]
            self.scene.add(Node(f"talk:{idx}", pos=(float(p[0]), float(p[1]), 0.0), tags=("talk", tk["kind"])))
        self.scene.validate()
        scope_id = f"stage:{self.events.scene_gen}"
        self.active_scope_id = scope_id
        if scope_id not in self.runtime.scopes:
            self.runtime.add_scope(BranchScope(scope_id))

    def _sync_scene_graph(self) -> None:
        for pid in self.peer_ids:
            px, py = self.peer_pos[pid]
            self.scene.set_transform(f"player:{pid}", pos=(px, py, 0.0))
        for idx, foe in enumerate(self.rules.foes):
            nid = f"foe:{idx}"
            if nid in self.scene:
                p = foe["p"]
                self.scene.set_transform(nid, pos=(float(p[0]), float(p[1]), 0.0))

    def _claim_item_once(self, item_idx: int) -> bool:
        key = f"{self.events.scene_gen}:item:{item_idx}"
        if key in self.reward_sources:
            return False
        self.reward_sources.add(key)
        return True

    def capture_checkpoint(self) -> dict[str, Any]:
        """ロールバック用の高速インメモリチェックポイント（参照汚染なし）。"""
        r = self.rules
        return {
            "tick": self.tick,
            "stage_tick": self.stage_tick,
            "scene_gen": self.events.scene_gen,
            "event_seq": self.events.seq,
            "runtime_tick": self.runtime.tick,
            "runtime_seq": self.runtime._seq,
            "runtime_scopes": {k: (sc.state, sc.ended_tick, sc.reason) for k, sc in self.runtime.scopes.items()},
            "active_scope_id": self.active_scope_id,
            "transition_count": self.transition_count,
            "last_error": self.last_error,
            "rules_g": r.g,
            "rules_time": float(r.time),
            "rules_life": int(r.life),
            "rules_got": int(r.got),
            "rules_beaten": int(r.beaten),
            "rules_safe": float(r.safe),
            "rules_state": str(r.state),
            "rules_why": str(r.why),
            "rules_push": r.push.copy(),
            "rules_need": int(r.need),
            "rules_next_stage": copy.deepcopy(r.next_stage),
            "rules_active_talk": copy.deepcopy(r.active_talk),
            "rules_notice": copy.deepcopy(r.notice),
            "rules_talk_log": list(r.talk_log),
            "rules_variables": dict(r.variables),
            "rules_items": [_copy_entity_fast(x) for x in r.items],
            "rules_foes": [_copy_entity_fast(x) for x in r.foes],
            "rules_portals": [_copy_entity_fast(x) for x in r.portals],
            "rules_talks": [_copy_entity_fast(x) for x in r.talks],
            "rng_state": _copy_rng_state(r.rng.bit_generator.state),
            "peer_pos": dict(self.peer_pos),
            "peer_falling": dict(self.peer_falling),
            "peer_interact": dict(self.peer_interact),
            "peer_seq": dict(self.peer_seq),
            "reward_sources": set(self.reward_sources),
            "event_records_len": len(self.event_records),
            "pending_effects": list(self.events.pending),
        }

    def restore_checkpoint(self, cp: dict[str, Any]) -> None:
        """capture_checkpoint() から高速に状態を巻き戻す（sent_keys は維持）。"""
        r = self.rules
        if r.g is not cp["rules_g"]:
            self.rules = game.Rules(copy.deepcopy(cp["rules_g"]), world=self.world)
            r = self.rules
        r.g = cp["rules_g"]
        r.time = float(cp["rules_time"])
        r.life = int(cp["rules_life"])
        r.got = int(cp["rules_got"])
        r.beaten = int(cp["rules_beaten"])
        r.safe = float(cp["rules_safe"])
        r.state = str(cp["rules_state"])
        r.why = str(cp["rules_why"])
        r.push = cp["rules_push"].copy()
        r.need = int(cp["rules_need"])
        r.next_stage = copy.deepcopy(cp["rules_next_stage"])
        r.active_talk = copy.deepcopy(cp["rules_active_talk"])
        r.notice = copy.deepcopy(cp["rules_notice"])
        r.talk_log = list(cp["rules_talk_log"])
        r.visits = game.Counter(r.talk_log)
        r.variables = dict(cp["rules_variables"])
        r.items = [_copy_entity_fast(x) for x in cp["rules_items"]]
        r.foes = [_copy_entity_fast(x) for x in cp["rules_foes"]]
        r.portals = [_copy_entity_fast(x) for x in cp["rules_portals"]]
        r.talks = [_copy_entity_fast(x) for x in cp["rules_talks"]]
        r.rng.bit_generator.state = _copy_rng_state(cp["rng_state"])

        scene_gen_changed = self.events.scene_gen != cp["scene_gen"]
        self.tick = cp["tick"]
        self.stage_tick = cp["stage_tick"]
        self.events.scene_gen = cp["scene_gen"]
        self.events._seq = cp["event_seq"]
        self.events.pending = list(cp["pending_effects"])
        self.events._pending_keys = {e.key for e in self.events.pending}

        self.runtime.tick = cp["runtime_tick"]
        self.runtime._seq = cp["runtime_seq"]
        for k in list(self.runtime.scopes.keys()):
            if k not in cp["runtime_scopes"]:
                del self.runtime.scopes[k]
        for k, (st, end_t, rsn) in cp["runtime_scopes"].items():
            if k not in self.runtime.scopes:
                self.runtime.add_scope(BranchScope(k))
            sc = self.runtime.scopes[k]
            sc.state = st
            sc.ended_tick = end_t
            sc.reason = rsn

        self.active_scope_id = cp["active_scope_id"]
        self.transition_count = cp["transition_count"]
        self.last_error = cp["last_error"]
        self.peer_pos = dict(cp["peer_pos"])
        self.peer_falling = dict(cp["peer_falling"])
        self.peer_interact = dict(cp["peer_interact"])
        self.peer_seq = dict(cp["peer_seq"])
        self.reward_sources = set(cp["reward_sources"])
        del self.event_records[cp["event_records_len"]:]
        if scene_gen_changed:
            self._init_stage_graph_and_scope()
        else:
            self._sync_scene_graph()

    def to_snapshot_dict(self) -> dict[str, Any]:
        """完全決定論的 JSON 互換スナップショット辞書を返す。"""
        r = self.rules
        body = {
            "protocol_version": PROTOCOL_VERSION,
            "tick_hz": self.tick_hz,
            "peer_ids": list(self.peer_ids),
            "tick": self.tick,
            "stage_tick": self.stage_tick,
            "active_scope_id": self.active_scope_id,
            "transition_count": self.transition_count,
            "last_error": self.last_error,
            "peer_pos": {pid: [float(self.peer_pos[pid][0]), float(self.peer_pos[pid][1])] for pid in self.peer_ids},
            "peer_falling": {pid: bool(self.peer_falling[pid]) for pid in self.peer_ids},
            "peer_interact": {pid: bool(self.peer_interact[pid]) for pid in self.peer_ids},
            "peer_seq": {pid: int(self.peer_seq[pid]) for pid in self.peer_ids},
            "reward_sources": sorted(self.reward_sources),
            "event_records": copy.deepcopy(self.event_records),
            "rules": {
                "g": copy.deepcopy(r.g),
                "time": float(r.time),
                "life": int(r.life),
                "got": int(r.got),
                "beaten": int(r.beaten),
                "safe": float(r.safe),
                "state": str(r.state),
                "why": str(r.why),
                "push": [float(x) for x in r.push.tolist()],
                "need": int(r.need),
                "next_stage": copy.deepcopy(r.next_stage),
                "active_talk": copy.deepcopy(r.active_talk),
                "notice": copy.deepcopy(r.notice),
                "talk_log": list(r.talk_log),
                **({"variables": dict(r.variables)} if r.variables else {}),
                "items": [_serialize_entity_json(x) for x in r.items],
                "foes": [_serialize_entity_json(x) for x in r.foes],
                "portals": [_serialize_entity_json(x) for x in r.portals],
                "talks": [_serialize_entity_json(x) for x in r.talks],
                "rng_state": _json_rng_state(r.rng.bit_generator.state),
            },
            "scene": self.scene.to_dict(),
            "runtime": self.runtime.snapshot(),
            "events": self.events.snapshot(),
        }
        return body

    def restore_snapshot_dict(self, data: dict[str, Any]) -> None:
        """検証済みのスナップショット辞書から状態を完全復元する。"""
        rd = data["rules"]
        prior_g = self.rules.g
        if rd["g"] != prior_g:
            self.rules = game.Rules(copy.deepcopy(rd["g"]), world=self.world)
        r = self.rules
        r.g = copy.deepcopy(rd["g"])
        r.time = float(rd["time"])
        r.life = int(rd["life"])
        r.got = int(rd["got"])
        r.beaten = int(rd["beaten"])
        r.safe = float(rd["safe"])
        r.state = str(rd["state"])
        r.why = str(rd["why"])
        r.push = np.array(rd["push"], dtype=np.float64)
        r.need = int(rd["need"])
        r.next_stage = copy.deepcopy(rd["next_stage"])
        r.active_talk = copy.deepcopy(rd["active_talk"])
        r.notice = copy.deepcopy(rd["notice"])
        r.talk_log = list(rd["talk_log"])
        r.visits = game.Counter(r.talk_log)
        from ..ga.story import flags
        if not flags(rd.get("variables", {})):
            raise SyncValidationError("invalid conversation variables")
        r.variables = dict(rd.get("variables", {}))
        r.items = [_deserialize_entity_json(x) for x in rd["items"]]
        r.foes = [_deserialize_entity_json(x) for x in rd["foes"]]
        r.portals = [_deserialize_entity_json(x) for x in rd["portals"]]
        r.talks = [_deserialize_entity_json(x) for x in rd["talks"]]
        r.rng.bit_generator.state = _json_rng_state(rd["rng_state"])

        self.scene = SceneGraph.from_dict(data["scene"])
        self.runtime.restore(data["runtime"])
        self.events.restore(data["events"])
        self.tick = int(data["tick"])
        self.stage_tick = int(data["stage_tick"])
        self.active_scope_id = str(data["active_scope_id"])
        self.transition_count = int(data["transition_count"])
        self.last_error = data["last_error"]
        self.peer_pos = {pid: (float(data["peer_pos"][pid][0]), float(data["peer_pos"][pid][1])) for pid in self.peer_ids}
        self.peer_falling = {pid: bool(data["peer_falling"][pid]) for pid in self.peer_ids}
        self.peer_interact = {pid: bool(data["peer_interact"][pid]) for pid in self.peer_ids}
        self.peer_seq = {pid: int(data["peer_seq"][pid]) for pid in self.peer_ids}
        self.reward_sources = set(data["reward_sources"])
        self.event_records = copy.deepcopy(data["event_records"])

    def state_payload_for_hash(self) -> dict[str, Any]:
        """全端末一致検証に使う正規化済み状態辞書（RNG・イベント順・座標・報酬含む）。"""
        r = self.rules
        return {
            "tick": self.tick,
            "stage_tick": self.stage_tick,
            "scene_gen": self.events.scene_gen,
            "transition_count": self.transition_count,
            "state": r.state,
            "why": r.why,
            "time": round(float(r.time), 12),
            "life": int(r.life),
            "got": int(r.got),
            "beaten": int(r.beaten),
            "safe": round(float(r.safe), 12),
            "push": [round(float(r.push[0]), 12), round(float(r.push[1]), 12)],
            "items": [
                {"on": bool(i["on"]), "kind": i["kind"], "p": [round(float(i["p"][0]), 12), round(float(i["p"][1]), 12)]}
                for i in r.items
            ],
            "foes": [
                {
                    "on": bool(f["on"]),
                    "p": [round(float(f["p"][0]), 12), round(float(f["p"][1]), 12)],
                    "yaw": round(float(f["yaw"]), 12),
                    "chase": bool(f["chase"]),
                    "flat": round(float(f["flat"]), 12),
                }
                for f in r.foes
            ],
            "portals": [{"on": bool(p["on"]), "cooldown": round(float(p["cooldown"]), 12)} for p in r.portals],
            "talks": [{"on": bool(t["on"]), "cooldown": round(float(t["cooldown"]), 12)} for t in r.talks],
            "talk_log": list(r.talk_log),
            "active_talk": r.active_talk,
            **({"variables": dict(r.variables)} if r.variables else {}),
            "notice": r.notice,
            "next_stage": r.next_stage,
            "peer_pos": {pid: [round(self.peer_pos[pid][0], 12), round(self.peer_pos[pid][1], 12)] for pid in self.peer_ids},
            "reward_sources": sorted(self.reward_sources),
            "rng_state": _json_rng_state(r.rng.bit_generator.state),
            "event_records": self.event_records,
        }

    def state_hash(self) -> str:
        return _sha256_json(self.state_payload_for_hash())

    def rng_hash(self) -> str:
        return _sha256_json(_json_rng_state(self.rules.rng.bit_generator.state))

    def step_tick(self, inputs: dict[str, InputPacket], *, sync_scene=True) -> list[Effect]:
        """全プレイヤー入力（peer_ids 分すべて）で 1 刻み決定論的に進める。

        戻り値はその刻みで生成された Effect リスト（まだ外部 sink へは送らない）。
        """
        r = self.rules
        dt = 1.0 / self.tick_hz
        next_tick = self.tick + 1
        any_interact = False
        for pid in self.peer_ids:
            pkt = inputs[pid]
            self.peer_pos[pid] = pkt.pos
            self.peer_falling[pid] = pkt.falling
            self.peer_interact[pid] = pkt.interact
            if pkt.seq > self.peer_seq[pid]:
                self.peer_seq[pid] = pkt.seq
            if pkt.interact:
                any_interact = True

        # 減衰・クールダウン更新（game.Rules.step と同順序）
        r.push = r.push * math.exp(-dt * 7.0)
        for q in r.talks:
            if q["cooldown"] > 0:
                q["cooldown"] = max(0.0, q["cooldown"] - dt)
        for q in r.portals:
            if q["cooldown"] > 0:
                q["cooldown"] = max(0.0, q["cooldown"] - dt)
        if r.notice is not None:
            r.notice["left"] -= dt
            if r.notice["left"] <= 0:
                r.notice = None

        staged: list[tuple[str, str, dict[str, Any]]] = []
        opened = False
        options = r.options()
        if options and r.state == "play":
            tid = r.active_talk["id"]
            # The shared prompt accepts the first matching peer in sorted order.
            for pid in self.peer_ids:
                choice = inputs[pid].choice
                if choice is None or choice[:2] != (tid, r.visits[tid]):
                    continue
                kind = r.choose(choice[2])
                staged.append((kind, f"talk:{tid}", {"id":tid, "peer_id":pid}))
                opened = True
                break
        elif r.active_talk is not None:
            r.active_talk["left"] -= dt
            if any_interact or r.active_talk["left"] <= 0:
                tid = r.active_talk["id"]
                if r.advance_talk():
                    staged.append(("talk_advance", f"talk:{tid}", {"id": tid, "page": r.active_talk["index"] + 1}))
                    opened = True

        if r.state != "play":
            # 終了状態（win / lose / portal）後は新規イベント 0 件
            self.tick = next_tick
            if sync_scene:
                self._sync_scene_graph()
            self.runtime.step(1)
            return []

        self.stage_tick += 1
        r.time = self.stage_tick / self.tick_hz
        r.safe = max(0.0, r.safe - dt)

        # 1. アイテム取得（同刻み複数人競合は (距離, peer_id 昇順) で 1 人のみ取得）
        for idx, it in enumerate(r.items):
            if not it["on"]:
                continue
            reach = game.BODY + 0.30 * max(1.0, it["size"])
            ix, iy = float(it["p"][0]), float(it["p"][1])
            candidates: list[tuple[float, str]] = []
            for pid in self.peer_ids:
                px, py = self.peer_pos[pid]
                dist = math.hypot(ix - px, iy - py)
                if dist < reach:
                    candidates.append((dist, pid))
            if not candidates:
                continue
            if it["kind"] == "heart" and r.life >= r.g["life"]:
                continue
            candidates.sort(key=lambda c: (c[0], c[1]))
            winner_dist, winner_pid = candidates[0]
            if not self._claim_item_once(idx):
                continue
            if it["kind"] == "heart":
                r.life += 1
            else:
                r.got += 1
            it["on"] = False
            staged.append((
                "get",
                f"item:{idx}",
                {
                    "item_idx": idx,
                    "kind": it["kind"],
                    "got": int(r.got),
                    "winner_peer": winner_pid,
                    "dist": round(winner_dist, 6),
                },
            ))

        # 2. 敵移動・接触判定（決定論的に最近傍プレイヤーを対象化）
        for idx, f in enumerate(r.foes):
            if not f["on"]:
                f["flat"] = min(1.0, f["flat"] + dt / 0.5)
                continue
            fx, fy = float(f["p"][0]), float(f["p"][1])
            nearest = min(
                ((math.hypot(self.peer_pos[pid][0] - fx, self.peer_pos[pid][1] - fy), pid) for pid in self.peer_ids),
                key=lambda c: (c[0], c[1]),
            )
            near_d, near_pid = nearest
            near_pos = np.array(self.peer_pos[near_pid], dtype=np.float64)
            f["chase"] = (
                f["sight"] > 0
                and near_d < f["sight"] * (1.5 if f["chase"] else 1.0)
                and r.safe <= 0.4
            )
            if f["chase"]:
                to, v = near_pos, f["speed"]
            else:
                f["rest"] -= dt
                if f["rest"] <= 0:
                    a = r.rng.uniform(0, 6.283)
                    q = f["home"] + r.rng.uniform(0.5, 2.5) * np.array([math.cos(a), math.sin(a)])
                    f["to"] = q if r.open(*q) else f["home"]
                    f["rest"] = float(r.rng.uniform(1.5, 4.0))
                to, v = f["to"], 0.45 * f["speed"]
            w = to - f["p"]
            n = float(np.hypot(*w))
            moving = n > 0.08
            f["hop"] = (f["hop"] + dt * (1.8 if f["chase"] else 1.1)) % 1.0 if (moving or f["hop"] > 0.02) else 0.0
            if moving:
                yaw = math.degrees(math.atan2(w[0], -w[1]))
                f["yaw"] += ((yaw - f["yaw"] + 180.0) % 360.0 - 180.0) * (1.0 - math.exp(-dt * 6.0))
                go = v * (1.6 * math.sin(math.pi * f["hop"]) if f["kind"] == "slime" else 1.0)
                p = f["p"] + w / n * min(go * dt, n)
                if f["kind"] == "slime":
                    p = r.block(p, 0.22 * f["size"])
                f["p"] = p
            for o in r.foes:
                if o is not f and o["on"]:
                    e = f["p"] - o["p"]
                    m = float(np.hypot(*e))
                    k = 0.30 * (f["size"] + o["size"])
                    if 1e-6 < m < k:
                        f["p"] = f["p"] + e / m * (k - m) * min(1.0, dt * 6.0)

            fx, fy = float(f["p"][0]), float(f["p"][1])
            touch = game.BODY + 0.27 * f["size"]
            stomp_cands = []
            hurt_cands = []
            for pid in self.peer_ids:
                px, py = self.peer_pos[pid]
                dist = math.hypot(px - fx, py - fy)
                if self.peer_falling[pid] and f["kind"] == "slime" and dist < touch + 0.16:
                    stomp_cands.append((dist, pid))
                elif dist < touch:
                    hurt_cands.append((dist, pid))
            if stomp_cands:
                stomp_cands.sort()
                _, wp = stomp_cands[0]
                f["on"] = False
                f["flat"] = 0.0
                r.beaten += 1
                staged.append(("stomp", f"foe:{idx}", {"foe_idx": idx, "beaten": int(r.beaten), "peer_id": wp}))
            elif hurt_cands and r.safe <= 0:
                hurt_cands.sort()
                hd, hp = hurt_cands[0]
                r.life -= 1
                r.safe = game.FEAR
                px, py = self.peer_pos[hp]
                r.push = np.array([px - fx, py - fy], dtype=np.float64) / max(hd, 1e-6) * 4.5
                staged.append(("hurt", f"player:{hp}", {"life": int(r.life), "delta": -1, "peer_id": hp}))

        # 3. 勝敗確定（体力 0 優先、次に完了+reach、最後に時間切れ）
        if r.life <= 0:
            r.state = "lose"
            r.why = "体力がなくなりました"
            staged.append(("lose", "quest", {"time": round(float(r.time), 6), "why": r.why}))
        elif r.done():
            reached = True
            if "reach" in r.g["goal"]:
                rx, ry = r.g["goal"]["reach"]
                reached = any(math.hypot(self.peer_pos[pid][0] - rx, self.peer_pos[pid][1] - ry) < 0.9 for pid in self.peer_ids)
            if reached:
                r.state = "win"
                staged.append(("win", "quest", {"time": round(float(r.time), 6), "got": int(r.got)}))
        if r.state == "play" and r.g["time"] and r.time >= r.g["time"]:
            r.state = "lose"
            r.why = "時間切れです"
            staged.append(("lose", "quest", {"time": round(float(r.time), 6), "why": r.why}))

        # 4. ポータル・会話（play 状態のみ）
        transitioned = False
        if r.state == "play":
            for idx, q in enumerate(r.portals):
                if not q["on"] or q["cooldown"] > 0 or (q["require_done"] and not r.done()):
                    continue
                px_q, py_q = float(q["p"][0]), float(q["p"][1])
                cands = [
                    (math.hypot(self.peer_pos[pid][0] - px_q, self.peer_pos[pid][1] - py_q), pid)
                    for pid in self.peer_ids
                    if math.hypot(self.peer_pos[pid][0] - px_q, self.peer_pos[pid][1] - py_q) < game.BODY + q["radius"]
                ]
                if not cands:
                    continue
                cands.sort()
                _, trig_pid = cands[0]
                if q["once"]:
                    q["on"] = False
                else:
                    q["cooldown"] = 2.0
                portal_info = dict(target=q["target"], spawn=q["spawn"], label=q["label"], at=list(q["at"]))
                r.next_stage = portal_info
                if q["label"]:
                    r.show_notice(q["label"], 2.5)
                if q["target"]:
                    r.state = "portal"
                staged.append(("portal", f"portal:{idx}", {"target": q["target"], "label": q["label"], "peer_id": trig_pid}))
                if q["target"] and self.stage_loader is not None:
                    new_spec = self.stage_loader(q["target"], copy.deepcopy(portal_info))
                    new_checked = game.check(copy.deepcopy(new_spec))
                    candidate = game.Rules(new_checked, world=self.world)
                    spawn = portal_info.get("spawn") or new_checked["start"]
                    if not candidate.open(*spawn):
                        raise ValueError(f"{q['target']}: 移動先の出現位置へ歩いて行けません")
                    # 先に旧世代のイベントを記録・確定せず、新世代へ切り替える前にポータル記録のみ保持
                    self.runtime.close_scope(self.active_scope_id, reason="portal_transition")
                    self.events.advance_generation()
                    self.tick = next_tick
                    self.stage_tick = 0
                    self.rules = candidate
                    self.transition_count += 1
                    self.peer_pos = {pid: (float(spawn[0]), float(spawn[1])) for pid in self.peer_ids}
                    self.peer_falling = {pid: False for pid in self.peer_ids}
                    self.peer_interact = {pid: False for pid in self.peer_ids}
                    self._init_stage_graph_and_scope()
                    self.runtime.step(1)
                    staged = [("stage_changed", f"portal:{q['target']}", {"target": q["target"], "scene_gen": self.events.scene_gen, "peer_id": trig_pid})]
                    transitioned = True
                break

            if not transitioned and r.state == "play":
                for idx, q in enumerate(r.talks):
                    if not q["on"] or q["cooldown"] > 0 or (q["require_done"] and not r.done()):
                        continue
                    if not game.available(q, r.variables, r.visits):
                        continue
                    tx_q, ty_q = float(q["p"][0]), float(q["p"][1])
                    cands = [
                        (math.hypot(self.peer_pos[pid][0] - tx_q, self.peer_pos[pid][1] - ty_q), pid)
                        for pid in self.peer_ids
                        if math.hypot(self.peer_pos[pid][0] - tx_q, self.peer_pos[pid][1] - ty_q) < game.BODY + q["radius"]
                        and (q["auto"] or self.peer_interact[pid])
                    ]
                    if not cands:
                        continue
                    cands.sort()
                    _, trig_pid = cands[0]
                    if q["kind"] == "notice" or (r.active_talk is None and not opened):
                        r.visits[q["id"]] += 1
                    if q["kind"] == "notice":
                        r.show_notice(q["lines"][0], q["duration"], q["speaker"])
                        r.talk_log.append(q["id"])
                        if q["once"]:
                            q["on"] = False
                        else:
                            q["cooldown"] = q["duration"] + 2.0
                        staged.append(("notice", f"talk:{q['id']}", {"id": q["id"], "peer_id": trig_pid}))
                    elif r.active_talk is None and not opened:
                        r.active_talk = dict(
                            id=q["id"],
                            speaker=q["speaker"],
                            lines=list(q["lines"]),
                            index=0,
                            left=q["duration"],
                            duration=q["duration"],
                        )
                        r.talk_log.append(q["id"])
                        if q["once"]:
                            q["on"] = False
                        else:
                            q["cooldown"] = q["duration"] * len(q["lines"]) + 2.0
                        staged.append(("talk", f"talk:{q['id']}", {"id": q["id"], "peer_id": trig_pid}))
                        opened = True
                        break

        if not transitioned:
            self.tick = next_tick
            if sync_scene:
                self._sync_scene_graph()
            self.runtime.step(1)
            if r.state in ("win", "lose"):
                if not self.runtime.scopes[self.active_scope_id].is_done:
                    self.runtime.close_scope(self.active_scope_id, reason=f"quest_{r.state}")

        created_effects: list[Effect] = []
        if staged:
            with self.events.begin_tick(self.tick) as tx:
                for kind, src_id, payload in staged:
                    eff = tx.stage(kind, src_id, payload)
                    created_effects.append(eff)
                tx.commit()
            for eff in created_effects:
                self.event_records.append({
                    "scene_gen": eff.key.scene_gen,
                    "tick": eff.key.tick,
                    "kind": eff.kind,
                    "source_id": eff.key.source_id,
                    "seq": eff.key.seq,
                    "payload": copy.deepcopy(eff.payload),
                })
        return created_effects


def validate_snapshot_dict(data: Any, expected_peer_ids: tuple[str, ...]) -> None:
    """JSON スナップショットの形式・版・チェックサム・整合性を厳格検証する。"""
    if not isinstance(data, dict):
        raise SyncValidationError(f"スナップショットは dict が必要です: {type(data).__name__}")
    req = {
        "protocol_version", "tick_hz", "peer_ids", "tick", "stage_tick",
        "active_scope_id", "transition_count", "last_error",
        "peer_pos", "peer_falling", "peer_interact", "peer_seq",
        "reward_sources", "event_records", "rules", "scene", "runtime", "events", "checksum",
    }
    missing = req - set(data.keys())
    if missing:
        raise SyncValidationError(f"スナップショットに必須キーが不足しています: {sorted(missing)}")
    if not _is_strict_int(data["protocol_version"]) or data["protocol_version"] != PROTOCOL_VERSION:
        raise SyncValidationError(
            f"スナップショット protocol_version 不一致: got={data['protocol_version']!r}, expected={PROTOCOL_VERSION}"
        )
    if not isinstance(data["checksum"], str) or not data["checksum"]:
        raise SyncValidationError("スナップショット checksum が不正です")

    body = {k: v for k, v in data.items() if k != "checksum"}
    try:
        computed = _sha256_json(body)
    except (TypeError, ValueError) as exc:
        raise SyncValidationError(f"スナップショットに非有限値/非JSON値が含まれています: {exc}") from exc
    if computed != data["checksum"]:
        raise SyncValidationError("スナップショット checksum が一致しません（改ざんまたは破損）")

    if tuple(data["peer_ids"]) != expected_peer_ids:
        raise SyncValidationError(f"スナップショット peer_ids 不一致: got={data['peer_ids']!r}, expected={list(expected_peer_ids)!r}")
    if not _is_strict_int(data["tick"]) or data["tick"] < 0:
        raise SyncValidationError(f"スナップショット tick が不正です: {data['tick']!r}")
    if not _is_strict_int(data["stage_tick"]) or data["stage_tick"] < 0:
        raise SyncValidationError(f"スナップショット stage_tick が不正です: {data['stage_tick']!r}")
    if not _is_strict_int(data["transition_count"]) or data["transition_count"] < 0:
        raise SyncValidationError(f"スナップショット transition_count が不正です: {data['transition_count']!r}")

    for pid in expected_peer_ids:
        if pid not in data["peer_pos"]:
            raise SyncValidationError(f"スナップショット peer_pos に {pid} が不足しています")
        _sanitize_pos(data["peer_pos"][pid], f"snapshot.peer_pos[{pid}]")

    rules = data["rules"]
    if not isinstance(rules, dict) or "rng_state" not in rules or not isinstance(rules["rng_state"], dict):
        raise SyncValidationError("スナップショット rules.rng_state が不正です")
    if rules.get("state") not in ("play", "win", "lose", "portal"):
        raise SyncValidationError(f"スナップショット rules.state が不正です: {rules.get('state')!r}")
    if not _is_finite_real(rules.get("time")) or float(rules["time"]) < 0.0:
        raise SyncValidationError(f"スナップショット rules.time が不正です: {rules.get('time')!r}")


class PeerNode:
    """権威サーバーまたは 1 クライアント端末を表す決定論的ノード。"""

    def __init__(
        self,
        node_id: str,
        game_spec: dict[str, Any],
        peer_ids: tuple[str, ...],
        *,
        world=None,
        stage_loader: Callable[[str, dict[str, Any]], dict[str, Any]] | None = None,
        tick_hz: int = TICK_HZ,
        rollback_window: int = DEFAULT_ROLLBACK_WINDOW,
        max_future_ticks: int = DEFAULT_MAX_FUTURE_TICKS,
        sink: Callable[[Effect], Any] | None = None,
        is_authority: bool = False,
    ):
        self.node_id = node_id
        self.peer_ids = tuple(sorted(peer_ids))
        self.is_authority = is_authority
        self.rollback_window = max(2, int(rollback_window))
        self.max_future_ticks = max(1, int(max_future_ticks))
        self.sink = sink

        self.sim = _MultiSimCore(
            game_spec,
            self.peer_ids,
            world=world,
            stage_loader=stage_loader,
            tick_hz=tick_hz,
        )
        start_pos = (float(self.sim.rules.g["start"][0]), float(self.sim.rules.g["start"][1]))
        self.last_known: dict[str, InputPacket] = {
            pid: InputPacket(peer_id=pid, seq=0, tick=0, pos=start_pos, stage_gen=0)
            for pid in self.peer_ids
        }
        self.received_inputs: dict[int, dict[str, InputPacket]] = {}
        self.used_inputs: dict[int, dict[str, InputPacket]] = {}
        self.seq_registry: dict[tuple[str, int], InputPacket] = {}
        self.checkpoints: dict[int, dict[str, Any]] = {0: self.sim.capture_checkpoint()}
        self.stage_gen_by_tick: dict[int, int] = {0: 0}

        # 外部出力は confirmed_tick 以下のみ 1 回ずつ送出
        self.confirmed_tick: int = 0
        self.effects_by_tick: dict[int, list[Effect]] = {}
        self.dispatched_effects: list[Effect] = []
        self.dispatched_keys: set[EffectKey] = set()
        self.unconfirmed_dispatch_count: int = 0
        self.duplicate_dispatch_count: int = 0
        self.rollback_count: int = 0
        self.max_rollback_depth: int = 0
        self.speculative_effects_discarded: int = 0
        self.duplicate_packets_ignored: int = 0
        self.rejected_packets: int = 0
        self.stale_packets_rejected: int = 0
        self.needs_snapshot: bool = False
        self.last_reject_reason: str | None = None

    def _prune_checkpoints(self) -> None:
        # confirmed_tick 未満のチェックポイントは破棄（ロールバック窓内のみ保持）
        floor_tick = max(0, min(self.confirmed_tick, self.sim.tick - self.rollback_window))
        for t in list(self.checkpoints.keys()):
            if t < floor_tick:
                del self.checkpoints[t]
        for t in list(self.stage_gen_by_tick.keys()):
            if t < floor_tick:
                del self.stage_gen_by_tick[t]

    def validate_packet(self, raw: InputPacket | dict[str, Any], *, current_tick: int | None = None) -> InputPacket:
        """パケットを厳格検証し、違反時は SyncValidationError を送出する（状態不変）。"""
        pkt = raw if isinstance(raw, InputPacket) else InputPacket.from_dict(raw)
        if pkt.protocol_version != PROTOCOL_VERSION:
            raise SyncValidationError(
                f"protocol_version 不一致: got={pkt.protocol_version}, expected={PROTOCOL_VERSION}"
            )
        if pkt.peer_id not in self.peer_ids:
            raise SyncValidationError(f"未知の peer_id: {pkt.peer_id!r}")
        ref_tick = self.sim.tick if current_tick is None else int(current_tick)
        if pkt.tick > ref_tick + self.max_future_ticks:
            raise SyncValidationError(
                f"未来すぎる刻み: pkt.tick={pkt.tick}, current={ref_tick}, limit={ref_tick + self.max_future_ticks}"
            )
        # 確定済み刻み（または開始刻み 0）への遡及入力は拒否（同一内容の重複再送のみ無視）
        if pkt.tick == 0 and ref_tick > 0:
            raise SyncValidationError("開始刻み tick=0 への入力は受理できません")
        if pkt.tick <= self.confirmed_tick and pkt.tick > 0:
            existing = self.received_inputs.get(pkt.tick, {}).get(pkt.peer_id)
            if existing is not None and existing.same_payload(pkt):
                return pkt
            raise SyncValidationError(
                f"確定済み刻みへの不正/改ざん入力: pkt.tick={pkt.tick}, confirmed={self.confirmed_tick}"
            )
        # stage_gen 検証: 確定後は旧世代を厳格拒否。未確定窓内ならその刻み開始時の世代と照合
        expected_gen = self.stage_gen_by_tick.get(max(0, pkt.tick - 1), self.sim.events.scene_gen)
        if pkt.tick > self.sim.tick:
            expected_gen = self.sim.events.scene_gen
        if pkt.stage_gen != expected_gen:
            raise SyncValidationError(
                f"stage_gen 不整合: pkt.stage_gen={pkt.stage_gen}, expected={expected_gen} (tick={pkt.tick})"
            )
        # (peer_id, seq) または (peer_id, tick) の内容改ざん・衝突を拒否
        prev_seq = self.seq_registry.get((pkt.peer_id, pkt.seq))
        if prev_seq is not None and not prev_seq.same_payload(pkt):
            raise SyncValidationError(
                f"同一 (peer_id={pkt.peer_id}, seq={pkt.seq}) で異なる内容のパケットを検出"
            )
        prev_tick = self.received_inputs.get(pkt.tick, {}).get(pkt.peer_id)
        if prev_tick is not None and not prev_tick.same_payload(pkt):
            raise SyncValidationError(
                f"同一 (peer_id={pkt.peer_id}, tick={pkt.tick}) で異なる内容のパケットを検出"
            )
        return pkt

    def ingest_packet(self, raw: InputPacket | dict[str, Any], *, current_tick: int | None = None) -> tuple[bool, int | None]:
        """パケットを受信・検証し、必要なら巻き戻し対象刻みを返す。

        戻り値: `(accepted, dirty_tick)`。重複は無視して `(False, None)`。
        不正時は `SyncValidationError` を送出し状態を変更しない。
        """
        try:
            pkt = self.validate_packet(raw, current_tick=current_tick)
        except SyncValidationError as exc:
            self.rejected_packets += 1
            if "stage_gen" in str(exc):
                self.stale_packets_rejected += 1
            self.last_reject_reason = str(exc)
            raise

        # 重複パケットを無害に無視
        existing = self.received_inputs.get(pkt.tick, {}).get(pkt.peer_id)
        if existing is not None and existing.same_payload(pkt):
            self.duplicate_packets_ignored += 1
            return (False, None)

        self.received_inputs.setdefault(pkt.tick, {})[pkt.peer_id] = pkt
        self.seq_registry[(pkt.peer_id, pkt.seq)] = pkt
        if pkt.tick >= self.last_known[pkt.peer_id].tick:
            self.last_known[pkt.peer_id] = pkt

        # 既にシミュレーション済みの刻みへ到着した遅延・順序逆転入力
        if 0 < pkt.tick <= self.sim.tick:
            used = self.used_inputs.get(pkt.tick, {}).get(pkt.peer_id)
            if used is None or not used.same_payload(pkt):
                return (True, pkt.tick)
        return (True, None)

    def _predict_input_for(self, tick: int, peer_id: str) -> InputPacket:
        got = self.received_inputs.get(tick, {}).get(peer_id)
        if got is not None:
            return got
        # 刻み tick 未到着時は直前の入力（pos 維持・interact/falling=False）で決定論的に予測
        prev_used = self.used_inputs.get(tick - 1, {}).get(peer_id)
        if prev_used is not None:
            pos = prev_used.pos
            seq = prev_used.seq
        else:
            pos = self.last_known[peer_id].pos
            seq = self.last_known[peer_id].seq
        return InputPacket(
            peer_id=peer_id,
            seq=seq,
            tick=tick,
            pos=pos,
            falling=False,
            interact=False,
            stage_gen=self.sim.events.scene_gen,
        )

    def advance_to(
        self,
        target_tick: int,
        *,
        frozen_by_tick: dict[int, set[str]] | None = None,
    ) -> None:
        """target_tick までシミュレーションを進める（未到着分は予測入力、切断刻みは位置維持）。"""
        while self.sim.tick < target_tick:
            next_tick = self.sim.tick + 1
            frozen_this_tick = frozen_by_tick.get(next_tick, set()) if frozen_by_tick is not None else set()
            inputs: dict[str, InputPacket] = {}
            for pid in self.peer_ids:
                real = self.received_inputs.get(next_tick, {}).get(pid)
                if real is not None:
                    pkt = real
                elif pid in frozen_this_tick:
                    # 切断中の刻みは直前の位置を維持し、新規アクションを起こさない。
                    # received_inputs / seq_registry は汚染しない（本物の遅延パケットと衝突させない）。
                    pos = self.sim.peer_pos[pid]  # 門を通った直後は旧場面の入力位置を使わない
                    pkt = InputPacket(
                        peer_id=pid,
                        seq=max(0, self.sim.peer_seq[pid]),
                        tick=next_tick,
                        pos=pos,
                        falling=False,
                        interact=False,
                        stage_gen=self.sim.events.scene_gen,
                    )
                else:
                    pkt = self._predict_input_for(next_tick, pid)
                inputs[pid] = pkt
            self.used_inputs[next_tick] = inputs
            # No intermediate scene is observed during pure in-memory replays.
            sync_scene = (next_tick == target_tick or self.sim.world is not None
                          or self.sim.stage_loader is not None or bool(self.sim.rules.portals))
            effs = self.sim.step_tick(inputs, sync_scene=sync_scene)
            self.effects_by_tick[next_tick] = effs
            self.stage_gen_by_tick[next_tick] = self.sim.events.scene_gen
            self.checkpoints[next_tick] = self.sim.capture_checkpoint()
        self._prune_checkpoints()

    def rollback_and_replay(
        self,
        from_tick: int,
        target_tick: int | None = None,
        *,
        frozen_by_tick: dict[int, set[str]] | None = None,
    ) -> bool:
        """from_tick - 1 のチェックポイントへ巻き戻して再実行する。

        チェックポイントが窓外なら needs_snapshot=True を立てて False を返す。
        """
        if target_tick is None:
            target_tick = self.sim.tick
        if from_tick <= self.confirmed_tick:
            # 確定刻みより前へは巻き戻さない
            from_tick = self.confirmed_tick + 1
        if from_tick > target_tick:
            return True
        cp_tick = from_tick - 1
        cp = self.checkpoints.get(cp_tick)
        if cp is None:
            self.needs_snapshot = True
            return False

        depth = self.sim.tick - cp_tick
        if depth > 0:
            self.rollback_count += 1
            if depth > self.max_rollback_depth:
                self.max_rollback_depth = depth

        # 未確定の予測出力のみ破棄（confirmed_tick 以下の sent_keys / dispatched_effects は絶対維持）
        # These four tables are written only by advance_to, up to the old simulation tick.
        for t in range(from_tick, self.sim.tick+1):
            self.speculative_effects_discarded += len(self.effects_by_tick.pop(t, ()))
            self.used_inputs.pop(t, None)
            self.checkpoints.pop(t, None)
            self.stage_gen_by_tick.pop(t, None)

        self.sim.restore_checkpoint(cp)
        self.advance_to(target_tick, frozen_by_tick=frozen_by_tick)
        return True

    def confirm_up_to(
        self,
        tick: int,
        *,
        require_inputs: bool = False,
        frozen_by_tick: dict[int, set[str]] | None = None,
    ) -> list[Effect]:
        """tick までの確定出力のみを EventBus 経由で 1 回だけ sink へ配送する。

        require_inputs=True の場合、全接続端末の入力が揃っている連続刻みまでしか確定しない
        （クライアント側が中継遅延中に未確定刻みを誤送出するのを防ぐ）。
        """
        newly_dispatched: list[Effect] = []
        if tick <= self.confirmed_tick:
            return newly_dispatched
        tick = min(tick, self.sim.tick)
        for t in range(self.confirmed_tick + 1, tick + 1):
            if require_inputs:
                got = self.received_inputs.get(t, {})
                frozen = frozen_by_tick.get(t, set()) if frozen_by_tick is not None else set()
                if not all((pid in got or pid in frozen) for pid in self.peer_ids):
                    break
            effs = self.effects_by_tick.get(t, [])
            for eff in effs:
                if eff.key in self.dispatched_keys:
                    self.duplicate_dispatch_count += 1
                    continue
                if t > tick:
                    self.unconfirmed_dispatch_count += 1
                    continue
                if eff.key.scene_gen == self.sim.events.scene_gen:
                    # EventBus の sent_keys でも二重送出を遮断
                    def _deliver(e: Effect) -> None:
                        self.dispatched_effects.append(e)
                        self.dispatched_keys.add(e.key)
                        newly_dispatched.append(e)
                        if self.sink is not None:
                            self.sink(e)

                    self.sim.events.dispatch_effect(eff, _deliver)
                else:
                    # ポータル遷移をまたいだ確定済み効果（既送出集合と EventBus 両方で重複防止）
                    if eff.key in self.sim.events.sent_keys:
                        self.duplicate_dispatch_count += 1
                        continue
                    self.sim.events.sent_keys.add(eff.key)
                    self.dispatched_effects.append(eff)
                    self.dispatched_keys.add(eff.key)
                    newly_dispatched.append(eff)
                    if self.sink is not None:
                        self.sink(eff)
            self.confirmed_tick = t
        # 確定済み効果のバッファを掃除（メモリ増大防止）
        for t in list(self.effects_by_tick.keys()):
            if t <= self.confirmed_tick:
                del self.effects_by_tick[t]
        self._prune_checkpoints()
        return newly_dispatched

    def export_snapshot_dict(self, *, at_confirmed: bool = False) -> dict[str, Any]:
        """チェックサム付き JSON 互換権威スナップショット辞書を返す。

        at_confirmed=True のときは確定刻み（confirmed_tick）時点の状態で出力しつつ、
        未確定入力も同梱するため、復元側が即座にチェックポイント列を再構築できる。
        """
        saved_cp = None
        saved_event_records = None
        if at_confirmed and self.confirmed_tick < self.sim.tick and self.confirmed_tick in self.checkpoints:
            saved_cp = self.sim.capture_checkpoint()
            saved_event_records = list(self.sim.event_records)
            self.sim.restore_checkpoint(self.checkpoints[self.confirmed_tick])
        try:
            body = self.sim.to_snapshot_dict()
        finally:
            if saved_cp is not None:
                self.sim.restore_checkpoint(saved_cp)
                if saved_event_records is not None:
                    self.sim.event_records = saved_event_records
        body["confirmed_tick"] = self.confirmed_tick
        body["dispatched_keys"] = sorted(
            (k.to_list() for k in self.dispatched_keys),
            key=lambda x: (x[0], x[1], x[2], x[3]),
        )
        body["dispatched_effects"] = [e.to_dict() for e in self.dispatched_effects]
        # 確定待ち刻みの未送出効果・入力も含め、再接続直後の欠落・二重発音を 0 件にする
        body["unconfirmed_effects"] = {
            str(t): [e.to_dict() for e in effs]
            for t, effs in sorted(self.effects_by_tick.items())
            if t > self.confirmed_tick and effs
        }
        body["unconfirmed_inputs"] = {
            str(t): {pid: pkt.to_dict() for pid, pkt in sorted(row.items())}
            for t, row in sorted(self.received_inputs.items())
            if t > self.confirmed_tick
        }
        body["target_tick"] = self.sim.tick
        body["checksum"] = _sha256_json(body)
        return body

    def export_snapshot_json(self, *, at_confirmed: bool = False) -> str:
        return _canonical_json(self.export_snapshot_dict(at_confirmed=at_confirmed))

    def restore_snapshot_dict(self, data: Any) -> None:
        """検証失敗時は状態を一切変えず SyncValidationError を送出する。"""
        validate_snapshot_dict(data, self.peer_ids)
        if "confirmed_tick" not in data or not _is_strict_int(data["confirmed_tick"]) or data["confirmed_tick"] < 0:
            raise SyncValidationError("スナップショット confirmed_tick が不正です")
        if "dispatched_keys" not in data or not isinstance(data["dispatched_keys"], list):
            raise SyncValidationError("スナップショット dispatched_keys が不正です")
        if "dispatched_effects" not in data or not isinstance(data["dispatched_effects"], list):
            raise SyncValidationError("スナップショット dispatched_effects が不正です")

        # すべて検証し終えたバックアップを用意し、例外時は完全ロールバック
        before = self.sim.to_snapshot_dict()
        before_confirmed = self.confirmed_tick
        before_keys = set(self.dispatched_keys)
        before_effs = list(self.dispatched_effects)
        try:
            new_keys = {EffectKey.from_list(k) for k in data["dispatched_keys"]}
            new_effs = [Effect.from_dict(e) for e in data["dispatched_effects"]]
            raw_unc_effs = data.get("unconfirmed_effects", {})
            raw_unc_inps = data.get("unconfirmed_inputs", {})
            new_unc_effs: dict[int, list[Effect]] = {
                int(t): [Effect.from_dict(e) for e in effs]
                for t, effs in raw_unc_effs.items()
            }
            new_unc_inps: dict[int, dict[str, InputPacket]] = {
                int(t): {pid: InputPacket.from_dict(pd) for pid, pd in row.items()}
                for t, row in raw_unc_inps.items()
            }
            self.sim.restore_snapshot_dict(data)
            self.confirmed_tick = int(data["confirmed_tick"])
            self.dispatched_keys = new_keys
            self.dispatched_effects = new_effs
            # 既送出キーを EventBus.sent_keys にも同期（再接続時の二重発音 0 件を保証）
            self.sim.events.sent_keys.update(new_keys)
            # 古い予測履歴・未確定バッファを破棄し、復帰刻みからクリーン再開
            self.received_inputs = new_unc_inps
            self.used_inputs.clear()
            self.seq_registry.clear()
            for row in new_unc_inps.values():
                for pkt in row.values():
                    self.seq_registry[(pkt.peer_id, pkt.seq)] = pkt
            self.effects_by_tick = new_unc_effs
            self.checkpoints = {self.sim.tick: self.sim.capture_checkpoint()}
            self.stage_gen_by_tick = {self.sim.tick: self.sim.events.scene_gen}
            for pid in self.peer_ids:
                self.last_known[pid] = InputPacket(
                    peer_id=pid,
                    seq=max(0, self.sim.peer_seq[pid]),
                    tick=self.sim.tick,
                    pos=self.sim.peer_pos[pid],
                    stage_gen=self.sim.events.scene_gen,
                )
            self.needs_snapshot = False
        except SyncValidationError:
            self.sim.restore_snapshot_dict(before)
            self.confirmed_tick = before_confirmed
            self.dispatched_keys = before_keys
            self.dispatched_effects = before_effs
            raise
        except Exception as exc:
            self.sim.restore_snapshot_dict(before)
            self.confirmed_tick = before_confirmed
            self.dispatched_keys = before_keys
            self.dispatched_effects = before_effs
            raise SyncValidationError(f"スナップショット復元失敗: {exc}") from exc

    def restore_snapshot_json(self, text: str) -> None:
        if not isinstance(text, str):
            raise SyncValidationError("スナップショット JSON は文字列が必要です")
        try:
            data = json.loads(text)
        except json.JSONDecodeError as exc:
            raise SyncValidationError(f"スナップショット JSON が破損しています: {exc}") from exc
        self.restore_snapshot_dict(data)

    def state_hash(self) -> str:
        return self.sim.state_hash()

    def rng_hash(self) -> str:
        return self.sim.rng_hash()

    def event_signature(self) -> list[tuple[int, int, str, str, str]]:
        """確定済みイベントの順序・種類・キー署名。"""
        return [
            (e.key.scene_gen, e.key.tick, e.kind, e.key.source_id, _canonical_json(e.payload))
            for e in self.dispatched_effects
        ]


class MultiplayerSession:
    """権威サーバー 1 台＋クライアント端末 N 台（2〜4 人）を統括する決定論的同期セッション。"""

    def __init__(
        self,
        game_spec: dict[str, Any],
        peer_ids: list[str] | tuple[str, ...],
        network: NetworkProfile | None = None,
        *,
        world=None,
        stage_loader: Callable[[str, dict[str, Any]], dict[str, Any]] | None = None,
        tick_hz: int = TICK_HZ,
        rollback_window: int = DEFAULT_ROLLBACK_WINDOW,
        max_future_ticks: int = DEFAULT_MAX_FUTURE_TICKS,
        retransmit_after_ticks: int = DEFAULT_RETRANSMIT_AFTER,
        authority_sink: Callable[[Effect], Any] | None = None,
        peer_sinks: dict[str, Callable[[Effect], Any]] | None = None,
    ):
        clean_ids = tuple(sorted(set(peer_ids)))
        if not (MIN_PEERS <= len(clean_ids) <= MAX_PEERS):
            raise SyncValidationError(
                f"peer_ids は {MIN_PEERS}〜{MAX_PEERS} 人の一意な ID が必要です: {list(peer_ids)!r}"
            )
        self.peer_ids = clean_ids
        self.tick_hz = int(tick_hz)
        self.tick: int = 0
        self.network = network if network is not None else NetworkProfile()
        self.channel = SimChannel(self.network)
        self.retransmit_after_ticks = max(1, int(retransmit_after_ticks))
        self.rollback_window = max(2, int(rollback_window))

        self.authority = PeerNode(
            "authority",
            game_spec,
            self.peer_ids,
            world=world,
            stage_loader=stage_loader,
            tick_hz=self.tick_hz,
            rollback_window=self.rollback_window,
            max_future_ticks=max_future_ticks,
            sink=authority_sink,
            is_authority=True,
        )
        self.peers: dict[str, PeerNode] = {
            pid: PeerNode(
                pid,
                game_spec,
                self.peer_ids,
                world=world,
                stage_loader=stage_loader,
                tick_hz=self.tick_hz,
                rollback_window=self.rollback_window,
                max_future_ticks=max_future_ticks,
                sink=(peer_sinks or {}).get(pid),
                is_authority=False,
            )
            for pid in self.peer_ids
        }
        # 再送用: peer_id -> {tick: (InputPacket, last_sent_tick, attempts)}
        self._outbox: dict[str, dict[int, tuple[InputPacket, int, int]]] = {pid: {} for pid in self.peer_ids}
        # 権威側の受信確認（再送停止用）
        self._auth_acked: dict[str, set[int]] = {pid: set() for pid in self.peer_ids}
        # 切断中の刻み履歴（再接続時の凍結反映用）
        self.disconnected_peers: set[str] = set()
        self._disconnected_freeze_ticks: dict[int, set[str]] = {}
        self.snapshot_transfers: list[dict[str, Any]] = []
        self.total_retransmits: int = 0

    def disconnect(self, peer_id: str) -> None:
        if peer_id not in self.peer_ids:
            raise SyncValidationError(f"未知の peer_id: {peer_id!r}")
        self.disconnected_peers.add(peer_id)
        self.channel.disconnect(peer_id)

    def reconnect(self, peer_id: str) -> dict[str, Any]:
        """切断端末を権威スナップショット（JSON）で復帰させ、転送統計を返す。"""
        if peer_id not in self.peer_ids:
            raise SyncValidationError(f"未知の peer_id: {peer_id!r}")
        self.disconnected_peers.discard(peer_id)
        self.channel.reconnect(peer_id)
        # 切断境界で回線破棄された直前刻みの未着入力も凍結扱いとして確定進行を可能にする
        for t in range(self.authority.confirmed_tick + 1, self.tick + 1):
            if peer_id not in self.authority.received_inputs.get(t, {}):
                self._disconnected_freeze_ticks.setdefault(t, set()).add(peer_id)
        # まず確定可能な刻みを権威側で進める（スナップショットを最小・最新化）
        new_conf = self._next_confirmed_tick_for_authority()
        if new_conf > self.authority.confirmed_tick:
            self.authority.confirm_up_to(new_conf)
        snap_json = self.authority.export_snapshot_json(at_confirmed=True)
        snap_bytes = len(snap_json.encode("utf-8"))
        node = self.peers[peer_id]
        node.restore_snapshot_json(snap_json)
        # 確定刻みから現在刻みまで再実行し、チェックポイント列を完全復元（連鎖スナップショット防止）
        node.advance_to(self.tick, frozen_by_tick=self._disconnected_freeze_ticks)
        # 既送出分の再送停止
        self._outbox[peer_id].clear()
        info = {
            "peer_id": peer_id,
            "tick": self.tick,
            "confirmed_tick": self.authority.confirmed_tick,
            "snapshot_bytes": snap_bytes,
        }
        self.snapshot_transfers.append(info)
        return info

    def _next_confirmed_tick_for_authority(self) -> int:
        c = self.authority.confirmed_tick
        while c < self.authority.sim.tick:
            nxt = c + 1
            got = self.authority.received_inputs.get(nxt, {})
            frozen = self._disconnected_freeze_ticks.get(nxt, set())
            if all((pid in got or pid in frozen) for pid in self.peer_ids):
                c = nxt
            else:
                break
        return c

    def _deliver_to_node(self, node: PeerNode, pkt: InputPacket, pending: list[int] | None = None) -> None:
        try:
            accepted, dirty_tick = node.ingest_packet(pkt, current_tick=self.tick)
        except SyncValidationError:
            # 遅延到着した旧世代パケットや不正パケットは reject 計数済み・状態不変
            return
        if accepted and dirty_tick is not None:
            if (pending is not None and node.sim.world is None and node.sim.stage_loader is None
                    and not node.sim.rules.portals and dirty_tick-1 in node.used_inputs
                    and dirty_tick-1 in node.checkpoints):
                pending.append(dirty_tick)
                return
            # 世代の変更、最初の予測、履歴外の復帰は受信順を保つ。
            if pending:
                self._replay_pending(node, pending)
            self._replay(node, dirty_tick)

    def _replay_pending(self, node: PeerNode, pending: list[int]) -> None:
        if pending:
            self._replay(node, min(pending))
            pending.clear()

    def _replay(self, node: PeerNode, dirty_tick: int) -> None:
        ok = node.rollback_and_replay(
            dirty_tick,
            target_tick=node.sim.tick,
            frozen_by_tick=self._disconnected_freeze_ticks,
        )
        if not ok and not node.is_authority:
            # 窓超過なら権威スナップショットで回復（確定刻みから再実行して窓再構築）
            snap_json = self.authority.export_snapshot_json(at_confirmed=True)
            node.restore_snapshot_json(snap_json)
            node.advance_to(self.tick, frozen_by_tick=self._disconnected_freeze_ticks)
            self.snapshot_transfers.append({
                "peer_id": node.node_id,
                "tick": self.tick,
                "confirmed_tick": self.authority.confirmed_tick,
                "snapshot_bytes": len(snap_json.encode("utf-8")),
            })

    def _retransmit_pending(self, now_tick: int) -> None:
        for pid in self.peer_ids:
            if pid in self.disconnected_peers:
                continue
            box = self._outbox[pid]
            acked = self._auth_acked[pid]
            for t in list(box.keys()):
                if t in acked or t <= self.authority.confirmed_tick:
                    del box[t]
                    continue
                pkt, last_sent, attempts = box[t]
                if now_tick - last_sent >= self.retransmit_after_ticks:
                    if attempts < MAX_RETRANSMIT_ATTEMPTS:
                        # 最終再送のみ強制到達ではなく通常確率→上限直前で信頼再送
                        reliable = attempts >= MAX_RETRANSMIT_ATTEMPTS - 2
                        self.channel.send(now_tick, pid, "authority", pkt.to_dict(), allow_drop=not reliable)
                        box[t] = (pkt, now_tick, attempts + 1)
                        self.total_retransmits += 1

    def step(self, inputs_by_peer: dict[str, InputPacket | dict[str, Any]]) -> dict[str, Any]:
        """全端末を 1 刻み進め、模擬回線の送受信・再送・ロールバック・確定出力を行う。"""
        self.tick += 1
        cur_tick = self.tick
        frozen_now = frozenset(self.disconnected_peers)
        if frozen_now:
            self._disconnected_freeze_ticks[cur_tick] = set(frozen_now)

        # 1. 各接続端末のローカル入力生成 → ローカル予測投入 → 回線送信
        for pid in self.peer_ids:
            if pid in self.disconnected_peers:
                continue
            raw = inputs_by_peer.get(pid)
            if raw is None:
                continue
            pkt = raw if isinstance(raw, InputPacket) else InputPacket.from_dict(raw)
            # ローカル端末は自分の入力を即時反映（未確定なので sink には送出しない）
            self._deliver_to_node(self.peers[pid], pkt)
            # 模擬回線経由で権威サーバーへ送信
            self.channel.send(cur_tick, pid, "authority", pkt.to_dict())
            self._outbox[pid][pkt.tick] = (pkt, cur_tick, 0)

        # 2. 再送タイマー処理
        self._retransmit_pending(cur_tick)

        # 3. 模擬回線から権威サーバー宛メッセージを受信 → ロールバック＆再実行
        pending: list[int] = []
        for src, _dst, payload in self.channel.drain(cur_tick, dst="authority"):
            if isinstance(payload, dict) and payload.get("_kind") == "ack":
                continue
            pkt = InputPacket.from_dict(payload)
            if pkt.peer_id != src:
                self.authority.rejected_packets += 1
                continue
            self._auth_acked[pkt.peer_id].add(pkt.tick)
            self._outbox[pkt.peer_id].pop(pkt.tick, None)
            self._deliver_to_node(self.authority, pkt, pending)
            # 権威から他接続端末へ中継配信（決定論的入力共有）
            for other in self.peer_ids:
                if other != pkt.peer_id and other not in self.disconnected_peers:
                    self.channel.send(cur_tick, "authority", other, pkt.to_dict())

        self._replay_pending(self.authority, pending)

        # 4. 権威サーバーと全接続端末を cur_tick まで進める（未到着は予測）
        self.authority.advance_to(cur_tick, frozen_by_tick=self._disconnected_freeze_ticks)
        for pid in self.peer_ids:
            if pid in self.disconnected_peers:
                continue
            self.peers[pid].advance_to(cur_tick, frozen_by_tick=self._disconnected_freeze_ticks)

        # 5. 各接続端末宛メッセージを受信 → ロールバック＆再実行
        for pid in self.peer_ids:
            if pid in self.disconnected_peers:
                continue
            for _src, _dst, payload in self.channel.drain(cur_tick, dst=pid):
                if isinstance(payload, dict) and payload.get("_kind") == "confirm":
                    # 確定通知より後に来た入力を、確定前の状態へ混ぜない。
                    self._replay_pending(self.peers[pid], pending)
                    target_c = int(payload["tick"])
                    self.peers[pid].confirm_up_to(
                        target_c,
                        require_inputs=True,
                        frozen_by_tick=self._disconnected_freeze_ticks,
                    )
                    continue
                pkt = InputPacket.from_dict(payload)
                self._deliver_to_node(self.peers[pid], pkt, pending)
            self._replay_pending(self.peers[pid], pending)

        # 6. 権威側の確定刻みを進め、確定出力のみを 1 回だけ配送＆確認通知を送信
        new_conf = self._next_confirmed_tick_for_authority()
        auth_dispatched = self.authority.confirm_up_to(new_conf)
        if new_conf > 0:
            for pid in self.peer_ids:
                if pid not in self.disconnected_peers:
                    self.channel.send(
                        cur_tick,
                        "authority",
                        pid,
                        {"_kind": "confirm", "tick": new_conf},
                        allow_drop=False,
                    )

        return {
            "tick": cur_tick,
            "confirmed_tick": self.authority.confirmed_tick,
            "state": self.authority.sim.rules.state,
            "dispatched": len(auth_dispatched),
        }

    def flush_and_settle(self, max_wait_ticks: int = 200) -> int:
        """全未着・再送パケットを到達させ、全接続端末を同一確定刻みへ収束させる。"""
        waited = 0
        # まず未 ack パケットを強制的に信頼再送（欠損収束保証）
        for pid in self.peer_ids:
            if pid in self.disconnected_peers:
                continue
            for t, (pkt, _, _) in list(self._outbox[pid].items()):
                if t not in self._auth_acked[pid]:
                    self.channel.send(self.tick, pid, "authority", pkt.to_dict(), allow_drop=False)
                    self.total_retransmits += 1

        while waited < max_wait_ticks:
            waited += 1
            now = self.tick + waited

            # 権威側受信
            for src, _dst, payload in self.channel.drain(now, dst="authority"):
                pkt = InputPacket.from_dict(payload)
                if pkt.peer_id != src:
                    continue
                self._auth_acked[pkt.peer_id].add(pkt.tick)
                self._outbox[pkt.peer_id].pop(pkt.tick, None)
                self._deliver_to_node(self.authority, pkt)
                for other in self.peer_ids:
                    if other != pkt.peer_id and other not in self.disconnected_peers:
                        self.channel.send(now, "authority", other, pkt.to_dict(), allow_drop=False)

            # 権威側の確定前進
            new_conf = self._next_confirmed_tick_for_authority()
            if new_conf > self.authority.confirmed_tick:
                self.authority.confirm_up_to(new_conf)

            # 各接続端末へ権威入力で不足分を補完配信（ドロップされた中継対策）
            for pid in self.peer_ids:
                if pid in self.disconnected_peers:
                    continue
                node = self.peers[pid]
                for _src, _dst, payload in self.channel.drain(now, dst=pid):
                    if isinstance(payload, dict) and payload.get("_kind") == "confirm":
                        continue
                    pkt = InputPacket.from_dict(payload)
                    self._deliver_to_node(node, pkt)
                # 未到着分があれば権威の受信済み入力から信頼補完
                for t in range(1, self.authority.confirmed_tick + 1):
                    auth_row = self.authority.received_inputs.get(t, {})
                    node_row = node.received_inputs.get(t, {})
                    for src_pid, auth_pkt in auth_row.items():
                        if src_pid not in node_row:
                            self._deliver_to_node(node, auth_pkt)
                node.confirm_up_to(
                    self.authority.confirmed_tick,
                    require_inputs=True,
                    frozen_by_tick=self._disconnected_freeze_ticks,
                )

            if self.authority.confirmed_tick >= self.tick and self.all_converged(include_disconnected=False):
                break
        return waited

    def all_converged(self, *, include_disconnected: bool = True) -> bool:
        target_hash = self.authority.state_hash()
        target_rng = self.authority.rng_hash()
        target_events = self.authority.event_signature()
        for pid in self.peer_ids:
            if not include_disconnected and pid in self.disconnected_peers:
                continue
            node = self.peers[pid]
            if node.state_hash() != target_hash:
                return False
            if node.rng_hash() != target_rng:
                return False
            if node.event_signature() != target_events:
                return False
        return True

    def summary(self) -> dict[str, Any]:
        return {
            "tick": self.tick,
            "confirmed_tick": self.authority.confirmed_tick,
            "state": self.authority.sim.rules.state,
            "all_converged": self.all_converged(),
            "authority_hash": self.authority.state_hash(),
            "peer_hashes": {pid: self.peers[pid].state_hash() for pid in self.peer_ids},
            "authority_rollbacks": self.authority.rollback_count,
            "peer_rollbacks": {pid: self.peers[pid].rollback_count for pid in self.peer_ids},
            "max_rollback_depth": max(
                [self.authority.max_rollback_depth] + [p.max_rollback_depth for p in self.peers.values()]
            ),
            "unconfirmed_dispatches": (
                self.authority.unconfirmed_dispatch_count
                + sum(p.unconfirmed_dispatch_count for p in self.peers.values())
            ),
            "duplicate_dispatches": (
                self.authority.duplicate_dispatch_count
                + sum(p.duplicate_dispatch_count for p in self.peers.values())
            ),
            "total_retransmits": self.total_retransmits,
            "rejected_packets": (
                self.authority.rejected_packets + sum(p.rejected_packets for p in self.peers.values())
            ),
            "stale_packets_rejected": (
                self.authority.stale_packets_rejected + sum(p.stale_packets_rejected for p in self.peers.values())
            ),
            "snapshot_transfers": list(self.snapshot_transfers),
            "channel_stats": dict(self.channel.stats),
        }
