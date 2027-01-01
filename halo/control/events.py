# Copyright (c) 2026 Lida
"""イベント二重処理防止（VS04）。

1刻み単位のトランザクション（TickTransaction）で出力を仮置きし、
commit() で確定・rollback() で破棄する。確定済み出力（Effect）は
世代番号を含む一意キー EffectKey=(scene_gen, tick, source_id, seq) で管理し、
再試行・snapshot/restore 後・場面切替後の遅延送信でも重複発音・重複VFXを 0 件にする。

OS 非依存・標準ライブラリのみ。
"""
from __future__ import annotations

import copy
from dataclasses import dataclass
import json
from typing import Any, Callable


def _check_nonneg_int(value: Any, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"{name} は 0 以上の整数が必要です: {value!r}")
    return value


def _check_nonempty_str(value: Any, name: str) -> str:
    if not isinstance(value, str) or not value:
        raise ValueError(f"{name} は空でない文字列が必要です: {value!r}")
    return value


def _json_copy(value: Any, name: str = "payload") -> Any:
    """JSON 互換であることを検証し、参照共有を切った深いコピーを返す。"""
    try:
        encoded = json.dumps(value, ensure_ascii=False, allow_nan=False)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} は JSON 互換（有限値・関数/GPU参照なし）である必要があります: {exc}") from exc
    return json.loads(encoded)


@dataclass(frozen=True)
class EffectKey:
    """確定済み出力を一意に識別するキー（場面世代・刻み・発生源ID・連番）。"""

    scene_gen: int
    tick: int
    source_id: str
    seq: int

    def __post_init__(self):
        _check_nonneg_int(self.scene_gen, "EffectKey.scene_gen")
        _check_nonneg_int(self.tick, "EffectKey.tick")
        _check_nonempty_str(self.source_id, "EffectKey.source_id")
        _check_nonneg_int(self.seq, "EffectKey.seq")

    def to_tuple(self) -> tuple[int, int, str, int]:
        return (self.scene_gen, self.tick, self.source_id, self.seq)

    def to_list(self) -> list[Any]:
        return [self.scene_gen, self.tick, self.source_id, self.seq]

    @classmethod
    def from_list(cls, raw: Any) -> "EffectKey":
        if not isinstance(raw, (list, tuple)) or len(raw) != 4:
            raise ValueError(f"EffectKey は長さ 4 の配列が必要です: {raw!r}")
        return cls(scene_gen=raw[0], tick=raw[1], source_id=raw[2], seq=raw[3])


@dataclass(frozen=True)
class Effect:
    """確定済みの単一イベント出力（音・VFX・通知・遷移等）。"""

    key: EffectKey
    kind: str
    payload: dict[str, Any]

    def __post_init__(self):
        if not isinstance(self.key, EffectKey):
            raise ValueError("Effect.key は EffectKey が必要です")
        _check_nonempty_str(self.kind, "Effect.kind")
        if not isinstance(self.payload, dict):
            raise ValueError(f"Effect.payload は dict が必要です: {type(self.payload).__name__}")

    def to_dict(self) -> dict[str, Any]:
        return {
            "key": self.key.to_list(),
            "kind": self.kind,
            "payload": copy.deepcopy(self.payload),
        }

    @classmethod
    def from_dict(cls, raw: Any) -> "Effect":
        if not isinstance(raw, dict):
            raise ValueError(f"Effect は dict が必要です: {raw!r}")
        if not {"key", "kind", "payload"}.issubset(raw.keys()):
            raise ValueError(f"Effect に必須キーが不足しています: {raw!r}")
        return cls(
            key=EffectKey.from_list(raw["key"]),
            kind=raw["kind"],
            payload=_json_copy(raw["payload"], "Effect.payload"),
        )


class TickTransaction:
    """1刻み内の出力を仮置きし、commit/rollback を保証するトランザクション。

    with 文で抜けた際に commit() されていなければ自動で rollback() する。
    """

    def __init__(self, bus: "EventBus", tick: int, scene_gen: int):
        self._bus = bus
        self.tick = _check_nonneg_int(tick, "tick")
        self.scene_gen = _check_nonneg_int(scene_gen, "scene_gen")
        self._start_seq = bus._seq
        self._staged: list[Effect] = []
        self._closed = False
        self.committed = False
        self.rolled_back = False

    @property
    def staged_count(self) -> int:
        return len(self._staged)

    @property
    def staged(self) -> tuple[Effect, ...]:
        return tuple(self._staged)

    def _ensure_open(self) -> None:
        if self._closed:
            state = "committed" if self.committed else "rolled_back"
            raise RuntimeError(f"終了済みトランザクション ({state}) は操作できません")

    def stage(self, kind: str, source_id: str, payload: dict[str, Any] | None = None) -> Effect:
        """出力を仮置きする（commit されるまで EventBus.pending には入らない）。"""
        self._ensure_open()
        _check_nonempty_str(kind, "kind")
        _check_nonempty_str(source_id, "source_id")
        clean_payload = {} if payload is None else _json_copy(payload, f"payload({kind})")
        if not isinstance(clean_payload, dict):
            raise ValueError(f"payload({kind}) は dict が必要です: {type(clean_payload).__name__}")
        seq = self._bus._next_seq()
        key = EffectKey(self.scene_gen, self.tick, source_id, seq)
        eff = Effect(key=key, kind=kind, payload=clean_payload)
        self._staged.append(eff)
        return eff

    def commit(self) -> list[Effect]:
        """仮置きした出力をすべて確定して EventBus.pending へ追加する。"""
        self._ensure_open()
        if self.scene_gen != self._bus.scene_gen:
            self._staged.clear()
            self._closed = True
            self.rolled_back = True
            self._bus._rejected_stale += 1
            raise RuntimeError(
                f"旧世代のトランザクションは確定できません (tx={self.scene_gen}, current={self._bus.scene_gen})"
            )
        committed = list(self._staged)
        self._bus._append_committed(committed)
        self._staged.clear()
        self._closed = True
        self.committed = True
        return committed

    def rollback(self) -> int:
        """仮置きした出力を全破棄し、採番位置も開始時へ巻き戻す。"""
        if self._closed:
            return 0
        dropped = len(self._staged)
        self._staged.clear()
        # 同じ世代のままなら再試行時のキー再現性のため連番を戻す
        if self.scene_gen == self._bus.scene_gen:
            self._bus._seq = self._start_seq
        self._closed = True
        self.rolled_back = True
        return dropped

    def __enter__(self) -> "TickTransaction":
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> bool:
        if not self._closed:
            self.rollback()
        return False


class EventBus:
    """世代・一意キー・送信済み集合・JSON snapshot/restore を備えたイベントバス。"""

    def __init__(self, scene_gen: int = 0):
        self.scene_gen: int = _check_nonneg_int(scene_gen, "scene_gen")
        self._seq: int = 0
        self.sent_keys: set[EffectKey] = set()
        self._pending_keys: set[EffectKey] = set()
        self.pending: list[Effect] = []
        self._discarded_on_gen_change: int = 0
        self._rejected_stale: int = 0
        self._suppressed_duplicates: int = 0

    @property
    def seq(self) -> int:
        return self._seq

    @property
    def stats(self) -> dict[str, int]:
        return {
            "scene_gen": self.scene_gen,
            "seq": self._seq,
            "pending": len(self.pending),
            "sent": len(self.sent_keys),
            "discarded_on_gen_change": self._discarded_on_gen_change,
            "rejected_stale": self._rejected_stale,
            "suppressed_duplicates": self._suppressed_duplicates,
        }

    def _next_seq(self) -> int:
        val = self._seq
        self._seq += 1
        return val

    def _append_committed(self, effects: list[Effect]) -> None:
        for eff in effects:
            if eff.key in self.sent_keys or eff.key in self._pending_keys:
                self._suppressed_duplicates += 1
                continue
            self.pending.append(eff)
            self._pending_keys.add(eff.key)

    def begin_tick(self, tick: int) -> TickTransaction:
        """指定刻みの出力トランザクションを開始する。"""
        return TickTransaction(self, tick=tick, scene_gen=self.scene_gen)

    def advance_generation(self) -> int:
        """場面切替時に世代番号を進め、旧世代の未送信予約を全破棄する。"""
        self._discarded_on_gen_change += len(self.pending)
        self.pending.clear()
        self._pending_keys.clear()
        self.scene_gen += 1
        return self.scene_gen

    def is_sent(self, key: EffectKey) -> bool:
        return key in self.sent_keys

    def dispatch_effect(self, effect: Effect, sink: Callable[[Effect], Any]) -> bool:
        """単一の確定済み Effect を検証付きで送信する（遅延到着・旧世代・重複を遮断）。"""
        if not isinstance(effect, Effect):
            raise ValueError("effect は Effect が必要です")
        if effect.key.scene_gen != self.scene_gen:
            self._rejected_stale += 1
            return False
        if effect.key in self.sent_keys:
            self._suppressed_duplicates += 1
            return False
        sink(effect)
        self.sent_keys.add(effect.key)
        return True

    def dispatch(self, sink: Callable[[Effect], Any]) -> list[Effect]:
        """pending の確定済み出力を順序通りに 1 回だけ sink へ送信する。

        sink が例外を送出した場合、その Effect および後続は pending に残り、
        既に送信成功した Effect は sent_keys に記録済みのままなので再試行でも重複しない。
        """
        sent_now: list[Effect] = []
        remaining: list[Effect] = []
        failed = False
        for eff in self.pending:
            if failed:
                remaining.append(eff)
                continue
            if eff.key.scene_gen != self.scene_gen:
                self._rejected_stale += 1
                self._pending_keys.discard(eff.key)
                continue
            if eff.key in self.sent_keys:
                self._suppressed_duplicates += 1
                self._pending_keys.discard(eff.key)
                continue
            try:
                sink(eff)
            except Exception:
                failed = True
                remaining.append(eff)
                continue
            self.sent_keys.add(eff.key)
            self._pending_keys.discard(eff.key)
            sent_now.append(eff)
        self.pending = remaining
        return sent_now

    def replay_pending(self, effects: list[Effect]) -> int:
        """復元後の再試行検証用に確定済み Effect を再投入する（重複キーは送信時に遮断）。"""
        added = 0
        for eff in effects:
            if not isinstance(eff, Effect):
                raise ValueError("effects の要素は Effect が必要です")
            if eff.key.scene_gen != self.scene_gen:
                self._rejected_stale += 1
                continue
            if eff.key in self.sent_keys or eff.key in self._pending_keys:
                self._suppressed_duplicates += 1
                continue
            self.pending.append(eff)
            self._pending_keys.add(eff.key)
            added += 1
        return added

    def snapshot(self) -> dict[str, Any]:
        """JSON 互換の状態スナップショットを返す（関数・GPU参照を含まない）。"""
        sorted_sent = sorted(
            (k.to_list() for k in self.sent_keys),
            key=lambda x: (x[0], x[1], x[2], x[3]),
        )
        return {
            "scene_gen": self.scene_gen,
            "seq": self._seq,
            "sent_keys": sorted_sent,
            "pending": [eff.to_dict() for eff in self.pending],
        }

    def restore(self, data: dict[str, Any]) -> None:
        """snapshot() で保存した JSON 辞書から状態を完全復元する。"""
        if not isinstance(data, dict):
            raise ValueError(f"EventBus snapshot は dict が必要です: {type(data).__name__}")
        for req in ("scene_gen", "seq", "sent_keys", "pending"):
            if req not in data:
                raise ValueError(f"EventBus snapshot に必須キー '{req}' がありません")
        scene_gen = _check_nonneg_int(data["scene_gen"], "snapshot.scene_gen")
        seq = _check_nonneg_int(data["seq"], "snapshot.seq")
        if not isinstance(data["sent_keys"], list):
            raise ValueError("snapshot.sent_keys は list が必要です")
        if not isinstance(data["pending"], list):
            raise ValueError("snapshot.pending は list が必要です")
        sent_keys = {EffectKey.from_list(k) for k in data["sent_keys"]}
        pending = [Effect.from_dict(e) for e in data["pending"]]
        pending_keys = {e.key for e in pending}

        self.scene_gen = scene_gen
        self._seq = seq
        self.sent_keys = sent_keys
        self.pending = pending
        self._pending_keys = pending_keys
