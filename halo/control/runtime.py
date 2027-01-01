# Copyright (c) 2026 Lida
"""決定論的並行処理・中止・時間基準ランタイム（VS03）。

特徴:
- 基準刻みは整数 `TICK_HZ = 120`（浮動小数点の累積誤差ゼロ）。
- 映像フレーム（24/30/60fps）・音声標本（48kHz 等）は `Fraction` で厳密整数換算。
- 同刻み競合は `(priority, order, id)` で一意に決定（スレッド速度・実行順に非依存）。
- `snapshot()` / `restore()` は100% JSON互換で、中断・再開後の結果とトレースが連続実行と完全一致。
"""
from __future__ import annotations

import copy
from fractions import Fraction
from typing import Iterable

TICK_HZ = 120

PENDING = "PENDING"
RUNNING = "RUNNING"
COMPLETED = "COMPLETED"
CANCELLED = "CANCELLED"
FAILED = "FAILED"
TERMINAL_STATES = frozenset((COMPLETED, CANCELLED, FAILED))


def _check_nonneg_int(val, name: str) -> int:
    if not isinstance(val, int) or isinstance(val, bool) or val < 0:
        raise ValueError(f"{name}: 0以上の整数が必要です（値: {val!r}）")
    return val


def _check_pos_int(val, name: str) -> int:
    if not isinstance(val, int) or isinstance(val, bool) or val <= 0:
        raise ValueError(f"{name}: 正の整数が必要です（値: {val!r}）")
    return val


def frame_to_tick(frame: int, fps: int = 24) -> int:
    """映像コマ番号 -> 基準整数 tick（累積誤差なしの有理数換算）。"""
    f = _check_nonneg_int(frame, "frame")
    hz = _check_pos_int(fps, "fps")
    return int(round(Fraction(f * TICK_HZ, hz)))


def tick_to_frame(tick: int, fps: int = 24) -> int:
    """基準整数 tick -> 映像コマ番号（累積誤差なしの有理数換算）。"""
    t = _check_nonneg_int(tick, "tick")
    hz = _check_pos_int(fps, "fps")
    return int(round(Fraction(t * hz, TICK_HZ)))


def tick_to_samples(tick: int, sr: int = 48000) -> int:
    """基準整数 tick -> 音声サンプル位置（48kHz では 1 tick = 400 samples 厳密整数）。"""
    t = _check_nonneg_int(tick, "tick")
    rate = _check_pos_int(sr, "sr")
    return int(round(Fraction(t * rate, TICK_HZ)))


class Task:
    """決定論的ステートマシンを持つ1タスク。"""

    def __init__(
        self,
        id: str,
        *,
        duration_ticks: int | None = None,
        complete_when: str | None = None,
        priority: int = 0,
        order: int = 0,
        payload: dict | None = None,
        scope_id: str | None = None,
    ):
        if not isinstance(id, str) or not id.strip():
            raise ValueError(f"Task.id: 空でない文字列が必要です（値: {id!r}）")
        if duration_ticks is not None:
            _check_nonneg_int(duration_ticks, f"Task[{id}].duration_ticks")
        if complete_when is not None and (not isinstance(complete_when, str) or not complete_when):
            raise ValueError(f"Task[{id}].complete_when: 空でない文字列が必要です")
        if not isinstance(priority, int) or isinstance(priority, bool):
            raise ValueError(f"Task[{id}].priority: 整数が必要です")
        if not isinstance(order, int) or isinstance(order, bool):
            raise ValueError(f"Task[{id}].order: 整数が必要です")
        self.id = id
        self.duration_ticks = duration_ticks
        self.complete_when = complete_when
        self.priority = priority
        self.order = order
        self.payload = copy.deepcopy(payload) if payload is not None else {}
        self.scope_id = scope_id
        self.state = PENDING
        self.started_tick: int | None = None
        self.ended_tick: int | None = None
        self.elapsed_ticks: int = 0
        self.result = None
        self.reason: str | None = None

    @property
    def is_done(self) -> bool:
        return self.state in TERMINAL_STATES

    def sort_key(self) -> tuple[int, int, str]:
        return (self.priority, self.order, self.id)

    def to_dict(self) -> dict:
        return {
            "id": self.id,
            "duration_ticks": self.duration_ticks,
            "complete_when": self.complete_when,
            "priority": self.priority,
            "order": self.order,
            "payload": copy.deepcopy(self.payload),
            "scope_id": self.scope_id,
            "state": self.state,
            "started_tick": self.started_tick,
            "ended_tick": self.ended_tick,
            "elapsed_ticks": self.elapsed_ticks,
            "result": copy.deepcopy(self.result),
            "reason": self.reason,
        }

    @classmethod
    def from_dict(cls, data: dict) -> "Task":
        t = cls(
            id=data["id"],
            duration_ticks=data.get("duration_ticks"),
            complete_when=data.get("complete_when"),
            priority=data.get("priority", 0),
            order=data.get("order", 0),
            payload=data.get("payload"),
            scope_id=data.get("scope_id"),
        )
        t.state = data.get("state", PENDING)
        t.started_tick = data.get("started_tick")
        t.ended_tick = data.get("ended_tick")
        t.elapsed_ticks = int(data.get("elapsed_ticks", 0))
        t.result = copy.deepcopy(data.get("result"))
        t.reason = data.get("reason")
        return t


class _BaseGroup:
    kind: str = "group"

    def __init__(self, id: str, task_ids: Iterable[str], *, scope_id: str | None = None):
        if not isinstance(id, str) or not id.strip():
            raise ValueError(f"Group.id: 空でない文字列が必要です（値: {id!r}）")
        ids = list(task_ids)
        if not ids:
            raise ValueError(f"Group[{id}]: task_ids は1件以上必要です")
        if len(ids) != len(set(ids)):
            raise ValueError(f"Group[{id}]: task_ids に重複があります")
        self.id = id
        self.task_ids = ids
        self.scope_id = scope_id
        self.state = RUNNING
        self.ended_tick: int | None = None
        self.reason: str | None = None

    @property
    def is_done(self) -> bool:
        return self.state in TERMINAL_STATES

    def to_dict(self) -> dict:
        return {
            "kind": self.kind,
            "id": self.id,
            "task_ids": list(self.task_ids),
            "scope_id": self.scope_id,
            "state": self.state,
            "ended_tick": self.ended_tick,
            "reason": self.reason,
        }


class SyncGroup(_BaseGroup):
    """全子タスクの完了を待ち、指定順の結果辞書/リストを返すグループ。"""

    kind = "sync"

    def __init__(self, id: str, task_ids: Iterable[str], *, scope_id: str | None = None):
        super().__init__(id, task_ids, scope_id=scope_id)
        self.ordered_results: list[dict] = []

    def to_dict(self) -> dict:
        d = super().to_dict()
        d["ordered_results"] = copy.deepcopy(self.ordered_results)
        return d

    @classmethod
    def from_dict(cls, data: dict) -> "SyncGroup":
        g = cls(data["id"], data["task_ids"], scope_id=data.get("scope_id"))
        g.state = data.get("state", RUNNING)
        g.ended_tick = data.get("ended_tick")
        g.reason = data.get("reason")
        g.ordered_results = copy.deepcopy(data.get("ordered_results", []))
        return g


class RaceGroup(_BaseGroup):
    """先着1件を採用し、残りの未完子を即時中止するグループ（同刻みは priority, order, id 順）。"""

    kind = "race"

    def __init__(self, id: str, task_ids: Iterable[str], *, scope_id: str | None = None):
        super().__init__(id, task_ids, scope_id=scope_id)
        self.winner_id: str | None = None
        self.winner_result = None

    def to_dict(self) -> dict:
        d = super().to_dict()
        d["winner_id"] = self.winner_id
        d["winner_result"] = copy.deepcopy(self.winner_result)
        return d

    @classmethod
    def from_dict(cls, data: dict) -> "RaceGroup":
        g = cls(data["id"], data["task_ids"], scope_id=data.get("scope_id"))
        g.state = data.get("state", RUNNING)
        g.ended_tick = data.get("ended_tick")
        g.reason = data.get("reason")
        g.winner_id = data.get("winner_id")
        g.winner_result = copy.deepcopy(data.get("winner_result"))
        return g


class RushGroup(_BaseGroup):
    """先着で次段へ進み（advanced=True）、残りは親終了まで継続・親終了時に未完子を自動中止。"""

    kind = "rush"

    def __init__(
        self,
        id: str,
        task_ids: Iterable[str],
        *,
        scope_id: str | None = None,
        parent_duration_ticks: int | None = None,
        parent_signal: str | None = None,
    ):
        super().__init__(id, task_ids, scope_id=scope_id)
        if parent_duration_ticks is not None:
            _check_nonneg_int(parent_duration_ticks, f"RushGroup[{id}].parent_duration_ticks")
        self.parent_duration_ticks = parent_duration_ticks
        self.parent_signal = parent_signal
        self.elapsed_ticks: int = 0
        self.advanced: bool = False
        self.first_winner_id: str | None = None
        self.first_result = None

    def to_dict(self) -> dict:
        d = super().to_dict()
        d["parent_duration_ticks"] = self.parent_duration_ticks
        d["parent_signal"] = self.parent_signal
        d["elapsed_ticks"] = self.elapsed_ticks
        d["advanced"] = bool(self.advanced)
        d["first_winner_id"] = self.first_winner_id
        d["first_result"] = copy.deepcopy(self.first_result)
        return d

    @classmethod
    def from_dict(cls, data: dict) -> "RushGroup":
        g = cls(
            data["id"],
            data["task_ids"],
            scope_id=data.get("scope_id"),
            parent_duration_ticks=data.get("parent_duration_ticks"),
            parent_signal=data.get("parent_signal"),
        )
        g.state = data.get("state", RUNNING)
        g.ended_tick = data.get("ended_tick")
        g.reason = data.get("reason")
        g.elapsed_ticks = int(data.get("elapsed_ticks", 0))
        g.advanced = bool(data.get("advanced", False))
        g.first_winner_id = data.get("first_winner_id")
        g.first_result = copy.deepcopy(data.get("first_result"))
        return g


class BranchScope:
    """親スコープに紐づく子タスク・子グループ・子スコープの管理境界。"""

    def __init__(
        self,
        id: str,
        *,
        parent_scope: str | None = None,
        task_ids: Iterable[str] = (),
        group_ids: Iterable[str] = (),
    ):
        if not isinstance(id, str) or not id.strip():
            raise ValueError(f"BranchScope.id: 空でない文字列が必要です（値: {id!r}）")
        self.id = id
        self.parent_scope = parent_scope
        self.task_ids = list(task_ids)
        self.group_ids = list(group_ids)
        self.state = RUNNING
        self.ended_tick: int | None = None
        self.reason: str | None = None

    @property
    def is_done(self) -> bool:
        return self.state in TERMINAL_STATES

    def to_dict(self) -> dict:
        return {
            "id": self.id,
            "parent_scope": self.parent_scope,
            "task_ids": list(self.task_ids),
            "group_ids": list(self.group_ids),
            "state": self.state,
            "ended_tick": self.ended_tick,
            "reason": self.reason,
        }

    @classmethod
    def from_dict(cls, data: dict) -> "BranchScope":
        sc = cls(
            data["id"],
            parent_scope=data.get("parent_scope"),
            task_ids=data.get("task_ids", ()),
            group_ids=data.get("group_ids", ()),
        )
        sc.state = data.get("state", RUNNING)
        sc.ended_tick = data.get("ended_tick")
        sc.reason = data.get("reason")
        return sc


def _group_from_dict(data: dict) -> _BaseGroup:
    kind = data.get("kind")
    if kind == "sync":
        return SyncGroup.from_dict(data)
    if kind == "race":
        return RaceGroup.from_dict(data)
    if kind == "rush":
        return RushGroup.from_dict(data)
    raise ValueError(f"未知のグループ種別です: {kind!r}")


class Runtime:
    """120Hz 整数刻み・決定論的並行ランタイム（JSON スナップショット完全復元対応）。"""

    def __init__(self, *, tick_hz: int = TICK_HZ):
        self.tick_hz = _check_pos_int(tick_hz, "tick_hz")
        self.tick: int = 0
        self.tasks: dict[str, Task] = {}
        self.groups: dict[str, _BaseGroup] = {}
        self.scopes: dict[str, BranchScope] = {}
        self.signals: dict[str, object] = {}
        self.events: list[dict] = []
        self._seq: int = 0

    def _emit(
        self,
        kind: str,
        *,
        task_id: str | None = None,
        group_id: str | None = None,
        scope_id: str | None = None,
        detail: dict | None = None,
    ) -> dict:
        ev = {
            "seq": self._seq,
            "tick": self.tick,
            "kind": kind,
            "task_id": task_id,
            "group_id": group_id,
            "scope_id": scope_id,
            "detail": copy.deepcopy(detail) if detail is not None else {},
        }
        self._seq += 1
        self.events.append(ev)
        return ev

    def add_scope(self, scope: BranchScope) -> BranchScope:
        if scope.id in self.scopes:
            raise ValueError(f"スコープID '{scope.id}' が重複しています")
        if scope.parent_scope is not None and scope.parent_scope not in self.scopes:
            raise ValueError(f"親スコープ '{scope.parent_scope}' が存在しません")
        self.scopes[scope.id] = scope
        return scope

    def add_task(self, task: Task) -> Task:
        if task.id in self.tasks:
            raise ValueError(f"タスクID '{task.id}' が重複しています")
        if task.scope_id is not None:
            if task.scope_id not in self.scopes:
                raise ValueError(f"スコープ '{task.scope_id}' が存在しません")
            sc = self.scopes[task.scope_id]
            if task.id not in sc.task_ids:
                sc.task_ids.append(task.id)
        self.tasks[task.id] = task
        return task

    def add_group(self, group: _BaseGroup) -> _BaseGroup:
        if group.id in self.groups:
            raise ValueError(f"グループID '{group.id}' が重複しています")
        for tid in group.task_ids:
            if tid not in self.tasks:
                raise ValueError(f"Group[{group.id}]: タスク '{tid}' が存在しません")
        if group.scope_id is not None:
            if group.scope_id not in self.scopes:
                raise ValueError(f"スコープ '{group.scope_id}' が存在しません")
            sc = self.scopes[group.scope_id]
            if group.id not in sc.group_ids:
                sc.group_ids.append(group.id)
        self.groups[group.id] = group
        return group

    def emit_signal(self, key: str, value=True) -> None:
        if not isinstance(key, str) or not key:
            raise ValueError(f"signal key は空でない文字列が必要です（値: {key!r}）")
        self.signals[key] = copy.deepcopy(value)

    def clear_signal(self, key: str) -> None:
        self.signals.pop(key, None)

    def _start_task(self, t: Task) -> None:
        if t.state == PENDING:
            t.state = RUNNING
            t.started_tick = self.tick
            self._emit("task_started", task_id=t.id, scope_id=t.scope_id)

    def _notify_task_completed(self, task: Task) -> None:
        """タスク完了直後に RaceGroup の敗者を即時中止し、RushGroup の先着前進を確定する。"""
        for gid in sorted(self.groups):
            g = self.groups[gid]
            if g.is_done or task.id not in g.task_ids:
                continue
            if isinstance(g, RaceGroup):
                g.winner_id = task.id
                g.winner_result = copy.deepcopy(task.result)
                ordered_children = sorted(
                    (self.tasks[tid] for tid in g.task_ids),
                    key=lambda t: t.sort_key(),
                )
                for other in ordered_children:
                    if other.id != task.id and not other.is_done:
                        self.cancel_task(other.id, reason="race_lost")
                g.state = COMPLETED
                g.ended_tick = self.tick
                self._emit(
                    "group_completed",
                    group_id=g.id,
                    scope_id=g.scope_id,
                    detail={"kind": g.kind, "winner_id": task.id},
                )
            elif isinstance(g, RushGroup) and not g.advanced:
                g.advanced = True
                g.first_winner_id = task.id
                g.first_result = copy.deepcopy(task.result)
                self._emit(
                    "rush_advanced",
                    group_id=g.id,
                    scope_id=g.scope_id,
                    detail={"winner_id": task.id},
                )

    def complete_task(self, task_id: str, result=None) -> bool:
        if task_id not in self.tasks:
            raise ValueError(f"タスク '{task_id}' が存在しません")
        t = self.tasks[task_id]
        if t.is_done:
            return False
        if t.state == PENDING:
            self._start_task(t)
        t.state = COMPLETED
        t.ended_tick = self.tick
        t.result = copy.deepcopy(result) if result is not None else self.signals.get(t.complete_when) if t.complete_when else None
        self._emit("task_completed", task_id=t.id, scope_id=t.scope_id, detail={"result": t.result})
        self._notify_task_completed(t)
        return True

    def cancel_task(self, task_id: str, reason: str = "cancelled") -> bool:
        if task_id not in self.tasks:
            raise ValueError(f"タスク '{task_id}' が存在しません")
        t = self.tasks[task_id]
        if t.is_done:
            return False
        t.state = CANCELLED
        t.ended_tick = self.tick
        t.reason = reason
        self._emit("task_cancelled", task_id=t.id, scope_id=t.scope_id, detail={"reason": reason})
        return True

    def fail_task(self, task_id: str, reason: str = "error") -> bool:
        if task_id not in self.tasks:
            raise ValueError(f"タスク '{task_id}' が存在しません")
        t = self.tasks[task_id]
        if t.is_done:
            return False
        t.state = FAILED
        t.ended_tick = self.tick
        t.reason = reason
        self._emit("task_failed", task_id=t.id, scope_id=t.scope_id, detail={"reason": reason})
        return True

    def finish_group(self, group_id: str, reason: str = "parent_ended") -> bool:
        """RushGroup 等の親終了を確定させ、残っている未完子をすべて自動中止する。"""
        if group_id not in self.groups:
            raise ValueError(f"グループ '{group_id}' が存在しません")
        g = self.groups[group_id]
        if g.is_done:
            return False
        for tid in sorted(g.task_ids, key=lambda x: self.tasks[x].sort_key()):
            if not self.tasks[tid].is_done:
                self.cancel_task(tid, reason=reason)
        g.state = COMPLETED if (isinstance(g, RushGroup) and g.advanced) else CANCELLED
        g.ended_tick = self.tick
        g.reason = reason
        self._emit(
            "group_completed" if g.state == COMPLETED else "group_cancelled",
            group_id=g.id,
            scope_id=g.scope_id,
            detail={"kind": g.kind, "reason": reason},
        )
        return True

    def close_scope(self, scope_id: str, reason: str = "scope_closed", *, state: str = CANCELLED) -> list[str]:
        """スコープを終了し、配下の子スコープ・未完グループ・未完タスクを全中止する。"""
        if scope_id not in self.scopes:
            raise ValueError(f"スコープ '{scope_id}' が存在しません")
        sc = self.scopes[scope_id]
        cancelled_tasks: list[str] = []
        # 子スコープを先に再帰的に閉じる
        for child_id in sorted(self.scopes):
            child = self.scopes[child_id]
            if child.parent_scope == scope_id and not child.is_done:
                cancelled_tasks.extend(self.close_scope(child_id, reason=reason, state=CANCELLED))
        # 配下の未完タスクを (priority, order, id) 順で中止
        for tid in sorted(sc.task_ids, key=lambda x: self.tasks[x].sort_key()):
            if self.cancel_task(tid, reason=reason):
                cancelled_tasks.append(tid)
        # 配下の未完グループを閉じる
        for gid in sorted(sc.group_ids):
            g = self.groups[gid]
            if not g.is_done:
                for tid in sorted(g.task_ids, key=lambda x: self.tasks[x].sort_key()):
                    if self.cancel_task(tid, reason=reason):
                        cancelled_tasks.append(tid)
                g.state = CANCELLED
                g.ended_tick = self.tick
                g.reason = reason
                self._emit("group_cancelled", group_id=g.id, scope_id=sc.id, detail={"kind": g.kind, "reason": reason})
        if not sc.is_done:
            sc.state = state
            sc.ended_tick = self.tick
            sc.reason = reason
            ev_kind = "scope_completed" if state == COMPLETED else "scope_cancelled"
            self._emit(ev_kind, scope_id=sc.id, detail={"reason": reason, "cancelled_tasks": cancelled_tasks})
        return cancelled_tasks

    def _evaluate_groups(self) -> None:
        for gid in sorted(self.groups):
            g = self.groups[gid]
            if g.is_done:
                continue
            children = [self.tasks[tid] for tid in g.task_ids]
            ordered_children = sorted(children, key=lambda t: t.sort_key())

            if isinstance(g, SyncGroup):
                if all(t.is_done for t in children):
                    g.ordered_results = [
                        {
                            "id": t.id,
                            "state": t.state,
                            "result": copy.deepcopy(t.result),
                            "ended_tick": t.ended_tick,
                            "reason": t.reason,
                        }
                        for t in children
                    ]
                    if all(t.state == COMPLETED for t in children):
                        g.state = COMPLETED
                        kind = "group_completed"
                    elif any(t.state == FAILED for t in children):
                        g.state = FAILED
                        kind = "group_cancelled"
                    else:
                        g.state = CANCELLED
                        kind = "group_cancelled"
                    g.ended_tick = self.tick
                    self._emit(kind, group_id=g.id, scope_id=g.scope_id, detail={"kind": g.kind})

            elif isinstance(g, RaceGroup):
                # 完了候補のうち (priority, order, id) が最小の1件を勝者として決定
                winners = [t for t in ordered_children if t.state == COMPLETED]
                if winners:
                    win = winners[0]
                    g.winner_id = win.id
                    g.winner_result = copy.deepcopy(win.result)
                    for other in ordered_children:
                        if other.id != win.id and not other.is_done:
                            self.cancel_task(other.id, reason="race_lost")
                    g.state = COMPLETED
                    g.ended_tick = self.tick
                    self._emit(
                        "group_completed",
                        group_id=g.id,
                        scope_id=g.scope_id,
                        detail={"kind": g.kind, "winner_id": win.id},
                    )
                elif all(t.is_done for t in children):
                    g.state = FAILED if any(t.state == FAILED for t in children) else CANCELLED
                    g.ended_tick = self.tick
                    self._emit("group_cancelled", group_id=g.id, scope_id=g.scope_id, detail={"kind": g.kind})

            elif isinstance(g, RushGroup):
                g.elapsed_ticks += 1
                if not g.advanced:
                    winners = [t for t in ordered_children if t.state == COMPLETED]
                    if winners:
                        win = winners[0]
                        g.advanced = True
                        g.first_winner_id = win.id
                        g.first_result = copy.deepcopy(win.result)
                        self._emit(
                            "rush_advanced",
                            group_id=g.id,
                            scope_id=g.scope_id,
                            detail={"winner_id": win.id},
                        )
                parent_ended = (
                    (g.parent_duration_ticks is not None and g.elapsed_ticks >= g.parent_duration_ticks)
                    or (g.parent_signal is not None and g.parent_signal in self.signals)
                )
                if parent_ended:
                    self.finish_group(g.id, reason="rush_parent_ended")
                elif all(t.is_done for t in children):
                    g.state = COMPLETED if g.advanced else CANCELLED
                    g.ended_tick = self.tick
                    self._emit(
                        "group_completed" if g.state == COMPLETED else "group_cancelled",
                        group_id=g.id,
                        scope_id=g.scope_id,
                        detail={"kind": g.kind, "first_winner_id": g.first_winner_id},
                    )

    def step(self, ticks: int = 1) -> list[dict]:
        """基準刻みを ticks 回進め、新しく発生したイベント列を返す。"""
        n = _check_nonneg_int(ticks, "ticks")
        start_idx = len(self.events)
        for _ in range(n):
            self.tick += 1
            ordered = sorted(self.tasks.values(), key=lambda t: t.sort_key())
            for t in ordered:
                if t.is_done:
                    continue
                if t.state == PENDING:
                    self._start_task(t)
                t.elapsed_ticks += 1
                hit_dur = t.duration_ticks is not None and t.elapsed_ticks >= t.duration_ticks
                hit_sig = t.complete_when is not None and t.complete_when in self.signals
                if hit_dur or hit_sig:
                    res = self.signals.get(t.complete_when) if hit_sig else {"elapsed_ticks": t.elapsed_ticks}
                    self.complete_task(t.id, result=res)
            self._evaluate_groups()
        return [copy.deepcopy(ev) for ev in self.events[start_idx:]]

    def snapshot(self) -> dict:
        """JSON 互換の完全な実行状態スナップショットを返す。"""
        return {
            "version": 1,
            "tick_hz": self.tick_hz,
            "tick": self.tick,
            "seq": self._seq,
            "signals": copy.deepcopy(self.signals),
            "tasks": [self.tasks[k].to_dict() for k in sorted(self.tasks)],
            "groups": [self.groups[k].to_dict() for k in sorted(self.groups)],
            "scopes": [self.scopes[k].to_dict() for k in sorted(self.scopes)],
            "events": copy.deepcopy(self.events),
        }

    def restore(self, data: dict) -> None:
        """snapshot() 辞書から状態を完全復元する。"""
        if not isinstance(data, dict) or data.get("version") != 1:
            raise ValueError("無効な Runtime スナップショットです")
        self.tick_hz = _check_pos_int(data.get("tick_hz", TICK_HZ), "tick_hz")
        self.tick = _check_nonneg_int(data.get("tick", 0), "tick")
        self._seq = _check_nonneg_int(data.get("seq", 0), "seq")
        self.signals = copy.deepcopy(data.get("signals", {}))
        self.tasks = {d["id"]: Task.from_dict(d) for d in data.get("tasks", [])}
        self.groups = {d["id"]: _group_from_dict(d) for d in data.get("groups", [])}
        self.scopes = {d["id"]: BranchScope.from_dict(d) for d in data.get("scopes", [])}
        self.events = copy.deepcopy(data.get("events", []))

    @classmethod
    def from_snapshot(cls, data: dict) -> "Runtime":
        rt = cls()
        rt.restore(data)
        return rt
