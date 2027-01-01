# Copyright (c) 2026 Lida
"""ゲーム制御・シーン構造・ランタイム・イベント・クエスト統合パッケージ（VS02〜VS05）。"""
from __future__ import annotations

from .events import Effect, EffectKey, EventBus, TickTransaction
from .quest import QuestSession
from .runtime import (
    BranchScope,
    CANCELLED,
    COMPLETED,
    FAILED,
    PENDING,
    RUNNING,
    RaceGroup,
    RushGroup,
    Runtime,
    SyncGroup,
    TERMINAL_STATES,
    TICK_HZ,
    Task,
    frame_to_tick,
    tick_to_frame,
    tick_to_samples,
)
from .scene_graph import Node, SceneGraph, SceneGraphError
from .sync import (
    InputPacket,
    MultiplayerSession,
    NetworkProfile,
    PROTOCOL_VERSION,
    PeerNode,
    SimChannel,
    SyncValidationError,
    validate_snapshot_dict,
)

__all__ = [
    "Node",
    "SceneGraph",
    "SceneGraphError",
    "TICK_HZ",
    "PENDING",
    "RUNNING",
    "COMPLETED",
    "CANCELLED",
    "FAILED",
    "TERMINAL_STATES",
    "frame_to_tick",
    "tick_to_frame",
    "tick_to_samples",
    "Task",
    "SyncGroup",
    "RaceGroup",
    "RushGroup",
    "BranchScope",
    "Runtime",
    "EffectKey",
    "Effect",
    "TickTransaction",
    "EventBus",
    "QuestSession",
    "PROTOCOL_VERSION",
    "InputPacket",
    "NetworkProfile",
    "SimChannel",
    "SyncValidationError",
    "PeerNode",
    "MultiplayerSession",
    "validate_snapshot_dict",
]
