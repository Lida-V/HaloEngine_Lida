# Copyright (c) 2026 Lida
"""ゲーム進行とクエスト統合セッション（VS05）。

halo/game.py の game.check / Rules に、
  - halo.control.scene_graph.SceneGraph（親子座標・配置ノード管理）
  - halo.control.runtime.Runtime（120Hz 整数刻み・スコープ管理）
  - halo.control.events.EventBus（トランザクション・世代管理・重複防止）
を明示的に統合する QuestSession を提供する。

勝敗・会話の判定は Rules.step に集約し、固定刻みから場面の時刻を渡す。
"""
from __future__ import annotations

import copy
import json
from typing import Any, Callable
import numpy as np

from .. import game
from .events import Effect, EventBus
from .runtime import BranchScope, Runtime, TICK_HZ
from .scene_graph import Node, SceneGraph


def _copy_rng_state(state: dict[str, Any]) -> dict[str, Any]:
    return json.loads(json.dumps(state))


def _serialize_item_or_foe(d: dict[str, Any]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for k, v in d.items():
        if isinstance(v, np.ndarray):
            out[k] = [float(x) for x in v.tolist()]
        elif isinstance(v, (np.floating, np.integer)):
            out[k] = v.item()
        elif isinstance(v, np.bool_):
            out[k] = bool(v)
        elif isinstance(v, (list, dict)):
            out[k] = copy.deepcopy(v)
        else:
            out[k] = v
    return out


def _deserialize_item_or_foe(d: dict[str, Any]) -> dict[str, Any]:
    out = copy.deepcopy(d)
    for k in ("p", "home", "to"):
        if k in out and out[k] is not None:
            out[k] = np.array(out[k], dtype=np.float64)
    return out


def _serialize_rules(rules: game.Rules, *, checkpoint=False) -> dict[str, Any]:
    # A fixed tick reads the stage definition. Never share it with a public snapshot.
    return {
        "g": rules.g if checkpoint else copy.deepcopy(rules.g),
        "time": float(rules.time),
        "life": int(rules.life),
        "got": int(rules.got),
        "beaten": int(rules.beaten),
        "safe": float(rules.safe),
        "state": str(rules.state),
        "why": str(rules.why),
        "push": [float(x) for x in rules.push.tolist()],
        "need": int(rules.need),
        "next_stage": copy.deepcopy(rules.next_stage),
        "active_talk": copy.deepcopy(rules.active_talk),
        "notice": copy.deepcopy(rules.notice),
        **({"variables": dict(rules.variables)} if rules.variables else {}),
        **({"scene_state": copy.deepcopy(rules.scene_state)} if rules.scene_state else {}),
        "talk_log": list(rules.talk_log),
        "items": [_serialize_item_or_foe(x) for x in rules.items],
        "foes": [_serialize_item_or_foe(x) for x in rules.foes],
        "portals": [_serialize_item_or_foe(x) for x in rules.portals],
        "talks": [_serialize_item_or_foe(x) for x in rules.talks],
        "rng_state": _copy_rng_state(rules.rng.bit_generator.state),
    }


def _check_progress(snap):
    """型変換や場面の入れ替えより先に、勝敗と次の会話を左右する値を確かめる。"""
    if not isinstance(snap, dict) or not isinstance(snap.get("g"), dict):
        raise ValueError("保存したゲームの進行が不正です")
    g = snap["g"]
    for key in ("life", "got", "beaten", "need"):
        if type(snap[key]) is not int or snap[key] < 0:
            raise ValueError(f"保存した {key} は0以上の整数が必要です")
    if snap["life"] > g["life"] or (snap["life"] == 0 and snap["state"] != "lose"):
        raise ValueError("保存した体力とゲームの状態が一致しません")
    if type(snap["safe"]) not in (int, float) or not 0 <= snap["safe"] <= game.FEAR:
        raise ValueError("保存した無敵時間が不正です")

    def counts(group):
        rows = snap[group]
        if (not isinstance(rows, list) or any(type(q["count"]) is not int or q["count"] < 0 for q in g[group])
                or len(rows) != sum(q["count"] for q in g[group])):
            raise ValueError(f"保存した {group} の数が一致しません")
        index = total = removed = 0
        for spec in g[group]:
            for _ in range(spec["count"]):
                row = rows[index]
                index += 1
                if not isinstance(row, dict) or row.get("kind") != spec["kind"] or type(row.get("on")) is not bool:
                    raise ValueError(f"保存した {group} の種類または状態が不正です")
                if spec["kind"] != "heart":
                    total += 1
                    if not row["on"]:
                        removed += 1
        return total, removed

    if counts("items") != (snap["need"], snap["got"]) or counts("foes")[1] != snap["beaten"]:
        raise ValueError("保存した取得数・撃破数と場面の状態が一致しません")

    notice = snap["notice"]
    if notice is not None and (
            not isinstance(notice, dict) or not isinstance(notice.get("text"), str)
            or not isinstance(notice.get("speaker"), str) or type(notice.get("left")) not in (int, float)
            or not 0 < notice["left"] < float("inf")):
        raise ValueError("保存した通知の内容・残り時間が不正です")

    from ..ga.story import flags
    state = snap.get("scene_state", {})
    scene = g.get("scene", {})
    if not isinstance(state, dict) or set(state) - {"radius","sounds"}:
        raise ValueError("invalid scene state")
    radius = state.get("radius", .22)
    if type(radius) not in (int,float) or not .22 <= radius <= scene.get("span",.22):
        raise ValueError("invalid collision radius")
    sounds = state.get("sounds", {})
    if not isinstance(sounds, dict) or any(
            k not in {str(i) for i in range(len(scene.get("beacons", [])))}
            or type(v) not in (int,float) or not 0 <= v <= 1.21 for k,v in sounds.items()):
        raise ValueError("invalid sound timer")
    if any("choices" in q or "visits" in q or "when" in q for q in g.get("talks", [])):
        talks = g["talks"]
        rows = snap.get("talks")
        if (not isinstance(rows,list) or len(rows) != len(talks)
                or any(not isinstance(row,dict) or any(
                    json.dumps(row.get(k), sort_keys=True) != json.dumps(v, sort_keys=True)
                    for k,v in spec.items()) or ({"when","choices","visits"} & row.keys()) - spec.keys()
                    for row,spec in zip(rows,talks))):
            raise ValueError("保存した分岐が会話の設定と一致しません")
        ids = {q["id"] for q in talks}
        if not isinstance(snap.get("talk_log"),list) or any(
                not isinstance(k,str) or k not in ids for k in snap["talk_log"]):
            raise ValueError("保存した会話履歴が不正です")
    if not flags(snap.get("variables", {})):
        raise ValueError("保存した会話変数が不正です")
    talk = snap["active_talk"]
    if talk is not None:
        if (not isinstance(talk, dict) or type(talk.get("index")) is not int
                or not isinstance(talk.get("lines"), list) or not 0 <= talk["index"] < len(talk["lines"])
                or type(talk.get("duration")) not in (int, float) or type(talk.get("left")) not in (int, float)
                or not 0 < talk["left"] <= talk["duration"]
                or not any(q["kind"] == "talk" and all(q[k] == talk[k] for k in ("id", "speaker", "lines", "duration"))
                           for q in g.get("talks", []))):
            raise ValueError("保存した会話の内容・ページ・残り時間が不正です")


def _restore_rules(rules: game.Rules, snap: dict[str, Any]) -> None:
    rules.g = copy.deepcopy(snap["g"])
    rules.time = float(snap["time"])
    rules.life = int(snap["life"])
    rules.got = int(snap["got"])
    rules.beaten = int(snap["beaten"])
    rules.safe = float(snap["safe"])
    rules.state = str(snap["state"])
    rules.why = str(snap["why"])
    rules.push = np.array(snap["push"], dtype=np.float64)
    rules.need = int(snap["need"])
    rules.next_stage = copy.deepcopy(snap["next_stage"])
    rules.active_talk = copy.deepcopy(snap["active_talk"])
    rules.notice = copy.deepcopy(snap["notice"])
    rules.variables = dict(snap.get("variables", {}))
    rules.scene_state = copy.deepcopy(snap.get("scene_state", {}))
    rules.talk_log = list(snap["talk_log"])
    rules.visits = game.Counter(rules.talk_log)
    rules.items = [_deserialize_item_or_foe(x) for x in snap["items"]]
    rules.foes = [_deserialize_item_or_foe(x) for x in snap["foes"]]
    rules.portals = [_deserialize_item_or_foe(x) for x in snap["portals"]]
    rules.talks = [_deserialize_item_or_foe(x) for x in snap["talks"]]
    rules.rng.bit_generator.state = _copy_rng_state(snap["rng_state"])


class QuestSession:
    """120Hz 整数刻み・ロールバック・二重処理防止を備えたゲーム進行セッション。

    Args:
        game_spec: halo.game.check() が受理する game 定義辞書
        world: 任意の World オブジェクト（省略時は平坦・障害物なし）
        stage_loader: ポータル遷移時に `(target, portal_info) -> new_game_spec` を返す関数。
            例外を送出した場合は遷移全体を直前の確定状態へロールバックする。
        tick_hz: 基準刻み周波数（既定 120Hz）
    """

    def __init__(
        self,
        game_spec: dict[str, Any],
        world=None,
        *,
        stage_loader: Callable[[str, dict[str, Any]], dict[str, Any]] | None = None,
        tick_hz: int = TICK_HZ,
    ):
        self.world = world
        self.stage_loader = stage_loader
        self.tick_hz = int(tick_hz)
        if self.tick_hz <= 0:
            raise ValueError(f"tick_hz は正の整数が必要です: {tick_hz!r}")

        checked = game.check(copy.deepcopy(game_spec))
        self._attach(game.Rules(checked, world=world), checked["start"])

    @classmethod
    def from_rules(cls, rules: game.Rules, pos):
        """操作中のRulesをそのまま引き継ぐ。再配置や接触時計の巻き戻しは行わない。"""
        if rules.state == "portal" or rules.next_stage:
            raise ValueError("場面移動中は制御を切り替えられません")
        session = cls.__new__(cls)
        session.world = rules.world
        session.stage_loader = None
        session.tick_hz = TICK_HZ
        session._attach(rules, pos)
        session.tick = session.runtime.tick = round(rules.time*TICK_HZ)
        for i, item in enumerate(rules.items):
            if not item["on"]:
                session._claim_item_reward_once(f"item:{i}")
        if rules.state in ("win", "lose"):
            session.runtime.close_scope(session.active_scope_id, reason=f"quest_{rules.state}")
        session._validate_restored()
        return session

    def _attach(self, rules, pos):
        self.rules = rules
        self.events = EventBus(scene_gen=0)
        self.runtime = Runtime(tick_hz=self.tick_hz)
        self.scene = SceneGraph()
        self.tick: int = 0
        self.pos: np.ndarray = np.array(pos, dtype=np.float64)
        self.active_scope_id: str = f"stage:{self.events.scene_gen}"
        self.transition_count: int = 0
        self.last_error: str | None = None
        self.reward_sources: set[str] = set()
        self.trace: list[dict[str, Any]] = []

        self._init_stage_graph_and_scope()


    def _init_stage_graph_and_scope(self) -> None:
        self.scene = SceneGraph()
        self.scene.add(Node("player", pos=(float(self.pos[0]), float(self.pos[1]), 0.0), tags=("actor",)))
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
        self.scene.set_transform("player", pos=(float(self.pos[0]), float(self.pos[1]), 0.0))
        for idx, foe in enumerate(self.rules.foes):
            nid = f"foe:{idx}"
            if nid in self.scene:
                p = foe["p"]
                self.scene.set_transform(nid, pos=(float(p[0]), float(p[1]), 0.0))

    def _capture_full_state(self, *, checkpoint=False) -> dict[str, Any]:
        return {
            "rules": _serialize_rules(self.rules, checkpoint=checkpoint),
            "scene": self.scene.to_dict(),
            "runtime": self.runtime.snapshot(),
            "events": self.events.snapshot(),
            "tick": int(self.tick),
            "pos": [float(self.pos[0]), float(self.pos[1])],
            "active_scope_id": str(self.active_scope_id),
            "transition_count": int(self.transition_count),
            "last_error": self.last_error,
            "reward_sources": sorted(self.reward_sources),
            # 履歴は確定後に末尾追加する。刻みごとの退避では過去の全行を複製しない。
            "trace": self.trace if checkpoint else copy.deepcopy(self.trace),
        }

    def _apply_full_state(self, data: dict[str, Any]) -> None:
        _restore_rules(self.rules, data["rules"])
        self.scene = SceneGraph.from_dict(data["scene"])
        self.runtime.restore(data["runtime"])
        self.tick_hz = self.runtime.tick_hz
        self.events.restore(data["events"])
        self.tick = int(data["tick"])
        self.pos = np.array(data["pos"], dtype=np.float64)
        self.active_scope_id = str(data["active_scope_id"])
        self.transition_count = int(data["transition_count"])
        self.last_error = data["last_error"]
        self.reward_sources = set(data["reward_sources"])
        self.trace = copy.deepcopy(data["trace"])

    def snapshot(self) -> dict[str, Any]:
        """完全決定論的な JSON 互換スナップショットを返す。"""
        return self._capture_full_state()

    def restore(self, data: dict[str, Any]) -> None:
        """snapshot() のデータから全サブシステム状態を完全復元する。"""
        if not isinstance(data, dict):
            raise ValueError(f"QuestSession snapshot は dict が必要です: {type(data).__name__}")
        req = {
            "rules", "scene", "runtime", "events", "tick",
            "pos", "active_scope_id", "transition_count",
            "last_error", "reward_sources", "trace",
        }
        missing = req - set(data.keys())
        if missing:
            raise ValueError(f"QuestSession snapshot に必須キーが不足しています: {sorted(missing)}")
        _check_progress(data["rules"])
        # 途中まで読めた破損データで実行中の状態を汚さない。
        before = self._capture_full_state()
        prior = self.rules
        clock = getattr(prior.contacts, "time", None)
        try:
            if type(data["tick"]) is not int or type(data["transition_count"]) is not int:
                raise ValueError("保存した刻みと移動回数は整数が必要です")
            # open は生成時の出発点と障害物を参照する。別の場面なら作り直す。
            if data["rules"]["g"] != prior.g:
                self.rules = game.Rules(copy.deepcopy(data["rules"]["g"]), world=self.world)
            self._apply_full_state(data)
            self._validate_restored()
            if self.rules.contacts:
                self.rules.contacts.seek(self.rules.time)
        except Exception:
            self._rollback(before, prior, clock)
            raise

    def _validate_restored(self):
        if self.tick != self.runtime.tick or self.pos.shape != (2,) or not np.isfinite(self.pos).all():
            raise ValueError("保存した刻みまたは位置が一致しません")
        if (self.transition_count != self.events.scene_gen or self.transition_count > self.tick
                or self.active_scope_id != f"stage:{self.events.scene_gen}"
                or self.active_scope_id not in self.runtime.scopes):
            raise ValueError("移動回数・場面の世代・実行範囲が一致しません")
        if "player" not in self.scene or not np.array_equal(self.pos, self.scene.get("player").pos[:2]):
            raise ValueError("保存した人物の位置と配置が一致しません")
        r = self.rules
        prefix = f"{self.events.scene_gen}:item:"
        taken = {f"{prefix}{i}" for i, item in enumerate(r.items) if not item["on"]}
        if any(not isinstance(key, str) for key in self.reward_sources) or taken != {
                key for key in self.reward_sources if key.startswith(prefix)}:
            raise ValueError("保存した取得済みの品と報酬の記録が一致しません")
        if (r.state not in ("play", "win", "lose", "portal") or not np.isfinite(r.time)
                or not 0 <= r.time <= self.tick / self.tick_hz + 1e-9
                or r.push.shape != (2,) or not np.isfinite(r.push).all()):
            raise ValueError("保存したゲームの状態・時刻・押し戻し量が不正です")

    def _rollback(self, data, prior, clock):
        self.rules = prior
        self._apply_full_state(data)
        if clock is not None:
            prior.contacts.seek(clock)

    def _claim_item_reward_once(self, source_id: str) -> bool:
        """同一場面内の報酬付与の一回性を保証する。"""
        key = f"{self.events.scene_gen}:{source_id}"
        if key in self.reward_sources:
            return False
        self.reward_sources.add(key)
        return True

    def step(
        self,
        pos,
        *,
        falling: bool = False,
        interact: bool = False,
        choice: int | None = None,
        sink: Callable[[Effect], Any] | None = None,
        stage_loader: Callable[[str, dict[str, Any]], dict[str, Any]] | None = None,
        prepare_stage: Callable[[dict[str, Any]], Any] | None = None,
    ) -> dict[str, Any]:
        """1刻み（1 / tick_hz 秒）進める。

        - 整数 tick で時間上限・survive 条件を厳密判定（浮動小数点累積誤差なし）。
        - 同一刻みに「最後の品取得＋時間切れ」が成立した場合、体力残ありなら get -> win、
          体力 0 なら lose 優先。
        - 終了状態（win / lose）に入った後は新しい会話・ポータル遷移を発生させない。
        - ポータル遷移先ロード失敗時は直前の確定状態へ完全ロールバックする。
        """
        pos_arr = np.asarray(pos, dtype=np.float64)
        if pos_arr.shape != (2,) or not np.all(np.isfinite(pos_arr)):
            raise ValueError(f"pos は有限な [x, y] が必要です: {pos!r}")

        loader = self.stage_loader if stage_loader is None else stage_loader
        prior = self.rules
        clock = getattr(prior.contacts, "time", None)
        pre_state = self._capture_full_state(checkpoint=True)
        old = pre_state["rules"]
        next_tick = self.tick + 1
        # 世代をまたぐ通番と、ポータルで0に戻る場面内の時計を分ける。
        stage_tick = round(self.rules.time * self.tick_hz) + 1
        with self.events.begin_tick(next_tick) as tx:
            try:
                self.pos = pos_arr.copy()
                raw = self.rules.step(pos_arr, 1 / self.tick_hz, falling=falling,
                                      interact=interact, elapsed=stage_tick / self.tick_hz, choice=choice)
                self._stage_events(tx, raw, old)
                staged_names = list(raw)
                portal_info = self.rules.next_stage if "portal" in raw else None
                # ポータル遷移ロード実行（失敗時は全体をロールバック）
                transitioned = False
                prepared = None
                if portal_info and portal_info.get("target") and prepare_stage is not None:
                    # play は描画器と地形を含めて別の場面を用意する。確定前は配送しない。
                    if loader is not None:
                        raise ValueError("場面の読込方法は1つだけ指定してください")
                    try:
                        prepared = prepare_stage(copy.deepcopy(portal_info))
                    except Exception as exc:
                        tx.rollback()
                        self._rollback(pre_state, prior, clock)
                        self.last_error = str(exc)
                        return dict(tick=self.tick, time=float(self.rules.time), state=self.rules.state,
                                    events=[], dispatched=[], transition_failed=True, error=str(exc),
                                    failed_portal=portal_info)
                if portal_info and portal_info.get("target") and loader is not None:
                    target_name = portal_info["target"]
                    try:
                        new_spec = loader(target_name, copy.deepcopy(portal_info))
                        new_checked = game.check(copy.deepcopy(new_spec))
                        candidate = game.Rules(new_checked, world=self.world)
                        spawn = portal_info.get("spawn") or new_checked["start"]
                        if not candidate.open(*spawn):
                            raise ValueError(f"{target_name}: 移動先の出現位置へ歩いて行けません")
                        # ロード成功: 旧世代の未送信予約破棄＆スコープ終了 → 新ステージへ移行
                        self.runtime.close_scope(self.active_scope_id, reason="portal_transition")
                        self.events.advance_generation()
                        # 旧txを明示破棄してから新世代txで stage_changed を確定する
                        tx.rollback()
                        self.tick = next_tick
                        self.rules = candidate
                        self.pos = np.array(spawn, dtype=np.float64)
                        self.transition_count += 1
                        self.last_error = None
                        self._init_stage_graph_and_scope()
                        self.runtime.step(1)
                        with self.events.begin_tick(self.tick) as tx_new:
                            tx_new.stage("stage_changed", f"portal:{target_name}", {"target": target_name, "scene_gen": self.events.scene_gen})
                            tx_new.commit()
                        staged_names.append("stage_changed")
                        transitioned = True
                    except Exception as exc:
                        tx.rollback()
                        self._rollback(pre_state, prior, clock)
                        self.last_error = str(exc)
                        return dict(tick=self.tick, time=float(self.rules.time), state=self.rules.state,
                                    events=[], dispatched=[], transition_failed=True, error=str(exc))

                # 通常の確定（遷移済みでない場合）
                if not transitioned:
                    self.tick = next_tick
                    self._sync_scene_graph()
                    self.runtime.step(1)
                    if self.rules.state in ("win", "lose") and old["state"] == "play":
                        self.runtime.close_scope(self.active_scope_id, reason=f"quest_{self.rules.state}")
                    tx.commit()

                # 記録＆配送
                self.last_error = None
                self.trace.append({
                    "tick": self.tick,
                    "scene_gen": self.events.scene_gen,
                    "time": round(float(self.rules.time), 6),
                    "state": self.rules.state,
                    "life": int(self.rules.life),
                    "got": int(self.rules.got),
                    "beaten": int(self.rules.beaten),
                    "events": list(staged_names),
                })
            except Exception:
                tx.rollback()
                self._rollback(pre_state, prior, clock)
                raise

        # 確定済みの外部出力はロールバック対象に入れない。
        dispatched = self.events.dispatch(sink) if sink is not None else []
        result = dict(tick=self.tick, time=float(self.rules.time), state=self.rules.state,
                      events=staged_names, dispatched=dispatched, transition_failed=False, error=None)
        if prepared is not None:
            result["prepared"] = prepared
        return result

    def _stage_events(self, tx, names, old):
        """Rulesが決めた順で送る。最終状態からは回復と被弾の同時発生を区別できない。"""
        r = self.rules

        def removed(group):
            return (i for i, row in enumerate(getattr(r, group))
                    if old[group][i]["on"] and not row["on"])

        items, foes = removed("items"), removed("foes")
        portals = (i for i,p in enumerate(r.portals)
                   if (old["portals"][i]["on"] and not p["on"])
                   or p["cooldown"] > old["portals"][i]["cooldown"])
        started = iter(r.talk_log[len(old["talk_log"]):])
        prev = old["active_talk"]
        advance = (prev and r.active_talk and prev["id"] == r.active_talk["id"]
                   and r.active_talk["index"] > prev["index"])
        for name in names:
            if name == "get":
                i = next(items)
                key = f"item:{i}"
                if self._claim_item_reward_once(key):
                    tx.stage(name, key, dict(item_idx=i, kind=r.items[i]["kind"], got=int(r.got)))
            elif name == "stomp":
                i = next(foes)
                tx.stage(name, f"foe:{i}", dict(foe_idx=i, beaten=int(r.beaten)))
            elif name == "hurt":
                tx.stage(name, "player", dict(life=int(r.life), delta=-1))
            elif name == "win":
                tx.stage(name, "quest", dict(time=float(r.time), got=int(r.got)))
            elif name == "lose":
                tx.stage(name, "quest", dict(time=float(r.time), why=r.why))
            elif name == "portal":
                i = next(portals)
                p = r.portals[i]
                tx.stage(name, f"portal:{i}", dict(target=p["target"], label=p["label"]))
            elif name in ("choice_a", "choice_b"):
                tx.stage(name, f"talk:{prev['id']}", dict(id=prev["id"]))
            elif name == "talk" and advance:
                tid = prev["id"]
                tx.stage("talk_advance", f"talk:{tid}", dict(id=tid, page=r.active_talk["index"]+1))
                advance = False
            elif name in ("talk", "notice"):
                tid = next(started)
                tx.stage(name, f"talk:{tid}", dict(id=tid))
            else:
                raise ValueError(f"未対応の出来事: {name}")
