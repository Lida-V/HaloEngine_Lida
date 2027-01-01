# Copyright (c) 2026 Lida
"""保存・再開と、作り直しの状態差を固定刻みで切り分ける検査。ゲームには書き込まない。

保存と再開は4段階で比べる。最初に一致しなかった段階が原因の範囲になる。
  save_effect  保存直前のゲーム → 保存直後のゲーム    保存の処理が進行を変えた
  file         保存直前のゲーム → 保存ファイル        変換・書き込みで変わった、または別の保存
  file_kept    保存直後のファイル → 再開時のファイル  保存が途中で差し替わった
  restore      再開時のファイル → 再開直後のゲーム    戻し漏れ・戻し違い
作り直し（別の実行）との差は、刻みごとの記録 replay_trace.json を compare_traces で比べる。

status: match 一致 / mismatch 状態が違う / mixup 比べる相手が違う /
        incomplete 途中まで / unavailable 状態を取れない / not_run 検査なし
取れなかった状態を一致とは扱わない。比較は許容差なし（型・全ビット・辞書の順序）。
"""
from __future__ import annotations

import base64
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import time
import uuid

import numpy as np

from ..file_move import move_new

FORMAT = 1
STEPS = ("save_effect", "file", "file_kept", "restore")
STEP_NAMES = dict(save_effect="保存の処理", file="保存ファイルへの書き込み",
                  file_kept="保存ファイルの保持", restore="再開での復元")
MOST = 12                                                # 報告に載せる差の数。総数は別に返す。


# ---- 状態の取得 ----

def capture(g):
    """今の進行を、保存ファイルを読んだ時と同じ形で返す。保存と同じ関数を通す。"""
    from .. import play_control
    from ..control import saves
    data = saves.pack(play_control.snapshot(g), None)
    return json.loads(data.split(b"\n", 1)[1])["state"]


def read_save(path):
    from ..control import saves
    return saves.load(path)


def _reason(error):
    # OSError の文には利用者のフォルダ名が入るので、種類だけにする。
    text = (error.strerror or "") if isinstance(error, OSError) else str(error)
    return f"{type(error).__name__}: {text}"[:200]


# ---- 比較 ----

def _text(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def _array(value):
    """play_control._pack の配列 → numpy。配列でなければ None"""
    if not isinstance(value, dict) or value.get("$") != "array":
        return None
    try:
        raw = base64.b64decode(value["data"], validate=True)
        return np.frombuffer(raw, np.dtype(value["type"])).reshape(value["shape"])
    except (KeyError, TypeError, ValueError):
        return None


def _array_row(path, a, b):
    if a.dtype != b.dtype or a.shape != b.shape:
        return dict(path=path, kind="shape", before=[a.dtype.str, list(a.shape)], after=[b.dtype.str, list(b.shape)])
    # 値の比較では 0.0 と -0.0 の違いを落とすので、要素ごとのバイト列で数える。
    bits = [np.frombuffer(x.tobytes(), np.uint8).reshape(x.size, x.dtype.itemsize) for x in (a, b)]
    changed = np.any(bits[0] != bits[1], axis=1)
    if not changed.any():
        return None
    with np.errstate(all="ignore"):
        gap = np.abs(b.astype(np.float64)-a.astype(np.float64)).reshape(-1)
    def index(n):
        return [int(x) for x in np.unravel_index(int(n), a.shape)]
    most = float(gap.max())
    return dict(path=path, kind="array", changed=int(changed.sum()), total=int(a.size),
                max_abs=most if math.isfinite(most) else None,
                first_index=index(np.argmax(changed)), worst_index=index(np.argmax(gap)))


def _children(value):
    """入れ子の中身を (種類, 名前の列, {名前: 値}) に。末端なら None"""
    if isinstance(value, list):
        return "list", None, {f"[{i}]": v for i, v in enumerate(value)}
    if not isinstance(value, dict):
        return None
    kind, rows = value.get("$"), value.get("rows")
    if kind in ("list", "tuple") and isinstance(rows, list):
        return kind, None, {f"[{i}]": v for i, v in enumerate(rows)}
    if kind == "dict" and isinstance(rows, list) and all(isinstance(r, list) and len(r) == 2 for r in rows):
        names = ["."+(k if isinstance(k, str) else _text(k)) for k, _ in rows]
        return kind, names, dict(zip(names, (v for _, v in rows)))
    if kind in ("Plant", "Step") and isinstance(rows, dict):
        return kind, None, {"."+k: v for k, v in rows.items()}
    return "object", None, {"."+k: v for k, v in value.items()}


def compare(before, after, path=""):
    """状態の差の列。空なら完全に一致。文字列の中身は報告に出さない。"""
    if _text(before) == _text(after):
        return []
    a, b = _array(before), _array(after)
    if a is not None and b is not None:
        row = _array_row(path, a, b)
        return [row] if row else []
    left, right = (None, None) if a is not None or b is not None else (_children(before), _children(after))
    if left and right and left[0] == right[0]:
        out = []
        for name in [*left[2], *(n for n in right[2] if n not in left[2])]:
            where = (path+name).lstrip(".")
            if name not in right[2]:
                out.append(dict(path=where, kind="missing"))
            elif name not in left[2]:
                out.append(dict(path=where, kind="added"))
            else:
                out += compare(left[2][name], right[2][name], where)
        if left[1] != right[1] and set(left[2]) == set(right[2]):
            out.append(dict(path=path, kind="order"))       # 重みの合計や重ねる順に影響する
        return out
    same = left[0] == right[0] if left and right else type(before) is type(after)
    row = dict(path=path, kind="value" if same else "type")
    if all(type(v) in (bool, int, float) for v in (before, after)):
        row.update(before=before, after=after)
        if not any(isinstance(v, bool) for v in (before, after)):
            row["max_abs"] = abs(after-before)
    return [row]


def _identity(state):
    play = state.get("play") if isinstance(state, dict) else None
    play = play if isinstance(play, dict) else {}
    values = play.get("game")
    return play.get("stage"), values.get("time") if isinstance(values, dict) else None


def _step(before, after, *, same=True):
    """same: 場面と時刻が同じはずの組。違えば数値の差ではなく、相手の取り違え。"""
    for value in (before, after):
        if isinstance(value, Exception):
            return dict(status="unavailable", reason=_reason(value))
        if value is None:
            return dict(status="not_run")
    rows = compare(before, after)
    wrong = [n for n, a, b in zip(("stage", "time"), _identity(before), _identity(after)) if _text(a) != _text(b)]
    status = "match" if not rows else "mixup" if same and wrong else "mismatch"
    out = dict(status=status, differences=len(rows), fields=rows[:MOST])
    if status == "mixup":
        out["identity"] = wrong
    return out


# ---- 刻みごとの記録 ----

def digests(state):
    """項目ごとの短い照合値。play.game.D、play.hang.state のように分ける。"""
    out = {}
    def add(name, value, depth):
        if depth and isinstance(value, dict) and value and "$" not in value:
            for key, child in value.items():
                add(f"{name}.{key}" if name else key, child, depth-1)
        else:
            out[name] = hashlib.sha256(_text(value).encode("utf8", "surrogatepass")).hexdigest()[:16]
    for part, value in state.items():
        add(part, value, 2 if part == "play" else 1)
    return out


def _environment():
    return dict(python=platform.python_version(), numpy=np.__version__,
                system=platform.system(), machine=platform.machine())


def read_trace(path):
    """形式を確かめて読む。使えなければ ValueError"""
    def unique(pairs):
        result = dict(pairs)
        if len(result) != len(pairs):
            raise ValueError("項目が重複しています")
        return result

    try:
        data = json.loads(Path(path).read_text("utf-8"), object_pairs_hook=unique)
    except (OSError, ValueError, RecursionError) as error:
        raise ValueError(f"刻みの記録を読めません（{type(error).__name__}）") from error
    if (not isinstance(data, dict) or type(data.get("format")) is not int or data["format"] != FORMAT
            or not isinstance(data.get("conditions"), dict) or not isinstance(data.get("checkpoints"), dict)
            or not isinstance(data.get("ticks"), list)):
        raise ValueError("刻みの記録の形式が違います")
    # 同じ刻みが2件あると、比較用の辞書で前の状態が消えて一致と誤判定する。
    last = -1
    for row in data["ticks"]:
        if not isinstance(row, dict) or type(row.get("k")) is not int or row["k"] <= last:
            raise ValueError("刻みの番号が重複しているか順序が不正です")
        last = row["k"]
        if "error" in row:
            if "fields" in row or not isinstance(row["error"], str):
                raise ValueError("刻みの取得結果が不正です")
        elif not isinstance(row.get("fields"), dict):
            raise ValueError("刻みの状態がありません")
        clock = row.get("time")
        if clock is not None and not (type(clock) is int or type(clock) is float and math.isfinite(clock)):
            raise ValueError("刻みの時刻が不正です")
    for name, point in data["checkpoints"].items():
        if (name not in ("before_save", "after_load") or not isinstance(point, dict)
                or type(point.get("k")) is not int or point["k"] < 0 or not isinstance(point.get("state"), dict)):
            raise ValueError("保存・再開時の記録が不正です")
    return data


def write_trace(path, data):
    """前回の記録と比較元を残し、今回の実際の保存先を返す。"""
    path = Path(path)
    token = uuid.uuid4().hex
    staged = path.with_name(f".{token}.trace")
    raw = json.dumps(data, ensure_ascii=False, allow_nan=False, separators=(",", ":")).encode("utf-8")
    with staged.open("xb") as output:
        if output.write(raw) != len(raw):
            raise OSError(f"刻みの記録を書き切れません {staged}")
        output.flush()
        os.fsync(output.fileno())
        written = os.fstat(output.fileno())
    if (not os.path.samestat(staged.lstat(), written) or staged.read_bytes() != raw
            or not os.path.samestat(staged.lstat(), written)):
        raise ValueError(f"保存中に刻みの記録が変わりました {staged}")
    try:
        return move_new(staged, path)
    except FileExistsError:
        return move_new(staged, path.with_name(f"{path.stem}-{token}{path.suffix}"))


def compare_traces(reference, current):
    """初回と作り直しで、最初にずれた刻みと項目を返す。

    k は、固定刻みを k 回進めた後の観測。first_tick=k なら k-1 の観測の後の計算で分かれた。
    """
    then, now = reference["conditions"], current["conditions"]
    wrong = sorted(k for k in then.keys() | now.keys() if _text(then.get(k)) != _text(now.get(k)))
    if wrong:
        return dict(status="mixup", conditions=wrong)
    old, new = ({r["k"]: r for r in data["ticks"]} for data in (reference, current))
    first, clock, compared, failed = {}, None, 0, 0
    for k in sorted(old.keys() & new.keys()):
        a, b = old[k], new[k]
        if "fields" not in a or "fields" not in b:
            failed += 1
            continue
        compared += 1
        if clock is None and _text(a.get("time")) != _text(b.get("time")):
            clock = k
        for name in a["fields"].keys() | b["fields"].keys():
            if a["fields"].get(name) != b["fields"].get(name):
                first.setdefault(name, k)
    points = {}
    for name in ("before_save", "after_load"):
        a, b = reference["checkpoints"].get(name), current["checkpoints"].get(name)
        if a and b:
            points[name] = dict(_step(a["state"], b["state"], same=False), ticks=[a["k"], b["k"]])
    moved = any(p["ticks"][0] != p["ticks"][1] for p in points.values())
    differs = bool(first) or clock is not None or moved or any(p["status"] == "mismatch" for p in points.values())
    whole = (old.keys() == new.keys() and not failed
             and reference["checkpoints"].keys() == current["checkpoints"].keys())
    status = "mismatch" if differs else "unavailable" if not compared else "match" if whole else "incomplete"
    out = dict(status=status, compared_ticks=compared, unavailable_ticks=failed,
               ticks=[len(old), len(new)], checkpoints=points,
               environment_changed=reference.get("environment") != current.get("environment"))
    if first:
        k = min(first.values())
        order = sorted(first.items(), key=lambda row: (row[1], row[0]))
        out.update(first_tick=k, first_time=new[k].get("time"), first_fields=[n for n, t in order if t == k],
                   field_first_tick=dict(order), phase=_phase(current, k))
    if clock is not None:
        out["clock_first_tick"] = clock                    # 刻みの回数や幅が違う。姿勢の差より先に調べる
    return out


def _phase(trace, k):
    save, load = ((trace["checkpoints"].get(n) or {}).get("k") for n in ("before_save", "after_load"))
    if save is None or k <= save:
        return "before_save"
    return "before_load" if load is None or k <= load else "after_load"


# ---- 検査中の記録 ----

class Recorder:
    """run_game_check から呼ぶ。状態を取れなくても、元の計測は続ける。"""
    def __init__(self, path, *, conditions=None, trace=False, reference=None):
        self.path, self.reference = Path(path), reference
        self.tracing = trace or reference is not None
        self.conditions = conditions or {}
        self.ticks, self.frames, self.states = [], {}, {}
        self.mixups = []
        self._spent = 0.

    def _get(self, function, value):
        start = time.perf_counter()
        try:
            return function(value)
        except Exception as error:                        # 偽ゲームなど、保存の形にできない物もある
            return error
        finally:
            self._spent += time.perf_counter()-start

    def take_spent(self):
        """前回からこの検査に使った秒数。コマ時間の計測から除く。"""
        spent, self._spent = self._spent, 0.
        return spent

    def tick(self, k, g):
        if not self.tracing:
            return
        def row(game):
            state = capture(game)
            return dict(k=k, time=_identity(state)[1], fields=digests(state))
        got = self._get(row, g)
        self.ticks.append(dict(k=k, error=_reason(got)) if isinstance(got, Exception) else got)

    def before_save(self, k, g):
        self.frames["before_save"] = k
        self.states["before_save"] = self._get(capture, g)

    def after_save(self, g):
        """Slot.wait の後に呼ぶ。"""
        self.states["after_save"] = self._get(capture, g)
        self.states["file_saved"] = self._get(read_save, self.path)
        self._check_path(g)

    def before_load(self, g):
        self.states["file_loaded"] = self._get(read_save, self.path)
        self._check_path(g)

    def after_load(self, k, g, failed):
        self.frames["after_load"] = k
        self.states["after_load"] = self._get(capture, g)
        if failed and "backup" not in self.mixups:
            self.mixups.append("backup")                   # 本体でなく控えから再開した

    def _check_path(self, g):
        path = getattr(getattr(g, "slot", None), "path", None)
        if isinstance(path, (str, Path)) and Path(path).resolve() != self.path.resolve() and "slot_path" not in self.mixups:
            self.mixups.append("slot_path")                # 指定した保存先と違うファイルを使っている

    def trace(self):
        points = {n: dict(k=self.frames[n], state=self.states[n]) for n in ("before_save", "after_load")
                  if isinstance(self.states.get(n), dict)}
        return dict(format=FORMAT, conditions=self.conditions, environment=_environment(),
                    ticks=self.ticks, checkpoints=points)

    def _resume(self):
        get = self.states.get
        if not self.states:
            return dict(status="not_run", state_match=None, summary="保存と再開の状態は検査していません")
        steps = dict(save_effect=_step(get("before_save"), get("after_save"), same=False),
                     file=_step(get("before_save"), get("file_saved")),
                     file_kept=_step(get("file_saved"), get("file_loaded")),
                     restore=_step(get("file_loaded"), get("after_load")))
        # 保存後に中身が替われば、同じ場面・時刻でも別の保存。
        if steps["file_kept"]["status"] == "mismatch":
            steps["file_kept"]["status"] = "mixup"
        found = [s["status"] for s in steps.values()]
        if self.mixups or "mixup" in found:
            status = "mixup"
        elif "mismatch" in found:
            status = "mismatch"
        elif "unavailable" in found:
            status = "unavailable"
        else:
            status = "incomplete" if "not_run" in found else "match"
        first = next((n for n in STEPS if steps[n]["status"] in ("mixup", "mismatch")), None)
        out = dict(status=status, state_match={"match": True, "mismatch": False, "mixup": False}.get(status),
                   first_step=first, mixups=list(self.mixups), steps=steps,
                   save_frame=self.frames.get("before_save"), resume_frame=self.frames.get("after_load"))
        if status == "match":
            text = "保存直前・保存ファイル・再開直後の状態は全ビット一致しました"
        elif first:
            names = "、".join(r["path"] for r in steps[first]["fields"][:5])
            label = "別の保存・場面・時刻との取り違え" if steps[first]["status"] == "mixup" else "状態の不一致"
            text = f"{STEP_NAMES[first]}で{label}: {names}（計{steps[first]['differences']}件）"
        elif status == "mixup":
            text = "保存先の取り違え: "+"、".join(dict(backup="控えから再開", slot_path="保存先が指定と違う")[m] for m in self.mixups)
        elif status == "unavailable":
            text = "状態を取得できず未検証です: "+next(s["reason"] for s in steps.values() if s["status"] == "unavailable")
        else:
            text = "再開まで進まず、状態の検査は途中です"
        return dict(out, summary=text)

    def result(self, out):
        """報告用の値。刻みの記録を頼まれていれば書き出す。"""
        report = self._resume()
        if not self.tracing:
            return report
        current = self.trace()
        path = Path(out)/"replay_trace.json"
        if self.reference is not None:
            path = path.with_name("replay_trace_new.json")  # 基準にした初回の記録を残す
            report["regeneration"] = compare_traces(self.reference, current)
        path = write_trace(path, current)
        report["trace_file"] = str(path)
        report["trace_ticks"] = len(self.ticks)
        report["trace_unavailable"] = sum("error" in row for row in self.ticks)
        return report
