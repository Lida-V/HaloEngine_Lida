# Copyright (c) 2026 Lida
"""演技・カメラ・効果・音を、1つの合図で同じコマにそろえる（VS06）。

合図の書き方
{"id": "打撃", "shot": 0, "t": 0.625, "clock": "motion", "seconds": 0.4, "hold": "pause", "cut": "stop",
 "out": [{"to": "fx", "type": "flash"}, {"to": "sound", "kind": "hit"}]}
- t はカットの頭からの秒。clock="motion" は動きの時刻で、止めや速度の変更に付いていく。"film" は画面の時刻。
- seconds は続く長さ。hold="pause" は動きが止まっている間は進めず、"continue" は進める。
- cut="stop" はカットの終わりで止め、"continue" は次のカットへ続ける。
- to は fx（画面の作画・閃光・揺れ）、vfx（立体の効果）、expression（表情）、sound（音）。

compile() が合図のコマと 1/120 秒の刻みを決め、place() が動画の設計へ、Conductor が操作時の送信へ渡す。
どちらも同じ表を読むので、動画と操作で時刻が分かれない。

python -m halo.control.cues <作品> [--write]
作品フォルダの cues.json（合図の配列）から表を出す。--write は合図を書き込んだ写し project.cues.json を作り、元は変えない。
同じ内容なら写しを再利用し、違う場合は project.cues.json.2 から順に空き番号を使う。
動画は python -m halo movie <返り値の project>。音は返り値の sound を sound.json の events に加える。
"""
from __future__ import annotations

import argparse
import copy
from fractions import Fraction
import json
import math
from pathlib import Path
import sys

import numpy as np

from ..film import sakuga
from .events import EventBus
from .runtime import TICK_HZ, BranchScope, Runtime, Task

CHANNELS = ("fx", "vfx", "expression", "sound")
FIELDS = {"id", "shot", "t", "clock", "seconds", "hold", "cut", "order", "out"}


def _number(value, path, low=0., high=86400.):
    if type(value) not in (int, float) or not math.isfinite(value) or not low <= value <= high:
        raise ValueError(f"{path}: {low:g}〜{high:g} の数値が必要です")
    return float(value)


def check(cues, shots):
    """合図の列を検査し、既定値を入れた写しを返す。"""
    if not isinstance(cues, list):
        raise ValueError("cues: 合図の配列が必要です")
    out, seen = [], set()
    for i, cue in enumerate(cues):
        path = f"cues[{i}]"
        if not isinstance(cue, dict) or set(cue) - FIELDS or not {"id", "t", "out"} <= set(cue):
            raise ValueError(f"{path}: id, t, out が必要です。使えるのは {', '.join(sorted(FIELDS))}")
        q = dict(dict(shot=0, clock="motion", seconds=None, hold="continue", cut="stop", order=0), **copy.deepcopy(cue))
        if not isinstance(q["id"], str) or not q["id"].strip() or q["id"] in seen:
            raise ValueError(f"{path}.id: 重複しない名前が必要です")
        seen.add(q["id"])
        if type(q["shot"]) is not int or not 0 <= q["shot"] < shots:
            raise ValueError(f"{path}.shot: 0〜{shots-1} のカット番号が必要です")
        if type(q["order"]) is not int:
            raise ValueError(f"{path}.order: 整数が必要です")
        q["t"] = _number(q["t"], path+".t")
        if q["seconds"] is not None:
            q["seconds"] = _number(q["seconds"], path+".seconds", 1e-3)
        for key, choices in (("clock", ("motion", "film")), ("hold", ("continue", "pause")), ("cut", ("stop", "continue"))):
            if q[key] not in choices:
                raise ValueError(f"{path}.{key}: {' / '.join(choices)} のいずれかです")
        if not isinstance(q["out"], list) or not q["out"]:
            raise ValueError(f"{path}.out: 出力を1つ以上書いてください")
        for j, item in enumerate(q["out"]):
            if not isinstance(item, dict) or item.get("to") not in CHANNELS:
                raise ValueError(f"{path}.out[{j}].to: {' / '.join(CHANNELS)} のいずれかです")
            if "t" in item:
                raise ValueError(f"{path}.out[{j}].t: 時刻は合図の t だけで決めます")
        out.append(q)
    return out


def frame_tick(frame, fps):
    """コマ → そのコマを表示し始める刻み。端数は、表示より先に音が出ないよう切り上げる。"""
    return math.ceil(Fraction(int(frame)*TICK_HZ) / Fraction(str(fps)))


def compile(cues, source, cuts, fps):
    """source はコマごとの動きのコマ番号（film.effects.clock か、Motion Studio の source_time_frame）。
    cuts は film.shot_frames の (始まり, コマ数)。"""
    source = np.asarray(source, float)
    cuts = [tuple(map(int, c)) for c in cuts]
    if source.ndim != 1 or not np.isfinite(source).all() or not cuts or cuts[-1][0]+cuts[-1][1] != len(source):
        raise ValueError("コマごとの時刻とカットの長さが合いません")
    if any(a+n != b for (a, n), (b, _) in zip(cuts, cuts[1:])) or cuts[0][0] != 0:
        raise ValueError("カットが連続していません")
    fps = _number(fps, "fps", 1, 1000)
    # 動きが進んだ量。カットの変わり目は1コマ進んだとみなす。
    pace = np.maximum(np.diff(source), 0)
    for a, _ in cuts[1:]:
        pace[a-1] = 1
    travelled = np.r_[0., np.cumsum(pace)]
    rows = []
    for q in check(cues, len(cuts)):
        a, n = cuts[q["shot"]]
        now = source[a:a+n] - a if q["clock"] == "motion" else np.arange(n)
        hit = np.flatnonzero(now >= q["t"]*fps - 1e-6)
        if not len(hit):
            raise ValueError(f"合図 {q['id']}: カット {q['shot']} の中では {q['t']:g} 秒に届きません")
        first = a + int(hit[0])
        last, ends = first, "end"
        if q["seconds"] is not None:
            run = travelled if q["hold"] == "pause" else np.arange(len(source))
            late = np.flatnonzero(run[first:] - run[first] >= q["seconds"]*fps - 1e-6)
            last = first + int(late[0]) if len(late) else len(source)
            if last > a+n and q["cut"] == "stop":
                last, ends = a+n, "cut"
            last = max(last, first+1)
        rows.append(dict(id=q["id"], shot=q["shot"], order=q["order"], cut=q["cut"], first=first, last=last, ends=ends,
                         tick=frame_tick(first, fps), end_tick=frame_tick(last, fps), out=q["out"]))
    rows.sort(key=lambda r: (r["tick"], r["order"], r["id"]))
    return dict(version=1, fps=fps, frames=len(source), ticks=frame_tick(len(source), fps),
                cuts=[dict(first=a, frames=n, tick=frame_tick(a, fps)) for a, n in cuts], cues=rows)


def active(plan, frame):
    """そのコマで続いている合図。"""
    return [r["id"] for r in plan["cues"] if r["first"] <= frame < max(r["last"], r["first"]+1)]


def place(movie, plan, events=()):
    """動画の設計と音の出来事へ写す → (movie の写し, events の写し)。元は変えない。"""
    movie, events = copy.deepcopy(movie), copy.deepcopy(list(events))
    fps = plan["fps"]
    if len(movie["shots"]) != len(plan["cuts"]):
        raise ValueError("合図を作ったときとカットの数が違います")
    for row in plan["cues"]:
        cut = plan["cuts"][row["shot"]]
        local = (row["first"]-cut["first"])/fps
        length = (row["last"]-row["first"])/fps
        shot = movie["shots"][row["shot"]]
        for item in row["out"]:
            settings = {k: v for k, v in item.items() if k != "to"}
            if item["to"] == "sound":
                events.append(dict(settings, t=row["first"]/fps))
                continue
            if row["last"] > cut["first"]+cut["frames"]:
                raise ValueError(f"合図 {row['id']}: {item['to']} はカットを越えて続けられません。cut を stop にしてください")
            if item["to"] == "expression":
                # 表情のキーは顔全体を置き換える。長さがあれば、終わりで合図の前の表情へ戻す。
                keys = shot.setdefault("expression", [])
                back = _expression_at(movie["shots"], row["shot"], local)
                over = {k: settings[k] for k in ("over",) if k in settings}
                keys.append(dict(settings, t=local))
                if length:
                    keys.append(dict(back, t=local+length, **over))
                keys.sort(key=lambda k: k.get("t", 0))
            else:
                if item["to"] == "fx" and settings["type"] in sakuga.LATE:
                    settings.setdefault("snap", True)               # 合図のコマから印を見せる
                shot.setdefault(item["to"], []).append(dict(settings, t=local, **(
                    dict(seconds=length) if length else {})))
    return movie, events


def _expression_at(shots, index, t):
    """その時刻で効いている表情。無ければ、前のカットの最後の表情が続いている。"""
    for i in range(index, -1, -1):
        keys = [k for k in shots[i].get("expression", []) if i < index or k.get("t", 0) <= t]
        if keys:
            return {n: v for n, v in max(keys, key=lambda k: k.get("t", 0)).items() if n not in ("t", "over")}
    return {}


class Conductor:
    """操作時の進行。刻みごとに、始まり・終わり・中止を1回だけ送る。

    sink(effect) へ渡る effect.kind は "start" / "stop"、payload は id・to・設定・reason。
    描画の間隔に関係なく、同じ刻みで同じ順に送る。
    """
    def __init__(self, plan, scene_gen=0):
        if plan.get("version") != 1:
            raise ValueError("対応しない合図の表です")
        self.plan = copy.deepcopy(plan)
        self.runtime = Runtime()
        self.bus = EventBus(scene_gen)
        self.next = 0
        self.shot = -1
        self.state = "ready"
        self.runtime.add_scope(BranchScope("movie"))

    @property
    def tick(self):
        return self.runtime.tick

    def _cue(self, name):
        return next(r for r in self.plan["cues"] if r["id"] == name)

    def _stop(self, tx, name, reason):
        for j, item in enumerate(self._cue(name)["out"]):
            tx.stage("stop", f"cue:{name}:{j}", dict(id=name, to=item["to"], reason=reason))

    def _tick(self, tx, before):
        """今の刻みの、終わり → カットの切り替え → 始まり。"""
        for event in self.runtime.events[before:]:
            if event["kind"] == "task_completed":
                self._stop(tx, event["task_id"], self._cue(event["task_id"])["ends"])
        cuts = self.plan["cuts"]
        while self.shot+1 < len(cuts) and cuts[self.shot+1]["tick"] <= self.tick:
            if self.shot >= 0:
                self._close(tx, f"shot:{self.shot}", "cut")
            self.shot += 1
            self.runtime.add_scope(BranchScope(f"shot:{self.shot}", parent_scope="movie"))
        rows = self.plan["cues"]
        while self.next < len(rows) and rows[self.next]["tick"] <= self.tick:
            row = rows[self.next]
            self.next += 1
            for j, item in enumerate(row["out"]):
                settings = {k: v for k, v in item.items() if k != "to"}
                tx.stage("start", f"cue:{row['id']}:{j}", dict(id=row["id"], to=item["to"], settings=settings, frame=row["first"]))
            if row["end_tick"] > row["tick"]:
                scope = "movie" if row["cut"] == "continue" else f"shot:{row['shot']}"
                self.runtime.add_task(Task(row["id"], duration_ticks=row["end_tick"]-row["tick"], order=row["order"], scope_id=scope))
        if self.tick >= self.plan["ticks"]:
            self._close(tx, "movie", "film_end")
            self.state = "done"

    def _close(self, tx, scope, reason):
        for name in self.runtime.close_scope(scope, reason=reason):
            self._stop(tx, name, reason)

    def advance(self, tick, sink=None):
        """指定の刻みまで進め、確定した出力を sink へ渡す。→ この呼び出しで送れた出力"""
        if type(tick) is not int or tick < self.tick:
            raise ValueError("刻みは今より前へ戻せません。戻すときは保存した状態から復元してください")
        if self.state == "ready":
            with self.bus.begin_tick(0) as tx:
                self.state = "playing"
                self._tick(tx, len(self.runtime.events))
                tx.commit()
        while self.state == "playing" and self.tick < tick:
            before = len(self.runtime.events)
            with self.bus.begin_tick(self.tick+1) as tx:
                self.runtime.step(1)
                self._tick(tx, before)
                tx.commit()
        return self.bus.dispatch(sink) if sink else []

    def interrupt(self, reason="interrupted", sink=None):
        """中断。続いている物を止め、まだ始まっていない合図は送らない。"""
        if self.state not in ("ready", "playing"):
            return []
        with self.bus.begin_tick(self.tick) as tx:
            self._close(tx, "movie", reason)
            self.state = "interrupted"
            tx.commit()
        return self.bus.dispatch(sink) if sink else []

    def snapshot(self):
        return dict(version=1, plan=copy.deepcopy(self.plan), runtime=self.runtime.snapshot(), bus=self.bus.snapshot(),
                    next=self.next, shot=self.shot, state=self.state)

    @classmethod
    def restore(cls, data):
        def supported(part):
            return isinstance(part, dict) and type(part.get("version")) is int and part["version"] == 1

        if not supported(data) or not supported(data.get("plan")) or not supported(data.get("runtime")):
            raise ValueError("対応しない合図の保存です")
        out = cls(data["plan"])
        out.runtime.restore(data["runtime"])
        out.bus.restore(data["bus"])
        out.next, out.shot, out.state = data["next"], data["shot"], data["state"]
        if "tick" not in data["runtime"] or out.runtime.tick_hz != TICK_HZ:
            raise ValueError("合図の時計が不正です")
        out._check_position()
        return out

    def _check_position(self):
        total = self.plan["ticks"]
        if (type(total) is not int or total <= 0 or self.tick > total
                or type(self.next) is not int or type(self.shot) is not int
                or self.state not in ("ready", "playing", "interrupted", "done")):
            raise ValueError("合図の再開位置が不正です")
        movie = self.runtime.scopes.get("movie")
        if (movie is None or movie.is_done != (self.state in ("interrupted", "done"))
                or (self.state == "done") != (self.tick == total)):
            raise ValueError("合図の終了状態が一致しません")

        # advance(0) の前と後は同じ刻み。中断したときも最初のカットの有無で区別する。
        started = "shot:0" in self.runtime.scopes
        if (started and self.state == "ready") or (
                not started and (self.tick or self.state not in ("ready", "interrupted"))):
            raise ValueError("合図の開始状態が一致しません")

        def passed(rows):
            if not isinstance(rows, list):
                raise ValueError("合図の表が不正です")
            count, previous = 0, 0
            for row in rows:
                tick = row.get("tick") if isinstance(row, dict) else None
                if type(tick) is not int or not previous <= tick <= total:
                    raise ValueError("合図の表の刻みが不正です")
                previous = tick
                if started and tick <= self.tick:
                    count += 1
            return count

        cuts = self.plan["cuts"]
        shot = passed(cuts) - 1
        if (not cuts or cuts[0]["tick"] != 0 or self.shot != shot
                or (started and f"shot:{shot}" not in self.runtime.scopes)
                or self.next != passed(self.plan["cues"])):
            raise ValueError("合図の再開位置が表と一致しません")


def _write_copy(path, sources, out):
    """読み込んだ設計と合図が変わっていないときだけ、完成した写しを公開する。"""
    from itertools import count
    from tempfile import TemporaryDirectory
    from ..portable import _output_state

    def check_sources():
        for source, original in sources.items():
            if not source.is_file() or source.read_bytes() != original:
                raise ValueError(f"処理中に入力が変更されました: {source}")

    data = json.dumps(out, ensure_ascii=False, indent=1, allow_nan=False).encode("utf8")
    for n in count(1):
        # 番号を拡張子の後ろに置く。別名の *.json はゲーム再開時に設計の変更として扱われる。
        dest = path.with_name("project.cues.json" if n == 1 else f"project.cues.json.{n}")
        state = _output_state(dest)
        if state is None:
            break
        if any(dest.samefile(src) for src in sources):
            raise ValueError(f"合図の写しと入力が重なります: {dest}")
        if state[2] == len(data) and dest.read_bytes() == data:
            check_sources()
            if _output_state(dest) != state:
                raise ValueError(f"処理中に写しが変更されました: {dest}")
            return dest
    with TemporaryDirectory(dir=path.parent, prefix=".halo-cues-") as tmp:
        staged = Path(tmp) / dest.name
        staged.write_bytes(data)
        check_sources()
        # 書き込み中に同名のファイルが作られても置換しない。
        if sys.platform == "win32":
            staged.rename(dest)
        else:
            dest.hardlink_to(staged)
    return dest


def main():
    from .. import spec as S
    from ..film.camera import shot_frames
    from ..film.effects import clock
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("project", type=Path)
    p.add_argument("--write", action="store_true")
    args = p.parse_args()
    path = args.project / "project.json" if args.project.is_dir() else args.project
    try:
        original = path.read_bytes()
        raw = json.loads(original.decode("utf-8-sig"))
        movie = S.normalize(raw)["movie"]
        if not movie or not movie["shots"]:
            raise ValueError("movie.shots が必要です")
        cues = path.parent / "cues.json"
        sheet_data = cues.read_bytes()
        sheet = json.loads(sheet_data.decode("utf-8-sig"))
        plan = compile(sheet, clock(movie["shots"], movie["fps"]), shot_frames(movie["shots"], movie["fps"]), movie["fps"])
        placed, sound = place(raw["movie"], plan)
        out = dict(raw, movie=placed)
        S.normalize(copy.deepcopy(out))
        report = dict(ok=True, fps=plan["fps"], frames=plan["frames"], sound=sound,
                      cues=[{k: r[k] for k in ("id", "shot", "first", "last", "ends", "tick")} for r in plan["cues"]])
        if args.write:
            report["project"] = str(_write_copy(path, {path: original, cues: sheet_data}, out))
    except (ValueError, KeyError, OSError) as e:
        report = dict(ok=False, error=str(e))
    print(json.dumps(report, ensure_ascii=False, indent=1))
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf8")
    raise SystemExit(main())
