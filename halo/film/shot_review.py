# Copyright (c) 2027 Lida
"""Route a film review to the actual Film Studio editor without writing the project."""
import json
import math
import os
from pathlib import Path
import re
import time
from types import SimpleNamespace

from .. import notes_ask

FILM = re.compile(r"構図|カメラ|レンズ|魚眼|画角|カット(?!ソー)|絵コンテ|映像|フレーミング|アングル|"
                  r"\b(?:shots?|camera|lens|framing|composition|fisheye|storyboard)\b", re.I)
NUMBER = re.compile(r"(?:カット|\bshot|\bcut)\s*[#＃]?\s*(\d+)|(\d+)\s*カット目", re.I)


def source(project):
    path = Path(project).resolve()
    return path / "project.json" if path.is_dir() else path


def select(project, question, shot=None):
    """An explicit shot wins. Pose/part questionnaires stay with 3D Notes."""
    if shot is None and (question["spots"] or question["toggles"] or
                         not FILM.search(question["question"])):
        return None
    from .studio import TimelineModel, _read_project_bytes
    from ..graphics import read_for_save
    path = source(project)
    raw = _read_project_bytes(path)
    data = read_for_save(raw.decode("utf-8-sig"))
    shots = (data.get("movie") or {}).get("shots")
    if not shots:
        if shot is None:
            return None
        raise ValueError("この作品には確認できるカットがありません")
    if shot is None:
        number = NUMBER.search(question["question"])
        shot = next(filter(None, number.groups())) if number else "1"
    if str(shot).isdecimal():
        index = int(shot) - 1
    else:
        index = next((i for i, q in enumerate(shots) if q.get("name") == shot), -1)
    if not 0 <= index < len(shots):
        raise ValueError(f"カット {shot} がありません。1〜{len(shots)} またはカット名を指定してください")
    model = TimelineModel(data, path)
    model._saved_bytes = raw
    return model, index


def withdraw(project, pid):
    """A private, per-process request card allows cancellation without a web listener."""
    path = source(project)
    cards = []
    for card in (notes_ask.DESK / "film").glob("*.json"):
        if not card.stem.isdecimal() or (pid and int(card.stem) != pid):
            continue
        try:
            saved = json.loads(card.read_text(encoding="utf8"))
        except (OSError, ValueError):
            continue
        if (isinstance(saved, dict) and isinstance(saved.get("deadline"), (int, float))
                and saved["deadline"] >= time.time() and isinstance(saved.get("source"), str)
                and Path(saved["source"]) == path):
            cards.append(card)
    if not cards:
        return None
    if len(cards) > 1 or (not pid and any(notes_ask.DESK.glob(f"{path.parent.name}_*.json"))):
        raise ValueError("確認が複数あります。--ask-close に番号を指定してください")
    cards[0].unlink(missing_ok=True)
    return {"取り下げ": int(cards[0].stem)}


def run(model, index, question, hours, say=print):
    import tkinter as tk
    from ..core import sim_policy
    from ..core.mac_tk import desktop_available
    from .reframe import open_editor
    if not desktop_available():
        raise RuntimeError("構図メモの確認にはデスクトップ画面が必要です")
    if hours <= 0 or not math.isfinite(hours*3600):
        raise ValueError("--hours は正の時間を指定してください")
    pid = os.getpid()
    deadline = time.time() + hours*3600
    card = notes_ask.DESK / "film" / f"{pid}.json"
    card.parent.mkdir(parents=True, exist_ok=True)
    root = tk.Tk()
    root.withdraw()
    review = dict(question, answer=None, reason="closed")
    try:
        from ..ui import theme
        theme.apply(root)
        desk = SimpleNamespace(root=root, model=model, selected=index, playing=False,
                               playhead=model.shot_spans()[index][3],
                               _sim_plan=lambda: sim_policy.runtime("film"))
        win = open_editor(desk, review)
        win.update_idletasks()
        win.lift()
        win.focus_force()
        card.write_text(json.dumps(dict(source=str(model.path), deadline=deadline)), encoding="utf8")
        say(json.dumps(dict(画面="Film Studio / 構図メモ", カット=index+1,
                            質問=question["question"], 確認番号=pid,
                            取り下げ=f'python -m halo notes "{model.path}" --ask-close {pid}'),
                       ensure_ascii=False), flush=True)

        def check():
            if not card.exists() or time.time() >= deadline:
                review["reason"] = "withdrawn" if not card.exists() else "timeout"
                win.event_generate("<<WithdrawReview>>")
            else:
                win.after(250, check)
        win.after(250, check)
        root.wait_window(win)
    finally:
        card.unlink(missing_ok=True)
        root.destroy()
    return dict(question=question["question"], shot=index+1, answer=review["answer"],
                status="answered" if review["answer"] else review["reason"], saved=False)
