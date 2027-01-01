# Copyright (c) 2026 Lida
"""場面内の配置を1個ずつ編集。ドラッグ中は仮表示し、確定時だけ世界を組み直す。"""
from copy import deepcopy
import hashlib
import json
from pathlib import Path

import numpy as np


def pose(o):
    return dict(at=[float(o["x"]), float(o["y"])], turn=o["turn"], scale=o["scale"], lift=o["lift"])


def angle(turn):
    if not np.isfinite(turn): raise ValueError("角度が有限の数ではありません")
    return turn if -360 <= turn <= 360 else (turn + 180) % 360 - 180


class Editor:
    def __init__(self, project):
        from .graphics import read_for_save, read_saved_bytes
        from .portable import _output_state
        from .world.placement import check_pose
        path = Path(project)
        self.path = path.resolve() / "project.json" if path.is_dir() else path.parent.resolve() / path.name
        self.history = self.path.with_suffix(".layout-history.json")
        def versions():
            return [_output_state(f, restoring=True) for f in (self.path, self.history)]
        states = versions()
        self.original = read_saved_bytes(self.path, label="作品")
        self.history_bytes = read_saved_bytes(self.history, label="配置履歴") if states[1] else None
        if versions() != states:
            raise ValueError("読み込み中に作品か配置履歴が変更されました。開き直してください")
        self.selected = None
        self.time = None
        self._load(read_for_save(self.original.decode("utf-8-sig")))
        self.past, self.future = [], []
        self.warning = ""
        self.history_error = ""
        if self.history_bytes is not None:
            try:
                h = read_for_save(self.history_bytes.decode("utf-8-sig"))
                if type(h["version"]) is not int or h["version"] != 1:
                    raise ValueError()
                for stack in (h["past"], h["future"]):
                    if not isinstance(stack, list): raise ValueError()
                    for entry in stack:
                        if not isinstance(entry, list) or len(entry) != 4 or not isinstance(entry[0], str):
                            raise ValueError()
                        for value in entry[2:]:
                            if entry[0]=="@land":
                                if not isinstance(value,dict) or set(value)-{"brushes","river","items","surfaces"}:
                                    raise ValueError()
                            elif value is not None:check_pose(value)
                if len(h["past"]) + len(h["future"]) > 100:
                    raise ValueError()
                if h["project"] == hashlib.sha256(self.original).hexdigest():
                    self.past, self.future = h["past"], h["future"]
                else:
                    self.warning = "作品と履歴が一致しないため、以前の履歴は使いません"
            except (KeyError, ValueError, TypeError):
                self.history_error = f"配置履歴を読み込めないため保存できません。控えを取って確認してください（{self.history}）"
                self.warning = self.history_error
        self.saved = deepcopy(self.raw)
        self.saved_history = self.past.copy(), self.future.copy()

    def _load(self, raw):
        from . import spec, stage
        # normalize は省略されたカット名などを補う。編集対象外の値を保存時に変えない。
        cfg = spec.normalize(deepcopy(raw))
        w = stage._build_world(cfg["world"], self.path.parent)
        objects = {o["key"]: o for o in w.objects}
        if len(objects) != len(w.objects): raise ValueError("配置の識別子が重複しています")
        self.raw, self.world, self.objects, self.look = raw, w, objects, cfg["look"]

    @property
    def dirty(self):
        return self.raw != self.saved

    @property
    def unsaved(self):
        # 全部取り消して作品が元と同じでも、再開後にやり直せるようにする。
        return self.dirty or (self.past, self.future) != self.saved_history

    @property
    def current(self):
        if self.selected not in self.objects: raise ValueError("対象を選択してください")
        return self.at(self.selected)

    def at(self, key):
        from .world.tracks import state
        return state(self.world, self.objects[key], self.time)

    def seek(self, t):
        from .world.tracks import time_value
        self.time = None if t is None else time_value(t)

    def select(self, key):
        if key is not None and key not in self.objects: raise ValueError(f"配置 {key} がありません")
        self.selected = key

    def _apply(self, entry, undo):
        key, old_id, before, after = entry
        if key=="@land":
            raw=deepcopy(self.raw)
            world=raw.setdefault("world",{})
            source,target=(after,before) if undo else (before,after)
            if source.keys()!=target.keys() or any(world.get(k)!=v for k,v in source.items()):
                raise ValueError("地形と履歴が一致しません")
            for k,v in target.items():
                if v is None:world.pop(k,None)
                else:world[k]=deepcopy(v)
            self._load(raw)
            self.selected=None
            return
        if key not in self.objects: raise ValueError(f"履歴の対象 {key} がありません")
        o = self.objects[key]
        slot = o["slot"]
        raw = deepcopy(self.raw)
        item = raw["world"]["items"][o["source"]]
        changes = item.setdefault("layout", {})
        if changes.get(slot) != (after if undo else before): raise ValueError("配置と履歴が一致しません")
        value = before if undo else after
        if value is None: changes.pop(slot, None)
        else: changes[slot] = value
        if not changes: item.pop("layout")
        if undo and old_id is None: item.pop("id", None)
        else: item["id"] = key.split(":")[0]
        self._load(raw)
        self.selected = key

    def landscape(self, **changes):
        """地形と従属する配置の変更をひとつの履歴にする。組立失敗時は元の場面を保つ。"""
        if self.time is not None:raise ValueError("基本配置で地形を編集してください")
        if set(changes)-{"brushes","river","items","surfaces"}:raise ValueError("地形の項目を確認してください")
        before={k:self.raw.get("world",{}).get(k) for k in changes}
        if before==changes:return
        record=deepcopy(["@land",None,before,changes])
        self._apply(record,False)
        self.past=(self.past+[record])[-100:]
        self.future.clear()

    def edit(self, *, delete=False, **fields):
        from .world.placement import check_pose
        o = self.current
        check_pose(fields, key=self.time is not None)
        item = self.raw["world"]["items"][o["source"]]
        old = item.get("layout", {}).get(o["slot"])
        new = dict(old or {})
        if self.time is None:
            if delete: raise ValueError("削除する時刻を指定してください")
            new.update({k: v for k, v in fields.items() if v != pose(o)[k]})
        else:
            keys = new.get("keys", [])
            keep = [k for k in keys if k["t"] != self.time]
            if delete and len(keys) == len(keep): raise ValueError("この時刻にキーはありません")
            if not delete: keep.append(dict(t=self.time, **(pose(o) | fields)))
            if keep: new["keys"] = sorted(keep, key=lambda k: k["t"])
            else: new.pop("keys", None)
        if (new or None) == old: return
        entry = [self.selected, item.get("id"), old, new or None]
        self._apply(entry, False)
        self.past.append(entry)
        self.past = self.past[-100:]
        self.future.clear()

    def transform(self, move=None, turn=None, scale=None):
        p = pose(self.current)
        fields = {}
        if move is not None:
            dx, dy, dz = move
            fields["at"] = [p["at"][0] + dx, p["at"][1] + dy]
            fields["lift"] = p["lift"] + dz
        if turn is not None:
            value = p["turn"] + turn
            fields["turn"] = angle(value) if self.time is None else value
        if scale is not None: fields["scale"] = p["scale"] * scale
        self.edit(**fields)

    def shape_edit(self, op):
        """選択中の配置へ局所形状編集 op を1件追加する（履歴・Undo/Redo 対応）。"""
        from .world.shape_edit import validate_edits
        if self.time is not None:
            raise ValueError("形状編集はキーフレーム時刻ではなく基本配置で指定してください")
        validate_edits([op], "edits")
        o = self.current
        item = self.raw["world"]["items"][o["source"]]
        old = item.get("layout", {}).get(o["slot"])
        new = deepcopy(old) if old else {}
        new.setdefault("edits", []).append(deepcopy(op))
        entry = [self.selected, item.get("id"), deepcopy(old), new]
        self._apply(entry, False)
        self.past.append(entry)
        self.past = self.past[-100:]
        self.future.clear()

    def clear_shape_edits(self):
        """選択中の配置の個別形状編集をすべて削除する（履歴・Undo/Redo 対応）。"""
        if self.time is not None:
            raise ValueError("形状編集の削除はキーフレーム時刻ではなく基本配置で指定してください")
        o = self.current
        item = self.raw["world"]["items"][o["source"]]
        old = item.get("layout", {}).get(o["slot"])
        if not old or "edits" not in old:
            return
        new = deepcopy(old)
        new.pop("edits", None)
        entry = [self.selected, item.get("id"), deepcopy(old), new or None]
        self._apply(entry, False)
        self.past.append(entry)
        self.past = self.past[-100:]
        self.future.clear()

    def undo(self, redo=False):
        src, dst = (self.future, self.past) if redo else (self.past, self.future)
        if not src: raise ValueError("やり直す操作がありません" if redo else "取り消す操作がありません")
        self._apply(src[-1], not redo)
        dst.append(src.pop())

    def save(self):
        from .portable import save_documents, snapshot_output
        if not self.unsaved: return
        if self.history_error:
            raise ValueError(self.history_error)
        before = {}
        for path, expected in ((self.path, self.original), (self.history, self.history_bytes)):
            before[path], current = snapshot_output(path)
            if current != expected:
                raise ValueError(f"{path.name} に他の変更が保存されています。上書きせずに中止しました。開き直してください")
        data = self.original
        if self.dirty:
            data = (json.dumps(self.raw, ensure_ascii=False, indent=2, allow_nan=False) + "\n").encode()
        h = dict(version=1, project=hashlib.sha256(data).hexdigest(), past=self.past, future=self.future)
        history = json.dumps(h, ensure_ascii=False, allow_nan=False).encode()
        if data == self.original:
            save_documents({self.history: history}, before, {}, keep={self.path})
        else:
            save_documents({self.path: data, self.history: history}, before, {})
        self.original, self.saved = data, deepcopy(self.raw)
        self.saved_history = self.past.copy(), self.future.copy()
        self.history_bytes = history
        self.warning = ""

    def report(self):
        return dict(project=str(self.path), selected=self.selected, unsaved=self.unsaved,
                    undo=len(self.past), redo=len(self.future), warning=self.warning, notes=self.world.notes,
                    bridges=getattr(self.world,"bridges",[]),brushes=len(self.raw.get("world",{}).get("brushes",[])),
                    time=self.time, objects=[dict(id=k, type=o["type"], file=o.get("file"),
                            keys=o.get("keys", []), edits=o.get("edits", []), **pose(self.at(k)))
                             for k, o in self.objects.items()])


def command(a):
    ed = Editor(a.project)
    if a.select: ed.select(a.select)
    change = any(v is not None for v in (a.move, a.turn, a.scale))
    keyed = a.key is not None or a.delete_key is not None
    shaped = bool(a.shape_do) or bool(a.shape_clear)
    if (change or keyed or shaped) and (a.undo or a.redo): raise ValueError("履歴の操作と変形は別々に指定してください")
    if a.delete_key is not None and (change or shaped): raise ValueError("キー削除と変形は同時に指定できません")
    if a.time is not None and change: raise ValueError("キーの記録は --key で時刻を指定してください")
    if shaped and (a.time is not None or a.key is not None): raise ValueError("形状編集は --time / --key と同時に指定できません")
    ed.seek(next((t for t in (a.key, a.delete_key, a.time) if t is not None), None))
    if a.delete_key is not None: ed.edit(delete=True)
    elif change or keyed: ed.transform(a.move, a.turn, a.scale)
    if a.shape_clear: ed.clear_shape_edits()
    for raw_op in (a.shape_do or ()):
        try:
            op = json.loads(raw_op)
        except json.JSONDecodeError as exc:
            raise ValueError(f"--shape-do: JSON の解析に失敗しました。{exc}") from exc
        ed.shape_edit(op)
    if a.undo or a.redo: ed.undo(redo=a.redo)
    if a.preview:
        from .diagnostic import png_bytes
        from .layout_window import View
        from .portable import _output_state, save_documents
        from PIL import Image
        target = Path(a.preview)
        if target.suffix.lower() != ".png": raise ValueError("プレビューは .png を指定してください")
        folder = target.parent.resolve()
        if _output_state(target) is not None:
            raise ValueError("確認図は未使用のファイル名を指定してください")
        view = View(ed)
        view.focus()
        png = png_bytes(Image.fromarray(view.draw((960, 540))))
        if target.parent.resolve() != folder:
            raise ValueError("描画中に確認図の保存先が変わりました")
        target.parent.mkdir(parents=True, exist_ok=True)
        save_documents({target: png}, {target: None}, {ed.path: ed.original})
    if a.save: ed.save()
    if not any((a.list, a.preview, a.save, change, keyed, shaped, a.time is not None, a.undo, a.redo)):
        from .layout_window import window
        window(ed)
    return ed.report()


def register(parser):
    parser.set_defaults(f=command)
    parser.add_argument("--list", action="store_true", help="配置ID・現在値・登録済みキーを返す")
    parser.add_argument("--select", metavar="ID")
    timing = parser.add_mutually_exclusive_group()
    timing.add_argument("--key", type=float, metavar="秒", help="この時刻の配置に変形を加えてキーを登録・更新")
    timing.add_argument("--delete-key", type=float, metavar="秒", help="選択中の物から指定時刻のキーを削除")
    timing.add_argument("--time", type=float, metavar="秒", help="この時刻の配置を確認")
    parser.add_argument("--move", type=float, nargs=3, metavar=("X", "Y", "Z"), help="移動量 m、Zは地面からの相対高")
    parser.add_argument("--turn", type=float, help="Z軸まわりの回転量（度）")
    parser.add_argument("--scale", type=float, help="現在の大きさに掛ける倍率")
    parser.add_argument("--shape-do", action="append", metavar="JSON", help="選択中の配置へ局所形状編集 JSON を追加（複数回指定可）")
    parser.add_argument("--shape-clear", action="store_true", help="選択中の配置の個別形状編集をすべて削除")
    history = parser.add_mutually_exclusive_group()
    history.add_argument("--undo", action="store_true")
    history.add_argument("--redo", action="store_true")
    parser.add_argument("--preview", metavar="PNG", help="場面の確認図を新規のPNGに書き出す")
    parser.add_argument("--save", action="store_true", help="操作をプロジェクトに保存する")
