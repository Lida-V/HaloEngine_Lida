# Copyright (c) 2026 Lida
"""Film Studio — GUI タイムライン映像編集スタジオ（Celestial Obsidian）。

`TimelineModel` は純 Python（Tk 非依存）で、カットの追加・複製・並替え・分割・削除、
Undo/Redo、のび縮み（`stretch`）・3Dスミア（`smear`）・コマ打ち（`timing`）・遠近誇張、
作画演出（`fx`）、字幕、トランジション、アナログ効果（VHS / CRT / フィルム）を編集・保存できる。
"""
from copy import deepcopy
import json
import os
from pathlib import Path
import subprocess
import sys
import threading

import numpy as np

from .. import drawn, graphics, spec as S
from ..core.geom import ROOT
from ..i18n import t as _t_i18n


def _t(ja, en, zh=None):
    return _t_i18n(ja, en=en, zh=zh)
from . import analog as _analog
from . import camera as _camera
from . import effects as _effects
from . import sakuga as _sakuga

DEFAULT_FPS = 24
DEFAULT_SIZE = [960, 540]
MAX_HISTORY = 50
PREVIEW_SIZE = (480, 270)

FX_CHOICES = tuple(sorted(_sakuga.KINDS)) + tuple(k for k in _effects.FX if k not in _sakuga.KINDS)
MOTION_CHOICES = ("idle", "walk", "run", "jump", "wave")
CAMERA_CHOICES = tuple(_camera.TYPES)
ANALOG_CHOICES = ("none", "vhs", "crt", "film")
FORESHORTEN_CHOICES = ("", "hand_r", "hand_l", "foot_r", "foot_l")
TRANSITION_CHOICES = ("", "cut", "fade")
STRETCH_MODES = ("none", "auto", "keys")
PIVOT_CHOICES = ("pelvis", "feet")
PART_CHOICES = _effects.STRETCH_PARTS

ANIMEFX_PRESETS = {
    "landing_squash": {
        "label": "着地スクアッシュ",
        "stretch": [
            {"t": 0.0, "amount": 0.0, "pivot": "feet"},
            {"t": 0.15, "amount": -0.26, "pivot": "feet"},
            {"t": 0.35, "amount": 0.10, "pivot": "pelvis"},
            {"t": 0.55, "amount": 0.0, "pivot": "feet"},
        ],
        "smear": None,
    },
    "dash_stretch": {
        "label": "ダッシュ伸び",
        "stretch": {
            "mode": "auto",
            "amount": 0.22,
            "squash": 0.14,
            "pivot": "pelvis",
            "part": "body",
            "keep_head": True,
        },
        "smear": None,
    },
    "punch_smear": {
        "label": "パンチスミア",
        "stretch": None,
        "smear": {
            "limbs": ["hand_r", "hand_l"],
            "threshold": 2.2,
            "gain": 0.22,
            "max_stretch": 0.85,
            "keep_head": True,
        },
    },
    "clear": {
        "label": "リセット",
        "stretch": None,
        "smear": None,
    },
}

# タイムライン配色（Celestial Obsidian トーン）
_COL_SHOT = "#253042"
_COL_SHOT_SEL = "#39301F"
_COL_ANIMEFX_STRETCH = "#E2B86B"
_COL_ANIMEFX_SMEAR = "#72C49A"
_COL_ANIMEFX_STEP = "#8FB8F8"
_COL_ANIMEFX_FORE = "#D49B6A"
_COL_FX = "#5E7EA8"
_COL_FX_IMPACT = "#E06464"
_COL_SUB = "#4E5B70"
_COL_RULER = "#12151C"


def default_spec():
    """引数なし起動時の最小タイムライン見本（エリース素体・2カット）。"""
    return {
        "name": "film_timeline",
        "character": {
            "base": "elyse_body63",
            "hair": {"style": "none"},
            "outfit": {"type": "none"},
        },
        "world": {},
        "movie": {
            "fps": DEFAULT_FPS,
            "size": list(DEFAULT_SIZE),
            "shots": [
                {
                    "name": "cut01",
                    "seconds": 1.5,
                    "motion": {"type": "idle"},
                    "camera": {"type": "front"},
                    "caption": "カット1：待機",
                },
                {
                    "name": "cut02",
                    "seconds": 1.5,
                    "motion": {"type": "walk"},
                    "camera": {"type": "three_quarter"},
                    "stretch": "auto",
                    "smear": True,
                    "fx": [{"t": 0.4, "type": "speed", "seconds": 0.5, "strength": 1.0}],
                    "caption": "カット2：移動＋のび縮み",
                },
            ],
        },
    }


def _motion_label(motion):
    if isinstance(motion, str):
        return motion
    if isinstance(motion, dict):
        return str(motion.get("type", "custom"))
    return "idle"


def _camera_angle(cam):
    if isinstance(cam, dict):
        return str(cam.get("type", "front"))
    return "front"


def _read_project_bytes(path):
    # 読み取り専用の作品も開ける。読み込み中の差し替えや特殊ファイルは拒否する。
    from .cut_join import _open
    with _open(path.resolve(strict=True), {}) as stream:
        return stream.read()


class TimelineModel:
    """純 Python のタイムライン編集モデル（Undo/Redo・保存前検査・編集表出力）。"""

    def __init__(self, spec=None, path=None):
        self.path = Path(path) if path else None
        self._saved_bytes = None
        raw = deepcopy(default_spec() if spec is None else spec)
        movie = raw.setdefault("movie", {})
        movie.setdefault("fps", DEFAULT_FPS)
        movie.setdefault("size", list(DEFAULT_SIZE))
        if not movie.get("shots"):
            movie["shots"] = deepcopy(default_spec()["movie"]["shots"])
        self.spec = raw
        self.undo_stack = []
        self.redo_stack = []
        self.dirty = False

    @classmethod
    def load(cls, path):
        p = Path(path)
        raw = _read_project_bytes(p)
        data = graphics.read_for_save(raw.decode("utf-8-sig"))
        if data.get("format") == "halo_film_edit":
            raise ValueError("編集表ではなく、元の作品のJSONを開いてください")
        model = cls(data, path=p)
        model._saved_bytes = raw
        return model

    @property
    def movie(self):
        return self.spec.setdefault("movie", {"fps": DEFAULT_FPS, "size": list(DEFAULT_SIZE), "shots": []})

    @property
    def fps(self):
        return int(self.movie.get("fps", DEFAULT_FPS))

    @fps.setter
    def fps(self, value):
        v = int(value)
        if not 8 <= v <= 60:
            raise ValueError("FPS は 8〜60 の整数にしてください")
        self.push_undo()
        self.movie["fps"] = v

    @property
    def size(self):
        sz = self.movie.get("size") or DEFAULT_SIZE
        return [int(sz[0]), int(sz[1])]

    @property
    def shots(self):
        return self.movie.setdefault("shots", [])

    def push_undo(self):
        self.undo_stack.append(deepcopy(self.spec))
        if len(self.undo_stack) > MAX_HISTORY:
            del self.undo_stack[0]
        self.redo_stack.clear()
        self.dirty = True

    def undo(self):
        if not self.undo_stack:
            return False
        self.redo_stack.append(deepcopy(self.spec))
        self.spec = self.undo_stack.pop()
        self.dirty = True
        return True

    def redo(self):
        if not self.redo_stack:
            return False
        self.undo_stack.append(deepcopy(self.spec))
        self.spec = self.redo_stack.pop()
        self.dirty = True
        return True

    def shot_spans(self):
        """[(index, start_s, end_s, start_f, count_f), ...]"""
        fps = self.fps
        from .camera import shot_frames
        spans = shot_frames([{"seconds": max(1/fps, float(q.get("seconds", 1)))}
                             for q in self.shots], fps)
        return [(i, f/fps, (f+n)/fps, f, n) for i, (f, n) in enumerate(spans)]

    def total_frames(self):
        spans = self.shot_spans()
        return spans[-1][3] + spans[-1][4] if spans else 0

    def total_seconds(self):
        return self.total_frames() / self.fps if self.fps else 0.0

    def frame_to_shot(self, frame):
        spans = self.shot_spans()
        if not spans:
            return 0, 0.0
        f = max(0, min(int(frame), self.total_frames() - 1))
        for idx, start_s, _end_s, start_f, nf in spans:
            if start_f <= f < start_f + nf:
                return idx, (f - start_f) / self.fps
        last = spans[-1]
        return last[0], max(0.0, (last[4] - 1) / self.fps)

    def time_to_shot(self, sec):
        return self.frame_to_shot(int(round(max(0.0, float(sec)) * self.fps)))

    def _check_index(self, index):
        if not (0 <= index < len(self.shots)):
            raise IndexError(f"カット番号が範囲外です: {index}")

    def add_shot(self, after_index=None, shot=None):
        self.push_undo()
        item = deepcopy(shot) if shot is not None else {
            "name": f"cut{len(self.shots) + 1:02d}",
            "seconds": 1.0,
            "motion": {"type": "idle"},
            "camera": {"type": "front"},
        }
        if after_index is None or not self.shots:
            self.shots.append(item)
            return len(self.shots) - 1
        pos = max(0, min(after_index + 1, len(self.shots)))
        self.shots.insert(pos, item)
        return pos

    def duplicate_shot(self, index):
        self._check_index(index)
        self.push_undo()
        copy = deepcopy(self.shots[index])
        base = str(copy.get("name", f"cut{index + 1:02d}"))
        copy["name"] = f"{base}_copy"
        self.shots.insert(index + 1, copy)
        return index + 1

    def delete_shot(self, index):
        self._check_index(index)
        if len(self.shots) <= 1:
            raise ValueError("最後の1カットは削除できません")
        self.push_undo()
        del self.shots[index]
        return min(index, len(self.shots) - 1)

    def move_shot(self, index, delta):
        self._check_index(index)
        target = index + int(delta)
        if not (0 <= target < len(self.shots)):
            return index
        self.push_undo()
        sh = self.shots.pop(index)
        self.shots.insert(target, sh)
        return target

    def split_shot(self, index, local_sec):
        """カットを指定秒で2分割し、fx の時刻も前後へ振り分ける。"""
        self._check_index(index)
        sh = self.shots[index]
        total = float(sh.get("seconds", 1.0))
        cut = round(float(local_sec), 3)
        min_len = max(1.0 / self.fps, 0.05)
        if not (min_len <= cut <= total - min_len):
            raise ValueError(f"分割位置は {min_len:.2f}〜{total - min_len:.2f} 秒の間にしてください")
        self.push_undo()
        head = deepcopy(sh)
        tail = deepcopy(sh)
        base_name = str(sh.get("name", f"cut{index + 1:02d}"))
        head["name"] = f"{base_name}_a"
        tail["name"] = f"{base_name}_b"
        head["seconds"] = round(cut, 3)
        tail["seconds"] = round(total - cut, 3)

        fx_head, fx_tail = [], []
        for item in sh.get("fx") or []:
            t0 = float(item.get("t", 0.0))
            if t0 < cut - 1e-6:
                fx_head.append(deepcopy(item))
            else:
                shifted = deepcopy(item)
                shifted["t"] = round(max(0.0, t0 - cut), 3)
                fx_tail.append(shifted)
        if fx_head:
            head["fx"] = fx_head
        else:
            head.pop("fx", None)
        if fx_tail:
            tail["fx"] = fx_tail
        else:
            tail.pop("fx", None)
        tail.pop("transition", None)
        self.shots[index] = head
        self.shots.insert(index + 1, tail)
        return index + 1

    def update_shot(self, index, patch):
        self._check_index(index)
        self.push_undo()
        sh = self.shots[index]
        for k, v in patch.items():
            if v is None or v == "" or v == {}:
                sh.pop(k, None)
            else:
                sh[k] = deepcopy(v)
        return sh

    def add_fx(self, index, fx_item):
        self._check_index(index)
        if not isinstance(fx_item, dict) or not fx_item.get("type"):
            raise ValueError("FX には type が必要です")
        self.push_undo()
        self.shots[index].setdefault("fx", []).append(deepcopy(fx_item))

    def remove_fx(self, index, fx_index):
        self._check_index(index)
        fx = self.shots[index].get("fx") or []
        if not (0 <= fx_index < len(fx)):
            raise IndexError(f"FX 番号が範囲外です: {fx_index}")
        self.push_undo()
        del fx[fx_index]
        if not fx:
            self.shots[index].pop("fx", None)

    def validate(self):
        norm = S.normalize(deepcopy(self.spec))
        drawn.validate(norm)
        return norm

    def check_saved(self):
        """最後に開いた版・保存した版と、現在のファイルを照合する。"""
        if self.path is None or self._saved_bytes is None or not self.path.is_file() or (
                _read_project_bytes(self.path) != self._saved_bytes):
            raise ValueError("元の作品が変更または移動されました。別名で保存してください")

    def save(self, path=None):
        dest = Path(path) if path is not None else self.path
        if dest is None:
            raise ValueError("保存先のパスを指定してください")
        before = graphics.save_state(dest)
        if self.path is not None and dest.resolve() == self.path.resolve() and self._saved_bytes is not None:
            self.check_saved()
        elif before is not None:
            raise FileExistsError(f"別のファイルがあります。新しい保存名を指定してください（{dest}）")
        self.validate()
        dest.parent.mkdir(parents=True, exist_ok=True)
        text = graphics.save_json(dest, self.spec, before, indent=2)
        self._saved_bytes = text.replace("\n", os.linesep).encode("utf8")
        self.path = dest
        self.dirty = False
        return dest

    def export_edit_plan(self, path, *, analog=None, srt=None, simulation=None):
        """cut_edit / cut_speed / cut_titles 連携用の編集表 JSON を保存する。"""
        dest = Path(path)
        before = graphics.save_state(dest)
        if self.path is not None and self.path.resolve() == dest.resolve():
            raise ValueError("作品と編集表には別の保存先を指定してください")
        if before is not None:
            current = graphics.read_for_save(_read_project_bytes(dest).decode("utf-8-sig"))
            if (current.get("format") != "halo_film_edit" or current.get("version") != 1
                    or not isinstance(current.get("shots"), list) or "movie" in current):
                raise ValueError("編集表以外のファイルがあります。別の保存先を指定してください")
        dest.parent.mkdir(parents=True, exist_ok=True)
        plan = {
            "format": "halo_film_edit",
            "version": 1,
            "fps": self.fps,
            "size": self.size,
            "total_seconds": round(self.total_seconds(), 3),
            "analog": analog if analog and analog.get("style") != "none" else None,
            "srt": str(srt) if srt else None,
            "simulation": simulation,
            "shots": [
                {
                    "index": idx,
                    "name": sh.get("name", f"cut{idx + 1:02d}"),
                    "start_s": round(start_s, 3),
                    "end_s": round(end_s, 3),
                    "frames": nf,
                    "speed": float(sh.get("speed", 1.0)),
                    "stretch": sh.get("stretch"),
                    "smear": sh.get("smear"),
                    **({"camera": sh["camera"], "place": sh.get("place", [0, 0]),
                        "turn": sh.get("turn", 0)} if "reframe" in (sh.get("camera") or {}) else {}),
                    "caption": sh.get("caption"),
                }
                for (idx, start_s, end_s, _sf, nf), sh in zip(self.shot_spans(), self.shots)
            ],
        }
        graphics.save_json(dest, plan, before, indent=2)
        return dest

    @staticmethod
    def apply_analog(rgb, frame_index, style="none", strength=0.65, seed=7):
        if not style or style == "none" or strength <= 0:
            return rgb
        return _analog.analog(rgb, int(frame_index), style=style, strength=float(strength), seed=int(seed))

    def apply_preset(self, index, name):
        """AnimeFX ワンクリックプリセットをカットへ適用する。"""
        if name not in ANIMEFX_PRESETS:
            raise ValueError(f"不明なプリセットです: {name!r}")
        preset = ANIMEFX_PRESETS[name]
        patch = {
            "stretch": deepcopy(preset["stretch"]),
            "smear": deepcopy(preset["smear"]),
        }
        return self.update_shot(index, patch)


def apply_postprocess_frame(rgb, frame_index, *, analog_cfg=None, srt_cues=None):
    """1 コマの uint8 RGB 配列にアナログ効果と SRT 字幕を焼き込む（純 Python）。"""
    out = rgb
    if analog_cfg and analog_cfg.get("style") not in (None, "none"):
        out = TimelineModel.apply_analog(
            out,
            frame_index,
            style=analog_cfg["style"],
            strength=float(analog_cfg.get("strength", 0.65)),
            seed=int(analog_cfg.get("seed", 7)),
        )
    if srt_cues:
        active = next((c["text"] for c in srt_cues if c["start"] <= frame_index < c["stop"]), None)
        if active:
            from PIL import Image, ImageDraw
            from . import video as _video
            im = Image.fromarray(out).convert("RGBA")
            ov = Image.new("RGBA", im.size, (0, 0, 0, 0))
            dr = ImageDraw.Draw(ov)
            w, h = im.size
            try:
                fnt = _video.font(max(14, min(28, h // 22)))
            except Exception:
                fnt = None
            opts = {"font": fnt, "align": "center"} if fnt else {"align": "center"}
            bbox = dr.multiline_textbbox((0, 0), active, **opts)
            tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
            pad_x, pad_y = 14, 8
            x0 = max(6, (w - tw) // 2 - pad_x)
            x1 = min(w - 6, x0 + tw + 2 * pad_x)
            y1 = h - max(10, h // 18)
            y0 = max(6, y1 - th - 2 * pad_y)
            dr.rounded_rectangle((x0, y0, x1, y1), radius=6, fill=(8, 12, 20, 198))
            dr.multiline_text((x0 + pad_x - bbox[0], y0 + pad_y - bbox[1]), active, fill=(255, 255, 255, 255), **opts)
            out = np.asarray(Image.alpha_composite(im, ov).convert("RGB"))
    return out


def postprocess_mp4(src_mp4, dst_mp4, *, analog_cfg=None, srt_path=None):
    """既存 MP4 にアナログ効果・SRT 字幕を掛けて新規 MP4 へ保存する（元動画非破壊）。"""
    import shutil
    from . import cut_titles as _cut_titles

    src = Path(src_mp4).resolve()
    dst = Path(dst_mp4).resolve()
    if src == dst:
        raise ValueError("入力と出力には別の MP4 ファイルを指定してください")
    if not src.is_file():
        raise FileNotFoundError(f"入力 MP4 が見つかりません: {src}")
    ffmpeg = shutil.which("ffmpeg")
    ffprobe = shutil.which("ffprobe")
    if not ffmpeg or not ffprobe:
        raise RuntimeError("ffmpeg / ffprobe が PATH に見つかりません")

    probe = subprocess.run(
        [
            ffprobe, "-v", "error", "-select_streams", "v:0",
            "-show_entries", "stream=width,height,r_frame_rate,nb_frames",
            "-of", "json", str(src),
        ],
        capture_output=True, text=True, encoding="utf-8", check=True,
    )
    info = json.loads(probe.stdout)["streams"][0]
    w, h = int(info["width"]), int(info["height"])
    num, den = (info.get("r_frame_rate") or "24/1").split("/")
    fps = max(1, int(round(float(num) / max(1.0, float(den)))))
    frames_est = int(info["nb_frames"]) if str(info.get("nb_frames", "")).isdigit() else 720

    srt_cues = None
    if srt_path:
        raw_srt = Path(srt_path).read_bytes()
        srt_cues = _cut_titles.parse(raw_srt, fps, max(1, frames_est))

    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp_dst = dst.with_suffix(".tmp.mp4")
    dec = subprocess.Popen(
        [ffmpeg, "-v", "error", "-i", str(src), "-f", "rawvideo", "-pix_fmt", "rgb24", "-"],
        stdout=subprocess.PIPE,
    )
    enc = subprocess.Popen(
        [
            ffmpeg, "-y", "-v", "error",
            "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{w}x{h}", "-r", str(fps), "-i", "-",
            "-i", str(src), "-map", "0:v:0", "-map", "1:a?",
            "-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "copy",
            str(tmp_dst),
        ],
        stdin=subprocess.PIPE,
    )
    frame_bytes = w * h * 3
    idx = 0
    try:
        while True:
            buf = dec.stdout.read(frame_bytes)
            if len(buf) < frame_bytes:
                break
            rgb = np.frombuffer(buf, dtype=np.uint8).reshape((h, w, 3))
            processed = apply_postprocess_frame(rgb, idx, analog_cfg=analog_cfg, srt_cues=srt_cues)
            enc.stdin.write(np.ascontiguousarray(processed).tobytes())
            idx += 1
        enc.stdin.close()
        dec.stdout.close()
        rc_dec = dec.wait()
        rc_enc = enc.wait()
        if rc_dec != 0 or rc_enc != 0:
            raise RuntimeError(f"ffmpeg 後処理に失敗しました (dec={rc_dec}, enc={rc_enc})")
        os.replace(tmp_dst, dst)
    finally:
        if tmp_dst.exists():
            tmp_dst.unlink(missing_ok=True)
    return dict(ok=True, out=str(dst), frames=idx, width=w, height=h, fps=fps)


def _render_storyboard_frame(model, frame, size=PREVIEW_SIZE, analog_cfg=None):
    """現在のプレイヘッド位置を即座に示す軽量プレビュー画像を Pillow で生成する。"""
    from PIL import Image, ImageDraw
    w, h = size
    idx, local_s = model.frame_to_shot(frame)
    sh = model.shots[idx]
    im = Image.new("RGB", (w, h), (15, 17, 21))
    dr = ImageDraw.Draw(im)

    # グリッドとタイトル枠
    for gx in range(0, w, 40):
        dr.line((gx, 0, gx, h), fill=(24, 28, 36))
    for gy in range(0, h, 40):
        dr.line((0, gy, w, gy), fill=(24, 28, 36))
    dr.rectangle((8, 8, w - 8, h - 8), outline=(61, 68, 84), width=1)
    dr.rectangle((8, 8, 120, 32), fill=(37, 32, 22), outline=(226, 184, 107))

    name = str(sh.get("name", f"cut{idx + 1:02d}"))
    dr.text((16, 14), f"CUT {idx + 1:02d}  {name[:10]}", fill=(226, 184, 107))
    tc = f"{frame / model.fps:05.2f}s  [f{frame:04d}/{model.total_frames():04d}]"
    dr.text((w - 165, 14), tc, fill=(184, 208, 245))

    # 中央にカット概要と簡易シルエットガイド
    cx, cy = w // 2, h // 2 - 4
    dr.ellipse((cx - 18, cy - 58, cx + 18, cy - 22), outline=(143, 184, 248), width=2)
    dr.line((cx, cy - 22, cx, cy + 28), fill=(143, 184, 248), width=2)
    dr.line((cx - 32, cy - 8, cx + 32, cy - 8), fill=(143, 184, 248), width=2)
    dr.line((cx, cy + 28, cx - 22, cy + 68), fill=(143, 184, 248), width=2)
    dr.line((cx, cy + 28, cx + 22, cy + 68), fill=(143, 184, 248), width=2)

    mot = _motion_label(sh.get("motion"))
    cam = _camera_angle(sh.get("camera"))
    dr.text((18, 44), f"motion: {mot}   camera: {cam}   local: {local_s:.2f}s / {sh.get('seconds', 1):.2f}s", fill=(237, 240, 245))

    # アクティブ AnimeFX / FX バッジ
    badges = []
    if sh.get("stretch"):
        badges.append(("STRETCH", (226, 184, 107)))
    if sh.get("smear"):
        badges.append(("SMEAR", (114, 196, 154)))
    if sh.get("foreshorten"):
        badges.append((f"FORE:{sh['foreshorten']}", (212, 155, 106)))
    step = int((sh.get("timing") or {}).get("step", 1))
    if step > 1:
        badges.append((f"STEP:{step}", (143, 184, 248)))
    for fx in sh.get("fx") or []:
        t0 = float(fx.get("t", 0.0))
        dur = float(fx.get("seconds", 0.5))
        if t0 <= local_s <= t0 + dur:
            badges.append((f"FX:{fx.get('type')}", (224, 100, 100)))
    bx = 18
    for label, col in badges[:6]:
        tw = len(label) * 7 + 14
        dr.rectangle((bx, h - 62, bx + tw, h - 40), fill=(22, 25, 32), outline=col)
        dr.text((bx + 7, h - 56), label, fill=col)
        bx += tw + 6

    cap = sh.get("caption")
    if cap:
        from . import video as _video
        dr.rectangle((18, h - 36, w - 18, h - 10), fill=(9, 10, 13), outline=(61, 68, 84))
        try:
            cap_font = _video.font(13)
        except Exception:
            cap_font = None
        dr.text((28, h - 31), str(cap)[:48], font=cap_font, fill=(237, 240, 245))

    rgb = np.asarray(im)
    if analog_cfg and analog_cfg.get("style") not in (None, "none"):
        rgb = TimelineModel.apply_analog(
            rgb, frame, style=analog_cfg["style"],
            strength=analog_cfg.get("strength", 0.65), seed=analog_cfg.get("seed", 7),
        )
    return Image.fromarray(rgb)


class FilmStudioDesk:
    """LidaHaloEngine GUI タイムライン編集スタジオ。"""

    def __init__(self, root, project=None):
        import tkinter as tk
        from tkinter import ttk, filedialog, messagebox
        from ..ui import theme as T
        from ..ui.widgets import HaloButton, ViewportFrame

        self.root = root
        self.tk = tk
        self.ttk = ttk
        self.filedialog = filedialog
        self.messagebox = messagebox
        self.T = T
        self.HaloButton = HaloButton
        self.ViewportFrame = ViewportFrame

        proj_path = Path(project) if project else None
        if proj_path and proj_path.is_dir():
            proj_path = proj_path / "project.json"
        if proj_path and proj_path.is_file():
            self.model = TimelineModel.load(proj_path)
        else:
            self.model = TimelineModel()

        self.selected = 0
        self.playhead = 0
        self.playing = False
        self._after_id = None
        self._proc = None
        self._zoom = 110.0  # px / sec
        self._drag_mode = None  # ("playhead", ) | ("resize", shot_idx, start_x, orig_sec)
        self._preview_photo = None
        self._live_frame_cache = None  # (frame, PIL.Image)

        root.title("Film Studio  │  LidaHaloEngine")
        root.geometry("1260x810")
        root.minsize(1040, 680)
        root.protocol("WM_DELETE_WINDOW", self.close)
        T.apply(root)

        self.summary_var = tk.StringVar(root, value=self._summary_text())
        self.status_var = tk.StringVar(root, value=_t(
            "準備完了  ◆  タイムラインをクリック・ドラッグして編集",
            "Ready  ◆  Click & drag timeline to edit",
        ))
        self.tc_var = tk.StringVar(root, value="00.00s  (f0000)")
        self.analog_style = tk.StringVar(root, value="none")
        self.analog_strength = tk.DoubleVar(root, value=0.65)
        self.analog_seed = tk.IntVar(root, value=7)
        self.srt_path = tk.StringVar(root, value="")
        self.preview_size = list(PREVIEW_SIZE)
        self._preview_sway = None
        self._preview_lock = threading.Lock()
        self._pc_profile = None
        self.profile_var = tk.StringVar(root, value=self._load_profile_summary(refresh=False))
        self.v_sim_mode = tk.StringVar(root, value="auto")
        self.v_char_style = tk.StringVar(root, value="anime_light")
        self.sim_summary_var = tk.StringVar(root, value=self._compute_sim_summary())

        def _top_actions(rbar):
            def b(txt, cmd, icon=None, variant="normal"):
                HaloButton(rbar, text=txt, command=cmd, icon=icon, variant=variant, padx=9, pady=3).pack(side="left", padx=2)
            b(_t("開く", "Open"), self.open_project, icon="open")
            b(_t("元に戻す", "Undo"), self.undo, icon="undo")
            b(_t("やり直す", "Redo"), self.redo, icon="redo")
            b(_t("保存", "Save"), self.save, icon="save", variant="crystal")
            b(_t("別名保存", "Save As"), self.save_as, icon="save")
            b(_t("MP4 書き出し", "Export MP4"), self.export_mp4, icon="export", variant="primary")

        hdr = T.header(root, "FILM  STUDIO", subtitle_var=self.summary_var, right_builder=_top_actions)
        T.license_bar(hdr, pack=True)
        hdr.pack(fill="x")

        T.status_bar(root, textvariable=self.status_var, padx=14, pady=5)[0].pack(side="bottom", fill="x")

        # 上部 2 ペイン：左プレビュー / 右インスペクタ
        upper = tk.Frame(root, bg=T.BG, padx=12, pady=8)
        upper.pack(fill="both", expand=True)
        upper.columnconfigure(0, weight=0)
        upper.columnconfigure(1, weight=1)
        upper.rowconfigure(0, weight=1)

        self._build_preview(upper)
        self._build_inspector(upper)

        # 下部フル幅：タイムライン
        self._build_timeline(root)

        # ショートカット
        root.bind("<space>", lambda e: self._on_space(e))
        root.bind("<Left>", lambda e: self._step_key(e, -1))
        root.bind("<Right>", lambda e: self._step_key(e, 1))
        root.bind("<Control-z>", lambda e: self.undo())
        root.bind("<Control-y>", lambda e: self.redo())
        root.bind("<Control-s>", lambda e: self.save())
        root.bind("s", lambda e: self._shortcut_call(e, self.split_at_playhead))
        root.bind("<Delete>", lambda e: self._shortcut_call(e, self.delete_shot))

        self._load_shot_to_form()
        self.refresh()

    def _summary_text(self):
        name = self.model.path.name if self.model.path else _t("新規タイムライン", "New Timeline", "新建时间线")
        mark = " *" if self.model.dirty else ""
        return f"{name}{mark}  │  {len(self.model.shots)} cuts  {self.model.total_seconds():.2f}s  {self.model.fps}fps"

    def _on_space(self, event):
        if event.widget.winfo_class() in ("Entry", "TEntry", "Text", "TCombobox"):
            return
        self.toggle_play()

    def _step_key(self, event, delta):
        if event.widget.winfo_class() in ("Entry", "TEntry", "Text", "TCombobox"):
            return
        self.step_frame(delta)

    def _shortcut_call(self, event, fn):
        if event.widget.winfo_class() in ("Entry", "TEntry", "Text", "TCombobox"):
            return
        fn()

    # ---- 左：プレビュー ----
    def _build_preview(self, parent):
        tk, ttk, T = self.tk, self.ttk, self.T
        pane = tk.Frame(parent, bg=T.SURFACE, padx=10, pady=8, highlightthickness=1, highlightbackground=T.BORDER)
        pane.grid(row=0, column=0, sticky="ns", padx=(0, 10))

        vp = self.ViewportFrame(pane, bg=T.VOID)
        vp.pack()
        self.preview_label = tk.Label(vp.inner, bg=T.VOID, width=PREVIEW_SIZE[0], height=PREVIEW_SIZE[1])
        self.preview_label.pack()

        # トランスポート
        bar = tk.Frame(pane, bg=T.SURFACE, pady=6)
        bar.pack(fill="x")
        for txt, cmd in (("|<", lambda: self.set_playhead(0)), ("<", lambda: self.step_frame(-1))):
            self.HaloButton(bar, text=txt, command=cmd, parent_bg=T.SURFACE, padx=7, pady=2).pack(side="left", padx=2)
        self.play_btn = self.HaloButton(bar, text=_t("▶ 再生", "▶ Play", "> 播放"), command=self.toggle_play, variant="crystal", parent_bg=T.SURFACE, padx=10, pady=2)
        self.play_btn.pack(side="left", padx=3)
        for txt, cmd in ((">", lambda: self.step_frame(1)), (">|", lambda: self.set_playhead(max(0, self.model.total_frames() - 1)))):
            self.HaloButton(bar, text=txt, command=cmd, parent_bg=T.SURFACE, padx=7, pady=2).pack(side="left", padx=2)
        tk.Label(bar, textvariable=self.tc_var, bg=T.VOID, fg=T.RIM, font=T.mono_font(9), padx=8, pady=3).pack(side="right")

        sub = tk.Frame(pane, bg=T.SURFACE)
        sub.pack(fill="x", pady=(2, 0))
        tk.Label(sub, text=_t("アナログ", "Analog"), bg=T.SURFACE, fg=T.INK_DIM, font=T.ui_font(9)).pack(side="left", padx=(0, 4))
        cb = ttk.Combobox(sub, state="readonly", width=8, values=ANALOG_CHOICES, textvariable=self.analog_style)
        cb.pack(side="left", padx=(0, 8))
        cb.bind("<<ComboboxSelected>>", lambda e: self.refresh_preview())
        from .reframe import open_editor
        self.HaloButton(sub, text=_t("構図メモ", "Reframe", "构图备注"), command=lambda: open_editor(self), parent_bg=T.SURFACE, padx=9, pady=2).pack(side="right")
        self.HaloButton(sub, text=_t("実描画プレビュー", "Render Frame", "渲染当前帧"), command=self.render_live_frame, parent_bg=T.SURFACE, padx=9, pady=2).pack(side="right")

    # ---- 右：カットインスペクタ（5 タブ） ----
    def _build_inspector(self, parent):
        tk, ttk, T = self.tk, self.ttk, self.T
        nb = ttk.Notebook(parent)
        nb.grid(row=0, column=1, sticky="nsew")
        self.notebook = nb

        t_basic = tk.Frame(nb, bg=T.SURFACE, padx=12, pady=10)
        t_anime = tk.Frame(nb, bg=T.SURFACE, padx=12, pady=10)
        t_fx = tk.Frame(nb, bg=T.SURFACE, padx=12, pady=10)
        t_out = tk.Frame(nb, bg=T.SURFACE, padx=12, pady=10)
        from .cut_desk import build_cut_editor_tab
        t_cut = build_cut_editor_tab(self, nb)
        nb.add(t_basic, text=_t(" 基本・タイミング ", " Basic & Timing ", " 基础与时机 "))
        nb.add(t_anime, text=_t(" のび縮み・スミア ", " Stretch & Smear ", " 拉伸与残影 "))
        nb.add(t_fx, text=_t(" 作画演出 (FX) ", " Sakuga FX ", " 作画特效 "))
        nb.add(t_out, text=_t(" 書き出し・編集表 ", " Export & Plan ", " 导出与剪辑表 "))
        nb.add(t_cut, text=_t(" カット編集・合成 ", " Cut Editor ", " 片段剪辑 "))
        self.cut_tab = t_cut

        def row(frame, label, r):
            tk.Label(frame, text=label, bg=T.SURFACE, fg=T.INK_DIM, font=T.ui_font(9), width=13, anchor="w").grid(row=r, column=0, sticky="w", pady=3)

        # Tab 1: 基本・タイミング
        self.v_name = tk.StringVar()
        self.v_seconds = tk.StringVar(value="1.5")
        self.v_motion = tk.StringVar(value="idle")
        self.v_speed = tk.StringVar(value="1.0")
        self.v_camera = tk.StringVar(value="front")
        self.v_step = tk.StringVar(value="1")
        self.v_fore = tk.StringVar(value="")
        self.v_trans = tk.StringVar(value="")
        self.v_caption = tk.StringVar(value="")

        for r, (lbl, widget) in enumerate((
            (_t("カット名", "Shot Name"), ttk.Entry(t_basic, textvariable=self.v_name, width=22)),
            (_t("秒数", "Seconds"), ttk.Entry(t_basic, textvariable=self.v_seconds, width=10)),
            (_t("動作", "Motion"), ttk.Combobox(t_basic, textvariable=self.v_motion, values=MOTION_CHOICES, width=16)),
            (_t("速度倍率", "Speed"), ttk.Entry(t_basic, textvariable=self.v_speed, width=10)),
            (_t("カメラ角度", "Camera"), ttk.Combobox(t_basic, textvariable=self.v_camera, values=CAMERA_CHOICES, state="readonly", width=12)),
            (_t("コマ打ち", "Step"), ttk.Combobox(t_basic, textvariable=self.v_step, values=("1", "2", "3"), state="readonly", width=6)),
            (_t("遠近誇張", "Foreshorten"), ttk.Combobox(t_basic, textvariable=self.v_fore, values=FORESHORTEN_CHOICES, state="readonly", width=10)),
            (_t("切替", "Transition"), ttk.Combobox(t_basic, textvariable=self.v_trans, values=TRANSITION_CHOICES, state="readonly", width=8)),
            (_t("字幕", "Caption"), ttk.Entry(t_basic, textvariable=self.v_caption, width=38)),
        )):
            row(t_basic, lbl, r)
            widget.grid(row=r, column=1, sticky="w", pady=3)
        self.HaloButton(t_basic, text=_t("カットへ反映", "Apply to Shot"), command=self.apply_basic, variant="primary", parent_bg=T.SURFACE, padx=14, pady=4).grid(row=9, column=1, sticky="w", pady=(10, 0))

        # Tab 2: のび縮み・スミア (AnimeFX)
        preset_bar = tk.Frame(t_anime, bg=T.SURFACE)
        preset_bar.grid(row=0, column=0, columnspan=2, sticky="w", pady=(0, 6))
        tk.Label(preset_bar, text=_t("プリセット", "Presets", "预设"), bg=T.SURFACE, fg=T.INK_DIM, font=T.ui_font(9)).pack(side="left", padx=(0, 6))
        _preset_en = {"landing_squash": "Landing Squash", "dash_stretch": "Dash Stretch", "punch_smear": "Punch Smear", "clear": "Reset"}
        _preset_zh = {"landing_squash": "着地挤压", "dash_stretch": "冲刺拉伸", "punch_smear": "出拳残影", "clear": "重置"}
        for pname, pdata in ANIMEFX_PRESETS.items():
            self.HaloButton(
                preset_bar, text=_t(pdata["label"], _preset_en.get(pname, pdata["label"]), _preset_zh.get(pname, pdata["label"])),
                command=lambda k=pname: self.apply_preset(k),
                variant="crystal" if pname != "clear" else "normal",
                parent_bg=T.SURFACE, padx=8, pady=2,
            ).pack(side="left", padx=2)

        self.v_st_mode = tk.StringVar(value="none")
        self.v_st_amt = tk.StringVar(value="0.18")
        self.v_st_sq = tk.StringVar(value="0.12")
        self.v_st_pivot = tk.StringVar(value="pelvis")
        self.v_st_part = tk.StringVar(value="body")
        self.v_st_head = tk.BooleanVar(value=True)
        self.v_sm_on = tk.BooleanVar(value=False)
        self.v_sm_limbs = tk.StringVar(value="hand_r,hand_l,foot_r,foot_l")
        self.v_sm_thr = tk.StringVar(value="2.5")
        self.v_sm_gain = tk.StringVar(value="0.18")
        self.v_sm_max = tk.StringVar(value="0.85")

        row(t_anime, _t("stretch モード", "Stretch Mode", "拉伸模式"), 1)
        ttk.Combobox(t_anime, textvariable=self.v_st_mode, values=STRETCH_MODES, state="readonly", width=10).grid(row=1, column=1, sticky="w", pady=2)
        row(t_anime, _t("伸び量 / 潰れ量", "Stretch / Squash", "拉伸 / 挤压量"), 2)
        f_as = tk.Frame(t_anime, bg=T.SURFACE)
        f_as.grid(row=2, column=1, sticky="w", pady=2)
        ttk.Entry(f_as, textvariable=self.v_st_amt, width=7).pack(side="left")
        tk.Label(f_as, text=" / ", bg=T.SURFACE, fg=T.INK_DIM).pack(side="left")
        ttk.Entry(f_as, textvariable=self.v_st_sq, width=7).pack(side="left")
        row(t_anime, _t("基準 / 部位", "Pivot / Part", "基准 / 部位"), 3)
        f_pp = tk.Frame(t_anime, bg=T.SURFACE)
        f_pp.grid(row=3, column=1, sticky="w", pady=2)
        ttk.Combobox(f_pp, textvariable=self.v_st_pivot, values=PIVOT_CHOICES, state="readonly", width=8).pack(side="left", padx=(0, 6))
        ttk.Combobox(f_pp, textvariable=self.v_st_part, values=PART_CHOICES, state="readonly", width=9).pack(side="left")
        ttk.Checkbutton(t_anime, text=_t("頭部の形を保つ (keep_head)", "Preserve Head Shape (keep_head)", "保持头部形状 (keep_head)"), variable=self.v_st_head).grid(row=4, column=1, sticky="w", pady=2)
        row(t_anime, "keys JSON", 5)
        self.keys_text = T.styled_text(t_anime, height=3, width=36)
        self.keys_text.grid(row=5, column=1, sticky="w", pady=2)

        ttk.Checkbutton(t_anime, text=_t("3D スミア有効 (smear)", "Enable 3D Smear (smear)", "启用 3D 残影 (smear)"), variable=self.v_sm_on).grid(row=6, column=1, sticky="w", pady=(6, 2))
        row(t_anime, _t("対象部位", "Target Limbs", "目标肢体"), 7)
        ttk.Entry(t_anime, textvariable=self.v_sm_limbs, width=28).grid(row=7, column=1, sticky="w", pady=2)
        row(t_anime, _t("閾値/係数/上限", "Thr / Gain / Max", "阈值/系数/上限"), 8)
        f_sm = tk.Frame(t_anime, bg=T.SURFACE)
        f_sm.grid(row=8, column=1, sticky="w", pady=2)
        for var in (self.v_sm_thr, self.v_sm_gain, self.v_sm_max):
            ttk.Entry(f_sm, textvariable=var, width=7).pack(side="left", padx=(0, 4))
        self.HaloButton(t_anime, text=_t("AnimeFX を反映", "Apply AnimeFX", "应用 AnimeFX"), command=self.apply_animefx, variant="primary", parent_bg=T.SURFACE, padx=14, pady=4).grid(row=9, column=1, sticky="w", pady=(8, 0))

        # Tab 3: 作画演出 (FX)
        self.fx_list = T.styled_listbox(t_fx, height=8, width=42)
        self.fx_list.grid(row=0, column=0, columnspan=4, sticky="ew", pady=(0, 6))
        t_fx.columnconfigure(3, weight=1)
        self.v_fx_type = tk.StringVar(value="impact")
        self.v_fx_t = tk.StringVar(value="0.0")
        self.v_fx_sec = tk.StringVar(value="0.4")
        self.v_fx_str = tk.StringVar(value="1.0")
        tk.Label(t_fx, text=_t("種類", "Type", "类型"), bg=T.SURFACE, fg=T.INK_DIM).grid(row=1, column=0, sticky="w")
        ttk.Combobox(t_fx, textvariable=self.v_fx_type, values=FX_CHOICES, state="readonly", width=14).grid(row=1, column=1, sticky="w", padx=4, pady=2)
        tk.Label(t_fx, text=_t("開始秒", "Start (s)", "开始秒"), bg=T.SURFACE, fg=T.INK_DIM).grid(row=1, column=2, sticky="w")
        ttk.Entry(t_fx, textvariable=self.v_fx_t, width=8).grid(row=1, column=3, sticky="w", padx=4, pady=2)
        tk.Label(t_fx, text=_t("長さ秒", "Dur (s)", "时长秒"), bg=T.SURFACE, fg=T.INK_DIM).grid(row=2, column=0, sticky="w")
        ttk.Entry(t_fx, textvariable=self.v_fx_sec, width=8).grid(row=2, column=1, sticky="w", padx=4, pady=2)
        tk.Label(t_fx, text=_t("強さ", "Strength", "强度"), bg=T.SURFACE, fg=T.INK_DIM).grid(row=2, column=2, sticky="w")
        ttk.Entry(t_fx, textvariable=self.v_fx_str, width=8).grid(row=2, column=3, sticky="w", padx=4, pady=2)
        fx_btns = tk.Frame(t_fx, bg=T.SURFACE)
        fx_btns.grid(row=3, column=0, columnspan=4, sticky="w", pady=(8, 0))
        self.HaloButton(fx_btns, text=_t("＋ FX 追加", "+ Add FX", "＋ 添加特效"), command=self.add_fx, variant="primary", parent_bg=T.SURFACE, padx=10, pady=3).pack(side="left", padx=(0, 6))
        self.HaloButton(fx_btns, text=_t("選択 FX 削除", "Remove FX", "删除所选特效"), command=self.remove_fx, parent_bg=T.SURFACE, padx=10, pady=3).pack(side="left")

        # Tab 4: 書き出し・編集表
        self.v_fps = tk.StringVar(value=str(self.model.fps))
        self.v_w = tk.StringVar(value=str(self.model.size[0]))
        self.v_h = tk.StringVar(value=str(self.model.size[1]))
        row(t_out, "FPS", 0)
        ttk.Entry(t_out, textvariable=self.v_fps, width=8).grid(row=0, column=1, sticky="w", pady=2)
        row(t_out, _t("解像度 (W×H)", "Resolution", "分辨率 (W×H)"), 1)
        f_sz = tk.Frame(t_out, bg=T.SURFACE)
        f_sz.grid(row=1, column=1, sticky="w", pady=2)
        ttk.Entry(f_sz, textvariable=self.v_w, width=7).pack(side="left")
        tk.Label(f_sz, text=" × ", bg=T.SURFACE, fg=T.INK_DIM).pack(side="left")
        ttk.Entry(f_sz, textvariable=self.v_h, width=7).pack(side="left")
        row(t_out, _t("アナログ強度/種", "Analog Str/Seed", "模拟强度/种子"), 2)
        f_an = tk.Frame(t_out, bg=T.SURFACE)
        f_an.grid(row=2, column=1, sticky="w", pady=2)
        ttk.Entry(f_an, textvariable=self.analog_strength, width=7).pack(side="left", padx=(0, 4))
        ttk.Entry(f_an, textvariable=self.analog_seed, width=7).pack(side="left")
        row(t_out, _t("SRT 字幕", "SRT Subtitles", "SRT 字幕"), 3)
        f_srt = tk.Frame(t_out, bg=T.SURFACE)
        f_srt.grid(row=3, column=1, sticky="w", pady=2)
        ttk.Entry(f_srt, textvariable=self.srt_path, width=28).pack(side="left", padx=(0, 4))
        self.HaloButton(f_srt, text=_t("参照", "Browse", "浏览"), command=self.pick_srt, parent_bg=T.SURFACE, padx=8, pady=2).pack(side="left")
        row(t_out, _t("シム / キャラ様式", "Sim / Style", "仿真 / 风格"), 4)
        f_sim = tk.Frame(t_out, bg=T.SURFACE)
        f_sim.grid(row=4, column=1, sticky="w", pady=2)
        from ..core import sim_policy as _sp
        cb_sim = ttk.Combobox(f_sim, textvariable=self.v_sim_mode, values=list(_sp.MODES), state="readonly", width=9)
        cb_sim.pack(side="left", padx=(0, 6))
        cb_sty = ttk.Combobox(f_sim, textvariable=self.v_char_style, values=list(_sp.CHARACTER_STYLES), state="readonly", width=16)
        cb_sty.pack(side="left")
        cb_sim.bind("<<ComboboxSelected>>", lambda _e: self._on_sim_change())
        cb_sty.bind("<<ComboboxSelected>>", lambda _e: self._on_sim_change())
        out_btns = tk.Frame(t_out, bg=T.SURFACE)
        out_btns.grid(row=5, column=0, columnspan=2, sticky="w", pady=(8, 4))
        self.HaloButton(out_btns, text=_t("出力設定を反映", "Apply Settings", "应用输出设置"), command=self.apply_movie_settings, parent_bg=T.SURFACE, padx=10, pady=3).pack(side="left", padx=(0, 6))
        self.HaloButton(out_btns, text=_t("環境最適化", "Optimize PC", "优化环境"), command=self.apply_pc_profile, parent_bg=T.SURFACE, padx=10, pady=3).pack(side="left", padx=(0, 6))
        self.HaloButton(out_btns, text=_t("編集表 JSON 出力", "Export Plan JSON", "导出剪辑表"), command=self.export_edit_plan, variant="crystal", parent_bg=T.SURFACE, padx=10, pady=3).pack(side="left", padx=(0, 6))
        self.HaloButton(out_btns, text=_t("MP4 後処理(アナログ/SRT)", "MP4 Post (Analog/SRT)", "MP4 后处理"), command=self.postprocess_mp4_dialog, parent_bg=T.SURFACE, padx=9, pady=3).pack(side="left", padx=(0, 6))
        self.HaloButton(out_btns, text=_t("MP4 書き出し", "Export MP4", "导出 MP4"), command=self.export_mp4, variant="primary", parent_bg=T.SURFACE, padx=10, pady=3).pack(side="left")
        tk.Label(t_out, textvariable=self.profile_var, bg=T.SURFACE, fg=T.CRYSTAL_BRIGHT, font=T.mono_font(8), anchor="w").grid(row=6, column=0, columnspan=2, sticky="ew", pady=(0, 1))
        tk.Label(t_out, textvariable=self.sim_summary_var, bg=T.SURFACE, fg=T.HALO, font=T.mono_font(8), anchor="w").grid(row=7, column=0, columnspan=2, sticky="ew", pady=(0, 3))
        self.log_text = T.styled_text(t_out, height=4, width=48)
        self.log_text.grid(row=8, column=0, columnspan=2, sticky="ew", pady=(2, 0))
        t_out.columnconfigure(1, weight=1)

    # ---- 下部フル幅：マルチトラック GUI タイムライン ----
    def _build_timeline(self, parent):
        tk, ttk, T = self.tk, self.ttk, self.T
        wrap = tk.Frame(parent, bg=T.SURFACE, padx=10, pady=6, highlightthickness=1, highlightbackground=T.BORDER)
        wrap.pack(fill="x", padx=12, pady=(0, 8))

        tb = tk.Frame(wrap, bg=T.SURFACE, pady=3)
        tb.pack(fill="x")
        tk.Label(tb, text="◆ TIMELINE", bg=T.SURFACE, fg=T.HALO, font=T.brand_font(9, "bold")).pack(side="left", padx=(0, 10))
        for txt, cmd in (
            (_t("＋カット追加", "+ Add Shot"), self.add_shot),
            (_t("複製", "Duplicate"), self.duplicate_shot),
            (_t("✂ 分割", "Split", "分割"), self.split_at_playhead),
            (_t("← 左", "← Left", "← 左"), lambda: self.move_shot(-1)),
            (_t("右 →", "Right →", "右 →"), lambda: self.move_shot(1)),
            (_t("削除", "Delete"), self.delete_shot),
        ):
            self.HaloButton(tb, text=txt, command=cmd, parent_bg=T.SURFACE, padx=8, pady=2).pack(side="left", padx=2)
        self.HaloButton(tb, text="＋", command=lambda: self.zoom(1.25), parent_bg=T.SURFACE, padx=7, pady=2).pack(side="right", padx=2)
        self.HaloButton(tb, text="−", command=lambda: self.zoom(0.8), parent_bg=T.SURFACE, padx=7, pady=2).pack(side="right", padx=2)
        tk.Label(tb, text=_t("ズーム", "Zoom"), bg=T.SURFACE, fg=T.INK_DIM, font=T.ui_font(8)).pack(side="right", padx=(0, 4))

        body = tk.Frame(wrap, bg=T.VOID)
        body.pack(fill="x")
        self.timeline = tk.Canvas(body, bg=T.VOID, height=204, highlightthickness=0, bd=0)
        xs = ttk.Scrollbar(body, orient="horizontal", command=self.timeline.xview)
        self.timeline.configure(xscrollcommand=xs.set)
        self.timeline.pack(fill="x")
        xs.pack(fill="x")

        self.timeline.bind("<Button-1>", self._tl_down)
        self.timeline.bind("<B1-Motion>", self._tl_drag)
        self.timeline.bind("<ButtonRelease-1>", self._tl_up)

    # ---- タイムライン座標 ----
    _LEFT = 82
    _RULER_H = 26
    _ROWS = (("SHOT", 52), ("ANIMEFX", 40), ("FX", 40), ("SUB / TR", 36))

    def _x_to_sec(self, cx):
        return max(0.0, (self.timeline.canvasx(cx) - self._LEFT) / self._zoom)

    def _sec_to_x(self, sec):
        return self._LEFT + sec * self._zoom

    def _tl_down(self, event):
        x = self.timeline.canvasx(event.x)
        y = event.y
        if y < self._RULER_H:
            self._drag_mode = ("playhead",)
            self.set_playhead(int(round(self._x_to_sec(event.x) * self.model.fps)))
            return
        # SHOT 行ならリサイズハンドルか選択か判定
        shot_y0, shot_y1 = self._RULER_H, self._RULER_H + self._ROWS[0][1]
        if shot_y0 <= y <= shot_y1:
            for idx, start_s, end_s, _sf, _nf in self.model.shot_spans():
                x0, x1 = self._sec_to_x(start_s), self._sec_to_x(end_s)
                if abs(x - x1) <= 8:
                    self.selected = idx
                    self._drag_mode = ("resize", idx, x, float(self.model.shots[idx].get("seconds", 1.0)))
                    self._load_shot_to_form()
                    self.draw_timeline()
                    return
                if x0 <= x <= x1:
                    self.selected = idx
                    self._drag_mode = ("playhead",)
                    self._load_shot_to_form()
                    self.set_playhead(int(round(self._x_to_sec(event.x) * self.model.fps)))
                    return
        self._drag_mode = ("playhead",)
        self.set_playhead(int(round(self._x_to_sec(event.x) * self.model.fps)))

    def _tl_drag(self, event):
        if not self._drag_mode:
            return
        if self._drag_mode[0] == "playhead":
            self.set_playhead(int(round(self._x_to_sec(event.x) * self.model.fps)))
        elif self._drag_mode[0] == "resize":
            _, idx, start_x, orig_sec = self._drag_mode
            dx = self.timeline.canvasx(event.x) - start_x
            new_sec = max(0.2, round(orig_sec + dx / self._zoom, 2))
            self.model.shots[idx]["seconds"] = new_sec
            self.model.dirty = True
            self.v_seconds.set(f"{new_sec:.2f}")
            self.refresh()

    def _tl_up(self, _event):
        self._drag_mode = None

    def draw_timeline(self):
        c = self.timeline
        T = self.T
        c.delete("all")
        total_s = max(self.model.total_seconds(), 4.0)
        width = max(int(self._sec_to_x(total_s + 1.0)), 1120)
        total_h = self._RULER_H + sum(h for _, h in self._ROWS) + 8
        c.configure(scrollregion=(0, 0, width, total_h))

        # ルーラー
        c.create_rectangle(0, 0, width, self._RULER_H, fill=_COL_RULER, outline=T.BORDER)
        c.create_text(10, 13, text="SEC", anchor="w", fill=T.INK_MUTED, font=T.mono_font(8))
        sec = 0.0
        step_s = 0.5 if self._zoom >= 90 else 1.0
        while sec <= total_s + 0.5:
            x = self._sec_to_x(sec)
            major = abs(sec - round(sec)) < 1e-6
            c.create_line(x, self._RULER_H - (12 if major else 6), x, self._RULER_H, fill=T.BORDER_HI if major else T.BORDER)
            if major:
                c.create_text(x + 3, 10, text=f"{int(round(sec))}s", anchor="w", fill=T.INK_DIM, font=T.mono_font(8))
            sec += step_s

        # トラック背景・ラベル
        y = self._RULER_H
        row_y = {}
        for name, rh in self._ROWS:
            row_y[name] = (y, y + rh)
            c.create_rectangle(0, y, width, y + rh, fill=T.VOID, outline=T.BORDER)
            c.create_rectangle(0, y, self._LEFT - 2, y + rh, fill=T.SURFACE, outline=T.BORDER)
            c.create_text(10, y + rh / 2, text=name, anchor="w", fill=T.INK_DIM, font=T.brand_font(8, "bold"))
            y += rh

        # 各カット描画
        spans = self.model.shot_spans()
        for idx, start_s, end_s, _sf, _nf in spans:
            sh = self.model.shots[idx]
            x0, x1 = self._sec_to_x(start_s) + 1, self._sec_to_x(end_s) - 1
            sel = idx == self.selected

            # 1. SHOT
            y0, y1 = row_y["SHOT"]
            c.create_rectangle(x0, y0 + 3, x1, y1 - 3, fill=_COL_SHOT_SEL if sel else _COL_SHOT, outline=T.HALO if sel else T.BORDER_HI, width=2 if sel else 1)
            c.create_rectangle(x1 - 5, y0 + 6, x1 - 1, y1 - 6, fill=T.HALO if sel else T.BORDER_HI, outline="")
            lbl = f"{sh.get('name', f'cut{idx + 1:02d}')}  ({sh.get('seconds', 1):.2f}s)"
            c.create_text(x0 + 8, y0 + 17, text=lbl, anchor="w", fill=T.INK, font=T.ui_font(9, "bold"))
            c.create_text(x0 + 8, y0 + 35, text=f"{_motion_label(sh.get('motion'))} / {_camera_angle(sh.get('camera'))}", anchor="w", fill=T.RIM, font=T.mono_font(8))

            # 2. ANIMEFX
            ay0, ay1 = row_y["ANIMEFX"]
            tags = []
            if sh.get("stretch"):
                tags.append(("STRETCH", _COL_ANIMEFX_STRETCH))
            if sh.get("smear"):
                tags.append(("SMEAR", _COL_ANIMEFX_SMEAR))
            step = int((sh.get("timing") or {}).get("step", 1))
            if step > 1:
                tags.append((f"STEP{step}", _COL_ANIMEFX_STEP))
            if sh.get("foreshorten"):
                tags.append(("FORE", _COL_ANIMEFX_FORE))
            if tags:
                bw = max(24, (x1 - x0 - 4) / len(tags))
                for k, (tl, tc) in enumerate(tags):
                    bx0 = x0 + 2 + k * bw
                    bx1 = min(x1 - 2, bx0 + bw - 2)
                    c.create_rectangle(bx0, ay0 + 6, bx1, ay1 - 6, fill=T.SURFACE, outline=tc, width=1)
                    if bx1 - bx0 > 32:
                        c.create_text((bx0 + bx1) / 2, (ay0 + ay1) / 2, text=tl, fill=tc, font=T.mono_font(7))

            # 3. FX
            fy0, fy1 = row_y["FX"]
            for k, fx in enumerate(sh.get("fx") or []):
                ft0 = start_s + float(fx.get("t", 0.0))
                fdur = float(fx.get("seconds", 0.4))
                fx0 = max(x0, self._sec_to_x(ft0))
                fx1 = max(fx0 + 18, min(x1, self._sec_to_x(ft0 + fdur)))
                fy = fy0 + 4 + (k % 2) * 16
                fcol = _COL_FX_IMPACT if fx.get("type") in ("impact", "kanada", "burst", "rush") else _COL_FX
                c.create_rectangle(fx0, fy, fx1, fy + 14, fill=fcol, outline=T.BORDER_HI)
                c.create_text(fx0 + 4, fy + 7, text=str(fx.get("type", "fx")), anchor="w", fill=T.INK, font=T.mono_font(7))

            # 4. SUB / TR
            sy0, sy1 = row_y["SUB / TR"]
            cap = sh.get("caption")
            if cap:
                c.create_rectangle(x0 + 2, sy0 + 5, x1 - 2, sy1 - 5, fill=_COL_SUB, outline=T.BORDER_HI)
                c.create_text(x0 + 7, (sy0 + sy1) / 2, text=str(cap)[:26], anchor="w", fill=T.INK, font=T.ui_font(8))
            tr = sh.get("transition")
            if tr:
                c.create_rectangle(x1 - 12, sy0 + 3, x1 + 2, sy1 - 3, fill=T.CRYSTAL_DEEP, outline=T.CRYSTAL)

        # プレイヘッド
        px = self._sec_to_x(self.playhead / self.model.fps)
        c.create_line(px, 0, px, total_h, fill=T.HALO, width=2)
        c.create_polygon(px - 6, 0, px + 6, 0, px, 10, fill=T.HALO, outline=T.INK_ON_HALO)

    # ---- 更新 ----
    def refresh(self):
        total_f = max(1, self.model.total_frames())
        self.playhead = max(0, min(self.playhead, total_f - 1))
        self.selected = max(0, min(self.selected, max(0, len(self.model.shots) - 1)))
        self.summary_var.set(self._summary_text())
        self.tc_var.set(f"{self.playhead / self.model.fps:05.2f}s  (f{self.playhead:04d})")
        self.draw_timeline()
        self.refresh_preview()

    def refresh_preview(self):
        from PIL import ImageTk
        if self._live_frame_cache and self._live_frame_cache[0] == self.playhead:
            im = self._live_frame_cache[1].copy()
            st = self.analog_style.get()
            if st != "none":
                arr = TimelineModel.apply_analog(
                    np.asarray(im), self.playhead, style=st,
                    strength=float(self.analog_strength.get()), seed=int(self.analog_seed.get()),
                )
                from PIL import Image
                im = Image.fromarray(arr)
        else:
            im = _render_storyboard_frame(
                self.model, self.playhead, tuple(self.preview_size),
                analog_cfg=dict(
                    style=self.analog_style.get(),
                    strength=float(self.analog_strength.get()),
                    seed=int(self.analog_seed.get()),
                ),
            )
        self._preview_photo = ImageTk.PhotoImage(im, master=self.preview_label)
        self.preview_label.configure(image=self._preview_photo)

    def _load_shot_to_form(self):
        if not self.model.shots:
            return
        sh = self.model.shots[self.selected]
        self.v_name.set(str(sh.get("name", f"cut{self.selected + 1:02d}")))
        self.v_seconds.set(f"{float(sh.get('seconds', 1.0)):.2f}")
        self.v_motion.set(_motion_label(sh.get("motion")))
        self.v_speed.set(f"{float(sh.get('speed', 1.0)):.2f}")
        self.v_camera.set(_camera_angle(sh.get("camera")))
        self.v_step.set(str(int((sh.get("timing") or {}).get("step", 1))))
        self.v_fore.set(str(sh.get("foreshorten") or ""))
        self.v_trans.set(str(sh.get("transition") or ""))
        self.v_caption.set(str(sh.get("caption") or ""))

        st = sh.get("stretch")
        self.keys_text.delete("1.0", "end")
        if not st:
            self.v_st_mode.set("none")
        elif st is True or st == "auto":
            self.v_st_mode.set("auto")
            self.v_st_amt.set("0.18")
            self.v_st_sq.set("0.12")
            self.v_st_pivot.set("pelvis")
            self.v_st_part.set("body")
            self.v_st_head.set(True)
        elif isinstance(st, list):
            self.v_st_mode.set("keys")
            self.keys_text.insert("1.0", json.dumps(st, ensure_ascii=False))
        elif isinstance(st, dict):
            mode = st.get("mode", "keys" if "keys" in st else "auto")
            self.v_st_mode.set(mode)
            self.v_st_amt.set(str(st.get("amount", 0.18)))
            self.v_st_sq.set(str(st.get("squash", 0.12)))
            self.v_st_pivot.set(str(st.get("pivot", "pelvis")))
            self.v_st_part.set(str(st.get("part", "body")))
            self.v_st_head.set(bool(st.get("keep_head", True)))
            if mode == "keys":
                self.keys_text.insert("1.0", json.dumps(st.get("keys", []), ensure_ascii=False))

        sm = sh.get("smear")
        if not sm:
            self.v_sm_on.set(False)
        elif sm is True or sm == "auto":
            self.v_sm_on.set(True)
            self.v_sm_limbs.set("hand_r,hand_l,foot_r,foot_l")
            self.v_sm_thr.set("2.5")
            self.v_sm_gain.set("0.18")
            self.v_sm_max.set("0.85")
        elif isinstance(sm, dict):
            self.v_sm_on.set(True)
            limbs = sm.get("limbs", ["hand_r", "hand_l", "foot_r", "foot_l"])
            self.v_sm_limbs.set("all" if limbs == "all" else ",".join(limbs))
            self.v_sm_thr.set(str(sm.get("threshold", 2.5)))
            self.v_sm_gain.set(str(sm.get("gain", 0.18)))
            self.v_sm_max.set(str(sm.get("max_stretch", 0.85)))

        self._reload_fx_list()
        _, local_s = self.model.frame_to_shot(self.playhead)
        self.v_fx_t.set(f"{local_s:.2f}")

    def _reload_fx_list(self):
        self.fx_list.delete(0, "end")
        for i, fx in enumerate(self.model.shots[self.selected].get("fx") or []):
            t0 = float(fx.get("t", 0.0))
            dur = float(fx.get("seconds", 0.4))
            st = float(fx.get("strength", 1.0))
            self.fx_list.insert("end", f"{i + 1:02d}. t={t0:.2f}s  {fx.get('type')}  ({dur:.2f}s / {st:.2f})")

    # ---- 操作 ----
    def set_playhead(self, frame):
        self.playhead = max(0, min(int(frame), max(0, self.model.total_frames() - 1)))
        self.tc_var.set(f"{self.playhead / self.model.fps:05.2f}s  (f{self.playhead:04d})")
        self.draw_timeline()
        self.refresh_preview()

    def step_frame(self, delta):
        self.set_playhead(self.playhead + int(delta))

    def toggle_play(self):
        if self.playing:
            self.playing = False
            if self._after_id is not None:
                self.root.after_cancel(self._after_id)
                self._after_id = None
            self.play_btn.configure(text=_t("▶ 再生", "▶ Play", "> 播放"))
            return
        self.playing = True
        self.play_btn.configure(text=_t("■ 停止", "■ Stop", "■ 停止"))
        self._tick()

    def _tick(self):
        if not self.playing:
            return
        nxt = self.playhead + 1
        if nxt >= self.model.total_frames():
            nxt = 0
        self.set_playhead(nxt)
        delay = max(16, int(round(1000.0 / self.model.fps)))
        self._after_id = self.root.after(delay, self._tick)

    def zoom(self, factor):
        self._zoom = max(35.0, min(320.0, self._zoom * factor))
        self.draw_timeline()

    def add_shot(self):
        self.selected = self.model.add_shot(self.selected)
        self._load_shot_to_form()
        self.refresh()
        self.status_var.set(_t(f"カット {self.selected + 1} を追加しました", f"Added shot {self.selected + 1}", f"已添加镜头 {self.selected + 1}"))

    def duplicate_shot(self):
        self.selected = self.model.duplicate_shot(self.selected)
        self._load_shot_to_form()
        self.refresh()
        self.status_var.set(_t(f"カット {self.selected + 1} を複製しました", f"Duplicated shot {self.selected + 1}", f"已复制镜头 {self.selected + 1}"))

    def delete_shot(self):
        try:
            self.selected = self.model.delete_shot(self.selected)
        except ValueError as e:
            self.status_var.set(str(e))
            return
        self._load_shot_to_form()
        self.refresh()
        self.status_var.set(_t("カットを削除しました", "Deleted shot", "已删除镜头"))

    def move_shot(self, delta):
        self.selected = self.model.move_shot(self.selected, delta)
        self.refresh()
        self.status_var.set(_t(f"カットを移動しました（位置 {self.selected + 1}）", f"Moved shot to position {self.selected + 1}", f"已移动镜头至位置 {self.selected + 1}"))

    def split_at_playhead(self):
        idx, local_s = self.model.frame_to_shot(self.playhead)
        try:
            self.selected = self.model.split_shot(idx, local_s)
        except ValueError as e:
            self.status_var.set(str(e))
            return
        self._load_shot_to_form()
        self.refresh()
        self.status_var.set(_t(f"カット {idx + 1} を {local_s:.2f}s で分割しました", f"Split shot {idx + 1} at {local_s:.2f}s", f"已在 {local_s:.2f}s 处分割镜头 {idx + 1}"))

    def undo(self):
        if self.model.undo():
            self._load_shot_to_form()
            self.refresh()
            self.status_var.set(_t("元に戻しました", "Undone", "已撤销"))

    def redo(self):
        if self.model.redo():
            self._load_shot_to_form()
            self.refresh()
            self.status_var.set(_t("やり直しました", "Redone", "已重做"))

    def apply_basic(self):
        try:
            sec = max(1.0 / self.model.fps, float(self.v_seconds.get()))
            spd = float(self.v_speed.get())
            step = int(self.v_step.get())
        except ValueError as e:
            self.status_var.set(_t(f"入力エラー: {e}", f"Input error: {e}", f"输入错误: {e}"))
            return
        sh = self.model.shots[self.selected]
        motion_raw = self.v_motion.get().strip() or "idle"
        cam = dict(sh.get("camera") or {}) if isinstance(sh.get("camera"), dict) else {}
        cam["type"] = self.v_camera.get()
        timing = dict(sh.get("timing") or {})
        if step > 1:
            timing["step"] = step
        else:
            timing.pop("step", None)
        patch = {
            "name": self.v_name.get().strip() or f"cut{self.selected + 1:02d}",
            "seconds": round(sec, 3),
            "motion": {"type": motion_raw} if motion_raw in MOTION_CHOICES else motion_raw,
            "speed": spd if abs(spd - 1.0) > 1e-6 else None,
            "camera": cam,
            "timing": timing or None,
            "foreshorten": self.v_fore.get() or None,
            "transition": self.v_trans.get() or None,
            "caption": self.v_caption.get().strip() or None,
        }
        self.model.update_shot(self.selected, patch)
        self.refresh()
        self.status_var.set(_t(f"カット {self.selected + 1} の基本設定を反映しました", f"Applied basic settings to shot {self.selected + 1}", f"已应用镜头 {self.selected + 1} 的基本设置"))

    def apply_preset(self, name):
        try:
            self.model.apply_preset(self.selected, name)
        except ValueError as e:
            self.status_var.set(str(e))
            return
        self._load_shot_to_form()
        self.refresh()
        self.status_var.set(_t(
            f"プリセット「{ANIMEFX_PRESETS[name]['label']}」をカット {self.selected + 1} へ適用しました",
            f"Applied preset '{ANIMEFX_PRESETS[name]['label']}' to shot {self.selected + 1}",
            f"已将预设「{ANIMEFX_PRESETS[name]['label']}」应用到镜头 {self.selected + 1}",
        ))

    def apply_animefx(self):
        try:
            mode = self.v_st_mode.get()
            if mode == "none":
                st = None
            elif mode == "auto":
                st = {
                    "mode": "auto",
                    "amount": float(self.v_st_amt.get()),
                    "squash": float(self.v_st_sq.get()),
                    "pivot": self.v_st_pivot.get(),
                    "part": self.v_st_part.get(),
                    "keep_head": bool(self.v_st_head.get()),
                }
                _effects.validate_stretch(st)
            else:
                raw_keys = json.loads(self.keys_text.get("1.0", "end").strip() or "[]")
                st = {"mode": "keys", "keys": raw_keys, "keep_head": bool(self.v_st_head.get())}
                _effects.validate_stretch(st)

            if self.v_sm_on.get():
                limbs_raw = self.v_sm_limbs.get().strip()
                limbs = "all" if limbs_raw == "all" else [x.strip() for x in limbs_raw.split(",") if x.strip()]
                sm = {
                    "limbs": limbs,
                    "threshold": float(self.v_sm_thr.get()),
                    "gain": float(self.v_sm_gain.get()),
                    "max_stretch": float(self.v_sm_max.get()),
                    "keep_head": bool(self.v_st_head.get()),
                }
                _effects.validate_smear(sm)
            else:
                sm = None
        except Exception as e:
            self.status_var.set(_t(f"AnimeFX 入力エラー: {e}", f"AnimeFX input error: {e}", f"AnimeFX 输入错误: {e}"))
            return
        self.model.update_shot(self.selected, {"stretch": st, "smear": sm})
        self.refresh()
        self.status_var.set(_t(f"カット {self.selected + 1} に AnimeFX を反映しました", f"Applied AnimeFX to shot {self.selected + 1}", f"已应用 AnimeFX 到镜头 {self.selected + 1}"))

    def add_fx(self):
        try:
            item = {
                "t": float(self.v_fx_t.get()),
                "type": self.v_fx_type.get(),
                "seconds": float(self.v_fx_sec.get()),
                "strength": float(self.v_fx_str.get()),
            }
            if item["type"] in _sakuga.KINDS:
                _sakuga.check(item)
        except Exception as e:
            self.status_var.set(_t(f"FX 入力エラー: {e}", f"FX input error: {e}", f"FX 输入错误: {e}"))
            return
        self.model.add_fx(self.selected, item)
        self._reload_fx_list()
        self.refresh()
        self.status_var.set(_t(f"FX {item['type']} を追加しました", f"Added FX {item['type']}", f"已添加 FX {item['type']}"))

    def remove_fx(self):
        sel = self.fx_list.curselection()
        if not sel:
            return
        self.model.remove_fx(self.selected, int(sel[0]))
        self._reload_fx_list()
        self.refresh()
        self.status_var.set(_t("FX を削除しました", "Removed FX", "已删除 FX"))

    def _sim_plan(self):
        from ..core import sim_policy
        return sim_policy.resolve(
            mode=self.v_sim_mode.get(),
            purpose="film",
            style=self.v_char_style.get(),
            profile=self._pc_profile,
        )

    def _compute_sim_summary(self):
        try:
            from ..core import sim_policy
            return sim_policy.summary_line(self._sim_plan())
        except Exception:
            return ""

    def _on_sim_change(self):
        self._live_frame_cache = None
        txt = self._compute_sim_summary()
        self.sim_summary_var.set(txt)
        if txt:
            self.status_var.set(_t(f"シミュレーション設定を更新: {txt}", f"Simulation updated: {txt}", f"已更新模拟设置: {txt}"))

    def _load_profile_summary(self, *, refresh=False):
        try:
            from ..core import profile
            prof = profile.load(refresh=refresh, save=refresh)
            self._pc_profile = prof
            return f"PC: {profile.summary_line(prof)}"
        except Exception:
            return ""

    def apply_pc_profile(self):
        """PC環境プロファイルを再計測・保存し、推奨出力解像度とプレビュー解像度を適用する。"""
        from ..core import profile
        prof = profile.load(refresh=True, save=True)
        self._pc_profile = prof
        render_cfg = prof["tools"]["render"]
        w, h = int(render_cfg["export_size"][0]), int(render_cfg["export_size"][1])
        pw, ph = int(render_cfg["preview_size"][0]), int(render_cfg["preview_size"][1])
        self.model.push_undo()
        self.model.movie["size"] = [w, h]
        self.v_w.set(str(w))
        self.v_h.set(str(h))
        self.preview_size = [pw, ph]
        self.profile_var.set(f"PC: {profile.summary_line(prof)}")
        self.sim_summary_var.set(self._compute_sim_summary())
        self._live_frame_cache = None
        self.refresh()
        enc = prof["tools"]["video"].get("encoder") or prof["tools"]["video"].get("mode")
        self.status_var.set(_t(
            f"環境最適化を適用（{prof['tier'].upper()} / 出力 {w}×{h} / 推奨動画 {enc}）",
            f"Applied PC profile ({prof['tier'].upper()} / output {w}×{h} / encoder {enc})",
            f"已应用环境优化（{prof['tier'].upper()} / 输出 {w}×{h} / 编码 {enc}）",
        ))
        return prof

    def apply_movie_settings(self):
        try:
            fps = int(self.v_fps.get())
            w, h = int(self.v_w.get()), int(self.v_h.get())
            if w % 2 or h % 2 or w < 16 or h < 16:
                raise ValueError(_t("解像度は16以上の偶数にしてください", "Resolution must be even integers >= 16", "分辨率必须为不小于 16 的偶数"))
            self.model.fps = fps
            self.model.movie["size"] = [w, h]
            self.refresh()
            self.status_var.set(_t(f"出力設定を更新しました（{w}×{h}, {fps}fps）", f"Updated output settings ({w}×{h}, {fps}fps)", f"已更新输出设置（{w}×{h}, {fps}fps）"))
        except Exception as e:
            self.status_var.set(_t(f"設定エラー: {e}", f"Settings error: {e}", f"设置错误: {e}"))

    def pick_srt(self):
        p = self.filedialog.askopenfilename(parent=self.root, filetypes=[(_t("SRT 字幕", "SRT Subtitles", "SRT 字幕"), "*.srt"), (_t("すべて", "All Files", "所有文件"), "*.*")])
        if p:
            self.srt_path.set(p)

    def _confirm_changes(self):
        if not self.model.dirty:
            return True
        answer = self.messagebox.askyesnocancel(
            "Film Studio",
            _t(
                "編集中の変更を保存しますか？\n「いいえ」を選ぶと未保存の変更は失われます。",
                "Save pending changes?\nChoosing No discards unsaved edits.",
                "是否保存当前更改？\n选择“否”将丢弃未保存的更改。",
            ),
            parent=self.root)
        if answer is None:
            return False
        return self.save() if answer else True

    def open_project(self):
        from ..core import projects as _projects
        init_dir = str(_projects.dialog_initial_dir(ROOT, for_new=False))
        p = self.filedialog.askopenfilename(parent=self.root, initialdir=init_dir, filetypes=[("project.json", "*.json")])
        if not p or not self._confirm_changes():
            return
        try:
            loaded = TimelineModel.load(p)
            loaded.validate()
            self.model = loaded
            self.selected = 0
            self.playhead = 0
            self._live_frame_cache = None
            self.v_fps.set(str(self.model.fps))
            self.v_w.set(str(self.model.size[0]))
            self.v_h.set(str(self.model.size[1]))
            self._load_shot_to_form()
            self.refresh()
            self.status_var.set(_t(f"読み込みました: {p}", f"Loaded: {p}", f"已加载: {p}"))
        except Exception as e:
            self.messagebox.showerror("Film Studio", _t(f"読み込めませんでした:\n{e}", f"Failed to load:\n{e}", f"无法加载:\n{e}"), parent=self.root)

    def save(self):
        if self.model.path is None:
            return self.save_as()
        try:
            dest = self.model.save()
            self.summary_var.set(self._summary_text())
            self.status_var.set(_t(f"保存しました: {dest}", f"Saved: {dest}", f"已保存: {dest}"))
            return True
        except Exception as e:
            self.messagebox.showerror("Film Studio", _t(f"保存エラー:\n{e}", f"Save error:\n{e}", f"保存错误:\n{e}"), parent=self.root)
            return False

    def save_as(self):
        from ..core import projects as _projects
        init_dir = str(_projects.dialog_initial_dir(ROOT, for_new=True))
        p = self.filedialog.asksaveasfilename(parent=self.root, initialdir=init_dir, defaultextension=".json", filetypes=[("project.json", "*.json")])
        if not p:
            return False
        try:
            _projects.guard_new_project_path(Path(p).parent, root=ROOT)
            dest = self.model.save(p)
            self.summary_var.set(self._summary_text())
            self.status_var.set(_t(f"保存しました: {dest}", f"Saved: {dest}", f"已保存: {dest}"))
            return True
        except Exception as e:
            self.messagebox.showerror("Film Studio", _t(f"保存エラー:\n{e}", f"Save error:\n{e}", f"保存错误:\n{e}"), parent=self.root)
            return False

    def export_edit_plan(self):
        p = self.filedialog.asksaveasfilename(parent=self.root, defaultextension=".json", initialfile="edit_plan.json", filetypes=[(_t("編集表 JSON", "Edit Plan JSON", "编辑表 JSON"), "*.json")])
        if not p:
            return
        try:
            sim_info = self._sim_plan()
            sim_summary = {
                "requested_mode": sim_info["requested_mode"],
                "style": sim_info["style"],
                "effective_mode": sim_info["effective_mode"],
                "cloth": {k: sim_info["cloth"][k] for k in ("mode", "sway_enabled", "ipc_enabled", "shape_limit", "ipc_node_budget")},
                "softbody": {k: sim_info["softbody"][k] for k in ("mode", "enabled", "regions", "sway_scale", "max_depth_mm", "fem_allowed")},
                "vfx": sim_info["vfx"],
                "film_cache": sim_info["film_cache"],
            }
        except Exception:
            sim_summary = None
        try:
            dest = self.model.export_edit_plan(
                p,
                analog=dict(
                    style=self.analog_style.get(),
                    strength=float(self.analog_strength.get()),
                    seed=int(self.analog_seed.get()),
                ),
                srt=self.srt_path.get().strip() or None,
                simulation=sim_summary,
            )
            self._log(_t(f"編集表を出力しました: {dest}", f"Exported edit plan: {dest}", f"已导出编辑表: {dest}"))
            self.status_var.set(_t(f"編集表を出力しました: {dest}", f"Exported edit plan: {dest}", f"已导出编辑表: {dest}"))
        except Exception as e:
            self._log(_t(f"編集表エラー: {e}", f"Edit plan error: {e}", f"编辑表错误: {e}"))

    def _log(self, text):
        self.log_text.insert("end", text.rstrip() + "\n")
        self.log_text.see("end")

    def render_live_frame(self):
        """現在のプレイヘッド 1 コマを drawn.Stage で実描画してプレビューへ反映する。"""
        frame = self.playhead
        try:
            norm = self.model.validate()
        except Exception as e:
            self.status_var.set(_t(f"検証エラー: {e}", f"Validation error: {e}", f"校验错误: {e}"))
            return
        folder = self.model.path.parent if self.model.path else ROOT
        plan = self._sim_plan()  # Tkの選択値はメインスレッド上で読む
        size = tuple(self.preview_size)
        self.status_var.set(_t(f"実描画中... f{frame:04d}", f"Rendering frame... f{frame:04d}", f"正在渲染帧... f{frame:04d}"))

        def worker():
            try:
                from PIL import Image
                s = drawn.Stage(norm, folder, world=False)
                try:
                    s.sim_override = plan
                    # 再試写時に演算の入力が一致したカットだけを共有する。
                    with self._preview_lock:
                        s._sway_cache = self._preview_sway
                        P = s.plan(norm["movie"]["shots"], norm["movie"]["fps"], size)
                        self._preview_sway = getattr(s, "_sway_cache", None)
                    img = s.draw(P, min(frame, P.F - 1)).copy()
                finally:
                    if s.R is not None:
                        s.R.clear()
                im = Image.fromarray(img)
                self.root.after(0, lambda: self._set_live_frame(frame, im))
            except Exception as exc:
                self.root.after(0, lambda e=exc: self.status_var.set(_t(f"実描画エラー: {e}", f"Render error: {e}", f"渲染错误: {e}")))

        threading.Thread(target=worker, daemon=True).start()

    def _set_live_frame(self, frame, im):
        self._live_frame_cache = (frame, im)
        self.refresh_preview()
        self.status_var.set(_t(f"実描画プレビューを更新しました (f{frame:04d})", f"Updated live preview (f{frame:04d})", f"已更新实渲预览 (f{frame:04d})"))

    def postprocess_mp4_dialog(self):
        src = self.filedialog.askopenfilename(parent=self.root, title=_t("元 MP4 を選択", "Select Source MP4", "选择源 MP4"), filetypes=[(_t("MP4 動画", "MP4 Video", "MP4 视频"), "*.mp4")])
        if not src:
            return
        dst = self.filedialog.asksaveasfilename(parent=self.root, title=_t("出力 MP4 を指定", "Select Output MP4", "指定输出 MP4"), defaultextension=".mp4", filetypes=[(_t("MP4 動画", "MP4 Video", "MP4 视频"), "*.mp4")])
        if not dst:
            return
        analog_cfg = dict(
            style=self.analog_style.get(),
            strength=float(self.analog_strength.get()),
            seed=int(self.analog_seed.get()),
        )
        srt = self.srt_path.get().strip() or None
        self.status_var.set(_t("MP4 後処理を実行中...", "Running MP4 post-process...", "正在执行 MP4 后期处理..."))

        def worker():
            try:
                res = postprocess_mp4(src, dst, analog_cfg=analog_cfg, srt_path=srt)
                self.root.after(0, lambda: self._log(_t(f"後処理完了: {res['out']} ({res['frames']} frames)", f"Post-process done: {res['out']} ({res['frames']} frames)", f"后期处理完成: {res['out']} ({res['frames']} frames)")))
                self.root.after(0, lambda: self.status_var.set(_t(f"MP4 後処理完了: {Path(res['out']).name}", f"MP4 post-process done: {Path(res['out']).name}", f"MP4 后期处理完成: {Path(res['out']).name}")))
            except Exception as exc:
                self.root.after(0, lambda e=exc: self._log(_t(f"後処理エラー: {e}", f"Post-process error: {e}", f"后期处理错误: {e}")))
                self.root.after(0, lambda e=exc: self.status_var.set(_t(f"後処理エラー: {e}", f"Post-process error: {e}", f"后期处理错误: {e}")))

        threading.Thread(target=worker, daemon=True).start()

    def export_mp4(self):
        if self._proc is not None and self._proc.poll() is None:
            self.status_var.set(_t("すでに書き出し中です", "Export already running", "正在导出中"))
            return
        if (self.model.path is None or self.model.dirty) and not self.save():
            return
        try:
            self.model.check_saved()
        except (OSError, ValueError) as e:
            self.messagebox.showerror("Film Studio", _t(f"書き出しエラー:\n{e}", f"Export error:\n{e}", f"导出错误:\n{e}"), parent=self.root)
            return
        # フォルダを渡すと同じ場所の別作品 project.json が使われる。
        cmd = [sys.executable, "-X", "utf8", "-m", "halo", "movie", str(self.model.path.absolute())]
        env = dict(os.environ)
        try:
            from ..core import profile
            prof = getattr(self, "_pc_profile", None) or profile.load(save=False)
            for k, v in profile.env_overrides(prof).items():
                if k not in env or not env[k].strip():
                    env[k] = v
        except Exception:
            pass
        sim_var = getattr(self, "v_sim_mode", None)
        if not env.get("HALO_SIM_MODE", "").strip() and sim_var is not None:
            env["HALO_SIM_MODE"] = sim_var.get()
        style_var = getattr(self, "v_char_style", None)
        if not env.get("HALO_CHAR_STYLE", "").strip() and style_var is not None:
            env["HALO_CHAR_STYLE"] = style_var.get()
        self._log(f"$ {' '.join(cmd)}")
        self.status_var.set(_t("MP4 を書き出し中...", "Exporting MP4...", "正在导出 MP4..."))

        def worker():
            try:
                proc = subprocess.Popen(cmd, cwd=ROOT, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, encoding="utf-8", errors="replace")
                self._proc = proc
                for line in proc.stdout:
                    ln = line.rstrip()
                    if ln:
                        self.root.after(0, lambda t=ln: self._log(t))
                rc = proc.wait()
                self.root.after(0, lambda: self.status_var.set(_t(
                    f"MP4 書き出し完了 (RC={rc})" if rc == 0 else f"書き出し失敗 (RC={rc})",
                    f"MP4 export complete (RC={rc})" if rc == 0 else f"Export failed (RC={rc})",
                    f"MP4 导出完成 (RC={rc})" if rc == 0 else f"导出失败 (RC={rc})",
                )))
            except Exception as exc:
                self.root.after(0, lambda e=exc: self._log(_t(f"書き出しエラー: {e}", f"Export error: {e}", f"导出错误: {e}")))

        threading.Thread(target=worker, daemon=True).start()

    def close(self):
        if not self._confirm_changes():
            return
        self.playing = False
        if self._after_id is not None:
            try:
                self.root.after_cancel(self._after_id)
            except Exception:
                pass
            self._after_id = None
        if self._proc is not None and self._proc.poll() is None:
            try:
                self._proc.terminate()
            except Exception:
                pass
        self.root.destroy()


def open_studio(project=None):
    import tkinter as tk
    from ..core.mac_tk import desktop_available
    if not desktop_available():
        raise RuntimeError("デスクトップ環境に接続できません。GUI タイムラインには画面が必要です。")
    root = tk.Tk()
    FilmStudioDesk(root, project)
    root.mainloop()


def main(argv=None):
    args = list(sys.argv[1:] if argv is None else argv)
    try:
        from ..license import notify_startup
        notify_startup(args)
    except ImportError:
        pass
    project = args[0] if args else None
    open_studio(project)
    return 0


if __name__ == "__main__":
    sys.exit(main())
