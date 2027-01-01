# Copyright (c) 2026 Lida
"""動き・表情のコマを見本の動画と並べて見る確認ツール（D25）。

    python -m halo.watch projects/作品名 --ref 見本.mp4 --shot あいさつ --at 0,1.2,2.6 --yaw 0,-42,65 --follow head
    python -m halo.watch projects/作品名 --shot 跳ぶ --every 0.1 --only Halo_Hair,Halo_SleeveL --yaw 0,150
    python -m halo.watch projects/作品名 --ref 見本.mp4 --shot あいさつ --movie

※ cli.py へは 2 行で接続できる:
    from . import watch
    watch.register(add("watch", watch.cmd_watch, "動き・表情のコマを見本の動画と並べて見る"))
"""
import argparse
import copy
import fractions
import json
import math
import re
import subprocess
import sys
from pathlib import Path

import numpy as np

from .core.geom import Material, unit
from .core.render import Renderer, orbit, perspective, save
from .film import video
from .spec import SpecError, normalize

SCHEMA_VERSION = 1
HEADER_H = 26
GAP = 6
BG_COLOR = (28, 30, 38)
HEADER_BG = (40, 43, 54)
HEADER_FG = (240, 242, 248)
LOOK_CHOICES = ("toon", "clay", "real")


# ------------------------------------------------------------------ 入力解析
def _parse_floats(text, name):
    if text is None:
        return None
    if isinstance(text, (list, tuple, np.ndarray)):
        vals = [float(x) for x in text]
    else:
        raw = [s.strip() for s in str(text).split(",") if s.strip() != ""]
        if not raw:
            raise ValueError(f"{name} が空です")
        try:
            vals = [float(s) for s in raw]
        except ValueError as e:
            raise ValueError(f"{name} の数値が解釈できません: {text!r}") from e
    if not vals:
        raise ValueError(f"{name} が空です")
    if not all(math.isfinite(v) for v in vals):
        raise ValueError(f"{name} に有限でない値が含まれています: {text!r}")
    return vals


def _parse_names(text):
    if text is None:
        return None
    if isinstance(text, (list, tuple)):
        names = [str(x).strip() for x in text if str(x).strip()]
    else:
        names = [s.strip() for s in str(text).split(",") if s.strip()]
    if not names:
        raise ValueError("--only の部品名が空です")
    return list(dict.fromkeys(names))


def _parse_box(text):
    if text is None:
        return None
    vals = _parse_floats(text, "--ref-box")
    if len(vals) != 4:
        raise ValueError(f"--ref-box は x,y,w,h の4数値が必要です: {text!r}")
    x, y, w, h = vals
    if w <= 0 or h <= 0:
        raise ValueError(f"--ref-box の幅・高さは正が必要です: {text!r}")
    return [float(x), float(y), float(w), float(h)]


def _parse_size(text, default=(480, 480)):
    if text is None:
        return int(default[0]), int(default[1])
    if isinstance(text, (list, tuple)) and len(text) == 2:
        w, h = int(text[0]), int(text[1])
    else:
        raw = [s.strip() for s in re.split(r"[,xX×\s]+", str(text)) if s.strip()]
        if len(raw) != 2:
            raise ValueError(f"--size は 幅,高さ で指定してください: {text!r}")
        try:
            w, h = int(raw[0]), int(raw[1])
        except ValueError as e:
            raise ValueError(f"--size の値が解釈できません: {text!r}") from e
    if w < 16 or h < 16:
        raise ValueError(f"--size が小さすぎます: {w}x{h}")
    return w + (w % 2), h + (h % 2)


def _safe_name(name):
    s = re.sub(r'[\\/:*?"<>|\s]+', "_", str(name)).strip("_")
    return s or "shot"


def _load_project(project, base_override=None):
    p = Path(project).resolve()
    pf = p / "project.json" if p.is_dir() else p
    if not pf.is_file():
        raise ValueError(f"プロジェクトファイルが見つかりません: {pf}")
    raw = json.loads(pf.read_text("utf8"))
    spec = normalize(raw)
    if base_override:
        base_dir = Path(__file__).resolve().parent.parent / "assets" / "base" / str(base_override)
        if not (base_dir / "base.json").is_file():
            raise ValueError(f"素体 {base_override!r} が見つかりません: {base_dir}")
        if not spec.get("character"):
            raise ValueError("project.json に character がありません")
        spec["character"]["base"] = str(base_override)
    if not spec.get("character"):
        raise ValueError("project.json に character がありません")
    return pf.parent, spec


def _resolve_shot(spec, shot_key):
    movie = spec.get("movie") or {}
    shots = movie.get("shots") or []
    if not shots:
        raise ValueError("project.json に movie.shots がありません")
    names = [str(s.get("name", f"shot_{i}")) for i, s in enumerate(shots)]
    if shot_key is None:
        return 0, shots[0], names[0]
    for i, (s, nm) in enumerate(zip(shots, names)):
        if nm == str(shot_key):
            return i, s, nm
    try:
        idx = int(shot_key)
    except ValueError:
        idx = -1
    if 0 <= idx < len(shots):
        return idx, shots[idx], names[idx]
    raise ValueError(f"カット {shot_key!r} がありません。使えるカット: {', '.join(names)}")


# ------------------------------------------------------------------ 見本動画
def _parse_rate(text):
    if not text or text in ("0/0", "N/A"):
        return None
    try:
        val = float(fractions.Fraction(str(text)))
        return val if math.isfinite(val) and val > 0 else None
    except (ValueError, ZeroDivisionError):
        return None


def probe_video(path):
    """ffprobe 経由で見本動画のメタデータを取得・検証する。"""
    p = Path(path)
    if not p.is_file():
        raise ValueError(f"見本動画が見つかりません: {p}")
    fp = video.ffprobe()
    cmd = [
        fp, "-v", "error", "-select_streams", "v:0",
        "-count_frames",
        "-show_entries", "stream=width,height,r_frame_rate,avg_frame_rate,nb_read_frames,nb_frames,duration",
        "-show_entries", "format=duration",
        "-of", "json",
        str(p),
    ]
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, errors="replace", timeout=30)
    except (OSError, subprocess.SubprocessError) as e:
        raise ValueError(f"見本動画を検査できません: {p} ({e})") from e
    if proc.returncode != 0:
        err = (proc.stderr or "").strip().splitlines()
        raise ValueError(f"見本動画を読めません: {p} ({err[-1] if err else 'ffprobe失敗'})")
    try:
        info = json.loads(proc.stdout or "{}")
    except json.JSONDecodeError as e:
        raise ValueError(f"見本動画の情報解析に失敗しました: {p}") from e
    streams = info.get("streams") or []
    if not streams:
        raise ValueError(f"見本動画に映像ストリームがありません: {p}")
    st = streams[0]
    w = int(st.get("width") or 0)
    h = int(st.get("height") or 0)
    if w <= 0 or h <= 0:
        raise ValueError(f"見本動画の解像度が不正です: {w}x{h} ({p})")
    fps = _parse_rate(st.get("r_frame_rate")) or _parse_rate(st.get("avg_frame_rate"))
    if not fps:
        raise ValueError(f"見本動画のフレームレートを取得できません: {p}")
    nb_raw = st.get("nb_read_frames") or st.get("nb_frames")
    n_frames = None
    if nb_raw not in (None, "N/A", ""):
        try:
            n_frames = int(nb_raw)
        except ValueError:
            n_frames = None
    dur_raw = st.get("duration") or (info.get("format") or {}).get("duration")
    duration = None
    if dur_raw not in (None, "N/A", ""):
        try:
            duration = float(dur_raw)
        except ValueError:
            duration = None
    if n_frames is None or n_frames <= 0:
        if duration and duration > 0:
            n_frames = int(round(duration * fps))
        else:
            raise ValueError(f"見本動画のコマ数を取得できません: {p}")
    if duration is None or duration <= 0:
        duration = n_frames / fps
    return dict(path=str(p.resolve()), width=w, height=h, fps=float(fps), n_frames=int(n_frames), duration=float(duration))


def read_ref_frames(meta, indices):
    """video.ffmpeg() 経由で、指定コマ番号（0始まり）の RGB 画像を正確に取得する。"""
    if not indices:
        return {}
    uniq = sorted({int(i) for i in indices if 0 <= int(i) < meta["n_frames"]})
    if not uniq:
        return {}
    w, h = meta["width"], meta["height"]
    frame_bytes = w * h * 3
    expr = "+".join(f"eq(n\\,{i})" for i in uniq)
    cmd = [
        video.ffmpeg(), "-v", "error",
        "-i", meta["path"],
        "-vf", f"select={expr}",
        "-fps_mode", "passthrough",
        "-f", "rawvideo", "-pix_fmt", "rgb24", "-",
    ]
    try:
        proc = subprocess.run(cmd, capture_output=True, timeout=120)
    except (OSError, subprocess.SubprocessError) as e:
        raise ValueError(f"見本動画のフレーム読込に失敗しました: {meta['path']} ({e})") from e
    if proc.returncode != 0:
        err = (proc.stderr or b"").decode("utf8", "replace").strip().splitlines()
        raise ValueError(f"見本動画のフレーム読込に失敗しました: {err[-1] if err else 'ffmpeg失敗'}")
    raw = proc.stdout
    got = len(raw) // frame_bytes
    if got < len(uniq):
        raise ValueError(f"見本動画から要求した {len(uniq)} コマ中 {got} コマしか読めませんでした: {meta['path']}")
    out = {}
    for k, idx in enumerate(uniq):
        buf = raw[k * frame_bytes:(k + 1) * frame_bytes]
        out[idx] = np.frombuffer(buf, dtype=np.uint8).reshape((h, w, 3)).copy()
    return out


class _RefStream:
    """--movie 用に見本動画を video.ffmpeg() 経由で順次デコードするリーダー。"""

    def __init__(self, meta):
        self.meta = meta
        self.w, self.h = meta["width"], meta["height"]
        self.frame_bytes = self.w * self.h * 3
        self.next_idx = 0
        self.cache = {}
        self.proc = subprocess.Popen(
            [video.ffmpeg(), "-v", "error", "-i", meta["path"], "-f", "rawvideo", "-pix_fmt", "rgb24", "-"],
            stdout=subprocess.PIPE, stderr=subprocess.PIPE,
        )

    def get(self, idx):
        idx = int(idx)
        if idx < 0 or idx >= self.meta["n_frames"]:
            return None
        if idx in self.cache:
            return self.cache[idx]
        while self.next_idx <= idx:
            buf = self.proc.stdout.read(self.frame_bytes)
            if len(buf) < self.frame_bytes:
                return None
            img = np.frombuffer(buf, dtype=np.uint8).reshape((self.h, self.w, 3)).copy()
            self.cache[self.next_idx] = img
            self.next_idx += 1
        # メモリ抑制：古いコマは直近12コマだけ残す
        drop = [k for k in self.cache if k < idx - 12]
        for k in drop:
            del self.cache[k]
        return self.cache.get(idx)

    def close(self):
        if self.proc is not None:
            try:
                if self.proc.stdout:
                    self.proc.stdout.close()
                if self.proc.stderr:
                    self.proc.stderr.close()
                self.proc.terminate()
                self.proc.wait(timeout=5)
            except Exception:
                try:
                    self.proc.kill()
                except Exception:
                    pass
            self.proc = None


# ------------------------------------------------------------------ 顔検出・サイズ合わせ
def _skin_candidates(rgb):
    """YCrCb 肌色領域から顔ボックス候補を返す。"""
    import cv2
    ycrcb = cv2.cvtColor(rgb, cv2.COLOR_RGB2YCrCb)
    mask = cv2.inRange(ycrcb, (40, 132, 77), (255, 178, 128))
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
    h, w = rgb.shape[:2]
    n_labels, _, stats, _ = cv2.connectedComponentsWithStats(mask)
    cands = []
    min_area = max(64, int(w * h * 0.004))
    for i in range(1, n_labels):
        x, y, bw, bh, area = stats[i]
        if area < min_area:
            continue
        aspect = bw / max(bh, 1)
        if not (0.35 <= aspect <= 2.4):
            continue
        # 顔中心が肌領域やや上に寄る想定で正方形候補化
        side = max(bw, bh) * 1.15
        cx, cy = x + bw * 0.5, y + bh * 0.45
        cands.append((area, (cx - side / 2, cy - side / 2, cx + side / 2, cy + side / 2)))
    cands.sort(key=lambda it: -it[0])
    return [b for _, b in cands[:4]]


def detect_face_box(rgb):
    """見本フレームから顔領域 [x, y, w, h] を自動検出する。失敗時は None。"""
    from .face import net
    h, w = rgb.shape[:2]
    if net.weights() is None:
        return None
    skin_boxes = _skin_candidates(rgb)
    # 画面上半分の正方形候補も併せて検査
    half = min(w, h) * 0.55
    base_boxes = [
        (0.0, 0.0, float(w), float(h)),
        (w * 0.5 - half, 0.0, w * 0.5 + half, min(float(h), half * 2.0)),
    ]
    boxes = skin_boxes + base_boxes
    try:
        res = net.landmarks28(rgb, boxes)
    except Exception:
        return None
    if res is None or len(res) == 0:
        return None
    best_score, best_pts = -1.0, None
    for i in range(len(boxes)):
        pts = res[i]
        # 両目 (11-22) とあご (2)・口 (24-27) の信頼度
        score = float(pts[[2, 11, 14, 17, 20, 23, 25, 26], 2].mean())
        if score > best_score:
            best_score, best_pts = score, pts
    if best_pts is None or best_score < 0.35:
        return None
    xy = best_pts[:, :2]
    x0, y0 = float(xy[:, 0].min()), float(xy[:, 1].min())
    x1, y1 = float(xy[:, 0].max()), float(xy[:, 1].max())
    fw, fh = x1 - x0, y1 - y0
    if fw < 8 or fh < 8:
        return None
    # 眉の上からあご先までの顔ボックスをやや広め（額を含む）に調整
    pad_top = fh * 0.35
    pad_bot = fh * 0.08
    pad_side = fw * 0.12
    bx0 = max(0.0, x0 - pad_side)
    by0 = max(0.0, y0 - pad_top)
    bx1 = min(float(w), x1 + pad_side)
    by1 = min(float(h), y1 + pad_bot)
    return [bx0, by0, max(1.0, bx1 - bx0), max(1.0, by1 - by0)]


def _project_point(view, proj, p, size):
    w, h = size
    c = proj @ (view @ np.array([p[0], p[1], p[2], 1.0], dtype=np.float64))
    if abs(c[3]) < 1e-8:
        return None
    nx, ny = c[0] / c[3], c[1] / c[3]
    return float((nx * 0.5 + 0.5) * w), float((0.5 - ny * 0.5) * h)


def _model_face_rect(st, P, f, view, proj, size):
    """モデルの顔領域（画面座標 cx, cy, h）をランドマークから算出する。"""
    i_head = st.rig.i["Head"]
    M = st.rig.matrices(P.D, P.P, f, P.root[f])[i_head]
    lm = st.base.landmarks
    pts = {}
    for k in ("head_center", "chin", "nose", "eye"):
        if k in lm:
            v = M[:, :3] @ np.asarray(lm[k], float) + M[:, 3]
            pts[k] = _project_point(view, proj, v, size)
    if "eye" in lm:
        el = np.asarray(lm["eye"], float)
        er = np.array([el[0], -el[1], el[2]], float)
        pts["eye_r"] = _project_point(view, proj, M[:, :3] @ er + M[:, 3], size)
    valid = [p for p in pts.values() if p is not None]
    if not valid or pts.get("chin") is None or pts.get("head_center") is None:
        return None
    chin_y = pts["chin"][1]
    hc_y = pts["head_center"][1]
    # 顔（額〜あご）は head_center〜chin の約 1.15 倍相当
    face_h = abs(chin_y - hc_y) * 1.35
    if face_h < 4.0:
        return None
    cx = float(np.mean([p[0] for p in valid]))
    if pts.get("eye") is not None and pts.get("eye_r") is not None:
        cx = 0.5 * (pts["eye"][0] + pts["eye_r"][0])
    cy = 0.5 * (chin_y + (chin_y - face_h))
    return cx, cy, face_h


def fit_ref_frame(rgb, size, ref_box=None, model_face=None):
    """見本フレームをパネルサイズへ等方フィット。顔ボックスがあればモデル顔サイズ・位置に合わせる。"""
    import cv2
    pw, ph = size
    sh, sw = rgb.shape[:2]
    if ref_box is not None and model_face is not None and ref_box[3] > 1.0:
        rx, ry, rw, rh = ref_box
        rcx, rcy = rx + rw * 0.5, ry + rh * 0.5
        mcx, mcy, mh = model_face
        scale = float(mh / rh)
        scale = max(0.05, min(20.0, scale))
        M = np.array([
            [scale, 0.0, mcx - rcx * scale],
            [0.0, scale, mcy - rcy * scale],
        ], dtype=np.float32)
        interp = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LINEAR
        return cv2.warpAffine(rgb, M, (pw, ph), flags=interp, borderValue=BG_COLOR)
    # 顔情報がない場合：等方レターボックス
    scale = min(pw / sw, ph / sh)
    nw, nh = max(1, int(round(sw * scale))), max(1, int(round(sh * scale)))
    interp = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LINEAR
    resized = cv2.resize(rgb, (nw, nh), interpolation=interp)
    canvas = np.empty((ph, pw, 3), dtype=np.uint8)
    canvas[:] = BG_COLOR
    ox = (pw - nw) // 2
    oy = (ph - nh) // 2
    canvas[oy:oy + nh, ox:ox + nw] = resized
    return canvas


# ------------------------------------------------------------------ カメラ計算
def _head_frame(M):
    """頭の骨の 3x4 行列からスケールを除いたワールド直交基底 (3x3) を返す。"""
    cols = M[:, :3].astype(np.float64)
    c0 = unit(cols[:, 0])
    c2 = unit(cols[:, 2] - np.dot(cols[:, 2], c0) * c0)
    c1 = np.cross(c2, c0)
    return np.column_stack([c0, c1, c2])


def compute_camera(st, P, f, yaw, pitch, fov, size, follow=None):
    """1パネル分のカメラ (eye, target, up, view, proj) を返す。"""
    pw, ph = size
    aspect = pw / ph
    proj = perspective(fov, aspect)
    if follow == "head":
        i_head = st.rig.i["Head"]
        M = st.rig.matrices(P.D, P.P, f, P.root[f])[i_head]
        R_head = _head_frame(M)
        lm = st.base.landmarks
        hc_w = M[:, :3] @ np.asarray(lm["head_center"], float) + M[:, 3]
        nose_w = M[:, :3] @ np.asarray(lm["nose"], float) + M[:, 3]
        chin_w = M[:, :3] @ np.asarray(lm["chin"], float) + M[:, 3]
        # 同じ Head 骨上の剛体点 → 頭回転時に鼻の画面位置は不変
        target = 0.65 * hc_w + 0.35 * nose_w + 0.15 * (chin_w - hc_w)
        yr, pr = math.radians(yaw), math.radians(pitch)
        # 骨格座標 (+X前, +Y本人の左, +Z上) → render.orbit と同じ符号規約
        d_skel = np.array([math.cos(yr) * math.cos(pr), math.sin(yr) * math.cos(pr), math.sin(pr)], float)
        d_w = unit(R_head @ d_skel)
        up_ref = R_head[:, 2]
        if abs(float(np.dot(d_w, up_ref))) > 0.999:
            up_ref = -R_head[:, 0]
        # 身長スケールに比例させて3体型で顔サイズをそろえる
        head_span = max(0.05, float(np.linalg.norm(hc_w - chin_w)) * 1.9)
        dist = head_span / (2.0 * math.tan(math.radians(fov) * 0.5) * 0.68)
        eye = target + dist * d_w
        fwd = unit(target - eye)
        right = unit(np.cross(fwd, up_ref))
        up = np.cross(right, fwd)
        view = np.eye(4, dtype=np.float64)
        view[:3, :3] = np.stack([right, up, -fwd], axis=0)
        view[:3, 3] = -view[:3, :3] @ eye
        return eye, target, up, view, proj

    H = float(st.spec["character"]["body"]["height"])
    hips = P.A["hips"][f]
    target = np.array([hips[0], hips[1], H * 0.56], dtype=np.float64)
    dist = (H * 1.48) / (2.0 * math.tan(math.radians(fov) * 0.5))
    eye, view = orbit(target, yaw, pitch, dist)
    up = view[1, :3].copy()
    return eye, target, up, view, proj


# ------------------------------------------------------------------ --only マスク描画
class _OnlyMaskRenderer:
    """--only 指定部品のシルエットマスクを描く専用 Renderer（指定外画素=0 を厳密保証）。"""

    def __init__(self, st, only_names):
        self.R = Renderer()
        self.base = copy.copy(st.base)
        self.parts = {}
        self.only_names = list(only_names)
        white = Material("__watch_mask__", (1.0, 1.0, 1.0), "flat", emit=1.0, ink=0.0, shadow=False)
        for nm in self.only_names:
            src = st.base.parts[nm]
            q = copy.copy(src)
            q.name = nm
            q.mats = [
                white if m.alpha > 0.05 else Material("__watch_mask_a__", (1.0, 1.0, 1.0), "flat", alpha=m.alpha, emit=1.0, ink=0.0, shadow=False)
                for m in src.mats
            ]
            self.parts[nm] = q
            self.R.add(q, st.rig.i)
        self.base.parts = self.parts

    def mask(self, st, P, f, view, proj, size, weights, outline_mm):
        import cv2
        self.R.pose(self.base, P.D, P.P, f, P.root[f], weights)
        sky0 = dict(st.sky, clouds=0.0, stars=0.0, haze=0.0, sun_power=0.0, top="#000000", horizon="#000000", sun_color="#000000")
        look0 = dict(st.look, preset="toon", bloom=0.0, vignette=0.0, bounce=0.0, contact=0.0, outline_mm=0.0, sky="paint")
        m_img = self.R.frame(view, proj, sky0, look0, size, ss=1, head=st.point(P, f, "head_center"), focus=P.A["body"][f], vignette=0.0)
        m = m_img.max(2) > 0
        if outline_mm > 0 and m.any():
            px_per_m = proj[1, 1] * size[1] * 0.5
            d = max(0.1, float(np.linalg.norm(P.A["face"][f] - (-view[:3, :3].T @ view[:3, 3]))))
            pad = max(2, min(16, int(math.ceil(outline_mm * 1e-3 * px_per_m / d)) + 1))
            k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (pad * 2 + 1, pad * 2 + 1))
            m = cv2.dilate(m.astype(np.uint8), k) > 0
        return m


# ------------------------------------------------------------------ 描画
def _frame_weights(st, P, f, eye):
    from . import film
    from .shade import nose
    base_w = film.frame_of(P.w, f)
    D, Q = P.D[:, f:f + 1], P.P[:, f:f + 1]
    e = np.asarray(eye, float)[None]
    w_in = {k: np.atleast_1d(v[f]) if np.ndim(v) else v for k, v in P.w.items()}
    gain = float(st.look.get("angle_fix", 0.0 if st.look.get("preset") == "real" else 1.0))
    w = film.correct([type("_C", (), {"eye": e})()], st.rig, D, Q, P.root[f:f + 1], w_in, gain=gain, marks=st.marks)
    w[nose.HIDE] = nose.hide(film.angles(st.rig, D, Q, P.root[f:f + 1], e, st.marks)[0], part=st.base.parts.get("鼻の印"))
    return base_w | {k: float(np.ravel(v)[0]) for k, v in w.items()}


def _render_model(st, P, f, yaw, pitch, fov, size, follow, look_preset, only_names, mask_r):
    eye, target, up, view, proj = compute_camera(st, P, f, yaw, pitch, fov, size, follow=follow)
    weights = _frame_weights(st, P, f, eye)
    look = dict(st.look, preset=look_preset)
    sky = st.sky
    if only_names:
        only_set = set(only_names)
        for nm in st.base.parts:
            st.R.show(nm, nm in only_set)
        if st.world:
            for p in st.world.parts:
                st.R.show(p.name, False)
        sky = dict(st.sky, clouds=0.0, stars=0.0, haze=0.0, top="#000000", horizon="#000000")
        look = dict(look, bloom=0.0, vignette=0.0, bounce=0.0, contact=0.0, sky="paint")
    else:
        for nm in st.base.parts:
            st.R.show(nm, True)
        if st.world:
            for p in st.world.parts:
                st.R.show(p.name, True)
    st.R.pose(st.base, P.D, P.P, f, P.root[f], weights)
    img = st.R.frame(
        view, proj, sky, look, size,
        head=st.point(P, f, "head_center"),
        focus=P.A["body"][f],
        time=f / P.fps,
        lamps=st.world.lights if (st.world and not only_names) else (),
        dim=getattr(st, "dim", (1, 1, 1)),
        world_dim=st.world.tint if (st.world and not only_names) else (1, 1, 1),
        ground=st.ground if not only_names else None,
        vignette=0.0 if only_names else 0.12,
    )
    if only_names and mask_r is not None:
        m = mask_r.mask(st, P, f, view, proj, size, weights, float(look.get("outline_mm", 0.0)))
        img = img.copy()
        img[~m] = 0
    return img, dict(eye=eye, target=target, up=up, view=view, proj=proj)


def _draw_header(canvas, x0, y_top, w, text):
    from PIL import Image, ImageDraw
    bar = Image.new("RGB", (w, HEADER_H), HEADER_BG)
    d = ImageDraw.Draw(bar)
    try:
        fn = video.font(14)
    except RuntimeError:
        fn = None
    d.text((8, HEADER_H // 2), text, font=fn, fill=HEADER_FG, anchor="lm")
    canvas[y_top:y_top + HEADER_H, x0:x0 + w] = np.asarray(bar)


# ------------------------------------------------------------------ 事前検証
def _prevalidate_parts(folder, spec, only_names):
    """Stage（Renderer・world・move）より前に全部品名一覧を取得して --only を検証する。"""
    from . import person
    base = person.build(spec["character"], folder)[0]
    person.unlit(base)
    available = list(base.parts.keys())
    if only_names is None:
        return available
    avail_set = set(available)
    missing = [n for n in only_names if n not in avail_set]
    if missing:
        raise ValueError(
            f"存在しない部品名が指定されました: {', '.join(missing)}。"
            f"使える部品: {', '.join(available)}"
        )
    return available


def _build_times(duration, fps, at=None, every=None):
    max_frame = max(0, int(round(duration * fps)) - 1)
    max_t = max_frame / fps
    if at is not None and every is not None:
        raise ValueError("--at と --every は同時に指定できません")
    if at is not None:
        times = _parse_floats(at, "--at")
        bad = [t for t in times if t < -1e-9 or t > duration + 1e-6]
        if bad:
            raise ValueError(
                f"カットの長さ（0〜{duration:.3f}秒）を超えた時刻が指定されました: {bad}"
            )
        return [max(0.0, min(float(t), max_t)) if t <= duration + 1e-6 else float(t) for t in times]
    if every is not None:
        step = float(every)
        if not math.isfinite(step) or step <= 0:
            raise ValueError(f"--every は正の秒数が必要です: {every!r}")
        if step > duration + 1e-9:
            raise ValueError(f"--every ({step}秒) がカット長 ({duration:.3f}秒) を超えています")
        n = int(math.floor(duration / step + 1e-9)) + 1
        return [min(i * step, max_t) for i in range(n) if i * step <= duration + 1e-9]
    return [float(u * max_t) for u in (0.0, 0.25, 0.5, 0.75, 1.0)] if max_frame > 0 else [0.0]


# ------------------------------------------------------------------ 本体 API
def watch(
    project,
    shot=None,
    ref=None,
    at=None,
    every=None,
    yaw=None,
    pitch=None,
    follow=None,
    only=None,
    ref_box=None,
    offset=0.0,
    speed=1.0,
    look="toon",
    size=None,
    fov=None,
    fps=None,
    movie=False,
    out=None,
    movie_out=None,
    base=None,
):
    """動き・表情のコマを見本と並べて画像（および任意で動画）とカメラJSONを出力する。"""
    # ---- 1. 組み立て前検証（順序厳守） ----
    if look not in LOOK_CHOICES:
        raise ValueError(f"--look は {', '.join(LOOK_CHOICES)} から選んでください: {look!r}")
    if follow in (None, "", "none"):
        follow = None
    elif follow != "head":
        raise ValueError(f"--follow は head または none のみ対応しています: {follow!r}")

    offset = float(offset)
    speed = float(speed)
    if not math.isfinite(offset):
        raise ValueError(f"--offset が有限ではありません: {offset!r}")
    if not math.isfinite(speed) or speed <= 0:
        raise ValueError(f"--speed は正の有限値が必要です: {speed!r}")

    yaws = _parse_floats(yaw, "--yaw") if yaw is not None else [0.0]
    pitches_raw = _parse_floats(pitch, "--pitch") if pitch is not None else [0.0]
    if len(pitches_raw) == 1:
        pitches = pitches_raw * len(yaws)
    elif len(pitches_raw) == len(yaws):
        pitches = pitches_raw
    else:
        raise ValueError(f"--pitch の数 ({len(pitches_raw)}) は 1 または --yaw の数 ({len(yaws)}) にしてください")

    panel_w, panel_h = _parse_size(size, default=(480, 480))
    fov = float(fov) if fov is not None else (26.0 if follow == "head" else 28.0)
    if not math.isfinite(fov) or not (1.0 <= fov <= 120.0):
        raise ValueError(f"--fov は 1〜120 度で指定してください: {fov!r}")

    manual_ref_box = _parse_box(ref_box)
    only_names = _parse_names(only)

    folder, spec = _load_project(project, base_override=base)
    shot_idx, shot_spec, shot_name = _resolve_shot(spec, shot)
    fps = int(fps or (spec.get("movie") or {}).get("fps") or 24)
    if fps <= 0:
        raise ValueError(f"--fps は正の整数が必要です: {fps!r}")
    duration = float(shot_spec.get("seconds", 2.5))
    if duration <= 0:
        raise ValueError(f"カット {shot_name!r} の秒数が不正です: {duration}")

    times = _build_times(duration, fps, at=at, every=every)
    frames = [min(max(0, int(round(t * fps))), max(0, int(round(duration * fps)) - 1)) for t in times]

    ref_meta = None
    ref_indices = None
    if ref is not None:
        ref_meta = probe_video(ref)
        # 1フレーム実際に読めるか確認（破損動画の組み立て前拒否）
        _ = read_ref_frames(ref_meta, [0])
        ref_times = [t * speed + offset for t in times]
        ref_indices = [int(round(rt * ref_meta["fps"])) for rt in ref_times]
        if not movie:
            bad = [
                (round(t, 4), round(rt, 4), idx)
                for t, rt, idx in zip(times, ref_times, ref_indices)
                if idx < 0 or idx >= ref_meta["n_frames"]
            ]
            if bad:
                raise ValueError(
                    f"見本動画の長さ（0〜{ref_meta['duration']:.3f}秒 / 0〜{ref_meta['n_frames'] - 1}コマ）を超えた時刻が指定されました: {bad}"
                )
        elif at is not None or every is not None:
            bad = [
                (round(t, 4), round(rt, 4), idx)
                for t, rt, idx in zip(times, ref_times, ref_indices)
                if idx < 0 or idx >= ref_meta["n_frames"]
            ]
            if bad:
                raise ValueError(
                    f"見本動画の長さ（0〜{ref_meta['duration']:.3f}秒 / 0〜{ref_meta['n_frames'] - 1}コマ）を超えた時刻が指定されました: {bad}"
                )

    # 部品名一覧の検証は Stage() より前に実施
    available_parts = None
    if only_names is not None:
        available_parts = _prevalidate_parts(folder, spec, only_names)

    # 出力パス決定
    if out is None:
        out_img = folder / "watch" / f"{_safe_name(shot_name)}.png"
    else:
        out_img = Path(out)
    out_img = out_img.resolve()
    out_json = out_img.with_suffix(".json")
    out_mp4 = Path(movie_out).resolve() if movie_out else out_img.with_suffix(".mp4")

    # ---- 2. Stage 組立・モーション解決 ----
    from . import stage
    st = stage.Stage(spec, folder, world=False)
    out_img.parent.mkdir(parents=True, exist_ok=True)
    P = st.plan([shot_spec], fps, (panel_w, panel_h))
    if available_parts is None:
        available_parts = list(st.base.parts.keys())

    mask_r = _OnlyMaskRenderer(st, only_names) if only_names else None
    warnings = []

    # ---- 3. 静止画グリッド描画 + カメラ記録 JSON ----
    cols = len(times)
    ref_row = 1 if ref_meta is not None else 0
    rows = ref_row + len(yaws)
    W = GAP + cols * (panel_w + GAP)
    H = GAP + rows * (HEADER_H + panel_h + GAP)
    canvas = np.empty((H, W, 3), dtype=np.uint8)
    canvas[:] = BG_COLOR

    ref_frames_map = {}
    ref_face_boxes = {}
    ref_face_source = "none"
    if ref_meta is not None:
        valid_idxs = [i for i in ref_indices if 0 <= i < ref_meta["n_frames"]]
        ref_frames_map = read_ref_frames(ref_meta, valid_idxs)
        if manual_ref_box is not None:
            ref_face_source = "manual"
            for idx in valid_idxs:
                ref_face_boxes[idx] = manual_ref_box
        else:
            ref_face_source = "auto"
            for idx in valid_idxs:
                box = detect_face_box(ref_frames_map[idx])
                ref_face_boxes[idx] = box
            if all(v is None for v in ref_face_boxes.values()):
                ref_face_source = "none"
                warnings.append("見本から顔を自動検出できませんでした。全体表示にしています（--ref-box x,y,w,h で手動指定できます）")

    panels_json = []
    # まずモデル各パネルを描画し、見本パネルの顔サイズ合わせに使う先頭行の顔位置も取る
    model_face_by_col = {}
    for yi, (yv, pv) in enumerate(zip(yaws, pitches)):
        row = ref_row + yi
        for ci, (t, f) in enumerate(zip(times, frames)):
            x0 = GAP + ci * (panel_w + GAP)
            y_top = GAP + row * (HEADER_H + panel_h + GAP)
            y0 = y_top + HEADER_H
            img, cam = _render_model(st, P, f, yv, pv, fov, (panel_w, panel_h), follow, look, only_names, mask_r)
            canvas[y0:y0 + panel_h, x0:x0 + panel_w] = img
            lbl = f"t={t:.2f}s f={f} y={yv:g}° p={pv:g}°" + (" [head]" if follow == "head" else "")
            _draw_header(canvas, x0, y_top, panel_w, lbl)
            if ci not in model_face_by_col:
                model_face_by_col[ci] = _model_face_rect(st, P, f, cam["view"], cam["proj"], (panel_w, panel_h))
            panels_json.append({
                "row": int(row),
                "col": int(ci),
                "kind": "model",
                "t": float(t),
                "frame": int(f),
                "yaw": float(yv),
                "pitch": float(pv),
                "fov": float(fov),
                "rect": [int(x0), int(y0), int(x0 + panel_w), int(y0 + panel_h)],
                "eye": [float(v) for v in cam["eye"]],
                "target": [float(v) for v in cam["target"]],
                "up": [float(v) for v in cam["up"]],
                "view": [[float(v) for v in r] for r in cam["view"]],
                "proj": [[float(v) for v in r] for r in cam["proj"]],
                "follow": follow,
                "only": list(only_names) if only_names else None,
                "look": look,
            })

    if ref_meta is not None:
        for ci, (t, idx) in enumerate(zip(times, ref_indices)):
            x0 = GAP + ci * (panel_w + GAP)
            y_top = GAP
            y0 = y_top + HEADER_H
            rt = float(t * speed + offset)
            raw_ref = ref_frames_map.get(idx)
            if raw_ref is not None:
                fitted = fit_ref_frame(raw_ref, (panel_w, panel_h), ref_face_boxes.get(idx), model_face_by_col.get(ci))
                lbl = f"見本 t={rt:.2f}s f={idx}"
            else:
                fitted = np.empty((panel_h, panel_w, 3), dtype=np.uint8)
                fitted[:] = BG_COLOR
                lbl = f"見本 範囲外 t={rt:.2f}s"
            canvas[y0:y0 + panel_h, x0:x0 + panel_w] = fitted
            _draw_header(canvas, x0, y_top, panel_w, lbl)
            panels_json.append({
                "row": 0,
                "col": int(ci),
                "kind": "ref",
                "t": rt,
                "frame": int(idx),
                "yaw": None,
                "pitch": None,
                "fov": None,
                "rect": [int(x0), int(y0), int(x0 + panel_w), int(y0 + panel_h)],
                "eye": None,
                "target": None,
                "up": None,
                "view": None,
                "proj": None,
                "follow": None,
                "only": None,
                "look": None,
            })

    panels_json.sort(key=lambda p: (p["row"], p["col"]))
    save(out_img, canvas)

    camera_record = {
        "version": SCHEMA_VERSION,
        "project": str(folder),
        "shot": shot_name,
        "fps": int(fps),
        "image": str(out_img),
        "size": [int(W), int(H)],
        "panels": panels_json,
    }
    out_json.write_text(json.dumps(camera_record, ensure_ascii=False, indent=2), "utf8")

    # ---- 4. 動画出力（--movie） ----
    movie_info = None
    if movie:
        n_total = P.F
        stream = _RefStream(ref_meta) if ref_meta is not None else None
        mv_ref_box = manual_ref_box
        if stream is not None and mv_ref_box is None:
            first_ref = stream.get(max(0, min(ref_meta["n_frames"] - 1, int(round(offset * ref_meta["fps"])))))
            if first_ref is not None:
                mv_ref_box = detect_face_box(first_ref)
        yv0, pv0 = yaws[0], pitches[0]

        def gen_frames():
            try:
                for f in range(n_total):
                    t = f / fps
                    m_img, cam = _render_model(st, P, f, yv0, pv0, fov, (panel_w, panel_h), follow, look, only_names, mask_r)
                    if stream is not None:
                        rt = t * speed + offset
                        r_idx = int(round(rt * ref_meta["fps"]))
                        r_raw = stream.get(r_idx)
                        if r_raw is not None:
                            mf = _model_face_rect(st, P, f, cam["view"], cam["proj"], (panel_w, panel_h))
                            r_panel = fit_ref_frame(r_raw, (panel_w, panel_h), mv_ref_box, mf)
                            r_lbl = f"見本 t={rt:.2f}s f={r_idx}"
                        else:
                            r_panel = np.empty((panel_h, panel_w, 3), dtype=np.uint8)
                            r_panel[:] = BG_COLOR
                            r_lbl = f"見本 範囲外 t={rt:.2f}s"
                        fr_w = panel_w * 2 + GAP
                        fr_h = HEADER_H + panel_h
                        fr_img = np.empty((fr_h, fr_w, 3), dtype=np.uint8)
                        fr_img[:] = BG_COLOR
                        fr_img[HEADER_H:, :panel_w] = r_panel
                        fr_img[HEADER_H:, panel_w + GAP:] = m_img
                        _draw_header(fr_img, 0, 0, panel_w, r_lbl)
                        _draw_header(fr_img, panel_w + GAP, 0, panel_w, f"モデル t={t:.2f}s f={f}")
                        yield fr_img
                    else:
                        fr_h = HEADER_H + panel_h
                        fr_img = np.empty((fr_h, panel_w, 3), dtype=np.uint8)
                        fr_img[:] = BG_COLOR
                        fr_img[HEADER_H:, :] = m_img
                        _draw_header(fr_img, 0, 0, panel_w, f"モデル t={t:.2f}s f={f}")
                        yield fr_img
            finally:
                if stream is not None:
                    stream.close()

        movie_info = video.write(out_mp4, gen_frames(), fps)

    return {
        "image": str(out_img),
        "camera_json": str(out_json),
        "movie": movie_info["path"] if movie_info else None,
        "movie_info": movie_info,
        "project": str(folder),
        "shot": shot_name,
        "shot_index": shot_idx,
        "fps": int(fps),
        "size": [int(W), int(H)],
        "panel_size": [int(panel_w), int(panel_h)],
        "times": [float(t) for t in times],
        "frames": [int(f) for f in frames],
        "ref": ref_meta,
        "ref_frames": [int(i) for i in ref_indices] if ref_indices is not None else None,
        "ref_face_source": ref_face_source if ref_meta is not None else None,
        "ref_face_boxes": {str(k): v for k, v in ref_face_boxes.items()} if ref_meta is not None else None,
        "offset": float(offset),
        "speed": float(speed),
        "follow": follow,
        "only": list(only_names) if only_names else None,
        "look": look,
        "available_parts": available_parts,
        "warnings": warnings,
        "cameras": [
            {k: p[k] for k in ("row", "col", "kind", "t", "frame", "yaw", "pitch", "fov", "eye", "target", "up")}
            for p in panels_json
        ],
    }


# ------------------------------------------------------------------ CLI 接続
def register(parser):
    """argparse サブパーサに watch の全引数を登録する（halo/cli.py 2行接続用）。"""
    parser.add_argument("--shot", help="movie.shots のカット名または番号（省略時は先頭）")
    parser.add_argument("--ref", help="見本動画（mp4 など）")
    parser.add_argument("--ref-box", dest="ref_box", help="見本の顔範囲を手動指定（x,y,w,h 画素）")
    parser.add_argument("--at", help="並べる時刻（秒・カンマ区切り、例 0,1.2,2.6）")
    parser.add_argument("--every", type=float, help="並べる時刻の間隔（秒、例 0.1）")
    parser.add_argument("--yaw", help="カメラの水平角度（度・カンマ区切り、例 0,-42,65）")
    parser.add_argument("--pitch", help="カメラの垂直角度（度・単一またはカンマ区切り）")
    parser.add_argument("--fov", type=float, help="縦画角（度）")
    parser.add_argument("--fps", type=int, help="フレームレート（省略時は movie.fps または 24）")
    parser.add_argument("--follow", choices=("head", "none"), help="head で頭の骨に追従するカメラ")
    parser.add_argument("--only", help="描く部品名をカンマ区切りで指定（指定外画素=0）")
    parser.add_argument("--offset", type=float, default=0.0, help="見本時刻のずれ（秒）")
    parser.add_argument("--speed", type=float, default=1.0, help="見本時刻の速度倍率")
    parser.add_argument("--look", default="toon", choices=LOOK_CHOICES, help="描画モード")
    parser.add_argument("--size", help="1パネルの大きさ（幅,高さ、例 480,480）")
    parser.add_argument("--movie", action="store_true", help="見本とモデルを左右に並べた mp4 を出力")
    parser.add_argument("--out", help="出力画像のパス（カメラJSONは同じ拡張子 .json）")
    parser.add_argument("--movie-out", dest="movie_out", help="--movie の出力 mp4 パス")
    parser.add_argument("--base", help="素体名を一時的に差し替える（検証用）")
    return parser


def cmd_watch(args):
    """halo/cli.py から直接呼べるサブコマンド本体。"""
    return watch(
        project=args.project,
        shot=getattr(args, "shot", None),
        ref=getattr(args, "ref", None),
        at=getattr(args, "at", None),
        every=getattr(args, "every", None),
        yaw=getattr(args, "yaw", None),
        pitch=getattr(args, "pitch", None),
        follow=getattr(args, "follow", None),
        only=getattr(args, "only", None),
        ref_box=getattr(args, "ref_box", None),
        offset=getattr(args, "offset", 0.0),
        speed=getattr(args, "speed", 1.0),
        look=getattr(args, "look", "toon"),
        size=getattr(args, "size", None),
        fov=getattr(args, "fov", None),
        fps=getattr(args, "fps", None),
        movie=bool(getattr(args, "movie", False)),
        out=getattr(args, "out", None),
        movie_out=getattr(args, "movie_out", None),
        base=getattr(args, "base", None),
    )


def main(argv=None):
    for s in (sys.stdout, sys.stderr):
        try:
            s.reconfigure(encoding="utf8")
        except Exception:
            pass
    p = argparse.ArgumentParser(prog="python -m halo.watch", description="動き・表情のコマを見本の動画と並べて見る（D25）")
    p.add_argument("project", help="プロジェクトフォルダまたは project.json")
    register(p)
    args = p.parse_args(argv)
    try:
        r = cmd_watch(args)
    except (ValueError, KeyError, OSError, RuntimeError, SpecError) as e:
        print(json.dumps(dict(ok=False, executed=False, checked=False, scope="watch", error=str(e)), ensure_ascii=False, indent=1))
        return 1
    out = dict(ok=True, executed=True, checked=False, scope="watch") | r
    print(json.dumps(out, ensure_ascii=False, indent=1, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
