# Copyright (c) 2026-2027 Lida
"""Film Studio 非破壊カット編集・合成の統合デスク（CLI・Python API・GUIタブ）。

既存 6 モジュール（preview_cut / cut_join / cut_edit / cut_speed / cut_titles / cut_inset）と
cut_audio をひとつのセッション API・CLI (`halo cut`)・Film Studio 第5タブに統合する。
元動画および元カットフォルダは一切書き換えず、常に新しい出力先フォルダへ書き出す。
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import threading
from typing import Any

from ..core import projects as _projects
from ..core.geom import ROOT
from . import cut_edit, cut_inset, cut_join, cut_speed, cut_titles, preview_cut


def _t(ja: str, en: str, zh: str | None = None, **fmt: Any) -> str:
    try:
        from .. import i18n
        return i18n.t(ja, en=en, zh=zh, **fmt)
    except Exception:
        return ja.format(**fmt) if fmt else ja


def _guard_dest(dest: Path) -> Path:
    p = Path(dest)
    if not p.is_absolute():
        p = p.resolve()
    try:
        _projects.guard_new_project_path(p, root=ROOT)
    except ValueError:
        # テストや明示作業フォルダが一時領域/外部領域なら通常通り許可。
        # リリース版でエンジン配下に書こうとした場合のみ再送出する。
        if _projects.is_release_mode(ROOT) and _projects.is_inside_engine(p, ROOT):
            raise
    return p


class CutEditSession:
    """純 Python の非破壊カット編集セッション（Tk 非依存）。"""

    def __init__(self, workspace: str | Path | None = None):
        self.workspace = Path(workspace).resolve() if workspace else None

    def _resolve_dest(self, dest_dir: str | Path) -> Path:
        p = Path(dest_dir)
        if not p.is_absolute() and self.workspace is not None:
            p = self.workspace / p
        return _guard_dest(p)

    def _resolve_src(self, path: str | Path) -> Path:
        p = Path(path)
        if not p.is_absolute() and self.workspace is not None:
            cand = self.workspace / p
            if cand.exists():
                return cand
        return p

    def extract_cut(
        self,
        video_path: str | Path,
        dest_dir: str | Path,
        *,
        start: float = 0.0,
        fps: int = 24,
        count: int = 24,
        width: int = 640,
        style: str = "none",
        strength: float = 0.0,
        seed: int = 7,
        audio: bool = True,
    ) -> dict[str, Any]:
        """動画ファイルから fframes 形式のカットフォルダを切り出す。無音動画は自動フォールバック。"""
        src = self._resolve_src(video_path)
        dest = self._resolve_dest(dest_dir)
        if style == "none":
            eff_style = "film"
            eff_strength = 0.0
        else:
            eff_style = style
            eff_strength = float(strength)
        dest.parent.mkdir(parents=True, exist_ok=True)
        audio_fallback = False
        try:
            res = preview_cut.preview(
                src,
                dest,
                style=eff_style,
                start=float(start),
                fps=int(fps),
                count=int(count),
                width=int(width),
                strength=eff_strength,
                seed=int(seed),
                rust=True,
                audio=bool(audio),
            )
        except (ValueError, RuntimeError, subprocess.CalledProcessError) as exc:
            if not audio:
                raise
            # 音声トラックが無い・無音取得に失敗した場合は無音カットで再試行する。
            msg = str(exc).lower()
            if not any(k in msg for k in ("audio", "音声", "stream", "track", "map", "0:a", "pcm", "aac", "ffmpeg")):
                raise
            if dest.exists() or dest.is_symlink():
                raise
            audio_fallback = True
            res = preview_cut.preview(
                src,
                dest,
                style=eff_style,
                start=float(start),
                fps=int(fps),
                count=int(count),
                width=int(width),
                strength=eff_strength,
                seed=int(seed),
                rust=True,
                audio=False,
            )
        out = dict(res, cut_dir=str(dest), requested_style=style, audio_fallback=audio_fallback)
        return out

    def edit_cuts(self, rows: list[dict[str, Any]], base_dir: str | Path, dest_dir: str | Path) -> dict[str, Any]:
        """トリム・並替え・クロスフェード・音量調整を非破壊で適用する。"""
        if not isinstance(rows, list) or not rows:
            raise ValueError(_t(
                "編集するカット行を 1 件以上指定してください",
                "Specify at least one edit row",
                "请至少指定 1 条剪辑片段",
            ))
        base = self._resolve_src(base_dir).resolve()
        if not base.is_dir():
            raise FileNotFoundError(_t(
                f"作業フォルダがありません: {base}",
                f"Base directory not found: {base}",
                f"工作目录不存在: {base}",
            ))
        dest = self._resolve_dest(dest_dir)
        dest.parent.mkdir(parents=True, exist_ok=True)
        plan_path = None
        try:
            with tempfile.NamedTemporaryFile(
                "w", encoding="utf-8", dir=base, prefix=".halo_edit_plan_", suffix=".json", delete=False
            ) as tmp:
                json.dump({"cuts": rows}, tmp, ensure_ascii=False, indent=2)
                plan_path = Path(tmp.name)
            cut_edit.check(plan_path)
            res = cut_edit.edit(plan_path, dest)
        finally:
            if plan_path is not None:
                plan_path.unlink(missing_ok=True)
        return dict(res, cut_dir=str(dest))

    def join_cuts(
        self,
        cut_dirs: list[str | Path],
        dest_dir: str | Path,
        *,
        overlap: int = 0,
        dissolve_seed: int | None = None,
    ) -> dict[str, Any]:
        """2〜12 本の fframes カットを順に連結する。"""
        resolved = [self._resolve_src(p) for p in cut_dirs]
        dest = self._resolve_dest(dest_dir)
        dest.parent.mkdir(parents=True, exist_ok=True)
        res = cut_join.join(resolved, dest, overlap=int(overlap), dissolve_seed=dissolve_seed)
        return dict(res, cut_dir=str(dest))

    def retime_cut(
        self,
        source_dir: str | Path,
        segments: list[dict[str, Any]],
        dest_dir: str | Path,
    ) -> dict[str, Any]:
        """速度変更・逆再生・静止ホールドを非破壊で適用する。"""
        if not isinstance(segments, list) or not segments:
            raise ValueError(_t(
                "速度変更区間を 1 件以上指定してください",
                "Specify at least one retime segment",
                "请至少指定 1 个变速片段",
            ))
        src = self._resolve_src(source_dir)
        dest = self._resolve_dest(dest_dir)
        dest.parent.mkdir(parents=True, exist_ok=True)
        plan_path = None
        try:
            with tempfile.NamedTemporaryFile(
                "w", encoding="utf-8", dir=dest.parent, prefix=".halo_speed_plan_", suffix=".json", delete=False
            ) as tmp:
                json.dump({"segments": segments}, tmp, ensure_ascii=False, indent=2)
                plan_path = Path(tmp.name)
            res = cut_speed.retime(src, plan_path, dest)
        finally:
            if plan_path is not None:
                plan_path.unlink(missing_ok=True)
        return dict(res, cut_dir=str(dest))

    def burn_titles(
        self,
        source_dir: str | Path,
        srt_path_or_text: str | Path,
        dest_dir: str | Path,
        *,
        size: int = 28,
        position: str = "bottom",
        fade: int = 0,
    ) -> dict[str, Any]:
        """UTF-8 SRT ファイルパスまたは生の SRT テキストをカットへ焼き込む。"""
        src = self._resolve_src(source_dir)
        dest = self._resolve_dest(dest_dir)
        dest.parent.mkdir(parents=True, exist_ok=True)
        temp_srt = None
        try:
            is_file = False
            if isinstance(srt_path_or_text, Path):
                srt_path = srt_path_or_text
                is_file = True
            else:
                text = str(srt_path_or_text)
                if "\n" not in text and "-->" not in text:
                    cand = self._resolve_src(text)
                    if cand.is_file():
                        srt_path = cand
                        is_file = True
                if not is_file:
                    with tempfile.NamedTemporaryFile(
                        "w", encoding="utf-8", dir=dest.parent, prefix=".halo_titles_", suffix=".srt", delete=False
                    ) as tmp:
                        tmp.write(text)
                        srt_path = Path(tmp.name)
                        temp_srt = srt_path
            res = cut_titles.burn(src, srt_path, dest, size=int(size), position=position, fade=int(fade))
        finally:
            if temp_srt is not None:
                temp_srt.unlink(missing_ok=True)
        return dict(res, cut_dir=str(dest))

    def inset_cut(
        self,
        base_dir: str | Path,
        overlay_dir: str | Path,
        dest_dir: str | Path,
        *,
        x: int = 16,
        y: int = 16,
        width: int = 240,
        start: int = 0,
        opacity: float = 1.0,
        gain: float = 1.0,
    ) -> dict[str, Any]:
        """別のカットを小窓（PiP）として非破壊で合成する。"""
        base = self._resolve_src(base_dir)
        over = self._resolve_src(overlay_dir)
        dest = self._resolve_dest(dest_dir)
        dest.parent.mkdir(parents=True, exist_ok=True)
        res = cut_inset.inset(
            base,
            over,
            dest,
            x=int(x),
            y=int(y),
            width=int(width),
            start=int(start),
            opacity=float(opacity),
            gain=float(gain),
        )
        return dict(res, cut_dir=str(dest))

    def export_mp4(self, cut_dir: str | Path, out_mp4: str | Path) -> dict[str, Any]:
        """カットフォルダ内の preview.mp4 を指定先 MP4 へ安全にコピー書き出しする。"""
        src_dir = self._resolve_src(cut_dir)
        if src_dir.is_symlink() or not src_dir.is_dir():
            raise FileNotFoundError(_t(
                f"カットフォルダが見つかりません: {src_dir}",
                f"Cut directory not found: {src_dir}",
                f"片段目录不存在: {src_dir}",
            ))
        meta = src_dir / "cut.json"
        mp4 = src_dir / "preview.mp4"
        if meta.is_symlink() or not meta.is_file():
            raise FileNotFoundError(_t(
                f"cut.json がありません: {meta}",
                f"cut.json not found: {meta}",
                f"未找到 cut.json: {meta}",
            ))
        if mp4.is_symlink() or not mp4.is_file():
            raise FileNotFoundError(_t(
                f"preview.mp4 がありません: {mp4}",
                f"preview.mp4 not found: {mp4}",
                f"未找到 preview.mp4: {mp4}",
            ))
        out = Path(out_mp4)
        if not out.is_absolute() and self.workspace is not None:
            out = self.workspace / out
        if os.path.lexists(out) and out.is_symlink():
            raise ValueError(_t(
                f"シンボリックリンク先へは書き出せません: {out}",
                f"Refusing to overwrite symlink: {out}",
                f"拒绝覆盖符号链接: {out}",
            ))
        if out.resolve() == mp4.resolve():
            raise ValueError(_t(
                "出力 MP4 は元の preview.mp4 と別のパスを指定してください",
                "Output MP4 must differ from source preview.mp4",
                "输出 MP4 路径不能与源 preview.mp4 相同",
            ))
        out.parent.mkdir(parents=True, exist_ok=True)
        tmp_out = None
        try:
            with tempfile.NamedTemporaryFile(dir=out.parent, prefix=".halo_export_", suffix=".mp4", delete=False) as tmp:
                tmp_out = Path(tmp.name)
            shutil.copyfile(mp4, tmp_out)
            os.replace(tmp_out, out)
            tmp_out = None
        finally:
            if tmp_out is not None:
                tmp_out.unlink(missing_ok=True)
        info = self.inspect_cut(src_dir)
        return dict(
            ok=True,
            out=str(out.resolve()),
            bytes=out.stat().st_size,
            frames=info["frames"],
            fps=info["fps"],
            size=info["size"],
            audio=info["audio"],
        )

    def inspect_cut(self, cut_dir: str | Path) -> dict[str, Any]:
        """cut.json を読んでカットの概要を返す。"""
        d = self._resolve_src(cut_dir)
        meta = d / "cut.json"
        if meta.is_symlink() or not meta.is_file():
            raise FileNotFoundError(_t(
                f"cut.json がありません: {meta}",
                f"cut.json not found: {meta}",
                f"未找到 cut.json: {meta}",
            ))
        data = json.loads(meta.read_text("utf-8-sig"))
        media_dir = d / "media"
        mp4 = d / data.get("path", "preview.mp4")
        return dict(
            cut_dir=str(d.resolve()),
            frames=int(data["frames"]),
            fps=int(data["fps"]),
            size=list(data["size"]),
            audio=bool(data.get("audio", False)),
            fframes=bool(data.get("fframes", False)),
            media_dir=str(media_dir.resolve()) if media_dir.is_dir() else None,
            preview_mp4=str(mp4.resolve()) if mp4.is_file() else None,
            raw=data,
        )


# ---------------------------------------------------------------------------
# CLI (`python -m halo cut ...` / `python -m halo.film.cut_desk ...`)
# ---------------------------------------------------------------------------


def _load_json_arg(raw: str) -> Any:
    p = Path(raw)
    if p.is_file():
        return json.loads(p.read_text("utf-8-sig"))
    return json.loads(raw)


def register_cli(parser: argparse.ArgumentParser) -> None:
    sub = parser.add_subparsers(dest="cut_op", required=True)

    p_ext = sub.add_parser("extract", help=_t("動画から fframes カットを抽出", "Extract an fframes cut from video", "从视频提取 fframes 片段"))
    p_ext.add_argument("source", type=Path)
    p_ext.add_argument("dest", type=Path)
    p_ext.add_argument("--start", type=float, default=0.0)
    p_ext.add_argument("--fps", type=int, default=24)
    p_ext.add_argument("--count", type=int, default=24)
    p_ext.add_argument("--width", type=int, default=640)
    p_ext.add_argument("--style", choices=("none", "vhs", "crt", "film"), default="none")
    p_ext.add_argument("--strength", type=float, default=0.0)
    p_ext.add_argument("--seed", type=int, default=7)
    p_ext.add_argument("--no-audio", dest="audio", action="store_false", default=True)

    p_edit = sub.add_parser("edit", help=_t("カットをトリム・並替え・フェード連結", "Trim, reorder, and crossfade cuts", "裁剪、重排与叠化拼接片段"))
    p_edit.add_argument("base_dir", type=Path)
    p_edit.add_argument("plan", help=_t("編集 JSON ファイルまたは JSON 文字列（cuts 配列またはリスト）", "Edit plan JSON file or inline JSON (list or {\"cuts\": [...]})", "剪辑 JSON 文件或内联 JSON"))
    p_edit.add_argument("dest", type=Path)

    p_join = sub.add_parser("join", help=_t("2〜12 本のカットを連結", "Join 2-12 cuts sequentially", "顺序拼接 2-12 个片段"))
    p_join.add_argument("dest", type=Path)
    p_join.add_argument("cuts", type=Path, nargs="+")
    p_join.add_argument("--overlap", type=int, default=0)
    p_join.add_argument("--dissolve-seed", type=int, default=None)

    p_spd = sub.add_parser("speed", help=_t("速度変更・逆再生・静止ホールド", "Retime, reverse, or freeze-hold a cut", "片段变速、倒放与定格"))
    p_spd.add_argument("source", type=Path)
    p_spd.add_argument("segments", help=_t("区間 JSON ファイルまたは JSON 文字列", "Segments JSON file or inline JSON", "分段 JSON 文件或内联 JSON"))
    p_spd.add_argument("dest", type=Path)

    p_ttl = sub.add_parser("titles", help=_t("UTF-8 SRT 字幕を焼き込み", "Burn UTF-8 SRT subtitles into a cut", "将 UTF-8 SRT 字幕烧录进片段"))
    p_ttl.add_argument("source", type=Path)
    p_ttl.add_argument("srt", help=_t("SRT ファイルパスまたは生テキスト", "SRT file path or raw text", "SRT 文件路径或文本"))
    p_ttl.add_argument("dest", type=Path)
    p_ttl.add_argument("--size", type=int, default=28)
    p_ttl.add_argument("--position", choices=("top", "bottom"), default="bottom")
    p_ttl.add_argument("--fade", type=int, default=0)

    p_ins = sub.add_parser("inset", help=_t("小窓（PiP）カットを合成", "Composite a picture-in-picture inset cut", "合成画中画（PiP）片段"))
    p_ins.add_argument("base", type=Path)
    p_ins.add_argument("overlay", type=Path)
    p_ins.add_argument("dest", type=Path)
    p_ins.add_argument("--x", type=int, default=16)
    p_ins.add_argument("--y", type=int, default=16)
    p_ins.add_argument("--width", type=int, default=240)
    p_ins.add_argument("--start", type=int, default=0)
    p_ins.add_argument("--opacity", type=float, default=1.0)
    p_ins.add_argument("--gain", type=float, default=1.0)

    p_mp4 = sub.add_parser("mp4", help=_t("カットを MP4 ファイルへ書き出し", "Export cut preview.mp4 to destination", "导出片段为 MP4 文件"))
    p_mp4.add_argument("cut_dir", type=Path)
    p_mp4.add_argument("out_mp4", type=Path)

    p_info = sub.add_parser("info", help=_t("cut.json の情報を表示", "Inspect cut.json metadata", "查看 cut.json 信息"))
    p_info.add_argument("cut_dir", type=Path)


def run_cli(args: argparse.Namespace) -> dict[str, Any]:
    sess = CutEditSession()
    op = args.cut_op
    if op == "extract":
        return sess.extract_cut(
            args.source, args.dest,
            start=args.start, fps=args.fps, count=args.count, width=args.width,
            style=args.style, strength=args.strength, seed=args.seed, audio=args.audio,
        )
    if op == "edit":
        raw = _load_json_arg(args.plan)
        rows = raw["cuts"] if isinstance(raw, dict) and "cuts" in raw else raw
        return sess.edit_cuts(rows, args.base_dir, args.dest)
    if op == "join":
        return sess.join_cuts(args.cuts, args.dest, overlap=args.overlap, dissolve_seed=args.dissolve_seed)
    if op == "speed":
        raw = _load_json_arg(args.segments)
        segs = raw["segments"] if isinstance(raw, dict) and "segments" in raw else raw
        return sess.retime_cut(args.source, segs, args.dest)
    if op == "titles":
        return sess.burn_titles(args.source, args.srt, args.dest, size=args.size, position=args.position, fade=args.fade)
    if op == "inset":
        return sess.inset_cut(
            args.base, args.overlay, args.dest,
            x=args.x, y=args.y, width=args.width, start=args.start, opacity=args.opacity, gain=args.gain,
        )
    if op == "mp4":
        return sess.export_mp4(args.cut_dir, args.out_mp4)
    if op == "info":
        return sess.inspect_cut(args.cut_dir)
    raise ValueError(f"Unknown cut subcommand: {op}")


def main(argv: list[str] | None = None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(
        prog="halo cut",
        description=_t(
            "非破壊カット編集・連結・速度変更・SRT字幕・PiP合成",
            "Non-destructive cut editing, join, retime, SRT subtitles & PiP inset",
            "非破坏片段剪辑、拼接、变速、SRT 字幕与画中画合成",
        ),
    )
    register_cli(ap)
    args = ap.parse_args(argv)
    try:
        res = run_cli(args)
        payload = {"ok": True, **res} if isinstance(res, dict) else {"ok": True, "result": res}
        print(json.dumps(payload, ensure_ascii=False, indent=2))
        return 0
    except (OSError, ValueError, RuntimeError, subprocess.CalledProcessError) as exc:
        print(json.dumps(dict(ok=False, error=str(exc)), ensure_ascii=False), file=sys.stderr)
        return 1


# ---------------------------------------------------------------------------
# GUI Tab Builder for Film Studio (Celestial Obsidian, trilingual EN/JA/ZH)
# ---------------------------------------------------------------------------


def build_cut_editor_tab(desk, notebook):
    """Film Studio 第5タブ「カット編集・合成」を構築して返す。"""
    tk, ttk, T = desk.tk, desk.ttk, desk.T
    HaloButton = desk.HaloButton

    outer = tk.Frame(notebook, bg=T.SURFACE)
    canvas = tk.Canvas(outer, bg=T.SURFACE, highlightthickness=0, bd=0)
    sb = ttk.Scrollbar(outer, orient="vertical", command=canvas.yview)
    inner = tk.Frame(canvas, bg=T.SURFACE, padx=10, pady=8)
    inner_id = canvas.create_window((0, 0), window=inner, anchor="nw")
    canvas.configure(yscrollcommand=sb.set)
    sb.pack(side="right", fill="y")
    canvas.pack(side="left", fill="both", expand=True)

    inner.bind("<Configure>", lambda _e: canvas.configure(scrollregion=canvas.bbox("all")))
    canvas.bind("<Configure>", lambda e: canvas.itemconfigure(inner_id, width=e.width))

    state = {"rows": [], "last_cut": None}
    v_ws = tk.StringVar(value=str(ROOT / "work" / "cut_desk"))
    v_video = tk.StringVar(value="")
    v_cut_name = tk.StringVar(value="cut_a")
    v_start_s = tk.StringVar(value="0.0")
    v_fps = tk.StringVar(value="24")
    v_count = tk.StringVar(value="24")
    v_width = tk.StringVar(value="640")
    v_style = tk.StringVar(value="none")
    v_strength = tk.StringVar(value="0.0")
    v_audio = tk.BooleanVar(value=True)

    v_edit_src = tk.StringVar(value="cut_a")
    v_edit_start = tk.StringVar(value="0")
    v_edit_stop = tk.StringVar(value="24")
    v_edit_ov = tk.StringVar(value="0")
    v_edit_gain = tk.StringVar(value="1.0")
    v_edit_out = tk.StringVar(value="edited")

    v_spd_src = tk.StringVar(value="cut_a")
    v_spd_start = tk.StringVar(value="0")
    v_spd_stop = tk.StringVar(value="24")
    v_spd_frames = tk.StringVar(value="36")
    v_spd_rev = tk.BooleanVar(value=False)
    v_spd_hold = tk.BooleanVar(value=False)
    v_spd_out = tk.StringVar(value="retimed")

    v_ttl_src = tk.StringVar(value="cut_a")
    v_ttl_srt = tk.StringVar(value="")
    v_ttl_size = tk.StringVar(value="28")
    v_ttl_pos = tk.StringVar(value="bottom")
    v_ttl_fade = tk.StringVar(value="0")
    v_ttl_out = tk.StringVar(value="titled")

    v_ins_base = tk.StringVar(value="cut_a")
    v_ins_over = tk.StringVar(value="cut_b")
    v_ins_x = tk.StringVar(value="16")
    v_ins_y = tk.StringVar(value="16")
    v_ins_w = tk.StringVar(value="240")
    v_ins_start = tk.StringVar(value="0")
    v_ins_op = tk.StringVar(value="1.0")
    v_ins_gain = tk.StringVar(value="1.0")
    v_ins_out = tk.StringVar(value="inset")

    v_info = tk.StringVar(value=_t(
        "出力カットはここに表示されます",
        "Active cut summary appears here",
        "当前片段摘要将显示在此处",
    ))

    def _sec(title):
        f = tk.Frame(inner, bg=T.VOID, padx=8, pady=6, highlightthickness=1, highlightbackground=T.BORDER)
        f.pack(fill="x", pady=(0, 6))
        tk.Label(f, text=f"◆ {title}", bg=T.VOID, fg=T.HALO, font=T.ui_font(9, "bold"), anchor="w").pack(fill="x", pady=(0, 4))
        return f

    def _line(parent):
        r = tk.Frame(parent, bg=T.VOID)
        r.pack(fill="x", pady=2)
        return r

    def _lbl(parent, txt, w=None):
        kw = {"width": w} if w else {}
        tk.Label(parent, text=txt, bg=T.VOID, fg=T.INK_DIM, font=T.ui_font(8), anchor="w", **kw).pack(side="left", padx=(0, 4))

    def _run_bg(label, fn):
        desk.status_var.set(_t(f"{label} 実行中…", f"Running {label}…", f"正在执行 {label}…"))

        def worker():
            try:
                res = fn()
                cut_dir = res.get("cut_dir")
                def _ok():
                    if cut_dir:
                        state["last_cut"] = cut_dir
                    summary = json.dumps({k: v for k, v in res.items() if k != "raw"}, ensure_ascii=False)[:180]
                    v_info.set(summary)
                    desk._log(f"[cut] {label}: {summary}")
                    desk.status_var.set(_t(f"{label} 完了", f"{label} done", f"{label} 完成"))
                desk.root.after(0, _ok)
            except Exception as exc:
                def _err(e=exc):
                    v_info.set(f"ERR: {e}")
                    desk._log(f"[cut error] {label}: {e}")
                    desk.status_var.set(_t(f"{label} エラー: {e}", f"{label} error: {e}", f"{label} 错误: {e}"))
                desk.root.after(0, _err)

        threading.Thread(target=worker, daemon=True).start()

    def _sess():
        return CutEditSession(v_ws.get().strip() or (ROOT / "work" / "cut_desk"))

    # Section 1: Workspace & Extract
    s1 = _sec(_t("1. 作業フォルダ・動画からカット抽出", "1. Workspace & Extract Cut", "1. 工作目录与从视频提取片段"))
    r1 = _line(s1)
    _lbl(r1, _t("作業先", "Dir"), 6)
    ttk.Entry(r1, textvariable=v_ws, width=30).pack(side="left", fill="x", expand=True, padx=(0, 4))
    HaloButton(
        r1, text=_t("参照", "Browse", "浏览"), parent_bg=T.VOID, padx=7, pady=1,
        command=lambda: (d := desk.filedialog.askdirectory(parent=desk.root)) and v_ws.set(d),
    ).pack(side="left")
    r2 = _line(s1)
    _lbl(r2, _t("元動画", "Video"), 6)
    ttk.Entry(r2, textvariable=v_video, width=24).pack(side="left", fill="x", expand=True, padx=(0, 4))
    HaloButton(
        r2, text=_t("選択", "Pick", "选择"), parent_bg=T.VOID, padx=7, pady=1,
        command=lambda: (p := desk.filedialog.askopenfilename(
            parent=desk.root, filetypes=[("Video", "*.mp4 *.mov *.m4v *.mkv *.webm *.avi"), ("All", "*.*")]
        )) and v_video.set(p),
    ).pack(side="left")
    r3 = _line(s1)
    for lbl_t, var, w in (
        (_t("出力名", "Out", "输出"), v_cut_name, 8),
        (_t("開始秒", "Start", "开始"), v_start_s, 5),
        ("FPS", v_fps, 4),
        (_t("コマ", "Cnt", "帧"), v_count, 4),
        (_t("幅", "W", "宽"), v_width, 5),
    ):
        _lbl(r3, lbl_t)
        ttk.Entry(r3, textvariable=var, width=w).pack(side="left", padx=(0, 5))
    r4 = _line(s1)
    _lbl(r4, _t("効果", "Style", "风格"))
    ttk.Combobox(r4, textvariable=v_style, values=("none", "vhs", "crt", "film"), state="readonly", width=6).pack(side="left", padx=(0, 5))
    _lbl(r4, _t("強さ", "Str", "强度"))
    ttk.Entry(r4, textvariable=v_strength, width=4).pack(side="left", padx=(0, 5))
    ttk.Checkbutton(r4, text=_t("音声", "Audio", "音频"), variable=v_audio).pack(side="left", padx=(0, 6))
    HaloButton(
        r4, text=_t("抽出", "Extract", "提取"), variant="primary", parent_bg=T.VOID, padx=9, pady=1,
        command=lambda: _run_bg("extract", lambda: _sess().extract_cut(
            v_video.get().strip(), v_cut_name.get().strip(),
            start=float(v_start_s.get()), fps=int(v_fps.get()), count=int(v_count.get()),
            width=int(v_width.get()), style=v_style.get(), strength=float(v_strength.get()), audio=v_audio.get(),
        )),
    ).pack(side="right")
    HaloButton(
        r4, text=_t("確認", "Info", "查看"), parent_bg=T.VOID, padx=7, pady=1,
        command=lambda: _run_bg("info", lambda: _sess().inspect_cut(state["last_cut"] or v_cut_name.get().strip())),
    ).pack(side="right", padx=(0, 4))

    # Section 2: Edit / Join List
    s2 = _sec(_t("2. カット編集・連結", "2. Edit & Join Cuts", "2. 片段裁剪与拼接"))
    lb_row = _line(s2)
    edit_list = desk.T.styled_listbox(lb_row, height=3, width=44)
    edit_list.pack(side="left", fill="x", expand=True)

    def _refresh_rows():
        edit_list.delete(0, "end")
        for i, row in enumerate(state["rows"], 1):
            edit_list.insert("end", f"{i:02d}. {row['source']} [{row.get('start', 0)}..{row.get('stop', '')}] ov={row.get('overlap', 0)} gain={row.get('gain', 1)}")

    def _add_row():
        try:
            row = dict(
                source=v_edit_src.get().strip(),
                start=int(v_edit_start.get()),
                stop=int(v_edit_stop.get()),
                overlap=int(v_edit_ov.get()),
                gain=float(v_edit_gain.get()),
            )
            state["rows"].append(row)
            _refresh_rows()
        except ValueError as exc:
            v_info.set(str(exc))

    def _move_row(delta):
        sel = edit_list.curselection()
        if not sel:
            return
        i = sel[0]
        j = i + delta
        if 0 <= j < len(state["rows"]):
            state["rows"].insert(j, state["rows"].pop(i))
            _refresh_rows()
            edit_list.selection_set(j)

    def _del_row():
        sel = edit_list.curselection()
        if sel:
            state["rows"].pop(sel[0])
            _refresh_rows()

    re1 = _line(s2)
    for lbl_t, var, w in (
        ("src", v_edit_src, 8),
        ("in", v_edit_start, 4),
        ("out", v_edit_stop, 4),
        ("ov", v_edit_ov, 3),
        ("gain", v_edit_gain, 4),
    ):
        _lbl(re1, lbl_t)
        ttk.Entry(re1, textvariable=var, width=w).pack(side="left", padx=(0, 4))
    HaloButton(re1, text="＋", parent_bg=T.VOID, padx=6, pady=1, command=_add_row).pack(side="left", padx=2)
    HaloButton(re1, text="↑", parent_bg=T.VOID, padx=5, pady=1, command=lambda: _move_row(-1)).pack(side="left", padx=1)
    HaloButton(re1, text="↓", parent_bg=T.VOID, padx=5, pady=1, command=lambda: _move_row(1)).pack(side="left", padx=1)
    HaloButton(re1, text="×", parent_bg=T.VOID, padx=5, pady=1, command=_del_row).pack(side="left", padx=1)
    re2 = _line(s2)
    _lbl(re2, _t("出力名", "Out", "输出"))
    ttk.Entry(re2, textvariable=v_edit_out, width=10).pack(side="left", padx=(0, 6))
    HaloButton(
        re2, text=_t("編集実行", "Run Edit", "执行剪辑"), variant="primary", parent_bg=T.VOID, padx=8, pady=1,
        command=lambda: _run_bg("edit", lambda: _sess().edit_cuts(list(state["rows"]), v_ws.get().strip(), v_edit_out.get().strip())),
    ).pack(side="left", padx=(0, 4))
    HaloButton(
        re2, text=_t("そのまま連結", "Join Cuts", "顺序拼接"), variant="crystal", parent_bg=T.VOID, padx=8, pady=1,
        command=lambda: _run_bg("join", lambda: _sess().join_cuts(
            [r["source"] for r in state["rows"]], v_edit_out.get().strip(),
            overlap=int(v_edit_ov.get()),
        )),
    ).pack(side="left")

    # Section 3: Speed / Reverse / Hold
    s3 = _sec(_t("3. 速度変更・逆再生・静止", "3. Speed, Reverse & Hold", "3. 变速、倒放与定格"))
    rs = _line(s3)
    for lbl_t, var, w in (
        ("src", v_spd_src, 7),
        ("in", v_spd_start, 3),
        ("out", v_spd_stop, 3),
        ("len", v_spd_frames, 3),
        (_t("先", "to", "输出"), v_spd_out, 7),
    ):
        _lbl(rs, lbl_t)
        ttk.Entry(rs, textvariable=var, width=w).pack(side="left", padx=(0, 4))
    rs2 = _line(s3)
    ttk.Checkbutton(rs2, text=_t("逆再生", "Reverse", "倒放"), variable=v_spd_rev).pack(side="left", padx=(0, 6))
    ttk.Checkbutton(rs2, text=_t("静止", "Hold", "定格"), variable=v_spd_hold).pack(side="left", padx=(0, 6))
    HaloButton(
        rs2, text=_t("リタイム実行", "Run Retime", "执行变速"), variant="primary", parent_bg=T.VOID, padx=8, pady=1,
        command=lambda: _run_bg("speed", lambda: _sess().retime_cut(
            v_spd_src.get().strip(),
            [dict(
                start=int(v_spd_start.get()), stop=int(v_spd_stop.get()), frames=int(v_spd_frames.get()),
                reverse=bool(v_spd_rev.get()), hold=bool(v_spd_hold.get()),
            )],
            v_spd_out.get().strip(),
        )),
    ).pack(side="right")

    # Section 4: SRT Subtitles
    s4 = _sec(_t("4. SRT 字幕焼き込み", "4. Burn SRT Subtitles", "4. 烧录 SRT 字幕"))
    rt1 = _line(s4)
    _lbl(rt1, "src")
    ttk.Entry(rt1, textvariable=v_ttl_src, width=8).pack(side="left", padx=(0, 4))
    _lbl(rt1, "SRT")
    ttk.Entry(rt1, textvariable=v_ttl_srt, width=18).pack(side="left", fill="x", expand=True, padx=(0, 4))
    HaloButton(
        rt1, text=_t("参照", "Pick", "浏览"), parent_bg=T.VOID, padx=7, pady=1,
        command=lambda: (p := desk.filedialog.askopenfilename(parent=desk.root, filetypes=[("SRT", "*.srt"), ("All", "*.*")])) and v_ttl_srt.set(p),
    ).pack(side="left")
    rt2 = _line(s4)
    _lbl(rt2, _t("サイズ", "Size", "字号"))
    ttk.Entry(rt2, textvariable=v_ttl_size, width=4).pack(side="left", padx=(0, 4))
    _lbl(rt2, _t("位置", "Pos", "位置"))
    ttk.Combobox(rt2, textvariable=v_ttl_pos, values=("bottom", "top"), state="readonly", width=7).pack(side="left", padx=(0, 4))
    _lbl(rt2, _t("フェード", "Fade", "淡入"))
    ttk.Entry(rt2, textvariable=v_ttl_fade, width=3).pack(side="left", padx=(0, 4))
    _lbl(rt2, _t("先", "to", "输出"))
    ttk.Entry(rt2, textvariable=v_ttl_out, width=7).pack(side="left", padx=(0, 4))
    HaloButton(
        rt2, text=_t("焼込", "Burn", "烧录"), variant="primary", parent_bg=T.VOID, padx=8, pady=1,
        command=lambda: _run_bg("titles", lambda: _sess().burn_titles(
            v_ttl_src.get().strip(), v_ttl_srt.get().strip(), v_ttl_out.get().strip(),
            size=int(v_ttl_size.get()), position=v_ttl_pos.get(), fade=int(v_ttl_fade.get()),
        )),
    ).pack(side="right")

    # Section 5: PiP Inset
    s5 = _sec(_t("5. 小窓（PiP）合成", "5. PiP Inset Overlay", "5. 画中画（PiP）叠加"))
    ri1 = _line(s5)
    for lbl_t, var, w in (("base", v_ins_base, 7), ("over", v_ins_over, 7), ("out", v_ins_out, 7)):
        _lbl(ri1, lbl_t)
        ttk.Entry(ri1, textvariable=var, width=w).pack(side="left", padx=(0, 4))
    ri2 = _line(s5)
    for lbl_t, var, w in (("x", v_ins_x, 4), ("y", v_ins_y, 4), ("w", v_ins_w, 4), ("t", v_ins_start, 3), ("op", v_ins_op, 4), ("g", v_ins_gain, 4)):
        _lbl(ri2, lbl_t)
        ttk.Entry(ri2, textvariable=var, width=w).pack(side="left", padx=(0, 3))
    HaloButton(
        ri2, text=_t("合成", "Inset", "叠加"), variant="primary", parent_bg=T.VOID, padx=8, pady=1,
        command=lambda: _run_bg("inset", lambda: _sess().inset_cut(
            v_ins_base.get().strip(), v_ins_over.get().strip(), v_ins_out.get().strip(),
            x=int(v_ins_x.get()), y=int(v_ins_y.get()), width=int(v_ins_w.get()),
            start=int(v_ins_start.get()), opacity=float(v_ins_op.get()), gain=float(v_ins_gain.get()),
        )),
    ).pack(side="right")

    # Section 6: Preview & Export MP4
    s6 = _sec(_t("6. プレビュー読込・MP4 書き出し", "6. Preview & Export MP4", "6. 预览载入与导出 MP4"))
    r6 = _line(s6)

    def _preview_last():
        target = state["last_cut"]
        if not target:
            v_info.set(_t("まだ出力カットがありません", "No output cut yet", "尚无输出片段"))
            return
        try:
            from PIL import Image
            info = _sess().inspect_cut(target)
            media = Path(info["media_dir"]) if info["media_dir"] else None
            first = media / "halo_0000.png" if media else None
            if first and first.is_file():
                im = Image.open(first).convert("RGB").resize(tuple(desk.preview_size))
                desk._set_live_frame(desk.playhead, im)
                v_info.set(f"Preview: {first.name} ({info['frames']}f @ {info['fps']}fps)")
            else:
                v_info.set(_t("halo_0000.png がありません", "halo_0000.png not found", "未找到 halo_0000.png"))
        except Exception as exc:
            v_info.set(str(exc))

    def _export_last():
        target = state["last_cut"]
        if not target:
            v_info.set(_t("書き出すカットがありません", "No output cut to export", "没有可导出的片段"))
            return
        dst = desk.filedialog.asksaveasfilename(
            parent=desk.root, defaultextension=".mp4", initialfile="edited.mp4",
            filetypes=[("MP4", "*.mp4")],
        )
        if dst:
            _run_bg("export_mp4", lambda: _sess().export_mp4(target, dst))

    HaloButton(r6, text=_t("左画面へ読込", "Load Preview", "载入预览"), variant="crystal", parent_bg=T.VOID, padx=9, pady=2, command=_preview_last).pack(side="left", padx=(0, 6))
    HaloButton(r6, text=_t("MP4 書き出し", "Export MP4", "导出 MP4"), variant="primary", parent_bg=T.VOID, padx=10, pady=2, command=_export_last).pack(side="left")
    tk.Label(s6, textvariable=v_info, bg=T.VOID, fg=T.CRYSTAL_BRIGHT, font=T.mono_font(8), anchor="w", justify="left", wraplength=540).pack(fill="x", pady=(4, 0))

    outer.cut_state = state
    return outer


if __name__ == "__main__":
    raise SystemExit(main())
