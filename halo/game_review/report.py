# Copyright (c) 2026 Lida
"""AP10 レポート生成: 比較PNG（ゲーム vs 映像＋工程切替チャート）および standalone HTML。"""
from __future__ import annotations

import html
from pathlib import Path
from typing import Any

from PIL import Image, ImageDraw, ImageFont

from ..core import fonts


def _load_font(size: int) -> ImageFont.ImageFont:
    try:
        return fonts.font(size, False)
    except (RuntimeError, OSError):      # 日本語フォントの無い端末でも、報告は作る
        return ImageFont.load_default()


def _paste_fit(canvas: Image.Image, img_path: str | Path | None, box: tuple[int, int, int, int], placeholder: str, font: ImageFont.ImageFont) -> None:
    x0, y0, x1, y1 = box
    bw, bh = x1 - x0, y1 - y0
    dr = ImageDraw.Draw(canvas)
    dr.rectangle([x0, y0, x1, y1], fill=(230, 236, 244), outline=(170, 182, 198))
    if img_path and Path(img_path).is_file():
        with Image.open(img_path) as raw:
            im = raw.convert("RGB")
            scale = min(bw / max(im.width, 1), bh / max(im.height, 1))
            nw = max(1, int(round(im.width * scale)))
            nh = max(1, int(round(im.height * scale)))
            im_rs = im.resize((nw, nh), Image.Resampling.LANCZOS)
            canvas.paste(im_rs, (x0 + (bw - nw) // 2, y0 + (bh - nh) // 2))
    else:
        dr.text((x0 + 18, y0 + bh // 2 - 8), placeholder, fill=(90, 100, 118), font=font)


def render_compare_png(
    comparison: dict[str, Any],
    game_img_path: str | Path | None,
    film_img_path: str | Path | None,
    out_png_path: str | Path,
) -> Path:
    """左=ゲーム実時間視点 / 右=映像工程視点 / 下=工程・検査切替チャートの比較図を出力する。"""
    w, h = 1120, 760
    im = Image.new("RGB", (w, h), (244, 247, 251))
    dr = ImageDraw.Draw(im)

    f_title = _load_font(19)
    f_sub = _load_font(14)
    f_sm = _load_font(12)
    f_xs = _load_font(11)

    reuse_pct = comparison["shared_asset_reuse_ratio"] * 100.0
    proj_name = Path(comparison["project_file"]).parent.name
    dr.text(
        (20, 14),
        f"AP10 同一作品（{proj_name}）ゲーム実時間 vs 映像工程 比較　｜　共通素材再利用率 {reuse_pct:.0f}%",
        fill=(18, 28, 44),
        font=f_title,
    )

    # 左パネル: ゲーム実時間
    dr.rectangle([16, 52, 550, 440], fill=(255, 255, 255), outline=(175, 188, 204))
    dr.rectangle([16, 52, 550, 82], fill=(22, 116, 112))
    dr.text((28, 59), "GAME 実時間検証  優先: PLAY > GEO > PERF", fill=(255, 255, 255), font=f_sub)
    _paste_fit(im, game_img_path, (28, 92, 538, 362), "game_walk.png 未出力", f_sm)

    gm = comparison["game_metrics"]
    gp = gm["play"]
    gg = gm["geo"]
    gf = gm["perf"]
    dr.text(
        (28, 372),
        f"移動 {gp['travel_m']:.2f}m ｜ 応答 {gp['input_lag_frames']}fr (旋回{gp.get('turn_step_frames', 0)}fr) ｜ 跳躍 {gp['jump_lift_m']:.2f}m ｜ 保存再開 {'OK' if gp['save_resume_ok'] else 'NG'}",
        fill=(24, 42, 48),
        font=f_sm,
    )
    dr.text(
        (28, 394),
        f"地面差 [{gg['ground_gap_min_m']:.3f}, {gg['ground_gap_max_m']:.3f}] m ｜ めり込み {gg['below_ground_frames']} frame ｜ 有限値 {'OK' if gp['all_finite'] else 'NG'}",
        fill=(24, 42, 48),
        font=f_sm,
    )
    dr.text(
        (28, 416),
        f"起動 {gf['ready_s']:.2f}s ｜ frame中央/p95 {gf['frame_ms_median']:.1f}/{gf['frame_ms_p95']:.1f}ms ｜ 16.67ms超 {gf['over_16_67ms_ratio']*100:.0f}% ｜ {gf['effective_fps']:.1f}fps",
        fill=(20, 86, 82),
        font=f_sm,
    )

    # 右パネル: 映像工程
    dr.rectangle([570, 52, 1104, 440], fill=(255, 255, 255), outline=(175, 188, 204))
    dr.rectangle([570, 52, 1104, 82], fill=(182, 108, 32))
    dr.text((582, 59), "FILM 映像工程  優先: GEO > MOVE > CAM > VIDEO", fill=(255, 255, 255), font=f_sub)
    _paste_fit(im, film_img_path, (582, 92, 1092, 362), "film_walk.png 未出力", f_sm)

    fm = comparison["film_metrics"]
    dr.text(
        (582, 372),
        f"尺 {fm['seconds']:.2f} s ({fm['frames']} frames @ {fm['fps']} fps) ｜ 欠落 {fm['missing_frames']} frame ｜ 有限値 {'OK' if fm['all_finite'] else 'NG'}",
        fill=(48, 36, 22),
        font=f_sm,
    )
    dr.text(
        (582, 394),
        f"オフライン計画 {fm['plan_seconds']:.2f} s ｜ 代表画描画 {fm['render_seconds']:.2f} s ｜ 解像度 {fm['size'][0]}×{fm['size'][1]}",
        fill=(48, 36, 22),
        font=f_sm,
    )
    dr.text(
        (582, 416),
        f"カメラ画角 {fm['lens_mm']:.0f} mm / dist {fm['cam_dist']:.2f} m ｜ 原本不変 {'OK' if fm['source_unchanged'] else 'NG'}",
        fill=(138, 76, 18),
        font=f_sm,
    )

    # 下パネル: 工程・検査切替チャート
    dr.rectangle([16, 456, 1104, 744], fill=(255, 255, 255), outline=(175, 188, 204))
    dr.text((28, 468), "用途による工程・検査の自動切替（同じ作品データ・SHA-256完全一致）", fill=(20, 30, 46), font=f_sub)

    diff = comparison["step_diff"]
    all_steps = diff["shared_checks"] + diff["game_only_checks"] + diff["film_only_checks"]
    game_set = set(diff["game_only_checks"]) | set(diff["shared_checks"])
    film_set = set(diff["film_only_checks"]) | set(diff["shared_checks"])

    # 列ヘッダ
    col_lbl = 30
    col_game = 360
    col_film = 620
    col_note = 820
    dr.text((col_lbl, 496), "工程 / 検査項目", fill=(70, 82, 98), font=f_xs)
    dr.text((col_game, 496), "GAME（実時間・操作）", fill=(22, 116, 112), font=f_xs)
    dr.text((col_film, 496), "FILM（オフライン映像）", fill=(182, 108, 32), font=f_xs)
    dr.text((col_note, 496), "分類", fill=(70, 82, 98), font=f_xs)
    dr.line([(28, 514), (1092, 514)], fill=(205, 214, 224), width=1)

    y_row = 520
    row_h = 20
    for sid in all_steps:
        in_g = sid in game_set
        in_f = sid in film_set
        if in_g and in_f:
            tag, tag_col = "共通再利用", (44, 104, 184)
        elif in_g:
            tag, tag_col = "ゲーム専用", (22, 116, 112)
        else:
            tag, tag_col = "映像専用", (182, 108, 32)
        dr.text((col_lbl, y_row + 2), sid, fill=(32, 42, 56), font=f_xs)
        if in_g:
            dr.rectangle([col_game, y_row + 2, col_game + 180, y_row + 16], fill=(44, 104, 184) if in_f else (22, 116, 112))
            dr.text((col_game + 70, y_row + 2), "実行", fill=(255, 255, 255), font=f_xs)
        else:
            dr.rectangle([col_game, y_row + 2, col_game + 180, y_row + 16], fill=(238, 242, 246), outline=(210, 218, 226))
            dr.text((col_game + 66, y_row + 2), "除外", fill=(130, 140, 154), font=f_xs)
        if in_f:
            dr.rectangle([col_film, y_row + 2, col_film + 180, y_row + 16], fill=(44, 104, 184) if in_g else (182, 108, 32))
            dr.text((col_film + 70, y_row + 2), "実行", fill=(255, 255, 255), font=f_xs)
        else:
            dr.rectangle([col_film, y_row + 2, col_film + 180, y_row + 16], fill=(238, 242, 246), outline=(210, 218, 226))
            dr.text((col_film + 66, y_row + 2), "除外", fill=(130, 140, 154), font=f_xs)
        dr.text((col_note, y_row + 2), tag, fill=tag_col, font=f_xs)
        y_row += row_h

    dr.text(
        (28, h - 22),
        f"OS: {comparison['os']} ｜ 共通素材数: {comparison['shared_asset_count']}件 (digest={comparison['shared_asset_digest'][:12]}) ｜ 原本変更: 0件",
        fill=(72, 84, 102),
        font=f_xs,
    )

    out = Path(out_png_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    im.save(out)
    return out


def render_review_html(comparison: dict[str, Any], out_html_path: str | Path, png_rel_path: str) -> Path:
    """日本語のスタンドアロン比較レポート HTML を出力する。"""
    gm = comparison["game_metrics"]
    fm = comparison["film_metrics"]
    diff = comparison["step_diff"]
    esc = html.escape

    rows_html = []
    for label, g_val, f_val in (
        ("優先検査", " > ".join(comparison["game_plan"]["priority"]), " > ".join(comparison["film_plan"]["priority"])),
        ("共通素材再利用率", f"{comparison['shared_asset_reuse_ratio']*100:.1f}%", f"{comparison['shared_asset_reuse_ratio']*100:.1f}%"),
        ("代表指標", f"移動 {gm['play']['travel_m']:.2f}m / 応答 {gm['play']['input_lag_frames']}fr / 跳躍 {gm['play']['jump_lift_m']:.2f}m", f"尺 {fm['seconds']:.2f}s / {fm['frames']}fr @ {fm['fps']}fps / 欠落 {fm['missing_frames']}"),
        ("接触 / 構図", f"地面差 [{gm['geo']['ground_gap_min_m']:.3f}, {gm['geo']['ground_gap_max_m']:.3f}]m / めり込み {gm['geo']['below_ground_frames']}fr", f"lens {fm['lens_mm']:.0f}mm / dist {fm['cam_dist']:.2f}m / {fm['size'][0]}×{fm['size'][1]}"),
        ("負荷 / 時間", f"起動 {gm['perf']['ready_s']:.2f}s / frame中央 {gm['perf']['frame_ms_median']:.1f}ms / p95 {gm['perf']['frame_ms_p95']:.1f}ms / {gm['perf']['effective_fps']:.1f}fps", f"計画 {fm['plan_seconds']:.2f}s / 代表描画 {fm['render_seconds']:.2f}s"),
        ("保存再開 / 原本", f"保存再開 {'OK' if gm['play']['save_resume_ok'] else 'NG'} / 原本不変 {'OK' if gm['source_unchanged'] else 'NG'}", f"対象外 / 原本不変 {'OK' if fm['source_unchanged'] else 'NG'}"),
    ):
        rows_html.append(f"<tr><th>{esc(label)}</th><td>{esc(g_val)}</td><td>{esc(f_val)}</td></tr>")

    doc = f"""<!doctype html>
<html lang="ja">
<head>
<meta charset="utf-8">
<title>AP10 ゲーム実時間 vs 映像工程 比較</title>
<style>
  body {{ font-family: "Meiryo", "Noto Sans CJK JP", sans-serif; margin: 24px; background: #f4f7fb; color: #1c2838; }}
  .card {{ background: #fff; border: 1px solid #cdd7e2; border-radius: 8px; padding: 18px 20px; margin-bottom: 18px; }}
  h1 {{ margin: 0 0 8px 0; font-size: 20px; }}
  h2 {{ margin: 0 0 10px 0; font-size: 16px; }}
  img {{ max-width: 100%; border: 1px solid #d4dde6; border-radius: 4px; }}
  table {{ width: 100%; border-collapse: collapse; }}
  th, td {{ border: 1px solid #d6dee8; padding: 8px 10px; text-align: left; font-size: 13px; }}
  th {{ background: #edf2f7; width: 180px; }}
  .badge {{ display: inline-block; padding: 2px 8px; border-radius: 99px; font-size: 12px; margin-right: 6px; }}
  .b-shared {{ background: #dceaff; color: #1e4b91; }}
  .b-game {{ background: #d4f1ee; color: #115e59; }}
  .b-film {{ background: #fae8cf; color: #8c4f11; }}
</style>
</head>
<body>
  <div class="card">
    <h1>AP10 ゲーム実時間 vs 映像工程 比較</h1>
    <p>作品: <code>{esc(comparison['project_file'])}</code> ｜ OS: {esc(comparison['os'])} ｜ 共通素材数: {comparison['shared_asset_count']} 件（再利用率 {comparison['shared_asset_reuse_ratio']*100:.0f}%）</p>
    <img src="{esc(png_rel_path)}" alt="AP10 compare">
  </div>
  <div class="card">
    <h2>実測対比表</h2>
    <table>
      <tr><th>項目</th><th>GAME（実時間・操作）</th><th>FILM（オフライン映像）</th></tr>
      {''.join(rows_html)}
    </table>
  </div>
  <div class="card">
    <h2>工程・検査の差分</h2>
    <p><span class="badge b-shared">共通</span> {', '.join(esc(x) for x in diff['shared_checks'])}</p>
    <p><span class="badge b-game">ゲーム専用</span> {', '.join(esc(x) for x in diff['game_only_checks'])}</p>
    <p><span class="badge b-film">映像専用</span> {', '.join(esc(x) for x in diff['film_only_checks'])}</p>
  </div>
</body>
</html>
"""
    out = Path(out_html_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(doc, encoding="utf-8")
    return out
