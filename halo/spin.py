# Copyright (c) 2026 Lida
"""人物を一周回して見る：動画（mp4）と、細かい角度の一覧（png）を作る。決まった数方向の静止図では、向きの間にある潰れ・段・板のような角に気づけない。形を直したら、報告の前に必ずこれを見る。
    python -m halo notes projects/lida --spin             立ち姿と T字を、上半身の寄りで一周
    python -m halo notes projects/lida --spin 立ち 腕を上 --at 0.45 --wide 0.5"""
from pathlib import Path
import numpy as np


def run(scene, folder, poses=(), at=None, wide=.62, step=15, fps=24, seconds=6., look="clay", hidden=("髪", "羽と飾り"), out=None, size=(720, 720), on=None):
    """→ dict(動画, 一覧)。at は体の高さの割合（0=足、1=頭の先）、wide は写す高さ m。on は中心にする骨（Hand.L など。姿勢ごとに付いて行く）"""
    import subprocess
    from PIL import Image, ImageDraw
    from . import notes as N
    from .film.video import ffmpeg, font
    s = scene; poses = list(poses) or [q for q in ("立ち", "T字") if q in s.poses]; bad = [q for q in poses if q not in s.poses]
    if bad: raise ValueError(f"--spin: 知らない姿勢 {'・'.join(bad)}（使えるのは {'・'.join(s.poses)}）")
    f = Path(folder) / "parts"; f.mkdir(parents=True, exist_ok=True); out = Path(out) if out else f / "回して見る.mp4"; W, H = size; n = int(fps * seconds); tall = float(s.base.landmarks["chin"][2]) * s.scale; z = tall * .92 if at is None else at * tall * 1.18; dist = wide / (2 * np.tan(np.radians(N.FOV / 2))); ft = font(22); cells = []; v0 = s.view(); per = max(1, round(step / (360 / n)))
    p = subprocess.Popen([ffmpeg(), "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", str(fps), "-i", "-", "-c:v", "libx264", "-crf", "17", "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(out)], stdin=subprocess.PIPE)
    for pose in poses:
        mid = [0., 0., z]
        if on:
            i = s.base.rig.i[on]; mid = (s.root[:3, :3] @ np.asarray(s.poses[pose][1])[i].reshape(-1, 3)[0] + s.root[:3, 3]).tolist()
        views = [dict(v0, yaw=(k * 360 / n + 180) % 360 - 180, pitch=4., dist=dist, target=mid,
                      pose=pose, face="なし", look=look, hidden=list(hidden), aspect=W / H) for k in range(n)]
        for k, image in enumerate(s.draw_views(views, size)):
            im = Image.fromarray(np.ascontiguousarray(image[..., :3]))
            ImageDraw.Draw(im).text((14, 10), f"{pose}  {views[k]['yaw']:.0f}度", font=ft, fill=(150, 30, 30))
            p.stdin.write(im.tobytes())
            if k % per == 0: cells.append(np.asarray(im.resize((W * 2 // 5, H * 2 // 5), Image.LANCZOS)))
    p.stdin.close()
    if p.wait(): raise RuntimeError("動画を書き出せませんでした")
    s.go(v0); c = 8; cells += [np.full_like(cells[0], 170)] * (-len(cells) % c); png = out.with_suffix(".png"); Image.fromarray(np.concatenate([np.concatenate(cells[i:i + c], 1) for i in range(0, len(cells), c)])).save(png); return dict(動画=str(out), 一覧=str(png), 姿勢=poses, 秒=round(len(poses) * n / fps, 1))
