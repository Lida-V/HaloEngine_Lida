# Copyright (c) 2026 Lida
"""同じRGBAを静止画、アトラス、動画へ渡す。ゲーム側で再生する範囲を明記。"""
import json
from pathlib import Path
import numpy as np
from PIL import Image
from .sim import Simulation
from .draw import render, over


def save(path, data, new=False):
    with path.open("x" if new else "w", encoding="utf8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2, allow_nan=False)
        f.write("\n")


def metadata(d):
    n, c, fps, s = (d[k] for k in ("frames", "columns", "fps", "size"))
    return dict(format="halo.flipbook/1", image="atlas.png", source="design.json",
                alpha="straight", color="sRGB", order="top-left row-major", pivot=[.5, .5],
                frames=n, columns=c, rows=n//c, fps=fps, seconds=n/fps, tile=s,
                unity=dict(mode="Grid", tiles=[c,n//c], animation="Whole Sheet",
                           timeMode="FPS", fps=fps, startFrame=0, lifetime=n/fps, sizeM=d["height"]),
                niagara=dict(subImageSize=[c,n//c], startFrame=0, endFrame=n-1,
                              lifetime=n/fps, spriteSizeCm=[100*d["height"]]*2),
                rects=[[i%c*s, i//c*s, s, s] for i in range(n)])


def instructions(m):
    c, r, n, fps = (m[k] for k in ("columns", "rows", "frames", "fps"))
    return f"""# VFX フリップブック

atlas.png を sRGB、入力画像のα、Clamp、ミップマップなし、原寸・非圧縮で読み込む。
左上から右へ {c} 列×{r} 行、0〜{n-1}、毎秒 {fps} コマ。中心ピボット、寿命 {n/fps:.7g} 秒。
ストレートαなので黒で割る処理は不要。透明・非ライティングの材質で確認する。
発生数1、速度0、繰り返しなし、板の縦横比1、白の頂点色で確認する。
設定表 flipbook.json は人や変換処理向け。両製品のプロジェクトファイルには読み込まない。

## Unity Particle System
Renderer は Billboard。対応するパイプラインの透明 Unlit 材質に atlas.png を指定。
Texture Sheet Animation を有効にし、Grid、Tiles X={c} Y={r}、Whole Sheet、
Time Mode FPS、FPS={fps}、Start Frame=0。元の大きさの目安は {m['unity']['sizeM']} m。
[Unity マニュアル](https://docs.unity3d.com/6000.0/Documentation/Manual/PartSysTexSheetAnimModule.html)

## Unreal Engine Niagara
Sprite Renderer の Sub Image Size は X={c} Y={r}。Particle Update に Sub UV Animation を追加。
寿命全体で Start Frame=0、End Frame={n-1} を1回。フレーム間の補間はオフ。
Translucent / Unlit 材質で ParticleSubUV の RGB → Emissive Color、A → Opacity。
一辺 {m['niagara']['spriteSizeCm'][0]:.7g} cm が目安。
[Epic Games ガイド](https://dev.epicgames.com/documentation/en-us/unreal-engine/niagara-flipbook-baker-quick-start-guide-in-unreal-engine)
"""


def bake(d, out, movie=False, sequence=False, progress=None):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    sim = Simulation(d)
    m = metadata(d)
    s, fps = d["size"], d["fps"]
    sheet = Image.new("RGBA", (m["columns"]*s, m["rows"]*s))
    if sequence:
        (out/"frames").mkdir(exist_ok=True)
    edge, area = [], []
    for i, (x, y, _, _) in enumerate(m["rects"]):
        frame = render(sim, i/fps)
        tile = Image.fromarray(frame)
        sheet.paste(tile, (x,y))
        alpha = frame[..., 3]
        if max(alpha[[0,-1]].max(), alpha[:,[0,-1]].max()) > 8:
            edge.append(i)
        area.append(int(alpha.sum()))
        if sequence:
            tile.save(out/"frames"/f"{i:04d}.png")
        if progress:
            progress(i+1)
    if not max(area):
        raise ValueError("全コマが透明です。カメラ、開始時刻、レイヤーを確認してください")
    sheet.save(out/"atlas.png")
    with Image.open(out/"atlas.png") as check:
        if check.mode != "RGBA" or sheet.tobytes() != check.tobytes():
            raise ValueError("アトラス再読込でRGBAが変わりました")
    save(out/"design.json", d)
    save(out/"flipbook.json", m)
    (out/"IMPORT.md").write_text(instructions(m), encoding="utf8")
    peak = int(np.argmax(area))
    def preview(i):
        x, y, _, _ = m["rects"][i]
        a = np.asarray(sheet.crop((x, y, x+s, y+s)))
        return over(np.array([10, 14, 30], np.float32), a)
    Image.fromarray(preview(peak)).save(out/"peak.png")
    if movie:
        from ..film.video import write
        def frames():
            for i in range(m["frames"]):
                yield np.pad(preview(i), ((0,s%2),(0,s%2),(0,0)), mode="edge")
        write(out/"preview.mp4", frames(), fps)
    from .refract import notes
    missing = notes(d)
    if missing:
        with (out/"IMPORT.md").open("a",encoding="utf8") as f:
            f.write("\n## シートに入っていない物\n"+"".join(f"- {x}\n" for x in missing))
    report = dict(warnings=missing, out=str(out), frames=m["frames"], atlas=list(sheet.size), peak=peak,
                  rgba_exact=True, edge_frames=edge, alpha_sum=area,
                  floor_contacts=sum(c.hits for c in sim.clouds.values()), external_tested=False)
    save(out/"report.json", report)
    return report
