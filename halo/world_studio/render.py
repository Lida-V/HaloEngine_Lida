"""編集中の景色と、制作用の光線追跡を同じ静止画の視点から確認。"""
from copy import deepcopy
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace

import numpy as np

from .. import spec
from ..core.render import fov_of, orbit, perspective
from ..layout_window import View
from .model import CAMERA


class StudioView(View):
    def __init__(self, ed):
        super().__init__(ed)
        self.home()

    def home(self):
        shot = (self.ed.raw.get("stills") or [{}])[0]
        cam = CAMERA | shot.get("camera", {})
        target = cam["target"]
        self.target = np.array(target if isinstance(target, list) else CAMERA["target"], float)
        self.yaw, self.pitch, self.distance, self.lens = (cam[k] for k in ("yaw", "pitch", "distance", "lens"))

    def camera(self):
        return dict(op="camera", target=self.target.tolist(), distance=self.distance,
                    yaw=self.yaw, pitch=self.pitch, lens=self.lens)

    def matrices(self):
        eye, view = orbit(self.target, self.yaw, self.pitch, self.distance)
        return eye, view, perspective(fov_of(self.lens), self.size[0] / self.size[1])

    def reset(self):
        super().reset()
        if self.ed.lod:
            self.renderer.clear()
            for part in self.ed.lod.to_parts(include_props=False, lod_colors=True):
                self.renderer.add(part)
        elif self.ed.climate:
            self.ed.climate.apply_world(self.renderer, self.ed.world, 0)
            self.ed.climate.cover(self.renderer, self.ed.world, 0)


def size_of(size):
    if len(size) != 2 or not all(32 <= x <= 8192 for x in size):
        raise ValueError("画像サイズは各辺32〜8192です")
    return tuple(size)


def measure(ed, size, frames=30):
    """1枚暖機して、少しずつ旋回しながら画素の読み戻しまでを測る。"""
    if not 2 <= frames <= 600:
        raise ValueError("描画計測は2〜600枚で指定してください")
    size = size_of(size)
    view = StudioView(ed)
    view.draw(size)
    times = []
    for _ in range(frames):
        view.yaw += .25
        start = perf_counter()
        view.draw(size)
        times.append((perf_counter()-start)*1000)
    return dict(size=size, frames=frames, median_ms=round(float(np.median(times)), 3),
                p95_ms=round(float(np.percentile(times, 95)), 3),
                fps=round(1000/float(np.mean(times)), 2), lod=bool(ed.lod))


def preview(ed, path, size):
    from PIL import Image
    from ..diagnostic import png_bytes
    from ..portable import _output_state, save_documents
    path = Path(path)
    size = size_of(size)
    folder = path.parent.resolve()
    if _output_state(path) is not None:
        raise FileExistsError(f"確認図には新しいファイル名を指定してください（{path}）")
    view = StudioView(ed)
    start = perf_counter()
    pixels = view.draw(size)
    elapsed = perf_counter() - start
    if pixels.shape[:2] != size[::-1]:
        raise ValueError("確認図が指定された大きさと一致しません")
    png = png_bytes(Image.fromarray(pixels))
    if path.parent.resolve() != folder:
        raise ValueError("描画中に確認図の保存先が変わりました")
    path.parent.mkdir(parents=True, exist_ok=True)
    save_documents({path: png}, {path: None}, {})
    return dict(path=str(path), draw_ms=round(elapsed * 1000, 2), lod=bool(ed.lod))


def trace(ed, path, size, backend="auto", spp=4, bounces=2, denoise=False):
    from ..lighting.path_output import run
    if ed.weather != ed.initial[1]:
        raise ValueError("制作出力は climate.json も読むため天候の変更を先に保存してください")
    cfg = spec.normalize(deepcopy(ed.raw))
    if not cfg.get("stills"):
        raise ValueError("カメラを設定してから光線追跡してください")
    cfg["stills"][0]["size"] = size_of(size)
    if ed.climate:
        # path_output.frame は Stage の初期空を参照する。編集時点の太陽と空を渡す。
        sky = cfg["world"]["sky"]
        sky.update({k: ed.world.sky[k] for k in sky if k in ed.world.sky})
    args = SimpleNamespace(trace=str(path), backend=backend, spp=spp, bounces=bounces,
                           seed=47, resume=False, denoise=denoise, preserve_lines=False,
                           sequence=False, cut=None, start=0)
    start = perf_counter()
    report = run(ed.folder, cfg, args)
    report["seconds"] = round(perf_counter() - start, 3)
    return report
