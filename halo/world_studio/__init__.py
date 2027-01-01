"""World Studio の共通入口。画面を開くときだけ Tk を読む。"""
import json
from pathlib import Path
import sys

PRESETS = ("blank", "forest", "stream", "coast", "alpine", "kibune")


def register(add):
    p = add("world-studio", command, "自然環境を画面・日本語・JSONで編集する", False)
    p.add_argument("project", nargs="?")
    p.add_argument("--new", choices=PRESETS)
    p.add_argument("--seed", type=int, default=21)
    p.add_argument("--density", type=float, default=.25)
    p.add_argument("--playable", action="store_true")
    p.add_argument("--walk", action="store_true", help="保存済み作品を人物操作で開く")
    p.add_argument("--catalog", action="store_true")
    src = p.add_mutually_exclusive_group()
    src.add_argument("--request", help="JSON、ファイル、または標準入力 -")
    src.add_argument("--text", help="日本語の複数の編集指示またはJSON")
    p.add_argument("--suggest", action="store_true", help="--text からローカルAIで命令案だけを取得")
    p.add_argument("--save", action="store_true", help="編集を保存。省略時は試行")
    p.add_argument("--ui", action="store_true")
    p.add_argument("--inspect", action="store_true")
    p.add_argument("--measure", type=int, help="編集用の描画と読み戻しを指定枚数で計測")
    p.add_argument("--preview", help="確認用PNGの新規出力先")
    p.add_argument("--actor-input",help='人物番号別の操作JSON {"0":{"face":"smile"},"1":{"keys":"A"}}')
    p.add_argument("--actor-frames",type=int,default=0,help="ライブPTで人物を前進させるコマ数（60Hz）")
    p.add_argument("--live", help="ライブパストレーシングをspp枚積算するPNG出力先")
    p.add_argument("--trace", help="光線追跡の新規出力フォルダ")
    p.add_argument("--backend", choices=["auto", "cpu", "dxr"], default="auto")
    p.add_argument("--spp", type=int, default=4)
    p.add_argument("--bounces", type=int, default=2, help="0で直接光、1以上でパストレーシング")
    p.add_argument("--denoise", action="store_true")
    p.add_argument("--size", nargs=2, type=int, default=[640, 360])


def command(a):
    from .model import Studio, catalog, parse
    if a.actor_input is not None and not a.actor_frames:
        raise ValueError("--actor-input には --actor-frames が必要です")
    if a.actor_frames and not a.live:
        raise ValueError("--actor-frames には --live が必要です")
    if a.catalog:
        return dict(presets=PRESETS, **catalog())
    if not a.project:
        if any((a.new, a.request is not None, a.text is not None, a.save, a.inspect, a.preview, a.trace, a.live, a.walk, a.suggest, a.measure is not None)):
            raise ValueError("作品フォルダを指定してください")
        from .window import launch
        return launch()
    ed = Studio(a.project, a.new, a.seed, a.density, a.playable)
    if a.suggest:
        from .language import propose
        if not a.text or a.save or a.live or a.preview or a.trace or a.measure is not None or a.ui or a.walk or a.inspect:
            raise ValueError("--suggest は --text を添えて案の取得だけに使用してください")
        return dict(commands=propose(ed,a.text), saved=False, applied=False)
    if a.request is not None:
        from ..graphics import read_for_save
        s = a.request
        if s == "-":
            s = sys.stdin.buffer.read().decode("utf-8-sig")
        elif not s.lstrip().startswith(("{", "[")):
            s = Path(s).read_text("utf-8-sig")
        ed.apply(read_for_save(s, array=None))
    elif a.text is not None:
        ed.apply(parse(a.text,ed))
    out = {}
    if a.live:
        from .live import run
        out["live"] = run(ed, a.live, a.size, a.backend, a.spp, a.bounces, a.actor_frames,
                          json.loads(a.actor_input) if a.actor_input is not None else None)
    if a.measure is not None:
        from .render import measure
        out["measure"] = measure(ed, a.size, a.measure)
    if a.preview:
        from .render import preview
        out["preview"] = preview(ed, a.preview, a.size)
    if a.inspect:
        out["design"] = ed.raw
    if a.save:
        ed.save()
    if a.walk:
        from .walk import start
        out["walk"] = start(ed)
    if a.trace:
        from .render import trace
        out["trace"] = trace(ed, a.trace, a.size, a.backend, a.spp, a.bounces, a.denoise)
    if a.ui or (not any((a.save, a.inspect, a.preview, a.trace, a.live, a.walk, a.measure)) and a.request is None and a.text is None):
        from .window import launch
        return launch(ed)
    return dict(**ed.report(), **out, saved=a.save)
