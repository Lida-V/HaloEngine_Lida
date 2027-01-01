"""立体音響の一覧・試し書き出し・比較。

    python -m halo.acoustics.hearing                                   選べる場所と残響時間
    python -m halo.acoustics.hearing 作品 --as "洞窟 演出" --out 新規    sound.json を変えずに書き出す
    python -m halo.acoustics.hearing 作品 --compare "洞窟" --out 新規    変更前・リアル・演出の3本を同じ音量で作る
    python -m halo.acoustics.hearing 作品 --set "洞窟 演出 ヘッドホン"    sound.json に書き込む
    python -m halo.acoustics.hearing 作品 --simulate                    場面の形と材質から響きを計算し、作品に保存する
    python -m halo.acoustics.hearing --measure 音.wav                  LUFS・真のピークを測る
"""
import argparse
import json
from pathlib import Path
import sys
import numpy as np
from scipy.io import wavfile
from ...sound import SR
from . import resolve
from .presets import PLACES, REPLACED


def table():
    from .room import Room
    rows = []
    for key, p in PLACES.items():
        if key == "simulate":
            rows.append(dict(place=key, names=p["names"], note="場面の形と材質から計算する"))
            continue
        h = resolve(dict(place=key, style=0))
        r = Room(h["rooms"][0], h)
        rows.append(dict(place=key, names=p["names"], size_m=[round(float(v), 1) for v in r.size] if r.faces else None,
                         rt_seconds=dict(zip(("250Hz", "1kHz", "4kHz"), (round(float(v), 2) for v in r.rt))),
                         critical_distance_m=None if r.distance is None else round(r.distance, 2)))
    return rows


def measure(path):
    from .loudness import integrated, spread, true_peak
    from ...sound import read
    x = np.atleast_2d(read(path, channels=True).T).T
    return dict(file=str(path), lufs=integrated(x), range_lu=round(spread(x), 2), true_peak_db=round(20*np.log10(max(true_peak(x), 1e-9)), 2))


def design(folder, hearing):
    """作品の sound.json に hearing だけを差し替えた設計。None なら従来の聞こえ方。"""
    path = folder/"sound.json"
    cfg = json.loads(path.read_text("utf-8-sig")) if path.is_file() else {}
    cfg.pop("hearing", None)
    if hearing is not None:
        cfg["hearing"] = hearing
        space = {k: v for k, v in cfg.get("space", {}).items() if k not in REPLACED}
        if space or "space" in cfg: cfg["space"] = space
    return cfg


def stage(folder):
    from ... import cli
    from ...stage import Stage
    folder, spec = cli.load(folder)
    m = spec.get("movie")
    if not m: raise ValueError("movie.shots で時間とカメラを指定してください")
    st = Stage(spec, folder, plan_only=True)
    return folder, st, st.plan(m["shots"], m["fps"], tuple(m["size"]))


def write(folder, st, P, hearing, out):
    from .. import load
    from ..render import render
    return render(st, P, load(folder, design=design(folder, hearing)), out)


def simulate(folder, hearing=None):
    """計算して作品の sounds/space.json に残す。hearing を省くと sound.json の設定を使う。"""
    from .simulate import compute, save, stored
    folder, st, P = stage(folder) if movie(folder) else (*still(folder), None)
    if hearing is None:
        cfg = json.loads((folder/"sound.json").read_text("utf-8-sig")) if (folder/"sound.json").is_file() else {}
        hearing = cfg.get("hearing", "シミュレーション")
    h = resolve(hearing)
    if h["simulate"] is None: h = resolve("シミュレーション")
    d = compute(st.world, st.spec, h, P.cams if P else None)
    save(stored(folder), d)
    return dict(saved=str(stored(folder)), materials={k: v["material"]+"（"+v["by"]+"）" for k, v in d["materials"].items()},
                places=[dict(eye=p["eye"], rt_seconds=p["rt"], level=p["level"], open=p["open"], planes=len(p["planes"])) for p in d["probes"]])


def movie(folder):
    return bool((json.loads((Path(folder)/"project.json").read_text("utf-8-sig")).get("movie") or {}).get("shots"))


def still(folder):
    from ... import cli
    from ...stage import Stage
    folder, spec = cli.load(folder)
    return folder, Stage(spec, folder, plan_only=True)


def compare(project, hearing, out):
    """3本を同じ LUFS にそろえる（最も小さい物に合わせる）。音量の差で良く聞こえるのを避けるため。"""
    from .loudness import normalize
    from .presets import words
    folder, st, P = stage(project)
    base = words(hearing) if isinstance(hearing, str) else dict(hearing)
    kept = json.loads((folder/"sound.json").read_text("utf-8-sig")).get("hearing") if (folder/"sound.json").is_file() else None
    list_ = [("1_変更前", None), ("2_リアル", dict(base, style=0)), ("3_演出", dict(base, style=.8))]
    if "place" in base and resolve(base)["simulate"] is not None:       # 計算した空間では、音ごとの調整の有無も並べる
        kept = dict(kept) if isinstance(kept, dict) else {}
        more = {k: kept[k] for k in ("simulate", "toward", "decay") if k in kept}
        list_ = [("1_変更前", None), ("2_計算どおり", {**more, **base, "style": 0}), ("3_計算と演出", {**more, **base, "style": .8}),
                 ("4_聴かせたい音を調整", {**more, **base, "style": .8, "adjust": base.get("adjust") or kept.get("adjust") or {"物理": "主役"}})]
    out = Path(out)
    if out.exists() and any(out.iterdir()): raise ValueError("比較用に新しい出力先を指定してください")
    rows = {}
    for name, h in list_:
        write(folder, st, P, h, out/"系統別"/name)
        x = wavfile.read(out/"系統別"/name/"mix.wav")[1]
        if h is None: x = normalize(x.astype(float), -16., -1.)[0]
        rows[name] = x
    from .loudness import integrated
    level = {k: integrated(x) for k, x in rows.items()}
    if None in level.values(): raise ValueError("音量を測れません。0.4秒以上の音が必要です")
    for name, x in rows.items():
        x = x*10**((min(level.values())-level[name])/20)
        wavfile.write(out/(name+".wav"), SR, np.rint(np.clip(x, -1, 1)*32767).astype(np.int16))
        rows[name] = measure(out/(name+".wav"))
    return rows


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("project", nargs="?")
    g = p.add_mutually_exclusive_group()
    g.add_argument("--as", dest="use", metavar="指示")
    g.add_argument("--compare", metavar="指示")
    g.add_argument("--set", dest="keep", metavar="指示")
    g.add_argument("--simulate", action="store_true")
    g.add_argument("--measure", metavar="WAV")
    p.add_argument("--out")
    a = p.parse_args()
    if a.measure: r = measure(a.measure)
    elif a.simulate:
        if not a.project: p.error("作品を指定してください")
        r = simulate(a.project)
    elif a.keep:
        if not a.project: p.error("作品を指定してください")
        folder = Path(a.project)
        if not (folder/"project.json").is_file(): p.error("project.json のある作品フォルダを指定してください")
        resolve(a.keep)
        cfg = design(folder, a.keep)
        from .. import load
        load(folder, design=cfg)
        (folder/"sound.json").write_text(json.dumps(cfg, ensure_ascii=False, indent=2)+"\n", "utf8")
        r = dict(sound=str(folder/"sound.json"), hearing=a.keep)
    elif a.use or a.compare:
        if not a.project or not a.out: p.error("作品と --out を指定してください")
        if a.compare: r = compare(a.project, a.compare, a.out)
        else:
            resolve(a.use)
            r = write(*stage(a.project), a.use, Path(a.out))
    else: r = table()
    print(json.dumps(r, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf8")
    try: main()
    except ValueError as e:
        print(e, file=sys.stderr)
        sys.exit(2)
