# Copyright (c) 2026 Lida
"""python -m halo.rig_io …（使い方は docs/人物の書き出し.md）"""
import argparse
import json
import pickle
import sys
from pathlib import Path

from ..core.geom import ROOT
from . import standard as S

BASES = ("lida_face", "elyse_body63", "std_full", "std_full_small", "std_full_tall")


def _person(project):
    """組み上がった人物。確認画面用の保存（halo notes … --build）を読む。→ (base, scale, look, 名前)"""
    from ..notes import folder_of, snapshot_path
    folder = folder_of(project); p = snapshot_path(folder)
    if not p.is_file(): raise SystemExit(f"人物がまだ組まれていません。先に: python -m halo notes {folder.name} --build")
    q = pickle.loads(p.read_bytes()); return q["base"], q["scale"], q["look"], folder.name


def _movie(project):
    """作品の movie.shots の動きつき → (base, scale, look, 名前, (名前, D, P, 毎秒, 表情))。人物を組み立てて動きを解くので、数分かかることがある"""
    from .. import drawn
    from ..cli import load
    folder, spec = load(project)
    if not spec.get("movie"): raise SystemExit("--movie には、作品に movie.shots が必要です")
    m = spec["movie"]; s = drawn.Stage(spec, folder, world=False, plan_only=True); p = s.plan(m["shots"], m["fps"], m["size"]); return s.base, s.scale, spec["look"], Path(folder).name, ("movie", p.D, p.P, m["fps"], p.w)


def _breast(a, base):
    """胸の骨を足す。足せない人物（胸が見つからないなど）は、骨なしで続ける → 出せない物に載せる理由"""
    from . import figure
    if a.no_breast: return "--no-breast を付けた"
    return figure.breasts(base)


def check(a):
    bad = False
    for n in a.target or BASES:
        if (ROOT / "assets/base" / n / "base.json").is_file(): from ..core.base import Base; b = Base(n); rig, sway = b.rig, {k for c in b.chains or () for k in c["bones"]}
        else: b, *_ = _person(n); rig, sway = b.rig, {k for c in b.chains or () for k in c["bones"]}
        r = S.check(rig, sway); bad |= not r["ok"]
        if a.json: print(json.dumps({n: r}, ensure_ascii=False)); continue
        print(f"{n}: {'合格' if r['ok'] else '直す所があります'}　骨 {r['bones']}本、必須 {r['required']}/22、指 {r['fingers']}/30、追加 {'・'.join(f'{k}{v}' for k, v in r['extra'].items()) or 'なし'}")
        for q in r["problems"]: print("  直す  ", "　".join(f"{k}={v}" for k, v in q.items()))
        for q in r["notes"]: print("  注意  ", q["bone"], "…", q["reason"])
    return int(bad)


def export(a):
    from . import figure
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    if any(out.iterdir()): raise SystemExit(f"{out} は空ではありません。新しいフォルダを指定してください")
    base, scale, look, name, *film = _movie(a.project) if a.movie else _person(a.project); title = a.name or name; why = _breast(a, base); film = [(n, *figure.follow(base, D, P), *rest) for n, D, P, *rest in film]; r = S.check(base.rig, {k for c in base.chains or () for k in c["bones"]})
    if not r["ok"]: raise SystemExit("骨が決まりに合わないので、書き出せません：" + "、".join(f"{q['bone']}（{q['reason']}）" for q in r["problems"][:6]) + "。docs/骨の決まり.md を見てください")
    f = figure.read(base, scale, look, title); why and f.note("胸の骨", why, "骨なしで書き出した。胸は揺れない"); report = dict(bones=dict(count=r["bones"], required=r["required"], fingers=r["fingers"], extra=r["extra_bones"], lacks=r["lacks"], hand=r["hand"])); print(f"骨 {r['bones']}本（必須 {r['required']}・指 {r['fingers']}・追加 {'・'.join(f'{k}{v}' for k, v in r['extra'].items()) or 'なし'}）。無い追加の骨：{'・'.join(r['lacks']) or 'なし'}"); [figure.clip(f, base, *c) for c in film]
    if a.motion:
        for k, m in enumerate(a.motion): c = _motion(base, m); figure.clip(f, base, c[0], c[1], c[2], c[3])
    if a.poses: from . import compare; f.clips.append(compare.reel(f, base, compare.poses(base)))
    if f.clips and not why: f.note("胸の揺れ", "エンジンの動画は胸を軟体の計算で揺らすので、骨の動きを持たない", "入れた動きの中では、胸の骨は体に付いて動くだけ。VRM は springBone、UE は .json の springs の値で揺らす")
    meta = json.loads(Path(a.meta).read_text(encoding="utf8")) if a.meta else {}
    for kind in a.to:
        g = f.copy(); g.notes = list(f.notes)
        if kind == "vrm": from . import vrm; p = out / f"{title}.vrm"; r = vrm.save(p, g, base, {"name": title} | meta)
        elif kind == "fbx": from . import fbx, names; p = out / f"{title}.fbx"; r = fbx.save(p, g, bones=names.rename(g.bones, a.names, [[g.bones[k] for k in c["bones"]] for c in g.chains], names.parts([m.name for m in g.meshes]).values())); g.note("骨の角度で補正・ねじれを動かす仕組み", "FBX には決まりが無い", "動きの中ではコマごとの値で入れた"); r["notes"] = g.notes
        elif kind in ("ue5", "ue4"): from . import ue; p = out / f"SK_{title}_{kind}.fbx"; r = {k: v for k, v in ue.save(p, g, base, kind, a.arms).items() if not k.startswith("_")}
        else:
            from . import bvh
            if not f.clips: raise SystemExit("bvh には動きが要ります（--motion か --poses）")
            r = dict(files=[bvh.save(out / f"{title}_{k + 1:02d}.bvh", f, c) for k, c in enumerate(f.clips)]); bad = [f"{Path(q['path']).name}: {x}" for q, c in zip(r["files"], f.clips) for x in bvh.check(q["path"], f, c)]; r["path"] = "・".join(q["path"] for q in r["files"]); r["mb"] = round(sum(Path(q["path"]).stat().st_size for q in r["files"]) / 1e6, 1)
        if kind != "bvh": bad = _verify(kind, p, a.arms)
        report[kind] = r | dict(check=bad); print(f"{kind}: {r.get('path', '')}　{r.get('mb', '')}MB　検査 {'合格' if not bad else bad}"); [print(f"  出せない物・変えた物：{q['物']} … {q['理由']}。{q['代わり']}") for q in r.get("notes", [])]
    (out / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=1, default=str), encoding="utf8"); return int(any(r.get("check") for k, r in report.items() if k != "bones"))


def _verify(kind, p, deg=40.):
    if kind == "vrm": from .vrm_read import Vrm; return Vrm(p).check()
    from .fbx_read import Fbx
    v = Fbx(p); e = v.check()
    if kind in ("ue5", "ue4") and not e: from . import ue; e = ue.check(v, kind, deg) + ue.rules(json.loads(Path(p).with_suffix(".json").read_text(encoding="utf8")), {n for i in v.meshes for n in v.mesh(i)["shapes"]})
    return e


def _motion(base, path):
    """動きの保存（.npz：D (骨,コマ,3,3)・P (骨,コマ,3)・fps・names）→ (名前, D, P, 毎秒)"""
    import numpy as np
    from ..body.breast_bone import NAMES
    from .figure import follow
    z = np.load(path, allow_pickle=False); n = [str(x) for x in z["names"]]
    if n != list(base.rig.names) and n != [x for x in base.rig.names if x not in NAMES]: raise SystemExit(f"{path}: 骨の並びが、この人物と違います")
    return Path(path).stem, *follow(base, z["D"], z["P"]), float(z["fps"])


def look(a):
    from . import figure, show
    base, scale, look, name = _person(a.project); f = figure.read(base, scale, look, name); files = {}
    for p in a.files: k = "vrm" if p.lower().endswith(".vrm") else "fbx"; files[Path(p).name] = (k, p)
    print(show.sheet(a.project, files, f, a.pose or ["腕を下げる", "組み合わせ"], a.out, under=a.under, clay=a.clay))


def main(argv=None):
    p = argparse.ArgumentParser(prog="python -m halo.rig_io", description="人物を VRM 1.0・FBX・UE 向け FBX・BVH で渡す"); s = p.add_subparsers(required=True)
    q = s.add_parser("check", help="骨の決まりに合うか"); q.add_argument("target", nargs="*", help="素体の名前か、作品のフォルダ。省くと素体の全部"); q.add_argument("--json", action="store_true"); q.set_defaults(run=check)
    q = s.add_parser("export", help="書き出して、読み戻して検査する"); q.add_argument("project"); q.add_argument("--to", nargs="+", required=True, choices=["vrm", "fbx", "ue5", "ue4", "bvh"]); q.add_argument("--out", required=True, help="新しいフォルダ"); q.add_argument("--name", help="ファイルと人物の名前（英数字を勧める）"); q.add_argument("--names", default="halo", choices=["halo", "mixamo", "unity", "vrm"], help="fbx の骨の名前"); q.add_argument("--no-breast", action="store_true", help="胸の骨（Breast.L・Breast.R）を足さない"); q.add_argument("--arms", type=float, default=40., help="UE の A ポーズで腕を下げる角度。0 で T字のまま"); q.add_argument("--movie", action="store_true", help="作品の movie.shots の動きを入れる"); q.add_argument("--motion", nargs="*", help="動き（.npz：D (骨,コマ,3,3)・P (骨,コマ,3)・fps・names）"); q.add_argument("--poses", action="store_true", help="確かめる11姿勢を、1コマずつの動きとして入れる"); q.add_argument("--meta", help="VRM の作者・利用条件（JSON）"); q.set_defaults(run=export)
    q = s.add_parser("look", help="書き出したファイルを、元の人物と並べて描く（--poses 付きで書いた FBX と、VRM）"); q.add_argument("project"); q.add_argument("files", nargs="+"); q.add_argument("--out", required=True); q.add_argument("--pose", nargs="*"); q.add_argument("--under", action="store_true", help="下ばき姿"); q.add_argument("--clay", action="store_true", help="無地"); q.set_defaults(run=look)
    a = p.parse_args(argv); return a.run(a) or 0


if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"): sys.stdout.reconfigure(encoding="utf-8")
    raise SystemExit(main())
