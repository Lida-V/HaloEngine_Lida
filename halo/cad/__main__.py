"""python -m halo.cad cad.json --out 新規フォルダ [--step]"""
import argparse
from contextlib import contextmanager
from io import BytesIO
import json
import os
from pathlib import Path
import re
import shutil
import stat
import subprocess
import sys
from tempfile import TemporaryDirectory
import zipfile
import zlib

import numpy as np
from .design import color, parse, read
from .nurbs import Curve
from .. import graphics
from ..core.geom import Material, Part, lin
from ..file_move import move_new


def _replay_part(path, name, mesh):
    colors, labels, count = mesh["colors"], mesh["faces_by_index"], mesh["triangles"]
    if (not isinstance(colors, list) or not colors or not isinstance(labels, list) or not labels
            or type(count) is not int or count < 1):
        raise ValueError("面・色・三角形の記録を確認してください")
    for value in colors:
        color(value)
    # Part は番号を整数に変換する。小数や負の添字は変換前に拒否する。
    raw = graphics.read_saved_bytes(path, label="CADの面データ")
    with BytesIO(raw) as stream, np.load(stream, allow_pickle=False) as z:
        if len(z.files) != len(set(z.files)):
            raise ValueError("配列の名前が重複しています")
        def array(key):
            value = z[key]
            if not isinstance(value, np.ndarray) or value.ndim == 0:
                raise ValueError(f"{key} の配列がありません")
            return value

        vertices = array("V")
        n = len(vertices)
        if n < 3:
            raise ValueError("三角形を作る頂点が足りません")
        normals, uv = array("N"), array("uv")
        for key, a, width in (("V", vertices, 3), ("N", normals, 3), ("uv", uv, 2)):
            if a.shape != (n, width) or a.dtype.kind != "f" or not np.isfinite(a).all():
                raise ValueError(f"{key} の配列の形または数値が不正です")
        triangles, mat, weld = array("T"), array("mat"), array("weld")
        for key, a, shape, limit in (("T", triangles, (count, 3), n), ("mat", mat, (count,), len(colors)),
                                     ("weld", weld, (n,), n), ("face_ids", array("face_ids"), (count,), len(labels))):
            if a.shape != shape or a.dtype.kind not in "iu" or a.min() < 0 or a.max() >= limit:
                raise ValueError(f"{key} の配列の形または番号が不正です")
    mats = [Material(f"{name}.{i}", lin(c), role="metal", double=True) for i,c in enumerate(colors)]
    return Part(name, vertices, triangles, mats, mat, N=normals, uv=uv, weld=weld)


def _version(path):
    info = path.stat()
    if not stat.S_ISREG(info.st_mode):
        raise ValueError(f"通常ファイルを指定してください（{path}）")
    return info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns


def replay(folder):
    """保存した三角・面属性を再読込する。OCCTを読み込まない。"""
    parts, versions = _read_parts(folder)
    _unchanged(versions)
    return parts


def _read_parts(folder):
    folder = Path(folder)
    record = folder/"report.json"
    versions = {record: _version(record)}
    report = graphics.read_saved_json(record, label="CADの出力記録")
    return _parts_from_report(folder, report, versions), versions


def _parts_from_report(folder, report, versions):
    if not isinstance(report.get("outputs"), dict):
        raise ValueError("CADの出力部品の一覧がありません")
    parts = []
    for name, info in report["outputs"].items():
        if not re.fullmatch(r"[\w-]{1,64}", name):
            raise ValueError("部品IDが不正です")
        path = folder/(name+".npz")
        versions[path] = _version(path)
        try:
            parts.append(_replay_part(path, name, info["mesh"]))
        except (KeyError, ValueError, TypeError, EOFError, zipfile.BadZipFile, zlib.error) as exc:
            raise ValueError(f"部品「{name}」を再読込できません（{exc}）") from exc
    return parts


def _unchanged(versions):
    for path, before in versions.items():
        if _version(path) != before:
            raise ValueError(f"処理中にファイルが変わりました（{path}）")


@contextmanager
def _output(out):
    """組立・再描画とも、完成した一式だけを未使用の名前へ移す。"""
    out = Path(out).absolute()
    if out.is_symlink() or out.exists():
        raise ValueError(f"出力先が存在します。新しい名前を指定してください {out}")
    out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=out.parent, prefix=".cad-") as tmp:
        folder = Path(tmp)/"result"
        folder.mkdir()
        yield folder
        move_new(folder, out)


def render(parts, folder):
    if parts:
        from ..diagnostic import png_bytes
        from ..portable import _output_state, _write_new, check_glb, save_glb, views
        glb, png = folder/"model.glb", folder/"views.png"
        save_glb(parts, glb)
        model_state = _output_state(glb)
        sheet = views(parts)
        try:
            raw = png_bytes(sheet)
            image_state = _write_new(png, lambda stream: stream.write(raw), compare=raw)
        except (ValueError, SyntaxError) as error:
            raise ValueError(f"CADの確認図を保存できません（{error}）") from error
        check_glb(parts, glb)
        for path, state in ((glb, model_state), (png, image_state)):
            if state is None or _output_state(path) != state:
                raise ValueError(f"確認中に出力が変わりました（{path}）")


def redraw(source, out):
    with _output(out) as folder:
        parts, versions = _read_parts(source)
        if not parts:
            raise ValueError("再描画できる面がありません")
        render(parts, folder)
        _unchanged(versions)
    return len(parts)


def _copy_input(source, saved, before):
    """STEP・IGESも全体をメモリに載せず、計算に渡す写しを原本と照合する。"""
    from ..portable import _write_new
    def opener(name, flags):
        return os.open(name, flags | getattr(os, "O_NONBLOCK", 0))
    with open(source, "rb", opener=opener) as original:
        info = os.fstat(original.fileno())
        if not stat.S_ISREG(info.st_mode) or (info.st_dev, info.st_ino, info.st_size) != before[:3]:
            raise ValueError(f"読み込むCADの入力が変わりました（{source}）")
        def compare(start, end):
            original.seek(start)
            return original.read(end - start)
        _write_new(saved, lambda stream: shutil.copyfileobj(original, stream), before[2], compare=compare)


def build(source, out, target="film", step=False, timeout=360, *,
          assembly=False, iges=False, edges="numpy", audit=False, min_wall_mm=None,wall_search="standard"):
    if wall_search not in ("standard","extended") or (wall_search=="extended" and min_wall_mm is None):
        raise ValueError("拡張探索には --min-wall-mm を指定してください")
    if min_wall_mm is not None and (type(min_wall_mm) not in (int,float)
                                    or not np.isfinite(min_wall_mm) or min_wall_mm<=0):
        raise ValueError("--min-wall-mm には正の有限値を指定してください")
    source = Path(source).absolute()
    versions = {source: _version(source)}
    with _output(out) as folder:
        suffix = source.resolve().suffix.lower()
        is_step = suffix in (".step", ".stp")
        is_iges = suffix in (".igs", ".iges")
        saved = folder/("input.step" if is_step else "input.iges" if is_iges else "cad.json")
        _copy_input(source, saved, versions[source])
        _unchanged(versions)
        versions[saved] = _version(saved)
        if not is_step and not is_iges:
            _, values, outputs = parse(read(saved))
            curves = {name for name in outputs if isinstance(values[name], Curve)}
            expected = set(outputs) - curves, curves
        else:
            expected = None
        options = dict(step=step,assembly=assembly,iges=iges,edges=edges,audit=audit,min_wall_mm=min_wall_mm,wall_search=wall_search)
        cmd = [sys.executable, "-X", "utf8", "-m", "halo.cad.worker", str(saved), str(folder), target, json.dumps(options)]
        job = subprocess.run(cmd, cwd=Path(__file__).resolve().parents[2], capture_output=True,
                             timeout=timeout, encoding="utf8", errors="replace")
        if job.returncode:
            raise ValueError((job.stderr.strip().splitlines() or [f"CAD処理終了 {job.returncode}"])[-1])
        _unchanged(versions)
        record = folder/"report.json"
        versions[record] = _version(record)
        report = graphics.read_saved_json(record, label="CADの出力記録")
        if not all(isinstance(report.get(key), dict) for key in ("outputs", "curves")):
            raise ValueError("CADの部品・曲線の出力記録が不正です")
        actual = set(report["outputs"]), set(report["curves"])
        if (expected is not None and actual != expected) or (expected is None and not actual[0]):
            raise ValueError("CADの部品・曲線が出力指定と一致しません")
        render(_parts_from_report(folder, report, versions), folder)
        _unchanged(versions)
    return report


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("source", type=Path)
    cli.add_argument("--out", type=Path)
    cli.add_argument("--target", choices=("film","game","collision"), default="film")
    cli.add_argument("--step", action="store_true", help="部品ごとにSTEPへ保存し再読込する")
    cli.add_argument("--assembly", action="store_true", help="階層・部品色を含むSTEPの入出力")
    cli.add_argument("--iges", action="store_true", help="開いた単独面または縫合面をIGESで往復")
    cli.add_argument("--edges", choices=("numpy","rust"),default="numpy")
    cli.add_argument("--audit", action="store_true", help="面と三角形の双方向距離を標本検査")
    cli.add_argument("--min-wall-mm",type=float,help="出力立体の最小肉厚を分割前後で標本検査（STEP読込も対象）")
    cli.add_argument("--wall-search",choices=("standard","extended"),default="standard",help="肉厚検査の探索範囲")
    mode = cli.add_mutually_exclusive_group()
    mode.add_argument("--check", action="store_true", help="JSONと曲線・曲面の入力のみ検査")
    mode.add_argument("--replay", action="store_true", help="既存の出力フォルダから再描画")
    args = cli.parse_args()
    try:
        if (args.check or args.replay) and (args.step or args.target != "film" or args.assembly
                                          or args.iges or args.edges!="numpy" or args.audit or args.min_wall_mm is not None or args.wall_search!="standard"):
            raise ValueError("出力形式と分割オプションは組立時だけ指定できます")
        if args.check:
            rows, values, outputs = parse(read(args.source))
            result = dict(scope="design", operations=list(rows), outputs=list(outputs))
        else:
            if not args.out:
                raise ValueError("--out に新規フォルダを指定してください")
            if args.replay:
                result = dict(scope="replay", parts=redraw(args.source, args.out))
            else:
                report = build(args.source, args.out, args.target, args.step, assembly=args.assembly,
                               iges=args.iges, edges=args.edges, audit=args.audit,min_wall_mm=args.min_wall_mm,
                               wall_search=args.wall_search)
                result = dict(scope="build", parts=list(report["outputs"]), curves=list(report["curves"]))
            result["folder"] = str(args.out)
        print(json.dumps(dict(ok=True, checked=False, quality="未確認", **result), ensure_ascii=False))
        return 0
    except (OSError, ValueError, KeyError, TypeError, ArithmeticError, subprocess.TimeoutExpired) as exc:
        print(json.dumps(dict(ok=False, checked=False, error=str(exc)), ensure_ascii=False))
        return 1


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf8")
    raise SystemExit(main())
