"""World Studio の一括編集を原本の外で再現し、保存後に地形と配置を作り直して照合する。"""
from copy import copy, deepcopy
from hashlib import sha256
from importlib.util import find_spec
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from . import _unique, recovery, world_count


# 保存可能な操作だけを公開する。出力先、履歴操作、画面や外部ファイルの指定は受け取らない。
_FIELDS = {
    "climate": ((), ("season", "events", "clouds", "snow_cm", "start")),
    "scatter": (("points", "radius", "kind"), ("density", "min_spacing", "seed", "count")),
    "erase": (("points", "radius"), ("species",)),
    "exclude": (("points", "radius"), ()),
    "terrain": (("points", "radius", "value"), ("mode",)),
    "road": (("points",), ("width", "kind", "max_grade", "clearance")),
    "river": (("points",), ("width", "wall", "height", "grade", "level")),
    "building": (("origin",), ("style", "width", "depth", "floors", "yaw_deg")),
    "grow": (("days",), ()),
}


def available():
    if find_spec("halo.world_studio") is None:
        return False
    try:
        _studio()
    except ValueError:
        return False
    return True


def _studio():
    try:
        from ..world_studio import model
    except (ImportError, SyntaxError) as exc:
        raise ValueError("この環境では World Studio を利用できません。対応版と依存ライブラリを確認してください。") from exc
    return model


def describe():
    result = dict(source="地面のある作品または project.json", available=available(),
                  required=["edits"], unit="m", constraints=[
                      "options.edits に編集を順番に1〜128件指定。未指定の設定を維持して別の作品を出力。",
                      "座標は [x,y]、points はその配列。道と川は2点以上。指定のない引数は例から補わない。",
                      f"散布の個数指定は中心1点の scatter.count に追加数を指定。正の整数で依頼の合計{world_count.LIMIT}以下。density は併用不可。",
                      "climate は1個以上の設定が必要。雪は snow_cm=3、雨と晴れは0。終日の雨・雪は from=0,to=24、晴れは events=[]。"])
    if not result["available"]:
        return result
    model = _studio()
    catalog = model.catalog()
    snow = model.parse("冬の雪")
    result.update(example=dict(operation="world.edit", options=dict(edits=[
        snow, model.parse("(2,3)に半径3mで木を散布")])),
        scatter=catalog["scatter"], terrain=catalog["terrain"],
        seasons={s:model.parse(s+"の晴れ")["season"] for s in "春夏秋冬"},
        weather={w:{k:v for k,v in model.parse("冬の"+w).items() if k not in ("op","season")}
                 for w in ("晴れ", "雨", "雪")},
        commands={op: dict(required=list(req), optional=list(opt),
                           example=snow if op=="climate" else catalog["examples"][op])
                  for op, (req, opt) in _FIELDS.items()})
    result["commands"]["scatter"]["count_example"] = dict(
        op="scatter", kind="tree", points=[[2, 3]], radius=3, count=5)
    return result


def choice(request):
    from .routing import Choice
    if (type(request) is not dict or set(request)!={"operation", "options"}
            or request["operation"]!="world.edit" or type(request["options"]) is not dict
            or set(request["options"])!={"edits"}):
        raise ValueError("world.edit の operation と options.edits を指定してください")
    opts = request["options"]
    edits = opts["edits"]
    if type(edits) is not list or not 1 <= len(edits) <= 128:
        raise ValueError("edits は1〜128件の配列です")
    _studio()
    from ..world import climate, studio_layers
    for i, row in enumerate(edits):
        op = row.get("op") if type(row) is dict else None
        if type(op) is not str or op not in _FIELDS:
            raise ValueError(f"edits[{i}] は未対応の自然環境操作です")
        req, opt = _FIELDS[op]
        keys = set(row) - {"op"}
        if not keys or set(req)-keys or keys-set(req)-set(opt):
            raise ValueError(f"edits[{i}] の {op} に必要な設定または余分な引数を確認してください")
        if "points" in row:
            studio_layers.points(row["points"], 2 if op in ("road", "river") else 1)
        if "count" in row:
            world_count.validate(row)
        if op=="building":
            studio_layers.points([row["origin"]])
        if op=="climate":
            climate.normalize({k: row[k] for k in keys})
        if op=="erase" and "species" in row and row["species"] not in ("tree", "grass", "bush", "rock"):
            raise ValueError("erase.species は tree・grass・bush・rock から指定してください")
        for key in keys - {"points", "origin", "kind", "species", "style", "events", "wall", "mode", "season"}:
            if type(row[key]) not in (int, float):
                raise ValueError(f"edits[{i}].{key} は数値で指定してください")
    if sum(row.get("count", 0) for row in edits)>world_count.LIMIT:
        raise ValueError(f"個数指定の合計は{world_count.LIMIT}までです")
    try:
        json.dumps(request, allow_nan=False)
    except (ValueError, TypeError, RecursionError) as exc:
        raise ValueError("自然環境の設定は有限な数値を含むJSONで指定してください") from exc
    return Choice("world.edit", text=deepcopy(request), request=deepcopy(opts), structured=True)


def _project(source):
    path = Path(source)
    if path.is_dir():
        path /= "project.json"
    if path.name!="project.json" or not path.is_file() or path.is_symlink():
        raise ValueError("自然環境のある作品または project.json を指定してください")
    return path.resolve()


def _read(path):
    return json.loads(path.read_bytes(), object_pairs_hook=_unique)


def source_files(source):
    """設計と作品内の関連素材を抽出。人物や共有アセットへの参照先はコピーせずに照合する。"""
    from .. import spec
    from ..world.models import asset_path
    project = _project(source)
    root = project.parent
    raw = _read(project)
    if not isinstance(raw, dict) or not isinstance(raw.get("world"), dict):
        raise ValueError("地面が設定された作品を指定してください")
    _, actor = spec.borrow(raw)
    paths = {p for p in root.glob("*.json") if p.is_file()}
    for name in ("models", "face", "design", "sounds", "lighting", "vfx", "textures"):
        for p in (root/name).rglob("*"):
            if p.is_file() and p.suffix.lower() in (".glb", ".json", ".wav", ".png", ".jpg", ".jpeg", ".npz", ".exr"):
                paths.add(p)
    if any(p.resolve()!=p for p in paths):
        raise ValueError("作品の設定や素材にリンクは使えません")
    if actor:
        paths.add(actor/"project.json")
    for item in raw["world"].get("items", []):
        if item.get("type")=="asset":
            name = item.get("file")
            path = asset_path(name, root)
            if ".." in Path(name).parts or not path.is_file() or path.resolve()!=path:
                raise ValueError("背景素材を作品内または共有の素材から指定してください")
            paths.add(path)
    if (root/".world-studio.lock").exists():
        raise ValueError("原本は保存中です。保存後に再度指定してください")
    return sorted(paths)


def _state(ed):
    r = ed.report()
    ground = ed.world.ground
    return dict(ground=dict(type=ground.type, profile=ground.profile, seed=ground.seed),
                has_river=bool(getattr(ground, "river", None)),
                **{k: deepcopy(r[k]) for k in ("triangles", "paths", "bridges", "studio", "climate")})


def inspect_source(source):
    source_files(source)
    return _state(_studio().Studio(_project(source).parent))


def _fingerprint(paths):
    return sha256(json.dumps([(str(p), recovery.digest(p)) for p in paths]).encode()).hexdigest()


def _shape(ed):
    digest = sha256()
    for part in ed.world.parts:
        for data in (part.V, part.T):
            digest.update(str((data.shape, data.dtype)).encode())
            digest.update(data.tobytes())
    return digest.hexdigest()


def _check_scatter(ed, edits):
    """別の範囲や以前からある同種の本数を、今回の散布に数えない。"""
    if not any(row["op"]=="scatter" for row in edits):
        return
    strokes = ed.raw["world"]["studio"]["strokes"]
    first = len(strokes)-sum(r["op"] in ("scatter","erase","grow") for r in edits)
    counts = {len(strokes):ed.world.studio["counts"]}
    def count(stop,kind):
        if not any(row.get("kind")==kind for row in strokes[:stop]):
            return 0
        if stop not in counts:
            # 最終的な地形、道路、除外範囲、天候を共通にし、対象の操作の直前・直後を比較。
            view = copy(ed)
            view.raw,view.weather = ed.snapshot()
            view.raw["world"]["studio"]["strokes"] = strokes[:stop]
            view.rebuild()
            counts[stop] = view.world.studio["counts"]
        return counts[stop].get(kind,0)
    for i in range(first,len(strokes)):
        row = strokes[i]
        if row["op"]!="scatter":
            continue
        kind = row["kind"]
        # この種類が新規の1操作だけなら、最終結果の個数がその操作の成果になる。
        only = sum(r.get("kind")==kind for r in strokes)==1
        if not count(len(strokes),kind) or not only and count(i+1,kind)<=count(i,kind):
            raise ValueError(f"散布 {i+1} の {kind} が増えていません。道や除外範囲との重なりを確認してください")


def _prepare(project, request):
    edits = choice(request).request["edits"]
    paths = source_files(project)
    version = _fingerprint(paths)
    for path in paths:
        if path.name in ("climate.json", ".world-history.json"):
            _read(path)
    ed = _studio().Studio(project.parent)
    before = _state(ed)
    counted = any("count" in row for row in edits)
    resolved = world_count.resolve(ed, edits) if counted else edits
    ed.apply(resolved)
    if not ed.dirty:
        raise ValueError("自然環境に変更がありません")
    after = _state(ed)
    if not after["triangles"]:
        raise ValueError("編集後に地形の面がありません")
    _check_scatter(ed, edits)
    plan = dict(kind="world.edit", version=1, request=deepcopy(request), source_sha256=version,
                before=before, after=after, geometry_sha256=_shape(ed))
    if counted:
        plan.update(resolved_edits=resolved, placements=world_count.measure(ed, edits))
    return plan, paths, ed.snapshot()


def _confirm(project, job):
    if _fingerprint(source_files(project))!=job["source_sha256"]:
        raise ValueError("制作中に原本または参照素材が変わりました")


def _produce(project, job, paths, expected, folder):
    from shutil import copyfile
    model = _studio()
    with TemporaryDirectory(dir=folder) as tmp:
        target = Path(tmp)/"world"
        target.mkdir()
        unchanged = {}
        for path in paths:
            if path.is_relative_to(project.parent):
                dest = target/path.relative_to(project.parent)
                dest.parent.mkdir(exist_ok=True, parents=True)
                copyfile(path, dest)
                if dest.name not in ("project.json", "climate.json", ".world-history.json"):
                    unchanged[dest] = recovery.digest(path)
        ed = model.Studio(target)
        edits = job["request"]["options"]["edits"]
        ed.apply(job.get("resolved_edits", edits))
        if ed.snapshot()!=expected:
            raise ValueError("原本からの編集を再現できません")
        ed.save()
        saved = model.Studio(target)
        if (saved.snapshot()!=expected or _state(saved)!=job["after"]
                or _shape(saved)!=job["geometry_sha256"] or saved.past!=ed.past
                or saved.future!=ed.future or any(recovery.digest(p)!=v for p,v in unchanged.items())):
            raise ValueError("保存後の自然環境、履歴または関連素材が一致しません")
        counts = {}
        if "placements" in job:
            counts["placements"] = world_count.measure(saved, edits)
            if counts["placements"]!=job["placements"]:
                raise ValueError("保存後の配置数または座標が異なります")
        _confirm(project, job)
        hashes = recovery.files(target, [p.relative_to(target).as_posix() for p in target.rglob("*") if p.is_file()])
        target.rename(folder/"world")
    return dict(checked=True, passed=True, geometry_sha256=job["geometry_sha256"], files=hashes,
                after=job["after"], commands=ed.last, notes=saved.world.notes, **counts)


def run(source, request, out=None, *, plan_only=False, resume=None):
    project = _project(source)
    previous = None
    if resume is not None:
        path = Path(resume)
        if request is not None or path.name!="plan.json" or path.is_symlink():
            raise ValueError("自然環境の再開には保存した plan.json だけを指定してください")
        previous = path.resolve().parent
        stored = _read(path)
        if type(stored) is not dict or stored.get("kind")!="world.edit":
            raise ValueError("自然環境の工程表ではありません")
        request = stored.get("request")
    try:
        job, paths, expected = _prepare(project, request)
    except (TypeError, LookupError, AttributeError, ArithmeticError) as exc:
        raise ValueError("自然環境の入力を確認してください " + str(exc)) from exc
    _confirm(project, job)
    if previous and job!=stored:
        raise ValueError("原本または工程表が変化しました。再計画してください")
    report = dict(ok=True, executed=False, checked=False, scope="plan", plan=job, quality="未確認")
    if out is None:
        if not plan_only:
            raise ValueError("新しい出力先 --out を指定してください")
        return report
    folder = Path(out).resolve()
    if folder.is_relative_to(project.parent) or previous and folder.is_relative_to(previous):
        raise ValueError("原本や前回出力の外に新しいフォルダを指定してください")
    folder.mkdir(parents=True, exist_ok=False)
    recovery.save(folder/"plan.json", job)
    report["folder"] = str(folder)
    if not plan_only:
        report.update(ok=False, executed=True, scope="world.edit")
        try:
            audit = _produce(project, job, paths, expected, folder)
            recovery.save(folder/"audit.json", audit)
            report.update(ok=True, checked=True, audit=audit, world=str(folder/"world"), quality="目視未確認")
        except (OSError, ValueError, TypeError, LookupError, RuntimeError, ArithmeticError, ImportError) as exc:
            report["error"] = str(exc)
    recovery.save(folder/"result.json", report)
    return report
