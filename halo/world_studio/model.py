"""UI と自動化で共用する編集命令。1回の apply が1回の取り消し単位。"""
from copy import deepcopy
from hashlib import sha256
import json
import os
from pathlib import Path
import re
import unicodedata

from .. import spec
from ..graphics import read_for_save, read_saved_bytes
from ..world import scene
from ..world.climate import Climate
from ..world.landscape import project
from ..world.studio_layers import points, number

CAMERA = dict(target=[0, 0, 1], distance=17, yaw=18, pitch=30, lens=34)
EXAMPLES = {
    "terrain": dict(points=[[0, 0]], radius=3, value=.45, mode="lift"),
    "river": dict(points=[[0, 16], [1, 0], [0, -16]], width=3.4, wall="both", height=.65),
    "road": dict(points=[[-8, 0], [8, 0]], width=1.7, max_grade=.4, kind="stone"),
    "scatter": dict(points=[[2, 2]], radius=3, kind="tree", density=.3, min_spacing=1, seed=21),
    "erase": dict(points=[[2, 2]], radius=2),
    "exclude": dict(points=[[0, 0]], radius=2),
    "building": dict(origin=[0, 4], style="lodge", width=6.6, depth=5, floors=2, yaw_deg=0),
    "glass": dict(shape="box",center=[0,-2,1.3],size=[2,.05,2],yaw=12,ior=1.52,tint=[.89,.96,1]),
    "party": dict(actors=[dict(at=[1.5,-6],yaw=180,face="smile",
                  character=dict(base="elyse_body63",hair=dict(style="none"),outfit=dict(type="none")))]),
    "interior": dict(building="house_1",door_open=False,
                     furniture=[dict(kind="table",floor=1,at=[-1,0]),dict(kind="chair",floor=2,at=[0,0])]),
    "climate": dict(season="winter", start=10, snow_cm=3, clouds=.6,
                    events=[{"type": "snow", "from": 0, "to": 24, "strength": .5}]),
    "grow": dict(days=30),
    "camera": CAMERA,
    "lod": dict(position=[0, 0], yaw=0, budget_mb=4),
    "remove": dict(layer="buildings", index=0),
    "undo": {}, "redo": {},
}
TEXT = ["(2,3)に半径3mで木を散布", "(-8,0)から(8,0)まで道", "(0,4)に家", "冬の雪", "30日進める"]


def catalog():
    return dict(examples={k: dict(op=k, **v) for k, v in EXAMPLES.items()}, text=TEXT,
                format="1命令または配列。座標は [x,y] m、上はZ。undo / redo / lod は単独指定",
                scatter=["tree", "grass", "bush", "rock"], terrain=["lift", "level"],
                wall=["none", "left", "right", "both"],
                remove=["zones", "panes", "strokes", "buildings", "brushes", "roads"])


def parse(text, ed=None):
    s = unicodedata.normalize("NFKC", text).strip(" 。\n")
    if s.startswith(("{", "[")):
        return read_for_save(s, array=None)
    xy = r"\((-?\d+(?:\.\d+)?),(-?\d+(?:\.\d+)?)\)"
    s = re.sub(r"\s+", "", s)
    if m := re.fullmatch(xy + r"に半径(\d+(?:\.\d+)?)mで(木|草|低木|岩)を散布", s):
        return dict(op="scatter", points=[[float(m[1]), float(m[2])]], radius=float(m[3]),
                    kind={"木":"tree", "草":"grass", "低木":"bush", "岩":"rock"}[m[4]])
    if m := re.fullmatch(xy + "から" + xy + "まで(道|川)", s):
        return dict(op="road" if m[5] == "道" else "river",
                    points=[[float(m[1]), float(m[2])], [float(m[3]), float(m[4])]])
    if m := re.fullmatch(xy + "に家", s):
        return dict(op="building", origin=[float(m[1]), float(m[2])])
    if m := re.fullmatch(r"(\d+)日進める", s):
        return dict(op="grow", days=int(m[1]))
    if m := re.fullmatch("([春夏秋冬])の(晴れ|雨|雪)", s):
        season = dict(zip("春夏秋冬", ("spring", "summer", "autumn", "winter")))[m[1]]
        events = [] if m[2] == "晴れ" else [{"type":"rain" if m[2] == "雨" else "snow","from":0,"to":24}]
        return dict(op="climate", season=season, events=events, clouds=.75 if events else .15,
                    snow_cm=3 if m[2] == "雪" else 0)
    from .language import interpret, entrance_edit
    if ed is not None and "玄関" in s:
        direct = entrance_edit(ed,s)
        if direct:
            return direct
    return interpret(text)


def encode(obj):
    return (json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False) + "\n").encode()


def read_project(files):
    from ..portable import _output_state
    lock = files[0].parent / ".world-studio.lock"

    def versions():
        if os.path.lexists(lock):
            raise ValueError("World Studio で保存中です。保存後に開き直してください")
        return [_output_state(f, restoring=True) for f in files]

    states = versions()
    data = [read_saved_bytes(f, label=f.name) if state else None for f, state in zip(files, states)]
    if versions() != states:
        raise ValueError("読み込み中に作品が更新されました。開き直してください")
    return data


def decode(raw, name):
    try:
        return read_for_save(raw.decode("utf-8-sig"))
    except ValueError as error:
        raise ValueError(f"{name} を読み込めません。{error}") from error


def read_history(raw, expected):
    history = decode(raw, ".world-history.json")
    key = history.get("revision")
    past, future = history.get("past"), history.get("future")
    if (not isinstance(key, str) or not re.fullmatch("[0-9a-f]{64}", key)
            or not isinstance(past, list) or not isinstance(future, list)
            or len(past) + len(future) > 32):
        raise ValueError(".world-history.json の版と履歴件数を確認してください")
    for entry in past + future:
        if (not isinstance(entry, list) or len(entry) != 2 or not isinstance(entry[0], dict)
                or (entry[1] is not None and not isinstance(entry[1], dict))):
            raise ValueError(".world-history.json の作品と天候の組を確認してください")
    return (past, future) if key == expected else ([], [])


def revision(files):
    return sha256(b"".join(sha256(v).digest() if v is not None else bytes(32) for v in files)).hexdigest()


class Studio:
    objects = {}
    time = selected = None

    def __init__(self, folder, new=None, seed=21, density=.25, playable=False):
        self.folder = Path(folder).resolve()
        self.files = [self.folder / name for name in ("project.json", "climate.json", ".world-history.json")]
        self.base = read_project(self.files)
        self.past, self.future, self.last = [], [], []
        self.lod = None
        if new:
            from ..core import projects as _projects
            _projects.guard_new_project_path(self.folder)
            if any(x is not None for x in self.base):
                raise ValueError("新規作成には未使用の作品フォルダを指定してください")
            if new == "blank":
                self.raw = dict(name="world", world=dict(ground=dict(type="sand", seed=seed)),
                                look=dict(preset="real"), stills=[dict(name="world", camera=deepcopy(CAMERA))])
                if playable:
                    self.raw.update(character=dict(hair=dict(style="long"),outfit=dict(type="dress")),
                                    game=dict(title="World Studio",start=[0,-6],goal=dict(reach=[0,14])))
            else:
                self.raw = project(new, seed=seed, density=density, playable=playable)
            self.weather = None
        else:
            if self.base[0] is None:
                raise ValueError("project.json がありません。新規作成には --new を指定してください")
            self.raw = decode(self.base[0], "project.json")
            self.weather = None if self.base[1] is None else decode(self.base[1], "climate.json")
            if self.base[2] is not None:
                self.past, self.future = read_history(self.base[2], revision(self.base[:2]))
        self.initial = self.snapshot()
        self.saved_history = self.past.copy(), self.future.copy()
        self.rebuild()

    def snapshot(self):
        return deepcopy([self.raw, self.weather])

    @property
    def dirty(self):
        return self.base[0] is None or self.initial != [self.raw, self.weather]

    @property
    def unsaved(self):
        # 作品に変更がなくても、全操作を取り消した直後はやり直し履歴が残る。
        return self.dirty or (self.past, self.future) != self.saved_history

    def rebuild(self):
        cfg = spec.normalize(deepcopy(self.raw))
        w = cfg["world"]
        if w["ground"]["type"] == "none":
            raise ValueError("World Studio は地面のある場面を対象とします")
        climate = Climate(self.weather) if self.weather is not None else None
        world = scene.build(climate.world(w) if climate else w, self.folder)
        if climate:
            world.sky = climate.sky(0, world.sky, cfg["look"])
        if getattr(world,"party",None):
            from .party import check_starts
            if not self.raw.get("character") or not self.raw.get("game"):
                raise ValueError("同行者には人物操作付き作品が必要です")
            check_starts(world,world.party,cfg["game"].get("start",[0,0])[:2],cfg["character"]["body"]["height"])
        self.world, self.look, self.climate = world, cfg["look"], climate
        self.lod = None

    def landscape(self, **changes):
        self.raw["world"].update(changes)

    def apply(self, batch):
        rows = batch if isinstance(batch, list) else [batch]
        if not 1 <= len(rows) <= 128 or not all(isinstance(r, dict) for r in rows):
            raise ValueError("命令は1〜128件のJSONオブジェクトです")
        before, previous = self.snapshot(), self.__dict__.copy()
        self.last = []
        try:
            for i, row in enumerate(deepcopy(rows)):
                op = row.pop("op", None)
                if not isinstance(op, str) or op not in EXAMPLES:
                    raise ValueError(f"命令 {i+1} の op が不明です {op}")
                if op in ("undo", "redo", "lod"):
                    if len(rows) != 1:
                        raise ValueError(op + " は単独で実行してください")
                    if op == "lod":
                        return self.diagnose(**row)
                    src, dest = (self.past, self.future) if op == "undo" else (self.future, self.past)
                    if row or not src:
                        raise ValueError("履歴がないか、余分な指定があります")
                    self.raw, self.weather = deepcopy(src[-1])
                    self.rebuild()
                    dest.append(before)
                    src.pop()
                    return
                if i and op == "road":
                    self.rebuild()
                self.edit(op, row)
            if all(row["op"] == "camera" for row in rows):
                spec.normalize(deepcopy(self.raw))
                self.lod = None
            else:
                self.rebuild()
        except Exception as exc:
            self.__dict__.update(previous)
            self.raw, self.weather = before
            if isinstance(exc, (TypeError, IndexError, KeyError, OverflowError)):
                raise ValueError(f"命令 {i+1} の入力を確認してください {exc}") from exc
            raise
        if before != [self.raw, self.weather]:
            self.past = self.past[-31:] + [before]
            self.future.clear()
        self.last.append(dict(commands=deepcopy(rows)))

    def edit(self, op, q):
        w = self.raw.setdefault("world", {})
        if op in ("road", "river", "exclude", "scatter", "erase", "terrain"):
            points(q.get("points"), 2 if op in ("road", "river") else 1)
        if op == "terrain":
            w.setdefault("brushes", []).append(EXAMPLES[op] | q)
        elif op == "river":
            from ..land_tools import reroute
            if set(q) - {"points", "width", "wall", "height", "grade", "level"}:
                raise ValueError("川の設定が不明です")
            nodes = q.pop("points")
            width = q.pop("width", 3.4)
            w.setdefault("river", {}).update(q)
            reroute(self, nodes, width)
        elif op == "road":
            from ..world.road_planner import RoadSpec, plan_road
            p = q.pop("points")
            if set(q) - {"kind", "width", "max_grade", "clearance"}:
                raise ValueError("道路の設定が不明です")
            rs = RoadSpec(p[0], p[-1], waypoints=p[1:-1],
                          exclusions=getattr(self.world, "studio_zones", []), **q)
            g = self.world.ground
            plan = plan_road(rs, g.surface, river=getattr(g, "river", None))
            w.setdefault("items", []).append(plan.to_world_item())
            self.last.append(dict(road_m=plan.length, max_grade=plan.max_grade_actual,
                                  bridge_plan=len(plan.bridges), revetment_plan=len(plan.revetments)))
        elif op == "climate":
            self.weather = (self.weather or {}) | q
            Climate(self.weather)
        elif op == "camera":
            if not self.raw.get("stills"):
                self.raw["stills"] = [dict(name="world")]
            self.raw["stills"][0]["camera"] = CAMERA | q
        elif op == "remove":
            layer, i = q.pop("layer"), q.pop("index")
            if q or layer not in catalog()["remove"] or type(i) is not int or i < 0:
                raise ValueError("削除対象の layer、index を指定してください")
            if layer == "roads":
                j = [k for k, it in enumerate(w.get("items", [])) if it.get("type") == "path"][i]
                w["items"].pop(j)
            elif layer == "brushes":
                w["brushes"].pop(i)
            else:
                w["studio"][layer].pop(i)
        else:
            d = w.setdefault("studio", {})
            if op == "building":
                buildings = d.setdefault("buildings", [])
                if "name" not in q:
                    names = {b["name"] for b in buildings}
                    q["name"] = next(f"house_{i}" for i in range(1, 66) if f"house_{i}" not in names)
                buildings.append(q)
            elif op == "glass":
                d.setdefault("panes",[]).append(q)
            elif op == "party":
                if set(q)!={"actors"}:
                    raise ValueError("同行者一覧をactorsで指定してください")
                d["party"]=q["actors"]
            elif op == "interior":
                name=q.pop("building")
                target=next((b for b in d.get("buildings",[]) if b["name"]==name),None)
                if target is None or not q or set(q)-{"door_open","furniture"}:
                    raise ValueError("対象建物と door_open または furniture を指定してください")
                target.update(q)
            elif op == "exclude":
                from ..world.scatter import ExclusionZone
                zones = d.setdefault("zones", [])
                name = next(f"zone_{i}" for i in range(1, 130) if f"zone_{i}" not in {z["id"] for z in zones})
                p = q.pop("points")
                if q.keys() - {"radius"}:
                    raise ValueError("除外範囲は points と radius で指定します")
                r = q.get("radius", 2)
                z = ExclusionZone.from_circle(name, p[0], r) if len(p) == 1 else ExclusionZone.from_corridor(name, p, r)
                zones.append(z.to_dict())
            else:
                if op == "grow":
                    q["climate"] = deepcopy(self.weather)
                d.setdefault("strokes", []).append(dict(op=op, **q))

    def diagnose(self, position=(0, 0), yaw=0, budget_mb=4):
        from ..world.streaming import WorldStreamer
        points([list(position)])
        if not number(yaw, -360, 360) or not number(budget_mb, .1, 512):
            raise ValueError("yaw は±360、budget_mb は0.1〜512です")
        stream = WorldStreamer(height_fn=self.world.ground.surface, memory_budget_mb=budget_mb,
                               props_per_chunk=0, base_segments=8)
        stream.update(position, yaw_deg=yaw)
        self.lod = stream
        return stream.metrics()

    def report(self):
        w = self.world
        return dict(project=str(self.folder), dirty=self.dirty, unsaved=self.unsaved,
                    undo=len(self.past), redo=len(self.future),
                    triangles=w.stats["triangles"], bridges=len(w.bridges), paths=len(w.paths),
                    party=getattr(w,"party",[]),
                    entrances=getattr(w, "entrances", {}),
                    interiors={r.spec.name:dict(stairs=r.flight,doors=r.opened,items=[len(a) for a in r.objects])
                               for r in getattr(w,"interiors",())},
                    revetment_triangles=w.stats["by_part"].get("world.revetment", 0),
                    notes=w.notes, studio=getattr(w, "studio", {}), result=self.last,
                    layers=self.raw["world"].get("studio", {}), climate=self.weather,
                    lod=self.lod.metrics() if self.lod else None)

    def save(self):
        from ..portable import save_documents, snapshot_output
        self.folder.mkdir(parents=True, exist_ok=True)
        data = [encode(self.raw), None if self.weather is None else encode(self.weather)]
        for i, obj in enumerate((self.raw, self.weather)):
            if self.initial[i] == obj and self.base[i] is not None:
                data[i] = self.base[i]
        data.append(encode(dict(revision=revision(data), past=self.past, future=self.future)))
        lock = self.folder / ".world-studio.lock"
        with lock.open("xb") as stream:
            owner = os.fstat(stream.fileno())
        try:
            before, files, keep, retire = {}, {}, set(), set()
            for f, old, new in zip(self.files, self.base, data):
                before[f], raw = snapshot_output(f)
                if raw != old:
                    raise ValueError(f"他の編集で {f.name} が更新されました。開き直してください")
                if old == new:
                    keep.add(f)
                elif new is None:
                    retire.add(f)  # 天候設定の取り消し
                else:
                    files[f] = new
            if retire and not files:
                keep.remove(self.files[2])
                files[self.files[2]] = data[2]
            if files:
                save_documents(files, before, {}, keep=keep, retire=retire)
        finally:
            try:
                current = lock.lstat()
                if os.path.samestat(owner, current) and not current.st_size:
                    lock.unlink()
            except FileNotFoundError:
                pass
        self.base, self.initial = data, self.snapshot()
        self.saved_history = self.past.copy(), self.future.copy()
