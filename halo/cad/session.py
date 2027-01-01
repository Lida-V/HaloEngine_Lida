"""NS15　設計JSONの編集。窓とコマンドが同じ処理を使う。画面にもOCCTにも依存しない。

番地は「操作ID.項目.添字」。例 holeA.radius ／ plate.size.0 ／ arch.points.2 ／ arch.weights.1
値は設計の単位（mm か m）のまま。つかむ点の位置だけは世界座標のm。
"""
from copy import deepcopy
from dataclasses import dataclass
import json
import os
from pathlib import Path
import zipfile
import zlib

import numpy as np
from . import additions
from .design import OPS, parse
from .nurbs import Curve, Surface
from .station_positions import MODES as POSITION_KEYS
from ..core.coords import m_to_mm, mm_to_m
from .. import graphics

NAMES = dict(curve="曲線", edit="曲線の編集", insert="ノット挿入", split="曲線の分割", surface="曲面",
             insert_surface="曲面のノット挿入", split_surface="曲面の分割",
             edit_surface="曲面の編集", extrude_solid="面の押し出し", shell="肉抜き",
             extrude_surface="曲線の押し出し", revolve_surface="曲線の回転", box="箱", cylinder="円筒",
             prism="断面の押し出し", revolve="断面の回転", hole="穴", hole_pattern="円周に穴を並べる", union="和", difference="差",
             hole_grid="格子に穴を並べる", intersection="積", fillet="丸め", chamfer="面取り", trim="トリム", loft="ロフト",
             sweep="スイープ", sew="縫合", join_surface="面の接続", paint="面の色",
             thicken="曲面に厚み", wall_check="肉厚の検査")
LABELS = dict(size="寸法", at="位置", radius="半径", height="高さ", thickness="肉厚", width="幅",
              pitch_radius="配置円の半径", count="穴数", angle="開始角度", sweep_deg="配置する角度",
              columns="列数", rows="行数", pitch_x="列の間隔", pitch_y="行の間隔", min_clearance="余白の下限",
              distance="始点からの距離", fraction="全長の割合",
              left_edge="左の接続辺", right_edge="右の接続辺", align="辺の次数と範囲を合わせる",
              degrees="角度", center="中心", vector="押し出し量", weight="重み", point="位置", t="位置 t",
              order="連続性", inner="内半径", ruled="直線でつなぐ", closed="閉じる", color="色",
              side="残す側", axis="軸", end="端", degree="次数", degree_u="次数 U", degree_v="次数 V",
              index="制御点の番号", source="元", left="左", right="右", sources="元", knots="ノット",
              knots_u="ノット U", knots_v="ノット V", periodic="周期", periodic_u="周期 U", periodic_v="周期 V",
              roll="始点の回転", minimum="最小の肉厚", samples="標本数", inside="内部点", keep_uv="残すUV", boundary="境界面", limits="端を止める面", search="探索範囲", join="角のつなぎ",
              x_axis="断面のX方向",anchor="面の選択点",section="断面")
LENGTHS = {"min_clearance", "minimum", "size", "at", "radius", "height", "thickness", "width", "center", "vector", "point", "inner",
           "points", "profile","minimum","anchor","inside", "distance", "pitch_radius", "pitch_x", "pitch_y"}
LOOPS = {"profile", "outer", "holes"}           # 始点を末尾にも持つ輪
SHAPES = {"points", "weights", "profile", "outer", "holes", "arcs"}
ITEMS = dict(stations="経路断面", sections="断面", bores="円の穴")


@dataclass
class Handle:
    """画面でつかむ点。plane は動かせる向き（None は自由、xy・xz は断面、uv は曲面の上）"""
    address: str
    position: np.ndarray
    plane: str | None = None
    kind: str = "point"
    frame: tuple | None = None


def split(address):
    if not isinstance(address, str) or "." not in address:
        raise ValueError(f"番地は 操作ID.項目 の形で書いてください {address}")
    name, *keys = address.split(".")
    return name, [int(k) if k.isdecimal() else k for k in keys]


def load(data):
    """bytes → 設計。重複キーは読み込みと同じ規則で拒否する。"""
    doc = graphics.read_for_save(data.decode("utf-8-sig"))
    parse(doc)
    return doc


class Session:
    def __init__(self, path, new=False):
        """new は、無いファイルを箱1つから始める。保存するまでファイルは作らない。"""
        self.path = Path(path)
        self.past, self.future = [], []
        if new:
            if os.path.lexists(self.path):
                raise ValueError(f"もうあります。新しい名前を指定してください {self.path}")
            self.snapshot = self.seen = self.saved = None
            self._use(additions.starter())
            return
        self.snapshot = self.seen = graphics.read_saved_bytes(self.path, label="設計")
        self._use(load(self.snapshot))
        self.saved = deepcopy(self.doc)

    def _use(self, doc):
        self.rows, self.values, self.outputs = parse(doc)
        self.doc = doc

    @property
    def dirty(self):
        return self.doc != self.saved

    # ---- 値の読み書き（どれも新しい設計を返し、確定は commit だけが行う） ----
    def row(self, name, doc=None):
        for q in (doc or self.doc)["operations"]:
            if q["id"] == name:
                return q
        raise ValueError(f"操作がありません {name}")

    def get(self, address, doc=None):
        name, keys = split(address)
        x = self.row(name, doc)
        try:
            for k in keys:
                x = x[k]
        except (KeyError, IndexError, TypeError):
            raise ValueError(f"項目がありません {address}") from None
        return x

    def replaced(self, address, value, doc=None):
        name, keys = split(address)
        doc = deepcopy(doc or self.doc)
        q = self.row(name, doc)
        head = keys[0]
        if head in ("id", "op"):
            raise ValueError("操作のIDと種類は変えられません")
        required, optional, _ = OPS[q["op"]]
        if head not in q:
            if head not in optional.split():
                raise ValueError(f"{name}: この操作に {head} はありません")
            if len(keys) > 1:
                if head == "at":
                    q[head] = [0, 0, 0]
                elif head == "weights":
                    q[head] = np.ones(np.shape(q["points"])[:-1]).tolist()
                else:
                    raise ValueError(f"項目がありません {address}")
        if q["op"] == "sweep" and head == "stations" and len(keys) == 3 and keys[2] in POSITION_KEYS:
            index, key = keys[1:]
            if type(index) is not int or not 0 <= index < len(q["stations"]):
                raise ValueError(f"断面がありません {address}")
            station = q["stations"][index]
            q["stations"][index] = {key: value, **{k:v for k,v in station.items() if k not in POSITION_KEYS}}
            return doc
        x = q
        try:
            for k in keys[:-1]:
                x = x[k]
            last = keys[-1]
            if isinstance(x, list) and not (type(last) is int and last < len(x)):
                raise IndexError
            if isinstance(x, dict) and x is not q and last not in x:
                raise KeyError
            closed = (isinstance(x, list) and len(x) > 3 and type(last) is int and set(keys) & LOOPS
                      and isinstance(x[0], list) and np.ndim(x[0]) == 1 and x[0] == x[-1])
            # 周期曲線は始点の複製を持たない。成分変更前に元の輪を確認する。
            ends = None
            if len(keys)>2 and set(keys)&LOOPS and type(keys[-2]) is int and isinstance(x,list):
                loop = q
                for k in keys[:-2]:
                    loop = loop[k]
                if (isinstance(loop,list) and keys[-2] in (0,len(loop)-1)
                        and isinstance(loop[0],list) and loop[0]==loop[-1]):
                    ends = loop
            x[last] = value
            if closed and last in (0, len(x)-1):
                x[0], x[-1] = deepcopy(value), deepcopy(value)
            # 輪の角の片方の成分だけを変えた場合も、始点と終点をそろえる
            if ends is not None:
                ends[0], ends[-1] = deepcopy(x), deepcopy(x)
        except (KeyError, IndexError, TypeError):
            raise ValueError(f"項目がありません {address}") from None
        if q["op"] in ("insert", "split") and head in ("t", "distance"):
            q.pop("t" if head == "distance" else "distance", None)
        if q["op"] in ("insert_surface", "split_surface") and head == "axis" and value in ("u", "v"):
            # UとVの範囲が離れていても、画面で軸を先に切り替えられるようにする。
            surface = self.values[q["source"]]
            basis = surface.u if value == "u" else surface.v
            if not basis.t[0] < q["t"] < basis.t[-1] or (
                    q["op"] == "insert_surface" and np.count_nonzero(basis.t == q["t"]) >= basis.k):
                q["t"] = additions.knot_midpoint(basis.t)
        if q["op"]=="sweep" and head=="stations" and len(keys)>=3 and keys[2] in ("section","roll"):
            path = self.values[q["source"]]
            p = path.evaluate(path.knots[[0,-1]])[0]
            if np.linalg.norm(p[0]-p[1])<1.e-9 and keys[1] in (0,len(q["stations"])-1):
                rows = q["stations"]
                rows[len(rows)-1-keys[1]][keys[2]] = deepcopy(rows[keys[1]][keys[2]])
        return doc

    def switch_position(self, name):
        """今の位置を保ったまま、始点からの距離とパラメータを切り替える。"""
        from .arclength import ArcLength
        q = self.row(name)
        if q["op"] not in ("insert", "split"):
            raise ValueError("ノット挿入または曲線の分割を選んでください")
        c = self.values[q["source"]]
        if "t" in q:
            length = ArcLength(c.insert(q["t"], True)[0]).total
            value = m_to_mm(length) if self.doc["unit"] == "mm" else length
            return self.replaced(name+".distance", float(f"{value:.15g}"))
        return self.replaced(name+".t", ArcLength(c).parameter(float(self.metres(q["distance"]))))

    def _station_arc(self, name):
        from .arclength import ArcLength
        q = self.row(name)
        if q["op"] != "sweep" or "stations" not in q:
            raise ValueError(f"{name} は可変断面のスイープではありません")
        return ArcLength(self.values[q["source"]])

    def _station_distance(self, length, item):
        """既存の位置指定を保ったまま、始点からの弧長をmで求める。"""
        if "t" in item:
            return length.distance(item["t"])
        if "fraction" in item:
            return item["fraction"] * length.total
        return float(self.metres(item["distance"]))

    def station_distances(self, name):
        length = self._station_arc(name)
        unit = float(self.metres(1.))
        return [self._station_distance(length, row)/unit for row in self.row(name)["stations"]]

    def fit_gap(self, name, requested, *, fill=False):
        """同じ配列内のすき間に合わせて、変更する寸法または個数だけを記録する。"""
        q = self.row(name)
        if q["op"] == "hole_pattern":
            from .arc_clearance import max_count, pitch_radius
            if fill:
                return self.replaced(name+".count", max_count(q, requested))
            return self.replaced(name+".pitch_radius", pitch_radius(q, requested))
        if fill:
            raise ValueError(f"{name} は円弧・円周の穴配列ではありません")
        if q["op"] == "hole_grid":
            from .grid_clearance import row_pitch
            return self.replaced(name+".pitch_y", row_pitch(q, requested))
        raise ValueError(f"{name} は穴の配列ではありません")

    def edit_station(self, name, value, add, key="distance"):
        """内側の断面だけを編集する。補間比はtの差でなく経路の実長から求める。"""
        from .arclength import SNAP
        from .station_edit import interpolate
        from .station_positions import _number
        length = self._station_arc(name)
        doc = deepcopy(self.doc)
        q = self.row(name, doc)
        rows = q["stations"]
        if not add:
            if type(value) is not int or not 0 < value < len(rows)-1:
                raise ValueError("始点と終点を除く断面番号を指定してください")
            if len(rows) == 3:
                curve = self.values[q["source"]]
                ends = curve.evaluate(curve.knots[[0,-1]])[0]
                if np.linalg.norm(ends[0]-ends[1]) < 1.e-9:
                    raise ValueError("閉路には中間断面を1つ以上残してください")
            rows.pop(value)
            return doc, value
        if key not in POSITION_KEYS or len(rows) >= 64:
            raise ValueError("位置はt・distance・fractionのいずれか、断面数は64個までです")
        position = {key: _number(value, key)}
        distance = self._station_distance(length, position)
        if not 0 < distance < length.total:
            raise ValueError("始点と終点の間に追加してください")
        distances = [self._station_distance(length, item) for item in rows]
        if any(abs(distance-d) <= SNAP*length.total for d in distances):
            raise ValueError("同じ位置に断面があります")
        index = int(np.searchsorted(distances, distance))
        lo, hi = distances[index-1:index+1]
        shape = interpolate(rows[index-1], rows[index], (distance-lo)/(hi-lo))
        rows.insert(index, {**position, **shape})
        return doc, index

    def switch_station(self, name, index, key):
        """断面の現在位置を保って指定方法を変更する。"""
        q = self.row(name)
        rows = q.get("stations", [])
        if key not in POSITION_KEYS or type(index) is not int or not 0 <= index < len(rows):
            raise ValueError("経路断面と位置の指定方法を確認してください")
        item = rows[index]
        if key in item:
            return self.doc
        length = self._station_arc(name)
        distance = self._station_distance(length, item)
        if key == "t":
            value = length.parameter(distance)
        else:
            if key == "fraction":
                value = 0. if index == 0 else 1. if index == len(rows)-1 else distance/length.total
            else:
                value = m_to_mm(distance) if self.doc["unit"] == "mm" else distance
            value = float(f"{value:.15g}")
        return self.replaced(f"{name}.stations.{index}.{key}", value)

    def stations(self, name, count):
        """始点からの弧長で等分する。出力は設計単位によらずmm。"""
        from .arclength import ArcLength
        c = self.values.get(name)
        if not isinstance(c, Curve) or type(count) is not int or not 1 <= count <= 256:
            raise ValueError("曲線のIDと1〜256の分割数を指定してください")
        length = ArcLength(c)
        distances = np.linspace(0, length.total, count+1)
        t = [length.parameter(float(x)) for x in distances]
        points = c.evaluate(t)[0]
        return dict(curve=name, length_mm=m_to_mm(length.total), distances_mm=m_to_mm(distances).tolist(),
                    t=t, points_mm=m_to_mm(points).tolist())

    def loft_section(self, name, value, add):
        """設計単位の高さで追加、0始まりの番号で削除。新しい設計と対象番号を返す。"""
        from . import loft_edit
        q = self.row(name)
        if q["op"] != "loft":
            raise ValueError(f"{name} はロフトではありません")
        rows = q["sections"]
        if add:
            edited = loft_edit.insert(rows, value)
            index = next(i for i, row in enumerate(edited) if row["at"][2] == value)
        else:
            edited = loft_edit.remove(rows, value)
            index = value
        doc = deepcopy(self.doc)
        self.row(name, doc)["sections"] = edited
        return doc, index

    def corner(self, address, add):
        """断面の角を足す（次の角との中点）・外す。"""
        name, keys = split(address)
        q = self.row(name)
        if (q["op"] not in ("prism","revolve","trim","sweep") or not set(keys)&LOOPS
                or type(keys[-1]) is not int or "points" in keys):
            raise ValueError("角の増減は多角形の輪で行ってください")
        doc = deepcopy(self.doc)
        if keys[0]=="stations":
            # 辺の対応を保つため、対応する輪を全断面で同時に変更する。
            for index in range(len(q["stations"])):
                ring = self.get(".".join(map(str,[name,"stations",index,*keys[2:-1]])),doc)
                i = keys[-1] % (len(ring)-1)
                if add:
                    ring.insert(i+1,((np.array(ring[i])+ring[i+1])/2).tolist())
                elif len(ring)>4:
                    ring.pop(i)
                    ring[-1] = list(ring[0])
                else:
                    raise ValueError("輪には3つ以上の角が必要です")
            return doc
        loop = self.get(".".join(map(str, [name, *keys[:-1]])), doc)
        points = loop[:-1]
        i = keys[-1] % len(points)
        arcs = self.row(name, doc).get("arcs") if keys[0] == "profile" else None
        if add:
            a, b = np.array(points[i], float), np.array(points[(i+1) % len(points)], float)
            points.insert(i+1, ((a+b)/2).tolist())
            if arcs:                                    # 分けた辺は直線にする
                arcs[i:i+1] = [None, None]
        elif len(points) <= 3:
            raise ValueError("輪には3つ以上の角が必要です")
        else:
            points.pop(i)
            if arcs:
                arcs[i-1] = None
                arcs.pop(i)
        loop[:] = [*points, list(points[0])]
        return doc

    # ---- 操作の追加・削除（additions.py）。どれも新しい設計を返す ----
    def added(self, op, source=None, other=None, name=None, bounds=None):
        return additions.add(self.doc, op, source, other, name, bounds, self.values)

    def edges(self, left, right, order=1):
        """元の2面で比較する。出力先や履歴は変更しない。"""
        from .edge_choices import rank_edges
        if right not in additions.choices(self.doc, left)[1].get("join_surface", ()):
            raise ValueError("別々の系列からトリム前の曲面を2枚選んでください")
        return rank_edges(self.values[left], self.values[right], order)

    def joined(self, left, right, a, b, order=1, name=None):
        """辺と連続性を一度に決める。既定の辺で仮の面を作らない。"""
        if not any((r["left_edge"], r["right_edge"]) == (a, b) for r in self.edges(left, right, order)):
            raise ValueError("指定された辺は接続候補にありません。次数・特異点・辺の名前を確認してください")
        doc, name = self.added("join_surface", left, right, name)
        self.row(name, doc).update(left_edge=a, right_edge=b, order=order)
        return doc, name

    def amend(self, doc):
        """直前に確定した設計を差し替える。取り消しの段数は増やさない。"""
        self._use(deepcopy(doc))

    # ---- つかむ点 ----
    def metres(self, x):
        return mm_to_m(np.asarray(x, float)) if self.doc["unit"] == "mm" else np.asarray(x, float)

    def units(self, x, step=.001):
        """世界の位置 m → 設計の単位。step は丸めのきざみ mm。"""
        mm = np.round(m_to_mm(np.asarray(x, float))/step)*step
        digits, value = (6, mm) if self.doc["unit"] == "mm" else (9, mm_to_m(mm))
        # -0 と 12.000000000000002 のような端数を設計ファイルに残さない。
        return [int(v) if v == int(v) else v for v in (np.round(value, digits)+0.).tolist()]

    def handles(self, name, bounds=None, values=None, doc=None):
        """選んだ操作の点。bounds は常駐プロセスが返す操作ごとの外形 mm（穴の高さに使う）。"""
        q = self.row(name, doc)
        values = values or self.values
        op, out = q["op"], []
        if op=="sweep" and ("section" in q or "stations" in q):
            from .features import sweep_frame, station_frames
            args = (q,values[q["source"]],float(self.metres(1.)))
            if "stations" in q:
                frames = [(f"stations.{i}.section",item["section"],frame)
                          for i,(item,frame) in enumerate(zip(q["stations"],station_frames(*args),strict=True))]
            else:
                frames = [("section",q["section"],sweep_frame(*args)[:3])]
            for prefix,spec,(p,z,x) in frames:
                basis = np.stack([x,np.cross(z,x)])
                def spot(key,xy,kind="point"):
                    pos = p+self.metres(xy)@basis
                    out.append(Handle(f"{name}.{prefix}.{key}",pos,"section",kind,(p,basis)))
                for key,loop in [("outer",spec["outer"]),*((f"holes.{i}",h) for i,h in enumerate(spec.get("holes",[])))]:
                    if isinstance(loop,dict):
                        key,loop = key+".points",loop["points"]
                    for i,xy in enumerate(loop[:-1] if loop[0]==loop[-1] else loop):
                        spot(f"{key}.{i}",xy)
                for i,bore in enumerate(spec.get("bores",[])):
                    spot(f"bores.{i}.center",bore["center"],"origin")
        if op in ("curve", "surface"):
            p = self.metres(q["points"])
            for i in np.ndindex(p.shape[:-1]):
                out.append(Handle(".".join([name, "points", *map(str, i)]), p[i]))
        at = self.metres(q.get("at", [0, 0, 0]))
        if op in ("box", "cylinder", "prism", "revolve"):
            out.append(Handle(name+".at", at, kind="origin"))
        if op in ("prism", "revolve"):
            for i, (x, y) in enumerate(self.metres(q["profile"])[:-1]):
                p = at + ([x, y, 0] if op == "prism" else [x, 0, y])
                out.append(Handle(f"{name}.profile.{i}", p, "xy" if op == "prism" else "xz"))
            extra = [(f"{name}.arcs.{i}", p) for i, p in enumerate(q.get("arcs", [])) if p is not None]
            extra += [(f"{name}.bores.{i}.center", h["center"]) for i, h in enumerate(q.get("bores", []))]
            for address, (x, y) in extra:
                x, y = self.metres([x, y])
                p = at + ([x, y, 0] if op == "prism" else [x, 0, y])
                out.append(Handle(address, p, "xy" if op == "prism" else "xz"))
        if op == "loft":
            for k, s in enumerate(q["sections"]):
                base = self.metres(s["at"])
                out.append(Handle(f"{name}.sections.{k}.at", base, kind="origin"))
                for i, (x, y) in enumerate(self.metres(s["profile"])[:-1] if "profile" in s else ()):
                    out.append(Handle(f"{name}.sections.{k}.profile.{i}", base+[x, y, 0], "xy"))
        if op in ("edit", "edit_surface") and "point" in q:
            out.append(Handle(name+".point", self.metres(q["point"])))
        if op == "trim":
            s = values[q["source"]]
            loops = [("outer", q["outer"]), *((f"holes.{k}", h) for k, h in enumerate(q.get("holes", [])))]
            spots = []
            for key, loop in loops:
                points = loop
                if isinstance(loop, dict):              # 曲線の境界。周期なら末尾の点は繰り返されていない
                    key, points = key+".points", loop["points"]
                shut = points[0] == points[-1]
                spots += [(f"{name}.{key}.{i}", uv) for i, uv in enumerate(points[:-1] if shut else points)]
            spots += [(f"{name}.bores.{i}.center", h["center"]) for i, h in enumerate(q.get("bores", []))]
            lo, hi = [s.u.t[0], s.v.t[0]], [s.u.t[-1], s.v.t[-1]]
            uv = np.clip(np.array([uv for _, uv in spots], float), lo, hi)
            for (address, _), p in zip(spots, s.evaluate(*uv.T)[0]):
                out.append(Handle(address, p, "uv"))
        if op in ("hole", "hole_pattern", "hole_grid"):
            z = mm_to_m(bounds[name][1][2]) if bounds and name in bounds else 0.
            out.append(Handle(name+".center", np.r_[self.metres(q["center"]), z], "xy", "origin"))
            if op == "hole_pattern":
                from .hole_pattern import centers
                points = self.metres(centers(q))
                out.append(Handle(name+".pitch_radius", np.r_[points[0], z], "xy", "pattern"))
                if abs(q.get("sweep_deg",360)) < 360:
                    out.append(Handle(name+".sweep_deg", np.r_[points[-1], z], "xy", "arc_end"))
            elif op == "hole_grid":
                from .hole_pattern import _direction
                c, s = _direction(q.get("angle",0)%360)
                for key, n, direction in (("pitch_x",q["columns"],(c,s)), ("pitch_y",q["rows"],(-s,c))):
                    if n > 1:
                        axis = np.array(direction)
                        edge = out[0].position[:2] + axis*self.metres(q[key])*(n-1)/2
                        out.append(Handle(f"{name}.{key}", np.r_[edge,z], "xy", "grid", (axis,n)))
        return out

    def moved(self, handle, position, step=.001, doc=None):
        """つかんだ点を世界の位置へ置いた設計を返す。断面・曲面の拘束はここで守る。"""
        name, keys = split(handle.address)
        q = self.row(name, doc)
        p = np.asarray(position, float)
        if handle.kind == "grid":
            axis, n = handle.frame
            pitch = (p[:2]-self.metres(q["center"])) @ axis * 2/(n-1)
            return self.replaced(handle.address, self.units([pitch],step)[0], doc)
        if handle.kind == "arc_end":
            dx, dy = p[:2]-self.metres(q["center"])
            if dx == dy == 0:
                raise ValueError("終点は配置円の中心から離してください")
            end = float(np.degrees(np.arctan2(dy,dx)))
            sign = 1 if q["sweep_deg"] > 0 else -1
            span = round((sign*(end-q.get("angle",0)%360))%360, 6)
            if span in (0,360):
                raise ValueError("全周に戻すには配置する角度に360か−360を入力してください")
            return self.replaced(handle.address, sign*span, doc)
        if handle.kind == "pattern":
            dx, dy = p[:2]-self.metres(q["center"])
            radius = self.units([np.hypot(dx,dy)], step)[0]
            angle = round(float(np.degrees(np.arctan2(dy,dx))), 6)%360
            changed = self.replaced(name+".pitch_radius", radius, doc)
            return self.replaced(name+".angle", angle, changed)
        if handle.plane=="section":
            start,basis = handle.frame
            xy = basis@(p-start)
            return self.replaced(handle.address,self.units(xy,step),doc)
        if handle.plane == "uv":
            raise ValueError("曲面上の点は slid を使ってください")
        origin = np.zeros(3)
        if {"profile", "arcs", "bores"} & set(keys):
            at = q["sections"][keys[1]]["at"] if q["op"] == "loft" else q.get("at", [0, 0, 0])
            origin = self.metres(at)
        p = p-origin
        if handle.plane == "xy":
            p = p[:2]
        elif handle.plane == "xz":
            p = np.array([max(p[0], 0.), p[2]])       # 回転断面の半径は負にしない
        return self.replaced(handle.address, self.units(p, step), doc)

    def slide_section(self,handle,project,pixels,step):
        """画面上の変位を断面の2軸へ戻す。真横から見た成分は固定する。"""
        _,basis = handle.frame
        p = handle.position
        mat = (project(p+basis)-project(p)).T
        shift = np.linalg.lstsq(mat,pixels,rcond=.05)[0]
        return self.moved(handle,p+shift@basis,step)

    def slid(self, handle, project, pixel, doc=None, tries=12):
        """トリムの角を曲面に沿って動かす。project は 位置→画面2成分 の一次式。"""
        name, _ = split(handle.address)
        s = self.values[self.row(name)["source"]]
        lo, hi = np.array([s.u.t[0], s.v.t[0]]), np.array([s.u.t[-1], s.v.t[-1]])
        uv = np.clip(np.array(self.get(handle.address, doc), float), lo, hi)
        for _ in range(tries):
            p, du, dv = s.evaluate(*uv)
            a = project(p)
            jac = np.stack([project(p+du)-a, project(p+dv)-a], 1)
            move = np.linalg.lstsq(jac, np.asarray(pixel, float)-a, rcond=1e-6)[0]
            new = np.clip(uv+np.clip(move, -.25*(hi-lo), .25*(hi-lo)), lo, hi)
            if np.abs(new-uv).max() < 1e-7:
                break
            uv = new
        return self.replaced(handle.address, (np.round(uv, 4)+0.).tolist(), doc)

    # ---- 一覧 ----
    def fields(self, name):
        """数値欄。設計の構造をそのままたどるので、操作の項目が増えても出る。
        点の列・輪・ノットは、画面のつかむ点とJSONで扱うので含めない。"""
        q = self.row(name)
        rows = []
        refs = set(OPS[q["op"]][2]) | {"sources","boundary","limits"}
        plain = lambda x: not isinstance(x, (list, dict))
        def put(address, key, value, title):
            if key in ("id", "op", *SHAPES) or key.startswith("knots") or value is None:
                return
            caption = "断面の回転" if key=="roll" and ".stations." in address else LABELS.get(key, key)
            if q["op"] in ("hole_pattern","hole_grid"):
                caption = {"radius":"穴の半径", "color":"内壁の色"}.get(key, caption)
                if key == "angle" and q["op"] == "hole_grid":
                    caption = "回転角度"
                if key == "stagger" and q["op"] == "hole_grid":
                    caption = "千鳥の割合"
            label = (title+" "+caption).strip()
            if plain(value) or (isinstance(value, list) and len(value) <= (99 if key in refs else 4)
                                and value and all(map(plain, value))):
                unit = self.doc["unit"] if key in LENGTHS else "度" if key in ("degrees", "roll", "angle", "sweep_deg") else ""
                rows.append(dict(address=address, key=key, label=label, value=value, unit=unit,
                                 vector=isinstance(value, list), ref=key in refs and "." not in address[len(name)+1:]))
            elif isinstance(value, dict):
                for k, v in value.items():
                    put(f"{address}.{k}", k, v, label)
            elif all(isinstance(v, dict) for v in value):
                for i, v in enumerate(value):
                    for k, x in v.items():
                        put(f"{address}.{i}.{k}", k, x, f"{ITEMS.get(key, label)}{i}")
        for key, value in q.items():
            if key=="keep_uv":
                for ref,(i,uv) in zip(q["sources"],enumerate(value)):
                    put(f"{name}.keep_uv.{i}",key,uv,ref)
            elif key=="anchors":
                for i,point in enumerate(value):
                    put(f"{name}.anchors.{i}","anchor",point,str(i+1))
            else:
                put(f"{name}.{key}", key, value, "")
        if "at" in OPS[q["op"]][1].split() and "at" not in q:
            put(name+".at", "at", [0, 0, 0], "")
        if q["op"]=="sweep" and "section" in q and "roll" not in q:
            put(name+".roll","roll",0.,"")
        if q["op"] in ("hole_pattern","hole_grid") and "angle" not in q:
            put(name+".angle","angle",0.,"")
        if q["op"]=="hole_grid" and "stagger" not in q:
            put(name+".stagger","stagger",0.,"")
        if q["op"]=="hole_pattern" and "sweep_deg" not in q:
            put(name+".sweep_deg","sweep_deg",360.,"")
        if q["op"] in ("hole","hole_grid","hole_pattern") and "min_clearance" not in q:
            put(name+".min_clearance","min_clearance",0.,"")
        if q["op"] == "join_surface":
            for key, default in (("left_edge","u1"), ("right_edge","u0"), ("align",False)):
                if key not in q:
                    put(name+"."+key, key, default, "")
        return rows

    def describe(self):
        """AIが読む一覧。変えられる番地と今の値を全部返す。"""
        ops = []
        for q in self.doc["operations"]:
            name = q["id"]
            edit = {f["address"]: f["value"] for f in self.fields(name)}
            for h in self.handles(name):
                if h.address not in edit:
                    edit[h.address] = self.get(h.address)
            if "points" in q:
                weights = q.get("weights", np.ones(np.shape(q["points"])[:-1]).tolist())
                for i in np.ndindex(np.shape(weights)):
                    edit[".".join([name, "weights", *map(str, i)])] = np.array(weights)[i].item()
            single, pairs = additions.choices(self.doc, name)
            ops.append(dict(id=name, op=q["op"], name=NAMES.get(q["op"], q["op"]), output=name in self.outputs,
                            color=self.outputs.get(name), editable=edit, can_add=single, can_combine=pairs))
        return dict(file=str(self.path), unit=self.doc["unit"], new_shapes=list(additions.NEW), operations=ops)

    # ---- 履歴 ----
    def commit(self, doc):
        """検査を通った設計だけを確定する。失敗したら今の設計のまま。"""
        if doc == self.doc:
            return False
        before = self.doc
        self._use(deepcopy(doc))
        self.past.append(before)
        self.future.clear()
        return True

    def undo(self):
        if not self.past:
            return False
        self.future.append(self.doc)
        self._use(self.past.pop())
        return True

    def redo(self):
        if not self.future:
            return False
        self.past.append(self.doc)
        self._use(self.future.pop())
        return True

    # ---- ファイル ----
    def _bytes(self):
        try:
            return graphics.read_saved_bytes(self.path, label="設計")
        except FileNotFoundError:
            return None

    def current(self, original):
        """候補を表示したときの版か。外部更新の通知は消費しない。"""
        return self.doc is original and self._bytes() == self.snapshot

    def save(self):
        """ほかの担当が先に書いた版は上書きしない。書き込みは差し替えで行う。"""
        before = graphics.save_state(self.path)
        if self.snapshot is None:
            self.path.parent.mkdir(parents=True, exist_ok=True)
        elif before is None:
            raise ValueError("設計ファイルが移動または削除されています。元の場所を確認してください")
        if self._bytes() != self.snapshot:
            raise ValueError("外部で更新されています。再読込して確かめてから保存してください")
        doc = deepcopy(self.doc)
        text = json.dumps(doc, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
        graphics.save_json_text(self.path, text, before, lf=True)
        self.snapshot = self.seen = text.encode("utf8")
        self.saved = doc

    def changed_outside(self):
        """前に見た版から変わったか。None はファイル無し。"""
        data = self._bytes()
        if data == self.seen:
            return False
        self.seen = data
        return data != self.snapshot

    def reload(self):
        """外部の版を読む。今の編集は取り消しで戻せる。"""
        data = graphics.read_saved_bytes(self.path, label="設計")
        doc = load(data)
        changed = self.commit(doc)
        self.snapshot = self.seen = data
        self.saved = deepcopy(doc)
        return changed

    def compare_saved(self, original, folder, result):
        """計算中に編集中の案・元のファイル・組み立てに使った設計が変わったら確定しない。"""
        try:
            if self.dirty or not self.current(original):
                return dict(same=False, reason="組み立て中に設計が変わりました")
            model = Path(folder) / "cad.json"
            saved = self.snapshot
            if graphics.read_saved_bytes(model, label="出力した設計") != saved:
                return dict(same=False, reason="組み立てに使った設計が違います")
            checked = compare(folder, result)
            if not self.current(original) or graphics.read_saved_bytes(model, label="出力した設計") != saved:
                return dict(same=False, reason="照合中に設計が変わりました")
            return checked
        except (OSError, ValueError, KeyError, TypeError, EOFError, zipfile.BadZipFile, zlib.error) as exc:
            return dict(same=False, reason=f"出力を照合できません（{exc}）")


def compare(folder, result):
    """画面の形と、コマンドで組み立てた保存物を配列どうしで照合する。"""
    folder = Path(folder)
    report = graphics.read_saved_json(folder/"report.json", label="出力の記録")
    if not isinstance(report.get("outputs"), dict) or set(report["outputs"]) != set(result["parts"]):
        return dict(same=False, reason="出力部品が違います")
    worst, triangles = 0., 0
    for name, part in result["parts"].items():
        with np.load(folder/(name+".npz"), allow_pickle=False) as z:
            if len(z.files) != len(set(z.files)):
                return dict(same=False, reason=f"{name} の配列が重複しています")
            for key in ("T", "mat", "face_ids", "weld"):
                a, b = z[key], np.asarray(part[key])
                if a.dtype.kind not in "iu" or b.dtype.kind not in "iu" or not np.array_equal(a, b):
                    return dict(same=False, reason=f"{name}: {key} が違います")
            for key in ("V", "N", "uv"):
                a, b = z[key], np.asarray(part[key])
                if a.shape != b.shape or not a.size:
                    return dict(same=False, reason=f"{name}: {key} の配列の形が違います")
                if any(x.dtype.kind != "f" or not np.isfinite(x).all() for x in (a, b)):
                    return dict(same=False, reason=f"{name}: {key} に不正な値があります")
                worst = max(worst, float(np.abs(a-b).max()))
            triangles += len(z["T"])
    return dict(same=worst == 0., largest=worst, parts=len(result["parts"]), triangles=triangles)


def curves(values, names=None, samples=97):
    """曲線の折れ線（m）。画面にすぐ重ねる。"""
    out = {}
    for name, c in values.items():
        if isinstance(c, Curve) and (names is None or name in names):
            t = np.unique(np.r_[np.linspace(c.knots[0], c.knots[-1], samples), c.knots])
            out[name] = c.evaluate(t)[0]
    return out


def lattice(q, points):
    """制御点の網を結ぶ番号の組。"""
    if q["op"]=="sweep":
        groups = {}
        for i,h in enumerate(points):
            if h.kind=="point":
                groups.setdefault(h.address.rsplit(".",1)[0],[]).append(i)
        return [(a,b) for ids in groups.values() for a,b in zip(ids,ids[1:]+ids[:1])]
    if q["op"] == "curve":
        return [(i, i+1) for i in range(len(points)-1)]
    if q["op"] == "surface":
        n, m = np.shape(q["points"])[:2]
        return ([(i*m+j, i*m+j+1) for i in range(n) for j in range(m-1)]
                + [(i*m+j, i*m+j+m) for i in range(n-1) for j in range(m)])
    return []


__all__ = ["Session", "Handle", "Surface", "compare", "curves", "lattice", "split", "load"]
