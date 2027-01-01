"""cad.jsonの検証と依存順。操作名だけで参照し、面の列番号は参照に使わない。"""
import json
import re
import unicodedata
from pathlib import Path
import numpy as np

from ..core.coords import mm_to_m
from .nurbs import Curve, Surface, homogeneous, numeric

# 必須、任意、入力の種類（c 曲線、s 曲面、b 立体）
OPS = {
    "loft": ("sections", "ruled", {}),
    "sweep": ("source", "radius inner section stations x_axis roll", {"source":"c"}),
    "sew": ("sources", "closed inside boundary keep_uv", {}),
    "join_surface": ("left right order", "left_edge right_edge align", {"left":"s","right":"s"}),
    "paint": ("source axis end color", "anchor anchors", {"source":"b"}),
    "curve": ("points degree knots", "weights periodic", {}),
    "edit": ("source index", "point weight", {"source":"c"}),
    "insert": ("source", "t distance", {"source":"c"}),
    "split": ("source side", "t distance", {"source":"c"}),
    "surface": ("points degree_u degree_v knots_u knots_v", "weights periodic_u periodic_v", {}),
    "edit_surface": ("source index", "point weight", {"source":"s"}),
    "insert_surface": ("source axis t", "", {"source":"s"}),
    "split_surface": ("source axis t side", "", {"source":"s"}),
    "extrude_solid": ("source vector", "", {"source":"s"}),
    "shell": ("source thickness", "openings join", {"source":"b"}),
    "thicken": ("source thickness", "side join limits inside", {"source":"s"}),
    "wall_check": ("source minimum", "samples search", {"source":"b"}),
    "extrude_surface": ("source vector", "", {"source":"c"}),
    "revolve_surface": ("source degrees", "", {"source":"c"}),
    "box": ("size", "at", {}),
    "cylinder": ("radius height", "at", {}),
    "prism": ("profile height", "at arcs bores", {}),
    "revolve": ("profile degrees", "at arcs bores", {}),
    "hole": ("source center radius", "color min_clearance", {"source":"b"}),
    "hole_pattern": ("source center radius pitch_radius count", "angle sweep_deg color min_clearance", {"source":"b"}),
    "hole_grid": ("source center radius columns rows pitch_x pitch_y", "angle stagger color min_clearance", {"source":"b"}),
    "union": ("left right", "", {"left":"b","right":"b"}),
    "difference": ("left right", "", {"left":"b","right":"b"}),
    "intersection": ("left right", "", {"left":"b","right":"b"}),
    "fillet": ("source radius", "", {"source":"b"}),
    "chamfer": ("source width", "", {"source":"b"}),
    "trim": ("source outer", "holes bores", {"source":"s"}),
}


def unique(pairs):
    obj = {}
    for key, value in pairs:
        if key in obj:
            raise ValueError(f"キーが重複しています {key}")
        obj[key] = value
    return obj


def read(path):
    return json.loads(Path(path).read_text("utf-8-sig"), object_pairs_hook=unique)


def fields(row, required, optional=""):
    if not isinstance(row, dict):
        raise ValueError("オブジェクトが必要です")
    missing = set(required.split()) - row.keys()
    extra = row.keys() - set((required+" "+optional).split())
    if missing or extra:
        raise ValueError(f"不足 {sorted(missing)} 未知 {sorted(extra)}")


def number(x, positive=False):
    if type(x) not in (int, float) or not np.isfinite(float(x)) or (positive and x <= 0):
        raise ValueError(f"数値が不正です {x}")
    return float(x)


def coord(x, shape):
    if not isinstance(x, list) or numeric(x).shape != shape:
        raise ValueError(f"座標の形が {shape} と異なります")
    return x


def color(x):
    if not isinstance(x, str) or not re.fullmatch("#[0-9a-fA-F]{6}", x):
        raise ValueError("色は #RRGGBB で指定してください")


def geometry(q, values, unit):
    op = q["op"]
    def metres(x):
        return mm_to_m(numeric(x)) if unit == "mm" else numeric(x)
    if op == "join_surface":
        from .continuity import join
        return join(values[q["left"]], values[q["right"]], q)
    if op == "paint" and (q["axis"] not in ("x","y","z") or q["end"] not in ("min","max")):
        raise ValueError("面はaxisとendで指定します")
    if "anchors" in q:
        anchors = q["anchors"]
        if "anchor" in q or not isinstance(anchors,list) or not 2<=len(anchors)<=256:
            raise ValueError("複数選択ではanchorsに2〜256点を指定してください")
        for point in anchors:
            coord(point,(3,))
    if "anchor" in q:
        coord(q["anchor"],(3,))
    if op == "loft":
        from .features import sections
        sections(q["sections"])
        if type(q.get("ruled",False)) is not bool:
            raise ValueError("ruled は真偽値です")
    if op == "sew" and type(q.get("closed",False)) is not bool:
        raise ValueError("closed は真偽値です")
    if op=="sew":
        if "inside" in q:
            if not q.get("closed"):
                raise ValueError("insideにはclosedをtrueにしてください")
            coord(q["inside"],(3,))
        if "boundary" in q:
            names = q["boundary"]
            if ("inside" not in q or not isinstance(names,list) or not names
                    or any(n not in q["sources"] for n in names) or len(set(names))!=len(names)):
                raise ValueError("boundaryには内部点で選ぶ立体の境界面IDを指定してください")
        if "keep_uv" in q:
            if q.get("closed"):
                raise ValueError("keep_uvは開いた面用です")
            coord(q["keep_uv"],(len(q["sources"]),2))
    if op == "sweep":
        from .features import sweep_frame, station_frames
        frame = station_frames if "stations" in q else sweep_frame
        frame(q,values[q["source"]],float(metres(1.)))
    if op=="thicken" and q.get("side","positive") not in ("positive","negative","both"):
        raise ValueError("厚みの方向はpositive、negativeまたはbothです")
    if op=="thicken" and q.get("join","smooth") not in ("smooth","intersection","arc"):
        raise ValueError("厚みの継ぎ目はsmooth、intersectionまたはarcです")
    if op=="shell":
        if q.get("join","arc") not in ("arc","intersection"):
            raise ValueError("接続はarcまたはintersectionです")
        openings = q.get("openings",[dict(axis="z",end="max")])
        if not isinstance(openings,list) or not 1<=len(openings)<=6:
            raise ValueError("取り除く平面を1〜6枚指定してください")
        selected = set()
        for face in openings:
            fields(face,"axis end")
            if face["axis"] not in ("x","y","z") or face["end"] not in ("min","max"):
                raise ValueError("開口面はaxisとendで指定します")
            selected.add((face["axis"],face["end"]))
        if len(selected)!=len(openings):
            raise ValueError("開口面が重複しています")
    if op=="wall_check":
        number(q["minimum"],True)
        if q.get("search","standard") not in ("standard","extended"):
            raise ValueError("肉厚の探索はstandardかextendedです")
        n = q.get("samples",7)
        if type(n) is not int or not 3<=n<=51:
            raise ValueError("肉厚の標本数は各方向3〜51です")
    if op in ("curve", "surface"):
        from .nurbs import period
        h = homogeneous(metres(q["points"]), q.get("weights"))
        knots = []
        for axis,key in enumerate([""] if op=="curve" else ["_u","_v"]):
            flag = q.get("periodic"+key,False)
            if type(flag) is not bool:
                raise ValueError("周期指定は真偽値です")
            t = q["knots"+key]
            if flag:
                h,t = period(h,t,q["degree"+key],axis)
            knots.append(t)
        if op == "curve":
            return Curve(h,knots[0],q["degree"])
        return Surface.grid(h,*knots,q["degree_u"],q["degree_v"])
    if op in ("insert_surface", "split_surface"):
        s = values[q["source"]]
        t = number(q["t"])
        if op == "insert_surface":
            return s.insert(q["axis"], t)
        if q["side"] not in ("left", "right"):
            raise ValueError("残す側は left（小さい側）または right（大きい側）です")
        return s.insert(q["axis"], t, split=True)[int(q["side"] == "right")]
    if op == "edit_surface":
        s = values[q["source"]]
        i, j = coord(q["index"], (2,))
        if type(i) is not int or type(j) is not int or not (0 <= i < len(s.h) and 0 <= j < s.h.shape[1]):
            raise ValueError("制御点の行・列が範囲外です")
        row = Curve(s.h[i], s.v.t, s.v.k)
        h = s.h.copy()
        h[i] = row.edit(j, metres(q["point"]) if "point" in q else None,
                        number(q["weight"], True) if "weight" in q else None).h
        return Surface(h, s.u, s.v)
    if op == "extrude_solid" and not np.linalg.norm(coord(q["vector"], (3,))):
        raise ValueError("押し出し量が0です")
    if op in ("edit", "insert", "split", "extrude_surface", "revolve_surface"):
        c = values[q["source"]]
        if op == "edit":
            p = metres(q["point"]) if "point" in q else None
            w = number(q["weight"], True) if "weight" in q else None
            return c.edit(q["index"], p, w)
        if op in ("insert", "split"):
            if ("distance" in q) == ("t" in q):
                raise ValueError("位置 t と始点からの距離 distance のどちらか一方を指定してください")
            if "distance" in q:
                from .arclength import ArcLength
                distance = number(q["distance"], True)
                t = ArcLength(c).parameter(mm_to_m(distance) if unit == "mm" else distance)
            else:
                t = number(q["t"])
            if op == "insert":
                return c.insert(t)
            if q["side"] not in ("left", "right"):
                raise ValueError("残す側は left（始点側）または right（終点側）です")
            return c.insert(t, True)[int(q["side"] == "right")]
        if op == "extrude_surface":
            v = metres(coord(q["vector"], (3,)))
            if not np.linalg.norm(v):
                raise ValueError("押し出し量が0です")
            return Surface.extrude(c, v)
        return Surface.revolve(c, number(q["degrees"]))
    if "at" in q:
        coord(q["at"], (3,))
    if "size" in q:
        for d in coord(q["size"], (3,)):
            number(d, True)
    for k in ("radius", "height", "width", "degrees", "thickness"):
        if k in q:
            number(q[k], True)
    if "color" in q:
        color(q["color"])
    if "min_clearance" in q:
        from .hole_pattern import _number
        if _number(q["min_clearance"], "余白の下限") < 0:
            raise ValueError("余白の下限は0以上で指定してください")
    if op == "hole":
        coord(q["center"], (2,))
    if op in ("hole_pattern", "hole_grid"):
        from .hole_pattern import centers
        centers(q)
    if op == "revolve" and q["degrees"] > 360:
        raise ValueError("回転は360度以下です")
    if op in ("prism", "revolve", "trim"):
        if op=="trim" and not isinstance(q.get("holes",[]),list):
            raise ValueError("内周は配列で指定してください")
        loops = [q["outer"], *q.get("holes", [])] if op == "trim" else [q["profile"]]
        for loop in loops:
            if op=="trim":
                from .features import loop_points
                loop_points(loop)
                continue
            arr = numeric(loop)
            if arr.ndim != 2 or arr.shape[1] != 2 or len(loop) < 4 or loop[0] != loop[-1]:
                raise ValueError("輪を始点で閉じてください")
            if np.any(np.linalg.norm(np.diff(arr, axis=0), axis=1) == 0):
                raise ValueError("長さ0の辺があります")
            if op == "revolve" and np.min(arr[:, 0]) < 0:
                raise ValueError("半径が負です")
        if not isinstance(q.get("bores",[]),list):
            raise ValueError("内周は配列で指定してください")
        for hole in q.get("bores",[]):
            fields(hole,"center radius")
            x,y = coord(hole["center"],(2,))
            r = number(hole["radius"],True)
            if op=="revolve" and x<=r:
                raise ValueError("内周が回転軸に触れます")
        if "arcs" in q:
            if not isinstance(q["arcs"],list) or len(q["arcs"])!=len(q["profile"])-1:
                raise ValueError("各辺の通過点またはnullを指定してください")
            for p in q["arcs"]:
                if p is not None:
                    coord(p,(2,))
    return None


def parse(doc, cache=None):
    fields(doc, "version unit operations outputs")
    if type(doc["version"]) is not int or doc["version"] != 1 or doc["unit"] not in ("mm", "m"):
        raise ValueError("version は1、unit は mm または m です")
    rows, types, values, names = {}, {}, {}, set()
    if not isinstance(doc["operations"], list) or not isinstance(doc["outputs"], list) or not doc["outputs"]:
        raise ValueError("操作列と出力先が必要です")
    for q in doc["operations"]:
        name = q.get("id") if isinstance(q, dict) else None
        if not isinstance(name, str) or not re.fullmatch(r"[\w-]{1,64}", name):
            raise ValueError(f"操作IDが不正または重複 {name}")
        key = unicodedata.normalize("NFKC", name).casefold()
        if key in names or re.fullmatch(r"con|prn|aux|nul|com[1-9]|lpt[1-9]", key):
            raise ValueError(f"OS間でファイル名が衝突するか予約済みです {name}")
        names.add(key)
        op = q.get("op")
        if not isinstance(op, str) or op not in OPS:
            raise ValueError(f"{name}: 未知の操作 {op}")
        required, optional, _ = OPS[op]
        fields(q, "id op "+required, optional)
        rows[name] = q
        types[name] = ("c" if op in ("curve","insert","split","edit") else
                       "shell" if op=="sew" and not q.get("closed") else
                       "s" if op.endswith("surface") or op == "trim" else "b")
    visiting = set()
    fresh = {}
    def visit(name):
        if name in visiting:
            raise ValueError(f"循環参照 {name}")
        if name in values:
            return
        visiting.add(name)
        q = rows[name]
        if q["op"] == "sew":
            refs = q["sources"]
            if (not isinstance(refs,list) or len(refs)<2 or
                    any(not isinstance(ref,str) or types.get(ref)!="s" for ref in refs)
                    or len(set(refs))!=len(refs)):
                raise ValueError(f"{name}: 異なる面を2枚以上指定してください")
            for ref in refs:
                visit(ref)
        if q["op"]=="thicken" and ("limits" in q or "inside" in q):
            refs = q.get("limits")
            original = rows.get(q["source"]) if isinstance(q["source"],str) else None
            if not original or "keep_uv" not in original or q.get("join")!="intersection":
                raise ValueError("端を止める厚み付けはkeep_uvとintersectionを指定してください")
            if (not isinstance(refs,list) or not refs or
                    any(not isinstance(ref,str) or types.get(ref)!="s" or ref in original["sources"] for ref in refs)
                    or len(set(refs))!=len(refs)):
                raise ValueError("limitsには別の端面を重複なく指定してください")
            if any(rows[n]["op"]=="trim" for n in original["sources"]):
                raise ValueError("端を止める場合はトリム前の面を交差させてください")
            coord(q.get("inside"),(3,))
            for ref in refs:
                visit(ref)
        for key, kind in OPS[q["op"]][2].items():
            ref = q[key]
            if not isinstance(ref, str) or (types.get(ref) != kind and
                    not (q["op"]=="thicken" and types.get(ref)=="shell")):
                raise ValueError(f"{name}.{key}: 入力の種類か参照先が不正 {ref}")
            if rows[ref]["op"] == "trim" and q["op"] in (
                    "trim", "edit_surface", "join_surface", "insert_surface", "split_surface"):
                raise ValueError("曲面の編集はトリム前に行ってください。再トリムには未対応です")
            visit(ref)
        try:
            if cache is None:
                values[name] = geometry(q, values, doc["unit"])
            else:
                deps = [q[k] for k in OPS[q["op"]][2]] + q.get("sources", []) + q.get("limits", [])
                entry = cache.get(name)
                signature = (doc["unit"], json.dumps(q,sort_keys=True), tuple(fresh[k][2] for k in deps))
                if entry is None or entry[0] != signature:
                    entry = (signature, geometry(q, values, doc["unit"]), object())
                fresh[name] = entry
                values[name] = entry[1]
        except (ValueError, TypeError, ArithmeticError) as exc:
            raise ValueError(f"{name}: {exc}") from exc
        visiting.remove(name)
    for name in rows:
        visit(name)
    outputs = {}
    for out in doc["outputs"]:
        fields(out, "id", "color group")
        group = out.get("group",[])
        if isinstance(group,str):
            group = [group]
        if (not isinstance(group,list) or len(group)>30 or
                any(not isinstance(s,str) or not re.fullmatch(r"[\w-]{1,64}",s) for s in group)):
            raise ValueError("組立グループ名が不正です")
        name = out["id"]
        if not isinstance(name, str) or name not in rows or name in outputs:
            raise ValueError(f"出力IDが不明または重複 {name}")
        color(out.get("color", "#b8c9dc"))
        outputs[name] = out.get("color", "#b8c9dc")
    if cache is not None:
        cache.clear()
        cache.update(fresh)
    return {k:rows[k] for k in values}, values, outputs
